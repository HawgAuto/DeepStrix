#!/usr/bin/env python3
"""DeepStrix OpenAI & Anthropic/Claude-Code Compatible HTTP Serving API (v0.0.2)

Serves 100% lossless full-precision DeepSeek-V4.1-Flash-1214 (763B) via a persistent
`build/dsv41-fullbox --worker` process (pure libiree.so + XDNA 2 NPU, ZERO PyTorch/HIP/XRT).

Endpoints:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions   (OpenAI Chat Completions, streaming SSE + non-streaming)
  - POST /v1/completions        (OpenAI Legacy Completions, streaming SSE + non-streaming)
  - POST /v1/messages           (Anthropic Messages API / Claude Code drop-in, streaming SSE + non-streaming)

Official DeepSeek-V4.1 & deepseek-recipe Compliance:
  - Authoritative `<model>/encoding/encoding.py` prompt encoding + `special_spans`-protected
    `tokenize_prompt()` (ZERO Jinja2 needed! Prevents control-token injection in user/tool text!).
  - Official recommended sampling defaults: `temperature=1.0`, `top_p=1.0`, `top_k=0`
    (exact TVD=0 stochastic speculative rejection sampling in C++; pass `temperature=0`
    for certified lossless greedy argmax).
  - `deepseek-recipe`-style `resolve_max_tokens` (8,192 chat / 65,536 thinking / 131,072 max effort,
    up to 262,144+ within the 1M context window) & accurate `completion_tokens_details.reasoning_tokens`.
  - Full DeepSeek-V4.1 parallel `<｜DSML｜ calls>` tool-call & `<think>` / `reasoning_content`
    parsing for both streaming SSE and non-streaming responses.
"""
from __future__ import annotations

import argparse
import array
import base64
from collections import OrderedDict
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import urlopen
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from tokenizers import Tokenizer


DSML = "｜DSML｜"
DSML_CALLS_OPEN = f"<{DSML} calls>"
DSML_CALLS_CLOSE = f"</{DSML} calls>"
EOS_TOKEN_STR = "<｜end▁of▁sentence｜>"
THINK_CLOSE = "</think>"
IMAGE_TOKEN_ID = 129264
VISION_PATCH_SIZE = 14
VISION_DOWNSAMPLE_RATIO = 3
VISION_MAX_N_TOKEN = 1024
VISION_MIN_PIXELS = 295936


def _load_image_bytes(record: dict[str, Any]) -> bytes:
    """Decode image bytes from OpenAI `image_url`, Anthropic `image.source`, data-URI, HTTP URL, or file path."""
    if record.get("data") is not None:
        d = record["data"]
        return d if isinstance(d, (bytes, bytearray)) else base64.b64decode(d)
    src = record.get("source")
    if isinstance(src, dict):
        if src.get("data") is not None:
            return base64.b64decode(src["data"])
        if src.get("url"):
            return _load_image_bytes({"url": src["url"]})
    url = record.get("url")
    if isinstance(url, str) and url:
        if url.startswith("data:"):
            header, _, payload = url.partition(",")
            if ";base64" not in header:
                raise ValueError(f"Unsupported data URL encoding: {header}")
            return base64.b64decode(payload)
        # Never let an untrusted chat request choose a server file or fetch target.
        if os.environ.get("DSV41_TRUST_IMAGE_LOCATIONS") != "1":
            raise ValueError("Send inline base64 image data; external image locations are disabled")
        if url.startswith(("http://", "https://")):
            with urlopen(url, timeout=30) as resp:
                return resp.read()
        with open(url, "rb") as f:
            return f.read()
    raise ValueError(f"Cannot load image from record keys: {list(record.keys())}")


def _llm_grid(best_h: int, best_w: int, p: int = VISION_PATCH_SIZE, r: int = VISION_DOWNSAMPLE_RATIO) -> tuple[int, int]:
    return math.ceil((best_h // p) / r), math.ceil((best_w // p) / r)


def _num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def _solve_resize_ratio(h: int, w: int, p: int, r: int, max_n_token: int) -> tuple[int, int]:
    """Exact match to official DeepSeek-V4.1 `inference/image_processor.py`."""
    cell = p * r
    max_cells = max(1, max_n_token - 2)
    ratio = math.sqrt((max_cells * cell * cell) / max(1, h * w))
    while True:
        bh = max(p, int(math.floor(h * ratio / p)) * p)
        bw = max(p, int(math.floor(w * ratio / p)) * p)
        lh, lw = _llm_grid(bh, bw, p, r)
        if _num_image_tokens(lh, lw) <= max_n_token:
            return bh, bw
        ratio *= 0.98


def _plan_image_grid(width: int, height: int) -> tuple[int, int, int, int]:
    p, r = VISION_PATCH_SIZE, VISION_DOWNSAMPLE_RATIO
    if 0 < width * height < VISION_MIN_PIXELS:
        ratio = math.sqrt(VISION_MIN_PIXELS / (width * height))
        width = int(width * ratio)
        height = int(height * ratio)
    bh = math.ceil(height / p) * p
    bw = math.ceil(width / p) * p
    lh, lw = _llm_grid(bh, bw, p, r)
    if _num_image_tokens(lh, lw) > VISION_MAX_N_TOKEN:
        bh, bw = _solve_resize_ratio(height, width, p, r, VISION_MAX_N_TOKEN)
        lh, lw = _llm_grid(bh, bw, p, r)
    return lh, lw, bh, bw


def preprocess_image_to_bf16_patches(record: dict[str, Any]) -> dict[str, Any]:
    """100% lossless pure Pillow+NumPy port of official DeepSeek-V4.1 `image_processor.load_image()` (ZERO PyTorch!)."""
    from PIL import Image, ImageOps

    p = VISION_PATCH_SIZE
    raw = _load_image_bytes(record)
    with Image.open(io.BytesIO(raw)) as src:
        img = src.convert("RGB")
    n_llm_h, n_llm_w, best_h, best_w = _plan_image_grid(img.width, img.height)
    n_vit_h, n_vit_w = best_h // p, best_w // p
    img = ImageOps.pad(img, (best_w, best_h), color=(127, 127, 127))
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5  # [H, W, 3]
    u32 = arr.view(np.uint32)
    bf16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    patches = np.ascontiguousarray(
        bf16.reshape(n_vit_h, p, n_vit_w, p, 3).transpose(0, 2, 4, 1, 3).reshape(n_vit_h * n_vit_w, 3 * p * p)
    )
    return {
        "patches_bytes": patches.tobytes(),
        "n_vit_h": n_vit_h,
        "n_vit_w": n_vit_w,
        "n_llm_h": n_llm_h,
        "n_llm_w": n_llm_w,
        "n_tokens": _num_image_tokens(n_llm_h, n_llm_w),
    }

_OPENAI_EFFORT_TO_BUDGET = {
    "none": 75,
    "minimal": 50,
    "low": 50,
    "medium": 75,
    "high": 75,
    "xhigh": 75,
    "max": 100,
}

_RE_INVOKE = re.compile(
    rf"<{re.escape(DSML)} invoke\s+name=\"([^\"]+)\">\s*(.*?)\s*</{re.escape(DSML)} invoke>",
    re.DOTALL,
)
_RE_PARAM = re.compile(
    rf"<{re.escape(DSML)} parameter\s+name=\"([^\"]+)\"\s+string=\"(true|false)\">(.*?)</{re.escape(DSML)} parameter>",
    re.DOTALL,
)


def resolve_thinking_and_effort(
    thinking_mode: str | None,
    enable_thinking: bool | None,
    reasoning_effort: Any,
) -> tuple[str, int]:
    """Match official DeepSeek-V4.1 / deepseek-recipe thinking_mode + numeric effort budget."""
    eff_raw = reasoning_effort
    if thinking_mode is None:
        if enable_thinking is not None:
            thinking_mode = "thinking" if enable_thinking else "chat"
        else:
            thinking_mode = "chat" if eff_raw == "none" else "thinking"
    if thinking_mode not in ("chat", "thinking"):
        raise ValueError(f"Invalid thinking_mode {thinking_mode!r}, expected 'thinking' or 'chat'")

    if eff_raw is None:
        budget = 75
    elif isinstance(eff_raw, bool):
        raise ValueError("reasoning_effort must be int in [1,100] or string level")
    elif isinstance(eff_raw, int) and 1 <= eff_raw <= 100:
        budget = eff_raw
    elif isinstance(eff_raw, str) and eff_raw in _OPENAI_EFFORT_TO_BUDGET:
        budget = _OPENAI_EFFORT_TO_BUDGET[eff_raw]
    else:
        raise ValueError(f"Invalid reasoning_effort {eff_raw!r}")
    return thinking_mode, budget


def resolve_max_tokens(
    requested: int | None,
    thinking_mode: str,
    effort_budget: int,
    prompt_len: int,
    max_seq: int,
    default_override: int | None = None,
) -> int:
    """deepseek-recipe smart output token budget (clamped to remaining context)."""
    remaining = max(1, max_seq - prompt_len)
    if requested is not None and requested > 0:
        return min(int(requested), remaining)
    if default_override is not None and default_override > 0:
        return min(int(default_override), remaining)
    if thinking_mode == "chat":
        target = 8192
    elif effort_budget >= 90:
        target = 131072
    else:
        target = 65536
    return min(target, remaining)


def parse_dsml_calls(block: str) -> list[dict[str, Any]]:
    """Parse DeepSeek-V4.1 `<｜DSML｜ calls>...</｜DSML｜ calls>` into OpenAI tool_calls."""
    tool_calls: list[dict[str, Any]] = []
    for idx, m in enumerate(_RE_INVOKE.finditer(block)):
        name = m.group(1)
        body = m.group(2)
        args: dict[str, Any] = {}
        for pm in _RE_PARAM.finditer(body):
            pname = pm.group(1)
            is_str = pm.group(2) == "true"
            raw_val = pm.group(3)
            if is_str:
                args[pname] = raw_val
            else:
                try:
                    args[pname] = json.loads(raw_val)
                except Exception:
                    args[pname] = raw_val
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:16]}",
                "index": idx,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )
    return tool_calls


def parse_assistant_output(raw_text: str, starts_in_thinking: bool, ds_enc: Any = None) -> dict[str, Any]:
    """Split raw generated assistant text into reasoning_content, content, and OpenAI tool_calls."""
    # Prefer authoritative DeepSeek-V4.1 encoding.parse_message_from_completion_text when complete
    if ds_enc is not None:
        try:
            t_in = raw_text if raw_text.endswith(EOS_TOKEN_STR) else (raw_text + EOS_TOKEN_STR)
            parsed = ds_enc.parse_message_from_completion_text(
                t_in, "thinking" if starts_in_thinking else "chat"
            )
            tcs = []
            for idx, tc in enumerate(parsed.get("tool_calls") or []):
                fn = tc.get("function", {})
                args_v = fn.get("arguments", "{}")
                if not isinstance(args_v, str):
                    args_v = json.dumps(args_v, ensure_ascii=False)
                tcs.append(
                    {
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:16]}",
                        "index": idx,
                        "type": "function",
                        "function": {"name": fn.get("name", ""), "arguments": args_v},
                    }
                )
            r_str = (parsed.get("reasoning_content") or "").strip()
            c_str = (parsed.get("content") or "").strip()
            return {
                "reasoning_content": r_str if r_str else None,
                "content": c_str if (c_str or not tcs) else None,
                "tool_calls": tcs,
            }
        except Exception:
            pass

    text = raw_text.split(EOS_TOKEN_STR, 1)[0]
    reasoning: str | None = None
    rest = text
    if starts_in_thinking:
        if THINK_CLOSE in rest:
            r_part, rest = rest.split(THINK_CLOSE, 1)
            reasoning = r_part.strip()
        else:
            return {"reasoning_content": rest.strip(), "content": None, "tool_calls": []}

    tool_calls: list[dict[str, Any]] = []
    if DSML_CALLS_OPEN in rest:
        pre, after_open = rest.split(DSML_CALLS_OPEN, 1)
        calls_body = after_open.split(DSML_CALLS_CLOSE, 1)[0]
        tool_calls = parse_dsml_calls(calls_body)
        content_str = pre.strip()
    else:
        content_str = rest.strip()

    return {
        "reasoning_content": reasoning if reasoning else None,
        "content": content_str if (content_str or not tool_calls) else None,
        "tool_calls": tool_calls,
    }


def _longest_suffix_prefix_len(buf: str, markers: list[str]) -> int:
    best = 0
    for m in markers:
        max_k = min(len(buf), len(m) - 1)
        for k in range(max_k, best, -1):
            if buf.endswith(m[:k]):
                best = k
                break
    return best


class SessionReasoningRehydrationCache:
    """Wave 58C (Brief #8 §1): Universal 16.0 MiB byte-capped LRU cache restoring stripped `reasoning_content`.

    - Tool-call turns: ALWAYS rehydrated by `(tool_call_id, digest)` (DeepSeek official tool-loop semantics).
    - Non-tool chat turns: keyed by `(session_key, content_digest)` and rehydrated ONLY when `drop_thinking=False`
      (preserving exact DeepSeek-V4.1 `drop_thinking=True` behavior and 100% KV prefix hits!).
    """

    def __init__(self, max_bytes: int = 16 * 1024 * 1024, max_entries: int = 4096):
        self._max_bytes = max(1024 * 1024, int(max_bytes))
        self._max_entries = max(256, int(max_entries))
        self._lock = threading.Lock()
        self._tool_cache: OrderedDict[str, tuple[str, str, int]] = OrderedDict()
        self._chat_cache: OrderedDict[str, tuple[str, int]] = OrderedDict()
        self._total_bytes = 0
        self.hits = 0

    @staticmethod
    def _tool_digest(content: str | None, tool_calls: list[dict[str, Any]]) -> str:
        norm_tcs = []
        for tc in tool_calls:
            fn = tc.get("function") or {}
            args_v = fn.get("arguments", "")
            if not isinstance(args_v, str):
                args_v = json.dumps(args_v, sort_keys=True, ensure_ascii=False)
            norm_tcs.append((str(fn.get("name", "")), args_v))
        payload = json.dumps([content or "", norm_tcs], ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _chat_key(session_key: str, content: str | None) -> str:
        payload = f"{session_key}\x00{content or ''}".encode("utf-8")
        return hashlib.blake2b(payload, digest_size=16).hexdigest()

    def _evict_locked(self) -> None:
        while (
            self._total_bytes > self._max_bytes
            or (len(self._tool_cache) + len(self._chat_cache)) > self._max_entries
        ):
            if self._chat_cache and (len(self._chat_cache) >= len(self._tool_cache) or not self._tool_cache):
                _, (_, nb) = self._chat_cache.popitem(last=False)
                self._total_bytes = max(0, self._total_bytes - nb)
            elif self._tool_cache:
                _, (_, _, nb) = self._tool_cache.popitem(last=False)
                self._total_bytes = max(0, self._total_bytes - nb)
            else:
                break

    def record(
        self,
        tool_calls: list[dict[str, Any]] | None,
        content: str | None,
        reasoning: str | None,
        session_key: str = "",
    ) -> None:
        if not reasoning:
            return
        r_bytes = len(reasoning.encode("utf-8"))
        if r_bytes > self._max_bytes // 2:
            return
        with self._lock:
            if tool_calls:
                dg = self._tool_digest(content, tool_calls)
                for tc in tool_calls:
                    tid = tc.get("id")
                    if not tid:
                        continue
                    k = str(tid)
                    old = self._tool_cache.pop(k, None)
                    if old is not None:
                        self._total_bytes = max(0, self._total_bytes - old[2])
                    self._tool_cache[k] = (reasoning, dg, r_bytes)
                    self._total_bytes += r_bytes
            elif content and session_key:
                ck = self._chat_key(session_key, content)
                old_c = self._chat_cache.pop(ck, None)
                if old_c is not None:
                    self._total_bytes = max(0, self._total_bytes - old_c[1])
                self._chat_cache[ck] = (reasoning, r_bytes)
                self._total_bytes += r_bytes
            self._evict_locked()

    def rehydrate_messages(
        self,
        messages: list[dict[str, Any]],
        tools: Any = None,
        drop_thinking: bool = True,
        session_key: str = "",
    ) -> list[dict[str, Any]]:
        if not messages:
            return messages
        out: list[dict[str, Any]] | None = None
        with self._lock:
            for idx, m in enumerate(messages):
                if m.get("role") != "assistant":
                    continue
                if m.get("reasoning_content"):
                    continue
                tcs = m.get("tool_calls")
                restored: str | None = None
                if isinstance(tcs, list) and tcs:
                    dg = self._tool_digest(m.get("content"), tcs)
                    for tc in tcs:
                        tid = str(tc.get("id") or "")
                        hit = self._tool_cache.get(tid)
                        if hit is not None and hit[1] == dg:
                            self._tool_cache.move_to_end(tid)
                            restored = hit[0]
                            break
                elif (not drop_thinking) and session_key and isinstance(m.get("content"), str) and m.get("content"):
                    ck = self._chat_key(session_key, m.get("content"))
                    hit_c = self._chat_cache.get(ck)
                    if hit_c is not None:
                        self._chat_cache.move_to_end(ck)
                        restored = hit_c[0]
                if restored is not None:
                    if out is None:
                        out = [dict(x) for x in messages]
                    out[idx]["reasoning_content"] = restored
                    self.hits += 1
        return out if out is not None else messages

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self.hits,
                "tool_entries": len(self._tool_cache),
                "chat_entries": len(self._chat_cache),
                "bytes": self._total_bytes,
                "max_bytes": self._max_bytes,
            }


ToolLoopReasoningRehydrationCache = SessionReasoningRehydrationCache


def _session_key_from_tokens(prompt_ids: list[int]) -> str:
    """Content-addressed Block-0 lineage key matching C++ Dsv41EngineFB::prefill()."""
    if not prompt_ids:
        return "empty"
    n = 128 if len(prompt_ids) >= 128 else min(len(prompt_ids), 32)
    arr = array.array("i", prompt_ids[:n])
    return hashlib.blake2b(arr.tobytes(), digest_size=12).hexdigest()


def _session_key_from_messages(messages: list[dict[str, Any]]) -> str:
    """Lightweight pre-tokenization lineage key from system + first user message (for chat rehydration)."""
    if not messages:
        return "empty"
    parts: list[str] = []
    for m in messages[:2]:
        c = m.get("content", "")
        if not isinstance(c, str):
            c = json.dumps(c, sort_keys=True, ensure_ascii=False)[:512]
        parts.append(f"{m.get('role', '')}:{c[:512]}")
    return hashlib.blake2b("\x00".join(parts).encode("utf-8"), digest_size=12).hexdigest()


class _ScheduledWaiter:
    __slots__ = ("enqueued_at", "seq", "session_key", "prompt_ids", "event")

    def __init__(self, enqueued_at: float, seq: int, session_key: str, prompt_ids: list[int]):
        self.enqueued_at = enqueued_at
        self.seq = seq
        self.session_key = session_key
        self.prompt_ids = prompt_ids
        self.event = threading.Event()


class StreamingOutputParser:
    """Incremental parser for DeepSeek-V4.1 `<think>...</think>` + `<｜DSML｜ calls>` + stop strings.

    Enforces DeepInfer token-ID-only special delimiter checks when `think_close_id` / `dsml_token_ids`
    are provided (blocking literal-text `</think>` or `<｜DSML｜ calls>` injection!).
    """

    def __init__(
        self,
        starts_in_thinking: bool,
        stop_strings: list[str],
        think_close_id: int | None = None,
        dsml_token_ids: set[int] | None = None,
    ):
        self.state = "THINKING" if starts_in_thinking else "CONTENT"
        self.buf = ""
        self.dsml_buf = ""
        self.stop_strings = [s for s in stop_strings if s]
        self.think_close_id = think_close_id
        self.dsml_token_ids = dsml_token_ids or set()
        self.stopped_by_user = False
        self.reasoning_tokens = 0
        self.tool_calls: list[dict[str, Any]] = []
        self.reasoning_chunks: list[str] = []
        self.content_chunks: list[str] = []

    def _find_earliest_stop(self, text: str) -> tuple[int, str | None]:
        best_i = -1
        best_s = None
        for s in self.stop_strings:
            i = text.find(s)
            if i != -1 and (best_i == -1 or i < best_i):
                best_i = i
                best_s = s
        return best_i, best_s

    def feed(self, piece: str, tid: int | None = None) -> list[dict[str, Any]]:
        if not piece or self.stopped_by_user:
            return []
        deltas: list[dict[str, Any]] = []

        # DeepInfer Token-ID-Only Security (Brief #6 §3.2): strictly match real special token IDs!
        if self.state == "THINKING" and self.think_close_id is not None and tid is not None:
            if tid == self.think_close_id:
                if self.buf:
                    self.reasoning_chunks.append(self.buf)
                    deltas.append({"reasoning_content": self.buf})
                    self.buf = ""
                self.state = "CONTENT"
                return deltas
            self.reasoning_tokens += 1
            self.reasoning_chunks.append(piece)
            deltas.append({"reasoning_content": piece})
            return deltas

        if self.state == "CONTENT" and self.dsml_token_ids and tid is not None and tid in self.dsml_token_ids:
            if self.buf:
                st_i, _ = self._find_earliest_stop(self.buf)
                if st_i != -1:
                    pre = self.buf[:st_i]
                    if pre:
                        self.content_chunks.append(pre)
                        deltas.append({"content": pre})
                    self.buf = ""
                    self.stopped_by_user = True
                    return deltas
                self.content_chunks.append(self.buf)
                deltas.append({"content": self.buf})
                self.buf = ""
            # Real special DSML token -> enter DSML buffer (trim leading DSML_CALLS_OPEN if full token)
            self.state = "DSML"
            self.dsml_buf = "" if piece == DSML_CALLS_OPEN else piece
            return deltas

        self.buf += piece

        while self.buf:
            if self.state == "THINKING":
                idx = self.buf.find(THINK_CLOSE)
                if idx != -1:
                    r_chunk = self.buf[:idx]
                    if r_chunk:
                        self.reasoning_chunks.append(r_chunk)
                        deltas.append({"reasoning_content": r_chunk})
                    self.buf = self.buf[idx + len(THINK_CLOSE) :]
                    self.state = "CONTENT"
                    continue
                hold = _longest_suffix_prefix_len(self.buf, [THINK_CLOSE, EOS_TOKEN_STR])
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    r_chunk = self.buf[:emit_n]
                    self.reasoning_chunks.append(r_chunk)
                    deltas.append({"reasoning_content": r_chunk})
                    self.buf = self.buf[emit_n:]
                break

            elif self.state == "CONTENT":
                eos_i = self.buf.find(EOS_TOKEN_STR)
                if eos_i != -1:
                    self.buf = self.buf[:eos_i]
                    if self.buf:
                        self.content_chunks.append(self.buf)
                        deltas.append({"content": self.buf})
                        self.buf = ""
                    break

                st_i, _ = self._find_earliest_stop(self.buf)
                ds_i = -1 if (self.dsml_token_ids and tid is not None) else self.buf.find(DSML_CALLS_OPEN)

                if st_i != -1 and (ds_i == -1 or st_i < ds_i):
                    pre = self.buf[:st_i]
                    if pre:
                        self.content_chunks.append(pre)
                        deltas.append({"content": pre})
                    self.buf = ""
                    self.stopped_by_user = True
                    break

                if ds_i != -1:
                    pre = self.buf[:ds_i]
                    if pre:
                        self.content_chunks.append(pre)
                        deltas.append({"content": pre})
                    self.buf = self.buf[ds_i + len(DSML_CALLS_OPEN) :]
                    self.state = "DSML"
                    self.dsml_buf = ""
                    continue

                markers = ([EOS_TOKEN_STR] if (self.dsml_token_ids and tid is not None) else [DSML_CALLS_OPEN, EOS_TOKEN_STR]) + self.stop_strings
                hold = _longest_suffix_prefix_len(self.buf, markers)
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    c_chunk = self.buf[:emit_n]
                    self.content_chunks.append(c_chunk)
                    deltas.append({"content": c_chunk})
                    self.buf = self.buf[emit_n:]
                break

            elif self.state == "DSML":
                self.dsml_buf += self.buf
                self.buf = ""
                if DSML_CALLS_CLOSE in self.dsml_buf:
                    body, tail = self.dsml_buf.split(DSML_CALLS_CLOSE, 1)
                    if DSML_CALLS_OPEN in body:
                        body = body.split(DSML_CALLS_OPEN, 1)[1]
                    parsed = parse_dsml_calls(body)
                    base_idx = len(self.tool_calls)
                    for k, tc in enumerate(parsed):
                        tc["index"] = base_idx + k
                    self.tool_calls.extend(parsed)
                    for tc in parsed:
                        deltas.append({"tool_calls": [tc]})
                    self.dsml_buf = ""
                    self.state = "CONTENT"
                    self.buf = tail
                    continue
                break

        return deltas

    def flush(self) -> list[dict[str, Any]]:
        deltas: list[dict[str, Any]] = []
        if self.state == "THINKING" and self.buf:
            clean = self.buf.split(EOS_TOKEN_STR, 1)[0]
            if clean:
                self.reasoning_chunks.append(clean)
                deltas.append({"reasoning_content": clean})
            self.buf = ""
        elif self.state == "CONTENT" and self.buf:
            clean = self.buf.split(EOS_TOKEN_STR, 1)[0]
            st_i, _ = self._find_earliest_stop(clean)
            if st_i != -1:
                clean = clean[:st_i]
            if clean:
                self.content_chunks.append(clean)
                deltas.append({"content": clean})
            self.buf = ""
        elif self.state == "DSML" and self.dsml_buf:
            body = self.dsml_buf.split(DSML_CALLS_OPEN, 1)[1] if DSML_CALLS_OPEN in self.dsml_buf else self.dsml_buf
            parsed = parse_dsml_calls(body)
            if parsed:
                base_idx = len(self.tool_calls)
                for k, tc in enumerate(parsed):
                    tc["index"] = base_idx + k
                self.tool_calls.extend(parsed)
                for tc in parsed:
                    deltas.append({"tool_calls": [tc]})
            self.dsml_buf = ""
        return deltas


class _BackendTokShim:
    """Thin shim exposing `.backend_tokenizer` for DeepSeek's `encoding.tokenize_prompt` without PyTorch/transformers."""

    def __init__(self, tok: Tokenizer):
        self.backend_tokenizer = tok


class PromptEncoder:
    """Uses DeepSeek's authoritative `<model>/encoding/encoding.py` directly (ZERO Jinja2 needed!).
    Provides exact `encode_messages`, `tools_from_openai_format`, `tool_calls_from_openai_format`,
    `parse_message_from_completion_text`, and `special_spans`-protected `tokenize_prompt`.
    """

    def __init__(self, model_dir: str, tok: Tokenizer):
        self.tok = tok
        self.tok_shim = _BackendTokShim(tok)
        enc_path = os.path.join(model_dir, "encoding", "encoding.py")
        if not os.path.exists(enc_path):
            raise FileNotFoundError(
                f"Missing authoritative DeepSeek-V4.1 encoder at {enc_path}. "
                "Please ensure your checkpoint directory includes encoding/encoding.py."
            )
        spec = importlib.util.spec_from_file_location("dsv41_official_encoding", enc_path)
        if not spec or not spec.loader:
            raise RuntimeError(f"Failed to load {enc_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.ds_enc: Any = mod
        sys.stderr.write(f"[DeepStrixServer] Loaded authoritative DeepSeek-V4.1 encoder: {enc_path}\n")

    def _normalize_openai_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        response_format: Any,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for raw_m in messages:
            m = copy.deepcopy(raw_m)
            if m.get("role") == "developer":
                m["role"] = "system"
            if m.get("role") == "assistant" and m.get("tool_calls"):
                tcs_norm = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function") or {}
                    args_v = fn.get("arguments", {})
                    if isinstance(args_v, str):
                        try:
                            parsed = json.loads(args_v)
                            args_v = parsed if isinstance(parsed, dict) else {"arguments": parsed}
                        except Exception:
                            args_v = {"raw": args_v}
                    tcs_norm.append(
                        {
                            "id": tc.get("id", ""),
                            "type": "function",
                            "function": {"name": fn.get("name", ""), "arguments": json.dumps(args_v, ensure_ascii=False)},
                        }
                    )
                # Leave in OpenAI format: official encoding.py's render_message() calls tool_calls_from_openai_format()!
                m["tool_calls"] = tcs_norm
            out.append(m)

        if tools:
            # Leave in OpenAI format: official encoding.py's render_message() calls tools_from_openai_format()!
            oai_tools: list[dict[str, Any]] = []
            for t in tools:
                if isinstance(t, dict) and "function" in t:
                    oai_tools.append(t)
                elif isinstance(t, dict) and "name" in t:
                    oai_tools.append({"type": "function", "function": t})
                else:
                    oai_tools.append(t)
            if out and out[0].get("role") == "system":
                out[0].setdefault("tools", oai_tools)
            else:
                out.insert(0, {"role": "system", "content": "", "tools": oai_tools})

        if response_format is not None:
            if out and out[0].get("role") == "system":
                out[0].setdefault("response_format", response_format)
            else:
                out.insert(0, {"role": "system", "content": "", "response_format": response_format})
        return out

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        thinking_mode: str | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: Any = None,
        drop_thinking: bool = True,
        response_format: Any = None,
    ) -> tuple[list[int], bool, str, int, list[dict[str, Any]]]:
        """Return `(prompt_ids, starts_in_thinking, thinking_mode, effort_budget, image_spans)`."""
        t_mode, budget = resolve_thinking_and_effort(thinking_mode, enable_thinking, reasoning_effort)
        norm = self._normalize_openai_messages(messages, tools, response_format)
        if norm and norm[-1].get("role") == "assistant" and norm[-1].get("prefix"):
            norm[-1]["wo_eos"] = True
        enc_res = self.ds_enc.encode_messages(
            norm,
            thinking_mode=t_mode,
            drop_thinking=drop_thinking,
            reasoning_effort=budget,
            return_multi_modal_data=True,
        )
        if isinstance(enc_res, tuple):
            prompt, media_data = enc_res
            image_records = list((media_data or {}).get("images") or [])
        else:
            prompt = enc_res
            image_records = []
        ids = self.ds_enc.tokenize_prompt(prompt, self.tok_shim)
        starts_in_thinking = str(prompt).endswith("<｜Assistant｜><think>")

        image_spans: list[dict[str, Any]] = []
        if image_records:
            n_ph = sum(1 for t in ids if t == IMAGE_TOKEN_ID)
            if n_ph != len(image_records):
                raise ValueError(f"Found {n_ph} image placeholders but {len(image_records)} image records")
            expanded: list[int] = []
            img_iter = iter(image_records)
            for tok in ids:
                if tok != IMAGE_TOKEN_ID:
                    expanded.append(tok)
                    continue
                prep = preprocess_image_to_bf16_patches(next(img_iter))
                prep["start_pos"] = len(expanded)
                image_spans.append(prep)
                expanded.extend([IMAGE_TOKEN_ID] * prep["n_tokens"])
            ids = expanded
        return ids, starts_in_thinking, t_mode, budget, image_spans


def anthropic_to_openai_messages(body: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Convert Anthropic `/v1/messages` request (Claude Code format!) into OpenAI messages + tools."""
    messages: list[dict[str, Any]] = []
    sys_val = body.get("system")
    if isinstance(sys_val, str) and sys_val:
        messages.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        parts = [b.get("text", "") for b in sys_val if isinstance(b, dict) and b.get("type") == "text"]
        if parts:
            messages.append({"role": "system", "content": "\n\n".join(parts)})

    for m in body.get("messages") or []:
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": ""})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            think_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for b in content:
                bt = b.get("type")
                if bt == "text":
                    text_parts.append(b.get("text", ""))
                elif bt == "thinking":
                    think_parts.append(b.get("thinking", ""))
                elif bt == "tool_use":
                    tool_calls.append(
                        {
                            "id": b.get("id") or f"toolu_{uuid.uuid4().hex[:16]}",
                            "type": "function",
                            "function": {
                                "name": b.get("name", ""),
                                "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False),
                            },
                        }
                    )
            msg_o: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
            if think_parts:
                msg_o["reasoning_content"] = "\n".join(think_parts)
            if tool_calls:
                msg_o["tool_calls"] = tool_calls
            messages.append(msg_o)
        else:
            # user message may contain text blocks, image blocks, AND tool_result blocks
            user_blocks: list[dict[str, Any]] = []
            has_img_block = False
            for b in content:
                bt = b.get("type")
                if bt == "tool_result":
                    tr_c = b.get("content", "")
                    if isinstance(tr_c, list):
                        if any(isinstance(x, dict) and x.get("type") in ("image", "image_url") for x in tr_c):
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": b.get("tool_use_id", ""),
                                    "content": tr_c,
                                }
                            )
                            continue
                        tr_c = "\n".join(x.get("text", "") for x in tr_c if isinstance(x, dict) and x.get("type") == "text")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": b.get("tool_use_id", ""),
                            "content": str(tr_c),
                        }
                    )
                elif bt == "text":
                    user_blocks.append({"type": "text", "text": b.get("text", "")})
                elif bt in ("image", "image_url"):
                    user_blocks.append(b)
                    has_img_block = True
            if user_blocks:
                if has_img_block:
                    messages.append({"role": "user", "content": user_blocks})
                else:
                    messages.append({"role": "user", "content": "\n\n".join(x["text"] for x in user_blocks)})

    tools: list[dict[str, Any]] | None = None
    if body.get("tools"):
        tools = []
        for t in body["tools"]:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )
    return messages, tools


def anthropic_has_ephemeral_cache_control(body: dict[str, Any]) -> bool:
    """Detect Anthropic `cache_control: {"type": "ephemeral"}` on system/tools/messages blocks."""
    def _has_cc(obj: Any) -> bool:
        if isinstance(obj, dict):
            cc = obj.get("cache_control")
            if isinstance(cc, dict) and cc.get("type") == "ephemeral":
                return True
            for v in obj.values():
                if _has_cc(v):
                    return True
        elif isinstance(obj, list):
            for it in obj:
                if _has_cc(it):
                    return True
        return False
    return _has_cc(body.get("system")) or _has_cc(body.get("tools")) or _has_cc(body.get("messages"))


class DeepStrixWorker:
    """Thread-safe wrapper around persistent `build/dsv41-fullbox --worker` with Wave 58C SessionAffinityScheduler."""

    def __init__(self, cmd: list[str], model_dir: str, affinity_max_wait_s: float = 15.0):
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.encoder = PromptEncoder(model_dir, self.tok)
        self.eos_id = self.tok.token_to_id(EOS_TOKEN_STR)
        if self.eos_id is None:
            self.eos_id = 1
        # DeepInfer Token-ID-only special delimiter lookup + Universal 16 MiB Reasoning Rehydration Cache!
        self.think_close_id = self.tok.token_to_id(THINK_CLOSE)
        self.dsml_open_ids: set[int] = set()
        for tid_k, atok in self.tok.get_added_tokens_decoder().items():
            if DSML in atok.content and not atok.content.startswith("</"):
                self.dsml_open_ids.add(int(tid_k))
        self.rehydration_cache = SessionReasoningRehydrationCache(max_bytes=16 * 1024 * 1024)
        self._tools_wire_cache: OrderedDict[str, str] = OrderedDict()
        self._tools_wire_lock = threading.Lock()
        self.lock = threading.Lock()
        # Wave 58C: Starvation-Bounded SessionAffinityScheduler (groups same-session bursts + PREWARM_LEAF!)
        self._affinity_max_wait_s = max(0.0, float(affinity_max_wait_s))
        self._sched_lock = threading.Lock()
        self._sched_busy = False
        self._sched_seq = 0
        self._sched_waiters: list[_ScheduledWaiter] = []
        self._last_session_key = ""
        self._affinity_hits = 0
        self._starvation_overrides = 0
        self._prewarm_hints_sent = 0
        sys.stderr.write(f"[DeepStrixServer] Launching persistent worker: {' '.join(cmd)}\n")
        sys.stderr.flush()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready = self.proc.stdout.readline().strip()
        if ready != "READY":
            raise RuntimeError(f"DeepStrix worker failed to start (got {ready!r})")
        sys.stderr.write("[DeepStrixServer] Worker READY (ExpertCache, DSpark slab & PrefixKV hot)!\n")
        sys.stderr.flush()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.terminate()

    def load_repo_index(self, repo_dir: str, max_tokens: int = 2097152) -> None:
        """Wave 49 (W6-L4): Build <=40 MiB Repo-SAM binary index from source files in repo_dir."""
        import array
        exts = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hip", ".cu", ".cuh",
                ".py", ".rs", ".go", ".ts", ".tsx", ".js", ".jsx", ".java", ".loom", ".md", ".sh", ".json", ".toml", ".yaml", ".yml"}
        skip_dirs = {".git", "build", "node_modules", "__pycache__", ".venv", "venv", "target", "dist"}
        toks = array.array("i")
        n_files = 0
        for root, dirs, files in os.walk(repo_dir):
            dirs[:] = sorted(d for d in dirs if d not in skip_dirs and not d.startswith("."))
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() not in exts:
                    continue
                fp = os.path.join(root, fn)
                try:
                    if os.path.getsize(fp) > 2 * 1024 * 1024:
                        continue
                    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                        txt = f.read()
                    ids = self.tok.encode(txt, add_special_tokens=False).ids
                    if not ids:
                        continue
                    if len(toks) + len(ids) + 1 > max_tokens:
                        ids = ids[: max(0, max_tokens - len(toks) - 1)]
                    toks.extend(ids)
                    toks.append(-1)  # file-boundary sentinel!
                    n_files += 1
                    if len(toks) >= max_tokens:
                        break
                except Exception:
                    continue
            if len(toks) >= max_tokens:
                break
        if not toks:
            return
        shm_path = f"/dev/shm/deepstrix_repo_sam_{os.getpid()}.bin"
        with open(shm_path, "wb") as f:
            toks.tofile(f)
        try:
            with self.lock:
                assert self.proc.stdin is not None and self.proc.stdout is not None
                self.proc.stdin.write(f"REPO_INDEX {shm_path}\n")
                self.proc.stdin.flush()
                resp = self.proc.stdout.readline().strip()
            sys.stderr.write(f"[DeepStrixServer] Repo-SAM loaded {n_files} files ({len(toks)} tok) from {repo_dir} -> {resp}\n")
            sys.stderr.flush()
        finally:
            try:
                os.unlink(shm_path)
            except OSError:
                pass

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def encode_raw(self, prompt: str) -> list[int]:
        return self.tok.encode(prompt, add_special_tokens=False).ids

    def _compile_dsml_tools_wire(self, tools: list[dict[str, Any]] | None) -> str:
        """Compile OpenAI/Anthropic tool schemas into compact C++ DsmlTagDispatchFSM wire string (memoized outside worker lock!)."""
        if not tools:
            return ""
        ckey = hashlib.blake2b(json.dumps(tools, sort_keys=True, separators=(",", ":")).encode("utf-8"), digest_size=16).hexdigest()
        with self._tools_wire_lock:
            cached = self._tools_wire_cache.get(ckey)
            if cached is not None:
                self._tools_wire_cache.move_to_end(ckey)
                return cached
        segs: list[str] = []
        for t in tools:
            fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
            if not isinstance(fn, dict):
                continue
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            name_ids = self.tok.encode(name, add_special_tokens=False).ids
            if not name_ids:
                continue
            schema = fn.get("parameters") or fn.get("input_schema") or {}
            props = schema.get("properties") if isinstance(schema, dict) else {}
            req_set = set(schema.get("required") or []) if isinstance(schema, dict) else set()
            psegs: list[str] = []
            if isinstance(props, dict):
                for pname, pinfo in props.items():
                    pids = self.tok.encode(str(pname), add_special_tokens=False).ids
                    if not pids:
                        continue
                    ptype = pinfo.get("type", "string") if isinstance(pinfo, dict) else "string"
                    is_str = 1 if ptype == "string" else 0
                    is_req = 1 if pname in req_set else 0
                    psegs.append(f"{is_str}:{is_req}:{','.join(str(x) for x in pids)}")
            segs.append(f"{','.join(str(x) for x in name_ids)}|{'/'.join(psegs)}")
        wire = ";".join(segs)
        with self._tools_wire_lock:
            self._tools_wire_cache[ckey] = wire
            self._tools_wire_cache.move_to_end(ckey)
            while len(self._tools_wire_cache) > 64:
                self._tools_wire_cache.popitem(last=False)
        return wire

    def _send_prewarm_leaf_locked(self, prompt_ids: list[int]) -> int:
        """Send non-blocking <0.1 ms PREWARM_LEAF hint to worker (caller holds exclusive worker IPC)."""
        if len(prompt_ids) < 128 or self.proc.poll() is not None:
            return 0
        assert self.proc.stdin is not None and self.proc.stdout is not None
        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        if len(prompt_ids) > 4096:
            fd_p, ppath = tempfile.mkstemp(prefix="dsv41_pw_", suffix=".bin", dir=shm_dir)
            with os.fdopen(fd_p, "wb") as pf:
                array.array("i", prompt_ids).tofile(pf)
            self.proc.stdin.write(f"PREWARM_LEAF_BIN {ppath}\n")
        else:
            self.proc.stdin.write(f"PREWARM_LEAF {','.join(str(x) for x in prompt_ids)}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if resp.startswith("OK_PREWARM "):
            try:
                return int(resp.split()[1])
            except Exception:
                return 0
        return 0

    def _acquire_session_turn(self, session_key: str, prompt_ids: list[int]) -> None:
        waiter: _ScheduledWaiter | None = None
        with self._sched_lock:
            if not self._sched_busy:
                self._sched_busy = True
                self._last_session_key = session_key
                return
            self._sched_seq += 1
            waiter = _ScheduledWaiter(time.monotonic(), self._sched_seq, session_key, prompt_ids)
            self._sched_waiters.append(waiter)
        waiter.event.wait()

    def _release_session_turn(self, finished_session_key: str) -> None:
        next_waiter: _ScheduledWaiter | None = None
        with self._sched_lock:
            if not self._sched_waiters:
                self._sched_busy = False
                return
            now = time.monotonic()
            pick_idx = 0
            # 1. Hard starvation bound: oldest waiter exceeding affinity_max_wait_s wins immediately!
            if self._affinity_max_wait_s > 0.0:
                oldest_wait = now - self._sched_waiters[0].enqueued_at
                if oldest_wait >= self._affinity_max_wait_s:
                    pick_idx = 0
                    if self._sched_waiters[0].session_key != finished_session_key:
                        self._starvation_overrides += 1
                else:
                    # 2. Session-affinity preference: keep same-session turns back-to-back for warm ExpertCache!
                    for i, w in enumerate(self._sched_waiters):
                        if w.session_key == finished_session_key:
                            pick_idx = i
                            if i > 0:
                                self._affinity_hits += 1
                            break
            next_waiter = self._sched_waiters.pop(pick_idx)
            self._last_session_key = next_waiter.session_key

        # 3. Cross-session handoff: fire <0.1 ms PREWARM_LEAF for the waking session BEFORE yielding IPC!
        if next_waiter is not None:
            if next_waiter.session_key != finished_session_key and len(next_waiter.prompt_ids) >= 128:
                try:
                    n_q = self._send_prewarm_leaf_locked(next_waiter.prompt_ids)
                    if n_q > 0:
                        self._prewarm_hints_sent += 1
                except Exception:
                    pass
            next_waiter.event.set()

    def scheduler_stats(self) -> dict[str, Any]:
        with self._sched_lock:
            return {
                "affinity_max_wait_s": self._affinity_max_wait_s,
                "affinity_hits": self._affinity_hits,
                "starvation_overrides": self._starvation_overrides,
                "prewarm_hints_sent": self._prewarm_hints_sent,
                "queued_waiters": len(self._sched_waiters),
            }

    def generate_best_of_n(
        self,
        prompt_ids: list[int],
        n_branches: int,
        max_new: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 0,
        dc_mode: int = 0,
        dc_keep_ratio: float = 0.25,
        dc_window: int = 128,
        dc_warmup: int = 64,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Wave 59B: Batched Best-of-N (n=1..16) + DeepConf Online Early-Stop via REQ_BN / REQ_BN_BIN."""
        n_br = max(1, min(16, int(n_branches)))
        session_key = _session_key_from_tokens(prompt_ids)
        self._acquire_session_turn(session_key, prompt_ids)
        try:
            with self.lock:
                assert self.proc.stdin is not None and self.proc.stdout is not None
                shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
                use_bin = len(prompt_ids) > 4096
                if use_bin:
                    fd_t, tok_bpath = tempfile.mkstemp(prefix="dsv41_bn_", suffix=".bin", dir=shm_dir)
                    with os.fdopen(fd_t, "wb") as tf:
                        array.array("i", prompt_ids).tofile(tf)
                    payload_str = tok_bpath
                else:
                    payload_str = ",".join(str(x) for x in prompt_ids)
                cmd_name = "REQ_BN_BIN" if use_bin else "REQ_BN"
                self.proc.stdin.write(
                    f"{cmd_name} {n_br} {int(dc_mode)} {float(dc_keep_ratio):.4f} {int(dc_window)} {int(dc_warmup)} "
                    f"{int(max_new)} {self.eos_id} {temperature:.6f} {top_p:.6f} {int(top_k)} {int(seed)} {payload_str}\n"
                )
                self.proc.stdin.flush()

                branches: list[dict[str, Any]] = [
                    {"branch_id": b, "tok_ids": [], "confs": [], "pruned": False, "min_gc": 0.0, "hit_eos": False}
                    for b in range(n_br)
                ]
                stats: dict[str, Any] = {}
                finished = False
                try:
                    while True:
                        line = self.proc.stdout.readline()
                        if not line:
                            finished = True
                            raise RuntimeError("DeepStrix worker exited unexpectedly")
                        line = line.strip()
                        if line.startswith("TOK_B "):
                            parts = line.split()
                            bid, tid, cf = int(parts[1]), int(parts[2]), float(parts[3])
                            if 0 <= bid < n_br:
                                if tid == self.eos_id:
                                    branches[bid]["hit_eos"] = True
                                else:
                                    branches[bid]["tok_ids"].append(tid)
                                branches[bid]["confs"].append(cf)
                        elif line.startswith("PRUNE_B "):
                            parts = line.split()
                            bid, mgc = int(parts[1]), float(parts[2])
                            if 0 <= bid < n_br:
                                branches[bid]["pruned"] = True
                                branches[bid]["min_gc"] = mgc
                        elif line.startswith("DONE_BN "):
                            finished = True
                            parts = line.split()
                            stats = {
                                "prompt_tokens": int(parts[1]),
                                "prefix_hit_tokens": int(parts[2]),
                                "generated_tokens": int(parts[3]),
                                "pruned_branches": int(parts[4]),
                                "prefill_s": float(parts[5]),
                                "decode_s": float(parts[6]),
                                "agg_tok_s": float(parts[7]),
                                "avg_tokens_per_pass": 1.0,
                            }
                            break
                        elif line.startswith("ERR "):
                            finished = True
                            raise RuntimeError(f"Worker error: {line[4:]}")
                finally:
                    if not finished and self.proc.poll() is None:
                        try:
                            os.kill(self.proc.pid, signal.SIGUSR1)
                        except OSError:
                            pass
                        while True:
                            dline = self.proc.stdout.readline()
                            if not dline:
                                break
                            ds = dline.strip()
                            if ds.startswith("DONE_BN ") or ds.startswith("ERR "):
                                break

                for br in branches:
                    br["raw_text"] = self.tok.decode(br["tok_ids"], skip_special_tokens=False) if br["tok_ids"] else ""
                    confs = br["confs"]
                    br["mean_conf"] = (sum(confs) / len(confs)) if confs else 0.0
                    if not br["pruned"] and confs:
                        w_sz = max(8, int(dc_window))
                        min_win_start = min(w_sz, max(8, int(dc_warmup) // 2))
                        if len(confs) >= min_win_start:
                            w_sum = 0.0
                            mg = 1e30
                            for i_c, cv in enumerate(confs):
                                w_sum += cv
                                if i_c >= w_sz:
                                    w_sum -= confs[i_c - w_sz]
                                cur_len = min(i_c + 1, w_sz)
                                if cur_len >= min_win_start:
                                    mg = min(mg, w_sum / cur_len)
                            br["min_gc"] = mg if mg < 1e20 else br["mean_conf"]
                        else:
                            br["min_gc"] = br["mean_conf"]
                return branches, stats
        finally:
            self._release_session_turn(session_key)

    def generate_stream(
        self,
        prompt_ids: list[int],
        max_new: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 0,
        tools: list[dict[str, Any]] | None = None,
        image_spans: list[dict[str, Any]] | None = None,
        pin_prefix: bool = False,
        ping_interval_s: float = 5.0,
    ):
        """Yield `('PING', None)`, `('TOK', (tid, delta))`, and `('DONE', stats_dict)`.
        Wave 55A + 58C: Starvation-bounded SessionAffinityScheduler + PREWARM_LEAF handoff,
        O(1) 8-token sliding-window detok, binary /dev/shm REQ_BIN (>4096 tok),
        SSE keep-alive PINGs during long prefills, and SIGUSR1 clean cancel + pipe drain on abort!
        """
        tools_wire = self._compile_dsml_tools_wire(tools)
        session_key = _session_key_from_tokens(prompt_ids)
        self._acquire_session_turn(session_key, prompt_ids)
        try:
            with self.lock:
                assert self.proc.stdin is not None and self.proc.stdout is not None
                if tools_wire != getattr(self, "_last_tools_wire", None):
                    self.proc.stdin.write(f"TOOLS {tools_wire}\n" if tools_wire else "TOOLS\n")
                    self.proc.stdin.flush()
                    ack = self.proc.stdout.readline().strip()
                    if ack != "OK_TOOLS":
                        raise RuntimeError(f"DeepStrix worker TOOLS handshake failed: {ack}")
                    self._last_tools_wire = tools_wire

                shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
                use_bin = len(prompt_ids) > 4096
                tok_bpath = ""
                if use_bin:
                    fd_t, tok_bpath = tempfile.mkstemp(prefix="dsv41_req_", suffix=".bin", dir=shm_dir)
                    with os.fdopen(fd_t, "wb") as tf:
                        array.array("i", prompt_ids).tofile(tf)
                    payload_str = tok_bpath
                else:
                    payload_str = ",".join(str(x) for x in prompt_ids)

                if image_spans:
                    img_specs: list[str] = []
                    for im in image_spans:
                        fd, bpath = tempfile.mkstemp(prefix="dsv41_vl_", suffix=".bin", dir=shm_dir)
                        with os.fdopen(fd, "wb") as bf:
                            bf.write(im["patches_bytes"])
                        img_specs.append(
                            f"{im['start_pos']} {im['n_vit_h']} {im['n_vit_w']} {im['n_llm_h']} {im['n_llm_w']} {bpath}"
                        )
                    cmd_name = "REQ_VL_BIN" if use_bin else "REQ_VL"
                    self.proc.stdin.write(
                        f"{cmd_name} {max_new} {self.eos_id} {temperature:.6f} {top_p:.6f} {int(top_k)} {int(seed)} "
                        f"{len(img_specs)} {' '.join(img_specs)} -- {payload_str}\n"
                    )
                else:
                    cmd_name = "REQ_BIN" if use_bin else "REQ"
                    self.proc.stdin.write(
                        f"{cmd_name} {max_new} {self.eos_id} {temperature:.6f} {top_p:.6f} {int(top_k)} {int(seed)} {payload_str}\n"
                    )
                self.proc.stdin.flush()

                # O(1) 8-token sliding-window incremental detokenizer (185x faster @ 16K!)
                win_ids: list[int] = []
                prev_win_text = ""
                finished = False
                try:
                    while True:
                        if ping_interval_s > 0.0 and hasattr(select, "select"):
                            rlist, _, _ = select.select([self.proc.stdout], [], [], ping_interval_s)
                            if not rlist:
                                yield ("PING", None)
                                continue
                        line = self.proc.stdout.readline()
                        if not line:
                            finished = True
                            raise RuntimeError("DeepStrix worker exited unexpectedly")
                        line = line.strip()
                        if line.startswith("TOK "):
                            tid = int(line[4:])
                            if len(win_ids) >= 8:
                                win_ids = win_ids[1:]
                                prev_win_text = self.tok.decode(win_ids, skip_special_tokens=False)
                            win_ids.append(tid)
                            cur_win_text = self.tok.decode(win_ids, skip_special_tokens=False)
                            delta = (
                                cur_win_text[len(prev_win_text) :]
                                if cur_win_text.startswith(prev_win_text)
                                else self.tok.decode([tid], skip_special_tokens=False)
                            )
                            prev_win_text = cur_win_text
                            yield ("TOK", (tid, delta))
                        elif line.startswith("DONE "):
                            finished = True
                            parts = line.split()
                            stats = {
                                "prompt_tokens": int(parts[1]),
                                "prefix_hit_tokens": int(parts[2]),
                                "generated_tokens": int(parts[3]),
                                "prefill_s": float(parts[4]),
                                "decode_s": float(parts[5]),
                                "avg_tokens_per_pass": float(parts[6]),
                            }
                            if pin_prefix:
                                self.proc.stdin.write("PIN_LAST 300\n")
                                self.proc.stdin.flush()
                                self.proc.stdout.readline()
                            yield ("DONE", stats)
                            return
                        elif line.startswith("ERR "):
                            finished = True
                            raise RuntimeError(f"Worker error: {line[4:]}")
                finally:
                    if not finished and self.proc.poll() is None:
                        # Clean SIGUSR1 cancel + drain stdout to DONE/ERR so IPC pipe NEVER desyncs!
                        try:
                            os.kill(self.proc.pid, signal.SIGUSR1)
                        except OSError:
                            pass
                        while True:
                            dline = self.proc.stdout.readline()
                            if not dline:
                                break
                            ds = dline.strip()
                            if ds.startswith("DONE ") or ds.startswith("ERR "):
                                break
        finally:
            self._release_session_turn(session_key)


def make_handler(
    worker: DeepStrixWorker,
    served_model: str,
    max_seq: int,
    default_temp: float,
    default_top_p: float,
    default_max_tokens: int | None,
):
    class ApiHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[DeepStrixHTTP] {self.address_string()} - {fmt % args}\n")

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key, anthropic-version")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_error(self, code: int, msg: str, err_type: str = "invalid_request_error") -> None:
            sys.stderr.write(f"[DeepStrixHTTP] ERROR {code} ({err_type}): {msg}\n")
            sys.stderr.flush()
            self._send_json(code, {"error": {"message": msg, "type": err_type, "code": code}})

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/health"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": "DeepStrix v0.0.2 (libiree.so + XDNA 2 NPU)",
                        "model": served_model,
                        "max_model_len": max_seq,
                        "encoder": "official encoding/encoding.py",
                        "default_sampling": {"temperature": default_temp, "top_p": default_top_p},
                        "scheduler": worker.scheduler_stats(),
                        "rehydration": worker.rehydration_cache.stats(),
                        "endpoints": ["/v1/chat/completions", "/v1/messages", "/v1/completions", "/v1/models"],
                    },
                )
                return
            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": served_model,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "HawgAuto/DeepStrix",
                                "max_model_len": max_seq,
                            }
                        ],
                    },
                )
                return
            self._send_error(404, f"Unknown endpoint: {path}", "not_found_error")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except Exception as ex:
                self._send_error(400, f"Invalid JSON body: {ex}")
                return

            if path == "/v1/chat/completions":
                self._handle_chat_completions(body)
            elif path == "/v1/messages":
                self._handle_anthropic_messages(body)
            elif path == "/v1/completions":
                self._handle_completions(body)
            else:
                self._send_error(404, f"Unknown endpoint: {path}", "not_found_error")

        def _parse_stop(self, stop_val: Any) -> list[str]:
            if stop_val is None:
                return []
            if isinstance(stop_val, str):
                return [stop_val]
            if isinstance(stop_val, list):
                return [str(x) for x in stop_val if x]
            return []

        def _parse_sampling(self, body: dict[str, Any]) -> tuple[float, float, int, int]:
            temp = default_temp if body.get("temperature") is None else float(body["temperature"])
            top_p = default_top_p if body.get("top_p") is None else float(body["top_p"])
            top_k = 0 if body.get("top_k") is None else int(body["top_k"])
            seed = 0 if body.get("seed") is None else int(body["seed"])
            return max(0.0, temp), min(1.0, max(1e-6, top_p)), max(0, top_k), max(0, seed)

        def _make_usage(self, stats: dict[str, Any], reasoning_text: str | None = None, reasoning_tokens: int | None = None) -> dict[str, Any]:
            pt = stats.get("prompt_tokens", 0)
            ct = stats.get("generated_tokens", 0)
            pf_s = stats.get("prefill_s", 0.0)
            dec_s = stats.get("decode_s", 0.0)
            pf_tps = (pt / pf_s) if pf_s > 0 else 0.0
            dec_tps = ((ct - 1) / dec_s) if dec_s > 0 and ct > 1 else 0.0
            r_toks = reasoning_tokens if reasoning_tokens is not None else (worker.count_tokens(reasoning_text) if reasoning_text else 0)
            return {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
                "prompt_tokens_details": {"cached_tokens": stats.get("prefix_hit_tokens", 0)},
                "completion_tokens_details": {"reasoning_tokens": r_toks},
                "timings": {
                    "prefill_s": round(pf_s, 4),
                    "prefill_tok_s": round(pf_tps, 1),
                    "decode_s": round(dec_s, 4),
                    "decode_tok_s": round(dec_tps, 2),
                    "avg_tokens_per_pass": round(stats.get("avg_tokens_per_pass", 1.0), 2),
                },
            }

        def _handle_chat_completions(self, body: dict[str, Any]) -> None:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_error(400, "`messages` must be a non-empty list")
                return

            tools = body.get("tools")
            ct_kwargs = body.get("chat_template_kwargs") or {}
            thinking_mode = body.get("thinking_mode", ct_kwargs.get("thinking_mode"))
            enable_thinking = body.get(
                "enable_thinking",
                body.get("thinking", ct_kwargs.get("enable_thinking", ct_kwargs.get("thinking"))),
            )
            reasoning_effort = body.get("reasoning_effort", ct_kwargs.get("reasoning_effort"))
            drop_thinking = body.get("drop_thinking", ct_kwargs.get("drop_thinking", True))
            response_format = body.get("response_format")

            rehydrate = bool(body.get("rehydrate_reasoning", True))
            chat_skey = _session_key_from_messages(messages)
            if rehydrate:
                messages = worker.rehydration_cache.rehydrate_messages(
                    messages, tools=tools, drop_thinking=bool(drop_thinking), session_key=chat_skey
                )

            try:
                prompt_ids, starts_in_thinking, t_mode, budget, image_spans = worker.encoder.encode_chat(
                    messages=messages,
                    tools=tools,
                    thinking_mode=thinking_mode,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    drop_thinking=bool(drop_thinking),
                    response_format=response_format,
                )
            except Exception as ex:
                self._send_error(400, f"Prompt encoding error: {ex}")
                return

            req_max = body.get("max_completion_tokens") or body.get("max_tokens")
            max_tokens = resolve_max_tokens(
                int(req_max) if req_max is not None else None,
                t_mode,
                budget,
                len(prompt_ids),
                max_seq,
                default_max_tokens,
            )
            temp, top_p, top_k, seed = self._parse_sampling(body)
            stop_strings = self._parse_stop(body.get("stop"))
            stream = bool(body.get("stream", False))
            req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            model_name = body.get("model") or served_model
            n_req = max(1, min(16, int(body.get("n", 1) or 1)))
            pt_cfg = body.get("parallel_thinking") if isinstance(body.get("parallel_thinking"), dict) else None

            if (n_req > 1 or pt_cfg is not None) and not stream and not image_spans:
                dc_mode = 1 if (pt_cfg and str(pt_cfg.get("mode", "")).startswith("deepconf")) else 0
                dc_keep = float(pt_cfg.get("keep_ratio", 0.25)) if pt_cfg else 0.25
                dc_win = int(pt_cfg.get("window_size", 128)) if pt_cfg else 128
                dc_warm = int(pt_cfg.get("warmup_tokens", 64)) if pt_cfg else 64
                branches, stats = worker.generate_best_of_n(
                    prompt_ids, n_req, max_tokens, temp, top_p, top_k, seed,
                    dc_mode=dc_mode, dc_keep_ratio=dc_keep, dc_window=dc_win, dc_warmup=dc_warm,
                )
                choices: list[dict[str, Any]] = []
                for idx_b, br in enumerate(branches):
                    raw_t = br["raw_text"]
                    stopped_u = False
                    for s in stop_strings:
                        if s in raw_t:
                            raw_t = raw_t.split(s, 1)[0]
                            stopped_u = True
                    parsed = parse_assistant_output(raw_t, starts_in_thinking, worker.encoder.ds_enc)
                    msg_b: dict[str, Any] = {"role": "assistant", "content": parsed["content"]}
                    if parsed["reasoning_content"] is not None:
                        msg_b["reasoning_content"] = parsed["reasoning_content"]
                    if parsed["tool_calls"]:
                        msg_b["tool_calls"] = parsed["tool_calls"]
                    fr = (
                        "deepconf_pruned"
                        if br["pruned"]
                        else ("tool_calls" if parsed["tool_calls"] else ("stop" if (br["hit_eos"] or stopped_u) else "length"))
                    )
                    choices.append({
                        "index": idx_b,
                        "message": msg_b,
                        "finish_reason": fr,
                        "deepconf": {
                            "mean_conf": round(float(br["mean_conf"]), 4),
                            "min_group_conf": round(float(br["min_gc"]), 4),
                            "tokens": len(br["tok_ids"]),
                        },
                    })
                # Confidence-weighted ranking / voting when parallel_thinking requests single best answer
                if pt_cfg and not bool(pt_cfg.get("return_all_branches", True)):
                    survivors = [c for c in choices if c["finish_reason"] != "deepconf_pruned"] or choices
                    vote_weights: dict[str, float] = {}
                    vote_rep: dict[str, dict[str, Any]] = {}
                    for c in survivors:
                        ans = (c["message"].get("content") or "").strip()
                        w = max(0.01, float(c["deepconf"]["mean_conf"]))
                        vote_weights[ans] = vote_weights.get(ans, 0.0) + w
                        if ans not in vote_rep or w > float(vote_rep[ans]["deepconf"]["mean_conf"]):
                            vote_rep[ans] = c
                    best_ans = max(vote_weights.items(), key=lambda kv: kv[1])[0]
                    winner = dict(vote_rep[best_ans])
                    winner["index"] = 0
                    choices = [winner]
                usage = self._make_usage(stats)
                usage["parallel_thinking"] = {
                    "n_branches": n_req,
                    "dc_mode": "deepconf_online" if dc_mode else "off",
                    "pruned_branches": stats.get("pruned_branches", 0),
                    "agg_decode_tok_s": stats.get("agg_tok_s", 0.0),
                }
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": choices,
                        "usage": usage,
                    },
                )
                return

            if stream:
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def send_sse(obj: dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                send_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                )
                parser = StreamingOutputParser(
                    starts_in_thinking, stop_strings, worker.think_close_id, worker.dsml_open_ids
                )
                stats: dict[str, Any] = {}
                hit_eos = False
                try:
                    for kind, val in worker.generate_stream(prompt_ids, max_tokens, temp, top_p, top_k, seed, tools=tools, image_spans=image_spans):
                        if kind == "PING":
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                        elif kind == "TOK":
                            tid, text_delta = val
                            if tid == worker.eos_id:
                                hit_eos = True
                                continue
                            for d in parser.feed(text_delta, tid=tid):
                                send_sse(
                                    {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [{"index": 0, "delta": d, "finish_reason": None}],
                                    }
                                )
                            if parser.stopped_by_user:
                                break
                        elif kind == "DONE":
                            stats = val
                    for d in parser.flush():
                        send_sse(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": d, "finish_reason": None}],
                            }
                        )

                    finish_reason = (
                        "tool_calls" if parser.tool_calls else ("stop" if (hit_eos or parser.stopped_by_user) else "length")
                    )
                    if parser.tool_calls or parser.reasoning_chunks:
                        worker.rehydration_cache.record(
                            parser.tool_calls,
                            "".join(parser.content_chunks).strip(),
                            "".join(parser.reasoning_chunks).strip(),
                            session_key=chat_skey,
                        )
                    final_chunk: dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                    stream_opts = body.get("stream_options") or {}
                    if stream_opts.get("include_usage", True) and stats:
                        final_chunk["usage"] = self._make_usage(stats, reasoning_tokens=parser.reasoning_tokens)
                    send_sse(final_chunk)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return

            raw_parts: list[str] = []
            stats = {}
            hit_eos = False
            for kind, val in worker.generate_stream(prompt_ids, max_tokens, temp, top_p, top_k, seed, tools=tools, image_spans=image_spans, ping_interval_s=0.0):
                if kind == "TOK":
                    tid, delta = val
                    if tid == worker.eos_id:
                        hit_eos = True
                        continue
                    raw_parts.append(delta)
                elif kind == "DONE":
                    stats = val

            raw_text = "".join(raw_parts)
            stopped_user = False
            for s in stop_strings:
                if s in raw_text:
                    raw_text = raw_text.split(s, 1)[0]
                    stopped_user = True
            parsed = parse_assistant_output(raw_text, starts_in_thinking, worker.encoder.ds_enc)

            msg: dict[str, Any] = {"role": "assistant", "content": parsed["content"]}
            if parsed["reasoning_content"] is not None:
                msg["reasoning_content"] = parsed["reasoning_content"]
            if parsed["tool_calls"]:
                msg["tool_calls"] = parsed["tool_calls"]
            if parsed["tool_calls"] or parsed["reasoning_content"]:
                worker.rehydration_cache.record(
                    parsed["tool_calls"], parsed["content"], parsed["reasoning_content"], session_key=chat_skey
                )

            finish_reason = (
                "tool_calls" if parsed["tool_calls"] else ("stop" if (hit_eos or stopped_user) else "length")
            )
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                    "usage": self._make_usage(stats, parsed["reasoning_content"]),
                },
            )

        def _handle_anthropic_messages(self, body: dict[str, Any]) -> None:
            """Anthropic `/v1/messages` API (Claude Code drop-in via ANTHROPIC_BASE_URL!)."""
            messages, tools = anthropic_to_openai_messages(body)
            if not messages:
                self._send_error(400, "`messages` must be a non-empty list")
                return

            thinking_cfg = body.get("thinking")
            enable_thinking: bool | None = None
            if isinstance(thinking_cfg, dict):
                enable_thinking = thinking_cfg.get("type") != "disabled"
            elif isinstance(thinking_cfg, bool):
                enable_thinking = thinking_cfg
            reasoning_effort = body.get("reasoning_effort")

            rehydrate = bool(body.get("rehydrate_reasoning", True))
            anth_skey = _session_key_from_messages(messages)
            anth_drop_thinking = bool(body.get("drop_thinking", True))
            if rehydrate:
                messages = worker.rehydration_cache.rehydrate_messages(
                    messages, tools=tools, drop_thinking=anth_drop_thinking, session_key=anth_skey
                )

            try:
                prompt_ids, starts_in_thinking, t_mode, budget, image_spans = worker.encoder.encode_chat(
                    messages=messages,
                    tools=tools,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    drop_thinking=anth_drop_thinking,
                )
            except Exception as ex:
                self._send_error(400, f"Prompt encoding error: {ex}")
                return

            req_max = body.get("max_tokens")
            max_tokens = resolve_max_tokens(
                int(req_max) if req_max is not None else None,
                t_mode,
                budget,
                len(prompt_ids),
                max_seq,
                default_max_tokens,
            )
            temp, top_p, top_k, seed = self._parse_sampling(body)
            stop_strings = self._parse_stop(body.get("stop_sequences"))
            pin_prefix = anthropic_has_ephemeral_cache_control(body)
            stream = bool(body.get("stream", False))
            msg_id = f"msg_{uuid.uuid4().hex[:24]}"
            model_name = body.get("model") or served_model

            if stream:
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def send_ev(event: str, data: dict[str, Any]) -> None:
                    self.wfile.write(f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                send_ev(
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "content": [],
                            "model": model_name,
                            "stop_reason": None,
                            "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                        },
                    },
                )
                parser = StreamingOutputParser(
                    starts_in_thinking, stop_strings, worker.think_close_id, worker.dsml_open_ids
                )
                stats: dict[str, Any] = {}
                hit_eos = False
                block_idx = -1
                open_block_type: str | None = None

                def close_block() -> None:
                    nonlocal open_block_type
                    if open_block_type is not None:
                        send_ev("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                        open_block_type = None

                def emit_delta(d: dict[str, Any]) -> None:
                    nonlocal block_idx, open_block_type
                    if "reasoning_content" in d:
                        if open_block_type != "thinking":
                            close_block()
                            block_idx += 1
                            open_block_type = "thinking"
                            send_ev(
                                "content_block_start",
                                {"type": "content_block_start", "index": block_idx, "content_block": {"type": "thinking", "thinking": ""}},
                            )
                        send_ev(
                            "content_block_delta",
                            {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": d["reasoning_content"]}},
                        )
                    elif "content" in d:
                        if open_block_type != "text":
                            close_block()
                            block_idx += 1
                            open_block_type = "text"
                            send_ev(
                                "content_block_start",
                                {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}},
                            )
                        send_ev(
                            "content_block_delta",
                            {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": d["content"]}},
                        )
                    elif "tool_calls" in d:
                        close_block()
                        for tc in d["tool_calls"]:
                            block_idx += 1
                            fn = tc["function"]
                            send_ev(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": block_idx,
                                    "content_block": {"type": "tool_use", "id": tc["id"], "name": fn["name"], "input": {}},
                                },
                            )
                            send_ev(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": block_idx,
                                    "delta": {"type": "input_json_delta", "partial_json": fn["arguments"]},
                                },
                            )
                            send_ev("content_block_stop", {"type": "content_block_stop", "index": block_idx})

                try:
                    for kind, val in worker.generate_stream(prompt_ids, max_tokens, temp, top_p, top_k, seed, tools=tools, image_spans=image_spans, pin_prefix=pin_prefix):
                        if kind == "PING":
                            send_ev("ping", {"type": "ping"})
                        elif kind == "TOK":
                            tid, text_delta = val
                            if tid == worker.eos_id:
                                hit_eos = True
                                continue
                            for d in parser.feed(text_delta, tid=tid):
                                emit_delta(d)
                            if parser.stopped_by_user:
                                break
                        elif kind == "DONE":
                            stats = val
                    for d in parser.flush():
                        emit_delta(d)
                    close_block()

                    stop_reason = (
                        "tool_use" if parser.tool_calls else ("end_turn" if (hit_eos or parser.stopped_by_user) else "max_tokens")
                    )
                    if parser.tool_calls or parser.reasoning_chunks:
                        worker.rehydration_cache.record(
                            parser.tool_calls,
                            "".join(parser.content_chunks).strip(),
                            "".join(parser.reasoning_chunks).strip(),
                            session_key=anth_skey,
                        )
                    send_ev(
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                            "usage": {
                                "input_tokens": stats.get("prompt_tokens", len(prompt_ids)),
                                "cache_read_input_tokens": stats.get("prefix_hit_tokens", 0),
                                "output_tokens": stats.get("generated_tokens", 0),
                            },
                        },
                    )
                    send_ev("message_stop", {"type": "message_stop"})
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return

            raw_parts: list[str] = []
            stats = {}
            hit_eos = False
            for kind, val in worker.generate_stream(prompt_ids, max_tokens, temp, top_p, top_k, seed, tools=tools, image_spans=image_spans, pin_prefix=pin_prefix, ping_interval_s=0.0):
                if kind == "TOK":
                    tid, delta = val
                    if tid == worker.eos_id:
                        hit_eos = True
                        continue
                    raw_parts.append(delta)
                elif kind == "DONE":
                    stats = val

            raw_text = "".join(raw_parts)
            stopped_user = False
            for s in stop_strings:
                if s in raw_text:
                    raw_text = raw_text.split(s, 1)[0]
                    stopped_user = True
            parsed = parse_assistant_output(raw_text, starts_in_thinking, worker.encoder.ds_enc)

            blocks: list[dict[str, Any]] = []
            if parsed["reasoning_content"]:
                blocks.append({"type": "thinking", "thinking": parsed["reasoning_content"]})
            if parsed["content"]:
                blocks.append({"type": "text", "text": parsed["content"]})
            for tc in parsed["tool_calls"]:
                fn = tc["function"]
                try:
                    inp = json.loads(fn["arguments"])
                except Exception:
                    inp = {"raw": fn["arguments"]}
                blocks.append({"type": "tool_use", "id": tc["id"], "name": fn["name"], "input": inp})
            if parsed["tool_calls"] or parsed["reasoning_content"]:
                worker.rehydration_cache.record(
                    parsed["tool_calls"], parsed["content"], parsed["reasoning_content"], session_key=anth_skey
                )

            stop_reason = "tool_use" if parsed["tool_calls"] else ("end_turn" if (hit_eos or stopped_user) else "max_tokens")
            self._send_json(
                200,
                {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": blocks,
                    "model": model_name,
                    "stop_reason": stop_reason,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": stats.get("prompt_tokens", len(prompt_ids)),
                        "cache_read_input_tokens": stats.get("prefix_hit_tokens", 0),
                        "output_tokens": stats.get("generated_tokens", 0),
                    },
                },
            )

        def _handle_completions(self, body: dict[str, Any]) -> None:
            prompt = body.get("prompt")
            if isinstance(prompt, list):
                prompt = prompt[0] if prompt else ""
            if not isinstance(prompt, str) or not prompt:
                self._send_error(400, "`prompt` must be a non-empty string")
                return

            prompt_ids = worker.encode_raw(prompt)
            req_max = body.get("max_tokens")
            max_tokens = resolve_max_tokens(
                int(req_max) if req_max is not None else 256, "chat", 75, len(prompt_ids), max_seq, default_max_tokens
            )
            temp, top_p, top_k, seed = self._parse_sampling(body)
            stop_strings = self._parse_stop(body.get("stop"))
            stream = bool(body.get("stream", False))
            req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            model_name = body.get("model") or served_model

            if stream:
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def send_sse(obj: dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                stats: dict[str, Any] = {}
                hit_eos = False
                try:
                    for kind, val in worker.generate_stream(prompt_ids, max_tokens, temp, top_p, top_k, seed):
                        if kind == "PING":
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                        elif kind == "TOK":
                            tid, delta = val
                            if tid == worker.eos_id:
                                hit_eos = True
                                continue
                            send_sse(
                                {
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                                }
                            )
                        elif kind == "DONE":
                            stats = val
                    send_sse(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": "", "finish_reason": "stop" if hit_eos else "length"}],
                            "usage": self._make_usage(stats),
                        }
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return

            raw_parts = []
            stats = {}
            hit_eos = False
            for kind, val in worker.generate_stream(prompt_ids, max_tokens, temp, top_p, top_k, seed, ping_interval_s=0.0):
                if kind == "TOK":
                    tid, delta = val
                    if tid == worker.eos_id:
                        hit_eos = True
                        continue
                    raw_parts.append(delta)
                elif kind == "DONE":
                    stats = val
            text = "".join(raw_parts)
            stopped = False
            for s in stop_strings:
                if s in text:
                    text = text.split(s, 1)[0]
                    stopped = True
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": text, "finish_reason": "stop" if (hit_eos or stopped) else "length"}],
                    "usage": self._make_usage(stats),
                },
            )

    return ApiHandler


def main() -> None:
    ap = argparse.ArgumentParser(
        description="DeepStrix OpenAI & Anthropic/Claude-Code Server (DeepSeek-V4.1-Flash-1214, 100% lossless)"
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--served-model-name", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--default-temperature", type=float, default=1.0, help="DeepSeek-V4.1 official default: 1.0")
    ap.add_argument("--default-top-p", type=float, default=1.0, help="DeepSeek-V4.1 official default: 1.0")
    ap.add_argument("--default-max-tokens", type=int, default=0, help="0 = deepseek-recipe smart budget (8K/64K/128K)")

    # Engine flags forwarded to `build/dsv41-fullbox --worker`
    ap.add_argument("--model", default="./DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--bin", default="./build/dsv41-fullbox")
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--engram-meta", default="./build/engram_meta.bin")
    ap.add_argument("--packed-dirs", default="")
    ap.add_argument("--cache-gib", type=float, default=0.0)
    ap.add_argument("--headroom-gib", type=float, default=10.0)
    ap.add_argument("--engram-cache-mb", type=int, default=1024)
    ap.add_argument("--max-seq", type=int, default=1048576, help="Context window (DeepSeek default: 1M)")
    ap.add_argument("--prefix-cache-mb", type=int, default=512)
    ap.add_argument("--kv-cache-dir", default="")
    ap.add_argument("--prefill-chunk", type=int, default=16384)
    ap.add_argument("--io-qd", type=int, default=64)
    ap.add_argument("--load-hot-experts", default="")
    ap.add_argument("--save-hot-experts", default="")
    ap.add_argument("--npu-leads", type=int, default=2)
    ap.add_argument("--dspark-max-k", type=int, default=5)
    ap.add_argument("--no-dspark", action="store_true")
    ap.add_argument("--no-dspark-slab", action="store_true")
    ap.add_argument("--no-sam", action="store_true")
    ap.add_argument("--no-npu", action="store_true")
    ap.add_argument("--no-npu-router", action="store_true")
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--enable-vision", action="store_true", help="Preload ~929 MiB BF16 ViT+Aligner at boot")
    ap.add_argument("--repo-index", default="", help="Index a local code repo into <=40 MiB CPU Repo-SAM (TVD=0)")
    ap.add_argument(
        "--affinity-max-wait",
        type=float,
        default=15.0,
        help="Starvation bound (s) for Wave 58C SessionAffinityScheduler (0 = pure FIFO)",
    )
    args = ap.parse_args()

    cmd = [
        args.bin,
        "--worker",
        "--model", args.model,
        "--build-dir", args.build_dir,
        "--engram-meta", args.engram_meta,
        "--headroom-gib", str(args.headroom_gib),
        "--engram-cache-mb", str(args.engram_cache_mb),
        "--max-seq", str(args.max_seq),
        "--prefix-cache-mb", str(args.prefix_cache_mb),
        "--prefill-chunk", str(args.prefill_chunk),
        "--io-qd", str(args.io_qd),
        "--npu-leads", str(args.npu_leads),
        "--dspark-max-k", str(args.dspark_max_k),
    ]
    if args.cache_gib > 0:
        cmd += ["--cache-gib", str(args.cache_gib)]
    if args.packed_dirs:
        cmd += ["--packed-dirs", args.packed_dirs]
    if args.kv_cache_dir:
        cmd += ["--kv-cache-dir", args.kv_cache_dir]
    if args.load_hot_experts:
        cmd += ["--load-hot-experts", args.load_hot_experts]
    if args.save_hot_experts:
        cmd += ["--save-hot-experts", args.save_hot_experts]
    if args.no_dspark:
        cmd.append("--no-dspark")
    if args.no_dspark_slab:
        cmd.append("--no-dspark-slab")
    if args.no_sam:
        cmd.append("--no-sam")
    if args.no_npu:
        cmd.append("--no-npu")
    if args.no_npu_router:
        cmd.append("--no-npu-router")
    if args.no_prefetch:
        cmd.append("--no-prefetch")
    if args.no_prefix_cache:
        cmd.append("--no-prefix-cache")
    if args.enable_vision:
        cmd.append("--enable-vision")

    worker = DeepStrixWorker(cmd, args.model, affinity_max_wait_s=args.affinity_max_wait)
    if args.repo_index:
        threading.Thread(target=worker.load_repo_index, args=(args.repo_index,), daemon=True).start()
    handler = make_handler(
        worker,
        args.served_model_name,
        args.max_seq,
        args.default_temperature,
        args.default_top_p,
        args.default_max_tokens if args.default_max_tokens > 0 else None,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)

    def _shutdown(signum: int, _frame: Any) -> None:
        sys.stderr.write(f"\n[DeepStrixServer] Signal {signum}, shutting down...\n")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    sys.stderr.write(
        f"[DeepStrixServer] Listening on http://{args.host}:{args.port} "
        f"(OpenAI /v1/chat/completions + Anthropic /v1/messages + /v1/completions + /v1/models | "
        f"defaults: temp={args.default_temperature}, top_p={args.default_top_p}, max_seq={args.max_seq})\n"
    )
    sys.stderr.flush()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        worker.close()


if __name__ == "__main__":
    main()
