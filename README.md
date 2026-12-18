# DeepStrix (`v0.0.2`)

Run the official **DeepSeek-V4.1-Flash-1214 (763B)** checkpoint on AMD Strix Halo without re-quantizing its weights. DeepStrix streams experts from NVMe and uses `libiree.so` to drive the RDNA 3.5 GPU and XDNA 2 NPU. The native runtime does not link HIP, HSA or XRT.

## What's new in v0.0.2

- **Faster long prompts.** With XDNA 2 helping the GPU, DeepStrix processed a 64K prompt at **867.7 tok/s**, up from 846.4 tok/s in the same test without shared-expert offload.
- **Image input.** Send images alongside text through the OpenAI or Anthropic API.
- **[Agent swarms and concurrent serving](#agent-swarms-and-concurrent-serving).** Agents share one loaded model. The server queues requests and can reuse session state from disk.
- **[Best-of-N and DeepConf](#best-of-n-and-deepconf).** Generate up to 16 answers in parallel from one prompt and optionally stop weaker branches early.

[Quick start](#quick-start) · [Release notes and test conditions](RELEASE_NOTES_v0.0.2.md) · [Previous release](RELEASE_NOTES_v0.0.1.md)

## Performance on Strix Halo

Measured during v0.0.2 development on a GMKtec EVO-X2 (Ryzen AI Max+ 395, 128 GB LPDDR5X-8000). Timings exclude model startup and HTTP queue time.

### Single-stream prefill

**8K: 480.7 tok/s cold, 767.9 tok/s warm.** Both turns processed all 8,192 tokens. The second turn reused experts in memory, not a cached prompt. Every prefill run in this table reported `prefix_hit=0`.

| Prompt tokens | Test | Prefill (tok/s) | Time |
|---:|---|---:|---:|
| 8,192 | Cold · Wave 52 | **480.7** | 17.04 s |
| 8,192 | Warm · Wave 52 | **767.9** | 10.67 s |
| 32,768 | Cold · Wave 52 | **709.3** | 46.19 s |
| 32,766 | Cold · Wave 56B | **743.0** | 44.10 s |
| 65,532 | Cold · Wave 52 | **835.0** | 78.49 s |
| 65,532 | GPU shared experts · Wave 60 | **846.4** | 77.42 s |
| 65,532 | XDNA 2 shared-expert offload · Wave 60 | **867.7** | 75.52 s |

**Cold** means the first turn after model load. **Warm** means a repeat in the same process. Only the 8K rows form a cold/warm pair. The last two rows compare offload settings on the same 64K prompt: the NPU saved **1.90 seconds** in that run, with identical 16-token greedy output.

### Single-stream decode

| Prompt | Cold (tok/s) | Warm (tok/s) | Tokens timed per turn |
|---|---:|---:|---:|
| Code, 83 tokens · DSpark | 11.11 | **22.59** | 54 |
| Short prompt, 132 tokens · no drafting | 9.55 | **13.69** | 31 |

Prefill produces the first output token. Decode measures the tokens that follow. These short prompts test generation speed, not sustained prefill. The warm 132-token turn reused 128 prompt tokens; the code run reused none.

### Best-of-N decode

| Branches | Aggregate decode (tok/s) | Time per pass |
|---:|---:|---:|
| 8 | 63.10 | 126.8 ms |
| 16 | 78.09 | 204.9 ms |

These rates count tokens across all branches of one prompt, not the speed of one answer. Each run used the second turn of a 132-token prompt, greedy decoding and 32 output tokens per branch with pruning off.

> **Scaling with a 2nd NVMe drive:** `dsv41-repack` and `ExpertCache` natively support multi-drive round-robin striping via `--packed-dirs dir0,dir1,...` (~2× cold-miss SSD bandwidth, automatically raising `pred_max_inflight` from `2` to `4`!).

---

## Architecture Highlights

```
+-----------------------------------------------------------------------------+
|   serve_dsv41.py — Zero-Jinja2 / Zero-PyTorch OpenAI + Anthropic Server     |
|   /v1/chat/completions | /v1/messages (Claude Code!) | /v1/completions      |
|   Official <model>/encoding/encoding.py (special_spans injection defense)   |
|   DSML parallel tool calling | <think> reasoning_content | temp=1.0 top_p=1 |
+-----------------------------------------------------------------------------+
                                      | Persistent line-IPC (--worker)
+-----------------------------------------------------------------------------+
|                        DeepStrix (Pure libiree.so)                          |
|                 ZERO HIP  |  ZERO ROCm Runtime  |  ZERO XRT                 |
+-------------------------------------+---------------------------------------+
|   AMD gfx1151 RDNA 3.5 GPU (40 CU)  |   AMD XDNA 2 AIE2P NPU (32 cores)     |
| - 452 audited Wave32 kernels        | - 5-layer INT8 router lookahead       |
| - WMMA and VOPD matrix kernels      | - 3-term BFP16EBS8 shared experts     |
| - DSpark and Deep-SAM drafting      | - 8 columns with 4 cores each         |
| - Vision transformer and aligner    +---------------------------------------+
| - Packed KV and indexer keys        |   NVMe + Zen 5 CPU                    |
| - Shared-prefix parallel decode     | - Expert streaming and D4KV v3 slabs  |
| - Block bounds for exact selection  | - Async packing and activation        |
+-------------------------------------+---------------------------------------+
```

### Key Innovations
- **100% Pure `libiree.so` Unified Runtime:** Single process opens `amdgpu://0` and `xdna://0?columns=8` directly with zero-copy `HOST_POINTER` imports of `mmap(MADV_NOHUGEPAGE)` NVMe buffers, coherent `glc` descriptors (preventing stale L0/L1/L2 cache lines across NVMe refills), and reusable GPU command buffers (`ldd` verified zero HIP/ROCm/HSA/XRT).
- **GPU audit:** [`audit_isa.py`](audit_isa.py) checked all 452 Wave32 kernels across `ops.hsaco` (189), `mxfp4.hsaco` (88) and `fp8.hsaco` (175). All three reported `w64=0 spills=0 priv=0 scratch_ops=0 v_div_ops=0`.
- **Shared-expert prefill:** `TriSiliconScheduler` can overlap two NPU projections with GPU MoE work and CPU activation processing. It tracks NPU work time separately from queue waits.
- **OpenAI & Anthropic/Claude-Code API Server (`serve_dsv41.py`) — Zero `jinja2`, Zero PyTorch:**
  - Directly loads DeepSeek's authoritative `<model>/encoding/encoding.py` (`encode_messages`, `parse_message_from_completion_text`, and `special_spans`-protected `tokenize_prompt()` so user messages / tool outputs containing literal `<｜Assistant｜>` or `<｜DSML｜ calls>` can **never** inject control tokens!).
  - Python standard library, `tokenizers` and NumPy, plus Pillow for images. No FastAPI, Jinja2 or PyTorch required by the server.
  - Ships **DeepSeek-V4.1 official recommended defaults** (`temperature=1.0, top_p=1.0`, `max_seq=1048576`, `reasoning_effort="high"`), `deepseek-recipe`-style `resolve_max_tokens`, `completion_tokens_details.reasoning_tokens`, incremental `<think>` + parallel `<｜DSML｜ calls>` streaming SSE parser, and a native **Anthropic `/v1/messages`** endpoint (`thinking`, `tool_use`, `tool_result`) ready for **Claude Code** via `ANTHROPIC_BASE_URL`!
- **Exact `TVD = 0` Stochastic Speculative Decoding (`Graft` Deep-SAM-1M `T=8` + DSpark + Token Recycling):**
  - Supports both deterministic lossless greedy (`temperature=0`) AND **exact `TVD = 0` stochastic sampling** (`temperature`, `top_p`, `top_k`, `seed`) using mathematically exact speculative residual rejection sampling (accept draft token `d` with probability `p(d)`; on rejection, sample from exact residual `p(x)/(1-p(d))` for `x != d`!).
  - 3-regime `Graft` (`arXiv:2605.20104`) hybridizer + `Deep-SAM-1M` (`T=8` long-context verification) + `<1 MiB` Token Recycling (`arXiv:2408.08696`) + 384-expert GPU-direct DSpark slab + Q4 Markov head + 2-stage certified lossless 6-bit/4-bit LM head.
- **Long context:** three half-rate pools and one full-rate pool use 288 bytes per compressed KV slot and 68 bytes per index key. At 1,048,576 positions that is about 890 MiB for these two arrays, plus about 20 MiB for block bounds. RoPE uses precomputed frequencies rather than a context-sized table. This is not the total runtime footprint.

---

## Quick Start

### 1. Prerequisites
- **Hardware:** AMD Strix Halo (`gfx1151`, 128 GB unified memory recommended). Allow at least 750 GiB of free NVMe space plus working room if retaining both the official checkpoint and packed experts.
- **Toolchain:** C++20 `g++`, `hipcc` and `clang-offload-bundler` for GPU code generation, compatible IREE AMD HAL headers and `libiree.so`. XDNA 2 requires a compatible `loom-compile` with AIE2P support. Set `LOOM_COMPILE` to the executable path if needed.
- **Python:** install `numpy` and `tokenizers` for the HTTP server and `Pillow` for image inputs.
- **Official Weights:** Download [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) in full official precision (includes authoritative `encoding/encoding.py`).

### 2. Build & Verify ISA + Zero-HIP/XRT
```bash
# Point IREE_INC_SRC / IREE_INC_BUILD / IREE_LIB_DIR to your libiree installation
# Build from a clean checkout. The default target detects loom-compile.
make -j3
make xdna       # Require both XDNA 2 modules (router and shared-expert prefill)
make audit      # Check all three GPU code objects
make check-ldd  # Check native runtime dependencies
python3 -m unittest discover -s tests
```

### 3. Generate Engram Metadata & Losslessly Repack Experts (One-Time)
```bash
python3 gen_engram_meta.py /path/to/DeepSeek-V4.1-Flash-1214 build/engram_meta.bin

# Single-drive or multi-drive lossless 2-bit-palette repack:
./build/dsv41-repack /path/to/DeepSeek-V4.1-Flash-1214 /path/to/dsv41-packed
```

### 4. Run the OpenAI & Anthropic/Claude-Code API Server (`serve_dsv41.py`)
```bash
# Launch persistent server (OpenAI /v1/chat/completions + Anthropic /v1/messages + /v1/completions):
# Uses official <model>/encoding/encoding.py (ZERO jinja2 / ZERO PyTorch!)
# Defaults to DeepSeek-V4.1 official recommended sampling: temperature=1.0, top_p=1.0, 1M context!
python3 serve_dsv41.py \
  --host 127.0.0.1 --port 8000 \
  --model /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-meta build/engram_meta.bin \
  --packed-dirs /path/to/dsv41-packed \
  --cache-gib 0 --engram-cache-mb 512 --headroom-gib 10 \
  --max-seq 1048576 --npu-leads 2

# Use directly with Claude Code (native Anthropic /v1/messages + thinking + tool_use!):
ANTHROPIC_BASE_URL=http://localhost:8000 \
ANTHROPIC_AUTH_TOKEN=deepstrix \
claude --model deepseek-ai/DeepSeek-V4.1-Flash-1214

# Or send an OpenAI-compatible chat request (add "stream": true for SSE):
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "messages": [{"role": "user", "content": "What is 17 * 23?"}],
    "reasoning_effort": "high"
  }'
```

The server listens on loopback by default and does not authenticate clients. Put authentication and request limits in front of it before sharing. Load only trusted checkpoints: the server imports the model's Python encoder.

**Image input:** send inline base64 in an OpenAI `image_url` data URI or an Anthropic `image.source` block. `--enable-vision` preloads the encoder instead of waiting for the first image. Only set `DSV41_TRUST_IMAGE_LOCATIONS=1` for trusted callers: it permits reading local paths and making HTTP(S) requests from the server.

#### Agent swarms and concurrent serving

For a **swarm** with a planner, coder and reviewer, point all three clients at the same server. Send each agent’s history in its own request to `/v1/chat/completions` or `/v1/messages`. Your application assigns roles, runs tools and passes results between agents. DeepStrix keeps one model loaded and can reuse matching prompt blocks and prefetch experts when switching sessions.

**Concurrent serving** means the HTTP server accepts overlapping requests, but one native worker runs one request at a time. If a planner is running while a reviewer and a planner follow-up arrive, the follow-up can go first to reuse cached state. At each handoff, the oldest request takes priority once it has waited 15 seconds. This does not interrupt an active generation or guarantee a 15-second response. Set `--affinity-max-wait 0` for strict arrival order.

The scheduler matches the first 128 prompt tokens (up to 32 for shorter prompts), not client identities. Inspect `scheduler` in `GET /health` for queue depth (`queued_waiters`), affinity hits, fairness overrides and prewarm hints.

#### Best-of-N and DeepConf

For **several answers to one prompt**, send one non-streaming, text-only `POST /v1/chat/completions` request. Set `n` from 1 to 16. The engine processes the prompt once, then decodes the branches together, each with its own continuation. Use a positive temperature for variety; greedy branches can repeat the same answer. Streaming and image requests use the single-answer path.

- **Compare candidates yourself:** use `"n": 8` and omit `parallel_thinking`. The response contains eight `choices` without pruning.
- **Return one answer:** add `"parallel_thinking": {"return_all_branches": false}`. The server groups identical answer text after trimming whitespace and sums the branches’ confidence weights. It returns the strongest representative of the winning group. This is a vote, not a correctness check.
- **Stop weaker branches early:** add `"mode": "deepconf_online"` inside `parallel_thinking`. After warmup, DeepConf checks rolling confidence and can retire weaker branches. With eight branches and `keep_ratio: 0.25`, pruning alone will not reduce the batch below two. Branches can still finish normally.

This example combines early stopping with a single winning answer:

```json
{
  "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
  "messages": [{"role": "user", "content": "What is 17 * 23? Return just the integer."}],
  "temperature": 1.0,
  "max_tokens": 512,
  "n": 8,
  "stream": false,
  "parallel_thinking": {
    "mode": "deepconf_online", "keep_ratio": 0.25,
    "window_size": 128, "warmup_tokens": 64, "return_all_branches": false
  }
}
```

Check `usage.parallel_thinking` for `n_branches`, `pruned_branches` and `agg_decode_tok_s`. Set `return_all_branches` to `true` to inspect individual choices, including partial answers marked `finish_reason: "deepconf_pruned"`. The CLI supports `--n`, `--deepconf`, `--dc-keep`, `--dc-win` and `--dc-warmup`.

### 5. Run Standalone CLI Benchmarks & Inference
```bash
# Short/medium context with Graft Deep-SAM + DSpark speculative decoding:
./build/dsv41-fullbox \
  --model /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-meta build/engram_meta.bin \
  --packed-dirs /path/to/dsv41-packed \
  --cache-gib 85 --max-seq 32768 --npu-leads 2 --dspark-max-k 5 \
  --tokens-file prompt.txt --max-new 256 --turns 1

# Max-capacity 128 GB Strix Halo (100 GiB ExpertCache + 1M KV + RWF_DONTCACHE Engram):
# Use only on a dedicated host after checking available memory and saving a hot-expert list.
./build/dsv41-fullbox \
  --model /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-meta build/engram_meta.bin \
  --packed-dirs /path/to/dsv41-packed \
  --load-hot-experts /path/to/hot_experts_default.bin \
  --cache-gib 100 --engram-cache-mb 256 --headroom-gib 0 \
  --max-seq 1048576 --npu-leads 2 \
  --tokens-file prompt.txt --max-new 64 --turns 2
```

---

## Configuration & Tuning Reference

Run `./build/dsv41-fullbox --help` or `python3 serve_dsv41.py --help` at any time to see the complete flag list.

### Memory planning

Start with `--cache-gib 0` and leave headroom for the OS. The expert cache shares RAM with resident weights, the Engram and prefix caches, context buffers, prefill scratch and optional features. Extra branches need private suffix storage. Vision adds roughly 929 MiB for weights when loaded. Check the actual allocation log before raising the cache budget.

`--headroom-gib 0` removes the safety margin. The high-memory examples below are tuning starting points, not guaranteed fits. `bash tools/tune_hawg.sh --status` inspects the host. Do not run the helper without an argument: its default is `--apply`, which changes swap, memory policy, disk read-ahead and device permissions system-wide.

### Memory configuration examples

| Hardware / Goal | Recommended Flags | Behavior |
|---|---|---|
| **128 GB — Max `100 GiB` Decode Cache + `1M` Context** | `--cache-gib 100 --engram-cache-mb 256 --headroom-gib 0 --max-seq 1048576` | **`~5,354+` preloaded expert slots** + `1M` KV + `RWF_DONTCACHE` Engram (`~2.5 GiB` OS floor, zero swap!) |
| **128 GB — Production API Server (`serve_dsv41.py`)** | `--cache-gib 94 --engram-cache-mb 512 --headroom-gib 0 --max-seq 1048576` | **`5,178` expert slots** + `1M` KV + `O(1)` `1.80 GiB` prefill headroom for long-context API sessions |
| **128 GB — 64K prefill comparison** | `--cache-gib 80 --max-seq 70000 --prefill-chunk 16384 --no-dspark --no-sam` | Use the same prompt with `DSV41_NPU_PREFILL=1` and `0`. |
| **128 GB — Balanced Default (Desktop + Apps)** | `--cache-gib 0 --headroom-gib 12 --engram-cache-mb 1024 --max-seq 65536` | Auto-sizes ExpertCache to `MemAvailable - 12 GiB` with safe desktop headroom |
| **96 GB Strix Halo** | `--cache-gib 68 --engram-cache-mb 512 --headroom-gib 6 --max-seq 131072` | `~4,000` cached experts + `128K` KV + `64K` Layer-First headroom |
| **64 GB Strix Halo** | `--cache-gib 38 --engram-cache-mb 512 --headroom-gib 4 --max-seq 65536` | `~2,200` cached experts (or add `--no-dspark-slab` to reclaim `+6.5 GiB` for main experts) |

### Sampling, Server & Protocol Knobs (`v0.0.2`)

| Flag | Default | Description |
|---|---:|---|
| `--temperature <T>` | `0.0` (CLI) / `1.0` (API) | Sampling temperature (`0.0` = exact greedy; `1.0` = DeepSeek-V4.1 official default via exact `TVD=0` residual rejection sampling!). |
| `--top-p <P>` | `1.0` | Nucleus sampling cumulative probability threshold (`1.0` = DeepSeek-V4.1 official default). |
| `--top-k <K>` | `0` (off) | Optional top-K truncation (`0` = disabled). |
| `--seed <S>` | `0` (random) | Deterministic SplitMix64 RNG seed for reproducible stochastic `TVD=0` runs. |
| `--worker` | *(CLI mode)* | Persistent line-IPC worker mode used by `serve_dsv41.py` (keeps ExpertCache, DSpark slab & PrefixKV hot across requests). |
| `--default-max-tokens <N>` | *(smart)* | Override `serve_dsv41.py`'s `deepseek-recipe`-style `resolve_max_tokens` (`8K` chat / `64K` thinking / `128K` max effort). |

### Memory, Cache & Context Knobs

| Flag | Default | Description |
|---|---:|---|
| `--cache-gib <GiB>` | `0` (auto) | Total unified RAM budget for `ExpertCache` (when DSpark slab is enabled and `>= 20 GiB`, `6.5 GiB` is reserved for the 384-expert GPU-direct DSpark slab and the rest goes to main routed experts). |
| `--headroom-gib <GiB>` | `10.0` | Clamps `--cache-gib` to `MemAvailable - headroom`. Set **`0`** to build directly to physical RAM limits with no clamp. |
| `--engram-cache-mb <MiB>` | `1024` | Size of the `O(1)` BF16 Engram (PLE N-gram) LRU cache in MiB (`256`–`512` ideal with `94–100 GiB` cache; `2048` = 4M rows -> `98–99.9%` hit+dedup). |
| `--max-seq <tokens>` | `8192` (`1M` API) | Context limit up to 1,048,576 positions. Reserve space for generated tokens. |
| `--prefix-cache-mb <MiB>` | `512` | In-RAM Block-128 BLAKE3-128 prefix KV ring cache budget. |
| `--kv-cache-dir <dir>` | *(off)* | Use a fresh, private directory for D4KV v3 block and leaf slabs and the recovery log. |
| `--no-prefix-cache` | **Prefix cache ON** *(opt-out)* | Disable Block-128 prefix KV caching. |
| `--prefill-chunk <tokens>` | `16384` | Chunk size for `O(1)` aliased prefill scratch (smaller chunks reduce scratch linearly, e.g. `8192` ≈ `0.95 GiB`). |

### Storage, NVMe & Warm-Backbone Knobs

| Flag | Default | Description |
|---|---:|---|
| `--packed-dirs <d0,d1,...>` | *(off)* | Comma-separated directories produced by `dsv41-repack` (lossless 2-bit E8M0 scale palettes + multi-NVMe round-robin RAID-0 striping). |
| `--io-qd <N>` | `64` | `io_uring` `O_DIRECT` async queue depth (`64` saturates Gen4/Gen5 NVMe). |
| `--load-hot-experts <file>` | *(off)* | Sequentially preloads saved warm-backbone experts on boot (`~5.6–5.8 GB/s`) so Turn 1 starts at 95–98% cache hit rate. |
| `--save-hot-experts <file>` | *(off)* | Saves the top 2Q `Am` protected expert IDs to disk on clean shutdown. |

### Speculative Decoding (`TVD = 0`) & LM Head Knobs

| Flag | Default | Description |
|---|---:|---|
| `--dspark-max-k <1..5>` | `5` | Maximum DSpark draft tokens verified per pass (`5` for short/medium ctx; `2` is often optimal at long ctx). |
| `--no-dspark` | **DSpark ON** *(opt-out)* | Disable DSpark speculative drafting (pure `T=1` or Deep-SAM only; saves `6.5 GiB` slab + `0.4 GiB` draft weights). |
| `--no-dspark-slab` | **Slab ON** *(opt-out)* | Disable the resident `6.5 GiB` 384-expert DSpark slab and stream draft experts through `ExpertCache` instead. |
| `--dspark-demand` | *(off)* | When `--no-dspark-slab` is set, demand-load missing DSpark experts from SSD instead of skipping them. |
| `--no-dspark-shortlist` | **Shortlist ON** *(opt-out)* | Disable 65,536-token vocab shortlist inside DSpark drafting (still `TVD = 0` exact either way). |
| `--no-sam` | **Deep-SAM ON** *(opt-out)* | Disable 3-regime `Graft` Deep-SAM-1M (`T=8`) suffix drafter and `<1 MiB` Token Recycling. |
| `--no-dynamic-verify` | **Dynamic verify ON** *(opt-out)* | Disable online empirical verification-length controller (always verify full `--dspark-max-k`). |
| `--spec-shed` / `--no-spec-shed` | *(off)* | Opt-in mid-pass draft token shedding under heavy cold SSD miss bursts (`--spec-miss-budget <N>`, default `6`). |
| `--no-head-screen` | **Head screen ON** *(opt-out)* | Disable the 2-stage certified lossless 6-bit/4-bit LM head screen (runs full BF16 `lm_head`). |

### XDNA 2 NPU Lookahead & Runtime Knobs

| Flag | Default | Description |
|---|---:|---|
| `--npu-leads <1..5>` | `2` | How many layers ahead (`l+1 .. l+N`) the 32-core XDNA 2 NPU 5-layer router prefetches cold experts. |
| `--npu-router-stride <1\|2>` | `1` | Run the NPU 5-layer router every `1` layer (highest recall) or every `2` layers. |
| `--npu-margin-d1` / `--npu-margin-d2` | `0.0` / `0.05` | Minimum router score margin above the 7th expert required to fire `d+1` / `d+2+` speculative SSD prefetches. |
| `--no-npu` / `--no-npu-router` | **NPU + Router ON** *(opt-out)* | Disable XDNA 2 NPU entirely (GPU-only) or disable only NPU router lookahead. |
| `--npu-prefill` | *(off)* | Legacy INT8 staging, separate from the automatic BFP16EBS8 path. |
| `--no-prefetch` | **Prefetch ON** *(opt-out)* | Disable all speculative SSD expert prefetching (demand reads only). |
| `--no-graphs` | **Cmd graphs ON** *(opt-out)* | Disable reusable `libiree` FullBox command buffers. |
| `--profile` | *(off)* | Print detailed per-stage GPU/attention/MoE/SSD timing breakdowns. |

### Environment Variable Overrides (Advanced)

| Env Var | Default | Effect |
|---|---:|---|
| `DSV41_NPU_PREFILL` | auto | `0` disables shared-expert offload; `1` overrides the power gate and lowers the minimum block from 24,576 to 4,096 tokens. Auto requires a reported cap of at least 75 W, or no detected battery if the cap is unknown. Both projections must be loaded and the chunk must be at least 2,048 tokens. |
| `DSV41_SUPER_CHUNK` | *(auto)* | Force Layer-First super-block size in tokens (e.g. `65536`, `32768`, `16384`), bypassing committed-headroom auto-selection. |
| `DSV41_ATTN_TILE` | `4096` | Attention query tile size during prefill (lower values such as `2048` further reduce peak arena RAM). |
| `DSV41_MMAP_PREFILL_RING=1` | *(borrowed)* | Force legacy separate `2.24 GiB` `mmap` 128-slot prefill ring instead of borrowing `80` raw slots inside `ExpertCache`. |
| `DSV41_TRACE_TIMING=1` | *(off)* | Emit fine-grained per-stage decode latency trace (`emb`, `front_sub`, `wait_rtr`, `cpu_route`, `moe_sub`, `npu`, `head`, `dspark`). |
| `DSV41_PRINT_ALL_TURNS=1` | *(turn 1)* | Print generated token IDs to stdout on every turn (not just Turn 1). |

---

## Contributing & Community Policy

**PRs and Issues are warmly welcomed!** Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) before submitting.

Because DeepStrix's sole purpose is serving **DeepSeek-V4.1-Flash-1214 at uncompromised full precision**, **all submitted optimizations must remain 100% lossless** (no lossy weight quantization, no approximate attention shortcuts, `TVD = 0` for speculation & sampling, and clean `audit_isa.py` + `check-ldd` passes).

---

## Credits, Lineage & Research Citations

DeepStrix builds directly on an incredible ecosystem of open-source engineering and academic research (full details in [`NOTICE`](NOTICE)):

### Open-Source Projects & Lineage
- **[DeepSeek-AI](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** & **[`deepseek-ai/deepseek-recipe`](https://github.com/deepseek-ai/deepseek-recipe)** — DeepSeek-V4.1-Flash-1214 (763B MoE, CSA2, mHC, Engram, DSpark), authoritative `encoding/encoding.py` + DSML tool-calling spec, and multi-protocol OpenAI/Anthropic + `resolve_max_tokens` / `reasoning_tokens` design.
- **[`joyzhang14-14/STBLarge`](https://github.com/joyzhang14-14/STBLarge)** — The original SSD-streaming DeepSeek-V4.1-Flash runtime architecture that inspired and launched this work.
- **[`magnitudedev/magnitude`](https://github.com/magnitudedev/magnitude)** — Interest-driven prefetch settlement and NVMe streaming systems insights.
- **`hrx` / Loom (`loom-compile`) & [IREE](https://github.com/iree-org/iree)** — Unified user-space AMD GPU + XDNA 2 NPU runtime (`libiree.so`) enabling zero-HIP / zero-ROCm / zero-XRT execution.
- **HawgAuto Ecosystem (`HTR-NPU-Engine-`, `vllm-htr`, `HaloLoom`)** — RDNA 3.5 (`gfx1151`) & XDNA 2 AIE2P kernel engineering, Wave32 VOPD/WMMA playbooks, Q4 Markov head, Deep-SAM, `ple_gather` io_uring Engram reader, and BLAKE3-128 prefix caching.
- **Halogen & Ciru** — Online empirical speculative cost modeling and Wave32-native packing/systems insights.

### Academic & arXiv Research
- FlashAttention / FlashDecoding (Dao et al., 2022–2023)
- 2Q Replacement Algorithm (Johnson & Shasha, VLDB 1994) & S3-FIFO (Yang et al., SOSP 2023)
- Sinkhorn-Knopp Matrix Scaling (1967) & YaRN (`arXiv:2309.00071`)
- *Graft: Draft Less, Retrieve More* (`arXiv:2605.20104`), *Token Recycling* (`arXiv:2408.08696`), *ExactOT* (`arXiv:2502.18779`), *EQSPEC* (`arXiv:2510.22876`)
- *Layered Prefill* (`arXiv:2510.08055`), *Bevy* (`arXiv:2611.04794`), *Four Over Six* (`arXiv:2512.02010`), *Tideway* (`arXiv:2611.14848`), *SlackTier* (`arXiv:2611.13413`)

---

## License & Citation

Released under the **MIT License** — see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`CITATION.cff`](CITATION.cff).

If you use DeepStrix's code, kernels, or architectural ideas in another project, benchmark, or publication, **please preserve our copyright notice and explicitly name and cite `HawgAuto/DeepStrix`**:

```bibtex
@software{hawgauto_deepstrix_2026,
  title   = {DeepStrix: No-Compromise, 100\% Lossless Full-Precision DeepSeek-V4.1-Flash (763B) on AMD Strix Halo},
  author  = {{HawgAuto contributors}},
  year    = {2026},
  version = {0.0.2},
  url     = {https://github.com/HawgAuto/DeepStrix},
  license = {MIT}
}
```
