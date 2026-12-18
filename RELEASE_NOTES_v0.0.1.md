# DeepStrix `v0.0.1` Release Notes

**Release Date:** 2026-12-17  
**Tag / Branch:** `v0.0.1`  
**Invariant:** **100% Lossless Full-Precision DeepSeek-V4.1-Flash-1214 (763B) · `TVD = 0` · Pure `libiree.so` (ZERO HIP / ZERO ROCm / ZERO XRT) · `314/314` Audited Wave32 Kernels (`w64=0 spills=0 scratch_ops=0 v_div_ops=0`)**

---

## Headline Upgrades (`v0.0.0` → `v0.0.1`)

| Metric / Capability | `v0.0.0` | `v0.0.1` | Improvement |
|---|---:|---:|---|
| **16K Prefill** (`16,383` tok) | `509.8 – 529.9 tok/s` | **`556.9 tok/s`** (`29.42 s`) | **`+27.0 tok/s`** (`16/16` bit-exact) |
| **64K Layer-First Prefill** (`65,532` tok) | `507.0 tok/s` (`129.25 s`) | **`537.3 tok/s`** (`121.98 s`) | **`+30.3 tok/s`** (`-7.27 s`, `16/16` bit-exact) |
| **64K Post-Prefill Decode (`T=1`)** | `6.69 tok/s` | **`12.76 tok/s`** | **`+90.7%`** (almost **2×** faster!) |
| **Long-Ctx Spec Decode (`Deep-SAM-1M`, `T=8`)** | `T<=6` cap | **`23–24+ tok/s`** (`T=8`) | **`+85%`** vs `T=1`, zero `T=7..8` scalar cliff |
| **100 GiB ExpertCache + `1M` KV Stability** | `kswapd` / page-cache cliff | **`13.56 tok/s`** warm (`5.60 GB/s` preload) | Native `RWF_DONTCACHE` + `SINGLE_ISSUER\|DEFER_TASKRUN` |
| **API Server & Tool Calling** | CLI only | **OpenAI + Anthropic/Claude-Code API** | **Zero `jinja2` / Zero PyTorch**, authoritative `encoding.py`, DSML parallel tools |
| **Stochastic Sampling (`temp=1.0, top_p=1.0`)** | Greedy only (`T=0`) | **Exact `TVD = 0` Residual Speculation** | Official DeepSeek-V4.1 defaults (`temp=1.0, top_p=1.0`) |
| **Audited `gfx1151` Wave32 Kernels** | `310` kernels | **`314` kernels** | `w64=0 spills=0 scratch_ops=0 v_div_ops=0` |

---

## Detailed Changelog

### 1. OpenAI & Anthropic/Claude-Code API Server (`serve_dsv41.py` + `--worker`)
- **Zero-Bloat Production Server:** Built purely on Python stdlib + `tokenizers` (**ZERO `jinja2`, ZERO PyTorch/`transformers`, ZERO FastAPI/uvicorn**), backed by persistent `build/dsv41-fullbox --worker` line-IPC so ExpertCache, the 384-expert DSpark slab, and Block-128 PrefixKV stay hot across requests.
- **Authoritative Official DeepSeek-V4.1 Encoder (`<model>/encoding/encoding.py`):**
  - Directly executes DeepSeek's checkpoint `encoding/encoding.py` (`encode_messages`, `parse_message_from_completion_text`, and `special_spans`-protected `tokenize_prompt()` via a lightweight `_BackendTokShim`).
  - Immune to special-token injection inside user text or tool outputs (`<｜Assistant｜>`, `<｜DSML｜ calls>`, etc.).
- **Dual-Protocol Endpoints:**
  - **OpenAI:** `POST /v1/chat/completions` (sync & streaming SSE), `POST /v1/completions`, `GET /v1/models`, `GET /health`.
  - **Anthropic / Claude Code Drop-In:** `POST /v1/messages` (sync & streaming SSE with `thinking`, `text`, `tool_use`, `tool_result`, `stop_reason="tool_use"`), usable directly with Claude Code via `ANTHROPIC_BASE_URL=http://localhost:8000`.
- **DeepSeek-V4.1 Official Defaults & `deepseek-recipe` Features:**
  - Defaults to official recommended sampling **`temperature=1.0, top_p=1.0`**, **`max_seq=1048576`**, and **`reasoning_effort="high"`** (`low=50 / high=75 / max=100` or integer `1..100`).
  - Smart `resolve_max_tokens` (`8K` chat / `64K` thinking / `128K` max effort) and `completion_tokens_details.reasoning_tokens` accounting.
  - Full incremental `<think>...</think>` (`reasoning_content`) + parallel `<｜DSML｜ calls>` (`tool_calls`) streaming parser.

### 2. Exact `TVD = 0` Stochastic Speculative Sampling (`src/dsv41_engine_fb.{hpp,cpp}`)
- Added `SamplingParamsFB` (`--temperature`, `--top-p`, `--top-k`, `--seed`) across all prefill, decode, and `--worker` paths.
- Implements mathematically exact **`TVD = 0` speculative residual rejection sampling** for DSpark + Deep-SAM:
  - Target distribution `p` is computed over the full vocabulary after exact `temperature` scaling + `top_k` / `top_p` filtering.
  - Draft token `d` is accepted with exact probability `p(d)`; on rejection, the next token is sampled from the exact residual distribution `p(x) / (1 - p(d))` for `x != d`.
  - Setting `--temperature 0` runs the exact deterministic lossless greedy path (`100%` bit-exact with `T=1`).

### 3. `gfx1151` RDNA 3.5 Kernel Engineering (Waves 38–41)
- **Wave 40 — `1×8` Zero-LDS-B `2-lane/row` Pre-Unpack MXFP4 WMMA (`src/dsv41_kernels_mxfp4.hip`):**
  - Replaced legacy LDS-B transpose with `32 B` coalesced `2-lane/row` pre-unpack + `v_permlane16/x16` wave shuffle, cutting LDS to **`18,432 B`** (`2 WGs/CU` via `amdgpu_waves_per_eu(8, 8)`), `188–191` VGPRs, **`0` spills**.
  - Pushed **16K prefill to `556.9 tok/s`** (`29.42 s`, `-1,242 ms` MoE!) and **64K Layer-First to `537.3 tok/s`** (`121.98 s`, `-5.51 s` vs Wave 39!).
- **Wave 39 — `MQA v3.5` + All-Expert Grouped MoE + FP8 WMMA Upgrades:**
  - `MQA v3.5`: `3 WGs/WGP`, `190` VGPRs, `4.55 s` @ `16K`.
  - All-Expert Grouped MoE with live `skip_next_barrier()` eliminates inter-expert synchronization bubbles during prefill.
- **Wave 41 — `Split-K T=1..8 S=8` & Unified `sh_w2` / `sh_w13` `T=1..8`:**
  - Expanded `splitk_buf_` to `8×64×8` (`8.03 MiB`) and instantiated `k_fp8_k2304_hw16_f32_[7,8]` & `k_fp8_dual_swi_aq_[7,8]` — eliminating the `+15.63 ms/pass` scalar cliff when `Deep-SAM-1M` verifies `T=7..8` tokens!
  - Descriptor-invariant LDS bank phasing (`ph = row & 15`) in batched MXFP4 `w2`.

### 4. Long-Context Recovery, Coherency & Linux I/O Hygiene (Waves 38 & 41)
- **P0-2 Post-Prefill Backbone Recovery (`64K` Post-PF `T=1`: `6.69 → 12.76 tok/s`, `+90.7%`!):** Restores hot decode backbone experts after massive Layer-First prefills so long-context decode starts warm immediately.
- **P0-6 `Deep-SAM-1M` (`T=8`) & Causal Long-Ctx Indexer Fix:** Extends lossless suffix verification to `T=8` across up to 1M tokens (`23–24+ tok/s` long-ctx decode).
- **Hardware-Coherent `glc` Descriptors + `cache_write_gen_`:** Guarantees zero stale GPU L0/L1/L2 lines when `ExpertCache` refills NVMe slots into zero-copy `HOST_POINTER` memory.
- **Engram `io_uring` + Page-Cache Hygiene (`src/engram.cpp`, `src/dsv41_weights_fb.cpp`):**
  - Moved `io_uring` initialization onto the dedicated `worker_loop()` thread so **`IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN`** activates cleanly.
  - Enabled Linux **`RWF_DONTCACHE`** (`0x00000080`, with automatic fallback on older kernels) + `POSIX_FADV_DONTNEED` across all loaded weight tensors, removing the `0.039%`-hit `RWF_NOWAIT` `preadv2` loop.
  - Single-NVMe `pred_max_inflight=2` (`4` on multi-NVMe), exact `committed_headroom_gib_`, and Fast-Attack/Slow-Decay EWMA NPU cold-miss gating.

---

## Verification Summary
- **`make audit`:** `314/314` kernels (`ops=125`, `mxfp4=79`, `fp8=110`) pass with **`w64=0 spills=0 scratch_ops=0 v_div_ops=0`**.
- **`make check-ldd`:** Verified **ZERO** HIP / HSA / ROCm / XRT / `amdxdna` runtime dependencies.
- **Bit-Exactness (`TVD = 0`):** Verified `16/16` bit-exact tokens on `16K` and `64K` Layer-First prefill, plus live end-to-end API tests across `/health`, `/v1/models`, `/v1/chat/completions` (`temp=1.0` thinking + streaming SSE DSML `tool_calls`), and Anthropic `/v1/messages` (`tool_use`).
