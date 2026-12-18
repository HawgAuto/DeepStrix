# DeepStrix (`v0.0.1`)

**No-compromise, 100% lossless full-precision DeepSeek-V4.1-Flash-1214 (763B) on AMD Strix Halo.**

> **Zero weight quantization shortcuts. Zero HIP. Zero ROCm runtime. Zero XRT. Zero Jinja2/PyTorch server bloat. Up to 1,048,576 (1M) context in `< 2 GiB` KV — now with OpenAI & Anthropic/Claude-Code APIs, official DSML tool calling, and exact `TVD = 0` stochastic speculation!**
>
> See [`RELEASE_NOTES_v0.0.1.md`](RELEASE_NOTES_v0.0.1.md) for the full `v0.0.0 → v0.0.1` changelog and breakdown.

DeepStrix is a bare-metal inference engine purpose-built for running the official unquantized **763B-parameter `deepseek-ai/DeepSeek-V4.1-Flash-1214`** checkpoint directly on **AMD Strix Halo** (40-CU `gfx1151` RDNA 3.5 GPU + 32-core 8-column `XDNA 2` AIE2P NPU + 16-core Zen 5 + 128 GB unified LPDDR5X-8000 + NVMe SSD) through a **pure `libiree.so` unified runtime** (`amdgpu://0` + `xdna://0?columns=8`).

Every single weight, attention head, mHC Sinkhorn-20 residual mix, Engram N-gram table, stochastic temperature/top-p sampler, and speculative verification step is **100% lossless (`TVD = 0`)**.

---

## Silicon-Verified Performance (`v0.0.1`)

Measured on a single **GMKtec NucBox EVO-X2** (AMD Ryzen AI Max+ 395 / Strix Halo, 128 GB LPDDR5X-8000, **single Gen4 ×4 QLC NVMe** `~5.8–6.0 GB/s`) with the official **763B DeepSeek-V4.1-Flash-1214** checkpoint:

| Workload | `v0.0.1` Throughput | vs `v0.0.0` | Latency / Notes | Verification |
|---|---:|---:|---|---|
| **16K Prefill** (`16,383` tok, warm backbone) | **`556.9 tok/s`** | **`+27.0 tok/s`** | **`29.42 s`** (`1×8` Zero-LDS-B MXFP4 WMMA + MQA v3.5 + Grouped MoE) | **16/16 bit-exact `TVD=0`** |
| **64K Layer-First Prefill** (`65,532` tok, `--cache-gib 84`) | **`537.3 tok/s`** | **`+30.3 tok/s`** | **`121.98 s`** (`-7.27 s`), **single SSD pass** (`4×` less SSD!) | **16/16 bit-exact `TVD=0`** |
| **64K Post-Prefill Decode (`T=1`, no spec)** | **`12.76 tok/s`** | **`+90.7%`** | Up from `6.69 tok/s` via **P0-2 post-prefill cache recovery** + coherent `glc` descriptors | Bit-exact `TVD=0` |
| **Long-Context Spec Decode (`Deep-SAM-1M`, `T=8`)** | **`23–24+ tok/s`** | **New (`T=8`)** | **`+85%`** over `T=1`; **`Split-K T=1..8 S=8`** eliminates `+15.63 ms/pass` scalar cliff | Exact `TVD=0` |
| **Live `1M` KV + `100 GiB` Cache + `256 MiB` Engram** | **`13.56 tok/s`** warm | **New `RWF_DONTCACHE`** | `5,354` preloaded experts (`90.36 GiB` @ `5.60 GB/s`), `SINGLE_ISSUER\|DEFER_TASKRUN`, `nowait=0` | Exact `TVD=0` |
| **Live `1M` KV + `98 GiB` Cache + `2 GiB` Engram (`O(1)`)** | **`464.1` (`16K`) · `472.7 tok/s` (`64K`)** | Fixed `O(1)` | **Fixed `1.80 GiB`** scratch (zero growth `16K→64K→1M`!), `99.9%` Engram hit | Bit-exact `TVD=0` |
| **Short-Ctx Pure Decode (`T=1`, no spec)** | **`9.11 – 13.43 tok/s`** | Baseline | `74.4 – 109.7 ms/pass` warm (`5.70` cold Turn 1) | Pure greedy baseline |
| **C++ Code Edit (`Graft Deep-SAM + DSpark`)** | **`16.16 tok/s`** warm · **`7.01 tok/s`** cold | — | **`5.25 tok/pass`** (`avg_acc = 4.33`, 100% DSpark slab hit) | **64/64 bit-exact `TVD=0`** |
| **Warm Speculative Decode (`Graft Deep-SAM + DSpark`)** | **`30.63 tok/s`** (`97.9%` hit) | **`+TVD=0` stochastic** | **`4.20 tok/pass`**; exact residual rejection sampling at `temperature=1.0, top_p=1.0` | **`TVD = 0` exact** |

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
| - 314 custom Wave32 kernels         | - 5-layer async INT8 router lookahead |
| - audit_isa: 0 spills/scratch/w64   |   (zero GPU contention, shared UMA!)  |
| - 1x8 Zero-LDS-B MXFP4 WMMA (2WG/CU)| - Fast-Attack EWMA cold-miss gate     |
| - MQA v3.5 (3 WG/WGP) + Split-K T<=8| - Hardware semaphore sync (sem_pack)  |
| - All-Expert Grouped MoE (no barr.) +---------------------------------------+
| - 1-Bit Block-8 cand_bits (1M ctx)  |   NVMe O_DIRECT io_uring + 2Q Cache   |
| - Exact TVD=0 Stochastic Speculator | - Lossless 2-bit E8M0 palette repack  |
| - Certified 6-bit/4-bit LM Head     | - P0-2 Post-Prefill Backbone Recovery |
| - Coherent glc Buffer Descriptors   | - Zero-Alloc Borrowed Prefill Ring    |
| - 100% GPU-Direct 384-exp DSpark    | - Fixed O(1) 1.80 GiB Aliased Prefill |
| - Tunable BF16 Engram LRU (DONTCACHE)| - SINGLE_ISSUER | DEFER_TASKRUN I/O  |
+-------------------------------------+---------------------------------------+
```

### Key Innovations
- **100% Pure `libiree.so` Unified Runtime:** Single process opens `amdgpu://0` and `xdna://0?columns=8` directly with zero-copy `HOST_POINTER` imports of `mmap(MADV_NOHUGEPAGE)` NVMe buffers, coherent `glc` descriptors (preventing stale L0/L1/L2 cache lines across NVMe refills), and reusable GPU command buffers (`ldd` verified zero HIP/ROCm/HSA/XRT).
- **Strict RDNA 3.5 (`gfx1151`) ISA Engineering:** All **`314`** GPU kernels across `ops.hsaco` (`125`), `mxfp4.hsaco` (`79`), and `fp8.hsaco` (`110`) are audited by [`audit_isa.py`](audit_isa.py) to enforce **`w64=0 spills=0 scratch_ops=0 v_div_ops=0`**:
  - **`1×8` Zero-LDS-B `2-lane/row` MXFP4 WMMA (`18,432 B` LDS, `2 WGs/CU`, `188–191` VGPRs):** `32 B` coalesced pre-unpack `v_permlane16/x16` transpose cuts `16K` prefill to **`556.9 tok/s`** and `64K` Layer-First to **`537.3 tok/s`**!
  - **`MQA v3.5` (`3 WGs/WGP`, `190` VGPRs, `4.55 s` @ `16K`)** + **All-Expert Grouped MoE** with live `skip_next_barrier()` + **Unified `Split-K T=1..8 S=8`** & `sh_w2`/`sh_w13` `T=1..8` (eliminating the `+15.63 ms/pass` scalar cliff at `T=7..8`).
  - Hardware `v_wmma_f32_16x16x16_bf16_w32`, `v_dual_dot2acc_f32_bf16` (VOPD), 0-ULP bit-exact FP8 E8M0 scaling, `v_perm_b32` nibble unpacking, and bank-conflict-free LDS layouts.
- **OpenAI & Anthropic/Claude-Code API Server (`serve_dsv41.py`) — Zero `jinja2`, Zero PyTorch:**
  - Directly loads DeepSeek's authoritative `<model>/encoding/encoding.py` (`encode_messages`, `parse_message_from_completion_text`, and `special_spans`-protected `tokenize_prompt()` so user messages / tool outputs containing literal `<｜Assistant｜>` or `<｜DSML｜ calls>` can **never** inject control tokens!).
  - Pure Python stdlib + `tokenizers` only (`0` `jinja2`, `0` `transformers`/PyTorch, `0` FastAPI/uvicorn).
  - Ships **DeepSeek-V4.1 official recommended defaults** (`temperature=1.0, top_p=1.0`, `max_seq=1048576`, `reasoning_effort="high"`), `deepseek-recipe`-style `resolve_max_tokens`, `completion_tokens_details.reasoning_tokens`, incremental `<think>` + parallel `<｜DSML｜ calls>` streaming SSE parser, and a native **Anthropic `/v1/messages`** endpoint (`thinking`, `tool_use`, `tool_result`) ready for **Claude Code** via `ANTHROPIC_BASE_URL`!
- **Exact `TVD = 0` Stochastic Speculative Decoding (`Graft` Deep-SAM-1M `T=8` + DSpark + Token Recycling):**
  - Supports both deterministic lossless greedy (`temperature=0`) AND **exact `TVD = 0` stochastic sampling** (`temperature`, `top_p`, `top_k`, `seed`) using mathematically exact speculative residual rejection sampling (accept draft token `d` with probability `p(d)`; on rejection, sample from exact residual `p(x)/(1-p(d))` for `x != d`!).
  - 3-regime `Graft` (`arXiv:2605.20104`) hybridizer + `Deep-SAM-1M` (`T=8` long-context verification) + `<1 MiB` Token Recycling (`arXiv:2408.08696`) + 384-expert GPU-direct DSpark slab + Q4 Markov head + 2-stage certified lossless 6-bit/4-bit LM head.
- **1,048,576 (1M) Context in `< 2 GiB` Persistent KV & Zero-Thrash Storage:**
  - Lossless packed NVFP4 KV (`720 B/tok`) + BF16 indexer keys (`640 B/tok`) + YaRN/RoPE (`512 B/tok`) = **`1.86 GiB` total at 1M tokens**!
  - **1-Bit Block-8 `cand_bits`** (`64×` smaller mask), causal long-ctx indexer fix, **P0-2 Post-Prefill Backbone Recovery** (`64K` post-PF `T=1`: `6.69 → 12.76 tok/s`, **`+90.7%`**!), **Fixed `O(1)` `1.80 GiB` Aliased Prefill Arena**, **Zero-Alloc Borrowed Ring (`0 B`)**, Linux `RWF_DONTCACHE` + worker-thread `IORING_SETUP_SINGLE_ISSUER | DEFER_TASKRUN` Engram `io_uring`, and `POSIX_FADV_DONTNEED` page-cache hygiene across all weights.

---

## Quick Start

### 1. Prerequisites
- **Hardware:** AMD Strix Halo APU (`gfx1151` GPU + XDNA 2 NPU, 128 GB unified RAM recommended; NVMe SSD with ~450 GB for official checkpoint + packed experts).
- **Toolchain:** `g++` (C++20), `hipcc` + `clang-offload-bundler` (compile-time ONLY for `.hsaco` generation — NOT linked at runtime!), Python 3 (`pip install tokenizers` for `serve_dsv41.py`), and **IREE AMD HAL (`libiree.so`)** headers/library.
- **Official Weights:** Download [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) in full official precision (includes authoritative `encoding/encoding.py`).

### 2. Build & Verify ISA + Zero-HIP/XRT
```bash
# Point IREE_INC_SRC / IREE_INC_BUILD / IREE_LIB_DIR to your libiree installation
# Automatically compiles build/xdna/i8_dec8_2048x5120.xdna when loom-compile is available!
make -j
make xdna       # Explicitly build the 32-core XDNA 2 NPU 5-layer lookahead router (.xdna)
make xdna-all   # Also build optional experimental NPU prefill GEMM kernels (--npu-prefill)
make audit      # Verifies w64=0 spills=0 scratch_ops=0 v_div_ops=0 on all 314 kernels
make check-ldd  # Verifies ZERO HIP / ROCm runtime / HSA / XRT dependencies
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
  --host 0.0.0.0 --port 8000 \
  --model /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-meta build/engram_meta.bin \
  --packed-dirs /path/to/dsv41-packed \
  --load-hot-experts /path/to/hot_experts_default.bin \
  --cache-gib 94 --engram-cache-mb 512 --headroom-gib 0 \
  --max-seq 1048576 --npu-leads 2

# Use directly with Claude Code (native Anthropic /v1/messages + thinking + tool_use!):
ANTHROPIC_BASE_URL=http://localhost:8000 \
ANTHROPIC_AUTH_TOKEN=deepstrix \
claude --model deepseek-ai/DeepSeek-V4.1-Flash-1214

# Or query via OpenAI SDK / curl (streaming SSE + parallel DSML tool calling + reasoning_content):
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "messages": [{"role": "user", "content": "What is 17 * 23?"}],
    "reasoning_effort": "high"
  }'
```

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
# Tip: disable OS swap thrashing first -> sudo swapoff -a && sudo sysctl -w vm.swappiness=0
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

> **All flagship optimizations are ENABLED by default:** DSpark speculative drafting (`--dspark-max-k 5`), the `6.5 GiB` GPU-direct 384-expert DSpark slab, 65K draft shortlist, 3-regime Graft Deep-SAM-1M (`T=8`) + Token Recycling, online dynamic verify, exact `TVD = 0` stochastic residual rejection sampling, 2-stage lossless 6-bit/4-bit LM head screen, XDNA 2 NPU 5-layer router lookahead (`--npu-leads 2`, Fast-Attack EWMA gated), speculative SSD prefetching (`--io-qd 64`), P0-2 post-prefill backbone recovery, reusable `libiree` command graphs, `RWF_DONTCACHE` Engram `io_uring`, and Block-128 prefix KV caching are **all ON out of the box**. Every `--no-*` flag below is an opt-out override.

### RAM Budget Formula (Shape to Your Hardware!)

Because DeepStrix's `prefill_ring` is **borrowed in-place (`0 B` extra `mmap`)** and its `16K` prefill arena is **strictly `O(1)` (`1.80 GiB`, zero growth at `64K–1M`)**, total unified RAM usage is completely predictable:

```text
Total RAM ≈ OS (~4-8 GiB)
          + Resident Weights & Head Screen (9.4 GiB with DSpark / 8.9 GiB --no-dspark)
          + KV + RoPE Tables (0.06 GiB @ 32K  |  0.24 GiB @ 128K  |  1.86 GiB @ 1M)
          + --cache-gib (ExpertCache; includes 6.5 GiB DSpark slab when DSpark enabled)
          + --engram-cache-mb (default 1.0 GiB; 256-512 MiB maximizes ExpertCache headroom)
          + --prefix-cache-mb (default 0.5 GiB)
          + Temp Prefill Scratch:
              - 1.80 GiB fixed O(1) (chunked prefill, 16K..1M)
              - OR 3.41 GiB (32K Layer-First, auto if >=5.0 GiB free)
              - OR 5.69 GiB (64K Layer-First, auto if >=7.5 GiB free — 4x less SSD!)
```

> **Linux VM & Swap Tuning (128 GB systems pushing >90 GiB cache):** Linux `kswapd` and page-cache watermark boosting can stall NVMe preloads above ~88% RAM usage. Disable swap and watermark boosting for deterministic zero-jitter performance:
> ```bash
> sudo swapoff -a
> sudo sysctl -w vm.swappiness=0 vm.watermark_boost_factor=0 vm.watermark_scale_factor=25 vm.min_free_kbytes=524288 vm.vfs_cache_pressure=200
> ```

### Ready-to-Copy Memory-Shape Recipes

| Hardware / Goal | Recommended Flags | Behavior |
|---|---|---|
| **128 GB — Max `100 GiB` Decode Cache + `1M` Context** | `--cache-gib 100 --engram-cache-mb 256 --headroom-gib 0 --max-seq 1048576` | **`~5,354+` preloaded expert slots** + `1M` KV + `RWF_DONTCACHE` Engram (`~2.5 GiB` OS floor, zero swap!) |
| **128 GB — Production API Server (`serve_dsv41.py`)** | `--cache-gib 94 --engram-cache-mb 512 --headroom-gib 0 --max-seq 1048576` | **`5,178` expert slots** + `1M` KV + `O(1)` `1.80 GiB` prefill headroom for long-context API sessions |
| **128 GB — Fastest `64K` Prefill (`4×` Less SSD)** | `--cache-gib 84 --engram-cache-mb 1024 --headroom-gib 0 --max-seq 1048576` | Auto-activates **64K single-SSD-pass Layer-First** (`5.69 GiB` scratch, **`537.3 tok/s`**!) + P0-2 post-PF decode recovery (`12.76 tok/s` `T=1`) |
| **128 GB — Balanced Default (Desktop + Apps)** | `--cache-gib 0 --headroom-gib 12 --engram-cache-mb 1024 --max-seq 65536` | Auto-sizes ExpertCache to `MemAvailable - 12 GiB` with safe desktop headroom |
| **96 GB Strix Halo** | `--cache-gib 68 --engram-cache-mb 512 --headroom-gib 6 --max-seq 131072` | `~4,000` cached experts + `128K` KV + `64K` Layer-First headroom |
| **64 GB Strix Halo** | `--cache-gib 38 --engram-cache-mb 512 --headroom-gib 4 --max-seq 65536` | `~2,200` cached experts (or add `--no-dspark-slab` to reclaim `+6.5 GiB` for main experts) |

### Sampling, Server & Protocol Knobs (`v0.0.1`)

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
| `--max-seq <tokens>` | `8192` (`1M` API) | Maximum sequence length for persistent KV + RoPE tables (up to **`1048576`** = 1M context in only **`1.86 GiB`**!). |
| `--prefix-cache-mb <MiB>` | `512` | In-RAM Block-128 BLAKE3-128 prefix KV ring cache budget. |
| `--kv-cache-dir <dir>` | *(off)* | Optional NVMe Tier-2 persistent KV prefix cache directory for instant cross-run prefix restoration. |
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
| `--npu-prefill` | *(off)* | Opt-in experimental NPU prefill GEMM offload (adds `52 MiB` staging). |
| `--no-prefetch` | **Prefetch ON** *(opt-out)* | Disable all speculative SSD expert prefetching (demand reads only). |
| `--no-graphs` | **Cmd graphs ON** *(opt-out)* | Disable reusable `libiree` FullBox command buffers. |
| `--profile` | *(off)* | Print detailed per-stage GPU/attention/MoE/SSD timing breakdowns. |

### Environment Variable Overrides (Advanced)

| Env Var | Default | Effect |
|---|---:|---|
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
  version = {0.0.1},
  url     = {https://github.com/HawgAuto/DeepStrix},
  license = {MIT}
}
```
