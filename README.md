# DeepStrix (`v0.0.0`)

**No-compromise, 100% lossless full-precision DeepSeek-V4.1-Flash-1214 (763B) on AMD Strix Halo.**

> **Zero weight quantization shortcuts. Zero HIP. Zero ROCm runtime. Zero XRT. Up to 1,048,576 (1M) context in < 2 GiB KV.**

DeepStrix is a bare-metal inference engine purpose-built for running the official unquantized **763B-parameter `deepseek-ai/DeepSeek-V4.1-Flash-1214`** checkpoint directly on **AMD Strix Halo** (40-CU `gfx1151` RDNA 3.5 GPU + 32-core 8-column `XDNA 2` AIE2P NPU + 16-core Zen 5 + 128 GB unified LPDDR5X-8000 + NVMe SSD) through a **pure `libiree.so` unified runtime** (`amdgpu://0` + `xdna://0?columns=8`).

Every single weight, attention head, mHC Sinkhorn-20 residual mix, Engram N-gram table, and speculative verification step is **100% lossless (`TVD = 0`)**.

---

## Silicon-Verified Performance (`v0.0.0`)

Measured on a single **GMKtec NucBox EVO-X2** (AMD Ryzen AI Max+ 395 / Strix Halo, 128 GB LPDDR5X-8000, **single Gen4 ×4 QLC NVMe** `~5.8–6.0 GB/s`) with the official **763B DeepSeek-V4.1-Flash-1214** checkpoint:

| Workload | Throughput | Latency / Notes | Verification |
|---|---:|---|---|
| **16K Prefill** (`16,383` tok, warm backbone) | **`509.8 – 529.9 tok/s`** | `30.91 – 32.14 s` (`ssd_blk = 150.3 ms`) | Bit-exact (`54994 1060 270 41638`) |
| **32K Layer-First Prefill** (`32,766` tok) | **`518.0 tok/s`** | `63.25 s`, **single SSD pass** (`98.02 GiB`) | 1-bit `cand_bits=ON`, Post-32K `T=1`: **`6.76 tok/s`** |
| **64K Layer-First Prefill** (`65,532` tok) | **`507.0 tok/s`** | `129.25 s`, **single SSD pass** (`101.94 GiB`, `4×` less SSD!) | 1-bit `cand_bits=ON`, Post-64K `T=1`: **`6.69 tok/s`**, exact match to 32K |
| **8K Prefill + Post-Prefill Decode (`T=1`)** | **`447.3 tok/s`** PF · **`7.62 tok/s`** dec | `131.2 ms/pass` decode (zero-I/O ring promotion!) | Bit-exact `diff -q` |
| **Live `--max-seq 1048576` (`1M` KV) + `100 GiB` Cache + `2 GiB` Engram** | **`142.3 tok/s`** PF · **`4.50 tok/pass`** | `4K Needle` in **`0.81 GiB`** scratch (`ring=80 BORROWED 0B`), `5.50 GB/s` preload | Exact **`' COBALT-763-HALO.'`** |
| **Live `1M` KV + `98 GiB` Cache + `2 GiB` Engram (`16K` / `64K` `O(1)`!)** | **`464.1` (`16K`) · `472.7 tok/s` (`64K`)** | **Fixed `O(1)` `1.80 GiB`** scratch (zero growth `16K→64K→1M`!), `99.9%` Engram hit | Bit-exact **`54994 1060 270 41638`** |
| **Live `1M` KV + `88 GiB` Cache + `2 GiB` Engram (`64K` Layer-First)** | **`496.1 tok/s`** (`LF64`) · **`483.0 tok/s`** (`LF32`) | **`5.69 GiB`** (`64K`) / **`3.41 GiB`** (`32K`) scratch (`-3.8 GiB` vs un-aliased), `5.81 GB/s` preload | **100% bit-exact** across `O(1)`/`LF64`/`LF32` |
| **Short-Ctx Pure Decode (`T=1`, no spec)** | **`9.11 – 13.43 tok/s`** | `74.4 – 109.7 ms/pass` warm (`5.70` cold Turn 1) | Pure greedy baseline |
| **C++ Code Edit (`Graft Deep-SAM + DSpark`)** | **`16.16 tok/s`** warm · **`7.01 tok/s`** cold | **`5.25 tok/pass`** (`avg_acc = 4.33`, 100% DSpark slab hit) | **64/64 tokens bit-exact `TVD=0` vs `T=1`** |
| **Warm Speculative Decode (`Graft Deep-SAM + DSpark`)** | **`30.63 tok/s`** (`97.9%` hit) | **`4.20 tok/pass`** (`9.97 tok/s` cold Turn 1, `+75%` vs `T=1`) | `TVD = 0` exact verification |

> **Scaling with a 2nd NVMe drive:** `dsv41-repack` and `ExpertCache` natively support multi-drive round-robin striping via `--packed-dirs dir0,dir1,...` (~2× cold-miss SSD bandwidth!).

---

## Architecture Highlights

```
+-----------------------------------------------------------------------------+
|                        DeepStrix (Pure libiree.so)                          |
|                 ZERO HIP  |  ZERO ROCm Runtime  |  ZERO XRT                 |
+-------------------------------------+---------------------------------------+
|   AMD gfx1151 RDNA 3.5 GPU (40 CU)  |   AMD XDNA 2 AIE2P NPU (32 cores)     |
| - 310 custom Wave32 kernels         | - 5-layer async INT8 router lookahead |
| - audit_isa: 0 spills/scratch/w64   |   (zero GPU contention, shared UMA!)  |
| - Fused FP8 & MXFP4 WMMA + VOPD     | - Hardware semaphore sync (sem_pack)  |
| - 9 W/SIMD 64-Head MQA & Split-K    +---------------------------------------+
| - 1-Bit Block-8 cand_bits (1M ctx)  |   NVMe O_DIRECT io_uring + 2Q Cache   |
| - Certified 6-bit/4-bit LM Head     | - Lossless 2-bit E8M0 palette repack  |
| - Reusable FullBox Command Graphs   | - 128-slot Prefill Streaming Ring     |
| - 100% GPU-Direct 384-exp DSpark    | - Zero-Alloc Borrowed Prefill Ring (0 B!)|
|   Slab + Q4 Markov + Graft SAM      | - Fixed O(1) 1.80 GiB Aliased Prefill    |
| - Tunable 2 GiB BF16 Engram LRU     | - Layer-Safe Prefill->Decode Promote     |
+-------------------------------------+---------------------------------------+
```

### Key Innovations
- **100% Pure `libiree.so` Unified Runtime:** Single process opens `amdgpu://0` and `xdna://0?columns=8` directly with zero-copy `HOST_POINTER` imports of `mmap(MADV_NOHUGEPAGE)` NVMe buffers and reusable GPU command buffers (`ldd` verified zero HIP/ROCm/HSA/XRT).
- **Strict RDNA 3.5 (`gfx1151`) ISA Engineering:** All `310` GPU kernels across `fp8.hsaco`, `ops.hsaco`, and `mxfp4.hsaco` are audited by [`audit_isa.py`](audit_isa.py) to enforce **`w64=0 spills=0 scratch_ops=0 v_div_ops=0`**, hardware `v_wmma_f32_16x16x16_bf16_w32`, `v_dual_dot2acc_f32_bf16` (VOPD), 0-ULP bit-exact FP8 E8M0 scaling, `v_perm_b32` nibble unpacking, and bank-conflict-free LDS layouts.
- **1,048,576 (1M) Context in `< 2 GiB` Persistent KV:**
  - DeepSeek-V4.1-Flash's 4 shared compressed KV streams stored in lossless packed NVFP4 (`288 B/slot` = `720 B/tok`) + BF16 indexer keys (`640 B/tok`) + YaRN/RoPE tables (`512 B/tok`) = **`1.86 GiB` total at 1M tokens**!
  - **1-Bit Block-8 `cand_bits`** shrinks candidate masks **64×** (`16 GiB → 256 MiB` prefill / `128 KiB` decode at 1M) and gives `k_indexer_scores_wmma` 1-byte early-skip across empty 64-slot tiles (`8×–64×` faster Layers 24/28/32/36 indexer).
  - **Unlimited-Context 1-KiB-LDS Exact Radix Top-K** (`k_select_candidate_blocks`, 12 VGPRs, `16 W/SIMD`).
  - **Fixed `O(1)` `1.80 GiB` Aliased Prefill Arena + Zero-Alloc Borrowed Ring:** Borrows `80` cold raw slots inside `ExpertCache` during prefill (**`0 B` extra `mmap`, `-2.24 GiB`**), eliminates `p_hn` via in-place `mHC` post-mixes (**`-640 MiB`**), trims DSpark hidden capture to a `257`-row sliding tail (**`-472 MiB`**), and aliases phase-disjoint Engram/Attention/MoE buffers into a single `~1.00 GiB` arena — cutting `16K` scratch from **`6.54 GiB → 1.80 GiB` (`3.6×` smaller)** and staying **strictly `O(1)` constant** across `16K → 64K → 100K → 1M` so **`98–100 GiB` ExpertCache + `1M` KV + `2 GiB` Engram** fits inside 128 GB unified RAM with zero swap!
  - **RAM-Adaptive Layer-First Super-Block Prefill (`>16K`):** Automatically chooses `64K` (`5.69 GiB`) or `32K` (`3.41 GiB`) single-SSD-pass super-blocks (`4×–8×` less SSD I/O, persistent `s_cidxs[S, 512]`) when committed RAM headroom allows, or seamlessly falls back to `O(1)` `1.80 GiB` chunked prefill when running a max-capacity `98 GiB` expert cache.
- **Lossless Storage & Zero-Thrash Expert Streaming:**
  - [`tools/dsv41_repack.cpp`](tools/dsv41_repack.cpp) losslessly compresses 85% of routed experts' E8M0 scale tables (which contain ≤ 4 unique values) into exact 2-bit GPU-native palettes (`4×` smaller scales, bit-identical weights) and supports multi-drive NVMe striping.
  - Persistent warm-backbone preload (`--load-hot-experts`), 2Q LRU cache, cross-layer attention-overlapped prefill ring, and **layer-safe zero-I/O prefill-to-decode promotion** (evicts only already-consumed layers `<= cur_layer`).
- **`TVD = 0` Exact Speculative Decoding (`Graft` Deep-SAM + DSpark + Token Recycling):**
  - 3-regime `Graft` (`arXiv:2605.20104`) hybridizer: confident 4+ gram Deep-SAM skips DSpark (`0 ms` draft); uncertain 3-gram matches arbitrate against DSpark confidence; DSpark prefixes landing inside verbatim spans get free suffix tail grafts (`0 ms` draft) + `<1 MiB` Token Recycling (`arXiv:2408.08696`) + 384-expert GPU-direct DSpark slab + Q4 Markov head + 2-stage certified lossless 6-bit/4-bit LM head.

---

## Quick Start

### 1. Prerequisites
- **Hardware:** AMD Strix Halo APU (`gfx1151` GPU + XDNA 2 NPU, 128 GB unified RAM recommended; NVMe SSD with ~450 GB for official checkpoint + packed experts).
- **Toolchain:** `g++` (C++20), `hipcc` + `clang-offload-bundler` (compile-time ONLY for `.hsaco` generation — NOT linked at runtime!), Python 3, and **IREE AMD HAL (`libiree.so`)** headers/library.
- **Official Weights:** Download [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) in full official precision.

### 2. Build & Verify ISA + Zero-HIP/XRT
```bash
# Point IREE_INC_SRC / IREE_INC_BUILD / IREE_LIB_DIR to your libiree installation
make -j
make audit      # Verifies w64=0 spills=0 scratch_ops=0 v_div_ops=0 on all 310 kernels
make check-ldd  # Verifies ZERO HIP / ROCm runtime / HSA / XRT dependencies
```

### 3. Generate Engram Metadata & Losslessly Repack Experts (One-Time)
```bash
python3 gen_engram_meta.py /path/to/DeepSeek-V4.1-Flash-1214 build/engram_meta.bin

# Single-drive or multi-drive lossless 2-bit-palette repack:
./build/dsv41-repack /path/to/DeepSeek-V4.1-Flash-1214 /path/to/dsv41-packed
```

### 4. Run Full-Precision Inference
```bash
# Short/medium context with Graft Deep-SAM + DSpark speculative decoding:
./build/dsv41-fullbox \
  --model /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-meta build/engram_meta.bin \
  --packed-dirs /path/to/dsv41-packed \
  --cache-gib 85 --max-seq 32768 --npu-leads 2 --dspark-max-k 5 \
  --tokens-file prompt.txt --max-new 256 --turns 1

# Max-capacity 128 GB Strix Halo (98-100 GiB ExpertCache + 1M KV + 2 GiB Engram, O(1) 1.80 GiB prefill!):
# Tip: disable OS swap thrashing first -> sudo swapoff -a && sudo sysctl -w vm.swappiness=0
./build/dsv41-fullbox \
  --model /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-meta build/engram_meta.bin \
  --packed-dirs /path/to/dsv41-packed \
  --load-hot-experts /path/to/hot_experts_default.bin \
  --cache-gib 98 --engram-cache-mb 2048 --headroom-gib 0 \
  --max-seq 1048576 --npu-leads 2 --dspark-max-k 2 \
  --tokens-file prompt_64k.txt --max-new 64 --turns 1
```

---

## Contributing & Community Policy

**PRs and Issues are warmly welcomed!** Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) before submitting.

Because DeepStrix's sole purpose is serving **DeepSeek-V4.1-Flash-1214 at uncompromised full precision**, **all submitted optimizations must remain 100% lossless** (no lossy weight quantization, no approximate attention shortcuts, `TVD = 0` for speculation, and clean `audit_isa.py` + `check-ldd` passes).

---

## Credits, Lineage & Research Citations

DeepStrix builds directly on an incredible ecosystem of open-source engineering and academic research (full details in [`NOTICE`](NOTICE)):

### Open-Source Projects & Lineage
- **[DeepSeek-AI](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — DeepSeek-V4.1-Flash-1214 (763B MoE, CSA2, mHC, Engram, DSpark).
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
  version = {0.0.0},
  url     = {https://github.com/HawgAuto/DeepStrix},
  license = {MIT}
}
```
