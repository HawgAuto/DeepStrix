# Contributing to DeepStrix

Pull requests, bug reports, hardware telemetry, and optimization proposals are **very welcome**!

## The Golden Rule: Zero-Compromise Lossless Full-Precision Invariant

DeepStrix exists for **one pristine mission**: running the official **DeepSeek-V4.1-Flash-1214 (763B)** model at **100% lossless full precision** on AMD Strix Halo (`gfx1151` + XDNA 2 NPU) with zero compromises.

**Every PR and optimization MUST preserve:**
1. **100% Lossless Official Weights:**
   - NO lossy weight re-quantization (e.g., no INT2/INT3/lossy pruning/low-rank weight approximation).
   - Lossless storage transforms (e.g., our exact 2-bit palette encoding of 4-unique-value E8M0 scale tables, bit-exact entropy coding, or lossless disk striping) are **encouraged** as long as every reconstructed weight value is **bit-identical** to the official Hugging Face checkpoint.
2. **100% Exact Architecture & Attention:**
   - NO approximate sparse attention heuristics replacing native CSA2 / Indexer Top-K, NO dropping layers/experts, NO lossy KV compression beyond the model's exact native NVFP4/BF16 representations.
   - Exact `HC_SINKHORN_ITERS = 20` mHC mixing, exact Block-32 FP8 activation quantization, exact Engram N-gram lookup.
3. **100% `TVD = 0` Exact Speculative Decoding:**
   - Draft accelerators (DSpark, Deep-SAM, Graft, Token Recycling, tree verification) may use fast approximations *inside the drafter only*, provided the **target verification step** guarantees **exact lossless target-model output distribution (`TVD = 0`)**.
4. **Pure `libiree.so` Runtime (Zero HIP / ROCm Runtime / HSA / XRT):**
   - `ldd build/dsv41-fullbox` must show **zero** runtime links to HIP, ROCm runtime, HSA, or XRT libraries.
5. **Strict RDNA 3.5 (`gfx1151`) ISA Quality Gate:**
   - Every compiled `.hsaco` (`fp8.hsaco`, `ops.hsaco`, `mxfp4.hsaco`) must pass:
     ```bash
     python3 audit_isa.py build/fp8.hsaco
     python3 audit_isa.py build/ops.hsaco
     python3 audit_isa.py build/mxfp4.hsaco
     ```
     with **`w64=0 spills=0 scratch_ops=0 v_div_ops=0`**.
6. **Real-Weight Parity Verification:**
   - Include before/after silicon measurements on `gfx1151` plus parity checks (e.g., Layer-0 reference parity `verify_layer0_ref.py`, 4K Needle `COBALT-763-HALO`, and 16K/8K token-ID parity).

## Attribution & Citation

When contributing code inspired by external repos or papers, please add the reference to [`NOTICE`](NOTICE). When reusing DeepStrix code or ideas externally, please name and cite `HawgAuto/DeepStrix` as noted in [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
