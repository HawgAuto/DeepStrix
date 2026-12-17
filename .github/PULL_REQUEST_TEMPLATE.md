## Summary
Describe the changes and motivation clearly.

## Zero-Compromise Lossless Verification Checklist
- [ ] **100% Lossless Full Precision:** No lossy weight quantization, no approximate attention shortcuts, and `TVD = 0` if touching speculative decoding.
- [ ] **Strict ISA Audit Passed:** `python3 audit_isa.py` passes with `w64=0 spills=0 scratch_ops=0 v_div_ops=0` on all modified `.hsaco` modules.
- [ ] **Zero-HIP / Zero-XRT Check Passed:** `ldd build/dsv41-fullbox` has zero HIP/ROCm/HSA/XRT runtime dependencies.
- [ ] **Real-Weight Parity Verified:** Confirmed bit-exact / reference parity on real DeepSeek-V4.1-Flash-1214 weights.
- [ ] **Attribution Updated:** Added credits to `NOTICE` if referencing external papers or codebases.

## Silicon Benchmark Delta (Before vs After)
| Benchmark | Before | After | Delta |
|---|---:|---:|---:|
| 16K Prefill (`tok/s`) | | | |
| Decode `T=1` (`tok/s`) | | | |
| Spec Decode (`tok/s`) | | | |
