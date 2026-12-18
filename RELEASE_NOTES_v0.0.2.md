# DeepStrix v0.0.2 · December 18, 2026

This source release adds image input, parallel text generation and XDNA 2 shared-expert prefill to the Strix Halo engine. It uses the same official DeepSeek-V4.1-Flash-1214 checkpoint as v0.0.1. No model weights or compiled binaries are included.

## What changed

- **Prefill and decoding (Waves 42–46).** Layer-first prefill can hand off to decode without copying the entire prefix. The engine reuses command graphs, overlaps SSD reads with routing, fixes DSpark KV gaps, and adds lossless BF16 storage and optional FP8 compression. The sampler adds a Philox-based Gumbel path, and the tool parser handles incremental DSML tags.
- **Vision and long context (Waves 47–55).** The native vision transformer and aligner handle image prompts. The engine caches image embeddings, packs indexer keys into 68-byte slots, computes RoPE on demand and uses block bounds to skip unnecessary indexer work. Cache lookup, route bookkeeping and binary worker requests reduce per-step CPU work.
- **Memory and session handling (Waves 56–58).** Layer-first prefill overlaps reads with compute and can prewarm later experts. D4KV v3 stores blocks and leaves in aligned slabs with a checksummed write-ahead log. The server schedules by session affinity; use `--affinity-max-wait 0` for FIFO. Use a fresh private `--kv-cache-dir` on upgrade; cached state can be sensitive. No checkpoint conversion is required.
- **Parallel text generation (Wave 59).** Up to 16 branches share one prompt and keep private suffixes. DeepConf can retire low-confidence branches. The default returns all choices; requesting one confidence-weighted answer is a selection policy, not equivalent to drawing a single sample.
- **XDNA 2 prefill (Wave 60).** One eight-column NPU module contains both projections of the shared expert. For eligible layer-first prompts, the scheduler splits work in layers 0–19 between XDNA 2, Zen 5 and the GPU. The router remains a separate feature.

## Recorded Strix Halo results

These are development measurements from the v0.0.2 series, not a new end-to-end benchmark of every release configuration.

| Workload | Configuration | Result |
|---|---|---:|
| Prefill, 65,532 tokens | Shared-expert offload disabled | 77.4208 s · 846.4 tok/s |
| Same prompt | Shared-expert offload forced on | 75.5225 s · 867.7 tok/s |
| Warm greedy decode, 8 branches | 31 decode passes | 63.10 tok/s aggregate |
| Warm greedy decode, 16 branches | 31 decode passes | 78.09 tok/s aggregate |

**Prefill:** one paired run on the 128 GB EVO-X2, offload on then off, no prefix hit. The observed difference was 1.90 s (2.5% higher throughput). Both runs emitted the same 16 greedy token IDs. A separate 16K development check matched 32/32 IDs. These comparisons do not establish bitwise equivalence of intermediate arithmetic or a speedup on all prompts.

To compare the two prefill modes with the same token-ID file, set `DSV41_NPU_PREFILL=1` and then `0` with `--cache-gib 80 --max-seq 70000 --prefill-chunk 16384 --max-new 16 --temperature 0 --no-dspark --no-sam`. The control disables shared-expert offload, not all NPU activity.

**Parallel decode:** 132-token prompt, second turn, 128-token prefix hit, 96 GiB cache, high GPU performance state, 32 tokens per branch with pruning off. Rates exclude the first token per branch and prefill. They are not single-stream rates or HTTP throughput.

## Upgrade and verification

Build from a clean checkout. Set the IREE paths as described in the [README](README.md). Use a compatible `loom-compile` for XDNA 2. `make xdna` explicitly requires the compiler and builds both the lookahead router and `deepstrix_prefill_8col.xdna`. `DSV41_NPU_PREFILL=0` disables the new offload path; `--npu-prefill` controls the older INT8 path instead.

The HTTP server now binds to `127.0.0.1` by default. Use inline base64 images. Only on an isolated, trusted server should you enable file and network image sources with `DSV41_TRUST_IMAGE_LOCATIONS=1`. There is no built-in access control.

The release build passed the ISA audit for 452 GPU kernels (175 FP8, 189 ops, 88 MXFP4), with no Wave64 kernels, register spills, private segments, scratch operations or vector divides reported. The native executable links to `libiree.so` without HIP, HSA, ROCm or XRT runtime dependencies.

```sh
make -j3
make xdna
make audit check-ldd
python3 -m unittest discover -s tests
```

[Previous release notes](RELEASE_NOTES_v0.0.1.md) · [Compare source](https://github.com/HawgAuto/DeepStrix/compare/v0.0.1...v0.0.2)
