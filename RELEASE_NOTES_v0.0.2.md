# DeepStrix v0.0.2 · December 18, 2026

This source release adds image input, parallel text generation and XDNA 2 shared-expert prefill to the Strix Halo engine. It uses the same official DeepSeek-V4.1-Flash-1214 checkpoint as v0.0.1. No model weights or compiled binaries are included.

## What changed

- **Prefill and decoding (Waves 42–46).** Layer-first prefill can hand off to decode without copying the entire prefix. The engine reuses command graphs, overlaps SSD reads with routing, fixes DSpark KV gaps, and adds lossless BF16 storage and optional FP8 compression. The sampler adds a Philox-based Gumbel path, and the tool parser handles incremental DSML tags.
- **Vision and long context (Waves 47–55).** The native vision transformer and aligner handle image prompts. The engine caches image embeddings, packs indexer keys into 68-byte slots, computes RoPE on demand and uses block bounds to skip unnecessary indexer work. Cache lookup, route bookkeeping and binary worker requests reduce per-step CPU work.
- **Memory and session handling (Waves 56–58).** Layer-first prefill overlaps reads with compute and can prewarm later experts. D4KV v3 stores blocks and leaves in aligned slabs with a checksummed write-ahead log. The server schedules by session affinity; use `--affinity-max-wait 0` for FIFO. Use a fresh private `--kv-cache-dir` on upgrade; cached state can be sensitive. No checkpoint conversion is required.
- **Parallel text generation (Wave 59).** Best-of-N shares the prompt KV cache across branches and stores each continuation separately. DeepConf can stop low-confidence branches while the others continue.
- **XDNA 2 prefill (Wave 60).** One eight-column NPU module contains both projections of the shared expert. For eligible layer-first prompts, the scheduler splits work in layers 0–19 between XDNA 2, Zen 5 and the GPU. The router remains a separate feature.

## Agent swarms, concurrent serving and Best-of-N

- **Agent swarms:** a planner, coder and reviewer can share one loaded model through the OpenAI or Anthropic API. Each agent sends its own history. The client coordinates roles and tool execution; the engine reuses matching prefixes and can prewarm experts between sessions.
- **Concurrent serving:** HTTP requests can overlap, but a single worker queues independent generations. Matching prompt prefixes can go next until the oldest request has waited 15 seconds. The worker checks at turn boundaries, not mid-generation. Use `--affinity-max-wait 0` for FIFO or inspect `scheduler` at `GET /health`.
- **Best-of-N:** one text prompt can produce up to 16 parallel continuations. On non-streaming `/v1/chat/completions`, `"n": 8` returns eight choices. Add `"parallel_thinking": {"return_all_branches": false}` to select one by confidence-weighted voting over identical trimmed answers. Add `"mode": "deepconf_online"` inside that object to stop low-confidence branches early. Voting does not verify correctness.

[Request example and scheduling details](https://github.com/HawgAuto/DeepStrix#agent-swarms-and-concurrent-serving)

## Recorded Strix Halo results

These are development measurements from the v0.0.2 series, not a new end-to-end benchmark of every release configuration.

### Single-stream prefill and decode

One request, one answer (`n=1`). Each pair repeats the same prompt in one process. **Cold** is the first turn after model load; **warm** is the second. Neither includes startup or HTTP queue time. Rates are in tokens per second.

| Workload | Turn | Reused / input | Prefill | Prefill time | Decode | Decode time |
|---|---|---:|---:|---:|---:|---:|
| Code · speculative | Cold | 0 / 83 | 5.6 | 14.8659 s | **11.11** | 4.86 s |
| Code · speculative | Warm | 0 / 83 | 23.2 | 3.5789 s | **22.59** | 2.39 s |
| Short prompt · no drafting | Cold | 0 / 132 | 7.3 | 18.0298 s | **9.55** | 3.25 s |
| Short prompt · no drafting | Warm | 128 / 132 | 670.8¹ | 0.1968 s | **13.69** | 2.26 s |

¹ **670.8 tok/s is the effective rate including cache hits.** The engine restored 128 tokens and processed only 4 more in 0.1968 s (about 20.3 new prompt tok/s including restore). The code prompt processed all 83 tokens on both turns.

Prefill produces the first output token. The decode timer covers the next 54 tokens for code and 31 for the short prompt. These are different workloads, not a controlled comparison of drafting on versus off.

**Single-stream test conditions:** 128 GB EVO-X2, one cold/warm pair per workload. The Wave 57A code run used DSpark and shadow lookahead (89.4 GiB expert cache plus 6.5 GiB draft slab), averaging 5.40 tokens per pass. The Wave 59 short-prompt run used a 96 GiB expert cache and one token per pass. To measure your own pair, pass `--turns 2` with the same token file and check `prefix_hit` on both turns. For the non-speculative path, add `--no-dspark --no-sam`.

### Long-prompt prefill and aggregate branch throughput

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

Build from a clean checkout. Set the IREE paths as described in the [README](https://github.com/HawgAuto/DeepStrix#quick-start). Use a compatible `loom-compile` for XDNA 2. `make xdna` explicitly requires the compiler and builds both the lookahead router and `deepstrix_prefill_8col.xdna`. `DSV41_NPU_PREFILL=0` disables the new offload path; `--npu-prefill` controls the older INT8 path instead.

The HTTP server now binds to `127.0.0.1` by default. Use inline base64 images. Only on an isolated, trusted server should you enable file and network image sources with `DSV41_TRUST_IMAGE_LOCATIONS=1`. There is no built-in access control.

The release build passed the ISA audit for 452 GPU kernels (175 FP8, 189 ops, 88 MXFP4), with no Wave64 kernels, register spills, private segments, scratch operations or vector divides reported. The native executable links to `libiree.so` without HIP, HSA, ROCm or XRT runtime dependencies.

```sh
make -j3
make xdna
make audit check-ldd
python3 -m unittest discover -s tests
```

[Previous release notes](https://github.com/HawgAuto/DeepStrix/releases/tag/v0.0.1) · [Compare source](https://github.com/HawgAuto/DeepStrix/compare/v0.0.1...v0.0.2)
