# DeepStrix v0.0.2 · December 18, 2026

This source release uses the same official DeepSeek-V4.1-Flash-1214 checkpoint as v0.0.1. No model weights or compiled binaries are included.

## What's new in v0.0.2

- **Faster long prompts.** With XDNA 2 helping the GPU, DeepStrix processed a 64K prompt at **867.7 tok/s**, up from 846.4 tok/s in the same test without shared-expert offload.
- **Image input.** Send images alongside text through the OpenAI or Anthropic API.
- **[Agent swarms and concurrent serving](https://github.com/HawgAuto/DeepStrix#agent-swarms-and-concurrent-serving).** Agents share one loaded model. The server queues requests and can reuse session state from disk.
- **[Best-of-N and DeepConf](https://github.com/HawgAuto/DeepStrix#best-of-n-and-deepconf).** Generate up to 16 answers in parallel from one prompt and optionally stop weaker branches early.

## Recorded Strix Halo results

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

The Wave 52 runs used a 73.4 GiB expert cache at 8K and 89.4 GiB at 32K and 64K. The Wave 56B run also used 89.4 GiB. To measure cold and warm prefill, use the same long token file with `--turns 2 --no-prefix-cache` and check for `prefix_hit=0` on both turns.

Wave 60 tested offload on (75.5225 s) then off (77.4208 s). The 2.5% throughput gain is specific to this pair. A separate 16K check matched 32/32 output IDs. Matching outputs do not prove bitwise equivalence of intermediate arithmetic.

To compare the two prefill modes with the same token-ID file, set `DSV41_NPU_PREFILL=1` and then `0` with `--cache-gib 80 --max-seq 70000 --prefill-chunk 16384 --max-new 16 --temperature 0 --no-dspark --no-sam`. The control disables shared-expert offload, not all NPU activity.

### Single-stream decode

| Prompt | Cold (tok/s) | Warm (tok/s) | Tokens timed per turn |
|---|---:|---:|---:|
| Code, 83 tokens · DSpark | 11.11 | **22.59** | 54 |
| Short prompt, 132 tokens · no drafting | 9.55 | **13.69** | 31 |

Prefill produces the first output token. Decode measures the tokens that follow. These short prompts test generation speed, not sustained prefill. The warm 132-token turn reused 128 prompt tokens; the code run reused none.

The Wave 57A code run used DSpark and shadow lookahead (89.4 GiB expert cache plus 6.5 GiB draft slab), averaging 5.40 tokens per pass. The Wave 59 short-prompt run used a 96 GiB expert cache and one token per pass. The prompts differ, so these results do not isolate the effect of drafting.

### Best-of-N decode

| Branches | Aggregate decode (tok/s) | Time per pass |
|---:|---:|---:|
| 8 | 63.10 | 126.8 ms |
| 16 | 78.09 | 204.9 ms |

**Parallel decode:** 132-token prompt, second turn, 128-token prefix hit, 96 GiB cache, high GPU performance state, 32 tokens per branch with pruning off. Rates exclude the first token per branch and prefill. They are not single-stream rates or HTTP throughput.

## Agent swarms, concurrent serving and Best-of-N

- **Agent swarms:** a planner, coder and reviewer can share one loaded model through the OpenAI or Anthropic API. Each agent sends its own history. The client coordinates roles and tool execution; the engine reuses matching prefixes and can prewarm experts between sessions.
- **Concurrent serving:** HTTP requests can overlap, but a single worker queues independent generations. Matching prompt prefixes can go next until the oldest request has waited 15 seconds. The worker checks at turn boundaries, not mid-generation. Use `--affinity-max-wait 0` for FIFO or inspect `scheduler` at `GET /health`.
- **Best-of-N:** one text prompt can produce up to 16 parallel continuations. On non-streaming `/v1/chat/completions`, `"n": 8` returns eight choices. Add `"parallel_thinking": {"return_all_branches": false}` to select one by confidence-weighted voting over identical trimmed answers. Add `"mode": "deepconf_online"` inside that object to stop low-confidence branches early. Voting does not verify correctness.

[Request example and scheduling details](https://github.com/HawgAuto/DeepStrix#agent-swarms-and-concurrent-serving)

## Implementation details

- **Prefill and decoding (Waves 42–46).** Layer-first prefill can hand off to decode without copying the entire prefix. The engine reuses command graphs, overlaps SSD reads with routing, fixes DSpark KV gaps, and adds lossless BF16 storage and optional FP8 compression. The sampler adds a Philox-based Gumbel path, and the tool parser handles incremental DSML tags.
- **Vision and long context (Waves 47–55).** The native vision transformer and aligner handle image prompts. The engine caches image embeddings, packs indexer keys into 68-byte slots, computes RoPE on demand and uses block bounds to skip unnecessary indexer work. Cache lookup, route bookkeeping and binary worker requests reduce per-step CPU work.
- **Memory and session handling (Waves 56–58).** Layer-first prefill overlaps reads with compute and can prewarm later experts. D4KV v3 stores blocks and leaves in aligned slabs with a checksummed write-ahead log. The server schedules by session affinity; use `--affinity-max-wait 0` for FIFO. Use a fresh private `--kv-cache-dir` on upgrade; cached state can be sensitive. No checkpoint conversion is required.
- **Parallel text generation (Wave 59).** Best-of-N shares the prompt KV cache across branches and stores each continuation separately. DeepConf can stop low-confidence branches while the others continue.
- **XDNA 2 prefill (Wave 60).** One eight-column NPU module contains both projections of the shared expert. For eligible layer-first prompts, the scheduler splits work in layers 0–19 between XDNA 2, Zen 5 and the GPU. The router remains a separate feature.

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
