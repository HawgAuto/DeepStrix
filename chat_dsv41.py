#!/usr/bin/env python3
"""Interactive / single-prompt CLI wrapper for dsv41-fullbox (DeepStrix, full unquantized DeepSeek-V4.1-Flash-1214).

Uses the official tokenizer.json to encode prompts and stream decoded tokens live from
build/dsv41-fullbox without loading PyTorch or any Python ML runtime.
"""
import argparse
import subprocess
import sys
from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser(description="Run full unquantized DeepSeek-V4.1-Flash-1214 via DeepStrix (dsv41-fullbox)")
    ap.add_argument("--model", default="./DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--bin", default="./build/dsv41-fullbox")
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--engram-meta", default="./build/engram_meta.bin")
    ap.add_argument("--prompt", default="Write a fast C implementation of an open-addressing hash table.")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--max-seq", type=int, default=32768)
    ap.add_argument("--cache-gib", type=float, default=0.0, help="0 = auto (MemAvailable - headroom)")
    ap.add_argument("--headroom-gib", type=float, default=10.0, help="Safety RAM headroom; 0 disables clamping")
    ap.add_argument("--engram-cache-mb", type=int, default=1024)
    ap.add_argument("--io-qd", type=int, default=64)
    ap.add_argument("--npu-leads", type=int, default=2)
    ap.add_argument("--dspark-max-k", type=int, default=5)
    ap.add_argument("--load-hot-experts", default="")
    ap.add_argument("--packed-dirs", default="")
    ap.add_argument("--raw", action="store_true", help="Do not wrap prompt in user chat tags")
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--no-npu", action="store_true")
    ap.add_argument("--no-npu-router", action="store_true")
    ap.add_argument("--no-dspark", action="store_true")
    ap.add_argument("--no-dspark-slab", action="store_true")
    ap.add_argument("--no-sam", action="store_true")
    ap.add_argument("--no-head-screen", action="store_true")
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()

    tok_path = f"{args.model}/tokenizer.json"
    tok = Tokenizer.from_file(tok_path)

    text = args.prompt if args.raw else f"<｜begin▁of▁sentence｜><｜User｜>{args.prompt}<｜Assistant｜>"
    ids = tok.encode(text, add_special_tokens=False).ids
    csv = ",".join(str(x) for x in ids)

    cmd = [
        args.bin,
        "--model", args.model,
        "--build-dir", args.build_dir,
        "--engram-meta", args.engram_meta,
        "--tokens", csv,
        "--max-new", str(args.max_new),
        "--max-seq", str(args.max_seq),
        "--headroom-gib", str(args.headroom_gib),
        "--engram-cache-mb", str(args.engram_cache_mb),
        "--io-qd", str(args.io_qd),
        "--npu-leads", str(args.npu_leads),
        "--dspark-max-k", str(args.dspark_max_k),
    ]
    if args.cache_gib > 0:
        cmd += ["--cache-gib", str(args.cache_gib)]
    if args.load_hot_experts:
        cmd += ["--load-hot-experts", args.load_hot_experts]
    if args.packed_dirs:
        cmd += ["--packed-dirs", args.packed_dirs]
    if args.no_prefetch:
        cmd.append("--no-prefetch")
    if args.no_npu:
        cmd.append("--no-npu")
    if args.no_npu_router:
        cmd.append("--no-npu-router")
    if args.no_dspark:
        cmd.append("--no-dspark")
    if args.no_dspark_slab:
        cmd.append("--no-dspark-slab")
    if args.no_sam:
        cmd.append("--no-sam")
    if args.no_head_screen:
        cmd.append("--no-head-screen")
    if args.no_graphs:
        cmd.append("--no-graphs")
    if args.profile:
        cmd.append("--profile")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1)
    assert proc.stdout is not None
    gen_ids = []
    prev_text = ""
    buf = ""
    while True:
        ch = proc.stdout.read(1)
        if not ch:
            break
        if ch.isspace():
            if buf:
                tid = int(buf)
                buf = ""
                gen_ids.append(tid)
                cur_text = tok.decode(gen_ids, skip_special_tokens=False)
                if cur_text.startswith(prev_text):
                    sys.stdout.write(cur_text[len(prev_text):])
                    sys.stdout.flush()
                prev_text = cur_text
        else:
            buf += ch
    proc.wait()
    print()
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
