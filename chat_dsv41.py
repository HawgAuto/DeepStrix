#!/usr/bin/env python3
"""Interactive / single-prompt CLI wrapper for dsv41-stream (full unquantized DeepSeek-V4.1-Flash-1214).

Uses the official tokenizer.json to encode prompts and stream decoded tokens live from
build/dsv41-stream without loading PyTorch or any Python ML runtime.
"""
import argparse
import subprocess
import sys
from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser(description="Run full unquantized DeepSeek-V4.1-Flash-1214 on hawg")
    ap.add_argument("--model", default="./DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--bin", default="./build/dsv41-stream")
    ap.add_argument("--engram-meta", default="./build/engram_meta.bin")
    ap.add_argument("--prompt", default="Write a fast C implementation of an open-addressing hash table.")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--cache-gib", type=float, default=0.0, help="0 = auto (MemAvailable - 10 GiB)")
    ap.add_argument("--io-qd", type=int, default=16)
    ap.add_argument("--raw", action="store_true", help="Do not wrap prompt in user chat tags")
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--no-lookahead", action="store_true")
    ap.add_argument("--no-dspark", action="store_true")
    ap.add_argument("--no-sam", action="store_true")
    ap.add_argument("--no-head-screen", action="store_true")
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--packed-dirs", default="")
    args = ap.parse_args()

    tok_path = f"{args.model}/tokenizer.json"
    tok = Tokenizer.from_file(tok_path)

    text = args.prompt if args.raw else f"<｜begin▁of▁sentence｜><｜User｜>{args.prompt}<｜Assistant｜>"
    ids = tok.encode(text, add_special_tokens=False).ids
    csv = ",".join(str(x) for x in ids)

    cmd = [
        args.bin,
        "--model", args.model,
        "--engram-meta", args.engram_meta,
        "--tokens", csv,
        "--max-new", str(args.max_new),
        "--io-qd", str(args.io_qd),
    ]
    if args.cache_gib > 0:
        cmd += ["--cache-gib", str(args.cache_gib)]
    if args.no_prefetch:
        cmd.append("--no-prefetch")
    if args.no_lookahead:
        cmd.append("--no-lookahead")
    if args.no_dspark:
        cmd.append("--no-dspark")
    if args.no_sam:
        cmd.append("--no-sam")
    if args.no_head_screen:
        cmd.append("--no-head-screen")
    if args.no_graphs:
        cmd.append("--no-graphs")
    if args.packed_dirs:
        cmd += ["--packed-dirs", args.packed_dirs]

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
