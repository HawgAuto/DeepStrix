#!/usr/bin/env python3
"""Generate exact DeepSeek-V4.1 Engram hash metadata (engram_meta.bin) from official tokenizer.json.

Matches official inference/engram.py bit-for-bit:
  - compressed token map (NFKC -> NFD -> StripAccents -> Lowercase -> ws collapse -> strip)
  - prime bucket sizes per (engram_layer, ngram_size, head)
  - cumulative offsets per engram_layer
  - per-layer odd hash multipliers from np.random.default_rng(10007 * layer_id)
"""
import argparse
import math
import struct
import sys
import numpy as np


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    r = int(math.isqrt(n))
    for d in range(3, r + 1, 2):
        if n % d == 0:
            return False
    return True


def find_next_prime(start: int, seen: set) -> int:
    c = start + 1
    while c in seen or not is_prime(c):
        c += 1
    return c


def build_compressed_token_map(tokenizer_json: str, vocab_size: int):
    from tokenizers import Tokenizer, Regex, normalizers

    tok = Tokenizer.from_file(tokenizer_json)
    sentinel = "\ue000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])

    key_to_new = {}
    lookup = [0] * vocab_size
    for tid in range(vocab_size):
        text = tok.decode([tid], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tok.id_to_token(tid) or ""
        else:
            norm = normalizer.normalize_str(text)
            key = norm if norm else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid
    return lookup, len(key_to_new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    vocab_size = 129280
    layer_ids = (1, 14)
    max_ngram = 4
    n_heads = 8
    engram_vocab = 16000000
    pad_orig = 2

    lookup, comp_vocab = build_compressed_token_map(args.tokenizer, vocab_size)
    print(f"Compressed vocab size: {comp_vocab} (expected 99092)")
    pad_id = lookup[pad_orig]

    seen = set()
    primes = np.zeros((2, 24), dtype=np.uint64)
    offsets = np.zeros((2, 24), dtype=np.uint64)
    for li in range(2):
        col = 0
        off = 0
        for _ in range(max_ngram - 1):
            cur = engram_vocab - 1
            for _ in range(n_heads):
                cur = find_next_prime(cur, seen)
                seen.add(cur)
                primes[li, col] = cur
                offsets[li, col] = off
                off += cur
                col += 1
        print(f"Layer {layer_ids[li]} total engram rows = {off}")

    max_long = np.iinfo(np.int64).max
    bound = max(1, (max_long // comp_vocab) // 2)
    mults = np.zeros((2, 4), dtype=np.uint64)
    for li, lid in enumerate(layer_ids):
        rng = np.random.default_rng(10007 * lid)
        vals = rng.integers(low=0, high=bound, size=(max_ngram,), dtype=np.int64)
        mults[li] = (vals * 2 + 1).astype(np.uint64)

    with open(args.output, "wb") as f:
        f.write(struct.pack("<III", 0x454E4731, vocab_size, pad_id))
        f.write(np.array(lookup, dtype=np.int32).tobytes())
        f.write(primes.tobytes())
        f.write(offsets.tobytes())
        f.write(mults.tobytes())
    print(f"Wrote {args.output} cleanly!")


if __name__ == "__main__":
    main()
