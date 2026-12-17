---
name: Bug Report
about: Report a crash, correctness mismatch, or performance regression in DeepStrix
title: "[Bug] "
labels: bug
---

## Description
A clear description of the bug or parity discrepancy.

## Hardware & Environment
- Host / APU: (e.g., AMD Ryzen AI Max+ 395 / Strix Halo, 128 GB LPDDR5X)
- Kernel & OS: (`uname -a`)
- NVMe storage layout: (single drive / RAID / packed dirs)
- Compiler / IREE version:

## Reproduction Command
```bash
./build/dsv41-fullbox ...
```

## Expected vs Actual Behavior
Include exact token IDs, stderr logs, and `audit_isa.py` output if applicable.
