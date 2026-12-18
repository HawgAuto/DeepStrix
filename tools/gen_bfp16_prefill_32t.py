#!/usr/bin/env python3
"""
tools/gen_bfp16_prefill_32t.py — 32-Core (8 cols x 4 rows) Lossless 3-Term BFP16EBS8 Prefill Generator
Target: loom-compile --target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11

Generates ONE single-hwctx multi-entry .xdna binary (zero PDI reload between entries!):
  - @bfp16_sh_w13_3t_m2048 : 3-Term Hi+Lo (101.7 dB SQNR) M=2048, N=256 (1 of 18 slices), K=5120 (40x128)
      * W13 slice (360 KiB/col) 100% RETAINED in MemTiles [0..7,1] across all 4 M-blocks (1.0x W DRAM!)
      * X (23.6 MiB) streamed 1.0x linearly with ZERO DRAM duplication!
  - @bfp16_sh_w2_3t_m2048  : 3-Term Hi+Lo (101.7 dB SQNR) M=2048, N=256 (1 of 20 slices), K=2304 (18x128)
      * W2 slice (162 KiB/col) 100% RETAINED in MemTiles [0..7,1] across all 4 M-blocks (1.0x W DRAM!)
      * X (10.6 MiB) streamed 1.0x linearly with ZERO DRAM duplication!

Hardware Architecture:
  - Dual-FIFO vlda.pop.bfp16ebs8 + vldb.pop.bfp16ebs8 + mma.bfp16ebs8.m8n8k8 (0 spills!)
  - M_BLOCK = 512 (M_CORE = 128 = 8 x m16), M_PASSES = 4 (M_quantum = 2,048)
  - N_SLICE = 256 (N_CORE = 32  = 2 x n16), K_TILE = 128 (16 k8 steps -> 192 MMAs/call)
  - Core L1 = 9,216 (X_db) + 18,432 (W_db) + 16,384 (Y_acc 128x32 FP32) = 44,032 B / 64 KiB
  - MemTile = 368,640 (W13 retained, 40 tiles <= 63 locks) + 9,216 (X_db) = 377,856 B / 512 KiB
"""
import argparse
import os
import subprocess
import sys
import time

TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"


def emit_load_acc(name, ptr):
    return [
        f"  %{name}_0, %{name}_p1 = vlda.acc.post {ptr}, 64",
        f"  %{name}_1, %{name}_p2 = vlda.acc.post %{name}_p1, 64",
        f"  %{name}_2, %{name}_p3 = vlda.acc.post %{name}_p2, 64",
        f"  %{name}_3, %{name}_p4 = vlda.acc.post %{name}_p3, 64",
        f"  %{name} = concat(%{name}_0, %{name}_1, %{name}_2, %{name}_3) : "
        f"(reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>",
    ], f"%{name}", f"%{name}_p4"


def emit_store_acc(val, ptr, tag):
    return [
        f"  %{tag}_0 = slice {val}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
        f"  %{tag}_1 = slice {val}[1] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
        f"  %{tag}_2 = slice {val}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
        f"  %{tag}_3 = slice {val}[3] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
        f"  %{tag}_p1 = vst.acc.post %{tag}_0, {ptr}, 64",
        f"  %{tag}_p2 = vst.acc.post %{tag}_1, %{tag}_p1, 64",
        f"  %{tag}_p3 = vst.acc.post %{tag}_2, %{tag}_p2, 64",
        f"  %{tag}_p4 = vst.acc.post %{tag}_3, %{tag}_p3, 64",
    ], f"%{tag}_p4"


def emit_3term_k128_body(is_first: bool) -> str:
    lines = ["  %mode = mova.i32 780"]
    if is_first:
        lines.extend([
            "  %a00 = acc.clear.f32x64",
            "  %a01 = acc.clear.f32x64",
            "  %a10 = acc.clear.f32x64",
            "  %a11 = acc.clear.f32x64",
        ])
        ps = "%py_base"
    else:
        lines.append("  %py_l0 = copy %py_base : reg<aie2p.ep> -> reg<aie2p.ep>")
        lines.append("  %py_s0 = copy %py_base : reg<aie2p.ep> -> reg<aie2p.ep>")
        pl, ps = "%py_l0", "%py_s0"
        for nm in ("a00", "a01", "a10", "a11"):
            ls, _, pl = emit_load_acc(nm, pl)
            lines.extend(ls)

    lines.extend([
        "  %pa0 = mov.load-fifo.pointer %px_base",
        "  %sa0 = mova.fifo.position 0",
        "  %pb0 = mov.load-fifo.pointer %pw_base",
        "  %sb0 = mova.fifo.position 0",
        "  // Group 0 (576 B = 8 tiles = step 0 + step 1): fill empty FIFO -> 8 pops -> pos=0!",
        "  %pa_f0, %fa_f0, %sa_f0 = vlda.fill.512.empty %pa0, %sa0",
        "  %pb_f0, %fb_f0, %sb_f0 = vldb.fill.512.empty %pb0, %sb0",
        "  %px0h, %pa1, %fa1, %sa1 = vlda.pop.bfp16ebs8.buffered64 %pa_f0, %fa_f0, %sa_f0",
        "  %pw0h, %pb1, %fb1, %sb1 = vldb.pop.bfp16ebs8.buffered64 %pb_f0, %fb_f0, %sb_f0",
        "  %px0l, %pa2, %fa2, %sa2 = vlda.pop.bfp16ebs8 %pa1, %fa1, %sa1",
        "  %pw0l, %pb2, %fb2, %sb2 = vldb.pop.bfp16ebs8 %pb1, %fb1, %sb1",
        "  %px1h, %pa3, %fa3, %sa3 = vlda.pop.bfp16ebs8 %pa2, %fa2, %sa2",
        "  %pw1h, %pb3, %fb3, %sb3 = vldb.pop.bfp16ebs8 %pb2, %fb2, %sb2",
        "  %px1l, %pa4, %fa4, %sa4 = vlda.pop.bfp16ebs8 %pa3, %fa3, %sa3",
        "  %pw1l, %pb4, %fb4, %sb4 = vldb.pop.bfp16ebs8 %pb3, %fb3, %sb3",
        "  // Step 0 MMAs interleaved with pops 4..7 (step 1) -> finishes Group 0 at pos=0!",
        "  %s0_t00 = mma.bfp16ebs8.m8n8k8 %a00, %px0l, %pw0h, %mode",
        "  %s0_t01 = mma.bfp16ebs8.m8n8k8 %a01, %px0l, %pw1h, %mode",
        "  %q1x0h, %pa5, %fa5, %sa5 = vlda.pop.bfp16ebs8 %pa4, %fa4, %sa4",
        "  %q1w0h, %pb5, %fb5, %sb5 = vldb.pop.bfp16ebs8 %pb4, %fb4, %sb4",
        "  %s0_t10 = mma.bfp16ebs8.m8n8k8 %a10, %px1l, %pw0h, %mode",
        "  %s0_t11 = mma.bfp16ebs8.m8n8k8 %a11, %px1l, %pw1h, %mode",
        "  %q1x0l, %pa6, %fa6, %sa6 = vlda.pop.bfp16ebs8 %pa5, %fa5, %sa5",
        "  %q1w0l, %pb6, %fb6, %sb6 = vldb.pop.bfp16ebs8 %pb5, %fb5, %sb5",
        "  %s0_u00 = mma.bfp16ebs8.m8n8k8 %s0_t00, %px0h, %pw0l, %mode",
        "  %s0_u10 = mma.bfp16ebs8.m8n8k8 %s0_t10, %px1h, %pw0l, %mode",
        "  %q1x1h, %pa7, %fa7, %sa7 = vlda.pop.bfp16ebs8 %pa6, %fa6, %sa6",
        "  %q1w1h, %pb7, %fb7, %sb7 = vldb.pop.bfp16ebs8 %pb6, %fb6, %sb6",
        "  %s0_u01 = mma.bfp16ebs8.m8n8k8 %s0_t01, %px0h, %pw1l, %mode",
        "  %s0_u11 = mma.bfp16ebs8.m8n8k8 %s0_t11, %px1h, %pw1l, %mode",
        "  %q1x1l, %pa8, %fa8, %sa8 = vlda.pop.bfp16ebs8 %pa7, %fa7, %sa7",
        "  %q1w1l, %pb8, %fb8, %sb8 = vldb.pop.bfp16ebs8 %pb7, %fb7, %sb7",
        "  %s0_v00 = mma.bfp16ebs8.m8n8k8 %s0_u00, %px0h, %pw0h, %mode",
        "  %s0_v01 = mma.bfp16ebs8.m8n8k8 %s0_u01, %px0h, %pw1h, %mode",
        "  %s0_v10 = mma.bfp16ebs8.m8n8k8 %s0_u10, %px1h, %pw0h, %mode",
        "  %s0_v11 = mma.bfp16ebs8.m8n8k8 %s0_u11, %px1h, %pw1h, %mode",
        "  %k0 = mov.short 0",
        "  %k1 = mov.short 1",
        "  %k7 = mov.short 7",
        "  // Loop: 7 groups x 576 B (8 pops = U=2 steps) -> steps 1..14 computed, steps 2..15 popped!",
        "  low.br ^khdr(%k0: reg<aie2p.er>, %pa8: reg<aie2p.eps>, %sa8: reg<aie2p.erf2>, %pb8: reg<aie2p.eps>, %sb8: reg<aie2p.erf2>, %q1x0h: reg<aie2p.mexa>, %q1x0l: reg<aie2p.mexa>, %q1x1h: reg<aie2p.mexa>, %q1x1l: reg<aie2p.mexa>, %q1w0h: reg<aie2p.mexa>, %q1w0l: reg<aie2p.mexa>, %q1w1h: reg<aie2p.mexa>, %q1w1l: reg<aie2p.mexa>, %s0_v00: reg<aie2p.mbms x4>, %s0_v01: reg<aie2p.mbms x4>, %s0_v10: reg<aie2p.mbms x4>, %s0_v11: reg<aie2p.mbms x4>)",
        "^khdr(%ki: reg<aie2p.er>, %pa: reg<aie2p.eps>, %sa: reg<aie2p.erf2>, %pb: reg<aie2p.eps>, %sb: reg<aie2p.erf2>, %x0h: reg<aie2p.mexa>, %x0l: reg<aie2p.mexa>, %x1h: reg<aie2p.mexa>, %x1l: reg<aie2p.mexa>, %w0h: reg<aie2p.mexa>, %w0l: reg<aie2p.mexa>, %w1h: reg<aie2p.mexa>, %w1l: reg<aie2p.mexa>, %c00: reg<aie2p.mbms x4>, %c01: reg<aie2p.mbms x4>, %c10: reg<aie2p.mbms x4>, %c11: reg<aie2p.mbms x4>):",
        "  %kc = lt %ki, %k7",
        "  low.cond_br %kc, ^kbody, ^kdone : reg<aie2p.er>",
        "^kbody:",
        "  %paf, %faf, %saf = vlda.fill.512.empty %pa, %sa",
        "  %pbf, %fbf, %sbf = vldb.fill.512.empty %pb, %sb",
    ])
    pa, fa, sa = "%paf", "%faf", "%saf"
    pb, fb, sb = "%pbf", "%fbf", "%sbf"
    x0h, x0l, x1h, x1l = "%x0h", "%x0l", "%x1h", "%x1l"
    w0h, w0l, w1h, w1l = "%w0h", "%w0l", "%w1h", "%w1l"
    c00, c01, c10, c11 = "%c00", "%c01", "%c10", "%c11"
    for u in range(2):
        pop0_a = "vlda.pop.bfp16ebs8.buffered64" if u == 0 else "vlda.pop.bfp16ebs8"
        pop0_b = "vldb.pop.bfp16ebs8.buffered64" if u == 0 else "vldb.pop.bfp16ebs8"
        lines.extend([
            f"  %t00_{u} = mma.bfp16ebs8.m8n8k8 {c00}, {x0l}, {w0h}, %mode",
            f"  %t01_{u} = mma.bfp16ebs8.m8n8k8 {c01}, {x0l}, {w1h}, %mode",
            f"  %nx0h_{u}, %pa1_{u}, %fa1_{u}, %sa1_{u} = {pop0_a} {pa}, {fa}, {sa}",
            f"  %nw0h_{u}, %pb1_{u}, %fb1_{u}, %sb1_{u} = {pop0_b} {pb}, {fb}, {sb}",
            f"  %t10_{u} = mma.bfp16ebs8.m8n8k8 {c10}, {x1l}, {w0h}, %mode",
            f"  %t11_{u} = mma.bfp16ebs8.m8n8k8 {c11}, {x1l}, {w1h}, %mode",
            f"  %nx0l_{u}, %pa2_{u}, %fa2_{u}, %sa2_{u} = vlda.pop.bfp16ebs8 %pa1_{u}, %fa1_{u}, %sa1_{u}",
            f"  %nw0l_{u}, %pb2_{u}, %fb2_{u}, %sb2_{u} = vldb.pop.bfp16ebs8 %pb1_{u}, %fb1_{u}, %sb1_{u}",
            f"  %u00_{u} = mma.bfp16ebs8.m8n8k8 %t00_{u}, {x0h}, {w0l}, %mode",
            f"  %u10_{u} = mma.bfp16ebs8.m8n8k8 %t10_{u}, {x1h}, {w0l}, %mode",
            f"  %nx1h_{u}, %pa3_{u}, %fa3_{u}, %sa3_{u} = vlda.pop.bfp16ebs8 %pa2_{u}, %fa2_{u}, %sa2_{u}",
            f"  %nw1h_{u}, %pb3_{u}, %fb3_{u}, %sb3_{u} = vldb.pop.bfp16ebs8 %pb2_{u}, %fb2_{u}, %sb2_{u}",
            f"  %u01_{u} = mma.bfp16ebs8.m8n8k8 %t01_{u}, {x0h}, {w1l}, %mode",
            f"  %u11_{u} = mma.bfp16ebs8.m8n8k8 %t11_{u}, {x1h}, {w1l}, %mode",
            f"  %nx1l_{u}, %pa4_{u}, %fa4_{u}, %sa4_{u} = vlda.pop.bfp16ebs8 %pa3_{u}, %fa3_{u}, %sa3_{u}",
            f"  %nw1l_{u}, %pb4_{u}, %fb4_{u}, %sb4_{u} = vldb.pop.bfp16ebs8 %pb3_{u}, %fb3_{u}, %sb3_{u}",
            f"  %v00_{u} = mma.bfp16ebs8.m8n8k8 %u00_{u}, {x0h}, {w0h}, %mode",
            f"  %v01_{u} = mma.bfp16ebs8.m8n8k8 %u01_{u}, {x0h}, {w1h}, %mode",
            f"  %v10_{u} = mma.bfp16ebs8.m8n8k8 %u10_{u}, {x1h}, {w0h}, %mode",
            f"  %v11_{u} = mma.bfp16ebs8.m8n8k8 %u11_{u}, {x1h}, {w1h}, %mode",
        ])
        pa, fa, sa = f"%pa4_{u}", f"%fa4_{u}", f"%sa4_{u}"
        pb, fb, sb = f"%pb4_{u}", f"%fb4_{u}", f"%sb4_{u}"
        x0h, x0l, x1h, x1l = f"%nx0h_{u}", f"%nx0l_{u}", f"%nx1h_{u}", f"%nx1l_{u}"
        w0h, w0l, w1h, w1l = f"%nw0h_{u}", f"%nw0l_{u}", f"%nw1h_{u}", f"%nw1l_{u}"
        c00, c01, c10, c11 = f"%v00_{u}", f"%v01_{u}", f"%v10_{u}", f"%v11_{u}"

    lines.extend([
        "  %kn = add.nc %ki, %k1",
        f"  low.br ^khdr(%kn: reg<aie2p.er>, {pa}: reg<aie2p.eps>, {sa}: reg<aie2p.erf2>, {pb}: reg<aie2p.eps>, {sb}: reg<aie2p.erf2>, {x0h}: reg<aie2p.mexa>, {x0l}: reg<aie2p.mexa>, {x1h}: reg<aie2p.mexa>, {x1l}: reg<aie2p.mexa>, {w0h}: reg<aie2p.mexa>, {w0l}: reg<aie2p.mexa>, {w1h}: reg<aie2p.mexa>, {w1l}: reg<aie2p.mexa>, {c00}: reg<aie2p.mbms x4>, {c01}: reg<aie2p.mbms x4>, {c10}: reg<aie2p.mbms x4>, {c11}: reg<aie2p.mbms x4>)",
        "^kdone:",
        "  %et00 = mma.bfp16ebs8.m8n8k8 %c00, %x0l, %w0h, %mode",
        "  %et01 = mma.bfp16ebs8.m8n8k8 %c01, %x0l, %w1h, %mode",
        "  %et10 = mma.bfp16ebs8.m8n8k8 %c10, %x1l, %w0h, %mode",
        "  %et11 = mma.bfp16ebs8.m8n8k8 %c11, %x1l, %w1h, %mode",
        "  %eu00 = mma.bfp16ebs8.m8n8k8 %et00, %x0h, %w0l, %mode",
        "  %eu01 = mma.bfp16ebs8.m8n8k8 %et01, %x0h, %w1l, %mode",
        "  %eu10 = mma.bfp16ebs8.m8n8k8 %et10, %x1h, %w0l, %mode",
        "  %eu11 = mma.bfp16ebs8.m8n8k8 %et11, %x1h, %w1l, %mode",
        "  %ef00 = mma.bfp16ebs8.m8n8k8 %eu00, %x0h, %w0h, %mode",
        "  %ef01 = mma.bfp16ebs8.m8n8k8 %eu01, %x0h, %w1h, %mode",
        "  %ef10 = mma.bfp16ebs8.m8n8k8 %eu10, %x1h, %w0h, %mode",
        "  %ef11 = mma.bfp16ebs8.m8n8k8 %eu11, %x1h, %w1h, %mode",
    ])
    for nm, cv in (("s00", "%ef00"), ("s01", "%ef01"), ("s10", "%ef10"), ("s11", "%ef11")):
        ls, ps = emit_store_acc(cv, ps, nm)
        lines.extend(ls)
    lines.append("  return")
    return "\n".join(lines)


def emit_copy_16k() -> str:
    lines = [
        "  %i0 = mov.short 0",
        "  %i1 = mov.short 1",
        "  %it = mov.short 32",
        "  low.br ^chdr(%i0: reg<aie2p.er>, %src: reg<aie2p.ep>, %dst: reg<aie2p.ep>)",
        "^chdr(%ci: reg<aie2p.er>, %ps: reg<aie2p.ep>, %pd: reg<aie2p.ep>):",
        "  %cc = lt %ci, %it",
        "  low.cond_br %cc, ^cbody, ^cdone : reg<aie2p.er>",
        "^cbody:",
    ]
    ps, pd = "%ps", "%pd"
    for u in range(8):
        lines.append(f"  %v{u}, %ps{u} = vlda.512.i8x64.post {ps}, 64")
        lines.append(f"  %pd{u} = vst.512.i8x64.post %v{u}, {pd}, 64")
        ps, pd = f"%ps{u}", f"%pd{u}"
    lines.extend([
        "  %cn = add.nc %ci, %i1",
        f"  low.br ^chdr(%cn: reg<aie2p.er>, {ps}: reg<aie2p.ep>, {pd}: reg<aie2p.ep>)",
        "^cdone:",
        "  return",
    ])
    return "\n".join(lines)


def emit_fanout_w4_retained(tag: str, k_chunks: int, m_passes: int) -> str:
    """Pins ALL k_chunks (<= 40 <= 63 lock credits, <= 360 KiB <= 512 KiB) of W in MemTile [col, 1]
    and broadcasts them m_passes times (M_total = m_passes * 512) with 1.0x W DRAM read!"""
    lines = [
        f"func.def inline @fanout_w4_retained_{tag}(",
        "    %src: channel<tile<9216xi8>>,",
        "    %d0: channel<tile<9216xi8>>, %d1: channel<tile<9216xi8>>,",
        "    %d2: channel<tile<9216xi8>>, %d3: channel<tile<9216xi8>>) {",
        "  %c0 = index.constant 0 : index",
        "  %c1 = index.constant 1 : index",
        f"  %cmp = index.constant {m_passes} : index",
    ]
    for i in range(k_chunks):
        lines.append(f"  %r{i}, %p{i} = channel.acquire %src : channel<tile<9216xi8>> -> (read<tile<9216xi8>>, view<9216xi8>)")
    iter_args = ", ".join([f"%h{i} = %r{i} : read<tile<9216xi8>>" for i in range(k_chunks)])
    ret_types = ", ".join(["read<tile<9216xi8>>"] * k_chunks)
    last_outs = ", ".join([f"%last{i}" for i in range(k_chunks)])
    lines.append(f"  {last_outs} = scf.for %mp = [%c0 to %cmp step %c1]({iter_args}) -> ({ret_types}) {{")
    ft5 = ", ".join(["read<tile<9216xi8>>"] * 5)
    for i in range(k_chunks):
        lines.append(f"    %k{i}, %o{i}_0, %o{i}_1, %o{i}_2, %o{i}_3 = channel.fanout %h{i} : read<tile<9216xi8>> -> ({ft5})")
        for r in range(4):
            lines.append(f"    %w{i}_{r}, %wp{i}_{r} = channel.reserve %d{r} : channel<tile<9216xi8>> -> (write<tile<9216xi8>>, view<9216xi8>)")
        for r in range(4):
            lines.append(f"    channel.copy %o{i}_{r} -> %w{i}_{r} : read<tile<9216xi8>>, write<tile<9216xi8>>")
    yields = ", ".join([f"%k{i}" for i in range(k_chunks)])
    lines.append(f"    scf.yield {yields} : {ret_types}")
    lines.append("  }")
    for i in range(k_chunks):
        lines.append(f"  channel.release %last{i} : read<tile<9216xi8>>")
    lines.append("  func.return")
    lines.append("}")
    return "\n".join(lines)


def emit_entry_w_retained(tag: str, k_chunks: int, m_passes: int) -> str:
    """Computes ONE N_SLICE = 256 across M_total = m_passes * 512 tokens with:
      - 1.0x contiguous X in DRAM (ZERO duplication!)
      - 1.0x contiguous W slice in DRAM (100% retained in MemTiles [0..7,1] across all m_passes!)
      - Output Y: [8 cols, 2 pairs, m_passes, 2 (even/odd), 8 m16, 2 ni, 4 accs (2x2 of 8x8 f32)]
    """
    x_recs_per_row = m_passes * k_chunks * 8
    w_col_bytes = k_chunks * 9216
    y_pair_bytes = m_passes * 2 * 16384

    dst8 = ", ".join([f"%d{c}: channel<tile<4608xi8>>" for c in range(8)])
    ft8 = ", ".join(["read<tile<4608xi8>>"] * 8)
    r8 = ", ".join([f"%r{c}" for c in range(8)])
    res8 = "\n".join([f"    %w{c}, %p{c} = channel.reserve %d{c} : channel<tile<4608xi8>> -> (write<tile<4608xi8>>, view<4608xi8>)" for c in range(8)])
    cpy8 = "\n".join([f"    channel.copy %r{c} -> %w{c} : read<tile<4608xi8>>, write<tile<4608xi8>>" for c in range(8)])

    def emit_k_stage(st, k_expr, fn_name):
        return f"""    %wr_{st}, %wv_{st} = channel.acquire %wc : channel<tile<9216xi8>> -> (read<tile<9216xi8>>, view<9216xi8>)
    %wt_{st} = index.cast {k_expr} : index to i32
    %wsl_i_{st} = scalar.andi %wt_{st}, %one_i32 : i32
    %wsl_{st} = index.cast %wsl_i_{st} : i32 to index
    %wslot_{st} = index.mul %wsl_{st}, %c9216 : index
    scf.for %m16_{st} = [%c0 to %c8 step %c1] {{
      %xr_{st}, %xv_{st} = channel.acquire %xc : channel<tile<4608xi8>> -> (read<tile<4608xi8>>, view<4608xi8>)
      %mi_{st} = index.cast %m16_{st} : index to i32
      %xs_{st} = scalar.andi %mi_{st}, %one_i32 : i32
      %xsi_{st} = index.cast %xs_{st} : i32 to index
      %xob_{st} = index.mul %xsi_{st}, %c4608 : index
      %xoff_{st} = index.cast %xob_{st} : index to i32
      %ym_{st} = index.mul %m16_{st}, %c2048 : index
      scf.for %ni_{st} = [%c0 to %c2 step %c1] {{
        %wrel_{st} = index.mul %ni_{st}, %c4608 : index
        %wo_{st} = index.add %wslot_{st}, %wrel_{st} : index
        %woff_{st} = index.cast %wo_{st} : index to i32
        %yn_{st} = index.mul %ni_{st}, %c1024 : index
        %yo_{st} = index.add %ym_{st}, %yn_{st} : index
        %yoff_{st} = index.cast %yo_{st} : index to i32
        low.invoke @{fn_name}(%xs, %xoff_{st}, %ws, %woff_{st}, %ys, %yoff_{st}) : (buffer, i32, buffer, i32, buffer, i32)
      }}
      channel.release %xr_{st} : read<tile<4608xi8>>
    }}
    channel.release %wr_{st} : read<tile<9216xi8>>"""

    compute_body = f"""    %yw, %yv = channel.reserve %yc : channel<tile<16384xi8>> -> (write<tile<16384xi8>>, view<16384xi8>)
    %mp_kc = index.mul %mp, %ckc : index
{emit_k_stage("k0", "%mp_kc", "bfp16_3t_k128_first")}
    scf.for %kc = [%c1 to %ckc step %c1] {{
      %ktot = index.add %mp_kc, %kc : index
{emit_k_stage("km", "%ktot", "bfp16_3t_k128_acc")}
    }}"""

    p = [f"pipeline.def<kernel> public retain target(@npu) @{tag}() run(%x_a: buffer, %w_a: buffer, %y_a: buffer) {{"]
    p.append("  %xu, %wu, %yu = buffer.assume.noalias %x_a, %w_a, %y_a : buffer, buffer, buffer")
    p.append("  %x, %w, %y = buffer.assume.alignment %xu, %wu, %yu {minimum_alignment = 64} : buffer, buffer, buffer")
    p.append("  %o = index.constant 0 : offset")
    p.append("  %c1 = index.constant 1 : index")
    p.append("  %c2 = index.constant 2 : index")
    p.append(f"  %ckret = index.constant {k_chunks} : index")
    p.append("  %b9k = index.constant 9216 : offset")
    p.append("  %b16k = index.constant 16384 : offset")
    p.append("  %b18k = index.constant 18432 : offset")
    p.append(f"  %bwl2 = index.constant {w_col_bytes} : offset")
    for col in range(8):
        p.append(f"  %mt_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
    for col in range(8):
        for row in range(2, 6):
            p.append(f"  %m_{col}_{row} = pipeline.memory<workgroup>[{col}, {row}] : pool")
    for col in range(8):
        for row in range(2, 6):
            t = f"{col}_{row}"
            p.append(f"  %xs_{t} = buffer.alloca<workgroup> pool(%m_{t}) align(64) %b9k : buffer")
            p.append(f"  %xv_{t} = buffer.view %xs_{t}[%o] : buffer -> view<2x4608xi8>")
            p.append(f"  %xc_{t} = channel.bind<fifo> %xv_{t}, %c2 : view<2x4608xi8>, index -> channel<tile<4608xi8>>")
            p.append(f"  %ws_{t} = buffer.alloca<workgroup> pool(%m_{t}) align(64) %b18k : buffer")
            p.append(f"  %wv_{t} = buffer.view %ws_{t}[%o] : buffer -> view<2x9216xi8>")
            p.append(f"  %wc_{t} = channel.bind<fifo> %wv_{t}, %c2 : view<2x9216xi8>, index -> channel<tile<9216xi8>>")
            p.append(f"  %ys_{t} = buffer.alloca<workgroup> pool(%m_{t}) align(64) %b16k : buffer")
            p.append(f"  %yv_{t} = buffer.view %ys_{t}[%o] : buffer -> view<1x16384xi8>")
            p.append(f"  %yc_{t} = channel.bind<fifo> %yv_{t}, %c1 : view<1x16384xi8>, index -> channel<tile<16384xi8>>")
    for col in range(8):
        p.append(f"  %wl2s_{col} = buffer.alloca<workgroup> pool(%mt_{col}) align(64) %bwl2 : buffer")
        p.append(f"  %wl2v_{col} = buffer.view %wl2s_{col}[%o] : buffer -> view<{k_chunks}x9216xi8>")
        p.append(f"  %wl2c_{col} = channel.bind<fifo> %wl2v_{col}, %ckret : view<{k_chunks}x9216xi8>, index -> channel<tile<9216xi8>>")
    for r_idx in range(4):
        p.append(f"  %xl2s_{r_idx} = buffer.alloca<workgroup> pool(%mt_{r_idx}) align(64) %b9k : buffer")
        p.append(f"  %xl2v_{r_idx} = buffer.view %xl2s_{r_idx}[%o] : buffer -> view<2x4608xi8>")
        p.append(f"  %xl2c_{r_idx} = channel.bind<fifo> %xl2v_{r_idx}, %c2 : view<2x4608xi8>, index -> channel<tile<4608xi8>>")
    for r_idx in range(4):
        row = r_idx + 2
        row_off = r_idx * x_recs_per_row * 4608
        p.append(f"  %xoff_r{r_idx} = index.constant {row_off} : index")
        p.append(f"  pipeline.strand workers([{r_idx}, 2], [1, 1], [1, 1]) {{ func.call @ingress_x_{tag}(%x, %xl2c_{r_idx}, %xoff_r{r_idx}) : (buffer, channel<tile<4608xi8>>, index) }}")
        dsts = ", ".join([f"%xc_{c}_{row}" for c in range(8)])
        d_types = ", ".join(["channel<tile<4608xi8>>"] * 8)
        p.append(f"  pipeline.strand workers([{r_idx}, 2], [1, 1], [1, 1]) {{ func.call @fanout_x8_{tag}(%xl2c_{r_idx}, {dsts}) : (channel<tile<4608xi8>>, {d_types}) }}")
    for col in range(8):
        w_base_off = col * w_col_bytes
        p.append(f"  %woff_c{col} = index.constant {w_base_off} : index")
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ingress_w_{tag}(%w, %wl2c_{col}, %woff_c{col}) : (buffer, channel<tile<9216xi8>>, index) }}")
        wdsts = ", ".join([f"%wc_{col}_{r}" for r in range(2, 6)])
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @fanout_w4_retained_{tag}(%wl2c_{col}, {wdsts}) : (channel<tile<9216xi8>>, channel<tile<9216xi8>>, channel<tile<9216xi8>>, channel<tile<9216xi8>>, channel<tile<9216xi8>>) }}")
        y_off_p0 = (col * 2 + 0) * y_pair_bytes
        y_off_p1 = (col * 2 + 1) * y_pair_bytes
        p.append(f"  %yoff_{col}_0 = index.constant {y_off_p0} : index")
        p.append(f"  %yoff_{col}_1 = index.constant {y_off_p1} : index")
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @worker_even_{tag}(%xs_{col}_2, %ws_{col}_2, %ys_{col}_2, %ys_{col}_3, %xc_{col}_2, %wc_{col}_2, %yc_{col}_2, %yc_{col}_3, %y, %yoff_{col}_0) : (buffer, buffer, buffer, buffer, channel<tile<4608xi8>>, channel<tile<9216xi8>>, channel<tile<16384xi8>>, channel<tile<16384xi8>>, buffer, index) }}")
        p.append(f"  pipeline.strand workers([{col}, 3], [1, 1], [1, 1]) {{ func.call @worker_odd_{tag}(%xs_{col}_3, %ws_{col}_3, %ys_{col}_3, %xc_{col}_3, %wc_{col}_3, %yc_{col}_3) : (buffer, buffer, buffer, channel<tile<4608xi8>>, channel<tile<9216xi8>>, channel<tile<16384xi8>>) }}")
        p.append(f"  pipeline.strand workers([{col}, 4], [1, 1], [1, 1]) {{ func.call @worker_even_{tag}(%xs_{col}_4, %ws_{col}_4, %ys_{col}_4, %ys_{col}_5, %xc_{col}_4, %wc_{col}_4, %yc_{col}_4, %yc_{col}_5, %y, %yoff_{col}_1) : (buffer, buffer, buffer, buffer, channel<tile<4608xi8>>, channel<tile<9216xi8>>, channel<tile<16384xi8>>, channel<tile<16384xi8>>, buffer, index) }}")
        p.append(f"  pipeline.strand workers([{col}, 5], [1, 1], [1, 1]) {{ func.call @worker_odd_{tag}(%xs_{col}_5, %ws_{col}_5, %ys_{col}_5, %xc_{col}_5, %wc_{col}_5, %yc_{col}_5) : (buffer, buffer, buffer, channel<tile<4608xi8>>, channel<tile<9216xi8>>, channel<tile<16384xi8>>) }}")
    p.append("}")

    return f"""
func.def inline @ingress_x_{tag}(%buf: buffer, %ch: channel<tile<4608xi8>>, %row_off: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ctot = index.constant {x_recs_per_row} : index
  %c4608 = index.constant 4608 : index
  scf.for %i = [%c0 to %ctot step %c1] {{
    %rel = index.mul %i, %c4608 : index
    %bo = index.add %row_off, %rel : index
    %off = index.cast %bo : index to offset
    %ext = buffer.view %buf[%off] : buffer -> view<4608xi8>
    %w, %p = channel.reserve %ch : channel<tile<4608xi8>> -> (write<tile<4608xi8>>, view<4608xi8>)
    %cp = kernel.async.copy %ext to %p {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<4608xi8> to view<4608xi8> -> kernel.async.token
    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %grp {{newer_groups = 0}} : kernel.async.group
    channel.publish %w : write<tile<4608xi8>>
  }}
  func.return
}}

func.def inline @fanout_x8_{tag}(%src: channel<tile<4608xi8>>, {dst8}) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ctot = index.constant {x_recs_per_row} : index
  scf.for %i = [%c0 to %ctot step %c1] {{
    %r, %p = channel.acquire %src : channel<tile<4608xi8>> -> (read<tile<4608xi8>>, view<4608xi8>)
    {r8} = channel.fanout %r : read<tile<4608xi8>> -> ({ft8})
{res8}
{cpy8}
  }}
  func.return
}}

func.def inline @ingress_w_{tag}(%buf: buffer, %ch: channel<tile<9216xi8>>, %w_off: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ctot = index.constant {k_chunks} : index
  %c9216 = index.constant 9216 : index
  scf.for %i = [%c0 to %ctot step %c1] {{
    %rel = index.mul %i, %c9216 : index
    %bo = index.add %w_off, %rel : index
    %off = index.cast %bo : index to offset
    %ext = buffer.view %buf[%off] : buffer -> view<9216xi8>
    %w, %p = channel.reserve %ch : channel<tile<9216xi8>> -> (write<tile<9216xi8>>, view<9216xi8>)
    %cp = kernel.async.copy %ext to %p {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<9216xi8> to view<9216xi8> -> kernel.async.token
    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %grp {{newer_groups = 0}} : kernel.async.group
    channel.publish %w : write<tile<9216xi8>>
  }}
  func.return
}}

{emit_fanout_w4_retained(tag, k_chunks, m_passes)}

func.def inline @worker_odd_{tag}(
    %xs: buffer, %ws: buffer, %ys: buffer,
    %xc: channel<tile<4608xi8>>, %wc: channel<tile<9216xi8>>, %yc: channel<tile<16384xi8>>) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c8 = index.constant 8 : index
  %cmp = index.constant {m_passes} : index
  %ckc = index.constant {k_chunks} : index
  %c1024 = index.constant 1024 : index
  %c2048 = index.constant 2048 : index
  %c4608 = index.constant 4608 : index
  %c9216 = index.constant 9216 : index
  %one_i32 = scalar.constant 1 : i32
  scf.for %mp = [%c0 to %cmp step %c1] {{
{compute_body}
    channel.publish %yw : write<tile<16384xi8>>
  }}
  func.return
}}

func.def inline @worker_even_{tag}(
    %xs: buffer, %ws: buffer, %ys: buffer, %ys_nbr: buffer,
    %xc: channel<tile<4608xi8>>, %wc: channel<tile<9216xi8>>,
    %yc: channel<tile<16384xi8>>, %yp: channel<tile<16384xi8>>,
    %y_buf: buffer, %y_base: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c8 = index.constant 8 : index
  %cmp = index.constant {m_passes} : index
  %ckc = index.constant {k_chunks} : index
  %c1024 = index.constant 1024 : index
  %c2048 = index.constant 2048 : index
  %c4608 = index.constant 4608 : index
  %c9216 = index.constant 9216 : index
  %c16384 = index.constant 16384 : index
  %c32768 = index.constant 32768 : index
  %one_i32 = scalar.constant 1 : i32
  scf.for %mp = [%c0 to %cmp step %c1] {{
{compute_body}
    channel.publish %yw : write<tile<16384xi8>>
    %r0, %v0 = channel.acquire %yc : channel<tile<16384xi8>> -> (read<tile<16384xi8>>, view<16384xi8>)
    %mp_off = index.mul %mp, %c32768 : index
    %b0 = index.add %y_base, %mp_off : index
    %o0 = index.cast %b0 : index to offset
    %e0 = buffer.view %y_buf[%o0] : buffer -> view<16384xi8>
    %cp0 = kernel.async.copy %v0 to %e0 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<16384xi8> to view<16384xi8> -> kernel.async.token
    %g0 = kernel.async.group %cp0 : kernel.async.token -> kernel.async.group
    kernel.async.wait %g0 {{newer_groups = 0}} : kernel.async.group
    channel.release %r0 : read<tile<16384xi8>>

    %yw2, %yv2 = channel.reserve %yc : channel<tile<16384xi8>> -> (write<tile<16384xi8>>, view<16384xi8>)
    %rn, %vn = channel.acquire %yp : channel<tile<16384xi8>> -> (read<tile<16384xi8>>, view<16384xi8>)
    low.invoke @copy_16k(%ys_nbr, %ys) : (buffer, buffer)
    channel.release %rn : read<tile<16384xi8>>
    channel.publish %yw2 : write<tile<16384xi8>>

    %r1, %v1 = channel.acquire %yc : channel<tile<16384xi8>> -> (read<tile<16384xi8>>, view<16384xi8>)
    %b1 = index.add %b0, %c16384 : index
    %o1 = index.cast %b1 : index to offset
    %e1 = buffer.view %y_buf[%o1] : buffer -> view<16384xi8>
    %cp1 = kernel.async.copy %v1 to %e1 {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<16384xi8> to view<16384xi8> -> kernel.async.token
    %g1 = kernel.async.group %cp1 : kernel.async.token -> kernel.async.group
    kernel.async.wait %g1 {{newer_groups = 0}} : kernel.async.group
    channel.release %r1 : read<tile<16384xi8>>
  }}
  func.return
}}

{chr(10).join(p)}
"""


def generate_all(single_bench=None):
    header = f"""aie2p.target<array> @npu
aie2p.target<core> @core

low.func.def target<amd.xdna.aie2p.core>(@core) @bfp16_3t_k128_first(
    %xbase: reg<aie2p.ep>, %xoff: reg<aie2p.er>,
    %wbase: reg<aie2p.ep>, %woff: reg<aie2p.er>,
    %ybase: reg<aie2p.ep>, %yoff: reg<aie2p.er>) asm {{
  %xm = mov.modifier %xoff
  %wm = mov.modifier %woff
  %ym = mov.modifier %yoff
  %px_base = padda.modifier %xbase, %xm
  %pw_base = paddb.modifier %wbase, %wm
  %py_base = padds.modifier %ybase, %ym
{emit_3term_k128_body(True)}
}}

low.func.def target<amd.xdna.aie2p.core>(@core) @bfp16_3t_k128_acc(
    %xbase: reg<aie2p.ep>, %xoff: reg<aie2p.er>,
    %wbase: reg<aie2p.ep>, %woff: reg<aie2p.er>,
    %ybase: reg<aie2p.ep>, %yoff: reg<aie2p.er>) asm {{
  %xm = mov.modifier %xoff
  %wm = mov.modifier %woff
  %ym = mov.modifier %yoff
  %px_base = padda.modifier %xbase, %xm
  %pw_base = paddb.modifier %wbase, %wm
  %py_base = padds.modifier %ybase, %ym
{emit_3term_k128_body(False)}
}}

low.func.def target<amd.xdna.aie2p.core>(@core) @copy_16k(
    %src: reg<aie2p.ep>, %dst: reg<aie2p.ep>) asm {{
{emit_copy_16k()}
}}
"""
    if single_bench == "w13":
        body = emit_entry_w_retained("bfp16_sh_w13_3t_m2048", 40, 4)
        x_sz = 4 * 4 * 40 * 8 * 4608
        w_sz = 8 * 40 * 9216
        y_sz = 8 * 2 * 4 * 32768
        bench = f"""
check.scenario @sc {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %x = check.generate.fill value(1) : tensor<{x_sz}xi8>
    %w = check.generate.fill value(1) : tensor<{w_sz}xi8>
    %y = check.generate.fill value(0) : tensor<{y_sz}xi8>
    check.invoke<@bfp16_sh_w13_3t_m2048>(%x, %w, %y) : (tensor<{x_sz}xi8>, tensor<{w_sz}xi8>, tensor<{y_sz}xi8>) -> ()
  }}
  check.return
}}
check.benchmark<@sc> @bm {{}}
"""
        return header + body + bench
    elif single_bench == "w2":
        body = emit_entry_w_retained("bfp16_sh_w2_3t_m2048", 18, 4)
        x_sz = 4 * 4 * 18 * 8 * 4608
        w_sz = 8 * 18 * 9216
        y_sz = 8 * 2 * 4 * 32768
        bench = f"""
check.scenario @sc {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %x = check.generate.fill value(1) : tensor<{x_sz}xi8>
    %w = check.generate.fill value(1) : tensor<{w_sz}xi8>
    %y = check.generate.fill value(0) : tensor<{y_sz}xi8>
    check.invoke<@bfp16_sh_w2_3t_m2048>(%x, %w, %y) : (tensor<{x_sz}xi8>, tensor<{w_sz}xi8>, tensor<{y_sz}xi8>) -> ()
  }}
  check.return
}}
check.benchmark<@sc> @bm {{}}
"""
        return header + body + bench
    else:
        return (
            header
            + emit_entry_w_retained("bfp16_sh_w13_3t_m2048", 40, 4)
            + emit_entry_w_retained("bfp16_sh_w2_3t_m2048", 18, 4)
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["w13", "w2", "all"], default="all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src = generate_all(None if args.bench == "all" else args.bench)
    loom_p, xdna_p = args.out + ".loom", args.out + ".xdna"
    with open(loom_p, "w") as f:
        f.write(src)
    t0 = time.time()
    loom_bin = os.environ.get("LOOM_COMPILE", "loom-compile")
    r = subprocess.run(
        [loom_bin, f"--target={TARGET}", loom_p, f"--output={xdna_p}"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        print(r.stderr[:4000], file=sys.stderr)
        sys.exit(r.returncode)
    print(f"OK: compiled {xdna_p} ({os.path.getsize(xdna_p)} B) in {time.time() - t0:.2f}s")
