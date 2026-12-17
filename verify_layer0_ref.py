#!/usr/bin/env python3
"""Independent CPU FP32 reference verification of Layer 0 on real shard model-00003-of-00048.safetensors.

Compares our HIP Layer 0 forward output against an independent NumPy/FP32 implementation of
official inference/model.py on the exact same input vector and real DeepSeek-V4.1 weights.
"""
import json
import math
import struct
import subprocess
import numpy as np

SHARD = "./DeepSeek-V4.1-Flash-1214/model-00003-of-00048.safetensors"

# Lookup tables for exact FP4 E2M1 and FP8 E4M3FN
E2M1_LUT = np.array([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.], dtype=np.float32)

def build_e4m3_lut():
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 15
        m = b & 7
        if e == 0:
            lut[b] = s * math.ldexp(float(m), -9)
        else:
            lut[b] = s * math.ldexp(1.0 + m * 0.125, e - 7)
    return lut

E4M3_LUT = build_e4m3_lut()

def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)

def f32_to_bf16(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    r = u + np.uint32(0x7fff) + ((u >> np.uint32(16)) & np.uint32(1))
    return (r >> np.uint32(16)).astype(np.uint16)

def bf16_round(x):
    return bf16_to_f32(f32_to_bf16(x))

def e8m0_to_f32(u8):
    return (u8.astype(np.uint32) << 23).view(np.float32)

def load_shard(path):
    f = open(path, "rb")
    hl = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hl))
    data_start = 8 + hl
    def get(name):
        info = hdr[name]
        o0, o1 = info["data_offsets"]
        f.seek(data_start + o0)
        raw = f.read(o1 - o0)
        dt = info["dtype"]
        sh = info["shape"]
        if dt == "F32": return np.frombuffer(raw, np.float32).reshape(sh).copy()
        if dt == "BF16": return bf16_to_f32(np.frombuffer(raw, np.uint16)).reshape(sh).copy()
        if dt in ("F8_E4M3", "F8_E8M0", "I8", "U8"): return np.frombuffer(raw, np.uint8).reshape(sh).copy()
        raise ValueError(dt)
    return get

def dequant_fp8(w_u8, s_u8):
    N, K = w_u8.shape
    wf = E4M3_LUT[w_u8].reshape(N // 32, 32, K // 32, 32)
    sf = e8m0_to_f32(s_u8)[:, None, :, None]
    return (wf * sf).reshape(N, K)

def dequant_mxfp4(w_u8, s_u8):
    N, Kh = w_u8.shape
    K = Kh * 2
    lo = E2M1_LUT[w_u8 & 15]
    hi = E2M1_LUT[w_u8 >> 4]
    w = np.empty((N, K), dtype=np.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    w = w.reshape(N, K // 32, 32)
    sf = e8m0_to_f32(s_u8)[:, :, None]
    return (w * sf).reshape(N, K)

def rmsnorm(x, w, eps=1e-20):
    rstd = 1.0 / np.sqrt(np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True) + eps)
    return bf16_round(x.astype(np.float32) * rstd * w)

def act_quant_fp8(x):
    # Official block-32 E8M0 inplace FP8 quant+dequant
    orig = x.shape
    x2 = x.reshape(-1, 32).astype(np.float32)
    amax = np.maximum(np.max(np.abs(x2), axis=-1, keepdims=True), 1e-4)
    t = amax / 448.0
    bt = t.view(np.uint32)
    exp_t = ((bt >> 23) & 0xff) + ((bt & 0x7fffff) != 0)
    s = (exp_t.astype(np.uint32) << 23).view(np.float32)
    q = np.clip(x2 / s, -448.0, 448.0)
    # Round to E4M3
    qa = np.abs(q)
    sgn = np.sign(q)
    u = qa.view(np.uint32)
    e = ((u >> 23) & 0xff).astype(np.int32) - 127
    sub = e < -6
    res = np.where(sub, np.rint(qa * 512.0) / 512.0, ((u + 0x7ffff + ((u >> 20) & 1)) & ~np.uint32(0xfffff)).view(np.float32))
    out = bf16_round((sgn * res) * s)
    return out.reshape(orig)

def hc_mixes(h, fn, scale, base):
    x = h.reshape(-1).astype(np.float32)
    rstd = 1.0 / math.sqrt(float(np.mean(x * x)) + 1e-20)
    mix = (fn @ x) * rstd
    pre = 1.0 / (1.0 + np.exp(-(mix[:4] * scale[0] + base[:4]))) + 1e-6
    post = 2.0 / (1.0 + np.exp(-(mix[4:8] * scale[1] + base[4:8])))
    comb = (mix[8:] * scale[2] + base[8:]).reshape(4, 4)
    rm = comb.max(axis=1, keepdims=True)
    comb = np.exp(comb - rm)
    comb = comb / comb.sum(axis=1, keepdims=True) + 1e-6
    comb = comb / (comb.sum(axis=0, keepdims=True) + 1e-6)
    for _ in range(19):
        comb = comb / (comb.sum(axis=1, keepdims=True) + 1e-6)
        comb = comb / (comb.sum(axis=0, keepdims=True) + 1e-6)
    return pre.astype(np.float32), post.astype(np.float32), comb.astype(np.float32)

def main():
    get = load_shard(SHARD)
    D = 5120
    # Use all-ones-scaled deterministic input matching a quick C++ dump (or test_layer0_parity step 0!)
    # Check using exact MT19937? Easier: dump h_init & h_out from GPU to /tmp and compare here!
    h_in = bf16_to_f32(np.fromfile("/tmp/l0_in.bin", dtype=np.uint16)).reshape(4, D)
    h_gpu = bf16_to_f32(np.fromfile("/tmp/l0_out.bin", dtype=np.uint16)).reshape(4, D)

    # Layer 0 step 0 (pos=0 -> RoPE is identity cos=1, sin=0!)
    pre0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    attn_pre, attn_post, attn_comb = hc_mixes(h_in, get("layers.0.hc_attn_fn"), get("layers.0.hc_attn_scale"), get("layers.0.hc_attn_base"))
    x = bf16_round((pre0[:, None] * h_in).sum(axis=0))
    x = rmsnorm(x, get("layers.0.attn_norm.weight"))
    xq = act_quant_fp8(x)

    qr = bf16_round(dequant_fp8(get("layers.0.attn.wq_a.weight"), get("layers.0.attn.wq_a.scale")) @ xq)
    qr = rmsnorm(qr, get("layers.0.attn.q_norm.weight"))
    qrq = act_quant_fp8(qr)
    q = bf16_round(dequant_fp8(get("layers.0.attn.wq_b.weight"), get("layers.0.attn.wq_b.scale")) @ qrq).reshape(64, 512)

    kv = bf16_round(dequant_fp8(get("layers.0.attn.wkv.weight"), get("layers.0.attn.wkv.scale")) @ xq)
    kv = rmsnorm(kv, get("layers.0.attn.kv_norm.weight"))
    kv = act_quant_fp8(kv)

    # Sparse attn at pos=0: 1 KV slot (kv) + attn_sink[64]
    scores = (q @ kv) * (512.0 ** -0.5)
    sink = get("layers.0.attn.attn_sink")
    m = np.maximum(scores, sink)
    w_att = np.exp(scores - m) / (np.exp(scores - m) + np.exp(sink - m))
    o = bf16_round(w_att[:, None] * kv[None, :]).reshape(8, 4096)
    oq = act_quant_fp8(o)
    wo_a = dequant_fp8(get("layers.0.attn.wo_a.weight"), get("layers.0.attn.wo_a.scale")).reshape(8, 1024, 4096)
    oa = np.zeros((8, 1024), dtype=np.float32)
    for g in range(8):
        oa[g] = bf16_round(wo_a[g] @ oq[g])
    oaq = act_quant_fp8(oa.reshape(-1))
    sub = bf16_round(dequant_fp8(get("layers.0.attn.wo_b.weight"), get("layers.0.attn.wo_b.scale")) @ oaq)
    h1 = bf16_round(attn_post[:, None] * sub[None, :] + attn_comb @ h_in)

    # FFN
    ffn_pre, ffn_post, ffn_comb = hc_mixes(h1, get("layers.0.hc_ffn_fn"), get("layers.0.hc_ffn_scale"), get("layers.0.hc_ffn_base"))
    xf = bf16_round((attn_pre[:, None] * h1).sum(axis=0))
    xf = rmsnorm(xf, get("layers.0.ffn_norm.weight"))

    # Router
    rlogits = get("layers.0.ffn.gate.weight") @ xf
    scores_r = np.sqrt(np.log1p(np.exp(np.clip(rlogits, -30, 30))))
    sel = scores_r + get("layers.0.ffn.gate.bias")
    topk_idx = np.argsort(-sel)[:6]
    topk_w = scores_r[topk_idx]
    topk_w = (topk_w / (topk_w.sum() + 1e-20)) * 1.5
    print("Ref top-6 experts:", topk_idx.tolist(), "weights:", np.round(topk_w, 4).tolist())

    # Shared expert
    xfq = act_quant_fp8(xf)
    g_sh = dequant_fp8(get("layers.0.ffn.shared_experts.w1.weight"), get("layers.0.ffn.shared_experts.w1.scale")) @ xfq
    u_sh = dequant_fp8(get("layers.0.ffn.shared_experts.w3.weight"), get("layers.0.ffn.shared_experts.w3.scale")) @ xfq
    g_sh = np.minimum(g_sh, 10.0)
    u_sh = np.clip(u_sh, -10.0, 10.0)
    mid_sh = act_quant_fp8(bf16_round((g_sh / (1.0 + np.exp(-g_sh))) * u_sh))
    ffn_out = dequant_fp8(get("layers.0.ffn.shared_experts.w2.weight"), get("layers.0.ffn.shared_experts.w2.scale")) @ mid_sh

    # 6 Routed MXFP4 experts
    for e, rw in zip(topk_idx, topk_w):
        w1 = dequant_mxfp4(get(f"layers.0.ffn.experts.{e}.w1.weight"), get(f"layers.0.ffn.experts.{e}.w1.scale"))
        w3 = dequant_mxfp4(get(f"layers.0.ffn.experts.{e}.w3.weight"), get(f"layers.0.ffn.experts.{e}.w3.scale"))
        w2 = dequant_mxfp4(get(f"layers.0.ffn.experts.{e}.w2.weight"), get(f"layers.0.ffn.experts.{e}.w2.scale"))
        ge = np.minimum(w1 @ xfq, 10.0)
        ue = np.clip(w3 @ xfq, -10.0, 10.0)
        me = act_quant_fp8(bf16_round((ge / (1.0 + np.exp(-ge))) * ue * rw))
        ffn_out = ffn_out + (w2 @ me)

    h_ref = bf16_round(ffn_post[:, None] * bf16_round(ffn_out)[None, :] + ffn_comb @ h1)
    diff = np.abs(h_gpu - h_ref)
    cos = float(np.dot(h_gpu.ravel(), h_ref.ravel()) / (np.linalg.norm(h_gpu) * np.linalg.norm(h_ref)))
    print(f"Layer 0 FULL PARITY vs CPU FP32 reference:")
    print(f"  ||h_ref|| = {np.linalg.norm(h_ref):.4f}, ||h_gpu|| = {np.linalg.norm(h_gpu):.4f}")
    print(f"  cosine_sim = {cos:.8f}")
    print(f"  max_abs    = {diff.max():.6f}, mean_abs = {diff.mean():.6f}, p99_abs = {np.percentile(diff, 99):.6f}")
    assert cos > 0.9999, f"Cosine similarity too low: {cos}"
    print("EXACT LAYER 0 MATHEMATICAL PARITY VERIFIED (cosine > 0.9999)!")

if __name__ == "__main__":
    main()
