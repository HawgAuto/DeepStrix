#include "dsv41_kernels.hpp"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace dsv41 {

namespace {

typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef short bf16x2 __attribute__((ext_vector_type(2)));
typedef short bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
  return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

// Wave 48 (TileKernels): 3-op pure-integer exact UE8M0 scale + inv (0 diffs across all 32,640 BF16s!)
__device__ __forceinline__ void ue8m0_scale_inv_e4m3(float amax, float& s, float& inv_s) {
  uint32_t s_u = (__float_as_uint(amax) + 0xFC1FFFFFu) & 0x7F800000u;
  s     = __uint_as_float(s_u);
  inv_s = __uint_as_float((254u << 23) - s_u);
}

// Wave 46A (Brief #6 §2 Guardrail #68): 0-VGPR K$-bypassing uniform scalar bailout check!
__device__ __forceinline__ bool supergraph_bailed(const uint32_t* bail_failed) {
  uint32_t v;
  asm volatile(
    "s_load_b32 %0, %1, 0x0 glc\n\t"
    "s_waitcnt lgkmcnt(0)"
    : "=s"(v) : "s"(bail_failed) : "memory");
  return v != 0u;
}

// System-coherent GL2-bypass loads for ExpertCache scales + CPU-written descriptors (LLVM-tracked glc, NEVER stale K$/GL2!)
__device__ __forceinline__ uint8_t coh_load_u8(const uint8_t* ptr) {
  return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint16_t coh_load_u16(const uint16_t* ptr) {
  return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint32_t coh_load_u32(const uint32_t* ptr) {
  return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint64_t nt_load_u64(const uint64_t* ptr) {
  return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// GPU-native lossless 2-bit E8M0 scale decoder (fast cached for prefill WMMA; coh variant for decode ExpertCache!)
__device__ __forceinline__ uint8_t read_scale_e8m0(
    const uint8_t* __restrict__ sr, int blk, uint32_t pal32) {
  if (pal32 == 0u) return sr[blk];
  uint8_t packed = sr[blk >> 2];
  uint32_t code2 = (packed >> ((blk & 3) << 1)) & 3u;
  return static_cast<uint8_t>(__builtin_amdgcn_perm(0u, pal32, code2));
}
__device__ __forceinline__ uint8_t read_scale_e8m0_coh(
    const uint8_t* __restrict__ sr, int blk, uint32_t pal32) {
  if (pal32 == 0u) return coh_load_u8(sr + blk);
  uint8_t packed = coh_load_u8(sr + (blk >> 2));
  uint32_t code2 = (packed >> ((blk & 3) << 1)) & 3u;
  return static_cast<uint8_t>(__builtin_amdgcn_perm(0u, pal32, code2));
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(r >> 16);
}

__device__ __forceinline__ float dot2_bf16_mx(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, b), c, false);
}

// Pure-register zero-LDS bit-exact E2M1 -> 4x packed BF16x2 (8 weights from 1 uint32_t).
// High bytes for m=0..7: {0x00, 0x3f, 0x3f, 0x3f, 0x40, 0x40, 0x40, 0x40}
// Low  bytes for m=0..7: {0x00, 0x00, 0x80, 0xc0, 0x00, 0x40, 0x80, 0xc0}
// Sign bit (nib & 8) << 4 lands directly on bit 7 of the BF16 high byte.
__device__ __forceinline__ void unpack_e2m1_8(
    uint32_t w, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  uint32_t ev = w & 0x0f0f0f0fu;
  uint32_t od = (w >> 4) & 0x0f0f0f0fu;
  uint32_t n03 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
  uint32_t n47 = __builtin_amdgcn_perm(od, ev, 0x07030602u);

  uint32_t m03 = n03 & 0x07070707u;
  uint32_t hi03 = __builtin_amdgcn_perm(0x40404040u, 0x3f3f3f00u, m03) |
                  ((n03 & 0x08080808u) << 4);
  uint32_t lo03 = __builtin_amdgcn_perm(0xc0804000u, 0xc0800000u, m03);
  p0 = __builtin_amdgcn_perm(hi03, lo03, 0x05010400u);
  p1 = __builtin_amdgcn_perm(hi03, lo03, 0x07030602u);

  uint32_t m47 = n47 & 0x07070707u;
  uint32_t hi47 = __builtin_amdgcn_perm(0x40404040u, 0x3f3f3f00u, m47) |
                  ((n47 & 0x08080808u) << 4);
  uint32_t lo47 = __builtin_amdgcn_perm(0xc0804000u, 0xc0800000u, m47);
  p2 = __builtin_amdgcn_perm(hi47, lo47, 0x05010400u);
  p3 = __builtin_amdgcn_perm(hi47, lo47, 0x07030602u);
}

// Explicit RDNA 3.5 VOPD v_dual_dot2acc_f32_bf16 (opcode 13, 8 FLOPs/lane/cycle).
// Hard bank constraints guaranteed by fixed VGPR pinning:
//   dst: v0 (even) / v1 (odd)
//   src0: {v4,v6} (banks 0,2) vs {v5,v7} (banks 1,3) (and slots 1..3 on v12..v23)
//   src1: {v8,v10} (banks 0,2) vs {v9,v11} (banks 1,3)
template <int SLOT>
__device__ __forceinline__ void dual_dot2_4(
    float& a0, float& a1,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    u32x4 xv) {
  uint32_t x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
  if constexpr (SLOT == 0) {
    asm volatile(
        "v_dual_dot2acc_f32_bf16 %0, %2, %3 :: v_dual_dot2acc_f32_bf16 %1, %4, %5\n\t"
        "v_dual_dot2acc_f32_bf16 %0, %6, %7 :: v_dual_dot2acc_f32_bf16 %1, %8, %9"
        : "+{v0}"(a0), "+{v1}"(a1)
        : "{v4}"(w0), "{v8}"(x0), "{v5}"(w1), "{v9}"(x1),
          "{v6}"(w2), "{v10}"(x2), "{v7}"(w3), "{v11}"(x3));
  } else if constexpr (SLOT == 1) {
    asm volatile(
        "v_dual_dot2acc_f32_bf16 %0, %2, %3 :: v_dual_dot2acc_f32_bf16 %1, %4, %5\n\t"
        "v_dual_dot2acc_f32_bf16 %0, %6, %7 :: v_dual_dot2acc_f32_bf16 %1, %8, %9"
        : "+{v0}"(a0), "+{v1}"(a1)
        : "{v12}"(w0), "{v8}"(x0), "{v13}"(w1), "{v9}"(x1),
          "{v14}"(w2), "{v10}"(x2), "{v15}"(w3), "{v11}"(x3));
  } else if constexpr (SLOT == 2) {
    asm volatile(
        "v_dual_dot2acc_f32_bf16 %0, %2, %3 :: v_dual_dot2acc_f32_bf16 %1, %4, %5\n\t"
        "v_dual_dot2acc_f32_bf16 %0, %6, %7 :: v_dual_dot2acc_f32_bf16 %1, %8, %9"
        : "+{v0}"(a0), "+{v1}"(a1)
        : "{v16}"(w0), "{v8}"(x0), "{v17}"(w1), "{v9}"(x1),
          "{v18}"(w2), "{v10}"(x2), "{v19}"(w3), "{v11}"(x3));
  } else {
    asm volatile(
        "v_dual_dot2acc_f32_bf16 %0, %2, %3 :: v_dual_dot2acc_f32_bf16 %1, %4, %5\n\t"
        "v_dual_dot2acc_f32_bf16 %0, %6, %7 :: v_dual_dot2acc_f32_bf16 %1, %8, %9"
        : "+{v0}"(a0), "+{v1}"(a1)
        : "{v20}"(w0), "{v8}"(x0), "{v21}"(w1), "{v9}"(x1),
          "{v22}"(w2), "{v10}"(x2), "{v23}"(w3), "{v11}"(x3));
  }
}

__device__ __forceinline__ float wave32_sum_dpp(float v) {
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:8 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  uint32_t vu = __float_as_uint(v);
  float hi = __uint_as_float(__builtin_amdgcn_permlanex16(vu, vu, 0, 0, false, false));
  return v + hi;
}

__device__ __forceinline__ float wave32_max_dpp(float v) {
  asm volatile("v_max_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  asm volatile("v_max_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  asm volatile("v_max_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  asm volatile("v_max_f32_dpp %0, %0, %0 row_xmask:8 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  uint32_t vu = __float_as_uint(v);
  float hi = __uint_as_float(__builtin_amdgcn_permlanex16(vu, vu, 0, 0, false, false));
  return fmaxf(v, hi);
}

__device__ __forceinline__ u32x4 nt_load_b128(const void* ptr) {
  return __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ptr));
}

// Wave 10A + 38 + 54B: Coherent or L0/GL1-cached 2-bit scale decoder (COH_SCALES=false kills 5.53M SYSTEM glc slc loads!)
template <bool COH_SCALES>
__device__ __forceinline__ uint8_t read_scale_e8m0_chunk_t(
    const uint8_t* __restrict__ sr, int chunk_c, int lane, uint32_t pal32, bool aligned8) {
  if (pal32 == 0u) {
    return COH_SCALES ? coh_load_u8(sr + (chunk_c << 5) + lane) : sr[(chunk_c << 5) + lane];
  }
  if (aligned8) {
    uint64_t s64 = COH_SCALES
        ? nt_load_u64(reinterpret_cast<const uint64_t*>(sr + (chunk_c << 3)))
        : *reinterpret_cast<const uint64_t*>(sr + (chunk_c << 3));
    uint32_t code2 = static_cast<uint32_t>((s64 >> (lane << 1)) & 3ULL);
    return static_cast<uint8_t>(__builtin_amdgcn_perm(0u, pal32, code2));
  }
  int blk = (chunk_c << 5) + lane;
  uint8_t packed = COH_SCALES ? coh_load_u8(sr + (blk >> 2)) : sr[blk >> 2];
  uint32_t code2 = (packed >> ((blk & 3) << 1)) & 3u;
  return static_cast<uint8_t>(__builtin_amdgcn_perm(0u, pal32, code2));
}

__device__ __forceinline__ uint8_t read_scale_e8m0_chunk(
    const uint8_t* __restrict__ sr, int chunk_c, int lane, uint32_t pal32, bool aligned8) {
  return read_scale_e8m0_chunk_t<true>(sr, chunk_c, lane, pal32, aligned8);
}

// Wave 54B: Preloaded-X MXFP4 T=1 block dot (decouples L0-hit x0..x3 BEFORE cold DRAM wc_n in vmcnt FIFO!)
__device__ __forceinline__ void mxfp4_block_dot_t1_preloaded(
    float& acc0, u32x4 wc, uint8_t sb,
    u32x4 x0, u32x4 x1, u32x4 x2, u32x4 x3) {
  float s = e8m0_to_f32(sb);
  float b0 = 0.0f, b1 = 0.0f;
  uint32_t p0, p1, p2, p3;
  unpack_e2m1_8(wc[0], p0, p1, p2, p3); dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x0);
  unpack_e2m1_8(wc[1], p0, p1, p2, p3); dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x1);
  unpack_e2m1_8(wc[2], p0, p1, p2, p3); dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x2);
  unpack_e2m1_8(wc[3], p0, p1, p2, p3); dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x3);
  acc0 = fmaf(b0 + b1, s, acc0);
}

// Wave 11D: Single-X Dual W1+W3 block dot (T=1), parallel 4x b128 x-burst + ZERO v0/v1 ping-pong!
// Runs all 4 W1 subs on {v0,v1} first, then reuses x0..x3 for all 4 W3 subs on {v0,v1} -> <= 84 VGPRs (16w/SIMD)!
__device__ __forceinline__ void mxfp4_dual_block_dot_t1(
    float& acc_g, float& acc_u,
    u32x4 wc1, uint8_t sb1,
    u32x4 wc3, uint8_t sb3,
    const u32x4* __restrict__ x4_base, int blk) {
  float s1 = e8m0_to_f32(sb1);
  float s3 = e8m0_to_f32(sb3);
  const u32x4* xp = x4_base + (size_t)blk * 4;
  u32x4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
  uint32_t p0, p1, p2, p3;
  float g0 = 0.0f, g1 = 0.0f;
  unpack_e2m1_8(wc1[0], p0, p1, p2, p3); dual_dot2_4<0>(g0, g1, p0, p1, p2, p3, x0);
  unpack_e2m1_8(wc1[1], p0, p1, p2, p3); dual_dot2_4<0>(g0, g1, p0, p1, p2, p3, x1);
  unpack_e2m1_8(wc1[2], p0, p1, p2, p3); dual_dot2_4<0>(g0, g1, p0, p1, p2, p3, x2);
  unpack_e2m1_8(wc1[3], p0, p1, p2, p3); dual_dot2_4<0>(g0, g1, p0, p1, p2, p3, x3);
  acc_g = fmaf(g0 + g1, s1, acc_g);
  float u0 = 0.0f, u1 = 0.0f;
  unpack_e2m1_8(wc3[0], p0, p1, p2, p3); dual_dot2_4<0>(u0, u1, p0, p1, p2, p3, x0);
  unpack_e2m1_8(wc3[1], p0, p1, p2, p3); dual_dot2_4<0>(u0, u1, p0, p1, p2, p3, x1);
  unpack_e2m1_8(wc3[2], p0, p1, p2, p3); dual_dot2_4<0>(u0, u1, p0, p1, p2, p3, x2);
  unpack_e2m1_8(wc3[3], p0, p1, p2, p3); dual_dot2_4<0>(u0, u1, p0, p1, p2, p3, x3);
  acc_u = fmaf(u0 + u1, s3, acc_u);
}

// Compute 32-weight MXFP4 block dot product: zero LDS, pure v_perm_b32 + VOPD v_dual_dot2acc_f32_bf16!
template <int NT>
__device__ __forceinline__ void mxfp4_block_dot(
    float (&acc)[NT], u32x4 wc, uint8_t sb,
    const u32x4* __restrict__ x4_base,
    int k_u32x4, int blk) {
  float s = e8m0_to_f32(sb);
  const size_t x_off = (size_t)blk * 4;

  if constexpr (NT == 1) {
    const u32x4* xp = x4_base + x_off;
    u32x4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float b0 = 0.0f, b1 = 0.0f;
    uint32_t p0, p1, p2, p3;
    unpack_e2m1_8(wc[0], p0, p1, p2, p3);
    dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x0);
    unpack_e2m1_8(wc[1], p0, p1, p2, p3);
    dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x1);
    unpack_e2m1_8(wc[2], p0, p1, p2, p3);
    dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x2);
    unpack_e2m1_8(wc[3], p0, p1, p2, p3);
    dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x3);
    acc[0] = fmaf(b0 + b1, s, acc[0]);
  } else {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15;
    unpack_e2m1_8(wc[0], w0,  w1,  w2,  w3);
    unpack_e2m1_8(wc[1], w4,  w5,  w6,  w7);
    unpack_e2m1_8(wc[2], w8,  w9,  w10, w11);
    unpack_e2m1_8(wc[3], w12, w13, w14, w15);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const u32x4* xp = x4_base + (size_t)t * k_u32x4 + x_off;
      u32x4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      float b0 = 0.0f, b1 = 0.0f;
      dual_dot2_4<0>(b0, b1, w0,  w1,  w2,  w3,  x0);
      dual_dot2_4<1>(b0, b1, w4,  w5,  w6,  w7,  x1);
      dual_dot2_4<2>(b0, b1, w8,  w9,  w10, w11, x2);
      dual_dot2_4<3>(b0, b1, w12, w13, w14, w15, x3);
      acc[t] = fmaf(b0 + b1, s, acc[t]);
    }
  }
}

// ---------------------------------------------------------------------------
// Zero-LDS Branchless 2-stage Prefetched VOPD MXFP4 Decode GEMV (T=1..8)
// ---------------------------------------------------------------------------
template <int NT, bool OUT_BF16, bool ACCUM>
__global__ __launch_bounds__(256, 4)
void k_mxfp4_gemv(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int N, int K, float row_scale, uint32_t pal32) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + wave;
  if (row >= N) return;

  const int nblk = K >> 5;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const uint8_t* wr = w_code + (size_t)row * k_half;
  const uint8_t* sr = w_scale + (size_t)row * s_stride;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  const int k_u32x4 = K >> 3;

  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  if (full_chunks > 0) {
    int phase = row & 3;
    if (phase >= full_chunks) phase = 0;
    auto cidx = [&](int c) -> int {
      int v = c + phase;
      return v >= full_chunks ? (v - full_chunks) : v;
    };

    int blk = (cidx(0) << 5) + lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = read_scale_e8m0(sr, blk, pal32);

#pragma unroll 1
    for (int c = 0; c < full_chunks - 1; ++c) {
      int nblk_i = (cidx(c + 1) << 5) + lane;
      u32x4 wc_n = nt_load_b128(wr + (size_t)nblk_i * 16);
      uint8_t sb_n = read_scale_e8m0(sr, nblk_i, pal32);
      mxfp4_block_dot<NT>(acc, wc, sb, x4, k_u32x4, blk);
      blk = nblk_i;
      wc = wc_n;
      sb = sb_n;
    }
    mxfp4_block_dot<NT>(acc, wc, sb, x4, k_u32x4, blk);
  }

  const int tail_start = full_chunks << 5;
  if (tail_start + lane < nblk) {
    int blk = tail_start + lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = read_scale_e8m0(sr, blk, pal32);
    mxfp4_block_dot<NT>(acc, wc, sb, x4, k_u32x4, blk);
  }

#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float sum = wave32_sum_dpp(acc[t]) * row_scale;
    if (lane == 0) {
      size_t out_idx = (size_t)t * N + row;
      if constexpr (OUT_BF16) {
        auto* yp = reinterpret_cast<uint16_t*>(y_out);
        if constexpr (ACCUM) {
          float prev = __uint_as_float(static_cast<uint32_t>(yp[out_idx]) << 16);
          yp[out_idx] = f32_to_bf16_rne(prev + sum);
        } else {
          yp[out_idx] = f32_to_bf16_rne(sum);
        }
      } else {
        auto* yp = reinterpret_cast<float*>(y_out);
        if constexpr (ACCUM) yp[out_idx] += sum;
        else yp[out_idx] = sum;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Batched Multi-Expert W1 + W3 in ONE kernel launch!
// grid = ((N+7)/8, 2 * batch.count), block = 256 (8 waves/WG, 0 LDS!)
// blockIdx.y = 2*e + (0: w1 -> gate_batch[e], 1: w3 -> up_batch[e])
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_w1w3(
    float* __restrict__ gate_batch,
    float* __restrict__ up_batch,
    const uint16_t* __restrict__ x_bf16,
    MxExpertBatch batch,
    int N, int K) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + wave;
  if (row >= N) return;

  const int e = blockIdx.y >> 1;
  const int is_up = blockIdx.y & 1;
  const int tok = batch.tok_idx[e];
  const uint8_t* w_code  = is_up ? batch.w3_c[e] : batch.w1_c[e];
  const uint8_t* w_scale = is_up ? batch.w3_s[e] : batch.w1_s[e];
  float* y_out = (is_up ? up_batch : gate_batch) + (size_t)e * N;

  const int nblk = K >> 5;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const uint8_t* wr = w_code + (size_t)row * k_half;
  const uint8_t* sr = w_scale + (size_t)row * nblk;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)tok * K);
  const int k_u32x4 = K >> 3;

  float acc[1] = {0.0f};
  if (full_chunks > 0) {
    int phase = row & 3;
    if (phase >= full_chunks) phase = 0;
    auto cidx = [&](int c) -> int {
      int v = c + phase;
      return v >= full_chunks ? (v - full_chunks) : v;
    };
    int blk = (cidx(0) << 5) + lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = sr[blk];
#pragma unroll 1
    for (int c = 0; c < full_chunks - 1; ++c) {
      int nblk_i = (cidx(c + 1) << 5) + lane;
      u32x4 wc_n = nt_load_b128(wr + (size_t)nblk_i * 16);
      uint8_t sb_n = sr[nblk_i];
      mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
      blk = nblk_i;
      wc = wc_n;
      sb = sb_n;
    }
    mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
  }
  const int tail_start = full_chunks << 5;
  if (tail_start + lane < nblk) {
    int blk = tail_start + lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = sr[blk];
    mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
  }

  float sum = wave32_sum_dpp(acc[0]);
  if (lane == 0) y_out[row] = sum;
}

// ---------------------------------------------------------------------------
// Fused SwiGLU + Official Block-32 FP8 Activation Quantization (1 launch!)
// 1 wave per 32-element block; bit-exact match to SwiGLU(bf16) -> act_quant_fp8_inplace!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float round_e4m3_f32_mx(float x) {
  float a = fminf(fabsf(x), 448.0f);
  if (a == 0.0f) return copysignf(0.0f, x);
  uint32_t u = __float_as_uint(a);
  int e = static_cast<int>((u >> 23) & 0xffu) - 127;
  float res;
  if (e < -6) {
    res = rintf(a * 512.0f) * (1.0f / 512.0f);
  } else {
    uint32_t r = u + 0x7ffffu + ((u >> 20) & 1u);
    r &= ~0xfffffu;
    res = __uint_as_float(r);
  }
  return copysignf(res, x);
}

__global__ __launch_bounds__(256, 4)
void k_swiglu_actquant_bf16(
    uint16_t* __restrict__ mid_bf16,
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    const float* __restrict__ route_w,
    int blks_per_row, int N, float lim) {
  const int row = blockIdx.y;
  const int blk_in_row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (blk_in_row >= blks_per_row) return;

  const size_t idx = (size_t)row * N + (size_t)blk_in_row * 32 + lane;
  float g = gate_f32[idx];
  float u = up_f32[idx];
  if (lim > 0.0f) {
    g = fminf(g, lim);
    u = fminf(fmaxf(u, -lim), lim);
  }
  float e = exp2f(-g * 1.4426950408889634f);
  float d = 1.0f + e;
  float r = __builtin_amdgcn_rcpf(d);
  r = r * fmaf(-d, r, 2.0f);
  float v = (g * r) * u;
  if (route_w) {
    v *= route_w[row];
  }
  uint16_t vb = f32_to_bf16_rne(v);
  float vf = __uint_as_float(static_cast<uint32_t>(vb) << 16);

  float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
  float s, inv_s;
  ue8m0_scale_inv_e4m3(amax, s, inv_s);
  float q = round_e4m3_f32_mx(vf * inv_s) * s;
  mid_bf16[idx] = f32_to_bf16_rne(q);
}

// ---------------------------------------------------------------------------
// Batched Multi-Expert W2 Accumulate for T=1 in ONE kernel launch!
// grid = ((N+7)/8, 1) = 640 WGs (16 WGs/CU on gfx1151!), 0 atomics, 100% deterministic!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_w2_accum_t1(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    MxExpertBatch batch,
    int N, int K) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + wave;
  if (row >= N) return;

  const int nblk = K >> 5;        // 72 for K=2304
  const int full_chunks = nblk >> 5; // 2 for K=2304
  const int k_half = K >> 1;      // 1152
  const int k_u32x4 = K >> 3;     // 288
  const int tail_start = full_chunks << 5; // 64
  const bool has_tail = (tail_start + lane) < nblk;

  float total_acc = 0.0f;

#pragma unroll 1
  for (int e = 0; e < batch.count; ++e) {
    const uint8_t* wr = batch.w2_c[e] + (size_t)row * k_half;
    const uint8_t* sr = batch.w2_s[e] + (size_t)row * nblk;
    const u32x4* x4 = reinterpret_cast<const u32x4*>(mid_batch_bf16 + (size_t)e * K);
    float acc[1] = {0.0f};

    if (full_chunks > 0) {
      int blk = lane;
      u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
      uint8_t sb = sr[blk];
#pragma unroll 1
      for (int c = 0; c < full_chunks - 1; ++c) {
        int nblk_i = ((c + 1) << 5) + lane;
        u32x4 wc_n = nt_load_b128(wr + (size_t)nblk_i * 16);
        uint8_t sb_n = sr[nblk_i];
        mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
        blk = nblk_i;
        wc = wc_n;
        sb = sb_n;
      }
      mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
    }
    if (has_tail) {
      int blk = tail_start + lane;
      u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
      uint8_t sb = sr[blk];
      mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
    }
    total_acc = fmaf(acc[0], batch.route_w[e], total_acc);
  }

  float sum = wave32_sum_dpp(total_acc);
  if (lane == 0) {
    y_acc_f32[row] += sum;
  }
}

// Pure buffer-binding offset versions for zero-HIP libiree.so FullBox runtime!
// desc layout (packed uint64_t[256], up to 32 batched experts!):
//   [0..31]    w1_c_off,  [32..63]   w1_s_off,
//   [64..95]   w3_c_off,  [96..127]  w3_s_off,
//   [128..159] w2_c_off,  [160..191] w2_s_off,
//   [192..223] tok_idx (u64),
//   [224..255] route_w (as float bits in low 32 bits)
extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_w1w3_off(
    float* __restrict__ gate_batch,
    float* __restrict__ up_batch,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int N, int K) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + wave;
  if (row >= N) return;

  const int e = blockIdx.y >> 1;
  const int is_up = blockIdx.y & 1;
  const int tok = static_cast<int>(desc[192 + e]);
  const uint8_t* w_code  = cache_base + desc[(is_up ? 64 : 0) + e];
  const uint8_t* w_scale = cache_base + desc[(is_up ? 96 : 32) + e];
  float* y_out = (is_up ? up_batch : gate_batch) + (size_t)e * N;

  const int nblk = K >> 5;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const uint8_t* wr = w_code + (size_t)row * k_half;
  const uint8_t* sr = w_scale + (size_t)row * nblk;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)tok * K);
  const int k_u32x4 = K >> 3;

  float acc[1] = {0.0f};
  if (full_chunks > 0) {
    int phase = row & 3;
    if (phase >= full_chunks) phase = 0;
    auto cidx = [&](int c) -> int {
      int v = c + phase;
      return v >= full_chunks ? (v - full_chunks) : v;
    };
    int blk = (cidx(0) << 5) + lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = sr[blk];
#pragma unroll 1
    for (int c = 0; c < full_chunks - 1; ++c) {
      int nblk_i = (cidx(c + 1) << 5) + lane;
      u32x4 wc_n = nt_load_b128(wr + (size_t)nblk_i * 16);
      uint8_t sb_n = sr[nblk_i];
      mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
      blk = nblk_i;
      wc = wc_n;
      sb = sb_n;
    }
    mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
  }
  const int tail_start = full_chunks << 5;
  if (tail_start + lane < nblk) {
    int blk = tail_start + lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = sr[blk];
    mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
  }
  float sum = wave32_sum_dpp(acc[0]);
  if (lane == 0) y_out[row] = sum;
}

// Wave 54B (Brief #7 §0.3 A1): Fused Batch W1 + W3 + SwiGLU + FP8 AQ with:
//   - COH_SCALES=false for warm SuperGraph/cmd_moe_tail_t1_ (kills 5.53M SYSTEM glc slc scale loads = 354 MB/pass!)
//   - LDS-hoisted desc[] (kills 40 redundant glc loads/WG!)
//   - 10 KiB LDS s_x[640] (0 LDS LUT clash -> stays 4 WGs/CU, moves x0..x3 to lgkmcnt, 100% kills vmcnt inversion!)
template <bool COH_SCALES>
__device__ __forceinline__ void d_mxfp4_batch_w1w3_swiglu_aq_impl(
    uint16_t* __restrict__ mid_batch_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int N, int K, float lim) {
  __shared__ float s_mid[32];
  __shared__ uint64_t s_desc[5];
  __shared__ u32x4 s_x[640]; // 10,240 B (K<=5120 -> 10.4 KiB total LDS <= 16 KiB -> 4 WGs/CU!)
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int e = blockIdx.y;
  const int row_base = blockIdx.x * 32;

  if (tid < 5) {
    static constexpr int kDIdx[5] = {0, 32, 64, 96, 192};
    s_desc[tid] = nt_load_u64(&desc[kDIdx[tid] + e]);
  }
  __syncthreads();

  const uint64_t tok_pal = s_desc[4];
  const int tok = static_cast<int>(tok_pal & 0xffffffffu);
  const uint32_t pal32 = static_cast<uint32_t>(tok_pal >> 32);

  const uint8_t* w1_code  = cache_base + s_desc[0];
  const uint8_t* w1_scale = cache_base + s_desc[1];
  const uint8_t* w3_code  = cache_base + s_desc[2];
  const uint8_t* w3_scale = cache_base + s_desc[3];

  const int nblk = K >> 5;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const int k_u32x4 = K >> 3;
  const int tail_start = full_chunks << 5;
  const bool has_tail = ((nblk & 31) != 0) && (tail_start + lane < nblk);
  const u32x4* x4_glob = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)tok * K);
  const bool use_lds_x = (k_u32x4 <= 640);
  if (use_lds_x) {
    for (int i = tid; i < k_u32x4; i += 256) s_x[i] = x4_glob[i];
    __syncthreads();
  }
  const u32x4* x4 = use_lds_x ? s_x : x4_glob;
  const bool s_al8 = ((s_stride & 7) == 0);

  int cur_c0 = 0, cur_blk = tail_start + lane;
  u32x4 cur_wc1{0, 0, 0, 0}, cur_wc3{0, 0, 0, 0};
  uint8_t cur_sb1 = 0, cur_sb3 = 0;
  if (row_base + wave < N && full_chunks > 0) {
    cur_c0 = 0;
    cur_blk = lane;
    const uint8_t* w1_0 = w1_code  + (size_t)(row_base + wave) * k_half;
    const uint8_t* s1_0 = w1_scale + (size_t)(row_base + wave) * s_stride;
    const uint8_t* w3_0 = w3_code  + (size_t)(row_base + wave) * k_half;
    const uint8_t* s3_0 = w3_scale + (size_t)(row_base + wave) * s_stride;
    cur_wc1 = nt_load_b128(w1_0 + (size_t)cur_blk * 16);
    cur_wc3 = nt_load_b128(w3_0 + (size_t)cur_blk * 16);
    cur_sb1 = read_scale_e8m0_chunk_t<COH_SCALES>(s1_0, 0, lane, pal32, s_al8);
    cur_sb3 = read_scale_e8m0_chunk_t<COH_SCALES>(s3_0, 0, lane, pal32, s_al8);
  }

#pragma unroll 1
  for (int ri = 0; ri < 4; ++ri) {
    const int local_r = ri * 8 + wave;
    const int row = row_base + local_r;
    if (row >= N) {
      if (lane == 0) s_mid[local_r] = 0.0f;
      continue;
    }
    const uint8_t* w1r = w1_code  + (size_t)row * k_half;
    const uint8_t* s1r = w1_scale + (size_t)row * s_stride;
    const uint8_t* w3r = w3_code  + (size_t)row * k_half;
    const uint8_t* s3r = w3_scale + (size_t)row * s_stride;
    const int next_row = row + 8;
    const bool has_next_row = (ri < 3) && (next_row < N) && (full_chunks > 0);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (full_chunks > 0) {
      int cur_c = cur_c0;
      int blk = cur_blk;
      u32x4 wc1 = cur_wc1;
      u32x4 wc3 = cur_wc3;
      uint8_t sb1 = cur_sb1;
      uint8_t sb3 = cur_sb3;
#pragma unroll 1
      for (int c = 0; c < full_chunks - 1; ++c) {
        cur_c++;
        if (cur_c >= full_chunks) cur_c = 0;
        int nblk_i = (cur_c << 5) + lane;
        u32x4 wc1_n = nt_load_b128(w1r + (size_t)nblk_i * 16);
        u32x4 wc3_n = nt_load_b128(w3r + (size_t)nblk_i * 16);
        uint8_t sb1_n = read_scale_e8m0_chunk_t<COH_SCALES>(s1r, cur_c, lane, pal32, s_al8);
        uint8_t sb3_n = read_scale_e8m0_chunk_t<COH_SCALES>(s3r, cur_c, lane, pal32, s_al8);
        mxfp4_dual_block_dot_t1(acc_g, acc_u, wc1, sb1, wc3, sb3, x4, blk);
        wc1 = wc1_n; sb1 = sb1_n;
        wc3 = wc3_n; sb3 = sb3_n;
        blk = nblk_i;
      }
      if (!has_tail && has_next_row) {
        cur_c0 = 0;
        cur_blk = lane;
        const uint8_t* nw1 = w1_code  + (size_t)next_row * k_half;
        const uint8_t* ns1 = w1_scale + (size_t)next_row * s_stride;
        const uint8_t* nw3 = w3_code  + (size_t)next_row * k_half;
        const uint8_t* ns3 = w3_scale + (size_t)next_row * s_stride;
        cur_wc1 = nt_load_b128(nw1 + (size_t)cur_blk * 16);
        cur_wc3 = nt_load_b128(nw3 + (size_t)cur_blk * 16);
        cur_sb1 = read_scale_e8m0_chunk_t<COH_SCALES>(ns1, 0, lane, pal32, s_al8);
        cur_sb3 = read_scale_e8m0_chunk_t<COH_SCALES>(ns3, 0, lane, pal32, s_al8);
      }
      mxfp4_dual_block_dot_t1(acc_g, acc_u, wc1, sb1, wc3, sb3, x4, blk);
    }
    if (has_tail) {
      int blk = tail_start + lane;
      u32x4 wc1 = nt_load_b128(w1r + (size_t)blk * 16);
      uint8_t sb1 = read_scale_e8m0(s1r, blk, pal32);
      u32x4 wc3 = nt_load_b128(w3r + (size_t)blk * 16);
      uint8_t sb3 = read_scale_e8m0(s3r, blk, pal32);
      if (has_next_row) {
        cur_c0 = 0;
        cur_blk = lane;
        const uint8_t* nw1 = w1_code  + (size_t)next_row * k_half;
        const uint8_t* ns1 = w1_scale + (size_t)next_row * s_stride;
        const uint8_t* nw3 = w3_code  + (size_t)next_row * k_half;
        const uint8_t* ns3 = w3_scale + (size_t)next_row * s_stride;
        cur_wc1 = nt_load_b128(nw1 + (size_t)cur_blk * 16);
        cur_wc3 = nt_load_b128(nw3 + (size_t)cur_blk * 16);
        cur_sb1 = read_scale_e8m0_chunk_t<COH_SCALES>(ns1, 0, lane, pal32, s_al8);
        cur_sb3 = read_scale_e8m0_chunk_t<COH_SCALES>(ns3, 0, lane, pal32, s_al8);
      }
      mxfp4_dual_block_dot_t1(acc_g, acc_u, wc1, sb1, wc3, sb3, x4, blk);
    }
    float g = wave32_sum_dpp(acc_g);
    float u = wave32_sum_dpp(acc_u);
    if (lane == 0) {
      if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
      }
      float ex = exp2f(-g * 1.4426950408889634f);
      float d = 1.0f + ex;
      float r = __builtin_amdgcn_rcpf(d);
      r = r * fmaf(-d, r, 2.0f);
      uint16_t vb = f32_to_bf16_rne((g * r) * u);
      s_mid[local_r] = __uint_as_float(static_cast<uint32_t>(vb) << 16);
    }
  }
  __syncthreads();

  if (tid < 32 && row_base + tid < N) {
    float vf = s_mid[tid];
    float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
    float s, inv_s;
    ue8m0_scale_inv_e4m3(amax, s, inv_s);
    float q = round_e4m3_f32_mx(vf * inv_s) * s;
    mid_batch_bf16[(size_t)e * N + row_base + tid] = f32_to_bf16_rne(q);
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_w1w3_swiglu_aq_off(
    uint16_t* __restrict__ mid_batch_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    const uint32_t* __restrict__ bail_failed,
    int N, int K, float lim) {
  if (supergraph_bailed(bail_failed)) return;
  d_mxfp4_batch_w1w3_swiglu_aq_impl<true>(mid_batch_bf16, x_bf16, cache_base, desc, N, K, lim);
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_w1w3_swiglu_aq_warm(
    uint16_t* __restrict__ mid_batch_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    const uint32_t* __restrict__ bail_failed,
    int N, int K, float lim) {
  if (supergraph_bailed(bail_failed)) return;
  d_mxfp4_batch_w1w3_swiglu_aq_impl<false>(mid_batch_bf16, x_bf16, cache_base, desc, N, K, lim);
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_w2_accum_t1_off(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    const uint32_t* __restrict__ bail_failed,
    int count, int N, int K) {
  if (supergraph_bailed(bail_failed)) return;
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 8 + wave;
  if (row >= N) return;

  const int nblk = K >> 5;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const int k_u32x4 = K >> 3;
  const int tail_start = full_chunks << 5;
  const bool has_tail = (tail_start + lane) < nblk;

  float total_acc = 0.0f;
#pragma unroll 1
  for (int e = 0; e < count; ++e) {
    const uint32_t pal32 = static_cast<uint32_t>(nt_load_u64(&desc[192 + e]) >> 32);
    const int s_stride = pal32 ? (nblk >> 2) : nblk;
    const bool s_al8 = ((s_stride & 7) == 0);
    const uint8_t* wr = cache_base + nt_load_u64(&desc[128 + e]) + (size_t)row * k_half;
    const uint8_t* sr = cache_base + nt_load_u64(&desc[160 + e]) + (size_t)row * s_stride;
    const u32x4* x4 = reinterpret_cast<const u32x4*>(mid_batch_bf16 + (size_t)e * K);
    float acc[1] = {0.0f};
    if (full_chunks > 0) {
      int cur_c = 0;
      int blk = lane;
      u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
      uint8_t sb = read_scale_e8m0_chunk(sr, cur_c, lane, pal32, s_al8);
#pragma unroll 1
      for (int c = 0; c < full_chunks - 1; ++c) {
        cur_c = c + 1;
        int nblk_i = (cur_c << 5) + lane;
        u32x4 wc_n = nt_load_b128(wr + (size_t)nblk_i * 16);
        uint8_t sb_n = read_scale_e8m0_chunk(sr, cur_c, lane, pal32, s_al8);
        mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
        blk = nblk_i;
        wc = wc_n;
        sb = sb_n;
      }
      u32x4 wc_t{0, 0, 0, 0};
      uint8_t sb_t = 0;
      if (has_tail) {
        int tblk = tail_start + lane;
        wc_t = nt_load_b128(wr + (size_t)tblk * 16);
        sb_t = read_scale_e8m0(sr, tblk, pal32);
      }
      mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
      if (has_tail) {
        mxfp4_block_dot<1>(acc, wc_t, sb_t, x4, k_u32x4, tail_start + lane);
      }
    } else if (has_tail) {
      int blk = tail_start + lane;
      u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
      uint8_t sb = read_scale_e8m0(sr, blk, pal32);
      mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
    }
    float rw = __uint_as_float(static_cast<uint32_t>(nt_load_u64(&desc[224 + e])));
    total_acc = fmaf(acc[0], rw, total_acc);
  }
  float sum = wave32_sum_dpp(total_acc);
  if (lane == 0) y_acc_f32[row] += sum;
}

// Wave 28A + Wave 42: Zero-Tail 8-Lane/Row K=2304 Batched T=1 MXFP4 W2 Accumulate!
// - LDS-hoisted desc[] (kills 24 serial glc loads/wave!), ph=0 ([4,4,4,4,4,4,4,4] exact LPDDR5X balance!),
// - Inter-expert prefetch (e -> e+1 hides 5x 180ns DRAM stalls/wave!), cached uint16 scales on warm hits (COH_SCALES=false)!
template <bool COH_SCALES>
__device__ __forceinline__ void d_mxfp4_batch_w2_k2304_8l_t1_impl(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int count, int N) {
  __shared__ uint64_t s_w2_off[8];
  __shared__ uint64_t s_s2_off[8];
  __shared__ uint32_t s_pal32[8];
  __shared__ float s_rw[8];

  const int tid = threadIdx.x;
  if (tid < count && tid < 8) {
    s_w2_off[tid] = nt_load_u64(&desc[128 + tid]);
    s_s2_off[tid] = nt_load_u64(&desc[160 + tid]);
    s_pal32[tid]  = static_cast<uint32_t>(nt_load_u64(&desc[192 + tid]) >> 32);
    s_rw[tid]     = __uint_as_float(static_cast<uint32_t>(nt_load_u64(&desc[224 + tid])));
  }
  __syncthreads();

  const int sub_lane = tid & 7; // 0..7
  const int row = blockIdx.x * 32 + (tid >> 3);
  if (row >= N || count <= 0) return;

  constexpr int K = 2304;
  constexpr int k_half = K >> 1;    // 1152
  constexpr int k_u32x4 = K >> 3;   // 288

  auto load_sc8 = [&](const uint8_t* sr, uint32_t pal32, int ch) -> uint8_t {
    if (pal32 == 0u) {
      return COH_SCALES ? coh_load_u8(sr + (ch << 3) + sub_lane) : sr[(ch << 3) + sub_lane];
    }
    uint16_t s16 = COH_SCALES
        ? coh_load_u16(reinterpret_cast<const uint16_t*>(sr + (ch << 1)))
        : *reinterpret_cast<const uint16_t*>(sr + (ch << 1));
    uint32_t code2 = (static_cast<uint32_t>(s16) >> (sub_lane << 1)) & 3u;
    return static_cast<uint8_t>(__builtin_amdgcn_perm(0u, pal32, code2));
  };

  uint32_t pal_cur = s_pal32[0];
  const uint8_t* wr_cur = cache_base + s_w2_off[0] + (size_t)row * k_half;
  const uint8_t* sr_cur = cache_base + s_s2_off[0] + (size_t)row * (pal_cur ? 18 : 72);
  u32x4 wc_cur = nt_load_b128(wr_cur + (size_t)sub_lane * 16);
  uint8_t sb_cur = load_sc8(sr_cur, pal_cur, 0);

  float total_acc = 0.0f;
#pragma unroll 1
  for (int e = 0; e < count; ++e) {
    const uint32_t pal32 = pal_cur;
    const uint8_t* wr = wr_cur;
    const uint8_t* sr = sr_cur;
    const u32x4* x4 = reinterpret_cast<const u32x4*>(mid_batch_bf16 + (size_t)e * K);

    int blk = sub_lane; // ph = 0 -> exact [4,4,4,4,4,4,4,4] LPDDR5X channels + Guardrail #43 invariance!
    u32x4 wc = wc_cur;
    uint8_t sb = sb_cur;

    // Wave 54B (Brief #7 §0.3 A4): vmcnt-clean reorder — load L0-hit x0..x3 BEFORE cold DRAM wc_n!
    float acc0 = 0.0f;
#pragma unroll 1
    for (int step = 1; step < 9; ++step) {
      const u32x4* xp = x4 + (size_t)blk * 4;
      u32x4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      int nblk_i = (step << 3) + sub_lane;
      u32x4 wc_n = nt_load_b128(wr + (size_t)nblk_i * 16);
      uint8_t sb_n = load_sc8(sr, pal32, step);
      mxfp4_block_dot_t1_preloaded(acc0, wc, sb, x0, x1, x2, x3);
      blk = nblk_i;
      wc = wc_n;
      sb = sb_n;
    }
    const u32x4* xp_last = x4 + (size_t)blk * 4;
    u32x4 xl0 = xp_last[0], xl1 = xp_last[1], xl2 = xp_last[2], xl3 = xp_last[3];
    // Inter-expert prefetch (e -> e+1) hides 5x 180ns DRAM stalls per wave!
    if (e + 1 < count) {
      pal_cur = s_pal32[e + 1];
      wr_cur = cache_base + s_w2_off[e + 1] + (size_t)row * k_half;
      sr_cur = cache_base + s_s2_off[e + 1] + (size_t)row * (pal_cur ? 18 : 72);
      wc_cur = nt_load_b128(wr_cur + (size_t)sub_lane * 16);
      sb_cur = load_sc8(sr_cur, pal_cur, 0);
    }
    mxfp4_block_dot_t1_preloaded(acc0, wc, sb, xl0, xl1, xl2, xl3);
    total_acc = fmaf(acc0, s_rw[e], total_acc);
  }
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1" : "+v"(total_acc));
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1" : "+v"(total_acc));
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1" : "+v"(total_acc));
  if (sub_lane == 0) y_acc_f32[row] += total_acc;
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_w2_k2304_8l_t1(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    const uint32_t* __restrict__ bail_failed,
    int count, int N) {
  if (supergraph_bailed(bail_failed)) return;
  d_mxfp4_batch_w2_k2304_8l_t1_impl<false>(y_acc_f32, mid_batch_bf16, cache_base, desc, count, N);
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_w2_k2304_8l_t1_coh(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    const uint32_t* __restrict__ bail_failed,
    int count, int N) {
  if (supergraph_bailed(bail_failed)) return;
  d_mxfp4_batch_w2_k2304_8l_t1_impl<true>(y_acc_f32, mid_batch_bf16, cache_base, desc, count, N);
}

// General T=1..8 batched multi-expert W2 accumulate (zero atomics, 100% deterministic!)
// Grid: ((N + 7) / 8, T, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_w2_accum_multi_off(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int count, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 8 + wave;
  const int tok = blockIdx.y;
  if (row >= N) return;

  const int nblk = K >> 5;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const int k_u32x4 = K >> 3;
  const int tail_start = full_chunks << 5;
  const bool has_tail = (tail_start + lane) < nblk;

  float total_acc = 0.0f;
  bool has_any = false;
#pragma unroll 1
  for (int e = 0; e < count; ++e) {
    const uint64_t tok_pal = nt_load_u64(&desc[192 + e]);
    if (static_cast<int>(tok_pal & 0xffffffffu) != tok) continue;
    has_any = true;
    const uint32_t pal32 = static_cast<uint32_t>(tok_pal >> 32);
    const int s_stride = pal32 ? (nblk >> 2) : nblk;
    const uint8_t* wr = cache_base + nt_load_u64(&desc[128 + e]) + (size_t)row * k_half;
    const uint8_t* sr = cache_base + nt_load_u64(&desc[160 + e]) + (size_t)row * s_stride;
    const u32x4* x4 = reinterpret_cast<const u32x4*>(mid_batch_bf16 + (size_t)e * K);
    float acc[1] = {0.0f};
    if (full_chunks > 0) {
      int blk = lane;
      u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
      uint8_t sb = read_scale_e8m0_coh(sr, blk, pal32);
#pragma unroll 1
      for (int c = 0; c < full_chunks - 1; ++c) {
        int nblk_i = ((c + 1) << 5) + lane;
        u32x4 wc_n = nt_load_b128(wr + (size_t)nblk_i * 16);
        uint8_t sb_n = read_scale_e8m0_coh(sr, nblk_i, pal32);
        mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
        blk = nblk_i;
        wc = wc_n;
        sb = sb_n;
      }
      u32x4 wc_t{0, 0, 0, 0};
      uint8_t sb_t = 0;
      if (has_tail) {
        int tblk = tail_start + lane;
        wc_t = nt_load_b128(wr + (size_t)tblk * 16);
        sb_t = read_scale_e8m0_coh(sr, tblk, pal32);
      }
      mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
      if (has_tail) {
        mxfp4_block_dot<1>(acc, wc_t, sb_t, x4, k_u32x4, tail_start + lane);
      }
    } else if (has_tail) {
      int blk = tail_start + lane;
      u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
      uint8_t sb = read_scale_e8m0_coh(sr, blk, pal32);
      mxfp4_block_dot<1>(acc, wc, sb, x4, k_u32x4, blk);
    }
    float rw = __uint_as_float(static_cast<uint32_t>(nt_load_u64(&desc[224 + e])));
    total_acc = fmaf(acc[0], rw, total_acc);
  }
  if (has_any) {
    float sum = wave32_sum_dpp(total_acc);
    if (lane == 0) y_acc_f32[(size_t)tok * N + row] += sum;
  }
}

// Wave 18D: VOPD Dual W1+W3 indirect multi-token block dot templated on MAX_NT (3 for K=2, 5 for K>=3/DSpark)!
// MAX_NT=3 keeps <= 96 VGPRs (4 WGs/CU FULL OCCUPANCY!) with full 8 FLOPs/lane/cycle RDNA 3.5 VOPD!
template <int MAX_NT>
__device__ __forceinline__ void mxfp4_dual_block_dot_vopd(
    float (&acc_g)[MAX_NT], float (&acc_u)[MAX_NT],
    u32x4 wc1, uint8_t sb1,
    u32x4 wc3, uint8_t sb3,
    const u32x4* __restrict__ x4_base,
    int k_u32x4, int blk, int nt, const int tids[MAX_NT]) {
  if (nt == 1) {
    mxfp4_dual_block_dot_t1(acc_g[0], acc_u[0], wc1, sb1, wc3, sb3,
                            x4_base + (size_t)tids[0] * k_u32x4, blk);
    return;
  }
  float s1 = e8m0_to_f32(sb1);
  float s3 = e8m0_to_f32(sb3);
  const size_t x_off = (size_t)blk * 4;
  float bg0[MAX_NT], bg1[MAX_NT], bu0[MAX_NT], bu1[MAX_NT];
#pragma unroll
  for (int i = 0; i < MAX_NT; ++i) { bg0[i] = 0.0f; bg1[i] = 0.0f; bu0[i] = 0.0f; bu1[i] = 0.0f; }
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    uint32_t p0, p1, p2, p3, q0, q1, q2, q3;
    unpack_e2m1_8(wc1[sub], p0, p1, p2, p3);
    unpack_e2m1_8(wc3[sub], q0, q1, q2, q3);
#pragma unroll
    for (int i = 0; i < MAX_NT; ++i) {
      if (i < nt) {
        u32x4 xv = x4_base[(size_t)tids[i] * k_u32x4 + x_off + sub];
        dual_dot2_4<0>(bg0[i], bg1[i], p0, p1, p2, p3, xv);
        dual_dot2_4<1>(bu0[i], bu1[i], q0, q1, q2, q3, xv);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < MAX_NT; ++i) {
    if (i < nt) {
      acc_g[i] = fmaf(bg0[i] + bg1[i], s1, acc_g[i]);
      acc_u[i] = fmaf(bu0[i] + bu1[i], s3, acc_u[i]);
    }
  }
}

// Wave 18D: VOPD Streaming indirect multi-token W2 block dot templated on MAX_NT (3 for K=2, 5 for K>=3/DSpark)!
// Streams 1 sub (4 unpacked VGPRs) at a time with full VOPD dual_dot2_4 -> <= 72 VGPRs (4 WGs/CU!)
template <int MAX_NT>
__device__ __forceinline__ void mxfp4_block_dot_vopd(
    float (&acc)[MAX_NT], u32x4 wc, uint8_t sb,
    const u32x4* __restrict__ x4_base,
    int k_u32x4, int blk, int nt, const int tids[MAX_NT]) {
  if (nt == 1) {
    float a1[1] = {acc[0]};
    mxfp4_block_dot<1>(a1, wc, sb, x4_base + (size_t)tids[0] * k_u32x4, k_u32x4, blk);
    acc[0] = a1[0];
    return;
  }
  float s = e8m0_to_f32(sb);
  const size_t x_off = (size_t)blk * 4;
  float b0[MAX_NT], b1[MAX_NT];
#pragma unroll
  for (int i = 0; i < MAX_NT; ++i) { b0[i] = 0.0f; b1[i] = 0.0f; }
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    uint32_t p0, p1, p2, p3;
    unpack_e2m1_8(wc[sub], p0, p1, p2, p3);
#pragma unroll
    for (int i = 0; i < MAX_NT; ++i) {
      if (i < nt) {
        u32x4 xv = x4_base[(size_t)tids[i] * k_u32x4 + x_off + sub];
        dual_dot2_4<0>(b0[i], b1[i], p0, p1, p2, p3, xv);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < MAX_NT; ++i) {
    if (i < nt) acc[i] = fmaf(b0[i] + b1[i], s, acc[i]);
  }
}

template <int MAX_NT, bool WIDE_TOK = false, bool COH_SCALES = true>
__device__ __forceinline__ void d_mxfp4_batch_dedup_w1w3_swiglu_aq_impl(
    uint16_t* __restrict__ mid_batch_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int count, int N, int K, float lim) {
  __shared__ float s_mid[MAX_NT][32];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int e = blockIdx.y;
  const int eff_count = (count < 0) ? static_cast<int>(COH_SCALES ? nt_load_u64(&desc[320]) : desc[320]) : count;
  if (e >= eff_count) return;
  const int row_base = blockIdx.x * 32;

  auto ld_desc = [&](int idx) -> uint64_t {
    return COH_SCALES ? nt_load_u64(&desc[idx]) : desc[idx];
  };
  const uint64_t meta = ld_desc(192 + e);
  const uint32_t pal32 = WIDE_TOK
      ? static_cast<uint32_t>(ld_desc(256 + e) >> 32)
      : static_cast<uint32_t>(ld_desc(288 + e) & 0xffffffffu);
  const int nt = static_cast<int>(meta & 0xffu);
  int tids[MAX_NT];
  int mid_base = 0;
  if constexpr (WIDE_TOK) {
    tids[0] = static_cast<int>((meta >> 8)  & 0xffffu);
    if constexpr (MAX_NT > 1) tids[1] = static_cast<int>((meta >> 24) & 0xffffu);
    if constexpr (MAX_NT > 2) tids[2] = static_cast<int>((meta >> 40) & 0xffffu);
    mid_base = static_cast<int>((meta >> 56) & 0xffu);
  } else {
    tids[0] = static_cast<int>((meta >> 8)  & 0xffu);
    if constexpr (MAX_NT > 1) tids[1] = static_cast<int>((meta >> 16) & 0xffu);
    if constexpr (MAX_NT > 2) tids[2] = static_cast<int>((meta >> 24) & 0xffu);
    if constexpr (MAX_NT > 3) tids[3] = static_cast<int>((meta >> 32) & 0xffu);
    if constexpr (MAX_NT > 4) tids[4] = static_cast<int>((meta >> 48) & 0xffu);
    mid_base = static_cast<int>((meta >> 40) & 0xffu);
  }

  const uint8_t* w1_code  = cache_base + ld_desc(0  + e);
  const uint8_t* w1_scale = cache_base + ld_desc(32 + e);
  const uint8_t* w3_code  = cache_base + ld_desc(64 + e);
  const uint8_t* w3_scale = cache_base + ld_desc(96 + e);

  const int nblk = K >> 5;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const int k_u32x4 = K >> 3;
  const int tail_start = full_chunks << 5;
  const bool has_tail = (tail_start + lane) < nblk;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);

#pragma unroll 1
  for (int ri = 0; ri < 4; ++ri) {
    const int local_r = ri * 8 + wave;
    const int row = row_base + local_r;
    if (row >= N) {
      if (lane == 0) {
        for (int i = 0; i < nt; ++i) s_mid[i][local_r] = 0.0f;
      }
      continue;
    }
    const uint8_t* w1r = w1_code  + (size_t)row * k_half;
    const uint8_t* s1r = w1_scale + (size_t)row * s_stride;
    const uint8_t* w3r = w3_code  + (size_t)row * k_half;
    const uint8_t* s3r = w3_scale + (size_t)row * s_stride;

    float acc_g[MAX_NT], acc_u[MAX_NT];
#pragma unroll
    for (int i = 0; i < MAX_NT; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
    const bool s_al8 = ((s_stride & 7) == 0);
    auto ld_sc_chunk = [&](const uint8_t* sr, int ch) -> uint8_t {
      if constexpr (COH_SCALES) {
        return read_scale_e8m0_chunk(sr, ch, lane, pal32, s_al8);
      } else {
        return read_scale_e8m0(sr, (ch << 5) + lane, pal32);
      }
    };
    if (full_chunks > 0) {
      int cur_c = 0; // Wave 32C: phase=0 fixes 4->2 LPDDR5X channel collapse on K=5120 W1/W3!
      int blk = lane;
      u32x4 wc1 = nt_load_b128(w1r + (size_t)blk * 16);
      u32x4 wc3 = nt_load_b128(w3r + (size_t)blk * 16);
      uint8_t sb1 = ld_sc_chunk(s1r, cur_c);
      uint8_t sb3 = ld_sc_chunk(s3r, cur_c);
#pragma unroll 1
      for (int c = 0; c < full_chunks - 1; ++c) {
        cur_c++;
        if (cur_c >= full_chunks) cur_c = 0;
        int nblk_i = (cur_c << 5) + lane;
        u32x4 wc1_n = nt_load_b128(w1r + (size_t)nblk_i * 16);
        u32x4 wc3_n = nt_load_b128(w3r + (size_t)nblk_i * 16);
        uint8_t sb1_n = ld_sc_chunk(s1r, cur_c);
        uint8_t sb3_n = ld_sc_chunk(s3r, cur_c);
        mxfp4_dual_block_dot_vopd<MAX_NT>(acc_g, acc_u, wc1, sb1, wc3, sb3, x4, k_u32x4, blk, nt, tids);
        wc1 = wc1_n; sb1 = sb1_n;
        wc3 = wc3_n; sb3 = sb3_n;
        blk = nblk_i;
      }
      mxfp4_dual_block_dot_vopd<MAX_NT>(acc_g, acc_u, wc1, sb1, wc3, sb3, x4, k_u32x4, blk, nt, tids);
    }
    if ((nblk & 31) != 0 && has_tail) {
      int blk = tail_start + lane;
      u32x4 wc1 = nt_load_b128(w1r + (size_t)blk * 16);
      uint8_t sb1 = COH_SCALES ? read_scale_e8m0_coh(s1r, blk, pal32) : read_scale_e8m0(s1r, blk, pal32);
      u32x4 wc3 = nt_load_b128(w3r + (size_t)blk * 16);
      uint8_t sb3 = COH_SCALES ? read_scale_e8m0_coh(s3r, blk, pal32) : read_scale_e8m0(s3r, blk, pal32);
      mxfp4_dual_block_dot_vopd<MAX_NT>(acc_g, acc_u, wc1, sb1, wc3, sb3, x4, k_u32x4, blk, nt, tids);
    }
#pragma unroll
    for (int i = 0; i < MAX_NT; ++i) {
      if (i < nt) {
        float g = wave32_sum_dpp(acc_g[i]);
        float u = wave32_sum_dpp(acc_u[i]);
        if (lane == 0) {
          if (lim > 0.0f) {
            g = fminf(g, lim);
            u = fminf(fmaxf(u, -lim), lim);
          }
          float ex = exp2f(-g * 1.4426950408889634f);
          float d = 1.0f + ex;
          float r = __builtin_amdgcn_rcpf(d);
          r = r * fmaf(-d, r, 2.0f);
          uint16_t vb = f32_to_bf16_rne((g * r) * u);
          s_mid[i][local_r] = __uint_as_float(static_cast<uint32_t>(vb) << 16);
        }
      }
    }
  }
  __syncthreads();

  if (wave < nt && row_base + lane < N) {
    float vf = s_mid[wave][lane];
    float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
    float s, inv_s;
    ue8m0_scale_inv_e4m3(amax, s, inv_s);
    float q = round_e4m3_f32_mx(vf * inv_s) * s;
    mid_batch_bf16[(size_t)(mid_base + wave) * N + row_base + lane] = f32_to_bf16_rne(q);
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_dedup3_w1w3_swiglu_aq_off(
    uint16_t* __restrict__ mid_batch_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int count, int N, int K, float lim) {
  d_mxfp4_batch_dedup_w1w3_swiglu_aq_impl<3>(mid_batch_bf16, x_bf16, cache_base, desc, count, N, K, lim);
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_dedup4_w1w3_swiglu_aq_off(
    uint16_t* __restrict__ mid_batch_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int count, int N, int K, float lim) {
  d_mxfp4_batch_dedup_w1w3_swiglu_aq_impl<5, false, true>(mid_batch_bf16, x_bf16, cache_base, desc, count, N, K, lim);
}

// Wave 49 (W6-L4): Immutable-slab fast path for DSpark (cached scales + cached desc, 0 SYSTEM atomics!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_dedup4_w1w3_swiglu_aq_slab(
    uint16_t* __restrict__ mid_batch_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int count, int N, int K, float lim) {
  d_mxfp4_batch_dedup_w1w3_swiglu_aq_impl<5, false, false>(mid_batch_bf16, x_bf16, cache_base, desc, count, N, K, lim);
}

struct alignas(64) Pf8ExpertDesc {
  uint64_t w1_code_off;
  uint64_t w1_scale_off;
  uint64_t w3_code_off;
  uint64_t w3_scale_off;
  uint64_t w2_code_off;
  uint64_t w2_scale_off;
  uint32_t row_idx_off;
  uint32_t mid_base;
  uint32_t nt;
  uint32_t pal32;
};
static_assert(sizeof(Pf8ExpertDesc) == 64, "Pf8ExpertDesc must be 64B");

// Wave 56B (Brief #7 §4 / Lane 4): Batched Prefill 32-bit-Token-Index VOPD W1+W3+SwiGLU+AQ for up to 32 small (nt=1..8) experts!
// Grid: ((N + 31) / 32, count, 1), Block: (256, 1, 1) -> 0x 16-bit wrap, works up to 1M ctx, 100% row fill!
extern "C" __global__ __launch_bounds__(256, 2)
void k_mxfp4_batch_pf8_w1w3_swiglu_aq_off(
    uint16_t* __restrict__ mid_batch_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ cache_base,
    const int32_t* __restrict__ row_idxs,
    const Pf8ExpertDesc* __restrict__ desc,
    int count, int N, int K, float lim) {
  __shared__ float s_mid[8][32];
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row_base = blockIdx.x * 32;
  const int e = blockIdx.y;
  if (e >= count || row_base >= N) return;

  // Wave 57C fix: System-coherent descriptor, index & scale loads (run_pf3_batch / run_lf_pf8_batch
  // dispatch directly without acquire_host GL2 flush, so plain cached loads hit stale K$/GL2 across layers!).
  const uint64_t w1_code_off  = nt_load_u64(&desc[e].w1_code_off);
  const uint64_t w1_scale_off = nt_load_u64(&desc[e].w1_scale_off);
  const uint64_t w3_code_off  = nt_load_u64(&desc[e].w3_code_off);
  const uint64_t w3_scale_off = nt_load_u64(&desc[e].w3_scale_off);
  const uint32_t row_idx_off  = coh_load_u32(&desc[e].row_idx_off);
  const int mid_base = static_cast<int>(coh_load_u32(&desc[e].mid_base));
  const int nt = static_cast<int>(coh_load_u32(&desc[e].nt));
  const uint32_t pal32 = coh_load_u32(&desc[e].pal32);
  int tids[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    tids[i] = (i < nt) ? static_cast<int>(coh_load_u32(reinterpret_cast<const uint32_t*>(&row_idxs[row_idx_off + static_cast<uint32_t>(i)]))) : 0;
  }

  const uint8_t* w1_code  = cache_base + w1_code_off;
  const uint8_t* w1_scale = cache_base + w1_scale_off;
  const uint8_t* w3_code  = cache_base + w3_code_off;
  const uint8_t* w3_scale = cache_base + w3_scale_off;

  const int nblk = K >> 5;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const int k_u32x4 = K >> 3;
  const int tail_start = full_chunks << 5;
  const bool has_tail = (tail_start + lane) < nblk;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);

#pragma unroll 1
  for (int ri = 0; ri < 4; ++ri) {
    const int local_r = ri * 8 + wave;
    const int row = row_base + local_r;
    if (row >= N) {
      if (lane == 0) {
        for (int i = 0; i < nt; ++i) s_mid[i][local_r] = 0.0f;
      }
      continue;
    }
    const uint8_t* w1r = w1_code  + (size_t)row * k_half;
    const uint8_t* s1r = w1_scale + (size_t)row * s_stride;
    const uint8_t* w3r = w3_code  + (size_t)row * k_half;
    const uint8_t* s3r = w3_scale + (size_t)row * s_stride;

    float acc_g[8], acc_u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
    if (full_chunks > 0) {
      int blk = lane;
      u32x4 wc1 = nt_load_b128(w1r + (size_t)blk * 16);
      u32x4 wc3 = nt_load_b128(w3r + (size_t)blk * 16);
      uint8_t sb1 = read_scale_e8m0_coh(s1r, blk, pal32);
      uint8_t sb3 = read_scale_e8m0_coh(s3r, blk, pal32);
#pragma unroll 1
      for (int c = 0; c < full_chunks - 1; ++c) {
        int nblk_i = ((c + 1) << 5) + lane;
        u32x4 wc1_n = nt_load_b128(w1r + (size_t)nblk_i * 16);
        u32x4 wc3_n = nt_load_b128(w3r + (size_t)nblk_i * 16);
        uint8_t sb1_n = read_scale_e8m0_coh(s1r, nblk_i, pal32);
        uint8_t sb3_n = read_scale_e8m0_coh(s3r, nblk_i, pal32);
        mxfp4_dual_block_dot_vopd<8>(acc_g, acc_u, wc1, sb1, wc3, sb3, x4, k_u32x4, blk, nt, tids);
        wc1 = wc1_n; sb1 = sb1_n;
        wc3 = wc3_n; sb3 = sb3_n;
        blk = nblk_i;
      }
      mxfp4_dual_block_dot_vopd<8>(acc_g, acc_u, wc1, sb1, wc3, sb3, x4, k_u32x4, blk, nt, tids);
    }
    if ((nblk & 31) != 0 && has_tail) {
      int blk = tail_start + lane;
      u32x4 wc1 = nt_load_b128(w1r + (size_t)blk * 16);
      uint8_t sb1 = read_scale_e8m0_coh(s1r, blk, pal32);
      u32x4 wc3 = nt_load_b128(w3r + (size_t)blk * 16);
      uint8_t sb3 = read_scale_e8m0_coh(s3r, blk, pal32);
      mxfp4_dual_block_dot_vopd<8>(acc_g, acc_u, wc1, sb1, wc3, sb3, x4, k_u32x4, blk, nt, tids);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < nt) {
        float g = wave32_sum_dpp(acc_g[i]);
        float u = wave32_sum_dpp(acc_u[i]);
        if (lane == 0) {
          if (lim > 0.0f) {
            g = fminf(g, lim);
            u = fminf(fmaxf(u, -lim), lim);
          }
          float d = 1.0f + exp2f(-g * 1.4426950408889634f);
          float r = __builtin_amdgcn_rcpf(d);
          r = r * fmaf(-d, r, 2.0f);
          uint16_t vb = f32_to_bf16_rne((g * r) * u);
          s_mid[i][local_r] = __uint_as_float(static_cast<uint32_t>(vb) << 16);
        }
      }
    }
  }
  __syncthreads();

  if (wave < nt && row_base + lane < N) {
    float vf = s_mid[wave][lane];
    float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
    float s, inv_s;
    ue8m0_scale_inv_e4m3(amax, s, inv_s);
    float q = round_e4m3_f32_mx(vf * inv_s) * s;
    mid_batch_bf16[(size_t)(mid_base + wave) * N + row_base + lane] = f32_to_bf16_rne(q);
  }
}

// Wave 56B (Brief #7 §4 / Lane 4): Batched Prefill 32-bit-Token-Index VOPD W2 + Atomic Scatter-Add for nt=1..8!
extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_pf8_w2_accum_off(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const int32_t* __restrict__ row_idxs,
    const float* __restrict__ route_wts,
    const Pf8ExpertDesc* __restrict__ desc,
    int count, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 8 + wave;
  const int e = blockIdx.y;
  if (row >= N || e >= count) return;

  const uint64_t w2_code_off  = nt_load_u64(&desc[e].w2_code_off);
  const uint64_t w2_scale_off = nt_load_u64(&desc[e].w2_scale_off);
  const uint32_t row_idx_off  = coh_load_u32(&desc[e].row_idx_off);
  const int mid_base = static_cast<int>(coh_load_u32(&desc[e].mid_base));
  const int nt = static_cast<int>(coh_load_u32(&desc[e].nt));
  const uint32_t pal32 = coh_load_u32(&desc[e].pal32);
  int tids[8];
  float rws[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    tids[i] = (i < nt) ? static_cast<int>(coh_load_u32(reinterpret_cast<const uint32_t*>(&row_idxs[row_idx_off + static_cast<uint32_t>(i)]))) : 0;
    rws[i]  = (i < nt) ? __uint_as_float(coh_load_u32(reinterpret_cast<const uint32_t*>(&route_wts[row_idx_off + static_cast<uint32_t>(i)]))) : 0.0f;
  }

  const int nblk = K >> 5;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const int k_u32x4 = K >> 3;
  const int tail_start = full_chunks << 5;
  const bool has_tail = (tail_start + lane) < nblk;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const uint8_t* wr = cache_base + w2_code_off + (size_t)row * k_half;
  const uint8_t* sr = cache_base + w2_scale_off + (size_t)row * s_stride;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(mid_batch_bf16 + (size_t)mid_base * K);
  const int mids[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (full_chunks > 0) {
    int blk = lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = read_scale_e8m0_coh(sr, blk, pal32);
#pragma unroll 1
    for (int c = 0; c < full_chunks - 1; ++c) {
      int nblk_i = ((c + 1) << 5) + lane;
      u32x4 wc_n = nt_load_b128(wr + (size_t)nblk_i * 16);
      uint8_t sb_n = read_scale_e8m0_coh(sr, nblk_i, pal32);
      mxfp4_block_dot_vopd<8>(acc, wc, sb, x4, k_u32x4, blk, nt, mids);
      blk = nblk_i;
      wc = wc_n;
      sb = sb_n;
    }
    u32x4 wc_t{0, 0, 0, 0};
    uint8_t sb_t = 0;
    if (has_tail) {
      int tblk = tail_start + lane;
      wc_t = nt_load_b128(wr + (size_t)tblk * 16);
      sb_t = read_scale_e8m0_coh(sr, tblk, pal32);
    }
    mxfp4_block_dot_vopd<8>(acc, wc, sb, x4, k_u32x4, blk, nt, mids);
    if (has_tail) {
      mxfp4_block_dot_vopd<8>(acc, wc_t, sb_t, x4, k_u32x4, tail_start + lane, nt, mids);
    }
  } else if (has_tail) {
    int blk = tail_start + lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = read_scale_e8m0_coh(sr, blk, pal32);
    mxfp4_block_dot_vopd<8>(acc, wc, sb, x4, k_u32x4, blk, nt, mids);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < nt) {
      float sum = wave32_sum_dpp(acc[i]);
      if (lane == 0) atomicAdd(&y_acc_f32[(size_t)tids[i] * N + row], sum * rws[i]);
    }
  }
}

// Wave 21B: Batched Prefill 16-bit-Token-Index VOPD W1+W3+SwiGLU+AQ for up to 32 tiny (nt=1..3) experts!
extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_pf3_w1w3_swiglu_aq_off(
    uint16_t* __restrict__ mid_batch_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int count, int N, int K, float lim) {
  d_mxfp4_batch_dedup_w1w3_swiglu_aq_impl<3, true>(mid_batch_bf16, x_bf16, cache_base, desc, count, N, K, lim);
}

template <int MAX_T, int MAX_NT>
__device__ __forceinline__ void d_mxfp4_batch_dedup_w2_accum_impl(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int T, int count, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 8 + wave;
  if (row >= N) return;

  const int nblk = K >> 5;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const int k_u32x4 = K >> 3;
  const int tail_start = full_chunks << 5;
  const bool has_tail = (tail_start + lane) < nblk;

  const int eff_count = (count < 0) ? static_cast<int>(nt_load_u64(&desc[320])) : count;
  float y_tok[MAX_T];
#pragma unroll
  for (int t = 0; t < MAX_T; ++t) y_tok[t] = 0.0f;
  uint32_t touched = 0;

#pragma unroll 1
  for (int e = 0; e < eff_count; ++e) {
    const uint64_t meta = nt_load_u64(&desc[192 + e]);
    const uint64_t pal_rw4 = nt_load_u64(&desc[288 + e]);
    const uint32_t pal32 = static_cast<uint32_t>(pal_rw4 & 0xffffffffu);
    const int s_stride = pal32 ? (nblk >> 2) : nblk;
    const bool s_al8 = ((s_stride & 7) == 0);
    const int nt = static_cast<int>(meta & 0xffu);
    int tids[MAX_NT];
    tids[0] = static_cast<int>((meta >> 8)  & 0xffu);
    if constexpr (MAX_NT > 1) tids[1] = static_cast<int>((meta >> 16) & 0xffu);
    if constexpr (MAX_NT > 2) tids[2] = static_cast<int>((meta >> 24) & 0xffu);
    if constexpr (MAX_NT > 3) tids[3] = static_cast<int>((meta >> 32) & 0xffu);
    if constexpr (MAX_NT > 4) tids[4] = static_cast<int>((meta >> 48) & 0xffu);
    const int mid_base = static_cast<int>((meta >> 40) & 0xffu);
    const uint64_t rw01 = nt_load_u64(&desc[224 + e]);
    const uint64_t rw23 = nt_load_u64(&desc[256 + e]);
    float rws[MAX_NT];
    rws[0] = __uint_as_float(static_cast<uint32_t>(rw01 & 0xffffffffu));
    if constexpr (MAX_NT > 1) rws[1] = __uint_as_float(static_cast<uint32_t>(rw01 >> 32));
    if constexpr (MAX_NT > 2) rws[2] = __uint_as_float(static_cast<uint32_t>(rw23 & 0xffffffffu));
    if constexpr (MAX_NT > 3) rws[3] = __uint_as_float(static_cast<uint32_t>(rw23 >> 32));
    if constexpr (MAX_NT > 4) rws[4] = __uint_as_float(static_cast<uint32_t>(pal_rw4 >> 32));
    int mids[MAX_NT];
#pragma unroll
    for (int i = 0; i < MAX_NT; ++i) mids[i] = i;

    const uint8_t* wr = cache_base + nt_load_u64(&desc[128 + e]) + (size_t)row * k_half;
    const uint8_t* sr = cache_base + nt_load_u64(&desc[160 + e]) + (size_t)row * s_stride;
    const u32x4* x4 = reinterpret_cast<const u32x4*>(mid_batch_bf16 + (size_t)mid_base * K);

    float acc[MAX_NT];
#pragma unroll
    for (int i = 0; i < MAX_NT; ++i) acc[i] = 0.0f;
    if (full_chunks > 0) {
      int cur_c = 0;
      int blk = lane;
      u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
      uint8_t sb = read_scale_e8m0_chunk(sr, cur_c, lane, pal32, s_al8);
#pragma unroll 1
      for (int c = 0; c < full_chunks - 1; ++c) {
        cur_c = c + 1;
        int nblk_i = (cur_c << 5) + lane;
        u32x4 wc_n = nt_load_b128(wr + (size_t)nblk_i * 16);
        uint8_t sb_n = read_scale_e8m0_chunk(sr, cur_c, lane, pal32, s_al8);
        mxfp4_block_dot_vopd<MAX_NT>(acc, wc, sb, x4, k_u32x4, blk, nt, mids);
        blk = nblk_i;
        wc = wc_n;
        sb = sb_n;
      }
      u32x4 wc_t{0, 0, 0, 0};
      uint8_t sb_t = 0;
      if (has_tail) {
        int tblk = tail_start + lane;
        wc_t = nt_load_b128(wr + (size_t)tblk * 16);
        sb_t = read_scale_e8m0_coh(sr, tblk, pal32);
      }
      mxfp4_block_dot_vopd<MAX_NT>(acc, wc, sb, x4, k_u32x4, blk, nt, mids);
      if (has_tail) {
        mxfp4_block_dot_vopd<MAX_NT>(acc, wc_t, sb_t, x4, k_u32x4, tail_start + lane, nt, mids);
      }
    } else if (has_tail) {
      int blk = tail_start + lane;
      u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
      uint8_t sb = read_scale_e8m0_coh(sr, blk, pal32);
      mxfp4_block_dot_vopd<MAX_NT>(acc, wc, sb, x4, k_u32x4, blk, nt, mids);
    }
#pragma unroll
    for (int i = 0; i < MAX_NT; ++i) {
      if (i < nt) {
        int tk = tids[i];
        y_tok[tk] = fmaf(acc[i], rws[i], y_tok[tk]);
        touched |= (1u << tk);
      }
    }
  }
  for (int t = 0; t < T; ++t) {
    if (touched & (1u << t)) {
      float sum = wave32_sum_dpp(y_tok[t]);
      if (lane == 0) y_acc_f32[(size_t)t * N + row] += sum;
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_dedup3_w2_accum_off(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int T, int count, int N, int K) {
  d_mxfp4_batch_dedup_w2_accum_impl<3, 3>(y_acc_f32, mid_batch_bf16, cache_base, desc, T, count, N, K);
}

// Wave 21B: Batched Prefill 16-bit-Token-Index VOPD W2 + Atomic Scatter-Add for up to 32 tiny (nt=1..3) experts!
// Grid: ((N + 7) / 8, count, 1), Block: (256, 1, 1) -> 100% 40-CU saturation, ~64 VGPRs (16 W/SIMD)!
extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_pf3_w2_accum_off(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int count, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + wave;
  const int e = blockIdx.y;
  if (row >= N || e >= count) return;

  const uint64_t meta = desc[192 + e];
  const int nt = static_cast<int>(meta & 0xffu);
  int tids[3];
  tids[0] = static_cast<int>((meta >> 8)  & 0xffffu);
  tids[1] = static_cast<int>((meta >> 24) & 0xffffu);
  tids[2] = static_cast<int>((meta >> 40) & 0xffffu);
  const int mid_base = static_cast<int>((meta >> 56) & 0xffu);
  const uint64_t rw01 = desc[224 + e];
  const uint64_t rw2p = desc[256 + e];
  float rws[3];
  rws[0] = __uint_as_float(static_cast<uint32_t>(rw01 & 0xffffffffu));
  rws[1] = __uint_as_float(static_cast<uint32_t>(rw01 >> 32));
  rws[2] = __uint_as_float(static_cast<uint32_t>(rw2p & 0xffffffffu));
  const uint32_t pal32 = static_cast<uint32_t>(rw2p >> 32);

  const int nblk = K >> 5;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const int k_u32x4 = K >> 3;
  const int tail_start = full_chunks << 5;
  const bool has_tail = (tail_start + lane) < nblk;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const bool s_al8 = ((s_stride & 7) == 0);
  const uint8_t* wr = cache_base + desc[128 + e] + (size_t)row * k_half;
  const uint8_t* sr = cache_base + desc[160 + e] + (size_t)row * s_stride;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(mid_batch_bf16 + (size_t)mid_base * K);
  const int mids[3] = {0, 1, 2};

  float acc[3] = {0.0f, 0.0f, 0.0f};
  if (full_chunks > 0) {
    int cur_c = 0;
    int blk = lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = read_scale_e8m0_chunk(sr, cur_c, lane, pal32, s_al8);
#pragma unroll 1
    for (int c = 0; c < full_chunks - 1; ++c) {
      cur_c = c + 1;
      int nblk_i = (cur_c << 5) + lane;
      u32x4 wc_n = nt_load_b128(wr + (size_t)nblk_i * 16);
      uint8_t sb_n = read_scale_e8m0_chunk(sr, cur_c, lane, pal32, s_al8);
      mxfp4_block_dot_vopd<3>(acc, wc, sb, x4, k_u32x4, blk, nt, mids);
      blk = nblk_i;
      wc = wc_n;
      sb = sb_n;
    }
    u32x4 wc_t{0, 0, 0, 0};
    uint8_t sb_t = 0;
    if (has_tail) {
      int tblk = tail_start + lane;
      wc_t = nt_load_b128(wr + (size_t)tblk * 16);
      sb_t = read_scale_e8m0(sr, tblk, pal32);
    }
    mxfp4_block_dot_vopd<3>(acc, wc, sb, x4, k_u32x4, blk, nt, mids);
    if (has_tail) {
      mxfp4_block_dot_vopd<3>(acc, wc_t, sb_t, x4, k_u32x4, tail_start + lane, nt, mids);
    }
  } else if (has_tail) {
    int blk = tail_start + lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = read_scale_e8m0(sr, blk, pal32);
    mxfp4_block_dot_vopd<3>(acc, wc, sb, x4, k_u32x4, blk, nt, mids);
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    if (i < nt) {
      float sum = wave32_sum_dpp(acc[i]);
      if (lane == 0) atomicAdd(&y_acc_f32[(size_t)tids[i] * N + row], sum * rws[i]);
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_dedup4_w2_accum_off(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int T, int count, int N, int K) {
  d_mxfp4_batch_dedup_w2_accum_impl<8, 5>(y_acc_f32, mid_batch_bf16, cache_base, desc, T, count, N, K);
}

// Wave 29C: Zero-Tail 8-Lane/Row K=2304 Dedup Multi-Token W2 (for ALL K=1/2/3 spec passes + ALL 3 DSpark layers!)
// - 8 lanes/row x 9 exact chunks = 72 blocks (0% tail waste vs 75% idle tail in 32-lane kernel!)
// - 32 rows/WG -> 160 WGs = EXACT 4.00 WGs/CU, aligned uint16_t 2-bit scales, cyclic (row+e)%9 stagger, 3-op DPP!
template <int MAX_T, int MAX_NT, bool COH_SCALES = true>
__device__ __forceinline__ void d_mxfp4_batch_dedup_w2_k2304_8l_impl(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int T, int count, int N) {
  // Wave 49 (W6-L4): Hoist desc[128..320] into 1,544 B LDS once per WG (kills 24 global_load glc/expert/thread!)
  __shared__ uint64_t s_desc[193];
  const int tid = threadIdx.x;
  if (tid < 193) {
    s_desc[tid] = COH_SCALES ? nt_load_u64(&desc[128 + tid]) : desc[128 + tid];
  }
  __syncthreads();

  const int sub_lane = tid & 7; // 0..7
  const int row = blockIdx.x * 32 + (tid >> 3);
  if (row >= N) return;

  constexpr int K = 2304;
  constexpr int k_half = K >> 1;  // 1152
  constexpr int k_u32x4 = K >> 3; // 288

  const int eff_count = (count < 0) ? static_cast<int>(s_desc[192]) : count;
  float y_tok[MAX_T];
#pragma unroll
  for (int t = 0; t < MAX_T; ++t) y_tok[t] = 0.0f;
  uint32_t touched = 0;

#pragma unroll 1
  for (int e = 0; e < eff_count; ++e) {
    const uint64_t meta    = s_desc[64  + e]; // desc[192 + e]
    const uint64_t pal_rw4 = s_desc[160 + e]; // desc[288 + e]
    const uint32_t pal32 = static_cast<uint32_t>(pal_rw4 & 0xffffffffu);
    const int s_stride = pal32 ? 18 : 72;
    const int nt = static_cast<int>(meta & 0xffu);
    int tids[MAX_NT];
    tids[0] = static_cast<int>((meta >> 8)  & 0xffu);
    if constexpr (MAX_NT > 1) tids[1] = static_cast<int>((meta >> 16) & 0xffu);
    if constexpr (MAX_NT > 2) tids[2] = static_cast<int>((meta >> 24) & 0xffu);
    if constexpr (MAX_NT > 3) tids[3] = static_cast<int>((meta >> 32) & 0xffu);
    if constexpr (MAX_NT > 4) tids[4] = static_cast<int>((meta >> 48) & 0xffu);
    const int mid_base = static_cast<int>((meta >> 40) & 0xffu);
    const uint64_t rw01 = s_desc[96  + e]; // desc[224 + e]
    const uint64_t rw23 = s_desc[128 + e]; // desc[256 + e]
    float rws[MAX_NT];
    rws[0] = __uint_as_float(static_cast<uint32_t>(rw01 & 0xffffffffu));
    if constexpr (MAX_NT > 1) rws[1] = __uint_as_float(static_cast<uint32_t>(rw01 >> 32));
    if constexpr (MAX_NT > 2) rws[2] = __uint_as_float(static_cast<uint32_t>(rw23 & 0xffffffffu));
    if constexpr (MAX_NT > 3) rws[3] = __uint_as_float(static_cast<uint32_t>(rw23 >> 32));
    if constexpr (MAX_NT > 4) rws[4] = __uint_as_float(static_cast<uint32_t>(pal_rw4 >> 32));
    int mids[MAX_NT];
#pragma unroll
    for (int i = 0; i < MAX_NT; ++i) mids[i] = i;

    const uint8_t* wr = cache_base + s_desc[0  + e] + (size_t)row * k_half;  // desc[128 + e]
    const uint8_t* sr = cache_base + s_desc[32 + e] + (size_t)row * s_stride; // desc[160 + e]
    const u32x4* x4 = reinterpret_cast<const u32x4*>(mid_batch_bf16 + (size_t)mid_base * K);

    auto load_sc8 = [&](int ch) -> uint8_t {
      if (pal32 == 0u) {
        return COH_SCALES ? coh_load_u8(sr + (ch << 3) + sub_lane) : sr[(ch << 3) + sub_lane];
      }
      const uint16_t* sp16 = reinterpret_cast<const uint16_t*>(sr + (ch << 1));
      uint16_t s16 = COH_SCALES ? coh_load_u16(sp16) : *sp16;
      uint32_t code2 = (static_cast<uint32_t>(s16) >> (sub_lane << 1)) & 3u;
      return static_cast<uint8_t>(__builtin_amdgcn_perm(0u, pal32, code2));
    };

    float acc[MAX_NT];
#pragma unroll
    for (int i = 0; i < MAX_NT; ++i) acc[i] = 0.0f;

    // Wave 42: ph = 0 matches k_mxfp4_batch_w2_k2304_8l_t1 bit-for-bit ([4,4,4,4,4,4,4,4] LPDDR5X channels + Guardrail #43!)
    int cur_c = 0;
    int blk = sub_lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = load_sc8(0);
#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
      cur_c++;
      if (cur_c == 9) cur_c = 0;
      int nblk_i = (cur_c << 3) + sub_lane;
      u32x4 wc_n = nt_load_b128(wr + (size_t)nblk_i * 16);
      uint8_t sb_n = load_sc8(cur_c);
      mxfp4_block_dot_vopd<MAX_NT>(acc, wc, sb, x4, k_u32x4, blk, nt, mids);
      blk = nblk_i;
      wc = wc_n;
      sb = sb_n;
    }
    mxfp4_block_dot_vopd<MAX_NT>(acc, wc, sb, x4, k_u32x4, blk, nt, mids);

#pragma unroll
    for (int i = 0; i < MAX_NT; ++i) {
      if (i < nt) {
        int tk = tids[i];
        y_tok[tk] = fmaf(acc[i], rws[i], y_tok[tk]);
        touched |= (1u << tk);
      }
    }
  }
  for (int t = 0; t < T; ++t) {
    if (touched & (1u << t)) {
      float v = y_tok[t];
      asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
      asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
      asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
      if (sub_lane == 0) y_acc_f32[(size_t)t * N + row] += v;
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_dedup3_w2_k2304_8l_off(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int T, int count, int N) {
  d_mxfp4_batch_dedup_w2_k2304_8l_impl<3, 3>(y_acc_f32, mid_batch_bf16, cache_base, desc, T, count, N);
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_dedup4_w2_k2304_8l_off(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int T, int count, int N) {
  d_mxfp4_batch_dedup_w2_k2304_8l_impl<8, 5, true>(y_acc_f32, mid_batch_bf16, cache_base, desc, T, count, N);
}

// Wave 49 (W6-L4): Immutable-slab fast path for DSpark (LDS-hoisted desc + cached scales!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_batch_dedup4_w2_k2304_8l_slab(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_batch_bf16,
    const uint8_t* __restrict__ cache_base,
    const uint64_t* __restrict__ desc,
    int T, int count, int N) {
  d_mxfp4_batch_dedup_w2_k2304_8l_impl<8, 5, false>(y_acc_f32, mid_batch_bf16, cache_base, desc, T, count, N);
}

// Zero-Sync GPU-Direct DSpark Dedup-5 Descriptor Builder (<1 us, 768 B LDS, 0 scratch!)
// Wave 17D: Packs ALL B=5 tokens sharing an expert into ONE descriptor (eliminates double-read of 17.1 MiB experts!)
extern "C" __global__ __launch_bounds__(32, 1)
void k_dspark_build_dedup4_desc(
    uint64_t* __restrict__ ddesc,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const uint64_t* __restrict__ slab_meta,
    int dl, int B, int top_k, int n_exp) {
  __shared__ int s_ue[16];
  __shared__ int s_uc[16];
  __shared__ int s_ut[16][5];
  __shared__ float s_uw[16][5];
  if (threadIdx.x != 0) return;

  int nu = 0;
  for (int t = 0; t < B; ++t) {
    for (int k = 0; k < top_k; ++k) {
      int e = topk_idx[t * top_k + k];
      float w = topk_w[t * top_k + k];
      int f = -1;
      for (int u = 0; u < nu; ++u) {
        if (s_ue[u] == e) { f = u; break; }
      }
      if (f < 0 && nu < 16) {
        f = nu++;
        s_ue[f] = e;
        s_uc[f] = 0;
      }
      if (f >= 0) {
        int idx = s_uc[f];
        if (idx < 5) {
          s_ut[f][idx] = t;
          s_uw[f][idx] = w;
          s_uc[f] = idx + 1;
        }
      }
    }
  }
  int dcount = 0;
  int dmid_next = 0;
  for (int u = 0; u < nu; ++u) {
    const uint64_t* m = slab_meta + (size_t)(dl * n_exp + s_ue[u]) * 8;
    int nt = s_uc[u];
    for (int off = 0; off < nt; off += 5) {
      int chunk = (nt - off < 5) ? (nt - off) : 5;
      int di = dcount++;
      ddesc[0   + di] = m[0];
      ddesc[32  + di] = m[1];
      ddesc[64  + di] = m[2];
      ddesc[96  + di] = m[3];
      ddesc[128 + di] = m[4];
      ddesc[160 + di] = m[5];
      uint64_t meta = static_cast<uint64_t>(chunk) | (static_cast<uint64_t>(dmid_next) << 40);
      uint32_t rwb0 = 0u, rwb1 = 0u, rwb2 = 0u, rwb3 = 0u, rwb4 = 0u;
      if (chunk > 0) { meta |= (static_cast<uint64_t>(s_ut[u][off + 0] & 0xff) << 8);  rwb0 = __float_as_uint(s_uw[u][off + 0]); }
      if (chunk > 1) { meta |= (static_cast<uint64_t>(s_ut[u][off + 1] & 0xff) << 16); rwb1 = __float_as_uint(s_uw[u][off + 1]); }
      if (chunk > 2) { meta |= (static_cast<uint64_t>(s_ut[u][off + 2] & 0xff) << 24); rwb2 = __float_as_uint(s_uw[u][off + 2]); }
      if (chunk > 3) { meta |= (static_cast<uint64_t>(s_ut[u][off + 3] & 0xff) << 32); rwb3 = __float_as_uint(s_uw[u][off + 3]); }
      if (chunk > 4) { meta |= (static_cast<uint64_t>(s_ut[u][off + 4] & 0xff) << 48); rwb4 = __float_as_uint(s_uw[u][off + 4]); }
      ddesc[192 + di] = meta;
      ddesc[224 + di] = static_cast<uint64_t>(rwb0) | (static_cast<uint64_t>(rwb1) << 32);
      ddesc[256 + di] = static_cast<uint64_t>(rwb2) | (static_cast<uint64_t>(rwb3) << 32);
      ddesc[288 + di] = (m[6] & 0xffffffffULL) | (static_cast<uint64_t>(rwb4) << 32);
      dmid_next += chunk;
    }
  }
  ddesc[320] = static_cast<uint64_t>(dcount);
}

// Single-Pass Multi-Token W2 Scatter-Accumulate (NT=2..8 tokens sharing 1 hot expert!)
// Reads W2 ONCE from DRAM instead of NT times -> 2x-6x less DRAM traffic on hot experts!
template <int NT>
__device__ __forceinline__ void d_mxfp4_w2_scatter_impl(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int N, int K, uint32_t pal32,
    int t0, int t1, int t2, int t3, int t4, int t5, int t6, int t7,
    float w0, float w1, float w2, float w3, float w4, float w5, float w6, float w7) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + wave;
  if (row >= N) return;

  const int nblk = K >> 5;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const uint8_t* wr = w_code + (size_t)row * k_half;
  const uint8_t* sr = w_scale + (size_t)row * s_stride;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(mid_bf16);
  const int k_u32x4 = K >> 3;

  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  if (full_chunks > 0) {
    int phase = row & 3;
    if (phase >= full_chunks) phase = 0;
    auto cidx = [&](int c) -> int {
      int v = c + phase;
      return v >= full_chunks ? (v - full_chunks) : v;
    };
    int blk = (cidx(0) << 5) + lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = read_scale_e8m0(sr, blk, pal32);
#pragma unroll 1
    for (int c = 0; c < full_chunks - 1; ++c) {
      int nblk_i = (cidx(c + 1) << 5) + lane;
      u32x4 wc_n = nt_load_b128(wr + (size_t)nblk_i * 16);
      uint8_t sb_n = read_scale_e8m0(sr, nblk_i, pal32);
      mxfp4_block_dot<NT>(acc, wc, sb, x4, k_u32x4, blk);
      blk = nblk_i;
      wc = wc_n;
      sb = sb_n;
    }
    mxfp4_block_dot<NT>(acc, wc, sb, x4, k_u32x4, blk);
  }
  const int tail_start = full_chunks << 5;
  if (tail_start + lane < nblk) {
    int blk = tail_start + lane;
    u32x4 wc = nt_load_b128(wr + (size_t)blk * 16);
    uint8_t sb = read_scale_e8m0(sr, blk, pal32);
    mxfp4_block_dot<NT>(acc, wc, sb, x4, k_u32x4, blk);
  }

  const int tids[8] = {t0, t1, t2, t3, t4, t5, t6, t7};
  const float rws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float sum = wave32_sum_dpp(acc[t]) * rws[t];
    if (lane == 0) {
      y_acc_f32[(size_t)tids[t] * N + row] += sum;
    }
  }
}

#define DEF_MXFP4_W2_SCATTER(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_mxfp4_w2_scatter_##NT_VAL( \
    float* __restrict__ y_acc_f32, const uint16_t* __restrict__ mid_bf16, \
    const uint8_t* __restrict__ w_code, const uint8_t* __restrict__ w_scale, \
    int N, int K, uint32_t pal32, \
    int t0, int t1, int t2, int t3, int t4, int t5, int t6, int t7, \
    float w0, float w1, float w2, float w3, float w4, float w5, float w6, float w7) { \
  d_mxfp4_w2_scatter_impl<NT_VAL>(y_acc_f32, mid_bf16, w_code, w_scale, N, K, pal32, \
                                  t0, t1, t2, t3, t4, t5, t6, t7, \
                                  w0, w1, w2, w3, w4, w5, w6, w7); \
}
DEF_MXFP4_W2_SCATTER(2)
DEF_MXFP4_W2_SCATTER(3)
DEF_MXFP4_W2_SCATTER(4)
DEF_MXFP4_W2_SCATTER(5)
DEF_MXFP4_W2_SCATTER(6)
DEF_MXFP4_W2_SCATTER(7)
DEF_MXFP4_W2_SCATTER(8)
#undef DEF_MXFP4_W2_SCATTER

// ---------------------------------------------------------------------------
// Zero-LDS Branchless Fused MXFP4 Gate + Up + SwiGLU (T=1..8)
// ---------------------------------------------------------------------------
template <int NT>
__global__ __launch_bounds__(256, 4)
void k_mxfp4_gate_up_swiglu(
    uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w1_code,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_code,
    const uint8_t* __restrict__ w3_scale,
    const float* __restrict__ route_w,
    int N, int K, float lim) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + wave;
  if (row >= N) return;

  const int nblk = K >> 5;
  const int full_chunks = nblk >> 5;
  const int k_half = K >> 1;
  const uint8_t* w1r = w1_code + (size_t)row * k_half;
  const uint8_t* s1r = w1_scale + (size_t)row * nblk;
  const uint8_t* w3r = w3_code + (size_t)row * k_half;
  const uint8_t* s3r = w3_scale + (size_t)row * nblk;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  const int k_u32x4 = K >> 3;

  float g_acc[NT], u_acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

  const int phase = (row & 3) % full_chunks;
  auto cidx = [&](int c) -> int {
    int v = c + phase;
    return v >= full_chunks ? (v - full_chunks) : v;
  };

  int blk = (cidx(0) << 5) + lane;
  u32x4 c1 = nt_load_b128(w1r + (size_t)blk * 16);
  uint8_t sb1 = s1r[blk];
  u32x4 c3 = nt_load_b128(w3r + (size_t)blk * 16);
  uint8_t sb3 = s3r[blk];

#pragma unroll 1
  for (int c = 0; c < full_chunks - 1; ++c) {
    int nblk_i = (cidx(c + 1) << 5) + lane;
    u32x4 c1_n = nt_load_b128(w1r + (size_t)nblk_i * 16);
    uint8_t sb1_n = s1r[nblk_i];
    u32x4 c3_n = nt_load_b128(w3r + (size_t)nblk_i * 16);
    uint8_t sb3_n = s3r[nblk_i];

    mxfp4_block_dot<NT>(g_acc, c1, sb1, x4, k_u32x4, blk);
    mxfp4_block_dot<NT>(u_acc, c3, sb3, x4, k_u32x4, blk);

    blk = nblk_i;
    c1 = c1_n; sb1 = sb1_n;
    c3 = c3_n; sb3 = sb3_n;
  }
  mxfp4_block_dot<NT>(g_acc, c1, sb1, x4, k_u32x4, blk);
  mxfp4_block_dot<NT>(u_acc, c3, sb3, x4, k_u32x4, blk);

#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float g = wave32_sum_dpp(g_acc[t]);
    float u = wave32_sum_dpp(u_acc[t]);
    if (lane == 0) {
      if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
      }
      float e = exp2f(-g * 1.4426950408889634f);
      float d = 1.0f + e;
      float r = __builtin_amdgcn_rcpf(d);
      r = r * fmaf(-d, r, 2.0f);
      float val = (g * r) * u;
      if (route_w) val *= route_w[t];
      mid_bf16[(size_t)t * N + row] = f32_to_bf16_rne(val);
    }
  }
}

// ---------------------------------------------------------------------------
// High-Throughput Prefill MXFP4 WMMA GEMM:
// - Tile BM=128, BN=64, BK=64 (2 MXFP4 blocks of 32 along K -> 16 WMMAs/wave/barrier!)
// - 8 waves/WG (256 threads): 4 (M) x 2 (N) wave grid; each wave computes 2x2 WMMA tiles (32x32)
//   -> acc[2][2] = ONLY 32 VGPRs! Target <= 96 VGPRs -> 2 WGs/CU (16 waves/CU = 4 waves/SIMD)!
// - ZERO LDS lut[256], ZERO t_acc, ZERO post-WMMA fmaf!
//   Exact E8M0 scale baked directly into 4 v_perm_b32 table words ONCE per thread for all 16 weights!
// - LDS: sA[128][68] (17,408 B) + sB[64][68] (8,704 B) = 26,112 B (<= 32 KiB -> 2 WGs/CU!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ f32x8 wmma_bf16_safe(bf16x16 a, bf16x16 b, f32x8 c) {
  f32x8 r = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
  asm volatile("" : "+v"(r));
  return r;
}

// Wave 39 (Lane 2): 2x v_perm_b32 make_e2m1_scaled_tables_v2 (18 -> 10 VALU/blk, 64,256/64,256 bit-exact!)
__device__ __forceinline__ void make_e2m1_scaled_tables(
    uint8_t s_reg, uint32_t& h_lo, uint32_t& h_hi, uint32_t& l_lo, uint32_t& l_hi) {
  uint32_t s = static_cast<uint32_t>(s_reg);
  uint32_t nz = (s >= 2u) ? 0xffffffffu : 0u;
  uint32_t h1 = (s - 1u) >> 1;
  uint32_t h2 = s >> 1;
  uint32_t h4 = (s + 1u) >> 1;
  uint32_t h6 = (s + 2u) >> 1;
  h_lo = __builtin_amdgcn_perm(h2, h1, 0x0404000cu) & nz; // byte0=0x00 (sel 0x0c), byte1=h1, byte2,3=h2!
  h_hi = __builtin_amdgcn_perm(h6, h4, 0x04040000u) & nz; // byte0,1=h4, byte2,3=h6!
  bool odd = (s & 1u) != 0u;
  l_lo = (odd ? 0xc0800000u : 0x40008000u) & nz;
  l_hi = (odd ? 0xc0804000u : 0x4000c080u) & nz;
}

__device__ __forceinline__ void unpack_e2m1_8_scaled(
    uint32_t w, uint32_t h_lo, uint32_t h_hi, uint32_t l_lo, uint32_t l_hi,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  uint32_t ev = w & 0x0f0f0f0fu;
  uint32_t od = (w >> 4) & 0x0f0f0f0fu;
  uint32_t n03 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
  uint32_t n47 = __builtin_amdgcn_perm(od, ev, 0x07030602u);

  uint32_t m03 = n03 & 0x07070707u;
  uint32_t hi03 = __builtin_amdgcn_perm(h_hi, h_lo, m03) | ((n03 & 0x08080808u) << 4);
  uint32_t lo03 = __builtin_amdgcn_perm(l_hi, l_lo, m03);
  p0 = __builtin_amdgcn_perm(hi03, lo03, 0x05010400u);
  p1 = __builtin_amdgcn_perm(hi03, lo03, 0x07030602u);

  uint32_t m47 = n47 & 0x07070707u;
  uint32_t hi47 = __builtin_amdgcn_perm(h_hi, h_lo, m47) | ((n47 & 0x08080808u) << 4);
  uint32_t lo47 = __builtin_amdgcn_perm(l_hi, l_lo, m47);
  p2 = __builtin_amdgcn_perm(hi47, lo47, 0x05010400u);
  p3 = __builtin_amdgcn_perm(hi47, lo47, 0x07030602u);
}

// ---------------------------------------------------------------------------
// Wave 12B: BK=64 Coalesced 0-Bank-Conflict RDNA 3.5 Prefill MXFP4 WMMA GEMM!
// - Tile BM=128, BN=256, BK=64, Block=256 (8 waves/WG: 2x4 -> 4x4 WMMA/wave = 64 WMMAs/barrier!)
// - A: 8 threads/row x 16B = 128B full burst (ONLY 4 rows/wave vs 16 -> 4x fewer TLB misses!)
// - B: 2 threads/row x 16B =  32B contiguous (2x less cache-line waste, 2x fewer rows/wave!)
// - 54 KiB 0-conflict LDS: sA[128][72] + sB[256][72], 2-stage prefetch behind 64 WMMAs!
// ---------------------------------------------------------------------------
template <bool OUT_BF16, bool ACCUM>
__global__ __launch_bounds__(256, 1)
void k_mxfp4_wmma_gemm(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int M, int N, int K, uint32_t pal32) {
  __shared__ __align__(16) uint16_t sA[128][72];
  __shared__ __align__(16) uint16_t sB[256][72];

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int wm = (wave >> 2) * 64;
  const int wn = (wave & 3) * 64;
  const int lane16 = lane & 15;

  int bx = blockIdx.x;
  int by = blockIdx.y;
  int gx = gridDim.x;
  int gy = gridDim.y;
  int yg_base = by & ~1;
  if (gx > 4 && (yg_base + 2) <= gy) {
    int lin = (by & 1) * gx + bx;
    bx = lin >> 1;
    by = yg_base | (lin & 1);
  }

  const int m0 = by * 128;
  const int n0 = bx * 256;
  const int nblk = K >> 5;
  const int nblk2 = nblk >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half = K >> 1;

  // A: 8 threads/row x 16B = 128B full burst, 4 passes of 32 rows (ONLY 4 rows/wave!)
  const int ar_base = tid >> 3;
  const int ac = tid & 7;
  const uint16_t* a_ptr[4];
  bool a_ok[4];
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    int gm = m0 + rp * 32 + ar_base;
    a_ok[rp] = (gm < M);
    a_ptr[rp] = x_bf16 + (size_t)min(gm, M - 1) * K + ac * 8;
  }

  // B: 2 threads/row x 16B = 32B contiguous per row, 2 passes of 128 rows!
  const int br_base = tid >> 1;
  const int bh = tid & 1; // 0 or 1 (which 32-elem MXFP4 block inside BK=64)
  const uint8_t* b_ptr[2];
  const uint8_t* s_ptr[2];
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    int gn = min(n0 + rp * 128 + br_base, N - 1);
    b_ptr[rp] = w_code  + (size_t)gn * k_half + bh * 16;
    s_ptr[rp] = w_scale + (size_t)gn * s_stride;
  }

  f32x8 acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  // Wave 32B: GL2-lockstep kb_phase (drop by*11 so all GROUP_M tiles hit the exact same weight K-block in GL2/MALL!)
  const int kb_phase = (nblk2 > 1) ? ((bx * 5) & 7) : 0;
  const int phase0 = (kb_phase < nblk2) ? kb_phase : 0;
  auto kb_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= nblk2 ? (v - nblk2) : v;
  };

  u32x4 a_reg[4], b_reg[2];
  uint8_t s_reg[2];
  {
    const int k0 = kb_at(0);
    const size_t ak_off = (size_t)k0 * 64;
    const size_t bk_off = (size_t)k0 * 32;
    const int sk_blk = k0 * 2 + bh;
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + ak_off);
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + bk_off);
      s_reg[rp] = read_scale_e8m0(s_ptr[rp], sk_blk, pal32);
    }
  }

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      *reinterpret_cast<u32x4*>(&sA[rp * 32 + ar_base][ac * 8]) = a_ok[rp] ? a_reg[rp] : z;
    }
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      uint32_t h_lo, h_hi, l_lo, l_hi;
      make_e2m1_scaled_tables(s_reg[rp], h_lo, h_hi, l_lo, l_hi);
      u32x4* dstB = reinterpret_cast<u32x4*>(&sB[rp * 128 + br_base][bh * 32]);
      uint32_t p0, p1, p2, p3;
      unpack_e2m1_8_scaled(b_reg[rp][0], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[0] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[rp][1], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[1] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[rp][2], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[2] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[rp][3], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[3] = u32x4{p0, p1, p2, p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const size_t ak_off = (size_t)nk * 64;
      const size_t bk_off = (size_t)nk * 32;
      const int sk_blk = nk * 2 + bh;
#pragma unroll
      for (int rp = 0; rp < 4; ++rp) a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + ak_off);
#pragma unroll
      for (int rp = 0; rp < 2; ++rp) {
        b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + bk_off);
        s_reg[rp] = read_scale_e8m0(s_ptr[rp], sk_blk, pal32);
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    struct FragPack { u32x4 lo, hi; };
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      // Wave 23A: Load all 4 A-frags ONCE + ping-pong fb_c/fb_n (16 ds_load vs 24, ZERO lgkmcnt(0) stalls!)
      const u32x4* ap0 = reinterpret_cast<const u32x4*>(&sA[wm + 0  + lane16][kk]);
      const u32x4* ap1 = reinterpret_cast<const u32x4*>(&sA[wm + 16 + lane16][kk]);
      const u32x4* ap2 = reinterpret_cast<const u32x4*>(&sA[wm + 32 + lane16][kk]);
      const u32x4* ap3 = reinterpret_cast<const u32x4*>(&sA[wm + 48 + lane16][kk]);
      const u32x4* bp0 = reinterpret_cast<const u32x4*>(&sB[wn + 0  + lane16][kk]);
      const u32x4* bp1 = reinterpret_cast<const u32x4*>(&sB[wn + 16 + lane16][kk]);
      bf16x16 fa0 = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
      bf16x16 fa1 = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
      bf16x16 fa2 = __builtin_bit_cast(bf16x16, FragPack{ap2[0], ap2[1]});
      bf16x16 fa3 = __builtin_bit_cast(bf16x16, FragPack{ap3[0], ap3[1]});
      bf16x16 fb_c = __builtin_bit_cast(bf16x16, FragPack{bp0[0], bp0[1]});
      bf16x16 fb_n = __builtin_bit_cast(bf16x16, FragPack{bp1[0], bp1[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc[0][0] = wmma_bf16_safe(fa0, fb_c, acc[0][0]);
      acc[1][0] = wmma_bf16_safe(fa1, fb_c, acc[1][0]);
      acc[2][0] = wmma_bf16_safe(fa2, fb_c, acc[2][0]);
      acc[3][0] = wmma_bf16_safe(fa3, fb_c, acc[3][0]);
      const u32x4* bp2 = reinterpret_cast<const u32x4*>(&sB[wn + 32 + lane16][kk]);
      fb_c = __builtin_bit_cast(bf16x16, FragPack{bp2[0], bp2[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc[0][1] = wmma_bf16_safe(fa0, fb_n, acc[0][1]);
      acc[1][1] = wmma_bf16_safe(fa1, fb_n, acc[1][1]);
      acc[2][1] = wmma_bf16_safe(fa2, fb_n, acc[2][1]);
      acc[3][1] = wmma_bf16_safe(fa3, fb_n, acc[3][1]);
      const u32x4* bp3 = reinterpret_cast<const u32x4*>(&sB[wn + 48 + lane16][kk]);
      fb_n = __builtin_bit_cast(bf16x16, FragPack{bp3[0], bp3[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc[0][2] = wmma_bf16_safe(fa0, fb_c, acc[0][2]);
      acc[1][2] = wmma_bf16_safe(fa1, fb_c, acc[1][2]);
      acc[2][2] = wmma_bf16_safe(fa2, fb_c, acc[2][2]);
      acc[3][2] = wmma_bf16_safe(fa3, fb_c, acc[3][2]);
      __builtin_amdgcn_sched_barrier(0);
      acc[0][3] = wmma_bf16_safe(fa0, fb_n, acc[0][3]);
      acc[1][3] = wmma_bf16_safe(fa1, fb_n, acc[1][3]);
      acc[2][3] = wmma_bf16_safe(fa2, fb_n, acc[2][3]);
      acc[3][3] = wmma_bf16_safe(fa3, fb_n, acc[3][3]);
      __builtin_amdgcn_sched_barrier(0);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  const int l_half_out = lane >> 4;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      int gn = n0 + wn + ni * 16 + lane16;
      if (gn >= N) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        int gm = m0 + wm + mi * 16 + (e * 2 + l_half_out);
        if (gm >= M) continue;
        float val = acc[mi][ni][e];
        size_t idx = (size_t)gm * N + gn;
        if constexpr (OUT_BF16) {
          auto* yp = reinterpret_cast<uint16_t*>(y_out);
          if constexpr (ACCUM) {
            float prev = __uint_as_float(static_cast<uint32_t>(yp[idx]) << 16);
            yp[idx] = f32_to_bf16_rne(prev + val);
          } else {
            yp[idx] = f32_to_bf16_rne(val);
          }
        } else {
          auto* yp = reinterpret_cast<float*>(y_out);
          if constexpr (ACCUM) yp[idx] += val;
          else yp[idx] = val;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Prefill Overdrive v2: 40-CU-Saturating 2-Launch Fused MoE WMMA Kernels!
// 1) Fused Indirect-Gather + W1 + W3 + SwiGLU + Block-32 FP8 ActQuant (TILE_N=32!)
//    - Eliminates k_gather_rows_bf16, p_xgath, p_g, p_u, AND k_swiglu_actquant_bf16!
//    - Grid.x = 2304/32 = 72 WGs (100% all 40 CUs saturated even at small nt!)
//    - <= 76 VGPRs (16w/SIMD!), 6-8 KiB LDS, 0 spills, 0 scratch!
// 2) Fused Tiled W2 + Weighted Scatter-Add (TILE_N=128, TILE_M=32/64!)
//    - Grid.x = 5120/128 = 40 WGs (100% all 40 CUs saturated vs 20 WGs before!)
//    - <= 88 VGPRs (16w/SIMD vs 183 VGPRs before!), 10-12 KiB LDS, 0 spills!
// ---------------------------------------------------------------------------
template <int TILE_M, int BLOCK_THREADS>
__device__ __forceinline__ void mxfp4_wmma_gather_w1w3_swiglu_aq_impl(
    uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w1_code,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_code,
    const uint8_t* __restrict__ w3_scale,
    const int32_t* __restrict__ row_idxs,
    int M, int N, int K, float lim, uint32_t pal32) {
  __shared__ union {
    struct {
      __align__(16) uint16_t a[TILE_M][40];
      __align__(16) uint16_t b1[32][40];
      __align__(16) uint16_t b3[32][40];
    } mm;
    float swi[TILE_M][32];
  } smem;

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;

  const int m0 = blockIdx.y * TILE_M;
  const int n0 = blockIdx.x * 32;
  const int wm = (wave >> 1) * 16; // 0,16 (TILE_M=32) or 0,16,32,48 (TILE_M=64)
  const int wn = (wave & 1) * 16;  // 0 or 16

  f32x8 acc_g = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
  f32x8 acc_u = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  const int nblk = K >> 5;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half = K >> 1;

  // Indirect-gather A setup: each thread loads 1 u32x4 (8 BF16s) per K-block!
  const int ar = tid >> 2;
  const int ac = tid & 3;
  const int agm = m0 + ar;
  const bool a_valid = (agm < M);
  const int src_row = a_valid ? row_idxs[agm] : 0;
  const uint16_t* a_row_ptr = x_bf16 + (size_t)src_row * K + ac * 8;

  // Parallel W1 + W3 unpack setup across all BLOCK_THREADS:
  // BLOCK_THREADS=128 -> 2 threads/row (8B = 16 weights/thread)
  // BLOCK_THREADS=256 -> 4 threads/row (4B =  8 weights/thread)
  constexpr int kHalfT = BLOCK_THREADS >> 1;
  constexpr int kTpr   = kHalfT >> 5; // 2 (for 128) or 4 (for 256)
  const int is_w3 = (tid >= kHalfT) ? 1 : 0;
  const int local_t = tid & (kHalfT - 1);
  const int br = local_t / kTpr; // 0..31
  const int bp = local_t & (kTpr - 1);
  const int bgn = min(n0 + br, N - 1);
  const uint8_t* b_code_row  = (is_w3 ? w3_code  : w1_code)  + (size_t)bgn * k_half;
  const uint8_t* b_scale_row = (is_w3 ? w3_scale : w1_scale) + (size_t)bgn * s_stride;

  // Prefetch kb = 0 (Wave 31B: NT loads on w_code since grid.y==1 -> zero weight reuse across M, preserves GL2/MALL!)
  u32x4 a_reg = *reinterpret_cast<const u32x4*>(a_row_ptr);
  uint32_t b_w0 = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(b_code_row + (size_t)bp * (16 / kTpr)));
  uint32_t b_w1 = (kTpr == 2) ? __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(b_code_row + (size_t)bp * 8 + 4)) : 0u;
  uint8_t s_reg = read_scale_e8m0(b_scale_row, 0, pal32);

  struct FragPack { u32x4 lo, hi; };

#pragma unroll 1
  for (int kb = 0; kb < nblk; ++kb) {
    // Store A into LDS
    *reinterpret_cast<u32x4*>(&smem.mm.a[ar][ac * 8]) = a_valid ? a_reg : u32x4{0, 0, 0, 0};

    // Unpack W1 (tid < kHalfT) & W3 (tid >= kHalfT) in parallel into LDS
    {
      uint32_t h_lo, h_hi, l_lo, l_hi;
      make_e2m1_scaled_tables(s_reg, h_lo, h_hi, l_lo, l_hi);
      uint32_t p0, p1, p2, p3;
      uint16_t* b_dst_row = is_w3 ? smem.mm.b3[br] : smem.mm.b1[br];
      if constexpr (kTpr == 2) {
        u32x4* dstB = reinterpret_cast<u32x4*>(&b_dst_row[bp * 16]);
        unpack_e2m1_8_scaled(b_w0, h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
        dstB[0] = u32x4{p0, p1, p2, p3};
        unpack_e2m1_8_scaled(b_w1, h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
        dstB[1] = u32x4{p0, p1, p2, p3};
      } else {
        unpack_e2m1_8_scaled(b_w0, h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
        *reinterpret_cast<u32x4*>(&b_dst_row[bp * 8]) = u32x4{p0, p1, p2, p3};
      }
    }

    // Issue global prefetch for kb + 1 BEFORE barrier/WMMA!
    int nkb = min(kb + 1, nblk - 1);
    a_reg = *reinterpret_cast<const u32x4*>(a_row_ptr + (size_t)nkb * 32);
    const uint8_t* bc_next = b_code_row + (size_t)nkb * 16;
    b_w0 = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(bc_next + (size_t)bp * (16 / kTpr)));
    if constexpr (kTpr == 2) {
      b_w1 = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(bc_next + (size_t)bp * 8 + 4));
    }
    s_reg = read_scale_e8m0(b_scale_row, nkb, pal32);

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    // 2 K-steps x (W1 + W3) WMMA sharing the SAME A-fragment!
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int kk = ks * 16;
      const u32x4* ap = reinterpret_cast<const u32x4*>(&smem.mm.a[wm + lane16][kk]);
      const u32x4* b1p = reinterpret_cast<const u32x4*>(&smem.mm.b1[wn + lane16][kk]);
      const u32x4* b3p = reinterpret_cast<const u32x4*>(&smem.mm.b3[wn + lane16][kk]);
      bf16x16 fa  = __builtin_bit_cast(bf16x16, FragPack{ap[0], ap[1]});
      bf16x16 fb1 = __builtin_bit_cast(bf16x16, FragPack{b1p[0], b1p[1]});
      bf16x16 fb3 = __builtin_bit_cast(bf16x16, FragPack{b3p[0], b3p[1]});
      acc_g = wmma_bf16_safe(fa, fb1, acc_g);
      acc_u = wmma_bf16_safe(fa, fb3, acc_u);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  // Fused SwiGLU -> BF16 -> LDS smem.swi[TILE_M][32]
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float g = acc_g[e];
    float u = acc_u[e];
    if (lim > 0.0f) {
      g = fminf(g, lim);
      u = fminf(fmaxf(u, -lim), lim);
    }
    float ex = exp2f(-g * 1.4426950408889634f);
    float d = 1.0f + ex;
    float r = __builtin_amdgcn_rcpf(d);
    r = r * fmaf(-d, r, 2.0f);
    uint16_t vb = f32_to_bf16_rne((g * r) * u);
    smem.swi[wm + e * 2 + l_half][wn + lane16] = __uint_as_float(static_cast<uint32_t>(vb) << 16);
  }
  __syncthreads();

  // Exact Block-32 FP8 Activation Quantization (1 Wave32 per row, 100% coalesced store!)
  constexpr int kNumWaves = BLOCK_THREADS >> 5;
  const int gn = n0 + lane;
  if (gn < N) {
    for (int r = wave; r < TILE_M; r += kNumWaves) {
      int gm = m0 + r;
      if (gm < M) {
        float vf = smem.swi[r][lane];
        float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
        float s, inv_s;
        ue8m0_scale_inv_e4m3(amax, s, inv_s);
        float q = round_e4m3_f32_mx(vf * inv_s) * s;
        mid_bf16[(size_t)gm * N + gn] = f32_to_bf16_rne(q);
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 4)
void k_mxfp4_wmma_gather_w1w3_swiglu_aq_32(
    uint16_t* __restrict__ mid_bf16, const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w1_code, const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_code, const uint8_t* __restrict__ w3_scale,
    const int32_t* __restrict__ row_idxs, int M, int N, int K, float lim, uint32_t pal32) {
  mxfp4_wmma_gather_w1w3_swiglu_aq_impl<32, 128>(
      mid_bf16, x_bf16, w1_code, w1_scale, w3_code, w3_scale, row_idxs, M, N, K, lim, pal32);
}

// Wave 12B: High-AI 64x64 BK=64 Fused Indirect-Gather + W1 + W3 + SwiGLU + Block-32 FP8 AQ!
// - Grid.x = 2304/64 = 36, Grid.y = ceil(nt/64) = 1..4 -> 36..144 WGs (100% 40-CU saturation!)
// - 27 KiB 0-bank-conflict LDS (sA[64][72]+sB1[64][72]+sB3[64][72]) -> 2 WGs/CU (16 waves/CU!)
// - 8 threads/row on A (128B full burst, 4 rows/wave!) + 2 threads/row on W1/W3 (32B contiguous!)
// - 16 WMMAs/wave/barrier (2x A reuse vs 32x32!), eliminates gather + W1 + W3 + swiglu launches!
extern "C" __global__ __launch_bounds__(256, 2)
void k_mxfp4_wmma_gather_w1w3_swiglu_aq_64(
    uint16_t* __restrict__ mid_bf16, const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w1_code, const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_code, const uint8_t* __restrict__ w3_scale,
    const int32_t* __restrict__ row_idxs, int M, int N, int K, float lim, uint32_t pal32) {
  __shared__ union {
    struct {
      __align__(16) uint16_t a[64][72];
      __align__(16) uint16_t b1[64][72];
      __align__(16) uint16_t b3[64][72];
    } mm;
    float swi[64][64];
  } smem;

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;

  // Wave 31B: Support direct contiguous MALL-hot p_xgath (M < 0) + 2xM swizzle + cyclic kb_phase stagger!
  const bool direct_x = (M < 0);
  const int M_abs = direct_x ? -M : M;
  int bx = blockIdx.x;
  int by = blockIdx.y;
  int gx = gridDim.x;
  int gy = gridDim.y;
  int yg_base = by & ~1;
  if (gx > 4 && (yg_base + 2) <= gy) {
    int lin = (by & 1) * gx + bx;
    bx = lin >> 1;
    by = yg_base | (lin & 1);
  }
  const int m0 = by * 64;
  const int n0 = bx * 64;
  const int wm = (wave >> 1) * 16; // 0, 16, 32, 48 (4 M-waves)
  const int wn = (wave & 1) * 32;  // 0, 32 (2 N-waves, each owns 2x16 = 32 N cols!)

  f32x8 acc_g[2] = {f32x8{0, 0, 0, 0, 0, 0, 0, 0}, f32x8{0, 0, 0, 0, 0, 0, 0, 0}};
  f32x8 acc_u[2] = {f32x8{0, 0, 0, 0, 0, 0, 0, 0}, f32x8{0, 0, 0, 0, 0, 0, 0, 0}};

  const int nblk = K >> 5;
  const int nblk2 = nblk >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half = K >> 1;

  // A: 8 threads/row x 16B = 128B full burst, 2 passes of 32 rows (direct MALL-hot p_xgath or indirect gather!)
  const int ar_base = tid >> 3;
  const int ac = tid & 7;
  const uint16_t* a_ptr[2];
  bool a_ok[2];
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    int gm = m0 + rp * 32 + ar_base;
    a_ok[rp] = (gm < M_abs);
    int src_r = a_ok[rp] ? (direct_x ? gm : row_idxs[gm]) : 0;
    a_ptr[rp] = x_bf16 + (size_t)src_r * K + ac * 8;
  }

  // W1 (tid < 128) & W3 (tid >= 128): 128 threads for 64 rows -> 2 threads/row x 16B = 32B contiguous!
  const int is_w3 = (tid >= 128) ? 1 : 0;
  const int local_t = tid & 127;
  const int br = local_t >> 1; // 0..63
  const int bh = local_t & 1;  // 0 or 1
  const int bgn = min(n0 + br, N - 1);
  const uint8_t* b_code_row  = (is_w3 ? w3_code  : w1_code)  + (size_t)bgn * k_half + bh * 16;
  const uint8_t* b_scale_row = (is_w3 ? w3_scale : w1_scale) + (size_t)bgn * s_stride;

  // Wave 32B: GL2-lockstep kb_phase (drop by*11 so all GROUP_M tiles hit the exact same weight K-block in GL2/MALL!)
  const int kb_phase = (nblk2 > 1) ? ((bx * 5) & 7) : 0;
  const int phase0 = (kb_phase < nblk2) ? kb_phase : 0;
  auto kb_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= nblk2 ? (v - nblk2) : v;
  };

  u32x4 a_reg0, a_reg1, b_reg;
  uint8_t s_reg;
  {
    const int k0 = kb_at(0);
    a_reg0 = *reinterpret_cast<const u32x4*>(a_ptr[0] + (size_t)k0 * 64);
    a_reg1 = *reinterpret_cast<const u32x4*>(a_ptr[1] + (size_t)k0 * 64);
    b_reg  = (gy == 1) ? nt_load_b128(b_code_row + (size_t)k0 * 32)
                       : *reinterpret_cast<const u32x4*>(b_code_row + (size_t)k0 * 32);
    s_reg  = read_scale_e8m0(b_scale_row, k0 * 2 + bh, pal32);
  }

  struct FragPack { u32x4 lo, hi; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
    *reinterpret_cast<u32x4*>(&smem.mm.a[ar_base][ac * 8])      = a_ok[0] ? a_reg0 : z;
    *reinterpret_cast<u32x4*>(&smem.mm.a[32 + ar_base][ac * 8]) = a_ok[1] ? a_reg1 : z;
    {
      uint32_t h_lo, h_hi, l_lo, l_hi;
      make_e2m1_scaled_tables(s_reg, h_lo, h_hi, l_lo, l_hi);
      uint16_t* b_dst_row = is_w3 ? smem.mm.b3[br] : smem.mm.b1[br];
      u32x4* dstB = reinterpret_cast<u32x4*>(&b_dst_row[bh * 32]);
      uint32_t p0, p1, p2, p3;
      unpack_e2m1_8_scaled(b_reg[0], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[0] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[1], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[1] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[2], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[2] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[3], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[3] = u32x4{p0, p1, p2, p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      a_reg0 = *reinterpret_cast<const u32x4*>(a_ptr[0] + (size_t)nk * 64);
      a_reg1 = *reinterpret_cast<const u32x4*>(a_ptr[1] + (size_t)nk * 64);
      b_reg  = (gy == 1) ? nt_load_b128(b_code_row + (size_t)nk * 32)
                         : *reinterpret_cast<const u32x4*>(b_code_row + (size_t)nk * 32);
      s_reg  = read_scale_e8m0(b_scale_row, nk * 2 + bh, pal32);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      const u32x4* ap = reinterpret_cast<const u32x4*>(&smem.mm.a[wm + lane16][kk]);
      const u32x4* b1p0 = reinterpret_cast<const u32x4*>(&smem.mm.b1[wn + 0  + lane16][kk]);
      const u32x4* b3p0 = reinterpret_cast<const u32x4*>(&smem.mm.b3[wn + 0  + lane16][kk]);
      const u32x4* b1p1 = reinterpret_cast<const u32x4*>(&smem.mm.b1[wn + 16 + lane16][kk]);
      const u32x4* b3p1 = reinterpret_cast<const u32x4*>(&smem.mm.b3[wn + 16 + lane16][kk]);
      bf16x16 fa   = __builtin_bit_cast(bf16x16, FragPack{ap[0], ap[1]});
      bf16x16 fb10 = __builtin_bit_cast(bf16x16, FragPack{b1p0[0], b1p0[1]});
      bf16x16 fb30 = __builtin_bit_cast(bf16x16, FragPack{b3p0[0], b3p0[1]});
      bf16x16 fb11 = __builtin_bit_cast(bf16x16, FragPack{b1p1[0], b1p1[1]});
      bf16x16 fb31 = __builtin_bit_cast(bf16x16, FragPack{b3p1[0], b3p1[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc_g[0] = wmma_bf16_safe(fa, fb10, acc_g[0]);
      acc_u[0] = wmma_bf16_safe(fa, fb30, acc_u[0]);
      acc_g[1] = wmma_bf16_safe(fa, fb11, acc_g[1]);
      acc_u[1] = wmma_bf16_safe(fa, fb31, acc_u[1]);
      __builtin_amdgcn_sched_barrier(0);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  // Fused SwiGLU -> BF16 -> LDS smem.swi[64][64]
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float g = acc_g[ni][e];
      float u = acc_u[ni][e];
      if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
      }
      float ex = exp2f(-g * 1.4426950408889634f);
      float d = 1.0f + ex;
      float r = __builtin_amdgcn_rcpf(d);
      r = r * fmaf(-d, r, 2.0f);
      uint16_t vb = f32_to_bf16_rne((g * r) * u);
      smem.swi[wm + e * 2 + l_half][wn + ni * 16 + lane16] = __uint_as_float(static_cast<uint32_t>(vb) << 16);
    }
  }
  __syncthreads();

  // Exact Block-32 FP8 Activation Quantization for BOTH 32-elem blocks (col0=lane, col1=32+lane)!
  for (int r = wave; r < 64; r += 8) {
    int gm = m0 + r;
    if (gm < M_abs) {
#pragma unroll
      for (int blk32 = 0; blk32 < 2; ++blk32) {
        int col = blk32 * 32 + lane;
        int gn = n0 + col;
        if (gn < N) {
          float vf = smem.swi[r][col];
          float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
          float s, inv_s;
          ue8m0_scale_inv_e4m3(amax, s, inv_s);
          float q = round_e4m3_f32_mx(vf * inv_s) * s;
          mid_bf16[(size_t)gm * N + gn] = f32_to_bf16_rne(q);
        }
      }
    }
  }
}

// Wave 23A: High-AI 128x128 BK=64 Fused Indirect-Gather + W1 + W3 + SwiGLU + Block-32 FP8 AQ!
// - Replaces gather + W1 + W3 + swiglu_aq (4 launches + 124 GiB DRAM!) on mega-experts (nt > 64)!
// - 64 WMMAs/barrier, 55,296 B LDS (<=64 KiB), fa[0..3] loaded ONCE + ping-pong fb_c/fb_n (ZERO LDS stalls!)
// - 2-half smem.swi[64][128] exact SwiGLU + Block-32 FP8 ActQuant (ZERO extra LDS!)
extern "C" __global__ __launch_bounds__(256, 1)
void k_mxfp4_wmma_gather_w1w3_swiglu_aq_128(
    uint16_t* __restrict__ mid_bf16, const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w1_code, const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_code, const uint8_t* __restrict__ w3_scale,
    const int32_t* __restrict__ row_idxs, int M, int N, int K, float lim, uint32_t pal32) {
  __shared__ union {
    struct {
      __align__(16) uint16_t a[128][72];
      __align__(16) uint16_t b1[128][72];
      __align__(16) uint16_t b3[128][72];
    } mm;
    float swi[64][128];
  } smem;

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;

  // Wave 28B + 32B: Direct MALL-hot p_xgath (M < 0) + GROUP_M=8 MALL swizzle + GL2-lockstep kb_phase!
  const bool direct_x = (M < 0);
  const int M_abs = direct_x ? -M : M;
  int bx = blockIdx.x;
  int by = blockIdx.y;
  const int gx = gridDim.x;
  const int gy = gridDim.y;
  if (gx >= 4 && gy >= 8) {
    int yg_base = by & ~7;
    if (yg_base + 8 <= gy) {
      int lin = (by & 7) * gx + bx;
      bx = lin >> 3;
      by = yg_base | (lin & 7);
    } else {
      int yg2 = by & ~1;
      if (yg2 + 2 <= gy) {
        int lin = (by & 1) * gx + bx;
        bx = lin >> 1;
        by = yg2 | (lin & 1);
      }
    }
  } else if (gx > 4) {
    int yg2 = by & ~1;
    if (yg2 + 2 <= gy) {
      int lin = (by & 1) * gx + bx;
      bx = lin >> 1;
      by = yg2 | (lin & 1);
    }
  }
  const int m0 = by * 128;
  const int n0 = bx * 128;
  const int wm_half = wave >> 2;  // 0 or 1
  const int wm = wm_half * 64;    // 0 or 64
  const int wn = (wave & 3) * 32; // 0, 32, 64, 96

  f32x8 acc_g[4][2];
  f32x8 acc_u[4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      acc_g[mi][ni] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
      acc_u[mi][ni] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }
  }

  const int nblk = K >> 5;
  const int nblk2 = nblk >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half = K >> 1;

  // A: 8 threads/row x 16B = 128B full burst, 4 passes of 32 rows (direct MALL-hot p_xgath or indirect gather!)
  const int ar_base = tid >> 3;
  const int ac = tid & 7;
  const uint16_t* a_ptr[4];
  bool a_ok[4];
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    int gm = m0 + rp * 32 + ar_base;
    a_ok[rp] = (gm < M_abs);
    int src_r = a_ok[rp] ? (direct_x ? gm : row_idxs[gm]) : 0;
    a_ptr[rp] = x_bf16 + (size_t)src_r * K + ac * 8;
  }

  // W1 (tid < 128) & W3 (tid >= 128): 2 threads/row x 16B = 32B contiguous, 2 passes of 64 rows!
  const int is_w3 = (tid >= 128) ? 1 : 0;
  const int lt = tid & 127;
  const int br_base = lt >> 1; // 0..63
  const int bh = lt & 1;       // 0 or 1
  const uint8_t* b_ptr[2];
  const uint8_t* s_ptr[2];
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    int bgn = min(n0 + rp * 64 + br_base, N - 1);
    b_ptr[rp] = (is_w3 ? w3_code  : w1_code)  + (size_t)bgn * k_half + bh * 16;
    s_ptr[rp] = (is_w3 ? w3_scale : w1_scale) + (size_t)bgn * s_stride;
  }

  // Wave 32B: GL2-lockstep kb_phase (drop by*11 so all GROUP_M tiles hit the exact same weight K-block in GL2/MALL!)
  const int kb_phase = (nblk2 > 1) ? ((bx * 5) & 7) : 0;
  const int phase0 = (kb_phase < nblk2) ? kb_phase : 0;
  auto kb_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= nblk2 ? (v - nblk2) : v;
  };

  u32x4 a_reg[4], b_reg[2];
  uint8_t s_reg[2];
  {
    const int k0 = kb_at(0);
    const size_t ak_off = (size_t)k0 * 64;
    const size_t bk_off = (size_t)k0 * 32;
    const int sk_blk = k0 * 2 + bh;
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + ak_off);
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + bk_off);
      s_reg[rp] = read_scale_e8m0(s_ptr[rp], sk_blk, pal32);
    }
  }

  struct FragPack { u32x4 lo, hi; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      *reinterpret_cast<u32x4*>(&smem.mm.a[rp * 32 + ar_base][ac * 8]) = a_ok[rp] ? a_reg[rp] : z;
    }
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      uint32_t h_lo, h_hi, l_lo, l_hi;
      make_e2m1_scaled_tables(s_reg[rp], h_lo, h_hi, l_lo, l_hi);
      uint16_t* b_dst_row = is_w3 ? smem.mm.b3[rp * 64 + br_base] : smem.mm.b1[rp * 64 + br_base];
      u32x4* dstB = reinterpret_cast<u32x4*>(&b_dst_row[bh * 32]);
      uint32_t p0, p1, p2, p3;
      unpack_e2m1_8_scaled(b_reg[rp][0], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[0] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[rp][1], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[1] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[rp][2], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[2] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[rp][3], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[3] = u32x4{p0, p1, p2, p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const size_t ak_off = (size_t)nk * 64;
      const size_t bk_off = (size_t)nk * 32;
      const int sk_blk = nk * 2 + bh;
#pragma unroll
      for (int rp = 0; rp < 4; ++rp) a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + ak_off);
#pragma unroll
      for (int rp = 0; rp < 2; ++rp) {
        b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + bk_off);
        s_reg[rp] = read_scale_e8m0(s_ptr[rp], sk_blk, pal32);
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      // Load all 4 A-frags ONCE + ping-pong fb_c/fb_n across {b1[0], b3[0], b1[1], b3[1]} (ZERO LDS stalls!)
      const u32x4* ap0  = reinterpret_cast<const u32x4*>(&smem.mm.a[wm + 0  + lane16][kk]);
      const u32x4* ap1  = reinterpret_cast<const u32x4*>(&smem.mm.a[wm + 16 + lane16][kk]);
      const u32x4* ap2  = reinterpret_cast<const u32x4*>(&smem.mm.a[wm + 32 + lane16][kk]);
      const u32x4* ap3  = reinterpret_cast<const u32x4*>(&smem.mm.a[wm + 48 + lane16][kk]);
      const u32x4* b1p0 = reinterpret_cast<const u32x4*>(&smem.mm.b1[wn + 0  + lane16][kk]);
      const u32x4* b3p0 = reinterpret_cast<const u32x4*>(&smem.mm.b3[wn + 0  + lane16][kk]);
      bf16x16 fa0 = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
      bf16x16 fa1 = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
      bf16x16 fa2 = __builtin_bit_cast(bf16x16, FragPack{ap2[0], ap2[1]});
      bf16x16 fa3 = __builtin_bit_cast(bf16x16, FragPack{ap3[0], ap3[1]});
      bf16x16 fb_c = __builtin_bit_cast(bf16x16, FragPack{b1p0[0], b1p0[1]});
      bf16x16 fb_n = __builtin_bit_cast(bf16x16, FragPack{b3p0[0], b3p0[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc_g[0][0] = wmma_bf16_safe(fa0, fb_c, acc_g[0][0]);
      acc_g[1][0] = wmma_bf16_safe(fa1, fb_c, acc_g[1][0]);
      acc_g[2][0] = wmma_bf16_safe(fa2, fb_c, acc_g[2][0]);
      acc_g[3][0] = wmma_bf16_safe(fa3, fb_c, acc_g[3][0]);
      const u32x4* b1p1 = reinterpret_cast<const u32x4*>(&smem.mm.b1[wn + 16 + lane16][kk]);
      fb_c = __builtin_bit_cast(bf16x16, FragPack{b1p1[0], b1p1[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc_u[0][0] = wmma_bf16_safe(fa0, fb_n, acc_u[0][0]);
      acc_u[1][0] = wmma_bf16_safe(fa1, fb_n, acc_u[1][0]);
      acc_u[2][0] = wmma_bf16_safe(fa2, fb_n, acc_u[2][0]);
      acc_u[3][0] = wmma_bf16_safe(fa3, fb_n, acc_u[3][0]);
      const u32x4* b3p1 = reinterpret_cast<const u32x4*>(&smem.mm.b3[wn + 16 + lane16][kk]);
      fb_n = __builtin_bit_cast(bf16x16, FragPack{b3p1[0], b3p1[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc_g[0][1] = wmma_bf16_safe(fa0, fb_c, acc_g[0][1]);
      acc_g[1][1] = wmma_bf16_safe(fa1, fb_c, acc_g[1][1]);
      acc_g[2][1] = wmma_bf16_safe(fa2, fb_c, acc_g[2][1]);
      acc_g[3][1] = wmma_bf16_safe(fa3, fb_c, acc_g[3][1]);
      __builtin_amdgcn_sched_barrier(0);
      acc_u[0][1] = wmma_bf16_safe(fa0, fb_n, acc_u[0][1]);
      acc_u[1][1] = wmma_bf16_safe(fa1, fb_n, acc_u[1][1]);
      acc_u[2][1] = wmma_bf16_safe(fa2, fb_n, acc_u[2][1]);
      acc_u[3][1] = wmma_bf16_safe(fa3, fb_n, acc_u[3][1]);
      __builtin_amdgcn_sched_barrier(0);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  // 2-Pass Epilogue (64 rows x 128 cols = 32 KiB reused smem.swi): exact SwiGLU + Block-32 FP8 ActQuant!
  for (int mh = 0; mh < 2; ++mh) {
    if (mh == 1) __syncthreads();
    if (wm_half == mh) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            float g = acc_g[mi][ni][e];
            float u = acc_u[mi][ni][e];
            if (lim > 0.0f) {
              g = fminf(g, lim);
              u = fminf(fmaxf(u, -lim), lim);
            }
            float ex = exp2f(-g * 1.4426950408889634f);
            float d = 1.0f + ex;
            float r = __builtin_amdgcn_rcpf(d);
            r = r * fmaf(-d, r, 2.0f);
            uint16_t vb = f32_to_bf16_rne((g * r) * u);
            smem.swi[mi * 16 + e * 2 + l_half][wn + ni * 16 + lane16] =
                __uint_as_float(static_cast<uint32_t>(vb) << 16);
          }
        }
      }
    }
    __syncthreads();
    for (int r = wave; r < 64; r += 8) {
      int gm = m0 + mh * 64 + r;
      if (gm < M_abs) {
#pragma unroll
        for (int blk32 = 0; blk32 < 4; ++blk32) {
          int col = blk32 * 32 + lane;
          int gn = n0 + col;
          if (gn < N) {
            float vf = smem.swi[r][col];
            float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
            float s, inv_s;
            ue8m0_scale_inv_e4m3(amax, s, inv_s);
            float q = round_e4m3_f32_mx(vf * inv_s) * s;
            mid_bf16[(size_t)gm * N + gn] = f32_to_bf16_rne(q);
          }
        }
      }
    }
  }
}

template <int TILE_M>
__device__ __forceinline__ void mxfp4_wmma_w2_scatter_tile_impl(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ row_idxs,
    const float* __restrict__ route_wts,
    int M, int N, int K, uint32_t pal32) {
  __shared__ __align__(16) uint16_t sA[TILE_M][72];
  __shared__ __align__(16) uint16_t sB[128][72];

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lane16 = lane & 15;

  int bx = blockIdx.x;
  int by = blockIdx.y;
  int gx = gridDim.x;
  int gy = gridDim.y;
  int yg_base = by & ~1;
  if (gx > 4 && (yg_base + 2) <= gy) {
    int lin = (by & 1) * gx + bx;
    bx = lin >> 1;
    by = yg_base | (lin & 1);
  }
  const int m0 = by * TILE_M;
  const int n0 = bx * 128;
  constexpr int kWaveM = (TILE_M == 64) ? 2 : 1; // 2x2 WMMA (64x128) or 1x2 WMMA (32x128)
  const int wm = (wave >> 2) * (kWaveM * 16);
  const int wn = (wave & 3) * 32;

  f32x8 acc[kWaveM][2];
#pragma unroll
  for (int mi = 0; mi < kWaveM; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
      acc[mi][ni] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  const int nblk = K >> 5;
  const int nblk2 = nblk >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half = K >> 1;

  // A: 8 threads/row x 16B = 128B full burst (1 pass for TILE_M=32, 2 passes for TILE_M=64 -> ONLY 4 rows/wave!)
  const int ar_base = tid >> 3;
  const int ac = tid & 7;
  constexpr int kAPasses = (TILE_M == 64) ? 2 : 1;
  const uint16_t* a_ptr[kAPasses];
  bool a_ok[kAPasses];
#pragma unroll
  for (int rp = 0; rp < kAPasses; ++rp) {
    int gm = m0 + rp * 32 + ar_base;
    a_ok[rp] = (gm < M);
    a_ptr[rp] = x_bf16 + (size_t)(a_ok[rp] ? gm : 0) * K + ac * 8;
  }

  // B: 2 threads/row x 16B = 32B contiguous per row across 128 rows!
  const int br = tid >> 1;
  const int bh = tid & 1;
  const int bgn = min(n0 + br, N - 1);
  const uint8_t* b_code_row  = w_code  + (size_t)bgn * k_half + bh * 16;
  const uint8_t* b_scale_row = w_scale + (size_t)bgn * s_stride;

  // Wave 32B: GL2-lockstep kb_phase (drop by*11 so all GROUP_M tiles hit the exact same weight K-block in GL2/MALL!)
  const int kb_phase = (nblk2 > 1) ? ((bx * 5) & 7) : 0;
  const int phase0 = (kb_phase < nblk2) ? kb_phase : 0;
  auto kb_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= nblk2 ? (v - nblk2) : v;
  };

  u32x4 a_reg[kAPasses];
  u32x4 b_reg;
  uint8_t s_reg;
  {
    const int k0 = kb_at(0);
#pragma unroll
    for (int rp = 0; rp < kAPasses; ++rp) a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + (size_t)k0 * 64);
    b_reg = (gy == 1) ? nt_load_b128(b_code_row + (size_t)k0 * 32)
                      : *reinterpret_cast<const u32x4*>(b_code_row + (size_t)k0 * 32);
    s_reg = read_scale_e8m0(b_scale_row, k0 * 2 + bh, pal32);
  }

  struct FragPack { u32x4 lo, hi; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
#pragma unroll
    for (int rp = 0; rp < kAPasses; ++rp) {
      *reinterpret_cast<u32x4*>(&sA[rp * 32 + ar_base][ac * 8]) = a_ok[rp] ? a_reg[rp] : z;
    }
    {
      uint32_t h_lo, h_hi, l_lo, l_hi;
      make_e2m1_scaled_tables(s_reg, h_lo, h_hi, l_lo, l_hi);
      u32x4* dstB = reinterpret_cast<u32x4*>(&sB[br][bh * 32]);
      uint32_t p0, p1, p2, p3;
      unpack_e2m1_8_scaled(b_reg[0], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[0] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[1], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[1] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[2], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[2] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[3], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[3] = u32x4{p0, p1, p2, p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
#pragma unroll
      for (int rp = 0; rp < kAPasses; ++rp) {
        a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + (size_t)nk * 64);
      }
      b_reg = (gy == 1) ? nt_load_b128(b_code_row + (size_t)nk * 32)
                        : *reinterpret_cast<const u32x4*>(b_code_row + (size_t)nk * 32);
      s_reg = read_scale_e8m0(b_scale_row, nk * 2 + bh, pal32);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      const u32x4* bp0 = reinterpret_cast<const u32x4*>(&sB[wn + 0  + lane16][kk]);
      const u32x4* bp1 = reinterpret_cast<const u32x4*>(&sB[wn + 16 + lane16][kk]);
      bf16x16 fb0 = __builtin_bit_cast(bf16x16, FragPack{bp0[0], bp0[1]});
      bf16x16 fb1 = __builtin_bit_cast(bf16x16, FragPack{bp1[0], bp1[1]});
      if constexpr (kWaveM == 2) {
        const u32x4* ap0 = reinterpret_cast<const u32x4*>(&sA[wm + 0  + lane16][kk]);
        const u32x4* ap1 = reinterpret_cast<const u32x4*>(&sA[wm + 16 + lane16][kk]);
        bf16x16 fa0 = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
        bf16x16 fa1 = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = wmma_bf16_safe(fa0, fb0, acc[0][0]);
        acc[1][0] = wmma_bf16_safe(fa1, fb0, acc[1][0]);
        acc[0][1] = wmma_bf16_safe(fa0, fb1, acc[0][1]);
        acc[1][1] = wmma_bf16_safe(fa1, fb1, acc[1][1]);
        __builtin_amdgcn_sched_barrier(0);
      } else {
        const u32x4* ap0 = reinterpret_cast<const u32x4*>(&sA[wm + lane16][kk]);
        bf16x16 fa0 = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = wmma_bf16_safe(fa0, fb0, acc[0][0]);
        acc[0][1] = wmma_bf16_safe(fa0, fb1, acc[0][1]);
        __builtin_amdgcn_sched_barrier(0);
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  const int l_half_out = lane >> 4;
#pragma unroll
  for (int mi = 0; mi < kWaveM; ++mi) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      int gm = m0 + wm + mi * 16 + (e * 2 + l_half_out);
      if (gm >= M) continue;
      int dst_r = row_idxs[gm];
      float rw = route_wts[gm];
      float* dst_row = y_acc_f32 + (size_t)dst_r * N;
      int gn0 = n0 + wn + lane16;
      int gn1 = gn0 + 16;
      // Wave 32B: Fire-and-forget hardware global_atomic_add_f32 (glc=0, ZERO DRAM RMW stall on 335 MiB p_acc!)
      if (gn0 < N) atomicAdd(&dst_row[gn0], rw * acc[mi][0][e]);
      if (gn1 < N) atomicAdd(&dst_row[gn1], rw * acc[mi][1][e]);
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 2)
void k_mxfp4_wmma_w2_scatter_32(
    float* __restrict__ y_acc_f32, const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code, const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ row_idxs, const float* __restrict__ route_wts,
    int M, int N, int K, uint32_t pal32) {
  mxfp4_wmma_w2_scatter_tile_impl<32>(y_acc_f32, x_bf16, w_code, w_scale, row_idxs, route_wts, M, N, K, pal32);
}

extern "C" __global__ __launch_bounds__(256, 2)
void k_mxfp4_wmma_w2_scatter_64(
    float* __restrict__ y_acc_f32, const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code, const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ row_idxs, const float* __restrict__ route_wts,
    int M, int N, int K, uint32_t pal32) {
  mxfp4_wmma_w2_scatter_tile_impl<64>(y_acc_f32, x_bf16, w_code, w_scale, row_idxs, route_wts, M, N, K, pal32);
}

// Wave 12B: BK=64 Coalesced 0-Bank-Conflict 128x256 Fused Prefill MXFP4 WMMA W2 + Weighted Scatter-Add!
extern "C" __global__ __launch_bounds__(256, 1)
void k_mxfp4_wmma_w2_scatter_add(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ row_idxs,
    const float* __restrict__ route_wts,
    int M, int N, int K, uint32_t pal32) {
  __shared__ __align__(16) uint16_t sA[128][72];
  __shared__ __align__(16) uint16_t sB[256][72];

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lane16 = lane & 15;

  // Wave 28B + 32B: GROUP_M=8 MALL swizzle + GL2-lockstep kb_phase!
  int bx = blockIdx.x;
  int by = blockIdx.y;
  const int gx = gridDim.x;
  const int gy = gridDim.y;
  if (gx >= 4 && gy >= 8) {
    int yg_base = by & ~7;
    if (yg_base + 8 <= gy) {
      int lin = (by & 7) * gx + bx;
      bx = lin >> 3;
      by = yg_base | (lin & 7);
    } else {
      int yg2 = by & ~1;
      if (yg2 + 2 <= gy) {
        int lin = (by & 1) * gx + bx;
        bx = lin >> 1;
        by = yg2 | (lin & 1);
      }
    }
  } else if (gx > 4) {
    int yg2 = by & ~1;
    if (yg2 + 2 <= gy) {
      int lin = (by & 1) * gx + bx;
      bx = lin >> 1;
      by = yg2 | (lin & 1);
    }
  }
  const int m0 = by * 128;
  const int n0 = bx * 256;
  const int wm = (wave >> 2) * 64;
  const int wn = (wave & 3) * 64;

  f32x8 acc[4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
      acc[mi][ni] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  const int nblk = K >> 5;
  const int nblk2 = nblk >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half = K >> 1;

  const int ar_base = tid >> 3;
  const int ac = tid & 7;
  const uint16_t* a_ptr[4];
  bool a_ok[4];
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    int gm = m0 + rp * 32 + ar_base;
    a_ok[rp] = (gm < M);
    a_ptr[rp] = x_bf16 + (size_t)(a_ok[rp] ? gm : 0) * K + ac * 8;
  }

  const int br_base = tid >> 1;
  const int bh = tid & 1;
  const uint8_t* b_ptr[2];
  const uint8_t* s_ptr[2];
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    int gn = min(n0 + rp * 128 + br_base, N - 1);
    b_ptr[rp] = w_code  + (size_t)gn * k_half + bh * 16;
    s_ptr[rp] = w_scale + (size_t)gn * s_stride;
  }

  // Wave 32B: GL2-lockstep kb_phase (drop by*11 so all GROUP_M tiles hit the exact same weight K-block in GL2/MALL!)
  const int kb_phase = (nblk2 > 1) ? ((bx * 5) & 7) : 0;
  const int phase0 = (kb_phase < nblk2) ? kb_phase : 0;
  auto kb_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= nblk2 ? (v - nblk2) : v;
  };

  u32x4 a_reg[4], b_reg[2];
  uint8_t s_reg[2];
  {
    const int k0 = kb_at(0);
    const size_t ak_off = (size_t)k0 * 64;
    const size_t bk_off = (size_t)k0 * 32;
    const int sk_blk = k0 * 2 + bh;
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + ak_off);
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + bk_off);
      s_reg[rp] = read_scale_e8m0(s_ptr[rp], sk_blk, pal32);
    }
  }

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      *reinterpret_cast<u32x4*>(&sA[rp * 32 + ar_base][ac * 8]) = a_ok[rp] ? a_reg[rp] : z;
    }
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      uint32_t h_lo, h_hi, l_lo, l_hi;
      make_e2m1_scaled_tables(s_reg[rp], h_lo, h_hi, l_lo, l_hi);
      u32x4* dstB = reinterpret_cast<u32x4*>(&sB[rp * 128 + br_base][bh * 32]);
      uint32_t p0, p1, p2, p3;
      unpack_e2m1_8_scaled(b_reg[rp][0], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[0] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[rp][1], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[1] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[rp][2], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[2] = u32x4{p0, p1, p2, p3};
      unpack_e2m1_8_scaled(b_reg[rp][3], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3);
      dstB[3] = u32x4{p0, p1, p2, p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const size_t ak_off = (size_t)nk * 64;
      const size_t bk_off = (size_t)nk * 32;
      const int sk_blk = nk * 2 + bh;
#pragma unroll
      for (int rp = 0; rp < 4; ++rp) a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + ak_off);
#pragma unroll
      for (int rp = 0; rp < 2; ++rp) {
        b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + bk_off);
        s_reg[rp] = read_scale_e8m0(s_ptr[rp], sk_blk, pal32);
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    struct FragPack { u32x4 lo, hi; };
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      // Wave 23A: Load all 4 A-frags ONCE + ping-pong fb_c/fb_n (16 ds_load vs 24, ZERO lgkmcnt(0) stalls!)
      const u32x4* ap0 = reinterpret_cast<const u32x4*>(&sA[wm + 0  + lane16][kk]);
      const u32x4* ap1 = reinterpret_cast<const u32x4*>(&sA[wm + 16 + lane16][kk]);
      const u32x4* ap2 = reinterpret_cast<const u32x4*>(&sA[wm + 32 + lane16][kk]);
      const u32x4* ap3 = reinterpret_cast<const u32x4*>(&sA[wm + 48 + lane16][kk]);
      const u32x4* bp0 = reinterpret_cast<const u32x4*>(&sB[wn + 0  + lane16][kk]);
      const u32x4* bp1 = reinterpret_cast<const u32x4*>(&sB[wn + 16 + lane16][kk]);
      bf16x16 fa0 = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
      bf16x16 fa1 = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
      bf16x16 fa2 = __builtin_bit_cast(bf16x16, FragPack{ap2[0], ap2[1]});
      bf16x16 fa3 = __builtin_bit_cast(bf16x16, FragPack{ap3[0], ap3[1]});
      bf16x16 fb_c = __builtin_bit_cast(bf16x16, FragPack{bp0[0], bp0[1]});
      bf16x16 fb_n = __builtin_bit_cast(bf16x16, FragPack{bp1[0], bp1[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc[0][0] = wmma_bf16_safe(fa0, fb_c, acc[0][0]);
      acc[1][0] = wmma_bf16_safe(fa1, fb_c, acc[1][0]);
      acc[2][0] = wmma_bf16_safe(fa2, fb_c, acc[2][0]);
      acc[3][0] = wmma_bf16_safe(fa3, fb_c, acc[3][0]);
      const u32x4* bp2 = reinterpret_cast<const u32x4*>(&sB[wn + 32 + lane16][kk]);
      fb_c = __builtin_bit_cast(bf16x16, FragPack{bp2[0], bp2[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc[0][1] = wmma_bf16_safe(fa0, fb_n, acc[0][1]);
      acc[1][1] = wmma_bf16_safe(fa1, fb_n, acc[1][1]);
      acc[2][1] = wmma_bf16_safe(fa2, fb_n, acc[2][1]);
      acc[3][1] = wmma_bf16_safe(fa3, fb_n, acc[3][1]);
      const u32x4* bp3 = reinterpret_cast<const u32x4*>(&sB[wn + 48 + lane16][kk]);
      fb_n = __builtin_bit_cast(bf16x16, FragPack{bp3[0], bp3[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc[0][2] = wmma_bf16_safe(fa0, fb_c, acc[0][2]);
      acc[1][2] = wmma_bf16_safe(fa1, fb_c, acc[1][2]);
      acc[2][2] = wmma_bf16_safe(fa2, fb_c, acc[2][2]);
      acc[3][2] = wmma_bf16_safe(fa3, fb_c, acc[3][2]);
      __builtin_amdgcn_sched_barrier(0);
      acc[0][3] = wmma_bf16_safe(fa0, fb_n, acc[0][3]);
      acc[1][3] = wmma_bf16_safe(fa1, fb_n, acc[1][3]);
      acc[2][3] = wmma_bf16_safe(fa2, fb_n, acc[2][3]);
      acc[3][3] = wmma_bf16_safe(fa3, fb_n, acc[3][3]);
      __builtin_amdgcn_sched_barrier(0);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  const int l_half_out = lane >> 4;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      int gm = m0 + wm + mi * 16 + (e * 2 + l_half_out);
      if (gm >= M) continue;
      int dst_r = row_idxs[gm];
      float rw = route_wts[gm];
      float* dst_row = y_acc_f32 + (size_t)dst_r * N;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int gn = n0 + wn + ni * 16 + lane16;
        // Wave 32B: Fire-and-forget hardware global_atomic_add_f32 (glc=0, kills 161 GiB cached RMW stalls!)
        if (gn < N) atomicAdd(&dst_row[gn], rw * acc[mi][ni][e]);
      }
    }
  }
}

// ===========================================================================
// Wave 34A (Blueprint A): Multi-Expert Grouped Prefill MXFP4 WMMA!
// Batches up to B=32 experts into 1 Body + 1 Tail launch -> 90% CU*M-fill, 16x fewer drain barriers!
// ===========================================================================
struct alignas(64) GroupedMoeTileDesc {
  uint64_t w1_code_off;
  uint64_t w1_scale_off;
  uint64_t w3_code_off;
  uint64_t w3_scale_off;
  uint32_t row_idx_off;
  uint32_t mid_row_base;
  uint32_t m_valid;
  uint32_t n_tile_idx;
  uint32_t pal32;
  uint32_t flags;       // bit0=direct_x, bit1=nt_w, bit2=half_m(BM=32)
  uint32_t exp_m_tiles;
  uint32_t reserved;
};
static_assert(sizeof(GroupedMoeTileDesc) == 64, "GroupedMoeTileDesc must be 64B");

struct alignas(16) GroupedGatherSpan {
  uint32_t ridx_off;
  uint32_t dst_row;
  uint32_t count;
  uint32_t pad;
};
static_assert(sizeof(GroupedGatherSpan) == 16, "GroupedGatherSpan must be 16B");

__device__ __forceinline__ void unpack_e2m1_8_scaled_v2(
    uint32_t w, uint32_t h_lo, uint32_t h_hi, uint32_t l_lo, uint32_t l_hi,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  uint32_t od = w >> 4;
  uint32_t n03 = __builtin_amdgcn_perm(od, w, 0x05010400u);
  uint32_t n47 = __builtin_amdgcn_perm(od, w, 0x07030602u);
  uint32_t m03 = n03 & 0x07070707u;
  uint32_t hi03 = __builtin_amdgcn_perm(h_hi, h_lo, m03) | ((n03 & 0x08080808u) << 4);
  uint32_t lo03 = __builtin_amdgcn_perm(l_hi, l_lo, m03);
  p0 = __builtin_amdgcn_perm(hi03, lo03, 0x05010400u);
  p1 = __builtin_amdgcn_perm(hi03, lo03, 0x07030602u);
  uint32_t m47 = n47 & 0x07070707u;
  uint32_t hi47 = __builtin_amdgcn_perm(h_hi, h_lo, m47) | ((n47 & 0x08080808u) << 4);
  uint32_t lo47 = __builtin_amdgcn_perm(l_hi, l_lo, m47);
  p2 = __builtin_amdgcn_perm(hi47, lo47, 0x05010400u);
  p3 = __builtin_amdgcn_perm(hi47, lo47, 0x07030602u);
}

// Wave 40D (W4-L2 Crown Jewel): 0-ULP Bit-Exact 2-Lane/Row (32B Coalesced) Pre-Unpack Register Transpose!
// - Eliminates 100% of B-tile LDS (55.3 -> 18.4 KiB!) while keeping full 32B coalescing (0 overfetch)!
// - raw0: Tile0[row = lane>>1, half = lane&1], raw1: Tile1[row = lane>>1, half = lane&1]
// - Output: pk_h0 (K=0..31), pk_h1 (K=32..63) with lanes 0..15 = Tile0[0..15], lanes 16..31 = Tile1[0..15]!
__device__ __forceinline__ void transpose_2lane_packed(
    uint32_t raw0, uint32_t raw1, uint32_t& pk_h0, uint32_t& pk_h1, bool lo_half, bool is_same) {
  uint32_t a  = lo_half ? raw0 : raw1;
  uint32_t b  = lo_half ? raw1 : raw0;
  uint32_t ps = __builtin_amdgcn_permlane16(a, a, 0xeca86420u, 0xeca86420u, false, false);
  uint32_t pc = __builtin_amdgcn_permlanex16(b, b, 0xeca86420u, 0xeca86420u, false, false);
  uint32_t qs = __builtin_amdgcn_permlane16(a, a, 0xfdb97531u, 0xfdb97531u, false, false);
  uint32_t qc = __builtin_amdgcn_permlanex16(b, b, 0xfdb97531u, 0xfdb97531u, false, false);
  pk_h0 = is_same ? ps : pc;
  pk_h1 = is_same ? qs : qc;
}

// Wave 40 (Lane 2 Crown Jewel): 0-ULP Bit-Exact 1x8 Zero-LDS-B Half-Wave Identity Exchange!
// CRITICAL ISA GUARDRAIL: MUST pass 0x76543210u, 0xfedcba98u (NEVER 0, 0!) for lane l <-> lane l^16!
__device__ __forceinline__ void broadcast_b_pair_zero_lds(
    const uint32_t own[8], uint32_t fb0[8], uint32_t fb1[8], bool lo_half) {
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    uint32_t x = __builtin_amdgcn_permlanex16(own[r], own[r], 0x76543210u, 0xfedcba98u, false, false);
    fb0[r] = lo_half ? own[r] : x;
    fb1[r] = lo_half ? x : own[r];
  }
}

// Single-launch grouped gather for up to 32 direct_x experts into contiguous p_xgath!
// Grid: (total_rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void k_gather_rows_grouped_bf16(
    uint16_t* __restrict__ dst_bf16,
    const uint16_t* __restrict__ src_bf16,
    const int32_t* __restrict__ row_idxs,
    const GroupedGatherSpan* __restrict__ spans,
    int n_spans, int D) {
  const uint32_t r = blockIdx.x;
  uint32_t ridx_pos = 0u;
  bool found = false;
  for (int s = 0; s < n_spans; ++s) {
    const uint32_t base = spans[s].dst_row;
    const uint32_t cnt = spans[s].count;
    if (r >= base && r < base + cnt) {
      ridx_pos = spans[s].ridx_off + (r - base);
      found = true;
      break;
    }
  }
  if (!found) return;
  const int src_r = __builtin_amdgcn_readfirstlane(row_idxs[ridx_pos]);
  const u32x4* sp = reinterpret_cast<const u32x4*>(src_bf16 + (size_t)src_r * D);
  u32x4* dp = reinterpret_cast<u32x4*>(dst_bf16 + (size_t)r * D);
  const int n8 = D >> 3;
  for (int i = threadIdx.x; i < n8; i += 256) dp[i] = sp[i];
}

// Wave 40 (Lane 2 Crown Jewel): 1x8 Zero-LDS-B Multi-Expert Grouped 128x128 BK=64 W1+W3+SwiGLU+AQ!
// - Eliminates 36,864 B sB1+sB3 LDS (55,296 -> 18,432 B!) -> UNLOCKS 2 WGs/CU (16 waves/CU, 8w/SIMD)!
// - ZERO weight ds_store, ZERO weight ds_load, direct Global -> VGPR -> v_permlanex16(0x76543210,0xfedcba98) -> WMMA!
// - Grid: (total_body_tiles, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __attribute__((amdgpu_waves_per_eu(8, 8))) __launch_bounds__(256)
void k_mxfp4_grouped_w1w3_swiglu_aq_128(
    uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ xgath_bf16,
    const uint8_t* __restrict__ wbuf_base,
    const int32_t* __restrict__ row_idxs,
    const GroupedMoeTileDesc* __restrict__ tiles,
    int N, int K, float lim) {
  __shared__ union {
    struct {
      __align__(16) uint16_t a[128][72];        // 18,432 B (ZERO B-tile LDS! -66.7% LDS -> 2.0 WGs/CU!)
    } mm;
    __align__(16) uint16_t swi_u16[64][144];    // 18,432 B EXACT union (2-pass, 1.00x conflict-free!)
  } smem;

  const GroupedMoeTileDesc td = tiles[blockIdx.x];
  const uint8_t* w1_code  = wbuf_base + td.w1_code_off;
  const uint8_t* w1_scale = wbuf_base + td.w1_scale_off;
  const uint8_t* w3_code  = wbuf_base + td.w3_code_off;
  const uint8_t* w3_scale = wbuf_base + td.w3_scale_off;
  const uint32_t m_valid  = td.m_valid;
  const uint32_t n0       = td.n_tile_idx * 128u;
  const uint32_t pal32    = td.pal32;
  const bool     direct_x = (td.flags & 1u) != 0u;
  const bool     nt_w     = (td.flags & 2u) != 0u;

  const int tid     = threadIdx.x;
  const int wave    = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane    = tid & 31;
  const int lane16  = lane & 15;
  const int l_half  = lane >> 4;
  const bool lo_half = (l_half == 0);
  const int wn      = wave * 16;

  f32x8 acc_g[8], acc_u[8];
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    acc_g[mi] = f32x8{0,0,0,0,0,0,0,0};
    acc_u[mi] = f32x8{0,0,0,0,0,0,0,0};
  }

  const int nblk     = K >> 5;
  const int nblk2    = nblk >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half   = K >> 1;

  const uint16_t* x_base = direct_x ? (xgath_bf16 + (size_t)td.mid_row_base * K) : x_bf16;
  const int32_t*  ridx_p = row_idxs + td.row_idx_off;
  const int ar_base = tid >> 3;
  const int ac      = tid & 7;
  uint64_t a_off[4];
  uint32_t a_mask = 0u;
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    uint32_t r = rp * 32u + static_cast<uint32_t>(ar_base);
    bool ok = (r < m_valid);
    if (ok) a_mask |= (1u << rp);
    uint64_t src_r = ok ? (direct_x ? static_cast<uint64_t>(r) : static_cast<uint64_t>(ridx_p[r])) : 0ULL;
    a_off[rp] = src_r * static_cast<uint64_t>(K) + static_cast<uint64_t>(ac * 8);
  }

  // Wave 40D: 2 threads/row coalesced 32B loads + ZERO-LDS v_permlane16/x16 pre-unpack transpose!
  const int br_ld = lane >> 1; // 0..15
  const int bh_ld = lane & 1;  // 0 or 1 (16B each = 32B contiguous!)
  const bool is_same = (lane < 8) || (lane >= 24);
  const uint32_t bgn_ld = min(n0 + static_cast<uint32_t>(wn + br_ld), static_cast<uint32_t>(N - 1));
  const uint32_t b_ld_off = bgn_ld * static_cast<uint32_t>(k_half) + static_cast<uint32_t>(bh_ld * 16);
  const uint32_t s_ld_off = bgn_ld * static_cast<uint32_t>(s_stride);

  const int phase0 = (nblk2 > 8) ? static_cast<int>((td.n_tile_idx * 5u) & 7u) : 0;
  auto kb_at = [&](int k) -> int { int v = k + phase0; return v >= nblk2 ? (v - nblk2) : v; };

  struct FragPack { u32x4 lo, hi; };
  struct FragU32  { uint32_t v[8]; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const int kc = kb_at(kb);
    const uint32_t ak = static_cast<uint32_t>(kc * 64);
    const uint32_t bk = static_cast<uint32_t>(kc * 32);
    const int sk = kc * 2 + bh_ld;
    const u32x4 z{0, 0, 0, 0};
    asm volatile("s_setprio 0" ::: "memory");
    u32x4 ar0 = *reinterpret_cast<const u32x4*>(x_base + a_off[0] + ak);
    u32x4 ar1 = *reinterpret_cast<const u32x4*>(x_base + a_off[1] + ak);
    const uint8_t* w1p = w1_code + b_ld_off + bk;
    u32x4 b1v = nt_w ? nt_load_b128(w1p) : *reinterpret_cast<const u32x4*>(w1p);
    uint32_t sc1 = static_cast<uint32_t>(read_scale_e8m0(w1_scale + s_ld_off, sk, pal32));
    *reinterpret_cast<u32x4*>(&smem.mm.a[0  + ar_base][ac * 8]) = (a_mask & 1u) ? ar0 : z;
    *reinterpret_cast<u32x4*>(&smem.mm.a[32 + ar_base][ac * 8]) = (a_mask & 2u) ? ar1 : z;

    u32x4 ar2 = *reinterpret_cast<const u32x4*>(x_base + a_off[2] + ak);
    u32x4 ar3 = *reinterpret_cast<const u32x4*>(x_base + a_off[3] + ak);
    const uint8_t* w3p = w3_code + b_ld_off + bk;
    u32x4 b3v = nt_w ? nt_load_b128(w3p) : *reinterpret_cast<const u32x4*>(w3p);
    uint32_t sc3 = static_cast<uint32_t>(read_scale_e8m0(w3_scale + s_ld_off, sk, pal32));
    *reinterpret_cast<u32x4*>(&smem.mm.a[64 + ar_base][ac * 8]) = (a_mask & 4u) ? ar2 : z;
    *reinterpret_cast<u32x4*>(&smem.mm.a[96 + ar_base][ac * 8]) = (a_mask & 8u) ? ar3 : z;
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    // Pre-unpack 2-lane/row register transpose (ZERO B-LDS, 30 cyc total for all 2,048 weights!)
    uint32_t pk_h0[4], pk_h1[4], s_h0, s_h1;
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      transpose_2lane_packed(b1v[wi], b3v[wi], pk_h0[wi], pk_h1[wi], lo_half, is_same);
    }
    transpose_2lane_packed(sc1, sc3, s_h0, s_h1, lo_half, is_same);
    asm volatile("s_setprio 1" ::: "memory");

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      uint32_t h_lo, h_hi, l_lo, l_hi;
      make_e2m1_scaled_tables(static_cast<uint8_t>((kh == 0) ? s_h0 : s_h1), h_lo, h_hi, l_lo, l_hi);

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int kk = (kh * 2 + sub) * 16;
        uint32_t w0 = (kh == 0) ? pk_h0[sub * 2 + 0] : pk_h1[sub * 2 + 0];
        uint32_t w1 = (kh == 0) ? pk_h0[sub * 2 + 1] : pk_h1[sub * 2 + 1];
        uint32_t own[8], fb0_u[8], fb1_u[8];
        unpack_e2m1_8_scaled_v2(w0, h_lo, h_hi, l_lo, l_hi, own[0], own[1], own[2], own[3]);
        unpack_e2m1_8_scaled_v2(w1, h_lo, h_hi, l_lo, l_hi, own[4], own[5], own[6], own[7]);
        broadcast_b_pair_zero_lds(own, fb0_u, fb1_u, lo_half);
        bf16x16 fb0 = __builtin_bit_cast(bf16x16, FragU32{{fb0_u[0],fb0_u[1],fb0_u[2],fb0_u[3],fb0_u[4],fb0_u[5],fb0_u[6],fb0_u[7]}});
        bf16x16 fb1 = __builtin_bit_cast(bf16x16, FragU32{{fb1_u[0],fb1_u[1],fb1_u[2],fb1_u[3],fb1_u[4],fb1_u[5],fb1_u[6],fb1_u[7]}});

#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
          const u32x4* ap = reinterpret_cast<const u32x4*>(&smem.mm.a[mi * 16 + lane16][kk]);
          bf16x16 fa = __builtin_bit_cast(bf16x16, FragPack{ap[0], ap[1]});
          acc_g[mi] = wmma_bf16_safe(fa, fb0, acc_g[mi]);
          acc_u[mi] = wmma_bf16_safe(fa, fb1, acc_u[mi]);
        }
      }
    }

    asm volatile("s_setprio 0\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  // 2-Pass 18 KiB Dead-LDS SwiGLU + Exact Block-32 FP8 ActQuant Epilogue
  uint16_t* mid_base = mid_bf16 + (size_t)td.mid_row_base * N + n0;
#pragma unroll 1
  for (int mh = 0; mh < 2; ++mh) {
    const uint32_t r_base = static_cast<uint32_t>(mh * 64);
    if (r_base >= m_valid) break;
    if (mh > 0) asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
    for (int dmi = 0; dmi < 4; ++dmi) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float g = (mh == 0) ? acc_g[dmi][e] : acc_g[4 + dmi][e];
        float u = (mh == 0) ? acc_u[dmi][e] : acc_u[4 + dmi][e];
        if (lim > 0.0f) { g = fminf(g, lim); u = fminf(fmaxf(u, -lim), lim); }
        float d = 1.0f + exp2f(-g * 1.4426950408889634f);
        float r = __builtin_amdgcn_rcpf(d);
        r = r * fmaf(-d, r, 2.0f);
        smem.swi_u16[dmi * 16 + e * 2 + l_half][wn + lane16] = f32_to_bf16_rne((g * r) * u);
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    const uint32_t r_lim = min(64u, m_valid - r_base);
    for (uint32_t r = static_cast<uint32_t>(wave); r < r_lim; r += 8u) {
      uint16_t* dst_r = mid_base + (size_t)(r_base + r) * N;
#pragma unroll
      for (int blk32 = 0; blk32 < 4; ++blk32) {
        int col = blk32 * 32 + lane;
        if (n0 + static_cast<uint32_t>(col) < static_cast<uint32_t>(N)) {
          float vf = __uint_as_float(static_cast<uint32_t>(smem.swi_u16[r][col]) << 16);
          float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
          float s, inv_s;
          ue8m0_scale_inv_e4m3(amax, s, inv_s);
          dst_r[col] = f32_to_bf16_rne(round_e4m3_f32_mx(vf * inv_s) * s);
        }
      }
    }
  }
}

// Wave 56B (Brief #7 §4 Breakthrough B): 1x8 Zero-LDS-B Grouped 32x128 BK=64 W1+W3+SwiGLU+AQ!
// Replaces 4/8-idle-wave half_m=1 tail32: ALL 8 waves active, 0 B-LDS (9.2 KiB total!), nt_w, <=96 VGPRs!
extern "C" __global__ __launch_bounds__(256, 4)
void k_mxfp4_grouped_w1w3_swiglu_aq_32x128(
    uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ xgath_bf16,
    const uint8_t* __restrict__ wbuf_base,
    const int32_t* __restrict__ row_idxs,
    const GroupedMoeTileDesc* __restrict__ tiles,
    int N, int K, float lim) {
  __shared__ union {
    struct {
      __align__(16) uint16_t a[32][72];       // 4,608 B (ZERO B-tile LDS!)
    } mm;
    __align__(16) uint16_t swi_u16[32][144];  // 9,216 B 1-pass epilogue!
  } smem;

  const GroupedMoeTileDesc td = tiles[blockIdx.x];
  const uint8_t* w1_code  = wbuf_base + td.w1_code_off;
  const uint8_t* w1_scale = wbuf_base + td.w1_scale_off;
  const uint8_t* w3_code  = wbuf_base + td.w3_code_off;
  const uint8_t* w3_scale = wbuf_base + td.w3_scale_off;
  const uint32_t m_valid  = td.m_valid;
  const uint32_t n0       = td.n_tile_idx * 128u;
  const uint32_t pal32    = td.pal32;
  const bool     direct_x = (td.flags & 1u) != 0u;
  const bool     nt_w     = (td.flags & 2u) != 0u;

  const int tid     = threadIdx.x;
  const int wave    = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane    = tid & 31;
  const int lane16  = lane & 15;
  const int l_half  = lane >> 4;
  const bool lo_half = (l_half == 0);
  const int wn      = wave * 16;

  f32x8 acc_g[2], acc_u[2];
  acc_g[0] = f32x8{0,0,0,0,0,0,0,0}; acc_g[1] = f32x8{0,0,0,0,0,0,0,0};
  acc_u[0] = f32x8{0,0,0,0,0,0,0,0}; acc_u[1] = f32x8{0,0,0,0,0,0,0,0};

  const int nblk     = K >> 5;
  const int nblk2    = nblk >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half   = K >> 1;

  const uint16_t* x_base = direct_x ? (xgath_bf16 + (size_t)td.mid_row_base * K) : x_bf16;
  const int32_t*  ridx_p = row_idxs + td.row_idx_off;
  const int ar_base = tid >> 3;
  const int ac      = tid & 7;
  const bool a_ok   = (static_cast<uint32_t>(ar_base) < m_valid);
  const uint64_t a_off0 = (a_ok ? (direct_x ? static_cast<uint64_t>(ar_base) : static_cast<uint64_t>(ridx_p[ar_base])) : 0ULL) *
                          static_cast<uint64_t>(K) + static_cast<uint64_t>(ac * 8);

  const int br_ld = lane >> 1;
  const int bh_ld = lane & 1;
  const bool is_same = (lane < 8) || (lane >= 24);
  const uint32_t bgn_ld = min(n0 + static_cast<uint32_t>(wn + br_ld), static_cast<uint32_t>(N - 1));
  const uint32_t b_ld_off = bgn_ld * static_cast<uint32_t>(k_half) + static_cast<uint32_t>(bh_ld * 16);
  const uint32_t s_ld_off = bgn_ld * static_cast<uint32_t>(s_stride);

  const int phase0 = (nblk2 > 8) ? static_cast<int>((td.n_tile_idx * 5u) & 7u) : 0;
  auto kb_at = [&](int k) -> int { int v = k + phase0; return v >= nblk2 ? (v - nblk2) : v; };

  struct FragPack { u32x4 lo, hi; };
  struct FragU32  { uint32_t v[8]; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const int kc = kb_at(kb);
    const uint32_t ak = static_cast<uint32_t>(kc * 64);
    const uint32_t bk = static_cast<uint32_t>(kc * 32);
    const int sk = kc * 2 + bh_ld;
    const u32x4 z{0, 0, 0, 0};
    u32x4 ar0 = a_ok ? *reinterpret_cast<const u32x4*>(x_base + a_off0 + ak) : z;
    const uint8_t* w1p = w1_code + b_ld_off + bk;
    const uint8_t* w3p = w3_code + b_ld_off + bk;
    u32x4 b1v = nt_w ? nt_load_b128(w1p) : *reinterpret_cast<const u32x4*>(w1p);
    u32x4 b3v = nt_w ? nt_load_b128(w3p) : *reinterpret_cast<const u32x4*>(w3p);
    uint32_t sc1 = static_cast<uint32_t>(read_scale_e8m0(w1_scale + s_ld_off, sk, pal32));
    uint32_t sc3 = static_cast<uint32_t>(read_scale_e8m0(w3_scale + s_ld_off, sk, pal32));
    *reinterpret_cast<u32x4*>(&smem.mm.a[ar_base][ac * 8]) = ar0;
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    uint32_t pk_h0[4], pk_h1[4], s_h0, s_h1;
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      transpose_2lane_packed(b1v[wi], b3v[wi], pk_h0[wi], pk_h1[wi], lo_half, is_same);
    }
    transpose_2lane_packed(sc1, sc3, s_h0, s_h1, lo_half, is_same);

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      uint32_t h_lo, h_hi, l_lo, l_hi;
      make_e2m1_scaled_tables(static_cast<uint8_t>((kh == 0) ? s_h0 : s_h1), h_lo, h_hi, l_lo, l_hi);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int kk = (kh * 2 + sub) * 16;
        uint32_t w0 = (kh == 0) ? pk_h0[sub * 2 + 0] : pk_h1[sub * 2 + 0];
        uint32_t w1 = (kh == 0) ? pk_h0[sub * 2 + 1] : pk_h1[sub * 2 + 1];
        uint32_t own[8], fb0_u[8], fb1_u[8];
        unpack_e2m1_8_scaled_v2(w0, h_lo, h_hi, l_lo, l_hi, own[0], own[1], own[2], own[3]);
        unpack_e2m1_8_scaled_v2(w1, h_lo, h_hi, l_lo, l_hi, own[4], own[5], own[6], own[7]);
        broadcast_b_pair_zero_lds(own, fb0_u, fb1_u, lo_half);
        bf16x16 fb0 = __builtin_bit_cast(bf16x16, FragU32{{fb0_u[0],fb0_u[1],fb0_u[2],fb0_u[3],fb0_u[4],fb0_u[5],fb0_u[6],fb0_u[7]}});
        bf16x16 fb1 = __builtin_bit_cast(bf16x16, FragU32{{fb1_u[0],fb1_u[1],fb1_u[2],fb1_u[3],fb1_u[4],fb1_u[5],fb1_u[6],fb1_u[7]}});
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const u32x4* ap = reinterpret_cast<const u32x4*>(&smem.mm.a[mi * 16 + lane16][kk]);
          bf16x16 fa = __builtin_bit_cast(bf16x16, FragPack{ap[0], ap[1]});
          acc_g[mi] = wmma_bf16_safe(fa, fb0, acc_g[mi]);
          acc_u[mi] = wmma_bf16_safe(fa, fb1, acc_u[mi]);
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float g = acc_g[mi][e];
      float u = acc_u[mi][e];
      if (lim > 0.0f) { g = fminf(g, lim); u = fminf(fmaxf(u, -lim), lim); }
      float d = 1.0f + exp2f(-g * 1.4426950408889634f);
      float r = __builtin_amdgcn_rcpf(d);
      r = r * fmaf(-d, r, 2.0f);
      smem.swi_u16[mi * 16 + e * 2 + l_half][wn + lane16] = f32_to_bf16_rne((g * r) * u);
    }
  }
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  uint16_t* mid_base = mid_bf16 + (size_t)td.mid_row_base * N + n0;
  for (uint32_t r = static_cast<uint32_t>(wave); r < m_valid; r += 8u) {
    uint16_t* dst_r = mid_base + (size_t)r * N;
#pragma unroll
    for (int blk32 = 0; blk32 < 4; ++blk32) {
      int col = blk32 * 32 + lane;
      if (n0 + static_cast<uint32_t>(col) < static_cast<uint32_t>(N)) {
        float vf = __uint_as_float(static_cast<uint32_t>(smem.swi_u16[r][col]) << 16);
        float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
        float s, inv_s;
        ue8m0_scale_inv_e4m3(amax, s, inv_s);
        dst_r[col] = f32_to_bf16_rne(round_e4m3_f32_mx(vf * inv_s) * s);
      }
    }
  }
}

// Blueprint A1-Tail: Multi-Expert Grouped 64x64 (or 32x64) BK=64 Fused W1+W3+SwiGLU+AQ (2 WGs/CU!)
// Grid: (total_tail_tiles, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2)
void k_mxfp4_grouped_w1w3_swiglu_aq_tail(
    uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ xgath_bf16,
    const uint8_t* __restrict__ wbuf_base,
    const int32_t* __restrict__ row_idxs,
    const GroupedMoeTileDesc* __restrict__ tiles,
    int N, int K, float lim) {
  __shared__ union {
    struct {
      __align__(16) uint16_t a[64][72];      //  9,216 B
      __align__(16) uint16_t b1[64][72];     //  9,216 B
      __align__(16) uint16_t b3[64][72];     //  9,216 B -> 27,648 B (2 WGs/CU!)
    } mm;
    __align__(16) uint16_t swi_u16[64][80];  // 10,240 B (stride 40 dw = 8 mod 32 -> 1.00x!)
  } smem;

  const GroupedMoeTileDesc td = tiles[blockIdx.x];
  const uint8_t* w1_code  = wbuf_base + td.w1_code_off;
  const uint8_t* w1_scale = wbuf_base + td.w1_scale_off;
  const uint8_t* w3_code  = wbuf_base + td.w3_code_off;
  const uint8_t* w3_scale = wbuf_base + td.w3_scale_off;
  const uint32_t m_valid  = td.m_valid;
  const uint32_t n0       = td.n_tile_idx * 64u;
  const uint32_t pal32    = td.pal32;
  const bool     direct_x = (td.flags & 1u) != 0u;
  const bool     nt_w     = (td.flags & 2u) != 0u;
  const bool     half_m   = (td.flags & 4u) != 0u;

  const int tid    = threadIdx.x;
  const int wave   = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane   = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int wm     = (wave >> 1) * 16; // 0, 16, 32, 48
  const int wn     = (wave & 1) * 32;  // 0, 32

  f32x8 acc_g[2], acc_u[2];
  acc_g[0] = f32x8{0,0,0,0,0,0,0,0}; acc_g[1] = f32x8{0,0,0,0,0,0,0,0};
  acc_u[0] = f32x8{0,0,0,0,0,0,0,0}; acc_u[1] = f32x8{0,0,0,0,0,0,0,0};

  const int nblk     = K >> 5;
  const int nblk2    = nblk >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half   = K >> 1;

  const uint16_t* x_base = direct_x ? (xgath_bf16 + (size_t)td.mid_row_base * K) : x_bf16;
  const int32_t*  ridx_p = row_idxs + td.row_idx_off;
  const int ar_base = tid >> 3;
  const int ac      = tid & 7;
  uint64_t a_off[2];
  uint32_t a_mask = 0u;
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    uint32_t r = rp * 32u + static_cast<uint32_t>(ar_base);
    bool ok = (r < m_valid);
    if (ok) a_mask |= (1u << rp);
    uint64_t src_r = ok ? (direct_x ? static_cast<uint64_t>(r) : static_cast<uint64_t>(ridx_p[r])) : 0ULL;
    a_off[rp] = src_r * static_cast<uint64_t>(K) + static_cast<uint64_t>(ac * 8);
  }

  const int is_w3   = (tid >= 128) ? 1 : 0;
  const int lt      = tid & 127;
  const int br      = lt >> 1;
  const int bh      = lt & 1;
  const uint8_t* wc_base = is_w3 ? w3_code  : w1_code;
  const uint8_t* ws_base = is_w3 ? w3_scale : w1_scale;
  uint32_t bgn = min(n0 + static_cast<uint32_t>(br), static_cast<uint32_t>(N - 1));
  uint32_t b_off = bgn * static_cast<uint32_t>(k_half) + static_cast<uint32_t>(bh * 16);
  uint32_t s_off = bgn * static_cast<uint32_t>(s_stride);

  const int phase0 = (nblk2 > 8) ? static_cast<int>((td.n_tile_idx * 5u) & 7u) : 0;
  auto kb_at = [&](int k) -> int { int v = k + phase0; return v >= nblk2 ? (v - nblk2) : v; };

  u32x4 a_reg[2], b_reg;
  uint8_t s_reg;
  {
    const int k0 = kb_at(0);
    const uint32_t ak = static_cast<uint32_t>(k0 * 64);
    const uint32_t bk = static_cast<uint32_t>(k0 * 32);
    const int sk = k0 * 2 + bh;
    a_reg[0] = *reinterpret_cast<const u32x4*>(x_base + a_off[0] + ak);
    a_reg[1] = (!half_m) ? *reinterpret_cast<const u32x4*>(x_base + a_off[1] + ak) : u32x4{0,0,0,0};
    const uint8_t* bp = wc_base + b_off + bk;
    b_reg = nt_w ? nt_load_b128(bp) : *reinterpret_cast<const u32x4*>(bp);
    s_reg = read_scale_e8m0(ws_base + s_off, sk, pal32);
  }

  struct FragPack { u32x4 lo, hi; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
    *reinterpret_cast<u32x4*>(&smem.mm.a[ar_base][ac * 8]) = (a_mask & 1u) ? a_reg[0] : z;
    if (!half_m) *reinterpret_cast<u32x4*>(&smem.mm.a[32 + ar_base][ac * 8]) = (a_mask & 2u) ? a_reg[1] : z;
    {
      uint32_t h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3;
      make_e2m1_scaled_tables(s_reg, h_lo, h_hi, l_lo, l_hi);
      uint16_t* b_dst_row = is_w3 ? smem.mm.b3[br] : smem.mm.b1[br];
      u32x4* dstB = reinterpret_cast<u32x4*>(&b_dst_row[bh * 32]);
      unpack_e2m1_8_scaled_v2(b_reg[0], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3); dstB[0] = u32x4{p0,p1,p2,p3};
      unpack_e2m1_8_scaled_v2(b_reg[1], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3); dstB[1] = u32x4{p0,p1,p2,p3};
      unpack_e2m1_8_scaled_v2(b_reg[2], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3); dstB[2] = u32x4{p0,p1,p2,p3};
      unpack_e2m1_8_scaled_v2(b_reg[3], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3); dstB[3] = u32x4{p0,p1,p2,p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const uint32_t ak = static_cast<uint32_t>(nk * 64);
      const uint32_t bk = static_cast<uint32_t>(nk * 32);
      const int sk = nk * 2 + bh;
      a_reg[0] = *reinterpret_cast<const u32x4*>(x_base + a_off[0] + ak);
      if (!half_m) a_reg[1] = *reinterpret_cast<const u32x4*>(x_base + a_off[1] + ak);
      const uint8_t* bp = wc_base + b_off + bk;
      b_reg = nt_w ? nt_load_b128(bp) : *reinterpret_cast<const u32x4*>(bp);
      s_reg = read_scale_e8m0(ws_base + s_off, sk, pal32);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    if (!half_m || wm < 32) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int kk = ks * 16;
        const u32x4* ap   = reinterpret_cast<const u32x4*>(&smem.mm.a[wm + lane16][kk]);
        const u32x4* b1p0 = reinterpret_cast<const u32x4*>(&smem.mm.b1[wn + 0  + lane16][kk]);
        const u32x4* b3p0 = reinterpret_cast<const u32x4*>(&smem.mm.b3[wn + 0  + lane16][kk]);
        bf16x16 fa   = __builtin_bit_cast(bf16x16, FragPack{ap[0], ap[1]});
        bf16x16 fb_c = __builtin_bit_cast(bf16x16, FragPack{b1p0[0], b1p0[1]});
        bf16x16 fb_n = __builtin_bit_cast(bf16x16, FragPack{b3p0[0], b3p0[1]});
        __builtin_amdgcn_sched_barrier(0);
        acc_g[0] = wmma_bf16_safe(fa, fb_c, acc_g[0]);
        const u32x4* b1p1 = reinterpret_cast<const u32x4*>(&smem.mm.b1[wn + 16 + lane16][kk]);
        fb_c = __builtin_bit_cast(bf16x16, FragPack{b1p1[0], b1p1[1]});
        __builtin_amdgcn_sched_barrier(0);
        acc_u[0] = wmma_bf16_safe(fa, fb_n, acc_u[0]);
        const u32x4* b3p1 = reinterpret_cast<const u32x4*>(&smem.mm.b3[wn + 16 + lane16][kk]);
        fb_n = __builtin_bit_cast(bf16x16, FragPack{b3p1[0], b3p1[1]});
        __builtin_amdgcn_sched_barrier(0);
        acc_g[1] = wmma_bf16_safe(fa, fb_c, acc_g[1]);
        __builtin_amdgcn_sched_barrier(0);
        acc_u[1] = wmma_bf16_safe(fa, fb_n, acc_u[1]);
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  if (!half_m || wm < 32) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float g = acc_g[ni][e];
        float u = acc_u[ni][e];
        if (lim > 0.0f) { g = fminf(g, lim); u = fminf(fmaxf(u, -lim), lim); }
        float d = 1.0f + exp2f(-g * 1.4426950408889634f);
        float r = __builtin_amdgcn_rcpf(d);
        r = r * fmaf(-d, r, 2.0f);
        smem.swi_u16[wm + e * 2 + l_half][wn + ni * 16 + lane16] = f32_to_bf16_rne((g * r) * u);
      }
    }
  }
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  uint16_t* mid_base = mid_bf16 + (size_t)td.mid_row_base * N + n0;
  for (uint32_t r = static_cast<uint32_t>(wave); r < m_valid; r += 8u) {
    uint16_t* dst_r = mid_base + (size_t)r * N;
#pragma unroll
    for (int blk32 = 0; blk32 < 2; ++blk32) {
      int col = blk32 * 32 + lane;
      if (n0 + static_cast<uint32_t>(col) < static_cast<uint32_t>(N)) {
        float vf = __uint_as_float(static_cast<uint32_t>(smem.swi_u16[r][col]) << 16);
        float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
        float s, inv_s;
        ue8m0_scale_inv_e4m3(amax, s, inv_s);
        dst_r[col] = f32_to_bf16_rne(round_e4m3_f32_mx(vf * inv_s) * s);
      }
    }
  }
}

// Wave 40 (Lane 2 Crown Jewel): 1x8 Zero-LDS-B Multi-Expert Grouped 128x256 BK=64 W2 + Coalesced Scatter!
// - Eliminates 36,864 B sB LDS (55,296 -> 18,432 B!) -> UNLOCKS 2 WGs/CU (16 waves/CU, 8w/SIMD)!
// - Grid: (total_body_tiles, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __attribute__((amdgpu_waves_per_eu(8, 8))) __launch_bounds__(256)
void k_mxfp4_grouped_w2_scatter_128x256(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_bf16,
    const uint8_t* __restrict__ wbuf_base,
    const int32_t* __restrict__ row_idxs,
    const float* __restrict__ route_wts,
    const GroupedMoeTileDesc* __restrict__ tiles,
    int N, int K) {
  __shared__ union {
    struct {
      __align__(16) uint16_t a[128][72];      // 18,432 B (ZERO B-tile LDS! -66.7% LDS -> 2.0 WGs/CU!)
    } mm;
    struct {
      __align__(16) float out[16][272];       // 17,408 B
      int32_t dst_r[128];                     //    512 B
      float   rw[128];                        //    512 B -> 18,432 B EXACT union!
    } ep;
  } smem;

  const GroupedMoeTileDesc td = tiles[blockIdx.x];
  const uint8_t* w_code  = wbuf_base + td.w1_code_off;
  const uint8_t* w_scale = wbuf_base + td.w1_scale_off;
  const uint32_t m_valid = td.m_valid;
  const uint32_t n0      = td.n_tile_idx * 256u;
  const uint32_t pal32   = td.pal32;
  const bool     nt_w    = (td.flags & 2u) != 0u;

  const int tid     = threadIdx.x;
  const int wave    = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane    = tid & 31;
  const int lane16  = lane & 15;
  const int l_half  = lane >> 4;
  const bool lo_half = (l_half == 0);
  const int wn      = wave * 32;

  f32x8 acc[8][2];
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    acc[mi][0] = f32x8{0,0,0,0,0,0,0,0};
    acc[mi][1] = f32x8{0,0,0,0,0,0,0,0};
  }

  const int nblk     = K >> 5;
  const int nblk2    = nblk >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half   = K >> 1;

  const uint16_t* x_base = mid_bf16 + (size_t)td.mid_row_base * K;
  const int ar_base = tid >> 3;
  const int ac      = tid & 7;
  const uint32_t a_row_stride32 = 32u * static_cast<uint32_t>(K);
  const uint32_t a_off0 = static_cast<uint32_t>(ar_base) * static_cast<uint32_t>(K) + static_cast<uint32_t>(ac * 8);
  uint32_t a_mask = 0u;
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    if (rp * 32u + static_cast<uint32_t>(ar_base) < m_valid) a_mask |= (1u << rp);
  }

  // Wave 40D: 2 threads/row coalesced 32B loads + ZERO-LDS v_permlane16/x16 pre-unpack transpose!
  const int br_ld = lane >> 1; // 0..15
  const int bh_ld = lane & 1;  // 0 or 1
  const bool is_same = (lane < 8) || (lane >= 24);
  const uint32_t bgn0 = min(n0 + static_cast<uint32_t>(wn + br_ld),      static_cast<uint32_t>(N - 1));
  const uint32_t bgn1 = min(n0 + static_cast<uint32_t>(wn + 16 + br_ld), static_cast<uint32_t>(N - 1));
  const uint32_t b_ld_off0 = bgn0 * static_cast<uint32_t>(k_half) + static_cast<uint32_t>(bh_ld * 16);
  const uint32_t b_ld_off1 = bgn1 * static_cast<uint32_t>(k_half) + static_cast<uint32_t>(bh_ld * 16);
  const uint32_t s_ld_off0 = bgn0 * static_cast<uint32_t>(s_stride);
  const uint32_t s_ld_off1 = bgn1 * static_cast<uint32_t>(s_stride);

  const int phase0 = (nblk2 > 8) ? static_cast<int>((td.n_tile_idx * 5u) & 7u) : 0;
  auto kb_at = [&](int k) -> int { int v = k + phase0; return v >= nblk2 ? (v - nblk2) : v; };

  struct FragPack { u32x4 lo, hi; };
  struct FragU32  { uint32_t v[8]; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const int kc = kb_at(kb);
    const uint32_t ak = static_cast<uint32_t>(kc * 64);
    const uint32_t bk = static_cast<uint32_t>(kc * 32);
    const int sk = kc * 2 + bh_ld;
    const u32x4 z{0, 0, 0, 0};
    asm volatile("s_setprio 0" ::: "memory");
    u32x4 ar0 = (a_mask & 1u) ? *reinterpret_cast<const u32x4*>(x_base + a_off0 + ak) : z;
    u32x4 ar1 = (a_mask & 2u) ? *reinterpret_cast<const u32x4*>(x_base + a_off0 + a_row_stride32 + ak) : z;
    const uint8_t* w0p = w_code + b_ld_off0 + bk;
    u32x4 bv0 = nt_w ? nt_load_b128(w0p) : *reinterpret_cast<const u32x4*>(w0p);
    uint32_t sc0 = static_cast<uint32_t>(read_scale_e8m0(w_scale + s_ld_off0, sk, pal32));
    *reinterpret_cast<u32x4*>(&smem.mm.a[0  + ar_base][ac * 8]) = ar0;
    *reinterpret_cast<u32x4*>(&smem.mm.a[32 + ar_base][ac * 8]) = ar1;

    u32x4 ar2 = (a_mask & 4u) ? *reinterpret_cast<const u32x4*>(x_base + a_off0 + a_row_stride32 * 2u + ak) : z;
    u32x4 ar3 = (a_mask & 8u) ? *reinterpret_cast<const u32x4*>(x_base + a_off0 + a_row_stride32 * 3u + ak) : z;
    const uint8_t* w1p = w_code + b_ld_off1 + bk;
    u32x4 bv1 = nt_w ? nt_load_b128(w1p) : *reinterpret_cast<const u32x4*>(w1p);
    uint32_t sc1 = static_cast<uint32_t>(read_scale_e8m0(w_scale + s_ld_off1, sk, pal32));
    *reinterpret_cast<u32x4*>(&smem.mm.a[64 + ar_base][ac * 8]) = ar2;
    *reinterpret_cast<u32x4*>(&smem.mm.a[96 + ar_base][ac * 8]) = ar3;
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    uint32_t pk_h0[4], pk_h1[4], s_h0, s_h1;
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      transpose_2lane_packed(bv0[wi], bv1[wi], pk_h0[wi], pk_h1[wi], lo_half, is_same);
    }
    transpose_2lane_packed(sc0, sc1, s_h0, s_h1, lo_half, is_same);
    asm volatile("s_setprio 1" ::: "memory");

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      uint32_t h_lo, h_hi, l_lo, l_hi;
      make_e2m1_scaled_tables(static_cast<uint8_t>((kh == 0) ? s_h0 : s_h1), h_lo, h_hi, l_lo, l_hi);

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int kk = (kh * 2 + sub) * 16;
        uint32_t w0 = (kh == 0) ? pk_h0[sub * 2 + 0] : pk_h1[sub * 2 + 0];
        uint32_t w1 = (kh == 0) ? pk_h0[sub * 2 + 1] : pk_h1[sub * 2 + 1];
        uint32_t own[8], fb0_u[8], fb1_u[8];
        unpack_e2m1_8_scaled_v2(w0, h_lo, h_hi, l_lo, l_hi, own[0], own[1], own[2], own[3]);
        unpack_e2m1_8_scaled_v2(w1, h_lo, h_hi, l_lo, l_hi, own[4], own[5], own[6], own[7]);
        broadcast_b_pair_zero_lds(own, fb0_u, fb1_u, lo_half);
        bf16x16 fb0 = __builtin_bit_cast(bf16x16, FragU32{{fb0_u[0],fb0_u[1],fb0_u[2],fb0_u[3],fb0_u[4],fb0_u[5],fb0_u[6],fb0_u[7]}});
        bf16x16 fb1 = __builtin_bit_cast(bf16x16, FragU32{{fb1_u[0],fb1_u[1],fb1_u[2],fb1_u[3],fb1_u[4],fb1_u[5],fb1_u[6],fb1_u[7]}});

#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
          const u32x4* ap = reinterpret_cast<const u32x4*>(&smem.mm.a[mi * 16 + lane16][kk]);
          bf16x16 fa = __builtin_bit_cast(bf16x16, FragPack{ap[0], ap[1]});
          acc[mi][0] = wmma_bf16_safe(fa, fb0, acc[mi][0]);
          acc[mi][1] = wmma_bf16_safe(fa, fb1, acc[mi][1]);
        }
      }
    }

    asm volatile("s_setprio 0\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  // 8-Pass 18 KiB Dead-LDS Coalesced glc=0 Fire-and-Forget Atomic Scatter (keeps total LDS == 18,432 B!)
  if (tid < static_cast<int>(m_valid)) {
    smem.ep.dst_r[tid] = row_idxs[td.row_idx_off + tid];
    smem.ep.rw[tid]    = route_wts[td.row_idx_off + tid];
  }
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    const int r_base = mi * 16;
    if (r_base >= static_cast<int>(m_valid)) break;
    if (mi > 0) asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r_loc = e * 2 + l_half;
      smem.ep.out[r_loc][wn + 0  + lane16] = acc[mi][0][e];
      smem.ep.out[r_loc][wn + 16 + lane16] = acc[mi][1][e];
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    for (int r_loc = wave; r_loc < 16; r_loc += 8) {
      const int gm = r_base + r_loc;
      if (gm < static_cast<int>(m_valid)) {
        const int dst_r = __builtin_amdgcn_readfirstlane(smem.ep.dst_r[gm]);
        const float rw  = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(smem.ep.rw[gm])));
        float* dst_row  = y_acc_f32 + (size_t)dst_r * N + n0;
        const float* src_lds = &smem.ep.out[r_loc][0];
#pragma unroll
        for (int c = 0; c < 256; c += 32) {
          const int col = c + lane;
          if (n0 + static_cast<uint32_t>(col) < static_cast<uint32_t>(N)) {
            atomicAdd(&dst_row[col], rw * src_lds[col]);
          }
        }
      }
    }
  }
}

// Blueprint A2-Tail: Multi-Expert Grouped 64x128 (or 32x128) BK=64 W2 + LDS-Coalesced glc=0 Atomic Scatter (2 WGs/CU!)
// Grid: (total_tail_tiles, 1, 1), Block: (256, 1, 1)
// Wave 56B (Brief #7 §4 Breakthrough B): 1x8 Zero-LDS-B Grouped 32x256 BK=64 W2 + Coalesced Scatter!
// Replaces 4/8-idle-wave half_m=1 tail32: ALL 8 waves active, 0 B-LDS, nt_w, <=96 VGPRs!
extern "C" __global__ __launch_bounds__(256, 2)
void k_mxfp4_grouped_w2_scatter_32x256(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_bf16,
    const uint8_t* __restrict__ wbuf_base,
    const int32_t* __restrict__ row_idxs,
    const float* __restrict__ route_wts,
    const GroupedMoeTileDesc* __restrict__ tiles,
    int N, int K) {
  __shared__ union {
    struct {
      __align__(16) uint16_t a[32][72];       //  4,608 B (ZERO B-tile LDS!)
    } mm;
    struct {
      __align__(16) float out[16][272];       // 17,408 B
      int32_t dst_r[32];                      //    128 B
      float   rw[32];                         //    128 B -> 17,664 B (2 WGs/CU!)
    } ep;
  } smem;

  const GroupedMoeTileDesc td = tiles[blockIdx.x];
  const uint8_t* w_code  = wbuf_base + td.w1_code_off;
  const uint8_t* w_scale = wbuf_base + td.w1_scale_off;
  const uint32_t m_valid = td.m_valid;
  const uint32_t n0      = td.n_tile_idx * 256u;
  const uint32_t pal32   = td.pal32;
  const bool     nt_w    = (td.flags & 2u) != 0u;

  const int tid     = threadIdx.x;
  const int wave    = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane    = tid & 31;
  const int lane16  = lane & 15;
  const int l_half  = lane >> 4;
  const bool lo_half = (l_half == 0);
  const int wn      = wave * 32;

  f32x8 acc[2][2];
  acc[0][0] = f32x8{0,0,0,0,0,0,0,0}; acc[0][1] = f32x8{0,0,0,0,0,0,0,0};
  acc[1][0] = f32x8{0,0,0,0,0,0,0,0}; acc[1][1] = f32x8{0,0,0,0,0,0,0,0};

  const int nblk     = K >> 5;
  const int nblk2    = nblk >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half   = K >> 1;

  const uint16_t* x_base = mid_bf16 + (size_t)td.mid_row_base * K;
  const int ar_base = tid >> 3;
  const int ac      = tid & 7;
  const bool a_ok   = (static_cast<uint32_t>(ar_base) < m_valid);
  const uint32_t a_off0 = static_cast<uint32_t>(ar_base) * static_cast<uint32_t>(K) + static_cast<uint32_t>(ac * 8);

  const int br_ld = lane >> 1;
  const int bh_ld = lane & 1;
  const bool is_same = (lane < 8) || (lane >= 24);
  const uint32_t bgn0 = min(n0 + static_cast<uint32_t>(wn + br_ld),      static_cast<uint32_t>(N - 1));
  const uint32_t bgn1 = min(n0 + static_cast<uint32_t>(wn + 16 + br_ld), static_cast<uint32_t>(N - 1));
  const uint32_t b_ld_off0 = bgn0 * static_cast<uint32_t>(k_half) + static_cast<uint32_t>(bh_ld * 16);
  const uint32_t b_ld_off1 = bgn1 * static_cast<uint32_t>(k_half) + static_cast<uint32_t>(bh_ld * 16);
  const uint32_t s_ld_off0 = bgn0 * static_cast<uint32_t>(s_stride);
  const uint32_t s_ld_off1 = bgn1 * static_cast<uint32_t>(s_stride);

  const int phase0 = (nblk2 > 8) ? static_cast<int>((td.n_tile_idx * 5u) & 7u) : 0;
  auto kb_at = [&](int k) -> int { int v = k + phase0; return v >= nblk2 ? (v - nblk2) : v; };

  struct FragPack { u32x4 lo, hi; };
  struct FragU32  { uint32_t v[8]; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const int kc = kb_at(kb);
    const uint32_t ak = static_cast<uint32_t>(kc * 64);
    const uint32_t bk = static_cast<uint32_t>(kc * 32);
    const int sk = kc * 2 + bh_ld;
    const u32x4 z{0, 0, 0, 0};
    u32x4 ar0 = a_ok ? *reinterpret_cast<const u32x4*>(x_base + a_off0 + ak) : z;
    const uint8_t* w0p = w_code + b_ld_off0 + bk;
    const uint8_t* w1p = w_code + b_ld_off1 + bk;
    u32x4 bv0 = nt_w ? nt_load_b128(w0p) : *reinterpret_cast<const u32x4*>(w0p);
    u32x4 bv1 = nt_w ? nt_load_b128(w1p) : *reinterpret_cast<const u32x4*>(w1p);
    uint32_t sc0 = static_cast<uint32_t>(read_scale_e8m0(w_scale + s_ld_off0, sk, pal32));
    uint32_t sc1 = static_cast<uint32_t>(read_scale_e8m0(w_scale + s_ld_off1, sk, pal32));
    *reinterpret_cast<u32x4*>(&smem.mm.a[ar_base][ac * 8]) = ar0;
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    uint32_t pk_h0[4], pk_h1[4], s_h0, s_h1;
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      transpose_2lane_packed(bv0[wi], bv1[wi], pk_h0[wi], pk_h1[wi], lo_half, is_same);
    }
    transpose_2lane_packed(sc0, sc1, s_h0, s_h1, lo_half, is_same);

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      uint32_t h_lo, h_hi, l_lo, l_hi;
      make_e2m1_scaled_tables(static_cast<uint8_t>((kh == 0) ? s_h0 : s_h1), h_lo, h_hi, l_lo, l_hi);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int kk = (kh * 2 + sub) * 16;
        uint32_t w0 = (kh == 0) ? pk_h0[sub * 2 + 0] : pk_h1[sub * 2 + 0];
        uint32_t w1 = (kh == 0) ? pk_h0[sub * 2 + 1] : pk_h1[sub * 2 + 1];
        uint32_t own[8], fb0_u[8], fb1_u[8];
        unpack_e2m1_8_scaled_v2(w0, h_lo, h_hi, l_lo, l_hi, own[0], own[1], own[2], own[3]);
        unpack_e2m1_8_scaled_v2(w1, h_lo, h_hi, l_lo, l_hi, own[4], own[5], own[6], own[7]);
        broadcast_b_pair_zero_lds(own, fb0_u, fb1_u, lo_half);
        bf16x16 fb0 = __builtin_bit_cast(bf16x16, FragU32{{fb0_u[0],fb0_u[1],fb0_u[2],fb0_u[3],fb0_u[4],fb0_u[5],fb0_u[6],fb0_u[7]}});
        bf16x16 fb1 = __builtin_bit_cast(bf16x16, FragU32{{fb1_u[0],fb1_u[1],fb1_u[2],fb1_u[3],fb1_u[4],fb1_u[5],fb1_u[6],fb1_u[7]}});
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const u32x4* ap = reinterpret_cast<const u32x4*>(&smem.mm.a[mi * 16 + lane16][kk]);
          bf16x16 fa = __builtin_bit_cast(bf16x16, FragPack{ap[0], ap[1]});
          acc[mi][0] = wmma_bf16_safe(fa, fb0, acc[mi][0]);
          acc[mi][1] = wmma_bf16_safe(fa, fb1, acc[mi][1]);
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  if (tid < static_cast<int>(m_valid)) {
    smem.ep.dst_r[tid] = row_idxs[td.row_idx_off + tid];
    smem.ep.rw[tid]    = route_wts[td.row_idx_off + tid];
  }
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r_base = mi * 16;
    if (r_base >= static_cast<int>(m_valid)) break;
    if (mi > 0) asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r_loc = e * 2 + l_half;
      smem.ep.out[r_loc][wn + 0  + lane16] = acc[mi][0][e];
      smem.ep.out[r_loc][wn + 16 + lane16] = acc[mi][1][e];
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    for (int r_loc = wave; r_loc < 16; r_loc += 8) {
      const int gm = r_base + r_loc;
      if (gm < static_cast<int>(m_valid)) {
        const int dst_r = __builtin_amdgcn_readfirstlane(smem.ep.dst_r[gm]);
        const float rw  = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(smem.ep.rw[gm])));
        float* dst_row  = y_acc_f32 + (size_t)dst_r * N + n0;
        const float* src_lds = &smem.ep.out[r_loc][0];
#pragma unroll
        for (int c = 0; c < 256; c += 32) {
          const int col = c + lane;
          if (n0 + static_cast<uint32_t>(col) < static_cast<uint32_t>(N)) {
            atomicAdd(&dst_row[col], rw * src_lds[col]);
          }
        }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 2)
void k_mxfp4_grouped_w2_scatter_tail(
    float* __restrict__ y_acc_f32,
    const uint16_t* __restrict__ mid_bf16,
    const uint8_t* __restrict__ wbuf_base,
    const int32_t* __restrict__ row_idxs,
    const float* __restrict__ route_wts,
    const GroupedMoeTileDesc* __restrict__ tiles,
    int N, int K) {
  __shared__ union {
    struct {
      __align__(16) uint16_t a[64][72];   //  9,216 B
      __align__(16) uint16_t b[128][72];  // 18,432 B -> 27,648 B (2 WGs/CU!)
    } mm;
    struct {
      __align__(16) float out[32][144];   // 18,432 B (stride 144 f32 -> 1.00x conflict-free!)
      int32_t dst_r[64];                  //    256 B
      float   rw[64];                     //    256 B -> 18,944 B <= 27,648 B
    } ep;
  } smem;

  const GroupedMoeTileDesc td = tiles[blockIdx.x];
  const uint8_t* w_code  = wbuf_base + td.w1_code_off;
  const uint8_t* w_scale = wbuf_base + td.w1_scale_off;
  const uint32_t m_valid = td.m_valid;
  const uint32_t n0      = td.n_tile_idx * 128u;
  const uint32_t pal32   = td.pal32;
  const bool     nt_w    = (td.flags & 2u) != 0u;
  const bool     half_m  = (td.flags & 4u) != 0u;

  const int tid    = threadIdx.x;
  const int wave   = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane   = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int wm     = (wave >> 2) * 32; // 0 or 32
  const int wn     = (wave & 3) * 32;  // 0, 32, 64, 96

  f32x8 acc[2][2];
  acc[0][0] = f32x8{0,0,0,0,0,0,0,0}; acc[0][1] = f32x8{0,0,0,0,0,0,0,0};
  acc[1][0] = f32x8{0,0,0,0,0,0,0,0}; acc[1][1] = f32x8{0,0,0,0,0,0,0,0};

  const int nblk     = K >> 5;
  const int nblk2    = nblk >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half   = K >> 1;

  const uint16_t* x_base = mid_bf16 + (size_t)td.mid_row_base * K;
  const int ar_base = tid >> 3;
  const int ac      = tid & 7;
  uint32_t a_off[2];
  uint32_t a_mask = 0u;
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    uint32_t r = rp * 32u + static_cast<uint32_t>(ar_base);
    bool ok = (r < m_valid);
    if (ok) a_mask |= (1u << rp);
    uint32_t rr = ok ? r : 0u;
    a_off[rp] = rr * static_cast<uint32_t>(K) + static_cast<uint32_t>(ac * 8);
  }

  const int br = tid >> 1; // 0..127
  const int bh = tid & 1;
  uint32_t bgn = min(n0 + static_cast<uint32_t>(br), static_cast<uint32_t>(N - 1));
  uint32_t b_off = bgn * static_cast<uint32_t>(k_half) + static_cast<uint32_t>(bh * 16);
  uint32_t s_off = bgn * static_cast<uint32_t>(s_stride);

  const int phase0 = (nblk2 > 8) ? static_cast<int>((td.n_tile_idx * 5u) & 7u) : 0;
  auto kb_at = [&](int k) -> int { int v = k + phase0; return v >= nblk2 ? (v - nblk2) : v; };

  u32x4 a_reg[2], b_reg;
  uint8_t s_reg;
  {
    const int k0 = kb_at(0);
    const uint32_t ak = static_cast<uint32_t>(k0 * 64);
    const uint32_t bk = static_cast<uint32_t>(k0 * 32);
    const int sk = k0 * 2 + bh;
    a_reg[0] = *reinterpret_cast<const u32x4*>(x_base + a_off[0] + ak);
    a_reg[1] = (!half_m) ? *reinterpret_cast<const u32x4*>(x_base + a_off[1] + ak) : u32x4{0,0,0,0};
    const uint8_t* bp = w_code + b_off + bk;
    b_reg = nt_w ? nt_load_b128(bp) : *reinterpret_cast<const u32x4*>(bp);
    s_reg = read_scale_e8m0(w_scale + s_off, sk, pal32);
  }

  struct FragPack { u32x4 lo, hi; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
    *reinterpret_cast<u32x4*>(&smem.mm.a[ar_base][ac * 8]) = (a_mask & 1u) ? a_reg[0] : z;
    if (!half_m) *reinterpret_cast<u32x4*>(&smem.mm.a[32 + ar_base][ac * 8]) = (a_mask & 2u) ? a_reg[1] : z;
    {
      uint32_t h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3;
      make_e2m1_scaled_tables(s_reg, h_lo, h_hi, l_lo, l_hi);
      u32x4* dstB = reinterpret_cast<u32x4*>(&smem.mm.b[br][bh * 32]);
      unpack_e2m1_8_scaled_v2(b_reg[0], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3); dstB[0] = u32x4{p0,p1,p2,p3};
      unpack_e2m1_8_scaled_v2(b_reg[1], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3); dstB[1] = u32x4{p0,p1,p2,p3};
      unpack_e2m1_8_scaled_v2(b_reg[2], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3); dstB[2] = u32x4{p0,p1,p2,p3};
      unpack_e2m1_8_scaled_v2(b_reg[3], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3); dstB[3] = u32x4{p0,p1,p2,p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const uint32_t ak = static_cast<uint32_t>(nk * 64);
      const uint32_t bk = static_cast<uint32_t>(nk * 32);
      const int sk = nk * 2 + bh;
      a_reg[0] = *reinterpret_cast<const u32x4*>(x_base + a_off[0] + ak);
      if (!half_m) a_reg[1] = *reinterpret_cast<const u32x4*>(x_base + a_off[1] + ak);
      const uint8_t* bp = w_code + b_off + bk;
      b_reg = nt_w ? nt_load_b128(bp) : *reinterpret_cast<const u32x4*>(bp);
      s_reg = read_scale_e8m0(w_scale + s_off, sk, pal32);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    if (!half_m || wm == 0) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int kk = ks * 16;
        const u32x4* ap0 = reinterpret_cast<const u32x4*>(&smem.mm.a[wm + 0  + lane16][kk]);
        const u32x4* ap1 = reinterpret_cast<const u32x4*>(&smem.mm.a[wm + 16 + lane16][kk]);
        const u32x4* bp0 = reinterpret_cast<const u32x4*>(&smem.mm.b[wn + 0  + lane16][kk]);
        const u32x4* bp1 = reinterpret_cast<const u32x4*>(&smem.mm.b[wn + 16 + lane16][kk]);
        bf16x16 fa0  = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
        bf16x16 fa1  = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
        bf16x16 fb_c = __builtin_bit_cast(bf16x16, FragPack{bp0[0], bp0[1]});
        bf16x16 fb_n = __builtin_bit_cast(bf16x16, FragPack{bp1[0], bp1[1]});
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = wmma_bf16_safe(fa0, fb_c, acc[0][0]);
        acc[1][0] = wmma_bf16_safe(fa1, fb_c, acc[1][0]);
        __builtin_amdgcn_sched_barrier(0);
        acc[0][1] = wmma_bf16_safe(fa0, fb_n, acc[0][1]);
        acc[1][1] = wmma_bf16_safe(fa1, fb_n, acc[1][1]);
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  if (tid < static_cast<int>(m_valid)) {
    smem.ep.dst_r[tid] = row_idxs[td.row_idx_off + tid];
    smem.ep.rw[tid]    = route_wts[td.row_idx_off + tid];
  }
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int r_base = pass * 32;
    if (r_base >= static_cast<int>(m_valid)) break;
    if (pass > 0) asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if ((wave >> 2) == pass) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r_loc = mi * 16 + e * 2 + l_half;
          smem.ep.out[r_loc][wn + 0  + lane16] = acc[mi][0][e];
          smem.ep.out[r_loc][wn + 16 + lane16] = acc[mi][1][e];
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    for (int r_loc = wave; r_loc < 32; r_loc += 8) {
      const int gm = r_base + r_loc;
      if (gm < static_cast<int>(m_valid)) {
        const int dst_r = __builtin_amdgcn_readfirstlane(smem.ep.dst_r[gm]);
        const float rw  = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(smem.ep.rw[gm])));
        float* dst_row  = y_acc_f32 + (size_t)dst_r * N + n0;
        const float* src_lds = &smem.ep.out[r_loc][0];
#pragma unroll
        for (int c = 0; c < 128; c += 32) {
          const int col = c + lane;
          if (n0 + static_cast<uint32_t>(col) < static_cast<uint32_t>(N)) {
            atomicAdd(&dst_row[col], rw * src_lds[col]);
          }
        }
      }
    }
  }
}

// Wave 59A (Brief #8 §2 / Guardrail #W8L3-2): Deterministic 0-ULP 6-Slot Grouped W2 WMMA!
// Exact twin of k_mxfp4_grouped_w2_scatter_tail, replacing atomicAdd with plain coalesced stores
// into y_slots_f32[dst_slot_row * N + n0 + col] (where row_idxs encodes tok_idx * 6 + router_slot).
// Zero atomicAdd, 0-ULP bit-exact deterministic across B=1..32!
extern "C" __global__ __launch_bounds__(256, 2)
void k_mxfp4_grouped_w2_6slot_tail(
    float* __restrict__ y_slots_f32,
    const uint16_t* __restrict__ mid_bf16,
    const uint8_t* __restrict__ wbuf_base,
    const int32_t* __restrict__ slot_row_idxs,
    const float* __restrict__ route_wts,
    const GroupedMoeTileDesc* __restrict__ tiles,
    int N, int K) {
  __shared__ union {
    struct {
      __align__(16) uint16_t a[64][72];
      __align__(16) uint16_t b[128][72];
    } mm;
    struct {
      __align__(16) float out[32][144];
      int32_t dst_r[64];
      float   rw[64];
    } ep;
  } smem;

  const GroupedMoeTileDesc td = tiles[blockIdx.x];
  const uint8_t* w_code  = wbuf_base + td.w1_code_off;
  const uint8_t* w_scale = wbuf_base + td.w1_scale_off;
  const uint32_t m_valid = td.m_valid;
  const uint32_t n0      = td.n_tile_idx * 128u;
  const uint32_t pal32   = td.pal32;
  const bool     nt_w    = (td.flags & 2u) != 0u;
  const bool     half_m  = (td.flags & 4u) != 0u;

  const int tid    = threadIdx.x;
  const int wave   = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane   = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int wm     = (wave >> 2) * 32;
  const int wn     = (wave & 3) * 32;

  f32x8 acc[2][2];
  acc[0][0] = f32x8{0,0,0,0,0,0,0,0}; acc[0][1] = f32x8{0,0,0,0,0,0,0,0};
  acc[1][0] = f32x8{0,0,0,0,0,0,0,0}; acc[1][1] = f32x8{0,0,0,0,0,0,0,0};

  const int nblk     = K >> 5;
  const int nblk2    = nblk >> 1;
  const int s_stride = pal32 ? (nblk >> 2) : nblk;
  const int k_half   = K >> 1;

  const uint16_t* x_base = mid_bf16 + (size_t)td.mid_row_base * K;
  const int ar_base = tid >> 3;
  const int ac      = tid & 7;
  uint32_t a_off[2];
  uint32_t a_mask = 0u;
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    uint32_t r = rp * 32u + static_cast<uint32_t>(ar_base);
    bool ok = (r < m_valid);
    if (ok) a_mask |= (1u << rp);
    uint32_t rr = ok ? r : 0u;
    a_off[rp] = rr * static_cast<uint32_t>(K) + static_cast<uint32_t>(ac * 8);
  }

  const int br = tid >> 1;
  const int bh = tid & 1;
  uint32_t bgn = min(n0 + static_cast<uint32_t>(br), static_cast<uint32_t>(N - 1));
  uint32_t b_off = bgn * static_cast<uint32_t>(k_half) + static_cast<uint32_t>(bh * 16);
  uint32_t s_off = bgn * static_cast<uint32_t>(s_stride);

  const int phase0 = (nblk2 > 8) ? static_cast<int>((td.n_tile_idx * 5u) & 7u) : 0;
  auto kb_at = [&](int k) -> int { int v = k + phase0; return v >= nblk2 ? (v - nblk2) : v; };

  u32x4 a_reg[2], b_reg;
  uint8_t s_reg;
  {
    const int k0 = kb_at(0);
    const uint32_t ak = static_cast<uint32_t>(k0 * 64);
    const uint32_t bk = static_cast<uint32_t>(k0 * 32);
    const int sk = k0 * 2 + bh;
    a_reg[0] = *reinterpret_cast<const u32x4*>(x_base + a_off[0] + ak);
    a_reg[1] = (!half_m) ? *reinterpret_cast<const u32x4*>(x_base + a_off[1] + ak) : u32x4{0,0,0,0};
    const uint8_t* bp = w_code + b_off + bk;
    b_reg = nt_w ? nt_load_b128(bp) : *reinterpret_cast<const u32x4*>(bp);
    s_reg = read_scale_e8m0_coh(w_scale + s_off, sk, pal32);
  }

  struct FragPack { u32x4 lo, hi; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
    *reinterpret_cast<u32x4*>(&smem.mm.a[ar_base][ac * 8]) = (a_mask & 1u) ? a_reg[0] : z;
    if (!half_m) *reinterpret_cast<u32x4*>(&smem.mm.a[32 + ar_base][ac * 8]) = (a_mask & 2u) ? a_reg[1] : z;
    {
      uint32_t h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3;
      make_e2m1_scaled_tables(s_reg, h_lo, h_hi, l_lo, l_hi);
      u32x4* dstB = reinterpret_cast<u32x4*>(&smem.mm.b[br][bh * 32]);
      unpack_e2m1_8_scaled_v2(b_reg[0], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3); dstB[0] = u32x4{p0,p1,p2,p3};
      unpack_e2m1_8_scaled_v2(b_reg[1], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3); dstB[1] = u32x4{p0,p1,p2,p3};
      unpack_e2m1_8_scaled_v2(b_reg[2], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3); dstB[2] = u32x4{p0,p1,p2,p3};
      unpack_e2m1_8_scaled_v2(b_reg[3], h_lo, h_hi, l_lo, l_hi, p0, p1, p2, p3); dstB[3] = u32x4{p0,p1,p2,p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const uint32_t ak = static_cast<uint32_t>(nk * 64);
      const uint32_t bk = static_cast<uint32_t>(nk * 32);
      const int sk = nk * 2 + bh;
      a_reg[0] = *reinterpret_cast<const u32x4*>(x_base + a_off[0] + ak);
      if (!half_m) a_reg[1] = *reinterpret_cast<const u32x4*>(x_base + a_off[1] + ak);
      const uint8_t* bp = w_code + b_off + bk;
      b_reg = nt_w ? nt_load_b128(bp) : *reinterpret_cast<const u32x4*>(bp);
      s_reg = read_scale_e8m0_coh(w_scale + s_off, sk, pal32);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    if (!half_m || wm == 0) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int kk = ks * 16;
        const u32x4* ap0 = reinterpret_cast<const u32x4*>(&smem.mm.a[wm + 0  + lane16][kk]);
        const u32x4* ap1 = reinterpret_cast<const u32x4*>(&smem.mm.a[wm + 16 + lane16][kk]);
        const u32x4* bp0 = reinterpret_cast<const u32x4*>(&smem.mm.b[wn + 0  + lane16][kk]);
        const u32x4* bp1 = reinterpret_cast<const u32x4*>(&smem.mm.b[wn + 16 + lane16][kk]);
        bf16x16 fa0  = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
        bf16x16 fa1  = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
        bf16x16 fb_c = __builtin_bit_cast(bf16x16, FragPack{bp0[0], bp0[1]});
        bf16x16 fb_n = __builtin_bit_cast(bf16x16, FragPack{bp1[0], bp1[1]});
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = wmma_bf16_safe(fa0, fb_c, acc[0][0]);
        acc[1][0] = wmma_bf16_safe(fa1, fb_c, acc[1][0]);
        __builtin_amdgcn_sched_barrier(0);
        acc[0][1] = wmma_bf16_safe(fa0, fb_n, acc[0][1]);
        acc[1][1] = wmma_bf16_safe(fa1, fb_n, acc[1][1]);
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  if (tid < static_cast<int>(m_valid)) {
    smem.ep.dst_r[tid] = static_cast<int32_t>(
        coh_load_u32(reinterpret_cast<const uint32_t*>(&slot_row_idxs[td.row_idx_off + tid])));
    uint32_t rw_u = coh_load_u32(reinterpret_cast<const uint32_t*>(&route_wts[td.row_idx_off + tid]));
    smem.ep.rw[tid] = __uint_as_float(rw_u);
  }
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int r_base = pass * 32;
    if (r_base >= static_cast<int>(m_valid)) break;
    if (pass > 0) asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if ((wave >> 2) == pass) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r_loc = mi * 16 + e * 2 + l_half;
          smem.ep.out[r_loc][wn + 0  + lane16] = acc[mi][0][e];
          smem.ep.out[r_loc][wn + 16 + lane16] = acc[mi][1][e];
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    for (int r_loc = wave; r_loc < 32; r_loc += 8) {
      const int gm = r_base + r_loc;
      if (gm < static_cast<int>(m_valid)) {
        const int dst_slot = __builtin_amdgcn_readfirstlane(smem.ep.dst_r[gm]);
        const float rw     = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(smem.ep.rw[gm])));
        float* dst_row     = y_slots_f32 + (size_t)dst_slot * N + n0;
        const float* src_lds = &smem.ep.out[r_loc][0];
#pragma unroll
        for (int c = 0; c < 128; c += 32) {
          const int col = c + lane;
          if (n0 + static_cast<uint32_t>(col) < static_cast<uint32_t>(N)) {
            dst_row[col] = rw * src_lds[col];
          }
        }
      }
    }
  }
}

}  // namespace

void launch_mxfp4_gemv(
    void* y, const uint16_t* x, const uint8_t* w_code, const uint8_t* w_scale,
    int T, int N, int K, bool out_bf16, bool accum_y, float row_scale,
    hipStream_t stream) {
  dim3 grid((N + 7) / 8, 1, 1);
  dim3 block(256, 1, 1);
#define DISPATCH_MX(NT_VAL) \
  do { \
    if (out_bf16 && !accum_y) k_mxfp4_gemv<NT_VAL, true, false><<<grid, block, 0, stream>>>(y, x, w_code, w_scale, N, K, row_scale, 0u); \
    else if (out_bf16 && accum_y) k_mxfp4_gemv<NT_VAL, true, true><<<grid, block, 0, stream>>>(y, x, w_code, w_scale, N, K, row_scale, 0u); \
    else if (!out_bf16 && !accum_y) k_mxfp4_gemv<NT_VAL, false, false><<<grid, block, 0, stream>>>(y, x, w_code, w_scale, N, K, row_scale, 0u); \
    else k_mxfp4_gemv<NT_VAL, false, true><<<grid, block, 0, stream>>>(y, x, w_code, w_scale, N, K, row_scale, 0u); \
  } while (0)
  switch (T) {
    case 1: DISPATCH_MX(1); break;
    case 2: DISPATCH_MX(2); break;
    case 3: DISPATCH_MX(3); break;
    case 4: DISPATCH_MX(4); break;
    case 5: DISPATCH_MX(5); break;
    case 6: DISPATCH_MX(6); break;
    case 7: DISPATCH_MX(7); break;
    case 8: DISPATCH_MX(8); break;
    default:
      launch_mxfp4_wmma_gemm(y, x, w_code, w_scale, T, N, K, out_bf16, accum_y, stream);
      break;
  }
#undef DISPATCH_MX
}

void launch_mxfp4_batch_w1w3(
    float* gate_batch, float* up_batch, const uint16_t* x_bf16,
    const MxExpertBatch& batch, int N, int K, hipStream_t stream) {
  if (batch.count <= 0) return;
  dim3 grid((N + 7) / 8, batch.count * 2, 1);
  k_mxfp4_batch_w1w3<<<grid, 256, 0, stream>>>(gate_batch, up_batch, x_bf16, batch, N, K);
}

void launch_swiglu_actquant_bf16(
    uint16_t* mid_bf16, const float* gate_f32, const float* up_f32,
    const float* route_w, int rows, int N, float limit, hipStream_t stream) {
  int blks_per_row = N >> 5;
  dim3 grid((blks_per_row + 7) / 8, rows, 1);
  k_swiglu_actquant_bf16<<<grid, 256, 0, stream>>>(
      mid_bf16, gate_f32, up_f32, route_w, blks_per_row, N, limit);
}

void launch_mxfp4_batch_w2_accum_t1(
    float* y_acc_f32, const uint16_t* mid_batch_bf16,
    const MxExpertBatch& batch, int N, int K, hipStream_t stream) {
  if (batch.count <= 0) return;
  dim3 grid((N + 7) / 8, 1, 1);
  k_mxfp4_batch_w2_accum_t1<<<grid, 256, 0, stream>>>(y_acc_f32, mid_batch_bf16, batch, N, K);
}

void launch_mxfp4_gate_up_swiglu(
    uint16_t* mid_bf16, const uint16_t* x_bf16,
    const uint8_t* w1_code, const uint8_t* w1_scale,
    const uint8_t* w3_code, const uint8_t* w3_scale,
    const float* route_w,
    int T, int N, int K, float swiglu_limit,
    hipStream_t stream) {
  dim3 grid((N + 7) / 8, 1, 1);
  dim3 block(256, 1, 1);
  switch (T) {
    case 1: k_mxfp4_gate_up_swiglu<1><<<grid, block, 0, stream>>>(mid_bf16, x_bf16, w1_code, w1_scale, w3_code, w3_scale, route_w, N, K, swiglu_limit); break;
    case 2: k_mxfp4_gate_up_swiglu<2><<<grid, block, 0, stream>>>(mid_bf16, x_bf16, w1_code, w1_scale, w3_code, w3_scale, route_w, N, K, swiglu_limit); break;
    case 3: k_mxfp4_gate_up_swiglu<3><<<grid, block, 0, stream>>>(mid_bf16, x_bf16, w1_code, w1_scale, w3_code, w3_scale, route_w, N, K, swiglu_limit); break;
    case 4: k_mxfp4_gate_up_swiglu<4><<<grid, block, 0, stream>>>(mid_bf16, x_bf16, w1_code, w1_scale, w3_code, w3_scale, route_w, N, K, swiglu_limit); break;
    case 5: k_mxfp4_gate_up_swiglu<5><<<grid, block, 0, stream>>>(mid_bf16, x_bf16, w1_code, w1_scale, w3_code, w3_scale, route_w, N, K, swiglu_limit); break;
    case 6: k_mxfp4_gate_up_swiglu<6><<<grid, block, 0, stream>>>(mid_bf16, x_bf16, w1_code, w1_scale, w3_code, w3_scale, route_w, N, K, swiglu_limit); break;
    case 7: k_mxfp4_gate_up_swiglu<7><<<grid, block, 0, stream>>>(mid_bf16, x_bf16, w1_code, w1_scale, w3_code, w3_scale, route_w, N, K, swiglu_limit); break;
    case 8: k_mxfp4_gate_up_swiglu<8><<<grid, block, 0, stream>>>(mid_bf16, x_bf16, w1_code, w1_scale, w3_code, w3_scale, route_w, N, K, swiglu_limit); break;
    default: break;
  }
}

void launch_mxfp4_wmma_gemm(
    void* y, const uint16_t* x_bf16,
    const uint8_t* w_code, const uint8_t* w_scale,
    int M, int N, int K, bool out_bf16, bool accum_y,
    hipStream_t stream) {
  dim3 grid((N + 255) / 256, (M + 127) / 128, 1);
  dim3 block(256, 1, 1);
  if (out_bf16 && !accum_y) k_mxfp4_wmma_gemm<true, false><<<grid, block, 0, stream>>>(y, x_bf16, w_code, w_scale, M, N, K, 0u);
  else if (out_bf16 && accum_y) k_mxfp4_wmma_gemm<true, true><<<grid, block, 0, stream>>>(y, x_bf16, w_code, w_scale, M, N, K, 0u);
  else if (!out_bf16 && !accum_y) k_mxfp4_wmma_gemm<false, false><<<grid, block, 0, stream>>>(y, x_bf16, w_code, w_scale, M, N, K, 0u);
  else k_mxfp4_wmma_gemm<false, true><<<grid, block, 0, stream>>>(y, x_bf16, w_code, w_scale, M, N, K, 0u);
}

}  // namespace dsv41
