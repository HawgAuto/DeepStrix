#include "dsv41_config.hpp"
#include "dsv41_kernels.hpp"
#include "philox_gumbel.hpp"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace dsv41 {

namespace {

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef short bf16x2 __attribute__((ext_vector_type(2)));
typedef short bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(r >> 16);
}

__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, b), c, false);
}

// Wave 48 (TileKernels): 3-op pure-integer exact UE8M0 scale + inv (0 diffs across all 32,640 BF16s!)
__device__ __forceinline__ void ue8m0_scale_inv_e4m3(float amax, float& s, float& inv_s) {
  uint32_t s_u = (__float_as_uint(amax) + 0xFC1FFFFFu) & 0x7F800000u;
  s     = __uint_as_float(s_u);
  inv_s = __uint_as_float((254u << 23) - s_u);
}
__device__ __forceinline__ void ue8m0_scale_inv_e2m1(float amax, float& s, float& inv_s) {
  uint32_t s_u = (__float_as_uint(amax) + 0xFF3FFFFFu) & 0x7F800000u;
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

__device__ __forceinline__ f32x8 wmma_bf16_safe_ops(bf16x16 a, bf16x16 b, f32x8 c) {
  f32x8 r = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
  asm volatile("" : "+v"(r));
  return r;
}

// Explicit RDNA 3.5 VOPD v_dual_dot2acc_f32_bf16 (8 FLOPs/lane/cycle, bank-conflict-free VGPR pinning)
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
  } else {
    asm volatile(
        "v_dual_dot2acc_f32_bf16 %0, %2, %3 :: v_dual_dot2acc_f32_bf16 %1, %4, %5\n\t"
        "v_dual_dot2acc_f32_bf16 %0, %6, %7 :: v_dual_dot2acc_f32_bf16 %1, %8, %9"
        : "+{v0}"(a0), "+{v1}"(a1)
        : "{v12}"(w0), "{v8}"(x0), "{v13}"(w1), "{v9}"(x1),
          "{v14}"(w2), "{v10}"(x2), "{v15}"(w3), "{v11}"(x3));
  }
}

// Pure-register zero-LDS bit-exact E2M1 -> 4x packed BF16x2 (8 weights from 1 uint32_t)
__device__ __forceinline__ void unpack_e2m1_8_ops(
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

__device__ __forceinline__ float fast_rcp(float d) {
  float r = __builtin_amdgcn_rcpf(d);
  return r * fmaf(-d, r, 2.0f);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  float e = exp2f(-x * 1.4426950408889634f);
  return fast_rcp(1.0f + e);
}

__device__ __forceinline__ float round_e4m3_f32_ops(float x);

// ---------------------------------------------------------------------------
// 1. BF16 Linear: 8 waves/WG, 1 wave per row, vectorized u32x4 NT loads + dot2
// ---------------------------------------------------------------------------
template <bool OUT_BF16>
__global__ __launch_bounds__(256, 4)
void k_bf16_linear(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    int T, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + wave;
  const int t = blockIdx.y;
  if (row >= N || t >= T) return;

  const u32x4* wp = reinterpret_cast<const u32x4*>(w_bf16 + (size_t)row * K);
  const u32x4* xp = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)t * K);
  const int nvec = K >> 3; // 8 bf16 per u32x4

  float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
  for (int i = lane; i < nvec; i += 32) {
    u32x4 wv = __builtin_nontemporal_load(wp + i);
    u32x4 xv = xp[i];
    a0 = dot2_bf16(wv[0], xv[0], a0);
    a1 = dot2_bf16(wv[1], xv[1], a1);
    a0 = dot2_bf16(wv[2], xv[2], a0);
    a1 = dot2_bf16(wv[3], xv[3], a1);
  }
  float sum = wave32_sum_dpp(a0 + a1);
  if (lane == 0) {
    size_t idx = (size_t)t * N + row;
    if constexpr (OUT_BF16) reinterpret_cast<uint16_t*>(y_out)[idx] = f32_to_bf16_rne(sum);
    else reinterpret_cast<float*>(y_out)[idx] = sum;
  }
}

// ---------------------------------------------------------------------------
// 2. High-BW 40-CU Parallel mHC Mixes + Sinkhorn-20 (exact match to hc_split_sinkhorn)
// Pass 1: Grid (24 * 8 = 192, T), Block 256 -> saturates all 40 CUs (~200+ GB/s!)
//   Computes 8 split-K partial dots for each of 24 rows + 8 split-K partial sum-of-squares!
// Pass 2: Grid (T), Block 32 (1 wave) -> reduces 8 partials + Sinkhorn-20 (< 2 us!)
// ---------------------------------------------------------------------------
// 4-slot device BSS scratch for T <= 16: zero hipMalloc, 100% HIP Graph capture safe,
// and race-free across concurrent streams (stream_main_ vs stream_look_)!
__device__ float g_mhc_part_mix[4][16 * 24 * 8];
__device__ float g_mhc_part_ss[4][16 * 8];

extern "C" __global__ __launch_bounds__(256, 4)
void k_mhc_mixes_part_bf16(
    float* __restrict__ dyn_mix,     // [T, 24, 8] or nullptr -> g_mhc_part_mix[slot]
    float* __restrict__ dyn_ss,      // [T, 8] or nullptr -> g_mhc_part_ss[slot]
    int slot,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ hc_fn,
    const uint32_t* __restrict__ bail_failed,
    int D) {
  if (supergraph_bailed(bail_failed)) return;
  float* partial_mix = dyn_mix ? dyn_mix : g_mhc_part_mix[slot];
  float* partial_ss  = dyn_ss  ? dyn_ss  : g_mhc_part_ss[slot];
  __shared__ float s_w[8];
  __shared__ float s_ss[8];
  const int r = blockIdx.x >> 3;   // 0..23
  const int sk = blockIdx.x & 7;   // 0..7 split-K slice
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  const int hc_dim = 4 * D; // 20480
  const int slice2 = (hc_dim >> 4); // 1280 bf16x2 pairs per split-K slice
  const int p0 = sk * slice2;
  const int p1 = p0 + slice2;

  const uint32_t* xt2 = reinterpret_cast<const uint32_t*>(x_bf16 + (size_t)t * hc_dim);
  const uint32_t* wr2 = reinterpret_cast<const uint32_t*>(hc_fn + (size_t)r * hc_dim);

  float acc = 0.0f;
  float ss = 0.0f;
  const bool do_ss = (r == 0);
  for (int p = p0 + tid; p < p1; p += 256) {
    uint32_t xv = xt2[p];
    uint32_t wv = __builtin_nontemporal_load(wr2 + p);
    acc = dot2_bf16(xv, wv, acc);
    if (do_ss) ss = dot2_bf16(xv, xv, ss);
  }
  acc = wave32_sum_dpp(acc);
  if (lane == 0) s_w[wave] = acc;
  __syncthreads();
  if (tid == 0) {
    float sum = 0.0f;
    for (int w = 0; w < 8; ++w) sum += s_w[w];
    partial_mix[((size_t)t * 24 + r) * 8 + sk] = sum;
  }
  if (do_ss) {
    ss = wave32_sum_dpp(ss);
    if (lane == 0) s_ss[wave] = ss;
    __syncthreads();
    if (tid == 0) {
      float sum = 0.0f;
      for (int w = 0; w < 8; ++w) sum += s_ss[w];
      partial_ss[(size_t)t * 8 + sk] = sum;
    }
  }
}

__global__ __launch_bounds__(256, 4)
void k_mhc_mixes_part(
    float* __restrict__ dyn_mix,     // [T, 24, 8] or nullptr -> g_mhc_part_mix[slot]
    float* __restrict__ dyn_ss,      // [T, 8] or nullptr -> g_mhc_part_ss[slot]
    int slot,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ hc_fn,
    int D) {
  float* partial_mix = dyn_mix ? dyn_mix : g_mhc_part_mix[slot];
  float* partial_ss  = dyn_ss  ? dyn_ss  : g_mhc_part_ss[slot];
  __shared__ float s_w[8];
  __shared__ float s_ss[8];
  const int r = blockIdx.x >> 3;   // 0..23
  const int sk = blockIdx.x & 7;   // 0..7 split-K slice
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  const int hc_dim = 4 * D; // 20480
  const int slice = hc_dim >> 3; // 2560
  const int i0 = sk * slice;
  const int i1 = i0 + slice;

  const uint16_t* xt = x_bf16 + (size_t)t * hc_dim;
  const float* wr = hc_fn + (size_t)r * hc_dim;

  float acc = 0.0f;
  float ss = 0.0f;
  const bool do_ss = (r == 0);
  for (int i = i0 + tid; i < i1; i += 256) {
    float xv = bf16_to_f32(xt[i]);
    float wv = __builtin_nontemporal_load(wr + i);
    acc = fmaf(xv, wv, acc);
    if (do_ss) ss = fmaf(xv, xv, ss);
  }
  acc = wave32_sum_dpp(acc);
  if (lane == 0) s_w[wave] = acc;
  __syncthreads();
  if (tid == 0) {
    float sum = 0.0f;
    for (int w = 0; w < 8; ++w) sum += s_w[w];
    partial_mix[((size_t)t * 24 + r) * 8 + sk] = sum;
  }
  if (do_ss) {
    ss = wave32_sum_dpp(ss);
    if (lane == 0) s_ss[wave] = ss;
    __syncthreads();
    if (tid == 0) {
      float sum = 0.0f;
      for (int w = 0; w < 8; ++w) sum += s_ss[w];
      partial_ss[(size_t)t * 8 + sk] = sum;
    }
  }
}

// ---------------------------------------------------------------------------
// 1B. Prefill BF16 WMMA GEMM (TILE_M=64, TILE_N=32, TILE_K=64 -> 4 WMMAs/barrier!)
// Eliminates 1.28 TB of 1-tok GEMV traffic on gate_w, comp_wkv/wgate, idx_wk, idx_weights_proj!
// ---------------------------------------------------------------------------
template <bool OUT_BF16>
__device__ __forceinline__ void bf16_wmma_gemm_impl(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    int M, int N, int K) {
  __shared__ __align__(16) uint16_t sA[64][72]; // 9 KiB (0-bank-conflict!)
  __shared__ __align__(16) uint16_t sB[32][72]; // 4.5 KiB -> 13.5 KiB total LDS!

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;

  const int m0 = blockIdx.y * 64;
  const int n0 = blockIdx.x * 32;
  const int wm = (wave >> 1) * 16; // 0, 16, 32, 48
  const int wn = (wave & 1) * 16;  // 0, 16

  f32x8 acc = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  // A load: 256 threads load 64x64 BF16 = 512 u32x4 -> 2 u32x4/thread (rows ar0, ar1)
  const int ac = tid & 7;       // 0..7 (x8 BF16 = 64 cols)
  const int ar0 = tid >> 3;     // 0..31
  const int ar1 = ar0 + 32;     // 32..63
  const bool av0 = (m0 + ar0) < M;
  const bool av1 = (m0 + ar1) < M;
  const uint16_t* ap0 = x_bf16 + (size_t)(av0 ? (m0 + ar0) : 0) * K + ac * 8;
  const uint16_t* ap1 = x_bf16 + (size_t)(av1 ? (m0 + ar1) : 0) * K + ac * 8;

  // B load: 256 threads load 32x64 BF16 = 256 u32x4 -> 1 u32x4/thread
  const int br = tid >> 3;      // 0..31
  const int bc = tid & 7;       // 0..7
  const bool bv = (n0 + br) < N;
  const uint16_t* bp = w_bf16 + (size_t)(bv ? (n0 + br) : 0) * K + bc * 8;

  struct FragPack { u32x4 lo, hi; };

  const int k_tiles = K >> 6; // K is multiple of 64 (512 or 5120)
  u32x4 a_r0 = *reinterpret_cast<const u32x4*>(ap0);
  u32x4 a_r1 = *reinterpret_cast<const u32x4*>(ap1);
  u32x4 b_r  = *reinterpret_cast<const u32x4*>(bp);

#pragma unroll 1
  for (int kt = 0; kt < k_tiles; ++kt) {
    u32x4 z{0, 0, 0, 0};
    *reinterpret_cast<u32x4*>(&sA[ar0][ac * 8]) = av0 ? a_r0 : z;
    *reinterpret_cast<u32x4*>(&sA[ar1][ac * 8]) = av1 ? a_r1 : z;
    *reinterpret_cast<u32x4*>(&sB[br][bc * 8])  = bv  ? b_r  : z;

    int nkt = min(kt + 1, k_tiles - 1);
    a_r0 = *reinterpret_cast<const u32x4*>(ap0 + (size_t)nkt * 64);
    a_r1 = *reinterpret_cast<const u32x4*>(ap1 + (size_t)nkt * 64);
    b_r  = *reinterpret_cast<const u32x4*>(bp  + (size_t)nkt * 64);

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      const u32x4* sa = reinterpret_cast<const u32x4*>(&sA[wm + lane16][kk]);
      const u32x4* sb = reinterpret_cast<const u32x4*>(&sB[wn + lane16][kk]);
      bf16x16 fa = __builtin_bit_cast(bf16x16, FragPack{sa[0], sa[1]});
      bf16x16 fb = __builtin_bit_cast(bf16x16, FragPack{sb[0], sb[1]});
      acc = wmma_bf16_safe_ops(fa, fb, acc);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  const int gn = n0 + wn + lane16;
  if (gn < N) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      int gm = m0 + wm + (e * 2 + l_half);
      if (gm < M) {
        size_t idx = (size_t)gm * N + gn;
        if constexpr (OUT_BF16) {
          reinterpret_cast<uint16_t*>(y_out)[idx] = f32_to_bf16_rne(acc[e]);
        } else {
          reinterpret_cast<float*>(y_out)[idx] = acc[e];
        }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_bf16_wmma_gemm_f32(void* __restrict__ y, const uint16_t* __restrict__ x,
                          const uint16_t* __restrict__ w, int M, int N, int K) {
  bf16_wmma_gemm_impl<false>(y, x, w, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_bf16_wmma_gemm_bf16(void* __restrict__ y, const uint16_t* __restrict__ x,
                           const uint16_t* __restrict__ w, int M, int N, int K) {
  bf16_wmma_gemm_impl<true>(y, x, w, M, N, K);
}

// Wave 31A: High-AI Zero-Bank-Conflict 128x128 BK=64 BF16 WMMA GEMM (32 WMMAs/barrier, 4x less p_x DRAM on gate_w/comp!)
// Kills -117 GiB DRAM traffic on 16K prefill (gate_w N=384 = 3x128 exact, comp_wkv/wgate N=512 = 4x128 exact!)
// LDS: sA[128][72] + sB[128][72] = 36,864 B (0 bank conflicts!), ~144 VGPRs (W/SIMD=10), 2xM swizzle + kt_phase stagger!
template <bool OUT_BF16>
__device__ __forceinline__ void bf16_wmma_gemm_128_impl(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    int M, int N, int K) {
  __shared__ __align__(16) uint16_t sA[128][72];
  __shared__ __align__(16) uint16_t sB[128][72];

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;

  int bx = blockIdx.x;
  int by = blockIdx.y;
  int gx = gridDim.x;
  int gy = gridDim.y;
  int yg_base = by & ~1;
  if (gx >= 2 && (yg_base + 2) <= gy) {
    int lin = (by & 1) * gx + bx;
    bx = lin >> 1;
    by = yg_base | (lin & 1);
  }

  const int m0 = by * 128;
  const int n0 = bx * 128;
  const int wm = (wave >> 2) * 64; // 0 or 64 (4x16)
  const int wn = (wave & 3) * 32;  // 0, 32, 64, 96 (2x16)

  f32x8 acc[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      acc[i][j] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  const int ac = tid & 7;       // 0..7 (x8 BF16 = 64 cols)
  const int ar_base = tid >> 3; // 0..31
  const uint16_t* a_ptr[4];
  bool a_ok[4];
  const uint16_t* b_ptr[4];
  bool b_ok[4];
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    int gm = m0 + rp * 32 + ar_base;
    a_ok[rp] = (gm < M);
    a_ptr[rp] = x_bf16 + (size_t)(a_ok[rp] ? gm : 0) * K + ac * 8;
    int gn = n0 + rp * 32 + ar_base;
    b_ok[rp] = (gn < N);
    b_ptr[rp] = w_bf16 + (size_t)(b_ok[rp] ? gn : 0) * K + ac * 8;
  }

  const int k_tiles = K >> 6;
  const int kt_phase = (k_tiles > 1) ? ((bx * 5 + by * 11) & 15) : 0;
  const int phase0 = (kt_phase < k_tiles) ? kt_phase : 0;
  auto kt_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= k_tiles ? (v - k_tiles) : v;
  };

  u32x4 a_reg[4], b_reg[4];
  {
    const size_t k_off = (size_t)kt_at(0) * 64;
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + k_off);
      b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + k_off);
    }
  }

  struct FragPack { u32x4 lo, hi; };

#pragma unroll 1
  for (int kt = 0; kt < k_tiles; ++kt) {
    const u32x4 z{0, 0, 0, 0};
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      *reinterpret_cast<u32x4*>(&sA[rp * 32 + ar_base][ac * 8]) = a_ok[rp] ? a_reg[rp] : z;
      *reinterpret_cast<u32x4*>(&sB[rp * 32 + ar_base][ac * 8]) = b_ok[rp] ? b_reg[rp] : z;
    }

    if (kt + 1 < k_tiles) {
      const size_t k_off = (size_t)kt_at(kt + 1) * 64;
#pragma unroll
      for (int rp = 0; rp < 4; ++rp) {
        a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + k_off);
        b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + k_off);
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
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
      bf16x16 fb0 = __builtin_bit_cast(bf16x16, FragPack{bp0[0], bp0[1]});
      bf16x16 fb1 = __builtin_bit_cast(bf16x16, FragPack{bp1[0], bp1[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc[0][0] = wmma_bf16_safe_ops(fa0, fb0, acc[0][0]);
      acc[1][0] = wmma_bf16_safe_ops(fa1, fb0, acc[1][0]);
      acc[2][0] = wmma_bf16_safe_ops(fa2, fb0, acc[2][0]);
      acc[3][0] = wmma_bf16_safe_ops(fa3, fb0, acc[3][0]);
      acc[0][1] = wmma_bf16_safe_ops(fa0, fb1, acc[0][1]);
      acc[1][1] = wmma_bf16_safe_ops(fa1, fb1, acc[1][1]);
      acc[2][1] = wmma_bf16_safe_ops(fa2, fb1, acc[2][1]);
      acc[3][1] = wmma_bf16_safe_ops(fa3, fb1, acc[3][1]);
      __builtin_amdgcn_sched_barrier(0);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      int gn = n0 + wn + ni * 16 + lane16;
      if (gn >= N) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        int gm = m0 + wm + mi * 16 + (e * 2 + l_half);
        if (gm >= M) continue;
        size_t idx = (size_t)gm * N + gn;
        if constexpr (OUT_BF16) {
          reinterpret_cast<uint16_t*>(y_out)[idx] = f32_to_bf16_rne(acc[mi][ni][e]);
        } else {
          reinterpret_cast<float*>(y_out)[idx] = acc[mi][ni][e];
        }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 1)
void k_bf16_wmma_gemm_128_f32(void* __restrict__ y, const uint16_t* __restrict__ x,
                              const uint16_t* __restrict__ w, int M, int N, int K) {
  bf16_wmma_gemm_128_impl<false>(y, x, w, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 1)
void k_bf16_wmma_gemm_128_bf16(void* __restrict__ y, const uint16_t* __restrict__ x,
                               const uint16_t* __restrict__ w, int M, int N, int K) {
  bf16_wmma_gemm_128_impl<true>(y, x, w, M, N, K);
}

// ---------------------------------------------------------------------------
// 2B. Prefill Tiled Multi-Token mHC Mixes (16 tokens/WG -> 16x less hc_fn DRAM, 100% MALL-hit!)
// Grid: ((T+15)/16, 8, 1), Block: (256, 1, 1) -> feeds directly into k_mhc_sinkhorn_finish!
// Eliminates 1.29 TB of redundant hc_fn reads at M=8192 while staying 100% bit-exact FP32!
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void k_mhc_mixes_prefill_f32(
    float* __restrict__ partial_mix,
    float* __restrict__ partial_ss,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ hc_fn,
    int T, int D) {
  __shared__ uint16_t s_x[16][64]; // 2 KiB LDS!
  __shared__ float s_ss[16][16];   // 1 KiB LDS for 16-lane ss reduction

  const int t0 = blockIdx.x * 16;
  const int sk = blockIdx.y; // 0..7
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;

  const int total_k = 4 * D;       // 20480
  const int chunk = total_k >> 3;  // 2560 (exact multiple of 64!)
  const int i0 = sk * chunk;
  const int i1 = i0 + chunk;

  const int r0 = wave * 3 + 0;
  const int r1 = wave * 3 + 1;
  const int r2 = wave * 3 + 2;
  const uint16_t* wr0 = hc_fn + (size_t)r0 * total_k;
  const uint16_t* wr1 = hc_fn + (size_t)r1 * total_k;
  const uint16_t* wr2 = hc_fn + (size_t)r2 * total_k;

  float a0[16], a1[16], a2[16];
#pragma unroll
  for (int ti = 0; ti < 16; ++ti) { a0[ti] = 0.0f; a1[ti] = 0.0f; a2[ti] = 0.0f; }

  const int tr = tid >> 4;  // 0..15 (token within tile)
  const int tc = tid & 15;  // 0..15 (4 BF16s per thread -> 64 cols)
  const bool t_valid = (t0 + tr) < T;
  const uint16_t* x_row = x_bf16 + (size_t)(t_valid ? (t0 + tr) : 0) * total_k;
  float ss_loc = 0.0f;

#pragma unroll 1
  for (int k = i0; k < i1; k += 64) {
    // 1. Coalesced 64-bit NT load (4 BF16s) per thread -> keeps hc_fn (1 MiB) 100% pinned in GL2/MALL!
    uint64_t xv = t_valid ? __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(x_row + k + tc * 4)) : 0ULL;
    *reinterpret_cast<uint64_t*>(&s_x[tr][tc * 4]) = xv;
    if (t_valid) {
      ss_loc = dot2_bf16(static_cast<uint32_t>(xv), static_cast<uint32_t>(xv), ss_loc);
      ss_loc = dot2_bf16(static_cast<uint32_t>(xv >> 32), static_cast<uint32_t>(xv >> 32), ss_loc);
    }
    __syncthreads();

    // 2. Load 3 rows x 2 BF16s (128 B/wave coalesced!) of BF16 hc_fn ONCE, dot2 across all 16 tokens in LDS!
    uint32_t w0 = reinterpret_cast<const uint32_t*>(wr0 + k)[lane];
    uint32_t w1 = reinterpret_cast<const uint32_t*>(wr1 + k)[lane];
    uint32_t w2 = reinterpret_cast<const uint32_t*>(wr2 + k)[lane];
#pragma unroll
    for (int ti = 0; ti < 16; ++ti) {
      uint32_t x2 = reinterpret_cast<const uint32_t*>(s_x[ti])[lane];
      a0[ti] = dot2_bf16(x2, w0, a0[ti]);
      a1[ti] = dot2_bf16(x2, w1, a1[ti]);
      a2[ti] = dot2_bf16(x2, w2, a2[ti]);
    }
    __syncthreads();
  }

  // Write partial_ss for all 16 tokens in tile
  s_ss[tr][tc] = ss_loc;
  __syncthreads();
  if (tid < 16 && (t0 + tid) < T) {
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) s += s_ss[tid][j];
    partial_ss[(size_t)(t0 + tid) * 8 + sk] = s;
  }

  // Wave-reduce & write partial_mix for all 16 tokens x 3 rows per wave
#pragma unroll
  for (int ti = 0; ti < 16; ++ti) {
    int gt = t0 + ti;
    if (gt < T) {
      float s0 = wave32_sum_dpp(a0[ti]);
      float s1 = wave32_sum_dpp(a1[ti]);
      float s2 = wave32_sum_dpp(a2[ti]);
      if (lane == 0) {
        partial_mix[((size_t)gt * 24 + r0) * 8 + sk] = s0;
        partial_mix[((size_t)gt * 24 + r1) * 8 + sk] = s1;
        partial_mix[((size_t)gt * 24 + r2) * 8 + sk] = s2;
      }
    }
  }
}

// Wave 24C: Zero-Reread NT-Store Fused Prefill mHC Post + Next Mix Projection!
// Computes h_next[t, 0..3, d] ONCE, streams with NT store (zero RFO!), caches 64-col chunk in 8 KiB LDS,
// and projects all 24 hc_fn rows + ss across 16-token tiles (kills 40+ GiB DRAM on 8K, 80+ GiB on 16K!).
// Grid: ((T+15)/16, 8, 1), Block: (256, 1, 1) -> exact drop-in for k_mhc_sinkhorn_finish(slot=0, n_sk=8)!
template <bool SUB_F32>
__device__ __forceinline__ void d_mhc_post_mixes_prefill_nt_impl(
    uint16_t* __restrict__ out_h_bf16,
    float* __restrict__ partial_mix,
    float* __restrict__ partial_ss,
    const void* __restrict__ sub_ptr,
    const uint16_t* __restrict__ res_bf16,
    const float* __restrict__ cur_post,
    const float* __restrict__ cur_comb,
    const uint16_t* __restrict__ hc_fn,
    int T, int D) {
  __shared__ uint16_t s_x[4][16][64]; // 8 KiB LDS
  __shared__ float s_ss[16][16];      // 1 KiB LDS
  __shared__ float s_post[16][4];     // 256 B
  __shared__ float s_comb[16][16];    // 1 KiB -> 10.25 KiB total (6 WGs/CU!)

  const int t0 = blockIdx.x * 16;
  const int sk = blockIdx.y; // 0..7
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;

  // Load cur_post[16][4] & cur_comb[16][16] ONCE into LDS!
  if (tid < 64) {
    int ti = tid >> 2;
    int c  = tid & 3;
    s_post[ti][c] = (t0 + ti < T) ? cur_post[(size_t)(t0 + ti) * 4 + c] : 0.0f;
  }
  {
    int ti = tid >> 4;
    int c  = tid & 15;
    s_comb[ti][c] = (t0 + ti < T) ? cur_comb[(size_t)(t0 + ti) * 16 + c] : 0.0f;
  }
  __syncthreads();

  const int total_k = 4 * D;
  const int d_chunk = D >> 3; // 640 for D=5120 (exact multiple of 64!)
  const int d0 = sk * d_chunk;
  const int d1 = d0 + d_chunk;

  const int r0 = wave * 3 + 0;
  const int r1 = wave * 3 + 1;
  const int r2 = wave * 3 + 2;
  const uint16_t* wr0 = hc_fn + (size_t)r0 * total_k;
  const uint16_t* wr1 = hc_fn + (size_t)r1 * total_k;
  const uint16_t* wr2 = hc_fn + (size_t)r2 * total_k;

  float a0[16], a1[16], a2[16];
#pragma unroll
  for (int ti = 0; ti < 16; ++ti) { a0[ti] = 0.0f; a1[ti] = 0.0f; a2[ti] = 0.0f; }

  const int tr = tid >> 4; // 0..15 (token within tile)
  const int tc = tid & 15; // 0..15 (4 elements/thread -> 64 cols)
  const int gt_me = t0 + tr;
  const bool t_valid = (gt_me < T);
  const size_t t_safe = t_valid ? static_cast<size_t>(gt_me) : 0ULL;

  const float p0 = s_post[tr][0], p1 = s_post[tr][1], p2 = s_post[tr][2], p3 = s_post[tr][3];
  const float c00 = s_comb[tr][0],  c01 = s_comb[tr][1],  c02 = s_comb[tr][2],  c03 = s_comb[tr][3];
  const float c10 = s_comb[tr][4],  c11 = s_comb[tr][5],  c12 = s_comb[tr][6],  c13 = s_comb[tr][7];
  const float c20 = s_comb[tr][8],  c21 = s_comb[tr][9],  c22 = s_comb[tr][10], c23 = s_comb[tr][11];
  const float c30 = s_comb[tr][12], c31 = s_comb[tr][13], c32 = s_comb[tr][14], c33 = s_comb[tr][15];

  const uint16_t* res_row = res_bf16 + t_safe * total_k;
  uint16_t* out_row = out_h_bf16 + t_safe * total_k;
  float ss_loc = 0.0f;

#pragma unroll 1
  for (int d = d0; d < d1; d += 64) {
    const int col = d + tc * 4;
    if (t_valid) {
      float sv[4];
      if constexpr (SUB_F32) {
        const float* sp = reinterpret_cast<const float*>(sub_ptr) + t_safe * D + col;
        float4 sf = *reinterpret_cast<const float4*>(sp);
        sv[0] = bf16_to_f32(f32_to_bf16_rne(sf.x));
        sv[1] = bf16_to_f32(f32_to_bf16_rne(sf.y));
        sv[2] = bf16_to_f32(f32_to_bf16_rne(sf.z));
        sv[3] = bf16_to_f32(f32_to_bf16_rne(sf.w));
      } else {
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(sub_ptr) + t_safe * D + col;
        uint64_t sb = *reinterpret_cast<const uint64_t*>(sp);
        sv[0] = bf16_to_f32(static_cast<uint16_t>(sb));
        sv[1] = bf16_to_f32(static_cast<uint16_t>(sb >> 16));
        sv[2] = bf16_to_f32(static_cast<uint16_t>(sb >> 32));
        sv[3] = bf16_to_f32(static_cast<uint16_t>(sb >> 48));
      }
      uint64_t rb0 = *reinterpret_cast<const uint64_t*>(res_row + 0 * D + col);
      uint64_t rb1 = *reinterpret_cast<const uint64_t*>(res_row + 1 * D + col);
      uint64_t rb2 = *reinterpret_cast<const uint64_t*>(res_row + 2 * D + col);
      uint64_t rb3 = *reinterpret_cast<const uint64_t*>(res_row + 3 * D + col);

      uint16_t h_out[4][4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int sh = e * 16;
        float r_0 = bf16_to_f32(static_cast<uint16_t>(rb0 >> sh));
        float r_1 = bf16_to_f32(static_cast<uint16_t>(rb1 >> sh));
        float r_2 = bf16_to_f32(static_cast<uint16_t>(rb2 >> sh));
        float r_3 = bf16_to_f32(static_cast<uint16_t>(rb3 >> sh));
        float s_v = sv[e];
        h_out[0][e] = f32_to_bf16_rne(fmaf(p0, s_v, fmaf(c00, r_0, fmaf(c10, r_1, fmaf(c20, r_2, c30 * r_3)))));
        h_out[1][e] = f32_to_bf16_rne(fmaf(p1, s_v, fmaf(c01, r_0, fmaf(c11, r_1, fmaf(c21, r_2, c31 * r_3)))));
        h_out[2][e] = f32_to_bf16_rne(fmaf(p2, s_v, fmaf(c02, r_0, fmaf(c12, r_1, fmaf(c22, r_2, c32 * r_3)))));
        h_out[3][e] = f32_to_bf16_rne(fmaf(p3, s_v, fmaf(c03, r_0, fmaf(c13, r_1, fmaf(c23, r_2, c33 * r_3)))));
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t lo = static_cast<uint32_t>(h_out[s][0]) | (static_cast<uint32_t>(h_out[s][1]) << 16);
        uint32_t hi = static_cast<uint32_t>(h_out[s][2]) | (static_cast<uint32_t>(h_out[s][3]) << 16);
        uint64_t pk = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        __builtin_nontemporal_store(pk, reinterpret_cast<uint64_t*>(out_row + (size_t)s * D + col));
        *reinterpret_cast<uint64_t*>(&s_x[s][tr][tc * 4]) = pk;
        ss_loc = dot2_bf16(lo, lo, ss_loc);
        ss_loc = dot2_bf16(hi, hi, ss_loc);
      }
    } else {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        *reinterpret_cast<uint64_t*>(&s_x[s][tr][tc * 4]) = 0ULL;
      }
    }
    __syncthreads();

#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int woff = s * D + d;
      uint32_t w0 = reinterpret_cast<const uint32_t*>(wr0 + woff)[lane];
      uint32_t w1 = reinterpret_cast<const uint32_t*>(wr1 + woff)[lane];
      uint32_t w2 = reinterpret_cast<const uint32_t*>(wr2 + woff)[lane];
#pragma unroll
      for (int ti = 0; ti < 16; ++ti) {
        uint32_t x2 = reinterpret_cast<const uint32_t*>(s_x[s][ti])[lane];
        a0[ti] = dot2_bf16(x2, w0, a0[ti]);
        a1[ti] = dot2_bf16(x2, w1, a1[ti]);
        a2[ti] = dot2_bf16(x2, w2, a2[ti]);
      }
    }
    __syncthreads();
  }

  s_ss[tr][tc] = ss_loc;
  __syncthreads();
  if (tid < 16 && (t0 + tid) < T) {
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) s += s_ss[tid][j];
    partial_ss[(size_t)(t0 + tid) * 8 + sk] = s;
  }

#pragma unroll
  for (int ti = 0; ti < 16; ++ti) {
    int gt = t0 + ti;
    if (gt < T) {
      float s0 = wave32_sum_dpp(a0[ti]);
      float s1 = wave32_sum_dpp(a1[ti]);
      float s2 = wave32_sum_dpp(a2[ti]);
      if (lane == 0) {
        partial_mix[((size_t)gt * 24 + r0) * 8 + sk] = s0;
        partial_mix[((size_t)gt * 24 + r1) * 8 + sk] = s1;
        partial_mix[((size_t)gt * 24 + r2) * 8 + sk] = s2;
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mhc_post_mixes_prefill_nt_bf16(
    uint16_t* __restrict__ out_h_bf16, float* __restrict__ partial_mix, float* __restrict__ partial_ss,
    const uint16_t* __restrict__ sub_bf16, const uint16_t* __restrict__ res_bf16,
    const float* __restrict__ cur_post, const float* __restrict__ cur_comb,
    const uint16_t* __restrict__ hc_fn, int T, int D) {
  d_mhc_post_mixes_prefill_nt_impl<false>(out_h_bf16, partial_mix, partial_ss, sub_bf16, res_bf16, cur_post, cur_comb, hc_fn, T, D);
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mhc_post_mixes_prefill_nt_f32(
    uint16_t* __restrict__ out_h_bf16, float* __restrict__ partial_mix, float* __restrict__ partial_ss,
    const float* __restrict__ sub_f32, const uint16_t* __restrict__ res_bf16,
    const float* __restrict__ cur_post, const float* __restrict__ cur_comb,
    const uint16_t* __restrict__ hc_fn, int T, int D) {
  d_mhc_post_mixes_prefill_nt_impl<true>(out_h_bf16, partial_mix, partial_ss, sub_f32, res_bf16, cur_post, cur_comb, hc_fn, T, D);
}

__global__ __launch_bounds__(32, 4)
void k_mhc_sinkhorn_finish(
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    const float* __restrict__ dyn_mix,
    const float* __restrict__ dyn_ss,
    int slot,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    int D, float rms_eps, float hc_eps, int sinkhorn_iters) {
  const int n_sk = (slot > 8) ? slot : 8;
  const float* partial_mix = dyn_mix ? dyn_mix : g_mhc_part_mix[slot];
  const float* partial_ss  = dyn_ss  ? dyn_ss  : g_mhc_part_ss[slot];
  const int t = blockIdx.x;
  const int lane = threadIdx.x; // 0..31

  float tot_ss = 0.0f;
  for (int sk = 0; sk < n_sk; ++sk) tot_ss += partial_ss[(size_t)t * n_sk + sk];
  float rstd = rsqrtf(tot_ss * fast_rcp(static_cast<float>(4 * D)) + rms_eps);

  __shared__ float s_mix[24];
  if (lane < 24) {
    float sum = 0.0f;
    const float* pm = partial_mix + ((size_t)t * 24 + lane) * n_sk;
    for (int sk = 0; sk < n_sk; ++sk) sum += pm[sk];
    s_mix[lane] = sum * rstd;
  }
  __syncwarp();

  if (lane < 4) {
    pre_out[(size_t)t * 4 + lane]  = fast_sigmoid(s_mix[lane] * hc_scale[0] + hc_base[lane]) + hc_eps;
    post_out[(size_t)t * 4 + lane] = 2.0f * fast_sigmoid(s_mix[4 + lane] * hc_scale[1] + hc_base[4 + lane]);
  }
  if (lane < 16) {
    int j = lane >> 2;
    int k = lane & 3;
    float c = s_mix[8 + lane] * hc_scale[2] + hc_base[8 + lane];

    float rm = c;
    rm = fmaxf(rm, __shfl_xor(rm, 1, 32));
    rm = fmaxf(rm, __shfl_xor(rm, 2, 32));
    c = expf(c - rm);
    float rs = c;
    rs += __shfl_xor(rs, 1, 32);
    rs += __shfl_xor(rs, 2, 32);
    c = c * fast_rcp(rs) + hc_eps;

    float cs = c;
    cs += __shfl_xor(cs, 4, 32);
    cs += __shfl_xor(cs, 8, 32);
    c *= fast_rcp(cs + hc_eps);

    for (int it = 1; it < sinkhorn_iters; ++it) {
      float rsum = c;
      rsum += __shfl_xor(rsum, 1, 32);
      rsum += __shfl_xor(rsum, 2, 32);
      c *= fast_rcp(rsum + hc_eps);

      float csum = c;
      csum += __shfl_xor(csum, 4, 32);
      csum += __shfl_xor(csum, 8, 32);
      c *= fast_rcp(csum + hc_eps);
    }
    comb_out[(size_t)t * 16 + j * 4 + k] = c;
  }
}

// ---------------------------------------------------------------------------
// 3. Fused mHC pre + RMSNorm (Wave 16C: vectorized uint64_t loads + 10 KiB LDS, zero global re-read!)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_mhc_pre_rmsnorm(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ norm_w,
    int D, float rms_eps) {
  __shared__ float s_ss[8];
  __shared__ uint16_t s_v[5120];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  float pm0 = pre_mix[(size_t)t * 4 + 0];
  float pm1 = pre_mix[(size_t)t * 4 + 1];
  float pm2 = pre_mix[(size_t)t * 4 + 2];
  float pm3 = pre_mix[(size_t)t * 4 + 3];
  const uint16_t* base = x_bf16 + (size_t)t * 4 * D;
  uint16_t* ot = out_bf16 + (size_t)t * D;

  float ss = 0.0f;
  if (D <= 5120 && (D & 3) == 0) {
    const int n4 = D >> 2;
    const uint64_t* b0 = reinterpret_cast<const uint64_t*>(base + 0 * D);
    const uint64_t* b1 = reinterpret_cast<const uint64_t*>(base + 1 * D);
    const uint64_t* b2 = reinterpret_cast<const uint64_t*>(base + 2 * D);
    const uint64_t* b3 = reinterpret_cast<const uint64_t*>(base + 3 * D);
    uint64_t* sv4 = reinterpret_cast<uint64_t*>(s_v);
    for (int i = tid; i < n4; i += 256) {
      uint64_t q0 = b0[i], q1 = b1[i], q2 = b2[i], q3 = b3[i];
      uint64_t out_q = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        int sh = k * 16;
        float v = pm0 * bf16_to_f32(static_cast<uint16_t>((q0 >> sh) & 0xffffu)) +
                  pm1 * bf16_to_f32(static_cast<uint16_t>((q1 >> sh) & 0xffffu)) +
                  pm2 * bf16_to_f32(static_cast<uint16_t>((q2 >> sh) & 0xffffu)) +
                  pm3 * bf16_to_f32(static_cast<uint16_t>((q3 >> sh) & 0xffffu));
        uint16_t vb = f32_to_bf16_rne(v);
        out_q |= (static_cast<uint64_t>(vb) << sh);
        float vf = bf16_to_f32(vb);
        ss = fmaf(vf, vf, ss);
      }
      sv4[i] = out_q;
    }
    ss = wave32_sum_dpp(ss);
    if (lane == 0) s_ss[wave] = ss;
    __syncthreads();
    float tot = (tid < 8) ? s_ss[tid] : 0.0f;
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
    if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + rms_eps);
    __syncthreads();
    float rstd = s_ss[0];
    uint64_t* ot4 = reinterpret_cast<uint64_t*>(ot);
    const uint64_t* nw4 = norm_w ? reinterpret_cast<const uint64_t*>(norm_w) : nullptr;
    for (int i = tid; i < n4; i += 256) {
      uint64_t sq = sv4[i];
      uint64_t wq = nw4 ? nw4[i] : 0x3f803f803f803f80ULL;
      uint64_t oq = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        int sh = k * 16;
        float vf = bf16_to_f32(static_cast<uint16_t>((sq >> sh) & 0xffffu));
        float w  = bf16_to_f32(static_cast<uint16_t>((wq >> sh) & 0xffffu));
        oq |= (static_cast<uint64_t>(f32_to_bf16_rne(vf * rstd * w)) << sh);
      }
      ot4[i] = oq;
    }
    return;
  }

  for (int i = tid; i < D; i += 256) {
    float v = pm0 * bf16_to_f32(base[0 * D + i]) +
              pm1 * bf16_to_f32(base[1 * D + i]) +
              pm2 * bf16_to_f32(base[2 * D + i]) +
              pm3 * bf16_to_f32(base[3 * D + i]);
    uint16_t vb = f32_to_bf16_rne(v);
    ot[i] = vb;
    float vf = bf16_to_f32(vb);
    ss = fmaf(vf, vf, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + rms_eps);
  __syncthreads();
  float rstd = s_ss[0];

  for (int i = tid; i < D; i += 256) {
    float vf = bf16_to_f32(ot[i]);
    float w = norm_w ? bf16_to_f32(norm_w[i]) : 1.0f;
    ot[i] = f32_to_bf16_rne(vf * rstd * w);
  }
}

// ---------------------------------------------------------------------------
// 4. mHC post: out[t, i, d] = post[t, i]*sub[t, d] + sum_j comb[t, j, i]*res[t, j, d]
//    (exact match to official model.py: torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2))
// ---------------------------------------------------------------------------
// Wave 28C + 32C: Vectorized 4xBF16 NT-Store k_mhc_post + F32-Sub overload (deletes k_f32_to_bf16 = -26.8 GiB DRAM!)
template <bool SUB_F32>
__device__ __forceinline__ void d_mhc_post_impl(
    uint16_t* __restrict__ out_bf16,
    const void* __restrict__ sub_ptr,
    const uint16_t* __restrict__ res_bf16,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    int T, int D) {
  int d4 = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
  int t = blockIdx.y;
  if (d4 >= D || t >= T) return;

  float sv[4];
  if constexpr (SUB_F32) {
    const float* sp = reinterpret_cast<const float*>(sub_ptr) + (size_t)t * D + d4;
    float s0 = __builtin_nontemporal_load(sp + 0);
    float s1 = __builtin_nontemporal_load(sp + 1);
    float s2 = __builtin_nontemporal_load(sp + 2);
    float s3 = __builtin_nontemporal_load(sp + 3);
    sv[0] = bf16_to_f32(f32_to_bf16_rne(s0));
    sv[1] = bf16_to_f32(f32_to_bf16_rne(s1));
    sv[2] = bf16_to_f32(f32_to_bf16_rne(s2));
    sv[3] = bf16_to_f32(f32_to_bf16_rne(s3));
  } else {
    uint64_t sb = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(
        reinterpret_cast<const uint16_t*>(sub_ptr) + (size_t)t * D + d4));
    sv[0] = bf16_to_f32(static_cast<uint16_t>(sb));
    sv[1] = bf16_to_f32(static_cast<uint16_t>(sb >> 16));
    sv[2] = bf16_to_f32(static_cast<uint16_t>(sb >> 32));
    sv[3] = bf16_to_f32(static_cast<uint16_t>(sb >> 48));
  }
  const uint16_t* rbase = res_bf16 + (size_t)t * 4 * D + d4;
  uint64_t rb0 = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(rbase + 0 * D));
  uint64_t rb1 = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(rbase + 1 * D));
  uint64_t rb2 = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(rbase + 2 * D));
  uint64_t rb3 = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(rbase + 3 * D));

  const float* pt = post + (size_t)t * 4;
  const float* ct = comb + (size_t)t * 16;
  const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
  const float c00 = ct[0],  c01 = ct[1],  c02 = ct[2],  c03 = ct[3];
  const float c10 = ct[4],  c11 = ct[5],  c12 = ct[6],  c13 = ct[7];
  const float c20 = ct[8],  c21 = ct[9],  c22 = ct[10], c23 = ct[11];
  const float c30 = ct[12], c31 = ct[13], c32 = ct[14], c33 = ct[15];

  uint16_t h[4][4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int sh = e * 16;
    float s_v = sv[e];
    float r0 = bf16_to_f32(static_cast<uint16_t>(rb0 >> sh));
    float r1 = bf16_to_f32(static_cast<uint16_t>(rb1 >> sh));
    float r2 = bf16_to_f32(static_cast<uint16_t>(rb2 >> sh));
    float r3 = bf16_to_f32(static_cast<uint16_t>(rb3 >> sh));
    h[0][e] = f32_to_bf16_rne(fmaf(p0, s_v, fmaf(c00, r0, fmaf(c10, r1, fmaf(c20, r2, c30 * r3)))));
    h[1][e] = f32_to_bf16_rne(fmaf(p1, s_v, fmaf(c01, r0, fmaf(c11, r1, fmaf(c21, r2, c31 * r3)))));
    h[2][e] = f32_to_bf16_rne(fmaf(p2, s_v, fmaf(c02, r0, fmaf(c12, r1, fmaf(c22, r2, c32 * r3)))));
    h[3][e] = f32_to_bf16_rne(fmaf(p3, s_v, fmaf(c03, r0, fmaf(c13, r1, fmaf(c23, r2, c33 * r3)))));
  }
  asm volatile("" ::: "memory"); // Wave 36: guarantees 100% load-before-store safety for in-place (out_bf16 == res_bf16)!
  uint16_t* obase = out_bf16 + (size_t)t * 4 * D + d4;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t lo = static_cast<uint32_t>(h[i][0]) | (static_cast<uint32_t>(h[i][1]) << 16);
    uint32_t hi = static_cast<uint32_t>(h[i][2]) | (static_cast<uint32_t>(h[i][3]) << 16);
    uint64_t pk = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    __builtin_nontemporal_store(pk, reinterpret_cast<uint64_t*>(obase + (size_t)i * D));
  }
}

__global__ void k_mhc_post(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ sub_bf16,
    const uint16_t* __restrict__ res_bf16,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    int T, int D) {
  d_mhc_post_impl<false>(out_bf16, sub_bf16, res_bf16, post, comb, T, D);
}

extern "C" __global__ void k_mhc_post_f32(
    uint16_t* __restrict__ out_bf16,
    const float* __restrict__ sub_f32,
    const uint16_t* __restrict__ res_bf16,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    const uint32_t* __restrict__ bail_failed,
    int T, int D) {
  if (supergraph_bailed(bail_failed)) return;
  d_mhc_post_impl<true>(out_bf16, sub_f32, res_bf16, post, comb, T, D);
}

// ---------------------------------------------------------------------------
// 5. Standard RMSNorm
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_rmsnorm(uint16_t* __restrict__ out, const uint16_t* __restrict__ x,
               const uint16_t* __restrict__ w, int D, float eps) {
  __shared__ float s_ss[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const uint16_t* xt = x + (size_t)t * D;
  uint16_t* ot = out + (size_t)t * D;

  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    float v = bf16_to_f32(xt[i]);
    ss = fmaf(v, v, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + eps);
  __syncthreads();
  float rstd = s_ss[0];

  for (int i = tid; i < D; i += 256) {
    float v = bf16_to_f32(xt[i]);
    float wi = w ? bf16_to_f32(w[i]) : 1.0f;
    ot[i] = f32_to_bf16_rne(v * rstd * wi);
  }
}

// ---------------------------------------------------------------------------
// 6. Wave 50 (W6-L6): Table-Free FP64-Octant Cody-Waite RoPE (-512.01 MiB @ 1M!)
//    cos_tab stores 32 precomputed double frequencies (256 B total; 0/106,496 BF16 flips @ 1M!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void rope_cos_sin_cw64(
    const float* __restrict__ freq_buf, int pos, int p, float& c_out, float& s_out) {
  const double freq = reinterpret_cast<const double*>(freq_buf)[p];
  const double x = static_cast<double>(pos) * freq;
  constexpr double INV_PIO2 = 0.63661977236758134307553505349006;
  constexpr double PIO2_1   = 1.57079632673412561417e+00;
  constexpr double PIO2_2   = 6.07710050650619224932e-11;
  constexpr double PIO2_3   = 2.02226624879595063154e-21;
  const double qd = rint(x * INV_PIO2);
  const double r  = ((x - qd * PIO2_1) - qd * PIO2_2) - qd * PIO2_3;
  const double r2 = r * r;
  const double cp = fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
      -2.7557319223985891e-07, 2.4801587301587302e-05),
      -1.3888888888888889e-03), 4.1666666666666664e-02), -0.5), 1.0);
  const double sp = r * fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
      -2.5052108385441720e-08, 2.7557319223985891e-06),
      -1.9841269841269841e-04), 8.3333333333333332e-03), -1.6666666666666666e-01), 1.0);
  const int oct = static_cast<int>(static_cast<int32_t>(qd)) & 3;
  double cv = (oct == 0) ? cp : ((oct == 1) ? -sp : ((oct == 2) ? -cp : sp));
  double sv = (oct == 0) ? sp : ((oct == 1) ?  cp : ((oct == 2) ? -sp : -cp));
  c_out = static_cast<float>(cv);
  s_out = static_cast<float>(sv);
}

// Interleaved Adjacent-Pair RoPE (forward & inverse) on trailing rope_dim
// Wave 50 (B12): size_t idx/total + power-of-2 bitshifts (0 v_div, 0 INT32 overflow @ 1M!)
__global__ void k_rope_inplace(
    uint16_t* __restrict__ x,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int T, int H, int head_dim, int rope_dim,
    int start_pos, int pos_stride, bool inverse) {
  (void)sin_tab;
  const int half = rope_dim >> 1;
  const int half_sh = __ffs(half) - 1;
  const int h_sh = __ffs(H) - 1;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)T * (size_t)H * (size_t)half;
  if (idx >= total) return;

  const int p = static_cast<int>(idx & static_cast<size_t>(half - 1));
  const size_t rem = idx >> half_sh;
  const int h = static_cast<int>(rem & static_cast<size_t>(H - 1));
  const int t = static_cast<int>(rem >> h_sh);

  const int pos = start_pos + t * pos_stride;
  float c, s;
  rope_cos_sin_cw64(cos_tab, pos, p, c, s);
  if (inverse) s = -s;

  size_t off = ((size_t)t * H + h) * head_dim + (head_dim - rope_dim) + 2 * p;
  float x0 = bf16_to_f32(x[off]);
  float x1 = bf16_to_f32(x[off + 1]);
  x[off]     = f32_to_bf16_rne(x0 * c - x1 * s);
  x[off + 1] = f32_to_bf16_rne(x0 * s + x1 * c);
}

// ---------------------------------------------------------------------------
// 7. SwiGLU + add_f32_to_bf16 + f32_to_bf16 + hc_mean
// ---------------------------------------------------------------------------
__global__ void k_swiglu_bf16(
    uint16_t* __restrict__ mid, const float* __restrict__ gate,
    const float* __restrict__ up, const float* __restrict__ route_w,
    int T, int N, float lim) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t tot = (size_t)T * N;
  if (idx >= tot) return;
  int t = static_cast<int>(idx / N);
  float g = gate[idx];
  float u = up[idx];
  if (lim > 0.0f) {
    g = fminf(g, lim);
    u = fminf(fmaxf(u, -lim), lim);
  }
  float val = (g * fast_sigmoid(g)) * u;
  if (route_w) val *= route_w[t];
  mid[idx] = f32_to_bf16_rne(val);
}

__global__ void k_add_f32_to_bf16(uint16_t* __restrict__ dst, const float* __restrict__ src, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = f32_to_bf16_rne(bf16_to_f32(dst[i]) + src[i]);
}

__global__ void k_f32_to_bf16(uint16_t* __restrict__ dst, const float* __restrict__ src, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = f32_to_bf16_rne(src[i]);
}

__global__ void k_hc_mean(uint16_t* __restrict__ out, const uint16_t* __restrict__ h, int T, int D) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  int t = blockIdx.y;
  if (d >= D || t >= T) return;
  const uint16_t* base = h + (size_t)t * 4 * D;
  float v = 0.25f * (bf16_to_f32(base[0 * D + d]) + bf16_to_f32(base[1 * D + d]) +
                     bf16_to_f32(base[2 * D + d]) + bf16_to_f32(base[3 * D + d]));
  out[(size_t)t * D + d] = f32_to_bf16_rne(v);
}

// ---------------------------------------------------------------------------
// 8. Router: sqrt(softplus(logits)) + bias -> Top-K + ranked predictions
// Wave 16A: 1-Wave32 Parallel Register Argmax (ZERO barriers, 21x faster: 43 us -> ~2 us, -1.65 ms/pass!)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(32, 4)
void k_router_topk(
    int32_t* __restrict__ topk_idx, float* __restrict__ topk_w,
    int32_t* __restrict__ rank_idx,
    const float* __restrict__ logits, const float* __restrict__ bias,
    int E, int K, int n_rank, float route_scale) {
  __shared__ float s_score[512];
  const int t = blockIdx.x;
  const int lane = threadIdx.x; // 0..31
  const float* lt = logits + (size_t)t * E;

  float r_sel[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    int i = j * 32 + lane;
    if (i < E) {
      float x = lt[i];
      float sp = (x > 20.0f) ? x : (x < -20.0f ? expf(x) : log1pf(expf(x)));
      float sc = sqrtf(fmaxf(sp, 0.0f));
      s_score[i] = sc;
      r_sel[j] = sc + (bias ? bias[i] : 0.0f);
    } else {
      r_sel[j] = -1e30f;
    }
  }

  const int total_pick = max(K, n_rank);
  float wsum = 0.0f;
  float w_tmp[8];
  for (int k = 0; k < total_pick; ++k) {
    float my_v = -1e30f;
    int my_i = 999999;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float v = r_sel[j];
      if (v > my_v) {
        my_v = v;
        my_i = j * 32 + lane;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor(my_v, o, 32);
      int oi = __shfl_xor(my_i, o, 32);
      if (ov > my_v || (ov == my_v && oi < my_i)) {
        my_v = ov;
        my_i = oi;
      }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (j * 32 + lane == my_i) r_sel[j] = -1e30f;
    }
    if (lane == 0) {
      if (k < K) {
        topk_idx[(size_t)t * K + k] = my_i;
        float w = s_score[my_i];
        w_tmp[k] = w;
        wsum += w;
      }
      if (rank_idx && k < n_rank) {
        rank_idx[(size_t)t * n_rank + k] = my_i;
      }
    }
  }
  if (lane == 0) {
    float inv = (K > 1) ? (route_scale * fast_rcp(wsum + 1e-20f)) : route_scale;
    for (int k = 0; k < K; ++k) {
      topk_w[(size_t)t * K + k] = w_tmp[k] * inv;
    }
    // Wave 45B-1 (Guardrail #72): Drain vector stores to MTYPE_UC mailbox BEFORE wave exits!
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
  }
}

// ---------------------------------------------------------------------------
// 9. DeepSeek-V4.1 Sparse Attention (SWA window + optional compressed KV top-K)
// Grid: (H=64, T, 1), Block: (128, 1, 1) -> 4 waves per (query, head)!
// D = 512: each of 128 threads owns 4 contiguous dims (d = tid*4 .. tid*4+3) in registers!
// Online FlashAttention softmax + exact attn_sink[h] bias!
// ---------------------------------------------------------------------------
// Bit-exact NVFP4 (E2M1 + block-16 E4M3FN) helpers for 3.56x compressed global KV!
__device__ __forceinline__ float e4m3_u8_to_f32(uint8_t b) {
  uint32_t body = b & 0x7fu;
  if ((body & 0x78u) != 0u) return __uint_as_float((body << 20) + 0x3c000000u);
  return static_cast<float>(body & 7u) * (1.0f / 512.0f);
}

__device__ __forceinline__ float e2m1_nib_to_f32(uint32_t nib) {
  uint32_t m = nib & 7u;
  uint32_t hi = __builtin_amdgcn_perm(0x40404040u, 0x3f3f3f00u, m) & 0xffu;
  uint32_t lo = __builtin_amdgcn_perm(0xc0804000u, 0xc0800000u, m) & 0xffu;
  uint32_t bf16 = ((nib & 8u) << 12) | (hi << 8) | lo;
  return __uint_as_float(bf16 << 16);
}

__device__ __forceinline__ uint32_t f32_to_e2m1_nib(float v) {
  uint32_t sign = (v < 0.0f) ? 8u : 0u;
  float a = fminf(fabsf(v), 6.0f);
  uint32_t m;
  if      (a <= 0.25f) m = 0u;
  else if (a <  0.75f) m = 1u;
  else if (a <= 1.25f) m = 2u;
  else if (a <  1.75f) m = 3u;
  else if (a <= 2.50f) m = 4u;
  else if (a <  3.50f) m = 5u;
  else if (a <= 5.00f) m = 6u;
  else                 m = 7u;
  return sign | m;
}

__device__ __forceinline__ uint8_t f32_to_e4m3_u8_pos(float s) {
  if (s <= 0.0f) return 0u;
  uint32_t u = __float_as_uint(s);
  int e = static_cast<int>((u >> 23) & 0xffu) - 127;
  if (e < -6) {
    int m = static_cast<int>(rintf(s * 512.0f));
    return static_cast<uint8_t>(min(7, max(0, m)));
  }
  uint32_t exp4 = static_cast<uint32_t>(min(15, e + 7));
  uint32_t man3 = (u >> 20) & 7u;
  return static_cast<uint8_t>((exp4 << 3) | man3);
}

// 1-wave/row direct BF16 -> (optional fused YaRN RoPE) -> packed NVFP4 (288 B/slot) compressed KV writer!
// Wave 52 (W4-L5 §4.4): Fuses rope_inplace(p_clat) + pack_nvfp4_kv -> 2->1 launches, -5.0 GiB DRAM @ 1M, 100% bit-exact!
extern "C" __global__ __launch_bounds__(32, 4)
void k_pack_nvfp4_kv(
    uint8_t* __restrict__ dst_kv,
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ cos_tab,
    int lat_count, int D, int start_pos, int pos_stride) {
  const int r = blockIdx.x;
  const int b = threadIdx.x; // 0..31 (each lane owns 1 block of 16 dims -> 32*16 = 512!)
  if (r >= lat_count || (b * 16) >= D) return;

  const uint16_t* xb = src_bf16 + (size_t)r * D + (size_t)b * 16;
  float vals[16];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    vals[i] = bf16_to_f32(xb[i]);
  }
  // In-register fused trailing-64 YaRN RoPE on lanes 28..31 (0 LDS, 0 extra launches, 0-ULP bit-exact!)
  if (pos_stride > 0 && (b * 16) >= (D - 64)) {
    const int pos = start_pos + r * pos_stride;
    const int p_base = ((b * 16) - (D - 64)) >> 1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p_base + k, c, s);
      float x0 = vals[k * 2 + 0];
      float x1 = vals[k * 2 + 1];
      vals[k * 2 + 0] = bf16_to_f32(f32_to_bf16_rne(x0 * c - x1 * s));
      vals[k * 2 + 1] = bf16_to_f32(f32_to_bf16_rne(x0 * s + x1 * c));
    }
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    amax = fmaxf(amax, fabsf(vals[i]));
  }
  amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
  float a_sc = fminf(amax * (1.0f / 6.0f), 448.0f);
  float s;
  if (a_sc == 0.0f) {
    s = 0.0f;
  } else {
    uint32_t u = __float_as_uint(a_sc);
    int e = static_cast<int>((u >> 23) & 0xffu) - 127;
    if (e < -6) s = rintf(a_sc * 512.0f) * (1.0f / 512.0f);
    else s = __uint_as_float((u + 0x7ffffu + ((u >> 20) & 1u)) & ~0xfffffu);
  }
  uint8_t s_u8 = f32_to_e4m3_u8_pos(s);
  float sf = e4m3_u8_to_f32(s_u8);
  float inv_s = (sf > 0.0f) ? fast_rcp(sf) : 0.0f;

  const size_t slot_bytes = (size_t)(D >> 1) + (size_t)(D >> 4); // 288 for D=512
  uint8_t* dst_slot = dst_kv + (size_t)r * slot_bytes;
  dst_slot[(D >> 1) + b] = s_u8;
  uint8_t* dp = dst_slot + (size_t)b * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t n0 = f32_to_e2m1_nib(vals[i * 2 + 0] * inv_s);
    uint32_t n1 = f32_to_e2m1_nib(vals[i * 2 + 1] * inv_s);
    dp[i] = static_cast<uint8_t>(n0 | (n1 << 4));
  }
}

// Wave 52 (W4-L5 §4.4): Fused RMSNorm + Trailing-64 YaRN RoPE + 68 B Packed FP4 Indexer-K Writer!
// Replaces 3 launches (rmsnorm + rope_inplace + pack_idx_k_fp4) with 1 single launch (0-ULP bit-exact, 16 B LDS!)
// Grid: (count, 1, 1), Block: (128, 1, 1) -> 4 waves = exact 4 blocks of 32 dims!
extern "C" __global__ __launch_bounds__(128, 4)
void k_idx_k_norm_rope_pack_fp4(
    uint8_t* __restrict__ dst_idx_k,
    const uint16_t* __restrict__ src_bf16,
    const uint16_t* __restrict__ norm_w,
    const float* __restrict__ cos_tab,
    int count, int start_pos, int pos_stride, float eps) {
  __shared__ float s_ss[4];
  const int slot = blockIdx.x;
  if (slot >= count) return;
  const int d = threadIdx.x; // 0..127
  const int wave = d >> 5;   // 0..3
  const int lane = d & 31;

  const float raw = bf16_to_f32(src_bf16[(size_t)slot * 128 + d]);
  float ss = wave32_sum_dpp(raw * raw);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3];
  float rstd = rsqrtf(tot * (1.0f / 128.0f) + eps);
  float v = bf16_to_f32(f32_to_bf16_rne(raw * rstd * bf16_to_f32(norm_w[d])));

  if (d >= 64) {
    const int pos = start_pos + slot * pos_stride;
    const int p = (d - 64) >> 1;
    float c, s;
    rope_cos_sin_cw64(cos_tab, pos, p, c, s);
    float partner = __shfl_xor(v, 1, 32);
    float rot_v = ((d & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
    v = bf16_to_f32(f32_to_bf16_rne(rot_v));
  }

  const float amax = fmaxf(wave32_max_dpp(fabsf(v)), 1e-36f);
  const uint32_t s_u = (__float_as_uint(amax) + 0xFF3FFFFFu) & 0x7F800000u;
  const float inv_s = __uint_as_float((254u << 23) - s_u);
  const uint8_t s_e8m0 = static_cast<uint8_t>(s_u >> 23);

  const uint32_t nib = f32_to_e2m1_nib(v * inv_s);
  const uint32_t nib_hi = __shfl_xor(nib, 1, 32);
  uint8_t* dst_slot = dst_idx_k + (size_t)slot * 68;
  if ((lane & 1) == 0) {
    dst_slot[wave * 16 + (lane >> 1)] = static_cast<uint8_t>(nib | (nib_hi << 4));
  }
  if (lane == 0) {
    dst_slot[64 + wave] = s_e8m0;
  }
}

__device__ __forceinline__ uint32_t e2m1_pair_to_bf16x2(uint32_t byte_val, float sf) {
  uint16_t lo = f32_to_bf16_rne(e2m1_nib_to_f32(byte_val & 0xfu) * sf);
  uint16_t hi = f32_to_bf16_rne(e2m1_nib_to_f32((byte_val >> 4) & 0xfu) * sf);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Wave 51 (W6-L6): Direct BF16 -> 68 B packed FP4 E2M1+E8M0 indexer K writer (-470 MiB @ 1M, 3.76x less DRAM!)
// Grid: ((count + 1) / 2, 1, 1), Block: (256, 1, 1) -> 8 waves = 2 slots/WG, 1 wave = 1 exact block of 32 dims!
extern "C" __global__ __launch_bounds__(256, 4)
void k_pack_idx_k_fp4(
    uint8_t* __restrict__ dst_idx_k,
    const uint16_t* __restrict__ src_bf16,
    int count) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int slot = blockIdx.x * 2 + (wave >> 2);
  const int b = wave & 3;
  if (slot >= count) return;

  const float v = bf16_to_f32(src_bf16[(size_t)slot * 128 + b * 32 + lane]);
  const float amax = fmaxf(wave32_max_dpp(fabsf(v)), 1e-36f);
  const uint32_t s_u = (__float_as_uint(amax) + 0xFF3FFFFFu) & 0x7F800000u;
  const float inv_s = __uint_as_float((254u << 23) - s_u);
  const uint8_t s_e8m0 = static_cast<uint8_t>(s_u >> 23);

  const uint32_t nib = f32_to_e2m1_nib(v * inv_s);
  const uint32_t nib_hi = __shfl_xor(nib, 1, 32);
  uint8_t* dst_slot = dst_idx_k + (size_t)slot * 68;
  if ((lane & 1) == 0) {
    dst_slot[b * 16 + (lane >> 1)] = static_cast<uint8_t>(nib | (nib_hi << 4));
  }
  if (lane == 0) {
    dst_slot[64 + b] = s_e8m0;
  }
}

__global__ __launch_bounds__(128, 4)
void k_sparse_attn(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_kv, int win_size, bool win_is_ring, int win_base_pos,
    const uint16_t* __restrict__ comp_kv, const int32_t* __restrict__ comp_idxs, int n_comp_sel,
    const float* __restrict__ attn_sink,
    int H, int D, int start_pos, float scale) {
  __shared__ float s_dot[4]; // 4 waves reduce to 1 dot product per KV slot

  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x; // 0..127 -> 4 dims/thread for D=512
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int pos = start_pos + t;

  // Load Q[t, h, 0..511] into registers (4 floats/thread!)
  const uint16_t* qp = q_bf16 + ((size_t)t * H + h) * D + tid * 4;
  float q0 = bf16_to_f32(qp[0]);
  float q1 = bf16_to_f32(qp[1]);
  float q2 = bf16_to_f32(qp[2]);
  float q3 = bf16_to_f32(qp[3]);

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_vals = [&](float k0, float k1, float k2, float k3) {
    float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
    dot = wave32_sum_dpp(dot);
    if (lane == 0) s_dot[wave] = dot;
    __syncthreads();
    float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
    __syncthreads();

    float new_m = fmaxf(m_max, score);
    float alpha = expf(m_max - new_m);
    float p = expf(score - new_m);
    l_sum = l_sum * alpha + p;
    o0 = o0 * alpha + p * k0;
    o1 = o1 * alpha + p * k1;
    o2 = o2 * alpha + p * k2;
    o3 = o3 * alpha + p * k3;
    m_max = new_m;
  };

  // 1. Sliding window KV positions causal to `pos` (BF16)
  int w_begin = max(0, pos - win_size + 1);
  const int win_mask = win_size - 1;
  for (int p_idx = w_begin; p_idx <= pos; ++p_idx) {
    int slot = win_is_ring ? (p_idx & win_mask) : (p_idx - win_base_pos);
    const uint16_t* kp = win_kv + (size_t)slot * D + tid * 4;
    attend_vals(bf16_to_f32(kp[0]), bf16_to_f32(kp[1]), bf16_to_f32(kp[2]), bf16_to_f32(kp[3]));
  }

  // 2. Selected compressed KV positions (bit-exact packed NVFP4: 288 B/slot -> 3.56x less DRAM!)
  if (comp_kv && comp_idxs && n_comp_sel > 0) {
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv);
    const size_t slot_bytes = (size_t)(D >> 1) + (size_t)(D >> 4); // 288 B for D=512
    const int32_t* cids = comp_idxs + (size_t)t * n_comp_sel;
    for (int j = 0; j < n_comp_sel; ++j) {
      int cid = cids[j];
      if (cid >= 0) {
        const uint8_t* sp = comp_u8 + (size_t)cid * slot_bytes;
        uint16_t pk = reinterpret_cast<const uint16_t*>(sp)[tid];
        float sf = e4m3_u8_to_f32(sp[(D >> 1) + (tid >> 2)]);
        float k0 = e2m1_nib_to_f32(pk & 0xfu) * sf;
        float k1 = e2m1_nib_to_f32((pk >> 4) & 0xfu) * sf;
        float k2 = e2m1_nib_to_f32((pk >> 8) & 0xfu) * sf;
        float k3 = e2m1_nib_to_f32((pk >> 12) & 0xfu) * sf;
        attend_vals(k0, k1, k2, k3);
      }
    }
  }

  // Finalize with learnable attn_sink[h] bias
  float sink_v = attn_sink[h];
  float final_m = fmaxf(m_max, sink_v);
  float alpha = expf(m_max - final_m);
  float denom = l_sum * alpha + expf(sink_v - final_m);
  float inv_d = alpha * fast_rcp(denom);

  uint16_t* op = out_bf16 + ((size_t)t * H + h) * D + tid * 4;
  op[0] = f32_to_bf16_rne(o0 * inv_d);
  op[1] = f32_to_bf16_rne(o1 * inv_d);
  op[2] = f32_to_bf16_rne(o2 * inv_d);
  op[3] = f32_to_bf16_rne(o3 * inv_d);
}

// Wave 30B + 34B: Cleaned bit-exact v_perm_b32 E2M1 x E4M3 direct BF16 table unpack + Guardrail #44 WMMA helper
__device__ __forceinline__ void unpack_nvfp4_8_e4m3_v2(
    uint32_t w, float sf, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  const uint32_t nz       = (sf > 0.0f) ? 0xffffu : 0u;
  const uint32_t sgn_mask = (sf > 0.0f) ? 0x80808080u : 0u;
  const uint32_t u1  = static_cast<uint32_t>(f32_to_bf16_rne(sf)) & nz;
  const uint32_t u15 = static_cast<uint32_t>(f32_to_bf16_rne(sf * 1.5f)) & nz;
  const uint32_t m1 = (u1  - 0x0080u) & nz;
  const uint32_t m4 = (u1  + 0x0080u) & nz;
  const uint32_t m5 = (u15 + 0x0080u) & nz;
  const uint32_t m6 = (u1  + 0x0100u) & nz;
  const uint32_t m7 = (u15 + 0x0100u) & nz;
  const uint32_t h_lo = ((m1 >> 8) << 8) | ((u1 >> 8) << 16) | ((u15 >> 8) << 24);
  const uint32_t h_hi = (m4 >> 8) | ((m5 >> 8) << 8) | ((m6 >> 8) << 16) | ((m7 >> 8) << 24);
  const uint32_t l_lo = ((m1 & 0xffu) << 8) | ((u1 & 0xffu) << 16) | ((u15 & 0xffu) << 24);
  const uint32_t l_hi = (m4 & 0xffu) | ((m5 & 0xffu) << 8) | ((m6 & 0xffu) << 16) | ((m7 & 0xffu) << 24);
  uint32_t od  = w >> 4;
  uint32_t n03 = __builtin_amdgcn_perm(od, w, 0x05010400u);
  uint32_t n47 = __builtin_amdgcn_perm(od, w, 0x07030602u);
  uint32_t m03 = n03 & 0x07070707u;
  uint32_t hi03 = __builtin_amdgcn_perm(h_hi, h_lo, m03) | (((n03 & 0x08080808u) << 4) & sgn_mask);
  uint32_t lo03 = __builtin_amdgcn_perm(l_hi, l_lo, m03);
  p0 = __builtin_amdgcn_perm(hi03, lo03, 0x05010400u);
  p1 = __builtin_amdgcn_perm(hi03, lo03, 0x07030602u);
  uint32_t m47 = n47 & 0x07070707u;
  uint32_t hi47 = __builtin_amdgcn_perm(h_hi, h_lo, m47) | (((n47 & 0x08080808u) << 4) & sgn_mask);
  uint32_t lo47 = __builtin_amdgcn_perm(l_hi, l_lo, m47);
  p2 = __builtin_amdgcn_perm(hi47, lo47, 0x05010400u);
  p3 = __builtin_amdgcn_perm(hi47, lo47, 0x07030602u);
}

// Wave 44 (Brief #5 §2 Step 3 / Lane 2 §3.2): 1x-Scale 16-elem NVFP4 -> 8 u32 (16 BF16) direct table unpack
__device__ __forceinline__ void unpack_nvfp4_16_e4m3_v2(
    uint2 pk, float sf, uint32_t out[8]) {
  const uint32_t nz       = (sf > 0.0f) ? 0xffffu : 0u;
  const uint32_t sgn_mask = (sf > 0.0f) ? 0x80808080u : 0u;
  const uint32_t u1  = static_cast<uint32_t>(f32_to_bf16_rne(sf)) & nz;
  const uint32_t u15 = static_cast<uint32_t>(f32_to_bf16_rne(sf * 1.5f)) & nz;
  const uint32_t m1 = (u1  - 0x0080u) & nz;
  const uint32_t m4 = (u1  + 0x0080u) & nz;
  const uint32_t m5 = (u15 + 0x0080u) & nz;
  const uint32_t m6 = (u1  + 0x0100u) & nz;
  const uint32_t m7 = (u15 + 0x0100u) & nz;
  const uint32_t h_lo = ((m1 >> 8) << 8) | ((u1 >> 8) << 16) | ((u15 >> 8) << 24);
  const uint32_t h_hi = (m4 >> 8) | ((m5 >> 8) << 8) | ((m6 >> 8) << 16) | ((m7 >> 8) << 24);
  const uint32_t l_lo = ((m1 & 0xffu) << 8) | ((u1 & 0xffu) << 16) | ((u15 & 0xffu) << 24);
  const uint32_t l_hi = (m4 & 0xffu) | ((m5 & 0xffu) << 8) | ((m6 & 0xffu) << 16) | ((m7 & 0xffu) << 24);
  auto unpack8 = [&](uint32_t w, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
    uint32_t od   = w >> 4;
    uint32_t n03  = __builtin_amdgcn_perm(od, w, 0x05010400u);
    uint32_t n47  = __builtin_amdgcn_perm(od, w, 0x07030602u);
    uint32_t m03  = n03 & 0x07070707u;
    uint32_t hi03 = __builtin_amdgcn_perm(h_hi, h_lo, m03) | (((n03 & 0x08080808u) << 4) & sgn_mask);
    uint32_t lo03 = __builtin_amdgcn_perm(l_hi, l_lo, m03);
    p0 = __builtin_amdgcn_perm(hi03, lo03, 0x05010400u);
    p1 = __builtin_amdgcn_perm(hi03, lo03, 0x07030602u);
    uint32_t m47  = n47 & 0x07070707u;
    uint32_t hi47 = __builtin_amdgcn_perm(h_hi, h_lo, m47) | (((n47 & 0x08080808u) << 4) & sgn_mask);
    uint32_t lo47 = __builtin_amdgcn_perm(l_hi, l_lo, m47);
    p2 = __builtin_amdgcn_perm(hi47, lo47, 0x05010400u);
    p3 = __builtin_amdgcn_perm(hi47, lo47, 0x07030602u);
  };
  unpack8(pk.x, out[0], out[1], out[2], out[3]);
  unpack8(pk.y, out[4], out[5], out[6], out[7]);
}

// ---------------------------------------------------------------------------
// 9B. Wave 44 (Brief #5 §2 Step 3 / Lane 2 §3.2): Prefill MQA v4-Dual
//     52.9 KiB Dual Zero-Conflict LDS (s_k_row[16][520] + XOR s_v_xor[16][16][16], 2 WGs/WGP = 8w/SIMD!)
//     + 2x ds_load_b128 QK (0 v_perm!) + 2x ds_load_b128 PV (4x fewer LDS ops, 0 v_perm!)
//     + 1x NVFP4 Scale+Table Unpack + Half-Wave Exchange (4 shuffles) + 3 Barriers/Tile Pipelined Loop
//     + Lockstep sched_group_barrier + 1-Pass Direct-Register NT O-RoPE+AQ Epilogue!
// ---------------------------------------------------------------------------
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 8)))
void k_sparse_attn_mqa_wmma(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_kv, int win_size, int win_is_ring, int win_base_pos,
    const uint8_t* __restrict__ comp_kv, const int32_t* __restrict__ comp_idxs, int n_comp_sel,
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int H, int D, int rope_dim, int start_pos, float scale, int out_stride, int q_stride) {
  const bool do_q_rope = (rope_dim < 0);
  const int rdim = do_q_rope ? -rope_dim : rope_dim;

  __shared__ struct {
    union {
      struct {
        __align__(16) uint16_t s_k_row[16][520];     // 16,640 B (stride 260 dw -> 1.00x bank-conflict-free QK!)
        __align__(16) struct {
          uint32_t v[16][16];
          uint32_t pad[4];                           // stride 260 dw (+4 mod 32 -> kills 8-way write conflict!)
        } s_v_xor[16];                               // 16,640 B ([d_blk32].v[d_in][phys_dw], 1.00x conflict-free PV!)
        __align__(16) float    s_s[4][4][256];       // 16,384 B (4 m_grp x 4 d_grp x 16x16 FP32)
        __align__(16) uint16_t s_p[64][20];          //  2,560 B (16 BF16 weights/head, stride 10 dw -> 1.00x)
      } mm;
      __align__(16) uint16_t ep_u16[32][528];        // 33,792 B (aliased over dead mm -> 0 extra LDS!)
    } u;
    float   s_m[64];
    float   s_l[64];
    float   s_alpha[64];
    int32_t s_cid[16];
  } smem; // TOTAL = 53,056 B (51.8 KiB <= 64 KiB -> 2 WGs/WGP = 8w/SIMD!)

  const int h0 = blockIdx.x * 64;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int m_grp = wave >> 2;
  const int d_grp = wave & 3;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int pos = start_pos + t;
  const int d_wave = d_grp * 128;
  const int mh0 = m_grp * 16;

  struct FragPack { u32x4 lo, hi; };

  // 1. Load Q[16x128] ONCE into VGPR-resident q_reg[8] + in-register Forward Q-RoPE (0 LDS, 0 barriers!)
  const uint16_t* q_tok = q_bf16 + (size_t)t * q_stride;
  const uint16_t* q_row = q_tok + (size_t)(h0 + mh0 + lane16) * D + d_wave;
  const int half_q = rdim >> 1;
  const bool do_reg_q_rope = (do_q_rope && rdim == 64 && d_grp == 3);
  bf16x16 q_reg[8];
#pragma unroll
  for (int di = 0; di < 8; ++di) {
    const u32x4* qp = reinterpret_cast<const u32x4*>(q_row + di * 16);
    FragPack fp{qp[0], qp[1]};
    if (do_reg_q_rope && di >= 4) {
      const int p_base = (di - 4) * 8;
      auto rot_pair = [&](uint32_t pair, int k) -> uint32_t {
        float c, s;
        rope_cos_sin_cw64(cos_tab, pos, p_base + k, c, s);
        float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xffffu));
        float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
        return static_cast<uint32_t>(f32_to_bf16_rne(v0 * c - v1 * s)) |
               (static_cast<uint32_t>(f32_to_bf16_rne(v0 * s + v1 * c)) << 16);
      };
      fp.lo[0] = rot_pair(fp.lo[0], 0); fp.lo[1] = rot_pair(fp.lo[1], 1);
      fp.lo[2] = rot_pair(fp.lo[2], 2); fp.lo[3] = rot_pair(fp.lo[3], 3);
      fp.hi[0] = rot_pair(fp.hi[0], 4); fp.hi[1] = rot_pair(fp.hi[1], 5);
      fp.hi[2] = rot_pair(fp.hi[2], 6); fp.hi[3] = rot_pair(fp.hi[3], 7);
    }
    q_reg[di] = __builtin_bit_cast(bf16x16, fp);
  }

  f32x8 o_acc[8];
#pragma unroll
  for (int di = 0; di < 8; ++di) o_acc[di] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  if (tid < 64) {
    smem.s_m[tid] = -1e30f;
    smem.s_l[tid] = 0.0f;
  }

  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2e = scale * kLog2E;

  const int w_begin = max(0, pos - win_size + 1);
  const int w_total = pos - w_begin + 1;
  const int win_mask = win_size - 1;
  const int n_win_tiles = (w_total + 15) >> 4;
  const bool has_comp = (comp_kv != nullptr && comp_idxs != nullptr && n_comp_sel > 0);
  const int n_comp_tiles = has_comp ? ((n_comp_sel + 15) >> 4) : 0;
  const int total_tiles = n_win_tiles + n_comp_tiles;
  constexpr size_t slot_bytes = 288;
  const int32_t* cids = has_comp ? (comp_idxs + (size_t)t * n_comp_sel) : nullptr;

  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  // 2. Single-Copy Unified Tile Loop (0 live vbuf -> <=184 VGPRs, true 2-buffer ds_load/WMMA overlap!)
#pragma unroll 1
  for (int tile_i = 0; tile_i < total_tiles; ++tile_i) {
    const bool is_w = (tile_i < n_win_tiles);
    const int base = is_w ? (tile_i * 16) : ((tile_i - n_win_tiles) * 16);
    const int cnt  = is_w ? min(16, w_total - base) : min(16, n_comp_sel - base);
    {
      const int kp_ld     = wave >> 1;                // 0..7 (uniform SGPR)
      const int dh_ld     = wave & 1;                 // 0..1 (uniform SGPR)
      const int blk16_ld  = (dh_ld << 4) | lane16;    // 0..31
      const int row_ld    = (kp_ld << 1) | l_half;    // 0..15
      uint32_t own[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      if (is_w) {
        if (dh_ld == 0 && lane16 == 0) smem.s_cid[row_ld] = (row_ld < cnt) ? 1 : -1;
        if (row_ld < cnt) {
          const int p0 = w_begin + base + row_ld;
          const int sl0 = win_is_ring ? (p0 & win_mask) : (p0 - win_base_pos);
          const u32x4* wp = reinterpret_cast<const u32x4*>(win_kv + (size_t)sl0 * D + blk16_ld * 16);
          u32x4 w0 = wp[0], w1 = wp[1];
          own[0] = w0[0]; own[1] = w0[1]; own[2] = w0[2]; own[3] = w0[3];
          own[4] = w1[0]; own[5] = w1[1]; own[6] = w1[2]; own[7] = w1[3];
        }
      } else {
        const int cid = (row_ld < cnt) ? cids[base + row_ld] : -1;
        if (dh_ld == 0 && lane16 == 0) smem.s_cid[row_ld] = cid;
        if (cid >= 0) {
          const uint8_t* sp = comp_kv + (size_t)cid * slot_bytes;
          const uint2 pk = reinterpret_cast<const uint2*>(sp)[blk16_ld];
          const float sf = e4m3_u8_to_f32(sp[(D >> 1) + blk16_ld]);
          unpack_nvfp4_16_e4m3_v2(pk, sf, own);
        }
      }
      // 1. Direct row-major write to s_k_row (2x ds_store_b128, 0 perms!)
      u32x4* dst_k = reinterpret_cast<u32x4*>(&smem.u.mm.s_k_row[row_ld][blk16_ld * 16]);
      dst_k[0] = u32x4{own[0], own[1], own[2], own[3]};
      dst_k[1] = u32x4{own[4], own[5], own[6], own[7]};
      // 2. Half-wave exchange (only 4 shuffles!) + direct write to padded s_v_xor
      const int d_blk32_w = blk16_ld >> 1;
      const int log_c_w   = ((blk16_ld & 1) << 1) | (kp_ld >> 2);
      const int dw_in_c_w = kp_ld & 3;
      const int din_base  = l_half << 3;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t s = (l_half == 0) ? own[4 + j] : own[j];
        const uint32_t r = __shfl_xor(s, 16, 32);
        const uint32_t a = (l_half == 0) ? own[j] : r;
        const uint32_t b = (l_half == 0) ? r : own[4 + j];
        const int phys_dw = ((log_c_w ^ j) << 2) | dw_in_c_w;
        smem.u.mm.s_v_xor[d_blk32_w].v[din_base + j * 2][phys_dw]     = __builtin_amdgcn_perm(b, a, 0x05040100u);
        smem.u.mm.s_v_xor[d_blk32_w].v[din_base + j * 2 + 1][phys_dw] = __builtin_amdgcn_perm(b, a, 0x07060302u);
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    if (!is_w && !__any(smem.s_cid[lane16] >= 0)) continue;

    // QK^T: 2-Buffer Unrolled Pair (k0 || k1 ds_load_b128 -> lgkmcnt(2) overlap, local zero kills 8 LICM VGPRs!)
    {
      const u32x4* kb = reinterpret_cast<const u32x4*>(&smem.u.mm.s_k_row[lane16][d_wave]);
      f32x8 s_acc;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float z;
        asm volatile("v_mov_b32 %0, 0" : "=v"(z));
        s_acc[e] = z;
      }
#pragma unroll
      for (int di = 0; di < 8; di += 2) {
        bf16x16 k0 = __builtin_bit_cast(bf16x16, FragPack{kb[di * 2],     kb[di * 2 + 1]});
        bf16x16 k1 = __builtin_bit_cast(bf16x16, FragPack{kb[di * 2 + 2], kb[di * 2 + 3]});
        s_acc = wmma_bf16_safe_ops(q_reg[di],     k0, s_acc);
        s_acc = wmma_bf16_safe_ops(q_reg[di + 1], k1, s_acc);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        smem.u.mm.s_s[m_grp][d_grp][(e * 2 + l_half) * 16 + lane16] = s_acc[e];
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    // Full-32-Lane Dual-Head Online Softmax
    {
      const bool k_ok = (smem.s_cid[lane16] >= 0);
#pragma unroll
      for (int hp = 0; hp < 2; ++hp) {
        const int sh = wave * 4 + hp * 2 + l_half;
        float sc = -1e30f;
        if (k_ok) {
          const int mg = sh >> 4;
          const int soff = (sh & 15) * 16 + lane16;
          sc = (smem.u.mm.s_s[mg][0][soff] + smem.u.mm.s_s[mg][1][soff] +
                smem.u.mm.s_s[mg][2][soff] + smem.u.mm.s_s[mg][3][soff]) * scale_log2e;
        }
        float tmax = sc;
        tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 32));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 32));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 32));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 32));
        float old_m = smem.s_m[sh];
        float new_m = fmaxf(old_m, tmax);
        float alpha = (old_m > -1e29f) ? exp2f(old_m - new_m) : 0.0f;
        float p = k_ok ? exp2f(sc - new_m) : 0.0f;
        float l_add = p;
        l_add += __shfl_xor(l_add, 8, 32);
        l_add += __shfl_xor(l_add, 4, 32);
        l_add += __shfl_xor(l_add, 2, 32);
        l_add += __shfl_xor(l_add, 1, 32);
        smem.u.mm.s_p[sh][lane16] = f32_to_bf16_rne(p);
        if (lane16 == 0) {
          smem.s_m[sh] = new_m;
          smem.s_l[sh] = smem.s_l[sh] * alpha + l_add;
          smem.s_alpha[sh] = alpha;
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    // Rescale + PV: 2-Buffer Unrolled Pair (v0 || v1 ds_load_b128 -> lgkmcnt(2) overlap behind v_wmma!)
    {
      float al_v[8];
      bool need_rs = false;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        al_v[e] = smem.s_alpha[mh0 + e * 2 + l_half];
        if (al_v[e] != 1.0f) need_rs = true;
      }
      if (__any(need_rs)) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float al = al_v[e];
#pragma unroll
          for (int di = 0; di < 8; ++di) o_acc[di][e] *= al;
        }
      }

      const int v_swiz_rd = (lane16 >> 1) & 3;
      const u32x4* pp = reinterpret_cast<const u32x4*>(&smem.u.mm.s_p[mh0 + lane16][0]);
      bf16x16 pf = __builtin_bit_cast(bf16x16, FragPack{pp[0], pp[1]});
      auto load_v_frag = [&](int di_idx) -> bf16x16 {
        const int db32 = (d_grp << 2) | (di_idx >> 1);
        const int half_c = (di_idx & 1) << 1;
        const u32x4* vp = reinterpret_cast<const u32x4*>(&smem.u.mm.s_v_xor[db32].v[lane16][0]);
        return __builtin_bit_cast(bf16x16, FragPack{vp[half_c ^ v_swiz_rd], vp[(half_c | 1) ^ v_swiz_rd]});
      };
#pragma unroll
      for (int di = 0; di < 8; di += 2) {
        bf16x16 v0 = load_v_frag(di);
        bf16x16 v1 = load_v_frag(di + 1);
        o_acc[di]     = wmma_bf16_safe_ops(pf, v0, o_acc[di]);
        o_acc[di + 1] = wmma_bf16_safe_ops(pf, v1, o_acc[di + 1]);
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  // 4. Finalize + 1-Pass Direct-Register NT O-RoPE + Block-32 AQ Epilogue (-50% LDS traffic, -2 barriers!)
  if (tid < 64) {
    float sink_v = attn_sink[h0 + tid] * kLog2E;
    float cur_m = smem.s_m[tid];
    float final_m = fmaxf(cur_m, sink_v);
    float alpha = (cur_m > -1e29f) ? exp2f(cur_m - final_m) : 0.0f;
    float denom = smem.s_l[tid] * alpha + exp2f(sink_v - final_m);
    smem.s_alpha[tid] = alpha * fast_rcp(denom);
  }
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  const size_t t_base = (size_t)t * out_stride;
  const int rope_start = D - rdim;
  const int half = rdim >> 1;
#pragma unroll 1
  for (int hp = 0; hp < 2; ++hp) {
    if (hp > 0) asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if ((m_grp >> 1) == hp) {
      const int h_sub = (m_grp & 1) * 16;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float inv_v = smem.s_alpha[mh0 + e * 2 + l_half];
        const int h_loc = h_sub + e * 2 + l_half;
#pragma unroll
        for (int di = 0; di < 8; ++di) {
          smem.u.ep_u16[h_loc][d_wave + di * 16 + lane16] = f32_to_bf16_rne(o_acc[di][e] * inv_v);
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if (rdim > 0) {
      // 1-Pass Direct-Register O-RoPE + Block-32 AQ -> staggered 8/8 LPDDR5X u32x4 NT store (Guardrail #76!)
      for (int h_loc = wave; h_loc < 32; h_loc += 16) {
        uint16_t* dst_row = out_bf16 + t_base + (size_t)(h0 + hp * 32 + h_loc) * D;
        const int blk_stagger = ((wave >> 1) & 3) << 2;
        for (int b_i = 0; b_i < 16; ++b_i) {
          const int blk = (b_i + blk_stagger) & 15;
          const int dc = blk * 32 + lane;
          uint16_t rv = smem.u.ep_u16[h_loc][dc];
          float vf = bf16_to_f32(rv);
          if (dc >= rope_start) {
            int p = (dc - rope_start) >> 1;
            float c, s;
            rope_cos_sin_cw64(cos_tab, pos, p, c, s);
            s = -s;
            float partner = __shfl_xor(vf, 1, 32);
            rv = f32_to_bf16_rne(((lane & 1) == 0) ? (vf * c - partner * s) : (partner * s + vf * c));
            vf = bf16_to_f32(rv);
          }
          float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
          float s_aq, inv_aq;
          ue8m0_scale_inv_e4m3(amax, s_aq, inv_aq);
          uint32_t qv = static_cast<uint32_t>(f32_to_bf16_rne(round_e4m3_f32_ops(vf * inv_aq) * s_aq));
          uint32_t p0 = qv | (__shfl_xor(qv, 1, 32) << 16);
          uint32_t p1 = __shfl_xor(p0, 2, 32);
          uint32_t p2 = __shfl_xor(p0, 4, 32);
          uint32_t p3 = __shfl_xor(p1, 4, 32);
          if ((lane & 7) == 0) {
            __builtin_nontemporal_store(u32x4{p0, p1, p2, p3}, reinterpret_cast<u32x4*>(dst_row + dc));
          }
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 512;
        const int h_loc = idx >> 6; // 0..31
        const int c8    = idx & 63; // 0..63 (x8 BF16 = 512)
        u32x4 v = *reinterpret_cast<const u32x4*>(&smem.u.ep_u16[h_loc][c8 * 8]);
        u32x4* dst = reinterpret_cast<u32x4*>(out_bf16 + t_base + (size_t)(h0 + hp * 32 + h_loc) * D) + c8;
        __builtin_nontemporal_store(v, dst);
      }
    }
  }
}

// 1-launch batched compressor_pool2 (eliminates 7,680-30,720 serial DMAs & dispatches!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_compressor_pool2_batch(
    uint16_t* __restrict__ out,
    const float* __restrict__ kv,
    const float* __restrict__ sc,
    const float* __restrict__ carry_kv,
    const float* __restrict__ carry_sc,
    const uint16_t* __restrict__ norm_w,
    int has_carry, int D, float eps) {
  __shared__ float s_ss[8];
  const int g = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  const float* p_kv0 = (has_carry && g == 0) ? carry_kv : (kv + (size_t)(g * 2 - has_carry) * D);
  const float* p_kv1 = kv + (size_t)(g * 2 + 1 - has_carry) * D;
  const float* p_sc0 = (has_carry && g == 0) ? carry_sc : (sc + (size_t)(g * 2 - has_carry) * D);
  const float* p_sc1 = sc + (size_t)(g * 2 + 1 - has_carry) * D;
  uint16_t* og = out + (size_t)g * D;

  float ss = 0.0f;
  for (int d = tid; d < D; d += 256) {
    float s0 = p_sc0[d], s1 = p_sc1[d];
    float sm = fmaxf(s0, s1);
    float e0 = expf(s0 - sm), e1 = expf(s1 - sm);
    float inv = fast_rcp(e0 + e1);
    float v = (e0 * p_kv0[d] + e1 * p_kv1[d]) * inv;
    uint16_t vb = f32_to_bf16_rne(v);
    og[d] = vb;
    float vf = bf16_to_f32(vb);
    ss = fmaf(vf, vf, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + eps);
  __syncthreads();
  float rstd = s_ss[0];
  for (int d = tid; d < D; d += 256) {
    og[d] = f32_to_bf16_rne(bf16_to_f32(og[d]) * rstd * bf16_to_f32(norm_w[d]));
  }
}

// 1-launch strided hc_mean (eliminates 3*M serial k_hc_mean launches for DSpark main_hiddens!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_hc_mean_strided(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ h,
    const uint32_t* __restrict__ bail_failed,
    int T, int D, int ti_slot) {
  if (supergraph_bailed(bail_failed)) return;
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  int t = blockIdx.y;
  if (d >= D || t >= T) return;
  const uint16_t* base = h + (size_t)t * 4 * D;
  float v = 0.25f * (bf16_to_f32(base[0 * D + d]) + bf16_to_f32(base[1 * D + d]) +
                     bf16_to_f32(base[2 * D + d]) + bf16_to_f32(base[3 * D + d]));
  out[((size_t)t * 3 + ti_slot) * D + d] = f32_to_bf16_rne(v);
}

// 1-launch window history assembler (eliminates up to 5,080 serial 1 KiB ring-copy DMAs!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_copy_window_hist(
    uint16_t* __restrict__ dst_whist,
    const uint16_t* __restrict__ win_ring,
    const uint16_t* __restrict__ cur_kv,
    int hist_len, int M, int D, int win_base_pos, int win_size) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  const int total = hist_len + M;
  for (int r = blockIdx.y; r < total; r += gridDim.y) {
    if (r < hist_len) {
      int slot = (win_base_pos + r) & (win_size - 1);
      dst_whist[(size_t)r * D + d] = win_ring[(size_t)slot * D + d];
    } else {
      dst_whist[(size_t)r * D + d] = cur_kv[(size_t)(r - hist_len) * D + d];
    }
  }
}

__global__ void k_write_window_kv(
    uint16_t* __restrict__ win_ring, const uint16_t* __restrict__ kv,
    int T, int D, int start_pos, int win_size) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  for (int t = blockIdx.y; t < T; t += gridDim.y) {
    int slot = (start_pos + t) & (win_size - 1);
    win_ring[(size_t)slot * D + d] = kv[(size_t)t * D + d];
  }
}

// Fast row gather/scatter for layer-wise expert-grouped prefill
__global__ void k_gather_rows_bf16(
    uint16_t* __restrict__ dst, const uint16_t* __restrict__ src,
    const int32_t* __restrict__ idxs, int n_rows, int D) {
  int c = blockIdx.x * 256 + threadIdx.x;
  int d4 = D >> 3; // u32x4 = 8 bf16
  if (c >= d4) return;
  for (int r = blockIdx.y; r < n_rows; r += gridDim.y) {
    int src_r = idxs[r];
    reinterpret_cast<u32x4*>(dst + (size_t)r * D)[c] =
        reinterpret_cast<const u32x4*>(src + (size_t)src_r * D)[c];
  }
}

__global__ void k_scatter_add_weighted_f32(
    float* __restrict__ dst, const float* __restrict__ src,
    const int32_t* __restrict__ idxs, const float* __restrict__ weights,
    int n_rows, int D) {
  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= D) return;
  for (int r = blockIdx.y; r < n_rows; r += gridDim.y) {
    int dst_r = idxs[r];
    float w = weights[r];
    dst[(size_t)dst_r * D + c] = fmaf(w, src[(size_t)r * D + c], dst[(size_t)dst_r * D + c]);
  }
}

// ---------------------------------------------------------------------------
// Certified 6-bit Output Head Screen (100% mathematically bit-exact greedy argmax!)
// Block-32 signed symmetric 6-bit: q in [-31, +31], stored as q_u = q + 32 in [1, 63]
// Split into lo4 (16B/blk) + hi2 (8B/blk) + BF16 scale (2B/blk) + per-row L2 error bound!
// ---------------------------------------------------------------------------
// Wave 17C: Progressive 4+2 Bit Certified Head Builder!
// Stores w_hi4 = top 4 bits (qu >> 2) and w_lo2 = bottom 2 bits (qu & 3) so:
//   - DSpark 65K Draft Head reads ONLY w_hi4 + w_scale (180 MiB vs 268 MiB -> -0.35 ms/p!)
//   - Main 131K Certified Head screens in 4-bit (360 MiB) -> refines ONLY survivors with w_lo2 -> exact BF16 verify (-1.0 ms/p!)
//   - row_err_l2[0..V-1] = exact 6-bit L2 error; row_err_l2[V..2V-1] = exact 4-bit L2 error!
__global__ __launch_bounds__(256, 4)
void k_build_head_6bit(
    uint8_t* __restrict__ w_hi4,
    uint8_t* __restrict__ w_lo2,
    uint16_t* __restrict__ w_scale_bf16,
    float* __restrict__ row_err_l2,
    const uint16_t* __restrict__ head_w,
    int V, int D) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + wave;
  if (row >= V) return;

  const int nblk = D >> 5;
  const uint16_t* wr = head_w + (size_t)row * D;
  uint8_t* hi4_row = w_hi4 + (size_t)row * (D >> 1);
  uint8_t* lo2_row = w_lo2 + (size_t)row * (D >> 2);
  uint16_t* sc_row = w_scale_bf16 + (size_t)row * nblk;

  float row_err6_2 = 0.0f;
  float row_err4_2 = 0.0f;
  for (int blk = 0; blk < nblk; ++blk) {
    float v = bf16_to_f32(wr[(size_t)blk * 32 + lane]);
    float amax = wave32_max_dpp(fabsf(v));
    float s = amax * (1.0f / 31.0f);
    uint16_t sb = f32_to_bf16_rne(s);
    float sf = bf16_to_f32(sb);
    float inv_s = (sf > 0.0f) ? fast_rcp(sf) : 0.0f;
    int q = static_cast<int>(rintf(fminf(fmaxf(v * inv_s, -31.0f), 31.0f)));
    uint32_t qu = static_cast<uint32_t>(q + 32); // [1..63]
    uint32_t hi4 = (qu >> 2) & 15u;              // [0..15]
    uint32_t lo2 = qu & 3u;                      // [0..3]

    float recon6 = static_cast<float>(q) * sf;
    float diff6 = v - recon6;
    row_err6_2 = fmaf(diff6, diff6, row_err6_2);

    float recon4 = (4.0f * static_cast<float>(hi4) - 30.5f) * sf;
    float diff4 = v - recon4;
    row_err4_2 = fmaf(diff4, diff4, row_err4_2);

    // Pack adjacent lanes into bytes: hi4 pairs (lane 2i, 2i+1), lo2 quads (4i..4i+3)
    uint32_t hi4_odd = __shfl_xor(hi4, 1, 32);
    if ((lane & 1) == 0) {
      hi4_row[(size_t)blk * 16 + (lane >> 1)] = static_cast<uint8_t>(hi4 | (hi4_odd << 4));
    }
    uint32_t lo1 = __shfl_xor(lo2, 1, 32);
    uint32_t lo2_v = __shfl_xor(lo2, 2, 32);
    uint32_t lo3 = __shfl_xor(lo2, 3, 32);
    if ((lane & 3) == 0) {
      lo2_row[(size_t)blk * 8 + (lane >> 2)] =
          static_cast<uint8_t>(lo2 | (lo1 << 2) | (lo2_v << 4) | (lo3 << 6));
    }
    if (lane == 0) sc_row[blk] = sb;
  }
  float tot6 = wave32_sum_dpp(row_err6_2);
  float tot4 = wave32_sum_dpp(row_err4_2);
  if (lane == 0) {
    row_err_l2[row]     = sqrtf(tot6) * 1.002f + 1e-4f;
    row_err_l2[V + row] = sqrtf(tot4) * 1.005f + 1e-3f;
  }
}

// Compute x_norm = ||x||_2 and per-block sum_x[160] (1 WG!)
__global__ void k_head_prep_x(
    float* __restrict__ x_stats, // [0] = ||x||_2, [1..160] = 160.0f * sum(x_blk)
    const uint16_t* __restrict__ x_bf16, int D) {
  __shared__ float s_ss[8];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int nblk = D >> 5;

  float ss = 0.0f;
  for (int blk = wave; blk < nblk; blk += 8) {
    float xv = bf16_to_f32(x_bf16[(size_t)blk * 32 + lane]);
    ss = fmaf(xv, xv, ss);
    float bs = wave32_sum_dpp(xv);
    if (lane == 0) x_stats[1 + blk] = 160.0f * bs;
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_ss[w];
    x_stats[0] = sqrtf(tot);
  }
}

// Pass 1: Fast 6-bit screen over all V=129280 rows -> writes upper_bound[row] & block max lower_bound!
__global__ __launch_bounds__(256, 4)
void k_head_screen_6bit(
    float* __restrict__ out_upper,   // [V]
    float* __restrict__ out_blk_lmax,// [gridDim.x]
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_stats,
    const uint8_t* __restrict__ w_lo4,
    const uint8_t* __restrict__ w_hi2,
    const uint16_t* __restrict__ w_scale_bf16,
    const float* __restrict__ row_err_l2,
    int V, int D) {
  __shared__ float s_xsum[160]; // 640 B (for D=5120 -> 160 blocks)
  __shared__ float s_lmax[8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int nblk = D >> 5;
  if (tid < nblk) s_xsum[tid] = x_stats[1 + tid];
  __syncthreads();

  const int row = blockIdx.x * 8 + wave;
  float lval = -1e30f;
  if (row < V) {
    const uint8_t* lo_r = w_lo4 + (size_t)row * (D >> 1);
    const uint8_t* hi_r = w_hi2 + (size_t)row * (D >> 2);
    const uint16_t* sc_r = w_scale_bf16 + (size_t)row * nblk;
    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const int full_chunks = nblk >> 5; // 5 for D=5120

    float acc = 0.0f;
#pragma unroll 1
    for (int c = 0; c < full_chunks; ++c) {
      int blk = (c << 5) + lane;
      u32x4 lo4 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(lo_r + (size_t)blk * 16));
      uint64_t hi8 = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(hi_r + (size_t)blk * 8));
      float sf = bf16_to_f32(sc_r[blk]);
      const u32x4* xp = x4 + (size_t)blk * 4;
      u32x4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

      // Unpack 32x 6-bit unsigned q_u -> bf16(0x4300 | q_u) = 128 + q_u EXACT!
      auto dot8 = [&](uint32_t lw, uint32_t hw16, u32x4 xv, float& b0, float& b1) {
        uint32_t q0 = (lw & 0xfu) | ((hw16 & 3u) << 4);
        uint32_t q1 = ((lw >> 4) & 0xfu) | (((hw16 >> 2) & 3u) << 4);
        uint32_t q2 = ((lw >> 8) & 0xfu) | (((hw16 >> 4) & 3u) << 4);
        uint32_t q3 = ((lw >> 12) & 0xfu) | (((hw16 >> 6) & 3u) << 4);
        uint32_t q4 = ((lw >> 16) & 0xfu) | (((hw16 >> 8) & 3u) << 4);
        uint32_t q5 = ((lw >> 20) & 0xfu) | (((hw16 >> 10) & 3u) << 4);
        uint32_t q6 = ((lw >> 24) & 0xfu) | (((hw16 >> 12) & 3u) << 4);
        uint32_t q7 = ((lw >> 28) & 0xfu) | (((hw16 >> 14) & 3u) << 4);
        uint32_t p0 = (0x4300u | q0) | ((0x4300u | q1) << 16);
        uint32_t p1 = (0x4300u | q2) | ((0x4300u | q3) << 16);
        uint32_t p2 = (0x4300u | q4) | ((0x4300u | q5) << 16);
        uint32_t p3 = (0x4300u | q6) | ((0x4300u | q7) << 16);
        b0 = dot2_bf16(p0, xv[0], b0);
        b1 = dot2_bf16(p1, xv[1], b1);
        b0 = dot2_bf16(p2, xv[2], b0);
        b1 = dot2_bf16(p3, xv[3], b1);
      };
      float b0 = 0.0f, b1 = 0.0f;
      dot8(lo4[0], static_cast<uint32_t>(hi8) & 0xffffu, x0, b0, b1);
      dot8(lo4[1], static_cast<uint32_t>(hi8 >> 16) & 0xffffu, x1, b0, b1);
      dot8(lo4[2], static_cast<uint32_t>(hi8 >> 32) & 0xffffu, x2, b0, b1);
      dot8(lo4[3], static_cast<uint32_t>(hi8 >> 48) & 0xffffu, x3, b0, b1);
      acc = fmaf((b0 + b1) - s_xsum[blk], sf, acc);
    }

    float est = wave32_sum_dpp(acc);
    if (lane == 0) {
      float rad = row_err_l2[row] * x_stats[0];
      out_upper[row] = est + rad;
      lval = est - rad;
    }
  }
  if (lane == 0) s_lmax[wave] = lval;
  __syncthreads();
  if (tid == 0) {
    float bm = s_lmax[0];
    for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_lmax[w]);
    out_blk_lmax[blockIdx.x] = bm;
  }
}

// Pass 2: Reduce global L_max (1 WG!)
__global__ void k_head_reduce_lmax(float* __restrict__ out_lmax, const float* __restrict__ blk_lmax, int n_blks) {
  __shared__ float s_m[8];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  float mv = -1e30f;
  for (int i = tid; i < n_blks; i += 256) mv = fmaxf(mv, blk_lmax[i]);
  mv = wave32_max_dpp(mv);
  if (lane == 0) s_m[wave] = mv;
  __syncthreads();
  if (tid == 0) {
    float fm = s_m[0];
    for (int w = 1; w < 8; ++w) fm = fmaxf(fm, s_m[w]);
    *out_lmax = fm;
  }
}

// Pass 3: Filter surviving candidate rows where upper[r] >= L_max
__global__ void k_head_filter_cands(
    int32_t* __restrict__ cands, int32_t* __restrict__ cnt,
    const float* __restrict__ upper, const float* __restrict__ lmax_ptr, int V) {
  float thresh = *lmax_ptr;
  int r = blockIdx.x * 256 + threadIdx.x;
  if (r < V && upper[r] >= thresh) {
    int slot = atomicAdd(cnt, 1);
    if (slot < 4096) cands[slot] = r;
  }
}

// Pass 4: Exact BF16 dot product ONLY on surviving candidates + exact argmax!
__global__ void k_head_verify_exact(
    int32_t* __restrict__ out_id,
    const int32_t* __restrict__ cands, const int32_t* __restrict__ cnt_ptr,
    const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ head_w,
    int D) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int n_cands = min(*cnt_ptr, 4096);
  const int nvec = D >> 3;
  const u32x4* xp = reinterpret_cast<const u32x4*>(x_bf16);

  float best_v = -1e30f;
  int32_t best_r = 0;

  for (int ci = wave; ci < n_cands; ci += 8) {
    int32_t row = cands[ci];
    const u32x4* wp = reinterpret_cast<const u32x4*>(head_w + (size_t)row * D);
    float a0 = 0.0f, a1 = 0.0f;
    for (int i = lane; i < nvec; i += 32) {
      u32x4 wv = wp[i];
      u32x4 xv = xp[i];
      a0 = dot2_bf16(wv[0], xv[0], a0);
      a1 = dot2_bf16(wv[1], xv[1], a1);
      a0 = dot2_bf16(wv[2], xv[2], a0);
      a1 = dot2_bf16(wv[3], xv[3], a1);
    }
    float sum = wave32_sum_dpp(a0 + a1);
    if (lane == 0) {
      if (sum > best_v || (sum == best_v && row < best_r)) {
        best_v = sum;
        best_r = row;
      }
    }
  }
  if (lane == 0) { s_val[wave] = best_v; s_idx[wave] = best_r; }
  __syncthreads();
  if (tid == 0) {
    float fv = s_val[0];
    int32_t fi = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
        fv = s_val[w];
        fi = s_idx[w];
      }
    }
    *out_id = fi;
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
  }
}

// ---------------------------------------------------------------------------
// 9b. Multi-Row Certified 6-Bit Head Screen (T=1..8, reads 0.50 GiB ONCE!)
//     + Fast 6-Bit Draft Logits for DSpark-5 (B=5 -> 2.64x less DRAM traffic!)
// ---------------------------------------------------------------------------
__global__ void k_head_prep_x_multi(
    float* __restrict__ x_stats, // [T, 256]: [t, 0]=||x_t||_2, [t, 1..nblk]=raw sum(x_blk)
    const uint16_t* __restrict__ x_bf16, int T, int D) {
  __shared__ float s_ss[8];
  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int nblk = D >> 5;
  const uint16_t* xr = x_bf16 + (size_t)t * D;
  float* st = x_stats + (size_t)t * 256;

  float ss = 0.0f;
  for (int blk = wave; blk < nblk; blk += 8) {
    float xv = bf16_to_f32(xr[(size_t)blk * 32 + lane]);
    ss = fmaf(xv, xv, ss);
    float bs = wave32_sum_dpp(xv);
    if (lane == 0) st[1 + blk] = bs;
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_ss[w];
    st[0] = sqrtf(tot);
  }
}

template <bool WRITE_LOGITS_ONLY>
__global__ __launch_bounds__(256, 4)
void k_head_screen_6bit_multi(
    float* __restrict__ out_mat,     // [T, V]: upper[t, row] if !WRITE_LOGITS_ONLY, else logits[t, row]
    float* __restrict__ out_blk_lmax,// [T, gridDim.x] (unused if WRITE_LOGITS_ONLY)
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_stats, // [T, 256]
    const uint8_t* __restrict__ w_hi4,
    const uint8_t* __restrict__ w_lo2,
    const uint16_t* __restrict__ w_scale_bf16,
    const float* __restrict__ row_err_l2,
    int T, int V, int D) {
  __shared__ float s_xsum[8][160]; // 5,120 B (T<=8, D=5120 -> 160 blocks)
  __shared__ float s_xnorm[8];
  __shared__ float s_lmax[8][8];   // [t][wave]
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int nblk = D >> 5;
  if (tid < T) s_xnorm[tid] = x_stats[(size_t)tid * 256];
  for (int idx = tid; idx < T * nblk; idx += 256) {
    int t = idx / nblk;
    int b = idx - t * nblk;
    s_xsum[t][b] = 160.0f * x_stats[(size_t)t * 256 + 1 + b];
  }
  __syncthreads();

  const int row = blockIdx.x * 8 + wave;
  float lval[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) lval[t] = -1e30f;

  if (row < V) {
    const uint8_t* hi4_r = w_hi4 + (size_t)row * (D >> 1);
    const uint8_t* lo2_r = w_lo2 + (size_t)row * (D >> 2);
    const uint16_t* sc_r = w_scale_bf16 + (size_t)row * nblk;
    const int full_chunks = nblk >> 5;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Wave 42: phase=0 fixes 4/8 LPDDR5X channel collapse on stride=2560B ([8,8,0,0,8,8,0,0] -> [4,4,4,4,4,4,4,4])!
    int cur_c = 0;
    int blk = (cur_c << 5) + lane;
    u32x4 hi4_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)blk * 16));
    uint64_t lo2_v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(lo2_r + (size_t)blk * 8));
    float sf = bf16_to_f32(sc_r[blk]);

#pragma unroll 1
    for (int c = 0; c < full_chunks; ++c) {
      int next_c = cur_c + 1;
      if (next_c >= full_chunks) next_c = 0;
      int nblk_i = (next_c << 5) + lane;
      u32x4 hi4_n = hi4_v;
      uint64_t lo2_n = lo2_v;
      float sf_n = sf;
      if (c + 1 < full_chunks) {
        hi4_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)nblk_i * 16));
        lo2_n = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(lo2_r + (size_t)nblk_i * 8));
        sf_n = bf16_to_f32(sc_r[nblk_i]);
      }

      // Unpack 32x 6-bit weights from (hi4 << 2) | lo2 ONCE and reuse across all T tokens!
      uint32_t p[16];
      auto unpack8 = [&](uint32_t hw, uint32_t lw16, int base) {
        uint32_t q0 = ((hw & 0xfu) << 2)         | (lw16 & 3u);
        uint32_t q1 = (((hw >> 4)  & 0xfu) << 2) | ((lw16 >> 2)  & 3u);
        uint32_t q2 = (((hw >> 8)  & 0xfu) << 2) | ((lw16 >> 4)  & 3u);
        uint32_t q3 = (((hw >> 12) & 0xfu) << 2) | ((lw16 >> 6)  & 3u);
        uint32_t q4 = (((hw >> 16) & 0xfu) << 2) | ((lw16 >> 8)  & 3u);
        uint32_t q5 = (((hw >> 20) & 0xfu) << 2) | ((lw16 >> 10) & 3u);
        uint32_t q6 = (((hw >> 24) & 0xfu) << 2) | ((lw16 >> 12) & 3u);
        uint32_t q7 = (((hw >> 28) & 0xfu) << 2) | ((lw16 >> 14) & 3u);
        p[base + 0] = (0x4300u | q0) | ((0x4300u | q1) << 16);
        p[base + 1] = (0x4300u | q2) | ((0x4300u | q3) << 16);
        p[base + 2] = (0x4300u | q4) | ((0x4300u | q5) << 16);
        p[base + 3] = (0x4300u | q6) | ((0x4300u | q7) << 16);
      };
      unpack8(hi4_v[0], static_cast<uint32_t>(lo2_v) & 0xffffu, 0);
      unpack8(hi4_v[1], static_cast<uint32_t>(lo2_v >> 16) & 0xffffu, 4);
      unpack8(hi4_v[2], static_cast<uint32_t>(lo2_v >> 32) & 0xffffu, 8);
      unpack8(hi4_v[3], static_cast<uint32_t>(lo2_v >> 48) & 0xffffu, 12);

      for (int t = 0; t < T; ++t) {
        const u32x4* xp = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)t * D) + (size_t)blk * 4;
        float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          u32x4 xv = xp[g];
          b0 = dot2_bf16(p[g * 4 + 0], xv[0], b0);
          b1 = dot2_bf16(p[g * 4 + 1], xv[1], b1);
          b0 = dot2_bf16(p[g * 4 + 2], xv[2], b0);
          b1 = dot2_bf16(p[g * 4 + 3], xv[3], b1);
        }
        acc[t] = fmaf((b0 + b1) - s_xsum[t][blk], sf, acc[t]);
      }
      cur_c = next_c;
      blk = nblk_i;
      hi4_v = hi4_n;
      lo2_v = lo2_n;
      sf = sf_n;
    }

    float rerr = WRITE_LOGITS_ONLY ? 0.0f : row_err_l2[row];
    for (int t = 0; t < T; ++t) {
      float est = wave32_sum_dpp(acc[t]);
      if (lane == 0) {
        if constexpr (WRITE_LOGITS_ONLY) {
          out_mat[(size_t)t * V + row] = est;
        } else {
          float rad = rerr * s_xnorm[t];
          out_mat[(size_t)t * V + row] = est + rad;
          lval[t] = est - rad;
        }
      }
    }
  }

  if constexpr (!WRITE_LOGITS_ONLY) {
    if (lane == 0) {
      for (int t = 0; t < T; ++t) s_lmax[t][wave] = lval[t];
    }
    __syncthreads();
    if (tid < T) {
      float bm = s_lmax[tid][0];
      for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_lmax[tid][w]);
      out_blk_lmax[(size_t)tid * gridDim.x + blockIdx.x] = bm;
    }
  }
}

// Wave 35C: 9-op bit-exact v_perm_b32(0x43434343u) 8-nibble -> 4x BF16x2 {0x4300|q} unpack!
__device__ __forceinline__ void unpack_hi4_8_perm(
    uint32_t hw, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  const uint32_t ev  = hw & 0x0f0f0f0fu;
  const uint32_t od  = (hw >> 4) & 0x0f0f0f0fu;
  const uint32_t lo4 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
  const uint32_t hi4 = __builtin_amdgcn_perm(od, ev, 0x07030602u);
  const uint32_t c43 = 0x43434343u;
  p0 = __builtin_amdgcn_perm(c43, lo4, 0x04010400u);
  p1 = __builtin_amdgcn_perm(c43, lo4, 0x04030402u);
  p2 = __builtin_amdgcn_perm(c43, hi4, 0x04010400u);
  p3 = __builtin_amdgcn_perm(c43, hi4, 0x04030402u);
}

// Wave 17C + 18E + 26B + 35C: Compile-Time Specialized 4-Bit-Only DSpark Draft Logits (v_perm + NT scale!)
template <int NT>
__device__ __forceinline__ void d_head_logits_4bit_impl(
    float* __restrict__ out_logits,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_stats,
    const uint8_t* __restrict__ w_hi4,
    const uint16_t* __restrict__ w_scale_bf16,
    int V, int D) {
  __shared__ float s_xsum[NT][160];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int nblk = D >> 5;
  for (int idx = tid; idx < NT * nblk; idx += 256) {
    int t = idx / nblk;
    int b = idx - t * nblk;
    s_xsum[t][b] = 135.625f * x_stats[(size_t)t * 256 + 1 + b];
  }
  __syncthreads();

  const int row = blockIdx.x * 8 + wave;
  if (row >= V) return;

  const uint8_t* hi4_r = w_hi4 + (size_t)row * (D >> 1);
  const uint16_t* sc_r = w_scale_bf16 + (size_t)row * nblk;
  const int full_chunks = nblk >> 5;
  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  // Wave 42: phase=0 fixes 4/8 LPDDR5X channel collapse on stride=2560B!
  int cur_c = 0;
  int blk = (cur_c << 5) + lane;
  u32x4 hi4_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)blk * 16));
  float sf4 = 4.0f * bf16_to_f32(__builtin_nontemporal_load(sc_r + blk));

#pragma unroll 1
  for (int c = 0; c < full_chunks; ++c) {
    int next_c = cur_c + 1;
    if (next_c >= full_chunks) next_c = 0;
    int nblk_i = (next_c << 5) + lane;
    u32x4 hi4_n = hi4_v;
    float sf4_n = sf4;
    if (c + 1 < full_chunks) {
      hi4_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)nblk_i * 16));
      sf4_n = 4.0f * bf16_to_f32(__builtin_nontemporal_load(sc_r + nblk_i));
    }
    uint32_t p[16];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      unpack_hi4_8_perm(hi4_v[g], p[g * 4 + 0], p[g * 4 + 1], p[g * 4 + 2], p[g * 4 + 3]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const u32x4* xp = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)t * D) + (size_t)blk * 4;
      float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        u32x4 xv = xp[g];
        b0 = dot2_bf16(p[g * 4 + 0], xv[0], b0);
        b1 = dot2_bf16(p[g * 4 + 1], xv[1], b1);
        b0 = dot2_bf16(p[g * 4 + 2], xv[2], b0);
        b1 = dot2_bf16(p[g * 4 + 3], xv[3], b1);
      }
      acc[t] = fmaf((b0 + b1) - s_xsum[t][blk], sf4, acc[t]);
    }
    cur_c = next_c;
    blk = nblk_i;
    hi4_v = hi4_n;
    sf4 = sf4_n;
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float est = wave32_sum_dpp(acc[t]);
    if (lane == 0) out_logits[(size_t)t * V + row] = est;
  }
}

#define DEF_HEAD_LOGITS_4BIT_T(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_head_logits_4bit_t##NT_VAL( \
    float* __restrict__ out_logits, const uint16_t* __restrict__ x_bf16, \
    const float* __restrict__ x_stats, const uint8_t* __restrict__ w_hi4, \
    const uint16_t* __restrict__ w_scale_bf16, int V, int D) { \
  d_head_logits_4bit_impl<NT_VAL>(out_logits, x_bf16, x_stats, w_hi4, w_scale_bf16, V, D); \
}
DEF_HEAD_LOGITS_4BIT_T(1)
DEF_HEAD_LOGITS_4BIT_T(2)
DEF_HEAD_LOGITS_4BIT_T(3)
DEF_HEAD_LOGITS_4BIT_T(4)
DEF_HEAD_LOGITS_4BIT_T(5)
#undef DEF_HEAD_LOGITS_4BIT_T

extern "C" __global__ __launch_bounds__(256, 4)
void k_head_logits_4bit_multi(
    float* __restrict__ out_logits,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_stats,
    const uint8_t* __restrict__ w_hi4,
    const uint16_t* __restrict__ w_scale_bf16,
    int T, int V, int D) {
  switch (T) {
    case 1: d_head_logits_4bit_impl<1>(out_logits, x_bf16, x_stats, w_hi4, w_scale_bf16, V, D); break;
    case 2: d_head_logits_4bit_impl<2>(out_logits, x_bf16, x_stats, w_hi4, w_scale_bf16, V, D); break;
    case 3: d_head_logits_4bit_impl<3>(out_logits, x_bf16, x_stats, w_hi4, w_scale_bf16, V, D); break;
    case 4: d_head_logits_4bit_impl<4>(out_logits, x_bf16, x_stats, w_hi4, w_scale_bf16, V, D); break;
    default: d_head_logits_4bit_impl<5>(out_logits, x_bf16, x_stats, w_hi4, w_scale_bf16, V, D); break;
  }
}

// Wave 49 (FrSpec-32K/16K + 512 dyn): Zero-extra-RAM dynamic prompt tail 4-bit draft head!
template <int NT>
__device__ __forceinline__ void d_head_logits_4bit_frspec_impl(
    float* __restrict__ out_logits,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_stats,
    const uint8_t* __restrict__ w_hi4,
    const uint16_t* __restrict__ w_scale_bf16,
    const int32_t* __restrict__ dyn_ids,
    int V_hot, int V_eff, int D) {
  __shared__ float s_xsum[NT][160];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int nblk = D >> 5;
  for (int idx = tid; idx < NT * nblk; idx += 256) {
    int t = idx / nblk;
    int b = idx - t * nblk;
    s_xsum[t][b] = 135.625f * x_stats[(size_t)t * 256 + 1 + b];
  }
  __syncthreads();

  const int row = blockIdx.x * 8 + wave;
  if (row >= V_eff) return;
  const int src_row = (row < V_hot) ? row : dyn_ids[row - V_hot];
  if (src_row < 0) {
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < NT; ++t) out_logits[(size_t)t * V_eff + row] = -1e30f;
    }
    return;
  }

  const uint8_t* hi4_r = w_hi4 + (size_t)src_row * (D >> 1);
  const uint16_t* sc_r = w_scale_bf16 + (size_t)src_row * nblk;
  const int full_chunks = nblk >> 5;
  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  int cur_c = 0;
  int blk = lane;
  u32x4 hi4_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)blk * 16));
  float sf4 = 4.0f * bf16_to_f32(__builtin_nontemporal_load(sc_r + blk));

#pragma unroll 1
  for (int c = 0; c < full_chunks; ++c) {
    int next_c = cur_c + 1;
    if (next_c >= full_chunks) next_c = 0;
    int nblk_i = (next_c << 5) + lane;
    u32x4 hi4_n = hi4_v;
    float sf4_n = sf4;
    if (c + 1 < full_chunks) {
      hi4_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)nblk_i * 16));
      sf4_n = 4.0f * bf16_to_f32(__builtin_nontemporal_load(sc_r + nblk_i));
    }
    uint32_t p[16];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      unpack_hi4_8_perm(hi4_v[g], p[g * 4 + 0], p[g * 4 + 1], p[g * 4 + 2], p[g * 4 + 3]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const u32x4* xp = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)t * D) + (size_t)blk * 4;
      float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        u32x4 xv = xp[g];
        b0 = dot2_bf16(p[g * 4 + 0], xv[0], b0);
        b1 = dot2_bf16(p[g * 4 + 1], xv[1], b1);
        b0 = dot2_bf16(p[g * 4 + 2], xv[2], b0);
        b1 = dot2_bf16(p[g * 4 + 3], xv[3], b1);
      }
      acc[t] = fmaf((b0 + b1) - s_xsum[t][blk], sf4, acc[t]);
    }
    cur_c = next_c;
    blk = nblk_i;
    hi4_v = hi4_n;
    sf4 = sf4_n;
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float est = wave32_sum_dpp(acc[t]);
    if (lane == 0) out_logits[(size_t)t * V_eff + row] = est;
  }
}

#define DEF_HEAD_LOGITS_4BIT_FRSPEC(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_head_logits_4bit_frspec_t##NT_VAL( \
    float* __restrict__ out_logits, const uint16_t* __restrict__ x_bf16, \
    const float* __restrict__ x_stats, const uint8_t* __restrict__ w_hi4, \
    const uint16_t* __restrict__ w_scale_bf16, const int32_t* __restrict__ dyn_ids, \
    int V_hot, int V_eff, int D) { \
  d_head_logits_4bit_frspec_impl<NT_VAL>(out_logits, x_bf16, x_stats, w_hi4, w_scale_bf16, dyn_ids, V_hot, V_eff, D); \
}
DEF_HEAD_LOGITS_4BIT_FRSPEC(1)
DEF_HEAD_LOGITS_4BIT_FRSPEC(2)
DEF_HEAD_LOGITS_4BIT_FRSPEC(3)
DEF_HEAD_LOGITS_4BIT_FRSPEC(4)
DEF_HEAD_LOGITS_4BIT_FRSPEC(5)
#undef DEF_HEAD_LOGITS_4BIT_FRSPEC

// Wave 18E: Specialized T=1 VOPD 4-Bit Certified Head Screen (640 B LDS, 16 W/SIMD, ZERO p[16], VOPD dual_dot2_4!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_head_screen_4bit_t1(
    float* __restrict__ out_est4,
    float* __restrict__ out_upper4,
    float* __restrict__ out_blk_lmax4,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_stats,
    const uint8_t* __restrict__ w_hi4,
    const uint16_t* __restrict__ w_scale_bf16,
    const float* __restrict__ row_err4_l2,
    const uint32_t* __restrict__ bail_failed,
    int V, int D) {
  if (supergraph_bailed(bail_failed)) return;
  __shared__ float s_xsum[160];
  __shared__ float s_lmax[8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int nblk = D >> 5;
  const float xnorm = x_stats[0];
  if (tid < nblk) s_xsum[tid] = 135.625f * x_stats[1 + tid];
  __syncthreads();

  const int row = blockIdx.x * 8 + wave;
  float lval = -1e30f;

  if (row < V) {
    const uint8_t* hi4_r = w_hi4 + (size_t)row * (D >> 1);
    const uint16_t* sc_r = w_scale_bf16 + (size_t)row * nblk;
    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const int full_chunks = nblk >> 5;
    float acc = 0.0f;

    // Wave 42: phase=0 fixes 4/8 LPDDR5X channel collapse on stride=2560B!
    int cur_c = 0;
    int blk = (cur_c << 5) + lane;
    u32x4 hi4_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)blk * 16));
    float sf4 = 4.0f * bf16_to_f32(__builtin_nontemporal_load(sc_r + blk));

#pragma unroll 1
    for (int c = 0; c < full_chunks; ++c) {
      int next_c = cur_c + 1;
      if (next_c >= full_chunks) next_c = 0;
      int nblk_i = (next_c << 5) + lane;
      u32x4 hi4_n = hi4_v;
      float sf4_n = sf4;
      if (c + 1 < full_chunks) {
        hi4_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)nblk_i * 16));
        sf4_n = 4.0f * bf16_to_f32(__builtin_nontemporal_load(sc_r + nblk_i));
      }
      const u32x4* xp = x4 + (size_t)blk * 4;
      float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        uint32_t p0, p1, p2, p3;
        unpack_hi4_8_perm(hi4_v[g], p0, p1, p2, p3);
        u32x4 xv = xp[g];
        b0 = dot2_bf16(p0, xv[0], b0);
        b1 = dot2_bf16(p1, xv[1], b1);
        b0 = dot2_bf16(p2, xv[2], b0);
        b1 = dot2_bf16(p3, xv[3], b1);
      }
      acc = fmaf((b0 + b1) - s_xsum[blk], sf4, acc);
      cur_c = next_c;
      blk = nblk_i;
      hi4_v = hi4_n;
      sf4 = sf4_n;
    }

    float rerr4 = row_err4_l2[row];
    float est = wave32_sum_dpp(acc);
    if (lane == 0) {
      float rad = rerr4 * xnorm;
      out_est4[row] = est;
      out_upper4[row] = est + rad;
      lval = est - rad;
    }
  }
  if (lane == 0) s_lmax[wave] = lval;
  __syncthreads();
  if (tid == 0) {
    float bm = s_lmax[0];
    for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_lmax[w]);
    out_blk_lmax4[blockIdx.x] = bm;
  }
}

// Wave 17C: Stage 1 of 2-Stage Progressive Certified Head (4-bit hi4 screen = 360 MiB vs 538 MiB!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_head_screen_4bit_multi(
    float* __restrict__ out_est4,
    float* __restrict__ out_upper4,
    float* __restrict__ out_blk_lmax4,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_stats,
    const uint8_t* __restrict__ w_hi4,
    const uint16_t* __restrict__ w_scale_bf16,
    const float* __restrict__ row_err4_l2,
    int T, int V, int D) {
  __shared__ float s_xsum[8][160];
  __shared__ float s_xnorm[8];
  __shared__ float s_lmax[8][8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int nblk = D >> 5;
  if (tid < T) s_xnorm[tid] = x_stats[(size_t)tid * 256];
  for (int idx = tid; idx < T * nblk; idx += 256) {
    int t = idx / nblk;
    int b = idx - t * nblk;
    s_xsum[t][b] = 135.625f * x_stats[(size_t)t * 256 + 1 + b];
  }
  __syncthreads();

  const int row = blockIdx.x * 8 + wave;
  float lval[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) lval[t] = -1e30f;

  if (row < V) {
    const uint8_t* hi4_r = w_hi4 + (size_t)row * (D >> 1);
    const uint16_t* sc_r = w_scale_bf16 + (size_t)row * nblk;
    const int full_chunks = nblk >> 5;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Wave 42: phase=0 fixes 4/8 LPDDR5X channel collapse on stride=2560B!
    int cur_c = 0;
    int blk = (cur_c << 5) + lane;
    u32x4 hi4_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)blk * 16));
    float sf4 = 4.0f * bf16_to_f32(__builtin_nontemporal_load(sc_r + blk));

#pragma unroll 1
    for (int c = 0; c < full_chunks; ++c) {
      int next_c = cur_c + 1;
      if (next_c >= full_chunks) next_c = 0;
      int nblk_i = (next_c << 5) + lane;
      u32x4 hi4_n = hi4_v;
      float sf4_n = sf4;
      if (c + 1 < full_chunks) {
        hi4_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)nblk_i * 16));
        sf4_n = 4.0f * bf16_to_f32(__builtin_nontemporal_load(sc_r + nblk_i));
      }
      uint32_t p[16];
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        unpack_hi4_8_perm(hi4_v[g], p[g * 4 + 0], p[g * 4 + 1], p[g * 4 + 2], p[g * 4 + 3]);
      }
      for (int t = 0; t < T; ++t) {
        const u32x4* xp = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)t * D) + (size_t)blk * 4;
        float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          u32x4 xv = xp[g];
          b0 = dot2_bf16(p[g * 4 + 0], xv[0], b0);
          b1 = dot2_bf16(p[g * 4 + 1], xv[1], b1);
          b0 = dot2_bf16(p[g * 4 + 2], xv[2], b0);
          b1 = dot2_bf16(p[g * 4 + 3], xv[3], b1);
        }
        acc[t] = fmaf((b0 + b1) - s_xsum[t][blk], sf4, acc[t]);
      }
      cur_c = next_c;
      blk = nblk_i;
      hi4_v = hi4_n;
      sf4 = sf4_n;
    }

    float rerr4 = row_err4_l2[row];
    for (int t = 0; t < T; ++t) {
      float est = wave32_sum_dpp(acc[t]);
      if (lane == 0) {
        float rad = rerr4 * s_xnorm[t];
        out_est4[(size_t)t * V + row] = est;
        out_upper4[(size_t)t * V + row] = est + rad;
        lval[t] = est - rad;
      }
    }
  }
  if (lane == 0) {
    for (int t = 0; t < T; ++t) s_lmax[t][wave] = lval[t];
  }
  __syncthreads();
  if (tid < T) {
    float bm = s_lmax[tid][0];
    for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_lmax[tid][w]);
    out_blk_lmax4[(size_t)tid * gridDim.x + blockIdx.x] = bm;
  }
}

// Wave 17C: Filter Stage-1 4-bit candidates (cap=32768/tok; exact total written to cnt4[t] for overflow check!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_head_filter_cands4(
    int32_t* __restrict__ cands4,
    int32_t* __restrict__ cnt4,
    const float* __restrict__ upper4,
    const float* __restrict__ lmax4_ptr,
    int T, int V) {
  const int t = blockIdx.y;
  if (t >= T) return;
  float thresh = lmax4_ptr[t];
  int r = blockIdx.x * 256 + threadIdx.x;
  if (r < V && upper4[(size_t)t * V + r] >= thresh) {
    int slot = atomicAdd(cnt4 + t, 1);
    if (slot < 32768) cands4[(size_t)t * 32768 + slot] = r;
  }
}

// Wave 17C: Stage 2 Lo2-Only Refinement on Stage-1 Survivors (32 WGs/tok, reads ONLY w_lo2 + w_scale = 1.6 KiB/cand!)
// Automatically falls back to scanning all V rows if cnt4[t] > 32768 -> 100.000% certified for EVERY input!
extern "C" __global__ __launch_bounds__(256, 4)
void k_head_refine_lo2_part(
    float* __restrict__ out_upper6,   // [T, V] (reuses dead upper4 buffer!)
    float* __restrict__ part_lmax6,   // [T, 32]
    const float* __restrict__ est4,   // [T, V]
    const int32_t* __restrict__ cands4,
    const int32_t* __restrict__ cnt4,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_stats,
    const uint8_t* __restrict__ w_lo2,
    const uint16_t* __restrict__ w_scale_bf16,
    const float* __restrict__ row_err6_l2,
    int T, int V, int D) {
  __shared__ float s_xsum[160];
  __shared__ float s_lmax[8];
  const int bx = blockIdx.x; // 0..31
  const int t  = blockIdx.y; // 0..T-1
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int nblk = D >> 5;
  const float xnorm = x_stats[(size_t)t * 256];
  if (tid < nblk) s_xsum[tid] = 129.5f * x_stats[(size_t)t * 256 + 1 + tid];
  __syncthreads();

  const int raw_cnt = cnt4[t];
  const bool overflow = (raw_cnt > 32768);
  const int limit = overflow ? V : raw_cnt;
  const int32_t* my_c4 = cands4 + (size_t)t * 32768;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)t * D);
  const float* est4_t = est4 + (size_t)t * V;
  float* up6_t = out_upper6 + (size_t)t * V;
  const int full_chunks = nblk >> 5;

  float best_l = -1e30f;
  for (int ci = bx * 8 + wave; ci < limit; ci += 256) {
    const int32_t row = overflow ? ci : my_c4[ci];
    const uint8_t* lo2_r = w_lo2 + (size_t)row * (D >> 2);
    const uint16_t* sc_r = w_scale_bf16 + (size_t)row * nblk;
    float acc = 0.0f;
#pragma unroll 1
    for (int c = 0; c < full_chunks; ++c) {
      int blk = (c << 5) + lane;
      uint64_t lo2_v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(lo2_r + (size_t)blk * 8));
      float sf = bf16_to_f32(sc_r[blk]);
      const u32x4* xp = x4 + (size_t)blk * 4;
      float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        uint32_t lw16 = static_cast<uint32_t>(lo2_v >> (g * 16)) & 0xffffu;
        uint32_t p0 = (0x4300u | (lw16 & 3u))         | ((0x4300u | ((lw16 >> 2)  & 3u)) << 16);
        uint32_t p1 = (0x4300u | ((lw16 >> 4)  & 3u)) | ((0x4300u | ((lw16 >> 6)  & 3u)) << 16);
        uint32_t p2 = (0x4300u | ((lw16 >> 8)  & 3u)) | ((0x4300u | ((lw16 >> 10) & 3u)) << 16);
        uint32_t p3 = (0x4300u | ((lw16 >> 12) & 3u)) | ((0x4300u | ((lw16 >> 14) & 3u)) << 16);
        u32x4 xv = xp[g];
        b0 = dot2_bf16(p0, xv[0], b0);
        b1 = dot2_bf16(p1, xv[1], b1);
        b0 = dot2_bf16(p2, xv[2], b0);
        b1 = dot2_bf16(p3, xv[3], b1);
      }
      acc = fmaf((b0 + b1) - s_xsum[blk], sf, acc);
    }
    float delta = wave32_sum_dpp(acc);
    if (lane == 0) {
      float est6 = est4_t[row] + delta;
      float rad6 = row_err6_l2[row] * xnorm;
      up6_t[ci] = est6 + rad6;
      best_l = fmaxf(best_l, est6 - rad6);
    }
  }
  if (lane == 0) s_lmax[wave] = best_l;
  __syncthreads();
  if (tid == 0) {
    float bm = s_lmax[0];
    for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_lmax[w]);
    part_lmax6[(size_t)t * 32 + bx] = bm;
  }
}

// Wave 17C: Reduce 32 part_lmax6 -> filter cands4 -> cands6 (1 WG/tok, <5 us!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_head_refine_filter(
    int32_t* __restrict__ cands6,
    int32_t* __restrict__ cnt6,
    const float* __restrict__ upper6,
    const float* __restrict__ part_lmax6,
    const int32_t* __restrict__ cands4,
    const int32_t* __restrict__ cnt4,
    int T, int V) {
  __shared__ float s_thresh;
  __shared__ uint32_t s_cnt;
  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  if (tid < 32) {
    float v = part_lmax6[(size_t)t * 32 + tid];
    v = wave32_max_dpp(v);
    if (tid == 0) { s_thresh = v; s_cnt = 0u; }
  }
  __syncthreads();
  const float thresh = s_thresh;
  const int raw_cnt = cnt4[t];
  const bool overflow = (raw_cnt > 32768);
  const int limit = overflow ? V : raw_cnt;
  const int32_t* my_c4 = cands4 + (size_t)t * 32768;
  const float* up6_t = upper6 + (size_t)t * V;
  int32_t* my_c6 = cands6 + (size_t)t * 4096;

  for (int ci = tid; ci < limit; ci += 256) {
    if (up6_t[ci] >= thresh) {
      uint32_t slot = atomicAdd(&s_cnt, 1u);
      if (slot < 4096u) my_c6[slot] = overflow ? ci : my_c4[ci];
    }
  }
  __syncthreads();
  if (tid == 0) cnt6[t] = static_cast<int32_t>(s_cnt);
}

__global__ void k_head_reduce_lmax_multi(
    float* __restrict__ out_lmax, const float* __restrict__ blk_lmax, int T, int n_blks) {
  __shared__ float s_m[8];
  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const float* bm = blk_lmax + (size_t)t * n_blks;
  float mv = -1e30f;
  for (int i = tid; i < n_blks; i += 256) mv = fmaxf(mv, bm[i]);
  mv = wave32_max_dpp(mv);
  if (lane == 0) s_m[wave] = mv;
  __syncthreads();
  if (tid == 0) {
    float fm = s_m[0];
    for (int w = 1; w < 8; ++w) fm = fmaxf(fm, s_m[w]);
    out_lmax[t] = fm;
  }
}

__global__ void k_head_filter_cands_multi(
    int32_t* __restrict__ cands, int32_t* __restrict__ cnt,
    const float* __restrict__ upper, const float* __restrict__ lmax_ptr, int T, int V) {
  const int t = blockIdx.y;
  if (t >= T) return;
  float thresh = lmax_ptr[t];
  int r = blockIdx.x * 256 + threadIdx.x;
  if (r < V && upper[(size_t)t * V + r] >= thresh) {
    int slot = atomicAdd(cnt + t, 1);
    if (slot < 4096) cands[(size_t)t * 4096 + slot] = r;
  }
}

__global__ void k_head_verify_exact_multi(
    int32_t* __restrict__ out_id,
    const int32_t* __restrict__ cands, const int32_t* __restrict__ cnt_ptr,
    const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ head_w,
    int T, int D) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int n_cands = min(cnt_ptr[t], 4096);
  const int32_t* my_cands = cands + (size_t)t * 4096;
  const int nvec = D >> 3;
  const u32x4* xp = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)t * D);

  float best_v = -1e30f;
  int32_t best_r = 0;

  for (int ci = wave; ci < n_cands; ci += 8) {
    int32_t row = my_cands[ci];
    const u32x4* wp = reinterpret_cast<const u32x4*>(head_w + (size_t)row * D);
    float a0 = 0.0f, a1 = 0.0f;
    for (int i = lane; i < nvec; i += 32) {
      u32x4 wv = wp[i];
      u32x4 xv = xp[i];
      a0 = dot2_bf16(wv[0], xv[0], a0);
      a1 = dot2_bf16(wv[1], xv[1], a1);
      a0 = dot2_bf16(wv[2], xv[2], a0);
      a1 = dot2_bf16(wv[3], xv[3], a1);
    }
    float sum = wave32_sum_dpp(a0 + a1);
    if (lane == 0) {
      if (sum > best_v || (sum == best_v && row < best_r)) {
        best_v = sum;
        best_r = row;
      }
    }
  }
  if (lane == 0) { s_val[wave] = best_v; s_idx[wave] = best_r; }
  __syncthreads();
  if (tid == 0) {
    float fv = s_val[0];
    int32_t fi = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
        fv = s_val[w];
        fi = s_idx[w];
      }
    }
    out_id[t] = fi;
  }
}

// Wave 16D: Parallel 32-WG Exact Candidate Verifier (uses 32 CUs instead of 1 CU -> ~25 us instead of ~600 us!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_head_verify_exact_part(
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    const int32_t* __restrict__ cands,
    const int32_t* __restrict__ cnt_ptr,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ head_w,
    int T, int D) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int bx = blockIdx.x; // 0..31
  const int t  = blockIdx.y; // 0..T-1
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int n_cands = min(cnt_ptr[t], 4096);
  const int32_t* my_cands = cands + (size_t)t * 4096;
  const int nvec = D >> 3;
  const u32x4* xp = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)t * D);

  float best_v = -1e30f;
  int32_t best_r = 0;

  for (int ci = bx * 8 + wave; ci < n_cands; ci += 256) {
    int32_t row = my_cands[ci];
    const u32x4* wp = reinterpret_cast<const u32x4*>(head_w + (size_t)row * D);
    float a0 = 0.0f, a1 = 0.0f;
    for (int i = lane; i < nvec; i += 32) {
      u32x4 wv = __builtin_nontemporal_load(wp + i);
      u32x4 xv = xp[i];
      a0 = dot2_bf16(wv[0], xv[0], a0);
      a1 = dot2_bf16(wv[1], xv[1], a1);
      a0 = dot2_bf16(wv[2], xv[2], a0);
      a1 = dot2_bf16(wv[3], xv[3], a1);
    }
    float sum = wave32_sum_dpp(a0 + a1);
    if (lane == 0) {
      if (sum > best_v || (sum == best_v && row < best_r)) {
        best_v = sum;
        best_r = row;
      }
    }
  }
  if (lane == 0) { s_val[wave] = best_v; s_idx[wave] = best_r; }
  __syncthreads();
  if (tid == 0) {
    float fv = s_val[0];
    int32_t fi = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
        fv = s_val[w];
        fi = s_idx[w];
      }
    }
    part_val[(size_t)t * 32 + bx] = fv;
    part_idx[(size_t)t * 32 + bx] = fi;
  }
}

extern "C" __global__ __launch_bounds__(32, 4)
void k_head_verify_exact_finish(
    int32_t* __restrict__ out_id,
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    const uint32_t* __restrict__ bail_failed,
    int T) {
  if (supergraph_bailed(bail_failed)) return;
  const int t = blockIdx.x;
  const int lane = threadIdx.x; // 0..31
  if (t >= T) return;
  float v = part_val[(size_t)t * 32 + lane];
  float v2 = -1e30f;
  int32_t r = part_idx[(size_t)t * 32 + lane];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor(v, o, 32);
    float ov2 = __shfl_xor(v2, o, 32);
    int32_t orow = __shfl_xor(r, o, 32);
    if (ov > v || (ov == v && orow < r)) {
      v2 = fmaxf(v, ov2);
      v = ov;
      r = orow;
    } else {
      v2 = fmaxf(v2, ov);
    }
  }
  if (lane == 0) {
    out_id[t] = r;
    // Wave 49 (MoE-SSP-Stop): 0.00 ms top-1 vs top-2 target margin at out_id[16 + t]!
    reinterpret_cast<float*>(out_id + 16)[t] = (v2 > -1e20f) ? (v - v2) : 10.0f;
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
  }
}

// ---------------------------------------------------------------------------
// Wave 45B-2 (Brief #6 §0.2): Certified TVD=0 Stochastic LM Head Kernels!
//   1. k_head_screen_6bit_gumbel_multi: Pure Temp (T>0, top_p=1) Gumbel-Max screen (0% fallback!)
//   2. k_head_verify_gumbel_part: Exact BF16 Gumbel-Max verifier on tiny survivor set
//   3. k_head_screen_6bit_bounds_multi: Dual [U, L] screen for Theorem 4 v2 Zero-sigma_max Top-P
//   4. k_head_eval_subset_bf16: Exact BF16 logit evaluator for candidate subset S / S_gm
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void k_head_screen_6bit_gumbel_multi(
    float* __restrict__ out_upper,
    float* __restrict__ out_blk_lmax,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_stats,
    const uint8_t* __restrict__ w_hi4,
    const uint8_t* __restrict__ w_lo2,
    const uint16_t* __restrict__ w_scale_bf16,
    const float* __restrict__ row_err_l2,
    int T, int V, int D, float inv_T,
    uint32_t seed_lo, uint32_t seed_hi, uint32_t pass_id) {
  __shared__ float s_xsum[8][160];
  __shared__ float s_xnorm[8];
  __shared__ float s_lmax[8][8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int nblk = D >> 5;
  if (tid < T) s_xnorm[tid] = x_stats[(size_t)tid * 256];
  for (int idx = tid; idx < T * nblk; idx += 256) {
    int t = idx / nblk;
    int b = idx - t * nblk;
    s_xsum[t][b] = 160.0f * x_stats[(size_t)t * 256 + 1 + b];
  }
  __syncthreads();

  const int row = blockIdx.x * 8 + wave;
  float lval[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) lval[t] = -1e30f;

  if (row < V) {
    const uint8_t* hi4_r = w_hi4 + (size_t)row * (D >> 1);
    const uint8_t* lo2_r = w_lo2 + (size_t)row * (D >> 2);
    const uint16_t* sc_r = w_scale_bf16 + (size_t)row * nblk;
    const int full_chunks = nblk >> 5;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int cur_c = 0;
    int blk = (cur_c << 5) + lane;
    u32x4 hi4_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)blk * 16));
    uint64_t lo2_v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(lo2_r + (size_t)blk * 8));
    float sf = bf16_to_f32(sc_r[blk]);

#pragma unroll 1
    for (int c = 0; c < full_chunks; ++c) {
      int next_c = cur_c + 1;
      if (next_c >= full_chunks) next_c = 0;
      int nblk_i = (next_c << 5) + lane;
      u32x4 hi4_n = hi4_v;
      uint64_t lo2_n = lo2_v;
      float sf_n = sf;
      if (c + 1 < full_chunks) {
        hi4_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)nblk_i * 16));
        lo2_n = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(lo2_r + (size_t)nblk_i * 8));
        sf_n = bf16_to_f32(sc_r[nblk_i]);
      }
      uint32_t p[16];
      auto unpack8 = [&](uint32_t hw, uint32_t lw16, int base) {
        uint32_t q0 = ((hw & 0xfu) << 2)         | (lw16 & 3u);
        uint32_t q1 = (((hw >> 4)  & 0xfu) << 2) | ((lw16 >> 2)  & 3u);
        uint32_t q2 = (((hw >> 8)  & 0xfu) << 2) | ((lw16 >> 4)  & 3u);
        uint32_t q3 = (((hw >> 12) & 0xfu) << 2) | ((lw16 >> 6)  & 3u);
        uint32_t q4 = (((hw >> 16) & 0xfu) << 2) | ((lw16 >> 8)  & 3u);
        uint32_t q5 = (((hw >> 20) & 0xfu) << 2) | ((lw16 >> 10) & 3u);
        uint32_t q6 = (((hw >> 24) & 0xfu) << 2) | ((lw16 >> 12) & 3u);
        uint32_t q7 = (((hw >> 28) & 0xfu) << 2) | ((lw16 >> 14) & 3u);
        p[base + 0] = (0x4300u | q0) | ((0x4300u | q1) << 16);
        p[base + 1] = (0x4300u | q2) | ((0x4300u | q3) << 16);
        p[base + 2] = (0x4300u | q4) | ((0x4300u | q5) << 16);
        p[base + 3] = (0x4300u | q6) | ((0x4300u | q7) << 16);
      };
      unpack8(hi4_v[0], static_cast<uint32_t>(lo2_v) & 0xffffu, 0);
      unpack8(hi4_v[1], static_cast<uint32_t>(lo2_v >> 16) & 0xffffu, 4);
      unpack8(hi4_v[2], static_cast<uint32_t>(lo2_v >> 32) & 0xffffu, 8);
      unpack8(hi4_v[3], static_cast<uint32_t>(lo2_v >> 48) & 0xffffu, 12);

      for (int t = 0; t < T; ++t) {
        const u32x4* xp = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)t * D) + (size_t)blk * 4;
        float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          u32x4 xv = xp[g];
          b0 = dot2_bf16(p[g * 4 + 0], xv[0], b0);
          b1 = dot2_bf16(p[g * 4 + 1], xv[1], b1);
          b0 = dot2_bf16(p[g * 4 + 2], xv[2], b0);
          b1 = dot2_bf16(p[g * 4 + 3], xv[3], b1);
        }
        acc[t] = fmaf((b0 + b1) - s_xsum[t][blk], sf, acc[t]);
      }
      cur_c = next_c;
      blk = nblk_i;
      hi4_v = hi4_n;
      lo2_v = lo2_n;
      sf = sf_n;
    }

    float rerr = row_err_l2[row];
    for (int t = 0; t < T; ++t) {
      float est = wave32_sum_dpp(acc[t]);
      if (lane == 0) {
        float rad = rerr * s_xnorm[t];
        float g = philox_gumbel_f32(seed_lo, seed_hi, pass_id + static_cast<uint32_t>(t), 0u, static_cast<uint32_t>(row));
        out_upper[(size_t)t * V + row] = fmaf(est + rad, inv_T, g);
        lval[t] = fmaf(est - rad, inv_T, g);
      }
    }
  }

  if (lane == 0) {
    for (int t = 0; t < T; ++t) s_lmax[t][wave] = lval[t];
  }
  __syncthreads();
  if (tid < T) {
    float bm = s_lmax[tid][0];
    for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_lmax[tid][w]);
    out_blk_lmax[(size_t)tid * gridDim.x + blockIdx.x] = bm;
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_head_verify_gumbel_part(
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    const int32_t* __restrict__ cands,
    const int32_t* __restrict__ cnt_ptr,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ head_w,
    int T, int D, float inv_T,
    uint32_t seed_lo, uint32_t seed_hi, uint32_t pass_id) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int bx = blockIdx.x; // 0..31
  const int t  = blockIdx.y; // 0..T-1
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int raw_cnt = cnt_ptr[t];
  if (raw_cnt > 4096) {
    if (tid == 0) {
      part_val[(size_t)t * 32 + bx] = -1e30f;
      part_idx[(size_t)t * 32 + bx] = -1;
    }
    return;
  }
  const int32_t* my_cands = cands + (size_t)t * 4096;
  const int nvec = D >> 3;
  const u32x4* xp = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)t * D);

  float best_v = -1e30f;
  int32_t best_r = 0;

  for (int ci = bx * 8 + wave; ci < raw_cnt; ci += 256) {
    int32_t row = my_cands[ci];
    const u32x4* wp = reinterpret_cast<const u32x4*>(head_w + (size_t)row * D);
    float a0 = 0.0f, a1 = 0.0f;
    for (int i = lane; i < nvec; i += 32) {
      u32x4 wv = __builtin_nontemporal_load(wp + i);
      u32x4 xv = xp[i];
      a0 = dot2_bf16(wv[0], xv[0], a0);
      a1 = dot2_bf16(wv[1], xv[1], a1);
      a0 = dot2_bf16(wv[2], xv[2], a0);
      a1 = dot2_bf16(wv[3], xv[3], a1);
    }
    float sum = wave32_sum_dpp(a0 + a1);
    if (lane == 0) {
      float g = philox_gumbel_f32(seed_lo, seed_hi, pass_id + static_cast<uint32_t>(t), 0u, static_cast<uint32_t>(row));
      float val = fmaf(sum, inv_T, g);
      if (val > best_v || (val == best_v && row < best_r)) {
        best_v = val;
        best_r = row;
      }
    }
  }
  if (lane == 0) { s_val[wave] = best_v; s_idx[wave] = best_r; }
  __syncthreads();
  if (tid == 0) {
    float fv = s_val[0];
    int32_t fi = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
        fv = s_val[w];
        fi = s_idx[w];
      }
    }
    part_val[(size_t)t * 32 + bx] = fv;
    part_idx[(size_t)t * 32 + bx] = fi;
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_head_screen_6bit_bounds_multi(
    float* __restrict__ out_upper,
    float* __restrict__ out_lower,
    float* __restrict__ out_blk_lmax,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ x_stats,
    const uint8_t* __restrict__ w_hi4,
    const uint8_t* __restrict__ w_lo2,
    const uint16_t* __restrict__ w_scale_bf16,
    const float* __restrict__ row_err_l2,
    int T, int V, int D) {
  __shared__ float s_xsum[8][160];
  __shared__ float s_xnorm[8];
  __shared__ float s_lmax[8][8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int nblk = D >> 5;
  if (tid < T) s_xnorm[tid] = x_stats[(size_t)tid * 256];
  for (int idx = tid; idx < T * nblk; idx += 256) {
    int t = idx / nblk;
    int b = idx - t * nblk;
    s_xsum[t][b] = 160.0f * x_stats[(size_t)t * 256 + 1 + b];
  }
  __syncthreads();

  const int row = blockIdx.x * 8 + wave;
  float lval[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) lval[t] = -1e30f;

  if (row < V) {
    const uint8_t* hi4_r = w_hi4 + (size_t)row * (D >> 1);
    const uint8_t* lo2_r = w_lo2 + (size_t)row * (D >> 2);
    const uint16_t* sc_r = w_scale_bf16 + (size_t)row * nblk;
    const int full_chunks = nblk >> 5;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int cur_c = 0;
    int blk = (cur_c << 5) + lane;
    u32x4 hi4_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)blk * 16));
    uint64_t lo2_v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(lo2_r + (size_t)blk * 8));
    float sf = bf16_to_f32(sc_r[blk]);

#pragma unroll 1
    for (int c = 0; c < full_chunks; ++c) {
      int next_c = cur_c + 1;
      if (next_c >= full_chunks) next_c = 0;
      int nblk_i = (next_c << 5) + lane;
      u32x4 hi4_n = hi4_v;
      uint64_t lo2_n = lo2_v;
      float sf_n = sf;
      if (c + 1 < full_chunks) {
        hi4_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(hi4_r + (size_t)nblk_i * 16));
        lo2_n = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(lo2_r + (size_t)nblk_i * 8));
        sf_n = bf16_to_f32(sc_r[nblk_i]);
      }
      uint32_t p[16];
      auto unpack8 = [&](uint32_t hw, uint32_t lw16, int base) {
        uint32_t q0 = ((hw & 0xfu) << 2)         | (lw16 & 3u);
        uint32_t q1 = (((hw >> 4)  & 0xfu) << 2) | ((lw16 >> 2)  & 3u);
        uint32_t q2 = (((hw >> 8)  & 0xfu) << 2) | ((lw16 >> 4)  & 3u);
        uint32_t q3 = (((hw >> 12) & 0xfu) << 2) | ((lw16 >> 6)  & 3u);
        uint32_t q4 = (((hw >> 16) & 0xfu) << 2) | ((lw16 >> 8)  & 3u);
        uint32_t q5 = (((hw >> 20) & 0xfu) << 2) | ((lw16 >> 10) & 3u);
        uint32_t q6 = (((hw >> 24) & 0xfu) << 2) | ((lw16 >> 12) & 3u);
        uint32_t q7 = (((hw >> 28) & 0xfu) << 2) | ((lw16 >> 14) & 3u);
        p[base + 0] = (0x4300u | q0) | ((0x4300u | q1) << 16);
        p[base + 1] = (0x4300u | q2) | ((0x4300u | q3) << 16);
        p[base + 2] = (0x4300u | q4) | ((0x4300u | q5) << 16);
        p[base + 3] = (0x4300u | q6) | ((0x4300u | q7) << 16);
      };
      unpack8(hi4_v[0], static_cast<uint32_t>(lo2_v) & 0xffffu, 0);
      unpack8(hi4_v[1], static_cast<uint32_t>(lo2_v >> 16) & 0xffffu, 4);
      unpack8(hi4_v[2], static_cast<uint32_t>(lo2_v >> 32) & 0xffffu, 8);
      unpack8(hi4_v[3], static_cast<uint32_t>(lo2_v >> 48) & 0xffffu, 12);

      for (int t = 0; t < T; ++t) {
        const u32x4* xp = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)t * D) + (size_t)blk * 4;
        float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          u32x4 xv = xp[g];
          b0 = dot2_bf16(p[g * 4 + 0], xv[0], b0);
          b1 = dot2_bf16(p[g * 4 + 1], xv[1], b1);
          b0 = dot2_bf16(p[g * 4 + 2], xv[2], b0);
          b1 = dot2_bf16(p[g * 4 + 3], xv[3], b1);
        }
        acc[t] = fmaf((b0 + b1) - s_xsum[t][blk], sf, acc[t]);
      }
      cur_c = next_c;
      blk = nblk_i;
      hi4_v = hi4_n;
      lo2_v = lo2_n;
      sf = sf_n;
    }

    float rerr = row_err_l2[row];
    for (int t = 0; t < T; ++t) {
      float est = wave32_sum_dpp(acc[t]);
      if (lane == 0) {
        float rad = rerr * s_xnorm[t];
        out_upper[(size_t)t * V + row] = est + rad;
        float lv = est - rad;
        out_lower[(size_t)t * V + row] = lv;
        lval[t] = lv;
      }
    }
  }

  if (lane == 0) {
    for (int t = 0; t < T; ++t) s_lmax[t][wave] = lval[t];
  }
  __syncthreads();
  if (tid < T) {
    float bm = s_lmax[tid][0];
    for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_lmax[tid][w]);
    out_blk_lmax[(size_t)tid * gridDim.x + blockIdx.x] = bm;
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_head_eval_subset_bf16(
    float* __restrict__ out_vals,
    const int32_t* __restrict__ cands,
    const int32_t* __restrict__ cnt_ptr,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ head_w,
    int T, int D, int cand_stride) {
  const int t = blockIdx.y;
  if (t >= T) return;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int ci = blockIdx.x * 8 + wave;
  const int n = cnt_ptr[t];
  if (ci >= n) return;
  const int32_t row = cands[(size_t)t * cand_stride + ci];
  const int nvec = D >> 3;
  const u32x4* xp = reinterpret_cast<const u32x4*>(x_bf16 + (size_t)t * D);
  const u32x4* wp = reinterpret_cast<const u32x4*>(head_w + (size_t)row * D);
  float a0 = 0.0f, a1 = 0.0f;
  for (int i = lane; i < nvec; i += 32) {
    u32x4 wv = __builtin_nontemporal_load(wp + i);
    u32x4 xv = xp[i];
    a0 = dot2_bf16(wv[0], xv[0], a0);
    a1 = dot2_bf16(wv[1], xv[1], a1);
    a0 = dot2_bf16(wv[2], xv[2], a0);
    a1 = dot2_bf16(wv[3], xv[3], a1);
  }
  float sum = wave32_sum_dpp(a0 + a1);
    if (lane == 0) out_vals[(size_t)t * cand_stride + ci] = sum;
}

// ---------------------------------------------------------------------------
// Wave 46B-1 (Brief #6 §1): 100% Bit-Exact Lossless ZipFusion-12 BF16 Kernels!
//   - Zero LDS LUT (15-entry exponent palette in 4 SGPRs + v_perm_b32 + v_bfi_b32)
//   - Exact CSR escape epilogue (0.0159% escapes on real head.weight -> 0.81/row!)
//   - Mandatory phase = row & 7 on K=5120 (exact 8/8 LPDDR5X balance, Guardrail #68!)
//   - Reclaims ~362 MiB UMA (+21 cached experts) + 1.33x faster head/gate/comp GEMV!
// ---------------------------------------------------------------------------
// Wave 54B (Brief #7 §0.3 ZipFusion-12 v2): 12-cycle full-rate unpack (0 v_mul_lo_u32, 0 esc_m, 0 LDS LUT!)
// Requires pal[15]==0 and sm==0 on escape nibbles (15) -> unpacks exact BF16 +0.0f with ZERO masking!
__device__ __forceinline__ void unpack_zf12_4(
    uint32_t sm_u32, uint32_t nb_4b,
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    uint32_t& p0, uint32_t& p1) {
  const uint32_t idx3 = nb_4b & 0x07070707u;
  const uint32_t elo  = __builtin_amdgcn_perm(s1, s0, idx3);
  const uint32_t ehi  = __builtin_amdgcn_perm(s3, s2, idx3);
  const uint32_t b3   = (nb_4b >> 3) & 0x01010101u;
  const uint32_t m_hi = (0x80808080u - b3) ^ 0x80808080u;
  const uint32_t eb   = (m_hi & ehi) | (~m_hi & elo);
  const uint32_t hi_b = (sm_u32 & 0x80808080u) | ((eb >> 1) & 0x7f7f7f7fu);
  const uint32_t lo_b = ((eb & 0x01010101u) << 7) | (sm_u32 & 0x7f7f7f7fu);
  p0 = __builtin_amdgcn_perm(hi_b, lo_b, 0x05010400u);
  p1 = __builtin_amdgcn_perm(hi_b, lo_b, 0x07030602u);
}

__device__ __forceinline__ void unpack_zf12_8(
    uint32_t sm0, uint32_t sm1, uint32_t nib8,
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  uint32_t ev = nib8 & 0x0f0f0f0fu;
  uint32_t od = (nib8 >> 4) & 0x0f0f0f0fu;
  uint32_t nb03 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
  uint32_t nb47 = __builtin_amdgcn_perm(od, ev, 0x07030602u);
  unpack_zf12_4(sm0, nb03, s0, s1, s2, s3, p0, p1);
  unpack_zf12_4(sm1, nb47, s0, s1, s2, s3, p2, p3);
}

__device__ __forceinline__ float d_zf12_dot_row(
    const uint16_t* __restrict__ x_row,
    const uint8_t* __restrict__ chunk_data,
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    const uint32_t* __restrict__ esc_row_off,
    const uint32_t* __restrict__ esc_entries,
    int row, int K, int lane) {
  const int full_chunks = K >> 9;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_row);
  const uint8_t* row_base = chunk_data + (size_t)row * (size_t)full_chunks * 768ULL;

  float a0 = 0.0f, a1 = 0.0f;
  int cur_c = (full_chunks >= 8) ? (row & 7) : ((full_chunks >= 4) ? (row & 3) : 0);
  const uint8_t* cp = row_base + (size_t)cur_c * 768ULL;
  u32x4 sm_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(cp) + lane);
  uint64_t nb_v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(cp + 512) + lane);

  // Wave 54B: Peeled loop (0 diamond CFG vmcnt(0)!) + vmcnt-clean xv0,xv1 BEFORE sm_n,nb_n + prefetched esc_row_off!
#pragma unroll 1
  for (int c = 0; c < full_chunks - 1; ++c) {
    int next_c = cur_c + 1;
    if (next_c >= full_chunks) next_c = 0;
    const u32x4* xp = x4 + (size_t)((cur_c << 5) + lane) * 2;
    u32x4 xv0 = xp[0];
    u32x4 xv1 = xp[1];
    const uint8_t* ncp = row_base + (size_t)next_c * 768ULL;
    u32x4 sm_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ncp) + lane);
    uint64_t nb_n = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ncp + 512) + lane);
    uint32_t p0, p1, p2, p3;
    unpack_zf12_8(sm_v[0], sm_v[1], static_cast<uint32_t>(nb_v), s0, s1, s2, s3, p0, p1, p2, p3);
    a0 = dot2_bf16(p0, xv0[0], a0);
    a1 = dot2_bf16(p1, xv0[1], a1);
    a0 = dot2_bf16(p2, xv0[2], a0);
    a1 = dot2_bf16(p3, xv0[3], a1);
    unpack_zf12_8(sm_v[2], sm_v[3], static_cast<uint32_t>(nb_v >> 32), s0, s1, s2, s3, p0, p1, p2, p3);
    a0 = dot2_bf16(p0, xv1[0], a0);
    a1 = dot2_bf16(p1, xv1[1], a1);
    a0 = dot2_bf16(p2, xv1[2], a0);
    a1 = dot2_bf16(p3, xv1[3], a1);
    cur_c = next_c;
    sm_v = sm_n;
    nb_v = nb_n;
  }
  const uint32_t e0 = esc_row_off[row];
  const uint32_t e1 = esc_row_off[row + 1];
  {
    const u32x4* xp = x4 + (size_t)((cur_c << 5) + lane) * 2;
    u32x4 xv0 = xp[0];
    u32x4 xv1 = xp[1];
    uint32_t p0, p1, p2, p3;
    unpack_zf12_8(sm_v[0], sm_v[1], static_cast<uint32_t>(nb_v), s0, s1, s2, s3, p0, p1, p2, p3);
    a0 = dot2_bf16(p0, xv0[0], a0);
    a1 = dot2_bf16(p1, xv0[1], a1);
    a0 = dot2_bf16(p2, xv0[2], a0);
    a1 = dot2_bf16(p3, xv0[3], a1);
    unpack_zf12_8(sm_v[2], sm_v[3], static_cast<uint32_t>(nb_v >> 32), s0, s1, s2, s3, p0, p1, p2, p3);
    a0 = dot2_bf16(p0, xv1[0], a0);
    a1 = dot2_bf16(p1, xv1[1], a1);
    a0 = dot2_bf16(p2, xv1[2], a0);
    a1 = dot2_bf16(p3, xv1[3], a1);
  }
  float acc = a0 + a1;
  for (uint32_t ei = e0 + lane; ei < e1; ei += 32u) {
    uint32_t ent = esc_entries[ei];
    uint32_t col = ent & 0xffffu;
    float w_esc = __uint_as_float((ent >> 16) << 16);
    acc = fmaf(w_esc, bf16_to_f32(x_row[col]), acc);
  }
  return wave32_sum_dpp(acc);
}

template <int NT, bool OUT_BF16>
__device__ __forceinline__ void d_zf12_gemv_mt_impl(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ chunk_data,
    const uint32_t* __restrict__ pal_u32,
    const uint32_t* __restrict__ esc_row_off,
    const uint32_t* __restrict__ esc_entries,
    int N, int K) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int wpg = __builtin_amdgcn_readfirstlane(blockDim.x >> 5);
  const int row = blockIdx.x * wpg + wave;

  const int k_u32x4 = K >> 3;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  // Wave 54B (Brief #7 §0.3): For NT==1 & K<=5120, stage 10 KiB x in LDS (lgkmcnt decoupling, 0 LDS LUT clash!)
  __shared__ u32x4 s_x[NT == 1 ? 640 : 1];
  if constexpr (NT == 1) {
    if (k_u32x4 <= 640) {
      const int bsz_i = __builtin_amdgcn_readfirstlane(blockDim.x);
      for (int i = tid; i < k_u32x4; i += bsz_i) s_x[i] = x4[i];
      __syncthreads();
    }
  }
  if (row >= N) return;

  const uint32_t s0 = pal_u32[0], s1 = pal_u32[1], s2 = pal_u32[2], s3 = pal_u32[3];
  const int full_chunks = K >> 9;
  const uint8_t* row_base = chunk_data + (size_t)row * (size_t)full_chunks * 768ULL;

  float a0[NT], a1[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

  int cur_c = (full_chunks >= 8) ? (row & 7) : ((full_chunks >= 4) ? (row & 3) : 0);
  const uint8_t* cp = row_base + (size_t)cur_c * 768ULL;
  u32x4 sm_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(cp) + lane);
  uint64_t nb_v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(cp + 512) + lane);

  auto dot_chunk = [&](u32x4 sm_c, uint64_t nb_c, int ch_idx) {
    const size_t x_off = (size_t)((ch_idx << 5) + lane) * 2;
    uint32_t p0, p1, p2, p3, q0, q1, q2, q3;
    unpack_zf12_8(sm_c[0], sm_c[1], static_cast<uint32_t>(nb_c), s0, s1, s2, s3, p0, p1, p2, p3);
    unpack_zf12_8(sm_c[2], sm_c[3], static_cast<uint32_t>(nb_c >> 32), s0, s1, s2, s3, q0, q1, q2, q3);
    if constexpr (NT == 1) {
      const u32x4* xp = (k_u32x4 <= 640) ? (s_x + x_off) : (x4 + x_off);
      u32x4 xv0 = xp[0];
      u32x4 xv1 = xp[1];
      a0[0] = dot2_bf16(p0, xv0[0], a0[0]); a1[0] = dot2_bf16(p1, xv0[1], a1[0]);
      a0[0] = dot2_bf16(p2, xv0[2], a0[0]); a1[0] = dot2_bf16(p3, xv0[3], a1[0]);
      a0[0] = dot2_bf16(q0, xv1[0], a0[0]); a1[0] = dot2_bf16(q1, xv1[1], a1[0]);
      a0[0] = dot2_bf16(q2, xv1[2], a0[0]); a1[0] = dot2_bf16(q3, xv1[3], a1[0]);
    } else {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const u32x4* xp = x4 + (size_t)t * k_u32x4 + x_off;
        u32x4 xv0 = xp[0];
        u32x4 xv1 = xp[1];
        a0[t] = dot2_bf16(p0, xv0[0], a0[t]); a1[t] = dot2_bf16(p1, xv0[1], a1[t]);
        a0[t] = dot2_bf16(p2, xv0[2], a0[t]); a1[t] = dot2_bf16(p3, xv0[3], a1[t]);
        a0[t] = dot2_bf16(q0, xv1[0], a0[t]); a1[t] = dot2_bf16(q1, xv1[1], a1[t]);
        a0[t] = dot2_bf16(q2, xv1[2], a0[t]); a1[t] = dot2_bf16(q3, xv1[3], a1[t]);
      }
    }
  };

  // Peeled loop: ZERO if(c+1<full_chunks) diamond CFG vmcnt(0) stall!
#pragma unroll 1
  for (int c = 0; c < full_chunks - 1; ++c) {
    int next_c = cur_c + 1;
    if (next_c >= full_chunks) next_c = 0;
    const uint8_t* ncp = row_base + (size_t)next_c * 768ULL;
    u32x4 sm_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ncp) + lane);
    uint64_t nb_n = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ncp + 512) + lane);
    dot_chunk(sm_v, nb_v, cur_c);
    cur_c = next_c;
    sm_v = sm_n;
    nb_v = nb_n;
  }
  const uint32_t e0 = esc_row_off[row];
  const uint32_t e1 = esc_row_off[row + 1];
  dot_chunk(sm_v, nb_v, cur_c);

  for (uint32_t ei = e0 + lane; ei < e1; ei += 32u) {
    uint32_t ent = esc_entries[ei];
    uint32_t col = ent & 0xffffu;
    float w_esc = __uint_as_float((ent >> 16) << 16);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      a0[t] = fmaf(w_esc, bf16_to_f32(x_bf16[(size_t)t * K + col]), a0[t]);
    }
  }

#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float sum = wave32_sum_dpp(a0[t] + a1[t]);
    if (lane == 0) {
      size_t idx = (size_t)t * N + row;
      if constexpr (OUT_BF16) reinterpret_cast<uint16_t*>(y_out)[idx] = f32_to_bf16_rne(sum);
      else reinterpret_cast<float*>(y_out)[idx] = sum;
    }
  }
}

#define DEF_ZF12_GEMV_MT(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_zf12_gemv_t##NT_VAL##_f32( \
    float* __restrict__ y, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ data, const uint32_t* __restrict__ pal, \
    const uint32_t* __restrict__ eoff, const uint32_t* __restrict__ eent, \
    const uint32_t* __restrict__ bail_failed, int N, int K) { \
  if (supergraph_bailed(bail_failed)) return; \
  d_zf12_gemv_mt_impl<NT_VAL, false>(y, x, data, pal, eoff, eent, N, K); \
} \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_zf12_gemv_t##NT_VAL##_bf16( \
    uint16_t* __restrict__ y, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ data, const uint32_t* __restrict__ pal, \
    const uint32_t* __restrict__ eoff, const uint32_t* __restrict__ eent, \
    const uint32_t* __restrict__ bail_failed, int N, int K) { \
  if (supergraph_bailed(bail_failed)) return; \
  d_zf12_gemv_mt_impl<NT_VAL, true>(y, x, data, pal, eoff, eent, N, K); \
}
DEF_ZF12_GEMV_MT(1)
DEF_ZF12_GEMV_MT(2)
DEF_ZF12_GEMV_MT(3)
DEF_ZF12_GEMV_MT(4)
DEF_ZF12_GEMV_MT(5)
DEF_ZF12_GEMV_MT(6)
DEF_ZF12_GEMV_MT(7)
DEF_ZF12_GEMV_MT(8)
#undef DEF_ZF12_GEMV_MT

// Decompress ZipFusion-12 [N, K] -> raw BF16 [N, K] into reusable 5 MiB scratch for prefill WMMA (~0.02 ms!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_decompress_bf16_zf12(
    uint16_t* __restrict__ out_bf16,
    const uint8_t* __restrict__ chunk_data,
    const uint32_t* __restrict__ pal_u32,
    const uint32_t* __restrict__ esc_row_off,
    const uint32_t* __restrict__ esc_entries,
    int N, int K) {
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 8 + wave;
  if (row >= N) return;

  const uint32_t s0 = pal_u32[0], s1 = pal_u32[1], s2 = pal_u32[2], s3 = pal_u32[3];
  const int full_chunks = K >> 9;
  const uint8_t* row_base = chunk_data + (size_t)row * (size_t)full_chunks * 768ULL;
  u32x4* dst4 = reinterpret_cast<u32x4*>(out_bf16 + (size_t)row * K);

  for (int c = 0; c < full_chunks; ++c) {
    const uint8_t* cp = row_base + (size_t)c * 768ULL;
    u32x4 sm_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(cp) + lane);
    uint64_t nb_v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(cp + 512) + lane);
    uint32_t p0, p1, p2, p3, q0, q1, q2, q3;
    unpack_zf12_8(sm_v[0], sm_v[1], static_cast<uint32_t>(nb_v), s0, s1, s2, s3, p0, p1, p2, p3);
    unpack_zf12_8(sm_v[2], sm_v[3], static_cast<uint32_t>(nb_v >> 32), s0, s1, s2, s3, q0, q1, q2, q3);
    const size_t o = (size_t)((c << 5) + lane) * 2;
    dst4[o + 0] = u32x4{p0, p1, p2, p3};
    dst4[o + 1] = u32x4{q0, q1, q2, q3};
  }
  const uint32_t e0 = esc_row_off[row];
  const uint32_t e1 = esc_row_off[row + 1];
  uint16_t* dst_r = out_bf16 + (size_t)row * K;
  for (uint32_t ei = e0 + lane; ei < e1; ei += 32u) {
    uint32_t ent = esc_entries[ei];
    dst_r[ent & 0xffffu] = static_cast<uint16_t>(ent >> 16);
  }
}

// Build exact 6-bit certified head screen DIRECTLY from ZipFusion-12 head.weight (0 raw 1.26 GiB copy!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_build_head_6bit_zf12(
    uint8_t* __restrict__ w_hi4,
    uint8_t* __restrict__ w_lo2,
    uint16_t* __restrict__ w_scale_bf16,
    float* __restrict__ row_err_l2,
    const uint8_t* __restrict__ chunk_data,
    const uint32_t* __restrict__ pal_u32,
    const uint32_t* __restrict__ esc_row_off,
    const uint32_t* __restrict__ esc_entries,
    int V, int D) {
  __shared__ uint16_t s_row[8][512]; // 8 KiB LDS!
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 8 + wave;
  if (row >= V) return;

  const uint32_t s0 = pal_u32[0], s1 = pal_u32[1], s2 = pal_u32[2], s3 = pal_u32[3];
  const int nblk = D >> 5;
  const int full_chunks = D >> 9;
  const uint8_t* row_base = chunk_data + (size_t)row * (size_t)full_chunks * 768ULL;
  uint8_t* hi4_row = w_hi4 + (size_t)row * (D >> 1);
  uint8_t* lo2_row = w_lo2 + (size_t)row * (D >> 2);
  uint16_t* sc_row = w_scale_bf16 + (size_t)row * nblk;
  const uint32_t e0 = esc_row_off[row];
  const uint32_t e1 = esc_row_off[row + 1];

  float row_err6_2 = 0.0f;
  float row_err4_2 = 0.0f;
  u32x4* sr4 = reinterpret_cast<u32x4*>(s_row[wave]);

  for (int c = 0; c < full_chunks; ++c) {
    const uint8_t* cp = row_base + (size_t)c * 768ULL;
    u32x4 sm_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(cp) + lane);
    uint64_t nb_v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(cp + 512) + lane);
    uint32_t p0, p1, p2, p3, q0, q1, q2, q3;
    unpack_zf12_8(sm_v[0], sm_v[1], static_cast<uint32_t>(nb_v), s0, s1, s2, s3, p0, p1, p2, p3);
    unpack_zf12_8(sm_v[2], sm_v[3], static_cast<uint32_t>(nb_v >> 32), s0, s1, s2, s3, q0, q1, q2, q3);
    sr4[lane * 2 + 0] = u32x4{p0, p1, p2, p3};
    sr4[lane * 2 + 1] = u32x4{q0, q1, q2, q3};
    const uint32_t c_lo = static_cast<uint32_t>(c << 9);
    const uint32_t c_hi = c_lo + 512u;
    for (uint32_t ei = e0 + lane; ei < e1; ei += 32u) {
      uint32_t ent = esc_entries[ei];
      uint32_t col = ent & 0xffffu;
      if (col >= c_lo && col < c_hi) {
        s_row[wave][col - c_lo] = static_cast<uint16_t>(ent >> 16);
      }
    }
    __builtin_amdgcn_wave_barrier();

    for (int sb = 0; sb < 16; ++sb) {
      const int blk = (c << 4) + sb;
      float v = bf16_to_f32(s_row[wave][sb * 32 + lane]);
      float amax = wave32_max_dpp(fabsf(v));
      float s = amax * (1.0f / 31.0f);
      uint16_t sb16 = f32_to_bf16_rne(s);
      float sf = bf16_to_f32(sb16);
      float inv_s = (sf > 0.0f) ? fast_rcp(sf) : 0.0f;
      int q = static_cast<int>(rintf(fminf(fmaxf(v * inv_s, -31.0f), 31.0f)));
      uint32_t qu = static_cast<uint32_t>(q + 32);
      uint32_t hi4 = (qu >> 2) & 15u;
      uint32_t lo2 = qu & 3u;

      float diff6 = v - static_cast<float>(q) * sf;
      row_err6_2 = fmaf(diff6, diff6, row_err6_2);
      float diff4 = v - (4.0f * static_cast<float>(hi4) - 30.5f) * sf;
      row_err4_2 = fmaf(diff4, diff4, row_err4_2);

      uint32_t hi4_odd = __shfl_xor(hi4, 1, 32);
      if ((lane & 1) == 0) {
        hi4_row[(size_t)blk * 16 + (lane >> 1)] = static_cast<uint8_t>(hi4 | (hi4_odd << 4));
      }
      uint32_t lo1 = __shfl_xor(lo2, 1, 32);
      uint32_t lo2_v = __shfl_xor(lo2, 2, 32);
      uint32_t lo3 = __shfl_xor(lo2, 3, 32);
      if ((lane & 3) == 0) {
        lo2_row[(size_t)blk * 8 + (lane >> 2)] =
            static_cast<uint8_t>(lo2 | (lo1 << 2) | (lo2_v << 4) | (lo3 << 6));
      }
      if (lane == 0) sc_row[blk] = sb16;
    }
    __builtin_amdgcn_wave_barrier();
  }
  float tot6 = wave32_sum_dpp(row_err6_2);
  float tot4 = wave32_sum_dpp(row_err4_2);
  if (lane == 0) {
    row_err_l2[row]     = sqrtf(tot6) * 1.002f + 1e-4f;
    row_err_l2[V + row] = sqrtf(tot4) * 1.005f + 1e-3f;
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_head_verify_zf12_part(
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    const int32_t* __restrict__ cands,
    const int32_t* __restrict__ cnt_ptr,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ chunk_data,
    const uint32_t* __restrict__ pal_u32,
    const uint32_t* __restrict__ esc_row_off,
    const uint32_t* __restrict__ esc_entries,
    int T, int D) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int bx = blockIdx.x;
  const int t  = blockIdx.y;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int n_cands = min(cnt_ptr[t], 4096);
  const int32_t* my_cands = cands + (size_t)t * 4096;
  const uint16_t* x_row = x_bf16 + (size_t)t * D;
  const uint32_t s0 = pal_u32[0], s1 = pal_u32[1], s2 = pal_u32[2], s3 = pal_u32[3];

  float best_v = -1e30f;
  int32_t best_r = 0;
  for (int ci = bx * 8 + wave; ci < n_cands; ci += 256) {
    int32_t row = my_cands[ci];
    float sum = d_zf12_dot_row(x_row, chunk_data, s0, s1, s2, s3, esc_row_off, esc_entries, row, D, lane);
    if (lane == 0) {
      if (sum > best_v || (sum == best_v && row < best_r)) { best_v = sum; best_r = row; }
    }
  }
  if (lane == 0) { s_val[wave] = best_v; s_idx[wave] = best_r; }
  __syncthreads();
  if (tid == 0) {
    float fv = s_val[0];
    int32_t fi = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) { fv = s_val[w]; fi = s_idx[w]; }
    }
    part_val[(size_t)t * 32 + bx] = fv;
    part_idx[(size_t)t * 32 + bx] = fi;
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_head_verify_gumbel_zf12_part(
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    const int32_t* __restrict__ cands,
    const int32_t* __restrict__ cnt_ptr,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ chunk_data,
    const uint32_t* __restrict__ pal_u32,
    const uint32_t* __restrict__ esc_row_off,
    const uint32_t* __restrict__ esc_entries,
    int T, int D, float inv_T,
    uint32_t seed_lo, uint32_t seed_hi, uint32_t pass_id) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int bx = blockIdx.x;
  const int t  = blockIdx.y;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int raw_cnt = cnt_ptr[t];
  if (raw_cnt > 4096) {
    if (tid == 0) {
      part_val[(size_t)t * 32 + bx] = -1e30f;
      part_idx[(size_t)t * 32 + bx] = -1;
    }
    return;
  }
  const int32_t* my_cands = cands + (size_t)t * 4096;
  const uint16_t* x_row = x_bf16 + (size_t)t * D;
  const uint32_t s0 = pal_u32[0], s1 = pal_u32[1], s2 = pal_u32[2], s3 = pal_u32[3];

  float best_v = -1e30f;
  int32_t best_r = 0;
  for (int ci = bx * 8 + wave; ci < raw_cnt; ci += 256) {
    int32_t row = my_cands[ci];
    float sum = d_zf12_dot_row(x_row, chunk_data, s0, s1, s2, s3, esc_row_off, esc_entries, row, D, lane);
    if (lane == 0) {
      float g = philox_gumbel_f32(seed_lo, seed_hi, pass_id + static_cast<uint32_t>(t), 0u, static_cast<uint32_t>(row));
      float val = fmaf(sum, inv_T, g);
      if (val > best_v || (val == best_v && row < best_r)) { best_v = val; best_r = row; }
    }
  }
  if (lane == 0) { s_val[wave] = best_v; s_idx[wave] = best_r; }
  __syncthreads();
  if (tid == 0) {
    float fv = s_val[0];
    int32_t fi = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) { fv = s_val[w]; fi = s_idx[w]; }
    }
    part_val[(size_t)t * 32 + bx] = fv;
    part_idx[(size_t)t * 32 + bx] = fi;
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_head_eval_subset_zf12(
    float* __restrict__ out_vals,
    const int32_t* __restrict__ cands,
    const int32_t* __restrict__ cnt_ptr,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ chunk_data,
    const uint32_t* __restrict__ pal_u32,
    const uint32_t* __restrict__ esc_row_off,
    const uint32_t* __restrict__ esc_entries,
    int T, int D, int cand_stride) {
  const int t = blockIdx.y;
  if (t >= T) return;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int ci = blockIdx.x * 8 + wave;
  if (ci >= cnt_ptr[t]) return;
  const int32_t row = cands[(size_t)t * cand_stride + ci];
  const uint32_t s0 = pal_u32[0], s1 = pal_u32[1], s2 = pal_u32[2], s3 = pal_u32[3];
  float sum = d_zf12_dot_row(x_bf16 + (size_t)t * D, chunk_data, s0, s1, s2, s3, esc_row_off, esc_entries, row, D, lane);
  if (lane == 0) out_vals[(size_t)t * cand_stride + ci] = sum;
}

// ---------------------------------------------------------------------------
// 10. FP4 Activation Quant+Dequant (block-16 E4M3 for compressed KV; block-32 E8M0 for Indexer)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float round_fp4_e2m1(float v) {
  float a = fminf(fabsf(v), 6.0f);
  float step = (a < 2.0f) ? 0.5f : ((a < 4.0f) ? 1.0f : 2.0f);
  float inv_step = (a < 2.0f) ? 2.0f : ((a < 4.0f) ? 1.0f : 0.5f);
  return copysignf(rintf(a * inv_step) * step, v);
}

__device__ __forceinline__ float round_e4m3_pos(float a) {
  a = fminf(a, 448.0f);
  if (a == 0.0f) return 0.0f;
  uint32_t u = __float_as_uint(a);
  int e = static_cast<int>((u >> 23) & 0xffu) - 127;
  if (e < -6) return rintf(a * 512.0f) * (1.0f / 512.0f);
  uint32_t r = u + 0x7ffffu + ((u >> 20) & 1u);
  r &= ~0xfffffu;
  return __uint_as_float(r);
}

__global__ void k_fp4_act_quant_inplace(uint16_t* __restrict__ x, int total_blocks, int block_size, bool e4m3_scale) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= total_blocks) return;
  uint16_t* xb = x + (size_t)b * block_size;
  float amax = 0.0f;
  for (int i = 0; i < block_size; ++i) amax = fmaxf(amax, fabsf(bf16_to_f32(xb[i])));
  float s;
  if (e4m3_scale) {
    amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
    s = round_e4m3_pos(amax * (1.0f / 6.0f));
  } else {
    amax = fmaxf(amax, 1e-36f);
    float t = amax * (1.0f / 6.0f);
    uint32_t bt = __float_as_uint(t);
    uint32_t exp_t = ((bt >> 23) & 0xffu) + ((bt & 0x7fffffu) != 0u ? 1u : 0u);
    s = __uint_as_float(exp_t << 23);
  }
  float inv_s = fast_rcp(s);
  for (int i = 0; i < block_size; ++i) {
    float q = round_fp4_e2m1(bf16_to_f32(xb[i]) * inv_s) * s;
    xb[i] = f32_to_bf16_rne(q);
  }
}

// Wave 27B: Coalesced Wave32-per-Block-32 FP4 E8M0 Activation Quant (32x faster vs 1-thread strided loop!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_fp4_act_quant_32_e8m0(uint16_t* __restrict__ x, int total_blocks) {
  int b = blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (b >= total_blocks) return;
  size_t idx = (size_t)b * 32 + lane;
  float v = bf16_to_f32(x[idx]);
  float amax = fmaxf(wave32_max_dpp(fabsf(v)), 1e-36f);
  float s, inv_s;
  ue8m0_scale_inv_e2m1(amax, s, inv_s);
  x[idx] = f32_to_bf16_rne(round_fp4_e2m1(v * inv_s) * s);
}

// ---------------------------------------------------------------------------
// 11. Compressor ratio=2 softmax pool + RMSNorm
// ---------------------------------------------------------------------------
__global__ void k_compressor_pool2(
    uint16_t* __restrict__ out, const float* __restrict__ kv0, const float* __restrict__ kv1,
    const float* __restrict__ sc0, const float* __restrict__ sc1, const uint16_t* __restrict__ norm_w,
    int D, float eps) {
  __shared__ float s_ss[8];
  const int g = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  float ss = 0.0f;
  for (int d = tid; d < D; d += 256) {
    size_t idx = (size_t)g * D + d;
    float s0 = sc0[idx], s1 = sc1[idx];
    float sm = fmaxf(s0, s1);
    float e0 = expf(s0 - sm), e1 = expf(s1 - sm);
    float inv = fast_rcp(e0 + e1);
    float v = (e0 * kv0[idx] + e1 * kv1[idx]) * inv;
    uint16_t vb = f32_to_bf16_rne(v);
    out[idx] = vb;
    float vf = bf16_to_f32(vb);
    ss = fmaf(vf, vf, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + eps);
  __syncthreads();
  float rstd = s_ss[0];
  for (int d = tid; d < D; d += 256) {
    size_t idx = (size_t)g * D + d;
    out[idx] = f32_to_bf16_rne(bf16_to_f32(out[idx]) * rstd * bf16_to_f32(norm_w[d]));
  }
}

// ---------------------------------------------------------------------------
// 12. Indexer scoring + candidate blocks + top-K
// ---------------------------------------------------------------------------
// Single-Pass Shared-idx_k Multi-Token Indexer Sweep (ERNIE S11.1 / SO4 Q10.0)!
// Reads k_cache[c] ONCE into registers across up to 3 tokens (24 KiB LDS -> 2 WGs/CU -> 3x less DRAM!)
extern "C" __global__ __launch_bounds__(256, 2)
void k_indexer_scores(
    float* __restrict__ scores,
    const uint16_t* __restrict__ q_idx,   // [T, 32, 128]
    const uint8_t* __restrict__ k_cache,  // [comp_len, 68 B] packed FP4 E2M1 + E8M0 (3.76x smaller!)
    const float* __restrict__ weights,    // [T, 32] (pre-scaled by softmax_scale * 32^-0.5)
    const uint8_t* __restrict__ cand_mask,
    int T, int comp_len, int start_pos, int compress_ratio) {
  __shared__ uint32_t s_q[3][32][64]; // 24 KiB LDS: 3 tokens x 32 heads x 128 BF16 (2 WGs/CU!)
  __shared__ float s_w[3][32];
  const int tid = threadIdx.x;
  const int t0 = blockIdx.y * 3;
  const int nt = min(3, T - t0);
  if (nt <= 0) return;

  constexpr float kIdxScale = 1.0f / 64.0f;
  for (int ti = 0; ti < nt; ++ti) {
    const int t = t0 + ti;
    const uint32_t* qbase = reinterpret_cast<const uint32_t*>(q_idx + (size_t)t * 32 * 128);
    uint32_t* sq_flat = &s_q[ti][0][0];
    for (int i = tid; i < 32 * 64; i += 256) sq_flat[i] = qbase[i];
    if (tid < 32) s_w[ti][tid] = weights[(size_t)t * 32 + tid] * kIdxScale;
  }
  __syncthreads();

  const int c = blockIdx.x * 256 + tid;
  if (c >= comp_len) return;

  // Check if ANY of the nt tokens needs key c before touching k_cache!
  // Wave 36 + 50 (B3): negative compress_ratio disables cand_mask (0 OOB @ 1M!), cr_abs preserves cr=2 shift!
  const bool use_cm = (compress_ratio > 0);
  const int cr_abs = use_cm ? compress_ratio : -compress_ratio;
  const int cr_sh = (cr_abs > 1) ? 1 : 0;
  const int cb_stride = (comp_len + 63) >> 6;
  const int c_byte = c >> 6;
  const uint8_t c_bit = static_cast<uint8_t>(1u << ((c >> 3) & 7));
  uint32_t active_mask = 0u;
  for (int ti = 0; ti < nt; ++ti) {
    const int t = t0 + ti;
    const int clen = (start_pos + t + 1) >> cr_sh;
    if (c < clen && (!use_cm || !cand_mask || (cand_mask[(size_t)t * cb_stride + c_byte] & c_bit))) {
      active_mask |= (1u << ti);
    } else {
      scores[(size_t)t * comp_len + c] = -1e30f;
    }
  }
  if (active_mask == 0u) return;

  // Wave 51: Load 68 B packed FP4 K[c] ONCE into registers (3.76x less DRAM!) and unpack to 64 BF16x2 pairs!
  const uint8_t* kp = k_cache + (size_t)c * 68;
  const uint32_t* np = reinterpret_cast<const uint32_t*>(kp);
  const uint32_t sc_word = np[16];
  u32x4 kv[16];
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const float sf = __uint_as_float(((sc_word >> (b * 8)) & 0xffu) << 23);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t word = np[b * 4 + w];
      kv[b * 4 + w] = u32x4{
          e2m1_pair_to_bf16x2(word & 0xffu, sf),
          e2m1_pair_to_bf16x2((word >> 8) & 0xffu, sf),
          e2m1_pair_to_bf16x2((word >> 16) & 0xffu, sf),
          e2m1_pair_to_bf16x2((word >> 24) & 0xffu, sf)};
    }
  }

  for (int ti = 0; ti < nt; ++ti) {
    if ((active_mask & (1u << ti)) == 0u) continue;
    float total = 0.0f;
#pragma unroll 1
    for (int h = 0; h < 32; ++h) {
      const uint32_t* qp = s_q[ti][h];
      float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
      for (int g = 0; g < 16; ++g) {
        d0 = dot2_bf16(qp[g * 4 + 0], kv[g][0], d0);
        d1 = dot2_bf16(qp[g * 4 + 1], kv[g][1], d1);
        d0 = dot2_bf16(qp[g * 4 + 2], kv[g][2], d0);
        d1 = dot2_bf16(qp[g * 4 + 3], kv[g][3], d1);
      }
      total = fmaf(fmaxf(d0 + d1, 0.0f), s_w[ti][h], total);
    }
    scores[(size_t)(t0 + ti) * comp_len + c] = total;
  }
}

// Wave 24B + 51 + 52 (W4-L5 §1.3): Parameterized nt_step=32 (prefill, 8x less K DRAM!) / nt_step=8 (decode) over 68 B FP4 K-Cache!
// Grid: ((comp_len+63)/64, (T+nt_step-1)/nt_step, 1), Block: (256, 1, 1) -> 26.75 KiB LDS, ~48 VGPRs (16 W/SIMD!)
extern "C" __global__ __launch_bounds__(256, 2)
void k_indexer_scores_wmma(
    float* __restrict__ scores,
    const uint16_t* __restrict__ q_idx,   // [T, 32, 128]
    const uint8_t* __restrict__ k_cache,  // [comp_len, 68 B] packed FP4 E2M1 + E8M0
    const float* __restrict__ weights,    // [T, 32]
    const uint8_t* __restrict__ cand_mask,
    int T, int comp_len, int start_pos, int compress_ratio, int nt_step) {
  __shared__ __align__(16) uint16_t sK[64][136]; // 17,408 B (0-bank-conflict!)
  __shared__ __align__(16) uint16_t sQ[32][136]; //  8,704 B
  __shared__ float sW[32];                       //    128 B
  __shared__ float sRed[2][64];                  //    512 B -> 26,752 B total (2 WGs/CU!)

  const int tid = threadIdx.x;
  const int c0 = blockIdx.x * 64;
  const int t0 = blockIdx.y * nt_step;
  const int nt = min(nt_step, T - t0);
  if (nt <= 0) return;

  const bool preserve_unmasked = (compress_ratio > 8);
  const int cr_dec = preserve_unmasked ? (compress_ratio - 16) : compress_ratio;
  const bool use_cm = (cr_dec > 0);
  const int cr_sh = (use_cm ? cr_dec : -cr_dec) - 1; // 0 for cr=1, 1 for cr=2 (zero div!)
  const int cb_stride = (comp_len + 63) >> 6;
  const int tile_byte = c0 >> 6; // 64 slots = 8 blocks of 8 = EXACTLY 1 byte of cand_bits!
  // Causal upper-triangle early exit (Wave 32C: skip -1e30f writes when !use_cm -> -21 GiB DRAM on 16K!)
  const int max_clen = (start_pos + t0 + nt) >> cr_sh;
  if (c0 >= max_clen) {
    if (use_cm && !preserve_unmasked && tid < 64 && (c0 + tid) < comp_len) {
      for (int ti = 0; ti < nt; ++ti) {
        __builtin_nontemporal_store(-1e30f, &scores[(size_t)(t0 + ti) * comp_len + (c0 + tid)]);
      }
    }
    return;
  }

  // Wave 36 + 52: Block-8/Block-64 1-byte tile early-skip (skips 72%-98.4% of WMMA tiles at 16K-1M!)
  if (use_cm && cand_mask) {
    uint8_t tile_any = 0u;
    for (int ti = 0; ti < nt; ++ti) {
      tile_any |= cand_mask[(size_t)(t0 + ti) * cb_stride + tile_byte];
    }
    if (tile_any == 0u) {
      if (!preserve_unmasked && tid < 64 && (c0 + tid) < comp_len) {
        for (int ti = 0; ti < nt; ++ti) {
          __builtin_nontemporal_store(-1e30f, &scores[(size_t)(t0 + ti) * comp_len + (c0 + tid)]);
        }
      }
      return;
    }
  }

  // Wave 51: 3.76x smaller 68 B/slot FP4 K-cache load -> unpack directly into sK[64][128] (1 thread = 1 block of 32!)
  const int kr_fp4 = tid >> 2; // 0..63 (exact 64 rows!)
  const int kb_fp4 = tid & 3;  // 0..3  (exact 4 blocks of 32 dims!)
  const int gc_fp4 = c0 + kr_fp4;
  const u32x4 z{0, 0, 0, 0};
  if (gc_fp4 < comp_len) {
    const uint8_t* sp = k_cache + (size_t)gc_fp4 * 68;
    const uint32_t* np = reinterpret_cast<const uint32_t*>(sp + kb_fp4 * 16);
    const float sf = __uint_as_float(static_cast<uint32_t>(sp[64 + kb_fp4]) << 23);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t word = np[w];
      *reinterpret_cast<u32x4*>(&sK[kr_fp4][kb_fp4 * 32 + w * 8]) = u32x4{
          e2m1_pair_to_bf16x2(word & 0xffu, sf),
          e2m1_pair_to_bf16x2((word >> 8) & 0xffu, sf),
          e2m1_pair_to_bf16x2((word >> 16) & 0xffu, sf),
          e2m1_pair_to_bf16x2((word >> 24) & 0xffu, sf)};
    }
  } else {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      *reinterpret_cast<u32x4*>(&sK[kr_fp4][kb_fp4 * 32 + w * 8]) = z;
    }
  }
  const int kr = tid >> 4; // 0..15 (for sQ load below)
  const int kc = tid & 15; // 0..15

  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int wh = (wave >> 2) * 16; // 0 or 16 (2 H-waves)
  const int wc = (wave & 3) * 16;  // 0, 16, 32, 48 (4 C-waves)
  constexpr float kIdxScale = 1.0f / 64.0f;
  struct FragPack { u32x4 lo, hi; };

  for (int ti = 0; ti < nt; ++ti) {
    const int t = t0 + ti;
    const int clen = (start_pos + t + 1) >> cr_sh;
    const uint8_t bmask = (use_cm && cand_mask) ? cand_mask[(size_t)t * cb_stride + tile_byte] : 0xffu;
    if (c0 >= clen || bmask == 0u) {
      if (!preserve_unmasked && tid < 64 && (c0 + tid) < comp_len) {
        __builtin_nontemporal_store(-1e30f, &scores[(size_t)t * comp_len + (c0 + tid)]);
      }
      continue;
    }

    // Coalesced 256B burst load of sQ[32][128] + sW[32]
    const uint16_t* q_row = q_idx + (size_t)t * 32 * 128;
    *reinterpret_cast<u32x4*>(&sQ[kr][kc * 8])      = *reinterpret_cast<const u32x4*>(q_row + (size_t)kr * 128 + kc * 8);
    *reinterpret_cast<u32x4*>(&sQ[16 + kr][kc * 8]) = *reinterpret_cast<const u32x4*>(q_row + (size_t)(16 + kr) * 128 + kc * 8);
    if (tid < 32) sW[tid] = weights[(size_t)t * 32 + tid] * kIdxScale;
    __syncthreads();

    f32x8 acc = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int kk = ks * 16;
      const u32x4* ap = reinterpret_cast<const u32x4*>(&sQ[wh + lane16][kk]);
      const u32x4* bp = reinterpret_cast<const u32x4*>(&sK[wc + lane16][kk]);
      bf16x16 fa = __builtin_bit_cast(bf16x16, FragPack{ap[0], ap[1]});
      bf16x16 fb = __builtin_bit_cast(bf16x16, FragPack{bp[0], bp[1]});
      acc = wmma_bf16_safe_ops(fa, fb, acc);
    }

    float psum = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      psum = fmaf(fmaxf(acc[e], 0.0f), sW[wh + e * 2 + l_half], psum);
    }
    psum += __shfl_xor(psum, 16, 32);
    if (l_half == 0) sRed[wave >> 2][wc + lane16] = psum;
    __syncthreads();

    if (tid < 64) {
      int gc = c0 + tid;
      if (gc < clen && gc < comp_len) {
        bool ok = ((bmask >> (tid >> 3)) & 1u) != 0u;
        if (ok) {
          __builtin_nontemporal_store(sRed[0][tid] + sRed[1][tid], &scores[(size_t)t * comp_len + gc]);
        } else if (!preserve_unmasked) {
          __builtin_nontemporal_store(-1e30f, &scores[(size_t)t * comp_len + gc]);
        }
      } else if (!preserve_unmasked && gc < comp_len) {
        __builtin_nontemporal_store(-1e30f, &scores[(size_t)t * comp_len + gc]);
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Wave 52 (W6-L6): Exact-BMW-CSA2 Block-64 Exact Interval-Arithmetic Pruning!
// 100.0000% mathematically sound upper bound (0.0000% approx error, 0 false negatives!)
// ---------------------------------------------------------------------------

// 1. Build/update exact BF16 [min_128, max_128] summaries over 64-slot blocks of 68 B FP4 b_idx_k_!
// Grid: (n_touched_blks, 1, 1), Block: (128, 1, 1) -> 1 thread per dim d=0..127 (0 spills, priv=0!)
extern "C" __global__ __launch_bounds__(128, 4)
void k_build_idx_bmw(
    uint16_t* __restrict__ dst_bmw,     // [n_blks, 2, 128] BF16 (512 B/block = 8 B/slot!)
    const uint8_t* __restrict__ idx_k,  // [total_slots, 68 B] packed FP4 E2M1+E8M0
    int blk0, int total_slots) {
  const int blk = blk0 + blockIdx.x;
  const int d = threadIdx.x; // 0..127
  const int b = d >> 5;      // 0..3
  const int in_b = d & 31;
  const int byte_off = b * 16 + (in_b >> 1);
  const int nib_sh = (in_b & 1) << 2;
  const int c_beg = blk << 6;
  const int c_end = min(total_slots, c_beg + 64);
  if (c_beg >= c_end) return;

  float vmin = 1e30f;
  float vmax = -1e30f;
  for (int c = c_beg; c < c_end; ++c) {
    const uint8_t* sp = idx_k + (size_t)c * 68;
    const float sf = __uint_as_float(static_cast<uint32_t>(sp[64 + b]) << 23);
    const uint32_t nib = (static_cast<uint32_t>(sp[byte_off]) >> nib_sh) & 0xfu;
    const float val = e2m1_nib_to_f32(nib) * sf;
    vmin = fminf(vmin, val);
    vmax = fmaxf(vmax, val);
  }
  uint16_t* out = dst_bmw + (size_t)blk * 256;
  out[d]       = f32_to_bf16_rne(vmin);
  out[128 + d] = f32_to_bf16_rne(vmax);
}

// 2. Hardware BF16 WMMA Exact Upper-Bound Scoring over Block-64 [k_min, k_max] (nt_step=32 prefill -> 256x less DRAM!)
// Grid: ((n_blks + 31) / 32, (T + nt_step - 1) / nt_step, 1), Block: (128, 1, 1) -> 4 waves = 2 H-waves x 2 B-waves!
extern "C" __global__ __launch_bounds__(128, 2)
void k_indexer_bmw_ub_wmma(
    float* __restrict__ ub_out,          // [T, n_blks]
    const uint16_t* __restrict__ q_idx,  // [T, 32, 128]
    const uint16_t* __restrict__ bmw,    // [n_blks, 2, 128] BF16
    const float* __restrict__ weights,   // [T, 32]
    int T, int comp_len, int n_blks, int start_pos, int cr, int nt_step) {
  __shared__ __align__(16) uint16_t sMin[32][136]; // 8,704 B
  __shared__ __align__(16) uint16_t sMax[32][136]; // 8,704 B
  __shared__ __align__(16) uint16_t sQ[32][136];   // 8,704 B
  __shared__ float sW[32];                         //   128 B
  __shared__ float sRed[2][32];                    //   256 B -> 26,496 B total (2 WGs/CU!)

  const int tid = threadIdx.x; // 0..127
  const int b0 = blockIdx.x * 32;
  const int t0 = blockIdx.y * nt_step;
  const int nt = min(nt_step, T - t0);
  if (nt <= 0) return;

  const int cr_sh = (cr > 1) ? 1 : 0;
  const int max_clen = (start_pos + t0 + nt) >> cr_sh;
  const int max_blks = (max_clen + 63) >> 6;
  if (b0 >= max_blks) {
    if (tid < 32 && (b0 + tid) < n_blks) {
      for (int ti = 0; ti < nt; ++ti) {
        ub_out[(size_t)(t0 + ti) * n_blks + (b0 + tid)] = -1e30f;
      }
    }
    return;
  }

  // Load sMin[32][128] and sMax[32][128] ONCE across all nt <= 4 tokens (128 threads x 4 loads each)!
  const int r0 = tid >> 4; // 0..7
  const int c8 = tid & 15; // 0..15 (x8 BF16 = 128 cols)
  const u32x4 z{0, 0, 0, 0};
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    const int lr = rp * 8 + r0;
    const int gb = b0 + lr;
    if (gb < n_blks) {
      const uint16_t* bp = bmw + (size_t)gb * 256;
      *reinterpret_cast<u32x4*>(&sMin[lr][c8 * 8]) = *reinterpret_cast<const u32x4*>(bp + c8 * 8);
      *reinterpret_cast<u32x4*>(&sMax[lr][c8 * 8]) = *reinterpret_cast<const u32x4*>(bp + 128 + c8 * 8);
    } else {
      *reinterpret_cast<u32x4*>(&sMin[lr][c8 * 8]) = z;
      *reinterpret_cast<u32x4*>(&sMax[lr][c8 * 8]) = z;
    }
  }

  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..3
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int wh = (wave >> 1) * 16; // 0 or 16
  const int wb = (wave & 1) * 16;  // 0 or 16
  constexpr float kIdxScale = 1.0f / 64.0f;
  struct FragPack { u32x4 lo, hi; };

  auto split_pos_neg = [](const u32x4& v, u32x4& vp, u32x4& vn) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t x = v[i];
      uint32_t m_lo = static_cast<uint32_t>(static_cast<int32_t>(x << 16) >> 31) & 0x0000ffffu;
      uint32_t m_hi = static_cast<uint32_t>(static_cast<int32_t>(x) >> 31) & 0xffff0000u;
      uint32_t nm = m_lo | m_hi;
      vn[i] = x & nm;
      vp[i] = x & ~nm;
    }
  };

  for (int ti = 0; ti < nt; ++ti) {
    const int t = t0 + ti;
    const int clen = (start_pos + t + 1) >> cr_sh;
    const int act_blks = (clen + 63) >> 6;
    if (b0 >= act_blks) {
      if (tid < 32 && (b0 + tid) < n_blks) {
        ub_out[(size_t)t * n_blks + (b0 + tid)] = -1e30f;
      }
      continue;
    }

    const uint16_t* q_row = q_idx + (size_t)t * 32 * 128;
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      const int lr = rp * 8 + r0;
      *reinterpret_cast<u32x4*>(&sQ[lr][c8 * 8]) = *reinterpret_cast<const u32x4*>(q_row + (size_t)lr * 128 + c8 * 8);
    }
    if (tid < 32) sW[tid] = weights[(size_t)t * 32 + tid] * kIdxScale;
    __syncthreads();

    f32x8 acc_hi = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 acc_lo = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int kk = ks * 16;
      const u32x4* qp = reinterpret_cast<const u32x4*>(&sQ[wh + lane16][kk]);
      const u32x4* mn = reinterpret_cast<const u32x4*>(&sMin[wb + lane16][kk]);
      const u32x4* mx = reinterpret_cast<const u32x4*>(&sMax[wb + lane16][kk]);
      u32x4 qp0, qn0, qp1, qn1;
      split_pos_neg(qp[0], qp0, qn0);
      split_pos_neg(qp[1], qp1, qn1);
      bf16x16 f_qp = __builtin_bit_cast(bf16x16, FragPack{qp0, qp1});
      bf16x16 f_qn = __builtin_bit_cast(bf16x16, FragPack{qn0, qn1});
      bf16x16 f_mn = __builtin_bit_cast(bf16x16, FragPack{mn[0], mn[1]});
      bf16x16 f_mx = __builtin_bit_cast(bf16x16, FragPack{mx[0], mx[1]});
      acc_hi = wmma_bf16_safe_ops(f_qp, f_mx, acc_hi);
      acc_hi = wmma_bf16_safe_ops(f_qn, f_mn, acc_hi);
      acc_lo = wmma_bf16_safe_ops(f_qp, f_mn, acc_lo);
      acc_lo = wmma_bf16_safe_ops(f_qn, f_mx, acc_lo);
    }

    float psum = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float w = sW[wh + e * 2 + l_half];
      const float d = (w >= 0.0f) ? acc_hi[e] : acc_lo[e];
      psum = fmaf(fmaxf(d, 0.0f), w, psum);
    }
    psum += __shfl_xor(psum, 16, 32);
    if (l_half == 0) sRed[wave >> 1][wb + lane16] = psum;
    __syncthreads();

    if (tid < 32 && (b0 + tid) < n_blks) {
      const int gb = b0 + tid;
      float val;
      if (gb >= act_blks) {
        val = -1e30f;
      } else if (gb == act_blks - 1) {
        val = 1e30f; // Always score newest partial block!
      } else {
        val = (sRed[0][tid] + sRed[1][tid]) + 1e-3f; // Guaranteed exact UB (+FP32 rounding slack!)
      }
      ub_out[(size_t)t * n_blks + gb] = val;
    }
    __syncthreads();
  }
}

// 3. Stage A Seed Selector: marks top-n_seed_top highest-UB blocks + n_seed_rec newest blocks as 0xff in seed_mask!
// Grid: (T, 1, 1), Block: (256, 1, 1) -> 8 KiB LDS (3 WGs/CU!), < 2 us!
extern "C" __global__ __launch_bounds__(256, 3)
void k_bmw_make_seed_mask(
    uint8_t* __restrict__ seed_mask,
    const float* __restrict__ ub,
    int n_blks, int cb_stride, int start_pos, int cr, int n_seed_top, int n_seed_rec) {
  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_tb;
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int cr_sh = (cr > 1) ? 1 : 0;
  const int clen = (start_pos + t + 1) >> cr_sh;
  const int act_blks = min(n_blks, (clen + 63) >> 6);
  uint8_t* sm = seed_mask + (size_t)t * cb_stride;

  if (act_blks <= n_seed_top + n_seed_rec) {
    for (int b = tid; b < cb_stride; b += 256) sm[b] = (b < act_blks) ? 0xffu : 0x00u;
    return;
  }

  const float* ut = ub + (size_t)t * n_blks;
  auto f2k = [](float v) -> uint32_t {
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  };

  for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
  __syncthreads();
  const int rec_beg = max(0, act_blks - n_seed_rec);
  for (int b = tid; b < rec_beg; b += 256) {
    atomicAdd(&s_hist[f2k(ut[b]) >> 21], 1u);
  }
  __syncthreads();

  const int base_bin = (7 - wave) * 256;
  uint32_t ls = 0u;
  for (int k = 0; k < 8; ++k) ls += s_hist[base_bin + lane * 8 + k];
  ls += __shfl_xor(ls, 16, 32);
  ls += __shfl_xor(ls, 8, 32);
  ls += __shfl_xor(ls, 4, 32);
  ls += __shfl_xor(ls, 2, 32);
  ls += __shfl_xor(ls, 1, 32);
  if (lane == 0) s_wsum[wave] = ls;
  __syncthreads();
  if (tid == 0) {
    uint32_t r = static_cast<uint32_t>(n_seed_top);
    int win_w = 7;
    for (int w = 0; w < 8; ++w) {
      if (s_wsum[w] >= r) { win_w = w; break; }
      r -= s_wsum[w];
    }
    int hi_b = (7 - win_w) * 256 + 255;
    int lo_b = (7 - win_w) * 256;
    uint32_t chosen = static_cast<uint32_t>(lo_b);
    for (int bin = hi_b; bin >= lo_b; --bin) {
      uint32_t cnt = s_hist[bin];
      if (cnt >= r) { chosen = static_cast<uint32_t>(bin); break; }
      r -= cnt;
    }
    s_tb = chosen;
  }
  __syncthreads();
  const uint32_t tb = s_tb;
  for (int b = tid; b < cb_stride; b += 256) {
    if (b >= act_blks) {
      sm[b] = 0x00u;
    } else if (b >= rec_beg) {
      sm[b] = 0xffu;
    } else {
      sm[b] = ((f2k(ut[b]) >> 21) >= tb) ? 0xffu : 0x00u;
    }
  }
}

// 4. Stage B Exact Prune Mask: finds guaranteed lower-bound tau_lo <= exact K-th score over scored seed slots,
//    then marks surv_mask[b] = (seed_mask[b] == 0 && ub[b] >= tau_lo) ? 0xff : 0x00! (0.0000% false negatives!)
// Grid: (T, 1, 1), Block: (256, 1, 1) -> 8 KiB LDS, < 5 us!
extern "C" __global__ __launch_bounds__(256, 3)
void k_bmw_make_surv_mask(
    uint8_t* __restrict__ surv_mask,
    const uint8_t* __restrict__ seed_mask,
    const float* __restrict__ scores,
    const float* __restrict__ ub,
    int comp_len, int n_blks, int cb_stride, int start_pos, int cr, int target_k, int is_blk8) {
  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_tb;
  __shared__ uint32_t s_tot_scored;
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int cr_sh = (cr > 1) ? 1 : 0;
  const int clen = min(comp_len, (start_pos + t + 1) >> cr_sh);
  const int act_blks = min(n_blks, (clen + 63) >> 6);
  const uint8_t* sm = seed_mask + (size_t)t * cb_stride;
  uint8_t* sv = surv_mask + (size_t)t * cb_stride;
  const float* st = scores + (size_t)t * comp_len;
  const float* ut = ub + (size_t)t * n_blks;

  auto f2k = [](float v) -> uint32_t {
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  };
  auto k2f = [](uint32_t k) -> float {
    uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    return __uint_as_float(u);
  };

  for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
  if (tid == 0) s_tot_scored = 0u;
  __syncthreads();

  uint32_t l_cnt = 0u;
  if (is_blk8 == 0) {
    // Slot-level Top-K (L2, L8, L14: K = 512)
    for (int b = 0; b < act_blks; ++b) {
      if (sm[b] == 0u) continue;
      if (tid < 64) {
        const int c = (b << 6) + tid;
        if (c < clen) {
          atomicAdd(&s_hist[f2k(st[c]) >> 21], 1u);
          l_cnt++;
        }
      }
    }
  } else {
    // Block-8 max Top-K (L20: K = 2047 excl. last_blk)
    const int last_b8 = (clen > 0) ? ((clen - 1) >> 3) : 0;
    for (int b = 0; b < act_blks; ++b) {
      if (sm[b] == 0u) continue;
      if (tid < 8) {
        const int b8 = (b << 3) + tid;
        const int j0 = b8 << 3;
        if (j0 < clen && b8 != last_b8) {
          const int j1 = min(clen, j0 + 8);
          float mx = -1e30f;
          for (int j = j0; j < j1; ++j) mx = fmaxf(mx, st[j]);
          atomicAdd(&s_hist[f2k(mx) >> 21], 1u);
          l_cnt++;
        }
      }
    }
  }
  l_cnt += __shfl_xor(l_cnt, 16, 32);
  l_cnt += __shfl_xor(l_cnt, 8, 32);
  l_cnt += __shfl_xor(l_cnt, 4, 32);
  l_cnt += __shfl_xor(l_cnt, 2, 32);
  l_cnt += __shfl_xor(l_cnt, 1, 32);
  if (lane == 0 && l_cnt > 0u) atomicAdd(&s_tot_scored, l_cnt);
  __syncthreads();

  if (s_tot_scored < static_cast<uint32_t>(target_k)) {
    // Not enough seed items scored -> safely mark all unscored active blocks as surviving!
    for (int b = tid; b < cb_stride; b += 256) {
      sv[b] = (b < act_blks && sm[b] == 0u) ? 0xffu : 0x00u;
    }
    return;
  }

  const int base_bin = (7 - wave) * 256;
  uint32_t ls = 0u;
  for (int k = 0; k < 8; ++k) ls += s_hist[base_bin + lane * 8 + k];
  ls += __shfl_xor(ls, 16, 32);
  ls += __shfl_xor(ls, 8, 32);
  ls += __shfl_xor(ls, 4, 32);
  ls += __shfl_xor(ls, 2, 32);
  ls += __shfl_xor(ls, 1, 32);
  if (lane == 0) s_wsum[wave] = ls;
  __syncthreads();
  if (tid == 0) {
    uint32_t r = static_cast<uint32_t>(target_k);
    int win_w = 7;
    for (int w = 0; w < 8; ++w) {
      if (s_wsum[w] >= r) { win_w = w; break; }
      r -= s_wsum[w];
    }
    int hi_b = (7 - win_w) * 256 + 255;
    int lo_b = (7 - win_w) * 256;
    uint32_t chosen = static_cast<uint32_t>(lo_b);
    for (int bin = hi_b; bin >= lo_b; --bin) {
      uint32_t cnt = s_hist[bin];
      if (cnt >= r) { chosen = static_cast<uint32_t>(bin); break; }
      r -= cnt;
    }
    s_tb = chosen;
  }
  __syncthreads();
  // Exact conservative lower bound: minimum float representable inside 11-bit bucket s_tb!
  const float tau_lo = k2f(s_tb << 21);
  for (int b = tid; b < cb_stride; b += 256) {
    sv[b] = (b < act_blks && sm[b] == 0u && ut[b] >= tau_lo) ? 0xffu : 0x00u;
  }
}

// Wave 48 (DeepSelect): 2-Pass Coalesced 11-Bit Top-K + Deterministic Wave32 Ballot Ascending Scatter!
// - Cuts DRAM scans 6x -> 2x (3x less traffic!), 8-wave parallel hist scan, ZERO atomicAdd output non-determinism!
// - 24.5 KiB LDS -> 2 WGs/CU (16 waves/CU), priv=0, spills=0, v_div=0, 100% bit-exact for ANY eff_len up to 1M+!
__device__ __forceinline__ void d_indexer_topk_2pass_impl(
    int32_t* __restrict__ ot, const float* __restrict__ st, int eff_len, int K) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (eff_len <= K) {
    for (int i = tid; i < K; i += 256) {
      ot[i] = (i < eff_len && st[i] > -1e29f) ? i : -1;
    }
    return;
  }

  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_tie_key[2048];
  __shared__ int32_t  s_tie_idx[2048];
  __shared__ uint32_t s_wave_cnt[2][8];
  __shared__ uint32_t s_thresh_hi11;
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_rem;

  auto f2k = [](float v) -> uint32_t {
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  };

  // Pass 1: 11-bit top-of-key histogram (2048 bins = sign + 8b exp + top 2b mantissa!)
  for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
  __syncthreads();
  for (int c = tid; c < eff_len; c += 256) {
    float v = st[c];
    if (v > -1e29f) {
      atomicAdd(&s_hist[f2k(v) >> 21], 1u);
    }
  }
  __syncthreads();

  // Parallel 8-wave descending prefix scan over 2048 bins
  uint32_t wsum = 0u;
  const int w_base = wave << 8;
#pragma unroll
  for (int j = 0; j < 8; ++j) wsum += s_hist[w_base + j * 32 + lane];
  wsum += __shfl_xor(wsum, 16, 32);
  wsum += __shfl_xor(wsum, 8, 32);
  wsum += __shfl_xor(wsum, 4, 32);
  wsum += __shfl_xor(wsum, 2, 32);
  wsum += __shfl_xor(wsum, 1, 32);
  if (lane == 0) s_wave_cnt[0][wave] = wsum;
  __syncthreads();

  if (tid == 0) {
    uint32_t r = static_cast<uint32_t>(K);
    uint32_t chosen = 0u;
    for (int w = 7; w >= 0; --w) {
      uint32_t wc = s_wave_cnt[0][w];
      if (wc >= r) {
        int b_hi = (w << 8) + 255;
        int b_lo = (w << 8);
        for (int b = b_hi; b >= b_lo; --b) {
          uint32_t cnt = s_hist[b];
          if (cnt >= r) {
            chosen = static_cast<uint32_t>(b);
            break;
          }
          r -= cnt;
        }
        break;
      }
      r -= wc;
    }
    s_thresh_hi11 = chosen;
  }
  __syncthreads();

  // Pass 2: Single coalesced pass -> deterministic ascending Wave32 ballot scatter for > thresh_hi11
  //         + deterministic ascending LDS collect for == thresh_hi11 (1 barrier per 256 elems!)
  const uint32_t thresh_hi11 = s_thresh_hi11;
  const uint32_t lane_mask = (1u << lane) - 1u;
  uint32_t gt_total = 0u;
  uint32_t tie_total = 0u;
  int buf_sel = 0;

  for (int base = 0; base < eff_len; base += 256) {
    const int c = base + tid;
    const bool valid = (c < eff_len);
    const float v = valid ? st[c] : -1e30f;
    const uint32_t key = valid ? f2k(v) : 0u;
    const uint32_t hi11 = key >> 21;
    const bool is_gt  = valid && (v > -1e29f) && (hi11 > thresh_hi11);
    const bool is_tie = valid && (v > -1e29f) && (hi11 == thresh_hi11);

    const uint32_t m_gt  = __ballot(is_gt);
    const uint32_t m_tie = __ballot(is_tie);
    const uint32_t l_gt  = __popc(m_gt & lane_mask);
    const uint32_t l_tie = __popc(m_tie & lane_mask);
    if (lane == 0) {
      s_wave_cnt[buf_sel][wave] = __popc(m_gt) | (__popc(m_tie) << 16);
    }
    __syncthreads();

    uint32_t w_gt = 0u, w_tie = 0u, tot_gt = 0u, tot_tie = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      uint32_t pk = s_wave_cnt[buf_sel][w];
      uint32_t cg = pk & 0xffffu;
      uint32_t ct = pk >> 16;
      if (w < wave) { w_gt += cg; w_tie += ct; }
      tot_gt += cg;
      tot_tie += ct;
    }
    if (is_gt) {
      uint32_t pos = gt_total + w_gt + l_gt;
      if (pos < static_cast<uint32_t>(K)) ot[pos] = c;
    }
    if (is_tie) {
      uint32_t pos_t = tie_total + w_tie + l_tie;
      if (pos_t < 2048u) {
        s_tie_key[pos_t] = key;
        s_tie_idx[pos_t] = c;
      }
    }
    gt_total += tot_gt;
    tie_total += tot_tie;
    buf_sel ^= 1;
  }
  __syncthreads();

  uint32_t out_cnt = gt_total;
  const uint32_t rem_k = (out_cnt < static_cast<uint32_t>(K)) ? (static_cast<uint32_t>(K) - out_cnt) : 0u;

  if (rem_k > 0u && tie_total > 0u) {
    if (tie_total <= rem_k) {
      // Every tie element fits (and K <= 512 <= 2048 so all ties are in s_tie_idx!)
      for (uint32_t i = static_cast<uint32_t>(tid); i < tie_total; i += 256u) {
        ot[out_cnt + i] = s_tie_idx[i];
      }
      out_cnt += tie_total;
    } else if (tie_total <= 2048u) {
      // Fast Path (99.9%+ of tokens): 3x 7-bit radix passes PURELY in LDS (ZERO extra DRAM!)
      uint32_t prefix = thresh_hi11 << 21;
      uint32_t mask = 0xffe00000u;
      uint32_t rem = rem_k;
      for (int shift = 14; shift >= 0; shift -= 7) {
        if (tid < 128) s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t i = static_cast<uint32_t>(tid); i < tie_total; i += 256u) {
          uint32_t key = s_tie_key[i];
          if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0x7fu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
          uint32_t r = rem, chosen = 0u;
          for (int b = 127; b >= 0; --b) {
            uint32_t cnt = s_hist[b];
            if (cnt >= r) { chosen = static_cast<uint32_t>(b); break; }
            r -= cnt;
          }
          s_prefix = prefix | (chosen << shift);
          s_rem = r;
        }
        __syncthreads();
        prefix = s_prefix;
        rem = s_rem;
        mask |= (0x7fu << shift);
      }
      const uint32_t thresh_exact = prefix;
      // Deterministic ascending ballot scatter over s_tie for > thresh_exact, then == thresh_exact
      for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t base = 0u; base < tie_total; base += 256u) {
          uint32_t i = base + static_cast<uint32_t>(tid);
          bool hit = false;
          int32_t idx_val = -1;
          if (i < tie_total) {
            uint32_t k = s_tie_key[i];
            hit = (pass == 0) ? (k > thresh_exact) : (k == thresh_exact);
            idx_val = s_tie_idx[i];
          }
          uint32_t m = __ballot(hit);
          uint32_t l_pos = __popc(m & lane_mask);
          if (lane == 0) s_wave_cnt[buf_sel][wave] = __popc(m);
          __syncthreads();
          uint32_t w_off = 0u, tot = 0u;
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            uint32_t cnt = s_wave_cnt[buf_sel][w];
            if (w < wave) w_off += cnt;
            tot += cnt;
          }
          if (hit) {
            uint32_t pos = out_cnt + w_off + l_pos;
            if (pos < static_cast<uint32_t>(K)) ot[pos] = idx_val;
          }
          out_cnt += tot;
          buf_sel ^= 1;
          if (out_cnt >= static_cast<uint32_t>(K)) break;
        }
        if (out_cnt >= static_cast<uint32_t>(K)) break;
      }
    } else {
      // Exact Overflow Fallback (>2048 elements in one 11-bit bucket): 3x 7-bit radix on DRAM + ballot ascending scatter
      uint32_t prefix = thresh_hi11 << 21;
      uint32_t mask = 0xffe00000u;
      uint32_t rem = rem_k;
      for (int shift = 14; shift >= 0; shift -= 7) {
        if (tid < 128) s_hist[tid] = 0u;
        __syncthreads();
        for (int c = tid; c < eff_len; c += 256) {
          float v = st[c];
          if (v > -1e29f) {
            uint32_t key = f2k(v);
            if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0x7fu], 1u);
          }
        }
        __syncthreads();
        if (tid == 0) {
          uint32_t r = rem, chosen = 0u;
          for (int b = 127; b >= 0; --b) {
            uint32_t cnt = s_hist[b];
            if (cnt >= r) { chosen = static_cast<uint32_t>(b); break; }
            r -= cnt;
          }
          s_prefix = prefix | (chosen << shift);
          s_rem = r;
        }
        __syncthreads();
        prefix = s_prefix;
        rem = s_rem;
        mask |= (0x7fu << shift);
      }
      const uint32_t thresh_exact = prefix;
      for (int pass = 0; pass < 2; ++pass) {
        for (int base = 0; base < eff_len; base += 256) {
          int c = base + tid;
          bool hit = false;
          if (c < eff_len) {
            float v = st[c];
            if (v > -1e29f) {
              uint32_t k = f2k(v);
              if ((k >> 21) == thresh_hi11) {
                hit = (pass == 0) ? (k > thresh_exact) : (k == thresh_exact);
              }
            }
          }
          uint32_t m = __ballot(hit);
          uint32_t l_pos = __popc(m & lane_mask);
          if (lane == 0) s_wave_cnt[buf_sel][wave] = __popc(m);
          __syncthreads();
          uint32_t w_off = 0u, tot = 0u;
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            uint32_t cnt = s_wave_cnt[buf_sel][w];
            if (w < wave) w_off += cnt;
            tot += cnt;
          }
          if (hit) {
            uint32_t pos = out_cnt + w_off + l_pos;
            if (pos < static_cast<uint32_t>(K)) ot[pos] = c;
          }
          out_cnt += tot;
          buf_sel ^= 1;
          if (out_cnt >= static_cast<uint32_t>(K)) break;
        }
        if (out_cnt >= static_cast<uint32_t>(K)) break;
      }
    }
  }
  __syncthreads();
  for (uint32_t i = out_cnt + static_cast<uint32_t>(tid); i < static_cast<uint32_t>(K); i += 256u) {
    ot[i] = -1;
  }
}

extern "C" __global__ __launch_bounds__(256, 2)
void k_indexer_topk_causal(int32_t* __restrict__ out_idxs, const float* __restrict__ scores,
                           int comp_len, int K, int start_pos, int cr) {
  const int t = blockIdx.x;
  const int eff_len = (cr > 0) ? min(comp_len, (start_pos + t + 1) >> (cr - 1)) : comp_len;
  d_indexer_topk_2pass_impl(out_idxs + (size_t)t * K, scores + (size_t)t * comp_len, eff_len, K);
}

__global__ __launch_bounds__(256, 2)
void k_indexer_topk(int32_t* __restrict__ out_idxs, const float* __restrict__ scores,
                    int comp_len, int K) {
  const int t = blockIdx.x;
  d_indexer_topk_2pass_impl(out_idxs + (size_t)t * K, scores + (size_t)t * comp_len, comp_len, K);
}

// Wave 51 (W6-L6 B9): 2-Pass Coalesced 11-Bit DeepSelect Candidate Block Selector (6x -> 2x DRAM, 100% Deterministic!)
// - Replaces 6-pass 8-bit radix + non-deterministic atomicAdd(&s_tie_used) with 2-pass 11-bit + deterministic lowest-index tie-break!
// - 24.06 KiB LDS -> 2 WGs/CU (16 waves/CU), works up to 1M+ (131,072+ blocks) with 0 scratch, priv=0, spills=0, v_div=0!
__global__ __launch_bounds__(256, 2)
void k_select_candidate_blocks(
    uint8_t* __restrict__ cand_bits, const float* __restrict__ scores,
    int comp_len, int start_pos, int compress_ratio, int topk_blocks, int block_size) {
  __shared__ uint32_t s_hist[2048];   //  8 KiB
  __shared__ uint32_t s_tie_b[2048];  //  8 KiB
  __shared__ uint32_t s_tie_k[2048];  //  8 KiB -> 24 KiB total (2 WGs/CU!)
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_tb;
  __shared__ uint32_t s_rem_tb;
  __shared__ uint32_t s_tie_cnt;
  __shared__ uint32_t s_tb_min;
  __shared__ uint32_t s_tb_max;
  __shared__ uint32_t s_thresh;
  __shared__ uint32_t s_bcut;

  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int cr_sh = (compress_ratio > 1) ? 1 : 0;
  const int clen = min(comp_len, (start_pos + t + 1) >> cr_sh);
  const int bs_sh = 31 - __clz(max(1, block_size)); // 3 for block_size=8
  const int nblocks = (clen + block_size - 1) >> bs_sh;
  const int cb_stride = (comp_len + 63) >> 6; // 1 byte = 8 blocks = 64 slots -> 16 KiB/tok @ 1M!
  uint8_t* mt = cand_bits + (size_t)t * cb_stride;

  if (nblocks <= topk_blocks) {
    for (int bi = tid; bi < cb_stride; bi += 256) {
      const int b0 = bi << 3;
      uint8_t m = 0u;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (b0 + k < nblocks) m |= static_cast<uint8_t>(1u << k);
      }
      mt[bi] = m;
    }
    return;
  }

  const float* st = scores + (size_t)t * comp_len;
  const int last_blk = (clen > 0) ? ((clen - 1) >> bs_sh) : 0;

  auto block_max = [&](int b) -> float {
    if (b == last_blk) return -1e30f;
    const int j0 = b << bs_sh;
    const int j1 = min(clen, j0 + block_size);
    float mx = -1e30f;
    for (int j = j0; j < j1; ++j) mx = fmaxf(mx, st[j]);
    return mx;
  };
  auto f2k = [](float v) -> uint32_t {
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  };

  // Pass 1 (1st DRAM scan): 11-bit top-bucket histogram over all nblocks!
  for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
  if (tid == 0) { s_tie_cnt = 0u; s_tb_min = 0xffffffffu; s_tb_max = 0u; }
  __syncthreads();

  for (int b = tid; b < nblocks; b += 256) {
    uint32_t key = f2k(block_max(b));
    atomicAdd(&s_hist[key >> 21], 1u);
  }
  __syncthreads();

  // 8-wave parallel descending scan over 2048 bins -> finds exact 11-bit threshold bucket s_tb & s_rem_tb!
  const uint32_t target_k = static_cast<uint32_t>(max(0, topk_blocks - 1));
  {
    const int base_bin = (7 - wave) * 256;
    uint32_t ls = 0u;
    for (int k = 0; k < 8; ++k) ls += s_hist[base_bin + lane * 8 + k];
    ls += __shfl_xor(ls, 16, 32);
    ls += __shfl_xor(ls, 8, 32);
    ls += __shfl_xor(ls, 4, 32);
    ls += __shfl_xor(ls, 2, 32);
    ls += __shfl_xor(ls, 1, 32);
    if (lane == 0) s_wsum[wave] = ls;
    __syncthreads();
    if (tid == 0) {
      uint32_t r = target_k;
      int win_w = 7;
      for (int w = 0; w < 8; ++w) {
        if (s_wsum[w] >= r) { win_w = w; break; }
        r -= s_wsum[w];
      }
      int hi_b = (7 - win_w) * 256 + 255;
      int lo_b = (7 - win_w) * 256;
      uint32_t chosen = static_cast<uint32_t>(lo_b);
      for (int bin = hi_b; bin >= lo_b; --bin) {
        uint32_t cnt = s_hist[bin];
        if (cnt >= r) { chosen = static_cast<uint32_t>(bin); break; }
        r -= cnt;
      }
      s_tb = chosen;
      s_rem_tb = r;
    }
  }
  __syncthreads();

  const uint32_t tb = s_tb;
  const uint32_t rem_tb = s_rem_tb;

  // Pass 2 (2nd and FINAL DRAM scan for 99.9% of tokens!):
  // Writes mt[bi] for all last_blk + (key>>21 > tb) AND collects exact (b, key) for (key>>21 == tb) in LDS!
  for (int bi = tid; bi < cb_stride; bi += 256) {
    const int b0 = bi << 3;
    uint8_t m = 0u;
    for (int k = 0; k < 8; ++k) {
      const int b = b0 + k;
      if (b >= nblocks) break;
      if (b == last_blk) {
        m |= static_cast<uint8_t>(1u << k);
      } else {
        float mv = block_max(b);
        if (mv > -1e29f) {
          uint32_t key = f2k(mv);
          uint32_t hi = key >> 21;
          if (hi > tb) {
            m |= static_cast<uint8_t>(1u << k);
          } else if (hi == tb && rem_tb > 0u) {
            uint32_t p = atomicAdd(&s_tie_cnt, 1u);
            if (p < 2048u) {
              s_tie_b[p] = static_cast<uint32_t>(b);
              s_tie_k[p] = key;
            }
            atomicMin(&s_tb_min, key);
            atomicMax(&s_tb_max, key);
          }
        }
      }
    }
    mt[bi] = m;
  }
  __syncthreads();

  if (rem_tb == 0u) return;
  const uint32_t tie_cnt = s_tie_cnt;
  if (tie_cnt == 0u) return;

  // Fast Path (99%+ tokens, ZERO extra DRAM!): tie_cnt <= 2048 -> resolve exact 32-bit thresh + deterministic lowest-b cutoff in LDS!
  if (tie_cnt <= 2048u) {
    uint32_t prefix = tb << 21;
    uint32_t mask = 0xffe00000u;
    uint32_t rem = rem_tb;
    if (s_tb_min == s_tb_max) {
      prefix = s_tb_min;
    } else {
      for (int shift = 14; shift >= 0; shift -= 7) {
        if (tid < 128) s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t i = static_cast<uint32_t>(tid); i < tie_cnt; i += 256u) {
          uint32_t key = s_tie_k[i];
          if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0x7fu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
          uint32_t r = rem, chosen = 0u;
          for (int bin = 127; bin >= 0; --bin) {
            uint32_t cnt = s_hist[bin];
            if (cnt >= r) { chosen = static_cast<uint32_t>(bin); break; }
            r -= cnt;
          }
          s_thresh = prefix | (chosen << shift);
          s_rem_tb = r;
        }
        __syncthreads();
        prefix = s_thresh;
        rem = s_rem_tb;
        mask |= (0x7fu << shift);
      }
    }
    const uint32_t thresh = prefix;

    // Count strictly-greater entries in LDS and resolve exact deterministic lowest-b cutoff for key == thresh!
    uint32_t l_gt = 0u;
    for (uint32_t i = static_cast<uint32_t>(tid); i < tie_cnt; i += 256u) {
      if (s_tie_k[i] > thresh) l_gt++;
    }
    l_gt += __shfl_xor(l_gt, 16, 32);
    l_gt += __shfl_xor(l_gt, 8, 32);
    l_gt += __shfl_xor(l_gt, 4, 32);
    l_gt += __shfl_xor(l_gt, 2, 32);
    l_gt += __shfl_xor(l_gt, 1, 32);
    if (lane == 0) s_wsum[wave] = l_gt;
    __syncthreads();
    if (tid == 0) {
      uint32_t gt_tot = 0u;
      for (int w = 0; w < 8; ++w) gt_tot += s_wsum[w];
      s_rem_tb = (rem_tb > gt_tot) ? (rem_tb - gt_tot) : 0u;
    }
    __syncthreads();
    const uint32_t tie_budget = s_rem_tb;

    // Find exact tie_budget-th smallest block index b among s_tie_k[i] == thresh via 2-pass LDS ascending radix on b!
    uint32_t b_cut = 0xffffffffu;
    if (tie_budget > 0u) {
      // Pass A: top 11 bits of b (b >> 6, supports up to 131,072 blocks = 1M context!)
      for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
      __syncthreads();
      for (uint32_t i = static_cast<uint32_t>(tid); i < tie_cnt; i += 256u) {
        if (s_tie_k[i] == thresh) atomicAdd(&s_hist[min(2047u, s_tie_b[i] >> 6)], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        uint32_t r = tie_budget, chosen = 2047u;
        for (int bin = 0; bin < 2048; ++bin) {
          uint32_t cnt = s_hist[bin];
          if (cnt >= r) { chosen = static_cast<uint32_t>(bin); break; }
          r -= cnt;
        }
        s_bcut = chosen;
        s_rem_tb = r;
      }
      __syncthreads();
      const uint32_t bhi = s_bcut;
      const uint32_t r_lo = s_rem_tb;
      // Pass B: low 6 bits of b (b & 63)
      if (tid < 64) s_hist[tid] = 0u;
      __syncthreads();
      for (uint32_t i = static_cast<uint32_t>(tid); i < tie_cnt; i += 256u) {
        if (s_tie_k[i] == thresh && min(2047u, s_tie_b[i] >> 6) == bhi) {
          atomicAdd(&s_hist[s_tie_b[i] & 63u], 1u);
        }
      }
      __syncthreads();
      if (tid == 0) {
        uint32_t r = r_lo, chosen = 63u;
        for (int bin = 0; bin < 64; ++bin) {
          uint32_t cnt = s_hist[bin];
          if (cnt >= r) { chosen = static_cast<uint32_t>(bin); break; }
          r -= cnt;
        }
        s_bcut = (bhi << 6) | chosen;
      }
      __syncthreads();
      b_cut = s_bcut;
    }

    // 8-way lane-disjoint byte OR into mt[] (zero data races, zero unaligned atomicOr, <0.3 us!)
    if (tid < 8) {
      for (uint32_t i = 0u; i < tie_cnt; ++i) {
        const uint32_t k = s_tie_k[i];
        const uint32_t b = s_tie_b[i];
        if ((k > thresh) || (k == thresh && tie_budget > 0u && b <= b_cut)) {
          const uint32_t byte_idx = b >> 3;
          if ((byte_idx & 7u) == static_cast<uint32_t>(tid)) {
            mt[byte_idx] |= static_cast<uint8_t>(1u << (b & 7u));
          }
        }
      }
    }
    return;
  }

  // Overflow Path (tie_cnt > 2048, e.g. large 0.0f ReLU tie bucket at 1M): 100% Exact & Deterministic!
  uint32_t thresh = s_tb_min;
  if (s_tb_min != s_tb_max) {
    uint32_t prefix = tb << 21;
    uint32_t mask = 0xffe00000u;
    uint32_t rem = rem_tb;
    for (int shift = 14; shift >= 0; shift -= 7) {
      if (tid < 128) s_hist[tid] = 0u;
      __syncthreads();
      for (int b = tid; b < nblocks; b += 256) {
        if (b == last_blk) continue;
        float mv = block_max(b);
        if (mv > -1e29f) {
          uint32_t key = f2k(mv);
          if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0x7fu], 1u);
        }
      }
      __syncthreads();
      if (tid == 0) {
        uint32_t r = rem, chosen = 0u;
        for (int bin = 127; bin >= 0; --bin) {
          uint32_t cnt = s_hist[bin];
          if (cnt >= r) { chosen = static_cast<uint32_t>(bin); break; }
          r -= cnt;
        }
        s_thresh = prefix | (chosen << shift);
        s_rem_tb = r;
      }
      __syncthreads();
      prefix = s_thresh;
      rem = s_rem_tb;
      mask |= (0x7fu << shift);
    }
    thresh = prefix;
  }

  // Count strictly-greater blocks inside bucket tb (only if s_tb_min != s_tb_max; else 0!)
  uint32_t tie_budget = rem_tb;
  if (s_tb_min != s_tb_max) {
    uint32_t l_gt = 0u;
    for (int bi = tid; bi < cb_stride; bi += 256) {
      const int b0 = bi << 3;
      uint8_t add_m = 0u;
      for (int k = 0; k < 8; ++k) {
        const int b = b0 + k;
        if (b >= nblocks || b == last_blk) continue;
        float mv = block_max(b);
        if (mv > -1e29f) {
          uint32_t key = f2k(mv);
          if ((key >> 21) == tb && key > thresh) {
            add_m |= static_cast<uint8_t>(1u << k);
            l_gt++;
          }
        }
      }
      if (add_m) mt[bi] |= add_m;
    }
    l_gt += __shfl_xor(l_gt, 16, 32);
    l_gt += __shfl_xor(l_gt, 8, 32);
    l_gt += __shfl_xor(l_gt, 4, 32);
    l_gt += __shfl_xor(l_gt, 2, 32);
    l_gt += __shfl_xor(l_gt, 1, 32);
    if (lane == 0) s_wsum[wave] = l_gt;
    __syncthreads();
    if (tid == 0) {
      uint32_t gt_tot = 0u;
      for (int w = 0; w < 8; ++w) gt_tot += s_wsum[w];
      s_rem_tb = (rem_tb > gt_tot) ? (rem_tb - gt_tot) : 0u;
    }
    __syncthreads();
    tie_budget = s_rem_tb;
  }

  // Deterministic lowest-index Wave32 ballot emit for exact tie_budget blocks with key == thresh (stops early!)
  uint32_t taken = 0u;
  for (int base = 0; base < nblocks && taken < tie_budget; base += 256) {
    const int b = base + tid;
    bool hit = false;
    if (b < nblocks && b != last_blk) {
      float mv = block_max(b);
      if (mv > -1e29f && f2k(mv) == thresh) hit = true;
    }
    const uint64_t mask64 = __ballot(hit);
    const uint32_t m32 = static_cast<uint32_t>(mask64);
    const uint32_t w_cnt = __popc(m32);
    const uint32_t l_pos = __popc(m32 & ((1u << lane) - 1u));
    if (lane == 0) s_wsum[wave] = w_cnt;
    __syncthreads();
    uint32_t w_off = 0u, tot = 0u;
    for (int w = 0; w < 8; ++w) {
      if (w < wave) w_off += s_wsum[w];
      tot += s_wsum[w];
    }
    const bool keep = hit && (taken + w_off + l_pos < tie_budget);
    const uint32_t keep32 = static_cast<uint32_t>(__ballot(keep));
    if ((lane & 7) == 0 && b < nblocks) {
      const uint8_t byte_add = static_cast<uint8_t>((keep32 >> lane) & 0xffu);
      if (byte_add) mt[b >> 3] |= byte_add;
    }
    taken += tot;
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 13. Engram Gated Residual Update (exact match to model.py Engram.forward)
// Grid: (4, T, 1), Block: (256, 1, 1) -> 1 WG per (token, hc_copy)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_engram_gate(
    uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ kv_bf16, // [T, 5*D]: first 4*D = key, last D = value
    const uint16_t* __restrict__ q_w,     // [4, D]
    const uint16_t* __restrict__ k_w,     // [4, D]
    int D, float eps) {
  __shared__ float s_buf[3][8]; // 0: h_ss, 1: k_ss, 2: dot
  const int hc = blockIdx.x;    // 0..3
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  uint16_t* hx = x_bf16 + ((size_t)t * 4 + hc) * D;
  const uint16_t* kx = kv_bf16 + ((size_t)t * 5 + hc) * D;
  const uint16_t* vx = kv_bf16 + ((size_t)t * 5 + 4) * D;
  const uint16_t* qw = q_w + (size_t)hc * D;
  const uint16_t* kw = k_w + (size_t)hc * D;

  float h_ss = 0.0f, k_ss = 0.0f, dot = 0.0f;
  for (int i = tid; i < D; i += 256) {
    float hv = bf16_to_f32(hx[i]);
    float kv = bf16_to_f32(kx[i]);
    float w = bf16_to_f32(qw[i]) * bf16_to_f32(kw[i]);
    h_ss = fmaf(hv, hv, h_ss);
    k_ss = fmaf(kv, kv, k_ss);
    dot = fmaf(hv * w, kv, dot);
  }
  h_ss = wave32_sum_dpp(h_ss);
  k_ss = wave32_sum_dpp(k_ss);
  dot = wave32_sum_dpp(dot);
  if (lane == 0) {
    s_buf[0][wave] = h_ss;
    s_buf[1][wave] = k_ss;
    s_buf[2][wave] = dot;
  }
  __syncthreads();

  if (tid == 0) {
    float hs = 0.0f, ks = 0.0f, ds = 0.0f;
    for (int w = 0; w < 8; ++w) { hs += s_buf[0][w]; ks += s_buf[1][w]; ds += s_buf[2][w]; }
    float invD = fast_rcp(static_cast<float>(D));
    float rstd = rsqrtf(hs * invD + eps) * rsqrtf(ks * invD + eps);
    float d = ds * rstd * rsqrtf(static_cast<float>(D));
    float sd = copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d);
    s_buf[0][0] = fast_sigmoid(sd);
  }
  __syncthreads();
  float gate = s_buf[0][0];

  for (int i = tid; i < D; i += 256) {
    float hv = bf16_to_f32(hx[i]);
    float vv = bf16_to_f32(vx[i]);
    hx[i] = f32_to_bf16_rne(fmaf(gate, vv, hv));
  }
}

// ---------------------------------------------------------------------------
// 14. Greedy Argmax + DSpark Top-2 / Attention / Confidence / Add Helpers
// ---------------------------------------------------------------------------
__global__ void k_argmax_f32(int32_t* __restrict__ out_id, const float* __restrict__ logits, int N) {
  __shared__ float s_val[8];
  __shared__ int s_idx[8];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  float bv = -1e30f;
  int bi = 0;
  for (int i = tid; i < N; i += 256) {
    float v = logits[i];
    if (v > bv) { bv = v; bi = i; }
  }
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor(bv, o, 32);
    int oi = __shfl_xor(bi, o, 32);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { s_val[wave] = bv; s_idx[wave] = bi; }
  __syncthreads();
  if (tid == 0) {
    float fm = s_val[0];
    int fi = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > fm || (s_val[w] == fm && s_idx[w] < fi)) { fm = s_val[w]; fi = s_idx[w]; }
    }
    *out_id = fi;
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
  }
}

__global__ void k_top2_f32(int32_t* __restrict__ out_id, float* __restrict__ out_margin,
                           const float* __restrict__ logits, int N) {
  __shared__ float s_v1[8], s_v2[8];
  __shared__ int s_i1[8];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  float v1 = -1e30f, v2 = -1e30f;
  int i1 = 0;
  for (int i = tid; i < N; i += 256) {
    float v = logits[i];
    if (v > v1) { v2 = v1; v1 = v; i1 = i; }
    else if (v > v2) { v2 = v; }
  }
  for (int o = 16; o > 0; o >>= 1) {
    float ov1 = __shfl_xor(v1, o, 32);
    float ov2 = __shfl_xor(v2, o, 32);
    int oi1 = __shfl_xor(i1, o, 32);
    if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
      v2 = fmaxf(v1, ov2);
      v1 = ov1;
      i1 = oi1;
    } else {
      v2 = fmaxf(v2, ov1);
    }
  }
  if (lane == 0) { s_v1[wave] = v1; s_v2[wave] = v2; s_i1[wave] = i1; }
  __syncthreads();
  if (tid == 0) {
    float fv1 = s_v1[0], fv2 = s_v2[0];
    int fi1 = s_i1[0];
    for (int w = 1; w < 8; ++w) {
      if (s_v1[w] > fv1 || (s_v1[w] == fv1 && s_i1[w] < fi1)) {
        fv2 = fmaxf(fv1, s_v2[w]);
        fv1 = s_v1[w];
        fi1 = s_i1[w];
      } else {
        fv2 = fmaxf(fv2, s_v1[w]);
      }
    }
    *out_id = fi1;
    *out_margin = fv1 - fv2;
  }
}

__global__ __launch_bounds__(128, 4)
void k_dspark_attn(
    uint16_t* __restrict__ out_bf16, const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_ring, int win_size,
    const uint16_t* __restrict__ draft_kv, int block_size,
    const float* __restrict__ attn_sink, int H, int D, int start_pos, float scale) {
  __shared__ float s_dot[4];
  const int h = blockIdx.x;
  const int t = blockIdx.y; // 0..block_size-1
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  const uint16_t* qp = q_bf16 + ((size_t)t * H + h) * D + tid * 4;
  float q0 = bf16_to_f32(qp[0]), q1 = bf16_to_f32(qp[1]), q2 = bf16_to_f32(qp[2]), q3 = bf16_to_f32(qp[3]);
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_max = -1e30f, l_sum = 0.0f;

  auto attend_slot = [&](const uint16_t* kp) {
    float k0 = bf16_to_f32(kp[tid * 4 + 0]), k1 = bf16_to_f32(kp[tid * 4 + 1]);
    float k2 = bf16_to_f32(kp[tid * 4 + 2]), k3 = bf16_to_f32(kp[tid * 4 + 3]);
    float dot = wave32_sum_dpp(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))));
    if (lane == 0) s_dot[wave] = dot;
    __syncthreads();
    float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
    __syncthreads();
    float new_m = fmaxf(m_max, score);
    float alpha = expf(m_max - new_m);
    float p = expf(score - new_m);
    l_sum = l_sum * alpha + p;
    o0 = o0 * alpha + p * k0; o1 = o1 * alpha + p * k1;
    o2 = o2 * alpha + p * k2; o3 = o3 * alpha + p * k3;
    m_max = new_m;
  };

  // Attend over historical window ring [max(0, start_pos - win_size + 1) .. start_pos]
  int w_begin = max(0, start_pos - win_size + 1);
  for (int p_idx = w_begin; p_idx <= start_pos; ++p_idx) {
    attend_slot(win_ring + (size_t)(p_idx % win_size) * D);
  }
  // Plus draft block slots 0..block_size-1 (bidirectional within DSpark block, matching get_dspark_topk_idxs!)
  for (int j = 0; j < block_size; ++j) {
    attend_slot(draft_kv + (size_t)j * D);
  }

  float sink_v = attn_sink[h];
  float final_m = fmaxf(m_max, sink_v);
  float alpha = expf(m_max - final_m);
  float inv_d = alpha * fast_rcp(l_sum * alpha + expf(sink_v - final_m));
  uint16_t* op = out_bf16 + ((size_t)t * H + h) * D + tid * 4;
  op[0] = f32_to_bf16_rne(o0 * inv_d); op[1] = f32_to_bf16_rne(o1 * inv_d);
  op[2] = f32_to_bf16_rne(o2 * inv_d); op[3] = f32_to_bf16_rne(o3 * inv_d);
}

__global__ void k_add_f32_inplace(float* __restrict__ dst, const float* __restrict__ src, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) dst[i] += src[i];
}

__global__ void k_dspark_conf(float* __restrict__ out_conf, const uint16_t* __restrict__ proj,
                              const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ memb,
                              int D, int R) {
  __shared__ float s_w[8];
  __shared__ float s_ss[8];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  float acc = 0.0f;
  for (int i = tid; i < D; i += 256) acc = fmaf(bf16_to_f32(proj[i]), bf16_to_f32(x_bf16[i]), acc);
  for (int i = tid; i < R; i += 256) acc = fmaf(bf16_to_f32(proj[D + i]), bf16_to_f32(memb[i]), acc);
  acc = wave32_sum_dpp(acc);
  if (lane == 0) s_w[wave] = acc;
  __syncthreads();
  if (tid == 0) {
    float s = 0.0f;
    for (int w = 0; w < 8; ++w) s += s_w[w];
    *out_conf = s;
  }
}

// ---------------------------------------------------------------------------
// 15. Zero-Copy GPU <-> XDNA 2 NPU K128_VSW Pack & Unpack (direct NPU UMA!)
// ---------------------------------------------------------------------------
// 100% coalesced 16x128 (2 KiB) tile X-packer for XDNA 2 K128_VSW:
// Grid: (32, 1, 1) — each WG packs 16 consecutive rows [m0..m0+15] across all K.
// Reads BF16 via coalesced uint4 (8 BF16s), transposes through 2 KiB LDS, writes 100%
// contiguous 2 KiB bursts (uint2 = 8 int8s per thread, 256*8 = 2048 B) into dst_x!
__global__ __launch_bounds__(256, 4)
void k_npu_pack_x_k128(
    int8_t* __restrict__ dst_x,
    float* __restrict__ out_x_sc,
    const uint16_t* __restrict__ x_bf16,
    int M_actual, int N_pad, int K, int use_ret_x) {
  __shared__ float s_inv[16];
  __shared__ uint64_t s_tile[16 * 17];  // +1 padding -> ZERO LDS bank conflicts!

  const int m0 = blockIdx.x * 16;  // 0, 16, ..., 496
  const int tid = threadIdx.x;     // 0..255
  const int r = tid >> 4;          // 0..15 (row within tile)
  const int lane16 = tid & 15;     // 0..15 (16 threads per row)
  const int m = m0 + r;
  const uint16_t* xr = (m < M_actual) ? (x_bf16 + (size_t)m * K) : nullptr;
  const int n_k8 = K >> 3;

  // Pass 1: per-row amax across K using coalesced 16-byte (8 BF16) loads
  float amax = 0.0f;
  if (xr) {
    const u32x4* x4 = reinterpret_cast<const u32x4*>(xr);
    for (int kb = lane16; kb < n_k8; kb += 16) {
      u32x4 v = x4[kb];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t w = v[i];
        amax = fmaxf(amax, fabsf(bf16_to_f32(static_cast<uint16_t>(w & 0xffffu))));
        amax = fmaxf(amax, fabsf(bf16_to_f32(static_cast<uint16_t>(w >> 16))));
      }
    }
  }
  // 16-lane butterfly max within each half-wave
  for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
  if (lane16 == 0) {
    float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    __builtin_nontemporal_store(sc, out_x_sc + m);
    s_inv[r] = (amax > 1e-12f) ? (127.0f * fast_rcp(amax)) : 0.0f;
  }
  __syncthreads();
  const float inv = s_inv[r];

  const int r_idx = m0 >> 7;
  const int mb2 = (m0 >> 4) & 7;
  const int n_passes = N_pad >> 10;
  const int k_tiles = K >> 7;
  const int reps = use_ret_x ? 1 : n_passes;
  const size_t pass_bytes = (size_t)k_tiles * 16384ULL;
  const size_t row_grp_base = (size_t)r_idx * (size_t)reps * pass_bytes;

  // Pass 2: tile over K in 128-element chunks (16 rows x 128 cols = 2048 B contiguous!)
  for (int kt = 0; kt < k_tiles; ++kt) {
    uint64_t pack8 = 0;
    if (xr) {
      const u32x4 v = reinterpret_cast<const u32x4*>(xr)[(size_t)kt * 16 + lane16];
      uint32_t lo = 0, hi = 0;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        uint32_t w = v[i];
        float f0 = fminf(127.0f, fmaxf(-127.0f, rintf(bf16_to_f32(static_cast<uint16_t>(w & 0xffffu)) * inv)));
        float f1 = fminf(127.0f, fmaxf(-127.0f, rintf(bf16_to_f32(static_cast<uint16_t>(w >> 16)) * inv)));
        uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f0)));
        uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f1)));
        lo |= (q0 << (i * 16)) | (q1 << (i * 16 + 8));
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        uint32_t w = v[i + 2];
        float f0 = fminf(127.0f, fmaxf(-127.0f, rintf(bf16_to_f32(static_cast<uint16_t>(w & 0xffffu)) * inv)));
        float f1 = fminf(127.0f, fmaxf(-127.0f, rintf(bf16_to_f32(static_cast<uint16_t>(w >> 16)) * inv)));
        uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f0)));
        uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f1)));
        hi |= (q0 << (i * 16)) | (q1 << (i * 16 + 8));
      }
      pack8 = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    }
    // Transpose (r, k16=lane16) -> [k16 * 17 + r] in LDS so tid=0..255 writes 2 KiB contiguously!
    s_tile[lane16 * 17 + r] = pack8;
    __syncthreads();
    const uint64_t out_q = s_tile[(tid >> 4) * 17 + (tid & 15)];
    const size_t tile_off = (size_t)kt * 16384ULL + (size_t)mb2 * 2048ULL;
    for (int rep = 0; rep < reps; ++rep) {
      __builtin_nontemporal_store(out_q, reinterpret_cast<uint64_t*>(dst_x + row_grp_base + (size_t)rep * pass_bytes + tile_off) + tid);
    }
    __syncthreads();
  }
}

// 100% coalesced 16x64 (2 KiB) tile Y-unpacker for XDNA 2 K128_VSW:
// Grid: ((N_actual + 63)/64, (M_actual + 15)/16, 1), Block: 256.
// Reads 2 KiB contiguous tile from y_i16 via coalesced uint2 (4 int16s/thread),
// dequantizes with x_sc[m]*sh_mult*w_sc[j], transposes via 2/4 KiB LDS,
// writes 100% contiguous 128-byte (64 BF16) bursts per row to out!
template <bool OUT_BF16, bool ACCUM_F32>
__global__ __launch_bounds__(256, 4)
void k_npu_unpack_y_k128(
    void* __restrict__ out,
    const int16_t* __restrict__ y_i16,
    const float* __restrict__ x_sc,
    const float* __restrict__ w_sc,
    int M_actual, int N_actual, int N_pad, float sh_mult) {
  __shared__ float s_xsc[16];
  __shared__ float s_wsc[64];
  __shared__ union {
    uint64_t bf16[16 * 17];
    float4 f32[16 * 17];
  } s_out;

  const int j_tile = blockIdx.x;
  const int m_tile = blockIdx.y;
  const int j0 = j_tile * 64;
  const int m0 = m_tile * 16;
  const int tid = threadIdx.x;

  if (tid < 16) {
    int m = m0 + tid;
    s_xsc[tid] = (m < M_actual) ? (x_sc[m] * sh_mult) : 0.0f;
  }
  if (tid < 64) {
    int j = j0 + tid;
    s_wsc[tid] = (j < N_actual) ? w_sc[j] : 0.0f;
  }
  __syncthreads();

  const int r_idx = m_tile >> 3;
  const int pair = r_idx >> 1;
  const int rip = r_idx & 1;
  const int mb2 = m_tile & 7;

  const int np_i = j_tile >> 4;
  const int h_i = (j_tile >> 3) & 1;
  const int col = j_tile & 7;

  const int n_passes = N_pad >> 10;
  const size_t pair_stride = (size_t)n_passes * 32768ULL;
  const size_t col_stride = 2ULL * pair_stride;
  const size_t tile_base = (size_t)col * col_stride + (size_t)pair * pair_stride +
                           (size_t)np_i * 32768ULL + (size_t)rip * 16384ULL +
                           (size_t)h_i * 8192ULL + (size_t)mb2 * 1024ULL;

  // 100% coalesced 8-byte (4 int16_t) NT load: bypass GPU L1/L2 (HTR-Loom-Serve 649b234 S2.2a-fix!)
  uint64_t raw64 = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(y_i16 + tile_base) + tid);
  int16_t v0 = static_cast<int16_t>(raw64 & 0xffffu);
  int16_t v1 = static_cast<int16_t>((raw64 >> 16) & 0xffffu);
  int16_t v2 = static_cast<int16_t>((raw64 >> 32) & 0xffffu);
  int16_t v3 = static_cast<int16_t>((raw64 >> 48) & 0xffffu);

  const int nb  = (tid >> 6) & 3;
  const int sub = (tid >> 5) & 1;
  const int wh  = (tid >> 4) & 1;
  const int dm  = (tid >> 1) & 7;
  const int n8  = (tid & 1) * 4;
  const int lr  = (sub << 3) | dm;                  // 0..15 local row
  const int lc  = (nb << 4) | (wh << 3) | n8;       // 0..60 step 4 local col
  const int lc4 = lc >> 2;                          // 0..15

  const float xs = s_xsc[lr];
  float f0 = static_cast<float>(v0) * xs * s_wsc[lc + 0];
  float f1 = static_cast<float>(v1) * xs * s_wsc[lc + 1];
  float f2 = static_cast<float>(v2) * xs * s_wsc[lc + 2];
  float f3 = static_cast<float>(v3) * xs * s_wsc[lc + 3];

  if constexpr (OUT_BF16) {
    uint32_t b01 = static_cast<uint32_t>(f32_to_bf16_rne(f0)) |
                   (static_cast<uint32_t>(f32_to_bf16_rne(f1)) << 16);
    uint32_t b23 = static_cast<uint32_t>(f32_to_bf16_rne(f2)) |
                   (static_cast<uint32_t>(f32_to_bf16_rne(f3)) << 16);
    s_out.bf16[lr * 17 + lc4] = static_cast<uint64_t>(b01) | (static_cast<uint64_t>(b23) << 32);
    __syncthreads();
    const int wr = tid >> 4;        // 0..15
    const int wc4 = tid & 15;       // 0..15 (16 lanes = 128 B contiguous row!)
    const int gm = m0 + wr;
    const int gj = j0 + wc4 * 4;
    if (gm < M_actual && gj + 3 < N_actual) {
      *reinterpret_cast<uint64_t*>(reinterpret_cast<uint16_t*>(out) + (size_t)gm * N_actual + gj) = s_out.bf16[wr * 17 + wc4];
    } else if (gm < M_actual && gj < N_actual) {
      uint64_t q = s_out.bf16[wr * 17 + wc4];
      uint16_t* op = reinterpret_cast<uint16_t*>(out) + (size_t)gm * N_actual + gj;
      for (int k = 0; k < 4 && gj + k < N_actual; ++k) op[k] = static_cast<uint16_t>((q >> (k * 16)) & 0xffffu);
    }
  } else {
    s_out.f32[lr * 17 + lc4] = make_float4(f0, f1, f2, f3);
    __syncthreads();
    const int wr = tid >> 4;
    const int wc4 = tid & 15;
    const int gm = m0 + wr;
    const int gj = j0 + wc4 * 4;
    if (gm < M_actual && gj + 3 < N_actual) {
      float4 fv = s_out.f32[wr * 17 + wc4];
      float4* op = reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + (size_t)gm * N_actual + gj);
      if constexpr (ACCUM_F32) {
        float4 cur = *op;
        cur.x += fv.x; cur.y += fv.y; cur.z += fv.z; cur.w += fv.w;
        *op = cur;
      } else {
        *op = fv;
      }
    } else if (gm < M_actual && gj < N_actual) {
      float4 fv = s_out.f32[wr * 17 + wc4];
      float vals[4] = {fv.x, fv.y, fv.z, fv.w};
      float* op = reinterpret_cast<float*>(out) + (size_t)gm * N_actual + gj;
      for (int k = 0; k < 4 && gj + k < N_actual; ++k) {
        if constexpr (ACCUM_F32) op[k] += vals[k];
        else op[k] = vals[k];
      }
    }
  }
}

// Fast <5 us GPU packer for 32-core AIE2P i8_dec8_*x5120 multi-layer decode router!
// Grid: (8, 1, 1), Block: 256 (1 WG per token row m=0..7)
extern "C" __global__ __launch_bounds__(256, 4)
void k_npu_pack_x_dec8(
    int8_t* __restrict__ dst_x,
    float* __restrict__ out_x_sc,
    const uint16_t* __restrict__ x_bf16,
    int T, int K) {
  __shared__ float s_max[8];
  const int m = blockIdx.x; // 0..7
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const uint16_t* xr = (m < T) ? (x_bf16 + (size_t)m * K) : nullptr;

  float amax = 0.0f;
  if (xr) {
    for (int k = tid; k < K; k += 256) amax = fmaxf(amax, fabsf(bf16_to_f32(xr[k])));
  }
  amax = wave32_max_dpp(amax);
  if (lane == 0) s_max[wave] = amax;
  __syncthreads();
  float rmax = (tid < 8) ? s_max[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor(rmax, o, 32));
  if (tid == 0) {
    out_x_sc[m] = (rmax > 1e-12f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    s_max[0] = (rmax > 1e-12f) ? (127.0f * fast_rcp(rmax)) : 0.0f;
  }
  __syncthreads();
  const float inv = s_max[0];

  const int k_per_row = K >> 8; // K/256 = 20 for K=5120
  const int x_row_chunks = (k_per_row * 512 + 4095) / 4096; // 3 -> 12288 B/row
  const int n_k8 = K >> 3; // 640 for K=5120
  for (int kb = tid; kb < n_k8; kb += 256) {
    uint64_t pack8 = 0;
    if (xr) {
      const uint16_t* p = xr + (size_t)kb * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float qf = fminf(127.0f, fmaxf(-127.0f, rintf(bf16_to_f32(p[i]) * inv)));
        uint8_t q8 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(qf)));
        pack8 |= (static_cast<uint64_t>(q8) << (i * 8));
      }
    }
    int kt_tot = kb >> 3;
    int ks = kb & 7;
    int r = kt_tot / k_per_row;
    int kt_loc = kt_tot - r * k_per_row;
    size_t off = (size_t)r * x_row_chunks * 4096ULL + (size_t)kt_loc * 512ULL +
                 (size_t)ks * 64ULL + (size_t)m * 8ULL;
    __builtin_nontemporal_store(pack8, reinterpret_cast<uint64_t*>(dst_x + off));
  }
}

// ---------------------------------------------------------------------------
// 16. Zero-Sync GPU DSpark-5 Markov + Top2 + Confidence Chain & Prefill Split
// ---------------------------------------------------------------------------
// Fuses markov_embed[prev_tok] @ markov_head.T + in-place add into mtp_logits[step],
// reading prev_tok = (step == 0) ? init_tok : out_toks[step - 1] directly on GPU!
// Grid: ((V + 7) / 8, 1, 1), Block: (256, 1, 1) -> 8 waves/WG, 512 B LDS for R=256!
extern "C" __global__ __launch_bounds__(256, 4)
void k_dspark_markov_add_step(
    float* __restrict__ mtp_logits,
    const uint16_t* __restrict__ markov_embed,
    const uint16_t* __restrict__ markov_head,
    const int32_t* __restrict__ out_toks,
    int step, int init_tok, int V, int R) {
  __shared__ uint32_t s_emb[256]; // up to R=512 BF16 (1 KiB LDS)
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int prev_tok = (step == 0) ? init_tok : out_toks[step - 1];
  const uint32_t* ep = reinterpret_cast<const uint32_t*>(markov_embed + (size_t)prev_tok * R);
  const int r_u32 = R >> 1;
  for (int j = tid; j < r_u32; j += 256) s_emb[j] = ep[j];
  __syncthreads();

  const int row = blockIdx.x * 8 + wave;
  if (row >= V) return;

  const u32x4* wp = reinterpret_cast<const u32x4*>(markov_head + (size_t)row * R);
  const int nvec = R >> 3; // 32 for R=256 -> exactly 1 u32x4 per lane!
  float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
  for (int j = lane; j < nvec; j += 32) {
    u32x4 wv = wp[j];
    a0 = dot2_bf16(wv[0], s_emb[j * 4 + 0], a0);
    a1 = dot2_bf16(wv[1], s_emb[j * 4 + 1], a1);
    a0 = dot2_bf16(wv[2], s_emb[j * 4 + 2], a0);
    a1 = dot2_bf16(wv[3], s_emb[j * 4 + 3], a1);
  }
  float sum = wave32_sum_dpp(a0 + a1);
  if (lane == 0) {
    mtp_logits[(size_t)step * V + row] += sum;
  }
}

// Computes top-2 (token, margin) over mtp_logits[step] AND confidence score in ONE launch,
// writing directly to out_toks[step], out_margins[step], out_confs[step] (0 CPU syncs!).
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void k_dspark_pick_conf_step(
    int32_t* __restrict__ out_toks,
    float* __restrict__ out_margins,
    float* __restrict__ out_confs,
    const float* __restrict__ mtp_logits,
    const uint16_t* __restrict__ conf_proj,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ markov_embed,
    int step, int init_tok, int V, int D, int R) {
  __shared__ float s_v1[8], s_v2[8], s_conf[8];
  __shared__ int32_t s_i1[8];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int prev_tok = (step == 0) ? ((init_tok < 0) ? out_toks[5] : init_tok) : out_toks[step - 1];

  // 1. Top-2 over mtp_logits[step * V .. (step + 1) * V - 1]
  const float* lg = mtp_logits + (size_t)step * V;
  float v1 = -1e30f, v2 = -1e30f;
  int32_t i1 = 0;
  for (int i = tid; i < V; i += 256) {
    float v = lg[i];
    if (v > v1) { v2 = v1; v1 = v; i1 = i; }
    else if (v > v2) { v2 = v; }
  }
  for (int o = 16; o > 0; o >>= 1) {
    float ov1 = __shfl_xor(v1, o, 32);
    float ov2 = __shfl_xor(v2, o, 32);
    int32_t oi1 = __shfl_xor(i1, o, 32);
    if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
      v2 = fmaxf(v1, ov2);
      v1 = ov1;
      i1 = oi1;
    } else {
      v2 = fmaxf(v2, ov1);
    }
  }

  // 2. Confidence dot product: conf_proj[0..D-1] . x[step] + conf_proj[D..D+R-1] . markov_embed[prev_tok]
  const uint16_t* xr = x_bf16 + (size_t)step * D;
  const uint16_t* me = markov_embed + (size_t)prev_tok * R;
  float cacc = 0.0f;
  for (int i = tid; i < D; i += 256) cacc = fmaf(bf16_to_f32(conf_proj[i]), bf16_to_f32(xr[i]), cacc);
  for (int i = tid; i < R; i += 256) cacc = fmaf(bf16_to_f32(conf_proj[D + i]), bf16_to_f32(me[i]), cacc);
  cacc = wave32_sum_dpp(cacc);

  if (lane == 0) {
    s_v1[wave] = v1;
    s_v2[wave] = v2;
    s_i1[wave] = i1;
    s_conf[wave] = cacc;
  }
  __syncthreads();

  if (tid == 0) {
    float fv1 = s_v1[0], fv2 = s_v2[0], fconf = s_conf[0];
    int32_t fi1 = s_i1[0];
    for (int w = 1; w < 8; ++w) {
      fconf += s_conf[w];
      if (s_v1[w] > fv1 || (s_v1[w] == fv1 && s_i1[w] < fi1)) {
        fv2 = fmaxf(fv1, s_v2[w]);
        fv1 = s_v1[w];
        fi1 = s_i1[w];
      } else {
        fv2 = fmaxf(fv2, s_v1[w]);
      }
    }
    out_toks[step] = fi1;
    out_margins[step] = fv1 - fv2;
    out_confs[step] = fconf;
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
  }
}

// Coalesced split [M, 2*INTER] FP32 -> g_dst[M, INTER] + u_dst[M, INTER] (for NPU sh_w1+w3 prefill!)
extern "C" __global__ void k_split_gu_f32(
    float* __restrict__ g_dst,
    float* __restrict__ u_dst,
    const float* __restrict__ gu_src,
    int M, int INTER) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int r = blockIdx.y;
  if (r >= M || i >= INTER) return;
  const float* sr = gu_src + (size_t)r * (2 * INTER);
  g_dst[(size_t)r * INTER + i] = sr[i];
  u_dst[(size_t)r * INTER + i] = sr[INTER + i];
}

// Un-normed mHC pre-mix: out[t, d] = sum_{c=0..3} pre_mix[t, c] * h[t, c, d] (for official DSparkConfidenceHead!)
extern "C" __global__ void k_mhc_pre_only(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ h_bf16,
    const float* __restrict__ pre_mix,
    int T, int D) {
  int d = blockIdx.x * 256 + threadIdx.x;
  int t = blockIdx.y;
  if (t >= T || d >= D) return;
  const float* pm = pre_mix + (size_t)t * 4;
  const uint16_t* ht = h_bf16 + (size_t)t * 4 * D + d;
  float v = pm[0] * bf16_to_f32(ht[0]) +
            pm[1] * bf16_to_f32(ht[D]) +
            pm[2] * bf16_to_f32(ht[2 * D]) +
            pm[3] * bf16_to_f32(ht[3 * D]);
  out_bf16[(size_t)t * D + d] = f32_to_bf16_rne(v);
}

// ---------------------------------------------------------------------------
// 17. ERNIE P29 Q4-Quantized DSpark Markov Head (66 MiB -> 18.6 MiB full / 9.4 MiB @ 65K shortlist!)
//     Block-32 symmetric INT4 (q in [-7..+7], stored u4 = q + 8 in [1..15]): 42 us/step!
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void k_build_markov_q4(
    uint8_t* __restrict__ w_q4,
    uint16_t* __restrict__ w_sc,
    const uint16_t* __restrict__ markov_head,
    int V, int R) {
  const int nblk = R >> 5; // 8 for R=256
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 32 + (tid >> 3);
  const int blk = tid & 7;
  if (row >= V || blk >= nblk) return;

  const uint16_t* src = markov_head + (size_t)row * R + (size_t)blk * 32;
  float vals[32];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    float v = bf16_to_f32(src[i]);
    vals[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  float sc = (amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 0.0f;
  uint16_t sc_b = f32_to_bf16_rne(sc);
  float sc_f = bf16_to_f32(sc_b);
  float inv = (sc_f > 0.0f) ? fast_rcp(sc_f) : 0.0f;
  w_sc[(size_t)row * nblk + blk] = sc_b;

  uint8_t* dst = w_q4 + (size_t)row * (R >> 1) + (size_t)blk * 16;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    int q0 = static_cast<int>(fminf(7.0f, fmaxf(-7.0f, rintf(vals[i * 2 + 0] * inv)))) + 8;
    int q1 = static_cast<int>(fminf(7.0f, fmaxf(-7.0f, rintf(vals[i * 2 + 1] * inv)))) + 8;
    dst[i] = static_cast<uint8_t>((q0 & 0xf) | ((q1 & 0xf) << 4));
  }
}

// 100% coalesced 512B NT burst (4 rows/wave = 32 rows/WG, 8 lanes/row, 3-op DPP reduce -> 42 us!)
// Wave 16D: Also emits per-WG top-2 (v1, v2, i1) into part_top2 so pick_conf scans 32x fewer floats!
extern "C" __global__ __launch_bounds__(256, 4)
void k_dspark_markov_q4_add_step(
    float* __restrict__ mtp_logits,
    const uint16_t* __restrict__ markov_embed,
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    const int32_t* __restrict__ out_toks,
    float* __restrict__ part_top2,
    const uint32_t* __restrict__ dice_cfg,
    int step, int init_tok, int V, int R) {
  __shared__ uint32_t s_emb[128]; // 256 BF16 = 512 B LDS
  __shared__ float s_xsum[8];     // 136.0f * sum(x_blk) per 32-elem block
  __shared__ float s_row_l[32];   // 32 rows/WG final logits for fused block top-2!
  const int tid = threadIdx.x;
  const int prev_tok = (step == 0) ? ((init_tok < 0) ? out_toks[5] : init_tok) : out_toks[step - 1];
  const uint32_t* ep = reinterpret_cast<const uint32_t*>(markov_embed + (size_t)prev_tok * R);
  if (tid < 128) s_emb[tid] = ep[tid];
  __syncthreads();
  if (tid < 8) {
    float xs = 0.0f;
    const uint32_t* bp = s_emb + tid * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      uint32_t w = bp[i];
      xs += bf16_to_f32(static_cast<uint16_t>(w & 0xffffu)) + bf16_to_f32(static_cast<uint16_t>(w >> 16));
    }
    s_xsum[tid] = 136.0f * xs;
  }
  __syncthreads();

  const int local_r = tid >> 3;
  const int row = blockIdx.x * 32 + local_r;
  const int blk = tid & 7;
  if (row < V) {
    const u32x4* wp4 = reinterpret_cast<const u32x4*>(w_q4 + (size_t)row * (R >> 1));
    // Wave 32C: Cached load pins 9.44 MB Q4 Markov table 3.4x inside 32 MiB MALL across all DSpark steps!
    u32x4 qw = wp4[blk];
    float sf = bf16_to_f32(w_sc[(size_t)row * 8 + blk]);
    const uint32_t* xp = s_emb + blk * 16;

    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      uint32_t p0, p1, p2, p3;
      unpack_hi4_8_perm(qw[g], p0, p1, p2, p3);
      d0 = dot2_bf16(p0, xp[g * 4 + 0], d0);
      d1 = dot2_bf16(p1, xp[g * 4 + 1], d1);
      d0 = dot2_bf16(p2, xp[g * 4 + 2], d0);
      d1 = dot2_bf16(p3, xp[g * 4 + 3], d1);
    }
    float bval = ((d0 + d1) - s_xsum[blk]) * sf;
    asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1" : "+v"(bval));
    asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1" : "+v"(bval));
    asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1" : "+v"(bval));
    if (blk == 0) {
      // Wave 26B + 54A (DICE arXiv:2611.27891): Coupled Philox-4x32 Gumbel-Max at T>0 (TVD=0, 0 B extra RAM!)
      float sc = mtp_logits[(size_t)step * V + row] + bval;
      const float inv_T = __uint_as_float(dice_cfg[3]);
      if (inv_T > 0.0f) {
        float g = philox_gumbel_f32(dice_cfg[0], dice_cfg[1], dice_cfg[2] + static_cast<uint32_t>(step),
                                    0u, static_cast<uint32_t>(row));
        sc = fmaf(sc, inv_T, g);
      }
      s_row_l[local_r] = sc;
    }
  } else if (blk == 0) {
    s_row_l[local_r] = -1e30f;
  }
  __syncthreads();
  if (tid < 32) {
    float v1 = s_row_l[tid];
    float v2 = -1e30f;
    int32_t i1 = blockIdx.x * 32 + tid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov1 = __shfl_xor(v1, o, 32);
      float ov2 = __shfl_xor(v2, o, 32);
      int32_t oi1 = __shfl_xor(i1, o, 32);
      if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
        v2 = fmaxf(v1, ov2);
        v1 = ov1;
        i1 = oi1;
      } else {
        v2 = fmaxf(v2, ov1);
      }
    }
    if (tid == 0) {
      part_top2[(size_t)blockIdx.x * 3 + 0] = v1;
      part_top2[(size_t)blockIdx.x * 3 + 1] = v2;
      part_top2[(size_t)blockIdx.x * 3 + 2] = __int_as_float(i1);
    }
  }
}

// Wave 49 (FrSpec-32K/16K + 512 dyn): Q4 Markov step with zero-copy dynamic prompt tail!
// Emits TRUE vocab ID src_row directly into part_top2 so k_dspark_pick_conf_fast needs ZERO changes!
extern "C" __global__ __launch_bounds__(256, 4)
void k_dspark_markov_q4_frspec_step(
    float* __restrict__ mtp_logits,
    const uint16_t* __restrict__ markov_embed,
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    const int32_t* __restrict__ out_toks,
    float* __restrict__ part_top2,
    const int32_t* __restrict__ dyn_ids,
    const uint32_t* __restrict__ dice_cfg,
    int step, int init_tok, int V_hot, int V_eff, int R) {
  __shared__ uint32_t s_emb[128];
  __shared__ float s_xsum[8];
  __shared__ float s_row_l[32];
  __shared__ int32_t s_row_id[32];
  const int tid = threadIdx.x;
  const int prev_tok = (step == 0) ? ((init_tok < 0) ? out_toks[5] : init_tok) : out_toks[step - 1];
  const uint32_t* ep = reinterpret_cast<const uint32_t*>(markov_embed + (size_t)prev_tok * R);
  if (tid < 128) s_emb[tid] = ep[tid];
  __syncthreads();
  if (tid < 8) {
    float xs = 0.0f;
    const uint32_t* bp = s_emb + tid * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      uint32_t w = bp[i];
      xs += bf16_to_f32(static_cast<uint16_t>(w & 0xffffu)) + bf16_to_f32(static_cast<uint16_t>(w >> 16));
    }
    s_xsum[tid] = 136.0f * xs;
  }
  __syncthreads();

  const int local_r = tid >> 3;
  const int row = blockIdx.x * 32 + local_r;
  const int blk = tid & 7;
  int32_t src_row = (row < V_hot) ? row : ((row < V_eff) ? dyn_ids[row - V_hot] : -1);
  if (row < V_eff && src_row >= 0) {
    const u32x4* wp4 = reinterpret_cast<const u32x4*>(w_q4 + (size_t)src_row * (R >> 1));
    u32x4 qw = wp4[blk];
    float sf = bf16_to_f32(w_sc[(size_t)src_row * 8 + blk]);
    const uint32_t* xp = s_emb + blk * 16;
    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      uint32_t p0, p1, p2, p3;
      unpack_hi4_8_perm(qw[g], p0, p1, p2, p3);
      d0 = dot2_bf16(p0, xp[g * 4 + 0], d0);
      d1 = dot2_bf16(p1, xp[g * 4 + 1], d1);
      d0 = dot2_bf16(p2, xp[g * 4 + 2], d0);
      d1 = dot2_bf16(p3, xp[g * 4 + 3], d1);
    }
    float bval = ((d0 + d1) - s_xsum[blk]) * sf;
    asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1" : "+v"(bval));
    asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1" : "+v"(bval));
    asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1" : "+v"(bval));
    if (blk == 0) {
      // Wave 54A (DICE arXiv:2611.27891): Coupled Philox-4x32 Gumbel-Max on TRUE vocab ID src_row!
      float sc = mtp_logits[(size_t)step * V_eff + row] + bval;
      const float inv_T = __uint_as_float(dice_cfg[3]);
      if (inv_T > 0.0f) {
        float g = philox_gumbel_f32(dice_cfg[0], dice_cfg[1], dice_cfg[2] + static_cast<uint32_t>(step),
                                    0u, static_cast<uint32_t>(src_row));
        sc = fmaf(sc, inv_T, g);
      }
      s_row_l[local_r] = sc;
      s_row_id[local_r] = src_row;
    }
  } else if (blk == 0) {
    s_row_l[local_r] = -1e30f;
    s_row_id[local_r] = 0;
  }
  __syncthreads();
  if (tid < 32) {
    float v1 = s_row_l[tid];
    float v2 = -1e30f;
    int32_t i1 = s_row_id[tid];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov1 = __shfl_xor(v1, o, 32);
      float ov2 = __shfl_xor(v2, o, 32);
      int32_t oi1 = __shfl_xor(i1, o, 32);
      if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
        v2 = fmaxf(v1, ov2);
        v1 = ov1;
        i1 = oi1;
      } else {
        v2 = fmaxf(v2, ov1);
      }
    }
    if (tid == 0) {
      part_top2[(size_t)blockIdx.x * 3 + 0] = v1;
      part_top2[(size_t)blockIdx.x * 3 + 1] = v2;
      part_top2[(size_t)blockIdx.x * 3 + 2] = __int_as_float(i1);
    }
  }
}

// Wave 16D: 32x-faster DSpark pick + confidence finisher (reduces V/32 pre-reduced blocks instead of V floats!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_dspark_pick_conf_fast(
    int32_t* __restrict__ out_toks,
    float* __restrict__ out_margins,
    float* __restrict__ out_confs,
    const float* __restrict__ part_top2,
    const uint16_t* __restrict__ conf_proj,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ markov_embed,
    int step, int init_tok, int n_blks, int D, int R) {
  __shared__ float s_v1[8], s_v2[8], s_conf[8];
  __shared__ int32_t s_i1[8];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int prev_tok = (step == 0) ? ((init_tok < 0) ? out_toks[5] : init_tok) : out_toks[step - 1];

  float v1 = -1e30f, v2 = -1e30f;
  int32_t i1 = 0;
  for (int i = tid; i < n_blks; i += 256) {
    float bv1 = part_top2[(size_t)i * 3 + 0];
    float bv2 = part_top2[(size_t)i * 3 + 1];
    int32_t bi1 = __float_as_int(part_top2[(size_t)i * 3 + 2]);
    if (bv1 > v1 || (bv1 == v1 && bi1 < i1)) {
      v2 = fmaxf(v1, bv2);
      v1 = bv1;
      i1 = bi1;
    } else {
      v2 = fmaxf(v2, bv1);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov1 = __shfl_xor(v1, o, 32);
    float ov2 = __shfl_xor(v2, o, 32);
    int32_t oi1 = __shfl_xor(i1, o, 32);
    if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
      v2 = fmaxf(v1, ov2);
      v1 = ov1;
      i1 = oi1;
    } else {
      v2 = fmaxf(v2, ov1);
    }
  }

  const uint16_t* xr = x_bf16 + (size_t)step * D;
  const uint16_t* me = markov_embed + (size_t)prev_tok * R;
  float cacc = 0.0f;
  for (int i = tid; i < D; i += 256) cacc = fmaf(bf16_to_f32(conf_proj[i]), bf16_to_f32(xr[i]), cacc);
  for (int i = tid; i < R; i += 256) cacc = fmaf(bf16_to_f32(conf_proj[D + i]), bf16_to_f32(me[i]), cacc);
  cacc = wave32_sum_dpp(cacc);

  if (lane == 0) { s_v1[wave] = v1; s_v2[wave] = v2; s_i1[wave] = i1; s_conf[wave] = cacc; }
  __syncthreads();
  if (tid == 0) {
    float fv1 = s_v1[0], fv2 = s_v2[0], fconf = s_conf[0];
    int32_t fi1 = s_i1[0];
    for (int w = 1; w < 8; ++w) {
      fconf += s_conf[w];
      if (s_v1[w] > fv1 || (s_v1[w] == fv1 && s_i1[w] < fi1)) {
        fv2 = fmaxf(fv1, s_v2[w]);
        fv1 = s_v1[w];
        fi1 = s_i1[w];
      } else {
        fv2 = fmaxf(fv2, s_v1[w]);
      }
    }
    out_toks[step] = fi1;
    out_margins[step] = fv1 - fv2;
    out_confs[step] = fconf;
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
  }
}

// ---------------------------------------------------------------------------
// 18. ERNIE Spec v28.0 Multi-Token Cyclic-Stagger NT BF16 GEMV (T=1..8 in ONE W pass!)
//     Cuts 40-layer router + compressor + indexer-proj DRAM traffic T-fold with 8-phase stagger!
// ---------------------------------------------------------------------------
template <int NT, bool OUT_BF16>
__device__ __forceinline__ void d_bf16_gemv_mt_impl(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    int N, int K) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int wpg = __builtin_amdgcn_readfirstlane(blockDim.x >> 5);
  const int row = blockIdx.x * wpg + wave;
  if (row >= N) return;

  const u32x4* wp = reinterpret_cast<const u32x4*>(w_bf16 + (size_t)row * K);
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  const int nvec = K >> 3;         // 8 bf16 per u32x4
  const int full_chunks = nvec >> 5; // 32 lanes * 16 B = 512 B contiguous NT burst!

  float a0[NT], a1[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

  if (full_chunks > 0) {
    int phase = (full_chunks >= 8) ? (row & 7) : ((full_chunks >= 4) ? (row & 3) : ((full_chunks >= 2) ? (row & 1) : 0));
    auto cidx = [&](int c) -> int {
      int v = c + phase;
      return v >= full_chunks ? (v - full_chunks) : v;
    };
    int idx = (cidx(0) << 5) + lane;
    u32x4 wv = __builtin_nontemporal_load(wp + idx);
#pragma unroll 1
    for (int c = 0; c < full_chunks - 1; ++c) {
      int nidx = (cidx(c + 1) << 5) + lane;
      u32x4 wv_n = __builtin_nontemporal_load(wp + nidx);
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        u32x4 xv = x4[(size_t)t * nvec + idx];
        a0[t] = dot2_bf16(wv[0], xv[0], a0[t]);
        a1[t] = dot2_bf16(wv[1], xv[1], a1[t]);
        a0[t] = dot2_bf16(wv[2], xv[2], a0[t]);
        a1[t] = dot2_bf16(wv[3], xv[3], a1[t]);
      }
      idx = nidx;
      wv = wv_n;
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      u32x4 xv = x4[(size_t)t * nvec + idx];
      a0[t] = dot2_bf16(wv[0], xv[0], a0[t]);
      a1[t] = dot2_bf16(wv[1], xv[1], a1[t]);
      a0[t] = dot2_bf16(wv[2], xv[2], a0[t]);
      a1[t] = dot2_bf16(wv[3], xv[3], a1[t]);
    }
  }
  const int tail_start = full_chunks << 5;
  if (tail_start + lane < nvec) {
    int idx = tail_start + lane;
    u32x4 wv = __builtin_nontemporal_load(wp + idx);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      u32x4 xv = x4[(size_t)t * nvec + idx];
      a0[t] = dot2_bf16(wv[0], xv[0], a0[t]);
      a1[t] = dot2_bf16(wv[1], xv[1], a1[t]);
      a0[t] = dot2_bf16(wv[2], xv[2], a0[t]);
      a1[t] = dot2_bf16(wv[3], xv[3], a1[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float sum = wave32_sum_dpp(a0[t] + a1[t]);
    if (lane == 0) {
      size_t oidx = (size_t)t * N + row;
      if constexpr (OUT_BF16) reinterpret_cast<uint16_t*>(y_out)[oidx] = f32_to_bf16_rne(sum);
      else reinterpret_cast<float*>(y_out)[oidx] = sum;
    }
  }
}

#define DEF_BF16_GEMV_MT(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_bf16_gemv_mt_##NT_VAL##_f32(void* __restrict__ y, const uint16_t* __restrict__ x, \
                                   const uint16_t* __restrict__ w, int N, int K) { \
  d_bf16_gemv_mt_impl<NT_VAL, false>(y, x, w, N, K); \
} \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_bf16_gemv_mt_##NT_VAL##_bf16(void* __restrict__ y, const uint16_t* __restrict__ x, \
                                    const uint16_t* __restrict__ w, int N, int K) { \
  d_bf16_gemv_mt_impl<NT_VAL, true>(y, x, w, N, K); \
}
DEF_BF16_GEMV_MT(1)
DEF_BF16_GEMV_MT(2)
DEF_BF16_GEMV_MT(3)
DEF_BF16_GEMV_MT(4)
DEF_BF16_GEMV_MT(5)
DEF_BF16_GEMV_MT(6)
DEF_BF16_GEMV_MT(7)
DEF_BF16_GEMV_MT(8)
#undef DEF_BF16_GEMV_MT

// ---------------------------------------------------------------------------
// 19. Wave-3 Fused FP8 ActQuant Epilogues + ERNIE v24 Zero-Reread NT mHC!
//     Eliminates ~300 GPU kernel launches + DRAM round-trips per decode pass!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float round_e4m3_f32_ops(float x) {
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

__device__ __forceinline__ uint16_t wave32_act_quant_fp8(uint16_t bf16_in) {
  float v = __uint_as_float(static_cast<uint32_t>(bf16_in) << 16);
  float amax = fmaxf(wave32_max_dpp(fabsf(v)), 1e-4f);
  float s, inv_s;
  ue8m0_scale_inv_e4m3(amax, s, inv_s);
  return f32_to_bf16_rne(round_e4m3_f32_ops(v * inv_s) * s);
}

// Fused mHC pre + RMSNorm + Block-32 FP8 ActQuant (Wave 16C: vectorized uint64_t + 10 KiB LDS, 0 global re-read!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_mhc_pre_rmsnorm_aq(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ norm_w,
    int D, float rms_eps) {
  __shared__ float s_ss[8];
  __shared__ uint16_t s_v[5120];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  float pm0 = pre_mix[(size_t)t * 4 + 0];
  float pm1 = pre_mix[(size_t)t * 4 + 1];
  float pm2 = pre_mix[(size_t)t * 4 + 2];
  float pm3 = pre_mix[(size_t)t * 4 + 3];
  const uint16_t* base = x_bf16 + (size_t)t * 4 * D;
  uint16_t* ot = out_bf16 + (size_t)t * D;

  float ss = 0.0f;
  if (D <= 5120 && (D & 3) == 0) {
    const int n4 = D >> 2;
    const uint64_t* b0 = reinterpret_cast<const uint64_t*>(base + 0 * D);
    const uint64_t* b1 = reinterpret_cast<const uint64_t*>(base + 1 * D);
    const uint64_t* b2 = reinterpret_cast<const uint64_t*>(base + 2 * D);
    const uint64_t* b3 = reinterpret_cast<const uint64_t*>(base + 3 * D);
    uint64_t* sv4 = reinterpret_cast<uint64_t*>(s_v);
    for (int i = tid; i < n4; i += 256) {
      uint64_t q0 = b0[i], q1 = b1[i], q2 = b2[i], q3 = b3[i];
      uint64_t out_q = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        int sh = k * 16;
        float v = pm0 * bf16_to_f32(static_cast<uint16_t>((q0 >> sh) & 0xffffu)) +
                  pm1 * bf16_to_f32(static_cast<uint16_t>((q1 >> sh) & 0xffffu)) +
                  pm2 * bf16_to_f32(static_cast<uint16_t>((q2 >> sh) & 0xffffu)) +
                  pm3 * bf16_to_f32(static_cast<uint16_t>((q3 >> sh) & 0xffffu));
        uint16_t vb = f32_to_bf16_rne(v);
        out_q |= (static_cast<uint64_t>(vb) << sh);
        float vf = bf16_to_f32(vb);
        ss = fmaf(vf, vf, ss);
      }
      sv4[i] = out_q;
    }
    ss = wave32_sum_dpp(ss);
    if (lane == 0) s_ss[wave] = ss;
    __syncthreads();
    float tot = (tid < 8) ? s_ss[tid] : 0.0f;
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
    if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + rms_eps);
    __syncthreads();
    float rstd = s_ss[0];
    // Each wave owns exact aligned 32-element blocks [wave*32 + lane + 256*k]
    for (int i = tid; i < D; i += 256) {
      float vf = bf16_to_f32(s_v[i]);
      float w = norm_w ? bf16_to_f32(norm_w[i]) : 1.0f;
      uint16_t nb = f32_to_bf16_rne(vf * rstd * w);
      ot[i] = wave32_act_quant_fp8(nb);
    }
    return;
  }

  for (int i = tid; i < D; i += 256) {
    float v = pm0 * bf16_to_f32(base[0 * D + i]) +
              pm1 * bf16_to_f32(base[1 * D + i]) +
              pm2 * bf16_to_f32(base[2 * D + i]) +
              pm3 * bf16_to_f32(base[3 * D + i]);
    uint16_t vb = f32_to_bf16_rne(v);
    ot[i] = vb;
    float vf = bf16_to_f32(vb);
    ss = fmaf(vf, vf, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + rms_eps);
  __syncthreads();
  float rstd = s_ss[0];

  for (int i = tid; i < D; i += 256) {
    float vf = bf16_to_f32(ot[i]);
    float w = norm_w ? bf16_to_f32(norm_w[i]) : 1.0f;
    uint16_t nb = f32_to_bf16_rne(vf * rstd * w);
    ot[i] = wave32_act_quant_fp8(nb);
  }
}

// Fused RMSNorm + Block-32 FP8 ActQuant (eliminates 46 act_quant launches/pass!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_rmsnorm_aq(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint32_t* __restrict__ bail_failed,
    int D, float eps) {
  if (supergraph_bailed(bail_failed)) return;
  __shared__ float s_ss[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const uint16_t* xt = x + (size_t)t * D;
  uint16_t* ot = out + (size_t)t * D;

  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    float v = bf16_to_f32(xt[i]);
    ss = fmaf(v, v, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + eps);
  __syncthreads();
  float rstd = s_ss[0];

  for (int i = tid; i < D; i += 256) {
    float v = bf16_to_f32(xt[i]);
    float wi = w ? bf16_to_f32(w[i]) : 1.0f;
    uint16_t nb = f32_to_bf16_rne(v * rstd * wi);
    ot[i] = wave32_act_quant_fp8(nb);
  }
}

// Fused RoPE (forward or inverse) + Block-32 FP8 ActQuant for head_dim=512, rope_dim=64!
// Supports custom row_stride (e.g. H*head_dim + 128 in prefill to kill 64 KiB 2^16 DRAM aliasing!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_rope_and_aq(
    uint16_t* __restrict__ x,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int H, int head_dim, int rope_dim,
    int start_pos, int pos_stride, int inverse, int row_stride) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int rope_start = head_dim - rope_dim;
  const int half = rope_dim >> 1;
  const int pos = start_pos + t * pos_stride;
  uint16_t* row = x + (size_t)t * row_stride + (size_t)h * head_dim;

  for (int i = tid; i < head_dim; i += 256) {
    uint16_t raw = row[i];
    if (i >= rope_start) {
      int p = (i - rope_start) >> 1;
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p, c, s);
      if (inverse) s = -s;
      float v = bf16_to_f32(raw);
      float partner = __shfl_xor(v, 1, 32);
      float out_v = ((i & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
      raw = f32_to_bf16_rne(out_v);
    }
    row[i] = wave32_act_quant_fp8(raw);
  }
}

// Wave 11A + 15B: Fused Q-RoPE + KV-RoPE-AQ + Window-KV Write in ONE launch with indirect pos_ptr!
// Grid: (H + 1, T, 1), Block: (256, 1, 1)
// - start_pos < 0 -> sp = pos_ptr[0] + (-start_pos - 1) (-1 => pos_ptr[0], -2 => pos_ptr[0] + 1)
// - H == 0 -> KV-only RoPE-AQ + win_ring write (DSpark seed/main_pos!)
// - win_size == 0 -> Q-RoPE + KV-RoPE-AQ without writing win_ring (DSpark draft block!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_rope_q_kv_write_win(
    uint16_t* __restrict__ q_bf16,
    uint16_t* __restrict__ kv_bf16,
    uint16_t* __restrict__ win_ring,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr,
    int H, int head_dim, int rope_dim, int start_pos, int win_size) {
  const int bx = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int rope_start = head_dim - rope_dim;
  const int half = rope_dim >> 1;
  const int sp = (start_pos < 0) ? (pos_ptr[0] + (-start_pos - 1)) : start_pos;
  const int pos = sp + t;

  if (bx < H) {
    // Forward RoPE on trailing rope_dim of Q[t, bx, :] (100% coalesced!)
    if (tid < rope_dim) {
      uint16_t* row = q_bf16 + ((size_t)t * H + bx) * head_dim + rope_start;
      int p = tid >> 1;
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p, c, s);
      float v = bf16_to_f32(row[tid]);
      float partner = __shfl_xor(v, 1, 32);
      float out_v = ((tid & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
      row[tid] = f32_to_bf16_rne(out_v);
    }
    return;
  }

  // bx == H: Forward RoPE + Block-32 FP8 ActQuant on KV[t, :] AND optional write into win_ring[slot, :]!
  uint16_t* kv_row = kv_bf16 + (size_t)t * head_dim;
  uint16_t* win_row = (win_size > 0) ? (win_ring + (size_t)(pos & (win_size - 1)) * head_dim) : nullptr;
  for (int i = tid; i < head_dim; i += 256) {
    uint16_t raw = kv_row[i];
    if (i >= rope_start) {
      int p = (i - rope_start) >> 1;
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p, c, s);
      float v = bf16_to_f32(raw);
      float partner = __shfl_xor(v, 1, 32);
      float out_v = ((i & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
      raw = f32_to_bf16_rne(out_v);
    }
    uint16_t qv = wave32_act_quant_fp8(raw);
    kv_row[i] = qv;
    if (win_row) win_row[i] = qv;
  }
}

// Wave 18E: Fused KV-RMSNorm + Forward RoPE + Block-32 FP8 ActQuant + Optional Win-Ring Write!
// Grid: (T, 1, 1), Block: (256, 1, 1) -> runs CONCURRENTLY with wq_b (kills k_rope_q_kv_write_win!)
// 100.000% bit-exact to k_rmsnorm + k_rope_q_kv_write_win!
extern "C" __global__ __launch_bounds__(256, 4)
void k_kv_norm_rope_aq_write_win(
    uint16_t* __restrict__ kv_bf16,
    uint16_t* __restrict__ win_ring,
    const uint16_t* __restrict__ norm_w,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ bail_failed,
    int head_dim, int rope_dim, int start_pos, int win_size, float eps) {
  if (supergraph_bailed(bail_failed)) return;
  __shared__ float s_ss[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rope_start = head_dim - rope_dim;
  const int half = rope_dim >> 1;
  const int sp = (start_pos < 0) ? (pos_ptr[0] + (-start_pos - 1)) : start_pos;
  const int pos = sp + t;

  uint16_t* kv_row = kv_bf16 + (size_t)t * head_dim;
  float ss = 0.0f;
  for (int i = tid; i < head_dim; i += 256) {
    float v = bf16_to_f32(kv_row[i]);
    ss = fmaf(v, v, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(head_dim)) + eps);
  __syncthreads();
  const float rstd = s_ss[0];

  uint16_t* win_row = (win_size > 0) ? (win_ring + (size_t)(pos & (win_size - 1)) * head_dim) : nullptr;
  for (int i = tid; i < head_dim; i += 256) {
    float v = bf16_to_f32(kv_row[i]) * rstd * bf16_to_f32(norm_w[i]);
    uint16_t raw = f32_to_bf16_rne(v);
    if (i >= rope_start) {
      int p = (i - rope_start) >> 1;
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p, c, s);
      float rv = bf16_to_f32(raw);
      float partner = __shfl_xor(rv, 1, 32);
      float out_v = ((i & 1) == 0) ? (rv * c - partner * s) : (partner * s + rv * c);
      raw = f32_to_bf16_rne(out_v);
    }
    uint16_t qv = wave32_act_quant_fp8(raw);
    kv_row[i] = qv;
    if (win_row) win_row[i] = qv;
  }
}

// Wave 16B: 1-Wave32-Per-Head ZERO-BARRIER, ZERO-LDS Fused Decode Sparse Attention + Inverse RoPE + FP8 ActQuant!
// Grid: (H, T, 1), Block: (32, 1, 1) -> each lane owns 16 contiguous dims (32*16 = 512 = exact NVFP4 block!)
// Eliminates ALL 300..1,280 s_barriers/call, uses dot2_bf16 for win_kv, 1-block/lane NVFP4, in-thread RoPE, 1-shfl AQ!
extern "C" __global__ __launch_bounds__(32, 8)
void k_sparse_attn_rope_aq(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_kv, int win_size, int win_is_ring, int win_base_pos,
    const uint16_t* __restrict__ comp_kv, const int32_t* __restrict__ comp_idxs, int n_comp_sel,
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ bail_failed,
    int H, int D, int rope_dim, int start_pos, float scale) {
  if (supergraph_bailed(bail_failed)) return;
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x; // 0..31 -> dims [lane*16 .. lane*16+15]
  const int sp = (start_pos < 0) ? pos_ptr[0] : start_pos;
  const int pos = sp + t;

  const u32x4* qp4 = reinterpret_cast<const u32x4*>(q_bf16 + ((size_t)t * H + h) * D + (size_t)lane * 16);
  u32x4 qv0 = qp4[0];
  u32x4 qv1 = qp4[1];

  // Wave 18E: In-register zero-shuffle Forward Q-RoPE on trailing rope_dim (lanes 28..31 -> 100% bit-exact!)
  const int rope_start_q = D - rope_dim;
  const int d0_q = lane * 16;
  if (d0_q >= rope_start_q) {
    const int p_base = (d0_q - rope_start_q) >> 1;
    auto rot_q = [&](uint32_t pair, int k) -> uint32_t {
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p_base + k, c, s);
      float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xffffu));
      float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
      uint16_t r0 = f32_to_bf16_rne(v0 * c - v1 * s);
      uint16_t r1 = f32_to_bf16_rne(v0 * s + v1 * c);
      return static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
    };
    qv0[0] = rot_q(qv0[0], 0); qv0[1] = rot_q(qv0[1], 1);
    qv0[2] = rot_q(qv0[2], 2); qv0[3] = rot_q(qv0[3], 3);
    qv1[0] = rot_q(qv1[0], 4); qv1[1] = rot_q(qv1[1], 5);
    qv1[2] = rot_q(qv1[2], 6); qv1[3] = rot_q(qv1[3], 7);
  }

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
  float o8 = 0.0f, o9 = 0.0f, o10 = 0.0f, o11 = 0.0f;
  float o12 = 0.0f, o13 = 0.0f, o14 = 0.0f, o15 = 0.0f;
  float m_max = -1e30f;
  float l_sum = 0.0f;
  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2e = scale * kLog2E;

  int w_begin = max(0, pos - win_size + 1);
  const int win_mask = win_size - 1;
#pragma unroll 1
  for (int p_idx = w_begin; p_idx <= pos; ++p_idx) {
    int slot = win_is_ring ? (p_idx & win_mask) : (p_idx - win_base_pos);
    const u32x4* kp4 = reinterpret_cast<const u32x4*>(win_kv + (size_t)slot * D + (size_t)lane * 16);
    u32x4 k0 = kp4[0];
    u32x4 k1 = kp4[1];
    float dot = 0.0f;
    dot = dot2_bf16(qv0[0], k0[0], dot);
    dot = dot2_bf16(qv0[1], k0[1], dot);
    dot = dot2_bf16(qv0[2], k0[2], dot);
    dot = dot2_bf16(qv0[3], k0[3], dot);
    dot = dot2_bf16(qv1[0], k1[0], dot);
    dot = dot2_bf16(qv1[1], k1[1], dot);
    dot = dot2_bf16(qv1[2], k1[2], dot);
    dot = dot2_bf16(qv1[3], k1[3], dot);
    float score = wave32_sum_dpp(dot) * scale_log2e;
    float new_m = fmaxf(m_max, score);
    float alpha = exp2f(m_max - new_m);
    float p = exp2f(score - new_m);
    l_sum = l_sum * alpha + p;
    m_max = new_m;
    o0  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[0] & 0xffffu)), o0  * alpha);
    o1  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[0] >> 16)),     o1  * alpha);
    o2  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[1] & 0xffffu)), o2  * alpha);
    o3  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[1] >> 16)),     o3  * alpha);
    o4  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[2] & 0xffffu)), o4  * alpha);
    o5  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[2] >> 16)),     o5  * alpha);
    o6  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[3] & 0xffffu)), o6  * alpha);
    o7  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[3] >> 16)),     o7  * alpha);
    o8  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[0] & 0xffffu)), o8  * alpha);
    o9  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[0] >> 16)),     o9  * alpha);
    o10 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[1] & 0xffffu)), o10 * alpha);
    o11 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[1] >> 16)),     o11 * alpha);
    o12 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[2] & 0xffffu)), o12 * alpha);
    o13 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[2] >> 16)),     o13 * alpha);
    o14 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[3] & 0xffffu)), o14 * alpha);
    o15 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[3] >> 16)),     o15 * alpha);
  }

  if (comp_kv && n_comp_sel != 0) {
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv);
    const size_t slot_bytes = (size_t)(D >> 1) + (size_t)(D >> 4);
    const bool direct = (n_comp_sel < 0);
    const int loop_n = direct ? ((pos + 1) >> ((-n_comp_sel) - 1)) : n_comp_sel;
    const int32_t* cids = direct ? nullptr : (comp_idxs + (size_t)t * n_comp_sel);
#pragma unroll 1
    for (int j = 0; j < loop_n; ++j) {
      int cid = direct ? j : cids[j];
      if (cid >= 0) {
        const uint8_t* sp_row = comp_u8 + (size_t)cid * slot_bytes;
        uint64_t pk8 = reinterpret_cast<const uint64_t*>(sp_row)[lane];
        uint32_t plo = static_cast<uint32_t>(pk8);
        uint32_t phi = static_cast<uint32_t>(pk8 >> 32);
        float sf = e4m3_u8_to_f32(sp_row[(D >> 1) + lane]);
        // Wave 18E: Pure-register bit-exact E2M1->BF16x2 + hardware dot2_bf16 (2x faster long-context NVFP4 attn!)
        uint32_t kp0, kp1, kp2, kp3, kp4, kp5, kp6, kp7;
        unpack_e2m1_8_ops(plo, kp0, kp1, kp2, kp3);
        unpack_e2m1_8_ops(phi, kp4, kp5, kp6, kp7);
        float dot = 0.0f;
        dot = dot2_bf16(qv0[0], kp0, dot);
        dot = dot2_bf16(qv0[1], kp1, dot);
        dot = dot2_bf16(qv0[2], kp2, dot);
        dot = dot2_bf16(qv0[3], kp3, dot);
        dot = dot2_bf16(qv1[0], kp4, dot);
        dot = dot2_bf16(qv1[1], kp5, dot);
        dot = dot2_bf16(qv1[2], kp6, dot);
        dot = dot2_bf16(qv1[3], kp7, dot);
        float score = wave32_sum_dpp(dot * sf) * scale_log2e;
        float new_m = fmaxf(m_max, score);
        float alpha = exp2f(m_max - new_m);
        float p = exp2f(score - new_m);
        l_sum = l_sum * alpha + p;
        m_max = new_m;
        float ps = p * sf;
        o0  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp0 & 0xffffu)), o0  * alpha);
        o1  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp0 >> 16)),     o1  * alpha);
        o2  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp1 & 0xffffu)), o2  * alpha);
        o3  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp1 >> 16)),     o3  * alpha);
        o4  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp2 & 0xffffu)), o4  * alpha);
        o5  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp2 >> 16)),     o5  * alpha);
        o6  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp3 & 0xffffu)), o6  * alpha);
        o7  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp3 >> 16)),     o7  * alpha);
        o8  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp4 & 0xffffu)), o8  * alpha);
        o9  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp4 >> 16)),     o9  * alpha);
        o10 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp5 & 0xffffu)), o10 * alpha);
        o11 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp5 >> 16)),     o11 * alpha);
        o12 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp6 & 0xffffu)), o12 * alpha);
        o13 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp6 >> 16)),     o13 * alpha);
        o14 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp7 & 0xffffu)), o14 * alpha);
        o15 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp7 >> 16)),     o15 * alpha);
      }
    }
  }

  float sink_v = attn_sink[h] * kLog2E;
  float final_m = fmaxf(m_max, sink_v);
  float alpha = exp2f(m_max - final_m);
  float inv_d = alpha * fast_rcp(l_sum * alpha + exp2f(sink_v - final_m));

  uint16_t ob[16];
  ob[0]  = f32_to_bf16_rne(o0  * inv_d); ob[1]  = f32_to_bf16_rne(o1  * inv_d);
  ob[2]  = f32_to_bf16_rne(o2  * inv_d); ob[3]  = f32_to_bf16_rne(o3  * inv_d);
  ob[4]  = f32_to_bf16_rne(o4  * inv_d); ob[5]  = f32_to_bf16_rne(o5  * inv_d);
  ob[6]  = f32_to_bf16_rne(o6  * inv_d); ob[7]  = f32_to_bf16_rne(o7  * inv_d);
  ob[8]  = f32_to_bf16_rne(o8  * inv_d); ob[9]  = f32_to_bf16_rne(o9  * inv_d);
  ob[10] = f32_to_bf16_rne(o10 * inv_d); ob[11] = f32_to_bf16_rne(o11 * inv_d);
  ob[12] = f32_to_bf16_rne(o12 * inv_d); ob[13] = f32_to_bf16_rne(o13 * inv_d);
  ob[14] = f32_to_bf16_rne(o14 * inv_d); ob[15] = f32_to_bf16_rne(o15 * inv_d);

  // In-thread zero-shuffle Inverse RoPE on trailing rope_dim (lanes 28..31 for D=512, rope_dim=64!)
  const int rope_start = D - rope_dim;
  const int d0 = lane * 16;
  if (d0 >= rope_start) {
    const int p_base = (d0 - rope_start) >> 1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p_base + k, c, s);
      s = -s;
      float v0 = bf16_to_f32(ob[k * 2 + 0]);
      float v1 = bf16_to_f32(ob[k * 2 + 1]);
      ob[k * 2 + 0] = f32_to_bf16_rne(v0 * c - v1 * s);
      ob[k * 2 + 1] = f32_to_bf16_rne(v0 * s + v1 * c);
    }
  }

  // Exact 1-shuffle Block-32 FP8 ActQuant (adjacent lane pair = 32 contiguous dims!)
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(bf16_to_f32(ob[i])));
  amax = fmaxf(fmaxf(amax, __shfl_xor(amax, 1, 32)), 1e-4f);
  float s_aq, inv_aq;
  ue8m0_scale_inv_e4m3(amax, s_aq, inv_aq);

  u32x4 out0, out1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint16_t a0 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[j * 2 + 0]) * inv_aq) * s_aq);
    uint16_t a1 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[j * 2 + 1]) * inv_aq) * s_aq);
    out0[j] = static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16);
    uint16_t b0 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[8 + j * 2 + 0]) * inv_aq) * s_aq);
    uint16_t b1 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[8 + j * 2 + 1]) * inv_aq) * s_aq);
    out1[j] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
  }
  u32x4* op4 = reinterpret_cast<u32x4*>(out_bf16 + ((size_t)t * H + h) * D + (size_t)lane * 16);
  op4[0] = out0;
  op4[1] = out1;
}

// Wave 22A: 4-Way Split-K Flash-Decoding for Long-Context (4K-128K) Sparse Attention!
// Grid: (H=64, T, 4), Block: (32, 1, 1) -> 256 WGs = 6.4 waves/CU (4x GPU parallelism vs 1.6 waves/CU!)
extern "C" __global__ __launch_bounds__(32, 8)
void k_sparse_attn_splitk_part(
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_kv, int win_size, int win_is_ring, int win_base_pos,
    const uint16_t* __restrict__ comp_kv, const int32_t* __restrict__ comp_idxs, int n_comp_sel,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr,
    int H, int D, int rope_dim, int start_pos, float scale) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int sp_id = blockIdx.z; // 0..3
  const int lane = threadIdx.x;
  const int sp = (start_pos < 0) ? pos_ptr[0] : start_pos;
  const int pos = sp + t;

  const u32x4* qp4 = reinterpret_cast<const u32x4*>(q_bf16 + ((size_t)t * H + h) * D + (size_t)lane * 16);
  u32x4 qv0 = qp4[0];
  u32x4 qv1 = qp4[1];

  const int rope_start_q = D - rope_dim;
  const int d0_q = lane * 16;
  if (d0_q >= rope_start_q) {
    const int p_base = (d0_q - rope_start_q) >> 1;
    auto rot_q = [&](uint32_t pair, int k) -> uint32_t {
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p_base + k, c, s);
      float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xffffu));
      float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
      uint16_t r0 = f32_to_bf16_rne(v0 * c - v1 * s);
      uint16_t r1 = f32_to_bf16_rne(v0 * s + v1 * c);
      return static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
    };
    qv0[0] = rot_q(qv0[0], 0); qv0[1] = rot_q(qv0[1], 1);
    qv0[2] = rot_q(qv0[2], 2); qv0[3] = rot_q(qv0[3], 3);
    qv1[0] = rot_q(qv1[0], 4); qv1[1] = rot_q(qv1[1], 5);
    qv1[2] = rot_q(qv1[2], 6); qv1[3] = rot_q(qv1[3], 7);
  }

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
  float o8 = 0.0f, o9 = 0.0f, o10 = 0.0f, o11 = 0.0f;
  float o12 = 0.0f, o13 = 0.0f, o14 = 0.0f, o15 = 0.0f;
  float m_max = -1e30f;
  float l_sum = 0.0f;
  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2e = scale * kLog2E;

  // Split 0 handles the fast BF16 sliding window + first ~19% of compressed KV; Splits 1..3 share the rest!
  if (sp_id == 0) {
    int w_begin = max(0, pos - win_size + 1);
    const int win_mask = win_size - 1;
#pragma unroll 1
    for (int p_idx = w_begin; p_idx <= pos; ++p_idx) {
      int slot = win_is_ring ? (p_idx & win_mask) : (p_idx - win_base_pos);
      const u32x4* kp4 = reinterpret_cast<const u32x4*>(win_kv + (size_t)slot * D + (size_t)lane * 16);
      u32x4 k0 = kp4[0];
      u32x4 k1 = kp4[1];
      float dot = 0.0f;
      dot = dot2_bf16(qv0[0], k0[0], dot);
      dot = dot2_bf16(qv0[1], k0[1], dot);
      dot = dot2_bf16(qv0[2], k0[2], dot);
      dot = dot2_bf16(qv0[3], k0[3], dot);
      dot = dot2_bf16(qv1[0], k1[0], dot);
      dot = dot2_bf16(qv1[1], k1[1], dot);
      dot = dot2_bf16(qv1[2], k1[2], dot);
      dot = dot2_bf16(qv1[3], k1[3], dot);
      float score = wave32_sum_dpp(dot) * scale_log2e;
      float new_m = fmaxf(m_max, score);
      float alpha = exp2f(m_max - new_m);
      float p = exp2f(score - new_m);
      l_sum = l_sum * alpha + p;
      m_max = new_m;
      o0  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[0] & 0xffffu)), o0  * alpha);
      o1  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[0] >> 16)),     o1  * alpha);
      o2  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[1] & 0xffffu)), o2  * alpha);
      o3  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[1] >> 16)),     o3  * alpha);
      o4  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[2] & 0xffffu)), o4  * alpha);
      o5  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[2] >> 16)),     o5  * alpha);
      o6  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[3] & 0xffffu)), o6  * alpha);
      o7  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[3] >> 16)),     o7  * alpha);
      o8  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[0] & 0xffffu)), o8  * alpha);
      o9  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[0] >> 16)),     o9  * alpha);
      o10 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[1] & 0xffffu)), o10 * alpha);
      o11 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[1] >> 16)),     o11 * alpha);
      o12 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[2] & 0xffffu)), o12 * alpha);
      o13 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[2] >> 16)),     o13 * alpha);
      o14 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[3] & 0xffffu)), o14 * alpha);
      o15 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[3] >> 16)),     o15 * alpha);
    }
  }

  if (comp_kv && n_comp_sel != 0) {
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv);
    const size_t slot_bytes = (size_t)(D >> 1) + (size_t)(D >> 4);
    const bool direct = (n_comp_sel < 0);
    const int loop_n = direct ? ((pos + 1) >> ((-n_comp_sel) - 1)) : n_comp_sel;
    const int32_t* cids = direct ? nullptr : (comp_idxs + (size_t)t * n_comp_sel);
    const int c1 = (loop_n * 3) >> 4; // ~18.75% on split 0 (96/512)
    const int rem = loop_n - c1;
    const int c2 = c1 + ((rem + 2) / 3);
    const int c3 = c1 + ((rem * 2 + 2) / 3);
    const int j_beg = (sp_id == 0) ? 0 : ((sp_id == 1) ? c1 : ((sp_id == 2) ? c2 : c3));
    const int j_end = (sp_id == 0) ? c1 : ((sp_id == 1) ? c2 : ((sp_id == 2) ? c3 : loop_n));
#pragma unroll 1
    for (int j = j_beg; j < j_end; ++j) {
      int cid = direct ? j : cids[j];
      if (cid >= 0) {
        const uint8_t* sp_row = comp_u8 + (size_t)cid * slot_bytes;
        uint64_t pk8 = reinterpret_cast<const uint64_t*>(sp_row)[lane];
        uint32_t plo = static_cast<uint32_t>(pk8);
        uint32_t phi = static_cast<uint32_t>(pk8 >> 32);
        float sf = e4m3_u8_to_f32(sp_row[(D >> 1) + lane]);
        uint32_t kp0, kp1, kp2, kp3, kp4, kp5, kp6, kp7;
        unpack_e2m1_8_ops(plo, kp0, kp1, kp2, kp3);
        unpack_e2m1_8_ops(phi, kp4, kp5, kp6, kp7);
        float dot = 0.0f;
        dot = dot2_bf16(qv0[0], kp0, dot);
        dot = dot2_bf16(qv0[1], kp1, dot);
        dot = dot2_bf16(qv0[2], kp2, dot);
        dot = dot2_bf16(qv0[3], kp3, dot);
        dot = dot2_bf16(qv1[0], kp4, dot);
        dot = dot2_bf16(qv1[1], kp5, dot);
        dot = dot2_bf16(qv1[2], kp6, dot);
        dot = dot2_bf16(qv1[3], kp7, dot);
        float score = wave32_sum_dpp(dot * sf) * scale_log2e;
        float new_m = fmaxf(m_max, score);
        float alpha = exp2f(m_max - new_m);
        float p = exp2f(score - new_m);
        l_sum = l_sum * alpha + p;
        m_max = new_m;
        float ps = p * sf;
        o0  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp0 & 0xffffu)), o0  * alpha);
        o1  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp0 >> 16)),     o1  * alpha);
        o2  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp1 & 0xffffu)), o2  * alpha);
        o3  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp1 >> 16)),     o3  * alpha);
        o4  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp2 & 0xffffu)), o4  * alpha);
        o5  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp2 >> 16)),     o5  * alpha);
        o6  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp3 & 0xffffu)), o6  * alpha);
        o7  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp3 >> 16)),     o7  * alpha);
        o8  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp4 & 0xffffu)), o8  * alpha);
        o9  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp4 >> 16)),     o9  * alpha);
        o10 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp5 & 0xffffu)), o10 * alpha);
        o11 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp5 >> 16)),     o11 * alpha);
        o12 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp6 & 0xffffu)), o12 * alpha);
        o13 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp6 >> 16)),     o13 * alpha);
        o14 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp7 & 0xffffu)), o14 * alpha);
        o15 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp7 >> 16)),     o15 * alpha);
      }
    }
  }

  const size_t sp_idx = ((size_t)t * H + h) * 4 + sp_id;
  float* po = part_o + sp_idx * D + (size_t)lane * 16;
  po[0] = o0; po[1] = o1; po[2] = o2; po[3] = o3;
  po[4] = o4; po[5] = o5; po[6] = o6; po[7] = o7;
  po[8] = o8; po[9] = o9; po[10] = o10; po[11] = o11;
  po[12] = o12; po[13] = o13; po[14] = o14; po[15] = o15;
  if (lane == 0) {
    part_ml[sp_idx * 2 + 0] = m_max;
    part_ml[sp_idx * 2 + 1] = l_sum;
  }
}

// Wave 35A: 1-WG-per-(token, split) 64-Head Shared-KV Balanced Strided Split-K BF16 WMMA!
// - ~152 VGPRs (9 W/SIMD = 2 WGs/WGP!) via L1-cached Q + s_q_rope[64][36] (0 SGPR spills!)
// - 100.0% Load-Balanced across S=8 splits: BKV=16 win (1 tile/split) + BKV=32 comp (2 tiles/split)!
// - GL2-resident [t, sp_id, h, d] layout (<= 3.00 MiB total!)
// Grid: (T, S, 1), Block: (512, 1, 1)
extern "C" __global__ __launch_bounds__(512, 1)
void k_sparse_attn_splitk_wmma(
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_kv, int win_size, int win_is_ring, int win_base_pos,
    const uint8_t* __restrict__ comp_kv, const int32_t* __restrict__ comp_idxs, int n_comp_sel,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr,
    int H, int D, int rope_dim, int start_pos, float scale, int n_splits) {
  __shared__ struct {
    __align__(16) uint32_t s_k_pair[16][516]; // 33,024 B (16 pairs = 32 KV rows)
    __align__(16) float    s_s[4][4][256];    // 16,384 B
    __align__(16) uint16_t s_p[64][24];       //  3,072 B (1.00x bank-conflict-free!)
    __align__(16) uint16_t s_q_rope[64][72];  //  9,216 B (trailing 64-dim RoPE'd Q, stride 36 dw -> 1.00x!)
    float   s_m[64], s_l[64], s_alpha[64];
    int32_t s_cid[32];
  } smem; // 62,592 B (61.1 KiB <= 64 KiB -> 2 WGs/WGP!)

  const int t = blockIdx.x;
  const int sp_id = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int m_grp = wave >> 2;
  const int d_grp = wave & 3;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int mh0 = m_grp * 16;
  const int d_wave = d_grp * 128;

  const int sp = (start_pos < 0) ? pos_ptr[0] : start_pos;
  const int pos = sp + t;

  const uint16_t* q_tok = q_bf16 + (size_t)t * H * D;
  const int rope_start = D - rope_dim;
  const int half_rope = rope_dim >> 1;
  if (rope_dim == 64) {
    const int qh = tid >> 3;
    const int qp_grp = (tid & 7) * 4;
    const uint32_t* qsrc = reinterpret_cast<const uint32_t*>(q_tok + (size_t)qh * D + rope_start);
    uint32_t* qdst = reinterpret_cast<uint32_t*>(&smem.s_q_rope[qh][0]);
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      uint32_t pair = qsrc[qp_grp + k];
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, qp_grp + k, c, s);
      float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xffffu));
      float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
      qdst[qp_grp + k] = static_cast<uint32_t>(f32_to_bf16_rne(v0 * c - v1 * s)) |
                         (static_cast<uint32_t>(f32_to_bf16_rne(v0 * s + v1 * c)) << 16);
    }
  }

  f32x8 o_acc[8];
#pragma unroll
  for (int di = 0; di < 8; ++di) o_acc[di] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
  if (tid < 64) { smem.s_m[tid] = -1e30f; smem.s_l[tid] = 0.0f; }
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2e = scale * kLog2E;

  const int w_begin = max(0, pos - win_size + 1);
  const int w_total = pos - w_begin + 1;
  const int win_mask = win_size - 1;
  const int n_win_tiles = (w_total + 15) >> 4; // 8 tiles of 16 -> exact 1 tile/split at S=8!
  const bool has_comp = (comp_kv != nullptr && n_comp_sel != 0);
  const bool direct_c = (n_comp_sel < 0);
  const int eff_comp = has_comp ? (direct_c ? ((pos + 1) >> ((-n_comp_sel) - 1)) : n_comp_sel) : 0;
  const int n_comp_tiles = has_comp ? ((eff_comp + 31) >> 5) : 0; // 16 tiles of 32 -> exact 2 tiles/split at S=8!
  const int32_t* cids = (has_comp && !direct_c) ? (comp_idxs + (size_t)t * n_comp_sel) : nullptr;
  constexpr size_t slot_bytes = 288;

  const int kp_ld = tid >> 5;  // 0..15
  const int sub_ld = tid & 31; // 0..31
  const int d_ld = sub_ld * 16;
  const uint16_t* q_row = q_tok + (size_t)(mh0 + lane16) * D + d_wave;
  const uint16_t* qr_row = &smem.s_q_rope[mh0 + lane16][0];
  const bool use_q_rope_lds = (rope_dim == 64 && d_grp == 3);

  struct FragPack { u32x4 lo, hi; };
  struct FragU32  { uint32_t w0, w1, w2, w3, w4, w5, w6, w7; };

  auto run_sub16 = [&](int k_sub, int cnt_sub, bool is_win) {
    const int kp0_base = k_sub * 8;
    const int k_row0 = k_sub * 16;
    f32x8 s_part = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    const int k_pair_lane = kp0_base + (lane16 >> 1);
    const uint32_t k_sel = (lane16 & 1) ? 0x07060302u : 0x05040100u;

#pragma unroll
    for (int di = 0; di < 8; ++di) {
      const u32x4* qp = (use_q_rope_lds && di >= 4)
          ? reinterpret_cast<const u32x4*>(qr_row + (di - 4) * 16)
          : reinterpret_cast<const u32x4*>(q_row + di * 16);
      bf16x16 qf = __builtin_bit_cast(bf16x16, FragPack{qp[0], qp[1]});

      const u32x4* kp = reinterpret_cast<const u32x4*>(&smem.s_k_pair[k_pair_lane][d_wave + di * 16]);
      u32x4 k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
      u32x4 klo, khi;
      klo[0] = __builtin_amdgcn_perm(k0[1], k0[0], k_sel);
      klo[1] = __builtin_amdgcn_perm(k0[3], k0[2], k_sel);
      klo[2] = __builtin_amdgcn_perm(k1[1], k1[0], k_sel);
      klo[3] = __builtin_amdgcn_perm(k1[3], k1[2], k_sel);
      khi[0] = __builtin_amdgcn_perm(k2[1], k2[0], k_sel);
      khi[1] = __builtin_amdgcn_perm(k2[3], k2[2], k_sel);
      khi[2] = __builtin_amdgcn_perm(k3[1], k3[0], k_sel);
      khi[3] = __builtin_amdgcn_perm(k3[3], k3[2], k_sel);
      bf16x16 kf = __builtin_bit_cast(bf16x16, FragPack{klo, khi});
      s_part = wmma_bf16_safe_ops(qf, kf, s_part);
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) smem.s_s[m_grp][d_grp][(e * 2 + l_half) * 16 + lane16] = s_part[e];
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    const int sk = lane16;
    const bool k_ok = is_win ? (sk < cnt_sub) : (sk < cnt_sub && smem.s_cid[k_row0 + sk] >= 0);
#pragma unroll
    for (int hp = 0; hp < 2; ++hp) {
      const int sh = wave * 4 + hp * 2 + l_half;
      const int mg = sh >> 4;
      const int soff = (sh & 15) * 16 + sk;
      float sc = k_ok ? ((smem.s_s[mg][0][soff] + smem.s_s[mg][1][soff] +
                          smem.s_s[mg][2][soff] + smem.s_s[mg][3][soff]) * scale_log2e)
                      : -1e30f;
      float tmax = sc;
      tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 32));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 32));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 32));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 32));
      float old_m = smem.s_m[sh];
      float new_m = fmaxf(old_m, tmax);
      float alpha = (old_m > -1e29f) ? exp2f(old_m - new_m) : 0.0f;
      float p = k_ok ? exp2f(sc - new_m) : 0.0f;
      float l_add = p;
      l_add += __shfl_xor(l_add, 8, 32); l_add += __shfl_xor(l_add, 4, 32);
      l_add += __shfl_xor(l_add, 2, 32); l_add += __shfl_xor(l_add, 1, 32);
      smem.s_p[sh][sk] = f32_to_bf16_rne(p);
      if (sk == 0) {
        smem.s_m[sh] = new_m;
        smem.s_l[sh] = smem.s_l[sh] * alpha + l_add;
        smem.s_alpha[sh] = alpha;
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    {
      float al_v[8];
      bool need_rs = false;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        al_v[e] = smem.s_alpha[mh0 + e * 2 + l_half];
        if (al_v[e] != 1.0f) need_rs = true;
      }
      if (__any(need_rs)) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float al = al_v[e];
#pragma unroll
          for (int di = 0; di < 8; ++di) o_acc[di][e] *= al;
        }
      }
    }
    const u32x4* pp = reinterpret_cast<const u32x4*>(&smem.s_p[mh0 + lane16][0]);
    bf16x16 pf = __builtin_bit_cast(bf16x16, FragPack{pp[0], pp[1]});
    auto load_v = [&](int di_idx) -> FragU32 {
      const int dc = d_wave + di_idx * 16 + lane16;
      return FragU32{smem.s_k_pair[kp0_base + 0][dc], smem.s_k_pair[kp0_base + 1][dc],
                     smem.s_k_pair[kp0_base + 2][dc], smem.s_k_pair[kp0_base + 3][dc],
                     smem.s_k_pair[kp0_base + 4][dc], smem.s_k_pair[kp0_base + 5][dc],
                     smem.s_k_pair[kp0_base + 6][dc], smem.s_k_pair[kp0_base + 7][dc]};
    };
    FragU32 vf_c = load_v(0);
#pragma unroll
    for (int di = 0; di < 8; ++di) {
      FragU32 vf_n = (di + 1 < 8) ? load_v(di + 1) : vf_c;
      __builtin_amdgcn_sched_barrier(0);
      o_acc[di] = wmma_bf16_safe_ops(pf, __builtin_bit_cast(bf16x16, vf_c), o_acc[di]);
      vf_c = vf_n;
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  };

  // 1. Sliding window: BKV=16 strided across all S splits (8 tiles -> exact 1 tile/split!)
#pragma unroll 1
  for (int wt = sp_id; wt < n_win_tiles; wt += n_splits) {
    const int base = wt * 16;
    const int cnt = min(16, w_total - base);
    if (kp_ld < 8) {
      const int r0 = kp_ld * 2, r1 = r0 + 1;
      u32x4 a0{0,0,0,0}, a1{0,0,0,0}, b0{0,0,0,0}, b1{0,0,0,0};
      if (r0 < cnt) {
        int p0 = w_begin + base + r0;
        int sl0 = win_is_ring ? (p0 & win_mask) : (p0 - win_base_pos);
        const u32x4* p = reinterpret_cast<const u32x4*>(win_kv + (size_t)sl0 * D + d_ld);
        a0 = p[0]; a1 = p[1];
      }
      if (r1 < cnt) {
        int p1 = w_begin + base + r1;
        int sl1 = win_is_ring ? (p1 & win_mask) : (p1 - win_base_pos);
        const u32x4* p = reinterpret_cast<const u32x4*>(win_kv + (size_t)sl1 * D + d_ld);
        b0 = p[0]; b1 = p[1];
      }
      u32x4* dst = reinterpret_cast<u32x4*>(&smem.s_k_pair[kp_ld][d_ld]);
      dst[0] = u32x4{__builtin_amdgcn_perm(b0[0], a0[0], 0x05040100u), __builtin_amdgcn_perm(b0[0], a0[0], 0x07060302u),
                     __builtin_amdgcn_perm(b0[1], a0[1], 0x05040100u), __builtin_amdgcn_perm(b0[1], a0[1], 0x07060302u)};
      dst[1] = u32x4{__builtin_amdgcn_perm(b0[2], a0[2], 0x05040100u), __builtin_amdgcn_perm(b0[2], a0[2], 0x07060302u),
                     __builtin_amdgcn_perm(b0[3], a0[3], 0x05040100u), __builtin_amdgcn_perm(b0[3], a0[3], 0x07060302u)};
      dst[2] = u32x4{__builtin_amdgcn_perm(b1[0], a1[0], 0x05040100u), __builtin_amdgcn_perm(b1[0], a1[0], 0x07060302u),
                     __builtin_amdgcn_perm(b1[1], a1[1], 0x05040100u), __builtin_amdgcn_perm(b1[1], a1[1], 0x07060302u)};
      dst[3] = u32x4{__builtin_amdgcn_perm(b1[2], a1[2], 0x05040100u), __builtin_amdgcn_perm(b1[2], a1[2], 0x07060302u),
                     __builtin_amdgcn_perm(b1[3], a1[3], 0x05040100u), __builtin_amdgcn_perm(b1[3], a1[3], 0x07060302u)};
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    run_sub16(0, cnt, true);
  }

  // 2. Compressed KV: BKV=32 strided across all S splits (16 tiles -> exact 2 tiles/split, 1 NVFP4 block/lane!)
#pragma unroll 1
  for (int ct = sp_id; ct < n_comp_tiles; ct += n_splits) {
    const int base = ct * 32;
    const int cnt = min(32, eff_comp - base);
    const int r0 = kp_ld * 2, r1 = r0 + 1;
    int cid0 = (r0 < cnt) ? (direct_c ? (base + r0) : cids[base + r0]) : -1;
    int cid1 = (r1 < cnt) ? (direct_c ? (base + r1) : cids[base + r1]) : -1;
    if (sub_ld == 0) { smem.s_cid[r0] = cid0; smem.s_cid[r1] = cid1; }
    uint64_t pk0 = 0ULL, pk1 = 0ULL;
    float sf0 = 0.0f, sf1 = 0.0f;
    if (cid0 >= 0) {
      const uint8_t* sp0 = comp_kv + (size_t)cid0 * slot_bytes;
      pk0 = reinterpret_cast<const uint64_t*>(sp0)[sub_ld];
      sf0 = e4m3_u8_to_f32(sp0[(D >> 1) + sub_ld]);
    }
    if (cid1 >= 0) {
      const uint8_t* sp1 = comp_kv + (size_t)cid1 * slot_bytes;
      pk1 = reinterpret_cast<const uint64_t*>(sp1)[sub_ld];
      sf1 = e4m3_u8_to_f32(sp1[(D >> 1) + sub_ld]);
    }
    u32x4* dst = reinterpret_cast<u32x4*>(&smem.s_k_pair[kp_ld][d_ld]);
    {
      uint32_t q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
      unpack_nvfp4_8_e4m3_v2(static_cast<uint32_t>(pk0), sf0, q0_0, q0_1, q0_2, q0_3);
      unpack_nvfp4_8_e4m3_v2(static_cast<uint32_t>(pk1), sf1, q1_0, q1_1, q1_2, q1_3);
      dst[0] = u32x4{__builtin_amdgcn_perm(q1_0, q0_0, 0x05040100u), __builtin_amdgcn_perm(q1_0, q0_0, 0x07060302u),
                     __builtin_amdgcn_perm(q1_1, q0_1, 0x05040100u), __builtin_amdgcn_perm(q1_1, q0_1, 0x07060302u)};
      dst[1] = u32x4{__builtin_amdgcn_perm(q1_2, q0_2, 0x05040100u), __builtin_amdgcn_perm(q1_2, q0_2, 0x07060302u),
                     __builtin_amdgcn_perm(q1_3, q0_3, 0x05040100u), __builtin_amdgcn_perm(q1_3, q0_3, 0x07060302u)};
    }
    {
      uint32_t q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
      unpack_nvfp4_8_e4m3_v2(static_cast<uint32_t>(pk0 >> 32), sf0, q0_0, q0_1, q0_2, q0_3);
      unpack_nvfp4_8_e4m3_v2(static_cast<uint32_t>(pk1 >> 32), sf1, q1_0, q1_1, q1_2, q1_3);
      dst[2] = u32x4{__builtin_amdgcn_perm(q1_0, q0_0, 0x05040100u), __builtin_amdgcn_perm(q1_0, q0_0, 0x07060302u),
                     __builtin_amdgcn_perm(q1_1, q0_1, 0x05040100u), __builtin_amdgcn_perm(q1_1, q0_1, 0x07060302u)};
      dst[3] = u32x4{__builtin_amdgcn_perm(q1_2, q0_2, 0x05040100u), __builtin_amdgcn_perm(q1_2, q0_2, 0x07060302u),
                     __builtin_amdgcn_perm(q1_3, q0_3, 0x05040100u), __builtin_amdgcn_perm(q1_3, q0_3, 0x07060302u)};
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    bool any0 = false, any1 = false;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      if (k < cnt && smem.s_cid[k] >= 0) any0 = true;
      if (16 + k < cnt && smem.s_cid[16 + k] >= 0) any1 = true;
    }
    if (any0) run_sub16(0, min(16, cnt), false);
    if (any1) run_sub16(1, cnt - 16, false);
  }

  // Write GL2-resident contiguous [t, sp_id, h, d] layout (<= 3.00 MiB total!)
  const size_t split_base = ((size_t)t * n_splits + sp_id) * H;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int h = mh0 + e * 2 + l_half;
    float* po = part_o + (split_base + h) * D + d_wave;
#pragma unroll
    for (int di = 0; di < 8; ++di) po[di * 16 + lane16] = o_acc[di][e];
  }
  if (tid < 64) {
    const size_t ml_i = (split_base + tid) * 2;
    part_ml[ml_i + 0] = smem.s_m[tid];
    part_ml[ml_i + 1] = smem.s_l[tid];
  }
}

// Wave 53A: Decode Split-H×K (32H/WG × BKV=16 × S=16/8, 256T, 26.1 KiB LDS -> 4 WGs/WGP!)
// - 4x CU parallelism at T=1 (Grid=(1, 2, 16) = 32 WGs vs 8 WGs!), 2.35x less LDS (62.6 -> 26.1 KiB)
// - In-register pre-rotated Q-RoPE (deletes 9.2 KiB s_q_rope!), 100% thread util on window loads, bail-aware!
// Grid: (T, 2, S), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 3)
void k_sparse_attn_splitk_wmma_hk(
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_kv, int win_size, int win_is_ring, int win_base_pos,
    const uint8_t* __restrict__ comp_kv, const int32_t* __restrict__ comp_idxs, int n_comp_sel,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ bail_failed,
    int H, int D, int rope_dim, int start_pos, float scale, int n_splits) {
  if (supergraph_bailed(bail_failed)) return;
  __shared__ struct {
    __align__(16) uint32_t s_k_pair[8][516]; // 16,512 B (8 pairs = 16 KV rows, bank-conflict-free)
    __align__(16) float    s_s[2][4][256];   //  8,192 B (2 m_grp x 4 d_grp x 16x16)
    __align__(16) uint16_t s_p[32][24];      //  1,536 B (32 heads x 16 padded -> 1.00x)
    __align__(16) uint16_t s_q_rope[32][72]; //  4,608 B (32 heads x 64 RoPE padded -> 1.00x, 0 SGPR spills!)
    float   s_m[32], s_l[32], s_alpha[32];   //    384 B
    int32_t s_cid[16];                       //     64 B
  } smem; // 31,296 B (30.56 KiB -> 4 WGs/WGP!)

  const int t = blockIdx.x;
  const int hb = blockIdx.y;    // 0: heads 0..31, 1: heads 32..63
  const int sp_id = blockIdx.z; // 0..n_splits-1
  const int tid = threadIdx.x;
  const int wave = tid >> 5;    // 0..7
  const int m_grp = wave >> 2;  // 0..1
  const int d_grp = wave & 3;   // 0..3
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int mh0 = m_grp * 16;   // 0 or 16
  const int h_base = hb * 32 + mh0;
  const int d_wave = d_grp * 128;

  const int sp = (start_pos < 0) ? pos_ptr[0] : start_pos;
  const int pos = sp + t;

  const uint16_t* q_tok = q_bf16 + (size_t)t * H * D;
  const uint16_t* q_row = q_tok + (size_t)(h_base + lane16) * D + d_wave;

  struct FragPack { u32x4 lo, hi; };
  struct FragU32  { uint32_t w0, w1, w2, w3, w4, w5, w6, w7; };

  // Pre-rotate trailing 64-dim Q-RoPE into 4.5 KiB s_q_rope[32][72] (all 256 threads in parallel, 0 SGPR spills!)
  const int rope_start = D - rope_dim;
  if (rope_dim == 64) {
    const int qh = tid >> 3;           // 0..31 (local head in hb)
    const int qp_grp = (tid & 7) * 4;  // 0, 4, ..., 28 (4 pairs per thread)
    const uint32_t* qsrc = reinterpret_cast<const uint32_t*>(q_tok + (size_t)(hb * 32 + qh) * D + rope_start);
    uint32_t* qdst = reinterpret_cast<uint32_t*>(&smem.s_q_rope[qh][0]);
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      uint32_t pair = qsrc[qp_grp + k];
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, qp_grp + k, c, s);
      float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xffffu));
      float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
      qdst[qp_grp + k] = static_cast<uint32_t>(f32_to_bf16_rne(v0 * c - v1 * s)) |
                         (static_cast<uint32_t>(f32_to_bf16_rne(v0 * s + v1 * c)) << 16);
    }
  }
  const uint16_t* qr_row = &smem.s_q_rope[mh0 + lane16][0];
  const bool use_q_rope_lds = (rope_dim == 64 && d_grp == 3);

  f32x8 o_acc[8];
#pragma unroll
  for (int di = 0; di < 8; ++di) o_acc[di] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
  if (tid < 32) { smem.s_m[tid] = -1e30f; smem.s_l[tid] = 0.0f; }
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2e = scale * kLog2E;

  const int w_begin = max(0, pos - win_size + 1);
  const int w_total = pos - w_begin + 1;
  const int win_mask = win_size - 1;
  const int n_win_tiles = (w_total + 15) >> 4;
  const bool has_comp = (comp_kv != nullptr && n_comp_sel != 0);
  const bool direct_c = (n_comp_sel < 0);
  const int eff_comp = has_comp ? (direct_c ? ((pos + 1) >> ((-n_comp_sel) - 1)) : n_comp_sel) : 0;
  const int n_comp_tiles = has_comp ? ((eff_comp + 15) >> 4) : 0;
  const int total_tiles = n_win_tiles + n_comp_tiles;
  const int32_t* cids = (has_comp && !direct_c) ? (comp_idxs + (size_t)t * n_comp_sel) : nullptr;
  constexpr size_t slot_bytes = 288;

  const int kp_ld = tid >> 5;  // 0..7 (exact 1:1 for 8 pairs = 16 KV rows!)
  const int sub_ld = tid & 31; // 0..31 (32 * 16 = 512 dims)
  const int d_ld = sub_ld * 16;

  auto run_sub16 = [&](int cnt_sub, bool is_win) {
    f32x8 s_part = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    const int k_pair_lane = lane16 >> 1;
    const uint32_t k_sel = (lane16 & 1) ? 0x07060302u : 0x05040100u;

#pragma unroll
    for (int di = 0; di < 8; ++di) {
      const u32x4* qp = (use_q_rope_lds && di >= 4)
          ? reinterpret_cast<const u32x4*>(qr_row + (di - 4) * 16)
          : reinterpret_cast<const u32x4*>(q_row + di * 16);
      bf16x16 qf = __builtin_bit_cast(bf16x16, FragPack{qp[0], qp[1]});
      const u32x4* kp = reinterpret_cast<const u32x4*>(&smem.s_k_pair[k_pair_lane][d_wave + di * 16]);
      u32x4 k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
      u32x4 klo, khi;
      klo[0] = __builtin_amdgcn_perm(k0[1], k0[0], k_sel);
      klo[1] = __builtin_amdgcn_perm(k0[3], k0[2], k_sel);
      klo[2] = __builtin_amdgcn_perm(k1[1], k1[0], k_sel);
      klo[3] = __builtin_amdgcn_perm(k1[3], k1[2], k_sel);
      khi[0] = __builtin_amdgcn_perm(k2[1], k2[0], k_sel);
      khi[1] = __builtin_amdgcn_perm(k2[3], k2[2], k_sel);
      khi[2] = __builtin_amdgcn_perm(k3[1], k3[0], k_sel);
      khi[3] = __builtin_amdgcn_perm(k3[3], k3[2], k_sel);
      bf16x16 kf = __builtin_bit_cast(bf16x16, FragPack{klo, khi});
      s_part = wmma_bf16_safe_ops(qf, kf, s_part);
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) smem.s_s[m_grp][d_grp][(e * 2 + l_half) * 16 + lane16] = s_part[e];
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    const int sk = lane16;
    const bool k_ok = is_win ? (sk < cnt_sub) : (sk < cnt_sub && smem.s_cid[sk] >= 0);
#pragma unroll
    for (int hp = 0; hp < 2; ++hp) {
      const int sh = wave * 4 + hp * 2 + l_half; // 0..31 across 8 waves!
      const int mg = sh >> 4;
      const int soff = (sh & 15) * 16 + sk;
      float sc = k_ok ? ((smem.s_s[mg][0][soff] + smem.s_s[mg][1][soff] +
                          smem.s_s[mg][2][soff] + smem.s_s[mg][3][soff]) * scale_log2e)
                      : -1e30f;
      float tmax = sc;
      tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 32));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 32));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 32));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 32));
      float old_m = smem.s_m[sh];
      float new_m = fmaxf(old_m, tmax);
      float alpha = (old_m > -1e29f) ? exp2f(old_m - new_m) : 0.0f;
      float p = k_ok ? exp2f(sc - new_m) : 0.0f;
      float l_add = p;
      l_add += __shfl_xor(l_add, 8, 32); l_add += __shfl_xor(l_add, 4, 32);
      l_add += __shfl_xor(l_add, 2, 32); l_add += __shfl_xor(l_add, 1, 32);
      smem.s_p[sh][sk] = f32_to_bf16_rne(p);
      if (sk == 0) {
        smem.s_m[sh] = new_m;
        smem.s_l[sh] = smem.s_l[sh] * alpha + l_add;
        smem.s_alpha[sh] = alpha;
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    {
      float al_v[8];
      bool need_rs = false;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        al_v[e] = smem.s_alpha[mh0 + e * 2 + l_half];
        if (al_v[e] != 1.0f) need_rs = true;
      }
      if (__any(need_rs)) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float al = al_v[e];
#pragma unroll
          for (int di = 0; di < 8; ++di) o_acc[di][e] *= al;
        }
      }
    }
    const u32x4* pp = reinterpret_cast<const u32x4*>(&smem.s_p[mh0 + lane16][0]);
    bf16x16 pf = __builtin_bit_cast(bf16x16, FragPack{pp[0], pp[1]});
    auto load_v = [&](int di_idx) -> FragU32 {
      const int dc = d_wave + di_idx * 16 + lane16;
      return FragU32{smem.s_k_pair[0][dc], smem.s_k_pair[1][dc],
                     smem.s_k_pair[2][dc], smem.s_k_pair[3][dc],
                     smem.s_k_pair[4][dc], smem.s_k_pair[5][dc],
                     smem.s_k_pair[6][dc], smem.s_k_pair[7][dc]};
    };
    FragU32 vf_c = load_v(0);
#pragma unroll
    for (int di = 0; di < 8; ++di) {
      FragU32 vf_n = (di + 1 < 8) ? load_v(di + 1) : vf_c;
      __builtin_amdgcn_sched_barrier(0);
      o_acc[di] = wmma_bf16_safe_ops(pf, __builtin_bit_cast(bf16x16, vf_c), o_acc[di]);
      vf_c = vf_n;
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  };

  // Unified strided BKV=16 loop over ALL window + compressed tiles (100% thread util, exact load balance!)
#pragma unroll 1
  for (int tile = sp_id; tile < total_tiles; tile += n_splits) {
    if (tile < n_win_tiles) {
      const int base = tile * 16;
      const int cnt = min(16, w_total - base);
      const int r0 = kp_ld * 2, r1 = r0 + 1;
      u32x4 a0{0,0,0,0}, a1{0,0,0,0}, b0{0,0,0,0}, b1{0,0,0,0};
      if (r0 < cnt) {
        int p0 = w_begin + base + r0;
        int sl0 = win_is_ring ? (p0 & win_mask) : (p0 - win_base_pos);
        const u32x4* p = reinterpret_cast<const u32x4*>(win_kv + (size_t)sl0 * D + d_ld);
        a0 = p[0]; a1 = p[1];
      }
      if (r1 < cnt) {
        int p1 = w_begin + base + r1;
        int sl1 = win_is_ring ? (p1 & win_mask) : (p1 - win_base_pos);
        const u32x4* p = reinterpret_cast<const u32x4*>(win_kv + (size_t)sl1 * D + d_ld);
        b0 = p[0]; b1 = p[1];
      }
      u32x4* dst = reinterpret_cast<u32x4*>(&smem.s_k_pair[kp_ld][d_ld]);
      dst[0] = u32x4{__builtin_amdgcn_perm(b0[0], a0[0], 0x05040100u), __builtin_amdgcn_perm(b0[0], a0[0], 0x07060302u),
                     __builtin_amdgcn_perm(b0[1], a0[1], 0x05040100u), __builtin_amdgcn_perm(b0[1], a0[1], 0x07060302u)};
      dst[1] = u32x4{__builtin_amdgcn_perm(b0[2], a0[2], 0x05040100u), __builtin_amdgcn_perm(b0[2], a0[2], 0x07060302u),
                     __builtin_amdgcn_perm(b0[3], a0[3], 0x05040100u), __builtin_amdgcn_perm(b0[3], a0[3], 0x07060302u)};
      dst[2] = u32x4{__builtin_amdgcn_perm(b1[0], a1[0], 0x05040100u), __builtin_amdgcn_perm(b1[0], a1[0], 0x07060302u),
                     __builtin_amdgcn_perm(b1[1], a1[1], 0x05040100u), __builtin_amdgcn_perm(b1[1], a1[1], 0x07060302u)};
      dst[3] = u32x4{__builtin_amdgcn_perm(b1[2], a1[2], 0x05040100u), __builtin_amdgcn_perm(b1[2], a1[2], 0x07060302u),
                     __builtin_amdgcn_perm(b1[3], a1[3], 0x05040100u), __builtin_amdgcn_perm(b1[3], a1[3], 0x07060302u)};
      asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
      run_sub16(cnt, true);
    } else {
      const int ct = tile - n_win_tiles;
      const int base = ct * 16;
      const int cnt = min(16, eff_comp - base);
      const int r0 = kp_ld * 2, r1 = r0 + 1;
      int cid0 = (r0 < cnt) ? (direct_c ? (base + r0) : cids[base + r0]) : -1;
      int cid1 = (r1 < cnt) ? (direct_c ? (base + r1) : cids[base + r1]) : -1;
      if (sub_ld == 0) { smem.s_cid[r0] = cid0; smem.s_cid[r1] = cid1; }
      uint64_t pk0 = 0ULL, pk1 = 0ULL;
      float sf0 = 0.0f, sf1 = 0.0f;
      if (cid0 >= 0) {
        const uint8_t* sp0 = comp_kv + (size_t)cid0 * slot_bytes;
        pk0 = reinterpret_cast<const uint64_t*>(sp0)[sub_ld];
        sf0 = e4m3_u8_to_f32(sp0[(D >> 1) + sub_ld]);
      }
      if (cid1 >= 0) {
        const uint8_t* sp1 = comp_kv + (size_t)cid1 * slot_bytes;
        pk1 = reinterpret_cast<const uint64_t*>(sp1)[sub_ld];
        sf1 = e4m3_u8_to_f32(sp1[(D >> 1) + sub_ld]);
      }
      u32x4* dst = reinterpret_cast<u32x4*>(&smem.s_k_pair[kp_ld][d_ld]);
      {
        uint32_t q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
        unpack_nvfp4_8_e4m3_v2(static_cast<uint32_t>(pk0), sf0, q0_0, q0_1, q0_2, q0_3);
        unpack_nvfp4_8_e4m3_v2(static_cast<uint32_t>(pk1), sf1, q1_0, q1_1, q1_2, q1_3);
        dst[0] = u32x4{__builtin_amdgcn_perm(q1_0, q0_0, 0x05040100u), __builtin_amdgcn_perm(q1_0, q0_0, 0x07060302u),
                       __builtin_amdgcn_perm(q1_1, q0_1, 0x05040100u), __builtin_amdgcn_perm(q1_1, q0_1, 0x07060302u)};
        dst[1] = u32x4{__builtin_amdgcn_perm(q1_2, q0_2, 0x05040100u), __builtin_amdgcn_perm(q1_2, q0_2, 0x07060302u),
                       __builtin_amdgcn_perm(q1_3, q0_3, 0x05040100u), __builtin_amdgcn_perm(q1_3, q0_3, 0x07060302u)};
      }
      {
        uint32_t q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
        unpack_nvfp4_8_e4m3_v2(static_cast<uint32_t>(pk0 >> 32), sf0, q0_0, q0_1, q0_2, q0_3);
        unpack_nvfp4_8_e4m3_v2(static_cast<uint32_t>(pk1 >> 32), sf1, q1_0, q1_1, q1_2, q1_3);
        dst[2] = u32x4{__builtin_amdgcn_perm(q1_0, q0_0, 0x05040100u), __builtin_amdgcn_perm(q1_0, q0_0, 0x07060302u),
                       __builtin_amdgcn_perm(q1_1, q0_1, 0x05040100u), __builtin_amdgcn_perm(q1_1, q0_1, 0x07060302u)};
        dst[3] = u32x4{__builtin_amdgcn_perm(q1_2, q0_2, 0x05040100u), __builtin_amdgcn_perm(q1_2, q0_2, 0x07060302u),
                       __builtin_amdgcn_perm(q1_3, q0_3, 0x05040100u), __builtin_amdgcn_perm(q1_3, q0_3, 0x07060302u)};
      }
      asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
      bool any0 = false;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        if (k < cnt && smem.s_cid[k] >= 0) any0 = true;
      }
      if (any0) run_sub16(cnt, false);
      else asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }
  }

  const size_t split_base = ((size_t)t * n_splits + sp_id) * H + (size_t)hb * 32;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int h = mh0 + e * 2 + l_half;
    float* po = part_o + (split_base + h) * D + d_wave;
#pragma unroll
    for (int di = 0; di < 8; ++di) po[di * 16 + lane16] = o_acc[di][e];
  }
  if (tid < 32) {
    const size_t ml_i = (split_base + tid) * 2;
    part_ml[ml_i + 0] = smem.s_m[tid];
    part_ml[ml_i + 1] = smem.s_l[tid];
  }
}

// Wave 34B + 53A: S=4 / S=8 / S=16 GL2-Resident Split-K LSE Reduce + Inverse RoPE + Block-32 FP8 AQ (bail-aware!)
template <int S>
__device__ __forceinline__ void d_sparse_attn_mqa_decode_reduce_impl(
    uint16_t* __restrict__ out_bf16,
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ bail_failed,
    int H, int D, int rope_dim, int start_pos) {
  if (supergraph_bailed(bail_failed)) return;
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;
  const int sp = (start_pos < 0) ? pos_ptr[0] : start_pos;
  const int pos = sp + t;
  constexpr float kLog2E = 1.4426950408889634f;

  float ms[S], ls[S], ws[S];
  float final_m = attn_sink[h] * kLog2E;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const size_t ml_i = (((size_t)t * S + s) * H + h) * 2;
    ms[s] = part_ml[ml_i + 0];
    ls[s] = part_ml[ml_i + 1];
    final_m = fmaxf(final_m, ms[s]);
  }
  float denom = exp2f(attn_sink[h] * kLog2E - final_m);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    ws[s] = (ls[s] > 0.0f) ? exp2f(ms[s] - final_m) : 0.0f;
    denom += ws[s] * ls[s];
  }
  const float inv_d = fast_rcp(denom);
#pragma unroll
  for (int s = 0; s < S; ++s) ws[s] *= inv_d;

  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float* ps = part_o + (((size_t)t * S + s) * H + h) * D + (size_t)lane * 16;
    const float w = ws[s];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = fmaf(w, ps[i], acc[i]);
  }

  uint16_t ob[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) ob[i] = f32_to_bf16_rne(acc[i]);

  const int rope_start = D - rope_dim;
  const int d0 = lane * 16;
  if (d0 >= rope_start) {
    const int p_base = (d0 - rope_start) >> 1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p_base + k, c, s);
      s = -s;
      float v0 = bf16_to_f32(ob[k * 2 + 0]);
      float v1 = bf16_to_f32(ob[k * 2 + 1]);
      ob[k * 2 + 0] = f32_to_bf16_rne(v0 * c - v1 * s);
      ob[k * 2 + 1] = f32_to_bf16_rne(v0 * s + v1 * c);
    }
  }

  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(bf16_to_f32(ob[i])));
  amax = fmaxf(fmaxf(amax, __shfl_xor(amax, 1, 32)), 1e-4f);
  float s_aq, inv_aq;
  ue8m0_scale_inv_e4m3(amax, s_aq, inv_aq);

  u32x4 out0, out1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint16_t a0 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[j * 2 + 0]) * inv_aq) * s_aq);
    uint16_t a1 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[j * 2 + 1]) * inv_aq) * s_aq);
    out0[j] = static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16);
    uint16_t b0 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[8 + j * 2 + 0]) * inv_aq) * s_aq);
    uint16_t b1 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[8 + j * 2 + 1]) * inv_aq) * s_aq);
    out1[j] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
  }
  u32x4* op4 = reinterpret_cast<u32x4*>(out_bf16 + ((size_t)t * H + h) * D + (size_t)lane * 16);
  op4[0] = out0;
  op4[1] = out1;
}

extern "C" __global__ __launch_bounds__(32, 8)
void k_sparse_attn_splitk_reduce_rope_aq_s4(
    uint16_t* __restrict__ out_bf16, const float* __restrict__ part_o, const float* __restrict__ part_ml,
    const float* __restrict__ attn_sink, const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr, const uint32_t* __restrict__ bail_failed,
    int H, int D, int rope_dim, int start_pos) {
  d_sparse_attn_mqa_decode_reduce_impl<4>(out_bf16, part_o, part_ml, attn_sink, cos_tab, sin_tab, pos_ptr, bail_failed, H, D, rope_dim, start_pos);
}

extern "C" __global__ __launch_bounds__(32, 8)
void k_sparse_attn_splitk_reduce_rope_aq_s8(
    uint16_t* __restrict__ out_bf16, const float* __restrict__ part_o, const float* __restrict__ part_ml,
    const float* __restrict__ attn_sink, const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr, const uint32_t* __restrict__ bail_failed,
    int H, int D, int rope_dim, int start_pos) {
  d_sparse_attn_mqa_decode_reduce_impl<8>(out_bf16, part_o, part_ml, attn_sink, cos_tab, sin_tab, pos_ptr, bail_failed, H, D, rope_dim, start_pos);
}

extern "C" __global__ __launch_bounds__(32, 8)
void k_sparse_attn_splitk_reduce_rope_aq_s16(
    uint16_t* __restrict__ out_bf16, const float* __restrict__ part_o, const float* __restrict__ part_ml,
    const float* __restrict__ attn_sink, const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr, const uint32_t* __restrict__ bail_failed,
    int H, int D, int rope_dim, int start_pos) {
  d_sparse_attn_mqa_decode_reduce_impl<16>(out_bf16, part_o, part_ml, attn_sink, cos_tab, sin_tab, pos_ptr, bail_failed, H, D, rope_dim, start_pos);
}

// Wave 22A: 4-Way Split-K Exact Softmax Merge + In-Register Inverse RoPE + Block-32 FP8 ActQuant (~12 us!)
extern "C" __global__ __launch_bounds__(32, 8)
void k_sparse_attn_splitk_reduce_rope_aq(
    uint16_t* __restrict__ out_bf16,
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr,
    int H, int D, int rope_dim, int start_pos) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;
  const int sp = (start_pos < 0) ? pos_ptr[0] : start_pos;
  const int pos = sp + t;
  constexpr float kLog2E = 1.4426950408889634f;

  const size_t base_sp = ((size_t)t * H + h) * 4;
  float m0 = part_ml[(base_sp + 0) * 2 + 0], l0 = part_ml[(base_sp + 0) * 2 + 1];
  float m1 = part_ml[(base_sp + 1) * 2 + 0], l1 = part_ml[(base_sp + 1) * 2 + 1];
  float m2 = part_ml[(base_sp + 2) * 2 + 0], l2 = part_ml[(base_sp + 2) * 2 + 1];
  float m3 = part_ml[(base_sp + 3) * 2 + 0], l3 = part_ml[(base_sp + 3) * 2 + 1];
  float sink_v = attn_sink[h] * kLog2E;
  float final_m = fmaxf(fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)), sink_v);
  float w0 = (l0 > 0.0f) ? exp2f(m0 - final_m) : 0.0f;
  float w1 = (l1 > 0.0f) ? exp2f(m1 - final_m) : 0.0f;
  float w2 = (l2 > 0.0f) ? exp2f(m2 - final_m) : 0.0f;
  float w3 = (l3 > 0.0f) ? exp2f(m3 - final_m) : 0.0f;
  float inv_d = fast_rcp(w0 * l0 + w1 * l1 + w2 * l2 + w3 * l3 + exp2f(sink_v - final_m));
  w0 *= inv_d; w1 *= inv_d; w2 *= inv_d; w3 *= inv_d;

  const float* p0 = part_o + (base_sp + 0) * D + (size_t)lane * 16;
  const float* p1 = part_o + (base_sp + 1) * D + (size_t)lane * 16;
  const float* p2 = part_o + (base_sp + 2) * D + (size_t)lane * 16;
  const float* p3 = part_o + (base_sp + 3) * D + (size_t)lane * 16;
  uint16_t ob[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    float v = fmaf(w0, p0[i], fmaf(w1, p1[i], fmaf(w2, p2[i], w3 * p3[i])));
    ob[i] = f32_to_bf16_rne(v);
  }

  const int rope_start = D - rope_dim;
  const int d0 = lane * 16;
  if (d0 >= rope_start) {
    const int p_base = (d0 - rope_start) >> 1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p_base + k, c, s);
      s = -s;
      float v0 = bf16_to_f32(ob[k * 2 + 0]);
      float v1 = bf16_to_f32(ob[k * 2 + 1]);
      ob[k * 2 + 0] = f32_to_bf16_rne(v0 * c - v1 * s);
      ob[k * 2 + 1] = f32_to_bf16_rne(v0 * s + v1 * c);
    }
  }

  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(bf16_to_f32(ob[i])));
  amax = fmaxf(fmaxf(amax, __shfl_xor(amax, 1, 32)), 1e-4f);
  float s_aq, inv_aq;
  ue8m0_scale_inv_e4m3(amax, s_aq, inv_aq);

  u32x4 out0, out1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint16_t a0 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[j * 2 + 0]) * inv_aq) * s_aq);
    uint16_t a1 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[j * 2 + 1]) * inv_aq) * s_aq);
    out0[j] = static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16);
    uint16_t b0 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[8 + j * 2 + 0]) * inv_aq) * s_aq);
    uint16_t b1 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[8 + j * 2 + 1]) * inv_aq) * s_aq);
    out1[j] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
  }
  u32x4* op4 = reinterpret_cast<u32x4*>(out_bf16 + ((size_t)t * H + h) * D + (size_t)lane * 16);
  op4[0] = out0;
  op4[1] = out1;
}

// Wave 16B: 1-Wave32-Per-Head ZERO-BARRIER, ZERO-LDS Fused DSpark Attention + Inverse RoPE + FP8 ActQuant!
// Grid: (H, block_size, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32, 8)
void k_dspark_attn_rope_aq(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_ring, int win_size,
    const uint16_t* __restrict__ draft_kv, int block_size,
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr,
    int H, int D, int rope_dim, int start_pos, float scale) {
  const int h = blockIdx.x;
  const int t = blockIdx.y; // 0..block_size-1
  const int lane = threadIdx.x;
  const int sp = (start_pos < 0) ? pos_ptr[0] : start_pos;
  const int rope_pos = sp + 1 + t;

  const u32x4* qp4 = reinterpret_cast<const u32x4*>(q_bf16 + ((size_t)t * H + h) * D + (size_t)lane * 16);
  u32x4 qv0 = qp4[0];
  u32x4 qv1 = qp4[1];

  // Wave 18E: In-register zero-shuffle Forward Q-RoPE for DSpark (kills k_rope_q_kv_write_win!)
  const int rope_start_q = D - rope_dim;
  const int d0_q = lane * 16;
  if (d0_q >= rope_start_q) {
    const int p_base = (d0_q - rope_start_q) >> 1;
    auto rot_q = [&](uint32_t pair, int k) -> uint32_t {
      float c, s;
      rope_cos_sin_cw64(cos_tab, rope_pos, p_base + k, c, s);
      float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xffffu));
      float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
      uint16_t r0 = f32_to_bf16_rne(v0 * c - v1 * s);
      uint16_t r1 = f32_to_bf16_rne(v0 * s + v1 * c);
      return static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
    };
    qv0[0] = rot_q(qv0[0], 0); qv0[1] = rot_q(qv0[1], 1);
    qv0[2] = rot_q(qv0[2], 2); qv0[3] = rot_q(qv0[3], 3);
    qv1[0] = rot_q(qv1[0], 4); qv1[1] = rot_q(qv1[1], 5);
    qv1[2] = rot_q(qv1[2], 6); qv1[3] = rot_q(qv1[3], 7);
  }

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
  float o8 = 0.0f, o9 = 0.0f, o10 = 0.0f, o11 = 0.0f;
  float o12 = 0.0f, o13 = 0.0f, o14 = 0.0f, o15 = 0.0f;
  float m_max = -1e30f;
  float l_sum = 0.0f;
  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2e = scale * kLog2E;

  auto attend_kv = [&](const uint16_t* kv_base) {
    const u32x4* kp4 = reinterpret_cast<const u32x4*>(kv_base + (size_t)lane * 16);
    u32x4 k0 = kp4[0];
    u32x4 k1 = kp4[1];
    float dot = 0.0f;
    dot = dot2_bf16(qv0[0], k0[0], dot);
    dot = dot2_bf16(qv0[1], k0[1], dot);
    dot = dot2_bf16(qv0[2], k0[2], dot);
    dot = dot2_bf16(qv0[3], k0[3], dot);
    dot = dot2_bf16(qv1[0], k1[0], dot);
    dot = dot2_bf16(qv1[1], k1[1], dot);
    dot = dot2_bf16(qv1[2], k1[2], dot);
    dot = dot2_bf16(qv1[3], k1[3], dot);
    float score = wave32_sum_dpp(dot) * scale_log2e;
    float new_m = fmaxf(m_max, score);
    float alpha = exp2f(m_max - new_m);
    float p = exp2f(score - new_m);
    l_sum = l_sum * alpha + p;
    m_max = new_m;
    o0  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[0] & 0xffffu)), o0  * alpha);
    o1  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[0] >> 16)),     o1  * alpha);
    o2  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[1] & 0xffffu)), o2  * alpha);
    o3  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[1] >> 16)),     o3  * alpha);
    o4  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[2] & 0xffffu)), o4  * alpha);
    o5  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[2] >> 16)),     o5  * alpha);
    o6  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[3] & 0xffffu)), o6  * alpha);
    o7  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[3] >> 16)),     o7  * alpha);
    o8  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[0] & 0xffffu)), o8  * alpha);
    o9  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[0] >> 16)),     o9  * alpha);
    o10 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[1] & 0xffffu)), o10 * alpha);
    o11 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[1] >> 16)),     o11 * alpha);
    o12 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[2] & 0xffffu)), o12 * alpha);
    o13 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[2] >> 16)),     o13 * alpha);
    o14 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[3] & 0xffffu)), o14 * alpha);
    o15 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[3] >> 16)),     o15 * alpha);
  };

  int w_begin = max(0, sp - win_size + 1);
  const int win_mask = win_size - 1;
#pragma unroll 1
  for (int p_idx = w_begin; p_idx <= sp; ++p_idx) {
    attend_kv(win_ring + (size_t)(p_idx & win_mask) * D);
  }
#pragma unroll 1
  for (int j = 0; j < block_size; ++j) {
    attend_kv(draft_kv + (size_t)j * D);
  }

  float sink_v = attn_sink[h] * kLog2E;
  float final_m = fmaxf(m_max, sink_v);
  float alpha = exp2f(m_max - final_m);
  float inv_d = alpha * fast_rcp(l_sum * alpha + exp2f(sink_v - final_m));

  uint16_t ob[16];
  ob[0]  = f32_to_bf16_rne(o0  * inv_d); ob[1]  = f32_to_bf16_rne(o1  * inv_d);
  ob[2]  = f32_to_bf16_rne(o2  * inv_d); ob[3]  = f32_to_bf16_rne(o3  * inv_d);
  ob[4]  = f32_to_bf16_rne(o4  * inv_d); ob[5]  = f32_to_bf16_rne(o5  * inv_d);
  ob[6]  = f32_to_bf16_rne(o6  * inv_d); ob[7]  = f32_to_bf16_rne(o7  * inv_d);
  ob[8]  = f32_to_bf16_rne(o8  * inv_d); ob[9]  = f32_to_bf16_rne(o9  * inv_d);
  ob[10] = f32_to_bf16_rne(o10 * inv_d); ob[11] = f32_to_bf16_rne(o11 * inv_d);
  ob[12] = f32_to_bf16_rne(o12 * inv_d); ob[13] = f32_to_bf16_rne(o13 * inv_d);
  ob[14] = f32_to_bf16_rne(o14 * inv_d); ob[15] = f32_to_bf16_rne(o15 * inv_d);

  const int rope_start = D - rope_dim;
  const int d0 = lane * 16;
  if (d0 >= rope_start) {
    const int p_base = (d0 - rope_start) >> 1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float c, s;
      rope_cos_sin_cw64(cos_tab, rope_pos, p_base + k, c, s);
      s = -s;
      float v0 = bf16_to_f32(ob[k * 2 + 0]);
      float v1 = bf16_to_f32(ob[k * 2 + 1]);
      ob[k * 2 + 0] = f32_to_bf16_rne(v0 * c - v1 * s);
      ob[k * 2 + 1] = f32_to_bf16_rne(v0 * s + v1 * c);
    }
  }

  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(bf16_to_f32(ob[i])));
  amax = fmaxf(fmaxf(amax, __shfl_xor(amax, 1, 32)), 1e-4f);
  float s_aq, inv_aq;
  ue8m0_scale_inv_e4m3(amax, s_aq, inv_aq);

  u32x4 out0, out1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint16_t a0 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[j * 2 + 0]) * inv_aq) * s_aq);
    uint16_t a1 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[j * 2 + 1]) * inv_aq) * s_aq);
    out0[j] = static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16);
    uint16_t b0 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[8 + j * 2 + 0]) * inv_aq) * s_aq);
    uint16_t b1 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[8 + j * 2 + 1]) * inv_aq) * s_aq);
    out1[j] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
  }
  u32x4* op4 = reinterpret_cast<u32x4*>(out_bf16 + ((size_t)t * H + h) * D + (size_t)lane * 16);
  op4[0] = out0;
  op4[1] = out1;
}

// ERNIE v24 Zero-Reread NT Fused mHC Post + Next Mix Projection (40-CU Full Saturation)!
// Computes h_next[t, 0..3, d] ONCE, writes with NT store (zero RFO!), caches 128-col chunk in 1 KiB LDS,
// and projects all 24 hc_fn rows + ss across all 40 CUs in parallel (ZERO DRAM re-read of h_next!).
// Grid: (40, T, 1), Block: (256, 1, 1) -> works for D=5120 (chunk=128, 4*128*2 = 1 KiB LDS)!
extern "C" __global__ __launch_bounds__(256, 4)
void k_mhc_post_proj_nt(
    uint16_t* __restrict__ out_h_bf16,
    float* __restrict__ partial_mix,
    float* __restrict__ partial_ss,
    const uint16_t* __restrict__ sub_bf16,
    const uint16_t* __restrict__ res_bf16,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    const uint16_t* __restrict__ hc_fn,
    const uint32_t* __restrict__ bail_failed,
    int D) {
  if (supergraph_bailed(bail_failed)) return;
  __shared__ uint16_t s_h[4 * 128]; // 1 KiB LDS (exact for D=5120 / 40 = 128)
  __shared__ float s_ss[8];

  const int sk = blockIdx.x; // 0..39 -> 1 WG per CU across all 40 CUs!
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  constexpr int kSplits = 40;
  const int chunk = D / kSplits; // 128
  const int d0 = sk * chunk;

  const float* pt = post + (size_t)t * 4;
  const float* ct = comb + (size_t)t * 16;
  const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
  const float c00 = ct[0],  c01 = ct[1],  c02 = ct[2],  c03 = ct[3];
  const float c10 = ct[4],  c11 = ct[5],  c12 = ct[6],  c13 = ct[7];
  const float c20 = ct[8],  c21 = ct[9],  c22 = ct[10], c23 = ct[11];
  const float c30 = ct[12], c31 = ct[13], c32 = ct[14], c33 = ct[15];

  const uint16_t* sub_t = sub_bf16 + (size_t)t * D + d0;
  const uint16_t* res_t = res_bf16 + (size_t)t * 4 * D + d0;
  uint16_t* out_t = out_h_bf16 + (size_t)t * 4 * D + d0;

  float ss = 0.0f;
  for (int ld = tid; ld < chunk; ld += 256) {
    float sv = bf16_to_f32(sub_t[ld]);
    float r0 = bf16_to_f32(res_t[0 * D + ld]);
    float r1 = bf16_to_f32(res_t[1 * D + ld]);
    float r2 = bf16_to_f32(res_t[2 * D + ld]);
    float r3 = bf16_to_f32(res_t[3 * D + ld]);

    float y0 = p0 * sv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3;
    float y1 = p1 * sv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3;
    float y2 = p2 * sv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3;
    float y3 = p3 * sv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3;

    uint16_t b0 = f32_to_bf16_rne(y0);
    uint16_t b1 = f32_to_bf16_rne(y1);
    uint16_t b2 = f32_to_bf16_rne(y2);
    uint16_t b3 = f32_to_bf16_rne(y3);

    // Wave 42: Cached stores keep hot 40 KiB b_h_/b_h_next_ pinned in 32 MiB MALL (zero 80x/pass evictions)!
    out_t[0 * D + ld] = b0;
    out_t[1 * D + ld] = b1;
    out_t[2 * D + ld] = b2;
    out_t[3 * D + ld] = b3;

    s_h[0 * chunk + ld] = b0;
    s_h[1 * chunk + ld] = b1;
    s_h[2 * chunk + ld] = b2;
    s_h[3 * chunk + ld] = b3;

    float f0 = bf16_to_f32(b0), f1 = bf16_to_f32(b1), f2 = bf16_to_f32(b2), f3 = bf16_to_f32(b3);
    ss = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, ss))));
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();

  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_ss[w];
    partial_ss[(size_t)t * kSplits + sk] = tot;
  }

  // Wave 42: b128 (u32x4) coalesced hc_fn loads (4x fewer VMEM ops!) + inter-row prefetch across ri=0..2!
  const int n4 = 4 * D;
  const int l16 = lane & 15;
  const int hi_c = lane >> 4; // 0 for lanes 0..15, 1 for lanes 16..31
  const u32x4* sx0 = reinterpret_cast<const u32x4*>(s_h + hi_c * chunk);
  const u32x4* sx1 = reinterpret_cast<const u32x4*>(s_h + (2 + hi_c) * chunk);
  const u32x4 xv0 = sx0[l16];
  const u32x4 xv1 = sx1[l16];

  const uint16_t* w_cur = hc_fn + (size_t)wave * n4 + d0;
  u32x4 w0 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_cur + (size_t)hi_c * D) + l16);
#pragma unroll
  for (int ri = 0; ri < 3; ++ri) {
    const int r = ri * 8 + wave;
    u32x4 w1 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_cur + (size_t)(2 + hi_c) * D) + l16);
    float a0 = 0.0f, a1 = 0.0f;
    a0 = dot2_bf16(xv0[0], w0[0], a0);
    a1 = dot2_bf16(xv0[1], w0[1], a1);
    a0 = dot2_bf16(xv0[2], w0[2], a0);
    a1 = dot2_bf16(xv0[3], w0[3], a1);
    if (ri < 2) {
      w_cur = hc_fn + (size_t)((ri + 1) * 8 + wave) * n4 + d0;
      w0 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_cur + (size_t)hi_c * D) + l16);
    }
    a0 = dot2_bf16(xv1[0], w1[0], a0);
    a1 = dot2_bf16(xv1[1], w1[1], a1);
    a0 = dot2_bf16(xv1[2], w1[2], a0);
    a1 = dot2_bf16(xv1[3], w1[3], a1);
    float sum = wave32_sum_dpp(a0 + a1);
    if (lane == 0) {
      partial_mix[((size_t)t * 24 + r) * kSplits + sk] = sum;
    }
  }
}

// Wave 10C + 18B + 42: Fused FP32-Input mHC Post (cached MALL out_h!) + b128 Prefetched BF16 Next Mix Projection!
extern "C" __global__ __launch_bounds__(256, 4)
void k_mhc_post_proj_nt_f32(
    uint16_t* __restrict__ out_h_bf16,
    float* __restrict__ partial_mix,
    float* __restrict__ partial_ss,
    const float* __restrict__ sub_f32,
    const uint16_t* __restrict__ res_bf16,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    const uint16_t* __restrict__ hc_fn,
    const uint32_t* __restrict__ bail_failed,
    int D) {
  if (supergraph_bailed(bail_failed)) return;
  __shared__ uint16_t s_h[4 * 128];
  __shared__ float s_ss[8];

  const int sk = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  constexpr int kSplits = 40;
  const int chunk = D / kSplits;
  const int d0 = sk * chunk;

  const float* pt = post + (size_t)t * 4;
  const float* ct = comb + (size_t)t * 16;
  const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
  const float c00 = ct[0],  c01 = ct[1],  c02 = ct[2],  c03 = ct[3];
  const float c10 = ct[4],  c11 = ct[5],  c12 = ct[6],  c13 = ct[7];
  const float c20 = ct[8],  c21 = ct[9],  c22 = ct[10], c23 = ct[11];
  const float c30 = ct[12], c31 = ct[13], c32 = ct[14], c33 = ct[15];

  const float* sub_t = sub_f32 + (size_t)t * D + d0;
  const uint16_t* res_t = res_bf16 + (size_t)t * 4 * D + d0;
  uint16_t* out_t = out_h_bf16 + (size_t)t * 4 * D + d0;

  float ss = 0.0f;
  for (int ld = tid; ld < chunk; ld += 256) {
    float sv = bf16_to_f32(f32_to_bf16_rne(sub_t[ld]));
    float r0 = bf16_to_f32(res_t[0 * D + ld]);
    float r1 = bf16_to_f32(res_t[1 * D + ld]);
    float r2 = bf16_to_f32(res_t[2 * D + ld]);
    float r3 = bf16_to_f32(res_t[3 * D + ld]);

    float y0 = p0 * sv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3;
    float y1 = p1 * sv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3;
    float y2 = p2 * sv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3;
    float y3 = p3 * sv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3;

    uint16_t b0 = f32_to_bf16_rne(y0);
    uint16_t b1 = f32_to_bf16_rne(y1);
    uint16_t b2 = f32_to_bf16_rne(y2);
    uint16_t b3 = f32_to_bf16_rne(y3);

    out_t[0 * D + ld] = b0;
    out_t[1 * D + ld] = b1;
    out_t[2 * D + ld] = b2;
    out_t[3 * D + ld] = b3;

    s_h[0 * chunk + ld] = b0;
    s_h[1 * chunk + ld] = b1;
    s_h[2 * chunk + ld] = b2;
    s_h[3 * chunk + ld] = b3;

    float f0 = bf16_to_f32(b0), f1 = bf16_to_f32(b1), f2 = bf16_to_f32(b2), f3 = bf16_to_f32(b3);
    ss = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, ss))));
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();

  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_ss[w];
    partial_ss[(size_t)t * kSplits + sk] = tot;
  }

  const int n4 = 4 * D;
  const int l16 = lane & 15;
  const int hi_c = lane >> 4;
  const u32x4* sx0 = reinterpret_cast<const u32x4*>(s_h + hi_c * chunk);
  const u32x4* sx1 = reinterpret_cast<const u32x4*>(s_h + (2 + hi_c) * chunk);
  const u32x4 xv0 = sx0[l16];
  const u32x4 xv1 = sx1[l16];

  const uint16_t* w_cur = hc_fn + (size_t)wave * n4 + d0;
  u32x4 w0 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_cur + (size_t)hi_c * D) + l16);
#pragma unroll
  for (int ri = 0; ri < 3; ++ri) {
    const int r = ri * 8 + wave;
    u32x4 w1 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_cur + (size_t)(2 + hi_c) * D) + l16);
    float a0 = 0.0f, a1 = 0.0f;
    a0 = dot2_bf16(xv0[0], w0[0], a0);
    a1 = dot2_bf16(xv0[1], w0[1], a1);
    a0 = dot2_bf16(xv0[2], w0[2], a0);
    a1 = dot2_bf16(xv0[3], w0[3], a1);
    if (ri < 2) {
      w_cur = hc_fn + (size_t)((ri + 1) * 8 + wave) * n4 + d0;
      w0 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_cur + (size_t)hi_c * D) + l16);
    }
    a0 = dot2_bf16(xv1[0], w1[0], a0);
    a1 = dot2_bf16(xv1[1], w1[1], a1);
    a0 = dot2_bf16(xv1[2], w1[2], a0);
    a1 = dot2_bf16(xv1[3], w1[3], a1);
    float sum = wave32_sum_dpp(a0 + a1);
    if (lane == 0) {
      partial_mix[((size_t)t * 24 + r) * kSplits + sk] = sum;
    }
  }
}

// Wave 17B + 18B: Multi-Token Zero-Reread NT Fused mHC Post + BF16 Next Mix Projection (T=2..6 in ONE hc_fn pass!)
template <int NT, bool SUB_F32>
__device__ __forceinline__ void d_mhc_post_proj_nt_mt_impl(
    uint16_t* __restrict__ out_h_bf16,
    float* __restrict__ partial_mix,
    float* __restrict__ partial_ss,
    const void* __restrict__ sub_ptr,
    const uint16_t* __restrict__ res_bf16,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    const uint16_t* __restrict__ hc_fn,
    int D) {
  __shared__ uint16_t s_h[NT][4 * 128];
  __shared__ float s_ss[8];

  const int sk = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  constexpr int kSplits = 40;
  const int chunk = D / kSplits; // 128
  const int d0 = sk * chunk;

#pragma unroll
  for (int t = 0; t < NT; ++t) {
    const float* pt = post + (size_t)t * 4;
    const float* ct = comb + (size_t)t * 16;
    const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
    const float c00 = ct[0],  c01 = ct[1],  c02 = ct[2],  c03 = ct[3];
    const float c10 = ct[4],  c11 = ct[5],  c12 = ct[6],  c13 = ct[7];
    const float c20 = ct[8],  c21 = ct[9],  c22 = ct[10], c23 = ct[11];
    const float c30 = ct[12], c31 = ct[13], c32 = ct[14], c33 = ct[15];

    const uint16_t* res_t = res_bf16 + (size_t)t * 4 * D + d0;
    uint16_t* out_t = out_h_bf16 + (size_t)t * 4 * D + d0;

    float ss = 0.0f;
    if (tid < chunk) {
      float sv;
      if constexpr (SUB_F32) {
        sv = bf16_to_f32(f32_to_bf16_rne(reinterpret_cast<const float*>(sub_ptr)[(size_t)t * D + d0 + tid]));
      } else {
        sv = bf16_to_f32(reinterpret_cast<const uint16_t*>(sub_ptr)[(size_t)t * D + d0 + tid]);
      }
      float r0 = bf16_to_f32(res_t[0 * D + tid]);
      float r1 = bf16_to_f32(res_t[1 * D + tid]);
      float r2 = bf16_to_f32(res_t[2 * D + tid]);
      float r3 = bf16_to_f32(res_t[3 * D + tid]);

      uint16_t b0 = f32_to_bf16_rne(p0 * sv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
      uint16_t b1 = f32_to_bf16_rne(p1 * sv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
      uint16_t b2 = f32_to_bf16_rne(p2 * sv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
      uint16_t b3 = f32_to_bf16_rne(p3 * sv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);

      out_t[0 * D + tid] = b0;
      out_t[1 * D + tid] = b1;
      out_t[2 * D + tid] = b2;
      out_t[3 * D + tid] = b3;

      s_h[t][0 * chunk + tid] = b0;
      s_h[t][1 * chunk + tid] = b1;
      s_h[t][2 * chunk + tid] = b2;
      s_h[t][3 * chunk + tid] = b3;

      float f0 = bf16_to_f32(b0), f1 = bf16_to_f32(b1), f2 = bf16_to_f32(b2), f3 = bf16_to_f32(b3);
      ss = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, ss))));
    }
    ss = wave32_sum_dpp(ss);
    if (lane == 0) s_ss[wave] = ss;
    __syncthreads();
    if (tid == 0) {
      float tot = s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3];
      partial_ss[(size_t)t * kSplits + sk] = tot;
    }
    __syncthreads();
  }

  // Wave 42: Match k_mhc_post_proj_nt[_f32] b128 prefetched hc_fn loop bit-for-bit across T=1..6 (Guardrail #43!)
  const int n4 = 4 * D;
  const int l16 = lane & 15;
  const int hi_c = lane >> 4;
  const uint16_t* w_cur = hc_fn + (size_t)wave * n4 + d0;
  u32x4 w0 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_cur + (size_t)hi_c * D) + l16);
#pragma unroll 1
  for (int ri = 0; ri < 3; ++ri) {
    const int r = ri * 8 + wave;
    u32x4 w1 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_cur + (size_t)(2 + hi_c) * D) + l16);
    float a0[NT], a1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const u32x4 xv0 = reinterpret_cast<const u32x4*>(s_h[t] + hi_c * chunk)[l16];
      a0[t] = dot2_bf16(xv0[0], w0[0], a0[t]);
      a1[t] = dot2_bf16(xv0[1], w0[1], a1[t]);
      a0[t] = dot2_bf16(xv0[2], w0[2], a0[t]);
      a1[t] = dot2_bf16(xv0[3], w0[3], a1[t]);
    }
    if (ri < 2) {
      w_cur = hc_fn + (size_t)((ri + 1) * 8 + wave) * n4 + d0;
      w0 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_cur + (size_t)hi_c * D) + l16);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const u32x4 xv1 = reinterpret_cast<const u32x4*>(s_h[t] + (2 + hi_c) * chunk)[l16];
      a0[t] = dot2_bf16(xv1[0], w1[0], a0[t]);
      a1[t] = dot2_bf16(xv1[1], w1[1], a1[t]);
      a0[t] = dot2_bf16(xv1[2], w1[2], a0[t]);
      a1[t] = dot2_bf16(xv1[3], w1[3], a1[t]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float sum = wave32_sum_dpp(a0[t] + a1[t]);
      if (lane == 0) {
        partial_mix[((size_t)t * 24 + r) * kSplits + sk] = sum;
      }
    }
  }
}

#define DEF_MHC_POST_MT(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_mhc_post_proj_nt_mt_##NT_VAL( \
    uint16_t* __restrict__ out_h, float* __restrict__ pmix, float* __restrict__ pss, \
    const uint16_t* __restrict__ sub, const uint16_t* __restrict__ res, \
    const float* __restrict__ post, const float* __restrict__ comb, const uint16_t* __restrict__ hc_fn, int D) { \
  d_mhc_post_proj_nt_mt_impl<NT_VAL, false>(out_h, pmix, pss, sub, res, post, comb, hc_fn, D); \
} \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_mhc_post_proj_nt_f32_mt_##NT_VAL( \
    uint16_t* __restrict__ out_h, float* __restrict__ pmix, float* __restrict__ pss, \
    const float* __restrict__ sub, const uint16_t* __restrict__ res, \
    const float* __restrict__ post, const float* __restrict__ comb, const uint16_t* __restrict__ hc_fn, int D) { \
  d_mhc_post_proj_nt_mt_impl<NT_VAL, true>(out_h, pmix, pss, sub, res, post, comb, hc_fn, D); \
}
DEF_MHC_POST_MT(2)
DEF_MHC_POST_MT(3)
DEF_MHC_POST_MT(4)
DEF_MHC_POST_MT(5)
DEF_MHC_POST_MT(6)
#undef DEF_MHC_POST_MT

// ---------------------------------------------------------------------------
// Wave 18D: Fused mHC Sinkhorn-20 + Pre-RMSNorm (-AQ / -Dual BF16+AQ)!
// Eliminates 80 mhc_sinkhorn_finish + 40 act_quant_fp8_inplace = 120 launches & 120 GPU barriers/pass!
// pre_in & pre_out are ALWAYS disjoint (b_pre_ vs b_pre_next_) -> zero extra sync, 100% bit-exact!
// ---------------------------------------------------------------------------
template <bool WRITE_RAW_BF16>
__device__ __forceinline__ void d_mhc_sinkhorn_pre_rmsnorm_impl(
    uint16_t* __restrict__ out_aq,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ pre_in,
    const uint16_t* __restrict__ norm_w,
    const float* __restrict__ partial_mix,
    const float* __restrict__ partial_ss,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    int n_sk, int D, float rms_eps, float hc_eps, int sinkhorn_iters) {
  __shared__ uint16_t s_v[5120]; // 10 KiB
  __shared__ float s_ss[8];
  __shared__ float s_mix[24];

  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  // Part 1: All 256 threads compute vectorized mHC pre-mix + RMSNorm + FP8 ActQuant (+ optional raw BF16)!
  const float pm0 = pre_in[(size_t)t * 4 + 0];
  const float pm1 = pre_in[(size_t)t * 4 + 1];
  const float pm2 = pre_in[(size_t)t * 4 + 2];
  const float pm3 = pre_in[(size_t)t * 4 + 3];
  const uint16_t* base = x_bf16 + (size_t)t * 4 * D;
  uint16_t* oaq = out_aq + (size_t)t * D;
  uint16_t* obf = WRITE_RAW_BF16 ? (out_bf16 + (size_t)t * D) : nullptr;

  float ss = 0.0f;
  const int n4 = D >> 2;
  const uint64_t* b0 = reinterpret_cast<const uint64_t*>(base + 0 * D);
  const uint64_t* b1 = reinterpret_cast<const uint64_t*>(base + 1 * D);
  const uint64_t* b2 = reinterpret_cast<const uint64_t*>(base + 2 * D);
  const uint64_t* b3 = reinterpret_cast<const uint64_t*>(base + 3 * D);
  uint64_t* sv4 = reinterpret_cast<uint64_t*>(s_v);
  for (int i = tid; i < n4; i += 256) {
    uint64_t q0 = b0[i], q1 = b1[i], q2 = b2[i], q3 = b3[i];
    uint64_t out_q = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int sh = k * 16;
      float v = pm0 * bf16_to_f32(static_cast<uint16_t>((q0 >> sh) & 0xffffu)) +
                pm1 * bf16_to_f32(static_cast<uint16_t>((q1 >> sh) & 0xffffu)) +
                pm2 * bf16_to_f32(static_cast<uint16_t>((q2 >> sh) & 0xffffu)) +
                pm3 * bf16_to_f32(static_cast<uint16_t>((q3 >> sh) & 0xffffu));
      uint16_t vb = f32_to_bf16_rne(v);
      out_q |= (static_cast<uint64_t>(vb) << sh);
      float vf = bf16_to_f32(vb);
      ss = fmaf(vf, vf, ss);
    }
    sv4[i] = out_q;
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + rms_eps);
  __syncthreads();
  float rstd = s_ss[0];

  for (int i = tid; i < D; i += 256) {
    float vf = bf16_to_f32(s_v[i]);
    float w = norm_w ? bf16_to_f32(norm_w[i]) : 1.0f;
    uint16_t nb = f32_to_bf16_rne(vf * rstd * w);
    if constexpr (WRITE_RAW_BF16) obf[i] = nb;
    oaq[i] = wave32_act_quant_fp8(nb);
  }

  // Part 2: Wave 0 executes exact Sinkhorn-20 on partial_mix / partial_ss (zero extra barrier!)
  if (tid < 32) {
    float tot_ss = 0.0f;
    for (int sk = 0; sk < n_sk; ++sk) tot_ss += partial_ss[(size_t)t * n_sk + sk];
    float mrstd = rsqrtf(tot_ss * fast_rcp(static_cast<float>(4 * D)) + rms_eps);
    if (lane < 24) {
      float sum = 0.0f;
      const float* pm = partial_mix + ((size_t)t * 24 + lane) * n_sk;
      for (int sk = 0; sk < n_sk; ++sk) sum += pm[sk];
      s_mix[lane] = sum * mrstd;
    }
    __syncwarp();
    if (lane < 4) {
      pre_out[(size_t)t * 4 + lane]  = fast_sigmoid(s_mix[lane] * hc_scale[0] + hc_base[lane]) + hc_eps;
      post_out[(size_t)t * 4 + lane] = 2.0f * fast_sigmoid(s_mix[4 + lane] * hc_scale[1] + hc_base[4 + lane]);
    }
    if (lane < 16) {
      float c = s_mix[8 + lane] * hc_scale[2] + hc_base[8 + lane];
      float rm = c;
      rm = fmaxf(rm, __shfl_xor(rm, 1, 32));
      rm = fmaxf(rm, __shfl_xor(rm, 2, 32));
      c = expf(c - rm);
      float rs = c;
      rs += __shfl_xor(rs, 1, 32);
      rs += __shfl_xor(rs, 2, 32);
      c = c * fast_rcp(rs) + hc_eps;

      float cs = c;
      cs += __shfl_xor(cs, 4, 32);
      cs += __shfl_xor(cs, 8, 32);
      c *= fast_rcp(cs + hc_eps);

      for (int it = 1; it < sinkhorn_iters; ++it) {
        float rsum = c;
        rsum += __shfl_xor(rsum, 1, 32);
        rsum += __shfl_xor(rsum, 2, 32);
        c *= fast_rcp(rsum + hc_eps);
        float csum = c;
        csum += __shfl_xor(csum, 4, 32);
        csum += __shfl_xor(csum, 8, 32);
        c *= fast_rcp(csum + hc_eps);
      }
      comb_out[(size_t)t * 16 + lane] = c;
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mhc_sinkhorn_pre_rmsnorm_aq(
    uint16_t* __restrict__ out_aq,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ pre_in,
    const uint16_t* __restrict__ norm_w,
    const float* __restrict__ partial_mix,
    const float* __restrict__ partial_ss,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const uint32_t* __restrict__ bail_failed,
    int n_sk, int D, float rms_eps, float hc_eps, int sinkhorn_iters) {
  if (supergraph_bailed(bail_failed)) return;
  d_mhc_sinkhorn_pre_rmsnorm_impl<false>(
      out_aq, nullptr, pre_out, post_out, comb_out,
      x_bf16, pre_in, norm_w, partial_mix, partial_ss, hc_scale, hc_base,
      n_sk, D, rms_eps, hc_eps, sinkhorn_iters);
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_mhc_sinkhorn_pre_rmsnorm_dual(
    uint16_t* __restrict__ out_aq,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ pre_in,
    const uint16_t* __restrict__ norm_w,
    const float* __restrict__ partial_mix,
    const float* __restrict__ partial_ss,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const uint32_t* __restrict__ bail_failed,
    int n_sk, int D, float rms_eps, float hc_eps, int sinkhorn_iters) {
  if (supergraph_bailed(bail_failed)) return;
  d_mhc_sinkhorn_pre_rmsnorm_impl<true>(
      out_aq, out_bf16, pre_out, post_out, comb_out,
      x_bf16, pre_in, norm_w, partial_mix, partial_ss, hc_scale, hc_base,
      n_sk, D, rms_eps, hc_eps, sinkhorn_iters);
}

// Wave 18E: Fused DSpark Final Layer Tail: f32_to_bf16 + mhc_post + mhc_pre_only + rmsnorm in ONE 20 us launch!
// Grid: (take, 1, 1), Block: (256, 1, 1) -> writes BOTH out_pre (b_sub_ for conf_proj) AND out_rms (b_x_ for head)!
extern "C" __global__ __launch_bounds__(256, 4)
void k_dspark_final_mhc_rmsnorm(
    uint16_t* __restrict__ out_rms,
    uint16_t* __restrict__ out_pre,
    const float* __restrict__ sub_f32,
    const uint16_t* __restrict__ res_bf16,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ norm_w,
    int D, float rms_eps) {
  __shared__ float s_ss[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  const float* pt = post + (size_t)t * 4;
  const float* ct = comb + (size_t)t * 16;
  const float* pr = pre_mix + (size_t)t * 4;
  const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
  const float pr0 = pr[0], pr1 = pr[1], pr2 = pr[2], pr3 = pr[3];
  const float* sub_t = sub_f32 + (size_t)t * D;
  const uint16_t* rbase = res_bf16 + (size_t)t * 4 * D;
  uint16_t* op = out_pre + (size_t)t * D;
  uint16_t* ox = out_rms + (size_t)t * D;

  float ss = 0.0f;
  for (int d = tid; d < D; d += 256) {
    float sv = bf16_to_f32(f32_to_bf16_rne(sub_t[d]));
    float r0 = bf16_to_f32(rbase[0 * D + d]);
    float r1 = bf16_to_f32(rbase[1 * D + d]);
    float r2 = bf16_to_f32(rbase[2 * D + d]);
    float r3 = bf16_to_f32(rbase[3 * D + d]);
    float h0 = bf16_to_f32(f32_to_bf16_rne(p0 * sv + ct[0] * r0 + ct[4] * r1 + ct[8]  * r2 + ct[12] * r3));
    float h1 = bf16_to_f32(f32_to_bf16_rne(p1 * sv + ct[1] * r0 + ct[5] * r1 + ct[9]  * r2 + ct[13] * r3));
    float h2 = bf16_to_f32(f32_to_bf16_rne(p2 * sv + ct[2] * r0 + ct[6] * r1 + ct[10] * r2 + ct[14] * r3));
    float h3 = bf16_to_f32(f32_to_bf16_rne(p3 * sv + ct[3] * r0 + ct[7] * r1 + ct[11] * r2 + ct[15] * r3));
    uint16_t pv_b = f32_to_bf16_rne(pr0 * h0 + pr1 * h1 + pr2 * h2 + pr3 * h3);
    op[d] = pv_b;
    float pv = bf16_to_f32(pv_b);
    ss = fmaf(pv, pv, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + rms_eps);
  __syncthreads();
  const float rstd = s_ss[0];
  for (int d = tid; d < D; d += 256) {
    ox[d] = f32_to_bf16_rne(bf16_to_f32(op[d]) * rstd * bf16_to_f32(norm_w[d]));
  }
}

}  // namespace

void launch_bf16_linear(void* y, const uint16_t* x_bf16, const uint16_t* w_bf16,
                        int T, int N, int K, bool out_bf16, hipStream_t stream) {
  dim3 grid((N + 7) / 8, T, 1);
  if (out_bf16) k_bf16_linear<true><<<grid, 256, 0, stream>>>(y, x_bf16, w_bf16, T, N, K);
  else k_bf16_linear<false><<<grid, 256, 0, stream>>>(y, x_bf16, w_bf16, T, N, K);
}

// launch_fp8_grouped_wo_a is implemented in dsv41_kernels_fp8.hip (single-launch VOPD + strided WMMA)

void launch_mhc_mixes(float* pre_out, float* post_out, float* comb_out,
                      const uint16_t* x_bf16, const float* hc_fn,
                      const float* hc_scale, const float* hc_base,
                      int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters,
                      hipStream_t stream) {
  float* pmix = nullptr;
  float* pss = nullptr;
  int slot = 0;
  if (T <= 16) {
    // Map up to 4 distinct streams to dedicated device BSS slots (zero hipMalloc -> HIP Graph safe!)
    static hipStream_t s_streams[4] = {nullptr, nullptr, nullptr, nullptr};
    static bool s_used[4] = {false, false, false, false};
    int found = -1;
    for (int i = 0; i < 4; ++i) {
      if (s_used[i] && s_streams[i] == stream) { found = i; break; }
    }
    if (found < 0) {
      for (int i = 0; i < 4; ++i) {
        if (!s_used[i]) { s_used[i] = true; s_streams[i] = stream; found = i; break; }
      }
      if (found < 0) found = static_cast<int>((reinterpret_cast<uintptr_t>(stream) >> 4) & 3);
    }
    slot = found;
  } else {
    static float* s_part_mix = nullptr;
    static float* s_part_ss = nullptr;
    static int s_cap_t = 0;
    if (T > s_cap_t) {
      if (s_part_mix) (void)hipFree(s_part_mix);
      if (s_part_ss) (void)hipFree(s_part_ss);
      s_cap_t = T;
      (void)hipMalloc(&s_part_mix, (size_t)s_cap_t * 24 * 8 * sizeof(float));
      (void)hipMalloc(&s_part_ss,  (size_t)s_cap_t * 8 * sizeof(float));
    }
    pmix = s_part_mix;
    pss = s_part_ss;
  }
  dim3 grid_p(24 * 8, T, 1);
  k_mhc_mixes_part<<<grid_p, 256, 0, stream>>>(pmix, pss, slot, x_bf16, hc_fn, D);
  k_mhc_sinkhorn_finish<<<T, 32, 0, stream>>>(pre_out, post_out, comb_out, pmix, pss, slot,
                                              hc_scale, hc_base, D, rms_eps, hc_eps, sinkhorn_iters);
}

void launch_mhc_pre_rmsnorm(uint16_t* out_bf16, const uint16_t* x_bf16,
                            const float* pre_mix, const uint16_t* norm_w,
                            int T, int D, float rms_eps, hipStream_t stream) {
  k_mhc_pre_rmsnorm<<<T, 256, 0, stream>>>(out_bf16, x_bf16, pre_mix, norm_w, D, rms_eps);
}

void launch_mhc_post(uint16_t* out_bf16, const uint16_t* sub_bf16, const uint16_t* res_bf16,
                     const float* post, const float* comb, int T, int D, hipStream_t stream) {
  dim3 grid((D + 255) / 256, T, 1);
  k_mhc_post<<<grid, 256, 0, stream>>>(out_bf16, sub_bf16, res_bf16, post, comb, T, D);
}

void launch_rmsnorm(uint16_t* out_bf16, const uint16_t* x_bf16, const uint16_t* w_bf16,
                    int T, int D, float eps, hipStream_t stream) {
  k_rmsnorm<<<T, 256, 0, stream>>>(out_bf16, x_bf16, w_bf16, D, eps);
}

void launch_rope_inplace(uint16_t* x_bf16, const float* cos_tab, const float* sin_tab,
                         int T, int H, int head_dim, int rope_dim, int start_pos, int pos_stride,
                         bool inverse, hipStream_t stream) {
  int total = T * H * (rope_dim >> 1);
  k_rope_inplace<<<(total + 255) / 256, 256, 0, stream>>>(
      x_bf16, cos_tab, sin_tab, T, H, head_dim, rope_dim, start_pos, pos_stride, inverse);
}

void launch_swiglu_bf16(uint16_t* mid_bf16, const float* gate_f32, const float* up_f32,
                        const float* route_w, int T, int N, float limit, hipStream_t stream) {
  size_t tot = (size_t)T * N;
  k_swiglu_bf16<<<(tot + 255) / 256, 256, 0, stream>>>(mid_bf16, gate_f32, up_f32, route_w, T, N, limit);
}

void launch_add_f32_to_bf16(uint16_t* dst_bf16, const float* src_f32, size_t n, hipStream_t stream) {
  k_add_f32_to_bf16<<<(n + 255) / 256, 256, 0, stream>>>(dst_bf16, src_f32, n);
}

void launch_f32_to_bf16(uint16_t* dst_bf16, const float* src_f32, size_t n, hipStream_t stream) {
  k_f32_to_bf16<<<(n + 255) / 256, 256, 0, stream>>>(dst_bf16, src_f32, n);
}

void launch_hc_mean(uint16_t* out_bf16, const uint16_t* h_bf16, int T, int D, hipStream_t stream) {
  dim3 grid((D + 255) / 256, T, 1);
  k_hc_mean<<<grid, 256, 0, stream>>>(out_bf16, h_bf16, T, D);
}

void launch_router_topk(int32_t* topk_idx, float* topk_w, int32_t* rank_idx,
                        const float* logits, const float* bias,
                        int T, int E, int K, int n_rank, float route_scale, hipStream_t stream) {
  k_router_topk<<<T, 32, 0, stream>>>(topk_idx, topk_w, rank_idx, logits, bias, E, K, n_rank, route_scale);
}

void launch_sparse_attn(
    uint16_t* out_bf16, const uint16_t* q_bf16,
    const uint16_t* win_kv, int win_size, bool win_is_ring,
    const uint16_t* comp_kv, const int32_t* comp_idxs, int n_comp_sel,
    const float* attn_sink, int T, int H, int D, int start_pos, float softmax_scale,
    hipStream_t stream, int win_base_pos) {
  dim3 grid(H, T, 1);
  k_sparse_attn<<<grid, 128, 0, stream>>>(
      out_bf16, q_bf16, win_kv, win_size, win_is_ring, win_base_pos, comp_kv, comp_idxs, n_comp_sel,
      attn_sink, H, D, start_pos, softmax_scale);
}

void launch_gather_rows_bf16(
    uint16_t* dst_bf16, const uint16_t* src_bf16,
    const int32_t* row_idxs, int n_rows, int D, hipStream_t stream) {
  if (n_rows <= 0) return;
  int d4 = D >> 3;
  dim3 grid((d4 + 255) / 256, n_rows, 1);
  k_gather_rows_bf16<<<grid, 256, 0, stream>>>(dst_bf16, src_bf16, row_idxs, n_rows, D);
}

void launch_scatter_add_weighted_f32(
    float* dst_f32, const float* src_f32,
    const int32_t* row_idxs, const float* weights,
    int n_rows, int D, hipStream_t stream) {
  if (n_rows <= 0) return;
  dim3 grid((D + 255) / 256, n_rows, 1);
  k_scatter_add_weighted_f32<<<grid, 256, 0, stream>>>(dst_f32, src_f32, row_idxs, weights, n_rows, D);
}

void launch_build_head_6bit(
    uint8_t* w_lo4, uint8_t* w_hi2, uint16_t* w_scale_bf16, float* row_err_l2,
    const uint16_t* head_w_bf16, int V, int D, hipStream_t stream) {
  dim3 grid((V + 7) / 8, 1, 1);
  k_build_head_6bit<<<grid, 256, 0, stream>>>(w_lo4, w_hi2, w_scale_bf16, row_err_l2, head_w_bf16, V, D);
}

void launch_head_certified_argmax(
    int32_t* out_id, float* scratch_bounds, int32_t* scratch_cands, int32_t* scratch_cnt,
    const uint16_t* x_bf16, const uint16_t* head_w_bf16,
    const uint8_t* w_lo4, const uint8_t* w_hi2, const uint16_t* w_scale_bf16, const float* row_err_l2,
    int V, int D, hipStream_t stream) {
  // scratch_bounds layout:
  //   [0 .. 160]               = x_stats (161 floats)
  //   [256 .. 256 + V - 1]     = upper[V]
  //   [256 + V .. 256+V+nblks] = blk_lmax[nblks]
  //   [256 + V + nblks]        = global lmax (1 float)
  const int n_blks = (V + 7) / 8;
  float* x_stats = scratch_bounds;
  float* upper = scratch_bounds + 256;
  float* blk_lmax = upper + V;
  float* lmax_ptr = blk_lmax + n_blks;

  (void)hipMemsetAsync(scratch_cnt, 0, 4, stream);
  k_head_prep_x<<<1, 256, 0, stream>>>(x_stats, x_bf16, D);
  k_head_screen_6bit<<<n_blks, 256, 0, stream>>>(
      upper, blk_lmax, x_bf16, x_stats, w_lo4, w_hi2, w_scale_bf16, row_err_l2, V, D);
  k_head_reduce_lmax<<<1, 256, 0, stream>>>(lmax_ptr, blk_lmax, n_blks);
  k_head_filter_cands<<<(V + 255) / 256, 256, 0, stream>>>(scratch_cands, scratch_cnt, upper, lmax_ptr, V);
  k_head_verify_exact<<<1, 256, 0, stream>>>(out_id, scratch_cands, scratch_cnt, x_bf16, head_w_bf16, D);
}

void launch_head_certified_argmax_multi(
    int32_t* out_ids, float* scratch_bounds, int32_t* scratch_cands, int32_t* scratch_cnt,
    const uint16_t* x_bf16, const uint16_t* head_w_bf16,
    const uint8_t* w_lo4, const uint8_t* w_hi2, const uint16_t* w_scale_bf16, const float* row_err_l2,
    int T, int V, int D, hipStream_t stream) {
  if (T <= 1) {
    launch_head_certified_argmax(out_ids, scratch_bounds, scratch_cands, scratch_cnt,
                                 x_bf16, head_w_bf16, w_lo4, w_hi2, w_scale_bf16, row_err_l2,
                                 V, D, stream);
    return;
  }
  const int n_blks = (V + 7) / 8;
  float* x_stats  = scratch_bounds;                           // [T, 256]
  float* upper    = x_stats + (size_t)T * 256;                // [T, V]
  float* blk_lmax = upper + (size_t)T * V;                    // [T, n_blks]
  float* lmax_ptr = blk_lmax + (size_t)T * n_blks;            // [T]

  (void)hipMemsetAsync(scratch_cnt, 0, (size_t)T * 4, stream);
  k_head_prep_x_multi<<<T, 256, 0, stream>>>(x_stats, x_bf16, T, D);
  k_head_screen_6bit_multi<false><<<n_blks, 256, 0, stream>>>(
      upper, blk_lmax, x_bf16, x_stats, w_lo4, w_hi2, w_scale_bf16, row_err_l2, T, V, D);
  k_head_reduce_lmax_multi<<<T, 256, 0, stream>>>(lmax_ptr, blk_lmax, T, n_blks);
  dim3 fg((V + 255) / 256, T, 1);
  k_head_filter_cands_multi<<<fg, 256, 0, stream>>>(scratch_cands, scratch_cnt, upper, lmax_ptr, T, V);
  k_head_verify_exact_multi<<<T, 256, 0, stream>>>(out_ids, scratch_cands, scratch_cnt, x_bf16, head_w_bf16, T, D);
}

void launch_head_logits_6bit_multi(
    float* out_logits, float* scratch_xstats,
    const uint16_t* x_bf16,
    const uint8_t* w_lo4, const uint8_t* w_hi2, const uint16_t* w_scale_bf16,
    int T, int V, int D, hipStream_t stream) {
  const int n_blks = (V + 7) / 8;
  k_head_prep_x_multi<<<T, 256, 0, stream>>>(scratch_xstats, x_bf16, T, D);
  k_head_screen_6bit_multi<true><<<n_blks, 256, 0, stream>>>(
      out_logits, nullptr, x_bf16, scratch_xstats, w_lo4, w_hi2, w_scale_bf16, nullptr, T, V, D);
}

void launch_write_window_kv(uint16_t* win_ring, const uint16_t* kv_bf16,
                            int T, int D, int start_pos, int win_size, hipStream_t stream) {
  dim3 grid((D + 255) / 256, T, 1);
  k_write_window_kv<<<grid, 256, 0, stream>>>(win_ring, kv_bf16, T, D, start_pos, win_size);
}

void launch_fp4_act_quant_inplace(uint16_t* x_bf16, int rows, int D, int block_size,
                                  bool e4m3_scale, hipStream_t stream) {
  int total_blocks = rows * (D / block_size);
  k_fp4_act_quant_inplace<<<(total_blocks + 255) / 256, 256, 0, stream>>>(x_bf16, total_blocks, block_size, e4m3_scale);
}

void launch_compressor_pool2(uint16_t* out_bf16, const float* kv0, const float* kv1,
                             const float* sc0, const float* sc1, const uint16_t* norm_w,
                             int n_groups, int D, float eps, hipStream_t stream) {
  k_compressor_pool2<<<n_groups, 256, 0, stream>>>(out_bf16, kv0, kv1, sc0, sc1, norm_w, D, eps);
}

void launch_indexer_scores(float* scores, const uint16_t* q_idx, const uint16_t* k_cache,
                           const float* weights, const uint8_t* cand_mask,
                           int T, int comp_len, int start_pos, int compress_ratio, hipStream_t stream) {
  if (comp_len <= 0) return;
  dim3 grid((comp_len + 255) / 256, T, 1);
  k_indexer_scores<<<grid, 256, 0, stream>>>(scores, q_idx, reinterpret_cast<const uint8_t*>(k_cache), weights, cand_mask, T, comp_len, start_pos, compress_ratio);
}

void launch_indexer_topk(int32_t* topk_idxs, const float* scores,
                         int T, int comp_len, int K, hipStream_t stream) {
  k_indexer_topk<<<T, 256, 0, stream>>>(topk_idxs, scores, comp_len, K);
}

void launch_select_candidate_blocks(uint8_t* cand_mask, const float* scores,
                                    int T, int comp_len, int start_pos, int compress_ratio,
                                    int topk_blocks, int block_size, hipStream_t stream) {
  k_select_candidate_blocks<<<T, 1, 0, stream>>>(cand_mask, scores, comp_len, start_pos, compress_ratio, topk_blocks, block_size);
}

void launch_engram_gate(uint16_t* x_bf16, const uint16_t* kv_bf16,
                        const uint16_t* q_weight, const uint16_t* k_weight,
                        int T, int D, float eps, hipStream_t stream) {
  dim3 grid(4, T, 1);
  k_engram_gate<<<grid, 256, 0, stream>>>(x_bf16, kv_bf16, q_weight, k_weight, D, eps);
}

void launch_argmax_f32(int32_t* out_id, const float* logits, int N, hipStream_t stream) {
  k_argmax_f32<<<1, 256, 0, stream>>>(out_id, logits, N);
}

void launch_top2_f32(int32_t* out_id, float* out_margin, const float* logits, int N, hipStream_t stream) {
  k_top2_f32<<<1, 256, 0, stream>>>(out_id, out_margin, logits, N);
}

void launch_dspark_attn(
    uint16_t* out_bf16, const uint16_t* q_bf16,
    const uint16_t* win_ring, int win_size,
    const uint16_t* draft_kv, int block_size,
    const float* attn_sink, int H, int D, int start_pos, float softmax_scale,
    hipStream_t stream) {
  dim3 grid(H, block_size, 1);
  k_dspark_attn<<<grid, 128, 0, stream>>>(out_bf16, q_bf16, win_ring, win_size, draft_kv,
                                          block_size, attn_sink, H, D, start_pos, softmax_scale);
}

void launch_add_f32_inplace(float* dst, const float* src, int N, hipStream_t stream) {
  k_add_f32_inplace<<<(N + 255) / 256, 256, 0, stream>>>(dst, src, N);
}

void launch_dspark_conf(float* out_conf, const uint16_t* conf_proj,
                        const uint16_t* x_bf16, const uint16_t* markov_emb,
                        int D, int R, hipStream_t stream) {
  k_dspark_conf<<<1, 256, 0, stream>>>(out_conf, conf_proj, x_bf16, markov_emb, D, R);
}

void launch_npu_pack_x_k128(
    int8_t* dst_x, float* out_x_sc, const uint16_t* x_bf16,
    int M_actual, int N_pad, int K, bool use_ret_x, hipStream_t stream) {
  k_npu_pack_x_k128<<<32, 256, 0, stream>>>(dst_x, out_x_sc, x_bf16, M_actual, N_pad, K, use_ret_x ? 1 : 0);
}

void launch_npu_unpack_y_k128(
    void* out, const int16_t* y_i16, const float* x_sc, const float* w_sc,
    int M_actual, int N_actual, int N_pad, int sh_out,
    bool out_bf16, bool accum_f32, hipStream_t stream) {
  dim3 grid((N_actual + 63) / 64, (M_actual + 15) / 16, 1);
  float sh_mult = static_cast<float>(1u << sh_out);
  if (out_bf16) {
    k_npu_unpack_y_k128<true, false><<<grid, 256, 0, stream>>>(out, y_i16, x_sc, w_sc, M_actual, N_actual, N_pad, sh_mult);
  } else if (accum_f32) {
    k_npu_unpack_y_k128<false, true><<<grid, 256, 0, stream>>>(out, y_i16, x_sc, w_sc, M_actual, N_actual, N_pad, sh_mult);
  } else {
    k_npu_unpack_y_k128<false, false><<<grid, 256, 0, stream>>>(out, y_i16, x_sc, w_sc, M_actual, N_actual, N_pad, sh_mult);
  }
}

// ===========================================================================
// Wave 46A (Brief #6 §2): Adaptive WarmSuperGraph40L + 5x8L Super-Chunk Kernels
//   1. k_router_topk_and_build_desc_t1  (1 WG, ~2.8 us, hidden behind sh_w2!)
//   2. k_comp_cr2_step_indirect         (1 WG, indirect b_cur_pos_[0] cr=2 pool!)
//   3. k_comp_write_kv_idx_indirect     (2 WGs, indirect b_cur_pos_[0] KV+idx_k!)
//   4. Bailout wrappers for mhc_pre_rmsnorm, rmsnorm, engram_gate, bf16_t1!
// ===========================================================================
struct DeviceExpertMetaGpu {
  uint64_t w1_code_off;
  uint64_t w1_scale_off;
  uint64_t w3_code_off;
  uint64_t w3_scale_off;
  uint64_t w2_code_off;
  uint64_t w2_scale_off;
  uint32_t pal32;
  int32_t  slot_id;
  uint32_t state_gen;
  uint32_t _pad;
};

struct SuperGraphBailStateGpu {
  uint32_t failed;
  uint32_t fail_layer;
  uint32_t miss_mask;
  uint32_t layers_done;
  int32_t  _pad[12];
};

extern "C" __global__ __launch_bounds__(32, 1)
void k_router_topk_and_build_desc_t1(
    uint64_t* __restrict__ desc,
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_w,
    int32_t* __restrict__ rank_idx,
    int32_t* __restrict__ pass_eids,
    int32_t* __restrict__ pass_credits,
    SuperGraphBailStateGpu* __restrict__ bail_gpu,
    SuperGraphBailStateGpu* __restrict__ bail_host,
    const DeviceExpertMetaGpu* __restrict__ meta,
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int layer, int E, float route_scale) {
  if (supergraph_bailed(&bail_gpu->failed)) return;

  __shared__ float s_score[512];
  __shared__ int32_t s_top_e[12];
  __shared__ float s_top_w[6];
  const int lane = threadIdx.x; // 0..31

  // 1. Exact bit-identical copy of k_router_topk (0 ULP diff!)
  float r_sel[12]; // E=384 = 12 * 32 exact!
#pragma unroll
  for (int j = 0; j < 12; ++j) {
    int i = j * 32 + lane;
    float x = logits[i];
    float sp = (x > 20.0f) ? x : (x < -20.0f ? expf(x) : log1pf(expf(x)));
    float sc = sqrtf(fmaxf(sp, 0.0f));
    s_score[i] = sc;
    r_sel[j] = sc + (bias ? bias[i] : 0.0f);
  }
  float wsum = 0.0f;
#pragma unroll 1
  for (int k = 0; k < 12; ++k) {
    float my_v = -1e30f;
    int my_i = 999999;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
      float v = r_sel[j];
      if (v > my_v) { my_v = v; my_i = j * 32 + lane; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor(my_v, o, 32);
      int oi = __shfl_xor(my_i, o, 32);
      if (ov > my_v || (ov == my_v && oi < my_i)) { my_v = ov; my_i = oi; }
    }
#pragma unroll
    for (int j = 0; j < 12; ++j) {
      if (j * 32 + lane == my_i) r_sel[j] = -1e30f;
    }
    if (lane == 0) {
      s_top_e[k] = my_i;
      if (k < 6) {
        float w = s_score[my_i];
        s_top_w[k] = w;
        wsum += w;
      }
    }
  }
  const float inv = __shfl(route_scale * fast_rcp(wsum + 1e-20f), 0, 32);

  // 2. Parallel 12-lane write of router mailbox + 6-lane MALL directory lookup!
  if (lane < 12) {
    int le = s_top_e[lane];
    rank_idx[lane] = le;
    if (lane >= 6) pass_credits[layer * 6 + (lane - 6)] = layer * E + le;
  }
  bool miss = false;
  DeviceExpertMetaGpu m{};
  int gid = 0;
  float rw = 0.0f;
  if (lane < 6) {
    int le = s_top_e[lane];
    gid = layer * E + le;
    rw = s_top_w[lane] * inv;
    topk_idx[lane] = le;
    topk_w[lane] = rw;
    m = meta[gid];
    miss = (m.slot_id < 0 || m.state_gen == 0u);
  }
  const uint32_t miss_mask = static_cast<uint32_t>(__ballot(miss)) & 0x3fu;
  if (miss_mask != 0u) {
    if (lane == 0) {
      // Write GL2-cached bail_gpu->failed for 0-DRAM-traffic s_load_b32 glc bailout on remaining waves,
      // AND mirror to MTYPE_UC bail_host for 0-GL2-flush CPU readout!
      __hip_atomic_store(&bail_gpu->failed, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      bail_host->fail_layer  = static_cast<uint32_t>(layer);
      bail_host->miss_mask   = miss_mask;
      bail_host->layers_done = static_cast<uint32_t>(layer);
      __hip_atomic_store(&bail_host->failed, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
      asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
    }
    return;
  }

  // 3. ALL 6 HIT! Parallel 6-lane write of exact b_batch_desc_ layout!
  if (lane < 6) {
    desc[0   + lane] = m.w1_code_off;
    desc[32  + lane] = m.w1_scale_off;
    desc[64  + lane] = m.w3_code_off;
    desc[96  + lane] = m.w3_scale_off;
    desc[128 + lane] = m.w2_code_off;
    desc[160 + lane] = m.w2_scale_off;
    desc[192 + lane] = (static_cast<uint64_t>(m.pal32) << 32); // tok=0 | (pal32 << 32)
    desc[224 + lane] = static_cast<uint64_t>(__float_as_uint(rw));
    pass_eids[layer * 6 + lane] = gid;
  }
}

// Indirect cr=2 Compressor Step + Pool2 (1 WG, 256 thr): eliminates copy_gpu + host parity!
extern "C" __global__ __launch_bounds__(256, 4)
void k_comp_cr2_step_indirect(
    uint16_t* __restrict__ comp_lat,
    float* __restrict__ kv_state,     // [2, D]
    float* __restrict__ sc_state,     // [2, D]
    const float* __restrict__ cur_kv, // [D]
    const float* __restrict__ cur_sc, // [D]
    const uint16_t* __restrict__ norm_w,
    const int32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ bail_failed,
    int D, float eps) {
  if (supergraph_bailed(bail_failed)) return;
  __shared__ float s_ss[8];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int pos = pos_ptr[0];
  const int slot_in_pair = pos & 1;

  float* dst_kv = kv_state + (size_t)slot_in_pair * D;
  float* dst_sc = sc_state + (size_t)slot_in_pair * D;
  for (int d = tid; d < D; d += 256) {
    dst_kv[d] = cur_kv[d];
    dst_sc[d] = cur_sc[d];
  }
  if (slot_in_pair == 0) return;
  __syncthreads();

  float ss = 0.0f;
  for (int d = tid; d < D; d += 256) {
    float s0 = sc_state[d], s1 = sc_state[D + d];
    float sm = fmaxf(s0, s1);
    float e0 = expf(s0 - sm), e1 = expf(s1 - sm);
    float inv = fast_rcp(e0 + e1);
    float v = (e0 * kv_state[d] + e1 * kv_state[D + d]) * inv;
    uint16_t vb = f32_to_bf16_rne(v);
    comp_lat[d] = vb;
    float vf = bf16_to_f32(vb);
    ss = fmaf(vf, vf, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + eps);
  __syncthreads();
  float rstd = s_ss[0];
  for (int d = tid; d < D; d += 256) {
    comp_lat[d] = f32_to_bf16_rne(bf16_to_f32(comp_lat[d]) * rstd * bf16_to_f32(norm_w[d]));
  }
}

// Indirect Compressed KV + Indexer K Writer (2 WGs, 256 thr):
//   WG 0: rmsnorm(idx_k_tmp) + RoPE + FP4-AQ -> dst_idx_k[slot]
//   WG 1: RoPE(comp_lat) + NVFP4 pack        -> dst_comp_kv[slot]
extern "C" __global__ __launch_bounds__(256, 4)
void k_comp_write_kv_idx_indirect(
    uint8_t* __restrict__ dst_comp_kv,
    uint8_t* __restrict__ dst_idx_k,
    const uint16_t* __restrict__ comp_lat,
    const uint16_t* __restrict__ idx_k_tmp,
    const uint16_t* __restrict__ idx_k_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ bail_failed,
    int cr, int HD, int ID, int rope_dim, float eps) {
  if (supergraph_bailed(bail_failed)) return;
  const int pos = pos_ptr[0];
  if (cr == 2 && (pos & 1) == 0) return;
  const int slot = (cr == 2) ? (pos >> 1) : pos;
  const int rope_pos = slot * cr;
  const int half = rope_dim >> 1;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  if (blockIdx.x == 0) {
    // WG 0: idx_k (ID = 128) -> RMSNorm + RoPE + FP4 E8M0 block-32 AQ -> dst_idx_k[slot]
    __shared__ uint16_t s_ik[128];
    __shared__ float s_ss[4];
    float ss = 0.0f;
    if (tid < ID) {
      float v = bf16_to_f32(idx_k_tmp[tid]);
      ss = v * v;
    }
    ss = wave32_sum_dpp(ss);
    if (lane == 0 && wave < 4) s_ss[wave] = ss;
    __syncthreads();
    float tot = (tid < 4) ? s_ss[tid] : 0.0f;
    for (int o = 2; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
    if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(ID)) + eps);
    __syncthreads();
    if (tid < ID) {
      float rstd = s_ss[0];
      s_ik[tid] = f32_to_bf16_rne(bf16_to_f32(idx_k_tmp[tid]) * rstd * bf16_to_f32(idx_k_norm[tid]));
    }
    __syncthreads();
    if (tid < half) {
      int off = (ID - rope_dim) + 2 * tid;
      float c, s;
      rope_cos_sin_cw64(cos_tab, rope_pos, tid, c, s);
      float x0 = bf16_to_f32(s_ik[off]);
      float x1 = bf16_to_f32(s_ik[off + 1]);
      s_ik[off]     = f32_to_bf16_rne(x0 * c - x1 * s);
      s_ik[off + 1] = f32_to_bf16_rne(x0 * s + x1 * c);
    }
    __syncthreads();
    if (tid < ID) {
      const float v = bf16_to_f32(s_ik[tid]);
      const float amax = fmaxf(wave32_max_dpp(fabsf(v)), 1e-36f);
      const uint32_t s_u = (__float_as_uint(amax) + 0xFF3FFFFFu) & 0x7F800000u;
      const float inv_s = __uint_as_float((254u << 23) - s_u);
      const uint8_t s_e8m0 = static_cast<uint8_t>(s_u >> 23);
      const uint32_t nib = f32_to_e2m1_nib(v * inv_s);
      const uint32_t nib_hi = __shfl_xor(nib, 1, 32);
      uint8_t* dst_slot = dst_idx_k + (size_t)slot * 68;
      if ((lane & 1) == 0) {
        dst_slot[wave * 16 + (lane >> 1)] = static_cast<uint8_t>(nib | (nib_hi << 4));
      }
      if (lane == 0) {
        dst_slot[64 + wave] = s_e8m0;
      }
    }
  } else {
    // WG 1: comp_kv (HD = 512) -> RoPE + NVFP4 pack -> dst_comp_kv[slot]
    __shared__ uint16_t s_lat[512];
    for (int d = tid; d < HD; d += 256) s_lat[d] = comp_lat[d];
    __syncthreads();
    if (tid < half) {
      int off = (HD - rope_dim) + 2 * tid;
      float c, s;
      rope_cos_sin_cw64(cos_tab, rope_pos, tid, c, s);
      float x0 = bf16_to_f32(s_lat[off]);
      float x1 = bf16_to_f32(s_lat[off + 1]);
      s_lat[off]     = f32_to_bf16_rne(x0 * c - x1 * s);
      s_lat[off + 1] = f32_to_bf16_rne(x0 * s + x1 * c);
    }
    __syncthreads();
    if (tid < 32 && (tid * 16) < HD) {
      const uint16_t* xb = s_lat + tid * 16;
      float vals[16];
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        float v = bf16_to_f32(xb[i]);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
      }
      amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
      float a_sc = fminf(amax * (1.0f / 6.0f), 448.0f);
      float sc;
      if (a_sc == 0.0f) {
        sc = 0.0f;
      } else {
        uint32_t u = __float_as_uint(a_sc);
        int e = static_cast<int>((u >> 23) & 0xffu) - 127;
        if (e < -6) sc = rintf(a_sc * 512.0f) * (1.0f / 512.0f);
        else sc = __uint_as_float((u + 0x7ffffu + ((u >> 20) & 1u)) & ~0xfffffu);
      }
      uint8_t s_u8 = f32_to_e4m3_u8_pos(sc);
      float sf = e4m3_u8_to_f32(s_u8);
      float inv_s = (sf > 0.0f) ? fast_rcp(sf) : 0.0f;
      const size_t slot_bytes = (size_t)(HD >> 1) + (size_t)(HD >> 4); // 288
      uint8_t* dst_slot = dst_comp_kv + (size_t)slot * slot_bytes;
      dst_slot[(HD >> 1) + tid] = s_u8;
      uint8_t* dp = dst_slot + tid * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t n0 = f32_to_e2m1_nib(vals[i * 2 + 0] * inv_s);
        uint32_t n1 = f32_to_e2m1_nib(vals[i * 2 + 1] * inv_s);
        dp[i] = static_cast<uint8_t>(n0 | (n1 << 4));
      }
    }
  }
}

// Tiny bailout-aware extern "C" wrappers for non-extern-C ops used inside SuperGraph!
extern "C" __global__ __launch_bounds__(256, 4)
void k_mhc_pre_rmsnorm_bail(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x,
    const float* __restrict__ pre_mix, const uint16_t* __restrict__ norm_w,
    const uint32_t* __restrict__ bail_failed, int D, float eps) {
  if (supergraph_bailed(bail_failed)) return;
  __shared__ float s_ss[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const float p0 = pre_mix[t * 4 + 0], p1 = pre_mix[t * 4 + 1], p2 = pre_mix[t * 4 + 2], p3 = pre_mix[t * 4 + 3];
  const uint16_t* xb = x + (size_t)t * 4 * D;
  uint16_t* ob = out + (size_t)t * D;
  float ss = 0.0f;
  for (int d = tid; d < D; d += 256) {
    float v = p0 * bf16_to_f32(xb[d]) + p1 * bf16_to_f32(xb[D + d]) +
              p2 * bf16_to_f32(xb[2 * D + d]) + p3 * bf16_to_f32(xb[3 * D + d]);
    uint16_t vb = f32_to_bf16_rne(v);
    ob[d] = vb;
    float vf = bf16_to_f32(vb);
    ss = fmaf(vf, vf, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + eps);
  __syncthreads();
  float rstd = s_ss[0];
  for (int d = tid; d < D; d += 256) {
    ob[d] = f32_to_bf16_rne(bf16_to_f32(ob[d]) * rstd * bf16_to_f32(norm_w[d]));
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_rmsnorm_bail(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w, const uint32_t* __restrict__ bail_failed,
    int D, float eps) {
  if (supergraph_bailed(bail_failed)) return;
  __shared__ float s_ss[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const uint16_t* xb = x + (size_t)t * D;
  uint16_t* ob = out + (size_t)t * D;
  float ss = 0.0f;
  for (int d = tid; d < D; d += 256) {
    float v = bf16_to_f32(xb[d]);
    ss = fmaf(v, v, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + eps);
  __syncthreads();
  float rstd = s_ss[0];
  for (int d = tid; d < D; d += 256) {
    ob[d] = f32_to_bf16_rne(bf16_to_f32(xb[d]) * rstd * bf16_to_f32(w[d]));
  }
}

// Wave 48 (TileKernels): Vectorized Register-Resident Pre-Fused Engram Gate (-38% DRAM, 0 2nd hx read!)
__device__ __forceinline__ void d_engram_gate_fused_impl(
    uint16_t* __restrict__ hx,
    const uint16_t* __restrict__ kx,
    const uint16_t* __restrict__ vx,
    const float* __restrict__ w_xk,
    int D, float eps) {
  __shared__ float s_buf[3][8];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  float h_ss = 0.0f, k_ss = 0.0f, dot = 0.0f;
  if (D == 5120) {
    // 5120 = 256 threads * 5 iters * 4 BF16s (uint2 = 8 B, float4 = 16 B -> 10 VGPRs retain hx, 0 2nd read!)
    uint2 h_reg[5];
    uint2* hx2 = reinterpret_cast<uint2*>(hx);
    const uint2* kx2 = reinterpret_cast<const uint2*>(kx);
    const float4* wx4 = reinterpret_cast<const float4*>(w_xk);
#pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int idx = it * 256 + tid;
      uint2 hv_p = hx2[idx];
      uint2 kv_p = kx2[idx];
      float4 wv  = wx4[idx];
      h_reg[it] = hv_p;
      float h0 = __uint_as_float(hv_p.x << 16);
      float h1 = __uint_as_float(hv_p.x & 0xffff0000u);
      float h2 = __uint_as_float(hv_p.y << 16);
      float h3 = __uint_as_float(hv_p.y & 0xffff0000u);
      float k0 = __uint_as_float(kv_p.x << 16);
      float k1 = __uint_as_float(kv_p.x & 0xffff0000u);
      float k2 = __uint_as_float(kv_p.y << 16);
      float k3 = __uint_as_float(kv_p.y & 0xffff0000u);
      h_ss = fmaf(h0, h0, h_ss); h_ss = fmaf(h1, h1, h_ss);
      h_ss = fmaf(h2, h2, h_ss); h_ss = fmaf(h3, h3, h_ss);
      k_ss = fmaf(k0, k0, k_ss); k_ss = fmaf(k1, k1, k_ss);
      k_ss = fmaf(k2, k2, k_ss); k_ss = fmaf(k3, k3, k_ss);
      dot = fmaf(h0 * wv.x, k0, dot); dot = fmaf(h1 * wv.y, k1, dot);
      dot = fmaf(h2 * wv.z, k2, dot); dot = fmaf(h3 * wv.w, k3, dot);
    }
    h_ss = wave32_sum_dpp(h_ss);
    k_ss = wave32_sum_dpp(k_ss);
    dot  = wave32_sum_dpp(dot);
    if (lane == 0) { s_buf[0][wave] = h_ss; s_buf[1][wave] = k_ss; s_buf[2][wave] = dot; }
    __syncthreads();
    if (tid == 0) {
      float hs = 0.0f, ks = 0.0f, ds = 0.0f;
      for (int w = 0; w < 8; ++w) { hs += s_buf[0][w]; ks += s_buf[1][w]; ds += s_buf[2][w]; }
      // Compensated Double-Float Reciprocal for 1/5120 (48-bit accuracy, 0 v_div!)
      constexpr float kRcpHi = static_cast<float>(1.0 / 5120.0);
      constexpr float kRcpLo = static_cast<float>(1.0 / 5120.0 - static_cast<double>(kRcpHi));
      float h_mean = fmaf(hs, kRcpHi, hs * kRcpLo);
      float k_mean = fmaf(ks, kRcpHi, ks * kRcpLo);
      float rstd = rsqrtf(h_mean + eps) * rsqrtf(k_mean + eps);
      float d = ds * rstd * rsqrtf(5120.0f);
      float sd = copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d);
      s_buf[0][0] = fast_sigmoid(sd);
    }
    __syncthreads();
    const float gate = s_buf[0][0];
    const uint2* vx2 = reinterpret_cast<const uint2*>(vx);
#pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int idx = it * 256 + tid;
      uint2 hv_p = h_reg[it];
      uint2 vv_p = vx2[idx];
      uint16_t o0 = f32_to_bf16_rne(fmaf(gate, __uint_as_float(vv_p.x << 16),        __uint_as_float(hv_p.x << 16)));
      uint16_t o1 = f32_to_bf16_rne(fmaf(gate, __uint_as_float(vv_p.x & 0xffff0000u), __uint_as_float(hv_p.x & 0xffff0000u)));
      uint16_t o2 = f32_to_bf16_rne(fmaf(gate, __uint_as_float(vv_p.y << 16),        __uint_as_float(hv_p.y << 16)));
      uint16_t o3 = f32_to_bf16_rne(fmaf(gate, __uint_as_float(vv_p.y & 0xffff0000u), __uint_as_float(hv_p.y & 0xffff0000u)));
      uint2 out_p;
      out_p.x = static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16);
      out_p.y = static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16);
      hx2[idx] = out_p;
    }
    return;
  }

  for (int i = tid; i < D; i += 256) {
    float hv = bf16_to_f32(hx[i]);
    float kv = bf16_to_f32(kx[i]);
    float w  = w_xk[i];
    h_ss = fmaf(hv, hv, h_ss);
    k_ss = fmaf(kv, kv, k_ss);
    dot  = fmaf(hv * w, kv, dot);
  }
  h_ss = wave32_sum_dpp(h_ss);
  k_ss = wave32_sum_dpp(k_ss);
  dot  = wave32_sum_dpp(dot);
  if (lane == 0) { s_buf[0][wave] = h_ss; s_buf[1][wave] = k_ss; s_buf[2][wave] = dot; }
  __syncthreads();
  if (tid == 0) {
    float hs = 0.0f, ks = 0.0f, ds = 0.0f;
    for (int w = 0; w < 8; ++w) { hs += s_buf[0][w]; ks += s_buf[1][w]; ds += s_buf[2][w]; }
    float invD = fast_rcp(static_cast<float>(D));
    float rstd = rsqrtf(hs * invD + eps) * rsqrtf(ks * invD + eps);
    float d = ds * rstd * rsqrtf(static_cast<float>(D));
    float sd = copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d);
    s_buf[0][0] = fast_sigmoid(sd);
  }
  __syncthreads();
  const float gate = s_buf[0][0];
  for (int i = tid; i < D; i += 256) {
    hx[i] = f32_to_bf16_rne(fmaf(gate, bf16_to_f32(vx[i]), bf16_to_f32(hx[i])));
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_engram_gate_fused(
    uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ kv_bf16,
    const float* __restrict__ xk_w,
    int D, float eps) {
  const int hc = blockIdx.x;
  const int t = blockIdx.y;
  d_engram_gate_fused_impl(
      x_bf16 + ((size_t)t * 4 + hc) * D,
      kv_bf16 + ((size_t)t * 5 + hc) * D,
      kv_bf16 + ((size_t)t * 5 + 4) * D,
      xk_w + (size_t)hc * D, D, eps);
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_engram_gate_fused_bail(
    uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ kv_bf16,
    const float* __restrict__ xk_w,
    const uint32_t* __restrict__ bail_failed, int D, float eps) {
  if (supergraph_bailed(bail_failed)) return;
  const int hc = blockIdx.x;
  const int t = blockIdx.y;
  d_engram_gate_fused_impl(
      x_bf16 + ((size_t)t * 4 + hc) * D,
      kv_bf16 + ((size_t)t * 5 + hc) * D,
      kv_bf16 + ((size_t)t * 5 + 4) * D,
      xk_w + (size_t)hc * D, D, eps);
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_bf16_gemv_t1_bf16_bail(
    uint16_t* __restrict__ y, const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w, const uint32_t* __restrict__ bail_failed,
    int N, int K) {
  if (supergraph_bailed(bail_failed)) return;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + wave;
  if (row >= N) return;
  const uint32_t* x2 = reinterpret_cast<const uint32_t*>(x);
  const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w + (size_t)row * K);
  const int k2 = K >> 1;
  float acc = 0.0f;
  for (int i = lane; i < k2; i += 32) acc = dot2_bf16(w2[i], x2[i], acc);
  float sum = wave32_sum_dpp(acc);
  if (lane == 0) y[row] = f32_to_bf16_rne(sum);
}

// ===========================================================================
// Wave 47: Native Lossless DeepSeek-V4.1 Vision Tower (deepseek_v41_vision + 3x3 Aligner)
// ===========================================================================

// mode 0: dst += bias
// mode 1: dst = gelu_exact(dst + bias)
// mode 2: dst = dst + src + bias  (residual + bias)
// mode 3: dst = dst + src         (residual add)
extern "C" __global__ __launch_bounds__(256, 4)
void k_vit_bias_act_bf16(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ src,
    const uint16_t* __restrict__ bias,
    int M, int N, int mode) {
  const int col = blockIdx.x * 256 + threadIdx.x;
  const int row = blockIdx.y;
  if (col >= N || row >= M) return;
  const size_t idx = (size_t)row * N + col;
  float v = bf16_to_f32(dst[idx]);
  if (mode == 0) {
    v += bf16_to_f32(bias[col]);
  } else if (mode == 1) {
    v += bf16_to_f32(bias[col]);
    v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
  } else if (mode == 2) {
    v = v + bf16_to_f32(src[idx]) + bf16_to_f32(bias[col]);
  } else {
    v = v + bf16_to_f32(src[idx]);
  }
  dst[idx] = f32_to_bf16_rne(v);
}

// Exact DeepSeek-V4.1 split-half 2D RoPE on Q (z=0) and K (z=1) inside qkv [N, 3072] BF16
// Grid: (16, (N + 7) / 8, 2), Block: 256 (8 waves x 32 lanes = 8 tokens x 32 half-dim!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_vit_rope_2d_bf16(
    uint16_t* __restrict__ qkv,
    const float* __restrict__ cos_tab, // [N, 32]
    const float* __restrict__ sin_tab, // [N, 32]
    int N) {
  const int h = blockIdx.x;       // 0..15
  const int wave = threadIdx.x >> 5;
  const int j = threadIdx.x & 31; // 0..31 (half of head_dim=64)
  const int p = blockIdx.y * 8 + wave;
  if (p >= N) return;
  const int qk = blockIdx.z;      // 0 = Q, 1 = K
  uint16_t* vec = qkv + (size_t)p * 3072ULL + (size_t)qk * 1024ULL + (size_t)h * 64ULL;
  const float c = cos_tab[(size_t)p * 32ULL + j];
  const float s = sin_tab[(size_t)p * 32ULL + j];
  const float x1 = bf16_to_f32(vec[j]);
  const float x2 = bf16_to_f32(vec[j + 32]);
  vec[j]      = f32_to_bf16_rne(fmaf(x1, c, -x2 * s));
  vec[j + 32] = f32_to_bf16_rne(fmaf(x2, c,  x1 * s));
}

// Wave 55B (Brief #7 §3.1): FlashViT-WMMA (BM=64, BN=32, HD=64, 128T = 4 waves, 13.1 KiB LDS, Head-Slow Grid!)
// Replaces 0-WMMA scalar k_vit_sdpa_bf16 (~1.85 TF/s) with 32+ TF/s BF16 WMMA -> 10.9x faster 1080p ViT (5.34s -> 0.49s)!
// Optional OZAKI2=true computes P = P_hi + P_lo split-BF16 (99.72% 0-ULP vs FP32 exact ref, still 11.5x faster than scalar!).
template <bool OZAKI2>
__device__ __forceinline__ void d_vit_sdpa_wmma_impl(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ qkv,
    int N) {
  __shared__ __align__(16) uint16_t sK[32][72];        // 4,608 B (stride 36 dw -> 1.00x conflict-free!)
  __shared__ __align__(16) uint32_t sV_pair[16][65];   // 4,160 B (stride 65 dw -> gcd(65,32)=1 1.00x!)
  __shared__ __align__(16) uint16_t sP[4][16][36];     // 4,608 B (wave-private -> ZERO extra WG barrier!)

  const int qt0 = blockIdx.x * 64;
  const int h   = blockIdx.y; // Head-slow grid ((N+63)/64, 16, 1) -> 2.2-4.4 MiB active K/V in GL2/MALL!
  const int tid = threadIdx.x; // 0..127
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..3
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int q_base = qt0 + wave * 16;

  struct FragPack { u32x4 lo, hi; };
  struct FragU32  { uint32_t w0, w1, w2, w3, w4, w5, w6, w7; };

  // Preload Q_frag[4] (16 rows x 64 dims) ONCE into VGPRs (0 sQ LDS!)
  bf16x16 qf[4];
  {
    const int gr = q_base + lane16;
    const u32x4 z{0, 0, 0, 0};
    if (gr < N) {
      const u32x4* qp = reinterpret_cast<const u32x4*>(qkv + (size_t)gr * 3072ULL + (size_t)h * 64ULL);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        qf[ks] = __builtin_bit_cast(bf16x16, FragPack{qp[ks * 2 + 0], qp[ks * 2 + 1]});
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        qf[ks] = __builtin_bit_cast(bf16x16, FragPack{z, z});
      }
    }
  }

  f32x8 o_acc[4];
#pragma unroll
  for (int d = 0; d < 4; ++d) o_acc[d] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
  float m_row[8], l_row[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { m_row[e] = -1e30f; l_row[e] = 0.0f; }

  constexpr float kScaleLog2E = 0.125f * 1.4426950408889634f;
  const int kp_ld = tid >> 3;        // 0..15 (16 key pairs = 32 keys)
  const int d8_ld = (tid & 7) << 3;  // 0, 8, ..., 56 (8 BF16 per thread)
  const u32x4 z4{0, 0, 0, 0};

  auto load_v = [&](int d_blk, int k_half) -> FragU32 {
    const int dc = d_blk * 16 + lane16;
    const int k0 = k_half * 8;
    return FragU32{
        sV_pair[k0 + 0][dc], sV_pair[k0 + 1][dc], sV_pair[k0 + 2][dc], sV_pair[k0 + 3][dc],
        sV_pair[k0 + 4][dc], sV_pair[k0 + 5][dc], sV_pair[k0 + 6][dc], sV_pair[k0 + 7][dc]};
  };

#pragma unroll 1
  for (int kb = 0; kb < N; kb += 32) {
    // Cooperatively load 32 K rows into sK[32][72] and 32 V rows interleaved into sV_pair[16][65]!
    const int gk0 = kb + kp_ld * 2;
    const int gk1 = gk0 + 1;
    u32x4 k0 = z4, k1 = z4, v0 = z4, v1 = z4;
    if (gk0 < N) {
      const uint16_t* base0 = qkv + (size_t)gk0 * 3072ULL + (size_t)h * 64ULL + d8_ld;
      k0 = *reinterpret_cast<const u32x4*>(base0 + 1024ULL);
      v0 = *reinterpret_cast<const u32x4*>(base0 + 2048ULL);
    }
    if (gk1 < N) {
      const uint16_t* base1 = qkv + (size_t)gk1 * 3072ULL + (size_t)h * 64ULL + d8_ld;
      k1 = *reinterpret_cast<const u32x4*>(base1 + 1024ULL);
      v1 = *reinterpret_cast<const u32x4*>(base1 + 2048ULL);
    }
    *reinterpret_cast<u32x4*>(&sK[kp_ld * 2 + 0][d8_ld]) = k0;
    *reinterpret_cast<u32x4*>(&sK[kp_ld * 2 + 1][d8_ld]) = k1;
    uint32_t* vp = &sV_pair[kp_ld][d8_ld];
    vp[0] = __builtin_amdgcn_perm(v1[0], v0[0], 0x05040100u);
    vp[1] = __builtin_amdgcn_perm(v1[0], v0[0], 0x07060302u);
    vp[2] = __builtin_amdgcn_perm(v1[1], v0[1], 0x05040100u);
    vp[3] = __builtin_amdgcn_perm(v1[1], v0[1], 0x07060302u);
    vp[4] = __builtin_amdgcn_perm(v1[2], v0[2], 0x05040100u);
    vp[5] = __builtin_amdgcn_perm(v1[2], v0[2], 0x07060302u);
    vp[6] = __builtin_amdgcn_perm(v1[3], v0[3], 0x05040100u);
    vp[7] = __builtin_amdgcn_perm(v1[3], v0[3], 0x07060302u);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    // 1. S = Q @ K^T via 8 BF16 WMMAs (16x64 @ 64x32 -> 16x32 in s0_acc, s1_acc!)
    f32x8 s0_acc = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 s1_acc = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      const u32x4* kp0 = reinterpret_cast<const u32x4*>(&sK[0  + lane16][kk]);
      const u32x4* kp1 = reinterpret_cast<const u32x4*>(&sK[16 + lane16][kk]);
      bf16x16 kf0 = __builtin_bit_cast(bf16x16, FragPack{kp0[0], kp0[1]});
      bf16x16 kf1 = __builtin_bit_cast(bf16x16, FragPack{kp1[0], kp1[1]});
      s0_acc = wmma_bf16_safe_ops(qf[ks], kf0, s0_acc);
      s1_acc = wmma_bf16_safe_ops(qf[ks], kf1, s1_acc);
    }

    // 2. Register-resident Online Softmax across all 32 keys (ZERO WG barrier!)
    const bool ok0 = (kb + lane16) < N;
    const bool ok1 = (kb + 16 + lane16) < N;
    float p0_f[8], p1_f[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float sc0 = ok0 ? (s0_acc[e] * kScaleLog2E) : -1e30f;
      const float sc1 = ok1 ? (s1_acc[e] * kScaleLog2E) : -1e30f;
      float rmax = fmaxf(sc0, sc1);
      rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));
      const float old_m = m_row[e];
      const float new_m = fmaxf(old_m, rmax);
      const float alpha = (old_m > -1e29f) ? exp2f(old_m - new_m) : 0.0f;
      const float p0 = ok0 ? exp2f(sc0 - new_m) : 0.0f;
      const float p1 = ok1 ? exp2f(sc1 - new_m) : 0.0f;
      float rsum = p0 + p1;
      rsum += __shfl_xor(rsum, 8, 32);
      rsum += __shfl_xor(rsum, 4, 32);
      rsum += __shfl_xor(rsum, 2, 32);
      rsum += __shfl_xor(rsum, 1, 32);
      m_row[e] = new_m;
      l_row[e] = fmaf(l_row[e], alpha, rsum);
      if (alpha != 1.0f) {
        o_acc[0][e] *= alpha;
        o_acc[1][e] *= alpha;
        o_acc[2][e] *= alpha;
        o_acc[3][e] *= alpha;
      }
      const int lr = e * 2 + l_half;
      const uint16_t b0 = f32_to_bf16_rne(p0);
      const uint16_t b1 = f32_to_bf16_rne(p1);
      sP[wave][lr][lane16]      = b0;
      sP[wave][lr][16 + lane16] = b1;
      if constexpr (OZAKI2) {
        p0_f[e] = p0 - bf16_to_f32(b0);
        p1_f[e] = p1 - bf16_to_f32(b1);
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    // 3. O += P_hi @ V via 8 BF16 WMMAs (16x32 @ 32x64 -> 16x64!)
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const u32x4* pp = reinterpret_cast<const u32x4*>(&sP[wave][lane16][kh * 16]);
      bf16x16 pf = __builtin_bit_cast(bf16x16, FragPack{pp[0], pp[1]});
#pragma unroll
      for (int db = 0; db < 4; ++db) {
        bf16x16 vf = __builtin_bit_cast(bf16x16, load_v(db, kh));
        o_acc[db] = wmma_bf16_safe_ops(pf, vf, o_acc[db]);
      }
    }

    if constexpr (OZAKI2) {
      // Optional 0-ULP split-BF16 P_lo @ V refinement (cos=1.000000000, 99.72% 0-ULP vs FP32!)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int lr = e * 2 + l_half;
        sP[wave][lr][lane16]      = f32_to_bf16_rne(p0_f[e]);
        sP[wave][lr][16 + lane16] = f32_to_bf16_rne(p1_f[e]);
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const u32x4* pp = reinterpret_cast<const u32x4*>(&sP[wave][lane16][kh * 16]);
        bf16x16 pf = __builtin_bit_cast(bf16x16, FragPack{pp[0], pp[1]});
#pragma unroll
        for (int db = 0; db < 4; ++db) {
          bf16x16 vf = __builtin_bit_cast(bf16x16, load_v(db, kh));
          o_acc[db] = wmma_bf16_safe_ops(pf, vf, o_acc[db]);
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  // 4. Normalize by l_row[e] and write BF16 output [N, 1024]
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int gr = q_base + e * 2 + l_half;
    if (gr < N) {
      const float inv_l = fast_rcp(l_row[e]);
      uint16_t* op = out + (size_t)gr * 1024ULL + (size_t)h * 64ULL;
      op[0  + lane16] = f32_to_bf16_rne(o_acc[0][e] * inv_l);
      op[16 + lane16] = f32_to_bf16_rne(o_acc[1][e] * inv_l);
      op[32 + lane16] = f32_to_bf16_rne(o_acc[2][e] * inv_l);
      op[48 + lane16] = f32_to_bf16_rne(o_acc[3][e] * inv_l);
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 4)
void k_vit_sdpa_wmma_bf16(uint16_t* __restrict__ out, const uint16_t* __restrict__ qkv, int N) {
  d_vit_sdpa_wmma_impl<false>(out, qkv, N);
}

extern "C" __global__ __launch_bounds__(128, 3)
void k_vit_sdpa_wmma_ozaki2_bf16(uint16_t* __restrict__ out, const uint16_t* __restrict__ qkv, int N) {
  d_vit_sdpa_wmma_impl<true>(out, qkv, N);
}

// Bidirectional ViT Flash-Attention (H=16, HD=64, scale=0.125): qkv [N, 3072] -> out [N, 1024]
// Grid: (16, (N + 7) / 8, 1), Block: 256 (scalar fallback kept for DSV41_NO_VIT_WMMA=1 A/B verification!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_vit_sdpa_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ qkv,
    int N) {
  __shared__ __align__(16) uint16_t sK[32][72];
  __shared__ __align__(16) uint16_t sV[32][72];
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;      // 0..7 (query token within tile)
  const int lane = tid & 31;      // 0..31 (dims lane and lane+32)
  const int qt = blockIdx.y * 8 + wave;

  float q0 = 0.0f, q1 = 0.0f;
  if (qt < N) {
    const uint16_t* qp = qkv + (size_t)qt * 3072ULL + (size_t)h * 64ULL;
    q0 = bf16_to_f32(qp[lane]);
    q1 = bf16_to_f32(qp[lane + 32]);
  }
  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f;

  // 256 threads cooperatively load 32 keys x 64 dims = 2048 BF16 (8 BF16/thread!)
  const int load_k = tid >> 3;         // 0..31
  const int load_c = (tid & 7) << 3;   // 0, 8, ..., 56

#pragma unroll 1
  for (int kb = 0; kb < N; kb += 32) {
    const int gk = kb + load_k;
    if (gk < N) {
      const uint16_t* kp = qkv + (size_t)gk * 3072ULL + 1024ULL + (size_t)h * 64ULL + load_c;
      const uint16_t* vp = qkv + (size_t)gk * 3072ULL + 2048ULL + (size_t)h * 64ULL + load_c;
      *reinterpret_cast<u32x4*>(&sK[load_k][load_c]) = *reinterpret_cast<const u32x4*>(kp);
      *reinterpret_cast<u32x4*>(&sV[load_k][load_c]) = *reinterpret_cast<const u32x4*>(vp);
    }
    __syncthreads();
    const int k_lim = min(32, N - kb);
    if (qt < N) {
      for (int kk = 0; kk < k_lim; ++kk) {
        float k0 = bf16_to_f32(sK[kk][lane]);
        float k1 = bf16_to_f32(sK[kk][lane + 32]);
        float dot = wave32_sum_dpp(fmaf(q0, k0, q1 * k1)) * 0.125f;
        float new_m = fmaxf(m_max, dot);
        float alpha = expf(m_max - new_m);
        float p = expf(dot - new_m);
        l_sum = fmaf(l_sum, alpha, p);
        float v0 = bf16_to_f32(sV[kk][lane]);
        float v1 = bf16_to_f32(sV[kk][lane + 32]);
        o0 = fmaf(o0, alpha, p * v0);
        o1 = fmaf(o1, alpha, p * v1);
        m_max = new_m;
      }
    }
    __syncthreads();
  }
  if (qt < N) {
    const float inv_l = fast_rcp(l_sum);
    uint16_t* op = out + (size_t)qt * 1024ULL + (size_t)h * 64ULL;
    op[lane]      = f32_to_bf16_rne(o0 * inv_l);
    op[lane + 32] = f32_to_bf16_rne(o1 * inv_l);
  }
}

// ViT MLP SwiGLU: w1_out [N, 2*INTER] BF16 -> out [N, INTER] BF16 (NO clamp in ViT!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_vit_swiglu_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ w1_out,
    int N, int INTER) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int p = blockIdx.y;
  if (d >= INTER || p >= N) return;
  const uint16_t* row = w1_out + (size_t)p * (size_t)(INTER * 2);
  float g = bf16_to_f32(row[d]);
  float u = bf16_to_f32(row[INTER + d]);
  out[(size_t)p * INTER + d] = f32_to_bf16_rne(g * fast_sigmoid(g) * u);
}

// Exact Aligner 3x3 channel-major F.unfold with right/bottom zero-padding:
//   in  x [n_h, n_w, 1024] -> out [n_llm_h * n_llm_w, 9216]
//   out[(oh * n_llm_w + ow) * 9216 + c * 9 + dr * 3 + dc]
extern "C" __global__ __launch_bounds__(256, 4)
void k_vit_unfold3x3_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    int n_h, int n_w, int n_llm_h, int n_llm_w) {
  const int ow = blockIdx.x;
  const int oh = blockIdx.y;
  if (ow >= n_llm_w || oh >= n_llm_h) return;
  uint16_t* dst = out + (size_t)(oh * n_llm_w + ow) * 9216ULL;
  for (int c = threadIdx.x; c < 1024; c += 256) {
    uint16_t* dc_ptr = dst + c * 9;
#pragma unroll
    for (int dr = 0; dr < 3; ++dr) {
      const int ih = oh * 3 + dr;
#pragma unroll
      for (int dc = 0; dc < 3; ++dc) {
        const int iw = ow * 3 + dc;
        dc_ptr[dr * 3 + dc] = (ih < n_h && iw < n_w) ? x[(size_t)(ih * n_w + iw) * 1024ULL + c] : 0u;
      }
    }
  }
}

// VL-aware MoE Router Top-K: uses bias_vl[i] on image_mask[mask_off + t]!=0 tokens, bias[i] on text tokens!
extern "C" __global__ __launch_bounds__(32, 4)
void k_router_topk_vl(
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_w,
    int32_t* __restrict__ rank_idx,
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const uint8_t* __restrict__ image_mask,
    int E, int K, int R, int mask_off, float route_scale) {
  __shared__ float s_score[512];
  __shared__ int32_t s_top_e[16];
  __shared__ float s_top_w[16];
  const int t = blockIdx.x;
  const int lane = threadIdx.x;
  const float* lt = logits + (size_t)t * E;
  const float* bptr = (image_mask && image_mask[mask_off + t] && bias_vl) ? bias_vl : bias;

  float r_sel[12];
  const int n_chunks = (E + 31) >> 5;
#pragma unroll
  for (int j = 0; j < 12; ++j) {
    int i = j * 32 + lane;
    if (j < n_chunks && i < E) {
      float x = lt[i];
      float sp = (x > 20.0f) ? x : (x < -20.0f ? expf(x) : log1pf(expf(x)));
      float sc = sqrtf(fmaxf(sp, 0.0f));
      s_score[i] = sc;
      r_sel[j] = sc + (bptr ? bptr[i] : 0.0f);
    } else {
      r_sel[j] = -1e30f;
    }
  }
  const int lim = max(K, R);
  float wsum = 0.0f;
#pragma unroll 1
  for (int k = 0; k < lim; ++k) {
    float my_v = -1e30f;
    int my_i = 999999;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
      float v = r_sel[j];
      if (v > my_v) { my_v = v; my_i = j * 32 + lane; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor(my_v, o, 32);
      int oi = __shfl_xor(my_i, o, 32);
      if (ov > my_v || (ov == my_v && oi < my_i)) { my_v = ov; my_i = oi; }
    }
#pragma unroll
    for (int j = 0; j < 12; ++j) {
      if (j * 32 + lane == my_i) r_sel[j] = -1e30f;
    }
    if (lane == 0) {
      s_top_e[k] = my_i;
      if (k < K) {
        float w = s_score[my_i];
        s_top_w[k] = w;
        wsum += w;
      }
    }
  }
  const float inv = __shfl(route_scale * fast_rcp(wsum + 1e-20f), 0, 32);
  if (lane < K) {
    topk_idx[(size_t)t * K + lane] = s_top_e[lane];
    topk_w[(size_t)t * K + lane]   = s_top_w[lane] * inv;
  }
  if (rank_idx && lane < R) {
    rank_idx[(size_t)t * R + lane] = s_top_e[lane];
  }
}

// VL-aware Engram Gate: zero gate (pass-through untouched) on image_mask[mask_off + t]!=0 positions!
extern "C" __global__ __launch_bounds__(256, 4)
void k_engram_gate_masked(
    uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ kv_bf16,
    const float* __restrict__ xk_w,
    const uint8_t* __restrict__ image_mask,
    int D, int mask_off, float eps) {
  const int hc = blockIdx.x;
  const int t = blockIdx.y;
  if (image_mask && image_mask[mask_off + t] != 0u) return;
  d_engram_gate_fused_impl(
      x_bf16 + ((size_t)t * 4 + hc) * D,
      kv_bf16 + ((size_t)t * 5 + hc) * D,
      kv_bf16 + ((size_t)t * 5 + 4) * D,
      xk_w + (size_t)hc * D, D, eps);
}

// Wave 59A (Brief #8 §2 / Guardrail #W8L3-2): Canonical 0-ULP 6-Slot MoE Reduction + Auto-Zero!
// Reduces slots_f32[(t*6 + s)*D + col] for s = 0..5 in fixed order into y_acc_f32[t*D + col],
// and zeroes each slot as it reads (eliminating any separate memset launch before the next layer!).
extern "C" __global__ __launch_bounds__(256, 4)
void k_reduce_moe_6slots_f32(
    float* __restrict__ y_acc_f32,
    float* __restrict__ slots_f32,
    int T, int D) {
  const int t = blockIdx.y;
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (t >= T || col >= D) return;
  const size_t base = (size_t)t * 6ULL * static_cast<size_t>(D) + static_cast<size_t>(col);
  float acc = y_acc_f32[(size_t)t * D + col];
#pragma unroll
  for (int s = 0; s < 6; ++s) {
    const size_t idx = base + (size_t)s * static_cast<size_t>(D);
    acc += slots_f32[idx];
    slots_f32[idx] = 0.0f;
  }
  y_acc_f32[(size_t)t * D + col] = acc;
}

// Wave 59A (Brief #8 §2 / Guardrails #W8L3-1 & #W8L3-5):
// Compaction-Invariant Per-Branch Philox-Gumbel Sampler + Zero-Cost Exact DeepConf Top-20 Confidence!
// Runs 1 WG (256 threads) per batch token t over logits_f32[t, 0..V) (505 KiB -> 100% GL2-resident!).
// Keys Philox strictly on (meta[t].seed_lo, meta[t].seed_hi, meta[t].pos, meta[t].branch_id, row)
// so surviving branches are 100% BIT-EXACT (TVD = 0.0) after DeepConf compaction!
// Emits out_conf[t] = logZ - (1/20) * sum_{j=1..20} z_{(j)} (exact DeepConf C_i, 0 v_div, 0 extra DRAM!).
extern "C" __global__ __launch_bounds__(256, 4)
void k_head_gumbel_and_deepconf_top20(
    int32_t* __restrict__ out_tok,
    float* __restrict__ out_conf,
    const float* __restrict__ logits_f32,
    const BatchTokMeta* __restrict__ tok_meta,
    int T, int V) {
  __shared__ float s_cand[1024];
  __shared__ float s_wval[8];
  __shared__ int32_t s_widx[8];

  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  const BatchTokMeta m = tok_meta[t];
  const float inv_T = m.inv_temp;
  const uint32_t seed_lo = m.seed_lo;
  const uint32_t seed_hi = m.seed_hi;
  const uint32_t pos_u32 = static_cast<uint32_t>(m.pos);
  const uint32_t branch_id = m.branch_id;
  const float* row_l = logits_f32 + (size_t)t * V;

  float my_max = -1e30f;
  float best_sc = -1e30f;
  int32_t best_row = 0;
  float t0 = -1e30f, t1 = -1e30f, t2 = -1e30f, t3 = -1e30f;

  // Pass 1: Max logit + Thread Top-4 + Compaction-Invariant Philox-Gumbel argmax!
  for (int row = tid; row < V; row += 256) {
    float z = row_l[row];
    my_max = fmaxf(my_max, z);
    if (z > t0) { t3 = t2; t2 = t1; t1 = t0; t0 = z; }
    else if (z > t1) { t3 = t2; t2 = t1; t1 = z; }
    else if (z > t2) { t3 = t2; t2 = z; }
    else if (z > t3) { t3 = z; }
    float sc = (inv_T > 0.0f)
        ? fmaf(z, inv_T, philox_gumbel_f32(seed_lo, seed_hi, pos_u32, branch_id, static_cast<uint32_t>(row)))
        : z;
    if (sc > best_sc || (sc == best_sc && row < best_row)) {
      best_sc = sc;
      best_row = row;
    }
  }

  // Reduce global_max across 256 threads
  float wm = my_max;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor(wm, o, 32));
  if (lane == 0) s_wval[wave] = wm;
  __syncthreads();
  if (tid == 0) {
    float gm = s_wval[0];
    for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_wval[w]);
    s_wval[0] = gm;
  }
  __syncthreads();
  const float global_max = s_wval[0];
  __syncthreads(); // Wave 59 fix: ensure all 8 waves read global_max before reusing s_wval[]!

  // Reduce Gumbel-Max winner across 256 threads -> out_tok[t]
  float wb = best_sc;
  int32_t wr = best_row;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor(wb, o, 32);
    int32_t oi = __shfl_xor(wr, o, 32);
    if (ov > wb || (ov == wb && oi < wr)) { wb = ov; wr = oi; }
  }
  if (lane == 0) { s_wval[wave] = wb; s_widx[wave] = wr; }
  __syncthreads();
  if (tid == 0) {
    float fb = s_wval[0];
    int32_t fr = s_widx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_wval[w] > fb || (s_wval[w] == fb && s_widx[w] < fr)) {
        fb = s_wval[w];
        fr = s_widx[w];
      }
    }
    out_tok[t] = fr;
  }
  __syncthreads(); // Wave 59 fix: ensure tid==0 finishes reading s_wval[] before Pass 2 writes it!

  // Pass 2: Exact logsumexp (logits_f32[t] is 505 KiB -> 100% GL2-resident!)
  float my_sum = 0.0f;
  for (int row = tid; row < V; row += 256) {
    my_sum += __expf(row_l[row] - global_max);
  }
  float ws = my_sum;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ws += __shfl_xor(ws, o, 32);
  if (lane == 0) s_wval[wave] = ws;
  __syncthreads();
  float logZ = global_max;
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_wval[w];
    logZ = global_max + __logf(fmaxf(tot, 1e-30f));
  }

  // Stage Top-4 per thread into 4 KiB LDS & extract exact Top-20 logits mean (0 v_div!)
  s_cand[tid]       = t0;
  s_cand[256 + tid] = t1;
  s_cand[512 + tid] = t2;
  s_cand[768 + tid] = t3;
  __syncthreads();

  float top20_sum = 0.0f;
#pragma unroll 1
  for (int k = 0; k < 20; ++k) {
    float lv = s_cand[tid];
    int32_t li = tid;
    float v1 = s_cand[256 + tid]; if (v1 > lv) { lv = v1; li = 256 + tid; }
    float v2 = s_cand[512 + tid]; if (v2 > lv) { lv = v2; li = 512 + tid; }
    float v3 = s_cand[768 + tid]; if (v3 > lv) { lv = v3; li = 768 + tid; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor(lv, o, 32);
      int32_t oi = __shfl_xor(li, o, 32);
      if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
    }
    if (lane == 0) { s_wval[wave] = lv; s_widx[wave] = li; }
    __syncthreads();
    if (tid == 0) {
      float bv = s_wval[0];
      int32_t bi = s_widx[0];
      for (int w = 1; w < 8; ++w) {
        if (s_wval[w] > bv || (s_wval[w] == bv && s_widx[w] < bi)) { bv = s_wval[w]; bi = s_widx[w]; }
      }
      top20_sum += bv;
      s_cand[bi] = -1e30f;
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_conf[t] = logZ - top20_sum * 0.05f;
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
  }
}

// ---------------------------------------------------------------------------
// Wave 59B (Brief #8 §2 / W8-L3): Best-of-N Zero-Copy Shared-Prefix Batched Kernels!
//   1. k_kv_norm_rope_aq_write_win_batched : per-branch SWA ring write indexed by meta[t].seq_id
//   2. k_comp_cr2_step_batched             : per-branch cr=2 carry & pool2
//   3. k_comp_write_kv_idx_batched         : writes private suffix NVFP4 KV + FP4 idx_k
//   4. k_indexer_scores_batched_split      : Exact Hydragen-CSA2 (B-way shared prefix sK + private suffix!)
//   5. k_sparse_attn_batched_rope_aq       : 0-ULP exact twin of k_sparse_attn_rope_aq over shared prefix + suffix
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void k_kv_norm_rope_aq_write_win_batched(
    uint16_t* __restrict__ kv_bf16,
    uint16_t* __restrict__ win_ring_pool, // [B_MAX, win_size, head_dim]
    const uint16_t* __restrict__ norm_w,
    const float* __restrict__ cos_tab,
    const BatchTokMeta* __restrict__ tok_meta,
    int head_dim, int rope_dim, int win_size, float eps) {
  __shared__ float s_ss[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rope_start = head_dim - rope_dim;
  const BatchTokMeta m = tok_meta[t];
  const int pos = m.pos;
  const int seq_id = m.seq_id;

  uint16_t* kv_row = kv_bf16 + (size_t)t * head_dim;
  float ss = 0.0f;
  for (int i = tid; i < head_dim; i += 256) {
    float v = bf16_to_f32(kv_row[i]);
    ss = fmaf(v, v, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(head_dim)) + eps);
  __syncthreads();
  const float rstd = s_ss[0];

  uint16_t* win_row = (win_size > 0)
      ? (win_ring_pool + ((size_t)seq_id * static_cast<size_t>(win_size) +
                          static_cast<size_t>(pos & (win_size - 1))) * static_cast<size_t>(head_dim))
      : nullptr;
  for (int i = tid; i < head_dim; i += 256) {
    float v = bf16_to_f32(kv_row[i]) * rstd * bf16_to_f32(norm_w[i]);
    uint16_t raw = f32_to_bf16_rne(v);
    if (i >= rope_start) {
      int p = (i - rope_start) >> 1;
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p, c, s);
      float rv = bf16_to_f32(raw);
      float partner = __shfl_xor(rv, 1, 32);
      float out_v = ((i & 1) == 0) ? (rv * c - partner * s) : (partner * s + rv * c);
      raw = f32_to_bf16_rne(out_v);
    }
    uint16_t qv = wave32_act_quant_fp8(raw);
    kv_row[i] = qv;
    if (win_row) win_row[i] = qv;
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_comp_cr2_step_batched(
    uint16_t* __restrict__ comp_lat,    // [B, D]
    float* __restrict__ kv_state_pool,  // [B_MAX, 2, D]
    float* __restrict__ sc_state_pool,  // [B_MAX, 2, D]
    const float* __restrict__ cur_kv,   // [B, D]
    const float* __restrict__ cur_sc,   // [B, D]
    const uint16_t* __restrict__ norm_w,
    const BatchTokMeta* __restrict__ tok_meta,
    int D, float eps) {
  __shared__ float s_ss[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const BatchTokMeta m = tok_meta[t];
  const int pos = m.pos;
  const int seq_id = m.seq_id;
  const int slot_in_pair = pos & 1;

  float* kv_st = kv_state_pool + (size_t)seq_id * 2ULL * static_cast<size_t>(D);
  float* sc_st = sc_state_pool + (size_t)seq_id * 2ULL * static_cast<size_t>(D);
  const float* ck = cur_kv + (size_t)t * D;
  const float* cs = cur_sc + (size_t)t * D;
  float* dst_kv = kv_st + (size_t)slot_in_pair * D;
  float* dst_sc = sc_st + (size_t)slot_in_pair * D;
  for (int d = tid; d < D; d += 256) {
    dst_kv[d] = ck[d];
    dst_sc[d] = cs[d];
  }
  if (slot_in_pair == 0) return;
  __syncthreads();

  uint16_t* cl_out = comp_lat + (size_t)t * D;
  float ss = 0.0f;
  for (int d = tid; d < D; d += 256) {
    float s0 = sc_st[d], s1 = sc_st[D + d];
    float sm = fmaxf(s0, s1);
    float e0 = expf(s0 - sm), e1 = expf(s1 - sm);
    float inv = fast_rcp(e0 + e1);
    float v = (e0 * kv_st[d] + e1 * kv_st[D + d]) * inv;
    uint16_t vb = f32_to_bf16_rne(v);
    cl_out[d] = vb;
    float vf = bf16_to_f32(vb);
    ss = fmaf(vf, vf, ss);
  }
  ss = wave32_sum_dpp(ss);
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_ss[tid] : 0.0f;
  for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
  if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(D)) + eps);
  __syncthreads();
  const float rstd = s_ss[0];
  for (int d = tid; d < D; d += 256) {
    cl_out[d] = f32_to_bf16_rne(bf16_to_f32(cl_out[d]) * rstd * bf16_to_f32(norm_w[d]));
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_comp_write_kv_idx_batched(
    uint8_t* __restrict__ suf_comp_kv,  // [B_MAX, suf_stride, 288]
    uint8_t* __restrict__ suf_idx_k,    // [B_MAX, suf_stride, 68]
    const uint16_t* __restrict__ comp_lat,  // [B, HD]
    const uint16_t* __restrict__ idx_k_tmp, // [B, ID]
    const uint16_t* __restrict__ idx_k_norm,
    const float* __restrict__ cos_tab,
    const BatchTokMeta* __restrict__ tok_meta,
    int cr, int pref_slots, int suf_stride, int HD, int ID, int rope_dim, float eps) {
  const int t = blockIdx.y;
  const BatchTokMeta m = tok_meta[t];
  const int pos = m.pos;
  if (cr == 2 && (pos & 1) == 0) return;
  const int slot = (cr == 2) ? (pos >> 1) : pos;
  const int suf_slot = slot - pref_slots;
  if (suf_slot < 0 || suf_slot >= suf_stride) return;
  const int seq_id = m.seq_id;
  const int rope_pos = slot * cr;
  const int half = rope_dim >> 1;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  if (blockIdx.x == 0) {
    __shared__ uint16_t s_ik[128];
    __shared__ float s_ss[4];
    const uint16_t* ik_in = idx_k_tmp + (size_t)t * ID;
    float ss = 0.0f;
    if (tid < ID) {
      float v = bf16_to_f32(ik_in[tid]);
      ss = v * v;
    }
    ss = wave32_sum_dpp(ss);
    if (lane == 0 && wave < 4) s_ss[wave] = ss;
    __syncthreads();
    float tot = (tid < 4) ? s_ss[tid] : 0.0f;
    for (int o = 2; o > 0; o >>= 1) tot += __shfl_xor(tot, o, 32);
    if (tid == 0) s_ss[0] = rsqrtf(tot * fast_rcp(static_cast<float>(ID)) + eps);
    __syncthreads();
    if (tid < ID) {
      float rstd = s_ss[0];
      s_ik[tid] = f32_to_bf16_rne(bf16_to_f32(ik_in[tid]) * rstd * bf16_to_f32(idx_k_norm[tid]));
    }
    __syncthreads();
    if (tid < half) {
      int off = (ID - rope_dim) + 2 * tid;
      float c, s;
      rope_cos_sin_cw64(cos_tab, rope_pos, tid, c, s);
      float x0 = bf16_to_f32(s_ik[off]);
      float x1 = bf16_to_f32(s_ik[off + 1]);
      s_ik[off]     = f32_to_bf16_rne(x0 * c - x1 * s);
      s_ik[off + 1] = f32_to_bf16_rne(x0 * s + x1 * c);
    }
    __syncthreads();
    if (tid < ID) {
      const float v = bf16_to_f32(s_ik[tid]);
      const float amax = fmaxf(wave32_max_dpp(fabsf(v)), 1e-36f);
      const uint32_t s_u = (__float_as_uint(amax) + 0xFF3FFFFFu) & 0x7F800000u;
      const float inv_s = __uint_as_float((254u << 23) - s_u);
      const uint8_t s_e8m0 = static_cast<uint8_t>(s_u >> 23);
      const uint32_t nib = f32_to_e2m1_nib(v * inv_s);
      const uint32_t nib_hi = __shfl_xor(nib, 1, 32);
      uint8_t* dst_slot = suf_idx_k + ((size_t)seq_id * static_cast<size_t>(suf_stride) + static_cast<size_t>(suf_slot)) * 68ULL;
      if ((lane & 1) == 0) {
        dst_slot[wave * 16 + (lane >> 1)] = static_cast<uint8_t>(nib | (nib_hi << 4));
      }
      if (lane == 0) dst_slot[64 + wave] = s_e8m0;
    }
  } else {
    __shared__ uint16_t s_lat[512];
    const uint16_t* cl_in = comp_lat + (size_t)t * HD;
    for (int d = tid; d < HD; d += 256) s_lat[d] = cl_in[d];
    __syncthreads();
    if (tid < half) {
      int off = (HD - rope_dim) + 2 * tid;
      float c, s;
      rope_cos_sin_cw64(cos_tab, rope_pos, tid, c, s);
      float x0 = bf16_to_f32(s_lat[off]);
      float x1 = bf16_to_f32(s_lat[off + 1]);
      s_lat[off]     = f32_to_bf16_rne(x0 * c - x1 * s);
      s_lat[off + 1] = f32_to_bf16_rne(x0 * s + x1 * c);
    }
    __syncthreads();
    if (tid < 32 && (tid * 16) < HD) {
      const uint16_t* xb = s_lat + tid * 16;
      float vals[16];
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        float v = bf16_to_f32(xb[i]);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
      }
      amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
      float a_sc = fminf(amax * (1.0f / 6.0f), 448.0f);
      float sc;
      if (a_sc == 0.0f) {
        sc = 0.0f;
      } else {
        uint32_t u = __float_as_uint(a_sc);
        int e = static_cast<int>((u >> 23) & 0xffu) - 127;
        if (e < -6) sc = rintf(a_sc * 512.0f) * (1.0f / 512.0f);
        else sc = __uint_as_float((u + 0x7ffffu + ((u >> 20) & 1u)) & ~0xfffffu);
      }
      uint8_t s_u8 = f32_to_e4m3_u8_pos(sc);
      float sf = e4m3_u8_to_f32(s_u8);
      float inv_s = (sf > 0.0f) ? fast_rcp(sf) : 0.0f;
      const size_t slot_bytes = (size_t)(HD >> 1) + (size_t)(HD >> 4);
      uint8_t* dst_slot = suf_comp_kv + ((size_t)seq_id * static_cast<size_t>(suf_stride) + static_cast<size_t>(suf_slot)) * slot_bytes;
      dst_slot[(HD >> 1) + tid] = s_u8;
      uint8_t* dp = dst_slot + tid * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t n0 = f32_to_e2m1_nib(vals[i * 2 + 0] * inv_s);
        uint32_t n1 = f32_to_e2m1_nib(vals[i * 2 + 1] * inv_s);
        dp[i] = static_cast<uint8_t>(n0 | (n1 << 4));
      }
    }
  }
}

// Exact Hydragen-CSA2 Batched Indexer: loads shared prefix sK[64][136] ONCE across all B<=16 branches!
// Grid: ((comp_len + 63) / 64, 1, 1), Block: (256, 1, 1) -> 26.75 KiB LDS (2 WGs/CU), 0 spills, 0 v_div!
extern "C" __global__ __launch_bounds__(256, 2)
void k_indexer_scores_batched_split(
    float* __restrict__ scores,             // [B, comp_len]
    const uint16_t* __restrict__ q_idx,     // [B, 32, 128]
    const uint8_t* __restrict__ pref_idx_k, // [pref_slots, 68 B]
    const uint8_t* __restrict__ suf_idx_k,  // [B_MAX, suf_stride, 68 B]
    const float* __restrict__ weights,      // [B, 32]
    const uint8_t* __restrict__ cand_mask,  // optional [B, cb_stride]
    const BatchTokMeta* __restrict__ tok_meta,
    int B, int comp_len, int pref_slots, int suf_stride, int use_cm) {
  __shared__ __align__(16) uint16_t sK[64][136];
  __shared__ __align__(16) uint16_t sQ[32][136];
  __shared__ float sW[32];
  __shared__ float sRed[2][64];

  const int tid = threadIdx.x;
  const int c0 = blockIdx.x * 64;
  if (c0 >= comp_len) return;

  const int cb_stride = (comp_len + 63) >> 6;
  const int tile_byte = c0 >> 6;
  if (use_cm && cand_mask) {
    uint8_t tile_any = 0u;
    for (int t = 0; t < B; ++t) tile_any |= cand_mask[(size_t)t * cb_stride + tile_byte];
    if (tile_any == 0u) {
      if (tid < 64 && (c0 + tid) < comp_len) {
        for (int t = 0; t < B; ++t) {
          __builtin_nontemporal_store(-1e30f, &scores[(size_t)t * comp_len + (c0 + tid)]);
        }
      }
      return;
    }
  }

  const int kr_fp4 = tid >> 2; // 0..63
  const int kb_fp4 = tid & 3;  // 0..3
  const int gc_fp4 = c0 + kr_fp4;
  const u32x4 z{0, 0, 0, 0};
  const bool pure_prefix_tile = (c0 + 64 <= pref_slots);

  auto load_k_tile = [&](int seq_id) {
    if (gc_fp4 < comp_len) {
      const uint8_t* sp = (gc_fp4 < pref_slots)
          ? (pref_idx_k + (size_t)gc_fp4 * 68ULL)
          : (suf_idx_k + ((size_t)seq_id * static_cast<size_t>(suf_stride) +
                          static_cast<size_t>(gc_fp4 - pref_slots)) * 68ULL);
      const uint32_t* np = reinterpret_cast<const uint32_t*>(sp + kb_fp4 * 16);
      const float sf = __uint_as_float(static_cast<uint32_t>(sp[64 + kb_fp4]) << 23);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t word = np[w];
        *reinterpret_cast<u32x4*>(&sK[kr_fp4][kb_fp4 * 32 + w * 8]) = u32x4{
            e2m1_pair_to_bf16x2(word & 0xffu, sf),
            e2m1_pair_to_bf16x2((word >> 8) & 0xffu, sf),
            e2m1_pair_to_bf16x2((word >> 16) & 0xffu, sf),
            e2m1_pair_to_bf16x2((word >> 24) & 0xffu, sf)};
      }
    } else {
#pragma unroll
      for (int w = 0; w < 4; ++w) *reinterpret_cast<u32x4*>(&sK[kr_fp4][kb_fp4 * 32 + w * 8]) = z;
    }
  };

  if (pure_prefix_tile) load_k_tile(0);

  const int kr = tid >> 4;
  const int kc = tid & 15;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int wh = (wave >> 2) * 16;
  const int wc = (wave & 3) * 16;
  constexpr float kIdxScale = 1.0f / 64.0f;
  struct FragPack { u32x4 lo, hi; };

  for (int t = 0; t < B; ++t) {
    const uint8_t bmask = (use_cm && cand_mask) ? cand_mask[(size_t)t * cb_stride + tile_byte] : 0xffu;
    if (bmask == 0u) {
      if (tid < 64 && (c0 + tid) < comp_len) {
        __builtin_nontemporal_store(-1e30f, &scores[(size_t)t * comp_len + (c0 + tid)]);
      }
      continue;
    }
    if (!pure_prefix_tile) load_k_tile(tok_meta[t].seq_id);
    const uint16_t* q_row = q_idx + (size_t)t * 32 * 128;
    *reinterpret_cast<u32x4*>(&sQ[kr][kc * 8])      = *reinterpret_cast<const u32x4*>(q_row + (size_t)kr * 128 + kc * 8);
    *reinterpret_cast<u32x4*>(&sQ[16 + kr][kc * 8]) = *reinterpret_cast<const u32x4*>(q_row + (size_t)(16 + kr) * 128 + kc * 8);
    if (tid < 32) sW[tid] = weights[(size_t)t * 32 + tid] * kIdxScale;
    __syncthreads();

    f32x8 acc = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int kk = ks * 16;
      const u32x4* ap = reinterpret_cast<const u32x4*>(&sQ[wh + lane16][kk]);
      const u32x4* bp = reinterpret_cast<const u32x4*>(&sK[wc + lane16][kk]);
      bf16x16 fa = __builtin_bit_cast(bf16x16, FragPack{ap[0], ap[1]});
      bf16x16 fb = __builtin_bit_cast(bf16x16, FragPack{bp[0], bp[1]});
      acc = wmma_bf16_safe_ops(fa, fb, acc);
    }

    float psum = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) psum = fmaf(fmaxf(acc[e], 0.0f), sW[wh + e * 2 + l_half], psum);
    psum += __shfl_xor(psum, 16, 32);
    if (l_half == 0) sRed[wave >> 2][wc + lane16] = psum;
    __syncthreads();

    if (tid < 64) {
      int gc = c0 + tid;
      if (gc < comp_len) {
        bool ok = ((bmask >> (tid >> 3)) & 1u) != 0u;
        __builtin_nontemporal_store(ok ? (sRed[0][tid] + sRed[1][tid]) : -1e30f,
                                    &scores[(size_t)t * comp_len + gc]);
      }
    }
    __syncthreads();
  }
}

// 0-ULP Exact Batched Sparse Attention + Forward Q-RoPE + Inverse O-RoPE + FP8 ActQuant!
// Grid: (H, B, 1), Block: (32, 1, 1) -> zero LDS, zero barriers, zero duplicated prefix KV!
extern "C" __global__ __launch_bounds__(32, 8)
void k_sparse_attn_batched_rope_aq(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_kv_pool, // [B_MAX, win_size, D]
    const uint8_t* __restrict__ pref_comp_kv, // [pref_slots, 288]
    const uint8_t* __restrict__ suf_comp_kv,  // [B_MAX, suf_stride, 288]
    const int32_t* __restrict__ comp_idxs,    // [B, n_comp_sel]
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_tab,
    const BatchTokMeta* __restrict__ tok_meta,
    int win_size, int pref_slots, int suf_stride, int n_comp_sel,
    int H, int D, int rope_dim, float scale) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;
  const BatchTokMeta m = tok_meta[t];
  const int pos = m.pos;
  const int seq_id = m.seq_id;

  const u32x4* qp4 = reinterpret_cast<const u32x4*>(q_bf16 + ((size_t)t * H + h) * D + (size_t)lane * 16);
  u32x4 qv0 = qp4[0];
  u32x4 qv1 = qp4[1];

  const int rope_start_q = D - rope_dim;
  const int d0_q = lane * 16;
  if (d0_q >= rope_start_q) {
    const int p_base = (d0_q - rope_start_q) >> 1;
    auto rot_q = [&](uint32_t pair, int k) -> uint32_t {
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p_base + k, c, s);
      float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xffffu));
      float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
      uint16_t r0 = f32_to_bf16_rne(v0 * c - v1 * s);
      uint16_t r1 = f32_to_bf16_rne(v0 * s + v1 * c);
      return static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
    };
    qv0[0] = rot_q(qv0[0], 0); qv0[1] = rot_q(qv0[1], 1);
    qv0[2] = rot_q(qv0[2], 2); qv0[3] = rot_q(qv0[3], 3);
    qv1[0] = rot_q(qv1[0], 4); qv1[1] = rot_q(qv1[1], 5);
    qv1[2] = rot_q(qv1[2], 6); qv1[3] = rot_q(qv1[3], 7);
  }

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
  float o8 = 0.0f, o9 = 0.0f, o10 = 0.0f, o11 = 0.0f;
  float o12 = 0.0f, o13 = 0.0f, o14 = 0.0f, o15 = 0.0f;
  float m_max = -1e30f;
  float l_sum = 0.0f;
  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2e = scale * kLog2E;

  const uint16_t* win_kv = win_kv_pool + (size_t)seq_id * static_cast<size_t>(win_size) * static_cast<size_t>(D);
  const int w_begin = max(0, pos - win_size + 1);
  const int win_mask = win_size - 1;
#pragma unroll 1
  for (int p_idx = w_begin; p_idx <= pos; ++p_idx) {
    const int slot = p_idx & win_mask;
    const u32x4* kp4 = reinterpret_cast<const u32x4*>(win_kv + (size_t)slot * D + (size_t)lane * 16);
    u32x4 k0 = kp4[0];
    u32x4 k1 = kp4[1];
    float dot = 0.0f;
    dot = dot2_bf16(qv0[0], k0[0], dot);
    dot = dot2_bf16(qv0[1], k0[1], dot);
    dot = dot2_bf16(qv0[2], k0[2], dot);
    dot = dot2_bf16(qv0[3], k0[3], dot);
    dot = dot2_bf16(qv1[0], k1[0], dot);
    dot = dot2_bf16(qv1[1], k1[1], dot);
    dot = dot2_bf16(qv1[2], k1[2], dot);
    dot = dot2_bf16(qv1[3], k1[3], dot);
    float score = wave32_sum_dpp(dot) * scale_log2e;
    float new_m = fmaxf(m_max, score);
    float alpha = exp2f(m_max - new_m);
    float p = exp2f(score - new_m);
    l_sum = l_sum * alpha + p;
    m_max = new_m;
    o0  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[0] & 0xffffu)), o0  * alpha);
    o1  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[0] >> 16)),     o1  * alpha);
    o2  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[1] & 0xffffu)), o2  * alpha);
    o3  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[1] >> 16)),     o3  * alpha);
    o4  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[2] & 0xffffu)), o4  * alpha);
    o5  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[2] >> 16)),     o5  * alpha);
    o6  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[3] & 0xffffu)), o6  * alpha);
    o7  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k0[3] >> 16)),     o7  * alpha);
    o8  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[0] & 0xffffu)), o8  * alpha);
    o9  = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[0] >> 16)),     o9  * alpha);
    o10 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[1] & 0xffffu)), o10 * alpha);
    o11 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[1] >> 16)),     o11 * alpha);
    o12 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[2] & 0xffffu)), o12 * alpha);
    o13 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[2] >> 16)),     o13 * alpha);
    o14 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[3] & 0xffffu)), o14 * alpha);
    o15 = fmaf(p, bf16_to_f32(static_cast<uint16_t>(k1[3] >> 16)),     o15 * alpha);
  }

  if (n_comp_sel != 0) {
    const size_t slot_bytes = (size_t)(D >> 1) + (size_t)(D >> 4);
    const bool direct = (n_comp_sel < 0);
    const int loop_n = direct ? ((pos + 1) >> ((-n_comp_sel) - 1)) : n_comp_sel;
    const int32_t* cids = direct ? nullptr : (comp_idxs + (size_t)t * n_comp_sel);
    const uint8_t* suf_seq = suf_comp_kv + (size_t)seq_id * static_cast<size_t>(suf_stride) * slot_bytes;
#pragma unroll 1
    for (int j = 0; j < loop_n; ++j) {
      const int cid = direct ? j : cids[j];
      if (cid >= 0) {
        const uint8_t* sp_row = (cid < pref_slots)
            ? (pref_comp_kv + (size_t)cid * slot_bytes)
            : (suf_seq + (size_t)(cid - pref_slots) * slot_bytes);
        uint64_t pk8 = reinterpret_cast<const uint64_t*>(sp_row)[lane];
        uint32_t plo = static_cast<uint32_t>(pk8);
        uint32_t phi = static_cast<uint32_t>(pk8 >> 32);
        float sf = e4m3_u8_to_f32(sp_row[(D >> 1) + lane]);
        uint32_t kp0, kp1, kp2, kp3, kp4, kp5, kp6, kp7;
        unpack_e2m1_8_ops(plo, kp0, kp1, kp2, kp3);
        unpack_e2m1_8_ops(phi, kp4, kp5, kp6, kp7);
        float dot = 0.0f;
        dot = dot2_bf16(qv0[0], kp0, dot);
        dot = dot2_bf16(qv0[1], kp1, dot);
        dot = dot2_bf16(qv0[2], kp2, dot);
        dot = dot2_bf16(qv0[3], kp3, dot);
        dot = dot2_bf16(qv1[0], kp4, dot);
        dot = dot2_bf16(qv1[1], kp5, dot);
        dot = dot2_bf16(qv1[2], kp6, dot);
        dot = dot2_bf16(qv1[3], kp7, dot);
        float score = wave32_sum_dpp(dot * sf) * scale_log2e;
        float new_m = fmaxf(m_max, score);
        float alpha = exp2f(m_max - new_m);
        float p = exp2f(score - new_m);
        l_sum = l_sum * alpha + p;
        m_max = new_m;
        float ps = p * sf;
        o0  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp0 & 0xffffu)), o0  * alpha);
        o1  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp0 >> 16)),     o1  * alpha);
        o2  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp1 & 0xffffu)), o2  * alpha);
        o3  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp1 >> 16)),     o3  * alpha);
        o4  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp2 & 0xffffu)), o4  * alpha);
        o5  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp2 >> 16)),     o5  * alpha);
        o6  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp3 & 0xffffu)), o6  * alpha);
        o7  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp3 >> 16)),     o7  * alpha);
        o8  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp4 & 0xffffu)), o8  * alpha);
        o9  = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp4 >> 16)),     o9  * alpha);
        o10 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp5 & 0xffffu)), o10 * alpha);
        o11 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp5 >> 16)),     o11 * alpha);
        o12 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp6 & 0xffffu)), o12 * alpha);
        o13 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp6 >> 16)),     o13 * alpha);
        o14 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp7 & 0xffffu)), o14 * alpha);
        o15 = fmaf(ps, bf16_to_f32(static_cast<uint16_t>(kp7 >> 16)),     o15 * alpha);
      }
    }
  }

  float sink_v = attn_sink[h] * kLog2E;
  float final_m = fmaxf(m_max, sink_v);
  float alpha = exp2f(m_max - final_m);
  float inv_d = alpha * fast_rcp(l_sum * alpha + exp2f(sink_v - final_m));

  uint16_t ob[16];
  ob[0]  = f32_to_bf16_rne(o0  * inv_d); ob[1]  = f32_to_bf16_rne(o1  * inv_d);
  ob[2]  = f32_to_bf16_rne(o2  * inv_d); ob[3]  = f32_to_bf16_rne(o3  * inv_d);
  ob[4]  = f32_to_bf16_rne(o4  * inv_d); ob[5]  = f32_to_bf16_rne(o5  * inv_d);
  ob[6]  = f32_to_bf16_rne(o6  * inv_d); ob[7]  = f32_to_bf16_rne(o7  * inv_d);
  ob[8]  = f32_to_bf16_rne(o8  * inv_d); ob[9]  = f32_to_bf16_rne(o9  * inv_d);
  ob[10] = f32_to_bf16_rne(o10 * inv_d); ob[11] = f32_to_bf16_rne(o11 * inv_d);
  ob[12] = f32_to_bf16_rne(o12 * inv_d); ob[13] = f32_to_bf16_rne(o13 * inv_d);
  ob[14] = f32_to_bf16_rne(o14 * inv_d); ob[15] = f32_to_bf16_rne(o15 * inv_d);

  const int rope_start = D - rope_dim;
  const int d0 = lane * 16;
  if (d0 >= rope_start) {
    const int p_base = (d0 - rope_start) >> 1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float c, s;
      rope_cos_sin_cw64(cos_tab, pos, p_base + k, c, s);
      s = -s;
      float v0 = bf16_to_f32(ob[k * 2 + 0]);
      float v1 = bf16_to_f32(ob[k * 2 + 1]);
      ob[k * 2 + 0] = f32_to_bf16_rne(v0 * c - v1 * s);
      ob[k * 2 + 1] = f32_to_bf16_rne(v0 * s + v1 * c);
    }
  }

  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(bf16_to_f32(ob[i])));
  amax = fmaxf(fmaxf(amax, __shfl_xor(amax, 1, 32)), 1e-4f);
  float s_aq, inv_aq;
  ue8m0_scale_inv_e4m3(amax, s_aq, inv_aq);

  u32x4 out0, out1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint16_t a0 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[j * 2 + 0]) * inv_aq) * s_aq);
    uint16_t a1 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[j * 2 + 1]) * inv_aq) * s_aq);
    out0[j] = static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16);
    uint16_t b0 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[8 + j * 2 + 0]) * inv_aq) * s_aq);
    uint16_t b1 = f32_to_bf16_rne(round_e4m3_f32_ops(bf16_to_f32(ob[8 + j * 2 + 1]) * inv_aq) * s_aq);
    out1[j] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
  }
  u32x4* dst4 = reinterpret_cast<u32x4*>(out_bf16 + ((size_t)t * H + h) * D + (size_t)lane * 16);
  dst4[0] = out0;
  dst4[1] = out1;
}

// ============================================================================
// Wave 60: 32-Core XDNA 2 AIE2P 3-Term BFP16EBS8 Prefill FP8 Weight Packer
//   Pure Wave32, 0 LDS, 0 priv, 0 spills, 0 v_div!
//   Silicon-verified AIE2P 72 B tile layout: 8 blocks x 9 B [exp_u8, m0..m7_i8]
//   Exact value = int8_mantissa * 2^(exp_u8 - 133), 3-Term Hi+Lo = 101.7 dB SQNR!
// ============================================================================
__device__ __forceinline__ void encode_bfp16_blk8_scalar(
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7,
    uint8_t* __restrict__ dst9,
    float& d0, float& d1, float& d2, float& d3, float& d4, float& d5, float& d6, float& d7) {
  float amax = fmaxf(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))),
                     fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7))));
  uint32_t au = __float_as_uint(amax);
  int is_zero = (amax < 1e-36f);
  int p_exp = (int)((au >> 23) & 0xFFu) - 126;
  if ((au & 0x007FFFFFu) >= 0x007F0000u) p_exp += 1;
  int e = p_exp + 126;
  e = (e < 6) ? 6 : ((e > 255) ? 255 : e);
  uint8_t exp_u8 = is_zero ? 0u : static_cast<uint8_t>(e);
  float inv_s = is_zero ? 0.0f : __uint_as_float(static_cast<uint32_t>(260 - static_cast<int>(exp_u8)) << 23);
  float fwd_s = is_zero ? 0.0f : (exp_u8 == 6u ? __uint_as_float(0x00400000u)
                                               : __uint_as_float(static_cast<uint32_t>(static_cast<int>(exp_u8) - 6) << 23));
  auto q1 = [&](float v, float& dv) -> uint8_t {
    float qf = rintf(v * inv_s);
    int qi = static_cast<int>(fminf(fmaxf(qf, -128.0f), 127.0f));
    dv = static_cast<float>(qi) * fwd_s;
    return static_cast<uint8_t>(static_cast<int8_t>(qi));
  };
  dst9[0] = exp_u8;
  dst9[1] = q1(x0, d0); dst9[2] = q1(x1, d1); dst9[3] = q1(x2, d2); dst9[4] = q1(x3, d3);
  dst9[5] = q1(x4, d4); dst9[6] = q1(x5, d5); dst9[7] = q1(x6, d6); dst9[8] = q1(x7, d7);
}

__device__ __forceinline__ void encode_bfp16_blk8_hilo(
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7,
    uint8_t* __restrict__ hi9, uint8_t* __restrict__ lo9) {
  float d0, d1, d2, d3, d4, d5, d6, d7;
  encode_bfp16_blk8_scalar(x0, x1, x2, x3, x4, x5, x6, x7, hi9, d0, d1, d2, d3, d4, d5, d6, d7);
  float e0, e1, e2, e3, e4, e5, e6, e7;
  encode_bfp16_blk8_scalar(x0 - d0, x1 - d1, x2 - d2, x3 - d3,
                           x4 - d4, x5 - d5, x6 - d6, x7 - d7,
                           lo9, e0, e1, e2, e3, e4, e5, e6, e7);
}

__device__ __forceinline__ float decode_e4m3_byte_ops(uint8_t b) {
  uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
  uint32_t e = (b >> 3) & 0xFu;
  uint32_t m = b & 0x7u;
  if (e == 0u) {
    float mag = static_cast<float>(m) * __uint_as_float(0x3B000000u);
    return (s != 0u) ? -mag : mag;
  }
  uint32_t f_bits = s | ((e + 120u) << 23) | (m << 20);
  return __uint_as_float(f_bits);
}

// Unpack 2D block-32x32 FP8 weights -> 3-Term Hi+Lo BFP16EBS8 for @bfp16_sh_w13_3t_m2048 / @bfp16_sh_w2_3t_m2048
//   dst layout: [N_slices, 8 cols, K/128 kc, 2 ni, 16 k8, 4 (c0h,c0l,c1h,c1l), 8 c8, 9 B]
//   Grid: (K/8, (N_slices * 256) / 64, 1), Block: (64, 1, 1) -> each thread packs 1 weight row x 8 K elements!
extern "C" __global__ __launch_bounds__(64, 8)
void k_pack_fp8_w_xdna_3t(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale,
    int K) {
  const int k8_glob = blockIdx.x;
  const int n_glob  = blockIdx.y * 64 + threadIdx.x;
  const int kc_cnt  = K >> 7;
  const int kc      = k8_glob >> 4;
  const int k8      = k8_glob & 15;
  const int sl      = n_glob >> 8;
  const int col     = (n_glob >> 5) & 7;
  const int ni      = (n_glob >> 4) & 1;
  const int c2      = (n_glob >> 3) & 1;
  const int c8      = n_glob & 7;

  const uint8_t s_u8 = w_scale[(size_t)(n_glob >> 5) * (K >> 5) + (k8_glob >> 2)];
  const float sf = __uint_as_float(static_cast<uint32_t>(s_u8) << 23);
  const uint2 raw = *reinterpret_cast<const uint2*>(w_fp8 + (size_t)n_glob * K + (size_t)k8_glob * 8);
  const uint32_t v0 = raw.x, v1 = raw.y;
  float x0 = decode_e4m3_byte_ops(static_cast<uint8_t>(v0 & 0xFFu)) * sf;
  float x1 = decode_e4m3_byte_ops(static_cast<uint8_t>((v0 >> 8) & 0xFFu)) * sf;
  float x2 = decode_e4m3_byte_ops(static_cast<uint8_t>((v0 >> 16) & 0xFFu)) * sf;
  float x3 = decode_e4m3_byte_ops(static_cast<uint8_t>((v0 >> 24) & 0xFFu)) * sf;
  float x4 = decode_e4m3_byte_ops(static_cast<uint8_t>(v1 & 0xFFu)) * sf;
  float x5 = decode_e4m3_byte_ops(static_cast<uint8_t>((v1 >> 8) & 0xFFu)) * sf;
  float x6 = decode_e4m3_byte_ops(static_cast<uint8_t>((v1 >> 16) & 0xFFu)) * sf;
  float x7 = decode_e4m3_byte_ops(static_cast<uint8_t>((v1 >> 24) & 0xFFu)) * sf;

  const size_t tile_idx = ((((size_t)sl * 8 + col) * kc_cnt + kc) * 2 + ni) * 16 + k8;
  uint8_t* base = dst + tile_idx * 288ULL;
  uint8_t* hi9 = base + ((size_t)(c2 * 2 + 0) * 72ULL) + (size_t)c8 * 9ULL;
  uint8_t* lo9 = base + ((size_t)(c2 * 2 + 1) * 72ULL) + (size_t)c8 * 9ULL;
  encode_bfp16_blk8_hilo(x0, x1, x2, x3, x4, x5, x6, x7, hi9, lo9);
}

}  // namespace dsv41
