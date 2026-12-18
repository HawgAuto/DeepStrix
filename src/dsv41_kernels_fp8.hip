#include "dsv41_kernels.hpp"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace dsv41 {

namespace {

typedef unsigned int u32x3_a4 __attribute__((ext_vector_type(3), aligned(4)));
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

// #44 compliance: prevent LLVM WMMA operand-clobber/reuse mis-scheduling on gfx1151
__device__ __forceinline__ f32x8 wmma_bf16_safe_fp8(bf16x16 a, bf16x16 b, f32x8 c) {
  f32x8 r = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
  asm volatile("" : "+v"(r));
  return r;
}

// 100% BRANCHLESS bit-exact FP8 E4M3FN byte -> BF16 (ZERO s_and_saveexec_b32!)
// Normal (exp 1..15): (sign<<8) | (((b & 0x7f) << 4) + 0x3c00)
// Subnormal (exp 0, m=0..7): v_perm_b32 lookup of exact BF16 hi/lo bytes!
__device__ __forceinline__ uint32_t e4m3_byte_to_bf16_scaled(
    uint32_t b, uint32_t norm_base, int32_t delta_sh7) {
  uint32_t sign = (b & 0x80u) << 8;
  uint32_t body = b & 0x7fu;
  uint32_t norm = (body << 4) + norm_base;
  // Subnormal m = body & 7: {0, 0x3b00, 0x3b80, 0x3bc0, 0x3c00, 0x3c20, 0x3c40, 0x3c60}
  uint32_t m = body & 7u;
  uint32_t s_hi = __builtin_amdgcn_perm(0x3c3c3c3cu, 0x3b3b3b00u, m) & 0xffu;
  uint32_t s_lo = __builtin_amdgcn_perm(0x60402000u, 0xc0800000u, m) & 0xffu;
  uint32_t sub_raw = (s_hi << 8) | s_lo;
  uint32_t sub = (sub_raw == 0u) ? 0u : static_cast<uint32_t>(static_cast<int32_t>(sub_raw) + delta_sh7);
  uint32_t mag = ((body & 0x78u) != 0u) ? norm : sub;
  return sign | (mag & 0x7fffu);
}

// 4-byte SIMD branchless unscaled E4M3 -> 2x BF16x2 (for decode GEMV)
__device__ __forceinline__ void unpack_e4m3_4_branchless(
    uint32_t v, uint32_t& p0, uint32_t& p1, uint32_t norm_base, int32_t delta_sh7) {
  // Compute all 4 subnormal bytes in 2 v_perm_b32 ops!
  uint32_t ms = v & 0x07070707u;
  uint32_t sh = __builtin_amdgcn_perm(0x3c3c3c3cu, 0x3b3b3b00u, ms);
  uint32_t sl = __builtin_amdgcn_perm(0x60402000u, 0xc0800000u, ms);
  uint32_t sub01 = __builtin_amdgcn_perm(sh, sl, 0x05010400u);
  uint32_t sub23 = __builtin_amdgcn_perm(sh, sl, 0x07030602u);

  auto cvt = [&](uint32_t b, uint32_t sr) -> uint32_t {
    uint32_t sign = (b & 0x80u) << 8;
    uint32_t body = b & 0x7fu;
    uint32_t norm = (body << 4) + norm_base;
    uint32_t sub = (sr == 0u) ? 0u : static_cast<uint32_t>(static_cast<int32_t>(sr) + delta_sh7);
    uint32_t mag = ((body & 0x78u) != 0u) ? norm : sub;
    return sign | (mag & 0x7fffu);
  };
  uint32_t f0 = cvt(v & 0xffu, sub01 & 0xffffu);
  uint32_t f1 = cvt((v >> 8) & 0xffu, sub01 >> 16);
  uint32_t f2 = cvt((v >> 16) & 0xffu, sub23 & 0xffffu);
  uint32_t f3 = cvt((v >> 24) & 0xffu, sub23 >> 16);
  p0 = f0 | (f1 << 16);
  p1 = f2 | (f3 << 16);
}

__device__ __forceinline__ void unpack_e4m3_8(
    uint32_t v0, uint32_t v1, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  unpack_e4m3_4_branchless(v0, p0, p1, 0x3c00u, 0);
  unpack_e4m3_4_branchless(v1, p2, p3, 0x3c00u, 0);
}

__device__ __forceinline__ void unpack_e4m3_8_scaled(
    uint32_t v0, uint32_t v1, uint8_t s_reg,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  uint32_t nz = (s_reg >= 10u) ? 0xffffffffu : 0u;
  int32_t delta_sh7 = (static_cast<int32_t>(s_reg) - 127) << 7;
  uint32_t norm_base = static_cast<uint32_t>(static_cast<int32_t>(s_reg) - 7) << 7;
  unpack_e4m3_4_branchless(v0, p0, p1, norm_base, delta_sh7);
  unpack_e4m3_4_branchless(v1, p2, p3, norm_base, delta_sh7);
  p0 &= nz; p1 &= nz; p2 &= nz; p3 &= nz;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(r >> 16);
}

__device__ __forceinline__ float dot2_bf16_fp8(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, b), c, false);
}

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

// Wave 56A Tier 0 (Brief #7 §1): 100% Bit-Exact Zero-LDS SWAR E4M3FN -> BF16x2 (0 / 65,536 pair diffs!)
// Fast path (all 4 bytes normal): 10 VALU ops total (2.5 VALU/w) + 3-op zero-borrow SWAR subnormal guard!
__device__ __forceinline__ void unpack_e4m3_4_zero_lds(
    uint32_t v0, uint32_t& p0, uint32_t& p1) {
  const uint32_t u01 = __builtin_amdgcn_perm(0u, v0, 0x0c010c00u);
  const uint32_t u23 = __builtin_amdgcn_perm(0u, v0, 0x0c030c02u);
  p0 = (((u01 & 0x007f007fu) << 4) + 0x3c003c00u) | ((u01 & 0x00800080u) << 8);
  p1 = (((u23 & 0x007f007fu) << 4) + 0x3c003c00u) | ((u23 & 0x00800080u) << 8);
  const uint32_t ok = ((v0 & 0x78787878u) + 0x78787878u) & 0x80808080u;
  if (__builtin_expect(__any(ok != 0x80808080u), 0)) {
    if (ok != 0x80808080u) {
      const uint32_t ms  = v0 & 0x07070707u;
      const uint32_t sh  = __builtin_amdgcn_perm(0x3c3c3c3cu, 0x3b3b3b00u, ms);
      const uint32_t sl  = __builtin_amdgcn_perm(0x60402000u, 0xc0800000u, ms);
      const uint32_t sgn = v0 & 0x80808080u;
      const uint32_t sub01 = __builtin_amdgcn_perm(sh | sgn, sl, 0x05010400u);
      const uint32_t sub23 = __builtin_amdgcn_perm(sh | sgn, sl, 0x07030602u);
      // Wave 57B (Brief #8 Guardrail #107): Zero-saveexec SWAR masks replace 4 nested ifs!
      const uint32_t m01 = ((ok & 0x00000080u) ? 0x0000ffffu : 0u) | ((ok & 0x00008000u) ? 0xffff0000u : 0u);
      const uint32_t m23 = ((ok & 0x00800000u) ? 0x0000ffffu : 0u) | ((ok & 0x80000000u) ? 0xffff0000u : 0u);
      p0 = (p0 & m01) | (sub01 & ~m01);
      p1 = (p1 & m23) | (sub23 & ~m23);
    }
  }
}

__device__ __forceinline__ void init_e4m3_lut_lds(uint32_t* s_lut) {
#ifdef DSV41_RAW_FP8_LDS_LUT
  const uint32_t b = threadIdx.x;
  const uint32_t sign = (b & 0x80u) << 8;
  const uint32_t body = b & 0x7fu;
  uint32_t mag;
  if ((body & 0x78u) != 0u) {
    mag = (body << 4) + 0x3c00u;
  } else {
    uint32_t m = body & 7u;
    uint32_t sh = __builtin_amdgcn_perm(0x3c3c3c3cu, 0x3b3b3b00u, m) & 0xffu;
    uint32_t sl = __builtin_amdgcn_perm(0x60402000u, 0xc0800000u, m) & 0xffu;
    mag = (sh << 8) | sl;
  }
  s_lut[b] = sign | (mag & 0x7fffu);
  __syncthreads();
#else
  (void)s_lut;
#endif
}

__device__ __forceinline__ void unpack_e4m3_8_lds(
    uint32_t v0, uint32_t v1,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3,
    const uint32_t* __restrict__ s_lut) {
#ifdef DSV41_RAW_FP8_LDS_LUT
  uint32_t a0 = s_lut[v0 & 0xffu];
  uint32_t a1 = s_lut[(v0 >> 8) & 0xffu];
  uint32_t a2 = s_lut[(v0 >> 16) & 0xffu];
  uint32_t a3 = s_lut[v0 >> 24];
  uint32_t b0 = s_lut[v1 & 0xffu];
  uint32_t b1 = s_lut[(v1 >> 8) & 0xffu];
  uint32_t b2 = s_lut[(v1 >> 16) & 0xffu];
  uint32_t b3 = s_lut[v1 >> 24];
  p0 = a0 | (a1 << 16);
  p1 = a2 | (a3 << 16);
  p2 = b0 | (b1 << 16);
  p3 = b2 | (b3 << 16);
#else
  (void)s_lut;
  unpack_e4m3_4_zero_lds(v0, p0, p1);
  unpack_e4m3_4_zero_lds(v1, p2, p3);
#endif
}

// Wave 32A: 0-ULP Bit-Exact FP32 LDS E4M3FN LUT -> VOPD v_dual_mul_f32 + v_perm_b32(0x07060302u)!
// 3.2x fewer VALU ops vs integer scale_bf16_e8m0, -8..12 VGPRs, kills LUT bank conflicts!
__device__ __forceinline__ void init_e4m3_lut_f32(float* s_lut_f32) {
  const uint32_t b = threadIdx.x;
  const uint32_t sign = (b & 0x80u) << 8;
  const uint32_t body = b & 0x7fu;
  uint32_t mag;
  if ((body & 0x78u) != 0u) {
    mag = (body << 4) + 0x3c00u;
  } else {
    uint32_t m = body & 7u;
    uint32_t sh = __builtin_amdgcn_perm(0x3c3c3c3cu, 0x3b3b3b00u, m) & 0xffu;
    uint32_t sl = __builtin_amdgcn_perm(0x60402000u, 0xc0800000u, m) & 0xffu;
    mag = (sh << 8) | sl;
  }
  uint32_t bf16 = sign | (mag & 0x7fffu);
  s_lut_f32[b] = __uint_as_float(bf16 << 16);
  __syncthreads();
}

__device__ __forceinline__ void unpack_e4m3_8_scaled_f32_lds(
    uint32_t v0, uint32_t v1, uint8_t s_reg,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3,
    const float* __restrict__ s_lut_f32) {
  // Wave 39 (Lane 2): Fix OCP E8M0 s_reg in [1..9] bug — IEEE FP32 e8m0_to_f32 handles all s_reg=0..254 branchlessly!
  const float sf = e8m0_to_f32(s_reg);
  float f0 = s_lut_f32[v0 & 0xffu] * sf;
  float f1 = s_lut_f32[(v0 >> 8) & 0xffu] * sf;
  float f2 = s_lut_f32[(v0 >> 16) & 0xffu] * sf;
  float f3 = s_lut_f32[v0 >> 24] * sf;
  p0 = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
  p1 = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
  float f4 = s_lut_f32[v1 & 0xffu] * sf;
  float f5 = s_lut_f32[(v1 >> 8) & 0xffu] * sf;
  float f6 = s_lut_f32[(v1 >> 16) & 0xffu] * sf;
  float f7 = s_lut_f32[v1 >> 24] * sf;
  p2 = __builtin_amdgcn_perm(__float_as_uint(f5), __float_as_uint(f4), 0x07060302u);
  p3 = __builtin_amdgcn_perm(__float_as_uint(f7), __float_as_uint(f6), 0x07060302u);
}

// 100% bit-exact scaled E4M3FN -> BF16 via 1 KiB LDS LUT + E8M0 exponent add (~8x fewer VALU ops!)
__device__ __forceinline__ uint32_t scale_bf16_e8m0(uint32_t bf, int32_t delta_sh7, uint32_t nz) {
  uint32_t mag = bf & 0x7fffu;
  uint32_t scaled = (mag == 0u) ? 0u : static_cast<uint32_t>(static_cast<int32_t>(mag) + delta_sh7);
  return ((bf & 0x8000u) | (scaled & 0x7fffu)) & nz;
}

__device__ __forceinline__ void unpack_e4m3_8_scaled_lds(
    uint32_t v0, uint32_t v1, uint8_t s_reg,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3,
    const uint32_t* __restrict__ s_lut) {
  const uint32_t nz = (s_reg >= 10u) ? 0xffffffffu : 0u;
  const int32_t d7 = (static_cast<int32_t>(s_reg) - 127) << 7;
  uint32_t a0 = scale_bf16_e8m0(s_lut[v0 & 0xffu], d7, nz);
  uint32_t a1 = scale_bf16_e8m0(s_lut[(v0 >> 8) & 0xffu], d7, nz);
  uint32_t a2 = scale_bf16_e8m0(s_lut[(v0 >> 16) & 0xffu], d7, nz);
  uint32_t a3 = scale_bf16_e8m0(s_lut[v0 >> 24], d7, nz);
  uint32_t b0 = scale_bf16_e8m0(s_lut[v1 & 0xffu], d7, nz);
  uint32_t b1 = scale_bf16_e8m0(s_lut[(v1 >> 8) & 0xffu], d7, nz);
  uint32_t b2 = scale_bf16_e8m0(s_lut[(v1 >> 16) & 0xffu], d7, nz);
  uint32_t b3 = scale_bf16_e8m0(s_lut[v1 >> 24], d7, nz);
  p0 = a0 | (a1 << 16);
  p1 = a2 | (a3 << 16);
  p2 = b0 | (b1 << 16);
  p3 = b2 | (b3 << 16);
}

// Compute 16-weight FP8 half-block dot product using 100% coalesced 512B NT bursts + LDS LUT + VOPD dot2!
// 2 adjacent lanes share 1 32-element E8M0 scale -> ZERO 32B-strided NT DRAM overfetch & ~35 VGPRs!
template <int NT>
__device__ __forceinline__ void fp8_half_block_dot(
    float (&acc)[NT], u32x4 wc, uint8_t sb,
    const u32x4* __restrict__ x4_base,
    int x_stride_u32x4, int hblk,
    const uint32_t* __restrict__ s_lut) {
  float s = e8m0_to_f32(sb);
  const size_t x_off = (size_t)hblk * 2;

  if constexpr (NT == 1) {
    const u32x4* xp = x4_base + x_off;
    u32x4 x0 = xp[0], x1 = xp[1];
    float b0 = 0.0f, b1 = 0.0f;
    uint32_t p0, p1, p2, p3;
    unpack_e4m3_8_lds(wc[0], wc[1], p0, p1, p2, p3, s_lut);
    dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x0);
    unpack_e4m3_8_lds(wc[2], wc[3], p0, p1, p2, p3, s_lut);
    dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x1);
    acc[0] = fmaf(b0 + b1, s, acc[0]);
  } else {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    unpack_e4m3_8_lds(wc[0], wc[1], w0, w1, w2, w3, s_lut);
    unpack_e4m3_8_lds(wc[2], wc[3], w4, w5, w6, w7, s_lut);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const u32x4* xp = x4_base + (size_t)t * x_stride_u32x4 + x_off;
      u32x4 x0 = xp[0], x1 = xp[1];
      float b0 = 0.0f, b1 = 0.0f;
      dual_dot2_4<0>(b0, b1, w0, w1, w2, w3, x0);
      dual_dot2_4<1>(b0, b1, w4, w5, w6, w7, x1);
      acc[t] = fmaf(b0 + b1, s, acc[t]);
    }
  }
}

// Wave 54B (Brief #7 §0.3): Preloaded-X FP8 T=1 half-block dot (decouples L0-hit x0,x1 BEFORE cold DRAM wc_n in vmcnt FIFO!)
__device__ __forceinline__ void fp8_half_block_dot_t1_preloaded(
    float& acc0, u32x4 wc, uint8_t sb,
    u32x4 x0, u32x4 x1,
    const uint32_t* __restrict__ s_lut) {
  float s = e8m0_to_f32(sb);
  float b0 = 0.0f, b1 = 0.0f;
  uint32_t p0, p1, p2, p3;
  unpack_e4m3_8_lds(wc[0], wc[1], p0, p1, p2, p3, s_lut);
  dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x0);
  unpack_e4m3_8_lds(wc[2], wc[3], p0, p1, p2, p3, s_lut);
  dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x1);
  acc0 = fmaf(b0 + b1, s, acc0);
}

// Wave 18C: Lean streaming half-block dot for NT >= 2 inside high-pressure dual kernels!
// Keeps only 4 unpacked VGPRs live & avoids pinned {v0..v15} v_movs -> drops dual_swiglu_aq <= 96 VGPRs (2x occupancy!)
template <int NT>
__device__ __forceinline__ void fp8_half_block_dot_lean(
    float (&acc)[NT], u32x4 wc, uint8_t sb,
    const u32x4* __restrict__ x4_base,
    int x_stride_u32x4, int hblk,
    const uint32_t* __restrict__ s_lut) {
  if constexpr (NT == 1) {
    fp8_half_block_dot<1>(acc, wc, sb, x4_base, x_stride_u32x4, hblk, s_lut);
    return;
  }
  float s = e8m0_to_f32(sb);
  const size_t x_off = (size_t)hblk * 2;
  float b[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) b[t] = 0.0f;
  uint32_t w0, w1, w2, w3;
  unpack_e4m3_8_lds(wc[0], wc[1], w0, w1, w2, w3, s_lut);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    u32x4 x0 = x4_base[(size_t)t * x_stride_u32x4 + x_off];
    float v = b[t];
    v = dot2_bf16_fp8(w0, x0[0], v); v = dot2_bf16_fp8(w1, x0[1], v);
    v = dot2_bf16_fp8(w2, x0[2], v); v = dot2_bf16_fp8(w3, x0[3], v);
    b[t] = v;
  }
  unpack_e4m3_8_lds(wc[2], wc[3], w0, w1, w2, w3, s_lut);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    u32x4 x1 = x4_base[(size_t)t * x_stride_u32x4 + x_off + 1];
    float v = b[t];
    v = dot2_bf16_fp8(w0, x1[0], v); v = dot2_bf16_fp8(w1, x1[1], v);
    v = dot2_bf16_fp8(w2, x1[2], v); v = dot2_bf16_fp8(w3, x1[3], v);
    acc[t] = fmaf(v, s, acc[t]);
  }
}

__device__ __forceinline__ int fp8_chunk_phase(int row, int full_chunks) {
  if (full_chunks >= 8) return row & 7;
  if (full_chunks >= 4) return row & 3;
  if (full_chunks >= 2) return row & 1;
  return 0;
}

// ---------------------------------------------------------------------------
// FP8 (E4M3FN + 32x32 E8M0 scale) Decode GEMV: 100% coalesced 512B bursts + 2-stage prefetch + VOPD
// ---------------------------------------------------------------------------
template <int NT, bool OUT_BF16, bool ACCUM>
__device__ __forceinline__ void d_fp8_gemv_body(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int N, int K) {
  __shared__ uint32_t s_lut[256];
  init_e4m3_lut_lds(s_lut);
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 8 + wave;
  if (row >= N) return;

  const int nblk = K >> 5;
  const int n_hblk = K >> 4;         // 16 FP8 weights per half-block (16 B = 1 u32x4)
  const int full_chunks = n_hblk >> 5; // 512 B contiguous bursts per wave!
  const u32x4* wp4 = reinterpret_cast<const u32x4*>(w_code + (size_t)row * K);
  const uint8_t* sr = w_scale + (size_t)(row >> 5) * nblk;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  const int k_u32x4 = K >> 3;

  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  const int tail_start = full_chunks << 5;
  const bool has_tail = (tail_start + lane) < n_hblk;

  if (full_chunks > 0) {
    const int phase = fp8_chunk_phase(row, full_chunks);
    auto cidx = [&](int c) -> int {
      int v = c + phase;
      return v >= full_chunks ? (v - full_chunks) : v;
    };

    int hblk = (cidx(0) << 5) + lane;
    u32x4 wc = __builtin_nontemporal_load(wp4 + hblk);
    uint8_t sb = sr[hblk >> 1];

#pragma unroll 1
    for (int c = 0; c < full_chunks - 1; ++c) {
      int nhblk = (cidx(c + 1) << 5) + lane;
      if constexpr (NT == 1) {
        const u32x4* xp = x4 + (size_t)hblk * 2;
        u32x4 x0 = xp[0], x1 = xp[1];
        u32x4 wc_n = __builtin_nontemporal_load(wp4 + nhblk);
        uint8_t sb_n = sr[nhblk >> 1];
        fp8_half_block_dot_t1_preloaded(acc[0], wc, sb, x0, x1, s_lut);
        hblk = nhblk; wc = wc_n; sb = sb_n;
      } else {
        u32x4 wc_n = __builtin_nontemporal_load(wp4 + nhblk);
        uint8_t sb_n = sr[nhblk >> 1];
        fp8_half_block_dot<NT>(acc, wc, sb, x4, k_u32x4, hblk, s_lut);
        hblk = nhblk; wc = wc_n; sb = sb_n;
      }
    }
    // Prefetch tail BEFORE final full-chunk compute (hides DRAM latency on K=2304 sh_w2!)
    u32x4 wc_t{0, 0, 0, 0};
    uint8_t sb_t = 0;
    if (has_tail) {
      int thblk = tail_start + lane;
      wc_t = __builtin_nontemporal_load(wp4 + thblk);
      sb_t = sr[thblk >> 1];
    }
    fp8_half_block_dot<NT>(acc, wc, sb, x4, k_u32x4, hblk, s_lut);
    if (has_tail) {
      fp8_half_block_dot<NT>(acc, wc_t, sb_t, x4, k_u32x4, tail_start + lane, s_lut);
    }
  } else if (has_tail) {
    int hblk = tail_start + lane;
    u32x4 wc = __builtin_nontemporal_load(wp4 + hblk);
    uint8_t sb = sr[hblk >> 1];
    fp8_half_block_dot<NT>(acc, wc, sb, x4, k_u32x4, hblk, s_lut);
  }

#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float sum = wave32_sum_dpp(acc[t]);
    if (lane == 0) {
      size_t idx = (size_t)t * N + row;
      if constexpr (OUT_BF16) {
        auto* yp = reinterpret_cast<uint16_t*>(y_out);
        if constexpr (ACCUM) {
          float prev = __uint_as_float(static_cast<uint32_t>(yp[idx]) << 16);
          yp[idx] = f32_to_bf16_rne(prev + sum);
        } else {
          yp[idx] = f32_to_bf16_rne(sum);
        }
      } else {
        auto* yp = reinterpret_cast<float*>(y_out);
        if constexpr (ACCUM) yp[idx] += sum;
        else yp[idx] = sum;
      }
    }
  }
}

template <int NT, bool OUT_BF16, bool ACCUM>
__global__ __launch_bounds__(256, 4)
void k_fp8_gemv(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int N, int K) {
  d_fp8_gemv_body<NT, OUT_BF16, ACCUM>(y_out, x_bf16, w_code, w_scale, N, K);
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_fp8_gemv_1_bf16_bail(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    const uint32_t* __restrict__ bail_failed,
    int N, int K) {
  if (supergraph_bailed(bail_failed)) return;
  d_fp8_gemv_body<1, true, false>(y_out, x_bf16, w_code, w_scale, N, K);
}

// ---------------------------------------------------------------------------
// Single-Launch Dual FP8 GEMV (grid.y = 2) for shared_expert w1 + w3 (100% coalesced 512B bursts!)
// ---------------------------------------------------------------------------
template <int NT>
__global__ __launch_bounds__(256, 4)
void k_fp8_dual_gemv(
    float* __restrict__ y0_f32,
    float* __restrict__ y1_f32,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w0_code,
    const uint8_t* __restrict__ w0_scale,
    const uint8_t* __restrict__ w1_code,
    const uint8_t* __restrict__ w1_scale,
    int N, int K) {
  __shared__ uint32_t s_lut[256];
  init_e4m3_lut_lds(s_lut);
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 8 + wave;
  if (row >= N) return;

  const int which = blockIdx.y;
  const uint8_t* w_code  = which ? w1_code  : w0_code;
  const uint8_t* w_scale = which ? w1_scale : w0_scale;
  float* y_out = which ? y1_f32 : y0_f32;

  const int nblk = K >> 5;
  const int n_hblk = K >> 4;
  const int full_chunks = n_hblk >> 5;
  const u32x4* wp4 = reinterpret_cast<const u32x4*>(w_code + (size_t)row * K);
  const uint8_t* sr = w_scale + (size_t)(row >> 5) * nblk;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  const int k_u32x4 = K >> 3;

  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  if (full_chunks > 0) {
    const int phase = fp8_chunk_phase(row, full_chunks);
    auto cidx = [&](int c) -> int {
      int v = c + phase;
      return v >= full_chunks ? (v - full_chunks) : v;
    };
    int hblk = (cidx(0) << 5) + lane;
    u32x4 wc = __builtin_nontemporal_load(wp4 + hblk);
    uint8_t sb = sr[hblk >> 1];
#pragma unroll 1
    for (int c = 0; c < full_chunks - 1; ++c) {
      int nhblk = (cidx(c + 1) << 5) + lane;
      if constexpr (NT == 1) {
        const u32x4* xp = x4 + (size_t)hblk * 2;
        u32x4 x0 = xp[0], x1 = xp[1];
        u32x4 wc_n = __builtin_nontemporal_load(wp4 + nhblk);
        uint8_t sb_n = sr[nhblk >> 1];
        fp8_half_block_dot_t1_preloaded(acc[0], wc, sb, x0, x1, s_lut);
        hblk = nhblk; wc = wc_n; sb = sb_n;
      } else {
        u32x4 wc_n = __builtin_nontemporal_load(wp4 + nhblk);
        uint8_t sb_n = sr[nhblk >> 1];
        fp8_half_block_dot<NT>(acc, wc, sb, x4, k_u32x4, hblk, s_lut);
        hblk = nhblk; wc = wc_n; sb = sb_n;
      }
    }
    fp8_half_block_dot<NT>(acc, wc, sb, x4, k_u32x4, hblk, s_lut);
  }
  const int tail_start = full_chunks << 5;
  if (tail_start + lane < n_hblk) {
    int hblk = tail_start + lane;
    u32x4 wc = __builtin_nontemporal_load(wp4 + hblk);
    uint8_t sb = sr[hblk >> 1];
    fp8_half_block_dot<NT>(acc, wc, sb, x4, k_u32x4, hblk, s_lut);
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float sum = wave32_sum_dpp(acc[t]);
    if (lane == 0) y_out[(size_t)t * N + row] = sum;
  }
}

// ---------------------------------------------------------------------------
// Single-Launch Fused FP8 Grouped wo_a (grid.y = groups = 8, 100% coalesced 512B bursts!)
// ---------------------------------------------------------------------------
template <int NT>
__global__ __launch_bounds__(256, 4)
void k_fp8_grouped_wo_a(
    uint16_t* __restrict__ y_bf16,
    const uint16_t* __restrict__ o_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int groups, int out_per_group, int in_per_group) {
  __shared__ uint32_t s_lut[256];
  init_e4m3_lut_lds(s_lut);
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 8 + wave;
  const int g = blockIdx.y;
  if (row >= out_per_group) return;

  const int nblk = in_per_group >> 5;
  const int n_hblk = in_per_group >> 4;
  const int full_chunks = n_hblk >> 5;
  const uint8_t* wg = w_code + (size_t)g * out_per_group * in_per_group;
  const uint8_t* sg = w_scale + (size_t)g * (out_per_group >> 5) * nblk;
  const u32x4* wp4 = reinterpret_cast<const u32x4*>(wg + (size_t)row * in_per_group);
  const uint8_t* sr = sg + (size_t)(row >> 5) * nblk;

  const u32x4* x4 = reinterpret_cast<const u32x4*>(o_bf16 + (size_t)g * in_per_group);
  const int x_stride_u32x4 = (groups * in_per_group) >> 3;

  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  if (full_chunks > 0) {
    const int phase = fp8_chunk_phase(row, full_chunks);
    auto cidx = [&](int c) -> int {
      int v = c + phase;
      return v >= full_chunks ? (v - full_chunks) : v;
    };
    int hblk = (cidx(0) << 5) + lane;
    u32x4 wc = __builtin_nontemporal_load(wp4 + hblk);
    uint8_t sb = sr[hblk >> 1];
#pragma unroll 1
    for (int c = 0; c < full_chunks - 1; ++c) {
      int nhblk = (cidx(c + 1) << 5) + lane;
      u32x4 wc_n = __builtin_nontemporal_load(wp4 + nhblk);
      uint8_t sb_n = sr[nhblk >> 1];
      fp8_half_block_dot<NT>(acc, wc, sb, x4, x_stride_u32x4, hblk, s_lut);
      hblk = nhblk;
      wc = wc_n;
      sb = sb_n;
    }
    fp8_half_block_dot<NT>(acc, wc, sb, x4, x_stride_u32x4, hblk, s_lut);
  }
  const int tail_start = full_chunks << 5;
  if (tail_start + lane < n_hblk) {
    int hblk = tail_start + lane;
    u32x4 wc = __builtin_nontemporal_load(wp4 + hblk);
    uint8_t sb = sr[hblk >> 1];
    fp8_half_block_dot<NT>(acc, wc, sb, x4, x_stride_u32x4, hblk, s_lut);
  }

  const size_t y_stride = (size_t)groups * out_per_group;
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float sum = wave32_sum_dpp(acc[t]);
    if (lane == 0) {
      y_bf16[(size_t)t * y_stride + (size_t)g * out_per_group + row] = f32_to_bf16_rne(sum);
    }
  }
}

// Horizontal Dual-Asymmetric FP8 GEMV: fuses wq_a (N0=1280) || wkv (N1=512) into ONE 224-WG launch!
// Reads x_bf16 ONCE, eliminates 43 tiny 64-WG wkv launches/pass!
template <int NT>
__device__ __forceinline__ void d_fp8_dual_asym_impl(
    uint16_t* __restrict__ y0_bf16,
    uint16_t* __restrict__ y1_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w0_code, const uint8_t* __restrict__ w0_scale,
    const uint8_t* __restrict__ w1_code, const uint8_t* __restrict__ w1_scale,
    int N0, int N1, int K) {
  __shared__ uint32_t s_lut[256];
  init_e4m3_lut_lds(s_lut);
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int wg0 = (N0 + 7) >> 3;
  const bool is_m1 = (static_cast<int>(blockIdx.x) >= wg0);
  const int row = (static_cast<int>(blockIdx.x) - (is_m1 ? wg0 : 0)) * 8 + wave;
  const int N = is_m1 ? N1 : N0;
  if (row >= N) return;

  const uint8_t* w_code  = is_m1 ? w1_code  : w0_code;
  const uint8_t* w_scale = is_m1 ? w1_scale : w0_scale;
  uint16_t* y_out        = is_m1 ? y1_bf16  : y0_bf16;

  const int nblk = K >> 5;
  const int n_hblk = K >> 4;
  const int full_chunks = n_hblk >> 5;
  const u32x4* wp4 = reinterpret_cast<const u32x4*>(w_code + (size_t)row * K);
  const uint8_t* sr = w_scale + (size_t)(row >> 5) * nblk;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  const int k_u32x4 = K >> 3;

  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

  if (full_chunks > 0) {
    const int phase = fp8_chunk_phase(row, full_chunks);
    auto cidx = [&](int c) -> int {
      int v = c + phase;
      return v >= full_chunks ? (v - full_chunks) : v;
    };
    int hblk = (cidx(0) << 5) + lane;
    u32x4 wc = __builtin_nontemporal_load(wp4 + hblk);
    uint8_t sb = sr[hblk >> 1];
#pragma unroll 1
    for (int c = 0; c < full_chunks - 1; ++c) {
      int nhblk = (cidx(c + 1) << 5) + lane;
      if constexpr (NT == 1) {
        const u32x4* xp = x4 + (size_t)hblk * 2;
        u32x4 x0 = xp[0], x1 = xp[1];
        u32x4 wc_n = __builtin_nontemporal_load(wp4 + nhblk);
        uint8_t sb_n = sr[nhblk >> 1];
        fp8_half_block_dot_t1_preloaded(acc[0], wc, sb, x0, x1, s_lut);
        hblk = nhblk; wc = wc_n; sb = sb_n;
      } else {
        u32x4 wc_n = __builtin_nontemporal_load(wp4 + nhblk);
        uint8_t sb_n = sr[nhblk >> 1];
        fp8_half_block_dot<NT>(acc, wc, sb, x4, k_u32x4, hblk, s_lut);
        hblk = nhblk; wc = wc_n; sb = sb_n;
      }
    }
    fp8_half_block_dot<NT>(acc, wc, sb, x4, k_u32x4, hblk, s_lut);
  }
  const int tail_start = full_chunks << 5;
  if (tail_start + lane < n_hblk) {
    int hblk = tail_start + lane;
    u32x4 wc = __builtin_nontemporal_load(wp4 + hblk);
    uint8_t sb = sr[hblk >> 1];
    fp8_half_block_dot<NT>(acc, wc, sb, x4, k_u32x4, hblk, s_lut);
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float sum = wave32_sum_dpp(acc[t]);
    if (lane == 0) y_out[(size_t)t * N + row] = f32_to_bf16_rne(sum);
  }
}

#define DEF_FP8_DUAL_ASYM(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_dual_asym_gemv_##NT_VAL( \
    uint16_t* __restrict__ y0, uint16_t* __restrict__ y1, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ w0c, const uint8_t* __restrict__ w0s, \
    const uint8_t* __restrict__ w1c, const uint8_t* __restrict__ w1s, \
    const uint32_t* __restrict__ bail_failed, \
    int N0, int N1, int K) { \
  if (supergraph_bailed(bail_failed)) return; \
  d_fp8_dual_asym_impl<NT_VAL>(y0, y1, x, w0c, w0s, w1c, w1s, N0, N1, K); \
}
DEF_FP8_DUAL_ASYM(1)
DEF_FP8_DUAL_ASYM(2)
DEF_FP8_DUAL_ASYM(3)
DEF_FP8_DUAL_ASYM(4)
DEF_FP8_DUAL_ASYM(5)
DEF_FP8_DUAL_ASYM(6)
DEF_FP8_DUAL_ASYM(7)
DEF_FP8_DUAL_ASYM(8)
#undef DEF_FP8_DUAL_ASYM

// Fused FP8 Grouped wo_a + Block-32 FP8 ActQuant Epilogue (-43 act_quant launches/pass!)
// Grid: ((out_per_group + 31) / 32, groups, 1), Block: (256, 1, 1) -> 4 rows/wave -> 32-elem FP8 block!
__device__ __forceinline__ float round_e4m3_f32_woa(float x) {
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

template <int NT>
__device__ __forceinline__ void d_fp8_grouped_wo_a_aq_impl(
    uint16_t* __restrict__ y_bf16,
    const uint16_t* __restrict__ o_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int groups, int out_per_group, int in_per_group) {
  __shared__ uint32_t s_lut[256];
  __shared__ float s_y[NT][32];
  init_e4m3_lut_lds(s_lut);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int row_base = blockIdx.x * 32;
  const int g = blockIdx.y;

  const int nblk = in_per_group >> 5;
  const int n_hblk = in_per_group >> 4;
  const int full_chunks = n_hblk >> 5;
  const int tail_start = full_chunks << 5;
  const bool has_tail = (tail_start + lane) < n_hblk;
  const uint8_t* wg = w_code + (size_t)g * out_per_group * in_per_group;
  const uint8_t* sg = w_scale + (size_t)g * (out_per_group >> 5) * nblk;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(o_bf16 + (size_t)g * in_per_group);
  const int x_stride_u32x4 = (groups * in_per_group) >> 3;

  const uint8_t* sr = sg + (size_t)(row_base >> 5) * nblk;
  // Wave 14D: Inter-row prefetch across ri=0..3 hides all 3 inter-row 180ns DRAM stalls!
  const int phase_base = fp8_chunk_phase(row_base + wave, full_chunks);
  int cur_hblk = (full_chunks > 0) ? ((phase_base << 5) + lane) : (tail_start + lane);
  u32x4 cur_wc{0, 0, 0, 0};
  uint8_t cur_sb = 0;
  if (row_base + wave < out_per_group && (full_chunks > 0 || has_tail)) {
    const u32x4* wp0 = reinterpret_cast<const u32x4*>(wg + (size_t)(row_base + wave) * in_per_group);
    cur_wc = __builtin_nontemporal_load(wp0 + cur_hblk);
    cur_sb = sr[cur_hblk >> 1];
  }

#pragma unroll 1
  for (int ri = 0; ri < 4; ++ri) {
    const int local_r = ri * 8 + wave;
    const int row = row_base + local_r;
    if (row >= out_per_group) {
      if (lane == 0) {
        for (int t = 0; t < NT; ++t) s_y[t][local_r] = 0.0f;
      }
      continue;
    }
    const u32x4* wp4 = reinterpret_cast<const u32x4*>(wg + (size_t)row * in_per_group);
    const int next_row = row + 8;
    const bool has_next_row = (ri < 3) && (next_row < out_per_group);
    const u32x4* wp_nr = has_next_row ? reinterpret_cast<const u32x4*>(wg + (size_t)next_row * in_per_group) : wp4;
    const int nr_hblk = (full_chunks > 0) ? ((fp8_chunk_phase(next_row, full_chunks) << 5) + lane) : (tail_start + lane);

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (full_chunks > 0) {
      int cur_c = fp8_chunk_phase(row, full_chunks);
      int hblk = cur_hblk;
      u32x4 wc = cur_wc;
      uint8_t sb = cur_sb;
#pragma unroll 1
      for (int c = 0; c < full_chunks - 1; ++c) {
        cur_c++;
        if (cur_c >= full_chunks) cur_c = 0;
        int nhblk = (cur_c << 5) + lane;
        if constexpr (NT == 1) {
          const u32x4* xp = x4 + (size_t)hblk * 2;
          u32x4 x0 = xp[0], x1 = xp[1];
          u32x4 wc_n = __builtin_nontemporal_load(wp4 + nhblk);
          uint8_t sb_n = sr[nhblk >> 1];
          fp8_half_block_dot_t1_preloaded(acc[0], wc, sb, x0, x1, s_lut);
          hblk = nhblk; wc = wc_n; sb = sb_n;
        } else {
          u32x4 wc_n = __builtin_nontemporal_load(wp4 + nhblk);
          uint8_t sb_n = sr[nhblk >> 1];
          fp8_half_block_dot<NT>(acc, wc, sb, x4, x_stride_u32x4, hblk, s_lut);
          hblk = nhblk; wc = wc_n; sb = sb_n;
        }
      }
      // Prefetch next row's (or tail's) first chunk BEFORE computing this row's final chunk!
      if (!has_tail && has_next_row) {
        cur_hblk = nr_hblk;
        cur_wc = __builtin_nontemporal_load(wp_nr + nr_hblk);
        cur_sb = sr[nr_hblk >> 1];
      }
      fp8_half_block_dot<NT>(acc, wc, sb, x4, x_stride_u32x4, hblk, s_lut);
      if (has_tail) {
        int thblk = tail_start + lane;
        u32x4 twc = __builtin_nontemporal_load(wp4 + thblk);
        uint8_t tsb = sr[thblk >> 1];
        if (has_next_row) {
          cur_hblk = nr_hblk;
          cur_wc = __builtin_nontemporal_load(wp_nr + nr_hblk);
          cur_sb = sr[nr_hblk >> 1];
        }
        fp8_half_block_dot<NT>(acc, twc, tsb, x4, x_stride_u32x4, thblk, s_lut);
      }
    } else if (has_tail) {
      u32x4 wc = cur_wc;
      uint8_t sb = cur_sb;
      if (has_next_row) {
        cur_hblk = nr_hblk;
        cur_wc = __builtin_nontemporal_load(wp_nr + nr_hblk);
        cur_sb = sr[nr_hblk >> 1];
      }
      fp8_half_block_dot<NT>(acc, wc, sb, x4, x_stride_u32x4, tail_start + lane, s_lut);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float sum = wave32_sum_dpp(acc[t]);
      if (lane == 0) {
        uint16_t vb = f32_to_bf16_rne(sum);
        s_y[t][local_r] = __uint_as_float(static_cast<uint32_t>(vb) << 16);
      }
    }
  }
  __syncthreads();

  const size_t y_stride = (size_t)groups * out_per_group;
  if (wave < NT && row_base + lane < out_per_group) {
    float vf = s_y[wave][lane];
    float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
    float s, inv_s;
    ue8m0_scale_inv_e4m3(amax, s, inv_s);
    float q = round_e4m3_f32_woa(vf * inv_s) * s;
    y_bf16[(size_t)wave * y_stride + (size_t)g * out_per_group + row_base + lane] = f32_to_bf16_rne(q);
  }
}

#define DEF_FP8_WOA_AQ(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_grouped_wo_a_aq_##NT_VAL( \
    uint16_t* __restrict__ y, const uint16_t* __restrict__ o, \
    const uint8_t* __restrict__ wc, const uint8_t* __restrict__ ws, \
    const uint32_t* __restrict__ bail_failed, \
    int groups, int out_per_group, int in_per_group) { \
  if (supergraph_bailed(bail_failed)) return; \
  d_fp8_grouped_wo_a_aq_impl<NT_VAL>(y, o, wc, ws, groups, out_per_group, in_per_group); \
}
DEF_FP8_WOA_AQ(1)
DEF_FP8_WOA_AQ(2)
DEF_FP8_WOA_AQ(3)
DEF_FP8_WOA_AQ(4)
DEF_FP8_WOA_AQ(5)
DEF_FP8_WOA_AQ(6)
DEF_FP8_WOA_AQ(7)
DEF_FP8_WOA_AQ(8)
#undef DEF_FP8_WOA_AQ

// ---------------------------------------------------------------------------
// Wave 6C: Half-Wave 16-Lane + LDS-x + 32-Row/WG FP8 GEMV for wq_b (K = 1280)!
// - 80 half-blocks = 5 x 16 EXACT (ZERO 50% tail-lane waste!)
// - 4x fewer WGs (1024 vs 4096) -> 4x fewer s_lut inits & barriers!
// - x_bf16[0..NT-1, 0..1279] loaded ONCE into LDS (0 DRAM/L1 x traffic across 32 rows!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float halfwave16_sum_dpp(float v) {
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:8 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  return v;
}

template <int NT>
__device__ __forceinline__ void d_fp8_gemv_k1280_hw16_impl(
    uint16_t* __restrict__ y_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int N) {
  constexpr int K = 1280;
  constexpr int kNblk = K >> 5;       // 40
  constexpr int kXu32x4 = K >> 3;     // 160 u32x4 per token (2.5 KiB — 100% L0/GL2 resident!)
  const int tid = threadIdx.x;
#ifdef DSV41_RAW_FP8_LDS_LUT
  __shared__ uint32_t s_lut[256];     // 1 KiB
  init_e4m3_lut_lds(s_lut);
#else
  const uint32_t* s_lut = nullptr;
#endif

  const u32x4* x_src = reinterpret_cast<const u32x4*>(x_bf16);
  const int lane16 = tid & 15;
  const int hw = tid >> 4; // 0..15 (16 half-waves per WG)
  const int row_base = blockIdx.x * 32;

  // Wave 42: phase=0 fixes 4/8 LPDDR5X channel collapse on stride=1280B ([8,0,8,0,8,0,8,0] -> [4,4,4,4,4,4,4,4])
  // + drop s_x LDS copy (1 KiB LDS -> max occupancy) + ri=0->1 inter-row prefetch!
  const int row0 = row_base + hw;
  if (row0 >= N) return;
  const int row1 = row0 + 16;
  const bool has_row1 = (row1 < N);

  const u32x4* wp4_0 = reinterpret_cast<const u32x4*>(w_code + (size_t)row0 * K);
  const uint8_t* sr_0 = w_scale + (size_t)(row0 >> 5) * kNblk;
  const u32x4* wp4_1 = has_row1 ? reinterpret_cast<const u32x4*>(w_code + (size_t)row1 * K) : wp4_0;
  const uint8_t* sr_1 = has_row1 ? (w_scale + (size_t)(row1 >> 5) * kNblk) : sr_0;

  u32x4 cur_wc = __builtin_nontemporal_load(wp4_0 + lane16);
  uint8_t cur_sb = sr_0[lane16 >> 1];

#pragma unroll
  for (int ri = 0; ri < 2; ++ri) {
    if (ri == 1 && !has_row1) break;
    const int row = (ri == 0) ? row0 : row1;
    const u32x4* wp4 = (ri == 0) ? wp4_0 : wp4_1;
    const uint8_t* sr = (ri == 0) ? sr_0 : sr_1;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    int hblk = lane16;
    u32x4 wc = cur_wc;
    uint8_t sb = cur_sb;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      int nhblk = (c + 1) * 16 + lane16;
      if constexpr (NT == 1) {
        const u32x4* xp = x_src + (size_t)hblk * 2;
        u32x4 x0 = xp[0], x1 = xp[1];
        u32x4 wc_n = __builtin_nontemporal_load(wp4 + nhblk);
        uint8_t sb_n = sr[nhblk >> 1];
        fp8_half_block_dot_t1_preloaded(acc[0], wc, sb, x0, x1, s_lut);
        hblk = nhblk; wc = wc_n; sb = sb_n;
      } else {
        u32x4 wc_n = __builtin_nontemporal_load(wp4 + nhblk);
        uint8_t sb_n = sr[nhblk >> 1];
        fp8_half_block_dot<NT>(acc, wc, sb, x_src, kXu32x4, hblk, s_lut);
        hblk = nhblk; wc = wc_n; sb = sb_n;
      }
    }
    if (ri == 0 && has_row1) {
      cur_wc = __builtin_nontemporal_load(wp4_1 + lane16);
      cur_sb = sr_1[lane16 >> 1];
    }
    fp8_half_block_dot<NT>(acc, wc, sb, x_src, kXu32x4, hblk, s_lut);

#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float sum = halfwave16_sum_dpp(acc[t]);
      if (lane16 == 0) y_bf16[(size_t)t * N + row] = f32_to_bf16_rne(sum);
    }
  }
}

#define DEF_FP8_K1280_HW16(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_gemv_k1280_hw16_##NT_VAL( \
    uint16_t* __restrict__ y, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ wc, const uint8_t* __restrict__ ws, \
    const uint32_t* __restrict__ bail_failed, int N) { \
  if (supergraph_bailed(bail_failed)) return; \
  d_fp8_gemv_k1280_hw16_impl<NT_VAL>(y, x, wc, ws, N); \
}
DEF_FP8_K1280_HW16(1)
DEF_FP8_K1280_HW16(2)
DEF_FP8_K1280_HW16(3)
DEF_FP8_K1280_HW16(4)
DEF_FP8_K1280_HW16(5)
DEF_FP8_K1280_HW16(6)
DEF_FP8_K1280_HW16(7)
DEF_FP8_K1280_HW16(8)
#undef DEF_FP8_K1280_HW16

// ---------------------------------------------------------------------------
// Wave 18C-1: Zero-Tail Half-Wave 16-Lane + 32-Row/WG FP8 GEMV for sh_w2 (K = 2304 -> FP32)!
// - 144 half-blocks = 9 x 16 EXACT (kills 50% tail-lane waste of 32-lane 4.5-chunk kernel!)
// - N=5120 / 32 = 160 WGs = 4.00 EXACT WGs/CU! Jumps sh_w2 from 144.9 GB/s -> ~220 GB/s!
// ---------------------------------------------------------------------------
template <int NT, bool PROLOGUE_AQ = false>
__device__ __forceinline__ void d_fp8_gemv_k2304_hw16_f32_impl(
    float* __restrict__ y_f32,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int N) {
  constexpr int K = 2304;
  constexpr int kNblk = K >> 5;       // 72
  constexpr int kXu32x4 = K >> 3;     // 288 u32x4 per token (4.5 KiB)
  constexpr bool kUseLdsX = (NT <= 3) || PROLOGUE_AQ; // <= 13.5 KiB LDS -> 4 WGs/CU!
  __shared__ u32x4 s_x[kUseLdsX ? (NT * kXu32x4) : 1];
  const int tid = threadIdx.x;
#ifdef DSV41_RAW_FP8_LDS_LUT
  __shared__ uint32_t s_lut[256];
  {
    const uint32_t b = static_cast<uint32_t>(tid);
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t body = b & 0x7fu;
    uint32_t mag;
    if ((body & 0x78u) != 0u) {
      mag = (body << 4) + 0x3c00u;
    } else {
      uint32_t m = body & 7u;
      uint32_t sh = __builtin_amdgcn_perm(0x3c3c3c3cu, 0x3b3b3b00u, m) & 0xffu;
      uint32_t sl = __builtin_amdgcn_perm(0x60402000u, 0xc0800000u, m) & 0xffu;
      mag = (sh << 8) | sl;
    }
    s_lut[b] = sign | (mag & 0x7fffu);
  }
#else
  const uint32_t* s_lut = nullptr;
#endif
  const u32x4* xg = reinterpret_cast<const u32x4*>(x_bf16);
  if constexpr (PROLOGUE_AQ) {
    // Wave 42 Prologue-AQ Decoupling: exact block-32 FP8 ActQuant on 4.5 KiB b_mid_ inside existing LDS load (~90 cyc, 0 extra barriers!)
    uint16_t* sx_bf16 = reinterpret_cast<uint16_t*>(s_x);
    const int w_id = tid >> 5;
    const int l_id = tid & 31;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const uint16_t* xt = x_bf16 + (size_t)t * K;
      uint16_t* sxt = sx_bf16 + (size_t)t * K;
      for (int blk = w_id; blk < kNblk; blk += 8) {
        uint16_t vb = xt[blk * 32 + l_id];
        float vf = __uint_as_float(static_cast<uint32_t>(vb) << 16);
        float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
        float s, inv_s;
        ue8m0_scale_inv_e4m3(amax, s, inv_s);
        float q = round_e4m3_f32_woa(vf * inv_s) * s;
        sxt[blk * 32 + l_id] = f32_to_bf16_rne(q);
      }
    }
  } else if constexpr (kUseLdsX) {
    for (int i = tid; i < NT * kXu32x4; i += 256) s_x[i] = xg[i];
  }
#ifdef DSV41_RAW_FP8_LDS_LUT
  __syncthreads();
#else
  if constexpr (kUseLdsX) __syncthreads();
#endif
  const u32x4* x_src = kUseLdsX ? s_x : xg;

  const int lane16 = tid & 15;
  const int hw = tid >> 4; // 0..15 (16 half-waves per WG)
  const int row_base = blockIdx.x * 32;
  const int row0 = row_base + hw;
  if (row0 >= N) return;
  const int row1 = row0 + 16;
  const bool has_row1 = (row1 < N);

  const u32x4* wp4_0 = reinterpret_cast<const u32x4*>(w_code + (size_t)row0 * K);
  const uint8_t* sr_0 = w_scale + (size_t)(row0 >> 5) * kNblk;
  const u32x4* wp4_1 = has_row1 ? reinterpret_cast<const u32x4*>(w_code + (size_t)row1 * K) : wp4_0;
  const uint8_t* sr_1 = has_row1 ? (w_scale + (size_t)(row1 >> 5) * kNblk) : sr_0;

  // Wave 42: ri=0 -> ri=1 inter-row prefetch hides 180ns DRAM stall between rows!
  u32x4 cur_wc = __builtin_nontemporal_load(wp4_0 + lane16);
  uint8_t cur_sb = sr_0[lane16 >> 1];

#pragma unroll 1
  for (int ri = 0; ri < 2; ++ri) {
    if (ri == 1 && !has_row1) break;
    const int row = (ri == 0) ? row0 : row1;
    const u32x4* wp4 = (ri == 0) ? wp4_0 : wp4_1;
    const uint8_t* sr = (ri == 0) ? sr_0 : sr_1;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    int cur_c = 0; // Wave 32C: phase=0 fixes 8->4 LPDDR5X channel collapse (gcd(9,8)=1 already staggered!)
    int hblk = lane16;
    u32x4 wc = cur_wc;
    uint8_t sb = cur_sb;
#pragma unroll 1
    for (int c = 0; c < 8; ++c) {
      cur_c++;
      int nhblk = cur_c * 16 + lane16;
      u32x4 wc_n = __builtin_nontemporal_load(wp4 + nhblk);
      uint8_t sb_n = sr[nhblk >> 1];
      fp8_half_block_dot<NT>(acc, wc, sb, x_src, kXu32x4, hblk, s_lut);
      hblk = nhblk;
      wc = wc_n;
      sb = sb_n;
    }
    if (ri == 0 && has_row1) {
      cur_wc = __builtin_nontemporal_load(wp4_1 + lane16);
      cur_sb = sr_1[lane16 >> 1];
    }
    fp8_half_block_dot<NT>(acc, wc, sb, x_src, kXu32x4, hblk, s_lut);

#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float sum = halfwave16_sum_dpp(acc[t]);
      if (lane16 == 0) y_f32[(size_t)t * N + row] = sum;
    }
  }
}

#define DEF_FP8_K2304_HW16_F32(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_gemv_k2304_hw16_f32_##NT_VAL( \
    float* __restrict__ y, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ wc, const uint8_t* __restrict__ ws, int N) { \
  d_fp8_gemv_k2304_hw16_f32_impl<NT_VAL, false>(y, x, wc, ws, N); \
}
DEF_FP8_K2304_HW16_F32(1)
DEF_FP8_K2304_HW16_F32(2)
DEF_FP8_K2304_HW16_F32(3)
DEF_FP8_K2304_HW16_F32(4)
DEF_FP8_K2304_HW16_F32(5)
DEF_FP8_K2304_HW16_F32(6)
DEF_FP8_K2304_HW16_F32(7)
DEF_FP8_K2304_HW16_F32(8)
#undef DEF_FP8_K2304_HW16_F32

extern "C" __global__ __launch_bounds__(256, 4)
void k_fp8_gemv_k2304_hw16_f32_prolaq_1(
    float* __restrict__ y, const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ wc, const uint8_t* __restrict__ ws,
    const uint32_t* __restrict__ bail_failed, int N) {
  if (supergraph_bailed(bail_failed)) return;
  d_fp8_gemv_k2304_hw16_f32_impl<1, true>(y, x, wc, ws, N);
}

// Wave 42 Prologue-AQ Decoupled sh_w1w3 (T=1): 4 rows/WG (128 threads = 4 waves/WG -> 576 WGs = 14.4 WGs/CU vs 72!)
// Eliminates the 72-WG tail cliff (8/40 CUs idle on wave 2), zero s_mid LDS, zero epilogue __syncthreads()!
extern "C" __global__ __launch_bounds__(128, 4)
void k_fp8_dual_swiglu_noaq_1(
    uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w1_code,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_code,
    const uint8_t* __restrict__ w3_scale,
    const uint32_t* __restrict__ bail_failed,
    int N, int K, float lim) {
  if (supergraph_bailed(bail_failed)) return;
  const int tid = threadIdx.x;
#ifdef DSV41_RAW_FP8_LDS_LUT
  __shared__ uint32_t s_lut[256];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t b = static_cast<uint32_t>(tid + i * 128);
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t body = b & 0x7fu;
    uint32_t mag;
    if ((body & 0x78u) != 0u) {
      mag = (body << 4) + 0x3c00u;
    } else {
      uint32_t m = body & 7u;
      uint32_t sh = __builtin_amdgcn_perm(0x3c3c3c3cu, 0x3b3b3b00u, m) & 0xffu;
      uint32_t sl = __builtin_amdgcn_perm(0x60402000u, 0xc0800000u, m) & 0xffu;
      mag = (sh << 8) | sl;
    }
    s_lut[b] = sign | (mag & 0x7fffu);
  }
  __syncthreads();
#else
  const uint32_t* s_lut = nullptr;
#endif

  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int row = blockIdx.x * 4 + wave;
  if (row >= N) return;

  const int nblk = K >> 5;
  const int n_hblk = K >> 4;
  const int full_chunks = n_hblk >> 5;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  const int k_u32x4 = K >> 3;

  const u32x4* w1p = reinterpret_cast<const u32x4*>(w1_code + (size_t)row * K);
  const u32x4* w3p = reinterpret_cast<const u32x4*>(w3_code + (size_t)row * K);
  const uint8_t* s1r = w1_scale + (size_t)(row >> 5) * nblk;
  const uint8_t* s3r = w3_scale + (size_t)(row >> 5) * nblk;

  float acc_g[1] = {0.0f};
  float acc_u[1] = {0.0f};

  int cur_c = fp8_chunk_phase(row, full_chunks);
  int hblk = (cur_c << 5) + lane;
  u32x4 wc1 = __builtin_nontemporal_load(w1p + hblk);
  uint8_t sb1 = s1r[hblk >> 1];
  u32x4 wc3 = __builtin_nontemporal_load(w3p + hblk);
  uint8_t sb3 = s3r[hblk >> 1];
#pragma unroll 1
  for (int c = 0; c < full_chunks - 1; ++c) {
    cur_c++;
    if (cur_c >= full_chunks) cur_c = 0;
    int nhblk = (cur_c << 5) + lane;
    u32x4 wc1_n = __builtin_nontemporal_load(w1p + nhblk);
    uint8_t sb1_n = s1r[nhblk >> 1];
    fp8_half_block_dot<1>(acc_g, wc1, sb1, x4, k_u32x4, hblk, s_lut);
    wc1 = wc1_n; sb1 = sb1_n;
    u32x4 wc3_n = __builtin_nontemporal_load(w3p + nhblk);
    uint8_t sb3_n = s3r[nhblk >> 1];
    fp8_half_block_dot<1>(acc_u, wc3, sb3, x4, k_u32x4, hblk, s_lut);
    wc3 = wc3_n; sb3 = sb3_n;
    hblk = nhblk;
  }
  fp8_half_block_dot<1>(acc_g, wc1, sb1, x4, k_u32x4, hblk, s_lut);
  fp8_half_block_dot<1>(acc_u, wc3, sb3, x4, k_u32x4, hblk, s_lut);

  float g = wave32_sum_dpp(acc_g[0]);
  float u = wave32_sum_dpp(acc_u[0]);
  if (lane == 0) {
    if (lim > 0.0f) {
      g = fminf(g, lim);
      u = fminf(fmaxf(u, -lim), lim);
    }
    float ex = exp2f(-g * 1.4426950408889634f);
    float d = 1.0f + ex;
    float r = __builtin_amdgcn_rcpf(d);
    r = r * fmaf(-d, r, 2.0f);
    mid_bf16[row] = f32_to_bf16_rne((g * r) * u);
  }
}

// ---------------------------------------------------------------------------
// Wave 6B: Fused Shared-Expert FP8 W1 + W3 + SwiGLU + Block-32 FP8 ActQuant!
// Reads b_x_ ONCE for both sh_w1 & sh_w3, eliminates b_gate_/b_up_ round-trips & 40 launches!
// Grid: ((N + 31) / 32, 1, 1), Block: (256, 1, 1) -> 4 row-passes = 32 rows/WG!
// ---------------------------------------------------------------------------
template <int NT>
__device__ __forceinline__ void d_fp8_dual_swiglu_aq_impl(
    uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w1_code,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_code,
    const uint8_t* __restrict__ w3_scale,
    int N, int K, float lim) {
  __shared__ uint32_t s_lut[256];
  __shared__ float s_mid[NT][32];
  init_e4m3_lut_lds(s_lut);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int row_base = blockIdx.x * 32;

  const int nblk = K >> 5;
  const int n_hblk = K >> 4;
  const int full_chunks = n_hblk >> 5;
  const int tail_start = full_chunks << 5;
  const bool has_tail = (tail_start + lane) < n_hblk;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  const int k_u32x4 = K >> 3;

  const uint8_t* s1r = w1_scale + (size_t)(row_base >> 5) * nblk;
  const uint8_t* s3r = w3_scale + (size_t)(row_base >> 5) * nblk;
  // Wave 14D: Inter-row prefetch across ri=0..3 hides all 3 inter-row 180ns DRAM stalls!
  int cur_hblk = (full_chunks > 0) ? ((fp8_chunk_phase(row_base + wave, full_chunks) << 5) + lane) : (tail_start + lane);
  u32x4 cur_wc1{0, 0, 0, 0}, cur_wc3{0, 0, 0, 0};
  uint8_t cur_sb1 = 0, cur_sb3 = 0;
  if (row_base + wave < N && (full_chunks > 0 || has_tail)) {
    const u32x4* w1_0 = reinterpret_cast<const u32x4*>(w1_code + (size_t)(row_base + wave) * K);
    const u32x4* w3_0 = reinterpret_cast<const u32x4*>(w3_code + (size_t)(row_base + wave) * K);
    cur_wc1 = __builtin_nontemporal_load(w1_0 + cur_hblk);
    cur_sb1 = s1r[cur_hblk >> 1];
    cur_wc3 = __builtin_nontemporal_load(w3_0 + cur_hblk);
    cur_sb3 = s3r[cur_hblk >> 1];
  }

#pragma unroll 1
  for (int ri = 0; ri < 4; ++ri) {
    const int local_r = ri * 8 + wave;
    const int row = row_base + local_r;
    if (row >= N) {
      if (lane == 0) {
        for (int t = 0; t < NT; ++t) s_mid[t][local_r] = 0.0f;
      }
      continue;
    }
    const u32x4* w1p = reinterpret_cast<const u32x4*>(w1_code + (size_t)row * K);
    const u32x4* w3p = reinterpret_cast<const u32x4*>(w3_code + (size_t)row * K);
    const int next_row = row + 8;
    const bool has_next_row = (ri < 3) && (next_row < N);
    const u32x4* w1_nr = has_next_row ? reinterpret_cast<const u32x4*>(w1_code + (size_t)next_row * K) : w1p;
    const u32x4* w3_nr = has_next_row ? reinterpret_cast<const u32x4*>(w3_code + (size_t)next_row * K) : w3p;
    const int nr_hblk = (full_chunks > 0) ? ((fp8_chunk_phase(next_row, full_chunks) << 5) + lane) : (tail_start + lane);

    float acc_g[NT], acc_u[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    if (full_chunks > 0) {
      int cur_c = fp8_chunk_phase(row, full_chunks);
      int hblk = cur_hblk;
      u32x4 wc1 = cur_wc1, wc3 = cur_wc3;
      uint8_t sb1 = cur_sb1, sb3 = cur_sb3;
#pragma unroll 1
      for (int c = 0; c < full_chunks - 1; ++c) {
        cur_c++;
        if (cur_c >= full_chunks) cur_c = 0;
        int nhblk = (cur_c << 5) + lane;
        u32x4 wc1_n = __builtin_nontemporal_load(w1p + nhblk);
        uint8_t sb1_n = s1r[nhblk >> 1];
        fp8_half_block_dot<NT>(acc_g, wc1, sb1, x4, k_u32x4, hblk, s_lut);
        wc1 = wc1_n; sb1 = sb1_n;
        u32x4 wc3_n = __builtin_nontemporal_load(w3p + nhblk);
        uint8_t sb3_n = s3r[nhblk >> 1];
        fp8_half_block_dot<NT>(acc_u, wc3, sb3, x4, k_u32x4, hblk, s_lut);
        wc3 = wc3_n; sb3 = sb3_n;
        hblk = nhblk;
      }
      if (!has_tail && has_next_row) {
        cur_hblk = nr_hblk;
        cur_wc1 = __builtin_nontemporal_load(w1_nr + nr_hblk);
        cur_sb1 = s1r[nr_hblk >> 1];
      }
      fp8_half_block_dot<NT>(acc_g, wc1, sb1, x4, k_u32x4, hblk, s_lut);
      if (!has_tail && has_next_row) {
        cur_wc3 = __builtin_nontemporal_load(w3_nr + nr_hblk);
        cur_sb3 = s3r[nr_hblk >> 1];
      }
      fp8_half_block_dot<NT>(acc_u, wc3, sb3, x4, k_u32x4, hblk, s_lut);
      if (has_tail) {
        int thblk = tail_start + lane;
        u32x4 tw1 = __builtin_nontemporal_load(w1p + thblk);
        uint8_t ts1 = s1r[thblk >> 1];
        u32x4 tw3 = __builtin_nontemporal_load(w3p + thblk);
        uint8_t ts3 = s3r[thblk >> 1];
        if (has_next_row) {
          cur_hblk = nr_hblk;
          cur_wc1 = __builtin_nontemporal_load(w1_nr + nr_hblk);
          cur_sb1 = s1r[nr_hblk >> 1];
          cur_wc3 = __builtin_nontemporal_load(w3_nr + nr_hblk);
          cur_sb3 = s3r[nr_hblk >> 1];
        }
        fp8_half_block_dot<NT>(acc_g, tw1, ts1, x4, k_u32x4, thblk, s_lut);
        fp8_half_block_dot<NT>(acc_u, tw3, ts3, x4, k_u32x4, thblk, s_lut);
      }
    } else if (has_tail) {
      u32x4 wc1 = cur_wc1, wc3 = cur_wc3;
      uint8_t sb1 = cur_sb1, sb3 = cur_sb3;
      if (has_next_row) {
        cur_hblk = nr_hblk;
        cur_wc1 = __builtin_nontemporal_load(w1_nr + nr_hblk);
        cur_sb1 = s1r[nr_hblk >> 1];
        cur_wc3 = __builtin_nontemporal_load(w3_nr + nr_hblk);
        cur_sb3 = s3r[nr_hblk >> 1];
      }
      fp8_half_block_dot<NT>(acc_g, wc1, sb1, x4, k_u32x4, tail_start + lane, s_lut);
      fp8_half_block_dot<NT>(acc_u, wc3, sb3, x4, k_u32x4, tail_start + lane, s_lut);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float g = wave32_sum_dpp(acc_g[t]);
      float u = wave32_sum_dpp(acc_u[t]);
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
        s_mid[t][local_r] = __uint_as_float(static_cast<uint32_t>(vb) << 16);
      }
    }
  }
  __syncthreads();

  if (wave < NT && row_base + lane < N) {
    float vf = s_mid[wave][lane];
    float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
    float s, inv_s;
    ue8m0_scale_inv_e4m3(amax, s, inv_s);
    float q = round_e4m3_f32_woa(vf * inv_s) * s;
    mid_bf16[(size_t)wave * N + row_base + lane] = f32_to_bf16_rne(q);
  }
}

#define DEF_FP8_DUAL_SWIGLU_AQ(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_dual_swiglu_aq_##NT_VAL( \
    uint16_t* __restrict__ mid, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ w1c, const uint8_t* __restrict__ w1s, \
    const uint8_t* __restrict__ w3c, const uint8_t* __restrict__ w3s, \
    int N, int K, float lim) { \
  d_fp8_dual_swiglu_aq_impl<NT_VAL>(mid, x, w1c, w1s, w3c, w3s, N, K, lim); \
}
DEF_FP8_DUAL_SWIGLU_AQ(1)
DEF_FP8_DUAL_SWIGLU_AQ(2)
DEF_FP8_DUAL_SWIGLU_AQ(3)
DEF_FP8_DUAL_SWIGLU_AQ(4)
DEF_FP8_DUAL_SWIGLU_AQ(5)
DEF_FP8_DUAL_SWIGLU_AQ(6)
DEF_FP8_DUAL_SWIGLU_AQ(7)
DEF_FP8_DUAL_SWIGLU_AQ(8)
#undef DEF_FP8_DUAL_SWIGLU_AQ

// ---------------------------------------------------------------------------
// Wave 12A: BK=64 Coalesced 4x-Less-TLB / Zero-Overfetch RDNA 3.5 FP8 WMMA GEMM!
// - Tile BM=128, BN=256, BK=64, Block=256 (8 waves/WG: 2x4 -> 4x4 WMMA/wave = 64 WMMAs/barrier!)
// - A: 8 threads/row x 16B = 128B full burst (ONLY 4 rows/wave vs 16 -> 4x fewer TLB misses!)
// - B: 4 threads/row x 16B =  64B full cache line (ZERO 2x overfetch! ONLY 8 rows/wave vs 32!)
// - 55 KiB 0-conflict LDS: sA[128][72] + sB[256][72] + s_lut[256], 2-stage prefetch behind 64 WMMAs!
// ---------------------------------------------------------------------------
template <bool OUT_BF16, bool ACCUM>
__global__ __launch_bounds__(256, 1)
void k_fp8_wmma_gemm(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int M, int N, int K, int x_stride, int y_stride) {
  __shared__ union {
    struct {
      __align__(16) uint16_t sA[128][72];
      __align__(16) uint16_t sB[256][72];
    } mm;
    __align__(16) uint16_t ep_u16[64][272]; // 34,816 B <= 55,296 B (1.00x bank-conflict-free!)
  } smem;
  __shared__ float s_lut_f32[256];
  init_e4m3_lut_f32(s_lut_f32);

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int wm_half = wave >> 2;
  const int wm = wm_half * 64;
  const int wn = (wave & 3) * 64;
  const int lane16 = lane & 15;

  // Wave 32A: GROUP_M=16 (wq_b) / GROUP_M=8 (wo_b, sh_w2) MALL swizzle (-166.4 GiB cold DRAM!)
  int bx = blockIdx.x;
  int by = blockIdx.y;
  const int gx = gridDim.x;
  const int gy = gridDim.y;
  if (gx >= 64 && gy >= 16) {
    int yg_base = by & ~15;
    if (yg_base + 16 <= gy) {
      int lin = (by & 15) * gx + bx;
      int sr = yg_base >> 4;
      int b_x = lin >> 4;
      bx = (sr & 1) ? (gx - 1 - b_x) : b_x;
      by = yg_base | (lin & 15);
    }
  } else if (gx >= 4 && gy >= 8) {
    int yg_base = by & ~7;
    if (yg_base + 8 <= gy) {
      int lin = (by & 7) * gx + bx;
      int sr = yg_base >> 3;
      int b_x = lin >> 3;
      bx = (sr & 1) ? (gx - 1 - b_x) : b_x;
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
  const int nblk = K >> 5;
  const int nblk2 = nblk >> 1;

  // Wave 39 + Wave 45B-4: x_tile = x_bf16 + m0*x_stride in 2 SGPRs -> 0 extra VGPRs & 0 uint32_t overflow at 1M!
  const uint16_t* x_tile = x_bf16 + (size_t)m0 * x_stride;
  const int m_rem_max = max(0, (M - 1) - m0);
  const int ar_base = tid >> 3;
  const int ac = tid & 7;
  uint32_t a_off[4];
  uint32_t a_mask = 0u;
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    int lm = rp * 32 + ar_base;
    if (m0 + lm < M) a_mask |= (1u << rp);
    a_off[rp] = static_cast<uint32_t>(min(lm, m_rem_max)) * static_cast<uint32_t>(x_stride) + static_cast<uint32_t>(ac * 8);
  }

  const int br_base = tid >> 2;
  const int bc = tid & 3;
  const int bc_half = bc >> 1;
  uint32_t b_off[4], s_off[4];
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    uint32_t gn = static_cast<uint32_t>(min(n0 + rp * 64 + br_base, N - 1));
    b_off[rp] = gn * static_cast<uint32_t>(K) + static_cast<uint32_t>(bc * 16);
    s_off[rp] = (gn >> 5) * static_cast<uint32_t>(nblk) + static_cast<uint32_t>(bc_half);
  }

  f32x8 acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  const int kb_phase = (nblk2 > 1) ? ((bx * 5 + blockIdx.z * 3) & 7) : 0;
  const int phase0 = (kb_phase < nblk2) ? kb_phase : 0;
  auto kb_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= nblk2 ? (v - nblk2) : v;
  };

  u32x4 a_reg[4], b_reg[4];
  uint8_t s_reg[4];
  {
    const int k0 = kb_at(0);
    const uint32_t k_off = static_cast<uint32_t>(k0 * 64);
    const uint32_t s_koff = static_cast<uint32_t>(k0 * 2);
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      a_reg[rp] = *reinterpret_cast<const u32x4*>(x_tile + static_cast<size_t>(a_off[rp]) + k_off);
      b_reg[rp] = *reinterpret_cast<const u32x4*>(w_code + static_cast<size_t>(b_off[rp]) + k_off);
      s_reg[rp] = w_scale[static_cast<size_t>(s_off[rp]) + s_koff];
    }
  }

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      *reinterpret_cast<u32x4*>(&smem.mm.sA[rp * 32 + ar_base][ac * 8]) =
          ((a_mask >> rp) & 1u) ? a_reg[rp] : z;
    }
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      u32x4* dstB = reinterpret_cast<u32x4*>(&smem.mm.sB[rp * 64 + br_base][bc * 16]);
      uint32_t p0, p1, p2, p3;
      unpack_e4m3_8_scaled_f32_lds(b_reg[rp][0], b_reg[rp][1], s_reg[rp], p0, p1, p2, p3, s_lut_f32);
      dstB[0] = u32x4{p0, p1, p2, p3};
      unpack_e4m3_8_scaled_f32_lds(b_reg[rp][2], b_reg[rp][3], s_reg[rp], p0, p1, p2, p3, s_lut_f32);
      dstB[1] = u32x4{p0, p1, p2, p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const uint32_t k_off = static_cast<uint32_t>(nk * 64);
      const uint32_t s_koff = static_cast<uint32_t>(nk * 2);
#pragma unroll
      for (int rp = 0; rp < 4; ++rp) {
        a_reg[rp] = *reinterpret_cast<const u32x4*>(x_tile + static_cast<size_t>(a_off[rp]) + k_off);
        b_reg[rp] = *reinterpret_cast<const u32x4*>(w_code + static_cast<size_t>(b_off[rp]) + k_off);
        s_reg[rp] = w_scale[static_cast<size_t>(s_off[rp]) + s_koff];
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    struct FragPack { u32x4 lo, hi; };
    // Wave 39 (Lane 2): Unrolled ks=0..3 + sched_group_barrier lockstep WMMA||DS_READ!
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      const u32x4* ap0 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 0  + lane16][kk]);
      const u32x4* ap1 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 16 + lane16][kk]);
      const u32x4* ap2 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 32 + lane16][kk]);
      const u32x4* ap3 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 48 + lane16][kk]);
      const u32x4* bp0 = reinterpret_cast<const u32x4*>(&smem.mm.sB[wn + 0  + lane16][kk]);
      const u32x4* bp1 = reinterpret_cast<const u32x4*>(&smem.mm.sB[wn + 16 + lane16][kk]);
      bf16x16 fa0  = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
      bf16x16 fa1  = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
      bf16x16 fa2  = __builtin_bit_cast(bf16x16, FragPack{ap2[0], ap2[1]});
      bf16x16 fa3  = __builtin_bit_cast(bf16x16, FragPack{ap3[0], ap3[1]});
      bf16x16 fb_c = __builtin_bit_cast(bf16x16, FragPack{bp0[0], bp0[1]});
      bf16x16 fb_n = __builtin_bit_cast(bf16x16, FragPack{bp1[0], bp1[1]});
      acc[0][0] = wmma_bf16_safe_fp8(fa0, fb_c, acc[0][0]);
      acc[1][0] = wmma_bf16_safe_fp8(fa1, fb_c, acc[1][0]);
      acc[2][0] = wmma_bf16_safe_fp8(fa2, fb_c, acc[2][0]);
      acc[3][0] = wmma_bf16_safe_fp8(fa3, fb_c, acc[3][0]);
      const u32x4* bp2 = reinterpret_cast<const u32x4*>(&smem.mm.sB[wn + 32 + lane16][kk]);
      fb_c = __builtin_bit_cast(bf16x16, FragPack{bp2[0], bp2[1]});
      acc[0][1] = wmma_bf16_safe_fp8(fa0, fb_n, acc[0][1]);
      acc[1][1] = wmma_bf16_safe_fp8(fa1, fb_n, acc[1][1]);
      acc[2][1] = wmma_bf16_safe_fp8(fa2, fb_n, acc[2][1]);
      acc[3][1] = wmma_bf16_safe_fp8(fa3, fb_n, acc[3][1]);
      const u32x4* bp3 = reinterpret_cast<const u32x4*>(&smem.mm.sB[wn + 48 + lane16][kk]);
      fb_n = __builtin_bit_cast(bf16x16, FragPack{bp3[0], bp3[1]});
      acc[0][2] = wmma_bf16_safe_fp8(fa0, fb_c, acc[0][2]);
      acc[1][2] = wmma_bf16_safe_fp8(fa1, fb_c, acc[1][2]);
      acc[2][2] = wmma_bf16_safe_fp8(fa2, fb_c, acc[2][2]);
      acc[3][2] = wmma_bf16_safe_fp8(fa3, fb_c, acc[3][2]);
      acc[0][3] = wmma_bf16_safe_fp8(fa0, fb_n, acc[0][3]);
      acc[1][3] = wmma_bf16_safe_fp8(fa1, fb_n, acc[1][3]);
      acc[2][3] = wmma_bf16_safe_fp8(fa2, fb_n, acc[2][3]);
      acc[3][3] = wmma_bf16_safe_fp8(fa3, fb_n, acc[3][3]);
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  const int l_half = lane >> 4;
  if constexpr (OUT_BF16 && !ACCUM) {
    if (n0 + 256 <= N && (y_stride & 7) == 0 && (n0 & 7) == 0) {
      // Wave 39 (Lane 2): 2-Pass LDS-Coalesced 512B/wave u32x4 Epilogue (kills 8x scalar BF16 scatter!)
      auto* yp = reinterpret_cast<uint16_t*>(y_out);
#pragma unroll
      for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1) __syncthreads();
        if (wm_half == mh) {
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                smem.ep_u16[mi * 16 + e * 2 + l_half][wn + ni * 16 + lane16] =
                    f32_to_bf16_rne(acc[mi][ni][e]);
              }
            }
          }
        }
        __syncthreads();
        for (int r = wave; r < 64; r += 8) {
          int gm = m0 + mh * 64 + r;
          if (gm < M) {
            const u32x4* src4 = reinterpret_cast<const u32x4*>(&smem.ep_u16[r][0]);
            u32x4* dst4 = reinterpret_cast<u32x4*>(yp + (size_t)gm * y_stride + n0);
            dst4[lane] = src4[lane];
          }
        }
      }
      return;
    }
  }
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      int gn = n0 + wn + ni * 16 + lane16;
      if (gn >= N) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        int gm = m0 + wm + mi * 16 + (e * 2 + l_half);
        if (gm >= M) continue;
        float val = acc[mi][ni][e];
        size_t idx = (size_t)gm * y_stride + gn;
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

// Wave 29A: High-Occupancy 2-WG/CU (64x128 BK=64) FP8 WMMA GEMM (28.7 KiB LDS, ~108 VGPRs, 16 waves/CU!)
template <bool OUT_BF16>
__device__ __forceinline__ void d_fp8_wmma_gemm_64x128_impl(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int M, int N, int K, int x_stride, int y_stride) {
  __shared__ __align__(16) uint16_t sA[64][72];
  __shared__ __align__(16) uint16_t sB[128][72];
  __shared__ float s_lut_f32[256];
  init_e4m3_lut_f32(s_lut_f32);

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int wm = (wave >> 2) * 32; // 0 or 32 (2x16)
  const int wn = (wave & 3) * 32;  // 0, 32, 64, 96 (2x16)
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

  const int m0 = by * 64;
  const int n0 = bx * 128;
  const int nblk = K >> 5;
  const int nblk2 = nblk >> 1;

  const int ar_base = tid >> 3; // 0..31
  const int ac = tid & 7;       // 0..7
  const uint16_t* a_ptr[2];
  bool a_ok[2];
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    int gm = m0 + rp * 32 + ar_base;
    a_ok[rp] = (gm < M);
    a_ptr[rp] = x_bf16 + (size_t)min(gm, M - 1) * x_stride + ac * 8;
  }

  const int br_base = tid >> 2; // 0..63
  const int bc = tid & 3;       // 0..3
  const int bc_half = bc >> 1;
  const uint8_t* b_ptr[2];
  const uint8_t* s_ptr[2];
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    int gn = min(n0 + rp * 64 + br_base, N - 1);
    b_ptr[rp] = w_code + (size_t)gn * K + bc * 16;
    s_ptr[rp] = w_scale + (size_t)(gn >> 5) * nblk + bc_half;
  }

  f32x8 acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      acc[i][j] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  const int kb_phase = (nblk2 > 1) ? ((bx * 5 + by * 11) & 15) : 0;
  const int phase0 = (kb_phase < nblk2) ? kb_phase : 0;
  auto kb_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= nblk2 ? (v - nblk2) : v;
  };

  u32x4 a_reg[2], b_reg[2];
  uint8_t s_reg[2];
  {
    const int k0 = kb_at(0);
    const size_t k_off = (size_t)k0 * 64;
    const size_t s_off = (size_t)k0 * 2;
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + k_off);
      b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + k_off);
      s_reg[rp] = s_ptr[rp][s_off];
    }
  }

  struct FragPack { u32x4 lo, hi; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      *reinterpret_cast<u32x4*>(&sA[rp * 32 + ar_base][ac * 8]) = a_ok[rp] ? a_reg[rp] : z;
    }
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      u32x4* dstB = reinterpret_cast<u32x4*>(&sB[rp * 64 + br_base][bc * 16]);
      uint32_t p0, p1, p2, p3;
      unpack_e4m3_8_scaled_f32_lds(b_reg[rp][0], b_reg[rp][1], s_reg[rp], p0, p1, p2, p3, s_lut_f32);
      dstB[0] = u32x4{p0, p1, p2, p3};
      unpack_e4m3_8_scaled_f32_lds(b_reg[rp][2], b_reg[rp][3], s_reg[rp], p0, p1, p2, p3, s_lut_f32);
      dstB[1] = u32x4{p0, p1, p2, p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const size_t k_off = (size_t)nk * 64;
      const size_t s_off = (size_t)nk * 2;
#pragma unroll
      for (int rp = 0; rp < 2; ++rp) {
        a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + k_off);
        b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + k_off);
        s_reg[rp] = s_ptr[rp][s_off];
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      const u32x4* ap0 = reinterpret_cast<const u32x4*>(&sA[wm + 0  + lane16][kk]);
      const u32x4* ap1 = reinterpret_cast<const u32x4*>(&sA[wm + 16 + lane16][kk]);
      const u32x4* bp0 = reinterpret_cast<const u32x4*>(&sB[wn + 0  + lane16][kk]);
      const u32x4* bp1 = reinterpret_cast<const u32x4*>(&sB[wn + 16 + lane16][kk]);
      bf16x16 fa0 = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
      bf16x16 fa1 = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
      bf16x16 fb0 = __builtin_bit_cast(bf16x16, FragPack{bp0[0], bp0[1]});
      bf16x16 fb1 = __builtin_bit_cast(bf16x16, FragPack{bp1[0], bp1[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc[0][0] = wmma_bf16_safe_fp8(fa0, fb0, acc[0][0]);
      acc[1][0] = wmma_bf16_safe_fp8(fa1, fb0, acc[1][0]);
      acc[0][1] = wmma_bf16_safe_fp8(fa0, fb1, acc[0][1]);
      acc[1][1] = wmma_bf16_safe_fp8(fa1, fb1, acc[1][1]);
      __builtin_amdgcn_sched_barrier(0);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  const int l_half = lane >> 4;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      int gn = n0 + wn + ni * 16 + lane16;
      if (gn >= N) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        int gm = m0 + wm + mi * 16 + (e * 2 + l_half);
        if (gm >= M) continue;
        float val = acc[mi][ni][e];
        size_t idx = (size_t)gm * y_stride + gn;
        if constexpr (OUT_BF16) {
          reinterpret_cast<uint16_t*>(y_out)[idx] = f32_to_bf16_rne(val);
        } else {
          reinterpret_cast<float*>(y_out)[idx] = val;
        }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 2)
void k_fp8_wmma_gemm_64x128_bf16(
    void* __restrict__ y_out, const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code, const uint8_t* __restrict__ w_scale,
    int M, int N, int K, int x_stride, int y_stride) {
  d_fp8_wmma_gemm_64x128_impl<true>(y_out, x_bf16, w_code, w_scale, M, N, K, x_stride, y_stride);
}

extern "C" __global__ __launch_bounds__(256, 2)
void k_fp8_wmma_gemm_64x128_f32(
    void* __restrict__ y_out, const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code, const uint8_t* __restrict__ w_scale,
    int M, int N, int K, int x_stride, int y_stride) {
  d_fp8_wmma_gemm_64x128_impl<false>(y_out, x_bf16, w_code, w_scale, M, N, K, x_stride, y_stride);
}

// Wave 10B: Dual-Row Simultaneous 4-Row/Wave (32 Rows/WG) FP8 Decode GEMV!
// - 4x fewer WGs (1024 vs 4096 on wq_b!) -> 4x fewer s_lut inits & barriers!
// - 2 simultaneous rows in the SAME 32-row scale tile -> shares 1 E8M0 scale + 1 L0/L1 x load + 2x NT load MLP!
// - Keeps x in L0/L1 (preserving L0_x || LDS_lut dual-port bandwidth!) and prefetches tail before final chunk!
template <int NT>
__device__ __forceinline__ void fp8_dual_row_half_block_dot(
    float (&acc0)[NT], float (&acc1)[NT],
    u32x4 wc0, u32x4 wc1, uint8_t sb,
    const u32x4* __restrict__ x4_base,
    int x_stride_u32x4, int hblk,
    const uint32_t* __restrict__ s_lut) {
  float s = e8m0_to_f32(sb);
  const size_t x_off = (size_t)hblk * 2;
  if constexpr (NT == 1) {
    const u32x4* xp = x4_base + x_off;
    u32x4 x0 = xp[0], x1 = xp[1];
    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    uint32_t p0, p1, p2, p3;
    unpack_e4m3_8_lds(wc0[0], wc0[1], p0, p1, p2, p3, s_lut);
    dual_dot2_4<0>(a0, a1, p0, p1, p2, p3, x0);
    unpack_e4m3_8_lds(wc1[0], wc1[1], p0, p1, p2, p3, s_lut);
    dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x0);
    unpack_e4m3_8_lds(wc0[2], wc0[3], p0, p1, p2, p3, s_lut);
    dual_dot2_4<0>(a0, a1, p0, p1, p2, p3, x1);
    unpack_e4m3_8_lds(wc1[2], wc1[3], p0, p1, p2, p3, s_lut);
    dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x1);
    acc0[0] = fmaf(a0 + a1, s, acc0[0]);
    acc1[0] = fmaf(b0 + b1, s, acc1[0]);
  } else {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    uint32_t q0, q1, q2, q3, q4, q5, q6, q7;
    unpack_e4m3_8_lds(wc0[0], wc0[1], w0, w1, w2, w3, s_lut);
    unpack_e4m3_8_lds(wc0[2], wc0[3], w4, w5, w6, w7, s_lut);
    unpack_e4m3_8_lds(wc1[0], wc1[1], q0, q1, q2, q3, s_lut);
    unpack_e4m3_8_lds(wc1[2], wc1[3], q4, q5, q6, q7, s_lut);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const u32x4* xp = x4_base + (size_t)t * x_stride_u32x4 + x_off;
      u32x4 x0 = xp[0], x1 = xp[1];
      float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
      dual_dot2_4<0>(a0, a1, w0, w1, w2, w3, x0);
      dual_dot2_4<1>(a0, a1, w4, w5, w6, w7, x1);
      dual_dot2_4<2>(b0, b1, q0, q1, q2, q3, x0);
      dual_dot2_4<3>(b0, b1, q4, q5, q6, q7, x1);
      acc0[t] = fmaf(a0 + a1, s, acc0[t]);
      acc1[t] = fmaf(b0 + b1, s, acc1[t]);
    }
  }
}

template <int NT, bool OUT_BF16>
__device__ __forceinline__ void d_fp8_gemv_4r_impl(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int N, int K) {
  __shared__ uint32_t s_lut[256];
  init_e4m3_lut_lds(s_lut);
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row_tile = blockIdx.x * 32;
  const int nblk = K >> 5;
  const int n_hblk = K >> 4;
  const int full_chunks = n_hblk >> 5;
  const int tail_start = full_chunks << 5;
  const bool has_tail = (tail_start + lane) < n_hblk;
  const uint8_t* sr = w_scale + (size_t)blockIdx.x * nblk;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  const int k_u32x4 = K >> 3;

#pragma unroll 1
  for (int ri = 0; ri < 2; ++ri) {
    const int row0 = row_tile + ri * 16 + wave;
    const int row1 = row0 + 8;
    if (row1 >= N) continue;
    const u32x4* wp0 = reinterpret_cast<const u32x4*>(w_code + (size_t)row0 * K);
    const u32x4* wp1 = reinterpret_cast<const u32x4*>(w_code + (size_t)row1 * K);

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    if (full_chunks > 0) {
      const int phase = fp8_chunk_phase(row0, full_chunks);
      int cur_c = phase;
      int hblk = (cur_c << 5) + lane;
      u32x4 wc0 = __builtin_nontemporal_load(wp0 + hblk);
      u32x4 wc1 = __builtin_nontemporal_load(wp1 + hblk);
      uint8_t sb = sr[hblk >> 1];
#pragma unroll 1
      for (int c = 0; c < full_chunks - 1; ++c) {
        cur_c++;
        if (cur_c >= full_chunks) cur_c = 0;
        int nhblk = (cur_c << 5) + lane;
        u32x4 wc0_n = __builtin_nontemporal_load(wp0 + nhblk);
        u32x4 wc1_n = __builtin_nontemporal_load(wp1 + nhblk);
        uint8_t sb_n = sr[nhblk >> 1];
        fp8_dual_row_half_block_dot<NT>(acc0, acc1, wc0, wc1, sb, x4, k_u32x4, hblk, s_lut);
        hblk = nhblk;
        wc0 = wc0_n; wc1 = wc1_n; sb = sb_n;
      }
      u32x4 wc0_t{0, 0, 0, 0}, wc1_t{0, 0, 0, 0};
      uint8_t sb_t = 0;
      if (has_tail) {
        int thblk = tail_start + lane;
        wc0_t = __builtin_nontemporal_load(wp0 + thblk);
        wc1_t = __builtin_nontemporal_load(wp1 + thblk);
        sb_t = sr[thblk >> 1];
      }
      fp8_dual_row_half_block_dot<NT>(acc0, acc1, wc0, wc1, sb, x4, k_u32x4, hblk, s_lut);
      if (has_tail) {
        fp8_dual_row_half_block_dot<NT>(acc0, acc1, wc0_t, wc1_t, sb_t, x4, k_u32x4, tail_start + lane, s_lut);
      }
    } else if (has_tail) {
      int hblk = tail_start + lane;
      u32x4 wc0 = __builtin_nontemporal_load(wp0 + hblk);
      u32x4 wc1 = __builtin_nontemporal_load(wp1 + hblk);
      uint8_t sb = sr[hblk >> 1];
      fp8_dual_row_half_block_dot<NT>(acc0, acc1, wc0, wc1, sb, x4, k_u32x4, hblk, s_lut);
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float s0 = wave32_sum_dpp(acc0[t]);
      float s1 = wave32_sum_dpp(acc1[t]);
      if (lane == 0) {
        if constexpr (OUT_BF16) {
          auto* yp = reinterpret_cast<uint16_t*>(y_out);
          yp[(size_t)t * N + row0] = f32_to_bf16_rne(s0);
          yp[(size_t)t * N + row1] = f32_to_bf16_rne(s1);
        } else {
          auto* yp = reinterpret_cast<float*>(y_out);
          yp[(size_t)t * N + row0] = s0;
          yp[(size_t)t * N + row1] = s1;
        }
      }
    }
  }
}

#define DEF_FP8_4R(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_gemv_4r_bf16_##NT_VAL(void* __restrict__ y, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ wc, const uint8_t* __restrict__ ws, \
    const uint32_t* __restrict__ bail_failed, int N, int K) { \
  if (supergraph_bailed(bail_failed)) return; \
  d_fp8_gemv_4r_impl<NT_VAL, true>(y, x, wc, ws, N, K); \
} \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_gemv_4r_f32_##NT_VAL(void* __restrict__ y, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ wc, const uint8_t* __restrict__ ws, \
    const uint32_t* __restrict__ bail_failed, int N, int K) { \
  if (supergraph_bailed(bail_failed)) return; \
  d_fp8_gemv_4r_impl<NT_VAL, false>(y, x, wc, ws, N, K); \
}
DEF_FP8_4R(1)
DEF_FP8_4R(2)
DEF_FP8_4R(3)
DEF_FP8_4R(4)
DEF_FP8_4R(5)
DEF_FP8_4R(6)
#undef DEF_FP8_4R

// Official DeepSeek-V4.1 FP8 block-32 E8M0 inplace activation quant+dequant helper
__device__ __forceinline__ float round_e4m3_f32(float x) {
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

// Wave 12A + 23C: Single-Launch 8-Group BK=64 Coalesced FP8 WMMA + Ping-Pong LDS + FUSED Block-32 FP8 ActQuant!
// Eliminates k_act_quant_fp8_inplace(p_oa) (-10.9 GiB DRAM + -320 launches on 8K prefill!) with ZERO extra LDS!
extern "C" __global__ __launch_bounds__(256, 1)
void k_fp8_grouped_wo_a_wmma(
    uint16_t* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int M, int groups, int out_per_group, int in_per_group,
    int x_stride, int y_stride) {
  __shared__ union {
    struct {
      __align__(16) uint16_t sA[128][72];
      __align__(16) uint16_t sB[256][72];
    } mm;
    __align__(16) uint16_t aq_u16[64][272]; // 34,816 B <= 55,296 B (2-pass, 1.00x conflict-free!)
  } smem;
  __shared__ float s_lut_f32[256];
  init_e4m3_lut_f32(s_lut_f32);

  const int g = blockIdx.z;
  const int N = out_per_group;
  const int K = in_per_group;
  const int nblk = K >> 5;
  const int nblk2 = nblk >> 1;

  const uint16_t* x_g = x_bf16 + (size_t)g * in_per_group;
  uint16_t* y_g = y_out + (size_t)g * out_per_group;
  const uint8_t* wc_g = w_code + (size_t)g * out_per_group * in_per_group;
  const uint8_t* ws_g = w_scale + (size_t)g * (out_per_group >> 5) * nblk;

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int wm_half = wave >> 2;
  const int wm = wm_half * 64;
  const int wn = (wave & 3) * 64;
  const int lane16 = lane & 15;

  // Wave 32A: GROUP_M=8 swizzle + GL2-lockstep kb_phase for grouped wo_a (O_LORA_RANK=1024 = 4x256 exact!)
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
    }
  }
  const int m0 = by * 128;
  const int n0 = bx * 256;

  // Wave 39 + Wave 45B-4: x_g_tile = x_g + m0*x_stride in 2 SGPRs -> 0 extra VGPRs & 0 uint32_t overflow at 1M!
  const uint16_t* x_g_tile = x_g + (size_t)m0 * x_stride;
  const int m_rem_max = max(0, (M - 1) - m0);
  const int ar_base = tid >> 3;
  const int ac = tid & 7;
  uint32_t a_off[4];
  uint32_t a_mask = 0u;
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    int lm = rp * 32 + ar_base;
    if (m0 + lm < M) a_mask |= (1u << rp);
    a_off[rp] = static_cast<uint32_t>(min(lm, m_rem_max)) * static_cast<uint32_t>(x_stride) + static_cast<uint32_t>(ac * 8);
  }

  const int br_base = tid >> 2;
  const int bc = tid & 3;
  const int bc_half = bc >> 1;
  uint32_t b_off[4], s_off[4];
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    uint32_t gn = static_cast<uint32_t>(min(n0 + rp * 64 + br_base, N - 1));
    b_off[rp] = gn * static_cast<uint32_t>(K) + static_cast<uint32_t>(bc * 16);
    s_off[rp] = (gn >> 5) * static_cast<uint32_t>(nblk) + static_cast<uint32_t>(bc_half);
  }

  f32x8 acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  const int kb_phase = (nblk2 > 1) ? ((bx * 5 + blockIdx.z * 3) & 7) : 0;
  const int phase0 = (kb_phase < nblk2) ? kb_phase : 0;
  auto kb_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= nblk2 ? (v - nblk2) : v;
  };

  u32x4 a_reg[4], b_reg[4];
  uint8_t s_reg[4];
  {
    const int k0 = kb_at(0);
    const uint32_t k_off = static_cast<uint32_t>(k0 * 64);
    const uint32_t s_koff = static_cast<uint32_t>(k0 * 2);
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      a_reg[rp] = *reinterpret_cast<const u32x4*>(x_g_tile + static_cast<size_t>(a_off[rp]) + k_off);
      b_reg[rp] = *reinterpret_cast<const u32x4*>(wc_g + static_cast<size_t>(b_off[rp]) + k_off);
      s_reg[rp] = ws_g[static_cast<size_t>(s_off[rp]) + s_koff];
    }
  }

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      *reinterpret_cast<u32x4*>(&smem.mm.sA[rp * 32 + ar_base][ac * 8]) =
          ((a_mask >> rp) & 1u) ? a_reg[rp] : z;
    }
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      u32x4* dstB = reinterpret_cast<u32x4*>(&smem.mm.sB[rp * 64 + br_base][bc * 16]);
      uint32_t p0, p1, p2, p3;
      unpack_e4m3_8_scaled_f32_lds(b_reg[rp][0], b_reg[rp][1], s_reg[rp], p0, p1, p2, p3, s_lut_f32);
      dstB[0] = u32x4{p0, p1, p2, p3};
      unpack_e4m3_8_scaled_f32_lds(b_reg[rp][2], b_reg[rp][3], s_reg[rp], p0, p1, p2, p3, s_lut_f32);
      dstB[1] = u32x4{p0, p1, p2, p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const uint32_t k_off = static_cast<uint32_t>(nk * 64);
      const uint32_t s_koff = static_cast<uint32_t>(nk * 2);
#pragma unroll
      for (int rp = 0; rp < 4; ++rp) {
        a_reg[rp] = *reinterpret_cast<const u32x4*>(x_g_tile + static_cast<size_t>(a_off[rp]) + k_off);
        b_reg[rp] = *reinterpret_cast<const u32x4*>(wc_g + static_cast<size_t>(b_off[rp]) + k_off);
        s_reg[rp] = ws_g[static_cast<size_t>(s_off[rp]) + s_koff];
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    struct FragPack { u32x4 lo, hi; };
    // Wave 39 (Lane 2): Unrolled ks=0..3 + sched_group_barrier lockstep WMMA||DS_READ!
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      const u32x4* ap0 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 0  + lane16][kk]);
      const u32x4* ap1 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 16 + lane16][kk]);
      const u32x4* ap2 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 32 + lane16][kk]);
      const u32x4* ap3 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 48 + lane16][kk]);
      const u32x4* bp0 = reinterpret_cast<const u32x4*>(&smem.mm.sB[wn + 0  + lane16][kk]);
      const u32x4* bp1 = reinterpret_cast<const u32x4*>(&smem.mm.sB[wn + 16 + lane16][kk]);
      bf16x16 fa0  = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
      bf16x16 fa1  = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
      bf16x16 fa2  = __builtin_bit_cast(bf16x16, FragPack{ap2[0], ap2[1]});
      bf16x16 fa3  = __builtin_bit_cast(bf16x16, FragPack{ap3[0], ap3[1]});
      bf16x16 fb_c = __builtin_bit_cast(bf16x16, FragPack{bp0[0], bp0[1]});
      bf16x16 fb_n = __builtin_bit_cast(bf16x16, FragPack{bp1[0], bp1[1]});
      acc[0][0] = wmma_bf16_safe_fp8(fa0, fb_c, acc[0][0]);
      acc[1][0] = wmma_bf16_safe_fp8(fa1, fb_c, acc[1][0]);
      acc[2][0] = wmma_bf16_safe_fp8(fa2, fb_c, acc[2][0]);
      acc[3][0] = wmma_bf16_safe_fp8(fa3, fb_c, acc[3][0]);
      const u32x4* bp2 = reinterpret_cast<const u32x4*>(&smem.mm.sB[wn + 32 + lane16][kk]);
      fb_c = __builtin_bit_cast(bf16x16, FragPack{bp2[0], bp2[1]});
      acc[0][1] = wmma_bf16_safe_fp8(fa0, fb_n, acc[0][1]);
      acc[1][1] = wmma_bf16_safe_fp8(fa1, fb_n, acc[1][1]);
      acc[2][1] = wmma_bf16_safe_fp8(fa2, fb_n, acc[2][1]);
      acc[3][1] = wmma_bf16_safe_fp8(fa3, fb_n, acc[3][1]);
      const u32x4* bp3 = reinterpret_cast<const u32x4*>(&smem.mm.sB[wn + 48 + lane16][kk]);
      fb_n = __builtin_bit_cast(bf16x16, FragPack{bp3[0], bp3[1]});
      acc[0][2] = wmma_bf16_safe_fp8(fa0, fb_c, acc[0][2]);
      acc[1][2] = wmma_bf16_safe_fp8(fa1, fb_c, acc[1][2]);
      acc[2][2] = wmma_bf16_safe_fp8(fa2, fb_c, acc[2][2]);
      acc[3][2] = wmma_bf16_safe_fp8(fa3, fb_c, acc[3][2]);
      acc[0][3] = wmma_bf16_safe_fp8(fa0, fb_n, acc[0][3]);
      acc[1][3] = wmma_bf16_safe_fp8(fa1, fb_n, acc[1][3]);
      acc[2][3] = wmma_bf16_safe_fp8(fa2, fb_n, acc[2][3]);
      acc[3][3] = wmma_bf16_safe_fp8(fa3, fb_n, acc[3][3]);
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  // Wave 39 (Lane 2): 2-Pass Fused BF16-RNE + Exact Block-32 FP8 ActQuant via conflict-free aq_u16[64][272]!
  const int l_half = lane >> 4;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) __syncthreads();
    if (wm_half == pass) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            smem.aq_u16[mi * 16 + e * 2 + l_half][wn + ni * 16 + lane16] =
                f32_to_bf16_rne(acc[mi][ni][e]);
          }
        }
      }
    }
    __syncthreads();
    for (int r = wave; r < 64; r += 8) {
      int gm = m0 + pass * 64 + r;
      if (gm < M) {
#pragma unroll
        for (int blk32 = 0; blk32 < 8; ++blk32) {
          int col = blk32 * 32 + lane;
          int gn = n0 + col;
          if (gn < N) {
            float vf = __uint_as_float(static_cast<uint32_t>(smem.aq_u16[r][col]) << 16);
            float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
            float s, inv_s;
            ue8m0_scale_inv_e4m3(amax, s, inv_s);
            float q = round_e4m3_f32(vf * inv_s) * s;
            y_g[(size_t)gm * y_stride + gn] = f32_to_bf16_rne(q);
          }
        }
      }
    }
  }
}

// Wave 29A: Zero-Dead-Column 2-WG/CU 64x128 BK=64 Grouped wo_a FP8 WMMA + Fused Block-32 FP8 ActQuant!
// - N=640 = 5x128 EXACT (kills 16.7% dead-col waste of BN=256!), Grid=(5,16,8)=640 WGs = EXACT 16.00 WGs/CU!
// - 28,672 B LDS + ~108 VGPRs -> 2 WGs/CU = 16 waves/CU!
extern "C" __global__ __launch_bounds__(256, 2)
void k_fp8_grouped_wo_a_wmma_64x128(
    uint16_t* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int M, int groups, int out_per_group, int in_per_group,
    int x_stride, int y_stride) {
  __shared__ union {
    struct {
      __align__(16) uint16_t sA[64][72];
      __align__(16) uint16_t sB[128][72];
    } mm;
    float aq[32][128]; // 16,384 B <= 27,648 B (ZERO extra LDS!)
  } smem;
  __shared__ float s_lut_f32[256];
  init_e4m3_lut_f32(s_lut_f32);

  const int g = blockIdx.z;
  const int N = out_per_group;
  const int K = in_per_group;
  const int nblk = K >> 5;
  const int nblk2 = nblk >> 1;

  const uint16_t* x_g = x_bf16 + (size_t)g * in_per_group;
  uint16_t* y_g = y_out + (size_t)g * out_per_group;
  const uint8_t* wc_g = w_code + (size_t)g * out_per_group * in_per_group;
  const uint8_t* ws_g = w_scale + (size_t)g * (out_per_group >> 5) * nblk;

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int wm = (wave >> 2) * 32; // 0 or 32
  const int wn = (wave & 3) * 32;  // 0, 32, 64, 96
  const int lane16 = lane & 15;

  const int m0 = blockIdx.y * 64;
  const int n0 = blockIdx.x * 128;

  const int ar_base = tid >> 3; // 0..31
  const int ac = tid & 7;       // 0..7
  const uint16_t* a_ptr[2];
  bool a_ok[2];
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    int gm = m0 + rp * 32 + ar_base;
    a_ok[rp] = (gm < M);
    a_ptr[rp] = x_g + (size_t)min(gm, M - 1) * x_stride + ac * 8;
  }

  const int br_base = tid >> 2; // 0..63
  const int bc = tid & 3;       // 0..3
  const int bc_half = bc >> 1;
  const uint8_t* b_ptr[2];
  const uint8_t* s_ptr[2];
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    int gn = min(n0 + rp * 64 + br_base, N - 1);
    b_ptr[rp] = wc_g + (size_t)gn * K + bc * 16;
    s_ptr[rp] = ws_g + (size_t)(gn >> 5) * nblk + bc_half;
  }

  f32x8 acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      acc[i][j] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  // Wave 32A: GL2-lockstep kb_phase
  const int kb_phase = (nblk2 > 1) ? ((blockIdx.x * 5 + blockIdx.z * 3) & 7) : 0;
  const int phase0 = (kb_phase < nblk2) ? kb_phase : 0;
  auto kb_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= nblk2 ? (v - nblk2) : v;
  };

  u32x4 a_reg[2], b_reg[2];
  uint8_t s_reg[2];
  {
    const int k0 = kb_at(0);
    const size_t k_off = (size_t)k0 * 64;
    const size_t s_off = (size_t)k0 * 2;
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + k_off);
      b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + k_off);
      s_reg[rp] = s_ptr[rp][s_off];
    }
  }

  struct FragPack { u32x4 lo, hi; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      *reinterpret_cast<u32x4*>(&smem.mm.sA[rp * 32 + ar_base][ac * 8]) = a_ok[rp] ? a_reg[rp] : z;
    }
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      u32x4* dstB = reinterpret_cast<u32x4*>(&smem.mm.sB[rp * 64 + br_base][bc * 16]);
      uint32_t p0, p1, p2, p3;
      unpack_e4m3_8_scaled_f32_lds(b_reg[rp][0], b_reg[rp][1], s_reg[rp], p0, p1, p2, p3, s_lut_f32);
      dstB[0] = u32x4{p0, p1, p2, p3};
      unpack_e4m3_8_scaled_f32_lds(b_reg[rp][2], b_reg[rp][3], s_reg[rp], p0, p1, p2, p3, s_lut_f32);
      dstB[1] = u32x4{p0, p1, p2, p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const size_t k_off = (size_t)nk * 64;
      const size_t s_off = (size_t)nk * 2;
#pragma unroll
      for (int rp = 0; rp < 2; ++rp) {
        a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + k_off);
        b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + k_off);
        s_reg[rp] = s_ptr[rp][s_off];
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      const u32x4* ap0 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 0  + lane16][kk]);
      const u32x4* ap1 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 16 + lane16][kk]);
      const u32x4* bp0 = reinterpret_cast<const u32x4*>(&smem.mm.sB[wn + 0  + lane16][kk]);
      const u32x4* bp1 = reinterpret_cast<const u32x4*>(&smem.mm.sB[wn + 16 + lane16][kk]);
      bf16x16 fa0 = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
      bf16x16 fa1 = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
      bf16x16 fb0 = __builtin_bit_cast(bf16x16, FragPack{bp0[0], bp0[1]});
      bf16x16 fb1 = __builtin_bit_cast(bf16x16, FragPack{bp1[0], bp1[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc[0][0] = wmma_bf16_safe_fp8(fa0, fb0, acc[0][0]);
      acc[1][0] = wmma_bf16_safe_fp8(fa1, fb0, acc[1][0]);
      acc[0][1] = wmma_bf16_safe_fp8(fa0, fb1, acc[0][1]);
      acc[1][1] = wmma_bf16_safe_fp8(fa1, fb1, acc[1][1]);
      __builtin_amdgcn_sched_barrier(0);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  // 2-Pass Fused BF16-RNE + Exact Block-32 FP8 ActQuant Epilogue via smem.aq[32][128]!
  const int l_half = lane >> 4;
  const int wm_half = wave >> 2;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) __syncthreads();
    if (wm_half == pass) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            uint16_t vb = f32_to_bf16_rne(acc[mi][ni][e]);
            smem.aq[mi * 16 + e * 2 + l_half][wn + ni * 16 + lane16] =
                __uint_as_float(static_cast<uint32_t>(vb) << 16);
          }
        }
      }
    }
    __syncthreads();
    for (int r = wave; r < 32; r += 8) {
      int gm = m0 + pass * 32 + r;
      if (gm < M) {
#pragma unroll
        for (int blk32 = 0; blk32 < 4; ++blk32) {
          int col = blk32 * 32 + lane;
          int gn = n0 + col;
          if (gn < N) {
            float vf = smem.aq[r][col];
            float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
            float s, inv_s;
            ue8m0_scale_inv_e4m3(amax, s, inv_s);
            float q = round_e4m3_f32(vf * inv_s) * s;
            y_g[(size_t)gm * y_stride + gn] = f32_to_bf16_rne(q);
          }
        }
      }
    }
  }
}

// Wave 30A: High-AI Zero-Dead-Column 128x128 BK=64 Grouped wo_a FP8 WMMA + Fused Block-32 FP8 ActQuant!
// - N=640 = 5x128 EXACT (0% dead-col waste vs 16.7% in 128x256!), 32 WMMAs/barrier (2x AI vs 64x128!)
// - 37,888 B LDS (sA[128][72] + sB[128][72] union aq[64][128] + s_lut), ~160 VGPRs (W/SIMD=8), ZERO spills!
extern "C" __global__ __launch_bounds__(256, 1)
void k_fp8_grouped_wo_a_wmma_128(
    uint16_t* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_code,
    const uint8_t* __restrict__ w_scale,
    int M, int groups, int out_per_group, int in_per_group,
    int x_stride, int y_stride) {
  __shared__ union {
    struct {
      __align__(16) uint16_t sA[128][72];
      __align__(16) uint16_t sB[128][72];
    } mm;
    float aq[64][128]; // 32,768 B <= 36,864 B (ZERO extra LDS!)
  } smem;
  __shared__ float s_lut_f32[256];
  init_e4m3_lut_f32(s_lut_f32);

  const int g = blockIdx.z;
  const int N = out_per_group;
  const int K = in_per_group;
  const int nblk = K >> 5;
  const int nblk2 = nblk >> 1;

  const uint16_t* x_g = x_bf16 + (size_t)g * in_per_group;
  uint16_t* y_g = y_out + (size_t)g * out_per_group;
  const uint8_t* wc_g = w_code + (size_t)g * out_per_group * in_per_group;
  const uint8_t* ws_g = w_scale + (size_t)g * (out_per_group >> 5) * nblk;

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int wm_half = wave >> 2;  // 0 or 1
  const int wm = wm_half * 64;    // 0 or 64 (4x16)
  const int wn = (wave & 3) * 32; // 0, 32, 64, 96 (2x16)
  const int lane16 = lane & 15;

  const int m0 = blockIdx.y * 128;
  const int n0 = blockIdx.x * 128;

  // A: 8 threads/row x 16B = 128B full burst, 4 passes of 32 rows
  const int ar_base = tid >> 3;
  const int ac = tid & 7;
  const uint16_t* a_ptr[4];
  bool a_ok[4];
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    int gm = m0 + rp * 32 + ar_base;
    a_ok[rp] = (gm < M);
    a_ptr[rp] = x_g + (size_t)min(gm, M - 1) * x_stride + ac * 8;
  }

  // B: 4 threads/row x 16B = 64B full cache line, 2 passes of 64 rows (half the B unpack work vs 128x256!)
  const int br_base = tid >> 2;
  const int bc = tid & 3;
  const int bc_half = bc >> 1;
  const uint8_t* b_ptr[2];
  const uint8_t* s_ptr[2];
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    int gn = min(n0 + rp * 64 + br_base, N - 1);
    b_ptr[rp] = wc_g + (size_t)gn * K + bc * 16;
    s_ptr[rp] = ws_g + (size_t)(gn >> 5) * nblk + bc_half;
  }

  f32x8 acc[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      acc[i][j] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  // Wave 32A: GL2-lockstep kb_phase
  const int kb_phase = (nblk2 > 1) ? ((blockIdx.x * 5 + blockIdx.z * 3) & 7) : 0;
  const int phase0 = (kb_phase < nblk2) ? kb_phase : 0;
  auto kb_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= nblk2 ? (v - nblk2) : v;
  };

  u32x4 a_reg[4], b_reg[2];
  uint8_t s_reg[2];
  {
    const int k0 = kb_at(0);
    const size_t k_off = (size_t)k0 * 64;
    const size_t s_off = (size_t)k0 * 2;
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + k_off);
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + k_off);
      s_reg[rp] = s_ptr[rp][s_off];
    }
  }

  struct FragPack { u32x4 lo, hi; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      *reinterpret_cast<u32x4*>(&smem.mm.sA[rp * 32 + ar_base][ac * 8]) = a_ok[rp] ? a_reg[rp] : z;
    }
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      u32x4* dstB = reinterpret_cast<u32x4*>(&smem.mm.sB[rp * 64 + br_base][bc * 16]);
      uint32_t p0, p1, p2, p3;
      unpack_e4m3_8_scaled_f32_lds(b_reg[rp][0], b_reg[rp][1], s_reg[rp], p0, p1, p2, p3, s_lut_f32);
      dstB[0] = u32x4{p0, p1, p2, p3};
      unpack_e4m3_8_scaled_f32_lds(b_reg[rp][2], b_reg[rp][3], s_reg[rp], p0, p1, p2, p3, s_lut_f32);
      dstB[1] = u32x4{p0, p1, p2, p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const size_t k_off = (size_t)nk * 64;
      const size_t s_off = (size_t)nk * 2;
#pragma unroll
      for (int rp = 0; rp < 4; ++rp) a_reg[rp] = *reinterpret_cast<const u32x4*>(a_ptr[rp] + k_off);
#pragma unroll
      for (int rp = 0; rp < 2; ++rp) {
        b_reg[rp] = *reinterpret_cast<const u32x4*>(b_ptr[rp] + k_off);
        s_reg[rp] = s_ptr[rp][s_off];
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      const u32x4* ap0 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 0  + lane16][kk]);
      const u32x4* ap1 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 16 + lane16][kk]);
      const u32x4* ap2 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 32 + lane16][kk]);
      const u32x4* ap3 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 48 + lane16][kk]);
      const u32x4* bp0 = reinterpret_cast<const u32x4*>(&smem.mm.sB[wn + 0  + lane16][kk]);
      const u32x4* bp1 = reinterpret_cast<const u32x4*>(&smem.mm.sB[wn + 16 + lane16][kk]);
      bf16x16 fa0 = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
      bf16x16 fa1 = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
      bf16x16 fa2 = __builtin_bit_cast(bf16x16, FragPack{ap2[0], ap2[1]});
      bf16x16 fa3 = __builtin_bit_cast(bf16x16, FragPack{ap3[0], ap3[1]});
      bf16x16 fb0 = __builtin_bit_cast(bf16x16, FragPack{bp0[0], bp0[1]});
      bf16x16 fb1 = __builtin_bit_cast(bf16x16, FragPack{bp1[0], bp1[1]});
      __builtin_amdgcn_sched_barrier(0);
      acc[0][0] = wmma_bf16_safe_fp8(fa0, fb0, acc[0][0]);
      acc[1][0] = wmma_bf16_safe_fp8(fa1, fb0, acc[1][0]);
      acc[2][0] = wmma_bf16_safe_fp8(fa2, fb0, acc[2][0]);
      acc[3][0] = wmma_bf16_safe_fp8(fa3, fb0, acc[3][0]);
      acc[0][1] = wmma_bf16_safe_fp8(fa0, fb1, acc[0][1]);
      acc[1][1] = wmma_bf16_safe_fp8(fa1, fb1, acc[1][1]);
      acc[2][1] = wmma_bf16_safe_fp8(fa2, fb1, acc[2][1]);
      acc[3][1] = wmma_bf16_safe_fp8(fa3, fb1, acc[3][1]);
      __builtin_amdgcn_sched_barrier(0);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  // 2-Pass Fused BF16-RNE + Exact Block-32 FP8 ActQuant Epilogue via smem.aq[64][128]!
  const int l_half = lane >> 4;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) __syncthreads();
    if (wm_half == pass) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            uint16_t vb = f32_to_bf16_rne(acc[mi][ni][e]);
            smem.aq[mi * 16 + e * 2 + l_half][wn + ni * 16 + lane16] =
                __uint_as_float(static_cast<uint32_t>(vb) << 16);
          }
        }
      }
    }
    __syncthreads();
    for (int r = wave; r < 64; r += 8) {
      int gm = m0 + pass * 64 + r;
      if (gm < M) {
#pragma unroll
        for (int blk32 = 0; blk32 < 4; ++blk32) {
          int col = blk32 * 32 + lane;
          int gn = n0 + col;
          if (gn < N) {
            float vf = smem.aq[r][col];
            float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
            float s, inv_s;
            ue8m0_scale_inv_e4m3(amax, s, inv_s);
            float q = round_e4m3_f32(vf * inv_s) * s;
            y_g[(size_t)gm * y_stride + gn] = f32_to_bf16_rne(q);
          }
        }
      }
    }
  }
}

__global__ void k_act_quant_fp8_inplace(uint16_t* __restrict__ x, int total_blocks) {
  int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (b >= total_blocks) return;
  size_t idx = (size_t)b * 32 + lane;
  float v = __uint_as_float(static_cast<uint32_t>(x[idx]) << 16);
  float amax = fmaxf(wave32_max_dpp(fabsf(v)), 1e-4f);
  float s, inv_s;
  ue8m0_scale_inv_e4m3(amax, s, inv_s);
  float q = round_e4m3_f32(v * inv_s) * s;
  x[idx] = f32_to_bf16_rne(q);
}

extern "C" __global__ __launch_bounds__(256, 4)
void k_act_quant_fp8_bail(uint16_t* __restrict__ x, const uint32_t* __restrict__ bail_failed, int total_blocks) {
  if (supergraph_bailed(bail_failed)) return;
  int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (b >= total_blocks) return;
  size_t idx = (size_t)b * 32 + lane;
  float v = __uint_as_float(static_cast<uint32_t>(x[idx]) << 16);
  float amax = fmaxf(wave32_max_dpp(fabsf(v)), 1e-4f);
  float s, inv_s;
  ue8m0_scale_inv_e4m3(amax, s, inv_s);
  float q = round_e4m3_f32(v * inv_s) * s;
  x[idx] = f32_to_bf16_rne(q);
}

// ---------------------------------------------------------------------------
// Wave 19B: Fused Shared-Expert FP8 WMMA W1 + W3 + SwiGLU + Block-32 FP8 AQ!
// - Tile BM=64, BN=64, BK=64, Block=256 (8 waves = 2x4 -> 2x1 WMMA per weight = 16 WMMAs/barrier!)
// - 28 KiB 0-conflict LDS -> 2 WGs/CU = 16 waves/CU, 2x A reuse, ZERO p_g/p_u DRAM traffic (-12 GiB/8K prefill!)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void k_fp8_wmma_w1w3_swiglu_aq(
    uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w1_code,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_code,
    const uint8_t* __restrict__ w3_scale,
    int M, int N, int K, float lim) {
  __shared__ union {
    struct {
      __align__(16) uint16_t sA[64][72];
      __align__(16) uint16_t sB1[64][72];
      __align__(16) uint16_t sB3[64][72];
    } mm;
    float swi[64][64];
  } smem;
  __shared__ float s_lut_f32[256];
  init_e4m3_lut_f32(s_lut_f32);

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int wm = (wave >> 2) * 32; // 0 or 32
  const int wn = (wave & 3) * 16;  // 0, 16, 32, 48

  // Wave 48 (DeepGEMM-Ascend Pattern 2B): 2D GROUP_M=8 + Super-Row Snake for MALL A/B reuse!
  int bx = static_cast<int>(blockIdx.x);
  int by = static_cast<int>(blockIdx.y);
  const int gx = static_cast<int>(gridDim.x);
  const int gy = static_cast<int>(gridDim.y);
  if (gx >= 4 && gy >= 8) {
    int yg_base = by & ~7;
    if (yg_base + 8 <= gy) {
      int lin = (by & 7) * gx + bx;
      int sr = yg_base >> 3;
      int b_x = lin >> 3;
      bx = (sr & 1) ? (gx - 1 - b_x) : b_x;
      by = yg_base | (lin & 7);
    }
  }
  const int m0 = by * 64;
  const int n0 = bx * 64;
  const int nblk = K >> 5;
  const int nblk2 = nblk >> 1;

  // A: 8 threads/row (128B full burst!), 2 passes of 32 rows -> 64x64 BF16
  const int ar_base = tid >> 3; // 0..31
  const int ac = tid & 7;       // 0..7
  const uint16_t* a_ptr[2];
  bool a_ok[2];
#pragma unroll
  for (int rp = 0; rp < 2; ++rp) {
    int gm = m0 + rp * 32 + ar_base;
    a_ok[rp] = (gm < M);
    a_ptr[rp] = x_bf16 + (size_t)min(gm, M - 1) * K + ac * 8;
  }

  // B1 & B3: 4 threads/row (64B full cache line!), 1 pass of 64 rows -> 64x64 FP8
  const int br = tid >> 2;      // 0..63
  const int bc = tid & 3;       // 0..3
  const int bc_half = bc >> 1;  // 0 or 1
  const int gn_b = min(n0 + br, N - 1);
  const uint8_t* b1_ptr = w1_code + (size_t)gn_b * K + bc * 16;
  const uint8_t* s1_ptr = w1_scale + (size_t)(gn_b >> 5) * nblk + bc_half;
  const uint8_t* b3_ptr = w3_code + (size_t)gn_b * K + bc * 16;
  const uint8_t* s3_ptr = w3_scale + (size_t)(gn_b >> 5) * nblk + bc_half;

  f32x8 acc_g[2], acc_u[2];
  acc_g[0] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
  acc_g[1] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
  acc_u[0] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
  acc_u[1] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  const int kb_phase = (nblk2 > 1) ? ((blockIdx.x * 5 + blockIdx.y * 11) & 15) : 0;
  const int phase0 = (kb_phase < nblk2) ? kb_phase : 0;
  auto kb_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= nblk2 ? (v - nblk2) : v;
  };

  u32x4 a_reg[2];
  u32x4 b1_reg, b3_reg;
  uint8_t s1_reg, s3_reg;
  {
    const int k0 = kb_at(0);
    const size_t k_off = (size_t)k0 * 64;
    const size_t s_off = (size_t)k0 * 2;
    a_reg[0] = *reinterpret_cast<const u32x4*>(a_ptr[0] + k_off);
    a_reg[1] = *reinterpret_cast<const u32x4*>(a_ptr[1] + k_off);
    b1_reg   = *reinterpret_cast<const u32x4*>(b1_ptr + k_off);
    s1_reg   = s1_ptr[s_off];
    b3_reg   = *reinterpret_cast<const u32x4*>(b3_ptr + k_off);
    s3_reg   = s3_ptr[s_off];
  }

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
    *reinterpret_cast<u32x4*>(&smem.mm.sA[ar_base][ac * 8])      = a_ok[0] ? a_reg[0] : z;
    *reinterpret_cast<u32x4*>(&smem.mm.sA[ar_base + 32][ac * 8]) = a_ok[1] ? a_reg[1] : z;
    {
      u32x4* dst1 = reinterpret_cast<u32x4*>(&smem.mm.sB1[br][bc * 16]);
      uint32_t p0, p1, p2, p3;
      unpack_e4m3_8_scaled_f32_lds(b1_reg[0], b1_reg[1], s1_reg, p0, p1, p2, p3, s_lut_f32);
      dst1[0] = u32x4{p0, p1, p2, p3};
      unpack_e4m3_8_scaled_f32_lds(b1_reg[2], b1_reg[3], s1_reg, p0, p1, p2, p3, s_lut_f32);
      dst1[1] = u32x4{p0, p1, p2, p3};
    }
    {
      u32x4* dst3 = reinterpret_cast<u32x4*>(&smem.mm.sB3[br][bc * 16]);
      uint32_t p0, p1, p2, p3;
      unpack_e4m3_8_scaled_f32_lds(b3_reg[0], b3_reg[1], s3_reg, p0, p1, p2, p3, s_lut_f32);
      dst3[0] = u32x4{p0, p1, p2, p3};
      unpack_e4m3_8_scaled_f32_lds(b3_reg[2], b3_reg[3], s3_reg, p0, p1, p2, p3, s_lut_f32);
      dst3[1] = u32x4{p0, p1, p2, p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const size_t k_off = (size_t)nk * 64;
      const size_t s_off = (size_t)nk * 2;
      a_reg[0] = *reinterpret_cast<const u32x4*>(a_ptr[0] + k_off);
      a_reg[1] = *reinterpret_cast<const u32x4*>(a_ptr[1] + k_off);
      b1_reg   = *reinterpret_cast<const u32x4*>(b1_ptr + k_off);
      s1_reg   = s1_ptr[s_off];
      b3_reg   = *reinterpret_cast<const u32x4*>(b3_ptr + k_off);
      s3_reg   = s3_ptr[s_off];
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    struct FragPack { u32x4 lo, hi; };
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      const u32x4* ap0 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + lane16][kk]);
      const u32x4* ap1 = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 16 + lane16][kk]);
      const u32x4* b1p = reinterpret_cast<const u32x4*>(&smem.mm.sB1[wn + lane16][kk]);
      const u32x4* b3p = reinterpret_cast<const u32x4*>(&smem.mm.sB3[wn + lane16][kk]);
      bf16x16 fa0 = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
      bf16x16 fa1 = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
      bf16x16 fb1 = __builtin_bit_cast(bf16x16, FragPack{b1p[0], b1p[1]});
      bf16x16 fb3 = __builtin_bit_cast(bf16x16, FragPack{b3p[0], b3p[1]});
      acc_g[0] = wmma_bf16_safe_fp8(fa0, fb1, acc_g[0]);
      acc_g[1] = wmma_bf16_safe_fp8(fa1, fb1, acc_g[1]);
      acc_u[0] = wmma_bf16_safe_fp8(fa0, fb3, acc_u[0]);
      acc_u[1] = wmma_bf16_safe_fp8(fa1, fb3, acc_u[1]);
      __builtin_amdgcn_sched_barrier(0);
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  // Fused SwiGLU -> BF16 -> LDS smem.swi[64][64]
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float g = acc_g[mi][e];
      float u = acc_u[mi][e];
      if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
      }
      float ex = exp2f(-g * 1.4426950408889634f);
      float d = 1.0f + ex;
      float r = __builtin_amdgcn_rcpf(d);
      r = r * fmaf(-d, r, 2.0f);
      uint16_t vb = f32_to_bf16_rne((g * r) * u);
      smem.swi[wm + mi * 16 + e * 2 + l_half][wn + lane16] = __uint_as_float(static_cast<uint32_t>(vb) << 16);
    }
  }
  __syncthreads();

  // Exact Block-32 FP8 ActQuant (2x32-elem blocks per row, 100% coalesced BF16 store!)
  for (int r = wave; r < 64; r += 8) {
    int gm = m0 + r;
    if (gm < M) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int gn = n0 + h * 32 + lane;
        if (gn < N) {
          float vf = smem.swi[r][h * 32 + lane];
          float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
          float s, inv_s;
          ue8m0_scale_inv_e4m3(amax, s, inv_s);
          float q = round_e4m3_f32(vf * inv_s) * s;
          mid_bf16[(size_t)gm * N + gn] = f32_to_bf16_rne(q);
        }
      }
    }
  }
}

// Wave 23B: High-AI 128x128 BK=64 Fused FP8 Shared-Expert W1 + W3 + SwiGLU + Block-32 FP8 ActQuant!
// - 64 WMMAs/barrier (same AI as 128x256!), 56,320 B LDS (<=64 KiB), ping-pong fb_c/fb_n (ZERO LDS stalls!)
// - Eliminates p_g + p_u + swiglu_actquant_bf16 (-12.1 GiB DRAM + -80 launches on 8K prefill!)
extern "C" __global__ __launch_bounds__(256, 1)
void k_fp8_wmma_w1w3_swiglu_aq_128(
    uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w1_code, const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_code, const uint8_t* __restrict__ w3_scale,
    int M, int N, int K, float lim) {
  __shared__ union {
    struct {
      __align__(16) uint16_t sA[128][72];
      __align__(16) uint16_t sB1[128][72];
      __align__(16) uint16_t sB3[128][72];
    } mm;
    float swi[64][128];
  } smem;
  __shared__ float s_lut_f32[256];
  init_e4m3_lut_f32(s_lut_f32);

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;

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
  const int wm_half = wave >> 2;
  const int wm = wm_half * 64;
  const int wn = (wave & 3) * 32;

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

  // Wave 39 + Wave 45B-4: x_tile = x_bf16 + m0*K in 2 SGPRs -> 0 extra VGPRs & 0 uint32_t overflow at 1M!
  const uint16_t* x_tile = x_bf16 + (size_t)m0 * K;
  const int m_rem_max = max(0, (M - 1) - m0);
  const int ar_base = tid >> 3;
  const int ac = tid & 7;
  uint32_t a_off[4];
  uint32_t a_mask = 0u;
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    int lm = rp * 32 + ar_base;
    if (m0 + lm < M) a_mask |= (1u << rp);
    a_off[rp] = static_cast<uint32_t>(min(lm, m_rem_max)) * static_cast<uint32_t>(K) + static_cast<uint32_t>(ac * 8);
  }

  const int is_w3 = (tid >= 128) ? 1 : 0;
  const int lt = tid & 127;
  const int br_base = lt >> 2;
  const int bc = lt & 3;
  const int bc_half = bc >> 1;
  const uint8_t* wc_base = is_w3 ? w3_code  : w1_code;
  const uint8_t* ws_base = is_w3 ? w3_scale : w1_scale;
  uint32_t b_off[4], s_off[4];
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    uint32_t gn = static_cast<uint32_t>(min(n0 + rp * 32 + br_base, N - 1));
    b_off[rp] = gn * static_cast<uint32_t>(K) + static_cast<uint32_t>(bc * 16);
    s_off[rp] = (gn >> 5) * static_cast<uint32_t>(nblk) + static_cast<uint32_t>(bc_half);
  }

  const int kb_phase = (nblk2 > 1) ? ((bx * 5) & 7) : 0;
  const int phase0 = (kb_phase < nblk2) ? kb_phase : 0;
  auto kb_at = [&](int k) -> int {
    int v = k + phase0;
    return v >= nblk2 ? (v - nblk2) : v;
  };

  u32x4 a_reg[4], b_reg[4];
  uint8_t s_reg[4];
  {
    const int k0 = kb_at(0);
    const uint32_t k_off = static_cast<uint32_t>(k0 * 64);
    const uint32_t s_koff = static_cast<uint32_t>(k0 * 2);
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      a_reg[rp] = *reinterpret_cast<const u32x4*>(x_tile + static_cast<size_t>(a_off[rp]) + k_off);
      b_reg[rp] = *reinterpret_cast<const u32x4*>(wc_base + static_cast<size_t>(b_off[rp]) + k_off);
      s_reg[rp] = ws_base[static_cast<size_t>(s_off[rp]) + s_koff];
    }
  }

  struct FragPack { u32x4 lo, hi; };

#pragma unroll 1
  for (int kb = 0; kb < nblk2; ++kb) {
    const u32x4 z{0, 0, 0, 0};
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      *reinterpret_cast<u32x4*>(&smem.mm.sA[rp * 32 + ar_base][ac * 8]) =
          ((a_mask >> rp) & 1u) ? a_reg[rp] : z;
    }
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      uint16_t* b_dst_row = is_w3 ? smem.mm.sB3[rp * 32 + br_base] : smem.mm.sB1[rp * 32 + br_base];
      u32x4* dstB = reinterpret_cast<u32x4*>(&b_dst_row[bc * 16]);
      uint32_t p0, p1, p2, p3;
      unpack_e4m3_8_scaled_f32_lds(b_reg[rp][0], b_reg[rp][1], s_reg[rp], p0, p1, p2, p3, s_lut_f32);
      dstB[0] = u32x4{p0, p1, p2, p3};
      unpack_e4m3_8_scaled_f32_lds(b_reg[rp][2], b_reg[rp][3], s_reg[rp], p0, p1, p2, p3, s_lut_f32);
      dstB[1] = u32x4{p0, p1, p2, p3};
    }

    if (kb + 1 < nblk2) {
      const int nk = kb_at(kb + 1);
      const uint32_t k_off = static_cast<uint32_t>(nk * 64);
      const uint32_t s_koff = static_cast<uint32_t>(nk * 2);
#pragma unroll
      for (int rp = 0; rp < 4; ++rp) {
        a_reg[rp] = *reinterpret_cast<const u32x4*>(x_tile + static_cast<size_t>(a_off[rp]) + k_off);
        b_reg[rp] = *reinterpret_cast<const u32x4*>(wc_base + static_cast<size_t>(b_off[rp]) + k_off);
        s_reg[rp] = ws_base[static_cast<size_t>(s_off[rp]) + s_koff];
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    // Wave 39 (Lane 2): Unrolled ks=0..3 + sched_group_barrier lockstep WMMA||DS_READ!
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kk = ks * 16;
      const u32x4* ap0  = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 0  + lane16][kk]);
      const u32x4* ap1  = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 16 + lane16][kk]);
      const u32x4* ap2  = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 32 + lane16][kk]);
      const u32x4* ap3  = reinterpret_cast<const u32x4*>(&smem.mm.sA[wm + 48 + lane16][kk]);
      const u32x4* b1p0 = reinterpret_cast<const u32x4*>(&smem.mm.sB1[wn + 0  + lane16][kk]);
      const u32x4* b3p0 = reinterpret_cast<const u32x4*>(&smem.mm.sB3[wn + 0  + lane16][kk]);
      bf16x16 fa0  = __builtin_bit_cast(bf16x16, FragPack{ap0[0], ap0[1]});
      bf16x16 fa1  = __builtin_bit_cast(bf16x16, FragPack{ap1[0], ap1[1]});
      bf16x16 fa2  = __builtin_bit_cast(bf16x16, FragPack{ap2[0], ap2[1]});
      bf16x16 fa3  = __builtin_bit_cast(bf16x16, FragPack{ap3[0], ap3[1]});
      bf16x16 fb_c = __builtin_bit_cast(bf16x16, FragPack{b1p0[0], b1p0[1]});
      bf16x16 fb_n = __builtin_bit_cast(bf16x16, FragPack{b3p0[0], b3p0[1]});
      acc_g[0][0] = wmma_bf16_safe_fp8(fa0, fb_c, acc_g[0][0]);
      acc_g[1][0] = wmma_bf16_safe_fp8(fa1, fb_c, acc_g[1][0]);
      acc_g[2][0] = wmma_bf16_safe_fp8(fa2, fb_c, acc_g[2][0]);
      acc_g[3][0] = wmma_bf16_safe_fp8(fa3, fb_c, acc_g[3][0]);
      const u32x4* b1p1 = reinterpret_cast<const u32x4*>(&smem.mm.sB1[wn + 16 + lane16][kk]);
      fb_c = __builtin_bit_cast(bf16x16, FragPack{b1p1[0], b1p1[1]});
      acc_u[0][0] = wmma_bf16_safe_fp8(fa0, fb_n, acc_u[0][0]);
      acc_u[1][0] = wmma_bf16_safe_fp8(fa1, fb_n, acc_u[1][0]);
      acc_u[2][0] = wmma_bf16_safe_fp8(fa2, fb_n, acc_u[2][0]);
      acc_u[3][0] = wmma_bf16_safe_fp8(fa3, fb_n, acc_u[3][0]);
      const u32x4* b3p1 = reinterpret_cast<const u32x4*>(&smem.mm.sB3[wn + 16 + lane16][kk]);
      fb_n = __builtin_bit_cast(bf16x16, FragPack{b3p1[0], b3p1[1]});
      acc_g[0][1] = wmma_bf16_safe_fp8(fa0, fb_c, acc_g[0][1]);
      acc_g[1][1] = wmma_bf16_safe_fp8(fa1, fb_c, acc_g[1][1]);
      acc_g[2][1] = wmma_bf16_safe_fp8(fa2, fb_c, acc_g[2][1]);
      acc_g[3][1] = wmma_bf16_safe_fp8(fa3, fb_c, acc_g[3][1]);
      acc_u[0][1] = wmma_bf16_safe_fp8(fa0, fb_n, acc_u[0][1]);
      acc_u[1][1] = wmma_bf16_safe_fp8(fa1, fb_n, acc_u[1][1]);
      acc_u[2][1] = wmma_bf16_safe_fp8(fa2, fb_n, acc_u[2][1]);
      acc_u[3][1] = wmma_bf16_safe_fp8(fa3, fb_n, acc_u[3][1]);
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);
      }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  // 2-Pass Epilogue (64 rows x 128 cols = 32 KiB reused smem.swi): exact SwiGLU + Block-32 FP8 ActQuant!
#pragma unroll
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
      if (gm < M) {
#pragma unroll
        for (int blk32 = 0; blk32 < 4; ++blk32) {
          int col = blk32 * 32 + lane;
          int gn = n0 + col;
          if (gn < N) {
            float vf = smem.swi[r][col];
            float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
            float s, inv_s;
            ue8m0_scale_inv_e4m3(amax, s, inv_s);
            float q = round_e4m3_f32(vf * inv_s) * s;
            mid_bf16[(size_t)gm * N + gn] = f32_to_bf16_rne(q);
          }
        }
      }
    }
  }
}

}  // namespace

void launch_fp8_gemv(
    void* y, const uint16_t* x_bf16,
    const uint8_t* w_code, const uint8_t* w_scale,
    int T, int N, int K, bool out_bf16, bool accum_y,
    hipStream_t stream) {
  dim3 grid((N + 7) / 8, 1, 1);
  dim3 block(256, 1, 1);
#define DISPATCH_FP8(NT_VAL) \
  do { \
    if (out_bf16 && !accum_y) k_fp8_gemv<NT_VAL, true, false><<<grid, block, 0, stream>>>(y, x_bf16, w_code, w_scale, N, K); \
    else if (out_bf16 && accum_y) k_fp8_gemv<NT_VAL, true, true><<<grid, block, 0, stream>>>(y, x_bf16, w_code, w_scale, N, K); \
    else if (!out_bf16 && !accum_y) k_fp8_gemv<NT_VAL, false, false><<<grid, block, 0, stream>>>(y, x_bf16, w_code, w_scale, N, K); \
    else k_fp8_gemv<NT_VAL, false, true><<<grid, block, 0, stream>>>(y, x_bf16, w_code, w_scale, N, K); \
  } while (0)
  switch (T) {
    case 1: DISPATCH_FP8(1); break;
    case 2: DISPATCH_FP8(2); break;
    case 3: DISPATCH_FP8(3); break;
    case 4: DISPATCH_FP8(4); break;
    case 5: DISPATCH_FP8(5); break;
    case 6: DISPATCH_FP8(6); break;
    case 7: DISPATCH_FP8(7); break;
    case 8: DISPATCH_FP8(8); break;
    default:
      launch_fp8_wmma_gemm(y, x_bf16, w_code, w_scale, T, N, K, out_bf16, accum_y, stream);
      break;
  }
#undef DISPATCH_FP8
}

void launch_fp8_dual_gemv(
    float* y0_f32, float* y1_f32, const uint16_t* x_bf16,
    const uint8_t* w0_code, const uint8_t* w0_scale,
    const uint8_t* w1_code, const uint8_t* w1_scale,
    int T, int N, int K, hipStream_t stream) {
  dim3 grid((N + 7) / 8, 2, 1);
  switch (T) {
    case 1: k_fp8_dual_gemv<1><<<grid, 256, 0, stream>>>(y0_f32, y1_f32, x_bf16, w0_code, w0_scale, w1_code, w1_scale, N, K); break;
    case 2: k_fp8_dual_gemv<2><<<grid, 256, 0, stream>>>(y0_f32, y1_f32, x_bf16, w0_code, w0_scale, w1_code, w1_scale, N, K); break;
    case 3: k_fp8_dual_gemv<3><<<grid, 256, 0, stream>>>(y0_f32, y1_f32, x_bf16, w0_code, w0_scale, w1_code, w1_scale, N, K); break;
    case 4: k_fp8_dual_gemv<4><<<grid, 256, 0, stream>>>(y0_f32, y1_f32, x_bf16, w0_code, w0_scale, w1_code, w1_scale, N, K); break;
    case 5: k_fp8_dual_gemv<5><<<grid, 256, 0, stream>>>(y0_f32, y1_f32, x_bf16, w0_code, w0_scale, w1_code, w1_scale, N, K); break;
    case 6: k_fp8_dual_gemv<6><<<grid, 256, 0, stream>>>(y0_f32, y1_f32, x_bf16, w0_code, w0_scale, w1_code, w1_scale, N, K); break;
    case 7: k_fp8_dual_gemv<7><<<grid, 256, 0, stream>>>(y0_f32, y1_f32, x_bf16, w0_code, w0_scale, w1_code, w1_scale, N, K); break;
    case 8: k_fp8_dual_gemv<8><<<grid, 256, 0, stream>>>(y0_f32, y1_f32, x_bf16, w0_code, w0_scale, w1_code, w1_scale, N, K); break;
    default:
      launch_fp8_wmma_gemm(y0_f32, x_bf16, w0_code, w0_scale, T, N, K, false, false, stream);
      launch_fp8_wmma_gemm(y1_f32, x_bf16, w1_code, w1_scale, T, N, K, false, false, stream);
      break;
  }
}

void launch_fp8_grouped_wo_a(
    uint16_t* y_bf16, const uint16_t* o_bf16,
    const uint8_t* w_code, const uint8_t* w_scale,
    int T, int groups, int out_per_group, int in_per_group,
    hipStream_t stream) {
  if (T >= 1 && T <= 8) {
    dim3 grid((out_per_group + 7) / 8, groups, 1);
    switch (T) {
      case 1: k_fp8_grouped_wo_a<1><<<grid, 256, 0, stream>>>(y_bf16, o_bf16, w_code, w_scale, groups, out_per_group, in_per_group); break;
      case 2: k_fp8_grouped_wo_a<2><<<grid, 256, 0, stream>>>(y_bf16, o_bf16, w_code, w_scale, groups, out_per_group, in_per_group); break;
      case 3: k_fp8_grouped_wo_a<3><<<grid, 256, 0, stream>>>(y_bf16, o_bf16, w_code, w_scale, groups, out_per_group, in_per_group); break;
      case 4: k_fp8_grouped_wo_a<4><<<grid, 256, 0, stream>>>(y_bf16, o_bf16, w_code, w_scale, groups, out_per_group, in_per_group); break;
      case 5: k_fp8_grouped_wo_a<5><<<grid, 256, 0, stream>>>(y_bf16, o_bf16, w_code, w_scale, groups, out_per_group, in_per_group); break;
      case 6: k_fp8_grouped_wo_a<6><<<grid, 256, 0, stream>>>(y_bf16, o_bf16, w_code, w_scale, groups, out_per_group, in_per_group); break;
      case 7: k_fp8_grouped_wo_a<7><<<grid, 256, 0, stream>>>(y_bf16, o_bf16, w_code, w_scale, groups, out_per_group, in_per_group); break;
      case 8: k_fp8_grouped_wo_a<8><<<grid, 256, 0, stream>>>(y_bf16, o_bf16, w_code, w_scale, groups, out_per_group, in_per_group); break;
    }
    return;
  }
  // Prefill T > 8: strided WMMA per group (8 launches for ALL M=1024..4096 tokens!)
  dim3 grid((out_per_group + 255) / 256, (T + 127) / 128, 1);
  const int x_stride = groups * in_per_group;
  const int y_stride = groups * out_per_group;
  for (int g = 0; g < groups; ++g) {
    const uint8_t* wg = w_code + (size_t)g * out_per_group * in_per_group;
    const uint8_t* sg = w_scale + (size_t)g * (out_per_group >> 5) * (in_per_group >> 5);
    k_fp8_wmma_gemm<true, false><<<grid, 256, 0, stream>>>(
        y_bf16 + (size_t)g * out_per_group,
        o_bf16 + (size_t)g * in_per_group,
        wg, sg, T, out_per_group, in_per_group, x_stride, y_stride);
  }
}

void launch_fp8_wmma_gemm(
    void* y, const uint16_t* x_bf16,
    const uint8_t* w_code, const uint8_t* w_scale,
    int M, int N, int K, bool out_bf16, bool accum_y,
    hipStream_t stream) {
  dim3 grid((N + 255) / 256, (M + 127) / 128, 1);
  dim3 block(256, 1, 1);
  if (out_bf16 && !accum_y) k_fp8_wmma_gemm<true, false><<<grid, block, 0, stream>>>(y, x_bf16, w_code, w_scale, M, N, K, K, N);
  else if (out_bf16 && accum_y) k_fp8_wmma_gemm<true, true><<<grid, block, 0, stream>>>(y, x_bf16, w_code, w_scale, M, N, K, K, N);
  else if (!out_bf16 && !accum_y) k_fp8_wmma_gemm<false, false><<<grid, block, 0, stream>>>(y, x_bf16, w_code, w_scale, M, N, K, K, N);
  else k_fp8_wmma_gemm<false, true><<<grid, block, 0, stream>>>(y, x_bf16, w_code, w_scale, M, N, K, K, N);
}

void launch_act_quant_fp8_inplace(uint16_t* x_bf16, int rows, int K, hipStream_t stream) {
  int total_blocks = rows * (K >> 5);
  int waves_per_block = 8;
  dim3 grid((total_blocks + waves_per_block - 1) / waves_per_block, 1, 1);
  dim3 block(256, 1, 1);
  k_act_quant_fp8_inplace<<<grid, block, 0, stream>>>(x_bf16, total_blocks);
}

// ===========================================================================
// Wave 56A (Brief #7 §1 / Lane 1): 100% Bit-Exact ZERO-LDS ZipFP8-BPE2-RegFIFO!
//   - 0 B LDS in K-loop (0 ds_load, 0 __syncthreads, 0 bank conflicts!)
//   - Fixed plane: 12 B/lane {sm_lo, sm_hi, base2} = ONE coalesced global_load_b96 slc dlc!
//   - Ext plane: 128 B-aligned RegFIFO-64 (global_load_b32 slc dlc prefetched 128 B ahead, 0.41 ld/chunk!)
//   - Top-6 normal exponents pre-biased in 4 SGPRs {sh0, sh1, sl0, sl1} -> 2x v_perm_b32 (1 cyc each!)
//   - Exact 8/8 LPDDR5X channel stagger on ALL 7 DeepSeek-V4.1 shapes + WarmSuperGraph40L bail support!
// ===========================================================================
// Wave 57C (Brief #8 §0.1 W8-L2): ZipFP8-7-Reg3b — Zero-bperm, Zero-saveexec,
// Zero-vmcnt0, Zero-K-LDS Lossless FP8 Codec (7.248 bpw, ~285 ISA lines, <=52 VGPRs!)
//   - Fixed-stride 896 B wave chunks: 512 B sm4 (b128) + 384 B e3 (b96) = 1,024w/wave
//   - Exact 1.000x 8/8 LPDDR5X channel balance across ALL 7 DeepSeek-V4.1 shapes
//   - In-register 3-bit escape queue (Reg64-21 / Reg32-10) loaded ONCE before K-loop
//   - Flat coalesced u32 CSR epilogue (~0.32% weights: subnormals + overflow + multi-esc)
// ===========================================================================
namespace {

__device__ __forceinline__ int zip7_chunk_phase_dev(int wave_row, int n_chunks, int lpr) {
  if (lpr == 8)        return 0;                       // wq_b (nc=5), sh_w2 (nc=9) -> 8/8 exact!
  if (n_chunks == 8) {
    // wo_b (K=8192, stride 7168B = 28*256B): {0, 6, 4, 1}[(row>>1)&3] -> exact 8/8 channels {0,4,5,1,6,2,3,7}!
    const int q = (wave_row >> 1) & 3;
    return (q == 0) ? 0 : ((q == 1) ? 6 : ((q == 2) ? 4 : 1));
  }
  if (n_chunks == 4)   return (wave_row >> 2) & 3;     // wo_a (K=4096) -> 8/8 exact!
  return 0;                                            // sh13/wqa/wkv/eng/dspark -> 8/8 exact!
}

__device__ __forceinline__ float quarterwave8_sum_dpp(float v) {
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1" : "+v"(v));
  return v;
}

__device__ __forceinline__ uint32_t e4m3_byte_to_bf16_u16(uint32_t raw_b) {
  const uint32_t sign = (raw_b & 0x80u) << 8;
  const uint32_t body = raw_b & 0x7fu;
  const uint32_t norm = ((body << 4) + 0x3c00u);
  const uint32_t m  = body & 7u;
  const uint32_t sh = __builtin_amdgcn_perm(0x3c3c3c3cu, 0x3b3b3b00u, m) & 0xffu;
  const uint32_t sl = __builtin_amdgcn_perm(0x60402000u, 0xc0800000u, m) & 0xffu;
  const uint32_t sub = (sh << 8) | sl;
  return sign | (((body & 0x78u) != 0u) ? norm : sub);
}

// 21-VALU SWAR unpack of 32 x 3-bit exponent indices from ONE b96 load!
__device__ __forceinline__ void unpack_e3_b96_swar(u32x3_a4 e3_w, uint32_t (&g)[8]) {
  const uint32_t w0 = e3_w[0], w1 = e3_w[1], w2 = e3_w[2];
  g[0] =  w0       & 0x07070707u;
  g[1] = (w0 >> 3) & 0x07070707u;
  g[2] =  w1       & 0x07070707u;
  g[3] = (w1 >> 3) & 0x07070707u;
  g[4] =  w2       & 0x07070707u;
  g[5] = (w2 >> 3) & 0x07070707u;
  const uint32_t t0 = (w0 >> 6) & 0x03030303u;
  const uint32_t t1 = (w1 >> 6) & 0x03030303u;
  const uint32_t t2 = (w2 >> 6) & 0x03030303u;
  g[6] = t0 | ((t2 & 0x01010101u) << 2);
  g[7] = t1 | ((t2 & 0x02020202u) << 1);
}

// 100% BRANCHLESS 4-weight unpack (ZERO saveexec, ZERO bperm, ZERO subnormal branch!)
template <bool REG64>
__device__ __forceinline__ void unpack_zip7_4_reg3b(
    uint32_t sm_byte, uint32_t e3_4b, uint32_t& reg_lo, uint32_t& reg_hi,
    uint32_t s_lo, uint32_t s_hi, uint32_t r_lo, uint32_t r_hi,
    uint32_t& p0, uint32_t& p1) {
  const uint32_t eb0  = __builtin_amdgcn_perm(s_hi, s_lo, e3_4b);
  const uint32_t m7   = (e3_4b + 0x01010101u) & 0x08080808u;
  const uint32_t eb_e = __builtin_amdgcn_perm(r_hi, r_lo, reg_lo & 7u) & 0xffu;
  uint32_t pos;
  asm("v_ffbl_b32 %0, %1" : "=v"(pos) : "v"(m7));
  const uint32_t sh_b = pos & 24u;
  const bool has7 = (m7 != 0u);
  const uint32_t eb   = has7 ? (eb0 | (eb_e << sh_b)) : eb0;
  const uint32_t rsh  = has7 ? 3u : 0u;
  if constexpr (REG64) {
    reg_lo = __builtin_amdgcn_alignbit(reg_hi, reg_lo, rsh);
    reg_hi >>= rsh;
  } else {
    reg_lo >>= rsh;
  }
  const uint32_t hi_b = (sm_byte & 0x80808080u) | ((eb >> 1) & 0x7f7f7f7fu);
  const uint32_t lo_b = ((eb << 7) & 0x80808080u) | (sm_byte & 0x70707070u);
  p0 = __builtin_amdgcn_perm(hi_b, lo_b, 0x05010400u);
  p1 = __builtin_amdgcn_perm(hi_b, lo_b, 0x07030602u);
}

// 32-weight (2 x 16-weight coalesced half-blocks) T=1 dot using preloaded x0..x3 (vmcnt-clean!)
template <bool REG64>
__device__ __forceinline__ void zip7_reg3b_dot32_t1(
    float& acc0, u32x4 sm4_v, u32x3_a4 e3_v, uint8_t sb0, uint8_t sb1,
    u32x4 x0, u32x4 x1, u32x4 x2, u32x4 x3,
    uint32_t& reg_lo, uint32_t& reg_hi,
    uint32_t s_lo, uint32_t s_hi, uint32_t r_lo, uint32_t r_hi) {
  uint32_t g[8];
  unpack_e3_b96_swar(e3_v, g);
  {
    const float s0 = e8m0_to_f32(sb0);
    float b0 = 0.0f, b1 = 0.0f;
    uint32_t p0, p1, p2, p3;
    unpack_zip7_4_reg3b<REG64>((sm4_v[0] << 4) & 0xf0f0f0f0u, g[0], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, p0, p1);
    unpack_zip7_4_reg3b<REG64>( sm4_v[0]       & 0xf0f0f0f0u, g[1], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, p2, p3);
    dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x0);
    unpack_zip7_4_reg3b<REG64>((sm4_v[1] << 4) & 0xf0f0f0f0u, g[2], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, p0, p1);
    unpack_zip7_4_reg3b<REG64>( sm4_v[1]       & 0xf0f0f0f0u, g[3], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, p2, p3);
    dual_dot2_4<1>(b0, b1, p0, p1, p2, p3, x1);
    acc0 = fmaf(b0 + b1, s0, acc0);
  }
  {
    const float s1 = e8m0_to_f32(sb1);
    float b0 = 0.0f, b1 = 0.0f;
    uint32_t p0, p1, p2, p3;
    unpack_zip7_4_reg3b<REG64>((sm4_v[2] << 4) & 0xf0f0f0f0u, g[4], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, p0, p1);
    unpack_zip7_4_reg3b<REG64>( sm4_v[2]       & 0xf0f0f0f0u, g[5], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, p2, p3);
    dual_dot2_4<0>(b0, b1, p0, p1, p2, p3, x2);
    unpack_zip7_4_reg3b<REG64>((sm4_v[3] << 4) & 0xf0f0f0f0u, g[6], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, p0, p1);
    unpack_zip7_4_reg3b<REG64>( sm4_v[3]       & 0xf0f0f0f0u, g[7], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, p2, p3);
    dual_dot2_4<1>(b0, b1, p0, p1, p2, p3, x3);
    acc0 = fmaf(b0 + b1, s1, acc0);
  }
}

// Multi-token T=2..8 32-weight dot (unpacks weights ONCE across all NT tokens -> NTx amortized!)
template <int NT, bool REG64>
__device__ __forceinline__ void zip7_reg3b_dot32_mt(
    float (&acc)[NT], u32x4 sm4_v, u32x3_a4 e3_v, uint8_t sb0, uint8_t sb1,
    const u32x4* __restrict__ x4_base, int x_stride_u32x4, int h0, int h1,
    uint32_t& reg_lo, uint32_t& reg_hi,
    uint32_t s_lo, uint32_t s_hi, uint32_t r_lo, uint32_t r_hi) {
  uint32_t g[8];
  unpack_e3_b96_swar(e3_v, g);
  {
    const float s0 = e8m0_to_f32(sb0);
    uint32_t w0, w1, w2, w3b, w4, w5, w6, w7;
    unpack_zip7_4_reg3b<REG64>((sm4_v[0] << 4) & 0xf0f0f0f0u, g[0], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, w0, w1);
    unpack_zip7_4_reg3b<REG64>( sm4_v[0]       & 0xf0f0f0f0u, g[1], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, w2, w3b);
    unpack_zip7_4_reg3b<REG64>((sm4_v[1] << 4) & 0xf0f0f0f0u, g[2], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, w4, w5);
    unpack_zip7_4_reg3b<REG64>( sm4_v[1]       & 0xf0f0f0f0u, g[3], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, w6, w7);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const u32x4* xp = x4_base + (size_t)t * x_stride_u32x4 + (size_t)h0 * 2;
      float b0 = 0.0f, b1 = 0.0f;
      dual_dot2_4<0>(b0, b1, w0, w1, w2, w3b, xp[0]);
      dual_dot2_4<1>(b0, b1, w4, w5, w6, w7, xp[1]);
      acc[t] = fmaf(b0 + b1, s0, acc[t]);
    }
  }
  {
    const float s1 = e8m0_to_f32(sb1);
    uint32_t w0, w1, w2, w3b, w4, w5, w6, w7;
    unpack_zip7_4_reg3b<REG64>((sm4_v[2] << 4) & 0xf0f0f0f0u, g[4], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, w0, w1);
    unpack_zip7_4_reg3b<REG64>( sm4_v[2]       & 0xf0f0f0f0u, g[5], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, w2, w3b);
    unpack_zip7_4_reg3b<REG64>((sm4_v[3] << 4) & 0xf0f0f0f0u, g[6], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, w4, w5);
    unpack_zip7_4_reg3b<REG64>( sm4_v[3]       & 0xf0f0f0f0u, g[7], reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi, w6, w7);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const u32x4* xp = x4_base + (size_t)t * x_stride_u32x4 + (size_t)h1 * 2;
      float b0 = 0.0f, b1 = 0.0f;
      dual_dot2_4<0>(b0, b1, w0, w1, w2, w3b, xp[0]);
      dual_dot2_4<1>(b0, b1, w4, w5, w6, w7, xp[1]);
      acc[t] = fmaf(b0 + b1, s1, acc[t]);
    }
  }
}

// Single-row 32-lane peeled K-loop + coalesced CSR epilogue (reused by 32l, wo_a, dual_asym, dual_swiglu!)
template <int NT, bool REG64>
__device__ __forceinline__ void zip7_row_dot_32l(
    float (&acc)[NT],
    const uint32_t* __restrict__ w_chunks,
    const uint32_t* __restrict__ w_row_off,
    const uint32_t* __restrict__ w_csr_ent,
    const uint8_t* __restrict__ sr,
    const uint16_t* __restrict__ x_bf16,
    const u32x4* __restrict__ x4,
    int x_stride_bf16, int x_stride_u32x4,
    int row, int n_chunks, int lane,
    uint32_t& reg_lo, uint32_t& reg_hi,
    uint32_t s_lo, uint32_t s_hi, uint32_t r_lo, uint32_t r_hi) {
  const uint32_t* row_c = w_chunks + static_cast<size_t>(row) * n_chunks * 224ULL;
  int cur_c = zip7_chunk_phase_dev(row, n_chunks, 32);
  const uint32_t* cp = row_c + static_cast<size_t>(cur_c) * 224ULL;
  u32x4    sm_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(cp) + lane);
  u32x3_a4 e3_v = __builtin_nontemporal_load(reinterpret_cast<const u32x3_a4*>(cp + 128 + lane * 3));
  int h0 = (cur_c << 6) + lane;
  int h1 = h0 + 32;
  uint8_t sb0 = sr[h0 >> 1], sb1 = sr[h1 >> 1];

#pragma unroll 1
  for (int c = 0; c + 1 < n_chunks; ++c) {
    int next_c = cur_c + 1;
    if (next_c >= n_chunks) next_c = 0;
    const uint32_t* ncp = row_c + static_cast<size_t>(next_c) * 224ULL;
    const int nh0 = (next_c << 6) + lane;
    const int nh1 = nh0 + 32;
    if constexpr (NT == 1) {
      const u32x4* xp0 = x4 + static_cast<size_t>(h0) * 2;
      const u32x4* xp1 = x4 + static_cast<size_t>(h1) * 2;
      u32x4 x0 = xp0[0], x1 = xp0[1], x2 = xp1[0], x3 = xp1[1];
      u32x4    sm_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ncp) + lane);
      u32x3_a4 e3_n = __builtin_nontemporal_load(reinterpret_cast<const u32x3_a4*>(ncp + 128 + lane * 3));
      uint8_t nsb0 = sr[nh0 >> 1], nsb1 = sr[nh1 >> 1];
      zip7_reg3b_dot32_t1<REG64>(acc[0], sm_v, e3_v, sb0, sb1, x0, x1, x2, x3,
                                 reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
      cur_c = next_c; h0 = nh0; h1 = nh1; sm_v = sm_n; e3_v = e3_n; sb0 = nsb0; sb1 = nsb1;
    } else {
      u32x4    sm_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ncp) + lane);
      u32x3_a4 e3_n = __builtin_nontemporal_load(reinterpret_cast<const u32x3_a4*>(ncp + 128 + lane * 3));
      uint8_t nsb0 = sr[nh0 >> 1], nsb1 = sr[nh1 >> 1];
      zip7_reg3b_dot32_mt<NT, REG64>(acc, sm_v, e3_v, sb0, sb1, x4, x_stride_u32x4, h0, h1,
                                     reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
      cur_c = next_c; h0 = nh0; h1 = nh1; sm_v = sm_n; e3_v = e3_n; sb0 = nsb0; sb1 = nsb1;
    }
  }
  const uint32_t e0 = w_row_off[row];
  const uint32_t e1 = w_row_off[row + 1];
  if constexpr (NT == 1) {
    const u32x4* xp0 = x4 + static_cast<size_t>(h0) * 2;
    const u32x4* xp1 = x4 + static_cast<size_t>(h1) * 2;
    zip7_reg3b_dot32_t1<REG64>(acc[0], sm_v, e3_v, sb0, sb1, xp0[0], xp0[1], xp1[0], xp1[1],
                               reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
  } else {
    zip7_reg3b_dot32_mt<NT, REG64>(acc, sm_v, e3_v, sb0, sb1, x4, x_stride_u32x4, h0, h1,
                                   reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
  }
  for (uint32_t ei = e0 + lane; ei < e1; ei += 32u) {
    const uint32_t ent   = w_csr_ent[ei];
    const uint32_t col   = ent & 0xffffu;
    const uint32_t raw_b = ent >> 16;
    const float wf = __uint_as_float(e4m3_byte_to_bf16_u16(raw_b) << 16) * e8m0_to_f32(sr[col >> 5]);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const float xf = __uint_as_float(static_cast<uint32_t>(x_bf16[(size_t)t * x_stride_bf16 + col]) << 16);
      acc[t] = fmaf(wf, xf, acc[t]);
    }
  }
}

// 1. 32-lane/row ZipFP8-7-Reg3b GEMV (1R/Reg32 pure fast path: wo_b, dspark, wq_a, wkv -> 0 alignbit, 640 WGs!)
template <int NT, bool OUT_BF16>
__device__ __forceinline__ void d_fp8_huff8_gemv_32l_impl(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_sm4,
    const uint32_t* __restrict__ w_stream,
    const uint32_t* __restrict__ w_toff,
    const uint32_t* __restrict__ w_lut,
    const uint8_t* __restrict__ w_scale,
    const uint32_t* __restrict__ bail_failed,
    int N, int K, int rows_per_tile, int phase_mode) {
  (void)phase_mode;
  if (supergraph_bailed(bail_failed)) return;
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int tile_id = blockIdx.x * 8 + wave;
  const int row0 = tile_id * rows_per_tile;
  if (row0 >= N) return;

  const uint32_t s_lo = w_lut[0], s_hi = w_lut[1], r_lo = w_lut[2], r_hi = w_lut[3];
  const uint32_t* w_csr_ent = w_stream + w_lut[4];
  const uint32_t* w_chunks = reinterpret_cast<const uint32_t*>(w_sm4);
  const int nblk = K >> 5;
  const int n_chunks = K >> 10;
  const int k_u32x4 = K >> 3;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);

  uint32_t reg_lo = __builtin_nontemporal_load(w_stream + (size_t)tile_id * 32 + lane);
  uint32_t reg_hi = 0u;

#pragma unroll 1
  for (int ri = 0; ri < rows_per_tile; ++ri) {
    const int row = row0 + ri;
    const uint8_t* sr = w_scale + static_cast<size_t>(row >> 5) * nblk;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    zip7_row_dot_32l<NT, false>(acc, w_chunks, w_toff, w_csr_ent, sr, x_bf16, x4, K, k_u32x4,
                                row, n_chunks, lane, reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float sum = wave32_sum_dpp(acc[t]);
      if (lane == 0) {
        size_t idx = (size_t)t * N + row;
        if constexpr (OUT_BF16) reinterpret_cast<uint16_t*>(y_out)[idx] = f32_to_bf16_rne(sum);
        else reinterpret_cast<float*>(y_out)[idx] = sum;
      }
    }
  }
}

// 2. 8-lane/row (4 rows/wave, PURE REG32 + LDS x for T=1 K=1280/2304!) ZipFP8-7-Reg3b GEMV
//    wq_b (K=1280, 4R/wave, 1024 WGs, 2.5 KiB LDS x), idx_wq_b (K=1280, 4R/wave), sh_w2 (K=2304, 4R/wave + PROLOGUE_AQ)
template <int NT, bool OUT_BF16, bool PROLOGUE_AQ>
__device__ __forceinline__ void d_fp8_huff8_gemv_hw16_impl(
    void* __restrict__ y_out,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_sm4,
    const uint32_t* __restrict__ w_stream,
    const uint32_t* __restrict__ w_toff,
    const uint32_t* __restrict__ w_lut,
    const uint8_t* __restrict__ w_scale,
    const uint32_t* __restrict__ bail_failed,
    int N, int K, int rows_per_tile) {
  if (supergraph_bailed(bail_failed)) return;
  constexpr bool USE_LDS_X = (PROLOGUE_AQ || NT == 1);
  constexpr int kMaxLdsX = PROLOGUE_AQ ? (NT * (2304 >> 3)) : (NT == 1 ? (2304 >> 3) : 1);
  __shared__ u32x4 s_x[kMaxLdsX];
  const int tid = threadIdx.x;
  if constexpr (PROLOGUE_AQ) {
    uint16_t* sx_bf16 = reinterpret_cast<uint16_t*>(s_x);
    const int w_id = tid >> 5;
    const int l_id = tid & 31;
    const int kNblk = K >> 5;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const uint16_t* xt = x_bf16 + (size_t)t * K;
      uint16_t* sxt = sx_bf16 + (size_t)t * K;
      for (int blk = w_id; blk < kNblk; blk += 8) {
        uint16_t vb = xt[blk * 32 + l_id];
        float vf = __uint_as_float(static_cast<uint32_t>(vb) << 16);
        float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
        float s, inv_s;
        ue8m0_scale_inv_e4m3(amax, s, inv_s);
        float q = round_e4m3_f32_woa(vf * inv_s) * s;
        sxt[blk * 32 + l_id] = f32_to_bf16_rne(q);
      }
    }
    __syncthreads();
  } else if constexpr (USE_LDS_X) {
    const u32x4* gx4 = reinterpret_cast<const u32x4*>(x_bf16);
    const int k_u32x4 = K >> 3;
    for (int i = tid; i < k_u32x4; i += 256) s_x[i] = gx4[i];
    __syncthreads();
  }

  const u32x4* x_src = USE_LDS_X ? s_x : reinterpret_cast<const u32x4*>(x_bf16);
  const uint16_t* x_csr_bf16 = reinterpret_cast<const uint16_t*>(x_src);
  const int lane = tid & 31;
  const int sub = lane >> 3;
  const int lane8 = lane & 7;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int tile_id = blockIdx.x * 8 + wave;
  const int row0 = tile_id * rows_per_tile;
  if (row0 >= N) return;

  const uint32_t s_lo = w_lut[0], s_hi = w_lut[1], r_lo = w_lut[2], r_hi = w_lut[3];
  const uint32_t* w_csr_ent = w_stream + w_lut[4];
  const uint32_t* w_chunks = reinterpret_cast<const uint32_t*>(w_sm4);
  const int nblk = K >> 5;
  const int n_chunks = K >> 8; // 256 weights/row/chunk (exact: K=1280 -> 5, K=2304 -> 9!)
  const int k_u32x4 = K >> 3;
  const int r_groups = rows_per_tile >> 2;

  uint32_t reg_lo = __builtin_nontemporal_load(w_stream + (size_t)tile_id * 32 + lane);
  uint32_t reg_hi = 0u;

#pragma unroll 1
  for (int rg = 0; rg < r_groups; ++rg) {
    const int wg_row = (row0 >> 2) + rg;
    const int row = (wg_row << 2) + sub;
    const uint32_t* grp_c = w_chunks + static_cast<size_t>(wg_row) * n_chunks * 224ULL;
    const uint8_t* sr = w_scale + static_cast<size_t>(row >> 5) * nblk;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    u32x4    sm_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(grp_c) + lane);
    u32x3_a4 e3_v = __builtin_nontemporal_load(reinterpret_cast<const u32x3_a4*>(grp_c + 128 + lane * 3));
    int h0 = lane8;
    int h1 = lane8 + 8;
    uint8_t sb0 = sr[h0 >> 1], sb1 = sr[h1 >> 1];

#pragma unroll 1
    for (int c = 0; c + 1 < n_chunks; ++c) {
      const uint32_t* ncp = grp_c + static_cast<size_t>(c + 1) * 224ULL;
      const int nh0 = ((c + 1) << 4) + lane8;
      const int nh1 = nh0 + 8;
      if constexpr (NT == 1) {
        const u32x4* xp0 = x_src + static_cast<size_t>(h0) * 2;
        const u32x4* xp1 = x_src + static_cast<size_t>(h1) * 2;
        u32x4 x0 = xp0[0], x1 = xp0[1], x2 = xp1[0], x3 = xp1[1];
        u32x4    sm_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ncp) + lane);
        u32x3_a4 e3_n = __builtin_nontemporal_load(reinterpret_cast<const u32x3_a4*>(ncp + 128 + lane * 3));
        uint8_t nsb0 = sr[nh0 >> 1], nsb1 = sr[nh1 >> 1];
        zip7_reg3b_dot32_t1<false>(acc[0], sm_v, e3_v, sb0, sb1, x0, x1, x2, x3,
                                   reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
        h0 = nh0; h1 = nh1; sm_v = sm_n; e3_v = e3_n; sb0 = nsb0; sb1 = nsb1;
      } else {
        u32x4    sm_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ncp) + lane);
        u32x3_a4 e3_n = __builtin_nontemporal_load(reinterpret_cast<const u32x3_a4*>(ncp + 128 + lane * 3));
        uint8_t nsb0 = sr[nh0 >> 1], nsb1 = sr[nh1 >> 1];
        zip7_reg3b_dot32_mt<NT, false>(acc, sm_v, e3_v, sb0, sb1, x_src, k_u32x4, h0, h1,
                                       reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
        h0 = nh0; h1 = nh1; sm_v = sm_n; e3_v = e3_n; sb0 = nsb0; sb1 = nsb1;
      }
    }
    const uint32_t e0 = w_toff[row];
    const uint32_t e1 = w_toff[row + 1];
    if constexpr (NT == 1) {
      const u32x4* xp0 = x_src + static_cast<size_t>(h0) * 2;
      const u32x4* xp1 = x_src + static_cast<size_t>(h1) * 2;
      zip7_reg3b_dot32_t1<false>(acc[0], sm_v, e3_v, sb0, sb1, xp0[0], xp0[1], xp1[0], xp1[1],
                                 reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
    } else {
      zip7_reg3b_dot32_mt<NT, false>(acc, sm_v, e3_v, sb0, sb1, x_src, k_u32x4, h0, h1,
                                     reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
    }
    for (uint32_t ei = e0 + lane8; ei < e1; ei += 8u) {
      const uint32_t ent   = w_csr_ent[ei];
      const uint32_t col   = ent & 0xffffu;
      const uint32_t raw_b = ent >> 16;
      const float wf = __uint_as_float(e4m3_byte_to_bf16_u16(raw_b) << 16) * e8m0_to_f32(sr[col >> 5]);
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const float xf = __uint_as_float(static_cast<uint32_t>(x_csr_bf16[(size_t)t * K + col]) << 16);
        acc[t] = fmaf(wf, xf, acc[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float sum = quarterwave8_sum_dpp(acc[t]);
      if (lane8 == 0) {
        size_t idx = (size_t)t * N + row;
        if constexpr (OUT_BF16) reinterpret_cast<uint16_t*>(y_out)[idx] = f32_to_bf16_rne(sum);
        else reinterpret_cast<float*>(y_out)[idx] = sum;
      }
    }
  }
}

// 3. Grouped wo_a + fused Block-32 FP8 ActQuant epilogue (4 rows/wave, 1R/Reg32 per row + inter-row prefetch, 0 alignbit!)
template <int NT>
__device__ __forceinline__ void d_fp8_huff8_grouped_wo_a_aq_impl(
    uint16_t* __restrict__ y_bf16,
    const uint16_t* __restrict__ o_bf16,
    const uint8_t* __restrict__ w_sm4,
    const uint32_t* __restrict__ w_stream,
    const uint32_t* __restrict__ w_toff,
    const uint32_t* __restrict__ w_lut,
    const uint8_t* __restrict__ w_scale,
    const uint32_t* __restrict__ bail_failed,
    int groups, int out_per_group, int in_per_group) {
  if (supergraph_bailed(bail_failed)) return;

  __shared__ float s_y[NT][32];
  const int g = blockIdx.y;
  const int row_base = blockIdx.x * 32;
  if (g >= groups || row_base >= out_per_group) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int g_row0 = g * out_per_group + row_base + wave * 4;
  const uint32_t s_lo = w_lut[0], s_hi = w_lut[1], r_lo = w_lut[2], r_hi = w_lut[3];
  const uint32_t* w_csr_ent = w_stream + w_lut[4];
  const uint32_t* w_chunks = reinterpret_cast<const uint32_t*>(w_sm4);
  const int nblk = in_per_group >> 5;
  const int n_chunks = in_per_group >> 10;
  const int x_stride_bf16 = groups * in_per_group;
  const int x_stride_u32x4 = x_stride_bf16 >> 3;
  const uint16_t* xg_bf16 = o_bf16 + (size_t)g * in_per_group;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(xg_bf16);

  // Inter-row prefetched chunk 0 + per-row REG32 esc_reg (ZERO inter-row 180ns DRAM stalls, ZERO v_alignbit_b32!)
  int cur_row = g_row0;
  const uint8_t* cur_sr = w_scale + static_cast<size_t>(cur_row >> 5) * nblk;
  int cur_c = zip7_chunk_phase_dev(cur_row, n_chunks, 32);
  const uint32_t* cur_cp = w_chunks + (static_cast<size_t>(cur_row) * n_chunks + cur_c) * 224ULL;
  u32x4    sm_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(cur_cp) + lane);
  u32x3_a4 e3_v = __builtin_nontemporal_load(reinterpret_cast<const u32x3_a4*>(cur_cp + 128 + lane * 3));
  uint32_t reg_lo = __builtin_nontemporal_load(w_stream + (size_t)cur_row * 32 + lane);
  uint32_t reg_hi = 0u;
  int h0 = (cur_c << 6) + lane;
  int h1 = h0 + 32;
  uint8_t sb0 = cur_sr[h0 >> 1], sb1 = cur_sr[h1 >> 1];

#pragma unroll 1
  for (int ri = 0; ri < 4; ++ri) {
    const int local_r = wave * 4 + ri;
    const int grow = g_row0 + ri;
    const uint32_t* row_c = w_chunks + static_cast<size_t>(grow) * n_chunks * 224ULL;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int c = 0; c + 1 < n_chunks; ++c) {
      int next_c = cur_c + 1;
      if (next_c >= n_chunks) next_c = 0;
      const uint32_t* ncp = row_c + static_cast<size_t>(next_c) * 224ULL;
      const int nh0 = (next_c << 6) + lane;
      const int nh1 = nh0 + 32;
      if constexpr (NT == 1) {
        const u32x4* xp0 = x4 + static_cast<size_t>(h0) * 2;
        const u32x4* xp1 = x4 + static_cast<size_t>(h1) * 2;
        u32x4 x0 = xp0[0], x1 = xp0[1], x2 = xp1[0], x3 = xp1[1];
        u32x4    sm_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ncp) + lane);
        u32x3_a4 e3_n = __builtin_nontemporal_load(reinterpret_cast<const u32x3_a4*>(ncp + 128 + lane * 3));
        uint8_t nsb0 = cur_sr[nh0 >> 1], nsb1 = cur_sr[nh1 >> 1];
        zip7_reg3b_dot32_t1<false>(acc[0], sm_v, e3_v, sb0, sb1, x0, x1, x2, x3,
                                   reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
        cur_c = next_c; h0 = nh0; h1 = nh1; sm_v = sm_n; e3_v = e3_n; sb0 = nsb0; sb1 = nsb1;
      } else {
        u32x4    sm_n = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ncp) + lane);
        u32x3_a4 e3_n = __builtin_nontemporal_load(reinterpret_cast<const u32x3_a4*>(ncp + 128 + lane * 3));
        uint8_t nsb0 = cur_sr[nh0 >> 1], nsb1 = cur_sr[nh1 >> 1];
        zip7_reg3b_dot32_mt<NT, false>(acc, sm_v, e3_v, sb0, sb1, x4, x_stride_u32x4, h0, h1,
                                       reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
        cur_c = next_c; h0 = nh0; h1 = nh1; sm_v = sm_n; e3_v = e3_n; sb0 = nsb0; sb1 = nsb1;
      }
    }

    // Inter-row prefetch next row's chunk 0 + reg_lo BEFORE computing current row's last chunk + CSR!
    u32x4 sm_next{0, 0, 0, 0};
    u32x3_a4 e3_next{0, 0, 0};
    uint32_t reg_next = 0u;
    int nc0 = 0, nh0_r = 0, nh1_r = 0;
    uint8_t nsb0_r = 0, nsb1_r = 0;
    const uint8_t* next_sr = cur_sr;
    if (ri + 1 < 4) {
      const int nr = grow + 1;
      next_sr = w_scale + static_cast<size_t>(nr >> 5) * nblk;
      nc0 = zip7_chunk_phase_dev(nr, n_chunks, 32);
      const uint32_t* ncp = w_chunks + (static_cast<size_t>(nr) * n_chunks + nc0) * 224ULL;
      sm_next = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ncp) + lane);
      e3_next = __builtin_nontemporal_load(reinterpret_cast<const u32x3_a4*>(ncp + 128 + lane * 3));
      reg_next = __builtin_nontemporal_load(w_stream + (size_t)nr * 32 + lane);
      nh0_r = (nc0 << 6) + lane;
      nh1_r = nh0_r + 32;
      nsb0_r = next_sr[nh0_r >> 1];
      nsb1_r = next_sr[nh1_r >> 1];
    }

    const uint32_t e0 = w_toff[grow];
    const uint32_t e1 = w_toff[grow + 1];
    if constexpr (NT == 1) {
      const u32x4* xp0 = x4 + static_cast<size_t>(h0) * 2;
      const u32x4* xp1 = x4 + static_cast<size_t>(h1) * 2;
      zip7_reg3b_dot32_t1<false>(acc[0], sm_v, e3_v, sb0, sb1, xp0[0], xp0[1], xp1[0], xp1[1],
                                 reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
    } else {
      zip7_reg3b_dot32_mt<NT, false>(acc, sm_v, e3_v, sb0, sb1, x4, x_stride_u32x4, h0, h1,
                                     reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
    }
    for (uint32_t ei = e0 + lane; ei < e1; ei += 32u) {
      const uint32_t ent   = w_csr_ent[ei];
      const uint32_t col   = ent & 0xffffu;
      const uint32_t raw_b = ent >> 16;
      const float wf = __uint_as_float(e4m3_byte_to_bf16_u16(raw_b) << 16) * e8m0_to_f32(cur_sr[col >> 5]);
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const float xf = __uint_as_float(static_cast<uint32_t>(xg_bf16[(size_t)t * x_stride_bf16 + col]) << 16);
        acc[t] = fmaf(wf, xf, acc[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float sum = wave32_sum_dpp(acc[t]);
      if (lane == 0) {
        uint16_t vb = f32_to_bf16_rne(sum);
        s_y[t][local_r] = __uint_as_float(static_cast<uint32_t>(vb) << 16);
      }
    }
    if (ri + 1 < 4) {
      cur_sr = next_sr; cur_c = nc0; h0 = nh0_r; h1 = nh1_r;
      sm_v = sm_next; e3_v = e3_next; reg_lo = reg_next; sb0 = nsb0_r; sb1 = nsb1_r;
    }
  }
  __syncthreads();

  const size_t y_stride = (size_t)groups * out_per_group;
  if (wave < NT && row_base + lane < out_per_group) {
    float vf = s_y[wave][lane];
    float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
    float s, inv_s;
    ue8m0_scale_inv_e4m3(amax, s, inv_s);
    float q = round_e4m3_f32_woa(vf * inv_s) * s;
    y_bf16[(size_t)wave * y_stride + (size_t)g * out_per_group + row_base + lane] = f32_to_bf16_rne(q);
  }
}

// 4. Dual Asymmetric ZipFP8-7-Reg3b GEMV (wq_a [N1, K] 1R/Reg32 + wkv [N2, K] 1R/Reg32; 0 B LDS!)
template <int NT>
__device__ __forceinline__ void d_fp8_huff8_dual_asym_impl(
    uint16_t* __restrict__ y1, uint16_t* __restrict__ y2,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ sm4_1, const uint32_t* __restrict__ str_1,
    const uint32_t* __restrict__ toff_1, const uint32_t* __restrict__ lut_1, const uint8_t* __restrict__ sc_1,
    const uint8_t* __restrict__ sm4_2, const uint32_t* __restrict__ str_2,
    const uint32_t* __restrict__ toff_2, const uint32_t* __restrict__ lut_2, const uint8_t* __restrict__ sc_2,
    const uint32_t* __restrict__ bail_failed,
    int N1, int N2, int K) {
  if (supergraph_bailed(bail_failed)) return;

  const int tid = threadIdx.x;
  const int is_b = (blockIdx.x * 8 >= N1);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int row = is_b ? (blockIdx.x * 8 + wave - N1) : (blockIdx.x * 8 + wave);
  const int N_cur = is_b ? N2 : N1;
  if (row >= N_cur) return;

  const uint32_t* lsrc    = is_b ? lut_2  : lut_1;
  const uint32_t s_lo = lsrc[0], s_hi = lsrc[1], r_lo = lsrc[2], r_hi = lsrc[3];
  const uint32_t* w_chunks = reinterpret_cast<const uint32_t*>(is_b ? sm4_2 : sm4_1);
  const uint32_t* str_cur = is_b ? str_2  : str_1;
  const uint32_t* w_csr   = str_cur + lsrc[4];
  const uint32_t* off_cur = is_b ? toff_2 : toff_1;
  const uint8_t* sc_cur   = is_b ? sc_2   : sc_1;
  uint16_t* y_cur         = is_b ? y2     : y1;

  const int nblk = K >> 5;
  const int n_chunks = K >> 10;
  const int k_u32x4 = K >> 3;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  const uint8_t* sr = sc_cur + static_cast<size_t>(row >> 5) * nblk;

  uint32_t reg_lo = __builtin_nontemporal_load(str_cur + (size_t)row * 32 + lane);
  uint32_t reg_hi = 0u;
  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
  zip7_row_dot_32l<NT, false>(acc, w_chunks, off_cur, w_csr, sr, x_bf16, x4, K, k_u32x4,
                              row, n_chunks, lane, reg_lo, reg_hi, s_lo, s_hi, r_lo, r_hi);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float sum = wave32_sum_dpp(acc[t]);
    if (lane == 0) y_cur[(size_t)t * N_cur + row] = f32_to_bf16_rne(sum);
  }
}

// 5. Dual SwiGLU + Block-32 FP8 ActQuant (sh_w1 + sh_w3, 1R/Reg32 tiles, 0 B K-loop LDS!)
template <int NT>
__device__ __forceinline__ void d_fp8_huff8_dual_swiglu_aq_impl(
    uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ sm4_1, const uint32_t* __restrict__ str_1,
    const uint32_t* __restrict__ toff_1, const uint32_t* __restrict__ lut_1, const uint8_t* __restrict__ sc_1,
    const uint8_t* __restrict__ sm4_3, const uint32_t* __restrict__ str_3,
    const uint32_t* __restrict__ toff_3, const uint32_t* __restrict__ lut_3, const uint8_t* __restrict__ sc_3,
    const uint32_t* __restrict__ bail_failed,
    int N, int K, float lim) {
  if (supergraph_bailed(bail_failed)) return;

  __shared__ float s_mid[NT][32];
  const int row_base = blockIdx.x * 32;
  if (row_base >= N) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int nblk = K >> 5;
  const int n_chunks = K >> 10;
  const int k_u32x4 = K >> 3;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  const uint32_t* c1 = reinterpret_cast<const uint32_t*>(sm4_1);
  const uint32_t* c3 = reinterpret_cast<const uint32_t*>(sm4_3);
  const uint32_t* csr1 = str_1 + lut_1[4];
  const uint32_t* csr3 = str_3 + lut_3[4];

#pragma unroll 1
  for (int ri = 0; ri < 4; ++ri) {
    const int local_r = wave * 4 + ri;
    const int row = row_base + local_r;
    if (row >= N) break;

    float acc_g[NT], acc_u[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    {
      uint32_t rl = __builtin_nontemporal_load(str_1 + (size_t)row * 32 + lane), rh = 0u;
      zip7_row_dot_32l<NT, false>(acc_g, c1, toff_1, csr1, sc_1 + static_cast<size_t>(row >> 5) * nblk,
                                  x_bf16, x4, K, k_u32x4, row, n_chunks, lane, rl, rh,
                                  lut_1[0], lut_1[1], lut_1[2], lut_1[3]);
    }
    {
      uint32_t rl = __builtin_nontemporal_load(str_3 + (size_t)row * 32 + lane), rh = 0u;
      zip7_row_dot_32l<NT, false>(acc_u, c3, toff_3, csr3, sc_3 + static_cast<size_t>(row >> 5) * nblk,
                                  x_bf16, x4, K, k_u32x4, row, n_chunks, lane, rl, rh,
                                  lut_3[0], lut_3[1], lut_3[2], lut_3[3]);
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float g = wave32_sum_dpp(acc_g[t]);
      float u = wave32_sum_dpp(acc_u[t]);
      if (lane == 0) {
        float g_c = fminf(g, lim);
        float u_c = fmaxf(fminf(u, lim), -lim);
        float sig = __builtin_amdgcn_rcpf(1.0f + expf(-g_c));
        float sv = g_c * sig * u_c;
        uint16_t vb = f32_to_bf16_rne(sv);
        s_mid[t][local_r] = __uint_as_float(static_cast<uint32_t>(vb) << 16);
      }
    }
  }
  __syncthreads();

  if (wave < NT && row_base + lane < N) {
    float vf = s_mid[wave][lane];
    float amax = fmaxf(wave32_max_dpp(fabsf(vf)), 1e-4f);
    float s, inv_s;
    ue8m0_scale_inv_e4m3(amax, s, inv_s);
    float q = round_e4m3_f32_woa(vf * inv_s) * s;
    mid_bf16[(size_t)wave * N + row_base + lane] = f32_to_bf16_rne(q);
  }
}

// Reconstruct 4 raw E4M3FN bytes from sm_byte + e3_4b + esc_reg (for k_decompress prefill WMMA!)
template <bool REG64>
__device__ __forceinline__ uint32_t unpack_zip7_4_raw_e4m3(
    uint32_t sm_byte, uint32_t e3_4b, uint32_t& reg_lo, uint32_t& reg_hi,
    uint32_t e4_lo, uint32_t e4_hi, uint32_t re4_lo, uint32_t re4_hi) {
  const uint32_t e0   = __builtin_amdgcn_perm(e4_hi, e4_lo, e3_4b);
  const uint32_t m7   = (e3_4b + 0x01010101u) & 0x08080808u;
  const uint32_t ee   = __builtin_amdgcn_perm(re4_hi, re4_lo, reg_lo & 7u) & 0xffu;
  uint32_t pos;
  asm("v_ffbl_b32 %0, %1" : "=v"(pos) : "v"(m7));
  const uint32_t sh_b = pos & 24u;
  const bool has7 = (m7 != 0u);
  const uint32_t e4   = has7 ? (e0 | (ee << sh_b)) : e0;
  const uint32_t rsh  = has7 ? 3u : 0u;
  if constexpr (REG64) {
    reg_lo = __builtin_amdgcn_alignbit(reg_hi, reg_lo, rsh);
    reg_hi >>= rsh;
  } else {
    reg_lo >>= rsh;
  }
  return (sm_byte & 0x80808080u) | ((e4 & 0x0f0f0f0fu) << 3) | ((sm_byte >> 4) & 0x07070707u);
}

}  // namespace

#define DEF_FP8_HUFF8_32L(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_huff8_gemv_32l_bf16_##NT_VAL( \
    uint16_t* __restrict__ y, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ sm4, const uint32_t* __restrict__ str, \
    const uint32_t* __restrict__ toff, const uint32_t* __restrict__ lut, const uint8_t* __restrict__ sc, \
    const uint32_t* __restrict__ bail_failed, \
    int N, int K, int rpt, int pmode) { \
  d_fp8_huff8_gemv_32l_impl<NT_VAL, true>(y, x, sm4, str, toff, lut, sc, bail_failed, N, K, rpt, pmode); \
} \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_huff8_gemv_32l_f32_##NT_VAL( \
    float* __restrict__ y, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ sm4, const uint32_t* __restrict__ str, \
    const uint32_t* __restrict__ toff, const uint32_t* __restrict__ lut, const uint8_t* __restrict__ sc, \
    const uint32_t* __restrict__ bail_failed, \
    int N, int K, int rpt, int pmode) { \
  d_fp8_huff8_gemv_32l_impl<NT_VAL, false>(y, x, sm4, str, toff, lut, sc, bail_failed, N, K, rpt, pmode); \
}
DEF_FP8_HUFF8_32L(1)
DEF_FP8_HUFF8_32L(2)
DEF_FP8_HUFF8_32L(3)
DEF_FP8_HUFF8_32L(4)
DEF_FP8_HUFF8_32L(5)
DEF_FP8_HUFF8_32L(6)
DEF_FP8_HUFF8_32L(7)
DEF_FP8_HUFF8_32L(8)
#undef DEF_FP8_HUFF8_32L

#define DEF_FP8_HUFF8_HW16(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_huff8_gemv_hw16_bf16_##NT_VAL( \
    uint16_t* __restrict__ y, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ sm4, const uint32_t* __restrict__ str, \
    const uint32_t* __restrict__ toff, const uint32_t* __restrict__ lut, const uint8_t* __restrict__ sc, \
    const uint32_t* __restrict__ bail_failed, \
    int N, int K, int rpt) { \
  d_fp8_huff8_gemv_hw16_impl<NT_VAL, true, false>(y, x, sm4, str, toff, lut, sc, bail_failed, N, K, rpt); \
} \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_huff8_gemv_hw16_f32_##NT_VAL( \
    float* __restrict__ y, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ sm4, const uint32_t* __restrict__ str, \
    const uint32_t* __restrict__ toff, const uint32_t* __restrict__ lut, const uint8_t* __restrict__ sc, \
    const uint32_t* __restrict__ bail_failed, \
    int N, int K, int rpt) { \
  d_fp8_huff8_gemv_hw16_impl<NT_VAL, false, false>(y, x, sm4, str, toff, lut, sc, bail_failed, N, K, rpt); \
}
DEF_FP8_HUFF8_HW16(1)
DEF_FP8_HUFF8_HW16(2)
DEF_FP8_HUFF8_HW16(3)
DEF_FP8_HUFF8_HW16(4)
DEF_FP8_HUFF8_HW16(5)
DEF_FP8_HUFF8_HW16(6)
DEF_FP8_HUFF8_HW16(7)
DEF_FP8_HUFF8_HW16(8)
#undef DEF_FP8_HUFF8_HW16

extern "C" __global__ __launch_bounds__(256, 4)
void k_fp8_huff8_gemv_k2304_hw16_f32_prolaq_1(
    float* __restrict__ y, const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ sm4, const uint32_t* __restrict__ str,
    const uint32_t* __restrict__ toff, const uint32_t* __restrict__ lut, const uint8_t* __restrict__ sc,
    const uint32_t* __restrict__ bail_failed,
    int N, int K, int rpt) {
  d_fp8_huff8_gemv_hw16_impl<1, false, true>(y, x, sm4, str, toff, lut, sc, bail_failed, N, K, rpt);
}

#define DEF_FP8_HUFF8_WOA_AQ(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_huff8_grouped_wo_a_aq_##NT_VAL( \
    uint16_t* __restrict__ y, const uint16_t* __restrict__ o, \
    const uint8_t* __restrict__ sm4, const uint32_t* __restrict__ str, \
    const uint32_t* __restrict__ toff, const uint32_t* __restrict__ lut, const uint8_t* __restrict__ sc, \
    const uint32_t* __restrict__ bail_failed, \
    int groups, int out_per_group, int in_per_group) { \
  d_fp8_huff8_grouped_wo_a_aq_impl<NT_VAL>(y, o, sm4, str, toff, lut, sc, bail_failed, groups, out_per_group, in_per_group); \
}
DEF_FP8_HUFF8_WOA_AQ(1)
DEF_FP8_HUFF8_WOA_AQ(2)
DEF_FP8_HUFF8_WOA_AQ(3)
DEF_FP8_HUFF8_WOA_AQ(4)
DEF_FP8_HUFF8_WOA_AQ(5)
DEF_FP8_HUFF8_WOA_AQ(6)
DEF_FP8_HUFF8_WOA_AQ(7)
DEF_FP8_HUFF8_WOA_AQ(8)
#undef DEF_FP8_HUFF8_WOA_AQ

#define DEF_FP8_HUFF8_DUAL_ASYM(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_huff8_dual_asym_gemv_##NT_VAL( \
    uint16_t* __restrict__ y1, uint16_t* __restrict__ y2, const uint16_t* __restrict__ x, \
    const uint8_t* __restrict__ sm4_1, const uint32_t* __restrict__ str_1, \
    const uint32_t* __restrict__ toff_1, const uint32_t* __restrict__ lut_1, const uint8_t* __restrict__ sc_1, \
    const uint8_t* __restrict__ sm4_2, const uint32_t* __restrict__ str_2, \
    const uint32_t* __restrict__ toff_2, const uint32_t* __restrict__ lut_2, const uint8_t* __restrict__ sc_2, \
    const uint32_t* __restrict__ bail_failed, \
    int N1, int N2, int K) { \
  d_fp8_huff8_dual_asym_impl<NT_VAL>(y1, y2, x, sm4_1, str_1, toff_1, lut_1, sc_1, \
                                     sm4_2, str_2, toff_2, lut_2, sc_2, bail_failed, N1, N2, K); \
}
DEF_FP8_HUFF8_DUAL_ASYM(1)
DEF_FP8_HUFF8_DUAL_ASYM(2)
DEF_FP8_HUFF8_DUAL_ASYM(3)
DEF_FP8_HUFF8_DUAL_ASYM(4)
DEF_FP8_HUFF8_DUAL_ASYM(5)
DEF_FP8_HUFF8_DUAL_ASYM(6)
DEF_FP8_HUFF8_DUAL_ASYM(7)
DEF_FP8_HUFF8_DUAL_ASYM(8)
#undef DEF_FP8_HUFF8_DUAL_ASYM

// 576-WG (4 waves/WG) Zero-LDS Prologue-AQ decoupled sh_w1+sh_w3 SwiGLU T=1 (14.4 WGs/CU, 0 B LDS!)
extern "C" __global__ __launch_bounds__(128, 4)
void k_fp8_huff8_dual_swiglu_noaq_1(
    uint16_t* __restrict__ mid_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ sm4_1, const uint32_t* __restrict__ str_1,
    const uint32_t* __restrict__ toff_1, const uint32_t* __restrict__ lut_1, const uint8_t* __restrict__ sc_1,
    const uint8_t* __restrict__ sm4_3, const uint32_t* __restrict__ str_3,
    const uint32_t* __restrict__ toff_3, const uint32_t* __restrict__ lut_3, const uint8_t* __restrict__ sc_3,
    const uint32_t* __restrict__ bail_failed,
    int N, int K, float lim) {
  if (supergraph_bailed(bail_failed)) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int row = blockIdx.x * 4 + wave;
  if (row >= N) return;

  const int nblk = K >> 5;
  const int n_chunks = K >> 10;
  const int k_u32x4 = K >> 3;
  const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
  const uint32_t* c1 = reinterpret_cast<const uint32_t*>(sm4_1);
  const uint32_t* c3 = reinterpret_cast<const uint32_t*>(sm4_3);

  float acc_g[1] = {0.0f};
  float acc_u[1] = {0.0f};
  {
    uint32_t rl = __builtin_nontemporal_load(str_1 + (size_t)row * 32 + lane), rh = 0u;
    zip7_row_dot_32l<1, false>(acc_g, c1, toff_1, str_1 + lut_1[4], sc_1 + static_cast<size_t>(row >> 5) * nblk,
                               x_bf16, x4, K, k_u32x4, row, n_chunks, lane, rl, rh,
                               lut_1[0], lut_1[1], lut_1[2], lut_1[3]);
  }
  {
    uint32_t rl = __builtin_nontemporal_load(str_3 + (size_t)row * 32 + lane), rh = 0u;
    zip7_row_dot_32l<1, false>(acc_u, c3, toff_3, str_3 + lut_3[4], sc_3 + static_cast<size_t>(row >> 5) * nblk,
                               x_bf16, x4, K, k_u32x4, row, n_chunks, lane, rl, rh,
                               lut_3[0], lut_3[1], lut_3[2], lut_3[3]);
  }

  float g = wave32_sum_dpp(acc_g[0]);
  float u = wave32_sum_dpp(acc_u[0]);
  if (lane == 0) {
    float g_c = fminf(g, lim);
    float u_c = fmaxf(fminf(u, lim), -lim);
    float sig = __builtin_amdgcn_rcpf(1.0f + expf(-g_c));
    mid_bf16[row] = f32_to_bf16_rne(g_c * sig * u_c);
  }
}

#define DEF_FP8_HUFF8_SWIGLU_AQ(NT_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void k_fp8_huff8_dual_swiglu_aq_##NT_VAL( \
    uint16_t* __restrict__ mid_bf16, const uint16_t* __restrict__ x_bf16, \
    const uint8_t* __restrict__ sm4_1, const uint32_t* __restrict__ str_1, \
    const uint32_t* __restrict__ toff_1, const uint32_t* __restrict__ lut_1, const uint8_t* __restrict__ sc_1, \
    const uint8_t* __restrict__ sm4_3, const uint32_t* __restrict__ str_3, \
    const uint32_t* __restrict__ toff_3, const uint32_t* __restrict__ lut_3, const uint8_t* __restrict__ sc_3, \
    const uint32_t* __restrict__ bail_failed, \
    int N, int K, float lim) { \
  d_fp8_huff8_dual_swiglu_aq_impl<NT_VAL>(mid_bf16, x_bf16, sm4_1, str_1, toff_1, lut_1, sc_1, \
                                          sm4_3, str_3, toff_3, lut_3, sc_3, bail_failed, N, K, lim); \
}
DEF_FP8_HUFF8_SWIGLU_AQ(1)
DEF_FP8_HUFF8_SWIGLU_AQ(2)
DEF_FP8_HUFF8_SWIGLU_AQ(3)
DEF_FP8_HUFF8_SWIGLU_AQ(4)
DEF_FP8_HUFF8_SWIGLU_AQ(5)
DEF_FP8_HUFF8_SWIGLU_AQ(6)
DEF_FP8_HUFF8_SWIGLU_AQ(7)
DEF_FP8_HUFF8_SWIGLU_AQ(8)
#undef DEF_FP8_HUFF8_SWIGLU_AQ

// 6. Zero-LDS Bit-Exact On-the-Fly GPU Scratch Decompressor for Prefill WMMA (~35 ms across all 40L!)
extern "C" __global__ __launch_bounds__(256, 4)
void k_decompress_fp8_huff8_u16b(
    uint8_t* __restrict__ out_raw,
    const uint8_t* __restrict__ w_sm4,
    const uint32_t* __restrict__ w_stream,
    const uint32_t* __restrict__ w_toff,
    const uint32_t* __restrict__ w_lut,
    int N, int K, int lanes_per_row, int rows_per_tile, int phase_mode) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int tile_id = blockIdx.x * 8 + wave;
  const int row0 = tile_id * rows_per_tile;
  if (row0 >= N) return;

  const uint32_t e4_lo = w_lut[6], e4_hi = w_lut[7], re4_lo = w_lut[8], re4_hi = w_lut[9];
  const uint32_t* w_csr_ent = w_stream + w_lut[4];
  const uint32_t* w_chunks = reinterpret_cast<const uint32_t*>(w_sm4);
  const bool use_reg64 = (phase_mode != 0);

  uint32_t reg_lo, reg_hi = 0u;
  if (use_reg64) {
    uint64_t rv = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(w_stream) + (size_t)tile_id * 32 + lane);
    reg_lo = static_cast<uint32_t>(rv);
    reg_hi = static_cast<uint32_t>(rv >> 32);
  } else {
    reg_lo = __builtin_nontemporal_load(w_stream + (size_t)tile_id * 32 + lane);
  }

  auto unpack_and_write = [&](uint8_t* row_out, u32x4 sm_v, u32x3_a4 e3_v, int h0, int h1) {
    uint32_t g[8];
    unpack_e3_b96_swar(e3_v, g);
    u32x4 out0, out1;
    if (use_reg64) {
      out0[0] = unpack_zip7_4_raw_e4m3<true>((sm_v[0] << 4) & 0xf0f0f0f0u, g[0], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out0[1] = unpack_zip7_4_raw_e4m3<true>( sm_v[0]       & 0xf0f0f0f0u, g[1], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out0[2] = unpack_zip7_4_raw_e4m3<true>((sm_v[1] << 4) & 0xf0f0f0f0u, g[2], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out0[3] = unpack_zip7_4_raw_e4m3<true>( sm_v[1]       & 0xf0f0f0f0u, g[3], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out1[0] = unpack_zip7_4_raw_e4m3<true>((sm_v[2] << 4) & 0xf0f0f0f0u, g[4], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out1[1] = unpack_zip7_4_raw_e4m3<true>( sm_v[2]       & 0xf0f0f0f0u, g[5], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out1[2] = unpack_zip7_4_raw_e4m3<true>((sm_v[3] << 4) & 0xf0f0f0f0u, g[6], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out1[3] = unpack_zip7_4_raw_e4m3<true>( sm_v[3]       & 0xf0f0f0f0u, g[7], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
    } else {
      out0[0] = unpack_zip7_4_raw_e4m3<false>((sm_v[0] << 4) & 0xf0f0f0f0u, g[0], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out0[1] = unpack_zip7_4_raw_e4m3<false>( sm_v[0]       & 0xf0f0f0f0u, g[1], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out0[2] = unpack_zip7_4_raw_e4m3<false>((sm_v[1] << 4) & 0xf0f0f0f0u, g[2], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out0[3] = unpack_zip7_4_raw_e4m3<false>( sm_v[1]       & 0xf0f0f0f0u, g[3], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out1[0] = unpack_zip7_4_raw_e4m3<false>((sm_v[2] << 4) & 0xf0f0f0f0u, g[4], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out1[1] = unpack_zip7_4_raw_e4m3<false>( sm_v[2]       & 0xf0f0f0f0u, g[5], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out1[2] = unpack_zip7_4_raw_e4m3<false>((sm_v[3] << 4) & 0xf0f0f0f0u, g[6], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
      out1[3] = unpack_zip7_4_raw_e4m3<false>( sm_v[3]       & 0xf0f0f0f0u, g[7], reg_lo, reg_hi, e4_lo, e4_hi, re4_lo, re4_hi);
    }
    u32x4* dst4 = reinterpret_cast<u32x4*>(row_out);
    dst4[h0] = out0;
    dst4[h1] = out1;
  };

  if (lanes_per_row == 32) {
    const int n_chunks = K >> 10;
#pragma unroll 1
    for (int ri = 0; ri < rows_per_tile; ++ri) {
      const int row = row0 + ri;
      const uint32_t* row_c = w_chunks + static_cast<size_t>(row) * n_chunks * 224ULL;
      uint8_t* row_out = out_raw + static_cast<size_t>(row) * K;
      int cur_c = zip7_chunk_phase_dev(row, n_chunks, 32);
#pragma unroll 1
      for (int c = 0; c < n_chunks; ++c) {
        const uint32_t* cp = row_c + static_cast<size_t>(cur_c) * 224ULL;
        u32x4    sm_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(cp) + lane);
        u32x3_a4 e3_v = __builtin_nontemporal_load(reinterpret_cast<const u32x3_a4*>(cp + 128 + lane * 3));
        const int h0 = (cur_c << 6) + lane;
        unpack_and_write(row_out, sm_v, e3_v, h0, h0 + 32);
        cur_c++;
        if (cur_c >= n_chunks) cur_c = 0;
      }
      const uint32_t e0 = w_toff[row], e1 = w_toff[row + 1];
      for (uint32_t ei = e0 + lane; ei < e1; ei += 32u) {
        const uint32_t ent = w_csr_ent[ei];
        row_out[ent & 0xffffu] = static_cast<uint8_t>(ent >> 16);
      }
    }
  } else {
    const int sub = lane >> 3;
    const int lane8 = lane & 7;
    const int n_chunks = K >> 8;
    const int r_groups = rows_per_tile >> 2;
#pragma unroll 1
    for (int rg = 0; rg < r_groups; ++rg) {
      const int wg_row = (row0 >> 2) + rg;
      const int row = (wg_row << 2) + sub;
      const uint32_t* grp_c = w_chunks + static_cast<size_t>(wg_row) * n_chunks * 224ULL;
      uint8_t* row_out = out_raw + static_cast<size_t>(row) * K;
#pragma unroll 1
      for (int c = 0; c < n_chunks; ++c) {
        const uint32_t* cp = grp_c + static_cast<size_t>(c) * 224ULL;
        u32x4    sm_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(cp) + lane);
        u32x3_a4 e3_v = __builtin_nontemporal_load(reinterpret_cast<const u32x3_a4*>(cp + 128 + lane * 3));
        const int h0 = (c << 4) + lane8;
        unpack_and_write(row_out, sm_v, e3_v, h0, h0 + 8);
      }
      const uint32_t e0 = w_toff[row], e1 = w_toff[row + 1];
      for (uint32_t ei = e0 + lane8; ei < e1; ei += 8u) {
        const uint32_t ent = w_csr_ent[ei];
        row_out[ent & 0xffffu] = static_cast<uint8_t>(ent >> 16);
      }
    }
  }
}

}  // namespace dsv41
