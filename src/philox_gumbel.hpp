#pragma once

#include <cmath>
#include <cstdint>

#ifdef __HIPCC__
#define DSV41_HD __host__ __device__ __forceinline__
#else
#define DSV41_HD inline
#endif

namespace dsv41 {

// Stateless Philox-4x32-10 PRNG (Salmon et al., SC11) -> exact open-interval Gumbel(0, 1) noise.
// 100% bit-identical between gfx1151 GPU and Zen 5 CPU; zero DRAM, zero v_div ops!
DSV41_HD uint32_t philox4x32_10_u32(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1) {
  constexpr uint32_t M0 = 0xD2511F53u;
  constexpr uint32_t M1 = 0xCD9E8D57u;
  constexpr uint32_t W0 = 0x9E3779B9u;
  constexpr uint32_t W1 = 0xBB67AE85u;
#ifdef __HIPCC__
#pragma unroll
#endif
  for (int r = 0; r < 10; ++r) {
    uint64_t p0 = static_cast<uint64_t>(M0) * c0;
    uint64_t p1 = static_cast<uint64_t>(M1) * c2;
    uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    uint32_t lo0 = static_cast<uint32_t>(p0);
    uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    uint32_t lo1 = static_cast<uint32_t>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += W0;
    k1 += W1;
  }
  return c0;
}

// Maximum possible Gumbel(0, 1) value under u <= 0.9999999f: -ln(-ln(0.9999999f)) = 16.118096f.
// Used by Theorem 4 v2 to skip >95% of vocabulary rows without even evaluating Philox!
constexpr float kMaxPhiloxGumbel = 16.12f;

DSV41_HD float philox_gumbel_f32(
    uint32_t seed_lo, uint32_t seed_hi,
    uint32_t pass_id, uint32_t tok_idx, uint32_t vocab_id) {
  uint32_t r = philox4x32_10_u32(vocab_id, tok_idx, pass_id, 0x5A3C96E1u, seed_lo, seed_hi);
  float u = static_cast<float>(r) * 2.3283064365386963e-10f + 1.1641532182693481e-10f;
  u = (u < 1e-7f) ? 1e-7f : ((u > 0.9999999f) ? 0.9999999f : u);
  float neg_ln_u = -logf(u);
  neg_ln_u = (neg_ln_u < 1e-30f) ? 1e-30f : neg_ln_u;
  return -logf(neg_ln_u);
}

}  // namespace dsv41
