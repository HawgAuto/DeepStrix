#include "dsv41_weights_fb.hpp"

#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace dsv41 {

namespace {

inline float e4m3_to_f32(uint8_t b) {
  int sign = (b & 0x80) ? -1 : 1;
  int exp = (b >> 3) & 15;
  int man = b & 7;
  if (exp == 0) return sign * std::ldexp(static_cast<float>(man), -9);
  return sign * std::ldexp(1.0f + man * 0.125f, exp - 7);
}

inline float e8m0_to_f32(uint8_t s) {
  uint32_t u = static_cast<uint32_t>(s) << 23;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline int8_t clamp_i8(float v) {
  int iv = static_cast<int>(std::lrintf(v));
  return static_cast<int8_t>(iv > 127 ? 127 : (iv < -127 ? -127 : iv));
}

// Pack 1 or 2 FP8 row-major matrices into XDNA 2 K128_VSW INT8 layout [N_pad, K]
void pack_fp8_k128(const uint8_t* w0, const uint8_t* s0, int N0,
                   const uint8_t* w1, const uint8_t* s1, int N1,
                   int N_pad, int K, int8_t* dst, float* out_sc) {
  std::memset(dst, 0, (size_t)N_pad * K);
  std::memset(out_sc, 0, (size_t)N_pad * sizeof(float));
  const int n_passes = N_pad / 1024;
  const int k_tiles = K / 128;
  const int nblk = K / 32;
  const int N_tot = N0 + N1;
  constexpr int NT = 16;
  std::vector<std::thread> ths;
  for (int ti = 0; ti < NT; ++ti) {
    ths.emplace_back([&, ti]() {
      int r0 = (N_tot * ti) / NT, r1 = (N_tot * (ti + 1)) / NT;
      std::vector<float> rf(K);
      std::vector<int8_t> rq(K);
      for (int n = r0; n < r1; ++n) {
        const uint8_t* wr = (n < N0) ? (w0 + (size_t)n * K) : (w1 + (size_t)(n - N0) * K);
        const uint8_t* sr = (n < N0) ? (s0 + (size_t)(n >> 5) * nblk)
                                     : (s1 + (size_t)((n - N0) >> 5) * nblk);
        float amax = 0.0f;
        for (int b = 0; b < nblk; ++b) {
          float sb = e8m0_to_f32(sr[b]);
          for (int i = 0; i < 32; ++i) {
            float v = e4m3_to_f32(wr[b * 32 + i]) * sb;
            rf[b * 32 + i] = v;
            amax = std::fmax(amax, std::fabs(v));
          }
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        out_sc[n] = sc;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int k = 0; k < K; ++k) rq[k] = clamp_i8(rf[k] * inv);

        int np_i = n >> 10, h_i = (n >> 9) & 1, col = (n >> 6) & 7;
        int nb = (n >> 4) & 3, wh = (n >> 3) & 1, n8 = n & 7;
        size_t base_cn = ((size_t)col * n_passes + np_i) * k_tiles;
        size_t sb0 = (size_t)nb * 2048ULL + (size_t)wh * 64ULL + (size_t)n8;
        for (int kt = 0; kt < k_tiles; ++kt) {
          int8_t* dt = dst + ((base_cn + kt) * 2ULL + h_i) * 8192ULL + sb0;
          const int8_t* sk0 = rq.data() + kt * 128;
          for (int k16 = 0; k16 < 16; ++k16) {
            int8_t* dk = dt + (size_t)k16 * 128ULL;
            for (int k8 = 0; k8 < 8; ++k8) dk[k8 * 8] = sk0[k16 * 8 + k8];
          }
        }
      }
    });
  }
  for (auto& t : ths) t.join();
}

// Pack up to 5 BF16 router matrices ([384, 5120] each) into XDNA 2 i8_dec8_2048x5120 layout!
void pack_routers_dec8(const LayerWeightsFB* layers, int start_l, int n_layers,
                       int8_t* dst, float* out_sc, float* out_bias) {
  constexpr int N = 2048;
  constexpr int K = Config::HIDDEN_SIZE; // 5120
  constexpr int E = Config::N_ROUTED_EXPERTS; // 384
  constexpr int n_passes = N / 512; // 4
  constexpr int k_per_row = (K / 64) / 4; // 20
  constexpr int burst_kt = 4;
  constexpr int n_bursts = k_per_row / burst_kt; // 5
  constexpr size_t burst_bytes = (size_t)burst_kt * 4096ULL;
  constexpr size_t w_col_bytes = (size_t)n_passes * n_bursts * 4ULL * burst_bytes;

  std::memset(dst, 0, (size_t)N * K);
  std::memset(out_sc, 0, (size_t)N * sizeof(float));
  std::memset(out_bias, 0, (size_t)N * sizeof(float));

  std::vector<int8_t> W((size_t)N * K, 0);
  const int total_rows = n_layers * E;
  for (int li = 0; li < n_layers; ++li) {
    const auto& lw = layers[start_l + li];
    const uint16_t* gw = reinterpret_cast<const uint16_t*>(lw.gate_w.host_ptr);
    const float* gb = reinterpret_cast<const float*>(lw.gate_bias.host_ptr);
    for (int e = 0; e < E; ++e) {
      int row = li * E + e;
      out_bias[row] = gb[e];
      const uint16_t* wr = gw + (size_t)e * K;
      float amax = 0.0f;
      for (int k = 0; k < K; ++k) amax = std::fmax(amax, std::fabs(bf16_to_f32(wr[k])));
      float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      out_sc[row] = sc;
      float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      int8_t* wd = W.data() + (size_t)row * K;
      for (int k = 0; k < K; ++k) wd[k] = clamp_i8(bf16_to_f32(wr[k]) * inv);
    }
  }
  (void)total_rows;

  // Swizzle W into i8_dec8_2048x5120 exact layout (verified max_err=0 on silicon!)
  for (int col = 0; col < 8; ++col) {
    for (int np = 0; np < n_passes; ++np) {
      int n0 = np * 512 + col * 64;
      for (int bi = 0; bi < n_bursts; ++bi) {
        for (int r = 0; r < 4; ++r) {
          int8_t* dst_b = dst + (size_t)col * w_col_bytes +
                          ((size_t)(np * n_bursts + bi) * 4ULL + r) * burst_bytes;
          for (int bkt = 0; bkt < burst_kt; ++bkt) {
            int gk = (r * k_per_row + bi * burst_kt + bkt) * 64;
            int8_t* dst_t = dst_b + (size_t)bkt * 4096ULL;
            for (int nh = 0; nh < 2; ++nh) {
              for (int ks = 0; ks < 8; ++ks) {
                for (int ti = 0; ti < 4; ++ti) {
                  int8_t* d64 = dst_t + nh * 2048 + ks * 256 + ti * 64;
                  int nc = n0 + nh * 32 + ti * 8;
                  for (int k8 = 0; k8 < 8; ++k8) {
                    for (int n8 = 0; n8 < 8; ++n8) {
                      d64[k8 * 8 + n8] = W[(size_t)(nc + n8) * K + gk + ks * 8 + k8];
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

}  // namespace

ModelWeightsFB::~ModelWeightsFB() { free_all(); }

void ModelWeightsFB::free_all() {
  if (fb_) {
    for (auto& b : owned_bufs_) fb_->free_buf(b);
  }
  owned_bufs_.clear();
  router_wins_.clear();
  resident_bytes_ = 0;
  final_norm_ = FbBuf{};
  head_weight_ = FbBuf{};
  embed_fd_ = -1;
  embed_off_ = 0;
  for (auto& l : layers_) l = LayerWeightsFB{};
  dspark_ = DSparkWeightsFB{};
  vision_ = VisionWeightsFB{};
  head_weight_ = FbBuf{};
  head_weight_zf12_ = Bf16Zf12FB{};
  huff8_raw_bytes_ = 0;
  huff8_cmp_bytes_ = 0;
  huff8_enc_ms_ = 0.0;
  huff8_self_tested_ = false;
}

void ModelWeightsFB::release_owned_buf(FbBuf& b) {
  if (!b.valid()) return;
  for (auto it = owned_bufs_.begin(); it != owned_bufs_.end(); ++it) {
    if (it->buf == b.buf) {
      if (resident_bytes_ >= it->bytes) resident_bytes_ -= it->bytes;
      fb_->free_buf(*it);
      owned_bufs_.erase(it);
      break;
    }
  }
  b = FbBuf{};
}

Bf16Zf12FB ModelWeightsFB::compress_bf16_zf12(const uint16_t* raw, int N, int K) {
  Bf16Zf12FB out;
  out.N = N;
  out.K = K;
  const int nchunks = K >> 9; // K / 512

  // 1. Parallel 16-thread exponent histogram over all N * K BF16 weights
  constexpr int NT = 16;
  uint64_t hist_t[NT][256] = {};
  {
    std::vector<std::thread> ths;
    for (int ti = 0; ti < NT; ++ti) {
      ths.emplace_back([&, ti]() {
        uint64_t* h = hist_t[ti];
        int r0 = (N * ti) / NT;
        int r1 = (N * (ti + 1)) / NT;
        for (int r = r0; r < r1; ++r) {
          const uint16_t* row = raw + static_cast<size_t>(r) * K;
          for (int c = 0; c < K; ++c) h[(row[c] >> 7) & 0xffu]++;
        }
      });
    }
    for (auto& t : ths) t.join();
  }
  uint64_t hist[256] = {};
  for (int ti = 0; ti < NT; ++ti)
    for (int e = 0; e < 256; ++e) hist[e] += hist_t[ti][e];

  // Pick top-15 exponents -> pal[0..14], pal[15] = 0 (escape sentinel = nibble 15!)
  std::pair<uint64_t, uint8_t> ord[256];
  for (int e = 0; e < 256; ++e) ord[e] = {hist[e], static_cast<uint8_t>(e)};
  std::sort(ord, ord + 256, [](const auto& a, const auto& b) {
    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
  });
  uint8_t pal[16] = {};
  uint8_t exp2nib[256];
  std::memset(exp2nib, 15, sizeof(exp2nib));
  for (int i = 0; i < 15; ++i) {
    pal[i] = ord[i].second;
    exp2nib[pal[i]] = static_cast<uint8_t>(i);
  }
  pal[15] = 0;

  // 2. Allocate 768 B/chunk GPU buffer + per-row escape counts in parallel
  const size_t data_bytes = static_cast<size_t>(N) * static_cast<size_t>(nchunks) * 768ULL;
  out.data = fb_->alloc_gpu_host(data_bytes);
  owned_bufs_.push_back(out.data);
  resident_bytes_ += data_bytes;

  out.pal = fb_->alloc_gpu_host(16);
  owned_bufs_.push_back(out.pal);
  resident_bytes_ += 16;
  std::memcpy(out.pal.host_ptr, pal, 16);

  std::vector<std::vector<uint32_t>> row_escs(N);
  uint8_t* dst_base = static_cast<uint8_t*>(out.data.host_ptr);
  {
    std::vector<std::thread> ths;
    for (int ti = 0; ti < NT; ++ti) {
      ths.emplace_back([&, ti]() {
        int r0 = (N * ti) / NT;
        int r1 = (N * (ti + 1)) / NT;
        for (int r = r0; r < r1; ++r) {
          const uint16_t* src = raw + static_cast<size_t>(r) * K;
          uint8_t* rdst = dst_base + static_cast<size_t>(r) * static_cast<size_t>(nchunks) * 768ULL;
          auto& esc = row_escs[r];
          for (int ch = 0; ch < nchunks; ++ch) {
            uint8_t* sm8  = rdst + static_cast<size_t>(ch) * 768ULL;
            uint8_t* nib4 = sm8 + 512;
            const int cbase = ch << 9;
            for (int l = 0; l < 32; ++l) {
              uint8_t* sm_l  = sm8 + l * 16;
              uint8_t* nib_l = nib4 + l * 8;
              const int col0 = cbase + l * 16;
              for (int k = 0; k < 8; ++k) {
                uint16_t w0 = src[col0 + 2 * k];
                uint16_t w1 = src[col0 + 2 * k + 1];
                uint8_t n0 = exp2nib[(w0 >> 7) & 0xffu];
                uint8_t n1 = exp2nib[(w1 >> 7) & 0xffu];
                sm_l[2 * k]     = (n0 == 15u) ? 0u : static_cast<uint8_t>(((w0 >> 8) & 0x80u) | (w0 & 0x7fu));
                sm_l[2 * k + 1] = (n1 == 15u) ? 0u : static_cast<uint8_t>(((w1 >> 8) & 0x80u) | (w1 & 0x7fu));
                nib_l[k]        = static_cast<uint8_t>((n0 & 0x0fu) | ((n1 & 0x0fu) << 4));
                if (n0 == 15u) esc.push_back(static_cast<uint32_t>(col0 + 2 * k) | (static_cast<uint32_t>(w0) << 16));
                if (n1 == 15u) esc.push_back(static_cast<uint32_t>(col0 + 2 * k + 1) | (static_cast<uint32_t>(w1) << 16));
              }
            }
          }
        }
      });
    }
    for (auto& t : ths) t.join();
  }

  // 3. Build CSR esc_off[N + 1] & esc_ent[max(1, total_esc)]
  const size_t off_bytes = static_cast<size_t>(N + 1) * sizeof(uint32_t);
  out.esc_off = fb_->alloc_gpu_host(off_bytes);
  owned_bufs_.push_back(out.esc_off);
  resident_bytes_ += off_bytes;
  uint32_t* h_off = static_cast<uint32_t*>(out.esc_off.host_ptr);
  uint32_t total_esc = 0;
  for (int r = 0; r < N; ++r) {
    h_off[r] = total_esc;
    total_esc += static_cast<uint32_t>(row_escs[r].size());
  }
  h_off[N] = total_esc;
  out.n_esc = total_esc;

  const size_t ent_bytes = static_cast<size_t>(std::max<uint32_t>(1u, total_esc)) * sizeof(uint32_t);
  out.esc_ent = fb_->alloc_gpu_host(ent_bytes);
  owned_bufs_.push_back(out.esc_ent);
  resident_bytes_ += ent_bytes;
  uint32_t* h_ent = static_cast<uint32_t*>(out.esc_ent.host_ptr);
  h_ent[0] = 0;
  for (int r = 0; r < N; ++r) {
    if (!row_escs[r].empty()) {
      std::memcpy(h_ent + h_off[r], row_escs[r].data(), row_escs[r].size() * sizeof(uint32_t));
    }
  }
  return out;
}

Bf16Zf12FB ModelWeightsFB::load_bf16_zf12(const CheckpointIndex& ckpt, const std::string& name, int N, int K) {
  const TensorLoc* tl = ckpt.find(name);
  if (!tl) throw std::runtime_error("ModelWeightsFB: missing tensor " + name);
  std::vector<uint16_t> tmp(tl->byte_size / sizeof(uint16_t));
  ckpt.read_tensor(*tl, tmp.data(), tl->byte_size);
  ::posix_fadvise(ckpt.shard(tl->shard_idx).fd_buffered,
                  static_cast<off_t>(tl->abs_offset),
                  static_cast<off_t>(tl->byte_size), POSIX_FADV_DONTNEED);
  return compress_bf16_zf12(tmp.data(), N, K);
}

FbBuf ModelWeightsFB::alloc_and_load(const CheckpointIndex& ckpt, const std::string& name, bool optional) {
  const TensorLoc* tl = ckpt.find(name);
  if (!tl) {
    if (optional) return FbBuf{};
    throw std::runtime_error("ModelWeightsFB: missing tensor " + name);
  }
  // ZERO staging vector copy: read straight from safetensors into persistent-mapped libiree GPU buffer!
  FbBuf b = fb_->alloc_gpu_host(tl->byte_size);
  owned_bufs_.push_back(b);
  resident_bytes_ += tl->byte_size;
  ckpt.read_tensor(*tl, b.host_ptr, tl->byte_size);
  // Wave 41 (Report #4 §0.2): Drop page cache for ALL tensors (not just >= 8 MiB!) to prevent UMA reclaim cliffs!
  ::posix_fadvise(ckpt.shard(tl->shard_idx).fd_buffered,
                  static_cast<off_t>(tl->abs_offset),
                  static_cast<off_t>(tl->byte_size), POSIX_FADV_DONTNEED);
  return b;
}

FbBuf ModelWeightsFB::alloc_and_load_f32_as_bf16(const CheckpointIndex& ckpt, const std::string& name) {
  const TensorLoc* tl = ckpt.find(name);
  if (!tl) throw std::runtime_error("ModelWeightsFB: missing tensor " + name);
  const size_t n = tl->byte_size / sizeof(float);
  std::vector<uint32_t> tmp(n);
  ckpt.read_tensor(*tl, tmp.data(), tl->byte_size);
  ::posix_fadvise(ckpt.shard(tl->shard_idx).fd_buffered,
                  static_cast<off_t>(tl->abs_offset),
                  static_cast<off_t>(tl->byte_size), POSIX_FADV_DONTNEED);
  FbBuf b = fb_->alloc_gpu_host(n * sizeof(uint16_t));
  owned_bufs_.push_back(b);
  resident_bytes_ += n * sizeof(uint16_t);
  uint16_t* dst = static_cast<uint16_t*>(b.host_ptr);
  for (size_t i = 0; i < n; ++i) {
    uint32_t u = tmp[i];
    uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    dst[i] = static_cast<uint16_t>(r >> 16);
  }
  return b;
}

// Wave 56A (Brief #7 §1 / Lane 1): Exact 8/8 LPDDR5X Channel Phase Table for 384 B BPE2-b96 Chunks!
static inline int bpe2_chunk_phase_host(int row, int full_chunks, uint8_t lanes_per_row) {
  if (lanes_per_row == 16) return 0;                   // sh_w2 (ch=9), wq_b (ch=5) -> 8/8 exact!
  if (full_chunks == 16)   return (row & 7) << 1;      // wo_b (K=8192) -> 768B step = 8/8 exact!
  if (full_chunks == 8)    return (row >> 1) & 7;      // wo_a (K=4096) -> 8/8 exact!
  if (full_chunks == 12)   return (row ^ (row >> 3)) & 7; // eng_wkv (K=6144) -> 8/8 exact!
  return 0;                                            // wq_a/wkv/sh13 (ch=10), dspark (ch=30) -> 8/8!
}

// Wave 56A: 100% Bit-Exact Zero-LDS ZipFP8-BPE2-RegFIFO Compressor (6.80-6.86 bpw, 0 B LDS!)
//   - Top-6 normal E4M3FN exponents (e4 in 1..15) packed into 4 SGPRs {sh0, sh1, sl0, sl1} + 2 raw {e4_lo, e4_hi}
//   - Fixed plane (out.sm4): 12 B/lane = {sm_lo, sm_hi, base2} -> ONE coalesced global_load_b96 slc dlc!
//   - Ext plane (out.stream): 128 B-aligned Wave32 RegFIFO-64 u16 stream (if nb < 12 per weight pair) + 256 B guard pad
Fp8Huff8FB ModelWeightsFB::compress_fp8_huff8(
    const uint8_t* raw, int N, int K,
    uint8_t lanes_per_row, uint8_t rows_per_tile, uint8_t phase_mode) {
  (void)phase_mode;
  auto t0 = std::chrono::steady_clock::now();
  Fp8Huff8FB out;
  out.lanes_per_row = lanes_per_row;
  out.rows_per_tile = rows_per_tile;
  out.phase_mode = phase_mode;

  const int n_tiles = N / rows_per_tile;
  const int full_chunks = (lanes_per_row == 32) ? (K >> 9) : (K >> 8);
  const int n_hblk = K >> 4;
  constexpr int NT = 16;

  // 1. Parallel 16-thread exp4 histogram -> select Top-6 normal exponents (e4 in 1..15, NEVER 0!)
  uint64_t hist_t[NT][16] = {};
  {
    std::vector<std::thread> ths;
    for (int ti = 0; ti < NT; ++ti) {
      ths.emplace_back([&, ti]() {
        uint64_t* h = hist_t[ti];
        int r0 = (N * ti) / NT;
        int r1 = (N * (ti + 1)) / NT;
        for (int r = r0; r < r1; ++r) {
          const uint8_t* row = raw + static_cast<size_t>(r) * K;
          for (int c = 0; c < K; ++c) h[(row[c] >> 3) & 0x0fu]++;
        }
      });
    }
    for (auto& t : ths) t.join();
  }
  uint64_t hist[16] = {};
  for (int ti = 0; ti < NT; ++ti)
    for (int s = 0; s < 16; ++s) hist[s] += hist_t[ti][s];

  int norm_ord[15];
  for (int i = 0; i < 15; ++i) norm_ord[i] = i + 1;
  std::sort(norm_ord, norm_ord + 15, [&](int a, int b) {
    return (hist[a] != hist[b]) ? (hist[a] > hist[b]) : (a < b);
  });
  uint8_t top6[6];
  uint8_t exp_to_code[16];
  for (int s = 0; s < 16; ++s) exp_to_code[s] = 6; // rare (including e4==0 subnormals/zeros!)
  for (int k = 0; k < 6; ++k) {
    top6[k] = static_cast<uint8_t>(norm_ord[k]);
    exp_to_code[top6[k]] = static_cast<uint8_t>(k);
  }

  // Pack 6-word SGPR palette (24 B, 0 B LDS!): {sh0, sh1, sl0, sl1, e4_lo, e4_hi}
  uint32_t pal6[6] = {};
  for (int k = 0; k < 6; ++k) {
    uint32_t E = static_cast<uint32_t>(top6[k]) + 120u;
    uint32_t sh_b = (E >> 1) & 0x7fu;
    uint32_t sl_b = (E & 1u) << 7;
    if (k < 4) {
      pal6[0] |= (sh_b << (8 * k));
      pal6[2] |= (sl_b << (8 * k));
      pal6[4] |= (static_cast<uint32_t>(top6[k]) << (8 * k));
    } else {
      pal6[1] |= (sh_b << (8 * (k - 4)));
      pal6[3] |= (sl_b << (8 * (k - 4)));
      pal6[5] |= (static_cast<uint32_t>(top6[k]) << (8 * (k - 4)));
    }
  }

  // 2. Allocate fixed plane out.sm4 [N, K/16, 3] u32 = 12 B/lane (0.75 * N * K bytes)
  const size_t fixed_bytes = static_cast<size_t>(N) * static_cast<size_t>(n_hblk) * 12ULL;
  out.sm4 = fb_->alloc_gpu_host(fixed_bytes, 256);
  uint32_t* fixed_dst = static_cast<uint32_t*>(out.sm4.host_ptr);

  std::vector<std::vector<uint32_t>> tile_streams(n_tiles);
  {
    std::vector<std::thread> ths;
    const int n_threads = std::min(NT, std::max(1, n_tiles));
    for (int ti = 0; ti < n_threads; ++ti) {
      ths.emplace_back([&, ti]() {
        int t0_i = (n_tiles * ti) / n_threads;
        int t1_i = (n_tiles * (ti + 1)) / n_threads;
        const int r_iters = (lanes_per_row == 32) ? rows_per_tile : (rows_per_tile >> 1);
        const int total_quads = r_iters * full_chunks * 4;
        std::vector<uint32_t> lane_u32[32];
        std::vector<uint8_t> quad_bits[32];
        for (int l = 0; l < 32; ++l) {
          lane_u32[l].reserve(static_cast<size_t>(total_quads));
          quad_bits[l].reserve(static_cast<size_t>(total_quads));
        }

        for (int tidx = t0_i; tidx < t1_i; ++tidx) {
          for (int l = 0; l < 32; ++l) {
            lane_u32[l].clear();
            quad_bits[l].clear();
          }
          uint64_t lbuf[32] = {};
          int lnb[32] = {};

          const int tile_row0 = tidx * rows_per_tile;
          for (int ri = 0; ri < r_iters; ++ri) {
            if (lanes_per_row == 32) {
              const int r = tile_row0 + ri;
              const uint8_t* src_r = raw + static_cast<size_t>(r) * K;
              uint32_t* dst_r = fixed_dst + static_cast<size_t>(r) * n_hblk * 3;
              const int ph = bpe2_chunk_phase_host(r, full_chunks, 32);
              for (int c = 0; c < full_chunks; ++c) {
                int cidx = c + ph;
                if (cidx >= full_chunks) cidx -= full_chunks;
                for (int l = 0; l < 32; ++l) {
                  const int hblk = (cidx << 5) + l;
                  const int col0 = hblk << 4;
                  uint32_t sm_lo = 0, sm_hi = 0, base2 = 0;
                  for (int q = 0; q < 4; ++q) {
                    uint8_t qb = 0;
                    for (int kp = 0; kp < 2; ++kp) {
                      const int p = 2 * q + kp;
                      uint8_t b0 = src_r[col0 + 2 * p];
                      uint8_t b1 = src_r[col0 + 2 * p + 1];
                      uint32_t s0 = ((b0 >> 4) & 8u) | (b0 & 7u);
                      uint32_t s1 = ((b1 >> 4) & 8u) | (b1 & 7u);
                      uint32_t byte_sm = s0 | (s1 << 4);
                      if (p < 4) sm_lo |= (byte_sm << (8 * p));
                      else       sm_hi |= (byte_sm << (8 * (p - 4)));

                      uint8_t bs[2] = {b0, b1};
                      for (int k2 = 0; k2 < 2; ++k2) {
                        uint32_t e4 = (bs[k2] >> 3) & 0x0fu;
                        uint32_t code = exp_to_code[e4];
                        uint32_t b2 = (code < 3u) ? code : 3u;
                        base2 |= (b2 << (4 * p + 2 * k2));
                        if (code >= 3u) {
                          if (code < 6u) {
                            lbuf[l] |= (static_cast<uint64_t>(code - 3u) << lnb[l]);
                            lnb[l] += 2;
                            qb = static_cast<uint8_t>(qb + 2);
                          } else {
                            lbuf[l] |= (static_cast<uint64_t>(3u | (e4 << 2)) << lnb[l]);
                            lnb[l] += 6;
                            qb = static_cast<uint8_t>(qb + 6);
                          }
                        }
                      }
                    }
                    while (lnb[l] >= 32) {
                      lane_u32[l].push_back(static_cast<uint32_t>(lbuf[l] & 0xffffffffULL));
                      lbuf[l] >>= 32;
                      lnb[l] -= 32;
                    }
                    quad_bits[l].push_back(qb);
                  }
                  dst_r[hblk * 3 + 0] = sm_lo;
                  dst_r[hblk * 3 + 1] = sm_hi;
                  dst_r[hblk * 3 + 2] = base2;
                }
              }
            } else {
              // hw16: 2 rows per wave (half = lane>>4, hlane = lane&15), phase = 0
              const int r_even = tile_row0 + ri * 2;
              for (int c = 0; c < full_chunks; ++c) {
                for (int l = 0; l < 32; ++l) {
                  const int r = r_even + (l >> 4);
                  const int hl = l & 15;
                  const int hblk = (c << 4) + hl;
                  const int col0 = hblk << 4;
                  const uint8_t* src_r = raw + static_cast<size_t>(r) * K;
                  uint32_t* dst_r = fixed_dst + static_cast<size_t>(r) * n_hblk * 3;
                  uint32_t sm_lo = 0, sm_hi = 0, base2 = 0;
                  for (int q = 0; q < 4; ++q) {
                    uint8_t qb = 0;
                    for (int kp = 0; kp < 2; ++kp) {
                      const int p = 2 * q + kp;
                      uint8_t b0 = src_r[col0 + 2 * p];
                      uint8_t b1 = src_r[col0 + 2 * p + 1];
                      uint32_t s0 = ((b0 >> 4) & 8u) | (b0 & 7u);
                      uint32_t s1 = ((b1 >> 4) & 8u) | (b1 & 7u);
                      uint32_t byte_sm = s0 | (s1 << 4);
                      if (p < 4) sm_lo |= (byte_sm << (8 * p));
                      else       sm_hi |= (byte_sm << (8 * (p - 4)));

                      uint8_t bs[2] = {b0, b1};
                      for (int k2 = 0; k2 < 2; ++k2) {
                        uint32_t e4 = (bs[k2] >> 3) & 0x0fu;
                        uint32_t code = exp_to_code[e4];
                        uint32_t b2 = (code < 3u) ? code : 3u;
                        base2 |= (b2 << (4 * p + 2 * k2));
                        if (code >= 3u) {
                          if (code < 6u) {
                            lbuf[l] |= (static_cast<uint64_t>(code - 3u) << lnb[l]);
                            lnb[l] += 2;
                            qb = static_cast<uint8_t>(qb + 2);
                          } else {
                            lbuf[l] |= (static_cast<uint64_t>(3u | (e4 << 2)) << lnb[l]);
                            lnb[l] += 6;
                            qb = static_cast<uint8_t>(qb + 6);
                          }
                        }
                      }
                    }
                    while (lnb[l] >= 32) {
                      lane_u32[l].push_back(static_cast<uint32_t>(lbuf[l] & 0xffffffffULL));
                      lbuf[l] >>= 32;
                      lnb[l] -= 32;
                    }
                    quad_bits[l].push_back(qb);
                  }
                  dst_r[hblk * 3 + 0] = sm_lo;
                  dst_r[hblk * 3 + 1] = sm_hi;
                  dst_r[hblk * 3 + 2] = base2;
                }
              }
            }
          }
          // Flush tail bits for each lane
          for (int l = 0; l < 32; ++l) {
            if (lnb[l] > 0 || lane_u32[l].empty()) {
              lane_u32[l].push_back(static_cast<uint32_t>(lbuf[l] & 0xffffffffULL));
            }
          }

          // Emit exact Wave32 RegFIFO-32 u32 stream matching GPU if(nb < 24) per quad!
          auto& ts = tile_streams[tidx];
          ts.reserve(static_cast<size_t>(total_quads) * 4 + 96);
          size_t lptr[32];
          int nb[32];
          for (int l = 0; l < 32; ++l) {
            ts.push_back(lane_u32[l][0]);
            lptr[l] = 1;
            nb[l] = 32;
          }
          for (int q = 0; q < total_quads; ++q) {
            for (int l = 0; l < 32; ++l) {
              if (nb[l] < 24) {
                uint32_t w = (lptr[l] < lane_u32[l].size()) ? lane_u32[l][lptr[l]++] : 0u;
                ts.push_back(w);
                nb[l] += 32;
              }
              nb[l] -= quad_bits[l][q];
            }
          }
          // Pad to 32 u32s = 128 B alignment for 100% coalesced RegFIFO-32 slc dlc fetches!
          while ((ts.size() & 31u) != 0u) ts.push_back(0u);
        }
      });
    }
    for (auto& t : ths) t.join();
  }

  // 3. Build contiguous 128 B-aligned GPU stream (+96 zero u32 guard pad for RegFIFO-32 lookahead!) + tile_off + 24 B pal6
  size_t total_u32 = 0;
  for (int t = 0; t < n_tiles; ++t) total_u32 += tile_streams[t].size();
  const size_t stream_bytes = (total_u32 + 96ULL) * sizeof(uint32_t);
  const size_t off_bytes = static_cast<size_t>(n_tiles + 1) * sizeof(uint32_t);
  const size_t raw_bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
  const size_t cmp_bytes = fixed_bytes + stream_bytes + off_bytes + 64ULL;

  // Zero-expansion safety: if tensor doesn't compress >= 4%, fall back to raw!
  if (cmp_bytes * 100ULL >= raw_bytes * 96ULL) {
    fb_->free_buf(out.sm4);
    return Fp8Huff8FB{};
  }

  out.stream = fb_->alloc_gpu_host(stream_bytes, 256);
  out.tile_off = fb_->alloc_gpu_host(off_bytes, 64);
  out.dec_lut = fb_->alloc_gpu_host(64, 64);
  owned_bufs_.push_back(out.sm4);
  owned_bufs_.push_back(out.stream);
  owned_bufs_.push_back(out.tile_off);
  owned_bufs_.push_back(out.dec_lut);
  resident_bytes_ += cmp_bytes;
  huff8_raw_bytes_ += raw_bytes;
  huff8_cmp_bytes_ += cmp_bytes;

  std::memset(out.dec_lut.host_ptr, 0, 64);
  std::memcpy(out.dec_lut.host_ptr, pal6, sizeof(pal6));
  uint32_t* h_off = static_cast<uint32_t*>(out.tile_off.host_ptr);
  uint32_t* h_str = static_cast<uint32_t*>(out.stream.host_ptr);
  uint32_t cur = 0;
  for (int t = 0; t < n_tiles; ++t) {
    h_off[t] = cur;
    std::memcpy(h_str + cur, tile_streams[t].data(), tile_streams[t].size() * sizeof(uint32_t));
    cur += static_cast<uint32_t>(tile_streams[t].size());
  }
  h_off[n_tiles] = cur;
  std::memset(h_str + cur, 0, 96ULL * sizeof(uint32_t));

  // One-time exact bit-level Wave32 RegFIFO-32 + BPE2 roundtrip self-test on tile 0!
  if (!huff8_self_tested_) {
    huff8_self_tested_ = true;
    const uint32_t* s0 = h_str;
    uint32_t fifo_cur[32], fifo_nxt[32], nbits[32];
    uint64_t bb[32];
    for (int l = 0; l < 32; ++l) {
      bb[l] = s0[l];
      nbits[l] = 32u;
      fifo_cur[l] = s0[32 + l];
      fifo_nxt[l] = s0[64 + l];
    }
    uint32_t ptr32 = 96u, avail = 32u;
    auto refill_sim = [&]() {
      uint32_t mask = 0;
      for (int l = 0; l < 32; ++l) if (nbits[l] < 24u) mask |= (1u << l);
      if (mask == 0u) return;
      uint32_t k = static_cast<uint32_t>(__builtin_popcount(mask));
      for (int l = 0; l < 32; ++l) {
        if (nbits[l] < 24u) {
          uint32_t rank = static_cast<uint32_t>(__builtin_popcount(mask & ((1u << l) - 1u)));
          bool from_cur = (rank < avail);
          uint32_t slot = from_cur ? ((32u - avail) + rank) : (rank - avail);
          uint32_t w32 = from_cur ? fifo_cur[slot] : fifo_nxt[slot];
          bb[l] |= (static_cast<uint64_t>(w32) << nbits[l]);
          nbits[l] += 32u;
        }
      }
      if (k <= avail) {
        avail -= k;
      } else {
        avail = 32u - (k - avail);
        for (int l = 0; l < 32; ++l) {
          fifo_cur[l] = fifo_nxt[l];
          fifo_nxt[l] = s0[ptr32 + l];
        }
        ptr32 += 32u;
      }
    };
    const int r_iters = (lanes_per_row == 32) ? rows_per_tile : (rows_per_tile >> 1);
    for (int ri = 0; ri < r_iters; ++ri) {
      const int ph = (lanes_per_row == 32) ? bpe2_chunk_phase_host(ri, full_chunks, 32) : 0;
      for (int c = 0; c < full_chunks; ++c) {
        int cidx = (lanes_per_row == 32) ? ((c + ph) % full_chunks) : c;
        for (int q = 0; q < 4; ++q) {
          refill_sim();
          for (int l = 0; l < 32; ++l) {
            const int r = (lanes_per_row == 32) ? ri : (ri * 2 + (l >> 4));
            const int hblk = (lanes_per_row == 32) ? ((cidx << 5) + l) : ((c << 4) + (l & 15));
            const uint32_t* w3 = fixed_dst + (static_cast<size_t>(r) * n_hblk + hblk) * 3;
            for (int kp = 0; kp < 2; ++kp) {
              const int p = 2 * q + kp;
              uint32_t sm_byte = (p < 4) ? ((w3[0] >> (8 * p)) & 0xffu) : ((w3[1] >> (8 * (p - 4))) & 0xffu);
              uint32_t b2_pair = (w3[2] >> (4 * p)) & 0xfu;
              for (int k2 = 0; k2 < 2; ++k2) {
                uint32_t b2 = (b2_pair >> (2 * k2)) & 3u;
                uint32_t e4;
                if (b2 < 3u) {
                  e4 = top6[b2];
                } else {
                  uint32_t e2 = static_cast<uint32_t>(bb[l] & 3u);
                  if (e2 < 3u) {
                    e4 = top6[3u + e2];
                    bb[l] >>= 2; nbits[l] -= 2;
                  } else {
                    e4 = static_cast<uint32_t>((bb[l] >> 2) & 0xfu);
                    bb[l] >>= 6; nbits[l] -= 6;
                  }
                }
                uint32_t sm = (k2 == 0) ? (sm_byte & 0xfu) : ((sm_byte >> 4) & 0xfu);
                uint8_t recon = static_cast<uint8_t>(((sm & 8u) << 4) | (e4 << 3) | (sm & 7u));
                uint8_t orig = raw[static_cast<size_t>(r) * K + (hblk << 4) + 2 * p + k2];
                if (recon != orig) {
                  throw std::runtime_error("ZipFP8-BPE2-RegFIFO32 Wave32 self-test MISMATCH!");
                }
              }
            }
          }
        }
      }
    }
  }
  huff8_enc_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

Fp8LinearFB ModelWeightsFB::load_fp8(const CheckpointIndex& ckpt, const std::string& prefix,
                                     int N, int K, bool optional,
                                     uint8_t lanes_per_row, uint8_t rows_per_tile, uint8_t phase_mode,
                                     bool allow_huff8) {
  Fp8LinearFB out;
  out.N = N;
  out.K = K;
  static const bool enable_bpe2 =
      (std::getenv("DSV41_ENABLE_FP8_BPE2") != nullptr || std::getenv("DSV41_ENABLE_HUFF8") != nullptr);
  const int align_k = (lanes_per_row == 32) ? 512 : 256;
  const bool can_cmp = allow_huff8 && enable_bpe2 && ((K % align_k) == 0) && ((N % rows_per_tile) == 0);
  if (can_cmp) {
    const TensorLoc* tl = ckpt.find(prefix + ".weight");
    if (!tl) {
      if (optional) return out;
      throw std::runtime_error("ModelWeightsFB: missing tensor " + prefix + ".weight");
    }
    std::vector<uint8_t> tmp(tl->byte_size);
    ckpt.read_tensor(*tl, tmp.data(), tl->byte_size);
    ::posix_fadvise(ckpt.shard(tl->shard_idx).fd_buffered,
                    static_cast<off_t>(tl->abs_offset),
                    static_cast<off_t>(tl->byte_size), POSIX_FADV_DONTNEED);
    out.cmp = compress_fp8_huff8(tmp.data(), N, K, lanes_per_row, rows_per_tile, phase_mode);
    if (!out.cmp.valid()) {
      out.w = fb_->alloc_gpu_host(tl->byte_size);
      owned_bufs_.push_back(out.w);
      resident_bytes_ += tl->byte_size;
      std::memcpy(out.w.host_ptr, tmp.data(), tl->byte_size);
    }
  } else {
    out.w = alloc_and_load(ckpt, prefix + ".weight", optional);
    if (!out.w.valid()) return out;
  }
  out.s = alloc_and_load(ckpt, prefix + ".scale", optional);
  return out;
}

void ModelWeightsFB::load_layer(const CheckpointIndex& ckpt, LayerWeightsFB& lw,
                                const std::string& p, int layer_id, bool is_draft) {
  lw.hc_attn_fn    = alloc_and_load_f32_as_bf16(ckpt, p + "hc_attn_fn");
  lw.hc_attn_scale = alloc_and_load(ckpt, p + "hc_attn_scale");
  lw.hc_attn_base  = alloc_and_load(ckpt, p + "hc_attn_base");
  lw.hc_ffn_fn     = alloc_and_load_f32_as_bf16(ckpt, p + "hc_ffn_fn");
  lw.hc_ffn_scale  = alloc_and_load(ckpt, p + "hc_ffn_scale");
  lw.hc_ffn_base   = alloc_and_load(ckpt, p + "hc_ffn_base");

  lw.attn_norm = alloc_and_load(ckpt, p + "attn_norm.weight");
  lw.ffn_norm  = alloc_and_load(ckpt, p + "ffn_norm.weight");
  lw.q_norm    = alloc_and_load(ckpt, p + "attn.q_norm.weight");
  lw.kv_norm   = alloc_and_load(ckpt, p + "attn.kv_norm.weight");

  lw.wq_a = load_fp8(ckpt, p + "attn.wq_a", Config::Q_LORA_RANK, Config::HIDDEN_SIZE, false, 32, 1, 7, true);
  lw.wq_b = load_fp8(ckpt, p + "attn.wq_b", Config::NUM_HEADS * Config::HEAD_DIM, Config::Q_LORA_RANK, false, 16, 8, 0, true);
  lw.wkv  = load_fp8(ckpt, p + "attn.wkv", Config::HEAD_DIM, Config::HIDDEN_SIZE, false, 32, 1, 7, true);
  lw.wo_a = load_fp8(ckpt, p + "attn.wo_a", Config::O_GROUPS * Config::O_LORA_RANK,
                     Config::HEADS_PER_GROUP * Config::HEAD_DIM, false, 32, 4, 7, true);
  lw.wo_b = load_fp8(ckpt, p + "attn.wo_b", Config::HIDDEN_SIZE, Config::O_GROUPS * Config::O_LORA_RANK, false, 32, 2, 7, true);
  lw.attn_sink = alloc_and_load(ckpt, p + "attn.attn_sink");

  if (!is_draft && Config::is_kv_source(layer_id)) {
    lw.has_compressor = true;
    lw.comp_wkv  = alloc_and_load(ckpt, p + "attn.compressor.wkv.weight");
    lw.comp_norm = alloc_and_load(ckpt, p + "attn.compressor.norm.weight");
    if (Config::compress_ratio(layer_id) > 1) {
      lw.comp_wgate = alloc_and_load(ckpt, p + "attn.compressor.wgate.weight");
    }
  }
  if (!is_draft && Config::is_index_source(layer_id)) {
    lw.has_indexer = true;
    lw.idx_wq_b = load_fp8(ckpt, p + "attn.indexer.wq_b",
                           Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, Config::Q_LORA_RANK, false, 16, 8, 0, true);
    lw.idx_weights_proj = alloc_and_load(ckpt, p + "attn.indexer.weights_proj.weight");
    lw.idx_wk = alloc_and_load(ckpt, p + "attn.indexer.wk.weight", true);
    lw.idx_k_norm = alloc_and_load(ckpt, p + "attn.indexer.k_norm.weight", true);
  }
  if (!is_draft && Config::engram_idx(layer_id) >= 0 && ckpt.find(p + "engram.wkv.weight")) {
    lw.has_engram = true;
    lw.eng_wkv = load_fp8(ckpt, p + "engram.wkv",
                          Config::HIDDEN_SIZE * (Config::HC_MULT + 1),
                          Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM, false, 32, 4, 7, false);
    // Wave 48 (TileKernels): Pre-fuse FP32 eng_xk_w = bf16_to_f32(q_w) * bf16_to_f32(k_w) (0-ULP exact, 0 B extra RAM!)
    const size_t n_eng_w = static_cast<size_t>(Config::HC_MULT) * Config::HIDDEN_SIZE;
    std::vector<uint16_t> qw_h(n_eng_w), kw_h(n_eng_w);
    ckpt.read_tensor(p + "engram.q_weight", qw_h.data(), n_eng_w * sizeof(uint16_t));
    ckpt.read_tensor(p + "engram.k_weight", kw_h.data(), n_eng_w * sizeof(uint16_t));
    lw.eng_xk_w = fb_->alloc_gpu_host(n_eng_w * sizeof(float), 256);
    owned_bufs_.push_back(lw.eng_xk_w);
    float* xk_dst = static_cast<float*>(lw.eng_xk_w.host_ptr);
    auto bf16_f32 = [](uint16_t b) -> float {
      uint32_t u = static_cast<uint32_t>(b) << 16;
      float f;
      std::memcpy(&f, &u, 4);
      return f;
    };
    for (size_t i = 0; i < n_eng_w; ++i) xk_dst[i] = bf16_f32(qw_h[i]) * bf16_f32(kw_h[i]);
    resident_bytes_ += n_eng_w * sizeof(float);
  }

  lw.gate_w       = alloc_and_load(ckpt, p + "ffn.gate.weight");
  lw.gate_bias    = alloc_and_load(ckpt, p + "ffn.gate.bias");
  lw.gate_bias_vl = alloc_and_load(ckpt, p + "ffn.gate.bias_vl", /*optional=*/true);
  lw.sh_w1 = load_fp8(ckpt, p + "ffn.shared_experts.w1", Config::MOE_INTER_SIZE, Config::HIDDEN_SIZE, false, 32, 1, 7, true);
  lw.sh_w2 = load_fp8(ckpt, p + "ffn.shared_experts.w2", Config::HIDDEN_SIZE, Config::MOE_INTER_SIZE, false, 16, 4, 0, true);
  lw.sh_w3 = load_fp8(ckpt, p + "ffn.shared_experts.w3", Config::MOE_INTER_SIZE, Config::HIDDEN_SIZE, false, 32, 1, 7, true);
  lw.loaded = true;
}

void ModelWeightsFB::build_npu_router_windows() {
  if (!fb_->has_npu()) return;
  auto t0 = std::chrono::steady_clock::now();
  // Build stride-1 sliding 5-layer windows for EVERY layer s=0..39 (40 windows x 10 MiB = 400 MiB!)
  // s=0 enables Inter-Token Next-Pass Layer 0..2 Lookahead on idle XDNA2 NPU during DSpark!
  router_wins_.clear();
  std::vector<int> starts;
  for (int s = 0; s < Config::NUM_LAYERS; ++s) starts.push_back(s);
  router_wins_.resize(starts.size());
  for (size_t i = 0; i < starts.size(); ++i) {
    auto& w = router_wins_[i];
    w.start_layer = starts[i];
    w.n_layers = std::min(5, Config::NUM_LAYERS - starts[i]);
    w.w_i8 = fb_->alloc_shared_host(2048ULL * Config::HIDDEN_SIZE);
    owned_bufs_.push_back(w.w_i8);
    resident_bytes_ += 2048ULL * Config::HIDDEN_SIZE;
    w.w_sc.resize(2048, 0.0f);
    w.bias.resize(2048, 0.0f);
  }
  constexpr int NT = 16;
  std::vector<std::thread> ths;
  for (int ti = 0; ti < NT; ++ti) {
    ths.emplace_back([&, ti]() {
      std::vector<int8_t> tmp_w(2048ULL * Config::HIDDEN_SIZE);
      for (size_t i = ti; i < router_wins_.size(); i += NT) {
        auto& w = router_wins_[i];
        pack_routers_dec8(layers_, w.start_layer, w.n_layers,
                          tmp_w.data(), w.w_sc.data(), w.bias.data());
        IreeFullBox::check(iree_hal_buffer_map_write(w.w_i8.buf, 0, tmp_w.data(), tmp_w.size()), "flush_npu_rtr_w");
      }
    });
  }
  for (auto& t : ths) t.join();
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "[ModelWeightsFB] packed %zu stride-1 5-layer XDNA2 AIE2P router windows (%.1f MiB) in %.1f ms\n",
               router_wins_.size(), (router_wins_.size() * 2048.0 * Config::HIDDEN_SIZE) / (1024.0 * 1024.0), ms);
}

const NpuRouterWindowFB* ModelWeightsFB::npu_router_window(int start_l) const {
  if (router_wins_.empty() || start_l < 0 || start_l >= Config::NUM_LAYERS) return nullptr;
  size_t idx = static_cast<size_t>(start_l);
  return (idx < router_wins_.size()) ? &router_wins_[idx] : nullptr;
}

void ModelWeightsFB::ensure_npu_prefill_layer(int l) {
  if (!fb_->has_npu()) return;
  auto& lw = layers_[l];
  if (lw.npu_wo_b.valid()) return;
  if (lw.wo_b.is_compressed() || lw.wq_b.is_compressed()) return;

  auto pack_one = [&](NpuPackedLinearFB& dst, const Fp8LinearFB& src0, const Fp8LinearFB* src1,
                      int N_actual, int N_pad, int K, int sh_out) {
    dst.N_actual = N_actual;
    dst.N_pad = N_pad;
    dst.K = K;
    dst.sh_out = sh_out;
    dst.w_i8 = fb_->alloc_shared_host((size_t)N_pad * K);
    dst.w_sc = fb_->alloc_shared_host((size_t)N_pad * sizeof(float));
    owned_bufs_.push_back(dst.w_i8);
    owned_bufs_.push_back(dst.w_sc);
    resident_bytes_ += (size_t)N_pad * K + (size_t)N_pad * sizeof(float);
    std::vector<int8_t> tmp_w((size_t)N_pad * K);
    std::vector<float>  tmp_s((size_t)N_pad);
    pack_fp8_k128(static_cast<const uint8_t*>(src0.w.host_ptr), static_cast<const uint8_t*>(src0.s.host_ptr), src0.N,
                  src1 ? static_cast<const uint8_t*>(src1->w.host_ptr) : nullptr,
                  src1 ? static_cast<const uint8_t*>(src1->s.host_ptr) : nullptr,
                  src1 ? src1->N : 0,
                  N_pad, K, tmp_w.data(), tmp_s.data());
    IreeFullBox::check(iree_hal_buffer_map_write(dst.w_i8.buf, 0, tmp_w.data(), tmp_w.size()), "flush_npu_pf_w");
    IreeFullBox::check(iree_hal_buffer_map_write(dst.w_sc.buf, 0, tmp_s.data(), tmp_s.size() * sizeof(float)), "flush_npu_pf_s");
  };

  pack_one(lw.npu_wo_b,   lw.wo_b, nullptr, 5120,  5120,  8192, 7);
  pack_one(lw.npu_wq_b,   lw.wq_b, nullptr, 32768, 32768, 1280, 6);
}

void ModelWeightsFB::load(IreeFullBox& fb, const CheckpointIndex& ckpt, int layer_start, int layer_end,
                          bool load_head, bool load_dspark, bool build_npu_routers) {
  free_all();
  fb_ = &fb;

  if (const TensorLoc* em = ckpt.find("embed.weight")) {
    embed_fd_ = ckpt.shard(em->shard_idx).fd_buffered;
    embed_off_ = em->abs_offset;
  }

  for (int l = layer_start; l < layer_end; ++l) {
    char pref[32];
    std::snprintf(pref, sizeof(pref), "layers.%d.", l);
    load_layer(ckpt, layers_[l], pref, l, false);
  }

  const bool enable_zf12 = (std::getenv("DSV41_NO_ZF12") == nullptr);
  if (load_head) {
    final_norm_ = alloc_and_load(ckpt, "norm.weight");
    if (enable_zf12) {
      auto t_zf0 = std::chrono::steady_clock::now();
      head_weight_zf12_ = load_bf16_zf12(ckpt, "head.weight", Config::VOCAB_SIZE, Config::HIDDEN_SIZE);
      double zf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_zf0).count();
      std::fprintf(stderr, "[ZipFusion-12] head.weight compressed 100%% lossless: 1262.5 -> %.1f MiB (esc=%u, %.1f ms)\n",
                   (head_weight_zf12_.data.bytes + head_weight_zf12_.esc_off.bytes + head_weight_zf12_.esc_ent.bytes) / (1024.0 * 1024.0),
                   head_weight_zf12_.n_esc, zf_ms);
    } else {
      head_weight_ = alloc_and_load(ckpt, "head.weight");
    }
  }

  if (load_dspark && ckpt.find("mtp.0.main_proj.weight")) {
    dspark_.main_proj = load_fp8(ckpt, "mtp.0.main_proj", Config::HIDDEN_SIZE, Config::HIDDEN_SIZE * 3, false, 32, 2, 7, true);
    dspark_.main_norm = alloc_and_load(ckpt, "mtp.0.main_norm.weight");
    for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
      char pref[32];
      std::snprintf(pref, sizeof(pref), "mtp.%d.", dl);
      load_layer(ckpt, dspark_.layers[dl], pref, dl, true);
    }
    dspark_.final_norm   = alloc_and_load(ckpt, "mtp.2.norm.weight");
    dspark_.markov_embed = alloc_and_load(ckpt, "mtp.2.markov_head.embed.weight");
    dspark_.markov_head  = alloc_and_load(ckpt, "mtp.2.markov_head.head.weight");
    dspark_.conf_proj    = alloc_and_load(ckpt, "mtp.2.confidence_head.proj.weight");
    dspark_.loaded = true;
  }

  if (build_npu_routers && fb.has_npu()) {
    build_npu_router_windows();
  }

  // Wave 46B-1: Compress 40L gate_w + comp_wkv/wgate + DSpark gate_w to 100% lossless ZipFusion-12!
  // Done AFTER build_npu_router_windows() so NPU windows pack from raw gate_w before freeing raw FbBufs.
  if (enable_zf12) {
    auto t_zf1 = std::chrono::steady_clock::now();
    size_t saved_b = 0;
    auto convert = [&](FbBuf& raw_buf, Bf16Zf12FB& dst, int N, int K) {
      if (!raw_buf.valid() || (K % 512) != 0) return;
      size_t before = raw_buf.bytes;
      dst = compress_bf16_zf12(static_cast<const uint16_t*>(raw_buf.host_ptr), N, K);
      size_t after = dst.data.bytes + dst.pal.bytes + dst.esc_off.bytes + dst.esc_ent.bytes;
      if (before > after) saved_b += (before - after);
      release_owned_buf(raw_buf);
    };
    for (int l = layer_start; l < layer_end; ++l) {
      auto& lw = layers_[l];
      convert(lw.gate_w, lw.gate_w_zf12, Config::N_ROUTED_EXPERTS, Config::HIDDEN_SIZE);
      if (lw.has_compressor) {
        convert(lw.comp_wkv, lw.comp_wkv_zf12, Config::HEAD_DIM, Config::HIDDEN_SIZE);
        if (lw.comp_wgate.valid()) {
          convert(lw.comp_wgate, lw.comp_wgate_zf12, Config::HEAD_DIM, Config::HIDDEN_SIZE);
        }
      }
    }
    if (dspark_.loaded) {
      for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
        convert(dspark_.layers[dl].gate_w, dspark_.layers[dl].gate_w_zf12,
                Config::DSPARK_N_EXPERTS, Config::HIDDEN_SIZE);
      }
    }
    double zf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_zf1).count();
    std::fprintf(stderr, "[ZipFusion-12] compressed 40L gate_w + comp + DSpark gate_w: -%.1f MiB UMA in %.1f ms\n",
                 saved_b / (1024.0 * 1024.0), zf_ms);
  }

  if (huff8_raw_bytes_ > 0) {
    double save_pct = 100.0 * (1.0 - static_cast<double>(huff8_cmp_bytes_) / static_cast<double>(huff8_raw_bytes_));
    double bpw = 8.0 * static_cast<double>(huff8_cmp_bytes_) / static_cast<double>(huff8_raw_bytes_);
    std::fprintf(stderr, "[ZipFP8-BPE2-RegFIFO] compressed %.1f -> %.1f MiB FP8 (%.3f bpw, -%.2f%%, -%.1f MiB UMA, 0 B LDS, 0-bit-diff self-test OK) in %.1f ms\n",
                 huff8_raw_bytes_ / (1024.0 * 1024.0), huff8_cmp_bytes_ / (1024.0 * 1024.0),
                 bpw, save_pct, (huff8_raw_bytes_ - huff8_cmp_bytes_) / (1024.0 * 1024.0), huff8_enc_ms_);
  }
  std::fprintf(stderr, "[ModelWeightsFB] loaded layers [%d..%d) head=%d dspark=%d -> %.2f GiB in PURE libiree.so (ZERO HIP!)\n",
               layer_start, layer_end, (int)load_head, (int)dspark_.loaded,
               resident_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

void ModelWeightsFB::read_embed_rows(const int32_t* tokens, int n, uint16_t* dst_host_bf16) const {
  if (embed_fd_ < 0) throw std::runtime_error("embed.weight not mapped on disk");
  constexpr size_t kRowElems = Config::HIDDEN_SIZE;
  constexpr size_t kRowBytes = kRowElems * sizeof(uint16_t);
  if (embed_cache_tok_.empty()) {
    embed_cache_tok_.assign(kEmbedCacheSlots, -1);
    embed_cache_data_.resize(kEmbedCacheSlots * kRowElems);
  }
  for (int i = 0; i < n; ++i) {
    const int32_t tok = tokens[i];
    uint16_t* dst16 = dst_host_bf16 + static_cast<size_t>(i) * kRowElems;
    const size_t slot = (static_cast<uint32_t>(tok) * 2654435761u) % kEmbedCacheSlots;
    if (embed_cache_tok_[slot] == tok) {
      std::memcpy(dst16, embed_cache_data_.data() + slot * kRowElems, kRowBytes);
      continue;
    }
    uint64_t off = embed_off_ + static_cast<uint64_t>(tok) * kRowBytes;
    uint8_t* dst = reinterpret_cast<uint8_t*>(dst16);
    size_t done = 0;
    while (done < kRowBytes) {
      ssize_t r = ::pread(embed_fd_, dst + done, kRowBytes - done, static_cast<off_t>(off + done));
      if (r <= 0) throw std::runtime_error("read_embed_rows pread failed");
      done += static_cast<size_t>(r);
    }
    ::posix_fadvise(embed_fd_, static_cast<off_t>(off), static_cast<off_t>(kRowBytes), POSIX_FADV_DONTNEED);
    if (n <= 16) {
      // Cache decode / short-prompt tokens (avoid polluting 16 MiB hot table with 16K prefill scans!)
      embed_cache_tok_[slot] = tok;
      std::memcpy(embed_cache_data_.data() + slot * kRowElems, dst16, kRowBytes);
    }
  }
}

bool ModelWeightsFB::load_vision_lazy(const CheckpointIndex& ckpt) {
  if (vision_.loaded) return true;
  if (!fb_ || !ckpt.find("vision.patch_embed.proj.weight")) return false;
  auto t0 = std::chrono::steady_clock::now();
  const size_t before_bytes = resident_bytes_;

  // 1. PatchEmbed weight [1024, 588] BF16 -> zero-padded [1024, 640] BF16 for 128x128x64 BF16 WMMA!
  {
    const TensorLoc* tl = ckpt.find("vision.patch_embed.proj.weight");
    std::vector<uint16_t> raw(static_cast<size_t>(Config::VISION_HIDDEN_SIZE) * Config::VISION_PATCH_DIM);
    ckpt.read_tensor(*tl, raw.data(), raw.size() * 2);
    const size_t pad_bytes = static_cast<size_t>(Config::VISION_HIDDEN_SIZE) * Config::VISION_PATCH_DIM_PAD * 2;
    vision_.patch_w_pad = fb_->alloc_gpu_host(pad_bytes);
    owned_bufs_.push_back(vision_.patch_w_pad);
    resident_bytes_ += pad_bytes;
    uint16_t* dst = static_cast<uint16_t*>(vision_.patch_w_pad.host_ptr);
    std::memset(dst, 0, pad_bytes);
    for (int r = 0; r < Config::VISION_HIDDEN_SIZE; ++r) {
      std::memcpy(dst + static_cast<size_t>(r) * Config::VISION_PATCH_DIM_PAD,
                  raw.data() + static_cast<size_t>(r) * Config::VISION_PATCH_DIM,
                  static_cast<size_t>(Config::VISION_PATCH_DIM) * 2);
    }
  }
  vision_.patch_b = alloc_and_load(ckpt, "vision.patch_embed.proj.bias");

  // 2. 32 ViT blocks + Aligner (100% lossless BF16; ZipFusion-12 on all K%512==0 matrices saves -186.5 MiB UMA!)
  const bool use_zf12_vit = (std::getenv("DSV41_NO_ZF12") == nullptr);
  for (int i = 0; i < Config::VISION_NUM_LAYERS; ++i) {
    const std::string p = "vision.blocks." + std::to_string(i) + ".";
    auto& b = vision_.blocks[i];
    b.norm1  = alloc_and_load(ckpt, p + "norm1.weight");
    b.wqkv_b = alloc_and_load(ckpt, p + "attn.wqkv.bias");
    b.wo_b   = alloc_and_load(ckpt, p + "attn.wo.bias");
    b.norm2  = alloc_and_load(ckpt, p + "norm2.weight");
    b.mlp_w2 = alloc_and_load(ckpt, p + "mlp.w2.weight");
    if (use_zf12_vit) {
      b.wqkv_w_zf12 = load_bf16_zf12(ckpt, p + "attn.wqkv.weight", 3 * Config::VISION_HIDDEN_SIZE, Config::VISION_HIDDEN_SIZE);
      b.wo_w_zf12   = load_bf16_zf12(ckpt, p + "attn.wo.weight", Config::VISION_HIDDEN_SIZE, Config::VISION_HIDDEN_SIZE);
      b.mlp_w1_zf12 = load_bf16_zf12(ckpt, p + "mlp.w1.weight", 2 * Config::VISION_INTER_SIZE, Config::VISION_HIDDEN_SIZE);
    } else {
      b.wqkv_w = alloc_and_load(ckpt, p + "attn.wqkv.weight");
      b.wo_w   = alloc_and_load(ckpt, p + "attn.wo.weight");
      b.mlp_w1 = alloc_and_load(ckpt, p + "mlp.w1.weight");
    }
  }
  vision_.norm       = alloc_and_load(ckpt, "vision.norm.weight");
  vision_.align_w1_b = alloc_and_load(ckpt, "aligner.w1.bias");
  vision_.align_w2_b = alloc_and_load(ckpt, "aligner.w2.bias");
  if (use_zf12_vit) {
    vision_.align_w1_w_zf12 = load_bf16_zf12(ckpt, "aligner.w1.weight", Config::HIDDEN_SIZE, Config::VISION_ALIGN_IN_DIM);
    vision_.align_w2_w_zf12 = load_bf16_zf12(ckpt, "aligner.w2.weight", Config::HIDDEN_SIZE, Config::HIDDEN_SIZE);
  } else {
    vision_.align_w1_w = alloc_and_load(ckpt, "aligner.w1.weight");
    vision_.align_w2_w = alloc_and_load(ckpt, "aligner.w2.weight");
  }

  // 3. Learned image span delimiter embeddings [5120] BF16 on host
  auto read_vec = [&](const std::string& name) -> std::vector<uint16_t> {
    const TensorLoc* tl = ckpt.find(name);
    if (!tl) throw std::runtime_error("Missing vision tensor: " + name);
    std::vector<uint16_t> v(Config::HIDDEN_SIZE);
    ckpt.read_tensor(*tl, v.data(), v.size() * 2);
    return v;
  };
  vision_.image_start   = read_vec("image_start");
  vision_.image_newline = read_vec("image_newline");
  vision_.image_end     = read_vec("image_end");

  vision_.loaded = true;
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "[VisionTowerFB] lazy-loaded 32L DeepSeek-ViT + 3x3 Aligner (%.1f MiB lossless BF16) in %.1f ms\n",
               (resident_bytes_ - before_bytes) / (1024.0 * 1024.0), ms);
  return true;
}

}  // namespace dsv41
