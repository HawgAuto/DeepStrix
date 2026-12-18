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

// Wave 57C (Brief #8 §0.1 W8-L2): Exact 8/8 LPDDR5X Channel Phase Table for 896 B ZipFP8-7-Reg3b Chunks!
static inline int zip7_chunk_phase_host(int wave_row, int n_chunks, uint8_t lpr) {
  if (lpr == 8)        return 0;                       // wq_b (nc=5), sh_w2 (nc=9) -> 8/8 exact!
  if (n_chunks == 8) {
    const int q = (wave_row >> 1) & 3;
    return (q == 0) ? 0 : ((q == 1) ? 6 : ((q == 2) ? 4 : 1));
  }
  if (n_chunks == 4)   return (wave_row >> 2) & 3;     // wo_a (K=4096) -> 8/8 exact!
  return 0;                                            // sh13/wqa/wkv/eng/dspark -> 8/8 exact!
}

// Wave 57C: 100% Bit-Exact Zero-bperm / Zero-saveexec / Zero-K-LDS ZipFP8-7-Reg3b Codec (~7.25 bpw!)
//   - Fixed plane (out.sm4): 896 B/wave-chunk = 512 B sm4 (b128) + 384 B e3 (b96) = 0.875 * N * K bytes
//   - Aux plane (out.stream): [w_esc_reg (256B-padded) | w_csr_ent (u32: col16 | raw_fp8<<16)]
//   - Row offsets (out.tile_off): w_row_off[N + 1]
//   - SGPR palette (out.dec_lut, 64 B): {s_lo, s_hi, r_lo, r_hi, csr_base_u32, reg64_flag, e4_lo, e4_hi, re4_lo, re4_hi}
Fp8Huff8FB ModelWeightsFB::compress_fp8_huff8(
    const uint8_t* raw, int N, int K,
    uint8_t lanes_per_row, uint8_t rows_per_tile, uint8_t phase_mode) {
  auto t0 = std::chrono::steady_clock::now();
  Fp8Huff8FB out;
  out.lanes_per_row = lanes_per_row;
  out.rows_per_tile = rows_per_tile;
  out.phase_mode = phase_mode;

  const bool use_reg64 = (phase_mode != 0);
  const int max_slots = use_reg64 ? 21 : 10;
  const int n_tiles = N / rows_per_tile;
  const int n_chunks = (lanes_per_row == 32) ? (K >> 10) : (K >> 8);
  const int n_wg_rows = (lanes_per_row == 32) ? N : (N >> 2);
  constexpr int NT = 16;

  // 1. Parallel 16-thread exp4 histogram -> Top-7 normal pal7[0..6] + next-7 normal r_pal[1..7] (NEVER e4==0!)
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

  uint8_t pal7[7];
  uint8_t r_pal[8] = {};
  uint8_t exp_to_pal7[16];
  uint8_t exp_to_rpal[16];
  for (int s = 0; s < 16; ++s) {
    exp_to_pal7[s] = 7u;
    exp_to_rpal[s] = 0u;
  }
  for (int k = 0; k < 7; ++k) {
    pal7[k] = static_cast<uint8_t>(norm_ord[k]);
    exp_to_pal7[pal7[k]] = static_cast<uint8_t>(k);
  }
  for (int k = 1; k <= 7; ++k) {
    r_pal[k] = static_cast<uint8_t>(norm_ord[6 + k]);
    exp_to_rpal[r_pal[k]] = static_cast<uint8_t>(k);
  }

  // Pack 10-word SGPR palette (40 B inside 64 B dec_lut, 0 B LDS!)
  uint32_t w_pal[10] = {};
  for (int k = 0; k < 7; ++k) {
    uint32_t E = static_cast<uint32_t>(pal7[k]) + 120u;
    uint32_t e4 = static_cast<uint32_t>(pal7[k]);
    if (k < 4) {
      w_pal[0] |= (E << (8 * k));
      w_pal[6] |= (e4 << (8 * k));
    } else {
      w_pal[1] |= (E << (8 * (k - 4)));
      w_pal[7] |= (e4 << (8 * (k - 4)));
    }
  }
  // r_pal[0] stays 0x00 (CSR zero placeholder!)
  for (int k = 1; k <= 7; ++k) {
    uint32_t E = static_cast<uint32_t>(r_pal[k]) + 120u;
    uint32_t e4 = static_cast<uint32_t>(r_pal[k]);
    if (k < 4) {
      w_pal[2] |= (E << (8 * k));
      w_pal[8] |= (e4 << (8 * k));
    } else {
      w_pal[3] |= (E << (8 * (k - 4)));
      w_pal[9] |= (e4 << (8 * (k - 4)));
    }
  }

  // 2. Allocate fixed 896 B chunk plane out.sm4 = 0.875 * N * K bytes
  const size_t fixed_bytes = static_cast<size_t>(n_wg_rows) * static_cast<size_t>(n_chunks) * 224ULL * sizeof(uint32_t);
  out.sm4 = fb_->alloc_gpu_host(fixed_bytes, 256);
  uint32_t* chunks_dst = static_cast<uint32_t*>(out.sm4.host_ptr);

  std::vector<uint64_t> tile_esc(static_cast<size_t>(n_tiles) * 32ULL, 0ULL);
  std::vector<std::vector<uint32_t>> row_csr(N);

  {
    std::vector<std::thread> ths;
    const int n_threads = std::min(NT, std::max(1, n_tiles));
    for (int ti = 0; ti < n_threads; ++ti) {
      ths.emplace_back([&, ti]() {
        int t0_i = (n_tiles * ti) / n_threads;
        int t1_i = (n_tiles * (ti + 1)) / n_threads;

        for (int tidx = t0_i; tidx < t1_i; ++tidx) {
          uint64_t esc_reg[32] = {};
          int esc_cnt[32] = {};
          const int tile_row0 = tidx * rows_per_tile;

          auto encode_32w = [&](int r, int h0, int h1, int l, uint32_t* cp) {
            const uint8_t* src_r = raw + static_cast<size_t>(r) * K;
            auto& csr = row_csr[r];
            uint32_t sm4_v[4] = {};
            uint32_t g[8] = {};
            for (int q = 0; q < 8; ++q) {
              const int col_q = (q < 4) ? ((h0 << 4) + (q << 2)) : ((h1 << 4) + ((q - 4) << 2));
              uint8_t bs[4];
              uint32_t p7[4];
              int n_non7 = 0;
              int single_i = -1;
              uint32_t single_ridx = 0;
              for (int i = 0; i < 4; ++i) {
                bs[i] = src_r[col_q + i];
                uint32_t e4 = (bs[i] >> 3) & 0x0fu;
                p7[i] = exp_to_pal7[e4];
                if (p7[i] == 7u) {
                  n_non7++;
                  single_i = i;
                  single_ridx = exp_to_rpal[e4];
                }
              }
              uint32_t sm_q[4];
              uint32_t e3_q[4];
              if (n_non7 == 0) {
                for (int i = 0; i < 4; ++i) {
                  e3_q[i] = p7[i];
                  sm_q[i] = ((bs[i] >> 4) & 8u) | (bs[i] & 7u);
                }
              } else if (n_non7 == 1 && single_ridx != 0u && esc_cnt[l] < max_slots) {
                for (int i = 0; i < 4; ++i) {
                  e3_q[i] = (i == single_i) ? 7u : p7[i];
                  sm_q[i] = ((bs[i] >> 4) & 8u) | (bs[i] & 7u);
                }
                esc_reg[l] |= (static_cast<uint64_t>(single_ridx) << (esc_cnt[l] * 3));
                esc_cnt[l]++;
              } else {
                // CSR fallback (subnormal/zero e4==0, rank 14, >=2 non-pal7 in quad, or esc_reg full)
                for (int i = 0; i < 4; ++i) {
                  if (p7[i] < 7u) {
                    e3_q[i] = p7[i];
                    sm_q[i] = ((bs[i] >> 4) & 8u) | (bs[i] & 7u);
                  } else {
                    e3_q[i] = 7u;
                    sm_q[i] = 0u;
                    if (bs[i] != 0x00u) {
                      csr.push_back(static_cast<uint32_t>(col_q + i) | (static_cast<uint32_t>(bs[i]) << 16));
                    }
                  }
                }
                if (esc_cnt[l] < max_slots) {
                  // Push 0 slot (r_pal[0]==0x00) to keep esc_reg synced with branchless rsh = has7 ? 3 : 0!
                  esc_cnt[l]++;
                }
              }
              const int widx = q >> 1;
              const int nib_sh = (q & 1) ? 4 : 0;
              uint32_t gq = 0u;
              for (int i = 0; i < 4; ++i) {
                sm4_v[widx] |= (sm_q[i] << (8 * i + nib_sh));
                gq |= (e3_q[i] << (8 * i));
              }
              g[q] = gq;
            }
            uint32_t* sm_dst = cp + l * 4;
            sm_dst[0] = sm4_v[0];
            sm_dst[1] = sm4_v[1];
            sm_dst[2] = sm4_v[2];
            sm_dst[3] = sm4_v[3];
            uint32_t* e3_dst = cp + 128 + l * 3;
            e3_dst[0] = g[0] | (g[1] << 3) | ((g[6] & 0x03030303u) << 6);
            e3_dst[1] = g[2] | (g[3] << 3) | ((g[7] & 0x03030303u) << 6);
            e3_dst[2] = g[4] | (g[5] << 3) | (((g[6] >> 2) & 0x01010101u) << 6) | (((g[7] >> 2) & 0x01010101u) << 7);
          };

          if (lanes_per_row == 32) {
            for (int ri = 0; ri < rows_per_tile; ++ri) {
              const int r = tile_row0 + ri;
              uint32_t* row_c = chunks_dst + static_cast<size_t>(r) * n_chunks * 224ULL;
              const int ph = zip7_chunk_phase_host(r, n_chunks, 32);
              for (int c = 0; c < n_chunks; ++c) {
                int cidx = c + ph;
                if (cidx >= n_chunks) cidx -= n_chunks;
                uint32_t* cp = row_c + static_cast<size_t>(cidx) * 224ULL;
                for (int l = 0; l < 32; ++l) {
                  const int h0 = (cidx << 6) + l;
                  encode_32w(r, h0, h0 + 32, l, cp);
                }
              }
            }
          } else {
            // 8 lanes/row -> 4 rows/wave (sub = lane>>3, lane8 = lane&7), phase = 0
            const int r_groups = rows_per_tile >> 2;
            for (int rg = 0; rg < r_groups; ++rg) {
              const int wg_row = (tile_row0 >> 2) + rg;
              uint32_t* grp_c = chunks_dst + static_cast<size_t>(wg_row) * n_chunks * 224ULL;
              for (int c = 0; c < n_chunks; ++c) {
                uint32_t* cp = grp_c + static_cast<size_t>(c) * 224ULL;
                for (int l = 0; l < 32; ++l) {
                  const int r = (wg_row << 2) + (l >> 3);
                  const int lane8 = l & 7;
                  const int h0 = (c << 4) + lane8;
                  encode_32w(r, h0, h0 + 8, l, cp);
                }
              }
            }
          }

          for (int l = 0; l < 32; ++l) {
            tile_esc[static_cast<size_t>(tidx) * 32ULL + l] = esc_reg[l];
          }
        }
      });
    }
    for (auto& t : ths) t.join();
  }

  // 3. Build contiguous out.stream = [w_esc_reg (256B-padded) | w_csr_ent], out.tile_off = w_row_off[N+1], out.dec_lut = w_pal
  const size_t esc_u32_raw = static_cast<size_t>(n_tiles) * 32ULL * (use_reg64 ? 2ULL : 1ULL);
  const size_t csr_base_u32 = (esc_u32_raw + 63ULL) & ~63ULL;
  size_t total_csr = 0;
  for (int r = 0; r < N; ++r) total_csr += row_csr[r].size();

  const size_t stream_bytes = (csr_base_u32 + total_csr + 32ULL) * sizeof(uint32_t);
  const size_t off_bytes = static_cast<size_t>(N + 1) * sizeof(uint32_t);
  const size_t raw_bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
  const size_t cmp_bytes = fixed_bytes + stream_bytes + off_bytes + 64ULL;

  // Zero-expansion safety: if tensor doesn't compress >= 4%, fall back to raw!
  if (cmp_bytes * 100ULL >= raw_bytes * 96ULL) {
    fb_->free_buf(out.sm4);
    return Fp8Huff8FB{};
  }

  w_pal[4] = static_cast<uint32_t>(csr_base_u32);
  w_pal[5] = use_reg64 ? 1u : 0u;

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
  std::memcpy(out.dec_lut.host_ptr, w_pal, sizeof(w_pal));

  uint32_t* h_str = static_cast<uint32_t*>(out.stream.host_ptr);
  std::memset(h_str, 0, csr_base_u32 * sizeof(uint32_t));
  if (use_reg64) {
    uint64_t* h_esc64 = reinterpret_cast<uint64_t*>(h_str);
    std::memcpy(h_esc64, tile_esc.data(), tile_esc.size() * sizeof(uint64_t));
  } else {
    for (size_t i = 0; i < tile_esc.size(); ++i) {
      h_str[i] = static_cast<uint32_t>(tile_esc[i]);
    }
  }
  uint32_t* h_csr = h_str + csr_base_u32;
  uint32_t* h_off = static_cast<uint32_t*>(out.tile_off.host_ptr);
  uint32_t cur_csr = 0;
  for (int r = 0; r < N; ++r) {
    h_off[r] = cur_csr;
    if (!row_csr[r].empty()) {
      std::memcpy(h_csr + cur_csr, row_csr[r].data(), row_csr[r].size() * sizeof(uint32_t));
      cur_csr += static_cast<uint32_t>(row_csr[r].size());
    }
  }
  h_off[N] = cur_csr;
  std::memset(h_csr + cur_csr, 0, 32ULL * sizeof(uint32_t));

  // One-time exact bit-level ZipFP8-7-Reg3b round-trip self-test on tile 0!
  if (!huff8_self_tested_) {
    huff8_self_tested_ = true;
    auto sim_perm = [](uint32_t src0, uint32_t src1, uint32_t sel) -> uint32_t {
      uint32_t res = 0u;
      for (int b = 0; b < 4; ++b) {
        uint32_t s = (sel >> (8 * b)) & 0xffu;
        uint32_t v = (s < 4u) ? ((src1 >> (8 * s)) & 0xffu)
                              : (s < 8u ? ((src0 >> (8 * (s - 4u))) & 0xffu) : 0u);
        res |= (v << (8 * b));
      }
      return res;
    };
    auto sim_unpack4 = [&](uint32_t sm_byte, uint32_t e3_4b, uint32_t& rlo, uint32_t& rhi) -> uint32_t {
      uint32_t e0 = sim_perm(w_pal[7], w_pal[6], e3_4b);
      uint32_t m7 = (e3_4b + 0x01010101u) & 0x08080808u;
      uint32_t ee = sim_perm(w_pal[9], w_pal[8], rlo & 7u) & 0xffu;
      uint32_t pos = m7 ? static_cast<uint32_t>(__builtin_ctz(m7)) : 32u;
      uint32_t sh_b = pos & 24u;
      bool has7 = (m7 != 0u);
      uint32_t e4 = has7 ? (e0 | (ee << sh_b)) : e0;
      uint32_t rsh = has7 ? 3u : 0u;
      if (use_reg64) {
        uint64_t comb = (static_cast<uint64_t>(rhi) << 32) | rlo;
        comb >>= rsh;
        rlo = static_cast<uint32_t>(comb);
        rhi = static_cast<uint32_t>(comb >> 32);
      } else {
        rlo >>= rsh;
      }
      return (sm_byte & 0x80808080u) | ((e4 & 0x0f0f0f0fu) << 3) | ((sm_byte >> 4) & 0x07070707u);
    };
    uint32_t rlo[32], rhi[32];
    for (int l = 0; l < 32; ++l) {
      if (use_reg64) {
        uint64_t rv = reinterpret_cast<const uint64_t*>(h_str)[l];
        rlo[l] = static_cast<uint32_t>(rv);
        rhi[l] = static_cast<uint32_t>(rv >> 32);
      } else {
        rlo[l] = h_str[l];
        rhi[l] = 0u;
      }
    }
    std::vector<uint8_t> recon(static_cast<size_t>(rows_per_tile) * K, 0);
    auto sim_chunk = [&](int r, int h0, int h1, int l, const uint32_t* cp) {
      const uint32_t* sm_v = cp + l * 4;
      const uint32_t* e3_v = cp + 128 + l * 3;
      uint32_t w0 = e3_v[0], w1 = e3_v[1], w2 = e3_v[2];
      uint32_t g[8];
      g[0] =  w0       & 0x07070707u;
      g[1] = (w0 >> 3) & 0x07070707u;
      g[2] =  w1       & 0x07070707u;
      g[3] = (w1 >> 3) & 0x07070707u;
      g[4] =  w2       & 0x07070707u;
      g[5] = (w2 >> 3) & 0x07070707u;
      uint32_t t0 = (w0 >> 6) & 0x03030303u;
      uint32_t t1 = (w1 >> 6) & 0x03030303u;
      uint32_t t2 = (w2 >> 6) & 0x03030303u;
      g[6] = t0 | ((t2 & 0x01010101u) << 2);
      g[7] = t1 | ((t2 & 0x02020202u) << 1);
      uint32_t* row_u32 = reinterpret_cast<uint32_t*>(recon.data() + static_cast<size_t>(r) * K);
      row_u32[h0 * 4 + 0] = sim_unpack4((sm_v[0] << 4) & 0xf0f0f0f0u, g[0], rlo[l], rhi[l]);
      row_u32[h0 * 4 + 1] = sim_unpack4( sm_v[0]       & 0xf0f0f0f0u, g[1], rlo[l], rhi[l]);
      row_u32[h0 * 4 + 2] = sim_unpack4((sm_v[1] << 4) & 0xf0f0f0f0u, g[2], rlo[l], rhi[l]);
      row_u32[h0 * 4 + 3] = sim_unpack4( sm_v[1]       & 0xf0f0f0f0u, g[3], rlo[l], rhi[l]);
      row_u32[h1 * 4 + 0] = sim_unpack4((sm_v[2] << 4) & 0xf0f0f0f0u, g[4], rlo[l], rhi[l]);
      row_u32[h1 * 4 + 1] = sim_unpack4( sm_v[2]       & 0xf0f0f0f0u, g[5], rlo[l], rhi[l]);
      row_u32[h1 * 4 + 2] = sim_unpack4((sm_v[3] << 4) & 0xf0f0f0f0u, g[6], rlo[l], rhi[l]);
      row_u32[h1 * 4 + 3] = sim_unpack4( sm_v[3]       & 0xf0f0f0f0u, g[7], rlo[l], rhi[l]);
    };
    if (lanes_per_row == 32) {
      for (int ri = 0; ri < rows_per_tile; ++ri) {
        const uint32_t* row_c = chunks_dst + static_cast<size_t>(ri) * n_chunks * 224ULL;
        const int ph = zip7_chunk_phase_host(ri, n_chunks, 32);
        for (int c = 0; c < n_chunks; ++c) {
          int cidx = (c + ph) % n_chunks;
          const uint32_t* cp = row_c + static_cast<size_t>(cidx) * 224ULL;
          for (int l = 0; l < 32; ++l) sim_chunk(ri, (cidx << 6) + l, (cidx << 6) + l + 32, l, cp);
        }
      }
    } else {
      const int r_groups = rows_per_tile >> 2;
      for (int rg = 0; rg < r_groups; ++rg) {
        const uint32_t* grp_c = chunks_dst + static_cast<size_t>(rg) * n_chunks * 224ULL;
        for (int c = 0; c < n_chunks; ++c) {
          const uint32_t* cp = grp_c + static_cast<size_t>(c) * 224ULL;
          for (int l = 0; l < 32; ++l) sim_chunk((rg << 2) + (l >> 3), (c << 4) + (l & 7), (c << 4) + (l & 7) + 8, l, cp);
        }
      }
    }
    for (int r = 0; r < rows_per_tile; ++r) {
      for (uint32_t ei = h_off[r]; ei < h_off[r + 1]; ++ei) {
        uint32_t ent = h_csr[ei];
        recon[static_cast<size_t>(r) * K + (ent & 0xffffu)] = static_cast<uint8_t>(ent >> 16);
      }
      if (std::memcmp(recon.data() + static_cast<size_t>(r) * K, raw + static_cast<size_t>(r) * K, K) != 0) {
        throw std::runtime_error("ZipFP8-7-Reg3b Wave32 self-test MISMATCH!");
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
  // Wave 57C (Brief #8 §0.1 W8-L2): Hybrid ZipFP8-7-Reg3b DEFAULT ON for wq_a+wkv + sh_w1+w3 + sh_w2 (0xc3):
  // beats RAW SWAR on BOTH T=1 speed (17.56 vs 17.36 tok/s, -0.65 ms/p) AND UMA (-139.6 MiB in ~430 ms)!
  // Opt-out: DSV41_NO_ZIPFP8=1 (pure RAW SWAR). Max UMA (-550+ MiB): DSV41_ZIPFP8_ALL=1. Debug: DSV41_ZIPFP8_MASK=0x..
  static const bool disable_zip7 = (std::getenv("DSV41_NO_ZIPFP8") != nullptr);
  static const bool all_zip7     = (std::getenv("DSV41_ZIPFP8_ALL") != nullptr);
  static const uint32_t zip7_mask = []() -> uint32_t {
    if (const char* m = std::getenv("DSV41_ZIPFP8_MASK")) {
      return static_cast<uint32_t>(std::strtoul(m, nullptr, 0));
    }
    return all_zip7 ? 0xffffffffu : 0x000000c3u;
  }();
  uint32_t bit = 1u << 8; // main_proj / other (enabled under DSV41_ZIPFP8_ALL=1)
  if (prefix.find("wq_a") != std::string::npos)          bit = 1u << 0;
  else if (prefix.find("wkv") != std::string::npos)      bit = 1u << 1;
  else if (prefix.find("idx_wq_b") != std::string::npos || prefix.find("indexer.wq_b") != std::string::npos) bit = 1u << 2;
  else if (prefix.find("wq_b") != std::string::npos)     bit = 1u << 3;
  else if (prefix.find("wo_a") != std::string::npos)     bit = 1u << 4;
  else if (prefix.find("wo_b") != std::string::npos)     bit = 1u << 5;
  else if (prefix.find("shared_experts.w1") != std::string::npos) bit = 1u << 6;
  else if (prefix.find("shared_experts.w3") != std::string::npos) bit = 1u << 6;
  else if (prefix.find("shared_experts.w2") != std::string::npos) bit = 1u << 7;
  const int align_k = (lanes_per_row == 32) ? 1024 : 256;
  const bool can_cmp = allow_huff8 && !disable_zip7 && ((zip7_mask & bit) != 0u) && ((K % align_k) == 0) && ((N % rows_per_tile) == 0);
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

  lw.wq_a = load_fp8(ckpt, p + "attn.wq_a", Config::Q_LORA_RANK, Config::HIDDEN_SIZE, false, 32, 1, 0, true);
  lw.wq_b = load_fp8(ckpt, p + "attn.wq_b", Config::NUM_HEADS * Config::HEAD_DIM, Config::Q_LORA_RANK, false, 8, 4, 0, true);
  lw.wkv  = load_fp8(ckpt, p + "attn.wkv", Config::HEAD_DIM, Config::HIDDEN_SIZE, false, 32, 1, 0, true);
  lw.wo_a = load_fp8(ckpt, p + "attn.wo_a", Config::O_GROUPS * Config::O_LORA_RANK,
                     Config::HEADS_PER_GROUP * Config::HEAD_DIM, false, 32, 1, 0, true);
  lw.wo_b = load_fp8(ckpt, p + "attn.wo_b", Config::HIDDEN_SIZE, Config::O_GROUPS * Config::O_LORA_RANK, false, 32, 1, 0, true);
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
                           Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, Config::Q_LORA_RANK, false, 8, 4, 0, true);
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
  lw.sh_w1 = load_fp8(ckpt, p + "ffn.shared_experts.w1", Config::MOE_INTER_SIZE, Config::HIDDEN_SIZE, false, 32, 1, 0, true);
  lw.sh_w2 = load_fp8(ckpt, p + "ffn.shared_experts.w2", Config::HIDDEN_SIZE, Config::MOE_INTER_SIZE, false, 8, 4, 0, true);
  lw.sh_w3 = load_fp8(ckpt, p + "ffn.shared_experts.w3", Config::MOE_INTER_SIZE, Config::HIDDEN_SIZE, false, 32, 1, 0, true);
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
    dspark_.main_proj = load_fp8(ckpt, "mtp.0.main_proj", Config::HIDDEN_SIZE, Config::HIDDEN_SIZE * 3, false, 32, 1, 0, true);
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
    std::fprintf(stderr, "[ZipFP8-7-Reg3b] compressed %.1f -> %.1f MiB FP8 (%.3f bpw, -%.2f%%, -%.1f MiB UMA, 0 B K-LDS, 0-bit-diff self-test OK) in %.1f ms\n",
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
