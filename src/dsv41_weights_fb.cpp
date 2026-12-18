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

Fp8LinearFB ModelWeightsFB::load_fp8(const CheckpointIndex& ckpt, const std::string& prefix,
                                     int N, int K, bool optional) {
  Fp8LinearFB out;
  out.N = N;
  out.K = K;
  out.w = alloc_and_load(ckpt, prefix + ".weight", optional);
  if (!out.w.valid()) return out;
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

  lw.wq_a = load_fp8(ckpt, p + "attn.wq_a", Config::Q_LORA_RANK, Config::HIDDEN_SIZE);
  lw.wq_b = load_fp8(ckpt, p + "attn.wq_b", Config::NUM_HEADS * Config::HEAD_DIM, Config::Q_LORA_RANK);
  lw.wkv  = load_fp8(ckpt, p + "attn.wkv", Config::HEAD_DIM, Config::HIDDEN_SIZE);
  lw.wo_a = load_fp8(ckpt, p + "attn.wo_a", Config::O_GROUPS * Config::O_LORA_RANK,
                     Config::HEADS_PER_GROUP * Config::HEAD_DIM);
  lw.wo_b = load_fp8(ckpt, p + "attn.wo_b", Config::HIDDEN_SIZE, Config::O_GROUPS * Config::O_LORA_RANK);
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
                           Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, Config::Q_LORA_RANK);
    lw.idx_weights_proj = alloc_and_load(ckpt, p + "attn.indexer.weights_proj.weight");
    lw.idx_wk = alloc_and_load(ckpt, p + "attn.indexer.wk.weight", true);
    lw.idx_k_norm = alloc_and_load(ckpt, p + "attn.indexer.k_norm.weight", true);
  }
  if (!is_draft && Config::engram_idx(layer_id) >= 0 && ckpt.find(p + "engram.wkv.weight")) {
    lw.has_engram = true;
    lw.eng_wkv = load_fp8(ckpt, p + "engram.wkv",
                          Config::HIDDEN_SIZE * (Config::HC_MULT + 1),
                          Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM);
    lw.eng_q_w = alloc_and_load(ckpt, p + "engram.q_weight");
    lw.eng_k_w = alloc_and_load(ckpt, p + "engram.k_weight");
  }

  lw.gate_w    = alloc_and_load(ckpt, p + "ffn.gate.weight");
  lw.gate_bias = alloc_and_load(ckpt, p + "ffn.gate.bias");
  lw.sh_w1 = load_fp8(ckpt, p + "ffn.shared_experts.w1", Config::MOE_INTER_SIZE, Config::HIDDEN_SIZE);
  lw.sh_w2 = load_fp8(ckpt, p + "ffn.shared_experts.w2", Config::HIDDEN_SIZE, Config::MOE_INTER_SIZE);
  lw.sh_w3 = load_fp8(ckpt, p + "ffn.shared_experts.w3", Config::MOE_INTER_SIZE, Config::HIDDEN_SIZE);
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

  if (load_head) {
    final_norm_  = alloc_and_load(ckpt, "norm.weight");
    head_weight_ = alloc_and_load(ckpt, "head.weight");
  }

  if (load_dspark && ckpt.find("mtp.0.main_proj.weight")) {
    dspark_.main_proj = load_fp8(ckpt, "mtp.0.main_proj", Config::HIDDEN_SIZE, Config::HIDDEN_SIZE * 3);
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

}  // namespace dsv41
