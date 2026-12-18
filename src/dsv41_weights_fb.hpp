#pragma once
#include "dsv41_config.hpp"
#include "iree_fullbox.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

struct Fp8LinearFB {
  FbBuf w; // [N, K] E4M3FN
  FbBuf s; // [N/32, K/32] E8M0
  int N = 0;
  int K = 0;
  bool valid() const { return w.valid(); }
};

// Wave 46B-1 (Brief #6 §1): 100% Bit-Exact Lossless ZipFusion-12 BF16 (12.01 bpw, 0 LDS LUT, O(1) row access!)
struct Bf16Zf12FB {
  FbBuf data;    // [N, K/512, 768 B]: 512 B sm8 + 256 B nib4 per 512-weight chunk
  FbBuf pal;     // 16 B (4x uint32_t -> 4 SGPRs, ZERO LDS!)
  FbBuf esc_off; // [N + 1] uint32_t CSR row offsets
  FbBuf esc_ent; // [max(1, n_esc)] uint32_t: (col:16) | (raw_bf16:16)
  int N = 0;
  int K = 0;
  uint32_t n_esc = 0;
  bool valid() const { return data.valid(); }
};

struct NpuPackedLinearFB {
  FbBuf w_i8;   // K128_VSW packed INT8 in pool_shared_host_ (GPU+NPU zero-copy!)
  FbBuf w_sc;   // [N_pad] FP32 per-row scales
  int N_actual = 0;
  int N_pad = 0;
  int K = 0;
  int sh_out = 7;
  bool valid() const { return w_i8.valid(); }
};

struct LayerWeightsFB {
  bool loaded = false;

  FbBuf hc_attn_fn, hc_attn_scale, hc_attn_base;
  FbBuf hc_ffn_fn, hc_ffn_scale, hc_ffn_base;

  FbBuf attn_norm, ffn_norm, q_norm, kv_norm;

  Fp8LinearFB wq_a, wq_b, wkv, wo_a, wo_b;
  FbBuf attn_sink;

  bool has_compressor = false;
  FbBuf comp_wkv, comp_wgate, comp_norm;
  Bf16Zf12FB comp_wkv_zf12, comp_wgate_zf12;

  bool has_indexer = false;
  Fp8LinearFB idx_wq_b;
  FbBuf idx_wk, idx_k_norm, idx_weights_proj;

  bool has_engram = false;
  Fp8LinearFB eng_wkv;
  FbBuf eng_q_w, eng_k_w;

  FbBuf gate_w, gate_bias;
  Bf16Zf12FB gate_w_zf12;
  Fp8LinearFB sh_w1, sh_w2, sh_w3;

  // Lazy-packed XDNA 2 K128_VSW INT8 weights for strix-fullbox prefill (M >= 512)
  NpuPackedLinearFB npu_wo_b;
  NpuPackedLinearFB npu_wq_b;
  NpuPackedLinearFB npu_sh_w13; // stacked [sh_w1 (2304), sh_w3 (2304), zero-pad (512)] -> N=5120, K=5120
  NpuPackedLinearFB npu_sh_w2;  // [5120, 2304]
};

// Packed 5-layer lookahead router window (N=2048, K=5120) for 32-core AIE2P i8_dec8_2048x5120.xdna!
struct NpuRouterWindowFB {
  int start_layer = -1; // covers layers [start_layer .. start_layer + n_layers - 1]
  int n_layers = 0;     // up to 5 (5 * 384 = 1920 <= 2048)
  FbBuf w_i8;           // [2048 * 5120] packed dec8 INT8 in pool_shared_host_
  std::vector<float> w_sc;   // [2048] per-row INT8 scale
  std::vector<float> bias;   // [2048] router gate_bias copied to host for instant CPU top-K!
  bool valid() const { return w_i8.valid(); }
};

struct DSparkWeightsFB {
  bool loaded = false;
  Fp8LinearFB main_proj;
  FbBuf main_norm;
  LayerWeightsFB layers[Config::NUM_DRAFT_LAYERS];
  FbBuf final_norm, markov_embed, markov_head, conf_proj;
};

class ModelWeightsFB {
 public:
  ModelWeightsFB() = default;
  ~ModelWeightsFB();
  ModelWeightsFB(const ModelWeightsFB&) = delete;
  ModelWeightsFB& operator=(const ModelWeightsFB&) = delete;

  void load(IreeFullBox& fb, const CheckpointIndex& ckpt, int layer_start, int layer_end,
            bool load_head, bool load_dspark, bool build_npu_routers);
  void ensure_npu_prefill_layer(int l);
  void free_all();

  void read_embed_rows(const int32_t* tokens, int n, uint16_t* dst_host_bf16) const;

  const LayerWeightsFB& layer(int l) const { return layers_[l]; }
  LayerWeightsFB& layer_mut(int l) { return layers_[l]; }
  const DSparkWeightsFB& dspark() const { return dspark_; }
  const NpuRouterWindowFB* npu_router_window(int start_l) const;

  const FbBuf& final_norm() const { return final_norm_; }
  const FbBuf& head_weight() const { return head_weight_; }
  const Bf16Zf12FB& head_weight_zf12() const { return head_weight_zf12_; }
  size_t resident_bytes() const { return resident_bytes_; }

 private:
  FbBuf alloc_and_load(const CheckpointIndex& ckpt, const std::string& name, bool optional = false);
  FbBuf alloc_and_load_f32_as_bf16(const CheckpointIndex& ckpt, const std::string& name);
  Bf16Zf12FB compress_bf16_zf12(const uint16_t* raw, int N, int K);
  Bf16Zf12FB load_bf16_zf12(const CheckpointIndex& ckpt, const std::string& name, int N, int K);
  void release_owned_buf(FbBuf& b);
  Fp8LinearFB load_fp8(const CheckpointIndex& ckpt, const std::string& prefix, int N, int K, bool optional = false);
  void load_layer(const CheckpointIndex& ckpt, LayerWeightsFB& lw, const std::string& prefix,
                  int layer_id, bool is_draft);
  void build_npu_router_windows();

  IreeFullBox* fb_ = nullptr;
  LayerWeightsFB layers_[Config::NUM_LAYERS];
  DSparkWeightsFB dspark_;
  FbBuf final_norm_, head_weight_;
  Bf16Zf12FB head_weight_zf12_;

  // Stride-1 overlapping 5-layer NPU router windows covering EVERY layer 1..39 (~390 MiB total!)
  std::vector<NpuRouterWindowFB> router_wins_;

  int embed_fd_ = -1;
  uint64_t embed_off_ = 0;

  // Wave 42: 16 MiB (1,638-row) direct-mapped host cache for embed.weight (kills ~95% of decode pread syscalls!)
  static constexpr size_t kEmbedCacheSlots = 1638;
  mutable std::vector<int32_t> embed_cache_tok_;
  mutable std::vector<uint16_t> embed_cache_data_;

  std::vector<FbBuf> owned_bufs_;
  size_t resident_bytes_ = 0;
};

}  // namespace dsv41
