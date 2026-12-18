#pragma once
#include "dsv41_config.hpp"
#include "iree_fullbox.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

// Wave 46B-2 (Brief #6 §1): 100% Bit-Exact Lossless Huff-8b u16-Ballot FP8 (6.67-6.75 bpw, 1 KiB Single-LDS!)
struct Fp8Huff8FB {
  FbBuf sm4;      // [N, K/2] packed 4-bit (sign:1 | man3:3) nibbles
  FbBuf stream;   // Wave32 ballot-compacted uint16_t stream (64 B aligned per tile)
  FbBuf tile_off; // [n_tiles + 1] uint32_t word offsets into stream (in uint16_t units)
  FbBuf dec_lut;  // 256 x uint32_t (1 KiB) Pre-Biased BF16 Huffman decode LUT
  uint8_t lanes_per_row = 32; // 32 (K%512==0) or 16 (hw16: K=1280,2304)
  uint8_t rows_per_tile = 2;  // 1, 2, 4, or 8
  uint8_t phase_mode = 7;     // 7 (row & 7) or 0 (hw16)
  bool valid() const { return sm4.valid(); }
};

struct Fp8LinearFB {
  FbBuf w; // [N, K] E4M3FN (empty when compressed to cmp!)
  FbBuf s; // [N/32, K/32] E8M0 (always raw cached!)
  Fp8Huff8FB cmp;
  int N = 0;
  int K = 0;
  bool is_compressed() const { return cmp.valid(); }
  bool valid() const { return w.valid() || cmp.valid(); }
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
  FbBuf eng_xk_w; // Wave 48 (TileKernels): pre-fused FP32 q_w * k_w [4, 5120] (80 KiB = exact same RAM!)

  FbBuf gate_w, gate_bias, gate_bias_vl;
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

// Wave 47 + 55B: Native Lossless BF16 Vision Tower (deepseek_v41_vision 32L + 3x3 aligner, ZipFusion-12 -186.5 MiB UMA!)
struct VisionBlockWeightsFB {
  FbBuf norm1;
  FbBuf wqkv_w, wqkv_b; // [3072, 1024], [3072] BF16
  Bf16Zf12FB wqkv_w_zf12;
  FbBuf wo_w, wo_b;     // [1024, 1024], [1024] BF16
  Bf16Zf12FB wo_w_zf12;
  FbBuf norm2;
  FbBuf mlp_w1, mlp_w2; // [5632, 1024], [1024, 2816] BF16
  Bf16Zf12FB mlp_w1_zf12;
};

struct VisionWeightsFB {
  bool loaded = false;
  FbBuf patch_w_pad; // [1024, 640] BF16 (588 zero-padded to 640 for 128x128x64 WMMA!)
  FbBuf patch_b;     // [1024] BF16
  VisionBlockWeightsFB blocks[Config::VISION_NUM_LAYERS];
  FbBuf norm;        // [1024] BF16
  FbBuf align_w1_w, align_w1_b; // [5120, 9216], [5120] BF16
  Bf16Zf12FB align_w1_w_zf12;
  FbBuf align_w2_w, align_w2_b; // [5120, 5120], [5120] BF16
  Bf16Zf12FB align_w2_w_zf12;
  std::vector<uint16_t> image_start;   // [5120] BF16 host copy for zero-latency span assembly
  std::vector<uint16_t> image_newline; // [5120] BF16
  std::vector<uint16_t> image_end;     // [5120] BF16
};

class ModelWeightsFB {
 public:
  ModelWeightsFB() = default;
  ~ModelWeightsFB();
  ModelWeightsFB(const ModelWeightsFB&) = delete;
  ModelWeightsFB& operator=(const ModelWeightsFB&) = delete;

  void load(IreeFullBox& fb, const CheckpointIndex& ckpt, int layer_start, int layer_end,
            bool load_head, bool load_dspark, bool build_npu_routers);
  bool load_vision_lazy(const CheckpointIndex& ckpt);
  void ensure_npu_prefill_layer(int l);
  void free_all();

  void read_embed_rows(const int32_t* tokens, int n, uint16_t* dst_host_bf16) const;

  const LayerWeightsFB& layer(int l) const { return layers_[l]; }
  LayerWeightsFB& layer_mut(int l) { return layers_[l]; }
  const DSparkWeightsFB& dspark() const { return dspark_; }
  const VisionWeightsFB& vision() const { return vision_; }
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
  Fp8LinearFB load_fp8(const CheckpointIndex& ckpt, const std::string& prefix, int N, int K,
                       bool optional = false, uint8_t lanes_per_row = 32,
                       uint8_t rows_per_tile = 2, uint8_t phase_mode = 7,
                       bool allow_huff8 = true);
  Fp8Huff8FB compress_fp8_huff8(const uint8_t* raw, int N, int K,
                                uint8_t lanes_per_row, uint8_t rows_per_tile, uint8_t phase_mode);
  void load_layer(const CheckpointIndex& ckpt, LayerWeightsFB& lw, const std::string& prefix,
                  int layer_id, bool is_draft);
  void build_npu_router_windows();

  IreeFullBox* fb_ = nullptr;
  LayerWeightsFB layers_[Config::NUM_LAYERS];
  DSparkWeightsFB dspark_;
  VisionWeightsFB vision_;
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
  size_t huff8_raw_bytes_ = 0;
  size_t huff8_cmp_bytes_ = 0;
  double huff8_enc_ms_ = 0.0;
  bool huff8_self_tested_ = false;
};

}  // namespace dsv41
