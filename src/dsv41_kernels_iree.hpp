#pragma once
#include "iree_fullbox.hpp"
#include <cstdint>

namespace dsv41 {

// Wave 34A (Blueprint A): 64-byte flat tile descriptor & 16-byte gather span for Grouped Prefill MXFP4 WMMA!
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

// Pure zero-HIP / zero-ROCm / zero-XRT GPU+NPU kernel registry backed by libiree.so (.hsaco + .xdna)!
class FullBoxKernels {
 public:
  void init(IreeFullBox& fb, const std::string& build_dir);
  void free_all();

  // MXFP4 routed expert kernels (pal32 != 0 -> GPU-native lossless 2-bit E8M0 scales!)
  void mxfp4_gemv(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                  const FbBuf& w_code, size_t wc_off, const FbBuf& w_scale, size_t ws_off,
                  int T, int N, int K, bool out_bf16, bool accum_y, float row_scale, uint32_t pal32 = 0u);
  void mxfp4_batch_w1w3_off(const FbBuf& gate_batch, const FbBuf& up_batch,
                            const FbBuf& x_bf16, const FbBuf& cache_buf, const FbBuf& desc_buf,
                            int count, int N, int K);
  void mxfp4_batch_w1w3_swiglu_aq_off(const FbBuf& mid_batch, const FbBuf& x_bf16,
                                      const FbBuf& cache_buf, const FbBuf& desc_buf,
                                      int count, int N, int K, float limit, size_t desc_off = 0,
                                      bool coh_scales = true);
  void mxfp4_batch_w2_accum_t1_off(const FbBuf& y_acc, const FbBuf& mid_batch,
                                   const FbBuf& cache_buf, const FbBuf& desc_buf,
                                   int count, int N, int K, size_t desc_off = 0, bool coh_scales = true);
  void mxfp4_batch_w2_accum_multi_off(const FbBuf& y_acc, const FbBuf& mid_batch,
                                      const FbBuf& cache_buf, const FbBuf& desc_buf,
                                      int T, int count, int N, int K, size_t desc_off = 0);
  void mxfp4_batch_dedup4_w1w3_swiglu_aq_off(const FbBuf& mid_batch, const FbBuf& x_bf16,
                                             const FbBuf& cache_buf, const FbBuf& desc_buf,
                                             size_t desc_off, int count, int N, int K, float limit,
                                             int max_grid_y = 0, int max_t = 5, bool is_slab = false);
  void mxfp4_batch_dedup4_w2_accum_off(const FbBuf& y_acc, const FbBuf& mid_batch,
                                       const FbBuf& cache_buf, const FbBuf& desc_buf,
                                       size_t desc_off, int T, int count, int N, int K,
                                       bool is_slab = false);
  // Wave 21B: Batched Prefill 16-bit-Token-Index VOPD for up to 32 tiny (nt=1..3) experts!
  void mxfp4_batch_pf3_w1w3_swiglu_aq_off(const FbBuf& mid_batch, const FbBuf& x_bf16,
                                          const FbBuf& cache_buf, const FbBuf& desc_buf,
                                          size_t desc_off, int count, int N, int K, float limit);
  void mxfp4_batch_pf3_w2_accum_off(const FbBuf& y_acc, const FbBuf& mid_batch,
                                    const FbBuf& cache_buf, const FbBuf& desc_buf,
                                    size_t desc_off, int count, int N, int K);
  // Wave 56B (Brief #7 §4): Batched Prefill 32-bit-Token-Index VOPD for up to 32 small (nt=1..8) experts!
  void mxfp4_batch_pf8_w1w3_swiglu_aq_off(const FbBuf& mid_batch, const FbBuf& x_bf16,
                                          const FbBuf& cache_buf, const FbBuf& row_idxs,
                                          const FbBuf& desc_buf, size_t desc_off,
                                          int count, int N, int K, float limit);
  void mxfp4_batch_pf8_w2_accum_off(const FbBuf& y_acc, const FbBuf& mid_batch,
                                    const FbBuf& cache_buf, const FbBuf& row_idxs,
                                    const FbBuf& route_wts, const FbBuf& desc_buf,
                                    size_t desc_off, int count, int N, int K);
  void dspark_build_dedup4_desc(const FbBuf& desc_buf, size_t desc_off,
                                const FbBuf& topk_idx, const FbBuf& topk_w,
                                const FbBuf& slab_meta, int dl, int B, int top_k, int n_exp);
  void mxfp4_w2_scatter(const FbBuf& y_acc, const FbBuf& mid_bf16,
                        const FbBuf& w_code, size_t wc_off, const FbBuf& w_scale, size_t ws_off,
                        int nt, const int32_t* tok_ids, const float* rweights, int N, int K,
                        uint32_t pal32 = 0u);
  void swiglu_actquant_bf16(const FbBuf& mid, size_t mid_off, const FbBuf& gate, size_t g_off,
                            const FbBuf& up, size_t u_off, int rows, int N, float limit);
  void mxfp4_wmma_gemm(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                       const FbBuf& w_code, size_t wc_off, const FbBuf& w_scale, size_t ws_off,
                       int M, int N, int K, bool out_bf16, bool accum_y, uint32_t pal32 = 0u);
  void mxfp4_wmma_gather_w1w3_swiglu_aq(const FbBuf& mid_bf16, const FbBuf& x_bf16,
                                        const FbBuf& w1_code, size_t w1c_off, const FbBuf& w1_scale, size_t w1s_off,
                                        const FbBuf& w3_code, size_t w3c_off, const FbBuf& w3_scale, size_t w3s_off,
                                        const FbBuf& row_idxs, size_t idxs_off,
                                        int M, int N, int K, float limit, uint32_t pal32 = 0u,
                                        bool direct_x = false);
  void mxfp4_wmma_w2_scatter_add(const FbBuf& y_acc, const FbBuf& x,
                                 const FbBuf& w_code, size_t wc_off, const FbBuf& w_scale, size_t ws_off,
                                 const FbBuf& row_idxs, size_t idxs_off, const FbBuf& route_wts, size_t wts_off,
                                 int M, int N, int K, uint32_t pal32 = 0u);
  // Wave 34A (Blueprint A): Multi-Expert Grouped Prefill MXFP4 WMMA (1 launch for up to 32 experts!)
  void gather_rows_grouped_bf16(const FbBuf& dst, const FbBuf& src, const FbBuf& row_idxs,
                                const FbBuf& spans, size_t spans_off, int total_rows, int n_spans, int D);
  void mxfp4_grouped_w1w3_swiglu_aq(const FbBuf& mid_bf16, const FbBuf& x_bf16, const FbBuf& xgath_bf16,
                                    const FbBuf& wbuf, const FbBuf& row_idxs,
                                    const FbBuf& tiles, size_t tiles_off, int n_tiles,
                                    int N, int K, float limit, int tail_mode);
  void mxfp4_grouped_w2_scatter(const FbBuf& y_acc, const FbBuf& mid_bf16, const FbBuf& wbuf,
                                const FbBuf& row_idxs, const FbBuf& route_wts,
                                const FbBuf& tiles, size_t tiles_off, int n_tiles,
                                int N, int K, int tail_mode);
  // Wave 59A (Brief #8 §2 / Guardrail #W8L3-2): Deterministic 0-ULP 6-Slot Grouped W2 WMMA + Canonical Reduce!
  void mxfp4_grouped_w2_6slot_tail(const FbBuf& y_slots_f32, const FbBuf& mid_bf16, const FbBuf& wbuf,
                                   const FbBuf& slot_row_idxs, const FbBuf& route_wts,
                                   const FbBuf& tiles, size_t tiles_off, int n_tiles,
                                   int N, int K);
  void reduce_moe_6slots_f32(const FbBuf& y_acc_f32, const FbBuf& slots_f32, int T, int D);
  // Wave 59A (Brief #8 §2 / Guardrails #W8L3-1 & #W8L3-5): Compaction-Invariant Philox-Gumbel + DeepConf Top-20!
  void head_gumbel_and_deepconf_top20(const FbBuf& out_tok, const FbBuf& out_conf,
                                      const FbBuf& logits_f32, const FbBuf& tok_meta,
                                      int T, int V);
  // Wave 59B (Brief #8 §2 / W8-L3): Best-of-N Zero-Copy Shared-Prefix Batched Kernels!
  void kv_norm_rope_aq_write_win_batched(const FbBuf& kv_bf16, const FbBuf& win_ring_pool,
                                         const FbBuf& norm_w, const FbBuf& cos_tab,
                                         const FbBuf& tok_meta,
                                         int B, int head_dim, int rope_dim, int win_size, float eps);
  void comp_cr2_step_batched(const FbBuf& comp_lat, const FbBuf& kv_state_pool, const FbBuf& sc_state_pool,
                             const FbBuf& cur_kv, const FbBuf& cur_sc, const FbBuf& norm_w,
                             const FbBuf& tok_meta, int B, int D, float eps);
  void comp_write_kv_idx_batched(const FbBuf& suf_comp_kv, const FbBuf& suf_idx_k,
                                 const FbBuf& comp_lat, const FbBuf& idx_k_tmp, const FbBuf& idx_k_norm,
                                 const FbBuf& cos_tab, const FbBuf& tok_meta,
                                 int B, int cr, int pref_slots, int suf_stride,
                                 int HD, int ID, int rope_dim, float eps);
  void indexer_scores_batched_split(const FbBuf& scores, const FbBuf& q_idx,
                                    const FbBuf& pref_idx_k, const FbBuf& suf_idx_k,
                                    const FbBuf& weights, const FbBuf* cand_mask,
                                    const FbBuf& tok_meta,
                                    int B, int comp_len, int pref_slots, int suf_stride);
  void sparse_attn_batched_rope_aq(const FbBuf& out_bf16, const FbBuf& q_bf16,
                                   const FbBuf& win_kv_pool,
                                   const FbBuf* pref_comp_kv, const FbBuf* suf_comp_kv,
                                   const FbBuf* comp_idxs,
                                   const FbBuf& attn_sink, const FbBuf& cos_tab,
                                   const FbBuf& tok_meta,
                                   int B, int win_size, int pref_slots, int suf_stride,
                                   int n_comp_sel, int H, int D, int rope_dim, float scale);

  // FP8 resident linear kernels
  void fp8_gemv(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                const FbBuf& w_code, const FbBuf& w_scale,
                int T, int N, int K, bool out_bf16, bool accum_y);
  void fp8_dual_gemv(const FbBuf& y0, const FbBuf& y1, const FbBuf& x,
                     const FbBuf& w0_c, const FbBuf& w0_s, const FbBuf& w1_c, const FbBuf& w1_s,
                     int T, int N, int K);
  void fp8_dual_swiglu_aq(const FbBuf& mid, const FbBuf& x,
                          const FbBuf& w1_c, const FbBuf& w1_s, const FbBuf& w3_c, const FbBuf& w3_s,
                          int T, int N, int K, float limit);
  void fp8_dual_swiglu_noaq_t1(const FbBuf& mid, const FbBuf& x,
                               const FbBuf& w1_c, const FbBuf& w1_s, const FbBuf& w3_c, const FbBuf& w3_s,
                               int N, int K, float limit);
  void fp8_gemv_k2304_prolaq_t1(const FbBuf& y, const FbBuf& x,
                                const FbBuf& w_code, const FbBuf& w_scale, int N);
  void fp8_dual_asym_gemv(const FbBuf& y0, const FbBuf& y1, const FbBuf& x,
                          const FbBuf& w0_c, const FbBuf& w0_s, const FbBuf& w1_c, const FbBuf& w1_s,
                          int T, int N0, int N1, int K);
  void fp8_grouped_wo_a(const FbBuf& y, const FbBuf& o, const FbBuf& w_c, const FbBuf& w_s,
                        int T, int groups, int out_per_group, int in_per_group,
                        int x_stride = 0, int y_stride = 0, size_t y_off = 0);
  void fp8_grouped_wo_a_aq(const FbBuf& y, const FbBuf& o, const FbBuf& w_c, const FbBuf& w_s,
                           int T, int groups, int out_per_group, int in_per_group);
  void fp8_wmma_gemm(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                     const FbBuf& w_code, const FbBuf& w_scale,
                     int M, int N, int K, bool out_bf16, bool accum_y,
                     int x_stride = 0, int y_stride = 0);
  // Wave 46B-2: 100% Bit-Exact Lossless Huff-8b u16-Ballot FP8 Decode GEMV + Scratch Decompressor!
  void fp8_huff8_gemv(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                      const FbBuf& sm4, const FbBuf& stream, const FbBuf& toff, const FbBuf& lut,
                      const FbBuf& w_scale, int T, int N, int K,
                      int lanes_per_row, int rows_per_tile, int phase_mode, bool out_bf16);
  void fp8_huff8_k2304_prolaq_t1(const FbBuf& y, const FbBuf& x,
                                 const FbBuf& sm4, const FbBuf& stream, const FbBuf& toff, const FbBuf& lut,
                                 const FbBuf& w_scale, int N, int rows_per_tile);
  void fp8_huff8_grouped_wo_a_aq(const FbBuf& y, const FbBuf& o,
                                 const FbBuf& sm4, const FbBuf& stream, const FbBuf& toff, const FbBuf& lut,
                                 const FbBuf& w_scale, int T, int groups, int out_per_group, int in_per_group);
  void fp8_huff8_dual_asym_gemv(const FbBuf& y0, const FbBuf& y1, const FbBuf& x,
                                const FbBuf& sm4_0, const FbBuf& str_0, const FbBuf& toff_0, const FbBuf& lut_0, const FbBuf& sc_0,
                                const FbBuf& sm4_1, const FbBuf& str_1, const FbBuf& toff_1, const FbBuf& lut_1, const FbBuf& sc_1,
                                int T, int N0, int N1, int K);
  void fp8_huff8_dual_swiglu_noaq_t1(const FbBuf& mid, const FbBuf& x,
                                     const FbBuf& sm4_1, const FbBuf& str_1, const FbBuf& toff_1, const FbBuf& lut_1, const FbBuf& sc_1,
                                     const FbBuf& sm4_3, const FbBuf& str_3, const FbBuf& toff_3, const FbBuf& lut_3, const FbBuf& sc_3,
                                     int N, int K, float limit);
  void fp8_huff8_dual_swiglu_aq(const FbBuf& mid, const FbBuf& x,
                                const FbBuf& sm4_1, const FbBuf& str_1, const FbBuf& toff_1, const FbBuf& lut_1, const FbBuf& sc_1,
                                const FbBuf& sm4_3, const FbBuf& str_3, const FbBuf& toff_3, const FbBuf& lut_3, const FbBuf& sc_3,
                                int T, int N, int K, float limit);
  void decompress_fp8_huff8_u16b(const FbBuf& out_raw, size_t out_off,
                                 const FbBuf& sm4, const FbBuf& stream, const FbBuf& toff, const FbBuf& lut,
                                 int N, int K, int lanes_per_row, int rows_per_tile, int phase_mode);
  void fp8_wmma_w1w3_swiglu_aq(const FbBuf& mid, const FbBuf& x,
                               const FbBuf& w1_c, const FbBuf& w1_s,
                               const FbBuf& w3_c, const FbBuf& w3_s,
                               int M, int N, int K, float lim);
  void act_quant_fp8_inplace(const FbBuf& x, size_t x_off, int rows, int K);

  // Core DeepSeek-V4.1 ops
  void bf16_linear(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                   const FbBuf& w, size_t w_off, int T, int N, int K, bool out_bf16);
  void mhc_mixes(const FbBuf& pre_out, const FbBuf& post_out, const FbBuf& comb_out,
                 const FbBuf& part_mix, const FbBuf& part_ss,
                 const FbBuf& x, const FbBuf& hc_fn, const FbBuf& hc_scale, const FbBuf& hc_base,
                 int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters);
  void mhc_pre_rmsnorm(const FbBuf& out, const FbBuf& x, size_t x_off,
                       const FbBuf& pre_mix, size_t pm_off, const FbBuf& norm_w,
                       int T, int D, float rms_eps);
  void mhc_pre_rmsnorm_aq(const FbBuf& out, const FbBuf& x, size_t x_off,
                          const FbBuf& pre_mix, size_t pm_off, const FbBuf& norm_w,
                          int T, int D, float rms_eps);
  void mhc_post(const FbBuf& out, const FbBuf& sub, const FbBuf& res,
                const FbBuf& post, const FbBuf& comb, int T, int D);
  void mhc_post_f32(const FbBuf& out, const FbBuf& sub_f32, const FbBuf& res,
                    const FbBuf& post, const FbBuf& comb, int T, int D);
  void mhc_post_mixes_nt(const FbBuf& out_h, const FbBuf& pre_out, const FbBuf& post_out, const FbBuf& comb_out,
                         const FbBuf& part_mix, const FbBuf& part_ss,
                         const FbBuf& sub, const FbBuf& res, const FbBuf& cur_post, const FbBuf& cur_comb,
                         const FbBuf& hc_fn, const FbBuf& hc_scale, const FbBuf& hc_base,
                         int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters,
                         bool sub_is_f32 = false);
  // Wave 18D: Split proj-only + fused Sinkhorn-Pre-RMSNorm (-120 GPU launches & barriers/pass!)
  void mhc_mixes_part_only(const FbBuf& part_mix, const FbBuf& part_ss,
                           const FbBuf& x, const FbBuf& hc_fn, int T, int D);
  void mhc_post_proj_only_nt(const FbBuf& out_h, const FbBuf& part_mix, const FbBuf& part_ss,
                             const FbBuf& sub, const FbBuf& res, const FbBuf& cur_post, const FbBuf& cur_comb,
                             const FbBuf& hc_fn, int T, int D, bool sub_is_f32 = false);
  void mhc_sinkhorn_pre_rmsnorm_aq(const FbBuf& out_aq,
                                   const FbBuf& pre_out, const FbBuf& post_out, const FbBuf& comb_out,
                                   const FbBuf& x_h, const FbBuf& pre_in, const FbBuf& norm_w,
                                   const FbBuf& part_mix, const FbBuf& part_ss,
                                   const FbBuf& hc_scale, const FbBuf& hc_base,
                                   int n_sk, int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters);
  void mhc_sinkhorn_pre_rmsnorm_dual(const FbBuf& out_aq, const FbBuf& out_bf16,
                                     const FbBuf& pre_out, const FbBuf& post_out, const FbBuf& comb_out,
                                     const FbBuf& x_h, const FbBuf& pre_in, const FbBuf& norm_w,
                                     const FbBuf& part_mix, const FbBuf& part_ss,
                                     const FbBuf& hc_scale, const FbBuf& hc_base,
                                     int n_sk, int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters);
  void rmsnorm(const FbBuf& out, const FbBuf& x, const FbBuf& w, int T, int D, float eps);
  void rmsnorm_aq(const FbBuf& out, const FbBuf& x, const FbBuf& w, int T, int D, float eps);
  void rope_inplace(const FbBuf& x, const FbBuf& cos_tab, const FbBuf& sin_tab,
                    int T, int H, int head_dim, int rope_dim, int start_pos, int pos_stride, bool inverse);
  void rope_and_aq(const FbBuf& x, const FbBuf& cos_tab, const FbBuf& sin_tab,
                   int T, int H, int head_dim, int rope_dim, int start_pos, int pos_stride, bool inverse,
                   int row_stride = 0);
  void rope_q_kv_write_win(const FbBuf& q, const FbBuf& kv, const FbBuf& win_ring,
                           const FbBuf& cos_tab, const FbBuf& sin_tab,
                           int T, int H, int head_dim, int rope_dim, int start_pos, int win_size,
                           const FbBuf* pos_buf = nullptr, size_t pos_off = 0);
  // Wave 18E: Fused KV-RMSNorm + Forward RoPE + FP8 AQ + Win-Ring Write (runs concurrently with wq_b!)
  void kv_norm_rope_aq_write_win(const FbBuf& kv, const FbBuf& win_ring, const FbBuf& norm_w,
                                 const FbBuf& cos_tab, const FbBuf& sin_tab,
                                 int T, int head_dim, int rope_dim, int start_pos, int win_size, float eps,
                                 const FbBuf* pos_buf = nullptr, size_t pos_off = 0);
  // Wave 18E: Fused DSpark final tail (f32_to_bf16 + mhc_post + mhc_pre_only + rmsnorm in 1 launch!)
  void dspark_final_mhc_rmsnorm(const FbBuf& out_rms, const FbBuf& out_pre,
                                const FbBuf& sub_f32, const FbBuf& res_bf16,
                                const FbBuf& post, const FbBuf& comb, const FbBuf& pre_mix,
                                const FbBuf& norm_w, int T, int D, float rms_eps);
  void swiglu_bf16(const FbBuf& mid, const FbBuf& gate, const FbBuf& up,
                   int T, int N, float limit);
  void f32_to_bf16(const FbBuf& dst, const FbBuf& src, size_t n);
  void router_topk(const FbBuf& topk_idx, const FbBuf& topk_w, const FbBuf& rank_idx,
                   const FbBuf& logits, const FbBuf& bias,
                   int T, int E, int K, int n_rank, float route_scale);
  void sparse_attn(const FbBuf& out, const FbBuf& q, const FbBuf& win_kv, int win_size, bool win_is_ring,
                   const FbBuf* comp_kv, const FbBuf* comp_idxs, int n_comp_sel,
                   const FbBuf& attn_sink, int T, int H, int D, int start_pos, float scale, int win_base_pos = 0);
  void sparse_attn_rope_aq(const FbBuf& out, const FbBuf& q, const FbBuf& win_kv, int win_size, bool win_is_ring,
                           const FbBuf* comp_kv, const FbBuf* comp_idxs, int n_comp_sel,
                           const FbBuf& attn_sink, const FbBuf& cos_tab, const FbBuf& sin_tab,
                           int T, int H, int D, int rope_dim, int start_pos, float scale, int win_base_pos = 0,
                           const FbBuf* pos_buf = nullptr, size_t pos_off = 0);
  void sparse_attn_mqa_wmma(const FbBuf& out, size_t out_off, const FbBuf& q, size_t q_off,
                            const FbBuf& win_kv, int win_size, bool win_is_ring,
                            const FbBuf* comp_kv, const FbBuf* comp_idxs, size_t cidx_off, int n_comp_sel,
                            const FbBuf& attn_sink, int T, int H, int D, int start_pos, float scale,
                            int win_base_pos = 0, int out_stride = 0,
                            const FbBuf* cos_tab = nullptr, const FbBuf* sin_tab = nullptr, int rope_dim = 0,
                            int q_stride = 0);
  void copy_window_hist(const FbBuf& dst_whist, const FbBuf& win_ring, const FbBuf& cur_kv, size_t kv_off,
                        int hist_len, int M, int D, int win_base_pos, int win_size);
  void write_window_kv(const FbBuf& win_ring, const FbBuf& kv, size_t kv_off, int T, int D, int start_pos, int win_size);
  void write_window_kv(const FbBuf& win_ring, const FbBuf& kv, int T, int D, int start_pos, int win_size) {
    write_window_kv(win_ring, kv, 0, T, D, start_pos, win_size);
  }
  void gather_rows_bf16(const FbBuf& dst, const FbBuf& src, const FbBuf& idxs, size_t idxs_off, int n_rows, int D);
  void scatter_add_weighted_f32(const FbBuf& dst, const FbBuf& src, const FbBuf& idxs, size_t idxs_off,
                                const FbBuf& wts, size_t wts_off, int n_rows, int D);
  void build_head_6bit(const FbBuf& lo4, const FbBuf& hi2, const FbBuf& sc, const FbBuf& err,
                       const FbBuf& head_w, int V, int D);
  void head_certified_argmax_multi(const FbBuf& out_ids, const FbBuf& bounds, const FbBuf& cands,
                                   const FbBuf& cnt, const FbBuf& x, const FbBuf& head_w,
                                   const FbBuf& lo4, const FbBuf& hi2, const FbBuf& sc, const FbBuf& err,
                                   int T, int V, int D);
  // Wave 45B-2: Certified TVD=0 Philox-4x32 Gumbel-Max (pure T>0, top_p=1) & Theorem 4 v2 bounds + subset BF16!
  void head_certified_gumbel_multi(const FbBuf& out_ids, const FbBuf& bounds, const FbBuf& cands,
                                   const FbBuf& cnt, const FbBuf& x, const FbBuf& head_w,
                                   const FbBuf& hi4, const FbBuf& lo2, const FbBuf& sc, const FbBuf& err,
                                   int T, int V, int D, float inv_T,
                                   uint32_t seed_lo, uint32_t seed_hi, uint32_t pass_id);
  void head_screen_6bit_bounds_multi(const FbBuf& bounds, const FbBuf& x,
                                     const FbBuf& hi4, const FbBuf& lo2, const FbBuf& sc, const FbBuf& err,
                                     int T, int V, int D);
  void head_eval_subset_bf16(const FbBuf& out_vals, const FbBuf& cands, const FbBuf& cnt,
                             const FbBuf& x, const FbBuf& head_w, int T, int D, int max_n, int cand_stride);
  // Wave 46B-1: 100% Lossless ZipFusion-12 BF16 dispatch helpers (0 LDS LUT!)
  void zf12_gemv(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                 const FbBuf& zf_data, const FbBuf& zf_pal, const FbBuf& zf_eoff, const FbBuf& zf_eent,
                 int T, int N, int K, bool out_bf16);
  void decompress_bf16_zf12(const FbBuf& out_bf16, const FbBuf& zf_data, const FbBuf& zf_pal,
                            const FbBuf& zf_eoff, const FbBuf& zf_eent, int N, int K);
  void build_head_6bit_zf12(const FbBuf& lo4, const FbBuf& hi2, const FbBuf& sc, const FbBuf& err,
                            const FbBuf& zf_data, const FbBuf& zf_pal, const FbBuf& zf_eoff, const FbBuf& zf_eent,
                            int V, int D);
  void head_certified_argmax_zf12_multi(const FbBuf& out_ids, const FbBuf& bounds, const FbBuf& cands,
                                        const FbBuf& cnt, const FbBuf& x,
                                        const FbBuf& zf_data, const FbBuf& zf_pal, const FbBuf& zf_eoff, const FbBuf& zf_eent,
                                        const FbBuf& hi4, const FbBuf& lo2, const FbBuf& sc, const FbBuf& err,
                                        int T, int V, int D);
  void head_certified_gumbel_zf12_multi(const FbBuf& out_ids, const FbBuf& bounds, const FbBuf& cands,
                                        const FbBuf& cnt, const FbBuf& x,
                                        const FbBuf& zf_data, const FbBuf& zf_pal, const FbBuf& zf_eoff, const FbBuf& zf_eent,
                                        const FbBuf& hi4, const FbBuf& lo2, const FbBuf& sc, const FbBuf& err,
                                        int T, int V, int D, float inv_T,
                                        uint32_t seed_lo, uint32_t seed_hi, uint32_t pass_id);
  void head_eval_subset_zf12(const FbBuf& out_vals, const FbBuf& cands, const FbBuf& cnt,
                             const FbBuf& x,
                             const FbBuf& zf_data, const FbBuf& zf_pal, const FbBuf& zf_eoff, const FbBuf& zf_eent,
                             int T, int D, int max_n, int cand_stride);
  void head_logits_6bit_multi(const FbBuf& out_logits, const FbBuf& xstats, const FbBuf& x,
                              const FbBuf& lo4, const FbBuf& hi2, const FbBuf& sc, int T, int V, int D);
  void head_logits_4bit_multi(const FbBuf& out_logits, const FbBuf& xstats, const FbBuf& x,
                              const FbBuf& hi4, const FbBuf& sc, int T, int V, int D);
  void head_logits_4bit_frspec_multi(const FbBuf& out_logits, const FbBuf& xstats, const FbBuf& x,
                                     const FbBuf& hi4, const FbBuf& sc, const FbBuf& dyn_ids,
                                     int T, int V_hot, int V_eff, int D);
  void fp4_act_quant_inplace(const FbBuf& x, int rows, int D, int block_size, bool e4m3_scale);
  void pack_nvfp4_kv(const FbBuf& dst_kv, size_t dst_off, const FbBuf& src_bf16, int lat_count, int D,
                     const FbBuf* cos_tab = nullptr, int start_pos = 0, int pos_stride = 0);
  // Wave 51+52: Direct BF16 -> 68 B packed FP4 indexer K writer (standalone & fused norm+rope+pack!)
  void pack_idx_k_fp4(const FbBuf& dst_idx_k, size_t dst_off, const FbBuf& src_bf16, int count);
  void idx_k_norm_rope_pack_fp4(const FbBuf& dst_idx_k, size_t dst_off, const FbBuf& src_bf16,
                                const FbBuf& norm_w, const FbBuf& cos_tab,
                                int count, int start_pos, int pos_stride, float eps);
  void compressor_pool2(const FbBuf& out, size_t out_off, const FbBuf& kv0, size_t kv0_off,
                        const FbBuf& kv1, size_t kv1_off, const FbBuf& sc0, size_t sc0_off,
                        const FbBuf& sc1, size_t sc1_off, const FbBuf& norm_w, int n_groups, int D, float eps);
  void compressor_pool2_batch(const FbBuf& out, size_t out_off,
                              const FbBuf& kv, size_t kv_off, const FbBuf& sc, size_t sc_off,
                              const FbBuf& carry_kv, const FbBuf& carry_sc, const FbBuf& norm_w,
                              int n_pairs, bool has_carry, int D, float eps);
  void hc_mean_strided(const FbBuf& out, size_t out_off, const FbBuf& h, size_t h_off, int T, int D, int ti_slot);
  void indexer_scores(const FbBuf& scores, const FbBuf& q_idx, const FbBuf& k_cache,
                      const FbBuf& weights, const FbBuf* cand_mask,
                      int T, int comp_len, int start_pos, int cr, size_t cmask_off = 0);
  void indexer_topk(const FbBuf& topk_idxs, const FbBuf& scores, int T, int comp_len, int K,
                    size_t out_off = 0, int start_pos = 0, int cr = 0);
  void select_candidate_blocks(const FbBuf& cand_mask, const FbBuf& scores,
                               int T, int comp_len, int start_pos, int cr, int topk_blocks, int block_size,
                               size_t cmask_off = 0);
  // Wave 52 (W6-L6): Exact-BMW-CSA2 Block-64 Exact Interval-Arithmetic Indexer Pruning (0.0000% approx error!)
  void build_idx_bmw(const FbBuf& dst_bmw, const FbBuf& idx_k, int blk0, int n_touched_blks, int total_slots);
  void indexer_bmw_ub_wmma(const FbBuf& ub_out, const FbBuf& q_idx, const FbBuf& bmw, const FbBuf& weights,
                           int T, int comp_len, int n_blks, int start_pos, int cr);
  void bmw_make_seed_mask(const FbBuf& seed_mask, const FbBuf& ub, int T, int n_blks, int cb_stride,
                          int start_pos, int cr, int n_seed_top, int n_seed_rec);
  void bmw_make_surv_mask(const FbBuf& surv_mask, const FbBuf& seed_mask, const FbBuf& scores, const FbBuf& ub,
                          int T, int comp_len, int n_blks, int cb_stride, int start_pos, int cr,
                          int target_k, int is_blk8);
  void engram_gate(const FbBuf& x, const FbBuf& kv, const FbBuf& xk_w, int T, int D, float eps);
  void hc_mean(const FbBuf& out, size_t out_off, const FbBuf& h, size_t h_off, int T, int D);
  void argmax_f32(const FbBuf& out_id, size_t out_off, const FbBuf& logits, size_t log_off, int N);
  void top2_f32(const FbBuf& out_id, const FbBuf& out_margin, const FbBuf& logits, size_t log_off, int N);
  void dspark_attn(const FbBuf& out, const FbBuf& q, const FbBuf& win_ring, int win_size,
                   const FbBuf& draft_kv, int block_size, const FbBuf& attn_sink,
                   int H, int D, int start_pos, float scale);
  void dspark_attn_rope_aq(const FbBuf& out, const FbBuf& q, const FbBuf& win_ring, int win_size,
                           const FbBuf& draft_kv, int block_size, const FbBuf& attn_sink,
                           const FbBuf& cos_tab, const FbBuf& sin_tab,
                           int H, int D, int rope_dim, int start_pos, float scale,
                           const FbBuf* pos_buf = nullptr, size_t pos_off = 0);
  void add_f32_inplace(const FbBuf& dst, size_t dst_off, const FbBuf& src, size_t src_off, int N);
  void dspark_conf(const FbBuf& out_conf, size_t out_off, const FbBuf& conf_proj,
                   const FbBuf& x, size_t x_off, const FbBuf& markov_emb, size_t m_off, int D, int R);
  void dspark_markov_add_step(const FbBuf& mtp_logits, const FbBuf& markov_embed,
                              const FbBuf& markov_head, const FbBuf& out_toks,
                              int step, int init_tok, int V, int R);
  void dspark_pick_conf_step(const FbBuf& out_toks, const FbBuf& out_margins, const FbBuf& out_confs,
                             const FbBuf& mtp_logits, const FbBuf& conf_proj,
                             const FbBuf& x_bf16, const FbBuf& markov_embed,
                             int step, int init_tok, int V, int D, int R);
  void split_gu_f32(const FbBuf& g_dst, size_t g_off, const FbBuf& u_dst, size_t u_off,
                    const FbBuf& gu_src, int M, int INTER);
  void mhc_pre_only(const FbBuf& out, const FbBuf& h, const FbBuf& pre_mix, int T, int D);
  void build_markov_q4(const FbBuf& w_q4, const FbBuf& w_sc, const FbBuf& markov_head, int V, int R);
  void dspark_markov_q4_add_step(const FbBuf& mtp_logits, const FbBuf& markov_embed,
                                 const FbBuf& w_q4, const FbBuf& w_sc, const FbBuf& out_toks,
                                 const FbBuf& part_top2, const FbBuf& dice_cfg, size_t dice_off,
                                 int step, int init_tok, int V, int R);
  void dspark_markov_q4_frspec_step(const FbBuf& mtp_logits, const FbBuf& markov_embed,
                                    const FbBuf& w_q4, const FbBuf& w_sc, const FbBuf& out_toks,
                                    const FbBuf& part_top2, const FbBuf& dyn_ids,
                                    const FbBuf& dice_cfg, size_t dice_off,
                                    int step, int init_tok, int V_hot, int V_eff, int R);
  void dspark_pick_conf_fast(const FbBuf& out_toks, const FbBuf& out_margins, const FbBuf& out_confs,
                             const FbBuf& part_top2, const FbBuf& conf_proj,
                             const FbBuf& x_bf16, const FbBuf& markov_embed,
                             int step, int init_tok, int V, int D, int R);

  // Wave 46A: Adaptive WarmSuperGraph40L + 5x8L Super-Chunks (0-VGPR s_load_b32 glc bailout!)
  void set_supergraph_bail(const FbBuf* bail_buf) { active_bail_buf_ = bail_buf; }
  void router_topk_and_build_desc_t1(
      const FbBuf& desc, size_t desc_off,
      const FbBuf& topk_idx, const FbBuf& topk_w, const FbBuf& rank_idx,
      const FbBuf& pass_eids, const FbBuf& pass_credits,
      const FbBuf& bail_gpu, const FbBuf& bail_host, const FbBuf& cache_meta,
      const FbBuf& logits, const FbBuf& bias,
      int layer, int E, float route_scale);
  void comp_cr2_step_indirect(
      const FbBuf& comp_lat, const FbBuf& kv_state, const FbBuf& sc_state,
      const FbBuf& cur_kv, const FbBuf& cur_sc, const FbBuf& norm_w,
      const FbBuf& pos_buf, int D, float eps);
  void comp_write_kv_idx_indirect(
      const FbBuf& dst_comp_kv, const FbBuf& dst_idx_k,
      const FbBuf& comp_lat, const FbBuf& idx_k_tmp, const FbBuf& idx_k_norm,
      const FbBuf& cos_tab, const FbBuf& sin_tab, const FbBuf& pos_buf,
      int cr, int HD, int ID, int rope_dim, float eps);

  // Wave 47: Native Lossless DeepSeek-V4.1 Vision Tower + VL Prefill Kernels
  void vit_bias_act_bf16(const FbBuf& dst, const FbBuf* src, const FbBuf* bias, int M, int N, int mode);
  void vit_rope_2d_bf16(const FbBuf& qkv, const FbBuf& cos_tab, const FbBuf& sin_tab, int N);
  void vit_sdpa_bf16(const FbBuf& out, const FbBuf& qkv, int N);
  void vit_swiglu_bf16(const FbBuf& out, const FbBuf& w1_out, int N, int INTER);
  void vit_unfold3x3_bf16(const FbBuf& out, const FbBuf& x, int n_h, int n_w, int n_llm_h, int n_llm_w);
  void router_topk_vl(const FbBuf& topk_idx, const FbBuf& topk_w, const FbBuf& rank_idx,
                      const FbBuf& logits, const FbBuf& bias, const FbBuf& bias_vl,
                      const FbBuf& image_mask, size_t mask_off,
                      int T, int E, int K, int R, float route_scale);
  void engram_gate_masked(const FbBuf& x, const FbBuf& kv, const FbBuf& xk_w,
                          const FbBuf& image_mask, size_t mask_off, int T, int D, float eps);

  // Zero-copy GPU <-> XDNA 2 NPU tile packers & unpackers
  uint64_t npu_pack_x_k128_sig(const FbBuf& dst_x, const FbBuf& out_x_sc,
                               const FbBuf& x_bf16, size_t x_off,
                               int M_actual, int N_pad, int K, bool use_ret_x);
  uint64_t npu_unpack_y_k128_wait(const FbBuf& out, size_t out_off,
                                  const FbBuf& y_i16, const FbBuf& x_sc, const FbBuf& w_sc,
                                  int M_actual, int N_actual, int N_pad, int sh_out,
                                  bool out_bf16, bool accum_f32, uint64_t npu_wait_val);
  uint64_t npu_pack_x_dec8_sig(const FbBuf& dst_x, const FbBuf& out_x_sc,
                               const FbBuf& x_bf16, int T, int K);

  // Wave 60: 32-Core XDNA 2 Lossless 3-Term BFP16EBS8 Prefill FP8 weight packer
  void pack_fp8_w_xdna_3t(const FbBuf& dst, size_t dst_off, const FbBuf& w_fp8, const FbBuf& w_scale, int n_slices, int K);

  // Direct access to loaded 32-core AIE2P .xdna kernels
  const FbKernel& npu_wo_b() const { return k_npu_wo_b_; }
  const FbKernel& npu_wq_b() const { return k_npu_wq_b_; }
  const FbKernel& npu_sh_w13() const { return k_npu_sh_w13_; }
  const FbKernel& npu_sh_w2() const { return k_npu_sh_w2_; }
  const FbKernel& npu_sh_w13_3t() const { return k_npu_sh_w13_3t_; }
  const FbKernel& npu_sh_w2_3t() const { return k_npu_sh_w2_3t_; }
  const FbKernel& npu_dec_router5() const { return k_npu_dec_router5_; }

 private:
  inline iree_hal_buffer_ref_t bail_ref() const {
    return (active_bail_buf_ && active_bail_buf_->valid()) ? active_bail_buf_->ref(0, 64) : dummy_buf_.ref(0, 64);
  }
  IreeFullBox* fb_ = nullptr;
  const FbBuf* active_bail_buf_ = nullptr;
  FbBuf dummy_buf_;  // 256 KiB dummy buffer for optional nullptr bindings!
  FbBuf splitk_buf_; // 3.01 MiB MALL-resident 4-way Split-K Flash-Decoding workspace!

  // MXFP4 kernels
  FbKernel k_mx_gemv_[8][2][2]; // [T-1][out_bf16][accum]
  FbKernel k_mx_batch_w1w3_;
  FbKernel k_mx_batch_w1w3_swiglu_aq_;
  FbKernel k_mx_batch_w1w3_swiglu_aq_warm_;
  FbKernel k_mx_batch_w2_t1_;
  FbKernel k_mx_batch_w2_k2304_8l_t1_;
  FbKernel k_mx_batch_w2_k2304_8l_t1_coh_;
  FbKernel k_mx_batch_w2_multi_;
  FbKernel k_mx_batch_dedup3_w1w3_;
  FbKernel k_mx_batch_dedup3_w2_;
  FbKernel k_mx_batch_dedup3_w2_k2304_8l_;
  FbKernel k_mx_batch_dedup4_w1w3_;
  FbKernel k_mx_batch_dedup4_w1w3_slab_;
  FbKernel k_mx_batch_dedup4_w2_;
  FbKernel k_mx_batch_dedup4_w2_k2304_8l_;
  FbKernel k_mx_batch_dedup4_w2_k2304_8l_slab_;
  FbKernel k_mx_batch_pf3_w1w3_;
  FbKernel k_mx_batch_pf3_w2_;
  FbKernel k_mx_batch_pf8_w1w3_;
  FbKernel k_mx_batch_pf8_w2_;
  FbKernel k_dspark_build_desc_;
  FbKernel k_mx_w2_scatter_[7]; // [nt - 2] for nt = 2..8
  FbKernel k_swiglu_aq_;
  FbKernel k_mx_wmma_[2][2];
  FbKernel k_mx_wmma_w1w3_32_;
  FbKernel k_mx_wmma_w1w3_64_;
  FbKernel k_mx_wmma_w1w3_128_;
  FbKernel k_mx_wmma_w2_32_;
  FbKernel k_mx_wmma_w2_64_;
  FbKernel k_mx_wmma_w2_scatter_;
  FbKernel k_gather_grouped_;
  FbKernel k_mx_grp_w1w3_128_;
  FbKernel k_mx_grp_w1w3_32x128_;
  FbKernel k_mx_grp_w1w3_tail_;
  FbKernel k_mx_grp_w2_256_;
  FbKernel k_mx_grp_w2_32x256_;
  FbKernel k_mx_grp_w2_tail_;
  FbKernel k_mx_grp_w2_6slot_tail_;

  // FP8 kernels
  FbKernel k_fp8_gemv_[8][2][2];
  FbKernel k_fp8_gemv_4r_[6][2]; // [T-1][out_bf16] (Wave 10B: 4-row/wave dual-simultaneous!)
  FbKernel k_fp8_k1280_hw16_[8];
  FbKernel k_fp8_k2304_hw16_f32_[8]; // Wave 18C-1 + 41: unified 16-lane sh_w2 for T=1..8
  FbKernel k_fp8_k2304_hw16_f32_prolaq_1_; // Wave 42: Prologue-AQ sh_w2 (T=1)
  FbKernel k_fp8_dual_[8];
  FbKernel k_fp8_dual_swi_aq_[8];
  FbKernel k_fp8_dual_swi_noaq_1_; // Wave 42: 576-WG sh_w1w3 (T=1)
  FbKernel k_fp8_dual_asym_[8];
  FbKernel k_fp8_woa_[8];
  FbKernel k_fp8_woa_aq_[8];
  FbKernel k_fp8_woa_wmma_;
  FbKernel k_fp8_woa_wmma_64x128_;
  FbKernel k_fp8_woa_wmma_128_;
  FbKernel k_fp8_wmma_[2][2];
  FbKernel k_fp8_wmma_64x128_[2];
  FbKernel k_fp8_wmma_w1w3_swi_aq_;
  FbKernel k_fp8_wmma_w1w3_swi_aq_128_;
  FbKernel k_act_q_fp8_;
  FbKernel k_fp8_h8_32l_[8][2];     // [T-1][out_bf16]
  FbKernel k_fp8_h8_hw16_[8][2];    // [T-1][out_bf16]
  FbKernel k_fp8_h8_k2304_prolaq_;
  FbKernel k_fp8_h8_woa_aq_[8];
  FbKernel k_fp8_h8_dual_asym_[8];
  FbKernel k_fp8_h8_swi_noaq_1_;
  FbKernel k_fp8_h8_swi_aq_[8];
  FbKernel k_fp8_h8_decomp_;

  // Core ops kernels
  FbKernel k_bf16_lin_[2];
  FbKernel k_bf16_wmma_[2];     // Prefill BF16 WMMA GEMM (64x32x64, small N=32)
  FbKernel k_bf16_wmma_128_[2]; // Wave 31A: 128x128x64 zero-bank-conflict BF16 WMMA (-117 GiB DRAM!)
  FbKernel k_bf16_mt_[8][2]; // ERNIE v28 cyclic-stagger NT multi-token [T-1][out_bf16]
  FbKernel k_mhc_part_;
  FbKernel k_mhc_prefill_;    // Prefill 16-tok tiled mHC mixes (kills 1.29 TB hc_fn traffic!)
  FbKernel k_mhc_sink_;
  FbKernel k_mhc_pre_rms_;
  FbKernel k_mhc_pre_rms_aq_;
  FbKernel k_mhc_post_;
  FbKernel k_mhc_post_f32_;
  FbKernel k_mhc_post_proj_nt_;
  FbKernel k_mhc_post_proj_nt_f32_;
  FbKernel k_mhc_post_pf_nt_bf16_;
  FbKernel k_mhc_post_pf_nt_f32_;
  FbKernel k_mhc_post_proj_nt_mt_[5];     // T=2..6
  FbKernel k_mhc_post_proj_nt_f32_mt_[5]; // T=2..6
  FbKernel k_mhc_sink_pre_rms_aq_;
  FbKernel k_mhc_sink_pre_rms_dual_;
  FbKernel k_rmsnorm_;
  FbKernel k_rmsnorm_aq_;
  FbKernel k_rope_;
  FbKernel k_rope_aq_;
  FbKernel k_rope_q_kv_win_;
  FbKernel k_kv_norm_rope_aq_win_;
  FbKernel k_dspark_final_mhc_rms_;
  FbKernel k_swiglu_;
  FbKernel k_f32_to_bf16_;
  FbKernel k_router_topk_;
  FbKernel k_sparse_attn_;
  FbKernel k_sparse_attn_rope_aq_;
  FbKernel k_sparse_attn_splitk_part_;
  FbKernel k_sparse_attn_splitk_wmma_;
  FbKernel k_sparse_attn_splitk_wmma_hk_;
  FbKernel k_sparse_attn_splitk_red_;
  FbKernel k_sparse_attn_splitk_red_s4_;
  FbKernel k_sparse_attn_splitk_red_s8_;
  FbKernel k_sparse_attn_splitk_red_s16_;
  FbKernel k_sparse_attn_wmma_;
  FbKernel k_copy_win_hist_;
  FbKernel k_write_win_kv_;
  FbKernel k_gather_rows_;
  FbKernel k_scatter_add_;
  FbKernel k_build_h6_;
  FbKernel k_h6_prep_m_;
  FbKernel k_h6_screen_m_[2]; // [0]=screen, [1]=logits_only
  FbKernel k_h4_logits_m_;
  FbKernel k_h4_logits_t_[5];
  FbKernel k_h4_logits_frspec_t_[5];
  FbKernel k_h4_screen_t1_;
  FbKernel k_h4_screen_m_;
  FbKernel k_h4_filt_m_;
  FbKernel k_h4_ref_part_;
  FbKernel k_h4_ref_filt_;
  FbKernel k_h6_red_m_;
  FbKernel k_h6_filt_m_;
  FbKernel k_h6_ver_m_;
  FbKernel k_h6_ver_part_;
  FbKernel k_h6_ver_fin_;
  FbKernel k_h6_screen_gumbel_;
  FbKernel k_h6_ver_gumbel_part_;
  FbKernel k_h6_screen_bounds_;
  FbKernel k_h6_eval_subset_;
  FbKernel k_zf12_mt_[8][2];
  FbKernel k_zf12_decomp_;
  FbKernel k_build_h6_zf12_;
  FbKernel k_h6_ver_zf12_part_;
  FbKernel k_h6_ver_gumbel_zf12_part_;
  FbKernel k_h6_eval_subset_zf12_;
  FbKernel k_fp4_aq_;
  FbKernel k_fp4_aq_32_;
  FbKernel k_pack_nvfp4_kv_;
  FbKernel k_pack_idx_k_fp4_;
  FbKernel k_idx_k_norm_rope_pack_fp4_;
  FbKernel k_comp_pool2_;
  FbKernel k_comp_pool2_batch_;
  FbKernel k_hc_mean_strided_;
  FbKernel k_idx_scores_;
  FbKernel k_idx_scores_wmma_;
  FbKernel k_idx_topk_;
  FbKernel k_idx_topk_causal_;
  FbKernel k_cand_blks_;
  FbKernel k_build_idx_bmw_;
  FbKernel k_idx_bmw_ub_wmma_;
  FbKernel k_bmw_seed_mask_;
  FbKernel k_bmw_surv_mask_;
  FbKernel k_engram_gate_;
  FbKernel k_hc_mean_;
  FbKernel k_argmax_;
  FbKernel k_top2_;
  FbKernel k_dspark_attn_;
  FbKernel k_dspark_attn_rope_aq_;
  FbKernel k_add_f32_;
  FbKernel k_dspark_conf_;
  FbKernel k_dspark_markov_add_;
  FbKernel k_dspark_pick_conf_;
  FbKernel k_split_gu_;
  FbKernel k_mhc_pre_only_;
  FbKernel k_build_mkv_q4_;
  FbKernel k_dspark_mkv_q4_add_;
  FbKernel k_dspark_mkv_q4_frspec_;
  FbKernel k_dspark_pick_conf_fast_;
  FbKernel k_npu_pack_k128_;
  FbKernel k_npu_unpack_k128_[3]; // 0=bf16, 1=f32_set, 2=f32_accum
  FbKernel k_npu_pack_dec8_;
  // Wave 46A Super-Graph kernels
  FbKernel k_fp8_gemv_1_bf16_bail_;
  FbKernel k_act_q_fp8_bail_;
  FbKernel k_router_topk_build_desc_t1_;
  FbKernel k_comp_cr2_step_ind_;
  FbKernel k_comp_write_kv_idx_ind_;
  FbKernel k_mhc_pre_rms_bail_;
  FbKernel k_rmsnorm_bail_;
  FbKernel k_engram_gate_bail_;
  FbKernel k_bf16_t1_bf16_bail_;
  // Wave 47 Vision & VL kernels
  FbKernel k_vit_bias_act_;
  FbKernel k_vit_rope_2d_;
  FbKernel k_vit_sdpa_;
  FbKernel k_vit_sdpa_wmma_;
  FbKernel k_vit_sdpa_wmma_ozaki2_;
  FbKernel k_vit_swiglu_;
  FbKernel k_vit_unfold3x3_;
  FbKernel k_router_topk_vl_;
  FbKernel k_engram_gate_masked_;
  // Wave 59A/59B Best-of-N / DeepConf kernels
  FbKernel k_reduce_moe_6slots_;
  FbKernel k_head_gumbel_deepconf_top20_;
  FbKernel k_kv_norm_rope_aq_win_batched_;
  FbKernel k_comp_cr2_step_batched_;
  FbKernel k_comp_write_kv_idx_batched_;
  FbKernel k_idx_scores_batched_split_;
  FbKernel k_sparse_attn_batched_rope_aq_;

  // 32-core AIE2P XDNA 2 NPU kernels (compiled by loom-compile!)
  FbKernel k_npu_wo_b_;
  FbKernel k_npu_wq_b_;
  FbKernel k_pack_fp8_w_xdna_3t_;
  FbKernel k_npu_sh_w13_;
  FbKernel k_npu_sh_w2_;
  FbKernel k_npu_sh_w13_3t_;
  FbKernel k_npu_sh_w2_3t_;
  FbKernel k_npu_dec_router5_;
};

}  // namespace dsv41
