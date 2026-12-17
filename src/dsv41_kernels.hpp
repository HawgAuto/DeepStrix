#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace dsv41 {

// Note: BF16 values are stored as uint16_t throughout the engine.

// ---------------------------------------------------------------------------
// MXFP4 (E2M1 + E8M0 per 32 weights) Routed Expert Kernels
// ---------------------------------------------------------------------------
struct MxExpertBatch {
  static constexpr int MAX_EXPERTS = 16;
  const uint8_t* w1_c[MAX_EXPERTS] = {};
  const uint8_t* w1_s[MAX_EXPERTS] = {};
  const uint8_t* w3_c[MAX_EXPERTS] = {};
  const uint8_t* w3_s[MAX_EXPERTS] = {};
  const uint8_t* w2_c[MAX_EXPERTS] = {};
  const uint8_t* w2_s[MAX_EXPERTS] = {};
  float route_w[MAX_EXPERTS] = {};
  int tok_idx[MAX_EXPERTS] = {};
  int count = 0;
};

void launch_mxfp4_gemv(
    void* y, const uint16_t* x, const uint8_t* w_code, const uint8_t* w_scale,
    int T, int N, int K, bool out_bf16, bool accum_y, float row_scale,
    hipStream_t stream);

// Batched multi-expert W1+W3 in 1 launch: computes gate[e, N] and up[e, N] for e in [0..batch.count-1]
void launch_mxfp4_batch_w1w3(
    float* gate_batch, float* up_batch, const uint16_t* x_bf16,
    const MxExpertBatch& batch, int N, int K, hipStream_t stream);

// Fused SwiGLU + block-32 FP8 activation quant over `rows` rows of width `N` (1 launch!)
void launch_swiglu_actquant_bf16(
    uint16_t* mid_bf16, const float* gate_f32, const float* up_f32,
    const float* route_w, int rows, int N, float limit, hipStream_t stream);

// Batched multi-expert W2 scatter-accum for T=1 (1 launch, zero atomics, deterministic!)
void launch_mxfp4_batch_w2_accum_t1(
    float* y_acc_f32, const uint16_t* mid_batch_bf16,
    const MxExpertBatch& batch, int N, int K, hipStream_t stream);

void launch_mxfp4_gate_up_swiglu(
    uint16_t* mid_bf16, const uint16_t* x_bf16,
    const uint8_t* w1_code, const uint8_t* w1_scale,
    const uint8_t* w3_code, const uint8_t* w3_scale,
    const float* route_w,
    int T, int N, int K, float swiglu_limit,
    hipStream_t stream);

void launch_mxfp4_wmma_gemm(
    void* y, const uint16_t* x_bf16,
    const uint8_t* w_code, const uint8_t* w_scale,
    int M, int N, int K, bool out_bf16, bool accum_y,
    hipStream_t stream);

// ---------------------------------------------------------------------------
// FP8 (E4M3FN + 32x32 E8M0 block scales) Resident Linear Kernels
// ---------------------------------------------------------------------------
void launch_fp8_gemv(
    void* y, const uint16_t* x_bf16,
    const uint8_t* w_code, const uint8_t* w_scale,
    int T, int N, int K, bool out_bf16, bool accum_y,
    hipStream_t stream);

// Dual FP8 GEMV in 1 launch (grid.y = 2) for shared_expert w1 + w3!
void launch_fp8_dual_gemv(
    float* y0_f32, float* y1_f32, const uint16_t* x_bf16,
    const uint8_t* w0_code, const uint8_t* w0_scale,
    const uint8_t* w1_code, const uint8_t* w1_scale,
    int T, int N, int K, hipStream_t stream);

void launch_fp8_wmma_gemm(
    void* y, const uint16_t* x_bf16,
    const uint8_t* w_code, const uint8_t* w_scale,
    int M, int N, int K, bool out_bf16, bool accum_y,
    hipStream_t stream);

void launch_act_quant_fp8_inplace(uint16_t* x_bf16, int rows, int K, hipStream_t stream);

// ---------------------------------------------------------------------------
// Core DeepSeek-V4.1 Ops (mHC, Norms, RoPE, Attention, Router, SwiGLU, Engram, Head)
// ---------------------------------------------------------------------------

// BF16 linear: Y[T, N] = X[T, K] @ W[N, K]^T (for router, compressor, indexer, lm_head)
void launch_bf16_linear(
    void* y, const uint16_t* x_bf16, const uint16_t* w_bf16,
    int T, int N, int K, bool out_bf16, hipStream_t stream);

// FP8 grouped wo_a: O[T, 8, 4096] x W[8, 1024, 4096] -> Y[T, 8, 1024] (bf16)
void launch_fp8_grouped_wo_a(
    uint16_t* y_bf16, const uint16_t* o_bf16,
    const uint8_t* w_code, const uint8_t* w_scale,
    int T, int groups, int out_per_group, int in_per_group,
    hipStream_t stream);

// mHC mixes: x[T, 4, D] bf16, hc_fn[24, 4*D] f32, hc_scale[3] f32, hc_base[24] f32
// -> pre_out[T, 4], post_out[T, 4], comb_out[T, 4, 4] (all f32)
void launch_mhc_mixes(
    float* pre_out, float* post_out, float* comb_out,
    const uint16_t* x_bf16, const float* hc_fn,
    const float* hc_scale, const float* hc_base,
    int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters,
    hipStream_t stream);

// Fused hc_pre + RMSNorm: x[T, 4, D] bf16, pre_mix[T, 4] f32, norm_w[D] bf16 -> out[T, D] bf16
void launch_mhc_pre_rmsnorm(
    uint16_t* out_bf16, const uint16_t* x_bf16,
    const float* pre_mix, const uint16_t* norm_w,
    int T, int D, float rms_eps, hipStream_t stream);

// hc_post: out[T, 4, D] = post[T, 4]*sub[T, D] + sum_j comb[T, 4, j]*res[T, j, D]
void launch_mhc_post(
    uint16_t* out_bf16, const uint16_t* sub_bf16, const uint16_t* res_bf16,
    const float* post, const float* comb,
    int T, int D, hipStream_t stream);

// Standard RMSNorm: out[T, D] bf16 = rmsnorm(x[T, D] bf16) * w[D] bf16
void launch_rmsnorm(
    uint16_t* out_bf16, const uint16_t* x_bf16, const uint16_t* w_bf16,
    int T, int D, float eps, hipStream_t stream);

// In-place adjacent-pair RoPE on trailing `rope_dim` (64) of `head_dim` (512) for [T, H, head_dim] bf16
// freqs_cos/sin: [max_pos, rope_dim/2] f32
void launch_rope_inplace(
    uint16_t* x_bf16, const float* cos_tab, const float* sin_tab,
    int T, int H, int head_dim, int rope_dim, int start_pos, int pos_stride,
    bool inverse, hipStream_t stream);

// SwiGLU (limit=10.0): mid[T, N] bf16 = silu(clamp(gate, max=lim)) * clamp(up, -lim, lim) * scale
void launch_swiglu_bf16(
    uint16_t* mid_bf16, const float* gate_f32, const float* up_f32,
    const float* route_w, int T, int N, float limit, hipStream_t stream);

// Add f32 buffer into bf16 buffer: dst[n] = bf16(bf16(dst[n]) + src[n])
void launch_add_f32_to_bf16(uint16_t* dst_bf16, const float* src_f32, size_t n, hipStream_t stream);
void launch_f32_to_bf16(uint16_t* dst_bf16, const float* src_f32, size_t n, hipStream_t stream);

// Router: logits[T, E] f32 + bias[E] f32 -> topk_idx[T, K] i32, topk_w[T, K] f32
// Also outputs top `n_pred` ranked indices for next-layer prefetch & credit!
void launch_router_topk(
    int32_t* topk_idx, float* topk_w, int32_t* rank_idx,
    const float* logits, const float* bias,
    int T, int E, int K, int n_rank, float route_scale,
    hipStream_t stream);

// DeepSeek-V4.1 Sparse Attention (both SWA-only and SWA + compressed KV):
// q: [T, H=64, D=512] bf16
// win_kv: [win_cap, D=512] bf16 (ring buffer or contiguous prefill chunk)
// comp_kv: [comp_len, D=512] bf16 (or nullptr if compress_ratio==0)
// topk_idxs: [T, n_comp_sel] int32 (indices into comp_kv, -1 = invalid; or nullptr)
// attn_sink: [H=64] f32
// out: [T, H=64, D=512] bf16
void launch_sparse_attn(
    uint16_t* out_bf16,
    const uint16_t* q_bf16,
    const uint16_t* win_kv, int win_size, bool win_is_ring,
    const uint16_t* comp_kv, const int32_t* comp_idxs, int n_comp_sel,
    const float* attn_sink,
    int T, int H, int D, int start_pos, float softmax_scale,
    hipStream_t stream, int win_base_pos = 0);

// Fast row gather/scatter for layer-wise expert-grouped prefill
void launch_gather_rows_bf16(
    uint16_t* dst_bf16, const uint16_t* src_bf16,
    const int32_t* row_idxs, int n_rows, int D, hipStream_t stream);

void launch_scatter_add_weighted_f32(
    float* dst_f32, const float* src_f32,
    const int32_t* row_idxs, const float* weights,
    int n_rows, int D, hipStream_t stream);

// Certified 6-bit Output Head Screen (100% mathematically bit-exact greedy argmax!)
// Builds packed 6-bit (lo4 + hi2) weights, BF16 block-32 scales, and exact per-row L2 error bounds on GPU.
void launch_build_head_6bit(
    uint8_t* w_lo4, uint8_t* w_hi2, uint16_t* w_scale_bf16, float* row_err_l2,
    const uint16_t* head_w_bf16, int V, int D, hipStream_t stream);

// Certified 6-bit screen + exact BF16 verification of surviving candidates -> exact argmax token id!
void launch_head_certified_argmax(
    int32_t* out_id, float* scratch_bounds, int32_t* scratch_cands, int32_t* scratch_cnt,
    const uint16_t* x_bf16, const uint16_t* head_w_bf16,
    const uint8_t* w_lo4, const uint8_t* w_hi2, const uint16_t* w_scale_bf16, const float* row_err_l2,
    int V, int D, hipStream_t stream);

// Multi-row (T=1..8) certified 6-bit exact argmax reading 0.50 GiB ONCE for all T rows!
void launch_head_certified_argmax_multi(
    int32_t* out_ids, float* scratch_bounds, int32_t* scratch_cands, int32_t* scratch_cnt,
    const uint16_t* x_bf16, const uint16_t* head_w_bf16,
    const uint8_t* w_lo4, const uint8_t* w_hi2, const uint16_t* w_scale_bf16, const float* row_err_l2,
    int T, int V, int D, hipStream_t stream);

// Multi-row (T=1..8) fast 6-bit logits for DSpark-5 drafting (2.64x less DRAM traffic!)
void launch_head_logits_6bit_multi(
    float* out_logits, float* scratch_xstats,
    const uint16_t* x_bf16,
    const uint8_t* w_lo4, const uint8_t* w_hi2, const uint16_t* w_scale_bf16,
    int T, int V, int D, hipStream_t stream);

// Update sliding-window KV ring buffer: ring[(start_pos + t) % win_size] = kv[t]
void launch_write_window_kv(
    uint16_t* win_ring, const uint16_t* kv_bf16,
    int T, int D, int start_pos, int win_size, hipStream_t stream);

// FP4 block-16 E4M3-scale inplace quant+dequant (for compressed KV cache)
// and FP4 block-32 E8M0-scale inplace quant+dequant (for Indexer Q/K)
void launch_fp4_act_quant_inplace(
    uint16_t* x_bf16, int rows, int D, int block_size, bool e4m3_scale,
    hipStream_t stream);

// Compressor ratio=2 softmax-gated pool:
// Takes kv_pair[2, D] f32, score_pair[2, D] f32 -> rmsnorm(sum_j softmax(score)[j]*kv[j]) -> out[D] bf16
void launch_compressor_pool2(
    uint16_t* out_bf16, const float* kv0, const float* kv1,
    const float* sc0, const float* sc1, const uint16_t* norm_w,
    int n_groups, int D, float eps, hipStream_t stream);

// Indexer scoring + top-K selection:
// q_idx: [T, 32, 128] bf16, k_cache: [comp_len, 128] bf16, weights: [T, 32] f32
// -> scores[T, comp_len] f32 (with causal mask applied)
void launch_indexer_scores(
    float* scores, const uint16_t* q_idx, const uint16_t* k_cache,
    const float* weights, const uint8_t* cand_mask,
    int T, int comp_len, int start_pos, int compress_ratio,
    hipStream_t stream);

// Top-K selection over indexer scores -> topk_idxs[T, K] int32 (sorted ascending, -1 if unreachable)
void launch_indexer_topk(
    int32_t* topk_idxs, const float* scores,
    int T, int comp_len, int K, hipStream_t stream);

// Level-1 candidate block selection (layer 20): top 2048 blocks of size 8 -> cand_mask[T, comp_len] uint8
void launch_select_candidate_blocks(
    uint8_t* cand_mask, const float* scores,
    int T, int comp_len, int start_pos, int compress_ratio,
    int topk_blocks, int block_size, hipStream_t stream);

// Engram gated residual update:
// x[T, 4, D] bf16 += sigmoid(signed_sqrt(norm_dot(x, key, qk_w))) * value[T, D]
void launch_engram_gate(
    uint16_t* x_bf16, const uint16_t* kv_bf16,
    const uint16_t* q_weight, const uint16_t* k_weight,
    int T, int D, float eps, hipStream_t stream);

// Mean over hc_mult=4 streams: out[T, D] bf16 = 0.25 * sum_i h[T, i, D]
void launch_hc_mean(uint16_t* out_bf16, const uint16_t* h_bf16, int T, int D, hipStream_t stream);

// Greedy argmax over vocab logits[N] f32 -> out_id[1] i32
void launch_argmax_f32(int32_t* out_id, const float* logits, int N, hipStream_t stream);

// Top-2 argmax over vocab logits[N] f32 -> out_id[1] i32, out_margin[1] f32 (logit1 - logit2)
void launch_top2_f32(int32_t* out_id, float* out_margin, const float* logits, int N, hipStream_t stream);

// DSpark attention: attends over win_ring[win_size] + current draft_kv[block_size] causally
void launch_dspark_attn(
    uint16_t* out_bf16, const uint16_t* q_bf16,
    const uint16_t* win_ring, int win_size,
    const uint16_t* draft_kv, int block_size,
    const float* attn_sink, int H, int D, int start_pos, float softmax_scale,
    hipStream_t stream);

// Add markov logit bias: dst[N] += src[N]
void launch_add_f32_inplace(float* dst, const float* src, int N, hipStream_t stream);

// DSpark confidence dot: dot(conf_proj[D+R], [x[D], markov_emb[R]]) -> out_conf[1] f32
void launch_dspark_conf(float* out_conf, const uint16_t* conf_proj,
                        const uint16_t* x_bf16, const uint16_t* markov_emb,
                        int D, int R, hipStream_t stream);

// Zero-copy GPU <-> XDNA 2 NPU K128_VSW pack & unpack (operates directly on hipHostRegister NPU UMA!)
void launch_npu_pack_x_k128(
    int8_t* dst_x, float* out_x_sc, const uint16_t* x_bf16,
    int M_actual, int N_pad, int K, bool use_ret_x, hipStream_t stream);

void launch_npu_unpack_y_k128(
    void* out, const int16_t* y_i16, const float* x_sc, const float* w_sc,
    int M_actual, int N_actual, int N_pad, int sh_out,
    bool out_bf16, bool accum_f32, hipStream_t stream);

}  // namespace dsv41
