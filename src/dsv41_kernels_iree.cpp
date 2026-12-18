#include "dsv41_kernels_iree.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

namespace dsv41 {

void FullBoxKernels::free_all() {
  if (fb_ && dummy_buf_.valid()) fb_->free_buf(dummy_buf_);
  if (fb_ && splitk_buf_.valid()) fb_->free_buf(splitk_buf_);
}

void FullBoxKernels::init(IreeFullBox& fb, const std::string& build_dir) {
  fb_ = &fb;

  // Allocate small sentinel buffers for optional bindings (ones_f32 = 1.0f, ones_u8 = 1, dummy scratch)
  // Layout inside dummy_buf_ (256 KiB):
  //   [0..16383]       = scratch / dummy write target (16 KiB)
  //   [16384..147455]  = 32768 x float(1.0f) (for optional route_w up to M=32768!)
  //   [147456..262143] = 114688 x uint8_t(1) (for optional cand_mask up to comp_len=114688!)
  dummy_buf_ = fb.alloc_gpu_host(262144);
  std::memset(dummy_buf_.host_ptr, 0, 16384);
  float* ones_f = reinterpret_cast<float*>(static_cast<uint8_t*>(dummy_buf_.host_ptr) + 16384);
  for (int i = 0; i < 32768; ++i) ones_f[i] = 1.0f;
  std::memset(static_cast<uint8_t*>(dummy_buf_.host_ptr) + 147456, 0xff, 114688);
  // Wave 41 + 59A: 8-way Split-K Flash-Decoding scratch widened to T=32 (H=64, S=8, D=512 f32 + ml = 32.1 MiB)
  splitk_buf_ = fb.alloc_gpu_host((32ULL * 64 * 8 * 512 + 32ULL * 64 * 8 * 2) * sizeof(float));

  FbExec* ex_mx  = fb.load_gpu_hsaco(build_dir + "/mxfp4.hsaco");
  FbExec* ex_fp8 = fb.load_gpu_hsaco(build_dir + "/fp8.hsaco");
  FbExec* ex_ops = fb.load_gpu_hsaco(build_dir + "/ops.hsaco");

  char sym[160];
  // 1. MXFP4 kernels
  for (int t = 1; t <= 8; ++t) {
    for (int ob = 0; ob <= 1; ++ob) {
      for (int ac = 0; ac <= 1; ++ac) {
        std::snprintf(sym, sizeof(sym),
                      "_ZN5dsv4112_GLOBAL__N_112k_mxfp4_gemvILi%dELb%dELb%dEEEvPvPKtPKhS6_iifj", t, ob, ac);
        k_mx_gemv_[t - 1][ob][ac] = fb.get_kernel(ex_mx, sym);
      }
    }
  }
  k_mx_batch_w1w3_           = fb.get_kernel(ex_mx, "k_mxfp4_batch_w1w3_off");
  k_mx_batch_w1w3_swiglu_aq_      = fb.get_kernel(ex_mx, "k_mxfp4_batch_w1w3_swiglu_aq_off");
  k_mx_batch_w1w3_swiglu_aq_warm_ = fb.get_kernel(ex_mx, "k_mxfp4_batch_w1w3_swiglu_aq_warm");
  k_mx_batch_w2_t1_        = fb.get_kernel(ex_mx, "k_mxfp4_batch_w2_accum_t1_off");
  k_mx_batch_w2_k2304_8l_t1_     = fb.get_kernel(ex_mx, "k_mxfp4_batch_w2_k2304_8l_t1");
  k_mx_batch_w2_k2304_8l_t1_coh_ = fb.get_kernel(ex_mx, "k_mxfp4_batch_w2_k2304_8l_t1_coh");
  k_mx_batch_w2_multi_     = fb.get_kernel(ex_mx, "k_mxfp4_batch_w2_accum_multi_off");
  k_mx_batch_dedup3_w1w3_  = fb.get_kernel(ex_mx, "k_mxfp4_batch_dedup3_w1w3_swiglu_aq_off");
  k_mx_batch_dedup3_w2_    = fb.get_kernel(ex_mx, "k_mxfp4_batch_dedup3_w2_accum_off");
  k_mx_batch_dedup3_w2_k2304_8l_ = fb.get_kernel(ex_mx, "k_mxfp4_batch_dedup3_w2_k2304_8l_off");
  k_mx_batch_dedup4_w1w3_  = fb.get_kernel(ex_mx, "k_mxfp4_batch_dedup4_w1w3_swiglu_aq_off");
  k_mx_batch_dedup4_w1w3_slab_ = fb.get_kernel(ex_mx, "k_mxfp4_batch_dedup4_w1w3_swiglu_aq_slab");
  k_mx_batch_dedup4_w2_    = fb.get_kernel(ex_mx, "k_mxfp4_batch_dedup4_w2_accum_off");
  k_mx_batch_dedup4_w2_k2304_8l_ = fb.get_kernel(ex_mx, "k_mxfp4_batch_dedup4_w2_k2304_8l_off");
  k_mx_batch_dedup4_w2_k2304_8l_slab_ = fb.get_kernel(ex_mx, "k_mxfp4_batch_dedup4_w2_k2304_8l_slab");
  k_mx_batch_pf3_w1w3_     = fb.get_kernel(ex_mx, "k_mxfp4_batch_pf3_w1w3_swiglu_aq_off");
  k_mx_batch_pf3_w2_       = fb.get_kernel(ex_mx, "k_mxfp4_batch_pf3_w2_accum_off");
  k_dspark_build_desc_     = fb.get_kernel(ex_mx, "k_dspark_build_dedup4_desc");
  for (int nt = 2; nt <= 8; ++nt) {
    std::snprintf(sym, sizeof(sym), "k_mxfp4_w2_scatter_%d", nt);
    k_mx_w2_scatter_[nt - 2] = fb.get_kernel(ex_mx, sym);
  }
  k_swiglu_aq_      = fb.get_kernel(ex_mx, "_ZN5dsv4112_GLOBAL__N_122k_swiglu_actquant_bf16EPtPKfS3_S3_iif");
  for (int ob = 0; ob <= 1; ++ob) {
    for (int ac = 0; ac <= 1; ++ac) {
      std::snprintf(sym, sizeof(sym),
                    "_ZN5dsv4112_GLOBAL__N_117k_mxfp4_wmma_gemmILb%dELb%dEEEvPvPKtPKhS6_iiij", ob, ac);
      k_mx_wmma_[ob][ac] = fb.get_kernel(ex_mx, sym);
    }
  }
  k_mx_wmma_w1w3_32_    = fb.get_kernel(ex_mx, "k_mxfp4_wmma_gather_w1w3_swiglu_aq_32");
  k_mx_wmma_w1w3_64_    = fb.get_kernel(ex_mx, "k_mxfp4_wmma_gather_w1w3_swiglu_aq_64");
  k_mx_wmma_w1w3_128_   = fb.get_kernel(ex_mx, "k_mxfp4_wmma_gather_w1w3_swiglu_aq_128");
  k_mx_wmma_w2_32_      = fb.get_kernel(ex_mx, "k_mxfp4_wmma_w2_scatter_32");
  k_mx_wmma_w2_64_      = fb.get_kernel(ex_mx, "k_mxfp4_wmma_w2_scatter_64");
  k_mx_wmma_w2_scatter_ = fb.get_kernel(ex_mx, "k_mxfp4_wmma_w2_scatter_add");
  k_gather_grouped_     = fb.get_kernel(ex_mx, "k_gather_rows_grouped_bf16");
  k_mx_grp_w1w3_128_    = fb.get_kernel(ex_mx, "k_mxfp4_grouped_w1w3_swiglu_aq_128");
  k_mx_grp_w1w3_32x128_ = fb.get_kernel(ex_mx, "k_mxfp4_grouped_w1w3_swiglu_aq_32x128");
  k_mx_grp_w1w3_tail_   = fb.get_kernel(ex_mx, "k_mxfp4_grouped_w1w3_swiglu_aq_tail");
  k_mx_grp_w2_256_      = fb.get_kernel(ex_mx, "k_mxfp4_grouped_w2_scatter_128x256");
  k_mx_grp_w2_32x256_   = fb.get_kernel(ex_mx, "k_mxfp4_grouped_w2_scatter_32x256");
  k_mx_grp_w2_tail_     = fb.get_kernel(ex_mx, "k_mxfp4_grouped_w2_scatter_tail");
  k_mx_grp_w2_6slot_tail_ = fb.get_kernel(ex_mx, "k_mxfp4_grouped_w2_6slot_tail");
  k_mx_batch_pf8_w1w3_  = fb.get_kernel(ex_mx, "k_mxfp4_batch_pf8_w1w3_swiglu_aq_off");
  k_mx_batch_pf8_w2_    = fb.get_kernel(ex_mx, "k_mxfp4_batch_pf8_w2_accum_off");

  // 2. FP8 kernels
  for (int t = 1; t <= 8; ++t) {
    for (int ob = 0; ob <= 1; ++ob) {
      for (int ac = 0; ac <= 1; ++ac) {
        std::snprintf(sym, sizeof(sym),
                      "_ZN5dsv4112_GLOBAL__N_110k_fp8_gemvILi%dELb%dELb%dEEEvPvPKtPKhS6_ii", t, ob, ac);
        k_fp8_gemv_[t - 1][ob][ac] = fb.get_kernel(ex_fp8, sym);
      }
    }
    std::snprintf(sym, sizeof(sym),
                  "_ZN5dsv4112_GLOBAL__N_115k_fp8_dual_gemvILi%dEEEvPfS2_PKtPKhS6_S6_S6_ii", t);
    k_fp8_dual_[t - 1] = fb.get_kernel(ex_fp8, sym);
    std::snprintf(sym, sizeof(sym), "k_fp8_dual_asym_gemv_%d", t);
    k_fp8_dual_asym_[t - 1] = fb.get_kernel(ex_fp8, sym);
    std::snprintf(sym, sizeof(sym),
                  "_ZN5dsv4112_GLOBAL__N_118k_fp8_grouped_wo_aILi%dEEEvPtPKtPKhS6_iii", t);
    k_fp8_woa_[t - 1] = fb.get_kernel(ex_fp8, sym);
    std::snprintf(sym, sizeof(sym), "k_fp8_grouped_wo_a_aq_%d", t);
    k_fp8_woa_aq_[t - 1] = fb.get_kernel(ex_fp8, sym);
  }
  for (int t = 1; t <= 6; ++t) {
    std::snprintf(sym, sizeof(sym), "k_fp8_gemv_4r_f32_%d", t);
    k_fp8_gemv_4r_[t - 1][0] = fb.get_kernel(ex_fp8, sym);
    std::snprintf(sym, sizeof(sym), "k_fp8_gemv_4r_bf16_%d", t);
    k_fp8_gemv_4r_[t - 1][1] = fb.get_kernel(ex_fp8, sym);
  }
  for (int t = 1; t <= 8; ++t) {
    std::snprintf(sym, sizeof(sym), "k_fp8_gemv_k1280_hw16_%d", t);
    k_fp8_k1280_hw16_[t - 1] = fb.get_kernel(ex_fp8, sym);
    std::snprintf(sym, sizeof(sym), "k_fp8_gemv_k2304_hw16_f32_%d", t);
    k_fp8_k2304_hw16_f32_[t - 1] = fb.get_kernel(ex_fp8, sym);
    std::snprintf(sym, sizeof(sym), "k_fp8_dual_swiglu_aq_%d", t);
    k_fp8_dual_swi_aq_[t - 1] = fb.get_kernel(ex_fp8, sym);
  }
  k_fp8_k2304_hw16_f32_prolaq_1_ = fb.get_kernel(ex_fp8, "k_fp8_gemv_k2304_hw16_f32_prolaq_1");
  k_fp8_dual_swi_noaq_1_         = fb.get_kernel(ex_fp8, "k_fp8_dual_swiglu_noaq_1");
  for (int ob = 0; ob <= 1; ++ob) {
    for (int ac = 0; ac <= 1; ++ac) {
      std::snprintf(sym, sizeof(sym),
                    "_ZN5dsv4112_GLOBAL__N_115k_fp8_wmma_gemmILb%dELb%dEEEvPvPKtPKhS6_iiiii", ob, ac);
      k_fp8_wmma_[ob][ac] = fb.get_kernel(ex_fp8, sym);
    }
  }
  k_fp8_woa_wmma_ = fb.get_kernel(ex_fp8, "k_fp8_grouped_wo_a_wmma");
  k_fp8_woa_wmma_64x128_ = fb.get_kernel(ex_fp8, "k_fp8_grouped_wo_a_wmma_64x128");
  k_fp8_woa_wmma_128_ = fb.get_kernel(ex_fp8, "k_fp8_grouped_wo_a_wmma_128");
  // Wave 50 (W6-L5 §2.6): Opt-in Loom-compiled WMMA dual-load shim (overrides BOTH 128 & base wo_a_wmma!)
  if (const char* loom_en = std::getenv("DSV41_LOOM_WMMA"); loom_en && std::atoi(loom_en) != 0) {
    const char* loom_path_env = std::getenv("DSV41_LOOM_HSACO");
    std::string loom_path = (loom_path_env && loom_path_env[0])
                                ? std::string(loom_path_env)
                                : (build_dir + "/loom_woa_wmma.hsaco");
    FbExec* ex_loom = fb.load_gpu_hsaco(loom_path);
    if (ex_loom) {
      FbKernel k128 = fb.get_kernel(ex_loom, "k_fp8_grouped_wo_a_wmma_128");
      FbKernel kbase = fb.get_kernel(ex_loom, "k_fp8_grouped_wo_a_wmma");
      if (k128.exec) k_fp8_woa_wmma_128_ = k128;
      if (kbase.exec) k_fp8_woa_wmma_ = kbase;
      std::fprintf(stderr, "[FullBoxKernels] DSV41_LOOM_WMMA=1 loaded %s (k128=%d kbase=%d)\n",
                   loom_path.c_str(), k128.exec ? 1 : 0, kbase.exec ? 1 : 0);
    }
  }
  k_fp8_wmma_64x128_[0] = fb.get_kernel(ex_fp8, "k_fp8_wmma_gemm_64x128_f32");
  k_fp8_wmma_64x128_[1] = fb.get_kernel(ex_fp8, "k_fp8_wmma_gemm_64x128_bf16");
  k_fp8_wmma_w1w3_swi_aq_ = fb.get_kernel(ex_fp8, "k_fp8_wmma_w1w3_swiglu_aq");
  k_fp8_wmma_w1w3_swi_aq_128_ = fb.get_kernel(ex_fp8, "k_fp8_wmma_w1w3_swiglu_aq_128");
  k_act_q_fp8_ = fb.get_kernel(ex_fp8, "_ZN5dsv4112_GLOBAL__N_123k_act_quant_fp8_inplaceEPti");
  k_act_q_fp8_bail_ = fb.get_kernel(ex_fp8, "k_act_quant_fp8_bail");
  k_fp8_gemv_1_bf16_bail_ = fb.get_kernel(ex_fp8, "k_fp8_gemv_1_bf16_bail");
  for (int t = 1; t <= 8; ++t) {
    std::snprintf(sym, sizeof(sym), "k_fp8_huff8_gemv_32l_f32_%d", t);
    k_fp8_h8_32l_[t - 1][0] = fb.get_kernel(ex_fp8, sym);
    std::snprintf(sym, sizeof(sym), "k_fp8_huff8_gemv_32l_bf16_%d", t);
    k_fp8_h8_32l_[t - 1][1] = fb.get_kernel(ex_fp8, sym);
    std::snprintf(sym, sizeof(sym), "k_fp8_huff8_gemv_hw16_f32_%d", t);
    k_fp8_h8_hw16_[t - 1][0] = fb.get_kernel(ex_fp8, sym);
    std::snprintf(sym, sizeof(sym), "k_fp8_huff8_gemv_hw16_bf16_%d", t);
    k_fp8_h8_hw16_[t - 1][1] = fb.get_kernel(ex_fp8, sym);
    std::snprintf(sym, sizeof(sym), "k_fp8_huff8_grouped_wo_a_aq_%d", t);
    k_fp8_h8_woa_aq_[t - 1] = fb.get_kernel(ex_fp8, sym);
    std::snprintf(sym, sizeof(sym), "k_fp8_huff8_dual_asym_gemv_%d", t);
    k_fp8_h8_dual_asym_[t - 1] = fb.get_kernel(ex_fp8, sym);
    std::snprintf(sym, sizeof(sym), "k_fp8_huff8_dual_swiglu_aq_%d", t);
    k_fp8_h8_swi_aq_[t - 1] = fb.get_kernel(ex_fp8, sym);
  }
  k_fp8_h8_k2304_prolaq_ = fb.get_kernel(ex_fp8, "k_fp8_huff8_gemv_k2304_hw16_f32_prolaq_1");
  k_fp8_h8_swi_noaq_1_   = fb.get_kernel(ex_fp8, "k_fp8_huff8_dual_swiglu_noaq_1");
  k_fp8_h8_decomp_       = fb.get_kernel(ex_fp8, "k_decompress_fp8_huff8_u16b");

  // 3. Core ops kernels
  k_bf16_lin_[0]     = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_113k_bf16_linearILb0EEEvPvPKtS4_iii");
  k_bf16_lin_[1]     = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_113k_bf16_linearILb1EEEvPvPKtS4_iii");
  k_bf16_wmma_[0]    = fb.get_kernel(ex_ops, "k_bf16_wmma_gemm_f32");
  k_bf16_wmma_[1]    = fb.get_kernel(ex_ops, "k_bf16_wmma_gemm_bf16");
  k_bf16_wmma_128_[0] = fb.get_kernel(ex_ops, "k_bf16_wmma_gemm_128_f32");
  k_bf16_wmma_128_[1] = fb.get_kernel(ex_ops, "k_bf16_wmma_gemm_128_bf16");
  for (int t = 1; t <= 8; ++t) {
    std::snprintf(sym, sizeof(sym), "k_bf16_gemv_mt_%d_f32", t);
    k_bf16_mt_[t - 1][0] = fb.get_kernel(ex_ops, sym);
    std::snprintf(sym, sizeof(sym), "k_bf16_gemv_mt_%d_bf16", t);
    k_bf16_mt_[t - 1][1] = fb.get_kernel(ex_ops, sym);
  }
  k_mhc_part_        = fb.get_kernel(ex_ops, "k_mhc_mixes_part_bf16");
  k_mhc_prefill_     = fb.get_kernel(ex_ops, "k_mhc_mixes_prefill_f32");
  k_mhc_sink_        = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_121k_mhc_sinkhorn_finishEPfS1_S1_PKfS3_iS3_S3_iffi");
  k_mhc_pre_rms_     = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_117k_mhc_pre_rmsnormEPtPKtPKfS3_if");
  k_mhc_pre_rms_aq_  = fb.get_kernel(ex_ops, "k_mhc_pre_rmsnorm_aq");
  k_mhc_post_        = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_110k_mhc_postEPtPKtS3_PKfS5_ii");
  k_mhc_post_f32_    = fb.get_kernel(ex_ops, "k_mhc_post_f32");
  k_mhc_post_proj_nt_= fb.get_kernel(ex_ops, "k_mhc_post_proj_nt");
  k_mhc_post_proj_nt_f32_ = fb.get_kernel(ex_ops, "k_mhc_post_proj_nt_f32");
  k_mhc_post_pf_nt_bf16_  = fb.get_kernel(ex_ops, "k_mhc_post_mixes_prefill_nt_bf16");
  k_mhc_post_pf_nt_f32_   = fb.get_kernel(ex_ops, "k_mhc_post_mixes_prefill_nt_f32");
  for (int t = 2; t <= 6; ++t) {
    std::snprintf(sym, sizeof(sym), "k_mhc_post_proj_nt_mt_%d", t);
    k_mhc_post_proj_nt_mt_[t - 2] = fb.get_kernel(ex_ops, sym);
    std::snprintf(sym, sizeof(sym), "k_mhc_post_proj_nt_f32_mt_%d", t);
    k_mhc_post_proj_nt_f32_mt_[t - 2] = fb.get_kernel(ex_ops, sym);
  }
  k_mhc_sink_pre_rms_aq_   = fb.get_kernel(ex_ops, "k_mhc_sinkhorn_pre_rmsnorm_aq");
  k_mhc_sink_pre_rms_dual_ = fb.get_kernel(ex_ops, "k_mhc_sinkhorn_pre_rmsnorm_dual");
  k_rmsnorm_         = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_19k_rmsnormEPtPKtS3_if");
  k_rmsnorm_aq_      = fb.get_kernel(ex_ops, "k_rmsnorm_aq");
  k_rope_            = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_114k_rope_inplaceEPtPKfS3_iiiiiib");
  k_rope_aq_         = fb.get_kernel(ex_ops, "k_rope_and_aq");
  k_rope_q_kv_win_   = fb.get_kernel(ex_ops, "k_rope_q_kv_write_win");
  k_kv_norm_rope_aq_win_  = fb.get_kernel(ex_ops, "k_kv_norm_rope_aq_write_win");
  k_dspark_final_mhc_rms_ = fb.get_kernel(ex_ops, "k_dspark_final_mhc_rmsnorm");
  k_swiglu_          = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_113k_swiglu_bf16EPtPKfS3_S3_iif");
  k_f32_to_bf16_     = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_113k_f32_to_bf16EPtPKfm");
  k_router_topk_     = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_113k_router_topkEPiPfS1_PKfS4_iiif");
  k_sparse_attn_       = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_113k_sparse_attnEPtPKtS3_ibiS3_PKiiPKfiiif");
  k_sparse_attn_rope_aq_ = fb.get_kernel(ex_ops, "k_sparse_attn_rope_aq");
  k_sparse_attn_splitk_part_   = fb.get_kernel(ex_ops, "k_sparse_attn_splitk_part");
  k_sparse_attn_splitk_wmma_   = fb.get_kernel(ex_ops, "k_sparse_attn_splitk_wmma");
  k_sparse_attn_splitk_wmma_hk_= fb.get_kernel(ex_ops, "k_sparse_attn_splitk_wmma_hk");
  k_sparse_attn_splitk_red_    = fb.get_kernel(ex_ops, "k_sparse_attn_splitk_reduce_rope_aq");
  k_sparse_attn_splitk_red_s4_ = fb.get_kernel(ex_ops, "k_sparse_attn_splitk_reduce_rope_aq_s4");
  k_sparse_attn_splitk_red_s8_ = fb.get_kernel(ex_ops, "k_sparse_attn_splitk_reduce_rope_aq_s8");
  k_sparse_attn_splitk_red_s16_= fb.get_kernel(ex_ops, "k_sparse_attn_splitk_reduce_rope_aq_s16");
  k_sparse_attn_wmma_  = fb.get_kernel(ex_ops, "k_sparse_attn_mqa_wmma");
  k_copy_win_hist_     = fb.get_kernel(ex_ops, "k_copy_window_hist");
  k_write_win_kv_      = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_117k_write_window_kvEPtPKtiiii");
  k_gather_rows_     = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_118k_gather_rows_bf16EPtPKtPKiii");
  k_scatter_add_     = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_126k_scatter_add_weighted_f32EPfPKfPKiS3_ii");
  k_build_h6_        = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_117k_build_head_6bitEPhS1_PtPfPKtii");
  k_h6_prep_m_       = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_119k_head_prep_x_multiEPfPKtii");
  k_h6_screen_m_[0]  = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_124k_head_screen_6bit_multiILb0EEEvPfS2_PKtPKfPKhS8_S4_S6_iii");
  k_h6_screen_m_[1]  = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_124k_head_screen_6bit_multiILb1EEEvPfS2_PKtPKfPKhS8_S4_S6_iii");
  k_h4_logits_m_     = fb.get_kernel(ex_ops, "k_head_logits_4bit_multi");
  for (int t = 1; t <= 5; ++t) {
    std::snprintf(sym, sizeof(sym), "k_head_logits_4bit_t%d", t);
    k_h4_logits_t_[t - 1] = fb.get_kernel(ex_ops, sym);
    std::snprintf(sym, sizeof(sym), "k_head_logits_4bit_frspec_t%d", t);
    k_h4_logits_frspec_t_[t - 1] = fb.get_kernel(ex_ops, sym);
  }
  k_h4_screen_t1_    = fb.get_kernel(ex_ops, "k_head_screen_4bit_t1");
  k_h4_screen_m_     = fb.get_kernel(ex_ops, "k_head_screen_4bit_multi");
  k_h4_filt_m_       = fb.get_kernel(ex_ops, "k_head_filter_cands4");
  k_h4_ref_part_     = fb.get_kernel(ex_ops, "k_head_refine_lo2_part");
  k_h4_ref_filt_     = fb.get_kernel(ex_ops, "k_head_refine_filter");
  k_h6_red_m_        = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_124k_head_reduce_lmax_multiEPfPKfii");
  k_h6_filt_m_       = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_125k_head_filter_cands_multiEPiS1_PKfS3_ii");
  k_h6_ver_m_        = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_125k_head_verify_exact_multiEPiPKiS3_PKtS5_ii");
  k_h6_ver_part_     = fb.get_kernel(ex_ops, "k_head_verify_exact_part");
  k_h6_ver_fin_      = fb.get_kernel(ex_ops, "k_head_verify_exact_finish");
  k_h6_screen_gumbel_   = fb.get_kernel(ex_ops, "k_head_screen_6bit_gumbel_multi");
  k_h6_ver_gumbel_part_ = fb.get_kernel(ex_ops, "k_head_verify_gumbel_part");
  k_h6_screen_bounds_   = fb.get_kernel(ex_ops, "k_head_screen_6bit_bounds_multi");
  k_h6_eval_subset_     = fb.get_kernel(ex_ops, "k_head_eval_subset_bf16");
  for (int t = 1; t <= 8; ++t) {
    std::snprintf(sym, sizeof(sym), "k_zf12_gemv_t%d_f32", t);
    k_zf12_mt_[t - 1][0] = fb.get_kernel(ex_ops, sym);
    std::snprintf(sym, sizeof(sym), "k_zf12_gemv_t%d_bf16", t);
    k_zf12_mt_[t - 1][1] = fb.get_kernel(ex_ops, sym);
  }
  k_zf12_decomp_             = fb.get_kernel(ex_ops, "k_decompress_bf16_zf12");
  k_build_h6_zf12_           = fb.get_kernel(ex_ops, "k_build_head_6bit_zf12");
  k_h6_ver_zf12_part_        = fb.get_kernel(ex_ops, "k_head_verify_zf12_part");
  k_h6_ver_gumbel_zf12_part_ = fb.get_kernel(ex_ops, "k_head_verify_gumbel_zf12_part");
  k_h6_eval_subset_zf12_     = fb.get_kernel(ex_ops, "k_head_eval_subset_zf12");
  k_fp4_aq_          = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_123k_fp4_act_quant_inplaceEPtiib");
  k_fp4_aq_32_       = fb.get_kernel(ex_ops, "k_fp4_act_quant_32_e8m0");
  k_pack_nvfp4_kv_   = fb.get_kernel(ex_ops, "k_pack_nvfp4_kv");
  k_pack_idx_k_fp4_  = fb.get_kernel(ex_ops, "k_pack_idx_k_fp4");
  k_idx_k_norm_rope_pack_fp4_ = fb.get_kernel(ex_ops, "k_idx_k_norm_rope_pack_fp4");
  k_comp_pool2_        = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_118k_compressor_pool2EPtPKfS3_S3_S3_PKtif");
  k_comp_pool2_batch_  = fb.get_kernel(ex_ops, "k_compressor_pool2_batch");
  k_hc_mean_strided_   = fb.get_kernel(ex_ops, "k_hc_mean_strided");
  k_idx_scores_      = fb.get_kernel(ex_ops, "k_indexer_scores");
  k_idx_scores_wmma_ = fb.get_kernel(ex_ops, "k_indexer_scores_wmma");
  k_idx_topk_        = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_114k_indexer_topkEPiPKfii");
  k_idx_topk_causal_ = fb.get_kernel(ex_ops, "k_indexer_topk_causal");
  k_cand_blks_       = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_125k_select_candidate_blocksEPhPKfiiiii");
  k_build_idx_bmw_   = fb.get_kernel(ex_ops, "k_build_idx_bmw");
  k_idx_bmw_ub_wmma_ = fb.get_kernel(ex_ops, "k_indexer_bmw_ub_wmma");
  k_bmw_seed_mask_   = fb.get_kernel(ex_ops, "k_bmw_make_seed_mask");
  k_bmw_surv_mask_   = fb.get_kernel(ex_ops, "k_bmw_make_surv_mask");
  k_engram_gate_     = fb.get_kernel(ex_ops, "k_engram_gate_fused");
  k_hc_mean_         = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_19k_hc_meanEPtPKtii");
  k_argmax_          = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_112k_argmax_f32EPiPKfi");
  k_top2_            = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_110k_top2_f32EPiPfPKfi");
  k_dspark_attn_     = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_113k_dspark_attnEPtPKtS3_iS3_iPKfiiif");
  k_dspark_attn_rope_aq_ = fb.get_kernel(ex_ops, "k_dspark_attn_rope_aq");
  k_add_f32_         = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_117k_add_f32_inplaceEPfPKfi");
  k_dspark_conf_       = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_113k_dspark_confEPfPKtS3_S3_ii");
  k_dspark_markov_add_ = fb.get_kernel(ex_ops, "k_dspark_markov_add_step");
  k_dspark_pick_conf_  = fb.get_kernel(ex_ops, "k_dspark_pick_conf_step");
  k_split_gu_          = fb.get_kernel(ex_ops, "k_split_gu_f32");
  k_mhc_pre_only_      = fb.get_kernel(ex_ops, "k_mhc_pre_only");
  k_build_mkv_q4_      = fb.get_kernel(ex_ops, "k_build_markov_q4");
  k_dspark_mkv_q4_add_ = fb.get_kernel(ex_ops, "k_dspark_markov_q4_add_step");
  k_dspark_mkv_q4_frspec_ = fb.get_kernel(ex_ops, "k_dspark_markov_q4_frspec_step");
  k_dspark_pick_conf_fast_ = fb.get_kernel(ex_ops, "k_dspark_pick_conf_fast");
  k_npu_pack_k128_   = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_117k_npu_pack_x_k128EPaPfPKtiiii");
  k_npu_unpack_k128_[0] = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_119k_npu_unpack_y_k128ILb1ELb0EEEvPvPKsPKfS6_iiif");
  k_npu_unpack_k128_[1] = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_119k_npu_unpack_y_k128ILb0ELb0EEEvPvPKsPKfS6_iiif");
  k_npu_unpack_k128_[2] = fb.get_kernel(ex_ops, "_ZN5dsv4112_GLOBAL__N_119k_npu_unpack_y_k128ILb0ELb1EEEvPvPKsPKfS6_iiif");
  k_npu_pack_dec8_   = fb.get_kernel(ex_ops, "k_npu_pack_x_dec8");
  k_router_topk_build_desc_t1_ = fb.get_kernel(ex_ops, "k_router_topk_and_build_desc_t1");
  k_comp_cr2_step_ind_         = fb.get_kernel(ex_ops, "k_comp_cr2_step_indirect");
  k_comp_write_kv_idx_ind_     = fb.get_kernel(ex_ops, "k_comp_write_kv_idx_indirect");
  k_mhc_pre_rms_bail_          = fb.get_kernel(ex_ops, "k_mhc_pre_rmsnorm_bail");
  k_rmsnorm_bail_              = fb.get_kernel(ex_ops, "k_rmsnorm_bail");
  k_engram_gate_bail_          = fb.get_kernel(ex_ops, "k_engram_gate_fused_bail");
  k_bf16_t1_bf16_bail_         = fb.get_kernel(ex_ops, "k_bf16_gemv_t1_bf16_bail");
  k_vit_bias_act_              = fb.get_kernel(ex_ops, "k_vit_bias_act_bf16");
  k_vit_rope_2d_               = fb.get_kernel(ex_ops, "k_vit_rope_2d_bf16");
  k_vit_sdpa_                  = fb.get_kernel(ex_ops, "k_vit_sdpa_bf16");
  k_vit_sdpa_wmma_             = fb.get_kernel(ex_ops, "k_vit_sdpa_wmma_bf16");
  k_vit_sdpa_wmma_ozaki2_      = fb.get_kernel(ex_ops, "k_vit_sdpa_wmma_ozaki2_bf16");
  k_vit_swiglu_                = fb.get_kernel(ex_ops, "k_vit_swiglu_bf16");
  k_vit_unfold3x3_             = fb.get_kernel(ex_ops, "k_vit_unfold3x3_bf16");
  k_router_topk_vl_            = fb.get_kernel(ex_ops, "k_router_topk_vl");
  k_engram_gate_masked_        = fb.get_kernel(ex_ops, "k_engram_gate_masked");
  k_reduce_moe_6slots_         = fb.get_kernel(ex_ops, "k_reduce_moe_6slots_f32");
  k_head_gumbel_deepconf_top20_ = fb.get_kernel(ex_ops, "k_head_gumbel_and_deepconf_top20");
  k_kv_norm_rope_aq_win_batched_ = fb.get_kernel(ex_ops, "k_kv_norm_rope_aq_write_win_batched");
  k_comp_cr2_step_batched_       = fb.get_kernel(ex_ops, "k_comp_cr2_step_batched");
  k_comp_write_kv_idx_batched_   = fb.get_kernel(ex_ops, "k_comp_write_kv_idx_batched");
  k_idx_scores_batched_split_    = fb.get_kernel(ex_ops, "k_indexer_scores_batched_split");
  k_sparse_attn_batched_rope_aq_ = fb.get_kernel(ex_ops, "k_sparse_attn_batched_rope_aq");
  k_pack_fp8_w_xdna_3t_          = fb.get_kernel(ex_ops, "k_pack_fp8_w_xdna_3t");

  // 4. 32-core AIE2P XDNA 2 NPU executables (compiled by loom-compile!)
  if (fb.has_npu()) {
    auto try_npu = [&](const std::string& p, const char* fn_name) -> FbKernel {
      FILE* f = std::fopen(p.c_str(), "rb");
      if (!f) return FbKernel{};
      std::fclose(f);
      FbExec* e = fb.load_npu_xdna(p);
      return fb.get_kernel(e, fn_name);
    };
    k_npu_wo_b_        = try_npu(build_dir + "/xdna/i8_pf512_128_5120x8192.xdna",  "i8_pf512_128_5120x8192");
    k_npu_wq_b_        = try_npu(build_dir + "/xdna/i8_pf512_128_32768x1280.xdna", "i8_pf512_128_32768x1280");
    k_npu_sh_w13_      = try_npu(build_dir + "/xdna/i8_pf512_128_5120x5120.xdna",  "i8_pf512_128_5120x5120");
    k_npu_sh_w2_       = try_npu(build_dir + "/xdna/i8_pf512_128_5120x2304.xdna",  "i8_pf512_128_5120x2304");
    k_npu_dec_router5_ = try_npu(build_dir + "/xdna/i8_dec8_2048x5120.xdna",       "i8_dec8_2048x5120");
    {
      // Wave 60: Single-hwctx multi-entry 32-core BFP16EBS8 prefill PDI (~0.1 ms CP swap!)
      std::string pf_path = build_dir + "/xdna/deepstrix_prefill_8col.xdna";
      if (FILE* f = std::fopen(pf_path.c_str(), "rb")) {
        std::fclose(f);
        FbExec* ex_pf = fb.load_npu_xdna(pf_path);
        k_npu_sh_w13_3t_ = fb.get_kernel(ex_pf, "bfp16_sh_w13_3t_m2048");
        k_npu_sh_w2_3t_  = fb.get_kernel(ex_pf, "bfp16_sh_w2_3t_m2048");
      }
    }
    std::fprintf(stderr, "[FullBoxKernels] Loaded XDNA2 AIE2P .xdna: sh13_3t=%d sh2_3t=%d router5=%d\n",
                 (int)k_npu_sh_w13_3t_.valid(), (int)k_npu_sh_w2_3t_.valid(),
                 (int)k_npu_dec_router5_.valid());
  }
}

void FullBoxKernels::mxfp4_gemv(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                                const FbBuf& w_code, size_t wc_off, const FbBuf& w_scale, size_t ws_off,
                                int T, int N, int K, bool out_bf16, bool accum_y, float row_scale, uint32_t pal32) {
  iree_hal_buffer_ref_t refs[4] = {
      y.ref(y_off), x.ref(x_off), w_code.ref(wc_off), w_scale.ref(ws_off),
  };
  #pragma pack(push, 1)
  struct { int32_t N, K; float row_scale; uint32_t pal32; } c{N, K, row_scale, pal32};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_mx_gemv_[T - 1][out_bf16 ? 1 : 0][accum_y ? 1 : 0],
                    (N + 7) / 8, 1, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
}

void FullBoxKernels::mxfp4_batch_w1w3_off(const FbBuf& gate_batch, const FbBuf& up_batch,
                                          const FbBuf& x_bf16, const FbBuf& cache_buf, const FbBuf& desc_buf,
                                          int count, int N, int K) {
  iree_hal_buffer_ref_t refs[5] = {
      gate_batch.ref(), up_batch.ref(), x_bf16.ref(), cache_buf.ref(), desc_buf.ref(),
  };
  int32_t c[2] = {N, K};
  fb_->dispatch_gpu(k_mx_batch_w1w3_, (N + 7) / 8, 2 * count, 1, 256, 1, 1, refs, 5, c, sizeof(c));
}

void FullBoxKernels::mxfp4_batch_w1w3_swiglu_aq_off(const FbBuf& mid_batch, const FbBuf& x_bf16,
                                                    const FbBuf& cache_buf, const FbBuf& desc_buf,
                                                    int count, int N, int K, float limit, size_t desc_off,
                                                    bool coh_scales) {
  iree_hal_buffer_ref_t refs[5] = {
      mid_batch.ref(), x_bf16.ref(), cache_buf.ref(), desc_buf.ref(desc_off), bail_ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t N, K; float lim; } c{N, K, limit};
  #pragma pack(pop)
  fb_->dispatch_gpu(coh_scales ? k_mx_batch_w1w3_swiglu_aq_ : k_mx_batch_w1w3_swiglu_aq_warm_,
                    (N + 31) / 32, count, 1, 256, 1, 1, refs, 5, &c, sizeof(c));
}

void FullBoxKernels::mxfp4_batch_w2_accum_t1_off(const FbBuf& y_acc, const FbBuf& mid_batch,
                                                 const FbBuf& cache_buf, const FbBuf& desc_buf,
                                                 int count, int N, int K, size_t desc_off, bool coh_scales) {
  static const bool no_w2_8l = (std::getenv("DSV41_NO_W2_8L") != nullptr);
  iree_hal_buffer_ref_t refs[5] = {
      y_acc.ref(), mid_batch.ref(), cache_buf.ref(), desc_buf.ref(desc_off), bail_ref(),
  };
  if (K == 2304 && !no_w2_8l) {
    // Wave 28A + 42: LDS-hoisted desc[], ph=0, inter-expert prefetch, cached warm scales (coh_scales=false)!
    int32_t c[2] = {count, N};
    fb_->dispatch_gpu(coh_scales ? k_mx_batch_w2_k2304_8l_t1_coh_ : k_mx_batch_w2_k2304_8l_t1_,
                      (N + 31) / 32, 1, 1, 256, 1, 1, refs, 5, c, sizeof(c));
    return;
  }
  int32_t c[3] = {count, N, K};
  fb_->dispatch_gpu(k_mx_batch_w2_t1_, (N + 7) / 8, 1, 1, 256, 1, 1, refs, 5, c, sizeof(c));
}

void FullBoxKernels::mxfp4_batch_w2_accum_multi_off(const FbBuf& y_acc, const FbBuf& mid_batch,
                                                    const FbBuf& cache_buf, const FbBuf& desc_buf,
                                                    int T, int count, int N, int K, size_t desc_off) {
  iree_hal_buffer_ref_t refs[4] = {
      y_acc.ref(), mid_batch.ref(), cache_buf.ref(), desc_buf.ref(desc_off),
  };
  int32_t c[3] = {count, N, K};
  fb_->dispatch_gpu(k_mx_batch_w2_multi_, (N + 7) / 8, T, 1, 256, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::mxfp4_batch_dedup4_w1w3_swiglu_aq_off(const FbBuf& mid_batch, const FbBuf& x_bf16,
                                                           const FbBuf& cache_buf, const FbBuf& desc_buf,
                                                           size_t desc_off, int count, int N, int K, float limit,
                                                           int max_grid_y, int max_t, bool is_slab) {
  iree_hal_buffer_ref_t refs[4] = {
      mid_batch.ref(), x_bf16.ref(), cache_buf.ref(), desc_buf.ref(desc_off),
  };
  #pragma pack(push, 1)
  struct { int32_t count, N, K; float lim; } c{count, N, K, limit};
  #pragma pack(pop)
  int gy = (count < 0) ? (max_grid_y > 0 ? max_grid_y : 15) : count;
  const auto& kern = is_slab ? k_mx_batch_dedup4_w1w3_slab_
                             : ((max_t <= 3) ? k_mx_batch_dedup3_w1w3_ : k_mx_batch_dedup4_w1w3_);
  fb_->dispatch_gpu(kern, (N + 31) / 32, gy, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
}

void FullBoxKernels::mxfp4_batch_dedup4_w2_accum_off(const FbBuf& y_acc, const FbBuf& mid_batch,
                                                     const FbBuf& cache_buf, const FbBuf& desc_buf,
                                                     size_t desc_off, int T, int count, int N, int K,
                                                     bool is_slab) {
  static const bool no_w2_8l = (std::getenv("DSV41_NO_W2_8L") != nullptr);
  iree_hal_buffer_ref_t refs[4] = {
      y_acc.ref(), mid_batch.ref(), cache_buf.ref(), desc_buf.ref(desc_off),
  };
  if (K == 2304 && !no_w2_8l) {
    // Wave 29C + Wave 49: Zero-tail 8-lane/row K=2304 Dedup W2 (immutable slab uses LDS-hoisted desc + cached scales!)
    int32_t c[3] = {T, count, N};
    const auto& kern = is_slab ? k_mx_batch_dedup4_w2_k2304_8l_slab_
                               : ((T <= 3) ? k_mx_batch_dedup3_w2_k2304_8l_ : k_mx_batch_dedup4_w2_k2304_8l_);
    fb_->dispatch_gpu(kern, (N + 31) / 32, 1, 1, 256, 1, 1, refs, 4, c, sizeof(c));
    return;
  }
  int32_t c[4] = {T, count, N, K};
  const auto& kern = (T <= 3) ? k_mx_batch_dedup3_w2_ : k_mx_batch_dedup4_w2_;
  fb_->dispatch_gpu(kern, (N + 7) / 8, 1, 1, 256, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::mxfp4_batch_pf3_w1w3_swiglu_aq_off(const FbBuf& mid_batch, const FbBuf& x_bf16,
                                                        const FbBuf& cache_buf, const FbBuf& desc_buf,
                                                        size_t desc_off, int count, int N, int K, float limit) {
  iree_hal_buffer_ref_t refs[4] = {
      mid_batch.ref(), x_bf16.ref(), cache_buf.ref(), desc_buf.ref(desc_off),
  };
  #pragma pack(push, 1)
  struct { int32_t count, N, K; float lim; } c{count, N, K, limit};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_mx_batch_pf3_w1w3_, (N + 31) / 32, count, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
}

void FullBoxKernels::mxfp4_batch_pf3_w2_accum_off(const FbBuf& y_acc, const FbBuf& mid_batch,
                                                  const FbBuf& cache_buf, const FbBuf& desc_buf,
                                                  size_t desc_off, int count, int N, int K) {
  iree_hal_buffer_ref_t refs[4] = {
      y_acc.ref(), mid_batch.ref(), cache_buf.ref(), desc_buf.ref(desc_off),
  };
  int32_t c[3] = {count, N, K};
  fb_->dispatch_gpu(k_mx_batch_pf3_w2_, (N + 7) / 8, count, 1, 256, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::dspark_build_dedup4_desc(const FbBuf& desc_buf, size_t desc_off,
                                              const FbBuf& topk_idx, const FbBuf& topk_w,
                                              const FbBuf& slab_meta, int dl, int B, int top_k, int n_exp) {
  iree_hal_buffer_ref_t refs[4] = {
      desc_buf.ref(desc_off), topk_idx.ref(), topk_w.ref(), slab_meta.ref(),
  };
  int32_t c[4] = {dl, B, top_k, n_exp};
  fb_->dispatch_gpu(k_dspark_build_desc_, 1, 1, 1, 32, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::mxfp4_w2_scatter(const FbBuf& y_acc, const FbBuf& mid_bf16,
                                      const FbBuf& w_code, size_t wc_off, const FbBuf& w_scale, size_t ws_off,
                                      int nt, const int32_t* tok_ids, const float* rweights, int N, int K,
                                      uint32_t pal32) {
  iree_hal_buffer_ref_t refs[4] = {
      y_acc.ref(), mid_bf16.ref(), w_code.ref(wc_off), w_scale.ref(ws_off),
  };
  #pragma pack(push, 1)
  struct {
    int32_t N, K;
    uint32_t pal32;
    int32_t t[8];
    float   w[8];
  } c{};
  #pragma pack(pop)
  c.N = N;
  c.K = K;
  c.pal32 = pal32;
  for (int i = 0; i < nt && i < 8; ++i) {
    c.t[i] = tok_ids[i];
    c.w[i] = rweights[i];
  }
  fb_->dispatch_gpu(k_mx_w2_scatter_[nt - 2], (N + 7) / 8, 1, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
}

void FullBoxKernels::swiglu_actquant_bf16(const FbBuf& mid, size_t mid_off, const FbBuf& gate, size_t g_off,
                                          const FbBuf& up, size_t u_off, int rows, int N, float limit) {
  int blks = N >> 5;
  iree_hal_buffer_ref_t refs[4] = {
      mid.ref(mid_off), gate.ref(g_off), up.ref(u_off), dummy_buf_.ref(16384, 131072),
  };
  #pragma pack(push, 1)
  struct { int32_t blks, N; float lim; } c{blks, N, limit};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_swiglu_aq_, (blks + 7) / 8, rows, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
}

void FullBoxKernels::mxfp4_wmma_gemm(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                                     const FbBuf& w_code, size_t wc_off, const FbBuf& w_scale, size_t ws_off,
                                     int M, int N, int K, bool out_bf16, bool accum_y, uint32_t pal32) {
  iree_hal_buffer_ref_t refs[4] = {
      y.ref(y_off), x.ref(x_off), w_code.ref(wc_off), w_scale.ref(ws_off),
  };
  #pragma pack(push, 1)
  struct { int32_t M, N, K; uint32_t pal32; } c{M, N, K, pal32};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_mx_wmma_[out_bf16 ? 1 : 0][accum_y ? 1 : 0],
                    (N + 255) / 256, (M + 127) / 128, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
}

void FullBoxKernels::mxfp4_wmma_gather_w1w3_swiglu_aq(
    const FbBuf& mid_bf16, const FbBuf& x_bf16,
    const FbBuf& w1_code, size_t w1c_off, const FbBuf& w1_scale, size_t w1s_off,
    const FbBuf& w3_code, size_t w3c_off, const FbBuf& w3_scale, size_t w3s_off,
    const FbBuf& row_idxs, size_t idxs_off,
    int M, int N, int K, float limit, uint32_t pal32, bool direct_x) {
  iree_hal_buffer_ref_t refs[7] = {
      mid_bf16.ref(), x_bf16.ref(),
      w1_code.ref(w1c_off), w1_scale.ref(w1s_off),
      w3_code.ref(w3c_off), w3_scale.ref(w3s_off),
      row_idxs.ref(idxs_off),
  };
  static const int pf_128_min = []() {
    const char* e = std::getenv("DSV41_PF_128_MIN");
    return e ? std::atoi(e) : 129;
  }();
  #pragma pack(push, 1)
  struct { int32_t M, N, K; float lim; uint32_t pal32; } c{M, N, K, limit, pal32};
  #pragma pack(pop)
  if (M <= 32) {
    fb_->dispatch_gpu(k_mx_wmma_w1w3_32_, (N + 31) / 32, (M + 31) / 32, 1, 128, 1, 1, refs, 7, &c, sizeof(c));
  } else if (M < pf_128_min) {
    // Wave 12B + 31B: 64x64 BK=64 fused W1+W3+SwiGLU+AQ (2 WGs/CU, direct MALL-hot p_xgath when M<0!)
    if (direct_x) c.M = -M;
    fb_->dispatch_gpu(k_mx_wmma_w1w3_64_, (N + 63) / 64, (M + 63) / 64, 1, 256, 1, 1, refs, 7, &c, sizeof(c));
  } else {
    // Wave 23A + 28B: High-AI 128x128 BK=64 fused W1+W3+SwiGLU+AQ (M<0 -> direct contiguous MALL-hot p_xgath!)
    if (direct_x) c.M = -M;
    fb_->dispatch_gpu(k_mx_wmma_w1w3_128_, (N + 127) / 128, (M + 127) / 128, 1, 256, 1, 1, refs, 7, &c, sizeof(c));
  }
}

void FullBoxKernels::mxfp4_wmma_w2_scatter_add(const FbBuf& y_acc, const FbBuf& x,
                                               const FbBuf& w_code, size_t wc_off, const FbBuf& w_scale, size_t ws_off,
                                               const FbBuf& row_idxs, size_t idxs_off, const FbBuf& route_wts, size_t wts_off,
                                               int M, int N, int K, uint32_t pal32) {
  iree_hal_buffer_ref_t refs[6] = {
      y_acc.ref(), x.ref(), w_code.ref(wc_off), w_scale.ref(ws_off),
      row_idxs.ref(idxs_off), route_wts.ref(wts_off),
  };
  #pragma pack(push, 1)
  struct { int32_t M, N, K; uint32_t pal32; } c{M, N, K, pal32};
  #pragma pack(pop)
  static const int pf_w2_64_max = []() {
    const char* e = std::getenv("DSV41_PF_W2_64_MAX");
    return e ? std::atoi(e) : 128;
  }();
  if (M <= 32) {
    fb_->dispatch_gpu(k_mx_wmma_w2_32_, (N + 127) / 128, (M + 31) / 32, 1, 256, 1, 1, refs, 6, &c, sizeof(c));
  } else if (M <= pf_w2_64_max) {
    // Wave 12B + 29B: 64x128 BK=64 fused W2+Scatter (2 WGs/CU = 16 waves/CU, swizzled + staggered!)
    fb_->dispatch_gpu(k_mx_wmma_w2_64_, (N + 127) / 128, (M + 63) / 64, 1, 256, 1, 1, refs, 6, &c, sizeof(c));
  } else {
    // Wave 12B + 28B: 128x256 BK=64 fused W2+Scatter
    fb_->dispatch_gpu(k_mx_wmma_w2_scatter_, (N + 255) / 256, (M + 127) / 128, 1, 256, 1, 1, refs, 6, &c, sizeof(c));
  }
}

void FullBoxKernels::gather_rows_grouped_bf16(const FbBuf& dst, const FbBuf& src, const FbBuf& row_idxs,
                                              const FbBuf& spans, size_t spans_off, int total_rows, int n_spans, int D) {
  if (total_rows <= 0 || n_spans <= 0) return;
  iree_hal_buffer_ref_t refs[4] = { dst.ref(), src.ref(), row_idxs.ref(), spans.ref(spans_off) };
  int32_t c[2] = {n_spans, D};
  fb_->dispatch_gpu(k_gather_grouped_, static_cast<uint32_t>(total_rows), 1, 1, 256, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::mxfp4_batch_pf8_w1w3_swiglu_aq_off(
    const FbBuf& mid_batch, const FbBuf& x_bf16,
    const FbBuf& cache_buf, const FbBuf& row_idxs,
    const FbBuf& desc_buf, size_t desc_off,
    int count, int N, int K, float limit) {
  if (count <= 0) return;
  iree_hal_buffer_ref_t refs[5] = {
      mid_batch.ref(), x_bf16.ref(), cache_buf.ref(), row_idxs.ref(), desc_buf.ref(desc_off),
  };
  #pragma pack(push, 1)
  struct { int32_t count, N, K; float lim; } c{count, N, K, limit};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_mx_batch_pf8_w1w3_, (N + 31) / 32, static_cast<uint32_t>(count), 1, 256, 1, 1, refs, 5, &c, sizeof(c));
}

void FullBoxKernels::mxfp4_batch_pf8_w2_accum_off(
    const FbBuf& y_acc, const FbBuf& mid_batch,
    const FbBuf& cache_buf, const FbBuf& row_idxs,
    const FbBuf& route_wts, const FbBuf& desc_buf,
    size_t desc_off, int count, int N, int K) {
  if (count <= 0) return;
  iree_hal_buffer_ref_t refs[6] = {
      y_acc.ref(), mid_batch.ref(), cache_buf.ref(), row_idxs.ref(), route_wts.ref(), desc_buf.ref(desc_off),
  };
  int32_t c[3] = {count, N, K};
  fb_->dispatch_gpu(k_mx_batch_pf8_w2_, (N + 7) / 8, static_cast<uint32_t>(count), 1, 256, 1, 1, refs, 6, c, sizeof(c));
}

void FullBoxKernels::mxfp4_grouped_w1w3_swiglu_aq(const FbBuf& mid_bf16, const FbBuf& x_bf16, const FbBuf& xgath_bf16,
                                                  const FbBuf& wbuf, const FbBuf& row_idxs,
                                                  const FbBuf& tiles, size_t tiles_off, int n_tiles,
                                                  int N, int K, float limit, int tail_mode) {
  if (n_tiles <= 0) return;
  iree_hal_buffer_ref_t refs[6] = {
      mid_bf16.ref(), x_bf16.ref(), xgath_bf16.ref(), wbuf.ref(), row_idxs.ref(), tiles.ref(tiles_off),
  };
  #pragma pack(push, 1)
  struct { int32_t N, K; float lim; } c{N, K, limit};
  #pragma pack(pop)
  const FbKernel& kern = (tail_mode == 2) ? k_mx_grp_w1w3_32x128_
                       : (tail_mode == 1) ? k_mx_grp_w1w3_tail_
                                          : k_mx_grp_w1w3_128_;
  fb_->dispatch_gpu(kern, static_cast<uint32_t>(n_tiles), 1, 1, 256, 1, 1, refs, 6, &c, sizeof(c));
}

void FullBoxKernels::mxfp4_grouped_w2_scatter(const FbBuf& y_acc, const FbBuf& mid_bf16, const FbBuf& wbuf,
                                              const FbBuf& row_idxs, const FbBuf& route_wts,
                                              const FbBuf& tiles, size_t tiles_off, int n_tiles,
                                              int N, int K, int tail_mode) {
  if (n_tiles <= 0) return;
  iree_hal_buffer_ref_t refs[6] = {
      y_acc.ref(), mid_bf16.ref(), wbuf.ref(), row_idxs.ref(), route_wts.ref(), tiles.ref(tiles_off),
  };
  int32_t c[2] = {N, K};
  const FbKernel& kern = (tail_mode == 2) ? k_mx_grp_w2_32x256_
                       : (tail_mode == 1) ? k_mx_grp_w2_tail_
                                          : k_mx_grp_w2_256_;
  fb_->dispatch_gpu(kern, static_cast<uint32_t>(n_tiles), 1, 1, 256, 1, 1, refs, 6, c, sizeof(c));
}

void FullBoxKernels::mxfp4_grouped_w2_6slot_tail(const FbBuf& y_slots_f32, const FbBuf& mid_bf16, const FbBuf& wbuf,
                                                 const FbBuf& slot_row_idxs, const FbBuf& route_wts,
                                                 const FbBuf& tiles, size_t tiles_off, int n_tiles,
                                                 int N, int K) {
  if (n_tiles <= 0) return;
  iree_hal_buffer_ref_t refs[6] = {
      y_slots_f32.ref(), mid_bf16.ref(), wbuf.ref(), slot_row_idxs.ref(), route_wts.ref(), tiles.ref(tiles_off),
  };
  int32_t c[2] = {N, K};
  fb_->dispatch_gpu(k_mx_grp_w2_6slot_tail_, static_cast<uint32_t>(n_tiles), 1, 1, 256, 1, 1, refs, 6, c, sizeof(c));
}

void FullBoxKernels::reduce_moe_6slots_f32(const FbBuf& y_acc_f32, const FbBuf& slots_f32, int T, int D) {
  if (T <= 0) return;
  iree_hal_buffer_ref_t refs[2] = { y_acc_f32.ref(), slots_f32.ref() };
  int32_t c[2] = {T, D};
  fb_->dispatch_gpu(k_reduce_moe_6slots_, (D + 255) / 256, static_cast<uint32_t>(T), 1, 256, 1, 1, refs, 2, c, sizeof(c));
}

void FullBoxKernels::head_gumbel_and_deepconf_top20(const FbBuf& out_tok, const FbBuf& out_conf,
                                                    const FbBuf& logits_f32, const FbBuf& tok_meta,
                                                    int T, int V) {
  if (T <= 0) return;
  iree_hal_buffer_ref_t refs[4] = { out_tok.ref(), out_conf.ref(), logits_f32.ref(), tok_meta.ref() };
  int32_t c[2] = {T, V};
  fb_->dispatch_gpu(k_head_gumbel_deepconf_top20_, static_cast<uint32_t>(T), 1, 1, 256, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::kv_norm_rope_aq_write_win_batched(const FbBuf& kv_bf16, const FbBuf& win_ring_pool,
                                                       const FbBuf& norm_w, const FbBuf& cos_tab,
                                                       const FbBuf& tok_meta,
                                                       int B, int head_dim, int rope_dim, int win_size, float eps) {
  if (B <= 0) return;
  iree_hal_buffer_ref_t refs[5] = {
      kv_bf16.ref(), win_ring_pool.ref(), norm_w.ref(), cos_tab.ref(), tok_meta.ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t hd, rd, ws; float eps; } c{head_dim, rope_dim, win_size, eps};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_kv_norm_rope_aq_win_batched_, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, refs, 5, &c, sizeof(c));
}

void FullBoxKernels::comp_cr2_step_batched(const FbBuf& comp_lat, const FbBuf& kv_state_pool, const FbBuf& sc_state_pool,
                                           const FbBuf& cur_kv, const FbBuf& cur_sc, const FbBuf& norm_w,
                                           const FbBuf& tok_meta, int B, int D, float eps) {
  if (B <= 0) return;
  iree_hal_buffer_ref_t refs[7] = {
      comp_lat.ref(), kv_state_pool.ref(), sc_state_pool.ref(),
      cur_kv.ref(), cur_sc.ref(), norm_w.ref(), tok_meta.ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t D; float eps; } c{D, eps};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_comp_cr2_step_batched_, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, refs, 7, &c, sizeof(c));
}

void FullBoxKernels::comp_write_kv_idx_batched(const FbBuf& suf_comp_kv, const FbBuf& suf_idx_k,
                                               const FbBuf& comp_lat, const FbBuf& idx_k_tmp, const FbBuf& idx_k_norm,
                                               const FbBuf& cos_tab, const FbBuf& tok_meta,
                                               int B, int cr, int pref_slots, int suf_stride,
                                               int HD, int ID, int rope_dim, float eps) {
  if (B <= 0) return;
  iree_hal_buffer_ref_t refs[7] = {
      suf_comp_kv.ref(), suf_idx_k.ref(), comp_lat.ref(), idx_k_tmp.ref(),
      idx_k_norm.ref(), cos_tab.ref(), tok_meta.ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t cr, ps, ss, hd, id, rd; float eps; } c{cr, pref_slots, suf_stride, HD, ID, rope_dim, eps};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_comp_write_kv_idx_batched_, 2, static_cast<uint32_t>(B), 1, 256, 1, 1, refs, 7, &c, sizeof(c));
}

void FullBoxKernels::indexer_scores_batched_split(const FbBuf& scores, const FbBuf& q_idx,
                                                  const FbBuf& pref_idx_k, const FbBuf& suf_idx_k,
                                                  const FbBuf& weights, const FbBuf* cand_mask,
                                                  const FbBuf& tok_meta,
                                                  int B, int comp_len, int pref_slots, int suf_stride) {
  if (B <= 0 || comp_len <= 0) return;
  const int use_cm = (cand_mask && cand_mask->valid()) ? 1 : 0;
  iree_hal_buffer_ref_t refs[7] = {
      scores.ref(), q_idx.ref(), pref_idx_k.ref(), suf_idx_k.ref(), weights.ref(),
      use_cm ? cand_mask->ref() : dummy_buf_.ref(0, 4096), tok_meta.ref(),
  };
  int32_t c[5] = {B, comp_len, pref_slots, suf_stride, use_cm};
  fb_->dispatch_gpu(k_idx_scores_batched_split_, (comp_len + 63) / 64, 1, 1, 256, 1, 1, refs, 7, c, sizeof(c));
}

void FullBoxKernels::sparse_attn_batched_rope_aq(const FbBuf& out_bf16, const FbBuf& q_bf16,
                                                 const FbBuf& win_kv_pool,
                                                 const FbBuf* pref_comp_kv, const FbBuf* suf_comp_kv,
                                                 const FbBuf* comp_idxs,
                                                 const FbBuf& attn_sink, const FbBuf& cos_tab,
                                                 const FbBuf& tok_meta,
                                                 int B, int win_size, int pref_slots, int suf_stride,
                                                 int n_comp_sel, int H, int D, int rope_dim, float scale) {
  if (B <= 0) return;
  iree_hal_buffer_ref_t refs[9] = {
      out_bf16.ref(), q_bf16.ref(), win_kv_pool.ref(),
      (pref_comp_kv && pref_comp_kv->valid()) ? pref_comp_kv->ref() : dummy_buf_.ref(0, 4096),
      (suf_comp_kv && suf_comp_kv->valid()) ? suf_comp_kv->ref() : dummy_buf_.ref(0, 4096),
      (comp_idxs && comp_idxs->valid()) ? comp_idxs->ref() : dummy_buf_.ref(0, 4096),
      attn_sink.ref(), cos_tab.ref(), tok_meta.ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t ws, ps, ss, ncs, H, D, rd; float sc; } c{win_size, pref_slots, suf_stride, n_comp_sel, H, D, rope_dim, scale};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_sparse_attn_batched_rope_aq_, static_cast<uint32_t>(H), static_cast<uint32_t>(B), 1, 32, 1, 1, refs, 9, &c, sizeof(c));
}

void FullBoxKernels::fp8_gemv(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                              const FbBuf& w_code, const FbBuf& w_scale,
                              int T, int N, int K, bool out_bf16, bool accum_y) {
  // Wave 59A (Guardrail #W8L3-6): Clean FP8 WMMA fallback for T > 8 (kills OOB array dereference!)
  if (T > 8) {
    fp8_wmma_gemm(y, y_off, x, x_off, w_code, w_scale, T, N, K, out_bf16, accum_y);
    return;
  }
  iree_hal_buffer_ref_t refs[4] = {
      y.ref(y_off), x.ref(x_off), w_code.ref(), w_scale.ref(),
  };
  // Wave 18C-1 + 41: Unified 16-lane/row hw16 for sh_w2 across ALL T=1..8 (kills T=6->7 72% FP32 cliff!)
  if (K == 2304 && !out_bf16 && !accum_y && T >= 1 && T <= 8) {
    int32_t c = N;
    fb_->dispatch_gpu(k_fp8_k2304_hw16_f32_[T - 1], (N + 31) / 32, 1, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
    return;
  }
  // Wave 42: Fixed k1280_hw16 (phase=0 fixes 4/8 channel collapse + no s_x LDS + inter-row prefetch) ON by default for wq_b!
  static const bool no_k1280_hw16 = (std::getenv("DSV41_NO_K1280_HW16") != nullptr);
  if (!no_k1280_hw16 && !accum_y && K == 1280 && out_bf16 && T >= 1 && T <= 8) {
    iree_hal_buffer_ref_t brefs[5] = { refs[0], refs[1], refs[2], refs[3], bail_ref() };
    int32_t c = N;
    fb_->dispatch_gpu(k_fp8_k1280_hw16_[T - 1], (N + 31) / 32, 1, 1, 256, 1, 1, brefs, 5, &c, sizeof(c));
    return;
  }
  static const bool use_fp8_fast_dec = (std::getenv("DSV41_FP8_FAST_DEC") != nullptr);
  if (use_fp8_fast_dec && !accum_y && T >= 1 && T <= 6) {
    if ((N & 31) == 0 && (K & 31) == 0) {
      iree_hal_buffer_ref_t brefs[5] = { refs[0], refs[1], refs[2], refs[3], bail_ref() };
      int32_t c[2] = {N, K};
      fb_->dispatch_gpu(k_fp8_gemv_4r_[T - 1][out_bf16 ? 1 : 0], (N + 31) / 32, 1, 1, 256, 1, 1, brefs, 5, c, sizeof(c));
      return;
    }
  }
  if (active_bail_buf_ != nullptr && T == 1 && out_bf16 && !accum_y) {
    iree_hal_buffer_ref_t brefs[5] = { refs[0], refs[1], refs[2], refs[3], bail_ref() };
    int32_t c[2] = {N, K};
    fb_->dispatch_gpu(k_fp8_gemv_1_bf16_bail_, (N + 7) / 8, 1, 1, 256, 1, 1, brefs, 5, c, sizeof(c));
    return;
  }
  int32_t c[2] = {N, K};
  fb_->dispatch_gpu(k_fp8_gemv_[T - 1][out_bf16 ? 1 : 0][accum_y ? 1 : 0],
                    (N + 7) / 8, 1, 1, 256, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::fp8_dual_gemv(const FbBuf& y0, const FbBuf& y1, const FbBuf& x,
                                   const FbBuf& w0_c, const FbBuf& w0_s, const FbBuf& w1_c, const FbBuf& w1_s,
                                   int T, int N, int K) {
  if (T > 8) {
    fp8_wmma_gemm(y0, 0, x, 0, w0_c, w0_s, T, N, K, false, false);
    fb_->skip_next_barrier();
    fp8_wmma_gemm(y1, 0, x, 0, w1_c, w1_s, T, N, K, false, false);
    return;
  }
  iree_hal_buffer_ref_t refs[7] = {
      y0.ref(), y1.ref(), x.ref(), w0_c.ref(), w0_s.ref(), w1_c.ref(), w1_s.ref(),
  };
  int32_t c[2] = {N, K};
  fb_->dispatch_gpu(k_fp8_dual_[T - 1], (N + 7) / 8, 2, 1, 256, 1, 1, refs, 7, c, sizeof(c));
}

void FullBoxKernels::fp8_dual_swiglu_aq(const FbBuf& mid, const FbBuf& x,
                                        const FbBuf& w1_c, const FbBuf& w1_s, const FbBuf& w3_c, const FbBuf& w3_s,
                                        int T, int N, int K, float limit) {
  if (T >= 1 && T <= 8) {
    iree_hal_buffer_ref_t refs[6] = {
        mid.ref(), x.ref(), w1_c.ref(), w1_s.ref(), w3_c.ref(), w3_s.ref(),
    };
    #pragma pack(push, 1)
    struct { int32_t N, K; float lim; } c{N, K, limit};
    #pragma pack(pop)
    fb_->dispatch_gpu(k_fp8_dual_swi_aq_[T - 1], (N + 31) / 32, 1, 1, 256, 1, 1, refs, 6, &c, sizeof(c));
    return;
  }
  // Wave 59A (Guardrail #W8L3-6): Fix silent T > 8 no-op via shipped FP8 WMMA W1W3+SwiGLU+AQ!
  fp8_wmma_w1w3_swiglu_aq(mid, x, w1_c, w1_s, w3_c, w3_s, T, N, K, limit);
}

void FullBoxKernels::fp8_dual_swiglu_noaq_t1(const FbBuf& mid, const FbBuf& x,
                                             const FbBuf& w1_c, const FbBuf& w1_s, const FbBuf& w3_c, const FbBuf& w3_s,
                                             int N, int K, float limit) {
  iree_hal_buffer_ref_t refs[7] = {
      mid.ref(), x.ref(), w1_c.ref(), w1_s.ref(), w3_c.ref(), w3_s.ref(), bail_ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t N, K; float lim; } c{N, K, limit};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_fp8_dual_swi_noaq_1_, (N + 3) / 4, 1, 1, 128, 1, 1, refs, 7, &c, sizeof(c));
}

void FullBoxKernels::fp8_gemv_k2304_prolaq_t1(const FbBuf& y, const FbBuf& x,
                                              const FbBuf& w_code, const FbBuf& w_scale, int N) {
  iree_hal_buffer_ref_t refs[5] = { y.ref(), x.ref(), w_code.ref(), w_scale.ref(), bail_ref() };
  int32_t c = N;
  fb_->dispatch_gpu(k_fp8_k2304_hw16_f32_prolaq_1_, (N + 31) / 32, 1, 1, 256, 1, 1, refs, 5, &c, sizeof(c));
}

void FullBoxKernels::fp8_dual_asym_gemv(const FbBuf& y0, const FbBuf& y1, const FbBuf& x,
                                        const FbBuf& w0_c, const FbBuf& w0_s, const FbBuf& w1_c, const FbBuf& w1_s,
                                        int T, int N0, int N1, int K) {
  if (T > 8) {
    fp8_wmma_gemm(y0, 0, x, 0, w0_c, w0_s, T, N0, K, true, false);
    fb_->skip_next_barrier();
    fp8_wmma_gemm(y1, 0, x, 0, w1_c, w1_s, T, N1, K, true, false);
    return;
  }
  iree_hal_buffer_ref_t refs[8] = {
      y0.ref(), y1.ref(), x.ref(), w0_c.ref(), w0_s.ref(), w1_c.ref(), w1_s.ref(), bail_ref(),
  };
  int32_t c[3] = {N0, N1, K};
  int wgs = (N0 + 7) / 8 + (N1 + 7) / 8;
  fb_->dispatch_gpu(k_fp8_dual_asym_[T - 1], wgs, 1, 1, 256, 1, 1, refs, 8, c, sizeof(c));
}

void FullBoxKernels::fp8_grouped_wo_a_aq(const FbBuf& y, const FbBuf& o, const FbBuf& w_c, const FbBuf& w_s,
                                         int T, int groups, int out_per_group, int in_per_group) {
  if (T <= 8) {
    iree_hal_buffer_ref_t refs[5] = { y.ref(), o.ref(), w_c.ref(), w_s.ref(), bail_ref() };
    int32_t c[3] = {groups, out_per_group, in_per_group};
    fb_->dispatch_gpu(k_fp8_woa_aq_[T - 1], (out_per_group + 31) / 32, groups, 1, 256, 1, 1, refs, 5, c, sizeof(c));
    return;
  }
  fp8_grouped_wo_a(y, o, w_c, w_s, T, groups, out_per_group, in_per_group);
  act_quant_fp8_inplace(y, 0, T, groups * out_per_group);
}

void FullBoxKernels::fp8_grouped_wo_a(const FbBuf& y, const FbBuf& o, const FbBuf& w_c, const FbBuf& w_s,
                                      int T, int groups, int out_per_group, int in_per_group,
                                      int x_stride, int y_stride, size_t y_off) {
  if (T <= 8) {
    iree_hal_buffer_ref_t refs[4] = { y.ref(y_off), o.ref(), w_c.ref(), w_s.ref() };
    int32_t c[3] = {groups, out_per_group, in_per_group};
    fb_->dispatch_gpu(k_fp8_woa_[T - 1], (out_per_group + 7) / 8, groups, 1, 256, 1, 1, refs, 4, c, sizeof(c));
    return;
  }
  // Wave 9A + 11B + 29A + 30A: Single-launch grid.z=groups FP8 WMMA + fused AQ!
  // Default mode 0 (128x128): 0% dead cols on N=640 (5x128 exact!), 32 WMMAs/barrier (2x AI vs 64x128)!
  static const int woa_mode = []() {
    const char* e = std::getenv("DSV41_WOA_MODE");
    return e ? std::atoi(e) : 0; // 0=128x128, 1=64x128, 2=128x256
  }();
  iree_hal_buffer_ref_t refs[4] = { y.ref(y_off), o.ref(), w_c.ref(), w_s.ref() };
  int32_t c[6] = {T, groups, out_per_group, in_per_group,
                  x_stride ? x_stride : (groups * in_per_group),
                  y_stride ? y_stride : (groups * out_per_group)};
  if (woa_mode == 0 && (out_per_group & 127) == 0 && (out_per_group & 255) != 0) {
    fb_->dispatch_gpu(k_fp8_woa_wmma_128_,
                      (out_per_group + 127) / 128, (T + 127) / 128, groups,
                      256, 1, 1, refs, 4, c, sizeof(c));
    return;
  }
  if (woa_mode == 1 && (out_per_group & 127) == 0 && (out_per_group & 255) != 0) {
    fb_->dispatch_gpu(k_fp8_woa_wmma_64x128_,
                      (out_per_group + 127) / 128, (T + 63) / 64, groups,
                      256, 1, 1, refs, 4, c, sizeof(c));
    return;
  }
  fb_->dispatch_gpu(k_fp8_woa_wmma_,
                    (out_per_group + 255) / 256, (T + 127) / 128, groups,
                    256, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::fp8_wmma_gemm(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                                   const FbBuf& w_code, const FbBuf& w_scale,
                                   int M, int N, int K, bool out_bf16, bool accum_y,
                                   int x_stride, int y_stride) {
  static const bool use_fp8_64x128 = (std::getenv("DSV41_FP8_64X128") != nullptr);
  iree_hal_buffer_ref_t refs[4] = {
      y.ref(y_off), x.ref(x_off), w_code.ref(), w_scale.ref(),
  };
  int32_t c[5] = {M, N, K, x_stride ? x_stride : K, y_stride ? y_stride : N};
  if (use_fp8_64x128 && !accum_y) {
    fb_->dispatch_gpu(k_fp8_wmma_64x128_[out_bf16 ? 1 : 0],
                      (N + 127) / 128, (M + 63) / 64, 1, 256, 1, 1, refs, 4, c, sizeof(c));
    return;
  }
  fb_->dispatch_gpu(k_fp8_wmma_[out_bf16 ? 1 : 0][accum_y ? 1 : 0],
                    (N + 255) / 256, (M + 127) / 128, 1, 256, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::fp8_wmma_w1w3_swiglu_aq(const FbBuf& mid, const FbBuf& x,
                                             const FbBuf& w1_c, const FbBuf& w1_s,
                                             const FbBuf& w3_c, const FbBuf& w3_s,
                                             int M, int N, int K, float lim) {
  iree_hal_buffer_ref_t refs[6] = {
      mid.ref(), x.ref(), w1_c.ref(), w1_s.ref(), w3_c.ref(), w3_s.ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t M, N, K; float lim; } c{M, N, K, lim};
  #pragma pack(pop)
  if (M <= 512) {
    fb_->dispatch_gpu(k_fp8_wmma_w1w3_swi_aq_, (N + 63) / 64, (M + 63) / 64, 1, 256, 1, 1, refs, 6, &c, sizeof(c));
  } else {
    // Wave 23B: High-AI 128x128 BK=64 fused FP8 W1+W3+SwiGLU+AQ (64 WMMAs/barrier, -12.1 GiB DRAM on 8K!)
    fb_->dispatch_gpu(k_fp8_wmma_w1w3_swi_aq_128_, (N + 127) / 128, (M + 127) / 128, 1, 256, 1, 1, refs, 6, &c, sizeof(c));
  }
}

void FullBoxKernels::act_quant_fp8_inplace(const FbBuf& x, size_t x_off, int rows, int K) {
  int total_blks = rows * (K >> 5);
  int32_t c = total_blks;
  if (active_bail_buf_) {
    iree_hal_buffer_ref_t refs[2] = { x.ref(x_off), bail_ref() };
    fb_->dispatch_gpu(k_act_q_fp8_bail_, (total_blks + 7) / 8, 1, 1, 256, 1, 1, refs, 2, &c, sizeof(c));
    return;
  }
  iree_hal_buffer_ref_t refs[1] = { x.ref(x_off) };
  fb_->dispatch_gpu(k_act_q_fp8_, (total_blks + 7) / 8, 1, 1, 256, 1, 1, refs, 1, &c, sizeof(c));
}

void FullBoxKernels::bf16_linear(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                                 const FbBuf& w, size_t w_off, int T, int N, int K, bool out_bf16) {
  static const bool no_bf16_wmma = (std::getenv("DSV41_NO_BF16_WMMA") != nullptr);
  if (active_bail_buf_ && T == 1 && out_bf16 && (K & 1) == 0) {
    iree_hal_buffer_ref_t brefs[4] = { y.ref(y_off), x.ref(x_off), w.ref(w_off), bail_ref() };
    int32_t c[2] = {N, K};
    fb_->dispatch_gpu(k_bf16_t1_bf16_bail_, (N + 7) / 8, 1, 1, 256, 1, 1, brefs, 4, c, sizeof(c));
    return;
  }
  iree_hal_buffer_ref_t refs[3] = { y.ref(y_off), x.ref(x_off), w.ref(w_off) };
  if (T >= 1 && T <= 8 && (K & 7) == 0) {
    int32_t c[2] = {N, K};
    // Wave 18C-2: For small N<=512 (gate_w=384, dspark=128), use 64 threads (2 waves/WG) -> 192 WGs = 4.8 WGs/CU!
    const int wpg = (N <= 512) ? 2 : 8;
    fb_->dispatch_gpu(k_bf16_mt_[T - 1][out_bf16 ? 1 : 0], (N + wpg - 1) / wpg, 1, 1, wpg * 32, 1, 1, refs, 3, c, sizeof(c));
    return;
  }
  if (!no_bf16_wmma && T >= 16 && (K & 63) == 0) {
    int32_t c[3] = {T, N, K};
    if (T >= 128 && N >= 128) {
      // Wave 31A: 128x128 BK=64 zero-bank-conflict BF16 WMMA (32 WMMAs/barrier, 4x less p_x DRAM on gate_w/comp!)
      fb_->dispatch_gpu(k_bf16_wmma_128_[out_bf16 ? 1 : 0], (N + 127) / 128, (T + 127) / 128, 1, 256, 1, 1, refs, 3, c, sizeof(c));
      return;
    }
    fb_->dispatch_gpu(k_bf16_wmma_[out_bf16 ? 1 : 0], (N + 31) / 32, (T + 63) / 64, 1, 256, 1, 1, refs, 3, c, sizeof(c));
    return;
  }
  int32_t c[3] = {T, N, K};
  fb_->dispatch_gpu(k_bf16_lin_[out_bf16 ? 1 : 0], (N + 7) / 8, T, 1, 256, 1, 1, refs, 3, c, sizeof(c));
}

void FullBoxKernels::mhc_mixes(const FbBuf& pre_out, const FbBuf& post_out, const FbBuf& comb_out,
                               const FbBuf& part_mix, const FbBuf& part_ss,
                               const FbBuf& x, const FbBuf& hc_fn, const FbBuf& hc_scale, const FbBuf& hc_base,
                               int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters) {
  static const bool no_mhc_pf = (std::getenv("DSV41_NO_MHC_PF") != nullptr);
  if (!no_mhc_pf && T >= 16 && ((4 * D) & 511) == 0) {
    iree_hal_buffer_ref_t refs[4] = { part_mix.ref(), part_ss.ref(), x.ref(), hc_fn.ref() };
    int32_t c[2] = {T, D};
    fb_->dispatch_gpu(k_mhc_prefill_, (T + 15) / 16, 8, 1, 256, 1, 1, refs, 4, c, sizeof(c));
  } else {
    iree_hal_buffer_ref_t refs[5] = { part_mix.ref(), part_ss.ref(), x.ref(), hc_fn.ref(), bail_ref() };
    int32_t c[2] = {0, D};
    fb_->dispatch_gpu(k_mhc_part_, 24 * 8, T, 1, 256, 1, 1, refs, 5, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[7] = {
        pre_out.ref(), post_out.ref(), comb_out.ref(),
        part_mix.ref(), part_ss.ref(), hc_scale.ref(), hc_base.ref(),
    };
    #pragma pack(push, 1)
    struct { int32_t slot, D; float rms_eps, hc_eps; int32_t iters; } c{0, D, rms_eps, hc_eps, sinkhorn_iters};
    #pragma pack(pop)
    fb_->dispatch_gpu(k_mhc_sink_, T, 1, 1, 32, 1, 1, refs, 7, &c, sizeof(c));
  }
}

void FullBoxKernels::mhc_pre_rmsnorm(const FbBuf& out, const FbBuf& x, size_t x_off,
                                     const FbBuf& pre_mix, size_t pm_off, const FbBuf& norm_w,
                                     int T, int D, float rms_eps) {
  #pragma pack(push, 1)
  struct { int32_t D; float eps; } c{D, rms_eps};
  #pragma pack(pop)
  if (active_bail_buf_) {
    iree_hal_buffer_ref_t refs[5] = { out.ref(), x.ref(x_off), pre_mix.ref(pm_off), norm_w.ref(), bail_ref() };
    fb_->dispatch_gpu(k_mhc_pre_rms_bail_, T, 1, 1, 256, 1, 1, refs, 5, &c, sizeof(c));
    return;
  }
  iree_hal_buffer_ref_t refs[4] = { out.ref(), x.ref(x_off), pre_mix.ref(pm_off), norm_w.ref() };
  fb_->dispatch_gpu(k_mhc_pre_rms_, T, 1, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
}

void FullBoxKernels::mhc_pre_rmsnorm_aq(const FbBuf& out, const FbBuf& x, size_t x_off,
                                        const FbBuf& pre_mix, size_t pm_off, const FbBuf& norm_w,
                                        int T, int D, float rms_eps) {
  iree_hal_buffer_ref_t refs[4] = { out.ref(), x.ref(x_off), pre_mix.ref(pm_off), norm_w.ref() };
  #pragma pack(push, 1)
  struct { int32_t D; float eps; } c{D, rms_eps};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_mhc_pre_rms_aq_, T, 1, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
}

void FullBoxKernels::mhc_post_mixes_nt(const FbBuf& out_h, const FbBuf& pre_out, const FbBuf& post_out, const FbBuf& comb_out,
                                       const FbBuf& part_mix, const FbBuf& part_ss,
                                       const FbBuf& sub, const FbBuf& res, const FbBuf& cur_post, const FbBuf& cur_comb,
                                       const FbBuf& hc_fn, const FbBuf& hc_scale, const FbBuf& hc_base,
                                       int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters,
                                       bool sub_is_f32) {
  const bool use_pf = (T >= 16 && (D & 511) == 0);
  {
    iree_hal_buffer_ref_t refs[8] = {
        out_h.ref(), part_mix.ref(), part_ss.ref(),
        sub.ref(), res.ref(), cur_post.ref(), cur_comb.ref(), hc_fn.ref(),
    };
    if (use_pf) {
      // Wave 24C: Zero-Reread NT Prefill Fused mHC Post + Mixes (kills 40+ GiB DRAM on 8K, 80+ GiB on 16K!)
      int32_t c[2] = {T, D};
      fb_->dispatch_gpu(sub_is_f32 ? k_mhc_post_pf_nt_f32_ : k_mhc_post_pf_nt_bf16_,
                        (T + 15) / 16, 8, 1, 256, 1, 1, refs, 8, c, sizeof(c));
    } else if (T >= 2 && T <= 6) {
      int32_t c = D;
      // Wave 17B + 18B: Single BF16 hc_fn read across ALL T tokens with hardware dot2_bf16!
      fb_->dispatch_gpu(sub_is_f32 ? k_mhc_post_proj_nt_f32_mt_[T - 2] : k_mhc_post_proj_nt_mt_[T - 2],
                        40, 1, 1, 256, 1, 1, refs, 8, &c, sizeof(c));
    } else {
      iree_hal_buffer_ref_t brefs[9] = {
          out_h.ref(), part_mix.ref(), part_ss.ref(),
          sub.ref(), res.ref(), cur_post.ref(), cur_comb.ref(), hc_fn.ref(), bail_ref(),
      };
      int32_t c = D;
      fb_->dispatch_gpu(sub_is_f32 ? k_mhc_post_proj_nt_f32_ : k_mhc_post_proj_nt_,
                        40, T, 1, 256, 1, 1, brefs, 9, &c, sizeof(c));
    }
  }
  {
    iree_hal_buffer_ref_t refs[7] = {
        pre_out.ref(), post_out.ref(), comb_out.ref(),
        part_mix.ref(), part_ss.ref(), hc_scale.ref(), hc_base.ref(),
    };
    #pragma pack(push, 1)
    struct { int32_t slot, D; float rms_eps, hc_eps; int32_t iters; } c{use_pf ? 0 : 40, D, rms_eps, hc_eps, sinkhorn_iters};
    #pragma pack(pop)
    fb_->dispatch_gpu(k_mhc_sink_, T, 1, 1, 32, 1, 1, refs, 7, &c, sizeof(c));
  }
}

void FullBoxKernels::mhc_mixes_part_only(const FbBuf& part_mix, const FbBuf& part_ss,
                                         const FbBuf& x, const FbBuf& hc_fn, int T, int D) {
  iree_hal_buffer_ref_t refs[5] = { part_mix.ref(), part_ss.ref(), x.ref(), hc_fn.ref(), bail_ref() };
  int32_t c[2] = {0, D};
  fb_->dispatch_gpu(k_mhc_part_, 24 * 8, T, 1, 256, 1, 1, refs, 5, c, sizeof(c));
}

void FullBoxKernels::mhc_post_proj_only_nt(const FbBuf& out_h, const FbBuf& part_mix, const FbBuf& part_ss,
                                           const FbBuf& sub, const FbBuf& res, const FbBuf& cur_post, const FbBuf& cur_comb,
                                           const FbBuf& hc_fn, int T, int D, bool sub_is_f32) {
  int32_t c = D;
  if (T >= 2 && T <= 6) {
    iree_hal_buffer_ref_t refs[8] = {
        out_h.ref(), part_mix.ref(), part_ss.ref(),
        sub.ref(), res.ref(), cur_post.ref(), cur_comb.ref(), hc_fn.ref(),
    };
    fb_->dispatch_gpu(sub_is_f32 ? k_mhc_post_proj_nt_f32_mt_[T - 2] : k_mhc_post_proj_nt_mt_[T - 2],
                      40, 1, 1, 256, 1, 1, refs, 8, &c, sizeof(c));
  } else {
    iree_hal_buffer_ref_t refs[9] = {
        out_h.ref(), part_mix.ref(), part_ss.ref(),
        sub.ref(), res.ref(), cur_post.ref(), cur_comb.ref(), hc_fn.ref(), bail_ref(),
    };
    fb_->dispatch_gpu(sub_is_f32 ? k_mhc_post_proj_nt_f32_ : k_mhc_post_proj_nt_,
                      40, T, 1, 256, 1, 1, refs, 9, &c, sizeof(c));
  }
}

void FullBoxKernels::mhc_sinkhorn_pre_rmsnorm_aq(const FbBuf& out_aq,
                                                 const FbBuf& pre_out, const FbBuf& post_out, const FbBuf& comb_out,
                                                 const FbBuf& x_h, const FbBuf& pre_in, const FbBuf& norm_w,
                                                 const FbBuf& part_mix, const FbBuf& part_ss,
                                                 const FbBuf& hc_scale, const FbBuf& hc_base,
                                                 int n_sk, int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters) {
  iree_hal_buffer_ref_t refs[12] = {
      out_aq.ref(), pre_out.ref(), post_out.ref(), comb_out.ref(),
      x_h.ref(), pre_in.ref(), norm_w.ref(),
      part_mix.ref(), part_ss.ref(), hc_scale.ref(), hc_base.ref(), bail_ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t n_sk, D; float rms_eps, hc_eps; int32_t iters; } c{n_sk, D, rms_eps, hc_eps, sinkhorn_iters};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_mhc_sink_pre_rms_aq_, T, 1, 1, 256, 1, 1, refs, 12, &c, sizeof(c));
}

void FullBoxKernels::mhc_sinkhorn_pre_rmsnorm_dual(const FbBuf& out_aq, const FbBuf& out_bf16,
                                                   const FbBuf& pre_out, const FbBuf& post_out, const FbBuf& comb_out,
                                                   const FbBuf& x_h, const FbBuf& pre_in, const FbBuf& norm_w,
                                                   const FbBuf& part_mix, const FbBuf& part_ss,
                                                   const FbBuf& hc_scale, const FbBuf& hc_base,
                                                   int n_sk, int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters) {
  iree_hal_buffer_ref_t refs[13] = {
      out_aq.ref(), out_bf16.ref(), pre_out.ref(), post_out.ref(), comb_out.ref(),
      x_h.ref(), pre_in.ref(), norm_w.ref(),
      part_mix.ref(), part_ss.ref(), hc_scale.ref(), hc_base.ref(), bail_ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t n_sk, D; float rms_eps, hc_eps; int32_t iters; } c{n_sk, D, rms_eps, hc_eps, sinkhorn_iters};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_mhc_sink_pre_rms_dual_, T, 1, 1, 256, 1, 1, refs, 13, &c, sizeof(c));
}

void FullBoxKernels::rmsnorm_aq(const FbBuf& out, const FbBuf& x, const FbBuf& w, int T, int D, float eps) {
  iree_hal_buffer_ref_t refs[4] = { out.ref(), x.ref(), w.ref(), bail_ref() };
  #pragma pack(push, 1)
  struct { int32_t D; float eps; } c{D, eps};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_rmsnorm_aq_, T, 1, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
}

void FullBoxKernels::rope_and_aq(const FbBuf& x, const FbBuf& cos_tab, const FbBuf& sin_tab,
                                 int T, int H, int head_dim, int rope_dim,
                                 int start_pos, int pos_stride, bool inverse, int row_stride) {
  iree_hal_buffer_ref_t refs[3] = { x.ref(), cos_tab.ref(), sin_tab.ref() };
  int32_t c[7] = {H, head_dim, rope_dim, start_pos, pos_stride, inverse ? 1 : 0,
                  row_stride ? row_stride : (H * head_dim)};
  fb_->dispatch_gpu(k_rope_aq_, H, T, 1, 256, 1, 1, refs, 3, c, sizeof(c));
}

void FullBoxKernels::rope_q_kv_write_win(const FbBuf& q, const FbBuf& kv, const FbBuf& win_ring,
                                         const FbBuf& cos_tab, const FbBuf& sin_tab,
                                         int T, int H, int head_dim, int rope_dim, int start_pos, int win_size,
                                         const FbBuf* pos_buf, size_t pos_off) {
  iree_hal_buffer_ref_t refs[6] = {
      q.valid() ? q.ref() : dummy_buf_.ref(0, 4096),
      kv.ref(),
      win_ring.valid() ? win_ring.ref() : dummy_buf_.ref(0, 4096),
      cos_tab.ref(),
      sin_tab.ref(),
      (pos_buf && pos_buf->valid()) ? pos_buf->ref(pos_off, 4) : dummy_buf_.ref(0, 4096),
  };
  int32_t c[5] = {H, head_dim, rope_dim, start_pos, win_size};
  fb_->dispatch_gpu(k_rope_q_kv_win_, H + 1, T, 1, 256, 1, 1, refs, 6, c, sizeof(c));
}

void FullBoxKernels::kv_norm_rope_aq_write_win(const FbBuf& kv, const FbBuf& win_ring, const FbBuf& norm_w,
                                               const FbBuf& cos_tab, const FbBuf& sin_tab,
                                               int T, int head_dim, int rope_dim, int start_pos, int win_size, float eps,
                                               const FbBuf* pos_buf, size_t pos_off) {
  iree_hal_buffer_ref_t refs[7] = {
      kv.ref(),
      win_ring.valid() ? win_ring.ref() : dummy_buf_.ref(0, 4096),
      norm_w.ref(),
      cos_tab.ref(),
      sin_tab.ref(),
      (pos_buf && pos_buf->valid()) ? pos_buf->ref(pos_off, 4) : dummy_buf_.ref(0, 4096),
      bail_ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t hd, rd, sp, ws; float eps; } c{head_dim, rope_dim, start_pos, win_size, eps};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_kv_norm_rope_aq_win_, T, 1, 1, 256, 1, 1, refs, 7, &c, sizeof(c));
}

void FullBoxKernels::dspark_final_mhc_rmsnorm(const FbBuf& out_rms, const FbBuf& out_pre,
                                              const FbBuf& sub_f32, const FbBuf& res_bf16,
                                              const FbBuf& post, const FbBuf& comb, const FbBuf& pre_mix,
                                              const FbBuf& norm_w, int T, int D, float rms_eps) {
  iree_hal_buffer_ref_t refs[8] = {
      out_rms.ref(), out_pre.ref(), sub_f32.ref(), res_bf16.ref(),
      post.ref(), comb.ref(), pre_mix.ref(), norm_w.ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t D; float eps; } c{D, rms_eps};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_dspark_final_mhc_rms_, T, 1, 1, 256, 1, 1, refs, 8, &c, sizeof(c));
}

void FullBoxKernels::mhc_post(const FbBuf& out, const FbBuf& sub, const FbBuf& res,
                              const FbBuf& post, const FbBuf& comb, int T, int D) {
  iree_hal_buffer_ref_t refs[5] = { out.ref(), sub.ref(), res.ref(), post.ref(), comb.ref() };
  int32_t c[2] = {T, D};
  fb_->dispatch_gpu(k_mhc_post_, ((D >> 2) + 255) / 256, T, 1, 256, 1, 1, refs, 5, c, sizeof(c));
}

void FullBoxKernels::mhc_post_f32(const FbBuf& out, const FbBuf& sub_f32, const FbBuf& res,
                                  const FbBuf& post, const FbBuf& comb, int T, int D) {
  iree_hal_buffer_ref_t refs[6] = { out.ref(), sub_f32.ref(), res.ref(), post.ref(), comb.ref(), bail_ref() };
  int32_t c[2] = {T, D};
  fb_->dispatch_gpu(k_mhc_post_f32_, ((D >> 2) + 255) / 256, T, 1, 256, 1, 1, refs, 6, c, sizeof(c));
}

void FullBoxKernels::rmsnorm(const FbBuf& out, const FbBuf& x, const FbBuf& w, int T, int D, float eps) {
  #pragma pack(push, 1)
  struct { int32_t D; float eps; } c{D, eps};
  #pragma pack(pop)
  if (active_bail_buf_) {
    iree_hal_buffer_ref_t refs[4] = { out.ref(), x.ref(), w.ref(), bail_ref() };
    fb_->dispatch_gpu(k_rmsnorm_bail_, T, 1, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
    return;
  }
  iree_hal_buffer_ref_t refs[3] = { out.ref(), x.ref(), w.ref() };
  fb_->dispatch_gpu(k_rmsnorm_, T, 1, 1, 256, 1, 1, refs, 3, &c, sizeof(c));
}

void FullBoxKernels::rope_inplace(const FbBuf& x, const FbBuf& cos_tab, const FbBuf& sin_tab,
                                  int T, int H, int head_dim, int rope_dim, int start_pos, int pos_stride, bool inverse) {
  int total = T * H * (rope_dim >> 1);
  iree_hal_buffer_ref_t refs[3] = { x.ref(), cos_tab.ref(), sin_tab.ref() };
  #pragma pack(push, 1)
  struct { int32_t T, H, hd, rd, sp, ps; uint8_t inv; } c{T, H, head_dim, rope_dim, start_pos, pos_stride, inverse ? (uint8_t)1 : (uint8_t)0};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_rope_, (total + 255) / 256, 1, 1, 256, 1, 1, refs, 3, &c, sizeof(c));
}

void FullBoxKernels::swiglu_bf16(const FbBuf& mid, const FbBuf& gate, const FbBuf& up,
                                 int T, int N, float limit) {
  iree_hal_buffer_ref_t refs[4] = { mid.ref(), gate.ref(), up.ref(), dummy_buf_.ref(16384, 131072) };
  #pragma pack(push, 1)
  struct { int32_t T, N; float lim; } c{T, N, limit};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_swiglu_, (N + 255) / 256, T, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
}

void FullBoxKernels::f32_to_bf16(const FbBuf& dst, const FbBuf& src, size_t n) {
  iree_hal_buffer_ref_t refs[2] = { dst.ref(), src.ref() };
  uint64_t cn = n;
  fb_->dispatch_gpu(k_f32_to_bf16_, static_cast<uint32_t>((n + 255) / 256), 1, 1, 256, 1, 1, refs, 2, &cn, sizeof(cn));
}

void FullBoxKernels::router_topk(const FbBuf& topk_idx, const FbBuf& topk_w, const FbBuf& rank_idx,
                                 const FbBuf& logits, const FbBuf& bias,
                                 int T, int E, int K, int n_rank, float route_scale) {
  int eff_nr = rank_idx.valid() ? n_rank : 0;
  iree_hal_buffer_ref_t refs[5] = {
      topk_idx.ref(), topk_w.ref(), rank_idx.valid() ? rank_idx.ref() : dummy_buf_.ref(0, 4096),
      logits.ref(), bias.ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t E, K, nr; float rs; } c{E, K, eff_nr, route_scale};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_router_topk_, T, 1, 1, 32, 1, 1, refs, 5, &c, sizeof(c));
}

void FullBoxKernels::sparse_attn(const FbBuf& out, const FbBuf& q, const FbBuf& win_kv, int win_size, bool win_is_ring,
                                 const FbBuf* comp_kv, const FbBuf* comp_idxs, int n_comp_sel,
                                 const FbBuf& attn_sink, int T, int H, int D, int start_pos, float scale, int win_base_pos) {
  iree_hal_buffer_ref_t refs[6] = {
      out.ref(), q.ref(), win_kv.ref(),
      (comp_kv && comp_kv->valid()) ? comp_kv->ref() : dummy_buf_.ref(0, 4096),
      (comp_idxs && comp_idxs->valid()) ? comp_idxs->ref() : dummy_buf_.ref(0, 4096),
      attn_sink.ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t ws; uint8_t ring; int32_t wbp, ncs, H, D, sp; float sc; }
      c{win_size, win_is_ring ? (uint8_t)1 : (uint8_t)0, win_base_pos, n_comp_sel, H, D, start_pos, scale};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_sparse_attn_, H, T, 1, 128, 1, 1, refs, 6, &c, sizeof(c));
}

void FullBoxKernels::sparse_attn_rope_aq(const FbBuf& out, const FbBuf& q, const FbBuf& win_kv, int win_size, bool win_is_ring,
                                         const FbBuf* comp_kv, const FbBuf* comp_idxs, int n_comp_sel,
                                         const FbBuf& attn_sink, const FbBuf& cos_tab, const FbBuf& sin_tab,
                                         int T, int H, int D, int rope_dim, int start_pos, float scale, int win_base_pos,
                                         const FbBuf* pos_buf, size_t pos_off) {
  static const bool no_splitk = (std::getenv("DSV41_NO_SPLITK_ATTN") != nullptr);
  static const bool no_splitk_wmma = (std::getenv("DSV41_NO_SPLITK_WMMA") != nullptr);
  static const bool no_splitk_hk   = (std::getenv("DSV41_NO_SPLITK_HK") != nullptr);
  static const int splitk_s_env    = []() {
    const char* e = std::getenv("DSV41_SPLITK_S");
    return e ? std::atoi(e) : 0;
  }();
  // Wave 41 + 53A + Brief #7 §0.3: Decode Split-H×K (32H/WG × BKV=16 × S=16/8, 30.6 KiB LDS, bail-aware!)
  // Also fixes start_pos==-1 (indirect WarmSuperGraph40L & cmd_front_fused_) silently demoting pos=128..511 to scalar!
  const bool use_splitk_cond = (n_comp_sel >= 128) || (n_comp_sel < 0 && (start_pos >= 128 || start_pos < 0));
  if (!no_splitk && use_splitk_cond && T >= 1 && T <= 32 && H == 64 && D == 512 && splitk_buf_.valid()) {
    const size_t part_o_bytes = 32ULL * 64 * 8 * 512 * sizeof(float);
    const size_t part_ml_bytes = 32ULL * 64 * 8 * 2 * sizeof(float);
    iree_hal_buffer_ref_t prefs[10] = {
        splitk_buf_.ref(0, part_o_bytes),
        splitk_buf_.ref(part_o_bytes, part_ml_bytes),
        q.ref(), win_kv.ref(),
        (comp_kv && comp_kv->valid()) ? comp_kv->ref() : dummy_buf_.ref(0, 4096),
        (comp_idxs && comp_idxs->valid()) ? comp_idxs->ref() : dummy_buf_.ref(0, 4096),
        cos_tab.ref(), sin_tab.ref(),
        (pos_buf && pos_buf->valid()) ? pos_buf->ref(pos_off, 4) : dummy_buf_.ref(0, 4096),
        bail_ref(),
    };
    iree_hal_buffer_ref_t rrefs[8] = {
        out.ref(),
        splitk_buf_.ref(0, part_o_bytes),
        splitk_buf_.ref(part_o_bytes, part_ml_bytes),
        attn_sink.ref(), cos_tab.ref(), sin_tab.ref(),
        (pos_buf && pos_buf->valid()) ? pos_buf->ref(pos_off, 4) : dummy_buf_.ref(0, 4096),
        bail_ref(),
    };
    #pragma pack(push, 1)
    struct { int32_t H, D, rd, sp; } rc{H, D, rope_dim, start_pos};
    #pragma pack(pop)
    if (!no_splitk_wmma && !no_splitk_hk && T == 1) {
      int n_splits = (n_comp_sel >= 256 || (n_comp_sel < 0 && start_pos >= 512)) ? 16 : 8;
      if (splitk_s_env == 8) n_splits = 8;
      else if (splitk_s_env == 16) n_splits = 16;
      #pragma pack(push, 1)
      struct { int32_t ws, ring, wbp, ncs, H, D, rd, sp; float sc; int32_t ns; }
          pc{win_size, win_is_ring ? 1 : 0, win_base_pos, n_comp_sel, H, D, rope_dim, start_pos, scale, n_splits};
      #pragma pack(pop)
      fb_->dispatch_gpu(k_sparse_attn_splitk_wmma_hk_, T, 2, n_splits, 256, 1, 1, prefs, 10, &pc, sizeof(pc));
      fb_->dispatch_gpu((n_splits == 16) ? k_sparse_attn_splitk_red_s16_ : k_sparse_attn_splitk_red_s8_,
                        H, T, 1, 32, 1, 1, rrefs, 8, &rc, sizeof(rc));
      return;
    }
    if (!no_splitk_wmma) {
      const int n_splits = 8;
      #pragma pack(push, 1)
      struct { int32_t ws, ring, wbp, ncs, H, D, rd, sp; float sc; int32_t ns; }
          pc{win_size, win_is_ring ? 1 : 0, win_base_pos, n_comp_sel, H, D, rope_dim, start_pos, scale, n_splits};
      #pragma pack(pop)
      fb_->dispatch_gpu(k_sparse_attn_splitk_wmma_, T, n_splits, 1, 512, 1, 1, prefs, 9, &pc, sizeof(pc));
      fb_->dispatch_gpu(k_sparse_attn_splitk_red_s8_,
                        H, T, 1, 32, 1, 1, rrefs, 8, &rc, sizeof(rc));
      return;
    }
    #pragma pack(push, 1)
    struct { int32_t ws, ring, wbp, ncs, H, D, rd, sp; float sc; }
        pc{win_size, win_is_ring ? 1 : 0, win_base_pos, n_comp_sel, H, D, rope_dim, start_pos, scale};
    #pragma pack(pop)
    fb_->dispatch_gpu(k_sparse_attn_splitk_part_, H, T, 4, 32, 1, 1, prefs, 9, &pc, sizeof(pc));
    fb_->dispatch_gpu(k_sparse_attn_splitk_red_, H, T, 1, 32, 1, 1, rrefs, 7, &rc, sizeof(rc));
    return;
  }
  iree_hal_buffer_ref_t refs[10] = {
      out.ref(), q.ref(), win_kv.ref(),
      (comp_kv && comp_kv->valid()) ? comp_kv->ref() : dummy_buf_.ref(0, 4096),
      (comp_idxs && comp_idxs->valid()) ? comp_idxs->ref() : dummy_buf_.ref(0, 4096),
      attn_sink.ref(), cos_tab.ref(), sin_tab.ref(),
      (pos_buf && pos_buf->valid()) ? pos_buf->ref(pos_off, 4) : dummy_buf_.ref(0, 4096),
      bail_ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t ws, ring, wbp, ncs, H, D, rd, sp; float sc; }
      c{win_size, win_is_ring ? 1 : 0, win_base_pos, n_comp_sel, H, D, rope_dim, start_pos, scale};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_sparse_attn_rope_aq_, H, T, 1, 32, 1, 1, refs, 10, &c, sizeof(c));
}

void FullBoxKernels::sparse_attn_mqa_wmma(const FbBuf& out, size_t out_off, const FbBuf& q, size_t q_off,
                                          const FbBuf& win_kv, int win_size, bool win_is_ring,
                                          const FbBuf* comp_kv, const FbBuf* comp_idxs, size_t cidx_off, int n_comp_sel,
                                          const FbBuf& attn_sink, int T, int H, int D, int start_pos, float scale,
                                          int win_base_pos, int out_stride,
                                          const FbBuf* cos_tab, const FbBuf* sin_tab, int rope_dim, int q_stride) {
  iree_hal_buffer_ref_t refs[8] = {
      out.ref(out_off), q.ref(q_off), win_kv.ref(),
      (comp_kv && comp_kv->valid()) ? comp_kv->ref() : dummy_buf_.ref(0, 4096),
      (comp_idxs && comp_idxs->valid()) ? comp_idxs->ref(cidx_off) : dummy_buf_.ref(0, 4096),
      attn_sink.ref(),
      (cos_tab && cos_tab->valid()) ? cos_tab->ref() : dummy_buf_.ref(0, 4096),
      (sin_tab && sin_tab->valid()) ? sin_tab->ref() : dummy_buf_.ref(0, 4096),
  };
  #pragma pack(push, 1)
  struct { int32_t ws, ring, wbp, ncs, H, D, rd, sp; float sc; int32_t ostr, qstr; }
      c{win_size, win_is_ring ? 1 : 0, win_base_pos, n_comp_sel, H, D, rope_dim, start_pos, scale,
        out_stride ? out_stride : (H * D), q_stride ? q_stride : (H * D)};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_sparse_attn_wmma_, H / 64, T, 1, 512, 1, 1, refs, 8, &c, sizeof(c));
}

void FullBoxKernels::copy_window_hist(const FbBuf& dst_whist, const FbBuf& win_ring, const FbBuf& cur_kv, size_t kv_off,
                                      int hist_len, int M, int D, int win_base_pos, int win_size) {
  iree_hal_buffer_ref_t refs[3] = { dst_whist.ref(), win_ring.ref(), cur_kv.ref(kv_off) };
  int32_t c[5] = {hist_len, M, D, win_base_pos, win_size};
  const uint32_t gy = static_cast<uint32_t>(std::min(hist_len + M, 32768));
  fb_->dispatch_gpu(k_copy_win_hist_, (D + 255) / 256, gy, 1, 256, 1, 1, refs, 3, c, sizeof(c));
}

void FullBoxKernels::write_window_kv(const FbBuf& win_ring, const FbBuf& kv, size_t kv_off, int T, int D, int start_pos, int win_size) {
  iree_hal_buffer_ref_t refs[2] = { win_ring.ref(), kv.ref(kv_off) };
  int32_t c[4] = {T, D, start_pos, win_size};
  const uint32_t gy = static_cast<uint32_t>(std::min(T, 32768));
  fb_->dispatch_gpu(k_write_win_kv_, (D + 255) / 256, gy, 1, 256, 1, 1, refs, 2, c, sizeof(c));
}

void FullBoxKernels::gather_rows_bf16(const FbBuf& dst, const FbBuf& src, const FbBuf& idxs, size_t idxs_off, int n_rows, int D) {
  iree_hal_buffer_ref_t refs[3] = { dst.ref(), src.ref(), idxs.ref(idxs_off) };
  int32_t c[2] = {n_rows, D};
  const uint32_t gy = static_cast<uint32_t>(std::min(n_rows, 32768));
  fb_->dispatch_gpu(k_gather_rows_, ((D >> 3) + 255) / 256, gy, 1, 256, 1, 1, refs, 3, c, sizeof(c));
}

void FullBoxKernels::scatter_add_weighted_f32(const FbBuf& dst, const FbBuf& src, const FbBuf& idxs, size_t idxs_off,
                                              const FbBuf& wts, size_t wts_off, int n_rows, int D) {
  iree_hal_buffer_ref_t refs[4] = { dst.ref(), src.ref(), idxs.ref(idxs_off), wts.ref(wts_off) };
  int32_t c[2] = {n_rows, D};
  const uint32_t gy = static_cast<uint32_t>(std::min(n_rows, 32768));
  fb_->dispatch_gpu(k_scatter_add_, (D + 255) / 256, gy, 1, 256, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::build_head_6bit(const FbBuf& lo4, const FbBuf& hi2, const FbBuf& sc, const FbBuf& err,
                                     const FbBuf& head_w, int V, int D) {
  iree_hal_buffer_ref_t refs[5] = { lo4.ref(), hi2.ref(), sc.ref(), err.ref(), head_w.ref() };
  int32_t c[2] = {V, D};
  fb_->dispatch_gpu(k_build_h6_, (V + 7) / 8, 1, 1, 256, 1, 1, refs, 5, c, sizeof(c));
}

void FullBoxKernels::head_certified_argmax_multi(const FbBuf& out_ids, const FbBuf& bounds, const FbBuf& cands,
                                                 const FbBuf& cnt, const FbBuf& x, const FbBuf& head_w,
                                                 const FbBuf& hi4, const FbBuf& lo2, const FbBuf& sc, const FbBuf& err,
                                                 int T, int V, int D) {
  static const bool force_6bit = (std::getenv("DSV41_HEAD_6BIT") != nullptr);
  const int n_blks = (V + 7) / 8;

  if (!force_6bit && T <= 2) {
    // Wave 17C + 20D: 2-Stage Progressive Certified 4-Bit Head for T=1,2 (360 MiB vs 538 MiB);
    // T >= 3 uses 1-pass 6-bit screen to avoid T-way lo2 refine overhead (-0.45 ms/p on K=2/K=3!).
    const size_t off_est4   = (size_t)T * 256 * 4;
    const size_t off_upper4 = off_est4 + (size_t)T * V * 4;
    const size_t off_blmax  = off_upper4 + (size_t)T * V * 4;
    const size_t off_lmax4  = off_blmax + (size_t)T * n_blks * 4;
    const size_t off_plmax6 = off_lmax4 + (size_t)T * 4;
    const size_t off_cands6 = (size_t)T * 32768 * 4;
    const size_t off_cnt6   = (size_t)T * 4;

    fb_->fill_gpu_u32(cnt, 0, (size_t)T * 2 * 4, 0u);
    fb_->skip_next_barrier(); // cnt and bounds(0) are 100% independent!
    {
      iree_hal_buffer_ref_t refs[2] = { bounds.ref(0), x.ref() };
      int32_t c[2] = {T, D};
      fb_->dispatch_gpu(k_h6_prep_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
    }
    {
      iree_hal_buffer_ref_t refs[8] = {
          bounds.ref(off_est4), bounds.ref(off_upper4), bounds.ref(off_blmax),
          x.ref(), bounds.ref(0), hi4.ref(), sc.ref(), err.ref((size_t)V * 4),
      };
      if (T == 1) {
        iree_hal_buffer_ref_t brefs[9] = {
            refs[0], refs[1], refs[2], refs[3], refs[4], refs[5], refs[6], refs[7], bail_ref(),
        };
        int32_t c[2] = {V, D};
        fb_->dispatch_gpu(k_h4_screen_t1_, n_blks, 1, 1, 256, 1, 1, brefs, 9, c, sizeof(c));
      } else {
        int32_t c[3] = {T, V, D};
        fb_->dispatch_gpu(k_h4_screen_m_, n_blks, 1, 1, 256, 1, 1, refs, 8, c, sizeof(c));
      }
    }
    {
      iree_hal_buffer_ref_t refs[2] = { bounds.ref(off_lmax4), bounds.ref(off_blmax) };
      int32_t c[2] = {T, n_blks};
      fb_->dispatch_gpu(k_h6_red_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
    }
    {
      iree_hal_buffer_ref_t refs[4] = { cands.ref(0), cnt.ref(0), bounds.ref(off_upper4), bounds.ref(off_lmax4) };
      int32_t c[2] = {T, V};
      fb_->dispatch_gpu(k_h4_filt_m_, (V + 255) / 256, T, 1, 256, 1, 1, refs, 4, c, sizeof(c));
    }
    {
      iree_hal_buffer_ref_t refs[10] = {
          bounds.ref(off_upper4), bounds.ref(off_plmax6), bounds.ref(off_est4),
          cands.ref(0), cnt.ref(0), x.ref(), bounds.ref(0), lo2.ref(), sc.ref(), err.ref(0),
      };
      int32_t c[3] = {T, V, D};
      fb_->dispatch_gpu(k_h4_ref_part_, 32, T, 1, 256, 1, 1, refs, 10, c, sizeof(c));
    }
    {
      iree_hal_buffer_ref_t refs[6] = {
          cands.ref(off_cands6), cnt.ref(off_cnt6), bounds.ref(off_upper4),
          bounds.ref(off_plmax6), cands.ref(0), cnt.ref(0),
      };
      int32_t c[2] = {T, V};
      fb_->dispatch_gpu(k_h4_ref_filt_, T, 1, 1, 256, 1, 1, refs, 6, c, sizeof(c));
    }
    {
      const size_t off_pidx = off_upper4 + (size_t)T * 32 * 4;
      iree_hal_buffer_ref_t refs[6] = {
          bounds.ref(off_upper4), bounds.ref(off_pidx),
          cands.ref(off_cands6), cnt.ref(off_cnt6), x.ref(), head_w.ref(),
      };
      int32_t c[2] = {T, D};
      fb_->dispatch_gpu(k_h6_ver_part_, 32, T, 1, 256, 1, 1, refs, 6, c, sizeof(c));
      iree_hal_buffer_ref_t frefs[4] = { out_ids.ref(), bounds.ref(off_upper4), bounds.ref(off_pidx), bail_ref() };
      int32_t fc = T;
      fb_->dispatch_gpu(k_h6_ver_fin_, T, 1, 1, 32, 1, 1, frefs, 4, &fc, sizeof(fc));
    }
    return;
  }

  const size_t off_upper = (size_t)T * 256 * 4;
  const size_t off_blmax = off_upper + (size_t)T * V * 4;
  const size_t off_lmax  = off_blmax + (size_t)T * n_blks * 4;

  fb_->fill_gpu_u32(cnt, 0, (size_t)T * 4, 0u);
  fb_->skip_next_barrier(); // cnt and bounds(0) are 100% independent!
  {
    iree_hal_buffer_ref_t refs[2] = { bounds.ref(0), x.ref() };
    int32_t c[2] = {T, D};
    fb_->dispatch_gpu(k_h6_prep_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[8] = {
        bounds.ref(off_upper), bounds.ref(off_blmax), x.ref(), bounds.ref(0),
        hi4.ref(), lo2.ref(), sc.ref(), err.ref(),
    };
    int32_t c[3] = {T, V, D};
    fb_->dispatch_gpu(k_h6_screen_m_[0], n_blks, 1, 1, 256, 1, 1, refs, 8, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[2] = { bounds.ref(off_lmax), bounds.ref(off_blmax) };
    int32_t c[2] = {T, n_blks};
    fb_->dispatch_gpu(k_h6_red_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[4] = { cands.ref(), cnt.ref(), bounds.ref(off_upper), bounds.ref(off_lmax) };
    int32_t c[2] = {T, V};
    fb_->dispatch_gpu(k_h6_filt_m_, (V + 255) / 256, T, 1, 256, 1, 1, refs, 4, c, sizeof(c));
  }
  {
    const size_t off_pidx = off_upper + (size_t)T * 32 * 4;
    iree_hal_buffer_ref_t refs[6] = {
        bounds.ref(off_upper), bounds.ref(off_pidx),
        cands.ref(), cnt.ref(), x.ref(), head_w.ref(),
    };
    int32_t c[2] = {T, D};
    fb_->dispatch_gpu(k_h6_ver_part_, 32, T, 1, 256, 1, 1, refs, 6, c, sizeof(c));
    iree_hal_buffer_ref_t frefs[4] = { out_ids.ref(), bounds.ref(off_upper), bounds.ref(off_pidx), bail_ref() };
    int32_t fc = T;
    fb_->dispatch_gpu(k_h6_ver_fin_, T, 1, 1, 32, 1, 1, frefs, 4, &fc, sizeof(fc));
  }
}

void FullBoxKernels::head_certified_gumbel_multi(
    const FbBuf& out_ids, const FbBuf& bounds, const FbBuf& cands,
    const FbBuf& cnt, const FbBuf& x, const FbBuf& head_w,
    const FbBuf& hi4, const FbBuf& lo2, const FbBuf& sc, const FbBuf& err,
    int T, int V, int D, float inv_T,
    uint32_t seed_lo, uint32_t seed_hi, uint32_t pass_id) {
  const int n_blks = (V + 7) / 8;
  const size_t off_upper = (size_t)T * 256 * 4;
  const size_t off_blmax = off_upper + (size_t)T * V * 4;
  const size_t off_lmax  = off_blmax + (size_t)T * n_blks * 4;

  fb_->fill_gpu_u32(cnt, 0, (size_t)T * 4, 0u);
  fb_->skip_next_barrier();
  {
    iree_hal_buffer_ref_t refs[2] = { bounds.ref(0), x.ref() };
    int32_t c[2] = {T, D};
    fb_->dispatch_gpu(k_h6_prep_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[8] = {
        bounds.ref(off_upper), bounds.ref(off_blmax), x.ref(), bounds.ref(0),
        hi4.ref(), lo2.ref(), sc.ref(), err.ref(),
    };
    struct {
      int32_t T, V, D;
      float inv_T;
      uint32_t seed_lo, seed_hi, pass_id;
    } c{T, V, D, inv_T, seed_lo, seed_hi, pass_id};
    fb_->dispatch_gpu(k_h6_screen_gumbel_, n_blks, 1, 1, 256, 1, 1, refs, 8, &c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[2] = { bounds.ref(off_lmax), bounds.ref(off_blmax) };
    int32_t c[2] = {T, n_blks};
    fb_->dispatch_gpu(k_h6_red_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[4] = { cands.ref(), cnt.ref(), bounds.ref(off_upper), bounds.ref(off_lmax) };
    int32_t c[2] = {T, V};
    fb_->dispatch_gpu(k_h6_filt_m_, (V + 255) / 256, T, 1, 256, 1, 1, refs, 4, c, sizeof(c));
  }
  {
    const size_t off_pidx = off_upper + (size_t)T * 32 * 4;
    iree_hal_buffer_ref_t refs[6] = {
        bounds.ref(off_upper), bounds.ref(off_pidx),
        cands.ref(), cnt.ref(), x.ref(), head_w.ref(),
    };
    struct {
      int32_t T, D;
      float inv_T;
      uint32_t seed_lo, seed_hi, pass_id;
    } c{T, D, inv_T, seed_lo, seed_hi, pass_id};
    fb_->dispatch_gpu(k_h6_ver_gumbel_part_, 32, T, 1, 256, 1, 1, refs, 6, &c, sizeof(c));
    iree_hal_buffer_ref_t frefs[4] = { out_ids.ref(), bounds.ref(off_upper), bounds.ref(off_pidx), bail_ref() };
    int32_t fc = T;
    fb_->dispatch_gpu(k_h6_ver_fin_, T, 1, 1, 32, 1, 1, frefs, 4, &fc, sizeof(fc));
  }
}

void FullBoxKernels::head_screen_6bit_bounds_multi(
    const FbBuf& bounds, const FbBuf& x,
    const FbBuf& hi4, const FbBuf& lo2, const FbBuf& sc, const FbBuf& err,
    int T, int V, int D) {
  const int n_blks = (V + 7) / 8;
  const size_t off_upper = (size_t)T * 256 * 4;
  const size_t off_lower = off_upper + (size_t)T * V * 4;
  const size_t off_blmax = off_lower + (size_t)T * V * 4;
  const size_t off_lmax  = off_blmax + (size_t)T * n_blks * 4;
  {
    iree_hal_buffer_ref_t refs[2] = { bounds.ref(0), x.ref() };
    int32_t c[2] = {T, D};
    fb_->dispatch_gpu(k_h6_prep_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[9] = {
        bounds.ref(off_upper), bounds.ref(off_lower), bounds.ref(off_blmax),
        x.ref(), bounds.ref(0), hi4.ref(), lo2.ref(), sc.ref(), err.ref(),
    };
    int32_t c[3] = {T, V, D};
    fb_->dispatch_gpu(k_h6_screen_bounds_, n_blks, 1, 1, 256, 1, 1, refs, 9, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[2] = { bounds.ref(off_lmax), bounds.ref(off_blmax) };
    int32_t c[2] = {T, n_blks};
    fb_->dispatch_gpu(k_h6_red_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
}

void FullBoxKernels::head_eval_subset_bf16(
    const FbBuf& out_vals, const FbBuf& cands, const FbBuf& cnt,
    const FbBuf& x, const FbBuf& head_w, int T, int D, int max_n, int cand_stride) {
  if (max_n <= 0) return;
  iree_hal_buffer_ref_t refs[5] = { out_vals.ref(), cands.ref(), cnt.ref(), x.ref(), head_w.ref() };
  int32_t c[3] = {T, D, cand_stride};
  fb_->dispatch_gpu(k_h6_eval_subset_, (max_n + 7) / 8, T, 1, 256, 1, 1, refs, 5, c, sizeof(c));
}

void FullBoxKernels::zf12_gemv(
    const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
    const FbBuf& zf_data, const FbBuf& zf_pal, const FbBuf& zf_eoff, const FbBuf& zf_eent,
    int T, int N, int K, bool out_bf16) {
  int32_t c[2] = {N, K};
  const uint32_t bsz = (N <= 512) ? 64u : 256u;
  const uint32_t wpg = bsz >> 5;
  const size_t y_elem = out_bf16 ? 2ULL : 4ULL;
  // Wave 59B: Tile cleanly in chunks of 8 when T > 8 (fixes silent row truncation for Best-of-N B=9..16!)
  for (int off = 0; off < T; off += 8) {
    const int ch = std::min(8, T - off);
    iree_hal_buffer_ref_t refs[7] = {
        y.ref(y_off + static_cast<size_t>(off) * static_cast<size_t>(N) * y_elem),
        x.ref(x_off + static_cast<size_t>(off) * static_cast<size_t>(K) * 2ULL),
        zf_data.ref(), zf_pal.ref(), zf_eoff.ref(), zf_eent.ref(), bail_ref()
    };
    fb_->dispatch_gpu(k_zf12_mt_[ch - 1][out_bf16 ? 1 : 0], (N + wpg - 1) / wpg, 1, 1, bsz, 1, 1, refs, 7, c, sizeof(c));
  }
}

void FullBoxKernels::decompress_bf16_zf12(
    const FbBuf& out_bf16, const FbBuf& zf_data, const FbBuf& zf_pal,
    const FbBuf& zf_eoff, const FbBuf& zf_eent, int N, int K) {
  iree_hal_buffer_ref_t refs[5] = { out_bf16.ref(), zf_data.ref(), zf_pal.ref(), zf_eoff.ref(), zf_eent.ref() };
  int32_t c[2] = {N, K};
  fb_->dispatch_gpu(k_zf12_decomp_, (N + 7) / 8, 1, 1, 256, 1, 1, refs, 5, c, sizeof(c));
}

void FullBoxKernels::build_head_6bit_zf12(
    const FbBuf& lo4, const FbBuf& hi2, const FbBuf& sc, const FbBuf& err,
    const FbBuf& zf_data, const FbBuf& zf_pal, const FbBuf& zf_eoff, const FbBuf& zf_eent,
    int V, int D) {
  iree_hal_buffer_ref_t refs[8] = {
      lo4.ref(), hi2.ref(), sc.ref(), err.ref(),
      zf_data.ref(), zf_pal.ref(), zf_eoff.ref(), zf_eent.ref()
  };
  int32_t c[2] = {V, D};
  fb_->dispatch_gpu(k_build_h6_zf12_, (V + 7) / 8, 1, 1, 256, 1, 1, refs, 8, c, sizeof(c));
}

void FullBoxKernels::head_certified_argmax_zf12_multi(
    const FbBuf& out_ids, const FbBuf& bounds, const FbBuf& cands,
    const FbBuf& cnt, const FbBuf& x,
    const FbBuf& zf_data, const FbBuf& zf_pal, const FbBuf& zf_eoff, const FbBuf& zf_eent,
    const FbBuf& hi4, const FbBuf& lo2, const FbBuf& sc, const FbBuf& err,
    int T, int V, int D) {
  static const bool force_6bit = (std::getenv("DSV41_HEAD_6BIT") != nullptr);
  const int n_blks = (V + 7) / 8;

  if (!force_6bit && T <= 2) {
    const size_t off_est4   = (size_t)T * 256 * 4;
    const size_t off_upper4 = off_est4 + (size_t)T * V * 4;
    const size_t off_blmax  = off_upper4 + (size_t)T * V * 4;
    const size_t off_lmax4  = off_blmax + (size_t)T * n_blks * 4;
    const size_t off_plmax6 = off_lmax4 + (size_t)T * 4;
    const size_t off_cands6 = (size_t)T * 32768 * 4;
    const size_t off_cnt6   = (size_t)T * 4;

    fb_->fill_gpu_u32(cnt, 0, (size_t)T * 2 * 4, 0u);
    fb_->skip_next_barrier();
    {
      iree_hal_buffer_ref_t refs[2] = { bounds.ref(0), x.ref() };
      int32_t c[2] = {T, D};
      fb_->dispatch_gpu(k_h6_prep_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
    }
    {
      iree_hal_buffer_ref_t refs[8] = {
          bounds.ref(off_est4), bounds.ref(off_upper4), bounds.ref(off_blmax),
          x.ref(), bounds.ref(0), hi4.ref(), sc.ref(), err.ref((size_t)V * 4),
      };
      if (T == 1) {
        iree_hal_buffer_ref_t brefs[9] = {
            refs[0], refs[1], refs[2], refs[3], refs[4], refs[5], refs[6], refs[7], bail_ref(),
        };
        int32_t c[2] = {V, D};
        fb_->dispatch_gpu(k_h4_screen_t1_, n_blks, 1, 1, 256, 1, 1, brefs, 9, c, sizeof(c));
      } else {
        int32_t c[3] = {T, V, D};
        fb_->dispatch_gpu(k_h4_screen_m_, n_blks, 1, 1, 256, 1, 1, refs, 8, c, sizeof(c));
      }
    }
    {
      iree_hal_buffer_ref_t refs[2] = { bounds.ref(off_lmax4), bounds.ref(off_blmax) };
      int32_t c[2] = {T, n_blks};
      fb_->dispatch_gpu(k_h6_red_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
    }
    {
      iree_hal_buffer_ref_t refs[4] = { cands.ref(0), cnt.ref(0), bounds.ref(off_upper4), bounds.ref(off_lmax4) };
      int32_t c[2] = {T, V};
      fb_->dispatch_gpu(k_h4_filt_m_, (V + 255) / 256, T, 1, 256, 1, 1, refs, 4, c, sizeof(c));
    }
    {
      iree_hal_buffer_ref_t refs[10] = {
          bounds.ref(off_upper4), bounds.ref(off_plmax6), bounds.ref(off_est4),
          cands.ref(0), cnt.ref(0), x.ref(), bounds.ref(0), lo2.ref(), sc.ref(), err.ref(0),
      };
      int32_t c[3] = {T, V, D};
      fb_->dispatch_gpu(k_h4_ref_part_, 32, T, 1, 256, 1, 1, refs, 10, c, sizeof(c));
    }
    {
      iree_hal_buffer_ref_t refs[6] = {
          cands.ref(off_cands6), cnt.ref(off_cnt6), bounds.ref(off_upper4),
          bounds.ref(off_plmax6), cands.ref(0), cnt.ref(0),
      };
      int32_t c[2] = {T, V};
      fb_->dispatch_gpu(k_h4_ref_filt_, T, 1, 1, 256, 1, 1, refs, 6, c, sizeof(c));
    }
    {
      const size_t off_pidx = off_upper4 + (size_t)T * 32 * 4;
      iree_hal_buffer_ref_t refs[9] = {
          bounds.ref(off_upper4), bounds.ref(off_pidx),
          cands.ref(off_cands6), cnt.ref(off_cnt6), x.ref(),
          zf_data.ref(), zf_pal.ref(), zf_eoff.ref(), zf_eent.ref(),
      };
      int32_t c[2] = {T, D};
      fb_->dispatch_gpu(k_h6_ver_zf12_part_, 32, T, 1, 256, 1, 1, refs, 9, c, sizeof(c));
      iree_hal_buffer_ref_t frefs[4] = { out_ids.ref(), bounds.ref(off_upper4), bounds.ref(off_pidx), bail_ref() };
      int32_t fc = T;
      fb_->dispatch_gpu(k_h6_ver_fin_, T, 1, 1, 32, 1, 1, frefs, 4, &fc, sizeof(fc));
    }
    return;
  }

  const size_t off_upper = (size_t)T * 256 * 4;
  const size_t off_blmax = off_upper + (size_t)T * V * 4;
  const size_t off_lmax  = off_blmax + (size_t)T * n_blks * 4;

  fb_->fill_gpu_u32(cnt, 0, (size_t)T * 4, 0u);
  fb_->skip_next_barrier();
  {
    iree_hal_buffer_ref_t refs[2] = { bounds.ref(0), x.ref() };
    int32_t c[2] = {T, D};
    fb_->dispatch_gpu(k_h6_prep_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[8] = {
        bounds.ref(off_upper), bounds.ref(off_blmax), x.ref(), bounds.ref(0),
        hi4.ref(), lo2.ref(), sc.ref(), err.ref(),
    };
    int32_t c[3] = {T, V, D};
    fb_->dispatch_gpu(k_h6_screen_m_[0], n_blks, 1, 1, 256, 1, 1, refs, 8, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[2] = { bounds.ref(off_lmax), bounds.ref(off_blmax) };
    int32_t c[2] = {T, n_blks};
    fb_->dispatch_gpu(k_h6_red_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[4] = { cands.ref(), cnt.ref(), bounds.ref(off_upper), bounds.ref(off_lmax) };
    int32_t c[2] = {T, V};
    fb_->dispatch_gpu(k_h6_filt_m_, (V + 255) / 256, T, 1, 256, 1, 1, refs, 4, c, sizeof(c));
  }
  {
    const size_t off_pidx = off_upper + (size_t)T * 32 * 4;
    iree_hal_buffer_ref_t refs[9] = {
        bounds.ref(off_upper), bounds.ref(off_pidx),
        cands.ref(), cnt.ref(), x.ref(),
        zf_data.ref(), zf_pal.ref(), zf_eoff.ref(), zf_eent.ref(),
    };
    int32_t c[2] = {T, D};
    fb_->dispatch_gpu(k_h6_ver_zf12_part_, 32, T, 1, 256, 1, 1, refs, 9, c, sizeof(c));
    iree_hal_buffer_ref_t frefs[4] = { out_ids.ref(), bounds.ref(off_upper), bounds.ref(off_pidx), bail_ref() };
    int32_t fc = T;
    fb_->dispatch_gpu(k_h6_ver_fin_, T, 1, 1, 32, 1, 1, frefs, 4, &fc, sizeof(fc));
  }
}

void FullBoxKernels::head_certified_gumbel_zf12_multi(
    const FbBuf& out_ids, const FbBuf& bounds, const FbBuf& cands,
    const FbBuf& cnt, const FbBuf& x,
    const FbBuf& zf_data, const FbBuf& zf_pal, const FbBuf& zf_eoff, const FbBuf& zf_eent,
    const FbBuf& hi4, const FbBuf& lo2, const FbBuf& sc, const FbBuf& err,
    int T, int V, int D, float inv_T,
    uint32_t seed_lo, uint32_t seed_hi, uint32_t pass_id) {
  const int n_blks = (V + 7) / 8;
  const size_t off_upper = (size_t)T * 256 * 4;
  const size_t off_blmax = off_upper + (size_t)T * V * 4;
  const size_t off_lmax  = off_blmax + (size_t)T * n_blks * 4;

  fb_->fill_gpu_u32(cnt, 0, (size_t)T * 4, 0u);
  fb_->skip_next_barrier();
  {
    iree_hal_buffer_ref_t refs[2] = { bounds.ref(0), x.ref() };
    int32_t c[2] = {T, D};
    fb_->dispatch_gpu(k_h6_prep_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[8] = {
        bounds.ref(off_upper), bounds.ref(off_blmax), x.ref(), bounds.ref(0),
        hi4.ref(), lo2.ref(), sc.ref(), err.ref(),
    };
    struct {
      int32_t T, V, D;
      float inv_T;
      uint32_t seed_lo, seed_hi, pass_id;
    } c{T, V, D, inv_T, seed_lo, seed_hi, pass_id};
    fb_->dispatch_gpu(k_h6_screen_gumbel_, n_blks, 1, 1, 256, 1, 1, refs, 8, &c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[2] = { bounds.ref(off_lmax), bounds.ref(off_blmax) };
    int32_t c[2] = {T, n_blks};
    fb_->dispatch_gpu(k_h6_red_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[4] = { cands.ref(), cnt.ref(), bounds.ref(off_upper), bounds.ref(off_lmax) };
    int32_t c[2] = {T, V};
    fb_->dispatch_gpu(k_h6_filt_m_, (V + 255) / 256, T, 1, 256, 1, 1, refs, 4, c, sizeof(c));
  }
  {
    const size_t off_pidx = off_upper + (size_t)T * 32 * 4;
    iree_hal_buffer_ref_t refs[9] = {
        bounds.ref(off_upper), bounds.ref(off_pidx),
        cands.ref(), cnt.ref(), x.ref(),
        zf_data.ref(), zf_pal.ref(), zf_eoff.ref(), zf_eent.ref(),
    };
    struct {
      int32_t T, D;
      float inv_T;
      uint32_t seed_lo, seed_hi, pass_id;
    } c{T, D, inv_T, seed_lo, seed_hi, pass_id};
    fb_->dispatch_gpu(k_h6_ver_gumbel_zf12_part_, 32, T, 1, 256, 1, 1, refs, 9, &c, sizeof(c));
    iree_hal_buffer_ref_t frefs[4] = { out_ids.ref(), bounds.ref(off_upper), bounds.ref(off_pidx), bail_ref() };
    int32_t fc = T;
    fb_->dispatch_gpu(k_h6_ver_fin_, T, 1, 1, 32, 1, 1, frefs, 4, &fc, sizeof(fc));
  }
}

void FullBoxKernels::head_eval_subset_zf12(
    const FbBuf& out_vals, const FbBuf& cands, const FbBuf& cnt,
    const FbBuf& x,
    const FbBuf& zf_data, const FbBuf& zf_pal, const FbBuf& zf_eoff, const FbBuf& zf_eent,
    int T, int D, int max_n, int cand_stride) {
  if (max_n <= 0) return;
  iree_hal_buffer_ref_t refs[8] = {
      out_vals.ref(), cands.ref(), cnt.ref(), x.ref(),
      zf_data.ref(), zf_pal.ref(), zf_eoff.ref(), zf_eent.ref()
  };
  int32_t c[3] = {T, D, cand_stride};
  fb_->dispatch_gpu(k_h6_eval_subset_zf12_, (max_n + 7) / 8, T, 1, 256, 1, 1, refs, 8, c, sizeof(c));
}

void FullBoxKernels::fp8_huff8_gemv(
    const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
    const FbBuf& sm4, const FbBuf& stream, const FbBuf& toff, const FbBuf& lut,
    const FbBuf& w_scale, int T, int N, int K,
    int lanes_per_row, int rows_per_tile, int phase_mode, bool out_bf16) {
  iree_hal_buffer_ref_t refs[8] = {
      y.ref(y_off), x.ref(x_off), sm4.ref(), stream.ref(), toff.ref(), lut.ref(), w_scale.ref(), bail_ref()
  };
  const int ti = std::max(1, std::min(8, T)) - 1;
  const int n_tiles = N / rows_per_tile;
  if (lanes_per_row == 8 || lanes_per_row == 16) {
    int32_t c[3] = {N, K, rows_per_tile};
    fb_->dispatch_gpu(k_fp8_h8_hw16_[ti][out_bf16 ? 1 : 0], (n_tiles + 7) / 8, 1, 1, 256, 1, 1, refs, 8, c, sizeof(c));
  } else {
    int32_t c[4] = {N, K, rows_per_tile, phase_mode};
    fb_->dispatch_gpu(k_fp8_h8_32l_[ti][out_bf16 ? 1 : 0], (n_tiles + 7) / 8, 1, 1, 256, 1, 1, refs, 8, c, sizeof(c));
  }
}

void FullBoxKernels::fp8_huff8_k2304_prolaq_t1(
    const FbBuf& y, const FbBuf& x,
    const FbBuf& sm4, const FbBuf& stream, const FbBuf& toff, const FbBuf& lut,
    const FbBuf& w_scale, int N, int rows_per_tile) {
  iree_hal_buffer_ref_t refs[8] = {
      y.ref(), x.ref(), sm4.ref(), stream.ref(), toff.ref(), lut.ref(), w_scale.ref(), bail_ref()
  };
  const int n_tiles = N / rows_per_tile;
  int32_t c[3] = {N, 2304, rows_per_tile};
  fb_->dispatch_gpu(k_fp8_h8_k2304_prolaq_, (n_tiles + 7) / 8, 1, 1, 256, 1, 1, refs, 8, c, sizeof(c));
}

void FullBoxKernels::fp8_huff8_grouped_wo_a_aq(
    const FbBuf& y, const FbBuf& o,
    const FbBuf& sm4, const FbBuf& stream, const FbBuf& toff, const FbBuf& lut,
    const FbBuf& w_scale, int T, int groups, int out_per_group, int in_per_group) {
  iree_hal_buffer_ref_t refs[8] = {
      y.ref(), o.ref(), sm4.ref(), stream.ref(), toff.ref(), lut.ref(), w_scale.ref(), bail_ref()
  };
  const int ti = std::max(1, std::min(8, T)) - 1;
  int32_t c[3] = {groups, out_per_group, in_per_group};
  fb_->dispatch_gpu(k_fp8_h8_woa_aq_[ti], (out_per_group + 31) / 32, groups, 1, 256, 1, 1, refs, 8, c, sizeof(c));
}

void FullBoxKernels::fp8_huff8_dual_asym_gemv(
    const FbBuf& y0, const FbBuf& y1, const FbBuf& x,
    const FbBuf& sm4_0, const FbBuf& str_0, const FbBuf& toff_0, const FbBuf& lut_0, const FbBuf& sc_0,
    const FbBuf& sm4_1, const FbBuf& str_1, const FbBuf& toff_1, const FbBuf& lut_1, const FbBuf& sc_1,
    int T, int N0, int N1, int K) {
  iree_hal_buffer_ref_t refs[14] = {
      y0.ref(), y1.ref(), x.ref(),
      sm4_0.ref(), str_0.ref(), toff_0.ref(), lut_0.ref(), sc_0.ref(),
      sm4_1.ref(), str_1.ref(), toff_1.ref(), lut_1.ref(), sc_1.ref(),
      bail_ref()
  };
  const int ti = std::max(1, std::min(8, T)) - 1;
  int32_t c[3] = {N0, N1, K};
  fb_->dispatch_gpu(k_fp8_h8_dual_asym_[ti], (N0 + N1 + 7) / 8, 1, 1, 256, 1, 1, refs, 14, c, sizeof(c));
}

void FullBoxKernels::fp8_huff8_dual_swiglu_noaq_t1(
    const FbBuf& mid, const FbBuf& x,
    const FbBuf& sm4_1, const FbBuf& str_1, const FbBuf& toff_1, const FbBuf& lut_1, const FbBuf& sc_1,
    const FbBuf& sm4_3, const FbBuf& str_3, const FbBuf& toff_3, const FbBuf& lut_3, const FbBuf& sc_3,
    int N, int K, float limit) {
  iree_hal_buffer_ref_t refs[13] = {
      mid.ref(), x.ref(),
      sm4_1.ref(), str_1.ref(), toff_1.ref(), lut_1.ref(), sc_1.ref(),
      sm4_3.ref(), str_3.ref(), toff_3.ref(), lut_3.ref(), sc_3.ref(),
      bail_ref()
  };
  struct { int32_t N, K; float lim; } c{N, K, limit};
  fb_->dispatch_gpu(k_fp8_h8_swi_noaq_1_, (N + 3) / 4, 1, 1, 128, 1, 1, refs, 13, &c, sizeof(c));
}

void FullBoxKernels::fp8_huff8_dual_swiglu_aq(
    const FbBuf& mid, const FbBuf& x,
    const FbBuf& sm4_1, const FbBuf& str_1, const FbBuf& toff_1, const FbBuf& lut_1, const FbBuf& sc_1,
    const FbBuf& sm4_3, const FbBuf& str_3, const FbBuf& toff_3, const FbBuf& lut_3, const FbBuf& sc_3,
    int T, int N, int K, float limit) {
  iree_hal_buffer_ref_t refs[13] = {
      mid.ref(), x.ref(),
      sm4_1.ref(), str_1.ref(), toff_1.ref(), lut_1.ref(), sc_1.ref(),
      sm4_3.ref(), str_3.ref(), toff_3.ref(), lut_3.ref(), sc_3.ref(),
      bail_ref()
  };
  const int ti = std::max(1, std::min(8, T)) - 1;
  struct { int32_t N, K; float lim; } c{N, K, limit};
  fb_->dispatch_gpu(k_fp8_h8_swi_aq_[ti], (N + 31) / 32, 1, 1, 256, 1, 1, refs, 13, &c, sizeof(c));
}

void FullBoxKernels::decompress_fp8_huff8_u16b(
    const FbBuf& out_raw, size_t out_off,
    const FbBuf& sm4, const FbBuf& stream, const FbBuf& toff, const FbBuf& lut,
    int N, int K, int lanes_per_row, int rows_per_tile, int phase_mode) {
  iree_hal_buffer_ref_t refs[5] = { out_raw.ref(out_off), sm4.ref(), stream.ref(), toff.ref(), lut.ref() };
  int32_t c[5] = {N, K, lanes_per_row, rows_per_tile, phase_mode};
  const int n_tiles = N / rows_per_tile;
  fb_->dispatch_gpu(k_fp8_h8_decomp_, (n_tiles + 7) / 8, 1, 1, 256, 1, 1, refs, 5, c, sizeof(c));
}

void FullBoxKernels::head_logits_4bit_multi(const FbBuf& out_logits, const FbBuf& xstats, const FbBuf& x,
                                            const FbBuf& hi4, const FbBuf& sc, int T, int V, int D) {
  const int n_blks = (V + 7) / 8;
  {
    iree_hal_buffer_ref_t refs[2] = { xstats.ref(0), x.ref() };
    int32_t c[2] = {T, D};
    fb_->dispatch_gpu(k_h6_prep_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[5] = { out_logits.ref(), x.ref(), xstats.ref(0), hi4.ref(), sc.ref() };
    if (T >= 1 && T <= 5) {
      int32_t c[2] = {V, D};
      fb_->dispatch_gpu(k_h4_logits_t_[T - 1], n_blks, 1, 1, 256, 1, 1, refs, 5, c, sizeof(c));
    } else {
      int32_t c[3] = {T, V, D};
      fb_->dispatch_gpu(k_h4_logits_m_, n_blks, 1, 1, 256, 1, 1, refs, 5, c, sizeof(c));
    }
  }
}

void FullBoxKernels::head_logits_4bit_frspec_multi(const FbBuf& out_logits, const FbBuf& xstats, const FbBuf& x,
                                                   const FbBuf& hi4, const FbBuf& sc, const FbBuf& dyn_ids,
                                                   int T, int V_hot, int V_eff, int D) {
  const int n_blks = (V_eff + 7) / 8;
  {
    iree_hal_buffer_ref_t refs[2] = { xstats.ref(0), x.ref() };
    int32_t c[2] = {T, D};
    fb_->dispatch_gpu(k_h6_prep_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[6] = {
        out_logits.ref(), x.ref(), xstats.ref(0), hi4.ref(), sc.ref(), dyn_ids.ref(),
    };
    int32_t c[3] = {V_hot, V_eff, D};
    int tidx = (T < 1) ? 0 : ((T > 5) ? 4 : (T - 1));
    fb_->dispatch_gpu(k_h4_logits_frspec_t_[tidx], n_blks, 1, 1, 256, 1, 1, refs, 6, c, sizeof(c));
  }
}

void FullBoxKernels::head_logits_6bit_multi(const FbBuf& out_logits, const FbBuf& xstats, const FbBuf& x,
                                            const FbBuf& lo4, const FbBuf& hi2, const FbBuf& sc, int T, int V, int D) {
  const int n_blks = (V + 7) / 8;
  {
    iree_hal_buffer_ref_t refs[2] = { xstats.ref(0), x.ref() };
    int32_t c[2] = {T, D};
    fb_->dispatch_gpu(k_h6_prep_m_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
  }
  {
    iree_hal_buffer_ref_t refs[8] = {
        out_logits.ref(), dummy_buf_.ref(0, 4096), x.ref(), xstats.ref(0),
        lo4.ref(), hi2.ref(), sc.ref(), dummy_buf_.ref(0, 4096),
    };
    int32_t c[3] = {T, V, D};
    fb_->dispatch_gpu(k_h6_screen_m_[1], n_blks, 1, 1, 256, 1, 1, refs, 8, c, sizeof(c));
  }
}

void FullBoxKernels::fp4_act_quant_inplace(const FbBuf& x, int rows, int D, int block_size, bool e4m3_scale) {
  int total_blocks = rows * (D / block_size);
  iree_hal_buffer_ref_t refs[1] = { x.ref() };
  if (block_size == 32 && !e4m3_scale) {
    int32_t tb = total_blocks;
    fb_->dispatch_gpu(k_fp4_aq_32_, (total_blocks + 7) / 8, 1, 1, 256, 1, 1, refs, 1, &tb, sizeof(tb));
    return;
  }
  #pragma pack(push, 1)
  struct { int32_t tb, bs; uint8_t e4; } c{total_blocks, block_size, e4m3_scale ? (uint8_t)1 : (uint8_t)0};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_fp4_aq_, (total_blocks + 255) / 256, 1, 1, 256, 1, 1, refs, 1, &c, sizeof(c));
}

void FullBoxKernels::pack_nvfp4_kv(const FbBuf& dst_kv, size_t dst_off, const FbBuf& src_bf16, int lat_count, int D,
                                   const FbBuf* cos_tab, int start_pos, int pos_stride) {
  if (lat_count <= 0) return;
  const bool do_rope = (cos_tab && cos_tab->valid() && pos_stride > 0);
  iree_hal_buffer_ref_t refs[3] = {
      dst_kv.ref(dst_off), src_bf16.ref(), do_rope ? cos_tab->ref() : dummy_buf_.ref(0, 256)
  };
  int32_t c[4] = {lat_count, D, start_pos, do_rope ? pos_stride : 0};
  fb_->dispatch_gpu(k_pack_nvfp4_kv_, lat_count, 1, 1, 32, 1, 1, refs, 3, c, sizeof(c));
}

void FullBoxKernels::pack_idx_k_fp4(const FbBuf& dst_idx_k, size_t dst_off, const FbBuf& src_bf16, int count) {
  if (count <= 0) return;
  iree_hal_buffer_ref_t refs[2] = { dst_idx_k.ref(dst_off), src_bf16.ref() };
  int32_t c = count;
  fb_->dispatch_gpu(k_pack_idx_k_fp4_, (count + 1) / 2, 1, 1, 256, 1, 1, refs, 2, &c, sizeof(c));
}

void FullBoxKernels::idx_k_norm_rope_pack_fp4(const FbBuf& dst_idx_k, size_t dst_off, const FbBuf& src_bf16,
                                              const FbBuf& norm_w, const FbBuf& cos_tab,
                                              int count, int start_pos, int pos_stride, float eps) {
  if (count <= 0) return;
  iree_hal_buffer_ref_t refs[4] = { dst_idx_k.ref(dst_off), src_bf16.ref(), norm_w.ref(), cos_tab.ref() };
  struct { int32_t count, start_pos, pos_stride; float eps; } c{count, start_pos, pos_stride, eps};
  fb_->dispatch_gpu(k_idx_k_norm_rope_pack_fp4_, count, 1, 1, 128, 1, 1, refs, 4, &c, sizeof(c));
}

void FullBoxKernels::compressor_pool2(const FbBuf& out, size_t out_off, const FbBuf& kv0, size_t kv0_off,
                                      const FbBuf& kv1, size_t kv1_off, const FbBuf& sc0, size_t sc0_off,
                                      const FbBuf& sc1, size_t sc1_off, const FbBuf& norm_w, int n_groups, int D, float eps) {
  iree_hal_buffer_ref_t refs[6] = {
      out.ref(out_off), kv0.ref(kv0_off), kv1.ref(kv1_off), sc0.ref(sc0_off), sc1.ref(sc1_off), norm_w.ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t D; float eps; } c{D, eps};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_comp_pool2_, n_groups, 1, 1, 256, 1, 1, refs, 6, &c, sizeof(c));
}

void FullBoxKernels::compressor_pool2_batch(const FbBuf& out, size_t out_off,
                                            const FbBuf& kv, size_t kv_off, const FbBuf& sc, size_t sc_off,
                                            const FbBuf& carry_kv, const FbBuf& carry_sc, const FbBuf& norm_w,
                                            int n_pairs, bool has_carry, int D, float eps) {
  if (n_pairs <= 0) return;
  iree_hal_buffer_ref_t refs[6] = {
      out.ref(out_off), kv.ref(kv_off), sc.ref(sc_off),
      carry_kv.ref(), carry_sc.ref(), norm_w.ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t hc, D; float eps; } c{has_carry ? 1 : 0, D, eps};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_comp_pool2_batch_, n_pairs, 1, 1, 256, 1, 1, refs, 6, &c, sizeof(c));
}

void FullBoxKernels::hc_mean_strided(const FbBuf& out, size_t out_off, const FbBuf& h, size_t h_off,
                                     int T, int D, int ti_slot) {
  iree_hal_buffer_ref_t refs[3] = { out.ref(out_off), h.ref(h_off), bail_ref() };
  int32_t c[3] = {T, D, ti_slot};
  fb_->dispatch_gpu(k_hc_mean_strided_, (D + 255) / 256, T, 1, 256, 1, 1, refs, 3, c, sizeof(c));
}

void FullBoxKernels::indexer_scores(const FbBuf& scores, const FbBuf& q_idx, const FbBuf& k_cache,
                                    const FbBuf& weights, const FbBuf* cand_mask,
                                    int T, int comp_len, int start_pos, int cr, size_t cmask_off) {
  if (comp_len <= 0) return;
  static const bool no_idx_wmma = (std::getenv("DSV41_NO_IDX_WMMA") != nullptr);
  const bool has_cm = (cand_mask && cand_mask->valid());
  iree_hal_buffer_ref_t refs[5] = {
      scores.ref(), q_idx.ref(), k_cache.ref(), weights.ref(),
      has_cm ? cand_mask->ref(cmask_off) : dummy_buf_.ref(147456, 114688),
  };
  const int nt_step = (T >= 32) ? 32 : ((T >= 8) ? 8 : 4);
  int32_t c[5] = {T, comp_len, start_pos, has_cm ? cr : -cr, nt_step};
  if (!no_idx_wmma && comp_len >= 64 && (T >= 4 || comp_len >= 512)) {
    // Wave 24B + 27A + 52 (W4-L5 §1.3): Hardware BF16 WMMA coalesced indexer scoring (nt_step=32 prefill -> 8x less K DRAM!)
    fb_->dispatch_gpu(k_idx_scores_wmma_, (comp_len + 63) / 64, (T + nt_step - 1) / nt_step, 1, 256, 1, 1, refs, 5, c, sizeof(c));
    return;
  }
  int32_t c_old[4] = {T, comp_len, start_pos, has_cm ? cr : -cr};
  fb_->dispatch_gpu(k_idx_scores_, (comp_len + 255) / 256, (T + 2) / 3, 1, 256, 1, 1, refs, 5, c_old, sizeof(c_old));
}

void FullBoxKernels::indexer_topk(const FbBuf& topk_idxs, const FbBuf& scores, int T, int comp_len, int K,
                                  size_t out_off, int start_pos, int cr) {
  iree_hal_buffer_ref_t refs[2] = { topk_idxs.ref(out_off), scores.ref() };
  if (cr > 0) {
    int32_t c[4] = {comp_len, K, start_pos, cr};
    fb_->dispatch_gpu(k_idx_topk_causal_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
    return;
  }
  int32_t c[2] = {comp_len, K};
  fb_->dispatch_gpu(k_idx_topk_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
}

void FullBoxKernels::select_candidate_blocks(const FbBuf& cand_mask, const FbBuf& scores,
                                             int T, int comp_len, int start_pos, int cr, int topk_blocks, int block_size,
                                             size_t cmask_off) {
  iree_hal_buffer_ref_t refs[2] = { cand_mask.ref(cmask_off), scores.ref() };
  int32_t c[5] = {comp_len, start_pos, cr, topk_blocks, block_size};
  fb_->dispatch_gpu(k_cand_blks_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
}

void FullBoxKernels::build_idx_bmw(const FbBuf& dst_bmw, const FbBuf& idx_k, int blk0, int n_touched_blks, int total_slots) {
  if (n_touched_blks <= 0 || total_slots <= 0) return;
  iree_hal_buffer_ref_t refs[2] = { dst_bmw.ref(), idx_k.ref() };
  int32_t c[2] = {blk0, total_slots};
  fb_->dispatch_gpu(k_build_idx_bmw_, n_touched_blks, 1, 1, 128, 1, 1, refs, 2, c, sizeof(c));
}

void FullBoxKernels::indexer_bmw_ub_wmma(const FbBuf& ub_out, const FbBuf& q_idx, const FbBuf& bmw, const FbBuf& weights,
                                         int T, int comp_len, int n_blks, int start_pos, int cr) {
  if (n_blks <= 0 || T <= 0) return;
  const int nt_step = (T >= 32) ? 32 : ((T >= 8) ? 8 : 4);
  iree_hal_buffer_ref_t refs[4] = { ub_out.ref(), q_idx.ref(), bmw.ref(), weights.ref() };
  int32_t c[6] = {T, comp_len, n_blks, start_pos, cr, nt_step};
  fb_->dispatch_gpu(k_idx_bmw_ub_wmma_, (n_blks + 31) / 32, (T + nt_step - 1) / nt_step, 1, 128, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::bmw_make_seed_mask(const FbBuf& seed_mask, const FbBuf& ub, int T, int n_blks, int cb_stride,
                                        int start_pos, int cr, int n_seed_top, int n_seed_rec) {
  if (T <= 0 || n_blks <= 0) return;
  iree_hal_buffer_ref_t refs[2] = { seed_mask.ref(), ub.ref() };
  int32_t c[6] = {n_blks, cb_stride, start_pos, cr, n_seed_top, n_seed_rec};
  fb_->dispatch_gpu(k_bmw_seed_mask_, T, 1, 1, 256, 1, 1, refs, 2, c, sizeof(c));
}

void FullBoxKernels::bmw_make_surv_mask(const FbBuf& surv_mask, const FbBuf& seed_mask, const FbBuf& scores, const FbBuf& ub,
                                        int T, int comp_len, int n_blks, int cb_stride, int start_pos, int cr,
                                        int target_k, int is_blk8) {
  if (T <= 0 || n_blks <= 0) return;
  iree_hal_buffer_ref_t refs[4] = { surv_mask.ref(), seed_mask.ref(), scores.ref(), ub.ref() };
  int32_t c[8] = {comp_len, n_blks, cb_stride, start_pos, cr, target_k, is_blk8, 0};
  fb_->dispatch_gpu(k_bmw_surv_mask_, T, 1, 1, 256, 1, 1, refs, 4, c, 7 * sizeof(int32_t));
}

void FullBoxKernels::engram_gate(const FbBuf& x, const FbBuf& kv, const FbBuf& xk_w, int T, int D, float eps) {
  #pragma pack(push, 1)
  struct { int32_t D; float eps; } c{D, eps};
  #pragma pack(pop)
  if (active_bail_buf_) {
    iree_hal_buffer_ref_t refs[4] = { x.ref(), kv.ref(), xk_w.ref(), bail_ref() };
    fb_->dispatch_gpu(k_engram_gate_bail_, 4, T, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
    return;
  }
  iree_hal_buffer_ref_t refs[3] = { x.ref(), kv.ref(), xk_w.ref() };
  fb_->dispatch_gpu(k_engram_gate_, 4, T, 1, 256, 1, 1, refs, 3, &c, sizeof(c));
}

void FullBoxKernels::router_topk_and_build_desc_t1(
    const FbBuf& desc, size_t desc_off,
    const FbBuf& topk_idx, const FbBuf& topk_w, const FbBuf& rank_idx,
    const FbBuf& pass_eids, const FbBuf& pass_credits,
    const FbBuf& bail_gpu, const FbBuf& bail_host, const FbBuf& cache_meta,
    const FbBuf& logits, const FbBuf& bias,
    int layer, int E, float route_scale) {
  iree_hal_buffer_ref_t refs[11] = {
      desc.ref(desc_off), topk_idx.ref(), topk_w.ref(), rank_idx.ref(),
      pass_eids.ref(), pass_credits.ref(), bail_gpu.ref(0, 64), bail_host.ref(0, 64),
      cache_meta.ref(), logits.ref(), bias.valid() ? bias.ref() : dummy_buf_.ref(0, 4096),
  };
  #pragma pack(push, 1)
  struct { int32_t layer, E; float rs; } c{layer, E, route_scale};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_router_topk_build_desc_t1_, 1, 1, 1, 32, 1, 1, refs, 11, &c, sizeof(c));
}

void FullBoxKernels::comp_cr2_step_indirect(
    const FbBuf& comp_lat, const FbBuf& kv_state, const FbBuf& sc_state,
    const FbBuf& cur_kv, const FbBuf& cur_sc, const FbBuf& norm_w,
    const FbBuf& pos_buf, int D, float eps) {
  iree_hal_buffer_ref_t refs[8] = {
      comp_lat.ref(), kv_state.ref(), sc_state.ref(),
      cur_kv.ref(), cur_sc.ref(), norm_w.ref(), pos_buf.ref(0, 4), bail_ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t D; float eps; } c{D, eps};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_comp_cr2_step_ind_, 1, 1, 1, 256, 1, 1, refs, 8, &c, sizeof(c));
}

void FullBoxKernels::comp_write_kv_idx_indirect(
    const FbBuf& dst_comp_kv, const FbBuf& dst_idx_k,
    const FbBuf& comp_lat, const FbBuf& idx_k_tmp, const FbBuf& idx_k_norm,
    const FbBuf& cos_tab, const FbBuf& sin_tab, const FbBuf& pos_buf,
    int cr, int HD, int ID, int rope_dim, float eps) {
  iree_hal_buffer_ref_t refs[9] = {
      dst_comp_kv.ref(), dst_idx_k.ref(), comp_lat.ref(), idx_k_tmp.ref(),
      idx_k_norm.ref(), cos_tab.ref(), sin_tab.ref(), pos_buf.ref(0, 4), bail_ref(),
  };
  #pragma pack(push, 1)
  struct { int32_t cr, HD, ID, rd; float eps; } c{cr, HD, ID, rope_dim, eps};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_comp_write_kv_idx_ind_, 2, 1, 1, 256, 1, 1, refs, 9, &c, sizeof(c));
}

void FullBoxKernels::vit_bias_act_bf16(const FbBuf& dst, const FbBuf* src, const FbBuf* bias,
                                       int M, int N, int mode) {
  iree_hal_buffer_ref_t refs[3] = {
      dst.ref(),
      (src && src->valid()) ? src->ref() : dummy_buf_.ref(0, 4096),
      (bias && bias->valid()) ? bias->ref() : dummy_buf_.ref(0, 4096),
  };
  int32_t c[3] = {M, N, mode};
  fb_->dispatch_gpu(k_vit_bias_act_, (N + 255) / 256, M, 1, 256, 1, 1, refs, 3, c, sizeof(c));
}

void FullBoxKernels::vit_rope_2d_bf16(const FbBuf& qkv, const FbBuf& cos_tab, const FbBuf& sin_tab, int N) {
  iree_hal_buffer_ref_t refs[3] = { qkv.ref(), cos_tab.ref(), sin_tab.ref() };
  int32_t c = N;
  fb_->dispatch_gpu(k_vit_rope_2d_, 16, (N + 7) / 8, 2, 256, 1, 1, refs, 3, &c, sizeof(c));
}

void FullBoxKernels::vit_sdpa_bf16(const FbBuf& out, const FbBuf& qkv, int N) {
  static const bool no_wmma = (std::getenv("DSV41_NO_VIT_WMMA") != nullptr);
  static const bool use_ozaki2 = (std::getenv("DSV41_VIT_OZAKI2") != nullptr);
  iree_hal_buffer_ref_t refs[2] = { out.ref(), qkv.ref() };
  int32_t c = N;
  if (!no_wmma && N >= 16) {
    // Wave 55B: Head-slow FlashViT-WMMA ((N+63)/64, 16, 1) x 128T -> 10.9x faster 1080p ViT!
    fb_->dispatch_gpu(use_ozaki2 ? k_vit_sdpa_wmma_ozaki2_ : k_vit_sdpa_wmma_,
                      (N + 63) / 64, 16, 1, 128, 1, 1, refs, 2, &c, sizeof(c));
    return;
  }
  fb_->dispatch_gpu(k_vit_sdpa_, 16, (N + 7) / 8, 1, 256, 1, 1, refs, 2, &c, sizeof(c));
}

void FullBoxKernels::vit_swiglu_bf16(const FbBuf& out, const FbBuf& w1_out, int N, int INTER) {
  iree_hal_buffer_ref_t refs[2] = { out.ref(), w1_out.ref() };
  int32_t c[2] = {N, INTER};
  fb_->dispatch_gpu(k_vit_swiglu_, (INTER + 255) / 256, N, 1, 256, 1, 1, refs, 2, c, sizeof(c));
}

void FullBoxKernels::vit_unfold3x3_bf16(const FbBuf& out, const FbBuf& x,
                                        int n_h, int n_w, int n_llm_h, int n_llm_w) {
  iree_hal_buffer_ref_t refs[2] = { out.ref(), x.ref() };
  int32_t c[4] = {n_h, n_w, n_llm_h, n_llm_w};
  fb_->dispatch_gpu(k_vit_unfold3x3_, n_llm_w, n_llm_h, 1, 256, 1, 1, refs, 2, c, sizeof(c));
}

void FullBoxKernels::router_topk_vl(const FbBuf& topk_idx, const FbBuf& topk_w, const FbBuf& rank_idx,
                                    const FbBuf& logits, const FbBuf& bias, const FbBuf& bias_vl,
                                    const FbBuf& image_mask, size_t mask_off,
                                    int T, int E, int K, int R, float route_scale) {
  const int eff_R = rank_idx.valid() ? R : 0;
  iree_hal_buffer_ref_t refs[7] = {
      topk_idx.ref(), topk_w.ref(),
      rank_idx.valid() ? rank_idx.ref() : dummy_buf_.ref(4096, 4096),
      logits.ref(),
      bias.valid() ? bias.ref() : dummy_buf_.ref(4096, 4096),
      bias_vl.valid() ? bias_vl.ref() : (bias.valid() ? bias.ref() : dummy_buf_.ref(4096, 4096)),
      image_mask.ref(0),
  };
  #pragma pack(push, 1)
  struct { int32_t E, K, R, mask_off; float rs; } c{E, K, eff_R, static_cast<int32_t>(mask_off), route_scale};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_router_topk_vl_, T, 1, 1, 32, 1, 1, refs, 7, &c, sizeof(c));
}

void FullBoxKernels::engram_gate_masked(const FbBuf& x, const FbBuf& kv, const FbBuf& xk_w,
                                        const FbBuf& image_mask, size_t mask_off, int T, int D, float eps) {
  iree_hal_buffer_ref_t refs[4] = { x.ref(), kv.ref(), xk_w.ref(), image_mask.ref(0) };
  #pragma pack(push, 1)
  struct { int32_t D, mask_off; float eps; } c{D, static_cast<int32_t>(mask_off), eps};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_engram_gate_masked_, 4, T, 1, 256, 1, 1, refs, 4, &c, sizeof(c));
}

void FullBoxKernels::hc_mean(const FbBuf& out, size_t out_off, const FbBuf& h, size_t h_off, int T, int D) {
  iree_hal_buffer_ref_t refs[2] = { out.ref(out_off), h.ref(h_off) };
  int32_t c[2] = {T, D};
  fb_->dispatch_gpu(k_hc_mean_, (D + 255) / 256, T, 1, 256, 1, 1, refs, 2, c, sizeof(c));
}

void FullBoxKernels::argmax_f32(const FbBuf& out_id, size_t out_off, const FbBuf& logits, size_t log_off, int N) {
  iree_hal_buffer_ref_t refs[2] = { out_id.ref(out_off), logits.ref(log_off) };
  int32_t c = N;
  fb_->dispatch_gpu(k_argmax_, 1, 1, 1, 256, 1, 1, refs, 2, &c, sizeof(c));
}

void FullBoxKernels::top2_f32(const FbBuf& out_id, const FbBuf& out_margin, const FbBuf& logits, size_t log_off, int N) {
  iree_hal_buffer_ref_t refs[3] = { out_id.ref(), out_margin.ref(), logits.ref(log_off) };
  int32_t c = N;
  fb_->dispatch_gpu(k_top2_, 1, 1, 1, 256, 1, 1, refs, 3, &c, sizeof(c));
}

void FullBoxKernels::dspark_attn(const FbBuf& out, const FbBuf& q, const FbBuf& win_ring, int win_size,
                                 const FbBuf& draft_kv, int block_size, const FbBuf& attn_sink,
                                 int H, int D, int start_pos, float scale) {
  iree_hal_buffer_ref_t refs[5] = { out.ref(), q.ref(), win_ring.ref(), draft_kv.ref(), attn_sink.ref() };
  #pragma pack(push, 1)
  struct { int32_t ws, bs, H, D, sp; float sc; } c{win_size, block_size, H, D, start_pos, scale};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_dspark_attn_, H, block_size, 1, 128, 1, 1, refs, 5, &c, sizeof(c));
}

void FullBoxKernels::dspark_attn_rope_aq(const FbBuf& out, const FbBuf& q, const FbBuf& win_ring, int win_size,
                                         const FbBuf& draft_kv, int block_size, const FbBuf& attn_sink,
                                         const FbBuf& cos_tab, const FbBuf& sin_tab,
                                         int H, int D, int rope_dim, int start_pos, float scale,
                                         const FbBuf* pos_buf, size_t pos_off) {
  iree_hal_buffer_ref_t refs[8] = {
      out.ref(), q.ref(), win_ring.ref(), draft_kv.ref(),
      attn_sink.ref(), cos_tab.ref(), sin_tab.ref(),
      (pos_buf && pos_buf->valid()) ? pos_buf->ref(pos_off, 4) : dummy_buf_.ref(0, 4096),
  };
  #pragma pack(push, 1)
  struct { int32_t ws, bs, H, D, rd, sp; float sc; }
      c{win_size, block_size, H, D, rope_dim, start_pos, scale};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_dspark_attn_rope_aq_, H, block_size, 1, 32, 1, 1, refs, 8, &c, sizeof(c));
}

void FullBoxKernels::add_f32_inplace(const FbBuf& dst, size_t dst_off, const FbBuf& src, size_t src_off, int N) {
  iree_hal_buffer_ref_t refs[2] = { dst.ref(dst_off), src.ref(src_off) };
  int32_t c = N;
  fb_->dispatch_gpu(k_add_f32_, (N + 255) / 256, 1, 1, 256, 1, 1, refs, 2, &c, sizeof(c));
}

void FullBoxKernels::dspark_conf(const FbBuf& out_conf, size_t out_off, const FbBuf& conf_proj,
                                 const FbBuf& x, size_t x_off, const FbBuf& markov_emb, size_t m_off, int D, int R) {
  iree_hal_buffer_ref_t refs[4] = { out_conf.ref(out_off), conf_proj.ref(), x.ref(x_off), markov_emb.ref(m_off) };
  int32_t c[2] = {D, R};
  fb_->dispatch_gpu(k_dspark_conf_, 1, 1, 1, 256, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::dspark_markov_add_step(const FbBuf& mtp_logits, const FbBuf& markov_embed,
                                            const FbBuf& markov_head, const FbBuf& out_toks,
                                            int step, int init_tok, int V, int R) {
  iree_hal_buffer_ref_t refs[4] = { mtp_logits.ref(), markov_embed.ref(), markov_head.ref(), out_toks.ref() };
  int32_t c[4] = {step, init_tok, V, R};
  fb_->dispatch_gpu(k_dspark_markov_add_, (V + 7) / 8, 1, 1, 256, 1, 1, refs, 4, c, sizeof(c));
}

void FullBoxKernels::dspark_pick_conf_step(const FbBuf& out_toks, const FbBuf& out_margins, const FbBuf& out_confs,
                                           const FbBuf& mtp_logits, const FbBuf& conf_proj,
                                           const FbBuf& x_bf16, const FbBuf& markov_embed,
                                           int step, int init_tok, int V, int D, int R) {
  iree_hal_buffer_ref_t refs[7] = {
      out_toks.ref(), out_margins.ref(), out_confs.ref(), mtp_logits.ref(),
      conf_proj.ref(), x_bf16.ref(), markov_embed.ref(),
  };
  int32_t c[5] = {step, init_tok, V, D, R};
  fb_->dispatch_gpu(k_dspark_pick_conf_, 1, 1, 1, 256, 1, 1, refs, 7, c, sizeof(c));
}

void FullBoxKernels::split_gu_f32(const FbBuf& g_dst, size_t g_off, const FbBuf& u_dst, size_t u_off,
                                  const FbBuf& gu_src, int M, int INTER) {
  iree_hal_buffer_ref_t refs[3] = { g_dst.ref(g_off), u_dst.ref(u_off), gu_src.ref() };
  int32_t c[2] = {M, INTER};
  fb_->dispatch_gpu(k_split_gu_, (INTER + 255) / 256, M, 1, 256, 1, 1, refs, 3, c, sizeof(c));
}

void FullBoxKernels::mhc_pre_only(const FbBuf& out, const FbBuf& h, const FbBuf& pre_mix, int T, int D) {
  iree_hal_buffer_ref_t refs[3] = { out.ref(), h.ref(), pre_mix.ref() };
  int32_t c[2] = {T, D};
  fb_->dispatch_gpu(k_mhc_pre_only_, (D + 255) / 256, T, 1, 256, 1, 1, refs, 3, c, sizeof(c));
}

void FullBoxKernels::build_markov_q4(const FbBuf& w_q4, const FbBuf& w_sc, const FbBuf& markov_head, int V, int R) {
  iree_hal_buffer_ref_t refs[3] = { w_q4.ref(), w_sc.ref(), markov_head.ref() };
  int32_t c[2] = {V, R};
  fb_->dispatch_gpu(k_build_mkv_q4_, (V + 31) / 32, 1, 1, 256, 1, 1, refs, 3, c, sizeof(c));
}

void FullBoxKernels::dspark_markov_q4_add_step(const FbBuf& mtp_logits, const FbBuf& markov_embed,
                                               const FbBuf& w_q4, const FbBuf& w_sc, const FbBuf& out_toks,
                                               const FbBuf& part_top2, const FbBuf& dice_cfg, size_t dice_off,
                                               int step, int init_tok, int V, int R) {
  iree_hal_buffer_ref_t refs[7] = {
      mtp_logits.ref(), markov_embed.ref(), w_q4.ref(), w_sc.ref(), out_toks.ref(), part_top2.ref(),
      dice_cfg.ref(dice_off, 16),
  };
  int32_t c[4] = {step, init_tok, V, R};
  fb_->dispatch_gpu(k_dspark_mkv_q4_add_, (V + 31) / 32, 1, 1, 256, 1, 1, refs, 7, c, sizeof(c));
}

void FullBoxKernels::dspark_markov_q4_frspec_step(const FbBuf& mtp_logits, const FbBuf& markov_embed,
                                                  const FbBuf& w_q4, const FbBuf& w_sc, const FbBuf& out_toks,
                                                  const FbBuf& part_top2, const FbBuf& dyn_ids,
                                                  const FbBuf& dice_cfg, size_t dice_off,
                                                  int step, int init_tok, int V_hot, int V_eff, int R) {
  iree_hal_buffer_ref_t refs[8] = {
      mtp_logits.ref(), markov_embed.ref(), w_q4.ref(), w_sc.ref(), out_toks.ref(), part_top2.ref(), dyn_ids.ref(),
      dice_cfg.ref(dice_off, 16),
  };
  int32_t c[5] = {step, init_tok, V_hot, V_eff, R};
  fb_->dispatch_gpu(k_dspark_mkv_q4_frspec_, (V_eff + 31) / 32, 1, 1, 256, 1, 1, refs, 8, c, sizeof(c));
}

void FullBoxKernels::dspark_pick_conf_fast(const FbBuf& out_toks, const FbBuf& out_margins, const FbBuf& out_confs,
                                           const FbBuf& part_top2, const FbBuf& conf_proj,
                                           const FbBuf& x_bf16, const FbBuf& markov_embed,
                                           int step, int init_tok, int V, int D, int R) {
  const int n_blks = (V + 31) / 32;
  iree_hal_buffer_ref_t refs[7] = {
      out_toks.ref(), out_margins.ref(), out_confs.ref(), part_top2.ref(),
      conf_proj.ref(), x_bf16.ref(), markov_embed.ref(),
  };
  int32_t c[5] = {step, init_tok, n_blks, D, R};
  fb_->dispatch_gpu(k_dspark_pick_conf_fast_, 1, 1, 1, 256, 1, 1, refs, 7, c, sizeof(c));
}

uint64_t FullBoxKernels::npu_pack_x_k128_sig(const FbBuf& dst_x, const FbBuf& out_x_sc,
                                             const FbBuf& x_bf16, size_t x_off,
                                             int M_actual, int N_pad, int K, bool use_ret_x) {
  iree_hal_buffer_ref_t refs[3] = { dst_x.ref(), out_x_sc.ref(), x_bf16.ref(x_off) };
  int32_t c[4] = {M_actual, N_pad, K, use_ret_x ? 1 : 0};
  return fb_->dispatch_gpu_signal(k_npu_pack_k128_, 32, 1, 1, 256, 1, 1, refs, 3, c, sizeof(c),
                                  nullptr, 0, fb_->sem_pack(), fb_->v_pack());
}

uint64_t FullBoxKernels::npu_unpack_y_k128_wait(const FbBuf& out, size_t out_off,
                                                const FbBuf& y_i16, const FbBuf& x_sc, const FbBuf& w_sc,
                                                int M_actual, int N_actual, int N_pad, int sh_out,
                                                bool out_bf16, bool accum_f32, uint64_t npu_wait_val) {
  iree_hal_buffer_ref_t refs[4] = { out.ref(out_off), y_i16.ref(), x_sc.ref(), w_sc.ref() };
  #pragma pack(push, 1)
  struct { int32_t m, na, np; float shm; } c{M_actual, N_actual, N_pad, static_cast<float>(1u << sh_out)};
  #pragma pack(pop)
  int mode = out_bf16 ? 0 : (accum_f32 ? 2 : 1);
  return fb_->dispatch_gpu_signal(k_npu_unpack_k128_[mode],
                                  (N_actual + 63) / 64, (M_actual + 15) / 16, 1, 256, 1, 1,
                                  refs, 4, &c, sizeof(c),
                                  fb_->sem_npu(), npu_wait_val, fb_->sem_pack(), fb_->v_pack());
}

uint64_t FullBoxKernels::npu_pack_x_dec8_sig(const FbBuf& dst_x, const FbBuf& out_x_sc,
                                             const FbBuf& x_bf16, int T, int K) {
  iree_hal_buffer_ref_t refs[3] = { dst_x.ref(), out_x_sc.ref(), x_bf16.ref() };
  int32_t c[2] = {T, K};
  return fb_->dispatch_gpu_signal(k_npu_pack_dec8_, 8, 1, 1, 256, 1, 1, refs, 3, c, sizeof(c),
                                  nullptr, 0, fb_->sem_pack(), fb_->v_pack());
}

void FullBoxKernels::pack_fp8_w_xdna_3t(
    const FbBuf& dst, size_t dst_off, const FbBuf& w_fp8, const FbBuf& w_scale, int n_slices, int K) {
  const size_t N = static_cast<size_t>(n_slices) * 256ULL;
  const size_t dst_bytes = static_cast<size_t>(n_slices) * 8ULL * static_cast<size_t>(K >> 7) * 9216ULL;
  iree_hal_buffer_ref_t refs[3] = {
      dst.ref(dst_off, dst_bytes),
      w_fp8.ref(0, N * static_cast<size_t>(K)),
      w_scale.ref(0, (N >> 5) * static_cast<size_t>(K >> 5))};
  #pragma pack(push, 1)
  struct { int32_t K; } c{K};
  #pragma pack(pop)
  fb_->dispatch_gpu(k_pack_fp8_w_xdna_3t_,
                    static_cast<uint32_t>(K >> 3), static_cast<uint32_t>(N / 64ULL), 1u, 64u, 1u, 1u,
                    refs, 3, &c, sizeof(c));
}

}  // namespace dsv41
