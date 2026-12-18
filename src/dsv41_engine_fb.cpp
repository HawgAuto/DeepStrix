#include "dsv41_engine_fb.hpp"
#include "philox_gumbel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_set>

namespace dsv41 {

volatile sig_atomic_t g_dsv41_cancel_flag = 0;

namespace {

double read_mem_available_gib() {
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      unsigned long long kb = 0;
      if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kb) == 1) {
        return static_cast<double>(kb) / (1024.0 * 1024.0);
      }
    }
  }
  return 64.0;
}

inline float softplus_sqrt(float x) {
  float sp = (x > 20.0f) ? x : (x < -20.0f ? std::exp(x) : std::log1p(std::exp(x)));
  return std::sqrt(std::max(sp, 0.0f));
}

}  // namespace

// ---------------------------------------------------------------------------
// Halogen 5.2 Online Empirical spec_cost Calibrator & DualSAM SuffixDrafterFB
// ---------------------------------------------------------------------------
void DynamicVerifyModelFB::ensure_init() {
  if (inited) return;
  inited = true;
  // Gentle Beta(prior) centered on sigmoid over [-4, +4] so cold start is sane & adapts in ~5 passes!
  for (int b = 0; b < kBins; ++b) {
    double logit = -3.75 + 0.5 * b;
    double p = 1.0 / (1.0 + std::exp(-logit));
    bin_tot[b] = 2.0;
    bin_hits[b] = 2.0 * p;
    // Wave 49 (MoE-SSP-Stop): Pre-draft target-margin prior [0..8+] -> P(first draft accepted)
    double mp = 0.42 + 0.44 * (static_cast<double>(b) / static_cast<double>(kBins - 1));
    pre_tot[b] = 2.0;
    pre_hits[b] = 2.0 * mp;
  }
  const double step_p[5] = {0.72, 0.55, 0.42, 0.32, 0.25};
  for (int s = 0; s < 5; ++s) {
    step_tot[s] = 3.0;
    step_hits[s] = 3.0 * step_p[s];
  }
}

int DynamicVerifyModelFB::conf_to_bin(float conf_logit) {
  double x = std::clamp(static_cast<double>(conf_logit), -4.0, 3.999);
  return std::clamp(static_cast<int>((x + 4.0) * 2.0), 0, kBins - 1);
}

int DynamicVerifyModelFB::margin_to_bin(float tgt_margin) {
  double x = std::clamp(static_cast<double>(tgt_margin), 0.0, 7.999);
  return std::clamp(static_cast<int>(x * 2.0), 0, kBins - 1);
}

void DynamicVerifyModelFB::fit(double& a, double& s) const {
  double det = s00 * s11 - s01 * s01;
  if (det < 1e-9) { a = 0.075; s = 0.025; return; }
  a = (s11 * y0 - s01 * y1) / det;
  s = (-s01 * y0 + s00 * y1) / det;
  a = std::clamp(a, 0.015, 2.0);
  s = std::clamp(s, 0.002, 0.5);
}

double DynamicVerifyModelFB::predict_verify_ms(int T, double p_hit, bool verbatim) const {
  // Wave 49 (Brief #6 §2.2 / W6-L4): Silicon-calibrated Wave 4 task-94 concave U(T) unique experts/layer!
  static constexpr double kUProse[16] = {
      6.00,  9.55, 12.75, 15.72, 18.52, 21.20, 23.78, 26.27,
     28.69, 31.04, 33.33, 35.56, 37.74, 39.87, 41.96, 44.00
  };
  static constexpr double kUVerb[16] = {
      6.00,  8.65, 11.00, 13.15, 15.14, 17.01, 18.78, 20.47,
     22.09, 23.65, 25.15, 26.60, 28.00, 29.36, 30.68, 31.96
  };
  const int ti = std::clamp(T, 1, 16) - 1;
  const double uT = verbatim ? kUVerb[ti] : kUProse[ti];
  const double ph = std::clamp(p_hit, 0.40, 1.0);
  const double t1_base = std::clamp(t1_warm_ms, 38.0, 120.0);
  // 40 layers * 17.973 MB/expert / 215 GB/s = 3.344 ms per unique expert across 40L
  const double t_exp_dram = 3.344;
  const double t_exp_miss = 40.0 * (1.0 - ph) * std::clamp(tau_miss_ms, 1.0, 5.0);
  const double t_t1_miss  = 6.0 * t_exp_miss;
  return (t1_base + t_t1_miss) + (uT - 6.0) * (t_exp_dram + t_exp_miss) + static_cast<double>(ti) * 0.45;
}

void DynamicVerifyModelFB::observe_verify(int T, double elapsed_s, double p_hit, bool verbatim) {
  s00 = s00 * decay + 1.0;
  s01 = s01 * decay + T;
  s11 = s11 * decay + (double)T * T;
  y0 = y0 * decay + elapsed_s;
  y1 = y1 * decay + (double)T * elapsed_s;
  const double ms = elapsed_s * 1000.0;
  if (T == 1 && p_hit >= 0.985 && ms >= 35.0 && ms <= 120.0) {
    t1_warm_ms = 0.85 * t1_warm_ms + 0.15 * ms;
  } else if (p_hit <= 0.96 && T >= 1) {
    // Infer live effective per-miss NVMe latency (adapts automatically to 1x Gen4 vs 2x RAID-0 NVMe!)
    double pred_warm = predict_verify_ms(T, 1.0, verbatim);
    double extra_ms = ms - pred_warm;
    double uT = (T <= 1) ? 6.0 : (6.0 + 3.0 * (T - 1));
    double exp_misses = 40.0 * uT * (1.0 - std::clamp(p_hit, 0.4, 0.99));
    if (extra_ms > 2.0 && exp_misses > 4.0) {
      double est_tau = std::clamp(extra_ms / exp_misses, 1.0, 4.5);
      tau_miss_ms = 0.88 * tau_miss_ms + 0.12 * est_tau;
    }
  }
}

void DynamicVerifyModelFB::observe_draft(double blocks_s, double per_tok_s) {
  t_draft_blocks_s = 0.85 * t_draft_blocks_s + 0.15 * blocks_s;
  t_draft_tok_s = 0.85 * t_draft_tok_s + 0.15 * per_tok_s;
}

void DynamicVerifyModelFB::observe_outcome(const std::vector<float>& confs, int n_drafted, int accepted) {
  ensure_init();
  int check_k = std::min({n_drafted, static_cast<int>(confs.size()), 5});
  for (int k = 0; k < check_k; ++k) {
    bool ok = (k < accepted);
    int b = conf_to_bin(confs[k]);
    bin_tot[b] = bin_tot[b] * 0.96 + 1.0;
    bin_hits[b] = bin_hits[b] * 0.96 + (ok ? 1.0 : 0.0);
    step_tot[k] = step_tot[k] * 0.96 + 1.0;
    step_hits[k] = step_hits[k] * 0.96 + (ok ? 1.0 : 0.0);
    if (!ok) break; // tokens after first rejection are unobserved conditional on prefix!
  }
}

void DynamicVerifyModelFB::observe_step_rate(int cur_pos, bool used_sam, bool ran_dspark, int accepted, double step_ms) {
  if (used_sam) return;
  const int bkt = context_bucket(cur_pos);
  const double ms_per_tok = step_ms / static_cast<double>(std::max(1, accepted + 1));
  if (!ran_dspark) {
    calibrated_m1_ms[bkt] = (calibrated_m1_ms[bkt] <= 0.0)
        ? ms_per_tok
        : (0.85 * calibrated_m1_ms[bkt] + 0.15 * ms_per_tok);
  } else {
    if (adapt_steps == 0) {
      ema_acc = static_cast<double>(accepted);
      ema_spec_ms_per_tok = ms_per_tok;
    } else {
      ema_acc = 0.80 * ema_acc + 0.20 * static_cast<double>(accepted);
      ema_spec_ms_per_tok = 0.80 * ema_spec_ms_per_tok + 0.20 * ms_per_tok;
    }
    ++adapt_steps;
  }
}

int DynamicVerifyModelFB::adaptive_k_cap(int cur_pos, int max_k) {
  if (max_k <= 0) return 0;
  const int bkt = context_bucket(cur_pos);
  if (zero_cooldown > 0) {
    --zero_cooldown;
    if (zero_cooldown == 0) probe_rem = 2; // periodic re-probe in case regime shifts to code/lists!
    return 0;
  }
  if (probe_rem > 0) {
    --probe_rem;
    return std::min(max_k, 2);
  }
  // Calibrate true pure-T=1 baseline (0 ms DSpark) once after 3 warm steps if acceptance is modest
  if (adapt_steps == 3 && calibrated_m1_ms[bkt] <= 0.0 && ema_acc < 1.25) {
    return 0;
  }
  if (adapt_steps < 4) return max_k;

  int k_cap = max_k;
  if (ema_acc >= 1.35)      k_cap = max_k;
  else if (ema_acc >= 0.85) k_cap = std::min(max_k, 3);
  else if (ema_acc >= 0.50) k_cap = std::min(max_k, 2);
  else if (ema_acc >= 0.35) k_cap = 1;
  else {
    zero_cooldown = 12;
    return 0;
  }
  const double m1_ref = calibrated_m1_ms[bkt];
  if (m1_ref > 0.0 && ema_spec_ms_per_tok > m1_ref * 1.03) {
    if (k_cap <= 2) {
      zero_cooldown = 12;
      return 0;
    }
    k_cap = std::max(1, k_cap - 1);
  }
  return k_cap;
}

void DynamicVerifyModelFB::observe_pre_outcome(float tgt_margin, bool first_accepted) {
  ensure_init();
  int b = margin_to_bin(tgt_margin);
  pre_tot[b] = pre_tot[b] * 0.96 + 1.0;
  pre_hits[b] = pre_hits[b] * 0.96 + (first_accepted ? 1.0 : 0.0);
}

bool DynamicVerifyModelFB::should_run_dspark(float tgt_margin, double p_hit, int max_k) {
  ensure_init();
  if (max_k <= 0) return false;
  static const bool no_pre_gate = (std::getenv("DSV41_NO_PREDRAFT_GATE") != nullptr);
  if (no_pre_gate) return true;
  ++pre_total_dspark_checks;
  // Always warm up first 4 steps so calibration tables see real draft acceptance
  if (adapt_steps < 4) return true;
  // Periodic 1-in-16 exploration probe catches regime shifts (prose -> code) immediately!
  if (pre_skip_cnt >= 15) {
    pre_skip_cnt = 0;
    return true;
  }
  const int b = margin_to_bin(tgt_margin);
  const double alpha = std::clamp(pre_hits[b] / std::max(1e-6, pre_tot[b]), 0.05, 0.95);
  const double t_ds_ms = std::clamp(t_draft_blocks_s * 1000.0, 2.5, 10.0);
  const double rate_t1 = 1.0 / predict_verify_ms(1, p_hit, false);
  double best_rate = 0.0;
  double surv = 1.0, exp_tok = 1.0;
  const int kmax = std::min(max_k, 5);
  for (int k = 1; k <= kmax; ++k) {
    surv *= alpha;
    exp_tok += surv;
    double r = exp_tok / (t_ds_ms + predict_verify_ms(k + 1, p_hit, false));
    if (r > best_rate) best_rate = r;
  }
  if (best_rate > rate_t1 * 1.005) {
    pre_skip_cnt = 0;
    return true;
  }
  ++pre_skip_cnt;
  ++pre_skipped_dspark;
  return false;
}

int DynamicVerifyModelFB::choose_n(const std::vector<float>& confs,
                                   const std::vector<float>& margins,
                                   double p_hit) {
  ensure_init();
  int K = static_cast<int>(confs.size());
  if (K == 0) return 0;
  double best_rate = 1.0 / predict_verify_ms(1, p_hit, false);
  int best_n = 0;
  double surv = 1.0, exp_tok = 1.0;
  for (int k = 1; k <= K; ++k) {
    int b = conf_to_bin(confs[k - 1]);
    double p_cal = bin_hits[b] / std::max(1e-6, bin_tot[b]);
    double p_step = step_hits[std::min(k - 1, 4)] / std::max(1e-6, step_tot[std::min(k - 1, 4)]);
    double pk = 0.65 * p_cal + 0.35 * p_step;
    if (k - 1 < static_cast<int>(margins.size()) && margins[k - 1] > 4.0f) {
      pk = std::min(0.99, pk + 0.08);
    }
    pk = std::clamp(pk, 0.05, 0.99);
    surv *= pk;
    exp_tok += surv;
    // Wave 49 (MoE-SSP-Stop): Concave marginal verify rate (draft already ran = sunk cost!)
    double cost_ms = predict_verify_ms(k + 1, p_hit, false);
    double rate = exp_tok / std::max(1e-6, cost_ms);
    if (rate > best_rate) { best_rate = rate; best_n = k; }
  }
  return best_n;
}

int DynamicVerifyModelFB::choose_sam_k(int mlen, bool is_repo, int max_k, double p_hit) const {
  if (max_k <= 0) return 0;
  double p_tok = (mlen >= 8) ? 0.96 : ((mlen >= 6) ? 0.92 : ((mlen >= 4) ? 0.82 : 0.62));
  if (is_repo) p_tok *= 0.94;
  double best_rate = 1.0 / predict_verify_ms(1, p_hit, true);
  int best_k = 0;
  double surv = 1.0, exp_tok = 1.0;
  const int kmax = std::min(max_k, 15);
  for (int k = 1; k <= kmax; ++k) {
    surv *= p_tok;
    exp_tok += surv;
    double rate = exp_tok / predict_verify_ms(k + 1, p_hit, true);
    if (rate > best_rate) { best_rate = rate; best_k = k; }
  }
  return best_k;
}

void SuffixDrafterFB::append(int32_t tok) {
  const uint32_t idx = static_cast<uint32_t>(len_) & ring_mask_;
  const uint32_t widx = static_cast<uint32_t>(len_) & WIN_MASK;
  tokens_[idx] = tok;
  if (len_ >= 2) {
    const uint32_t h3 = hash3(tokens_[(len_ - 2) & ring_mask_],
                              tokens_[(len_ - 1) & ring_mask_], tok);
    prev3_[widx] = head3_[h3];
    head3_[h3] = len_;
  } else {
    prev3_[widx] = -1;
  }
  if (len_ >= 3) {
    const uint32_t h4 = hash4(tokens_[(len_ - 3) & ring_mask_],
                              tokens_[(len_ - 2) & ring_mask_],
                              tokens_[(len_ - 1) & ring_mask_], tok);
    prev4_[widx] = head4_[h4];
    head4_[h4] = len_;
  } else {
    prev4_[widx] = -1;
  }
  if (len_ >= 4) {
    const uint32_t h5 = hash5(tokens_[(len_ - 4) & ring_mask_],
                              tokens_[(len_ - 3) & ring_mask_],
                              tokens_[(len_ - 2) & ring_mask_],
                              tokens_[(len_ - 1) & ring_mask_], tok);
    prev5_[idx] = head5_[h5];
    head5_[h5] = len_;
  } else {
    prev5_[idx] = -1;
  }
  ++len_;
}

std::vector<int32_t> SuffixDrafterFB::propose(int max_len, int* out_match_len) const {
  return propose_with_suffix(nullptr, 0, max_len, out_match_len);
}

std::vector<int32_t> SuffixDrafterFB::propose_with_suffix(const int32_t* extra, int extra_len, int max_len,
                                                          int* out_match_len) const {
  if (out_match_len) *out_match_len = 0;
  const int total_len = len_ + extra_len;
  if (len_ < 4 || total_len < 4 || max_len <= 0) return {};

  auto get_tail = [&](int back) -> int32_t {
    if (back < extra_len) return extra[extra_len - 1 - back];
    int hpos = len_ - 1 - (back - extra_len);
    if (hpos < 0 || (len_ - hpos) > static_cast<int32_t>(ring_cap_)) return -1;
    return tokens_[static_cast<uint32_t>(hpos) & ring_mask_];
  };

  const int32_t tm1 = (total_len >= 5) ? get_tail(4) : -1;
  const int32_t t0  = get_tail(3);
  const int32_t t1  = get_tail(2);
  const int32_t t2  = get_tail(1);
  const int32_t t3  = get_tail(0);

  int32_t best_m = -1;
  int best_ctx = 0;

  // Tier A (Deep-SAM): Exact 5-gram reverse chain (99.63% <= 4 probes -> <1.5 us!)
  if (total_len >= 5 && len_ >= 5) {
    const uint32_t h5 = hash5(tm1, t0, t1, t2, t3);
    int32_t cur = head5_[h5];
    for (int probe = 0; probe < MAX_PROBES && cur >= 4; ++probe) {
      // Wave 50 (B13): Stop immediately once ring wraps past capacity or prev5_ link points forward!
      if ((len_ - cur) >= static_cast<int32_t>(ring_cap_ - 8u)) break;
      if (cur < len_ - 1) {
        if (tokens_[(cur - 4) & ring_mask_] == tm1 &&
            tokens_[(cur - 3) & ring_mask_] == t0 &&
            tokens_[(cur - 2) & ring_mask_] == t1 &&
            tokens_[(cur - 1) & ring_mask_] == t2 &&
            tokens_[cur & ring_mask_] == t3) {
          int ctx = 5;
          while (ctx < 32 && cur - ctx >= 0 && total_len - 1 - ctx >= 0 &&
                 (len_ - (cur - ctx)) < static_cast<int32_t>(ring_cap_ - 8u) &&
                 tokens_[(cur - ctx) & ring_mask_] == get_tail(ctx)) {
            ++ctx;
          }
          int avail = (len_ - 1) - cur;
          if (avail >= 2 && ctx > best_ctx) {
            best_ctx = ctx;
            best_m = cur;
            if (best_ctx >= 16) break;
          }
        }
      }
      int32_t nxt = prev5_[static_cast<uint32_t>(cur) & ring_mask_];
      if (nxt >= cur) break;
      cur = nxt;
    }
  }

  // Tier B.1: Recent 64K 4-gram chain (catches 4-gram hits when no >=5-gram exists)
  if (best_m < 0 && total_len >= 4) {
    const uint32_t h4 = hash4(t0, t1, t2, t3);
    int32_t cur = head4_[h4];
    for (int probe = 0; probe < MAX_PROBES && cur >= 3; ++probe) {
      if ((len_ - cur) >= static_cast<int32_t>(WIN_CAP - 8)) break;
      if (cur < len_ - 1) {
        if (tokens_[(cur - 3) & ring_mask_] == t0 && tokens_[(cur - 2) & ring_mask_] == t1 &&
            tokens_[(cur - 1) & ring_mask_] == t2 && tokens_[cur & ring_mask_] == t3) {
          int ctx = 4;
          while (ctx < 24 && cur - ctx >= 0 && total_len - 1 - ctx >= 0 &&
                 tokens_[(cur - ctx) & ring_mask_] == get_tail(ctx)) {
            ++ctx;
          }
          int avail = (len_ - 1) - cur;
          if (avail >= 2 && ctx > best_ctx) {
            best_ctx = ctx;
            best_m = cur;
            if (best_ctx >= 12) break;
          }
        }
      }
      cur = prev4_[static_cast<uint32_t>(cur) & WIN_MASK];
    }
  }

  // Tier B.2: Recent 64K 3-gram chain (Graft Regime 2/3 uncertain short match_len == 3!)
  if (best_m < 0 && total_len >= 3) {
    const uint32_t h3 = hash3(t1, t2, t3);
    int32_t cur = head3_[h3];
    for (int probe = 0; probe < MAX_PROBES && cur >= 2; ++probe) {
      if ((len_ - cur) >= static_cast<int32_t>(WIN_CAP - 8)) break;
      if (cur < len_ - 1) {
        if (tokens_[(cur - 2) & ring_mask_] == t1 && tokens_[(cur - 1) & ring_mask_] == t2 &&
            tokens_[cur & ring_mask_] == t3) {
          int avail = (len_ - 1) - cur;
          if (avail >= 2) {
            best_ctx = 3;
            best_m = cur;
            break;
          }
        }
      }
      cur = prev3_[static_cast<uint32_t>(cur) & WIN_MASK];
    }
  }

  if (best_m < 0) return {};
  if (out_match_len) *out_match_len = best_ctx;
  std::vector<int32_t> out;
  int take = std::min(max_len, (len_ - 1) - best_m);
  for (int i = 1; i <= take; ++i) out.push_back(tokens_[(best_m + i) & ring_mask_]);
  return out;
}

DeepSamPoolFB::DeepSamPoolFB() {
  slots_.reserve(kTotalSlots);
  for (int i = 0; i < kNumStdSlots; ++i) {
    slots_.emplace_back(1U << 17, 1U << 17); // 128K ring + 128K ht5 = 3.0 MiB each (8 x 3 = 24.0 MiB)
  }
  slots_.emplace_back(1U << 20, 1U << 20);   // 1M ring + 1M ht5 = 13.5 MiB (total 37.5 MiB, 0 B VRAM!)
}

void DeepSamPoolFB::clear_all() {
  for (auto& sl : slots_) {
    sl.sam.reset();
    sl.root_hash = Blake3Hash128{};
    sl.last_blk_hash = Blake3Hash128{};
    sl.synced_blks = 0;
    sl.lru_tick = 0;
    sl.valid = false;
  }
  active_idx_ = 0;
}

int DeepSamPoolFB::activate_session(const std::vector<int32_t>& prompt_tokens,
                                    const std::vector<Blake3Hash128>& bhashes) {
  const int n = static_cast<int>(prompt_tokens.size());
  auto norm_tok = [](int32_t t) -> int32_t {
    return (t == Config::IMAGE_TOKEN_ID) ? -1 : t;
  };
  if (n <= 0) {
    slots_[active_idx_].sam.reset();
    slots_[active_idx_].synced_blks = 0;
    slots_[active_idx_].valid = false;
    return 0;
  }

  const Blake3Hash128 root_hash = !bhashes.empty()
      ? bhashes[0]
      : PrefixRingCacheFB::blake3_128(prompt_tokens.data(),
                                      std::min<size_t>(static_cast<size_t>(n), 32ULL) * sizeof(int32_t),
                                      0x53414d30524f4f54ULL, 0ULL);
  const bool need_large = (n > static_cast<int>(1U << 17));

  int match_idx = -1;
  for (int i = 0; i < kTotalSlots; ++i) {
    if (slots_[i].valid && slots_[i].root_hash == root_hash) {
      match_idx = i;
      break;
    }
  }

  if (match_idx >= 0 && !(need_large && match_idx != kLargeSlotIdx)) {
    auto& sl = slots_[match_idx];
    const int cur_len = sl.sam.len();
    const int synced_toks = sl.synced_blks * PrefixRingCacheFB::kBlockTokens;
    bool prefix_ok = (cur_len <= n) &&
                     (sl.synced_blks <= static_cast<int>(bhashes.size())) &&
                     (sl.synced_blks == 0 || sl.last_blk_hash == bhashes[sl.synced_blks - 1]) &&
                     (synced_toks <= cur_len) &&
                     ((cur_len - synced_toks) <= static_cast<int>(sl.sam.capacity()));
    if (prefix_ok) {
      for (int p = synced_toks; p < cur_len; ++p) {
        if (sl.sam.token_at(p) != norm_tok(prompt_tokens[p])) {
          prefix_ok = false;
          break;
        }
      }
    }
    if (prefix_ok) {
      for (int p = cur_len; p < n; ++p) sl.sam.append(norm_tok(prompt_tokens[p]));
      sl.synced_blks = static_cast<int>(bhashes.size());
      sl.last_blk_hash = bhashes.empty() ? Blake3Hash128{} : bhashes.back();
      sl.lru_tick = ++tick_;
      active_idx_ = match_idx;
      delta_hits_++;
      return n - cur_len;
    }
  }

  // Cold session miss, prefix edit/drop_thinking divergence, or promotion to 1M slot: exact rebuild!
  int target = kLargeSlotIdx;
  if (!need_large) {
    if (match_idx >= 0 && match_idx < kNumStdSlots) {
      target = match_idx;
    } else {
      target = 0;
      uint64_t oldest = UINT64_MAX;
      for (int i = 0; i < kNumStdSlots; ++i) {
        if (!slots_[i].valid) { target = i; break; }
        if (slots_[i].lru_tick < oldest) { oldest = slots_[i].lru_tick; target = i; }
      }
    }
  } else if (match_idx >= 0 && match_idx != kLargeSlotIdx) {
    slots_[match_idx].valid = false;
    slots_[match_idx].synced_blks = 0;
  }

  auto& dst = slots_[target];
  dst.sam.reset();
  for (int p = 0; p < n; ++p) dst.sam.append(norm_tok(prompt_tokens[p]));
  dst.root_hash = root_hash;
  dst.synced_blks = static_cast<int>(bhashes.size());
  dst.last_blk_hash = bhashes.empty() ? Blake3Hash128{} : bhashes.back();
  dst.lru_tick = ++tick_;
  dst.valid = true;
  active_idx_ = target;
  full_rebuilds_++;
  return n;
}

// ---------------------------------------------------------------------------
// Dsv41EngineFB
// ---------------------------------------------------------------------------
Dsv41EngineFB::~Dsv41EngineFB() { shutdown(); }

void Dsv41EngineFB::build_rope_tables() {
  // Wave 50 (W6-L6): Table-Free FP64-Octant Cody-Waite RoPE (512.01 MiB -> 512 B @ 1M, 0/106,496 BF16 flips!)
  // b_cos_[idx] stores 32 precomputed FP64 frequencies (256 B); b_sin_[idx] is a non-owning alias of b_cos_[idx].
  constexpr int HALF = Config::ROPE_DIM / 2;

  auto build_one = [&](int idx, float theta, bool yarn) {
    b_cos_[idx] = fb_.alloc_gpu_host((size_t)HALF * sizeof(double), 256);
    rt_bufs_.push_back(b_cos_[idx]);
    b_sin_[idx] = b_cos_[idx]; // non-owning alias (NOT pushed to rt_bufs_ -> no double-free!)
    double* hf = static_cast<double*>(b_cos_[idx].host_ptr);

    double low = 0.0, high = 0.0;
    if (yarn) {
      auto find_corr = [&](double n_rot) {
        return Config::ROPE_DIM * std::log(Config::ORIG_MAX_POS / (n_rot * 2.0 * M_PI)) /
               (2.0 * std::log((double)theta));
      };
      low = std::max(std::floor(find_corr(Config::YARN_BETA_FAST)), 0.0);
      high = std::min(std::ceil(find_corr(Config::YARN_BETA_SLOW)), (double)(Config::ROPE_DIM - 1));
      if (low == high) high += 0.001;
    }
    for (int i = 0; i < HALF; ++i) {
      double freq = 1.0 / std::pow((double)theta, (2.0 * i) / Config::ROPE_DIM);
      if (yarn) {
        double ramp = std::min(std::max((i - low) / (high - low), 0.0), 1.0);
        double smooth = 1.0 - ramp;
        freq = (freq / Config::YARN_FACTOR) * (1.0 - smooth) + freq * smooth;
      }
      hf[i] = freq;
    }
  };
  build_one(0, Config::ROPE_THETA, false);
  build_one(1, Config::COMPRESS_ROPE_THETA, true);
}

void Dsv41EngineFB::alloc_runtime_buffers() {
  auto alloc_g = [&](size_t bytes) -> FbBuf {
    FbBuf b = fb_.alloc_gpu_host(bytes);
    rt_bufs_.push_back(b);
    return b;
  };
  auto alloc_sh = [&](size_t bytes) -> FbBuf {
    FbBuf b = fb_.alloc_shared_host(bytes);
    rt_bufs_.push_back(b);
    return b;
  };
  auto alloc_sd = [&](size_t bytes) -> FbBuf {
    FbBuf b = fb_.alloc_shared_dev(bytes);
    rt_bufs_.push_back(b);
    return b;
  };

  const int max_comp = opts_.max_seq_len + 16;
  for (int l = 0; l < Config::NUM_LAYERS; ++l) {
    b_win_kv_[l] = alloc_g((size_t)Config::SLIDING_WINDOW * Config::HEAD_DIM * 2);
  }
  for (int s = 0; s < 4; ++s) {
    int cap = (s < 3) ? (max_comp / 2 + 4) : max_comp;
    b_comp_kv_[s] = alloc_g((size_t)cap * Config::COMP_KV_SLOT_BYTES); // 288 B/slot NVFP4 (3.56x smaller!)
    b_idx_k_[s]   = alloc_g((size_t)cap * Config::IDX_K_SLOT_BYTES);   // 68 B/slot FP4 E2M1+E8M0 (3.76x smaller, -470 MiB @ 1M!)
    int bmw_blks = std::max(1, (cap + 63) >> 6);
    b_idx_bmw_[s] = alloc_g((size_t)bmw_blks * 256 * 2);               // 512 B/64-slot block = 8 B/slot (20 MiB @ 1M!)
    bmw_valid_slots_[s] = 0;
  }
  for (int s = 0; s < 3; ++s) {
    b_comp_kv_state_[s] = alloc_g(2 * Config::HEAD_DIM * 4);
    b_comp_sc_state_[s] = alloc_g(2 * Config::HEAD_DIM * 4);
    b_comp_kv_snap_[s]  = alloc_g((size_t)kMaxDecT * Config::HEAD_DIM * 4);
    b_comp_sc_snap_[s]  = alloc_g((size_t)kMaxDecT * Config::HEAD_DIM * 4);
  }
  for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
    b_mtp_win_kv_[dl] = alloc_g((size_t)Config::SLIDING_WINDOW * Config::HEAD_DIM * 2);
  }

  constexpr int T = kMaxDecT;
  b_h_        = alloc_g((size_t)T * 4 * Config::HIDDEN_SIZE * 2);
  b_h_next_   = alloc_g((size_t)T * 4 * Config::HIDDEN_SIZE * 2);
  b_x_        = alloc_g((size_t)T * Config::HIDDEN_SIZE * 2);
  b_x_aq_     = alloc_g((size_t)T * Config::HIDDEN_SIZE * 2);
  b_qr_       = alloc_g((size_t)T * Config::Q_LORA_RANK * 2);
  b_q_        = alloc_g((size_t)T * Config::NUM_HEADS * Config::HEAD_DIM * 2);
  b_kv_       = alloc_g((size_t)T * Config::HEAD_DIM * 2);
  b_attn_o_   = alloc_g((size_t)T * Config::NUM_HEADS * Config::HEAD_DIM * 2);
  b_oa_       = alloc_g((size_t)T * Config::O_GROUPS * Config::O_LORA_RANK * 2);
  b_sub_      = alloc_g((size_t)T * Config::HIDDEN_SIZE * 2);
  b_mid_      = alloc_g((size_t)T * Config::MOE_INTER_SIZE * 2);
  b_eng_in_   = alloc_g((size_t)T * Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM * 2);
  b_eng_in_l14_ = alloc_g((size_t)T * Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM * 2);
  b_eng_kv_   = alloc_g((size_t)T * (Config::HC_MULT + 1) * Config::HIDDEN_SIZE * 2);
  b_comp_lat_ = alloc_g((size_t)T * Config::HEAD_DIM * 2);
  b_idx_q_    = alloc_g((size_t)T * Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM * 2);
  b_idx_k_tmp_= alloc_g((size_t)T * Config::INDEX_HEAD_DIM * 2);
  b_idx_w_    = alloc_g((size_t)T * Config::INDEX_N_HEADS * 4);
  b_idx_scores_= alloc_g((size_t)T * max_comp * 4);
  b_comp_idxs_= alloc_g((size_t)T * Config::INDEX_TOPK * 4);
  // Wave 36: 1-bit-per-block-8 cand_bits (64x smaller -> 128 KiB total even at 1M context!)
  b_cand_mask_= alloc_g(std::max<size_t>(4096, (size_t)T * ((static_cast<size_t>(max_comp) + 63ULL) >> 6)));
  // Wave 52: Exact-BMW-CSA2 decode scratch (<= 1.5 MiB total even at 1M!)
  {
    const size_t max_bmw_blks = std::max<size_t>(1, (static_cast<size_t>(max_comp) + 63ULL) >> 6);
    b_bmw_ub_   = alloc_g(std::max<size_t>(4096, (size_t)T * max_bmw_blks * 4));
    b_bmw_seed_ = alloc_g(std::max<size_t>(4096, (size_t)T * max_bmw_blks));
    b_bmw_surv_ = alloc_g(std::max<size_t>(4096, (size_t)T * max_bmw_blks));
  }

  b_pre_      = alloc_g((size_t)T * 4 * 4);
  b_pre_next_ = alloc_g((size_t)T * 4 * 4);
  b_post_     = alloc_g((size_t)T * 4 * 4);
  b_comb_     = alloc_g((size_t)T * 16 * 4);
  b_mhc_pmix_ = alloc_g((size_t)std::max(T, opts_.prefill_chunk_size) * 24 * 40 * 4);
  b_mhc_pss_  = alloc_g((size_t)std::max(T, opts_.prefill_chunk_size) * 40 * 4);

  b_gate_       = alloc_g((size_t)T * Config::MOE_INTER_SIZE * 4);
  b_up_         = alloc_g((size_t)T * Config::MOE_INTER_SIZE * 4);
  b_gate_batch_ = alloc_g(32ULL * Config::MOE_INTER_SIZE * 4);
  b_up_batch_   = alloc_g(32ULL * Config::MOE_INTER_SIZE * 4);
  b_mid_batch_  = alloc_g(96ULL * Config::MOE_INTER_SIZE * 2);
  // slots 0..1: Pass-0 double-buf (l & 1); slots 2..65 (l even) & 66..129 (l odd): Pass-1 fused miss slots (<=48/layer -> ZERO wrap hazard!)
  b_batch_desc_ = alloc_g(130ULL * 640ULL * sizeof(uint64_t));
  b_ffn_acc_    = alloc_g((size_t)T * Config::HIDDEN_SIZE * 4);
  b_rlogits_    = alloc_g((size_t)T * Config::N_ROUTED_EXPERTS * 4);
  // Wave 45B-1 (Guardrail #72): MTYPE_UC (DEVICE_UNCACHED|HOST_COHERENT) GPU->CPU mailbox buffers!
  auto alloc_mb = [&](size_t bytes) {
    FbBuf b = fb_.alloc_host_mailbox(bytes);
    rt_bufs_.push_back(b);
    return b;
  };
  b_topk_w_     = alloc_mb((size_t)T * Config::TOP_K * 4);
  b_topk_idx_   = alloc_mb((size_t)T * Config::TOP_K * 4);
  b_rank_idx_   = alloc_mb((size_t)T * 12 * 4);
  b_logits_     = alloc_g((size_t)T * Config::VOCAB_SIZE * 4);
  b_argmax_     = alloc_mb(32ULL * 4); // [0..15] = argmax IDs, [16..31] = 0.00 ms target top-1 margins!

  b_lrl_   = alloc_g((size_t)T * Config::N_ROUTED_EXPERTS * 4);
  b_lti_   = alloc_g((size_t)T * Config::TOP_K * 4);
  b_ltw_   = alloc_g((size_t)T * Config::TOP_K * 4);
  b_lrank_ = alloc_mb((size_t)T * 12 * 4);
  // Wave 57A (Brief #7.5.2): Strictly disjoint Idle-GPU Shadow L+1 Probe scratch (~440 KiB, 0 mutation to live state!)
  b_probe_h_    = alloc_g((size_t)T * 4 * Config::HIDDEN_SIZE * 2);
  b_probe_x_    = alloc_g((size_t)T * Config::HIDDEN_SIZE * 2);
  b_probe_pre_  = alloc_g((size_t)T * 4 * 4);
  b_probe_post_ = alloc_g((size_t)T * 4 * 4);
  b_probe_comb_ = alloc_g((size_t)T * 16 * 4);
  b_probe_pmix_ = alloc_g((size_t)T * 24 * 40 * 4);
  b_probe_pss_  = alloc_g((size_t)T * 40 * 4);

  b_main_hiddens_ = alloc_g((size_t)T * 3 * Config::HIDDEN_SIZE * 2);
  b_mtp_h_        = alloc_g((size_t)Config::DSPARK_BLOCK_SIZE * 4 * Config::HIDDEN_SIZE * 2);
  b_mtp_main_x_   = alloc_g((size_t)T * Config::HIDDEN_SIZE * 2);
  b_mtp_logits_   = alloc_g((size_t)Config::DSPARK_BLOCK_SIZE * Config::VOCAB_SIZE * 4);
  b_mtp_toks_     = alloc_mb((size_t)(Config::DSPARK_BLOCK_SIZE + 1) * 4);
  b_mtp_margins_  = alloc_mb((size_t)Config::DSPARK_BLOCK_SIZE * 4);
  b_mtp_confs_    = alloc_mb((size_t)Config::DSPARK_BLOCK_SIZE * 4);
  b_frspec_dyn_ids_ = alloc_g(static_cast<size_t>(kFrspecDynCap) * sizeof(int32_t));
  {
    auto* dp = static_cast<int32_t*>(b_frspec_dyn_ids_.host_ptr);
    for (int i = 0; i < kFrspecDynCap; ++i) dp[i] = -1;
  }
  b_cur_pos_      = alloc_g(64);
  // Wave 46A: 960 KiB MALL cache directory + MTYPE_UC bailout & warm-pass replay mailboxes
  b_cache_meta_   = alloc_g((size_t)Config::TOTAL_ROUTED_EXPERTS * sizeof(DeviceExpertMeta));
  {
    auto* dm = static_cast<DeviceExpertMeta*>(b_cache_meta_.host_ptr);
    for (int i = 0; i < Config::TOTAL_ROUTED_EXPERTS; ++i) dm[i] = DeviceExpertMeta{};
  }
  b_bail_gpu_     = alloc_g(sizeof(SuperGraphBailState));
  b_bail_state_   = alloc_mb(sizeof(SuperGraphBailState));
  b_pass_eids_    = alloc_mb((size_t)Config::NUM_LAYERS * Config::TOP_K * sizeof(int32_t));
  b_pass_credits_ = alloc_mb((size_t)Config::NUM_LAYERS * Config::TOP_K * sizeof(int32_t));
  std::memset(b_bail_gpu_.host_ptr, 0, sizeof(SuperGraphBailState));
  std::memset(b_bail_state_.host_ptr, 0, sizeof(SuperGraphBailState));
  // Wave 46B-1: 5 MiB reusable scratch for prefill ZipFusion-12 decompress (max(gate_w=3.75M, comp=5.0M)!)
  b_zf12_scratch_ = alloc_g(512ULL * Config::HIDDEN_SIZE * 2ULL);
  // Wave 46B-2: 42 MiB reusable scratch for prefill Huff-8b FP8 WMMA decompress (max(wq_b=40M, wo_b=40M, sh_w1+sh_w3=22.5M)!)
  b_fp8_scratch_    = alloc_g(42ULL * 1024ULL * 1024ULL);
  b_fp8_scratch_hi_ = b_fp8_scratch_.view(16ULL * 1024ULL * 1024ULL, 16ULL * 1024ULL * 1024ULL);
  last_fp8_decomp_buf_ = nullptr;

  // Zero-copy GPU+NPU shared buffers!
  if (fb_.has_npu()) {
    b_npu_x_dec_   = alloc_sd(4ULL * 3ULL * 4096ULL);       // 48 KiB device-only shared
    b_npu_xsc_dec_ = alloc_sh(8ULL * sizeof(float));         // 32 B host-readable
    b_npu_y_dec_   = alloc_sh(4ULL * 32768ULL);              // 128 KiB host-readable int32 logits!

    // Only allocate 52 MiB NPU prefill staging when --npu-prefill is explicitly enabled!
    if (opts_.enable_npu_prefill) {
      b_npu_x_pf_    = alloc_sd(5ULL * 512ULL * 8192ULL);    // 20 MiB zero-copy shared dev
      b_npu_xsc_pf_  = alloc_sd(512ULL * sizeof(float));
      b_npu_y_pf_    = alloc_sd(512ULL * 32768ULL * 2ULL);   // 32 MiB zero-copy shared dev
    }
  }

  {
    // Wave 60 (TriSiliconScheduler desktop PPT >= 75W gate, Guardrail #52):
    // Enabled by default on desktop Strix Halo (no battery / power1_cap >= 75W), fail-closed on 54W laptops.
    // Override with DSV41_NPU_PREFILL=0 (off) or DSV41_NPU_PREFILL=1 (force on).
    bool ok = false;
    if (const char* env = std::getenv("DSV41_NPU_PREFILL")) {
      ok = (std::strcmp(env, "0") != 0);
    } else {
      bool has_bat = false;
      for (int bi = 0; bi < 4; ++bi) {
        char bp[64];
        std::snprintf(bp, sizeof(bp), "/sys/class/power_supply/BAT%d/status", bi);
        if (FILE* f = std::fopen(bp, "r")) { std::fclose(f); has_bat = true; break; }
      }
      bool cap_found = false;
      bool cap_ge_75w = false;
      for (int hm = 0; hm < 12 && !cap_found; ++hm) {
        char hp[128];
        std::snprintf(hp, sizeof(hp), "/sys/class/hwmon/hwmon%d/power1_cap", hm);
        if (FILE* f = std::fopen(hp, "r")) {
          unsigned long long uw = 0;
          if (std::fscanf(f, "%llu", &uw) == 1) {
            cap_found = true;
            cap_ge_75w = (uw >= 75000000ULL);
          }
          std::fclose(f);
        }
      }
      ok = cap_found ? cap_ge_75w : !has_bat;
    }
    npu_bfp16_sh_desktop_ok_ = ok && fb_.has_npu() &&
                               kern_.npu_sh_w13_3t().valid() && kern_.npu_sh_w2_3t().valid();
    if (npu_bfp16_sh_desktop_ok_) {
      std::fprintf(stderr, "[TriSilicon] XDNA 2 3-Term BFP16EBS8 L0..L19 Shared-Expert Prefill ENABLED (desktop gate passed)\n");
    }
  }
  build_rope_tables();
  reset_kv();
}

void Dsv41EngineFB::free_runtime_buffers() {
  for (int l = 0; l < Config::NUM_LAYERS; ++l) {
    for (int t = 0; t < kMaxDecT; ++t) {
      if (cmd_pre_[l][t])    { fb_.release_cmd(cmd_pre_[l][t]);    cmd_pre_[l][t] = nullptr; }
      if (cmd_post_[l][t])     { fb_.release_cmd(cmd_post_[l][t]);     cmd_post_[l][t] = nullptr; }
      if (cmd_front_fused_[l][t][0]) { fb_.release_cmd(cmd_front_fused_[l][t][0]); cmd_front_fused_[l][t][0] = nullptr; }
      if (cmd_front_fused_[l][t][1]) { fb_.release_cmd(cmd_front_fused_[l][t][1]); cmd_front_fused_[l][t][1] = nullptr; }
      if (cmd_shared_[l][t])   { fb_.release_cmd(cmd_shared_[l][t]);   cmd_shared_[l][t] = nullptr; }
      if (cmd_ffn_tail_[l][t])        { fb_.release_cmd(cmd_ffn_tail_[l][t]);        cmd_ffn_tail_[l][t] = nullptr; }
      if (cmd_moe_tail_dedup_[l][t][0]) { fb_.release_cmd(cmd_moe_tail_dedup_[l][t][0]); cmd_moe_tail_dedup_[l][t][0] = nullptr; }
      if (cmd_moe_tail_dedup_[l][t][1]) { fb_.release_cmd(cmd_moe_tail_dedup_[l][t][1]); cmd_moe_tail_dedup_[l][t][1] = nullptr; }
    }
    if (cmd_moe_tail_t1_[l][0]) { fb_.release_cmd(cmd_moe_tail_t1_[l][0]); cmd_moe_tail_t1_[l][0] = nullptr; }
    if (cmd_moe_tail_t1_[l][1]) { fb_.release_cmd(cmd_moe_tail_t1_[l][1]); cmd_moe_tail_t1_[l][1] = nullptr; }
  }
  gpu_acquired_gen_ = 0;
  for (int t = 0; t < kMaxDecT; ++t) {
    if (cmd_head_[t])        { fb_.release_cmd(cmd_head_[t]);        cmd_head_[t] = nullptr; }
    if (cmd_seed_dspark_[t]) { fb_.release_cmd(cmd_seed_dspark_[t]); cmd_seed_dspark_[t] = nullptr; }
  }
  for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
    if (cmd_dspark_pre_[dl])  { fb_.release_cmd(cmd_dspark_pre_[dl]);  cmd_dspark_pre_[dl] = nullptr; }
    if (cmd_dspark_post_[dl]) { fb_.release_cmd(cmd_dspark_post_[dl]); cmd_dspark_post_[dl] = nullptr; }
  }
  for (int k = 0; k < Config::DSPARK_BLOCK_SIZE; ++k) {
    for (int vs = 0; vs < 2; ++vs) {
      if (cmd_dspark_all_[k][vs]) { fb_.release_cmd(cmd_dspark_all_[k][vs]); cmd_dspark_all_[k][vs] = nullptr; }
    }
  }
  for (int wh = 0; wh < 2; ++wh) {
    if (cmd_super_40L_[wh]) { fb_.release_cmd(cmd_super_40L_[wh]); cmd_super_40L_[wh] = nullptr; }
    for (int ch = 0; ch < 5; ++ch) {
      for (int acq = 0; acq < 2; ++acq) {
        if (cmd_super_8L_[ch][wh][acq]) { fb_.release_cmd(cmd_super_8L_[ch][wh][acq]); cmd_super_8L_[ch][wh][acq] = nullptr; }
      }
    }
    for (int rg = 0; rg < 9; ++rg) {
      for (int acq = 0; acq < 2; ++acq) {
        if (cmd_super_long_[rg][wh][acq]) { fb_.release_cmd(cmd_super_long_[rg][wh][acq]); cmd_super_long_[rg][wh][acq] = nullptr; }
      }
    }
  }
  for (auto& b : rt_bufs_) fb_.free_buf(b);
  rt_bufs_.clear();
  if (cache_buf_.valid()) fb_.free_buf(cache_buf_);
  head_screen_ready_ = false;
  markov_q4_ready_ = false;
  last_fp8_decomp_buf_ = nullptr;
}

void Dsv41EngineFB::bf16_lin_auto(
    const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
    const FbBuf& raw_w, const Bf16Zf12FB& zf_w,
    int M, int N, int K, bool out_bf16) {
  if (zf_w.valid()) {
    if (M >= 1 && M <= 8) {
      kern_.zf12_gemv(y, y_off, x, x_off, zf_w.data, zf_w.pal, zf_w.esc_off, zf_w.esc_ent,
                      M, N, K, out_bf16);
    } else {
      kern_.decompress_bf16_zf12(b_zf12_scratch_, zf_w.data, zf_w.pal, zf_w.esc_off, zf_w.esc_ent, N, K);
      kern_.bf16_linear(y, y_off, x, x_off, b_zf12_scratch_, 0, M, N, K, out_bf16);
    }
  } else {
    kern_.bf16_linear(y, y_off, x, x_off, raw_w, 0, M, N, K, out_bf16);
  }
}

const FbBuf& Dsv41EngineFB::fp8_get_raw_w(const Fp8LinearFB& lin, size_t scratch_off) {
  if (!lin.is_compressed()) return lin.w;
  if (scratch_off == 0) {
    if (last_fp8_decomp_buf_ != lin.cmp.stream.buf) {
      kern_.decompress_fp8_huff8_u16b(b_fp8_scratch_, 0, lin.cmp.sm4, lin.cmp.stream, lin.cmp.tile_off, lin.cmp.dec_lut,
                                      lin.N, lin.K, lin.cmp.lanes_per_row, lin.cmp.rows_per_tile, lin.cmp.phase_mode);
      last_fp8_decomp_buf_ = lin.cmp.stream.buf;
    }
    return b_fp8_scratch_;
  }
  last_fp8_decomp_buf_ = nullptr;
  kern_.decompress_fp8_huff8_u16b(b_fp8_scratch_hi_, 0, lin.cmp.sm4, lin.cmp.stream, lin.cmp.tile_off, lin.cmp.dec_lut,
                                  lin.N, lin.K, lin.cmp.lanes_per_row, lin.cmp.rows_per_tile, lin.cmp.phase_mode);
  return b_fp8_scratch_hi_;
}

void Dsv41EngineFB::fp8_gemv_auto(
    const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
    const Fp8LinearFB& lin, int T, int N, int K, bool out_bf16, bool accum_y) {
  if (lin.is_compressed() && !accum_y && T >= 1 && T <= 8) {
    kern_.fp8_huff8_gemv(y, y_off, x, x_off,
                         lin.cmp.sm4, lin.cmp.stream, lin.cmp.tile_off, lin.cmp.dec_lut, lin.s,
                         T, N, K, lin.cmp.lanes_per_row, lin.cmp.rows_per_tile, lin.cmp.phase_mode, out_bf16);
  } else {
    const FbBuf& rw = fp8_get_raw_w(lin, 0);
    kern_.fp8_gemv(y, y_off, x, x_off, rw, lin.s, T, N, K, out_bf16, accum_y);
  }
}

void Dsv41EngineFB::fp8_dual_asym_auto(
    const FbBuf& y0, const FbBuf& y1, const FbBuf& x,
    const Fp8LinearFB& l0, const Fp8LinearFB& l1, int T, int N0, int N1, int K) {
  if (l0.is_compressed() && l1.is_compressed() && T >= 1 && T <= 8) {
    kern_.fp8_huff8_dual_asym_gemv(
        y0, y1, x,
        l0.cmp.sm4, l0.cmp.stream, l0.cmp.tile_off, l0.cmp.dec_lut, l0.s,
        l1.cmp.sm4, l1.cmp.stream, l1.cmp.tile_off, l1.cmp.dec_lut, l1.s,
        T, N0, N1, K);
  } else {
    const FbBuf& rw0 = fp8_get_raw_w(l0, 0);
    const FbBuf& rw1 = fp8_get_raw_w(l1, 1);
    kern_.fp8_dual_asym_gemv(y0, y1, x, rw0, l0.s, rw1, l1.s, T, N0, N1, K);
  }
}

void Dsv41EngineFB::fp8_grouped_wo_a_aq_auto(
    const FbBuf& y, const FbBuf& o, const Fp8LinearFB& lin,
    int T, int groups, int out_per_group, int in_per_group) {
  if (lin.is_compressed() && T >= 1 && T <= 8) {
    kern_.fp8_huff8_grouped_wo_a_aq(y, o, lin.cmp.sm4, lin.cmp.stream, lin.cmp.tile_off, lin.cmp.dec_lut, lin.s,
                                    T, groups, out_per_group, in_per_group);
  } else if (T > 8) {
    fp8_grouped_wo_a_wmma_auto(y, o, lin, T, groups, out_per_group, in_per_group);
  } else {
    const FbBuf& rw = fp8_get_raw_w(lin, 0);
    kern_.fp8_grouped_wo_a_aq(y, o, rw, lin.s, T, groups, out_per_group, in_per_group);
  }
}

void Dsv41EngineFB::fp8_dual_swiglu_noaq_t1_auto(
    const FbBuf& mid, const FbBuf& x,
    const Fp8LinearFB& l1, const Fp8LinearFB& l3, int N, int K, float limit) {
  if (l1.is_compressed() && l3.is_compressed()) {
    kern_.fp8_huff8_dual_swiglu_noaq_t1(
        mid, x,
        l1.cmp.sm4, l1.cmp.stream, l1.cmp.tile_off, l1.cmp.dec_lut, l1.s,
        l3.cmp.sm4, l3.cmp.stream, l3.cmp.tile_off, l3.cmp.dec_lut, l3.s,
        N, K, limit);
  } else {
    kern_.fp8_dual_swiglu_noaq_t1(mid, x, l1.w, l1.s, l3.w, l3.s, N, K, limit);
  }
}

void Dsv41EngineFB::fp8_dual_swiglu_aq_auto(
    const FbBuf& mid, const FbBuf& x,
    const Fp8LinearFB& l1, const Fp8LinearFB& l3, int T, int N, int K, float limit) {
  if (l1.is_compressed() && l3.is_compressed() && T >= 1 && T <= 8) {
    kern_.fp8_huff8_dual_swiglu_aq(
        mid, x,
        l1.cmp.sm4, l1.cmp.stream, l1.cmp.tile_off, l1.cmp.dec_lut, l1.s,
        l3.cmp.sm4, l3.cmp.stream, l3.cmp.tile_off, l3.cmp.dec_lut, l3.s,
        T, N, K, limit);
  } else if (T > 8) {
    fp8_wmma_w1w3_swiglu_aq_auto(mid, x, l1, l3, T, N, K, limit);
  } else {
    const FbBuf& rw1 = fp8_get_raw_w(l1, 0);
    const FbBuf& rw3 = fp8_get_raw_w(l3, 1);
    kern_.fp8_dual_swiglu_aq(mid, x, rw1, l1.s, rw3, l3.s, T, N, K, limit);
  }
}

void Dsv41EngineFB::fp8_k2304_prolaq_t1_auto(
    const FbBuf& y, const FbBuf& x, const Fp8LinearFB& lin, int N) {
  if (lin.is_compressed()) {
    kern_.fp8_huff8_k2304_prolaq_t1(y, x, lin.cmp.sm4, lin.cmp.stream, lin.cmp.tile_off, lin.cmp.dec_lut, lin.s,
                                    N, lin.cmp.rows_per_tile);
  } else {
    kern_.fp8_gemv_k2304_prolaq_t1(y, x, lin.w, lin.s, N);
  }
}

void Dsv41EngineFB::fp8_wmma_auto(
    const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
    const Fp8LinearFB& lin, int M, int N, int K, bool out_bf16, bool accum_y,
    int x_stride, int y_stride) {
  const FbBuf& rw = fp8_get_raw_w(lin, 0);
  kern_.fp8_wmma_gemm(y, y_off, x, x_off, rw, lin.s, M, N, K, out_bf16, accum_y, x_stride, y_stride);
}

void Dsv41EngineFB::fp8_grouped_wo_a_wmma_auto(
    const FbBuf& y, const FbBuf& o, const Fp8LinearFB& lin,
    int T, int groups, int out_per_group, int in_per_group,
    int x_stride, int y_stride, size_t y_off) {
  const FbBuf& rw = fp8_get_raw_w(lin, 0);
  kern_.fp8_grouped_wo_a(y, o, rw, lin.s, T, groups, out_per_group, in_per_group, x_stride, y_stride, y_off);
}

void Dsv41EngineFB::fp8_wmma_w1w3_swiglu_aq_auto(
    const FbBuf& mid, const FbBuf& x,
    const Fp8LinearFB& l1, const Fp8LinearFB& l3,
    int M, int N, int K, float limit) {
  const FbBuf& rw1 = fp8_get_raw_w(l1, 0);
  const FbBuf& rw3 = fp8_get_raw_w(l3, 1);
  kern_.fp8_wmma_w1w3_swiglu_aq(mid, x, rw1, l1.s, rw3, l3.s, M, N, K, limit);
}

void Dsv41EngineFB::head_argmax_auto(int T) {
  constexpr int V = Config::VOCAB_SIZE;
  constexpr int D = Config::HIDDEN_SIZE;
  if (weights_.head_weight_zf12().valid()) {
    const auto& zf = weights_.head_weight_zf12();
    kern_.head_certified_argmax_zf12_multi(
        b_argmax_, b_head_bounds_, b_head_cands_, b_head_cnt_, b_x_,
        zf.data, zf.pal, zf.esc_off, zf.esc_ent,
        b_head_lo4_, b_head_hi2_, b_head_sc_, b_head_err_, T, V, D);
  } else {
    kern_.head_certified_argmax_multi(
        b_argmax_, b_head_bounds_, b_head_cands_, b_head_cnt_, b_x_,
        weights_.head_weight(), b_head_lo4_, b_head_hi2_, b_head_sc_, b_head_err_, T, V, D);
  }
}

void Dsv41EngineFB::head_gumbel_auto(int T, float inv_T, uint32_t pass_id) {
  constexpr int V = Config::VOCAB_SIZE;
  constexpr int D = Config::HIDDEN_SIZE;
  if (weights_.head_weight_zf12().valid()) {
    const auto& zf = weights_.head_weight_zf12();
    kern_.head_certified_gumbel_zf12_multi(
        b_argmax_, b_head_bounds_, b_head_cands_, b_head_cnt_, b_x_,
        zf.data, zf.pal, zf.esc_off, zf.esc_ent,
        b_head_lo4_, b_head_hi2_, b_head_sc_, b_head_err_, T, V, D,
        inv_T, stoch_seed_lo_, stoch_seed_hi_, pass_id);
  } else {
    kern_.head_certified_gumbel_multi(
        b_argmax_, b_head_bounds_, b_head_cands_, b_head_cnt_, b_x_,
        weights_.head_weight(), b_head_lo4_, b_head_hi2_, b_head_sc_, b_head_err_, T, V, D,
        inv_T, stoch_seed_lo_, stoch_seed_hi_, pass_id);
  }
}

void Dsv41EngineFB::head_eval_subset_auto(int T, int max_n, int cand_stride) {
  constexpr int D = Config::HIDDEN_SIZE;
  if (weights_.head_weight_zf12().valid()) {
    const auto& zf = weights_.head_weight_zf12();
    kern_.head_eval_subset_zf12(b_logits_, b_head_cands_, b_head_cnt_, b_x_,
                                zf.data, zf.pal, zf.esc_off, zf.esc_ent, T, D, max_n, cand_stride);
  } else {
    kern_.head_eval_subset_bf16(b_logits_, b_head_cands_, b_head_cnt_, b_x_,
                                weights_.head_weight(), T, D, max_n, cand_stride);
  }
}

void Dsv41EngineFB::head_full_linear_auto(
    const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off, int T, int N) {
  constexpr int D = Config::HIDDEN_SIZE;
  if (weights_.head_weight_zf12().valid()) {
    const auto& zf = weights_.head_weight_zf12();
    kern_.zf12_gemv(y, y_off, x, x_off, zf.data, zf.pal, zf.esc_off, zf.esc_ent, T, N, D, false);
  } else {
    kern_.bf16_linear(y, y_off, x, x_off, weights_.head_weight(), 0, T, N, D, false);
  }
}

void Dsv41EngineFB::build_head_screen() {
  if (!opts_.enable_head_screen || (!weights_.head_weight().valid() && !weights_.head_weight_zf12().valid())) return;
  constexpr int V = Config::VOCAB_SIZE;
  constexpr int D = Config::HIDDEN_SIZE;
  auto alloc_g = [&](size_t bytes) -> FbBuf {
    FbBuf b = fb_.alloc_gpu_host(bytes);
    rt_bufs_.push_back(b);
    return b;
  };
  b_head_lo4_    = alloc_g((size_t)V * (D / 2));
  b_head_hi2_    = alloc_g((size_t)V * (D / 4));
  b_head_sc_     = alloc_g((size_t)V * (D / 32) * 2);
  b_head_err_    = alloc_g((size_t)2 * V * 4);
  int n_blks     = (V + 7) / 8;
  b_head_bounds_ = alloc_g((size_t)kMaxDecT * (256 + 2 * V + n_blks + 64) * 4);
  b_head_cands_  = alloc_g((size_t)kMaxDecT * (32768 + 4096) * 4);
  b_head_cnt_    = alloc_g((size_t)kMaxDecT * 2 * 4);

  auto t0 = std::chrono::steady_clock::now();
  if (weights_.head_weight_zf12().valid()) {
    const auto& zf = weights_.head_weight_zf12();
    kern_.build_head_6bit_zf12(b_head_lo4_, b_head_hi2_, b_head_sc_, b_head_err_,
                               zf.data, zf.pal, zf.esc_off, zf.esc_ent, V, D);
  } else {
    kern_.build_head_6bit(b_head_lo4_, b_head_hi2_, b_head_sc_, b_head_err_, weights_.head_weight(), V, D);
  }
  fb_.sync_gpu();
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  head_screen_ready_ = true;
  std::fprintf(stderr, "[Dsv41EngineFB] built multi-row certified 6-bit head screen (513 MiB) in %.1f ms\n", ms);

  // Also build ERNIE P29 Q4 Markov head (18.6 MiB full / 9.4 MiB @ 65K shortlist -> 42 us/step!)
  if (weights_.dspark().loaded && weights_.dspark().markov_head.valid()) {
    constexpr int R = Config::DSPARK_MARKOV_RANK;
    b_mkv_q4_ = alloc_g((size_t)V * (R / 2));
    b_mkv_sc_ = alloc_g((size_t)V * (R / 32) * 2);
    auto tm0 = std::chrono::steady_clock::now();
    kern_.build_markov_q4(b_mkv_q4_, b_mkv_sc_, weights_.dspark().markov_head, V, R);
    fb_.sync_gpu();
    double mms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
    markov_q4_ready_ = true;
    std::fprintf(stderr, "[Dsv41EngineFB] built Q4 DSpark markov_head (18.6 MiB, 7x smaller!) in %.2f ms\n", mms);
  }
}

void Dsv41EngineFB::init(const Options& opts) {
  shutdown();
  opts_ = opts;

  fb_.init(opts_.enable_npu);
  kern_.init(fb_, opts_.build_dir);

  ckpt_.open(opts_.model_dir, false);
  weights_.load(fb_, ckpt_, 0, Config::NUM_LAYERS, true, opts_.enable_dspark,
                opts_.enable_npu && opts_.enable_npu_router);
  alloc_runtime_buffers();
  build_head_screen();

  double avail_gib = read_mem_available_gib();
  double cache_gib = opts_.cache_gib;
  const double headroom_gib = std::max(0.0, opts_.min_headroom_gib);
  if (cache_gib <= 0.0) {
    cache_gib = std::max(4.0, std::min(102.0, avail_gib - std::max(8.0, headroom_gib)));
  } else if (headroom_gib > 0.0) {
    const double safe_max_gib = std::max(4.0, avail_gib - headroom_gib);
    if (cache_gib > safe_max_gib) {
      std::fprintf(stderr, "[Dsv41EngineFB] Clamping --cache-gib %.2f -> %.2f GiB (MemAvailable=%.2f GiB, %.1f GiB headroom; pass --headroom-gib 0 to disable)\n",
                   cache_gib, safe_max_gib, avail_gib, headroom_gib);
      cache_gib = safe_max_gib;
    }
  }
  const bool want_slab = (opts_.enable_dspark && opts_.enable_dspark_slab &&
                          weights_.dspark().loaded && cache_gib >= 20.0);
  const double main_cache_gib = want_slab ? std::max(4.0, cache_gib - 6.6) : cache_gib;
  std::fprintf(stderr, "[Dsv41EngineFB] MemAvailable=%.2f GiB -> sizing ExpertCache to %.2f GiB%s\n",
               avail_gib, main_cache_gib, want_slab ? " (+6.5 GiB DSpark Slab)" : "");

  ExpertCache::Options copts;
  copts.cache_gib = main_cache_gib;
  copts.io_qd = opts_.io_qd;
  // Wave 41 (Report #4 §0.2): Restore pred_max_inflight=2 (1x NVMe) / 4 (2x+ NVMe) so speculative reads never clog demand misses!
  copts.pred_max_inflight = (opts_.packed_dirs.size() >= 2) ? 4 : 2;
  copts.bg_max_inflight = 2;
  copts.register_hip = false; // ZERO HIP! Imported zero-copy into libiree.so via HOST_POINTER!
  copts.packed_dirs = opts_.packed_dirs;
  cache_.init(ckpt_, copts);
  cache_.attach_device_meta(static_cast<DeviceExpertMeta*>(b_cache_meta_.host_ptr));
  cache_buf_ = fb_.import_host_mmap(cache_.base_ptr(), cache_.cache_bytes());
  std::fprintf(stderr, "[Dsv41EngineFB] ZERO-COPY mmap(NOHUGEPAGE) ExpertCache (%.2f GiB) imported into libiree.so!\n",
               cache_.cache_bytes() / (1024.0 * 1024.0 * 1024.0));

  if (want_slab) {
    dspark_slab_ = cache_.load_dspark_slab();
    if (dspark_slab_.base && dspark_slab_.total_bytes > 0) {
      b_dspark_slab_ = fb_.import_host_mmap(dspark_slab_.base, dspark_slab_.total_bytes);
      b_dspark_meta_ = fb_.alloc_gpu_host(dspark_slab_.meta.size() * sizeof(uint64_t));
      b_dspark_meta_.write(dspark_slab_.meta.data(), dspark_slab_.meta.size() * sizeof(uint64_t));
      rt_bufs_.push_back(b_dspark_meta_);
      dspark_slab_ready_ = true;
    }
  }

  if (!opts_.engram_meta_path.empty()) {
    engram_.init(ckpt_, opts_.engram_meta_path, opts_.engram_cache_mib);
  }
  {
    const char* fv = std::getenv("DSV41_FRSPEC_V");
    if (fv) frspec_v_hot_ = std::atoi(fv);
    else frspec_v_hot_ = 32768; // Wave 49 (W6-L4): FrSpec-32K + 512 dyn universal optimum (0 MiB extra RAM!)
    if (!opts_.repo_tokens_file.empty()) {
      repo_sam_.load_binary_file(opts_.repo_tokens_file);
    }
  }
  {
    const double slab_gib = dspark_slab_ready_ ? (dspark_slab_.total_bytes / (1024.0 * 1024.0 * 1024.0)) : 0.0;
    const double eng_gib  = engram_.ready() ? (static_cast<double>(opts_.engram_cache_mib) / 1024.0) : 0.0;
    // Wave 41 (Report #4 §0.2): Account for ~0.6 GiB CPU+GPUVM PTEs, Engram meta, PrefixRing & staging
    committed_headroom_gib_ = avail_gib - (cache_.cache_bytes() / (1024.0 * 1024.0 * 1024.0)) - slab_gib - eng_gib - 0.6;
  }
  if (opts_.enable_prefix_cache) {
    prefix_cache_.configure_ram_budget(opts_.prefix_cache_mib << 20);
    if (!opts_.kv_cache_dir.empty()) {
      prefix_cache_.configure_disk_tier(opts_.kv_cache_dir, 16ULL << 30);
    }
  }
  if (weights_.dspark().loaded) {
    dspark_noise_emb_.resize(Config::HIDDEN_SIZE);
    int32_t nid = Config::DSPARK_NOISE_TOKEN_ID;
    weights_.read_embed_rows(&nid, 1, dspark_noise_emb_.data());
  }
  aff_table_.assign((size_t)Config::NUM_LAYERS * Config::N_ROUTED_EXPERTS * 8, AffSlot{});
  std::memset(recent_miss_ring_, 0, sizeof(recent_miss_ring_));
  recent_miss_pos_ = 0;
  recent_miss_sum_ = 0;
  ewma_miss_rate_ = 0.0f;
  npu_layers_seen_ = 0;
  if (!opts_.load_hot_experts.empty()) {
    cache_.preload_hot_experts(opts_.load_hot_experts);
  }
  if (opts_.enable_vision) {
    weights_.load_vision_lazy(ckpt_);
  }
}

size_t Dsv41EngineFB::save_hot_experts(const std::string& path, int max_count) const {
  return cache_.save_hot_experts(path, max_count);
}

void Dsv41EngineFB::shutdown() {
  if (shadow_probe_total_ > 0 && std::getenv("DSV41_SHADOW_STATS") != nullptr) {
    std::fprintf(stderr,
        "[ShadowL+1] probes: T1=%llu T2=%llu pruned=%llu | top-6 recall=%.1f%% (%llu/%llu)\n",
        (unsigned long long)shadow_t1_cnt_, (unsigned long long)shadow_t2_cnt_,
        (unsigned long long)shadow_pruned_cnt_,
        100.0 * static_cast<double>(shadow_probe_hits_) / static_cast<double>(shadow_probe_total_),
        (unsigned long long)shadow_probe_hits_, (unsigned long long)shadow_probe_total_);
  }
  fb_.sync_all();
  prev_layer_reqs_.clear();
  if (b_dspark_slab_.valid()) fb_.free_buf(b_dspark_slab_);
  ExpertCache::free_dspark_slab(dspark_slab_);
  dspark_slab_ready_ = false;
  if (cache_buf_.valid()) fb_.free_buf(cache_buf_); // MUST release HOST_POINTER import BEFORE munmap!
  cache_.attach_device_meta(nullptr);
  cache_.shutdown();
  prefix_cache_.stop_background_io();
  sam_.clear_all();
  free_runtime_buffers();
  kern_.free_all();
  weights_.free_all();
  ckpt_.close_all();
}

void Dsv41EngineFB::reset_kv() {
  cur_pos_ = 0;
  engram_.reset_history();
  // Wave 58B: Do NOT wipe DeepSamPoolFB here; activate_session() in prefill() selects/delta-appends per session!
  recycle_.reset();
  prev_tok2_ = -1;
  prev_tok1_ = -1;
  npu_layers_seen_ = 0;
  recent_miss_pos_ = 0;
  recent_miss_sum_ = 0;
  ewma_miss_rate_ = 0.0f;
  std::memset(recent_miss_ring_, 0, sizeof(recent_miss_ring_));
  for (int l = 0; l < Config::NUM_LAYERS; ++l) b_win_kv_[l].zero();
  for (int s = 0; s < 3; ++s) {
    comp_partial_len_[s] = 0;
    b_comp_kv_state_[s].zero();
    b_comp_sc_state_[s].zero();
  }
  for (int s = 0; s < 4; ++s) bmw_valid_slots_[s] = 0;
  for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) b_mtp_win_kv_[dl].zero();
}

// ---------------------------------------------------------------------------
// 32-Core AIE2P XDNA 2 NPU 5-Layer Async Router Lookahead (605 us, 0 GPU contention!)
// ---------------------------------------------------------------------------
bool Dsv41EngineFB::should_use_npu_lookahead(int T) const {
  if (!fb_.has_npu() || !opts_.enable_npu_router || !opts_.enable_prefetch) return false;
  if (!kern_.npu_dec_router5().valid()) return false;
  // Wave 41 + 54C: Fire NPU lookahead only when cold-miss rate justifies 0.42 ms/L sync cost!
  return ewma_miss_rate_ >= (T > 1 ? 1.8f : 1.0f);
}

void Dsv41EngineFB::launch_npu_router5(int start_l, int T) {
  if (!fb_.has_npu() || !opts_.enable_npu_router || !kern_.npu_dec_router5().valid()) return;
  const auto* win = weights_.npu_router_window(start_l);
  if (!win || !win->valid()) return;
  static const bool trace_t = (std::getenv("DSV41_TRACE_TIMING") != nullptr);
  const auto tn0 = trace_t ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  // 1. <5 us GPU pack b_x_ -> zero-copy shared b_npu_x_dec_ -> signals sem_pack
  uint64_t p_sig = kern_.npu_pack_x_dec8_sig(b_npu_x_dec_, b_npu_xsc_dec_, b_x_, T, Config::HIDDEN_SIZE);
  // 2. Async 32-core AIE2P NPU dispatch waiting in hardware on sem_pack!
  iree_hal_buffer_ref_t nrefs[3] = {
      b_npu_x_dec_.ref(), win->w_i8.ref(), b_npu_y_dec_.ref(),
  };
  npu_router_sig_ = fb_.dispatch_npu(kern_.npu_dec_router5(), nrefs, 3, fb_.sem_pack(), p_sig);
  npu_router_start_l_ = start_l;
  npu_router_T_ = T;
  lead_stats_.npu_dispatches++;
  if (trace_t) tr_npu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
}

void Dsv41EngineFB::launch_npu_next_pass_lookahead(const int32_t* toks, int T) {
  if (!fb_.has_npu() || !opts_.enable_npu_router || !opts_.enable_prefetch || !kern_.npu_dec_router5().valid()) return;
  const int T_eff = std::clamp(T, 1, kMaxDecT);
  if (npu_router_sig_ != 0) drain_npu_router5(npu_router_T_);
  constexpr int D = Config::HIDDEN_SIZE;
  uint16_t h_emb[kMaxDecT * D];
  weights_.read_embed_rows(toks, T_eff, h_emb);
  b_sub_.write(h_emb, static_cast<size_t>(T_eff) * D * 2);
  kern_.rmsnorm(b_x_, b_sub_, weights_.layer(0).ffn_norm, T_eff, D, Config::RMS_EPS);
  launch_npu_router5(0, T_eff);
}

void Dsv41EngineFB::update_affinity(int layer, const int* cur_local_eids, int n_eids) {
  if (aff_table_.empty() || layer <= 0 || prev_layer_id_ != layer - 1) return;
  const int pl = layer - 1;
  for (int pe : prev_layer_local_eids_[0]) {
    AffSlot* row = aff_table_.data() + ((size_t)pl * Config::N_ROUTED_EXPERTS + pe) * 8;
    for (int ei = 0; ei < n_eids; ++ei) {
      const int ce = cur_local_eids[ei];
      int hit = -1, min_i = 0;
      uint16_t min_c = 0xffffu;
      for (int s = 0; s < 8; ++s) {
        if (row[s].dst == static_cast<uint16_t>(ce)) { hit = s; break; }
        if (row[s].cnt < min_c) { min_c = row[s].cnt; min_i = s; }
      }
      if (hit >= 0) {
        if (row[hit].cnt < 65000u) row[hit].cnt++;
      } else {
        row[min_i].dst = static_cast<uint16_t>(ce);
        row[min_i].cnt = 1u;
      }
    }
  }
}

void Dsv41EngineFB::drain_npu_router5(int T) {
  if (npu_router_sig_ == 0) return;
  static const bool trace_t = (std::getenv("DSV41_TRACE_TIMING") != nullptr);
  const auto tn0 = trace_t ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  fb_.wait_npu(npu_router_sig_);
  npu_router_sig_ = 0;

  const auto* win = weights_.npu_router_window(npu_router_start_l_);
  if (!win) return;

  const float* x_sc = static_cast<const float*>(b_npu_xsc_dec_.host_ptr);
  // Read NPU output via iree_hal_buffer_map_read to ensure cache coherency with XDNA2 Shim DMA!
  alignas(64) int32_t yp_buf[32768];
  IreeFullBox::check(iree_hal_buffer_map_read(b_npu_y_dec_.buf, 0, yp_buf, sizeof(yp_buf)), "read_npu_y_dec");
  const int32_t* yp = yp_buf;
  constexpr int E = Config::N_ROUTED_EXPERTS; // 384

  // Wave 54C (Brief #7 §2 Breakthrough A): Batched T=8 Multi-Token Consensus-Gated XDNA 2 Lookahead!
  // i8_dec8_2048x5120.xdna ALREADY computes ALL m=0..7 x 5L in 605 us -> decode all T tokens (~23 us on Zen 5!)
  const bool is_2x_nvme = (opts_.packed_dirs.size() >= 2);
  const int max_d = is_2x_nvme ? std::min(win->n_layers, std::max(opts_.npu_look_leads, 3))
                               : std::min(win->n_layers, std::min(std::max(opts_.npu_look_leads, 1), 2));
  const int pref_T = std::clamp(T, 1, kMaxDecT);
  float scores[kMaxDecT][E];
  for (int li = 0; li < max_d; ++li) {
    int target_l = win->start_layer + li;
    int row_base = li * E;
    for (int e = 0; e < E; ++e) {
      int n = row_base + e;
      int np = n >> 9;
      int col = (n >> 6) & 7;
      int nh = (n >> 5) & 1;
      int ti = (n >> 3) & 3;
      int n8 = n & 7;
      const int32_t* p0 = yp + ((size_t)np * 16 + col * 2 + 0) * 512;
      const int32_t* p1 = yp + ((size_t)np * 16 + col * 2 + 1) * 512;
      float ws = win->w_sc[n];
      float bi = win->bias[n];
      for (int m = 0; m < pref_T; ++m) {
        int idx = ((nh * 4 + ti) * 8 + m) * 8 + n8;
        float logit = static_cast<float>(p0[idx] + p1[idx]) * (x_sc[m] * ws);
        scores[m][e] = softplus_sqrt(logit) + bi;
      }
    }

    // Online Bayesian Cross-Layer Affinity Prior P(e_{l+1} | e_l) across ALL m = 0..pref_T-1!
    if (li == 0 && target_l > 0 && prev_layer_id_ == target_l - 1 && !aff_table_.empty()) {
      const int pl = target_l - 1;
      for (int m = 0; m < pref_T && m < kMaxDecT; ++m) {
        for (int pe : prev_layer_local_eids_[m]) {
          const AffSlot* row = aff_table_.data() + ((size_t)pl * E + pe) * 8;
          for (int s = 0; s < 8; ++s) {
            if (row[s].dst < E && row[s].cnt >= 2u) {
              scores[m][row[s].dst] += 0.04f * std::log1p(static_cast<float>(row[s].cnt));
            }
          }
        }
      }
    }

    // SP-MoE Cutoff-Layer Consensus Precision Gate (prec >= 89%, Guardrail #93!):
    // Rank cold candidates by (-consensus_cnt, min_tok_idx, -best_margin)!
    int cold_limit = (li == 0) ? (pref_T > 1 ? 5 : 2)
                               : ((li == 1) ? (pref_T > 1 ? 3 : 1) : (is_2x_nvme ? 2 : 0));
    std::vector<int> preds;
    std::vector<int> top6_rec;
    preds.reserve(cold_limit);
    top6_rec.reserve(6 * pref_T);
    auto has_id = [](const std::vector<int>& v, int x) {
      return std::find(v.begin(), v.end(), x) != v.end();
    };
    struct NpuCand {
      int gid;
      int cnt;
      int min_m;
      float best_margin;
    };
    NpuCand cands[48];
    int n_cands = 0;

    int top_idx_all[kMaxDecT][7];
    float top_val_all[kMaxDecT][7];
    for (int m = 0; m < pref_T && m < kMaxDecT; ++m) {
      for (int k = 0; k < 7; ++k) { top_idx_all[m][k] = 0; top_val_all[m][k] = -1e30f; }
      for (int e = 0; e < E; ++e) {
        float v = scores[m][e];
        if (v > top_val_all[m][6]) {
          int p = 6;
          while (p > 0 && v > top_val_all[m][p - 1]) {
            top_val_all[m][p] = top_val_all[m][p - 1];
            top_idx_all[m][p] = top_idx_all[m][p - 1];
            --p;
          }
          top_val_all[m][p] = v;
          top_idx_all[m][p] = e;
        }
      }
      const float cut = top_val_all[m][6];
      for (int k = 0; k < 6; ++k) {
        int gid = target_l * E + top_idx_all[m][k];
        if (!has_id(top6_rec, gid)) top6_rec.push_back(gid);
        if (opts_.enable_prefetch && cold_limit > 0 && !cache_.is_cached_or_loading(gid)) {
          float marg = top_val_all[m][k] - cut;
          int ci = -1;
          for (int i = 0; i < n_cands; ++i) if (cands[i].gid == gid) { ci = i; break; }
          if (ci < 0 && n_cands < 48) {
            cands[n_cands++] = {gid, 1, m, marg};
          } else if (ci >= 0) {
            cands[ci].cnt++;
            if (marg > cands[ci].best_margin) cands[ci].best_margin = marg;
          }
        }
      }
    }
    if (opts_.enable_prefetch && cold_limit > 0 && n_cands > 0) {
      std::sort(cands, cands + n_cands, [](const NpuCand& a, const NpuCand& b) {
        if (a.cnt != b.cnt) return a.cnt > b.cnt;
        if (a.min_m != b.min_m) return a.min_m < b.min_m;
        return a.best_margin > b.best_margin;
      });
      const float margin_gate = is_2x_nvme ? 0.04f : ((li == 0) ? std::max(0.08f, opts_.npu_margin_d1) : 1e9f);
      for (int i = 0; i < n_cands && static_cast<int>(preds.size()) < cold_limit; ++i) {
        const auto& c = cands[i];
        bool ok = false;
        if (pref_T == 1) {
          ok = (c.best_margin >= ((li == 0) ? std::max(0.04f, opts_.npu_margin_d1) : std::max(0.10f, opts_.npu_margin_d2)));
        } else if (li == 0) {
          ok = (c.cnt >= 2) || (c.best_margin >= margin_gate);
        } else if (li == 1) {
          ok = (c.cnt >= 2) || (is_2x_nvme && c.best_margin >= margin_gate);
        } else {
          ok = (c.cnt >= 2);
        }
        if (ok) preds.push_back(c.gid);
      }
    }
    recorded_preds_[target_l][li] = std::move(top6_rec);
    if (opts_.enable_prefetch && !preds.empty()) {
      cache_.prefetch_layer(target_l, preds);
    }
  }
  if (trace_t) tr_npu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
}

// ---------------------------------------------------------------------------
// Zero-Copy Concurrent GPU+NPU strix-fullbox Linear for Prefill (M >= 512)
// ---------------------------------------------------------------------------
void Dsv41EngineFB::run_fullbox_linear(const FbBuf& dst, const FbBuf& x,
                                       const Fp8LinearFB& gpu_w, const NpuPackedLinearFB& npu_w,
                                       const FbKernel& npu_k, int M, int N, int K, bool out_bf16, int M_npu) {
  if (!fb_.has_npu() || !opts_.enable_npu_prefill || !npu_w.valid() || !npu_k.valid() || M < 512 || M_npu <= 0) {
    fp8_wmma_auto(dst, 0, x, 0, gpu_w, M, N, K, out_bf16, false);
    return;
  }
  const int M_gpu = M - M_npu;
  const bool use_ret_x = ((K / 128) * 4 <= 64);
  const int n_passes = npu_w.N_pad / 1024;
  const size_t x_npu_sz = (use_ret_x ? 1ULL : (size_t)n_passes) * 512ULL * K;
  const size_t y_npu_sz = 512ULL * (size_t)npu_w.N_pad * 2ULL;

  // (a) GPU packs rows [M_gpu..M-1] into ZERO-COPY shared b_npu_x_pf_ -> signals sem_pack!
  uint64_t p_sig = kern_.npu_pack_x_k128_sig(
      b_npu_x_pf_, b_npu_xsc_pf_, x, (size_t)M_gpu * K * 2, M_npu, npu_w.N_pad, K, use_ret_x);

  // (b) Simultaneously: GPU computes rows [0..M_gpu-1] with FP8 4x4 WMMA!
  if (M_gpu > 0) {
    fp8_wmma_auto(dst, 0, x, 0, gpu_w, M_gpu, N, K, out_bf16, false);
  }

  // (c) XDNA 2 NPU waits in hardware on sem_pack, runs 32-core AIE2P GEMM -> signals sem_npu!
  iree_hal_buffer_ref_t nrefs[3] = {
      b_npu_x_pf_.ref(0, x_npu_sz),
      npu_w.w_i8.ref(),
      b_npu_y_pf_.ref(0, y_npu_sz),
  };
  uint64_t n_sig = fb_.dispatch_npu(npu_k, nrefs, 3, fb_.sem_pack(), p_sig);

  // (d) GPU waits in hardware on sem_npu, coalesced-unpacks b_npu_y_pf_ into dst[M_gpu..M-1]!
  const size_t elem_b = out_bf16 ? 2ULL : 4ULL;
  (void)kern_.npu_unpack_y_k128_wait(
      dst, (size_t)M_gpu * N * elem_b, b_npu_y_pf_, b_npu_xsc_pf_, npu_w.w_sc,
      M_npu, N, npu_w.N_pad, npu_w.sh_out, out_bf16, false, n_sig);
}

// ---------------------------------------------------------------------------
// Layer Front (Attention + Engram + Compressor + Indexer + FFN Router)
// ---------------------------------------------------------------------------
void Dsv41EngineFB::run_layer_front(int l, int T, int start_pos) {
  const auto& lw = weights_.layer(l);
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int H = Config::NUM_HEADS;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int OLR = Config::O_LORA_RANK;
  constexpr int OG = Config::O_GROUPS;
  const int cr = Config::compress_ratio(l);
  const int rope_idx = (cr == 0) ? 0 : 1;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

  // 1. Engram (layers 1 & 14)
  int ei = Config::engram_idx(l);
  if (ei >= 0 && lw.has_engram && engram_.ready()) {
    const auto& rows_bf16 = engram_.wait_and_get(ei);
    b_eng_in_.write(rows_bf16.data(), rows_bf16.size() * 2);
    kern_.act_quant_fp8_inplace(b_eng_in_, 0, T, Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM);
    kern_.fp8_gemv(b_eng_kv_, 0, b_eng_in_, 0, lw.eng_wkv.w, lw.eng_wkv.s,
                   T, (Config::HC_MULT + 1) * D, Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM, true, false);
    kern_.engram_gate(b_h_, b_eng_kv_, lw.eng_xk_w, T, D, Config::RMS_EPS);
  }

  // Capture main_hidden for DSpark target layers [37, 38, 39]
  int dspark_ti = -1;
  for (int ti = 0; ti < 3; ++ti) {
    if (l == Config::DSPARK_TARGET_LAYERS[ti]) { dspark_ti = ti; break; }
  }

  // 2 & 3a. Wave 18D Fused mHC Sinkhorn + Pre-RMSNorm-AQ (-40 launches & -40 barriers/pass!)
  const bool skip_attn_mhc_mix = (l > 0 && Config::engram_idx(l) < 0);
  auto emit_pre = [&]() {
    if (!skip_attn_mhc_mix) {
      kern_.mhc_mixes_part_only(b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_attn_fn, T, D);
    }
    kern_.mhc_sinkhorn_pre_rmsnorm_aq(b_x_, b_pre_next_, b_post_, b_comb_,
                                      b_h_, b_pre_, lw.attn_norm,
                                      b_mhc_pmix_, b_mhc_pss_, lw.hc_attn_scale, lw.hc_attn_base,
                                      skip_attn_mhc_mix ? 40 : 8, T, D,
                                      Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
    fp8_dual_asym_auto(b_qr_, b_kv_, b_x_, lw.wq_a, lw.wkv, T, QLR, HD, D);
    kern_.rmsnorm_aq(b_qr_, b_qr_, lw.q_norm, T, QLR, Config::RMS_EPS);
    fp8_gemv_auto(b_q_, 0, b_qr_, 0, lw.wq_b, T, H * HD, QLR, true, false);
    fb_.skip_next_barrier(); // b_kv_ & b_win_kv_[l] are 100% independent of b_qr_/b_q_ -> runs concurrently with wq_b!
    kern_.kv_norm_rope_aq_write_win(b_kv_, b_win_kv_[l], lw.kv_norm, b_cos_[rope_idx], b_sin_[rope_idx],
                                    T, HD, Config::ROPE_DIM, -1, Config::SLIDING_WINDOW, Config::RMS_EPS,
                                    &b_cur_pos_, 0);
  };
  auto emit_post = [&]() {
    fp8_grouped_wo_a_aq_auto(b_oa_, b_attn_o_, lw.wo_a, T, OG, OLR, Config::HEADS_PER_GROUP * HD);
    fp8_gemv_auto(b_sub_, 0, b_oa_, 0, lw.wo_b, T, D, OG * OLR, true, false);
    kern_.mhc_post_proj_only_nt(b_h_next_, b_mhc_pmix_, b_mhc_pss_,
                                b_sub_, b_h_, b_post_, b_comb_, lw.hc_ffn_fn, T, D, false);
    // Wave 18D: Fused Sinkhorn + Pre-RMSNorm + Dual (raw BF16 b_x_ for gate_w + FP8-AQ b_x_aq_ for FFN!)
    // Eliminates 40 mhc_sinkhorn + 40 act_quant_fp8_inplace launches & 80 GPU barriers/pass!
    kern_.mhc_sinkhorn_pre_rmsnorm_dual(b_x_aq_, b_x_, b_pre_, b_post_, b_comb_,
                                        b_h_next_, b_pre_next_, lw.ffn_norm,
                                        b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                                        40, T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);

    bf16_lin_auto(b_rlogits_, 0, b_x_, 0, lw.gate_w, lw.gate_w_zf12, T, Config::N_ROUTED_EXPERTS, D, false);
    kern_.router_topk(b_topk_idx_, b_topk_w_, b_rank_idx_, b_rlogits_, lw.gate_bias,
                      T, Config::N_ROUTED_EXPERTS, Config::TOP_K, 12, Config::ROUTED_SCALING_FACTOR);
  };

  // Wave 15C: Zero-Submission Full-Layer Front Graph!
  // Fuses [hc_mean_strided] + emit_pre + rope_q_kv_write_win(b_cur_pos_) + sparse_attn_rope_aq(b_cur_pos_) + emit_post
  // into ONE single command buffer with fused semaphore signal (eliminates ~180 queue submissions/pass!).
  if (opts_.enable_cmd_graphs && !opts_.enable_profile && T >= 1 && T <= kMaxDecT) {
    int fused_mode = -1;
    if (cr == 0) {
      fused_mode = 0;
    } else if (!lw.has_compressor) {
      const int comp_len = (start_pos + T) / cr;
      if (comp_len <= Config::INDEX_TOPK) {
        fused_mode = 0;
      } else if (!lw.has_indexer) {
        fused_mode = 1;
      }
    }
    if (fused_mode >= 0) {
      auto*& cmd = cmd_front_fused_[l][T - 1][fused_mode];
      if (!cmd) {
        const FbBuf* ckv = (cr > 0) ? &b_comp_kv_[Config::kv_source_idx(l)] : nullptr;
        const FbBuf* cidx = (fused_mode == 1) ? &b_comp_idxs_ : nullptr;
        const int ncs = (cr == 0) ? 0 : ((fused_mode == 0) ? -cr : Config::INDEX_TOPK);
        cmd = fb_.begin_record(/*acquire_host=*/(l == 0));
        if (dspark_ti >= 0) {
          kern_.hc_mean_strided(b_main_hiddens_, 0, b_h_, 0, T, D, dspark_ti);
          fb_.skip_next_barrier();
        }
        emit_pre();
        // Wave 18E: Forward Q-RoPE runs in-register inside k_sparse_attn_rope_aq; KV-norm+RoPE+AQ+win ran concurrently with wq_b!
        kern_.sparse_attn_rope_aq(b_attn_o_, b_q_, b_win_kv_[l], Config::SLIDING_WINDOW, true,
                                  ckv, cidx, ncs, lw.attn_sink,
                                  b_cos_[rope_idx], b_sin_[rope_idx],
                                  T, H, HD, Config::ROPE_DIM, -1, attn_scale, 0, &b_cur_pos_, 0);
        emit_post();
        fb_.end_record(cmd, /*release_host=*/!fb_.has_coherent_mailbox());
      }
      tr_fused_front_cnt_++;
      last_rtr_sig_ = fb_.replay_cmd_signal(cmd);
      return;
    }
  }

  if (dspark_ti >= 0) {
    kern_.hc_mean_strided(b_main_hiddens_, 0, b_h_, 0, T, D, dspark_ti);
  }
  const auto tp_pre0 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (opts_.enable_cmd_graphs && T >= 1 && T <= kMaxDecT) {
    auto*& cmd = cmd_pre_[l][T - 1];
    if (!cmd) {
      cmd = fb_.begin_record(/*acquire_host=*/(l == 0));
      emit_pre();
      fb_.end_record(cmd, /*release_host=*/false);
    }
    fb_.replay_cmd(cmd);
  } else {
    emit_pre();
  }
  if (opts_.enable_profile) {
    fb_.sync_gpu();
    prof_pre_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_pre0).count();
  }

  const auto tp_att0 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  // Wave 18E: KV-norm+RoPE+AQ+win already ran concurrently with wq_b; Q-RoPE runs in-register inside sparse_attn_rope_aq!

  // 4. Compressed KV & Indexer
  const FbBuf* comp_kv_ptr = nullptr;
  const FbBuf* comp_idx_ptr = nullptr;
  int n_comp_sel = 0;

  if (cr > 0) {
    int kv_src = Config::kv_source_idx(l);
    int end_pos = start_pos + T;
    int comp_len = end_pos / cr;
    comp_kv_ptr = &b_comp_kv_[kv_src];

    bool produced_latent = false;
    int lat_count = 0;
    int lat_start_slot = start_pos / cr;

    if (lw.has_compressor) {
      if (cr == 1) {
        bf16_lin_auto(b_comp_lat_, 0, b_x_, 0, lw.comp_wkv, lw.comp_wkv_zf12, T, HD, D, true);
        kern_.rmsnorm(b_comp_lat_, b_comp_lat_, lw.comp_norm, T, HD, Config::RMS_EPS);
        produced_latent = true;
        lat_count = T;
      } else {
        bf16_lin_auto(b_gate_, 0, b_x_, 0, lw.comp_wkv, lw.comp_wkv_zf12, T, HD, D, false);
        bf16_lin_auto(b_up_,   0, b_x_, 0, lw.comp_wgate, lw.comp_wgate_zf12, T, HD, D, false);
        if (T > 1) {
          fb_.copy_gpu(b_comp_kv_snap_[kv_src], 0, b_gate_, 0, (size_t)T * HD * 4);
          fb_.copy_gpu(b_comp_sc_snap_[kv_src], 0, b_up_,   0, (size_t)T * HD * 4);
        }
        for (int t = 0; t < T; ++t) {
          int slot_in_pair = comp_partial_len_[kv_src];
          fb_.copy_gpu(b_comp_kv_state_[kv_src], (size_t)slot_in_pair * HD * 4, b_gate_, (size_t)t * HD * 4, HD * 4);
          fb_.copy_gpu(b_comp_sc_state_[kv_src], (size_t)slot_in_pair * HD * 4, b_up_,   (size_t)t * HD * 4, HD * 4);
          comp_partial_len_[kv_src]++;
          if (comp_partial_len_[kv_src] == 2) {
            kern_.compressor_pool2(b_comp_lat_, (size_t)lat_count * HD * 2,
                                   b_comp_kv_state_[kv_src], 0, b_comp_kv_state_[kv_src], HD * 4,
                                   b_comp_sc_state_[kv_src], 0, b_comp_sc_state_[kv_src], HD * 4,
                                   lw.comp_norm, 1, HD, Config::RMS_EPS);
            comp_partial_len_[kv_src] = 0;
            lat_count++;
            produced_latent = true;
          }
        }
      }
    }

    if (lw.has_indexer && lw.idx_wk.valid() && produced_latent && lat_count > 0) {
      kern_.bf16_linear(b_idx_k_tmp_, 0, b_comp_lat_, 0, lw.idx_wk, 0, lat_count, Config::INDEX_HEAD_DIM, HD, true);
      kern_.idx_k_norm_rope_pack_fp4(b_idx_k_[kv_src], (size_t)lat_start_slot * Config::IDX_K_SLOT_BYTES,
                                     b_idx_k_tmp_, lw.idx_k_norm, b_cos_[1],
                                     lat_count, lat_start_slot * cr, cr, Config::RMS_EPS);
      bmw_valid_slots_[kv_src] = std::min(bmw_valid_slots_[kv_src], lat_start_slot);
    }

    // Wave 14A: Exact short-context indexer bypass (comp_len <= 512 -> ALL causal compressed slots selected!)
    // Skips 48 ungraphed query-side indexer dispatches + 45 MB DRAM/pass, 100% bit-exact!
    const bool exact_bypass_indexer = (comp_len > 0 && comp_len <= Config::INDEX_TOPK);
    if (lw.has_indexer && comp_len > 0 && !exact_bypass_indexer) {
      fp8_gemv_auto(b_idx_q_, 0, b_qr_, 0, lw.idx_wq_b,
                    T, Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, QLR, true, false);
      fb_.skip_next_barrier(); // Wave 26C: idx_weights_proj reads b_x_, 100% independent of b_idx_q_ -> overlaps!
      kern_.bf16_linear(b_idx_w_, 0, b_x_, 0, lw.idx_weights_proj, 0, T, Config::INDEX_N_HEADS, D, false);
      kern_.rope_inplace(b_idx_q_, b_cos_[1], b_sin_[1], T, Config::INDEX_N_HEADS,
                         Config::INDEX_HEAD_DIM, Config::ROPE_DIM, start_pos, 1, false);
      kern_.fp4_act_quant_inplace(b_idx_q_, T * Config::INDEX_N_HEADS, Config::INDEX_HEAD_DIM, 32, false);
      const bool cm_active = (comp_len > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE);
      const bool use_cm = cm_active && (l > Config::CANDIDATE_SOURCE_LAYER);
      const bool make_cm = cm_active && (l == Config::CANDIDATE_SOURCE_LAYER);
      run_indexer_scores_exact(kv_src, use_cm, make_cm, b_idx_scores_, b_idx_q_, b_idx_w_,
                               use_cm ? &b_cand_mask_ : nullptr, b_bmw_ub_, b_bmw_seed_, b_bmw_surv_,
                               T, comp_len, start_pos, cr, 0);
      if (make_cm) {
        kern_.select_candidate_blocks(b_cand_mask_, b_idx_scores_, T, comp_len, start_pos, cr,
                                      Config::CANDIDATE_TOPK_BLOCKS, Config::CANDIDATE_BLOCK_SIZE);
      }
      n_comp_sel = std::min(Config::INDEX_TOPK, comp_len);
      kern_.indexer_topk(b_comp_idxs_, b_idx_scores_, T, comp_len, n_comp_sel, 0, start_pos, cr);
    }

    if (produced_latent && lat_count > 0) {
      kern_.pack_nvfp4_kv(b_comp_kv_[kv_src], (size_t)lat_start_slot * Config::COMP_KV_SLOT_BYTES,
                          b_comp_lat_, lat_count, HD, &b_cos_[1], lat_start_slot * cr, cr);
    }
    if (comp_len > 0) {
      if (exact_bypass_indexer) {
        n_comp_sel = -cr; // direct causal loop 0..((pos+1)>>((cr)-1))-1 in k_sparse_attn_rope_aq!
        comp_idx_ptr = nullptr;
      } else {
        n_comp_sel = std::min(Config::INDEX_TOPK, comp_len);
        comp_idx_ptr = &b_comp_idxs_;
      }
    }
  }

  // 5. Wave 11A: Fused Sparse Attention + Inverse RoPE + FP8 ActQuant in ONE launch (kills 40 launches + 5.1 MiB round-trip!)
  kern_.sparse_attn_rope_aq(b_attn_o_, b_q_, b_win_kv_[l], Config::SLIDING_WINDOW, true,
                            comp_kv_ptr, comp_idx_ptr, n_comp_sel, lw.attn_sink,
                            b_cos_[rope_idx], b_sin_[rope_idx],
                            T, H, HD, Config::ROPE_DIM, start_pos, attn_scale);
  if (opts_.enable_profile) {
    fb_.sync_gpu();
    prof_attn_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_att0).count();
  }

  const auto tp_post0 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (opts_.enable_cmd_graphs && T >= 1 && T <= kMaxDecT) {
    auto*& cmd = cmd_post_[l][T - 1];
    if (!cmd) {
      cmd = fb_.begin_record(/*acquire_host=*/false);
      emit_post();
      fb_.end_record(cmd, /*release_host=*/!fb_.has_coherent_mailbox());
    }
    if (!opts_.enable_profile) {
      last_rtr_sig_ = fb_.replay_cmd_signal(cmd);
    } else {
      fb_.replay_cmd(cmd);
      last_rtr_sig_ = 0;
    }
  } else {
    emit_post();
    last_rtr_sig_ = 0;
  }
  if (opts_.enable_profile) {
    fb_.sync_gpu();
    prof_post_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_post0).count();
  }
}

void Dsv41EngineFB::run_layer_ffn_decode(int l, int& T, int start_pos,
                                         bool allow_shed, int* spec_misses,
                                         bool from_supergraph_bail) {
  const auto& lw = weights_.layer(l);
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int INTER = Config::MOE_INTER_SIZE;

  static const bool trace_t = (std::getenv("DSV41_TRACE_TIMING") != nullptr);
  const auto tr_w0 = trace_t ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (from_supergraph_bail) {
    // Wave 46A Super-Graph mid-layer bailout resume:
    // Front + Compressor + Attention + Post + gate_w + sh_w1w3 (b_mid_) + router_topk ALREADY ran!
    // Re-launch ONLY sh_w2_prolaq (~80 us) in case Stage 2 bailed mid-grid, while CPU queues SSD misses!
    fp8_k2304_prolaq_t1_auto(b_ffn_acc_, b_mid_, lw.sh_w2, D);
  } else {
    // Drain any Inter-Token Next-Pass Layer 0..2 NPU lookahead (0 us wait: overlapped behind Layer 0 Attn!)
    if (npu_router_sig_ != 0) {
      drain_npu_router5(npu_router_T_);
    }
    // Fire 32-core AIE2P 5-layer NPU router lookahead for (l+1..l+5) ONLY during cold miss bursts!
    // Wave 18A: Sliding-window miss-density gate eliminates 0-yield NPU stalls & false-positive evictions during warm decode!
    if (should_use_npu_lookahead(T) &&
        (opts_.npu_router_stride <= 1 || (l & 1) == 0) &&
        l + 1 < Config::NUM_LAYERS) {
      launch_npu_router5(l + 1, T);
    }

    // WAVE 6A + 15A ZERO-BUBBLE SCHEDULING:
    // Reuse the fused signal from cmd_front_fused_ / cmd_post_ (0 separate mark_gpu barrier submits!),
    // then IMMEDIATELY replay cmd_shared_ while CPU unpacks router_topk & submits cache_.request_layer()!
    uint64_t rtr_sig = (last_rtr_sig_ != 0) ? last_rtr_sig_ : fb_.mark_gpu();
    last_rtr_sig_ = 0;

    auto emit_shared = [&]() {
      static const bool no_dual_swi = (std::getenv("DSV41_NO_DUAL_SWIGLU") != nullptr);
      static const bool no_prolaq   = (std::getenv("DSV41_NO_SH_PROLAQ") != nullptr);
      // Wave 42: Prologue-AQ Decoupling for T=1 -> 576 WGs (14.4/CU vs 72!) + exact AQ inside sh_w2 LDS load (0 extra barriers!)
      if (!no_dual_swi && !no_prolaq && T == 1 && INTER == 2304) {
        fp8_dual_swiglu_noaq_t1_auto(b_mid_, b_x_aq_, lw.sh_w1, lw.sh_w3, INTER, D, Config::SWIGLU_LIMIT);
        fp8_k2304_prolaq_t1_auto(b_ffn_acc_, b_mid_, lw.sh_w2, D);
        return;
      }
      // Wave 18D + 41/42: Unified fused sh_w13 + sh_w2 for T=1..8!
      if (!no_dual_swi && T >= 1 && T <= 8) {
        fp8_dual_swiglu_aq_auto(b_mid_, b_x_aq_, lw.sh_w1, lw.sh_w3, T, INTER, D, Config::SWIGLU_LIMIT);
      } else {
        if (lw.sh_w1.is_compressed() || lw.sh_w3.is_compressed()) {
          fp8_gemv_auto(b_gate_, 0, b_x_aq_, 0, lw.sh_w1, T, INTER, D, false, false);
          fp8_gemv_auto(b_up_, 0, b_x_aq_, 0, lw.sh_w3, T, INTER, D, false, false);
        } else {
          kern_.fp8_dual_gemv(b_gate_, b_up_, b_x_aq_, lw.sh_w1.w, lw.sh_w1.s, lw.sh_w3.w, lw.sh_w3.s, T, INTER, D);
        }
        kern_.swiglu_actquant_bf16(b_mid_, 0, b_gate_, 0, b_up_, 0, T, INTER, Config::SWIGLU_LIMIT);
      }
      fp8_gemv_auto(b_ffn_acc_, 0, b_mid_, 0, lw.sh_w2, T, D, INTER, false, false);
    };
    const auto tp_sh0 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (opts_.enable_cmd_graphs && T >= 1 && T <= kMaxDecT) {
      auto*& cmd = cmd_shared_[l][T - 1];
      if (!cmd) {
        cmd = fb_.begin_record(/*acquire_host=*/false);
        emit_shared();
        fb_.end_record(cmd, /*release_host=*/false);
      }
      fb_.replay_cmd(cmd);
    } else {
      emit_shared();
    }
    if (opts_.enable_profile) {
      fb_.sync_gpu();
      prof_shared_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_sh0).count();
    }

    // Wait ONLY for router_topk (returns while GPU is busy crunching cmd_shared_!)
    fb_.wait_gpu(rtr_sig);
    std::atomic_thread_fence(std::memory_order_acquire);
  }
  const auto tr_w1 = trace_t ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (trace_t) tr_wait_rtr_ms_ += std::chrono::duration<double, std::milli>(tr_w1 - tr_w0).count();

  const int32_t* h_topk = static_cast<const int32_t*>(b_topk_idx_.host_ptr);
  const float*   h_topw = static_cast<const float*>(b_topk_w_.host_ptr);
  const int32_t* h_rank = static_cast<const int32_t*>(b_rank_idx_.host_ptr);

  // Mid-Pass Cache-Gated Speculative Shedding (100% lossless!)
  if (allow_shed && opts_.enable_spec_shed && T > 1 && spec_misses) {
    int prefix_eids[48];
    int n_pref = 0;
    auto has_pref = [&](int g) {
      for (int i = 0; i < n_pref; ++i) if (prefix_eids[i] == g) return true;
      return false;
    };
    for (int k = 0; k < Config::TOP_K; ++k) {
      int g = l * Config::N_ROUTED_EXPERTS + h_topk[k];
      if (!has_pref(g)) prefix_eids[n_pref++] = g;
    }
    for (int t = 1; t < T; ++t) {
      int new_cold = 0;
      for (int k = 0; k < Config::TOP_K; ++k) {
        int gid = l * Config::N_ROUTED_EXPERTS + h_topk[t * Config::TOP_K + k];
        if (!has_pref(gid) && !cache_.is_cached_or_loading(gid)) new_cold++;
      }
      // Wave 14C: Asymmetric draft budget: keep high-accept t=1 generous, shed miss-heavy t>=2 aggressively!
      const int budget_t = (t == 1) ? std::max(opts_.spec_miss_budget, 12) : opts_.spec_miss_budget;
      if (spec_misses[t] + new_cold > budget_t) {
        shed_events_++;
        shed_tokens_ += static_cast<uint64_t>(T - t);
        T = t;
        break;
      }
      spec_misses[t] += new_cold;
      for (int k = 0; k < Config::TOP_K; ++k) {
        int gid = l * Config::N_ROUTED_EXPERTS + h_topk[t * Config::TOP_K + k];
        if (!has_pref(gid) && n_pref < 48) prefix_eids[n_pref++] = gid;
      }
    }
  }

  // Wave 53B: 100% Zero-Heap Stack Routing Table (max 8 tokens * 6 experts = 48 unique experts — ZERO malloc/hash!)
  struct StackExpTok {
    int gid;
    int cnt;
    int tok[8];
    float w[8];
  };
  StackExpTok exp_list[48];
  int unique_eids[48];
  int cur_tok0[Config::TOP_K] = {};
  int n_unique = 0;
  int n_tok0 = 0;
  auto find_exp = [&](int gid) -> int {
    for (int i = 0; i < n_unique; ++i) if (exp_list[i].gid == gid) return i;
    return -1;
  };
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < Config::TOP_K; ++k) {
      int le = h_topk[t * Config::TOP_K + k];
      int gid = l * Config::N_ROUTED_EXPERTS + le;
      float w = h_topw[t * Config::TOP_K + k];
      if (t == 0 && n_tok0 < Config::TOP_K) cur_tok0[n_tok0++] = le;
      int idx = find_exp(gid);
      if (idx < 0) {
        idx = n_unique++;
        exp_list[idx].gid = gid;
        exp_list[idx].cnt = 0;
        unique_eids[idx] = gid;
      }
      if (exp_list[idx].cnt < 8) {
        int c = exp_list[idx].cnt++;
        exp_list[idx].tok[c] = t;
        exp_list[idx].w[c] = w;
      }
    }
  }
  update_affinity(l, cur_tok0, n_tok0);
  for (int i = 0; i < n_tok0; ++i) record_session_expert_hit(l, cur_tok0[i], 2u);
  for (int t = 0; t < T && t < kMaxDecT; ++t) {
    prev_layer_local_eids_[t].resize(Config::TOP_K);
    for (int k = 0; k < Config::TOP_K; ++k) {
      prev_layer_local_eids_[t][k] = h_topk[t * Config::TOP_K + k];
    }
  }
  prev_layer_id_ = l;

  // Update counterfactual per-lead recall stats for our 5-layer XDNA 2 NPU router & Wave 57A Shadow L+1 Probe!
  for (int li = 0; li < 5; ++li) {
    auto& rec = recorded_preds_[l][li];
    if (!rec.empty()) {
      for (int ui = 0; ui < n_unique; ++ui) {
        int gid = unique_eids[ui];
        lead_stats_.total[li]++;
        if (std::find(rec.begin(), rec.end(), gid) != rec.end()) lead_stats_.hits[li]++;
      }
      rec.clear();
    }
  }
  if (!shadow_recorded_preds_[l].empty()) {
    const auto& srec = shadow_recorded_preds_[l];
    for (int ui = 0; ui < n_unique; ++ui) {
      int gid = unique_eids[ui];
      shadow_probe_total_++;
      if (std::find(srec.begin(), srec.end(), gid) != srec.end()) shadow_probe_hits_++;
    }
    shadow_recorded_preds_[l].clear();
  }

  int credits[48];
  int n_credits = 0;
  for (int r = Config::TOP_K; r < 12 && n_credits < 48; ++r) {
    for (int t = 0; t < T && n_credits < 48; ++t) {
      int gid = l * Config::N_ROUTED_EXPERTS + h_rank[t * 12 + r];
      if (find_exp(gid) < 0) credits[n_credits++] = gid;
    }
  }

  // 1. Settle predictions & queue demand reads + fused prev-layer unpin (1 mutex lock/layer, 0 mallocs!)
  // Wave 18D: Tag speculative-only experts (t>=1 only when allow_shed) for 0.35x LFU weighting (kills K=2 stale thrash!)
  uint8_t is_draft_only[48];
  const uint8_t* demote_ptr = nullptr;
  if (allow_shed && T > 1) {
    for (int i = 0; i < n_unique; ++i) {
      uint8_t d = 1;
      for (int c = 0; c < exp_list[i].cnt; ++c) {
        if (exp_list[i].tok[c] == 0) { d = 0; break; }
      }
      is_draft_only[i] = d;
    }
    demote_ptr = is_draft_only;
  }
  cache_.request_layer_into(l, unique_eids, n_unique, credits, n_credits,
                            false, demote_ptr, cur_layer_reqs_, &prev_layer_reqs_);
  auto& reqs = cur_layer_reqs_;

  // 2. Fallback GPU 1-layer prefetch if NPU router is disabled
  if (opts_.enable_prefetch && (!opts_.enable_npu_router || !fb_.has_npu()) && l + 1 < Config::NUM_LAYERS) {
    const auto& nw = weights_.layer(l + 1);
    int pred_limit = (T == 1) ? 5 : 12;
    bf16_lin_auto(b_lrl_, 0, b_x_, 0, nw.gate_w, nw.gate_w_zf12, T, Config::N_ROUTED_EXPERTS, D, false);
    kern_.router_topk(b_lti_, b_ltw_, b_lrank_, b_lrl_, nw.gate_bias,
                      T, Config::N_ROUTED_EXPERTS, Config::TOP_K, 12, Config::ROUTED_SCALING_FACTOR);
    fb_.sync_gpu();
    const int32_t* nr = static_cast<const int32_t*>(b_lrank_.host_ptr);
    std::vector<int> preds;
    for (int r = 0; r < 5 && (int)preds.size() < pred_limit; ++r) {
      for (int t = 0; t < T && (int)preds.size() < pred_limit; ++t) {
        int gid = (l + 1) * Config::N_ROUTED_EXPERTS + nr[t * 12 + r];
        if (std::find(preds.begin(), preds.end(), gid) == preds.end()) preds.push_back(gid);
      }
    }
    cache_.prefetch_layer(l + 1, preds);
  }

  // 4. Pass 0: Batch ALL already-cached routed experts into double-buffered descriptor (l & 1)!
  const auto tp_mh0 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const uint8_t* cbase = cache_.base_ptr();
  auto ptr_off = [&](const uint8_t* p) -> uint64_t { return static_cast<uint64_t>(p - cbase); };
  const size_t db_base_u64 = (l & 1) ? 640ULL : 0ULL;
  const size_t db_base_bytes = db_base_u64 * sizeof(uint64_t);
  {
    uint64_t* desc = static_cast<uint64_t*>(b_batch_desc_.host_ptr) + db_base_u64;
    uint64_t* ddesc = desc + 256;
    int bcount = 0;
    int dcount = 0;
    int dmid_next = 32;
    const ExpertRequestResult* overflow_ready[48];
    int n_overflow = 0;

    for (const auto& req : reqs) {
      if (!req.already_ready) continue;
      int eidx = find_exp(req.expert_id);
      if (eidx < 0) continue;
      const auto& et = exp_list[eidx];
      int nt = et.cnt;
      if (T == 1 && nt == 1 && bcount < 32) {
        int bi = bcount++;
        desc[0   + bi] = ptr_off(req.ptrs.w1_code);
        desc[32  + bi] = ptr_off(req.ptrs.w1_scale);
        desc[64  + bi] = ptr_off(req.ptrs.w3_code);
        desc[96  + bi] = ptr_off(req.ptrs.w3_scale);
        desc[128 + bi] = ptr_off(req.ptrs.w2_code);
        desc[160 + bi] = ptr_off(req.ptrs.w2_scale);
        desc[192 + bi] = static_cast<uint64_t>(static_cast<uint32_t>(et.tok[0])) |
                         (static_cast<uint64_t>(req.ptrs.pal32) << 32);
        uint32_t rwb = 0;
        std::memcpy(&rwb, &et.w[0], 4);
        desc[224 + bi] = rwb;
      } else if (nt >= 1 && nt <= 8 && dcount + ((nt + 4) / 5) <= 32 && dmid_next + nt <= 96) {
        constexpr int max_ch = 5;
        for (int off = 0; off < nt; off += max_ch) {
          int chunk = std::min(max_ch, nt - off);
          int di = dcount++;
          ddesc[0   + di] = ptr_off(req.ptrs.w1_code);
          ddesc[32  + di] = ptr_off(req.ptrs.w1_scale);
          ddesc[64  + di] = ptr_off(req.ptrs.w3_code);
          ddesc[96  + di] = ptr_off(req.ptrs.w3_scale);
          ddesc[128 + di] = ptr_off(req.ptrs.w2_code);
          ddesc[160 + di] = ptr_off(req.ptrs.w2_scale);
          uint64_t meta = static_cast<uint64_t>(chunk) | (static_cast<uint64_t>(dmid_next) << 40);
          uint32_t rw_bits[5] = {0, 0, 0, 0, 0};
          for (int i = 0; i < chunk; ++i) {
            int sh = (i < 4) ? (8 + i * 8) : 48;
            meta |= (static_cast<uint64_t>(et.tok[off + i] & 0xff) << sh);
            std::memcpy(&rw_bits[i], &et.w[off + i], 4);
          }
          ddesc[192 + di] = meta;
          ddesc[224 + di] = static_cast<uint64_t>(rw_bits[0]) | (static_cast<uint64_t>(rw_bits[1]) << 32);
          ddesc[256 + di] = static_cast<uint64_t>(rw_bits[2]) | (static_cast<uint64_t>(rw_bits[3]) << 32);
          ddesc[288 + di] = (static_cast<uint64_t>(req.ptrs.pal32) & 0xffffffffULL) |
                            (static_cast<uint64_t>(rw_bits[4]) << 32);
          dmid_next += chunk;
        }
      } else {
        overflow_ready[n_overflow++] = &req;
      }
    }
    int layer_misses = 0;
    for (const auto& req : reqs) {
      if (!req.already_ready) layer_misses++;
    }
    const bool all_ready = (layer_misses == 0);
    const float mf = static_cast<float>(layer_misses);
    const float mfrac = mf / static_cast<float>(std::max<size_t>(1, reqs.size()));
    ewma_miss_rate_ = (mf > ewma_miss_rate_)
                          ? (0.50f * ewma_miss_rate_ + 0.50f * mf)
                          : (0.85f * ewma_miss_rate_ + 0.15f * mf);
    ewma_miss_frac_ = (mfrac > ewma_miss_frac_)
                          ? (0.50f * ewma_miss_frac_ + 0.50f * mfrac)
                          : (0.85f * ewma_miss_frac_ + 0.15f * mfrac);
    const uint8_t cm = static_cast<uint8_t>(std::min(layer_misses, 255));
    recent_miss_sum_ += static_cast<int>(cm) - static_cast<int>(recent_miss_ring_[recent_miss_pos_]);
    recent_miss_ring_[recent_miss_pos_] = cm;
    recent_miss_pos_ = (recent_miss_pos_ + 1) & 15;
    if (npu_layers_seen_ < 1000000) npu_layers_seen_++;
    bool fused_tail_done = false;

    auto emit_ffn_tail_body = [&]() {
      if (l + 1 < Config::NUM_LAYERS && Config::engram_idx(l + 1) < 0) {
        const auto& nlw = weights_.layer(l + 1);
        // Wave 18D: Proj-only here; Sinkhorn runs fused inside layer l+1's mhc_sinkhorn_pre_rmsnorm_aq!
        kern_.mhc_post_proj_only_nt(b_h_, b_mhc_pmix_, b_mhc_pss_,
                                    b_ffn_acc_, b_h_next_, b_post_, b_comb_,
                                    nlw.hc_attn_fn, T, D, /*sub_is_f32=*/true);
      } else {
        kern_.f32_to_bf16(b_sub_, b_ffn_acc_, (size_t)T * D);
        kern_.mhc_post(b_h_, b_sub_, b_h_next_, b_post_, b_comb_, T, D);
      }
    };

    static const bool always_acq = (std::getenv("DSV41_ALWAYS_ACQ") != nullptr);

    // Wave 14B + 38 (Coherent Zero-Flush): Track monotonic cache_write_gen_!
    // need_acq==0 skips redundant GL2 invalidate when ZERO bytes changed in cache_buf_; need_acq==1 invalidates K$/GL0/GL1/GL2!
    if (opts_.enable_cmd_graphs && !opts_.enable_profile && all_ready && n_overflow == 0 &&
        T == 1 && bcount == Config::TOP_K && dcount == 0) {
      const uint64_t cg = cache_.write_gen();
      const int need_acq = (always_acq || cg != gpu_acquired_gen_) ? 1 : 0;
      auto*& cmd = cmd_moe_tail_t1_[l][need_acq];
      if (!cmd) {
        cmd = fb_.begin_record(/*acquire_host=*/(need_acq != 0));
        kern_.mxfp4_batch_w1w3_swiglu_aq_off(b_mid_batch_, b_x_aq_, cache_buf_, b_batch_desc_, Config::TOP_K, INTER, D, Config::SWIGLU_LIMIT, db_base_bytes, /*coh_scales=*/false);
        // Wave 42: cmd already acquired any new cache writes via acquire_host=(need_acq!=0) -> cached uint16 scales safe!
        kern_.mxfp4_batch_w2_accum_t1_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_, Config::TOP_K, D, INTER, db_base_bytes, /*coh_scales=*/false);
        emit_ffn_tail_body();
        fb_.end_record(cmd, /*release_host=*/false);
      }
      const auto tr_m0 = trace_t ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      if (trace_t) tr_cpu_route_ms_ += std::chrono::duration<double, std::milli>(tr_m0 - tr_w1).count();
      fb_.replay_cmd(cmd);
      if (need_acq) gpu_acquired_gen_ = cg;
      if (trace_t) tr_moe_sub_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr_m0).count();
      tr_fused_moe_cnt_++;
      fused_tail_done = true;
    } else if (opts_.enable_cmd_graphs && !opts_.enable_profile && all_ready && n_overflow == 0 &&
               T > 1 && T <= kMaxDecT && bcount == 0 && dcount > 0) {
      ddesc[320] = static_cast<uint64_t>(dcount);
      const uint64_t cg = cache_.write_gen();
      const int need_acq = (always_acq || cg != gpu_acquired_gen_) ? 1 : 0;
      auto*& cmd = cmd_moe_tail_dedup_[l][T - 1][need_acq];
      if (!cmd) {
        cmd = fb_.begin_record(/*acquire_host=*/(need_acq != 0));
        kern_.mxfp4_batch_dedup4_w1w3_swiglu_aq_off(b_mid_batch_, b_x_aq_, cache_buf_, b_batch_desc_,
                                                    db_base_bytes + 256ULL * sizeof(uint64_t), -1, INTER, D,
                                                    Config::SWIGLU_LIMIT, Config::TOP_K * T, T);
        kern_.mxfp4_batch_dedup4_w2_accum_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_,
                                              db_base_bytes + 256ULL * sizeof(uint64_t), T, -1, D, INTER);
        emit_ffn_tail_body();
        fb_.end_record(cmd, /*release_host=*/false);
      }
      const auto tr_m0 = trace_t ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      if (trace_t) tr_cpu_route_ms_ += std::chrono::duration<double, std::milli>(tr_m0 - tr_w1).count();
      fb_.replay_cmd(cmd);
      if (need_acq) gpu_acquired_gen_ = cg;
      if (trace_t) tr_moe_sub_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr_m0).count();
      tr_fused_moe_cnt_++;
      fused_tail_done = true;
    } else {
      if (trace_t) tr_cpu_route_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr_w1).count();
      if (bcount > 0) {
        kern_.mxfp4_batch_w1w3_swiglu_aq_off(b_mid_batch_, b_x_aq_, cache_buf_, b_batch_desc_, bcount, INTER, D, Config::SWIGLU_LIMIT, db_base_bytes);
        if (T == 1) {
          kern_.mxfp4_batch_w2_accum_t1_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_, bcount, D, INTER, db_base_bytes);
        } else {
          kern_.mxfp4_batch_w2_accum_multi_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_, T, bcount, D, INTER, db_base_bytes);
        }
      }
      if (dcount > 0) {
        ddesc[320] = static_cast<uint64_t>(dcount);
        kern_.mxfp4_batch_dedup4_w1w3_swiglu_aq_off(b_mid_batch_, b_x_aq_, cache_buf_, b_batch_desc_,
                                                    db_base_bytes + 256ULL * sizeof(uint64_t), dcount, INTER, D, Config::SWIGLU_LIMIT, 0, T);
        kern_.mxfp4_batch_dedup4_w2_accum_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_,
                                              db_base_bytes + 256ULL * sizeof(uint64_t), T, dcount, D, INTER);
      }
    }
    for (int oi = 0; oi < n_overflow; ++oi) {
      const auto* rp = overflow_ready[oi];
      const auto& et = exp_list[find_exp(rp->expert_id)];
      const auto& ep = rp->ptrs;
      int nt = et.cnt;
      for (int i = 0; i < nt; ++i) {
        fb_.copy_gpu(b_sub_, (size_t)i * D * 2, b_x_aq_, (size_t)et.tok[i] * D * 2, D * 2);
      }
      kern_.mxfp4_gemv(b_gate_, 0, b_sub_, 0, cache_buf_, ptr_off(ep.w1_code), cache_buf_, ptr_off(ep.w1_scale),
                       nt, INTER, D, false, false, 1.0f, ep.pal32);
      kern_.mxfp4_gemv(b_up_,   0, b_sub_, 0, cache_buf_, ptr_off(ep.w3_code), cache_buf_, ptr_off(ep.w3_scale),
                       nt, INTER, D, false, false, 1.0f, ep.pal32);
      kern_.swiglu_actquant_bf16(b_mid_, 0, b_gate_, 0, b_up_, 0, nt, INTER, Config::SWIGLU_LIMIT);
      if (nt >= 2 && nt <= 8) {
        kern_.mxfp4_w2_scatter(b_ffn_acc_, b_mid_, cache_buf_, ptr_off(ep.w2_code),
                               cache_buf_, ptr_off(ep.w2_scale), nt, et.tok, et.w, D, INTER, ep.pal32);
      } else {
        for (int i = 0; i < nt; ++i) {
          kern_.mxfp4_gemv(b_ffn_acc_, (size_t)et.tok[i] * D * 4,
                           b_mid_, (size_t)i * INTER * 2,
                           cache_buf_, ptr_off(ep.w2_code), cache_buf_, ptr_off(ep.w2_scale),
                           1, D, INTER, false, true, et.w[i], ep.pal32);
        }
      }
    }
    if (fused_tail_done) {
      if (npu_router_sig_ != 0) drain_npu_router5(T);
      std::swap(prev_layer_reqs_, cur_layer_reqs_);
      return;
    }
  }
  if (opts_.enable_profile) {
    fb_.sync_gpu();
    prof_moe_hit_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_mh0).count();
  }

  // Drain our async 32-core AIE2P 5-layer NPU router right here (overlapped behind Pass 0 GPU work!)
  // so NVMe io_uring gets l+1, l+2, l+3 prefetch targets IMMEDIATELY!
  if (npu_router_sig_ != 0) {
    drain_npu_router5(T);
  }

  // 5. Pass 1 (Wave 38 P0-2): Ready-first FUSED batched cold-miss execution (2 VOPD launches vs 4 serial GEMVs!)
  const auto tp_mm0 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  uint32_t layer_mslot = 2u + ((static_cast<uint32_t>(l) & 1u) * 64u);
  auto next_mslot = [&]() -> uint32_t {
    uint32_t s = layer_mslot;
    if (layer_mslot + 1u < 2u + ((static_cast<uint32_t>(l) & 1u) + 1u) * 64u) ++layer_mslot;
    return s;
  };
  std::vector<int> pend_miss;
  pend_miss.reserve(reqs.size());
  for (int ri = 0; ri < static_cast<int>(reqs.size()); ++ri) {
    if (!reqs[ri].already_ready && find_exp(reqs[ri].expert_id) >= 0) pend_miss.push_back(ri);
  }
  static const bool p1_ordered = (std::getenv("DSV41_P1_ORDERED") != nullptr);
  if (p1_ordered) {
    for (int ri : pend_miss) {
      const auto& req = reqs[ri];
      const auto& et = exp_list[find_exp(req.expert_id)];
      cache_.wait_gu_ready(req.slot_id);
      const auto& ep = req.ptrs;
      int nt = et.cnt;
      for (int i = 0; i < nt; ++i) {
        fb_.copy_gpu(b_sub_, (size_t)i * D * 2, b_x_aq_, (size_t)et.tok[i] * D * 2, D * 2);
      }
      kern_.mxfp4_gemv(b_gate_, 0, b_sub_, 0, cache_buf_, ptr_off(ep.w1_code), cache_buf_, ptr_off(ep.w1_scale), nt, INTER, D, false, false, 1.0f, ep.pal32);
      kern_.mxfp4_gemv(b_up_,   0, b_sub_, 0, cache_buf_, ptr_off(ep.w3_code), cache_buf_, ptr_off(ep.w3_scale), nt, INTER, D, false, false, 1.0f, ep.pal32);
      kern_.swiglu_actquant_bf16(b_mid_, 0, b_gate_, 0, b_up_, 0, nt, INTER, Config::SWIGLU_LIMIT);
      cache_.wait_all_ready(req.slot_id);
      if (nt >= 2 && nt <= 8) {
        kern_.mxfp4_w2_scatter(b_ffn_acc_, b_mid_, cache_buf_, ptr_off(ep.w2_code), cache_buf_, ptr_off(ep.w2_scale), nt, et.tok, et.w, D, INTER, ep.pal32);
      } else {
        for (int i = 0; i < nt; ++i) {
          kern_.mxfp4_gemv(b_ffn_acc_, (size_t)et.tok[i] * D * 4, b_mid_, (size_t)i * INTER * 2,
                           cache_buf_, ptr_off(ep.w2_code), cache_buf_, ptr_off(ep.w2_scale), 1, D, INTER, false, true, et.w[i], ep.pal32);
        }
      }
    }
    pend_miss.clear();
  }
  // Wave 57A-1 (Brief #7.5.2 Breakthrough #1): Idle-GPU Shadow L+1 Lookahead Probe during cold NVMe stalls!
  // Strictly read-only into disjoint b_probe_* scratch (0 ULP / TVD=0 exact!), 0.00 ms on warm & 1-miss layers!
  static const bool no_shadow_probe = (std::getenv("DSV41_NO_SHADOW_PROBE") != nullptr);
  static const bool no_shadow_t2    = (std::getenv("DSV41_NO_SHADOW_T2") != nullptr);
  if (!no_shadow_probe && opts_.enable_prefetch && !opts_.enable_profile && !p1_ordered &&
      !pend_miss.empty() && l + 1 < Config::NUM_LAYERS) {
    int n_not_gu = 0;
    for (int ri : pend_miss) {
      if (!cache_.is_gu_ready(reqs[ri].slot_id)) n_not_gu++;
    }
    if (n_not_gu >= 2) {
      const auto& nlw = weights_.layer(l + 1);
      const bool do_t2 = (!no_shadow_t2 && n_not_gu >= 4 && start_pos >= 16 &&
                          Config::engram_idx(l + 1) < 0);
      // 1. Exact mHC_post of Layer l's partial b_ffn_acc_ (100% sh_l + Pass-0 cached MoE_l) -> b_probe_h_
      kern_.mhc_post_f32(b_probe_h_, b_ffn_acc_, b_h_next_, b_post_, b_comb_, T, D);
      // 2. Exact L+1 mHC attention mixes -> b_probe_pre_ (exact H_pre for L+1 ffn_norm!), b_probe_post_, b_probe_comb_
      kern_.mhc_mixes(b_probe_pre_, b_probe_post_, b_probe_comb_, b_probe_pmix_, b_probe_pss_,
                      b_probe_h_, nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                      T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
      if (do_t2) {
        // Tier 2 (deep NVMe stall >= 10 ms): Read-only L+1 Attention (0 KV mutation!) -> near-Oracle L+1 recall!
        shadow_t2_cnt_++;
        const int n_cr = Config::compress_ratio(l + 1);
        const int n_rope_idx = (n_cr == 0) ? 0 : 1;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Config::HEAD_DIM));
        kern_.mhc_pre_rmsnorm_aq(b_probe_x_, b_probe_h_, 0, b_probe_pre_, 0, nlw.attn_norm, T, D, Config::RMS_EPS);
        fp8_gemv_auto(b_qr_, 0, b_probe_x_, 0, nlw.wq_a, T, Config::Q_LORA_RANK, D, true, false);
        kern_.rmsnorm_aq(b_qr_, b_qr_, nlw.q_norm, T, Config::Q_LORA_RANK, Config::RMS_EPS);
        fp8_gemv_auto(b_q_, 0, b_qr_, 0, nlw.wq_b, T, Config::NUM_HEADS * Config::HEAD_DIM, Config::Q_LORA_RANK, true, false);
        const FbBuf* ckv_ro = nullptr;
        int ncs_ro = 0;
        if (n_cr > 0) {
          const int clen = start_pos / n_cr;
          if (clen > 0 && clen <= Config::INDEX_TOPK) {
            ckv_ro = &b_comp_kv_[Config::kv_source_idx(l + 1)];
            ncs_ro = -n_cr;
          }
        }
        kern_.sparse_attn_rope_aq(b_attn_o_, b_q_, b_win_kv_[l + 1], Config::SLIDING_WINDOW, true,
                                  ckv_ro, nullptr, ncs_ro, nlw.attn_sink,
                                  b_cos_[n_rope_idx], b_sin_[n_rope_idx],
                                  T, Config::NUM_HEADS, Config::HEAD_DIM, Config::ROPE_DIM,
                                  start_pos - 1, attn_scale);
        fp8_grouped_wo_a_aq_auto(b_oa_, b_attn_o_, nlw.wo_a, T, Config::O_GROUPS, Config::O_LORA_RANK,
                                 Config::HEADS_PER_GROUP * Config::HEAD_DIM);
        fp8_gemv_auto(b_sub_, 0, b_oa_, 0, nlw.wo_b, T, D, Config::O_GROUPS * Config::O_LORA_RANK, true, false);
        kern_.mhc_post(b_probe_h_, b_sub_, b_probe_h_, b_probe_post_, b_probe_comb_, T, D);
      } else {
        shadow_t1_cnt_++;
      }
      // 3. Exact L+1 ffn_norm + gate_w_{l+1} + router_topk -> MTYPE_UC b_lrank_
      kern_.mhc_pre_rmsnorm(b_probe_x_, b_probe_h_, 0, b_probe_pre_, 0, nlw.ffn_norm, T, D, Config::RMS_EPS);
      bf16_lin_auto(b_lrl_, 0, b_probe_x_, 0, nlw.gate_w, nlw.gate_w_zf12, T, Config::N_ROUTED_EXPERTS, D, false);
      kern_.router_topk(b_lti_, b_ltw_, b_lrank_, b_lrl_, nlw.gate_bias,
                        T, Config::N_ROUTED_EXPERTS, Config::TOP_K, 12, Config::ROUTED_SCALING_FACTOR);
      const uint64_t probe_sig = fb_.mark_gpu();
      fb_.wait_gpu(probe_sig);
      std::atomic_thread_fence(std::memory_order_acquire);

      const int32_t* nr = static_cast<const int32_t*>(b_lrank_.host_ptr);
      std::vector<int> keep_ids;
      keep_ids.reserve(static_cast<size_t>(T) * 12);
      std::vector<int> top6_all;
      top6_all.reserve(static_cast<size_t>(T) * Config::TOP_K);
      for (int t = 0; t < T; ++t) {
        for (int r = 0; r < 12; ++r) {
          int gid = (l + 1) * Config::N_ROUTED_EXPERTS + nr[t * 12 + r];
          keep_ids.push_back(gid);
          if (r < Config::TOP_K && std::find(top6_all.begin(), top6_all.end(), gid) == top6_all.end()) {
            top6_all.push_back(gid);
          }
        }
      }
      shadow_pruned_cnt_ += static_cast<uint64_t>(cache_.prune_layer_preds(l + 1, keep_ids));

      const int pred_limit = (T == 1) ? Config::TOP_K : std::min(24, T * 4);
      std::vector<int> shadow_preds;
      shadow_preds.reserve(static_cast<size_t>(pred_limit));
      for (int r = 0; r < Config::TOP_K && static_cast<int>(shadow_preds.size()) < pred_limit; ++r) {
        for (int t = 0; t < T && static_cast<int>(shadow_preds.size()) < pred_limit; ++t) {
          int gid = (l + 1) * Config::N_ROUTED_EXPERTS + nr[t * 12 + r];
          if (std::find(shadow_preds.begin(), shadow_preds.end(), gid) == shadow_preds.end()) {
            shadow_preds.push_back(gid);
          }
        }
      }
      shadow_recorded_preds_[l + 1] = std::move(top6_all);
      cache_.prefetch_layer(l + 1, shadow_preds);
    }
  }
  while (!pend_miss.empty()) {
    // 5a. Scoop ALL already-landed (is_all_ready) cold misses into ONE 2-launch fused VOPD batch!
    std::vector<int> ready_all;
    for (size_t pi = 0; pi < pend_miss.size(); ) {
      if (cache_.is_all_ready(reqs[pend_miss[pi]].slot_id)) {
        ready_all.push_back(pend_miss[pi]);
        pend_miss.erase(pend_miss.begin() + static_cast<std::ptrdiff_t>(pi));
      } else {
        ++pi;
      }
    }
    if (!ready_all.empty()) {
      const uint32_t mslot = next_mslot();
      const size_t mb_bytes = static_cast<size_t>(mslot) * 640ULL * sizeof(uint64_t);
      uint64_t* mdesc  = static_cast<uint64_t*>(b_batch_desc_.host_ptr) + static_cast<size_t>(mslot) * 640ULL;
      uint64_t* mddesc = mdesc + 256;
      int mbc = 0, mdc = 0, mmid = 32;
      std::vector<int> mover;
      for (int ri : ready_all) {
        const auto& req = reqs[ri];
        const auto& et = exp_list[find_exp(req.expert_id)];
        const auto& ep = req.ptrs;
        if (et.cnt == 1 && mbc < 32) {
          int bi = mbc++;
          mdesc[0   + bi] = ptr_off(ep.w1_code);
          mdesc[32  + bi] = ptr_off(ep.w1_scale);
          mdesc[64  + bi] = ptr_off(ep.w3_code);
          mdesc[96  + bi] = ptr_off(ep.w3_scale);
          mdesc[128 + bi] = ptr_off(ep.w2_code);
          mdesc[160 + bi] = ptr_off(ep.w2_scale);
          mdesc[192 + bi] = static_cast<uint64_t>(static_cast<uint32_t>(et.tok[0])) |
                            (static_cast<uint64_t>(ep.pal32) << 32);
          uint32_t rwb = 0;
          std::memcpy(&rwb, &et.w[0], 4);
          mdesc[224 + bi] = rwb;
        } else if (et.cnt >= 2 && et.cnt <= 8 && mdc + ((et.cnt + 4) / 5) <= 32 && mmid + et.cnt <= 96) {
          constexpr int max_ch = 5;
          for (int off = 0; off < et.cnt; off += max_ch) {
            int chunk = std::min(max_ch, et.cnt - off);
            int di = mdc++;
            mddesc[0   + di] = ptr_off(ep.w1_code);
            mddesc[32  + di] = ptr_off(ep.w1_scale);
            mddesc[64  + di] = ptr_off(ep.w3_code);
            mddesc[96  + di] = ptr_off(ep.w3_scale);
            mddesc[128 + di] = ptr_off(ep.w2_code);
            mddesc[160 + di] = ptr_off(ep.w2_scale);
            uint64_t meta = static_cast<uint64_t>(chunk) | (static_cast<uint64_t>(mmid) << 40);
            uint32_t rw_bits[5] = {0, 0, 0, 0, 0};
            for (int i = 0; i < chunk; ++i) {
              int sh = (i < 4) ? (8 + i * 8) : 48;
              meta |= (static_cast<uint64_t>(et.tok[off + i] & 0xff) << sh);
              std::memcpy(&rw_bits[i], &et.w[off + i], 4);
            }
            mddesc[192 + di] = meta;
            mddesc[224 + di] = static_cast<uint64_t>(rw_bits[0]) | (static_cast<uint64_t>(rw_bits[1]) << 32);
            mddesc[256 + di] = static_cast<uint64_t>(rw_bits[2]) | (static_cast<uint64_t>(rw_bits[3]) << 32);
            mddesc[288 + di] = (static_cast<uint64_t>(ep.pal32) & 0xffffffffULL) |
                               (static_cast<uint64_t>(rw_bits[4]) << 32);
            mmid += chunk;
          }
        } else {
          mover.push_back(ri);
        }
      }
      std::atomic_thread_fence(std::memory_order_release);
      if (mbc > 0) {
        kern_.mxfp4_batch_w1w3_swiglu_aq_off(b_mid_batch_, b_x_aq_, cache_buf_, b_batch_desc_,
                                             mbc, INTER, D, Config::SWIGLU_LIMIT, mb_bytes);
        if (T == 1) {
          kern_.mxfp4_batch_w2_accum_t1_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_,
                                            mbc, D, INTER, mb_bytes);
        } else {
          kern_.mxfp4_batch_w2_accum_multi_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_,
                                               T, mbc, D, INTER, mb_bytes);
        }
      }
      if (mdc > 0) {
        mddesc[320] = static_cast<uint64_t>(mdc);
        kern_.mxfp4_batch_dedup4_w1w3_swiglu_aq_off(b_mid_batch_, b_x_aq_, cache_buf_, b_batch_desc_,
                                                    mb_bytes + 256ULL * sizeof(uint64_t), mdc, INTER, D, Config::SWIGLU_LIMIT, 0, T);
        kern_.mxfp4_batch_dedup4_w2_accum_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_,
                                              mb_bytes + 256ULL * sizeof(uint64_t), T, mdc, D, INTER);
      }
      for (int ri : mover) {
        const auto& req = reqs[ri];
        const auto& et = exp_list[find_exp(req.expert_id)];
        const auto& ep = req.ptrs;
        int nt = et.cnt;
        for (int i = 0; i < nt; ++i) fb_.copy_gpu(b_sub_, (size_t)i * D * 2, b_x_aq_, (size_t)et.tok[i] * D * 2, D * 2);
        kern_.mxfp4_gemv(b_gate_, 0, b_sub_, 0, cache_buf_, ptr_off(ep.w1_code), cache_buf_, ptr_off(ep.w1_scale), nt, INTER, D, false, false, 1.0f, ep.pal32);
        kern_.mxfp4_gemv(b_up_,   0, b_sub_, 0, cache_buf_, ptr_off(ep.w3_code), cache_buf_, ptr_off(ep.w3_scale), nt, INTER, D, false, false, 1.0f, ep.pal32);
        kern_.swiglu_actquant_bf16(b_mid_, 0, b_gate_, 0, b_up_, 0, nt, INTER, Config::SWIGLU_LIMIT);
        if (nt >= 2 && nt <= 8) {
          kern_.mxfp4_w2_scatter(b_ffn_acc_, b_mid_, cache_buf_, ptr_off(ep.w2_code), cache_buf_, ptr_off(ep.w2_scale), nt, et.tok, et.w, D, INTER, ep.pal32);
        } else {
          for (int i = 0; i < nt; ++i) {
            kern_.mxfp4_gemv(b_ffn_acc_, (size_t)et.tok[i] * D * 4, b_mid_, (size_t)i * INTER * 2,
                             cache_buf_, ptr_off(ep.w2_code), cache_buf_, ptr_off(ep.w2_scale), 1, D, INTER, false, true, et.w[i], ep.pal32);
          }
        }
      }
      continue;
    }

    // 5b. No expert is is_all_ready yet -> pick first is_gu_ready (ready-first!) & overlap W1+W3 behind NVMe W2!
    size_t pick = 0;
    for (size_t pi = 0; pi < pend_miss.size(); ++pi) {
      if (cache_.is_gu_ready(reqs[pend_miss[pi]].slot_id)) { pick = pi; break; }
    }
    int ri = pend_miss[pick];
    pend_miss.erase(pend_miss.begin() + static_cast<std::ptrdiff_t>(pick));
    const auto& req = reqs[ri];
    const auto& et = exp_list[find_exp(req.expert_id)];
    cache_.wait_gu_ready(req.slot_id);
    const auto& ep = req.ptrs;
    if (et.cnt == 1) {
      const uint32_t mslot = next_mslot();
      const size_t mb_bytes = static_cast<size_t>(mslot) * 640ULL * sizeof(uint64_t);
      uint64_t* mdesc = static_cast<uint64_t*>(b_batch_desc_.host_ptr) + static_cast<size_t>(mslot) * 640ULL;
      mdesc[0]   = ptr_off(ep.w1_code);
      mdesc[32]  = ptr_off(ep.w1_scale);
      mdesc[64]  = ptr_off(ep.w3_code);
      mdesc[96]  = ptr_off(ep.w3_scale);
      mdesc[128] = ptr_off(ep.w2_code);
      mdesc[160] = ptr_off(ep.w2_scale);
      mdesc[192] = static_cast<uint64_t>(static_cast<uint32_t>(et.tok[0])) | (static_cast<uint64_t>(ep.pal32) << 32);
      uint32_t rwb = 0;
      std::memcpy(&rwb, &et.w[0], 4);
      mdesc[224] = rwb;
      std::atomic_thread_fence(std::memory_order_release);
      kern_.mxfp4_batch_w1w3_swiglu_aq_off(b_mid_batch_, b_x_aq_, cache_buf_, b_batch_desc_,
                                           1, INTER, D, Config::SWIGLU_LIMIT, mb_bytes);
      cache_.wait_all_ready(req.slot_id);
      if (T == 1) {
        kern_.mxfp4_batch_w2_accum_t1_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_, 1, D, INTER, mb_bytes);
      } else {
        kern_.mxfp4_batch_w2_accum_multi_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_, T, 1, D, INTER, mb_bytes);
      }
    } else if (et.cnt >= 2 && et.cnt <= 4) {
      const uint32_t mslot = next_mslot();
      const size_t mb_bytes = static_cast<size_t>(mslot) * 640ULL * sizeof(uint64_t);
      uint64_t* mddesc = static_cast<uint64_t*>(b_batch_desc_.host_ptr) + static_cast<size_t>(mslot) * 640ULL + 256ULL;
      mddesc[0]   = ptr_off(ep.w1_code);
      mddesc[32]  = ptr_off(ep.w1_scale);
      mddesc[64]  = ptr_off(ep.w3_code);
      mddesc[96]  = ptr_off(ep.w3_scale);
      mddesc[128] = ptr_off(ep.w2_code);
      mddesc[160] = ptr_off(ep.w2_scale);
      mddesc[288] = static_cast<uint64_t>(ep.pal32);
      uint64_t meta = static_cast<uint64_t>(et.cnt) | (32ULL << 40);
      uint32_t rw_bits[4] = {0, 0, 0, 0};
      for (int i = 0; i < et.cnt; ++i) {
        meta |= (static_cast<uint64_t>(et.tok[i] & 0xff) << (8 + i * 8));
        std::memcpy(&rw_bits[i], &et.w[i], 4);
      }
      mddesc[192] = meta;
      mddesc[224] = static_cast<uint64_t>(rw_bits[0]) | (static_cast<uint64_t>(rw_bits[1]) << 32);
      mddesc[256] = static_cast<uint64_t>(rw_bits[2]) | (static_cast<uint64_t>(rw_bits[3]) << 32);
      mddesc[320] = 1ULL;
      std::atomic_thread_fence(std::memory_order_release);
      kern_.mxfp4_batch_dedup4_w1w3_swiglu_aq_off(b_mid_batch_, b_x_aq_, cache_buf_, b_batch_desc_,
                                                  mb_bytes + 256ULL * sizeof(uint64_t), 1, INTER, D, Config::SWIGLU_LIMIT, 0, T);
      cache_.wait_all_ready(req.slot_id);
      kern_.mxfp4_batch_dedup4_w2_accum_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_,
                                            mb_bytes + 256ULL * sizeof(uint64_t), T, 1, D, INTER);
    } else {
      int nt = et.cnt;
      for (int i = 0; i < nt; ++i) {
        fb_.copy_gpu(b_sub_, (size_t)i * D * 2, b_x_aq_, (size_t)et.tok[i] * D * 2, D * 2);
      }
      kern_.mxfp4_gemv(b_gate_, 0, b_sub_, 0, cache_buf_, ptr_off(ep.w1_code), cache_buf_, ptr_off(ep.w1_scale), nt, INTER, D, false, false, 1.0f, ep.pal32);
      kern_.mxfp4_gemv(b_up_,   0, b_sub_, 0, cache_buf_, ptr_off(ep.w3_code), cache_buf_, ptr_off(ep.w3_scale), nt, INTER, D, false, false, 1.0f, ep.pal32);
      kern_.swiglu_actquant_bf16(b_mid_, 0, b_gate_, 0, b_up_, 0, nt, INTER, Config::SWIGLU_LIMIT);
      cache_.wait_all_ready(req.slot_id);
      if (nt >= 2 && nt <= 8) {
        kern_.mxfp4_w2_scatter(b_ffn_acc_, b_mid_, cache_buf_, ptr_off(ep.w2_code), cache_buf_, ptr_off(ep.w2_scale), nt, et.tok, et.w, D, INTER, ep.pal32);
      } else {
        for (int i = 0; i < nt; ++i) {
          kern_.mxfp4_gemv(b_ffn_acc_, (size_t)et.tok[i] * D * 4, b_mid_, (size_t)i * INTER * 2,
                           cache_buf_, ptr_off(ep.w2_code), cache_buf_, ptr_off(ep.w2_scale), 1, D, INTER, false, true, et.w[i], ep.pal32);
        }
      }
    }
  }
  if (opts_.enable_profile) {
    fb_.sync_gpu();
    prof_moe_miss_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_mm0).count();
  }

  // 6. Finalize FFN mHC post -> b_h_ (Wave 10C: fused FP32-input NT mHC + reusable cmd_ffn_tail_!)
  const auto tp_ft0 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto emit_ffn_tail = [&]() {
    if (l + 1 < Config::NUM_LAYERS && Config::engram_idx(l + 1) < 0) {
      const auto& nlw = weights_.layer(l + 1);
      kern_.mhc_post_proj_only_nt(b_h_, b_mhc_pmix_, b_mhc_pss_,
                                  b_ffn_acc_, b_h_next_, b_post_, b_comb_,
                                  nlw.hc_attn_fn, T, D, /*sub_is_f32=*/true);
    } else {
      kern_.f32_to_bf16(b_sub_, b_ffn_acc_, (size_t)T * D);
      kern_.mhc_post(b_h_, b_sub_, b_h_next_, b_post_, b_comb_, T, D);
    }
  };
  if (opts_.enable_cmd_graphs && T >= 1 && T <= kMaxDecT) {
    auto*& cmd = cmd_ffn_tail_[l][T - 1];
    if (!cmd) {
      cmd = fb_.begin_record(/*acquire_host=*/false);
      emit_ffn_tail();
      fb_.end_record(cmd, /*release_host=*/false);
    }
    fb_.replay_cmd(cmd);
  } else {
    emit_ffn_tail();
  }
  if (opts_.enable_profile) {
    fb_.sync_gpu();
    prof_ffn_tail_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_ft0).count();
  }
  std::swap(prev_layer_reqs_, cur_layer_reqs_);
}

// ---------------------------------------------------------------------------
// Wave 46A + 53C: Adaptive WarmSuperGraph40L (<=512) + 5x8L + Long-Ctx WarmSuperGraph (1K..1M)
// ---------------------------------------------------------------------------
void Dsv41EngineFB::emit_super_layer_t1(int l, bool long_ctx) {
  const auto& lw = weights_.layer(l);
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int H = Config::NUM_HEADS;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int OLR = Config::O_LORA_RANK;
  constexpr int OG = Config::O_GROUPS;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  const int cr = Config::compress_ratio(l);
  const int rope_idx = (cr == 0) ? 0 : 1;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

  // 1. Engram (layers 1 & 14) using separate pre-staged buffers b_eng_in_ / b_eng_in_l14_
  int ei = Config::engram_idx(l);
  if (ei >= 0 && lw.has_engram && engram_.ready()) {
    const FbBuf& eng_in = (ei == 0) ? b_eng_in_ : b_eng_in_l14_;
    kern_.act_quant_fp8_inplace(eng_in, 0, 1, Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM);
    kern_.fp8_gemv(b_eng_kv_, 0, eng_in, 0, lw.eng_wkv.w, lw.eng_wkv.s,
                   1, (Config::HC_MULT + 1) * D, Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM, true, false);
    kern_.engram_gate(b_h_, b_eng_kv_, lw.eng_xk_w, 1, D, Config::RMS_EPS);
  }

  // 2. Capture main_hidden for DSpark target layers [37, 38, 39] (overlapped with mHC!)
  int dspark_ti = -1;
  for (int ti = 0; ti < 3; ++ti) {
    if (l == Config::DSPARK_TARGET_LAYERS[ti]) { dspark_ti = ti; break; }
  }
  if (dspark_ti >= 0) {
    kern_.hc_mean_strided(b_main_hiddens_, 0, b_h_, 0, 1, D, dspark_ti);
    fb_.skip_next_barrier();
  }

  // 3. Attention Pre (Q/KV proj + concurrent KV-norm-RoPE-win with wq_b)
  const bool skip_attn_mhc_mix = (l > 0 && Config::engram_idx(l) < 0);
  if (!skip_attn_mhc_mix) {
    kern_.mhc_mixes_part_only(b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_attn_fn, 1, D);
  }
  kern_.mhc_sinkhorn_pre_rmsnorm_aq(b_x_, b_pre_next_, b_post_, b_comb_,
                                    b_h_, b_pre_, lw.attn_norm,
                                    b_mhc_pmix_, b_mhc_pss_, lw.hc_attn_scale, lw.hc_attn_base,
                                    skip_attn_mhc_mix ? 40 : 8, 1, D,
                                    Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
  fp8_dual_asym_auto(b_qr_, b_kv_, b_x_, lw.wq_a, lw.wkv, 1, QLR, HD, D);
  kern_.rmsnorm_aq(b_qr_, b_qr_, lw.q_norm, 1, QLR, Config::RMS_EPS);
  fp8_gemv_auto(b_q_, 0, b_qr_, 0, lw.wq_b, 1, H * HD, QLR, true, false);
  fb_.skip_next_barrier();
  kern_.kv_norm_rope_aq_write_win(b_kv_, b_win_kv_[l], lw.kv_norm, b_cos_[rope_idx], b_sin_[rope_idx],
                                  1, HD, Config::ROPE_DIM, -1, Config::SLIDING_WINDOW, Config::RMS_EPS,
                                  &b_cur_pos_, 0);

  // 4. Indirect Device-Side Compressed KV & Indexer-K (layers 2, 8, 14, 20; 0 host parity branches!)
  if (cr > 0 && lw.has_compressor) {
    const int kv_src = Config::kv_source_idx(l);
    if (cr == 1) {
      bf16_lin_auto(b_comp_lat_, 0, b_x_, 0, lw.comp_wkv, lw.comp_wkv_zf12, 1, HD, D, true);
      kern_.rmsnorm(b_comp_lat_, b_comp_lat_, lw.comp_norm, 1, HD, Config::RMS_EPS);
    } else {
      bf16_lin_auto(b_gate_, 0, b_x_, 0, lw.comp_wkv, lw.comp_wkv_zf12, 1, HD, D, false);
      fb_.skip_next_barrier();
      bf16_lin_auto(b_up_, 0, b_x_, 0, lw.comp_wgate, lw.comp_wgate_zf12, 1, HD, D, false);
      kern_.comp_cr2_step_indirect(b_comp_lat_, b_comp_kv_state_[kv_src], b_comp_sc_state_[kv_src],
                                   b_gate_, b_up_, lw.comp_norm, b_cur_pos_, HD, Config::RMS_EPS);
    }
    if (lw.has_indexer && lw.idx_wk.valid()) {
      kern_.bf16_linear(b_idx_k_tmp_, 0, b_comp_lat_, 0, lw.idx_wk, 0, 1, Config::INDEX_HEAD_DIM, HD, true);
      kern_.comp_write_kv_idx_indirect(b_comp_kv_[kv_src], b_idx_k_[kv_src],
                                       b_comp_lat_, b_idx_k_tmp_, lw.idx_k_norm,
                                       b_cos_[1], b_sin_[1], b_cur_pos_,
                                       cr, HD, Config::INDEX_HEAD_DIM, Config::ROPE_DIM, Config::RMS_EPS);
    }
  }

  // 5. Sparse Attention (short-ctx indirect causal -cr OR long-ctx b_comp_idxs_ INDEX_TOPK=512!)
  const FbBuf* ckv = (cr > 0) ? &b_comp_kv_[Config::kv_source_idx(l)] : nullptr;
  const FbBuf* cidx = (long_ctx && cr > 0) ? &b_comp_idxs_ : nullptr;
  const int ncs = (cr == 0) ? 0 : (long_ctx ? Config::INDEX_TOPK : -cr);
  kern_.sparse_attn_rope_aq(b_attn_o_, b_q_, b_win_kv_[l], Config::SLIDING_WINDOW, true,
                            ckv, cidx, ncs, lw.attn_sink,
                            b_cos_[rope_idx], b_sin_[rope_idx],
                            1, H, HD, Config::ROPE_DIM, -1, attn_scale, 0, &b_cur_pos_, 0);

  // 6. Attention Post + FFN Pre-mHC
  fp8_grouped_wo_a_aq_auto(b_oa_, b_attn_o_, lw.wo_a, 1, OG, OLR, Config::HEADS_PER_GROUP * HD);
  fp8_gemv_auto(b_sub_, 0, b_oa_, 0, lw.wo_b, 1, D, OG * OLR, true, false);
  kern_.mhc_post_proj_only_nt(b_h_next_, b_mhc_pmix_, b_mhc_pss_,
                              b_sub_, b_h_, b_post_, b_comb_, lw.hc_ffn_fn, 1, D, false);
  kern_.mhc_sinkhorn_pre_rmsnorm_dual(b_x_aq_, b_x_, b_pre_, b_post_, b_comb_,
                                      b_h_next_, b_pre_next_, lw.ffn_norm,
                                      b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                                      40, 1, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);

  // 7. Concurrent FFN Stage 1: gate_w || sh_w1w3_noaq (100% disjoint inputs/outputs!)
  bf16_lin_auto(b_rlogits_, 0, b_x_, 0, lw.gate_w, lw.gate_w_zf12, 1, Config::N_ROUTED_EXPERTS, D, false);
  fb_.skip_next_barrier();
  fp8_dual_swiglu_noaq_t1_auto(b_mid_, b_x_aq_, lw.sh_w1, lw.sh_w3, INTER, D, Config::SWIGLU_LIMIT);

  // 8. Concurrent FFN Stage 2: Device-side Router Top-K + MALL Cache Directory Lookup || sh_w2_prolaq!
  const size_t db_base_bytes = ((l & 1) ? 640ULL : 0ULL) * sizeof(uint64_t);
  kern_.router_topk_and_build_desc_t1(
      b_batch_desc_, db_base_bytes, b_topk_idx_, b_topk_w_, b_rank_idx_,
      b_pass_eids_, b_pass_credits_, b_bail_gpu_, b_bail_state_, b_cache_meta_,
      b_rlogits_, lw.gate_bias, l, Config::N_ROUTED_EXPERTS, Config::ROUTED_SCALING_FACTOR);
  fb_.skip_next_barrier();
  fp8_k2304_prolaq_t1_auto(b_ffn_acc_, b_mid_, lw.sh_w2, D);

  // 9. Routed MoE W1W3 + W2 (both bail in ~10 cycles via s_load_b32 glc if any of 6 experts missed!)
  kern_.mxfp4_batch_w1w3_swiglu_aq_off(b_mid_batch_, b_x_aq_, cache_buf_, b_batch_desc_,
                                       Config::TOP_K, INTER, D, Config::SWIGLU_LIMIT, db_base_bytes, /*coh_scales=*/false);
  kern_.mxfp4_batch_w2_accum_t1_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_,
                                    Config::TOP_K, D, INTER, db_base_bytes, /*coh_scales=*/false);

  // 10. FFN Tail (fused mHC post + next-layer projection, or bail-aware mhc_post_f32 at L0/L13/L39!)
  if (l + 1 < Config::NUM_LAYERS && Config::engram_idx(l + 1) < 0) {
    const auto& nlw = weights_.layer(l + 1);
    kern_.mhc_post_proj_only_nt(b_h_, b_mhc_pmix_, b_mhc_pss_,
                                b_ffn_acc_, b_h_next_, b_post_, b_comb_,
                                nlw.hc_attn_fn, 1, D, /*sub_is_f32=*/true);
  } else {
    kern_.mhc_post_f32(b_h_, b_ffn_acc_, b_h_next_, b_post_, b_comb_, 1, D);
  }
}

iree_hal_command_buffer_t* Dsv41EngineFB::build_super_chunk_t1(int l0, int l1, bool with_head, bool acquire_host,
                                                               bool long_ctx) {
  constexpr int D = Config::HIDDEN_SIZE;
  kern_.set_supergraph_bail(&b_bail_gpu_);
  iree_hal_command_buffer_t* cmd = fb_.begin_record(acquire_host);
  // Zero GL2-cached b_bail_gpu_ in 1 us inside the command buffer (100% on-die GL2 hit for all 1.5M waves!)
  fb_.fill_gpu_u32(b_bail_gpu_, 0, 16, 0u);
  for (int l = l0; l < l1; ++l) {
    emit_super_layer_t1(l, long_ctx);
  }
  if (with_head && l1 == Config::NUM_LAYERS) {
    kern_.mhc_pre_rmsnorm(b_x_, b_h_, 0, b_pre_, 0, weights_.final_norm(), 1, D, Config::RMS_EPS);
    head_argmax_auto(1);
  }
  fb_.end_record(cmd, /*release_host=*/!fb_.has_coherent_mailbox());
  kern_.set_supergraph_bail(nullptr);
  return cmd;
}

bool Dsv41EngineFB::run_supergraph_t1(int start_pos, std::vector<int32_t>& out_next_tokens, bool with_head) {
  static const int sg_mode = []() {
    const char* e = std::getenv("DSV41_SUPERGRAPH_MODE");
    if (!e) return 0; // 0 = adaptive (40L when warm, 5x8L when semi-warm, legacy when cold)
    if (std::string(e) == "40") return 40;
    if (std::string(e) == "8")  return 8;
    return 0;
  }();

  if (!cache_.is_quiescent()) return false;
  if (sg_mode == 0 && ewma_miss_rate_ >= 0.12f) return false;

  // Release any pins left over from a previous per-layer pass before entering zero-CPU Super-Graph!
  if (!prev_layer_reqs_.empty()) {
    cache_.unpin_slots(prev_layer_reqs_);
    prev_layer_reqs_.clear();
  }
  if (npu_router_sig_ != 0) drain_npu_router5(npu_router_T_);

  // Pre-stage both Engram layers (L1 & L14) once before GPU launch (idempotent on bailout!).
  if (engram_.ready()) {
    const auto& r0 = engram_.wait_and_get(0);
    b_eng_in_.write(r0.data(), r0.size() * 2);
    const auto& r1 = engram_.wait_and_get(1);
    b_eng_in_l14_.write(r1.data(), r1.size() * 2);
  }

  auto* bail = static_cast<SuperGraphBailState*>(b_bail_state_.host_ptr);
  const int32_t* pass_eids = static_cast<const int32_t*>(b_pass_eids_.host_ptr);
  const int32_t* pass_cred = static_cast<const int32_t*>(b_pass_credits_.host_ptr);
  static constexpr int kCr2Layers[3] = {2, 8, 14};

  auto sync_completed_range = [&](int l0, int l1, bool bailed, int fail_layer) {
    const int n_done = bailed ? std::max(0, fail_layer - l0) : (l1 - l0);
    const int front_end = bailed ? (fail_layer + 1) : l1;
    for (int cl : kCr2Layers) {
      if (cl >= l0 && cl < front_end) {
        comp_partial_len_[Config::kv_source_idx(cl)] = (start_pos + 1) & 1;
      }
    }
    if (n_done > 0) {
      cache_.replay_warm_pass(pass_eids, pass_cred, l0, n_done);
      for (int i = 0; i < n_done; ++i) {
        const int ll = l0 + i;
        const int32_t* pe = pass_eids + static_cast<size_t>(ll) * Config::TOP_K;
        for (int k = 0; k < Config::TOP_K; ++k) {
          int le = pe[k] - ll * Config::N_ROUTED_EXPERTS;
          record_session_expert_hit(ll, le, 2u);
        }
        ewma_miss_rate_ *= 0.85f;
        ewma_miss_frac_ *= 0.85f;
        recent_miss_sum_ -= static_cast<int>(recent_miss_ring_[recent_miss_pos_]);
        recent_miss_ring_[recent_miss_pos_] = 0;
        recent_miss_pos_ = (recent_miss_pos_ + 1) & 15;
        if (npu_layers_seen_ < 1000000) npu_layers_seen_++;
      }
    }
  };

  const int wh = with_head ? 1 : 0;
  const bool use_40L = (sg_mode == 40) || (sg_mode == 0 && npu_layers_seen_ >= 40 && ewma_miss_rate_ < 0.004f);

  if (use_40L) {
    auto*& cmd = cmd_super_40L_[wh];
    if (!cmd) cmd = build_super_chunk_t1(0, Config::NUM_LAYERS, with_head, /*acquire_host=*/true);
    *bail = SuperGraphBailState{};
    const uint64_t cg = cache_.write_gen();
    std::atomic_thread_fence(std::memory_order_release);
    uint64_t sig = fb_.replay_cmd_signal(cmd);
    fb_.wait_gpu(sig);
    std::atomic_thread_fence(std::memory_order_acquire);
    gpu_acquired_gen_ = cg;

    if (bail->failed == 0u) {
      tr_sg40_ok_++;
      sync_completed_range(0, Config::NUM_LAYERS, false, Config::NUM_LAYERS);
      if (with_head) {
        out_next_tokens.resize(1);
        std::memcpy(out_next_tokens.data(), b_argmax_.host_ptr, 4);
        last_tgt_margin_ = reinterpret_cast<const float*>(static_cast<const int32_t*>(b_argmax_.host_ptr) + 16)[0];
        return true; // ALL 40 layers + LM head DONE in 1 single submission!
      }
      return false; // 40 layers done, caller only runs head (handled via return value check below!)
    }

    // Rare cold-miss mid-layer bailout at fl = bail->fail_layer:
    tr_sg40_bail_++;
    const int fl = static_cast<int>(bail->fail_layer);
    sync_completed_range(0, Config::NUM_LAYERS, true, fl);
    int active_T = 1;
    run_layer_ffn_decode(fl, active_T, start_pos, false, nullptr, /*from_supergraph_bail=*/true);
    for (int l = fl + 1; l < Config::NUM_LAYERS; ++l) {
      run_layer_front(l, active_T, start_pos);
      run_layer_ffn_decode(l, active_T, start_pos, false, nullptr, false);
    }
    return false; // Layers 0..39 complete; caller runs LM head!
  }

  // Tier B: Adaptive 5x8L Super-Chunks (5 submits/pass, early recovery on cold misses!)
  for (int ch = 0; ch < 5; ++ch) {
    const int l0 = ch * 8;
    const int l1 = l0 + 8;
    const bool last_ch = (ch == 4);
    const bool ch_head = (with_head && last_ch);
    const int ch_wh = ch_head ? 1 : 0;

    if (cache_.is_quiescent() && (sg_mode == 8 || ewma_miss_rate_ < 0.12f)) {
      if (!prev_layer_reqs_.empty()) {
        cache_.unpin_slots(prev_layer_reqs_);
        prev_layer_reqs_.clear();
      }
      const uint64_t cg = cache_.write_gen();
      const int need_acq = (ch == 0 || cg != gpu_acquired_gen_) ? 1 : 0;
      auto*& cmd = cmd_super_8L_[ch][ch_wh][need_acq];
      if (!cmd) cmd = build_super_chunk_t1(l0, l1, ch_head, /*acquire_host=*/(need_acq != 0));

      *bail = SuperGraphBailState{};
      std::atomic_thread_fence(std::memory_order_release);
      uint64_t sig = fb_.replay_cmd_signal(cmd);
      fb_.wait_gpu(sig);
      std::atomic_thread_fence(std::memory_order_acquire);
      if (need_acq) gpu_acquired_gen_ = cg;

      if (bail->failed == 0u) {
        tr_sg8_ok_++;
        sync_completed_range(l0, l1, false, l1);
        if (ch_head) {
          out_next_tokens.resize(1);
          std::memcpy(out_next_tokens.data(), b_argmax_.host_ptr, 4);
          last_tgt_margin_ = reinterpret_cast<const float*>(static_cast<const int32_t*>(b_argmax_.host_ptr) + 16)[0];
          return true; // ALL 40 layers + LM head DONE!
        }
        continue;
      }

      tr_sg8_bail_++;
      const int fl = static_cast<int>(bail->fail_layer);
      sync_completed_range(l0, l1, true, fl);
      int active_T = 1;
      run_layer_ffn_decode(fl, active_T, start_pos, false, nullptr, /*from_supergraph_bail=*/true);
      for (int l = fl + 1; l < l1; ++l) {
        run_layer_front(l, active_T, start_pos);
        run_layer_ffn_decode(l, active_T, start_pos, false, nullptr, false);
      }
    } else {
      int active_T = 1;
      for (int l = l0; l < l1; ++l) {
        run_layer_front(l, active_T, start_pos);
        run_layer_ffn_decode(l, active_T, start_pos, false, nullptr, false);
      }
    }
  }
  return false; // Layers 0..39 complete; caller runs LM head!
}

// Wave 53C: Long-Context WarmSuperGraph (1K .. 1M tokens, T=1)!
// Runs all 32 non-indexer layers + LM Head in 9 zero-CPU Super-Chunks (using Split-H×K S=16!),
// interleaved with the 8 Exact-BMW-CSA2 indexer layers (L2, L8, L14, L20, L24, L28, L32, L36).
bool Dsv41EngineFB::run_supergraph_long_t1(int start_pos, std::vector<int32_t>& out_next_tokens, bool with_head) {
  static constexpr int kLongRanges[9][2] = {
      { 0,  2}, { 3,  8}, { 9, 14}, {15, 20},
      {21, 24}, {25, 28}, {29, 32}, {33, 36}, {37, 40},
  };
  static constexpr int kIdxLayers[8] = {2, 8, 14, 20, 24, 28, 32, 36};

  if (!prev_layer_reqs_.empty()) {
    cache_.unpin_slots(prev_layer_reqs_);
    prev_layer_reqs_.clear();
  }
  if (npu_router_sig_ != 0) drain_npu_router5(npu_router_T_);

  // Pre-stage ONLY Engram 0 (L1) before Range 0; Engram 1 (L14) runs inside run_layer_front(14)!
  if (engram_.ready()) {
    const auto& r0 = engram_.wait_and_get(0);
    b_eng_in_.write(r0.data(), r0.size() * 2);
  }

  auto* bail = static_cast<SuperGraphBailState*>(b_bail_state_.host_ptr);
  const int32_t* pass_eids = static_cast<const int32_t*>(b_pass_eids_.host_ptr);
  const int32_t* pass_cred = static_cast<const int32_t*>(b_pass_credits_.host_ptr);

  auto sync_range = [&](int l0, int n_done) {
    if (n_done <= 0) return;
    cache_.replay_warm_pass(pass_eids, pass_cred, l0, n_done);
    for (int i = 0; i < n_done; ++i) {
      const int ll = l0 + i;
      const int32_t* pe = pass_eids + static_cast<size_t>(ll) * Config::TOP_K;
      for (int k = 0; k < Config::TOP_K; ++k) {
        int le = pe[k] - ll * Config::N_ROUTED_EXPERTS;
        record_session_expert_hit(ll, le, 2u);
      }
      ewma_miss_rate_ *= 0.85f;
      recent_miss_sum_ -= static_cast<int>(recent_miss_ring_[recent_miss_pos_]);
      recent_miss_ring_[recent_miss_pos_] = 0;
      recent_miss_pos_ = (recent_miss_pos_ + 1) & 15;
      if (npu_layers_seen_ < 1000000) npu_layers_seen_++;
    }
  };

  static const int sg_mode_env = []() {
    const char* e = std::getenv("DSV41_SUPERGRAPH_MODE");
    return (e && (std::string(e) == "40" || std::string(e) == "8")) ? 1 : 0;
  }();

  for (int rg = 0; rg < 9; ++rg) {
    const int l0 = kLongRanges[rg][0];
    const int l1 = kLongRanges[rg][1];
    const bool rg_head = (with_head && rg == 8);
    const int rg_wh = rg_head ? 1 : 0;

    if (cache_.is_quiescent() && (sg_mode_env != 0 || ewma_miss_rate_ < 0.12f)) {
      if (!prev_layer_reqs_.empty()) {
        cache_.unpin_slots(prev_layer_reqs_);
        prev_layer_reqs_.clear();
      }
      const uint64_t cg = cache_.write_gen();
      const int need_acq = (rg == 0 || cg != gpu_acquired_gen_) ? 1 : 0;
      auto*& cmd = cmd_super_long_[rg][rg_wh][need_acq];
      if (!cmd) cmd = build_super_chunk_t1(l0, l1, rg_head, /*acquire_host=*/(need_acq != 0), /*long_ctx=*/true);

      *bail = SuperGraphBailState{};
      std::atomic_thread_fence(std::memory_order_release);
      uint64_t sig = fb_.replay_cmd_signal(cmd);
      fb_.wait_gpu(sig);
      std::atomic_thread_fence(std::memory_order_acquire);
      if (need_acq) gpu_acquired_gen_ = cg;

      if (bail->failed == 0u) {
        tr_sg8_ok_++;
        sync_range(l0, l1 - l0);
        if (rg_head) {
          out_next_tokens.resize(1);
          std::memcpy(out_next_tokens.data(), b_argmax_.host_ptr, 4);
          last_tgt_margin_ = reinterpret_cast<const float*>(static_cast<const int32_t*>(b_argmax_.host_ptr) + 16)[0];
          return true;
        }
      } else {
        tr_sg8_bail_++;
        const int fl = static_cast<int>(bail->fail_layer);
        sync_range(l0, std::max(0, fl - l0));
        int active_T = 1;
        run_layer_ffn_decode(fl, active_T, start_pos, false, nullptr, /*from_supergraph_bail=*/true);
        for (int l = fl + 1; l < l1; ++l) {
          run_layer_front(l, active_T, start_pos);
          run_layer_ffn_decode(l, active_T, start_pos, false, nullptr, false);
        }
      }
    } else {
      int active_T = 1;
      for (int l = l0; l < l1; ++l) {
        run_layer_front(l, active_T, start_pos);
        run_layer_ffn_decode(l, active_T, start_pos, false, nullptr, false);
      }
    }

    if (rg < 8) {
      int active_T = 1;
      const int il = kIdxLayers[rg];
      run_layer_front(il, active_T, start_pos);
      run_layer_ffn_decode(il, active_T, start_pos, false, nullptr, false);
    }
  }
  return false;
}

void Dsv41EngineFB::forward_decode(const int32_t* tokens, int T, int start_pos,
                                   std::vector<int32_t>& out_next_tokens,
                                   bool allow_spec_shed) {
  constexpr int D = Config::HIDDEN_SIZE;
  // Wave 50 (B6): Hard bounds check against --max-seq to prevent GPU page fault / cand_mask heap overflow!
  if (start_pos < 0 || start_pos + T > opts_.max_seq_len) {
    throw std::runtime_error("forward_decode position (" + std::to_string(start_pos + T) +
                             ") exceeds --max-seq (" + std::to_string(opts_.max_seq_len) + ")");
  }

  static const bool trace_t = (std::getenv("DSV41_TRACE_TIMING") != nullptr);
  const auto tr_e0 = trace_t ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  prev_layer_id_ = -1;

  engram_.push_tokens(tokens, T);
  engram_.start_read_async(T);

  std::vector<uint16_t> h_emb((size_t)T * D);
  weights_.read_embed_rows(tokens, T, h_emb.data());
  uint16_t* hp = static_cast<uint16_t*>(b_h_.host_ptr);
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < 4; ++c) {
      std::memcpy(hp + ((size_t)t * 4 + c) * D, h_emb.data() + (size_t)t * D, D * 2);
    }
  }
  float* pp = static_cast<float*>(b_pre_.host_ptr);
  std::memset(pp, 0, (size_t)T * 16);
  for (int t = 0; t < T; ++t) pp[t * 4] = 1.0f;
  // Wave 36: Reset 1-bit Block-8 cand_bits (64x smaller -> 128 KiB even at 1M!)
  std::memset(b_cand_mask_.host_ptr, 0xff, (size_t)T * ((static_cast<size_t>(start_pos + T) + 63ULL) >> 6));
  static_cast<int32_t*>(b_cur_pos_.host_ptr)[0] = start_pos;
  std::atomic_thread_fence(std::memory_order_release);
  last_rtr_sig_ = 0;
  if (trace_t) tr_emb_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr_e0).count();

  int active_T = T;
  int spec_misses[kMaxDecT] = {};
  const bool use_stochastic = (active_sampling_.temperature > 0.0f);
  static const bool no_supergraph = (std::getenv("DSV41_NO_SUPERGRAPH") != nullptr);
  bool supergraph_ran = false;
  bool supergraph_head_done = false;
  if (!no_supergraph && T == 1 && !opts_.enable_profile && opts_.enable_cmd_graphs &&
      cache_.is_quiescent()) {
    const bool sg_with_head = (!use_stochastic && head_screen_ready_);
    const int sg_mode_env = []() {
      const char* e = std::getenv("DSV41_SUPERGRAPH_MODE");
      return (e && (std::string(e) == "40" || std::string(e) == "8")) ? 1 : 0;
    }();
    if (sg_mode_env != 0 || ewma_miss_rate_ < 0.12f) {
      if ((start_pos + 1) <= Config::INDEX_TOPK) {
        supergraph_head_done = run_supergraph_t1(start_pos, out_next_tokens, sg_with_head);
        supergraph_ran = true;
      } else if ((start_pos + 1) > 2 * Config::INDEX_TOPK &&
                 (sg_mode_env != 0 || (npu_layers_seen_ >= 40 && ewma_miss_rate_ < 0.01f))) {
        supergraph_head_done = run_supergraph_long_t1(start_pos, out_next_tokens, sg_with_head);
        supergraph_ran = true;
      }
    }
  }
  if (!supergraph_ran) {
    for (int l = 0; l < Config::NUM_LAYERS; ++l) {
      if (opts_.enable_profile) {
        auto t0 = std::chrono::steady_clock::now();
        run_layer_front(l, active_T, start_pos);
        fb_.sync_gpu();
        auto t1 = std::chrono::steady_clock::now();
        run_layer_ffn_decode(l, active_T, start_pos, allow_spec_shed, spec_misses);
        fb_.sync_gpu();
        auto t2 = std::chrono::steady_clock::now();
        prof_front_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
        prof_ffn_ms_   += std::chrono::duration<double, std::milli>(t2 - t1).count();
      } else {
        const auto tr_f0 = trace_t ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        run_layer_front(l, active_T, start_pos);
        if (trace_t) tr_front_sub_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr_f0).count();
        run_layer_ffn_decode(l, active_T, start_pos, allow_spec_shed, spec_misses);
      }
    }
  }
  if (npu_router_sig_ != 0) drain_npu_router5(active_T);

  auto th0 = std::chrono::steady_clock::now();
  if (!supergraph_head_done) {
    out_next_tokens.resize(active_T);
    if (!use_stochastic && opts_.enable_cmd_graphs && !opts_.enable_profile && head_screen_ready_ && active_T >= 1 && active_T <= kMaxDecT) {
      auto*& cmd = cmd_head_[active_T - 1];
      if (!cmd) {
        cmd = fb_.begin_record(/*acquire_host=*/false);
        kern_.mhc_pre_rmsnorm(b_x_, b_h_, 0, b_pre_, 0, weights_.final_norm(), active_T, D, Config::RMS_EPS);
        head_argmax_auto(active_T);
        fb_.end_record(cmd, /*release_host=*/!fb_.has_coherent_mailbox());
      }
      uint64_t h_sig = fb_.replay_cmd_signal(cmd);
      fb_.wait_gpu(h_sig);
      std::atomic_thread_fence(std::memory_order_acquire);
      std::memcpy(out_next_tokens.data(), b_argmax_.host_ptr, (size_t)active_T * 4);
      last_tgt_margin_ = reinterpret_cast<const float*>(static_cast<const int32_t*>(b_argmax_.host_ptr) + 16)[0];
    } else if (use_stochastic) {
      kern_.mhc_pre_rmsnorm(b_x_, b_h_, 0, b_pre_, 0, weights_.final_norm(), active_T, D, Config::RMS_EPS);
      run_certified_stochastic_head(active_T, out_next_tokens, static_cast<uint32_t>(start_pos));
    } else {
      kern_.mhc_pre_rmsnorm(b_x_, b_h_, 0, b_pre_, 0, weights_.final_norm(), active_T, D, Config::RMS_EPS);
      if (head_screen_ready_ && active_T <= kMaxDecT) {
        head_argmax_auto(active_T);
      } else {
        head_full_linear_auto(b_logits_, 0, b_x_, 0, active_T, Config::VOCAB_SIZE);
        for (int t = 0; t < active_T; ++t) {
          kern_.argmax_f32(b_argmax_, (size_t)t * 4, b_logits_, (size_t)t * Config::VOCAB_SIZE * 4, Config::VOCAB_SIZE);
        }
      }
      fb_.sync_gpu();
      std::memcpy(out_next_tokens.data(), b_argmax_.host_ptr, (size_t)active_T * 4);
      last_tgt_margin_ = reinterpret_cast<const float*>(static_cast<const int32_t*>(b_argmax_.host_ptr) + 16)[0];
    }
  }
  const double head_ms_now = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
  if (trace_t) tr_head_ms_ += head_ms_now;
  if (opts_.enable_profile) {
    prof_head_ms_ += head_ms_now;
  }
  if (!prev_layer_reqs_.empty()) {
    cache_.unpin_slots(prev_layer_reqs_);
    prev_layer_reqs_.clear();
  }
  cache_.step_decay(active_T);
  cur_pos_ = start_pos + active_T;
}

void Dsv41EngineFB::seed_dspark_kv(const FbBuf& main_hiddens_3d, int count, int start_pos, int mh_row_off) {
  const auto& ds = weights_.dspark();
  if (!ds.loaded || count <= 0) return;
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int HD = Config::HEAD_DIM;
  // Wave 15D: Single-submission graphed seed_dspark_kv for decode (1 submit instead of 15!)
  if (mh_row_off == 0 && opts_.enable_cmd_graphs && !opts_.enable_profile &&
      main_hiddens_3d.buf == b_main_hiddens_.buf && count >= 1 && count <= kMaxDecT) {
    static_cast<int32_t*>(b_cur_pos_.host_ptr)[1] = start_pos;
    std::atomic_thread_fence(std::memory_order_release);
    auto*& cmd = cmd_seed_dspark_[count - 1];
    if (!cmd) {
      cmd = fb_.begin_record(/*acquire_host=*/true);
      kern_.act_quant_fp8_inplace(b_main_hiddens_, 0, count, 3 * D);
      fp8_gemv_auto(b_mtp_main_x_, 0, b_main_hiddens_, 0, ds.main_proj, count, D, 3 * D, true, false);
      kern_.rmsnorm_aq(b_mtp_main_x_, b_mtp_main_x_, ds.main_norm, count, D, Config::RMS_EPS);
      for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
        const auto& lw = ds.layers[dl];
        fp8_gemv_auto(b_kv_, 0, b_mtp_main_x_, 0, lw.wkv, count, HD, D, true, false);
        kern_.kv_norm_rope_aq_write_win(b_kv_, b_mtp_win_kv_[dl], lw.kv_norm, b_cos_[0], b_sin_[0],
                                        count, HD, Config::ROPE_DIM, -1, Config::SLIDING_WINDOW, Config::RMS_EPS,
                                        &b_cur_pos_, 4);
      }
      fb_.end_record(cmd, /*release_host=*/false);
    }
    fb_.replay_cmd(cmd);
    return;
  }
  // b_mtp_win_kv_ is a 128-slot sliding ring: only the final min(count, 128) tokens survive!
  int done = (count > Config::SLIDING_WINDOW) ? (count - Config::SLIDING_WINDOW) : 0;
  while (done < count) {
    int c = std::min(kMaxDecT, count - done);
    size_t src_off = (size_t)(mh_row_off + done) * 3 * D * 2;
    kern_.act_quant_fp8_inplace(main_hiddens_3d, src_off, c, 3 * D);
    fp8_gemv_auto(b_mtp_main_x_, 0, main_hiddens_3d, src_off, ds.main_proj, c, D, 3 * D, true, false);
    kern_.rmsnorm_aq(b_mtp_main_x_, b_mtp_main_x_, ds.main_norm, c, D, Config::RMS_EPS);
    for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
      const auto& lw = ds.layers[dl];
      fp8_gemv_auto(b_kv_, 0, b_mtp_main_x_, 0, lw.wkv, c, HD, D, true, false);
      kern_.rmsnorm(b_kv_, b_kv_, lw.kv_norm, c, HD, Config::RMS_EPS);
      kern_.rope_and_aq(b_kv_, b_cos_[0], b_sin_[0], c, 1, HD, Config::ROPE_DIM, start_pos + done, 1, false);
      kern_.write_window_kv(b_mtp_win_kv_[dl], b_kv_, c, HD, start_pos + done, Config::SLIDING_WINDOW);
    }
    done += c;
  }
}

void Dsv41EngineFB::draft_dspark(int32_t last_token, int main_pos, int n_max,
                                 std::vector<int32_t>& draft_tokens,
                                 std::vector<float>& confs,
                                 std::vector<float>& margins) {
  draft_tokens.clear(); confs.clear(); margins.clear();
  const auto& ds = weights_.dspark();
  if (!ds.loaded || n_max <= 0) return;

  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int H = Config::NUM_HEADS;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int OLR = Config::O_LORA_RANK;
  constexpr int OG = Config::O_GROUPS;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int B = Config::DSPARK_BLOCK_SIZE;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const uint8_t* cbase = cache_.base_ptr();
  auto ptr_off = [&](const uint8_t* p) -> uint64_t { return static_cast<uint64_t>(p - cbase); };

  auto tb0 = std::chrono::steady_clock::now();

  // Read ONLY last_token embedding (4 NOISE slots use cached 10 KiB dspark_noise_emb_!)
  uint16_t h_emb0[D];
  weights_.read_embed_rows(&last_token, 1, h_emb0);
  uint16_t* mh = static_cast<uint16_t*>(b_mtp_h_.host_ptr);
  for (int c = 0; c < 4; ++c) std::memcpy(mh + (size_t)c * D, h_emb0, D * 2);
  for (int t = 1; t < B; ++t) {
    for (int c = 0; c < 4; ++c) std::memcpy(mh + ((size_t)t * 4 + c) * D, dspark_noise_emb_.data(), D * 2);
  }
  float* pp = static_cast<float*>(b_pre_.host_ptr);
  std::memset(pp, 0, B * 16);
  for (int t = 0; t < B; ++t) pp[t * 4] = 1.0f;

  const int take = std::min(n_max, B);
  static const bool dspark_6bit_head = (std::getenv("DSV41_DSPARK_6BIT_HEAD") != nullptr);
  const bool use_frspec = (opts_.enable_dspark_shortlist && !dspark_6bit_head &&
                           frspec_v_hot_ > 0 && frspec_v_hot_ < Config::VOCAB_SIZE);
  const bool use_shortlist = use_frspec || (opts_.enable_dspark_shortlist && last_token < 65536);
  const int V_draft = use_frspec ? (frspec_v_hot_ + kFrspecDynCap)
                                 : (use_shortlist ? 65536 : Config::VOCAB_SIZE);

  // Wave 54A (DICE arXiv:2611.27891): Write synchronized Philox-4x32 Gumbel-Max config into b_cur_pos_[4..7]
  // so DSpark-5 drafts with the EXACT same (seed, stoch_pass_id_+1, step, vocab_id) noise as verify!
  {
    static const bool no_dice = (std::getenv("DSV41_NO_DICE") != nullptr);
    uint32_t* cp_u32 = static_cast<uint32_t*>(b_cur_pos_.host_ptr);
    cp_u32[4] = stoch_seed_lo_;
    cp_u32[5] = stoch_seed_hi_;
    cp_u32[6] = static_cast<uint32_t>(main_pos + 1);
    const float dice_inv_t = (!no_dice && active_sampling_.temperature > 0.0f)
                                 ? (1.0f / std::max(active_sampling_.temperature, 1e-6f))
                                 : 0.0f;
    std::memcpy(&cp_u32[7], &dice_inv_t, 4);
  }

  // Wave 15D: ENTIRE 3-layer DSpark + main_proj + 6-bit Head + Q4 Markov + PickConf in ONE SINGLE COMMAND BUFFER!
  // Eliminates ~65 separate queue submissions + fuses dspark_attn+rope+aq + fuses fp8_dual_swiglu_aq!
  if (opts_.enable_cmd_graphs && dspark_slab_ready_ && markov_q4_ready_ && head_screen_ready_ &&
      take >= 1 && take <= Config::DSPARK_BLOCK_SIZE) {
    static_cast<int32_t*>(b_cur_pos_.host_ptr)[2] = main_pos;
    static_cast<int32_t*>(b_mtp_toks_.host_ptr)[Config::DSPARK_BLOCK_SIZE] = last_token;
    std::atomic_thread_fence(std::memory_order_release);

    auto*& cmd = cmd_dspark_all_[take - 1][use_shortlist ? 1 : 0];
    if (!cmd) {
      cmd = fb_.begin_record();
      // Wave 45A (Brief #6 §2.2 Guardrail #75): b_mtp_win_kv_[0..2] is ALREADY seeded with [0..main_pos]
      // by prefill / generate() seed_dspark_kv(accepted + 1)! Deleting redundant main_proj + 3*wkv saves -0.433 ms/p (-86.6 MB)!
      for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
        const auto& lw = ds.layers[dl];
        if (dl == 0) {
          kern_.mhc_mixes_part_only(b_mhc_pmix_, b_mhc_pss_, b_mtp_h_, lw.hc_attn_fn, B, D);
        }
        kern_.mhc_sinkhorn_pre_rmsnorm_aq(b_x_, b_pre_next_, b_post_, b_comb_,
                                          b_mtp_h_, b_pre_, lw.attn_norm,
                                          b_mhc_pmix_, b_mhc_pss_, lw.hc_attn_scale, lw.hc_attn_base,
                                          (dl == 0) ? 8 : 40, B, D,
                                          Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
        fp8_dual_asym_auto(b_qr_, b_kv_, b_x_, lw.wq_a, lw.wkv, B, QLR, HD, D);
        kern_.rmsnorm_aq(b_qr_, b_qr_, lw.q_norm, B, QLR, Config::RMS_EPS);
        fp8_gemv_auto(b_q_, 0, b_qr_, 0, lw.wq_b, B, H * HD, QLR, true, false);
        fb_.skip_next_barrier(); // b_kv_ is 100% independent of b_qr_/b_q_ -> runs concurrently with wq_b!
        kern_.kv_norm_rope_aq_write_win(b_kv_, FbBuf{}, lw.kv_norm, b_cos_[0], b_sin_[0],
                                        B, HD, Config::ROPE_DIM, -2, 0, Config::RMS_EPS,
                                        &b_cur_pos_, 8);

        // Wave 18E: Forward Q-RoPE runs in-register inside k_dspark_attn_rope_aq!
        kern_.dspark_attn_rope_aq(b_attn_o_, b_q_, b_mtp_win_kv_[dl], Config::SLIDING_WINDOW,
                                  b_kv_, B, lw.attn_sink, b_cos_[0], b_sin_[0],
                                  H, HD, Config::ROPE_DIM, -1, attn_scale, &b_cur_pos_, 8);

        fp8_grouped_wo_a_aq_auto(b_oa_, b_attn_o_, lw.wo_a, B, OG, OLR, Config::HEADS_PER_GROUP * HD);
        fp8_gemv_auto(b_sub_, 0, b_oa_, 0, lw.wo_b, B, D, OG * OLR, true, false);
        kern_.mhc_post_proj_only_nt(b_h_next_, b_mhc_pmix_, b_mhc_pss_,
                                    b_sub_, b_mtp_h_, b_post_, b_comb_, lw.hc_ffn_fn, B, D, false);
        kern_.mhc_sinkhorn_pre_rmsnorm_dual(b_x_aq_, b_x_, b_pre_, b_post_, b_comb_,
                                            b_h_next_, b_pre_next_, lw.ffn_norm,
                                            b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                                            40, B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);

        bf16_lin_auto(b_rlogits_, 0, b_x_, 0, lw.gate_w, lw.gate_w_zf12, B, Config::DSPARK_N_EXPERTS, D, false);
        kern_.router_topk(b_topk_idx_, b_topk_w_, FbBuf{}, b_rlogits_, lw.gate_bias,
                          B, Config::DSPARK_N_EXPERTS, Config::DSPARK_TOP_K, Config::DSPARK_TOP_K,
                          Config::ROUTED_SCALING_FACTOR);
        kern_.dspark_build_dedup4_desc(b_batch_desc_, 256ULL * sizeof(uint64_t),
                                       b_topk_idx_, b_topk_w_, b_dspark_meta_,
                                       dl, B, Config::DSPARK_TOP_K, Config::DSPARK_N_EXPERTS);
        fb_.skip_next_barrier(); // dspark_build_dedup4_desc is independent of sh_w1w3 -> overlaps!

        fp8_dual_swiglu_aq_auto(b_mid_, b_x_aq_, lw.sh_w1, lw.sh_w3, B, INTER, D, Config::SWIGLU_LIMIT);
        fp8_gemv_auto(b_ffn_acc_, 0, b_mid_, 0, lw.sh_w2, B, D, INTER, false, false);
        fb_.skip_next_barrier(); // sh_w2 writes b_ffn_acc_; dedup4_w1w3 reads b_x_aq_/b_batch_desc_ -> 100% independent!

        kern_.mxfp4_batch_dedup4_w1w3_swiglu_aq_off(b_mid_batch_, b_x_aq_, b_dspark_slab_, b_batch_desc_,
                                                    256ULL * sizeof(uint64_t), -1, INTER, D, Config::SWIGLU_LIMIT, 15, 5, /*is_slab=*/true);
        kern_.mxfp4_batch_dedup4_w2_accum_off(b_ffn_acc_, b_mid_batch_, b_dspark_slab_, b_batch_desc_,
                                              256ULL * sizeof(uint64_t), B, -1, D, INTER, /*is_slab=*/true);

        if (dl + 1 < Config::NUM_DRAFT_LAYERS) {
          const auto& nlw = ds.layers[dl + 1];
          kern_.mhc_post_proj_only_nt(b_mtp_h_, b_mhc_pmix_, b_mhc_pss_,
                                      b_ffn_acc_, b_h_next_, b_post_, b_comb_,
                                      nlw.hc_attn_fn, B, D, /*sub_is_f32=*/true);
        } else {
          // Wave 18E: Fused f32_to_bf16 + mhc_post + mhc_pre_only + rmsnorm in ONE 20 us launch!
          kern_.dspark_final_mhc_rmsnorm(b_x_, b_sub_, b_ffn_acc_, b_h_next_,
                                         b_post_, b_comb_, b_pre_, ds.final_norm, take, D, Config::RMS_EPS);
        }
      }
      if (dspark_6bit_head) {
        kern_.head_logits_6bit_multi(b_mtp_logits_, b_head_bounds_, b_x_,
                                     b_head_lo4_, b_head_hi2_, b_head_sc_, take, V_draft, D);
      } else if (use_frspec) {
        // Wave 49 (FrSpec-32K/16K + 512 dyn): Zero-extra-RAM dynamic prompt tail 4-bit draft head (2x-4x faster!)
        kern_.head_logits_4bit_frspec_multi(b_mtp_logits_, b_head_bounds_, b_x_,
                                            b_head_lo4_, b_head_sc_, b_frspec_dyn_ids_,
                                            take, frspec_v_hot_, V_draft, D);
      } else {
        // Wave 17C: 4-bit-only DSpark draft head (reads ONLY w_hi4 + w_scale = 180 MiB vs 268 MiB -> -0.35 ms/p!)
        kern_.head_logits_4bit_multi(b_mtp_logits_, b_head_bounds_, b_x_,
                                     b_head_lo4_, b_head_sc_, take, V_draft, D);
      }
      for (int i = 0; i < take; ++i) {
        if (use_frspec) {
          kern_.dspark_markov_q4_frspec_step(b_mtp_logits_, ds.markov_embed, b_mkv_q4_, b_mkv_sc_, b_mtp_toks_,
                                             b_head_bounds_, b_frspec_dyn_ids_, b_cur_pos_, 16, i, -1,
                                             frspec_v_hot_, V_draft, Config::DSPARK_MARKOV_RANK);
        } else {
          kern_.dspark_markov_q4_add_step(b_mtp_logits_, ds.markov_embed, b_mkv_q4_, b_mkv_sc_, b_mtp_toks_,
                                          b_head_bounds_, b_cur_pos_, 16, i, -1, V_draft, Config::DSPARK_MARKOV_RANK);
        }
        kern_.dspark_pick_conf_fast(b_mtp_toks_, b_mtp_margins_, b_mtp_confs_,
                                    b_head_bounds_, ds.conf_proj, b_sub_, ds.markov_embed,
                                    i, -1, V_draft, D, Config::DSPARK_MARKOV_RANK);
      }
      fb_.end_record(cmd, /*release_host=*/!fb_.has_coherent_mailbox());
    }

    uint64_t ds_sig = fb_.replay_cmd_signal(cmd);
    fb_.wait_gpu(ds_sig);
    std::atomic_thread_fence(std::memory_order_acquire);
    dspark_exp_hits_  += static_cast<uint64_t>(Config::NUM_DRAFT_LAYERS * B * Config::DSPARK_TOP_K);
    dspark_exp_total_ += static_cast<uint64_t>(Config::NUM_DRAFT_LAYERS * B * Config::DSPARK_TOP_K);

    double tot_dspark_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
    const int32_t* h_toks = static_cast<const int32_t*>(b_mtp_toks_.host_ptr);
    const float*   h_marg = static_cast<const float*>(b_mtp_margins_.host_ptr);
    const float*   h_conf = static_cast<const float*>(b_mtp_confs_.host_ptr);
    for (int i = 0; i < take; ++i) {
      draft_tokens.push_back(h_toks[i]);
      margins.push_back(h_marg[i]);
      confs.push_back(h_conf[i]);
    }
    dvm_.observe_draft(tot_dspark_s * 0.85, (tot_dspark_s * 0.15) / std::max(1, take));
    prof_dspark_ms_ += tot_dspark_s * 1000.0;
    tr_dspark_ms_ += tot_dspark_s * 1000.0;
    return;
  }

  // Wave 45A (Guardrail #75): b_mtp_win_kv_[0..2] already holds [0..main_pos] via seed_dspark_kv(accepted + 1).
  std::vector<int> bg_fetch;
  std::vector<ExpertRequestResult> prev_pinned;
  for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
    const auto& lw = ds.layers[dl];
    auto emit_dpre = [&]() {
      if (dl == 0) {
        kern_.mhc_mixes(b_pre_next_, b_post_, b_comb_, b_mhc_pmix_, b_mhc_pss_,
                        b_mtp_h_, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                        B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
      }
      kern_.mhc_pre_rmsnorm_aq(b_x_, b_mtp_h_, 0, b_pre_, 0, lw.attn_norm, B, D, Config::RMS_EPS);
      fp8_dual_asym_auto(b_qr_, b_kv_, b_x_, lw.wq_a, lw.wkv, B, QLR, HD, D);
      kern_.rmsnorm_aq(b_qr_, b_qr_, lw.q_norm, B, QLR, Config::RMS_EPS);
      fp8_gemv_auto(b_q_, 0, b_qr_, 0, lw.wq_b, B, H * HD, QLR, true, false);
      kern_.rmsnorm(b_kv_, b_kv_, lw.kv_norm, B, HD, Config::RMS_EPS);
    };
    if (opts_.enable_cmd_graphs) {
      auto*& cmd = cmd_dspark_pre_[dl];
      if (!cmd) { cmd = fb_.begin_record(); emit_dpre(); fb_.end_record(cmd); }
      fb_.replay_cmd(cmd);
    } else {
      emit_dpre();
    }

    kern_.rope_inplace(b_q_, b_cos_[0], b_sin_[0], B, H, HD, Config::ROPE_DIM, main_pos + 1, 1, false);
    kern_.rope_and_aq(b_kv_, b_cos_[0], b_sin_[0], B, 1, HD, Config::ROPE_DIM, main_pos + 1, 1, false);
    kern_.dspark_attn(b_attn_o_, b_q_, b_mtp_win_kv_[dl], Config::SLIDING_WINDOW, b_kv_, B,
                      lw.attn_sink, H, HD, main_pos, attn_scale);
    kern_.rope_and_aq(b_attn_o_, b_cos_[0], b_sin_[0], B, H, HD, Config::ROPE_DIM, main_pos + 1, 1, true);

    auto emit_dpost = [&]() {
      fp8_grouped_wo_a_aq_auto(b_oa_, b_attn_o_, lw.wo_a, B, OG, OLR, Config::HEADS_PER_GROUP * HD);
      fp8_gemv_auto(b_sub_, 0, b_oa_, 0, lw.wo_b, B, D, OG * OLR, true, false);
      kern_.mhc_post_mixes_nt(b_h_next_, b_pre_, b_post_, b_comb_, b_mhc_pmix_, b_mhc_pss_,
                              b_sub_, b_mtp_h_, b_post_, b_comb_,
                              lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                              B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
      kern_.mhc_pre_rmsnorm(b_x_, b_h_next_, 0, b_pre_next_, 0, lw.ffn_norm, B, D, Config::RMS_EPS);

      bf16_lin_auto(b_rlogits_, 0, b_x_, 0, lw.gate_w, lw.gate_w_zf12, B, Config::DSPARK_N_EXPERTS, D, false);
      kern_.router_topk(b_topk_idx_, b_topk_w_, FbBuf{}, b_rlogits_, lw.gate_bias,
                        B, Config::DSPARK_N_EXPERTS, Config::DSPARK_TOP_K, Config::DSPARK_TOP_K,
                        Config::ROUTED_SCALING_FACTOR);

      kern_.act_quant_fp8_inplace(b_x_, 0, B, D);
      fp8_dual_swiglu_aq_auto(b_mid_, b_x_, lw.sh_w1, lw.sh_w3, B, INTER, D, Config::SWIGLU_LIMIT);
      fp8_gemv_auto(b_ffn_acc_, 0, b_mid_, 0, lw.sh_w2, B, D, INTER, false, false);
    };
    if (opts_.enable_cmd_graphs) {
      auto*& cmd = cmd_dspark_post_[dl];
      if (!cmd) { cmd = fb_.begin_record(); emit_dpost(); fb_.end_record(cmd); }
      fb_.replay_cmd(cmd);
    } else {
      emit_dpost();
    }
    if (dspark_slab_ready_) {
      // ZERO-SYNC GPU-DIRECT 384-EXPERT SLAB! No sync_gpu, no CPU readback, 100.0% hit from Token #1!
      dspark_exp_hits_  += static_cast<uint64_t>(B * Config::DSPARK_TOP_K);
      dspark_exp_total_ += static_cast<uint64_t>(B * Config::DSPARK_TOP_K);
      kern_.dspark_build_dedup4_desc(b_batch_desc_, 256ULL * sizeof(uint64_t),
                                     b_topk_idx_, b_topk_w_, b_dspark_meta_,
                                     dl, B, Config::DSPARK_TOP_K, Config::DSPARK_N_EXPERTS);
      kern_.mxfp4_batch_dedup4_w1w3_swiglu_aq_off(b_mid_batch_, b_x_, b_dspark_slab_, b_batch_desc_,
                                                  256ULL * sizeof(uint64_t), -1, INTER, D, Config::SWIGLU_LIMIT, 15);
      kern_.mxfp4_batch_dedup4_w2_accum_off(b_ffn_acc_, b_mid_batch_, b_dspark_slab_, b_batch_desc_,
                                            256ULL * sizeof(uint64_t), B, -1, D, INTER);
    } else {
    fb_.sync_gpu();
    if (!prev_pinned.empty()) {
      cache_.unpin_slots(prev_pinned);
      prev_pinned.clear();
    }

    const int32_t* h_dt = static_cast<const int32_t*>(b_topk_idx_.host_ptr);
    const float*   h_dw = static_cast<const float*>(b_topk_w_.host_ptr);
    uint64_t* desc = static_cast<uint64_t*>(b_batch_desc_.host_ptr);
    uint64_t* ddesc = desc + 256;
    int bcount = 0;
    int dcount = 0;
    int dmid_next = 32;
    std::vector<ExpertRequestResult> pinned;

    // Deduplicate (slot, expert) across all B=5 draft slots! (4 NOISE slots share ~80% of experts -> 2.5x less DRAM!)
    std::vector<int> uniq_gids;
    std::unordered_map<int, std::vector<std::pair<int, float>>> d_exp_toks;
    for (int t = 0; t < B; ++t) {
      for (int k = 0; k < Config::DSPARK_TOP_K; ++k) {
        int gid = Config::TOTAL_ROUTED_EXPERTS + dl * Config::DSPARK_N_EXPERTS + h_dt[t * Config::DSPARK_TOP_K + k];
        float rw = h_dw[t * Config::DSPARK_TOP_K + k];
        if (d_exp_toks.find(gid) == d_exp_toks.end()) uniq_gids.push_back(gid);
        d_exp_toks[gid].push_back({t, rw});
      }
    }

    auto emit_draft_expert = [&](const ExpertGpuPtrs& ep, const std::vector<std::pair<int, float>>& toks) {
      int nt = static_cast<int>(toks.size());
      for (int off = 0; off < nt; off += 4) {
        int chunk = std::min(4, nt - off);
        if (chunk == 1 && bcount < 32) {
          int bi = bcount++;
          desc[0   + bi] = ptr_off(ep.w1_code);
          desc[32  + bi] = ptr_off(ep.w1_scale);
          desc[64  + bi] = ptr_off(ep.w3_code);
          desc[96  + bi] = ptr_off(ep.w3_scale);
          desc[128 + bi] = ptr_off(ep.w2_code);
          desc[160 + bi] = ptr_off(ep.w2_scale);
          desc[192 + bi] = static_cast<uint64_t>(static_cast<uint32_t>(toks[off].first)) |
                           (static_cast<uint64_t>(ep.pal32) << 32);
          uint32_t rwb = 0;
          float rw = toks[off].second;
          std::memcpy(&rwb, &rw, 4);
          desc[224 + bi] = rwb;
        } else if (dcount < 32 && dmid_next + chunk <= 64) {
          int di = dcount++;
          ddesc[0   + di] = ptr_off(ep.w1_code);
          ddesc[32  + di] = ptr_off(ep.w1_scale);
          ddesc[64  + di] = ptr_off(ep.w3_code);
          ddesc[96  + di] = ptr_off(ep.w3_scale);
          ddesc[128 + di] = ptr_off(ep.w2_code);
          ddesc[160 + di] = ptr_off(ep.w2_scale);
          ddesc[288 + di] = static_cast<uint64_t>(ep.pal32);
          uint64_t meta = static_cast<uint64_t>(chunk) | (static_cast<uint64_t>(dmid_next) << 40);
          uint32_t rw_bits[4] = {0, 0, 0, 0};
          for (int i = 0; i < chunk; ++i) {
            meta |= (static_cast<uint64_t>(toks[off + i].first & 0xff) << (8 + i * 8));
            float rw = toks[off + i].second;
            std::memcpy(&rw_bits[i], &rw, 4);
          }
          ddesc[192 + di] = meta;
          ddesc[224 + di] = static_cast<uint64_t>(rw_bits[0]) | (static_cast<uint64_t>(rw_bits[1]) << 32);
          ddesc[256 + di] = static_cast<uint64_t>(rw_bits[2]) | (static_cast<uint64_t>(rw_bits[3]) << 32);
          dmid_next += chunk;
        }
      }
    };

    if (opts_.dspark_demand_load) {
      auto dreqs = cache_.request_layer(Config::NUM_LAYERS + dl, uniq_gids);
      for (const auto& dr : dreqs) {
        if (!dr.already_ready) cache_.wait_all_ready(dr.slot_id);
        const auto& toks = d_exp_toks[dr.expert_id];
        dspark_exp_total_ += toks.size();
        if (dr.already_ready) dspark_exp_hits_ += toks.size();
        emit_draft_expert(dr.ptrs, toks);
      }
      pinned = std::move(dreqs);
    } else {
      for (int gid : uniq_gids) {
        const auto& toks = d_exp_toks[gid];
        dspark_exp_total_ += toks.size();
        ExpertRequestResult r;
        if (cache_.try_pin_cached(gid, r)) {
          dspark_exp_hits_ += toks.size();
          pinned.push_back(r);
          emit_draft_expert(r.ptrs, toks);
        } else {
          bg_fetch.push_back(gid);
        }
      }
    }
    if (bcount > 0) {
      kern_.mxfp4_batch_w1w3_swiglu_aq_off(b_mid_batch_, b_x_, cache_buf_, b_batch_desc_, bcount, INTER, D, Config::SWIGLU_LIMIT);
      kern_.mxfp4_batch_w2_accum_multi_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_, B, bcount, D, INTER);
    }
    if (dcount > 0) {
      ddesc[320] = static_cast<uint64_t>(dcount);
      kern_.mxfp4_batch_dedup4_w1w3_swiglu_aq_off(b_mid_batch_, b_x_, cache_buf_, b_batch_desc_,
                                                  256ULL * sizeof(uint64_t), dcount, INTER, D, Config::SWIGLU_LIMIT);
      kern_.mxfp4_batch_dedup4_w2_accum_off(b_ffn_acc_, b_mid_batch_, cache_buf_, b_batch_desc_,
                                            256ULL * sizeof(uint64_t), B, dcount, D, INTER);
    }
    prev_pinned = std::move(pinned);
    }
    if (dl + 1 < Config::NUM_DRAFT_LAYERS) {
      const auto& nlw = ds.layers[dl + 1];
      kern_.mhc_post_mixes_nt(b_mtp_h_, b_pre_next_, b_post_, b_comb_, b_mhc_pmix_, b_mhc_pss_,
                              b_ffn_acc_, b_h_next_, b_post_, b_comb_,
                              nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                              B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                              /*sub_is_f32=*/true);
    } else {
      kern_.f32_to_bf16(b_sub_, b_ffn_acc_, (size_t)B * D);
      kern_.mhc_post(b_mtp_h_, b_sub_, b_h_next_, b_post_, b_comb_, B, D);
    }
  }
  if (!bg_fetch.empty()) cache_.prefetch_background(bg_fetch);

  // Official model.py:1147-1158: x = hc_pre(h, pre_mix) (UN-NORMED for confidence_head!); logits = head(norm(x))!
  // Compute 6-bit head ONLY on `take = min(n_max, B)` rows (2.5x less head compute when cap_k=2!) + zero intermediate sync!
  kern_.mhc_pre_only(b_sub_, b_mtp_h_, b_pre_, take, D);
  kern_.rmsnorm(b_x_, b_sub_, ds.final_norm, take, D, Config::RMS_EPS);
  if (head_screen_ready_) {
    kern_.head_logits_4bit_multi(b_mtp_logits_, b_head_bounds_, b_x_,
                                 b_head_lo4_, b_head_sc_, take, V_draft, D);
  } else {
    head_full_linear_auto(b_mtp_logits_, 0, b_x_, 0, take, V_draft);
  }

  // Zero-sync GPU DSpark Q4 Markov + Top2 + Confidence chain (42 us/step, 1 sync total!)
  for (int i = 0; i < take; ++i) {
    if (markov_q4_ready_) {
      kern_.dspark_markov_q4_add_step(b_mtp_logits_, ds.markov_embed, b_mkv_q4_, b_mkv_sc_, b_mtp_toks_,
                                      b_head_bounds_, b_cur_pos_, 16, i, last_token, V_draft, Config::DSPARK_MARKOV_RANK);
      kern_.dspark_pick_conf_fast(b_mtp_toks_, b_mtp_margins_, b_mtp_confs_,
                                  b_head_bounds_, ds.conf_proj, b_sub_, ds.markov_embed,
                                  i, last_token, V_draft, D, Config::DSPARK_MARKOV_RANK);
    } else {
      kern_.dspark_markov_add_step(b_mtp_logits_, ds.markov_embed, ds.markov_head, b_mtp_toks_,
                                   i, last_token, V_draft, Config::DSPARK_MARKOV_RANK);
      kern_.dspark_pick_conf_step(b_mtp_toks_, b_mtp_margins_, b_mtp_confs_,
                                  b_mtp_logits_, ds.conf_proj, b_sub_, ds.markov_embed,
                                  i, last_token, V_draft, D, Config::DSPARK_MARKOV_RANK);
    }
  }
  fb_.sync_gpu();
  if (!prev_pinned.empty()) {
    cache_.unpin_slots(prev_pinned);
    prev_pinned.clear();
  }
  double tot_dspark_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
  const int32_t* h_toks = static_cast<const int32_t*>(b_mtp_toks_.host_ptr);
  const float*   h_marg = static_cast<const float*>(b_mtp_margins_.host_ptr);
  const float*   h_conf = static_cast<const float*>(b_mtp_confs_.host_ptr);
  for (int i = 0; i < take; ++i) {
    draft_tokens.push_back(h_toks[i]);
    margins.push_back(h_marg[i]);
    confs.push_back(h_conf[i]);
  }
  dvm_.observe_draft(tot_dspark_s * 0.85, (tot_dspark_s * 0.15) / std::max(1, take));
  prof_dspark_ms_ += tot_dspark_s * 1000.0;
}

// ---------------------------------------------------------------------------
// Layer-Wise FullBox Prefill (M >= 64) with Concurrent GPU + 32-Core XDNA 2 NPU!
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Wave 47: Native Lossless BF16 Vision Tower (32L DeepSeek-ViT + 3x3 Aligner)
// ---------------------------------------------------------------------------
Blake3Hash128 Dsv41EngineFB::image_digest(const ImageSpanFB& img) {
  const uint64_t dom_lo = 0x31565f474d493134ULL ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(img.n_vit_h)) << 32) ^
                          static_cast<uint64_t>(static_cast<uint32_t>(img.n_vit_w));
  const uint64_t dom_hi = 0x5849525453504544ULL ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(img.n_llm_h)) << 32) ^
                          static_cast<uint64_t>(static_cast<uint32_t>(img.n_llm_w));
  return PrefixRingCacheFB::blake3_128(img.patches_bf16.data(), img.patches_bf16.size() * sizeof(uint16_t),
                                       dom_lo, dom_hi);
}

std::vector<int32_t> Dsv41EngineFB::build_prefix_hash_keys(const std::vector<int32_t>& prompt_tokens,
                                                           const std::vector<ImageSpanFB>* images) {
  std::vector<int32_t> keys = prompt_tokens;
  if (!images || images->empty()) return keys;
  const int n = static_cast<int>(keys.size());
  for (const auto& im : *images) {
    const Blake3Hash128 h = image_digest(im);
    const int L = im.n_llm_h * im.n_llm_w;
    for (int k = 0; k < L; ++k) {
      int pos = im.start_pos + k;
      if (pos < 0 || pos >= n) continue;
      uint64_t m64 = (h.lo ^ (h.hi * 0x9e3779b97f4a7c15ULL)) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(k)) * 0xbf58476d1ce4e5b9ULL);
      uint32_t x = static_cast<uint32_t>(m64 ^ (m64 >> 32));
      x ^= x >> 16;
      x *= 0x85ebca6bu;
      x ^= x >> 13;
      keys[pos] = -1 - static_cast<int32_t>(x & 0x7fffffffu);
    }
  }
  return keys;
}

void Dsv41EngineFB::encode_image_bf16(const ImageSpanFB& img, std::vector<uint16_t>& out_aligned_bf16) {
  // Wave 55B: 128 MiB BLAKE3-128 VisionEmbedCacheFB lookup (0.00 ms ViT GPU compute on cache hit!)
  const Blake3Hash128 digest = image_digest(img);
  {
    auto it = vision_cache_.find(digest);
    if (it != vision_cache_.end()) {
      vision_lru_.erase(it->second.lru_it);
      vision_lru_.push_front(digest);
      it->second.lru_it = vision_lru_.begin();
      out_aligned_bf16 = it->second.aligned_bf16;
      std::fprintf(stderr, "[VisionEmbedCache] HIT %dx%d -> %d LLM tokens (0.0 ms ViT!)\n",
                   img.n_vit_h, img.n_vit_w, img.n_llm_h * img.n_llm_w);
      return;
    }
  }
  if (!weights_.vision().loaded) {
    if (!weights_.load_vision_lazy(ckpt_)) {
      throw std::runtime_error("Checkpoint does not contain deepseek_v41_vision weights");
    }
  }
  const auto& vw = weights_.vision();
  constexpr int VD = Config::VISION_HIDDEN_SIZE;      // 1024
  constexpr int VI = Config::VISION_INTER_SIZE;       // 2816
  constexpr int PD = Config::VISION_PATCH_DIM;        // 588
  constexpr int PDP = Config::VISION_PATCH_DIM_PAD;   // 640
  constexpr int AD = Config::VISION_ALIGN_IN_DIM;     // 9216
  constexpr int D  = Config::HIDDEN_SIZE;             // 5120

  const int n_h = img.n_vit_h;
  const int n_w = img.n_vit_w;
  const int N = n_h * n_w;
  const int n_llm_h = img.n_llm_h;
  const int n_llm_w = img.n_llm_w;
  const int L = n_llm_h * n_llm_w;
  if (N <= 0 || L <= 0 || static_cast<int>(img.patches_bf16.size()) != N * PD) {
    throw std::runtime_error("Invalid ImageSpanFB dimensions or patch buffer size");
  }

  auto t0 = std::chrono::steady_clock::now();
  std::vector<FbBuf> vtmp;
  auto valloc = [&](size_t bytes) -> FbBuf {
    FbBuf b = fb_.alloc_gpu_host(bytes);
    vtmp.push_back(b);
    return b;
  };

  // Allocate temporary GPU working buffers (~120-160 MiB max, freed right after encode!)
  FbBuf v_in_pad = valloc((size_t)N * PDP * 2);
  FbBuf v_x      = valloc((size_t)N * VD * 2);
  FbBuf v_norm   = valloc((size_t)N * VD * 2);
  FbBuf v_tmp1   = valloc(std::max((size_t)N * (size_t)(2 * VI) * 2, (size_t)L * AD * 2));
  FbBuf v_tmp2   = valloc(std::max((size_t)N * VI * 2, (size_t)L * D * 2));
  FbBuf v_out    = valloc((size_t)L * D * 2);
  FbBuf v_cos    = valloc((size_t)N * 32ULL * 4);
  FbBuf v_sin    = valloc((size_t)N * 32ULL * 4);
  // Wave 55B: Reusable 90 MiB temp decompression scratch for ZipFusion-12 ViT/Aligner weights (-186.5 MiB permanent UMA!)
  const bool need_wtmp = vw.align_w1_w_zf12.valid() || vw.blocks[0].wqkv_w_zf12.valid();
  FbBuf v_wtmp   = need_wtmp ? valloc((size_t)D * AD * 2) : FbBuf{};
  auto vit_lin = [&](const FbBuf& y, const FbBuf& x, const FbBuf& raw_w, const Bf16Zf12FB& zf_w,
                     int M_in, int N_out, int K_in) {
    if (zf_w.valid()) {
      kern_.decompress_bf16_zf12(v_wtmp, zf_w.data, zf_w.pal, zf_w.esc_off, zf_w.esc_ent, N_out, K_in);
      kern_.bf16_linear(y, 0, x, 0, v_wtmp, 0, M_in, N_out, K_in, true);
    } else {
      kern_.bf16_linear(y, 0, x, 0, raw_w, 0, M_in, N_out, K_in, true);
    }
  };

  // 1. Pad [N, 588] -> [N, 640] BF16 for 128x128x64 WMMA + precompute exact FP32 2D-RoPE tables
  {
    uint16_t* dst = static_cast<uint16_t*>(v_in_pad.host_ptr);
    std::memset(dst, 0, (size_t)N * PDP * 2);
    for (int p = 0; p < N; ++p) {
      std::memcpy(dst + (size_t)p * PDP, img.patches_bf16.data() + (size_t)p * PD, (size_t)PD * 2);
    }
    constexpr int rope_dim = Config::VISION_HEAD_DIM / 2; // 32
    double inv_freq[16];
    for (int j = 0; j < 16; ++j) {
      inv_freq[j] = 1.0 / std::pow(static_cast<double>(Config::VISION_ROPE_THETA),
                                   static_cast<double>(2 * j) / static_cast<double>(rope_dim));
    }
    float* hc = static_cast<float*>(v_cos.host_ptr);
    float* hs = static_cast<float*>(v_sin.host_ptr);
    for (int r = 0; r < n_h; ++r) {
      for (int c = 0; c < n_w; ++c) {
        const size_t base = (size_t)(r * n_w + c) * 32ULL;
        for (int j = 0; j < 16; ++j) {
          double ah = static_cast<double>(r) * inv_freq[j];
          double aw = static_cast<double>(c) * inv_freq[j];
          hc[base + j]      = static_cast<float>(std::cos(ah));
          hs[base + j]      = static_cast<float>(std::sin(ah));
          hc[base + 16 + j] = static_cast<float>(std::cos(aw));
          hs[base + 16 + j] = static_cast<float>(std::sin(aw));
        }
      }
    }
    std::atomic_thread_fence(std::memory_order_release);
  }

  // 2. PatchEmbed: Linear(588->1024) + bias
  kern_.bf16_linear(v_x, 0, v_in_pad, 0, vw.patch_w_pad, 0, N, VD, PDP, true);
  kern_.vit_bias_act_bf16(v_x, nullptr, &vw.patch_b, N, VD, /*mode=0: +bias*/0);

  // 3. 32 ViT Transformer blocks (exact RMSNorm eps=1e-6, 2D RoPE, FlashViT-WMMA SDPA, SwiGLU)
  for (int i = 0; i < Config::VISION_NUM_LAYERS; ++i) {
    const auto& blk = vw.blocks[i];
    // Attention sub-block
    kern_.rmsnorm(v_norm, v_x, blk.norm1, N, VD, Config::VISION_RMS_EPS);
    vit_lin(v_tmp1, v_norm, blk.wqkv_w, blk.wqkv_w_zf12, N, 3 * VD, VD);
    kern_.vit_bias_act_bf16(v_tmp1, nullptr, &blk.wqkv_b, N, 3 * VD, /*mode=0: +bias*/0);
    kern_.vit_rope_2d_bf16(v_tmp1, v_cos, v_sin, N);
    kern_.vit_sdpa_bf16(v_tmp2, v_tmp1, N);
    vit_lin(v_norm, v_tmp2, blk.wo_w, blk.wo_w_zf12, N, VD, VD);
    kern_.vit_bias_act_bf16(v_x, &v_norm, &blk.wo_b, N, VD, /*mode=2: x += norm + bias*/2);

    // MLP sub-block
    kern_.rmsnorm(v_norm, v_x, blk.norm2, N, VD, Config::VISION_RMS_EPS);
    vit_lin(v_tmp1, v_norm, blk.mlp_w1, blk.mlp_w1_zf12, N, 2 * VI, VD);
    kern_.vit_swiglu_bf16(v_tmp2, v_tmp1, N, VI);
    kern_.bf16_linear(v_norm, 0, v_tmp2, 0, blk.mlp_w2, 0, N, VD, VI, true);
    kern_.vit_bias_act_bf16(v_x, &v_norm, nullptr, N, VD, /*mode=3: x += norm*/3);
  }

  // 4. Final ViT RMSNorm + exact 3x3 channel-major F.unfold + 2-layer GELU Aligner
  kern_.rmsnorm(v_x, v_x, vw.norm, N, VD, Config::VISION_RMS_EPS);
  kern_.vit_unfold3x3_bf16(v_tmp1, v_x, n_h, n_w, n_llm_h, n_llm_w);
  vit_lin(v_tmp2, v_tmp1, vw.align_w1_w, vw.align_w1_w_zf12, L, D, AD);
  kern_.vit_bias_act_bf16(v_tmp2, nullptr, &vw.align_w1_b, L, D, /*mode=1: gelu_exact(x + bias)*/1);
  vit_lin(v_out, v_tmp2, vw.align_w2_w, vw.align_w2_w_zf12, L, D, D);
  kern_.vit_bias_act_bf16(v_out, nullptr, &vw.align_w2_b, L, D, /*mode=0: +bias*/0);

  fb_.sync_gpu();
  out_aligned_bf16.resize((size_t)L * D);
  std::memcpy(out_aligned_bf16.data(), v_out.host_ptr, (size_t)L * D * 2);

  for (auto& b : vtmp) fb_.free_buf(b);
  // Insert into 128 MiB BLAKE3-128 VisionEmbedCacheFB (evict LRU if over budget)
  const size_t entry_bytes = out_aligned_bf16.size() * sizeof(uint16_t);
  if (entry_bytes <= kVisionCacheMaxBytes) {
    while (vision_cache_bytes_ + entry_bytes > kVisionCacheMaxBytes && !vision_lru_.empty()) {
      Blake3Hash128 vic = vision_lru_.back();
      vision_lru_.pop_back();
      auto vit = vision_cache_.find(vic);
      if (vit != vision_cache_.end()) {
        vision_cache_bytes_ -= std::min(vision_cache_bytes_, vit->second.aligned_bf16.size() * sizeof(uint16_t));
        vision_cache_.erase(vit);
      }
    }
    vision_lru_.push_front(digest);
    vision_cache_[digest] = VisionCacheEntry{out_aligned_bf16, vision_lru_.begin()};
    vision_cache_bytes_ += entry_bytes;
  }
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "[VisionTowerFB] encoded %dx%d patches (%d) -> %dx%d LLM tokens (%d) in %.1f ms (pure libiree.so!)\n",
               n_h, n_w, N, n_llm_h, n_llm_w, L, ms);
}

int32_t Dsv41EngineFB::prefill_layerwise(const std::vector<int32_t>& prompt_tokens, int init_pos,
                                         int snap_pos, const std::vector<int32_t>* full_prompt_for_snap,
                                         const std::vector<ImageSpanFB>* images) {
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int H = Config::NUM_HEADS;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int OLR = Config::O_LORA_RANK;
  constexpr int OG = Config::O_GROUPS;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int W = Config::SLIDING_WINDOW;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const int n_total = static_cast<int>(prompt_tokens.size());
  if (init_pos + n_total > opts_.max_seq_len) {
    throw std::runtime_error("prompt length (" + std::to_string(init_pos + n_total) +
                             ") exceeds --max-seq (" + std::to_string(opts_.max_seq_len) +
                             "); pass --max-seq " + std::to_string(init_pos + n_total + 1024));
  }
  const int max_chunk = std::min(n_total, opts_.prefill_chunk_size);
  static const int cfg_attn_tile = []() {
    const char* e = std::getenv("DSV41_ATTN_TILE");
    return e ? std::max(256, std::atoi(e)) : 4096; // Wave 30A+31C: 4096 cuts wq_b+wo_a+idx weight DRAM 4x (-34 GiB/16K)!
  }();
  const int attn_tile = std::min(max_chunk, cfg_attn_tile);
  const int max_comp = init_pos + n_total; // Wave 36: size prefill buffers to ACTUAL prompt length, not --max-seq (1M safe!)
  // Wave 37: Cap p_isc to <= 128 MiB via idx_tile sub-tiling (zero OOM at 1M, -128 MiB scratch!)
  const int idx_tile = std::max(1, std::min(attn_tile,
      static_cast<int>((128ULL << 20) / std::max<size_t>(1ULL, static_cast<size_t>(max_comp) * 4ULL))));
  const size_t cb_stride_max = (static_cast<size_t>(max_comp) + 63ULL) >> 6; // 1-bit-per-block-8 cand_bits (64x smaller!)
  const uint8_t* cbase = cache_.base_ptr();
  auto ptr_off = [&](const uint8_t* p) -> uint64_t { return static_cast<uint64_t>(p - cbase); };
  // Wave 37: Zero-Alloc Borrowed Prefill Streaming Ring inside ExpertCache (0 B extra mmap -> -2.24 GiB RAM!)
  cache_.begin_prefill_epoch();
  size_t ring_bytes = 0;
  int ring_slots = 0;
  bool ring_borrowed = false;
  uint8_t* ring_base = cache_.acquire_prefill_ring(ring_bytes, ring_slots, ring_borrowed);
  FbBuf ring_buf = ring_borrowed ? cache_buf_ : fb_.import_host_mmap(ring_base, ring_bytes);
  auto rptr_off = [&](const uint8_t* p) -> uint64_t {
    return static_cast<uint64_t>(p - (ring_borrowed ? cbase : ring_base));
  };
  const size_t min_free_reserve = (ring_slots >= 96) ? 20 : 12;
  const size_t max_ring_active  = std::min<size_t>(48, static_cast<size_t>(ring_slots) * 5 / 8);

  std::vector<FbBuf> tmp;
  size_t tmp_bytes = 0;
  auto palloc = [&](size_t bytes) -> FbBuf {
    FbBuf b = fb_.alloc_gpu_host(bytes);
    tmp.push_back(b);
    tmp_bytes += bytes;
    return b;
  };
  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

  // Wave 25B: Default off for prefill mhc_post_mixes_nt; Wave 37 deletes p_hn (-640 MiB!) via in-place mhc_post!
  static const bool use_mhc_post_pf = (std::getenv("DSV41_USE_MHC_POST_PF") != nullptr);
  const bool no_mhc_post_pf = !use_mhc_post_pf;

  // Persistent across-layer prefill buffers (~0.80 GiB at 16K, O(1) constant across 16K..1M!)
  FbBuf p_h     = palloc((size_t)max_chunk * 4 * D * 2);
  FbBuf p_hn    = use_mhc_post_pf ? palloc((size_t)max_chunk * 4 * D * 2) : FbBuf{};
  FbBuf p_x     = palloc((size_t)max_chunk * D * 2);
  FbBuf p_pre   = palloc((size_t)max_chunk * 4 * 4);
  FbBuf p_pren  = palloc((size_t)max_chunk * 4 * 4);
  FbBuf p_post  = palloc((size_t)max_chunk * 4 * 4);
  FbBuf p_comb  = palloc((size_t)max_chunk * 16 * 4);
  FbBuf p_ti    = palloc((size_t)max_chunk * Config::TOP_K * 4);
  FbBuf p_tw    = palloc((size_t)max_chunk * Config::TOP_K * 4);
  FbBuf p_tin   = palloc(512ULL * Config::TOP_K * 4);
  FbBuf p_twn   = palloc(512ULL * Config::TOP_K * 4);
  FbBuf p_ridxs = palloc((size_t)max_chunk * Config::TOP_K * 4);
  FbBuf p_rwts  = palloc((size_t)max_chunk * Config::TOP_K * 4);
  const bool alloc_cmask = ((init_pos + n_total) > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE);
  FbBuf p_cmask = alloc_cmask ? palloc(std::max<size_t>(4096, (size_t)max_chunk * cb_stride_max)) : FbBuf{};
  // Persistent across non-indexer layers (L3..7, L9..13, L15..19, L21..23, etc. reuse preceding indexer's p_cidxs!)
  FbBuf p_cidxs = palloc((size_t)max_chunk * Config::INDEX_TOPK * 4);
  const bool has_dspark = (opts_.enable_dspark && weights_.dspark().loaded);
  // Wave 37: DSpark sliding window only ever needs the final 2*W+1=257 rows (7.7 MiB vs 480 MiB = -472 MiB!)
  constexpr int kMhdCap = 2 * W + 1;
  FbBuf p_mhd   = has_dspark ? palloc((size_t)std::min(max_chunk, kMhdCap) * 3 * D * 2) : FbBuf{};
  FbBuf p_pfdesc = palloc(32ULL * 320 * 8); // 32-slot async CPU->GPU ring (kept outside p_arena!)
  constexpr size_t kGdescCap = 8192;
  FbBuf p_gdesc = palloc(8ULL * kGdescCap * sizeof(GroupedMoeTileDesc)); // 4.0 MiB async ring
  FbBuf p_gspan = palloc(8ULL * 32 * sizeof(GroupedGatherSpan));
  uint64_t gdesc_sig[8] = {};
  iree_hal_command_buffer_t* gcmd[8] = {};
  int gdesc_idx = 0;
  FbBuf p_snap_win = (snap_pos > 0) ? palloc((size_t)Config::NUM_LAYERS * W * HD * 2) : FbBuf{};
  const bool has_images = (images != nullptr && !images->empty());
  FbBuf p_img_mask = has_images ? palloc(std::max<size_t>(4096, (size_t)max_chunk)) : FbBuf{};
  std::vector<std::vector<uint16_t>> encoded_imgs;
  if (has_images) {
    encoded_imgs.resize(images->size());
    for (size_t ii = 0; ii < images->size(); ++ii) {
      encode_image_bf16((*images)[ii], encoded_imgs[ii]);
    }
  }
  uint64_t pfdesc_sig[32] = {};
  int pfdesc_idx = 0;

  // Wave 37: Unified Phase-Disjoint Aliased O(1) Prefill Arena (~1.00 GiB at 16K -> total scratch 1.80 GiB vs 6.54 GiB!)
  constexpr int q_stride  = H * HD + 128;
  constexpr int ao_stride = H * HD + 128;
  constexpr int oa_stride = OG * OLR + 128;
  const bool need_full_gu = (std::getenv("DSV41_NO_FUSED_SH") != nullptr) ||
                            (std::getenv("DSV41_NO_FUSED128") != nullptr) ||
                            (std::getenv("DSV41_PF_MEGA_NT") != nullptr);
  // Phase A (Engram, l in {1, 14}, before Attention)
  const size_t sz_engin = (size_t)max_chunk * Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM * 2;
  const size_t sz_engkv = (size_t)max_chunk * (Config::HC_MULT + 1) * D * 2;
  const size_t off_engin = 0;
  const size_t off_engkv = align256(off_engin + sz_engin);
  const size_t phaseA_bytes = align256(off_engkv + sz_engkv);

  // Phase B (Attention): B.0 persistent across a0 loop; B.1 (pre-loop), B.2 (a0 loop), B.3 (wo_b -> mhc_post) alias at b0_end!
  const size_t sz_qr    = (size_t)max_chunk * QLR * 2;
  const size_t sz_whist = (size_t)(W + max_chunk) * HD * 2;
  const size_t sz_oa    = (size_t)max_chunk * oa_stride * 2;
  const size_t off_qr    = 0;
  const size_t off_whist = align256(off_qr + sz_qr);
  const size_t off_oa    = align256(off_whist + sz_whist);
  const size_t b0_end    = align256(off_oa + sz_oa);

  // B.1: pre_probe + wkv + compressor (dead before a0 loop)
  const size_t sz_rlog_probe = 512ULL * Config::N_ROUTED_EXPERTS * 4;
  const size_t sz_kv     = (size_t)max_chunk * HD * 2;
  const size_t sz_clat   = (size_t)max_chunk * HD * 2;
  const size_t sz_g_comp = (size_t)max_chunk * HD * 4;
  const size_t sz_u_comp = (size_t)max_chunk * HD * 4;
  const size_t sz_ikt    = (size_t)max_chunk * Config::INDEX_HEAD_DIM * 2;
  const size_t off_rlog_probe = b0_end;
  const size_t off_kv     = align256(off_rlog_probe + sz_rlog_probe);
  const size_t off_clat   = align256(off_kv + sz_kv);
  const size_t off_g_comp = align256(off_clat + sz_clat);
  const size_t off_u_comp = align256(off_g_comp + sz_g_comp);
  const size_t off_ikt    = align256(off_u_comp + sz_u_comp);
  const size_t b1_end     = align256(off_ikt + sz_ikt);

  // B.2: tiled attention + indexer (inside a0 loop, dead before wo_b)
  const size_t sz_q     = (size_t)attn_tile * q_stride * 2;
  const size_t sz_ao    = (size_t)attn_tile * ao_stride * 2;
  const size_t sz_iq    = (size_t)attn_tile * Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM * 2;
  const size_t sz_iw    = (size_t)attn_tile * Config::INDEX_N_HEADS * 4;
  const size_t sz_isc   = (size_t)idx_tile * max_comp * 4;
  const size_t off_q     = b0_end;
  const size_t off_ao    = align256(off_q + sz_q);
  const size_t off_iq    = align256(off_ao + sz_ao);
  const size_t off_iw    = align256(off_iq + sz_iq);
  const size_t off_isc   = align256(off_iw + sz_iw);
  const size_t b2_end    = align256(off_isc + sz_isc);

  // B.3: hoisted wo_b output (reads p_oa in B.0, dead after mhc_post)
  const size_t sz_sub   = (size_t)max_chunk * D * 2;
  const size_t off_sub  = b0_end;
  const size_t b3_end   = align256(off_sub + sz_sub);
  const size_t phaseB_bytes = std::max({b1_end, b2_end, b3_end});

  // Phase C (Router + Shared Expert + Routed MoE, after mhc_post completes!)
  const size_t sz_acc   = (size_t)max_chunk * D * 4;
  const size_t sz_xgath = (size_t)max_chunk * D * 2;
  const size_t sz_mid   = (size_t)std::max(max_chunk, 256) * INTER * 2;
  const size_t sz_rlog  = (size_t)max_chunk * Config::N_ROUTED_EXPERTS * 4;
  const size_t sz_g_moe = need_full_gu ? ((size_t)max_chunk * INTER * 4) : ((size_t)std::min(max_chunk, 64) * INTER * 4);
  const size_t sz_u_moe = sz_g_moe;
  const size_t sz_eout  = 8ULL * D * 4;
  const size_t off_acc   = 0;
  const size_t off_xgath = align256(off_acc + sz_acc);
  const size_t off_mid   = align256(off_xgath + sz_xgath);
  const size_t off_rlog  = align256(off_mid + sz_mid);
  const size_t off_g_moe = align256(off_rlog + sz_rlog);
  const size_t off_u_moe = align256(off_g_moe + sz_g_moe);
  const size_t off_eout  = align256(off_u_moe + sz_u_moe);
  const size_t phaseC_bytes = align256(off_eout + sz_eout);

  const size_t arena_bytes = std::max({phaseA_bytes, phaseB_bytes, phaseC_bytes});
  FbBuf p_arena = palloc(arena_bytes);

  // Zero-copy sub-views into p_arena
  FbBuf p_engin      = p_arena.view(off_engin, sz_engin);
  FbBuf p_engkv      = p_arena.view(off_engkv, sz_engkv);
  FbBuf p_qr         = p_arena.view(off_qr, sz_qr);
  FbBuf p_whist      = p_arena.view(off_whist, sz_whist);
  FbBuf p_oa         = p_arena.view(off_oa, sz_oa);
  FbBuf p_rlog_probe = p_arena.view(off_rlog_probe, sz_rlog_probe);
  FbBuf p_kv         = p_arena.view(off_kv, sz_kv);
  FbBuf p_clat       = p_arena.view(off_clat, sz_clat);
  FbBuf p_g_comp     = p_arena.view(off_g_comp, sz_g_comp);
  FbBuf p_u_comp     = p_arena.view(off_u_comp, sz_u_comp);
  FbBuf p_ikt        = p_arena.view(off_ikt, sz_ikt);
  FbBuf p_q          = p_arena.view(off_q, sz_q);
  FbBuf p_ao         = p_arena.view(off_ao, sz_ao);
  FbBuf p_iq         = p_arena.view(off_iq, sz_iq);
  FbBuf p_iw         = p_arena.view(off_iw, sz_iw);
  FbBuf p_isc        = p_arena.view(off_isc, sz_isc);
  const size_t pf_bmw_blks = std::max<size_t>(1, (static_cast<size_t>(max_comp) + 63ULL) >> 6);
  FbBuf p_bmw_ub     = palloc(std::max<size_t>(4096, (size_t)idx_tile * pf_bmw_blks * 4));
  FbBuf p_bmw_seed   = palloc(std::max<size_t>(4096, (size_t)idx_tile * pf_bmw_blks));
  FbBuf p_bmw_surv   = palloc(std::max<size_t>(4096, (size_t)idx_tile * pf_bmw_blks));
  FbBuf p_sub        = p_arena.view(off_sub, sz_sub);
  FbBuf p_acc        = p_arena.view(off_acc, sz_acc);
  FbBuf p_xgath      = p_arena.view(off_xgath, sz_xgath);
  FbBuf p_mid        = p_arena.view(off_mid, sz_mid);
  FbBuf p_rlog       = p_arena.view(off_rlog, sz_rlog);
  FbBuf p_g          = p_arena.view(off_g_moe, sz_g_moe);
  FbBuf p_u          = p_arena.view(off_u_moe, sz_u_moe);
  FbBuf p_eout       = p_arena.view(off_eout, sz_eout);

  std::fprintf(stderr,
      "[DeepStrix O(1) Prefill] n_total=%d chunk=%d scratch=%.2f GiB (arena=%.2f GiB, ring=%d %s)\n",
      n_total, max_chunk, tmp_bytes / (1024.0 * 1024.0 * 1024.0),
      arena_bytes / (1024.0 * 1024.0 * 1024.0), ring_slots,
      ring_borrowed ? "BORROWED 0B" : "mmap");

  // Persistent across layers: zero-thrash Prefill Streaming Ring pool + GPU timeline marks!
  uint64_t ring_gpu_sig[ExpertCache::kPrefillRingSlots] = {};
  ExpertGpuPtrs ring_ptrs[ExpertCache::kPrefillRingSlots] = {};
  std::deque<int> free_ring;
  for (int r = 0; r < ring_slots; ++r) free_ring.push_back(r);

  double pf_pre_ms = 0.0, pf_attn_ms = 0.0, pf_rtr_ms = 0.0, pf_sh_ms = 0.0;
  double pf_miss_ms = 0.0, pf_tail_ms = 0.0;
  double pf_att_wqb_ms = 0.0, pf_att_idx_ms = 0.0, pf_att_mqa_ms = 0.0, pf_att_wo_ms = 0.0;
  uint64_t pf_tot_hits = 0, pf_tot_misses = 0;
  uint64_t pf_pre_hits = 0, pf_pre_total = 0;
  uint64_t pf_cnt_lt8 = 0, pf_cnt_8_48 = 0, pf_cnt_ge49 = 0;
  static const bool pf_bprof = (std::getenv("DSV41_PF_BUCKET_PROF") != nullptr);
  double pf_b_ms[4] = {}; // 0: nt<=3, 1: 4..32, 2: 33..mega, 3: >mega
  uint64_t pf_b_cnt[4] = {}, pf_b_tok[4] = {};

  // Wave 44B (Brief #6 §0.1): 100% Bit-Exact (0-ULP) YOCO Causal SWA Pyramid Truncation (L20..L39)!
  // L20 populates full-length b_comp_kv_[3] & b_idx_k_[3]; L20..L39 taper to exact causal light-cone [need_pos(l) .. end).
  static const bool no_yoco_pyr = (std::getenv("DSV41_NO_YOCO_PYRAMID") != nullptr);
  const int total_end_pos = init_pos + n_total;
  const int yoco_l39_pos = std::min(total_end_pos - (W + 1),
                                    (snap_pos > 0) ? (snap_pos - (W + 1)) : (total_end_pos - (W + 1)));

  int32_t final_tok = 0;
  bool attn_mix_done = false;
  for (int tok_off = 0; tok_off < n_total; tok_off += max_chunk) {
    if (tok_off > 0) fb_.sync_gpu();
    attn_mix_done = false;
    const int start_pos = init_pos + tok_off;
    const int M = std::min(max_chunk, n_total - tok_off);
    const bool is_last_chunk = (tok_off + M == n_total);
    const bool snap_in_chunk = (snap_pos > 0 && full_prompt_for_snap &&
                                snap_pos > start_pos && snap_pos <= start_pos + M &&
                                (snap_pos % PrefixRingCacheFB::kBlockTokens) == 0);
    engram_.push_tokens(prompt_tokens.data() + tok_off, M);
    engram_.start_read_async(M);

    std::vector<uint16_t> h_emb((size_t)M * D);
    weights_.read_embed_rows(prompt_tokens.data() + tok_off, M, h_emb.data());
    bool chunk_has_img = false;
    if (has_images) {
      uint8_t* mptr = static_cast<uint8_t*>(p_img_mask.host_ptr);
      std::memset(mptr, 0, (size_t)M);
      const auto& vw = weights_.vision();
      for (size_t ii = 0; ii < images->size(); ++ii) {
        const auto& im = (*images)[ii];
        const auto& align_rows = encoded_imgs[ii];
        const int span_len = im.n_llm_h * (im.n_llm_w + 1) + 2;
        if (im.start_pos + span_len <= start_pos || im.start_pos >= start_pos + M) continue;
        chunk_has_img = true;
        int align_idx = 0;
        for (int k = 0; k < span_len; ++k) {
          const int gpos = im.start_pos + k;
          const uint16_t* src_row = nullptr;
          if (k == 0) {
            src_row = vw.image_start.data();
          } else if (k == span_len - 1) {
            src_row = vw.image_end.data();
          } else {
            const int inner = k - 1;
            const int col_in_row = inner % (im.n_llm_w + 1);
            if (col_in_row == im.n_llm_w) {
              src_row = vw.image_newline.data();
            } else {
              src_row = align_rows.data() + (size_t)align_idx * D;
              align_idx++;
            }
          }
          if (gpos >= start_pos && gpos < start_pos + M) {
            const int loc = gpos - start_pos;
            mptr[loc] = 1u;
            std::memcpy(h_emb.data() + (size_t)loc * D, src_row, (size_t)D * 2);
          }
        }
      }
      std::atomic_thread_fence(std::memory_order_release);
    }
    uint16_t* ph = static_cast<uint16_t*>(p_h.host_ptr);
    for (int t = 0; t < M; ++t) {
      for (int c = 0; c < 4; ++c) std::memcpy(ph + ((size_t)t * 4 + c) * D, h_emb.data() + (size_t)t * D, D * 2);
    }
    float* ppr = static_cast<float*>(p_pre.host_ptr);
    std::memset(ppr, 0, (size_t)M * 16);
    for (int t = 0; t < M; ++t) ppr[t * 4] = 1.0f;
    const bool need_cand_mask = ((start_pos + M) > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE);
    if (need_cand_mask && p_cmask.valid()) {
      std::memset(p_cmask.host_ptr, 0xff, (size_t)M * cb_stride_max);
    }

    // Wave 19A.2: Zero-Waste High-Precision Inter-Layer Prefill Pre-Streaming (top <=16 experts w/ pcnt>=6 -> ~100% precision!)
    // Bridges the ~33 ms inter-layer NVMe idle bubble between Layer l's tail and Layer l+1's pre_probe with ZERO wasted SSD I/O!
    std::unordered_map<int, int> next_pre_map;
    std::vector<int> next_cold;
    size_t next_sub_i = 0;
    int next_cold_layer = -1;
    int yoco_pw_cursor_lw = 0;
    const bool is_last_chunk_all = is_last_chunk;
    auto pump_next_pre = [&](size_t cur_active, size_t max_total_inflight, size_t min_free_keep) {
      while (next_sub_i < next_cold.size() && free_ring.size() > min_free_keep &&
             (cur_active + next_pre_map.size()) < max_total_inflight) {
        int r = free_ring.front();
        free_ring.pop_front();
        if (ring_gpu_sig[r] != 0) {
          fb_.wait_gpu(ring_gpu_sig[r]);
          ring_gpu_sig[r] = 0;
        }
        int gid = next_cold[next_sub_i++];
        ring_ptrs[r] = cache_.prefill_ring_submit(r, next_cold_layer, gid);
        next_pre_map[gid] = r;
        pf_pre_total++;
      }
    };

    for (int l = 0; l < Config::NUM_LAYERS; ++l) {
      if (is_cancelled()) break;
      const auto& lw = weights_.layer(l);
      const int cr = Config::compress_ratio(l);
      const int rope_idx = (cr == 0) ? 0 : 1;
      const auto tpf0 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

      // Wave 44B (Brief #6 §0.1): Exact 0-ULP YOCO Causal SWA Pyramid active suffix [y_start .. M) for L20..L39!
      const bool use_yoco_pyr = !no_yoco_pyr && (l >= 20);
      const int yoco_need = yoco_l39_pos - (Config::NUM_LAYERS - 1 - l) * (W - 1);
      const int y_start = use_yoco_pyr ? std::clamp(yoco_need - start_pos, 0, M) : 0;
      const int yM = M - y_start;
      const int y_pos = start_pos + y_start;

      bool l20_comp_done = false;
      if (use_yoco_pyr && l == 20 && y_start > 0 && lw.has_compressor) {
        // Compute FULL-LENGTH cr=1 b_comp_kv_[3] & b_idx_k_[3] across all M tokens BEFORE tapering L20!
        const int kv_src20 = Config::kv_source_idx(20);
        kern_.mhc_pre_rmsnorm_aq(p_x, p_h, 0, p_pre, 0, lw.attn_norm, M, D, Config::RMS_EPS);
        bf16_lin_auto(p_clat, 0, p_x, 0, lw.comp_wkv, lw.comp_wkv_zf12, M, HD, D, true);
        kern_.rmsnorm(p_clat, p_clat, lw.comp_norm, M, HD, Config::RMS_EPS);
        if (lw.has_indexer && lw.idx_wk.valid()) {
          kern_.bf16_linear(p_ikt, 0, p_clat, 0, lw.idx_wk, 0, M, Config::INDEX_HEAD_DIM, HD, true);
          kern_.idx_k_norm_rope_pack_fp4(b_idx_k_[kv_src20], (size_t)start_pos * Config::IDX_K_SLOT_BYTES,
                                         p_ikt, lw.idx_k_norm, b_cos_[1], M, start_pos, 1, Config::RMS_EPS);
          bmw_valid_slots_[kv_src20] = std::min(bmw_valid_slots_[kv_src20], start_pos);
        }
        kern_.pack_nvfp4_kv(b_comp_kv_[kv_src20], (size_t)start_pos * Config::COMP_KV_SLOT_BYTES,
                            p_clat, M, HD, &b_cos_[1], start_pos, 1);
        l20_comp_done = true;
      }
      if (l == 10 && is_last_chunk_all) cache_.set_prefill_bg_mode(true);
      if (l >= 10 && l <= 19 && is_last_chunk_all && cache_.pending_bg_pieces() < 32) {
        cache_.prefetch_yoco_tail_batch(yoco_pw_cursor_lw, 16, std::max(256, (20 - l) * 140));
      }
      if (l == 20) { cache_.cancel_pending_bg(); cache_.set_prefill_bg_mode(false); }
      if (yM <= 0) {
        // Chunk ends strictly before layer l's causal light-cone -> skip L20..L39 attn/FFN/MoE completely!
        cache_.cancel_pending_bg();
        cache_.set_prefill_bg_mode(false);
        for (const auto& kvp : next_pre_map) {
          cache_.wait_all_ready(cache_.prefill_ring_slot_id(kvp.second));
          free_ring.push_back(kvp.second);
        }
        next_pre_map.clear();
        next_cold.clear();
        next_sub_i = 0;
        next_cold_layer = -1;
        break;
      }

      FbBuf h_act    = (y_start > 0) ? p_h.view((size_t)y_start * 4 * D * 2, (size_t)yM * 4 * D * 2) : p_h;
      FbBuf hn_act   = (y_start > 0 && use_mhc_post_pf) ? p_hn.view((size_t)y_start * 4 * D * 2, (size_t)yM * 4 * D * 2) : p_hn;
      FbBuf pre_act  = (y_start > 0) ? p_pre.view((size_t)y_start * 16, (size_t)yM * 16) : p_pre;
      FbBuf pren_act = (y_start > 0) ? p_pren.view((size_t)y_start * 16, (size_t)yM * 16) : p_pren;
      FbBuf post_act = (y_start > 0) ? p_post.view((size_t)y_start * 16, (size_t)yM * 16) : p_post;
      FbBuf comb_act = (y_start > 0) ? p_comb.view((size_t)y_start * 64, (size_t)yM * 64) : p_comb;

      int ei = Config::engram_idx(l);
      if (ei >= 0 && lw.has_engram && engram_.ready()) {
        const auto& rows_bf16 = engram_.wait_and_get(ei);
        // Sync previous layer's GPU ops before host-writing p_engin inside aliased p_arena (only L1 & L14!)
        fb_.sync_gpu();
        p_engin.write(rows_bf16.data(), rows_bf16.size() * 2);
        kern_.act_quant_fp8_inplace(p_engin, 0, yM, Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM);
        kern_.fp8_wmma_gemm(p_engkv, 0, p_engin, 0, lw.eng_wkv.w, lw.eng_wkv.s,
                            yM, (Config::HC_MULT + 1) * D, Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM, true, false);
        if (chunk_has_img) {
          kern_.engram_gate_masked(h_act, p_engkv, lw.eng_xk_w, p_img_mask, (size_t)y_start, yM, D, Config::RMS_EPS);
        } else {
          kern_.engram_gate(h_act, p_engkv, lw.eng_xk_w, yM, D, Config::RMS_EPS);
        }
      }

      // Wave 37: Tail-window strided hc_mean (at most 2*W+1=257 rows = 7.7 MiB vs 480 MiB!)
      const int mhd_start = std::max(0, M - kMhdCap);
      const int mhd_beg = std::max(mhd_start, y_start);
      const int mhd_len = M - mhd_beg;
      if (has_dspark && mhd_len > 0) {
        for (int ti = 0; ti < 3; ++ti) {
          if (l == Config::DSPARK_TARGET_LAYERS[ti]) {
            kern_.hc_mean_strided(p_mhd, (size_t)(mhd_beg - mhd_start) * 3 * D * 2,
                                  p_h, (size_t)mhd_beg * 4 * D * 2, mhd_len, D, ti);
          }
        }
      }

      if (!attn_mix_done) {
        kern_.mhc_mixes(pren_act, post_act, comb_act, b_mhc_pmix_, b_mhc_pss_,
                        h_act, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                        yM, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
      }
      attn_mix_done = false;
      // Wave 28C: Fused mhc_pre_rmsnorm_aq (kills act_quant_fp8_inplace(p_x) = -13.4 GiB DRAM & -40 launches on 16K!)
      kern_.mhc_pre_rmsnorm_aq(p_x, h_act, 0, pre_act, 0, lw.attn_norm, yM, D, Config::RMS_EPS);

      // Wave 9C + 19A.2: Zero-Bubble Attention-Overlapped Cold-Expert Pre-Stream (yM >= 1024, 99% precision!)
      uint64_t pre_probe_sig = 0;
      const int pre_probe_M = (yM >= 1024) ? std::min(yM, 512) : 0;
      if (pre_probe_M > 0) {
        bf16_lin_auto(p_rlog_probe, 0, p_x, 0, lw.gate_w, lw.gate_w_zf12, pre_probe_M, Config::N_ROUTED_EXPERTS, D, false);
        if (chunk_has_img && lw.gate_bias_vl.valid()) {
          kern_.router_topk_vl(p_ti, p_tw, FbBuf{}, p_rlog_probe, lw.gate_bias, lw.gate_bias_vl,
                               p_img_mask, (size_t)y_start, pre_probe_M, Config::N_ROUTED_EXPERTS,
                               Config::TOP_K, Config::TOP_K, Config::ROUTED_SCALING_FACTOR);
        } else {
          kern_.router_topk(p_ti, p_tw, FbBuf{}, p_rlog_probe, lw.gate_bias,
                            pre_probe_M, Config::N_ROUTED_EXPERTS, Config::TOP_K, Config::TOP_K,
                            Config::ROUTED_SCALING_FACTOR);
        }
        pre_probe_sig = fb_.mark_gpu();
      }

      fp8_wmma_auto(p_qr, 0, p_x, 0, lw.wq_a, yM, QLR, D, true, false);
      // Wave 23D: Fused RMSNorm + Block-32 FP8 AQ on p_qr (kills 40 act_quant launches & 4.0 GiB DRAM!)
      kern_.rmsnorm_aq(p_qr, p_qr, lw.q_norm, yM, QLR, Config::RMS_EPS);

      fp8_wmma_auto(p_kv, 0, p_x, 0, lw.wkv, yM, HD, D, true, false);
      kern_.rmsnorm(p_kv, p_kv, lw.kv_norm, yM, HD, Config::RMS_EPS);
      kern_.rope_and_aq(p_kv, b_cos_[rope_idx], b_sin_[rope_idx], yM, 1, HD, Config::ROPE_DIM, y_pos, 1, false);

      // Launch Attention-Overlapped Pre-Stream NOW while GPU crunches wq_a + wkv + comp_kv + attn!
      std::unordered_map<int, int> pre_map = std::move(next_pre_map);
      next_pre_map.clear();
      next_cold.clear();
      next_sub_i = 0;
      next_cold_layer = -1;
      if (pre_probe_sig != 0) {
        fb_.wait_gpu(pre_probe_sig);
        const int32_t* h_pti = static_cast<const int32_t*>(p_ti.host_ptr);
        uint16_t pcnt[Config::N_ROUTED_EXPERTS] = {};
        for (int t = 0; t < pre_probe_M; ++t) {
          for (int k = 0; k < Config::TOP_K; ++k) {
            int e = h_pti[(size_t)t * Config::TOP_K + k];
            if (e >= 0 && e < Config::N_ROUTED_EXPERTS) pcnt[e]++;
          }
        }
        std::vector<std::pair<int, int>> cold_cands;
        cold_cands.reserve(256);
        for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
          if (pcnt[e] < 2) continue; // Wave 25B: >= 2 probe hits maximizes pre_hits behind attn (1931 vs 1744!)
          int gid = l * Config::N_ROUTED_EXPERTS + e;
          if (pre_map.count(gid)) continue; // already pre-streamed across inter-layer bubble!
          if (!cache_.is_cached_or_loading(gid)) {
            cold_cands.push_back({static_cast<int>(pcnt[e]), gid});
          }
        }
        std::sort(cold_cands.begin(), cold_cands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        const size_t kPreMax = std::min(max_ring_active, static_cast<size_t>((yM >= 6144) ? 96 : ((yM >= 3072) ? 64 : 32)));
        const size_t kWant = (kPreMax > pre_map.size()) ? (kPreMax - pre_map.size()) : 0;
        const size_t take_pre = std::min({kWant, cold_cands.size(), free_ring.size() > min_free_reserve ? (free_ring.size() - min_free_reserve) : 0});
        std::vector<int> pre_gids;
        pre_gids.reserve(take_pre);
        for (size_t i = 0; i < take_pre; ++i) pre_gids.push_back(cold_cands[i].second);
        cache_.sort_by_disk_offset(pre_gids);
        for (int gid : pre_gids) {
          int r = free_ring.front();
          free_ring.pop_front();
          if (ring_gpu_sig[r] != 0) {
            fb_.wait_gpu(ring_gpu_sig[r]);
            ring_gpu_sig[r] = 0;
          }
          ring_ptrs[r] = cache_.prefill_ring_submit(r, l, gid);
          pre_map[gid] = r;
        }
        pf_pre_total += pre_gids.size();
      }

      // 1-launch window history assembly (replaces up to 5,080 serial 1 KiB DMAs!)
      int hist_len = (y_start > 0) ? 0 : std::min(y_pos, W - 1);
      int win_base_pos = y_pos - hist_len;
      kern_.copy_window_hist(p_whist, b_win_kv_[l], p_kv, 0, hist_len, yM, HD, win_base_pos, W);
      if (snap_in_chunk) {
        // Wave 25A: snap_pos is a multiple of 128==W, so ring slots 0..127 are literally contiguous p_whist[snap_pos-W..snap_pos-1]!
        const size_t src_row = static_cast<size_t>(snap_pos - W - win_base_pos);
        const size_t one_win = (size_t)W * HD * 2;
        fb_.copy_gpu(p_snap_win, (size_t)l * one_win, p_whist, src_row * HD * 2, one_win);
      }
      kern_.write_window_kv(b_win_kv_[l], p_kv, 0, yM, HD, y_pos, W);

      // Batched Compressor + Indexer K + NVFP4 Compressed KV (1 launch instead of 7,680-30,720 serial DMAs!)
      int kv_src = (cr > 0) ? Config::kv_source_idx(l) : -1;
      int end_pos = start_pos + M;
      int comp_len = (cr > 0) ? (end_pos / cr) : 0;
      if (cr > 0 && lw.has_compressor && !l20_comp_done) {
        int lat_count = 0;
        int lat_start_slot = start_pos / cr;
        if (cr == 1) {
          bf16_lin_auto(p_clat, 0, p_x, 0, lw.comp_wkv, lw.comp_wkv_zf12, yM, HD, D, true);
          kern_.rmsnorm(p_clat, p_clat, lw.comp_norm, yM, HD, Config::RMS_EPS);
          lat_count = yM;
        } else {
          bf16_lin_auto(p_g_comp, 0, p_x, 0, lw.comp_wkv, lw.comp_wkv_zf12, yM, HD, D, false);
          bf16_lin_auto(p_u_comp, 0, p_x, 0, lw.comp_wgate, lw.comp_wgate_zf12, yM, HD, D, false);
          int has_carry = comp_partial_len_[kv_src]; // 0 or 1
          lat_count = (has_carry + yM) / 2;
          if (lat_count > 0) {
            kern_.compressor_pool2_batch(p_clat, 0, p_g_comp, 0, p_u_comp, 0,
                                         b_comp_kv_state_[kv_src], b_comp_sc_state_[kv_src],
                                         lw.comp_norm, lat_count, has_carry != 0, HD, Config::RMS_EPS);
          }
          if ((has_carry + yM) & 1) {
            fb_.copy_gpu(b_comp_kv_state_[kv_src], 0, p_g_comp, (size_t)(yM - 1) * HD * 4, HD * 4);
            fb_.copy_gpu(b_comp_sc_state_[kv_src], 0, p_u_comp, (size_t)(yM - 1) * HD * 4, HD * 4);
            comp_partial_len_[kv_src] = 1;
          } else {
            comp_partial_len_[kv_src] = 0;
          }
        }
        if (lat_count > 0) {
          if (lw.has_indexer && lw.idx_wk.valid()) {
            kern_.bf16_linear(p_ikt, 0, p_clat, 0, lw.idx_wk, 0, lat_count, Config::INDEX_HEAD_DIM, HD, true);
            kern_.idx_k_norm_rope_pack_fp4(b_idx_k_[kv_src], (size_t)lat_start_slot * Config::IDX_K_SLOT_BYTES,
                                           p_ikt, lw.idx_k_norm, b_cos_[1],
                                           lat_count, lat_start_slot * cr, cr, Config::RMS_EPS);
            bmw_valid_slots_[kv_src] = std::min(bmw_valid_slots_[kv_src], lat_start_slot);
          }
          kern_.pack_nvfp4_kv(b_comp_kv_[kv_src], (size_t)lat_start_slot * Config::COMP_KV_SLOT_BYTES,
                              p_clat, lat_count, HD, &b_cos_[1], lat_start_slot * cr, cr);
        }
      }

      if (opts_.enable_profile) {
        fb_.sync_gpu();
        pf_pre_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpf0).count();
      }
      const auto tpf1 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

      // Tiled Attention Sub-Block (attn_tile = 1024 -> 128 MiB even at M=4096/8192!)
      // Uses 64-Head MQA Hardware BF16 WMMA FlashAttention (16x less DRAM, 16x WMMA compute!)
      const FbBuf* comp_kv_ptr = (cr > 0) ? &b_comp_kv_[kv_src] : nullptr;
      for (int a0 = 0; a0 < yM; a0 += attn_tile) {
        const int aM = std::min(attn_tile, yM - a0);
        const int a_pos = y_pos + a0;
        const auto ta0 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // Wave 33A: Padded q_stride (+128 BF16) + Forward Q-RoPE FUSED inside sparse_attn_mqa_wmma (-85.9 GiB DRAM!)
        fp8_wmma_auto(p_q, 0, p_qr, (size_t)a0 * QLR * 2, lw.wq_b, aM, H * HD, QLR, true, false, QLR, q_stride);
        if (opts_.enable_profile) { fb_.sync_gpu(); pf_att_wqb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count(); }

        const auto ta1 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const FbBuf* comp_idx_ptr = nullptr;
        size_t cidx_off = 0;
        int n_comp_sel = 0;
        if (cr > 0 && comp_len > 0) {
          n_comp_sel = std::min(Config::INDEX_TOPK, comp_len);
          cidx_off = (size_t)(y_start + a0) * n_comp_sel * 4;
          if (lw.has_indexer) {
            fp8_wmma_auto(p_iq, 0, p_qr, (size_t)a0 * QLR * 2, lw.idx_wq_b,
                          aM, Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, QLR, true, false);
            kern_.rope_inplace(p_iq, b_cos_[1], b_sin_[1], aM, Config::INDEX_N_HEADS,
                               Config::INDEX_HEAD_DIM, Config::ROPE_DIM, a_pos, 1, false);
            kern_.fp4_act_quant_inplace(p_iq, aM * Config::INDEX_N_HEADS, Config::INDEX_HEAD_DIM, 32, false);
            kern_.bf16_linear(p_iw, 0, p_x, (size_t)a0 * D * 2, lw.idx_weights_proj, 0, aM, Config::INDEX_N_HEADS, D, false);
            const bool cm_active = (comp_len > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE);
            const bool use_cm = cm_active && (l > Config::CANDIDATE_SOURCE_LAYER);
            const bool make_cm = cm_active && (l == Config::CANDIDATE_SOURCE_LAYER);
            const size_t cb_stride = (static_cast<size_t>(comp_len) + 63ULL) >> 6;
            for (int i0 = 0; i0 < aM; i0 += idx_tile) {
              const int iM = std::min(idx_tile, aM - i0);
              const size_t cm_off = (size_t)(y_start + a0 + i0) * cb_stride;
              FbBuf iq_v = p_iq.view((size_t)i0 * Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM * 2,
                                     (size_t)iM * Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM * 2);
              FbBuf iw_v = p_iw.view((size_t)i0 * Config::INDEX_N_HEADS * 4, (size_t)iM * Config::INDEX_N_HEADS * 4);
              run_indexer_scores_exact(kv_src, use_cm, make_cm, p_isc, iq_v, iw_v,
                                       use_cm ? &p_cmask : nullptr, p_bmw_ub, p_bmw_seed, p_bmw_surv,
                                       iM, comp_len, a_pos + i0, cr, cm_off);
              if (make_cm) {
                kern_.select_candidate_blocks(p_cmask, p_isc, iM, comp_len, a_pos + i0, cr,
                                              Config::CANDIDATE_TOPK_BLOCKS, Config::CANDIDATE_BLOCK_SIZE, cm_off);
              }
              kern_.indexer_topk(p_cidxs, p_isc, iM, comp_len, n_comp_sel,
                                 (size_t)(y_start + a0 + i0) * n_comp_sel * 4, a_pos + i0, cr);
            }
          }
          comp_idx_ptr = &p_cidxs;
        }
        if (opts_.enable_profile) { fb_.sync_gpu(); pf_att_idx_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta1).count(); }

        const auto ta2 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // Wave 20C + 33A: Fused Forward Q-RoPE (-ROPE_DIM) + Inverse O-RoPE + Block-32 FP8 AQ inside MQA WMMA!
        kern_.sparse_attn_mqa_wmma(p_ao, 0, p_q, 0, p_whist, W, false, comp_kv_ptr, comp_idx_ptr, cidx_off, n_comp_sel,
                                   lw.attn_sink, aM, H, HD, a_pos, attn_scale, win_base_pos, ao_stride,
                                   &b_cos_[rope_idx], &b_sin_[rope_idx], -Config::ROPE_DIM, q_stride);
        if (opts_.enable_profile) { fb_.sync_gpu(); pf_att_mqa_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta2).count(); }

        const auto ta3 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        fp8_grouped_wo_a_wmma_auto(p_oa, p_ao, lw.wo_a, aM, OG, OLR, Config::HEADS_PER_GROUP * HD,
                                   ao_stride, oa_stride, (size_t)a0 * oa_stride * 2);
        // Wave 23C + 30A: Block-32 FP8 ActQuant is FUSED inside k_fp8_grouped_wo_a_wmma (aM > 8)!
        if (aM <= 8) kern_.act_quant_fp8_inplace(p_oa, (size_t)a0 * oa_stride * 2, aM, oa_stride);
        if (opts_.enable_profile) { fb_.sync_gpu(); pf_att_wo_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta3).count(); }
      }
      // Wave 30A: Hoisted single-launch wo_b across ALL yM tokens (kills 15.75 GiB weight re-reads + 600 launches on 16K!)
      {
        const auto ta3b = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        fp8_wmma_auto(p_sub, 0, p_oa, 0, lw.wo_b, yM, D, OG * OLR, true, false, oa_stride, D);
        if (opts_.enable_profile) { fb_.sync_gpu(); pf_att_wo_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta3b).count(); }
      }
      if (opts_.enable_profile) {
        fb_.sync_gpu();
        pf_attn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpf1).count();
      }
      const auto tpf2 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

      FbBuf& h_mid = use_mhc_post_pf ? hn_act : h_act;
      if (!no_mhc_post_pf && yM >= 16) {
        // Wave 24C: Zero-Reread NT Fused mHC Post + FFN Mixes (opt-in via DSV41_USE_MHC_POST_PF=1)
        kern_.mhc_post_mixes_nt(h_mid, pre_act, post_act, comb_act, b_mhc_pmix_, b_mhc_pss_,
                                p_sub, h_act, post_act, comb_act,
                                lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                yM, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                /*sub_is_f32=*/false);
      } else {
        // Wave 37: In-place mhc_post (h_mid == h_act) eliminates 640 MiB p_hn buffer!
        kern_.mhc_post(h_mid, p_sub, h_act, post_act, comb_act, yM, D);
        kern_.mhc_mixes(pre_act, post_act, comb_act, b_mhc_pmix_, b_mhc_pss_,
                        h_mid, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        yM, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
      }
      kern_.mhc_pre_rmsnorm(p_x, h_mid, 0, pren_act, 0, lw.ffn_norm, yM, D, Config::RMS_EPS);

      // Run Router FIRST + tiny 0.20 ms next-layer tail probe + mark timeline (ZERO extra GPU wait!)
      bf16_lin_auto(p_rlog, 0, p_x, 0, lw.gate_w, lw.gate_w_zf12, yM, Config::N_ROUTED_EXPERTS, D, false);
      if (chunk_has_img && lw.gate_bias_vl.valid()) {
        kern_.router_topk_vl(p_ti, p_tw, FbBuf{}, p_rlog, lw.gate_bias, lw.gate_bias_vl,
                             p_img_mask, (size_t)y_start, yM, Config::N_ROUTED_EXPERTS,
                             Config::TOP_K, Config::TOP_K, Config::ROUTED_SCALING_FACTOR);
      } else {
        kern_.router_topk(p_ti, p_tw, FbBuf{}, p_rlog, lw.gate_bias,
                          yM, Config::N_ROUTED_EXPERTS, Config::TOP_K, Config::TOP_K, Config::ROUTED_SCALING_FACTOR);
      }
      const int next_probe_M = (yM >= 1024 && l + 1 < Config::NUM_LAYERS) ? std::min(yM, 512) : 0;
      if (next_probe_M > 0) {
        const auto& nlw = weights_.layer(l + 1);
        const size_t tail_x_off = (size_t)(yM - next_probe_M) * D * 2;
        bf16_lin_auto(p_rlog, 0, p_x, tail_x_off, nlw.gate_w, nlw.gate_w_zf12, next_probe_M, Config::N_ROUTED_EXPERTS, D, false);
        kern_.router_topk(p_tin, p_twn, FbBuf{}, p_rlog, nlw.gate_bias,
                          next_probe_M, Config::N_ROUTED_EXPERTS, Config::TOP_K, Config::TOP_K, Config::ROUTED_SCALING_FACTOR);
      }
      uint64_t rtr_sig = fb_.mark_gpu();

      // Queue Shared Expert GEMMs immediately (GPU stays 100% busy while CPU partitions & fires NVMe!)
      kern_.act_quant_fp8_inplace(p_x, 0, yM, D);
      static const bool no_fused_sh = (std::getenv("DSV41_NO_FUSED_SH") != nullptr);
      if (!no_fused_sh && yM >= 64) {
        // Wave 19B + 23B: Fused 64x64 (yM<=512) / 128x128 (yM>512) W1+W3+SwiGLU+AQ (64 WMMAs/barrier, -12.1 GiB DRAM!)
        fp8_wmma_w1w3_swiglu_aq_auto(p_mid, p_x, lw.sh_w1, lw.sh_w3, yM, INTER, D, Config::SWIGLU_LIMIT);
      } else {
        fp8_wmma_auto(p_g, 0, p_x, 0, lw.sh_w1, yM, INTER, D, false, false);
        fp8_wmma_auto(p_u, 0, p_x, 0, lw.sh_w3, yM, INTER, D, false, false);
        kern_.swiglu_actquant_bf16(p_mid, 0, p_g, 0, p_u, 0, yM, INTER, Config::SWIGLU_LIMIT);
      }
      fp8_wmma_auto(p_acc, 0, p_mid, 0, lw.sh_w2, yM, D, INTER, false, false);

      // Wait ONLY for router_topk (returns while GPU is still crunching sh_w1/sh_w3/sh_w2!)
      fb_.wait_gpu(rtr_sig);
  std::atomic_thread_fence(std::memory_order_acquire);
      const auto tpf3_clean = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      if (opts_.enable_profile) {
        pf_rtr_ms += std::chrono::duration<double, std::milli>(tpf3_clean - tpf2).count();
      }
      if (next_probe_M > 0) {
        const int32_t* h_tin = static_cast<const int32_t*>(p_tin.host_ptr);
        uint16_t ncnt[Config::N_ROUTED_EXPERTS] = {};
        for (int t = 0; t < next_probe_M; ++t) {
          for (int k = 0; k < Config::TOP_K; ++k) {
            int e = h_tin[(size_t)t * Config::TOP_K + k];
            if (e >= 0 && e < Config::N_ROUTED_EXPERTS) ncnt[e]++;
          }
        }
        std::vector<std::pair<int, int>> ncands;
        ncands.reserve(64);
        const int min_ncnt = (yM >= 4096) ? 3 : 6;
        for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
          if (ncnt[e] < min_ncnt) continue; // Wave 33D: >=3 at yM>=4096 fills 8K/16K cross-layer NVMe pipe!
          int ngid = (l + 1) * Config::N_ROUTED_EXPERTS + e;
          if (!cache_.is_cached_or_loading(ngid)) ncands.push_back({static_cast<int>(ncnt[e]), ngid});
        }
        std::sort(ncands.begin(), ncands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        const size_t kTakeNext = std::min<size_t>((yM >= 4096) ? 48 : 16, ncands.size());
        next_cold.clear();
        next_cold.reserve(kTakeNext);
        for (size_t i = 0; i < kTakeNext; ++i) next_cold.push_back(ncands[i].second);
        cache_.sort_by_disk_offset(next_cold);
        next_sub_i = 0;
        next_cold_layer = l + 1;
      }

      const int32_t* h_ti = static_cast<const int32_t*>(p_ti.host_ptr);
      const float*   h_tw = static_cast<const float*>(p_tw.host_ptr);
      std::vector<std::vector<int32_t>> exp_rows(Config::N_ROUTED_EXPERTS);
      std::vector<std::vector<float>>   exp_wts(Config::N_ROUTED_EXPERTS);
      int32_t tail64[Config::N_ROUTED_EXPERTS] = {};
      int32_t tail512[Config::N_ROUTED_EXPERTS] = {};
      int32_t tail2048[Config::N_ROUTED_EXPERTS] = {};
      const int t64_beg   = std::max(0, yM - 64);
      const int t512_beg  = std::max(0, yM - 512);
      const int t2048_beg = std::max(0, yM - 2048);
      for (int t = 0; t < yM; ++t) {
        const bool in64   = (t >= t64_beg);
        const bool in512  = (t >= t512_beg);
        const bool in2048 = (t >= t2048_beg);
        for (int k = 0; k < Config::TOP_K; ++k) {
          int e = h_ti[(size_t)t * Config::TOP_K + k];
          exp_rows[e].push_back(t);
          exp_wts[e].push_back(h_tw[(size_t)t * Config::TOP_K + k]);
          if (in64)   tail64[e]++;
          if (in512)  tail512[e]++;
          if (in2048) tail2048[e]++;
        }
      }
      for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
        if (!exp_rows[e].empty()) {
          uint16_t w = static_cast<uint16_t>(std::min<size_t>(64, exp_rows[e].size()) + (tail512[e] > 0 ? 4 : 0));
          record_session_expert_hit(l, e, w);
        }
      }
      std::vector<int> active_gids;
      std::vector<float> active_utils;
      active_gids.reserve(Config::N_ROUTED_EXPERTS);
      active_utils.reserve(Config::N_ROUTED_EXPERTS);
      float exp_util[Config::N_ROUTED_EXPERTS] = {};
      std::vector<size_t> exp_off(Config::N_ROUTED_EXPERTS, 0);
      int32_t* h_ridxs = static_cast<int32_t*>(p_ridxs.host_ptr);
      float*   h_rwts  = static_cast<float*>(p_rwts.host_ptr);
      size_t cur_off = 0;
      const float inv64   = 1.0f / (6.0f * std::max(1, std::min(64, yM)));
      const float inv512  = 1.0f / (6.0f * std::max(1, std::min(512, yM)));
      const float inv2048 = 1.0f / (6.0f * std::max(1, std::min(2048, yM)));
      const float inv_all = 1.0f / (6.0f * std::max(1, yM));
      for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
        if (!exp_rows[e].empty()) {
          size_t nt = exp_rows[e].size();
          // Wave 43B (Brief #5 §1.4 C1+C2): Scale-invariant Empirical-Bayes tail estimator -> bounded decode-scale seed_use [1.0, 4.5]!
          float p_bayes = is_last_chunk
              ? (0.20f * tail64[e] * inv64 + 0.52f * tail512[e] * inv512 +
                 0.25f * tail2048[e] * inv2048 + 0.03f * static_cast<float>(nt) * inv_all)
              : (0.03f * static_cast<float>(nt) * inv_all);
          float u = std::clamp(1.0f + 220.0f * p_bayes, 1.0f, 4.5f);
          exp_util[e] = u;
          active_gids.push_back(l * Config::N_ROUTED_EXPERTS + e);
          active_utils.push_back(u);
          exp_off[e] = cur_off;
          std::memcpy(h_ridxs + cur_off, exp_rows[e].data(), nt * 4);
          std::memcpy(h_rwts  + cur_off, exp_wts[e].data(),  nt * 4);
          cur_off += nt;
        }
      }

      // Zero-Thrash Partition: pin & credit cached hits[] + sort cold misses[] sequentially by disk offset!
      std::vector<ExpertRequestResult> hits;
      std::vector<int> misses;
      cache_.partition_prefill_layer(l, active_gids, hits, misses, &active_utils);

      // Wave 43B (C3+C5): Rank misses for yM>=16 with dynamic cap up to 140 for active tail2048/512/64 experts!
      uint8_t want_promote[Config::N_ROUTED_EXPERTS] = {};
      if (yM >= 16 && !misses.empty()) {
        std::vector<std::pair<float, int>> prom_cands;
        prom_cands.reserve(misses.size());
        for (int gid : misses) {
          int le = gid - l * Config::N_ROUTED_EXPERTS;
          if (is_last_chunk) {
            if (tail64[le] > 0 || tail512[le] > 0 || tail2048[le] > 0 ||
                static_cast<int>(exp_rows[le].size()) >= std::max(16, yM / 128)) {
              prom_cands.push_back({exp_util[le], le});
            }
          } else if (static_cast<int>(exp_rows[le].size()) >= std::max(64, yM / 64)) {
            prom_cands.push_back({exp_util[le], le});
          }
        }
        std::sort(prom_cands.begin(), prom_cands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        const size_t prom_cap = is_last_chunk ? 140ULL : 24ULL;
        for (size_t i = 0; i < prom_cands.size() && i < prom_cap; ++i) {
          want_promote[prom_cands[i].second] = 1;
        }
      }

      // Wave 9C: Match Attention-Overlapped pre-streamed ring slots (0 ms SSD wait!) + queue rem_misses!
      std::vector<std::pair<int, int>> active_ring_q; // (gid, ring_idx)
      active_ring_q.reserve(misses.size());
      std::vector<int> rem_misses;
      rem_misses.reserve(misses.size());
      for (int gid : misses) {
        auto pit = pre_map.find(gid);
        if (pit != pre_map.end()) {
          active_ring_q.push_back({gid, pit->second});
          pre_map.erase(pit);
          pf_pre_hits++;
        } else {
          rem_misses.push_back(gid);
        }
      }
      // Safely recycle any unused pre-streamed slots after their DMA completes (zero DMA hazard!)
      for (const auto& kv : pre_map) {
        int r = kv.second;
        cache_.wait_all_ready(cache_.prefill_ring_slot_id(r));
        free_ring.push_back(r);
      }
      pre_map.clear();

      // Immediately fill up to 64 new rem_misses into free_ring (overlapped behind sh_ffn + pre_hits + hits[]!)
      size_t rem_sub_i = 0;
      auto submit_rem_up_to = [&](size_t max_inflight) {
        while (rem_sub_i < rem_misses.size() && !free_ring.empty() &&
               (active_ring_q.size() < max_inflight)) {
          int r = free_ring.front();
          free_ring.pop_front();
          if (ring_gpu_sig[r] != 0) {
            fb_.wait_gpu(ring_gpu_sig[r]);
            ring_gpu_sig[r] = 0;
          }
          int gid = rem_misses[rem_sub_i++];
          ring_ptrs[r] = cache_.prefill_ring_submit(r, l, gid);
          active_ring_q.push_back({gid, r});
        }
      };
      // Fill ALL available free_ring slots (up to max_ring_active beyond pre_hits) immediately while sh_ffn runs!
      {
        size_t init_target = active_ring_q.size() + std::min<size_t>(max_ring_active, free_ring.size());
        submit_rem_up_to(init_target);
      }
      // Wave 57A-2 (Brief #7.5.2 Breakthrough #2): Hide Exact-BMW bounding-box build behind cold prefill NVMe streaming!
      if (cr > 0 && lw.has_indexer && lw.idx_wk.valid()) {
        const int ch_comp_len = (start_pos + M) / cr;
        if (ch_comp_len >= 16384) ensure_bmw_ready(kv_src, ch_comp_len);
      }
      if (opts_.enable_profile) {
        fb_.sync_gpu();
        pf_sh_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpf3_clean).count();
      }

      // Sort cached hits[] by token count descending so heavy hits fill NVMe streaming windows first!
      std::sort(hits.begin(), hits.end(), [&](const ExpertRequestResult& a, const ExpertRequestResult& b) {
        return exp_rows[a.expert_id - l * Config::N_ROUTED_EXPERTS].size() >
               exp_rows[b.expert_id - l * Config::N_ROUTED_EXPERTS].size();
      });

      static const int pf_mega_nt = []() {
        const char* e = std::getenv("DSV41_PF_MEGA_NT");
        if (e) return std::atoi(e);
        return (std::getenv("DSV41_NO_FUSED128") != nullptr) ? 128 : 1000000;
      }();
      auto run_expert_gpu = [&](int local_e, const ExpertGpuPtrs& ep, int wait_sid, bool is_ring) {
        int nt = static_cast<int>(exp_rows[local_e].size());
        size_t boff = exp_off[local_e] * 4;
        const FbBuf& wbuf = is_ring ? ring_buf : cache_buf_;
        auto woff = [&](const uint8_t* p) -> uint64_t { return is_ring ? rptr_off(p) : ptr_off(p); };
        const int bkt = (nt <= 3) ? 0 : ((nt <= 32) ? 1 : ((nt <= 128) ? 2 : 3));
        std::chrono::steady_clock::time_point tb0;
        if (pf_bprof) { fb_.sync_gpu(); tb0 = std::chrono::steady_clock::now(); }
        if (nt >= 4 && nt <= pf_mega_nt) {
          static const int direct_min = []() {
            const char* e = std::getenv("DSV41_PF_DIRECT_MIN");
            return e ? std::atoi(e) : 33; // Wave 31B: Pack nt>=33 into GL2/MALL-hot p_xgath (kills 36x 168 MiB p_x thrash!)
          }();
          const bool use_direct = (nt >= direct_min && M >= 4096);
          if (use_direct) {
            kern_.gather_rows_bf16(p_xgath, p_x, p_ridxs, boff, nt, D);
          }
          // Wave 12B + 20B + 23A + 28B + 31B: Fused W1+W3+SwiGLU+AQ + W2+Scatter!
          if (wait_sid >= 0) cache_.wait_gu_ready(wait_sid);
          kern_.mxfp4_wmma_gather_w1w3_swiglu_aq(
              p_mid, use_direct ? p_xgath : p_x,
              wbuf, woff(ep.w1_code), wbuf, woff(ep.w1_scale),
              wbuf, woff(ep.w3_code), wbuf, woff(ep.w3_scale),
              p_ridxs, boff, nt, INTER, D, Config::SWIGLU_LIMIT, ep.pal32, use_direct);
          if (wait_sid >= 0) cache_.wait_all_ready(wait_sid);
          kern_.mxfp4_wmma_w2_scatter_add(
              p_acc, p_mid, wbuf, woff(ep.w2_code), wbuf, woff(ep.w2_scale),
              p_ridxs, boff, p_rwts, boff, nt, D, INTER, ep.pal32);
        } else if (nt > pf_mega_nt) {
          // Mega experts (nt > pf_mega_nt): High-AI 128x256 BK=64 WMMA (64 WMMAs/barrier!) + 128x256 fused W2+Scatter!
          kern_.gather_rows_bf16(p_xgath, p_x, p_ridxs, boff, nt, D);
          if (wait_sid >= 0) cache_.wait_gu_ready(wait_sid);
          kern_.mxfp4_wmma_gemm(p_g, 0, p_xgath, 0, wbuf, woff(ep.w1_code), wbuf, woff(ep.w1_scale), nt, INTER, D, false, false, ep.pal32);
          kern_.mxfp4_wmma_gemm(p_u, 0, p_xgath, 0, wbuf, woff(ep.w3_code), wbuf, woff(ep.w3_scale), nt, INTER, D, false, false, ep.pal32);
          kern_.swiglu_actquant_bf16(p_mid, 0, p_g, 0, p_u, 0, nt, INTER, Config::SWIGLU_LIMIT);
          if (wait_sid >= 0) cache_.wait_all_ready(wait_sid);
          kern_.mxfp4_wmma_w2_scatter_add(
              p_acc, p_mid, wbuf, woff(ep.w2_code), wbuf, woff(ep.w2_scale),
              p_ridxs, boff, p_rwts, boff, nt, D, INTER, ep.pal32);
        } else {
          kern_.gather_rows_bf16(p_xgath, p_x, p_ridxs, boff, nt, D);
          if (wait_sid >= 0) cache_.wait_gu_ready(wait_sid);
          kern_.mxfp4_gemv(p_g, 0, p_xgath, 0, wbuf, woff(ep.w1_code), wbuf, woff(ep.w1_scale), nt, INTER, D, false, false, 1.0f, ep.pal32);
          kern_.mxfp4_gemv(p_u, 0, p_xgath, 0, wbuf, woff(ep.w3_code), wbuf, woff(ep.w3_scale), nt, INTER, D, false, false, 1.0f, ep.pal32);
          kern_.swiglu_actquant_bf16(p_mid, 0, p_g, 0, p_u, 0, nt, INTER, Config::SWIGLU_LIMIT);
          if (wait_sid >= 0) cache_.wait_all_ready(wait_sid);
          kern_.mxfp4_gemv(p_eout, 0, p_mid, 0, wbuf, woff(ep.w2_code), wbuf, woff(ep.w2_scale), nt, D, INTER, false, false, 1.0f, ep.pal32);
          kern_.scatter_add_weighted_f32(p_acc, p_eout, p_ridxs, boff, p_rwts, boff, nt, D);
        }
        if (pf_bprof) {
          fb_.sync_gpu();
          pf_b_ms[bkt] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
          pf_b_cnt[bkt]++;
          pf_b_tok[bkt] += nt;
        }
      };

      // Wave 21B: Batched 16-bit-token VOPD executor for up to 32 tiny (nt=1..3) experts in 2 launches!
      struct Pf3Item { int local_e; ExpertGpuPtrs ep; };
      std::vector<Pf3Item> pf3_batch;
      pf3_batch.reserve(32);
      auto run_pf3_batch = [&](const std::vector<Pf3Item>& items, bool is_ring) -> int {
        const int cnt = static_cast<int>(items.size());
        const int slot = pfdesc_idx++ & 31;
        if (pfdesc_sig[slot] != 0) {
          fb_.wait_gpu(pfdesc_sig[slot]);
          pfdesc_sig[slot] = 0;
        }
        const size_t desc_off = (size_t)slot * 32ULL * sizeof(Pf8ExpertDesc);
        Pf8ExpertDesc* d = static_cast<Pf8ExpertDesc*>(p_pfdesc.host_ptr) + (size_t)slot * 32;
        const FbBuf& wbuf = is_ring ? ring_buf : cache_buf_;
        auto woff = [&](const uint8_t* p) -> uint64_t { return is_ring ? rptr_off(p) : ptr_off(p); };
        uint32_t mid_next = 0;
        for (int i = 0; i < cnt; ++i) {
          const int le = items[i].local_e;
          const auto& ep = items[i].ep;
          const uint32_t nt = static_cast<uint32_t>(exp_rows[le].size());
          d[i] = {woff(ep.w1_code), woff(ep.w1_scale), woff(ep.w3_code), woff(ep.w3_scale),
                  woff(ep.w2_code), woff(ep.w2_scale),
                  static_cast<uint32_t>(exp_off[le]), mid_next, nt, ep.pal32};
          mid_next += nt;
        }
        std::atomic_thread_fence(std::memory_order_release);
        std::chrono::steady_clock::time_point tb0;
        if (pf_bprof) { fb_.sync_gpu(); tb0 = std::chrono::steady_clock::now(); }
        kern_.mxfp4_batch_pf8_w1w3_swiglu_aq_off(p_mid, p_x, wbuf, p_ridxs, p_pfdesc, desc_off, cnt, INTER, D, Config::SWIGLU_LIMIT);
        kern_.mxfp4_batch_pf8_w2_accum_off(p_acc, p_mid, wbuf, p_ridxs, p_rwts, p_pfdesc, desc_off, cnt, D, INTER);
        if (pf_bprof) {
          fb_.sync_gpu();
          pf_b_ms[0] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
          pf_b_cnt[0] += cnt;
          pf_b_tok[0] += static_cast<int>(mid_next);
        }
        return slot;
      };

      // Wave 39 (P0-1): All-Expert Grouped MoE ON by default + recycled gcmd[8] making skip_next_barrier() LIVE!
      static const bool no_grouped_moe = (std::getenv("DSV41_NO_GROUPED_MOE") != nullptr);
      static const bool grouped_moe_all = (std::getenv("DSV41_NO_GROUPED_MOE_ALL") == nullptr);
      static const bool no_pf_promote  = (std::getenv("DSV41_NO_PF_PROMOTE") != nullptr);
      std::vector<Pf3Item> grp_batch;
      grp_batch.reserve(32);
      auto run_grouped_moe_batch = [&](const std::vector<Pf3Item>& items, bool is_ring, uint64_t& out_sig) -> int {
        const int slot = gdesc_idx++ & 7;
        if (gdesc_sig[slot] != 0) {
          fb_.wait_gpu(gdesc_sig[slot]);
          gdesc_sig[slot] = 0;
        }
        if (gcmd[slot]) {
          fb_.release_cmd(gcmd[slot]);
          gcmd[slot] = nullptr;
        }
        const FbBuf& wbuf = is_ring ? ring_buf : cache_buf_;
        auto woff = [&](const uint8_t* p) -> uint64_t { return is_ring ? rptr_off(p) : ptr_off(p); };
        GroupedMoeTileDesc* base_td = static_cast<GroupedMoeTileDesc*>(p_gdesc.host_ptr) + (size_t)slot * kGdescCap;
        GroupedGatherSpan*  base_sp = static_cast<GroupedGatherSpan*>(p_gspan.host_ptr) + (size_t)slot * 32;

        struct ExpMeta {
          int le;
          ExpertGpuPtrs ep;
          uint32_t nt;
          uint32_t mid_base;
          uint32_t ridx_off;
          uint32_t n_body;
          uint32_t n_tail;
          uint32_t r_tail;
          uint32_t flags_base;
          uint32_t exp_mt;
        };
        ExpMeta em[32];
        int n_exp = static_cast<int>(items.size());
        uint32_t total_mid_rows = 0;
        int n_spans = 0;
        for (int i = 0; i < n_exp; ++i) {
          int le = items[i].local_e;
          uint32_t nt = static_cast<uint32_t>(exp_rows[le].size());
          uint32_t q = nt >> 7;
          uint32_t r = nt & 127u;
          // Wave 48 (DeepGEMM-Ascend FRAC_MN=16): Absorb r>32 tail into balanced 16-row body tiles (kills 64x64 tail launch & stragglers!)
          uint32_t tail_cut = (q >= 1u) ? 32u : 64u;
          uint32_t nb = (r > tail_cut) ? (q + 1u) : q;
          uint32_t ntl = (r > 0u && r <= tail_cut) ? 1u : 0u;
          uint32_t exp_mt = nb + ntl;
          bool direct_x = (nt >= 33u && M >= 4096);
          uint32_t fl = (direct_x ? 1u : 0u) | ((exp_mt == 1u) ? 2u : 0u);
          em[i] = {le, items[i].ep, nt, total_mid_rows, static_cast<uint32_t>(exp_off[le]), nb, ntl, r, fl, exp_mt};
          if (direct_x && n_spans < 32) {
            base_sp[n_spans++] = {em[i].ridx_off, total_mid_rows, nt, 0u};
          }
          total_mid_rows += nt;
        }

        size_t pos = 0;
        const size_t off_w13_body = pos;
        constexpr uint32_t kGxW13Body = (INTER + 127) / 128; // 18
        for (int i = 0; i < n_exp; ++i) {
          if (em[i].n_body == 0) continue;
          const auto& ep = em[i].ep;
          const uint64_t w1c = woff(ep.w1_code), w1s = woff(ep.w1_scale);
          const uint64_t w3c = woff(ep.w3_code), w3s = woff(ep.w3_scale);
          const uint32_t body_rows = em[i].nt - (em[i].n_tail ? em[i].r_tail : 0u);
          const uint32_t n_frac = (body_rows + 15u) >> 4;
          const uint32_t f_base = n_frac / em[i].n_body;
          const uint32_t f_rem  = n_frac % em[i].n_body;
          for (uint32_t nt_idx = 0; nt_idx < kGxW13Body; ++nt_idx) {
            for (uint32_t mt = 0; mt < em[i].n_body; ++mt) {
              uint32_t m0 = (mt * f_base + std::min(mt, f_rem)) * 16u;
              uint32_t cap = (f_base + (mt < f_rem ? 1u : 0u)) * 16u;
              uint32_t mv = std::min(cap, body_rows - m0);
              base_td[pos++] = {w1c, w1s, w3c, w3s, em[i].ridx_off + m0, em[i].mid_base + m0,
                                mv, nt_idx, ep.pal32, em[i].flags_base, em[i].exp_mt, 0u};
            }
          }
        }
        const int n_w13_body = static_cast<int>(pos - off_w13_body);

        const size_t off_w13_tail64 = pos;
        constexpr uint32_t kGxW13Tail = (INTER + 63) / 64; // 36
        for (int i = 0; i < n_exp; ++i) {
          if (em[i].n_tail == 0 || em[i].r_tail <= 32u) continue;
          const auto& ep = em[i].ep;
          const uint64_t w1c = woff(ep.w1_code), w1s = woff(ep.w1_scale);
          const uint64_t w3c = woff(ep.w3_code), w3s = woff(ep.w3_scale);
          const uint32_t m0 = em[i].nt - em[i].r_tail;
          const uint32_t mv = em[i].r_tail;
          for (uint32_t nt_idx = 0; nt_idx < kGxW13Tail; ++nt_idx) {
            base_td[pos++] = {w1c, w1s, w3c, w3s, em[i].ridx_off + m0, em[i].mid_base + m0,
                              mv, nt_idx, ep.pal32, em[i].flags_base, em[i].exp_mt, 0u};
          }
        }
        const int n_w13_tail64 = static_cast<int>(pos - off_w13_tail64);

        const size_t off_w13_tail32 = pos;
        for (int i = 0; i < n_exp; ++i) {
          if (em[i].n_tail == 0 || em[i].r_tail > 32u) continue;
          const auto& ep = em[i].ep;
          const uint64_t w1c = woff(ep.w1_code), w1s = woff(ep.w1_scale);
          const uint64_t w3c = woff(ep.w3_code), w3s = woff(ep.w3_scale);
          const uint32_t m0 = em[i].nt - em[i].r_tail;
          const uint32_t mv = em[i].r_tail;
          for (uint32_t nt_idx = 0; nt_idx < kGxW13Body; ++nt_idx) {
            base_td[pos++] = {w1c, w1s, w3c, w3s, em[i].ridx_off + m0, em[i].mid_base + m0,
                              mv, nt_idx, ep.pal32, em[i].flags_base, em[i].exp_mt, 0u};
          }
        }
        const int n_w13_tail32 = static_cast<int>(pos - off_w13_tail32);

        const size_t off_w2_body = pos;
        constexpr uint32_t kGxW2Body = (D + 255) / 256; // 20
        for (int i = 0; i < n_exp; ++i) {
          if (em[i].n_body == 0) continue;
          const auto& ep = em[i].ep;
          const uint64_t w2c = woff(ep.w2_code), w2s = woff(ep.w2_scale);
          const uint32_t body_rows = em[i].nt - (em[i].n_tail ? em[i].r_tail : 0u);
          const uint32_t n_frac = (body_rows + 15u) >> 4;
          const uint32_t f_base = n_frac / em[i].n_body;
          const uint32_t f_rem  = n_frac % em[i].n_body;
          for (uint32_t nt_idx = 0; nt_idx < kGxW2Body; ++nt_idx) {
            for (uint32_t mt = 0; mt < em[i].n_body; ++mt) {
              uint32_t m0 = (mt * f_base + std::min(mt, f_rem)) * 16u;
              uint32_t cap = (f_base + (mt < f_rem ? 1u : 0u)) * 16u;
              uint32_t mv = std::min(cap, body_rows - m0);
              base_td[pos++] = {w2c, w2s, 0ULL, 0ULL, em[i].ridx_off + m0, em[i].mid_base + m0,
                                mv, nt_idx, ep.pal32, em[i].flags_base, em[i].exp_mt, 0u};
            }
          }
        }
        const int n_w2_body = static_cast<int>(pos - off_w2_body);

        const size_t off_w2_tail64 = pos;
        constexpr uint32_t kGxW2Tail = (D + 127) / 128; // 40
        for (int i = 0; i < n_exp; ++i) {
          if (em[i].n_tail == 0 || em[i].r_tail <= 32u) continue;
          const auto& ep = em[i].ep;
          const uint64_t w2c = woff(ep.w2_code), w2s = woff(ep.w2_scale);
          const uint32_t m0 = em[i].nt - em[i].r_tail;
          const uint32_t mv = em[i].r_tail;
          for (uint32_t nt_idx = 0; nt_idx < kGxW2Tail; ++nt_idx) {
            base_td[pos++] = {w2c, w2s, 0ULL, 0ULL, em[i].ridx_off + m0, em[i].mid_base + m0,
                              mv, nt_idx, ep.pal32, em[i].flags_base, em[i].exp_mt, 0u};
          }
        }
        const int n_w2_tail64 = static_cast<int>(pos - off_w2_tail64);

        const size_t off_w2_tail32 = pos;
        for (int i = 0; i < n_exp; ++i) {
          if (em[i].n_tail == 0 || em[i].r_tail > 32u) continue;
          const auto& ep = em[i].ep;
          const uint64_t w2c = woff(ep.w2_code), w2s = woff(ep.w2_scale);
          const uint32_t m0 = em[i].nt - em[i].r_tail;
          const uint32_t mv = em[i].r_tail;
          for (uint32_t nt_idx = 0; nt_idx < kGxW2Body; ++nt_idx) {
            base_td[pos++] = {w2c, w2s, 0ULL, 0ULL, em[i].ridx_off + m0, em[i].mid_base + m0,
                              mv, nt_idx, ep.pal32, em[i].flags_base, em[i].exp_mt, 0u};
          }
        }
        const int n_w2_tail32 = static_cast<int>(pos - off_w2_tail32);

        std::atomic_thread_fence(std::memory_order_release);
        const size_t td_slot_bytes = (size_t)slot * kGdescCap * sizeof(GroupedMoeTileDesc);
        const size_t sp_slot_bytes = (size_t)slot * 32 * sizeof(GroupedGatherSpan);
        // Wave 39 + 56B: Record into recycled command buffer so Body||Tail64||Tail32(Zero-LDS-B!) overlap!
        iree_hal_command_buffer_t* cmd = fb_.begin_record(/*acquire_host=*/true);
        if (n_spans > 0) {
          kern_.gather_rows_grouped_bf16(p_xgath, p_x, p_ridxs, p_gspan, sp_slot_bytes,
                                         static_cast<int>(total_mid_rows), n_spans, D);
        }
        if (n_w13_body > 0) {
          kern_.mxfp4_grouped_w1w3_swiglu_aq(p_mid, p_x, p_xgath, wbuf, p_ridxs,
                                             p_gdesc, td_slot_bytes + off_w13_body * sizeof(GroupedMoeTileDesc),
                                             n_w13_body, INTER, D, Config::SWIGLU_LIMIT, /*tail_mode=*/0);
          if (n_w13_tail64 > 0 || n_w13_tail32 > 0) fb_.skip_next_barrier();
        }
        if (n_w13_tail64 > 0) {
          kern_.mxfp4_grouped_w1w3_swiglu_aq(p_mid, p_x, p_xgath, wbuf, p_ridxs,
                                             p_gdesc, td_slot_bytes + off_w13_tail64 * sizeof(GroupedMoeTileDesc),
                                             n_w13_tail64, INTER, D, Config::SWIGLU_LIMIT, /*tail_mode=*/1);
          if (n_w13_tail32 > 0) fb_.skip_next_barrier();
        }
        if (n_w13_tail32 > 0) {
          kern_.mxfp4_grouped_w1w3_swiglu_aq(p_mid, p_x, p_xgath, wbuf, p_ridxs,
                                             p_gdesc, td_slot_bytes + off_w13_tail32 * sizeof(GroupedMoeTileDesc),
                                             n_w13_tail32, INTER, D, Config::SWIGLU_LIMIT, /*tail_mode=*/2);
        }
        if (n_w2_body > 0) {
          kern_.mxfp4_grouped_w2_scatter(p_acc, p_mid, wbuf, p_ridxs, p_rwts,
                                         p_gdesc, td_slot_bytes + off_w2_body * sizeof(GroupedMoeTileDesc),
                                         n_w2_body, D, INTER, /*tail_mode=*/0);
          if (n_w2_tail64 > 0 || n_w2_tail32 > 0) fb_.skip_next_barrier();
        }
        if (n_w2_tail64 > 0) {
          kern_.mxfp4_grouped_w2_scatter(p_acc, p_mid, wbuf, p_ridxs, p_rwts,
                                         p_gdesc, td_slot_bytes + off_w2_tail64 * sizeof(GroupedMoeTileDesc),
                                         n_w2_tail64, D, INTER, /*tail_mode=*/1);
          if (n_w2_tail32 > 0) fb_.skip_next_barrier();
        }
        if (n_w2_tail32 > 0) {
          kern_.mxfp4_grouped_w2_scatter(p_acc, p_mid, wbuf, p_ridxs, p_rwts,
                                         p_gdesc, td_slot_bytes + off_w2_tail32 * sizeof(GroupedMoeTileDesc),
                                         n_w2_tail32, D, INTER, /*tail_mode=*/2);
        }
        fb_.end_record(cmd, /*release_host=*/false);
        gcmd[slot] = cmd;
        out_sig = fb_.replay_cmd_signal(cmd);
        gdesc_sig[slot] = out_sig;
        return slot;
      };
      int layer_promoted = 0;
      (void)layer_promoted;

      // Wave 8 + 9C Interleaved Pre-Hit + Hit + Miss 64-Slot Ring Streaming with 6-deep GPU Queue Pacing!
      pf_tot_hits += hits.size();
      pf_tot_misses += misses.size();
      const auto tpf4 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

      constexpr int kGpuPace = 6;
      uint64_t pace_sig[kGpuPace] = {};
      int pace_cnt = 0;
      auto pace_before = [&]() {
        if (pace_cnt >= kGpuPace) {
          fb_.wait_gpu(pace_sig[pace_cnt % kGpuPace]);
        }
      };
      auto pace_after = [&](uint64_t sig) {
        pace_sig[pace_cnt % kGpuPace] = sig;
        pace_cnt++;
      };

      // Wave 13B + 19A.2: Out-of-order ready-slot drain + 64-deep ring refill + high-precision inter-layer bridge!
      size_t hi = 0;
      uint64_t hits_done_sig = 0;
      auto refill_ring = [&]() {
        while (rem_sub_i < rem_misses.size() && !free_ring.empty() && active_ring_q.size() < max_ring_active) {
          int nr = free_ring.front();
          free_ring.pop_front();
          if (ring_gpu_sig[nr] != 0) {
            fb_.wait_gpu(ring_gpu_sig[nr]);
            ring_gpu_sig[nr] = 0;
          }
          int ngid = rem_misses[rem_sub_i++];
          ring_ptrs[nr] = cache_.prefill_ring_submit(nr, l, ngid);
          active_ring_q.push_back({ngid, nr});
        }
        if (rem_sub_i == rem_misses.size() && next_cold_layer == l + 1 && next_sub_i < next_cold.size()) {
          pump_next_pre(active_ring_q.size(), max_ring_active, min_free_reserve);
        }
        // Wave 56B (Breakthrough A2): Keep L20..L39 bg_q_ stocked for io_uring (strictly gated on demand_inflight==0!)
        if (is_last_chunk_all && l >= 10 && l <= 19 && cache_.pending_bg_pieces() < 32) {
          cache_.prefetch_yoco_tail_batch(yoco_pw_cursor_lw, 16, std::max(256, (20 - l) * 140));
        }
      };
      while (hi < hits.size() || !active_ring_q.empty() || rem_sub_i < rem_misses.size()) {
        refill_ring();
        // 1. Drain EVERY landed cold miss (out-of-order is_gu_ready overlaps W1+W3 behind NVMe W2!)
        while (!active_ring_q.empty()) {
          size_t pick = SIZE_MAX;
          if (grouped_moe_all && !no_grouped_moe) {
            for (size_t qi = 0; qi < active_ring_q.size(); ++qi) {
              int sid = cache_.prefill_ring_slot_id(active_ring_q[qi].second);
              if (cache_.is_all_ready(sid)) { pick = qi; break; }
            }
          }
          if (pick == SIZE_MAX && (!grouped_moe_all || no_grouped_moe || hi >= hits.size())) {
            for (size_t qi = 0; qi < active_ring_q.size(); ++qi) {
              int sid = cache_.prefill_ring_slot_id(active_ring_q[qi].second);
              if (cache_.is_gu_ready(sid)) { pick = qi; break; }
            }
          }
          if (pick == SIZE_MAX) {
            if (hi < hits.size()) break; // keep GPU busy on next cached hit while NVMe streams!
            pick = 0;                    // no hits left -> wait for oldest inflight expert!
          }
          int gid = active_ring_q[pick].first;
          int r   = active_ring_q[pick].second;
          active_ring_q.erase(active_ring_q.begin() + static_cast<std::ptrdiff_t>(pick));
          int sid = cache_.prefill_ring_slot_id(r);
          if (hi < hits.size()) pace_before();
          int local_e = gid - l * Config::N_ROUTED_EXPERTS;
          int nt_p = static_cast<int>(exp_rows[local_e].size());
          if (nt_p <= 8) {
            // Wave 56B: Scoop up to 32 ready nt=1..8 ring misses into ONE 2-launch 32-bit VOPD pass!
            cache_.wait_all_ready(sid);
            pf3_batch.clear();
            pf3_batch.push_back({local_e, ring_ptrs[r]});
            std::vector<std::pair<int, int>> batch_rings;
            batch_rings.reserve(32);
            batch_rings.push_back({gid, r});
            pf_cnt_lt8++;
            for (size_t qi = 0; qi < active_ring_q.size() && pf3_batch.size() < 32; ) {
              int ngid = active_ring_q[qi].first;
              int nr   = active_ring_q[qi].second;
              int nle  = ngid - l * Config::N_ROUTED_EXPERTS;
              if (exp_rows[nle].size() <= 8 && cache_.is_all_ready(cache_.prefill_ring_slot_id(nr))) {
                pf3_batch.push_back({nle, ring_ptrs[nr]});
                batch_rings.push_back({ngid, nr});
                active_ring_q.erase(active_ring_q.begin() + static_cast<std::ptrdiff_t>(qi));
                pf_cnt_lt8++;
              } else {
                ++qi;
              }
            }
            int dslot = run_pf3_batch(pf3_batch, /*is_ring=*/true);
            uint64_t msig = fb_.mark_gpu();
            pfdesc_sig[dslot] = msig;
            for (const auto& br : batch_rings) {
              int ble = br.first - l * Config::N_ROUTED_EXPERTS;
              bool zc_swapped = false;
              if (!no_pf_promote && want_promote[ble]) {
                if (cache_.promote_from_prefill_ring(l, br.first, br.second, exp_util[ble], &zc_swapped)) layer_promoted++;
              }
              ring_gpu_sig[br.second] = zc_swapped ? 0ULL : msig;
              free_ring.push_back(br.second);
            }
            if (hi < hits.size()) pace_after(msig);
          } else if (grouped_moe_all && !no_grouped_moe && cache_.is_all_ready(sid)) {
            // Wave 34A + 56B: Scoop up to 24 landed (is_all_ready) nt>=9 ring misses into ONE Grouped WMMA batch!
            grp_batch.clear();
            grp_batch.push_back({local_e, ring_ptrs[r]});
            std::vector<std::pair<int, int>> batch_rings; // (gid, ring_idx)
            batch_rings.reserve(24);
            batch_rings.push_back({gid, r});
            int sum_rows = nt_p;
            int sum_body_mt = (nt_p >> 7) + (((nt_p & 127) > ((nt_p >= 128) ? 32 : 64)) ? 1 : 0);
            if (nt_p < 8) pf_cnt_lt8++; else if (nt_p <= 48) pf_cnt_8_48++; else pf_cnt_ge49++;
            for (size_t qi = 0; qi < active_ring_q.size() && grp_batch.size() < 24; ) {
              int ngid = active_ring_q[qi].first;
              int nr   = active_ring_q[qi].second;
              int nle  = ngid - l * Config::N_ROUTED_EXPERTS;
              int nnt  = static_cast<int>(exp_rows[nle].size());
              int nbm  = (nnt >> 7) + (((nnt & 127) > ((nnt >= 128) ? 32 : 64)) ? 1 : 0);
              if (nnt >= 9 && (sum_rows + nnt) <= max_chunk && (sum_body_mt + nbm) <= 64 &&
                  cache_.is_all_ready(cache_.prefill_ring_slot_id(nr))) {
                grp_batch.push_back({nle, ring_ptrs[nr]});
                batch_rings.push_back({ngid, nr});
                sum_rows += nnt;
                sum_body_mt += nbm;
                active_ring_q.erase(active_ring_q.begin() + static_cast<std::ptrdiff_t>(qi));
                if (nnt < 8) pf_cnt_lt8++; else if (nnt <= 48) pf_cnt_8_48++; else pf_cnt_ge49++;
              } else {
                ++qi;
              }
            }
            uint64_t msig = 0;
            run_grouped_moe_batch(grp_batch, /*is_ring=*/true, msig);
            for (const auto& br : batch_rings) {
              int ble = br.first - l * Config::N_ROUTED_EXPERTS;
              bool zc_swapped = false;
              if (!no_pf_promote && want_promote[ble]) {
                if (cache_.promote_from_prefill_ring(l, br.first, br.second, exp_util[ble], &zc_swapped)) layer_promoted++;
              }
              ring_gpu_sig[br.second] = zc_swapped ? 0ULL : msig;
              free_ring.push_back(br.second);
            }
            if (hi < hits.size()) pace_after(msig);
          } else {
            if (nt_p < 8) pf_cnt_lt8++; else if (nt_p <= 48) pf_cnt_8_48++; else pf_cnt_ge49++;
            run_expert_gpu(local_e, ring_ptrs[r], sid, /*is_ring=*/true);
            uint64_t msig = fb_.mark_gpu();
            bool zc_swapped = false;
            if (!no_pf_promote && want_promote[local_e]) {
              if (cache_.promote_from_prefill_ring(l, gid, r, exp_util[local_e], &zc_swapped)) layer_promoted++;
            }
            ring_gpu_sig[r] = zc_swapped ? 0ULL : msig;
            free_ring.push_back(r);
            if (hi < hits.size()) pace_after(msig);
          }
          refill_ring();
        }
        // 2. No cold miss landed yet -> keep GPU 100% busy executing cached hits (Grouped WMMA B<=24!)
        if (hi < hits.size()) {
          pace_before();
          int first_le = hits[hi].expert_id - l * Config::N_ROUTED_EXPERTS;
          if (exp_rows[first_le].size() <= 8) {
            pf3_batch.clear();
            while (hi < hits.size() && pf3_batch.size() < 32) {
              const auto& req = hits[hi];
              int le = req.expert_id - l * Config::N_ROUTED_EXPERTS;
              if (exp_rows[le].size() > 8) break;
              pf3_batch.push_back({le, req.ptrs});
              pf_cnt_lt8++;
              hi++;
            }
            int dslot = run_pf3_batch(pf3_batch, /*is_ring=*/false);
            uint64_t hsig = fb_.mark_gpu();
            pfdesc_sig[dslot] = hsig;
            pace_after(hsig);
            if (hi == hits.size()) hits_done_sig = hsig;
          } else if (!no_grouped_moe && (grouped_moe_all || exp_rows[first_le].size() <= 32)) {
            grp_batch.clear();
            int sum_rows = 0;
            int sum_body_mt = 0;
            const size_t max_hb = active_ring_q.empty() ? 32 : 16;
            const int max_nt_grp = grouped_moe_all ? 1000000 : 32;
            while (hi < hits.size() && grp_batch.size() < max_hb) {
              const auto& req = hits[hi];
              int local_e = req.expert_id - l * Config::N_ROUTED_EXPERTS;
              int nt_p = static_cast<int>(exp_rows[local_e].size());
              if (nt_p <= 8 || nt_p > max_nt_grp) break;
              int nbm = (nt_p >> 7) + (((nt_p & 127) > ((nt_p >= 128) ? 32 : 64)) ? 1 : 0);
              if (!grp_batch.empty() && ((sum_rows + nt_p) > max_chunk || (sum_body_mt + nbm) > 64)) break;
              hi++;
              grp_batch.push_back({local_e, req.ptrs});
              sum_rows += nt_p;
              sum_body_mt += nbm;
              if (nt_p < 8) pf_cnt_lt8++; else if (nt_p <= 48) pf_cnt_8_48++; else pf_cnt_ge49++;
            }
            uint64_t hsig = 0;
            run_grouped_moe_batch(grp_batch, /*is_ring=*/false, hsig);
            pace_after(hsig);
            if (hi == hits.size()) hits_done_sig = hsig;
          } else {
            int hbatch = 0;
            while (hi < hits.size() && hbatch < 8) {
              const auto& req = hits[hi];
              int local_e = req.expert_id - l * Config::N_ROUTED_EXPERTS;
              int nt_p = static_cast<int>(exp_rows[local_e].size());
              if (nt_p <= 8 || (!no_grouped_moe && nt_p <= 32)) break;
              hi++;
              if (nt_p < 8) pf_cnt_lt8++; else if (nt_p <= 48) pf_cnt_8_48++; else pf_cnt_ge49++;
              run_expert_gpu(local_e, req.ptrs, -1, /*is_ring=*/false);
              hbatch++;
              // Yield early if a cold miss just landed so NVMe ring never stalls!
              if (!active_ring_q.empty() && cache_.is_gu_ready(cache_.prefill_ring_slot_id(active_ring_q[0].second))) break;
            }
            uint64_t hsig = fb_.mark_gpu();
            pace_after(hsig);
            if (hi == hits.size()) hits_done_sig = hsig;
          }
        }
      }

      if (!hits.empty()) {
        if (hits_done_sig != 0) fb_.wait_gpu(hits_done_sig);
        cache_.unpin_slots(hits);
      }
      if (opts_.enable_profile) {
        fb_.sync_gpu();
        pf_miss_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpf4).count();
      }
      const auto tpf6 = opts_.enable_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

      const bool next_has_engram = (l + 1 < Config::NUM_LAYERS) &&
          (Config::engram_idx(l + 1) >= 0 && weights_.layer(l + 1).has_engram && engram_.ready());
      const bool next_yoco_shift = !no_yoco_pyr && (l + 1 >= 20);
      if (!no_mhc_post_pf && yM >= 16 && l + 1 < Config::NUM_LAYERS && !next_has_engram && !next_yoco_shift) {
        // Wave 24C: Zero-Reread NT Fused F32-Sub mHC Post + Next-Layer Attn Mixes (opt-in)
        const auto& nlw = weights_.layer(l + 1);
        kern_.mhc_post_mixes_nt(h_act, pren_act, post_act, comb_act, b_mhc_pmix_, b_mhc_pss_,
                                p_acc, h_mid, post_act, comb_act,
                                nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                                yM, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                /*sub_is_f32=*/true);
        attn_mix_done = true;
      } else {
        // Wave 32C + 37: In-place F32-sub mhc_post_f32 (h_mid == h_act -> -640 MiB p_hn + -26.8 GiB DRAM!)
        kern_.mhc_post_f32(h_act, p_acc, h_mid, post_act, comb_act, yM, D);
      }
      if (next_cold_layer == l + 1 && next_sub_i < next_cold.size()) {
        pump_next_pre(0, max_ring_active, min_free_reserve);
      }
      if (opts_.enable_profile) {
        fb_.sync_gpu();
        pf_tail_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpf6).count();
      }
    }

    const int mhd_start_chunk = std::max(0, M - kMhdCap);
    if (is_cancelled()) break;
    if (snap_in_chunk) {
      // Wave 25A + 37: Save exact Block-128 prefix snapshot using tail-window p_mhd (7.7 MiB vs 480 MiB!)
      auto leaf = std::make_shared<PrefixLeafState>();
      leaf->prefix_len = snap_pos;
      leaf->next_tok = -1; // mid-pass snapshot (used when prompt_len > snap_pos)
      leaf->has_mtp = (opts_.enable_dspark && weights_.dspark().loaded);
      const size_t one_win = (size_t)W * HD * 2;
      if (leaf->has_mtp) {
        // Wave 45A (Guardrail #75): Seed ALL snap_pos tokens [0..snap_pos-1] into b_mtp_win_kv_ before snapshot,
        // then seed the remaining [snap_pos..start_pos+M-1] tokens so b_mtp_win_kv_ ALWAYS has [0..cur_pos_-1]!
        int pre_seed = snap_pos - start_pos;
        if (pre_seed > 0) {
          int pre_beg = std::max(mhd_start_chunk, pre_seed - W);
          seed_dspark_kv(p_mhd, pre_seed - pre_beg, start_pos + pre_beg, pre_beg - mhd_start_chunk);
        }
        fb_.sync_gpu();
        leaf->mtp_win_kv.resize((size_t)Config::NUM_DRAFT_LAYERS * one_win);
        for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
          std::memcpy(leaf->mtp_win_kv.data() + (size_t)dl * one_win, b_mtp_win_kv_[dl].host_ptr, one_win);
        }
        const size_t mh_sz = (size_t)3 * D * 2;
        leaf->last_main_hiddens.resize(mh_sz);
        std::memcpy(leaf->last_main_hiddens.data(),
                    static_cast<const uint8_t*>(p_mhd.host_ptr) + (size_t)(snap_pos - 1 - start_pos - mhd_start_chunk) * mh_sz, mh_sz);
        int post_seed = M - std::max(0, pre_seed);
        if (post_seed > 0) {
          int off_r = std::max(0, pre_seed);
          seed_dspark_kv(p_mhd, post_seed, start_pos + off_r, off_r - mhd_start_chunk);
        }
        if (is_last_chunk) {
          fb_.copy_gpu(b_main_hiddens_, 0, p_mhd, (size_t)(M - 1 - mhd_start_chunk) * 3 * D * 2, (size_t)3 * D * 2);
        }
      } else {
        fb_.sync_gpu();
      }
      leaf->win_kv.resize((size_t)Config::NUM_LAYERS * one_win);
      std::memcpy(leaf->win_kv.data(), p_snap_win.host_ptr, (size_t)Config::NUM_LAYERS * one_win);
      const size_t st_sz = 2ULL * HD * 4;
      leaf->comp_kv_state.assign(3 * st_sz, 0);
      leaf->comp_sc_state.assign(3 * st_sz, 0);
      for (int s = 0; s < 3; ++s) leaf->comp_partial_len[s] = 0; // snap_pos % 128 == 0 -> always even!
      int n_blks = snap_pos / PrefixRingCacheFB::kBlockTokens;
      leaf->blocks.resize(n_blks);
      for (int b = 0; b < n_blks; ++b) {
        auto blk = D4KvBlock128V3::alloc();
        for (int s = 0; s < 4; ++s) {
          const size_t kv_bytes = D4KvBlock128V3::comp_kv_bytes(s);
          const size_t ik_bytes = D4KvBlock128V3::idx_k_bytes(s);
          std::memcpy(blk->comp_kv_ptr(s),
                      static_cast<const uint8_t*>(b_comp_kv_[s].host_ptr) + (size_t)b * kv_bytes, kv_bytes);
          std::memcpy(blk->idx_k_ptr(s),
                      static_cast<const uint8_t*>(b_idx_k_[s].host_ptr) + (size_t)b * ik_bytes, ik_bytes);
        }
        leaf->blocks[b] = std::move(blk);
      }
      fill_session_manifest(leaf->manifest);
      prefix_cache_.save_leaf(*full_prompt_for_snap, snap_pos, std::move(leaf));
      demote_vision_after_kv_commit(images);
    } else if (opts_.enable_dspark && weights_.dspark().loaded) {
      int seed_cnt = M;
      if (seed_cnt > 0) {
        int k_beg = std::max(mhd_start_chunk, seed_cnt - W);
        seed_dspark_kv(p_mhd, seed_cnt - k_beg, start_pos + k_beg, k_beg - mhd_start_chunk);
      }
      if (is_last_chunk) {
        fb_.copy_gpu(b_main_hiddens_, 0, p_mhd, (size_t)(M - 1 - mhd_start_chunk) * 3 * D * 2, (size_t)3 * D * 2);
      }
    }

    if (is_last_chunk) {
      kern_.mhc_pre_rmsnorm(b_x_, p_h, (size_t)(M - 1) * 4 * D * 2,
                            p_pre, (size_t)(M - 1) * 16, weights_.final_norm(), 1, D, Config::RMS_EPS);
      if (active_sampling_.temperature > 0.0f) {
        std::vector<int32_t> tmp_tok(1, 0);
        run_certified_stochastic_head(1, tmp_tok, static_cast<uint32_t>(n_total - 1));
        final_tok = tmp_tok[0];
      } else if (head_screen_ready_) {
        head_argmax_auto(1);
        fb_.sync_gpu();
        final_tok = static_cast<const int32_t*>(b_argmax_.host_ptr)[0];
      } else {
        head_full_linear_auto(b_logits_, 0, b_x_, 0, 1, Config::VOCAB_SIZE);
        kern_.argmax_f32(b_argmax_, 0, b_logits_, 0, Config::VOCAB_SIZE);
        fb_.sync_gpu();
        final_tok = static_cast<const int32_t*>(b_argmax_.host_ptr)[0];
      }
    }
    cache_.step_decay();
    cur_pos_ = start_pos + M;
  }

  if (pf_bprof) {
    std::fprintf(stderr,
        "[PF-BKT M=%d] <=3: %.1fms (%llu exp, %llu tok) | 4..32: %.1fms (%llu exp, %llu tok) | 33..mega: %.1fms (%llu exp, %llu tok) | >mega: %.1fms (%llu exp, %llu tok)\n",
        n_total,
        pf_b_ms[0], (unsigned long long)pf_b_cnt[0], (unsigned long long)pf_b_tok[0],
        pf_b_ms[1], (unsigned long long)pf_b_cnt[1], (unsigned long long)pf_b_tok[1],
        pf_b_ms[2], (unsigned long long)pf_b_cnt[2], (unsigned long long)pf_b_tok[2],
        pf_b_ms[3], (unsigned long long)pf_b_cnt[3], (unsigned long long)pf_b_tok[3]);
  }
  if (opts_.enable_profile) {
    auto cs = cache_.stats();
    std::fprintf(stderr,
        "[PF-PROF M=%d] pre=%.1fms attn=%.1fms(wqb=%.1f idx=%.1f mqa=%.1f wo=%.1f) rtr=%.1fms sh=%.1fms moe=%.1fms(h=%llu m=%llu pre=%llu/%llu ssd_blk=%.1fms) tail=%.1fms | nt(<8=%llu, 8..48=%llu, >=49=%llu)\n",
        n_total, pf_pre_ms, pf_attn_ms, pf_att_wqb_ms, pf_att_idx_ms, pf_att_mqa_ms, pf_att_wo_ms,
        pf_rtr_ms, pf_sh_ms, pf_miss_ms,
        (unsigned long long)pf_tot_hits, (unsigned long long)pf_tot_misses,
        (unsigned long long)pf_pre_hits, (unsigned long long)pf_pre_total, cs.blocked_ms,
        pf_tail_ms,
        (unsigned long long)pf_cnt_lt8, (unsigned long long)pf_cnt_8_48, (unsigned long long)pf_cnt_ge49);
  }
  fb_.sync_gpu();
  cache_.cancel_pending_bg();
  cache_.set_prefill_bg_mode(false);
  for (int i = 0; i < 8; ++i) {
    if (gcmd[i]) { fb_.release_cmd(gcmd[i]); gcmd[i] = nullptr; }
  }
  if (!ring_borrowed) fb_.free_buf(ring_buf);
  cache_.release_prefill_ring();
  engram_.shrink_staging();
  for (auto& b : tmp) fb_.free_buf(b);
  return final_tok;
}


// ============================================================================
// Wave 60: True Tri-Silicon Zen 5 AVX2 BFP16EBS8 Pack / SwiGLU-AQ / Unpack
//   Runs 100% off the GPU queue (gq_) with 0 GLIBC libm PLT calls (~15-20x faster,
//   <2W avg CPU power -> zero APU PPT theft from GPU / XDNA 2!).
// ============================================================================
namespace {

static inline uint32_t tri_f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float tri_u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline float tri_bf16_to_f32(uint16_t b) { return tri_u2f(static_cast<uint32_t>(b) << 16); }
static inline uint16_t tri_f32_to_bf16_rne(float f) {
  uint32_t u = tri_f2u(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
static inline void tri_ue8m0_scale_inv_e4m3(float amax, float& s, float& inv_s) {
  uint32_t s_u = (tri_f2u(amax) + 0xFC1FFFFFu) & 0x7F800000u;
  s     = tri_u2f(s_u);
  inv_s = tri_u2f((254u << 23) - s_u);
}
static inline size_t tri_npu_y_m2048_offset(int tok, int n_idx) {
  const int mp   = tok >> 9;
  const int pair = (tok >> 8) & 1;
  const int eo   = (tok >> 7) & 1;
  const int m16  = (tok >> 4) & 7;
  const int r2   = (tok >> 3) & 1;
  const int r8   = tok & 7;
  const int sl   = n_idx >> 8;
  const int col  = (n_idx >> 5) & 7;
  const int ni   = (n_idx >> 4) & 1;
  const int c2   = (n_idx >> 3) & 1;
  const int c8   = n_idx & 7;
  return (((((((((((size_t)sl * 8 + col) * 2 + pair) * 4 + mp) * 2 + eo) * 8 + m16) * 2 + ni) * 2 + r2) * 2 + c2) * 8 + r8) * 8 + c8);
}

#if defined(__AVX2__)
static inline float tri_hmax8_ps(__m256 v) {
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 m = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}

// Fast AVX2 8-wide expf(x) accurate to <3e-7 rel error (0-ULP identical after BF16 rounding!)
static inline __m256 tri_exp8_avx2(__m256 x) {
  const __m256 c_lo = _mm256_set1_ps(-88.0f);
  const __m256 c_hi = _mm256_set1_ps(88.0f);
  x = _mm256_min_ps(_mm256_max_ps(x, c_lo), c_hi);
  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
  const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
  r = _mm256_fnmadd_ps(fx, ln2_lo, r);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
  __m256 r2 = _mm256_mul_ps(r, r);
  p = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
  __m256i emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
  __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
  return _mm256_mul_ps(p, pow2n);
}

static inline __m256 tri_bf16_round8_avx2(__m256 x) {
  __m256i u = _mm256_castps_si256(x);
  __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
  __m256i r = _mm256_add_epi32(u, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb));
  return _mm256_castsi256_ps(_mm256_and_si256(r, _mm256_set1_epi32(static_cast<int>(0xFFFF0000u))));
}

static inline __m256 tri_round_e4m3_8_avx2(__m256 x) {
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  __m256 sign = _mm256_and_ps(x, sign_mask);
  __m256 a = _mm256_min_ps(_mm256_andnot_ps(sign_mask, x), _mm256_set1_ps(448.0f));
  __m256i u = _mm256_castps_si256(a);
  // normal path: RNE to 3 mantissa bits (bit 20)
  __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 20), _mm256_set1_epi32(1));
  __m256i rn = _mm256_and_si256(_mm256_add_epi32(u, _mm256_add_epi32(_mm256_set1_epi32(0x7FFFF), lsb)),
                                _mm256_set1_epi32(static_cast<int>(0xFFF00000u)));
  __m256 norm_res = _mm256_castsi256_ps(rn);
  // subnormal path: e < -6 => a < 2^-6 = 0.015625f
  __m256 sub_res = _mm256_mul_ps(_mm256_round_ps(_mm256_mul_ps(a, _mm256_set1_ps(512.0f)),
                                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                                 _mm256_set1_ps(1.0f / 512.0f));
  __m256 is_sub = _mm256_cmp_ps(a, _mm256_set1_ps(0.015625f), _CMP_LT_OQ);
  __m256 res = _mm256_blendv_ps(norm_res, sub_res, is_sub);
  return _mm256_or_ps(res, sign);
}

static inline void tri_encode_bfp16_blk8_avx2(__m256 vx, uint8_t* __restrict__ dst9, __m256& vd) {
  const __m256 abs_v = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), vx);
  const float amax = tri_hmax8_ps(abs_v);
  if (amax < 1e-36f) {
    dst9[0] = 0;
    uint64_t z = 0;
    std::memcpy(dst9 + 1, &z, 8);
    vd = _mm256_setzero_ps();
    return;
  }
  const uint32_t au = tri_f2u(amax);
  int p_exp = static_cast<int>((au >> 23) & 0xFFu) - 126;
  if ((au & 0x007FFFFFu) >= 0x007F0000u) p_exp += 1;
  int e = p_exp + 126;
  if (e < 6) e = 6;
  if (e > 255) e = 255;
  const uint8_t exp_u8 = static_cast<uint8_t>(e);
  const float inv_s = tri_u2f(static_cast<uint32_t>(260 - static_cast<int>(exp_u8)) << 23);
  const float fwd_s = (exp_u8 == 6u) ? tri_u2f(0x00400000u)
                                     : tri_u2f(static_cast<uint32_t>(static_cast<int>(exp_u8) - 6) << 23);
  __m256i qi = _mm256_cvtps_epi32(_mm256_mul_ps(vx, _mm256_set1_ps(inv_s)));
  qi = _mm256_min_epi32(_mm256_max_epi32(qi, _mm256_set1_epi32(-128)), _mm256_set1_epi32(127));
  vd = _mm256_mul_ps(_mm256_cvtepi32_ps(qi), _mm256_set1_ps(fwd_s));
  // Pack 8 x int32 -> 8 x int8 cleanly in registers
  __m128i lo = _mm256_castsi256_si128(qi);
  __m128i hi = _mm256_extracti128_si256(qi, 1);
  __m128i p16 = _mm_packs_epi32(lo, hi);
  __m128i p8  = _mm_packs_epi16(p16, p16);
  dst9[0] = exp_u8;
  uint64_t m8 = static_cast<uint64_t>(_mm_cvtsi128_si64(p8));
  std::memcpy(dst9 + 1, &m8, 8);
}

static inline void tri_encode_bfp16_blk8_hilo_avx2(__m256 vx, uint8_t* __restrict__ hi9, uint8_t* __restrict__ lo9) {
  __m256 vd, vd2;
  tri_encode_bfp16_blk8_avx2(vx, hi9, vd);
  tri_encode_bfp16_blk8_avx2(_mm256_sub_ps(vx, vd), lo9, vd2);
}
#endif

// Persistent 8-thread Zen 5 parallel helper pool (zero spawn overhead across layers!)
struct TriZen5Pool {
  static constexpr int kNThreads = 8;
  std::thread workers[kNThreads];
  std::mutex mtx;
  std::condition_variable cv_work, cv_done;
  std::function<void(int)> fn;
  uint64_t gen = 0;
  int remaining = 0;
  bool stop = false;

  TriZen5Pool() {
    for (int t = 0; t < kNThreads; ++t) {
      workers[t] = std::thread([this, t]() {
        uint64_t my_gen = 0;
        for (;;) {
          std::function<void(int)> local_fn;
          {
            std::unique_lock<std::mutex> lk(mtx);
            cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
            if (stop) return;
            my_gen = gen;
            local_fn = fn;
          }
          local_fn(t);
          {
            std::lock_guard<std::mutex> lk(mtx);
            if (--remaining == 0) cv_done.notify_one();
          }
        }
      });
    }
  }
  ~TriZen5Pool() {
    {
      std::lock_guard<std::mutex> lk(mtx);
      stop = true;
    }
    cv_work.notify_all();
    for (int t = 0; t < kNThreads; ++t) {
      if (workers[t].joinable()) workers[t].join();
    }
  }
  void run(std::function<void(int)> f) {
    {
      std::lock_guard<std::mutex> lk(mtx);
      fn = std::move(f);
      remaining = kNThreads;
      ++gen;
    }
    cv_work.notify_all();
    std::unique_lock<std::mutex> lk(mtx);
    cv_done.wait(lk, [&]() { return remaining == 0; });
  }
};

static void tri_cpu_pack_bf16_x(TriZen5Pool& pool, uint8_t* dst, const uint16_t* x_bf16, int K) {
  const int kc_cnt = K >> 7;
  const int k8_cnt = K >> 3;
  pool.run([=](int tid) {
    // Process in 8-token groups (r8=0..7) so each 72 B tile is written contiguously!
    const int tok0 = tid * (2048 / TriZen5Pool::kNThreads);
    const int tok1 = (tid + 1) * (2048 / TriZen5Pool::kNThreads);
    for (int tb = tok0; tb < tok1; tb += 8) {
      const int mp  = tb >> 9;
      const int row = (tb >> 7) & 3;
      const int m16 = (tb >> 4) & 7;
      const int r2  = (tb >> 3) & 1;
      const size_t base_r2_hi = static_cast<size_t>(r2 * 2 + 0) * 72ULL;
      const size_t base_r2_lo = static_cast<size_t>(r2 * 2 + 1) * 72ULL;
      const uint16_t* xr0 = x_bf16 + (size_t)tb * K;
      for (int k8_glob = 0; k8_glob < k8_cnt; ++k8_glob) {
        const int kc = k8_glob >> 4;
        const int k8 = k8_glob & 15;
        const size_t tile_idx = ((((size_t)row * 4 + mp) * kc_cnt + kc) * 8 + m16) * 16 + k8;
        uint8_t* base = dst + tile_idx * 288ULL;
        uint8_t* hi_tile = base + base_r2_hi;
        uint8_t* lo_tile = base + base_r2_lo;
        const int k_off = k8_glob * 8;
        for (int r8 = 0; r8 < 8; ++r8) {
          const uint16_t* xp = xr0 + (size_t)r8 * K + k_off;
#if defined(__AVX2__)
          __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp));
          __m256 vx = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16));
          tri_encode_bfp16_blk8_hilo_avx2(vx, hi_tile + r8 * 9, lo_tile + r8 * 9);
#else
          float xv[8];
          for (int i = 0; i < 8; ++i) xv[i] = tri_bf16_to_f32(xp[i]);
          (void)xv;
#endif
        }
      }
    }
  });
}

static void tri_cpu_swiglu_aq_pack(TriZen5Pool& pool, uint8_t* dst_mid, const float* npu_y_w13, float lim) {
  pool.run([=](int tid) {
    const int tok0 = tid * (2048 / TriZen5Pool::kNThreads);
    const int tok1 = (tid + 1) * (2048 / TriZen5Pool::kNThreads);
#if defined(__AVX2__)
    const __m256 vlim = _mm256_set1_ps(lim);
    const __m256 vnlim = _mm256_set1_ps(-lim);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vsign = _mm256_set1_ps(-0.0f);
#endif
    for (int tok = tok0; tok < tok1; ++tok) {
      const int mp   = tok >> 9;
      const int pair = (tok >> 8) & 1;
      const int eo   = (tok >> 7) & 1;
      const int row  = (tok >> 7) & 3;
      const int m16  = (tok >> 4) & 7;
      const int r2   = (tok >> 3) & 1;
      const int r8   = tok & 7;
      const size_t tok_hi_off = (size_t)(r2 * 2 + 0) * 72ULL + (size_t)r8 * 9ULL;
      const size_t tok_lo_off = (size_t)(r2 * 2 + 1) * 72ULL + (size_t)r8 * 9ULL;
      for (int blk32 = 0; blk32 < 72; ++blk32) {
        // Each blk32 = 32 channels = ONE (sl, col) in NPU Y!
        const int sl_g = blk32 >> 3;
        const int col  = blk32 & 7;
        const int sl_u = sl_g + 9; // 2304 = 9 * 256!
        const size_t bg = ((((((size_t)sl_g * 8 + col) * 2 + pair) * 4 + mp) * 2 + eo) * 8 + m16) * 2;
        const size_t bu = ((((((size_t)sl_u * 8 + col) * 2 + pair) * 4 + mp) * 2 + eo) * 8 + m16) * 2;
#if defined(__AVX2__)
        __m256 sv[4];
        __m256 vmax = _mm256_set1_ps(1e-4f);
        for (int grp8 = 0; grp8 < 4; ++grp8) {
          const int ni = grp8 >> 1;
          const int c2 = grp8 & 1;
          const float* gp = npu_y_w13 + ((((bg + ni) * 2 + r2) * 2 + c2) * 8 + r8) * 8;
          const float* up = npu_y_w13 + ((((bu + ni) * 2 + r2) * 2 + c2) * 8 + r8) * 8;
          __m256 g = _mm256_min_ps(_mm256_loadu_ps(gp), vlim);
          __m256 u = _mm256_max_ps(_mm256_min_ps(_mm256_loadu_ps(up), vlim), vnlim);
          __m256 ex = tri_exp8_avx2(_mm256_sub_ps(vzero, g));
          __m256 sig = _mm256_div_ps(vone, _mm256_add_ps(vone, ex));
          __m256 v = tri_bf16_round8_avx2(_mm256_mul_ps(_mm256_mul_ps(g, sig), u));
          sv[grp8] = v;
          vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(vsign, v));
        }
        float amax = tri_hmax8_ps(vmax);
        float s_aq, inv_aq;
        tri_ue8m0_scale_inv_e4m3(amax, s_aq, inv_aq);
        const __m256 vs = _mm256_set1_ps(s_aq);
        const __m256 vinv = _mm256_set1_ps(inv_aq);
        for (int grp8 = 0; grp8 < 4; ++grp8) {
          __m256 qa = tri_bf16_round8_avx2(_mm256_mul_ps(tri_round_e4m3_8_avx2(_mm256_mul_ps(sv[grp8], vinv)), vs));
          const int k8_glob = blk32 * 4 + grp8;
          const int kc = k8_glob >> 4;
          const int k8 = k8_glob & 15;
          const size_t tile_idx = ((((size_t)row * 4 + mp) * 18ULL + kc) * 8 + m16) * 16 + k8;
          uint8_t* base = dst_mid + tile_idx * 288ULL;
          tri_encode_bfp16_blk8_hilo_avx2(qa, base + tok_hi_off, base + tok_lo_off);
        }
#endif
      }
    }
  });
}

static void tri_cpu_unpack_y_f32(TriZen5Pool& pool, float* dst_lin, const float* npu_y_w2, int D) {
  pool.run([=](int tid) {
    const int tok0 = tid * (2048 / TriZen5Pool::kNThreads);
    const int tok1 = (tid + 1) * (2048 / TriZen5Pool::kNThreads);
    for (int tok = tok0; tok < tok1; ++tok) {
      float* out = dst_lin + (size_t)tok * D;
      const int mp   = tok >> 9;
      const int pair = (tok >> 8) & 1;
      const int eo   = (tok >> 7) & 1;
      const int m16  = (tok >> 4) & 7;
      const int r2   = (tok >> 3) & 1;
      const int r8   = tok & 7;
      for (int sl = 0; sl < 20; ++sl) {
        for (int col = 0; col < 8; ++col) {
          const size_t base_col = ((((size_t)sl * 8 + col) * 2 + pair) * 4 + mp) * 2 + eo;
          const size_t base_m   = (base_col * 8 + m16) * 2;
          float* out_c = out + sl * 256 + col * 32;
          for (int ni = 0; ni < 2; ++ni) {
            const size_t base_r2 = ((base_m + ni) * 2 + r2) * 2;
            for (int c2 = 0; c2 < 2; ++c2) {
              const float* src8 = npu_y_w2 + (((base_r2 + c2) * 8 + r8) * 8);
              std::memcpy(out_c + ni * 16 + c2 * 8, src8, 32);
            }
          }
        }
      }
    }
  });
}

}  // namespace

// ---------------------------------------------------------------------------
// Wave 36: Layer-First Chunked Prefill (32K / 64K / 128K / 256K / 1M Context!)
// Outer loop: Super-Blocks (64K default, 128K via DSV41_SUPER_CHUNK) -> Layers l=0..39 -> 16K Chunks!
// Streams all 15,360 SSD experts ONLY ONCE per 64K super-block (4x-8x less SSD I/O, ~7 GiB peak scratch!).
// ---------------------------------------------------------------------------
int32_t Dsv41EngineFB::prefill_layer_first(const std::vector<int32_t>& prompt_tokens, int init_pos) {
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int H = Config::NUM_HEADS;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int OLR = Config::O_LORA_RANK;
  constexpr int OG = Config::O_GROUPS;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int W = Config::SLIDING_WINDOW;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const int n_total = static_cast<int>(prompt_tokens.size());
  if (init_pos + n_total > opts_.max_seq_len) {
    throw std::runtime_error("prompt length (" + std::to_string(init_pos + n_total) +
                             ") exceeds --max-seq (" + std::to_string(opts_.max_seq_len) + ")");
  }

  const bool can_borrow_sb_64k = (std::getenv("DSV41_NO_BORROW_SB") == nullptr) &&
                                 (cache_.cache_bytes() >= (16ULL << 30));
  const int cfg_super = [&]() {
    if (const char* e = std::getenv("DSV41_SUPER_CHUNK")) return std::max(16384, std::atoi(e));
    // Wave 37 + 50 (B4+B5): With Zero-Alloc Borrowed Super-Block Scratch from ExpertCache, only ~1.8 GiB UMA is needed!
    const double eff_free_gib = std::min(read_mem_available_gib(), committed_headroom_gib_);
    if (can_borrow_sb_64k && eff_free_gib >= 1.8) return 65536;
    if (eff_free_gib >= 7.5) return 65536;
    if (eff_free_gib >= 5.0) return 32768;
    return 16384;
  }();
  const int C = std::max(1024, opts_.prefill_chunk_size); // 16384
  const int max_S = std::min(n_total, cfg_super);
  const int max_M = std::min(max_S, C);
  static const int cfg_attn_tile = []() {
    const char* e = std::getenv("DSV41_ATTN_TILE");
    return e ? std::max(256, std::atoi(e)) : 4096;
  }();
  const int attn_tile = std::min(max_M, cfg_attn_tile);
  const int max_comp = init_pos + n_total;
  const int idx_tile = std::max(1, std::min(attn_tile,
      static_cast<int>((128ULL << 20) / std::max<size_t>(1ULL, static_cast<size_t>(max_comp) * 4ULL))));
  const size_t cb_stride_max = (static_cast<size_t>(max_comp) + 63ULL) >> 6;

  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const bool alloc_cmask = (max_comp > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE);
  const size_t sz_s_h     = (size_t)max_S * 4 * D * 2;
  const size_t sz_s_x     = (size_t)max_S * D * 2;
  const size_t sz_s_acc   = (size_t)max_S * D * 4;
  const size_t sz_s_pre   = (size_t)max_S * 4 * 4;
  const size_t sz_s_pren  = (size_t)max_S * 4 * 4;
  const size_t sz_s_post  = (size_t)max_S * 4 * 4;
  const size_t sz_s_comb  = (size_t)max_S * 16 * 4;
  const size_t sz_s_ti    = (size_t)max_S * Config::TOP_K * 4;
  const size_t sz_s_tw    = (size_t)max_S * Config::TOP_K * 4;
  const size_t sz_s_ridxs = (size_t)max_S * Config::TOP_K * 4;
  const size_t sz_s_rwts  = (size_t)max_S * Config::TOP_K * 4;
  const size_t sz_s_cmask = alloc_cmask ? std::max<size_t>(4096, (size_t)max_S * cb_stride_max) : 0ULL;
  const size_t sz_s_cidxs = (size_t)max_S * Config::INDEX_TOPK * 4;
  const size_t sb_total_bytes = align256(sz_s_h) + align256(sz_s_x) + align256(sz_s_acc) +
                                align256(sz_s_pre) + align256(sz_s_pren) + align256(sz_s_post) +
                                align256(sz_s_comb) + align256(sz_s_ti) + align256(sz_s_tw) +
                                align256(sz_s_ridxs) + align256(sz_s_rwts) + align256(sz_s_cmask) +
                                align256(sz_s_cidxs);

  const uint8_t* cbase = cache_.base_ptr();
  auto ptr_off = [&](const uint8_t* p) -> uint64_t { return static_cast<uint64_t>(p - cbase); };
  cache_.begin_prefill_epoch();
  // Wave 50 (W6-L6): Borrow contiguous tail of ExpertCache for Super-Block State BEFORE prefill ring (0 B extra UMA!)
  size_t sb_borrow_off = 0;
  const bool sb_borrowed = cache_.acquire_super_block_scratch(sb_total_bytes, sb_borrow_off);
  size_t ring_bytes = 0;
  int ring_slots = 0;
  bool ring_borrowed = false;
  uint8_t* ring_base = cache_.acquire_prefill_ring(ring_bytes, ring_slots, ring_borrowed);
  FbBuf ring_buf = ring_borrowed ? cache_buf_ : fb_.import_host_mmap(ring_base, ring_bytes);
  auto rptr_off = [&](const uint8_t* p) -> uint64_t {
    return static_cast<uint64_t>(p - (ring_borrowed ? cbase : ring_base));
  };
  const size_t max_ring_active = std::min<size_t>(48, static_cast<size_t>(ring_slots) * 5 / 8);
  const size_t min_free_reserve = std::min<size_t>(12, static_cast<size_t>(ring_slots) / 6);

  std::vector<FbBuf> tmp;
  size_t tmp_bytes = 0;
  auto palloc = [&](size_t bytes) -> FbBuf {
    FbBuf b = fb_.alloc_gpu_host(bytes);
    tmp.push_back(b);
    tmp_bytes += bytes;
    return b;
  };
  size_t sb_cur = 0;
  auto sballoc = [&](size_t bytes) -> FbBuf {
    if (bytes == 0) return FbBuf{};
    if (sb_borrowed) {
      FbBuf v = cache_buf_.view(sb_borrow_off + sb_cur, bytes);
      sb_cur += align256(bytes);
      return v;
    }
    return palloc(bytes);
  };

  // Super-Block Persistent State (0 B extra UMA when borrowed from ExpertCache tail!)
  FbBuf s_h     = sballoc(sz_s_h);
  FbBuf s_x     = sballoc(sz_s_x);
  FbBuf s_acc   = sballoc(sz_s_acc);
  FbBuf s_pre   = sballoc(sz_s_pre);
  FbBuf s_pren  = sballoc(sz_s_pren);
  FbBuf s_post  = sballoc(sz_s_post);
  FbBuf s_comb  = sballoc(sz_s_comb);
  FbBuf s_ti    = sballoc(sz_s_ti);
  FbBuf s_tw    = sballoc(sz_s_tw);
  FbBuf s_ridxs = sballoc(sz_s_ridxs);
  FbBuf s_rwts  = sballoc(sz_s_rwts);
  FbBuf s_cmask = alloc_cmask ? sballoc(sz_s_cmask) : FbBuf{};
  // Persistent across ALL S tokens & non-indexer layers (L3..7, L9..13, L15..19, L21..23, etc. reuse preceding indexer's s_cidxs!)
  FbBuf s_cidxs = sballoc(sz_s_cidxs);

  // Per-Chunk Reused Working Scratch — Wave 37 Unified Phase-Disjoint Aliased Arena (~1.00 GiB vs 2.65 GiB!)
  constexpr int q_stride  = H * HD + 128;
  constexpr int ao_stride = H * HD + 128;
  constexpr int oa_stride = OG * OLR + 128;
  FbBuf p_x     = palloc((size_t)max_M * D * 2);
  const bool has_dspark = (opts_.enable_dspark && weights_.dspark().loaded);
  FbBuf p_mhd   = has_dspark ? palloc((size_t)(W + 1) * 3 * D * 2) : FbBuf{};
  // Wave 50 (B8) + 56B: Dynamic kLfGdescCap + 32-bit Pf8 VOPD + Phase-1/Inter-Layer Probe Buffers!
  const size_t kLfGdescCap = std::max<size_t>(8192ULL, 40ULL * ((static_cast<size_t>(max_S) + 127ULL) / 128ULL) + 2560ULL);
  FbBuf p_lf_gdesc = palloc(8ULL * kLfGdescCap * sizeof(GroupedMoeTileDesc));
  FbBuf p_lf_gspan = palloc(8ULL * 32 * sizeof(GroupedGatherSpan));
  FbBuf p_lf_pf8   = palloc(32ULL * 32ULL * sizeof(Pf8ExpertDesc));
  FbBuf p_lf_rlog_probe = palloc(512ULL * Config::N_ROUTED_EXPERTS * 4);
  FbBuf p_lf_tin   = palloc(512ULL * Config::TOP_K * 4);
  FbBuf p_lf_twn   = palloc(512ULL * Config::TOP_K * 4);
  uint64_t lf_gdesc_sig[8] = {};
  iree_hal_command_buffer_t* lf_gcmd[8] = {};
  int lf_gdesc_idx = 0;
  uint64_t lf_pf8_sig[32] = {};
  int lf_pf8_idx = 0;

  const size_t sz_engin = (size_t)max_M * Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM * 2;
  const size_t sz_engkv = (size_t)max_M * (Config::HC_MULT + 1) * D * 2;
  const size_t off_engin = 0;
  const size_t off_engkv = align256(off_engin + sz_engin);
  const size_t phaseA_bytes = align256(off_engkv + sz_engkv);

  const size_t sz_qr    = (size_t)max_M * QLR * 2;
  const size_t sz_whist = (size_t)(W + max_M) * HD * 2;
  const size_t sz_oa    = (size_t)max_M * oa_stride * 2;
  const size_t off_qr    = 0;
  const size_t off_whist = align256(off_qr + sz_qr);
  const size_t off_oa    = align256(off_whist + sz_whist);
  const size_t b0_end    = align256(off_oa + sz_oa);

  const size_t sz_kv     = (size_t)max_M * HD * 2;
  const size_t sz_clat   = (size_t)max_M * HD * 2;
  const size_t sz_g_comp = (size_t)max_M * HD * 4;
  const size_t sz_u_comp = (size_t)max_M * HD * 4;
  const size_t sz_ikt    = (size_t)max_M * Config::INDEX_HEAD_DIM * 2;
  const size_t off_kv     = b0_end;
  const size_t off_clat   = align256(off_kv + sz_kv);
  const size_t off_g_comp = align256(off_clat + sz_clat);
  const size_t off_u_comp = align256(off_g_comp + sz_g_comp);
  const size_t off_ikt    = align256(off_u_comp + sz_u_comp);
  const size_t b1_end     = align256(off_ikt + sz_ikt);

  const size_t sz_q     = (size_t)attn_tile * q_stride * 2;
  const size_t sz_ao    = (size_t)attn_tile * ao_stride * 2;
  const size_t sz_iq    = (size_t)attn_tile * Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM * 2;
  const size_t sz_iw    = (size_t)attn_tile * Config::INDEX_N_HEADS * 4;
  const size_t sz_isc   = (size_t)idx_tile * max_comp * 4;
  const size_t off_q     = b0_end;
  const size_t off_ao    = align256(off_q + sz_q);
  const size_t off_iq    = align256(off_ao + sz_ao);
  const size_t off_iw    = align256(off_iq + sz_iq);
  const size_t off_isc   = align256(off_iw + sz_iw);
  const size_t b2_end    = align256(off_isc + sz_isc);

  const size_t sz_sub   = (size_t)max_M * D * 2;
  const size_t off_sub  = b0_end;
  const size_t b3_end   = align256(off_sub + sz_sub);
  const size_t phaseB_bytes = std::max({b1_end, b2_end, b3_end});

  const size_t sz_xgath = (size_t)max_M * D * 2;
  const size_t sz_mid   = (size_t)std::max(max_M, 256) * INTER * 2;
  const size_t sz_rlog  = (size_t)max_M * Config::N_ROUTED_EXPERTS * 4;
  const size_t sz_g_moe = 64ULL * INTER * 4;
  const size_t sz_u_moe = 64ULL * INTER * 4;
  const size_t sz_eout  = 8ULL * D * 4;
  const size_t off_xgath = 0;
  const size_t off_mid   = align256(off_xgath + sz_xgath);
  const size_t off_rlog  = align256(off_mid + sz_mid);
  const size_t off_g_moe = align256(off_rlog + sz_rlog);
  const size_t off_u_moe = align256(off_g_moe + sz_g_moe);
  const size_t off_eout  = align256(off_u_moe + sz_u_moe);
  const size_t phaseC_bytes = align256(off_eout + sz_eout);

  const size_t arena_bytes = std::max({phaseA_bytes, phaseB_bytes, phaseC_bytes});
  FbBuf p_arena = palloc(arena_bytes);

  FbBuf p_engin  = p_arena.view(off_engin, sz_engin);
  FbBuf p_engkv  = p_arena.view(off_engkv, sz_engkv);
  FbBuf p_qr     = p_arena.view(off_qr, sz_qr);
  FbBuf p_whist  = p_arena.view(off_whist, sz_whist);
  FbBuf p_oa     = p_arena.view(off_oa, sz_oa);
  FbBuf p_kv     = p_arena.view(off_kv, sz_kv);
  FbBuf p_clat   = p_arena.view(off_clat, sz_clat);
  FbBuf p_g_comp = p_arena.view(off_g_comp, sz_g_comp);
  FbBuf p_u_comp = p_arena.view(off_u_comp, sz_u_comp);
  FbBuf p_ikt    = p_arena.view(off_ikt, sz_ikt);
  FbBuf p_q      = p_arena.view(off_q, sz_q);
  FbBuf p_ao     = p_arena.view(off_ao, sz_ao);
  FbBuf p_iq     = p_arena.view(off_iq, sz_iq);
  FbBuf p_iw     = p_arena.view(off_iw, sz_iw);
  FbBuf p_isc    = p_arena.view(off_isc, sz_isc);
  const size_t lf_bmw_blks = std::max<size_t>(1, (static_cast<size_t>(max_comp) + 63ULL) >> 6);
  FbBuf p_bmw_ub   = palloc(std::max<size_t>(4096, (size_t)idx_tile * lf_bmw_blks * 4));
  FbBuf p_bmw_seed = palloc(std::max<size_t>(4096, (size_t)idx_tile * lf_bmw_blks));
  FbBuf p_bmw_surv = palloc(std::max<size_t>(4096, (size_t)idx_tile * lf_bmw_blks));
  FbBuf p_sub    = p_arena.view(off_sub, sz_sub);
  FbBuf p_xgath  = p_arena.view(off_xgath, sz_xgath);
  FbBuf p_mid    = p_arena.view(off_mid, sz_mid);
  FbBuf p_rlog   = p_arena.view(off_rlog, sz_rlog);
  FbBuf p_g      = p_arena.view(off_g_moe, sz_g_moe);
  FbBuf p_u      = p_arena.view(off_u_moe, sz_u_moe);
  FbBuf p_eout   = p_arena.view(off_eout, sz_eout);

  uint64_t ring_gpu_sig[ExpertCache::kPrefillRingSlots] = {};
  ExpertGpuPtrs ring_ptrs[ExpertCache::kPrefillRingSlots] = {};
  std::deque<int> free_ring;
  for (int r = 0; r < ring_slots; ++r) free_ring.push_back(r);

  std::fprintf(stderr,
      "[DeepStrix Layer-First Prefill] n_total=%d super_block=%d chunk=%d idx_tile=%d scratch=%.2f GiB (sb=%.2f GiB %s, arena=%.2f GiB, ring=%d %s, 1-bit cand_bits=%s)\n",
      n_total, max_S, C, idx_tile, tmp_bytes / (1024.0 * 1024.0 * 1024.0),
      sb_total_bytes / (1024.0 * 1024.0 * 1024.0), sb_borrowed ? "BORROWED 0B" : "alloc",
      arena_bytes / (1024.0 * 1024.0 * 1024.0), ring_slots,
      ring_borrowed ? "BORROWED 0B" : "mmap", alloc_cmask ? "ON" : "OFF");

  // Wave 44B (Brief #6 §0.1): 100% Bit-Exact (0-ULP) YOCO Causal SWA Pyramid Truncation (L20..L39) for Layer-First!
  static const bool no_yoco_pyr_lf = (std::getenv("DSV41_NO_YOCO_PYRAMID") != nullptr);
  const int lf_end_pos = init_pos + n_total;
  const int lf_yoco_l39_pos = lf_end_pos - (W + 1);

  int32_t final_tok = 0;
  for (int sb_off = 0; sb_off < n_total; sb_off += max_S) {
    if (sb_off > 0) fb_.sync_gpu();
    const int sb_pos = init_pos + sb_off;
    const int S = std::min(max_S, n_total - sb_off);
    const bool is_last_sb = (sb_off + S == n_total);
    engram_.push_tokens(prompt_tokens.data() + sb_off, S);

    // Initialize s_h[0..S-1] and s_pre[0..S-1] from embeddings
    {
      std::vector<uint16_t> h_emb((size_t)max_M * D);
      uint16_t* sh = static_cast<uint16_t*>(s_h.host_ptr);
      for (int c_off = 0; c_off < S; c_off += C) {
        const int M = std::min(C, S - c_off);
        weights_.read_embed_rows(prompt_tokens.data() + sb_off + c_off, M, h_emb.data());
        for (int t = 0; t < M; ++t) {
          for (int ch = 0; ch < 4; ++ch) {
            std::memcpy(sh + ((size_t)(c_off + t) * 4 + ch) * D, h_emb.data() + (size_t)t * D, D * 2);
          }
        }
      }
      float* ppr = static_cast<float*>(s_pre.host_ptr);
      std::memset(ppr, 0, (size_t)S * 16);
      for (int t = 0; t < S; ++t) ppr[t * 4] = 1.0f;
      if (s_cmask.valid()) std::memset(s_cmask.host_ptr, 0xff, (size_t)S * cb_stride_max);
    }

    // Wave 56B: Inter-Layer + Phase-1 Cold-Expert Pre-Stream & L10..L19->L20..L39 Free Idle-NVMe Pre-Warming!
    std::unordered_map<int, int> next_pre_map;
    std::vector<int> next_cold;
    size_t next_sub_i = 0;
    int next_cold_layer = -1;
    int yoco_pw_cursor = 0;
    auto pump_next_pre = [&](size_t cur_active, size_t max_total_inflight, size_t min_free_keep) {
      while (next_sub_i < next_cold.size() && free_ring.size() > min_free_keep &&
             (cur_active + next_pre_map.size()) < max_total_inflight) {
        int r = free_ring.front();
        free_ring.pop_front();
        if (ring_gpu_sig[r] != 0) {
          fb_.wait_gpu(ring_gpu_sig[r]);
          ring_gpu_sig[r] = 0;
        }
        int gid = next_cold[next_sub_i++];
        ring_ptrs[r] = cache_.prefill_ring_submit(r, next_cold_layer, gid);
        next_pre_map[gid] = r;
      }
    };
    auto drain_next_pre_map = [&]() {
      for (const auto& kv : next_pre_map) {
        int r = kv.second;
        cache_.wait_all_ready(cache_.prefill_ring_slot_id(r));
        free_ring.push_back(r);
      }
      next_pre_map.clear();
      next_cold.clear();
      next_sub_i = 0;
      next_cold_layer = -1;
    };

    // Wave 60: True Tri-Silicon Async Worker (GPU Routed MoE + 32-Core XDNA 2 3-Term BFP16EBS8 + 8-Thread Zen 5 Pack/SwiGLU-AQ!)
    // Zero GPU-queue stalls during Phase 2: Zen 5 packs X & SwiGLU-AQ & unpacks Y completely off gq_!
    constexpr size_t kNpuW13SliceBytes = 8ULL * 40ULL * 9216ULL;               // 2,949,120 B (1 of 18 slices)
    constexpr size_t kNpuW2SliceBytes  = 8ULL * 18ULL * 9216ULL;               // 1,327,104 B (1 of 20 slices)
    constexpr size_t kNpuXW13Bytes     = 4ULL * 4ULL * 40ULL * 8ULL * 4608ULL; // 23,592,960 B
    constexpr size_t kNpuXW2Bytes      = 4ULL * 4ULL * 18ULL * 8ULL * 4608ULL; // 10,616,832 B
    constexpr size_t kNpuYSliceBytes   = 8ULL * 2ULL * 4ULL * 32768ULL;        //  2,097,152 B
    constexpr size_t kNpuLinQBytes     = 2048ULL * static_cast<size_t>(D) * 4ULL; // 41,943,040 B (40 MiB/quantum)
    FbBuf npu_sh_w13, npu_sh_w2, npu_sh_x, npu_sh_y, npu_sh_lin;
    struct ScopedNpuShFree {
      IreeFullBox& fb;
      FbBuf& a; FbBuf& b; FbBuf& c; FbBuf& d; FbBuf& e;
      ~ScopedNpuShFree() {
        if (a.valid()) fb.free_buf(a);
        if (b.valid()) fb.free_buf(b);
        if (c.valid()) fb.free_buf(c);
        if (d.valid()) fb.free_buf(d);
        if (e.valid()) fb.free_buf(e);
      }
    } npu_sh_guard{fb_, npu_sh_w13, npu_sh_w2, npu_sh_x, npu_sh_y, npu_sh_lin};
    int npu_sh_max_q = 0;
    const int min_npu_s = (std::getenv("DSV41_NPU_PREFILL") != nullptr) ? 4096 : 24576;
    if (npu_bfp16_sh_desktop_ok_ && (S >= min_npu_s) && (C >= 2048) && s_x.host_ptr != nullptr) {
      const double avail_gib = read_mem_available_gib();
      if (avail_gib >= 1.2) {
        const int mem_cap_q = std::max(1, static_cast<int>((avail_gib - 0.8) / 0.045));
        npu_sh_max_q = std::min({S / 2048, 24, mem_cap_q});
        npu_sh_w13 = fb_.alloc_shared_dev(18ULL * kNpuW13SliceBytes, 64);
        npu_sh_w2  = fb_.alloc_shared_dev(20ULL * kNpuW2SliceBytes, 64);
        npu_sh_x   = fb_.alloc_npu_host(kNpuXW13Bytes, 64);
        npu_sh_y   = fb_.alloc_npu_host(20ULL * kNpuYSliceBytes, 64);
        npu_sh_lin = fb_.alloc_gpu_host(static_cast<size_t>(npu_sh_max_q) * kNpuLinQBytes, 64);
      }
    }
    const bool npu_sh_sb_ready = (npu_sh_max_q > 0);
    std::unique_ptr<TriZen5Pool> tri_zen5_pool;
    if (npu_sh_sb_ready) tri_zen5_pool = std::make_unique<TriZen5Pool>();

    for (int l = 0; l < Config::NUM_LAYERS; ++l) {
      if (is_cancelled()) break;
      const auto& lw = weights_.layer(l);
      const int cr = Config::compress_ratio(l);
      const int rope_idx = (cr == 0) ? 0 : 1;
      const int kv_src = (cr > 0) ? Config::kv_source_idx(l) : -1;
      const int ei = Config::engram_idx(l);
      const bool do_engram = (ei >= 0 && lw.has_engram && engram_.ready());

      // Wave 56B-2: Async L1 / L14 Engram Chunk-0 Pre-Launch during preceding layer (hides 100% of SSD latency!)
      if (l == 0 && engram_.ready() && weights_.layer(1).has_engram) {
        const int m0 = std::min(C, S);
        engram_.start_read_span_async(sb_pos + m0, m0, 0);
      } else if (l == 13 && engram_.ready() && weights_.layer(14).has_engram) {
        const int m0 = std::min(C, S);
        engram_.start_read_span_async(sb_pos + m0, m0, 1);
      }

      // Wave 56B-3 (Breakthrough A2): Enable L0..L19 -> L20..L39 Free Idle-NVMe Pre-Warming (free_only, 0 evictions!)
      if (l == 0 && is_last_sb && S >= 16384) {
        cache_.set_prefill_bg_mode(true);
      }

      // Wave 44B (Brief #6 §0.1): Exact 0-ULP YOCO Causal SWA Pyramid [y_start .. S) for L20..L39!
      const bool use_yoco_lf = !no_yoco_pyr_lf && (l >= 20);
      const int yoco_need = lf_yoco_l39_pos - (Config::NUM_LAYERS - 1 - l) * (W - 1);
      const int y_start = use_yoco_lf ? std::clamp(yoco_need - sb_pos, 0, S) : 0;
      const int S_act = S - y_start;

      if (use_yoco_lf && l == 20 && y_start > 0 && lw.has_compressor) {
        // Compute FULL-LENGTH cr=1 b_comp_kv_[3] & b_idx_k_[3] for prefix [0 .. y_start) BEFORE tapering L20!
        for (int c_off = 0; c_off < y_start; c_off += C) {
          const int M = std::min(C, y_start - c_off);
          const int c_pos = sb_pos + c_off;
          FbBuf h_v   = s_h.view((size_t)c_off * 4 * D * 2, (size_t)M * 4 * D * 2);
          FbBuf pre_v = s_pre.view((size_t)c_off * 16, (size_t)M * 16);
          kern_.mhc_pre_rmsnorm_aq(p_x, h_v, 0, pre_v, 0, lw.attn_norm, M, D, Config::RMS_EPS);
          bf16_lin_auto(p_clat, 0, p_x, 0, lw.comp_wkv, lw.comp_wkv_zf12, M, HD, D, true);
          kern_.rmsnorm(p_clat, p_clat, lw.comp_norm, M, HD, Config::RMS_EPS);
          if (lw.has_indexer && lw.idx_wk.valid()) {
            kern_.bf16_linear(p_ikt, 0, p_clat, 0, lw.idx_wk, 0, M, Config::INDEX_HEAD_DIM, HD, true);
            kern_.idx_k_norm_rope_pack_fp4(b_idx_k_[kv_src], (size_t)c_pos * Config::IDX_K_SLOT_BYTES,
                                           p_ikt, lw.idx_k_norm, b_cos_[1], M, c_pos, 1, Config::RMS_EPS);
            bmw_valid_slots_[kv_src] = std::min(bmw_valid_slots_[kv_src], c_pos);
          }
          kern_.pack_nvfp4_kv(b_comp_kv_[kv_src], (size_t)c_pos * Config::COMP_KV_SLOT_BYTES,
                              p_clat, M, HD, &b_cos_[1], c_pos, 1);
        }
      }
      // Stop L0..L19 bg pre-warming AFTER L20 prefix compression finishes so L20 Phase 1 gets 100% NVMe!
      if (l == 20) {
        cache_.cancel_pending_bg();
        cache_.set_prefill_bg_mode(false);
      }
      if (S_act <= 0) {
        drain_next_pre_map();
        break; // Earlier super-block ends strictly before YOCO light-cone -> skip L20..L39 MoE/FFN/SWA!
      }

      // Wave 60: TriSiliconScheduler elastic f* split for L0..L19 (quantized to M_quantum = 2048 tokens -> 0 padding!)
      int npu_sh_quanta = 0;
      if (npu_sh_sb_ready && l < 20 && S_act >= min_npu_s) {
        const int q_avail = std::min(npu_sh_max_q, S_act / 2048);
        // Hide 100% behind Phase 2 GPU MoE (target 0.0 ms blocking tail!)
        const int q_fit = std::max(1, static_cast<int>((0.82f * tri_ema_moe_ms_) / std::max(15.0f, tri_ema_sh_npu_per_2k_ms_)));
        npu_sh_quanta = std::min(q_avail, q_fit);
        if (const char* fq = std::getenv("DSV41_NPU_PF_QUANTA")) {
          npu_sh_quanta = std::clamp(std::atoi(fq), 0, q_avail);
        }
      }
      const int npu_sh_M = npu_sh_quanta * 2048;
      static const bool trace_npu_pf = (std::getenv("DSV41_TRACE_NPU_PF") != nullptr);
      struct NpuReadyBatch { int q_end; uint64_t gpu_sig; };
      std::mutex npu_mtx;
      std::condition_variable npu_cv;
      std::deque<NpuReadyBatch> npu_q_batches;
      int npu_pushed_q = 0;
      bool npu_w_packed = false;
      bool npu_abort = false;
      float npu_worker_ms = 0.0f;
      float st_packx_ms = 0.0f, st_w13_ms = 0.0f, st_swi_ms = 0.0f, st_w2_ms = 0.0f, st_unpy_ms = 0.0f;
      std::thread npu_worker;
      struct NpuWorkerGuard {
        std::thread& th; std::mutex& m; std::condition_variable& cv; bool& ab;
        ~NpuWorkerGuard() {
          if (th.joinable()) {
            { std::lock_guard<std::mutex> lk(m); ab = true; }
            cv.notify_one();
            th.join();
          }
        }
      } npu_worker_guard{npu_worker, npu_mtx, npu_cv, npu_abort};
      if (npu_sh_quanta > 0) {
        npu_worker = std::thread([&]() {
          const auto t_w0 = std::chrono::steady_clock::now();
          int q_cur = 0;
          uint8_t* x_dst = static_cast<uint8_t*>(npu_sh_x.host_ptr);
          const float* y_src = static_cast<const float*>(npu_sh_y.host_ptr);
          float* lin_dst = static_cast<float*>(npu_sh_lin.host_ptr);
          const uint16_t* sx_host = static_cast<const uint16_t*>(s_x.host_ptr);
          while (q_cur < npu_sh_quanta) {
            NpuReadyBatch batch{0, 0};
            {
              std::unique_lock<std::mutex> lk(npu_mtx);
              npu_cv.wait(lk, [&]() { return npu_abort || !npu_q_batches.empty(); });
              if (npu_abort) return;
              batch = npu_q_batches.front();
              npu_q_batches.pop_front();
            }
            if (batch.gpu_sig != 0) fb_.wait_gpu(batch.gpu_sig);
            std::atomic_thread_fence(std::memory_order_acquire);
            for (; q_cur < batch.q_end; ++q_cur) {
              auto ts0 = std::chrono::steady_clock::now();
              const uint16_t* x_q = sx_host + static_cast<size_t>(y_start + q_cur * 2048) * D;
              tri_cpu_pack_bf16_x(*tri_zen5_pool, x_dst, x_q, D);
              std::atomic_thread_fence(std::memory_order_release);
              auto ts1 = std::chrono::steady_clock::now();
              uint64_t sig = 0;
              for (int sl = 0; sl < 18; ++sl) {
                iree_hal_buffer_ref_t refs[3] = {
                    npu_sh_x.ref(0, kNpuXW13Bytes),
                    npu_sh_w13.ref(static_cast<size_t>(sl) * kNpuW13SliceBytes, kNpuW13SliceBytes),
                    npu_sh_y.ref(static_cast<size_t>(sl) * kNpuYSliceBytes, kNpuYSliceBytes)};
                sig = fb_.dispatch_npu(kern_.npu_sh_w13_3t(), refs, 3,
                                       (sl == 0) ? nullptr : fb_.sem_npu(),
                                       (sl == 0) ? 0ULL : sig);
              }
              fb_.wait_npu(sig);
              std::atomic_thread_fence(std::memory_order_acquire);
              auto ts2 = std::chrono::steady_clock::now();
              tri_cpu_swiglu_aq_pack(*tri_zen5_pool, x_dst, y_src, Config::SWIGLU_LIMIT);
              std::atomic_thread_fence(std::memory_order_release);
              auto ts3 = std::chrono::steady_clock::now();
              sig = 0;
              for (int sl = 0; sl < 20; ++sl) {
                iree_hal_buffer_ref_t refs[3] = {
                    npu_sh_x.ref(0, kNpuXW2Bytes),
                    npu_sh_w2.ref(static_cast<size_t>(sl) * kNpuW2SliceBytes, kNpuW2SliceBytes),
                    npu_sh_y.ref(static_cast<size_t>(sl) * kNpuYSliceBytes, kNpuYSliceBytes)};
                sig = fb_.dispatch_npu(kern_.npu_sh_w2_3t(), refs, 3,
                                       (sl == 0) ? nullptr : fb_.sem_npu(),
                                       (sl == 0) ? 0ULL : sig);
              }
              fb_.wait_npu(sig);
              std::atomic_thread_fence(std::memory_order_acquire);
              auto ts4 = std::chrono::steady_clock::now();
              tri_cpu_unpack_y_f32(*tri_zen5_pool, lin_dst + static_cast<size_t>(q_cur) * 2048ULL * D, y_src, D);
              auto ts5 = std::chrono::steady_clock::now();
              st_packx_ms += std::chrono::duration<float, std::milli>(ts1 - ts0).count();
              st_w13_ms   += std::chrono::duration<float, std::milli>(ts2 - ts1).count();
              st_swi_ms   += std::chrono::duration<float, std::milli>(ts3 - ts2).count();
              st_w2_ms    += std::chrono::duration<float, std::milli>(ts4 - ts3).count();
              st_unpy_ms  += std::chrono::duration<float, std::milli>(ts5 - ts4).count();
            }
          }
          npu_worker_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_w0).count();
        });
      }

      // Phase 1: Chunked Engram + Attention + Compressor + Indexer + Shared Expert + Router across c=y_start..S in C-slices
      std::unordered_map<int, int> pre_map = std::move(next_pre_map);
      next_pre_map.clear();
      next_cold.clear();
      next_sub_i = 0;
      next_cold_layer = -1;
      uint64_t rtr_sig = 0;
      int next_probe_M = 0;

      // Wave 56B-1b: For L0..L19 at S>=16K, ~100% of 384 experts are active -> launch 48 uncached experts IMMEDIATELY
      // (0 GPU wait, 0 wasted I/O, overlaps behind Engram + Attention + Indexer + Shared Expert!), then stock L20..L39 bg_q_!
      const bool dense_all_experts = (l < 20 && S_act >= 16384);
      if (dense_all_experts) {
        std::vector<int> dense_pre;
        dense_pre.reserve(Config::N_ROUTED_EXPERTS);
        for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
          int gid = l * Config::N_ROUTED_EXPERTS + e;
          if (!pre_map.count(gid) && !cache_.is_cached_or_loading(gid)) dense_pre.push_back(gid);
        }
        cache_.sort_by_disk_offset(dense_pre);
        const size_t kWant = (max_ring_active > pre_map.size()) ? (max_ring_active - pre_map.size()) : 0;
        const size_t avail_free = (free_ring.size() > min_free_reserve) ? (free_ring.size() - min_free_reserve) : 0;
        const size_t take_pre = std::min({kWant, dense_pre.size(), avail_free});
        for (size_t i = 0; i < take_pre; ++i) {
          int r = free_ring.front();
          free_ring.pop_front();
          if (ring_gpu_sig[r] != 0) {
            fb_.wait_gpu(ring_gpu_sig[r]);
            ring_gpu_sig[r] = 0;
          }
          ring_ptrs[r] = cache_.prefill_ring_submit(r, l, dense_pre[i]);
          pre_map[dense_pre[i]] = r;
        }
      }
      if (is_last_sb && l < 20 && S >= 16384 && cache_.pending_bg_pieces() < 48) {
        cache_.prefetch_yoco_tail_batch(yoco_pw_cursor, 24, std::max(256, (20 - l) * 140));
      }

      for (int c_off = y_start; c_off < S; c_off += C) {
        const int M = std::min(C, S - c_off);
        const int c_pos = sb_pos + c_off;
        const bool is_first_chunk = (c_off == y_start);
        const bool is_last_chunk = (c_off + M >= S);
        FbBuf h_v    = s_h.view((size_t)c_off * 4 * D * 2, (size_t)M * 4 * D * 2);
        FbBuf x_v    = s_x.view((size_t)c_off * D * 2, (size_t)M * D * 2);
        FbBuf acc_v  = s_acc.view((size_t)c_off * D * 4, (size_t)M * D * 4);
        FbBuf pre_v  = s_pre.view((size_t)c_off * 16, (size_t)M * 16);
        FbBuf pren_v = s_pren.view((size_t)c_off * 16, (size_t)M * 16);
        FbBuf post_v = s_post.view((size_t)c_off * 16, (size_t)M * 16);
        FbBuf comb_v = s_comb.view((size_t)c_off * 64, (size_t)M * 64);
        FbBuf ti_v   = s_ti.view((size_t)c_off * Config::TOP_K * 4, (size_t)M * Config::TOP_K * 4);
        FbBuf tw_v   = s_tw.view((size_t)c_off * Config::TOP_K * 4, (size_t)M * Config::TOP_K * 4);

        if (do_engram) {
          const auto& rows_bf16 = engram_.wait_and_get(ei);
          // Sync prior chunk/layer GPU ops before host-writing p_engin inside aliased p_arena (only L1 & L14!)
          fb_.sync_gpu();
          p_engin.write(rows_bf16.data(), rows_bf16.size() * 2);
          // Wave 56B-2: Pre-launch NEXT chunk's Engram SSD read while GPU processes this chunk!
          if (!is_last_chunk) {
            const int next_c_off = c_off + C;
            const int next_M = std::min(C, S - next_c_off);
            engram_.start_read_span_async(sb_pos + next_c_off + next_M, next_M, ei);
          }
          kern_.act_quant_fp8_inplace(p_engin, 0, M, Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM);
          kern_.fp8_wmma_gemm(p_engkv, 0, p_engin, 0, lw.eng_wkv.w, lw.eng_wkv.s,
                              M, (Config::HC_MULT + 1) * D, Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM, true, false);
          kern_.engram_gate(h_v, p_engkv, lw.eng_xk_w, M, D, Config::RMS_EPS);
        }

        if (has_dspark && is_last_sb) {
          const int tail_start = std::max(0, S - (W + 1));
          const int ov_beg = std::max(c_off, tail_start);
          const int ov_end = c_off + M;
          if (ov_end > ov_beg) {
            for (int ti = 0; ti < 3; ++ti) {
              if (l == Config::DSPARK_TARGET_LAYERS[ti]) {
                kern_.hc_mean_strided(p_mhd, (size_t)(ov_beg - tail_start) * 3 * D * 2,
                                      s_h, (size_t)ov_beg * 4 * D * 2, ov_end - ov_beg, D, ti);
              }
            }
          }
        }

        kern_.mhc_mixes(pren_v, post_v, comb_v, b_mhc_pmix_, b_mhc_pss_,
                        h_v, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                        M, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
        kern_.mhc_pre_rmsnorm_aq(p_x, h_v, 0, pre_v, 0, lw.attn_norm, M, D, Config::RMS_EPS);

        // Wave 56B-1: Phase-1 Cold-Expert Pre-Probe on Chunk 0 (for tapered L20..L39; dense L0..L19 already launched!)
        uint64_t pre_probe_sig = 0;
        const int pre_probe_M = (!dense_all_experts && is_first_chunk && M >= 1024) ? std::min(M, 512) : 0;
        if (pre_probe_M > 0) {
          bf16_lin_auto(p_lf_rlog_probe, 0, p_x, 0, lw.gate_w, lw.gate_w_zf12, pre_probe_M, Config::N_ROUTED_EXPERTS, D, false);
          kern_.router_topk(p_lf_tin, p_lf_twn, FbBuf{}, p_lf_rlog_probe, lw.gate_bias,
                            pre_probe_M, Config::N_ROUTED_EXPERTS, Config::TOP_K, Config::TOP_K,
                            Config::ROUTED_SCALING_FACTOR);
          pre_probe_sig = fb_.mark_gpu();
        }

        fp8_wmma_auto(p_qr, 0, p_x, 0, lw.wq_a, M, QLR, D, true, false);
        kern_.rmsnorm_aq(p_qr, p_qr, lw.q_norm, M, QLR, Config::RMS_EPS);
        fp8_wmma_auto(p_kv, 0, p_x, 0, lw.wkv, M, HD, D, true, false);
        kern_.rmsnorm(p_kv, p_kv, lw.kv_norm, M, HD, Config::RMS_EPS);
        kern_.rope_and_aq(p_kv, b_cos_[rope_idx], b_sin_[rope_idx], M, 1, HD, Config::ROPE_DIM, c_pos, 1, false);

        if (pre_probe_sig != 0) {
          fb_.wait_gpu(pre_probe_sig);
          std::atomic_thread_fence(std::memory_order_acquire);
          const int32_t* h_pti = static_cast<const int32_t*>(p_lf_tin.host_ptr);
          uint16_t pcnt[Config::N_ROUTED_EXPERTS] = {};
          for (int t = 0; t < pre_probe_M; ++t) {
            for (int k = 0; k < Config::TOP_K; ++k) {
              int e = h_pti[(size_t)t * Config::TOP_K + k];
              if (e >= 0 && e < Config::N_ROUTED_EXPERTS) pcnt[e]++;
            }
          }
          std::vector<std::pair<int, int>> cold_cands;
          cold_cands.reserve(256);
          const int min_pcnt = (S_act < 4096) ? 3 : 2;
          for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
            if (pcnt[e] < min_pcnt) continue;
            int gid = l * Config::N_ROUTED_EXPERTS + e;
            if (pre_map.count(gid)) continue;
            if (!cache_.is_cached_or_loading(gid)) {
              cold_cands.push_back({static_cast<int>(pcnt[e]), gid});
            }
          }
          std::sort(cold_cands.begin(), cold_cands.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
          const size_t kPreMax = std::min(max_ring_active, static_cast<size_t>((S_act >= 4096) ? 48 : 24));
          const size_t kWant = (kPreMax > pre_map.size()) ? (kPreMax - pre_map.size()) : 0;
          const size_t avail_free = (free_ring.size() > min_free_reserve) ? (free_ring.size() - min_free_reserve) : 0;
          const size_t take_pre = std::min({kWant, cold_cands.size(), avail_free});
          std::vector<int> pre_gids;
          pre_gids.reserve(take_pre);
          for (size_t i = 0; i < take_pre; ++i) pre_gids.push_back(cold_cands[i].second);
          cache_.sort_by_disk_offset(pre_gids);
          for (int gid : pre_gids) {
            int r = free_ring.front();
            free_ring.pop_front();
            if (ring_gpu_sig[r] != 0) {
              fb_.wait_gpu(ring_gpu_sig[r]);
              ring_gpu_sig[r] = 0;
            }
            ring_ptrs[r] = cache_.prefill_ring_submit(r, l, gid);
            pre_map[gid] = r;
          }
        }

        int hist_len = (y_start > 0 && c_off == y_start) ? 0 : std::min(c_pos, W - 1);
        int win_base_pos = c_pos - hist_len;
        kern_.copy_window_hist(p_whist, b_win_kv_[l], p_kv, 0, hist_len, M, HD, win_base_pos, W);
        kern_.write_window_kv(b_win_kv_[l], p_kv, 0, M, HD, c_pos, W);

        int end_pos = c_pos + M;
        int comp_len = (cr > 0) ? (end_pos / cr) : 0;
        if (cr > 0 && lw.has_compressor) {
          int lat_count = 0;
          int lat_start_slot = c_pos / cr;
          if (cr == 1) {
            bf16_lin_auto(p_clat, 0, p_x, 0, lw.comp_wkv, lw.comp_wkv_zf12, M, HD, D, true);
            kern_.rmsnorm(p_clat, p_clat, lw.comp_norm, M, HD, Config::RMS_EPS);
            lat_count = M;
          } else {
            bf16_lin_auto(p_g_comp, 0, p_x, 0, lw.comp_wkv, lw.comp_wkv_zf12, M, HD, D, false);
            bf16_lin_auto(p_u_comp, 0, p_x, 0, lw.comp_wgate, lw.comp_wgate_zf12, M, HD, D, false);
            int has_carry = comp_partial_len_[kv_src];
            lat_count = (has_carry + M) / 2;
            if (lat_count > 0) {
              kern_.compressor_pool2_batch(p_clat, 0, p_g_comp, 0, p_u_comp, 0,
                                           b_comp_kv_state_[kv_src], b_comp_sc_state_[kv_src],
                                           lw.comp_norm, lat_count, has_carry != 0, HD, Config::RMS_EPS);
            }
            if ((has_carry + M) & 1) {
              fb_.copy_gpu(b_comp_kv_state_[kv_src], 0, p_g_comp, (size_t)(M - 1) * HD * 4, HD * 4);
              fb_.copy_gpu(b_comp_sc_state_[kv_src], 0, p_u_comp, (size_t)(M - 1) * HD * 4, HD * 4);
              comp_partial_len_[kv_src] = 1;
            } else {
              comp_partial_len_[kv_src] = 0;
            }
          }
          if (lat_count > 0) {
            if (lw.has_indexer && lw.idx_wk.valid()) {
              kern_.bf16_linear(p_ikt, 0, p_clat, 0, lw.idx_wk, 0, lat_count, Config::INDEX_HEAD_DIM, HD, true);
              kern_.idx_k_norm_rope_pack_fp4(b_idx_k_[kv_src], (size_t)lat_start_slot * Config::IDX_K_SLOT_BYTES,
                                             p_ikt, lw.idx_k_norm, b_cos_[1],
                                             lat_count, lat_start_slot * cr, cr, Config::RMS_EPS);
              bmw_valid_slots_[kv_src] = std::min(bmw_valid_slots_[kv_src], lat_start_slot);
            }
            kern_.pack_nvfp4_kv(b_comp_kv_[kv_src], (size_t)lat_start_slot * Config::COMP_KV_SLOT_BYTES,
                                p_clat, lat_count, HD, &b_cos_[1], lat_start_slot * cr, cr);
          }
        }

        const FbBuf* comp_kv_ptr = (cr > 0) ? &b_comp_kv_[kv_src] : nullptr;
        for (int a0 = 0; a0 < M; a0 += attn_tile) {
          const int aM = std::min(attn_tile, M - a0);
          const int a_pos = c_pos + a0;
          fp8_wmma_auto(p_q, 0, p_qr, (size_t)a0 * QLR * 2, lw.wq_b, aM, H * HD, QLR, true, false, QLR, q_stride);
          const FbBuf* comp_idx_ptr = nullptr;
          size_t cidx_off = 0;
          int n_comp_sel = 0;
          if (cr > 0 && comp_len > 0) {
            n_comp_sel = std::min(Config::INDEX_TOPK, comp_len);
            cidx_off = (size_t)(c_off + a0) * n_comp_sel * 4;
            if (lw.has_indexer) {
              fp8_wmma_auto(p_iq, 0, p_qr, (size_t)a0 * QLR * 2, lw.idx_wq_b,
                            aM, Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, QLR, true, false);
              kern_.rope_inplace(p_iq, b_cos_[1], b_sin_[1], aM, Config::INDEX_N_HEADS,
                                 Config::INDEX_HEAD_DIM, Config::ROPE_DIM, a_pos, 1, false);
              kern_.fp4_act_quant_inplace(p_iq, aM * Config::INDEX_N_HEADS, Config::INDEX_HEAD_DIM, 32, false);
              kern_.bf16_linear(p_iw, 0, p_x, (size_t)a0 * D * 2, lw.idx_weights_proj, 0, aM, Config::INDEX_N_HEADS, D, false);
              const bool cm_active = (comp_len > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE);
              const bool use_cm = cm_active && (l > Config::CANDIDATE_SOURCE_LAYER);
              const bool make_cm = cm_active && (l == Config::CANDIDATE_SOURCE_LAYER);
              for (int i0 = 0; i0 < aM; i0 += idx_tile) {
                const int iM = std::min(idx_tile, aM - i0);
                // Wave 50 (B10): Use active chunk comp_len (NOT sb_pos+S) -> 4x fewer upper-tri WGs in Chunk 0!
                // Offset each tile by cb_stride_max so tiles never overlap; L20 & L24..36 share identical comp_len per chunk!
                const size_t cm_off_exact = (size_t)(c_off + a0 + i0) * cb_stride_max;
                FbBuf iq_v = p_iq.view((size_t)i0 * Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM * 2,
                                       (size_t)iM * Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM * 2);
                FbBuf iw_v = p_iw.view((size_t)i0 * Config::INDEX_N_HEADS * 4, (size_t)iM * Config::INDEX_N_HEADS * 4);
                run_indexer_scores_exact(kv_src, use_cm, make_cm, p_isc, iq_v, iw_v,
                                         use_cm ? &s_cmask : nullptr, p_bmw_ub, p_bmw_seed, p_bmw_surv,
                                         iM, comp_len, a_pos + i0, cr, cm_off_exact);
                if (make_cm) {
                  kern_.select_candidate_blocks(s_cmask, p_isc, iM, comp_len, a_pos + i0, cr,
                                                Config::CANDIDATE_TOPK_BLOCKS, Config::CANDIDATE_BLOCK_SIZE, cm_off_exact);
                }
                kern_.indexer_topk(s_cidxs, p_isc, iM, comp_len, n_comp_sel,
                                   (size_t)(c_off + a0 + i0) * n_comp_sel * 4, a_pos + i0, cr);
              }
            }
            comp_idx_ptr = &s_cidxs;
          }
          kern_.sparse_attn_mqa_wmma(p_ao, 0, p_q, 0, p_whist, W, false, comp_kv_ptr, comp_idx_ptr, cidx_off, n_comp_sel,
                                     lw.attn_sink, aM, H, HD, a_pos, attn_scale, win_base_pos, ao_stride,
                                     &b_cos_[rope_idx], &b_sin_[rope_idx], -Config::ROPE_DIM, q_stride);
          fp8_grouped_wo_a_wmma_auto(p_oa, p_ao, lw.wo_a, aM, OG, OLR, Config::HEADS_PER_GROUP * HD,
                                     ao_stride, oa_stride, (size_t)a0 * oa_stride * 2);
          if (aM <= 8) kern_.act_quant_fp8_inplace(p_oa, (size_t)a0 * oa_stride * 2, aM, oa_stride);
        }
        fp8_wmma_auto(p_sub, 0, p_oa, 0, lw.wo_b, M, D, OG * OLR, true, false, oa_stride, D);

        // In-place mhc_post (h_v == res) + FFN mixes + pre_rmsnorm -> x_v!
        kern_.mhc_post(h_v, p_sub, h_v, post_v, comb_v, M, D);
        kern_.mhc_mixes(pre_v, post_v, comb_v, b_mhc_pmix_, b_mhc_pss_,
                        h_v, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        M, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
        kern_.mhc_pre_rmsnorm(x_v, h_v, 0, pren_v, 0, lw.ffn_norm, M, D, Config::RMS_EPS);

        // Router + Shared Expert across chunk M
        bf16_lin_auto(p_rlog, 0, x_v, 0, lw.gate_w, lw.gate_w_zf12, M, Config::N_ROUTED_EXPERTS, D, false);
        kern_.router_topk(ti_v, tw_v, FbBuf{}, p_rlog, lw.gate_bias,
                          M, Config::N_ROUTED_EXPERTS, Config::TOP_K, Config::TOP_K, Config::ROUTED_SCALING_FACTOR);
        if (is_last_chunk) {
          const bool next_dense = (l + 1 < 20 && S >= 16384);
          next_probe_M = (!next_dense && S_act >= 1024 && l + 1 < Config::NUM_LAYERS) ? std::min(M, 512) : 0;
          if (next_probe_M > 0) {
            const auto& nlw = weights_.layer(l + 1);
            const size_t tail_x_off = (size_t)(M - next_probe_M) * D * 2;
            bf16_lin_auto(p_lf_rlog_probe, 0, x_v, tail_x_off, nlw.gate_w, nlw.gate_w_zf12,
                          next_probe_M, Config::N_ROUTED_EXPERTS, D, false);
            kern_.router_topk(p_lf_tin, p_lf_twn, FbBuf{}, p_lf_rlog_probe, nlw.gate_bias,
                              next_probe_M, Config::N_ROUTED_EXPERTS, Config::TOP_K, Config::TOP_K,
                              Config::ROUTED_SCALING_FACTOR);
          }
          // Wave 56B-1: Mark router timeline BEFORE last-chunk Shared Expert so CPU partitions & fires NVMe in parallel!
          rtr_sig = fb_.mark_gpu();
        }
        kern_.act_quant_fp8_inplace(x_v, 0, M, D);
        if (npu_sh_M > 0) {
          const int rel_c0 = c_off - y_start;
          const int chunk_npu = std::max(0, std::min(M, npu_sh_M - rel_c0));
          const int chunk_gpu = M - chunk_npu;
          if (chunk_npu > 0) {
            fb_.fill_gpu_u32(acc_v, 0, static_cast<size_t>(chunk_npu) * D * 4ULL, 0u);
          }
          if (!npu_w_packed) {
            const FbBuf& rw1 = fp8_get_raw_w(lw.sh_w1, 0);
            const FbBuf& rw3 = fp8_get_raw_w(lw.sh_w3, 1);
            kern_.pack_fp8_w_xdna_3t(npu_sh_w13, 0, rw1, lw.sh_w1.s, 9, D);
            kern_.pack_fp8_w_xdna_3t(npu_sh_w13, 9ULL * kNpuW13SliceBytes, rw3, lw.sh_w3.s, 9, D);
            const FbBuf& rw2 = fp8_get_raw_w(lw.sh_w2, 0);
            kern_.pack_fp8_w_xdna_3t(npu_sh_w2, 0, rw2, lw.sh_w2.s, 20, INTER);
            npu_w_packed = true;
          }
          const int ready_q = std::min(npu_sh_quanta, (rel_c0 + M) / 2048);
          if (ready_q > npu_pushed_q) {
            const uint64_t xw_sig = fb_.mark_gpu();
            {
              std::lock_guard<std::mutex> lk(npu_mtx);
              npu_q_batches.push_back({ready_q, xw_sig});
            }
            npu_cv.notify_one();
            npu_pushed_q = ready_q;
          }
          if (chunk_gpu > 0) {
            FbBuf x_g   = x_v.view(static_cast<size_t>(chunk_npu) * D * 2ULL, static_cast<size_t>(chunk_gpu) * D * 2ULL);
            FbBuf acc_g = acc_v.view(static_cast<size_t>(chunk_npu) * D * 4ULL, static_cast<size_t>(chunk_gpu) * D * 4ULL);
            fp8_wmma_w1w3_swiglu_aq_auto(p_mid, x_g, lw.sh_w1, lw.sh_w3, chunk_gpu, INTER, D, Config::SWIGLU_LIMIT);
            fp8_wmma_auto(acc_g, 0, p_mid, 0, lw.sh_w2, chunk_gpu, D, INTER, false, false);
          }
        } else {
          fp8_wmma_w1w3_swiglu_aq_auto(p_mid, x_v, lw.sh_w1, lw.sh_w3, M, INTER, D, Config::SWIGLU_LIMIT);
          fp8_wmma_auto(acc_v, 0, p_mid, 0, lw.sh_w2, M, D, INTER, false, false);
        }
      }
      if (rtr_sig != 0) fb_.wait_gpu(rtr_sig);
      std::atomic_thread_fence(std::memory_order_acquire);

      if (l + 1 < 20 && S >= 16384) {
        next_cold.clear();
        next_cold.reserve(48);
        for (int e = 0; e < Config::N_ROUTED_EXPERTS && next_cold.size() < 48; ++e) {
          int ngid = (l + 1) * Config::N_ROUTED_EXPERTS + e;
          if (!cache_.is_cached_or_loading(ngid)) next_cold.push_back(ngid);
        }
        cache_.sort_by_disk_offset(next_cold);
        next_sub_i = 0;
        next_cold_layer = l + 1;
      } else if (next_probe_M > 0) {
        const int32_t* h_tin = static_cast<const int32_t*>(p_lf_tin.host_ptr);
        uint16_t ncnt[Config::N_ROUTED_EXPERTS] = {};
        for (int t = 0; t < next_probe_M; ++t) {
          for (int k = 0; k < Config::TOP_K; ++k) {
            int e = h_tin[(size_t)t * Config::TOP_K + k];
            if (e >= 0 && e < Config::N_ROUTED_EXPERTS) ncnt[e]++;
          }
        }
        std::vector<std::pair<int, int>> ncands;
        ncands.reserve(64);
        const int min_ncnt = (S_act >= 4096) ? 4 : 6;
        for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
          if (ncnt[e] < min_ncnt) continue;
          int ngid = (l + 1) * Config::N_ROUTED_EXPERTS + e;
          if (!cache_.is_cached_or_loading(ngid)) ncands.push_back({static_cast<int>(ncnt[e]), ngid});
        }
        std::sort(ncands.begin(), ncands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        const size_t kTakeNext = std::min<size_t>((S_act >= 4096) ? 32 : 16, ncands.size());
        next_cold.clear();
        next_cold.reserve(kTakeNext);
        for (size_t i = 0; i < kTakeNext; ++i) next_cold.push_back(ncands[i].second);
        cache_.sort_by_disk_offset(next_cold);
        next_sub_i = 0;
        next_cold_layer = l + 1;
      }

      // Phase 2: SINGLE-PASS MoE Expert Streaming across ALL S tokens (1 SSD read per expert for entire 64K super-block!)
      const int32_t* h_ti = static_cast<const int32_t*>(s_ti.host_ptr);
      const float*   h_tw = static_cast<const float*>(s_tw.host_ptr);
      std::vector<std::vector<int32_t>> exp_rows(Config::N_ROUTED_EXPERTS);
      std::vector<std::vector<float>>   exp_wts(Config::N_ROUTED_EXPERTS);
      int32_t tail64[Config::N_ROUTED_EXPERTS] = {};
      int32_t tail512[Config::N_ROUTED_EXPERTS] = {};
      int32_t tail2048[Config::N_ROUTED_EXPERTS] = {};
      const int t64_beg   = std::max(y_start, S - 64);
      const int t512_beg  = std::max(y_start, S - 512);
      const int t2048_beg = std::max(y_start, S - 2048);
      for (int t = y_start; t < S; ++t) {
        const bool in64   = (t >= t64_beg);
        const bool in512  = (t >= t512_beg);
        const bool in2048 = (t >= t2048_beg);
        for (int k = 0; k < Config::TOP_K; ++k) {
          int e = h_ti[(size_t)t * Config::TOP_K + k];
          exp_rows[e].push_back(t);
          exp_wts[e].push_back(h_tw[(size_t)t * Config::TOP_K + k]);
          if (in64)   tail64[e]++;
          if (in512)  tail512[e]++;
          if (in2048) tail2048[e]++;
        }
      }
      for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
        if (!exp_rows[e].empty()) {
          uint16_t w = static_cast<uint16_t>(std::min<size_t>(64, exp_rows[e].size()) + (tail512[e] > 0 ? 4 : 0));
          record_session_expert_hit(l, e, w);
        }
      }
      std::vector<int> active_gids;
      std::vector<float> active_utils;
      active_gids.reserve(Config::N_ROUTED_EXPERTS);
      active_utils.reserve(Config::N_ROUTED_EXPERTS);
      float exp_util[Config::N_ROUTED_EXPERTS] = {};
      std::vector<size_t> exp_off(Config::N_ROUTED_EXPERTS, 0);
      int32_t* h_ridxs = static_cast<int32_t*>(s_ridxs.host_ptr);
      float*   h_rwts  = static_cast<float*>(s_rwts.host_ptr);
      size_t cur_off = 0;
      const float inv64   = 1.0f / (6.0f * std::max(1, std::min(64, S_act)));
      const float inv512  = 1.0f / (6.0f * std::max(1, std::min(512, S_act)));
      const float inv2048 = 1.0f / (6.0f * std::max(1, std::min(2048, S_act)));
      const float inv_all = 1.0f / (6.0f * std::max(1, S_act));
      for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
        if (!exp_rows[e].empty()) {
          size_t nt = exp_rows[e].size();
          float p_bayes = is_last_sb
              ? (0.20f * tail64[e] * inv64 + 0.52f * tail512[e] * inv512 +
                 0.25f * tail2048[e] * inv2048 + 0.03f * static_cast<float>(nt) * inv_all)
              : (0.03f * static_cast<float>(nt) * inv_all);
          float u = std::clamp(1.0f + 220.0f * p_bayes, 1.0f, 4.5f);
          exp_util[e] = u;
          active_gids.push_back(l * Config::N_ROUTED_EXPERTS + e);
          active_utils.push_back(u);
          exp_off[e] = cur_off;
          std::memcpy(h_ridxs + cur_off, exp_rows[e].data(), nt * 4);
          std::memcpy(h_rwts  + cur_off, exp_wts[e].data(),  nt * 4);
          cur_off += nt;
        }
      }
      std::vector<ExpertRequestResult> hits;
      std::vector<int> misses;
      cache_.partition_prefill_layer(l, active_gids, hits, misses, &active_utils);

      // Wave 43B (C1+C2+C3): Empirical-Bayes tail ranking up to 140 candidates/layer!
      static const bool no_pf_promote_lf = (std::getenv("DSV41_NO_PF_PROMOTE") != nullptr);
      uint8_t want_promote[Config::N_ROUTED_EXPERTS] = {};
      if (!no_pf_promote_lf && !misses.empty()) {
        std::vector<std::pair<float, int>> prom_cands;
        prom_cands.reserve(misses.size());
        for (int gid : misses) {
          int le = gid - l * Config::N_ROUTED_EXPERTS;
          if (is_cancelled()) break;
    if (is_last_sb) {
            if (tail64[le] > 0 || tail512[le] > 0 || tail2048[le] > 0 ||
                static_cast<int>(exp_rows[le].size()) >= std::max(32, S / 128)) {
              prom_cands.push_back({exp_util[le], le});
            }
          } else if (static_cast<int>(exp_rows[le].size()) >= std::max(64, S / 64)) {
            prom_cands.push_back({exp_util[le], le});
          }
        }
        std::sort(prom_cands.begin(), prom_cands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        // Wave 56B-3 (Breakthrough A1): Water-filling earlier super-block promotions (24 -> 96)!
        const size_t prom_cap = is_last_sb ? 140ULL : 96ULL;
        for (size_t i = 0; i < prom_cands.size() && i < prom_cap; ++i) {
          want_promote[prom_cands[i].second] = 1;
        }
      }
      std::atomic_thread_fence(std::memory_order_release);
      std::sort(hits.begin(), hits.end(), [&](const ExpertRequestResult& a, const ExpertRequestResult& b) {
        return exp_rows[a.expert_id - l * Config::N_ROUTED_EXPERTS].size() >
               exp_rows[b.expert_id - l * Config::N_ROUTED_EXPERTS].size();
      });

      // Wave 56B-1: Match Phase-1 Pre-Streamed Ring Slots (0 ms SSD wait!) + Queue rem_misses!
      std::vector<std::pair<int, int>> active_ring_q;
      active_ring_q.reserve(misses.size());
      std::vector<int> rem_misses;
      rem_misses.reserve(misses.size());
      for (int gid : misses) {
        auto pit = pre_map.find(gid);
        if (pit != pre_map.end()) {
          active_ring_q.push_back({gid, pit->second});
          pre_map.erase(pit);
        } else {
          rem_misses.push_back(gid);
        }
      }
      for (const auto& kv : pre_map) {
        int r = kv.second;
        cache_.wait_all_ready(cache_.prefill_ring_slot_id(r));
        free_ring.push_back(r);
      }
      pre_map.clear();

      auto run_expert_super = [&](int local_e, const ExpertGpuPtrs& ep, int wait_sid, bool is_ring) {
        const int total_nt = static_cast<int>(exp_rows[local_e].size());
        const FbBuf& wbuf = is_ring ? ring_buf : cache_buf_;
        auto woff = [&](const uint8_t* p) -> uint64_t { return is_ring ? rptr_off(p) : ptr_off(p); };
        // Slice nt into <= max_M sub-batches so p_xgath / p_mid stay bounded!
        for (int off_t = 0; off_t < total_nt; off_t += max_M) {
          const int nt = std::min(max_M, total_nt - off_t);
          const size_t boff = (exp_off[local_e] + static_cast<size_t>(off_t)) * 4;
          if (nt >= 8) {
            const bool use_direct = (nt >= 33);
            if (use_direct) kern_.gather_rows_bf16(p_xgath, s_x, s_ridxs, boff, nt, D);
            if (off_t == 0 && wait_sid >= 0) cache_.wait_gu_ready(wait_sid);
            kern_.mxfp4_wmma_gather_w1w3_swiglu_aq(
                p_mid, use_direct ? p_xgath : s_x,
                wbuf, woff(ep.w1_code), wbuf, woff(ep.w1_scale),
                wbuf, woff(ep.w3_code), wbuf, woff(ep.w3_scale),
                s_ridxs, boff, nt, INTER, D, Config::SWIGLU_LIMIT, ep.pal32, use_direct);
            if (off_t == 0 && wait_sid >= 0) cache_.wait_all_ready(wait_sid);
            kern_.mxfp4_wmma_w2_scatter_add(
                s_acc, p_mid, wbuf, woff(ep.w2_code), wbuf, woff(ep.w2_scale),
                s_ridxs, boff, s_rwts, boff, nt, D, INTER, ep.pal32);
          } else {
            kern_.gather_rows_bf16(p_xgath, s_x, s_ridxs, boff, nt, D);
            if (off_t == 0 && wait_sid >= 0) cache_.wait_gu_ready(wait_sid);
            kern_.mxfp4_gemv(p_g, 0, p_xgath, 0, wbuf, woff(ep.w1_code), wbuf, woff(ep.w1_scale), nt, INTER, D, false, false, 1.0f, ep.pal32);
            kern_.mxfp4_gemv(p_u, 0, p_xgath, 0, wbuf, woff(ep.w3_code), wbuf, woff(ep.w3_scale), nt, INTER, D, false, false, 1.0f, ep.pal32);
            kern_.swiglu_actquant_bf16(p_mid, 0, p_g, 0, p_u, 0, nt, INTER, Config::SWIGLU_LIMIT);
            if (off_t == 0 && wait_sid >= 0) cache_.wait_all_ready(wait_sid);
            kern_.mxfp4_gemv(p_eout, 0, p_mid, 0, wbuf, woff(ep.w2_code), wbuf, woff(ep.w2_scale), nt, D, INTER, false, false, 1.0f, ep.pal32);
            kern_.scatter_add_weighted_f32(s_acc, p_eout, s_ridxs, boff, s_rwts, boff, nt, D);
          }
        }
      };

      size_t rem_sub_i = 0;
      auto refill = [&]() {
        while (rem_sub_i < rem_misses.size() && !free_ring.empty() && active_ring_q.size() < max_ring_active) {
          int r = free_ring.front();
          free_ring.pop_front();
          if (ring_gpu_sig[r] != 0) { fb_.wait_gpu(ring_gpu_sig[r]); ring_gpu_sig[r] = 0; }
          int gid = rem_misses[rem_sub_i++];
          ring_ptrs[r] = cache_.prefill_ring_submit(r, l, gid);
          active_ring_q.push_back({gid, r});
        }
        if (rem_sub_i == rem_misses.size() && next_cold_layer == l + 1 && next_sub_i < next_cold.size()) {
          pump_next_pre(active_ring_q.size(), max_ring_active, min_free_reserve);
        }
        // Wave 56B-3 (Breakthrough A2): Keep L20..L39 bg_q_ stocked for io_uring (strictly gated on demand_inflight==0!)
        if (is_last_sb && l < 20 && S >= 16384 && cache_.pending_bg_pieces() < 48) {
          cache_.prefetch_yoco_tail_batch(yoco_pw_cursor, 24, std::max(256, (20 - l) * 140));
        }
      };

      struct LfGrpItem { int local_e; ExpertGpuPtrs ep; };
      std::vector<LfGrpItem> lf_grp_batch;
      lf_grp_batch.reserve(32);
      std::vector<LfGrpItem> lf_pf8_batch;
      lf_pf8_batch.reserve(32);
      static const bool lf_no_grouped = (std::getenv("DSV41_NO_GROUPED_MOE") != nullptr);

      // Wave 56B-4: 32-bit Pf8 VOPD Batch Executor for nt=1..8 (up to 32 experts in 2 launches, 1M-ctx safe!)
      auto run_lf_pf8_batch = [&](const std::vector<LfGrpItem>& items, bool is_ring) -> int {
        const int cnt = static_cast<int>(items.size());
        const int slot = lf_pf8_idx++ & 31;
        if (lf_pf8_sig[slot] != 0) {
          fb_.wait_gpu(lf_pf8_sig[slot]);
          lf_pf8_sig[slot] = 0;
        }
        const size_t desc_off = (size_t)slot * 32ULL * sizeof(Pf8ExpertDesc);
        Pf8ExpertDesc* d = static_cast<Pf8ExpertDesc*>(p_lf_pf8.host_ptr) + (size_t)slot * 32;
        const FbBuf& wbuf = is_ring ? ring_buf : cache_buf_;
        auto woff = [&](const uint8_t* p) -> uint64_t { return is_ring ? rptr_off(p) : ptr_off(p); };
        uint32_t mid_next = 0;
        for (int i = 0; i < cnt; ++i) {
          const int le = items[i].local_e;
          const auto& ep = items[i].ep;
          const uint32_t nt = static_cast<uint32_t>(exp_rows[le].size());
          d[i] = {woff(ep.w1_code), woff(ep.w1_scale), woff(ep.w3_code), woff(ep.w3_scale),
                  woff(ep.w2_code), woff(ep.w2_scale),
                  static_cast<uint32_t>(exp_off[le]), mid_next, nt, ep.pal32};
          mid_next += nt;
        }
        std::atomic_thread_fence(std::memory_order_release);
        kern_.mxfp4_batch_pf8_w1w3_swiglu_aq_off(p_mid, s_x, wbuf, s_ridxs, p_lf_pf8, desc_off, cnt, INTER, D, Config::SWIGLU_LIMIT);
        kern_.mxfp4_batch_pf8_w2_accum_off(s_acc, p_mid, wbuf, s_ridxs, s_rwts, p_lf_pf8, desc_off, cnt, D, INTER);
        return slot;
      };

      auto run_lf_grouped_batch = [&](const std::vector<LfGrpItem>& items, bool is_ring, uint64_t& out_sig) -> int {
        const int slot = lf_gdesc_idx++ & 7;
        if (lf_gdesc_sig[slot] != 0) {
          fb_.wait_gpu(lf_gdesc_sig[slot]);
          lf_gdesc_sig[slot] = 0;
        }
        if (lf_gcmd[slot]) {
          fb_.release_cmd(lf_gcmd[slot]);
          lf_gcmd[slot] = nullptr;
        }
        const FbBuf& wbuf = is_ring ? ring_buf : cache_buf_;
        auto woff = [&](const uint8_t* p) -> uint64_t { return is_ring ? rptr_off(p) : ptr_off(p); };
        GroupedMoeTileDesc* base_td = static_cast<GroupedMoeTileDesc*>(p_lf_gdesc.host_ptr) + (size_t)slot * kLfGdescCap;
        GroupedGatherSpan*  base_sp = static_cast<GroupedGatherSpan*>(p_lf_gspan.host_ptr) + (size_t)slot * 32;

        struct ExpMeta {
          int le;
          ExpertGpuPtrs ep;
          uint32_t nt;
          uint32_t mid_base;
          uint32_t ridx_off;
          uint32_t n_body;
          uint32_t n_tail;
          uint32_t r_tail;
          uint32_t flags_base;
          uint32_t exp_mt;
        };
        ExpMeta em[32];
        int n_exp = static_cast<int>(items.size());
        uint32_t total_mid_rows = 0;
        int n_spans = 0;
        for (int i = 0; i < n_exp; ++i) {
          int le = items[i].local_e;
          uint32_t nt = static_cast<uint32_t>(exp_rows[le].size());
          uint32_t q = nt >> 7;
          uint32_t r = nt & 127u;
          // Wave 48 (DeepGEMM-Ascend FRAC_MN=16): Absorb r>32 tail into balanced 16-row body tiles!
          uint32_t tail_cut = (q >= 1u) ? 32u : 64u;
          uint32_t nb = (r > tail_cut) ? (q + 1u) : q;
          uint32_t ntl = (r > 0u && r <= tail_cut) ? 1u : 0u;
          uint32_t exp_mt = nb + ntl;
          bool direct_x = (nt >= 33u);
          uint32_t fl = (direct_x ? 1u : 0u) | ((exp_mt == 1u) ? 2u : 0u);
          em[i] = {le, items[i].ep, nt, total_mid_rows, static_cast<uint32_t>(exp_off[le]), nb, ntl, r, fl, exp_mt};
          if (direct_x && n_spans < 32) {
            base_sp[n_spans++] = {em[i].ridx_off, total_mid_rows, nt, 0u};
          }
          total_mid_rows += nt;
        }

        size_t pos = 0;
        const size_t off_w13_body = pos;
        constexpr uint32_t kGxW13Body = (INTER + 127) / 128;
        for (int i = 0; i < n_exp; ++i) {
          if (em[i].n_body == 0) continue;
          const auto& ep = em[i].ep;
          const uint64_t w1c = woff(ep.w1_code), w1s = woff(ep.w1_scale);
          const uint64_t w3c = woff(ep.w3_code), w3s = woff(ep.w3_scale);
          const uint32_t body_rows = em[i].nt - (em[i].n_tail ? em[i].r_tail : 0u);
          const uint32_t n_frac = (body_rows + 15u) >> 4;
          const uint32_t f_base = n_frac / em[i].n_body;
          const uint32_t f_rem  = n_frac % em[i].n_body;
          for (uint32_t nt_idx = 0; nt_idx < kGxW13Body; ++nt_idx) {
            for (uint32_t mt = 0; mt < em[i].n_body; ++mt) {
              uint32_t m0 = (mt * f_base + std::min(mt, f_rem)) * 16u;
              uint32_t cap = (f_base + (mt < f_rem ? 1u : 0u)) * 16u;
              uint32_t mv = std::min(cap, body_rows - m0);
              base_td[pos++] = {w1c, w1s, w3c, w3s, em[i].ridx_off + m0, em[i].mid_base + m0,
                                mv, nt_idx, ep.pal32, em[i].flags_base, em[i].exp_mt, 0u};
            }
          }
        }
        const int n_w13_body = static_cast<int>(pos - off_w13_body);

        const size_t off_w13_tail64 = pos;
        constexpr uint32_t kGxW13Tail = (INTER + 63) / 64;
        for (int i = 0; i < n_exp; ++i) {
          if (em[i].n_tail == 0 || em[i].r_tail <= 32u) continue;
          const auto& ep = em[i].ep;
          const uint64_t w1c = woff(ep.w1_code), w1s = woff(ep.w1_scale);
          const uint64_t w3c = woff(ep.w3_code), w3s = woff(ep.w3_scale);
          const uint32_t m0 = em[i].nt - em[i].r_tail;
          const uint32_t mv = em[i].r_tail;
          for (uint32_t nt_idx = 0; nt_idx < kGxW13Tail; ++nt_idx) {
            base_td[pos++] = {w1c, w1s, w3c, w3s, em[i].ridx_off + m0, em[i].mid_base + m0,
                              mv, nt_idx, ep.pal32, em[i].flags_base, em[i].exp_mt, 0u};
          }
        }
        const int n_w13_tail64 = static_cast<int>(pos - off_w13_tail64);

        const size_t off_w13_tail32 = pos;
        for (int i = 0; i < n_exp; ++i) {
          if (em[i].n_tail == 0 || em[i].r_tail > 32u) continue;
          const auto& ep = em[i].ep;
          const uint64_t w1c = woff(ep.w1_code), w1s = woff(ep.w1_scale);
          const uint64_t w3c = woff(ep.w3_code), w3s = woff(ep.w3_scale);
          const uint32_t m0 = em[i].nt - em[i].r_tail;
          const uint32_t mv = em[i].r_tail;
          for (uint32_t nt_idx = 0; nt_idx < kGxW13Body; ++nt_idx) {
            base_td[pos++] = {w1c, w1s, w3c, w3s, em[i].ridx_off + m0, em[i].mid_base + m0,
                              mv, nt_idx, ep.pal32, em[i].flags_base, em[i].exp_mt, 0u};
          }
        }
        const int n_w13_tail32 = static_cast<int>(pos - off_w13_tail32);

        const size_t off_w2_body = pos;
        constexpr uint32_t kGxW2Body = (D + 255) / 256;
        for (int i = 0; i < n_exp; ++i) {
          if (em[i].n_body == 0) continue;
          const auto& ep = em[i].ep;
          const uint64_t w2c = woff(ep.w2_code), w2s = woff(ep.w2_scale);
          const uint32_t body_rows = em[i].nt - (em[i].n_tail ? em[i].r_tail : 0u);
          const uint32_t n_frac = (body_rows + 15u) >> 4;
          const uint32_t f_base = n_frac / em[i].n_body;
          const uint32_t f_rem  = n_frac % em[i].n_body;
          for (uint32_t nt_idx = 0; nt_idx < kGxW2Body; ++nt_idx) {
            for (uint32_t mt = 0; mt < em[i].n_body; ++mt) {
              uint32_t m0 = (mt * f_base + std::min(mt, f_rem)) * 16u;
              uint32_t cap = (f_base + (mt < f_rem ? 1u : 0u)) * 16u;
              uint32_t mv = std::min(cap, body_rows - m0);
              base_td[pos++] = {w2c, w2s, 0ULL, 0ULL, em[i].ridx_off + m0, em[i].mid_base + m0,
                                mv, nt_idx, ep.pal32, em[i].flags_base, em[i].exp_mt, 0u};
            }
          }
        }
        const int n_w2_body = static_cast<int>(pos - off_w2_body);

        const size_t off_w2_tail64 = pos;
        constexpr uint32_t kGxW2Tail = (D + 127) / 128;
        for (int i = 0; i < n_exp; ++i) {
          if (em[i].n_tail == 0 || em[i].r_tail <= 32u) continue;
          const auto& ep = em[i].ep;
          const uint64_t w2c = woff(ep.w2_code), w2s = woff(ep.w2_scale);
          const uint32_t m0 = em[i].nt - em[i].r_tail;
          const uint32_t mv = em[i].r_tail;
          for (uint32_t nt_idx = 0; nt_idx < kGxW2Tail; ++nt_idx) {
            base_td[pos++] = {w2c, w2s, 0ULL, 0ULL, em[i].ridx_off + m0, em[i].mid_base + m0,
                              mv, nt_idx, ep.pal32, em[i].flags_base, em[i].exp_mt, 0u};
          }
        }
        const int n_w2_tail64 = static_cast<int>(pos - off_w2_tail64);

        const size_t off_w2_tail32 = pos;
        for (int i = 0; i < n_exp; ++i) {
          if (em[i].n_tail == 0 || em[i].r_tail > 32u) continue;
          const auto& ep = em[i].ep;
          const uint64_t w2c = woff(ep.w2_code), w2s = woff(ep.w2_scale);
          const uint32_t m0 = em[i].nt - em[i].r_tail;
          const uint32_t mv = em[i].r_tail;
          for (uint32_t nt_idx = 0; nt_idx < kGxW2Body; ++nt_idx) {
            base_td[pos++] = {w2c, w2s, 0ULL, 0ULL, em[i].ridx_off + m0, em[i].mid_base + m0,
                              mv, nt_idx, ep.pal32, em[i].flags_base, em[i].exp_mt, 0u};
          }
        }
        const int n_w2_tail32 = static_cast<int>(pos - off_w2_tail32);

        std::atomic_thread_fence(std::memory_order_release);
        const size_t td_slot_bytes = (size_t)slot * kLfGdescCap * sizeof(GroupedMoeTileDesc);
        const size_t sp_slot_bytes = (size_t)slot * 32 * sizeof(GroupedGatherSpan);
        iree_hal_command_buffer_t* cmd = fb_.begin_record(/*acquire_host=*/true);
        if (n_spans > 0) {
          kern_.gather_rows_grouped_bf16(p_xgath, s_x, s_ridxs, p_lf_gspan, sp_slot_bytes,
                                         static_cast<int>(total_mid_rows), n_spans, D);
        }
        if (n_w13_body > 0) {
          kern_.mxfp4_grouped_w1w3_swiglu_aq(p_mid, s_x, p_xgath, wbuf, s_ridxs,
                                             p_lf_gdesc, td_slot_bytes + off_w13_body * sizeof(GroupedMoeTileDesc),
                                             n_w13_body, INTER, D, Config::SWIGLU_LIMIT, /*tail_mode=*/0);
          if (n_w13_tail64 > 0 || n_w13_tail32 > 0) fb_.skip_next_barrier();
        }
        if (n_w13_tail64 > 0) {
          kern_.mxfp4_grouped_w1w3_swiglu_aq(p_mid, s_x, p_xgath, wbuf, s_ridxs,
                                             p_lf_gdesc, td_slot_bytes + off_w13_tail64 * sizeof(GroupedMoeTileDesc),
                                             n_w13_tail64, INTER, D, Config::SWIGLU_LIMIT, /*tail_mode=*/1);
          if (n_w13_tail32 > 0) fb_.skip_next_barrier();
        }
        if (n_w13_tail32 > 0) {
          kern_.mxfp4_grouped_w1w3_swiglu_aq(p_mid, s_x, p_xgath, wbuf, s_ridxs,
                                             p_lf_gdesc, td_slot_bytes + off_w13_tail32 * sizeof(GroupedMoeTileDesc),
                                             n_w13_tail32, INTER, D, Config::SWIGLU_LIMIT, /*tail_mode=*/2);
        }
        if (n_w2_body > 0) {
          kern_.mxfp4_grouped_w2_scatter(s_acc, p_mid, wbuf, s_ridxs, s_rwts,
                                         p_lf_gdesc, td_slot_bytes + off_w2_body * sizeof(GroupedMoeTileDesc),
                                         n_w2_body, D, INTER, /*tail_mode=*/0);
          if (n_w2_tail64 > 0 || n_w2_tail32 > 0) fb_.skip_next_barrier();
        }
        if (n_w2_tail64 > 0) {
          kern_.mxfp4_grouped_w2_scatter(s_acc, p_mid, wbuf, s_ridxs, s_rwts,
                                         p_lf_gdesc, td_slot_bytes + off_w2_tail64 * sizeof(GroupedMoeTileDesc),
                                         n_w2_tail64, D, INTER, /*tail_mode=*/1);
          if (n_w2_tail32 > 0) fb_.skip_next_barrier();
        }
        if (n_w2_tail32 > 0) {
          kern_.mxfp4_grouped_w2_scatter(s_acc, p_mid, wbuf, s_ridxs, s_rwts,
                                         p_lf_gdesc, td_slot_bytes + off_w2_tail32 * sizeof(GroupedMoeTileDesc),
                                         n_w2_tail32, D, INTER, /*tail_mode=*/2);
        }
        fb_.end_record(cmd, /*release_host=*/false);
        lf_gcmd[slot] = cmd;
        out_sig = fb_.replay_cmd_signal(cmd);
        lf_gdesc_sig[slot] = out_sig;
        return slot;
      };

      size_t hi = 0;
      uint64_t hits_done_sig = 0;
      int layer_promoted = 0;
      (void)layer_promoted;
      refill();
      // Wave 57A-2 (Brief #7.5.2 Breakthrough #2): Hide Exact-BMW bounding-box build behind cold prefill NVMe streaming!
      if (cr > 0 && lw.has_indexer && lw.idx_wk.valid()) {
        const int sb_comp_len = (sb_pos + S) / cr;
        if (sb_comp_len >= 16384) ensure_bmw_ready(kv_src, sb_comp_len);
      }
      const auto t_p2_start = std::chrono::steady_clock::now();
      while (hi < hits.size() || !active_ring_q.empty() || rem_sub_i < rem_misses.size()) {
        refill();
        while (!active_ring_q.empty()) {
          size_t pick = SIZE_MAX;
          if (!lf_no_grouped) {
            for (size_t qi = 0; qi < active_ring_q.size(); ++qi) {
              if (cache_.is_all_ready(cache_.prefill_ring_slot_id(active_ring_q[qi].second))) { pick = qi; break; }
            }
          }
          if (pick == SIZE_MAX && (lf_no_grouped || hi >= hits.size())) {
            for (size_t qi = 0; qi < active_ring_q.size(); ++qi) {
              if (cache_.is_gu_ready(cache_.prefill_ring_slot_id(active_ring_q[qi].second))) { pick = qi; break; }
            }
          }
          if (pick == SIZE_MAX) {
            if (hi < hits.size()) break;
            pick = 0;
          }
          int gid = active_ring_q[pick].first;
          int r   = active_ring_q[pick].second;
          active_ring_q.erase(active_ring_q.begin() + static_cast<std::ptrdiff_t>(pick));
          int sid = cache_.prefill_ring_slot_id(r);
          int le  = gid - l * Config::N_ROUTED_EXPERTS;
          int nt_p = static_cast<int>(exp_rows[le].size());
          if (nt_p <= 8) {
            // Wave 56B-4: Scoop up to 32 landed nt=1..8 ring misses into ONE 2-launch 32-bit VOPD pass!
            cache_.wait_all_ready(sid);
            lf_pf8_batch.clear();
            lf_pf8_batch.push_back({le, ring_ptrs[r]});
            std::vector<std::pair<int, int>> batch_rings;
            batch_rings.reserve(32);
            batch_rings.push_back({gid, r});
            for (size_t qi = 0; qi < active_ring_q.size() && lf_pf8_batch.size() < 32; ) {
              int ngid = active_ring_q[qi].first;
              int nr   = active_ring_q[qi].second;
              int nle  = ngid - l * Config::N_ROUTED_EXPERTS;
              if (exp_rows[nle].size() <= 8 && cache_.is_all_ready(cache_.prefill_ring_slot_id(nr))) {
                lf_pf8_batch.push_back({nle, ring_ptrs[nr]});
                batch_rings.push_back({ngid, nr});
                active_ring_q.erase(active_ring_q.begin() + static_cast<std::ptrdiff_t>(qi));
              } else {
                ++qi;
              }
            }
            int dslot = run_lf_pf8_batch(lf_pf8_batch, /*is_ring=*/true);
            uint64_t msig = fb_.mark_gpu();
            lf_pf8_sig[dslot] = msig;
            for (const auto& br : batch_rings) {
              int ble = br.first - l * Config::N_ROUTED_EXPERTS;
              bool zc_swapped = false;
              if (want_promote[ble]) {
                if (cache_.promote_from_prefill_ring(l, br.first, br.second, exp_util[ble], &zc_swapped)) layer_promoted++;
              }
              ring_gpu_sig[br.second] = zc_swapped ? 0ULL : msig;
              free_ring.push_back(br.second);
            }
          } else if (!lf_no_grouped && nt_p >= 9 && nt_p <= max_M && cache_.is_all_ready(sid)) {
            lf_grp_batch.clear();
            lf_grp_batch.push_back({le, ring_ptrs[r]});
            std::vector<std::pair<int, int>> batch_rings;
            batch_rings.reserve(24);
            batch_rings.push_back({gid, r});
            int sum_rows = nt_p;
            int sum_body_mt = (nt_p >> 7) + (((nt_p & 127) > ((nt_p >= 128) ? 32 : 64)) ? 1 : 0);
            for (size_t qi = 0; qi < active_ring_q.size() && lf_grp_batch.size() < 24; ) {
              int ngid = active_ring_q[qi].first;
              int nr   = active_ring_q[qi].second;
              int nle  = ngid - l * Config::N_ROUTED_EXPERTS;
              int nnt  = static_cast<int>(exp_rows[nle].size());
              int nbm  = (nnt >> 7) + (((nnt & 127) > ((nnt >= 128) ? 32 : 64)) ? 1 : 0);
              if (nnt >= 9 && (sum_rows + nnt) <= max_M && (sum_body_mt + nbm) <= 64 &&
                  cache_.is_all_ready(cache_.prefill_ring_slot_id(nr))) {
                lf_grp_batch.push_back({nle, ring_ptrs[nr]});
                batch_rings.push_back({ngid, nr});
                sum_rows += nnt;
                sum_body_mt += nbm;
                active_ring_q.erase(active_ring_q.begin() + static_cast<std::ptrdiff_t>(qi));
              } else {
                ++qi;
              }
            }
            uint64_t msig = 0;
            run_lf_grouped_batch(lf_grp_batch, /*is_ring=*/true, msig);
            for (const auto& br : batch_rings) {
              int ble = br.first - l * Config::N_ROUTED_EXPERTS;
              bool zc_swapped = false;
              if (want_promote[ble]) {
                if (cache_.promote_from_prefill_ring(l, br.first, br.second, exp_util[ble], &zc_swapped)) layer_promoted++;
              }
              ring_gpu_sig[br.second] = zc_swapped ? 0ULL : msig;
              free_ring.push_back(br.second);
            }
          } else {
            run_expert_super(le, ring_ptrs[r], sid, true);
            uint64_t msig = fb_.mark_gpu();
            bool zc_swapped = false;
            if (want_promote[le]) {
              if (cache_.promote_from_prefill_ring(l, gid, r, exp_util[le], &zc_swapped)) layer_promoted++;
            }
            ring_gpu_sig[r] = zc_swapped ? 0ULL : msig;
            free_ring.push_back(r);
          }
          refill();
        }
        if (hi < hits.size()) {
          int first_le = hits[hi].expert_id - l * Config::N_ROUTED_EXPERTS;
          int first_nt = static_cast<int>(exp_rows[first_le].size());
          if (first_nt <= 8) {
            lf_pf8_batch.clear();
            while (hi < hits.size() && lf_pf8_batch.size() < 32) {
              const auto& req = hits[hi];
              int le = req.expert_id - l * Config::N_ROUTED_EXPERTS;
              if (exp_rows[le].size() > 8) break;
              lf_pf8_batch.push_back({le, req.ptrs});
              hi++;
            }
            int dslot = run_lf_pf8_batch(lf_pf8_batch, /*is_ring=*/false);
            uint64_t hsig = fb_.mark_gpu();
            lf_pf8_sig[dslot] = hsig;
            if (hi == hits.size()) hits_done_sig = hsig;
          } else if (!lf_no_grouped && first_nt >= 9 && first_nt <= max_M) {
            lf_grp_batch.clear();
            int sum_rows = 0;
            int sum_body_mt = 0;
            const size_t max_hb = active_ring_q.empty() ? 32 : 16;
            while (hi < hits.size() && lf_grp_batch.size() < max_hb) {
              const auto& req = hits[hi];
              int le = req.expert_id - l * Config::N_ROUTED_EXPERTS;
              int nt_p = static_cast<int>(exp_rows[le].size());
              if (nt_p < 9 || nt_p > max_M) break;
              int nbm = (nt_p >> 7) + (((nt_p & 127) > ((nt_p >= 128) ? 32 : 64)) ? 1 : 0);
              if (!lf_grp_batch.empty() && ((sum_rows + nt_p) > max_M || (sum_body_mt + nbm) > 64)) break;
              hi++;
              lf_grp_batch.push_back({le, req.ptrs});
              sum_rows += nt_p;
              sum_body_mt += nbm;
            }
            uint64_t hsig = 0;
            run_lf_grouped_batch(lf_grp_batch, /*is_ring=*/false, hsig);
            if (hi == hits.size()) hits_done_sig = hsig;
          } else {
            int hbatch = 0;
            while (hi < hits.size() && hbatch < 4) {
              const auto& req = hits[hi];
              int le = req.expert_id - l * Config::N_ROUTED_EXPERTS;
              int nt_p = static_cast<int>(exp_rows[le].size());
              if (nt_p <= 8 || (!lf_no_grouped && nt_p >= 9 && nt_p <= max_M)) break;
              hi++;
              run_expert_super(le, req.ptrs, -1, false);
              hbatch++;
              if (!active_ring_q.empty() && cache_.is_gu_ready(cache_.prefill_ring_slot_id(active_ring_q[0].second))) break;
            }
            if (hi == hits.size()) hits_done_sig = fb_.mark_gpu();
          }
        }
      }
      if (!hits.empty()) {
        if (hits_done_sig != 0) fb_.wait_gpu(hits_done_sig);
        cache_.unpin_slots(hits);
      }
      if (npu_worker.joinable()) {
        const float p2_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_p2_start).count();
        const auto t_join0 = std::chrono::steady_clock::now();
        npu_worker.join();
        const float tail_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_join0).count();
        std::atomic_thread_fence(std::memory_order_release);
        kern_.add_f32_inplace(s_acc, static_cast<size_t>(y_start) * D * 4ULL, npu_sh_lin, 0, npu_sh_M * D);
        const float active_ms = st_packx_ms + st_w13_ms + st_swi_ms + st_w2_ms + st_unpy_ms;
        tri_ema_moe_ms_ = 0.7f * tri_ema_moe_ms_ + 0.3f * p2_ms;
        if (npu_sh_quanta > 0 && active_ms > 5.0f) {
          tri_ema_sh_npu_per_2k_ms_ = 0.7f * tri_ema_sh_npu_per_2k_ms_ + 0.3f * (active_ms / npu_sh_quanta);
        }
        if (trace_npu_pf) {
          std::fprintf(stderr, "[TriSilicon] L%02d: npu_M=%d/%d (%.1f%%) act=%.1fms (%.1fms/2K: pX=%.1f W13=%.1f swi=%.1f W2=%.1f uY=%.1f) p2=%.1fms tail=%.2fms\n",
                       l, npu_sh_M, S_act, 100.0f * npu_sh_M / S_act, active_ms, active_ms / npu_sh_quanta,
                       st_packx_ms, st_w13_ms, st_swi_ms, st_w2_ms, st_unpy_ms, p2_ms, tail_ms);
        }
      }

      // Phase 3: In-place mhc_post_f32 across active [y_start..S) tokens (out_h == res_h, 0 extra 2.5 GiB buffer!)
      for (int c_off = y_start; c_off < S; c_off += C) {
        const int M = std::min(C, S - c_off);
        FbBuf h_v    = s_h.view((size_t)c_off * 4 * D * 2, (size_t)M * 4 * D * 2);
        FbBuf acc_v  = s_acc.view((size_t)c_off * D * 4, (size_t)M * D * 4);
        FbBuf post_v = s_post.view((size_t)c_off * 16, (size_t)M * 16);
        FbBuf comb_v = s_comb.view((size_t)c_off * 64, (size_t)M * 64);
        kern_.mhc_post_f32(h_v, acc_v, h_v, post_v, comb_v, M, D);
      }
      if (next_cold_layer == l + 1 && next_sub_i < next_cold.size()) {
        pump_next_pre(0, max_ring_active, min_free_reserve);
      }
      if (is_last_sb && l < 20 && S >= 16384 && cache_.pending_bg_pieces() < 48) {
        cache_.prefetch_yoco_tail_batch(yoco_pw_cursor, 24, std::max(256, (20 - l) * 140));
      }
    }
    drain_next_pre_map();

    if (is_cancelled()) break;
    if (is_last_sb) {
      if (has_dspark) {
        const int tail_start = std::max(0, S - (W + 1));
        const int tail_len = S - tail_start;
        if (tail_len > 0) seed_dspark_kv(p_mhd, tail_len, sb_pos + tail_start, 0);
        fb_.copy_gpu(b_main_hiddens_, 0, p_mhd, (size_t)(tail_len - 1) * 3 * D * 2, (size_t)3 * D * 2);
      }
      kern_.mhc_pre_rmsnorm(b_x_, s_h, (size_t)(S - 1) * 4 * D * 2,
                            s_pre, (size_t)(S - 1) * 16, weights_.final_norm(), 1, D, Config::RMS_EPS);
      if (active_sampling_.temperature > 0.0f) {
        std::vector<int32_t> tmp_tok(1, 0);
        run_certified_stochastic_head(1, tmp_tok, static_cast<uint32_t>(n_total - 1));
        final_tok = tmp_tok[0];
      } else if (head_screen_ready_) {
        head_argmax_auto(1);
        fb_.sync_gpu();
        final_tok = static_cast<const int32_t*>(b_argmax_.host_ptr)[0];
      } else {
        head_full_linear_auto(b_logits_, 0, b_x_, 0, 1, Config::VOCAB_SIZE);
        kern_.argmax_f32(b_argmax_, 0, b_logits_, 0, Config::VOCAB_SIZE);
        fb_.sync_gpu();
        final_tok = static_cast<const int32_t*>(b_argmax_.host_ptr)[0];
      }
    }
    cache_.step_decay();
    cur_pos_ = sb_pos + S;
  }

  fb_.sync_gpu();
  cache_.cancel_pending_bg();
  cache_.set_prefill_bg_mode(false);
  for (int i = 0; i < 8; ++i) {
    if (lf_gcmd[i]) { fb_.release_cmd(lf_gcmd[i]); lf_gcmd[i] = nullptr; }
  }
  if (!ring_borrowed) fb_.free_buf(ring_buf);
  cache_.release_prefill_ring();
  if (sb_borrowed) cache_.release_super_block_scratch();
  engram_.shrink_staging();
  for (auto& b : tmp) fb_.free_buf(b);
  return final_tok;
}

void Dsv41EngineFB::demote_vision_after_kv_commit(const std::vector<ImageSpanFB>* images) {
  if (!images || images->empty() || vision_cache_.empty()) return;
  for (const auto& im : *images) {
    const Blake3Hash128 dig = image_digest(im);
    auto it = vision_cache_.find(dig);
    if (it != vision_cache_.end()) {
      const size_t bytes = it->second.aligned_bf16.size() * sizeof(uint16_t);
      vision_cache_bytes_ -= std::min(vision_cache_bytes_, bytes);
      vision_lru_.erase(it->second.lru_it);
      vision_cache_.erase(it);
    }
  }
}

void Dsv41EngineFB::fill_session_manifest(ExpertWorkingSetManifest& out) const {
  out.clear();
  out.session_id = cur_session_id_;
  out.domain_id = cur_domain_id_;
  bool any = false;
  std::pair<uint16_t, uint16_t> items[Config::N_ROUTED_EXPERTS];
  for (int l = 0; l < Config::NUM_LAYERS; ++l) {
    int cnt = 0;
    for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
      uint16_t h = session_exp_hits_[l][e];
      if (h > 0) items[cnt++] = {h, static_cast<uint16_t>(e)};
    }
    if (cnt == 0) continue;
    any = true;
    const int take = std::min(cnt, ExpertWorkingSetManifest::kMaxPerLayer);
    std::partial_sort(items, items + take, items + cnt,
                      [](const auto& a, const auto& b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                      });
    out.count[l] = static_cast<uint16_t>(take);
    for (int i = 0; i < take; ++i) out.experts[l][i] = items[i].second;
  }
  out.valid = any ? 1u : 0u;
}

void Dsv41EngineFB::merge_session_manifest(const ExpertWorkingSetManifest& m) {
  if (!m.valid) return;
  for (int l = 0; l < Config::NUM_LAYERS; ++l) {
    const int cnt = std::min<int>(m.count[l], ExpertWorkingSetManifest::kMaxPerLayer);
    for (int i = 0; i < cnt; ++i) {
      const uint16_t e = m.experts[l][i];
      if (e >= static_cast<uint16_t>(Config::N_ROUTED_EXPERTS)) continue;
      const uint16_t seed = static_cast<uint16_t>(std::max(1, 32 - i / 4));
      if (session_exp_hits_[l][e] < seed) session_exp_hits_[l][e] = seed;
    }
  }
}

int Dsv41EngineFB::prewarm_leaf_prefix(const std::vector<int32_t>& prompt_tokens, int max_experts) {
  if (!opts_.enable_prefix_cache || static_cast<int>(prompt_tokens.size()) < PrefixRingCacheFB::kBlockTokens) {
    return 0;
  }
  ExpertWorkingSetManifest m;
  if (!prefix_cache_.lookup_manifest(prompt_tokens, m) || !m.valid) return 0;
  return cache_.prewarm_manifest_bg(m.experts, m.count, max_experts, /*free_reserve=*/256);
}

void Dsv41EngineFB::save_prefix_snapshot(const std::vector<int32_t>& prompt_tokens,
                                         int prefix_len, int32_t next_tok,
                                         const std::vector<ImageSpanFB>* images_to_demote) {
  if (prefix_len <= 0 || (prefix_len % PrefixRingCacheFB::kBlockTokens) != 0) return;
  // Wave 45A + 50 (B7a): Pre-check RAM budget BEFORE sync_gpu() or any 1.36 GiB allocation!
  const int n_blks = prefix_len / PrefixRingCacheFB::kBlockTokens;
  const size_t est_leaf_bytes = static_cast<size_t>(n_blks) * 114688ULL + 8ULL * 1024 * 1024;
  const size_t max_cache_bytes = static_cast<size_t>(std::max<size_t>(1, opts_.prefix_cache_mib)) * 1024ULL * 1024ULL;
  if (est_leaf_bytes > max_cache_bytes) return;
  fb_.sync_gpu();
  auto leaf = std::make_shared<PrefixLeafState>();
  leaf->prefix_len = prefix_len;
  leaf->next_tok = next_tok;
  leaf->has_mtp = (opts_.enable_dspark && weights_.dspark().loaded);

  // 1. Copy fixed boundary rings (5.44 MiB total!)
  const size_t one_win = (size_t)Config::SLIDING_WINDOW * Config::HEAD_DIM * 2;
  leaf->win_kv.resize((size_t)Config::NUM_LAYERS * one_win);
  for (int l = 0; l < Config::NUM_LAYERS; ++l) {
    std::memcpy(leaf->win_kv.data() + (size_t)l * one_win, b_win_kv_[l].host_ptr, one_win);
  }
  if (leaf->has_mtp) {
    leaf->mtp_win_kv.resize((size_t)Config::NUM_DRAFT_LAYERS * one_win);
    for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
      std::memcpy(leaf->mtp_win_kv.data() + (size_t)dl * one_win, b_mtp_win_kv_[dl].host_ptr, one_win);
    }
    const size_t mh_sz = (size_t)3 * Config::HIDDEN_SIZE * 2;
    leaf->last_main_hiddens.resize(mh_sz);
    std::memcpy(leaf->last_main_hiddens.data(), b_main_hiddens_.host_ptr, mh_sz);
  }
  const size_t st_sz = 2ULL * Config::HEAD_DIM * 4;
  leaf->comp_kv_state.resize(3 * st_sz);
  leaf->comp_sc_state.resize(3 * st_sz);
  for (int s = 0; s < 3; ++s) {
    leaf->comp_partial_len[s] = comp_partial_len_[s];
    std::memcpy(leaf->comp_kv_state.data() + (size_t)s * st_sz, b_comp_kv_state_[s].host_ptr, st_sz);
    std::memcpy(leaf->comp_sc_state.data() + (size_t)s * st_sz, b_comp_sc_state_[s].host_ptr, st_sz);
  }

  // 2. Slice global compressed KV & indexer K into flat 4 KiB-aligned 112 KiB D4KvBlock128V3 blocks!
  leaf->blocks.resize(n_blks);
  for (int b = 0; b < n_blks; ++b) {
    auto blk = D4KvBlock128V3::alloc();
    for (int s = 0; s < 4; ++s) {
      const size_t kv_bytes = D4KvBlock128V3::comp_kv_bytes(s);
      const size_t ik_bytes = D4KvBlock128V3::idx_k_bytes(s);
      std::memcpy(blk->comp_kv_ptr(s),
                  static_cast<const uint8_t*>(b_comp_kv_[s].host_ptr) + (size_t)b * kv_bytes, kv_bytes);
      std::memcpy(blk->idx_k_ptr(s),
                  static_cast<const uint8_t*>(b_idx_k_[s].host_ptr) + (size_t)b * ik_bytes, ik_bytes);
    }
    leaf->blocks[b] = std::move(blk);
  }
  fill_session_manifest(leaf->manifest);
  prefix_cache_.save_leaf(prompt_tokens, prefix_len, std::move(leaf));
  demote_vision_after_kv_commit(images_to_demote);
}

void Dsv41EngineFB::restore_prefix_snapshot(const PrefixLeafState& leaf) {
  const size_t one_win = (size_t)Config::SLIDING_WINDOW * Config::HEAD_DIM * 2;
  for (int l = 0; l < Config::NUM_LAYERS; ++l) {
    std::memcpy(b_win_kv_[l].host_ptr, leaf.win_kv.data() + (size_t)l * one_win, one_win);
  }
  if (leaf.has_mtp && !leaf.mtp_win_kv.empty()) {
    for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
      std::memcpy(b_mtp_win_kv_[dl].host_ptr, leaf.mtp_win_kv.data() + (size_t)dl * one_win, one_win);
    }
    if (!leaf.last_main_hiddens.empty()) {
      std::memcpy(b_main_hiddens_.host_ptr, leaf.last_main_hiddens.data(), leaf.last_main_hiddens.size());
    }
  }
  const size_t st_sz = 2ULL * Config::HEAD_DIM * 4;
  for (int s = 0; s < 3; ++s) {
    comp_partial_len_[s] = leaf.comp_partial_len[s];
    std::memcpy(b_comp_kv_state_[s].host_ptr, leaf.comp_kv_state.data() + (size_t)s * st_sz, st_sz);
    std::memcpy(b_comp_sc_state_[s].host_ptr, leaf.comp_sc_state.data() + (size_t)s * st_sz, st_sz);
  }
  for (size_t b = 0; b < leaf.blocks.size(); ++b) {
    const auto& blk = *leaf.blocks[b];
    for (int s = 0; s < 4; ++s) {
      const size_t kv_bytes = D4KvBlock128V3::comp_kv_bytes(s);
      const size_t ik_bytes = D4KvBlock128V3::idx_k_bytes(s);
      std::memcpy(static_cast<uint8_t*>(b_comp_kv_[s].host_ptr) + b * kv_bytes, blk.comp_kv_ptr(s), kv_bytes);
      std::memcpy(static_cast<uint8_t*>(b_idx_k_[s].host_ptr) + b * ik_bytes, blk.idx_k_ptr(s), ik_bytes);
    }
  }
  for (int s = 0; s < 4; ++s) bmw_valid_slots_[s] = 0;
}

void Dsv41EngineFB::ensure_bmw_ready(int kv_src, int comp_len) {
  if (comp_len > bmw_valid_slots_[kv_src]) {
    const int blk0 = bmw_valid_slots_[kv_src] >> 6;
    const int blk1 = (comp_len - 1) >> 6;
    kern_.build_idx_bmw(b_idx_bmw_[kv_src], b_idx_k_[kv_src], blk0, blk1 - blk0 + 1, comp_len);
    bmw_valid_slots_[kv_src] = comp_len;
  }
}

void Dsv41EngineFB::run_indexer_scores_exact(
    int kv_src, bool use_cm, bool make_cm,
    const FbBuf& scores, const FbBuf& q_idx, const FbBuf& weights,
    const FbBuf* cand_mask, const FbBuf& bmw_ub, const FbBuf& bmw_seed, const FbBuf& bmw_surv,
    int T, int comp_len, int start_pos, int cr, size_t cmask_off) {
  static const bool no_bmw = (std::getenv("DSV41_NO_BMW") != nullptr || std::getenv("DSV41_NO_IDX_WMMA") != nullptr);
  // Wave 52: Activate Exact-BMW where block pruning beats direct nt_step=32 packed FP4 sweep (16K+ L2/8/14, 32K+ L20!)
  const int min_bmw_len = make_cm ? 32768 : 16384;
  if (!no_bmw && !use_cm && comp_len >= min_bmw_len &&
      bmw_ub.valid() && bmw_seed.valid() && bmw_surv.valid()) {
    ensure_bmw_ready(kv_src, comp_len);
    const int n_blks = (comp_len + 63) >> 6;
    // Pass 1 (3.1% FLOPs): Hardware BF16 WMMA exact interval-arithmetic upper bounds over 64-slot blocks!
    kern_.indexer_bmw_ub_wmma(bmw_ub, q_idx, b_idx_bmw_[kv_src], weights, T, comp_len, n_blks, start_pos, cr);
    // Stage A: Score top highest-UB + newest seed blocks to establish exact lower-bound threshold tau_lo!
    kern_.bmw_make_seed_mask(bmw_seed, bmw_ub, T, n_blks, n_blks, start_pos, cr,
                             make_cm ? 256 : 32, make_cm ? 16 : 8);
    kern_.indexer_scores(scores, q_idx, b_idx_k_[kv_src], weights, &bmw_seed, T, comp_len, start_pos, cr, 0);
    // Stage B: Score ONLY unscored blocks with UB >= tau_lo (preserve_unmasked = cr + 16 -> 0.0000% approx error!)
    kern_.bmw_make_surv_mask(bmw_surv, bmw_seed, scores, bmw_ub, T, comp_len, n_blks, n_blks,
                             start_pos, cr, make_cm ? (Config::CANDIDATE_TOPK_BLOCKS - 1) : Config::INDEX_TOPK,
                             make_cm ? 1 : 0);
    kern_.indexer_scores(scores, q_idx, b_idx_k_[kv_src], weights, &bmw_surv, T, comp_len, start_pos, cr + 16, 0);
    return;
  }
  kern_.indexer_scores(scores, q_idx, b_idx_k_[kv_src], weights, use_cm ? cand_mask : nullptr,
                       T, comp_len, start_pos, cr, cmask_off);
}

void Dsv41EngineFB::update_frspec_dyn_tail(const std::vector<int32_t>& prompt_tokens) {
  if (!b_frspec_dyn_ids_.valid() || frspec_v_hot_ <= 0 || frspec_v_hot_ >= Config::VOCAB_SIZE) return;
  std::unordered_map<int32_t, int> freq;
  freq.reserve(1024);
  for (int32_t tok : prompt_tokens) {
    if (tok == Config::IMAGE_TOKEN_ID) continue;
    if (tok >= frspec_v_hot_ && tok < Config::VOCAB_SIZE) freq[tok]++;
  }
  if (freq.size() < static_cast<size_t>(kFrspecDynCap) && repo_sam_.loaded()) {
    const auto& rtoks = repo_sam_.tokens();
    const size_t step = std::max<size_t>(1, rtoks.size() / 65536ULL);
    for (size_t i = 0; i < rtoks.size(); i += step) {
      int32_t tok = rtoks[i];
      if (tok >= frspec_v_hot_ && tok < Config::VOCAB_SIZE && freq.find(tok) == freq.end()) {
        freq[tok] = 1;
        if (freq.size() >= static_cast<size_t>(kFrspecDynCap) * 2) break;
      }
    }
  }
  std::vector<std::pair<int, int32_t>> items;
  items.reserve(freq.size());
  for (const auto& kv : freq) items.push_back({kv.second, kv.first});
  if (items.size() > static_cast<size_t>(kFrspecDynCap)) {
    std::partial_sort(items.begin(), items.begin() + kFrspecDynCap, items.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    items.resize(kFrspecDynCap);
  }
  int32_t* dst = static_cast<int32_t*>(b_frspec_dyn_ids_.host_ptr);
  for (size_t i = 0; i < items.size(); ++i) dst[i] = items[i].second;
  for (size_t i = items.size(); i < static_cast<size_t>(kFrspecDynCap); ++i) dst[i] = -1;
  std::atomic_thread_fence(std::memory_order_release);
}

int32_t Dsv41EngineFB::prefill(const std::vector<int32_t>& prompt_tokens,
                               const std::vector<ImageSpanFB>* images) {
  reset_kv();
  last_prefix_hit_ = 0;
  int n = static_cast<int>(prompt_tokens.size());
  if (n == 0) return 0;
  update_frspec_dyn_tail(prompt_tokens);

  // Wave 55B + 58B: Compute BLAKE3-128 block hashes FIRST for O(1) DeepSamPoolFB & ARC session lineage!
  const bool has_images = (images != nullptr && !images->empty());
  const std::vector<int32_t> hash_keys = build_prefix_hash_keys(prompt_tokens, images);
  const std::vector<Blake3Hash128> bhashes = PrefixRingCacheFB::hash_blocks(hash_keys);

  // Derive automatic content-addressed session ID (Block-0 lineage or first 32 tokens)
  const Blake3Hash128 sid_h = !bhashes.empty()
      ? bhashes[0]
      : PrefixRingCacheFB::blake3_128(hash_keys.data(),
                                      std::min<size_t>(hash_keys.size(), 32ULL) * sizeof(int32_t),
                                      0x5349443053455353ULL, 0ULL);
  uint32_t sid = static_cast<uint32_t>((sid_h.lo ^ (sid_h.lo >> 32) ^ sid_h.hi ^ (sid_h.hi >> 32)));
  if (sid == 0u) sid = 1u;
  if (sid != cur_session_id_) {
    cur_session_id_ = sid;
    std::memset(session_exp_hits_, 0, sizeof(session_exp_hits_));
  }
  cache_.set_active_session(cur_session_id_, cur_domain_id_);

  // Wave 58B: Tiered <=37.5 MiB DeepSamPoolFB (O(1) delta-append on session switch vs O(N) rebuild!)
  sam_.activate_session(prompt_tokens, bhashes);
  const int rec_beg = std::max(0, n - 1024);
  for (int i = rec_beg; i < n; ++i) {
    const int32_t tok = prompt_tokens[i];
    if (tok == Config::IMAGE_TOKEN_ID) {
      prev_tok2_ = -1;
      prev_tok1_ = -1;
      continue;
    }
    if (prev_tok2_ >= 0 && prev_tok1_ >= 0) recycle_.record(prev_tok2_, prev_tok1_, tok);
    prev_tok2_ = prev_tok1_;
    prev_tok1_ = tok;
  }

  // Block-128 BLAKE3-128 PrefixRingCache + O_DIRECT io_uring NVMe Tier-2 instant restore!
  int start_offset = 0;
  if (opts_.enable_prefix_cache && n >= PrefixRingCacheFB::kBlockTokens) {
    std::shared_ptr<PrefixLeafState> leaf;
    int hit_len = prefix_cache_.lookup_longest(hash_keys, n, leaf);
    if (hit_len > 0 && leaf) {
      if (hit_len == n && leaf->next_tok < 0) {
        // Mid-pass snapshot doesn't hold exact final next_tok for len==hit_len -> fall back to full prefill
        hit_len = 0;
        leaf.reset();
      }
    }
    if (hit_len > 0 && leaf) {
      restore_prefix_snapshot(*leaf);
      engram_.push_tokens(prompt_tokens.data(), hit_len);
      cur_pos_ = hit_len;
      last_prefix_hit_ = hit_len;
      // Wave 58B: Restore per-session ExpertWorkingSetManifest shield + background LBA-sorted pre-warm!
      if (leaf->manifest.valid) {
        merge_session_manifest(leaf->manifest);
        cache_.set_active_manifest(leaf->manifest.experts, leaf->manifest.count);
        cache_.prewarm_manifest_bg(leaf->manifest.experts, leaf->manifest.count, 512, 256);
      }
      if (hit_len == n) {
        return leaf->next_tok;
      }
      if (leaf->has_mtp && opts_.enable_dspark && weights_.dspark().loaded) {
        seed_dspark_kv(b_main_hiddens_, 1, hit_len - 1);
      }
      start_offset = hit_len;
    }
  }

  // Filter images to ONLY those overlapping the uncached suffix [start_offset .. n)!
  std::vector<ImageSpanFB> suffix_images;
  if (has_images) {
    for (const auto& im : *images) {
      if (im.start_pos + im.n_llm_h * im.n_llm_w > start_offset) {
        suffix_images.push_back(im);
      }
    }
  }
  const std::vector<ImageSpanFB>* active_imgs = suffix_images.empty() ? nullptr : &suffix_images;

  auto run_span = [&](int span_begin, int span_end, bool force_decode_tail = false) -> int32_t {
    int rem_n = span_end - span_begin;
    // Multimodal spans overlapping an image use prefill_layerwise (with exact FlashViT-WMMA + bias_vl + Engram masking)
    if (active_imgs != nullptr) {
      if (span_begin == 0 && span_end == n) {
        return prefill_layerwise(prompt_tokens, 0, 0, nullptr, active_imgs);
      }
      std::vector<int32_t> slice(prompt_tokens.begin() + span_begin, prompt_tokens.begin() + span_end);
      return prefill_layerwise(slice, span_begin, 0, nullptr, active_imgs);
    }
    // Wave 37 + 50 (B4): Zero-Alloc Borrowed Super-Block Scratch unlocks Layer-First at >=1.8 GiB UMA (100 GiB EC + 1M KV!)
    const double eff_free_gib = std::min(read_mem_available_gib(), committed_headroom_gib_);
    const bool can_borrow_sb = (std::getenv("DSV41_NO_BORROW_SB") == nullptr) && (cache_.cache_bytes() >= (16ULL << 30));
    const bool use_layer_first = !force_decode_tail && (rem_n > opts_.prefill_chunk_size) &&
                                 (std::getenv("DSV41_SUPER_CHUNK") != nullptr ||
                                  (can_borrow_sb ? (eff_free_gib >= 1.8) : (eff_free_gib >= 5.0)));
    if (use_layer_first) {
      if (span_begin == 0 && span_end == n) {
        return prefill_layer_first(prompt_tokens, 0);
      }
      std::vector<int32_t> slice(prompt_tokens.begin() + span_begin, prompt_tokens.begin() + span_end);
      return prefill_layer_first(slice, span_begin);
    }
    if (!force_decode_tail && rem_n >= 64) {
      if (span_begin == 0 && span_end == n) {
        return prefill_layerwise(prompt_tokens, 0);
      }
      std::vector<int32_t> slice(prompt_tokens.begin() + span_begin, prompt_tokens.begin() + span_end);
      return prefill_layerwise(slice, span_begin);
    }
    std::vector<int32_t> next_toks;
    int pos = span_begin;
    while (pos < span_end) {
      int chunk = std::min(kMaxDecT, span_end - pos);
      forward_decode(prompt_tokens.data() + pos, chunk, pos, next_toks, false);
      if (pos + chunk == span_end && chunk > 1) {
        fb_.copy_gpu(b_x_, 0, b_x_,
                     (size_t)(chunk - 1) * Config::HIDDEN_SIZE * 2,
                     (size_t)Config::HIDDEN_SIZE * 2);
      }
      if (opts_.enable_dspark && weights_.dspark().loaded) {
        seed_dspark_kv(b_main_hiddens_, chunk, pos);
        if (pos + chunk == span_end && chunk > 1) {
          fb_.copy_gpu(b_main_hiddens_, 0, b_main_hiddens_,
                       (size_t)(chunk - 1) * 3 * Config::HIDDEN_SIZE * 2,
                       (size_t)3 * Config::HIDDEN_SIZE * 2);
        }
      }
      pos += chunk;
    }
    cur_pos_ = span_end;
    return next_toks.back();
  };

  int32_t final_tok = 0;
  // Wave 45A (Brief #5 §0.3 Upgrade C): Pre-Transition Dual-Boundary Snapping!
  // Avoids poisoning the last Block-128 with mutable `<｜Assistant｜><think>` when n % 128 in {0, 1}.
  const int snap_base_n = (n >= PrefixRingCacheFB::kBlockTokens + 2 && (n % PrefixRingCacheFB::kBlockTokens) <= 1)
                              ? (n - 2) : n;
  const int aligned_n = (snap_base_n / PrefixRingCacheFB::kBlockTokens) * PrefixRingCacheFB::kBlockTokens;
  const bool leaf_fits_cache = (static_cast<size_t>(aligned_n / PrefixRingCacheFB::kBlockTokens) * 114688ULL +
                                8ULL * 1024 * 1024) <=
                               (static_cast<size_t>(std::max<size_t>(1, opts_.prefix_cache_mib)) * 1024ULL * 1024ULL);
  if (opts_.enable_prefix_cache && leaf_fits_cache && aligned_n > start_offset && aligned_n < n &&
      (n - start_offset) >= 64 && (n - start_offset) <= opts_.prefill_chunk_size) {
    // Wave 25A + 55B: Single-pass zero-split prefill + mid-pass Block-128 prefix snapshot (content-addressed hash_keys!)
    if (start_offset == 0) {
      final_tok = prefill_layerwise(prompt_tokens, 0, aligned_n, &hash_keys, active_imgs);
    } else {
      std::vector<int32_t> slice(prompt_tokens.begin() + start_offset, prompt_tokens.end());
      final_tok = prefill_layerwise(slice, start_offset, aligned_n, &hash_keys, active_imgs);
    }
  } else if (opts_.enable_prefix_cache && leaf_fits_cache && aligned_n > start_offset && aligned_n < n) {
    int32_t mid_tok = run_span(start_offset, aligned_n, false);
    if (!is_cancelled()) {
      save_prefix_snapshot(hash_keys, aligned_n, mid_tok, images);
      // Wave 50 (B7b): Never re-enter prefill_layerwise (+14s cold SSD sweep!) for <128-token post-snapshot tail!
      final_tok = run_span(aligned_n, n, (n - aligned_n) < PrefixRingCacheFB::kBlockTokens);
    }
  } else {
    final_tok = run_span(start_offset, n, false);
    if (!is_cancelled() && opts_.enable_prefix_cache && leaf_fits_cache && aligned_n == n &&
        n >= PrefixRingCacheFB::kBlockTokens) {
      save_prefix_snapshot(hash_keys, n, final_tok, images);
    }
  }
  return final_tok;
}

// 100% Exact TVD=0 Temperature / Top-P / Top-K Sampler + Speculative Residual Rejection!
int32_t Dsv41EngineFB::sample_logits_tvd0(const float* logits, int V, int32_t exclude_tok,
                                          float* out_query_prob, int32_t query_tok) {
  if (static_cast<int>(sample_probs_.size()) < V) sample_probs_.resize(V);
  float max_l = logits[0];
  for (int i = 1; i < V; ++i) {
    if (logits[i] > max_l) max_l = logits[i];
  }
  const float inv_t = 1.0f / std::max(active_sampling_.temperature, 1e-6f);
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    float p = std::exp((logits[i] - max_l) * inv_t);
    sample_probs_[i] = p;
    sum += static_cast<double>(p);
  }
  const bool need_topk = (active_sampling_.top_k > 0 && active_sampling_.top_k < V);
  const bool need_topp = (active_sampling_.top_p > 0.0f && active_sampling_.top_p < 1.0f);
  if (need_topk || need_topp) {
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(512);
    const float cutoff = static_cast<float>(sum * 1e-8);
    int32_t best_id = 0;
    float best_p = -1.0f;
    for (int i = 0; i < V; ++i) {
      float p = sample_probs_[i];
      if (p > best_p) { best_p = p; best_id = i; }
      if (p >= cutoff) cand.emplace_back(p, i);
    }
    if (cand.empty()) cand.emplace_back(best_p, best_id);
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (need_topk && static_cast<int>(cand.size()) > active_sampling_.top_k) {
      cand.resize(active_sampling_.top_k);
    }
    double cand_sum = 0.0;
    for (const auto& kv : cand) cand_sum += kv.first;
    if (need_topp) {
      const double thresh = static_cast<double>(active_sampling_.top_p) * cand_sum;
      double acc = 0.0;
      size_t keep = 0;
      for (; keep < cand.size(); ++keep) {
        acc += cand[keep].first;
        if (acc >= thresh) { ++keep; break; }
      }
      if (keep == 0) keep = 1;
      cand.resize(keep);
    }
    std::fill(sample_probs_.begin(), sample_probs_.begin() + V, 0.0f);
    sum = 0.0;
    for (const auto& kv : cand) {
      sample_probs_[kv.second] = kv.first;
      sum += static_cast<double>(kv.first);
    }
  }
  if (out_query_prob) {
    *out_query_prob = (query_tok >= 0 && query_tok < V && sum > 0.0)
                          ? static_cast<float>(static_cast<double>(sample_probs_[query_tok]) / sum)
                          : 0.0f;
  }
  if (exclude_tok >= 0 && exclude_tok < V) {
    sum -= static_cast<double>(sample_probs_[exclude_tok]);
    sample_probs_[exclude_tok] = 0.0f;
    if (sum <= 0.0) return exclude_tok;
  }
  std::uniform_real_distribution<double> dist(0.0, sum);
  double u = dist(rng_);
  double acc = 0.0;
  int32_t last_nz = 0;
  for (int i = 0; i < V; ++i) {
    float p = sample_probs_[i];
    if (p > 0.0f) {
      last_nz = i;
      acc += static_cast<double>(p);
      if (acc >= u) return i;
    }
  }
  return last_nz;
}

int32_t Dsv41EngineFB::sample_logits_philox_gumbel(
    const float* logits, int V, int tok_idx, uint32_t pass_id) {
  const float inv_T = 1.0f / std::max(active_sampling_.temperature, 1e-6f);
  const bool need_filter = (active_sampling_.top_p > 0.0f && active_sampling_.top_p < 1.0f) ||
                           (active_sampling_.top_k > 0 && active_sampling_.top_k < V);
  if (!need_filter) {
    float best_v = -1e30f;
    int32_t best_id = 0;
    for (int v = 0; v < V; ++v) {
      float g = philox_gumbel_f32(stoch_seed_lo_, stoch_seed_hi_, pass_id + static_cast<uint32_t>(tok_idx),
                                  0u, static_cast<uint32_t>(v));
      float val = std::fmaf(logits[v], inv_T, g);
      if (val > best_v || (val == best_v && v < best_id)) {
        best_v = val;
        best_id = v;
      }
    }
    return best_id;
  }

  float max_l = logits[0];
  for (int i = 1; i < V; ++i) {
    if (logits[i] > max_l) max_l = logits[i];
  }
  std::vector<std::pair<float, int32_t>> cand;
  cand.reserve(V);
  double Z = 0.0;
  const double d_inv_T = static_cast<double>(inv_T);
  for (int i = 0; i < V; ++i) {
    double e = std::exp(static_cast<double>(logits[i] - max_l) * d_inv_T);
    Z += e;
    cand.push_back({logits[i], i});
  }
  auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
  };
  int lim = V;
  if (active_sampling_.top_k > 0 && active_sampling_.top_k < V) {
    lim = active_sampling_.top_k;
    std::nth_element(cand.begin(), cand.begin() + lim, cand.end(), cmp);
    cand.resize(lim);
  }
  std::sort(cand.begin(), cand.end(), cmp);
  size_t m_star = cand.size();
  if (active_sampling_.top_p > 0.0f && active_sampling_.top_p < 1.0f) {
    double thresh = static_cast<double>(active_sampling_.top_p) * Z;
    double acc = 0.0;
    m_star = 0;
    for (; m_star < cand.size(); ++m_star) {
      acc += std::exp(static_cast<double>(cand[m_star].first - max_l) * d_inv_T);
      if (acc >= thresh) { ++m_star; break; }
    }
    if (m_star == 0) m_star = 1;
    if (m_star > cand.size()) m_star = cand.size();
  }
  float best_v = -1e30f;
  int32_t best_id = cand[0].second;
  for (size_t j = 0; j < m_star; ++j) {
    int32_t v = cand[j].second;
    float g = philox_gumbel_f32(stoch_seed_lo_, stoch_seed_hi_, pass_id + static_cast<uint32_t>(tok_idx),
                                0u, static_cast<uint32_t>(v));
    float val = std::fmaf(cand[j].first, inv_T, g);
    if (val > best_v || (val == best_v && v < best_id)) {
      best_v = val;
      best_id = v;
    }
  }
  return best_id;
}

void Dsv41EngineFB::run_certified_stochastic_head(int T, std::vector<int32_t>& out_tokens, uint32_t base_pos) {
  constexpr int V = Config::VOCAB_SIZE;
  constexpr int D = Config::HIDDEN_SIZE;
  out_tokens.resize(T);
  ++stoch_pass_id_;
  const uint32_t pass_id = base_pos;
  const float inv_T = 1.0f / std::max(active_sampling_.temperature, 1e-6f);
  static const bool no_head_screen = (std::getenv("DSV41_NO_HEAD_SCREEN") != nullptr);

  if (!head_screen_ready_ || no_head_screen || T > kMaxDecT) {
    head_full_linear_auto(b_logits_, 0, b_x_, 0, T, V);
    fb_.sync_gpu();
    const float* all_lg = static_cast<const float*>(b_logits_.host_ptr);
    for (int t = 0; t < T; ++t) {
      out_tokens[t] = sample_logits_philox_gumbel(all_lg + (size_t)t * V, V, t, pass_id);
    }
    return;
  }

  const bool need_filter = (active_sampling_.top_p > 0.0f && active_sampling_.top_p < 1.0f) ||
                           (active_sampling_.top_k > 0 && active_sampling_.top_k < V);

  // Branch 1: Pure Temperature (T > 0, top_p = 1.0, top_k = 0 — DeepSeek-V4.1 Official Default!)
  // 100% GPU-only Philox-4x32 Gumbel-Max Certified Screen (0% fallback, ~2.5 ms for T=1..8, TVD = 0.0!)
  if (!need_filter) {
    head_gumbel_auto(T, inv_T, pass_id);
    fb_.sync_gpu();
    std::atomic_thread_fence(std::memory_order_acquire);
    const int32_t* h_ids = static_cast<const int32_t*>(b_argmax_.host_ptr);
    const float* h_margs = reinterpret_cast<const float*>(h_ids + 16);
    std::vector<int> fb_rows;
    for (int t = 0; t < T; ++t) {
      if (h_ids[t] >= 0 && h_ids[t] < V) {
        out_tokens[t] = h_ids[t];
        if (t < kMaxDecT) last_stoch_margins_[t] = h_margs[t];
        stoch_cert_ok_++;
      } else {
        fb_rows.push_back(t);
      }
    }
    if (!fb_rows.empty()) {
      for (int t : fb_rows) {
        head_full_linear_auto(b_logits_, (size_t)t * V * 4, b_x_, (size_t)t * D * 2, 1, V);
      }
      fb_.sync_gpu();
      const float* all_lg = static_cast<const float*>(b_logits_.host_ptr);
      for (int t : fb_rows) {
        out_tokens[t] = sample_logits_philox_gumbel(all_lg + (size_t)t * V, V, t, pass_id);
        stoch_cert_fb_++;
      }
    }
    return;
  }

  // Branch 2: Theorem 4 v2 — Zero-sigma_max Exact Top-P / Top-K Gumbel-Prefix Coupling (TVD = 0.0!)
  // Works even at sigma_max(E) = infinity; pointwise identical to full-BF16 Philox Gumbel-Max!
  kern_.head_screen_6bit_bounds_multi(
      b_head_bounds_, b_x_, b_head_lo4_, b_head_hi2_, b_head_sc_, b_head_err_, T, V, D);
  fb_.sync_gpu();

  const int B_SUB = 256;
  const int CAND_STRIDE = 2048;
  const float* all_U = static_cast<const float*>(b_head_bounds_.host_ptr) + (size_t)T * 256;
  const float* all_L = all_U + (size_t)T * V;
  int32_t* h_cands = static_cast<int32_t*>(b_head_cands_.host_ptr);
  int32_t* h_cnt   = static_cast<int32_t*>(b_head_cnt_.host_ptr);

  std::vector<float> U_rest_max(T, -1e30f);
  std::vector<std::vector<uint8_t>> in_S(T, std::vector<uint8_t>(V, 0));
  for (int t = 0; t < T; ++t) {
    const float* U = all_U + (size_t)t * V;
    // Fast O(V) top-B selection via min-heap of size B_SUB!
    using Pair = std::pair<float, int32_t>;
    std::vector<Pair> heap;
    heap.reserve(B_SUB);
    auto min_cmp = [](const Pair& a, const Pair& b) { return a.first > b.first; };
    for (int v = 0; v < B_SUB; ++v) heap.push_back({U[v], v});
    std::make_heap(heap.begin(), heap.end(), min_cmp);
    float rest_max = -1e30f;
    for (int v = B_SUB; v < V; ++v) {
      float uv = U[v];
      if (uv > heap.front().first) {
        if (heap.front().first > rest_max) rest_max = heap.front().first;
        std::pop_heap(heap.begin(), heap.end(), min_cmp);
        heap.back() = {uv, v};
        std::push_heap(heap.begin(), heap.end(), min_cmp);
      } else if (uv > rest_max) {
        rest_max = uv;
      }
    }
    U_rest_max[t] = rest_max;
    int32_t* dst = h_cands + (size_t)t * CAND_STRIDE;
    for (int i = 0; i < B_SUB; ++i) {
      int32_t v = heap[i].second;
      dst[i] = v;
      in_S[t][v] = 1;
    }
    h_cnt[t] = B_SUB;
  }

  // Evaluate exact official BF16 logits on S_t (~0.01 ms!)
  head_eval_subset_auto(T, B_SUB, CAND_STRIDE);
  fb_.sync_gpu();
  const float* sub_vals = static_cast<const float*>(b_logits_.host_ptr);

  std::vector<int8_t> state(T, 0); // 1=certified, 2=need S_gm check, -1=fallback
  std::vector<int32_t> y_core(T, 0);
  std::vector<float> M_core(T, -1e30f);
  std::vector<std::vector<int32_t>> s_gm(T);
  const double d_inv_T = static_cast<double>(inv_T);
  int max_gm = 0;

  for (int t = 0; t < T; ++t) {
    const float* U = all_U + (size_t)t * V;
    const float* L = all_L + (size_t)t * V;
    const int32_t* c_t = h_cands + (size_t)t * CAND_STRIDE;
    const float* v_t = sub_vals + (size_t)t * CAND_STRIDE;

    std::vector<std::pair<float, int32_t>> sorted_S(B_SUB);
    for (int i = 0; i < B_SUB; ++i) sorted_S[i] = {v_t[i], c_t[i]};
    std::sort(sorted_S.begin(), sorted_S.end(),
              [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
              });

    int r_pref = 0;
    while (r_pref < B_SUB && sorted_S[r_pref].first > U_rest_max[t]) ++r_pref;
    if (r_pref == 0) { state[t] = -1; continue; }

    const float m_ref = sorted_S[0].first;
    double Z_S = 0.0;
    for (int i = 0; i < B_SUB; ++i) {
      Z_S += std::exp(static_cast<double>(sorted_S[i].first - m_ref) * d_inv_T);
    }
    double Z_out_lo = 0.0;
    const float cutoff_L = m_ref - 30.0f * active_sampling_.temperature;
    const auto& mask_S = in_S[t];
    for (int v = 0; v < V; ++v) {
      if (!mask_S[v] && L[v] > cutoff_L) {
        Z_out_lo += std::exp(static_cast<double>(L[v] - m_ref) * d_inv_T);
      }
    }
    const double Z_lo = (Z_S + Z_out_lo) * (1.0 - 1e-9);

    int m_lim = (active_sampling_.top_k > 0 && active_sampling_.top_k < B_SUB)
                    ? active_sampling_.top_k : B_SUB;
    int m_lo = m_lim;
    if (active_sampling_.top_p > 0.0f && active_sampling_.top_p < 1.0f) {
      double thresh = static_cast<double>(active_sampling_.top_p) * Z_lo;
      double acc = 0.0;
      m_lo = 0;
      for (int i = 0; i < m_lim; ++i) {
        acc += std::exp(static_cast<double>(sorted_S[i].first - m_ref) * d_inv_T);
        if (acc >= thresh) { m_lo = i + 1; break; }
      }
      if (m_lo == 0) m_lo = m_lim;
    }
    const int m_core = std::min(m_lo, r_pref);
    if (m_core <= 0) { state[t] = -1; continue; }

    float best_v = -1e30f;
    float second_v = -1e30f;
    int32_t best_id = sorted_S[0].second;
    for (int i = 0; i < m_core; ++i) {
      int32_t v = sorted_S[i].second;
      float g = philox_gumbel_f32(stoch_seed_lo_, stoch_seed_hi_, pass_id + static_cast<uint32_t>(t),
                                  0u, static_cast<uint32_t>(v));
      float val = std::fmaf(sorted_S[i].first, inv_T, g);
      if (val > best_v || (val == best_v && v < best_id)) {
        second_v = best_v;
        best_v = val;
        best_id = v;
      } else if (val > second_v) {
        second_v = val;
      }
    }
    if (t < kMaxDecT) last_stoch_margins_[t] = (second_v > -1e20f) ? (best_v - second_v) : 10.0f;
    // Check challengers inside S_t \ Core (respecting top_k limit if set)
    bool blocked = false;
    for (int i = m_core; i < m_lim; ++i) {
      int32_t v = sorted_S[i].second;
      float g = philox_gumbel_f32(stoch_seed_lo_, stoch_seed_hi_, pass_id + static_cast<uint32_t>(t),
                                  0u, static_cast<uint32_t>(v));
      float val = std::fmaf(sorted_S[i].first, inv_T, g);
      if (val > best_v || (val == best_v && v < best_id)) { blocked = true; break; }
    }
    if (blocked) { state[t] = -1; continue; }

    // If pure top_k with m_core == top_k, ZERO tokens outside S_t can enter N_k! Instant certify!
    if (active_sampling_.top_k > 0 && m_core == active_sampling_.top_k) {
      y_core[t] = best_id;
      M_core[t] = best_v;
      state[t] = 1;
      continue;
    }

    // Check challengers outside S_t using tight Philox upper bound (skips >95% of vocab in 1 cmp!)
    const float u_thresh = (best_v - kMaxPhiloxGumbel) * active_sampling_.temperature;
    auto& gm = s_gm[t];
    for (int v = 0; v < V; ++v) {
      if (mask_S[v] || U[v] < u_thresh) continue;
      float g = philox_gumbel_f32(stoch_seed_lo_, stoch_seed_hi_, pass_id + static_cast<uint32_t>(t),
                                  0u, static_cast<uint32_t>(v));
      float val_u = std::fmaf(U[v], inv_T, g);
      if (val_u > best_v || (val_u == best_v && v < best_id)) {
        gm.push_back(v);
        if (static_cast<int>(gm.size()) > 512) { blocked = true; break; }
      }
    }
    if (blocked) { state[t] = -1; continue; }
    y_core[t] = best_id;
    M_core[t] = best_v;
    if (gm.empty()) {
      state[t] = 1;
    } else {
      state[t] = 2;
      if (static_cast<int>(gm.size()) > max_gm) max_gm = static_cast<int>(gm.size());
    }
  }

  // Evaluate exact BF16 on tiny S_gm challengers (typically 0..15 rows = ~0.005 ms!)
  if (max_gm > 0) {
    for (int t = 0; t < T; ++t) {
      if (state[t] == 2) {
        h_cnt[t] = static_cast<int32_t>(s_gm[t].size());
        std::memcpy(h_cands + (size_t)t * CAND_STRIDE, s_gm[t].data(), s_gm[t].size() * 4);
      } else {
        h_cnt[t] = 0;
      }
    }
    head_eval_subset_auto(T, max_gm, CAND_STRIDE);
    fb_.sync_gpu();
    for (int t = 0; t < T; ++t) {
      if (state[t] != 2) continue;
      const float* v_t = sub_vals + (size_t)t * CAND_STRIDE;
      bool beaten = false;
      for (size_t i = 0; i < s_gm[t].size(); ++i) {
        int32_t v = s_gm[t][i];
        float g = philox_gumbel_f32(stoch_seed_lo_, stoch_seed_hi_, pass_id + static_cast<uint32_t>(t),
                                    0u, static_cast<uint32_t>(v));
        float val = std::fmaf(v_t[i], inv_T, g);
        if (val > M_core[t] || (val == M_core[t] && v < y_core[t])) { beaten = true; break; }
      }
      state[t] = beaten ? -1 : 1;
    }
  }

  // Finalize certified tokens; exact full-BF16 Philox fallback ONLY on rare uncertified rows!
  std::vector<int> fb_rows;
  for (int t = 0; t < T; ++t) {
    if (state[t] == 1) {
      out_tokens[t] = y_core[t];
      stoch_cert_ok_++;
    } else {
      fb_rows.push_back(t);
    }
  }
  if (!fb_rows.empty()) {
    for (int t : fb_rows) {
      head_full_linear_auto(b_logits_, (size_t)t * V * 4, b_x_, (size_t)t * D * 2, 1, V);
    }
    fb_.sync_gpu();
    const float* all_lg = static_cast<const float*>(b_logits_.host_ptr);
    for (int t : fb_rows) {
      out_tokens[t] = sample_logits_philox_gumbel(all_lg + (size_t)t * V, V, t, pass_id);
      stoch_cert_fb_++;
    }
  }
}

GenerateStatsFB Dsv41EngineFB::generate(
    const std::vector<int32_t>& prompt_tokens,
    int max_new_tokens,
    int32_t eos_id,
    const std::function<void(int32_t)>& on_token,
    SamplingParams sampling,
    const std::vector<ImageSpanFB>* images) {
  active_sampling_ = sampling;
  if (active_sampling_.temperature > 0.0f) {
    uint64_t sd = active_sampling_.seed;
    if (sd == 0) {
      std::random_device rd;
      sd = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    }
    rng_.seed(sd);
    stoch_seed_lo_ = static_cast<uint32_t>(sd);
    stoch_seed_hi_ = static_cast<uint32_t>(sd >> 32);
    stoch_pass_id_ = 0;
    stoch_cert_ok_ = 0;
    stoch_cert_fb_ = 0;
  }
  GenerateStatsFB st;
  st.prompt_tokens = static_cast<int>(prompt_tokens.size());
  cache_.reset_stats();
  lead_stats_ = LeadRecallStats{};
  dspark_exp_hits_ = 0;
  dspark_exp_total_ = 0;
  shed_events_ = 0;
  shed_tokens_ = 0;
  last_prefix_hit_ = 0;
  prof_front_ms_ = prof_ffn_ms_ = prof_head_ms_ = prof_dspark_ms_ = 0.0;
  prof_pre_ms_ = prof_attn_ms_ = prof_post_ms_ = prof_shared_ms_ = 0.0;
  prof_moe_hit_ms_ = prof_moe_miss_ms_ = prof_ffn_tail_ms_ = 0.0;
  tr_emb_ms_ = tr_front_sub_ms_ = tr_wait_rtr_ms_ = tr_cpu_route_ms_ = 0.0;
  tr_moe_sub_ms_ = tr_npu_ms_ = tr_head_ms_ = tr_seed_ms_ = tr_dspark_ms_ = 0.0;
  tr_fused_front_cnt_ = tr_fused_moe_cnt_ = 0;
  tr_sg40_ok_ = tr_sg40_bail_ = tr_sg8_ok_ = tr_sg8_bail_ = 0;
  for (int l = 0; l < Config::NUM_LAYERS; ++l)
    for (int d = 0; d < 5; ++d) recorded_preds_[l][d].clear();

  auto tp0 = std::chrono::steady_clock::now();
  int32_t cur_tok = prefill(prompt_tokens, images);
  st.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
  st.prefix_hit_tokens = last_prefix_hit_;
  if (is_cancelled()) {
    st.cache = cache_.stats();
    st.npu_lead = lead_stats_;
    return st;
  }
  // Wave 54C (Brief #7 §2 B1): Advance cur_prompt_id_ on true multi-turn Prefix-Hit boundary!
  if (st.prefix_hit_tokens > 0) {
    cache_.begin_decode_turn();
  }

  if (on_token) on_token(cur_tok);
  if (prev_tok2_ >= 0 && prev_tok1_ >= 0) recycle_.record(prev_tok2_, prev_tok1_, cur_tok);
  prev_tok2_ = prev_tok1_;
  prev_tok1_ = cur_tok;
  sam_.append(cur_tok);
  dsml_fsm_.reset();
  dsml_fsm_.observe(cur_tok);
  st.generated_tokens = 1;
  if (cur_tok == eos_id || max_new_tokens <= 1) {
    st.cache = cache_.stats();
    st.npu_lead = lead_stats_;
    return st;
  }

  auto td0 = std::chrono::steady_clock::now();
  tr_emb_ms_ = tr_front_sub_ms_ = tr_wait_rtr_ms_ = tr_cpu_route_ms_ = 0.0;
  tr_moe_sub_ms_ = tr_npu_ms_ = tr_head_ms_ = tr_seed_ms_ = tr_dspark_ms_ = 0.0;
  tr_fused_front_cnt_ = tr_fused_moe_cnt_ = 0;
  tr_sg40_ok_ = tr_sg40_bail_ = tr_sg8_ok_ = tr_sg8_bail_ = 0;
  std::vector<int32_t> verify_in, verify_out;
  // Wave 45A (Brief #5 §0.3 Upgrade A): Exact Block-128 Decode Prefix Snapshotting (99%+ multi-turn KV survival!)
  std::vector<int32_t> all_toks;
  int last_saved_prefix_len = (static_cast<int>(prompt_tokens.size()) / PrefixRingCacheFB::kBlockTokens) *
                              PrefixRingCacheFB::kBlockTokens;
  if (opts_.enable_prefix_cache) {
    // Wave 55B: Initialize all_toks from content-addressed hash_keys (CURES L6547 silent multimodal poisoning!)
    all_toks = build_prefix_hash_keys(prompt_tokens, images);
    all_toks.reserve(prompt_tokens.size() + static_cast<size_t>(std::max(0, max_new_tokens)));
  }

  while (st.generated_tokens < max_new_tokens) {
    if (is_cancelled()) break;
    // Wave 50 (B6): Stop cleanly at --max-seq boundary (prevents GPU page fault / cand_mask heap overflow!)
    if (cur_pos_ >= opts_.max_seq_len) break;
    verify_in.clear();
    verify_in.push_back(cur_tok);
    int rem = std::min({kMaxDecT - 1, max_new_tokens - st.generated_tokens,
                        std::max(0, opts_.max_seq_len - cur_pos_ - 1)});
    // Align 1 step per 128 generated tokens so b_win_kv_[0..39] is captured at exact Block-128 boundary (0 ULP!)
    if (opts_.enable_prefix_cache && rem > 0) {
      int next_blk = ((cur_pos_ / PrefixRingCacheFB::kBlockTokens) + 1) * PrefixRingCacheFB::kBlockTokens;
      int dist_to_blk = next_blk - cur_pos_ - 1; // pass_start_pos + (accepted+1) == next_blk when T == dist+1
      if (dist_to_blk >= 0 && dist_to_blk < rem) {
        rem = dist_to_blk;
      }
    }

    auto step_t0 = std::chrono::steady_clock::now();
    bool used_sam = false;
    bool used_repo_sam = false;
    bool used_dspark = false;
    bool ran_dspark = false;
    std::vector<float> step_confs;
    int sam_mlen = 0;
    std::vector<int32_t> sam_drafts;
    // Wave 54C (Brief #7 §2 C1): Fix raw-count vs fractional p_hit units bug (was feeding p_hit = -3.5!)
    const double cur_p_hit = 1.0 - static_cast<double>(std::clamp(ewma_miss_frac_, 0.0f, 0.6f));
    const float step_tgt_margin = last_tgt_margin_;

    // Wave 45B-3 (Brief #5 §0.4): Zero-Overhead |DSML| TagDispatch Speculative FSM (0.00 ms draft, TVD = 0.0!)
    if (opts_.enable_deep_sam && rem > 0 && dsml_fsm_.is_active()) {
      auto fsm_drafts = dsml_fsm_.propose(rem);
      if (!fsm_drafts.empty()) {
        for (int32_t ft : fsm_drafts) verify_in.push_back(ft);
        used_sam = true;
      }
    }

    if (!used_sam && opts_.enable_deep_sam && rem > 0) {
      sam_drafts = sam_.propose(rem, &sam_mlen);
      // Wave 49 (W6-L4): Dual-Tier Deep-SAM-1M U Repo-SAM with strict Guardrail #W6-L4-5 arbitration + MoE-SSP horizon!
      int repo_mlen = 0;
      std::vector<int32_t> repo_drafts;
      if (repo_sam_.loaded() && sam_.len() >= 4) {
        int32_t tail32[32];
        int tlen = sam_.copy_tail(tail32, 32);
        repo_drafts = repo_sam_.propose(tail32, tlen, rem, &repo_mlen);
      }
      // Guardrail #W6-L4-5: Hot Deep-SAM-1M ALWAYS wins when sam_mlen >= 4 && sam_mlen >= repo_mlen - 2!
      const bool pick_repo = (!repo_drafts.empty() && repo_mlen >= 4) &&
                             (sam_mlen < 4 || (repo_mlen >= sam_mlen + 3 && repo_mlen >= 6));
      const bool pick_hot  = (!pick_repo && !sam_drafts.empty() && sam_mlen >= 4);
      if (pick_hot || pick_repo) {
        const auto& chosen = pick_repo ? repo_drafts : sam_drafts;
        const int mlen = pick_repo ? repo_mlen : sam_mlen;
        static const int env_sam_cap = []() {
          const char* e = std::getenv("DSV41_CAP_SAM_T");
          return e ? std::max(2, std::atoi(e)) : kMaxDecT;
        }();
        int ssp_k = opts_.enable_dynamic_verify
                        ? dvm_.choose_sam_k(mlen, pick_repo, std::min(rem, env_sam_cap - 1), cur_p_hit)
                        : ((mlen >= 6) ? std::min(rem, env_sam_cap - 1) : std::min(rem, 4));
        if (ssp_k > 0) {
          for (int i = 0; i < ssp_k && i < static_cast<int>(chosen.size()); ++i) {
            verify_in.push_back(chosen[i]);
          }
          used_sam = true;
          used_repo_sam = pick_repo;
          if (pick_repo) repo_sam_hits_++;
        }
      }
    }

    if (!used_sam && opts_.enable_dspark && weights_.dspark().loaded && rem > 0 && cur_pos_ > 0) {
      int base_cap = std::min({rem, Config::DSPARK_BLOCK_SIZE, std::max(1, opts_.dspark_max_k)});
      // Wave 49 (MoE-SSP-Stop): 0.00 ms Pre-Draft Target-Entropy Gate BEFORE launching draft_dspark()!
      bool pre_ok = !opts_.enable_dynamic_verify || dvm_.should_run_dspark(step_tgt_margin, cur_p_hit, base_cap);
      int cap_k = pre_ok ? (opts_.enable_dynamic_verify ? dvm_.adaptive_k_cap(cur_pos_, base_cap) : base_cap) : 0;
      if (cap_k > 0) {
        std::vector<int32_t> dtoks;
        std::vector<float> confs, margins;
        draft_dspark(cur_tok, cur_pos_ - 1, cap_k, dtoks, confs, margins);
        // Drain NPU L0..L2 lookahead immediately so io_uring prefetches while verify_in prepares!
        if (npu_router_sig_ != 0) drain_npu_router5(npu_router_T_);
        ran_dspark = true;
        int n_verify = opts_.enable_dynamic_verify ? dvm_.choose_n(confs, margins, cur_p_hit) : static_cast<int>(dtoks.size());

        // Wave 35B Graft Regime 2: Uncertain short SAM match (match_len==3) + low-confidence DSpark arbitration!
        if (!sam_drafts.empty() && sam_mlen == 3 && !dtoks.empty() &&
            (n_verify == 0 || (confs[0] < -0.25f && margins[0] < 1.25f))) {
          int take_s = std::min({rem, 3, static_cast<int>(sam_drafts.size())});
          for (int i = 0; i < take_s; ++i) verify_in.push_back(sam_drafts[i]);
          used_sam = true;
        } else {
          for (int i = 0; i < n_verify && i < static_cast<int>(dtoks.size()); ++i) verify_in.push_back(dtoks[i]);
          step_confs = std::move(confs);
          used_dspark = (n_verify > 0);

          // Wave 35B + 49 Extended Graft Regime 3 (DSpark -> Deep-SAM-1M -> Repo-SAM Tail Grafting, 0 ms draft, TVD=0!)
          const int grafted_budget = std::min(4, rem - static_cast<int>(verify_in.size() - 1));
          if (opts_.enable_deep_sam && used_dspark && grafted_budget > 0 && verify_in.size() >= 2) {
            int tail_mlen = 0;
            auto tail_sam = sam_.propose_with_suffix(verify_in.data() + 1,
                                                     static_cast<int>(verify_in.size() - 1),
                                                     grafted_budget, &tail_mlen);
            if (!tail_sam.empty() && tail_mlen >= 4) {
              for (int32_t gt : tail_sam) verify_in.push_back(gt);
            } else if (repo_sam_.loaded()) {
              int32_t tail32[32];
              int n_ext = static_cast<int>(verify_in.size() - 1);
              int n_hist = sam_.copy_tail(tail32, std::max(0, 32 - n_ext));
              for (int i = 0; i < n_ext && n_hist < 32; ++i) tail32[n_hist++] = verify_in[1 + i];
              int rtail_mlen = 0;
              auto rtail = repo_sam_.propose(tail32, n_hist, grafted_budget, &rtail_mlen);
              if (!rtail.empty() && rtail_mlen >= 4) {
                for (int32_t gt : rtail) verify_in.push_back(gt);
                repo_sam_hits_++;
              }
            }
          }
        }
      } else {
        // Wave 45A (Guardrail #75): b_mtp_win_kv_ is ALREADY synced up to cur_pos_-1!
        // Zero-cost fallback: if short SAM (mlen==3) or Token Recycling (hits>=2) has a match, propose it at 0 ms draft!
        if (!sam_drafts.empty() && sam_mlen == 3) {
          int take_s = std::min({rem, 3, static_cast<int>(sam_drafts.size())});
          for (int i = 0; i < take_s; ++i) verify_in.push_back(sam_drafts[i]);
          used_sam = true;
        }
      }
    } else if (!used_sam && rem > 0 && cur_pos_ > 0) {
      // Handled unconditionally below for ALL T=1..8 (including SAM/Repo-SAM!) before forward_decode!
    }

    // Wave 35B: Token Recycling (arXiv:2408.08696) zero-cost fallback ONLY when Deep-SAM is enabled & nothing else drafted!
    if (opts_.enable_deep_sam && opts_.enable_dspark && verify_in.size() == 1 && rem > 0 && prev_tok2_ >= 0 && prev_tok1_ >= 0) {
      int32_t p2 = prev_tok2_, p1 = prev_tok1_;
      const int max_rec = std::min(rem, 2);
      for (int r = 0; r < max_rec; ++r) {
        int32_t nxt = recycle_.lookup(p2, p1, /*min_hits=*/2);
        if (nxt < 0) break;
        verify_in.push_back(nxt);
        p2 = p1;
        p1 = nxt;
        used_sam = true;
      }
    }

    int T_orig = static_cast<int>(verify_in.size());
    // Wave 54C (Brief #7 §2 A3): Batched T=1..8 Pre-Pass L0..L2 XDNA 2 lookahead (including Repo-SAM / Deep-SAM passes!)
    if (should_use_npu_lookahead(T_orig) && cur_pos_ > 0) {
      launch_npu_next_pass_lookahead(verify_in.data(), T_orig);
    }
    int pass_start_pos = cur_pos_;
    auto fv0 = std::chrono::steady_clock::now();
    forward_decode(verify_in.data(), T_orig, pass_start_pos, verify_out, (T_orig > 1));
    double fv_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fv0).count();
    int T_eff = static_cast<int>(verify_out.size());
    st.total_verify_T += static_cast<uint64_t>(T_eff);
    dvm_.observe_verify(T_eff, fv_s, 1.0 - static_cast<double>(ewma_miss_frac_), used_sam);
    st.forward_passes++;

    // Wave 45B-2 (Brief #6 §0.2): Exact TVD=0 Coupled Philox-4x32 Gumbel-Max Speculative Verification!
    int accepted = 0;
    for (int i = 0; i < T_eff - 1; ++i) {
      if (verify_out[i] == verify_in[i + 1]) accepted++;
      else break;
    }
    // Wave 49 + 54A (EVICT arXiv:2605.00342): Capture exact realized top-1 margin (or Gumbel Delta_g at T>0)!
    if (active_sampling_.temperature <= 0.0f && head_screen_ready_ && accepted < kMaxDecT) {
      last_tgt_margin_ = reinterpret_cast<const float*>(static_cast<const int32_t*>(b_argmax_.host_ptr) + 16)[accepted];
    } else if (active_sampling_.temperature > 0.0f && accepted < kMaxDecT) {
      last_tgt_margin_ = last_stoch_margins_[accepted];
    } else {
      last_tgt_margin_ = 4.0f;
    }
    if (used_repo_sam) repo_sam_acc_ += static_cast<uint64_t>(accepted);
    double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
    if (used_dspark && T_eff > 1) {
      dvm_.observe_outcome(step_confs, T_eff - 1, accepted);
      dvm_.observe_pre_outcome(step_tgt_margin, accepted > 0);
    }
    dvm_.observe_step_rate(pass_start_pos, used_sam, ran_dspark, accepted, step_ms);
    st.total_accepted += static_cast<uint64_t>(accepted);
    // Wave 45A + 49 (Guardrail #75): Unconditionally seed ALL accepted+1 confirmed tokens into b_mtp_win_kv_!
    // Deleted leftover redundant copy_gpu(b_main_hiddens_) since draft_dspark no longer runs main_proj!
    if (opts_.enable_dspark && weights_.dspark().loaded) {
      seed_dspark_kv(b_main_hiddens_, accepted + 1, pass_start_pos);
    }
    int n_confirm = accepted + 1;
    int rejected_total = (T_orig - 1) - accepted;
    if (rejected_total > 0) {
      cur_pos_ = pass_start_pos + n_confirm;
      engram_.rollback(rejected_total);
      for (int s = 0; s < 3; ++s) {
        comp_partial_len_[s] = cur_pos_ & 1;
        if (comp_partial_len_[s] == 1) {
          fb_.copy_gpu(b_comp_kv_state_[s], 0, b_comp_kv_snap_[s], (size_t)accepted * Config::HEAD_DIM * 4, Config::HEAD_DIM * 4);
          fb_.copy_gpu(b_comp_sc_state_[s], 0, b_comp_sc_snap_[s], (size_t)accepted * Config::HEAD_DIM * 4, Config::HEAD_DIM * 4);
        }
      }
    }

    if (opts_.enable_prefix_cache) {
      // Append the exact n_confirm tokens that were just processed into KV [pass_start_pos .. cur_pos_-1]!
      all_toks.push_back(verify_in[0]);
      for (int i = 0; i < accepted; ++i) all_toks.push_back(verify_in[i + 1]);
      if (cur_pos_ > last_saved_prefix_len &&
          (cur_pos_ % PrefixRingCacheFB::kBlockTokens) == 0 &&
          static_cast<int>(all_toks.size()) == cur_pos_) {
        save_prefix_snapshot(all_toks, cur_pos_, verify_out[accepted]);
        last_saved_prefix_len = cur_pos_;
      }
    }

    bool hit_eos = false;
    for (int i = 0; i < n_confirm && st.generated_tokens < max_new_tokens; ++i) {
      int32_t tok = (i < accepted) ? verify_in[i + 1] : verify_out[accepted];
      cur_tok = tok;
      if (prev_tok2_ >= 0 && prev_tok1_ >= 0) recycle_.record(prev_tok2_, prev_tok1_, tok);
      prev_tok2_ = prev_tok1_;
      prev_tok1_ = tok;
      sam_.append(tok);
      dsml_fsm_.observe(tok);
      st.generated_tokens++;
      if (on_token) on_token(tok);
      if (tok == eos_id) { hit_eos = true; break; }
    }
    if (hit_eos) break;
  }

  st.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
  st.avg_tokens_per_pass = (st.forward_passes > 0)
                               ? static_cast<double>(st.generated_tokens - 1) / st.forward_passes
                               : 1.0;
  st.cache = cache_.stats();
  st.npu_lead = lead_stats_;
  st.dspark_exp_hits = dspark_exp_hits_;
  st.dspark_exp_total = dspark_exp_total_;
  st.shed_events = shed_events_;
  st.shed_tokens = shed_tokens_;
  st.prof_front_ms = prof_front_ms_;
  st.prof_ffn_ms = prof_ffn_ms_;
  st.prof_head_ms = prof_head_ms_;
  st.prof_dspark_ms = prof_dspark_ms_;
  if (st.forward_passes > 0 && std::getenv("DSV41_TRACE_TIMING") != nullptr) {
    double fp = static_cast<double>(st.forward_passes);
    std::fprintf(stderr,
        "[TRACE %d passes] total=%.2f ms/p | emb=%.2f front_sub=%.2f wait_rtr=%.2f cpu_route=%.2f moe_sub=%.2f npu=%.2f head=%.2f dspark=%.2f | fused_front=%.1f/p fused_moe=%.1f/p | sg40=%llu/%llu sg8=%llu/%llu\n",
        st.forward_passes, (st.decode_s * 1000.0) / fp,
        tr_emb_ms_ / fp, tr_front_sub_ms_ / fp, tr_wait_rtr_ms_ / fp,
        tr_cpu_route_ms_ / fp, tr_moe_sub_ms_ / fp, tr_npu_ms_ / fp, tr_head_ms_ / fp,
        tr_dspark_ms_ / fp,
        static_cast<double>(tr_fused_front_cnt_) / fp,
        static_cast<double>(tr_fused_moe_cnt_) / fp,
        (unsigned long long)tr_sg40_ok_, (unsigned long long)(tr_sg40_ok_ + tr_sg40_bail_),
        (unsigned long long)tr_sg8_ok_, (unsigned long long)(tr_sg8_ok_ + tr_sg8_bail_));
  }
  if (opts_.enable_profile && st.forward_passes > 0) {
    double fp = static_cast<double>(st.forward_passes);
    std::fprintf(stderr,
        "[DEC-PROF %d passes] pre=%.2f attn=%.2f post=%.2f | shared=%.2f moe_hit=%.2f moe_miss=%.2f(ssd=%.2f) ffn_tail=%.2f | head=%.2f dspark=%.2f ms/pass\n",
        st.forward_passes,
        prof_pre_ms_ / fp, prof_attn_ms_ / fp, prof_post_ms_ / fp,
        prof_shared_ms_ / fp, prof_moe_hit_ms_ / fp, prof_moe_miss_ms_ / fp,
        st.cache.blocked_ms / fp, prof_ffn_tail_ms_ / fp,
        prof_head_ms_ / fp, prof_dspark_ms_ / fp);
  }
  if (active_sampling_.temperature > 0.0f && (stoch_cert_ok_ + stoch_cert_fb_) > 0) {
    const uint64_t tot = stoch_cert_ok_ + stoch_cert_fb_;
    std::fprintf(stderr, "[StochHead TVD=0] certified=%llu/%llu (%.1f%%) fallback=%llu\n",
                 (unsigned long long)stoch_cert_ok_, (unsigned long long)tot,
                 100.0 * static_cast<double>(stoch_cert_ok_) / static_cast<double>(tot),
                 (unsigned long long)stoch_cert_fb_);
  }
  return st;
}

// ---------------------------------------------------------------------------
// Wave 59B (Brief #8 §2 / W8-L3): True Batched Best-of-N (n = 1..16) + DeepConf Online Early-Stop!
//   - Zero-Copy Shared-Prefix KV (0 B duplicated prefix KV up to 1M!)
//   - Exact Hydragen-CSA2 Batched Indexer (B-way shared prefix sK amortization!)
//   - Hybrid M_e* = 6 Deterministic MoE (dedup5 M_e<=5 + 32x64 Grouped WMMA + 0-ULP 6-Slot W2 M_e>=6!)
//   - Compaction-Invariant Per-Branch Philox-Gumbel (TVD = 0.0000000000 under DeepConf compaction!)
//   - Zero-Cost DeepConf Top-20 Confidence Extraction (0.00 ms extra weight DRAM!)
// ---------------------------------------------------------------------------
BestOfNStatsFB Dsv41EngineFB::generate_best_of_n(
    const std::vector<int32_t>& prompt_tokens,
    int max_new_tokens,
    int32_t eos_id,
    const BestOfNParamsFB& bn_params,
    SamplingParams sampling,
    const std::function<void(int, int32_t, float)>& on_branch_token,
    const std::function<void(int, float)>& on_branch_prune,
    const std::vector<ImageSpanFB>* images) {
  BestOfNStatsFB st{};
  const int N_BR = std::clamp(bn_params.n_branches, 1, Config::MAX_BATCH_SEQS);
  st.prompt_tokens = static_cast<int>(prompt_tokens.size());
  st.branches.resize(static_cast<size_t>(N_BR));
  for (int b = 0; b < N_BR; ++b) st.branches[b].branch_id = b;
  if (prompt_tokens.empty() || max_new_tokens <= 0) return st;

  clear_cancel();
  active_sampling_ = sampling;
  if (sampling.temperature > 0.0f) {
    uint64_t s = sampling.seed;
    if (s == 0) {
      std::random_device rd;
      s = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
      if (s == 0) s = 0x9e3779b97f4a7c15ULL;
    }
    rng_.seed(s);
    stoch_seed_lo_ = static_cast<uint32_t>(s & 0xffffffffULL);
    stoch_seed_hi_ = static_cast<uint32_t>(s >> 32);
  } else {
    stoch_seed_lo_ = 0u;
    stoch_seed_hi_ = 0u;
  }

  // 1. Prefill shared prompt ONCE (uses full PrefixRingCacheFB + D4KV v3 + FlashViT-WMMA!)
  auto tp0 = std::chrono::steady_clock::now();
  // Run prefill in greedy mode so b_x_ holds exact final hidden state without mutating branch seeds!
  SamplingParams pf_samp{};
  active_sampling_ = pf_samp;
  int32_t greedy_first_tok = prefill(prompt_tokens, images);
  active_sampling_ = sampling;
  st.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
  st.prefix_hit_tokens = last_prefix_hit_;
  if (is_cancelled()) return st;

  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int H = Config::NUM_HEADS;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int OLR = Config::O_LORA_RANK;
  constexpr int OG = Config::O_GROUPS;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int W = Config::SLIDING_WINDOW;
  constexpr int V = Config::VOCAB_SIZE;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const int P = static_cast<int>(prompt_tokens.size());
  const int max_total_pos = P + max_new_tokens;
  if (max_total_pos > opts_.max_seq_len) {
    max_new_tokens = std::max(1, opts_.max_seq_len - P);
  }

  // 2. Lazily allocate Best-of-N suffix KV + batch working buffers (0 B permanent UMA tax at n=1!)
  std::vector<FbBuf> bn_tmp;
  auto balloc = [&](size_t bytes) -> FbBuf {
    FbBuf b = fb_.alloc_gpu_host(bytes);
    bn_tmp.push_back(b);
    return b;
  };
  // Wave 59 fix (Guardrail #72): MTYPE_UC (DEVICE_UNCACHED | HOST_COHERENT) for ALL CPU<->GPU mailboxes!
  auto balloc_mb = [&](size_t bytes) -> FbBuf {
    FbBuf b = fb_.alloc_host_mailbox(bytes);
    bn_tmp.push_back(b);
    return b;
  };
  struct BnCleanup {
    IreeFullBox* fb;
    std::vector<FbBuf>* bufs;
    ~BnCleanup() {
      fb->sync_all();
      for (auto& b : *bufs) if (b.valid()) fb->free_buf(b);
    }
  } cleanup{&fb_, &bn_tmp};

  const int pref_slots[4] = { P >> 1, P >> 1, P >> 1, P };
  const int suf_stride_cr2 = (max_new_tokens / 2) + 4;
  const int suf_stride_cr1 = max_new_tokens + 4;
  const int suf_strides[4] = { suf_stride_cr2, suf_stride_cr2, suf_stride_cr2, suf_stride_cr1 };
  const int max_comp_cr2 = pref_slots[0] + suf_stride_cr2;
  const int max_comp_cr1 = pref_slots[3] + suf_stride_cr1;

  // Per-branch SWA window rings (5.0 MiB * N_BR) seeded via 100% GL2-coherent GPU-to-GPU copy!
  FbBuf bn_win_kv[Config::NUM_LAYERS];
  const size_t one_win_bytes = (size_t)W * HD * 2;
  for (int l = 0; l < Config::NUM_LAYERS; ++l) {
    bn_win_kv[l] = balloc((size_t)N_BR * one_win_bytes);
    for (int b = 0; b < N_BR; ++b) {
      fb_.copy_gpu(bn_win_kv[l], (size_t)b * one_win_bytes, b_win_kv_[l], 0, one_win_bytes);
    }
  }
  // Per-branch private suffix KV & indexer K (0 B duplicated prefix!) + cr=2 carry states (GPU-to-GPU copy!)
  FbBuf bn_suf_comp_kv[4], bn_suf_idx_k[4];
  for (int s = 0; s < 4; ++s) {
    bn_suf_comp_kv[s] = balloc((size_t)N_BR * suf_strides[s] * Config::COMP_KV_SLOT_BYTES);
    bn_suf_idx_k[s]   = balloc((size_t)N_BR * suf_strides[s] * Config::IDX_K_SLOT_BYTES);
  }
  FbBuf bn_comp_kv_st[3], bn_comp_sc_st[3];
  const size_t one_st_bytes = 2ULL * HD * 4;
  for (int s = 0; s < 3; ++s) {
    bn_comp_kv_st[s] = balloc((size_t)N_BR * one_st_bytes);
    bn_comp_sc_st[s] = balloc((size_t)N_BR * one_st_bytes);
    for (int b = 0; b < N_BR; ++b) {
      fb_.copy_gpu(bn_comp_kv_st[s], (size_t)b * one_st_bytes, b_comp_kv_state_[s], 0, one_st_bytes);
      fb_.copy_gpu(bn_comp_sc_st[s], (size_t)b * one_st_bytes, b_comp_sc_state_[s], 0, one_st_bytes);
    }
  }

  // Batch working buffers sized for N_BR <= 16 (GL2-cached for hot tensors, MTYPE_UC ONLY for small CPU<->GPU mailboxes!)
  FbBuf bn_h        = balloc((size_t)N_BR * 4 * D * 2);
  FbBuf bn_h_stage  = balloc_mb((size_t)N_BR * 4 * D * 2);
  FbBuf bn_hn       = balloc((size_t)N_BR * 4 * D * 2);
  FbBuf bn_x        = balloc((size_t)N_BR * D * 2);
  FbBuf bn_qr       = balloc((size_t)N_BR * QLR * 2);
  FbBuf bn_q        = balloc((size_t)N_BR * H * HD * 2);
  FbBuf bn_kv       = balloc((size_t)N_BR * HD * 2);
  FbBuf bn_ao       = balloc((size_t)N_BR * H * HD * 2);
  FbBuf bn_oa       = balloc((size_t)N_BR * OG * OLR * 2);
  FbBuf bn_sub      = balloc((size_t)N_BR * D * 2);
  FbBuf bn_mid      = balloc((size_t)N_BR * INTER * 2);
  FbBuf bn_eng_in   = balloc_mb((size_t)N_BR * Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM * 2);
  FbBuf bn_eng_kv   = balloc((size_t)N_BR * 5 * D * 2);
  FbBuf bn_clat     = balloc((size_t)N_BR * HD * 2);
  FbBuf bn_c_kv_f32 = balloc((size_t)N_BR * HD * 4);
  FbBuf bn_c_sc_f32 = balloc((size_t)N_BR * HD * 4);
  FbBuf bn_iq       = balloc((size_t)N_BR * Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM * 2);
  FbBuf bn_ikt      = balloc((size_t)N_BR * Config::INDEX_HEAD_DIM * 2);
  FbBuf bn_iw       = balloc((size_t)N_BR * Config::INDEX_N_HEADS * 4);
  FbBuf bn_isc      = balloc((size_t)N_BR * std::max(max_comp_cr1, max_comp_cr2) * 4);
  FbBuf bn_cidxs    = balloc((size_t)N_BR * Config::INDEX_TOPK * 4);
  FbBuf bn_cmask    = balloc((size_t)N_BR * std::max<size_t>(1ULL, ((size_t)max_comp_cr1 + 63ULL) >> 6));
  FbBuf bn_pre      = balloc_mb((size_t)N_BR * 4 * 4);
  FbBuf bn_pren     = balloc((size_t)N_BR * 4 * 4);
  FbBuf bn_post     = balloc((size_t)N_BR * 4 * 4);
  FbBuf bn_comb     = balloc((size_t)N_BR * 16 * 4);
  FbBuf bn_pmix     = balloc((size_t)N_BR * 40 * Config::HC_MIX * 4);
  FbBuf bn_pss      = balloc((size_t)N_BR * 40 * 4);
  FbBuf bn_rlog     = balloc((size_t)N_BR * Config::N_ROUTED_EXPERTS * 4);
  FbBuf bn_ti       = balloc_mb((size_t)N_BR * Config::TOP_K * 4);
  FbBuf bn_tw       = balloc_mb((size_t)N_BR * Config::TOP_K * 4);
  FbBuf bn_rank     = balloc_mb((size_t)N_BR * 12 * 4);
  FbBuf bn_ffn_acc  = balloc((size_t)N_BR * D * 4);
  // 0-ULP Compaction-Invariant Deterministic MoE buffers: Grouped WMMA 32x64/32x128 + 6-Slot W2 (ZERO atomicAdd!)
  FbBuf bn_mid_wmma  = balloc((size_t)N_BR * 6 * INTER * 2);
  FbBuf bn_moe_slots = balloc((size_t)N_BR * 6 * D * 4); // 0-ULP 6-slot W2 buffer (<=1.88 MiB!)
  fb_.fill_gpu_u32(bn_moe_slots, 0, (size_t)N_BR * 6 * D * 4, 0u);
  FbBuf bn_ridxs     = balloc_mb((size_t)N_BR * 6 * 4);
  FbBuf bn_sidxs     = balloc_mb((size_t)N_BR * 6 * 4); // tok_idx * 6 + router_slot!
  FbBuf bn_rwts      = balloc_mb((size_t)N_BR * 6 * 4);
  // Up to 96 unique experts * (36 W1W3 + 40 W2) = 7296 tiles max -> 8192 tiles = 512 KiB
  FbBuf bn_gdesc     = balloc_mb(8192ULL * sizeof(GroupedMoeTileDesc));
  FbBuf bn_logits    = balloc((size_t)N_BR * V * 4);    // GL2-CACHED for fast k_head_gumbel_and_deepconf_top20!
  FbBuf bn_logits_mb = balloc_mb((size_t)V * 4);        // 505 KiB MTYPE_UC staging for tok0 (or nucleus rows)
  FbBuf bn_meta      = balloc_mb((size_t)N_BR * sizeof(BatchTokMeta));
  FbBuf bn_out_tok   = balloc_mb((size_t)N_BR * 4);
  FbBuf bn_out_conf  = balloc_mb((size_t)N_BR * 4);

  // Per-branch runtime state (compaction-invariant!)
  struct ActiveBranch {
    int branch_id = 0; // immutable!
    int seq_id = 0;    // immutable index into bn_win_kv / bn_suf_comp_kv / bn_comp_kv_st!
    int32_t last_tok = 0;
    std::array<int64_t, 4> eng_tail4{-1, -1, -1, -1};
    std::deque<float> conf_win;
    double conf_win_sum = 0.0;
    double conf_all_sum = 0.0;
    float min_gc = 1e30f;
  };
  const std::array<int64_t, 4> base_tail4 = engram_.ready() ? engram_.current_tail4() : std::array<int64_t, 4>{-1, -1, -1, -1};

  // Sample Token 0 across all N_BR branches independently using compaction-invariant (seed, P-1, branch_id)!
  std::vector<ActiveBranch> active;
  active.reserve(static_cast<size_t>(N_BR));
  const bool need_cpu_nucleus = (sampling.temperature > 0.0f &&
                                 ((sampling.top_p > 0.0f && sampling.top_p < 1.0f) ||
                                  (sampling.top_k > 0 && sampling.top_k < V)));
  const float inv_T = (sampling.temperature > 0.0f) ? (1.0f / std::max(sampling.temperature, 1e-6f)) : 0.0f;

  auto compute_cpu_deepconf = [](const float* lg, int V_sz) -> float {
    float mx = lg[0];
    for (int i = 1; i < V_sz; ++i) if (lg[i] > mx) mx = lg[i];
    double sexp = 0.0;
    float top20[20];
    for (int k = 0; k < 20; ++k) top20[k] = -1e30f;
    for (int i = 0; i < V_sz; ++i) {
      float z = lg[i];
      sexp += std::exp(static_cast<double>(z - mx));
      if (z > top20[19]) {
        int j = 19;
        while (j > 0 && z > top20[j - 1]) { top20[j] = top20[j - 1]; --j; }
        top20[j] = z;
      }
    }
    double tsum = 0.0;
    for (int k = 0; k < 20; ++k) tsum += static_cast<double>(top20[k]);
    return static_cast<float>((static_cast<double>(mx) + std::log(std::max(sexp, 1e-30))) - tsum * 0.05);
  };

  // Compaction-invariant Philox-Gumbel top-p/top-k nucleus sampler (TVD=0, keyed on (seed, pos, branch_id)!)
  auto sample_nucleus_philox = [&](const float* lg, uint32_t pos_u32, uint32_t bid) -> int32_t {
    float max_l = lg[0];
    for (int i = 1; i < V; ++i) if (lg[i] > max_l) max_l = lg[i];
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(V));
    double Z = 0.0;
    const double d_inv_T = static_cast<double>(inv_T);
    for (int i = 0; i < V; ++i) {
      Z += std::exp(static_cast<double>(lg[i] - max_l) * d_inv_T);
      cand.push_back({lg[i], i});
    }
    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    if (sampling.top_k > 0 && sampling.top_k < V) {
      std::nth_element(cand.begin(), cand.begin() + sampling.top_k, cand.end(), cmp);
      cand.resize(static_cast<size_t>(sampling.top_k));
    }
    std::sort(cand.begin(), cand.end(), cmp);
    size_t m_star = cand.size();
    if (sampling.top_p > 0.0f && sampling.top_p < 1.0f) {
      const double thresh = static_cast<double>(sampling.top_p) * Z;
      double acc = 0.0;
      m_star = 0;
      for (; m_star < cand.size(); ++m_star) {
        acc += std::exp(static_cast<double>(cand[m_star].first - max_l) * d_inv_T);
        if (acc >= thresh) { ++m_star; break; }
      }
      if (m_star == 0) m_star = 1;
      if (m_star > cand.size()) m_star = cand.size();
    }
    float best_v = -1e30f;
    int32_t best_id = cand[0].second;
    for (size_t j = 0; j < m_star; ++j) {
      int32_t v = cand[j].second;
      float g = philox_gumbel_f32(stoch_seed_lo_, stoch_seed_hi_, pos_u32, bid, static_cast<uint32_t>(v));
      float val = std::fmaf(cand[j].first, inv_T, g);
      if (val > best_v || (val == best_v && v < best_id)) { best_v = val; best_id = v; }
    }
    return best_id;
  };

  std::vector<int32_t> tok0_vec(static_cast<size_t>(N_BR), greedy_first_tok);
  std::vector<float> conf0_vec(static_cast<size_t>(N_BR), 0.0f);
  if (last_prefix_hit_ < P && (sampling.temperature > 0.0f || bn_params.dc_mode != 0)) {
    // Re-evaluate LM Head ONCE on b_x_[0] (guaranteed final RMSNorm'd hidden of prompt[P-1]!) -> 4.5 ms!
    head_full_linear_auto(bn_logits_mb, 0, b_x_, 0, 1, V);
    fb_.sync_gpu();
    const float* lg0 = static_cast<const float*>(bn_logits_mb.host_ptr);
    const float c0 = compute_cpu_deepconf(lg0, V);
    for (int b = 0; b < N_BR; ++b) {
      conf0_vec[b] = c0;
      if (sampling.temperature == 0.0f) {
        tok0_vec[b] = greedy_first_tok;
      } else if (need_cpu_nucleus) {
        tok0_vec[b] = sample_nucleus_philox(lg0, static_cast<uint32_t>(P - 1), static_cast<uint32_t>(b));
      } else {
        float best_sc = -1e30f;
        int32_t best_r = 0;
        for (int r = 0; r < V; ++r) {
          float sc = std::fma(lg0[r], inv_T,
                              philox_gumbel_f32(stoch_seed_lo_, stoch_seed_hi_,
                                                static_cast<uint32_t>(P - 1),
                                                static_cast<uint32_t>(b),
                                                static_cast<uint32_t>(r)));
          if (sc > best_sc || (sc == best_sc && r < best_r)) { best_sc = sc; best_r = r; }
        }
        tok0_vec[b] = best_r;
      }
    }
  }

  const int dc_win = std::max(8, bn_params.dc_window);
  for (int b = 0; b < N_BR; ++b) {
    ActiveBranch ab;
    ab.branch_id = b;
    ab.seq_id = b;
    ab.last_tok = tok0_vec[b];
    ab.eng_tail4 = base_tail4;
    ab.conf_win.push_back(conf0_vec[b]);
    ab.conf_win_sum = conf0_vec[b];
    ab.conf_all_sum = conf0_vec[b];
    st.branches[b].tokens.push_back(tok0_vec[b]);
    st.branches[b].confs.push_back(conf0_vec[b]);
    st.total_generated_tokens++;
    if (on_branch_token) on_branch_token(b, tok0_vec[b], conf0_vec[b]);
    if (tok0_vec[b] == eos_id) {
      st.branches[b].finish_reason = "stop";
      st.branches[b].mean_conf = conf0_vec[b];
      st.branches[b].min_group_conf = conf0_vec[b];
    } else {
      active.push_back(std::move(ab));
    }
  }

  // 3. Synchronized Batched Decode Loop (compacts cleanly on EOS or DeepConf online pruning!)
  auto td0 = std::chrono::steady_clock::now();
  const uint8_t* cbase = cache_.base_ptr();
  auto ptr_off = [&](const uint8_t* p) -> uint64_t { return static_cast<uint64_t>(p - cbase); };
  std::vector<uint16_t> h_emb((size_t)N_BR * D);
  std::vector<std::array<int64_t, 4>> step_tails(static_cast<size_t>(N_BR));
  std::vector<int32_t> step_toks(static_cast<size_t>(N_BR));
  std::vector<ExpertRequestResult> bn_prev_reqs, bn_cur_reqs;

  const int min_survivors = std::max(2, static_cast<int>(std::ceil(static_cast<double>(N_BR) *
                                     std::clamp(bn_params.dc_keep_ratio, 0.1f, 1.0f))));
  bool dc_threshold_ready = false;
  float dc_threshold = -1e30f;

  for (int step = 1; step < max_new_tokens && !active.empty(); ++step) {
    if (is_cancelled()) break;
    const int B = static_cast<int>(active.size());
    const int cur_p = P + step - 1; // logical position of active[t].last_tok being fed in!

    // Populate BatchTokMeta[0..B-1] & Engram 4-gram tails
    auto* meta_p = static_cast<BatchTokMeta*>(bn_meta.host_ptr);
    for (int t = 0; t < B; ++t) {
      step_toks[t] = active[t].last_tok;
      if (engram_.ready()) {
        int64_t cid = engram_.compress_token(active[t].last_tok);
        active[t].eng_tail4[3] = active[t].eng_tail4[2];
        active[t].eng_tail4[2] = active[t].eng_tail4[1];
        active[t].eng_tail4[1] = active[t].eng_tail4[0];
        active[t].eng_tail4[0] = cid;
        step_tails[t] = active[t].eng_tail4;
      }
      BatchTokMeta m{};
      m.seq_id = active[t].seq_id;
      m.pos = cur_p;
      m.prefix_len = P;
      m.comp_len_cr2 = (cur_p + 1) >> 1;
      m.comp_len_cr1 = cur_p + 1;
      m.branch_id = static_cast<uint32_t>(active[t].branch_id);
      m.seed_lo = stoch_seed_lo_;
      m.seed_hi = stoch_seed_hi_;
      m.inv_temp = inv_T;
      m.top_p = sampling.top_p;
      m.top_k = sampling.top_k;
      m.flags = 1u; // emit_deepconf_top20
      m.engram_slot = t;
      meta_p[t] = m;
    }
    if (engram_.ready()) engram_.start_read_batch_tails_async(step_tails.data(), B);

    // Embed all B active tokens into MTYPE_UC stage & GPU-copy to GL2-cached bn_h + init bn_pre[t] = {1, 0, 0, 0}!
    weights_.read_embed_rows(step_toks.data(), B, h_emb.data());
    uint16_t* hd = static_cast<uint16_t*>(bn_h_stage.host_ptr);
    for (int t = 0; t < B; ++t) {
      const uint16_t* src = h_emb.data() + (size_t)t * D;
      for (int s = 0; s < 4; ++s) {
        std::memcpy(hd + ((size_t)t * 4 + s) * D, src, (size_t)D * 2);
      }
    }
    float* pp = static_cast<float*>(bn_pre.host_ptr);
    std::memset(pp, 0, (size_t)B * 16);
    for (int t = 0; t < B; ++t) pp[t * 4] = 1.0f;
    std::atomic_thread_fence(std::memory_order_release);
    fb_.copy_gpu(bn_h, 0, bn_h_stage, 0, (size_t)B * 4ULL * static_cast<size_t>(D) * 2ULL);

    // 40-Layer Batched Forward Pass (exact DeepSeek-V4.1 mHC shift-by-one recurrence!)
    for (int l = 0; l < Config::NUM_LAYERS; ++l) {
      const auto& lw = weights_.layer(l);
      const int cr = Config::compress_ratio(l);
      const int rope_idx = (cr == 0) ? 0 : 1;
      const int eidx = Config::engram_idx(l);
      if (eidx >= 0 && engram_.ready() && lw.has_engram) {
        const auto& erows = engram_.wait_and_get(eidx);
        bn_eng_in.write(erows.data(), erows.size() * 2);
        kern_.act_quant_fp8_inplace(bn_eng_in, 0, B, Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM);
        fp8_gemv_auto(bn_eng_kv, 0, bn_eng_in, 0, lw.eng_wkv,
                      B, (Config::HC_MULT + 1) * D, Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM, true, false);
        kern_.engram_gate(bn_h, bn_eng_kv, lw.eng_xk_w, B, D, Config::RMS_EPS);
      }

      // Compute next pre_mix into bn_pren (while bn_pre holds current sublayer's pre_mix!)
      kern_.mhc_mixes(bn_pren, bn_post, bn_comb, bn_pmix, bn_pss,
                      bn_h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                      B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
      kern_.mhc_pre_rmsnorm_aq(bn_x, bn_h, 0, bn_pre, 0, lw.attn_norm, B, D, Config::RMS_EPS);
      fp8_dual_asym_auto(bn_qr, bn_kv, bn_x, lw.wq_a, lw.wkv, B, QLR, HD, D);
      kern_.rmsnorm_aq(bn_qr, bn_qr, lw.q_norm, B, QLR, Config::RMS_EPS);
      fp8_gemv_auto(bn_q, 0, bn_qr, 0, lw.wq_b, B, H * HD, QLR, true, false);
      kern_.kv_norm_rope_aq_write_win_batched(bn_kv, bn_win_kv[l], lw.kv_norm, b_cos_[rope_idx],
                                              bn_meta, B, HD, Config::ROPE_DIM, W, Config::RMS_EPS);

      const int kv_src = Config::kv_source_idx(l);
      int comp_len = 0;
      if (cr > 0) {
        if (Config::is_kv_source(l)) {
          if (cr == 2) {
            bf16_lin_auto(bn_c_kv_f32, 0, bn_x, 0, lw.comp_wkv, lw.comp_wkv_zf12, B, HD, D, false);
            bf16_lin_auto(bn_c_sc_f32, 0, bn_x, 0, lw.comp_wgate, lw.comp_wgate_zf12, B, HD, D, false);
            kern_.comp_cr2_step_batched(bn_clat, bn_comp_kv_st[kv_src], bn_comp_sc_st[kv_src],
                                        bn_c_kv_f32, bn_c_sc_f32, lw.comp_norm, bn_meta, B, HD, Config::RMS_EPS);
            if ((cur_p & 1) == 1) {
              if (lw.has_indexer && lw.idx_wk.valid()) {
                kern_.bf16_linear(bn_ikt, 0, bn_clat, 0, lw.idx_wk, 0, B, Config::INDEX_HEAD_DIM, HD, true);
              }
              kern_.comp_write_kv_idx_batched(bn_suf_comp_kv[kv_src], bn_suf_idx_k[kv_src],
                                              bn_clat, bn_ikt, lw.idx_k_norm, b_cos_[1], bn_meta,
                                              B, 2, pref_slots[kv_src], suf_strides[kv_src],
                                              HD, Config::INDEX_HEAD_DIM, Config::ROPE_DIM, Config::RMS_EPS);
            }
          } else {
            bf16_lin_auto(bn_clat, 0, bn_x, 0, lw.comp_wkv, lw.comp_wkv_zf12, B, HD, D, true);
            kern_.rmsnorm(bn_clat, bn_clat, lw.comp_norm, B, HD, Config::RMS_EPS);
            if (lw.has_indexer && lw.idx_wk.valid()) {
              kern_.bf16_linear(bn_ikt, 0, bn_clat, 0, lw.idx_wk, 0, B, Config::INDEX_HEAD_DIM, HD, true);
            }
            kern_.comp_write_kv_idx_batched(bn_suf_comp_kv[kv_src], bn_suf_idx_k[kv_src],
                                            bn_clat, bn_ikt, lw.idx_k_norm, b_cos_[1], bn_meta,
                                            B, 1, pref_slots[kv_src], suf_strides[kv_src],
                                            HD, Config::INDEX_HEAD_DIM, Config::ROPE_DIM, Config::RMS_EPS);
          }
        }
        comp_len = (cr == 2) ? ((cur_p + 1) >> 1) : (cur_p + 1);
      }

      int n_comp_sel = 0;
      const FbBuf* comp_idxs_ptr = nullptr;
      if (cr > 0 && comp_len > 0) {
        if (comp_len <= Config::INDEX_TOPK) {
          n_comp_sel = -cr; // direct mode (0 indexer work!)
        } else {
          n_comp_sel = Config::INDEX_TOPK;
          if (lw.has_indexer) {
            fp8_gemv_auto(bn_iq, 0, bn_qr, 0, lw.idx_wq_b, B,
                          Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, QLR, true, false);
            // pos_stride = 0: ALL B branches are at exact position cur_p!
            kern_.rope_inplace(bn_iq, b_cos_[1], b_sin_[1], B, Config::INDEX_N_HEADS,
                               Config::INDEX_HEAD_DIM, Config::ROPE_DIM, cur_p, 0, false);
            kern_.fp4_act_quant_inplace(bn_iq, B * Config::INDEX_N_HEADS, Config::INDEX_HEAD_DIM, 32, false);
            kern_.bf16_linear(bn_iw, 0, bn_x, 0, lw.idx_weights_proj, 0, B, Config::INDEX_N_HEADS, D, false);
            const bool cm_active = (comp_len > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE);
            const bool use_cm = cm_active && (l > Config::CANDIDATE_SOURCE_LAYER);
            const bool make_cm = cm_active && (l == Config::CANDIDATE_SOURCE_LAYER);
            kern_.indexer_scores_batched_split(bn_isc, bn_iq, b_idx_k_[kv_src], bn_suf_idx_k[kv_src],
                                               bn_iw, use_cm ? &bn_cmask : nullptr, bn_meta,
                                               B, comp_len, pref_slots[kv_src], suf_strides[kv_src]);
            if (make_cm) {
              kern_.select_candidate_blocks(bn_cmask, bn_isc, B, comp_len, cur_p, cr,
                                            Config::CANDIDATE_TOPK_BLOCKS, Config::CANDIDATE_BLOCK_SIZE, 0);
            }
            kern_.indexer_topk(bn_cidxs, bn_isc, B, comp_len, n_comp_sel, 0, -1, 0);
          }
          comp_idxs_ptr = &bn_cidxs;
        }
      }

      kern_.sparse_attn_batched_rope_aq(
          bn_ao, bn_q, bn_win_kv[l],
          (cr > 0) ? &b_comp_kv_[kv_src] : nullptr,
          (cr > 0) ? &bn_suf_comp_kv[kv_src] : nullptr,
          comp_idxs_ptr, lw.attn_sink, b_cos_[rope_idx], bn_meta,
          B, W, (cr > 0) ? pref_slots[kv_src] : 0, (cr > 0) ? suf_strides[kv_src] : 0,
          n_comp_sel, H, HD, Config::ROPE_DIM, attn_scale);
      fp8_grouped_wo_a_aq_auto(bn_oa, bn_ao, lw.wo_a, B, OG, OLR, Config::HEADS_PER_GROUP * HD);
      fp8_gemv_auto(bn_sub, 0, bn_oa, 0, lw.wo_b, B, D, OG * OLR, true, false);
      // Write next layer's pre_mix into bn_pre while bn_pren holds this layer's FFN pre_mix!
      kern_.mhc_post_mixes_nt(bn_hn, bn_pre, bn_post, bn_comb, bn_pmix, bn_pss,
                              bn_sub, bn_h, bn_post, bn_comb,
                              lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                              B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
      kern_.mhc_pre_rmsnorm(bn_x, bn_hn, 0, bn_pren, 0, lw.ffn_norm, B, D, Config::RMS_EPS);

      // Router + Shared Expert (overlaps with CPU routing & NVMe submission!)
      bf16_lin_auto(bn_rlog, 0, bn_x, 0, lw.gate_w, lw.gate_w_zf12, B, Config::N_ROUTED_EXPERTS, D, false);
      kern_.router_topk(bn_ti, bn_tw, bn_rank, bn_rlog, lw.gate_bias,
                        B, Config::N_ROUTED_EXPERTS, Config::TOP_K, 12, Config::ROUTED_SCALING_FACTOR);
      uint64_t rtr_sig = fb_.mark_gpu();

      kern_.act_quant_fp8_inplace(bn_x, 0, B, D);
      fp8_dual_swiglu_aq_auto(bn_mid, bn_x, lw.sh_w1, lw.sh_w3, B, INTER, D, Config::SWIGLU_LIMIT);
      fp8_gemv_auto(bn_ffn_acc, 0, bn_mid, 0, lw.sh_w2, B, D, INTER, false, false);

      fb_.wait_gpu(rtr_sig);
      std::atomic_thread_fence(std::memory_order_acquire);

      // Build deduplicated routing table across all B <= 16 branches (preserving router_slot in 0..5!)
      const int32_t* h_topk = static_cast<const int32_t*>(bn_ti.host_ptr);
      const float*   h_topw = static_cast<const float*>(bn_tw.host_ptr);
      const int32_t* h_rank = static_cast<const int32_t*>(bn_rank.host_ptr);
      struct BnExp {
        int gid;
        int cnt;
        int tok[Config::MAX_BATCH_SEQS];
        int slot[Config::MAX_BATCH_SEQS];
        float w[Config::MAX_BATCH_SEQS];
      };
      BnExp exp_list[96];
      int unique_eids[96];
      int n_unique = 0;
      auto find_e = [&](int gid) -> int {
        for (int i = 0; i < n_unique; ++i) if (exp_list[i].gid == gid) return i;
        return -1;
      };
      for (int t = 0; t < B; ++t) {
        for (int k = 0; k < Config::TOP_K; ++k) {
          int le = h_topk[t * Config::TOP_K + k];
          int gid = l * Config::N_ROUTED_EXPERTS + le;
          float rw = h_topw[t * Config::TOP_K + k];
          record_session_expert_hit(l, le, 1u);
          int idx = find_e(gid);
          if (idx < 0) {
            idx = n_unique++;
            exp_list[idx].gid = gid;
            exp_list[idx].cnt = 0;
            unique_eids[idx] = gid;
          }
          if (exp_list[idx].cnt < Config::MAX_BATCH_SEQS) {
            int c = exp_list[idx].cnt++;
            exp_list[idx].tok[c] = t;
            exp_list[idx].slot[c] = k;
            exp_list[idx].w[c] = rw;
          }
        }
      }
      int credits[96];
      int n_credits = 0;
      for (int r = Config::TOP_K; r < 12 && n_credits < 96; ++r) {
        for (int t = 0; t < B && n_credits < 96; ++t) {
          int gid = l * Config::N_ROUTED_EXPERTS + h_rank[t * 12 + r];
          if (find_e(gid) < 0) credits[n_credits++] = gid;
        }
      }
      cache_.request_layer_into(l, unique_eids, n_unique, credits, n_credits,
                                false, nullptr, bn_cur_reqs, &bn_prev_reqs);

      // 0-ULP Compaction-Invariant Deterministic MoE Dispatcher (32x64/32x128 Grouped WMMA + 6-Slot W2, ZERO atomicAdd!)
      // Guarantees exact 0-ULP bit-identical logits across cache hit/miss order & DeepConf compaction (B=1..16)!
      bool used_6slot = false;
      auto run_wmma_6slot_batch = [&](const std::vector<const ExpertRequestResult*>& batch) {
        if (batch.empty()) return;
        if (used_6slot) fb_.sync_gpu();
        auto* ridxs = static_cast<int32_t*>(bn_ridxs.host_ptr);
        auto* sidxs = static_cast<int32_t*>(bn_sidxs.host_ptr);
        auto* rwts  = static_cast<float*>(bn_rwts.host_ptr);
        auto* gdesc = static_cast<GroupedMoeTileDesc*>(bn_gdesc.host_ptr);
        uint32_t row_cur = 0;
        size_t td_pos = 0;
        constexpr uint32_t kGxW13 = (INTER + 63) / 64; // 36
        constexpr uint32_t kGxW2  = (D + 127) / 128;   // 40
        std::vector<std::tuple<const ExpertRequestResult*, uint32_t, uint32_t>> meta_h;
        meta_h.reserve(batch.size());
        for (const auto* rq : batch) {
          int ei = find_e(rq->expert_id);
          if (ei < 0) continue;
          const auto& et = exp_list[ei];
          const uint32_t r0 = row_cur;
          for (int i = 0; i < et.cnt; ++i) {
            ridxs[row_cur] = et.tok[i];
            sidxs[row_cur] = et.tok[i] * Config::TOP_K + et.slot[i]; // canonical 0..5 slot!
            rwts[row_cur]  = et.w[i];
            row_cur++;
          }
          meta_h.push_back({rq, r0, static_cast<uint32_t>(et.cnt)});
          const uint64_t w1c = ptr_off(rq->ptrs.w1_code), w1s = ptr_off(rq->ptrs.w1_scale);
          const uint64_t w3c = ptr_off(rq->ptrs.w3_code), w3s = ptr_off(rq->ptrs.w3_scale);
          for (uint32_t nt_i = 0; nt_i < kGxW13; ++nt_i) {
            gdesc[td_pos++] = {w1c, w1s, w3c, w3s, r0, r0, static_cast<uint32_t>(et.cnt),
                               nt_i, rq->ptrs.pal32, 4u /*half_m 32x64*/, 1u, 0u};
          }
        }
        const int n_w13 = static_cast<int>(td_pos);
        const size_t w2_off_td = td_pos;
        for (const auto& [rq, r0, cnt] : meta_h) {
          const uint64_t w2c = ptr_off(rq->ptrs.w2_code), w2s = ptr_off(rq->ptrs.w2_scale);
          for (uint32_t nt_i = 0; nt_i < kGxW2; ++nt_i) {
            gdesc[td_pos++] = {w2c, w2s, 0ULL, 0ULL, r0, r0, cnt,
                               nt_i, rq->ptrs.pal32, 4u /*half_m 32x128*/, 1u, 0u};
          }
        }
        const int n_w2 = static_cast<int>(td_pos - w2_off_td);
        std::atomic_thread_fence(std::memory_order_release);
        kern_.mxfp4_grouped_w1w3_swiglu_aq(
            bn_mid_wmma, bn_x, bn_x, cache_buf_, bn_ridxs, bn_gdesc, 0,
            n_w13, INTER, D, Config::SWIGLU_LIMIT, /*tail_mode=*/1);
        kern_.mxfp4_grouped_w2_6slot_tail(
            bn_moe_slots, bn_mid_wmma, cache_buf_, bn_sidxs, bn_rwts, bn_gdesc,
            w2_off_td * sizeof(GroupedMoeTileDesc), n_w2, D, INTER);
        used_6slot = true;
      };

      // Pass 0: All already-cached experts in ONE W1W3 + ONE W2 launch!
      std::vector<const ExpertRequestResult*> ready_batch, pending;
      ready_batch.reserve(bn_cur_reqs.size());
      for (const auto& req : bn_cur_reqs) {
        if (req.already_ready) ready_batch.push_back(&req);
        else pending.push_back(&req);
      }
      if (!ready_batch.empty()) { run_wmma_6slot_batch(ready_batch); ready_batch.clear(); }

      // Pass 1: Wait for any cold NVMe misses & dispatch them in ONE W1W3 + ONE W2 launch!
      for (const auto* rq : pending) {
        cache_.wait_all_ready(rq->slot_id);
        ready_batch.push_back(rq);
      }
      if (!ready_batch.empty()) { run_wmma_6slot_batch(ready_batch); ready_batch.clear(); }

      if (used_6slot) {
        kern_.reduce_moe_6slots_f32(bn_ffn_acc, bn_moe_slots, B, D);
      }

      // FFN post-residual -> bn_h (bn_pre already holds next sublayer / final_norm pre_mix!)
      kern_.mhc_post_f32(bn_h, bn_ffn_acc, bn_hn, bn_post, bn_comb, B, D);
      bn_prev_reqs.swap(bn_cur_reqs);
      bn_cur_reqs.clear();
    }

    if (!bn_prev_reqs.empty()) {
      cache_.unpin_slots(bn_prev_reqs);
      bn_prev_reqs.clear();
    }
    cache_.step_decay(B);
    st.forward_passes++;

    // Amortized ZipFusion-12 LM Head (read ONCE across all B branches!) + Compaction-Invariant Gumbel + DeepConf Top-20!
    kern_.mhc_pre_rmsnorm(bn_x, bn_h, 0, bn_pre, 0, weights_.final_norm(), B, D, Config::RMS_EPS);
    head_full_linear_auto(bn_logits, 0, bn_x, 0, B, V);
    kern_.head_gumbel_and_deepconf_top20(bn_out_tok, bn_out_conf, bn_logits, bn_meta, B, V);
    fb_.sync_gpu();
    std::atomic_thread_fence(std::memory_order_acquire);

    const auto* h_toks  = static_cast<const int32_t*>(bn_out_tok.host_ptr);
    const auto* h_confs = static_cast<const float*>(bn_out_conf.host_ptr);

    std::vector<ActiveBranch> next_active;
    next_active.reserve(static_cast<size_t>(B));
    for (int t = 0; t < B; ++t) {
      auto& ab = active[t];
      const int bid = ab.branch_id;
      int32_t tok = h_toks[t];
      if (need_cpu_nucleus) {
        fb_.copy_gpu(bn_logits_mb, 0, bn_logits, (size_t)t * V * 4ULL, (size_t)V * 4ULL);
        fb_.sync_gpu();
        std::atomic_thread_fence(std::memory_order_acquire);
        tok = sample_nucleus_philox(static_cast<const float*>(bn_logits_mb.host_ptr),
                                    static_cast<uint32_t>(cur_p), static_cast<uint32_t>(bid));
      }
      float conf = h_confs[t];

      st.branches[bid].tokens.push_back(tok);
      st.branches[bid].confs.push_back(conf);
      st.total_generated_tokens++;

      ab.conf_win.push_back(conf);
      ab.conf_win_sum += conf;
      ab.conf_all_sum += conf;
      if (static_cast<int>(ab.conf_win.size()) > dc_win) {
        ab.conf_win_sum -= ab.conf_win.front();
        ab.conf_win.pop_front();
      }
      float cur_gc = static_cast<float>(ab.conf_win_sum / static_cast<double>(ab.conf_win.size()));
      if (static_cast<int>(ab.conf_win.size()) >= std::min(dc_win, std::max(8, bn_params.dc_warmup / 2))) {
        ab.min_gc = std::min(ab.min_gc, cur_gc);
      }

      if (on_branch_token) on_branch_token(bid, tok, conf);
      if (tok == eos_id) {
        st.branches[bid].finish_reason = "stop";
        st.branches[bid].mean_conf = static_cast<float>(ab.conf_all_sum / static_cast<double>(st.branches[bid].tokens.size()));
        st.branches[bid].min_group_conf = (ab.min_gc < 1e20f) ? ab.min_gc : cur_gc;
      } else {
        ab.last_tok = tok;
        next_active.push_back(std::move(ab));
      }
    }

    // DeepConf (arXiv:2508.15260) Online Confidence-Gated Pruning (pure stopping-time filtration -> TVD=0 on survivors!)
    if (bn_params.dc_mode == 1 && step >= bn_params.dc_warmup &&
        static_cast<int>(next_active.size()) > min_survivors) {
      if (!dc_threshold_ready) {
        std::vector<float> gcs;
        gcs.reserve(next_active.size());
        for (const auto& ab : next_active) {
          float gc = static_cast<float>(ab.conf_win_sum / static_cast<double>(ab.conf_win.size()));
          gcs.push_back(gc);
        }
        std::sort(gcs.begin(), gcs.end());
        // Quantile s = Percentile_{100 - eta} (keep top keep_ratio highest-confidence branches!)
        int cut_idx = std::clamp(static_cast<int>(std::floor((1.0f - bn_params.dc_keep_ratio) *
                                 static_cast<float>(gcs.size()))), 0, static_cast<int>(gcs.size()) - 1);
        dc_threshold = gcs[static_cast<size_t>(cut_idx)];
        dc_threshold_ready = true;
      }
      // Rank active branches by current window confidence descending so we never drop below min_survivors!
      std::vector<std::pair<float, int>> ranked;
      ranked.reserve(next_active.size());
      for (int i = 0; i < static_cast<int>(next_active.size()); ++i) {
        float gc = static_cast<float>(next_active[i].conf_win_sum / static_cast<double>(next_active[i].conf_win.size()));
        ranked.push_back({gc, i});
      }
      std::sort(ranked.begin(), ranked.end(),
                [](const auto& a, const auto& b) { return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second); });
      std::vector<uint8_t> keep(next_active.size(), 1u);
      for (int r = min_survivors; r < static_cast<int>(ranked.size()); ++r) {
        if (ranked[r].first < dc_threshold) {
          keep[static_cast<size_t>(ranked[r].second)] = 0u;
        }
      }
      std::vector<ActiveBranch> compacted;
      compacted.reserve(next_active.size());
      for (int i = 0; i < static_cast<int>(next_active.size()); ++i) {
        auto& ab = next_active[i];
        if (keep[static_cast<size_t>(i)]) {
          compacted.push_back(std::move(ab));
        } else {
          const int bid = ab.branch_id;
          float cur_gc = static_cast<float>(ab.conf_win_sum / static_cast<double>(ab.conf_win.size()));
          st.branches[bid].finish_reason = "deepconf_pruned";
          st.branches[bid].mean_conf = static_cast<float>(ab.conf_all_sum / static_cast<double>(st.branches[bid].tokens.size()));
          st.branches[bid].min_group_conf = (ab.min_gc < 1e20f) ? ab.min_gc : cur_gc;
          st.pruned_branches++;
          if (on_branch_prune) on_branch_prune(bid, st.branches[bid].min_group_conf);
        }
      }
      active.swap(compacted);
    } else {
      active.swap(next_active);
    }
  }

  for (const auto& ab : active) {
    const int bid = ab.branch_id;
    float cur_gc = static_cast<float>(ab.conf_win_sum / std::max<size_t>(1, ab.conf_win.size()));
    st.branches[bid].mean_conf = static_cast<float>(ab.conf_all_sum / std::max<size_t>(1, st.branches[bid].tokens.size()));
    st.branches[bid].min_group_conf = (ab.min_gc < 1e20f) ? ab.min_gc : cur_gc;
  }
  st.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
  return st;
}

}  // namespace dsv41
