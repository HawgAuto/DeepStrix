#pragma once
#include "dsv41_config.hpp"
#include "dsml_fsm.hpp"
#include "dsv41_kernels_iree.hpp"
#include "dsv41_weights_fb.hpp"
#include "engram.hpp"
#include "expert_cache.hpp"
#include "iree_fullbox.hpp"
#include "prefix_ring.hpp"
#include "repo_sam.hpp"
#include "safetensors.hpp"

#include <csignal>
#include <cstdint>
#include <functional>
#include <list>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

// Wave 55A: Lock-free async-signal-safe SIGUSR1 request cancellation flag (cures BrokenPipe/stop_sequences burn!)
extern volatile sig_atomic_t g_dsv41_cancel_flag;

// Halogen 5.2 Online Empirical spec_cost Calibrator (16-bin confidence -> P(accept) + fast EWMA verify cost!)
struct DynamicVerifyModelFB {
  double s00 = 2.0, s01 = 4.0, s11 = 12.0;
  double y0 = 0.16, y1 = 0.36;
  double decay = 0.88; // fast adaptation from cold Turn 1 -> warm Turn 2!
  double t_draft_blocks_s = 0.004;
  double t_draft_tok_s = 0.0002;
  static constexpr int kBins = 16;
  double bin_hits[kBins] = {};
  double bin_tot[kBins] = {};
  double step_hits[5] = {};
  double step_tot[5] = {};
  bool inited = false;

  // Wave 38 (P0-6): 6-bucket AdaptiveSpecController (<1K, <4K, <16K, <64K, <256K, >=256K)
  double calibrated_m1_ms[6] = {};
  double ema_spec_ms_per_tok = 0.0;
  double ema_acc = 1.5;
  int adapt_steps = 0;
  int zero_cooldown = 0;
  int probe_rem = 0;

  static int context_bucket(int pos) {
    if (pos < 1024)   return 0;
    if (pos < 4096)   return 1;
    if (pos < 16384)  return 2;
    if (pos < 65536)  return 3;
    if (pos < 262144) return 4;
    return 5;
  }

  // Wave 49 (Brief #6 §2.2 / W6-L4): MoE-SSP-Stop Concave Horizon Controller + 0.00 ms Pre-Draft Gate!
  double pre_hits[kBins] = {};
  double pre_tot[kBins] = {};
  double t1_warm_ms = 58.0;
  double tau_miss_ms = 2.75;
  int pre_skip_cnt = 0;
  uint64_t pre_skipped_dspark = 0;
  uint64_t pre_total_dspark_checks = 0;

  void ensure_init();
  static int conf_to_bin(float conf_logit);
  static int margin_to_bin(float tgt_margin);
  void fit(double& a, double& s) const;
  double predict_verify_ms(int T, double p_hit, bool verbatim) const;
  void observe_verify(int T, double elapsed_s, double p_hit = 1.0, bool verbatim = false);
  void observe_draft(double blocks_s, double per_tok_s);
  void observe_outcome(const std::vector<float>& confs, int n_drafted, int accepted);
  void observe_pre_outcome(float tgt_margin, bool first_accepted);
  void observe_step_rate(int cur_pos, bool used_sam, bool ran_dspark, int accepted, double step_ms);
  int adaptive_k_cap(int cur_pos, int max_k);
  bool should_run_dspark(float tgt_margin, double p_hit, int max_k);
  int choose_n(const std::vector<float>& confs, const std::vector<float>& margins, double p_hit = 1.0);
  int choose_sam_k(int mlen, bool is_repo, int max_k, double p_hit) const;
};

// Wave 38 + 58B: Configurable Deep-SAM Reverse-Chain Suffix Matcher (128K = 3.0 MiB, 1M = 13.5 MiB!)
class SuffixDrafterFB {
 public:
  static constexpr uint32_t WIN_CAP = 1U << 16;    // 65,536 recent window for 3/4-grams
  static constexpr uint32_t WIN_MASK = WIN_CAP - 1;
  static constexpr uint32_t HT_CAP = 1U << 17;     // 131,072 buckets (512 KiB)
  static constexpr uint32_t HT_MASK = HT_CAP - 1;
  static constexpr int MAX_PROBES = 16;

  explicit SuffixDrafterFB(uint32_t ring_cap_pow2 = (1U << 20), uint32_t ht5_cap_pow2 = (1U << 20))
      : ring_cap_(ring_cap_pow2), ring_mask_(ring_cap_pow2 - 1u),
        ht5_cap_(ht5_cap_pow2), ht5_mask_(ht5_cap_pow2 - 1u),
        tokens_(ring_cap_pow2, -1), prev5_(ring_cap_pow2, -1), head5_(ht5_cap_pow2, -1),
        prev4_(WIN_CAP, -1), head4_(HT_CAP, -1),
        prev3_(WIN_CAP, -1), head3_(HT_CAP, -1) {}
  void reset() {
    std::fill(head5_.begin(), head5_.end(), -1);
    std::fill(head4_.begin(), head4_.end(), -1);
    std::fill(head3_.begin(), head3_.end(), -1);
    len_ = 0;
  }
  void append(int32_t tok);
  int32_t len() const { return len_; }
  uint32_t capacity() const { return ring_cap_; }
  int32_t token_at(int32_t pos) const {
    if (pos < 0 || pos >= len_ || (len_ - pos) > static_cast<int32_t>(ring_cap_)) return -1;
    return tokens_[static_cast<uint32_t>(pos) & ring_mask_];
  }
  int copy_tail(int32_t* dst, int max_n) const {
    int n = std::min({max_n, len_, static_cast<int>(ring_cap_)});
    for (int i = 0; i < n; ++i) {
      dst[i] = tokens_[static_cast<uint32_t>(len_ - n + i) & ring_mask_];
    }
    return n;
  }
  std::vector<int32_t> propose(int max_len, int* out_match_len = nullptr) const;
  // Graft Regime 3: find verbatim suffix continuation matching the tail of (history + extra_prefix)!
  std::vector<int32_t> propose_with_suffix(const int32_t* extra, int extra_len, int max_len,
                                           int* out_match_len = nullptr) const;

 private:
  static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
  }
  static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) {
    uint64_t h = (static_cast<uint64_t>(a) * 1000003ULL) ^
                 (static_cast<uint64_t>(b) * 1000033ULL) ^
                 (static_cast<uint64_t>(c) * 1000037ULL);
    return static_cast<uint32_t>((h ^ (h >> 32)) & HT_MASK);
  }
  static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t h = (static_cast<uint64_t>(a) * 1000003ULL) ^
                 (static_cast<uint64_t>(b) * 1000033ULL) ^
                 (static_cast<uint64_t>(c) * 1000037ULL) ^
                 (static_cast<uint64_t>(d) * 1000039ULL);
    return static_cast<uint32_t>((h ^ (h >> 32)) & HT_MASK);
  }
  inline uint32_t hash5(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e) const {
    uint64_t h = mix64(static_cast<uint64_t>(static_cast<uint32_t>(a)) ^
                       (static_cast<uint64_t>(static_cast<uint32_t>(b)) << 17)) ^
                 mix64((static_cast<uint64_t>(static_cast<uint32_t>(c)) << 3) ^
                       (static_cast<uint64_t>(static_cast<uint32_t>(d)) << 23) ^
                       (static_cast<uint64_t>(static_cast<uint32_t>(e)) << 41));
    return static_cast<uint32_t>(h & ht5_mask_);
  }
  uint32_t ring_cap_ = 1U << 20;
  uint32_t ring_mask_ = (1U << 20) - 1u;
  uint32_t ht5_cap_ = 1U << 20;
  uint32_t ht5_mask_ = (1U << 20) - 1u;
  std::vector<int32_t> tokens_;
  std::vector<int32_t> prev5_;
  std::vector<int32_t> head5_;
  std::vector<int32_t> prev4_;
  std::vector<int32_t> head4_;
  std::vector<int32_t> prev3_;
  std::vector<int32_t> head3_;
  int32_t len_ = 0;
};

// Wave 58B (Brief #8 §1 / W8-L7): Tiered <=37.5 MiB Deep-SAM Session LRU Pool (8 x 128K + 1 x 1M, 0 B VRAM!)
// Eliminates O(N) rebuild on interleaved multi-session switches -> O(1) delta-append (257x-3,976x faster)!
class DeepSamPoolFB {
 public:
  static constexpr int kNumStdSlots = 8;
  static constexpr int kLargeSlotIdx = kNumStdSlots; // index 8 = 1M slot
  static constexpr int kTotalSlots = kNumStdSlots + 1;

  DeepSamPoolFB();
  void clear_all();
  // Select session slot by Block-0 lineage key and O(1) delta-append ONLY new suffix tokens!
  // Returns number of delta tokens appended (0..n; == n on cold miss, << n on warm session switch!).
  int activate_session(const std::vector<int32_t>& prompt_tokens,
                       const std::vector<Blake3Hash128>& bhashes);

  void reset() { slots_[active_idx_].sam.reset(); slots_[active_idx_].synced_blks = 0; }
  void append(int32_t tok) { slots_[active_idx_].sam.append(tok); }
  int32_t len() const { return slots_[active_idx_].sam.len(); }
  int copy_tail(int32_t* dst, int max_n) const { return slots_[active_idx_].sam.copy_tail(dst, max_n); }
  std::vector<int32_t> propose(int max_len, int* out_match_len = nullptr) const {
    return slots_[active_idx_].sam.propose(max_len, out_match_len);
  }
  std::vector<int32_t> propose_with_suffix(const int32_t* extra, int extra_len, int max_len,
                                           int* out_match_len = nullptr) const {
    return slots_[active_idx_].sam.propose_with_suffix(extra, extra_len, max_len, out_match_len);
  }
  uint64_t delta_hits() const { return delta_hits_; }
  uint64_t full_rebuilds() const { return full_rebuilds_; }

 private:
  struct Slot {
    SuffixDrafterFB sam;
    Blake3Hash128 root_hash{};
    Blake3Hash128 last_blk_hash{};
    int32_t synced_blks = 0;
    uint64_t lru_tick = 0;
    bool valid = false;
    Slot(uint32_t rcap, uint32_t hcap) : sam(rcap, hcap) {}
  };
  std::vector<Slot> slots_;
  int active_idx_ = 0;
  uint64_t tick_ = 1;
  uint64_t delta_hits_ = 0;
  uint64_t full_rebuilds_ = 0;
};

// Wave 35B: Token Recycling (arXiv:2408.08696) <1 MB verified bigram/trigram transition table (100% TVD=0!)
class RecycleTableFB {
 public:
  static constexpr uint32_t CAP = 65536;
  static constexpr uint32_t MASK = CAP - 1;
  struct Entry {
    int32_t prev2 = -1;
    int32_t prev1 = -1;
    int32_t next_tok = -1;
    uint16_t hits = 0;
  };
  RecycleTableFB() : tab_(CAP) {}
  void reset() { for (auto& e : tab_) e = Entry{}; }
  void record(int32_t prev2, int32_t prev1, int32_t next_tok) {
    uint32_t h = hash2(prev2, prev1);
    auto& e = tab_[h];
    if (e.prev2 == prev2 && e.prev1 == prev1 && e.next_tok == next_tok) {
      if (e.hits < 65000) e.hits++;
    } else {
      e.prev2 = prev2;
      e.prev1 = prev1;
      e.next_tok = next_tok;
      e.hits = 1;
    }
  }
  int32_t lookup(int32_t prev2, int32_t prev1, uint16_t min_hits = 2) const {
    const auto& e = tab_[hash2(prev2, prev1)];
    if (e.prev2 == prev2 && e.prev1 == prev1 && e.hits >= min_hits) return e.next_tok;
    return -1;
  }

 private:
  static inline uint32_t hash2(int32_t a, int32_t b) {
    uint64_t h = (static_cast<uint64_t>(a) * 1000003ULL) ^ (static_cast<uint64_t>(b) * 1000033ULL);
    return static_cast<uint32_t>((h ^ (h >> 32)) & MASK);
  }
  std::vector<Entry> tab_;
};

struct LeadRecallStats {
  uint64_t hits[5] = {};
  uint64_t total[5] = {};
  uint64_t npu_dispatches = 0;
};

struct GenerateStatsFB {
  int prompt_tokens = 0;
  int generated_tokens = 0;
  int forward_passes = 0;
  double prefill_s = 0.0;
  double decode_s = 0.0;
  double avg_tokens_per_pass = 1.0;
  CacheStats cache{};
  LeadRecallStats npu_lead{};
  uint64_t dspark_exp_hits = 0;
  uint64_t dspark_exp_total = 0;
  uint64_t total_verify_T = 0;
  uint64_t total_accepted = 0;
  uint64_t shed_events = 0;
  uint64_t shed_tokens = 0;
  int prefix_hit_tokens = 0;
  double prof_front_ms = 0.0;
  double prof_ffn_ms = 0.0;
  double prof_head_ms = 0.0;
  double prof_dspark_ms = 0.0;
};

// Official DeepSeek-V4.1 sampling parameters (CLI default: temp=0 greedy; OpenAI/Anthropic server default: temp=1.0, top_p=1.0)
struct SamplingParamsFB {
  float temperature = 0.0f; // 0.0 = certified lossless greedy argmax; >0 = exact TVD=0 stochastic sampling
  float top_p = 1.0f;       // Nucleus sampling threshold (DeepSeek recommended default: 1.0)
  int top_k = 0;            // 0 = disabled
  uint64_t seed = 0;        // 0 = random_device seed
};

// Wave 59B (Brief #8 §2 / W8-L3): Best-of-N Parallel Thinking & DeepConf Online Early-Stop!
struct BestOfNParamsFB {
  int n_branches = 1;       // 1..16 concurrent shared-prefix branches
  int dc_mode = 0;          // 0=off, 1=deepconf_online (arXiv:2508.15260, TVD=0 on survivors!)
  float dc_keep_ratio = 0.25f; // target surviving fraction (safety floor >= max(2, ceil(n*keep_ratio)))
  int dc_window = 128;      // sliding window W for group confidence gc_i
  int dc_warmup = 64;       // warmup steps before calibrating quantile threshold s
};

struct BestOfNBranchResultFB {
  int branch_id = 0;
  std::vector<int32_t> tokens;
  std::vector<float> confs;
  float min_group_conf = 0.0f;
  float mean_conf = 0.0f;
  std::string finish_reason = "length"; // "stop", "length", "deepconf_pruned"
};

struct BestOfNStatsFB {
  int prompt_tokens = 0;
  int prefix_hit_tokens = 0;
  int total_generated_tokens = 0;
  int forward_passes = 0;
  int pruned_branches = 0;
  double prefill_s = 0.0;
  double decode_s = 0.0;
  std::vector<BestOfNBranchResultFB> branches;
};

// Wave 47: Native Lossless Vision image span for multimodal prefill!
struct ImageSpanFB {
  int start_pos = 0; // token index in prompt_tokens where [IMAGE_START] begins
  int n_vit_h = 0;
  int n_vit_w = 0;
  int n_llm_h = 0;
  int n_llm_w = 0;
  std::vector<uint16_t> patches_bf16; // [n_vit_h * n_vit_w * 588] BF16
};

class Dsv41EngineFB {
 public:
  struct Options {
    std::string model_dir;
    std::string build_dir = "build";
    std::string engram_meta_path;
    std::vector<std::string> packed_dirs;
    double cache_gib = 0.0;
    double min_headroom_gib = 10.0;  // Safety RAM headroom (GiB); set 0 to disable clamping
    size_t engram_cache_mib = 1024;  // O(1) BF16 Engram (PLE) LRU cache size in MiB (e.g. 1024 or 2048)
    int max_seq_len = 8192;
    int io_qd = 64;
    bool enable_npu = true;
    bool enable_npu_router = true;
    bool enable_npu_prefill = false; // opt-in via --npu-prefill; NPU defaults to 5-layer router lookahead (400 MiB, 94 GiB cache!)
    int npu_look_leads = 2; // prefetch l+1 .. l+npu_look_leads (1..5)
    int npu_router_stride = 1; // 1 = fire 5-layer NPU router EVERY layer, 2 = even layers only
    float npu_margin_d1 = 0.0f; // score margin above 7th expert required to prefetch at d+1
    float npu_margin_d2 = 0.05f; // score margin above 7th expert required to prefetch at d+2+
    bool enable_prefetch = true;
    bool enable_dspark = true;
    bool enable_dspark_slab = true; // Zero-Sync GPU-Direct 384-expert DSpark slab (1 sync total, 100% hit!)
    bool dspark_demand_load = false; // if true, load missing DSpark experts on demand (100% draft accuracy!)
    int dspark_max_k = Config::DSPARK_BLOCK_SIZE; // cap max draft tokens verified per step (1..5)
    bool enable_dspark_shortlist = true; // ERNIE 65536-vocab draft shortlist (2x faster DSpark head+Markov, 100% lossless!)
    bool enable_dynamic_verify = true;
    bool enable_spec_shed = false; // opt-in mid-pass shedding (--spec-shed)
    int spec_miss_budget = 6;     // Max cold SSD misses allowed per draft token across 40 layers
    bool enable_prefix_cache = true;
    size_t prefix_cache_mib = 512;
    std::string kv_cache_dir;     // Optional NVMe Tier-2 persistent KV prefix cache dir
    std::string load_hot_experts; // Optional persistent warm-backbone boot preload file
    std::string save_hot_experts; // Optional save top 2Q Am experts on shutdown
    std::string repo_tokens_file; // Wave 49: Optional Repo-SAM 2M-token binary index (<=40 MiB CPU RAM, 0 B VRAM!)
    bool enable_profile = false;
    bool enable_deep_sam = true;
    bool enable_head_screen = true;
    bool enable_cmd_graphs = true;
    bool enable_vision = false; // preload ~929 MiB BF16 ViT+Aligner at boot (else lazy-loaded on first image!)
    int prefill_chunk_size = 16384;
  };

  using SamplingParams = SamplingParamsFB;

  Dsv41EngineFB() = default;
  ~Dsv41EngineFB();
  Dsv41EngineFB(const Dsv41EngineFB&) = delete;
  Dsv41EngineFB& operator=(const Dsv41EngineFB&) = delete;

  void init(const Options& opts);
  void shutdown();
  void reset_kv();
  size_t save_hot_experts(const std::string& path, int max_count = 0) const;

  void set_dsml_tools(std::vector<DsmlToolSpec> tools) { dsml_fsm_.set_tools(std::move(tools)); }
  bool load_repo_sam(const std::string& bin_path) { return repo_sam_.load_binary_file(bin_path); }
  bool pin_last_prefix(int ttl_seconds = 300) { return prefix_cache_.pin_last_leaf(ttl_seconds); }
  // Wave 58A+58B: Pre-warm ExpertCache from a queued session's 10.1 KiB PrefixLeafState manifest!
  int prewarm_leaf_prefix(const std::vector<int32_t>& prompt_tokens, int max_experts = 512);
  PrefixCacheStatsFB prefix_cache_stats() const { return prefix_cache_.stats(); }
  static inline bool is_cancelled() noexcept { return g_dsv41_cancel_flag != 0; }
  static inline void clear_cancel() noexcept { g_dsv41_cancel_flag = 0; }

  int32_t prefill(const std::vector<int32_t>& prompt_tokens,
                  const std::vector<ImageSpanFB>* images = nullptr);
  GenerateStatsFB generate(
      const std::vector<int32_t>& prompt_tokens,
      int max_new_tokens,
      int32_t eos_id,
      const std::function<void(int32_t)>& on_token = nullptr,
      SamplingParams sampling = {},
      const std::vector<ImageSpanFB>* images = nullptr);

  // Wave 59B: Batched Best-of-N (n=1..16) with Zero-Copy Shared-Prefix Hydragen-CSA2,
  // 0-ULP Hybrid M_e*=6 MoE, Compaction-Invariant Philox-Gumbel, & DeepConf Online Early-Stop!
  BestOfNStatsFB generate_best_of_n(
      const std::vector<int32_t>& prompt_tokens,
      int max_new_tokens,
      int32_t eos_id,
      const BestOfNParamsFB& bn_params,
      SamplingParams sampling = {},
      const std::function<void(int /*branch_id*/, int32_t /*tok*/, float /*conf*/)>& on_branch_token = nullptr,
      const std::function<void(int /*branch_id*/, float /*min_gc*/)>& on_branch_prune = nullptr,
      const std::vector<ImageSpanFB>* images = nullptr);

  void forward_decode(const int32_t* tokens, int T, int start_pos,
                      std::vector<int32_t>& out_next_tokens,
                      bool allow_spec_shed = false);

 private:
  void alloc_runtime_buffers();
  void free_runtime_buffers();
  void build_rope_tables();
  void build_head_screen();

  void run_layer_front(int l, int T, int start_pos);
  void run_layer_ffn_decode(int l, int& T, int start_pos, bool allow_shed = false,
                            int* spec_misses = nullptr, bool from_supergraph_bail = false);
  // Wave 46A + 53C: Adaptive WarmSuperGraph40L (<=512) + 5x8L + Long-Ctx WarmSuperGraph (1K..1M)!
  void emit_super_layer_t1(int l, bool long_ctx = false);
  iree_hal_command_buffer_t* build_super_chunk_t1(int l0, int l1, bool with_head, bool acquire_host,
                                                  bool long_ctx = false);
  bool run_supergraph_t1(int start_pos, std::vector<int32_t>& out_next_tokens, bool with_head);
  bool run_supergraph_long_t1(int start_pos, std::vector<int32_t>& out_next_tokens, bool with_head);
  int32_t prefill_layerwise(const std::vector<int32_t>& prompt_tokens, int init_pos = 0,
                            int snap_pos = 0, const std::vector<int32_t>* full_prompt_for_snap = nullptr,
                            const std::vector<ImageSpanFB>* images = nullptr);
  void encode_image_bf16(const ImageSpanFB& img, std::vector<uint16_t>& out_aligned_bf16);
  static Blake3Hash128 image_digest(const ImageSpanFB& img);
  static std::vector<int32_t> build_prefix_hash_keys(const std::vector<int32_t>& prompt_tokens,
                                                     const std::vector<ImageSpanFB>* images);
  int32_t prefill_layer_first(const std::vector<int32_t>& prompt_tokens, int init_pos = 0);
  void save_prefix_snapshot(const std::vector<int32_t>& prompt_tokens, int prefix_len, int32_t next_tok,
                            const std::vector<ImageSpanFB>* images_to_demote = nullptr);
  void restore_prefix_snapshot(const PrefixLeafState& leaf);
  void demote_vision_after_kv_commit(const std::vector<ImageSpanFB>* images);
  void fill_session_manifest(ExpertWorkingSetManifest& out) const;
  void merge_session_manifest(const ExpertWorkingSetManifest& m);
  inline void record_session_expert_hit(int layer, int local_e, uint16_t weight = 1u) noexcept {
    if (layer >= 0 && layer < Config::NUM_LAYERS && local_e >= 0 && local_e < Config::N_ROUTED_EXPERTS) {
      uint32_t v = static_cast<uint32_t>(session_exp_hits_[layer][local_e]) + weight;
      session_exp_hits_[layer][local_e] = static_cast<uint16_t>(v > 65000u ? 65000u : v);
    }
  }
  void seed_dspark_kv(const FbBuf& main_hiddens_3d, int count, int start_pos, int mh_row_off = 0);
  void draft_dspark(int32_t last_token, int main_pos, int n_max,
                    std::vector<int32_t>& draft_tokens,
                    std::vector<float>& confs,
                    std::vector<float>& margins);

  // Zero-copy GPU+NPU concurrent FP8/INT8 linear for prefill (M >= 512)
  void run_fullbox_linear(const FbBuf& dst, const FbBuf& x,
                          const Fp8LinearFB& gpu_w, const NpuPackedLinearFB& npu_w,
                          const FbKernel& npu_k, int M, int N, int K, bool out_bf16, int M_npu);

  // Zero-GPU-contention 32-core AIE2P 5-layer lookahead router dispatch & drain (+ next-pass L0..L2 lookahead!)
  bool should_use_npu_lookahead(int T) const;
  void launch_npu_router5(int start_l, int T);
  void launch_npu_next_pass_lookahead(const int32_t* toks, int T);
  void drain_npu_router5(int T);
  void update_affinity(int layer, const int* cur_local_eids, int n_eids);

  Options opts_{};
  IreeFullBox fb_;
  FullBoxKernels kern_;
  CheckpointIndex ckpt_;
  ModelWeightsFB weights_;
  ExpertCache cache_;
  FbBuf cache_buf_; // zero-copy HOST_POINTER import of ExpertCache mmap(2M THP)!
  EngramReader engram_;
  PrefixRingCacheFB prefix_cache_;
  // Wave 55B: 128 MiB BLAKE3-128 Content-Addressed Vision Embedding Cache (0.00 ms ViT on Turn 2+!)
  struct VisionCacheEntry {
    std::vector<uint16_t> aligned_bf16;
    std::list<Blake3Hash128>::iterator lru_it;
  };
  static constexpr size_t kVisionCacheMaxBytes = 128ULL << 20;
  std::unordered_map<Blake3Hash128, VisionCacheEntry, Blake3Hash128Hasher> vision_cache_;
  std::list<Blake3Hash128> vision_lru_;
  size_t vision_cache_bytes_ = 0;
  DynamicVerifyModelFB dvm_;
  DeepSamPoolFB sam_;
  RecycleTableFB recycle_;
  DsmlTagDispatchFSM dsml_fsm_;
  int32_t prev_tok2_ = -1;
  int32_t prev_tok1_ = -1;
  uint32_t miss_desc_ring_ = 0;
  double committed_headroom_gib_ = 16.0;
  std::vector<uint16_t> dspark_noise_emb_; // cached embed[DSPARK_NOISE_TOKEN_ID] (10 KiB)

  static constexpr int kMaxDecT = 8;

  // Reusable libiree command buffers ("FullBox Graphs")
  iree_hal_command_buffer_t* cmd_pre_[Config::NUM_LAYERS][kMaxDecT] = {};
  iree_hal_command_buffer_t* cmd_post_[Config::NUM_LAYERS][kMaxDecT] = {};
  iree_hal_command_buffer_t* cmd_front_fused_[Config::NUM_LAYERS][kMaxDecT][2] = {}; // [0]=short-ctx, [1]=long-ctx
  iree_hal_command_buffer_t* cmd_shared_[Config::NUM_LAYERS][kMaxDecT] = {};
  iree_hal_command_buffer_t* cmd_ffn_tail_[Config::NUM_LAYERS][kMaxDecT] = {};
  iree_hal_command_buffer_t* cmd_moe_tail_t1_[Config::NUM_LAYERS][2] = {};
  iree_hal_command_buffer_t* cmd_moe_tail_dedup_[Config::NUM_LAYERS][kMaxDecT][2] = {};
  uint64_t gpu_acquired_gen_ = 0;
  iree_hal_command_buffer_t* cmd_head_[kMaxDecT] = {};
  iree_hal_command_buffer_t* cmd_seed_dspark_[kMaxDecT] = {};
  iree_hal_command_buffer_t* cmd_dspark_pre_[Config::NUM_DRAFT_LAYERS] = {};
  iree_hal_command_buffer_t* cmd_dspark_post_[Config::NUM_DRAFT_LAYERS] = {};
  iree_hal_command_buffer_t* cmd_dspark_all_[Config::DSPARK_BLOCK_SIZE][2] = {}; // [take-1][v_short]
  // Wave 46A + 53C: WarmSuperGraph40L [with_head] + 5x8L [chunk][wh][acq] + 9 Long-Ctx Super-Chunks [range][wh][acq]
  iree_hal_command_buffer_t* cmd_super_40L_[2] = {};
  iree_hal_command_buffer_t* cmd_super_8L_[5][2][2] = {};
  iree_hal_command_buffer_t* cmd_super_long_[9][2][2] = {};
  uint64_t last_rtr_sig_ = 0;
  uint8_t recent_miss_ring_[16] = {};
  int recent_miss_pos_ = 0;
  int recent_miss_sum_ = 0;
  float ewma_miss_rate_ = 0.0f;  // Raw misses/layer EWMA (for NPU & SuperGraph gates)
  float ewma_miss_frac_ = 0.0f;  // Fractional miss rate in [0, 1] (for DVM & MoE-SSP-Stop!)
  int npu_layers_seen_ = 0;
  SamplingParams active_sampling_{};
  std::mt19937_64 rng_{};
  uint32_t stoch_seed_lo_ = 0;
  uint32_t stoch_seed_hi_ = 0;
  uint32_t stoch_pass_id_ = 0;
  uint64_t stoch_cert_ok_ = 0;
  uint64_t stoch_cert_fb_ = 0;
  std::vector<float> sample_probs_;
  int32_t sample_logits_tvd0(const float* logits, int V, int32_t exclude_tok = -1,
                             float* out_query_prob = nullptr, int32_t query_tok = -1);
  int32_t sample_logits_philox_gumbel(const float* logits, int V, int tok_idx, uint32_t pass_id);
  void run_certified_stochastic_head(int T, std::vector<int32_t>& out_tokens, uint32_t base_pos);
  // Wave 46B-1: Auto-dispatch raw BF16 or 100% lossless ZipFusion-12 BF16!
  void bf16_lin_auto(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                     const FbBuf& raw_w, const Bf16Zf12FB& zf_w,
                     int M, int N, int K, bool out_bf16);
  void head_argmax_auto(int T);
  void head_gumbel_auto(int T, float inv_T, uint32_t pass_id);
  void head_eval_subset_auto(int T, int max_n, int cand_stride);
  void head_full_linear_auto(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off, int T, int N);
  // Wave 46B-2: Auto-dispatch raw FP8 or 100% lossless Huff-8b u16-Ballot FP8!
  const FbBuf& fp8_get_raw_w(const Fp8LinearFB& lin, size_t scratch_off = 0);
  void fp8_gemv_auto(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                     const Fp8LinearFB& lin, int T, int N, int K, bool out_bf16, bool accum_y);
  void fp8_dual_asym_auto(const FbBuf& y0, const FbBuf& y1, const FbBuf& x,
                          const Fp8LinearFB& l0, const Fp8LinearFB& l1, int T, int N0, int N1, int K);
  void fp8_grouped_wo_a_aq_auto(const FbBuf& y, const FbBuf& o, const Fp8LinearFB& lin,
                                int T, int groups, int out_per_group, int in_per_group);
  void fp8_dual_swiglu_noaq_t1_auto(const FbBuf& mid, const FbBuf& x,
                                    const Fp8LinearFB& l1, const Fp8LinearFB& l3, int N, int K, float limit);
  void fp8_dual_swiglu_aq_auto(const FbBuf& mid, const FbBuf& x,
                               const Fp8LinearFB& l1, const Fp8LinearFB& l3, int T, int N, int K, float limit);
  void fp8_k2304_prolaq_t1_auto(const FbBuf& y, const FbBuf& x, const Fp8LinearFB& lin, int N);
  void fp8_wmma_auto(const FbBuf& y, size_t y_off, const FbBuf& x, size_t x_off,
                     const Fp8LinearFB& lin, int M, int N, int K, bool out_bf16, bool accum_y,
                     int x_stride = 0, int y_stride = 0);
  void fp8_grouped_wo_a_wmma_auto(const FbBuf& y, const FbBuf& o, const Fp8LinearFB& lin,
                                  int T, int groups, int out_per_group, int in_per_group,
                                  int x_stride = 0, int y_stride = 0, size_t y_off = 0);
  void fp8_wmma_w1w3_swiglu_aq_auto(const FbBuf& mid, const FbBuf& x,
                                    const Fp8LinearFB& l1, const Fp8LinearFB& l3,
                                    int M, int N, int K, float limit);
  std::vector<ExpertRequestResult> prev_layer_reqs_;
  std::vector<ExpertRequestResult> cur_layer_reqs_;

  // Indirect GPU-side decode position slots: [0]=decode start_pos, [1]=seed_dspark pos, [2]=draft_dspark main_pos
  FbBuf b_cur_pos_;
  // Wave 46A: 960 KiB MALL cache directory + MTYPE_UC bailout & warm-pass replay mailboxes
  struct alignas(64) SuperGraphBailState {
    uint32_t failed = 0;
    uint32_t fail_layer = 0;
    uint32_t miss_mask = 0;
    uint32_t layers_done = 0;
    int32_t  _pad[12] = {};
  };
  static_assert(sizeof(SuperGraphBailState) == 64, "SuperGraphBailState must be 64 B");
  FbBuf b_cache_meta_;    // [40 * 384] DeviceExpertMeta = 960 KiB
  FbBuf b_bail_gpu_;      // 64 B in GL2-cached alloc_g (100% on-die GL2 broadcast hit for s_load_b32 glc!)
  FbBuf b_bail_state_;    // 64 B in pool_host_mailbox_ (MTYPE_UC, written ONLY on bailout -> 0 GL2 flush!)
  FbBuf b_pass_eids_;     // [40 * 6] int32 in pool_host_mailbox_ (MTYPE_UC)
  FbBuf b_pass_credits_;  // [40 * 6] int32 in pool_host_mailbox_ (MTYPE_UC)

  // RoPE tables
  FbBuf b_cos_[2], b_sin_[2];

  // KV caches
  FbBuf b_win_kv_[Config::NUM_LAYERS];
  FbBuf b_comp_kv_[4], b_idx_k_[4], b_idx_bmw_[4];
  int bmw_valid_slots_[4] = {0, 0, 0, 0};
  FbBuf b_bmw_ub_, b_bmw_seed_, b_bmw_surv_;
  FbBuf b_comp_kv_state_[3], b_comp_sc_state_[3];
  FbBuf b_comp_kv_snap_[3], b_comp_sc_snap_[3];
  int comp_partial_len_[3] = {0, 0, 0};
  FbBuf b_mtp_win_kv_[Config::NUM_DRAFT_LAYERS];

  // Decode working buffers
  FbBuf b_h_, b_h_next_, b_x_, b_x_aq_, b_qr_, b_q_, b_kv_, b_attn_o_, b_oa_, b_sub_, b_mid_;
  FbBuf b_eng_in_, b_eng_in_l14_, b_eng_kv_, b_comp_lat_, b_idx_q_, b_idx_k_tmp_, b_idx_w_, b_idx_scores_;
  FbBuf b_comp_idxs_, b_cand_mask_;
  FbBuf b_pre_, b_pre_next_, b_post_, b_comb_, b_mhc_pmix_, b_mhc_pss_;
  FbBuf b_gate_, b_up_, b_gate_batch_, b_up_batch_, b_mid_batch_, b_batch_desc_;
  FbBuf b_ffn_acc_, b_rlogits_, b_topk_w_, b_topk_idx_, b_rank_idx_, b_logits_, b_argmax_;
  FbBuf b_lrl_, b_lti_, b_ltw_, b_lrank_;
  // Wave 57A (Brief #7.5.2): Strictly disjoint Shadow L+1 Lookahead Probe scratch (0 mutation to live state!)
  FbBuf b_probe_h_, b_probe_x_, b_probe_pre_, b_probe_post_, b_probe_comb_, b_probe_pmix_, b_probe_pss_;

  // Certified 6-bit multi-row output head screen
  FbBuf b_head_lo4_, b_head_hi2_, b_head_sc_, b_head_err_;
  FbBuf b_head_bounds_, b_head_cands_, b_head_cnt_;
  FbBuf b_zf12_scratch_; // 5 MiB reusable prefill decompress scratch for gate_w / comp_wkv / comp_wgate!
  FbBuf b_fp8_scratch_;  // 42 MiB reusable prefill decompress scratch for Huff-8b FP8 WMMA!
  FbBuf b_fp8_scratch_hi_; // Non-owning view into b_fp8_scratch_ + 16 MiB for dual sh_w1 + sh_w3!
  const void* last_fp8_decomp_buf_ = nullptr;
  bool head_screen_ready_ = false;

  // DSpark buffers + Q4 Markov head + FrSpec-32K/16K+512dyn + Zero-Sync 384-expert Slab!
  FbBuf b_main_hiddens_, b_mtp_h_, b_mtp_main_x_, b_mtp_logits_;
  FbBuf b_mtp_toks_, b_mtp_margins_, b_mtp_confs_;
  FbBuf b_mkv_q4_, b_mkv_sc_;
  FbBuf b_frspec_dyn_ids_; // [512] int32 dynamic prompt tail IDs (2 KiB, 0 MiB extra weight RAM!)
  int frspec_v_hot_ = 32768;
  static constexpr int kFrspecDynCap = 512;
  bool markov_q4_ready_ = false;
  DSparkSlabInfo dspark_slab_{};
  FbBuf b_dspark_slab_;
  FbBuf b_dspark_meta_;
  bool dspark_slab_ready_ = false;
  RepoSamIndex repo_sam_;
  float last_tgt_margin_ = 10.0f;
  float last_stoch_margins_[kMaxDecT] = {4.0f, 4.0f, 4.0f, 4.0f, 4.0f, 4.0f, 4.0f, 4.0f};
  uint64_t repo_sam_hits_ = 0;
  uint64_t repo_sam_acc_ = 0;
  void ensure_bmw_ready(int kv_src, int comp_len);
  void run_indexer_scores_exact(int kv_src, bool use_cm, bool make_cm,
                                const FbBuf& scores, const FbBuf& q_idx, const FbBuf& weights,
                                const FbBuf* cand_mask, const FbBuf& bmw_ub, const FbBuf& bmw_seed, const FbBuf& bmw_surv,
                                int T, int comp_len, int start_pos, int cr, size_t cmask_off = 0);
  void update_frspec_dyn_tail(const std::vector<int32_t>& prompt_tokens);

  // Zero-copy GPU+NPU shared staging buffers
  FbBuf b_npu_x_dec_, b_npu_xsc_dec_, b_npu_y_dec_; // 5-layer decode router (48 KiB + 32 B + 128 KiB)
  FbBuf b_npu_x_pf_, b_npu_xsc_pf_, b_npu_y_pf_;    // prefill K128_VSW (shared device-only!)

  // In-flight NPU multi-layer router state + counterfactual recall tracker + L3 Bayesian affinity table (491 KiB)
  struct AffSlot { uint16_t dst = 0xffffu; uint16_t cnt = 0u; };
  std::vector<AffSlot> aff_table_; // [NUM_LAYERS * N_ROUTED_EXPERTS * 8] = 491 KiB in Zen 5 L3!
  std::vector<int> prev_layer_local_eids_[kMaxDecT];
  int prev_layer_id_ = -1;
  uint64_t npu_router_sig_ = 0;
  int npu_router_start_l_ = -1;
  int npu_router_T_ = 0;
  std::vector<int> recorded_preds_[Config::NUM_LAYERS][5]; // [layer][lead 0..4] predicted expert IDs
  std::vector<int> shadow_recorded_preds_[Config::NUM_LAYERS]; // Wave 57A: Shadow L+1 probe counterfactual tracker
  uint64_t shadow_probe_hits_ = 0;
  uint64_t shadow_probe_total_ = 0;
  uint64_t shadow_t1_cnt_ = 0;
  uint64_t shadow_t2_cnt_ = 0;
  uint64_t shadow_pruned_cnt_ = 0;
  LeadRecallStats lead_stats_{};
  uint64_t dspark_exp_hits_ = 0;
  uint64_t dspark_exp_total_ = 0;
  uint64_t shed_events_ = 0;
  uint64_t shed_tokens_ = 0;
  int last_prefix_hit_ = 0;
  double prof_front_ms_ = 0.0;
  double prof_ffn_ms_ = 0.0;
  double prof_head_ms_ = 0.0;
  double prof_dspark_ms_ = 0.0;
  double prof_pre_ms_ = 0.0;
  double prof_attn_ms_ = 0.0;
  double prof_post_ms_ = 0.0;
  double prof_shared_ms_ = 0.0;
  double prof_moe_hit_ms_ = 0.0;
  double prof_moe_miss_ms_ = 0.0;
  double prof_ffn_tail_ms_ = 0.0;
  // Zero-perturbation decode pipeline trace counters (enabled via DSV41_TRACE_TIMING=1)
  double tr_emb_ms_ = 0.0;
  double tr_front_sub_ms_ = 0.0;
  double tr_wait_rtr_ms_ = 0.0;
  double tr_cpu_route_ms_ = 0.0;
  double tr_moe_sub_ms_ = 0.0;
  double tr_npu_ms_ = 0.0;
  double tr_head_ms_ = 0.0;
  double tr_seed_ms_ = 0.0;
  double tr_dspark_ms_ = 0.0;
  uint64_t tr_fused_front_cnt_ = 0;
  uint64_t tr_fused_moe_cnt_ = 0;
  uint64_t tr_sg40_ok_ = 0;
  uint64_t tr_sg40_bail_ = 0;
  uint64_t tr_sg8_ok_ = 0;
  uint64_t tr_sg8_bail_ = 0;

  int cur_pos_ = 0;
  uint32_t cur_session_id_ = 0;
  uint8_t cur_domain_id_ = 0;
  uint16_t session_exp_hits_[Config::NUM_LAYERS][Config::N_ROUTED_EXPERTS] = {}; // 30 KiB per-session manifest tracker
  bool npu_bfp16_sh_desktop_ok_ = false;
  float tri_ema_moe_ms_ = 450.0f;
  float tri_ema_sh_npu_per_2k_ms_ = 32.0f;
  std::vector<FbBuf> rt_bufs_;
};

}  // namespace dsv41
