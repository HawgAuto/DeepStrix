#pragma once
#include "dsv41_config.hpp"
#include "safetensors.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace dsv41 {

struct ExpertDiskLoc {
  int fd_direct = -1;
  uint64_t off[6] = {};   // 0:w1_c, 1:w1_s, 2:w3_c, 3:w3_s, 4:w2_c, 5:w2_s
  uint64_t size[6] = {};
  uint64_t scales_f_start = 0;
  uint32_t scales_f_len = 0;
  bool scales_coalesced = false;
  bool scales_2bit = false;
  uint8_t pal[4] = {};
  bool valid = false;
};

// GPU-accessible device pointers for a loaded routed expert in a cache slot.
struct ExpertGpuPtrs {
  const uint8_t* w1_code = nullptr;
  const uint8_t* w1_scale = nullptr;
  const uint8_t* w3_code = nullptr;
  const uint8_t* w3_scale = nullptr;
  const uint8_t* w2_code = nullptr;
  const uint8_t* w2_scale = nullptr;
  uint32_t pal32 = 0u; // non-zero -> GPU-native lossless 2-bit E8M0 palette!
  int slot_id = -1;
  int expert_id = -1;
};

struct DSparkSlabInfo {
  uint8_t* base = nullptr;
  size_t total_bytes = 0;
  std::vector<uint64_t> meta; // 384 * 8: {w1c, w1s, w3c, w3s, w2c, w2s, pal32, 0}
};

// Wave 46A (Brief #6 §2): Exact 64-byte (1 cache line) MALL-resident device cache directory entry!
// Indexed by global routed expert gid = layer * 384 + local_expert (15,360 * 64 B = 960 KiB).
struct alignas(64) DeviceExpertMeta {
  uint64_t w1_code_off = 0;   // byte offset from cache_buf_ base
  uint64_t w1_scale_off = 0;
  uint64_t w3_code_off = 0;
  uint64_t w3_scale_off = 0;
  uint64_t w2_code_off = 0;
  uint64_t w2_scale_off = 0;
  uint32_t pal32 = 0;         // 2-bit E8M0 scale palette (0 => raw 8-bit)
  int32_t  slot_id = -1;      // [0..num_slots-1] if SlotState::Landed; -1 otherwise!
  uint32_t state_gen = 0;     // 0 = invalid/evicted/loading; >0 = cache_write_gen when landed
  uint32_t _pad = 0;
};
static_assert(sizeof(DeviceExpertMeta) == 64, "DeviceExpertMeta must be 64 B");

struct CacheStats {
  uint64_t demand_hits = 0;
  uint64_t demand_misses = 0;
  uint64_t raw_misses = 0;
  uint64_t p2_misses = 0;
  uint64_t pred_hits = 0;       // selected & already landed
  uint64_t pred_promoted = 0;   // selected & in-flight or queued
  uint64_t pred_canceled = 0;   // not selected, 0 pieces started
  uint64_t pred_abandoned = 0;  // not selected, partial pieces dropped
  uint64_t pred_demoted = 0;    // not selected, already landed -> moved to LRU head
  uint64_t bytes_demand = 0;
  uint64_t bytes_pred = 0;
  uint64_t bytes_bg = 0;
  double blocked_ms = 0.0;
};

struct ExpertRequestResult {
  int expert_id = -1;
  int slot_id = -1;
  bool already_ready = false;  // true if already landed at request time
  ExpertGpuPtrs ptrs{};
};

class ExpertCache {
 public:
  struct Options {
    int num_slots = 0;              // if 0, auto-sized from cache_gib
    double cache_gib = 104.0;
    int io_qd = 64;                 // max total pieces in flight (64 x 6-12 MiB = 32 experts deep!)
    int pred_max_inflight = 2;      // cap speculative pieces (~12 MiB) so demand reads NEVER queue behind false positives!
    int bg_max_inflight = 2;        // max background (draft) pieces in flight
    float use_decay = 0.994f;       // decayed-use-count factor per token (0.994^94 = 0.57/turn on T=1, 0.42 on K=2!)
    float evict_window_frac = 0.5f; // STBLarge: 0.5 of slots
    bool register_hip = true;       // hipHostRegister zero-copy GPU visibility
    std::vector<std::string> packed_dirs; // optional repacked 2-bit/multi-NVMe stripe dirs
  };

  ExpertCache();
  ~ExpertCache();
  ExpertCache(const ExpertCache&) = delete;
  ExpertCache& operator=(const ExpertCache&) = delete;

  void init(const CheckpointIndex& ckpt, const Options& opts);
  void shutdown();

  int num_slots() const { return num_slots_; }
  size_t cache_bytes() const { return total_bytes_; }
  uint8_t* base_ptr() const { return base_; }
  bool has_expert_on_disk(int expert_id) const;
  bool is_cached_or_loading(int expert_id) const;

  std::vector<ExpertRequestResult> request_layer(
      int layer,
      const std::vector<int>& expert_ids,
      const std::vector<int>& credit_experts = {},
      bool is_prefill = false,
      const std::vector<uint8_t>* demote_new = nullptr);

  // Wave 53B: Zero-alloc O(1) hot-path request with fused prev-layer unpin (1 mutex lock/layer, 0 mallocs!)
  void request_layer_into(
      int layer,
      const int* expert_ids, int n_experts,
      const int* credit_experts, int n_credits,
      bool is_prefill,
      const uint8_t* demote_new,
      std::vector<ExpertRequestResult>& out,
      std::vector<ExpertRequestResult>* unpin_prev = nullptr);

  void prefetch_layer(int next_layer, const std::vector<int>& expert_ids);
  int prune_layer_preds(int next_layer, const std::vector<int>& keep_ids);
  void prefetch_background(const std::vector<int>& expert_ids, int free_reserve = -1);
  // Wave 56B (Brief #7 §4 Breakthrough A2): L0..L19 -> L20..L39 Free Idle-NVMe Background Pre-Warming!
  void set_prefill_bg_mode(bool on) { prefill_bg_mode_.store(on, std::memory_order_release); }
  int pending_bg_pieces() const;
  void cancel_pending_bg();
  int prefetch_yoco_tail_batch(int& cursor_idx, int max_experts, int free_reserve = 512);

  // Wave 58B (Brief #8 §1 / W8-L7): Multi-Session ARC Dead-Am Shield + 10 KiB Manifest Background Pre-Warm!
  void set_active_session(uint32_t session_id, uint8_t domain_id = 0);
  void set_active_manifest(const uint16_t experts[Config::NUM_LAYERS][128],
                           const uint16_t count[Config::NUM_LAYERS]);
  int prewarm_manifest_bg(const uint16_t experts[Config::NUM_LAYERS][128],
                          const uint16_t count[Config::NUM_LAYERS],
                          int max_experts = 512, int free_reserve = 256);

  // Non-blocking lookup (for STBLarge DSpark draft experts that never wait on SSD):
  // If `expert_id` is already Landed in cache, pins it, fills `out`, and returns true.
  // Otherwise returns false (caller may queue prefetch_background).
  bool try_pin_cached(int expert_id, ExpertRequestResult& out);

  void wait_gu_ready(int slot_id);
  void wait_all_ready(int slot_id);
  bool is_gu_ready(int slot_id) const;
  bool is_all_ready(int slot_id) const;

  void unpin_slots(const std::vector<ExpertRequestResult>& reqs);
  int pending_demand_pieces() const;
  void step_decay(int steps = 1);

  CacheStats stats() const;
  void reset_stats();

  // Persistent Warm-Backbone Boot Preload (saves/restores top 2Q Am protected experts sequentially!)
  size_t save_hot_experts(const std::string& path, int max_count = 0) const;
  size_t preload_hot_experts(const std::string& path, int max_count = 0);

  // Zero-Thrash Continuous Prefill Streaming Ring (Wave 37: borrows 64-80 cold raw slots in-place -> 0 B extra mmap!)
  static constexpr int kPrefillRingSlots = 128;
  void begin_prefill_epoch();
  void begin_decode_turn();
  uint64_t write_gen() const { return cache_write_gen_.load(std::memory_order_acquire); }
  // Wave 46A: Device-visible 960 KiB MALL cache directory + quiescence gate + warm-pass 2Q replay!
  void attach_device_meta(DeviceExpertMeta* meta_ptr);
  bool is_quiescent() const;
  void replay_warm_pass(const int32_t* pass_eids, const int32_t* pass_credits, int start_layer, int n_layers);
  uint8_t* acquire_prefill_ring(size_t& out_bytes, int& out_ring_slots, bool& out_borrowed);
  void release_prefill_ring();
  // Wave 50 (W6-L6): Zero-Alloc Borrowed Super-Block Scratch (borrows contiguous tail of cache_buf_ -> 0 B extra UMA!)
  bool acquire_super_block_scratch(size_t want_bytes, size_t& out_byte_off);
  void release_super_block_scratch();
  int prefill_ring_slot_id(int ring_idx) const {
    if (ring_borrowed_) return borrowed_ring_sids_[ring_idx];
    return num_slots_ + (ring_idx & (kPrefillRingSlots - 1));
  }
  void partition_prefill_layer(int layer,
                               const std::vector<int>& expert_ids,
                               std::vector<ExpertRequestResult>& out_hits,
                               std::vector<int>& out_misses,
                               const std::vector<float>* utilities = nullptr);
  void sort_by_disk_offset(std::vector<int>& expert_ids) const;
  // Wave 34C + 35A + 38 + 43B: Zero-Copy O(1) Borrowed-Ring Swap + Empirical-Bayes tail-recency handoff!
  bool promote_from_prefill_ring(int cur_layer, int expert_id, int ring_idx, float utility = 2.0f,
                                 bool* out_zero_copy_swapped = nullptr);
  ExpertGpuPtrs prefill_ring_submit(int ring_idx, int layer, int expert_id);

  // Zero-Sync GPU-Direct 384-Expert DSpark Slab loader (loads all 384 draft experts sequentially in ~1s!)
  DSparkSlabInfo load_dspark_slab() const;
  static void free_dspark_slab(DSparkSlabInfo& info);

 private:
  enum class SlotState : uint8_t {
    Free = 0,
    LoadingDemand,
    LoadingPred,
    LoadingBg,
    Landed,
    Abandoning,
  };

  struct Job;
  struct Piece {
    int slot_id = -1;
    int fd = -1;
    uint64_t file_off = 0;
    uint32_t len = 0;
    uint8_t* dst = nullptr;
    uint8_t mat_group = 0; // 0 = w1/w3/scales (GU), 1 = w2/scale (Down)
    uint8_t prio = 0;      // 0 = demand, 1 = pred, 2 = bg
    bool unpack_2bit = false;
    uint8_t pal[4] = {};
    uint8_t* unpack_dst = nullptr;
    std::shared_ptr<Job> job;
  };

  struct Job {
    int expert_id = -1;
    int layer = -1;
    int slot_id = -1;
    uint8_t prio = 0;
    std::atomic<int> gu_left{0};
    std::atomic<int> total_left{0};
    std::atomic<int> inflight{0};
    std::atomic<bool> abandoned{false};
    std::atomic<bool> failed{false};
    std::deque<Piece> unsent; // protected by mu_
  };

  struct Slot {
    int expert_id = -1;
    SlotState state = SlotState::Free;
    size_t byte_off = 0;
    bool is_raw_slot = true;
    int pin_count = 0;
    float use_count = 0.0f;
    uint64_t lru_tick = 0;
    uint32_t hit_count = 0;
    uint32_t last_prompt_id = 0; // Wave 38 (P0-2): protects current-prompt active experts from L0..9 cannibalization!
    uint32_t last_session_id = 0; // Wave 58B: ARC Dead-Am multi-session shield (0 B extra bloat in struct padding!)
    uint8_t domain_id = 0;        // Wave 58B: session domain tag (0=general, 1=code, 2=prose, 3=tool)
    bool promoted = false; // 2Q LRU: false = A1in probationary, true = Am protected (>= 2 hits)
    bool demoted = false;
    std::shared_ptr<Job> job;
    ExpertGpuPtrs ptrs{};
  };

  static constexpr size_t kMaxPiece = 2ULL << 20; // 2 MiB
  static constexpr int kMaxExperts = Config::TOTAL_ROUTED_EXPERTS + Config::TOTAL_DRAFT_EXPERTS;

  inline int find_slot_locked(int eid) const {
    return (eid >= 0 && eid < kMaxExperts) ? expert_to_slot_[eid] : -1;
  }
  inline void set_slot_locked(int eid, int sid) {
    if (eid >= 0 && eid < kMaxExperts) {
      expert_to_slot_[eid] = sid;
      expert_resident_[eid].store(sid >= 0 ? 1u : 0u, std::memory_order_release);
    }
  }
  inline void clear_slot_if_match_locked(int eid, int sid) {
    if (eid >= 0 && eid < kMaxExperts && expert_to_slot_[eid] == sid) {
      expert_to_slot_[eid] = -1;
      expert_resident_[eid].store(0u, std::memory_order_release);
    }
  }
  inline bool is_manifest_protected_locked(int eid) const {
    if (eid < 0 || eid >= Config::TOTAL_ROUTED_EXPERTS) return false;
    return (active_manifest_mask_[static_cast<size_t>(eid >> 6)] & (1ULL << (eid & 63))) != 0ULL;
  }
  inline bool is_session_protected_locked(const Slot& sl) const {
    if (sl.last_session_id == 0u) return false;
    return (sl.last_session_id == cur_session_id_) ||
           (recent_session_ids_[0] != 0u && sl.last_session_id == recent_session_ids_[0]) ||
           (recent_session_ids_[1] != 0u && sl.last_session_id == recent_session_ids_[1]);
  }

  void build_pieces_locked(int slot_id, int expert_id, int layer, uint8_t prio,
                           const std::shared_ptr<Job>& job);
  int alloc_slot_locked(bool need_raw = false, bool is_prefill = false, bool allow_evict_am = true,
                        int max_evict_layer = -1, bool protect_cur_prompt = false, float new_utility = -1.0f,
                        int cur_layer = -1);
  void record_a1out_locked(int eid);
  bool consume_a1out_locked(int eid);
  void free_slot_locked(int slot_id);
  void dev_meta_clear_locked(int expert_id);
  void dev_meta_landed_locked(int slot_id, int expert_id, uint64_t gen);
  ExpertGpuPtrs make_ptrs(int slot_id, int expert_id) const;
  void io_thread_main();

  Options opts_{};
  uint8_t* base_ = nullptr;
  size_t total_bytes_ = 0;
  uint8_t* ring_base_ = nullptr;
  size_t ring_bytes_ = 0;
  size_t ring_slot_stride_ = 0;
  bool ring_borrowed_ = false;
  std::vector<int> borrowed_ring_sids_;
  bool sb_borrowed_ = false;
  bool sb_borrow_is_raw_ = false;
  int sb_borrow_begin_ = 0;
  int sb_borrow_end_ = 0;
  int num_slots_ = 0;
  int num_2bit_slots_ = 0;
  int num_raw_slots_ = 0;
  bool packed_compact_ = false;
  bool hip_registered_ = false;

  std::vector<ExpertDiskLoc> disk_locs_;
  std::vector<int> packed_fds_;
  std::vector<Slot> slots_;
  std::unique_ptr<std::atomic<uint8_t>[]> slot_ready_flags_; // Wave 43B: lock-free bit0=gu_ready, bit1=all_ready!
  std::array<int32_t, kMaxExperts> expert_to_slot_{};        // Wave 53B: 61 KiB L2-resident O(1) slot table!
  std::array<std::atomic<uint8_t>, kMaxExperts> expert_resident_{}; // Wave 53B: 15 KiB lock-free L1 residency map!
  std::vector<int> free_list_;
  std::vector<int> free_list_raw_;
  std::array<std::vector<int>, Config::NUM_LAYERS> layer_preds_;

  mutable std::mutex mu_;
  std::condition_variable cv_io_;
  std::condition_variable cv_wait_;

  std::deque<Piece> demand_q_;
  std::deque<Piece> pred_q_;
  std::deque<Piece> bg_q_;

  std::atomic<int> demand_pending_pieces_{0};
  std::atomic<int> io_inflight_{0};
  std::atomic<bool> prefill_bg_mode_{false};
  std::atomic<uint64_t> cache_write_gen_{1};
  std::vector<int> hot_l20_l39_order_; // Optional L20..L39 priority order from --load-hot-experts
  DeviceExpertMeta* dev_meta_ = nullptr; // optional 960 KiB GPU-visible directory (15,360 * 64 B)
  uint64_t lru_clock_ = 1;
  uint32_t cur_prompt_id_ = 0;
  uint32_t cur_session_id_ = 0;
  uint8_t cur_domain_id_ = 0;
  uint32_t recent_session_ids_[2] = {0, 0};
  std::array<uint64_t, 240> active_manifest_mask_{}; // 15,360 bits = 1,920 B active/incoming session manifest shield!
  float decay_scale_ = 1.0f;
  // Wave 54C (Brief #7 §2 Breakthrough B): ARC-adaptive A1in target + 2800-entry A1out ghost ring (~22 KiB)!
  static constexpr int kA1OutCap = 2800;
  std::array<int32_t, kA1OutCap> a1out_ring_{};
  std::array<uint8_t, kMaxExperts> a1out_present_{};
  int a1out_pos_ = 0;
  float a1_target_frac_ = 0.20f;

  bool stop_ = false;
  std::thread io_thread_;
  CacheStats stats_{};
};

}  // namespace dsv41
