#pragma once
#include "dsv41_config.hpp"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace dsv41 {

// Exact Block-128 BLAKE3-128 Chunked Deduplicated PrefixRingCache + NVMe Tier-2 Persistence
// Inspired by HTR-Loom-Serve (S6.2 + Spec v27.0) & HTR-NPU-Engine (Q5.1 + Q22.0).
//
// DeepSeek-V4.1-Flash exact KV footprint per 128-token immutable block:
//   comp_kv[0..2]: 3 * 64 * 512 * 2  = 196,608 B
//   comp_kv[3]:        128 * 512 * 2 = 131,072 B
//   idx_k[0..2]:   3 * 64 * 128 * 2  =  49,152 B
//   idx_k[3]:          128 * 128 * 2 =  32,768 B
//   TOTAL = 409,600 B (400 KiB / 128 tokens = 3.125 KiB/tok!)
// Fixed leaf boundary state (independent of context length!):
//   40 SWA rings (5.0 MiB) + 3 DSpark SWA rings (384 KiB) + 3 compressor states (24 KiB)
//   + last main_hiddens[3*5120] (30 KiB) = 5.44 MiB total!
// Result: Restoring a 10K-token prompt takes <8 ms with ZERO 763B expert SSD streaming!

struct Blake3Hash128 {
  uint64_t lo = 0;
  uint64_t hi = 0;
  bool operator==(const Blake3Hash128& o) const noexcept { return lo == o.lo && hi == o.hi; }
};

struct Blake3Hash128Hasher {
  size_t operator()(const Blake3Hash128& h) const noexcept {
    uint64_t x = h.lo ^ (h.hi * 0x9e3779b97f4a7c15ULL);
    return static_cast<size_t>(x ^ (x >> 32));
  }
};

struct PrefixBlock128 {
  Blake3Hash128 hash{};
  int32_t block_idx = 0;
  std::array<int32_t, 128> tokens{};
  std::shared_ptr<PrefixBlock128> parent;

  // Immutable 400 KiB global compressed KV + indexer K slice for tokens [block_idx*128 .. +128)
  std::vector<uint8_t> comp_kv[4]; // s=0..2: 65536 B, s=3: 131072 B
  std::vector<uint8_t> idx_k[4];   // s=0..2: 16384 B, s=3:  32768 B
};

struct PrefixLeafState {
  Blake3Hash128 hash{};
  int32_t prefix_len = 0; // multiple of 128
  std::vector<std::shared_ptr<PrefixBlock128>> blocks; // length = prefix_len / 128

  // Fixed boundary ring states (~5.44 MiB)
  std::vector<uint8_t> win_kv;        // [40 * 128 * 512 * 2] = 5,242,880 B
  std::vector<uint8_t> mtp_win_kv;    // [3 * 128 * 512 * 2]  =   393,216 B
  std::vector<uint8_t> comp_kv_state; // [3 * 2 * 512 * 4]    =    12,288 B
  std::vector<uint8_t> comp_sc_state; // [3 * 2 * 512 * 4]    =    12,288 B
  int32_t comp_partial_len[3] = {0, 0, 0};
  std::vector<uint8_t> last_main_hiddens; // [3 * 5120 * 2]    =    30,720 B
  int32_t next_tok = 0;
  bool has_mtp = false;

  // 2Q LRU promotion + Anthropic cache_control ephemeral TTL pin metadata
  uint32_t hits = 0;
  bool promoted = false;
  int64_t pinned_until_ms = 0;
  size_t leaf_bytes = 0;
};

struct PrefixCacheStatsFB {
  uint64_t ram_hits = 0;
  uint64_t disk_hits = 0;
  uint64_t misses = 0;
  uint64_t saves = 0;
  uint64_t disk_saves = 0;
  uint64_t blocks_reused = 0;
  uint64_t unique_blocks = 0;
  size_t ram_bytes = 0;
};

class PrefixRingCacheFB {
 public:
  static constexpr int kBlockTokens = 128;
  static constexpr uint32_t kDiskMagic = 0x564B3444u; // "D4KV"
  static constexpr uint32_t kDiskVersion = 3; // v3: NVFP4 (288 B/slot) + FP4 idx_k (68 B/slot) + exact size validation + CRC32C!

  explicit PrefixRingCacheFB(size_t max_ram_bytes = 1024ULL << 20);
  ~PrefixRingCacheFB();

  void configure_ram_budget(size_t max_ram_bytes) { max_ram_bytes_ = max_ram_bytes; }
  bool configure_disk_tier(const std::string& dir, size_t max_disk_bytes = 16ULL << 30);

  // Wave 55B: Generic BLAKE3-128 content digest (reused by VisionEmbedCacheFB & multimodal prefix keys!)
  static Blake3Hash128 blake3_128(const void* data, size_t len, uint64_t domain_lo = 0, uint64_t domain_hi = 0);

  // Compute chained BLAKE3-128 block digests for tokens[0 .. floor(N/128)*128)
  static std::vector<Blake3Hash128> hash_blocks(const std::vector<int32_t>& tokens);

  // Find longest cached prefix length P (P % 128 == 0, P <= max_prefix_len) in RAM or NVMe Tier-2.
  // Returns 0 on miss. If hit, writes the exact leaf state into `out_leaf`.
  int lookup_longest(const std::vector<int32_t>& prompt_tokens, int max_prefix_len,
                     std::shared_ptr<PrefixLeafState>& out_leaf);

  // Deduplicate blocks against existing DAG & insert leaf into RAM (+ optional async NVMe Tier-2).
  void save_leaf(const std::vector<int32_t>& prompt_tokens, int prefix_len,
                 std::shared_ptr<PrefixLeafState> leaf);

  // Wave 55A: Promote & TTL-pin the most recently saved/hit leaf (Anthropic cache_control: ephemeral, default 5 min!)
  bool pin_last_leaf(int ttl_seconds = 300);

  PrefixCacheStatsFB stats() const { return stats_; }
  void clear();
  void stop_background_io();

 private:
  static Blake3Hash128 hash_one_block(const Blake3Hash128& prev, int32_t block_idx,
                                      const int32_t* tok128);
  bool matches_tokens(const PrefixLeafState& leaf, const std::vector<int32_t>& tokens,
                      int prefix_len) const;
  void touch_lru(const Blake3Hash128& h);
  void evict_if_needed();
  std::string disk_path_for(const Blake3Hash128& h) const;
  bool save_to_disk(const PrefixLeafState& leaf);
  std::shared_ptr<PrefixLeafState> load_from_disk(const Blake3Hash128& h,
                                                  const std::vector<int32_t>& tokens,
                                                  int prefix_len);

  struct DiskEntry {
    size_t bytes = 0;
    int64_t mtime_ns = 0;
  };
  void scan_disk_dir_locked();
  void evict_disk_if_needed_locked();
  void disk_worker_loop();
  void enqueue_disk_save(std::shared_ptr<PrefixLeafState> leaf);

  size_t max_ram_bytes_ = 1024ULL << 20;
  size_t used_ram_bytes_ = 0;

  std::string disk_dir_;
  size_t max_disk_bytes_ = 0;
  size_t used_disk_bytes_ = 0;
  std::mutex disk_mu_;
  std::condition_variable disk_cv_;
  std::unordered_map<Blake3Hash128, DiskEntry, Blake3Hash128Hasher> disk_index_;
  std::deque<std::shared_ptr<PrefixLeafState>> disk_save_q_;
  std::thread disk_thread_;
  bool disk_stop_ = false;
  Blake3Hash128 last_touched_hash_{};
  bool has_last_touched_ = false;

  // Deduplicated immutable block table (weak_ptr so unused blocks auto-reclaim!)
  std::unordered_map<Blake3Hash128, std::weak_ptr<PrefixBlock128>, Blake3Hash128Hasher> block_pool_;

  // Leaf table + 2Q LRU (A1in probationary + Am protected)
  std::unordered_map<Blake3Hash128, std::shared_ptr<PrefixLeafState>, Blake3Hash128Hasher> leaves_;
  std::list<Blake3Hash128> q_a1in_;
  std::list<Blake3Hash128> q_am_;
  std::unordered_map<Blake3Hash128, std::list<Blake3Hash128>::iterator, Blake3Hash128Hasher> lru_pos_;

  PrefixCacheStatsFB stats_{};
};

}  // namespace dsv41
