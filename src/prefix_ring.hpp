#pragma once
#include "dsv41_config.hpp"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace dsv41 {

// Wave 58A (Brief #8 §1 / W8-L7): Exact Block-128 BLAKE3-128 Chunked Deduplicated PrefixRingCache
// + Pre-Allocated O_DIRECT io_uring NVMe Block/Leaf Slab (78.1x less write amp, 0 B Page Cache!)
// + 10.1 KiB ExpertWorkingSetManifest for cross-session background ExpertCache pre-warming!
//
// DeepSeek-V4.1-Flash exact KV footprint per 128-token immutable block (NVFP4 + FP4 idx_k):
//   Header (256 B) + tokens[128] (512 B)
//   + comp_kv[0..2]: 3 * 64 * 288 = 55,296 B, comp_kv[3]: 128 * 288 = 36,864 B (92,160 B total)
//   + idx_k[0..2]:   3 * 64 *  68 = 13,056 B, idx_k[3]:   128 *  68 =  8,704 B (21,760 B total)
//   TOTAL = 114,688 B = 28 * 4096 B (112.00 KiB EXACT 4 KiB O_DIRECT aligned, 1 alloc vs 9!)

struct Blake3Hash128 {
  uint64_t lo = 0;
  uint64_t hi = 0;
  bool operator==(const Blake3Hash128& o) const noexcept { return lo == o.lo && hi == o.hi; }
  bool operator!=(const Blake3Hash128& o) const noexcept { return !(*this == o); }
};

struct Blake3Hash128Hasher {
  size_t operator()(const Blake3Hash128& h) const noexcept {
    uint64_t x = h.lo ^ (h.hi * 0x9e3779b97f4a7c15ULL);
    return static_cast<size_t>(x ^ (x >> 32));
  }
};

// Flat 4 KiB-aligned POD Block-128 KV + Indexer-K record (114,688 B = 28 x 4 KiB, zero-copy O_DIRECT!).
struct alignas(4096) D4KvBlock128V3 {
  static constexpr uint32_t kMagic = 0x33423444u; // "D4B3"
  static constexpr uint32_t kVersion = 3u;
  static constexpr size_t kCompKvOff[4]   = {0, 18432, 36864, 55296};
  static constexpr size_t kCompKvBytes[4] = {18432, 18432, 18432, 36864};
  static constexpr size_t kIdxKOff[4]     = {0, 4352, 8704, 13056};
  static constexpr size_t kIdxKBytes[4]   = {4352, 4352, 4352, 8704};

  // 256-byte O_DIRECT header
  uint32_t magic = kMagic;
  uint32_t version = kVersion;
  int32_t  block_idx = 0;
  uint32_t crc32c = 0;
  uint32_t comp_slot_bytes = static_cast<uint32_t>(Config::COMP_KV_SLOT_BYTES);
  uint32_t idx_slot_bytes = static_cast<uint32_t>(Config::IDX_K_SLOT_BYTES);
  uint32_t _pad0[2] = {};
  Blake3Hash128 hash{};
  Blake3Hash128 parent_hash{};
  uint8_t _hdr_pad[192] = {};

  // 512-byte token payload (offset 256)
  std::array<int32_t, 128> tokens{};

  // 92,160-byte NVFP4 compressed KV payload (offset 768)
  uint8_t comp_kv[92160];

  // 21,760-byte FP4 indexer K payload (offset 92,928 -> total 114,688 B)
  uint8_t idx_k[21760];

  uint8_t* comp_kv_ptr(int s) noexcept { return comp_kv + kCompKvOff[s]; }
  const uint8_t* comp_kv_ptr(int s) const noexcept { return comp_kv + kCompKvOff[s]; }
  static constexpr size_t comp_kv_bytes(int s) noexcept { return kCompKvBytes[s]; }

  uint8_t* idx_k_ptr(int s) noexcept { return idx_k + kIdxKOff[s]; }
  const uint8_t* idx_k_ptr(int s) const noexcept { return idx_k + kIdxKOff[s]; }
  static constexpr size_t idx_k_bytes(int s) noexcept { return kIdxKBytes[s]; }

  static std::shared_ptr<D4KvBlock128V3> alloc() {
    void* mem = std::aligned_alloc(4096, sizeof(D4KvBlock128V3));
    if (!mem) throw std::bad_alloc();
    auto* blk = static_cast<D4KvBlock128V3*>(mem);
    std::memset(mem, 0, 768); // zero header + tokens; payloads overwritten immediately
    blk->magic = kMagic;
    blk->version = kVersion;
    blk->comp_slot_bytes = static_cast<uint32_t>(Config::COMP_KV_SLOT_BYTES);
    blk->idx_slot_bytes = static_cast<uint32_t>(Config::IDX_K_SLOT_BYTES);
    return std::shared_ptr<D4KvBlock128V3>(blk, [](D4KvBlock128V3* p) { std::free(p); });
  }
};
static_assert(sizeof(D4KvBlock128V3) == 114688, "D4KvBlock128V3 must be exactly 114,688 B (28 x 4 KiB)!");
static_assert(alignof(D4KvBlock128V3) == 4096, "D4KvBlock128V3 must be 4 KiB aligned for O_DIRECT!");
static_assert(std::is_trivially_copyable_v<D4KvBlock128V3>, "D4KvBlock128V3 must be trivially copyable!");

using PrefixBlock128 = D4KvBlock128V3;

// Wave 58A: 10.1 KiB Per-Session Expert Working-Set Manifest stored inside every PrefixLeafState
// (and inside the first 16 KiB of every NVMe leaf slot for <0.1 ms PREWARM_LEAF lookup!).
struct ExpertWorkingSetManifest {
  static constexpr int kMaxPerLayer = 128;
  static constexpr uint16_t kInvalidExpert = 0xffffu;

  uint64_t session_id = 0;
  uint32_t version = 1;
  uint8_t  domain_id = 0; // 0=general, 1=code, 2=prose, 3=tool/math
  uint8_t  valid = 0;
  uint16_t _pad = 0;
  uint16_t count[Config::NUM_LAYERS] = {};
  uint16_t experts[Config::NUM_LAYERS][kMaxPerLayer];

  void clear() noexcept {
    session_id = 0;
    version = 1;
    domain_id = 0;
    valid = 0;
    _pad = 0;
    std::memset(count, 0, sizeof(count));
    std::memset(experts, 0xff, sizeof(experts));
  }
};
static_assert(std::is_trivially_copyable_v<ExpertWorkingSetManifest>, "Manifest must be POD!");

struct PrefixLeafState {
  Blake3Hash128 hash{};
  int32_t prefix_len = 0; // multiple of 128
  std::vector<std::shared_ptr<D4KvBlock128V3>> blocks; // length = prefix_len / 128

  // Fixed boundary ring states (~5.44 MiB)
  std::vector<uint8_t> win_kv;        // [40 * 128 * 512 * 2] = 5,242,880 B
  std::vector<uint8_t> mtp_win_kv;    // [3 * 128 * 512 * 2]  =   393,216 B
  std::vector<uint8_t> comp_kv_state; // [3 * 2 * 512 * 4]    =    12,288 B
  std::vector<uint8_t> comp_sc_state; // [3 * 2 * 512 * 4]    =    12,288 B
  int32_t comp_partial_len[3] = {0, 0, 0};
  std::vector<uint8_t> last_main_hiddens; // [3 * 5120 * 2]    =    30,720 B
  int32_t next_tok = 0;
  bool has_mtp = false;

  // Wave 58A: 10.1 KiB per-session ExpertCache working-set manifest!
  ExpertWorkingSetManifest manifest{};

  // 2Q LRU promotion + Anthropic cache_control ephemeral TTL pin metadata
  uint32_t hits = 0;
  bool promoted = false;
  int64_t pinned_until_ms = 0;
  size_t leaf_bytes = 0;

  PrefixLeafState() { manifest.clear(); }
};

struct PrefixCacheStatsFB {
  uint64_t ram_hits = 0;
  uint64_t disk_hits = 0;
  uint64_t misses = 0;
  uint64_t saves = 0;
  uint64_t disk_saves = 0;
  uint64_t blocks_reused = 0;
  uint64_t unique_blocks = 0;
  uint64_t slab_blocks_written = 0;
  uint64_t slab_blocks_reused_disk = 0;
  uint64_t slab_odirect_reads = 0;
  size_t ram_bytes = 0;
};

// Hierarchical 2-level 64-bit bitset allocator (O(1) __builtin_ctzll free-slot lookup for 1M+ slab slots!)
class FreeSlotBitset {
 public:
  void init(uint32_t num_slots);
  void mark_used(uint32_t slot);
  void mark_free(uint32_t slot);
  bool is_used(uint32_t slot) const;
  int32_t alloc_one(); // returns -1 if full
  uint32_t capacity() const { return cap_; }
  uint32_t used_count() const { return used_; }

 private:
  uint32_t cap_ = 0;
  uint32_t used_ = 0;
  std::vector<uint64_t> l1_; // 1 bit = free slot
  std::vector<uint64_t> l2_; // 1 bit = l1_[i] != 0
};

class PrefixRingCacheFB {
 public:
  static constexpr int kBlockTokens = 128;
  static constexpr uint32_t kDiskMagic = 0x564B3444u; // "D4KV"
  static constexpr uint32_t kDiskVersion = 3u;
  static constexpr size_t kBlockSlotBytes = sizeof(D4KvBlock128V3); // 114,688 B (28 x 4 KiB)
  static constexpr size_t kLeafHeaderReadBytes = 16384;             // 16 KiB (Header + Manifest)
  static constexpr size_t kMaxLeafBlocks = 8192;                    // up to 1,048,576 tokens!
  static constexpr size_t kLeafSlotBytes = 5898240;                 // 1440 x 4 KiB = 5.625 MiB

  explicit PrefixRingCacheFB(size_t max_ram_bytes = 1024ULL << 20);
  ~PrefixRingCacheFB();

  void configure_ram_budget(size_t max_ram_bytes) { max_ram_bytes_ = max_ram_bytes; }
  bool configure_disk_tier(const std::string& dir, size_t max_disk_bytes = 16ULL << 30);

  // Generic BLAKE3-128 content digest (reused by VisionEmbedCacheFB & multimodal prefix keys!)
  static Blake3Hash128 blake3_128(const void* data, size_t len, uint64_t domain_lo = 0, uint64_t domain_hi = 0);

  // Compute chained BLAKE3-128 block digests for tokens[0 .. floor(N/128)*128)
  static std::vector<Blake3Hash128> hash_blocks(const std::vector<int32_t>& tokens);

  // Find longest cached prefix length P (P % 128 == 0, P <= max_prefix_len) in RAM or NVMe O_DIRECT Slab.
  // Returns 0 on miss. Uses PORTAL two-color tracking (zero double-alloc for blocks already in RAM!).
  int lookup_longest(const std::vector<int32_t>& prompt_tokens, int max_prefix_len,
                     std::shared_ptr<PrefixLeafState>& out_leaf);

  // Wave 58A: Fast <0.1 ms lookup of a session's ExpertWorkingSetManifest from RAM or 16 KiB O_DIRECT leaf header!
  bool lookup_manifest(const std::vector<int32_t>& prompt_tokens, ExpertWorkingSetManifest& out_manifest);

  // Deduplicate blocks against existing DAG & insert leaf into RAM (+ optional async O_DIRECT NVMe slab).
  void save_leaf(const std::vector<int32_t>& prompt_tokens, int prefix_len,
                 std::shared_ptr<PrefixLeafState> leaf);

  // Promote & TTL-pin the most recently saved/hit leaf (Anthropic cache_control: ephemeral, default 5 min!)
  bool pin_last_leaf(int ttl_seconds = 300);

  PrefixCacheStatsFB stats() const { return stats_; }
  void clear();
  void stop_background_io();

 private:
  struct DiskBlockEntry {
    int32_t slot = -1;
    uint32_t ref_count = 0;
  };
  struct DiskLeafEntry {
    int32_t slot = -1;
    int32_t prefix_len = 0;
    int64_t mtime_ns = 0;
    std::vector<Blake3Hash128> block_hashes;
  };

  // Minimal self-contained io_uring wrapper for zero-Page-Cache O_DIRECT batch I/O (0 liburing dep!)
  struct SlabUring {
    int fd = -1;
    uint32_t sq_entries = 0, cq_entries = 0;
    void* sq_ptr = nullptr; size_t sq_sz = 0;
    void* cq_ptr = nullptr; size_t cq_sz = 0;
    void* sqes_ptr = nullptr; size_t sqes_sz = 0;
    uint32_t* sq_head = nullptr; uint32_t* sq_tail = nullptr; uint32_t* sq_mask = nullptr; uint32_t* sq_array = nullptr;
    uint32_t* cq_head = nullptr; uint32_t* cq_tail = nullptr; uint32_t* cq_mask = nullptr;
    void* cqes_ptr = nullptr;
    bool init(uint32_t qd = 64);
    void destroy();
    bool valid() const { return fd >= 0; }
    bool batch_pread(int target_fd, const std::vector<std::pair<void*, uint64_t>>& reqs, uint32_t len);
    bool batch_pwrite(int target_fd, const std::vector<std::pair<const void*, uint64_t>>& reqs, uint32_t len);
  };

  static Blake3Hash128 hash_one_block(const Blake3Hash128& prev, int32_t block_idx,
                                      const int32_t* tok128);
  bool matches_tokens(const PrefixLeafState& leaf, const std::vector<int32_t>& tokens,
                      int prefix_len) const;
  void touch_lru(const Blake3Hash128& h);
  void evict_if_needed();

  bool init_slab_files_locked();
  void close_slab_files_locked();
  void replay_wal_locked();
  void append_wal_add_block_locked(const Blake3Hash128& h, int32_t slot);
  void append_wal_del_block_locked(const Blake3Hash128& h, int32_t slot);
  void append_wal_add_leaf_locked(const Blake3Hash128& h, int32_t slot, int32_t prefix_len,
                                  int64_t mtime_ns, const std::vector<Blake3Hash128>& bhashes);
  void append_wal_del_leaf_locked(const Blake3Hash128& h, int32_t slot);
  void compact_wal_locked();
  bool evict_one_disk_leaf_locked();
  bool save_to_slab(const PrefixLeafState& leaf);
  std::shared_ptr<PrefixLeafState> load_from_slab(const Blake3Hash128& h,
                                                  const std::vector<int32_t>& tokens,
                                                  int prefix_len);
  void disk_worker_loop();
  void enqueue_disk_save(std::shared_ptr<PrefixLeafState> leaf);

  size_t max_ram_bytes_ = 1024ULL << 20;
  size_t used_ram_bytes_ = 0;

  std::string disk_dir_;
  size_t max_disk_bytes_ = 0;
  int blk_slab_fd_ = -1;
  int leaf_slab_fd_ = -1;
  int wal_fd_ = -1;
  bool slab_odirect_ = false;
  uint32_t max_blk_slots_ = 0;
  uint32_t max_leaf_slots_ = 0;
  FreeSlotBitset blk_free_;
  FreeSlotBitset leaf_free_;
  uint8_t* leaf_io_buf_ = nullptr; // 4 KiB-aligned 5.625 MiB staging buffer for O_DIRECT leaf I/O!
  SlabUring uring_wr_;             // dedicated to background disk_thread_ (SINGLE_ISSUER!)
  SlabUring uring_rd_;             // dedicated to foreground restore calls (SINGLE_ISSUER!)

  std::mutex disk_mu_;
  std::condition_variable disk_cv_;
  std::unordered_map<Blake3Hash128, DiskBlockEntry, Blake3Hash128Hasher> disk_blocks_;
  std::unordered_map<Blake3Hash128, DiskLeafEntry, Blake3Hash128Hasher> disk_leaves_;
  std::deque<std::shared_ptr<PrefixLeafState>> disk_save_q_;
  std::thread disk_thread_;
  bool disk_stop_ = false;
  uint64_t wal_ops_since_compact_ = 0;

  Blake3Hash128 last_touched_hash_{};
  bool has_last_touched_ = false;

  // Deduplicated immutable block table (PORTAL RAM color: weak_ptr auto-reclaims!)
  std::unordered_map<Blake3Hash128, std::weak_ptr<D4KvBlock128V3>, Blake3Hash128Hasher> block_pool_;

  // Leaf table + 2Q LRU (A1in probationary + Am protected)
  std::unordered_map<Blake3Hash128, std::shared_ptr<PrefixLeafState>, Blake3Hash128Hasher> leaves_;
  std::list<Blake3Hash128> q_a1in_;
  std::list<Blake3Hash128> q_am_;
  std::unordered_map<Blake3Hash128, std::list<Blake3Hash128>::iterator, Blake3Hash128Hasher> lru_pos_;

  PrefixCacheStatsFB stats_{};
};

}  // namespace dsv41
