#pragma once
#include "dsv41_config.hpp"
#include "safetensors.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace dsv41 {

// Exact DeepSeek-V4.1 Engram N-gram hash state + ple_gather_v25-inspired SSD reader:
// - O(1) bounded hot-row BF16 LRU cache (256 MiB = 524,288 rows, MADV_NOHUGEPAGE, zero heap churn)
// - In-batch deduplication of identical row_ids
// - Persistent 1-thread worker with decoupled per-layer completion (L1 unblocks while L14 streams!)
// - RWF_NOWAIT fast path + persistent io_uring (QD=256) batched SSD reads
// - Precomputed E4M3 & E8M0 LUTs (100% bit-exact)
class EngramReader {
 public:
  EngramReader() = default;
  ~EngramReader();
  EngramReader(const EngramReader&) = delete;
  EngramReader& operator=(const EngramReader&) = delete;

  bool init(const CheckpointIndex& ckpt, const std::string& meta_bin_path,
            size_t lru_cache_mib = 256);
  void shutdown();
  bool ready() const { return ready_; }

  void reset_history() { history_.clear(); }
  void rollback(int n) {
    if (n > 0 && static_cast<size_t>(n) <= history_.size()) {
      history_.resize(history_.size() - static_cast<size_t>(n));
    }
  }
  void push_tokens(const int32_t* tokens, int n);

  // Start async SSD reads for the last `n` tokens in history across both Engram layers.
  void start_read_async(int n);

  // Wave 36: Start async SSD reads for a specific span [end_hist_len - n .. end_hist_len) & optional single layer (0 or 1).
  void start_read_span_async(int end_hist_len, int n, int only_li = -1);

  // Wave 59B (Brief #8 §2 / Guardrail #42): Zero-contamination per-branch 4-gram tail Engram reads for Best-of-N!
  int64_t compress_token(int32_t tid) const;
  std::array<int64_t, 4> current_tail4() const;
  // tails[b] = {cur_cid, prev1_cid, prev2_cid, prev3_cid} (-1 = start-of-seq / DEAD)
  void start_read_batch_tails_async(const std::array<int64_t, 4>* tails, int B);

  // Wait ONLY for engram layer index `li` (0 or 1) and return dequantized BF16 rows [n, 24 * 256].
  const std::vector<uint16_t>& wait_and_get(int li);

  // Wave 36: Reclaim large prefill staging buffers (~486 MiB) once prefill completes.
  void shrink_staging();

  uint64_t lru_hits() const { return stat_hits_; }
  uint64_t lru_misses() const { return stat_misses_; }
  uint64_t batch_dedups() const { return stat_dedups_; }

 private:
  struct TableDisk {
    int fd_w = -1;
    uint64_t off_w = 0;
    int fd_s = -1;
    uint64_t off_s = 0;
    uint64_t num_rows = 0;
    bool valid = false;
  };

  struct UringCtx {
    int fd = -1;
    void* sq_ptr = nullptr;
    void* cq_ptr = nullptr;
    void* sqe_ptr = nullptr;
    size_t sq_sz = 0;
    size_t cq_sz = 0;
    size_t sqe_sz = 0;
    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_array = nullptr;
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    void* sqes = nullptr;
    void* cqes = nullptr;
    bool ok = false;
  };

  void init_luts();
  void init_lru(size_t cache_mib);
  void free_lru();
  void init_uring();
  void free_uring();

  const uint16_t* lru_lookup_touch(uint64_t key);
  uint16_t* lru_insert(uint64_t key);

  void read_layer_rows(int li, int n, int hist_len);
  void worker_loop();

  bool ready_ = false;
  int32_t pad_id_ = 0;
  std::vector<int32_t> token_map_; // [vocab_size]
  uint64_t primes_[2][24] = {};
  uint64_t offsets_[2][24] = {};
  uint64_t mult_[2][4] = {};
  TableDisk tables_[2];

  float e4m3_lut_[256] = {};
  float e8m0_lut_[256] = {};

  // O(1) bounded hot-row BF16 LRU cache (accessed solely by worker thread!)
  static constexpr uint32_t kNil = 0xffffffffu;
  uint32_t lru_cap_ = 0;
  uint32_t lru_used_ = 0;
  uint32_t lru_head_ = kNil; // MRU
  uint32_t lru_tail_ = kNil; // LRU
  uint32_t ht_mask_ = 0;
  uint16_t* lru_data_ = nullptr; // [lru_cap_ * 256] BF16 (mmap + MADV_NOHUGEPAGE)
  size_t lru_data_bytes_ = 0;
  std::vector<uint64_t> lru_keys_;
  std::vector<uint32_t> lru_prev_;
  std::vector<uint32_t> lru_next_;
  std::vector<uint32_t> ht_slot_; // open-addressed table: kNil = empty

  // Persistent io_uring + reusable scratch buffers (owned by worker thread!)
  UringCtx uring_{};
  std::vector<uint64_t> row_ids_buf_;
  std::vector<uint8_t> raw_w_buf_;
  std::vector<uint8_t> raw_s_buf_;

  std::vector<int64_t> history_;
  std::vector<int64_t> snap_hist_; // snapshot passed to worker
  std::vector<std::array<int64_t, 4>> snap_batch_tails_; // Wave 59B: per-branch 4-gram tails
  std::vector<uint16_t> stage_bf16_[2]; // [n * 24 * 256]

  // Persistent worker thread with decoupled per-layer completion
  std::mutex mu_;
  std::condition_variable cv_req_;
  std::condition_variable cv_done_;
  std::thread worker_;
  bool stop_ = false;
  uint64_t req_gen_ = 0;
  int req_n_ = 0;
  int req_hist_len_ = 0;
  int req_only_li_ = -1;
  bool req_batch_mode_ = false;
  uint64_t done_gen_[2] = {0, 0};
  std::string worker_err_;

  uint64_t stat_hits_ = 0;
  uint64_t stat_misses_ = 0;
  uint64_t stat_dedups_ = 0;
  uint64_t stat_nowait_ = 0;
  uint64_t stat_uring_ = 0;
};

}  // namespace dsv41
