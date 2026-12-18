#include "engram.hpp"

#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

#ifndef RWF_NOWAIT
#define RWF_NOWAIT 0x00000008
#endif
#ifndef RWF_DONTCACHE
#define RWF_DONTCACHE 0x00000080
#endif
#ifndef IORING_SETUP_SINGLE_ISSUER
#define IORING_SETUP_SINGLE_ISSUER (1U << 12)
#endif
#ifndef IORING_SETUP_DEFER_TASKRUN
#define IORING_SETUP_DEFER_TASKRUN (1U << 13)
#endif

namespace dsv41 {

namespace {

inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

inline uint64_t mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

void pread_all(int fd, void* dst, size_t n, uint64_t off) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < n) {
    ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) throw std::runtime_error("Engram pread failed");
    done += static_cast<size_t>(r);
  }
}

}  // namespace

EngramReader::~EngramReader() { shutdown(); }

void EngramReader::init_luts() {
  for (int b = 0; b < 256; ++b) {
    int sign = (b & 0x80) ? -1 : 1;
    int exp = (b >> 3) & 15;
    int man = b & 7;
    e4m3_lut_[b] = (exp == 0)
        ? sign * std::ldexp(static_cast<float>(man), -9)
        : sign * std::ldexp(1.0f + man * 0.125f, exp - 7);
    uint32_t u = static_cast<uint32_t>(b) << 23;
    float sf = 0.0f;
    std::memcpy(&sf, &u, 4);
    e8m0_lut_[b] = sf;
  }
}

void EngramReader::init_lru(size_t cache_mib) {
  free_lru();
  if (cache_mib == 0) return;
  constexpr size_t kRowBytes = Config::ENGRAM_HEAD_DIM * sizeof(uint16_t); // 512 B
  size_t cap = (cache_mib << 20) / kRowBytes;
  if (cap < 1024) cap = 1024;
  // Power-of-2 capacity for clean 2x hash table sizing
  uint32_t p2 = 1024;
  while ((size_t)p2 * 2 <= cap && p2 < (1u << 24)) p2 <<= 1;
  lru_cap_ = p2;
  uint32_t ht_cap = p2 * 2;
  ht_mask_ = ht_cap - 1;
  lru_data_bytes_ = static_cast<size_t>(lru_cap_) * kRowBytes;

  void* mem = ::mmap(nullptr, lru_data_bytes_, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) {
    lru_cap_ = 0;
    lru_data_bytes_ = 0;
    return;
  }
  ::madvise(mem, lru_data_bytes_, MADV_NOHUGEPAGE);
  lru_data_ = static_cast<uint16_t*>(mem);
  lru_keys_.assign(lru_cap_, UINT64_MAX);
  lru_prev_.assign(lru_cap_, kNil);
  lru_next_.assign(lru_cap_, kNil);
  ht_slot_.assign(ht_cap, kNil);
  lru_used_ = 0;
  lru_head_ = kNil;
  lru_tail_ = kNil;
}

void EngramReader::free_lru() {
  if (lru_data_) {
    ::munmap(lru_data_, lru_data_bytes_);
    lru_data_ = nullptr;
  }
  lru_data_bytes_ = 0;
  lru_cap_ = 0;
  lru_used_ = 0;
  lru_head_ = kNil;
  lru_tail_ = kNil;
  lru_keys_.clear();
  lru_prev_.clear();
  lru_next_.clear();
  ht_slot_.clear();
}

void EngramReader::init_uring() {
  free_uring();
  struct io_uring_params p {};
  // Wave 41 (Report #4 §0.2): SINGLE_ISSUER | DEFER_TASKRUN cuts io_uring overhead (with clean fallback)
  p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
  int fd = static_cast<int>(::syscall(__NR_io_uring_setup, 512u, &p));
  if (fd < 0) {
    std::memset(&p, 0, sizeof(p));
    fd = static_cast<int>(::syscall(__NR_io_uring_setup, 512u, &p));
  }
  if (fd < 0) return;
  size_t sring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
  size_t cring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
  size_t sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
  void* sq_p = ::mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
  void* cq_p = ::mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
  void* sqe_p = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
  if (sq_p == MAP_FAILED || cq_p == MAP_FAILED || sqe_p == MAP_FAILED) {
    if (sq_p != MAP_FAILED) ::munmap(sq_p, sring_sz);
    if (cq_p != MAP_FAILED) ::munmap(cq_p, cring_sz);
    if (sqe_p != MAP_FAILED) ::munmap(sqe_p, sqes_sz);
    ::close(fd);
    return;
  }
  uring_.fd = fd;
  uring_.sq_ptr = sq_p;   uring_.sq_sz = sring_sz;
  uring_.cq_ptr = cq_p;   uring_.cq_sz = cring_sz;
  uring_.sqe_ptr = sqe_p; uring_.sqe_sz = sqes_sz;
  uring_.sq_head  = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.head);
  uring_.sq_tail  = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.tail);
  uring_.sq_mask  = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.ring_mask);
  uring_.sq_array = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.array);
  uring_.cq_head  = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_p) + p.cq_off.head);
  uring_.cq_tail  = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_p) + p.cq_off.tail);
  uring_.cq_mask  = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_p) + p.cq_off.ring_mask);
  uring_.sqes = sqe_p;
  uring_.cqes = static_cast<char*>(cq_p) + p.cq_off.cqes;
  uring_.ok = true;
}

void EngramReader::free_uring() {
  if (uring_.sqe_ptr) ::munmap(uring_.sqe_ptr, uring_.sqe_sz);
  if (uring_.cq_ptr)  ::munmap(uring_.cq_ptr, uring_.cq_sz);
  if (uring_.sq_ptr)  ::munmap(uring_.sq_ptr, uring_.sq_sz);
  if (uring_.fd >= 0) ::close(uring_.fd);
  uring_ = UringCtx{};
}

const uint16_t* EngramReader::lru_lookup_touch(uint64_t key) {
  if (lru_cap_ == 0) return nullptr;
  uint32_t h = static_cast<uint32_t>(mix64(key)) & ht_mask_;
  while (true) {
    uint32_t s = ht_slot_[h];
    if (s == kNil) return nullptr;
    if (lru_keys_[s] == key) {
      // Move to MRU head if not already head
      if (s != lru_head_) {
        uint32_t p = lru_prev_[s];
        uint32_t n = lru_next_[s];
        if (p != kNil) lru_next_[p] = n;
        if (n != kNil) lru_prev_[n] = p;
        else lru_tail_ = p;
        lru_prev_[s] = kNil;
        lru_next_[s] = lru_head_;
        if (lru_head_ != kNil) lru_prev_[lru_head_] = s;
        lru_head_ = s;
        if (lru_tail_ == kNil) lru_tail_ = s;
      }
      return lru_data_ + static_cast<size_t>(s) * Config::ENGRAM_HEAD_DIM;
    }
    h = (h + 1) & ht_mask_;
  }
}

uint16_t* EngramReader::lru_insert(uint64_t key) {
  if (lru_cap_ == 0) return nullptr;
  uint32_t slot = kNil;
  if (lru_used_ < lru_cap_) {
    slot = lru_used_++;
  } else {
    // Evict LRU tail & backward-shift-delete from open-addressed hash table
    slot = lru_tail_;
    uint64_t old_key = lru_keys_[slot];
    uint32_t p = lru_prev_[slot];
    lru_tail_ = p;
    if (p != kNil) lru_next_[p] = kNil;
    else lru_head_ = kNil;

    uint32_t idx = static_cast<uint32_t>(mix64(old_key)) & ht_mask_;
    while (ht_slot_[idx] != slot) idx = (idx + 1) & ht_mask_;
    uint32_t hole = idx;
    uint32_t cur = (hole + 1) & ht_mask_;
    while (ht_slot_[cur] != kNil) {
      uint32_t sc = ht_slot_[cur];
      uint32_t home = static_cast<uint32_t>(mix64(lru_keys_[sc])) & ht_mask_;
      // Move sc to hole if hole lies cyclically in [home, cur)
      bool in_range = (home <= cur) ? (hole >= home && hole < cur)
                                    : (hole >= home || hole < cur);
      if (in_range) {
        ht_slot_[hole] = sc;
        hole = cur;
      }
      cur = (cur + 1) & ht_mask_;
    }
    ht_slot_[hole] = kNil;
  }

  lru_keys_[slot] = key;
  lru_prev_[slot] = kNil;
  lru_next_[slot] = lru_head_;
  if (lru_head_ != kNil) lru_prev_[lru_head_] = slot;
  lru_head_ = slot;
  if (lru_tail_ == kNil) lru_tail_ = slot;

  uint32_t h = static_cast<uint32_t>(mix64(key)) & ht_mask_;
  while (ht_slot_[h] != kNil) h = (h + 1) & ht_mask_;
  ht_slot_[h] = slot;
  return lru_data_ + static_cast<size_t>(slot) * Config::ENGRAM_HEAD_DIM;
}

bool EngramReader::init(const CheckpointIndex& ckpt, const std::string& meta_bin_path,
                        size_t lru_cache_mib) {
  shutdown();
  ready_ = false;
  init_luts();

  for (int li = 0; li < 2; ++li) {
    int lid = Config::ENGRAM_LAYER_IDS[li];
    char kw[64], ks[64];
    std::snprintf(kw, sizeof(kw), "layers.%d.engram.embed.weight", lid);
    std::snprintf(ks, sizeof(ks), "layers.%d.engram.embed.scale", lid);
    const TensorLoc* tw = ckpt.find(kw);
    const TensorLoc* ts = ckpt.find(ks);
    if (!tw || !ts) return false;
    tables_[li].fd_w = ckpt.shard(tw->shard_idx).fd_buffered;
    tables_[li].off_w = tw->abs_offset;
    tables_[li].fd_s = ckpt.shard(ts->shard_idx).fd_buffered;
    tables_[li].off_s = ts->abs_offset;
    ::posix_fadvise(tables_[li].fd_w, 0, 0, POSIX_FADV_RANDOM);
    ::posix_fadvise(tables_[li].fd_s, 0, 0, POSIX_FADV_RANDOM);
    tables_[li].num_rows = Config::ENGRAM_NUM_EMBED[li];
    tables_[li].valid = true;
  }

  std::ifstream f(meta_bin_path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "[Engram] meta file not found: %s (Engram disabled until generated)\n",
                 meta_bin_path.c_str());
    return false;
  }
  uint32_t magic = 0, vocab = 0;
  f.read(reinterpret_cast<char*>(&magic), 4);
  f.read(reinterpret_cast<char*>(&vocab), 4);
  f.read(reinterpret_cast<char*>(&pad_id_), 4);
  if (magic != 0x454E4731u || vocab != Config::VOCAB_SIZE) {
    throw std::runtime_error("Engram meta magic/vocab mismatch");
  }
  token_map_.resize(vocab);
  f.read(reinterpret_cast<char*>(token_map_.data()), vocab * sizeof(int32_t));
  f.read(reinterpret_cast<char*>(primes_), sizeof(primes_));
  f.read(reinterpret_cast<char*>(offsets_), sizeof(offsets_));
  f.read(reinterpret_cast<char*>(mult_), sizeof(mult_));
  if (!f) throw std::runtime_error("Engram meta truncated");

  init_lru(lru_cache_mib);
  stop_ = false;
  req_gen_ = 0;
  done_gen_[0] = done_gen_[1] = 0;
  worker_err_.clear();
  worker_ = std::thread(&EngramReader::worker_loop, this);
  // Wait for worker_loop to initialize io_uring on its own thread (required by IORING_SETUP_SINGLE_ISSUER!)
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return done_gen_[0] == 1; });
    done_gen_[0] = 0;
  }

  ready_ = true;
  std::fprintf(stderr,
               "[Engram] initialized (2 SSD tables, pad_id=%d, O(1) BF16 LRU=%u rows / %.0f MiB, io_uring=%d)\n",
               pad_id_, lru_cap_, lru_data_bytes_ / (1024.0 * 1024.0), (int)uring_.ok);
  return true;
}

void EngramReader::shutdown() {
  if (worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_req_.notify_all();
    worker_.join();
  }
  uint64_t tot = stat_hits_ + stat_misses_ + stat_dedups_;
  if (tot > 0) {
    std::fprintf(stderr,
                 "[Engram] stats: hits=%llu dedup=%llu misses=%llu (hit+dedup=%.1f%%, nowait=%llu, uring=%llu)\n",
                 (unsigned long long)stat_hits_, (unsigned long long)stat_dedups_,
                 (unsigned long long)stat_misses_,
                 100.0 * static_cast<double>(stat_hits_ + stat_dedups_) / static_cast<double>(tot),
                 (unsigned long long)stat_nowait_, (unsigned long long)stat_uring_);
  }
  free_uring();
  free_lru();
  ready_ = false;
}

int64_t EngramReader::compress_token(int32_t tid) const {
  if (tid == Config::IMAGE_TOKEN_ID) return -1;
  return (tid >= 0 && tid < static_cast<int32_t>(token_map_.size()))
             ? static_cast<int64_t>(token_map_[tid])
             : static_cast<int64_t>(pad_id_);
}

std::array<int64_t, 4> EngramReader::current_tail4() const {
  std::array<int64_t, 4> out{-1, -1, -1, -1};
  const int sz = static_cast<int>(history_.size());
  for (int s = 0; s < 4; ++s) {
    int idx = sz - 1 - s;
    out[s] = (idx >= 0) ? history_[static_cast<size_t>(idx)] : -1;
  }
  return out;
}

void EngramReader::push_tokens(const int32_t* tokens, int n) {
  if (!ready_) return;
  for (int i = 0; i < n; ++i) {
    history_.push_back(compress_token(tokens[i]));
  }
}

void EngramReader::read_layer_rows(int li, int n, int hist_len) {
  constexpr int kCols = Config::ENGRAM_HASH_COLS; // 24
  constexpr int kDim = Config::ENGRAM_HEAD_DIM;   // 256
  constexpr int kScBytes = kDim / 32;             // 8
  const size_t total = static_cast<size_t>(n) * kCols;
  stage_bf16_[li].resize(total * kDim);
  row_ids_buf_.resize(total);
  const auto& tb = tables_[li];

  // 1. Compute all row indices (lookback stops at start-of-seq OR any DEAD = -1 image token!)
  for (int j = 0; j < n; ++j) {
    int p = hist_len - n + j;
    uint64_t rolling = 0;
    bool blocked = false;
    for (int shift = 0; shift < Config::ENGRAM_MAX_NGRAM; ++shift) {
      int64_t raw = -1;
      if (req_batch_mode_) {
        raw = snap_batch_tails_[static_cast<size_t>(j)][static_cast<size_t>(shift)];
        if (raw == -1) blocked = true;
      } else {
        raw = (p >= shift) ? snap_hist_[p - shift] : -1;
        if (p < shift || raw == -1) blocked = true;
      }
      int64_t tok = blocked ? pad_id_ : raw;
      uint64_t prod = static_cast<uint64_t>(tok) * mult_[li][shift];
      rolling = (shift == 0) ? prod : (rolling ^ prod);
      if (shift == 0) continue;
      for (int h = 0; h < Config::ENGRAM_N_HEADS; ++h) {
        int col = (shift - 1) * Config::ENGRAM_N_HEADS + h;
        row_ids_buf_[static_cast<size_t>(j) * kCols + col] =
            (rolling % primes_[li][col]) + offsets_[li][col];
      }
    }
  }

  // 2. O(1) Hot-Row BF16 LRU probe + in-batch deduplication of cold misses!
  struct MissItem {
    uint64_t row_id;
    size_t first_pos;
  };
  std::vector<MissItem> misses;
  std::vector<std::pair<size_t, size_t>> dup_copies; // (dst_pos, miss_idx)
  std::unordered_map<uint64_t, size_t> miss_map;
  misses.reserve(std::min<size_t>(total, 256));
  const uint64_t layer_bit = static_cast<uint64_t>(li) << 63;

  for (size_t idx = 0; idx < total; ++idx) {
    uint64_t r = row_ids_buf_[idx];
    const uint16_t* cached = lru_lookup_touch(layer_bit | r);
    if (cached) {
      std::memcpy(stage_bf16_[li].data() + idx * kDim, cached, kDim * sizeof(uint16_t));
      stat_hits_++;
    } else {
      auto it = miss_map.find(r);
      if (it != miss_map.end()) {
        dup_copies.emplace_back(idx, it->second);
        stat_dedups_++;
      } else {
        size_t mi = misses.size();
        miss_map.emplace(r, mi);
        misses.push_back({r, idx});
        stat_misses_++;
      }
    }
  }

  const size_t nm = misses.size();
  if (nm == 0) return;

  raw_w_buf_.resize(nm * kDim);
  raw_s_buf_.resize(nm * kScBytes);

  // Wave 41 (Report #4 §0.2): Skip 0.039%-hit RWF_NOWAIT preadv2; batch directly to io_uring with RWF_DONTCACHE!
  // Prevents multi-GiB Linux Page Cache leaks under swapoff -a (unlocks stable 102+ GiB ExpertCache!)
  struct ColdOp {
    int fd;
    void* dst;
    uint32_t len;
    uint64_t off;
  };
  std::vector<ColdOp> cold_ops;
  cold_ops.reserve(nm * 2);
  for (size_t i = 0; i < nm; ++i) {
    uint64_t r = misses[i].row_id;
    cold_ops.push_back({tb.fd_w, raw_w_buf_.data() + i * kDim, kDim, tb.off_w + r * kDim});
    cold_ops.push_back({tb.fd_s, raw_s_buf_.data() + i * kScBytes, kScBytes, tb.off_s + r * kScBytes});
  }

  // 4. Persistent io_uring (QD=256, RWF_DONTCACHE) batched SSD reads for all cold misses!
  if (!cold_ops.empty()) {
    if (uring_.ok) {
      stat_uring_ += cold_ops.size();
      const uint32_t smask = *uring_.sq_mask;
      const uint32_t cmask = *uring_.cq_mask;
      auto* sqes = static_cast<struct io_uring_sqe*>(uring_.sqes);
      auto* cqes = static_cast<struct io_uring_cqe*>(uring_.cqes);
      constexpr uint32_t kMaxInflight = 256;
      static bool use_dontcache = true;

      size_t next_sub = 0;
      uint32_t inflight = 0;
      while (next_sub < cold_ops.size() || inflight > 0) {
        uint32_t stail = *uring_.sq_tail;
        uint32_t sub_this = 0;
        while (next_sub < cold_ops.size() && inflight < kMaxInflight) {
          uint32_t idx = stail & smask;
          struct io_uring_sqe& sqe = sqes[idx];
          std::memset(&sqe, 0, sizeof(sqe));
          sqe.opcode = IORING_OP_READ;
          sqe.fd = cold_ops[next_sub].fd;
          sqe.off = cold_ops[next_sub].off;
          sqe.addr = reinterpret_cast<uint64_t>(cold_ops[next_sub].dst);
          sqe.len = cold_ops[next_sub].len;
          sqe.rw_flags = use_dontcache ? RWF_DONTCACHE : 0;
          sqe.user_data = next_sub;
          uring_.sq_array[idx] = idx;
          stail++;
          next_sub++;
          inflight++;
          sub_this++;
        }
        __atomic_store_n(uring_.sq_tail, stail, __ATOMIC_RELEASE);
        uint32_t min_c = (next_sub >= cold_ops.size()) ? inflight : std::min<uint32_t>(inflight, 32);
        int rc = static_cast<int>(::syscall(__NR_io_uring_enter, uring_.fd, sub_this, min_c,
                                            IORING_ENTER_GETEVENTS, nullptr, 0));
        if (rc < 0 && errno != EINTR) {
          throw std::runtime_error("Engram io_uring_enter failed");
        }
        uint32_t chead = *uring_.cq_head;
        uint32_t ctail = __atomic_load_n(uring_.cq_tail, __ATOMIC_ACQUIRE);
        while (chead != ctail) {
          const struct io_uring_cqe& cqe = cqes[chead & cmask];
          const auto& op = cold_ops[cqe.user_data];
          if (cqe.res < 0) {
            if (use_dontcache && (cqe.res == -EINVAL || cqe.res == -EOPNOTSUPP)) {
              use_dontcache = false;
              pread_all(op.fd, op.dst, op.len, op.off);
              ::posix_fadvise(op.fd, static_cast<off_t>(op.off), static_cast<off_t>(op.len), POSIX_FADV_DONTNEED);
            } else {
              throw std::runtime_error("Engram io_uring read error");
            }
          } else if (static_cast<uint32_t>(cqe.res) < op.len) {
            pread_all(op.fd, static_cast<uint8_t*>(op.dst) + cqe.res,
                      op.len - static_cast<uint32_t>(cqe.res), op.off + static_cast<uint64_t>(cqe.res));
          }
          chead++;
          inflight--;
        }
        __atomic_store_n(uring_.cq_head, chead, __ATOMIC_RELEASE);
      }
    } else {
      for (const auto& op : cold_ops) {
        pread_all(op.fd, op.dst, op.len, op.off);
        ::posix_fadvise(op.fd, static_cast<off_t>(op.off), static_cast<off_t>(op.len), POSIX_FADV_DONTNEED);
      }
    }
  }

  // 5. LUT-accelerated dequant into O(1) LRU slot + scatter to first_pos & duplicates!
  for (size_t i = 0; i < nm; ++i) {
    const uint8_t* wbuf = raw_w_buf_.data() + i * kDim;
    const uint8_t* sbuf = raw_s_buf_.data() + i * kScBytes;
    uint16_t* dst = stage_bf16_[li].data() + misses[i].first_pos * kDim;
    for (int b = 0; b < kScBytes; ++b) {
      const float sc = e8m0_lut_[sbuf[b]];
      const uint8_t* wb = wbuf + b * 32;
      uint16_t* db = dst + b * 32;
      for (int k = 0; k < 32; ++k) {
        db[k] = f32_to_bf16(e4m3_lut_[wb[k]] * sc);
      }
    }
    uint16_t* slot_dst = lru_insert(layer_bit | misses[i].row_id);
    if (slot_dst) std::memcpy(slot_dst, dst, kDim * sizeof(uint16_t));
  }
  for (const auto& dc : dup_copies) {
    const uint16_t* src = stage_bf16_[li].data() + misses[dc.second].first_pos * kDim;
    std::memcpy(stage_bf16_[li].data() + dc.first * kDim, src, kDim * sizeof(uint16_t));
  }
}

void EngramReader::worker_loop() {
  // Initialize io_uring on the owning worker thread so IORING_SETUP_SINGLE_ISSUER | DEFER_TASKRUN succeeds!
  init_uring();
  {
    std::lock_guard<std::mutex> lk(mu_);
    done_gen_[0] = 1;
  }
  cv_done_.notify_all();
  uint64_t handled = 0;
  while (true) {
    int n = 0;
    int hlen = 0;
    int only_li = -1;
    uint64_t gen = 0;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_req_.wait(lk, [&]() { return stop_ || req_gen_ > handled; });
      if (stop_) return;
      gen = req_gen_;
      n = req_n_;
      hlen = req_hist_len_;
      only_li = req_only_li_;
    }
    try {
      if (only_li < 0 || only_li == 0) {
        read_layer_rows(0, n, hlen);
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        done_gen_[0] = gen;
      }
      cv_done_.notify_all(); // Layer 1 unblocks immediately while Layer 14 streams!

      if (only_li < 0 || only_li == 1) {
        read_layer_rows(1, n, hlen);
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        done_gen_[1] = gen;
      }
      cv_done_.notify_all();
    } catch (const std::exception& ex) {
      std::lock_guard<std::mutex> lk(mu_);
      worker_err_ = ex.what();
      done_gen_[0] = done_gen_[1] = gen;
      cv_done_.notify_all();
    }
    handled = gen;
  }
}

void EngramReader::start_read_async(int n) {
  start_read_span_async(static_cast<int>(history_.size()), n, -1);
}

void EngramReader::start_read_span_async(int end_hist_len, int n, int only_li) {
  if (!ready_) return;
  // Ensure previous batch finished before reusing stage_bf16_ / snap_hist_
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return done_gen_[1] == req_gen_; });
    if (!worker_err_.empty()) {
      std::string err = worker_err_;
      worker_err_.clear();
      throw std::runtime_error(err);
    }
    snap_hist_ = history_;
    req_n_ = n;
    req_hist_len_ = std::min(end_hist_len, static_cast<int>(snap_hist_.size()));
    req_only_li_ = only_li;
    req_batch_mode_ = false;
    req_gen_++;
  }
  cv_req_.notify_one();
}

void EngramReader::start_read_batch_tails_async(const std::array<int64_t, 4>* tails, int B) {
  if (!ready_ || B <= 0) return;
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return done_gen_[1] == req_gen_; });
    if (!worker_err_.empty()) {
      std::string err = worker_err_;
      worker_err_.clear();
      throw std::runtime_error(err);
    }
    snap_batch_tails_.assign(tails, tails + B);
    req_n_ = B;
    req_hist_len_ = B;
    req_only_li_ = -1;
    req_batch_mode_ = true;
    req_gen_++;
  }
  cv_req_.notify_one();
}

void EngramReader::shrink_staging() {
  if (!ready_) return;
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&]() { return done_gen_[1] == req_gen_; });
  for (int li = 0; li < 2; ++li) {
    if (stage_bf16_[li].capacity() > 262144) {
      std::vector<uint16_t>().swap(stage_bf16_[li]);
    }
  }
  if (raw_w_buf_.capacity() > 1048576) std::vector<uint8_t>().swap(raw_w_buf_);
  if (raw_s_buf_.capacity() > 262144) std::vector<uint8_t>().swap(raw_s_buf_);
  if (row_ids_buf_.capacity() > 262144) std::vector<uint64_t>().swap(row_ids_buf_);
}

const std::vector<uint16_t>& EngramReader::wait_and_get(int li) {
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&]() { return done_gen_[li] == req_gen_; });
  if (!worker_err_.empty()) {
    std::string err = worker_err_;
    worker_err_.clear();
    throw std::runtime_error(err);
  }
  return stage_bf16_[li];
}

}  // namespace dsv41
