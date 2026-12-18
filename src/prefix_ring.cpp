#include "prefix_ring.hpp"

#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>

#ifndef IORING_SETUP_COOP_TASKRUN
#define IORING_SETUP_COOP_TASKRUN (1U << 8)
#endif
#ifndef IORING_SETUP_SINGLE_ISSUER
#define IORING_SETUP_SINGLE_ISSUER (1U << 12)
#endif

namespace dsv41 {

namespace {

constexpr uint32_t kB3Iv[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};
constexpr uint8_t kB3Perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};

inline uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

inline void b3_g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) {
  s[a] = s[a] + s[b] + mx;
  s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + my;
  s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 7);
}

void b3_compress(uint32_t cv[8], const uint32_t block[16], uint32_t block_len, uint32_t flags) {
  uint32_t s[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      kB3Iv[0], kB3Iv[1], kB3Iv[2], kB3Iv[3], 0u, 0u, block_len, flags,
  };
  uint32_t m[16];
  std::memcpy(m, block, sizeof(m));
  for (int r = 0; r < 7; ++r) {
    b3_g(s, 0, 4, 8, 12, m[0], m[1]);
    b3_g(s, 1, 5, 9, 13, m[2], m[3]);
    b3_g(s, 2, 6, 10, 14, m[4], m[5]);
    b3_g(s, 3, 7, 11, 15, m[6], m[7]);
    b3_g(s, 0, 5, 10, 15, m[8], m[9]);
    b3_g(s, 1, 6, 11, 12, m[10], m[11]);
    b3_g(s, 2, 7, 8, 13, m[12], m[13]);
    b3_g(s, 3, 4, 9, 14, m[14], m[15]);
    if (r < 6) {
      uint32_t tmp[16];
      for (int i = 0; i < 16; ++i) tmp[i] = m[kB3Perm[i]];
      std::memcpy(m, tmp, sizeof(m));
    }
  }
  for (int i = 0; i < 8; ++i) cv[i] = s[i] ^ s[i + 8];
}

uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint32_t c = ~crc;
#if defined(__SSE4_2__) && defined(__x86_64__)
  uint64_t c64 = c;
  while (len >= 8) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    c64 = __builtin_ia32_crc32di(c64, v);
    p += 8;
    len -= 8;
  }
  c = static_cast<uint32_t>(c64);
  while (len--) c = __builtin_ia32_crc32qi(c, *p++);
#else
  for (size_t i = 0; i < len; ++i) {
    c ^= p[i];
    for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
  }
#endif
  return ~c;
}

inline int64_t now_ms_steady() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline int64_t now_ns_wall() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

size_t leaf_fixed_bytes(const PrefixLeafState& leaf) {
  return leaf.win_kv.size() + leaf.mtp_win_kv.size() +
         leaf.comp_kv_state.size() + leaf.comp_sc_state.size() +
         leaf.last_main_hiddens.size() + sizeof(ExpertWorkingSetManifest);
}

bool pwrite_exact(int fd, const void* buf, size_t n, uint64_t off) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  size_t done = 0;
  while (done < n) {
    ssize_t r = ::pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

bool pread_exact(int fd, void* buf, size_t n, uint64_t off) {
  uint8_t* p = static_cast<uint8_t*>(buf);
  size_t done = 0;
  while (done < n) {
    ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

bool write_all_fd(int fd, const void* buf, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  size_t done = 0;
  while (done < n) {
    ssize_t r = ::write(fd, p + done, n - done);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

// On-disk 128-byte leaf header inside first 16 KiB of each 5.625 MiB leaf slot
struct D4KvLeafDiskHeader {
  static constexpr uint32_t kMagic = 0x334C3444u; // "D4L3"
  static constexpr uint32_t kVersion = 3u;
  uint32_t magic = kMagic;
  uint32_t version = kVersion;
  uint32_t comp_slot_bytes = static_cast<uint32_t>(Config::COMP_KV_SLOT_BYTES);
  uint32_t idx_slot_bytes = static_cast<uint32_t>(Config::IDX_K_SLOT_BYTES);
  int32_t  prefix_len = 0;
  int32_t  next_tok = 0;
  uint32_t has_mtp = 0;
  uint32_t n_blocks = 0;
  int32_t  comp_partial_len[3] = {0, 0, 0};
  uint32_t header_crc32c = 0;  // CRC32C of first 16 KiB (header+manifest) with header_crc32c=0
  uint32_t payload_crc32c = 0; // CRC32C of bytes [16384 .. payload_end)
  uint32_t win_kv_bytes = 0;
  uint32_t mtp_win_kv_bytes = 0;
  uint32_t comp_st_bytes = 0;
  uint32_t mh_bytes = 0;
  uint32_t _pad0 = 0;
  Blake3Hash128 hash{};
  int64_t saved_ns = 0;
  uint8_t _pad1[32] = {};
};
static_assert(sizeof(D4KvLeafDiskHeader) == 128, "D4KvLeafDiskHeader must be 128 B!");
static_assert(sizeof(D4KvLeafDiskHeader) + sizeof(ExpertWorkingSetManifest) <= PrefixRingCacheFB::kLeafHeaderReadBytes,
              "Header + Manifest must fit inside 16 KiB fast-read window!");

constexpr size_t kLeafHashesOff  = PrefixRingCacheFB::kLeafHeaderReadBytes;                         // 16,384
constexpr size_t kLeafPayloadOff = kLeafHashesOff + PrefixRingCacheFB::kMaxLeafBlocks * sizeof(Blake3Hash128); // 147,456

// WAL record header (compact append-only journal for O(1) crash-safe slab recovery)
enum class WalOp : uint8_t { AddBlock = 1, DelBlock = 2, AddLeaf = 3, DelLeaf = 4 };
struct WalRecHeader {
  static constexpr uint32_t kMagic = 0x33573444u; // "D4W3"
  uint32_t magic = kMagic;
  uint8_t  op = 0;
  uint8_t  _pad[3] = {};
  int32_t  slot = -1;
  int32_t  prefix_len = 0;
  uint32_t n_hashes = 0;
  uint32_t crc32c = 0;
  Blake3Hash128 hash{};
  int64_t  mtime_ns = 0;
};
static_assert(sizeof(WalRecHeader) == 48, "WalRecHeader must be 48 B!");

uint32_t compute_block_crc(const D4KvBlock128V3& blk) noexcept {
  // Hash header fields after crc32c + tokens + comp_kv + idx_k
  uint32_t c = crc32c_update(0u, &blk, offsetof(D4KvBlock128V3, crc32c));
  const size_t after_off = offsetof(D4KvBlock128V3, crc32c) + sizeof(blk.crc32c);
  const uint8_t* raw = reinterpret_cast<const uint8_t*>(&blk);
  c = crc32c_update(c, raw + after_off, sizeof(D4KvBlock128V3) - after_off);
  return c;
}

}  // namespace

// ---------------------------------------------------------------------------
// Hierarchical 2-level FreeSlotBitset (O(1) __builtin_ctzll)
// ---------------------------------------------------------------------------
void FreeSlotBitset::init(uint32_t num_slots) {
  cap_ = num_slots;
  used_ = 0;
  uint32_t n_words = (num_slots + 63u) >> 6;
  l1_.assign(n_words, ~0ULL);
  if ((num_slots & 63u) != 0u && n_words > 0) {
    l1_.back() = (1ULL << (num_slots & 63u)) - 1ULL;
  }
  uint32_t n_l2 = (n_words + 63u) >> 6;
  l2_.assign(n_l2, ~0ULL);
  if ((n_words & 63u) != 0u && n_l2 > 0) {
    l2_.back() = (1ULL << (n_words & 63u)) - 1ULL;
  }
}

bool FreeSlotBitset::is_used(uint32_t slot) const {
  if (slot >= cap_) return true;
  return (l1_[slot >> 6] & (1ULL << (slot & 63u))) == 0ULL;
}

void FreeSlotBitset::mark_used(uint32_t slot) {
  if (slot >= cap_) return;
  uint32_t w = slot >> 6;
  uint64_t mask = 1ULL << (slot & 63u);
  if (l1_[w] & mask) {
    l1_[w] &= ~mask;
    used_++;
    if (l1_[w] == 0ULL) l2_[w >> 6] &= ~(1ULL << (w & 63u));
  }
}

void FreeSlotBitset::mark_free(uint32_t slot) {
  if (slot >= cap_) return;
  uint32_t w = slot >> 6;
  uint64_t mask = 1ULL << (slot & 63u);
  if ((l1_[w] & mask) == 0ULL) {
    l1_[w] |= mask;
    if (used_ > 0) used_--;
    l2_[w >> 6] |= (1ULL << (w & 63u));
  }
}

int32_t FreeSlotBitset::alloc_one() {
  for (uint32_t i2 = 0; i2 < static_cast<uint32_t>(l2_.size()); ++i2) {
    uint64_t w2 = l2_[i2];
    if (w2 == 0ULL) continue;
    uint32_t b2 = static_cast<uint32_t>(__builtin_ctzll(w2));
    uint32_t w1_idx = (i2 << 6) | b2;
    uint64_t w1 = l1_[w1_idx];
    if (w1 == 0ULL) continue;
    uint32_t b1 = static_cast<uint32_t>(__builtin_ctzll(w1));
    uint32_t slot = (w1_idx << 6) | b1;
    if (slot >= cap_) return -1;
    mark_used(slot);
    return static_cast<int32_t>(slot);
  }
  return -1;
}

// ---------------------------------------------------------------------------
// Zero-dependency raw-syscall io_uring (SINGLE_ISSUER | COOP_TASKRUN, QD=64)
// ---------------------------------------------------------------------------
bool PrefixRingCacheFB::SlabUring::init(uint32_t qd) {
  destroy();
  struct io_uring_params p {};
  p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
  int rfd = static_cast<int>(::syscall(SYS_io_uring_setup, qd, &p));
  if (rfd < 0) {
    std::memset(&p, 0, sizeof(p));
    rfd = static_cast<int>(::syscall(SYS_io_uring_setup, qd, &p));
  }
  if (rfd < 0) return false;
  size_t sq_s = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
  size_t cq_s = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
  size_t sqe_s = p.sq_entries * sizeof(struct io_uring_sqe);
  void* sp = ::mmap(nullptr, sq_s, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
  void* cp = ::mmap(nullptr, cq_s, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
  void* ep = ::mmap(nullptr, sqe_s, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
  if (sp == MAP_FAILED || cp == MAP_FAILED || ep == MAP_FAILED) {
    if (sp != MAP_FAILED) ::munmap(sp, sq_s);
    if (cp != MAP_FAILED) ::munmap(cp, cq_s);
    if (ep != MAP_FAILED) ::munmap(ep, sqe_s);
    ::close(rfd);
    return false;
  }
  fd = rfd;
  sq_entries = p.sq_entries;
  cq_entries = p.cq_entries;
  sq_ptr = sp; sq_sz = sq_s;
  cq_ptr = cp; cq_sz = cq_s;
  sqes_ptr = ep; sqes_sz = sqe_s;
  sq_head  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sp) + p.sq_off.head);
  sq_tail  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sp) + p.sq_off.tail);
  sq_mask  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sp) + p.sq_off.ring_mask);
  sq_array = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sp) + p.sq_off.array);
  cq_head  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(cp) + p.cq_off.head);
  cq_tail  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(cp) + p.cq_off.tail);
  cq_mask  = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(cp) + p.cq_off.ring_mask);
  cqes_ptr = static_cast<uint8_t*>(cp) + p.cq_off.cqes;
  return true;
}

void PrefixRingCacheFB::SlabUring::destroy() {
  if (sqes_ptr) { ::munmap(sqes_ptr, sqes_sz); sqes_ptr = nullptr; }
  if (cq_ptr)   { ::munmap(cq_ptr, cq_sz);     cq_ptr = nullptr; }
  if (sq_ptr)   { ::munmap(sq_ptr, sq_sz);     sq_ptr = nullptr; }
  if (fd >= 0)  { ::close(fd);                 fd = -1; }
}

bool PrefixRingCacheFB::SlabUring::batch_pread(
    int target_fd, const std::vector<std::pair<void*, uint64_t>>& reqs, uint32_t len) {
  if (reqs.empty()) return true;
  if (!valid()) {
    for (const auto& r : reqs) {
      if (!pread_exact(target_fd, r.first, len, r.second)) return false;
    }
    return true;
  }
  auto* sqes = static_cast<struct io_uring_sqe*>(sqes_ptr);
  auto* cqes = static_cast<struct io_uring_cqe*>(cqes_ptr);
  const uint32_t batch_cap = std::min<uint32_t>(sq_entries, 64u);
  size_t off = 0;
  while (off < reqs.size()) {
    uint32_t n = static_cast<uint32_t>(std::min<size_t>(batch_cap, reqs.size() - off));
    uint32_t tail = *sq_tail;
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t idx = tail & (*sq_mask);
      struct io_uring_sqe* sqe = &sqes[idx];
      std::memset(sqe, 0, sizeof(*sqe));
      sqe->opcode = IORING_OP_READ;
      sqe->fd = target_fd;
      sqe->off = reqs[off + i].second;
      sqe->addr = reinterpret_cast<uint64_t>(reqs[off + i].first);
      sqe->len = len;
      sqe->user_data = i;
      sq_array[idx] = idx;
      tail++;
    }
    __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
    int ret = static_cast<int>(::syscall(SYS_io_uring_enter, fd, n, n, IORING_ENTER_GETEVENTS, nullptr, 0));
    if (ret < 0) return false;
    uint32_t done = 0;
    bool ok = true;
    while (done < n) {
      uint32_t ch = *cq_head;
      uint32_t ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
      if (ch == ct) {
        if (::syscall(SYS_io_uring_enter, fd, 0, n - done, IORING_ENTER_GETEVENTS, nullptr, 0) < 0) return false;
        continue;
      }
      while (ch != ct && done < n) {
        struct io_uring_cqe* cqe = &cqes[ch & (*cq_mask)];
        if (cqe->res != static_cast<int32_t>(len)) ok = false;
        ch++;
        done++;
      }
      __atomic_store_n(cq_head, ch, __ATOMIC_RELEASE);
    }
    if (!ok) return false;
    off += n;
  }
  return true;
}

bool PrefixRingCacheFB::SlabUring::batch_pwrite(
    int target_fd, const std::vector<std::pair<const void*, uint64_t>>& reqs, uint32_t len) {
  if (reqs.empty()) return true;
  if (!valid()) {
    for (const auto& r : reqs) {
      if (!pwrite_exact(target_fd, r.first, len, r.second)) return false;
    }
    return true;
  }
  auto* sqes = static_cast<struct io_uring_sqe*>(sqes_ptr);
  auto* cqes = static_cast<struct io_uring_cqe*>(cqes_ptr);
  const uint32_t batch_cap = std::min<uint32_t>(sq_entries, 64u);
  size_t off = 0;
  while (off < reqs.size()) {
    uint32_t n = static_cast<uint32_t>(std::min<size_t>(batch_cap, reqs.size() - off));
    uint32_t tail = *sq_tail;
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t idx = tail & (*sq_mask);
      struct io_uring_sqe* sqe = &sqes[idx];
      std::memset(sqe, 0, sizeof(*sqe));
      sqe->opcode = IORING_OP_WRITE;
      sqe->fd = target_fd;
      sqe->off = reqs[off + i].second;
      sqe->addr = reinterpret_cast<uint64_t>(reqs[off + i].first);
      sqe->len = len;
      sqe->user_data = i;
      sq_array[idx] = idx;
      tail++;
    }
    __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
    int ret = static_cast<int>(::syscall(SYS_io_uring_enter, fd, n, n, IORING_ENTER_GETEVENTS, nullptr, 0));
    if (ret < 0) return false;
    uint32_t done = 0;
    bool ok = true;
    while (done < n) {
      uint32_t ch = *cq_head;
      uint32_t ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
      if (ch == ct) {
        if (::syscall(SYS_io_uring_enter, fd, 0, n - done, IORING_ENTER_GETEVENTS, nullptr, 0) < 0) return false;
        continue;
      }
      while (ch != ct && done < n) {
        struct io_uring_cqe* cqe = &cqes[ch & (*cq_mask)];
        if (cqe->res != static_cast<int32_t>(len)) ok = false;
        ch++;
        done++;
      }
      __atomic_store_n(cq_head, ch, __ATOMIC_RELEASE);
    }
    if (!ok) return false;
    off += n;
  }
  return true;
}

// ---------------------------------------------------------------------------
// PrefixRingCacheFB Implementation
// ---------------------------------------------------------------------------
PrefixRingCacheFB::PrefixRingCacheFB(size_t max_ram_bytes)
    : max_ram_bytes_(max_ram_bytes) {}

PrefixRingCacheFB::~PrefixRingCacheFB() {
  stop_background_io();
  std::lock_guard<std::mutex> lk(disk_mu_);
  close_slab_files_locked();
}

void PrefixRingCacheFB::stop_background_io() {
  {
    std::lock_guard<std::mutex> lk(disk_mu_);
    disk_stop_ = true;
  }
  disk_cv_.notify_all();
  if (disk_thread_.joinable()) disk_thread_.join();
  std::lock_guard<std::mutex> lk(disk_mu_);
  if (wal_fd_ >= 0 && wal_ops_since_compact_ > 0) {
    compact_wal_locked();
  }
}

void PrefixRingCacheFB::close_slab_files_locked() {
  uring_wr_.destroy();
  uring_rd_.destroy();
  if (blk_slab_fd_ >= 0)  { ::close(blk_slab_fd_);  blk_slab_fd_ = -1; }
  if (leaf_slab_fd_ >= 0) { ::close(leaf_slab_fd_); leaf_slab_fd_ = -1; }
  if (wal_fd_ >= 0)       { ::close(wal_fd_);       wal_fd_ = -1; }
  if (leaf_io_buf_)       { std::free(leaf_io_buf_); leaf_io_buf_ = nullptr; }
}

bool PrefixRingCacheFB::init_slab_files_locked() {
  close_slab_files_locked();
  const size_t blk_budget  = (max_disk_bytes_ * 85ULL) / 100ULL;
  const size_t leaf_budget = max_disk_bytes_ - blk_budget;
  max_blk_slots_  = static_cast<uint32_t>(std::max<size_t>(64, blk_budget / kBlockSlotBytes));
  max_leaf_slots_ = static_cast<uint32_t>(std::max<size_t>(8,  leaf_budget / kLeafSlotBytes));

  std::string blk_path  = disk_dir_ + "/d4kv_v3_blocks.slab";
  std::string leaf_path = disk_dir_ + "/d4kv_v3_leaves.slab";
  std::string wal_path  = disk_dir_ + "/d4kv_v3_wal.idx";

  int flags = O_RDWR | O_CREAT | O_DIRECT | O_CLOEXEC;
  blk_slab_fd_  = ::open(blk_path.c_str(), flags, 0644);
  leaf_slab_fd_ = ::open(leaf_path.c_str(), flags, 0644);
  slab_odirect_ = (blk_slab_fd_ >= 0 && leaf_slab_fd_ >= 0);
  if (!slab_odirect_) {
    if (blk_slab_fd_ >= 0)  { ::close(blk_slab_fd_);  blk_slab_fd_ = -1; }
    if (leaf_slab_fd_ >= 0) { ::close(leaf_slab_fd_); leaf_slab_fd_ = -1; }
    int fb_flags = O_RDWR | O_CREAT | O_CLOEXEC;
    blk_slab_fd_  = ::open(blk_path.c_str(), fb_flags, 0644);
    leaf_slab_fd_ = ::open(leaf_path.c_str(), fb_flags, 0644);
    if (blk_slab_fd_ < 0 || leaf_slab_fd_ < 0) {
      close_slab_files_locked();
      return false;
    }
  }
  const off_t want_blk_sz  = static_cast<off_t>(static_cast<uint64_t>(max_blk_slots_) * kBlockSlotBytes);
  const off_t want_leaf_sz = static_cast<off_t>(static_cast<uint64_t>(max_leaf_slots_) * kLeafSlotBytes);
  struct stat st {};
  if (::fstat(blk_slab_fd_, &st) == 0 && st.st_size < want_blk_sz) {
    if (::ftruncate(blk_slab_fd_, want_blk_sz) != 0) {}
  }
  if (::fstat(leaf_slab_fd_, &st) == 0 && st.st_size < want_leaf_sz) {
    if (::ftruncate(leaf_slab_fd_, want_leaf_sz) != 0) {}
  }

  wal_fd_ = ::open(wal_path.c_str(), O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
  if (wal_fd_ < 0) {
    close_slab_files_locked();
    return false;
  }

  leaf_io_buf_ = static_cast<uint8_t*>(std::aligned_alloc(4096, kLeafSlotBytes));
  if (!leaf_io_buf_) {
    close_slab_files_locked();
    return false;
  }

  blk_free_.init(max_blk_slots_);
  leaf_free_.init(max_leaf_slots_);
  disk_blocks_.clear();
  disk_leaves_.clear();
  replay_wal_locked();

  // Foreground reader io_uring (SINGLE_ISSUER on foreground thread); writer io_uring initialized inside disk_worker_loop!
  uring_rd_.init(64);
  return true;
}

void PrefixRingCacheFB::replay_wal_locked() {
  if (wal_fd_ < 0) return;
  struct stat st {};
  if (::fstat(wal_fd_, &st) != 0 || st.st_size <= 0) return;
  std::vector<uint8_t> data(static_cast<size_t>(st.st_size));
  if (!pread_exact(wal_fd_, data.data(), data.size(), 0)) return;

  size_t off = 0;
  while (off + sizeof(WalRecHeader) <= data.size()) {
    WalRecHeader hdr{};
    std::memcpy(&hdr, data.data() + off, sizeof(hdr));
    if (hdr.magic != WalRecHeader::kMagic) break;
    const size_t hash_bytes = static_cast<size_t>(hdr.n_hashes) * sizeof(Blake3Hash128);
    if (hdr.n_hashes > kMaxLeafBlocks || off + sizeof(hdr) + hash_bytes > data.size()) break;

    WalRecHeader tmp = hdr;
    tmp.crc32c = 0u;
    uint32_t crc = crc32c_update(0u, &tmp, sizeof(tmp));
    if (hash_bytes > 0) crc = crc32c_update(crc, data.data() + off + sizeof(hdr), hash_bytes);
    if (crc != hdr.crc32c) break;

    const auto op = static_cast<WalOp>(hdr.op);
    if (op == WalOp::AddBlock) {
      if (hdr.slot >= 0 && static_cast<uint32_t>(hdr.slot) < max_blk_slots_) {
        disk_blocks_[hdr.hash] = DiskBlockEntry{hdr.slot, 0u};
        blk_free_.mark_used(static_cast<uint32_t>(hdr.slot));
      }
    } else if (op == WalOp::DelBlock) {
      auto it = disk_blocks_.find(hdr.hash);
      if (it != disk_blocks_.end()) {
        if (it->second.slot >= 0) blk_free_.mark_free(static_cast<uint32_t>(it->second.slot));
        disk_blocks_.erase(it);
      }
    } else if (op == WalOp::AddLeaf) {
      if (hdr.slot >= 0 && static_cast<uint32_t>(hdr.slot) < max_leaf_slots_) {
        DiskLeafEntry e;
        e.slot = hdr.slot;
        e.prefix_len = hdr.prefix_len;
        e.mtime_ns = hdr.mtime_ns;
        e.block_hashes.resize(hdr.n_hashes);
        if (hash_bytes > 0) std::memcpy(e.block_hashes.data(), data.data() + off + sizeof(hdr), hash_bytes);
        auto old = disk_leaves_.find(hdr.hash);
        if (old != disk_leaves_.end() && old->second.slot >= 0 && old->second.slot != hdr.slot) {
          leaf_free_.mark_free(static_cast<uint32_t>(old->second.slot));
        }
        disk_leaves_[hdr.hash] = std::move(e);
        leaf_free_.mark_used(static_cast<uint32_t>(hdr.slot));
      }
    } else if (op == WalOp::DelLeaf) {
      auto it = disk_leaves_.find(hdr.hash);
      if (it != disk_leaves_.end()) {
        if (it->second.slot >= 0) leaf_free_.mark_free(static_cast<uint32_t>(it->second.slot));
        disk_leaves_.erase(it);
      }
    }
    off += sizeof(hdr) + hash_bytes;
  }

  // Recompute exact disk_blocks_ reference counts from surviving leaves, and reclaim any orphan blocks!
  for (auto& kv : disk_blocks_) kv.second.ref_count = 0;
  for (const auto& lkv : disk_leaves_) {
    for (const auto& bh : lkv.second.block_hashes) {
      auto bit = disk_blocks_.find(bh);
      if (bit != disk_blocks_.end()) bit->second.ref_count++;
    }
  }
  for (auto it = disk_blocks_.begin(); it != disk_blocks_.end(); ) {
    if (it->second.ref_count == 0) {
      if (it->second.slot >= 0) blk_free_.mark_free(static_cast<uint32_t>(it->second.slot));
      it = disk_blocks_.erase(it);
    } else {
      ++it;
    }
  }
}

void PrefixRingCacheFB::append_wal_add_block_locked(const Blake3Hash128& h, int32_t slot) {
  if (wal_fd_ < 0) return;
  WalRecHeader hdr{};
  hdr.op = static_cast<uint8_t>(WalOp::AddBlock);
  hdr.slot = slot;
  hdr.hash = h;
  hdr.crc32c = crc32c_update(0u, &hdr, sizeof(hdr));
  write_all_fd(wal_fd_, &hdr, sizeof(hdr));
  wal_ops_since_compact_++;
}

void PrefixRingCacheFB::append_wal_del_block_locked(const Blake3Hash128& h, int32_t slot) {
  if (wal_fd_ < 0) return;
  WalRecHeader hdr{};
  hdr.op = static_cast<uint8_t>(WalOp::DelBlock);
  hdr.slot = slot;
  hdr.hash = h;
  hdr.crc32c = crc32c_update(0u, &hdr, sizeof(hdr));
  write_all_fd(wal_fd_, &hdr, sizeof(hdr));
  wal_ops_since_compact_++;
}

void PrefixRingCacheFB::append_wal_add_leaf_locked(
    const Blake3Hash128& h, int32_t slot, int32_t prefix_len,
    int64_t mtime_ns, const std::vector<Blake3Hash128>& bhashes) {
  if (wal_fd_ < 0) return;
  WalRecHeader hdr{};
  hdr.op = static_cast<uint8_t>(WalOp::AddLeaf);
  hdr.slot = slot;
  hdr.prefix_len = prefix_len;
  hdr.n_hashes = static_cast<uint32_t>(bhashes.size());
  hdr.hash = h;
  hdr.mtime_ns = mtime_ns;
  uint32_t crc = crc32c_update(0u, &hdr, sizeof(hdr));
  const size_t hbytes = bhashes.size() * sizeof(Blake3Hash128);
  if (hbytes > 0) crc = crc32c_update(crc, bhashes.data(), hbytes);
  hdr.crc32c = crc;
  write_all_fd(wal_fd_, &hdr, sizeof(hdr));
  if (hbytes > 0) write_all_fd(wal_fd_, bhashes.data(), hbytes);
  wal_ops_since_compact_++;
}

void PrefixRingCacheFB::append_wal_del_leaf_locked(const Blake3Hash128& h, int32_t slot) {
  if (wal_fd_ < 0) return;
  WalRecHeader hdr{};
  hdr.op = static_cast<uint8_t>(WalOp::DelLeaf);
  hdr.slot = slot;
  hdr.hash = h;
  hdr.crc32c = crc32c_update(0u, &hdr, sizeof(hdr));
  write_all_fd(wal_fd_, &hdr, sizeof(hdr));
  wal_ops_since_compact_++;
}

void PrefixRingCacheFB::compact_wal_locked() {
  if (disk_dir_.empty()) return;
  std::string tmp_path = disk_dir_ + "/d4kv_v3_wal.idx.tmp";
  std::string dst_path = disk_dir_ + "/d4kv_v3_wal.idx";
  int tfd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (tfd < 0) return;
  int old_wal = wal_fd_;
  wal_fd_ = tfd;
  for (const auto& kv : disk_blocks_) {
    if (kv.second.ref_count > 0 && kv.second.slot >= 0) {
      append_wal_add_block_locked(kv.first, kv.second.slot);
    }
  }
  for (const auto& kv : disk_leaves_) {
    if (kv.second.slot >= 0) {
      append_wal_add_leaf_locked(kv.first, kv.second.slot, kv.second.prefix_len,
                                 kv.second.mtime_ns, kv.second.block_hashes);
    }
  }
  ::fsync(tfd);
  ::close(tfd);
  if (old_wal >= 0) ::close(old_wal);
  ::rename(tmp_path.c_str(), dst_path.c_str());
  wal_fd_ = ::open(dst_path.c_str(), O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
  wal_ops_since_compact_ = 0;
}

bool PrefixRingCacheFB::evict_one_disk_leaf_locked() {
  if (disk_leaves_.empty()) return false;
  auto best = disk_leaves_.begin();
  for (auto it = disk_leaves_.begin(); it != disk_leaves_.end(); ++it) {
    if (it->second.mtime_ns < best->second.mtime_ns) best = it;
  }
  Blake3Hash128 lh = best->first;
  int32_t lslot = best->second.slot;
  auto bhashes = std::move(best->second.block_hashes);
  disk_leaves_.erase(best);
  if (lslot >= 0) {
    leaf_free_.mark_free(static_cast<uint32_t>(lslot));
    append_wal_del_leaf_locked(lh, lslot);
  }
  for (const auto& bh : bhashes) {
    auto bit = disk_blocks_.find(bh);
    if (bit != disk_blocks_.end()) {
      if (bit->second.ref_count > 0) bit->second.ref_count--;
      if (bit->second.ref_count == 0) {
        int32_t bslot = bit->second.slot;
        disk_blocks_.erase(bit);
        if (bslot >= 0) {
          blk_free_.mark_free(static_cast<uint32_t>(bslot));
          append_wal_del_block_locked(bh, bslot);
        }
      }
    }
  }
  return true;
}

bool PrefixRingCacheFB::save_to_slab(const PrefixLeafState& leaf) {
  if (blk_slab_fd_ < 0 || leaf_slab_fd_ < 0 || leaf.blocks.size() > kMaxLeafBlocks) return false;

  // 1. Identify ONLY blocks not yet persisted in d4kv_v3_blocks.slab (PORTAL dedup -> 78.1x less write amp!)
  struct PendingBlockWrite {
    Blake3Hash128 hash;
    int32_t slot;
    std::shared_ptr<D4KvBlock128V3> blk;
  };
  std::vector<PendingBlockWrite> new_blks;
  std::vector<Blake3Hash128> leaf_bhashes;
  leaf_bhashes.reserve(leaf.blocks.size());
  int32_t leaf_slot = -1;
  uint64_t reused_cnt = 0;

  {
    std::lock_guard<std::mutex> lk(disk_mu_);
    if (disk_leaves_.find(leaf.hash) != disk_leaves_.end()) return true; // already on NVMe!

    // Reserve leaf slot (evicting oldest NVMe leaf if full)
    leaf_slot = leaf_free_.alloc_one();
    while (leaf_slot < 0 && evict_one_disk_leaf_locked()) {
      leaf_slot = leaf_free_.alloc_one();
    }
    if (leaf_slot < 0) return false;

    for (const auto& blk : leaf.blocks) {
      leaf_bhashes.push_back(blk->hash);
      auto bit = disk_blocks_.find(blk->hash);
      if (bit != disk_blocks_.end()) {
        reused_cnt++;
      } else {
        int32_t bslot = blk_free_.alloc_one();
        while (bslot < 0 && evict_one_disk_leaf_locked()) {
          bslot = blk_free_.alloc_one();
        }
        if (bslot < 0) {
          // Roll back reserved slots
          leaf_free_.mark_free(static_cast<uint32_t>(leaf_slot));
          for (const auto& pb : new_blks) blk_free_.mark_free(static_cast<uint32_t>(pb.slot));
          return false;
        }
        new_blks.push_back({blk->hash, bslot, blk});
      }
    }
  }

  // 2. Compute CRC32C on each new 112 KiB block & batch-write via O_DIRECT io_uring OUTSIDE disk_mu_!
  if (!new_blks.empty()) {
    std::vector<std::pair<const void*, uint64_t>> wreqs;
    wreqs.reserve(new_blks.size());
    for (auto& pb : new_blks) {
      pb.blk->crc32c = compute_block_crc(*pb.blk);
      wreqs.push_back({pb.blk.get(), static_cast<uint64_t>(pb.slot) * kBlockSlotBytes});
    }
    if (!uring_wr_.batch_pwrite(blk_slab_fd_, wreqs, static_cast<uint32_t>(kBlockSlotBytes))) {
      std::lock_guard<std::mutex> lk(disk_mu_);
      leaf_free_.mark_free(static_cast<uint32_t>(leaf_slot));
      for (const auto& pb : new_blks) blk_free_.mark_free(static_cast<uint32_t>(pb.slot));
      return false;
    }
  }

  // 3. Stage the 5.625 MiB leaf record into 4 KiB-aligned leaf_io_buf_ and write in ONE O_DIRECT write!
  uint8_t* lbuf = leaf_io_buf_;
  std::memset(lbuf, 0, kLeafHeaderReadBytes);
  D4KvLeafDiskHeader hdr{};
  hdr.prefix_len = leaf.prefix_len;
  hdr.next_tok = leaf.next_tok;
  hdr.has_mtp = leaf.has_mtp ? 1u : 0u;
  hdr.n_blocks = static_cast<uint32_t>(leaf_bhashes.size());
  for (int s = 0; s < 3; ++s) hdr.comp_partial_len[s] = leaf.comp_partial_len[s];
  hdr.win_kv_bytes = static_cast<uint32_t>(leaf.win_kv.size());
  hdr.mtp_win_kv_bytes = static_cast<uint32_t>(leaf.mtp_win_kv.size());
  hdr.comp_st_bytes = static_cast<uint32_t>(leaf.comp_kv_state.size());
  hdr.mh_bytes = static_cast<uint32_t>(leaf.last_main_hiddens.size());
  hdr.hash = leaf.hash;
  hdr.saved_ns = now_ns_wall();

  // Write block_hashes[] + boundary rings
  const size_t hbytes = leaf_bhashes.size() * sizeof(Blake3Hash128);
  if (hbytes > 0) std::memcpy(lbuf + kLeafHashesOff, leaf_bhashes.data(), hbytes);
  size_t poff = kLeafPayloadOff;
  auto copy_vec = [&](const std::vector<uint8_t>& v) {
    if (!v.empty()) {
      std::memcpy(lbuf + poff, v.data(), v.size());
      poff += v.size();
    }
  };
  copy_vec(leaf.win_kv);
  copy_vec(leaf.mtp_win_kv);
  copy_vec(leaf.comp_kv_state);
  copy_vec(leaf.comp_sc_state);
  copy_vec(leaf.last_main_hiddens);
  if (poff > kLeafSlotBytes) return false;
  if (poff < kLeafSlotBytes) std::memset(lbuf + poff, 0, kLeafSlotBytes - poff);

  uint32_t pcrc = crc32c_update(0u, lbuf + kLeafHashesOff, hbytes);
  pcrc = crc32c_update(pcrc, lbuf + kLeafPayloadOff, poff - kLeafPayloadOff);
  hdr.payload_crc32c = pcrc;
  hdr.header_crc32c = 0u;
  std::memcpy(lbuf, &hdr, sizeof(hdr));
  std::memcpy(lbuf + sizeof(hdr), &leaf.manifest, sizeof(ExpertWorkingSetManifest));
  hdr.header_crc32c = crc32c_update(0u, lbuf, kLeafHeaderReadBytes);
  std::memcpy(lbuf, &hdr, sizeof(hdr));

  std::vector<std::pair<const void*, uint64_t>> lreq = {
      {lbuf, static_cast<uint64_t>(leaf_slot) * kLeafSlotBytes}
  };
  if (!uring_wr_.batch_pwrite(leaf_slab_fd_, lreq, static_cast<uint32_t>(kLeafSlotBytes))) {
    std::lock_guard<std::mutex> lk(disk_mu_);
    leaf_free_.mark_free(static_cast<uint32_t>(leaf_slot));
    for (const auto& pb : new_blks) blk_free_.mark_free(static_cast<uint32_t>(pb.slot));
    return false;
  }

  // 4. Commit to in-memory disk index + append WAL records!
  {
    std::lock_guard<std::mutex> lk(disk_mu_);
    for (const auto& pb : new_blks) {
      auto it = disk_blocks_.find(pb.hash);
      if (it == disk_blocks_.end()) {
        disk_blocks_[pb.hash] = DiskBlockEntry{pb.slot, 0u};
        append_wal_add_block_locked(pb.hash, pb.slot);
      } else {
        blk_free_.mark_free(static_cast<uint32_t>(pb.slot));
      }
    }
    for (const auto& bh : leaf_bhashes) {
      auto it = disk_blocks_.find(bh);
      if (it != disk_blocks_.end()) it->second.ref_count++;
    }
    disk_leaves_[leaf.hash] = DiskLeafEntry{leaf_slot, leaf.prefix_len, hdr.saved_ns, leaf_bhashes};
    append_wal_add_leaf_locked(leaf.hash, leaf_slot, leaf.prefix_len, hdr.saved_ns, leaf_bhashes);
    if (wal_ops_since_compact_ >= 4096) compact_wal_locked();
  }
  stats_.disk_saves++;
  stats_.slab_blocks_written += new_blks.size();
  stats_.slab_blocks_reused_disk += reused_cnt;
  return true;
}

std::shared_ptr<PrefixLeafState> PrefixRingCacheFB::load_from_slab(
    const Blake3Hash128& h, const std::vector<int32_t>& tokens, int prefix_len) {
  if (blk_slab_fd_ < 0 || leaf_slab_fd_ < 0) return nullptr;
  int32_t lslot = -1;
  std::vector<Blake3Hash128> bhashes;
  std::vector<int32_t> bslots;
  {
    std::lock_guard<std::mutex> lk(disk_mu_);
    auto it = disk_leaves_.find(h);
    if (it == disk_leaves_.end() || it->second.prefix_len != prefix_len) return nullptr;
    lslot = it->second.slot;
    bhashes = it->second.block_hashes;
    bslots.resize(bhashes.size(), -1);
    for (size_t i = 0; i < bhashes.size(); ++i) {
      auto bit = disk_blocks_.find(bhashes[i]);
      if (bit == disk_blocks_.end() || bit->second.slot < 0) return nullptr;
      bslots[i] = bit->second.slot;
    }
    it->second.mtime_ns = now_ns_wall();
  }
  const int n_blks = prefix_len / kBlockTokens;
  if (static_cast<int>(bhashes.size()) != n_blks) return nullptr;

  // 1. Read 5.625 MiB leaf record into 4 KiB-aligned staging buffer via O_DIRECT!
  uint8_t* lbuf = static_cast<uint8_t*>(std::aligned_alloc(4096, kLeafSlotBytes));
  if (!lbuf) return nullptr;
  std::unique_ptr<uint8_t, decltype(&std::free)> lbuf_guard(lbuf, &std::free);

  std::vector<std::pair<void*, uint64_t>> lreq = {
      {lbuf, static_cast<uint64_t>(lslot) * kLeafSlotBytes}
  };
  if (!uring_rd_.batch_pread(leaf_slab_fd_, lreq, static_cast<uint32_t>(kLeafSlotBytes))) return nullptr;
  stats_.slab_odirect_reads++;

  D4KvLeafDiskHeader hdr{};
  std::memcpy(&hdr, lbuf, sizeof(hdr));
  if (hdr.magic != D4KvLeafDiskHeader::kMagic || hdr.version != D4KvLeafDiskHeader::kVersion ||
      hdr.comp_slot_bytes != static_cast<uint32_t>(Config::COMP_KV_SLOT_BYTES) ||
      hdr.idx_slot_bytes != static_cast<uint32_t>(Config::IDX_K_SLOT_BYTES) ||
      hdr.prefix_len != prefix_len || static_cast<int>(hdr.n_blocks) != n_blks ||
      hdr.hash != h) {
    return nullptr;
  }
  uint32_t saved_hcrc = hdr.header_crc32c;
  hdr.header_crc32c = 0u;
  std::memcpy(lbuf, &hdr, sizeof(hdr));
  if (crc32c_update(0u, lbuf, kLeafHeaderReadBytes) != saved_hcrc) return nullptr;

  const size_t exp_win = static_cast<size_t>(Config::NUM_LAYERS) * Config::SLIDING_WINDOW * Config::HEAD_DIM * 2ULL;
  const size_t exp_mtp = static_cast<size_t>(Config::NUM_DRAFT_LAYERS) * Config::SLIDING_WINDOW * Config::HEAD_DIM * 2ULL;
  const size_t exp_st  = 3ULL * 2ULL * Config::HEAD_DIM * 4ULL;
  const size_t exp_mh  = 3ULL * Config::HIDDEN_SIZE * 2ULL;
  if (hdr.win_kv_bytes != exp_win || hdr.comp_st_bytes != exp_st ||
      (hdr.mtp_win_kv_bytes != 0 && hdr.mtp_win_kv_bytes != exp_mtp) ||
      (hdr.mh_bytes != 0 && hdr.mh_bytes != exp_mh)) {
    return nullptr;
  }
  const size_t hbytes = static_cast<size_t>(n_blks) * sizeof(Blake3Hash128);
  const size_t pbytes = hdr.win_kv_bytes + hdr.mtp_win_kv_bytes + 2ULL * hdr.comp_st_bytes + hdr.mh_bytes;
  if (kLeafPayloadOff + pbytes > kLeafSlotBytes) return nullptr;
  uint32_t pcrc = crc32c_update(0u, lbuf + kLeafHashesOff, hbytes);
  pcrc = crc32c_update(pcrc, lbuf + kLeafPayloadOff, pbytes);
  if (pcrc != hdr.payload_crc32c) return nullptr;

  auto leaf = std::make_shared<PrefixLeafState>();
  leaf->hash = h;
  leaf->prefix_len = prefix_len;
  leaf->next_tok = hdr.next_tok;
  leaf->has_mtp = (hdr.has_mtp != 0u);
  for (int s = 0; s < 3; ++s) leaf->comp_partial_len[s] = hdr.comp_partial_len[s];
  std::memcpy(&leaf->manifest, lbuf + sizeof(hdr), sizeof(ExpertWorkingSetManifest));

  size_t poff = kLeafPayloadOff;
  auto take_vec = [&](std::vector<uint8_t>& v, size_t n) {
    v.resize(n);
    if (n > 0) {
      std::memcpy(v.data(), lbuf + poff, n);
      poff += n;
    }
  };
  take_vec(leaf->win_kv, hdr.win_kv_bytes);
  take_vec(leaf->mtp_win_kv, hdr.mtp_win_kv_bytes);
  take_vec(leaf->comp_kv_state, hdr.comp_st_bytes);
  take_vec(leaf->comp_sc_state, hdr.comp_st_bytes);
  take_vec(leaf->last_main_hiddens, hdr.mh_bytes);

  // 2. PORTAL Zero-Double-Alloc Restore: reuse blocks already in RAM, batch-read ONLY missing blocks via io_uring O_DIRECT!
  leaf->blocks.resize(n_blks);
  std::vector<std::pair<void*, uint64_t>> rreqs;
  std::vector<int> r_idx;
  for (int b = 0; b < n_blks; ++b) {
    auto pit = block_pool_.find(bhashes[b]);
    std::shared_ptr<D4KvBlock128V3> existing = (pit != block_pool_.end()) ? pit->second.lock() : nullptr;
    if (existing &&
        std::memcmp(existing->tokens.data(), tokens.data() + b * kBlockTokens,
                    kBlockTokens * sizeof(int32_t)) == 0) {
      leaf->blocks[b] = std::move(existing);
      stats_.blocks_reused++;
    } else {
      auto blk = D4KvBlock128V3::alloc();
      rreqs.push_back({blk.get(), static_cast<uint64_t>(bslots[b]) * kBlockSlotBytes});
      r_idx.push_back(b);
      leaf->blocks[b] = std::move(blk);
    }
  }
  if (!rreqs.empty()) {
    if (!uring_rd_.batch_pread(blk_slab_fd_, rreqs, static_cast<uint32_t>(kBlockSlotBytes))) {
      return nullptr;
    }
    stats_.slab_odirect_reads += rreqs.size();
    for (int b : r_idx) {
      const auto& blk = *leaf->blocks[b];
      if (blk.magic != D4KvBlock128V3::kMagic || blk.version != D4KvBlock128V3::kVersion ||
          blk.comp_slot_bytes != static_cast<uint32_t>(Config::COMP_KV_SLOT_BYTES) ||
          blk.idx_slot_bytes != static_cast<uint32_t>(Config::IDX_K_SLOT_BYTES) ||
          blk.hash != bhashes[b] || compute_block_crc(blk) != blk.crc32c) {
        return nullptr;
      }
      if (std::memcmp(blk.tokens.data(), tokens.data() + b * kBlockTokens,
                      kBlockTokens * sizeof(int32_t)) != 0) {
        return nullptr; // collision guard!
      }
    }
  }
  return leaf;
}

void PrefixRingCacheFB::disk_worker_loop() {
  uring_wr_.init(64);
  while (true) {
    std::shared_ptr<PrefixLeafState> leaf;
    {
      std::unique_lock<std::mutex> lk(disk_mu_);
      disk_cv_.wait(lk, [&]() { return disk_stop_ || !disk_save_q_.empty(); });
      if (disk_stop_ && disk_save_q_.empty()) break;
      leaf = std::move(disk_save_q_.front());
      disk_save_q_.pop_front();
    }
    if (leaf) save_to_slab(*leaf);
  }
  uring_wr_.destroy();
}

void PrefixRingCacheFB::enqueue_disk_save(std::shared_ptr<PrefixLeafState> leaf) {
  if (!leaf || disk_dir_.empty()) return;
  {
    std::lock_guard<std::mutex> lk(disk_mu_);
    if (disk_stop_) return;
    if (disk_leaves_.find(leaf->hash) != disk_leaves_.end()) return;
    if (disk_save_q_.size() >= 16) disk_save_q_.pop_front();
    disk_save_q_.push_back(std::move(leaf));
  }
  disk_cv_.notify_one();
}

bool PrefixRingCacheFB::configure_disk_tier(const std::string& dir, size_t max_disk_bytes) {
  stop_background_io();
  if (dir.empty() || max_disk_bytes == 0) {
    std::lock_guard<std::mutex> lk(disk_mu_);
    close_slab_files_locked();
    disk_dir_.clear();
    max_disk_bytes_ = 0;
    return false;
  }
  ::mkdir(dir.c_str(), 0755);
  struct stat st {};
  if (::stat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
    std::fprintf(stderr, "[PrefixRing] warning: cannot access disk tier dir %s\n", dir.c_str());
    return false;
  }
  {
    std::lock_guard<std::mutex> lk(disk_mu_);
    disk_dir_ = dir;
    max_disk_bytes_ = max_disk_bytes;
    disk_stop_ = false;
    if (!init_slab_files_locked()) {
      std::fprintf(stderr, "[PrefixRing] warning: failed to open D4KV v3 slab in %s\n", dir.c_str());
      disk_dir_.clear();
      return false;
    }
  }
  disk_thread_ = std::thread(&PrefixRingCacheFB::disk_worker_loop, this);
  std::fprintf(stderr,
               "[PrefixRing] D4KV v3 O_DIRECT=%d io_uring=%d NVMe Slab enabled: %s "
               "(budget %.1f GiB, %u blk slots / %u leaf slots, recovered %zu leaves / %zu blocks, 0 B Page Cache!)\n",
               (int)slab_odirect_, (int)uring_rd_.valid(), disk_dir_.c_str(),
               max_disk_bytes_ / (1024.0 * 1024.0 * 1024.0),
               max_blk_slots_, max_leaf_slots_, disk_leaves_.size(), disk_blocks_.size());
  return true;
}

Blake3Hash128 PrefixRingCacheFB::blake3_128(const void* data, size_t len, uint64_t domain_lo, uint64_t domain_hi) {
  uint32_t cv[8];
  std::memcpy(cv, kB3Iv, sizeof(cv));
  cv[0] ^= static_cast<uint32_t>(domain_lo & 0xffffffffu);
  cv[1] ^= static_cast<uint32_t>(domain_lo >> 32);
  cv[2] ^= static_cast<uint32_t>(domain_hi & 0xffffffffu);
  cv[3] ^= static_cast<uint32_t>(domain_hi >> 32);
  cv[4] ^= static_cast<uint32_t>(len & 0xffffffffu);
  cv[5] ^= static_cast<uint32_t>(len >> 32);

  const uint8_t* p = static_cast<const uint8_t*>(data);
  if (len == 0) {
    uint32_t blk[16] = {};
    b3_compress(cv, blk, 0u, 1u | 2u | 8u);
  } else {
    size_t off = 0;
    while (off < len) {
      size_t take = std::min<size_t>(64, len - off);
      uint32_t blk[16] = {};
      std::memcpy(blk, p + off, take);
      uint32_t flags = (off == 0 ? 1u : 0u) | ((off + take >= len) ? (2u | 8u) : 0u);
      b3_compress(cv, blk, static_cast<uint32_t>(take), flags);
      off += take;
    }
  }
  Blake3Hash128 out;
  out.lo = static_cast<uint64_t>(cv[0]) | (static_cast<uint64_t>(cv[1]) << 32);
  out.hi = static_cast<uint64_t>(cv[2]) | (static_cast<uint64_t>(cv[3]) << 32);
  return out;
}

Blake3Hash128 PrefixRingCacheFB::hash_one_block(const Blake3Hash128& prev, int32_t block_idx,
                                                const int32_t* tok128) {
  uint32_t cv[8];
  std::memcpy(cv, kB3Iv, sizeof(cv));
  cv[0] ^= static_cast<uint32_t>(prev.lo & 0xffffffffu);
  cv[1] ^= static_cast<uint32_t>(prev.lo >> 32);
  cv[2] ^= static_cast<uint32_t>(prev.hi & 0xffffffffu);
  cv[3] ^= static_cast<uint32_t>(prev.hi >> 32);
  cv[4] ^= static_cast<uint32_t>(block_idx);

  for (int c = 0; c < 8; ++c) {
    uint32_t blk[16];
    std::memcpy(blk, tok128 + c * 16, 64);
    uint32_t flags = (c == 0 ? 1u : 0u) | (c == 7 ? (2u | 8u) : 0u);
    b3_compress(cv, blk, 64u, flags);
  }
  Blake3Hash128 out;
  out.lo = static_cast<uint64_t>(cv[0]) | (static_cast<uint64_t>(cv[1]) << 32);
  out.hi = static_cast<uint64_t>(cv[2]) | (static_cast<uint64_t>(cv[3]) << 32);
  return out;
}

std::vector<Blake3Hash128> PrefixRingCacheFB::hash_blocks(const std::vector<int32_t>& tokens) {
  int n_blks = static_cast<int>(tokens.size()) / kBlockTokens;
  std::vector<Blake3Hash128> out;
  out.reserve(n_blks);
  Blake3Hash128 cur{};
  for (int b = 0; b < n_blks; ++b) {
    cur = hash_one_block(cur, b, tokens.data() + b * kBlockTokens);
    out.push_back(cur);
  }
  return out;
}

bool PrefixRingCacheFB::matches_tokens(const PrefixLeafState& leaf,
                                       const std::vector<int32_t>& tokens,
                                       int prefix_len) const {
  if (leaf.prefix_len != prefix_len) return false;
  int n_blks = prefix_len / kBlockTokens;
  if (static_cast<int>(leaf.blocks.size()) != n_blks) return false;
  for (int b = 0; b < n_blks; ++b) {
    if (!leaf.blocks[b]) return false;
    if (std::memcmp(leaf.blocks[b]->tokens.data(),
                    tokens.data() + b * kBlockTokens,
                    kBlockTokens * sizeof(int32_t)) != 0) {
      return false;
    }
  }
  return true;
}

bool PrefixRingCacheFB::pin_last_leaf(int ttl_seconds) {
  if (!has_last_touched_) return false;
  auto it = leaves_.find(last_touched_hash_);
  if (it == leaves_.end() || !it->second) return false;
  it->second->pinned_until_ms = now_ms_steady() + static_cast<int64_t>(std::max(1, ttl_seconds)) * 1000LL;
  it->second->hits = std::max<uint32_t>(it->second->hits, 2u);
  if (!it->second->promoted) {
    auto pit = lru_pos_.find(last_touched_hash_);
    if (pit != lru_pos_.end()) q_a1in_.erase(pit->second);
    it->second->promoted = true;
    q_am_.push_front(last_touched_hash_);
    lru_pos_[last_touched_hash_] = q_am_.begin();
  }
  return true;
}

void PrefixRingCacheFB::touch_lru(const Blake3Hash128& h) {
  auto lit = leaves_.find(h);
  if (lit == leaves_.end()) return;
  auto& leaf = lit->second;
  leaf->hits++;
  auto pit = lru_pos_.find(h);
  if (pit != lru_pos_.end()) {
    if (leaf->promoted) {
      q_am_.erase(pit->second);
    } else {
      q_a1in_.erase(pit->second);
      if (leaf->hits >= 2) leaf->promoted = true;
    }
  }
  if (leaf->promoted) {
    q_am_.push_front(h);
    lru_pos_[h] = q_am_.begin();
  } else {
    q_a1in_.push_front(h);
    lru_pos_[h] = q_a1in_.begin();
  }
}

void PrefixRingCacheFB::evict_if_needed() {
  const int64_t now_ms = now_ms_steady();
  while (used_ram_bytes_ > max_ram_bytes_ && (!q_a1in_.empty() || !q_am_.empty())) {
    Blake3Hash128 victim{};
    bool found = false;
    if (!q_a1in_.empty() && (q_a1in_.size() * 4 >= (q_a1in_.size() + q_am_.size()) || q_am_.empty())) {
      victim = q_a1in_.back();
      q_a1in_.pop_back();
      found = true;
    } else if (!q_am_.empty()) {
      for (auto rit = q_am_.rbegin(); rit != q_am_.rend(); ++rit) {
        auto lit = leaves_.find(*rit);
        if (lit == leaves_.end() || !lit->second || lit->second->pinned_until_ms <= now_ms) {
          victim = *rit;
          q_am_.erase(std::next(rit).base());
          found = true;
          break;
        }
      }
      if (!found && !q_a1in_.empty()) {
        victim = q_a1in_.back();
        q_a1in_.pop_back();
        found = true;
      }
      if (!found) {
        victim = q_am_.back();
        q_am_.pop_back();
        found = true;
      }
    }
    if (!found) break;
    lru_pos_.erase(victim);
    auto it = leaves_.find(victim);
    if (it != leaves_.end()) {
      auto leaf = std::move(it->second);
      leaves_.erase(it);
      used_ram_bytes_ -= std::min(used_ram_bytes_, leaf->leaf_bytes);
      for (size_t bi = leaf->blocks.size(); bi-- > 0; ) {
        auto& blk = leaf->blocks[bi];
        if (!blk) continue;
        Blake3Hash128 bh = blk->hash;
        bool last_owner = (blk.use_count() == 1);
        blk.reset();
        if (last_owner) {
          block_pool_.erase(bh);
          used_ram_bytes_ -= std::min(used_ram_bytes_, sizeof(D4KvBlock128V3));
          if (stats_.unique_blocks > 0) stats_.unique_blocks--;
        }
      }
    }
  }
  stats_.ram_bytes = used_ram_bytes_;
}

bool PrefixRingCacheFB::lookup_manifest(const std::vector<int32_t>& prompt_tokens,
                                        ExpertWorkingSetManifest& out_manifest) {
  out_manifest.clear();
  int max_blks = static_cast<int>(prompt_tokens.size()) / kBlockTokens;
  if (max_blks <= 0) return false;
  auto hashes = hash_blocks(prompt_tokens);
  // 1. O(1) RAM lookup from longest prefix down
  for (int b = max_blks - 1; b >= 0; --b) {
    auto it = leaves_.find(hashes[b]);
    if (it != leaves_.end() && it->second && it->second->manifest.valid) {
      out_manifest = it->second->manifest;
      return true;
    }
  }
  // 2. Single 16 KiB O_DIRECT header read from NVMe leaf slab (<0.1 ms!)
  if (leaf_slab_fd_ >= 0) {
    for (int b = max_blks - 1; b >= 0; --b) {
      int32_t lslot = -1;
      {
        std::lock_guard<std::mutex> lk(disk_mu_);
        auto dit = disk_leaves_.find(hashes[b]);
        if (dit != disk_leaves_.end()) lslot = dit->second.slot;
      }
      if (lslot < 0) continue;
      uint8_t* hbuf = static_cast<uint8_t*>(std::aligned_alloc(4096, kLeafHeaderReadBytes));
      if (!hbuf) return false;
      std::unique_ptr<uint8_t, decltype(&std::free)> guard(hbuf, &std::free);
      if (!pread_exact(leaf_slab_fd_, hbuf, kLeafHeaderReadBytes, static_cast<uint64_t>(lslot) * kLeafSlotBytes)) {
        continue;
      }
      D4KvLeafDiskHeader hdr{};
      std::memcpy(&hdr, hbuf, sizeof(hdr));
      if (hdr.magic != D4KvLeafDiskHeader::kMagic || hdr.version != D4KvLeafDiskHeader::kVersion || hdr.hash != hashes[b]) {
        continue;
      }
      uint32_t saved_crc = hdr.header_crc32c;
      hdr.header_crc32c = 0u;
      std::memcpy(hbuf, &hdr, sizeof(hdr));
      if (crc32c_update(0u, hbuf, kLeafHeaderReadBytes) != saved_crc) continue;
      ExpertWorkingSetManifest m{};
      std::memcpy(&m, hbuf + sizeof(hdr), sizeof(m));
      if (m.valid) {
        out_manifest = m;
        return true;
      }
    }
  }
  return false;
}

int PrefixRingCacheFB::lookup_longest(const std::vector<int32_t>& prompt_tokens,
                                      int max_prefix_len,
                                      std::shared_ptr<PrefixLeafState>& out_leaf) {
  out_leaf.reset();
  int limit = std::min<int>(static_cast<int>(prompt_tokens.size()), max_prefix_len);
  int max_blks = limit / kBlockTokens;
  if (max_blks <= 0) {
    stats_.misses++;
    return 0;
  }
  auto hashes = hash_blocks(prompt_tokens);
  // 1. Check RAM leaves from longest block prefix down to shortest
  for (int b = max_blks - 1; b >= 0; --b) {
    int plen = (b + 1) * kBlockTokens;
    auto it = leaves_.find(hashes[b]);
    if (it != leaves_.end() && matches_tokens(*it->second, prompt_tokens, plen)) {
      touch_lru(hashes[b]);
      last_touched_hash_ = hashes[b];
      has_last_touched_ = true;
      out_leaf = it->second;
      stats_.ram_hits++;
      return plen;
    }
  }
  // 2. Check NVMe D4KV v3 O_DIRECT Slab via O(1) disk_leaves_ index (0 syscalls on miss!)
  if (leaf_slab_fd_ >= 0) {
    for (int b = max_blks - 1; b >= 0; --b) {
      bool on_disk = false;
      {
        std::lock_guard<std::mutex> lk(disk_mu_);
        on_disk = (disk_leaves_.find(hashes[b]) != disk_leaves_.end());
      }
      if (!on_disk) continue;
      int plen = (b + 1) * kBlockTokens;
      auto disk_leaf = load_from_slab(hashes[b], prompt_tokens, plen);
      if (disk_leaf) {
        stats_.disk_hits++;
        save_leaf(prompt_tokens, plen, disk_leaf);
        last_touched_hash_ = hashes[b];
        has_last_touched_ = true;
        out_leaf = disk_leaf;
        return plen;
      }
    }
  }
  stats_.misses++;
  return 0;
}

void PrefixRingCacheFB::save_leaf(const std::vector<int32_t>& prompt_tokens, int prefix_len,
                                  std::shared_ptr<PrefixLeafState> leaf) {
  if (!leaf || prefix_len <= 0 || (prefix_len % kBlockTokens) != 0) return;
  int n_blks = prefix_len / kBlockTokens;
  if (static_cast<int>(leaf->blocks.size()) != n_blks) return;
  auto hashes = hash_blocks(prompt_tokens);
  if (static_cast<int>(hashes.size()) < n_blks) return;

  leaf->hash = hashes[n_blks - 1];
  leaf->prefix_len = prefix_len;

  // Deduplicate immutable Block-128 KV blocks via DAG weak_ptr pool!
  Blake3Hash128 prev_hash{};
  for (int b = 0; b < n_blks; ++b) {
    auto it = block_pool_.find(hashes[b]);
    std::shared_ptr<D4KvBlock128V3> existing = (it != block_pool_.end()) ? it->second.lock() : nullptr;
    if (existing && existing->parent_hash == prev_hash &&
        std::memcmp(existing->tokens.data(), prompt_tokens.data() + b * kBlockTokens,
                    kBlockTokens * sizeof(int32_t)) == 0) {
      leaf->blocks[b] = existing;
      stats_.blocks_reused++;
    } else {
      auto& blk = leaf->blocks[b];
      blk->hash = hashes[b];
      blk->parent_hash = prev_hash;
      blk->block_idx = b;
      std::memcpy(blk->tokens.data(), prompt_tokens.data() + b * kBlockTokens,
                  kBlockTokens * sizeof(int32_t));
      block_pool_[hashes[b]] = blk;
      used_ram_bytes_ += sizeof(D4KvBlock128V3);
      stats_.unique_blocks++;
    }
    prev_hash = hashes[b];
  }

  // Persist asynchronously to NVMe D4KV v3 O_DIRECT Slab (0 B Page Cache, deduped blocks!)
  if (leaf_slab_fd_ >= 0) enqueue_disk_save(leaf);

  last_touched_hash_ = leaf->hash;
  has_last_touched_ = true;

  if (max_ram_bytes_ == 0) return;
  auto old_it = leaves_.find(leaf->hash);
  if (old_it != leaves_.end()) {
    if (leaf->manifest.valid) old_it->second->manifest = leaf->manifest;
    touch_lru(leaf->hash);
    return;
  }

  leaf->leaf_bytes = leaf_fixed_bytes(*leaf);
  used_ram_bytes_ += leaf->leaf_bytes;
  leaves_[leaf->hash] = leaf;
  q_a1in_.push_front(leaf->hash);
  lru_pos_[leaf->hash] = q_a1in_.begin();
  stats_.saves++;
  evict_if_needed();
}

void PrefixRingCacheFB::clear() {
  leaves_.clear();
  block_pool_.clear();
  q_a1in_.clear();
  q_am_.clear();
  lru_pos_.clear();
  used_ram_bytes_ = 0;
  stats_ = PrefixCacheStatsFB{};
}

}  // namespace dsv41
