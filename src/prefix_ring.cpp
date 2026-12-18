#include "prefix_ring.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>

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

size_t block_payload_bytes(const PrefixBlock128& blk) {
  size_t sz = sizeof(PrefixBlock128);
  for (int s = 0; s < 4; ++s) {
    sz += blk.comp_kv[s].size() + blk.idx_k[s].size();
  }
  return sz;
}

size_t leaf_fixed_bytes(const PrefixLeafState& leaf) {
  return leaf.win_kv.size() + leaf.mtp_win_kv.size() +
         leaf.comp_kv_state.size() + leaf.comp_sc_state.size() +
         leaf.last_main_hiddens.size();
}

inline int64_t now_ms_steady() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

PrefixRingCacheFB::PrefixRingCacheFB(size_t max_ram_bytes)
    : max_ram_bytes_(max_ram_bytes) {}

PrefixRingCacheFB::~PrefixRingCacheFB() {
  stop_background_io();
}

void PrefixRingCacheFB::stop_background_io() {
  {
    std::lock_guard<std::mutex> lk(disk_mu_);
    disk_stop_ = true;
  }
  disk_cv_.notify_all();
  if (disk_thread_.joinable()) disk_thread_.join();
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

void PrefixRingCacheFB::scan_disk_dir_locked() {
  disk_index_.clear();
  used_disk_bytes_ = 0;
  if (disk_dir_.empty()) return;
  DIR* d = ::opendir(disk_dir_.c_str());
  if (!d) return;
  while (struct dirent* ent = ::readdir(d)) {
    const char* name = ent->d_name;
    unsigned long long lo = 0, hi = 0;
    char tail[16] = {};
    if (std::sscanf(name, "%16llx_%16llx.%15s", &lo, &hi, tail) == 3 &&
        std::strcmp(tail, "dsv41kv") == 0) {
      std::string full = disk_dir_ + "/" + name;
      struct stat st {};
      if (::stat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
        Blake3Hash128 h{static_cast<uint64_t>(lo), static_cast<uint64_t>(hi)};
        int64_t mns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
                      static_cast<int64_t>(st.st_mtim.tv_nsec);
        disk_index_[h] = DiskEntry{static_cast<size_t>(st.st_size), mns};
        used_disk_bytes_ += static_cast<size_t>(st.st_size);
      }
    }
  }
  ::closedir(d);
  evict_disk_if_needed_locked();
}

void PrefixRingCacheFB::evict_disk_if_needed_locked() {
  if (max_disk_bytes_ == 0 || used_disk_bytes_ <= max_disk_bytes_) return;
  std::vector<std::pair<int64_t, Blake3Hash128>> order;
  order.reserve(disk_index_.size());
  for (const auto& kv : disk_index_) order.push_back({kv.second.mtime_ns, kv.first});
  std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  for (const auto& item : order) {
    if (used_disk_bytes_ <= max_disk_bytes_) break;
    auto it = disk_index_.find(item.second);
    if (it == disk_index_.end()) continue;
    ::unlink(disk_path_for(item.second).c_str());
    used_disk_bytes_ -= std::min(used_disk_bytes_, it->second.bytes);
    disk_index_.erase(it);
  }
}

void PrefixRingCacheFB::disk_worker_loop() {
  while (true) {
    std::shared_ptr<PrefixLeafState> leaf;
    {
      std::unique_lock<std::mutex> lk(disk_mu_);
      disk_cv_.wait(lk, [&]() { return disk_stop_ || !disk_save_q_.empty(); });
      if (disk_stop_ && disk_save_q_.empty()) return;
      leaf = std::move(disk_save_q_.front());
      disk_save_q_.pop_front();
    }
    if (leaf) save_to_disk(*leaf);
  }
}

void PrefixRingCacheFB::enqueue_disk_save(std::shared_ptr<PrefixLeafState> leaf) {
  if (!leaf || disk_dir_.empty()) return;
  {
    std::lock_guard<std::mutex> lk(disk_mu_);
    if (disk_stop_) return;
    if (disk_index_.find(leaf->hash) != disk_index_.end()) return; // already on NVMe!
    if (disk_save_q_.size() >= 16) disk_save_q_.pop_front();       // bounded backpressure!
    disk_save_q_.push_back(std::move(leaf));
  }
  disk_cv_.notify_one();
}

bool PrefixRingCacheFB::configure_disk_tier(const std::string& dir, size_t max_disk_bytes) {
  stop_background_io();
  if (dir.empty() || max_disk_bytes == 0) {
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
    scan_disk_dir_locked();
  }
  disk_thread_ = std::thread(&PrefixRingCacheFB::disk_worker_loop, this);
  std::fprintf(stderr, "[PrefixRing] NVMe Tier-2 KV cache enabled: %s (budget %.1f GiB, %zu indexed, %.1f MiB used, async DONTNEED)\n",
               disk_dir_.c_str(), max_disk_bytes_ / (1024.0 * 1024.0 * 1024.0),
               disk_index_.size(), used_disk_bytes_ / (1024.0 * 1024.0));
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

Blake3Hash128 PrefixRingCacheFB::hash_one_block(const Blake3Hash128& prev, int32_t block_idx,
                                                const int32_t* tok128) {
  uint32_t cv[8];
  std::memcpy(cv, kB3Iv, sizeof(cv));
  cv[0] ^= static_cast<uint32_t>(prev.lo & 0xffffffffu);
  cv[1] ^= static_cast<uint32_t>(prev.lo >> 32);
  cv[2] ^= static_cast<uint32_t>(prev.hi & 0xffffffffu);
  cv[3] ^= static_cast<uint32_t>(prev.hi >> 32);
  cv[4] ^= static_cast<uint32_t>(block_idx);

  // 128 int32 tokens = 512 bytes = 8 x 64-byte BLAKE3 compression blocks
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
    // Prefer unpinned A1in, then unpinned Am, then oldest Am if everything is pinned!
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
      // Reverse eviction order: child blocks hold shared_ptr to parent, so evicting leaf->root frees use_count()==1!
      for (size_t bi = leaf->blocks.size(); bi-- > 0; ) {
        auto& blk = leaf->blocks[bi];
        if (!blk) continue;
        size_t bsz = block_payload_bytes(*blk);
        Blake3Hash128 bh = blk->hash;
        bool last_owner = (blk.use_count() == 1);
        blk.reset();
        if (last_owner) {
          block_pool_.erase(bh);
          used_ram_bytes_ -= std::min(used_ram_bytes_, bsz);
          if (stats_.unique_blocks > 0) stats_.unique_blocks--;
        }
      }
    }
  }
  stats_.ram_bytes = used_ram_bytes_;
}

std::string PrefixRingCacheFB::disk_path_for(const Blake3Hash128& h) const {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "/%016llx_%016llx.dsv41kv",
                static_cast<unsigned long long>(h.lo),
                static_cast<unsigned long long>(h.hi));
  return disk_dir_ + buf;
}

static uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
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
    for (int b = 0; b < 8; ++b) {
      c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
    }
  }
#endif
  return ~c;
}

bool PrefixRingCacheFB::save_to_disk(const PrefixLeafState& leaf) {
  if (disk_dir_.empty()) return false;
  std::string final_path = disk_path_for(leaf.hash);
  struct stat st {};
  if (::stat(final_path.c_str(), &st) == 0) return true; // already on NVMe!

  std::string tmp_path = final_path + ".tmp";
  std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
  if (!out) return false;

  uint32_t crc = 0u;
  auto write_raw = [&](const void* ptr, size_t n) {
    if (n > 0) {
      out.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(n));
      crc = crc32c_update(crc, ptr, n);
    }
  };
  auto write_u32 = [&](uint32_t v) { write_raw(&v, 4); };
  auto write_vec = [&](const std::vector<uint8_t>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    write_u32(n);
    if (n > 0) write_raw(v.data(), n);
  };

  write_u32(kDiskMagic);
  write_u32(kDiskVersion);
  write_u32(static_cast<uint32_t>(Config::COMP_KV_SLOT_BYTES));
  write_u32(static_cast<uint32_t>(Config::IDX_K_SLOT_BYTES));
  write_u32(static_cast<uint32_t>(leaf.prefix_len));
  write_u32(static_cast<uint32_t>(leaf.next_tok));
  write_u32(leaf.has_mtp ? 1u : 0u);
  for (int s = 0; s < 3; ++s) write_u32(static_cast<uint32_t>(leaf.comp_partial_len[s]));

  write_vec(leaf.win_kv);
  write_vec(leaf.mtp_win_kv);
  write_vec(leaf.comp_kv_state);
  write_vec(leaf.comp_sc_state);
  write_vec(leaf.last_main_hiddens);

  uint32_t nb = static_cast<uint32_t>(leaf.blocks.size());
  write_u32(nb);
  for (const auto& blk : leaf.blocks) {
    write_raw(blk->tokens.data(), kBlockTokens * sizeof(int32_t));
    for (int s = 0; s < 4; ++s) write_vec(blk->comp_kv[s]);
    for (int s = 0; s < 4; ++s) write_vec(blk->idx_k[s]);
  }
  out.write(reinterpret_cast<const char*>(&crc), 4);
  out.flush();
  bool ok = static_cast<bool>(out);
  out.close();
  if (!ok) {
    ::unlink(tmp_path.c_str());
    return false;
  }
  if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
    ::unlink(tmp_path.c_str());
    return false;
  }
  // Wave 55A: Evict written snapshot from Linux page cache (ZERO UMA bloat!) + update O(1) disk_index_ & LRU!
  int fd = ::open(final_path.c_str(), O_RDONLY);
  size_t fsz = 0;
  if (fd >= 0) {
    struct stat fst {};
    if (::fstat(fd, &fst) == 0) fsz = static_cast<size_t>(fst.st_size);
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
  }
  {
    std::lock_guard<std::mutex> lk(disk_mu_);
    auto it = disk_index_.find(leaf.hash);
    if (it != disk_index_.end()) used_disk_bytes_ -= std::min(used_disk_bytes_, it->second.bytes);
    int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count();
    disk_index_[leaf.hash] = DiskEntry{fsz, now_ns};
    used_disk_bytes_ += fsz;
    evict_disk_if_needed_locked();
  }
  stats_.disk_saves++;
  return true;
}

std::shared_ptr<PrefixLeafState> PrefixRingCacheFB::load_from_disk(
    const Blake3Hash128& h, const std::vector<int32_t>& tokens, int prefix_len) {
  if (disk_dir_.empty()) return nullptr;
  std::string path = disk_path_for(h);
  std::ifstream in(path, std::ios::binary);
  if (!in) return nullptr;

  uint32_t crc = 0u;
  auto read_raw = [&](void* ptr, size_t n) -> bool {
    if (n == 0) return true;
    if (!in.read(reinterpret_cast<char*>(ptr), static_cast<std::streamsize>(n))) return false;
    crc = crc32c_update(crc, ptr, n);
    return true;
  };
  auto read_u32 = [&](uint32_t& v) -> bool { return read_raw(&v, 4); };
  auto read_vec = [&](std::vector<uint8_t>& v, size_t max_bytes) -> bool {
    uint32_t n = 0;
    if (!read_u32(n) || n > max_bytes) return false;
    v.resize(n);
    return read_raw(v.data(), n);
  };

  uint32_t magic = 0, ver = 0, comp_sb = 0, idx_sb = 0, plen = 0, ntok = 0, hmtp = 0;
  if (!read_u32(magic) || !read_u32(ver) || !read_u32(comp_sb) || !read_u32(idx_sb) ||
      !read_u32(plen) || !read_u32(ntok) || !read_u32(hmtp))
    return nullptr;
  // Wave 57B (Guardrail #107): Strict D4KV v3 format & slot-byte guard (prevents 3.76x b_idx_k_ UMA overflow!)
  if (magic != kDiskMagic || ver != kDiskVersion ||
      comp_sb != static_cast<uint32_t>(Config::COMP_KV_SLOT_BYTES) ||
      idx_sb != static_cast<uint32_t>(Config::IDX_K_SLOT_BYTES) ||
      static_cast<int>(plen) != prefix_len) {
    return nullptr;
  }

  auto leaf = std::make_shared<PrefixLeafState>();
  leaf->hash = h;
  leaf->prefix_len = prefix_len;
  leaf->next_tok = static_cast<int32_t>(ntok);
  leaf->has_mtp = (hmtp != 0);
  for (int s = 0; s < 3; ++s) {
    uint32_t pl = 0;
    if (!read_u32(pl)) return nullptr;
    leaf->comp_partial_len[s] = static_cast<int32_t>(pl);
  }
  const size_t exp_win = static_cast<size_t>(Config::NUM_LAYERS) * Config::SLIDING_WINDOW * Config::HEAD_DIM * 2ULL;
  const size_t exp_mtp = static_cast<size_t>(Config::NUM_DRAFT_LAYERS) * Config::SLIDING_WINDOW * Config::HEAD_DIM * 2ULL;
  const size_t exp_st  = 3ULL * 2ULL * Config::HEAD_DIM * 4ULL;
  const size_t exp_mh  = 3ULL * Config::HIDDEN_SIZE * 2ULL;
  if (!read_vec(leaf->win_kv, exp_win) || leaf->win_kv.size() != exp_win ||
      !read_vec(leaf->mtp_win_kv, exp_mtp) || (leaf->has_mtp && !leaf->mtp_win_kv.empty() && leaf->mtp_win_kv.size() != exp_mtp) ||
      !read_vec(leaf->comp_kv_state, exp_st) || leaf->comp_kv_state.size() != exp_st ||
      !read_vec(leaf->comp_sc_state, exp_st) || leaf->comp_sc_state.size() != exp_st ||
      !read_vec(leaf->last_main_hiddens, exp_mh) || (!leaf->last_main_hiddens.empty() && leaf->last_main_hiddens.size() != exp_mh)) {
    return nullptr;
  }

  uint32_t nb = 0;
  if (!read_u32(nb) || static_cast<int>(nb) != prefix_len / kBlockTokens) return nullptr;
  leaf->blocks.resize(nb);
  auto bhashes = hash_blocks(tokens);
  std::shared_ptr<PrefixBlock128> parent;
  for (uint32_t b = 0; b < nb; ++b) {
    auto blk = std::make_shared<PrefixBlock128>();
    blk->hash = bhashes[b];
    blk->block_idx = static_cast<int32_t>(b);
    blk->parent = parent;
    if (!read_raw(blk->tokens.data(), kBlockTokens * sizeof(int32_t)))
      return nullptr;
    if (std::memcmp(blk->tokens.data(), tokens.data() + b * kBlockTokens,
                    kBlockTokens * sizeof(int32_t)) != 0) {
      return nullptr; // collision guard!
    }
    for (int s = 0; s < 4; ++s) {
      const size_t slots = (s < 3) ? static_cast<size_t>(kBlockTokens / 2) : static_cast<size_t>(kBlockTokens);
      const size_t exp_kv = slots * Config::COMP_KV_SLOT_BYTES;
      if (!read_vec(blk->comp_kv[s], exp_kv) || blk->comp_kv[s].size() != exp_kv) return nullptr;
    }
    for (int s = 0; s < 4; ++s) {
      const size_t slots = (s < 3) ? static_cast<size_t>(kBlockTokens / 2) : static_cast<size_t>(kBlockTokens);
      const size_t exp_ik = slots * Config::IDX_K_SLOT_BYTES;
      if (!read_vec(blk->idx_k[s], exp_ik) || blk->idx_k[s].size() != exp_ik) return nullptr;
    }
    leaf->blocks[b] = blk;
    parent = blk;
  }
  uint32_t file_crc = 0u;
  if (!in.read(reinterpret_cast<char*>(&file_crc), 4) || file_crc != crc) {
    return nullptr; // CRC32C integrity guard!
  }
  in.close();
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd >= 0) {
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
  }
  return leaf;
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
  // 2. Check NVMe Tier-2 persistent KV snapshots via O(1) in-memory disk_index_ (0 syscalls on miss!)
  if (!disk_dir_.empty()) {
    for (int b = max_blks - 1; b >= 0; --b) {
      bool on_disk = false;
      {
        std::lock_guard<std::mutex> lk(disk_mu_);
        auto dit = disk_index_.find(hashes[b]);
        if (dit != disk_index_.end()) {
          on_disk = true;
          dit->second.mtime_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::system_clock::now().time_since_epoch())
                                     .count();
        }
      }
      if (!on_disk) continue;
      int plen = (b + 1) * kBlockTokens;
      auto disk_leaf = load_from_disk(hashes[b], prompt_tokens, plen);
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
  std::shared_ptr<PrefixBlock128> parent;
  for (int b = 0; b < n_blks; ++b) {
    auto it = block_pool_.find(hashes[b]);
    std::shared_ptr<PrefixBlock128> existing = (it != block_pool_.end()) ? it->second.lock() : nullptr;
    if (existing && existing->parent == parent &&
        std::memcmp(existing->tokens.data(), prompt_tokens.data() + b * kBlockTokens,
                    kBlockTokens * sizeof(int32_t)) == 0) {
      leaf->blocks[b] = existing;
      stats_.blocks_reused++;
    } else {
      auto& blk = leaf->blocks[b];
      blk->hash = hashes[b];
      blk->block_idx = b;
      blk->parent = parent;
      std::memcpy(blk->tokens.data(), prompt_tokens.data() + b * kBlockTokens,
                  kBlockTokens * sizeof(int32_t));
      block_pool_[hashes[b]] = blk;
      used_ram_bytes_ += block_payload_bytes(*blk);
      stats_.unique_blocks++;
    }
    parent = leaf->blocks[b];
  }

  // Persist asynchronously to NVMe Tier-2 (ZERO TTFT stall, POSIX_FADV_DONTNEED!)
  if (!disk_dir_.empty()) enqueue_disk_save(leaf);

  last_touched_hash_ = leaf->hash;
  has_last_touched_ = true;

  if (max_ram_bytes_ == 0) return;
  auto old_it = leaves_.find(leaf->hash);
  if (old_it != leaves_.end()) {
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
