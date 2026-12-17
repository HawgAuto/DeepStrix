#include "prefix_ring.hpp"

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

}  // namespace

PrefixRingCacheFB::PrefixRingCacheFB(size_t max_ram_bytes)
    : max_ram_bytes_(max_ram_bytes) {}

bool PrefixRingCacheFB::configure_disk_tier(const std::string& dir, size_t max_disk_bytes) {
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
  disk_dir_ = dir;
  max_disk_bytes_ = max_disk_bytes;
  std::fprintf(stderr, "[PrefixRing] NVMe Tier-2 KV cache enabled: %s (budget %.1f GiB)\n",
               disk_dir_.c_str(), max_disk_bytes_ / (1024.0 * 1024.0 * 1024.0));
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
  while (used_ram_bytes_ > max_ram_bytes_ && (!q_a1in_.empty() || !q_am_.empty())) {
    Blake3Hash128 victim{};
    if (!q_a1in_.empty() && (q_a1in_.size() * 4 >= (q_a1in_.size() + q_am_.size()) || q_am_.empty())) {
      victim = q_a1in_.back();
      q_a1in_.pop_back();
    } else {
      victim = q_am_.back();
      q_am_.pop_back();
    }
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

bool PrefixRingCacheFB::save_to_disk(const PrefixLeafState& leaf) {
  if (disk_dir_.empty()) return false;
  std::string final_path = disk_path_for(leaf.hash);
  struct stat st {};
  if (::stat(final_path.c_str(), &st) == 0) return true; // already on NVMe!

  std::string tmp_path = final_path + ".tmp";
  std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
  if (!out) return false;

  auto write_u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
  auto write_vec = [&](const std::vector<uint8_t>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    write_u32(n);
    if (n > 0) out.write(reinterpret_cast<const char*>(v.data()), n);
  };

  write_u32(kDiskMagic);
  write_u32(kDiskVersion);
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
    out.write(reinterpret_cast<const char*>(blk->tokens.data()), kBlockTokens * sizeof(int32_t));
    for (int s = 0; s < 4; ++s) write_vec(blk->comp_kv[s]);
    for (int s = 0; s < 4; ++s) write_vec(blk->idx_k[s]);
  }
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
  stats_.disk_saves++;
  return true;
}

std::shared_ptr<PrefixLeafState> PrefixRingCacheFB::load_from_disk(
    const Blake3Hash128& h, const std::vector<int32_t>& tokens, int prefix_len) {
  if (disk_dir_.empty()) return nullptr;
  std::string path = disk_path_for(h);
  std::ifstream in(path, std::ios::binary);
  if (!in) return nullptr;

  auto read_u32 = [&](uint32_t& v) -> bool {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), 4));
  };
  auto read_vec = [&](std::vector<uint8_t>& v) -> bool {
    uint32_t n = 0;
    if (!read_u32(n)) return false;
    v.resize(n);
    return n == 0 || static_cast<bool>(in.read(reinterpret_cast<char*>(v.data()), n));
  };

  uint32_t magic = 0, ver = 0, plen = 0, ntok = 0, hmtp = 0;
  if (!read_u32(magic) || !read_u32(ver) || !read_u32(plen) || !read_u32(ntok) || !read_u32(hmtp))
    return nullptr;
  if (magic != kDiskMagic || ver != kDiskVersion || static_cast<int>(plen) != prefix_len)
    return nullptr;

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
  if (!read_vec(leaf->win_kv) || !read_vec(leaf->mtp_win_kv) ||
      !read_vec(leaf->comp_kv_state) || !read_vec(leaf->comp_sc_state) ||
      !read_vec(leaf->last_main_hiddens)) {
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
    if (!in.read(reinterpret_cast<char*>(blk->tokens.data()), kBlockTokens * sizeof(int32_t)))
      return nullptr;
    if (std::memcmp(blk->tokens.data(), tokens.data() + b * kBlockTokens,
                    kBlockTokens * sizeof(int32_t)) != 0) {
      return nullptr; // collision guard!
    }
    for (int s = 0; s < 4; ++s) {
      if (!read_vec(blk->comp_kv[s])) return nullptr;
    }
    for (int s = 0; s < 4; ++s) {
      if (!read_vec(blk->idx_k[s])) return nullptr;
    }
    leaf->blocks[b] = blk;
    parent = blk;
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
      out_leaf = it->second;
      stats_.ram_hits++;
      return plen;
    }
  }
  // 2. Check NVMe Tier-2 persistent KV snapshots from longest down!
  if (!disk_dir_.empty()) {
    for (int b = max_blks - 1; b >= 0; --b) {
      int plen = (b + 1) * kBlockTokens;
      auto disk_leaf = load_from_disk(hashes[b], prompt_tokens, plen);
      if (disk_leaf) {
        stats_.disk_hits++;
        save_leaf(prompt_tokens, plen, disk_leaf);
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

  // Persist to NVMe Tier-2 if configured
  if (!disk_dir_.empty()) save_to_disk(*leaf);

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
