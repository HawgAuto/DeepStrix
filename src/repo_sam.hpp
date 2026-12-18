#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace dsv41 {

// Wave 49 (Brief #6 §2.2 / W6-L4): Repo-SAM — Persistent Codebase-Wide Suffix Index
// - <= 40 MiB CPU RAM for up to 2,097,152 tokens, 0 B GPU VRAM, 0 W GPU PPT, ~1.3 us lookup!
// - Flat int32_t arrays (zero heap nodes), -1 file-boundary sentinels prevent cross-file bleed.
// - 100% TVD = 0 exact target verification; strictly subordinate to active prompt Deep-SAM-1M (Guardrail #W6-L4-5).
class RepoSamIndex {
 public:
  static constexpr size_t MAX_TOKENS = 1ULL << 21;  // 2,097,152 tokens (~8 MiB)
  static constexpr uint32_t HT5_CAP  = 1U << 20;    // 1,048,576 buckets (4 MiB)
  static constexpr uint32_t HT5_MASK = HT5_CAP - 1;
  static constexpr uint32_t HT4_CAP  = 1U << 20;    // 1,048,576 buckets (4 MiB)
  static constexpr uint32_t HT4_MASK = HT4_CAP - 1;
  static constexpr int MAX_PROBES    = 12;

  bool loaded() const { return !tokens_.empty(); }
  size_t num_tokens() const { return tokens_.size(); }
  const std::vector<int32_t>& tokens() const { return tokens_; }

  void clear() {
    tokens_.clear();
    prev5_.clear();
    head5_.clear();
    prev4_.clear();
    head4_.clear();
  }

  void build(std::vector<int32_t> toks) {
    auto t0 = std::chrono::steady_clock::now();
    if (toks.size() > MAX_TOKENS) toks.resize(MAX_TOKENS);
    tokens_ = std::move(toks);
    const size_t n = tokens_.size();
    prev5_.assign(n, -1);
    prev4_.assign(n, -1);
    head5_.assign(HT5_CAP, -1);
    head4_.assign(HT4_CAP, -1);

    for (size_t i = 0; i < n; ++i) {
      if (tokens_[i] < 0) continue; // file-boundary sentinel
      if (i >= 3 && tokens_[i - 1] >= 0 && tokens_[i - 2] >= 0 && tokens_[i - 3] >= 0) {
        uint32_t h4 = hash4(tokens_[i - 3], tokens_[i - 2], tokens_[i - 1], tokens_[i]);
        prev4_[i] = head4_[h4];
        head4_[h4] = static_cast<int32_t>(i);
      }
      if (i >= 4 && tokens_[i - 1] >= 0 && tokens_[i - 2] >= 0 && tokens_[i - 3] >= 0 && tokens_[i - 4] >= 0) {
        uint32_t h5 = hash5(tokens_[i - 4], tokens_[i - 3], tokens_[i - 2], tokens_[i - 1], tokens_[i]);
        prev5_[i] = head5_[h5];
        head5_[h5] = static_cast<int32_t>(i);
      }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double mib = static_cast<double>((tokens_.size() + prev5_.size() + prev4_.size() + head5_.size() + head4_.size()) * 4ULL) / (1024.0 * 1024.0);
    std::fprintf(stderr, "[Repo-SAM] indexed %zu tokens (%.2f MiB CPU RAM, 0 B VRAM) in %.1f ms\n", n, mib, ms);
  }

  // Load flat little-endian int32_t binary token stream (with -1 file sentinels)
  bool load_binary_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
      std::fprintf(stderr, "[Repo-SAM] WARN: could not open '%s'\n", path.c_str());
      return false;
    }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (sz % 4) != 0) {
      std::fclose(f);
      return false;
    }
    size_t n = std::min<size_t>(static_cast<size_t>(sz) / 4, MAX_TOKENS);
    std::vector<int32_t> toks(n);
    size_t got = std::fread(toks.data(), 4, n, f);
    std::fclose(f);
    toks.resize(got);
    build(std::move(toks));
    return !tokens_.empty();
  }

  // Query longest suffix >= 4 matching tail[0..tail_len-1] (tail[tail_len-1] is most recent token!)
  std::vector<int32_t> propose(const int32_t* tail, int tail_len, int max_len, int* out_match_len = nullptr) const {
    if (out_match_len) *out_match_len = 0;
    if (tokens_.empty() || tail_len < 4 || max_len <= 0) return {};

    const int32_t t0 = tail[tail_len - 4];
    const int32_t t1 = tail[tail_len - 3];
    const int32_t t2 = tail[tail_len - 2];
    const int32_t t3 = tail[tail_len - 1];
    if (t0 < 0 || t1 < 0 || t2 < 0 || t3 < 0) return {};

    int32_t best_pos = -1;
    int best_ctx = 0;
    const int32_t n = static_cast<int32_t>(tokens_.size());

    auto check_cand = [&](int32_t pos, int min_ctx) {
      if (pos < min_ctx - 1 || pos + 1 >= n || tokens_[pos + 1] < 0) return;
      if (tokens_[pos] != t3 || tokens_[pos - 1] != t2 || tokens_[pos - 2] != t1 || tokens_[pos - 3] != t0) return;
      int ctx = 4;
      const int max_ctx = std::min({tail_len, pos + 1, 32});
      while (ctx < max_ctx) {
        int32_t rt = tokens_[pos - ctx];
        if (rt < 0 || rt != tail[tail_len - 1 - ctx]) break;
        ++ctx;
      }
      if (ctx > best_ctx) {
        best_ctx = ctx;
        best_pos = pos;
      }
    };

    if (tail_len >= 5 && tail[tail_len - 5] >= 0) {
      const int32_t tm1 = tail[tail_len - 5];
      uint32_t h5 = hash5(tm1, t0, t1, t2, t3);
      int32_t p = head5_[h5];
      for (int pr = 0; p >= 0 && pr < MAX_PROBES; ++pr, p = prev5_[p]) {
        check_cand(p, 5);
        if (best_ctx >= 12) break;
      }
    }
    if (best_ctx < 5) {
      uint32_t h4 = hash4(t0, t1, t2, t3);
      int32_t p = head4_[h4];
      for (int pr = 0; p >= 0 && pr < MAX_PROBES; ++pr, p = prev4_[p]) {
        check_cand(p, 4);
        if (best_ctx >= 8) break;
      }
    }
    if (best_pos < 0) return {};

    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(max_len));
    for (int i = 1; i <= max_len && (best_pos + i) < n; ++i) {
      int32_t nt = tokens_[best_pos + i];
      if (nt < 0) break; // stop at file-boundary sentinel!
      out.push_back(nt);
    }
    if (out_match_len && !out.empty()) *out_match_len = best_ctx;
    return out;
  }

 private:
  static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
  }
  static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t h = mix64(static_cast<uint64_t>(static_cast<uint32_t>(a)) ^
                       (static_cast<uint64_t>(static_cast<uint32_t>(b)) << 19)) ^
                 mix64((static_cast<uint64_t>(static_cast<uint32_t>(c)) << 7) ^
                       (static_cast<uint64_t>(static_cast<uint32_t>(d)) << 29));
    return static_cast<uint32_t>(h & HT4_MASK);
  }
  static inline uint32_t hash5(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e) {
    uint64_t h = mix64(static_cast<uint64_t>(static_cast<uint32_t>(a)) ^
                       (static_cast<uint64_t>(static_cast<uint32_t>(b)) << 17)) ^
                 mix64((static_cast<uint64_t>(static_cast<uint32_t>(c)) << 3) ^
                       (static_cast<uint64_t>(static_cast<uint32_t>(d)) << 23) ^
                       (static_cast<uint64_t>(static_cast<uint32_t>(e)) << 41));
    return static_cast<uint32_t>(h & HT5_MASK);
  }

  std::vector<int32_t> tokens_;
  std::vector<int32_t> prev5_;
  std::vector<int32_t> head5_;
  std::vector<int32_t> prev4_;
  std::vector<int32_t> head4_;
};

}  // namespace dsv41
