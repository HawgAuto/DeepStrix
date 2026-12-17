#include "safetensors.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace dsv41 {

namespace {

DType parse_dtype(const std::string& s) {
  if (s == "F32") return DType::F32;
  if (s == "BF16") return DType::BF16;
  if (s == "F16") return DType::F16;
  if (s == "F8_E4M3") return DType::F8_E4M3;
  if (s == "F8_E8M0") return DType::F8_E8M0;
  if (s == "I8") return DType::I8;
  if (s == "U8") return DType::U8;
  if (s == "I32") return DType::I32;
  if (s == "I64") return DType::I64;
  return DType::Unknown;
}

// Fast minimal JSON parser tailored for safetensors headers.
struct JsonCursor {
  const char* p;
  const char* end;

  void skip_ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }
  bool consume(char c) {
    skip_ws();
    if (p < end && *p == c) { ++p; return true; }
    return false;
  }
  void expect(char c) {
    if (!consume(c)) throw std::runtime_error(std::string("JSON parse error: expected '") + c + "'");
  }
  std::string parse_string() {
    expect('"');
    std::string out;
    while (p < end && *p != '"') {
      if (*p == '\\' && p + 1 < end) {
        ++p;
        out.push_back(*p++);
      } else {
        out.push_back(*p++);
      }
    }
    expect('"');
    return out;
  }
  int64_t parse_int() {
    skip_ws();
    bool neg = false;
    if (p < end && *p == '-') { neg = true; ++p; }
    int64_t v = 0;
    while (p < end && std::isdigit((unsigned char)*p)) {
      v = v * 10 + (*p++ - '0');
    }
    return neg ? -v : v;
  }
  void skip_value() {
    skip_ws();
    if (p >= end) return;
    if (*p == '"') { parse_string(); return; }
    if (*p == '{') {
      ++p;
      if (consume('}')) return;
      while (p < end) {
        parse_string();
        expect(':');
        skip_value();
        if (!consume(',')) break;
      }
      expect('}');
      return;
    }
    if (*p == '[') {
      ++p;
      if (consume(']')) return;
      while (p < end) {
        skip_value();
        if (!consume(',')) break;
      }
      expect(']');
      return;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !std::isspace((unsigned char)*p)) ++p;
  }
};

void pread_exact(int fd, void* dst, size_t n, uint64_t off) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < n) {
    ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r <= 0) throw std::runtime_error("pread_exact failed");
    done += static_cast<size_t>(r);
  }
}

}  // namespace

CheckpointIndex::~CheckpointIndex() { close_all(); }

void CheckpointIndex::close_all() {
  for (auto& s : shards_) {
    if (s.fd_direct >= 0) ::close(s.fd_direct);
    if (s.fd_buffered >= 0) ::close(s.fd_buffered);
    s.fd_direct = -1;
    s.fd_buffered = -1;
  }
  shards_.clear();
  tensors_.clear();
}

void CheckpointIndex::open(const std::string& path_or_dir, bool allow_partial) {
  close_all();
  struct stat st{};
  if (::stat(path_or_dir.c_str(), &st) != 0) {
    throw std::runtime_error("Path not found: " + path_or_dir);
  }
  std::vector<std::string> files;
  if (S_ISREG(st.st_mode)) {
    files.push_back(path_or_dir);
  } else if (S_ISDIR(st.st_mode)) {
    DIR* d = ::opendir(path_or_dir.c_str());
    if (!d) throw std::runtime_error("opendir failed: " + path_or_dir);
    while (auto* ent = ::readdir(d)) {
      std::string name = ent->d_name;
      if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
        files.push_back(path_or_dir + "/" + name);
      }
    }
    ::closedir(d);
    std::sort(files.begin(), files.end());
  }
  if (files.empty() && !allow_partial) {
    throw std::runtime_error("No .safetensors files found in " + path_or_dir);
  }
  shards_.reserve(files.size());
  for (size_t i = 0; i < files.size(); ++i) {
    ShardFile sf;
    sf.path = files[i];
    sf.fd_buffered = ::open(files[i].c_str(), O_RDONLY);
    if (sf.fd_buffered < 0) throw std::runtime_error("open failed: " + files[i]);
    sf.fd_direct = ::open(files[i].c_str(), O_RDONLY | O_DIRECT);
    if (sf.fd_direct < 0) {
      // Fallback if filesystem doesn't support O_DIRECT
      sf.fd_direct = ::open(files[i].c_str(), O_RDONLY);
    }
    struct stat fst{};
    ::fstat(sf.fd_buffered, &fst);
    sf.file_size = static_cast<uint64_t>(fst.st_size);
    int idx = static_cast<int>(shards_.size());
    shards_.push_back(std::move(sf));
    parse_shard_header(idx, files[i]);
  }
}

void CheckpointIndex::parse_shard_header(int shard_idx, const std::string& path) {
  int fd = shards_[shard_idx].fd_buffered;
  uint64_t hlen = 0;
  pread_exact(fd, &hlen, 8, 0);
  if (hlen == 0 || hlen > (128ULL << 20)) {
    throw std::runtime_error("Invalid safetensors header len in " + path);
  }
  std::string hdr(hlen, '\0');
  pread_exact(fd, hdr.data(), hlen, 8);
  const uint64_t data_start = 8 + hlen;

  JsonCursor cur{hdr.data(), hdr.data() + hdr.size()};
  cur.expect('{');
  if (cur.consume('}')) return;
  while (cur.p < cur.end) {
    std::string key = cur.parse_string();
    cur.expect(':');
    if (key == "__metadata__") {
      cur.skip_value();
    } else {
      TensorLoc loc;
      loc.shard_idx = shard_idx;
      uint64_t o0 = 0, o1 = 0;
      cur.expect('{');
      while (cur.p < cur.end && !cur.consume('}')) {
        std::string field = cur.parse_string();
        cur.expect(':');
        if (field == "dtype") {
          loc.dtype = parse_dtype(cur.parse_string());
        } else if (field == "shape") {
          cur.expect('[');
          if (!cur.consume(']')) {
            while (cur.p < cur.end) {
              loc.shape.push_back(cur.parse_int());
              if (!cur.consume(',')) break;
            }
            cur.expect(']');
          }
        } else if (field == "data_offsets") {
          cur.expect('[');
          o0 = static_cast<uint64_t>(cur.parse_int());
          cur.expect(',');
          o1 = static_cast<uint64_t>(cur.parse_int());
          cur.expect(']');
        } else {
          cur.skip_value();
        }
        cur.consume(',');
      }
      loc.abs_offset = data_start + o0;
      loc.byte_size = o1 - o0;
      tensors_.emplace(std::move(key), std::move(loc));
    }
    if (!cur.consume(',')) break;
  }
}

const TensorLoc* CheckpointIndex::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

const TensorLoc& CheckpointIndex::require(const std::string& name) const {
  const TensorLoc* t = find(name);
  if (!t) throw std::runtime_error("Missing required tensor: " + name);
  return *t;
}

void CheckpointIndex::read_tensor(const std::string& name, void* dst, size_t max_bytes) const {
  read_tensor(require(name), dst, max_bytes);
}

void CheckpointIndex::read_tensor(const TensorLoc& loc, void* dst, size_t max_bytes) const {
  if (loc.byte_size > max_bytes) {
    throw std::runtime_error("Buffer too small for tensor read");
  }
  pread_exact(shards_[loc.shard_idx].fd_buffered, dst, loc.byte_size, loc.abs_offset);
}

}  // namespace dsv41
