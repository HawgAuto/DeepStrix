#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

enum class DType : uint8_t {
  Unknown = 0,
  F32,
  BF16,
  F16,
  F8_E4M3,
  F8_E8M0,
  I8,
  U8,
  I32,
  I64,
};

struct TensorLoc {
  int shard_idx = -1;
  uint64_t abs_offset = 0;  // absolute byte offset in shard file
  uint64_t byte_size = 0;
  DType dtype = DType::Unknown;
  std::vector<int64_t> shape;
};

struct ShardFile {
  std::string path;
  int fd_direct = -1;   // O_RDONLY | O_DIRECT (for io_uring expert streaming)
  int fd_buffered = -1; // O_RDONLY (for resident loads & small reads)
  uint64_t file_size = 0;
};

class CheckpointIndex {
 public:
  CheckpointIndex() = default;
  ~CheckpointIndex();
  CheckpointIndex(const CheckpointIndex&) = delete;
  CheckpointIndex& operator=(const CheckpointIndex&) = delete;

  // Opens all existing safetensors shards in `dir` (or single file if `dir` ends with .safetensors).
  // If `allow_partial` is true, missing shards from model.safetensors.index.json are skipped cleanly
  // (great for unit testing against single shards like model-00003!).
  void open(const std::string& path_or_dir, bool allow_partial = false);
  void close_all();

  const TensorLoc* find(const std::string& name) const;
  const TensorLoc& require(const std::string& name) const;
  const ShardFile& shard(int idx) const { return shards_[idx]; }
  size_t num_shards() const { return shards_.size(); }
  size_t num_tensors() const { return tensors_.size(); }

  // Read full tensor bytes into host buffer using buffered pread.
  void read_tensor(const std::string& name, void* dst, size_t max_bytes) const;
  void read_tensor(const TensorLoc& loc, void* dst, size_t max_bytes) const;

 private:
  void parse_shard_header(int shard_idx, const std::string& path);

  std::vector<ShardFile> shards_;
  std::unordered_map<std::string, TensorLoc> tensors_;
};

}  // namespace dsv41
