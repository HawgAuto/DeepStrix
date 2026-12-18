#pragma once
#define IREE_ALLOCATOR_SYSTEM_CTL iree_allocator_libc_ctl

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/amd/registration/driver_module.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

struct FbBuf {
  iree_hal_buffer_t* buf = nullptr;
  iree_hal_buffer_mapping_t mapping{};
  bool mapped = false;
  void* host_ptr = nullptr;
  size_t bytes = 0;
  size_t base_off = 0;

  bool valid() const { return buf != nullptr; }

  // Non-owning zero-copy sub-range view (for Wave 36 Layer-First Super-Block chunking!)
  FbBuf view(size_t off, size_t len) const {
    FbBuf v;
    v.buf = buf;
    v.host_ptr = host_ptr ? static_cast<uint8_t*>(host_ptr) + off : nullptr;
    v.bytes = len;
    v.base_off = base_off + off;
    return v;
  }

  iree_hal_buffer_ref_t ref(size_t off = 0, size_t len = 0) const {
    return iree_hal_make_buffer_ref(buf, base_off + off, len ? len : (bytes - off));
  }
  void write(const void* src, size_t len, size_t off = 0) const {
    if (host_ptr) {
      std::memcpy(static_cast<uint8_t*>(host_ptr) + off, src, len);
    } else {
      iree_status_t st = iree_hal_buffer_map_write(buf, base_off + off, src, len);
      if (!iree_status_is_ok(st)) {
        iree_status_fprint(stderr, st);
        std::exit(1);
      }
    }
  }
  void read(void* dst, size_t len, size_t off = 0) const {
    if (host_ptr) {
      std::memcpy(dst, static_cast<const uint8_t*>(host_ptr) + off, len);
    } else {
      iree_status_t st = iree_hal_buffer_map_read(buf, base_off + off, dst, len);
      if (!iree_status_is_ok(st)) {
        iree_status_fprint(stderr, st);
        std::exit(1);
      }
    }
  }
  void zero(size_t off = 0, size_t len = 0) const {
    size_t n = len ? len : (bytes - off);
    if (host_ptr) {
      std::memset(static_cast<uint8_t*>(host_ptr) + off, 0, n);
    }
  }
};

struct FbExec {
  iree_hal_executable_t* exec = nullptr;
  std::unordered_map<std::string, iree_hal_executable_function_t> fns;
};

struct FbKernel {
  iree_hal_executable_t* exec = nullptr;
  iree_hal_executable_function_t fn{};
  bool valid() const { return exec != nullptr; }
};

class IreeFullBox {
 public:
  IreeFullBox() = default;
  ~IreeFullBox();

  IreeFullBox(const IreeFullBox&) = delete;
  IreeFullBox& operator=(const IreeFullBox&) = delete;

  // Opens unified amdgpu://0 + optional xdna://0?columns=8 in ONE device group (ZERO HIP, ZERO XRT!)
  void init(bool enable_npu = true);

  bool has_npu() const { return npu_ != nullptr; }

  // Buffer allocations
  FbBuf alloc_gpu_host(size_t bytes, size_t align = 64);     // GPU + persistent host ptr (weights, KV, readback)
  FbBuf alloc_host_mailbox(size_t bytes, size_t align = 64); // MTYPE_UC GPU-uncached + host-coherent mailbox (0 GL2 flush!)
  FbBuf alloc_shared_host(size_t bytes, size_t align = 64);
  FbBuf alloc_npu_host(size_t bytes, size_t align = 64);  // GPU + XDNA NPU + persistent host ptr (NPU weights, lookahead Y)
  FbBuf alloc_shared_dev(size_t bytes, size_t align = 64);   // GPU + XDNA NPU device-only (zero-copy staging X_npu/Y_npu)
  bool has_coherent_mailbox() const { return pool_host_mailbox_ != nullptr; }
  // Zero-copy import of an mmap(MADV_HUGEPAGE) slab for O_DIRECT io_uring ExpertCache!
  FbBuf import_host_mmap(void* ptr, size_t bytes);
  void free_buf(FbBuf& b);

  // Load unbundled gfx1151 .hsaco (from hipcc --genco OR loom-compile --target=amdgpu:gfx1151!)
  FbExec* load_gpu_hsaco(const std::string& path);
  // Load 32-core AIE2P .xdna (from loom-compile --target=amd.xdna.aie2p!)
  FbExec* load_npu_xdna(const std::string& path);
  FbKernel get_kernel(FbExec* ex, const char* symbol);

  // GPU dispatch (either immediate on gq_, or recorded into recording_cmd_ if recording!)
  void dispatch_gpu(const FbKernel& k,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint32_t bx, uint32_t by, uint32_t bz,
                    const iree_hal_buffer_ref_t* refs, size_t ref_count,
                    const void* constants = nullptr, size_t const_bytes = 0);

  // GPU dispatch with explicit cross-device timeline waits/signals (used for zero-copy GPU<->NPU handoff)
  uint64_t dispatch_gpu_signal(const FbKernel& k,
                               uint32_t gx, uint32_t gy, uint32_t gz,
                               uint32_t bx, uint32_t by, uint32_t bz,
                               const iree_hal_buffer_ref_t* refs, size_t ref_count,
                               const void* constants, size_t const_bytes,
                               iree_hal_semaphore_t* wait_sem, uint64_t wait_val,
                               iree_hal_semaphore_t* sig_sem, uint64_t& sig_counter);

  // GPU D2D copy / fill (uses queue or recorded command buffer)
  void copy_gpu(const FbBuf& dst, size_t dst_off, const FbBuf& src, size_t src_off, size_t len);
  void fill_gpu_u32(const FbBuf& dst, size_t off, size_t len, uint32_t pattern);
  void skip_next_barrier() { record_needs_barrier_ = false; }

  // Async 32-core XDNA 2 NPU dispatch with optional hardware timeline wait on GPU!
  uint64_t dispatch_npu(const FbKernel& k,
                        const iree_hal_buffer_ref_t* refs, size_t ref_count,
                        iree_hal_semaphore_t* wait_sem = nullptr, uint64_t wait_val = 0);

  // Reusable command buffer ("FullBox Graph") recording & 1-call replay!
  iree_hal_command_buffer_t* begin_record(bool acquire_host = true);
  void end_record(iree_hal_command_buffer_t* cmd, bool release_host = true);
  void replay_cmd(iree_hal_command_buffer_t* cmd);
  uint64_t replay_cmd_signal(iree_hal_command_buffer_t* cmd);
  void release_cmd(iree_hal_command_buffer_t* cmd);

  // Synchronization
  uint64_t mark_gpu();
  void wait_gpu(uint64_t val);
  void sync_gpu();
  void wait_npu(uint64_t val);
  bool is_npu_done(uint64_t val) const;
  void sync_npu();
  void sync_all();

  iree_hal_semaphore_t* sem_gpu() const { return sem_gpu_; }
  iree_hal_semaphore_t* sem_pack() const { return sem_pack_; }
  iree_hal_semaphore_t* sem_npu() const { return sem_npu_; }
  uint64_t& v_gpu() { return v_gpu_; }
  uint64_t& v_pack() { return v_pack_; }
  uint64_t& v_npu() { return v_npu_; }

  static void check(iree_status_t st, const char* where);

 private:
  iree_hal_driver_registry_t* reg_ = nullptr;
  iree_hal_driver_t* d_gpu_ = nullptr;
  iree_hal_driver_t* d_npu_ = nullptr;
  iree_async_proactor_pool_t* pp_ = nullptr;
  iree_async_frontier_tracker_t* tr_ = nullptr;
  iree_hal_device_t* gpu_ = nullptr;
  iree_hal_device_t* npu_ = nullptr;
  iree_hal_device_group_t* grp_ = nullptr;

  iree_hal_queue_t* gq_ = nullptr;
  iree_hal_queue_t* nq_ = nullptr;

  iree_hal_pool_t* pool_gpu_host_ = nullptr;
  iree_hal_pool_t* pool_host_mailbox_ = nullptr;
  iree_hal_pool_t* pool_shared_host_ = nullptr;
  iree_hal_pool_t* pool_npu_host_ = nullptr;
  iree_hal_pool_t* pool_shared_dev_ = nullptr;

  iree_hal_semaphore_t* sem_gpu_ = nullptr;
  iree_hal_semaphore_t* sem_pack_ = nullptr;
  iree_hal_semaphore_t* sem_npu_ = nullptr;
  uint64_t v_gpu_ = 0;
  uint64_t v_pack_ = 0;
  uint64_t v_npu_ = 0;

  iree_hal_command_buffer_t* recording_cmd_ = nullptr;
  bool record_needs_barrier_ = false;
  std::vector<FbExec*> execs_;
};

}  // namespace dsv41
