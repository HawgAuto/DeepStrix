#include "iree_fullbox.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace dsv41 {

void IreeFullBox::check(iree_status_t st, const char* where) {
  if (iree_status_is_ok(st)) return;
  std::fprintf(stderr, "[IreeFullBox FATAL] %s: ", where);
  iree_status_fprint(stderr, st);
  std::fprintf(stderr, "\n");
  iree_status_ignore(st);
  std::exit(1);
}

IreeFullBox::~IreeFullBox() {
  for (auto* e : execs_) {
    if (e && e->exec) iree_hal_executable_release(e->exec);
    delete e;
  }
  execs_.clear();
  if (sem_gpu_) iree_hal_semaphore_release(sem_gpu_);
  if (sem_pack_) iree_hal_semaphore_release(sem_pack_);
  if (sem_npu_) iree_hal_semaphore_release(sem_npu_);
  if (pool_shared_dev_) iree_hal_pool_release(pool_shared_dev_);
  if (pool_npu_host_) iree_hal_pool_release(pool_npu_host_);
  if (pool_shared_host_) iree_hal_pool_release(pool_shared_host_);
  if (pool_host_mailbox_) iree_hal_pool_release(pool_host_mailbox_);
  if (pool_gpu_host_) iree_hal_pool_release(pool_gpu_host_);
  if (grp_) iree_hal_device_group_release(grp_);
  if (tr_) iree_async_frontier_tracker_release(tr_);
  if (npu_) iree_hal_device_release(npu_);
  if (gpu_) iree_hal_device_release(gpu_);
  if (pp_) iree_async_proactor_pool_release(pp_);
  if (d_npu_) iree_hal_driver_release(d_npu_);
  if (d_gpu_) iree_hal_driver_release(d_gpu_);
  if (reg_) iree_hal_driver_registry_free(reg_);
}

void IreeFullBox::init(bool enable_npu) {
  check(iree_hal_driver_registry_allocate(iree_allocator_system(), &reg_), "reg_alloc");
  check(iree_hal_amd_driver_module_register(reg_), "amd_driver_reg");
  check(iree_hal_driver_registry_acquire_driver(reg_, IREE_SV("amdgpu"), &d_gpu_), "acq_amdgpu");
  if (enable_npu) {
    iree_status_t st = iree_hal_driver_registry_acquire_driver(reg_, IREE_SV("xdna"), &d_npu_);
    if (!iree_status_is_ok(st)) {
      std::fprintf(stderr, "[IreeFullBox] WARN: xdna driver unavailable; continuing GPU-only\n");
      iree_status_ignore(st);
      d_npu_ = nullptr;
    }
  }

  check(iree_async_proactor_pool_create(1, nullptr, iree_async_proactor_pool_options_default(),
                                        iree_allocator_system(), &pp_), "proactor_pool");

  iree_hal_device_create_params_t dp = iree_hal_device_create_params_default();
  dp.proactor_pool = pp_;
  dp.event_sink = iree_hal_device_event_sink_stderr();
  check(iree_hal_driver_create_device_by_uri(d_gpu_, IREE_SV("amdgpu://0"), &dp,
                                             iree_allocator_system(), &gpu_), "open_amdgpu0");
  if (d_npu_) {
    iree_status_t st = iree_hal_driver_create_device_by_uri(
        d_npu_, IREE_SV("xdna://0?columns=8"), &dp, iree_allocator_system(), &npu_);
    if (!iree_status_is_ok(st)) {
      std::fprintf(stderr, "[IreeFullBox] WARN: failed to open xdna://0?columns=8; continuing GPU-only\n");
      iree_status_ignore(st);
      npu_ = nullptr;
    }
  }

  check(iree_async_frontier_tracker_create(iree_async_frontier_tracker_options_default(),
                                           iree_allocator_system(), &tr_), "frontier_tracker");
  iree_hal_device_group_builder_t gb;
  iree_hal_device_group_builder_initialize(&gb, tr_);
  iree_hal_device_group_builder_add_device(&gb, gpu_);
  if (npu_) iree_hal_device_group_builder_add_device(&gb, npu_);
  check(iree_hal_device_group_builder_finalize(&gb, iree_allocator_system(), &grp_), "device_group");

  gq_ = iree_hal_device_queue(gpu_, 0, 0);
  if (npu_) nq_ = iree_hal_device_queue(npu_, 0, 0);

  // 1. GPU + Persistent Host pool WITH HOST_POINTER import enabled (zero-copy mmap 2M-THP ExpertCache!)
  {
    iree_hal_pool_family_access_t fam{};
    fam.family = iree_hal_queue_family(gq_);
    fam.usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_DISPATCH;
    iree_hal_pool_scope_t scope{};
    scope.family_count = 1;
    scope.families = &fam;
    scope.host.access = IREE_HAL_MEMORY_ACCESS_ALL;
    scope.host.modes = IREE_HAL_MAPPING_MODE_SCOPED | IREE_HAL_MAPPING_MODE_PERSISTENT;

    iree_hal_pool_import_class_t ic{};
    ic.storage_class = iree_hal_make_external_storage_class(IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER);
    iree_hal_slab_pool_options_t po;
    iree_hal_slab_pool_options_initialize(&po);
    po.imports.class_count = 1;
    po.imports.classes = &ic;
    check(iree_hal_slab_pool_create(grp_, scope, &po, iree_allocator_system(), &pool_gpu_host_), "pool_gpu_host");
  }

  // 1b. Wave 45B-1 (Guardrail #72): Dedicated MTYPE_UC (DEVICE_UNCACHED | HOST_COHERENT) mailbox pool!
  // Verified 0/10,000 stale on gfx1151 with release_host=false + s_waitcnt_vscnt 0 (kills 42x 4 MiB GL2 WBs/pass!).
  {
    iree_hal_pool_family_access_t fam{};
    fam.family = iree_hal_queue_family(gq_);
    fam.usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_DISPATCH;
    fam.requirements = IREE_HAL_POOL_ACCESS_REQUIRE_COHERENT_WITH_HOST |
                       IREE_HAL_POOL_ACCESS_REQUIRE_UNCACHED;
    iree_hal_pool_scope_t scope{};
    scope.family_count = 1;
    scope.families = &fam;
    scope.host.access = IREE_HAL_MEMORY_ACCESS_ALL;
    scope.host.modes = IREE_HAL_MAPPING_MODE_SCOPED | IREE_HAL_MAPPING_MODE_PERSISTENT;
    iree_hal_slab_pool_options_t po;
    iree_hal_slab_pool_options_initialize(&po);
    iree_status_t st = iree_hal_slab_pool_create(grp_, scope, &po, iree_allocator_system(), &pool_host_mailbox_);
    if (!iree_status_is_ok(st)) {
      std::fprintf(stderr, "[IreeFullBox] WARN: MTYPE_UC mailbox pool unavailable; falling back to release_host=true\n");
      iree_status_ignore(st);
      pool_host_mailbox_ = nullptr;
    }
  }

  // 2 & 3. Unified Zero-Copy GPU + XDNA 2 NPU shared pools (host-mapped & device-only)
  if (npu_) {
    iree_hal_pool_family_access_t fams[2]{};
    fams[0].family = iree_hal_queue_family(gq_);
    fams[0].usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_DISPATCH;
    fams[1].family = iree_hal_queue_family(nq_);
    fams[1].usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_DISPATCH;
    fams[1].interfaces = (UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_XDNA_SHIM_DMA);

    iree_hal_slab_pool_options_t po;
    iree_hal_slab_pool_options_initialize(&po);

    iree_hal_pool_scope_t hs{};
    hs.family_count = 2;
    hs.families = fams;
    hs.host.access = IREE_HAL_MEMORY_ACCESS_ALL;
    hs.host.modes = IREE_HAL_MAPPING_MODE_SCOPED | IREE_HAL_MAPPING_MODE_PERSISTENT;
    check(iree_hal_slab_pool_create(grp_, hs, &po, iree_allocator_system(), &pool_shared_host_), "pool_shared_host");

    iree_hal_pool_scope_t ds{};
    ds.family_count = 2;
    ds.families = fams;
    ds.host.access = IREE_HAL_MEMORY_ACCESS_NONE;
    ds.host.modes = 0;
    check(iree_hal_slab_pool_create(grp_, ds, &po, iree_allocator_system(), &pool_shared_dev_), "pool_shared_dev");

    // Wave 60: Dedicated WB-cached CPU+XDNA2 Shim-DMA pool (avoids uncached WC CPU reads/writes!)
    iree_hal_pool_scope_t ns{};
    ns.family_count = 1;
    ns.families = &fams[1];
    ns.host.access = IREE_HAL_MEMORY_ACCESS_ALL;
    ns.host.modes = IREE_HAL_MAPPING_MODE_SCOPED | IREE_HAL_MAPPING_MODE_PERSISTENT;
    ns.host.properties = IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED | IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK;
    iree_status_t st_nh = iree_hal_slab_pool_create(grp_, ns, &po, iree_allocator_system(), &pool_npu_host_);
    if (!iree_status_is_ok(st_nh)) {
      iree_status_ignore(st_nh);
      pool_npu_host_ = nullptr;
    }
  }

  check(iree_hal_semaphore_create(gpu_, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
                                  IREE_HAL_SEMAPHORE_FLAG_NONE, &sem_gpu_), "sem_gpu");
  check(iree_hal_semaphore_create(gpu_, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
                                  IREE_HAL_SEMAPHORE_FLAG_NONE, &sem_pack_), "sem_pack");
  if (npu_) {
    check(iree_hal_semaphore_create(npu_, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
                                    IREE_HAL_SEMAPHORE_FLAG_NONE, &sem_npu_), "sem_npu");
  }

  std::fprintf(stderr, "[IreeFullBox] PURE libiree.so (ZERO HIP, ZERO ROCm, ZERO XRT!): amdgpu://0%s\n",
               npu_ ? " + xdna://0?columns=8 (32 AIE2P cores!)" : " (GPU-only)");
}

static FbBuf alloc_from_pool(iree_hal_pool_t* pool, size_t bytes, size_t align, bool map_persistent) {
  FbBuf b;
  size_t aligned = (bytes + 4095ULL) & ~4095ULL;
  if (aligned == 0) aligned = 4096ULL;
  IreeFullBox::check(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(aligned, align), iree_infinite_timeout(), &b.buf), "pool_alloc");
  b.bytes = bytes;
  if (map_persistent) {
    IreeFullBox::check(iree_hal_buffer_map_range(
        b.buf, IREE_HAL_MAPPING_MODE_PERSISTENT, IREE_HAL_MEMORY_ACCESS_ALL,
        IREE_HAL_BUFFER_MAP_FLAG_NONE, 0, aligned, &b.mapping), "map_persistent");
    b.mapped = true;
    b.host_ptr = b.mapping.contents.data;
  }
  return b;
}

FbBuf IreeFullBox::alloc_gpu_host(size_t bytes, size_t align) {
  return alloc_from_pool(pool_gpu_host_, bytes, align, true);
}

FbBuf IreeFullBox::alloc_host_mailbox(size_t bytes, size_t align) {
  if (!pool_host_mailbox_) return alloc_gpu_host(bytes, align);
  return alloc_from_pool(pool_host_mailbox_, bytes, align, true);
}

FbBuf IreeFullBox::alloc_shared_host(size_t bytes, size_t align) {
  if (!pool_shared_host_) return alloc_gpu_host(bytes, align);
  return alloc_from_pool(pool_shared_host_, bytes, align, true);
}

FbBuf IreeFullBox::alloc_npu_host(size_t bytes, size_t align) {
  if (pool_npu_host_) return alloc_from_pool(pool_npu_host_, bytes, align, true);
  return alloc_shared_host(bytes, align);
}

FbBuf IreeFullBox::alloc_shared_dev(size_t bytes, size_t align) {
  if (!pool_shared_dev_) return alloc_gpu_host(bytes, align);
  return alloc_from_pool(pool_shared_dev_, bytes, align, false);
}

FbBuf IreeFullBox::import_host_mmap(void* ptr, size_t bytes) {
  FbBuf b;
  iree_hal_external_storage_t ext{};
  ext.storage_class = iree_hal_make_external_storage_class(IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER);
  ext.payload.host_pointer = ptr;
  ext.byte_length = bytes;
  ext.host_properties = IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED | IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK;
  ext.maintenance_range = iree_hal_make_buffer_range(0, bytes);
  check(iree_hal_pool_import_buffer(pool_gpu_host_, &ext, iree_hal_make_buffer_range(0, bytes), &b.buf),
        "import_host_mmap");
  b.host_ptr = ptr;
  b.bytes = bytes;
  b.mapped = false;
  return b;
}

void IreeFullBox::free_buf(FbBuf& b) {
  if (b.mapped && b.buf) {
    iree_hal_buffer_unmap_range(&b.mapping);
    b.mapped = false;
  }
  if (b.buf) {
    iree_hal_buffer_release(b.buf);
    b.buf = nullptr;
  }
  b.host_ptr = nullptr;
  b.bytes = 0;
}

static FbExec* load_exec_common(iree_hal_device_t* dev, iree_hal_queue_t* q, const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::fprintf(stderr, "[IreeFullBox FATAL] missing executable: %s\n", path.c_str());
    std::exit(1);
  }
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> data((size_t)sz);
  if (std::fread(data.data(), 1, data.size(), f) != data.size()) {
    std::fprintf(stderr, "[IreeFullBox FATAL] failed reading %s\n", path.c_str());
    std::exit(1);
  }
  std::fclose(f);

  const iree_hal_device_executable_spec_t* spec = iree_hal_device_spec_executables(iree_hal_device_spec(dev));
  iree_hal_executable_load_params_t lp;
  iree_hal_executable_load_params_initialize(&lp);
  lp.executable_data = iree_make_const_byte_span(data.data(), data.size());
  auto* out = new FbExec();
  IreeFullBox::check(iree_hal_executable_load(iree_hal_queue_family(q), &spec->targets[0], &lp, &out->exec),
                     path.c_str());
  return out;
}

FbExec* IreeFullBox::load_gpu_hsaco(const std::string& path) {
  auto* e = load_exec_common(gpu_, gq_, path);
  execs_.push_back(e);
  return e;
}

FbExec* IreeFullBox::load_npu_xdna(const std::string& path) {
  if (!npu_) return nullptr;
  auto* e = load_exec_common(npu_, nq_, path);
  execs_.push_back(e);
  return e;
}

FbKernel IreeFullBox::get_kernel(FbExec* ex, const char* symbol) {
  FbKernel k;
  if (!ex || !ex->exec) return k;
  auto it = ex->fns.find(symbol);
  if (it != ex->fns.end()) {
    k.exec = ex->exec;
    k.fn = it->second;
    return k;
  }
  iree_hal_executable_function_t fn{};
  check(iree_hal_executable_lookup_function_by_name(ex->exec, iree_make_cstring_view(symbol), &fn), symbol);
  ex->fns[symbol] = fn;
  k.exec = ex->exec;
  k.fn = fn;
  return k;
}

static inline iree_hal_dispatch_config_t make_dispatch_cfg(
    uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz) {
  auto c = iree_hal_make_static_dispatch_config(gx, gy, gz);
  c.workgroup_size[0] = bx;
  c.workgroup_size[1] = by;
  c.workgroup_size[2] = bz;
  return c;
}

void IreeFullBox::dispatch_gpu(const FbKernel& k,
                               uint32_t gx, uint32_t gy, uint32_t gz,
                               uint32_t bx, uint32_t by, uint32_t bz,
                               const iree_hal_buffer_ref_t* refs, size_t ref_count,
                               const void* constants, size_t const_bytes) {
  auto cfg = make_dispatch_cfg(gx, gy, gz, bx, by, bz);
  iree_const_byte_span_t cspan = constants && const_bytes
                                     ? iree_make_const_byte_span(constants, const_bytes)
                                     : iree_const_byte_span_empty();
  iree_hal_buffer_ref_list_t blist{ref_count, refs};
  if (recording_cmd_) {
    if (record_needs_barrier_) {
      iree_hal_barrier_t bar{};
      bar.source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER;
      bar.target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER;
      bar.flags = IREE_HAL_BARRIER_FLAG_NONE;
      iree_hal_memory_barrier_t mbar{};
      mbar.source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE | IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE;
      mbar.target_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_READ | IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE |
                          IREE_HAL_ACCESS_SCOPE_TRANSFER_READ | IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE;
      bar.memory_barrier_count = 1;
      bar.memory_barriers = &mbar;
      check(iree_hal_command_buffer_barrier(recording_cmd_, &bar), "cmd_barrier");
    }
    check(iree_hal_command_buffer_dispatch(recording_cmd_, k.exec, k.fn, cfg, cspan, blist,
                                           IREE_HAL_DISPATCH_FLAG_NONE), "cmd_dispatch");
    record_needs_barrier_ = true;
    return;
  }
  iree_hal_semaphore_list_t empty{0, nullptr, nullptr};
  check(iree_hal_queue_dispatch(gq_, empty, empty, k.exec, k.fn, cfg, cspan, blist, nullptr,
                                IREE_HAL_DISPATCH_FLAG_NONE), "queue_dispatch_gpu");
}

uint64_t IreeFullBox::dispatch_gpu_signal(const FbKernel& k,
                                          uint32_t gx, uint32_t gy, uint32_t gz,
                                          uint32_t bx, uint32_t by, uint32_t bz,
                                          const iree_hal_buffer_ref_t* refs, size_t ref_count,
                                          const void* constants, size_t const_bytes,
                                          iree_hal_semaphore_t* wait_sem, uint64_t wait_val,
                                          iree_hal_semaphore_t* sig_sem, uint64_t& sig_counter) {
  auto cfg = make_dispatch_cfg(gx, gy, gz, bx, by, bz);
  iree_const_byte_span_t cspan = constants && const_bytes
                                     ? iree_make_const_byte_span(constants, const_bytes)
                                     : iree_const_byte_span_empty();
  iree_hal_buffer_ref_list_t blist{ref_count, refs};
  iree_hal_semaphore_list_t wl = (wait_sem && wait_val)
                                     ? iree_hal_semaphore_list_t{1, &wait_sem, &wait_val}
                                     : iree_hal_semaphore_list_t{0, nullptr, nullptr};
  uint64_t sv = 0;
  iree_hal_semaphore_list_t sl{0, nullptr, nullptr};
  if (sig_sem) {
    sv = ++sig_counter;
    sl = {1, &sig_sem, &sv};
  }
  check(iree_hal_queue_dispatch(gq_, wl, sl, k.exec, k.fn, cfg, cspan, blist, nullptr,
                                IREE_HAL_DISPATCH_FLAG_NONE), "queue_dispatch_gpu_sig");
  return sv;
}

void IreeFullBox::copy_gpu(const FbBuf& dst, size_t dst_off, const FbBuf& src, size_t src_off, size_t len) {
  if (len == 0) return;
  if (recording_cmd_) {
    if (record_needs_barrier_) {
      iree_hal_barrier_t bar{};
      bar.source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER;
      bar.target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER;
      iree_hal_memory_barrier_t mbar{};
      mbar.source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE | IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE;
      mbar.target_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_READ | IREE_HAL_ACCESS_SCOPE_TRANSFER_READ;
      bar.memory_barrier_count = 1;
      bar.memory_barriers = &mbar;
      check(iree_hal_command_buffer_barrier(recording_cmd_, &bar), "cmd_copy_barrier");
    }
    check(iree_hal_command_buffer_copy_buffer_linear(recording_cmd_, src.ref(src_off, len), dst.ref(dst_off, len),
                                                     IREE_HAL_COPY_FLAG_NONE), "cmd_copy");
    record_needs_barrier_ = true;
    return;
  }
  iree_hal_semaphore_list_t empty{0, nullptr, nullptr};
  check(iree_hal_queue_copy_linear(gq_, empty, empty, src.buf, src.base_off + src_off, dst.buf, dst.base_off + dst_off, len,
                                   nullptr, IREE_HAL_COPY_FLAG_NONE), "queue_copy");
}

void IreeFullBox::fill_gpu_u32(const FbBuf& dst, size_t off, size_t len, uint32_t pattern) {
  if (len == 0) return;
  if (recording_cmd_) {
    if (record_needs_barrier_) {
      iree_hal_barrier_t bar{};
      bar.source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER;
      bar.target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER;
      iree_hal_memory_barrier_t mbar{};
      mbar.source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE | IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE;
      mbar.target_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_READ | IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE;
      bar.memory_barrier_count = 1;
      bar.memory_barriers = &mbar;
      check(iree_hal_command_buffer_barrier(recording_cmd_, &bar), "cmd_fill_barrier");
    }
    check(iree_hal_command_buffer_fill_buffer_linear(recording_cmd_, dst.ref(off, len), &pattern, sizeof(pattern),
                                                     IREE_HAL_FILL_FLAG_NONE), "cmd_fill");
    record_needs_barrier_ = true;
    return;
  }
  iree_hal_semaphore_list_t empty{0, nullptr, nullptr};
  check(iree_hal_queue_fill_linear(gq_, empty, empty, dst.buf, dst.base_off + off, len, &pattern, sizeof(pattern),
                                   nullptr, IREE_HAL_FILL_FLAG_NONE), "queue_fill");
}

uint64_t IreeFullBox::dispatch_npu(const FbKernel& k,
                                   const iree_hal_buffer_ref_t* refs, size_t ref_count,
                                   iree_hal_semaphore_t* wait_sem, uint64_t wait_val) {
  iree_hal_semaphore_list_t wl = (wait_sem && wait_val)
                                     ? iree_hal_semaphore_list_t{1, &wait_sem, &wait_val}
                                     : iree_hal_semaphore_list_t{0, nullptr, nullptr};
  uint64_t sv = ++v_npu_;
  iree_hal_semaphore_list_t sl{1, &sem_npu_, &sv};
  check(iree_hal_queue_dispatch(nq_, wl, sl, k.exec, k.fn,
                                iree_hal_make_static_dispatch_config(1, 1, 1),
                                iree_const_byte_span_empty(), {ref_count, refs}, nullptr,
                                IREE_HAL_DISPATCH_FLAG_NONE), "queue_dispatch_npu");
  return sv;
}

iree_hal_command_buffer_t* IreeFullBox::begin_record(bool acquire_host) {
  iree_hal_command_buffer_t* cmd = nullptr;
  check(iree_hal_command_buffer_create(
      iree_hal_queue_family(gq_), (iree_hal_command_buffer_mode_t)0,
      IREE_HAL_COMMAND_CATEGORY_DISPATCH | IREE_HAL_COMMAND_CATEGORY_TRANSFER, 0, &cmd), "cmd_create");
  check(iree_hal_command_buffer_begin(cmd), "cmd_begin");
  iree_hal_barrier_t bar{};
  bar.source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER |
                          (acquire_host ? IREE_HAL_EXECUTION_STAGE_HOST : 0);
  bar.target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER;
  bar.flags = IREE_HAL_BARRIER_FLAG_NONE;
  iree_hal_memory_barrier_t mbar{};
  mbar.source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE | IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE |
                      (acquire_host ? IREE_HAL_ACCESS_SCOPE_HOST_WRITE : 0);
  mbar.target_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_READ | IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE |
                      IREE_HAL_ACCESS_SCOPE_TRANSFER_READ | IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE;
  bar.memory_barrier_count = 1;
  bar.memory_barriers = &mbar;
  check(iree_hal_command_buffer_barrier(cmd, &bar), "cmd_begin_barrier");
  recording_cmd_ = cmd;
  record_needs_barrier_ = false;
  return cmd;
}

void IreeFullBox::end_record(iree_hal_command_buffer_t* cmd, bool release_host) {
  if (release_host) {
    iree_hal_barrier_t bar{};
    bar.source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER;
    bar.target_stage_mask = IREE_HAL_EXECUTION_STAGE_HOST | IREE_HAL_EXECUTION_STAGE_DISPATCH |
                            IREE_HAL_EXECUTION_STAGE_TRANSFER;
    bar.flags = IREE_HAL_BARRIER_FLAG_NONE;
    iree_hal_memory_barrier_t mbar{};
    mbar.source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE | IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE;
    mbar.target_scope = IREE_HAL_ACCESS_SCOPE_HOST_READ | IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
                        IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE | IREE_HAL_ACCESS_SCOPE_TRANSFER_READ |
                        IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE;
    bar.memory_barrier_count = 1;
    bar.memory_barriers = &mbar;
    check(iree_hal_command_buffer_barrier(cmd, &bar), "cmd_end_barrier");
  }
  check(iree_hal_command_buffer_end(cmd), "cmd_end");
  recording_cmd_ = nullptr;
  record_needs_barrier_ = false;
}

void IreeFullBox::replay_cmd(iree_hal_command_buffer_t* cmd) {
  iree_hal_semaphore_list_t empty{0, nullptr, nullptr};
  check(iree_hal_queue_execute(gq_, empty, empty, cmd, iree_hal_buffer_binding_table_empty(),
                               IREE_HAL_QUEUE_EXECUTE_FLAG_NONE), "queue_execute_cmd");
}

uint64_t IreeFullBox::replay_cmd_signal(iree_hal_command_buffer_t* cmd) {
  uint64_t sv = ++v_gpu_;
  iree_hal_semaphore_list_t empty{0, nullptr, nullptr};
  iree_hal_semaphore_list_t sl{1, &sem_gpu_, &sv};
  check(iree_hal_queue_execute(gq_, empty, sl, cmd, iree_hal_buffer_binding_table_empty(),
                               IREE_HAL_QUEUE_EXECUTE_FLAG_NONE), "queue_execute_cmd_sig");
  return sv;
}

void IreeFullBox::release_cmd(iree_hal_command_buffer_t* cmd) {
  if (cmd) iree_hal_command_buffer_release(cmd);
}

uint64_t IreeFullBox::mark_gpu() {
  if (!gq_) return 0;
  uint64_t sv = ++v_gpu_;
  iree_hal_semaphore_list_t empty{0, nullptr, nullptr};
  iree_hal_semaphore_list_t sl{1, &sem_gpu_, &sv};
  check(iree_hal_queue_barrier(gq_, empty, sl, nullptr, IREE_HAL_QUEUE_BARRIER_FLAG_NONE), "gpu_barrier_mark");
  return sv;
}

void IreeFullBox::wait_gpu(uint64_t val) {
  if (!gq_ || val == 0) return;
  check(iree_hal_semaphore_wait(sem_gpu_, val, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE), "wait_gpu");
}

void IreeFullBox::sync_gpu() {
  if (!gq_) return;
  uint64_t sv = mark_gpu();
  check(iree_hal_semaphore_wait(sem_gpu_, sv, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE), "sync_gpu");
}

void IreeFullBox::wait_npu(uint64_t val) {
  if (!npu_ || val == 0) return;
  check(iree_hal_semaphore_wait(sem_npu_, val, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE), "wait_npu");
}

bool IreeFullBox::is_npu_done(uint64_t val) const {
  if (!npu_ || !sem_npu_ || val == 0) return true;
  uint64_t cur = 0;
  iree_status_t st = iree_hal_semaphore_query(sem_npu_, &cur);
  if (!iree_status_is_ok(st)) {
    iree_status_ignore(st);
    return false;
  }
  return cur >= val;
}

void IreeFullBox::sync_npu() {
  wait_npu(v_npu_);
}

void IreeFullBox::sync_all() {
  sync_gpu();
  sync_npu();
}

}  // namespace dsv41
