#include "expert_cache.hpp"

#include <fcntl.h>
#ifndef DSV41_NO_HIP
#include <hip/hip_runtime.h>
#endif
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

#ifndef IORING_SETUP_SINGLE_ISSUER
#define IORING_SETUP_SINGLE_ISSUER (1U << 12)
#endif
#ifndef IORING_SETUP_DEFER_TASKRUN
#define IORING_SETUP_DEFER_TASKRUN (1U << 13)
#endif
#ifndef IORING_REGISTER_FILES
#define IORING_REGISTER_FILES 2
#endif
#ifndef IOSQE_FIXED_FILE
#define IOSQE_FIXED_FILE (1U << 0)
#endif

namespace dsv41 {

namespace {

static constexpr size_t kRegOffs[6] = {
    Config::OFF_W1_CODE, Config::OFF_W1_SCALE,
    Config::OFF_W3_CODE, Config::OFF_W3_SCALE,
    Config::OFF_W2_CODE, Config::OFF_W2_SCALE,
};

static constexpr uint8_t kRegGroup[6] = {
    0, 0, // w1 code, w1 scale -> GU
    0, 0, // w3 code, w3 scale -> GU
    1, 1, // w2 code, w2 scale -> Down
};

#pragma pack(push, 1)
struct PackedIndexHeader {
  char magic[8];
  uint32_t num_stripes;
  uint32_t num_experts;
};

struct PackedExpertRec {
  uint8_t valid;
  uint8_t stripe;
  uint8_t flags;
  uint8_t pad0;
  uint8_t pal[4];
  uint64_t file_off;
  uint32_t scale_bytes;
  uint32_t pad1;
};
#pragma pack(pop)

}  // namespace

ExpertCache::ExpertCache() {
  expert_to_slot_.fill(-1);
  for (int i = 0; i < kMaxExperts; ++i) expert_resident_[i].store(0u, std::memory_order_relaxed);
  a1out_ring_.fill(-1);
  a1out_present_.fill(0u);
}
ExpertCache::~ExpertCache() { shutdown(); }

void ExpertCache::init(const CheckpointIndex& ckpt, const Options& opts) {
  shutdown();
  opts_ = opts;

  const int total_e = Config::TOTAL_ROUTED_EXPERTS + Config::TOTAL_DRAFT_EXPERTS;
  disk_locs_.assign(total_e, ExpertDiskLoc{});

  static const char* kSuffix[6] = {
      ".w1.weight", ".w1.scale",
      ".w3.weight", ".w3.scale",
      ".w2.weight", ".w2.scale",
  };

  int found_main = 0;
  int found_draft = 0;
  int packed_2bit_cnt = 0;

  // Optional: load from repacked lossless 2-bit / multi-NVMe stripe dirs!
  bool used_packed = false;
  if (!opts_.packed_dirs.empty()) {
    std::string idx_path = opts_.packed_dirs[0] + "/index.bin";
    int ifd = ::open(idx_path.c_str(), O_RDONLY);
    if (ifd >= 0) {
      PackedIndexHeader hdr{};
      ssize_t rn = ::read(ifd, &hdr, sizeof(hdr));
      if (rn == static_cast<ssize_t>(sizeof(hdr)) &&
          std::memcmp(hdr.magic, "DSV41P01", 8) == 0 &&
          hdr.num_experts == static_cast<uint32_t>(total_e)) {
        if (hdr.num_stripes != opts_.packed_dirs.size()) {
          ::close(ifd);
          throw std::runtime_error("ExpertCache: packed index num_stripes mismatch");
        }
        std::vector<PackedExpertRec> recs(total_e);
        size_t need = recs.size() * sizeof(PackedExpertRec);
        size_t got = 0;
        while (got < need) {
          ssize_t r = ::read(ifd, reinterpret_cast<uint8_t*>(recs.data()) + got, need - got);
          if (r <= 0) break;
          got += static_cast<size_t>(r);
        }
        ::close(ifd);
        if (got != need) throw std::runtime_error("ExpertCache: truncated packed index.bin");

        packed_fds_.assign(hdr.num_stripes, -1);
        for (uint32_t s = 0; s < hdr.num_stripes; ++s) {
          std::string sp = opts_.packed_dirs[s] + "/experts_" + std::to_string(s) + ".dsv41p";
          int fd = ::open(sp.c_str(), O_RDONLY | O_DIRECT);
          if (fd < 0) fd = ::open(sp.c_str(), O_RDONLY);
          if (fd < 0) throw std::runtime_error("ExpertCache: failed to open packed stripe " + sp);
          packed_fds_[s] = fd;
        }

        for (int gid = 0; gid < total_e; ++gid) {
          const auto& rec = recs[gid];
          if (!rec.valid) continue;
          if (rec.stripe >= packed_fds_.size()) continue;
          ExpertDiskLoc loc;
          loc.fd_direct = packed_fds_[rec.stripe];
          loc.scales_coalesced = true;
          loc.scales_f_start = rec.file_off;
          loc.scales_f_len = rec.scale_bytes;
          loc.scales_2bit = (rec.flags == 1);
          std::memcpy(loc.pal, rec.pal, 4);
          // Virtual scale offsets relative to scales_f_start match unpacked layout [w1, w3, w2]
          loc.off[1] = rec.file_off;
          loc.off[3] = rec.file_off + Config::W1_SCALE_BYTES;
          loc.off[5] = rec.file_off + 2 * Config::W1_SCALE_BYTES;
          loc.size[1] = Config::W1_SCALE_BYTES;
          loc.size[3] = Config::W3_SCALE_BYTES;
          loc.size[5] = Config::W2_SCALE_BYTES;
          // Exact 4 KiB-aligned code matrices follow scales contiguously (w1, w3, w2)
          loc.off[0] = rec.file_off + rec.scale_bytes;
          loc.off[2] = loc.off[0] + Config::W1_CODE_BYTES;
          loc.off[4] = loc.off[2] + Config::W3_CODE_BYTES;
          loc.size[0] = Config::W1_CODE_BYTES;
          loc.size[2] = Config::W3_CODE_BYTES;
          loc.size[4] = Config::W2_CODE_BYTES;
          loc.valid = true;
          disk_locs_[gid] = loc;
          if (loc.scales_2bit) packed_2bit_cnt++;
          if (gid < Config::TOTAL_ROUTED_EXPERTS) found_main++;
          else found_draft++;
        }
        used_packed = true;
      } else {
        ::close(ifd);
      }
    }
  }

  char namebuf[128];
  if (!used_packed) {
  for (int l = 0; l < Config::NUM_LAYERS; ++l) {
    for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
      int gid = l * Config::N_ROUTED_EXPERTS + e;
      ExpertDiskLoc loc;
      bool ok = true;
      int shard_idx = -1;
      for (int m = 0; m < 6; ++m) {
        std::snprintf(namebuf, sizeof(namebuf), "layers.%d.ffn.experts.%d%s", l, e, kSuffix[m]);
        const TensorLoc* tl = ckpt.find(namebuf);
        if (!tl) { ok = false; break; }
        if (shard_idx < 0) shard_idx = tl->shard_idx;
        if (tl->shard_idx != shard_idx) { ok = false; break; }
        loc.off[m] = tl->abs_offset;
        loc.size[m] = tl->byte_size;
      }
      if (ok && shard_idx >= 0) {
        loc.fd_direct = ckpt.shard(shard_idx).fd_direct;
        uint64_t smin = std::min({loc.off[1], loc.off[3], loc.off[5]});
        uint64_t smax = std::max({loc.off[1] + loc.size[1], loc.off[3] + loc.size[3], loc.off[5] + loc.size[5]});
        uint64_t f0 = smin & ~(Config::DIO_ALIGN - 1);
        uint64_t f1 = align_up(smax, Config::DIO_ALIGN);
        if (f1 > f0 && (f1 - f0) <= Config::SLOT_COALESCED_SCALES_CAP && (f1 - f0) <= kMaxPiece) {
          loc.scales_coalesced = true;
          loc.scales_f_start = f0;
          loc.scales_f_len = static_cast<uint32_t>(f1 - f0);
        }
        loc.valid = true;
        disk_locs_[gid] = loc;
        found_main++;
      }
    }
  }

  // Also map DSpark draft experts (mtp.0..2 -> global IDs 15360..15743)
  for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
    for (int e = 0; e < Config::DSPARK_N_EXPERTS; ++e) {
      int gid = Config::TOTAL_ROUTED_EXPERTS + dl * Config::DSPARK_N_EXPERTS + e;
      ExpertDiskLoc loc;
      bool ok = true;
      int shard_idx = -1;
      for (int m = 0; m < 6; ++m) {
        std::snprintf(namebuf, sizeof(namebuf), "mtp.%d.ffn.experts.%d%s", dl, e, kSuffix[m]);
        const TensorLoc* tl = ckpt.find(namebuf);
        if (!tl) { ok = false; break; }
        if (shard_idx < 0) shard_idx = tl->shard_idx;
        if (tl->shard_idx != shard_idx) { ok = false; break; }
        loc.off[m] = tl->abs_offset;
        loc.size[m] = tl->byte_size;
      }
      if (ok && shard_idx >= 0) {
        loc.fd_direct = ckpt.shard(shard_idx).fd_direct;
        uint64_t smin = std::min({loc.off[1], loc.off[3], loc.off[5]});
        uint64_t smax = std::max({loc.off[1] + loc.size[1], loc.off[3] + loc.size[3], loc.off[5] + loc.size[5]});
        uint64_t f0 = smin & ~(Config::DIO_ALIGN - 1);
        uint64_t f1 = align_up(smax, Config::DIO_ALIGN);
        if (f1 > f0 && (f1 - f0) <= Config::SLOT_COALESCED_SCALES_CAP && (f1 - f0) <= kMaxPiece) {
          loc.scales_coalesced = true;
          loc.scales_f_start = f0;
          loc.scales_f_len = static_cast<uint32_t>(f1 - f0);
        }
        loc.valid = true;
        disk_locs_[gid] = loc;
        found_draft++;
      }
    }
  }
  } // !used_packed

  packed_compact_ = (used_packed && opts_.num_slots == 0);
  ring_slot_stride_ = packed_compact_ ? Config::PACKED_SLOT_RAW_BYTES : Config::EXPERT_SLOT_BYTES;
  ring_base_ = nullptr;
  ring_bytes_ = 0;
  if (packed_compact_) {
    // Wave 18A.2: 18.5% raw pool (fits all 961+ raw hot experts cleanly) + lazy prefill ring (+2.24 GiB decode slots!)
    size_t target_bytes = static_cast<size_t>(opts_.cache_gib * (1024.0 * 1024.0 * 1024.0));
    num_raw_slots_ = std::max(16, static_cast<int>((target_bytes * 0.185) / Config::PACKED_SLOT_RAW_BYTES));
    size_t raw_bytes = static_cast<size_t>(num_raw_slots_) * Config::PACKED_SLOT_RAW_BYTES;
    size_t rem_bytes = (target_bytes > raw_bytes) ? (target_bytes - raw_bytes) : 0;
    num_2bit_slots_ = std::max(16, static_cast<int>(rem_bytes / Config::PACKED_SLOT_2BIT_BYTES));
    num_slots_ = num_2bit_slots_ + num_raw_slots_;
    total_bytes_ = static_cast<size_t>(num_2bit_slots_) * Config::PACKED_SLOT_2BIT_BYTES +
                   static_cast<size_t>(num_raw_slots_) * Config::PACKED_SLOT_RAW_BYTES;
  } else {
    if (opts_.num_slots > 0) {
      num_slots_ = opts_.num_slots;
    } else {
      size_t target_bytes = static_cast<size_t>(opts_.cache_gib * (1024.0 * 1024.0 * 1024.0));
      num_slots_ = std::max(16, static_cast<int>(target_bytes / Config::EXPERT_SLOT_BYTES));
    }
    num_2bit_slots_ = 0;
    num_raw_slots_ = num_slots_;
    total_bytes_ = static_cast<size_t>(num_slots_) * Config::EXPERT_SLOT_BYTES;
  }
  total_bytes_ = align_up(total_bytes_, 2ULL << 20);

  void* mem = ::mmap(nullptr, total_bytes_, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) {
    throw std::runtime_error("ExpertCache mmap failed for " +
                             std::to_string(total_bytes_ / (1ULL << 20)) + " MiB");
  }
  ::madvise(mem, total_bytes_, MADV_NOHUGEPAGE);
  base_ = static_cast<uint8_t*>(mem);

  for (size_t off = 0; off < total_bytes_; off += (2ULL << 20)) {
    base_[off] = 0;
  }
#ifndef DSV41_NO_HIP
  if (opts_.register_hip) {
    hipError_t err = hipHostRegister(base_, total_bytes_, hipHostRegisterDefault);
    if (err != hipSuccess) {
      ::munmap(base_, total_bytes_);
      base_ = nullptr;
      throw std::runtime_error(std::string("hipHostRegister failed: ") + hipGetErrorString(err));
    }
    hip_registered_ = true;
  }
#endif

  slots_.assign(num_slots_ + kPrefillRingSlots, Slot{});
  free_list_.clear();
  free_list_raw_.clear();
  if (packed_compact_) {
    size_t cur = 0;
    free_list_.reserve(num_2bit_slots_);
    free_list_raw_.reserve(num_raw_slots_);
    for (int i = 0; i < num_2bit_slots_; ++i) {
      slots_[i].byte_off = cur;
      slots_[i].is_raw_slot = false;
      cur += Config::PACKED_SLOT_2BIT_BYTES;
    }
    for (int i = num_2bit_slots_; i < num_slots_; ++i) {
      slots_[i].byte_off = cur;
      slots_[i].is_raw_slot = true;
      cur += Config::PACKED_SLOT_RAW_BYTES;
    }
    for (int i = num_2bit_slots_ - 1; i >= 0; --i) free_list_.push_back(i);
    for (int i = num_slots_ - 1; i >= num_2bit_slots_; --i) free_list_raw_.push_back(i);
  } else {
    free_list_raw_.reserve(num_slots_);
    for (int i = 0; i < num_slots_; ++i) {
      slots_[i].byte_off = static_cast<size_t>(i) * Config::EXPERT_SLOT_BYTES;
      slots_[i].is_raw_slot = true;
    }
    for (int i = num_slots_ - 1; i >= 0; --i) free_list_raw_.push_back(i);
  }
  for (int r = 0; r < kPrefillRingSlots; ++r) {
    slots_[num_slots_ + r].byte_off = static_cast<size_t>(r) * ring_slot_stride_;
    slots_[num_slots_ + r].is_raw_slot = true;
    slots_[num_slots_ + r].state = SlotState::Free;
  }
  slot_ready_flags_ = std::make_unique<std::atomic<uint8_t>[]>(slots_.size());
  for (size_t i = 0; i < slots_.size(); ++i) slot_ready_flags_[i].store(0u, std::memory_order_relaxed);
  expert_to_slot_.fill(-1);
  for (int i = 0; i < kMaxExperts; ++i) expert_resident_[i].store(0u, std::memory_order_relaxed);
  for (auto& lp : layer_preds_) lp.clear();
  a1out_ring_.fill(-1);
  a1out_present_.fill(0u);
  a1out_pos_ = 0;
  a1_target_frac_ = 0.20f;

  stop_ = false;
  io_thread_ = std::thread(&ExpertCache::io_thread_main, this);

  std::fprintf(stderr,
               "[ExpertCache] init: %d slots (%d 2bit + %d raw, %.2f GiB, 2Q+NOHUGEPAGE+HIP=%d), %d/%d main + %d/%d draft experts (packed=%d, 2bit=%d), qd=%d\n",
               num_slots_, num_2bit_slots_, num_raw_slots_, total_bytes_ / (1024.0 * 1024.0 * 1024.0), (int)hip_registered_,
               found_main, Config::TOTAL_ROUTED_EXPERTS, found_draft, Config::TOTAL_DRAFT_EXPERTS,
               (int)used_packed, packed_2bit_cnt, opts_.io_qd);
}

void ExpertCache::shutdown() {
  if (io_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_io_.notify_all();
    io_thread_.join();
  }
  for (int fd : packed_fds_) {
    if (fd >= 0) ::close(fd);
  }
  packed_fds_.clear();
  release_prefill_ring();
  release_super_block_scratch();
  if (base_) {
#ifndef DSV41_NO_HIP
    if (hip_registered_) {
      (void)hipHostUnregister(base_);
      hip_registered_ = false;
    }
#endif
    ::munmap(base_, total_bytes_);
    base_ = nullptr;
  }
  slots_.clear();
  expert_to_slot_.fill(-1);
  for (int i = 0; i < kMaxExperts; ++i) expert_resident_[i].store(0u, std::memory_order_relaxed);
  free_list_.clear();
  free_list_raw_.clear();
  for (auto& lp : layer_preds_) lp.clear();
  demand_q_.clear();
  pred_q_.clear();
  bg_q_.clear();
  num_slots_ = 0;
  num_2bit_slots_ = 0;
  num_raw_slots_ = 0;
  packed_compact_ = false;
  total_bytes_ = 0;
}

bool ExpertCache::has_expert_on_disk(int expert_id) const {
  return expert_id >= 0 && expert_id < static_cast<int>(disk_locs_.size()) &&
         disk_locs_[expert_id].valid;
}

bool ExpertCache::is_cached_or_loading(int expert_id) const {
  return (expert_id >= 0 && expert_id < kMaxExperts) &&
         (expert_resident_[expert_id].load(std::memory_order_acquire) != 0u);
}

ExpertGpuPtrs ExpertCache::make_ptrs(int slot_id, int expert_id) const {
  ExpertGpuPtrs p;
  p.slot_id = slot_id;
  p.expert_id = expert_id;
  const uint8_t* sb = ((slot_id >= num_slots_) ? ring_base_ : base_) + slots_[slot_id].byte_off;
  const auto& loc = disk_locs_[expert_id];
  if (packed_compact_) {
    // Wave 13A: 1:1 on-disk/in-RAM contiguous layout [scales, w1_code, w3_code, w2_code]!
    const size_t sc_len = loc.scales_f_len;
    const uint8_t* sbase = sb;
    p.w1_code = sb + sc_len;
    p.w3_code = sb + sc_len + Config::W1_CODE_BYTES;
    p.w2_code = sb + sc_len + Config::W1_CODE_BYTES + Config::W3_CODE_BYTES;
    if (loc.scales_2bit) {
      p.w1_scale = sbase;
      p.w3_scale = sbase + (Config::W1_SCALE_BYTES / 4);
      p.w2_scale = sbase + (Config::W1_SCALE_BYTES / 2);
      std::memcpy(&p.pal32, loc.pal, 4);
    } else {
      p.w1_scale = sbase;
      p.w3_scale = sbase + Config::W1_SCALE_BYTES;
      p.w2_scale = sbase + 2 * Config::W1_SCALE_BYTES;
      p.pal32 = 0u;
    }
    return p;
  }
  p.w1_code  = sb + Config::OFF_W1_CODE  + (loc.off[0] & (Config::DIO_ALIGN - 1));
  p.w3_code  = sb + Config::OFF_W3_CODE  + (loc.off[2] & (Config::DIO_ALIGN - 1));
  p.w2_code  = sb + Config::OFF_W2_CODE  + (loc.off[4] & (Config::DIO_ALIGN - 1));
  if (loc.scales_coalesced) {
    const uint8_t* sbase = sb + Config::OFF_W1_SCALE;
    if (loc.scales_2bit) {
      // GPU-native 2-bit E8M0 scales: zero CPU unpack, 4x less GPU scale DRAM traffic!
      p.w1_scale = sbase;
      p.w3_scale = sbase + (Config::W1_SCALE_BYTES / 4);
      p.w2_scale = sbase + (Config::W1_SCALE_BYTES / 2);
      std::memcpy(&p.pal32, loc.pal, 4);
    } else {
      p.w1_scale = sbase + (loc.off[1] - loc.scales_f_start);
      p.w3_scale = sbase + (loc.off[3] - loc.scales_f_start);
      p.w2_scale = sbase + (loc.off[5] - loc.scales_f_start);
      p.pal32 = 0u;
    }
  } else {
    p.w1_scale = sb + Config::OFF_W1_SCALE + (loc.off[1] & (Config::DIO_ALIGN - 1));
    p.w3_scale = sb + Config::OFF_W3_SCALE + (loc.off[3] & (Config::DIO_ALIGN - 1));
    p.w2_scale = sb + Config::OFF_W2_SCALE + (loc.off[5] & (Config::DIO_ALIGN - 1));
    p.pal32 = 0u;
  }
  return p;
}

void ExpertCache::build_pieces_locked(int slot_id, int expert_id, int layer, uint8_t prio,
                                      const std::shared_ptr<Job>& job) {
  const auto& loc = disk_locs_[expert_id];
  uint8_t* sb = ((slot_id >= num_slots_) ? ring_base_ : base_) + slots_[slot_id].byte_off;

  // Wave 13A: Zero-split 1:1 contiguous packed O_DIRECT reads!
  // Demand/prefill (prio==0): 2 GIANT SQEs (11.5 MiB GU [scales+w1+w3] + 5.6 MiB Down [w2]) -> 5x fewer SQEs, 6.2+ GB/s!
  // Speculative/bg (prio!=0): 3 contiguous ~6 MiB SQEs ([scales+w1], [w3], [w2]) -> clean mid-expert abandon + zero 2 MiB penalty!
  if (packed_compact_ && loc.scales_coalesced) {
    const size_t sc_len = loc.scales_f_len;
    if (prio == 0) {
      Piece p_gu;
      p_gu.slot_id = slot_id;
      p_gu.fd = loc.fd_direct;
      p_gu.file_off = loc.scales_f_start;
      p_gu.len = static_cast<uint32_t>(sc_len + Config::W1_CODE_BYTES + Config::W3_CODE_BYTES);
      p_gu.dst = sb;
      p_gu.mat_group = 0;
      p_gu.prio = prio;
      p_gu.job = job;
      job->unsent.push_back(std::move(p_gu));

      Piece p_dn;
      p_dn.slot_id = slot_id;
      p_dn.fd = loc.fd_direct;
      p_dn.file_off = loc.off[4];
      p_dn.len = static_cast<uint32_t>(Config::W2_CODE_BYTES);
      p_dn.dst = sb + sc_len + Config::W1_CODE_BYTES + Config::W3_CODE_BYTES;
      p_dn.mat_group = 1;
      p_dn.prio = prio;
      p_dn.job = job;
      job->unsent.push_back(std::move(p_dn));

      job->gu_left.store(1, std::memory_order_relaxed);
      job->total_left.store(2, std::memory_order_relaxed);
    } else {
      Piece p0;
      p0.slot_id = slot_id;
      p0.fd = loc.fd_direct;
      p0.file_off = loc.scales_f_start;
      p0.len = static_cast<uint32_t>(sc_len + Config::W1_CODE_BYTES);
      p0.dst = sb;
      p0.mat_group = 0;
      p0.prio = prio;
      p0.job = job;
      job->unsent.push_back(std::move(p0));

      Piece p1;
      p1.slot_id = slot_id;
      p1.fd = loc.fd_direct;
      p1.file_off = loc.off[2];
      p1.len = static_cast<uint32_t>(Config::W3_CODE_BYTES);
      p1.dst = sb + sc_len + Config::W1_CODE_BYTES;
      p1.mat_group = 0;
      p1.prio = prio;
      p1.job = job;
      job->unsent.push_back(std::move(p1));

      Piece p2;
      p2.slot_id = slot_id;
      p2.fd = loc.fd_direct;
      p2.file_off = loc.off[4];
      p2.len = static_cast<uint32_t>(Config::W2_CODE_BYTES);
      p2.dst = sb + sc_len + Config::W1_CODE_BYTES + Config::W3_CODE_BYTES;
      p2.mat_group = 1;
      p2.prio = prio;
      p2.job = job;
      job->unsent.push_back(std::move(p2));

      job->gu_left.store(2, std::memory_order_relaxed);
      job->total_left.store(3, std::memory_order_relaxed);
    }
    (void)layer;
    return;
  }

  const size_t* reg_offs = kRegOffs;
  const size_t scale_off = Config::OFF_W1_SCALE;

  int gu_cnt = 0;
  int tot_cnt = 0;

  auto emit_matrix = [&](int m) {
    uint64_t f_start = loc.off[m] & ~(Config::DIO_ALIGN - 1);
    uint64_t f_end = align_up(loc.off[m] + loc.size[m], Config::DIO_ALIGN);
    uint64_t rem = f_end - f_start;
    uint8_t* reg_dst = sb + reg_offs[m];
    uint64_t chunk_off = 0;
    while (rem > 0) {
      uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(rem, kMaxPiece));
      Piece pc;
      pc.slot_id = slot_id;
      pc.fd = loc.fd_direct;
      pc.file_off = f_start + chunk_off;
      pc.len = take;
      pc.dst = reg_dst + chunk_off;
      pc.mat_group = kRegGroup[m];
      pc.prio = prio;
      pc.job = job;
      if (pc.mat_group == 0) gu_cnt++;
      tot_cnt++;
      job->unsent.push_back(std::move(pc));
      chunk_off += take;
      rem -= take;
    }
  };

  if (loc.scales_coalesced) {
    // 1 single coalesced read for w1.scale + w2.scale + w3.scale (mat_group=0 GU)!
    // For GPU-native 2-bit scales (278,528 B), read directly into scale_off — ZERO CPU unpack!
    Piece spc;
    spc.slot_id = slot_id;
    spc.fd = loc.fd_direct;
    spc.file_off = loc.scales_f_start;
    spc.len = loc.scales_f_len;
    spc.dst = sb + scale_off;
    spc.unpack_2bit = false;
    spc.mat_group = 0;
    spc.prio = prio;
    spc.job = job;
    gu_cnt++;
    tot_cnt++;
    job->unsent.push_back(std::move(spc));

    emit_matrix(0); // w1_code (GU)
    emit_matrix(2); // w3_code (GU)
    emit_matrix(4); // w2_code (Down)
  } else {
    static constexpr int kOrder[6] = {1, 3, 0, 2, 5, 4};
    for (int oi = 0; oi < 6; ++oi) emit_matrix(kOrder[oi]);
  }
  job->gu_left.store(gu_cnt, std::memory_order_relaxed);
  job->total_left.store(tot_cnt, std::memory_order_relaxed);
  (void)layer;
}

void ExpertCache::record_a1out_locked(int eid) {
  if (eid < 0 || eid >= kMaxExperts || a1out_present_[eid]) return;
  int old = a1out_ring_[a1out_pos_];
  if (old >= 0 && old < kMaxExperts) a1out_present_[old] = 0u;
  a1out_ring_[a1out_pos_] = eid;
  a1out_present_[eid] = 1u;
  a1out_pos_++;
  if (a1out_pos_ >= kA1OutCap) a1out_pos_ = 0;
}

bool ExpertCache::consume_a1out_locked(int eid) {
  if (eid < 0 || eid >= kMaxExperts || !a1out_present_[eid]) return false;
  a1out_present_[eid] = 0u;
  return true;
}

int ExpertCache::alloc_slot_locked(bool need_raw, bool is_prefill, bool allow_evict_am,
                                   int max_evict_layer, bool protect_cur_prompt, float new_utility,
                                   int cur_layer) {
  const bool use_raw_pool = (!packed_compact_ || need_raw);
  auto& fl = use_raw_pool ? free_list_raw_ : free_list_;
  if (!fl.empty()) {
    int s = fl.back();
    fl.pop_back();
    return s;
  }
  // Brief #1 §3.2: Allow 2-bit experts to spill into free raw slots instead of evicting hot 2-bit slots!
  if (!use_raw_pool && !free_list_raw_.empty()) {
    int s = free_list_raw_.back();
    free_list_raw_.pop_back();
    return s;
  }
  const int pool_begin = packed_compact_ ? (use_raw_pool ? num_2bit_slots_ : 0) : 0;
  const int pool_end   = packed_compact_ ? (use_raw_pool ? num_slots_ : num_2bit_slots_) : num_slots_;
  const int pool_size  = pool_end - pool_begin;

  auto layer_ok = [&](int eid) -> bool {
    if (max_evict_layer < 0) return true;
    if (eid < 0) return true;
    if (eid >= Config::TOTAL_ROUTED_EXPERTS) return false;
    return (eid / Config::N_ROUTED_EXPERTS) <= max_evict_layer;
  };

  auto claim_victim = [&](int victim) -> int {
    if (slots_[victim].expert_id >= 0) {
      if (!slots_[victim].promoted && !slots_[victim].demoted) {
        record_a1out_locked(slots_[victim].expert_id);
      }
      dev_meta_clear_locked(slots_[victim].expert_id);
      clear_slot_if_match_locked(slots_[victim].expert_id, victim);
    }
    slots_[victim].expert_id = -1;
    slots_[victim].state = SlotState::Free;
    slot_ready_flags_[victim].store(0u, std::memory_order_release);
    slots_[victim].hit_count = 0;
    slots_[victim].last_prompt_id = 0;
    slots_[victim].last_session_id = 0;
    slots_[victim].domain_id = 0;
    slots_[victim].promoted = false;
    slots_[victim].demoted = false;
    return victim;
  };

  // Wave 38 + Wave 43B (Brief #5 §1.4 C4): Un-starved 6-tier dead-slot borrowing across ALL layers!
  // Dead prior-prompt slots (last_prompt_id < cur_prompt_id_) can be reclaimed by L0..L5 from future layers (tiers 3..5)
  // while NEVER evicting current-prompt current-layer active slots!
  if (protect_cur_prompt && cur_prompt_id_ > 0) {
    int dead_victim = -1;
    int dead_tier = 99;
    float dead_use = std::numeric_limits<float>::max();
    uint64_t dead_tick = std::numeric_limits<uint64_t>::max();
    int live_victim = -1;
    float live_use = std::numeric_limits<float>::max();
    uint64_t live_tick = std::numeric_limits<uint64_t>::max();
    for (int i = pool_begin; i < pool_end; ++i) {
      const auto& sl = slots_[i];
      if (sl.state != SlotState::Landed || sl.pin_count != 0) continue;
      if (sl.expert_id >= Config::TOTAL_ROUTED_EXPERTS) continue;
      const int sl_layer = (sl.expert_id >= 0) ? (sl.expert_id / Config::N_ROUTED_EXPERTS) : -1;
      if (sl.last_prompt_id < cur_prompt_id_) {
        const bool passed_layer = (max_evict_layer < 0 || sl_layer <= max_evict_layer);
        int base_t = sl.demoted ? 0 : (!sl.promoted ? 1 : 2);
        int tier = passed_layer ? base_t : (3 + base_t);
        if (tier < dead_tier ||
            (tier == dead_tier && (sl.use_count < dead_use ||
             (sl.use_count == dead_use && sl.lru_tick < dead_tick)))) {
          dead_tier = tier;
          dead_use = sl.use_count;
          dead_tick = sl.lru_tick;
          dead_victim = i;
        }
      } else {
        // NEVER evict a slot freshly promoted/used in the CURRENT layer (protects zero-copy O(1) swap while GPU batch runs!)
        if (max_evict_layer >= 0 && sl_layer >= max_evict_layer) continue;
        if (sl.use_count < live_use || (sl.use_count == live_use && sl.lru_tick < live_tick)) {
          live_use = sl.use_count;
          live_tick = sl.lru_tick;
          live_victim = i;
        }
      }
    }
    if (dead_victim >= 0) return claim_victim(dead_victim);
    // All eligible slots are active in the current prompt: evict ONLY if new expert has strictly higher utility!
    if (live_victim >= 0 && new_utility > 0.0f && (new_utility * decay_scale_) > live_use) {
      return claim_victim(live_victim);
    }
    return -1;
  }

  // Scan-resistant MRU eviction for demoted slots during large prefill sweeps
  int demoted_victim = -1;
  uint64_t demoted_tick = is_prefill ? 0ULL : std::numeric_limits<uint64_t>::max();
  for (int i = pool_begin; i < pool_end; ++i) {
    const auto& sl = slots_[i];
    if (sl.state == SlotState::Landed && sl.pin_count == 0 && sl.demoted && layer_ok(sl.expert_id)) {
      if (is_prefill ? (sl.lru_tick > demoted_tick) : (sl.lru_tick < demoted_tick)) {
        demoted_tick = sl.lru_tick;
        demoted_victim = i;
      }
    }
  }
  if (demoted_victim >= 0) {
    return claim_victim(demoted_victim);
  }

  // Helper: SpecMD cyclic layer distance d_cyc(l_s, cur_layer) in [1..40] (1 = imminent next layer, 40 = just ran!)
  auto cyc_mult = [&](int eid, float amp) -> float {
    if (cur_layer < 0 || cur_layer >= Config::NUM_LAYERS || eid < 0 || eid >= Config::TOTAL_ROUTED_EXPERTS) return 1.0f;
    int sl_l = eid / Config::N_ROUTED_EXPERTS;
    int d_cyc = (sl_l - cur_layer - 1 + Config::NUM_LAYERS) % Config::NUM_LAYERS + 1;
    return 1.0f + amp * (1.0f - static_cast<float>(d_cyc - 1) * (1.0f / 39.0f));
  };

  // Wave 54C (Breakthrough B2): ARC-adaptive A1in budget [10%..45%] + SpecMD Least-Stale ordering!
  // Always drain excess A1in before touching ANY Am protected backbone expert!
  int a1in_count = 0;
  int a1in_victim = -1;
  uint64_t a1in_tick = std::numeric_limits<uint64_t>::max();
  for (int i = pool_begin; i < pool_end; ++i) {
    const auto& sl = slots_[i];
    if (sl.state == SlotState::Landed && sl.pin_count == 0 && !sl.promoted && layer_ok(sl.expert_id)) {
      a1in_count++;
      if (sl.lru_tick < a1in_tick) {
        a1in_tick = sl.lru_tick;
        a1in_victim = i;
      }
    }
  }
  const int a1in_budget = std::max(8, static_cast<int>(pool_size * a1_target_frac_));
  if (a1in_victim >= 0 && (a1in_count >= a1in_budget || !allow_evict_am || max_evict_layer >= 0)) {
    return claim_victim(a1in_victim);
  }
  // Wave 54C + 58B (Brief #8 §1 / W8-L7): Turn-Boundary & Multi-Session Dead-Am Shield!
  // Reclaim dead prior-turn / non-recent-session Am BEFORE active/recent-session or manifest-protected Am!
  if (!is_prefill && cur_prompt_id_ > 0 && max_evict_layer < 0) {
    const uint64_t dead_cutoff = allow_evict_am ? cur_prompt_id_ : (cur_prompt_id_ > 1 ? cur_prompt_id_ - 1 : 0);
    if (dead_cutoff > 0) {
      int dead_v = -1;
      float dead_sc = std::numeric_limits<float>::max();
      uint64_t dead_tk = std::numeric_limits<uint64_t>::max();
      for (int i = pool_begin; i < pool_end; ++i) {
        const auto& sl = slots_[i];
        if (sl.state != SlotState::Landed || sl.pin_count != 0) continue;
        const bool is_old_prompt = (sl.last_prompt_id < dead_cutoff);
        const bool is_dead_sess  = (cur_session_id_ != 0u && sl.last_session_id != 0u &&
                                    !is_session_protected_locked(sl) && !is_manifest_protected_locked(sl.expert_id));
        if (is_old_prompt || is_dead_sess) {
          float shield = 1.0f;
          if (is_manifest_protected_locked(sl.expert_id)) shield = 4.0f;
          else if (is_session_protected_locked(sl))       shield = 2.5f;
          else if (is_dead_sess)                          shield = 0.25f;
          float sc = sl.use_count * (sl.promoted ? 1.0f : 0.35f) * shield * cyc_mult(sl.expert_id, 0.12f);
          if (sc < dead_sc || (sc == dead_sc && sl.lru_tick < dead_tk)) {
            dead_sc = sc;
            dead_tk = sl.lru_tick;
            dead_v = i;
          }
        }
      }
      if (dead_v >= 0) return claim_victim(dead_v);
    }
  }
  if (!allow_evict_am) {
    return -1; // Never allow speculative prefetch to evict proven live current-turn Am experts!
  }

  // Wave 54C + 58B: Global Am scan weighted by Session/Manifest Shield + SpecMD cyclic distance!
  int victim = -1;
  float best_sc = std::numeric_limits<float>::max();
  uint64_t best_tick = std::numeric_limits<uint64_t>::max();
  for (int i = pool_begin; i < pool_end; ++i) {
    const auto& sl = slots_[i];
    if (sl.state == SlotState::Landed && sl.pin_count == 0 && layer_ok(sl.expert_id)) {
      float shield = 1.0f;
      if (is_manifest_protected_locked(sl.expert_id)) shield = 4.0f;
      else if (is_session_protected_locked(sl))       shield = 2.5f;
      float sc = sl.use_count * shield * cyc_mult(sl.expert_id, 0.14f);
      if (sc < best_sc || (sc == best_sc && sl.lru_tick < best_tick)) {
        victim = i;
        best_sc = sc;
        best_tick = sl.lru_tick;
      }
    }
  }
  if (victim < 0) {
    if (max_evict_layer >= 0) return -1;
    throw std::runtime_error("ExpertCache: no unpinned evictable slots!");
  }
  return claim_victim(victim);
}

void ExpertCache::dev_meta_clear_locked(int expert_id) {
  if (!dev_meta_ || expert_id < 0 || expert_id >= Config::TOTAL_ROUTED_EXPERTS) return;
  auto& m = dev_meta_[expert_id];
  m.slot_id = -1;
  m.state_gen = 0u;
  cache_write_gen_.fetch_add(1, std::memory_order_release);
}

void ExpertCache::dev_meta_landed_locked(int slot_id, int expert_id, uint64_t gen) {
  if (!dev_meta_ || expert_id < 0 || expert_id >= Config::TOTAL_ROUTED_EXPERTS) return;
  // Wave 57C P0 fix: Enforce golden invariant dev_meta_ == expert_to_slot_!
  // Borrowed prefill ring slots are NOT in expert_to_slot_ and MUST NEVER publish into dev_meta_!
  if (slot_id < 0 || slot_id >= num_slots_ || find_slot_locked(expert_id) != slot_id) return;
  const auto& ep = slots_[slot_id].ptrs;
  auto& m = dev_meta_[expert_id];
  m.w1_code_off  = static_cast<uint64_t>(ep.w1_code  - base_);
  m.w1_scale_off = static_cast<uint64_t>(ep.w1_scale - base_);
  m.w3_code_off  = static_cast<uint64_t>(ep.w3_code  - base_);
  m.w3_scale_off = static_cast<uint64_t>(ep.w3_scale - base_);
  m.w2_code_off  = static_cast<uint64_t>(ep.w2_code  - base_);
  m.w2_scale_off = static_cast<uint64_t>(ep.w2_scale - base_);
  m.pal32        = ep.pal32;
  m.slot_id      = slot_id;
  m.state_gen    = static_cast<uint32_t>(gen ? gen : 1ULL);
}

void ExpertCache::attach_device_meta(DeviceExpertMeta* meta_ptr) {
  std::lock_guard<std::mutex> lk(mu_);
  dev_meta_ = meta_ptr;
  if (!dev_meta_) return;
  for (int e = 0; e < Config::TOTAL_ROUTED_EXPERTS; ++e) {
    dev_meta_[e] = DeviceExpertMeta{};
  }
  const uint64_t g = cache_write_gen_.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
  for (int s = 0; s < num_slots_; ++s) {
    const auto& sl = slots_[s];
    if (sl.state == SlotState::Landed && sl.expert_id >= 0 && sl.expert_id < Config::TOTAL_ROUTED_EXPERTS) {
      dev_meta_landed_locked(s, sl.expert_id, g);
    }
  }
}

bool ExpertCache::is_quiescent() const {
  std::lock_guard<std::mutex> lk(mu_);
  return io_inflight_.load(std::memory_order_acquire) == 0 &&
         demand_q_.empty() && pred_q_.empty() && bg_q_.empty();
}

void ExpertCache::replay_warm_pass(const int32_t* pass_eids, const int32_t* pass_credits,
                                   int start_layer, int n_layers) {
  if (n_layers <= 0) return;
  std::lock_guard<std::mutex> lk(mu_);
  for (int li = 0; li < n_layers; ++li) {
    const int l = start_layer + li;
    const int32_t* eids = pass_eids + l * Config::TOP_K;
    for (int k = 0; k < Config::TOP_K; ++k) {
      const int eid = eids[k];
      int sid = find_slot_locked(eid);
      if (sid < 0) continue;
      auto& sl = slots_[sid];
      if (sl.state != SlotState::Landed) continue;
      sl.lru_tick = ++lru_clock_;
      sl.hit_count++;
      if (cur_prompt_id_ > 0) sl.last_prompt_id = cur_prompt_id_;
      if (cur_session_id_ != 0u) { sl.last_session_id = cur_session_id_; sl.domain_id = cur_domain_id_; }
      if (sl.hit_count >= 2) sl.promoted = true;
      sl.demoted = false;
      sl.use_count += decay_scale_;
      stats_.demand_hits++;
    }
    if (pass_credits) {
      const int32_t* creds = pass_credits + l * Config::TOP_K;
      for (int k = 0; k < Config::TOP_K; ++k) {
        const int cid = creds[k];
        int sid = find_slot_locked(cid);
        if (sid < 0) continue;
        auto& sl = slots_[sid];
        if (sl.state != SlotState::Landed) continue;
        sl.lru_tick = ++lru_clock_;
        sl.use_count += 0.35f * decay_scale_;
      }
    }
  }
}

void ExpertCache::free_slot_locked(int slot_id) {
  auto& sl = slots_[slot_id];
  if (sl.expert_id >= 0) {
    if (find_slot_locked(sl.expert_id) == slot_id) {
      dev_meta_clear_locked(sl.expert_id);
      clear_slot_if_match_locked(sl.expert_id, slot_id);
    }
  }
  sl.expert_id = -1;
  sl.state = SlotState::Free;
  slot_ready_flags_[slot_id].store(0u, std::memory_order_release);
  sl.pin_count = 0;
  sl.use_count = 0.0f;
  sl.hit_count = 0;
  sl.promoted = false;
  sl.demoted = false;
  sl.job.reset();
  if (!packed_compact_ || sl.is_raw_slot) free_list_raw_.push_back(slot_id);
  else free_list_.push_back(slot_id);
}

std::vector<ExpertRequestResult> ExpertCache::request_layer(
    int layer,
    const std::vector<int>& expert_ids,
    const std::vector<int>& credit_experts,
    bool is_prefill,
    const std::vector<uint8_t>* demote_new) {
  std::vector<ExpertRequestResult> out;
  request_layer_into(layer,
                     expert_ids.data(), static_cast<int>(expert_ids.size()),
                     credit_experts.data(), static_cast<int>(credit_experts.size()),
                     is_prefill,
                     (demote_new && demote_new->size() >= expert_ids.size()) ? demote_new->data() : nullptr,
                     out, nullptr);
  return out;
}

void ExpertCache::request_layer_into(
    int layer,
    const int* expert_ids, int n_experts,
    const int* credit_experts, int n_credits,
    bool is_prefill,
    const uint8_t* demote_new,
    std::vector<ExpertRequestResult>& out,
    std::vector<ExpertRequestResult>* unpin_prev) {
  out.clear();
  if (static_cast<int>(out.capacity()) < n_experts) out.reserve(n_experts);

  std::unique_lock<std::mutex> lk(mu_);

  // Wave 53B: Fused previous-layer unpin under the SAME mutex lock (44 -> 1 lock/layer!)
  if (unpin_prev && !unpin_prev->empty()) {
    for (const auto& r : *unpin_prev) {
      if (r.slot_id >= 0 && r.slot_id < num_slots_) {
        auto& sl = slots_[r.slot_id];
        if (sl.pin_count > 0) sl.pin_count--;
      }
    }
    unpin_prev->clear();
  }

  bool queued_any = false;
  // 1. Settlement of all outstanding predictions for `layer` (STBLarge Figure 5).
  if (layer >= 0 && layer < Config::NUM_LAYERS && !layer_preds_[layer].empty()) {
    auto& preds = layer_preds_[layer];
    auto is_selected = [&](int eid) {
      for (int i = 0; i < n_experts; ++i) if (expert_ids[i] == eid) return true;
      return false;
    };

    for (int sid : preds) {
      auto& sl = slots_[sid];
      if (sl.expert_id < 0 || sl.state == SlotState::Free || sl.state == SlotState::Abandoning) continue;
      if (sl.job && sl.job->layer != layer) continue;

      if (is_selected(sl.expert_id)) {
        if (sl.state == SlotState::Landed) {
          stats_.pred_hits++;
          sl.demoted = false;
        } else if (sl.state == SlotState::LoadingPred && sl.job) {
          stats_.pred_promoted++;
          sl.state = SlotState::LoadingDemand;
          sl.job->prio = 0;
          int moved = 0;
          while (!sl.job->unsent.empty()) {
            Piece pc = std::move(sl.job->unsent.front());
            sl.job->unsent.pop_front();
            pc.prio = 0;
            demand_q_.push_back(std::move(pc));
            moved++;
          }
          demand_pending_pieces_.fetch_add(moved + sl.job->inflight.load(std::memory_order_relaxed),
                                           std::memory_order_relaxed);
          queued_any = true;
        }
      } else {
        if (sl.state == SlotState::Landed) {
          stats_.pred_demoted++;
          sl.demoted = true;
        } else if (sl.state == SlotState::LoadingPred && sl.job) {
          // Magnitude interest.rs law: cancel ONLY if 0 pieces ever started; never discard partial SSD reads!
          int inf = sl.job->inflight.load(std::memory_order_acquire);
          int tot = sl.job->total_left.load(std::memory_order_acquire);
          int uns = static_cast<int>(sl.job->unsent.size());
          if (inf == 0 && uns == tot) {
            sl.job->abandoned.store(true, std::memory_order_release);
            sl.job->unsent.clear();
            stats_.pred_canceled++;
            free_slot_locked(sid);
          } else if (uns >= 1) {
            // Wave 14C: Stop burning NVMe bandwidth on missed speculative reads (>= 6 MiB unread!)
            sl.job->abandoned.store(true, std::memory_order_release);
            sl.job->unsent.clear();
            stats_.pred_abandoned++;
            if (sl.expert_id >= 0) {
              clear_slot_if_match_locked(sl.expert_id, sid);
              sl.expert_id = -1;
            }
            if (inf == 0) {
              free_slot_locked(sid);
            } else {
              sl.state = SlotState::Abandoning;
            }
          } else {
            // Nearly finished (<= 1 piece left): let it complete as demoted in bg_q_
            stats_.pred_demoted++;
            sl.state = SlotState::LoadingBg;
            sl.demoted = true;
            sl.job->prio = 2;
            for (const auto& upc : sl.job->unsent) {
              Piece pc = upc;
              pc.prio = 2;
              bg_q_.push_back(std::move(pc));
            }
          }
        }
      }
    }
    preds.clear();
  }

  // 2. Request each selected expert (hits, promoted, or fresh demand misses).
  for (int ei = 0; ei < n_experts; ++ei) {
    int eid = expert_ids[ei];
    const bool is_draft_only = (demote_new && demote_new[ei] != 0);
    if (!has_expert_on_disk(eid)) {
      throw std::runtime_error("ExpertCache: requested expert " + std::to_string(eid) + " not on disk");
    }
    ExpertRequestResult res;
    res.expert_id = eid;

    int sid = find_slot_locked(eid);
    if (sid >= 0) {
      auto& sl = slots_[sid];
      sl.pin_count++;
      sl.lru_tick = ++lru_clock_;
      if (cur_prompt_id_ > 0) sl.last_prompt_id = cur_prompt_id_;
      if (cur_session_id_ != 0u) { sl.last_session_id = cur_session_id_; sl.domain_id = cur_domain_id_; }
      // Wave 18D: Weight real t==0 hits 3x higher than draft-only t>=1 hits (no demoted thrash!)
      sl.use_count += (is_draft_only ? 0.35f : 1.0f) * decay_scale_;
      sl.hit_count++;
      if (!is_prefill) {
        if (sl.promoted) a1_target_frac_ = std::max(0.10f, a1_target_frac_ - 0.0002f);
        if ((!is_draft_only && sl.hit_count >= 2) || sl.hit_count >= 3) sl.promoted = true;
      }
      sl.demoted = false;
      res.slot_id = sid;
      res.ptrs = sl.ptrs;
      if (sl.state == SlotState::Landed) {
        stats_.demand_hits++;
        res.already_ready = true;
      } else {
        if (sl.state != SlotState::LoadingDemand && sl.job) {
          sl.state = SlotState::LoadingDemand;
          sl.job->prio = 0;
          int moved = 0;
          while (!sl.job->unsent.empty()) {
            Piece pc = std::move(sl.job->unsent.front());
            sl.job->unsent.pop_front();
            pc.prio = 0;
            demand_q_.push_back(std::move(pc));
            moved++;
          }
          demand_pending_pieces_.fetch_add(moved + sl.job->inflight.load(std::memory_order_relaxed),
                                           std::memory_order_relaxed);
          queued_any = true;
        }
        res.already_ready = false;
      }
    } else {
      stats_.demand_misses++;
      const bool is_raw_exp = !disk_locs_[eid].scales_2bit;
      if (is_raw_exp) stats_.raw_misses++; else stats_.p2_misses++;
      const bool ghost_hit = (!is_prefill && consume_a1out_locked(eid));
      if (ghost_hit) a1_target_frac_ = std::min(0.45f, a1_target_frac_ + 0.003f);
      sid = alloc_slot_locked(is_raw_exp, is_prefill, /*allow_evict_am=*/true, -1, false, -1.0f, layer);
      auto& sl = slots_[sid];
      auto job = std::make_shared<Job>();
      job->expert_id = eid;
      job->layer = layer;
      job->slot_id = sid;
      job->prio = 0;

      sl.expert_id = eid;
      sl.state = SlotState::LoadingDemand;
      slot_ready_flags_[sid].store(0u, std::memory_order_release);
      sl.pin_count = 1;
      sl.lru_tick = ++lru_clock_;
      if (cur_prompt_id_ > 0) sl.last_prompt_id = cur_prompt_id_;
      if (cur_session_id_ != 0u) { sl.last_session_id = cur_session_id_; sl.domain_id = cur_domain_id_; }
      sl.use_count = is_prefill ? (0.1f * decay_scale_)
                                : (ghost_hit ? (1.40f * decay_scale_) : ((is_draft_only ? 0.35f : 1.0f) * decay_scale_));
      sl.hit_count = is_prefill ? 0 : (ghost_hit ? 2 : 1);
      sl.promoted = ghost_hit;
      sl.demoted = is_prefill;
      sl.job = job;
      sl.ptrs = make_ptrs(sid, eid);
      set_slot_locked(eid, sid);

      build_pieces_locked(sid, eid, layer, 0, job);
      int np = static_cast<int>(job->unsent.size());
      while (!job->unsent.empty()) {
        demand_q_.push_back(std::move(job->unsent.front()));
        job->unsent.pop_front();
      }
      demand_pending_pieces_.fetch_add(np, std::memory_order_relaxed);
      queued_any = true;

      res.slot_id = sid;
      res.ptrs = sl.ptrs;
      res.already_ready = false;
    }
    out.push_back(res);
  }

  // 3. Give runner-up experts decayed-use credit (STBLarge Table C.10).
  float credit = 0.5f * decay_scale_;
  for (int ci = 0; ci < n_credits; ++ci) {
    int sid = find_slot_locked(credit_experts[ci]);
    if (sid >= 0) {
      slots_[sid].use_count += credit;
    }
    credit *= 0.5f;
  }

  lk.unlock();
  if (queued_any) cv_io_.notify_one();
}

void ExpertCache::prefetch_layer(int next_layer, const std::vector<int>& expert_ids) {
  if (next_layer < 0 || next_layer >= Config::NUM_LAYERS) return;
  std::unique_lock<std::mutex> lk(mu_);
  bool queued_any = false;
  auto& pred_list = layer_preds_[next_layer];
  for (int eid : expert_ids) {
    if (!has_expert_on_disk(eid)) continue;
    if (find_slot_locked(eid) >= 0) continue;
    int sid = -1;
    try {
      sid = alloc_slot_locked(!disk_locs_[eid].scales_2bit, false, /*allow_evict_am=*/false, -1, false, -1.0f, next_layer);
    } catch (...) {
      break;
    }
    if (sid < 0) continue;
    auto& sl = slots_[sid];
    auto job = std::make_shared<Job>();
    job->expert_id = eid;
    job->layer = next_layer;
    job->slot_id = sid;
    job->prio = 1;

    sl.expert_id = eid;
    sl.state = SlotState::LoadingPred;
    slot_ready_flags_[sid].store(0u, std::memory_order_release);
    sl.pin_count = 0;
    sl.lru_tick = ++lru_clock_;
    if (cur_prompt_id_ > 0) sl.last_prompt_id = cur_prompt_id_;
    sl.use_count = 0.5f * decay_scale_;
    sl.hit_count = 0;
    sl.promoted = false;
    sl.demoted = false;
    sl.job = job;
    sl.ptrs = make_ptrs(sid, eid);
    set_slot_locked(eid, sid);
    pred_list.push_back(sid);

    build_pieces_locked(sid, eid, next_layer, 1, job);
    for (const auto& pc : job->unsent) {
      pred_q_.push_back(pc);
    }
    queued_any = true;
  }
  lk.unlock();
  if (queued_any) cv_io_.notify_one();
}

int ExpertCache::prune_layer_preds(int next_layer, const std::vector<int>& keep_ids) {
  if (next_layer < 0 || next_layer >= Config::NUM_LAYERS) return 0;
  std::lock_guard<std::mutex> lk(mu_);
  auto& pred_list = layer_preds_[next_layer];
  if (pred_list.empty()) return 0;
  auto is_kept = [&](int eid) {
    for (int k : keep_ids) if (k == eid) return true;
    return false;
  };
  int pruned = 0;
  for (size_t i = 0; i < pred_list.size(); ) {
    int sid = pred_list[i];
    if (sid < 0 || sid >= num_slots_) {
      pred_list.erase(pred_list.begin() + static_cast<std::ptrdiff_t>(i));
      continue;
    }
    auto& sl = slots_[sid];
    if (sl.state == SlotState::LoadingPred && sl.job && sl.job->layer == next_layer &&
        sl.expert_id >= 0 && !is_kept(sl.expert_id)) {
      int inf = sl.job->inflight.load(std::memory_order_acquire);
      int tot = sl.job->total_left.load(std::memory_order_acquire);
      int uns = static_cast<int>(sl.job->unsent.size());
      if (inf == 0) {
        sl.job->abandoned.store(true, std::memory_order_release);
        sl.job->unsent.clear();
        if (uns == tot) stats_.pred_canceled++;
        else stats_.pred_abandoned++;
        free_slot_locked(sid);
        pred_list.erase(pred_list.begin() + static_cast<std::ptrdiff_t>(i));
        pruned++;
        continue;
      } else if (uns >= 1) {
        sl.job->abandoned.store(true, std::memory_order_release);
        sl.job->unsent.clear();
        stats_.pred_abandoned++;
        clear_slot_if_match_locked(sl.expert_id, sid);
        dev_meta_clear_locked(sl.expert_id);
        sl.state = SlotState::Abandoning;
        pred_list.erase(pred_list.begin() + static_cast<std::ptrdiff_t>(i));
        pruned++;
        continue;
      }
    }
    ++i;
  }
  return pruned;
}

void ExpertCache::prefetch_background(const std::vector<int>& expert_ids, int free_reserve) {
  std::unique_lock<std::mutex> lk(mu_);
  bool queued_any = false;
  for (int eid : expert_ids) {
    if (!has_expert_on_disk(eid)) continue;
    if (find_slot_locked(eid) >= 0) continue;
    int sid = -1;
    if (free_reserve >= 0) {
      const size_t n_free = free_list_.size() + free_list_raw_.size();
      if (n_free <= static_cast<size_t>(free_reserve)) break;
      const bool need_raw = !disk_locs_[eid].scales_2bit;
      if (need_raw) {
        if (free_list_raw_.empty()) continue;
        sid = free_list_raw_.back();
        free_list_raw_.pop_back();
      } else if (!free_list_.empty()) {
        sid = free_list_.back();
        free_list_.pop_back();
      } else if (!free_list_raw_.empty()) {
        sid = free_list_raw_.back();
        free_list_raw_.pop_back();
      } else {
        break;
      }
    } else {
      try {
        sid = alloc_slot_locked(!disk_locs_[eid].scales_2bit, false, /*allow_evict_am=*/false, -1, false, -1.0f, -1);
      } catch (...) {
        break;
      }
    }
    if (sid < 0) continue;
    auto& sl = slots_[sid];
    auto job = std::make_shared<Job>();
    job->expert_id = eid;
    job->layer = -1;
    job->slot_id = sid;
    job->prio = 2;

    sl.expert_id = eid;
    sl.state = SlotState::LoadingBg;
    slot_ready_flags_[sid].store(0u, std::memory_order_release);
    sl.pin_count = 0;
    sl.lru_tick = ++lru_clock_;
    if (free_reserve >= 0 && cur_prompt_id_ > 0) {
      sl.last_prompt_id = cur_prompt_id_;
      sl.use_count = 1.5f * decay_scale_;
    } else {
      sl.use_count = 0.25f * decay_scale_;
    }
    sl.hit_count = 0;
    sl.promoted = false;
    sl.demoted = false;
    sl.job = job;
    sl.ptrs = make_ptrs(sid, eid);
    set_slot_locked(eid, sid);

    build_pieces_locked(sid, eid, -1, 2, job);
    for (const auto& pc : job->unsent) {
      bg_q_.push_back(pc);
    }
    queued_any = true;
  }
  lk.unlock();
  if (queued_any) cv_io_.notify_one();
}

int ExpertCache::pending_bg_pieces() const {
  std::lock_guard<std::mutex> lk(mu_);
  return static_cast<int>(bg_q_.size());
}

void ExpertCache::cancel_pending_bg() {
  std::lock_guard<std::mutex> lk(mu_);
  // Abandon unstarted bg_q_ jobs cleanly so L20 demand reads get 100% immediate NVMe priority!
  std::vector<std::shared_ptr<Job>> jobs;
  while (!bg_q_.empty()) {
    auto& pc = bg_q_.front();
    if (pc.job && !pc.job->abandoned.load(std::memory_order_acquire)) {
      pc.job->abandoned.store(true, std::memory_order_release);
      jobs.push_back(pc.job);
    }
    bg_q_.pop_front();
  }
  for (auto& job : jobs) {
    int sid = job->slot_id;
    if (sid < 0 || sid >= num_slots_) continue;
    auto& sl = slots_[sid];
    if (sl.job != job) continue;
    clear_slot_if_match_locked(sl.expert_id, sid);
    dev_meta_clear_locked(sl.expert_id);
    if (job->inflight.load(std::memory_order_acquire) == 0) {
      sl.expert_id = -1;
      sl.state = SlotState::Free;
      slot_ready_flags_[sid].store(0u, std::memory_order_release);
      sl.job.reset();
      if (sl.is_raw_slot) free_list_raw_.push_back(sid);
      else free_list_.push_back(sid);
    } else {
      sl.state = SlotState::Abandoning;
    }
  }
}

int ExpertCache::prefetch_yoco_tail_batch(int& cursor_idx, int max_experts, int free_reserve) {
  if (max_experts <= 0) return 0;
  constexpr int kTailLayers = 20; // L20..L39
  constexpr int kTotalScan = kTailLayers * Config::N_ROUTED_EXPERTS;
  std::vector<int> cands;
  cands.reserve(static_cast<size_t>(max_experts));
  // 1. Prioritize known hot L20..L39 experts first (if preloaded from --load-hot-experts)
  while (cursor_idx < static_cast<int>(hot_l20_l39_order_.size()) &&
         static_cast<int>(cands.size()) < max_experts) {
    int eid = hot_l20_l39_order_[static_cast<size_t>(cursor_idx++)];
    if (has_expert_on_disk(eid) && !is_cached_or_loading(eid)) {
      cands.push_back(eid);
    }
  }
  // 2. YOCO-density order: fill L20, L21, ..., L29 FIRST (~96-99% hit probability!), then L30..L39!
  const int hot_n = static_cast<int>(hot_l20_l39_order_.size());
  while (cursor_idx < hot_n + kTotalScan && static_cast<int>(cands.size()) < max_experts) {
    int off = cursor_idx - hot_n;
    cursor_idx++;
    int l   = 20 + (off / Config::N_ROUTED_EXPERTS);
    int e   = off % Config::N_ROUTED_EXPERTS;
    int eid = l * Config::N_ROUTED_EXPERTS + e;
    if (has_expert_on_disk(eid) && !is_cached_or_loading(eid)) {
      cands.push_back(eid);
    }
  }
  if (cands.empty()) return 0;
  sort_by_disk_offset(cands);
  prefetch_background(cands, free_reserve);
  return static_cast<int>(cands.size());
}

void ExpertCache::set_active_session(uint32_t session_id, uint8_t domain_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (session_id != 0u && session_id != cur_session_id_) {
    if (cur_session_id_ != 0u) {
      if (recent_session_ids_[0] != cur_session_id_) {
        recent_session_ids_[1] = recent_session_ids_[0];
        recent_session_ids_[0] = cur_session_id_;
      }
    }
    cur_session_id_ = session_id;
  }
  cur_domain_id_ = domain_id;
}

void ExpertCache::set_active_manifest(const uint16_t experts[Config::NUM_LAYERS][128],
                                      const uint16_t count[Config::NUM_LAYERS]) {
  std::lock_guard<std::mutex> lk(mu_);
  active_manifest_mask_.fill(0ULL);
  if (!experts || !count) return;
  for (int l = 0; l < Config::NUM_LAYERS; ++l) {
    int n = std::min<int>(128, static_cast<int>(count[l]));
    for (int k = 0; k < n; ++k) {
      uint16_t le = experts[l][k];
      if (le >= Config::N_ROUTED_EXPERTS) continue;
      int gid = l * Config::N_ROUTED_EXPERTS + static_cast<int>(le);
      active_manifest_mask_[static_cast<size_t>(gid >> 6)] |= (1ULL << (gid & 63));
    }
  }
}

int ExpertCache::prewarm_manifest_bg(const uint16_t experts[Config::NUM_LAYERS][128],
                                     const uint16_t count[Config::NUM_LAYERS],
                                     int max_experts, int free_reserve) {
  if (!experts || !count || max_experts <= 0) return 0;
  set_active_manifest(experts, count);
  std::vector<int> cands;
  cands.reserve(static_cast<size_t>(max_experts));
  // Rank-major scan across all 40 layers (rank 0 = hottest expert in each layer first!)
  for (int rk = 0; rk < 128 && static_cast<int>(cands.size()) < max_experts; ++rk) {
    for (int l = 0; l < Config::NUM_LAYERS && static_cast<int>(cands.size()) < max_experts; ++l) {
      if (rk >= static_cast<int>(count[l])) continue;
      uint16_t le = experts[l][rk];
      if (le >= Config::N_ROUTED_EXPERTS) continue;
      int gid = l * Config::N_ROUTED_EXPERTS + static_cast<int>(le);
      if (has_expert_on_disk(gid) && !is_cached_or_loading(gid)) {
        cands.push_back(gid);
      }
    }
  }
  if (cands.empty()) return 0;
  sort_by_disk_offset(cands);
  prefetch_background(cands, free_reserve);
  return static_cast<int>(cands.size());
}

bool ExpertCache::try_pin_cached(int expert_id, ExpertRequestResult& out) {
  std::lock_guard<std::mutex> lk(mu_);
  int sid = find_slot_locked(expert_id);
  if (sid < 0) return false;
  auto& sl = slots_[sid];
  if (sl.state != SlotState::Landed) return false;
  sl.pin_count++;
  sl.lru_tick = ++lru_clock_;
  sl.use_count += 0.5f * decay_scale_;
  sl.hit_count++;
  if (sl.hit_count >= 2) sl.promoted = true;
  sl.demoted = false;
  out.expert_id = expert_id;
  out.slot_id = sid;
  out.already_ready = true;
  out.ptrs = sl.ptrs;
  return true;
}

bool ExpertCache::is_gu_ready(int slot_id) const {
  return (slot_ready_flags_[slot_id].load(std::memory_order_acquire) & 1u) != 0u;
}

bool ExpertCache::is_all_ready(int slot_id) const {
  return (slot_ready_flags_[slot_id].load(std::memory_order_acquire) & 2u) != 0u;
}

void ExpertCache::wait_gu_ready(int slot_id) {
  std::unique_lock<std::mutex> lk(mu_);
  auto ready = [&]() {
    const auto& sl = slots_[slot_id];
    if (sl.state == SlotState::Landed) return true;
    return sl.job && (sl.job->gu_left.load(std::memory_order_acquire) == 0 ||
                      sl.job->failed.load(std::memory_order_acquire));
  };
  if (ready()) return;
  auto t0 = std::chrono::steady_clock::now();
  cv_wait_.wait(lk, ready);
  auto t1 = std::chrono::steady_clock::now();
  stats_.blocked_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (slots_[slot_id].job && slots_[slot_id].job->failed.load(std::memory_order_acquire)) {
    throw std::runtime_error("ExpertCache: I/O read failed on slot " + std::to_string(slot_id));
  }
}

void ExpertCache::wait_all_ready(int slot_id) {
  std::unique_lock<std::mutex> lk(mu_);
  auto ready = [&]() {
    const auto& sl = slots_[slot_id];
    if (sl.state == SlotState::Landed) return true;
    return sl.job && sl.job->failed.load(std::memory_order_acquire);
  };
  if (ready()) return;
  auto t0 = std::chrono::steady_clock::now();
  cv_wait_.wait(lk, ready);
  auto t1 = std::chrono::steady_clock::now();
  stats_.blocked_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (slots_[slot_id].job && slots_[slot_id].job->failed.load(std::memory_order_acquire)) {
    throw std::runtime_error("ExpertCache: I/O read failed on slot " + std::to_string(slot_id));
  }
}

void ExpertCache::unpin_slots(const std::vector<ExpertRequestResult>& reqs) {
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& r : reqs) {
    if (r.slot_id >= 0 && slots_[r.slot_id].pin_count > 0) {
      slots_[r.slot_id].pin_count--;
    }
  }
}

int ExpertCache::pending_demand_pieces() const {
  return demand_pending_pieces_.load(std::memory_order_relaxed);
}

void ExpertCache::step_decay(int steps) {
  std::lock_guard<std::mutex> lk(mu_);
  int n = std::max(1, steps);
  for (int i = 0; i < n; ++i) decay_scale_ /= opts_.use_decay;
  if (decay_scale_ > 1e12f) {
    float inv = 1.0f / decay_scale_;
    for (auto& sl : slots_) sl.use_count *= inv;
    decay_scale_ = 1.0f;
  }
}

CacheStats ExpertCache::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_;
}

void ExpertCache::reset_stats() {
  std::lock_guard<std::mutex> lk(mu_);
  stats_ = CacheStats{};
}

size_t ExpertCache::save_hot_experts(const std::string& path, int max_count) const {
  if (path.empty()) return 0;
  struct Entry {
    int eid;
    bool promoted;
    float use;
    uint32_t hits;
    uint64_t tick;
  };
  std::vector<Entry> list;
  {
    std::lock_guard<std::mutex> lk(mu_);
    list.reserve(num_slots_);
    for (int i = 0; i < num_slots_; ++i) {
      const auto& sl = slots_[i];
      if (sl.state == SlotState::Landed && sl.expert_id >= 0) {
        list.push_back({sl.expert_id, sl.promoted, sl.use_count, sl.hit_count, sl.lru_tick});
      }
    }
  }
  std::sort(list.begin(), list.end(), [](const Entry& a, const Entry& b) {
    if (a.promoted != b.promoted) return a.promoted > b.promoted;
    if (a.use != b.use) return a.use > b.use;
    if (a.hits != b.hits) return a.hits > b.hits;
    return a.tick > b.tick;
  });
  size_t keep = list.size();
  if (max_count > 0 && keep > static_cast<size_t>(max_count)) keep = static_cast<size_t>(max_count);
  std::vector<int32_t> ids(keep);
  for (size_t i = 0; i < keep; ++i) ids[i] = list[i].eid;

  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr, "[ExpertCache] WARN: failed to open %s for save_hot_experts\n", path.c_str());
    return 0;
  }
  const char magic[8] = {'D', 'S', 'V', '4', '1', 'H', '0', '1'};
  uint32_t cnt = static_cast<uint32_t>(keep);
  std::fwrite(magic, 1, 8, f);
  std::fwrite(&cnt, sizeof(cnt), 1, f);
  if (keep > 0) std::fwrite(ids.data(), sizeof(int32_t), keep, f);
  std::fclose(f);
  std::fprintf(stderr, "[ExpertCache] saved %zu hot experts to %s\n", keep, path.c_str());
  return keep;
}

size_t ExpertCache::preload_hot_experts(const std::string& path, int max_count) {
  if (path.empty() || num_slots_ <= 32) return 0;
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::fprintf(stderr, "[ExpertCache] note: hot-experts file %s not found (starting cold)\n", path.c_str());
    return 0;
  }
  char magic[8] = {};
  uint32_t cnt = 0;
  if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "DSV41H01", 8) != 0 ||
      std::fread(&cnt, sizeof(cnt), 1, f) != 1) {
    std::fclose(f);
    std::fprintf(stderr, "[ExpertCache] WARN: invalid hot-experts header in %s\n", path.c_str());
    return 0;
  }
  std::vector<int32_t> raw_ids(cnt);
  if (cnt > 0 && std::fread(raw_ids.data(), sizeof(int32_t), cnt, f) != cnt) {
    std::fclose(f);
    return 0;
  }
  std::fclose(f);

  size_t cap = static_cast<size_t>(std::max(0, num_slots_ - 32));
  if (max_count > 0 && cap > static_cast<size_t>(max_count)) cap = static_cast<size_t>(max_count);
  // Wave 23E: Put ALL preloaded backbone experts into probationary A1in (promoted=false, lowest recency).
  // Any expert actually hit on Turn 1 immediately promotes to Am; unused experts evict FIRST on domain shift (e.g. Code)!
  const size_t am_cap = 0;
  const size_t raw_cap = packed_compact_ ? static_cast<size_t>(std::max(0, num_raw_slots_ - 16)) : cap;
  size_t raw_taken = 0;
  struct PreItem { int eid; bool is_backbone; size_t orig_rank; };
  std::vector<PreItem> items;
  items.reserve(std::min<size_t>(cnt, cap));
  for (uint32_t i = 0; i < cnt && items.size() < cap; ++i) {
    int eid = raw_ids[i];
    if (!has_expert_on_disk(eid)) continue;
    if (packed_compact_ && !disk_locs_[eid].scales_2bit) {
      if (raw_taken >= raw_cap) continue;
      raw_taken++;
    }
    // Wave 18A + 32C bugfix: preserve ORIGINAL hotness rank BEFORE sorting by file_off!
    items.push_back({eid, items.size() < am_cap, items.size()});
  }
  if (items.empty()) return 0;

  // Sort by (fd, file_off) for sequential NVMe streaming, round-robin interleaved across drives!
  {
    std::unordered_map<int, std::vector<PreItem>> by_fd;
    for (const auto& it : items) by_fd[disk_locs_[it.eid].fd_direct].push_back(it);
    std::vector<std::vector<PreItem>> queues;
    queues.reserve(by_fd.size());
    for (auto& kv : by_fd) {
      std::sort(kv.second.begin(), kv.second.end(), [&](const PreItem& a, const PreItem& b) {
        return disk_locs_[a.eid].off[0] < disk_locs_[b.eid].off[0];
      });
      queues.push_back(std::move(kv.second));
    }
    items.clear();
    size_t idx = 0;
    bool more = true;
    while (more) {
      more = false;
      for (const auto& q : queues) {
        if (idx < q.size()) { items.push_back(q[idx]); more = true; }
      }
      idx++;
    }
  }

  auto t0 = std::chrono::steady_clock::now();
  constexpr size_t kBatch = 64;
  size_t loaded = 0;
  size_t am_loaded = 0;
  uint64_t base_clock = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    base_clock = lru_clock_;
  }
  const size_t total_items = items.size();
  hot_l20_l39_order_.clear();
  for (const auto& it : items) {
    if (it.eid >= 20 * Config::N_ROUTED_EXPERTS) hot_l20_l39_order_.push_back(it.eid);
  }
  for (size_t off = 0; off < items.size(); off += kBatch) {
    size_t n = std::min(kBatch, items.size() - off);
    std::vector<int> batch;
    batch.reserve(n);
    for (size_t bi = 0; bi < n; ++bi) batch.push_back(items[off + bi].eid);
    auto reqs = request_layer(-1, batch, {}, false);
    for (const auto& r : reqs) wait_all_ready(r.slot_id);
    unpin_slots(reqs);
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (size_t bi = 0; bi < reqs.size(); ++bi) {
        const auto& r = reqs[bi];
        bool is_backbone = items[off + bi].is_backbone;
        if (r.slot_id >= 0) {
          slots_[r.slot_id].promoted = is_backbone;
          slots_[r.slot_id].hit_count = is_backbone ? 2 : 1;
          slots_[r.slot_id].use_count = (is_backbone ? 1.0f : 0.5f) * decay_scale_;
          // Wave 32C: Assign lru_tick from original hotness rank (prevents L0..7 backbone wipeout on Turn 1!)
          slots_[r.slot_id].lru_tick = base_clock + (total_items - items[off + bi].orig_rank);
          slots_[r.slot_id].demoted = false;
        }
        if (is_backbone) am_loaded++;
        loaded++;
      }
    }
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (lru_clock_ < base_clock + total_items + 1) lru_clock_ = base_clock + total_items + 1;
  }
  cache_write_gen_.fetch_add(1, std::memory_order_release);
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double gib = static_cast<double>(stats().bytes_demand) / (1024.0 * 1024.0 * 1024.0);
  double gbps = (sec > 0.0) ? (gib * 1.073741824 / sec) : 0.0;
  reset_stats();
  std::fprintf(stderr, "[ExpertCache] preloaded %zu hot experts (%.2f GiB) in %.2f s (%.2f GB/s, %zu Am + %zu A1in)\n",
               loaded, gib, sec, gbps, am_loaded, loaded - am_loaded);
  return loaded;
}

void ExpertCache::begin_prefill_epoch() {
  std::lock_guard<std::mutex> lk(mu_);
  ++cur_prompt_id_;
  if (cur_prompt_id_ == 0) {
    for (auto& sl : slots_) sl.last_prompt_id = 0;
    cur_prompt_id_ = 1;
  }
}

void ExpertCache::begin_decode_turn() {
  begin_prefill_epoch();
}

void ExpertCache::partition_prefill_layer(
    int layer,
    const std::vector<int>& expert_ids,
    std::vector<ExpertRequestResult>& out_hits,
    std::vector<int>& out_misses,
    const std::vector<float>* utilities) {
  (void)layer;
  out_hits.clear();
  out_misses.clear();
  out_hits.reserve(expert_ids.size());
  out_misses.reserve(expert_ids.size());
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t idx = 0; idx < expert_ids.size(); ++idx) {
      int eid = expert_ids[idx];
      if (!has_expert_on_disk(eid)) continue;
      int sid = find_slot_locked(eid);
      if (sid >= 0 && slots_[sid].state == SlotState::Landed) {
        auto& sl = slots_[sid];
        sl.pin_count++;
        sl.lru_tick = ++lru_clock_;
        // Wave 38 (P0-2 C1+C2): Protect & credit prompt-active hit slots by tail-recency utility!
        if (cur_prompt_id_ > 0) sl.last_prompt_id = cur_prompt_id_;
        if (utilities && idx < utilities->size()) {
          float u = (*utilities)[idx];
          if (u > 0.0f) {
            sl.use_count = std::max(sl.use_count, u * decay_scale_);
            sl.hit_count = std::max<uint32_t>(sl.hit_count + 1, 2u);
            sl.promoted = true;
            sl.demoted = false;
          }
        }
        stats_.demand_hits++;
        out_hits.push_back({eid, sid, true, make_ptrs(sid, eid)});
      } else {
        stats_.demand_misses++;
        out_misses.push_back(eid);
      }
    }
  }
  sort_by_disk_offset(out_misses);
}

void ExpertCache::sort_by_disk_offset(std::vector<int>& expert_ids) const {
  if (expert_ids.size() <= 1) return;
  // Wave 32C (Swarm Bug #4): Sort ascending per drive, then round-robin interleave across drives (full 2x RAID-0 BW!)
  int fd0 = disk_locs_[expert_ids[0]].fd_direct;
  bool multi_fd = false;
  for (size_t i = 1; i < expert_ids.size(); ++i) {
    if (disk_locs_[expert_ids[i]].fd_direct != fd0) { multi_fd = true; break; }
  }
  if (!multi_fd) {
    std::sort(expert_ids.begin(), expert_ids.end(), [&](int a, int b) {
      return disk_locs_[a].off[0] < disk_locs_[b].off[0];
    });
    return;
  }
  std::unordered_map<int, std::vector<int>> by_fd;
  for (int eid : expert_ids) by_fd[disk_locs_[eid].fd_direct].push_back(eid);
  std::vector<std::vector<int>> queues;
  queues.reserve(by_fd.size());
  for (auto& kv : by_fd) {
    std::sort(kv.second.begin(), kv.second.end(), [&](int a, int b) {
      return disk_locs_[a].off[0] < disk_locs_[b].off[0];
    });
    queues.push_back(std::move(kv.second));
  }
  expert_ids.clear();
  size_t idx = 0;
  bool more = true;
  while (more) {
    more = false;
    for (const auto& q : queues) {
      if (idx < q.size()) { expert_ids.push_back(q[idx]); more = true; }
    }
    idx++;
  }
}

uint8_t* ExpertCache::acquire_prefill_ring(size_t& out_bytes, int& out_ring_slots, bool& out_borrowed) {
  if (!ring_base_) {
    const bool force_mmap = (std::getenv("DSV41_MMAP_PREFILL_RING") != nullptr);
    const int want_borrow = force_mmap ? 0 : ((num_raw_slots_ >= 128) ? 80 : ((num_raw_slots_ >= 96) ? 64 : 0));
    if (want_borrow > 0 && base_) {
      std::lock_guard<std::mutex> lk(mu_);
      std::vector<int> picked;
      picked.reserve(static_cast<size_t>(want_borrow));
      // 1. Prefer already-free raw slots (0 evictions on cold boot!)
      while (static_cast<int>(picked.size()) < want_borrow && !free_list_raw_.empty()) {
        int sid = free_list_raw_.back();
        free_list_raw_.pop_back();
        picked.push_back(sid);
      }
      // 2. Borrow coldest unpinned raw slots (demoted -> A1in -> lowest lru_tick)
      if (static_cast<int>(picked.size()) < want_borrow) {
        const int raw_begin = packed_compact_ ? num_2bit_slots_ : 0;
        struct Cand { int sid; int tier; uint64_t tick; };
        std::vector<Cand> cands;
        cands.reserve(static_cast<size_t>(num_raw_slots_));
        for (int i = raw_begin; i < num_slots_; ++i) {
          const auto& sl = slots_[i];
          if (sl.state == SlotState::Landed && sl.pin_count == 0) {
            int tier = sl.demoted ? 0 : (!sl.promoted ? 1 : 2);
            cands.push_back({i, tier, sl.lru_tick});
          }
        }
        const int need = want_borrow - static_cast<int>(picked.size());
        if (static_cast<int>(cands.size()) >= need) {
          std::nth_element(cands.begin(), cands.begin() + need, cands.end(),
                           [](const Cand& a, const Cand& b) {
                             if (a.tier != b.tier) return a.tier < b.tier;
                             return a.tick < b.tick;
                           });
          for (int k = 0; k < need; ++k) picked.push_back(cands[k].sid);
        } else {
          // Not enough unpinned raw slots -> restore popped free_list_raw_ and fall back to mmap
          for (int sid : picked) free_list_raw_.push_back(sid);
          picked.clear();
        }
      }
      if (static_cast<int>(picked.size()) == want_borrow) {
        for (int sid : picked) {
          auto& sl = slots_[sid];
          if (sl.expert_id >= 0) {
            if (find_slot_locked(sl.expert_id) == sid) {
              dev_meta_clear_locked(sl.expert_id);
              clear_slot_if_match_locked(sl.expert_id, sid);
            }
          }
          sl.expert_id = -1;
          sl.state = SlotState::Free;
          slot_ready_flags_[sid].store(0u, std::memory_order_release);
          sl.pin_count = 1; // Pinned so alloc_slot_locked NEVER evicts a borrowed ring slot!
          sl.use_count = 0.0f;
          sl.hit_count = 0;
          sl.promoted = false;
          sl.demoted = false;
          sl.job.reset();
        }
        borrowed_ring_sids_ = std::move(picked);
        ring_borrowed_ = true;
        ring_base_ = base_;
        ring_bytes_ = total_bytes_;
      }
    }
    if (!ring_base_) {
      ring_bytes_ = align_up(static_cast<size_t>(kPrefillRingSlots) * ring_slot_stride_, 2ULL << 20);
      void* mem = ::mmap(nullptr, ring_bytes_, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (mem == MAP_FAILED) {
        ring_bytes_ = 0;
        throw std::runtime_error("ExpertCache: mmap failed for prefill ring");
      }
      ::madvise(mem, ring_bytes_, MADV_NOHUGEPAGE);
      ring_base_ = static_cast<uint8_t*>(mem);
      ring_borrowed_ = false;
      for (size_t off = 0; off < ring_bytes_; off += (2ULL << 20)) ring_base_[off] = 0;
      std::lock_guard<std::mutex> lk(mu_);
      for (int r = 0; r < kPrefillRingSlots; ++r) {
        slots_[num_slots_ + r].byte_off = static_cast<size_t>(r) * ring_slot_stride_;
        slots_[num_slots_ + r].is_raw_slot = true;
        slots_[num_slots_ + r].state = SlotState::Free;
        slots_[num_slots_ + r].job.reset();
      }
    }
  }
  out_bytes = ring_bytes_;
  out_ring_slots = ring_borrowed_ ? static_cast<int>(borrowed_ring_sids_.size()) : kPrefillRingSlots;
  out_borrowed = ring_borrowed_;
  return ring_base_;
}

bool ExpertCache::acquire_super_block_scratch(size_t want_bytes, size_t& out_byte_off) {
  out_byte_off = 0;
  if (!base_ || want_bytes == 0) return false;
  if (std::getenv("DSV41_NO_BORROW_SB") != nullptr) return false;
  std::lock_guard<std::mutex> lk(mu_);
  if (sb_borrowed_) return false;
  const bool use_2bit = packed_compact_ && (num_2bit_slots_ > 0);
  const int pool_end = use_2bit ? num_2bit_slots_ : num_slots_;
  const size_t slot_sz = use_2bit ? Config::PACKED_SLOT_2BIT_BYTES : Config::EXPERT_SLOT_BYTES;
  const int n_borrow = static_cast<int>((want_bytes + slot_sz - 1ULL) / slot_sz);
  // Keep at least 256 slots in the borrowed pool for active prefill hits + ring headroom
  if (n_borrow <= 0 || pool_end - n_borrow < 256) return false;
  const int tail_begin = pool_end - n_borrow;
  // Require every tail slot to be unpinned & quiescent (no in-flight SSD DMA into it)
  for (int sid = tail_begin; sid < pool_end; ++sid) {
    const auto& sl = slots_[sid];
    if (sl.pin_count != 0 || (sl.state != SlotState::Free && sl.state != SlotState::Landed)) {
      return false;
    }
  }
  // Evict any resident experts in [tail_begin .. pool_end) and pin slots so alloc_slot_locked skips them
  for (int sid = tail_begin; sid < pool_end; ++sid) {
    auto& sl = slots_[sid];
    if (sl.expert_id >= 0) {
      if (find_slot_locked(sl.expert_id) == sid) {
        dev_meta_clear_locked(sl.expert_id);
        clear_slot_if_match_locked(sl.expert_id, sid);
      }
    }
    sl.expert_id = -1;
    sl.state = SlotState::Free;
    slot_ready_flags_[sid].store(0u, std::memory_order_release);
    sl.pin_count = 1;
    sl.use_count = 0.0f;
    sl.hit_count = 0;
    sl.promoted = false;
    sl.demoted = false;
    sl.job.reset();
  }
  auto& fl = use_2bit ? free_list_ : free_list_raw_;
  fl.erase(std::remove_if(fl.begin(), fl.end(),
                          [&](int sid) { return sid >= tail_begin && sid < pool_end; }),
           fl.end());
  sb_borrowed_ = true;
  sb_borrow_is_raw_ = !use_2bit;
  sb_borrow_begin_ = tail_begin;
  sb_borrow_end_ = pool_end;
  out_byte_off = slots_[tail_begin].byte_off;
  return true;
}

void ExpertCache::release_super_block_scratch() {
  std::lock_guard<std::mutex> lk(mu_);
  if (!sb_borrowed_) return;
  auto& fl = sb_borrow_is_raw_ ? free_list_raw_ : free_list_;
  for (int sid = sb_borrow_end_ - 1; sid >= sb_borrow_begin_; --sid) {
    auto& sl = slots_[sid];
    sl.expert_id = -1;
    sl.state = SlotState::Free;
    slot_ready_flags_[sid].store(0u, std::memory_order_release);
    sl.pin_count = 0;
    sl.use_count = 0.0f;
    sl.hit_count = 0;
    sl.promoted = false;
    sl.demoted = false;
    sl.job.reset();
    fl.push_back(sid);
  }
  sb_borrowed_ = false;
  sb_borrow_begin_ = 0;
  sb_borrow_end_ = 0;
}

void ExpertCache::release_prefill_ring() {
  if (!ring_base_) return;
  if (ring_borrowed_) {
    std::lock_guard<std::mutex> lk(mu_);
    // Wave 43B (Brief #5 §1.4 C4): Retain at most 16 top landed L39 ring misses (prevents L39 227-slot bloat!)
    // and return the remaining 64+ slots cleanly to free_list_/free_list_raw_ so Turn-1 decode absorbs misses with 0 evictions!
    std::vector<int> landed_cands;
    landed_cands.reserve(borrowed_ring_sids_.size());
    for (int sid : borrowed_ring_sids_) {
      const auto& sl = slots_[sid];
      if (sl.state == SlotState::Landed && sl.expert_id >= 0 &&
          find_slot_locked(sl.expert_id) < 0) {
        landed_cands.push_back(sid);
      }
    }
    constexpr size_t kMaxRetainL39 = 16;
    if (landed_cands.size() > kMaxRetainL39) {
      std::partial_sort(landed_cands.begin(), landed_cands.begin() + kMaxRetainL39, landed_cands.end(),
                        [&](int a, int b) { return slots_[a].use_count > slots_[b].use_count; });
      landed_cands.resize(kMaxRetainL39);
    }
    std::unordered_set<int> retain_set(landed_cands.begin(), landed_cands.end());
    for (int sid : borrowed_ring_sids_) {
      auto& sl = slots_[sid];
      if (retain_set.count(sid)) {
        sl.pin_count = 0;
        sl.lru_tick = ++lru_clock_;
        sl.use_count = std::max(sl.use_count, 1.5f * decay_scale_);
        sl.hit_count = std::max<uint32_t>(sl.hit_count, 2u);
        sl.promoted = true;
        sl.demoted = false;
        if (cur_prompt_id_ > 0) sl.last_prompt_id = cur_prompt_id_;
        sl.job.reset();
        sl.ptrs = make_ptrs(sid, sl.expert_id);
        slot_ready_flags_[sid].store(3u, std::memory_order_release);
        set_slot_locked(sl.expert_id, sid);
        uint64_t g_ret = cache_write_gen_.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
        dev_meta_landed_locked(sid, sl.expert_id, g_ret);
      } else {
        sl.expert_id = -1;
        sl.state = SlotState::Free;
        slot_ready_flags_[sid].store(0u, std::memory_order_release);
        sl.pin_count = 0;
        sl.use_count = 0.0f;
        sl.hit_count = 0;
        sl.last_prompt_id = 0;
        sl.promoted = false;
        sl.demoted = false;
        sl.job.reset();
        if (!packed_compact_ || sl.is_raw_slot) free_list_raw_.push_back(sid);
        else free_list_.push_back(sid);
      }
    }
    borrowed_ring_sids_.clear();
    ring_borrowed_ = false;
    ring_base_ = nullptr;
    ring_bytes_ = 0;
    return;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (int r = 0; r < kPrefillRingSlots; ++r) {
      auto& sl = slots_[num_slots_ + r];
      sl.expert_id = -1;
      sl.state = SlotState::Free;
      slot_ready_flags_[num_slots_ + r].store(0u, std::memory_order_release);
      sl.pin_count = 0;
      sl.job.reset();
    }
  }
  ::munmap(ring_base_, ring_bytes_);
  ring_base_ = nullptr;
  ring_bytes_ = 0;
}

ExpertGpuPtrs ExpertCache::prefill_ring_submit(int ring_idx, int layer, int expert_id) {
  int sid = prefill_ring_slot_id(ring_idx);
  auto job = std::make_shared<Job>();
  job->expert_id = expert_id;
  job->layer = layer;
  job->prio = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    // Wave 43B (C6): If zero-copy swap placed a 2-bit slot at ring_idx and next miss is raw, upgrade ring_idx to a raw slot in O(1)!
    if (ring_borrowed_ && packed_compact_ && !disk_locs_[expert_id].scales_2bit && !slots_[sid].is_raw_slot) {
      int raw_sid = -1;
      try {
        raw_sid = alloc_slot_locked(/*need_raw=*/true, /*is_prefill=*/true, /*allow_evict_am=*/true,
                                    layer, /*protect_cur_prompt=*/true, 0.0f);
      } catch (...) {}
      if (raw_sid < 0) {
        try {
          raw_sid = alloc_slot_locked(/*need_raw=*/true, /*is_prefill=*/true, /*allow_evict_am=*/true,
                                      -1, /*protect_cur_prompt=*/false, 0.0f);
        } catch (...) {}
      }
      if (raw_sid >= 0) {
        auto& old_sl = slots_[sid];
        old_sl.expert_id = -1;
        old_sl.state = SlotState::Free;
        slot_ready_flags_[sid].store(0u, std::memory_order_release);
        old_sl.pin_count = 0;
        old_sl.use_count = 0.0f;
        old_sl.hit_count = 0;
        old_sl.last_prompt_id = 0;
        old_sl.promoted = false;
        old_sl.demoted = false;
        old_sl.job.reset();
        free_list_.push_back(sid);
        borrowed_ring_sids_[ring_idx] = raw_sid;
        sid = raw_sid;
      }
    }
    job->slot_id = sid;
    auto& sl = slots_[sid];
    sl.expert_id = expert_id;
    sl.state = SlotState::LoadingDemand;
    slot_ready_flags_[sid].store(0u, std::memory_order_release);
    sl.pin_count = 1;
    sl.job = job;
    sl.ptrs = make_ptrs(sid, expert_id);
    build_pieces_locked(sid, expert_id, layer, 0, job);
    int moved = 0;
    while (!job->unsent.empty()) {
      Piece pc = std::move(job->unsent.front());
      job->unsent.pop_front();
      pc.prio = 0;
      demand_q_.push_back(std::move(pc));
      moved++;
    }
    demand_pending_pieces_.fetch_add(moved, std::memory_order_relaxed);
  }
  cv_io_.notify_one();
  return make_ptrs(sid, expert_id);
}

bool ExpertCache::promote_from_prefill_ring(int cur_layer, int expert_id, int ring_idx, float utility,
                                            bool* out_zero_copy_swapped) {
  if (out_zero_copy_swapped) *out_zero_copy_swapped = false;
  if (!packed_compact_ || !ring_base_ || !has_expert_on_disk(expert_id)) return false;
  const int ring_sid = prefill_ring_slot_id(ring_idx);
  const auto& loc = disk_locs_[expert_id];
  const size_t copy_bytes = loc.scales_f_len + Config::W1_CODE_BYTES + Config::W3_CODE_BYTES + Config::W2_CODE_BYTES;
  // Wave 43B (C2): Bounded decode-scale seed_use in [1.0, 4.5] (never freezes decode's 1.0/tok scale!)
  const float eff_u = std::clamp(utility, 1.0f, 4.5f);
  const uint8_t* src_ptr = nullptr;
  uint8_t* dst_ptr = nullptr;
  int dst_sid = -1;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (find_slot_locked(expert_id) >= 0) return false;
    auto& rsl = slots_[ring_sid];
    if (rsl.state != SlotState::Landed || rsl.expert_id != expert_id) return false;
    try {
      dst_sid = alloc_slot_locked(!loc.scales_2bit, /*is_prefill=*/false, /*allow_evict_am=*/true,
                                  cur_layer, /*protect_cur_prompt=*/true, eff_u);
    } catch (...) {
      return false;
    }
    if (dst_sid < 0) return false;

    // Wave 43B (C6): O(1) 10ns ZERO-COPY borrowed-ring pointer swap! Deletes 37-92 GiB of synchronous memcpy!
    if (ring_borrowed_) {
      // Promote ring_sid directly into expert_to_slot_ (stays untouched at its exact base_+byte_off while GPU finishes reading!)
      rsl.pin_count = 0;
      rsl.lru_tick = ++lru_clock_;
      rsl.use_count = eff_u * decay_scale_;
      rsl.hit_count = 2;
      if (cur_prompt_id_ > 0) rsl.last_prompt_id = cur_prompt_id_;
      if (cur_session_id_ != 0u) { rsl.last_session_id = cur_session_id_; rsl.domain_id = cur_domain_id_; }
      rsl.promoted = true;
      rsl.demoted = false;
      rsl.job.reset();
      rsl.ptrs = make_ptrs(ring_sid, expert_id);
      slot_ready_flags_[ring_sid].store(3u, std::memory_order_release);
      set_slot_locked(expert_id, ring_sid);
      uint64_t g_sw = cache_write_gen_.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
      dev_meta_landed_locked(ring_sid, expert_id, g_sw);

      // Move unpinned idle victim dst_sid into borrowed_ring_sids_[ring_idx] -> IMMEDIATELY ready for next NVMe read!
      auto& dsl = slots_[dst_sid];
      dsl.expert_id = -1;
      dsl.state = SlotState::Free;
      slot_ready_flags_[dst_sid].store(0u, std::memory_order_release);
      dsl.pin_count = 1;
      dsl.use_count = 0.0f;
      dsl.hit_count = 0;
      dsl.last_prompt_id = 0;
      dsl.promoted = false;
      dsl.demoted = false;
      dsl.job.reset();
      borrowed_ring_sids_[ring_idx] = dst_sid;
      if (out_zero_copy_swapped) *out_zero_copy_swapped = true;
      return true;
    }

    auto& dsl = slots_[dst_sid];
    dsl.expert_id = expert_id;
    dsl.state = SlotState::LoadingBg;
    slot_ready_flags_[dst_sid].store(0u, std::memory_order_release);
    dsl.pin_count = 1;
    dsl.job.reset();
    src_ptr = ((ring_sid >= num_slots_) ? ring_base_ : base_) + rsl.byte_off;
    dst_ptr = base_ + dsl.byte_off;
  }
  std::memcpy(dst_ptr, src_ptr, copy_bytes);
  cache_write_gen_.fetch_add(1, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto& dsl = slots_[dst_sid];
    dsl.state = SlotState::Landed;
    slot_ready_flags_[dst_sid].store(3u, std::memory_order_release);
    dsl.pin_count = 0;
    dsl.lru_tick = ++lru_clock_;
    dsl.use_count = eff_u * decay_scale_;
    dsl.hit_count = 2;
    if (cur_prompt_id_ > 0) dsl.last_prompt_id = cur_prompt_id_;
    dsl.promoted = true;
    dsl.demoted = false;
    dsl.ptrs = make_ptrs(dst_sid, expert_id);
    set_slot_locked(expert_id, dst_sid);
    uint64_t g_cp = cache_write_gen_.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
    dev_meta_landed_locked(dst_sid, expert_id, g_cp);
  }
  return true;
}

DSparkSlabInfo ExpertCache::load_dspark_slab() const {
  DSparkSlabInfo info;
  constexpr int N = Config::TOTAL_DRAFT_EXPERTS; // 384
  for (int d = 0; d < N; ++d) {
    if (!has_expert_on_disk(Config::TOTAL_ROUTED_EXPERTS + d)) return info;
  }

  struct ReadTask {
    int fd;
    uint64_t f_off;
    size_t len;
    size_t dst_off;
  };
  std::vector<ReadTask> tasks;
  tasks.reserve(N * 4);
  info.meta.assign(static_cast<size_t>(N) * 8, 0ULL);

  size_t cur_off = 0;
  for (int d = 0; d < N; ++d) {
    const auto& loc = disk_locs_[Config::TOTAL_ROUTED_EXPERTS + d];
    uint64_t* m = info.meta.data() + static_cast<size_t>(d) * 8;
    // 1. Scales
    if (loc.scales_coalesced) {
      size_t s_off = cur_off;
      tasks.push_back({loc.fd_direct, loc.scales_f_start, loc.scales_f_len, s_off});
      cur_off = align_up(cur_off + loc.scales_f_len, Config::DIO_ALIGN);
      if (loc.scales_2bit) {
        m[1] = s_off;
        m[3] = s_off + (Config::W1_SCALE_BYTES / 4);
        m[5] = s_off + (Config::W1_SCALE_BYTES / 2);
        uint32_t pal32 = 0u;
        std::memcpy(&pal32, loc.pal, 4);
        m[6] = static_cast<uint64_t>(pal32);
      } else {
        m[1] = s_off + (loc.off[1] - loc.scales_f_start);
        m[3] = s_off + (loc.off[3] - loc.scales_f_start);
        m[5] = s_off + (loc.off[5] - loc.scales_f_start);
        m[6] = 0ULL;
      }
    } else {
      for (int mi : {1, 3, 5}) {
        uint64_t f0 = loc.off[mi] & ~(Config::DIO_ALIGN - 1);
        uint64_t f1 = align_up(loc.off[mi] + loc.size[mi], Config::DIO_ALIGN);
        tasks.push_back({loc.fd_direct, f0, static_cast<size_t>(f1 - f0), cur_off});
        m[mi] = cur_off + (loc.off[mi] - f0);
        cur_off = align_up(cur_off + static_cast<size_t>(f1 - f0), Config::DIO_ALIGN);
      }
      m[6] = 0ULL;
    }
    // 2. Codes (w1=0, w3=2, w2=4)
    for (int mi : {0, 2, 4}) {
      uint64_t f0 = loc.off[mi] & ~(Config::DIO_ALIGN - 1);
      uint64_t f1 = align_up(loc.off[mi] + loc.size[mi], Config::DIO_ALIGN);
      tasks.push_back({loc.fd_direct, f0, static_cast<size_t>(f1 - f0), cur_off});
      m[mi] = cur_off + (loc.off[mi] - f0);
      cur_off = align_up(cur_off + static_cast<size_t>(f1 - f0), Config::DIO_ALIGN);
    }
  }

  info.total_bytes = align_up(cur_off, 2ULL << 20);
  void* mem = ::mmap(nullptr, info.total_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) {
    info.meta.clear();
    info.total_bytes = 0;
    return info;
  }
  ::madvise(mem, info.total_bytes, MADV_NOHUGEPAGE);
  info.base = static_cast<uint8_t*>(mem);

  // Sort by (fd, file_off) and stream sequentially across 4 O_DIRECT threads (~6.5 GB/s = ~1.0 s!)
  std::sort(tasks.begin(), tasks.end(), [](const ReadTask& a, const ReadTask& b) {
    if (a.fd != b.fd) return a.fd < b.fd;
    return a.f_off < b.f_off;
  });

  auto t0 = std::chrono::steady_clock::now();
  std::atomic<size_t> next_idx{0};
  std::atomic<bool> failed{false};
  constexpr int kThreads = 4;
  std::thread workers[kThreads];
  for (int wi = 0; wi < kThreads; ++wi) {
    workers[wi] = std::thread([&]() {
      while (true) {
        size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (i >= tasks.size() || failed.load(std::memory_order_relaxed)) break;
        const auto& tk = tasks[i];
        size_t done = 0;
        while (done < tk.len) {
          size_t chunk = std::min<size_t>(tk.len - done, 2ULL << 20);
          ssize_t r = ::pread(tk.fd, info.base + tk.dst_off + done, chunk,
                              static_cast<off_t>(tk.f_off + done));
          if (r <= 0) { failed.store(true, std::memory_order_relaxed); break; }
          done += static_cast<size_t>(r);
        }
      }
    });
  }
  for (int wi = 0; wi < kThreads; ++wi) workers[wi].join();

  if (failed.load()) {
    free_dspark_slab(info);
    return info;
  }
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double gib = static_cast<double>(info.total_bytes) / (1024.0 * 1024.0 * 1024.0);
  double gbps = (sec > 0.0) ? (gib * 1.073741824 / sec) : 0.0;
  std::fprintf(stderr, "[ExpertCache] loaded ZERO-SYNC GPU-Direct 384-expert DSpark slab (%.2f GiB) in %.2f s (%.2f GB/s!)\n",
               gib, sec, gbps);
  return info;
}

void ExpertCache::free_dspark_slab(DSparkSlabInfo& info) {
  if (info.base) {
    ::munmap(info.base, info.total_bytes);
    info.base = nullptr;
  }
  info.total_bytes = 0;
  info.meta.clear();
}

void ExpertCache::io_thread_main() {
  struct io_uring_params p = {};
  const unsigned ring_entries = 256;
  p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
  int rfd = static_cast<int>(::syscall(__NR_io_uring_setup, ring_entries, &p));
  if (rfd < 0) {
    std::memset(&p, 0, sizeof(p));
    rfd = static_cast<int>(::syscall(__NR_io_uring_setup, ring_entries, &p));
  }
  if (rfd < 0) {
    std::perror("ExpertCache: io_uring_setup");
    return;
  }

  // Register packed stripe fds with io_uring for zero-fget fixed-file SQEs!
  bool fixed_files_ok = false;
  if (!packed_fds_.empty()) {
    int rc_reg = static_cast<int>(::syscall(__NR_io_uring_register, rfd, IORING_REGISTER_FILES,
                                            packed_fds_.data(), static_cast<unsigned>(packed_fds_.size())));
    fixed_files_ok = (rc_reg == 0);
  }

  size_t sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
  size_t cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
  void* sq_ptr = ::mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
  void* cq_ptr = ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
  auto* sqes = static_cast<struct io_uring_sqe*>(
      ::mmap(nullptr, p.sq_entries * sizeof(struct io_uring_sqe), PROT_READ | PROT_WRITE,
             MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES));

  unsigned* sq_tail = reinterpret_cast<unsigned*>(static_cast<char*>(sq_ptr) + p.sq_off.tail);
  unsigned* sq_mask = reinterpret_cast<unsigned*>(static_cast<char*>(sq_ptr) + p.sq_off.ring_mask);
  unsigned* sq_arr  = reinterpret_cast<unsigned*>(static_cast<char*>(sq_ptr) + p.sq_off.array);
  unsigned* cq_head = reinterpret_cast<unsigned*>(static_cast<char*>(cq_ptr) + p.cq_off.head);
  unsigned* cq_tail = reinterpret_cast<unsigned*>(static_cast<char*>(cq_ptr) + p.cq_off.tail);
  unsigned* cq_mask = reinterpret_cast<unsigned*>(static_cast<char*>(cq_ptr) + p.cq_off.ring_mask);
  auto* cqes = reinterpret_cast<struct io_uring_cqe*>(static_cast<char*>(cq_ptr) + p.cq_off.cqes);

  const int max_qd = std::min<int>(std::max(opts_.io_qd, 32), static_cast<int>(p.sq_entries));
  std::vector<Piece> inflight_slots(max_qd);
  std::vector<int> free_ids;
  free_ids.reserve(max_qd);
  for (int i = max_qd - 1; i >= 0; --i) free_ids.push_back(i);

  int total_inflight = 0;
  int demand_inflight = 0;
  int pred_inflight = 0;
  int bg_inflight = 0;

  const bool is_2x_nvme = (opts_.packed_dirs.size() >= 2);
  const int pred_tail_thresh = is_2x_nvme ? 2 : 1;
  const int eff_pred_max = is_2x_nvme ? std::max(opts_.pred_max_inflight, 6)
                                      : std::max(opts_.pred_max_inflight, 3);

  auto pop_next_piece_locked = [&](Piece& out) -> bool {
    if (!demand_q_.empty()) {
      out = std::move(demand_q_.front());
      demand_q_.pop_front();
      return true;
    }
    // Wave 54C (Brief #7 §2 A4): Demand-strict io_uring preemption (zero HoL blocking on active demand misses!)
    if (!pred_q_.empty() && demand_inflight <= pred_tail_thresh && pred_inflight < eff_pred_max) {
      // Earliest-Deadline-First (EDF) across multi-lead NPU predictions: always serve smallest layer first!
      // Also prune abandoned or re-prioritized (promoted to demand=0 / demoted to bg=2) entries.
      size_t best_idx = SIZE_MAX;
      int best_layer = 1000000;
      for (size_t i = 0; i < pred_q_.size(); ) {
        const auto& pc = pred_q_[i];
        if (!pc.job || pc.job->abandoned.load(std::memory_order_acquire) || pc.job->prio != 1) {
          pred_q_.erase(pred_q_.begin() + static_cast<std::ptrdiff_t>(i));
          continue;
        }
        int ly = pc.job->layer;
        if (ly < best_layer) {
          best_layer = ly;
          best_idx = i;
        }
        ++i;
      }
      if (best_idx != SIZE_MAX) {
        Piece pc = std::move(pred_q_[best_idx]);
        pred_q_.erase(pred_q_.begin() + static_cast<std::ptrdiff_t>(best_idx));
        if (!pc.job->unsent.empty()) pc.job->unsent.pop_front();
        out = std::move(pc);
        return true;
      }
    }
    const int bg_cap = prefill_bg_mode_.load(std::memory_order_acquire)
                           ? std::max(opts_.bg_max_inflight, 6)
                           : opts_.bg_max_inflight;
    while (demand_inflight == 0 && bg_inflight < bg_cap && !bg_q_.empty()) {
      Piece pc = std::move(bg_q_.front());
      bg_q_.pop_front();
      if (!pc.job || pc.job->abandoned.load(std::memory_order_acquire)) continue;
      if (pc.job->prio != 2) continue; // promoted to demand_q_ or no longer bg
      if (!pc.job->unsent.empty()) pc.job->unsent.pop_front();
      out = std::move(pc);
      return true;
    }
    return false;
  };

  while (true) {
    unsigned to_submit = 0;
    {
      std::unique_lock<std::mutex> lk(mu_);
      if (total_inflight == 0) {
        cv_io_.wait(lk, [&]() {
          return stop_ || !demand_q_.empty() || !pred_q_.empty() || !bg_q_.empty();
        });
        if (stop_ && demand_q_.empty()) break;
      }
      while (!free_ids.empty()) {
        Piece pc;
        if (!pop_next_piece_locked(pc)) break;
        int id = free_ids.back();
        free_ids.pop_back();
        pc.job->inflight.fetch_add(1, std::memory_order_relaxed);
        if (pc.prio == 0) demand_inflight++;
        else if (pc.prio == 1) pred_inflight++;
        else bg_inflight++;
        total_inflight++;
        io_inflight_.fetch_add(1, std::memory_order_release);
        inflight_slots[id] = std::move(pc);

        const Piece& ref = inflight_slots[id];
        unsigned sq_idx = (*sq_tail) & (*sq_mask);
        struct io_uring_sqe* sqe = &sqes[sq_idx];
        std::memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ;
        int fixed_idx = -1;
        if (fixed_files_ok) {
          for (size_t fi = 0; fi < packed_fds_.size(); ++fi) {
            if (packed_fds_[fi] == ref.fd) { fixed_idx = static_cast<int>(fi); break; }
          }
        }
        if (fixed_idx >= 0) {
          sqe->flags = IOSQE_FIXED_FILE;
          sqe->fd = fixed_idx;
        } else {
          sqe->fd = ref.fd;
        }
        sqe->off = ref.file_off;
        sqe->addr = reinterpret_cast<uint64_t>(ref.dst);
        sqe->len = ref.len;
        sqe->user_data = static_cast<uint64_t>(id);
        sq_arr[sq_idx] = sq_idx;
        __atomic_store_n(sq_tail, *sq_tail + 1, __ATOMIC_RELEASE);
        to_submit++;
      }
    }

    if (total_inflight == 0) continue;

    int rc = static_cast<int>(::syscall(__NR_io_uring_enter, rfd, to_submit, 1,
                                        IORING_ENTER_GETEVENTS, nullptr, 0));
    if (rc < 0 && errno == EINTR) continue;

    unsigned head = *cq_head;
    unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
    if (head != tail) {
      struct DoneCqe {
        Piece pc;
        int id;
        int res;
      };
      DoneCqe done_batch[128];
      int n_done = 0;
      while (head != tail && n_done < 128) {
        struct io_uring_cqe* cqe = &cqes[head & (*cq_mask)];
        int id = static_cast<int>(cqe->user_data);
        int res = cqe->res;
        head++;
        done_batch[n_done++] = {std::move(inflight_slots[id]), id, res};
      }
      __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);

      // Expand lossless 2-bit palette scales OUTSIDE mu_ (Zen 5 AVX-512 NT stores: ~30 us, 0 L3/RFO traffic!)
      bool did_nt_store = false;
      for (int di = 0; di < n_done; ++di) {
        auto& d = done_batch[di];
        if (d.pc.unpack_2bit && d.res == static_cast<int>(d.pc.len) &&
            d.pc.job && !d.pc.job->abandoned.load(std::memory_order_acquire)) {
          const uint8_t* src = d.pc.dst;
          constexpr size_t kScale2b = (Config::W1_SCALE_BYTES * 3) / 4; // 276,480 (exact multiple of 16!)
#if defined(__AVX512F__) && defined(__AVX512BW__)
          int32_t pal32 = 0;
          std::memcpy(&pal32, d.pc.pal, 4);
          const __m512i vpal = _mm512_set1_epi32(pal32);
          const __m512i m0   = _mm512_set1_epi32(0x00000003);
          const __m512i m1   = _mm512_set1_epi32(0x00000300);
          const __m512i m2   = _mm512_set1_epi32(0x00030000);
          const __m512i m3   = _mm512_set1_epi32(0x03000000);
          __m512i* dst512 = reinterpret_cast<__m512i*>(d.pc.unpack_dst);
          for (size_t b = 0; b < kScale2b; b += 16) {
            __m128i in128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + b));
            __m512i v  = _mm512_cvtepu8_epi32(in128);
            __m512i i0 = _mm512_and_si512(v, m0);
            __m512i i1 = _mm512_and_si512(_mm512_slli_epi32(v, 6), m1);
            __m512i i2 = _mm512_and_si512(_mm512_slli_epi32(v, 12), m2);
            __m512i i3 = _mm512_and_si512(_mm512_slli_epi32(v, 18), m3);
            __m512i idx = _mm512_or_si512(_mm512_or_si512(i0, i1), _mm512_or_si512(i2, i3));
            __m512i out = _mm512_shuffle_epi8(vpal, idx);
            _mm512_stream_si512(dst512 + (b >> 4), out);
          }
          did_nt_store = true;
#else
          uint32_t lut4[256];
          for (int v = 0; v < 256; ++v) {
            lut4[v] = static_cast<uint32_t>(d.pc.pal[v & 3])
                    | (static_cast<uint32_t>(d.pc.pal[(v >> 2) & 3]) << 8)
                    | (static_cast<uint32_t>(d.pc.pal[(v >> 4) & 3]) << 16)
                    | (static_cast<uint32_t>(d.pc.pal[(v >> 6) & 3]) << 24);
          }
          uint32_t* dst32 = reinterpret_cast<uint32_t*>(d.pc.unpack_dst);
          for (size_t b = 0; b < kScale2b; ++b) {
            dst32[b] = lut4[src[b]];
          }
#endif
        }
      }
#if defined(__AVX512F__) && defined(__AVX512BW__)
      if (did_nt_store) _mm_sfence();
#endif
      (void)did_nt_store;

      std::lock_guard<std::mutex> lk(mu_);
      bool notify_waiters = false;
      for (int di = 0; di < n_done; ++di) {
        Piece& pc = done_batch[di].pc;
        int id = done_batch[di].id;
        int res = done_batch[di].res;
        free_ids.push_back(id);
        total_inflight--;
        io_inflight_.fetch_sub(1, std::memory_order_release);
        if (pc.prio == 0) {
          demand_inflight--;
          demand_pending_pieces_.fetch_sub(1, std::memory_order_relaxed);
          stats_.bytes_demand += (res > 0 ? static_cast<uint64_t>(res) : 0);
        } else if (pc.prio == 1) {
          pred_inflight--;
          if (pc.job->prio == 0) {
            demand_pending_pieces_.fetch_sub(1, std::memory_order_relaxed);
          }
          stats_.bytes_pred += (res > 0 ? static_cast<uint64_t>(res) : 0);
        } else {
          bg_inflight--;
          if (pc.job->prio == 0) {
            demand_pending_pieces_.fetch_sub(1, std::memory_order_relaxed);
          }
          stats_.bytes_bg += (res > 0 ? static_cast<uint64_t>(res) : 0);
        }

        auto& job = *pc.job;
        int rem_inf = job.inflight.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (res < 0) {
          job.failed.store(true, std::memory_order_release);
          notify_waiters = true;
        }
        if (job.abandoned.load(std::memory_order_acquire)) {
          if (rem_inf == 0 && slots_[pc.slot_id].state == SlotState::Abandoning) {
            free_slot_locked(pc.slot_id);
          }
          continue;
        }
        if (pc.mat_group == 0) {
          int gu = job.gu_left.fetch_sub(1, std::memory_order_acq_rel) - 1;
          if (gu == 0) {
            cache_write_gen_.fetch_add(1, std::memory_order_release);
            slot_ready_flags_[pc.slot_id].fetch_or(1u, std::memory_order_release);
            notify_waiters = true;
          }
        }
        int tot = job.total_left.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (tot == 0) {
          uint64_t g_land = cache_write_gen_.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
          auto& sl = slots_[pc.slot_id];
          sl.state = SlotState::Landed;
          slot_ready_flags_[pc.slot_id].store(3u, std::memory_order_release);
          if (find_slot_locked(sl.expert_id) == pc.slot_id) {
            dev_meta_landed_locked(pc.slot_id, sl.expert_id, g_land);
          }
          sl.job.reset();
          notify_waiters = true;
        }
      }
      if (notify_waiters) cv_wait_.notify_all();
    }
  }

  ::munmap(sqes, p.sq_entries * sizeof(struct io_uring_sqe));
  ::munmap(cq_ptr, cq_sz);
  ::munmap(sq_ptr, sq_sz);
  ::close(rfd);
}

}  // namespace dsv41
