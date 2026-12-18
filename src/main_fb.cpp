#include "dsv41_engine_fb.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace dsv41;

// Wave 57B (Brief #8 §0.2 Guardrail #105): Request-Scoped amdgpu DPM Boost Guard!
// Flips power_dpm_force_performance_level auto -> high during active requests, relaxes high -> auto
// after 8s idle (or immediately on exit). Silently no-ops if sysfs is non-writable (0 syscalls after 1st probe).
class DpmBoostGuard {
 public:
  explicit DpmBoostGuard(int idle_relax_sec = 8)
      : idle_relax_sec_(idle_relax_sec),
        enabled_(std::getenv("DSV41_NO_DPM_BOOST") == nullptr) {
    if (!enabled_) return;
    // Probe sysfs writability once (tries card0..card3)
    for (int c = 0; c < 4; ++c) {
      std::string p = "/sys/class/drm/card" + std::to_string(c) + "/device/power_dpm_force_performance_level";
      int fd = ::open(p.c_str(), O_WRONLY);
      if (fd >= 0) {
        ::close(fd);
        sysfs_path_ = std::move(p);
        break;
      }
    }
    if (!sysfs_path_.empty()) {
      relax_thr_ = std::thread(&DpmBoostGuard::relax_loop, this);
    }
  }
  ~DpmBoostGuard() {
    if (relax_thr_.joinable()) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
      }
      cv_.notify_all();
      relax_thr_.join();
    }
    if (boosted_) write_level("auto\n");
  }
  void begin_request() {
    if (sysfs_path_.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    active_++;
    if (!boosted_) {
      if (write_level("high\n")) boosted_ = true;
    }
  }
  void end_request() {
    if (sysfs_path_.empty()) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (active_ > 0) active_--;
      last_end_ = std::chrono::steady_clock::now();
    }
    cv_.notify_all();
  }

 private:
  bool write_level(const char* val) {
    int fd = ::open(sysfs_path_.c_str(), O_WRONLY);
    if (fd < 0) return false;
    ssize_t n = ::write(fd, val, std::strlen(val));
    ::close(fd);
    return n > 0;
  }
  void relax_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
      if (!boosted_ || active_ > 0) {
        cv_.wait(lk, [&]() { return stop_ || (boosted_ && active_ == 0); });
        if (stop_) break;
      }
      auto deadline = last_end_ + std::chrono::seconds(idle_relax_sec_);
      if (cv_.wait_until(lk, deadline, [&]() { return stop_ || active_ > 0; })) continue;
      if (active_ == 0 && boosted_) {
        write_level("auto\n");
        boosted_ = false;
      }
    }
  }
  int idle_relax_sec_ = 8;
  bool enabled_ = true;
  std::string sysfs_path_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::thread relax_thr_;
  bool stop_ = false;
  bool boosted_ = false;
  int active_ = 0;
  std::chrono::steady_clock::time_point last_end_{};
};

static std::vector<std::string> parse_csv(const std::string& csv) {
  std::vector<std::string> out;
  std::stringstream ss(csv);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

static std::vector<int32_t> parse_ids(const std::string& csv) {
  std::vector<int32_t> out;
  const char* p = csv.c_str();
  while (*p) {
    while (*p == ',' || *p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (!*p) break;
    char* end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (end == p) break;
    out.push_back(static_cast<int32_t>(v));
    p = end;
  }
  return out;
}

static std::vector<int32_t> parse_ids_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Failed to open --tokens-file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return parse_ids(ss.str());
}

static void on_sigusr1(int) {
  dsv41::g_dsv41_cancel_flag = 1;
}

static std::vector<int32_t> load_ids_bin(const std::string& bin_path, bool unlink_after) {
  std::ifstream f(bin_path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("Failed to open prompt bin: " + bin_path);
  std::streamsize sz = f.tellg();
  if (sz < 0 || (sz % 4) != 0) {
    f.close();
    if (unlink_after) ::unlink(bin_path.c_str());
    throw std::runtime_error("Invalid prompt bin size: " + bin_path);
  }
  std::vector<int32_t> out(static_cast<size_t>(sz / 4));
  f.seekg(0, std::ios::beg);
  if (sz > 0) f.read(reinterpret_cast<char*>(out.data()), sz);
  f.close();
  if (unlink_after) ::unlink(bin_path.c_str());
  return out;
}

static ImageSpanFB load_image_span_bin(int start_pos, int vh, int vw, int lh, int lw,
                                       const std::string& bin_path, bool unlink_after) {
  ImageSpanFB sp;
  sp.start_pos = start_pos;
  sp.n_vit_h = vh;
  sp.n_vit_w = vw;
  sp.n_llm_h = lh;
  sp.n_llm_w = lw;
  const size_t n_elems = static_cast<size_t>(vh) * static_cast<size_t>(vw) * Config::VISION_PATCH_DIM;
  sp.patches_bf16.resize(n_elems);
  std::ifstream f(bin_path, std::ios::binary);
  if (!f) throw std::runtime_error("Failed to open image patch bin: " + bin_path);
  f.read(reinterpret_cast<char*>(sp.patches_bf16.data()), static_cast<std::streamsize>(n_elems * 2));
  if (!f || static_cast<size_t>(f.gcount()) != n_elems * 2) {
    throw std::runtime_error("Short read on image patch bin: " + bin_path);
  }
  f.close();
  if (unlink_after) ::unlink(bin_path.c_str());
  return sp;
}

static void print_usage(const char* prog) {
  std::fprintf(stderr,
      "DeepStrix (v0.0.2) — 100%% Lossless Full-Precision DeepSeek-V4.1-Flash-1214 (763B) on AMD Strix Halo\n"
      "Pure libiree.so (ZERO HIP, ZERO ROCm runtime, ZERO XRT)\n\n"
      "Usage: %s [options]\n\n"
      "Model & Input:\n"
      "  --model <dir>             Path to official DeepSeek-V4.1-Flash-1214 checkpoint\n"
      "  --build-dir <dir>         Directory containing compiled .hsaco/.xdna binaries (default: build)\n"
      "  --engram-meta <file>      Path to engram_meta.bin from gen_engram_meta.py (default: build/engram_meta.bin)\n"
      "  --packed-dirs <d0,d1,...> Comma-separated repacked lossless 2-bit/multi-NVMe stripe dirs\n"
      "  --tokens <id0,id1,...>    Comma-separated prompt token IDs\n"
      "  --tokens-file <file>      Whitespace/comma-separated prompt token ID file\n"
      "  --max-new <N>             Max new tokens to generate per turn (default: 64)\n"
      "  --turns <N>               Number of consecutive turns to run (default: 1)\n"
      "  --temperature <float>     Sampling temperature; 0=exact greedy, 1.0=DeepSeek default (default: 0.0)\n"
      "  --top-p <float>           Nucleus sampling top_p (DeepSeek default: 1.0)\n"
      "  --top-k <N>               Top-k sampling; 0=disabled (default: 0)\n"
      "  --seed <uint64>           RNG seed for stochastic sampling; 0=random (default: 0)\n"
      "  --n <1..16>               Branches per text prompt (default: 1)\n"
      "  --deepconf                Enable online confidence-based branch pruning\n"
      "  --dc-keep <ratio>         Fraction of branches to retain\n"
      "  --dc-win <tokens>         Rolling confidence window\n"
      "  --dc-warmup <tokens>      Warmup before pruning\n"
      "  --worker                  Run persistent stdin/stdout IPC worker loop (for serve_dsv41.py API)\n"
      "  --enable-vision           Preload ~929 MiB BF16 ViT+Aligner at boot (else lazy-loaded on first image)\n"
      "  --image-spec <spec>       CLI image patch bin: start:vh:vw:lh:lw:bin_path (repeatable)\n\n"
      "Memory, Cache & Context Sizing:\n"
      "  --cache-gib <GiB>         Total ExpertCache (+6.5 GiB DSpark slab) RAM budget; 0=auto (default: 0)\n"
      "  --headroom-gib <GiB>      Safety RAM clamp headroom; set 0 to disable clamping (default: 10.0)\n"
      "  --engram-cache-mb <MiB>   O(1) BF16 Engram (PLE) LRU cache size in MiB (default: 1024)\n"
      "  --max-seq <tokens>        Max KV/RoPE context length, up to 1048576 (default: 8192)\n"
      "  --prefix-cache-mb <MiB>   In-RAM Block-128 BLAKE3 prefix KV cache budget (default: 512)\n"
      "  --kv-cache-dir <dir>      Optional NVMe Tier-2 persistent KV prefix cache directory\n"
      "  --no-prefix-cache         Disable Block-128 prefix KV caching\n"
      "  --prefill-chunk <tokens>  Prefill chunk size for O(1) aliased scratch (default: 16384)\n\n"
      "NVMe Streaming & Warm-Backbone Preload:\n"
      "  --io-qd <N>               io_uring O_DIRECT queue depth (default: 64)\n"
      "  --load-hot-experts <file> Preload persistent warm-backbone expert IDs sequentially on boot\n"
      "  --save-hot-experts <file> Save top 2Q Am protected expert IDs on shutdown\n\n"
      "Speculative Decoding (100%% Lossless TVD=0) & LM Head:\n"
      "  --dspark-max-k <1..5>     Max DSpark draft tokens verified per step (default: 5)\n"
      "  --no-dspark               Disable DSpark speculative drafter (pure T=1 / SAM decode)\n"
      "  --no-dspark-slab          Disable 6.5 GiB GPU-direct 384-expert DSpark slab (stream via ExpertCache)\n"
      "  --dspark-demand           Demand-load missing DSpark experts from SSD if slab disabled\n"
      "  --no-dspark-shortlist     Disable 65536-vocab draft shortlist (use full 129280 vocab in draft)\n"
      "  --no-sam                  Disable Graft Deep-SAM suffix drafter & Token Recycling\n"
      "  --no-dynamic-verify       Disable online empirical dynamic verify length controller\n"
      "  --spec-shed               Enable mid-pass speculative draft shedding under cold SSD bursts\n"
      "  --no-spec-shed            Disable mid-pass speculative draft shedding (default)\n"
      "  --spec-miss-budget <N>    Max cold SSD misses per draft token before shedding (default: 6)\n"
      "  --no-head-screen          Disable 2-stage certified lossless 6-bit/4-bit LM head screen\n\n"
      "XDNA 2 NPU Lookahead & Runtime:\n"
      "  --npu-leads <1..5>        NPU 5-layer lookahead prefetch horizon in layers (default: 2)\n"
      "  --npu-router-stride <1|2> Dispatch NPU router every N layers (default: 1)\n"
      "  --npu-margin-d1 <float>   Score margin threshold for d+1 NPU prefetch (default: 0.0)\n"
      "  --npu-margin-d2 <float>   Score margin threshold for d+2+ NPU prefetch (default: 0.05)\n"
      "  --no-npu                  Disable XDNA 2 NPU entirely (GPU-only mode)\n"
      "  --no-npu-router           Disable NPU 5-layer router lookahead\n"
      "  --npu-prefill             Enable legacy INT8 prefill (not BFP16EBS8)\n"
      "  --no-npu-prefill          Disable legacy INT8 prefill (default); DSV41_NPU_PREFILL=0 disables BFP16EBS8\n"
      "  --no-prefetch             Disable speculative SSD expert prefetching\n"
      "  --no-graphs               Disable reusable libiree FullBox command buffers\n"
      "  --profile                 Print detailed per-stage GPU/SSD timing breakdown\n"
      "  -h, --help                Show this help message and exit\n",
      prog);
}

int main(int argc, char** argv) {
  Dsv41EngineFB::Options opts;
  opts.model_dir = "./DeepSeek-V4.1-Flash-1214";
  opts.build_dir = "build";
  opts.engram_meta_path = "build/engram_meta.bin";
  std::string token_csv = "0,1000,1001,1002";
  std::string tokens_file;
  int max_new = 64;
  int turns = 1;
  bool worker_mode = false;
  std::vector<ImageSpanFB> cli_images;
  Dsv41EngineFB::SamplingParams sampling{};
  BestOfNParamsFB bn_params{};

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-h" || a == "--help") {
      print_usage(argv[0]);
      return 0;
    }
    else if (a == "--model" && i + 1 < argc) opts.model_dir = argv[++i];
    else if (a == "--build-dir" && i + 1 < argc) opts.build_dir = argv[++i];
    else if (a == "--engram-meta" && i + 1 < argc) opts.engram_meta_path = argv[++i];
    else if (a == "--packed-dirs" && i + 1 < argc) opts.packed_dirs = parse_csv(argv[++i]);
    else if (a == "--cache-gib" && i + 1 < argc) opts.cache_gib = std::stod(argv[++i]);
    else if (a == "--headroom-gib" && i + 1 < argc) opts.min_headroom_gib = std::stod(argv[++i]);
    else if (a == "--engram-cache-mb" && i + 1 < argc) opts.engram_cache_mib = std::stoull(argv[++i]);
    else if (a == "--max-seq" && i + 1 < argc) opts.max_seq_len = std::stoi(argv[++i]);
    else if (a == "--io-qd" && i + 1 < argc) opts.io_qd = std::stoi(argv[++i]);
    else if (a == "--tokens" && i + 1 < argc) token_csv = argv[++i];
    else if (a == "--tokens-file" && i + 1 < argc) tokens_file = argv[++i];
    else if (a == "--max-new" && i + 1 < argc) max_new = std::stoi(argv[++i]);
    else if (a == "--turns" && i + 1 < argc) turns = std::stoi(argv[++i]);
    else if (a == "--temperature" && i + 1 < argc) sampling.temperature = std::stof(argv[++i]);
    else if (a == "--top-p" && i + 1 < argc) sampling.top_p = std::stof(argv[++i]);
    else if (a == "--top-k" && i + 1 < argc) sampling.top_k = std::stoi(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) sampling.seed = std::stoull(argv[++i]);
    else if (a == "--n" && i + 1 < argc) bn_params.n_branches = std::stoi(argv[++i]);
    else if (a == "--deepconf") bn_params.dc_mode = 1;
    else if (a == "--dc-keep" && i + 1 < argc) bn_params.dc_keep_ratio = std::stof(argv[++i]);
    else if (a == "--dc-win" && i + 1 < argc) bn_params.dc_window = std::stoi(argv[++i]);
    else if (a == "--dc-warmup" && i + 1 < argc) bn_params.dc_warmup = std::stoi(argv[++i]);
    else if (a == "--worker") worker_mode = true;
    else if (a == "--enable-vision") opts.enable_vision = true;
    else if (a == "--image-spec" && i + 1 < argc) {
      std::string spec = argv[++i];
      std::vector<std::string> parts;
      size_t p0 = 0;
      for (int k = 0; k < 5; ++k) {
        size_t c = spec.find(':', p0);
        if (c == std::string::npos) throw std::runtime_error("Bad --image-spec: " + spec);
        parts.push_back(spec.substr(p0, c - p0));
        p0 = c + 1;
      }
      parts.push_back(spec.substr(p0));
      cli_images.push_back(load_image_span_bin(
          std::stoi(parts[0]), std::stoi(parts[1]), std::stoi(parts[2]),
          std::stoi(parts[3]), std::stoi(parts[4]), parts[5], /*unlink_after=*/false));
    }
    else if (a == "--prefill-chunk" && i + 1 < argc) opts.prefill_chunk_size = std::stoi(argv[++i]);
    else if (a == "--npu-leads" && i + 1 < argc) opts.npu_look_leads = std::stoi(argv[++i]);
    else if (a == "--npu-router-stride" && i + 1 < argc) opts.npu_router_stride = std::stoi(argv[++i]);
    else if (a == "--npu-margin-d1" && i + 1 < argc) opts.npu_margin_d1 = std::stof(argv[++i]);
    else if (a == "--npu-margin-d2" && i + 1 < argc) opts.npu_margin_d2 = std::stof(argv[++i]);
    else if (a == "--dspark-demand") opts.dspark_demand_load = true;
    else if (a == "--no-dspark-slab") opts.enable_dspark_slab = false;
    else if (a == "--dspark-max-k" && i + 1 < argc) opts.dspark_max_k = std::stoi(argv[++i]);
    else if (a == "--no-dspark-shortlist") opts.enable_dspark_shortlist = false;
    else if (a == "--no-dynamic-verify") opts.enable_dynamic_verify = false;
    else if (a == "--spec-shed") opts.enable_spec_shed = true;
    else if (a == "--no-spec-shed") opts.enable_spec_shed = false;
    else if (a == "--spec-miss-budget" && i + 1 < argc) opts.spec_miss_budget = std::stoi(argv[++i]);
    else if (a == "--no-prefix-cache") opts.enable_prefix_cache = false;
    else if (a == "--prefix-cache-mb" && i + 1 < argc) opts.prefix_cache_mib = std::stoull(argv[++i]);
    else if (a == "--kv-cache-dir" && i + 1 < argc) opts.kv_cache_dir = argv[++i];
    else if (a == "--load-hot-experts" && i + 1 < argc) opts.load_hot_experts = argv[++i];
    else if (a == "--save-hot-experts" && i + 1 < argc) opts.save_hot_experts = argv[++i];
    else if (a == "--repo-tokens-file" && i + 1 < argc) opts.repo_tokens_file = argv[++i];
    else if (a == "--profile") opts.enable_profile = true;
    else if (a == "--no-npu") opts.enable_npu = false;
    else if (a == "--no-npu-router") opts.enable_npu_router = false;
    else if (a == "--no-npu-prefill") opts.enable_npu_prefill = false;
    else if (a == "--npu-prefill") opts.enable_npu_prefill = true;
    else if (a == "--no-prefetch") opts.enable_prefetch = false;
    else if (a == "--no-dspark") opts.enable_dspark = false;
    else if (a == "--no-sam") opts.enable_deep_sam = false;
    else if (a == "--no-head-screen") opts.enable_head_screen = false;
    else if (a == "--no-graphs") opts.enable_cmd_graphs = false;
  }

  Dsv41EngineFB engine;
  engine.init(opts);

  DpmBoostGuard dpm_guard(8);
  if (worker_mode) {
    // Wave 55A: Install async-signal-safe SIGUSR1 handler for instant client-abort / stop-sequence cancellation!
    struct sigaction sa {};
    sa.sa_handler = on_sigusr1;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    ::sigaction(SIGUSR1, &sa, nullptr);

    // Persistent line-oriented IPC worker for serve_dsv41.py (keeps ExpertCache, DSpark slab, Engram & PrefixKV hot!)
    // Protocol:
    //   stdout -> READY
    //   stdin  <- REQ|REQ_BIN|REQ_VL|REQ_VL_BIN <max_new> <eos_id> <temp> <top_p> <top_k> <seed> ...
    //   stdin  <- PIN_LAST [ttl_seconds]
    //   stdout -> TOK <id>   (streamed immediately per token)
    //   stdout -> DONE <prompt_tok> <prefix_hit> <gen_tok> <prefill_s> <decode_s> <avg_tok_per_pass>
    //   stdin  <- QUIT
    std::printf("READY\n");
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      if (line == "QUIT") break;
      if (line.rfind("PIN_LAST", 0) == 0) {
        int ttl = 300;
        if (line.size() > 9) ttl = std::max(1, std::atoi(line.c_str() + 9));
        engine.pin_last_prefix(ttl);
        std::printf("OK_PIN\n");
        std::fflush(stdout);
        continue;
      }
      if (line.rfind("REPO_INDEX ", 0) == 0) {
        std::string rpath = line.substr(11);
        bool ok = engine.load_repo_sam(rpath);
        std::printf(ok ? "OK_REPO\n" : "ERR_REPO\n");
        std::fflush(stdout);
        continue;
      }
      if (line.rfind("PREWARM_LEAF_BIN ", 0) == 0 || line.rfind("PREWARM_LEAF ", 0) == 0) {
        const bool is_bin = (line.rfind("PREWARM_LEAF_BIN ", 0) == 0);
        try {
          std::vector<int32_t> pids = is_bin
              ? load_ids_bin(line.substr(17), /*unlink_after=*/true)
              : parse_ids(line.substr(13));
          int nq = engine.prewarm_leaf_prefix(pids, 512);
          std::printf("OK_PREWARM %d\n", nq);
        } catch (...) {
          std::printf("OK_PREWARM 0\n");
        }
        std::fflush(stdout);
        continue;
      }
      if (line.rfind("TOOLS", 0) == 0) {
        // Wave 45B-3: Compact |DSML| Tool-Schema Token Trie wire format:
        //   TOOLS <tool0_toks>|<is_str>:<req>:<p0_toks>/<is_str>:<req>:<p1_toks>;<tool1...>
        std::vector<DsmlToolSpec> tools;
        if (line.size() > 6) {
          std::string spec = line.substr(6);
          std::istringstream tss(spec);
          std::string tseg;
          while (std::getline(tss, tseg, ';')) {
            if (tseg.empty()) continue;
            DsmlToolSpec ts;
            auto bar = tseg.find('|');
            ts.name_toks = parse_ids(bar == std::string::npos ? tseg : tseg.substr(0, bar));
            if (bar != std::string::npos) {
              std::istringstream pss(tseg.substr(bar + 1));
              std::string pseg;
              while (std::getline(pss, pseg, '/')) {
                auto c1 = pseg.find(':');
                auto c2 = (c1 == std::string::npos) ? std::string::npos : pseg.find(':', c1 + 1);
                if (c2 == std::string::npos) continue;
                DsmlParamSpec ps;
                ps.is_string = (pseg.substr(0, c1) != "0");
                ps.required  = (pseg.substr(c1 + 1, c2 - c1 - 1) != "0");
                ps.name_toks = parse_ids(pseg.substr(c2 + 1));
                if (!ps.name_toks.empty()) ts.params.push_back(std::move(ps));
              }
            }
            if (!ts.name_toks.empty()) tools.push_back(std::move(ts));
          }
        }
        engine.set_dsml_tools(std::move(tools));
        std::printf("OK_TOOLS\n");
        std::fflush(stdout);
        continue;
      }
      const bool is_req_bn_bin = (line.rfind("REQ_BN_BIN ", 0) == 0);
      const bool is_req_bn     = !is_req_bn_bin && (line.rfind("REQ_BN ", 0) == 0);
      if (is_req_bn_bin || is_req_bn) {
        try {
          std::istringstream iss(line.substr(is_req_bn_bin ? 11 : 7));
          BestOfNParamsFB bnp{};
          int req_max_new = 256;
          int32_t req_eos = Config::EOS_TOKEN_ID;
          Dsv41EngineFB::SamplingParams sp{};
          iss >> bnp.n_branches >> bnp.dc_mode >> bnp.dc_keep_ratio >> bnp.dc_window >> bnp.dc_warmup
              >> req_max_new >> req_eos >> sp.temperature >> sp.top_p >> sp.top_k >> sp.seed;
          std::vector<int32_t> req_ids;
          if (is_req_bn_bin) {
            std::string tok_bin;
            iss >> tok_bin;
            req_ids = load_ids_bin(tok_bin, /*unlink_after=*/true);
          } else {
            std::string ids_csv;
            std::getline(iss, ids_csv);
            req_ids = parse_ids(ids_csv);
          }
          if (req_ids.empty()) {
            std::printf("ERR empty_prompt\n");
            std::fflush(stdout);
            continue;
          }
          Dsv41EngineFB::clear_cancel();
          dpm_guard.begin_request();
          auto bst = engine.generate_best_of_n(
              req_ids, req_max_new, req_eos, bnp, sp,
              [&](int bid, int32_t tok, float conf) {
                std::printf("TOK_B %d %d %.6f\n", bid, tok, conf);
                std::fflush(stdout);
              },
              [&](int bid, float min_gc) {
                std::printf("PRUNE_B %d %.6f\n", bid, min_gc);
                std::fflush(stdout);
              });
          dpm_guard.end_request();
          Dsv41EngineFB::clear_cancel();
          const double agg_tps = (bst.decode_s > 0.0)
              ? (static_cast<double>(std::max(0, bst.total_generated_tokens - bnp.n_branches)) / bst.decode_s)
              : 0.0;
          std::printf("DONE_BN %d %d %d %d %.6f %.6f %.2f\n",
                      bst.prompt_tokens, bst.prefix_hit_tokens, bst.total_generated_tokens,
                      bst.pruned_branches, bst.prefill_s, bst.decode_s, agg_tps);
          std::fflush(stdout);
        } catch (const std::exception& ex) {
          std::printf("ERR %s\n", ex.what());
          std::fflush(stdout);
        }
        continue;
      }
      const bool is_req_vl_bin = (line.rfind("REQ_VL_BIN ", 0) == 0);
      const bool is_req_vl     = !is_req_vl_bin && (line.rfind("REQ_VL ", 0) == 0);
      const bool is_req_bin    = !is_req_vl_bin && !is_req_vl && (line.rfind("REQ_BIN ", 0) == 0);
      const bool is_req        = !is_req_vl_bin && !is_req_vl && !is_req_bin && (line.rfind("REQ ", 0) == 0);
      if (!is_req_vl_bin && !is_req_vl && !is_req_bin && !is_req) {
        std::printf("ERR unknown_command\n");
        std::fflush(stdout);
        continue;
      }
      try {
        const size_t cmd_len = is_req_vl_bin ? 11 : (is_req_bin ? 8 : (is_req_vl ? 7 : 4));
        std::istringstream iss(line.substr(cmd_len));
        int req_max_new = 256;
        int32_t req_eos = Config::EOS_TOKEN_ID;
        Dsv41EngineFB::SamplingParams sp{};
        std::vector<ImageSpanFB> req_images;
        iss >> req_max_new >> req_eos >> sp.temperature >> sp.top_p >> sp.top_k >> sp.seed;
        if (is_req_vl || is_req_vl_bin) {
          int n_img = 0;
          iss >> n_img;
          for (int ii = 0; ii < n_img; ++ii) {
            int st_pos = 0, vh = 0, vw = 0, lh = 0, lw = 0;
            std::string bpath;
            iss >> st_pos >> vh >> vw >> lh >> lw >> bpath;
            req_images.push_back(load_image_span_bin(st_pos, vh, vw, lh, lw, bpath, /*unlink_after=*/true));
          }
          std::string sep;
          iss >> sep; // "--"
        }
        std::vector<int32_t> req_ids;
        if (is_req_bin || is_req_vl_bin) {
          std::string tok_bin;
          iss >> tok_bin;
          req_ids = load_ids_bin(tok_bin, /*unlink_after=*/true);
        } else {
          std::string ids_csv;
          std::getline(iss, ids_csv);
          req_ids = parse_ids(ids_csv);
        }
        if (req_ids.empty()) {
          std::printf("ERR empty_prompt\n");
          std::fflush(stdout);
          continue;
        }
        Dsv41EngineFB::clear_cancel();
        dpm_guard.begin_request();
        auto st = engine.generate(req_ids, req_max_new, req_eos, [&](int32_t tok) {
          std::printf("TOK %d\n", tok);
          std::fflush(stdout);
        }, sp, req_images.empty() ? nullptr : &req_images);
        dpm_guard.end_request();
        Dsv41EngineFB::clear_cancel();
        std::printf("DONE %d %d %d %.6f %.6f %.4f\n",
                    st.prompt_tokens, st.prefix_hit_tokens, st.generated_tokens,
                    st.prefill_s, st.decode_s, st.avg_tokens_per_pass);
        std::fflush(stdout);
      } catch (const std::exception& ex) {
        std::printf("ERR %s\n", ex.what());
        std::fflush(stdout);
      }
    }
    if (!opts.save_hot_experts.empty()) {
      engine.save_hot_experts(opts.save_hot_experts);
    }
    engine.shutdown();
    return 0;
  }

  auto prompt_ids = tokens_file.empty() ? parse_ids(token_csv) : parse_ids_file(tokens_file);
  if (bn_params.n_branches > 1 || bn_params.dc_mode != 0) {
    for (int turn = 1; turn <= turns; ++turn) {
      std::fprintf(stderr, "[main_fb] Best-of-N Turn %d/%d: n=%d deepconf=%d prompt=(%zu tok) max_new=%d...\n",
                   turn, turns, bn_params.n_branches, bn_params.dc_mode, prompt_ids.size(), max_new);
      dpm_guard.begin_request();
      auto bst = engine.generate_best_of_n(prompt_ids, max_new, Config::EOS_TOKEN_ID, bn_params, sampling,
                                           nullptr, nullptr, cli_images.empty() ? nullptr : &cli_images);
      dpm_guard.end_request();
      const double dec_gen = static_cast<double>(std::max(0, bst.total_generated_tokens - bn_params.n_branches));
      const double agg_tps = (bst.decode_s > 0.0) ? (dec_gen / bst.decode_s) : 0.0;
      const double pf_tps  = (bst.prefill_s > 0.0) ? (bst.prompt_tokens / bst.prefill_s) : 0.0;
      std::fprintf(stderr,
                   "\n=== Best-of-N Turn %d/%d (n=%d, deepconf=%d, pruned=%d) ===\n"
                   "  Prefill: %d tok in %.4f s (%.1f tok/s, prefix_hit=%d)\n"
                   "  Decode:  %d tok across %d passes in %.2f s (agg=%.2f tok/s, %.1f ms/p)\n",
                   turn, turns, bn_params.n_branches, bn_params.dc_mode, bst.pruned_branches,
                   bst.prompt_tokens, bst.prefill_s, pf_tps, bst.prefix_hit_tokens,
                   bst.total_generated_tokens, bst.forward_passes, bst.decode_s, agg_tps,
                   (bst.forward_passes > 0) ? (bst.decode_s * 1000.0 / bst.forward_passes) : 0.0);
      for (const auto& br : bst.branches) {
        std::printf("BRANCH %d (%s, len=%zu, mean_c=%.3f, min_gc=%.3f):",
                    br.branch_id, br.finish_reason.c_str(), br.tokens.size(),
                    br.mean_conf, br.min_group_conf);
        for (int32_t tok : br.tokens) std::printf(" %d", tok);
        std::printf("\n");
      }
      std::fflush(stdout);
    }
    if (!opts.save_hot_experts.empty()) engine.save_hot_experts(opts.save_hot_experts);
    engine.shutdown();
    return 0;
  }
  for (int turn = 1; turn <= turns; ++turn) {
    std::fprintf(stderr, "[main_fb] Turn %d/%d: prompt (%zu tokens), max_new=%d...\n",
                 turn, turns, prompt_ids.size(), max_new);
    const bool print_toks = (turn == 1) || (std::getenv("DSV41_PRINT_ALL_TURNS") != nullptr);
    dpm_guard.begin_request();
    auto st = engine.generate(prompt_ids, max_new, Config::EOS_TOKEN_ID, [&](int32_t tok) {
      if (print_toks) {
        std::printf("%d ", tok);
        std::fflush(stdout);
      }
    }, sampling, cli_images.empty() ? nullptr : &cli_images);
    dpm_guard.end_request();
    if (print_toks) std::printf("\n");

    double gen_tps = (st.decode_s > 0.0) ? ((st.generated_tokens - 1) / st.decode_s) : 0.0;
    double pf_tps  = (st.prefill_s > 0.0) ? (st.prompt_tokens / st.prefill_s) : 0.0;
    double tot_d = static_cast<double>(st.cache.demand_hits + st.cache.demand_misses);
    double hit_pct = (tot_d > 0.0) ? (100.0 * st.cache.demand_hits / tot_d) : 0.0;
    std::fprintf(stderr,
                 "\n=== Turn %d/%d: DeepSeek-V4.1-Flash FULLBOX (libiree + XDNA2 NPU, 0 HIP/0 XRT) ===\n"
                 "  Prefill:  %d tok in %.4f s (%.1f tok/s, prefix_hit=%d)\n"
                 "  Decode:   %d tok in %.2f s (%.2f tok/s, %.2f tok/pass, %d passes)\n"
                 "  Cache:    hits=%llu (%.1f%%) misses=%llu(raw=%llu,p2=%llu) pred_hits=%llu pred_prom=%llu cancel=%llu abandon=%llu demote=%llu\n"
                 "  SSD I/O:  demand=%.2f GiB pred=%.2f GiB bg=%.2f GiB blocked=%.1f ms\n",
                 turn, turns,
                 st.prompt_tokens, st.prefill_s, pf_tps, st.prefix_hit_tokens,
                 st.generated_tokens - 1, st.decode_s, gen_tps, st.avg_tokens_per_pass, st.forward_passes,
                 (unsigned long long)st.cache.demand_hits, hit_pct, (unsigned long long)st.cache.demand_misses,
                 (unsigned long long)st.cache.raw_misses, (unsigned long long)st.cache.p2_misses,
                 (unsigned long long)st.cache.pred_hits, (unsigned long long)st.cache.pred_promoted,
                 (unsigned long long)st.cache.pred_canceled, (unsigned long long)st.cache.pred_abandoned,
                 (unsigned long long)st.cache.pred_demoted,
                 st.cache.bytes_demand / (1024.0 * 1024.0 * 1024.0),
                 st.cache.bytes_pred / (1024.0 * 1024.0 * 1024.0),
                 st.cache.bytes_bg / (1024.0 * 1024.0 * 1024.0),
                 st.cache.blocked_ms);
    if (st.forward_passes > 0) {
      double avg_T = static_cast<double>(st.total_verify_T) / st.forward_passes;
      double avg_acc = static_cast<double>(st.total_accepted) / st.forward_passes;
      double ds_pct = (st.dspark_exp_total > 0) ? (100.0 * st.dspark_exp_hits / st.dspark_exp_total) : 0.0;
      std::fprintf(stderr, "  DSpark:   avg_T=%.2f avg_acc=%.2f draft_exp_hit=%.1f%% (%llu/%llu) shed=%llu(%llu tok)\n",
                   avg_T, avg_acc, ds_pct,
                   (unsigned long long)st.dspark_exp_hits, (unsigned long long)st.dspark_exp_total,
                   (unsigned long long)st.shed_events, (unsigned long long)st.shed_tokens);
      if (opts.enable_profile) {
        double p = static_cast<double>(st.forward_passes);
        std::fprintf(stderr, "  Profile:  front=%.1f ms/p  ffn=%.1f ms/p  head=%.1f ms/p  dspark=%.1f ms/p\n",
                     st.prof_front_ms / p, st.prof_ffn_ms / p, st.prof_head_ms / p, st.prof_dspark_ms / p);
      }
    }
    if (st.npu_lead.npu_dispatches > 0) {
      std::fprintf(stderr, "  NPU Rtr5: dispatches=%llu | top-6 recall:", (unsigned long long)st.npu_lead.npu_dispatches);
      for (int li = 0; li < 5; ++li) {
        double pct = (st.npu_lead.total[li] > 0)
                         ? (100.0 * st.npu_lead.hits[li] / st.npu_lead.total[li])
                         : 0.0;
        std::fprintf(stderr, " d+%d=%.1f%%(%llu/%llu)", li + 1, pct,
                     (unsigned long long)st.npu_lead.hits[li], (unsigned long long)st.npu_lead.total[li]);
      }
      std::fprintf(stderr, "\n");
    }
  }

  if (!opts.save_hot_experts.empty()) {
    engine.save_hot_experts(opts.save_hot_experts);
  }
  engine.shutdown();
  return 0;
}
