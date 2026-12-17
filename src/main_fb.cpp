#include "dsv41_engine_fb.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace dsv41;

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

int main(int argc, char** argv) {
  Dsv41EngineFB::Options opts;
  opts.model_dir = "./DeepSeek-V4.1-Flash-1214";
  opts.build_dir = "./build";
  opts.engram_meta_path = "./build/engram_meta.bin";
  std::string token_csv = "0,151644,872,198";
  std::string tokens_file;
  int max_new = 64;
  int turns = 1;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) opts.model_dir = argv[++i];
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

  auto prompt_ids = tokens_file.empty() ? parse_ids(token_csv) : parse_ids_file(tokens_file);
  for (int turn = 1; turn <= turns; ++turn) {
    std::fprintf(stderr, "[main_fb] Turn %d/%d: prompt (%zu tokens), max_new=%d...\n",
                 turn, turns, prompt_ids.size(), max_new);
    const bool print_toks = (turn == 1) || (std::getenv("DSV41_PRINT_ALL_TURNS") != nullptr);
    auto st = engine.generate(prompt_ids, max_new, Config::EOS_TOKEN_ID, [&](int32_t tok) {
      if (print_toks) {
        std::printf("%d ", tok);
        std::fflush(stdout);
      }
    });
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
                 "  SSD I/O:  demand=%.2f GiB pred=%.2f GiB blocked=%.1f ms\n",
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
