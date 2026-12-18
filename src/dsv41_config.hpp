#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace dsv41 {

constexpr size_t align_up(size_t n, size_t a) { return (n + a - 1) & ~(a - 1); }

struct Config {
  static constexpr int VOCAB_SIZE = 129280;
  static constexpr int BOS_TOKEN_ID = 0;
  static constexpr int EOS_TOKEN_ID = 1;
  static constexpr int HIDDEN_SIZE = 5120;
  static constexpr int MOE_INTER_SIZE = 2304;
  static constexpr int NUM_LAYERS = 40;
  static constexpr int NUM_HEADS = 64;
  static constexpr int NUM_KV_HEADS = 1;
  static constexpr int HEAD_DIM = 512;
  static constexpr int ROPE_DIM = 64;
  static constexpr int NOPE_DIM = HEAD_DIM - ROPE_DIM; // 448
  static constexpr int Q_LORA_RANK = 1280;
  static constexpr int O_LORA_RANK = 1024;
  static constexpr int O_GROUPS = 8;
  static constexpr int HEADS_PER_GROUP = NUM_HEADS / O_GROUPS; // 8

  static constexpr int N_ROUTED_EXPERTS = 384;
  static constexpr int N_SHARED_EXPERTS = 1;
  static constexpr int TOP_K = 6;
  static constexpr float ROUTED_SCALING_FACTOR = 1.5f;
  static constexpr float SWIGLU_LIMIT = 10.0f;
  static constexpr float RMS_EPS = 1e-20f;

  static constexpr int SLIDING_WINDOW = 128;
  static constexpr int INDEX_N_HEADS = 32;
  static constexpr int INDEX_HEAD_DIM = 128;
  static constexpr int INDEX_TOPK = 512;
  static constexpr int CANDIDATE_SOURCE_LAYER = 20;
  static constexpr int CANDIDATE_TOPK_BLOCKS = 2048;
  static constexpr int CANDIDATE_BLOCK_SIZE = 8;

  static constexpr int HC_MULT = 4;
  static constexpr int HC_DIM = HC_MULT * HIDDEN_SIZE; // 20480
  static constexpr int HC_MIX = (2 + HC_MULT) * HC_MULT; // 24
  static constexpr int HC_SINKHORN_ITERS = 20;
  static constexpr float HC_EPS = 1e-6f;

  static constexpr float ROPE_THETA = 10000.0f;
  static constexpr float COMPRESS_ROPE_THETA = 160000.0f;
  static constexpr int MAX_POS_EMBED = 1048576;
  static constexpr int ORIG_MAX_POS = 65536;
  static constexpr float YARN_FACTOR = 16.0f;
  static constexpr float YARN_BETA_FAST = 32.0f;
  static constexpr float YARN_BETA_SLOW = 1.0f;

  // Engram
  static constexpr int ENGRAM_NUM_LAYERS = 2;
  static constexpr std::array<int, 2> ENGRAM_LAYER_IDS = {1, 14};
  static constexpr std::array<uint64_t, 2> ENGRAM_NUM_EMBED = {384006168ULL, 384016682ULL};
  static constexpr int ENGRAM_MAX_NGRAM = 4;
  static constexpr int ENGRAM_VOCAB_SIZE = 16000000;
  static constexpr int ENGRAM_N_HEADS = 8;
  static constexpr int ENGRAM_HEAD_DIM = 256;
  static constexpr int ENGRAM_HASH_COLS = (ENGRAM_MAX_NGRAM - 1) * ENGRAM_N_HEADS; // 24
  static constexpr int ENGRAM_PAD_ID = 2;
  static constexpr int ENGRAM_COMPRESSED_VOCAB = 99092;

  // DSpark draft head
  static constexpr int NUM_DRAFT_LAYERS = 3;
  static constexpr int DSPARK_BLOCK_SIZE = 5;
  static constexpr int DSPARK_NOISE_TOKEN_ID = 128799;
  static constexpr std::array<int, 3> DSPARK_TARGET_LAYERS = {37, 38, 39};
  static constexpr int DSPARK_MARKOV_RANK = 256;
  static constexpr int DSPARK_N_EXPERTS = 128;
  static constexpr int DSPARK_TOP_K = 3;

  // Wave 47: Native Lossless DeepSeek-V4.1 Vision Tower (deepseek_v41_vision + 3x3 aligner)
  static constexpr int IMAGE_TOKEN_ID = 129264;
  static constexpr int VISION_NUM_LAYERS = 32;
  static constexpr int VISION_HIDDEN_SIZE = 1024;
  static constexpr int VISION_NUM_HEADS = 16;
  static constexpr int VISION_HEAD_DIM = VISION_HIDDEN_SIZE / VISION_NUM_HEADS; // 64
  static constexpr int VISION_INTER_SIZE = 2816;
  static constexpr int VISION_PATCH_SIZE = 14;
  static constexpr int VISION_PATCH_DIM = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE; // 588
  static constexpr int VISION_PATCH_DIM_PAD = 640; // multiple of 64 for 128x128x64 BF16 WMMA!
  static constexpr float VISION_ROPE_THETA = 10000.0f;
  static constexpr float VISION_RMS_EPS = 1e-6f;
  static constexpr int VISION_DOWNSAMPLE_RATIO = 3;
  static constexpr int VISION_ALIGN_IN_DIM = VISION_HIDDEN_SIZE * VISION_DOWNSAMPLE_RATIO * VISION_DOWNSAMPLE_RATIO; // 9216
  static constexpr int VISION_MAX_IMAGE_TOKENS = 1024;
  static constexpr int VISION_MIN_PIXELS = 295936;

  static constexpr int TOTAL_ROUTED_EXPERTS = NUM_LAYERS * N_ROUTED_EXPERTS; // 15360
  static constexpr int TOTAL_DRAFT_EXPERTS = NUM_DRAFT_LAYERS * DSPARK_N_EXPERTS; // 384

  // Exact byte sizes of one MXFP4 routed expert (dim=5120, inter=2304)
  static constexpr size_t W1_CODE_BYTES = (size_t)MOE_INTER_SIZE * (HIDDEN_SIZE / 2); // 5,898,240
  static constexpr size_t W3_CODE_BYTES = W1_CODE_BYTES;                              // 5,898,240
  static constexpr size_t W2_CODE_BYTES = (size_t)HIDDEN_SIZE * (MOE_INTER_SIZE / 2); // 5,898,240
  static constexpr size_t W1_SCALE_BYTES = (size_t)MOE_INTER_SIZE * (HIDDEN_SIZE / 32); // 368,640
  static constexpr size_t W3_SCALE_BYTES = W1_SCALE_BYTES;                              // 368,640
  static constexpr size_t W2_SCALE_BYTES = (size_t)HIDDEN_SIZE * (MOE_INTER_SIZE / 32); // 368,640

  // 4 KiB-aligned zero-copy O_DIRECT slot layout (+8 KiB pad per region handles any file offset mod 4096)
  static constexpr size_t DIO_ALIGN = 4096;

  static constexpr size_t SLOT_W1_CODE_REG = align_up(W1_CODE_BYTES + 2 * DIO_ALIGN, DIO_ALIGN); // 5,906,432
  static constexpr size_t SLOT_W3_CODE_REG = align_up(W3_CODE_BYTES + 2 * DIO_ALIGN, DIO_ALIGN); // 5,906,432
  static constexpr size_t SLOT_W2_CODE_REG = align_up(W2_CODE_BYTES + 2 * DIO_ALIGN, DIO_ALIGN); // 5,906,432
  static constexpr size_t SLOT_W1_SCALE_REG = align_up(W1_SCALE_BYTES + 2 * DIO_ALIGN, DIO_ALIGN); // 376,832
  static constexpr size_t SLOT_W3_SCALE_REG = align_up(W3_SCALE_BYTES + 2 * DIO_ALIGN, DIO_ALIGN); // 376,832
  static constexpr size_t SLOT_W2_SCALE_REG = align_up(W2_SCALE_BYTES + 2 * DIO_ALIGN, DIO_ALIGN); // 376,832

  static constexpr size_t OFF_W1_CODE  = 0;
  static constexpr size_t OFF_W3_CODE  = OFF_W1_CODE + SLOT_W1_CODE_REG;
  static constexpr size_t OFF_W2_CODE  = OFF_W3_CODE + SLOT_W3_CODE_REG;
  static constexpr size_t OFF_W1_SCALE = OFF_W2_CODE + SLOT_W2_CODE_REG;
  static constexpr size_t OFF_W3_SCALE = OFF_W1_SCALE + SLOT_W1_SCALE_REG;
  static constexpr size_t OFF_W2_SCALE = OFF_W3_SCALE + SLOT_W3_SCALE_REG;
  static constexpr size_t SLOT_COALESCED_SCALES_CAP = 3 * SLOT_W1_SCALE_REG; // 1,130,496 B
  static constexpr size_t EXPERT_SLOT_BYTES = OFF_W2_SCALE + SLOT_W2_SCALE_REG; // 18,849,792 (~17.977 MiB)

  // Compact packed slot sizes for Two-Pool ExpertCache (+231 FREE slots in 94 GiB RAM!)
  static constexpr size_t PACKED_OFF_W1_CODE = 0;
  static constexpr size_t PACKED_OFF_W3_CODE = W1_CODE_BYTES;
  static constexpr size_t PACKED_OFF_W2_CODE = W1_CODE_BYTES + W3_CODE_BYTES;
  static constexpr size_t PACKED_OFF_SCALES  = W1_CODE_BYTES + W3_CODE_BYTES + W2_CODE_BYTES; // 17,694,720
  static constexpr size_t PACKED_SLOT_2BIT_BYTES = PACKED_OFF_SCALES + 278528ULL;             // 17,973,248 (17.14 MiB)
  static constexpr size_t PACKED_SLOT_RAW_BYTES  = PACKED_OFF_SCALES + align_up(3 * W1_SCALE_BYTES, DIO_ALIGN); // 18,800,640

  // Bit-exact NVFP4 packed global compressed KV slot: 256 B (512 x E2M1) + 32 B (32 x E4M3) = 288 B (3.56x smaller!)
  static constexpr size_t COMP_KV_SLOT_BYTES = (HEAD_DIM / 2) + (HEAD_DIM / 16); // 288 B
  // Wave 51 (W6-L6): Bit-exact 68 B packed FP4 E2M1+E8M0 indexer K slot: 64 B (128 x E2M1) + 4 B (4 x E8M0) = 68 B (3.76x smaller, -470 MiB @ 1M!)
  static constexpr size_t IDX_K_SLOT_BYTES = (INDEX_HEAD_DIM / 2) + (INDEX_HEAD_DIM / 32); // 68 B

  static constexpr int compress_ratio(int layer) {
    if (layer < 2 || layer >= 40) return 0;
    return (layer < 20) ? 2 : 1;
  }
  static constexpr bool is_kv_source(int layer) {
    return layer == 2 || layer == 8 || layer == 14 || layer == 20;
  }
  static constexpr bool is_index_source(int layer) {
    return layer == 2 || layer == 8 || layer == 14 || layer == 20 ||
           layer == 24 || layer == 28 || layer == 32 || layer == 36;
  }
  static constexpr int kv_source_idx(int layer) {
    if (layer < 2) return -1;
    if (layer < 8) return 0;
    if (layer < 14) return 1;
    if (layer < 20) return 2;
    return 3;
  }
  static constexpr int engram_idx(int layer) {
    if (layer == 1) return 0;
    if (layer == 14) return 1;
    return -1;
  }

  // Wave 59 (Brief #8 §2 / W8-L3): Best-of-N & Continuous Batching limits
  static constexpr int MAX_BATCH_SEQS = 16;
  static constexpr int MAX_BATCH_TOKS = 32;
};

// Wave 59A (Brief #8 §2 / Guardrail #W8L3-1): 64 B per-token metadata for compaction-invariant
// per-branch DICE Philox-Gumbel sampling, ragged positions, & DeepConf confidence extraction!
struct alignas(64) BatchTokMeta {
  int32_t  seq_id = 0;       // Active sequence/branch slot in [0..MAX_BATCH_SEQS-1]
  int32_t  pos = 0;          // Exact logical token position in sequence
  int32_t  prefix_len = 0;   // Shared Hydragen prefix length P (multiple of 128, 0 if unsplit)
  int32_t  comp_len_cr2 = 0; // Valid compressed KV slots for L2/L8/L14 (= pos >> 1)
  int32_t  comp_len_cr1 = 0; // Valid uncompressed KV slots for L20    (= pos)
  uint32_t branch_id = 0;    // Immutable branch/request stream ID (invariant under DeepConf compaction!)
  uint32_t seed_lo = 0;      // Per-branch Philox key low 32b
  uint32_t seed_hi = 0;      // Per-branch Philox key high 32b
  float    inv_temp = 0.0f;  // 1.0f / temperature (0.0f => greedy argmax)
  float    top_p = 1.0f;     // Nucleus threshold (1.0f => disabled)
  int32_t  top_k = 0;        // Top-K threshold (0 => disabled)
  uint32_t flags = 0;        // bit0=emit_deepconf_top20, bit1=is_draft_tok, bit2=cr2_emit_even_pair
  int32_t  engram_slot = 0;  // Row offset in batch Engram staging buffer [0..T-1]
  int32_t  dspark_step = 0;  // Draft step [0..4] if batched DSpark, else 0
  uint32_t reserved[2] = {0u, 0u};
};
static_assert(sizeof(BatchTokMeta) == 64, "BatchTokMeta must be exact 64 B cacheline!");

}  // namespace dsv41
