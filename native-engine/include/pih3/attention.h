#pragma once

#include <cstdint>
#include <vector>

namespace pih3 {

enum class AttnMode : std::uint8_t {
    Flash2,      // Exact tiled online-softmax FlashAttention-2 (FP32)
    SageInt8,    // Smooth-K + per-block INT8 QK^T (ARM64 SDOT / OpenCL) + FP32 PV
    SparkSparse, // Tela Spark: block-pooled Top-K KV routing + always-dense prefix + Sparge PV-Skip
    SparkSage,   // Combined Spark Top-K + Sage INT8 QK + Sparge PV-Skip (fastest!)
};

struct AttentionConfig {
    AttnMode mode = AttnMode::SparkSage;
    int block_q = 64;
    int block_kv = 64;
    int dense_prefix_tokens = 0;  // Always-attended prefix tokens (TEXT + COND_VIDEO + AUDIO)
    int spark_min_rows = 24576;   // Tuned for Adreno 740 75/25 GPU+CPU Attention: beats CPU Spark up to ~16k tokens (960x544 5s), activates Spark at 1376x768 5s (~32k tokens)
    float spark_keep_ratio = 0.25f; // Top-K fraction of sparse video KV blocks to attend (0.15..0.35)
    int spark_min_blocks = 4;
    float sparge_pv_tau = 0.0f;   // SpargeAttn PV-Skip threshold (0 = off for dense accuracy)
    bool use_smooth_k = true;     // SageAttention Smooth-K (subtract channel mean of K before INT8 quant)
    bool force_dense = false;     // Tela warmup_steps: Step 0 is always dense!
};

struct AttentionStats {
    std::uint64_t total_kv_blocks = 0;
    std::uint64_t attended_kv_blocks = 0;
    std::uint64_t pv_skipped_blocks = 0;
};

// ARM64 NEON (+ SDOT for Sage INT8) Multi-Head Attention supporting:
//   FlashAttention-2, SageAttention (Smooth-K INT8 QK), Spark Sparse Top-K, and Sparge PV-Skip.
// Layout: Q, K, V, Out are [heads, seq_len, head_dim] contiguous FP32.
void attention_neon(const float* Q, const float* K, const float* V, float* Out,
                    int heads, int seq_len, int head_dim,
                    const AttentionConfig& cfg, AttentionStats* stats = nullptr);

// Adreno OpenCL Multi-Head Attention supporting FlashAttention-2, Spark Top-K block mask, and Sparge PV-Skip.
bool attention_opencl(const float* Q, const float* K, const float* V, float* Out,
                      int heads, int seq_len, int head_dim,
                      const AttentionConfig& cfg, AttentionStats* stats = nullptr);

// Reference exact dense O(N^2) attention for accuracy verification
void attention_reference(const float* Q, const float* K, const float* V, float* Out,
                         int heads, int seq_len, int head_dim);

} // namespace pih3
