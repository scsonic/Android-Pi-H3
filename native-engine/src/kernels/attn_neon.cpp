#include "pih3/attention.h"
#include "pih3/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define PIH3_ARM64 1
#else
#define PIH3_ARM64 0
#endif

namespace pih3 {
namespace {

inline float dot_f32(const float* a, const float* b, int D) noexcept {
#if PIH3_ARM64
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + d), vld1q_f32(b + d));
        s1 = vfmaq_f32(s1, vld1q_f32(a + d + 4), vld1q_f32(b + d + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; d < D; ++d) sum += a[d] * b[d];
    return sum;
#else
    float sum = 0.0f;
    for (int d = 0; d < D; ++d) sum += a[d] * b[d];
    return sum;
#endif
}

inline std::int32_t dot_s8(const std::int8_t* a, const std::int8_t* b, int D) noexcept {
#if PIH3_ARM64 && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t s0 = vdupq_n_s32(0);
    int32x4_t s1 = vdupq_n_s32(0);
    int d = 0;
    for (; d + 32 <= D; d += 32) {
        s0 = vdotq_s32(s0, vld1q_s8(a + d), vld1q_s8(b + d));
        s1 = vdotq_s32(s1, vld1q_s8(a + d + 16), vld1q_s8(b + d + 16));
    }
    for (; d + 16 <= D; d += 16) {
        s0 = vdotq_s32(s0, vld1q_s8(a + d), vld1q_s8(b + d));
    }
    std::int32_t sum = vaddvq_s32(vaddq_s32(s0, s1));
    for (; d < D; ++d) sum += static_cast<std::int32_t>(a[d]) * static_cast<std::int32_t>(b[d]);
    return sum;
#else
    std::int32_t sum = 0;
    for (int d = 0; d < D; ++d) sum += static_cast<std::int32_t>(a[d]) * static_cast<std::int32_t>(b[d]);
    return sum;
#endif
}

inline void axpy_f32(float* dst, const float* src, float alpha, int D) noexcept {
#if PIH3_ARM64
    float32x4_t va = vdupq_n_f32(alpha);
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), va));
        vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vld1q_f32(src + d + 4), va));
    }
    for (; d < D; ++d) dst[d] += alpha * src[d];
#else
    for (int d = 0; d < D; ++d) dst[d] += alpha * src[d];
#endif
}

inline void scale_f32(float* dst, float alpha, int D) noexcept {
#if PIH3_ARM64
    float32x4_t va = vdupq_n_f32(alpha);
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        vst1q_f32(dst + d, vmulq_f32(vld1q_f32(dst + d), va));
        vst1q_f32(dst + d + 4, vmulq_f32(vld1q_f32(dst + d + 4), va));
    }
    for (; d < D; ++d) dst[d] *= alpha;
#else
    for (int d = 0; d < D; ++d) dst[d] *= alpha;
#endif
}

inline float quantize_row_s8(const float* src, std::int8_t* dst, int D) noexcept {
    float max_abs = 0.0f;
    for (int d = 0; d < D; ++d) max_abs = std::max(max_abs, std::fabs(src[d]));
    const float scale = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
    const float inv_s = (max_abs > 1e-8f) ? (127.0f / max_abs) : 0.0f;
    for (int d = 0; d < D; ++d) {
        int q = static_cast<int>(std::lrintf(src[d] * inv_s));
        dst[d] = static_cast<std::int8_t>(std::max(-127, std::min(127, q)));
    }
    return scale;
}

} // namespace

void attention_neon(const float* Q, const float* K, const float* V, float* Out,
                    int heads, int seq_len, int head_dim,
                    const AttentionConfig& cfg, AttentionStats* stats) {
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int bq = std::max(16, cfg.block_q);
    const int bkv = std::max(16, cfg.block_kv);
    const int num_q_blocks = (seq_len + bq - 1) / bq;
    const int num_kv_blocks = (seq_len + bkv - 1) / bkv;
    const bool use_sage = (cfg.mode == AttnMode::SageInt8 || cfg.mode == AttnMode::SparkSage);
    const bool use_spark = !cfg.force_dense && seq_len >= cfg.spark_min_rows &&
                           (cfg.mode == AttnMode::SparkSparse || cfg.mode == AttnMode::SparkSage);
    const int dense_kv_blocks = (cfg.dense_prefix_tokens + bkv - 1) / bkv;

    std::atomic<std::uint64_t> total_blks{0};
    std::atomic<std::uint64_t> attended_blks{0};
    std::atomic<std::uint64_t> pv_skipped{0};

    ThreadPool::global().parallel_for(heads, [&](int, int h0, int h1) {
        std::vector<float> k_mean(static_cast<std::size_t>(head_dim), 0.0f);
        std::vector<float> k_smooth;
        std::vector<std::int8_t> q_i8, k_i8;
        std::vector<float> q_scale, k_scale;
        std::vector<float> q_pool, k_pool;
        std::vector<int> selected_blocks;
        std::vector<std::pair<float, int>> block_scores;
        std::vector<float> tile_scores(static_cast<std::size_t>(bq) * bkv);
        std::vector<float> m_row(static_cast<std::size_t>(bq));
        std::vector<float> l_row(static_cast<std::size_t>(bq));
        std::vector<float> o_tile(static_cast<std::size_t>(bq) * head_dim);

        if (use_sage) {
            k_smooth.resize(static_cast<std::size_t>(seq_len) * head_dim);
            q_i8.resize(static_cast<std::size_t>(seq_len) * head_dim);
            k_i8.resize(static_cast<std::size_t>(seq_len) * head_dim);
            q_scale.resize(static_cast<std::size_t>(seq_len));
            k_scale.resize(static_cast<std::size_t>(seq_len));
        }
        if (use_spark) {
            q_pool.resize(static_cast<std::size_t>(num_q_blocks) * head_dim);
            k_pool.resize(static_cast<std::size_t>(num_kv_blocks) * head_dim);
            block_scores.resize(static_cast<std::size_t>(num_kv_blocks));
        }

        for (int h = h0; h < h1; ++h) {
            const float* Qh = Q + static_cast<std::size_t>(h) * seq_len * head_dim;
            const float* Kh = K + static_cast<std::size_t>(h) * seq_len * head_dim;
            const float* Vh = V + static_cast<std::size_t>(h) * seq_len * head_dim;
            float* Oh = Out + static_cast<std::size_t>(h) * seq_len * head_dim;

            // 1. SageAttention Smooth-K + per-row INT8 quantization
            // Note: subtracting constant mean(K) from every K row shifts all logits by -dot(q, mean(K)),
            // which is mathematically invariant under softmax!
            if (use_sage) {
                if (cfg.use_smooth_k) {
                    std::fill(k_mean.begin(), k_mean.end(), 0.0f);
                    for (int t = 0; t < seq_len; ++t) {
                        const float* kr = Kh + static_cast<std::size_t>(t) * head_dim;
                        for (int d = 0; d < head_dim; ++d) k_mean[d] += kr[d];
                    }
                    const float inv_n = 1.0f / static_cast<float>(std::max(1, seq_len));
                    for (int d = 0; d < head_dim; ++d) k_mean[d] *= inv_n;
                    for (int t = 0; t < seq_len; ++t) {
                        const float* kr = Kh + static_cast<std::size_t>(t) * head_dim;
                        float* ks = k_smooth.data() + static_cast<std::size_t>(t) * head_dim;
                        for (int d = 0; d < head_dim; ++d) ks[d] = kr[d] - k_mean[d];
                        k_scale[t] = quantize_row_s8(ks, k_i8.data() + static_cast<std::size_t>(t) * head_dim, head_dim);
                    }
                } else {
                    for (int t = 0; t < seq_len; ++t) {
                        k_scale[t] = quantize_row_s8(Kh + static_cast<std::size_t>(t) * head_dim,
                                                     k_i8.data() + static_cast<std::size_t>(t) * head_dim, head_dim);
                    }
                }
                for (int t = 0; t < seq_len; ++t) {
                    q_scale[t] = quantize_row_s8(Qh + static_cast<std::size_t>(t) * head_dim,
                                                 q_i8.data() + static_cast<std::size_t>(t) * head_dim, head_dim);
                }
            }

            // 2. Spark Sparse Attention block-mean pooling (coarse Q/K summaries for O(N/B)^2 Top-K routing)
            if (use_spark) {
                for (int qb = 0; qb < num_q_blocks; ++qb) {
                    const int r0 = qb * bq;
                    const int r1 = std::min(seq_len, r0 + bq);
                    float* dst = q_pool.data() + static_cast<std::size_t>(qb) * head_dim;
                    std::fill(dst, dst + head_dim, 0.0f);
                    for (int r = r0; r < r1; ++r) {
                        const float* qr = Qh + static_cast<std::size_t>(r) * head_dim;
                        for (int d = 0; d < head_dim; ++d) dst[d] += qr[d];
                    }
                    scale_f32(dst, 1.0f / static_cast<float>(r1 - r0), head_dim);
                }
                const float* k_pool_src = (use_sage && cfg.use_smooth_k) ? k_smooth.data() : Kh;
                for (int kb = 0; kb < num_kv_blocks; ++kb) {
                    const int c0 = kb * bkv;
                    const int c1 = std::min(seq_len, c0 + bkv);
                    float* dst = k_pool.data() + static_cast<std::size_t>(kb) * head_dim;
                    std::fill(dst, dst + head_dim, 0.0f);
                    for (int c = c0; c < c1; ++c) {
                        const float* kr = k_pool_src + static_cast<std::size_t>(c) * head_dim;
                        for (int d = 0; d < head_dim; ++d) dst[d] += kr[d];
                    }
                    scale_f32(dst, 1.0f / static_cast<float>(c1 - c0), head_dim);
                }
            }

            std::uint64_t loc_total = 0, loc_att = 0, loc_pvskip = 0;

            // 3. FlashAttention-2 online-softmax outer loop over Q blocks
            for (int qb = 0; qb < num_q_blocks; ++qb) {
                const int q0 = qb * bq;
                const int q_len = std::min(bq, seq_len - q0);

                std::fill(m_row.begin(), m_row.begin() + q_len, -1e30f);
                std::fill(l_row.begin(), l_row.begin() + q_len, 0.0f);
                std::fill(o_tile.begin(), o_tile.begin() + static_cast<std::size_t>(q_len) * head_dim, 0.0f);

                // Select KV blocks (all for dense Flash2/Sage, or Top-K + dense prefix + self-diagonal for Spark)
                selected_blocks.clear();
                loc_total += static_cast<std::uint64_t>(num_kv_blocks);
                if (!use_spark || num_kv_blocks <= cfg.spark_min_blocks) {
                    for (int kb = 0; kb < num_kv_blocks; ++kb) selected_blocks.push_back(kb);
                } else {
                    const float* qp = q_pool.data() + static_cast<std::size_t>(qb) * head_dim;
                    int sparse_cand = 0;
                    for (int kb = 0; kb < num_kv_blocks; ++kb) {
                        // Always attend dense prefix (TEXT/COND_VIDEO/AUDIO) and local self-block
                        if (kb < dense_kv_blocks || kb == qb) {
                            selected_blocks.push_back(kb);
                        } else {
                            const float* kp = k_pool.data() + static_cast<std::size_t>(kb) * head_dim;
                            block_scores[sparse_cand++] = {dot_f32(qp, kp, head_dim), kb};
                        }
                    }
                    const int keep_k = std::min(sparse_cand,
                        std::max(cfg.spark_min_blocks, static_cast<int>(std::ceil(sparse_cand * cfg.spark_keep_ratio))));
                    if (keep_k < sparse_cand) {
                        std::nth_element(block_scores.begin(), block_scores.begin() + keep_k,
                                         block_scores.begin() + sparse_cand,
                                         [](const auto& a, const auto& b) { return a.first > b.first; });
                    }
                    for (int i = 0; i < keep_k; ++i) selected_blocks.push_back(block_scores[i].second);
                    std::sort(selected_blocks.begin(), selected_blocks.end());
                }

                loc_att += static_cast<std::uint64_t>(selected_blocks.size());

                for (int kb : selected_blocks) {
                    const int k0 = kb * bkv;
                    const int k_len = std::min(bkv, seq_len - k0);

                    // Compute QK^T tile (Sage INT8 SDOT or FP32 NEON) + track max for Sparge PV-Skip
                    float block_max_rel = 0.0f;
                    for (int i = 0; i < q_len; ++i) {
                        float row_max = -1e30f;
                        float* s_row = tile_scores.data() + static_cast<std::size_t>(i) * k_len;
                        if (use_sage) {
                            const std::int8_t* qi = q_i8.data() + static_cast<std::size_t>(q0 + i) * head_dim;
                            const float qs = q_scale[q0 + i] * inv_sqrt_d;
                            for (int j = 0; j < k_len; ++j) {
                                const std::int8_t* kj = k_i8.data() + static_cast<std::size_t>(k0 + j) * head_dim;
                                const float s = static_cast<float>(dot_s8(qi, kj, head_dim)) * (qs * k_scale[k0 + j]);
                                s_row[j] = s;
                                if (s > row_max) row_max = s;
                            }
                        } else {
                            const float* qr = Qh + static_cast<std::size_t>(q0 + i) * head_dim;
                            for (int j = 0; j < k_len; ++j) {
                                const float* kr = Kh + static_cast<std::size_t>(k0 + j) * head_dim;
                                const float s = dot_f32(qr, kr, head_dim) * inv_sqrt_d;
                                s_row[j] = s;
                                if (s > row_max) row_max = s;
                            }
                        }
                        const float m_prev = m_row[i];
                        const float m_new = std::max(m_prev, row_max);
                        const float rel = std::exp(row_max - m_new);
                        if (rel > block_max_rel) block_max_rel = rel;
                    }

                    // SpargeAttn PV-Skip: if every row in this tile has exp(tile_max - m_new) < tau, skip P*V!
                    if (use_spark && cfg.sparge_pv_tau > 0.0f && block_max_rel < cfg.sparge_pv_tau) {
                        ++loc_pvskip;
                        continue;
                    }

                    // Online softmax rescale + P*V accumulation
                    for (int i = 0; i < q_len; ++i) {
                        float* s_row = tile_scores.data() + static_cast<std::size_t>(i) * k_len;
                        float tile_max = s_row[0];
                        for (int j = 1; j < k_len; ++j) tile_max = std::max(tile_max, s_row[j]);
                        const float m_prev = m_row[i];
                        const float m_new = std::max(m_prev, tile_max);
                        const float alpha = (m_prev < -1e20f) ? 0.0f : std::exp(m_prev - m_new);

                        float* o_dst = o_tile.data() + static_cast<std::size_t>(i) * head_dim;
                        if (alpha != 1.0f) {
                            scale_f32(o_dst, alpha, head_dim);
                        }
                        float l_tile = 0.0f;
                        for (int j = 0; j < k_len; ++j) {
                            const float p = std::exp(s_row[j] - m_new);
                            l_tile += p;
                            axpy_f32(o_dst, Vh + static_cast<std::size_t>(k0 + j) * head_dim, p, head_dim);
                        }
                        m_row[i] = m_new;
                        l_row[i] = l_row[i] * alpha + l_tile;
                    }
                }

                // Finalize output tile O = o_tile / l_row
                for (int i = 0; i < q_len; ++i) {
                    const float inv_l = (l_row[i] > 1e-12f) ? (1.0f / l_row[i]) : 0.0f;
                    float* src = o_tile.data() + static_cast<std::size_t>(i) * head_dim;
                    float* dst = Oh + static_cast<std::size_t>(q0 + i) * head_dim;
                    for (int d = 0; d < head_dim; ++d) dst[d] = src[d] * inv_l;
                }
            }

            total_blks.fetch_add(loc_total, std::memory_order_relaxed);
            attended_blks.fetch_add(loc_att, std::memory_order_relaxed);
            pv_skipped.fetch_add(loc_pvskip, std::memory_order_relaxed);
        }
    });

    if (stats) {
        stats->total_kv_blocks = total_blks.load();
        stats->attended_kv_blocks = attended_blks.load();
        stats->pv_skipped_blocks = pv_skipped.load();
    }
}

void attention_reference(const float* Q, const float* K, const float* V, float* Out,
                         int heads, int seq_len, int head_dim) {
    AttentionConfig cfg;
    cfg.mode = AttnMode::Flash2;
    cfg.block_q = 64;
    cfg.block_kv = 64;
    attention_neon(Q, K, V, Out, heads, seq_len, head_dim, cfg, nullptr);
}

} // namespace pih3
