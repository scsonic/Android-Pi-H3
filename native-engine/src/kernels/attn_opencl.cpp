#include "pih3/attention.h"
#include "pih3/opencl_runtime.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace pih3 {
namespace {

// Adreno OpenCL Tiled FlashAttention-2 + Spark Top-K Block-Sparse + Sparge PV-Skip kernel:
// Zero N x N score matrix in global DRAM; each work-item owns one (head, query_row) and streams
// only the selected Top-K KV blocks in online-softmax order.
const char* kFlashSparkCLSource = R"CLC(
__kernel void flash_spark_attn(
    __global const float* __restrict__ Q,        // [heads, N, D]
    __global const float* __restrict__ K,        // [heads, N, D]
    __global const float* __restrict__ V,        // [heads, N, D]
    __global const int* __restrict__ block_list, // [heads, num_q_blocks, max_sel] (-1 terminated)
    __global float* __restrict__ Out,            // [heads, N, D]
    const int heads,
    const int N,
    const int D,
    const int block_q,
    const int block_kv,
    const int max_sel,
    const float inv_sqrt_d,
    const float pv_skip_tau)
{
    const int q_idx = get_global_id(0);
    const int h = get_global_id(1);
    if (q_idx >= N || h >= heads) return;

    const int qb = q_idx / block_q;
    const int num_q_blocks = (N + block_q - 1) / block_q;
    const int head_off = h * N * D;
    __global const float* q_row = Q + head_off + q_idx * D;
    __global const int* sel = block_list + (h * num_q_blocks + qb) * max_sel;

    // Register accumulator for D <= 128 (MiniMax-H3 uses D = 128)
    float o_acc[128];
    for (int d = 0; d < D; ++d) o_acc[d] = 0.0f;

    float m_cur = -1e30f;
    float l_cur = 0.0f;

    for (int s_idx = 0; s_idx < max_sel; ++s_idx) {
        const int kb = sel[s_idx];
        if (kb < 0) break;
        const int k0 = kb * block_kv;
        const int k_len = min(block_kv, N - k0);

        float scores[64];
        float tile_max = -1e30f;
        for (int j = 0; j < k_len; ++j) {
            __global const float* k_row = K + head_off + (k0 + j) * D;
            float4 dot4 = (float4)(0.0f);
            for (int d = 0; d < D; d += 4) {
                dot4 += vload4(0, q_row + d) * vload4(0, k_row + d);
            }
            float sc = (dot4.s0 + dot4.s1 + dot4.s2 + dot4.s3) * inv_sqrt_d;
            scores[j] = sc;
            tile_max = fmax(tile_max, sc);
        }

        const float m_new = fmax(m_cur, tile_max);
        // SpargeAttn PV-Skip on GPU: skip V loads if tile contributes < tau
        if (pv_skip_tau > 0.0f && native_exp(tile_max - m_new) < pv_skip_tau) {
            continue;
        }

        const float alpha = (m_cur < -1e20f) ? 0.0f : native_exp(m_cur - m_new);
        if (alpha != 1.0f) {
            for (int d = 0; d < D; ++d) o_acc[d] *= alpha;
        }
        float l_tile = 0.0f;
        for (int j = 0; j < k_len; ++j) {
            const float p = native_exp(scores[j] - m_new);
            l_tile += p;
            __global const float* v_row = V + head_off + (k0 + j) * D;
            for (int d = 0; d < D; ++d) {
                o_acc[d] = fma(p, v_row[d], o_acc[d]);
            }
        }
        m_cur = m_new;
        l_cur = l_cur * alpha + l_tile;
    }

    const float inv_l = (l_cur > 1e-12f) ? (1.0f / l_cur) : 0.0f;
    __global float* out_row = Out + head_off + q_idx * D;
    for (int d = 0; d < D; ++d) {
        out_row[d] = o_acc[d] * inv_l;
    }
}
)CLC";

struct AttnClKernels {
    void* prog = nullptr;
    void* k_attn = nullptr;
    bool init() {
        auto& rt = OpenCLRuntime::global();
        if (!rt.available()) return false;
        if (k_attn) return true;
        prog = rt.build_program(kFlashSparkCLSource, "-cl-fast-relaxed-math");
        if (!prog) return false;
        k_attn = rt.create_kernel(prog, "flash_spark_attn");
        return k_attn != nullptr;
    }
};

AttnClKernels& attn_cl() {
    static AttnClKernels k;
    return k;
}

constexpr std::uint64_t kClReadOnlyCopy = (1ULL << 2) | (1ULL << 5);
constexpr std::uint64_t kClWriteOnly = (1ULL << 1);

} // namespace

bool attention_opencl(const float* Q, const float* K, const float* V, float* Out,
                      int heads, int seq_len, int head_dim,
                      const AttentionConfig& cfg, AttentionStats* stats) {
    if (head_dim > 128 || cfg.block_kv > 64) return false;
    auto& rt = OpenCLRuntime::global();
    auto& ks = attn_cl();
    if (!ks.init()) return false;

    const int bq = std::min(64, std::max(16, cfg.block_q));
    const int bkv = std::min(64, std::max(16, cfg.block_kv));
    const int num_q_blocks = (seq_len + bq - 1) / bq;
    const int num_kv_blocks = (seq_len + bkv - 1) / bkv;
    const bool use_spark = (cfg.mode == AttnMode::SparkSparse || cfg.mode == AttnMode::SparkSage);
    const int dense_kv_blocks = (cfg.dense_prefix_tokens + bkv - 1) / bkv;
    const int max_sel = num_kv_blocks;

    // Build Spark Top-K block routing table on CPU (tiny O(N/B)^2 metadata)
    std::vector<int> block_list(static_cast<std::size_t>(heads) * num_q_blocks * max_sel, -1);
    std::uint64_t total_blks = 0, att_blks = 0;

    for (int h = 0; h < heads; ++h) {
        const float* Qh = Q + static_cast<std::size_t>(h) * seq_len * head_dim;
        const float* Kh = K + static_cast<std::size_t>(h) * seq_len * head_dim;
        std::vector<float> qp(static_cast<std::size_t>(num_q_blocks) * head_dim, 0.0f);
        std::vector<float> kp(static_cast<std::size_t>(num_kv_blocks) * head_dim, 0.0f);
        if (use_spark) {
            for (int qb = 0; qb < num_q_blocks; ++qb) {
                int r0 = qb * bq, r1 = std::min(seq_len, r0 + bq);
                float inv = 1.0f / static_cast<float>(r1 - r0);
                for (int r = r0; r < r1; ++r)
                    for (int d = 0; d < head_dim; ++d) qp[qb * head_dim + d] += Qh[r * head_dim + d] * inv;
            }
            for (int kb = 0; kb < num_kv_blocks; ++kb) {
                int c0 = kb * bkv, c1 = std::min(seq_len, c0 + bkv);
                float inv = 1.0f / static_cast<float>(c1 - c0);
                for (int c = c0; c < c1; ++c)
                    for (int d = 0; d < head_dim; ++d) kp[kb * head_dim + d] += Kh[c * head_dim + d] * inv;
            }
        }
        std::vector<std::pair<float, int>> sc(static_cast<std::size_t>(num_kv_blocks));
        for (int qb = 0; qb < num_q_blocks; ++qb) {
            int* dst = block_list.data() + (static_cast<std::size_t>(h) * num_q_blocks + qb) * max_sel;
            total_blks += static_cast<std::uint64_t>(num_kv_blocks);
            int cnt = 0;
            if (!use_spark || num_kv_blocks <= cfg.spark_min_blocks) {
                for (int kb = 0; kb < num_kv_blocks; ++kb) dst[cnt++] = kb;
            } else {
                int cand = 0;
                for (int kb = 0; kb < num_kv_blocks; ++kb) {
                    if (kb < dense_kv_blocks || kb == qb) {
                        dst[cnt++] = kb;
                    } else {
                        float s = 0.0f;
                        for (int d = 0; d < head_dim; ++d) s += qp[qb * head_dim + d] * kp[kb * head_dim + d];
                        sc[cand++] = {s, kb};
                    }
                }
                int keep = std::min(cand, std::max(cfg.spark_min_blocks,
                    static_cast<int>(std::ceil(cand * cfg.spark_keep_ratio))));
                if (keep < cand) {
                    std::nth_element(sc.begin(), sc.begin() + keep, sc.begin() + cand,
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (int i = 0; i < keep; ++i) dst[cnt++] = sc[i].second;
                std::sort(dst, dst + cnt);
            }
            att_blks += static_cast<std::uint64_t>(cnt);
        }
    }

    const std::size_t qkv_bytes = static_cast<std::size_t>(heads) * seq_len * head_dim * sizeof(float);
    void* b_q = rt.alloc_buffer(qkv_bytes, kClReadOnlyCopy, const_cast<float*>(Q));
    void* b_k = rt.alloc_buffer(qkv_bytes, kClReadOnlyCopy, const_cast<float*>(K));
    void* b_v = rt.alloc_buffer(qkv_bytes, kClReadOnlyCopy, const_cast<float*>(V));
    void* b_bl = rt.alloc_buffer(block_list.size() * sizeof(int), kClReadOnlyCopy, block_list.data());
    void* b_o = rt.alloc_buffer(qkv_bytes, kClWriteOnly);

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float pv_tau = use_spark ? cfg.sparge_pv_tau : 0.0f;

    bool ok = b_q && b_k && b_v && b_bl && b_o;
    if (ok) {
        rt.set_kernel_arg(ks.k_attn, 0, sizeof(void*), &b_q);
        rt.set_kernel_arg(ks.k_attn, 1, sizeof(void*), &b_k);
        rt.set_kernel_arg(ks.k_attn, 2, sizeof(void*), &b_v);
        rt.set_kernel_arg(ks.k_attn, 3, sizeof(void*), &b_bl);
        rt.set_kernel_arg(ks.k_attn, 4, sizeof(void*), &b_o);
        rt.set_kernel_arg(ks.k_attn, 5, sizeof(int), &heads);
        rt.set_kernel_arg(ks.k_attn, 6, sizeof(int), &seq_len);
        rt.set_kernel_arg(ks.k_attn, 7, sizeof(int), &head_dim);
        rt.set_kernel_arg(ks.k_attn, 8, sizeof(int), &bq);
        rt.set_kernel_arg(ks.k_attn, 9, sizeof(int), &bkv);
        rt.set_kernel_arg(ks.k_attn, 10, sizeof(int), &max_sel);
        rt.set_kernel_arg(ks.k_attn, 11, sizeof(float), &inv_sqrt_d);
        rt.set_kernel_arg(ks.k_attn, 12, sizeof(float), &pv_tau);

        std::size_t gsize[2] = {round_up(static_cast<std::size_t>(seq_len), 16), static_cast<std::size_t>(heads)};
        std::size_t lsize[2] = {16, 1};
        ok = rt.enqueue_ndrange(ks.k_attn, 2, gsize, lsize);
        if (ok) {
            rt.finish();
            ok = rt.read_buffer(b_o, Out, qkv_bytes, true);
        }
    }

    rt.release_buffer(b_q);
    rt.release_buffer(b_k);
    rt.release_buffer(b_v);
    rt.release_buffer(b_bl);
    rt.release_buffer(b_o);

    if (stats) {
        stats->total_kv_blocks = total_blks;
        stats->attended_kv_blocks = att_blks;
        stats->pv_skipped_blocks = 0;
    }
    return ok;
}

} // namespace pih3
