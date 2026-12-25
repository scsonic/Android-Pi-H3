#include "pih3/attention.h"
#include "pih3/dtypes.h"
#include "pih3/opencl_runtime.h"
#include "pih3/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace pih3 {
namespace {

// Zero-Barrier, Zero-Local-Memory 3-Pass Adreno 740 FP16 Tiled Attention (D = 128):
// Avoids Adreno local-memory / barrier stalls completely — uses the exact same 1D register-tiled
// M4N2 pattern that achieves 438.9+ GFLOPS on Adreno 740!
// Processes Q in tiles of BQ rows so peak GPU scratch RAM stays < 60 MB even at 1376x768 5s!
const char* kAdrenoAttnFp16Source = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Pass 1: S[h, q, k] = dot(Q[h, q0 + q], KT[h, :, k]) * inv_sqrt_d
// 4 Q-rows x 2 K-cols per thread, lws = {64, 1}, ZERO local memory, ZERO barriers, 100% coalesced KT!
__kernel void attn_qk_m4n2(
    __global const half4* __restrict__ Q_h4,     // [cur_heads, N, 32]
    __global const half4* __restrict__ KT_h4,    // [cur_heads, 32, N]
    __global float*       __restrict__ S,        // [cur_heads, BQ, N]
    const int N, const int q0, const int cur_q, const int BQ, const float inv_sqrt_d)
{
    const int lx = get_local_id(0);              // 0..63
    const int k0 = get_group_id(0) * 128 + lx;
    const int k1 = k0 + 64;
    const int q_loc = get_global_id(1) * 4;      // 0..cur_q-1 (step 4)
    const int h = get_global_id(2);
    if (q_loc >= cur_q || k0 >= N) return;

    const int q1 = min(q_loc + 1, cur_q - 1);
    const int q2 = min(q_loc + 2, cur_q - 1);
    const int q3 = min(q_loc + 3, cur_q - 1);

    const size_t h_base = (size_t)h * (size_t)N * 32;
    __global const half4* qr0 = Q_h4 + h_base + (size_t)(q0 + q_loc) * 32;
    __global const half4* qr1 = Q_h4 + h_base + (size_t)(q0 + q1) * 32;
    __global const half4* qr2 = Q_h4 + h_base + (size_t)(q0 + q2) * 32;
    __global const half4* qr3 = Q_h4 + h_base + (size_t)(q0 + q3) * 32;

    __global const half4* kp0 = KT_h4 + h_base + (size_t)k0;
    __global const half4* kp1 = KT_h4 + h_base + (size_t)min(k1, N - 1);

    half4 a0 = (half4)(0.0h), a1 = (half4)(0.0h), a2 = (half4)(0.0h), a3 = (half4)(0.0h);
    half4 b0 = (half4)(0.0h), b1 = (half4)(0.0h), b2 = (half4)(0.0h), b3 = (half4)(0.0h);

    for (int d4 = 0; d4 < 32; ++d4) {
        const half4 kv0 = kp0[(size_t)d4 * (size_t)N];
        const half4 kv1 = kp1[(size_t)d4 * (size_t)N];
        const half4 qv0 = qr0[d4], qv1 = qr1[d4], qv2 = qr2[d4], qv3 = qr3[d4];
        a0 = mad(qv0, kv0, a0); a1 = mad(qv1, kv0, a1); a2 = mad(qv2, kv0, a2); a3 = mad(qv3, kv0, a3);
        b0 = mad(qv0, kv1, b0); b1 = mad(qv1, kv1, b1); b2 = mad(qv2, kv1, b2); b3 = mad(qv3, kv1, b3);
    }

    const size_t s_base = (size_t)h * (size_t)BQ * (size_t)N;
    S[s_base + (size_t)q_loc * N + k0] = ((float)a0.x + (float)a0.y + (float)a0.z + (float)a0.w) * inv_sqrt_d;
    if (k1 < N) S[s_base + (size_t)q_loc * N + k1] = ((float)b0.x + (float)b0.y + (float)b0.z + (float)b0.w) * inv_sqrt_d;
    if (q_loc + 1 < cur_q) {
        S[s_base + (size_t)(q_loc + 1) * N + k0] = ((float)a1.x + (float)a1.y + (float)a1.z + (float)a1.w) * inv_sqrt_d;
        if (k1 < N) S[s_base + (size_t)(q_loc + 1) * N + k1] = ((float)b1.x + (float)b1.y + (float)b1.z + (float)b1.w) * inv_sqrt_d;
    }
    if (q_loc + 2 < cur_q) {
        S[s_base + (size_t)(q_loc + 2) * N + k0] = ((float)a2.x + (float)a2.y + (float)a2.z + (float)a2.w) * inv_sqrt_d;
        if (k1 < N) S[s_base + (size_t)(q_loc + 2) * N + k1] = ((float)b2.x + (float)b2.y + (float)b2.z + (float)b2.w) * inv_sqrt_d;
    }
    if (q_loc + 3 < cur_q) {
        S[s_base + (size_t)(q_loc + 3) * N + k0] = ((float)a3.x + (float)a3.y + (float)a3.z + (float)a3.w) * inv_sqrt_d;
        if (k1 < N) S[s_base + (size_t)(q_loc + 3) * N + k1] = ((float)b3.x + (float)b3.y + (float)b3.z + (float)b3.w) * inv_sqrt_d;
    }
}

// Pass 2: Row-wise Softmax S[h, q, 0..N-1] (in-place exp) -> FP16 P[h, q, 0..N-1]
// Single native_exp per element + float4 vector loads (2x faster than double-exp!)
__kernel void attn_softmax_f16(
    __global float* __restrict__ S,              // [cur_heads, BQ, N] (overwritten with exp(s-mx))
    __global half*  __restrict__ P,              // [cur_heads, BQ, N]
    const int N, const int cur_q, const int BQ, const int cur_heads)
{
    const int gid = get_global_id(0);
    const int total = cur_q * cur_heads;
    if (gid >= total) return;
    const int h = gid / cur_q;
    const int q = gid % cur_q;

    const size_t off = ((size_t)h * (size_t)BQ + (size_t)q) * (size_t)N;
    __global float* sr = S + off;
    __global half* pr = P + off;

    float mx = -1e30f;
    int k = 0;
    for (; k + 4 <= N; k += 4) {
        float4 v = vload4(0, sr + k);
        mx = fmax(mx, fmax(fmax(v.x, v.y), fmax(v.z, v.w)));
    }
    for (; k < N; ++k) mx = fmax(mx, sr[k]);

    float sum = 0.0f;
    k = 0;
    for (; k + 4 <= N; k += 4) {
        float4 e = native_exp(vload4(0, sr + k) - (float4)(mx));
        vstore4(e, 0, sr + k);
        sum += e.x + e.y + e.z + e.w;
    }
    for (; k < N; ++k) {
        float e = native_exp(sr[k] - mx);
        sr[k] = e;
        sum += e;
    }

    const float inv = (sum > 1e-12f) ? (1.0f / sum) : 0.0f;
    k = 0;
    for (; k + 4 <= N; k += 4) {
        vstore4(convert_half4(vload4(0, sr + k) * inv), 0, pr + k);
    }
    for (; k < N; ++k) pr[k] = (half)(sr[k] * inv);
}

// Pass 3: Out[h, q0 + q, d2] = sum_k P[h, q, k] * V[h, k, d2]
// 4 Q-rows x 1 half2 (2 dims) per thread, lws = {64, 1, 1} (1 full 64-thread Adreno wave = 128 dims!),
// pure hardware FP16 mad(), ZERO local memory, ZERO barriers, 100% coalesced V_h2!
__kernel void attn_pv_m4d2_fp16(
    __global const half*  __restrict__ P,        // [cur_heads, BQ, N]
    __global const half2* __restrict__ V_h2,     // [cur_heads, N, 64]
    __global float2*      __restrict__ Out_f2,   // [cur_heads, N, 64]
    const int N, const int q0, const int cur_q, const int BQ)
{
    const int d2 = get_local_id(0);              // 0..63 (64 threads = 128 dims!)
    const int q_loc = get_global_id(1) * 4;
    const int h = get_global_id(2);
    if (q_loc >= cur_q) return;

    const int q1 = min(q_loc + 1, cur_q - 1);
    const int q2 = min(q_loc + 2, cur_q - 1);
    const int q3 = min(q_loc + 3, cur_q - 1);

    const size_t p_base = (size_t)h * (size_t)BQ * (size_t)N;
    __global const half* pr0 = P + p_base + (size_t)q_loc * N;
    __global const half* pr1 = P + p_base + (size_t)q1 * N;
    __global const half* pr2 = P + p_base + (size_t)q2 * N;
    __global const half* pr3 = P + p_base + (size_t)q3 * N;

    const size_t h_base = (size_t)h * (size_t)N * 64;
    __global const half2* vp = V_h2 + h_base + d2;

    half2 o0 = (half2)(0.0h), o1 = (half2)(0.0h), o2 = (half2)(0.0h), o3 = (half2)(0.0h);
    int k = 0;
    for (; k + 4 <= N; k += 4) {
        const half2 v0 = vp[(size_t)(k + 0) * 64];
        const half2 v1 = vp[(size_t)(k + 1) * 64];
        const half2 v2 = vp[(size_t)(k + 2) * 64];
        const half2 v3 = vp[(size_t)(k + 3) * 64];

        const half4 p0 = vload4(0, pr0 + k);
        o0 = mad((half2)(p0.x), v0, o0); o0 = mad((half2)(p0.y), v1, o0);
        o0 = mad((half2)(p0.z), v2, o0); o0 = mad((half2)(p0.w), v3, o0);

        const half4 p1 = vload4(0, pr1 + k);
        o1 = mad((half2)(p1.x), v0, o1); o1 = mad((half2)(p1.y), v1, o1);
        o1 = mad((half2)(p1.z), v2, o1); o1 = mad((half2)(p1.w), v3, o1);

        const half4 p2 = vload4(0, pr2 + k);
        o2 = mad((half2)(p2.x), v0, o2); o2 = mad((half2)(p2.y), v1, o2);
        o2 = mad((half2)(p2.z), v2, o2); o2 = mad((half2)(p2.w), v3, o2);

        const half4 p3 = vload4(0, pr3 + k);
        o3 = mad((half2)(p3.x), v0, o3); o3 = mad((half2)(p3.y), v1, o3);
        o3 = mad((half2)(p3.z), v2, o3); o3 = mad((half2)(p3.w), v3, o3);
    }
    for (; k < N; ++k) {
        const half2 vv = vp[(size_t)k * 64];
        o0 = mad((half2)(pr0[k]), vv, o0);
        o1 = mad((half2)(pr1[k]), vv, o1);
        o2 = mad((half2)(pr2[k]), vv, o2);
        o3 = mad((half2)(pr3[k]), vv, o3);
    }

    Out_f2[h_base + (size_t)(q0 + q_loc) * 64 + d2] = convert_float2(o0);
    if (q_loc + 1 < cur_q) Out_f2[h_base + (size_t)(q0 + q_loc + 1) * 64 + d2] = convert_float2(o1);
    if (q_loc + 2 < cur_q) Out_f2[h_base + (size_t)(q0 + q_loc + 2) * 64 + d2] = convert_float2(o2);
    if (q_loc + 3 < cur_q) Out_f2[h_base + (size_t)(q0 + q_loc + 3) * 64 + d2] = convert_float2(o3);
}
)CLC";

struct AttnClKernels {
    void* prog = nullptr;
    void* k_qk = nullptr;
    void* k_sm = nullptr;
    void* k_pv = nullptr;
    bool init() {
        auto& rt = OpenCLRuntime::global();
        if (!rt.available()) return false;
        if (k_qk && k_sm && k_pv) return true;
        prog = rt.build_program(kAdrenoAttnFp16Source, "-cl-fast-relaxed-math");
        if (!prog) return false;
        k_qk = rt.create_kernel(prog, "attn_qk_m4n2");
        k_sm = rt.create_kernel(prog, "attn_softmax_f16");
        k_pv = rt.create_kernel(prog, "attn_pv_m4d2_fp16");
        return k_qk && k_sm && k_pv;
    }
};

AttnClKernels& attn_cl() {
    static AttnClKernels k;
    return k;
}

void convert_f32_to_f16_buf(const float* src, fp16_t* dst, std::size_t n) {
    const int chunks = std::max(1, ThreadPool::global().num_threads());
    ThreadPool::global().parallel_for(chunks, [&](int, int c0, int c1) {
        for (int c = c0; c < c1; ++c) {
            const std::size_t i0 = (n * static_cast<std::size_t>(c)) / static_cast<std::size_t>(chunks);
            const std::size_t i1 = (n * static_cast<std::size_t>(c + 1)) / static_cast<std::size_t>(chunks);
            std::size_t i = i0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            __fp16* dp = reinterpret_cast<__fp16*>(dst);
            for (; i + 8 <= i1; i += 8) {
                float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
                float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
                vst1q_f16(dp + i, vcombine_f16(lo, hi));
            }
            for (; i < i1; ++i) dp[i] = static_cast<__fp16>(src[i]);
#else
            for (; i < i1; ++i) dst[i] = f32_to_fp16(src[i]);
#endif
        }
    });
}

constexpr std::uint64_t kClRW = (1ULL << 0);
constexpr std::uint64_t kClWriteOnly = (1ULL << 1);
constexpr std::uint64_t kClReadOnlyCopy = (1ULL << 2) | (1ULL << 5);

} // namespace

bool attention_opencl(const float* Q, const float* K, const float* V, float* Out,
                      int heads, int seq_len, int head_dim,
                      const AttentionConfig& cfg, AttentionStats* stats) {
    if (head_dim != 128) return false;
    // When Spark Sparse is active (Step 2 of 5s videos, seq_len >= 12288), fall back to Spark+Sage NEON which skips ~70% of blocks
    const bool use_spark = !cfg.force_dense &&
                           (seq_len >= cfg.spark_min_rows) &&
                           (cfg.mode == AttnMode::SparkSparse || cfg.mode == AttnMode::SparkSage);
    if (use_spark) return false;

    auto& rt = OpenCLRuntime::global();
    auto& ks = attn_cl();
    if (!ks.init()) return false;

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int head_batch = (seq_len > 16384) ? 4 : 14;
    const int BQ = (seq_len > 16384) ? 64 : 128;

    std::vector<fp16_t> q_f16, kt_f16, v_f16;

    for (int h0 = 0; h0 < heads; h0 += head_batch) {
        const int cur_heads = std::min(head_batch, heads - h0);
        const std::size_t elems = static_cast<std::size_t>(cur_heads) * seq_len * 128;
        const std::size_t head_offset = static_cast<std::size_t>(h0) * seq_len * 128;

        q_f16.resize(elems);
        kt_f16.resize(elems);
        v_f16.resize(elems);
        convert_f32_to_f16_buf(Q + head_offset, q_f16.data(), elems);
        convert_f32_to_f16_buf(V + head_offset, v_f16.data(), elems);
        // Pack K transposed as [cur_heads, 32, seq_len, 4] FP16 (half4[32, N]) for 100% coalesced GPU QK^T!
        ThreadPool::global().parallel_for(cur_heads, [&](int, int lh0, int lh1) {
            for (int lh = lh0; lh < lh1; ++lh) {
                const float* kh = K + static_cast<std::size_t>(h0 + lh) * seq_len * 128;
                fp16_t* kt = kt_f16.data() + static_cast<std::size_t>(lh) * seq_len * 128;
                for (int n = 0; n < seq_len; ++n) {
                    const float* row = kh + static_cast<std::size_t>(n) * 128;
                    for (int d4 = 0; d4 < 32; ++d4) {
                        fp16_t* dst = kt + (static_cast<std::size_t>(d4) * seq_len + n) * 4;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        vst1_f16(reinterpret_cast<__fp16*>(dst), vcvt_f16_f32(vld1q_f32(row + d4 * 4)));
#else
                        for (int j = 0; j < 4; ++j) dst[j] = f32_to_fp16(row[d4 * 4 + j]);
#endif
                    }
                }
            }
        });

        const std::size_t tile_elems = static_cast<std::size_t>(cur_heads) * BQ * seq_len;
        void* b_q = rt.alloc_buffer(elems * 2, kClReadOnlyCopy, q_f16.data());
        void* b_kt = rt.alloc_buffer(elems * 2, kClReadOnlyCopy, kt_f16.data());
        void* b_v = rt.alloc_buffer(elems * 2, kClReadOnlyCopy, v_f16.data());
        void* b_s = rt.alloc_buffer(tile_elems * 4, kClRW);
        void* b_p = rt.alloc_buffer(tile_elems * 2, kClRW);
        void* b_o = rt.alloc_buffer(elems * 4, kClWriteOnly);

        bool ok = (b_q && b_kt && b_v && b_s && b_p && b_o);
        for (int q0 = 0; ok && q0 < seq_len; q0 += BQ) {
            const int cur_q = std::min(BQ, seq_len - q0);

            // Pass 1: QK^T (M4N2, 1D lws={64,1,1})
            rt.set_kernel_arg(ks.k_qk, 0, sizeof(void*), &b_q);
            rt.set_kernel_arg(ks.k_qk, 1, sizeof(void*), &b_kt);
            rt.set_kernel_arg(ks.k_qk, 2, sizeof(void*), &b_s);
            rt.set_kernel_arg(ks.k_qk, 3, sizeof(int), &seq_len);
            rt.set_kernel_arg(ks.k_qk, 4, sizeof(int), &q0);
            rt.set_kernel_arg(ks.k_qk, 5, sizeof(int), &cur_q);
            rt.set_kernel_arg(ks.k_qk, 6, sizeof(int), &BQ);
            rt.set_kernel_arg(ks.k_qk, 7, sizeof(float), &inv_sqrt_d);
            std::size_t lws1[3] = {64, 1, 1};
            std::size_t gws1[3] = {((static_cast<std::size_t>(seq_len) + 127) / 128) * 64,
                                   static_cast<std::size_t>((cur_q + 3) / 4),
                                   static_cast<std::size_t>(cur_heads)};
            ok = rt.enqueue_ndrange(ks.k_qk, 3, gws1, lws1);

            // Pass 2: Softmax -> FP16 P
            if (ok) {
                rt.set_kernel_arg(ks.k_sm, 0, sizeof(void*), &b_s);
                rt.set_kernel_arg(ks.k_sm, 1, sizeof(void*), &b_p);
                rt.set_kernel_arg(ks.k_sm, 2, sizeof(int), &seq_len);
                rt.set_kernel_arg(ks.k_sm, 3, sizeof(int), &cur_q);
                rt.set_kernel_arg(ks.k_sm, 4, sizeof(int), &BQ);
                rt.set_kernel_arg(ks.k_sm, 5, sizeof(int), &cur_heads);
                std::size_t lws2[1] = {64};
                std::size_t gws2[1] = {round_up(static_cast<std::size_t>(cur_q) * cur_heads, 64)};
                ok = rt.enqueue_ndrange(ks.k_sm, 1, gws2, lws2);
            }

            // Pass 3: PV (M4D2 FP16, lws={64,1,1})
            if (ok) {
                rt.set_kernel_arg(ks.k_pv, 0, sizeof(void*), &b_p);
                rt.set_kernel_arg(ks.k_pv, 1, sizeof(void*), &b_v);
                rt.set_kernel_arg(ks.k_pv, 2, sizeof(void*), &b_o);
                rt.set_kernel_arg(ks.k_pv, 3, sizeof(int), &seq_len);
                rt.set_kernel_arg(ks.k_pv, 4, sizeof(int), &q0);
                rt.set_kernel_arg(ks.k_pv, 5, sizeof(int), &cur_q);
                rt.set_kernel_arg(ks.k_pv, 6, sizeof(int), &BQ);
                std::size_t lws3[3] = {64, 1, 1};
                std::size_t gws3[3] = {64, static_cast<std::size_t>((cur_q + 3) / 4), static_cast<std::size_t>(cur_heads)};
                ok = rt.enqueue_ndrange(ks.k_pv, 3, gws3, lws3);
            }
        }

        if (ok) ok = rt.read_buffer(b_o, Out + head_offset, elems * 4, true);

        if (b_q) rt.release_buffer(b_q);
        if (b_kt) rt.release_buffer(b_kt);
        if (b_v) rt.release_buffer(b_v);
        if (b_s) rt.release_buffer(b_s);
        if (b_p) rt.release_buffer(b_p);
        if (b_o) rt.release_buffer(b_o);
        if (!ok) return false;
    }

    if (stats) {
        stats->total_kv_blocks = 0;
        stats->attended_kv_blocks = 0;
        stats->pv_skipped_blocks = 0;
    }
    return true;
}

} // namespace pih3
