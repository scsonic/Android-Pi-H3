#include "pih3/w4a8.h"
#include "pih3/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define PIH3_ARM64 1
#else
#define PIH3_ARM64 0
#endif

namespace pih3 {

void walsh_hadamard_inplace(float* x, int G) noexcept {
    // Iterative radix-2 butterfly Walsh-Hadamard Transform, normalized by 1/sqrt(G)
    for (int len = 1; len < G; len <<= 1) {
        const int step = len << 1;
#if PIH3_ARM64
        if (len >= 4) {
            for (int i = 0; i < G; i += step) {
                for (int j = 0; j < len; j += 4) {
                    float32x4_t u = vld1q_f32(x + i + j);
                    float32x4_t v = vld1q_f32(x + i + j + len);
                    vst1q_f32(x + i + j, vaddq_f32(u, v));
                    vst1q_f32(x + i + j + len, vsubq_f32(u, v));
                }
            }
            continue;
        }
#endif
        for (int i = 0; i < G; i += step) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(G));
#if PIH3_ARM64
    float32x4_t vs = vdupq_n_f32(inv_sqrt_g);
    int i = 0;
    for (; i + 4 <= G; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vs));
    }
    for (; i < G; ++i) x[i] *= inv_sqrt_g;
#else
    for (int i = 0; i < G; ++i) x[i] *= inv_sqrt_g;
#endif
}

void quantize_activations_w4a8(const float* x, int M, int K, const W4A8Weight& w, CodedActivation& out) {
    const int G = w.group_size;
    const int groups = K / G;
    const int rank = (w.lora_down && w.rank > 0) ? w.rank : 0;

    out.M = M;
    out.K = K;
    out.group_size = G;
    out.rank = rank;
    out.q_x.resize(static_cast<std::size_t>(M) * K);
    out.s_x.resize(static_cast<std::size_t>(M) * groups);
    out.lora_t.resize(static_cast<std::size_t>(M) * rank);

    // Pre-decode smooth_scale to FP32 once
    std::vector<float> inv_smooth;
    if (w.smooth_scale) {
        inv_smooth.resize(static_cast<std::size_t>(K));
        for (int k = 0; k < K; ++k) {
            float s = bf16_to_f32(w.smooth_scale[k]);
            inv_smooth[k] = (std::fabs(s) > 1e-8f) ? (1.0f / s) : 1.0f;
        }
    }

    ThreadPool::global().parallel_for(M, [&](int, int m0, int m1) {
        std::vector<float> row_buf(static_cast<std::size_t>(K));
        for (int m = m0; m < m1; ++m) {
            const float* x_row = x + static_cast<std::size_t>(m) * K;
            if (!inv_smooth.empty()) {
                for (int k = 0; k < K; ++k) row_buf[k] = x_row[k] * inv_smooth[k];
            } else {
                std::memcpy(row_buf.data(), x_row, static_cast<std::size_t>(K) * sizeof(float));
            }

            // SVDQuant low-rank branch: lora_t[m, r] = dot(x_s[m], lora_down[r])
            if (rank > 0) {
                float* lt = out.lora_t.data() + static_cast<std::size_t>(m) * rank;
                for (int r = 0; r < rank; ++r) {
                    const bf16_t* ld_row = w.lora_down + static_cast<std::size_t>(r) * K;
                    float sum = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        sum += row_buf[k] * bf16_to_f32(ld_row[k]);
                    }
                    lt[r] = sum;
                }
            }

            std::int8_t* q_dst = out.q_x.data() + static_cast<std::size_t>(m) * K;
            float* s_dst = out.s_x.data() + static_cast<std::size_t>(m) * groups;

            for (int g = 0; g < groups; ++g) {
                float* grp_ptr = row_buf.data() + g * G;
                if (w.use_hadamard) {
                    walsh_hadamard_inplace(grp_ptr, G);
                }
                float max_abs = 0.0f;
#if PIH3_ARM64
                float32x4_t vmax = vdupq_n_f32(0.0f);
                for (int k = 0; k < G; k += 4) {
                    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(grp_ptr + k)));
                }
                max_abs = vmaxvq_f32(vmax);
#else
                for (int k = 0; k < G; ++k) {
                    float a = std::fabs(grp_ptr[k]);
                    if (a > max_abs) max_abs = a;
                }
#endif
                const float scale = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
                const float inv_scale = (max_abs > 1e-8f) ? (127.0f / max_abs) : 0.0f;
                s_dst[g] = scale;

                std::int8_t* qg = q_dst + g * G;
                for (int k = 0; k < G; ++k) {
                    int v = static_cast<int>(std::lrintf(grp_ptr[k] * inv_scale));
                    v = std::max(-127, std::min(127, v));
                    qg[k] = static_cast<std::int8_t>(v);
                }
            }
        }
    });
}

namespace {

// Inner dot product of one group (G elements, multiple of 32) between:
//   q_x : int8_t[G]
//   q_w : uint8_t[G/2] (packed 2's complement signed 4-bit, lo nibble = even k, hi nibble = odd k)
// Uses ARM64 SDOT (vdotq_s32) when available (4x4 = 16 MACs per instruction per vector!)
inline std::int32_t dot_w4a8_group(const std::int8_t* __restrict__ qx, const std::uint8_t* __restrict__ qw, int G) noexcept {
#if PIH3_ARM64 && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    for (int k = 0; k < G; k += 32) {
        // Load 16 packed bytes -> 32 signed 4-bit weights in [-8, +7]
        uint8x16_t packed = vld1q_u8(qw + (k >> 1));
        // Even indices (low nibble): shift left 4 then arithmetic shift right 4 -> signed int8
        int8x16_t w_even = vshrq_n_s8(vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(packed, mask_lo), 4)), 4);
        // Odd indices (high nibble): arithmetic shift right 4 -> signed int8
        int8x16_t w_odd = vshrq_n_s8(vreinterpretq_s8_u8(packed), 4);
        // De-interleave qx[k..k+31] into even and odd elements to match w_even / w_odd directly!
        int8x16x2_t x_eo = vld2q_s8(qx + k);
        acc0 = vdotq_s32(acc0, x_eo.val[0], w_even);
        acc1 = vdotq_s32(acc1, x_eo.val[1], w_odd);
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
#elif PIH3_ARM64
    int32x4_t acc = vdupq_n_s32(0);
    for (int k = 0; k < G; k += 32) {
        uint8x16_t packed = vld1q_u8(qw + (k >> 1));
        int8x16_t w_even = vshrq_n_s8(vreinterpretq_s8_u8(vshlq_n_u8(packed, 4)), 4);
        int8x16_t w_odd = vshrq_n_s8(vreinterpretq_s8_u8(packed), 4);
        int8x16x2_t x_eo = vld2q_s8(qx + k);
        int16x8_t p0 = vmull_s8(vget_low_s8(x_eo.val[0]), vget_low_s8(w_even));
        p0 = vmlal_s8(p0, vget_high_s8(x_eo.val[0]), vget_high_s8(w_even));
        int16x8_t p1 = vmull_s8(vget_low_s8(x_eo.val[1]), vget_low_s8(w_odd));
        p1 = vmlal_s8(p1, vget_high_s8(x_eo.val[1]), vget_high_s8(w_odd));
        acc = vpadalq_s16(acc, p0);
        acc = vpadalq_s16(acc, p1);
    }
    return vaddvq_s32(acc);
#else
    std::int32_t sum = 0;
    for (int k = 0; k < G; k += 2) {
        std::uint8_t b = qw[k >> 1];
        int w0 = static_cast<int>(b & 0x0Fu);
        int w1 = static_cast<int>((b >> 4) & 0x0Fu);
        if (w0 >= 8) w0 -= 16;
        if (w1 >= 8) w1 -= 16;
        sum += static_cast<std::int32_t>(qx[k]) * w0 + static_cast<std::int32_t>(qx[k + 1]) * w1;
    }
    return sum;
#endif
}

// 2-row x 2-col ARMv8.6 i8mm (SMMLA) group dot:
// Computes 2x2 INT32 products (2 activation rows x 2 output weight cols) in ONE vmmlaq_s32 per 8 elements!
// Note: weights are packed 2 nibbles/byte (lo=even, hi=odd); using vzip1q_s8/vzip2q_s8 restores contiguous order
// so we feed straight into vmmlaq_s32 (2x8 x 8x2 -> 2x2 int32x4_t = 32 MACs per single instruction!).
inline void dot_w4a8_group_2m2n_i8mm(const std::int8_t* __restrict__ qx0,
                                     const std::int8_t* __restrict__ qx1,
                                     const std::uint8_t* __restrict__ qw0,
                                     const std::uint8_t* __restrict__ qw1,
                                     int G,
                                     std::int32_t out[4]) noexcept {
#if PIH3_ARM64 && defined(__ARM_FEATURE_MATMUL_INT8)
    int32x4_t acc = vdupq_n_s32(0); // [m0n0, m0n1, m1n0, m1n1]
    for (int k = 0; k < G; k += 16) {
        // Load 8 bytes -> 16 signed 4-bit weights for col n0 and col n1
        uint8x8_t p0 = vld1_u8(qw0 + (k >> 1));
        uint8x8_t p1 = vld1_u8(qw1 + (k >> 1));
        int8x8_t w0_e = vshr_n_s8(vreinterpret_s8_u8(vshl_n_u8(p0, 4)), 4);
        int8x8_t w0_o = vshr_n_s8(vreinterpret_s8_u8(p0), 4);
        int8x8_t w1_e = vshr_n_s8(vreinterpret_s8_u8(vshl_n_u8(p1, 4)), 4);
        int8x8_t w1_o = vshr_n_s8(vreinterpret_s8_u8(p1), 4);

        // Interleave even/odd back into contiguous k..k+15
        int8x8_t w0_lo = vzip1_s8(w0_e, w0_o); // k+0..k+7
        int8x8_t w0_hi = vzip2_s8(w0_e, w0_o); // k+8..k+15
        int8x8_t w1_lo = vzip1_s8(w1_e, w1_o); // k+0..k+7
        int8x8_t w1_hi = vzip2_s8(w1_e, w1_o); // k+8..k+15

        int8x16_t x0 = vld1q_s8(qx0 + k);
        int8x16_t x1 = vld1q_s8(qx1 + k);

        // First 8 elements (k+0..k+7): A = [x0_lo; x1_lo], B = [w0_lo; w1_lo]
        int8x16_t a_lo = vcombine_s8(vget_low_s8(x0), vget_low_s8(x1));
        int8x16_t b_lo = vcombine_s8(w0_lo, w1_lo);
        acc = vmmlaq_s32(acc, a_lo, b_lo);

        // Next 8 elements (k+8..k+15): A = [x0_hi; x1_hi], B = [w0_hi; w1_hi]
        int8x16_t a_hi = vcombine_s8(vget_high_s8(x0), vget_high_s8(x1));
        int8x16_t b_hi = vcombine_s8(w0_hi, w1_hi);
        acc = vmmlaq_s32(acc, a_hi, b_hi);
    }
    vst1q_s32(out, acc);
#else
    out[0] = dot_w4a8_group(qx0, qw0, G);
    out[1] = dot_w4a8_group(qx0, qw1, G);
    out[2] = dot_w4a8_group(qx1, qw0, G);
    out[3] = dot_w4a8_group(qx1, qw1, G);
#endif
}

// 4-row x 2-col tiled group dot (reuses unpacked INT4 weights across 4 activation rows using i8mm SMMLA!)
inline void dot_w4a8_group_4m2n_i8mm(const std::int8_t* __restrict__ qx0,
                                     const std::int8_t* __restrict__ qx1,
                                     const std::int8_t* __restrict__ qx2,
                                     const std::int8_t* __restrict__ qx3,
                                     const std::uint8_t* __restrict__ qw0,
                                     const std::uint8_t* __restrict__ qw1,
                                     int G,
                                     std::int32_t out01[4],
                                     std::int32_t out23[4]) noexcept {
#if PIH3_ARM64 && defined(__ARM_FEATURE_MATMUL_INT8)
    int32x4_t acc01 = vdupq_n_s32(0); // [m0n0, m0n1, m1n0, m1n1]
    int32x4_t acc23 = vdupq_n_s32(0); // [m2n0, m2n1, m3n0, m3n1]
    for (int k = 0; k < G; k += 16) {
        uint8x8_t p0 = vld1_u8(qw0 + (k >> 1));
        uint8x8_t p1 = vld1_u8(qw1 + (k >> 1));
        int8x8_t w0_e = vshr_n_s8(vreinterpret_s8_u8(vshl_n_u8(p0, 4)), 4);
        int8x8_t w0_o = vshr_n_s8(vreinterpret_s8_u8(p0), 4);
        int8x8_t w1_e = vshr_n_s8(vreinterpret_s8_u8(vshl_n_u8(p1, 4)), 4);
        int8x8_t w1_o = vshr_n_s8(vreinterpret_s8_u8(p1), 4);

        int8x16_t b_lo = vcombine_s8(vzip1_s8(w0_e, w0_o), vzip1_s8(w1_e, w1_o));
        int8x16_t b_hi = vcombine_s8(vzip2_s8(w0_e, w0_o), vzip2_s8(w1_e, w1_o));

        int8x16_t x0 = vld1q_s8(qx0 + k);
        int8x16_t x1 = vld1q_s8(qx1 + k);
        int8x16_t x2 = vld1q_s8(qx2 + k);
        int8x16_t x3 = vld1q_s8(qx3 + k);

        acc01 = vmmlaq_s32(acc01, vcombine_s8(vget_low_s8(x0), vget_low_s8(x1)), b_lo);
        acc01 = vmmlaq_s32(acc01, vcombine_s8(vget_high_s8(x0), vget_high_s8(x1)), b_hi);
        acc23 = vmmlaq_s32(acc23, vcombine_s8(vget_low_s8(x2), vget_low_s8(x3)), b_lo);
        acc23 = vmmlaq_s32(acc23, vcombine_s8(vget_high_s8(x2), vget_high_s8(x3)), b_hi);
    }
    vst1q_s32(out01, acc01);
    vst1q_s32(out23, acc23);
#else
    dot_w4a8_group_2m2n_i8mm(qx0, qx1, qw0, qw1, G, out01);
    dot_w4a8_group_2m2n_i8mm(qx2, qx3, qw0, qw1, G, out23);
#endif
}

// 4-row x 1-col tiled group dot (reuses unpacked INT4 weight registers across 4 activation rows!)
inline void dot_w4a8_group_4m(const std::int8_t* __restrict__ qx0,
                              const std::int8_t* __restrict__ qx1,
                              const std::int8_t* __restrict__ qx2,
                              const std::int8_t* __restrict__ qx3,
                              const std::uint8_t* __restrict__ qw,
                              int G,
                              std::int32_t out[4]) noexcept {
#if PIH3_ARM64 && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    for (int k = 0; k < G; k += 32) {
        uint8x16_t packed = vld1q_u8(qw + (k >> 1));
        int8x16_t w_even = vshrq_n_s8(vreinterpretq_s8_u8(vshlq_n_u8(packed, 4)), 4);
        int8x16_t w_odd = vshrq_n_s8(vreinterpretq_s8_u8(packed), 4);

        int8x16x2_t x0 = vld2q_s8(qx0 + k);
        int8x16x2_t x1 = vld2q_s8(qx1 + k);
        int8x16x2_t x2 = vld2q_s8(qx2 + k);
        int8x16x2_t x3 = vld2q_s8(qx3 + k);

        a0 = vdotq_s32(a0, x0.val[0], w_even);
        a0 = vdotq_s32(a0, x0.val[1], w_odd);
        a1 = vdotq_s32(a1, x1.val[0], w_even);
        a1 = vdotq_s32(a1, x1.val[1], w_odd);
        a2 = vdotq_s32(a2, x2.val[0], w_even);
        a2 = vdotq_s32(a2, x2.val[1], w_odd);
        a3 = vdotq_s32(a3, x3.val[0], w_even);
        a3 = vdotq_s32(a3, x3.val[1], w_odd);
    }
    out[0] = vaddvq_s32(a0);
    out[1] = vaddvq_s32(a1);
    out[2] = vaddvq_s32(a2);
    out[3] = vaddvq_s32(a3);
#else
    out[0] = dot_w4a8_group(qx0, qw, G);
    out[1] = dot_w4a8_group(qx1, qw, G);
    out[2] = dot_w4a8_group(qx2, qw, G);
    out[3] = dot_w4a8_group(qx3, qw, G);
#endif
}

inline float silu(float v) noexcept {
    return v / (1.0f + std::exp(-v));
}

} // namespace

void w4a8_gemm_neon(const CodedActivation& x, const W4A8Weight& w, float* y) {
    const int M = x.M;
    const int N = w.N;
    const int K = w.K;
    const int G = w.group_size;
    const int groups = K / G;
    const int rank = (w.lora_up && x.rank > 0) ? x.rank : 0;

    // Parallelize across output channels N (in pairs for ARMv8.6 i8mm 4x2 SMMLA tiling)
    ThreadPool::global().parallel_for((N + 1) / 2, [&](int, int p0, int p1) {
        std::vector<float> ws_row0(static_cast<std::size_t>(groups));
        std::vector<float> ws_row1(static_cast<std::size_t>(groups));
        std::vector<float> lu_row0(static_cast<std::size_t>(rank));
        std::vector<float> lu_row1(static_cast<std::size_t>(rank));

        for (int p = p0; p < p1; ++p) {
            const int n = p * 2;
            const bool has_n1 = (n + 1 < N);
            const std::uint8_t* qw0 = w.q_weight + static_cast<std::size_t>(n) * (K / 2);
            const std::uint8_t* qw1 = has_n1 ? (w.q_weight + static_cast<std::size_t>(n + 1) * (K / 2)) : qw0;
            const fp16_t* ws_src0 = w.w_scale + static_cast<std::size_t>(n) * groups;
            const fp16_t* ws_src1 = has_n1 ? (w.w_scale + static_cast<std::size_t>(n + 1) * groups) : ws_src0;
            for (int g = 0; g < groups; ++g) {
                ws_row0[g] = fp16_to_f32(ws_src0[g]);
                ws_row1[g] = fp16_to_f32(ws_src1[g]);
            }
            if (rank > 0) {
                const bf16_t* lu_src0 = w.lora_up + static_cast<std::size_t>(n) * rank;
                const bf16_t* lu_src1 = has_n1 ? (w.lora_up + static_cast<std::size_t>(n + 1) * rank) : lu_src0;
                for (int r = 0; r < rank; ++r) {
                    lu_row0[r] = bf16_to_f32(lu_src0[r]);
                    lu_row1[r] = bf16_to_f32(lu_src1[r]);
                }
            }
            const float b0 = w.bias ? w.bias[n] : 0.0f;
            const float b1 = (w.bias && has_n1) ? w.bias[n + 1] : 0.0f;

            int m = 0;
            for (; m + 4 <= M; m += 4) {
                float a0[4] = {b0, b0, b0, b0};
                float a1[4] = {b1, b1, b1, b1};
                const std::int8_t* qx0 = x.q_x.data() + static_cast<std::size_t>(m + 0) * K;
                const std::int8_t* qx1 = x.q_x.data() + static_cast<std::size_t>(m + 1) * K;
                const std::int8_t* qx2 = x.q_x.data() + static_cast<std::size_t>(m + 2) * K;
                const std::int8_t* qx3 = x.q_x.data() + static_cast<std::size_t>(m + 3) * K;
                const float* sx0 = x.s_x.data() + static_cast<std::size_t>(m + 0) * groups;
                const float* sx1 = x.s_x.data() + static_cast<std::size_t>(m + 1) * groups;
                const float* sx2 = x.s_x.data() + static_cast<std::size_t>(m + 2) * groups;
                const float* sx3 = x.s_x.data() + static_cast<std::size_t>(m + 3) * groups;

                for (int g = 0; g < groups; ++g) {
                    std::int32_t d01[4], d23[4];
                    dot_w4a8_group_4m2n_i8mm(qx0 + g * G, qx1 + g * G, qx2 + g * G, qx3 + g * G,
                                             qw0 + (g * G) / 2, qw1 + (g * G) / 2, G, d01, d23);
                    const float w0 = ws_row0[g], w1 = ws_row1[g];
                    a0[0] += static_cast<float>(d01[0]) * (sx0[g] * w0);
                    a1[0] += static_cast<float>(d01[1]) * (sx0[g] * w1);
                    a0[1] += static_cast<float>(d01[2]) * (sx1[g] * w0);
                    a1[1] += static_cast<float>(d01[3]) * (sx1[g] * w1);
                    a0[2] += static_cast<float>(d23[0]) * (sx2[g] * w0);
                    a1[2] += static_cast<float>(d23[1]) * (sx2[g] * w1);
                    a0[3] += static_cast<float>(d23[2]) * (sx3[g] * w0);
                    a1[3] += static_cast<float>(d23[3]) * (sx3[g] * w1);
                }
                if (rank > 0) {
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const float* lt = x.lora_t.data() + static_cast<std::size_t>(m + k4) * rank;
                        float s0 = 0.0f, s1 = 0.0f;
                        for (int r = 0; r < rank; ++r) {
                            s0 += lt[r] * lu_row0[r];
                            s1 += lt[r] * lu_row1[r];
                        }
                        a0[k4] += s0;
                        a1[k4] += s1;
                    }
                }
                for (int k4 = 0; k4 < 4; ++k4) {
                    y[static_cast<std::size_t>(m + k4) * N + n] = a0[k4];
                    if (has_n1) y[static_cast<std::size_t>(m + k4) * N + n + 1] = a1[k4];
                }
            }
            for (; m < M; ++m) {
                float acc0 = b0, acc1 = b1;
                const std::int8_t* qx = x.q_x.data() + static_cast<std::size_t>(m) * K;
                const float* sx = x.s_x.data() + static_cast<std::size_t>(m) * groups;
                for (int g = 0; g < groups; ++g) {
                    acc0 += static_cast<float>(dot_w4a8_group(qx + g * G, qw0 + (g * G) / 2, G)) * (sx[g] * ws_row0[g]);
                    if (has_n1)
                        acc1 += static_cast<float>(dot_w4a8_group(qx + g * G, qw1 + (g * G) / 2, G)) * (sx[g] * ws_row1[g]);
                }
                if (rank > 0) {
                    const float* lt = x.lora_t.data() + static_cast<std::size_t>(m) * rank;
                    for (int r = 0; r < rank; ++r) {
                        acc0 += lt[r] * lu_row0[r];
                        if (has_n1) acc1 += lt[r] * lu_row1[r];
                    }
                }
                y[static_cast<std::size_t>(m) * N + n] = acc0;
                if (has_n1) y[static_cast<std::size_t>(m) * N + n + 1] = acc1;
            }
        }
    });
}

void w4a8_swiglu_neon(const CodedActivation& x, const W4A8Weight& w, float* y) {
    const int M = x.M;
    const int H = w.N / 2;
    const int K = w.K;
    const int G = w.group_size;
    const int groups = K / G;
    const int rank = (w.lora_up && x.rank > 0) ? x.rank : 0;

    ThreadPool::global().parallel_for(H, [&](int, int h0, int h1) {
        std::vector<float> ws_gate(static_cast<std::size_t>(groups));
        std::vector<float> ws_up(static_cast<std::size_t>(groups));
        std::vector<float> lu_gate(static_cast<std::size_t>(rank));
        std::vector<float> lu_up(static_cast<std::size_t>(rank));

        for (int h = h0; h < h1; ++h) {
            const std::uint8_t* qw_g = w.q_weight + static_cast<std::size_t>(h) * (K / 2);
            const std::uint8_t* qw_u = w.q_weight + static_cast<std::size_t>(h + H) * (K / 2);
            const fp16_t* ws_g_src = w.w_scale + static_cast<std::size_t>(h) * groups;
            const fp16_t* ws_u_src = w.w_scale + static_cast<std::size_t>(h + H) * groups;
            for (int g = 0; g < groups; ++g) {
                ws_gate[g] = fp16_to_f32(ws_g_src[g]);
                ws_up[g] = fp16_to_f32(ws_u_src[g]);
            }
            if (rank > 0) {
                const bf16_t* lg_src = w.lora_up + static_cast<std::size_t>(h) * rank;
                const bf16_t* lu_src = w.lora_up + static_cast<std::size_t>(h + H) * rank;
                for (int r = 0; r < rank; ++r) {
                    lu_gate[r] = bf16_to_f32(lg_src[r]);
                    lu_up[r] = bf16_to_f32(lu_src[r]);
                }
            }

            int m = 0;
            for (; m + 4 <= M; m += 4) {
                float ag[4] = {0, 0, 0, 0};
                float au[4] = {0, 0, 0, 0};
                const std::int8_t* qx0 = x.q_x.data() + static_cast<std::size_t>(m + 0) * K;
                const std::int8_t* qx1 = x.q_x.data() + static_cast<std::size_t>(m + 1) * K;
                const std::int8_t* qx2 = x.q_x.data() + static_cast<std::size_t>(m + 2) * K;
                const std::int8_t* qx3 = x.q_x.data() + static_cast<std::size_t>(m + 3) * K;
                const float* sx0 = x.s_x.data() + static_cast<std::size_t>(m + 0) * groups;
                const float* sx1 = x.s_x.data() + static_cast<std::size_t>(m + 1) * groups;
                const float* sx2 = x.s_x.data() + static_cast<std::size_t>(m + 2) * groups;
                const float* sx3 = x.s_x.data() + static_cast<std::size_t>(m + 3) * groups;

                for (int g = 0; g < groups; ++g) {
                    std::int32_t dg[4], du[4];
                    dot_w4a8_group_4m(qx0 + g * G, qx1 + g * G, qx2 + g * G, qx3 + g * G,
                                      qw_g + (g * G) / 2, G, dg);
                    dot_w4a8_group_4m(qx0 + g * G, qx1 + g * G, qx2 + g * G, qx3 + g * G,
                                      qw_u + (g * G) / 2, G, du);
                    const float wg = ws_gate[g], wu = ws_up[g];
                    ag[0] += static_cast<float>(dg[0]) * (sx0[g] * wg);
                    ag[1] += static_cast<float>(dg[1]) * (sx1[g] * wg);
                    ag[2] += static_cast<float>(dg[2]) * (sx2[g] * wg);
                    ag[3] += static_cast<float>(dg[3]) * (sx3[g] * wg);
                    au[0] += static_cast<float>(du[0]) * (sx0[g] * wu);
                    au[1] += static_cast<float>(du[1]) * (sx1[g] * wu);
                    au[2] += static_cast<float>(du[2]) * (sx2[g] * wu);
                    au[3] += static_cast<float>(du[3]) * (sx3[g] * wu);
                }
                if (rank > 0) {
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const float* lt = x.lora_t.data() + static_cast<std::size_t>(m + k4) * rank;
                        for (int r = 0; r < rank; ++r) {
                            ag[k4] += lt[r] * lu_gate[r];
                            au[k4] += lt[r] * lu_up[r];
                        }
                    }
                }
                for (int k4 = 0; k4 < 4; ++k4) {
                    y[static_cast<std::size_t>(m + k4) * H + h] = silu(ag[k4]) * au[k4];
                }
            }
            for (; m < M; ++m) {
                float ag = 0.0f, au = 0.0f;
                const std::int8_t* qx = x.q_x.data() + static_cast<std::size_t>(m) * K;
                const float* sx = x.s_x.data() + static_cast<std::size_t>(m) * groups;
                for (int g = 0; g < groups; ++g) {
                    ag += static_cast<float>(dot_w4a8_group(qx + g * G, qw_g + (g * G) / 2, G)) * (sx[g] * ws_gate[g]);
                    au += static_cast<float>(dot_w4a8_group(qx + g * G, qw_u + (g * G) / 2, G)) * (sx[g] * ws_up[g]);
                }
                if (rank > 0) {
                    const float* lt = x.lora_t.data() + static_cast<std::size_t>(m) * rank;
                    for (int r = 0; r < rank; ++r) {
                        ag += lt[r] * lu_gate[r];
                        au += lt[r] * lu_up[r];
                    }
                }
                y[static_cast<std::size_t>(m) * H + h] = silu(ag) * au;
            }
        }
    });
}

void w4a8_gemm_reference(const float* x, int M, const W4A8Weight& w, float* y) {
    const int N = w.N;
    const int K = w.K;
    const int G = w.group_size;
    const int groups = K / G;

    // Dequantize full weight matrix in FP32
    std::vector<float> wf(static_cast<std::size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < groups; ++g) {
            const float s = fp16_to_f32(w.w_scale[static_cast<std::size_t>(n) * groups + g]);
            float* dst = wf.data() + static_cast<std::size_t>(n) * K + g * G;
            const std::uint8_t* src = w.q_weight + static_cast<std::size_t>(n) * (K / 2) + (g * G) / 2;
            for (int k = 0; k < G; k += 2) {
                std::uint8_t b = src[k >> 1];
                int w0 = static_cast<int>(b & 0x0Fu);
                int w1 = static_cast<int>((b >> 4) & 0x0Fu);
                if (w0 >= 8) w0 -= 16;
                if (w1 >= 8) w1 -= 16;
                dst[k] = static_cast<float>(w0) * s;
                dst[k + 1] = static_cast<float>(w1) * s;
            }
            if (w.use_hadamard) {
                walsh_hadamard_inplace(dst, G);
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float sum = w.bias ? w.bias[n] : 0.0f;
            const float* xr = x + static_cast<std::size_t>(m) * K;
            const float* wr = wf.data() + static_cast<std::size_t>(n) * K;
            for (int k = 0; k < K; ++k) sum += xr[k] * wr[k];
            y[static_cast<std::size_t>(m) * N + n] = sum;
        }
    }
}

PackedW4A8Storage quantize_weight_w4a8(const float* w_f32, int N, int K, int group_size, bool use_hadamard) {
    PackedW4A8Storage out;
    out.N = N;
    out.K = K;
    out.group_size = group_size;
    out.use_hadamard = use_hadamard;
    const int groups = K / group_size;
    out.q_weight.resize(static_cast<std::size_t>(N) * (K / 2));
    out.w_scale.resize(static_cast<std::size_t>(N) * groups);

    std::vector<float> buf(static_cast<std::size_t>(group_size));
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < groups; ++g) {
            std::memcpy(buf.data(), w_f32 + static_cast<std::size_t>(n) * K + g * group_size,
                        static_cast<std::size_t>(group_size) * sizeof(float));
            if (use_hadamard) {
                walsh_hadamard_inplace(buf.data(), group_size);
            }
            float max_abs = 0.0f;
            for (float v : buf) max_abs = std::max(max_abs, std::fabs(v));
            const float scale = (max_abs > 1e-8f) ? (max_abs / 7.0f) : 1.0f;
            const float inv_s = (max_abs > 1e-8f) ? (7.0f / max_abs) : 0.0f;
            out.w_scale[static_cast<std::size_t>(n) * groups + g] = f32_to_fp16(scale);
            std::uint8_t* dst = out.q_weight.data() + static_cast<std::size_t>(n) * (K / 2) + (g * group_size) / 2;
            for (int k = 0; k < group_size; k += 2) {
                int q0 = std::max(-8, std::min(7, static_cast<int>(std::lrintf(buf[k] * inv_s))));
                int q1 = std::max(-8, std::min(7, static_cast<int>(std::lrintf(buf[k + 1] * inv_s))));
                dst[k >> 1] = static_cast<std::uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
    return out;
}

} // namespace pih3
