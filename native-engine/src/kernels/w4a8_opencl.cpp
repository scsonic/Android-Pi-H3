#include "pih3/opencl_runtime.h"
#include "pih3/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <vector>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace pih3 {
namespace {

// Adreno-optimized W4A8 GEMM + Fused Dual-SwiGLU OpenCL C kernels:
// - Uses persistent cached cl_mem buffers for weights & reusable scratch buffers for activations/output
//   so repeated calls & RingFeeder slots pay ZERO clCreateBuffer allocation overhead!
// - 4x4 register tiling per work-item with 8-wide K unrolling + FP32 per-group scaling (zero FP16 overflow).
const char* kW4A8OpenCLSource = R"CLC(
inline float fp16_bits_to_f32(ushort h) {
    return vload_half(0, (__private half*)&h);
}

inline int unpack_s4_lo(uchar b) {
    int v = (int)(b & 0x0Fu);
    return (v >= 8) ? (v - 16) : v;
}

inline int unpack_s4_hi(uchar b) {
    int v = (int)((b >> 4) & 0x0Fu);
    return (v >= 8) ? (v - 16) : v;
}

__kernel void w4a8_gemm_4x4(
    __global const char* __restrict__ q_x,       // [M, K]
    __global const float* __restrict__ s_x,      // [M, groups]
    __global const uchar* __restrict__ q_w,      // [N, K/2]
    __global const ushort* __restrict__ w_scale, // [N, groups] FP16 bits
    __global float* __restrict__ y,              // [M, N]
    const int M,
    const int N,
    const int K,
    const int G)
{
    const int n0 = get_global_id(0) * 4;
    const int m0 = get_global_id(1) * 4;
    if (n0 >= N || m0 >= M) return;

    const int groups = K / G;
    const int halfK = K >> 1;
    const int n_cnt = min(4, N - n0);

    float4 acc0 = (float4)(0.0f);
    float4 acc1 = (float4)(0.0f);
    float4 acc2 = (float4)(0.0f);
    float4 acc3 = (float4)(0.0f);

    for (int g = 0; g < groups; ++g) {
        const int k_base = g * G;
        const int kw_base = k_base >> 1;

        float4 ws = (float4)(
            (n0 + 0 < N) ? fp16_bits_to_f32(w_scale[(n0 + 0) * groups + g]) : 0.0f,
            (n0 + 1 < N) ? fp16_bits_to_f32(w_scale[(n0 + 1) * groups + g]) : 0.0f,
            (n0 + 2 < N) ? fp16_bits_to_f32(w_scale[(n0 + 2) * groups + g]) : 0.0f,
            (n0 + 3 < N) ? fp16_bits_to_f32(w_scale[(n0 + 3) * groups + g]) : 0.0f
        );

        int4 d0 = (int4)(0), d1 = (int4)(0), d2 = (int4)(0), d3 = (int4)(0);

        for (int k = 0; k < G; k += 8) {
            const int kb = k_base + k;
            const int wb = kw_base + (k >> 1);

            uchar4 wb0 = (n0 + 0 < N) ? vload4(0, q_w + (n0 + 0) * halfK + wb) : (uchar4)(0);
            uchar4 wb1 = (n0 + 1 < N) ? vload4(0, q_w + (n0 + 1) * halfK + wb) : (uchar4)(0);
            uchar4 wb2 = (n0 + 2 < N) ? vload4(0, q_w + (n0 + 2) * halfK + wb) : (uchar4)(0);
            uchar4 wb3 = (n0 + 3 < N) ? vload4(0, q_w + (n0 + 3) * halfK + wb) : (uchar4)(0);

            int4 w0_lo = (int4)(unpack_s4_lo(wb0.s0), unpack_s4_hi(wb0.s0), unpack_s4_lo(wb0.s1), unpack_s4_hi(wb0.s1));
            int4 w0_hi = (int4)(unpack_s4_lo(wb0.s2), unpack_s4_hi(wb0.s2), unpack_s4_lo(wb0.s3), unpack_s4_hi(wb0.s3));
            int4 w1_lo = (int4)(unpack_s4_lo(wb1.s0), unpack_s4_hi(wb1.s0), unpack_s4_lo(wb1.s1), unpack_s4_hi(wb1.s1));
            int4 w1_hi = (int4)(unpack_s4_lo(wb1.s2), unpack_s4_hi(wb1.s2), unpack_s4_lo(wb1.s3), unpack_s4_hi(wb1.s3));
            int4 w2_lo = (int4)(unpack_s4_lo(wb2.s0), unpack_s4_hi(wb2.s0), unpack_s4_lo(wb2.s1), unpack_s4_hi(wb2.s1));
            int4 w2_hi = (int4)(unpack_s4_lo(wb2.s2), unpack_s4_hi(wb2.s2), unpack_s4_lo(wb2.s3), unpack_s4_hi(wb2.s3));
            int4 w3_lo = (int4)(unpack_s4_lo(wb3.s0), unpack_s4_hi(wb3.s0), unpack_s4_lo(wb3.s1), unpack_s4_hi(wb3.s1));
            int4 w3_hi = (int4)(unpack_s4_lo(wb3.s2), unpack_s4_hi(wb3.s2), unpack_s4_lo(wb3.s3), unpack_s4_hi(wb3.s3));

            #define ACC_ROW(IDX, DVAR) \
            if (m0 + IDX < M) { \
                char8 xv = vload8(0, q_x + (m0 + IDX) * K + kb); \
                int4 xl = convert_int4(xv.lo); \
                int4 xh = convert_int4(xv.hi); \
                int4 p0 = xl * w0_lo + xh * w0_hi; \
                int4 p1 = xl * w1_lo + xh * w1_hi; \
                int4 p2 = xl * w2_lo + xh * w2_hi; \
                int4 p3 = xl * w3_lo + xh * w3_hi; \
                DVAR.s0 += p0.s0 + p0.s1 + p0.s2 + p0.s3; \
                DVAR.s1 += p1.s0 + p1.s1 + p1.s2 + p1.s3; \
                DVAR.s2 += p2.s0 + p2.s1 + p2.s2 + p2.s3; \
                DVAR.s3 += p3.s0 + p3.s1 + p3.s2 + p3.s3; \
            }
            ACC_ROW(0, d0);
            ACC_ROW(1, d1);
            ACC_ROW(2, d2);
            ACC_ROW(3, d3);
            #undef ACC_ROW
        }

        if (m0 + 0 < M) acc0 += convert_float4(d0) * (ws * s_x[(m0 + 0) * groups + g]);
        if (m0 + 1 < M) acc1 += convert_float4(d1) * (ws * s_x[(m0 + 1) * groups + g]);
        if (m0 + 2 < M) acc2 += convert_float4(d2) * (ws * s_x[(m0 + 2) * groups + g]);
        if (m0 + 3 < M) acc3 += convert_float4(d3) * (ws * s_x[(m0 + 3) * groups + g]);
    }

    #define STORE_ROW(IDX, AVAR) \
    if (m0 + IDX < M) { \
        if (n_cnt > 0) y[(m0 + IDX) * N + n0 + 0] = AVAR.s0; \
        if (n_cnt > 1) y[(m0 + IDX) * N + n0 + 1] = AVAR.s1; \
        if (n_cnt > 2) y[(m0 + IDX) * N + n0 + 2] = AVAR.s2; \
        if (n_cnt > 3) y[(m0 + IDX) * N + n0 + 3] = AVAR.s3; \
    }
    STORE_ROW(0, acc0);
    STORE_ROW(1, acc1);
    STORE_ROW(2, acc2);
    STORE_ROW(3, acc3);
    #undef STORE_ROW
}

__kernel void w4a8_swiglu_2x2(
    __global const char* __restrict__ q_x,
    __global const float* __restrict__ s_x,
    __global const uchar* __restrict__ q_w,
    __global const ushort* __restrict__ w_scale,
    __global float* __restrict__ y,
    const int M,
    const int H,
    const int K,
    const int G)
{
    const int h = get_global_id(0);
    const int m = get_global_id(1);
    if (h >= H || m >= M) return;

    const int groups = K / G;
    const int halfK = K >> 1;
    float acc_g = 0.0f, acc_u = 0.0f;

    for (int g = 0; g < groups; ++g) {
        const int kb = g * G;
        const int wb = kb >> 1;
        const float sx = s_x[m * groups + g];
        const float wg = fp16_bits_to_f32(w_scale[h * groups + g]);
        const float wu = fp16_bits_to_f32(w_scale[(h + H) * groups + g]);
        int dg = 0, du = 0;
        for (int k = 0; k < G; k += 8) {
            char8 xv = vload8(0, q_x + m * K + kb + k);
            int4 xl = convert_int4(xv.lo);
            int4 xh = convert_int4(xv.hi);

            uchar4 bg = vload4(0, q_w + h * halfK + wb + (k >> 1));
            int4 gl = (int4)(unpack_s4_lo(bg.s0), unpack_s4_hi(bg.s0), unpack_s4_lo(bg.s1), unpack_s4_hi(bg.s1));
            int4 gh = (int4)(unpack_s4_lo(bg.s2), unpack_s4_hi(bg.s2), unpack_s4_lo(bg.s3), unpack_s4_hi(bg.s3));
            int4 pg = xl * gl + xh * gh;
            dg += pg.s0 + pg.s1 + pg.s2 + pg.s3;

            uchar4 bu = vload4(0, q_w + (h + H) * halfK + wb + (k >> 1));
            int4 ul = (int4)(unpack_s4_lo(bu.s0), unpack_s4_hi(bu.s0), unpack_s4_lo(bu.s1), unpack_s4_hi(bu.s1));
            int4 uh = (int4)(unpack_s4_lo(bu.s2), unpack_s4_hi(bu.s2), unpack_s4_lo(bu.s3), unpack_s4_hi(bu.s3));
            int4 pu = xl * ul + xh * uh;
            du += pu.s0 + pu.s1 + pu.s2 + pu.s3;
        }
        acc_g += (float)dg * (sx * wg);
        acc_u += (float)du * (sx * wu);
    }
    const float gate_silu = acc_g / (1.0f + native_exp(-acc_g));
    y[m * H + h] = gate_silu * acc_u;
}
)CLC";

constexpr std::uint64_t kClReadOnly = (1ULL << 2);
constexpr std::uint64_t kClWriteOnly = (1ULL << 1);

struct ReusableBuf {
    void* mem = nullptr;
    std::size_t cap = 0;
    const void* last_host_ptr = nullptr;
    std::size_t last_bytes = 0;

    void* ensure(OpenCLRuntime& rt, std::size_t bytes, std::uint64_t flags) {
        if (cap < bytes || !mem) {
            if (mem) rt.release_buffer(mem);
            mem = rt.alloc_buffer(bytes, flags, nullptr);
            cap = mem ? bytes : 0;
            last_host_ptr = nullptr;
            last_bytes = 0;
        }
        return mem;
    }

    bool upload_if_changed(OpenCLRuntime& rt, const void* src, std::size_t bytes, std::uint64_t flags) {
        if (!ensure(rt, bytes, flags)) return false;
        if (last_host_ptr == src && last_bytes == bytes) return true;
        if (!rt.write_buffer(mem, src, bytes, false)) return false;
        last_host_ptr = src;
        last_bytes = bytes;
        return true;
    }
};

struct W4A8ClState {
    std::mutex mu;
    void* prog = nullptr;
    void* k_gemm = nullptr;
    void* k_swiglu = nullptr;
    ReusableBuf b_qx, b_sx, b_qw, b_ws, b_y;

    bool init() {
        auto& rt = OpenCLRuntime::global();
        if (!rt.available()) return false;
        if (k_gemm && k_swiglu) return true;
        prog = rt.build_program(kW4A8OpenCLSource, "-cl-fast-relaxed-math");
        if (!prog) return false;
        k_gemm = rt.create_kernel(prog, "w4a8_gemm_4x4");
        k_swiglu = rt.create_kernel(prog, "w4a8_swiglu_2x2");
        return k_gemm != nullptr && k_swiglu != nullptr;
    }
};

W4A8ClState& cl_state() {
    static W4A8ClState s;
    return s;
}

} // namespace

bool w4a8_gemm_opencl(const CodedActivation& x, const W4A8Weight& w, float* y) {
    auto& rt = OpenCLRuntime::global();
    auto& st = cl_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.init()) return false;

    const int M = x.M, N = w.N, K = w.K, G = w.group_size;
    const std::size_t qw_bytes = static_cast<std::size_t>(N) * (K / 2);
    const std::size_t ws_bytes = static_cast<std::size_t>(N) * (K / G) * sizeof(fp16_t);
    const std::size_t y_bytes = static_cast<std::size_t>(M) * N * sizeof(float);

    bool ok = true;
    ok &= (st.b_qx.ensure(rt, x.q_x.size(), kClReadOnly) != nullptr) &&
          rt.write_buffer(st.b_qx.mem, x.q_x.data(), x.q_x.size(), false);
    ok &= (st.b_sx.ensure(rt, x.s_x.size() * sizeof(float), kClReadOnly) != nullptr) &&
          rt.write_buffer(st.b_sx.mem, x.s_x.data(), x.s_x.size() * sizeof(float), false);
    ok &= st.b_qw.upload_if_changed(rt, w.q_weight, qw_bytes, kClReadOnly);
    ok &= st.b_ws.upload_if_changed(rt, w.w_scale, ws_bytes, kClReadOnly);
    ok &= (st.b_y.ensure(rt, y_bytes, kClWriteOnly) != nullptr);

    if (ok) {
        rt.set_kernel_arg(st.k_gemm, 0, sizeof(void*), &st.b_qx.mem);
        rt.set_kernel_arg(st.k_gemm, 1, sizeof(void*), &st.b_sx.mem);
        rt.set_kernel_arg(st.k_gemm, 2, sizeof(void*), &st.b_qw.mem);
        rt.set_kernel_arg(st.k_gemm, 3, sizeof(void*), &st.b_ws.mem);
        rt.set_kernel_arg(st.k_gemm, 4, sizeof(void*), &st.b_y.mem);
        rt.set_kernel_arg(st.k_gemm, 5, sizeof(int), &M);
        rt.set_kernel_arg(st.k_gemm, 6, sizeof(int), &N);
        rt.set_kernel_arg(st.k_gemm, 7, sizeof(int), &K);
        rt.set_kernel_arg(st.k_gemm, 8, sizeof(int), &G);

        std::size_t gsize[2] = {
            round_up(static_cast<std::size_t>((N + 3) / 4), 16),
            round_up(static_cast<std::size_t>((M + 3) / 4), 8),
        };
        std::size_t lsize[2] = {16, 8};
        ok = rt.enqueue_ndrange(st.k_gemm, 2, gsize, lsize);
        if (ok) {
            ok = rt.read_buffer(st.b_y.mem, y, y_bytes, true);
        }
    }

    if (ok && (w.bias || (w.lora_up && x.rank > 0))) {
        const int rank = (w.lora_up && x.rank > 0) ? x.rank : 0;
        // Run NEON-vectorized epilogue on the GPU worker thread directly (do NOT touch ThreadPool::global()
        // because HybridHetero runs w4a8_gemm_neon on ThreadPool::global() concurrently!).
        for (int n = 0; n < N; ++n) {
            const float b_val = w.bias ? w.bias[n] : 0.0f;
            const bf16_t* lu = rank > 0 ? (w.lora_up + static_cast<std::size_t>(n) * rank) : nullptr;
            for (int m = 0; m < M; ++m) {
                float add = b_val;
                if (rank > 0) {
                    const float* lt = x.lora_t.data() + static_cast<std::size_t>(m) * rank;
#if defined(__aarch64__) || defined(_M_ARM64)
                    float32x4_t acc0 = vdupq_n_f32(0.0f);
                    float32x4_t acc1 = vdupq_n_f32(0.0f);
                    int r = 0;
                    for (; r + 8 <= rank; r += 8) {
                        uint16x8_t bv = vld1q_u16(lu + r);
                        uint32x4_t lo = vshlq_n_u32(vmovl_u16(vget_low_u16(bv)), 16);
                        uint32x4_t hi = vshlq_n_u32(vmovl_u16(vget_high_u16(bv)), 16);
                        acc0 = vfmaq_f32(acc0, vld1q_f32(lt + r), vreinterpretq_f32_u32(lo));
                        acc1 = vfmaq_f32(acc1, vld1q_f32(lt + r + 4), vreinterpretq_f32_u32(hi));
                    }
                    add += vaddvq_f32(vaddq_f32(acc0, acc1));
                    for (; r < rank; ++r) add += lt[r] * bf16_to_f32(lu[r]);
#else
                    for (int r = 0; r < rank; ++r) add += lt[r] * bf16_to_f32(lu[r]);
#endif
                }
                y[static_cast<std::size_t>(m) * N + n] += add;
            }
        }
    }
    return ok;
}

bool w4a8_swiglu_opencl(const CodedActivation& x, const W4A8Weight& w, float* y) {
    if (w.lora_up && x.rank > 0) {
        // Preserve SVDQuant rank-32 branch before SwiGLU activation
        std::vector<float> full_gu(static_cast<std::size_t>(x.M) * w.N);
        if (!w4a8_gemm_opencl(x, w, full_gu.data())) return false;
        const int H = w.N / 2;
        ThreadPool::global().parallel_for(x.M, [&](int, int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                const float* sr = full_gu.data() + static_cast<std::size_t>(m) * w.N;
                float* dr = y + static_cast<std::size_t>(m) * H;
                for (int h = 0; h < H; ++h) {
                    const float g = sr[h];
                    dr[h] = (g / (1.0f + std::exp(-g))) * sr[h + H];
                }
            }
        });
        return true;
    }
    auto& rt = OpenCLRuntime::global();
    auto& st = cl_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.init()) return false;

    const int M = x.M, H = w.N / 2, K = w.K, G = w.group_size;
    const std::size_t qw_bytes = static_cast<std::size_t>(w.N) * (K / 2);
    const std::size_t ws_bytes = static_cast<std::size_t>(w.N) * (K / G) * sizeof(fp16_t);
    const std::size_t y_bytes = static_cast<std::size_t>(M) * H * sizeof(float);

    bool ok = true;
    ok &= (st.b_qx.ensure(rt, x.q_x.size(), kClReadOnly) != nullptr) &&
          rt.write_buffer(st.b_qx.mem, x.q_x.data(), x.q_x.size(), false);
    ok &= (st.b_sx.ensure(rt, x.s_x.size() * sizeof(float), kClReadOnly) != nullptr) &&
          rt.write_buffer(st.b_sx.mem, x.s_x.data(), x.s_x.size() * sizeof(float), false);
    ok &= st.b_qw.upload_if_changed(rt, w.q_weight, qw_bytes, kClReadOnly);
    ok &= st.b_ws.upload_if_changed(rt, w.w_scale, ws_bytes, kClReadOnly);
    ok &= (st.b_y.ensure(rt, y_bytes, kClWriteOnly) != nullptr);

    if (ok) {
        rt.set_kernel_arg(st.k_swiglu, 0, sizeof(void*), &st.b_qx.mem);
        rt.set_kernel_arg(st.k_swiglu, 1, sizeof(void*), &st.b_sx.mem);
        rt.set_kernel_arg(st.k_swiglu, 2, sizeof(void*), &st.b_qw.mem);
        rt.set_kernel_arg(st.k_swiglu, 3, sizeof(void*), &st.b_ws.mem);
        rt.set_kernel_arg(st.k_swiglu, 4, sizeof(void*), &st.b_y.mem);
        rt.set_kernel_arg(st.k_swiglu, 5, sizeof(int), &M);
        rt.set_kernel_arg(st.k_swiglu, 6, sizeof(int), &H);
        rt.set_kernel_arg(st.k_swiglu, 7, sizeof(int), &K);
        rt.set_kernel_arg(st.k_swiglu, 8, sizeof(int), &G);

        std::size_t gsize[2] = {round_up(static_cast<std::size_t>(H), 16), round_up(static_cast<std::size_t>(M), 8)};
        std::size_t lsize[2] = {16, 8};
        ok = rt.enqueue_ndrange(st.k_swiglu, 2, gsize, lsize);
        if (ok) {
            ok = rt.read_buffer(st.b_y.mem, y, y_bytes, true);
        }
    }
    return ok;
}

} // namespace pih3
