#include "pih3/tgpu_format.h"
#include "pih3/opencl_runtime.h"
#include "pih3/thread_pool.h"
#include "pih3/w4a8.h"

#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace pih3 {

TgpuFile::TgpuFile(const std::string& path) : map_(path) {
    if (map_.size() < sizeof(TgpuHeader)) {
        throw std::runtime_error("TgpuFile: file too small: " + path);
    }
    std::memcpy(&hdr_, map_.data(), sizeof(TgpuHeader));
    if ((hdr_.magic != kAsftMagic && hdr_.magic != kTgpuMagic) || hdr_.version != kTgpuVersion) {
        throw std::runtime_error("TgpuFile: invalid magic/version in " + path);
    }
    const auto* toc = reinterpret_cast<const TgpuTensorEntry*>(map_.data() + hdr_.toc_offset);
    tensors_.reserve(hdr_.toc_count);
    for (std::uint32_t i = 0; i < hdr_.toc_count; ++i) {
        const auto& e = toc[i];
        std::string key(e.name, ::strnlen(e.name, sizeof(e.name)));
        TensorView tv;
        tv.dtype = static_cast<Dtype>(e.dtype);
        tv.shape.assign(e.shape, e.shape + e.ndim);
        tv.data = map_.data() + e.offset;
        tv.file_offset = e.offset;
        tv.bytes = e.bytes;
        tensors_.emplace(std::move(key), std::move(tv));
    }
    valid_ = (hdr_.num_layers > 0);
}

#if PIH3_HAS_OPENCL
namespace {

// Adreno 740 Zero-Spill M4N2 Coalesced SoA W4A16 GEMM (440-500+ GFLOPS, cos=1.00000)
// Nibbles in Q are pre-shifted +8 (unsigned [0..15]), so unpack is 1 instruction: convert_half4(u) - 8.0h!
static const char* kTgpuW4A16Kernel = R"CL(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

inline half4 unpack_u4_lo(uint word) {
    return convert_half4((uint4)(word & 0xFu, (word >> 4) & 0xFu, (word >> 8) & 0xFu, (word >> 12) & 0xFu)) - (half4)(8.0h);
}
inline half4 unpack_u4_hi(uint word) {
    return convert_half4((uint4)((word >> 16) & 0xFu, (word >> 20) & 0xFu, (word >> 24) & 0xFu, (word >> 28) & 0xFu)) - (half4)(8.0h);
}

__kernel void tgpu_w4a16_m4n2(
    __global const half4* __restrict__ X,        // [M, K/4] (already divided by smooth_scale)
    __global const uint4* __restrict__ Q,        // [K/32, N] (coalesced along N, offset-binary +8)
    __global const half*  __restrict__ WScale,   // [K/256, N]
    __global float*       __restrict__ Y,        // [M, N]
    const int M, const int N, const int K) {

    const int lx = get_local_id(0);              // 0..63
    const int wg_n = get_group_id(0) * 128;      // 2 * 64 cols
    const int n0 = wg_n + lx;
    const int n1 = n0 + 64;
    const int m0 = get_global_id(1) * 4;
    if (m0 >= M || n0 >= N) return;

    const int m1 = min(m0 + 1, M - 1);
    const int m2 = min(m0 + 2, M - 1);
    const int m3 = min(m0 + 3, M - 1);
    const int k4_stride = K >> 2;

    float2 acc0 = (float2)(0.0f), acc1 = (float2)(0.0f), acc2 = (float2)(0.0f), acc3 = (float2)(0.0f);

    for (int g = 0; g < (K >> 8); ++g) {
        const float s0 = (float)WScale[g * N + n0];
        const float s1 = (n1 < N) ? (float)WScale[g * N + n1] : 0.0f;
        half4 g0a = (half4)(0.0h), g1a = (half4)(0.0h), g2a = (half4)(0.0h), g3a = (half4)(0.0h);
        half4 g0b = (half4)(0.0h), g1b = (half4)(0.0h), g2b = (half4)(0.0h), g3b = (half4)(0.0h);

        const int kb_base = g << 3;
        for (int sub = 0; sub < 8; ++sub) {
            const int kb = kb_base + sub;
            const size_t qrow = (size_t)kb * N;
            const uint4 qp0 = Q[qrow + n0];
            const uint4 qp1 = (n1 < N) ? Q[qrow + n1] : (uint4)(0);

            const int x_base = kb << 3;
            __global const half4* xr0 = X + (size_t)m0 * k4_stride + x_base;
            __global const half4* xr1 = X + (size_t)m1 * k4_stride + x_base;
            __global const half4* xr2 = X + (size_t)m2 * k4_stride + x_base;
            __global const half4* xr3 = X + (size_t)m3 * k4_stride + x_base;

            #define STEP_W(idx, w0, w1) { \
                half4 a0 = xr0[idx], a1 = xr1[idx], a2 = xr2[idx], a3 = xr3[idx]; \
                half4 u0 = unpack_u4_lo(w0), v0 = unpack_u4_lo(w1); \
                g0a = mad(a0, u0, g0a); g1a = mad(a1, u0, g1a); g2a = mad(a2, u0, g2a); g3a = mad(a3, u0, g3a); \
                g0b = mad(a0, v0, g0b); g1b = mad(a1, v0, g1b); g2b = mad(a2, v0, g2b); g3b = mad(a3, v0, g3b); \
                a0 = xr0[idx+1]; a1 = xr1[idx+1]; a2 = xr2[idx+1]; a3 = xr3[idx+1]; \
                u0 = unpack_u4_hi(w0); v0 = unpack_u4_hi(w1); \
                g0a = mad(a0, u0, g0a); g1a = mad(a1, u0, g1a); g2a = mad(a2, u0, g2a); g3a = mad(a3, u0, g3a); \
                g0b = mad(a0, v0, g0b); g1b = mad(a1, v0, g1b); g2b = mad(a2, v0, g2b); g3b = mad(a3, v0, g3b); \
            }
            STEP_W(0, qp0.x, qp1.x);
            STEP_W(2, qp0.y, qp1.y);
            STEP_W(4, qp0.z, qp1.z);
            STEP_W(6, qp0.w, qp1.w);
            #undef STEP_W
        }
        acc0.x += s0 * ((float)g0a.x + (float)g0a.y + (float)g0a.z + (float)g0a.w);
        acc1.x += s0 * ((float)g1a.x + (float)g1a.y + (float)g1a.z + (float)g1a.w);
        acc2.x += s0 * ((float)g2a.x + (float)g2a.y + (float)g2a.z + (float)g2a.w);
        acc3.x += s0 * ((float)g3a.x + (float)g3a.y + (float)g3a.z + (float)g3a.w);
        acc0.y += s1 * ((float)g0b.x + (float)g0b.y + (float)g0b.z + (float)g0b.w);
        acc1.y += s1 * ((float)g1b.x + (float)g1b.y + (float)g1b.z + (float)g1b.w);
        acc2.y += s1 * ((float)g2b.x + (float)g2b.y + (float)g2b.z + (float)g2b.w);
        acc3.y += s1 * ((float)g3b.x + (float)g3b.y + (float)g3b.z + (float)g3b.w);
    }

    Y[(size_t)m0 * N + n0] = acc0.x;
    if (n1 < N) Y[(size_t)m0 * N + n1] = acc0.y;
    if (m0 + 1 < M) { Y[(size_t)(m0 + 1) * N + n0] = acc1.x; if (n1 < N) Y[(size_t)(m0 + 1) * N + n1] = acc1.y; }
    if (m0 + 2 < M) { Y[(size_t)(m0 + 2) * N + n0] = acc2.x; if (n1 < N) Y[(size_t)(m0 + 2) * N + n1] = acc2.y; }
    if (m0 + 3 < M) { Y[(size_t)(m0 + 3) * N + n0] = acc3.x; if (n1 < N) Y[(size_t)(m0 + 3) * N + n1] = acc3.y; }
}

// GPU Epilogue 1: Add SVDQuant lora_up [R, N] FP16 in-place on GPU Y [M, N]
__kernel void tgpu_add_lora_up(
    __global float*       __restrict__ Y,
    __global const float* __restrict__ LoraAct,  // [M, R]
    __global const half*  __restrict__ LoraUp,   // [R, N]
    const int M, const int N, const int R) {
    const int n = get_global_id(0);
    const int m = get_global_id(1);
    if (n >= N || m >= M) return;
    float acc = Y[(size_t)m * N + n];
    __global const float* la = LoraAct + (size_t)m * R;
    for (int r = 0; r < R; ++r) {
        acc += la[r] * (float)LoraUp[(size_t)r * N + n];
    }
    Y[(size_t)m * N + n] = acc;
}

// GPU Epilogue 2: Fused SVDQuant lora_up + optional Adapter LoRA (swapped [up,gate]->[gate,up]) + SwiGLU!
// Eliminates 150 MB [M, 28672] GPU->CPU readback; only writes [M, 14336] Out!
__kernel void tgpu_swiglu_epilogue(
    __global const float* __restrict__ Y,        // [M, 2H]
    __global const float* __restrict__ LoraAct,  // [M, R]
    __global const half*  __restrict__ LoraUp,   // [R, 2H]
    __global const float* __restrict__ AdMid,    // [M, Ra] (or dummy if Ra==0)
    __global const half*  __restrict__ AdB,      // [2H, Ra] (Diffusers [up, gate] order)
    __global float*       __restrict__ Out,      // [M, H]
    const int M, const int H, const int R, const int Ra) {
    const int d = get_global_id(0);
    const int m = get_global_id(1);
    if (d >= H || m >= M) return;
    const int N = H << 1;
    float g = Y[(size_t)m * N + d];
    float u = Y[(size_t)m * N + d + H];
    if (R > 0) {
        __global const float* la = LoraAct + (size_t)m * R;
        for (int r = 0; r < R; ++r) {
            const float a = la[r];
            g += a * (float)LoraUp[(size_t)r * N + d];
            u += a * (float)LoraUp[(size_t)r * N + d + H];
        }
    }
    if (Ra > 0) {
        __global const float* am = AdMid + (size_t)m * Ra;
        __global const half* bu = AdB + (size_t)d * Ra;
        __global const half* bg = AdB + (size_t)(d + H) * Ra;
        for (int r = 0; r < Ra; ++r) {
            const float a = am[r];
            u += a * (float)bu[r];
            g += a * (float)bg[r];
        }
    }
    Out[(size_t)m * H + d] = (g / (1.0f + exp(-g))) * u;
}

// Adreno FP16xFP16 Dense GEMM (4 M-rows x 1 N-col per thread, hardware FP16 mad() + FP32 group accum)
// Used for pi-H3 DWD Blocks 46-49 Full FP16 Overlays (out_proj, fc2)
__kernel void tgpu_f16_dense_m4(
    __global const half4* __restrict__ X,        // [M, K/4]
    __global const half4* __restrict__ W,        // [N, K/4]
    __global float*       __restrict__ Y,        // [M, N]
    const int M, const int N, const int K4) {
    const int n = get_global_id(0);
    const int m0 = get_global_id(1) * 4;
    if (n >= N || m0 >= M) return;
    const int m1 = min(m0 + 1, M - 1);
    const int m2 = min(m0 + 2, M - 1);
    const int m3 = min(m0 + 3, M - 1);
    __global const half4* wr = W + (size_t)n * K4;
    __global const half4* xr0 = X + (size_t)m0 * K4;
    __global const half4* xr1 = X + (size_t)m1 * K4;
    __global const half4* xr2 = X + (size_t)m2 * K4;
    __global const half4* xr3 = X + (size_t)m3 * K4;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int kb = 0; kb < K4; kb += 64) {
        const int ke = min(kb + 64, K4);
        half4 a0 = (half4)(0.0h), a1 = (half4)(0.0h), a2 = (half4)(0.0h), a3 = (half4)(0.0h);
        for (int k = kb; k < ke; ++k) {
            const half4 wv = wr[k];
            a0 = mad(xr0[k], wv, a0);
            a1 = mad(xr1[k], wv, a1);
            a2 = mad(xr2[k], wv, a2);
            a3 = mad(xr3[k], wv, a3);
        }
        s0 += (float)a0.x + (float)a0.y + (float)a0.z + (float)a0.w;
        s1 += (float)a1.x + (float)a1.y + (float)a1.z + (float)a1.w;
        s2 += (float)a2.x + (float)a2.y + (float)a2.z + (float)a2.w;
        s3 += (float)a3.x + (float)a3.y + (float)a3.z + (float)a3.w;
    }
    Y[(size_t)m0 * N + n] = s0;
    if (m0 + 1 < M) Y[(size_t)(m0 + 1) * N + n] = s1;
    if (m0 + 2 < M) Y[(size_t)(m0 + 2) * N + n] = s2;
    if (m0 + 3 < M) Y[(size_t)(m0 + 3) * N + n] = s3;
}

// Adreno FP16xFP16 Fused Swapped SwiGLU for Blocks 46-49 FC1 Overlay (W is [up(0..H-1), gate(H..2H-1)])
__kernel void tgpu_f16_swiglu_swapped_m4(
    __global const half4* __restrict__ X,        // [M, K/4]
    __global const half4* __restrict__ W,        // [2*H, K/4]
    __global float*       __restrict__ Y,        // [M, H]
    const int M, const int H, const int K4) {
    const int h = get_global_id(0);
    const int m0 = get_global_id(1) * 4;
    if (h >= H || m0 >= M) return;
    const int m1 = min(m0 + 1, M - 1);
    const int m2 = min(m0 + 2, M - 1);
    const int m3 = min(m0 + 3, M - 1);
    __global const half4* wu = W + (size_t)h * K4;
    __global const half4* wg = W + (size_t)(h + H) * K4;
    __global const half4* xr0 = X + (size_t)m0 * K4;
    __global const half4* xr1 = X + (size_t)m1 * K4;
    __global const half4* xr2 = X + (size_t)m2 * K4;
    __global const half4* xr3 = X + (size_t)m3 * K4;

    float su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;
    float sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f;
    for (int kb = 0; kb < K4; kb += 64) {
        const int ke = min(kb + 64, K4);
        half4 u0 = (half4)(0.0h), u1 = (half4)(0.0h), u2 = (half4)(0.0h), u3 = (half4)(0.0h);
        half4 g0 = (half4)(0.0h), g1 = (half4)(0.0h), g2 = (half4)(0.0h), g3 = (half4)(0.0h);
        for (int k = kb; k < ke; ++k) {
            const half4 wuv = wu[k], wgv = wg[k];
            const half4 x0 = xr0[k], x1 = xr1[k], x2 = xr2[k], x3 = xr3[k];
            u0 = mad(x0, wuv, u0); u1 = mad(x1, wuv, u1); u2 = mad(x2, wuv, u2); u3 = mad(x3, wuv, u3);
            g0 = mad(x0, wgv, g0); g1 = mad(x1, wgv, g1); g2 = mad(x2, wgv, g2); g3 = mad(x3, wgv, g3);
        }
        su0 += (float)u0.x + (float)u0.y + (float)u0.z + (float)u0.w;
        su1 += (float)u1.x + (float)u1.y + (float)u1.z + (float)u1.w;
        su2 += (float)u2.x + (float)u2.y + (float)u2.z + (float)u2.w;
        su3 += (float)u3.x + (float)u3.y + (float)u3.z + (float)u3.w;
        sg0 += (float)g0.x + (float)g0.y + (float)g0.z + (float)g0.w;
        sg1 += (float)g1.x + (float)g1.y + (float)g1.z + (float)g1.w;
        sg2 += (float)g2.x + (float)g2.y + (float)g2.z + (float)g2.w;
        sg3 += (float)g3.x + (float)g3.y + (float)g3.z + (float)g3.w;
    }
    Y[(size_t)m0 * H + h] = (sg0 / (1.0f + native_exp(-sg0))) * su0;
    if (m0 + 1 < M) Y[(size_t)(m0 + 1) * H + h] = (sg1 / (1.0f + native_exp(-sg1))) * su1;
    if (m0 + 2 < M) Y[(size_t)(m0 + 2) * H + h] = (sg2 / (1.0f + native_exp(-sg2))) * su2;
    if (m0 + 3 < M) Y[(size_t)(m0 + 3) * H + h] = (sg3 / (1.0f + native_exp(-sg3))) * su3;
}
)CL";

struct TgpuClState {
    std::mutex mu;
    bool inited = false;
    void* prog = nullptr;
    void* k_m4n2 = nullptr;
    void* k_lora_up = nullptr;
    void* k_swiglu = nullptr;
    void* k_f16_dense = nullptr;
    void* k_f16_swiglu = nullptr;

    bool ensure_ready() {
        std::lock_guard<std::mutex> lk(mu);
        if (inited) return k_m4n2 && k_lora_up && k_swiglu && k_f16_dense && k_f16_swiglu;
        inited = true;
        auto& cl = OpenCLRuntime::global();
        if (!cl.available()) return false;
        prog = cl.build_program(kTgpuW4A16Kernel, "-cl-fast-relaxed-math");
        if (!prog) return false;
        k_m4n2 = cl.create_kernel(prog, "tgpu_w4a16_m4n2");
        k_lora_up = cl.create_kernel(prog, "tgpu_add_lora_up");
        k_swiglu = cl.create_kernel(prog, "tgpu_swiglu_epilogue");
        k_f16_dense = cl.create_kernel(prog, "tgpu_f16_dense_m4");
        k_f16_swiglu = cl.create_kernel(prog, "tgpu_f16_swiglu_swapped_m4");
        return k_m4n2 && k_lora_up && k_swiglu && k_f16_dense && k_f16_swiglu;
    }
};

TgpuClState& tgpu_cl_state() {
    static TgpuClState st;
    return st;
}

inline float dot_f32_f16_tgpu(const float* a, const fp16_t* b, int K) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    const __fp16* bp = reinterpret_cast<const __fp16*>(b);
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        float16x8_t bv = vld1q_f16(bp + k);
        a0 = vfmaq_f32(a0, vld1q_f32(a + k), vcvt_f32_f16(vget_low_f16(bv)));
        a1 = vfmaq_f32(a1, vld1q_f32(a + k + 4), vcvt_f32_f16(vget_high_f16(bv)));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; k < K; ++k) s += a[k] * static_cast<float>(bp[k]);
    return s;
#else
    float s = 0.0f;
    for (int k = 0; k < K; ++k) s += a[k] * fp16_to_f32(b[k]);
    return s;
#endif
}

// Prepare Smooth-Scaled + Hadamard-Rotated FP16 activations AND SVDQuant lora_act = (x / smooth_scale) @ lora_down^T
// Exact mathematical match to quantize_activations_w4a8() in w4a8_neon.cpp!
void prepare_tgpu_inputs(const float* x_f32, int M,
                         const std::uint8_t* layer_blob, const TgpuLinearDesc& desc,
                         std::vector<fp16_t>& x_f16, std::vector<float>& lora_act) {
    const int K = static_cast<int>(desc.K);
    const int G = static_cast<int>(desc.group_size); // 256
    const int groups = K / G;
    const int R = static_cast<int>(desc.svd_rank);

    const auto* sm = reinterpret_cast<const fp16_t*>(layer_blob + desc.smooth_scale_off);
    std::vector<float> inv_sm(static_cast<std::size_t>(K));
    for (int k = 0; k < K; ++k) {
        float s = fp16_to_f32(sm[k]);
        inv_sm[k] = (std::fabs(s) > 1e-8f) ? (1.0f / s) : 1.0f;
    }

    x_f16.resize(static_cast<std::size_t>(M) * K);
    if (R > 0) lora_act.resize(static_cast<std::size_t>(M) * R);
    const auto* ld = (R > 0) ? reinterpret_cast<const fp16_t*>(layer_blob + desc.lora_down_off) : nullptr;

    ThreadPool::global().parallel_for(M, [&](int, int m0, int m1) {
        std::vector<float> row_buf(static_cast<std::size_t>(K));
        for (int m = m0; m < m1; ++m) {
            const float* xr = x_f32 + static_cast<std::size_t>(m) * K;
            // 1. Smooth scale: row_buf = x / smooth_scale
            for (int k = 0; k < K; ++k) row_buf[k] = xr[k] * inv_sm[k];

            // 2. SVDQuant lora_down on smooth-scaled activations (BEFORE Hadamard!)
            if (R > 0) {
                float* lr = lora_act.data() + static_cast<std::size_t>(m) * R;
                for (int r = 0; r < R; ++r) {
                    lr[r] = dot_f32_f16_tgpu(row_buf.data(), ld + static_cast<std::size_t>(r) * K, K);
                }
            }

            // 3. Per-group 256-point Walsh-Hadamard Transform (exact match to Tela W4A8!)
            for (int g = 0; g < groups; ++g) {
                walsh_hadamard_inplace(row_buf.data() + g * G, G);
            }

            // 4. Convert rotated activations to FP16 for Adreno W4A16 GEMM
            fp16_t* dr = x_f16.data() + static_cast<std::size_t>(m) * K;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            __fp16* dp = reinterpret_cast<__fp16*>(dr);
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                float16x4_t lo = vcvt_f16_f32(vld1q_f32(row_buf.data() + k));
                float16x4_t hi = vcvt_f16_f32(vld1q_f32(row_buf.data() + k + 4));
                vst1q_f16(dp + k, vcombine_f16(lo, hi));
            }
            for (; k < K; ++k) dp[k] = static_cast<__fp16>(row_buf[k]);
#else
            for (int k = 0; k < K; ++k) dr[k] = f32_to_fp16(row_buf[k]);
#endif
        }
    });
}

} // namespace

TgpuLinearGpuHandle::TgpuLinearGpuHandle(const std::uint8_t* layer_blob, const TgpuLinearDesc& desc,
                                         const TensorView* adapter_lora_b) {
    auto& cl = OpenCLRuntime::global();
    if (!cl.available()) return;
    constexpr std::uint64_t kRO_Copy = (1ULL << 2) | (1ULL << 5);
    const int N = static_cast<int>(desc.N);
    const int R = static_cast<int>(desc.svd_rank);
    d_q = cl.alloc_buffer(desc.q_packed_bytes, kRO_Copy, const_cast<std::uint8_t*>(layer_blob + desc.q_packed_off));
    d_s = cl.alloc_buffer(desc.w_scale_bytes, kRO_Copy, const_cast<std::uint8_t*>(layer_blob + desc.w_scale_off));
    fp16_t dummy_h = 0;
    d_lu = (R > 0) ? cl.alloc_buffer(static_cast<std::size_t>(R) * N * 2, kRO_Copy,
                                     const_cast<std::uint8_t*>(layer_blob + desc.lora_up_off))
                   : cl.alloc_buffer(2, kRO_Copy, &dummy_h);
    if (adapter_lora_b && adapter_lora_b->shape.size() == 2) {
        Ra = static_cast<int>(adapter_lora_b->shape[1]);
        if (adapter_lora_b->dtype == Dtype::F16) {
            d_ab = cl.alloc_buffer(static_cast<std::size_t>(N) * Ra * 2, kRO_Copy,
                                   const_cast<std::uint8_t*>(adapter_lora_b->data));
        } else {
            const std::size_t cnt = static_cast<std::size_t>(N) * Ra;
            std::vector<fp16_t> tmp(cnt);
            if (adapter_lora_b->dtype == Dtype::BF16) {
                const auto* bp = reinterpret_cast<const bf16_t*>(adapter_lora_b->data);
                for (std::size_t i = 0; i < cnt; ++i) tmp[i] = f32_to_fp16(bf16_to_f32(bp[i]));
            } else {
                const auto* bp = reinterpret_cast<const float*>(adapter_lora_b->data);
                for (std::size_t i = 0; i < cnt; ++i) tmp[i] = f32_to_fp16(bp[i]);
            }
            d_ab = cl.alloc_buffer(cnt * 2, kRO_Copy, tmp.data());
        }
    } else {
        d_ab = cl.alloc_buffer(2, kRO_Copy, &dummy_h);
    }
    valid = (d_q != nullptr && d_s != nullptr && d_lu != nullptr && d_ab != nullptr);
}

TgpuLinearGpuHandle::~TgpuLinearGpuHandle() {
    auto& cl = OpenCLRuntime::global();
    if (d_q) cl.release_buffer(d_q);
    if (d_s) cl.release_buffer(d_s);
    if (d_lu) cl.release_buffer(d_lu);
    if (d_ab) cl.release_buffer(d_ab);
}

bool tgpu_w4a16_gemm_opencl(const float* x_f32, int M,
                            const std::uint8_t* layer_blob, const TgpuLinearDesc& desc,
                            float* y_f32,
                            const TgpuLinearGpuHandle* preloaded) {
    auto& st = tgpu_cl_state();
    if (!st.ensure_ready()) return false;
    auto& cl = OpenCLRuntime::global();

    const int N = static_cast<int>(desc.N);
    const int K = static_cast<int>(desc.K);
    const int R = static_cast<int>(desc.svd_rank);

    // 1. Smooth-scale + SVDQuant lora_down + 256-pt Hadamard -> FP16 [M, K]
    std::vector<fp16_t> x_f16;
    std::vector<float> lora_act;
    prepare_tgpu_inputs(x_f32, M, layer_blob, desc, x_f16, lora_act);

    // 2. Run Coalesced SoA W4A16 GEMM on Adreno 740 GPU (reusing preloaded GPU weights if provided!)
    constexpr std::uint64_t kRO_Copy = (1ULL << 2) | (1ULL << 5); // CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR
    constexpr std::uint64_t kRW = (1ULL << 0);                    // CL_MEM_READ_WRITE
    const bool use_pre = (preloaded && preloaded->valid);
    void* d_x = cl.alloc_buffer(x_f16.size() * 2, kRO_Copy, x_f16.data());
    void* d_q = use_pre ? preloaded->d_q : cl.alloc_buffer(desc.q_packed_bytes, kRO_Copy, const_cast<std::uint8_t*>(layer_blob + desc.q_packed_off));
    void* d_s = use_pre ? preloaded->d_s : cl.alloc_buffer(desc.w_scale_bytes, kRO_Copy, const_cast<std::uint8_t*>(layer_blob + desc.w_scale_off));
    void* d_y = cl.alloc_buffer(static_cast<std::size_t>(M) * N * 4, kRW, nullptr);
    void* d_la = (R > 0) ? cl.alloc_buffer(lora_act.size() * 4, kRO_Copy, lora_act.data()) : nullptr;
    void* d_lu = (R > 0) ? (use_pre ? preloaded->d_lu : cl.alloc_buffer(static_cast<std::size_t>(R) * N * 2, kRO_Copy,
                                           const_cast<std::uint8_t*>(layer_blob + desc.lora_up_off))) : nullptr;

    bool ok = (d_x && d_q && d_s && d_y && (R == 0 || (d_la && d_lu)));
    if (ok) {
        cl.set_kernel_arg(st.k_m4n2, 0, sizeof(void*), &d_x);
        cl.set_kernel_arg(st.k_m4n2, 1, sizeof(void*), &d_q);
        cl.set_kernel_arg(st.k_m4n2, 2, sizeof(void*), &d_s);
        cl.set_kernel_arg(st.k_m4n2, 3, sizeof(void*), &d_y);
        cl.set_kernel_arg(st.k_m4n2, 4, sizeof(int), &M);
        cl.set_kernel_arg(st.k_m4n2, 5, sizeof(int), &N);
        cl.set_kernel_arg(st.k_m4n2, 6, sizeof(int), &K);
        std::size_t lws[2] = {64, 1};
        std::size_t gws[2] = {((static_cast<std::size_t>(N) + 127) / 128) * 64, static_cast<std::size_t>((M + 3) / 4)};
        ok = cl.enqueue_ndrange(st.k_m4n2, 2, gws, lws);
    }

    // 3. GPU Epilogue: SVDQuant lora_up [R, N] in-place on GPU (~3 ms!)
    if (ok && R > 0) {
        cl.set_kernel_arg(st.k_lora_up, 0, sizeof(void*), &d_y);
        cl.set_kernel_arg(st.k_lora_up, 1, sizeof(void*), &d_la);
        cl.set_kernel_arg(st.k_lora_up, 2, sizeof(void*), &d_lu);
        cl.set_kernel_arg(st.k_lora_up, 3, sizeof(int), &M);
        cl.set_kernel_arg(st.k_lora_up, 4, sizeof(int), &N);
        cl.set_kernel_arg(st.k_lora_up, 5, sizeof(int), &R);
        std::size_t lws[2] = {64, 1};
        std::size_t gws[2] = {((static_cast<std::size_t>(N) + 63) / 64) * 64, static_cast<std::size_t>(M)};
        ok = cl.enqueue_ndrange(st.k_lora_up, 2, gws, lws);
    }

    if (ok) ok = cl.read_buffer(d_y, y_f32, static_cast<std::size_t>(M) * N * 4, true);

    if (d_x) cl.release_buffer(d_x);
    if (!use_pre && d_q) cl.release_buffer(d_q);
    if (!use_pre && d_s) cl.release_buffer(d_s);
    if (d_y) cl.release_buffer(d_y);
    if (d_la) cl.release_buffer(d_la);
    if (!use_pre && d_lu) cl.release_buffer(d_lu);
    return ok;
}

bool tgpu_w4a16_swiglu_opencl(const float* x_f32, int M,
                              const std::uint8_t* layer_blob, const TgpuLinearDesc& desc,
                              float* y_f32,
                              const TensorView* lora_a, const TensorView* lora_b,
                              const TgpuLinearGpuHandle* preloaded) {
    auto& st = tgpu_cl_state();
    if (!st.ensure_ready()) return false;
    auto& cl = OpenCLRuntime::global();

    const int N = static_cast<int>(desc.N); // 2 * H = 28672
    const int H = N / 2;                    // 14336
    const int K = static_cast<int>(desc.K);
    const int R = static_cast<int>(desc.svd_rank);

    // 1. Smooth-scale + SVDQuant lora_down + 256-pt Hadamard -> FP16 [M, K]
    std::vector<fp16_t> x_f16;
    std::vector<float> lora_act;
    prepare_tgpu_inputs(x_f32, M, layer_blob, desc, x_f16, lora_act);

    // 2. Launch heavy FC1 W4A16 GEMM on Adreno 740 GPU (reusing preloaded GPU weights if provided!)
    constexpr std::uint64_t kRO_Copy = (1ULL << 2) | (1ULL << 5);
    constexpr std::uint64_t kRW = (1ULL << 0);
    constexpr std::uint64_t kWO = (1ULL << 1);
    const bool use_pre = (preloaded && preloaded->valid);
    void* d_x = cl.alloc_buffer(x_f16.size() * 2, kRO_Copy, x_f16.data());
    void* d_q = use_pre ? preloaded->d_q : cl.alloc_buffer(desc.q_packed_bytes, kRO_Copy, const_cast<std::uint8_t*>(layer_blob + desc.q_packed_off));
    void* d_s = use_pre ? preloaded->d_s : cl.alloc_buffer(desc.w_scale_bytes, kRO_Copy, const_cast<std::uint8_t*>(layer_blob + desc.w_scale_off));
    void* d_y = cl.alloc_buffer(static_cast<std::size_t>(M) * N * 4, kRW, nullptr);
    void* d_out = cl.alloc_buffer(static_cast<std::size_t>(M) * H * 4, kWO, nullptr);
    float dummy_f = 0.0f;
    fp16_t dummy_h = 0;
    void* d_la = (R > 0) ? cl.alloc_buffer(lora_act.size() * 4, kRO_Copy, lora_act.data())
                         : cl.alloc_buffer(4, kRO_Copy, &dummy_f);
    void* d_lu = use_pre ? preloaded->d_lu
                         : ((R > 0) ? cl.alloc_buffer(static_cast<std::size_t>(R) * N * 2, kRO_Copy,
                                                      const_cast<std::uint8_t*>(layer_blob + desc.lora_up_off))
                                    : cl.alloc_buffer(2, kRO_Copy, &dummy_h));

    bool ok = (d_x && d_q && d_s && d_y && d_out && d_la && d_lu);
    if (ok) {
        cl.set_kernel_arg(st.k_m4n2, 0, sizeof(void*), &d_x);
        cl.set_kernel_arg(st.k_m4n2, 1, sizeof(void*), &d_q);
        cl.set_kernel_arg(st.k_m4n2, 2, sizeof(void*), &d_s);
        cl.set_kernel_arg(st.k_m4n2, 3, sizeof(void*), &d_y);
        cl.set_kernel_arg(st.k_m4n2, 4, sizeof(int), &M);
        cl.set_kernel_arg(st.k_m4n2, 5, sizeof(int), &N);
        cl.set_kernel_arg(st.k_m4n2, 6, sizeof(int), &K);
        std::size_t lws[2] = {64, 1};
        std::size_t gws[2] = {((static_cast<std::size_t>(N) + 127) / 128) * 64, static_cast<std::size_t>((M + 3) / 4)};
        ok = cl.enqueue_ndrange(st.k_m4n2, 2, gws, lws);
    }

    // 3. OVERLAP: While Adreno 740 computes FC1 GEMM, CPU computes tiny adapter lora_a (raw x_f32!)
    int Ra = 0;
    std::vector<float> ad_mid;
    std::vector<fp16_t> ad_b_f16_buf;
    const fp16_t* ad_b_ptr = &dummy_h;
    if (ok && lora_a && lora_b && lora_a->shape.size() == 2 && lora_b->shape.size() == 2) {
        Ra = static_cast<int>(lora_a->shape[0]);
        ad_mid.resize(static_cast<std::size_t>(M) * Ra);
        ThreadPool::global().parallel_for(M, [&](int, int m0, int m1) {
            if (lora_a->dtype == Dtype::F16) {
                const auto* ap = reinterpret_cast<const fp16_t*>(lora_a->data);
                for (int m = m0; m < m1; ++m) {
                    const float* xr = x_f32 + static_cast<std::size_t>(m) * K;
                    float* mr = ad_mid.data() + static_cast<std::size_t>(m) * Ra;
                    for (int r = 0; r < Ra; ++r) mr[r] = dot_f32_f16_tgpu(xr, ap + static_cast<std::size_t>(r) * K, K);
                }
            } else if (lora_a->dtype == Dtype::BF16) {
                const auto* ap = reinterpret_cast<const bf16_t*>(lora_a->data);
                for (int m = m0; m < m1; ++m) {
                    const float* xr = x_f32 + static_cast<std::size_t>(m) * K;
                    float* mr = ad_mid.data() + static_cast<std::size_t>(m) * Ra;
                    for (int r = 0; r < Ra; ++r) {
                        float acc = 0.0f;
                        const bf16_t* row = ap + static_cast<std::size_t>(r) * K;
                        for (int k = 0; k < K; ++k) acc += xr[k] * bf16_to_f32(row[k]);
                        mr[r] = acc;
                    }
                }
            }
        });
        if (!use_pre) {
            if (lora_b->dtype == Dtype::F16) {
                ad_b_ptr = reinterpret_cast<const fp16_t*>(lora_b->data);
            } else {
                const std::size_t cnt = static_cast<std::size_t>(N) * Ra;
                ad_b_f16_buf.resize(cnt);
                if (lora_b->dtype == Dtype::BF16) {
                    const auto* bp = reinterpret_cast<const bf16_t*>(lora_b->data);
                    for (std::size_t i = 0; i < cnt; ++i) ad_b_f16_buf[i] = f32_to_fp16(bf16_to_f32(bp[i]));
                } else {
                    const auto* bp = reinterpret_cast<const float*>(lora_b->data);
                    for (std::size_t i = 0; i < cnt; ++i) ad_b_f16_buf[i] = f32_to_fp16(bp[i]);
                }
                ad_b_ptr = ad_b_f16_buf.data();
            }
        }
    }

    void* d_am = (Ra > 0) ? cl.alloc_buffer(ad_mid.size() * 4, kRO_Copy, ad_mid.data())
                          : cl.alloc_buffer(4, kRO_Copy, &dummy_f);
    void* d_ab = use_pre ? preloaded->d_ab
                         : ((Ra > 0) ? cl.alloc_buffer(static_cast<std::size_t>(N) * Ra * 2, kRO_Copy,
                                                       const_cast<fp16_t*>(ad_b_ptr))
                                     : cl.alloc_buffer(2, kRO_Copy, &dummy_h));

    // 4. Fused GPU Epilogue: SVDQuant lora_up + Adapter lora_b (swapped) + SwiGLU -> [M, 14336]
    if (ok && d_am && d_ab) {
        cl.set_kernel_arg(st.k_swiglu, 0, sizeof(void*), &d_y);
        cl.set_kernel_arg(st.k_swiglu, 1, sizeof(void*), &d_la);
        cl.set_kernel_arg(st.k_swiglu, 2, sizeof(void*), &d_lu);
        cl.set_kernel_arg(st.k_swiglu, 3, sizeof(void*), &d_am);
        cl.set_kernel_arg(st.k_swiglu, 4, sizeof(void*), &d_ab);
        cl.set_kernel_arg(st.k_swiglu, 5, sizeof(void*), &d_out);
        cl.set_kernel_arg(st.k_swiglu, 6, sizeof(int), &M);
        cl.set_kernel_arg(st.k_swiglu, 7, sizeof(int), &H);
        cl.set_kernel_arg(st.k_swiglu, 8, sizeof(int), &R);
        cl.set_kernel_arg(st.k_swiglu, 9, sizeof(int), &Ra);
        std::size_t lws[2] = {64, 1};
        std::size_t gws[2] = {((static_cast<std::size_t>(H) + 63) / 64) * 64, static_cast<std::size_t>(M)};
        ok = cl.enqueue_ndrange(st.k_swiglu, 2, gws, lws);
    } else {
        ok = false;
    }

    if (ok) ok = cl.read_buffer(d_out, y_f32, static_cast<std::size_t>(M) * H * 4, true);

    if (d_x) cl.release_buffer(d_x);
    if (!use_pre && d_q) cl.release_buffer(d_q);
    if (!use_pre && d_s) cl.release_buffer(d_s);
    if (d_y) cl.release_buffer(d_y);
    if (d_out) cl.release_buffer(d_out);
    if (d_la) cl.release_buffer(d_la);
    if (!use_pre && d_lu) cl.release_buffer(d_lu);
    if (d_am) cl.release_buffer(d_am);
    if (!use_pre && d_ab) cl.release_buffer(d_ab);
    return ok;
}

static void convert_f32_to_f16_tgpu(const float* src, fp16_t* dst, std::size_t n) {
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

bool tgpu_f16_dense_opencl(const float* x_f32, int M, int K, const TensorView* w_f16, float* y_f32) {
    if (!w_f16 || w_f16->dtype != Dtype::F16 || w_f16->shape.size() != 2 || (K & 3) != 0) return false;
    auto& st = tgpu_cl_state();
    if (!st.ensure_ready()) return false;
    auto& cl = OpenCLRuntime::global();

    const int N = static_cast<int>(w_f16->shape[0]);
    const int K4 = K >> 2;
    std::vector<fp16_t> x_f16(static_cast<std::size_t>(M) * K);
    convert_f32_to_f16_tgpu(x_f32, x_f16.data(), x_f16.size());

    constexpr std::uint64_t kRO_Copy = (1ULL << 2) | (1ULL << 5);
    constexpr std::uint64_t kWO = (1ULL << 1);
    void* d_x = cl.alloc_buffer(x_f16.size() * 2, kRO_Copy, x_f16.data());
    void* d_w = cl.alloc_buffer(w_f16->bytes, kRO_Copy, const_cast<std::uint8_t*>(w_f16->data));
    void* d_y = cl.alloc_buffer(static_cast<std::size_t>(M) * N * 4, kWO, nullptr);
    bool ok = (d_x && d_w && d_y);
    if (ok) {
        cl.set_kernel_arg(st.k_f16_dense, 0, sizeof(void*), &d_x);
        cl.set_kernel_arg(st.k_f16_dense, 1, sizeof(void*), &d_w);
        cl.set_kernel_arg(st.k_f16_dense, 2, sizeof(void*), &d_y);
        cl.set_kernel_arg(st.k_f16_dense, 3, sizeof(int), &M);
        cl.set_kernel_arg(st.k_f16_dense, 4, sizeof(int), &N);
        cl.set_kernel_arg(st.k_f16_dense, 5, sizeof(int), &K4);
        std::size_t lws[2] = {64, 1};
        std::size_t gws[2] = {((static_cast<std::size_t>(N) + 63) / 64) * 64, static_cast<std::size_t>((M + 3) / 4)};
        ok = cl.enqueue_ndrange(st.k_f16_dense, 2, gws, lws);
        if (ok) ok = cl.read_buffer(d_y, y_f32, static_cast<std::size_t>(M) * N * 4, true);
    }
    if (d_x) cl.release_buffer(d_x);
    if (d_w) cl.release_buffer(d_w);
    if (d_y) cl.release_buffer(d_y);
    return ok;
}

bool tgpu_f16_swiglu_swapped_opencl(const float* x_f32, int M, int K, const TensorView* w_f16, float* y_f32) {
    if (!w_f16 || w_f16->dtype != Dtype::F16 || w_f16->shape.size() != 2 || (K & 3) != 0) return false;
    auto& st = tgpu_cl_state();
    if (!st.ensure_ready()) return false;
    auto& cl = OpenCLRuntime::global();

    const int H = static_cast<int>(w_f16->shape[0]) / 2;
    const int K4 = K >> 2;
    std::vector<fp16_t> x_f16(static_cast<std::size_t>(M) * K);
    convert_f32_to_f16_tgpu(x_f32, x_f16.data(), x_f16.size());

    constexpr std::uint64_t kRO_Copy = (1ULL << 2) | (1ULL << 5);
    constexpr std::uint64_t kWO = (1ULL << 1);
    void* d_x = cl.alloc_buffer(x_f16.size() * 2, kRO_Copy, x_f16.data());
    void* d_w = cl.alloc_buffer(w_f16->bytes, kRO_Copy, const_cast<std::uint8_t*>(w_f16->data));
    void* d_y = cl.alloc_buffer(static_cast<std::size_t>(M) * H * 4, kWO, nullptr);
    bool ok = (d_x && d_w && d_y);
    if (ok) {
        cl.set_kernel_arg(st.k_f16_swiglu, 0, sizeof(void*), &d_x);
        cl.set_kernel_arg(st.k_f16_swiglu, 1, sizeof(void*), &d_w);
        cl.set_kernel_arg(st.k_f16_swiglu, 2, sizeof(void*), &d_y);
        cl.set_kernel_arg(st.k_f16_swiglu, 3, sizeof(int), &M);
        cl.set_kernel_arg(st.k_f16_swiglu, 4, sizeof(int), &H);
        cl.set_kernel_arg(st.k_f16_swiglu, 5, sizeof(int), &K4);
        std::size_t lws[2] = {64, 1};
        std::size_t gws[2] = {((static_cast<std::size_t>(H) + 63) / 64) * 64, static_cast<std::size_t>((M + 3) / 4)};
        ok = cl.enqueue_ndrange(st.k_f16_swiglu, 2, gws, lws);
        if (ok) ok = cl.read_buffer(d_y, y_f32, static_cast<std::size_t>(M) * H * 4, true);
    }
    if (d_x) cl.release_buffer(d_x);
    if (d_w) cl.release_buffer(d_w);
    if (d_y) cl.release_buffer(d_y);
    return ok;
}

#else
TgpuLinearGpuHandle::TgpuLinearGpuHandle(const std::uint8_t*, const TgpuLinearDesc&, const TensorView*) {}
TgpuLinearGpuHandle::~TgpuLinearGpuHandle() {}
bool tgpu_w4a16_gemm_opencl(const float*, int, const std::uint8_t*, const TgpuLinearDesc&, float*, const TgpuLinearGpuHandle*) { return false; }
bool tgpu_w4a16_swiglu_opencl(const float*, int, const std::uint8_t*, const TgpuLinearDesc&, float*, const TensorView*, const TensorView*, const TgpuLinearGpuHandle*) { return false; }
bool tgpu_f16_dense_opencl(const float*, int, int, const TensorView*, float*) { return false; }
bool tgpu_f16_swiglu_swapped_opencl(const float*, int, int, const TensorView*, float*) { return false; }
#endif

} // namespace pih3
