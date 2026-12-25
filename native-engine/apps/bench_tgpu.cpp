#include "pih3/dtypes.h"
#include "pih3/opencl_runtime.h"
#include "pih3/safetensors.h"
#include "pih3/tgpu_format.h"
#include "pih3/w4a8.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

// Pure Adreno 740 Register-Tiled Coalesced SoA W4A16 GEMM (Zero Local Memory, Hardware FP16 mad())
// Layout:
//   q_packed: uint4[K/32, N]  (128-bit coalesced load along N!)
//   w_scale:  half[K/256, N]  (coalesced load along N once per 8 kb!)
//   x_f16:    half[M, K]      (already divided by smooth_scale; broadcast across all N threads in wave!)
//   y_f32:    float[M, N]
static const char* kTgpuClKernel = R"CL(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

inline half4 unpack_s4_lo(uint word) {
    int4 v = (int4)((int)(word & 0xFu), (int)((word >> 4) & 0xFu),
                    (int)((word >> 8) & 0xFu), (int)((word >> 12) & 0xFu));
    v = select(v, v - 16, v >= 8);
    return convert_half4(v);
}

inline half4 unpack_s4_hi(uint word) {
    int4 v = (int4)((int)((word >> 16) & 0xFu), (int)((word >> 20) & 0xFu),
                    (int)((word >> 24) & 0xFu), (int)((word >> 28) & 0xFu));
    v = select(v, v - 16, v >= 8);
    return convert_half4(v);
}

// 4x1 Register-Tiled (4 M-rows x 1 N-col per thread; adjacent threads = adjacent N -> 100% 128-bit coalesced!)
__kernel void tgpu_w4a16_m4n1(
    __global const half4* __restrict__ X,        // [M, K/4]
    __global const uint4* __restrict__ Q,        // [K/32, N]
    __global const half*  __restrict__ WScale,   // [K/256, N]
    __global float*       __restrict__ Y,        // [M, N]
    const int M, const int N, const int K) {

    const int n  = get_global_id(0);
    const int m0 = get_global_id(1) * 4;
    if (n >= N || m0 >= M) return;

    const int m1 = min(m0 + 1, M - 1);
    const int m2 = min(m0 + 2, M - 1);
    const int m3 = min(m0 + 3, M - 1);
    const int k4_stride = K >> 2;
    const int k32 = K >> 5;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int g = 0; g < (K >> 8); ++g) {
        const half sc = WScale[g * N + n];
        half4 g0 = (half4)(0.0h), g1 = (half4)(0.0h), g2 = (half4)(0.0h), g3 = (half4)(0.0h);
        const int kb_base = g << 3;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int kb = kb_base + sub;
            const uint4 qp = Q[kb * N + n];
            const int x_base = kb << 3; // kb * 8 half4s = kb * 32 halfs

            half4 w0 = unpack_s4_lo(qp.x);
            half4 w1 = unpack_s4_hi(qp.x);
            half4 w2 = unpack_s4_lo(qp.y);
            half4 w3 = unpack_s4_hi(qp.y);
            half4 w4 = unpack_s4_lo(qp.z);
            half4 w5 = unpack_s4_hi(qp.z);
            half4 w6 = unpack_s4_lo(qp.w);
            half4 w7 = unpack_s4_hi(qp.w);

            __global const half4* xr0 = X + (size_t)m0 * k4_stride + x_base;
            __global const half4* xr1 = X + (size_t)m1 * k4_stride + x_base;
            __global const half4* xr2 = X + (size_t)m2 * k4_stride + x_base;
            __global const half4* xr3 = X + (size_t)m3 * k4_stride + x_base;

            g0 = mad(xr0[0], w0, g0); g1 = mad(xr1[0], w0, g1); g2 = mad(xr2[0], w0, g2); g3 = mad(xr3[0], w0, g3);
            g0 = mad(xr0[1], w1, g0); g1 = mad(xr1[1], w1, g1); g2 = mad(xr2[1], w1, g2); g3 = mad(xr3[1], w1, g3);
            g0 = mad(xr0[2], w2, g0); g1 = mad(xr1[2], w2, g1); g2 = mad(xr2[2], w2, g2); g3 = mad(xr3[2], w2, g3);
            g0 = mad(xr0[3], w3, g0); g1 = mad(xr1[3], w3, g1); g2 = mad(xr2[3], w3, g2); g3 = mad(xr3[3], w3, g3);
            g0 = mad(xr0[4], w4, g0); g1 = mad(xr1[4], w4, g1); g2 = mad(xr2[4], w4, g2); g3 = mad(xr3[4], w4, g3);
            g0 = mad(xr0[5], w5, g0); g1 = mad(xr1[5], w5, g1); g2 = mad(xr2[5], w5, g2); g3 = mad(xr3[5], w5, g3);
            g0 = mad(xr0[6], w6, g0); g1 = mad(xr1[6], w6, g1); g2 = mad(xr2[6], w6, g2); g3 = mad(xr3[6], w6, g3);
            g0 = mad(xr0[7], w7, g0); g1 = mad(xr1[7], w7, g1); g2 = mad(xr2[7], w7, g2); g3 = mad(xr3[7], w7, g3);
        }
        const float sf = (float)sc;
        acc0 += sf * ((float)g0.x + (float)g0.y + (float)g0.z + (float)g0.w);
        acc1 += sf * ((float)g1.x + (float)g1.y + (float)g1.z + (float)g1.w);
        acc2 += sf * ((float)g2.x + (float)g2.y + (float)g2.z + (float)g2.w);
        acc3 += sf * ((float)g3.x + (float)g3.y + (float)g3.z + (float)g3.w);
    }

    Y[(size_t)m0 * N + n] = acc0;
    if (m0 + 1 < M) Y[(size_t)(m0 + 1) * N + n] = acc1;
    if (m0 + 2 < M) Y[(size_t)(m0 + 2) * N + n] = acc2;
    if (m0 + 3 < M) Y[(size_t)(m0 + 3) * N + n] = acc3;
}

// Fast branchless unpack: store nibbles offset-binary (+8) or XOR 8 -> subtract 8.0h in FP16!
inline half4 unpack_s4_lo_fast(uint word) {
    uint4 u = (uint4)((word & 0xFu) ^ 8u, ((word >> 4) & 0xFu) ^ 8u,
                      ((word >> 8) & 0xFu) ^ 8u, ((word >> 12) & 0xFu) ^ 8u);
    return convert_half4(u) - (half4)(8.0h);
}
inline half4 unpack_s4_hi_fast(uint word) {
    uint4 u = (uint4)(((word >> 16) & 0xFu) ^ 8u, ((word >> 20) & 0xFu) ^ 8u,
                      ((word >> 24) & 0xFu) ^ 8u, ((word >> 28) & 0xFu) ^ 8u);
    return convert_half4(u) - (half4)(8.0h);
}

// Register-lean 4x2 (4 M-rows x 2 N-cols, ZERO spill, 2x X reuse, 100% coalesced N!)
__kernel void tgpu_w4a16_m4n2(
    __global const half4* __restrict__ X,
    __global const uint4* __restrict__ Q,
    __global const half*  __restrict__ WScale,
    __global float*       __restrict__ Y,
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

            #define STEP_WORD(idx, w0, w1) { \
                half4 a0 = xr0[idx], a1 = xr1[idx], a2 = xr2[idx], a3 = xr3[idx]; \
                half4 u0 = unpack_s4_lo_fast(w0), v0 = unpack_s4_lo_fast(w1); \
                g0a = mad(a0, u0, g0a); g1a = mad(a1, u0, g1a); g2a = mad(a2, u0, g2a); g3a = mad(a3, u0, g3a); \
                g0b = mad(a0, v0, g0b); g1b = mad(a1, v0, g1b); g2b = mad(a2, v0, g2b); g3b = mad(a3, v0, g3b); \
                a0 = xr0[idx+1]; a1 = xr1[idx+1]; a2 = xr2[idx+1]; a3 = xr3[idx+1]; \
                u0 = unpack_s4_hi_fast(w0); v0 = unpack_s4_hi_fast(w1); \
                g0a = mad(a0, u0, g0a); g1a = mad(a1, u0, g1a); g2a = mad(a2, u0, g2a); g3a = mad(a3, u0, g3a); \
                g0b = mad(a0, v0, g0b); g1b = mad(a1, v0, g1b); g2b = mad(a2, v0, g2b); g3b = mad(a3, v0, g3b); \
            }
            STEP_WORD(0, qp0.x, qp1.x);
            STEP_WORD(2, qp0.y, qp1.y);
            STEP_WORD(4, qp0.z, qp1.z);
            STEP_WORD(6, qp0.w, qp1.w);
            #undef STEP_WORD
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
)CL";

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("Usage: bench_tgpu <ref2va_layer0.tgpu> [M=1300] [optional.safetensors]\n");
        return 1;
    }
    const std::string tgpu_path = argv[1];
    const int M = (argc >= 3) ? std::atoi(argv[2]) : 1300;
    const std::string st_path = (argc >= 4) ? argv[3] : "";

    std::ifstream ifs(tgpu_path, std::ios::binary);
    if (!ifs) { std::fprintf(stderr, "Failed to open %s\n", tgpu_path.c_str()); return 1; }
    pih3::TgpuHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (hdr.magic != pih3::kTgpuMagic) { std::fprintf(stderr, "Invalid .tgpu magic!\n"); return 1; }
    std::printf("Loaded .tgpu: layers=%u stride=%.1f MiB | M=%d\n", hdr.num_layers, hdr.layer_stride / (1024.0 * 1024.0), M);

    std::vector<std::uint8_t> blob(hdr.layer_stride);
    auto t_io0 = std::chrono::steady_clock::now();
    ifs.seekg(hdr.layers_offset);
    ifs.read(reinterpret_cast<char*>(blob.data()), hdr.layer_stride);
    double io_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_io0).count();
    std::printf("Single sequential read of Layer 0 blob (%.1f MiB): %.1f ms (%.2f GB/s)\n",
                hdr.layer_stride / (1024.0 * 1024.0), io_ms, (hdr.layer_stride / 1e9) / (io_ms / 1e3));

    auto& cl = pih3::OpenCLRuntime::global();
    if (!cl.available()) { std::fprintf(stderr, "OpenCL unavailable!\n"); return 1; }
    std::printf("OpenCL device: %s\n", cl.device_name().c_str());

    constexpr std::uint64_t kClMemReadOnly = (1ULL << 2);
    constexpr std::uint64_t kClMemWriteOnly = (1ULL << 1);
    constexpr std::uint64_t kClMemCopyHostPtr = (1ULL << 5);

    void* prog = cl.build_program(kTgpuClKernel, "-cl-fast-relaxed-math");
    if (!prog) { std::fprintf(stderr, "Failed to compile .tgpu OpenCL kernel!\n"); return 1; }
    void* k_m4 = cl.create_kernel(prog, "tgpu_w4a16_m4n1");
    void* k_m4n2 = cl.create_kernel(prog, "tgpu_w4a16_m4n2");

    std::unique_ptr<pih3::SafetensorsFile> st;
    if (!st_path.empty()) st = std::make_unique<pih3::SafetensorsFile>(st_path);

    struct Case { const char* name; const char* st_key; const pih3::TgpuLinearDesc* desc; };
    Case cases[4] = {
        {"qkv_proj", "blocks.0.attn.qkv_proj", &hdr.qkv},
        {"out_proj", "blocks.0.attn.out_proj", &hdr.out_proj},
        {"mlp.fc1 ", "blocks.0.mlp.fc1",       &hdr.fc1},
        {"mlp.fc2 ", "blocks.0.mlp.fc2",       &hdr.fc2},
    };

    double sum_neon_ms = 0.0, sum_old_cl_ms = 0.0, sum_m4_ms = 0.0, sum_m8_ms = 0.0;
    double sum_gflops_total = 0.0;

    for (const auto& c : cases) {
        const int N = c.desc->N, K = c.desc->K;
        const double gflops = 2.0 * M * N * K / 1e9;
        sum_gflops_total += gflops;

        // Deterministic input activations
        std::vector<float> x_f32(static_cast<std::size_t>(M) * K);
        for (std::size_t i = 0; i < x_f32.size(); ++i) x_f32[i] = std::sin(0.001f * (i % 4099)) * 0.5f;

        // Prepare x_smooth_f16 = x / smooth_scale
        const auto* sm_f16 = reinterpret_cast<const pih3::fp16_t*>(blob.data() + c.desc->smooth_scale_off);
        std::vector<pih3::fp16_t> x_f16(x_f32.size());
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                float s = pih3::fp16_to_f32(sm_f16[k]);
                float v = (std::fabs(s) > 1e-6f) ? (x_f32[static_cast<std::size_t>(m) * K + k] / s) : x_f32[static_cast<std::size_t>(m) * K + k];
                x_f16[static_cast<std::size_t>(m) * K + k] = pih3::f32_to_fp16(v);
            }
        }

        // Upload to OpenCL
        void* d_x = cl.alloc_buffer(x_f16.size() * 2, kClMemReadOnly | kClMemCopyHostPtr, x_f16.data());
        void* d_q = cl.alloc_buffer(c.desc->q_packed_bytes, kClMemReadOnly | kClMemCopyHostPtr, blob.data() + c.desc->q_packed_off);
        void* d_s = cl.alloc_buffer(c.desc->w_scale_bytes, kClMemReadOnly | kClMemCopyHostPtr, blob.data() + c.desc->w_scale_off);
        void* d_y = cl.alloc_buffer(static_cast<std::size_t>(M) * N * 4, kClMemWriteOnly, nullptr);

        auto run_k = [&](void* kn, int m_tile, int n_tile, double& out_ms, std::vector<float>& y_out) {
            cl.set_kernel_arg(kn, 0, sizeof(void*), &d_x);
            cl.set_kernel_arg(kn, 1, sizeof(void*), &d_q);
            cl.set_kernel_arg(kn, 2, sizeof(void*), &d_s);
            cl.set_kernel_arg(kn, 3, sizeof(void*), &d_y);
            cl.set_kernel_arg(kn, 4, sizeof(int), &M);
            cl.set_kernel_arg(kn, 5, sizeof(int), &N);
            cl.set_kernel_arg(kn, 6, sizeof(int), &K);
            std::size_t lws[2] = {64, 1};
            std::size_t n_groups = ((std::size_t)N + (64 * n_tile) - 1) / (64 * n_tile);
            std::size_t gws[2] = {n_groups * 64, (std::size_t)((M + m_tile - 1) / m_tile)};
            // Warmup
            cl.enqueue_ndrange(kn, 2, gws, lws);
            cl.finish();
            auto t0 = std::chrono::steady_clock::now();
            cl.enqueue_ndrange(kn, 2, gws, lws);
            cl.finish();
            out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            y_out.resize(static_cast<std::size_t>(M) * N);
            cl.read_buffer(d_y, y_out.data(), y_out.size() * 4, true);
        };

        double m4_ms = 0, m8_ms = 0;
        std::vector<float> y_m4, y_m8;
        run_k(k_m4, 4, 1, m4_ms, y_m4);
        run_k(k_m4n2, 4, 2, m8_ms, y_m8);

        cl.release_buffer(d_x); cl.release_buffer(d_q); cl.release_buffer(d_s); cl.release_buffer(d_y);

        // Exact CPU FP32 reference on first 16 rows from .tgpu weights for cosine similarity
        const int ref_m = std::min(M, 16);
        std::vector<float> y_ref(static_cast<std::size_t>(ref_m) * N, 0.0f);
        const std::uint8_t* qp_base = blob.data() + c.desc->q_packed_off;
        const pih3::fp16_t* sc_base = reinterpret_cast<const pih3::fp16_t*>(blob.data() + c.desc->w_scale_off);
        for (int n = 0; n < N; ++n) {
            for (int g = 0; g < K / 256; ++g) {
                float sc = pih3::fp16_to_f32(sc_base[g * N + n]);
                for (int sub = 0; sub < 8; ++sub) {
                    int kb = g * 8 + sub;
                    const std::uint8_t* qb = qp_base + (static_cast<std::size_t>(kb) * N + n) * 16;
                    float w32[32];
                    for (int b = 0; b < 16; ++b) {
                        int lo = qb[b] & 0xF; if (lo >= 8) lo -= 16;
                        int hi = (qb[b] >> 4) & 0xF; if (hi >= 8) hi -= 16;
                        w32[2 * b] = lo * sc;
                        w32[2 * b + 1] = hi * sc;
                    }
                    for (int m = 0; m < ref_m; ++m) {
                        const pih3::fp16_t* xr = x_f16.data() + static_cast<std::size_t>(m) * K + kb * 32;
                        float s = 0.0f;
                        for (int j = 0; j < 32; ++j) s += pih3::fp16_to_f32(xr[j]) * w32[j];
                        y_ref[static_cast<std::size_t>(m) * N + n] += s;
                    }
                }
            }
        }
        std::vector<float> y_m4_sub(y_m4.begin(), y_m4.begin() + static_cast<std::size_t>(ref_m) * N);
        std::vector<float> y_m8_sub(y_m8.begin(), y_m8.begin() + static_cast<std::size_t>(ref_m) * N);
        double cos_m4 = cosine_sim(y_ref, y_m4_sub);
        double cos_m8 = cosine_sim(y_ref, y_m8_sub);

        double neon_ms = 0.0, oldcl_ms = 0.0;
        if (st) {
            auto lv = st->inspect_w4a8_layer(c.st_key);
            pih3::W4A8Weight w{};
            w.N = N; w.K = K; w.group_size = lv.group_size; w.rank = 0;
            w.q_weight = reinterpret_cast<const std::uint8_t*>(lv.q_weight->data);
            w.w_scale = reinterpret_cast<const pih3::fp16_t*>(lv.w_scale->data);
            w.smooth_scale = lv.smooth_scale ? reinterpret_cast<const pih3::bf16_t*>(lv.smooth_scale->data) : nullptr;
            pih3::CodedActivation coded;
            pih3::quantize_activations_w4a8(x_f32.data(), M, K, w, coded);
            std::vector<float> y_neon(static_cast<std::size_t>(M) * N);
            auto tn0 = std::chrono::steady_clock::now();
            pih3::w4a8_gemm_neon(coded, w, y_neon.data());
            neon_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
            std::vector<float> y_oldcl(static_cast<std::size_t>(M) * N);
            auto tc0 = std::chrono::steady_clock::now();
            pih3::w4a8_gemm_opencl(coded, w, y_oldcl.data());
            oldcl_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        }

        sum_neon_ms += neon_ms; sum_old_cl_ms += oldcl_ms; sum_m4_ms += m4_ms; sum_m8_ms += m8_ms;

        std::printf("[%s %5dx%5d] TGPU-M4N1: %6.1f ms (%5.1f GFLOPS, cos=%.5f) | TGPU-M4N2: %6.1f ms (%5.1f GFLOPS, cos=%.5f)\n",
                    c.name, N, K,
                    m4_ms, gflops / (m4_ms / 1e3), cos_m4,
                    m8_ms, gflops / (m8_ms / 1e3), cos_m8);
    }

    std::printf("\n=== FULL BLOCK 0 GEMM SUMMARY (M=%d, %.1f GFLOPs) ===\n", M, sum_gflops_total);
    std::printf("  Current NEON i8mm:      %7.1f ms  (%5.1f GFLOPS)\n", sum_neon_ms, sum_gflops_total / (sum_neon_ms / 1e3));
    std::printf("  Current Old OpenCL:     %7.1f ms  (%5.1f GFLOPS)\n", sum_old_cl_ms, sum_gflops_total / (sum_old_cl_ms / 1e3));
    std::printf("  NEW .tgpu OpenCL (M4N1): %7.1f ms  (%5.1f GFLOPS)\n", sum_m4_ms, sum_gflops_total / (sum_m4_ms / 1e3));
    std::printf("  NEW .tgpu OpenCL (M4N2): %7.1f ms  (%5.1f GFLOPS)\n", sum_m8_ms, sum_gflops_total / (sum_m8_ms / 1e3));
    return 0;
}
