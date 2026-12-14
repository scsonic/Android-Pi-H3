#include "pih3/attention.h"
#include "pih3/cache_plan.h"
#include "pih3/h3_model.h"
#include "pih3/opencl_runtime.h"
#include "pih3/ring_feeder.h"
#include "pih3/thread_pool.h"
#include "pih3/w4a8.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace pih3;

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

int main() {
    std::printf("=== PiH3-Native Qualcomm QCS8550 Full Matrix Benchmark (Real MiniMax-H3 5376-dim, G=256, r=32) ===\n");
    std::printf("CPU ThreadPool: %d threads (ARMv8.6 i8mm/SDOT) | OpenCL: %s\n\n",
                ThreadPool::global().num_threads(),
                OpenCLRuntime::global().available() ? OpenCLRuntime::global().device_name().c_str() : "OFF");

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 1. Exact Tela W4A8 (G=256, Walsh-Hadamard) Accuracy Gate
    {
        const int M = 128, K = 1024, N = 1024, G = 256;
        std::vector<float> x(static_cast<std::size_t>(M) * K);
        std::vector<float> wf(static_cast<std::size_t>(N) * K);
        for (auto& v : x) v = dist(rng);
        for (auto& v : wf) v = dist(rng) * 0.1f;
        auto packed = quantize_weight_w4a8(wf.data(), N, K, G, true);
        auto w = packed.view();

        std::vector<float> y_ref(static_cast<std::size_t>(M) * N), y_neon(y_ref.size()), y_cl(y_ref.size());
        w4a8_gemm_reference(x.data(), M, w, y_ref.data());
        CodedActivation coded;
        quantize_activations_w4a8(x.data(), M, K, w, coded);
        w4a8_gemm_neon(coded, w, y_neon.data());
        bool cl_ok = OpenCLRuntime::global().available() && w4a8_gemm_opencl(coded, w, y_cl.data());
        std::printf("[Gate 1: W4A8 G=256 Accuracy] NEON cos=%.6f | OpenCL ok=%d cos=%.6f\n",
                    cosine_sim(y_ref, y_neon), cl_ok ? 1 : 0, cl_ok ? cosine_sim(y_ref, y_cl) : 0.0);
    }

    // 2. Real MiniMax-H3 Block Linear Benchmarks (K=5376, G=256, r=32)
    struct GemmCase { const char* name; int M; int N; int K; bool swiglu; };
    const GemmCase gemm_cases[] = {
        {"qkv_proj (M=512)",  512,  21504, 5376, false},
        {"out_proj (M=512)",  512,  5376,  7168, false},
        {"mlp.fc1 SwiGLU",    512,  28672, 5376, true},
        {"mlp.fc2 (M=512)",   512,  5376,  14336, false},
    };
    std::printf("\n[Gate 2: Real MiniMax-H3 5376-dim W4A8 Kernels (G=256)]\n");
    double sum_neon_ms = 0.0;
    for (const auto& c : gemm_cases) {
        std::vector<float> x(static_cast<std::size_t>(c.M) * c.K);
        std::vector<std::uint8_t> qw(static_cast<std::size_t>(c.N) * (c.K / 2), 0x35);
        std::vector<fp16_t> ws(static_cast<std::size_t>(c.N) * (c.K / 256), f32_to_fp16(0.01f));
        for (auto& v : x) v = dist(rng) * 0.5f;
        W4A8Weight w;
        w.q_weight = qw.data();
        w.w_scale = ws.data();
        w.N = c.N; w.K = c.K; w.group_size = 256; w.use_hadamard = true;

        CodedActivation coded;
        auto tq0 = std::chrono::steady_clock::now();
        quantize_activations_w4a8(x.data(), c.M, c.K, w, coded);
        auto tq1 = std::chrono::steady_clock::now();

        std::vector<float> y(static_cast<std::size_t>(c.M) * (c.swiglu ? (c.N / 2) : c.N));
        auto tg0 = std::chrono::steady_clock::now();
        if (c.swiglu) w4a8_swiglu_neon(coded, w, y.data());
        else w4a8_gemm_neon(coded, w, y.data());
        auto tg1 = std::chrono::steady_clock::now();

        double q_ms = std::chrono::duration<double, std::milli>(tq1 - tq0).count();
        double g_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
        double gops = (2.0 * c.M * c.N * c.K) / (g_ms * 1e6);
        sum_neon_ms += q_ms + g_ms;
        double cl_gops = 0.0, cl_ms = 0.0;
        if (!c.swiglu && OpenCLRuntime::global().available()) {
            // Warmup persistent cl_mem buffer cache, then time steady-state OpenCL
            w4a8_gemm_opencl(coded, w, y.data());
            auto tc0 = std::chrono::steady_clock::now();
            w4a8_gemm_opencl(coded, w, y.data());
            auto tc1 = std::chrono::steady_clock::now();
            cl_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            cl_gops = (2.0 * c.M * c.N * c.K) / (cl_ms * 1e6);
        }
        std::printf("  %-18s : quant=%5.1f ms | NEON i8mm=%6.1f ms (%5.1f GOPS) | OpenCL=%6.1f ms (%5.1f GOPS)\n",
                    c.name, q_ms, g_ms, gops, cl_ms, cl_gops);
    }
    std::printf("  => Total 1-layer W4A8 linear time (M=512): %.1f ms (%.2f s)\n", sum_neon_ms, sum_neon_ms / 1000.0);

    // 3. Attention Scaling Matrix (8 heads x D=128 across N = 1024, 2048, 4096)
    std::printf("\n[Gate 3: Attention Scaling Matrix (8h x D=128 -> extrapolate x7 for 56h)]\n");
    for (int N : {1024, 2048, 4096}) {
        const int heads = 8, D = 128;
        std::vector<float> Q(static_cast<std::size_t>(heads) * N * D);
        std::vector<float> K(Q.size()), V(Q.size()), o_f(Q.size()), o_s(Q.size()), o_sp(Q.size());
        for (auto& v : Q) v = dist(rng) * 0.5f;
        for (auto& v : K) v = dist(rng) * 0.5f;
        for (auto& v : V) v = dist(rng) * 0.5f;

        AttentionConfig cf; cf.mode = AttnMode::Flash2;
        auto t0 = std::chrono::steady_clock::now();
        attention_neon(Q.data(), K.data(), V.data(), o_f.data(), heads, N, D, cf);
        auto t1 = std::chrono::steady_clock::now();

        AttentionConfig cs; cs.mode = AttnMode::SageInt8;
        auto t2 = std::chrono::steady_clock::now();
        attention_neon(Q.data(), K.data(), V.data(), o_s.data(), heads, N, D, cs);
        auto t3 = std::chrono::steady_clock::now();

        AttentionConfig csp; csp.mode = AttnMode::SparkSage; csp.spark_keep_ratio = 0.20f; csp.dense_prefix_tokens = 128;
        AttentionStats st{};
        auto t4 = std::chrono::steady_clock::now();
        attention_neon(Q.data(), K.data(), V.data(), o_sp.data(), heads, N, D, csp, &st);
        auto t5 = std::chrono::steady_clock::now();

        double ms_f = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double ms_s = std::chrono::duration<double, std::milli>(t3 - t2).count();
        double ms_sp = std::chrono::duration<double, std::milli>(t5 - t4).count();
        std::printf("  N=%4d | Flash2=%7.1f ms | SageINT8=%7.1f ms (%.2fx, cos=%.6f) | Spark+Sage=%6.1f ms (%.2fx, blk=%llu/%llu)\n",
                    N, ms_f, ms_s, ms_f / ms_s, cosine_sim(o_f, o_s), ms_sp, ms_f / ms_sp,
                    static_cast<unsigned long long>(st.attended_kv_blocks),
                    static_cast<unsigned long long>(st.total_kv_blocks));
    }

    return 0;
}
