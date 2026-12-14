#pragma once

#include "pih3/dtypes.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pih3 {

struct W4A8Weight {
    const std::uint8_t* q_weight = nullptr; // [N, K/2] packed 2's complement signed 4-bit (lo=even, hi=odd)
    const fp16_t* w_scale = nullptr;        // [N, K/group_size] FP16 per-group scales
    const bf16_t* lora_up = nullptr;        // [N, rank] optional SVDQuant low-rank residual
    const bf16_t* lora_down = nullptr;      // [rank, K]
    const bf16_t* smooth_scale = nullptr;   // [K] optional SmoothQuant divisor
    const float* bias = nullptr;            // [N] optional FP32 bias
    int N = 0;
    int K = 0;
    int group_size = 128; // 64, 128, or 256
    int rank = 0;         // 0, 8..64
    bool use_hadamard = true;
};

struct CodedActivation {
    std::vector<std::int8_t> q_x;     // [M, K]
    std::vector<float> s_x;           // [M, K/group_size]
    std::vector<float> lora_t;        // [M, rank]
    int M = 0;
    int K = 0;
    int group_size = 128;
    int rank = 0;
};

// Fast in-place normalized Walsh-Hadamard Transform of length G (power of 2: 64, 128, 256)
void walsh_hadamard_inplace(float* x, int G) noexcept;

// SmoothQuant + SVD lora_down + WHT + per-group dynamic INT8 activation quantization (ARM64 NEON accelerated)
void quantize_activations_w4a8(const float* x, int M, int K, const W4A8Weight& w, CodedActivation& out);

// ARM64 NEON (SMMLA i8mm / SDOT dotprod) W4A8 GEMM: Y[M, N] = X_w4a8 @ W^T (+ SVD + bias)
void w4a8_gemm_neon(const CodedActivation& x, const W4A8Weight& w, float* y);

// ARM64 NEON Fused Dual-SwiGLU W4A8 GEMM:
// W has shape [2*H, K] where rows [0..H) are gate_proj and [H..2*H) are up_proj.
// Computes Y[M, H] = SiLU(gate) * up in one pass without materializing [M, 2*H].
void w4a8_swiglu_neon(const CodedActivation& x, const W4A8Weight& w, float* y);

// Reference FP32 dequant + matmul for exact unit-test verification
void w4a8_gemm_reference(const float* x, int M, const W4A8Weight& w, float* y);

// Pack an FP32 weight matrix [N, K] into Tela-compatible W4A8 format (WHT + per-group INT4)
struct PackedW4A8Storage {
    std::vector<std::uint8_t> q_weight;
    std::vector<fp16_t> w_scale;
    int N = 0;
    int K = 0;
    int group_size = 128;
    bool use_hadamard = true;

    W4A8Weight view() const noexcept {
        W4A8Weight w;
        w.q_weight = q_weight.data();
        w.w_scale = w_scale.data();
        w.N = N;
        w.K = K;
        w.group_size = group_size;
        w.use_hadamard = use_hadamard;
        return w;
    }
};

PackedW4A8Storage quantize_weight_w4a8(const float* w_f32, int N, int K, int group_size = 128, bool use_hadamard = true);

} // namespace pih3
