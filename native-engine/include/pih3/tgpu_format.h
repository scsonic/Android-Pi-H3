#pragma once

#include "pih3/dtypes.h"
#include "pih3/mmap_file.h"
#include "pih3/safetensors.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace pih3 {

// ASFT (Android SafeTensors) v2 magic ("ASFT0002" LE) with full backward compatibility for legacy "TGPU0002"
inline constexpr std::uint64_t kAsftMagic = 0x3230303054465341ULL; // "ASFT0002" LE
inline constexpr std::uint64_t kTgpuMagic = 0x3230303055504754ULL; // "TGPU0002" LE (legacy alias)
inline constexpr std::uint32_t kTgpuVersion = 2;
inline constexpr std::uint64_t kTgpuPageAlign = 4096;

// Per-linear-layer descriptor inside each 4KB-aligned per-layer blob.
// All offsets are relative to the start of the layer's contiguous blob.
// Note: q_packed nibbles are pre-shifted by +8 (unsigned [0..15] -> FP16 - 8.0h) for 1-instruction Adreno unpack!
struct TgpuLinearDesc {
    std::uint32_t N;                 // Output features (rows)
    std::uint32_t K;                 // Input features (cols, multiple of 256)
    std::uint32_t group_size;        // 256
    std::uint32_t svd_rank;          // 32
    std::uint64_t q_packed_off;      // uint4[K/32, N]  (16 bytes per [kb, n], coalesced along N, offset-binary +8)
    std::uint64_t q_packed_bytes;
    std::uint64_t w_scale_off;       // half[K/256, N]  (FP16, coalesced along N)
    std::uint64_t w_scale_bytes;
    std::uint64_t smooth_scale_off;  // half[K]         (FP16)
    std::uint64_t lora_down_off;     // half[32, K]     (FP16)
    std::uint64_t lora_up_off;       // half[32, N]     (FP16 transposed for coalesced GPU epilogue)
};

// Fixed-size TOC entry for all Global, Norm, AdaLN, LoRA, Overlay, and SolH3DWDHead tensors.
// Zero JSON parsing overhead — direct binary mmap lookup.
struct TgpuTensorEntry {
    char name[96];
    std::uint64_t offset;            // Absolute byte offset in .tgpu file
    std::uint64_t bytes;
    std::uint32_t dtype;             // Matches pih3::Dtype enum (F32=0, F16=1, BF16=2, U8=3, I8=4)
    std::uint32_t ndim;
    std::uint32_t shape[4];
};
static_assert(sizeof(TgpuTensorEntry) == 136, "TgpuTensorEntry must be 136 bytes");

// Fixed 4KB header at offset 0 of every .tgpu v2 file.
struct TgpuHeader {
    std::uint64_t magic;
    std::uint32_t version;
    std::uint32_t num_layers;
    std::uint32_t hidden_dim;        // 5376
    std::uint32_t inner_dim;         // 7168
    std::uint32_t ffn_dim;           // 14336
    std::uint32_t flags;             // bit 0: is_ref2va, bit 1: has_dwd, bit 2: has_adapter
    std::uint64_t layers_offset;     // 4KB aligned start of layer 0 blob
    std::uint64_t layer_stride;      // 4KB aligned fixed byte stride per layer
    std::uint64_t toc_offset;        // 4KB aligned array of TgpuTensorEntry
    std::uint32_t toc_count;
    std::uint32_t reserved_pad;
    TgpuLinearDesc qkv;
    TgpuLinearDesc out_proj;
    TgpuLinearDesc fc1;
    TgpuLinearDesc fc2;
    std::uint8_t reserved[4096 - 64 - 4 * sizeof(TgpuLinearDesc)];
};
static_assert(sizeof(TgpuHeader) == 4096, "TgpuHeader must be exactly 4096 bytes");

// Zero-copy mmap loader for self-contained .tgpu v2 files.
class TgpuFile {
public:
    explicit TgpuFile(const std::string& path);

    bool valid() const noexcept { return valid_; }
    const TgpuHeader& header() const noexcept { return hdr_; }
    bool is_ref2va() const noexcept { return (hdr_.flags & 1u) != 0; }
    bool has_dwd() const noexcept { return (hdr_.flags & 2u) != 0; }
    int num_layers() const noexcept { return static_cast<int>(hdr_.num_layers); }

    const std::uint8_t* layer_blob(int layer) const noexcept {
        return map_.data() + hdr_.layers_offset + static_cast<std::size_t>(layer) * hdr_.layer_stride;
    }
    void prefetch_layer(int layer) const noexcept {
        map_.advise_willneed(hdr_.layers_offset + static_cast<std::size_t>(layer) * hdr_.layer_stride, hdr_.layer_stride);
    }
    void evict_layer(int layer) const noexcept {
        map_.advise_dontneed(hdr_.layers_offset + static_cast<std::size_t>(layer) * hdr_.layer_stride, hdr_.layer_stride);
    }

    bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }
    const TensorView* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it != tensors_.end()) ? &it->second : nullptr;
    }

private:
    MappedFile map_;
    TgpuHeader hdr_{};
    bool valid_ = false;
    std::unordered_map<std::string, TensorView> tensors_;
};

// RAII handle holding GPU-cached weights (d_q, d_s, d_lu, optional d_ab) for ONE linear layer.
// Hoist this outside the token-chunk loop so weights are uploaded ONCE per layer instead of 4x-17x!
struct TgpuLinearGpuHandle {
    void* d_q = nullptr;
    void* d_s = nullptr;
    void* d_lu = nullptr;
    void* d_ab = nullptr;
    int Ra = 0;
    bool valid = false;

    TgpuLinearGpuHandle() = default;
    TgpuLinearGpuHandle(const std::uint8_t* layer_blob, const TgpuLinearDesc& desc,
                        const TensorView* adapter_lora_b = nullptr);
    ~TgpuLinearGpuHandle();
    TgpuLinearGpuHandle(const TgpuLinearGpuHandle&) = delete;
    TgpuLinearGpuHandle& operator=(const TgpuLinearGpuHandle&) = delete;
};

// High-throughput Adreno OpenCL Coalesced SoA W4A16 GEMM + SVDQuant rank=32 epilogue
bool tgpu_w4a16_gemm_opencl(const float* x_f32, int M,
                            const std::uint8_t* layer_blob, const TgpuLinearDesc& desc,
                            float* y_f32,
                            const TgpuLinearGpuHandle* preloaded = nullptr);

// High-throughput Adreno OpenCL Coalesced SoA W4A16 Fused Dual-SwiGLU (fc1 [2*H, K] -> [M, H])
bool tgpu_w4a16_swiglu_opencl(const float* x_f32, int M,
                              const std::uint8_t* layer_blob, const TgpuLinearDesc& desc,
                              float* y_f32,
                              const TensorView* lora_a = nullptr, const TensorView* lora_b = nullptr,
                              const TgpuLinearGpuHandle* preloaded = nullptr);

// Adreno OpenCL FP16xFP16 Dense GEMM for Blocks 46-49 Full FP16 Overlays (Y[M,N] = X[M,K] @ W[N,K]^T)
bool tgpu_f16_dense_opencl(const float* x_f32, int M, int K, const TensorView* w_f16, float* y_f32);

// Adreno OpenCL FP16xFP16 Fused Swapped SwiGLU for Blocks 46-49 FC1 Overlay (W is Diffusers [up, gate] [2H, K])
bool tgpu_f16_swiglu_swapped_opencl(const float* x_f32, int M, int K, const TensorView* w_f16, float* y_f32);

// RAII handle holding Vulkan DEVICE_LOCAL|HOST_VISIBLE UMA weights (q_packed, w_scale) for ONE linear layer.
struct TgpuVkLinearHandle {
    void* bq_buf = nullptr;
    void* bq_mem = nullptr;
    std::uint64_t bq_size = 0;
    void* bws_buf = nullptr;
    void* bws_mem = nullptr;
    std::uint64_t bws_size = 0;
    bool valid = false;

    TgpuVkLinearHandle() = default;
    TgpuVkLinearHandle(const std::uint8_t* layer_blob, const TgpuLinearDesc& desc);
    ~TgpuVkLinearHandle();
    TgpuVkLinearHandle(const TgpuVkLinearHandle&) = delete;
    TgpuVkLinearHandle& operator=(const TgpuVkLinearHandle&) = delete;
};

// Hybrid Vulkan 1.3 W4A8 (OpSDotAccSat dp4a) + ARM64 CPU SDOT W4A8 concurrent GEMM (~556-594 GFLOPS!)
bool tgpu_vulkan_available() noexcept;
bool tgpu_w4a8_gemm_vulkan_hybrid(const float* x_f32, int M,
                                  const std::uint8_t* layer_blob, const TgpuLinearDesc& desc,
                                  float* y_f32,
                                  const TgpuVkLinearHandle* preloaded = nullptr);
bool tgpu_w4a8_swiglu_vulkan_hybrid(const float* x_f32, int M,
                                    const std::uint8_t* layer_blob, const TgpuLinearDesc& desc,
                                    float* y_f32,
                                    const TensorView* lora_a = nullptr, const TensorView* lora_b = nullptr,
                                    const TgpuVkLinearHandle* preloaded = nullptr);

} // namespace pih3
