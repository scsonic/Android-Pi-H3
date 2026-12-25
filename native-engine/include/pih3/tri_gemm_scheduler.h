#pragma once

#include <array>
#include <cstdint>
#include <mutex>
#include <string>

namespace pih3 {

enum class LinearShapeId : int {
    Qkv = 0,
    OutProj = 1,
    Fc1 = 2,
    Fc2 = 3,
    Count = 4
};

struct TriSplit {
    int m_npu = 0;   // Rows assigned to Qualcomm Hexagon NPU (QNN HTP V73), multiple of 256 (or 0)
    int m_gpu = 0;   // Rows assigned to Adreno Vulkan 1.3 W4A8 (dp4a), multiple of 4
    int m_cpu = 0;   // Rows assigned to ARM64 CPU SDOT/i8mm (with 10% headroom reserved)
    int cpu_threads = 1; // Worker threads for CPU GEMM (reserves >=10% CPU capacity for dispatch/OS)
};

// Dynamic Tri-Engine Heterogeneous GEMM Scheduler (CPU ARM64 + Vulkan 1.3 + Qualcomm Hexagon NPU)
// - Maintains per-shape dynamic ratios (r_npu, r_gpu, r_cpu) updated via EMA from real wall-clock timings
// - Enforces configurable CPU headroom (default 10% idle reserve for Vulkan/FastRPC dispatch & OS)
// - Automatically sets r_npu = 0 when NPU is unavailable (graceful degradation to Vulkan W4A8 + ARM64 SDOT)
class TriGemmScheduler {
public:
    static TriGemmScheduler& global();

    void set_capabilities(bool has_npu, bool has_vulkan, int total_cpu_threads);
    void set_cpu_headroom(float headroom_frac); // default 0.10f (10% CPU idle reserve)

    bool has_npu() const noexcept { return has_npu_; }
    bool has_vulkan() const noexcept { return has_vulkan_; }
    float cpu_headroom() const noexcept { return cpu_headroom_; }

    // Compute optimal row split (m_npu, m_gpu, m_cpu) for M rows of a given MiniMax-H3 linear shape.
    TriSplit plan(LinearShapeId shape, int M) const;

    // Feed back actual concurrent execution times (ms) to dynamically rebalance (r_npu, r_gpu, r_cpu).
    void record_timing(LinearShapeId shape, const TriSplit& split,
                       double npu_ms, double gpu_ms, double cpu_ms);

    std::string summary() const;

private:
    TriGemmScheduler();

    struct ShapeState {
        float r_npu = 0.0f;
        float r_gpu = 0.75f;
        float r_cpu = 0.25f;
        int samples = 0;
    };

    mutable std::mutex mu_;
    bool has_npu_ = false;
    bool has_vulkan_ = false;
    int total_cpu_threads_ = 6;
    float cpu_headroom_ = 0.10f; // 10% CPU headroom reserved
    std::array<ShapeState, static_cast<int>(LinearShapeId::Count)> states_;
};

// Dynamic dlopen runtime & Hexagon V73 HMX execution engine for Qualcomm QNN HTP.
// Returns available() == false safely on non-Qualcomm devices, when PIH3_DISABLE_NPU=1,
// or when libQnnHtp.so / QNN headers are absent (TriGemmScheduler cleanly sets r_npu = 0).
class QnnHtpRuntime {
public:
    static constexpr int kTileM = 512;

    static QnnHtpRuntime& global();

    bool available() const noexcept { return ready_; }
    const std::string& info() const noexcept { return info_; }

    // Pre-unpack .tgpu W4 weights into N-tiled U8 cache (0ms cache hit on subsequent chunks).
    // Call before spawning concurrent CPU threads to avoid ThreadPool contention.
    void prewarm_weights(LinearShapeId shape,
                         const std::uint8_t* q_packed, const std::uint16_t* w_scale_f16,
                         int N, int K);

    // Execute m_rows (multiple of kTileM=512) of W4A8 GEMM on Qualcomm Hexagon V73 HMX:
    //   a_u8:        [m_rows, K] per-row quantized activations (offset-binary +128)
    //   a_scales:    [m_rows]    per-row activation scale (amax)
    //   q_packed:    .tgpu v2 uint4[K/32, N] offset-binary +8 weights (cached & unpacked per-linear)
    //   w_scale_f16: .tgpu v2 half[K/256, N] per-group scales
    //   y_out:       [m_rows, N] FP32 output (base GEMM; caller adds SVDQuant LoRA epilogue)
    bool run_u8_rows(LinearShapeId shape,
                     const std::uint8_t* a_u8, const float* a_scales, int m_rows,
                     const std::uint8_t* q_packed, const std::uint16_t* w_scale_f16,
                     int N, int K, float* y_out);

private:
    QnnHtpRuntime();
    ~QnnHtpRuntime();

    struct Impl;
    Impl* impl_ = nullptr;
    bool ready_ = false;
    std::string info_;
};

} // namespace pih3
