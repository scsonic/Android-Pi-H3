#pragma once

#include "pih3/w4a8.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace pih3 {

// Lightweight dynamic-dlopen OpenCL runtime for Qualcomm Adreno (zero NDK libOpenCL stub dependency).
class OpenCLRuntime {
public:
    OpenCLRuntime();
    ~OpenCLRuntime();

    OpenCLRuntime(const OpenCLRuntime&) = delete;
    OpenCLRuntime& operator=(const OpenCLRuntime&) = delete;

    bool available() const noexcept { return ready_; }
    const std::string& device_name() const noexcept { return device_name_; }
    const std::string& extensions() const noexcept { return extensions_; }

    void* context() const noexcept { return context_; }
    void* queue() const noexcept { return queue_; }
    void* device() const noexcept { return device_; }

    // Compile OpenCL C source into a cl_program (cached or on-demand)
    void* build_program(const char* source, const char* build_opts = "-cl-fast-relaxed-math");
    void* create_kernel(void* program, const char* name);
    void release_kernel(void* kernel);
    void release_program(void* program);

    void* alloc_buffer(std::size_t bytes, std::uint64_t flags, void* host_ptr = nullptr);
    void release_buffer(void* buf);
    bool write_buffer(void* buf, const void* src, std::size_t bytes, bool blocking = true);
    bool read_buffer(void* buf, void* dst, std::size_t bytes, bool blocking = true);
    bool set_kernel_arg(void* kernel, unsigned idx, std::size_t size, const void* val);
    bool enqueue_ndrange(void* kernel, unsigned work_dim, const std::size_t* global_size, const std::size_t* local_size);
    void finish();

    static OpenCLRuntime& global();

private:
    bool ready_ = false;
    void* lib_ = nullptr;
    void* platform_ = nullptr;
    void* device_ = nullptr;
    void* context_ = nullptr;
    void* queue_ = nullptr;
    std::string device_name_;
    std::string extensions_;
};

// Qualcomm Adreno OpenCL W4A8 GEMM & Fused Dual-SwiGLU
bool w4a8_gemm_opencl(const CodedActivation& x, const W4A8Weight& w, float* y);
bool w4a8_swiglu_opencl(const CodedActivation& x, const W4A8Weight& w, float* y);

} // namespace pih3
