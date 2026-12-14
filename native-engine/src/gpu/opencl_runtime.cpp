#include "pih3/opencl_runtime.h"

#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__APPLE__)
#include <OpenCL/opencl.h>
#define PIH3_CL_STATIC 1
#else
#include <dlfcn.h>
#define PIH3_CL_STATIC 0
#endif

namespace pih3 {

#if !PIH3_CL_STATIC
// Minimal OpenCL 1.2/2.0 C ABI declarations for dlopen on Qualcomm Android
using cl_int = std::int32_t;
using cl_uint = std::uint32_t;
using cl_ulong = std::uint64_t;
using cl_bool = cl_uint;
using cl_bitfield = cl_ulong;
using cl_device_type = cl_bitfield;
using cl_mem_flags = cl_bitfield;
using cl_platform_id = void*;
using cl_device_id = void*;
using cl_context = void*;
using cl_command_queue = void*;
using cl_mem = void*;
using cl_program = void*;
using cl_kernel = void*;
using cl_event = void*;

constexpr cl_device_type CL_DEVICE_TYPE_GPU = (1 << 2);
constexpr cl_uint CL_DEVICE_NAME = 0x102B;
constexpr cl_uint CL_DEVICE_EXTENSIONS = 0x1030;
constexpr cl_uint CL_PROGRAM_BUILD_LOG = 0x1183;
constexpr cl_mem_flags CL_MEM_READ_WRITE = (1 << 0);
constexpr cl_mem_flags CL_MEM_READ_ONLY = (1 << 2);
constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR = (1 << 5);

namespace {
struct ClApi {
    cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (*clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (*clGetDeviceInfo)(cl_device_id, cl_uint, std::size_t, void*, std::size_t*) = nullptr;
    cl_context (*clCreateContext)(const void*, cl_uint, const cl_device_id*, void*, void*, cl_int*) = nullptr;
    cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int*) = nullptr;
    cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const std::size_t*, cl_int*) = nullptr;
    cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = nullptr;
    cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, std::size_t, void*, std::size_t*) = nullptr;
    cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_mem (*clCreateBuffer)(cl_context, cl_mem_flags, std::size_t, void*, cl_int*) = nullptr;
    cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, std::size_t, std::size_t, const void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, std::size_t, std::size_t, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clSetKernelArg)(cl_kernel, cl_uint, std::size_t, const void*) = nullptr;
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const std::size_t*, const std::size_t*, const std::size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clFinish)(cl_command_queue) = nullptr;
    cl_int (*clReleaseMemObject)(cl_mem) = nullptr;
    cl_int (*clReleaseKernel)(cl_kernel) = nullptr;
    cl_int (*clReleaseProgram)(cl_program) = nullptr;
    cl_int (*clReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_int (*clReleaseContext)(cl_context) = nullptr;
};
ClApi g_cl;

template <class Fn>
bool load_sym(void* lib, const char* name, Fn& out) {
    out = reinterpret_cast<Fn>(::dlsym(lib, name));
    return out != nullptr;
}
} // namespace
#endif

OpenCLRuntime::OpenCLRuntime() {
#if PIH3_CL_STATIC
    cl_uint n_plat = 0;
    cl_platform_id plat = nullptr;
    if (clGetPlatformIDs(1, &plat, &n_plat) != CL_SUCCESS || n_plat == 0) return;
    cl_device_id dev = nullptr;
    if (clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) != CL_SUCCESS) return;
    cl_int err = 0;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    if (!ctx || err != CL_SUCCESS) return;
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);
    if (!q || err != CL_SUCCESS) {
        clReleaseContext(ctx);
        return;
    }
    char buf[512] = {};
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(buf) - 1, buf, nullptr);
    device_name_ = buf;
    char ext[4096] = {};
    clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, sizeof(ext) - 1, ext, nullptr);
    extensions_ = ext;
    platform_ = plat;
    device_ = dev;
    context_ = ctx;
    queue_ = q;
    ready_ = true;
#else
    const char* candidates[] = {
        "/vendor/lib64/libOpenCL.so",
        "/system/vendor/lib64/libOpenCL.so",
        "libOpenCL.so",
        "libOpenCL.so.1",
    };
    for (const char* path : candidates) {
        lib_ = ::dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (lib_) break;
    }
    if (!lib_) return;

    bool ok = true;
    ok &= load_sym(lib_, "clGetPlatformIDs", g_cl.clGetPlatformIDs);
    ok &= load_sym(lib_, "clGetDeviceIDs", g_cl.clGetDeviceIDs);
    ok &= load_sym(lib_, "clGetDeviceInfo", g_cl.clGetDeviceInfo);
    ok &= load_sym(lib_, "clCreateContext", g_cl.clCreateContext);
    ok &= load_sym(lib_, "clCreateCommandQueue", g_cl.clCreateCommandQueue);
    ok &= load_sym(lib_, "clCreateProgramWithSource", g_cl.clCreateProgramWithSource);
    ok &= load_sym(lib_, "clBuildProgram", g_cl.clBuildProgram);
    ok &= load_sym(lib_, "clGetProgramBuildInfo", g_cl.clGetProgramBuildInfo);
    ok &= load_sym(lib_, "clCreateKernel", g_cl.clCreateKernel);
    ok &= load_sym(lib_, "clCreateBuffer", g_cl.clCreateBuffer);
    ok &= load_sym(lib_, "clEnqueueWriteBuffer", g_cl.clEnqueueWriteBuffer);
    ok &= load_sym(lib_, "clEnqueueReadBuffer", g_cl.clEnqueueReadBuffer);
    ok &= load_sym(lib_, "clSetKernelArg", g_cl.clSetKernelArg);
    ok &= load_sym(lib_, "clEnqueueNDRangeKernel", g_cl.clEnqueueNDRangeKernel);
    ok &= load_sym(lib_, "clFinish", g_cl.clFinish);
    ok &= load_sym(lib_, "clReleaseMemObject", g_cl.clReleaseMemObject);
    ok &= load_sym(lib_, "clReleaseKernel", g_cl.clReleaseKernel);
    ok &= load_sym(lib_, "clReleaseProgram", g_cl.clReleaseProgram);
    ok &= load_sym(lib_, "clReleaseCommandQueue", g_cl.clReleaseCommandQueue);
    ok &= load_sym(lib_, "clReleaseContext", g_cl.clReleaseContext);
    if (!ok) return;

    cl_uint n_plat = 0;
    cl_platform_id plat = nullptr;
    if (g_cl.clGetPlatformIDs(1, &plat, &n_plat) != 0 || n_plat == 0) return;
    cl_device_id dev = nullptr;
    if (g_cl.clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) != 0) return;
    cl_int err = 0;
    cl_context ctx = g_cl.clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    if (!ctx || err != 0) return;
    cl_command_queue q = g_cl.clCreateCommandQueue(ctx, dev, 0, &err);
    if (!q || err != 0) {
        g_cl.clReleaseContext(ctx);
        return;
    }
    char buf[512] = {};
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(buf) - 1, buf, nullptr);
    device_name_ = buf;
    char ext[4096] = {};
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, sizeof(ext) - 1, ext, nullptr);
    extensions_ = ext;
    platform_ = plat;
    device_ = dev;
    context_ = ctx;
    queue_ = q;
    ready_ = true;
#endif
}

OpenCLRuntime::~OpenCLRuntime() {
#if PIH3_CL_STATIC
    if (queue_) clReleaseCommandQueue(static_cast<cl_command_queue>(queue_));
    if (context_) clReleaseContext(static_cast<cl_context>(context_));
#else
    if (queue_ && g_cl.clReleaseCommandQueue) g_cl.clReleaseCommandQueue(queue_);
    if (context_ && g_cl.clReleaseContext) g_cl.clReleaseContext(context_);
    if (lib_) ::dlclose(lib_);
#endif
}

OpenCLRuntime& OpenCLRuntime::global() {
    static OpenCLRuntime rt;
    return rt;
}

void* OpenCLRuntime::build_program(const char* source, const char* build_opts) {
    if (!ready_) return nullptr;
    const std::size_t len = std::strlen(source);
    cl_int err = 0;
#if PIH3_CL_STATIC
    cl_program prog = clCreateProgramWithSource(static_cast<cl_context>(context_), 1, &source, &len, &err);
    if (!prog || err != CL_SUCCESS) return nullptr;
    cl_device_id dev = static_cast<cl_device_id>(device_);
    err = clBuildProgram(prog, 1, &dev, build_opts, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        std::size_t log_sz = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string log(log_sz, '\0');
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
        std::fprintf(stderr, "[OpenCL] build failed (%d):\n%s\n", err, log.c_str());
        clReleaseProgram(prog);
        return nullptr;
    }
    return prog;
#else
    cl_program prog = g_cl.clCreateProgramWithSource(context_, 1, &source, &len, &err);
    if (!prog || err != 0) return nullptr;
    cl_device_id dev = device_;
    err = g_cl.clBuildProgram(prog, 1, &dev, build_opts, nullptr, nullptr);
    if (err != 0) {
        std::size_t log_sz = 0;
        g_cl.clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string log(log_sz, '\0');
        g_cl.clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
        std::fprintf(stderr, "[OpenCL] build failed (%d):\n%s\n", err, log.c_str());
        g_cl.clReleaseProgram(prog);
        return nullptr;
    }
    return prog;
#endif
}

void* OpenCLRuntime::create_kernel(void* program, const char* name) {
    if (!ready_ || !program) return nullptr;
    cl_int err = 0;
#if PIH3_CL_STATIC
    return clCreateKernel(static_cast<cl_program>(program), name, &err);
#else
    return g_cl.clCreateKernel(program, name, &err);
#endif
}

void OpenCLRuntime::release_kernel(void* kernel) {
    if (!kernel) return;
#if PIH3_CL_STATIC
    clReleaseKernel(static_cast<cl_kernel>(kernel));
#else
    g_cl.clReleaseKernel(kernel);
#endif
}

void OpenCLRuntime::release_program(void* program) {
    if (!program) return;
#if PIH3_CL_STATIC
    clReleaseProgram(static_cast<cl_program>(program));
#else
    g_cl.clReleaseProgram(program);
#endif
}

void* OpenCLRuntime::alloc_buffer(std::size_t bytes, std::uint64_t flags, void* host_ptr) {
    if (!ready_ || bytes == 0) return nullptr;
    cl_int err = 0;
#if PIH3_CL_STATIC
    return clCreateBuffer(static_cast<cl_context>(context_), static_cast<cl_mem_flags>(flags), bytes, host_ptr, &err);
#else
    return g_cl.clCreateBuffer(context_, static_cast<cl_mem_flags>(flags), bytes, host_ptr, &err);
#endif
}

void OpenCLRuntime::release_buffer(void* buf) {
    if (!buf) return;
#if PIH3_CL_STATIC
    clReleaseMemObject(static_cast<cl_mem>(buf));
#else
    g_cl.clReleaseMemObject(buf);
#endif
}

bool OpenCLRuntime::write_buffer(void* buf, const void* src, std::size_t bytes, bool blocking) {
    if (!ready_ || !buf) return false;
#if PIH3_CL_STATIC
    return clEnqueueWriteBuffer(static_cast<cl_command_queue>(queue_), static_cast<cl_mem>(buf),
                                blocking ? CL_TRUE : CL_FALSE, 0, bytes, src, 0, nullptr, nullptr) == CL_SUCCESS;
#else
    return g_cl.clEnqueueWriteBuffer(queue_, buf, blocking ? 1 : 0, 0, bytes, src, 0, nullptr, nullptr) == 0;
#endif
}

bool OpenCLRuntime::read_buffer(void* buf, void* dst, std::size_t bytes, bool blocking) {
    if (!ready_ || !buf) return false;
#if PIH3_CL_STATIC
    return clEnqueueReadBuffer(static_cast<cl_command_queue>(queue_), static_cast<cl_mem>(buf),
                               blocking ? CL_TRUE : CL_FALSE, 0, bytes, dst, 0, nullptr, nullptr) == CL_SUCCESS;
#else
    return g_cl.clEnqueueReadBuffer(queue_, buf, blocking ? 1 : 0, 0, bytes, dst, 0, nullptr, nullptr) == 0;
#endif
}

bool OpenCLRuntime::set_kernel_arg(void* kernel, unsigned idx, std::size_t size, const void* val) {
    if (!ready_ || !kernel) return false;
#if PIH3_CL_STATIC
    return clSetKernelArg(static_cast<cl_kernel>(kernel), idx, size, val) == CL_SUCCESS;
#else
    return g_cl.clSetKernelArg(kernel, idx, size, val) == 0;
#endif
}

bool OpenCLRuntime::enqueue_ndrange(void* kernel, unsigned work_dim, const std::size_t* global_size, const std::size_t* local_size) {
    if (!ready_ || !kernel) return false;
#if PIH3_CL_STATIC
    return clEnqueueNDRangeKernel(static_cast<cl_command_queue>(queue_), static_cast<cl_kernel>(kernel),
                                  work_dim, nullptr, global_size, local_size, 0, nullptr, nullptr) == CL_SUCCESS;
#else
    return g_cl.clEnqueueNDRangeKernel(queue_, kernel, work_dim, nullptr, global_size, local_size, 0, nullptr, nullptr) == 0;
#endif
}

void OpenCLRuntime::finish() {
    if (!ready_) return;
#if PIH3_CL_STATIC
    clFinish(static_cast<cl_command_queue>(queue_));
#else
    g_cl.clFinish(queue_);
#endif
}

} // namespace pih3
