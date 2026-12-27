cmake_minimum_required(VERSION 3.22)
project(pih3_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(PIH3_ENABLE_OPENCL "Enable Qualcomm Adreno / generic OpenCL backend" ON)
option(PIH3_BUILD_TESTS "Build unit tests and roofline benchmarks" ON)

add_library(pih3_native STATIC
    src/core/mmap_file.cpp
    src/core/safetensors.cpp
    src/core/ring_feeder.cpp
    src/core/thread_pool.cpp
    src/kernels/w4a8_neon.cpp
    src/kernels/attn_neon.cpp
    src/kernels/cache_plan.cpp
    src/kernels/spectral_trace.cpp
    src/kernels/tri_gemm_scheduler.cpp
    src/models/h3_dit.cpp
    src/models/dwd_decoder.cpp
)

target_include_directories(pih3_native PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(ANDROID)
    # Qualcomm Snapdragon 8 Gen 2 (QCS8550) & modern ARMv8.6-A: enable NEON + fp16 + dotprod + i8mm + bf16
    target_compile_options(pih3_native PRIVATE
        -O3 -ffast-math -fno-math-errno
        -march=armv8.2-a+fp16+dotprod+i8mm+bf16
    )
    target_sources(pih3_native PRIVATE src/kernels/tgpu_vulkan.cpp)
    target_compile_definitions(pih3_native PUBLIC PIH3_HAS_VULKAN=1)
    target_link_libraries(pih3_native PUBLIC log android vulkan dl)

    set(PIH3_QNN_INCLUDE_DIR "/Users/scsonic/Documents/qairt/qairt/2.53.40.261203/include/QNN" CACHE PATH "Qualcomm QAIRT QNN headers directory")
    if(EXISTS "${PIH3_QNN_INCLUDE_DIR}/QnnInterface.h")
        target_include_directories(pih3_native PRIVATE "${PIH3_QNN_INCLUDE_DIR}")
        target_compile_definitions(pih3_native PUBLIC PIH3_HAS_QNN=1)
    endif()
elseif(APPLE)
    target_compile_options(pih3_native PRIVATE
        -O3 -ffast-math -fno-math-errno
        -mcpu=apple-m1
    )
else()
    target_compile_options(pih3_native PRIVATE -O3)
endif()

if(PIH3_ENABLE_OPENCL)
    target_sources(pih3_native PRIVATE
        src/gpu/opencl_runtime.cpp
        src/kernels/w4a8_opencl.cpp
        src/kernels/tgpu_opencl.cpp
        src/kernels/attn_opencl.cpp
    )
    target_compile_definitions(pih3_native PUBLIC PIH3_HAS_OPENCL=1)
    # Dynamically dlopen libOpenCL.so on Android (standard Adreno path, zero NDK stub link issues)
    if(ANDROID OR UNIX AND NOT APPLE)
        target_link_libraries(pih3_native PUBLIC dl)
    elseif(APPLE)
        find_library(OPENCL_FRAMEWORK OpenCL)
        if(OPENCL_FRAMEWORK)
            target_link_libraries(pih3_native PUBLIC ${OPENCL_FRAMEWORK})
        endif()
    endif()
endif()

if(PIH3_BUILD_TESTS)
    add_executable(pih3_bench
        apps/bench_main.cpp
    )
    target_link_libraries(pih3_bench PRIVATE pih3_native)
    if(NOT ANDROID)
        target_link_libraries(pih3_bench PRIVATE pthread)
    endif()

    add_executable(pih3_cli
        apps/pih3_cli.cpp
    )
    target_link_libraries(pih3_cli PRIVATE pih3_native)
    if(NOT ANDROID)
        target_link_libraries(pih3_cli PRIVATE pthread)
    endif()

    add_executable(bench_tgpu
        apps/bench_tgpu.cpp
    )
    target_link_libraries(bench_tgpu PRIVATE pih3_native)
    if(NOT ANDROID)
        target_link_libraries(bench_tgpu PRIVATE pthread)
    endif()

    if(ANDROID)
        add_executable(bench_vk_w4a8
            apps/bench_vk_w4a8.cpp
        )
        target_compile_options(bench_vk_w4a8 PRIVATE -march=armv8.2-a+dotprod+fp16+i8mm)
        target_link_libraries(bench_vk_w4a8 PRIVATE pih3_native vulkan)

        set(QNN_INCLUDE_DIR "/Users/scsonic/Documents/qairt/qairt/2.53.40.261203/include/QNN")
        if(EXISTS "${QNN_INCLUDE_DIR}/QnnInterface.h")
            add_executable(bench_qnn_htp apps/bench_qnn_htp.cpp)
            target_include_directories(bench_qnn_htp PRIVATE "${QNN_INCLUDE_DIR}")
            target_link_libraries(bench_qnn_htp PRIVATE dl log)
        endif()
    endif()
endif()
