cmake_minimum_required(VERSION 3.24)
project(PiH3Video LANGUAGES Swift CXX OBJCXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_Swift_LANGUAGE_VERSION 5.9)

if(DEFINED ENV{MNN_ROOT} AND EXISTS "$ENV{MNN_ROOT}/include")
    set(MNN_ROOT "$ENV{MNN_ROOT}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../mnn-src/include")
    get_filename_component(MNN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../mnn-src" ABSOLUTE)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../MNN/include")
    get_filename_component(MNN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../MNN" ABSOLUTE)
else()
    set(MNN_ROOT "/Users/scsonic/Documents/MNN")
endif()

set(MNN_IOS_BUILD "${MNN_ROOT}/build_ios_pih3" CACHE PATH "Path to MNN iOS static build directory")

add_executable(PiH3Video MACOSX_BUNDLE
    PiH3Video/PiH3VideoApp.swift
    PiH3Video/Models/PiH3Models.swift
    PiH3Video/Estimator/ComputeEstimator.swift
    PiH3Video/Media/VideoMp4Muxer.swift
    PiH3Video/Data/TaskQueueStore.swift
    PiH3Video/Bridge/PiH3MetalBridge.h
    PiH3Video/Bridge/PiH3MetalBridge.mm
)

target_include_directories(PiH3Video PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/PiH3Video/Bridge"
    "${MNN_ROOT}/include"
    "${MNN_ROOT}/transformers/diffusion/engine/include"
)

# Static MNN build bundles MNN + Metal + Express + OpenCV + LLM + Diffusion into libMNN.a
set(MNN_LIBS
    "-Wl,-force_load,${MNN_IOS_BUILD}/libMNN.a"
)

target_link_libraries(PiH3Video PRIVATE
    ${MNN_LIBS}
    "-framework Foundation"
    "-framework UIKit"
    "-framework SwiftUI"
    "-framework Metal"
    "-framework MetalPerformanceShaders"
    "-framework AVFoundation"
    "-framework AVKit"
    "-framework CoreMedia"
    "-framework CoreVideo"
    "-framework CoreGraphics"
    "-framework Photos"
    "-lc++"
)

set_target_properties(PiH3Video PROPERTIES
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/PiH3Video/Info.plist"
    XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "com.example.pih3video.ios"
    XCODE_ATTRIBUTE_SWIFT_OBJC_BRIDGING_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/PiH3Video/Bridge/PiH3Video-Bridging-Header.h"
    XCODE_ATTRIBUTE_CODE_SIGN_ENTITLEMENTS "${CMAKE_CURRENT_SOURCE_DIR}/PiH3Video/PiH3Video.entitlements"
    XCODE_ATTRIBUTE_IPHONEOS_DEPLOYMENT_TARGET "16.0"
    XCODE_ATTRIBUTE_TARGETED_DEVICE_FAMILY "1,2"
    XCODE_ATTRIBUTE_ENABLE_BITCODE "NO"
    XCODE_ATTRIBUTE_CLANG_ENABLE_OBJC_ARC "YES"
)
