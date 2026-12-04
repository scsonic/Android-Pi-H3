cmake_minimum_required(VERSION 3.22.1)
project(pih3_jni LANGUAGES CXX)

if(DEFINED ENV{MNN_ROOT} AND EXISTS "$ENV{MNN_ROOT}/include")
    set(MNN_ROOT "$ENV{MNN_ROOT}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../mnn-src/include")
    get_filename_component(MNN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../mnn-src" ABSOLUTE)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../MNN/include")
    get_filename_component(MNN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../MNN" ABSOLUTE)
else()
    set(MNN_ROOT "/Users/scsonic/Documents/MNN")
endif()
message(STATUS "Using MNN_ROOT=${MNN_ROOT}")
set(MNN_JNI_LIBS "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}")

add_library(MNN SHARED IMPORTED)
set_target_properties(MNN PROPERTIES IMPORTED_LOCATION "${MNN_JNI_LIBS}/libMNN.so")

add_library(MNN_Express SHARED IMPORTED)
set_target_properties(MNN_Express PROPERTIES IMPORTED_LOCATION "${MNN_JNI_LIBS}/libMNN_Express.so")

add_library(MNN_CL SHARED IMPORTED)
set_target_properties(MNN_CL PROPERTIES IMPORTED_LOCATION "${MNN_JNI_LIBS}/libMNN_CL.so")

add_library(MNNOpenCV SHARED IMPORTED)
set_target_properties(MNNOpenCV PROPERTIES IMPORTED_LOCATION "${MNN_JNI_LIBS}/libMNNOpenCV.so")

add_library(diffusion SHARED IMPORTED)
set_target_properties(diffusion PROPERTIES IMPORTED_LOCATION "${MNN_JNI_LIBS}/libdiffusion.so")

add_library(pih3_jni SHARED pih3_jni.cpp)

target_include_directories(pih3_jni PRIVATE
    "${MNN_ROOT}/include"
    "${MNN_ROOT}/transformers/diffusion/engine/include"
)

find_library(log-lib log)

target_link_libraries(pih3_jni
    diffusion
    MNN_Express
    MNN_CL
    MNNOpenCV
    MNN
    ${log-lib}
)
