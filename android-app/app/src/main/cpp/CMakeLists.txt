cmake_minimum_required(VERSION 3.22.1)
project(pih3_jni LANGUAGES CXX)

set(PIH3_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../../../native-engine" "${CMAKE_CURRENT_BINARY_DIR}/pih3_native_build")

add_library(pih3_jni SHARED
    pih3_native_jni.cpp
)

find_library(log-lib log)

target_link_libraries(pih3_jni
    pih3_native
    ${log-lib}
)

# Enforce 16 KB ELF LOAD segment alignment (0x4000) required by Google Play / Android 15+
target_link_options(pih3_jni PRIVATE "-Wl,-z,max-page-size=16384")
