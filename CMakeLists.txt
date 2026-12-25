# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
project(tikau LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(TIKAU_BUILD_TESTS "Build unit tests" ON)
option(TIKAU_BUILD_TOOLS "Build the command-line tools (tikau_run, tikau_bench, ...)" ON)

# Never use -ffast-math: the fp16 conversion and softmax rely on IEEE behaviour.
# -ffp-contract=off: no fused multiply-add, so the scalar and NEON fast kernels (and desktop and phone)
# produce bit-identical results.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wno-unused-parameter -ffp-contract=off)
endif()

if(ANDROID)
  # Google Play requires 16 KB page alignment for native libraries (Android 15+).
  add_link_options(-Wl,-z,max-page-size=16384)
endif()

find_package(Threads REQUIRED)

add_library(tikau STATIC
  engine/src/tensor.cpp
  engine/src/arena.cpp
  engine/src/mapped_file.cpp
  engine/src/gguf.cpp
  engine/src/kernels_ref.cpp
  engine/src/kernels_fast.cpp
  engine/src/pack.cpp
  engine/src/pack_file.cpp
  engine/src/threadpool.cpp
  engine/src/cpu_governor.cpp
  engine/src/clock_monitor.cpp
  engine/src/memory_monitor.cpp
  engine/src/memory_governor.cpp
  engine/src/zero_buffer.cpp
  engine/src/lookup.cpp
  engine/src/sampler.cpp
  engine/src/json_schema.cpp
  engine/src/session_file.cpp
  engine/src/resumable.cpp
  engine/src/chat.cpp
  engine/src/tokenizer.cpp
  engine/src/model.cpp
)
target_include_directories(tikau PUBLIC engine/include)
target_link_libraries(tikau PUBLIC Threads::Threads)

# arm64: NEON dotprod kernels in their own file, compiled for ARMv8.2+dotprod and only called when the CPU
# reports ASIMDDP at run time; everything else stays baseline ARMv8.0.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" OR ANDROID_ABI STREQUAL "arm64-v8a")
  target_sources(tikau PRIVATE engine/src/kernels_neon.cpp)
  set_source_files_properties(engine/src/kernels_neon.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+fp16")
  target_compile_definitions(tikau PRIVATE TIKAU_HAVE_NEON_DOTPROD=1)
endif()

if(TIKAU_BUILD_TOOLS)
add_executable(tikau_inspect tools/inspect.cpp)
target_link_libraries(tikau_inspect PRIVATE tikau)

add_executable(tikau_run tools/run.cpp)
target_link_libraries(tikau_run PRIVATE tikau)

add_executable(tikau_ask tools/ask.cpp)
target_link_libraries(tikau_ask PRIVATE tikau)

add_executable(tikau_pack tools/pack.cpp)
target_link_libraries(tikau_pack PRIVATE tikau)

add_executable(tikau_bench tools/bench.cpp)
target_link_libraries(tikau_bench PRIVATE tikau)

add_executable(tikau_kbench tools/kbench.cpp)
target_link_libraries(tikau_kbench PRIVATE tikau)

add_executable(tikau_bandwidth tools/bandwidth.cpp)
target_link_libraries(tikau_bandwidth PRIVATE Threads::Threads)

add_executable(tikau_memhog tools/memhog.cpp)
endif()

if(TIKAU_BUILD_TESTS)
  add_executable(tikau_tests tests/test_main.cpp)
  target_link_libraries(tikau_tests PRIVATE tikau)
endif()
