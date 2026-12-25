# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
project(tikau_jni LANGUAGES CXX)

# The engine itself, from the repository root: the same sources and flags as the command-line build
# (-ffp-contract=off, dotprod kernels in their own file), so the app computes exactly what tikau_run computes.
set(TIKAU_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TIKAU_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../../.. tikau)

add_library(tikau_jni SHARED tikau_jni.cpp)
target_link_libraries(tikau_jni PRIVATE tikau log)
# For phones with 16 KB memory pages; Google Play asks for it. NDK r28 and later do it by themselves.
target_link_options(tikau_jni PRIVATE -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384)
