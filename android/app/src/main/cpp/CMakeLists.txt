cmake_minimum_required(VERSION 3.22)
project(mie_jni LANGUAGES CXX)

# The engine itself, from the repository root: the same sources and flags as the command-line build
# (-ffp-contract=off, dotprod kernels in their own file), so the app computes exactly what mie_run computes.
set(MIE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(MIE_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../../.. mie)

add_library(mie_jni SHARED mie_jni.cpp)
target_link_libraries(mie_jni PRIVATE mie log)
