cmake_minimum_required(VERSION 3.22)
project(mie LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(MIE_BUILD_TESTS "Build unit tests" ON)

# Never use -ffast-math: the fp16 conversion and softmax rely on IEEE behaviour.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wno-unused-parameter)
endif()

if(ANDROID)
  # Google Play requires 16 KB page alignment for native libraries (Android 15+).
  add_link_options(-Wl,-z,max-page-size=16384)
endif()

add_library(mie STATIC
  engine/src/tensor.cpp
  engine/src/arena.cpp
  engine/src/mapped_file.cpp
  engine/src/gguf.cpp
  engine/src/kernels_ref.cpp
  engine/src/tokenizer.cpp
  engine/src/model.cpp
)
target_include_directories(mie PUBLIC engine/include)

add_executable(mie_inspect tools/inspect.cpp)
target_link_libraries(mie_inspect PRIVATE mie)

add_executable(mie_run tools/run.cpp)
target_link_libraries(mie_run PRIVATE mie)

find_package(Threads REQUIRED)
add_executable(mie_bandwidth tools/bandwidth.cpp)
target_link_libraries(mie_bandwidth PRIVATE Threads::Threads)

if(MIE_BUILD_TESTS)
  add_executable(mie_tests tests/test_main.cpp)
  target_link_libraries(mie_tests PRIVATE mie)
endif()
