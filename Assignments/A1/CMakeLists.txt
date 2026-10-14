cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # for ide/clang-tidy
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)  # to make clang happy

project(a1 LANGUAGES CXX CUDA)

string(APPEND CMAKE_CUDA_FLAGS " -lineinfo")
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 23)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Put every executable in build/bin/ regardless of where it's defined.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

find_package(CUDAToolkit REQUIRED)

add_subdirectory(lib)           # a1_common:       shared headers
add_subdirectory(cpu)           # a1_cpu:          CPU baseline
add_subdirectory(gpu)           # a1_gpu:          GPU solution
add_subdirectory(gpu-radix)     # a1_gpu-radix:    GPU solution for radix sort
add_subdirectory(main)          # a1:              main executable
