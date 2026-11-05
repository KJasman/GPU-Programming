cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # for ide/clang-tidy

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

project(a2 LANGUAGES CXX CUDA)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)  # to make clang happy
set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH=OFF)

# Notebook used: -O3 -g -std=c++20
string(APPEND CMAKE_CUDA_FLAGS " -lineinfo")
set(CMAKE_CUDA_FLAGS_RELWITHDEBINFO "-O3 -g")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

find_package(CUDAToolkit REQUIRED)

add_subdirectory(lib)           # a2_common:  shared headers
add_subdirectory(dense)         # a2_dense:   DenseGraph GPU solution (header)
add_subdirectory(sparse)        # a2_sparse:  SparseGraph GPU solution (header)
add_subdirectory(main)          # a2:         main executable
