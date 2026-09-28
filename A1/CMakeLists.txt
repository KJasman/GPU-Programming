cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

project(hello_cuda LANGUAGES CUDA)

add_executable(main main.cu)
set_target_properties(main PROPERTIES CUDA_ARCHITECTURES native)


