cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

project(hello_cuda LANGUAGES CUDA)

include(sanitizers.cmake)

add_executable(main main.cu)

enable_Sanitizers()

