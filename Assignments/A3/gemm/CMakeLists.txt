# Header-only: kernels are defined in gemm.h and compiled into main.cu's TU
add_library(a3_gemm INTERFACE)
target_include_directories(a3_gemm INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(a3_gemm INTERFACE a3_common)
