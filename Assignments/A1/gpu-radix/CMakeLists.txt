add_library(a1_gpu-radix STATIC radix_gpu_solution.cu)
target_link_libraries(a1_gpu-radix PUBLIC a1_common)
