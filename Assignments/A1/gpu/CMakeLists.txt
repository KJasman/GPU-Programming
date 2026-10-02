add_library(a1_gpu STATIC gpu_solution.cu)
target_link_libraries(a1_gpu PUBLIC a1_common)
