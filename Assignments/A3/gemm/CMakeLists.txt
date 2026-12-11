add_library(a3_gemm STATIC controller.cu)
target_include_directories(a3_gemm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(a3_gemm PUBLIC a3_common)