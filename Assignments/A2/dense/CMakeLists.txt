# Header-only: kernels are defined in dense_graph.h and compiled into main.cu's TU
add_library(a2_dense INTERFACE)
target_include_directories(a2_dense INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(a2_dense INTERFACE a2_common)
