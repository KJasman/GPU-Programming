# Header-only: kernels are defined in sparse_graph.h and compiled into main.cu's TU
add_library(a2_sparse INTERFACE)
target_include_directories(a2_sparse INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(a2_sparse INTERFACE a2_common)
