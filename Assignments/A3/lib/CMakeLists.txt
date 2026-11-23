# Header-only: anything linking a3_common gets lib/ on its include path
add_library(a3_common INTERFACE)
target_include_directories(a3_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(a3_common INTERFACE CUDA::cudart)
