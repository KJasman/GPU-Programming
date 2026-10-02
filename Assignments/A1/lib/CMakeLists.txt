#  anything linking a1_common gets lib/ on its include path
add_library(a1_common INTERFACE)
target_include_directories(a1_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(a1_common INTERFACE CUDA::cudart)
