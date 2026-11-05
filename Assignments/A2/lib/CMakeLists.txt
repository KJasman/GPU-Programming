#  anything linking a2_common gets lib/ on its include path
add_library(a2_common INTERFACE)
target_include_directories(a2_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(a2_common INTERFACE CUDA::cudart)
