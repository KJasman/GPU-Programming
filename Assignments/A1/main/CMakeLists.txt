add_executable(a1 main.cpp)
target_link_libraries(a1 PRIVATE a1_cpu a1_gpu)
