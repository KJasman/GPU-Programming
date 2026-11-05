add_executable(a2 main.cu)
target_link_libraries(a2 PRIVATE a2_dense a2_sparse)
