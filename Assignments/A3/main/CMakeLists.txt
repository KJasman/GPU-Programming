add_executable(a3 main.cu)
find_package(Boost 1.92 REQUIRED CONFIG COMPONENTS program_options)
target_link_libraries(a3 PRIVATE a3_gemm Boost::program_options)
