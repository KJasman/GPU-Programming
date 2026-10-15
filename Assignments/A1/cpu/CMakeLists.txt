add_library(a1_cpu STATIC baseline.cpp)
target_link_libraries(a1_cpu PUBLIC a1_common)
if(MSVC)
   # target_compile_options(a1_cpu PRIVATE /O2)
   # Left blank because windows is annoying
else()
    target_compile_options(a1_cpu PRIVATE -O3)
endif()