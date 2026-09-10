cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

# GPU architecture to target. Defaults to "native", which asks nvcc to
# detect the GPU(s) present on the machine doing the build (CMake >= 3.24)
# so you don't need to pass -DCUDA_ARCH_LIST on the command line. Override
# it (e.g. -DCUDA_ARCH_LIST=86) to cross-compile for a different GPU.
# This must be set before project() -- CMake's CUDA compiler check runs
# as part of that call and uses whatever value is cached at that point.
if(NOT DEFINED CUDA_ARCH_LIST)
  set(CUDA_ARCH_LIST "native")
endif()
set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH_LIST})

project(cmake_cuda LANGUAGES CXX CUDA)

set(CMAKE_BUILD_TOOL "ninja")
set(CMAKE_BUILD_TYPE RELEASE)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -Wunused-variable -O3")

# Include custom CMake modules
include(sanitizers.cmake)

include(CTest)

add_library(particles STATIC
  randomize.cpp
  randomize.hpp
  particle.cu
  particle.hpp
  v3.cu
  v3.hpp
  )

# Request that particles be built with -std=c++11
# As this is a public compile feature anything that links to particles
# will also build with -std=c++23
target_compile_features(particles PUBLIC cxx_std_23)

# We need to explicitly state that we need all CUDA files in the particle
# library to be built with -dc as the member functions could be called by
# other libraries and executables
set_target_properties( particles
                       PROPERTIES CUDA_SEPARABLE_COMPILATION ON
                      )
if(BUILD_TESTING)

  add_executable(particle_test test.cu)

  set_target_properties(particle_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  target_link_libraries(particle_test PRIVATE particles)

  add_test(NAME particles_10k COMMAND particle_test 10000 )
  add_test(NAME particles_256k COMMAND particle_test 256000 )
endif()

# Enable/disable Asan/UBsan/TSan
enable_Sanitizers()

foreach(target ${targets})
    catch_discover_tests(${target})
endforeach()

