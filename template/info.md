# Host sanitizers - pick one at a time (ASan and TSan are mutually exclusive)
cmake -B build -G Ninja -DENABLE_ASAN=ON
cmake --build build
build/particle_test 10000

cmake -B build -G Ninja -DENABLE_UBSAN=ON
cmake --build build-ubsan
build/particle_test 10000

# CUDA device-side sanitizer (compute-sanitizer) - orthogonal, can combine with the above
cmake -B build -G Ninja -DENABLE_CUDASAN=ON
cmake --build build
compute-sanitizer --tool memcheck build/particle_test 10000
