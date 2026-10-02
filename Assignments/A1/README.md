# Assignment 1

For extra practice with cpp build tools, we have configured a dynamic build configuration,
using CMake and Make to orchestrate.

Useage:

```bash
    make build 
    make run # run cpu and gpu solution
    make run-cpu 
    make run-gpu 
    make clean # clean build files
```


## TODO:

- 1. Complete `gpu/gpu_solution.cu`'s opposing_sort
- 2. Implement radix sort (add to config when we get there)
- 3. Benchmark CPU/Radix/Bitonic & discuss in video