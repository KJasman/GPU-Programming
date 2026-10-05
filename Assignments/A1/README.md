# Assignment 1

For extra practice with cpp build tools, we have configured a dynamic build configuration,
using CMake and Make to orchestrate.

Useage:

```bash
    make build 
    make run # run cpu and gpu solution
    make run-cpu 
    make run-gpu
    make run-radix
    make clean # clean build files
```

## Radix sort
[Cuda Developer Docs](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda)