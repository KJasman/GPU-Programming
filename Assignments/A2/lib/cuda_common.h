/**
 * Standard macros that can be useful for error checking.
 * https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__ERROR.html
 */
#pragma once

// #include <__clang_cuda_runtime_wrapper.h>
// #include <cstdint>
#include <cuda.h>

#define CUDA_CALL(exp)                                       \
    do {                                                     \
        cudaError res = (exp);                               \
        if(res != cudaSuccess) {                             \
            printf("Error at %s:%d\n %s\n",                  \
                __FILE__,__LINE__, cudaGetErrorString(res)); \
           exit(EXIT_FAILURE);                               \
        }                                                    \
    } while(0)

#define CHECK_ERROR(msg)                                             \
    do {                                                             \
        cudaError_t err = cudaGetLastError();                        \
        if(cudaSuccess != err) {                                     \
            printf("Error (%s) at %s:%d\n %s\n",                     \
                (msg), __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                      \
        }                                                            \
    } while (0)

// Put in header file in the hopes that both sparse and dense can access, likely will need to change because VS code is yelling at me
__device__ uint32_t indiciesToNumber(uint32_t i, uint32_t j, uint32_t V){
    return i*V + j; 
}

__device__ int2 numberToIndicies(uint32_t thread_id, uint32_t V){
    uint32_t j = thread_id % V; 
    uint32_t i = (int)(thread_id / V); 
    return make_int2(i, j); 
}


//Returns 1 if the cell in question is in the upper diagonal, not including the diagonal
__device__ uint32_t upperDiagonal(uint32_t i, uint32_t j, uint32_t V){
    return j>i; 
}
//Returns 1 if the cell in question is in the upper diagonal, not including the diagonal
__device__ uint32_t upperDiagonal(uint32_t th_id, uint32_t V){
    int2 indicies = numberToIndicies(th_id, V);
    uint32_t i = indicies.x; 
    uint32_t j = indicies.y; 
    return upperDiagonal( i,  j,  V);
}
