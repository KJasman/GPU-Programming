/**
 * Driver for the benchmark comparison. Generates random data,
 * runs the CPU baseline, and then runs your code.
 */

#include <cstddef>  // std::size_t type
#include <iostream> // std::cout, std::endl
#include <string>
#include <vector>
#include <filesystem>
#include <stdio.h>
#include <cmath>


#include "../lib/algorithm_choices.h"
#include "../lib/data_generator.h"
#include "../lib/data_types.h"
#include "../lib/cuda_common.h"
#include <cuda_runtime.h>

/**
 * Usage: a1 [cpu|gpu|radix]. With no argument, runs all.
 */
int main( int argc, char ** argv )
{
    /*
    Specs from cudaDeviceProp for Victoria's laptop:
     Number of devices: 1
        Device Number: 0
          Device name: NVIDIA RTX A500 Laptop GPU
          Total global memory (Gbytes) 4.0
          Shared memory per block (Kbytes) 48.0
          minor-major: 6-8
          Warp-size: 32
    */
    //Copied from stack overflow
    /*int nDevices;
    cudaGetDeviceCount(&nDevices);

    printf("Number of devices: %d\n", nDevices);

    for (int i = 0; i < nDevices; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        printf("Device Number: %d\n", i);
        printf("  Device name: %s\n", prop.name);
                printf("  Total global memory (Gbytes) %.1f\n", (float)(prop.totalGlobalMem) / 1024.0 / 1024.0 / 1024.0);
        printf("  Shared memory per block (Kbytes) %.1f\n", (float)(prop.sharedMemPerBlock) / 1024.0);
        printf("  minor-major: %d-%d\n", prop.minor, prop.major);
        printf("  Warp-size: %d\n", prop.warpSize);
        printf("  Concurrent kernels: %s\n", prop.concurrentKernels ? "yes" : "no");
    }*/
    // Added argument handling to allow for separate execution.
    std::string const mode = argc > 1 ? argv[ 1 ] : "all";
    if( mode != "all" && mode != "cpu" && mode != "gpu" && mode != "radix" )
    {
        std::cerr << "usage: " << argv[ 0 ] << " [cpu|gpu|radix]" << std::endl;
        return EXIT_FAILURE;
    }
    // End of added snippet

    std::size_t const n = 1<<20;
    std::size_t const switch_at = 3 * ( n >> 2 ) ;

    if( !std::filesystem::exists("out") ) std::filesystem::create_directory("out"); 
    printf("Input size is %zd = 2^%f\n", n, log2(n));
    
    auto data = csc485b::a1::generate_uniform< element_t >( n );
    if( mode == "cpu" ) csc485b::a1::cpu::run_cpu_baseline( data, switch_at, n );
    else if( mode == "gpu" ) csc485b::a1::gpu::run_gpu_soln( data, switch_at, n );
    else if( mode == "radix" ) csc485b::a1::gpu::run_radix_soln( data, switch_at, n );
    else{ // run all if unspecified
        csc485b::a1::cpu::run_cpu_baseline( data, switch_at, n );
        csc485b::a1::gpu::run_gpu_soln( data, switch_at, n );
        csc485b::a1::gpu::run_radix_soln( data, switch_at, n );
    }

    return EXIT_SUCCESS;
}