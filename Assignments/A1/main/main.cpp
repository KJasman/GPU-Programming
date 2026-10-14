/**
 * Driver for the benchmark comparison. Generates random data,
 * runs the CPU baseline, and then runs your code.
 */

#include <cstddef>  // std::size_t type
#include <iostream> // std::cout, std::endl
#include <string>
#include <vector>
#include <filesystem>
#include "../lib/algorithm_choices.h"
#include "../lib/data_generator.h"
#include "../lib/data_types.h"
#include "../lib/cuda_common.h"

/**
 * Usage: a1 [cpu|gpu|radix]. With no argument, runs all.
 */
int main( int argc, char ** argv )
{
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