/**
 * Functions for generating random input data with a fixed seed
 */
#pragma once

#include <cassert>  // for assert()
#include <cstddef>  // std::size_t type
#include <random>   // for std::mt19937, std::uniform_int_distribution
#include <cuda_fp16.h>
#include <type_traits>

#include "data_types.h"

namespace csc485b {

namespace a3 {

/**
 * Generates a random rows x cols matrix, flattened row-major where each element (r, c)
 * lives at index r * cols + c.
 *
 */
template<typename T = half>
inline matrix< T > generate_matrix( std::size_t rows, std::size_t cols,
                                            std::size_t random_seed,
                                            int max_abs = 64 )
{
    assert( "fp16 is only exact for integers up to 2048, havent thought much about anything bigger" && 
        max_abs > 0 && max_abs <= (std::is_integral_v<T> ? 127 : 2048 ) );

    std::mt19937 rng( random_seed );                      
    std::uniform_int_distribution<> distrib( -max_abs, max_abs );

    matrix<T> mat( rows, cols );
    // for each element generate random int in range & convert to fp16
    for( auto & x : mat.data ) 
    {
        x = static_cast< T >( distrib( rng ) );
    }
    return mat;
}

} // namespace a3
} // namespace csc485b
