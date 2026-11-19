/**
 * CPU reference implementation used to check the GPU output.
 */
#pragma once

#include <cstddef>  // std::size_t
#include <iostream> // std::cout
#include <vector>

#include "data_types.h"

namespace csc485b {
namespace a2      {
namespace cpu     {

/* Slow but obviously-correct two-hop on the CPU. Borrow from Seth Messier's team,
    not part of assignment submission - just assignment validation. */
inline std::vector< node_t > two_hop( edge_list_t const& edges, std::size_t n )
{
    std::vector< node_t > A( n * n, 0 ), out( n * n, 0 );
    for( auto const& e : edges ) { A[ e.x * n + e.y ] = 1; A[ e.y * n + e.x ] = 1; }

    for( std::size_t i = 0; i < n; ++i )
        for( std::size_t j = 0; j < n; ++j )
        {
            if( i == j ) continue;
            for( std::size_t k = 0; k < n; ++k )
                if( A[ i * n + k ] && A[ k * n + j ] ) { out[ i * n + j ] = 1; break; }
        }
    return out;
}

/**
 * Compares a GPU result matrix against the CPU reference cell by cell.
 * Prints the first few mismatches and a PASS/FAIL line.
 * Returns true if the two matrices are identical.
 */
inline bool matches_reference( std::vector< node_t > const& gpu,
                               std::vector< node_t > const& expected,
                               std::size_t n )
{
    std::size_t constexpr max_printed = 20;
    std::size_t mismatches = 0;
    for( std::size_t idx = 0; idx < n * n; ++idx )
    {
        if( gpu[ idx ] != expected[ idx ] )
        {
            if( mismatches < max_printed )
            {
                std::cout << "  mismatch at (" << idx / n << "," << idx % n << "): gpu="
                          << gpu[ idx ] << " cpu=" << expected[ idx ] << std::endl;
            }
            ++mismatches;
        }
    }
    if( mismatches > max_printed )
    {
        std::cout << "  ... and " << ( mismatches - max_printed ) << " more" << std::endl;
    }
    std::cout << ( mismatches == 0 ? "PASS" : "FAIL" ) << ": " << mismatches << " / " << n * n
              << " cells differ from the CPU reference" << std::endl;
    return mismatches == 0;
}

} // namespace cpu
} // namespace a2
} // namespace csc485b
