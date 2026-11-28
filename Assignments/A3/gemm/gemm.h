/**
 * GEMM library implementations.
 * 
 */
#pragma once

#include <cstddef>  // std::size_t
#include <cstdint>
#include <mma.h>
#include <cuda_fp16.h>


#include "cuda_common.h"
#include "data_types.h"

namespace csc485b {
    namespace a3      {
        namespace gemm {
            using namespace nvcuda::wmma;
            // Matrices row-major, inputs @ half (FP16), output @ float (FP32)
            constexpr int M = 16;
            constexpr int N = 16;
            constexpr int K = 16;

            // Limited to 1 16x16x16 tile per kernel launch, so only 1 warp (32 threads) is needed
            
            __global__
            void wmma_single_tile(half const * A, half const * B, float * C){
                // Set "fragments" to hold the input and output tiles
                // Define operand on matriix A and B
                fragment< matrix_a, M, N, K, half, row_major> a_frag;
                fragment< matrix_b, M, N, K, half, row_major> b_frag;
                fragment< accumulator, M, N, K, float> c_frag;

                // Zero out the output
                fill_fragment(c_frag, 0.0f);

                // Load A/B from memory
                load_matrix_sync(a_frag, A, K);
                load_matrix_sync(b_frag, B, N);

                // Do the mma: multiply A and B, add to C
                mma_sync(c_frag, a_frag, b_frag, c_frag);

                // Write result back to global memory
                store_matrix_sync(C, c_frag, N, mem_row_major);
            }

        } // namespace gemm
        // Run a single tile of GEMM on the GPU, using the simplest 16x16x16 wmma
        // This is a single tile of GEMM, so only 1 warp (32 threads) is needed
        // ignore the int parameters, should be matrix dimensions M, N, K
        // where A = MxK, B=KxN, C=MxN
        // Can maybe refactor this via templating?
        void run_naive_wmma(half const * dA, half const * dB, float * dC, int, int, int ){
                // 1 warp = 1 tile?
                gemm::wmma_single_tile<<<1, 32>>>(dA, dB, dC);
            }
    } // namespace a3
} // namespace csc485b
