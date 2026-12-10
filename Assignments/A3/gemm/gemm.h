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
            constexpr int WMMA_M = 16;
            constexpr int WMMA_N = 16;
            constexpr int WMMA_K = 16;

            // Limited to 1 16x16x16 tile per kernel launch, so only 1 warp (32 threads) is needed
            
            __global__
            void wmma_single_tile(half const * A, half const * B, float * C){
                // Set "fragments" to hold the input and output tiles
                // Define operand on matrix A and B
                //This doesn't actually assign anything, it just makes the fragments and tells them what sort of fragment they are
                fragment< matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> a_frag;  
                fragment< matrix_b, WMMA_M, WMMA_N, WMMA_K, half, row_major> b_frag;
                fragment< accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

                // Zero out the output
                fill_fragment(c_frag, 0.0f);

                // Load A/B from memory
                load_matrix_sync(a_frag, A, WMMA_K);
                load_matrix_sync(b_frag, B, WMMA_K);

                // Do the mma: multiply A and B, add to C
                mma_sync(c_frag, a_frag, b_frag, c_frag);

                // Write result back to global memory
                store_matrix_sync(C, c_frag, WMMA_N, mem_row_major);
            }
            __global__
            void wmma_tiled_v1(half const * dA, half const * dB, float * dC, int M, int N, int K){
                int const warps_per_block = blockDim.x / 32; // split block into warps
                int const tile_row = blockIdx.y; 
                // block * block size (warps) to get row of tile, then get warp within block
                int const tile_col = blockIdx.x*warps_per_block + threadIdx.x / 32;
                // out of range 
                if(tile_row * WMMA_M >=M || tile_col * WMMA_N >= N) { //Note, we will need to add edgecase handling here
                    return;
                }

                // loop over K: one output tile per warp.
                // matrix_load_sync to load A/B tiles, mma_sync to compute, matrix_store_sync to write C tile
                fragment< matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> a_frag;
                fragment< matrix_b, WMMA_M, WMMA_N, WMMA_K, half, row_major> b_frag;
                fragment< accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
                
                fill_fragment(c_frag, 0.0f); // zero output tile
                for(int k=0; k<K; k+=WMMA_K){
                    // Load A-tile 
                    // (destination, pointer to data, size of row/col)
                    // Load data from global memory lication + the row this fragment starts on * # of rows in grid * K = width of rows + a multiple of K as offset for each iteration
                    load_matrix_sync(a_frag, dA + tile_row*(WMMA_M*K) + k, K);
                    
                    
                    // Load B-tile
                    // B fragment is row major and starts at global memory address +
                    // column number * # of columns in grid  + total number cols = N * iteration we are on * WMMA_K 

                    // We may want this to be column major
                    load_matrix_sync(b_frag, dB + k*N + tile_col*WMMA_N, N);
                    // Get C-tile
                    mma_sync(c_frag, a_frag, b_frag, c_frag);
                }
                // done accumulating, write C-tile to g mem
                store_matrix_sync(dC + tile_row*WMMA_M*N + tile_col*WMMA_N, c_frag, N, mem_row_major);
            }

            __global__
            void wmma_tiled_v2(half const * dA, half const * dB, float * dC, int M, int N, int K){
                int const warps_per_block = blockDim.x / 32; // split block into warps
                int const tile_row = blockIdx.y; 
                // block * block size (warps) to get row of tile, then get warp within block
                int const tile_col = blockIdx.x*warps_per_block + threadIdx.x / 32;
                // out of range 
                if(tile_row * WMMA_M >=M || tile_col * WMMA_N >= N) { //Note, we will need to add edgecase handling here
                    return;
                }

                // loop over K: one output tile per warp.
                // matrix_load_sync to load A/B tiles, mma_sync to compute, matrix_store_sync to write C tile
                fragment< matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> a_frag;
                fragment< matrix_b, WMMA_M, WMMA_N, WMMA_K, half, col_major> b_frag;
                fragment< accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
                
                fill_fragment(c_frag, 0.0f); // zero output tile
                for(int k=0; k<K; k+=WMMA_K){
                    // Load A-tile 
                    // (destination, pointer to data, size of row/col)
                    // Load data from global memory lication + the row this fragment starts on * # of rows in grid * K = width of rows + a multiple of K as offset for each iteration
                    load_matrix_sync(a_frag, dA + tile_row*(WMMA_M*K) + k, K);
                    
                    
                    // Load B-tile
                    // B fragment is column major and starts at global memory address +
                    // column number * # of columns in grid  + total number cols = N * iteration we are on * WMMA_K 

                    // load_matrix_sync(b_frag, dB + k*N + tile_col*WMMA_N, N);
                    load_matrix_sync(b_frag, dB + k*K + tile_col*WMMA_N, K);

                    // Get C-tile
                    mma_sync(c_frag, a_frag, b_frag, c_frag);
                }
                // done accumulating, write C-tile to g mem
                store_matrix_sync(dC + tile_row*WMMA_M*N + tile_col*WMMA_N, c_frag, N, mem_row_major);
            }
            __global__
            void wmma_tiled_v3(half const * dA, half const * dB, float * dC, int M, int N, int K, int warps_x, int warps_y){
                // int const warps_per_block = blockDim.x / 32; // split block into warps
                int const tile_row = blockIdx.y*warps_y + threadIdx.y;
                int const tile_col = blockIdx.x*warps_x + threadIdx.x/32; 
                // block * block size (warps) to get row of tile, then get warp within block
                // int const tile_col = blockIdx.x*warps_per_block + threadIdx.x / 32;
                // out of range 
                if(tile_row * WMMA_M >=M || tile_col * WMMA_N >= N) { //Note, we will need to add edgecase handling here
                    return;
                }
                // loop over K: one output tile per warp.
                // matrix_load_sync to load A/B tiles, mma_sync to compute, matrix_store_sync to write C tile
                fragment< matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> a_frag;
                fragment< matrix_b, WMMA_M, WMMA_N, WMMA_K, half, row_major> b_frag;
                fragment< accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
                
                fill_fragment(c_frag, 0.0f); // zero output tile
                for(int k=0; k<K; k+=WMMA_K){
                    // Load A-tile 
                    // (destination, pointer to data, size of row/col)
                    // Load data from global memory lication + the row this fragment starts on * # of rows in grid * K = width of rows + a multiple of K as offset for each iteration
                    load_matrix_sync(a_frag, dA + tile_row*(WMMA_M*K) + k, K);
                    
                    
                    // Load B-tile
                    // B is NOT column major, shouldn't have tinkered with it
                    // B fragment is column major and starts at global memory address +
                    // column number * # of columns in grid  + total number cols = N * iteration we are on * WMMA_K 

                    load_matrix_sync(b_frag, dB + k*N + tile_col*WMMA_N, N);
                    // load_matrix_sync(b_frag, dB + k + tile_col*(WMMA_N*K), K);

                    // Get C-tile
                    mma_sync(c_frag, a_frag, b_frag, c_frag);
                }
                // done accumulating, write C-tile to g mem
                store_matrix_sync(dC + tile_row*WMMA_M*N + tile_col*WMMA_N, c_frag, N, mem_row_major);
            }


            // Funnctionally same as v3, but uses ints instead of fps.
             __global__
            void wmma_tiled_v4(int8_t const * dA, int8_t const * dB, int * dC, int M, int N, int K, int warps_x, int warps_y){
                int const tile_row = blockIdx.y*warps_y + threadIdx.y;
                int const tile_col = blockIdx.x*warps_x + threadIdx.x/32; 
                // block * block size (warps) to get row of tile, then get warp within block
                // int const tile_col = blockIdx.x*warps_per_block + threadIdx.x / 32;
                // out of range 
                if(tile_row * WMMA_M >=M || tile_col * WMMA_N >= N) { //Note, we will need to add edgecase handling here
                    return;
                }

                fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, int8_t, row_major> a_frag;
                fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, int8_t, row_major> b_frag;
                fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, int> c_frag;

                fill_fragment(c_frag, 0); // zero output tile

                for(int k=0; k<K; k+=WMMA_K){
                    // Load A-tile 
                    // (destination, pointer to data, size of row/col)
                    // Load data from global memory lication + the row this fragment starts on * # of rows in grid * K = width of rows + a multiple of K as offset for each iteration
                    load_matrix_sync(a_frag, dA + tile_row*(WMMA_M*K) + k, K);
                    
                    
                    // Load B-tile
                    // B is NOT column major, shouldn't have tinkered with it
                    // B fragment is column major and starts at global memory address +
                    // column number * # of columns in grid  + total number cols = N * iteration we are on * WMMA_K 

                    load_matrix_sync(b_frag, dB + k*N + tile_col*WMMA_N, N);
                    // load_matrix_sync(b_frag, dB + k + tile_col*(WMMA_N*K), K);

                    // Get C-tile
                    mma_sync(c_frag, a_frag, b_frag, c_frag);
                }

                store_matrix_sync(dC + tile_row*WMMA_M*N + tile_col*WMMA_N, c_frag, N, mem_row_major);
            }

        } // namespace gemm
        // Run a single tile of GEMM on the GPU, using the simplest 16x16x16 wmma
        // This is a single tile of GEMM, so only 1 warp (32 threads) is needed
        // ignore the int parameters, should be matrix dimensions M, N, K
        // where A = MxK, B=KxN, C=MxN
        // Can maybe refactor this via templating?

        // ONLY WORKS FOR 16x16x16 TILE, IGNORES M,N,K 
        void run_naive_wmma(half const * dA, half const * dB, float * dC, int, int, int ){
                // 1 warp = 1 tile?
                gemm::wmma_single_tile<<<1, 32>>>(dA, dB, dC);
            }

        void run_tiled_wmma_v1(half const * dA, half const * dB, float * dC, int M, int N, int K){
            using namespace gemm;
            
            int const tiles_down_C = (M + WMMA_M - 1) / WMMA_M;
            int const tiles_across_C = (N + WMMA_N - 1) / WMMA_N;

            dim3 const block(32); // 1 warp per block
            // where x is tile column and y is tile row:
            dim3 const grid(tiles_across_C, tiles_down_C); 

            wmma_tiled_v1<<<grid, block>>>(dA, dB, dC, M, N, K);
        }
        
        
        void run_tiled_wmma_v2(half const * dA, half const * dB, float * dC, int M, int N, int K){
            using namespace gemm;
            
            int const tiles_down_C = (M + WMMA_M - 1) / WMMA_M;
            int const tiles_across_C = (N + WMMA_N - 1) / WMMA_N;

            dim3 const block(32); // 1 warp per block
            // where x is tile column and y is tile row:
            dim3 const grid(tiles_across_C, tiles_down_C); 

            wmma_tiled_v2<<<grid, block>>>(dA, dB, dC, M, N, K);
        }

        void run_tiled_wmma_v3(half const * dA, half const * dB, float * dC, int M, int N, int K){
            using namespace gemm;
            
            int const total_tiles_down_C = (M + WMMA_M - 1) / WMMA_M;
            int const total_tiles_across_C = (N + WMMA_N - 1) / WMMA_N;
            int const tiles_per_block_across = 32; 
            //If we read from consecuitive sections, we will get better memory accesses
            // On the other hand, if we do them vertically, then we will get much better temporal locality
            // If the prior tile area just used that data, it should be in the L2 cache???
            int const tiles_per_block_down = 1; 
            // int const tiles_per_block = tiles_per_block_across*tiles_per_block_down; 

            int const blocks_down = total_tiles_down_C/tiles_per_block_down; 
            int const blocks_across = total_tiles_across_C/tiles_per_block_across;

            dim3 const block(tiles_per_block_across*32,tiles_per_block_down); // 32 warp per block
            // where x is tile column and y is tile row:
            dim3 const grid(blocks_across, blocks_down); 

            wmma_tiled_v3<<<grid, block>>>(dA, dB, dC, M, N, K, tiles_per_block_across, tiles_per_block_down);
        }


        // Funnctionally same as v3, but uses ints instead of fps.
        void run_tiled_wmma_v4(int8_t const * dA, int8_t const * dB, int * dC, int M, int N, int K){
            using namespace gemm;
            
            int const total_tiles_down_C = (M + WMMA_M - 1) / WMMA_M;
            int const total_tiles_across_C = (N + WMMA_N - 1) / WMMA_N;
            int const tiles_per_block_across = 32; 
            //If we read from consecuitive sections, we will get better memory accesses
            // On the other hand, if we do them vertically, then we will get much better temporal locality
            // If the prior tile area just used that data, it should be in the L2 cache???
            int const tiles_per_block_down = 1; 
            // int const tiles_per_block = tiles_per_block_across*tiles_per_block_down; 

            int const blocks_down = total_tiles_down_C/tiles_per_block_down; 
            int const blocks_across = total_tiles_across_C/tiles_per_block_across;

            dim3 const block(tiles_per_block_across*32,tiles_per_block_down); // 32 warp per block
            // where x is tile column and y is tile row:
            dim3 const grid(blocks_across, blocks_down); 

            wmma_tiled_v4<<<grid, block>>>(dA, dB, dC, M, N, K, tiles_per_block_across, tiles_per_block_down);
        }
    } // namespace a3
} // namespace csc485b
