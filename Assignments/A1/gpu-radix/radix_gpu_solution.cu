#include "../lib/algorithm_choices.h"
#include    "../lib/cuda_common.h"

#include <chrono>    // for timing
#include <cstddef>
#include <cstdint>
#include <iostream>  // std::cout, std::endl
#include <fstream>


namespace csc485b {
    namespace a1      {
        namespace gpu     {

            namespace {
                /**
                * The CPU baseline benefits from warm caches because the data was generated on
                * the CPU. Run the data through the GPU once with some arbitrary logic to
                * ensure that the GPU cache is warm too and the comparison is more fair.
                */
                __global__
                void warm_the_gpu( element_t * data, std::size_t invert_at_pos, std::size_t num_elements )
                {
                    int const th_id = blockIdx.x * blockDim.x + threadIdx.x;

                    // We know this will never be true, because of the data generator logic,
                    // but I doubt that the compiler will figure it out. Thus every element
                    // should be read, but none of them should be modified.
                    if( th_id < num_elements && data[ th_id ] > num_elements * 100 )
                    {
                        ++data[ th_id ]; // should not be possible.
                    }
                }
                // Need defined @ compile time to be able to use in __shared__ mem.
                constexpr std::size_t BLOCK = 1024;

            } // namespace (anonymous) 

        /**
        * 
        * LSD Radix sort. Attempting single-block: sort ascending from 0 to invert_at_pos, 
        * and then flip the last elements on last iteration to be descending
        * 
        * Because it's in 1 block, number of elements must be leq block size. 
        * We would launch multiple blocks and merge results for more than BLOCK elements?
        * 
        * TODO: Would DECREASING block size INCREASE performance? Allow more blocks to run in parallel?
        * TODO: variable sizing, should we be maximally stingy using shared memory?
        */
        __global__
        void radix_sort( element_t * data, std::size_t invert_at_pos, std::size_t num_elements )
        {
            
            std::size_t const th_pos = threadIdx.x; // thread position in block
            std::size_t const th_id = blockIdx.x * blockDim.x + th_pos; // thread position in grid
            // Note to Victoria: s_ denote shared memory
            __shared__ element_t s_data[ BLOCK ]; // hold data
            __shared__ size_t s_scan[ BLOCK ];    // hold flags 

            // allegedly more optimal on older architecture to use ternaries
            // Max padding to not push 0's into the front. Want to switch this to 0 if 
            // we were sorting descending
            s_data[th_pos] = (th_id < num_elements) ? data[th_id] : UINT32_MAX; // load data into shared memory
            __syncthreads();

            // algorithm loop
            for(int bit = 0; bit <32; bit++){ // 32 because element_t is uint32 & we want 1 pass per bit
                element_t const my_val = s_data[th_pos];
                std::size_t const is_zero = ((my_val >> bit)& 1)==0; // read bit, 1 if 0, 0 if 1
                s_scan[th_pos] = is_zero; // store in shared memory
                __syncthreads(); 

                // Hillis-Steel: scan[i] becomess # of zeros from 0 up to i. Basically stride <<=1
                // At offset 0: 1 flag[i], 
                // After offset 1: 2 flags[i-1, i], 
                // After offset 2: 4 flags[i-3, i-2, i-1, i]
                // After offset 512: 1024 flags[i-1023, i]
                for(std::size_t offset =1; offset<BLOCK; offset*=2){
                    // if we are at the beginning of the array, there is no value to add, so add 0
                    // Else: add the value of the element at the offset behind us to our current value.
                    std::size_t const val = (th_pos >= offset) ? s_scan[th_pos-offset] : 0; 
                    __syncthreads();
                    s_scan[th_pos] += val;
                    __syncthreads();
                }
                // compute destination index for each element: how many zeros before
                std::size_t const prev_zero = s_scan[th_pos] - is_zero;
                std::size_t const total_zeros = s_scan[BLOCK-1]; // how many zeros are there in total
                // if 1, then use # of 1s before. 1s go after all the 0s, add total_zeros to get the index of the 1s.
                // If 0, then use number of zeroes before its slot 
                std::size_t const dest = is_zero ? prev_zero
                        : total_zeros + (th_pos - prev_zero); 

                s_data[dest] = my_val; // move value to correct position in shared memory
                __syncthreads(); // require all threads to finish moving before next iteration that would read
            }
            // Reverse last 3n/4 elements & writeback to global memory.
            if(th_id<num_elements){
                // If in first half, write as is
                // Else write in reverse order.
                std::size_t const out = (th_id<invert_at_pos) ? th_id : (num_elements-1-(th_id-invert_at_pos));
                // write back to global memory, with each thread writing its own value so no race conditions
                data[out] = s_data[th_pos];
            }
        }

        /**
        * Performs all the logic of allocating device vectors and copying host/input
        * vectors to the device. Times the opposing_sort() kernel with wall time,
        * but excludes set up and tear down costs such as mallocs, frees, and memcpies.
        */
        void run_radix_soln( std::vector< element_t > data, std::size_t switch_at, std::size_t n )
        {
            // Kernel launch configurations. Feel free to change these.
            // This is set to maximise the size of a thread block on a T4, but it hasn't
            // been tuned. It's not known if this is optimal.
            // 1536 threads max for 5080. 
            std::size_t const threads_per_block = BLOCK;
            std::size_t const num_blocks =  ( n + threads_per_block - 1 ) / threads_per_block;
            // TODO: Add support for multiple blocks
            if (n>BLOCK){
                std::cerr<<"Only support single block atm" << std::endl;
                return; 
            }

            // Allocate arrays on the device/GPU
            element_t * d_data;
            cudaMalloc( (void**) & d_data, sizeof( element_t ) * n );
            CHECK_ERROR("Allocating input array on device");

            // Copy the input from the host to the device/GPU
            cudaMemcpy( d_data, data.data(), sizeof( element_t ) * n, cudaMemcpyHostToDevice );
            CHECK_ERROR("Copying input array to device");

            // Warm the cache on the GPU for a more fair comparison
            warm_the_gpu<<< num_blocks, threads_per_block>>>( d_data, switch_at, n );

            // Time the execution of the kernel that you implemented
            auto const kernel_start = std::chrono::high_resolution_clock::now();
            // This is async, do we need to cudaDeviceSynchronize after to actually time the kernel.
            radix_sort<<< num_blocks, threads_per_block>>>( d_data, switch_at, n ); 
            auto const kernel_end = std::chrono::high_resolution_clock::now();
            
            cudaDeviceSynchronize(); // We need to synchronize to make sure kernel is done because launching is async?
            CHECK_ERROR("Executing kernel on device");

            // After the timer ends, copy the result back, free the device vector,
            // and echo out the timings and the results.
            cudaMemcpy( data.data(), d_data, sizeof( element_t ) * n, cudaMemcpyDeviceToHost );
            CHECK_ERROR("Transferring result back to host");
            cudaFree( d_data );
            CHECK_ERROR("Freeing device memory");

            std::cout << "Cuda Radix Solution time: "
                    << std::chrono::duration_cast<std::chrono::nanoseconds>(kernel_end - kernel_start).count()
                    << " ns" << std::endl;
            std::ofstream outputFile;
            outputFile.open("out/RADutput.txt");
            //for( auto const x : data ) std::cout << x << " "; std::cout << std::endl;
            for (auto const x : data) outputFile << x << " "; outputFile.close();
        }

        } // namespace gpu
    } // namespace a1
} // namespace csc485b