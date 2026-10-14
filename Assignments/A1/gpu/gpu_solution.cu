/**
 * The file in which you will implement your GPU solutions!
 */

#include "../lib/algorithm_choices.h"
#include    "../lib/cuda_common.h"
//#include "../lib/cuda.h"

#include <cstdio>
#include <fstream> 

#include <chrono>    // for timing
#include <iostream>  // std::cout, std::endl
#include <math.h>  // for log, find better way to define


namespace csc485b {
    namespace a1      {
        namespace gpu     {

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

        /**
        * Your solution. Should match the CPU output.
        */
        __global__
        void opposing_sort( element_t * data, std::size_t invert_at_pos, std::size_t num_elements )
        {
            //LACK OF SYNCHONIZATION IS ONLY NEEDED IF THIS USES AT MOST 32 PUs! Otherwise we need synchronizing across things
            int const thread_id = blockIdx.x * blockDim.x + threadIdx.x;

            if(thread_id>= num_elements/2){
                return;
            }
            int i; 
            int j; 
            int step; 
            int list_num;
            int input_idx;
            int decreasing; 
            int stride; 
            //int list_len; 
            int temp;
            //int cap = 6; //TEMP hard coded variable
            //int cap = std::log2(num_elements); //Can't use on GPU
            int pivot_thread = 3*(num_elements/2)/4; 

            for (i = 0, step = 1 ; 1<<i < num_elements; step = step <<1, ++i ){
                list_num = thread_id >> i; 
                decreasing = list_num % 2; // if 1, decreasing, if 0, increasing

                for (j =0, stride = 1<<i; stride >= 1; stride = stride >>1, j++){
                    
                    list_num = thread_id >> (i-j); 
                    //list_len = stride<<1; 
                    input_idx = thread_id + list_num*stride; 
                    temp = data[input_idx];
                    //char[16] status; 
                    //status = (decreasing) ? "Decreasing" : " Increasing";
                    if ((1<<i == num_elements >> 1) && thread_id>=pivot_thread && stride <num_elements>>2) {
                        decreasing = 1; 
                        //printf("have reversed\n");
                    }

                        //printf("Thread_id is %d, thread list is %d, Stride is %d, input index is %d, data at input_idx is %d, %d is greater than %d, and we are %d\n", thread_id, list_num, stride, input_idx, temp, max(data[input_idx], data[input_idx + stride]), min(data[input_idx], data[input_idx + stride]), decreasing);



                   /* std::cout << "Thread id is " << thread_id
                        << " Stride is " << stride
                        << " input_idx is " << input_idx
                        << " data at input_idx is "
                        << temp
                        << max(data[input_idx], data[input_idx + stride])
                        << "is greater than "
                        << min(data[input_idx], data[input_idx + stride])
                        << " and we are "
                        << (decreasing ? " Decreasing " : " Increasing");
*/



                    if(decreasing){
                        data[input_idx] = max(data[input_idx], data[input_idx + stride]);
                        data[input_idx + stride] = min(temp, data[input_idx + stride]); 
                    }else {
                        //it is increasing
                        data[input_idx] = min(data[input_idx], data[input_idx + stride]);
                        data[input_idx + stride] = max(temp, data[input_idx + stride]);

                    }
                    __syncthreads(); //find more efficient/educated way of doing this
                    
                }

            }
            //REORDER LAST n/4
            //int pivot_thread = 3*(num_elements/2)/4; 
            ////keep upper 1/4 num of threads, then "move them up" 
            //// so they align with the data we want to swap
            //if(thread_id < pivot_thread ){
            //    return; //don't need them for this last bit, we now have 1/4 of the og PUs
            //}
            //int idx = thread_id + num_elements/2; // offset it so we can just use the number w/ out thinking
            //temp = data[idx]; 
            //data[idx] = data[(num_elements-1)/*to account for zero based*/ - (idx- pivot_thread)]; // if idx = pivot thread, then selected element will be the last one
            //data[(num_elements-1)/*to account for zero based*/- (idx- pivot_thread)] = temp; 
            //
            

        }

        /**
        * Performs all the logic of allocating device vectors and copying host/input
        * vectors to the device. Times the opposing_sort() kernel with wall time,
        * but excludes set up and tear down costs such as mallocs, frees, and memcpies.
        */
        void run_gpu_soln( std::vector< element_t > data, std::size_t switch_at, std::size_t n )
        {
            // Kernel launch configurations. Feel free to change these.
            // This is set to maximise the size of a thread block on a T4, but it hasn't
            // been tuned. It's not known if this is optimal.
            std::size_t const threads_per_block = 1024;
            std::size_t const num_blocks =  ( n + threads_per_block - 1 ) / threads_per_block;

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
            opposing_sort<<< num_blocks, threads_per_block>>>( d_data, switch_at, n );
            auto const kernel_end = std::chrono::high_resolution_clock::now();
            CHECK_ERROR("Executing kernel on device");

            // After the timer ends, copy the result back, free the device vector,
            // and echo out the timings and the results.
            cudaMemcpy( data.data(), d_data, sizeof( element_t ) * n, cudaMemcpyDeviceToHost );
            CHECK_ERROR("Transferring result back to host");
            cudaFree( d_data );
            CHECK_ERROR("Freeing device memory");

            std::cout << "GPU Solution time: "
                    << std::chrono::duration_cast<std::chrono::nanoseconds>(kernel_end - kernel_start).count()
                    << " ns" << std::endl;

            //for( auto const x : data ) std::cout << x << " "; std::cout << std::endl
            std::ofstream outputFile;
            outputFile.open("out/GPUoutput.txt");
            for (auto const x : data) outputFile << x << " "; outputFile << std::endl;
        }

        } // namespace gpu
    } // namespace a1
} // namespace csc485b