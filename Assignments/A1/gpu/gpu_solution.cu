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
        void warm_the_gpu( element_t * data, std::uint32_t invert_at_pos, std::uint32_t num_elements )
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
        /**
        * Your solution. Should match the CPU output.
        */

        __device__
        void opposing_sort_all_shared(element_t* data, std::uint32_t invert_at_pos, std::uint32_t num_elements) {
            //ONLY TO BE USED IF N< MAX IN SHARED
            int const thread_id = blockIdx.x * blockDim.x + threadIdx.x;
            if (thread_id >= num_elements / 2) {
                return;
            }
            constexpr std::size_t BLOCK = 1024;
            constexpr int max_shared_elements = 48000 >> 2;
            if (num_elements > max_shared_elements) {
                return;
            }

            __shared__ element_t s_data[max_shared_elements]; // hold 
            s_data[thread_id] = data[thread_id];
            s_data[thread_id + num_elements > 1] = data[thread_id + num_elements > 1];

            int i;
            int j;
            int step;
            int list_num;
            int input_idx;
            int decreasing;
            int stride;
            int temp;
            int pivot_thread = 3 * (num_elements / 2) / 4;

            for (i = 0, step = 1; 1 << i < num_elements; step = step << 1, ++i) {
                list_num = thread_id >> i;
                decreasing = list_num % 2; // if 1, decreasing, if 0, increasing

                for (j = 0, stride = 1 << i; stride >= 1; stride = stride >> 1, j++) {

                    list_num = thread_id >> (i - j);
                    input_idx = thread_id + list_num * stride;
                    temp = data[input_idx];

                    if ((1 << i == num_elements >> 1) && thread_id >= pivot_thread && stride < num_elements >> 2) {
                        decreasing = 1;
                    }

                    //printf("Thread_id is %d, thread list is %d, Stride is %d, input index is %d, data at input_idx is %d, %d is greater than %d, and we are %d\n", thread_id, list_num, stride, input_idx, temp, max(data[input_idx], data[input_idx + stride]), min(data[input_idx], data[input_idx + stride]), decreasing);


                    if (decreasing) {
                        s_data[input_idx] = max(s_data[input_idx], s_data[input_idx + stride]);
                        s_data[input_idx + stride] = min(temp, s_data[input_idx + stride]);
                    }
                    else {
                        //it is increasing
                        s_data[input_idx] = min(s_data[input_idx], s_data[input_idx + stride]);
                        s_data[input_idx + stride] = max(temp, s_data[input_idx + stride]);

                    }
                    __syncthreads(); //find more efficient/educated way of doing this

                }

            }
            data[thread_id] = s_data[thread_id];
            data[thread_id + num_elements > 1] = s_data[thread_id + num_elements > 1];

        }
        __global__
            void opposing_sort(element_t* data, std::uint32_t invert_at_pos, std::uint32_t num_elements)
        {
            int const thread_id = blockIdx.x * blockDim.x + threadIdx.x;
            if (thread_id >= num_elements / 2) {
                return;
            }
            constexpr std::size_t BLOCK = 1024;
            /* Specs for V's laptop from cudadeviceprop, important part is shared memory per block
            
            Number of devices : 1
                Device Number : 0
                Device name : NVIDIA RTX A500 Laptop GPU
                Total global memory(Gbytes) 4.0
                Shared memory per block(Kbytes) 48.0
                minor - major : 6 - 8
                Warp - size : 32
                */
            //So long as we are working with less than or equal to 48KB/KBs per element, then everything can be done in shared memory with no issues
            // Each element is 32 bits = 4 bytes, therefore we can work with up to 48000/4 = 1200 elements before we need to move out of shared data
            //There is one thread per two elements, therefore we can have up to 600 threads before we have to consider synchronization
            //constexpr int max_shared_elements = 48000>>2;
            //if (num_elements > max_shared_elements) {
            //    //Just do it simply
            //    opposing_sort_all_shared(data, invert_at_pos, num_elements);
            //    return;
            //}
            //__shared__ element_t s_data[max_shared_elements]; // hold 
            //s_data[thread_id] = data[thread_id]; 
            //s_data[thread_id + num_elements / 2] = data[thread_id + num_elements / 2];

            //Max space in shared memory per thread block is 48KB = 480000bytes

            int i;
            int j;
            int step;
            int list_num;
            int input_idx;
            int decreasing;
            int stride;
            int temp;
            int pivot_thread = 3 * (num_elements / 2) / 4;

            for (i = 0, step = 1; 1 << i < num_elements; step = step << 1, ++i) {
                list_num = thread_id >> i;
                decreasing = list_num % 2; // if 1, decreasing, if 0, increasing

                for (j = 0, stride = 1 << i; stride >= 1; stride = stride >> 1, j++) {

                    list_num = thread_id >> (i - j);
                    //list_len = stride<<1; 
                    input_idx = thread_id + list_num * stride;
                    //temp = data[input_idx];
                    //char[16] status; 
                    //status = (decreasing) ? "Decreasing" : " Increasing";
                    if ((1 << i == num_elements >> 1) && thread_id >= pivot_thread && stride < num_elements >> 2) {
                        decreasing = 1;
                        //printf("have reversed\n");
                    }

                    //printf("Thread_id is %d, thread list is %d, Stride is %d, input index is %d, data at input_idx is %d, %d is greater than %d, and we are %d\n", thread_id, list_num, stride, input_idx, temp, max(data[input_idx], data[input_idx + stride]), min(data[input_idx], data[input_idx + stride]), decreasing);

                //Consider only writing to global memory if there is a switch, instead of every time? 
                //Need some way of handling shared data beyond the limit of one block
                //Possibly read from Mmemory if input_idx is too high? But how to handle???
                //figure out which is worse, a few lines in an if, or global memory access
                    //Decreasing, we need to swap in the max value of the two
                    int signflip_bitmask = (decreasing ? (((static_cast<int>(decreasing)) << 31) >> 31) : 1);
                    //if (decreasing) {
                    //    //printf("We are decreasing, bit mask is %x flipped and unflipped verstions of each value are %d -> %d, %d -> %d \n", signflip_bitmask,static_cast<int>((data[input_idx] ^ 0xFFFF + 1)| signflip_bitmask), data[input_idx], static_cast<int>(data[input_idx + stride] | signflip_bitmask), data[input_idx+stride]);
                    //    //printf("We are decreasing, bit mask is %x flipped and unflipped verstions of each value are %d -> %d, %d -> %d \n", signflip_bitmask,(data[input_idx]*signflip_bitmask ), data[input_idx], static_cast<int>(data[input_idx + stride] | signflip_bitmask), data[input_idx+stride]);

                    //}
                    int a = data[input_idx] * signflip_bitmask;
                    int b = data[input_idx + stride] * signflip_bitmask;
                    if (a > b) {
                        //Swap,regardless of if decending or ascending
                        data[input_idx] = abs(b);
                        data[input_idx + stride] = abs(a);

                    }



                    /*if (decreasing) {
                        data[input_idx] = max(data[input_idx], data[input_idx + stride]);
                        data[input_idx + stride] = min(temp, data[input_idx + stride]);
                    }
                    else {
                        //it is increasing
                        data[input_idx] = min(data[input_idx], data[input_idx + stride]);
                        data[input_idx + stride] = max(temp, data[input_idx + stride]);
                    }*/
                    __syncthreads(); //find more efficient/educated way of doing this

                }

            }


        }


        __global__
        void opposing_sort_global_only( element_t * data, std::uint32_t invert_at_pos, std::uint32_t num_elements )
        {
            
            //LACK OF SYNCHONIZATION IS ONLY NEEDED IF THIS USES AT MOST 32 PUs! Otherwise we need synchronizing across things
            int const thread_id = blockIdx.x * blockDim.x + threadIdx.x;
            if (thread_id >= num_elements / 2) {
                return;
            }
            //constexpr std::size_t BLOCK = 1024;

            //__shared__ element_t s_data[BLOCK]; // hold 
            //s_data[thread_id] = data[thread_id]; 
            //s_data[thread_id + num_elements / 2] = data[thread_id + num_elements / 2];
                                

            int i; 
            int j; 
            int step; 
            int list_num;
            int input_idx;
            int decreasing; 
            int stride; 
            int temp;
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

                    //Consider only writing to global memory if there is a switch, instead of every time? 
                    //Need some way of handling shared data beyond the limit of one block
                    //Possibly read from Mmemory if input_idx is too high? But how to handle???
                    //figure out which is worse, a few lines in an if, or global memory access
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
            std::uint32_t const threads_per_block = 1024; //Same for Victoria's GPU (A500)
            std::uint32_t const num_blocks =  ( n + threads_per_block - 1 ) / threads_per_block;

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