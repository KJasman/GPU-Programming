#include "../lib/algorithm_choices.h"
#include    "../lib/cuda_common.h"
//#include "../lib/cuda.h"

#include <cstdio>
#include <fstream> 

#include <chrono>    // for timing
#include <iostream>  // std::cout, std::endl
#include <cmath>


namespace csc485b {
    namespace a1      {
        namespace gpu     {
            namespace {
                constexpr std::size_t BLOCK = 1024 >> 1;
                constexpr std::size_t ELEMENTS_PER_BLOCK = BLOCK << 1;

                constexpr std::size_t MAX_ELEMENTS_PER_BLOCK = 48000 / 4; // 32 bit int elements: 4 bytes

            }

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

        __global__
        void opposing_sort_all_shared(element_t* data, std::uint32_t invert_at_pos, std::uint32_t num_elements) {
            //ONLY TO BE USED IF N< MAX IN SHARED

            int const thread_id = blockIdx.x * blockDim.x + threadIdx.x;
            if (thread_id >= BLOCK) {
                return;
            }
            if (num_elements > MAX_ELEMENTS_PER_BLOCK) {
                return;
            }
        

            __shared__ element_t s_data[MAX_ELEMENTS_PER_BLOCK]; // hold 
            s_data[thread_id] = data[thread_id];
            s_data[thread_id + num_elements > 1] = data[thread_id + num_elements > 1];

            int i;
            int j;
            int step;
            int list_num;
            int input_idx;
            int decreasing;
            int stride;
            int pivot_thread = 3 * (num_elements / 2) / 4;

            for (i = 0, step = 1; 1 << i < num_elements; step = step << 1, ++i) {
                list_num = thread_id >> i;
                decreasing = list_num % 2; // if 1, decreasing, if 0, increasing

                for (j = 0, stride = 1 << i; stride >= 1; stride = stride >> 1, j++) {

                    list_num = thread_id >> (i - j);
                    input_idx = thread_id + list_num * stride;

                    if ((1 << i == num_elements >> 1) && thread_id >= pivot_thread && stride < num_elements >> 2) {
                        decreasing = 1;
                    }

                    //printf("Thread_id is %d, thread list is %d, Stride is %d, input index is %d, data at input_idx is %d, %d is greater than %d, and we are %d\n", thread_id, list_num, stride, input_idx, temp, max(data[input_idx], data[input_idx + stride]), min(data[input_idx], data[input_idx + stride]), decreasing);
                    int signflip_bitmask = (decreasing ? -1 : 1);

                    int a = s_data[input_idx] * signflip_bitmask;
                    int b = s_data[input_idx + stride] * signflip_bitmask;
                    if (a > b) {//Could use atomic Max here if needed
                        //Swap,regardless of if decending or ascending
                        s_data[input_idx] = abs(b);
                        s_data[input_idx + stride] = abs(a);
                    }

                    //if (decreasing) {
                    //    s_data[input_idx] = max(s_data[input_idx], s_data[input_idx + stride]);
                    //    s_data[input_idx + stride] = min(temp, s_data[input_idx + stride]);
                    //}
                    //else {
                    //    //it is increasing
                    //    s_data[input_idx] = min(s_data[input_idx], s_data[input_idx + stride]);
                    //    s_data[input_idx + stride] = max(temp, s_data[input_idx + stride]);

                    //}
                    __syncthreads(); //find more efficient/educated way of doing this

                }

            }
            data[thread_id] = s_data[thread_id];
            data[thread_id + num_elements > 1] = s_data[thread_id + num_elements > 1];

        }
        __global__
            void opposing_sort(element_t* data, std::uint32_t invert_at_pos, std::uint32_t num_elements, std::uint32_t i, std::uint32_t j)
        {
            int const global_thread_id = blockIdx.x * blockDim.x + threadIdx.x;
            int const internal_thread_id =  threadIdx.x;
            if (global_thread_id >= num_elements / 2) {
                return;
            }
                //printf("normal opposing sort: global thread id is  %d,  block index is %d,  thread index is %d, block dimension is %d, \n", global_thread_id, blockIdx.x,  threadIdx.x, blockDim.x);
            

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
           
            //Max space in shared memory per thread block is 48KB = 480000bytes
            
            int list_num;
            int input_idx;
            int decreasing;
            int stride;
            int pivot_thread = 3 * (num_elements / 2) / 4;
            std::uint32_t biggest_stride = 1 << i;// = 2^i

            //printf("Provided i is %d\n", i);

            __shared__ element_t s_data[ELEMENTS_PER_BLOCK];
            s_data[internal_thread_id*2] = data[global_thread_id*2];
            /*if ((global_thread_id % ELEMENTS_PER_BLOCK >> 2) == 1) {
                printf("moved data from global index %d to internal index %d, value is %d\n ", global_thread_id * 2, internal_thread_id * 2, s_data[internal_thread_id * 2]);
            }*/
            s_data[internal_thread_id * 2 + 1] = data[global_thread_id * 2 + 1];


            for (  ; ((biggest_stride = 1 << i) < num_elements && biggest_stride  < ELEMENTS_PER_BLOCK) ; ++i) {
                list_num = internal_thread_id >> i;
                decreasing = list_num % 2; // if 1, decreasing, if 0, increasing
                for ( stride = 1 << (i-j); stride >= 1; stride = stride >> 1, j++) {
                    
                    list_num = (internal_thread_id >> (i - j));
                    input_idx = (internal_thread_id + list_num * stride);
                    if ((biggest_stride == num_elements >> 1) && global_thread_id >= pivot_thread && stride < num_elements >> 2) {
                        decreasing = 1;
                        //basically, if the biggest stride is the biggest we will get (going across all elements) 
                        // AND the current stride corresponds to the last quarter of the sorting, then swap to decreasing
                        //Should move by warp ideally
                        //printf("have reversed\n");
                    }

                    //printf("internal_thread_id is %d, global_thread_id is %d,  thread list is %d, Stride is %d, input index is %d, data at input_idx is %d, %d is greater than %d, and we are %d\n", internal_thread_id, global_thread_id,  list_num, stride, input_idx, temp, max(data[input_idx], data[input_idx + stride]), min(data[input_idx], data[input_idx + stride]), decreasing);

                //Consider only writing to global memory if there is a switch, instead of every time? 
                //Need some way of handling shared data beyond the limit of one block
                //Possibly read from Mmemory if input_idx is too high? But how to handle???
                //figure out which is worse, a few lines in an if, or global memory access
                    //Decreasing, we need to swap in the max value of the two
                    int signflip_bitmask = (decreasing ? -1 : 1);
                  
                    int a = s_data[input_idx] * signflip_bitmask;
                    int b = s_data[input_idx + stride] * signflip_bitmask;
                    if (a > b) {//Could use atomic Max here if needed
                        //Swap,regardless of if decending or ascending
                        s_data[input_idx] = abs(b);
                        s_data[input_idx + stride] = abs(a);
                    }


                    __syncthreads(); //find more efficient/educated way of doing this

                }
                j = 0; 

            }
            i = 0;
            __syncthreads();
            //if (stride >= ELEMENTS_PER_BLOCK && stride <= num_elements >>1) {//all will evaluate true or all will evaluate false
            //    //IF we are trying to access data outside of this block's scope AND there are still iterations to be processed 
            //    
            //    
            //}

            data[global_thread_id * 2] = s_data[(internal_thread_id * 2)];
            data[global_thread_id * 2 + 1] = s_data[(internal_thread_id * 2) + 1];
           
            __syncthreads();
            return;
            


        }


        __global__
        void opposing_sort_global_only( element_t * data, std::uint32_t invert_at_pos, std::uint32_t num_elements, std::uint32_t i, std::uint32_t j)
        {
            
            int const thread_id = blockIdx.x * blockDim.x + threadIdx.x;
            if (thread_id >= num_elements / 2) {
                return;
            }
                                
            
            int list_num;
            int input_idx;
            int decreasing; 
            int stride; 
            int temp;
            int pivot_thread = 3*(num_elements/2)/4; 

            for (;(stride = 1 << i) < num_elements && stride >= ELEMENTS_PER_BLOCK; i++ ) {
                list_num = thread_id >> i; 
                decreasing = list_num % 2; // if 1, decreasing, if 0, increasing

                for ( stride = 1<<i; stride >= 1 && stride >= ELEMENTS_PER_BLOCK; stride = stride >>1, j++){
                    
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
                j = 0;

                //if (stride >= ELEMENTS_PER_BLOCK && stride <= num_elements >> 1) {//all will evaluate true or all will evaluate false
                //    //IF we are no longer trying to access data outside of this block's scope AND there are still iterations to be processed 

                //    
                //}
                 
            }
            i = 0;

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
            std::uint32_t const threads_per_block = BLOCK; //Same for Victoria's GPU (A500)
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
            
            
            if (n <= threads_per_block << 2) {
                opposing_sort_all_shared << < num_blocks, threads_per_block >> > (d_data, switch_at, n);
                //printf("Running shared only because n<=1024\n");

            }else{
                //printf("Running opposing sort because n > 1024\n");

                /* std::uint32_t* d_i;
                std::uint32_t* d_j;
                cudaError_t err = cudaMalloc((void**)&d_i, sizeof(std::uint32_t));
                if (err != cudaSuccess) {
                    printf("Making Variables\n");
                    return;
                }
                err = cudaMalloc((void**)&d_j, sizeof(std::uint32_t));
                CHECK_ERROR("Making variables");

                if (err != cudaSuccess) {
                    printf("Malloc error abort\n"); 
                    return; 
                }*/



                int x = 0; 
                std::uint32_t i = 0; 
                std::uint32_t j = 0;
                std::uint32_t stride = 0;


                
               /* while (1 << i < n || (1<<(i-j))>1) {
                    opposing_sort << < num_blocks, threads_per_block >> > (d_data, switch_at, n, i, j);
                    for (; ( 1 << i) < n && (1 << i) < ELEMENTS_PER_BLOCK; ++i) {
                        
                    }
                    opposing_sort_global_only << < num_blocks, threads_per_block >> > (d_data, switch_at, n, i, 0);
                    for (;(stride = 1 << i) < n && stride >= ELEMENTS_PER_BLOCK; i++) {
                        
                        for (stride = 1 << i; stride >= 1 && stride >= ELEMENTS_PER_BLOCK; stride = stride >> 1, j++) {
                        }
                    }
                    printf("i is %d, j is %d\n", i, j); 
                                        

                }*/
               
                    do {
                        opposing_sort << < num_blocks, threads_per_block >> > (d_data, switch_at, n, i, j);
                        
                        i = log2(ELEMENTS_PER_BLOCK); 
                        x++; 
                        cudaDeviceSynchronize();


                        if ((1 << i) < n) {
                            j = 0; 
                            
                            opposing_sort_global_only << < num_blocks, threads_per_block >> > (d_data, switch_at, n, i, j);
                            cudaDeviceSynchronize();
                            j = log2(ELEMENTS_PER_BLOCK) - 1; 
                             
                            x++;

                        }
                         
                        if ((1<<x) > n  ) {
                            break; //IF this happens, something went wrong
                        }
                    } while ((1 << i) < n && 1 << (i - j) >= 1);
                    printf("Ran %d kernels\n", x);
                                   
                    cudaDeviceSynchronize();
            }
            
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
            outputFile.close();

        }

        } // namespace gpu
    } // namespace a1
} // namespace csc485b