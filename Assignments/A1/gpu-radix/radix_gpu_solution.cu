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
                // Need a bunch of these defined at compile-time. 
                // know: bit width of element_t is 32
                // Kinda think these are optimal values
                constexpr std::uint32_t BLOCK = 256; // threads per block
                constexpr std::uint32_t bits_sorted = 4; // 4 bits sorted per pass, so reduce 32 passed to 8. Maybe simt?
                constexpr std::uint32_t items_per_thread = 4; // More items per thread would require more shared memory, but less threads?
                
                constexpr std::uint32_t radix_size = 1 << bits_sorted; // 2^bits_sorted "buckets" for each pass. 
                constexpr std::uint32_t bit_mask = radix_size-1; // mask to extract one digit
                constexpr std::uint32_t tile = items_per_thread * BLOCK; // number of data elements per block
                constexpr std::uint32_t num_passes = 32/bits_sorted; // number of passes to sort all bits
                constexpr std::uint32_t num_warps = BLOCK / 32; // 256/32 =8 
                
                constexpr std::uint32_t scan_block = 1024; // global scan block size.


            } // namespace (anonymous) 

        /**
         * Performs a warp-level scan using shuffle operations.
         * In-register scan across 32 lanes in warp, all threads in warp must call this function to synchronize.
         * lane i results in v[0] + v[1] + ... + v[i]
         * @param val The value to be scanned.
         * @return The scanned value for the calling thread.
         * helper method for scan kernel.
         */
        __device__
        std::uint32_t warp_shuffle_scan(std::uint32_t val){
            std::uint32_t lane = threadIdx.x & 31; // lane index in the warp
            for(std::uint32_t offset = 1; offset < 32; offset <<= 1){
                std::uint32_t n = __shfl_up_sync(0xffffffff, val, offset); // shuffle up to get value from thread offset behind
                if(lane >= offset)
                    val += n; // add to current value if lane is greater than offset
            }
            return val;
        }

        /**
        * Each block count digits in tile and write to histogram.
        */
        __global__
        void get_histogram(element_t const * data, std::uint32_t* histogram, std::size_t num_elements, std::size_t bit_offset){
            __shared__ std::uint32_t s_histogram[radix_size]; // shared memory for histogram

            if (threadIdx.x < radix_size) {
                s_histogram[threadIdx.x] = 0; // initialize shared histogram
            }
            __syncthreads();

            std::size_t base = std::size_t(blockIdx.x) * tile; // starting index for this block: 
            for(std::uint32_t j = 0; j<items_per_thread; j++){
                std::size_t i = base + threadIdx.x + j * BLOCK; // index for this thread's item
                if(i < num_elements){
                    std::uint32_t digit = (data[i] >> bit_offset) & bit_mask; // extract the digit
                    atomicAdd(&s_histogram[digit], 1); // increment the relevant histogram
                }
            }
            __syncthreads();
            if(threadIdx.x < radix_size){
                histogram[threadIdx.x * gridDim.x + blockIdx.x] = s_histogram[threadIdx.x]; // write back to global histogram
            }

        }
        /**
        * scan input data to determine the output index for each element.
        * TODO: This is bottlnecking according to profiling
        */
        __global__
        void scan(std::uint32_t* data, std::uint32_t num_elements){
            constexpr std::uint32_t num_warps = scan_block / 32; 
            __shared__ std::uint32_t s_warp[num_warps]; // shared memory for warp sums

            // consts to make this more readable
            std::uint32_t const x = threadIdx.x;
            std::uint32_t const lane = x & 31; // lane index in the warp
            std::uint32_t const per = (num_elements + scan_block - 1) / scan_block; // entries per thread
            std::uint32_t const begin = x*per; // starting index for this thread
            std::uint32_t const end = min(begin + per, num_elements); // ending index for this thread
            std::uint32_t const warp_id = x / 32; // which warp are we in?

            // sum chunk of data for this thread
            std::uint32_t sum = 0;
            for(std::uint32_t i = begin; i < end; i++){
                sum += data[i];
            }
            // scan the warp sums using warp shuffle scan
            std::uint32_t warp_sum = warp_shuffle_scan(sum);
            if(lane == 31){
                s_warp[warp_id] = warp_sum; // store the last value of each warp
            }
            __syncthreads();

            // warp 0 scans the warp sums and writes back to shared memory
            if(warp_id == 0){
                std::uint32_t w = (x < num_warps) ? s_warp[x] : 0; // get the warp sum for this thread, or 0 if OOB
                w = warp_shuffle_scan(w); // scan the warp sums
                if(x < num_warps){
                    s_warp[x] = w; // write back to shared memory
                }
            }
            __syncthreads();

            // everything before my chunk = keys from earlier lanes IN SAME WARP + my warp prefix 
            std::uint32_t running_sum = (warp_sum-sum) + ((warp_id > 0) ? s_warp[warp_id - 1] : 0);

            // write back the scanned values to global memory
            for(std::uint32_t i = begin; i < end; i++){
                std::uint32_t tmp = data[i]; // store the original value
                data[i] = running_sum;
                running_sum += tmp; // update running sum for next element
            }
        }

        /**
         * locally sort tile by current digit. WRite each key to an offsets, reversign tail on last pass; replaces hills steele 
         TODO: This is big, maybe split into device func if time

         */
        __global__
        void scatter(element_t const * in, element_t * out, std::uint32_t const * offsets, std::size_t n, std::uint32_t shift, std::size_t invert_at_pos, bool last_pass){
            
            __shared__ element_t s_data[tile]; // shared memory for tile
            __shared__ std::uint32_t s_warp[num_warps]; // shared memory for offsets
            __shared__ std::uint32_t s_digit_start[radix_size]; // shared memory for digit start positions

            // constants for readability
            std::uint32_t const x = threadIdx.x;
            std::uint32_t const lane = x & 31; // lane index in the wrap
            std::uint32_t const warp_id = x / 32; // which warp are we in?
            std::uint32_t const base = blockIdx.x * tile; // starting index for this block
            std::uint32_t const remaining = n- base; // remaining elements in this block, can this be less than tile if last block?
            std::uint32_t const valid = (remaining < tile) ? remaining : tile; // number of valid elements in this block
            
            // load data into shared memory & pad like in old radix_sort
            // load per column (well, per thread: each thread returns column)
            for(std::uint32_t i = 0; i < items_per_thread; i++){
                std::uint32_t j = i*BLOCK+x; // index for this thread's item
                s_data[j] = (j < valid) ? in[j+base] : UINT32_MAX; // load data or pad with max value if not valid
            } 
            __syncthreads();

            // split 
            for(std::uint32_t i = 0; i< bits_sorted; i++){
                std::uint32_t bit = shift + i; // current bit to sort on

                //read my keys & coutn zeros
                element_t data[items_per_thread]; 
                std::uint32_t my_zeroes = 0;
                for(std::uint32_t j = 0; j< items_per_thread; j++){
                    data[j] = s_data[x*items_per_thread+j]; // read data from shared memory per row 
                    my_zeroes += ((data[j] >> bit) & 1) == 0; // count zeroes in data
                }

                // same scan as before, but now scan for # zeroes 
                std::uint32_t zeroes= warp_shuffle_scan(my_zeroes); 
                if(lane == 31){
                    s_warp[warp_id] = zeroes;
                }
                __syncthreads();

                if(warp_id == 0){ // warp 0 scans the warp sums and writes back to shared memory
                    std::uint32_t w = (lane < num_warps) ? s_warp[x] : 0; // get the warp sum for this thread, or 0 if OOB
                    w = warp_shuffle_scan(w); // scan the warp sums
                    if(lane < num_warps){
                        s_warp[lane] = w; // write back to shared memory
                    }
                }
                __syncthreads();

                // reshuffle so that zeroes are at the front and ones are at the back, using the offsets to write to global memory
                std::uint32_t zeros_before = (zeroes-my_zeroes) + ((warp_id > 0) ? s_warp[warp_id - 1] : 0); // everything before my chunk = my warp prefix + earlier lanes IN SAME WARP
                std::uint32_t total_zeroes = s_warp[num_warps-1]; // total zeroes in this block
                std::uint32_t next_zero = zeros_before; // next index to write a zero
                std::uint32_t next_one = total_zeroes + (x * items_per_thread - zeros_before);

                for(std::uint32_t j = 0; j< items_per_thread; j++){
                    bool is_zero = ((data[j] >> bit) & 1) == 0; // check if the current bit is zero
                    s_data[is_zero ? next_zero++ : next_one++] = data[j]; // write to shared memory in the correct position
                }
                __syncthreads(); // stop next iteration from reading before this iteration is done reshuffling
            }

            // digit start positions within tile
            for(std::uint32_t j = 0; j<items_per_thread; j++){
                std::uint32_t pos = x*items_per_thread+j; // position in shared memory
                std::uint32_t digit = (s_data[pos] >> shift) & bit_mask; // extract the relevant bits
                if(pos == 0 || digit !=((s_data[pos-1] >> shift) & bit_mask)){ // if first element or digit changed
                    s_digit_start[digit] = pos; // store the start position of this digit
                }
            }
            __syncthreads(); 


            // write key to global memory, invert on last pass
            for(std::uint32_t j = 0; j < items_per_thread; j++){
                std::uint32_t pos = x*items_per_thread+j; // position in shared memory
                if(pos<valid){
                    element_t elem = s_data[pos]; // read data from shared memory
                    std::uint32_t digit = (elem >> shift) & bit_mask; // extract the relevant bits
                    std::uint32_t out_pos = offsets[digit*gridDim.x+blockIdx.x] + (pos - s_digit_start[digit]); // calculate the output position
                
                    // reverse tail if it's the last pass and also pos geq to invert_at_pos
                    if(last_pass && out_pos >= invert_at_pos){
                        out_pos = n - 1 - (out_pos - invert_at_pos); 
                    }
                    out[out_pos] = elem; // write the element to global memory
                }
            }
        }

        /**
        * Performs all the logic of allocating device vectors and copying host/input
        * vectors to the device. Times the opposing_sort() kernel with wall time,
        * but excludes set up and tear down costs such as mallocs, frees, and memcpies.
        */
        void run_radix_soln( std::vector< element_t > data, std::size_t switch_at, std::size_t n )
        {
            if(n==0){
                return;
            }
            std::uint32_t const sort_blocks = ( n + tile - 1 ) / tile; //  tile / block, realistically wont be greater than 4,294,967,295 for uint32
            std::uint32_t const histogram_size = radix_size * sort_blocks; // number of buckets * number of blocks. 

            // Allocate arrays on the device/GPU
            element_t * d_data; 
            cudaMalloc( (void**) & d_data, sizeof( element_t ) * n );
            CHECK_ERROR("Allocating tmp array on device");

            // allocate to allow for writeback of histogram to global memory.
            std::uint32_t * d_histogram; 
            cudaMalloc( (void**) & d_histogram, sizeof( std::uint32_t ) * histogram_size );
            CHECK_ERROR("Allocating histogram array on device");

            element_t * d_tmp;
            cudaMalloc( (void**) & d_tmp, sizeof( element_t ) * n );
            CHECK_ERROR("Allocating tmp array on device");

            cudaMemcpy(d_data, data.data(), sizeof(element_t) * n, cudaMemcpyHostToDevice);
            CHECK_ERROR("Copying input array to device");

            // Warm the cache on the GPU for a more fair comparison
            warm_the_gpu<<< sort_blocks, BLOCK>>>( d_data, switch_at, n );
            
            cudaDeviceSynchronize(); // Force kernel to finish before timing.

            // Time the execution of the kernel that you implemented
            auto const kernel_start = std::chrono::high_resolution_clock::now();
            
            element_t * d_in = d_data;
            element_t * d_out = d_tmp;
            for(std::uint32_t pass = 0; pass < num_passes; pass++){
                std::uint32_t shift = pass * bits_sorted; // which bits to sort on
                get_histogram<<< sort_blocks, BLOCK>>>(d_in, d_histogram, n, shift); // get histogram for this pass
                CHECK_ERROR("Executing get_histogram kernel on device");
                scan<<< 1, scan_block>>>(d_histogram, histogram_size); // scan the histogram to get offsets for this pass
                CHECK_ERROR("Executing scan kernel on device");
                bool last_pass = (pass == num_passes - 1); // check if this is the last pass
                scatter<<< sort_blocks, BLOCK>>>(d_in, d_out, d_histogram, n, shift, switch_at, last_pass); // scatter the elements to their new positions based on the offsets
                CHECK_ERROR("Executing scatter kernel on device");
                std::swap(d_in, d_out); // swap input and output for next pass
            }
            cudaDeviceSynchronize(); // Google suggests sync before end timing for accuracy.

            auto const kernel_end = std::chrono::high_resolution_clock::now();
            

            // After the timer ends, copy the result back, free the device vector,
            // and echo out the timings and the results.
            cudaMemcpy( data.data(), d_in, sizeof( element_t ) * n, cudaMemcpyDeviceToHost );
            CHECK_ERROR("Transferring result back to host");
            cudaFree( d_data );
            cudaFree( d_histogram );
            cudaFree( d_tmp );
            CHECK_ERROR("Freeing device memory");

            std::cout << "Radix Solution time: "
                    << std::chrono::duration_cast<std::chrono::nanoseconds>(kernel_end - kernel_start).count()
                    << " ns" << std::endl;
            std::ofstream outputFile;
            
            outputFile.open("out/RADutput.txt");
            for (auto const x : data) outputFile << x << " "; outputFile.close();
        }

        } // namespace gpu
    } // namespace a1
} // namespace csc485b
