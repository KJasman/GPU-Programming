#include <chrono>   // for timing
#include <cuda_runtime_api.h>
#include <vector>

#include "cuda_common.h"
#include "data_types.h"
#include "gemm.h"
#include "data_generator.h"

namespace csc485b {
    namespace a3{

        // Review to make sure this is correct
        __global__
        void warm_the_gpu( int * data,  std::size_t num_elements )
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

        // real simple cpu implementation to compare correctness.
        // Unfortunately not the most naive, since we are using custom data structure
        matrix< float > cpu_gemm( matrix< half > const & A, matrix< half > const & B )
        {
            matrix< float > C( A.rows, B.cols );
            for( std::size_t r = 0; r < A.rows; r++ )
            {
                for( std::size_t c = 0; c < B.cols; c++ )
                {
                    float accumulate = 0.0f;
                    for( std::size_t k = 0; k < A.cols; k++ )
                    {
                        accumulate += __half2float( A( r, k ) ) * __half2float( B( k, c ) );
                    }
                    C( r, c ) = accumulate;
                }
            }
            return C;
        }
    }
}
 int main()
{   
    using namespace csc485b::a3;
    // same size: defined in gemm.h
    constexpr std::size_t M = gemm::WMMA_M;
    constexpr std::size_t N = gemm::WMMA_N;
    constexpr std::size_t K = gemm::WMMA_K;

    // generate input: Unsure if we want this identical or not. For now different seed
    auto const A = generate_matrix( M, K, 0 );
    auto const B = generate_matrix( K, N, 1);
    // Send input to GPU    
    half * d_A;
    half * d_B;
    float * d_C;
    // allocate device memoery to store input and output
    CUDA_CALL( cudaMalloc( &d_A, A.bytes() ) );
    CUDA_CALL( cudaMalloc( &d_B, B.bytes() ) );
    CUDA_CALL( cudaMalloc( &d_C, M * N * sizeof( float ) ) );
    CUDA_CALL( cudaMemcpy( d_A, A.data.data(), A.bytes(), cudaMemcpyHostToDevice ) );
    CUDA_CALL( cudaMemcpy( d_B, B.data.data(), B.bytes(), cudaMemcpyHostToDevice ) );
    
    // Warm up GPU -- need to think about how to do this more. For now focusing on functionality, skipped -- 
    
    
    // select run. Boost's program options? TODO


    // clock start
    auto const run_start = std::chrono::high_resolution_clock::now();
    // run picked
    run_naive_wmma( d_A, d_B, d_C, M, N, K );
    // clock end
    cudaDeviceSynchronize();
    auto const run_end = std::chrono::high_resolution_clock::now();
    // Copy back 
    matrix<float> C( M, N );
    CUDA_CALL( cudaMemcpy( C.data.data(), d_C, C.bytes(), cudaMemcpyDeviceToHost ) );
    double const runtime_ms = std::chrono::duration_cast< std::chrono::nanoseconds >( run_end - run_start ).count() / 1000000.0;
    auto const c_cpu = cpu_gemm( A, B );
    bool const is_correct = (C == c_cpu);

    

    // print input, output, and correctness
    printf("Ran {%s} : %f ms, %s\n", "naive_wmma", runtime_ms, is_correct ? "correct" : "borked");
    // Probably only want to print this sometimes, otherwise it's just a dump on big inputs.
    std::cout<<"A = "<< A << "\n";
    std::cout<<"B = "<< B << "\n";
    std::cout<<"C (GPU) = "<< C << "\n";
    std::cout<<"C (CPU) = "<< c_cpu << "\n";


    // free
    CUDA_CALL( cudaFree( d_A ) );
    CUDA_CALL( cudaFree( d_B ) );
    CUDA_CALL( cudaFree( d_C ) );

    return is_correct ? 0 : 1;
}
