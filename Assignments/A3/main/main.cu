#include <chrono>   // for timing
#include <cuda_runtime_api.h>
#include <vector>

#include "cuda_common.h"
#include "data_types.h"
#include "gemm.h"
#include "data_generator.h"

namespace csc485b {
    namespace a3{

        // real simple cpu implementation to compare correctness.
        // Unfortunately not the most naive, since we are using custom data structure
        // Default to float
        template < typename T, typename acc_type = float>
        matrix< acc_type > cpu_gemm( matrix< T > const & A, matrix< T > const & B )
        {
            std::size_t const M = A.rows, K = A.cols, N = B.cols;

            // init
            std::vector< acc_type > a( A.size() ), b( B.size() );
                        
            // convert whatever input type to float. 
            for( std::size_t i = 0; i < a.size(); i++ ){
                a[ i ] = static_cast< acc_type >( A.data[ i ] );
            }

            for( std::size_t i = 0; i < b.size(); i++ ){
                b[ i ] = static_cast< acc_type >( B.data[ i ] );
            }
                
            matrix< acc_type > C( M, N );   

            // vectorizes due to -03 ?
            for( std::size_t r = 0; r < M; r++ )
            {   
                // point to a row of C, so update in place
                acc_type * c_row = &C.data[ r * N ];

                // Get 1 element from A and multiply by all of row B for k loop
                // then add to row of C. k shared by both A and B, so can single loop
                for( std::size_t k = 0; k < K; k++ )
                {
                    // a element at row * col + offset
                    acc_type const a_rk = a[ r * K + k ];
                    // row of b
                    acc_type const * b_row = &b[ k * N ];
                    for( std::size_t c = 0; c < N; c++ )
                        c_row[ c ] += a_rk * b_row[ c ];
                }
            }
            return C;
        }
    }
}

int main()
{   
    using namespace csc485b::a3;
    // single typedefs to switch between v4 and v3 easily
    // using Input = half;
    // using Output = float;
    using Input = int8_t;
    using Output = int;
    // Matrix sizes: 
    // A = M x K
    // B = K x N
    // C = M x N
    // I think needs to be multiple of 16, since wmma uses 16x16 tiles, otherwise we need to 
    // handle odd tile sizes. Can probably do by 0-padding.
    constexpr std::size_t M = 4096; //64
    constexpr std::size_t N = 4096;//32;
    constexpr std::size_t K = 4096;//48;
    static_assert( M % 16 == 0 && K % 16 == 0 && N % 16 == 0, "Must zero pad to use non multiples of 16" );


    int dev = 0, numSMs = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev);
    // printf("SMs: %d\n", numSMs);
    // generate input: Unsure if we want this identical or not. For now different seed
    auto const A = generate_matrix<Input>( M, K, 0 ); 
    auto const B = generate_matrix<Input>( K, N, 1);
    // Send input to GPU    
    Input * d_A;
    Input * d_B;
    Output * d_C;
    // allocate device memoery to store input and output
    CUDA_CALL( cudaMalloc( &d_A, A.bytes() ) );//Allocate space for A
    CUDA_CALL( cudaMalloc( &d_B, B.bytes() ) ); //Allocate space for B
    CUDA_CALL( cudaMalloc( &d_C, M * N * sizeof( Output ) ) ); //Allocate space for C (we know its size but not its contents yet)
    CUDA_CALL( cudaMemcpy( d_A, A.data.data(), A.bytes(), cudaMemcpyHostToDevice ) );
    CUDA_CALL( cudaMemcpy( d_B, B.data.data(), B.bytes(), cudaMemcpyHostToDevice ) );
    
    // Warm up GPU -- this is quite quick, just rerun once before timing.
    //run_tiled_wmma_v3( d_A, d_B, d_C, M, N, K );
    run_tiled_wmma_v4( d_A, d_B, d_C, M, N, K );
    CUDA_CALL( cudaDeviceSynchronize() );
    // select run. Boost's program options? TODO, can just comment out undesired runs for now.


    // clock start
    auto const run_start = std::chrono::high_resolution_clock::now();
    // run picked
    // Naive only works on 16x16x16
    //run_naive_wmma( d_A, d_B, d_C, M, N, K );

    // initial implementation of tiled wmma:
    // run_tiled_wmma_v1( d_A, d_B, d_C, M, N, K );
    //run_tiled_wmma_v3( d_A, d_B, d_C, M, N, K );
    run_tiled_wmma_v4( d_A, d_B, d_C, M, N, K );


    // clock end
    CUDA_CALL(cudaDeviceSynchronize());
    auto const run_end = std::chrono::high_resolution_clock::now();
    // Copy back 
    matrix<Output> C( M, N );
    CUDA_CALL( cudaMemcpy( C.data.data(), d_C, C.bytes(), cudaMemcpyDeviceToHost ) );
    double const runtime_ms = std::chrono::duration_cast< std::chrono::nanoseconds >( run_end - run_start ).count() / 1000000.0; 
    //Convert run time to ms from s(?)
    auto const c_cpu = cpu_gemm<Input, Output>( A, B ); 
    bool const is_correct = (C == c_cpu);//Do we know that comparision works for comparing matricies?

    

    // print input, output, and correctness
    printf("Ran {%s} : %f ms, %s. Input sizes: A = %lu x %lu, B = %lu x %lu, result is %lu x %lu. \n Total multiplications needed %lux%lux%lu = %lu\n", "tiled_wmma_v4", runtime_ms, is_correct ? "correct" : "borked", M, K, K, N, M, N, M, N, K, M*N*K);
    printf("For matrix muliplication, throughput = 2*M*K*N/time in seconds*10^-9 = %f GFLOPS over %f milliseconds, which is %f GFLOPS/SM (there are %d SMs)\n", 2*M*N*K/(runtime_ms*(1e6)), runtime_ms, (2*M*N*K/(runtime_ms*(1e6)))/numSMs, numSMs );
    // printf("Ran {%s} : %f ms, %s\n", "naive_wmma", runtime_ms, is_correct ? "correct" : "borked");

    // Probably only want to print this sometimes, otherwise it's just a dump on big inputs.
    // std::cout<<"A = "<< A << "\n";
    // std::cout<<"B = "<< B << "\n";
    // std::cout<<"C (GPU) = "<< C << "\n";
    // std::cout<<"C (CPU) = "<< c_cpu << "\n";


    // free
    CUDA_CALL( cudaFree( d_A ) );
    CUDA_CALL( cudaFree( d_B ) );
    CUDA_CALL( cudaFree( d_C ) );

    return is_correct ? 0 : 1;
}
