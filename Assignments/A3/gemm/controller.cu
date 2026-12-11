#include "controller.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "cuda_common.h"
#include "data_types.h"
#include "data_generator.h"
#include "gemm.h"   // gemm.h defines non-inline functions: include it ONLY Input this file

namespace csc485b::a3 {
namespace { // annonymous namespace 

    // real simple cpu implementation to compare correctness.
    // Unfortunately not the most naive, since we are using custom data structure
    // Default to float
    template < typename T, typename acc_type = float >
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

    template < typename Input, typename Output >
    struct kernel_entry
    {
        char const * name;
        void (*launch)( Input const *, Input const *, Output *, int, int, int );
        bool only_16x16x16;   // naive kernel ignores M/N/K and does a single tile
    };

    // Register kernels here. Group by int of fp
    kernel_entry< half, float > const fp16_kernels[] = {
        { "naive", run_naive_wmma,    true  },
        { "v1",    run_tiled_wmma_v1, false },
        { "v2",    run_tiled_wmma_v2, false },
    };
    kernel_entry< int8_t, int > const int8_kernels[] = {
        { "v3",    run_tiled_wmma_v3, false },
    };

    bool contains( std::vector< std::string > const & names, char const * name )
    {
        return std::find( names.begin(), names.end(), name ) != names.end();
    }

    // Runs every kernel Input `table` that appears Input `names`, all on the same inputs.
    template < typename Input, typename Output, std::size_t NumKernels >
    void run_suite( kernel_entry< Input, Output > const ( &table )[ NumKernels ],
                    std::vector< std::string > const & names,
                    std::size_t M, std::size_t N, std::size_t K, int iters,
                    std::vector< bench_result > & results )
    {
        // Skip all setup (especially the slow CPU reference) if nothing here was requested.
        bool any = false;
        for( auto const & k : table ) any |= contains( names, k.name );
        if( !any ) return;

        // Inputs: different seeds for A and B
        auto const A = generate_matrix< Input >( M, K, 0 );
        auto const B = generate_matrix< Input >( K, N, 1 );

        Input * d_A; Input * d_B; Output * d_C;
        matrix< Output > C( M, N );
        CUDA_CALL( cudaMalloc( &d_A, A.bytes() ) );
        CUDA_CALL( cudaMalloc( &d_B, B.bytes() ) );
        CUDA_CALL( cudaMalloc( &d_C, C.bytes() ) );
        CUDA_CALL( cudaMemcpy( d_A, A.data.data(), A.bytes(), cudaMemcpyHostToDevice ) );
        CUDA_CALL( cudaMemcpy( d_B, B.data.data(), B.bytes(), cudaMemcpyHostToDevice ) );

        // CPU reference: computed once, shared by every kernel of this type, not timed.
        auto const ref = cpu_gemm< Input, Output >( A, B );

        cudaEvent_t start, stop;
        CUDA_CALL( cudaEventCreate( &start ) );
        CUDA_CALL( cudaEventCreate( &stop ) );

        for( auto const & k : table )
        {
            if( !contains( names, k.name ) ) continue;
            if( k.only_16x16x16 && !( M == 16 && N == 16 && K == 16 ) )
            {
                std::fprintf( stderr, "Skipping {%s}: only works on 16x16x16\n", k.name );
                continue;
            }

            bench_result r{ k.name, false, 0.0, 0.0, 0.0 };

            // Verifiction launch: check against CPU reference, w/o timing.
            // Zero C ono device to force kernel to do work
            CUDA_CALL( cudaMemset( d_C, 0, C.bytes() ) );
            k.launch( d_A, d_B, d_C, M, N, K );
            CUDA_CALL( cudaGetLastError() );
            CUDA_CALL( cudaDeviceSynchronize() );
            CUDA_CALL( cudaMemcpy( C.data.data(), d_C, C.bytes(), cudaMemcpyDeviceToHost ) );
            r.correct = ( C == ref );

            // time launches
            double total_ms = 0.0;
            double best_ms  = std::numeric_limits< double >::max();
            for( int i = 0; i < iters; ++i )
            {
                CUDA_CALL( cudaEventRecord( start ) );
                k.launch( d_A, d_B, d_C, M, N, K );
                CUDA_CALL( cudaEventRecord( stop ) );
                CUDA_CALL( cudaEventSynchronize( stop ) );
                float ms = 0.f;
                CUDA_CALL( cudaEventElapsedTime( &ms, start, stop ) );
                total_ms += ms;
                best_ms = std::min( best_ms, static_cast< double >( ms ) );
            }
            CUDA_CALL( cudaGetLastError() );

            r.avg_ms = total_ms / iters;
            r.min_ms = best_ms;
            r.gflops = 2.0 * M * N * K / ( r.avg_ms * 1e6 );
            results.push_back( r );
        }

        CUDA_CALL( cudaEventDestroy( start ) );
        CUDA_CALL( cudaEventDestroy( stop ) );
        CUDA_CALL( cudaFree( d_A ) );
        CUDA_CALL( cudaFree( d_B ) );
        CUDA_CALL( cudaFree( d_C ) );
    }

} // anonymous namespace

std::vector< std::string > kernel_names()
{
    std::vector< std::string > names;
    for( auto const & k : fp16_kernels ) names.emplace_back( k.name );
    for( auto const & k : int8_kernels ) names.emplace_back( k.name );
    return names;
}

int sm_count(){
    int dev = 0;
    int num_sms = 0;
    CUDA_CALL( cudaGetDevice( &dev ) );
    CUDA_CALL( cudaDeviceGetAttribute( &num_sms, cudaDevAttrMultiProcessorCount, dev ) );
    return num_sms;
}

bool is_known_kernel( std::string const & kernel_name )
{
    auto const names = kernel_names();
    return std::find( names.begin(), names.end(), kernel_name ) != names.end();
}

std::vector< bench_result > benchmark_kernels( std::vector< std::string > const & names,
                                               std::size_t M, std::size_t N, std::size_t K,
                                               int iters )
{
    iters = std::max( iters, 1 );
    std::vector< bench_result > results;
    run_suite( fp16_kernels, names, M, N, K, iters, results );
    run_suite( int8_kernels, names, M, N, K, iters, results );
    return results;
}

} // namespace csc485b::a3