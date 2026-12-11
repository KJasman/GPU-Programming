#include <boost/program_options.hpp>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "controller.h"

namespace po = boost::program_options;

int main( int argc, char ** argv )
{
    using namespace csc485b::a3;

    std::vector< std::string > kernels;
    std::size_t M, N, K;
    int iters;

    po::options_description desc( "Options" );
    desc.add_options()
        ( "help,h", "show this help" )
        ( "list", "list available kernels" )
        ( "kernel,k", po::value< std::vector< std::string > >( &kernels )->multitoken(),
          "kernel(s) to run, e.g. -k v3 v4 (default: all)" )
        ( "M", po::value< std::size_t >( &M )->default_value( 4096 ), "rows of A and C" )
        ( "N", po::value< std::size_t >( &N )->default_value( 4096 ), "cols of B and C" )
        ( "K", po::value< std::size_t >( &K )->default_value( 4096 ), "cols of A / rows of B" )
        ( "iters,i", po::value< int >( &iters )->default_value( 10 ), "timed launches per kernel" );

    po::variables_map vm;
    try
    {
        po::store( po::parse_command_line( argc, argv, desc ), vm );
        po::notify( vm );
    }
    catch( po::error const & e )
    {
        std::cerr << e.what() << "\n" << desc << "\n";
        return 2;
    }

    if( vm.count( "help" ) ) { std::cout << desc << "\n"; return 0; }
    if( vm.count( "list" ) )
    {
        for( auto const & name : kernel_names() ) std::cout << name << "\n";
        return 0;
    }

    if( kernels.empty() ) kernels = kernel_names();
    for( auto const & name : kernels )
    {
        if( !is_known_kernel( name ) )
        {
            std::cerr << "Unknown kernel '" << name << "' (see --list)\n";
            return 2;
        }
    }

    // wmma uses 16x16 tiles; non-multiples would need zero padding
    if( M % 16 || N % 16 || K % 16 )
    {
        std::cerr << "M, N, K must be multiples of 16\n";
        return 2;
    }

    auto const results = benchmark_kernels( kernels, M, N, K, iters );

    printf( "A = %zu x %zu, B = %zu x %zu, C = %zu x %zu, %d timed iters\n", M, K, K, N, M, N, iters );
    int const num_sms = sm_count(); // 84 on opur 5080, but maybe different on TA gpu? 
    bool all_correct = true;
    for( auto const & r : results )
    {
        printf( "Ran {%s} : %f ms avg (%f ms min over %d iters), %s. Input sizes: A = %zu x %zu, B = %zu x %zu, result is %zu x %zu.\n"
                " Total multiplications needed %zux%zux%zu = %zu\n",
                r.name.c_str(), r.avg_ms, r.min_ms, iters, r.correct ? "correct" : "borked",
                M, K, K, N, M, N, M, N, K, M * N * K );
        printf( "Throughput = 2*M*K*N/time in seconds*10^-9 = %f GFLOPS over %f milliseconds, "
                "which is %f GFLOPS/SM (there are %d SMs)\n\n",
                r.gflops, r.avg_ms, r.gflops / num_sms, num_sms );
        all_correct &= r.correct;
    }
    return all_correct ? 0 : 1;
}