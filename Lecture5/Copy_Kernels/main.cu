#include <cuda.h>
#include <vector>
#include <iostream>

__global__
void copy( int * output, int const * input, std::size_t n )
{
    int const th_id = threadIdx.x;
    if( th_id >= n ) { return; }

    output[ th_id ] = input[ th_id ];
    return;
}


int main()
{
    std::vector< int > input{ 3, 7, 5, 1, 9, 10, 3, 4};
    int * d_input;

    std::vector< int > output( input.size(), -1 );
    int *d_output;

    cudaMalloc( (void** ) &d_input, sizeof( int ) * input.size() );
    cudaMalloc( (void** ) &d_output, sizeof( int ) * input.size() );

    cudaMemcpy( d_input, input.data(), sizeof( int ) * input.size(), cudaMemcpyHostToDevice );

    copy<<< 1, 12 >>>( d_output, d_input, input.size() );

    cudaMemcpy( output.data(), d_output, sizeof( int ) * output.size(), cudaMemcpyDeviceToHost );
    std::cout << output[ 0 ] << std::endl;
    return EXIT_SUCCESS;
}