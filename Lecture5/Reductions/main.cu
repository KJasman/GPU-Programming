#include <cuda.h>
#include <vector>
#include <iostream>

__global__
void reduce( int * output, int * input, std::size_t n )
{
    int const th_id = threadIdx.x;
    if( th_id >= n ) { return; }   // protect from going out of array range

    for( std::size_t stride = 1; stride < n; stride <<= 1 ) // double stride
    {
        if( th_id % ( stride << 1 ) == 0 ) // only these threads participate this round
        {
            input[ th_id ] += input[ th_id + stride ]; // access data "stride" indices away
        }
        __syncthreads(); // because we haven't learned about memory or steplocking yet.
    }

    if( th_id > 0 ) { return; } // we only need one thread for the last step

    *output = input[ 0 ]; // copy result to output address
    return;
}

// To be written
int main()
{
    std::vector< int > input{ 3, 7, 5, 1, 9, 10, 3, 4};
    int * d_input;

    int output = -1;
    int *d_output;

    cudaMalloc( (void** ) &d_input, sizeof( int ) * input.size() );
    cudaMalloc( (void** ) &d_output, sizeof( int ) );

    cudaMemcpy( d_input, input.data(), sizeof( int ) * input.size(), cudaMemcpyHostToDevice );

    reduce<<< 1, 12 >>>( d_output, d_input, input.size() );

    cudaMemcpy( &output, d_output, sizeof( int ), cudaMemcpyDeviceToHost );
    std::cout << output << std::endl;
    return EXIT_SUCCESS;
}