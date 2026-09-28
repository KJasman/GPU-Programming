#include <cuda.h>
#include <iostream>

__global__
void add_primes( int * output )
{
    int const first_prime = 3;
    int const second_prime = 5;

    *output = first_prime + second_prime;
    return;
}

// First run with launch configuration <<< 1, 1 >>>
// Then run with launch configuration <<< 1, 8 >>>
// and observe benign race condition.
int main()
{
    int output;
    int *d_output;

    cudaMalloc( (void** ) &d_output, sizeof( int ) );

    add_primes<<< 1, 8 >>>( d_output );

    cudaMemcpy( &output, d_output, sizeof( int ), cudaMemcpyDeviceToHost );
    std::cout << output << std::endl;
    return EXIT_SUCCESS;
}