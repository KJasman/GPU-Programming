#include <chrono>   // for timing
#include <cstdint>
#include <driver_types.h>
#include <iostream> // std::cout, std::endl
#include <iterator> // std::ostream_iterator
#include <vector>
#include <type_traits>

#include "dense_graph.h"
#include "sparse_graph.h"

#include "cpu_reference.h"
#include "data_generator.h"
#include "data_types.h"


/**
 * Runs timing tests on a CUDA graph implementation.
 * Consists of independently constructing the graph and then
 * modifying it to its two-hop neighbourhood.
 */
template < typename DeviceGraph >
void run( DeviceGraph g, csc485b::a2::edge_t const * d_edges, std::size_t m )
{
    namespace gpu = csc485b::a2::gpu; // if I have to write this out one more time I'm going to lose my mind.
    using csc485b::a2::node_t;

    cudaDeviceSynchronize();
    uint32_t const threads_per_block_dense = 256; 
    uint32_t const threads_per_block_sparse = 1024;
    uint32_t const threads_per_cell = 32; 

    uint32_t const cells_per_block = threads_per_block_dense/threads_per_cell; 
    uint32_t const totalThreads = g.n * g.n * threads_per_cell ;
    uint32_t const num_blocks_dense =  ( totalThreads + threads_per_block_dense - 1 ) / threads_per_block_dense;
    uint32_t const num_block_sparse = (totalThreads + threads_per_block_sparse - 1)/ threads_per_block_sparse;

    auto const build_start = std::chrono::high_resolution_clock::now();
    // uint32_t const data_size = 1; //So we remember that this is currently only for 8 bit operations 
    uint32_t const data_size = g.n*(cells_per_block+1); 
   
    // if sparse, else... run dense
    // BUILD GRAPH
    if constexpr (std::is_same_v<DeviceGraph, csc485b::a2::SparseGraph>) {
        gpu::build_graph( g, d_edges, m);

    }else{
        // build dense
        cudaMemset(g.adjacencyMatrix, 0, sizeof(node_t)*g.n*g.n);
        gpu::build_graph<<< num_blocks_dense/32, threads_per_block_dense>>>( g, d_edges, m );
    }
    
    CUDA_CALL(cudaDeviceSynchronize());
    // RUN REACHABILITY
    auto const reachability_start = std::chrono::high_resolution_clock::now();
    if constexpr (std::is_same_v<DeviceGraph, csc485b::a2::SparseGraph>) {
        //csc485b::a2::gpu::two_hop_reachability<<< num_blocks_dense, threads_per_block_dense , data_size+1>>>( g );
        printf("reachabiltiy for sparse not supported atm");
    
    }else{

        csc485b::a2::gpu::two_hop_reachability<<< num_blocks_dense, threads_per_block_dense , data_size+1>>>( g );
    }
    

    CUDA_CALL(cudaGetLastError());

    // if same type, copy the scratch buffer back to the adjacency matrix
    // constexpr to only run on if types match
    if constexpr ( std::is_same_v< DeviceGraph, csc485b::a2::DenseGraph > )
    {
        CUDA_CALL( cudaMemcpy( g.adjacencyMatrix, g.scratch, sizeof( csc485b::a2::node_t ) * g.matrix_size(), cudaMemcpyDeviceToDevice ) );
    }
    auto const end = std::chrono::high_resolution_clock::now();

    std::cout << "Build time: "
              << std::chrono::duration_cast<std::chrono::microseconds>(reachability_start - build_start).count()
              << " us"
              << std::endl;

    std::cout << "Reachability time: "
              << std::chrono::duration_cast<std::chrono::microseconds>(end - reachability_start).count()
              << " us"
              << std::endl;
}

/**
 * Allocates space for a dense graph, runs the test code on it,
 * and checks the result against the CPU reference.
 */
bool run_dense( csc485b::a2::edge_list_t const& edges, csc485b::a2::edge_t const * d_edges, std::size_t n, std::size_t m )
{
    using namespace csc485b;

    // allocate device DenseGraph
    a2::node_t * d_matrix, * d_scratch;
    cudaMalloc( (void**)&d_matrix, sizeof( a2::node_t ) * n * n ); 
    cudaMalloc( (void**)&d_scratch, sizeof( a2::node_t ) * n * n );
    a2::DenseGraph d_dg{ n, d_matrix, d_scratch };

    run( d_dg, d_edges, m );

    // check output?
    std::vector< a2::node_t > host_matrix( d_dg.matrix_size() );
    a2::DenseGraph dg{ n, host_matrix.data() };
    CUDA_CALL( cudaMemcpy( dg.adjacencyMatrix, d_dg.adjacencyMatrix, sizeof( a2::node_t ) * d_dg.matrix_size(), cudaMemcpyDeviceToHost ) );

    bool const ok = a2::cpu::matches_reference( host_matrix, a2::cpu::two_hop( edges, n ), n );

    // clean up
    cudaFree( d_matrix );
    cudaFree( d_scratch );
    return ok;
}

/**
 * Allocates space for a sparse graph and then run test
 */
void run_sparse( csc485b::a2::edge_t const * d_edges, std::size_t n, std::size_t m )
{
    using namespace csc485b;

    // allocate device SparseGraph
    a2::node_t * d_offsets, * d_neighbours;
    cudaMalloc( (void**)&d_offsets,    sizeof( a2::node_t ) * n );
    cudaMalloc( (void**)&d_neighbours, sizeof( a2::node_t ) * m );
    a2::SparseGraph d_sg{ n, m, d_offsets, d_neighbours };

    run( d_sg, d_edges, m );

    // clean up
    cudaFree( d_neighbours );
    cudaFree( d_offsets );
}

int main()
{
    using namespace csc485b;

    // Create input
    std::size_t constexpr n = 1024;
    std::size_t constexpr expected_degree = n >> 1;

    a2::edge_list_t const graph = a2::generate_graph( n, n * expected_degree );
    std::size_t const m = graph.size();

    // lazily echo out input graph
    for( auto const& e : graph )
    {
        std::cout << "(" << e.x << "," << e.y << ") ";
    }

    // allocate and memcpy input to device
    a2::edge_t * d_edges;
    cudaMalloc( (void**)&d_edges, sizeof( a2::edge_t ) * m );
    cudaMemcpyAsync( d_edges, graph.data(), sizeof( a2::edge_t ) * m, cudaMemcpyHostToDevice );

    // run your code!
    bool const ok = run_dense( graph, d_edges, n, m );
    // run_sparse( d_edges, n, m );

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}