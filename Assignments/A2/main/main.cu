#include <chrono>   // for timing
#include <cstdint>
#include <driver_types.h>
#include <iostream> // std::cout, std::endl
#include <iterator> // std::ostream_iterator
#include <vector>
#include <type_traits>
#include <algorithm> // only for pruning duplicates from sparse graph re: ambiguity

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
    uint32_t const threads_per_cell = 32; 

    uint32_t const cells_per_block = threads_per_block_dense/threads_per_cell; 
    uint32_t const totalThreads = g.n * g.n * threads_per_cell ;
    uint32_t const num_blocks_dense =  ( totalThreads/2 + threads_per_block_dense - 1 ) / threads_per_block_dense;

    auto const build_start = std::chrono::high_resolution_clock::now();
    // uint32_t const data_size = 1; //So we remember that this is currently only for 8 bit operations 
    uint32_t const data_size = g.n*(cells_per_block+1); 
   
    // if sparse, else... run dense
    // BUILD GRAPH
    if constexpr (std::is_same_v<DeviceGraph, csc485b::a2::SparseGraph>) {
         // sparse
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
    
    CUDA_CALL( cudaDeviceSynchronize() );   // make sure all done before clock stop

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
 * Allocates space for a dense graph and run dense 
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

    // check output
    std::vector< a2::node_t > host_matrix( d_dg.matrix_size() );
    a2::DenseGraph dg{ n, host_matrix.data() };
    CUDA_CALL( cudaMemcpy( dg.adjacencyMatrix, d_dg.adjacencyMatrix, sizeof( a2::node_t ) * d_dg.matrix_size(), cudaMemcpyDeviceToHost ) );

    bool const ok = a2::cpu::matches_reference( host_matrix, a2::cpu::two_hop( edges, n ), n );

    // clean up
    cudaFree( d_matrix );
    cudaFree( d_scratch );
    return ok;
}


// void print_csr( csc485b::a2::node_t const * d_offsets, csc485b::a2::node_t const * d_neighbours,
//                 std::size_t n, std::size_t entries, std::size_t max_vertices = 16 )
// {
//     using csc485b::a2::node_t;

//     std::vector< node_t > offsets( n ), neighbours( entries );
//     CUDA_CALL( cudaMemcpy( offsets.data(), d_offsets,sizeof( node_t ) * n,cudaMemcpyDeviceToHost ) );
//     CUDA_CALL( cudaMemcpy( neighbours.data(), d_neighbours, sizeof( node_t ) * entries, cudaMemcpyDeviceToHost ) );

//     std::size_t const rows = std::min( n, max_vertices );
//     for( std::size_t v = 0; v < rows; ++v )
//     {
//             std::cout << "neighbours_start_at: ";
//             for( auto v : offsets ) std::cout << v << " ";
//             std::cout << "\nneighbours: ";
//             for( auto v : neighbours ) std::cout << v << " ";
//             std::cout << std::endl;

//     }
// }



/**
 * Allocates space for a sparse graph and then run test
 */
void run_sparse( csc485b::a2::edge_t const * d_edges, std::size_t n, std::size_t m )
{
    using namespace csc485b;

    // allocate device SparseGraph
    a2::node_t * d_offsets, * d_neighbours;
    size_t const csr_entries = 2* m; // undirected graph, so each edge is stored twice
    cudaMalloc( (void**)&d_offsets,    sizeof( a2::node_t ) * n );
    cudaMalloc( (void**)&d_neighbours, sizeof( a2::node_t ) * csr_entries );
    a2::SparseGraph d_sg{ n, csr_entries, d_offsets, d_neighbours };

    run( d_sg, d_edges, m );
    // print_csr( d_offsets, d_neighbours, n, csr_entries );

    // clean up
    cudaFree( d_neighbours );
    cudaFree( d_offsets );
}


// Helper to remove duplicates from edge list provided to normalize it to spec,
// due to ambiguity betweenm input created by generator and that provided by the spec.
// Spec example and provided generator arnet consistent, and unable to confirm with instructor before submission.
csc485b::a2::edge_list_t remove_dupes( csc485b::a2::edge_list_t edges )
{
    using csc485b::a2::edge_t;

    // need to orient edges so that (u,v) and (v,u) are the same so we can easily drop one
    std::size_t kept = 0;
    for( auto e : edges )
    {
        if( e.x == e.y ) continue;
        if( e.x > e.y ) std::swap( e.x, e.y );
        edges[ kept++ ] = e;
    }
    edges.resize( kept );

    // sort so repeats are adjacent, then drop one
    std::sort( edges.begin(), edges.end(),
               []( edge_t a, edge_t b ){ return a.x != b.x ? a.x < b.x : a.y < b.y; } );
    edges.erase( std::unique( edges.begin(), edges.end(),
                 []( edge_t a, edge_t b ){ return a.x == b.x && a.y == b.y; } ),
                 edges.end() );
    return edges;
}



int main()
{
    using namespace csc485b;

    // Create input
    std::size_t constexpr n = 1024;
    std::size_t constexpr expected_degree = n >> 1;

    a2::edge_list_t const graph = a2::generate_graph( n, n * expected_degree );
    std::size_t const m = graph.size();
    double const density = double( m ) / ( double( n ) * n );   // cast n&m args to double for precision 
    double threshold = 0.5; // threshold for dense vs sparse
    printf("Graph density: %f. Running %s\n", density, density > threshold ? "dense" : "sparse");

    // lazily echo out input graph
    // for( auto const& e : graph )
    // {
    //     std::cout << "(" << e.x << "," << e.y << ") ";
    // }

    // allocate and memcpy input to device
    a2::edge_t * d_edges;
    cudaMalloc( (void**)&d_edges, sizeof( a2::edge_t ) * m );
    cudaMemcpyAsync( d_edges, graph.data(), sizeof( a2::edge_t ) * m, cudaMemcpyHostToDevice );


// // Uncomment for legit worky:
//     if( density > threshold ){
        
//         run_dense( graph, d_edges, n, m );

//     }
//     else
//         {
//             a2::edge_list_t const simple = remove_dupes( graph );
//             std::size_t const m_sparse = simple.size();

//             a2::edge_t * d_edges_sparse;
//             cudaMalloc( (void**)&d_edges_sparse, sizeof( a2::edge_t ) * m_sparse );
//             cudaMemcpy( d_edges_sparse, simple.data(), sizeof( a2::edge_t ) * m_sparse, cudaMemcpyHostToDevice );
//             run_sparse( d_edges_sparse, n, m_sparse );
//             cudaFree( d_edges_sparse );
//         }

    // RUN HERE FOR DBEUGG
    // run your code!
    bool const ok = run_dense( graph, d_edges, n, m );
    // run_sparse( d_edges, n, m );
    cudaFree( d_edges );
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
    // END DEBG
    
    // Uncomment for legit:



//    return 0;
}