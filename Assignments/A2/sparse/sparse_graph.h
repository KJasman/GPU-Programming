#include <cstddef>  // std::size_t type

#include "cuda_common.h"
#include "data_types.h"
#include <cstdint> // included for scan

namespace csc485b {
namespace a2      {

/**
 * A SparseGraph is optimised for a graph in which the number of edges
 * is close to cn, for a small constanct c. It is represented in CSR format.
 */
struct SparseGraph
{
  std::size_t n; /**< Number of nodes in the graph. */
  std::size_t m; /**< Number of entries in neighbours */
  node_t * neighbours_start_at; /** Pointer to an n=|V| offset array */
  node_t * neighbours;  //  pointer to an |m| array of edge destinations
};


namespace gpu {
  // Start of code ported from a1 to avoid redoing a scan :) 
  // Lazy import instead of including .h since we only need one kernel
  constexpr uint32_t scan_threads_per_block = 1024; // scan only launches as a single block.
  constexpr uint32_t threads_per_block = 256; // per vertex kernels. 1 thread : 1 vertex
  
  /**
    * Performs a warp-level scan using shuffle operations.
    * In-register scan across 32 lanes in warp, all threads in warp must call this function to synchronize.
    * lane i results in v[0] + v[1] + ... + v[i]
    * @param val The value to be scanned.
    * @return The scanned value for the calling thread.
    * helper method for scan kernel.
    */
  __device__
  uint32_t warp_shuffle_scan(uint32_t val){
      uint32_t lane = threadIdx.x & 31; // lane index in the warp
      for(uint32_t offset = 1; offset < 32; offset <<= 1){
          uint32_t n = __shfl_up_sync(0xffffffff, val, offset); // shuffle up to get value from thread offset behind
          if(lane >= offset)
              val += n; // add to current value if lane is geq than offset
      }
      return val;
  }

  __global__
  void scan(node_t* data, uint32_t num_elements){
      constexpr uint32_t num_warps = scan_threads_per_block / 32; 
      __shared__ uint32_t s_warp[num_warps]; // shared memory for warp sums

      // consts to make this more readable
      uint32_t const x = threadIdx.x;
      uint32_t const lane = x & 31; // lane index in the warp
      uint32_t const per = (num_elements + scan_threads_per_block - 1) / scan_threads_per_block; // entries per thread
      uint32_t const begin = x*per; // starting index for this thread
      uint32_t const end = min(begin + per, num_elements); // ending index for this thread
      uint32_t const warp_id = x / 32; // which warp are we in?

      // sum chunk of data for this thread
      uint32_t sum = 0;
      for(uint32_t i = begin; i < end; i++){
          sum += data[i];
      }
      // scan the warp sums using warp shuffle scan
      uint32_t warp_sum = warp_shuffle_scan(sum);
      if(lane == 31){
          s_warp[warp_id] = warp_sum; // store the last value of each warp
      }
      __syncthreads();

      // warp 0 scans the warp sums and writes back to shared memory
      if(warp_id == 0){
          uint32_t w = (x < num_warps) ? s_warp[x] : 0; // get the warp sum for this thread, or 0 if OOB
          w = warp_shuffle_scan(w); // scan the warp sums
          if(x < num_warps){
              s_warp[x] = w; // write back to shared memory
          }
      }
      __syncthreads();

      // everything before my chunk = keys from earlier lanes IN SAME WARP + my warp prefix 
      uint32_t running_sum = (warp_sum-sum) + ((warp_id > 0) ? s_warp[warp_id - 1] : 0);

      // write back the scanned values to global memory
      for(uint32_t i = begin; i < end; i++){
          uint32_t tmp = data[i]; // store the original value
          data[i] = running_sum;
          running_sum += tmp; // update running sum for next element
      }
  }
  // end of code ported from a1

    /*
    * Kernel 1: 1 thread/vertex. Each thread counts connected edges and writes to 
    * d_degrees[vertex] = degree of vertex.
    * Takes: list of edges, number of edges, pointer to degrees array, number of vertices
    * 
    */
  __global__
  void count_degrees(edge_t const * edge_list, std::size_t m, node_t * d_degrees, std::size_t n){
    std::size_t const vertex = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; // v
    if (vertex >= n) {
        return; // OOB
    }
    node_t degree = 0;

    for(std::size_t edge_idx = 0; edge_idx < m; edge_idx++){
        // take both (x,y) and compare against vertex.
        node_t const x = edge_list[edge_idx].x;
        node_t const y = edge_list[edge_idx].y;
        if(x==y) continue; // ignoree self-loops
        if(x == vertex || y == vertex){
            degree++; // either x or y could match the vertex since g is undirected
        }
    }
     d_degrees[vertex] = degree; // write degree back to corresponding vertex index in d_degrees
  }

    /*
    * Kernel 2: 1 thread/vertex. Each thread re-reads the edge list and writes each neighbour of its vertex into its section according to the offsets from scan.
    */
    __global__
    void get_neighbours( edge_t const * edge_list, std::size_t m, node_t const * d_offsets, 
            node_t * d_neighbours, std::size_t n ){
        
        std::size_t const vertex = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; // v
        if (vertex >= n) {
            return; // OOB  
        }
        node_t write_pos = d_offsets[vertex]; // next free position to write for this vertex's "section"
        for(std::size_t edge_idx = 0; edge_idx < m; edge_idx++){
            node_t const x = edge_list[edge_idx].x;
            node_t const y = edge_list[edge_idx].y;
            if(x==y) continue; // ignore self-loops
            if(x == vertex){
                d_neighbours[write_pos] = y; // write the neighbour
                write_pos++; // increment the write position for this vertex's section
            } else if(y == vertex){
                d_neighbours[write_pos] = x; // write the neighbour
                write_pos++; // increment the write position for this vertex's section
            }
        }
    }
    /**
    * Constructs a SparseGraph from an input edge list of m edges.
    *
    * @pre The pointers in SparseGraph g have already been allocated.
    * TODO: use multiple SM's to build the graph in parallel. Done but Revisit scan if time 
    */
    void build_graph( SparseGraph & g, edge_t const * edge_list, std::size_t m )
    {  
        // Build sparse
        node_t * d_offsets = g.neighbours_start_at; // N: array of size n.
        uint32_t const num_blocks = ( g.n + threads_per_block - 1 ) / threads_per_block; // 1 thread: vertex
        // First will contain degrees, then later will be converted to offsets by scan   

        // 1. get degree of each vertex 
        
        count_degrees<<<num_blocks, threads_per_block>>>(edge_list, m, d_offsets, g.n);

        // 2. input degrees -> do exclusive prefix sum -> get start offsets.
        // need to not lose the degree: last input of scan. Store on host, will form "m" for SparseGraph.
        node_t h_last_degree = 0;
        cudaMemcpy( &h_last_degree, d_offsets + g.n - 1, sizeof( node_t ), cudaMemcpyDeviceToHost );
        scan<<<1, scan_threads_per_block>>>(d_offsets, g.n);

        // 3. input neighbors of each vertex -> get section of g.neighbors.
        node_t h_last_offset = 0;
        get_neighbours<<<num_blocks, threads_per_block>>>(edge_list, m, d_offsets, g.neighbours, g.n);
        cudaMemcpy( &h_last_offset, d_offsets + g.n - 1, sizeof( node_t ), cudaMemcpyDeviceToHost );
        g.m = h_last_offset + h_last_degree; // # CSR entries; 2 x # edges.

        //printf( "g.m: %zu\n", g.m );   // DEBUG
}

/**
  * Repopulates the adjacency lists as a new graph that represents
  * the two-hop neighbourhood of input graph g
  */
__global__
void two_hop_reachability( SparseGraph g )
{
    // IMPLEMENT ME!
    // algorithm unknown
    return;
}

} // namespace gpu
} // namespace a2
} // namespace csc485b