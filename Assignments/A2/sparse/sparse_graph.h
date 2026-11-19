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
  std::size_t m; /**< Number of edges in the graph. */
  node_t * neighbours_start_at; /** Pointer to an n=|V| offset array */
  node_t * neighbours; /** Pointer to an m=|E| array of edge destinations */
};


namespace gpu {
  // Start of code ported from a1
  // Lazy import instead of including .h since we only need one kernel
  constexpr uint32_t scan_block = 1024;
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
              val += n; // add to current value if lane is greater than offset
      }
      return val;
  }

  __global__
  void scan(uint32_t* data, uint32_t num_elements){
      constexpr uint32_t num_warps = scan_block / 32; 
      __shared__ uint32_t s_warp[num_warps]; // shared memory for warp sums

      // consts to make this more readable
      uint32_t const x = threadIdx.x;
      uint32_t const lane = x & 31; // lane index in the warp
      uint32_t const per = (num_elements + scan_block - 1) / scan_block; // entries per thread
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

/**
 * Constructs a SparseGraph from an input edge list of m edges.
 *
 * @pre The pointers in SparseGraph g have already been allocated.
 * TODO: use multiple SM's to build the graph in parallel
 */
void build_graph( SparseGraph g, edge_t const * edge_list, std::size_t m )
{  
        uint32_t scan_block = 1024; // block size for scan kernel.
    
        // Build sparse
        node_t * N = g.neighbours_start_at;

        // 1. degree of each vertex

        // 2. convert the odegrees into start offsets. Reuse A1 for exclusive scan. 

        // 3. neighbours of each vertex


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