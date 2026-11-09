// #include <__clang_cuda_runtime_wrapper.h>
#include <__clang_cuda_builtin_vars.h>
#include <cstddef>  // std::size_t type
#include <cstdint>

#include "../lib/cuda_common.h"
#include "../lib/data_types.h"

namespace csc485b {
namespace a2      {

/**
 * A DenseGraph is optimised for a graph in which the number of edges
 * is close to n(n-1). It is represented using an adjacency matrix.
 */
struct DenseGraph
{
  std::size_t n; /**< Number of nodes in the graph. */
  node_t * adjacencyMatrix; /** Pointer to an n x n adj. matrix */

  /** Returns number of cells in the adjacency matrix. */
  __device__ __host__ __forceinline__
  std::size_t matrix_size() const { return n * n; }
};



namespace gpu {


/**
 * Constructs a DenseGraph from an input edge list of m edges.
 *
 * @pre The pointers in DenseGraph g have already been allocated.
 */
__global__ // NOT YET OPTEMIZED FOR REGISTER USE
void build_graph( DenseGraph g, edge_t const * edge_list, std::size_t m )
{
  //Currently assuming that each block will just have an x dimension, rather than being a grid. We can be clever with this later, but for now I want to keep it simple
    int const th_id = blockIdx.x * blockDim.x + threadIdx.x;
    if(th_id>=m){//Where M is assumed to be the number of edges??
      return;    
    }
    
    uint32_t i = edge_list[th_id].x; 
    uint32_t j = edge_list[th_id].y;
    uint8_t val = 1; 
    if (i == j){
      val = 0; 
      uint32_t matrix_index = indiciesToNumber(i, j, m);
      g.adjacencyMatrix[matrix_index] = val;
    }else { // again, distinctly not optemized, must figure out if it's better to have duplicate writes or branch divergence
      uint32_t matrix_index = indiciesToNumber(i, j, m);
      g.adjacencyMatrix[matrix_index] = val;
      uint32_t matrix_index_other_side = indiciesToNumber(j, i, m);
      g.adjacencyMatrix[matrix_index_other_side] = val;
    }

    return;
}

__device__ 
void single_thread_two_hop( DenseGraph g){
  int const th_id = blockIdx.x * blockDim.x + threadIdx.x;
  if(th_id >= g.n*g.n){
    return; 
  }
  uint32_t array_index = th_id/32; // one warp per cell
  int2 indicies = numberToIndicies( th_id, g.n);
  
  uint32_t i = indicies.x; 
  uint32_t j = indicies.y; 

  // TODO: find a more efficent way to only do the upper triangular section. 

  // Each warp does one horizonal section, which is a bunch of coalesced reads/writes. 
  // each other warp within the block does the next one down (rather than next one along)
  // Because the matrix is symetric, it means that if I would usually need columns (0, j) to (n, j), 
  // I can instead read it as rows instead, ie (j, 0) to (j, n) which makes the reads much easier for
  // the 1D array. 

  // Choosing to do the allocation in blocks of warp size * warp size rather than by a single row at a
  // time means we only need 32 rows held in local memory. Consider the "upper left" most thread in our block 
  // (thread id. x ==0 ) which has some (i,j), then the total memory needed to multiply and get the results for 
  // cells (i,j) to (i+32, j+32) would be (0, j) to (n, j+32) (the columns) and (i, 0) to (i +32, n) (the rows)
  // but we know that the matrix is diagonal, so then all we actually need is the same rows ((i, 0) to (i +32, n))
  // and then the columns but inverted into rows for easy memory reads: (j,0) to (j+32, n)
  // These rows may not align, but for grid sections along they will, meaning grid sections along the diagonal we only 
  // need one chunk from global. The only tricky thing is to then figure out how to index into these arrays
  // There is also the issue that there will be duplicate reads of sections, but I'm not sure how I could reduce that. 
 

  // we have 128 KB per L1 per block. Using 32 bit = 4 byte numbers, that means we can have 128*1,000 B/4B = 32K numbers, 
  // We want to have 2* 32*(n = probably 1024), we can't do this. 

  // But, if we use uint8_t, then we get 128*1000 B / 1B = 128 K numbers, we want to have 2 (rows and columns) * 32 *n (1024 to begin with)
  // 2*32*1024 = 65,536 bytes, which is still less than our max! When we need to scale up, when n = 4096, then we get
  // 2*32*4096 = 262,144 bytes, which is more than we can fit into L1 cache, therefore we will need to find an alternative


  // an optimization that would increase memory use, but decrease computes would be to assign one warp (instead of thread) per output cell. I think this would be 
  // a better result, but I am struggling to figure out the memory side of thing
  // 
  
    // Note to self, it would be most efficient to navigate vertically by blocks, and then each vertical stripe could keep the same "column" rows, and just replace the single
  // actual row row. But, because we do this as blocks, maybe we don't??? If all we cared about was throughput, and not actual compute time, then we could theoretically do
  // do block iterations vertically, which would be sequential, but it would save a huge amount of memory transfers. It would also introduce more race conditions
  // This would hugely improve the throughput of an individual core, but would increase the time of the overall algo



  // New plan!!
  // Each warp is assigned to one cell, using balloting, it iterates over the appropriate data and takes the &, and then ballots. 
  // Each block is assigned to one series of cells in a section . use loop raking, go over each row/column whole thing. 

  
  // 1024 threads/block, 32 threads/warp. 32 warps/block. With each cell being assigned to a whole thread, there are no longer coalesced reads/writes 
  // to global memory unless we do some funky shuffles before writing back, which I think would be less efficient. 
  // If we do this, we don't get coalesced reads/writes from memory though? 
  // for later, maybe assign more than 1 thread per cell and then iterate downward to save on memcpy



  // 
//THese don't have to be shared, it's just easier for now. Can change it later. 
  __shared__ uint32_t endOfRows;
  __shared__ uint32_t startOfRows;

  __shared__ uint32_t startOfColumns;  
  __shared__ uint32_t endOfColumns;




  
  
  //can use extern later to handle N being something other than 1024, for now it is hardcoded TODO make general
uint32_t N = 1024; // TODO make the third variable passed into the kernel 
  __shared__ uint8_t s_rows[(4+8)*1024]; //has to be all in one to save on copies, and also becuase we can only have one dynamically allocated
  // shared memory variable for some reason
  if (threadIdx.x ==0) { //If first in block,
    startOfRows =  indiciesToNumber(i,  0, N); 
    startOfColumns =  indiciesToNumber(j,  0, N);
    endOfRows = indiciesToNumber(i+N, N, N);
  }
  __syncthreads(); 
  int copy_index = startOfRows + threadIdx.x; 
  for(  ; copy_index <= endOfRows; copy_index+= 1024 ){// Plus number of threads per block for loop raking pattern, read the first 1024 vals, then next 1024 vals. 
    // probably will run 4 times with input of 1024, and 16 times with input of 4096

    s_rows[copy_index-startOfRows] = g.adjacencyMatrix[copy_index];

  }//copies all the rows needed for the 4*8 section of cells handled by the block. 
  uint32_t efficientStartOfColumns = max(endOfRows, startOfColumns); // there may be overlap in what is needed, in that case, make use of the data 
  // we have already read from memory. remember for rows we need (i, 0) to (i +4, N), and for columns we need ((j, 0) to (j+8, 0))
  // if (j,0) comes before (i+4, N), then they actually overlap, and we can avoid duplicates. 
  for(copy_index = efficientStartOfColumns; copy_index <= endOfColumns; copy_index += 1024){
    s_rows[efficientStartOfColumns + threadIdx.x] = g.adjacencyMatrix[copy_index]; 
  }//Done loading everything we need from the columns 

  __syncthreads(); 








  if(upperDiagonal(th_id, g.n)){

  }else{
    //Figure out what to do here. It'd be handy to have each thread do it's own writing back, to avoid the ugly writes when we reverse the order of the indicies 
  }


}

/**
  * Repopulates the adjacency matrix as a new graph that represents
  * the two-hop neighbourhood of input graph g
  */
__global__
void two_hop_reachability( DenseGraph g )
{
    // IMPLEMENT ME!
    // square adjacencyMatrix
    // then remove the diagonal and clamp values back to [0,1]
    return;
}

} // namespace gpu
} // namespace a2
} // namespace csc485b