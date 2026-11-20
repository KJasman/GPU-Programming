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

 
 /*
    NOTE! explanation of the algorithm that this does, because I had lots and lots of ideas, not all of them got implemented/worked
    Each output cell is handled by one warp. There are a varaible amount of warps in the block, based on how many threads are assigned per block. 
    This is manually related to the main file, so has to be carefully done, but the variables should be the same in both
    Blocks are assigned to a series of cells in a row to help with sequential read writes. The adjacency matrix is a 1D, symetrical array
    and the i, j values are assigned based on the block id and the array_index (based on thread id)
    To handle temporal locality at 4096, we switched from assigning a row of 32 cells to the block and now do 16. This means the 16*N*size of element
    still fit into the shared memory for that block. We then instead of assigning a section of a row per block, we are assigning first a section of the row
    and then the section immedietly below it. Because of the way the matrix works, this means that the 'columns' needed for the multiplication are the same,
     no need for more reads from global for that, but the row changes, so we bring in just one more row. If we really wanted to, (ie if the data was the 
     biggest bottleneck) we could do a bunch of iterations, and only need to read in 1 row at a time, but the 32 (or 16) 'columns' are the same. This would 
     improve throughput, but does increase processing time for one kernel. 

     For each output cell (warp) at i, j we multiply (by & due to it being only 1's and 0's) from (i, 0) to (i, n-1) with the column from (0, j) to (n-1, j)
     Because the matrix is symetrical, we can actually do this with rows instead, so go through and AND (i, k) with (j, k). If any one of these 
     is a 1, then that means that there is some two hop path. We don't care which it was, so we exit. We do this with a warp level sync. 


    */
 
struct DenseGraph
{
  std::size_t n; /**< Number of nodes in the graph. */
  node_t * adjacencyMatrix; /** Pointer to an n x n adj. matrix */
  node_t * scratch; // nxn buffer for two_hop reachability to write to
  /** Returns number of cells in the adjacency matrix. */
  __device__ __host__ __forceinline__
  std::size_t matrix_size() const { return n * n; }
};
/*

Optemization ideas that I will *LEAVE ALONE UNTIL I NEED THEM AND NOT TRY AND IMPLEMENT FROM THE GET-GO!*

Use balloting to get the value of the rows of the inital array. We can store these in int2s, where the 
first 32 bit value stores the value of 32 squares, and the second stores the address, OR we can make an 
array and note their location via the index

We can use warps and any_ warp primatives to check the values after multiplication (OR), which would return 1
if any of those 32 values that were multiplied were 1. 

We can assign each block a single row of input output, and then iterate "down" to make use of temporal locality 
(this becomes sequential, but massively reduces the memory overhead) 
*/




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
    uint32_t matrix_index = indiciesToNumber(i, j, g.n);

    uint8_t val = 1; 
    if (i == j){
      val = 0; 
      g.adjacencyMatrix[matrix_index] = val;
    }else { // again, distinctly not optemized, must figure out if it's better to have duplicate writes or branch divergence
      g.adjacencyMatrix[matrix_index] = val;
      uint32_t matrix_index_other_side = indiciesToNumber(j, i, g.n);
      g.adjacencyMatrix[matrix_index_other_side] = val;
    }

    return;
}

__device__ 
void single_thread_two_hop( DenseGraph g){
  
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
    int THREADS_PER_CELL = 32; 
    int CELLS_PER_BLOCK = blockDim.x/THREADS_PER_CELL; // dynamically set based on block size, but should be a multiple of 32.
    int const th_id = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t iterations = 128*8; 

  if(th_id >= g.n*g.n*THREADS_PER_CELL/iterations){
    return; 
  }
  const uint32_t THREADS_PER_BLOCK = THREADS_PER_CELL* CELLS_PER_BLOCK; 

  const uint32_t NUM_COLUMNS = CELLS_PER_BLOCK; 
  // const uint32_t NUM_ROWS = CELLS_PER_BLOCK/NUM_COLUMNS; 
  const uint32_t array_index = th_id/THREADS_PER_CELL; // one warp per cell, integer division
  const int2 base_indicies = numberToIndicies( blockIdx.x * blockDim.x, g.n);
  const uint32_t base_array_index = (blockIdx.x * blockDim.x)/THREADS_PER_CELL;

  // I want these to go from (i,j) to (i+NUM_ROWS-1, j+NUM_COLUMNS-1)
  // uint32_t i = base_indicies.x + (array_index -base_array_index)/8; 
  // uint32_t j = base_indicies.y + (array_index-base_array_index)%8; 

  const int2 indicies = numberToIndicies( array_index, g.n);
  const uint32_t i = indicies.x*iterations; //We multiply by 2 to make better use of the memeory we already read in, this way first all the even rows run
  //then all the odd rows, making use of the same read in data. 
  const uint32_t j = indicies.y; 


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

  //Correction, we only have 48 KB = 48 K numbers if they are 8bits = 1 byte, then we can hold 48,000/4096 rows with the full data width of 4096
  //  so that means we can have at most 11 rows at once. Every cell we consider needs two rows, but by grouping cells, we can maximize this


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



  
//THese don't have to be shared, it's just easier for now. Can change it later. 
  __shared__ uint32_t endOfRows;
  __shared__ uint32_t startOfRows;

  __shared__ uint32_t startOfColumns;  
  __shared__ uint32_t endOfColumns;
  if(!upperDiagonal(base_array_index+ (NUM_COLUMNS -1) , g.n)){ // Would be more efficient to just check, is j<i, but that's less readable
      // if(threadIdx.x==0){
      //   printf("This block in the lower diagonal, and my thread id is %d, my array index is %d, my indicies are (%d, %d), the end of my block is at (%d, %d)\n", th_id, array_index, i, j, numberToIndicies(base_array_index+ THREADS_PER_BLOCK/THREADS_PER_CELL, g.n).x, numberToIndicies(base_array_index+ THREADS_PER_BLOCK/THREADS_PER_CELL, g.n).y);

      // }       
      return; //this whole section is outside of the upper triangular area
    }

  if (threadIdx.x ==0) { //If first in block,
    //  printf("I am thread 0, and my global thread id is %d, my array index is %d, my indicies are (%d, %d)\n", th_id, array_index, i, j);

    // startOfRows =  indiciesToNumber(i,  0, g.n); 
    startOfColumns =  indiciesToNumber(j,  0, g.n);
    // endOfRows = indiciesToNumber(i+(NUM_ROWS-1), g.n-1, g.n);
    endOfColumns = indiciesToNumber(j+(NUM_COLUMNS-1), g.n-1, g.n);
  } 

extern __shared__ uint8_t s_rows[]; //has to be all in one to save on copies, and also becuase we can only have one dynamically allocated
  // shared memory variable for some reason
  
  __syncthreads(); 
  for(int iteration =0; iteration < iterations; iteration ++){
    if(i+iteration ==g.n){
      return;
    }
    if (threadIdx.x ==0) { //If first in block,
      startOfRows =  indiciesToNumber(i+iteration,  0, g.n); 
      endOfRows = indiciesToNumber(i+iteration, g.n-1, g.n);
    }
      __syncthreads(); 


    int copy_index = startOfRows + threadIdx.x; 
    //Start of rows is by block, and is based on the block number
    for(  ; copy_index <= endOfRows; copy_index+= THREADS_PER_BLOCK ){// Plus number of threads per block for loop raking pattern, read the first 1024 vals, then next 1024 vals. 
      // probably will run 4 times with input of 1024, and 16 times with input of 4096

      s_rows[copy_index-startOfRows] = g.adjacencyMatrix[copy_index];

    }//copies all the rows needed for the 4*8 section of cells handled by the block. 
    __syncthreads();//may not be needed? 
    
    // uint32_t efficientStartOfColumns = max(endOfRows, startOfColumns); // there may be overlap in what is needed, in that case, make use of the data 
    // // we have already read from memory. remember for rows we need (i, 0) to (i +3, g.n), and for columns we need ((j, 0) to (j+7, 0))
    // // if (j,0) comes before (i+3, g.n), then they actually overlap, and we can avoid duplicates. 
    // for(copy_index = efficientStartOfColumns + threadIdx.x; copy_index <= endOfColumns; copy_index += THREADS_PER_BLOCK){
    //   s_rows[copy_index-efficientStartOfColumns] = g.adjacencyMatrix[copy_index]; 
    // }
    // uint32_t startOfColumnsInShared = min(endOfRows-startOfRows +1, startOfColumns - startOfRows);
    uint32_t startOfColumnsInShared  = endOfRows-startOfRows +1; //zero based, but represents the address of the first column element
    uint32_t shared_memory_index = startOfColumnsInShared + threadIdx.x;  //destination index, also zero based
    if(iteration ==0){ //the columns only get copied in once :) 
      for(copy_index = (startOfColumns) + threadIdx.x; copy_index <= endOfColumns; shared_memory_index += THREADS_PER_BLOCK,  copy_index += THREADS_PER_BLOCK){ 
        // if(threadIdx.x == 1023){
        //   printf("In cell (%d , %d ), Array index  %d, about to acces s_rows[%d], with copy_index = %d,  and endOfColumns at %d\n\n\n\n\n\n",
        //                           i, j,     array_index,            (copy_index-startOfColumnsInShared), copy_index, endOfColumns);
        // }
        s_rows[shared_memory_index] = g.adjacencyMatrix[copy_index]; 
      }
    }

    // if(threadIdx.x ==0){
    //     printf("Array index is %d, (%d, %d), Done loading everything we need from the columns \n", array_index, i, j); 
    //   }

    
    __syncthreads(); 
    int val =0; 
    int mask = 0xffffffff;
      auto lane = threadIdx.x % 32;
      if(upperDiagonal( i+iteration,  j, g.n)){
        for(int k =0; k +lane < g.n; k +=32){//loop raking again to ensure good reads. 
          // if(threadIdx.x ==0){
          //   printf("Array index is %d, (%d, %d), k is %d, val is %d\n", array_index, i, j, k, val); 
          // }
          // for cell (i,j) (warp) multiply (i, k) * (k, j) becomes (i, k) * (j, k)
          val |= s_rows[indiciesToNumber(i+iteration, k+lane, g.n)-startOfRows] & s_rows[indiciesToNumber(j, k+lane, g.n)- startOfColumns + startOfColumnsInShared ];
          val |= __any_sync(mask, val);//Because val can either be 1 or zero, it itself is the predicate. This will be true if any thread has found 1
           //apparently __active_mask() only uses threads that are exactly available for ballot, but full mask will wait
          if(val){//If we find any path, we can exit
            // printf("Val is set to 1!\n"); 
            break; // if any break then they all will break because they were all just given the same value for val
            // While we don't technically have any point where we are collating the results, if any one of the rakes found a 1, we can exit, if we are in this one, 
            // then that means the previous rake didn't have one either. 
          }

        } 
      }else{
        return; //whole warp would return or not depending on if it is looking at a something upper diagonal or not. 
      }

      if (i+iteration==j){ // no two hop selfloops!
        val =0; 
      }
    if((threadIdx.x)%32 ==0){//If I am lane 0. write my results back to 
    g.scratch[indiciesToNumber( i+iteration, j, g.n)] = val; // write to scratch to avoid race conditions.
    g.scratch[indiciesToNumber(j, i+iteration, g.n)] = val;// Assign the reverse val as well
    }
  }
//  __syncthreads(); 
  return;
}

} // namespace gpu
} // namespace a2
} // namespace csc485b