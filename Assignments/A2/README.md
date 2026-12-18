# Pseudocode for each section - Not changing it since it is well after the deadline, but heads up, this is an older attempt at the algorithm, and while it does seem relatively close, I don't think our code does exactly this. 

If E > (threshold based on V):
then this is a dense graph, (else, treat as sparse graph) and we need to make an adjacency matrix from the list of edges. 
Create a V x V matrix and initialize it to zero
Kernel 1: 
each thread reads one value from the input, and reading off the i,j values, fills the appripriate cell in the matrix with a 1. If there are an duplicates, there may be a double write scenario, but because any thread is only ever writing a 1 (vs an atomic add), there is no problem with this. Additionally, if there is a selfloop, that path is ignored and left as zero *MUST CHECK WITH SEAN ABOUT THIS!!!* 
The above should run in roughly O(1) time on O(E) PUs assuming a PRAM model. Need to do some testing to see if the thread startup overhead is worth it. given this is a dense matrix and therefore E will be approximetly V^2, which is how many threads we need later, it might be smarter to just fuse the kernels and stall the ones with ids >= E until after the adjacency matrix is filled. 


Kernel 2: Create the 2 hop reachability matrix in the graph object. 

Two options, 
1. asign one warp per cell in the matrix. This lets us use balloting for the addition/clamping, but limits us to a matrix of at most 32x32 (Unless we are willing to do multiple rounds, and then ballot that, but that increases the time complexity to be O(V), even if it is divided by a factor of 32. ) This would require 32 * V^2 PUs on a PRAM model 

2. The other option is to assign one thread per cell in the graph, which then iterates over the multiplications, taking the OR of the result, and writes the final result back. This, so long as all the data needed for this can be kept in memory, is much easier to scale up, and would take V^2 PUs, but would take O(V) time 

To iterate through the matrix, each block should be given a section of the adacency matrix. This need only cover the diagonals. With only one thread or warp assigned to one cell, there is no risk of write conflicts, but there is concern about the lack of coaleced reads. The other concern is that if threads are writing back to main, this will result in a risk of read after write race conditions. One option is to read in from global memory only the sections that the block needs, do a mem sync, and then write back to global memory as each result is found. This doesn't need to be atomic, but would be V^2 global memory writes. Alternatively, we could save the local results, and then write the whole thing back at once. This would require an extra grid block sized array in shared memory. We need to do the math on whether it would be worth it. Additionally, writing the result back as one block vs as a whole bunch of individual writes might take more time if we have to iterate through, whereas the one at a time writes might get coaleced?? Not sure how that works with global memory. 

Because for an undirected graph the adjaceny matrix is symetric, we could get away with filling only the top, but that makes later sections complicated, so instead we fill (i,j) and (j, i) when needed. We also only need to fill in the section above the diagonal for the two hop path because it is symetric. We should be able to cleverly select the data that we want to copy to local so that we can be more efficient. This may end up being easier with a 1D array. 

Assuming a 1D array, then we will need to be able to convert from numbers to (i,j) indicies to check if they are diagonals, and from (i,j) to number to be able to fill the array in in the first place. 

Then, instead of assigning a chunk of an array to a block, we instead assign a horizontal section, eg number 0-x, to a block. Determining what information from the original array it will need might be more complicated, but I'm not sure


# Conversions

## (i,j) --> number
(i is row number, j is column number)
here we just do number = i * v + j. 

## number --> (i, j) 
i = number/V
j = number % V

j = number % V
i = (int)(number / V ) (integer division)


