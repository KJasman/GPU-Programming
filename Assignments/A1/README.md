# Assignment 1

For extra practice with cpp build tools, we have configured a dynamic build configuration,
using CMake and Make to orchestrate.

Useage:

```bash
    make build 
    make run # run cpu and gpu solution
    make run-cpu 
    make run-gpu
    make run-radix
    make clean # clean build files
```

If on Windows, use ./run-and-diff.ps1


## TODO:

1. Complete `gpu/gpu_solution.cu`'s opposing_sort - DONE
1.1 Handle cases of input ! = 2^x =n
1.2 Figure out how on earth to get text highlighting so V doesn't lose her mind
1.3 figure out how to handle bigger input
1.4 validate V's 4am decisions about max shared space
2. Implement radix sort (add to config when we get there)
3. Benchmark CPU/Radix/Bitonic & discuss in video

## Algorithm to implement Batcher's sort

Considers input array of size n, n = 2^x, x some integer
```
if(thread id> n/2){
    return;
}
int i; 
int j; 
int step; 
int list_num;
int input_idx;
int decreasing; 
for (i = 0, step = 1<<i ; step < = log2 (n) ; step <<1, ++i ){
    list_num = thread_id >> i; 
    decreasing = list_num % 2; // if 1, decreasing, if 0, increasing

    for (j =0; stride = 1<<i; stride >= 1 ; stride >>1, j++){
        list_num = thread_id >> (i-j); 
        list_len = stride<<1; 
        input_idx = thread_id + list_num*stride; 
        if(decreasing){
            temp = input[input_idx];
            input[input_idx] = max(input[input_idx], input[input_idx + stride])
            input[input_idx + stride] = min(temp, input[input_idx + stride]); 
        }else {
            //it is increasing
            temp = input[input_idx];
            input[input_idx] = min(input[input_idx], input[input_idx + stride])
            input[input_idx + stride] = max(temp, input[input_idx + stride]);

        }
        
    }
}

```
