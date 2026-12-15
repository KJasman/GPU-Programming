# A3

CPU comparison is the bottlneck atm, calculating could be better optimized but not relevant for bench.

Boost program options to select kernels so we can demonstrate milestones nicely.

## Invocation:

Default args are for 4096^2 and 10 iterations to stabilize values 


```sh
make run                                   # all kernels, 4096³, 10 timed iters
make run ARGS="-k v1 v2"                   # several kernels, but not all
make run ARGS="--M 1024 --N 1024 --K 1024" # e.g. different matrix sizes
make run ARGS="-k v3 -i 50"                # e.g more timed iterations
make run ARGS="--list"                     # show kernel options      
make run ARGS="--help"                     # show all options
```

Can combine with profiling using ARGS the same way:

```sh
make sanitize ARGS="-k v3 --M 512 --N 512 --K 512"
sudo make ncu  ARGS="-k v3"      # output in build/prof/
sudo make nsys ARGS="-k v3"
```

## Kernels:

### Naive

single-tile implementation proof-of-concept use of wmma

###  V1
Initial FP16 implementation using half and floats and wmma

### V2
improved FP16 implementation using half and floats and wmma

### V3

INT8 implementation using int8_t and wmma