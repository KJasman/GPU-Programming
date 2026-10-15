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


## Exploring A1:

```
.
├── build
├── CMakeLists.txt                          // Parent CMake file: orchastrates building
├── cpu                                     // CPU sort implementation
├── gpu                                     // opposing sort implementation
├── gpu-radix                               // radix sort implementation
├── lib                                     // library files provided in starter code
├── main                                    // program orchestration, modified to accept gpu/cpu/radix args
├── Makefile                                // Handy QoL build script. See below for instructions.
├── out                                     // Default output dir for comparisons
├── README.md                                   
└── run-and-diff.ps1                        // Victoria's helper script, fast resolution to Windows/Linux conflicts 
```

## Running A1

Assuming the marker is on Linux, the following options exist to run the program for your convenience. 
It should be noted that the outputs gets sent `/out/`, in a corresponding directory:


1. `make`, or `make all` to build full solution -- recommended.
2. To run a specific version, e.g. "cpu", the marker may enter `make run-cpu`. Additionally,
"radix" and "gpu" options exist for radix sort and opposing sort, respectively. 
3. To validate the correctness of either opposing or radix sort, the marker can run `make run-test`.
This will regenerate and diff the output. By laziness/convenice, this only diffs the Radix sort, 
although it is trivial enough to change -- or honestly just run diff manually on said output files.
It was easier to use this script than re-running `diff <> <>` dozens of times
4. If the marker would like to use Nvidia's suite of ncu/nsys tools, there is a convenient way to 
generate `.prof` files: `make ncu-<gpu | radix>`, or `make nsys-<gpu | radix>`.

If the marker is on Windows, good luck :)