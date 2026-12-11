#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace csc485b::a3 {

    struct bench_result {
        std::string name;
        bool   correct;   // GPU output == CPU reference
        double avg_ms;    // mean over timed iterations
        double min_ms;    // best timed iteration
        double gflops;    // 2*M*N*K / avg time
    };

    std::vector<std::string> kernel_names();
    bool is_known_kernel( std::string const & kernel_name );
    int sm_count();
    // For each invoked kernel: check vagainst CPU reference, then run `iters` timed launches. 
    // CPU reference is computed once per input type. Results come out grouped by type 
    std::vector<bench_result> benchmark_kernels( std::vector<std::string> const & names,
                                                 std::size_t M, std::size_t N, std::size_t K,
                                                 int iters = 10 );
}