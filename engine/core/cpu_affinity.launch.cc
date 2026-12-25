// c++ -std=c++17 -O2 cpu_affinity.launch.cc -o build/safe
// HY4_SAFE_CORES=9 build/safe ../target/build/target ...
#include "cpu_affinity.hpp"
#include <cerrno>
#include <iostream>
#include <system_error>
#include <unistd.h>

int main(int argc, char** argv) try {
    if (argc < 2) throw std::invalid_argument("usage: safe COMMAND [ARG ...]");
    auto set = hy4::affinity::startup();
    if (unsetenv("GOMP_CPU_AFFINITY") || unsetenv("KMP_AFFINITY") ||
        setenv("OMP_DYNAMIC","FALSE",1) || setenv("OMP_PROC_BIND","spread",1) ||
        setenv("OMP_NUM_THREADS",std::to_string(set.count).c_str(),1) ||
        setenv("OMP_PLACES",set.places().c_str(),1))
        throw std::system_error(errno,std::generic_category(),"OpenMP environment");
    std::cerr << "verified CPU mask=" << std::hex << set.allowed << " places=" << set.places() << '\n';
    execvp(argv[1],argv+1);
    throw std::system_error(errno,std::generic_category(),"execvp");
} catch (const std::exception& e) {
    std::cerr << "safe: " << e.what() << '\n';
    return 1;
}
