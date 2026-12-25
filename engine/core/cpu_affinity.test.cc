// c++ -O3 -std=c++17 -fopenmp cpu_affinity.test.cc -o build/test-affinity
#include "cpu_affinity.hpp"
#include <chrono>
#include <iostream>

int main() try {
    namespace cpu = hy4::affinity;
    auto require = [](bool ok) {
        if (!ok) throw std::runtime_error("affinity invariant");
    };
    const auto all = cpu::select(0xffffff,"10");
    require(all.count == 10 && all.allowed == cpu::parse("0-8,10,12-20,22"));
    require(all.places()=="{0},{1},{2},{3},{4},{5},{6},{7},{8},{10}");
    const auto nine = cpu::select(0xffffff,"9");
    require(nine.count == 9 && nine.allowed == cpu::parse("0-8,12-20"));
    auto restricted = cpu::select(cpu::parse("0,12,14,21,23"),"10");
    require(restricted.count == 2 && restricted.worker[1] == 14);
    require(cpu::select(0xffffff,"0-8,10").allowed == cpu::ten);
    for (auto s : {"", "9,11", "21", "0-9", "22,23", "0,", "0-1,1", "-1", "1-0", "24", "x"}) {
        bool caught = false;
        try { cpu::select(0xffffff,s); } catch (const std::invalid_argument&) { caught = true; }
        require(caught);
    }
    bool caught = false;
    try { cpu::select(cpu::bit(9),"10"); } catch (const std::runtime_error&) { caught = true; }
    require(caught);
    auto start = std::chrono::steady_clock::now();
    auto set = cpu::startup();
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now()-start).count();
    require(cpu::effective()==set.allowed && !(set.allowed & ~cpu::healthy));
    auto answer = cpu::probe(1);
    require(answer.correct());
    for (int i = 0; i < 8; ++i) {
        uint32_t v = i+1;
        int sum = 0;
        for (int j = 0; j < 8192; ++j) {
            v = v*1664525u+1013904223u;
            v ^= v>>16;
            sum += (int(v>>28)-8)*(int((v>>13)&255)-128);
        }
        require(answer.dot[i]==sum && answer.state[i]==v);
        auto corrupt = answer;
        corrupt.state[i] ^= 1;
        require(!corrupt.correct());
        corrupt = answer;
        corrupt.dot[i] += 1;
        require(!corrupt.correct());
    }
#ifdef _OPENMP
    cpu::verify_openmp(set);
    std::cout << "OpenMP verified ";
#endif
    std::cout << "allowed=" << std::hex << set.allowed << std::dec << " places=" << set.places()
              << " startup_us=" << us << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
