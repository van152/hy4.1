#pragma once
#include "runtime.hpp"
#include <atomic>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <sched.h>
#include <sys/resource.h>
#include <thread>

namespace hy4::target {
// libgomp binds the initial thread before main. Otherwise all std::thread
// readers inherit one physical core. Only use CPUs in the OpenMP places.
class LoadAffinity {
    cpu_set_t initial{};
public:
    LoadAffinity() {
        if (sched_getaffinity(0,sizeof(initial),&initial)) throw std::runtime_error("getaffinity");
        cpu_set_t readers = initial;
        for (int p = 0; p < omp_get_num_places(); ++p) {
            vector<int> cpus(omp_get_place_num_procs(p));
            omp_get_place_proc_ids(p,cpus.data());
            for (int cpu : cpus) CPU_SET(cpu,&readers);
        }
        if (sched_setaffinity(0,sizeof(readers),&readers)) throw std::runtime_error("reader affinity");
    }
    void restore() const {
        if (sched_setaffinity(0,sizeof(initial),&initial)) throw std::runtime_error("decode affinity");
    }
};

class Monitor {
    string paths[2];
    size_t high[2]{}, low = SIZE_MAX, samples = 0;
    std::atomic<bool> stop{false};
    std::thread worker;
    void sample() {
        for (int d : {0,1}) {
            size_t n;
            if (!(std::ifstream(paths[d]) >> n)) throw std::runtime_error("VRAM telemetry");
            high[d] = std::max(high[d],n);
        }
        low = std::min(low,available_ram());
        ++samples;
    }
public:
    Monitor() {
        for (int d : {0,1})
            paths[d] = "/sys/bus/pci/devices/"+gpu_info(d).pci+"/mem_info_vram_used";
        sample();
        worker = std::thread([this] {
            try {
                while (!stop.load()) {
                    sample();
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
            } catch (...) { stop = true; }
        });
    }
    ~Monitor() {
        stop = true;
        if (worker.joinable()) worker.join();
    }
    void report() {
        if (stop.exchange(true)) throw std::runtime_error("peak sampling failed");
        worker.join();
        sample();
        rusage ru{};
        if (getrusage(RUSAGE_SELF,&ru)) throw std::runtime_error("getrusage");
        std::cout << R"({"vram_peak_bytes":[)" << high[0] << ',' << high[1]
             << R"(],"samples":)" << samples << R"(,"maxrss_KiB":)" << ru.ru_maxrss
             << R"(,"min_available_bytes":)" << low << "}\n";
    }
};

} // namespace hy4::target
