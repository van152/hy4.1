#pragma once

// Oak 3900X topology only. HY4_SAFE_CORES=10 (default), 9 (three CCXs),
// or an explicit CPU list such as 0-8,10. No override permits quarantined IDs.
// Start via cpu_affinity.launch.cc before libgomp initializes. A process-tree
// cpuset is still the outer fence; sched_setaffinity operates on one thread.
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#include <stdexcept>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sched.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace hy4::affinity {
using Mask = uint32_t;
constexpr Mask bit(int cpu) { return Mask(1) << cpu; }
constexpr Mask ten = 0x1ff | bit(10);
constexpr Mask healthy = ten | (ten << 12);

inline Mask parse(const std::string& text) {
    size_t pos = 0;
    auto number = [&] {
        if (pos >= text.size() || text[pos] < '0' || text[pos] > '9')
            throw std::invalid_argument("empty CPU ID");
        int n = 0;
        while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
            n = 10*n+(text[pos++]-'0');
            if (n >= 24) throw std::invalid_argument("not a 3900X CPU ID");
        }
        return n;
    };
    Mask out = 0;
    for (;;) {
        int lo = number(), hi = lo;
        if (pos < text.size() && text[pos] == '-') {
            ++pos;
            hi = number();
            if (lo > hi) throw std::invalid_argument("CPU range");
        }
        for (int i = lo; i <= hi; ++i) {
            if (out & bit(i)) throw std::invalid_argument("duplicate CPU ID");
            out |= bit(i);
        }
        if (pos == text.size()) return out;
        if (text[pos++] != ',') throw std::invalid_argument("CPU list");
    }
}

struct Set {
    Mask allowed = 0;
    std::array<int,10> worker{};
    unsigned count = 0;

    std::string places() const {
        std::string s;
        for (unsigned i = 0; i < count; ++i)
            s += (i ? ",{" : "{")+std::to_string(worker[i])+"}";
        return s;
    }
};

inline Set select(Mask effective, const std::string& mode) {
    Mask requested = mode=="10" ? healthy : mode=="9" ? (0x1ffu | (0x1ffu<<12)) : parse(mode);
    if (requested & ~healthy) throw std::invalid_argument("HY4_SAFE_CORES includes quarantined CPU");
    Set set;
    set.allowed = requested & effective;
    for (int i = 0; i < 12; ++i) {
        if (set.allowed & bit(i)) set.worker[set.count++] = i;
        else if (set.allowed & bit(i+12)) set.worker[set.count++] = i+12;
    }
    if (!set.count) throw std::runtime_error("empty healthy CPU intersection");
    return set;
}

inline Mask effective() {
#ifdef _WIN32
    GROUP_AFFINITY cpus{};
    if (!GetThreadGroupAffinity(GetCurrentThread(),&cpus) || cpus.Group)
        throw std::runtime_error("GetThreadGroupAffinity");
    return Mask(cpus.Mask);
#else
    cpu_set_t cpus;
    if (sched_getaffinity(0,sizeof(cpus),&cpus)) throw std::runtime_error("sched_getaffinity");
    Mask result = 0;
    for (int i = 0; i < 24; ++i) if (CPU_ISSET(i,&cpus)) result |= bit(i);
    return result;
#endif
}

inline void bind(Mask mask) {
    if (!mask || (mask & ~healthy)) throw std::invalid_argument("unsafe CPU mask");
#ifdef _WIN32
    if (!SetThreadAffinityMask(GetCurrentThread(),mask) || effective()!=mask ||
        !(mask & bit(GetCurrentProcessorNumber())))
        throw std::runtime_error("SetThreadAffinityMask/readback");
#else
    cpu_set_t target, actual;
    CPU_ZERO(&target);
    for (int i = 0; i < 24; ++i) if (mask & bit(i)) CPU_SET(i,&target);
    if (sched_setaffinity(0,sizeof(target),&target) ||
        sched_getaffinity(0,sizeof(actual),&actual) || !CPU_EQUAL(&target,&actual))
        throw std::runtime_error("CPU affinity readback");
    int here = sched_getcpu();
    if (here < 0 || !CPU_ISSET(here,&target)) throw std::runtime_error("CPU migrated");
#endif
}

inline void check_topology(const Set& set) {
#ifdef __linux__
    // A changed BIOS numbering scheme must not silently re-enable bad siblings.
    for (int cpu = 0; cpu < 24; ++cpu) {
        if (!(set.allowed & bit(cpu))) continue;
        auto root = "/sys/devices/system/cpu/cpu"+std::to_string(cpu)+"/";
        auto read = [&](const char* path) {
            std::string list;
            if (!(std::ifstream(root+path) >> list)) throw std::runtime_error(root+path);
            return parse(list);
        };
        Mask sib = bit(cpu%12) | bit(cpu%12+12);
        Mask l3 = 7u << ((cpu%12)/3*3);
        auto siblings = read("topology/thread_siblings_list");
        auto shared = read("cache/index3/shared_cpu_list");
        if (!(siblings & bit(cpu)) || (siblings & ~sib) ||
            !(shared & bit(cpu)) || (shared & ~(l3 | (l3<<12))))
            throw std::runtime_error("3900X SMT/L3 topology changed; re-audit CPU IDs");
    }
#else
    (void)set; // Windows is for local functional tests, not oak topology.
#endif
}

struct Answer {
    uint32_t state[8];
    float dot[8];
    bool correct() const {
        constexpr uint32_t expected[] = {2516128475u,3301284845u,4253421092u,2274795258u,
                                         1290551356u,3652066716u,2157253811u,3689008658u};
        constexpr int sums[] = {-500,-28730,4868,-13350,-12594,18662,-38675,25252};
        for (int i = 0; i < 8; ++i)
            if (state[i] != expected[i] || dot[i] != sums[i]) return false;
        return true;
    }
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma"),noinline))
#endif
inline Answer probe(unsigned seed) {
    auto v = _mm256_add_epi32(_mm256_set1_epi32(seed),_mm256_setr_epi32(0,1,2,3,4,5,6,7));
    auto sum = _mm256_setzero_ps();
    for (int i = 0; i < 8192; ++i) {
        v = _mm256_add_epi32(_mm256_mullo_epi32(v,_mm256_set1_epi32(1664525)),
                             _mm256_set1_epi32(1013904223));
        v = _mm256_xor_si256(v,_mm256_srli_epi32(v,16));
        auto w = _mm256_sub_epi32(_mm256_srli_epi32(v,28),_mm256_set1_epi32(8));
        auto a = _mm256_and_si256(_mm256_srli_epi32(v,13),_mm256_set1_epi32(255));
        a = _mm256_sub_epi32(a,_mm256_set1_epi32(128));
        // Absolute partial sums < 2^24, independent of rounding mode.
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(w),_mm256_cvtepi32_ps(a),sum);
    }
    Answer out;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.state),v);
    _mm256_storeu_ps(out.dot,sum);
    return out;
}

inline void check_cpu(int cpu) {
    if (cpu < 0 || cpu >= 24) throw std::invalid_argument("CPU ID");
    bind(bit(cpu));
    if (!probe(1).correct() || effective() != bit(cpu))
        throw std::runtime_error("AVX2 startup mismatch on CPU "+std::to_string(cpu));
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("xsave")))
inline bool supported() {
    unsigned a, b, c, d;
    constexpr unsigned need = bit_AVX | bit_FMA | bit_OSXSAVE;
    return __get_cpuid(1,&a,&b,&c,&d) && (c & need)==need &&
           (_xgetbv(0) & 6)==6 && __get_cpuid_count(7,0,&a,&b,&c,&d) && (b & bit_AVX2);
}
#endif

// Called before Model allocates anything. Probe every eligible logical CPU,
// then restore only the verified healthy mask, never the original unsafe one.
static inline Set startup() {
#if defined(__GNUC__) || defined(__clang__)
    if (!supported())
        throw std::runtime_error("AVX2/FMA required");
#endif
    Mask cpus = effective();
#ifdef _OPENMP
    for (int p = 0; p < omp_get_num_places(); ++p) {
        int n = omp_get_place_num_procs(p);
        if (n < 1 || n > 24) throw std::runtime_error("unexpected OpenMP place");
        int ids[24];
        omp_get_place_proc_ids(p,ids);
        for (int i = 0; i < n; ++i)
            if (ids[i] >= 0 && ids[i] < 24) cpus |= bit(ids[i]);
    }
#endif
    const char* env = std::getenv("HY4_SAFE_CORES");
    Set set = select(cpus,env ? env : "10");
    bind(set.allowed);
    check_topology(set);
    for (int i = 0; i < 24; ++i) if (set.allowed & bit(i)) check_cpu(i);
    bind(set.allowed);
    return set;
}

#ifdef _OPENMP
// Use at the start of an OpenMP caller. The exec launcher below additionally
// sets singleton places so later parallel regions inherit this contract.
inline void verify_openmp(const Set& set) {
    omp_set_dynamic(0);
    omp_set_num_threads(int(set.count));
    int bad = 0;
    #pragma omp parallel reduction(+:bad)
    {
        unsigned i = omp_get_thread_num();
        if (unsigned(omp_get_num_threads()) != set.count || i >= set.count) ++bad;
        else {
            try { check_cpu(set.worker[i]); }
            catch (...) { ++bad; }
        }
    }
    if (bad) throw std::runtime_error("OpenMP startup pin/probe failed");
}
#endif
} // namespace hy4::affinity
