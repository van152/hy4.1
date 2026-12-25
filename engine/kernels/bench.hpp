#pragma once
#include "gpu.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>

namespace bench {
using namespace hy4;
using std::string;
using std::vector;
using F = vector<float>;

inline void check(hipError_t status, const char* call) {
    if (status != hipSuccess) throw std::runtime_error(string(call)+": "+hipGetErrorString(status));
}
#define HIP(call) ::bench::check((call), #call)
inline bool cpu = false;
inline hipStream_t stream = nullptr;
inline string device;
inline std::mt19937 rng(4102);

inline F random(size_t n, float magnitude = 1.f) {
    std::uniform_real_distribution<float> dist(-magnitude, magnitude);
    F v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

inline float bf16(uint16_t b) {
    uint32_t bits = uint32_t(b)<<16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

struct Manifest {
    struct Slice { size_t offset, size; string path; };
    std::map<string, Slice> table;
    Manifest() {
        std::ifstream in("build/tensors.tsv");
        string name;
        Slice s;
        while (in >> name >> s.offset >> s.size && std::getline(in >> std::ws, s.path))
            table[name] = s;
        if (table.empty()) throw std::runtime_error("run make manifest first");
    }
    template<class T>
    vector<T> load(const string& name, size_t count, size_t total = 0) const {
        auto& s = table.at(name);
        if (s.size != (total ? total : count)*sizeof(T) || count*sizeof(T) > s.size)
            throw std::runtime_error("size mismatch: "+name);
        vector<T> v(count);
        std::ifstream in(s.path, std::ios::binary);
        if (!in.seekg(s.offset).read(reinterpret_cast<char*>(v.data()), count*sizeof(T)))
            throw std::runtime_error("short read: "+name);
        return v;
    }
};

template<class T = float>
struct Buffer {
    size_t n;
    T* p;
    explicit Buffer(size_t n) : n(n) { HIP(hipMalloc((void**)&p, n*sizeof(T))); }
    explicit Buffer(const vector<T>& x) : Buffer(x.size()) { put(x.data()); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { (void)hipFree(p); }
    void put(const T* x) { HIP(hipMemcpy(p, x, n*sizeof(T), hipMemcpyHostToDevice)); }
    vector<T> get() const {
        vector<T> v(n);
        HIP(hipMemcpy(v.data(), p, n*sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

struct Timing { double us, bytes; };
template<class Fn>
Timing timed(size_t bytes, Fn fn, int repeats = 1, int samples = 9, bool wall = false) {
    using Clock = std::chrono::steady_clock;
    hipEvent_t start{}, end{};
    if (!cpu && !wall) {
        HIP(hipEventCreate(&start));
        HIP(hipEventCreate(&end));
    }
    vector<double> times;
    for (int i = -2; i < samples; ++i) {
        if (!cpu && !wall) HIP(hipEventRecord(start, stream));
        auto begin = Clock::now();
        for (int r = 0; r < repeats; ++r) fn();
        double us = std::chrono::duration<double, std::micro>(Clock::now()-begin).count();
        if (!cpu && !wall) {
            HIP(hipGetLastError());
            HIP(hipEventRecord(end, stream));
            HIP(hipEventSynchronize(end));
            float ms;
            HIP(hipEventElapsedTime(&ms, start, end));
            us = ms*1000.;
        }
        if (i >= 0) times.push_back(us/repeats);
    }
    if (!cpu && !wall) {
        HIP(hipEventDestroy(start));
        HIP(hipEventDestroy(end));
    }
    std::sort(times.begin(), times.end());
    return {times[samples/2], double(bytes)};
}

inline void report(string name, Timing m, const F& got, const F& ref, double tol = 2e-5) {
    if (got.empty() || got.size() != ref.size() || !(m.us > 0))
        throw std::runtime_error(name+": empty result, shape or timing error");
    double err = 0, power = 0, peak = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        double diff = double(got[i])-ref[i];
        err += diff*diff;
        peak = std::max(peak, std::abs(diff));
        power += double(ref[i])*ref[i];
    }
    double rel = std::sqrt(err/std::max(power, 1e-30));
    if (!(rel <= tol)) {
        std::fprintf(stderr, "%s rel_l2=%g max_abs=%g\n", name.c_str(), rel, peak);
        throw std::runtime_error("parity failure");
    }
    std::printf("{\"device\":\"%s\",\"op\":\"%s\",\"us\":%.3f,\"GB_s\":%.3f,"
                "\"bytes\":%.0f,\"rel_l2\":%.4g,\"max_abs\":%.4g}\n",
                device.c_str(), name.c_str(), m.us, m.bytes/(1000*m.us), m.bytes, rel, peak);
    std::fflush(stdout);
}

void moe(const Manifest&, bool a8);
void hybrid(const Expert*, const vector<int>& ids, const F& x, const F& gains,
            const F& ref, const string& label, bool a8);
void round_ref(float* x, int width);
constexpr int dsa_tokens = 16387;
void attention(const Manifest&, const vector<int>& ids);
vector<int> indexer(const Manifest&);
void ihc(const Manifest&);
} // namespace bench
