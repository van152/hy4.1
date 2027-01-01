#pragma once
#include "state.hpp"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace hy4::target {

struct Sampling {
    float temperature = 0, top_p = 1, repetition = 1, presence = 0;
    uint64_t seed = 0;

    bool active() const { return temperature > 0 || repetition != 1 || presence != 0; }
    bool valid() const {
        return temperature >= 0 && temperature <= 2 && top_p > 0 && top_p <= 1 &&
               repetition >= .1f && repetition <= 2 && presence >= -2 && presence <= 2;
    }

    // SplitMix64 counter: speculation must never advance RNG state for a
    // rejected suffix. Position zero is the first token after prefill.
    double draw(size_t position) const {
        uint64_t x = seed + 0x9e3779b97f4a7c15ULL*(position+1);
        x = (x^(x>>30))*0xbf58476d1ce4e5b9ULL;
        x = (x^(x>>27))*0x94d049bb133111ebULL;
        return double((x^(x>>31))>>11)*0x1p-53;
    }
};

constexpr int repeat_window = 96;
struct SampleBatch {
    Sampling config;
    int n;
    int tokens[repeat_window+runtime::block]{};
    double uniform[runtime::block]{};

    // The anchor (ids[0]) already ends output. Row j predicts after
    // ids[1..j]; those tokens are live iff all earlier draws matched.
    SampleBatch(Sampling s, const std::vector<int>& output, const int* ids, int rows)
        : config(s), n(int(std::min<size_t>(repeat_window,output.size()))) {
        std::copy(output.end()-n,output.end(),tokens);
        for (int j = 0; j < rows; ++j) {
            if (j) tokens[n+j-1] = ids[j];
            uniform[j] = s.draw(output.size()+j);
        }
    }
};

// Bulk prefill already returns one full, validated row. There is no
// generated history yet. Also used as the CPU reference in parity tests.
inline int sample_first(const float* logits, const Sampling& s, double u) {
    int peak = best(logits);
    if (!s.temperature) return peak;
    std::vector<int> order(runtime::vocab);
    std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    std::vector<double> cdf;
    cdf.reserve(order.size());
    double total = 0;
    for (int id : order)
        cdf.push_back(total += std::exp(double(logits[id]-logits[peak])/s.temperature));
    auto end = std::lower_bound(cdf.begin(),cdf.end(),total*s.top_p);
    return order[std::upper_bound(cdf.begin(),end+1,*end*u)-cdf.begin()];
}

} // namespace hy4::target
