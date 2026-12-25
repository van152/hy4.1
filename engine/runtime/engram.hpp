#pragma once

#include "weights.hpp"
#include <functional>

namespace hy4::runtime {

constexpr std::array<int,4> engram_layers{1,11,21,31};

struct Rows {
    int layer, n;
    unsigned live;  // bit mask; padding and visual placeholders contribute no residual
    std::array<Row,heads*block> data;
};

class Engram {
public:
    explicit Engram(const Catalog&);
    ~Engram();
    // Submit one verification block before target compute. One bounded AIO
    // worker per layer. A new prefetch waits for any unconsumed previous work.
    // Optional per-site CPU work runs on the same reader before rows()
    // signals completion. Its captured storage must outlive all four jobs.
    using Prepare = std::function<void(const Rows&)>;
    void prefetch(History, const int* ids, int n, Prepare = {});
    const Rows& rows(int layer);  // waits only for this layer; valid until next prefetch
    std::array<Lookup,heads> hash(int layer, int token, History) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class EngramProjection {
public:
    explicit EngramProjection(Weights&);
    ~EngramProjection();
    // In-place [n,4,3072] BF16 device hidden. Use one stream per instance.
    void apply(const Rows&, BF* hidden, hipStream_t stream = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hy4::runtime
