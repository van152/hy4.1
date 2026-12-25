#pragma once

#include "cache.hpp"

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
    // Single caller. One kernel AIO submission across all sites before
    // target compute. A discarded round is drained before buffer reuse.
    // With a second history the two IDs are independent decode anchors.
    EngramReader::Stats prefetch(History, const int* ids, int n, const History* second = nullptr);
    size_t poll_pending();
    const Rows& rows(int layer);  // waits only for this layer; valid until next prefetch
    std::array<Lookup,heads> hash(int layer, int token, History) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hy4::runtime
