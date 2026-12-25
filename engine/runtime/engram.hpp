#pragma once

#include "engram_io.hpp"
#include "weights.hpp"

namespace hy4::runtime {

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
