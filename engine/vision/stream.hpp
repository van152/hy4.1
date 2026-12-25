#pragma once

#include "span.hpp"
#include "../core/tier_loader.hpp"
#include "../core/hip_util.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>

namespace hy4::vision {
// Same audited catalog as the target; the loader still omits all ViT weights.
// Shard::read uses O_DIRECT, so each possibly unaligned tensor needs a bounce.
struct Source {
    const Catalog& catalog;
    const std::function<bool()>& progress;
    static constexpr size_t bytes = 4608*4608*2 + 2*page;
    std::unique_ptr<void,decltype(&std::free)> scratch{std::aligned_alloc(page,bytes),std::free};

    static int read(void* ptr, const char* key, const int* dims, int rank, uint16_t* dst) {
        auto& self = *static_cast<Source*>(ptr);
        // First read of each transformer bank. Returning failure unwinds
        // the encoder and drains both streams before the pipe acknowledges.
        if (std::strstr(key,".input_layernorm.weight") && !self.progress()) return 1;
        const auto& t = self.catalog.at(key);
        if (!self.scratch || t.dtype != DType::BF16 ||
            t.shape != std::vector<size_t>(dims,dims+rank)) return 1;
        auto raw = t.file->read(t.offset,t.bytes,self.scratch.get(),bytes);
        std::memcpy(dst,raw,t.bytes);
        return 0;
    }
};

inline std::vector<float> encode(const Catalog& catalog, int device, Grid g, const float* patches,
                                 const std::function<bool()>& progress) {
    if (!g.valid()) throw std::invalid_argument("vision grid");
    // The resident model is placed against physical VRAM, not just the HIP
    // allocator's free count. Refuse this turn if either view has changed.
    try {
        auto gpu = gpu_info(device);
        if (std::min(gpu.total-gpu.used,gpu.hip_free) < g.bytes()+Budget{}.gpu_reserve.at(device))
            return {};
    } catch (const std::exception& e) {
        std::cerr << "ViT admission: " << e.what() << '\n';
        return {};
    }
    Source source{catalog,progress};
    std::vector<float> features(g.rows()*out);
    Request r{g,patches,features.data(),Source::read,&source,{}};
    char error[256]{};
    if (hy4_vit_encode(device,&r,error,sizeof error)) {
        std::cerr << "ViT: " << error << '\n';
        return {};
    }
    for (float x : features) if (!std::isfinite(x)) return {};
    return features;
}
} // namespace hy4::vision
