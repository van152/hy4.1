#pragma once
#include "../kv.hpp"
#include "../runtime/cache.hpp"
#include <algorithm>
#include <cstdlib>
#include <sstream>

namespace hy4::target {
struct Layout {
    int capacity, chunk;
    KVFormat format;

    int kv_rows(bool sparse) const {
        return sparse || capacity <= 4096 ? capacity : runtime::window+runtime::block;
    }
    int key_rows() const { return capacity <= 4096 ? capacity : 4+runtime::block; }

    size_t mla(int first = 0, int end = runtime::layers) const {
        size_t bytes = 0;
        for (int i = first; i < end; ++i) {
            bool sparse = runtime::dsa(i);
            bytes += kv_rows(sparse)*kv_stride(layer_format(format,sparse));
        }
        return bytes;
    }
    size_t cache(int first = 0, int end = runtime::layers) const {
        size_t groups = (capacity+3)/4;
        size_t bytes = mla(first,end)+(2*capacity+groups)*64*sizeof(float);
        for (int i = first; i < end; ++i)
            if (runtime::dsa(i)) bytes += (groups+key_rows())*128*sizeof(float);
        return bytes;
    }

    void reserve(Budget& b, bool server = false) const {
        if (capacity < 1 || capacity > 131072 || chunk < 0 || chunk > 1024)
            throw std::invalid_argument("invalid session geometry");
        const size_t staging = chunk > runtime::block ?
            (runtime::window+chunk)*kv_stride(layer_format(format,false)) : 0;
        const size_t bulk = chunk ? 112*MiB+chunk*768*KiB+staging : 0;
        // Keep the same safety and workspace above both formats. The credit
        // is a partition of GPU0's real free space, never added to free VRAM.
        b.gpu_reserve[0] = 448*MiB+bulk+cache(b.first_layer,b.end_layer);
        b.gpu_reserve[1] = std::max(b.gpu_reserve[1],384*MiB+chunk*224*KiB);
        // Split (do not enlarge or discount) the existing 4 GiB envelope.
        // The loader charges both fields against its cap and live headroom.
        b.host_reserve = 4*GiB+(chunk ? 128*MiB+chunk*320*KiB : 0);
        if (server) {
            if (b.extra_host_bytes > host_ceiling-2*GiB)
                throw std::invalid_argument("server host budget");
            b.extra_host_bytes += 2*GiB; // HTTP, CPU ViT and the FP32 pipe
            b.host_reserve -= 2*GiB;
        }
        b.kv_credit = 0;
        if (format == KVFormat::q8_0_v1) {
            // Available only to the marginal allocator; fixed maps cannot grow.
            Layout ref{capacity,chunk,KVFormat::bf16};
            b.kv_credit = ref.mla(b.first_layer,b.end_layer)-mla(b.first_layer,b.end_layer);
        }
    }
};

inline const char* name(KVFormat f) {
    return f == KVFormat::fp32 ? "fp32" : f == KVFormat::bf16 ? "bf16" : "q8_0";
}

inline KVFormat kv_format(int n) {
    auto arg = std::getenv("HY4_KV");
    if (!arg) return n <= 4096 ? KVFormat::fp32 : KVFormat::bf16;
    for (auto f : {KVFormat::fp32,KVFormat::bf16,KVFormat::q8_0_v1})
        if (std::string(arg) == name(f)) return f;
    throw std::invalid_argument("HY4_KV: fp32 | bf16 | q8_0");
}

inline void expert_policy(Budget& b) {
    if (auto path = std::getenv("HY4_EXPERT_MAP")) b.expert_map = path;
    if (auto path = std::getenv("HY4_EXPERT_ORDER")) b.expert_order = path;
    if (auto arg = std::getenv("HY4_BASE_SLOTS")) {
        std::istringstream in(arg);
        char comma;
        auto& s = b.base_slots;
        if (b.expert_order.empty() || !(in >> s[0] >> comma >> s[1]) || comma != ',' ||
            !(in >> std::ws).eof() || s[0] > moe_layers*experts || s[1] > moe_layers*experts-s[0])
            throw std::invalid_argument("HY4_BASE_SLOTS requires a hot order and GPU0,VII caps");
    }
    if (auto arg = std::getenv("HY4_REINVEST")) {
        if (std::string(arg) != "0" && std::string(arg) != "1")
            throw std::invalid_argument("HY4_REINVEST: 0 | 1");
        b.reinvest = std::string(arg) == "1";
    }
}
} // namespace hy4::target
