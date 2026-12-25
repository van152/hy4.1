#pragma once
#include "tier_loader.hpp"
#include "../kernels/cold_mixedbit.hpp"
#include <cstring>
#include <immintrin.h>

namespace hy4::mixedbit {
// One immutable, placement-independent file. Only the panel (not the
// page tail) is resident. No on-disk pointers, variable offsets or mmap.
constexpr size_t stride = (cold::example_bytes+page-1)/page*page;
constexpr size_t records = moe_layers*experts;
constexpr size_t file_bytes = records*stride;
constexpr size_t index(int layer, int id) { return size_t(layer-1)*experts+id; }

using Sources = std::array<const Tensor*,4>;
inline Sources sources(const Catalog& catalog, int layer) {
    auto base = "model.layers."+std::to_string(layer)+".mlp.experts.";
    const auto& gu = catalog.at(base+"gate_up_proj_packed");
    const auto& down = catalog.at(base+"down_proj_packed");
    Sources s{&gu,&catalog.at(gu.scale),&down,&catalog.at(down.scale)};
    constexpr size_t sizes[] = {sizeof(Expert::gu),sizeof(Expert::gu_scale),
                                sizeof(Expert::down),sizeof(Expert::down_scale)};
    for (int i = 0; i < 4; ++i)
        if (s[i]->kind != Kind::expert || s[i]->expert_layer != layer ||
            s[i]->bytes != experts*sizes[i] || !s[i]->file)
            throw std::invalid_argument("mixedbit source geometry");
    return s;
}

// Bind to the same local checkpoint, including slice offsets. Rebuild after
// a copy or replacement. CRC32C detects accidental damage, not hostile input.
using Stamp = std::array<uint64_t,20>;
inline Stamp stamp(const Sources& sources) {
    Stamp key{};
    auto it = key.begin();
    for (auto* t : sources) {
        auto id = t->file->identity();
        it = std::copy(id.begin(),id.end(),it);
        *it++ = t->offset;
    }
    return key;
}

__attribute__((target("sse4.2")))
inline uint32_t checksum(const std::byte* p) {
    uint64_t crc = 0xffffffff;
    static_assert(cold::example_bytes%8 == 0);
    for (size_t i = 0; i < cold::example_bytes; i += 8) {
        uint64_t word;
        std::memcpy(&word,p+i,8);
        crc = _mm_crc32_u64(crc,word);
    }
    return ~uint32_t(crc);
}

inline void seal(std::byte* record, const Stamp& key) {
    auto* tail = record+cold::example_bytes;
    static_assert(cold::example_bytes+sizeof(Stamp)+4 <= stride);
    std::memcpy(tail,key.data(),sizeof(key));
    auto crc = checksum(record);
    std::memcpy(tail+sizeof(key),&crc,4);
}

struct alignas(page) Buffer { std::byte data[stride]; };
static_assert(sizeof(Expert::gu)+page <= stride && sizeof(Buffer)==stride);

// Reuse the record for O_DIRECT input scratch before writing the fixed panel.
inline void encode(const Catalog& catalog, int layer, int id, Expert& raw, Buffer& record) {
    auto inputs = sources(catalog,layer);
    auto key = stamp(inputs);
    auto* dst = reinterpret_cast<std::byte*>(&raw);
    for (auto* t : inputs) {
        const size_t n = t->bytes/experts;
        auto* src = t->file->read(t->offset+id*n,n,record.data,stride);
        std::memcpy(dst,src,n);
        dst += n;
    }
    if (stamp(inputs) != key) throw std::runtime_error("checkpoint changed");
    auto panel = cold::pack(raw,layer,id,{cold::Mode::Example});
    if (panel.bytes.size() != cold::example_bytes) throw std::logic_error("mixedbit stride");
    std::memcpy(record.data,panel.bytes.data(),cold::example_bytes);
    std::memset(record.data+cold::example_bytes,0,stride-cold::example_bytes);
    seal(record.data,key);
}

inline void verify(const std::byte* record, const Stamp& key, int layer, int id) {
    const auto* tail = record+cold::example_bytes;
    uint32_t crc;
    std::memcpy(&crc,tail+sizeof(key),4);
    auto* data = reinterpret_cast<const uint8_t*>(record);
    if (std::memcmp(tail,key.data(),sizeof(key)) || std::memcmp(data,"HYCB",4) ||
        data[8]+256*data[9] != layer || data[10]+256*data[11] != id || checksum(record) != crc)
        throw std::runtime_error("stale or corrupt mixedbit record "+std::to_string(layer)+
                                 "/"+std::to_string(id));
}
} // namespace hy4::mixedbit
