#include "engram_io.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace hy4::runtime {
namespace {

// Frozen export: 2*default_rng(10007*(layer+1)).integers(0,
// INT64_MAX//92620//2, size=3, dtype=int64)+1. Seed=0, NOT embed seed.
constexpr uint64_t mult[4][3] = {
    {81853575799317,39690085502883,24229915018165},
    {19457948045719,44729556510419,84779352922315},
    {72974230057307,21530602121221,55998057243097},
    {29128509562787,16745155128523,22474588302733}
};

int index_of(int layer) {
    auto i = std::find(engram_layers.begin(),engram_layers.end(),layer);
    if (i == engram_layers.end()) throw std::out_of_range("Engram layer");
    return int(i-engram_layers.begin());
}

}  // namespace

struct Engram::Impl {
    explicit Impl(const Catalog& c) : reader(c) {}
    EngramReader reader;
    std::array<Rows,4> results{};
    std::array<size_t,4> first{};
    unsigned collected = 0;
    std::array<Table,4> tables;
    std::array<int,120818> map;
    uint64_t compress(int id) const {
        if (id < 0 || id >= vocab) throw std::out_of_range("token id");
        return map[size_t(id) < map.size() ? id : pad];
    }
};

Engram::Engram(const Catalog& c) : impl_(std::make_unique<Impl>(c)) {
    auto& m = impl_->map;
    alignas(page) std::byte scratch[sizeof(m)+2*page];
    for (int i = 0; i < 4; ++i) {
        int l = engram_layers[i];
        impl_->tables[i] = c.tables().at(l);
        const auto& t = c.at("model.layers."+std::to_string(l)+".engram_layer.lookup_table");
        if (t.dtype != DType::I32 || t.bytes != sizeof(m)) throw std::runtime_error("Engram map");
        auto p = t.file->read(t.offset,t.bytes,scratch,sizeof scratch);
        if (!i) std::memcpy(m.data(),p,sizeof m);
        else if (std::memcmp(m.data(),p,sizeof m)) throw std::runtime_error("distinct maps");
    }
    auto [lo,hi] = std::minmax_element(m.begin(),m.end());
    if (*lo < 0 || *hi != 92619 || m[pad] != 91804) throw std::runtime_error("wrong vocabulary");
}

Engram::~Engram() = default;

std::array<Lookup,heads> Engram::hash(int layer, int token, History history) const {
    int i = index_of(layer);
    const auto& starts = impl_->tables[i].starts;
    const auto* m = mult[i];
    auto bi = impl_->compress(token)*m[0] ^ impl_->compress(history.prev)*m[1];
    auto tri = bi ^ impl_->compress(history.prev2)*m[2];
    std::array<Lookup,heads> out;
    for (size_t h = 0; h < heads; ++h)
        out[h] = {layer,h,(h < heads/2 ? bi : tri) % (starts[h+1]-starts[h])};
    return out;
}

EngramReader::Stats Engram::prefetch(History history, const int* ids, int n, const History* second) {
    if (!ids || n < 1 || n > block || (second && n != 2)) throw std::invalid_argument("Engram batch");
    for (int i = 0; i < n; ++i) impl_->compress(ids[i]);
    std::array<Lookup,engram_layers.size()*block*heads> requests;
    static_assert(requests.size() <= EngramReader::max_batch);
    size_t count = 0;
    unsigned live = 0;
    for (int j = 0; j < n; ++j) {
        int t = ids[j];
        if (t != pad && t != 120120 && t != 120124) live |= 1u<<j;
    }
    for (int layer : engram_layers) {
        auto h = history;
        for (int j = 0; j < n; ++j) {
            if (live & (1u<<j)) {
                auto token = hash(layer,ids[j],j && second ? *second : h);
                std::copy(token.begin(),token.end(),requests.begin()+count);
                count += heads;
            }
            h.push(ids[j]);
        }
    }
    auto stats = impl_->reader.submit(requests.data(),count);
    impl_->collected = 0;
    for (size_t i = 0; i < engram_layers.size(); ++i) {
        impl_->first[i] = i*(count/engram_layers.size());
        auto& r = impl_->results[i];
        r.layer = engram_layers[i];
        r.n = n;
        r.live = live;
    }
    return stats;
}

size_t Engram::poll_pending() {
    return impl_->reader.poll_pending();
}

const Rows& Engram::rows(int layer) {
    int i = index_of(layer);
    auto& r = impl_->results[i];
    if (!r.n) throw std::logic_error("prefetch first");
    if (!(impl_->collected & (1u<<i))) {
        size_t first = impl_->first[i];
        for (int j = 0; j < r.n; ++j) {
            auto dst = r.data.data()+j*heads;
            if (r.live & (1u<<j)) {
                impl_->reader.collect(first,dst,heads);
                first += heads;
            } else std::fill_n(dst,heads,Row{});
        }
        impl_->collected |= 1u<<i;
    }
    return r;
}

}  // namespace hy4::runtime
