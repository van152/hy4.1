#pragma once
#include "../target/layout.hpp"
#include "../runtime/prefix_tree.hpp"

namespace hy4::server {

struct Settings {
    int batch;
    bool draft;
    bool require_draft;
    size_t prefix_bytes;

    static Settings parse(const char* batch, const char* dfly, bool cascade, int mib) {
        std::string b = batch ? batch : "1";
        if (b != "1" && b != "2") throw std::invalid_argument("HY4_MAX_BATCH: 1 | 2");
        std::string d = dfly ? dfly : (b == "1" || cascade ? "1" : "0");
        if ((d != "1" && d != "0") || (cascade && d == "0"))
            throw std::invalid_argument("HY4_DFLY: 0 | 1 (cascade requires DFly)");
        if (mib < 0 || mib > 1024) throw std::invalid_argument("HY4_PREFIX_MIB: 0..1024");
        return {b == "2" ? 2 : 1,d == "1",cascade || (dfly && d == "1"),size_t(mib)*MiB};
    }
};

struct Admission {
    Budget budget;
    int batch;
    size_t pages;
    runtime::PrefixTree::Sizes bytes;
};

// Only admit a combination that passes the real loader's dry run (including
// current HIP/sysfs free, MemAvailable, the chosen map and reader staging).
// Halve the optional pool before dropping a slot. Never pool card headroom.
template<class Fits>
Admission admit(Settings s, const target::Layout& layout, Budget base, Fits fits) {
    const auto stride = runtime::PrefixTree::Layout{layout.format,base.topology}.page_bytes();
    size_t max_pages = s.prefix_bytes/(stride[0]+stride[1]);
    int width = s.batch == 2 && !s.draft && base.topology == Topology::A0 &&
                layout.capacity <= 4096 && !layout.chunk ? 2 : 1;
    for (;;) {
        auto b = base;
        b.omit_draft = !s.draft;
        b.host_limit = std::min(b.host_limit,57*GiB);
        layout.reserve(b);
        b.gpu_overhead = std::max(b.gpu_overhead,512*MiB);
        // The A0 Stage includes selection/score workspace in the original
        // allowance. The peer is one Context, including its own angle tables.
        b.gpu_reserve[0] += (width-1)*layout.cache();
        if (base.topology == Topology::A0) b.gpu_reserve[0] += width*30*2*sizeof(float);
        b.host_reserve += width*size_t(layout.capacity)*sizeof(int);
        for (size_t n = max_pages;; n /= 2) {
            Admission a{b,width,n,{n*stride[0],n*stride[1]}};
            for (int d : {0,1}) a.budget.gpu_reserve[d] += a.bytes[d];
            // At most 64 radix splits per physical page, including map nodes.
            a.budget.host_reserve += n*64*KiB;
            if (fits(a.budget)) return a;
            if (!n) break;
        }
        if (width == 2) width = 1;
        else if (s.draft && !s.require_draft) s.draft = false;
        else throw std::runtime_error("no safe C=1 placement");
    }
}

inline bool safe_after_load(Topology topology, size_t available,
                            std::array<size_t,2> free) {
    size_t reserve = (topology == Topology::B25 ? 768 : 256)*MiB;
    return available >= 2*GiB && free[0] >= reserve && free[1] >= reserve;
}

} // namespace hy4::server
