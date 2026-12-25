#include "trace.hpp"
#include <iostream>

namespace {
using namespace hotset;

// Check the dispatch tables against independently maintained physical slots.
void verify(const Policy& p, const std::array<std::vector<int>, 3>& pool) {
    std::array<int, 3> n{};
    for (int e = 0; e < experts; ++e) {
        if (p.backing(e) >= 0 && pool[ram].at(p.backing(e)) != e)
            throw std::logic_error("missing primary");
        for (int t = 0; t < 3; ++t) {
            int slot = p.slots(t)[e];
            if (slot == -1 && t != p.owner(e)) continue;
            if (t != p.owner(e) || pool[t].at(slot) != e)
                throw std::logic_error("invalid dispatcher");
            ++n[t];
        }
    }
    for (int g : {0, 1})
        if (n[g] != int(pool[g].size())) throw std::logic_error("unused GPU slot");
}

void simulate(const Trace& tr, const Config& c, int k, int l) {
    const Layout& layout = c.layout[l];
    Policy p(layout, c.mode, c.ways);
    std::array<std::vector<int>, 3> pool;
    auto split = layout.ids.begin() + layout.gpu0;
    pool[0].assign(layout.ids.begin(), split);
    pool[1].assign(split, layout.ids.end());
    pool[ram].resize(p.ram_count(), -1);
    for (int e = 0; e < experts; ++e)
        if (p.backing(e) >= 0) pool[ram].at(p.backing(e)) = e;
    verify(p, pool);
    for (const auto& req : tr.requests) {
        int n[3]{}, fills = 0;
        // Drop the short final block, not a prefix of the next request.
        for (int j = 0; j+k <= req.length; j += k) {
            auto ids = unique(tr.ids[l].data() + (req.start+j)*routes, k);
            for (int e : ids) ++n[p.owner(e)];
            fills += p.finish(ids, [&](int e, int src, int dst) {
                if (pool[ram].at(src) != e || p.owner(e) != ram)
                    throw std::logic_error("bad promotion");
                pool[1].at(dst) = e;
            });
            if (c.ways) verify(p, pool);
        }
        std::cout << c.name << ' ' << k << ' ' << l+1 << ' ' << req.label << ' '
                  << req.start << ' ' << req.length/k << ' ' << n[0] << ' ' << n[1]
                  << ' ' << n[2] << ' ' << fills << '\n';
    }
}
} // namespace

int main() {
    std::ifstream f("build/test.txt");
    Trace tr(f);
    std::cout << "policy k layer domain start blocks gpu0 gpu1 ram fills\n";
    for (const char* name : {"prefix","flat","hot","block8","lru","lfu","probation"}) {
        Config c(name);
        for (int k : {1, 8})
            for (int l = 0; l < layers; ++l) simulate(tr, c, k, l);
    }
}
