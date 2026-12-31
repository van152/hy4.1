#pragma once
#include "../core/tier_loader.hpp"
#include <algorithm>
#include <numeric>
#include <utility>

namespace hy4::target {

// One prior complete prompt tile per table, confined to a single turn.
// Keep only raw, immutable BF16 rows and their absolute table indices.
// No token, hidden state, prediction or KV entry is accepted from here.
struct EngramCarry {
    static constexpr int tile = 2048;
    struct Entry { int64_t id; int slot; };
    std::vector<Entry> index;
    std::vector<Row> rows;
    const void* source = nullptr;
    int layer = 0, end = 0;

    bool matches(const void* owner, int site, int pos) const {
        return source && source == owner && layer == site && end == pos;
    }

    // Publish only after both the complete gather and the original
    // feature computation have succeeded. A failed turn owns no successor.
    void publish(const void* owner, int site, int pos, std::vector<Entry>&& keys,
                 std::vector<Row>&& data) {
        source = owner;
        layer = site;
        end = pos+tile;
        index = std::move(keys);
        rows = std::move(data);
    }
};

// The head ranges are disjoint. Merge unique absolute row IDs with the
// previous sorted index; the head-local lookup alone is not a cache key.
// New reads fill a contiguous prefix. Hits occupy the suffix, so neither
// a short read nor an empty prefix can clobber a reused row.
inline size_t plan_rows(const std::vector<int64_t>& indices, std::vector<Lookup>& requests,
                        std::vector<Row>& rows, std::vector<int>& slot,
                        const EngramCarry* previous, std::vector<EngramCarry::Entry>* keep) {
    const size_t count = indices.size();
    if (requests.size() != count || rows.size() != count || slot.size() != count ||
        (keep && (count > EngramCarry::tile*heads || !keep->empty())))
        throw std::invalid_argument("Engram row plan");
    std::vector<int> order(count);
    std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](int a, int b) { return indices[a] < indices[b]; });
    std::vector<Lookup> reads;
    reads.reserve(count);
    if (keep) keep->reserve(count);
    size_t cursor = 0, tail = count;
    int64_t last = -1;
    int where = 0;
    for (int i : order) {
        const int64_t id = indices[i];
        if (id < 0) continue; // the caller zeroes padding
        if (last != id) {
            if (previous) {
                while (cursor < previous->index.size() && previous->index[cursor].id < id)
                    ++cursor;
            }
            if (previous && cursor < previous->index.size() && previous->index[cursor].id == id) {
                where = int(--tail);
                rows[where] = previous->rows.at(previous->index[cursor].slot);
            } else {
                where = int(reads.size());
                reads.push_back(requests[i]);
            }
            if (keep) keep->push_back({id,where});
            last = id;
        }
        slot[i] = where;
    }
    requests.swap(reads);
    return count-tail;
}

} // namespace hy4::target
