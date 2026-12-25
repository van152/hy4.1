#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace hotset {
constexpr int experts = 512, layers = 41, routes = 16, ram = 2;
constexpr int64_t bytes = 3649536;
using Slots = std::array<int, experts>;
enum class Mode { fixed, lru, lfu, probation };

struct Layout {
    // Dense GPU0 IDs, then GPU1 IDs, each in decreasing profile order.
    int gpu0;
    std::vector<int> ids;
    int gpu1() const { return int(ids.size()) - gpu0; }
};

// One layer, single dispatcher. Only the last 'ways' slots of GPU1 can move.
// Every occupant of these slots has permanent RAM backing. No D2H writeback,
// no invisible overcommit: allocate ram_count() experts, not 512 - ids.size().
class Policy {
    Mode mode_;
    std::array<Slots, 3> slots_;
    Slots backing_, owner_{};
    int host_ = 0;
    std::vector<int> cache_;
    int first_;
    using Tick = uint64_t;
    Tick tick_ = 0, serial_ = 0;
    std::array<Tick, experts> last_{}, order_{};
    std::array<unsigned, experts> freq_{};
    std::array<uint8_t, experts> history_{};

    int recent(int e) const {
        auto age = tick_ - last_[e];
        return age >= 8 ? 0 : __builtin_popcount((history_[e] << age) & 255);
    }

public:
    explicit Policy(const Layout& layout, Mode mode = Mode::fixed, int ways = 0)
        : mode_(mode) {
        if (layout.gpu0 < 0 || layout.ids.size() > experts || ways < 0 ||
            layout.gpu1() < ways || (mode == Mode::fixed) != (ways == 0))
            throw std::invalid_argument("invalid tier sizes");
        first_ = layout.gpu1() - ways;
        owner_.fill(ram);
        backing_.fill(-1);
        for (auto& s : slots_) s.fill(-1);
        for (int i = 0; i < int(layout.ids.size()); ++i) {
            int e = layout.ids[i];
            if (e < 0 || e >= experts || owner_[e] != ram)
                throw std::invalid_argument("invalid or duplicate expert");
            int g = i < layout.gpu0 ? 0 : 1;
            owner_[e] = g;
            slots_[g][e] = g ? i - layout.gpu0 : i;
            if (g && slots_[1][e] >= first_) cache_.push_back(e);
        }
        for (int e = 0; e < experts; ++e) {
            if (owner_[e] == ram || slots_[1][e] >= first_)
                backing_[e] = host_++;
            if (owner_[e] == ram) slots_[ram][e] = backing_[e];
        }
    }
    int ram_count() const { return host_; }
    int owner(int e) const { return owner_.at(e); }
    int backing(int e) const { return backing_.at(e); }
    // Pass to hy4::Plan(k, ids, slots(tier)). Valid until finish().
    const int* slots(int tier) const { return slots_.at(tier).data(); }

    // Call once AFTER dispatch/reduction, with distinct IDs in demand order.
    // copy(e, host_slot, gpu1_slot) must complete successfully before returning.
    // Throwing on a failed transfer aborts the session (slot may be damaged).
    template<class Copy>
    int finish(const std::vector<int>& demand, Copy copy) {
        if (mode_ == Mode::fixed) return 0;
        ++tick_;
        if (mode_ == Mode::lfu && tick_ % 32 == 0)
            for (auto& f : freq_) f /= 2;
        int fills = 0;
        auto replace = [&](int e, int& victim) {
            int slot = slots_[1][victim];
            copy(e, backing_[e], slot);
            owner_[victim] = ram;
            slots_[ram][victim] = backing_[victim];
            slots_[1][victim] = -1;
            owner_[e] = 1;
            slots_[1][e] = slot;
            slots_[ram][e] = -1;
            victim = e;
            ++fills;
        };
        auto next = cache_;
        int candidate = -1;
        for (int e : demand) {
            if (backing_.at(e) < 0) continue; // immutable primary
            auto age = tick_ - last_[e];
            history_[e] = age >= 8 ? 1 : (history_[e] << age) | 1;
            last_[e] = tick_;
            order_[e] = ++serial_;
            ++freq_[e];
        }
        for (int e : demand) {
            if (owner_[e] != ram) continue;
            if (mode_ == Mode::probation) {
                if (recent(e) >= 4 && (candidate < 0 || recent(e) > recent(candidate)))
                    candidate = e;
                continue;
            }
            auto score = [&](int id) {
                return std::make_pair(mode_ == Mode::lfu ? freq_[id] : 0u, order_[id]);
            };
            auto victim = std::min_element(next.begin(), next.end(),
                    [&](int a, int b){ return score(a) < score(b); });
            if (score(e) > score(*victim)) *victim = e;
        }
        for (size_t j = 0; j < next.size(); ++j)
            if (next[j] != cache_[j]) replace(next[j], cache_[j]);
        if (candidate >= 0) {
            auto score = [&](int id){ return std::make_pair(recent(id), last_[id]); };
            auto victim = std::min_element(cache_.begin(), cache_.end(),
                    [&](int a, int b){ return score(a) < score(b); });
            if (recent(candidate) > recent(*victim)) replace(candidate, *victim);
        }
        return fills;
    }
};
} // namespace hotset
