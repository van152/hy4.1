#pragma once
#include "cache.hpp"
#include "../kv.hpp"
#include <functional>
#include <memory>
#include <string>

namespace hy4::runtime {

// Owned by one worker (one model, KV ABI and owner map). No mutable workspace
// or borrowed DFly capture is part of a prefix. The caller replays the final row.
class PrefixTree {
    struct Page;
    struct Edge;
    struct Impl;
    std::unique_ptr<Impl> impl_;

public:
    static constexpr int rows = 64;
    using Sizes = std::array<size_t,2>;
    struct Layout {
        KVFormat format;
        Topology topology;
        Sizes page_bytes() const;
    };
    struct Layer {
        std::byte *kv, *pooled, *keys;
        int capacity, recent;
    };
    struct View {
        std::array<Layer,layers> state{};
        int high_water = 0;  // includes any overwritten, subsequently rejected rows
    };
    struct Copy {
        int device;
        void *dst;
        const void *src;
        size_t bytes;
    };
    // Must retire the complete batch before returning; in particular no DMA
    // can outlive a cancelled turn or access a page returned to the free list.
    using Transfer = std::function<void(const std::vector<Copy>&)>;

    class Turn {
        friend class PrefixTree;
        const Impl* owner_ = nullptr;
        std::string domain_;
        std::vector<int> restored_;
        std::shared_ptr<Edge> pin_;
        std::vector<std::shared_ptr<Page>> pending_;
        int hit_ = 0, saved_ = 0;
        bool full_ = false;
    public:
        Turn() = default;
        Turn(Turn&&) = default;
        Turn& operator=(Turn&&) = default;
        int hit() const { return hit_; }
        int saved() const { return saved_; }
    };

    // Arena sizes are exactly pages * layout.page_bytes() on EACH device.
    // Arenas and the tree must outlive all turns. No device allocation on a miss.
    PrefixTree(Layout, size_t pages, std::array<std::byte*,2> arenas, Transfer);
    ~PrefixTree();
    size_t used_pages() const;
    size_t evictions() const;

    // Empty domain opts out. A match is pinned (including its ancestors)
    // until publish or destruction. History contains only restored IDs;
    // Memory::prefetch hashes its final two with pad at the left boundary.
    Turn restore(const std::string& domain, const std::vector<int>& prompt,
                 const View&, std::vector<int>& history);
    // Stage committed rows before a long ring wraps. Never stage speculative
    // outputs. Destruction, including cancellation, discards the private suffix.
    void stage(Turn&, const View&, const std::vector<int>& history);
    void publish(Turn&&, const std::vector<int>& history);
};

} // namespace hy4::runtime
