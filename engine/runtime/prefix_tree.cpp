#include "prefix_tree.hpp"
#include <algorithm>
#include <map>
#include <stdexcept>

namespace hy4::runtime {
namespace {
constexpr size_t key_bytes = index_dim*sizeof(float);

size_t layer_bytes(KVFormat f, int l) {
    return PrefixTree::rows*kv_stride(layer_format(f,dsa(l)))+
           (dsa(l) ? (PrefixTree::rows+PrefixTree::rows/group)*key_bytes : 0);
}
}

PrefixTree::Sizes PrefixTree::Layout::page_bytes() const {
    Sizes bytes{};
    for (int l = 0; l < layers; ++l)
        bytes[layer_device(topology,l)] += layer_bytes(format,l);
    return bytes;
}

// A radix split shares subranges of one physical page, not copies. The last
// reference (including an unpublished suffix) returns its slot to the arena.
struct PrefixTree::Page {
    std::vector<size_t>& free;
    size_t slot;
    int start, end;
    std::array<int,rows> ids{};
    uint64_t raw = 0;
    Page(std::vector<size_t>& pool, int pos)
        : free(pool), slot(pool.back()), start(pos), end(pos) { free.pop_back(); }
    ~Page() { free.push_back(slot); }
    int token(int p) const { return ids.at(p-start); }
};

struct PrefixTree::Edge {
    using Children = std::map<int,std::shared_ptr<Edge>>;
    std::shared_ptr<Page> page;
    int first, end;
    uint64_t age;
    Children next;
    Edge(std::shared_ptr<Page> p, int i, int j, uint64_t now)
        : page(std::move(p)), first(i), end(j), age(now) {}
};

struct PrefixTree::Impl {
    Layout layout;
    size_t capacity;
    std::array<std::byte*,2> arena;
    Transfer transfer;
    std::vector<size_t> free;
    std::map<std::string,Edge::Children> roots;
    size_t evicted = 0;
    uint64_t clock = 0;

    Impl(Layout l, size_t n, std::array<std::byte*,2> a, Transfer t)
        : layout(l), capacity(n), arena(a), transfer(std::move(t)) {
        auto bytes = l.page_bytes();
        for (int d : {0,1})
            if (n && bytes[d] && (!a[d] || n > SIZE_MAX/bytes[d]))
                throw std::invalid_argument("prefix arena");
        free.reserve(n);
        for (size_t i = n; i; --i) free.push_back(i-1);
    }

    // Return the exact token path. The restartable prefix can be shorter
    // (missing raw carry, or a required final replay), but a replay need
    // not consume a new page or displace a different session.
    using Path = std::vector<std::shared_ptr<Edge>>;
    int match(const std::string& domain, const std::vector<int>& ids, int limit, Path& path) {
        auto root = roots.find(domain);
        if (root == roots.end()) return 0;
        auto children = &root->second;
        int i = 0;
        while (i < limit) {
            auto it = children->find(ids[i]);
            if (it == children->end()) break;
            auto& e = *it->second;
            path.push_back(it->second);
            while (i < e.end && i < limit && e.page->token(i) == ids[i]) ++i;
            if (i != e.end) break;
            children = &e.next;
        }
        return i;
    }

    bool room() {
        // Only leaves can be dropped. Pinning the matching edge therefore
        // also pins the entire path. A split page may need several removals.
        while (free.empty()) {
            Edge::Children* parent = nullptr;
            int key = 0;
            uint64_t oldest = UINT64_MAX;
            auto scan = [&](auto&& self, Edge::Children& children) -> void {
                for (auto& [id,e] : children) {
                    if (!e->next.empty()) self(self,e->next);
                    else if (e.use_count() == 1 && e->age < oldest) {
                        parent = &children;
                        key = id;
                        oldest = e->age;
                    }
                }
            };
            for (auto& root : roots) scan(scan,root.second);
            if (!parent) return false;
            parent->erase(key);
            ++evicted;
            for (auto it = roots.begin(); it != roots.end();)
                if (it->second.empty()) it = roots.erase(it);
                else ++it;
        }
        return true;
    }

    // [lo,hi) refers to absolute positions, even for a split in the middle
    // of a group. The fourth token owns the sealed key. Raw projections are
    // needed only for the final unsealed carry on restore.
    void move(std::vector<Copy>& ops, const View& view, Page& page,
              int lo, int hi, int end, bool save) const {
        auto offsets = layout.page_bytes();
        for (auto& n : offsets) n *= page.slot;
        for (int l = 0; l < layers; ++l) {
            auto& a = view.state[l];
            // Per-edge spans alone cannot detect a linear DSA cache being
            // wrapped by a longer prefix. Raw availability is common to all
            // indexers; a SWA ring must also have space for a whole rollback.
            if (dsa(l) ? (end > a.capacity || a.recent != view.state[0].recent ||
                          a.recent < std::min(end,group+block))
                       : (end > a.capacity && a.capacity < window+block))
                throw std::logic_error("prefix context geometry");
            int d = layer_device(layout.topology,l);
            auto base = arena[d]+offsets[d];
            offsets[d] += layer_bytes(layout.format,l);
            auto span = [&](std::byte* ring, int count, int start, int stop,
                            std::byte* dst, int origin, size_t stride) {
                if (start >= stop) return;
                if (!ring || count <= 0 || stop-start > count)
                    throw std::logic_error("invalid prefix view");
                while (start < stop) {
                    int slot = start%count, m = std::min(stop-start,count-slot);
                    auto live = ring+slot*stride, stored = dst+(start-origin)*stride;
                    ops.push_back({d, save ? stored : live, save ? live : stored, m*stride});
                    start += m;
                }
            };
            size_t stride = kv_stride(layer_format(layout.format,dsa(l)));
            int first = save || dsa(l) ? lo : std::max(lo,end-window);
            if (save && first < view.high_water-a.capacity)
                throw std::logic_error("prefix KV overwritten");
            span(a.kv,a.capacity,first,hi,base,page.start,stride);
            if (!dsa(l)) continue;
            base += rows*stride;
            span(a.pooled,(a.capacity+group-1)/group,lo/group,hi/group,
                 base,page.start/group,key_bytes);
            base += (rows/group)*key_bytes;
            first = std::max(lo,save ? view.high_water-a.recent : end-end%group);
            span(a.keys,a.recent,first,hi,base,page.start,key_bytes);
            if (save && !l)
                for (int i = first; i < hi; ++i) page.raw |= uint64_t(1)<<(i-page.start);
        }
    }
};

PrefixTree::PrefixTree(Layout l, size_t n, std::array<std::byte*,2> a, Transfer t)
    : impl_(std::make_unique<Impl>(l,n,a,std::move(t))) {}
PrefixTree::~PrefixTree() = default;
size_t PrefixTree::used_pages() const { return impl_->capacity-impl_->free.size(); }
size_t PrefixTree::evictions() const { return impl_->evicted; }

PrefixTree::Turn PrefixTree::restore(const std::string& domain, const std::vector<int>& prompt,
                                     const View& view, std::vector<int>& history) {
    if (prompt.empty() || !history.empty()) throw std::invalid_argument("prefix restore");
    auto& t = *impl_;
    Turn turn;
    if (!t.capacity || domain.empty()) return turn;
    turn.owner_ = &t;
    turn.domain_ = domain;
    Impl::Path path;
    int valid = t.match(domain,prompt,int(prompt.size())-1,path);
    // Only the current group needs raw keys. Replay from the previous
    // seal if a bulk prefill had already overwritten any required carry.
    const int sealed = valid-valid%group;
    for (auto it = path.rbegin(); it != path.rend() && (*it)->end > sealed; ++it) {
        auto& e = **it;
        for (int i = std::max(sealed,e.first); i < std::min(valid,e.end); ++i)
            if (!(e.page->raw & (uint64_t(1)<<(i-e.page->start)))) valid = sealed;
    }
    std::vector<Copy> ops;
    for (auto& e : path) {
        if (e->first >= valid) break;
        t.move(ops,view,*e->page,e->first,std::min(valid,e->end),valid,false);
        turn.pin_ = e;
        e->age = ++t.clock;
    }
    if (!ops.empty()) t.transfer(ops);
    history.assign(prompt.begin(),prompt.begin()+valid);
    turn.restored_ = history;
    turn.hit_ = turn.saved_ = valid;
    return turn;
}

void PrefixTree::stage(Turn& turn, const View& view, const std::vector<int>& history) try {
    if (turn.domain_.empty() || turn.full_) return;
    int n = int(history.size());
    if (turn.owner_ != impl_.get() || n < turn.saved_ || n > view.high_water ||
        view.high_water-n > block)
        throw std::logic_error("stale prefix transaction");
    auto& t = *impl_;
    if (turn.pending_.empty() && turn.saved_ < n) {
        if (!std::equal(turn.restored_.begin(),turn.restored_.end(),history.begin()))
            throw std::logic_error("prefix changed after restore");
        Impl::Path path;
        int known = t.match(turn.domain_,history,n,path);
        if (known < turn.saved_) throw std::logic_error("lost pinned path");
        if (known > turn.saved_) {
            for (auto& edge : path) edge->age = ++t.clock;
            turn.pin_ = path.back();
            turn.restored_.assign(history.begin(),history.begin()+known);
            turn.saved_ = known;
        }
    }
    std::vector<Copy> ops;
    while (turn.saved_ < n) {
        int i = turn.saved_;
        if (turn.pending_.empty() || i == turn.pending_.back()->start+rows) {
            if (!t.room()) { turn.full_ = true; break; }
            turn.pending_.push_back(std::make_shared<Page>(t.free,i));
        }
        auto& page = *turn.pending_.back();
        page.end = std::min(n,page.start+rows);
        std::copy(history.begin()+i,history.begin()+page.end,page.ids.begin()+(i-page.start));
        t.move(ops,view,page,i,page.end,n,true);
        turn.saved_ = page.end;
    }
    if (!ops.empty()) t.transfer(ops);
} catch (...) {
    // saved_ advances while recording copies. Never let a caller retry
    // publication with a cursor beyond the last retired transfer.
    turn = Turn{};
    throw;
}

void PrefixTree::publish(Turn&& turn, const std::vector<int>& history) {
    auto& t = *impl_;
    // A rewind followed by an equal-length replacement is not detectable
    // from the cursor. Validate every staged ID before changing any edge.
    if ((!turn.domain_.empty() && turn.owner_ != &t) || turn.saved_ > int(history.size()) ||
        !std::equal(turn.restored_.begin(),turn.restored_.end(),history.begin()))
        throw std::logic_error("prefix rewind");
    for (const auto& page : turn.pending_)
        if (!std::equal(page->ids.begin(),page->ids.begin()+(page->end-page->start),
                        history.begin()+page->start))
            throw std::logic_error("prefix changed after staging");
    // A sibling may have finished while this turn was running. Rebase on
    // that committed path and share the intersection, including partial pages.
    if (!turn.pending_.empty()) {
        auto children = &t.roots[turn.domain_];
        int i = 0;
        size_t index = 0;
        while (i < turn.saved_) {
            auto& e = (*children)[history[i]];
            if (!e) {
                while (turn.pending_.at(index)->end <= i) ++index;
                auto& page = turn.pending_[index];
                if (i < page->start) throw std::logic_error("lost pinned path");
                e = std::make_shared<Edge>(page,i,page->end,++t.clock);
                i = page->end;
            } else {
                while (i < turn.saved_ && i < e->end && e->page->token(i) == history[i]) ++i;
                if (i < e->end && i < turn.saved_) {
                    auto parent = std::make_shared<Edge>(e->page,e->first,i,++t.clock);
                    e->first = i;
                    parent->next.emplace(e->page->token(i),e);
                    e = std::move(parent);
                }
                e->age = ++t.clock;
            }
            children = &e->next;
        }
    }
    turn = Turn{};
}

} // namespace hy4::runtime
