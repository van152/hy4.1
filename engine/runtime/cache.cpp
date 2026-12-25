#include "cache.hpp"
#include "../core/hip_util.hpp"

#include <algorithm>
#include <cstdlib>
#include <array>

namespace hy4::runtime {
namespace {
constexpr int swa_slots = window + block, tail_slots = group + block;
constexpr int captures = block + 1;
int capacity(int l, int ctx) { return dsa(l) ? ctx : std::min(ctx, swa_slots); }
int group_capacity(int ctx) { return (ctx + group-1)/group; }
}

CacheBytes cache_bytes(int ctx) {
    if (ctx < 1 || ctx > 1048576) throw std::invalid_argument("max_ctx");
    size_t mla = 0, index = 0, tails = 0;
    for (int l = 0; l < layers; ++l) {
        mla += capacity(l,ctx)*sizeof(BF)*kv_dim;
        if (dsa(l)) {
            index += group_capacity(ctx)*sizeof(BF)*index_dim;
            tails += tail_slots*sizeof(BF)*index_dim;
        }
    }
    return {mla, index, tails, shared_layers.size()*captures*topk*sizeof(int)};
}

Budget RuntimeBudget::loader() const {
    Budget b;
    b.host_limit = 57*GiB;
    b.host_reserve = host_reserve;
    if (draft_scratch < 32*MiB) throw std::invalid_argument("DFly scratch");
    b.gpu_reserve = workspace;
    auto add = [](size_t& n, size_t extra) {
        if (extra > SIZE_MAX-n) throw std::overflow_error("VRAM budget");
        n += extra;
    };
    for (auto& n : b.gpu_reserve) add(n, safety_per_gpu);
    add(b.gpu_reserve[0], draft_scratch);
    add(b.gpu_reserve[0], cache_bytes(max_ctx).total());
    return b;
}

int LayerView::first() const { return groups ? 0 : std::max(0, end-window); }

int LayerView::slot(int pos) const {
    if (pos < first() || pos >= end) throw std::out_of_range("invisible KV");
    return pos % capacity;
}

const BF* LayerView::row(int pos) const { return kv + size_t(slot(pos))*kv_dim; }

const BF* LayerView::token_key(int pos) const {
    if (!recent || pos < std::max(0,end-group) || pos >= end)
        throw std::out_of_range("IndexPool tail");
    return recent + pos%tail_slots*index_dim;
}

int expand(int pos, const int* ranked, int count, int* out) {
    if (pos < 0 || pos >= 1048576 || !out || count < 0 ||
        count > std::min(pos/group, topk/group-1) || (count && !ranked))
        throw std::invalid_argument("IndexPool selection");
    std::array<int,topk/group-1> sorted;
    if (count > 1) {
        std::copy_n(ranked,count,sorted.begin());
        auto last = sorted.begin()+count;
        std::sort(sorted.begin(),last);
        if (std::adjacent_find(sorted.begin(),last) != last)
            throw std::invalid_argument("duplicate IndexPool group");
    }
    int n = 0;
    for (int i = 0; i < count; ++i) {
        if (ranked[i] < 0 || ranked[i] >= pos/group)
            throw std::out_of_range("non-historical group");
        for (int k = 0; k < group; ++k) out[n++] = group*ranked[i]+k;
    }
    for (int j = pos-pos%group; j <= pos; ++j) out[n++] = j;
    std::fill(out+n,out+topk,-1);
    return n;
}

Cache::Cache(int ctx, int device) : max_ctx_(ctx), device_(device) {
    size_t bytes = cache_bytes(ctx).total();
    if (device == host) {
        data_ = std::malloc(bytes);
        if (!data_) throw std::bad_alloc();
    } else {
        if (device != 0 && device != 1) throw std::invalid_argument("cache device");
        DeviceGuard guard;
        HY4_HIP(hipSetDevice(device));
        HY4_HIP(hipMalloc(&data_, bytes));
    }
    auto* p = static_cast<BF*>(data_);
    for (int l = 0; l < layers; ++l) {
        auto& a = layer_[l];
        a.kv = p;
        p += size_t(capacity(l,ctx))*kv_dim;
        if (dsa(l)) {
            a.groups = p;
            p += group_capacity(ctx)*index_dim;
            a.recent = p;
            p += tail_slots*index_dim;
        }
    }
    auto* sel = reinterpret_cast<int*>(p);
    for (int l : shared_layers) {
        layer_[l].selections = sel;
        sel += captures*topk;
    }
}

Cache::~Cache() {
    if (device_ == host) std::free(data_);
    else (void)hipFree(data_);
}

void Cache::begin(const int* ids, int n) {
    if (active() || !ids || n <= 0 || n > block || n > max_ctx_-size_)
        throw std::invalid_argument("invalid KV transaction");
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= vocab) throw std::out_of_range("token");
        tokens_[i] = ids[i];
    }
    n_ = n;
}

bool Cache::pending(const int* ids, int n) const {
    return active() && ids && n == n_ && std::equal(tokens_.begin(),tokens_.begin()+n_,ids);
}

Append Cache::append(int l) {
    auto& a = layer_.at(l);
    if (a.written >= n_) throw std::logic_error("KV transaction full or absent");
    int pos = size_ + a.written++;
    return {pos, a.kv + size_t(pos % capacity(l,max_ctx_))*kv_dim,
            a.recent ? a.recent + pos%tail_slots*index_dim : nullptr,
            a.groups && pos%group == group-1 ? a.groups + pos/group*index_dim : nullptr,
            a.selections ? a.selections + pos%captures*topk : nullptr};
}

LayerView Cache::view(int l, int tentative) const {
    const auto& a = layer_.at(l);
    if (tentative == -1) tentative = a.written;
    if (tentative < 0 || tentative > a.written) throw std::out_of_range("unstaged prefix");
    int end = size_ + tentative;
    return {a.kv, a.groups, a.recent,
            a.selections && end ? a.selections + (end-1)%captures*topk : nullptr,
            capacity(l,max_ctx_), end};
}

void Cache::commit(int rows) {
    if (!active() || rows < 0 || rows > n_) throw std::invalid_argument("KV prefix");
    for (const auto& a : layer_)
        if (a.written < rows) throw std::logic_error("incomplete KV prefix");
    for (int i = 0; i < rows; ++i) history_.push(tokens_[i]);
    size_ += rows;
    for (auto& a : layer_) a.written = 0;
    n_ = 0;
}

void Cache::verify(int accepted) {
    if (accepted < 0 || accepted >= n_) throw std::out_of_range("accepted prefix");
    commit(1+accepted);
}

}  // namespace hy4::runtime
