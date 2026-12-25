#include "engram.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <future>
#include <mutex>
#include <thread>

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

struct Worker {
    EngramReader reader;
    std::array<Lookup,block*heads> requests;
    Rows result{};
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false, pending = false;
    Engram::Prepare prepare;
    std::promise<void> completion;
    std::shared_future<void> ready;
    std::thread thread;

    explicit Worker(const Catalog& c) : reader(c), thread([this]{ run(); }) {}
    ~Worker() {
        {
            std::lock_guard<std::mutex> guard(mu);
            stop = true;
        }
        cv.notify_one();
        thread.join();
    }

    void submit(const Engram::Prepare& process) {
        {
            std::lock_guard<std::mutex> guard(mu);
            prepare = process;
            completion = {};
            ready = completion.get_future().share();
            pending = true;
        }
        cv.notify_one();
    }

    void run() {
        for (;;) {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock,[&]{ return pending || stop; });
            if (stop) return;
            pending = false;
            auto signal = std::move(completion);
            lock.unlock();
            try {
                for (int i = 0; i < result.n;) {
                    if (!(result.live & (1u<<i))) { ++i; continue; }
                    int first = i++;
                    while (i < result.n && (result.live & (1u<<i)) &&
                           (i-first)*heads < EngramReader::max_batch) ++i;
                    reader.gather(requests.data()+first*heads,result.data.data()+first*heads,
                                  (i-first)*heads);
                }
                if (prepare) prepare(result);
                signal.set_value();
            } catch (...) { signal.set_exception(std::current_exception()); }
        }
    }
};

}  // namespace

struct Engram::Impl {
    std::array<std::unique_ptr<Worker>,4> workers;
    std::array<Table,4> tables;
    std::array<int,120818> map;
    uint64_t compress(int id) const {
        if (id < 0 || id >= vocab) throw std::out_of_range("token id");
        return map[size_t(id) < map.size() ? id : pad];
    }
};

Engram::Engram(const Catalog& c) : impl_(std::make_unique<Impl>()) {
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
        impl_->workers[i] = std::make_unique<Worker>(c);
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

void Engram::prefetch(History history, const int* ids, int n, Prepare prepare) {
    if (!ids || n < 1 || n > block) throw std::invalid_argument("Engram batch");
    for (int i = 0; i < n; ++i) impl_->compress(ids[i]);
    for (int l : engram_layers) {
        auto& w = *impl_->workers[index_of(l)];
        if (w.ready.valid()) w.ready.get();
        auto h = history;
        w.result = {l,n,0,{}};
        for (int j = 0; j < n; ++j) {
            int t = ids[j];
            if (t != pad && t != 120120 && t != 120124) {
                auto req = hash(l,t,h);
                std::copy(req.begin(),req.end(),w.requests.begin()+j*heads);
                w.result.live |= 1u<<j;
            }
            h.push(t);
        }
        w.submit(prepare);
    }
}

const Rows& Engram::rows(int layer) {
    auto& w = *impl_->workers[index_of(layer)];
    if (!w.ready.valid()) throw std::logic_error("prefetch first");
    w.ready.get();
    return w.result;
}

}  // namespace hy4::runtime
