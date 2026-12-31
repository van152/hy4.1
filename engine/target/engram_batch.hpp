#pragma once
#include "engram_carry.hpp"
#include "../runtime/engram_io.hpp"
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace hy4::target {

// A request owns the producer. Memory::prefetch consumes the previous
// future before it starts a new round. No spinning or detachment on EOF.
class EngramLane {
    std::mutex mutex;
    std::condition_variable wake;
    std::packaged_task<void()> next;
    bool stopping = false;
    std::thread worker;

    void run() {
        for (;;) {
            std::packaged_task<void()> task;
            {
                std::unique_lock lock(mutex);
                wake.wait(lock,[&] { return stopping || next.valid(); });
                if (!next.valid()) return;
                task = std::move(next);
            }
            task(); // exceptions propagate via the future
        }
    }
public:
    EngramLane() : worker([this] { run(); }) {}
    EngramLane(const EngramLane&) = delete;
    ~EngramLane() {
        { std::lock_guard lock(mutex); stopping = true; }
        wake.notify_one();
        worker.join();
    }
    template<class F> std::future<void> submit(F&& work) {
        std::packaged_task<void()> task(std::forward<F>(work));
        auto ready = task.get_future();
        {
            std::lock_guard lock(mutex);
            if (next.valid()) throw std::logic_error("overlapping Engram submissions");
            next = std::move(task);
        }
        wake.notify_one();
        return ready;
    }
};

// Every stripe has its own reader and a disjoint subrange of the ordered
// output rows. Join even on a failed submit or read: the functors borrow
// caller-owned storage. The main producer handles the first stripe.
constexpr size_t io_stripes = 4;
template<class Launch, class Read>
void gather_stripes(size_t count, Launch launch, Read read) {
    struct Pending {
        std::array<std::future<void>,io_stripes-1> tasks;
        ~Pending() { for (auto& f : tasks) if (f.valid()) f.wait(); }
    } pending;
    for (size_t j = 1; j < io_stripes; ++j)
        pending.tasks[j-1] = launch(j-1,[&,j] {
            read(j,count*j/io_stripes,count*(j+1)/io_stripes);
        });
    read(0,0,count/io_stripes);
    for (auto& f : pending.tasks) f.get();
}

// Allocate threads on the first eligible request operation, not on model
// load. Destroy the lead first: it can still be retiring helper futures.
struct EngramBatch {
    size_t prompt_size = 0;
    std::array<EngramCarry,runtime::engram_layers.size()> carry;
    size_t gathered = 0, reused = 0; // sequential prefill producer only
    double wait_us = 0; // foreground acquisition, not total I/O duration
    std::atomic<unsigned> bulk{0}, short_rows{0};
    std::array<EngramLane,io_stripes-1> helpers;
    EngramLane lead;

    template<class F> void gather(size_t count, F read) {
        gather_stripes(count,[&](size_t i, auto work) {
            return helpers[i].submit(std::move(work));
        },std::move(read));
    }
};

// Avoid multiplying queues for a few scattered misses. Full-prompt
// overlap is already sufficient for every site after layer one.
inline bool split_site(int layer, size_t misses, bool bulk) {
    return layer == 1 && misses >= (bulk ? 1024u : 36u);
}

} // namespace hy4::target
