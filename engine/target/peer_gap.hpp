#pragma once
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace hy4::target {

// A real submission renews the lease; a marker never does. The VII
// occasionally stalls until a 60 Hz boundary after ~1 ms of inactivity.
// Leave normal bursts alone and cover only short gaps in a live turn.
struct PeerDeadline {
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
    using Us = std::chrono::microseconds;
    Time next{}, until{};

    void submitted(Time now) {
        next = now+Us(850);
        until = now+Us(12000);
    }
    bool active(Time now) const { return now < until; }
    bool due(Time now) {
        if (!active(now) || now < next) return false;
        next = now+Us(650); // never replay missed ticks after a host stall
        return true;
    }
};

// Owned by DecodeScope, not by the server. The worker sleeps on a timer;
// it never polls for the end of an inference or waits for a client ACK.
class PeerGap {
    PeerDeadline timer;
    std::mutex mutex;
    std::condition_variable wake;
    bool stop = false;
    std::exception_ptr failure;
    unsigned posts = 0;
    std::thread worker;

    void shutdown() noexcept {
        if (!worker.joinable()) return;
        { std::lock_guard<std::mutex> lock(mutex); stop = true; }
        wake.notify_one();
        worker.join();
    }

public:
    template<class Init, class Tick>
    PeerGap(Init init, Tick tick) : worker([this,init,tick] {
        try {
            init();
            std::unique_lock<std::mutex> lock(mutex);
            while (!stop) {
                auto now = PeerDeadline::Clock::now();
                if (!timer.active(now)) wake.wait(lock);
                else if (!timer.due(now)) {
                    const auto next = timer.next; // immutable while the lock is released
                    wake.wait_until(lock,next);
                } else if (tick()) ++posts;
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            failure = std::current_exception();
        }
    }) {}
    PeerGap(const PeerGap&) = delete;
    ~PeerGap() { shutdown(); }
    unsigned finish() {
        shutdown();
        // Include failures after the last layer and before the final ACK.
        if (failure) std::rethrow_exception(failure);
        return posts;
    }
    void submitted() {
        std::lock_guard<std::mutex> lock(mutex);
        if (failure) std::rethrow_exception(failure);
        const auto now = PeerDeadline::Clock::now();
        // An already scheduled wake is early enough to see a later deadline.
        if (!timer.active(now)) wake.notify_one();
        timer.submitted(now);
    }
};
} // namespace hy4::target
