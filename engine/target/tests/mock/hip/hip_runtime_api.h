#pragma once
// Lazy HIP for the CPU overlap test. A wait drains only the prefix
// snapshotted by the record, not subsequent work on the same queue.
#include <cstring>
#include <deque>
#include <functional>
#include <stdexcept>

namespace mock {
inline int current, pending, waits, joins;
inline void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
struct Queue {
    int device = current;
    int done = 0;
    std::deque<std::function<void()>> work;
    int end() const { return done+int(work.size()); }
    void push(std::function<void()> fn) {
        require(current == device,"wrong device enqueue");
        work.push_back(std::move(fn));
        ++pending;
    }
    void finish(int n) {
        while (done < n) {
            require(!work.empty(),"missing command");
            auto fn = std::move(work.front());
            work.pop_front();
            fn();
            ++done;
            --pending;
        }
    }
};
struct Event {
    int device = current;
    Queue* q = nullptr;
    int ticket = 0;
    void wait() const {
        require(q && q->device == device,"unrecorded event");
        q->finish(ticket);
    }
};
}
using hipStream_t = mock::Queue*;
using hipEvent_t = mock::Event*;
using hipError_t = int;
constexpr int hipSuccess = 0, hipStreamNonBlocking = 1, hipEventDisableTiming = 2;
enum hipMemcpyKind { hipMemcpyDeviceToHost, hipMemcpyHostToDevice };
inline const char* hipGetErrorString(int) { return "mock error"; }
inline int hipGetLastError() { return 0; }
inline int hipSetDevice(int d) { mock::current = d; return 0; }
inline int hipGetDevice(int* d) { *d = mock::current; return 0; }
inline int hipMalloc(void** p, size_t n) { *p = new char[n]; return 0; }
inline int hipFree(void* p) { delete[] static_cast<char*>(p); return 0; }
inline int hipStreamCreateWithFlags(hipStream_t* p,int) { *p = new mock::Queue; return 0; }
inline int hipStreamDestroy(hipStream_t s) { delete s; return 0; }
inline int hipEventCreate(hipEvent_t* e) { *e = new mock::Event; return 0; }
inline int hipEventCreateWithFlags(hipEvent_t* e,int) { return hipEventCreate(e); }
inline int hipEventDestroy(hipEvent_t e) { delete e; return 0; }
inline int hipEventElapsedTime(float* t,hipEvent_t,hipEvent_t) { *t = 0; return 0; }
inline int hipEventRecord(hipEvent_t e,hipStream_t s) {
    if (s->device != mock::current || e->device != s->device) return 1;
    if (e->q && e->ticket > e->q->done) return 1; // event still pending
    e->q = s;
    e->ticket = s->end();
    return 0;
}
inline int hipStreamWaitEvent(hipStream_t s,hipEvent_t e,int) {
    if (s->device != e->device) return 1;
    ++mock::joins;
    s->push([snapshot=*e]{ snapshot.wait(); });
    return 0;
}
inline int hipEventSynchronize(hipEvent_t e) {
    if (e->device != mock::current) return 1;
    ++mock::waits;
    e->wait();
    return 0;
}
inline int hipStreamSynchronize(hipStream_t s) {
    if (s->device != mock::current) return 1;
    s->finish(s->end());
    return 0;
}
inline int hipMemcpy(void* dst,const void* src,size_t n,hipMemcpyKind) {
    std::memcpy(dst,src,n);
    return 0;
}
inline int hipMemcpyAsync(void* dst,const void* src,size_t n,hipMemcpyKind,hipStream_t s) {
    s->push([=]{ std::memcpy(dst,src,n); });
    return 0;
}
