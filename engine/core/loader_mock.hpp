#pragma once
// Standalone CPU tests only. Events defer copies until synchronized.
#define HY4_LOADER_TEST
#include "tier_loader.hpp"
#include "mixedbit_cache.hpp"
#include "cpu_affinity.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <set>
#include <thread>

namespace hy4 {
namespace mock {
using namespace std::chrono_literals;
constexpr size_t layers = 4, stride = 9001, scales = 73, hot = 8193;
constexpr size_t column = layers*(stride+scales);
std::array<size_t,2> capacity{hot+100*column,128*column};
enum Fault { ok, short_read, enqueue, record, event, pressure, pin, vram };
Fault fault;
thread_local int device = 0;
std::atomic<int> live{}, allocated{}, dma{}, drained{}, issued{}, streams{}, reads{}, checks{};
std::atomic<int> writes{}, copies{}, syncs{};
int fail_write = 0, fail_sync = 0;
std::atomic<size_t> ram{64*GiB};
#ifdef HY4_TEST_MIXEDBIT
std::map<size_t,std::unique_ptr<mixedbit::Buffer>> records;
std::map<size_t,std::vector<std::byte>> teacher;
std::atomic<size_t> raw_bytes{}, panel_reads{};
bool encoding = false;
#endif
std::mutex mutex;
std::set<size_t> seen;
std::set<std::thread::id> readers, owners;
std::byte pattern(size_t offset) { return std::byte((offset*97 ^ (offset>>7) ^ (offset>>16) ^ (offset>>24)) & 255); }
void check(bool ok, const char* text) {
    if (!ok) throw std::runtime_error(text);
}
void clean() {
    check(!dma && !live && !streams,"leaked DMA or allocation");
    seen.clear();
    readers.clear();
    owners.clear();
    fault = ok;
    reads = checks = issued = drained = allocated = 0;
    ram = 64*GiB;
}
void* allocate(size_t n) {
    ++live;
    ++allocated;
    return new std::byte[n];
}
int release(void* p) {
    if (dma) std::abort();
    --live;
    delete[] static_cast<std::byte*>(p);
    return 0;
}
void copy(void* dst, const void* src, size_t n) {
#ifdef HY4_TEST_MIXEDBIT
    // Avoid committing the 1.87 GB fixture's mock GPU interiors. The
    // isolated hot endpoint experts each fit in one smaller job per tensor.
    if (!records.empty() && n==4*MiB) return;
#endif
    std::memcpy(dst,src,n);
}
struct Copy { void* dst; const void* src; size_t n; };
struct Stream {
    int device;
    std::deque<Copy> copies;
    size_t done = 0;
    void flush(size_t end) {
        while (done < end) {
            auto c = copies.front();
            copies.pop_front();
            copy(c.dst,c.src,c.n);
            --dma;
            ++done;
        }
    }
};
struct Event { Stream* stream = nullptr; size_t end = 0; };
} // namespace mock

// Minimal stand-ins for the Linux+HIP boundary.
constexpr int PROT_READ=0, PROT_WRITE=0, MAP_PRIVATE=0, MAP_ANONYMOUS=0, MADV_HUGEPAGE=0, MADV_NOHUGEPAGE=1;
constexpr void* MAP_FAILED = nullptr;
void* mmap(void*,size_t n,int,int,int,int) { return mock::allocate(n); }
int madvise(void*,size_t,int) { return 0; }
int munmap(void* p,size_t) { return mock::release(p); }
constexpr int hipSuccess=0, hipHostMallocPortable=1, hipMemcpyHostToDevice=2, hipMemcpyDeviceToHost=3,
              hipStreamNonBlocking=4, hipEventDisableTiming=8, hipEventBlockingSync=16;
using hipStream_t = mock::Stream*;
using hipEvent_t = mock::Event*;
#define HY4_HIP(expr) ::hy4::mock::check((expr)==hipSuccess,#expr)
int hipGetDevice(int* d) { *d = mock::device; return 0; }
int hipSetDevice(int d) { mock::device = d; return 0; }
struct DeviceGuard {
    int saved = mock::device;
    ~DeviceGuard() { mock::device = saved; }
};
int hipMalloc(void** p,size_t n) { *p = mock::allocate(n); return 0; }
int hipFree(void* p) { return mock::release(p); }
int hipHostMalloc(void** p,size_t n,int) {
    if (mock::fault==mock::pin) return 1;
    return hipMalloc(p,n);
}
int hipHostFree(void* p) { return hipFree(p); }
int hipDeviceSynchronize() { return ++mock::syncs == mock::fail_sync; }
int hipMemcpy(void* dst,const void* src,size_t n,int kind) {
    ++mock::copies;
    bool fail = kind == hipMemcpyHostToDevice && ++mock::writes == mock::fail_write;
    mock::copy(dst,src,fail ? n/2 : n);
    return fail;
}
int hipStreamCreateWithFlags(hipStream_t* s,int) {
    *s = new mock::Stream{mock::device,{}};
    ++mock::streams;
    return 0;
}
int hipMemcpyAsync(void* dst,const void* src,size_t n,int,hipStream_t stream) {
    using namespace mock;
    std::lock_guard<std::mutex> lock(mutex);
    owners.insert(std::this_thread::get_id());
    check(stream->device==device,"wrong GPU owner");
    if (fault==enqueue && device==1 && !stream->copies.empty()) return 1;
    stream->copies.push_back({dst,src,n});
    ++issued;
    ++dma;
    return 0;
}
int hipEventCreateWithFlags(hipEvent_t* e,int) { *e = new mock::Event; return 0; }
int hipEventRecord(hipEvent_t e,hipStream_t s) {
    if (mock::fault==mock::record && mock::device==1) return 1;
    *e = {s,s->done+s->copies.size()};
    return 0;
}
int hipEventSynchronize(hipEvent_t e) {
    using namespace mock;
    if (fault==event && device==0) return 1;
    if (device==1) std::this_thread::sleep_for(1ms);
    e->stream->flush(e->end);
    return 0;
}
int hipStreamSynchronize(hipStream_t s) {
    mock::drained += int(s->copies.size());
    s->flush(s->done+s->copies.size());
    return 0;
}
int hipEventDestroy(hipEvent_t e) { delete e; return 0; }
int hipStreamDestroy(hipStream_t s) { delete s; --mock::streams; return 0; }

struct GpuInfo { std::string name; size_t total, used, hip_free; };
GpuInfo gpu_info(int d) {
    size_t n = mock::fault==mock::vram ? 0 : mock::capacity[d];
    return {"mock",n,0,n};
}
size_t available_ram() {
    if (++mock::checks >= 4 && mock::fault==mock::pressure) return 0;
    return mock::ram;
}

Shard::Shard(std::string p) : path(std::move(p)), fd_(-1),
    size_(path=="cache" ? mixedbit::file_bytes : 128*GiB) {}
Shard::~Shard() = default;
std::array<uint64_t,4> Shard::identity() const { return {1,2,size_,3}; }
const std::byte* Shard::read(size_t off,size_t n,void* buf,size_t cap) const {
    using namespace mock;
    {
        std::lock_guard<std::mutex> lock(mutex);
        check(seen.insert(off).second,"duplicate read");
        readers.insert(std::this_thread::get_id());
    }
    check(!(affinity::effective() & ~affinity::healthy),"unsafe reader");
    check(uintptr_t(buf)%page==0 && n+off%page<=cap && n<=4*MiB,"DIO range");
    if (++reads==3 && fault==short_read) throw std::runtime_error("short read");
    auto p = static_cast<std::byte*>(buf)+off%page;
#ifdef HY4_TEST_MIXEDBIT
    if (path=="cache") {
        check(n==mixedbit::stride && off%n==0,"cache DIO");
        ++panel_reads;
        std::memcpy(p,records.at(off/n)->data,n);
        return p;
    }
    if (path=="raw") {
        raw_bytes += n;
        if (n==4*MiB) return p; // see mock::copy
        if (encoding && !teacher.empty()) {
            const auto& source = teacher.at(off);
            check(n==source.size(),"teacher span");
            std::memcpy(p,source.data(),n);
            return p;
        }
        if (encoding && (n==sizeof(Expert::gu_scale) || n==sizeof(Expert::down_scale))) {
            for (size_t i = 0; i < n; i += 2) {
                p[i] = std::byte{0};
                p[i+1] = std::byte{0x3c};
            }
            return p;
        }
    }
#endif
    for (size_t i = 0; i < n; ++i) p[i] = pattern(off+i);
    return p;
}

} // namespace hy4
