#include "tier_loader.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <system_error>
#ifndef HY4_ENGRAM_TEST
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace hy4 {

struct EngramReader::Impl {
    struct Source {
        std::shared_ptr<const Shard> file;
        size_t offset;
        std::array<size_t, heads+1> starts;
    };
    struct Request { int fd; size_t offset, slot; };
    struct Slice { size_t op, offset; };

    std::map<int, Source> sources;
    aio_context_t ctx = 0;
    // Each row touches at most two pages; unioning ranges never adds gaps.
    alignas(page) std::byte blocks[max_batch*2*page];
    iocb ops[max_batch]{};
    iocb* list[max_batch];
    Slice slices[max_batch];
    size_t required[max_batch];
    bool ready[max_batch];
    Stats stats{};
    size_t pending = 0;

    explicit Impl(const Catalog& catalog) {
        for (auto& [layer, table] : catalog.tables()) {
            const auto& t = catalog.at(table.name);
            sources.emplace(layer, Source{t.file, t.offset, table.starts});
        }
        if (syscall(SYS_io_setup, max_batch, &ctx) < 0)
            throw std::system_error(errno, std::generic_category(), "io_setup");
    }

    ~Impl() {
        if (ctx) syscall(SYS_io_destroy, ctx);
    }

    Request resolve(Lookup req, size_t slot) const {
        const auto& s = sources.at(req.layer);
        if (req.head >= heads || req.row >= s.starts[req.head+1] - s.starts[req.head])
            throw std::out_of_range("Engram head/row");
        return {s.file->fd(), s.offset + (s.starts[req.head] + req.row)*row_bytes, slot};
    }

    void plan(Request* req, size_t count) {
        std::sort(req, req+count, [](const Request& a, const Request& b) {
            return a.fd == b.fd ? a.offset < b.offset : a.fd < b.fd;
        });
        stats = {count,0,0,0,0};
        std::fill_n(list,count,nullptr);
        for (size_t i = 0; i < count;) {
            const int fd = req[i].fd;
            const size_t first = req[i].offset / page;
            const size_t id = stats.reads++;
            size_t end = first, earliest = count;
            auto& op = ops[id];
            op.aio_data = id;
            op.aio_fildes = fd;
            op.aio_lio_opcode = IOCB_CMD_PREAD;
            op.aio_buf = uintptr_t(blocks + stats.pages*page);
            op.aio_offset = first*page;
            // Sorted starts make the last row's end the EOF watermark.
            do {
                const auto& r = req[i++];
                end = (r.offset + row_bytes + page-1)/page;
                stats.raw_pages += end - r.offset/page;
                slices[r.slot] = {id, stats.pages*page + (r.offset-first*page)};
                earliest = std::min(earliest,r.slot);
            } while (i < count && req[i].fd == fd && req[i].offset/page <= end);
            required[id] = req[i-1].offset + row_bytes - first*page;
            ready[id] = false;
            op.aio_nbytes = (end-first)*page;
            stats.pages += end-first;
            list[earliest] = &op;
        }
        // Preserve layer deadlines even if the last layer has the lowest fd.
        if (std::remove(list,list+count,nullptr) != list+stats.reads)
            throw std::logic_error("Engram extent count");
    }

    void reap(bool wait = true) {
        io_event events[max_batch];
        timespec zero{};
        long n;
        do {
            n = syscall(SYS_io_getevents, ctx, wait ? 1L : 0L, pending, events, wait ? nullptr : &zero);
        } while (n < 0 && errno == EINTR);
        if (n < 0) throw std::system_error(errno, std::generic_category(), "io_getevents");
        if (!n && wait) throw std::runtime_error("no Engram completion");
        for (long e = 0; e < n; ++e) {
            const size_t id = events[e].data;
            const auto got = events[e].res;
            if (got < 0) throw std::system_error(-got, std::generic_category(), "Engram read");
            if (id >= stats.reads || ready[id] || size_t(got) < required[id] || events[e].res2)
                throw std::runtime_error("short or invalid Engram read");
            ready[id] = true;
        }
        pending -= n;
    }

    void issue() {
        size_t sent = 0;
        while (sent < stats.reads) {
            ++stats.submits;
            long n = syscall(SYS_io_submit, ctx, stats.reads-sent, list+sent);
            if (n < 0 && errno == EINTR) continue;
            // Backpressure after partial acceptance: retire at least one
            // request, then retry only the unsubmitted tail.
            if ((!n || (n < 0 && errno == EAGAIN)) && pending) {
                reap();
                continue;
            }
            if (n < 0) throw std::system_error(errno, std::generic_category(), "io_submit");
            if (!n) throw std::runtime_error("no Engram I/O submitted");
            sent += n;
            pending += n;
        }
    }
};

EngramReader::EngramReader(const Catalog& c) : impl_(std::make_unique<Impl>(c)) {}
EngramReader::~EngramReader() = default;

EngramReader::Stats EngramReader::submit(const Lookup* req, size_t count) {
    if (!impl_ || !req || count > max_batch) throw std::invalid_argument("Engram batch");
    Impl::Request resolved[max_batch];
    for (size_t i = 0; i < count; ++i) resolved[i] = impl_->resolve(req[i],i);
    try {
        while (impl_->pending) impl_->reap();
        impl_->plan(resolved,count);
        impl_->issue();
        return impl_->stats;
    } catch (...) {
        impl_.reset(); // io_destroy fences all outstanding writes before freeing blocks.
        throw;
    }
}

size_t EngramReader::poll_pending() {
    if (!impl_) throw std::logic_error("Engram reader unavailable");
    try {
        if (impl_->pending) impl_->reap(false);
        return impl_->pending;
    } catch (...) {
        impl_.reset();
        throw;
    }
}

void EngramReader::collect(size_t first, Row* out, size_t count) {
    if (!impl_ || !out || first > impl_->stats.rows || count > impl_->stats.rows-first)
        throw std::invalid_argument("Engram slice");
    try {
        for (size_t i = 0; i < count; ++i) {
            auto s = impl_->slices[first+i];
            while (!impl_->ready[s.op]) impl_->reap();
            std::memcpy(out[i].data(),impl_->blocks+s.offset,row_bytes);
        }
    } catch (...) {
        impl_.reset();
        throw;
    }
}

void EngramReader::gather(const Lookup* req, Row* out, size_t count) {
    if (!out) throw std::invalid_argument("Engram output");
    submit(req,count);
    collect(0,out,count);
}

}  // namespace hy4
