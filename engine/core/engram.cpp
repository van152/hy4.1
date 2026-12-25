#include "tier_loader.hpp"

#include <cerrno>
#include <cstring>
#include <linux/aio_abi.h>
#include <stdexcept>
#include <system_error>
#include <sys/syscall.h>
#include <unistd.h>

namespace hy4 {

struct EngramReader::Impl {
    struct Source {
        std::shared_ptr<const Shard> file;
        size_t offset;
        std::array<size_t, heads+1> starts;
    };
    std::map<int, Source> sources;
    aio_context_t ctx = 0;
    alignas(page) std::byte blocks[max_batch][2*page];
    iocb ops[max_batch]{};
    iocb* list[max_batch];
    size_t skips[max_batch];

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

    void prepare(size_t i, Lookup req) {
        auto& s = sources.at(req.layer);
        if (req.head >= heads || req.row >= s.starts[req.head+1] - s.starts[req.head])
            throw std::out_of_range("Engram head/row");
        size_t off = s.offset + (s.starts[req.head] + req.row)*row_bytes;
        skips[i] = off % page;
        auto& op = ops[i];
        op.aio_data = i;
        op.aio_fildes = s.file->fd();
        op.aio_lio_opcode = IOCB_CMD_PREAD;
        op.aio_buf = uintptr_t(blocks[i]);
        op.aio_offset = off - skips[i];
        op.aio_nbytes = skips[i] + row_bytes <= page ? page : 2*page;
        list[i] = &op;
    }

    void execute(Row* out, size_t count) {
        size_t sent = 0, done = 0;
        io_event events[max_batch];
        while (done != count) {
            if (sent < count) {
                long n = syscall(SYS_io_submit, ctx, count-sent, list+sent);
                if (n < 0 && errno == EINTR) continue;
                if (n < 0 && (errno != EAGAIN || sent == done))
                    throw std::system_error(errno, std::generic_category(), "io_submit");
                if (n > 0) sent += n;
                if (sent == done) throw std::runtime_error("no Engram I/O submitted");
            }
            long n = syscall(SYS_io_getevents, ctx, 1L, sent-done, events, nullptr);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) throw std::system_error(errno, std::generic_category(), "io_getevents");
            for (long e = 0; e < n; ++e) {
                const size_t i = events[e].data;
                const auto got = events[e].res;
                if (got < 0) throw std::system_error(-got, std::generic_category(), "Engram read");
                if (size_t(got) < skips[i]+row_bytes || events[e].res2)
                    throw std::runtime_error("short Engram read");
                std::memcpy(out[i].data(), blocks[i]+skips[i], row_bytes);
            }
            done += n;
        }
    }
};

EngramReader::EngramReader(const Catalog& c) : impl_(std::make_unique<Impl>(c)) {}
EngramReader::~EngramReader() = default;

void EngramReader::gather(const Lookup* req, Row* out, size_t count) {
    if (!impl_ || !req || !out || count > max_batch) throw std::invalid_argument("Engram batch");
    for (size_t i = 0; i < count; ++i) impl_->prepare(i, req[i]);
    try {
        impl_->execute(out, count);
    } catch (...) {
        // Drain any outstanding writes into blocks before they can be reused/freed.
        impl_.reset();
        throw;
    }
}

}  // namespace hy4
