// make check-engram (portable) or make check-engram-real MODEL=/... (Linux).
#include "../runtime/engram_io.hpp"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <deque>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>

namespace {
void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
template<class F> void rejects(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("expected rejection");
}
}

#ifndef HY4_REAL_AIO
// Replace only the syscalls and checkpoint storage. No writes to a destination
// until its completion is dequeued. Multiple rows can share an in-flight page.
#define HY4_ENGRAM_TEST
namespace hy4 {
using aio_context_t = uint64_t;
enum { SYS_io_setup, SYS_io_destroy, SYS_io_submit, SYS_io_getevents, IOCB_CMD_PREAD };
struct iocb {
    size_t aio_data, aio_buf, aio_offset, aio_nbytes;
    int aio_fildes, aio_lio_opcode;
};
struct io_event { size_t data; int64_t res, res2; };

namespace fake {
std::deque<iocb> pending;
enum Fault { none, partial, short_read, failed_read, failed_submit, failed_wait };
Fault fault;
int submits, waits, drained;
size_t available;
size_t eof[32]{};

std::byte pattern(int fd, size_t at) {
    return std::byte((fd*37 ^ at ^ (at>>8) ^ (at>>16) ^ (at>>24) ^ (at>>32)) & 255);
}
long submit(size_t n, iocb** list) {
    ++submits;
    if (fault == partial && submits == 1) { errno = EINTR; return -1; }
    if (fault == partial && submits == 3) { errno = EAGAIN; return -1; }
    if (fault == failed_submit && submits == 2) { errno = EIO; return -1; }
    if ((fault == partial && submits == 2) || fault == failed_submit) n = 1;
    for (size_t i = 0; i < n; ++i) {
        auto r = *list[i];
        check(r.aio_lio_opcode == IOCB_CMD_PREAD && r.aio_nbytes && !(r.aio_buf%page)
              && !(r.aio_offset%page) && !(r.aio_nbytes%page),"DIO geometry");
        pending.push_back(r);
    }
    return long(n);
}
long complete(size_t n, io_event* out) {
    ++waits;
    check(n == pending.size() && n,"outstanding depth");
    if (fault == partial && waits == 1) { errno = EINTR; return -1; }
    if (fault == failed_wait) { errno = EIO; return -1; }
    // Complete out of order, one event at a time.
    auto r = pending.back();
    pending.pop_back();
    size_t got = std::min(r.aio_nbytes,eof[r.aio_fildes]-r.aio_offset);
    auto dst = reinterpret_cast<std::byte*>(r.aio_buf);
    for (size_t j = 0; j < got; ++j) dst[j] = pattern(r.aio_fildes,r.aio_offset+j);
    *out = {r.aio_data, fault == short_read ? 1 : fault == failed_read ? -EIO : int64_t(got),0};
    return 1;
}
} // namespace fake

long syscall(int, size_t n, aio_context_t* ctx) {
    check(n == 512 && fake::pending.empty(),"setup");
    *ctx = 1;
    fake::submits = fake::waits = 0;
    return 0;
}
long syscall(int, aio_context_t) {
    fake::drained += int(fake::pending.size());
    fake::pending.clear();
    return 0;
}
long syscall(int, aio_context_t, size_t n, iocb** list) { return fake::submit(n,list); }
long syscall(int, aio_context_t, long minimum, size_t n, io_event* out, timespec* timeout) {
    if (minimum) {
        check(minimum == 1 && !timeout,"blocking collect");
        return fake::complete(n,out);
    }
    check(timeout && !timeout->tv_sec && !timeout->tv_nsec,"nonblocking poll");
    size_t count = std::min(n,fake::available);
    for (size_t i = 0; i < count; ++i) fake::complete(n-i,out+i);
    fake::available -= count;
    return long(count);
}

Shard::Shard(std::string p) : path(p), fd_(std::stoi(p)), size_(fake::eof[fd_]) {}
Shard::~Shard() = default;
const std::byte* Shard::read(size_t off, size_t n, void* buf, size_t cap) const {
    auto p = static_cast<std::byte*>(buf)+off%page;
    check(off%page+n <= cap,"reference size");
    if (n == 120818*4) {
        // Prompt fixture below is already compressed; bypass vocabulary remapping.
        auto map = reinterpret_cast<int*>(p);
        for (int i = 0; i < 120818; ++i) map[i] = i%92620;
        map[runtime::pad] = 91804;
        map[120000] = 91802;
    } else {
        check(off+n <= size_,"reference EOF");
        for (size_t j = 0; j < n; ++j) p[j] = fake::pattern(fd_,off+j);
    }
    return p;
}

Catalog::Catalog(const std::string&) {
    // text_config.engram_layer_head_vocab_sizes, checkpoint 511b3709.
    constexpr size_t moduli[][heads] = {
        {10312007,10312021,10312039,10312069,10312091,10312121,10312123,10312147,
         10312177,10312187,10312207,10312213,10312229,10312241,10312249,10312259},
        {10312277,10312283,10312301,10312343,10312373,10312397,10312409,10312453,
         10312457,10312483,10312507,10312513,10312531,10312543,10312567,10312571},
        {10312613,10312619,10312633,10312657,10312681,10312699,10312723,10312747,
         10312759,10312789,10312811,10312823,10312867,10312873,10312889,10312903},
        {10312909,10312919,10312927,10312957,10312979,10313011,10313021,10313057,
         10313063,10313117,10313123,10313129,10313161,10313179,10313189,10313201}
    };
    for (int i = 0; i < 4; ++i) {
        int l = runtime::engram_layers[i], fd = 9-i;
        auto& table = tables_[l];
        table.name = std::to_string(l);
        for (size_t j = 0; j < heads; ++j)
            table.starts[j+1] = table.starts[j]+moduli[i][j];
        auto& t = tensors_[table.name];
        t.offset = 152;
        t.bytes = table.starts.back()*row_bytes;
        fake::eof[fd] = t.offset+t.bytes;
        t.file = std::make_shared<Shard>(std::to_string(fd));
        auto& m = tensors_["model.layers."+table.name+".engram_layer.lookup_table"];
        m.file = t.file;
        m.dtype = DType::I32;
        m.bytes = 120818*4;
    }
}
} // namespace hy4
#include "engram.cpp"
#endif

namespace {
using namespace hy4;
using namespace hy4::runtime;
using Stats = EngramReader::Stats;

// Independent page-set oracle and an uncoalesced read per original row.
struct Reference {
    const Catalog& c;
    std::set<std::pair<int,size_t>> pages;
    size_t raw = 0, rows = 0;
    explicit Reference(const Catalog& c) : c(c) {}
    void compare(Lookup q, const Row& row) {
        auto& table = c.tables().at(q.layer);
        auto& t = c.at(table.name);
        size_t off = t.offset + (table.starts[q.head]+q.row)*row_bytes;
        for (size_t i = off/page; i <= (off+row_bytes-1)/page; ++i) {
            ++raw;
            pages.emplace(t.file->fd(),i);
        }
        ++rows;
        alignas(page) std::byte tmp[2*page];
        auto p = t.file->read(off,row_bytes,tmp,sizeof tmp);
        check(!std::memcmp(p,row.data(),row_bytes),"row bytes");
    }
    void verify(Stats s) const {
        size_t runs = 0;
        for (auto [fd,index] : pages) runs += !index || !pages.count({fd,index-1});
        check(s.rows == rows && s.raw_pages == raw && s.pages == pages.size() && s.reads == runs,
              "page union");
        check(s.submits == (rows != 0),"expected one combined submit");
    }
};

void report(const char* name, Stats s) {
    std::cout << name << " rows=" << s.rows << " raw_pages=" << s.raw_pages
              << " pages=" << s.pages << " reads=" << s.reads << " submits=" << s.submits
              << " saved=" << 100.*(s.raw_pages-s.pages)/s.raw_pages << "%\n";
}

void ranges(const Catalog& c) {
    EngramReader reader(c);
    std::array<Row,512> rows;
    auto test = [&](const std::vector<Lookup>& q) {
        auto s = reader.submit(q.data(),q.size());
        reader.collect(0,rows.data(),q.size());
        Reference ref(c);
        for (size_t i = 0; i < q.size(); ++i) ref.compare(q[i],rows[i]);
        ref.verify(s);
        return s;
    };
    std::vector<Lookup> seq;
    for (size_t j = 0; j < 64; ++j) seq.push_back({1,0,j});
    std::reverse(seq.begin(),seq.end());
    auto s = test(seq);
    check(s.raw_pages == 67 && s.pages == 4 && s.reads == 1,"cross-page cycle");
    report("reversed",s);
    check(test({{1,0,20},{1,0,20},{1,0,21}}).pages == 2,"shared second page");
    check(test({{1,0,20}}).reads == 1,"isolated 8 KiB");
    check(test({{1,0,0},{11,0,0},{21,0,0},{31,0,0}}).reads == 4,"distinct fds");
    auto starts = c.tables().at(31).starts;
    test({{31,15,starts[16]-starts[15]-1}});
    seq.clear();
    for (size_t i = 0; i < 512; ++i) seq.push_back({1,0,i*64+20});
    s = test(seq);
    check(s.pages == 1024 && s.reads == 512,"worst-case capacity");
    report("all-crossing",s);
    std::mt19937 rng(19);
    for (auto& r : seq) {
        r.layer = engram_layers[rng()%4];
        r.head = rng()%heads;
        r.row = rng()%10000000;
    }
    report("uniform",test(seq));
    rejects([&]{ reader.submit(seq.data(),513); });
    rejects([&]{ reader.collect(511,rows.data(),2); });
    for (auto q : {Lookup{1,16,0},Lookup{31,15,starts[16]-starts[15]},Lookup{0,0,0}})
        rejects([&]{ reader.gather(&q,rows.data(),1); });
    reader.gather(seq.data(),rows.data(),512);
    Reference ref(c);
    for (size_t i = 0; i < seq.size(); ++i) ref.compare(seq[i],rows[i]);
}

Stats round(const Catalog& c, Engram& e, History h, const int* ids, int n) {
    auto s = e.prefetch(h,ids,n);
    Reference ref(c);
    for (int l : {31,1,21,11}) {
        auto& a = e.rows(l);
        check(a.layer == l && a.n == n && &a == &e.rows(l),"round lifetime");
        auto history = h;
        for (int j = 0; j < n; ++j) {
            bool live = ids[j] != pad && ids[j] != 120120 && ids[j] != 120124;
            check(bool(a.live & (1u<<j)) == live,"mask");
            auto q = e.hash(l,ids[j],history);
            for (size_t k = 0; k < heads; ++k) {
                auto& r = a.data[j*heads+k];
                if (live) ref.compare(q[k],r);
                else check(r == Row{},"stale masked row");
            }
            history.push(ids[j]);
        }
    }
    ref.verify(s);
    return s;
}

void paired(const Catalog& c, Engram& e) {
    const int ids[] = {43,43};
    const History first{17,89};
    for (History peer : {History{},History{17,345},first}) {
        const auto s = e.prefetch(first,ids,2,&peer);
        Reference ref(c);
        for (int l : engram_layers) {
            const auto& pair = e.rows(l);
            check(pair.n == 2 && pair.live == 3,"independent anchors");
            for (int b : {0,1}) {
                auto q = e.hash(l,ids[b],b ? peer : first);
                for (size_t k = 0; k < heads; ++k) ref.compare(q[k],pair.data[b*heads+k]);
            }
        }
        ref.verify(s);
        check(s.rows == 128,"paired coverage");
        if (peer.prev2 == first.prev2) {
            check(2*s.pages == s.raw_pages,"shared Engram page union");
            report("paired-same",s);
        } else if (peer.prev == first.prev) report("paired-different-trigram",s);
    }
    rejects([&]{ e.prefetch(first,ids,1,&first); });
}

void rounds(const Catalog& c) {
    Engram e(c);
    rejects([&]{ e.rows(1); });
    paired(c,e);
    int ids[] = {120000,17,43,89,173,345,691,1381};
    const size_t first[] = {4258903,8690649,2399484,6924139};
    for (int i = 0; i < 4; ++i)
        check(e.hash(engram_layers[i],120000,{})[0].row == first[i],"R1 hash");
    for (int n = 1; n <= block; ++n) {
        auto s = round(c,e,{},ids,n);
        check(s.rows == n*64u,"round coverage");
        if (n == 1 || n == block) report("distinct",s);
    }
    e.prefetch({},ids,block); // discard an entire speculative round
    std::fill_n(ids,block,17);
    auto s = round(c,e,{17,17},ids,block);
    check(s.pages*8 == s.raw_pages && s.reads == 64,"repeated trigram");
    report("repeat",s);
    int masks[] = {120000,pad,120120,120124,17,61,345,60};
    round(c,e,{},masks,block);
    round(c,e,{},masks+1,3);
    rejects([&]{ e.prefetch({},ids,9); });
    rejects([&]{ e.prefetch({},ids,0); });
    ids[7] = vocab;
    rejects([&]{ e.prefetch({},ids,block); });
#ifndef HY4_REAL_AIO
    // bench/cases.jsonl code.fix, raw prompt without template, tokenizer
    // 511b3709, after applying model.layers.1.engram_layer.lookup_table.
    const int prompt[] = {
        3321,464,5406,1240,308,7991,257,1728,46064,7767,12223,2211,7995,1017,1567,13,
        1097,1158,1632,13,1081,28870,2143,50,1908,171,1097,2771,2143,50,8,537,
        4603,2143,50,8,7991,12223,2155,5988,7086,26,7837,1097,234,19857,2489,13
    };
    // The repeated n-grams straddle the 32-token boundary. Measure both
    // alignments; do not assume that a real prompt always saves pages.
    for (int first : {8,4}) {
        Stats sum{};
        History h;
        for (int i = 0; i < int(std::size(prompt));) {
            int count = std::min(i ? block : first,int(std::size(prompt))-i);
            auto a = round(c,e,h,prompt+i,count);
            sum.rows += a.rows; sum.raw_pages += a.raw_pages; sum.pages += a.pages;
            sum.reads += a.reads; sum.submits += a.submits;
            for (int j = 0; j < count; ++j) h.push(prompt[i++]);
        }
        report(first == 8 ? "code.fix" : "code.fix+4",sum);
        check(sum.rows == 3072 && sum.raw_pages == 3216 &&
              sum.pages == (first == 8 ? 3216u : 3112u) &&
              sum.reads == (first == 8 ? 3072u : 2976u),"prompt dedup");
    }
#endif
}

#ifndef HY4_REAL_AIO
void faults(const Catalog& c) {
    using namespace fake;
    Lookup q[] = {{1,0,0},{11,0,0},{21,0,0},{31,0,0}};
    Row out[4];
    {
        EngramReader reader(c);
        reader.submit(q,4);
        check(!waits && pending.size() == 4 && pending.front().aio_fildes == 9,"async submit");
        reader.collect(3,out+3,1);
        check(pending.size() == 3,"unrelated layer wait");
        reader.submit(q,1);
        check(pending.size() == 1,"old round drain");
    }
    check(drained == 1,"destroy fence");
    {
        EngramReader reader(c);
        reader.submit(q,4);
        check(reader.poll_pending() == 4 && !waits,"poll must not block");
        available = 2;
        check(reader.poll_pending() == 2 && reader.poll_pending() == 2,"partial snapshot");
        available = 2;
        check(!reader.poll_pending() && pending.empty(),"full overlap");
        reader.collect(0,out,4);
        Reference ref(c);
        for (size_t i = 0; i < 4; ++i) ref.compare(q[i],out[i]);
        check(waits == 4,"no duplicate reap");
    }
    {
        EngramReader reader(c);
        fault = partial;
        reader.gather(q,out,4);
        check(submits == 4 && waits == 5,"retry counts");
        Reference ref(c);
        for (size_t i = 0; i < 4; ++i) ref.compare(q[i],out[i]);
    }
    for (auto mode : {failed_wait,short_read,failed_read,failed_submit}) {
        EngramReader reader(c);
        fault = mode;
        int old = drained;
        rejects([&]{ reader.gather(q,out,4); });
        check(pending.empty() && drained > old,"error drain");
        rejects([&]{ reader.gather(q,out,1); });
    }
    fault = none;
}
#endif
}

int main(int argc, char** argv) try {
#ifdef HY4_REAL_AIO
    check(argc == 2 && *argv[1],"specify MODEL");
    hy4::Catalog c(argv[1]);
#else
    (void)argc; (void)argv;
    hy4::Catalog c("fixture");
    faults(c);
#endif
    ranges(c);
    rounds(c);
    std::cout << "Engram PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
