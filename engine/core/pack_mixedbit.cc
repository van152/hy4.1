// HY4_SAFE_CORES=9 engine/core/build/pack_mixedbit MODEL CACHE [mode [input]]
// --probe, --calibrate, --progressive, --check-cal and --check-pair take HY4CAL01 moments.
#include "cpu_affinity.hpp"
#include "mixedbit_cache.hpp"
#include "../kernels/cold_mixedbit.refine.hpp"
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <future>
#include <fstream>
#include <chrono>
#include <iostream>
#include <unistd.h>
#include <sys/resource.h>
#include <numeric>

namespace {
using namespace hy4;

using mixedbit::Buffer;

namespace ref = cold::refine;

[[gnu::noinline]] void write_at(int fd, const void* data, size_t bytes, size_t offset) {
    ssize_t n;
    do { n = pwrite(fd,data,bytes,offset); } while (n<0 && errno==EINTR);
    if (n!=ssize_t(bytes)) throw std::runtime_error("mixedbit short write");
}

struct Enhancement {
    ref::Directory dir{};
    std::atomic<size_t> cursor{sizeof(dir)};
    int fd = -1;
    std::string tmp;

    explicit Enhancement(const std::string& path) : tmp(path) {
        fd = open(tmp.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_DIRECT,0600);
        if (fd < 0) throw std::system_error(errno,std::generic_category(),tmp);
    }
    ~Enhancement() {
        close(fd);
        unlink(tmp.c_str());
    }

    void append(int l, int id, const Buffer& base, const Expert& raw, ref::Record& scratch) {
        auto panel = reinterpret_cast<const uint8_t*>(base.data);
        auto v = cold::validate(panel,cold::example_bytes,l,id);
        auto size = ref::encode(raw,v,scratch);
        ref::validate(v,scratch,size);
        auto bytes = ref::align(size);
        auto offset = cursor.fetch_add(bytes);
        dir.entries[mixedbit::index(l,id)] = {offset,uint32_t(size),ref::crc(scratch.data,size),
                                               mixedbit::checksum(base.data),0};
        write_at(fd,scratch.data,bytes,offset);
    }

    void publish(const std::string& path) {
        std::memcpy(dir.magic,"HY4REF01",8);
        dir.version = 1;
        dir.checksum = ref::crc(dir.entries,sizeof(dir.entries));
        write_at(fd,&dir,sizeof(dir),0);
        if (fsync(fd) || link(tmp.c_str(),path.c_str()))
            throw std::system_error(errno,std::generic_category(),path);
        std::cerr << "HY4REF01 bytes=" << cursor << '\n';
    }
};

struct Progress {
    std::atomic<size_t> cursor{}, completed{}, reused{};
};

struct Calibration {
    std::vector<cold::Moments> rows;

    explicit Calibration(const char* path) {
        if (!path) return;
        std::ifstream in(path,std::ios::binary);
        char magic[8];
        uint32_t shape[4];
        if (!in.read(magic,8) || std::memcmp(magic,"HY4CAL01",8) ||
            !in.read(reinterpret_cast<char*>(shape),sizeof(shape)) ||
            shape[0]!=moe_layers || shape[1]!=experts || shape[2]!=dim ||
            !shape[3] || shape[3]>1000000)
            throw std::invalid_argument("bad HY4CAL01 header");
        rows.resize(mixedbit::records);
        if (!in.read(reinterpret_cast<char*>(rows.data()),rows.size()*sizeof(rows[0])) ||
            in.peek()!=EOF) throw std::invalid_argument("calibration size");
        for (int l = 0; l < moe_layers; ++l) {
            double count = 0;
            for (int e = 0; e < experts; ++e) {
                float visits = rows[l*experts+e].visits;
                if (!(visits>=0 && visits<=shape[3] && visits==int(visits)))
                    throw std::invalid_argument("calibration count");
                count += visits;
            }
            if (count != shape[3]*routes) throw std::invalid_argument("incomplete calibration");
        }
    }

    const cold::Moments* at(size_t i) const { return rows.empty() ? nullptr : &rows.at(i); }

    size_t probe_index(size_t i) const {
        size_t base = i/4*experts;
        std::array<int,experts> ids;
        std::iota(ids.begin(),ids.end(),0);
        std::stable_sort(ids.begin(),ids.end(),[&](int a, int b) {
            return rows[base+a].visits < rows[base+b].visits;
        });
        // Minimum, lower quartile, median and maximum exposure.
        constexpr int ranks[] = {0,experts/4,experts/2,experts-1};
        return base + ids[ranks[i%4]];
    }
};

// Tag only unused transport padding. Loading remains ordinary HYCB v1;
// verification with --check-cal also binds this record to its training data.
constexpr size_t tag_offset = cold::example_bytes+sizeof(mixedbit::Stamp)+4;
static_assert(tag_offset+8 <= sizeof(Buffer));
__attribute__((target("sse4.2")))
uint64_t tag(const cold::Moments& m) {
    auto p = reinterpret_cast<const std::byte*>(&m);
    uint64_t crc = 0xffffffff;
    static_assert(sizeof(m)%8 == 0);
    for (size_t i = 0; i < sizeof(m); i+=8) {
        uint64_t w;
        std::memcpy(&w,p+i,8);
        crc = _mm_crc32_u64(crc,w);
    }
    return 0x43414c0100000000ULL | ~uint32_t(crc);
}

mixedbit::Stamp gather(const Catalog& catalog, int layer, int id, Expert& raw, void* scratch) {
    auto inputs = mixedbit::sources(catalog,layer);
    auto key = mixedbit::stamp(inputs);
    auto dst = reinterpret_cast<std::byte*>(&raw);
    for (auto* t : inputs) {
        size_t n = t->bytes/experts;
        std::memcpy(dst,t->file->read(t->offset+id*n,n,scratch,sizeof(Buffer)),n);
        dst += n;
    }
    if (mixedbit::stamp(inputs) != key) throw std::runtime_error("checkpoint changed");
    return key;
}

void calibrated(const Catalog& catalog, int layer, int id, Expert& raw, Buffer& record,
                const cold::Moments& m) {
    auto key = gather(catalog,layer,id,raw,record.data);
    auto panel = cold::pack(raw,layer,id,{cold::Mode::Activation,nullptr,0,&m});
    if (panel.bytes.size()!=cold::example_bytes) throw std::logic_error("calibrated stride");
    std::memcpy(record.data,panel.bytes.data(),cold::example_bytes);
    std::memset(record.data+cold::example_bytes,0,sizeof(Buffer)-cold::example_bytes);
    mixedbit::seal(record.data,key);
    auto mark = tag(m);
    std::memcpy(record.data+tag_offset,&mark,sizeof(mark));
}

// Independent scalar readback: compare every source nibble, including
// unused zero-scale groups which numerical tests cannot distinguish.
struct PairAudit {
    Shard file;
    ref::Directory dir;

    explicit PairAudit(const std::string& path) : file(path) {
        file.read(0,sizeof(dir),&dir,sizeof(dir));
        ref::validate_directory(dir,file.size());
    }

    void check(const Buffer& base, const Expert& raw, ref::Record& r, int l, int id) const {
        auto& entry = dir.entries[mixedbit::index(l,id)];
        file.read(entry.offset,ref::align(entry.bytes),r.data,ref::capacity);
        auto fail = [=] {
            throw std::runtime_error("HYR1 source mismatch "+std::to_string(l)+"/"+std::to_string(id));
        };
        if (entry.base!=mixedbit::checksum(base.data) || ref::crc(r.data,entry.bytes)!=entry.crc)
            fail();
        auto v = cold::validate(reinterpret_cast<const uint8_t*>(base.data),cold::example_bytes,l,id);
        auto streams = ref::validate(v,r,entry.bytes);
        for (int i = 0; i < 6; ++i) {
            auto& b = v.banks[i];
            int mult = i < 3 ? 2 : 1, bits = 2+i%3;
            for (int j = 0; j < b.rows*mult; ++j) {
                int row = ref::load(b.ids+2*(j/mult),2)+(j%mult)*dim;
                auto w = i < 3 ? raw.gu[row] : raw.down[row];
                auto s = i < 3 ? raw.gu_scale[row] : raw.down_scale[row];
                if (bits==4) {
                    if (std::memcmp(w,b.codes+j*768,768) || std::memcmp(s,b.scales+j*24,24))
                        fail();
                    continue;
                }
                auto h = streams[i]+ref::load(streams[i]+4*j,4);
                for (int g = 0; g < cold::groups; ++g) {
                    if (s[g]!=ref::load(h,2)) fail();
                    int n = h[2];
                    unsigned lut = ref::load(h+3,4);
                    h += 7;
                    auto q = b.codes+(j*cold::groups+g)*16*bits;
                    for (int t = 0; t < 16; ++t) {
                        unsigned codes = ref::load(q+t*bits,bits);
                        unsigned deltas = ref::load(h,n);
                        h += n;
                        unsigned src = w[g*16+t];
                        for (int k = 0; k < 8; ++k) {
                            unsigned code = codes & ((1<<bits)-1);
                            unsigned value = ((lut>>(4*code))&15)+(deltas&((1<<n)-1));
                            if (value!=(src&15)) fail();
                            codes >>= bits;
                            deltas >>= n;
                            src >>= 4;
                        }
                    }
                }
            }
        }
    }
};

// Copy only complete, verified records to the NEW inode. A power loss can
// leave holes, so file length is not a count of successful writes. Treat I/O
// errors as fatal; only missing or invalid records are safe to regenerate.
bool recover(const Shard& src, const Catalog& catalog, int layer, int id, Buffer& record) {
    const size_t offset = mixedbit::index(layer,id)*sizeof(Buffer);
    if (offset+sizeof(Buffer) > src.size()) return false;
    auto key = mixedbit::stamp(mixedbit::sources(catalog,layer));
    src.read(offset,sizeof(Buffer),record.data,sizeof(Buffer));
    try {
        mixedbit::verify(record.data,key,layer,id);
    } catch (const std::runtime_error&) { return false; }
    try {
        cold::validate(reinterpret_cast<const uint8_t*>(record.data),cold::example_bytes,layer,id);
    } catch (const std::invalid_argument&) { return false; }
    return true;
}

// At most one W4 gather, one aligned record and one L12 fit per worker.
void worker(const Catalog& catalog, int fd, const Shard* src, int cpu, Progress& progress,
            const Calibration& cal, size_t limit, bool probe, Enhancement* enhancement, const PairAudit* audit) {
    try {
        affinity::bind(affinity::bit(cpu));
        auto record = std::make_unique<Buffer>();
        auto raw = std::make_unique<Expert>();
        auto scratch = (enhancement || audit) ? std::make_unique<ref::Record>() : nullptr;
        for (;;) {
            size_t i = progress.cursor.fetch_add(1);
            if (i >= limit) break;
            if (probe) i = cal.probe_index(i);
            int layer = 1+i/experts, id = i%experts;
            auto moments = cal.at(i);
            if (src && recover(*src,catalog,layer,id,*record)) {
                uint64_t mark;
                std::memcpy(&mark,record->data+tag_offset,sizeof(mark));
                if ((moments && tag(*moments)!=mark) || (fd>=0 && mark))
                    throw std::runtime_error("mixedbit calibration mismatch");
                if (audit) {
                    auto key = gather(catalog,layer,id,*raw,scratch->data);
                    mixedbit::verify(record->data,key,layer,id);
                    audit->check(*record,*raw,*scratch,layer,id);
                }
                ++progress.reused;
            } else if (moments && (fd>=0 || probe)) {
                calibrated(catalog,layer,id,*raw,*record,*moments);
            } else if (fd < 0) {
                throw std::runtime_error("invalid mixedbit cache at "+std::to_string(layer)+
                                         "/"+std::to_string(id));
            } else {
                mixedbit::encode(catalog,layer,id,*raw,*record);
            }
            if (fd >= 0) {
                if (enhancement) enhancement->append(layer,id,*record,*raw,*scratch);
                write_at(fd,record->data,sizeof(Buffer),i*sizeof(Buffer));
            }
            size_t done = ++progress.completed;
            if (done % 2048 == 0) std::cerr << "mixedbit completed=" << done << '\n';
        }
    } catch (...) {
        progress.cursor = mixedbit::records;
        throw;
    }
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc >= 4 ? argv[3] : "";
    bool probe = argc == 5 && mode == "--probe";
    bool progressive = argc == 5 && mode == "--progressive";
    bool fit = progressive || (argc == 5 && mode == "--calibrate");
    bool pair = argc == 5 && mode == "--check-pair";
    bool verify_cal = pair || (argc == 5 && mode == "--check-cal");
    bool check = (argc == 4 && mode == "--verify") || verify_cal;
    bool reuse = argc == 5 && std::string(argv[3]) == "--reuse";
    if (argc != 3 && !check && !reuse && !fit && !probe)
        throw std::invalid_argument("usage: pack_mixedbit MODEL CACHE [--reuse CACHE.part.PID | "
                                    "--verify | {--calibrate|--progressive|--probe|--check-cal|--check-pair} MOMENTS]");
    auto start = std::chrono::steady_clock::now();
    auto cores = affinity::startup();
    Catalog catalog(argv[1]);
    Calibration cal(fit || probe || verify_cal ? argv[4] : nullptr);
    size_t limit = probe ? 4*moe_layers : mixedbit::records;
    std::string path(argv[2]), tmp = path+".part."+std::to_string(getpid());
    std::unique_ptr<Shard> src;
    if (reuse || check) {
        if (reuse && std::string(argv[4]).rfind(path+".part.",0) != 0)
            throw std::invalid_argument("expected a partial file of this cache");
        src = std::make_unique<Shard>(check ? path : argv[4]);
        if (src->size() > mixedbit::file_bytes || (check && src->size() != mixedbit::file_bytes))
            throw std::runtime_error("wrong mixedbit file length");
    }
    int fd = -1;
    if (!check && !probe) {
        if (!access(path.c_str(),F_OK)) throw std::runtime_error("cache already exists");
        fd = open(tmp.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_DIRECT,0600);
        if (fd < 0) throw std::system_error(errno,std::generic_category(),tmp);
    }
    Progress progress;
    try {
        auto audit = pair ? std::make_unique<PairAudit>(path+".hyr") : nullptr;
        std::unique_ptr<Enhancement> extra;
        if (progressive) {
            if (!access((path+".hyr").c_str(),F_OK)) throw std::runtime_error("HYR already exists");
            extra = std::make_unique<Enhancement>(tmp+".hyr");
        }
        std::vector<std::future<void>> workers;
        for (unsigned i = 0; i < cores.count; ++i)
            workers.push_back(std::async(std::launch::async,worker,std::cref(catalog),fd,src.get(),
                                         cores.worker[i],std::ref(progress),std::cref(cal),limit,probe,extra.get(),audit.get()));
        for (auto& w : workers) w.get();
        if (progress.completed != limit) throw std::logic_error("incomplete pack");
        std::cerr << "mixedbit seconds=" << std::chrono::duration<double>(
            std::chrono::steady_clock::now()-start).count() << '\n';
        struct rusage usage{};
        if (!getrusage(RUSAGE_SELF,&usage))
            std::cerr << "peak_KiB=" << usage.ru_maxrss << " in_blocks=" << usage.ru_inblock
                      << " out_blocks=" << usage.ru_oublock << '\n';
        if (probe) {
            std::cout << "probe records=" << limit << '\n';
            return 0;
        }
        if (check) {
            if (pair) std::cout << "HYR1 exact experts=" << progress.reused << '\n';
            std::cout << "mixedbit verified=" << progress.reused << " bytes=" << src->size() << '\n';
            return 0;
        }
        if (fsync(fd)) throw std::system_error(errno,std::generic_category(),tmp);
        if (extra) extra->publish(path+".hyr");
        if (link(tmp.c_str(),path.c_str())) {
            int code = errno;
            if (extra) unlink((path+".hyr").c_str());
            throw std::system_error(code,std::generic_category(),path);
        }
    } catch (...) {
        if (fd >= 0) {
            close(fd);
            unlink(tmp.c_str());
        }
        throw;
    }
    close(fd);
    unlink(tmp.c_str());
    std::cout << "mixedbit records=" << mixedbit::records << " bytes=" << mixedbit::file_bytes
              << " reused=" << progress.reused << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
