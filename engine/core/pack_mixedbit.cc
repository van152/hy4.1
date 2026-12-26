// Usage: HY4_SAFE_CORES=9 engine/core/build/pack_mixedbit MODEL CACHE [--reuse CACHE.part.PID | --verify]
#include "cpu_affinity.hpp"
#include "mixedbit_cache.hpp"
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <future>
#include <iostream>
#include <unistd.h>

namespace {
using namespace hy4;

using mixedbit::Buffer;

struct Progress {
    std::atomic<size_t> cursor{}, completed{}, reused{};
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
void worker(const Catalog& catalog, int fd, const Shard* src, int cpu, Progress& progress) {
    try {
        affinity::bind(affinity::bit(cpu));
        auto record = std::make_unique<Buffer>();
        auto raw = std::make_unique<Expert>();
        for (;;) {
            size_t i = progress.cursor.fetch_add(1);
            if (i >= mixedbit::records) break;
            int layer = 1+i/experts, id = i%experts;
            if (src && recover(*src,catalog,layer,id,*record)) {
                ++progress.reused;
            } else if (fd < 0) {
                throw std::runtime_error("invalid mixedbit cache at "+std::to_string(layer)+
                                         "/"+std::to_string(id));
            } else {
                mixedbit::encode(catalog,layer,id,*raw,*record);
            }
            if (fd >= 0) {
                ssize_t n;
                do {
                    n = pwrite(fd,record->data,sizeof(Buffer),i*sizeof(Buffer));
                } while (n < 0 && errno == EINTR);
                if (n != ssize_t(sizeof(Buffer))) throw std::runtime_error("mixedbit short write");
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
    bool check = argc == 4 && std::string(argv[3]) == "--verify";
    bool reuse = argc == 5 && std::string(argv[3]) == "--reuse";
    if (argc != 3 && !check && !reuse)
        throw std::invalid_argument("usage: pack_mixedbit MODEL CACHE [--reuse CACHE.part.PID | --verify]");
    auto cores = affinity::startup();
    Catalog catalog(argv[1]);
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
    if (!check) {
        if (!access(path.c_str(),F_OK)) throw std::runtime_error("cache already exists");
        fd = open(tmp.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_DIRECT,0600);
        if (fd < 0) throw std::system_error(errno,std::generic_category(),tmp);
    }
    Progress progress;
    try {
        std::vector<std::future<void>> workers;
        for (unsigned i = 0; i < cores.count; ++i)
            workers.push_back(std::async(std::launch::async,worker,std::cref(catalog),fd,src.get(),
                                         cores.worker[i],std::ref(progress)));
        for (auto& w : workers) w.get();
        if (progress.completed != mixedbit::records) throw std::logic_error("incomplete pack");
        if (check) {
            std::cout << "mixedbit verified=" << progress.reused << " bytes=" << src->size() << '\n';
            return 0;
        }
        if (fsync(fd) || link(tmp.c_str(),path.c_str()))
            throw std::system_error(errno,std::generic_category(),path);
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
