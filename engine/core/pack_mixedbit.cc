// Usage: HY4_SAFE_CORES=9 engine/core/build/pack_mixedbit MODEL CACHE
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

// At most one W4 gather, one aligned record and one L12 fit per worker.
void worker(const Catalog& catalog, int fd, int cpu, std::atomic<size_t>& cursor) {
    try {
        affinity::bind(affinity::bit(cpu));
        auto record = std::make_unique<Buffer>();
        auto raw = std::make_unique<Expert>();
        for (;;) {
            size_t i = cursor.fetch_add(1);
            if (i >= mixedbit::records) break;
            int layer = 1+i/experts, id = i%experts;
            mixedbit::encode(catalog,layer,id,*raw,*record);
            ssize_t n;
            do {
                n = pwrite(fd,record->data,sizeof(Buffer),i*sizeof(Buffer));
            } while (n < 0 && errno == EINTR);
            if (n != ssize_t(sizeof(Buffer))) throw std::runtime_error("mixedbit short write");
        }
    } catch (...) {
        cursor = mixedbit::records;
        throw;
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3) throw std::invalid_argument("usage: pack_mixedbit MODEL CACHE");
    auto cores = affinity::startup();
    Catalog catalog(argv[1]);
    std::string path(argv[2]), tmp = path+".part."+std::to_string(getpid());
    if (!access(path.c_str(),F_OK)) throw std::runtime_error("cache already exists");
    int fd = open(tmp.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_DIRECT,0600);
    if (fd < 0) throw std::system_error(errno,std::generic_category(),tmp);
    try {
        std::atomic<size_t> cursor{};
        std::vector<std::future<void>> workers;
        for (unsigned i = 0; i < cores.count; ++i)
            workers.push_back(std::async(std::launch::async,worker,std::cref(catalog),fd,
                                         cores.worker[i],std::ref(cursor)));
        for (auto& w : workers) w.get();
        if (fsync(fd) || link(tmp.c_str(),path.c_str()))
            throw std::system_error(errno,std::generic_category(),path);
    } catch (...) {
        close(fd);
        unlink(tmp.c_str());
        throw;
    }
    close(fd);
    unlink(tmp.c_str());
    std::cout << "mixedbit records=" << mixedbit::records << " bytes=" << mixedbit::file_bytes << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
