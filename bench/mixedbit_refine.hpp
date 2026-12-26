#pragma once
#include "../engine/core/mixedbit_cache.hpp"
#include "../engine/kernels/cold_mixedbit.refine.hpp"
#include <list>

namespace hy4::cold::refine {
// Single caller, one layer per call, as in Target. Entries cannot be
// evicted within a batch: even bulk prefill touches <=512 unique experts.
class Reader {
    static constexpr int limit = 672;
    static_assert(limit >= experts);
    struct Line {
        std::unique_ptr<Record> data;
        Streams streams;
        int key = -1;
    };
    Shard file;
    Directory dir;
    std::list<Line> lru;
    std::array<std::list<Line>::iterator,slots> index;
    std::array<Streams,experts> pointers;
    bool failed = false;

public:
    static constexpr size_t charge = limit*capacity+16*MiB;
    size_t reads = 0, bytes = 0, hits = 0;

    explicit Reader(const Model& m, const std::string& path) : file(path) {
        file.read(0,sizeof(dir),&dir,sizeof(dir));
        validate_directory(dir,file.size());
        const auto& owner = m.placement().owner;
        int mismatch = 0;
        #pragma omp parallel for reduction(+:mismatch)
        for (int i = 0; i < int(slots); ++i) {
            if (owner[i/experts][i%experts]!=host) continue;
            auto p = m.cold_panel(i/experts+1,i%experts);
            mismatch += crc(p.data,p.bytes)!=dir.entries[i].base;
        }
        if (mismatch) throw std::runtime_error("HYR1 stale base");
        index.fill(lru.end());
    }

    const Streams* fetch(const std::vector<Job>& jobs, const View* views) {
        if (failed) throw std::runtime_error("HYR1 poisoned");
        failed = true;
        struct Miss { Line* line; int id; };
        std::array<Miss,experts> misses;
        bool seen[experts]{};
        int count = 0;
        for (auto& job : jobs) {
            int id = job.expert;
            if (seen[id]) continue;
            seen[id] = true;
            const auto& v = views[id];
            if (v.expert!=id || v.layer<1 || v.layer>41)
                throw std::runtime_error("HYR1 needs logical slots");
            auto key = mixedbit::index(v.layer,id);
            auto& it = index.at(key);
            if (it!=lru.end()) {
                ++hits;
                lru.splice(lru.begin(),lru,it);
                pointers[id] = it->streams;
                continue;
            }
            if (lru.size() < limit) {
                lru.emplace_front();
                lru.front().data.reset(new Record);
            } else {
                index.at(lru.back().key) = lru.end();
                lru.splice(lru.begin(),lru,std::prev(lru.end()));
            }
            it = lru.begin();
            it->key = int(key);
            misses[count++] = {&*it,id};
            ++reads;
            bytes += align(dir.entries[key].bytes);
        }
        std::exception_ptr err;
        #pragma omp parallel for schedule(dynamic,1)
        for (int i = 0; i < count; ++i) {
            try {
                auto [line,id] = misses[i];
                auto& e = dir.entries[line->key];
                auto& r = *line->data;
                file.read(e.offset,align(e.bytes),r.data,capacity);
                if (crc(r.data,e.bytes)!=e.crc) throw std::runtime_error("HYR1 bad CRC");
                pointers[id] = line->streams = validate(views[id],r,e.bytes);
            } catch (...) {
                #pragma omp critical
                { if (!err) err = std::current_exception(); }
            }
        }
        if (err) std::rethrow_exception(err);
        failed = false;
        return pointers.data();
    }
};

// Only linked into the single-session HIP measurement binary, never
// selected implicitly by the deployed target, server or offline fitter.
inline Reader* active = nullptr;
const Streams* prepare(const std::vector<Job>& jobs, const View* views) {
    return active ? active->fetch(jobs,views) : nullptr;
}
} // namespace hy4::cold::refine
