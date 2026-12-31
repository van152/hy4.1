#include "runtime.hpp"
#include "decode.hpp"
#include "../core/expert_morph.hpp"
#include <cmath>
#include <cfloat>
#include <numeric>
#include <sched.h>

namespace hy4::target {
namespace {
// Keep decode on one compute stream per GPU. Engram needs only a host
// producer and a distinct pinned slice per site, not extra HIP queues.
bool site_pipeline() {
    static const int setting = [] {
        auto arg = std::getenv("HY4_SITE_ENGRAM");
        if (arg && std::strcmp(arg,"0") && std::strcmp(arg,"1"))
            throw std::invalid_argument("HY4_SITE_ENGRAM: 0 | 1");
        return arg ? int(*arg == '1') : -1;
    }();
    return setting < 0 ? DecodeScope::current && DecodeScope::current->policy.fast : setting != 0;
}

bool pipeline(const Run& r) {
    static const bool enabled = [] {
        auto arg = std::getenv("HY4_ASYNC_ENGRAM");
        if (arg && std::strcmp(arg,"0") && std::strcmp(arg,"1"))
            throw std::invalid_argument("HY4_ASYNC_ENGRAM: 0 | 1");
        return (arg && *arg == '1') || vii_shadows() != 0;
    }();
    return r.overlap || (!r.profile && (enabled || site_pipeline()));
}

// A new host producer inherits the GPU submission thread (CPU 0).
// Keep the host work within the existing twelve-core mask and never
// change affinity on the foreground thread.
void bind_reader() {
    const char* cores = std::getenv("HY4_SAFE_CORES");
    if (!cores || std::strcmp(cores,"12")) return;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (int cpu = 1; cpu < 12; ++cpu) CPU_SET(cpu,&mask);
    (void)sched_setaffinity(0,sizeof(mask),&mask);
}

constexpr int columns = row_bytes/2;
// Only the first site's reads compete with layer zero. Keep fully
// normalized rows alongside this model's per-site staging. The producer
// drains before reuse; no lookup result depends on the expert profile.
struct FirstSite {
    struct Line { int64_t index; float data[columns]; };
    Line lines[2048];
    FirstSite() { for (auto& line : lines) line.index = -1; }
    Line& operator[](int64_t index) { return lines[index%std::size(lines)]; }
};
constexpr size_t site_bytes = max_batch*dim*sizeof(float)*runtime::engram_layers.size();
static_assert(columns*heads == dim);

float widen(uint16_t x) {
    unsigned bits = unsigned(x)<<16;
    float v;
    std::memcpy(&v,&bits,4);
    return v;
}

// BF16 rows still go through E4M3FN straight-through QAT, per 96-vector.
void feature(const Row& raw, const float* norm, float* out) {
    uint16_t bits[columns];
    std::memcpy(bits,raw.data(),row_bytes);
    float peak = 1.e-12f;
    for (int i = 0; i < columns; ++i) {
        out[i] = widen(bits[i]);
        if (!std::isfinite(out[i])) throw std::runtime_error("nonfinite Engram row");
        peak = std::max(peak,std::abs(out[i]));
    }
    float scale = peak/448.f, ss = 0;
    for (int i = 0; i < columns; ++i) {
        float z = std::clamp(out[i]/scale,-448.f,448.f);
        unsigned u;
        std::memcpy(&u,&z,4);
        unsigned exponent = (u>>23)&255;
        float step = widen(uint16_t((std::max(exponent,121u)-3)<<7));
        float rounded = std::nearbyint(z/step)*step*scale;
        out[i] += rounded-out[i];
        ss += out[i]*out[i];
    }
    float inv = 1.f/std::sqrt(ss/columns+FLT_EPSILON);
    for (int i = 0; i < columns; ++i) out[i] = out[i]*inv*norm[i];
}
} // namespace

Memory::Memory(Weights weights, int batch, int first, int end, std::shared_ptr<runtime::Engram> shared,
               float* workspace)
    : w(weights), io(shared ? std::move(shared) : std::make_shared<runtime::Engram>(w.c)),
      capacity(batch), features(batch*dim,workspace),
      key(batch*width,workspace ? features.p+batch*dim : nullptr),
      value(batch*width,workspace ? key.p+batch*width : nullptr),
      // Only the traced decode path exports a separate delta. Bulk
      // prefill injects directly into the four persistent streams.
      delta(workspace ? 1 : batch*4*width,workspace),
      stage(batch == max_batch
          ? site_bytes+sizeof(FirstSite) : batch*dim*sizeof(float)) {
    if (batch == max_batch) new(stage.data()+site_bytes) FirstSite;
    for (const auto& [layer,table] : w.c.tables()) {
        if (layer < first || layer >= end) continue;
        auto& site = sites[layer];
        site.offset = int(sites.size()-1)*batch*dim;
        auto prefix = "model.layers."+to_string(layer)+".engram_layer.";
        for (size_t h = 0; h < heads; ++h) {
            uint16_t norm[columns];
            download(norm,w.bf(prefix+"lookup_per_head_norms."+to_string(h)+".weight",columns),row_bytes);
            std::transform(norm,norm+columns,site.norm+h*columns,widen);
        }
    }
}

float* Memory::staging(bool overlap, int layer) const {
    return reinterpret_cast<float*>(stage.data())+(overlap ? sites.at(layer).offset : 0);
}

void Memory::features_for(const runtime::Rows& rows, float* dst) const {
    const auto& site = sites.at(rows.layer);
    for (size_t i = 0; i < rows.n*heads; ++i)
        feature(rows.data[i],site.norm+(i%heads)*columns,dst+i*columns);
}

void Memory::prefetch(const Run& r, const vector<int>& history, Memory* tail) {
    if (producer.valid()) producer.get();
    if (r.image_start < r.pos+r.k && r.image_end > r.pos) return;
    auto h = runtime::before(history.data(),r.pos);
    if (pipeline(r)) {
        // Publish each prepared site independently. On a busy RAID,
        // even submitting the last three sites can delay layer one.
        if (capacity != max_batch || r.k < 1 || r.k > capacity || (tail && tail->io != io))
            throw std::logic_error("invalid decode Engram owner");
        std::array<std::promise<void>,runtime::engram_layers.size()> done;
        std::array<Memory*,runtime::engram_layers.size()> owners;
        for (size_t i = 0; i < owners.size(); ++i) {
            int layer = runtime::engram_layers[i];
            owners[i] = tail && layer >= split_layer ? tail : this;
            owners[i]->sites.at(layer).ready = done[i].get_future();
        }
        // Copy the tiny token packet: an aborted append can rewind history
        // before the producer drains. Never borrow the caller's vector.
        std::array<int,max_batch> ids{};
        std::copy_n(history.data()+r.pos,r.k,ids.data());
        auto swap = prepare_vii(w.m.placement(),r.s);
        bool sites_first = site_pipeline();
        auto* scope = DecodeScope::current;
        auto* team = scope && sites_first && r.agent_verify && !tail && !swap
            ? scope->engram_batch() : nullptr;
        auto work = [this,h,ids,k=r.k,owners,done=std::move(done),
                     sites_first,team,swap=std::move(swap)]() mutable {
            if (sites_first || swap) bind_reader();
            size_t i = 0;
            try {
                // The hash only needs two predecessors. A private tile
                // survives rewind/cancel; prepare() uses no device stream.
                vector<int> tile;
                Run site{2,k,nullptr,nullptr,{}};
                site.overlap = true;
                if (sites_first) {
                    tile = {h.prev2,h.prev};
                    tile.insert(tile.end(),ids.begin(),ids.begin()+k);
                } else io->prefetch(h,ids.data(),k);
                for (; i < owners.size(); ++i) {
                    int layer = runtime::engram_layers[i];
                    auto& owner = *owners[i];
                    if (sites_first) owner.prepare(site,layer,tile,team);
                    else owner.features_for(io->rows(layer),owner.staging(true,layer));
                    done[i].set_value();
                }
            } catch (...) {
                for (; i < done.size(); ++i) done[i].set_exception(std::current_exception());
                return;
            }
            if (swap) swap();
        };
        producer = team ? team->lead.submit(std::move(work))
                        : std::async(std::launch::async,std::move(work));
        return;
    }
    auto s = io->prefetch(h,history.data()+r.pos,r.k);
    if (r.profile) {
        auto& a = r.profile->aio;
        a.rows += s.rows;
        a.raw_pages += s.raw_pages;
        a.pages += s.pages;
        a.reads += s.reads;
        a.submits += s.submits;
    }
}

void Memory::add(const Run& r, int layer, const vector<int>& history, float* streams) {
    auto it = sites.find(layer);
    if (it == sites.end()) return;
    if (r.image_start < r.pos+r.k && r.image_end > r.pos) {
        prepare(r,layer,history);
        return apply(r,layer,streams,false);
    }
    const size_t count = r.k*heads;
    auto start = Clock::now();
    // Profile already synchronizes the last layer-0 hc_post. Sample the
    // entire round before the first consumer; never fence the normal path.
    if (r.profile && layer == runtime::engram_layers.front()) {
        size_t pending = io->poll_pending();
        ++r.profile->aio_rounds;
        r.profile->aio_late_rounds += pending != 0;
        r.profile->aio_pending_after_l0 += pending;
    }
    const runtime::Rows* rows = nullptr;
    if (pipeline(r)) it->second.ready.get();
    else rows = &io->rows(layer);
    double us = elapsed(start);
    if (r.profile) r.profile->us[Profile::engram_io] += us;
    if (r.stats) r.stats->aio_wait_us += us;
    auto z = staging(pipeline(r),layer);
    if (rows) r.timed(Profile::engram_compute,[&] { features_for(*rows,z); },false);
    if (r.trace && layer == 1) {
        int64_t indices[max_batch*heads];
        const auto& starts = w.c.tables().at(layer).starts;
        auto h = runtime::before(history.data(),r.pos);
        for (int b = 0; b < r.k; ++b) {
            int id = history[r.pos+b];
            auto requests = io->hash(layer,id,h);
            for (size_t j = 0; j < heads; ++j)
                indices[b*heads+j] = starts[j]+requests[j].row;
            h.push(id);
        }
        r.trace("L1.engram_rows",indices,count*sizeof(int64_t));
        r.trace("L1.engram_features",z,r.k*dim*sizeof(float));
    }
    // The append's final head sync retires all site copies before the
    // next prefetch. The single-slot fallback also waits at each router.
    apply(r,layer,streams,false);
}

size_t Memory::prepare(const Run& r, int layer, const vector<int>& history, EngramBatch* team) {
    if (team && r.agent_bulk && layer == 1) bind_reader();
    if (r.k < 1 || r.k > capacity || r.pos < 0 || r.pos+r.k > int(history.size()))
        throw std::invalid_argument("Engram range");
    const Site& site = sites.at(layer);
    const auto& starts = w.c.tables().at(layer).starts;
    const size_t count = r.k*heads;
    vector<Lookup> requests(count);
    vector<int64_t> indices(count);
    vector<Row> rows(count);
    r.timed(Profile::engram_compute,[&] {
        auto h = runtime::before(history.data(),r.pos);
        for (int b = 0; b < r.k; ++b) {
            int id = history[r.pos+b];
            if (id == Image::pad) {
                std::fill_n(indices.begin()+b*heads,heads,-1);
                h.push(id);
                continue;
            }
            auto token = io->hash(layer,id,h);
            for (size_t j = 0; j < heads; ++j) {
                requests[b*heads+j] = token[j];
                indices[b*heads+j] = starts[j]+token[j].row;
            }
            h.push(id);
        }
    },false);
    vector<int> slot(count);
    size_t unique = count, reused = 0;
    EngramCarry* window = nullptr;
    bool keep = false;
    vector<EngramCarry::Entry> entries;
    if (team && r.agent_reuse && r.k == EngramCarry::tile) {
        const auto& layers = runtime::engram_layers;
        auto index = std::find(layers.begin(),layers.end(),layer)-layers.begin();
        window = &team->carry.at(index);
        // A final full tile is subdivided for the speculative handoff.
        keep = size_t(r.pos)+2*r.k < team->prompt_size;
    }
    auto z = staging(capacity == max_batch && pipeline(r),layer);
    auto cache = r.overlap && layer == 1 && capacity == max_batch && !r.trace && !r.profile &&
                 (r.image_start >= r.pos+r.k || r.image_end <= r.pos)
        ? reinterpret_cast<FirstSite*>(stage.data()+site_bytes) : nullptr;
    r.timed(Profile::engram_io,[&] {
        if (cache) {
            unique = 0;
            for (size_t i = 0; i < count; ++i) {
                if (indices[i] < 0) continue;
                auto& line = (*cache)[indices[i]];
                if (line.index == indices[i]) {
                    std::copy_n(line.data,columns,z+i*columns);
                    slot[i] = -1;
                } else {
                    slot[i] = int(unique);
                    requests[unique++] = requests[i];
                }
            }
        } else if (r.k > max_batch || (r.image_start < r.pos+r.k && r.image_end > r.pos)) {
            const auto* previous = window && window->matches(this,layer,r.pos) ? window : nullptr;
            reused = plan_rows(indices,requests,rows,slot,previous,keep ? &entries : nullptr);
            unique = requests.size();
        } else std::iota(slot.begin(),slot.end(),0);
        auto read = [&](size_t j, size_t begin, size_t end) {
            if (j) bind_reader();
            auto& reader = readers[j];
            if (!reader) reader = std::make_unique<EngramReader>(w.c);
            for (size_t i = begin; i < end; i += EngramReader::max_batch)
                reader->gather(requests.data()+i,rows.data()+i,
                               std::min(end-i,EngramReader::max_batch));
        };
        if (team && (r.agent_bulk || cache) && split_site(layer,unique,r.agent_bulk)) {
            team->gather(unique,read);
            (r.agent_bulk ? team->bulk : team->short_rows).fetch_add(1,std::memory_order_relaxed);
        } else if (unique) read(0,0,unique);
    },false);
    r.timed(Profile::engram_compute,[&] {
        for (size_t i = 0; i < count; ++i) {
            if (slot[i] < 0) continue;
            if (indices[i] < 0) std::fill_n(z+i*columns,columns,0.f);
            else {
                feature(rows[slot[i]],site.norm+(i%heads)*columns,z+i*columns);
                if (cache) {
                    auto& line = (*cache)[indices[i]];
                    line.index = indices[i];
                    std::copy_n(z+i*columns,columns,line.data);
                }
            }
        }
    },false);
    if (r.trace && layer == 1) {
        r.trace("L1.engram_rows",indices.data(),count*sizeof(int64_t));
        r.trace("L1.engram_features",z,r.k*dim*sizeof(float));
    }
    if (team && r.agent_bulk) {
        team->gathered += unique;
        team->reused += reused;
    }
    if (window) {
        if (keep) window->publish(this,layer,r.pos,std::move(entries),std::move(rows));
        else *window = {};
    }
    return unique+reused; // preserve the logical per-site unique row count
}

void Memory::apply(const Run& r, int layer, float* streams, bool release, int row) {
    if (r.k < 1 || r.k > capacity || row < 0 || row > capacity-r.k ||
        (row && (capacity == max_batch || release || r.trace)) ||
        !sites.count(layer) || (r.trace && delta.device < 0))
        throw std::invalid_argument("Engram site");
    auto z = staging(capacity == max_batch && pipeline(r),layer);
    r.copy(features.p,z+row*dim,r.k*dim*sizeof(float),hipMemcpyHostToDevice,r.s);
    if (release) r.wait(r.s); // Let the next chunk producer reuse stage.
    r.timed(Profile::engram_compute,[&] {
        auto p = "model.layers."+to_string(layer)+".engram_layer.";
        if (r.agent_verify && capacity == max_batch && delta.device >= 0 && !r.image_end) {
            // Reuse the unused trace arena for four separate key matrices.
            // The injection CTAs write disjoint residual streams.
            MemoryPacket task{};
            task.x = features.p;
            task.value = value.p;
            task.keys = delta.p;
            task.streams = streams;
            for (int j = 0; j < 5; ++j) {
                auto id = j ? to_string(j-1) : string();
                auto name = p+(j ? "key_projs."+id : "value_proj");
                const auto& t = w.c.at(name+".weight");
                if (t.shape.size() != 2 || t.shape[0] != width || t.shape[1] != dim)
                    throw std::runtime_error("Engram projection shape: "+name);
                task.mat[j] = {w.bf(name+".weight",width*dim),w.bf(name+".bias",width),
                               w.bf(p+(j ? "norm_key."+id+".weight" : "unified_pre_gamma"),width)};
                if (j) {
                    task.q_norm[j-1] = w.bf(p+"norm_query."+id+".weight",width);
                    task.scale[j-1] = w.bf(p+"unified_per_hc_scales."+id,width);
                }
            }
            project_memory(task,r.k,r.s);
            return;
        }
        w.linear(r,p+"value_proj",features.p,value.p,width,dim,true);
        rms(value.p,w.bf(p+"unified_pre_gamma",width),width,width,r.k,r.s,FLT_EPSILON);
        for (int i = 0; i < 4; ++i) {
            auto j = to_string(i);
            w.linear(r,p+"key_projs."+j,features.p,key.p,width,dim,true);
            rms(key.p,w.bf(p+"norm_key."+j+".weight",width),width,width,r.k,r.s,FLT_EPSILON);
            inject(streams,r.trace ? delta.p : nullptr,key.p,value.p,w.bf(p+"norm_query."+j+".weight",width),
                   w.bf(p+"unified_per_hc_scales."+j,width),i,r.k,r.s,
                   r.image_start-r.pos,r.image_end-r.pos);
        }
    });
    if (layer == 1) r.dump("L1.engram_delta",delta.p,4*width);
}
} // namespace hy4::target
