#include "runtime.hpp"
#include <cmath>
#include <cfloat>
#include <numeric>

namespace hy4::target {
namespace {
constexpr int columns = row_bytes/2;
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

Memory::Memory(Weights weights, int batch, int first, int end, std::shared_ptr<runtime::Engram> shared)
    : w(weights), io(shared ? std::move(shared) : std::make_shared<runtime::Engram>(w.c)),
      capacity(batch), features(batch*dim), key(batch*width),
      value(batch*width), delta(batch*4*width), stage(batch*dim*sizeof(float)) {
    for (const auto& [layer,table] : w.c.tables()) {
        if (layer < first || layer >= end) continue;
        auto& site = sites[layer];
        auto prefix = "model.layers."+to_string(layer)+".engram_layer.";
        for (size_t h = 0; h < heads; ++h) {
            uint16_t norm[columns];
            download(norm,w.bf(prefix+"lookup_per_head_norms."+to_string(h)+".weight",columns),row_bytes);
            std::transform(norm,norm+columns,site.norm+h*columns,widen);
        }
    }
}

void Memory::prefetch(const Run& r, const vector<int>& history) {
    if (r.image_start < r.pos+r.k && r.image_end > r.pos) return;
    auto h = runtime::before(history.data(),r.pos);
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
    const Site& site = it->second;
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
    const auto& rows = io->rows(layer).data;
    double us = elapsed(start);
    if (r.profile) r.profile->us[Profile::engram_io] += us;
    if (r.stats) r.stats->aio_wait_us += us;
    auto z = reinterpret_cast<float*>(stage.data());
    r.timed(Profile::engram_compute,[&] {
        for (size_t i = 0; i < count; ++i)
            feature(rows[i],site.norm+(i%heads)*columns,z+i*columns);
    },false);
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
    // Decode always has a router readback before the next Engram site.
    apply(r,layer,streams,false);
}

size_t Memory::prepare(const Run& r, int layer, const vector<int>& history) {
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
    if (!reader) reader = std::make_unique<EngramReader>(w.c);
    vector<int> slot(count);
    size_t unique = count;
    r.timed(Profile::engram_io,[&] {
        if (r.k > max_batch || (r.image_start < r.pos+r.k && r.image_end > r.pos)) {
            // Collapse repeated n-grams within this table, then gather in
            // file order. Head ranges are disjoint, so the row is a key.
            vector<int> order(count);
            std::iota(order.begin(),order.end(),0);
            std::sort(order.begin(),order.end(),[&](int a,int b){ return indices[a]<indices[b]; });
            vector<Lookup> sorted;
            int64_t last = -1;
            for (int i : order) {
                if (indices[i] < 0) continue;
                if (last != indices[i]) sorted.push_back(requests[i]);
                last = indices[i];
                slot[i] = int(sorted.size())-1;
            }
            requests.swap(sorted);
            unique = requests.size();
        } else std::iota(slot.begin(),slot.end(),0);
        for (size_t i = 0; i < unique; i += EngramReader::max_batch)
            reader->gather(requests.data()+i,rows.data()+i,std::min(unique-i,EngramReader::max_batch));
    },false);
    auto z = reinterpret_cast<float*>(stage.data());
    r.timed(Profile::engram_compute,[&] {
        for (size_t i = 0; i < count; ++i)
            if (indices[i] < 0) std::fill_n(z+i*columns,columns,0.f);
            else feature(rows[slot[i]],site.norm+(i%heads)*columns,z+i*columns);
    },false);
    if (r.trace && layer == 1) {
        r.trace("L1.engram_rows",indices.data(),count*sizeof(int64_t));
        r.trace("L1.engram_features",z,r.k*dim*sizeof(float));
    }
    return unique;
}

void Memory::apply(const Run& r, int layer, float* streams, bool release) {
    if (r.k < 1 || r.k > capacity || !sites.count(layer)) throw std::invalid_argument("Engram site");
    auto z = reinterpret_cast<float*>(stage.data());
    r.copy(features.p,z,r.k*dim*sizeof(float),hipMemcpyHostToDevice,r.s);
    if (release) r.wait(r.s); // Let the next chunk producer reuse stage.
    r.timed(Profile::engram_compute,[&] {
        auto p = "model.layers."+to_string(layer)+".engram_layer.";
        w.linear(r,p+"value_proj",features.p,value.p,width,dim,true);
        rms(value.p,w.bf(p+"unified_pre_gamma",width),width,width,r.k,r.s,FLT_EPSILON);
        for (int i = 0; i < 4; ++i) {
            auto j = to_string(i);
            w.linear(r,p+"key_projs."+j,features.p,key.p,width,dim,true);
            rms(key.p,w.bf(p+"norm_key."+j+".weight",width),width,width,r.k,r.s,FLT_EPSILON);
            inject(streams,delta.p,key.p,value.p,w.bf(p+"norm_query."+j+".weight",width),
                   w.bf(p+"unified_per_hc_scales."+j,width),i,r.k,r.s,
                   r.image_start-r.pos,r.image_end-r.pos);
        }
    });
    if (layer == 1) r.dump("L1.engram_delta",delta.p,4*width);
}
} // namespace hy4::target
