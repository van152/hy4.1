#include "runtime.hpp"
#include <cmath>
#include <cfloat>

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

Memory::Memory(Weights weights) : w(weights), io(w.c) {
    for (const auto& [layer,table] : w.c.tables()) {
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
    runtime::History h;
    for (int i = std::max(0,r.pos-2); i < r.pos; ++i) h.push(history[i]);
    io.prefetch(h,history.data()+r.pos,r.k);
}

void Memory::add(const Run& r, int layer, const vector<int>& history, float* streams) {
    auto it = sites.find(layer);
    if (it == sites.end()) return;
    const Site& site = it->second;
    const size_t count = r.k*heads;
    auto start = Clock::now();
    const auto& gathered = io.rows(layer);
    const auto& rows = gathered.data;
    double us = elapsed(start);
    if (r.profile) r.profile->us[Profile::engram_io] += us;
    if (r.stats) r.stats->aio_wait_us += us;
    if (!gathered.live && !r.trace) return;
    auto z = reinterpret_cast<float*>(stage.data());
    r.timed(Profile::engram_compute,[&] {
        for (size_t i = 0; i < count; ++i)
            feature(rows[i],site.norm+(i%heads)*columns,z+i*columns);
    },false);
    if (r.trace && layer == 1) {
        int64_t indices[max_batch*heads];
        const auto& starts = w.c.tables().at(layer).starts;
        runtime::History h;
        for (int i = std::max(0,r.pos-2); i < r.pos; ++i) h.push(history[i]);
        for (int b = 0; b < r.k; ++b) {
            int id = history[r.pos+b];
            auto requests = io.hash(layer,id,h);
            for (size_t j = 0; j < heads; ++j)
                indices[b*heads+j] = starts[j]+requests[j].row;
            h.push(id);
        }
        r.trace("L1.engram_rows",indices,count*sizeof(int64_t));
        r.trace("L1.engram_features",z,r.k*dim*sizeof(float));
    }
    // The next Engram site follows at least one blocking router readback.
    r.copy(features.p,z,r.k*dim*sizeof(float),hipMemcpyHostToDevice,r.s);
    r.timed(Profile::engram_compute,[&] {
        auto p = "model.layers."+to_string(layer)+".engram_layer.";
        w.linear(r,p+"value_proj",features.p,value.p,width,dim,true);
        rms(value.p,w.bf(p+"unified_pre_gamma",width),width,width,r.k,r.s,FLT_EPSILON);
        for (int i = 0; i < 4; ++i) {
            auto j = to_string(i);
            w.linear(r,p+"key_projs."+j,features.p,key.p,width,dim,true);
            rms(key.p,w.bf(p+"norm_key."+j+".weight",width),width,width,r.k,r.s,FLT_EPSILON);
            inject(streams,delta.p,key.p,value.p,w.bf(p+"norm_query."+j+".weight",width),
                   w.bf(p+"unified_per_hc_scales."+j,width),i,r.k,r.s,gathered.live);
        }
    });
    if (layer == 1) r.dump("L1.engram_delta",delta.p,4*width);
}
} // namespace hy4::target
