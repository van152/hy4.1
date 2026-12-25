#include "runtime.hpp"
#include <cmath>
#include <cfloat>
#include <numeric>

namespace hy4::target {
namespace {
constexpr int pad = 120002;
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

Memory::Memory(Weights weights, int batch, int first, int end)
    : w(weights), io(w.c), capacity(batch), features(batch*dim), key(batch*width),
      value(batch*width), delta(batch*4*width), stage(batch*dim*sizeof(float)) {
    // np.random.default_rng(10007*(layer+1)); exact multipliers for this checkpoint.
    constexpr uint64_t mult[4][3] = {
        {81853575799317,39690085502883,24229915018165},
        {19457948045719,44729556510419,84779352922315},
        {72974230057307,21530602121221,55998057243097},
        {29128509562787,16745155128523,22474588302733}
    };
    for (const auto& [layer,table] : w.c.tables()) {
        if (layer < first || layer >= end) continue;
        auto& site = sites[layer];
        auto prefix = "model.layers."+to_string(layer)+".engram_layer.";
        site.lut.resize(120818);
        download(site.lut.data(),w.get<int>(prefix+"lookup_table",DType::I32,site.lut.size()),
                 site.lut.size()*sizeof(int));
        if (*std::max_element(site.lut.begin(),site.lut.end()) != 92619)
            throw std::runtime_error("Engram vocabulary mismatch");
        std::copy_n(mult[(layer-1)/10],3,site.mult);
        for (size_t h = 0; h < heads; ++h) {
            uint16_t norm[columns];
            download(norm,w.bf(prefix+"lookup_per_head_norms."+to_string(h)+".weight",columns),row_bytes);
            std::transform(norm,norm+columns,site.norm+h*columns,widen);
        }
    }
}

void Memory::add(const Run& r, int layer, const vector<int>& history, float* streams) {
    if (!sites.count(layer)) return;
    prepare(r,layer,history);
    apply(r,layer,streams);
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
        for (int b = 0; b < r.k; ++b) {
            auto hash = [&](int n) {
                int pos = r.pos+b-n;
                int id = pos < 0 ? pad : history[pos];
                return site.lut[id >= int(site.lut.size()) ? pad : id]*site.mult[n];
            };
            auto bigram = hash(0)^hash(1), trigram = bigram^hash(2);
            for (size_t h = 0; h < heads; ++h) {
                size_t row = (h < 8 ? bigram : trigram)%(starts[h+1]-starts[h]);
                requests[b*heads+h] = {layer,h,row};
                indices[b*heads+h] = starts[h]+row;
            }
        }
    },false);
    vector<int> slot(count);
    size_t unique = count;
    r.timed(Profile::engram_io,[&] {
        if (r.k > max_batch) {
            // Collapse repeated n-grams within this table, then gather in
            // file order. Head ranges are disjoint, so the row is a key.
            vector<int> order(count);
            std::iota(order.begin(),order.end(),0);
            std::sort(order.begin(),order.end(),[&](int a,int b){ return indices[a]<indices[b]; });
            vector<Lookup> sorted;
            int64_t last = -1;
            for (int i : order) {
                if (last != indices[i]) sorted.push_back(requests[i]);
                last = indices[i];
                slot[i] = int(sorted.size())-1;
            }
            requests.swap(sorted);
            unique = requests.size();
        } else std::iota(slot.begin(),slot.end(),0);
        for (size_t i = 0; i < unique; i += EngramReader::max_batch)
            io.gather(requests.data()+i,rows.data()+i,std::min(unique-i,EngramReader::max_batch));
    },false);
    auto z = reinterpret_cast<float*>(stage.data());
    r.timed(Profile::engram_compute,[&] {
        for (size_t i = 0; i < count; ++i)
            feature(rows[slot[i]],site.norm+(i%heads)*columns,z+i*columns);
    },false);
    if (r.trace && layer == 1) {
        r.trace("L1.engram_rows",indices.data(),count*sizeof(int64_t));
        r.trace("L1.engram_features",z,r.k*dim*sizeof(float));
    }
    return unique;
}

void Memory::apply(const Run& r, int layer, float* streams) {
    if (r.k < 1 || r.k > capacity || !sites.count(layer)) throw std::invalid_argument("Engram site");
    auto z = reinterpret_cast<float*>(stage.data());
    r.transfer(features.p,z,r.k*dim*sizeof(float),hipMemcpyHostToDevice,r.s);
    r.timed(Profile::engram_compute,[&] {
        auto p = "model.layers."+to_string(layer)+".engram_layer.";
        w.linear(r,p+"value_proj",features.p,value.p,width,dim,true);
        rms(value.p,w.bf(p+"unified_pre_gamma",width),width,width,r.k,r.s,FLT_EPSILON);
        for (int i = 0; i < 4; ++i) {
            auto j = to_string(i);
            w.linear(r,p+"key_projs."+j,features.p,key.p,width,dim,true);
            rms(key.p,w.bf(p+"norm_key."+j+".weight",width),width,width,r.k,r.s,FLT_EPSILON);
            inject(streams,delta.p,key.p,value.p,w.bf(p+"norm_query."+j+".weight",width),
                   w.bf(p+"unified_per_hc_scales."+j,width),i,r.k,r.s);
        }
    });
    if (layer == 1) r.dump("L1.engram_delta",delta.p,4*width);
}
} // namespace hy4::target
