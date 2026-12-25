#include "bench.hpp"

namespace bench {
namespace {
// Independent exponent/mantissa reference (positive finite codes 0..126).
float e4(unsigned code) {
    int exp = (code>>3)&15, mant = code&7;
    if (exp == 15 && mant == 7) return NAN;
    float v = std::ldexp(float(exp ? 8+mant : mant),std::max(1,exp)-10);
    return (code&128) ? -v : v;
}

} // namespace

void round_ref(float* x, int width) {
    float table[127];
    for (int i = 0; i <= 126; ++i) table[i] = e4(i);
    float a = 0;
    for (int i = 0; i < width; ++i) a = std::max(a,std::abs(x[i]));
    if (!a) return;
    float scale = a/448.f;
    for (int i = 0; i < width; ++i) {
        float y = std::min(448.f,std::abs(x[i])/scale);
        int code = std::lower_bound(table,table+127,y)-table;
        if (code > 0) {
            float lo = y-table[code-1], hi = table[code]-y;
            if (lo < hi || (lo == hi && (code&1))) --code;
        }
        x[i] = std::copysign(table[code]*scale,x[i]);
    }
}

namespace {
void fp8_edges() {
    // Distinct powers of two across both block axes; exercise both NaN codes too.
    vector<uint8_t> w(256*256);
    vector<uint16_t> s{0x3f80,0x4000,0x3f00,0x4080};
    F x(256);
    x[0] = 1.f;
    x[129] = -1.f;
    for (int r = 0; r < 256; ++r) {
        w[r*256] = r;
        w[r*256+129] = 0x38;
    }
    Buffer<uint8_t> dw(w);
    Buffer<uint16_t> ds(s);
    Buffer<> dx(x), out(256);
    fp8_linear({dw.p,ds.p,256,256},dx.p,out.p,1,stream);
    HIP(hipStreamSynchronize(stream));
    auto actual = out.get();
    for (int i = 0; i < 256; ++i) {
        float ref = i < 128 ? e4(i)-2.f : e4(i)*.5f-4.f;
        if (std::isnan(ref) ? !std::isnan(actual[i]) : ref != actual[i])
            throw std::runtime_error("E4M3FN code "+std::to_string(i));
    }
    F edge(384); // scale=1 in first two groups; final group all zero
    edge[127] = 448.f;
    edge[255] = -448.f;
    for (int i = 0; i < 126; ++i) {
        edge[i] = .5f*(e4(i)+e4(i+1));
        edge[128+i] = -edge[i];
    }
    Buffer<> data(edge);
    fp8_roundtrip(data.p,data.p,3,stream);
    HIP(hipStreamSynchronize(stream));
    for (int i = 0; i < 384; i += 128) round_ref(edge.data()+i,128);
    if (edge != data.get()) throw std::runtime_error("E4M3 midpoint rounding");
}

F project(const Manifest& m, const string& name, int rows, int cols, const F& x) {
    int k = int(x.size()/cols);
    auto w = m.load<uint8_t>(name,rows*cols);
    auto s = m.load<uint16_t>(name+"_s",(rows/128)*(cols/128));
    Buffer<uint8_t> dw(w);
    Buffer<uint16_t> ds(s);
    Buffer<> dx(x), rounded(x.size()), y(k*rows);
    Linear linear{dw.p,ds.p,rows,cols};
    F q = x;
    for (size_t i = 0; i < q.size(); i += 128) round_ref(q.data()+i,128);
    fp8_roundtrip(dx.p,rounded.p,x.size()/128,stream);
    HIP(hipStreamSynchronize(stream));
    if (q != rounded.get()) throw std::runtime_error("activation E4M3 mismatch: "+name);
    F ref(k*rows);
    float table[256];
    for (int i = 0; i < 256; ++i) table[i] = e4(i);
    #pragma omp parallel for
    for (int j = 0; j < k*rows; ++j) {
        int row = j%rows;
        double sum = 0;
        for (int g = 0; g < cols/128; ++g) {
            double dot = 0;
            for (int d = g*128; d < (g+1)*128; ++d)
                dot += double(table[w[row*cols+d]])*q[j/rows*cols+d];
            sum += dot*bf16(s[(row/128)*(cols/128)+g]);
        }
        ref[j] = sum;
    }
    auto t = timed(w.size()+2*s.size(),[&] {
        fp8_roundtrip(dx.p,rounded.p,x.size()/128,stream);
        fp8_linear(linear,rounded.p,y.p,k,stream);
    },8);
    auto out = y.get();
    report("fp8_"+name+"_k"+std::to_string(k),t,out,ref);
    return out;
}

vector<uint16_t> cache(int n) {
    auto x = random(n*576,1.73f);
    vector<uint16_t> v(x.size());
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t u;
        std::memcpy(&u,&x[i],4);
        v[i] = u>>16;
    }
    return v;
}

// Deliberately expand all selected per-head K,V on CPU instead of repeating
// the two absorbed GEMVs. Independent check of matrix orientation and scaling.
F expanded(const vector<uint16_t>& weights, const vector<uint16_t>& kv,
           const F& q, const F& gate, const F& sinks, const vector<int>& ids) {
    int n = ids.size(), heads = sinks.size();
    F w(weights.size()), latent(n*576), out(q.size());
    for (size_t i = 0; i < w.size(); ++i) w[i] = bf16(weights[i]);
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < 576; ++d) latent[i*576+d] = bf16(kv[ids[i]*576+d]);
    #pragma omp parallel for
    for (int h = 0; h < heads; ++h) {
        vector<double> logits(n), values(n*256);
        double peak = sinks[h];
        for (int i = 0; i < n; ++i) {
            auto c = latent.data()+i*576;
            double score = 0;
            for (int d = 0; d < 448; ++d) {
                auto row = w.data()+(h*448+d)*512;
                double a = 0;
                #pragma omp simd reduction(+:a)
                for (int j = 0; j < 512; ++j) a += double(c[j])*row[j];
                if (d < 192) score += q[h*256+d]*a;
                else values[i*256+d-192] = a;
            }
            for (int d = 0; d < 64; ++d) score += double(q[h*256+192+d])*c[512+d];
            logits[i] = score/std::sqrt(256.);
            peak = std::max(peak,logits[i]);
        }
        double denom = std::exp(sinks[h]-peak), v[256]{};
        for (int i = 0; i < n; ++i) {
            double prob = std::exp(logits[i]-peak);
            denom += prob;
            for (int d = 0; d < 256; ++d) v[d] += prob*values[i*256+d];
        }
        for (int d = 0; d < 256; ++d)
            out[h*256+d] = v[d]/denom/(1.+std::exp(-double(gate[h*256+d])));
    }
    return out;
}

void decode(const Manifest& m, const vector<int>& ids, bool sparse) {
    int h = sparse ? 32 : 64, length = sparse ? dsa_tokens : 737;
    int cap = sparse ? length : 512, splits = sparse ? 32 : 8;
    string name = std::to_string(h);
    auto kv = cache(cap);
    auto w = m.load<uint16_t>("kv"+name,h*448*512);
    auto sink = m.load<float>("sink"+name,h);
    auto q = project(m,"q_b_proj"+name,h*256,1024,random(1024,1.73f));
    project(m,"q_b_proj"+name,h*256,1024,random(8*1024,1.73f));
    auto gate = project(m,"linear_gate"+name,h*256,3072,random(3072,1.73f));
    for (int head = 0; head < h; ++head) {
        auto r = q.data()+head*256+192;
        for (int d = 0; d < 32; ++d) {
            double angle = (length-1)*std::pow(sparse ? 1.e7 : 1.e4,-d/32.);
            double a = r[d], b = r[d+32];
            r[d] = a*std::cos(angle)-b*std::sin(angle);
            r[d+32] = b*std::cos(angle)+a*std::sin(angle);
        }
    }
    Buffer<uint16_t> dw(w), dk(kv);
    Buffer<> dq(q), dg(gate), ds(sink), absorbed(h*576), parts(h*splits*514),
             context(h*512), y(h*256);
    Buffer<int> di(ids);
    MLA p{dw.p,{dk.p,KVFormat::bf16,cap},dq.p,dg.p,ds.p,sparse?di.p:nullptr,h,length,
          absorbed.p,parts.p,context.p,y.p};
    vector<int> selected;
    if (sparse) {
        for (int id : ids) if (id >= 0) selected.push_back(id);
    } else {
        for (int i = length-512; i < length; ++i) selected.push_back(i%cap);
    }
    auto ref = expanded(w,kv,q,gate,sink,selected);
    // Logical payload, not expanded KV traffic: shared cache counted once.
    size_t bytes = 2*(w.size()+selected.size()*576)+4*(q.size()*3+h+(sparse ? 2048 : 0));
    auto t = timed(bytes,[&]{mla(p,stream);},8);
    auto out = y.get();
    report(sparse ? "mla_dsa2047" : "mla_swa512",t,out,ref);
    project(m,"o_proj"+name,3072,h*256,out);

    // A short sequence stresses entirely masked splits, unfilled windows,
    // and the sink mass that a long sequence could otherwise hide.
    p.length = 3;
    if (sparse) {
        vector<int> short_ids(2048,-1);
        for (int i = 0; i < 3; ++i) short_ids[2044+i] = i;
        di.put(short_ids.data());
    }
    auto short_ref = expanded(w,kv,q,gate,sink,{0,1,2});
    auto st = timed(2*(w.size()+3*576)+4*(q.size()*3+h+(sparse ? 2048 : 0)),
                    [&]{mla(p,stream);},4);
    report(sparse ? "mla_dsa3" : "mla_swa3",st,y.get(),short_ref);
}
} // namespace

void attention(const Manifest& m, const vector<int>& ids) {
    fp8_edges();
    decode(m,ids,true);
    decode(m,ids,false);
}
} // namespace bench
