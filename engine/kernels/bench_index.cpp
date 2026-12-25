#include "bench.hpp"
#include <numeric>

namespace bench {
void ihc(const Manifest& m) {
    constexpr int hidden = 3072, width = 4*hidden;
    auto fn = m.load<float>("fn",8*width);
    auto base = m.load<float>("base",8), scale = m.load<float>("scale",2);
    Buffer<> df(fn), db(base), ds(scale);
    for (int batch : {1,8}) {
        auto x = random(batch*width), branch = random(batch*hidden);
        Buffer<> dx(x), dbra(branch), scratch(batch*9*32), post(batch*4),
                 mixed(batch*hidden), result(batch*width);
        HC p{df.p,db.p,ds.p,dx.p,scratch.p,post.p,mixed.p};
        F y(batch*width), z(batch*hidden), r(batch*4);
        for (int b = 0; b < batch; ++b) {
            double ss = 0;
            for (int i = 0; i < width; ++i) ss += std::pow(double(x[b*width+i]),2);
            double rms = std::sqrt(ss/width+1e-5);
            for (int j = 0; j < 8; ++j) {
                double d = 0;
                for (int i = 0; i < width; ++i) d += double(fn[j*width+i])*x[b*width+i];
                double c = (j < 4 ? 1. : 2.)/(1.+std::exp(-(d/rms*scale[j/4]+base[j])))+1e-6;
                if (j >= 4) r[b*4+j-4] = c;
                for (int i = 0; i < hidden; ++i) {
                    int idx = (b*4+j%4)*hidden+i;
                    if (j < 4) z[b*hidden+i] += c*x[idx];
                    else y[idx] = x[idx]+c*branch[b*hidden+i];
                }
            }
        }
        // Measure the two call sites around an externally supplied sublayer.
        size_t bytes = 4*(fn.size()+10+x.size()+branch.size()+y.size()+z.size()+r.size());
        auto t = timed(bytes,[&] {
            hc_pre(p,batch,stream);
            hc_post(p,dbra.p,result.p,batch,stream);
        },32);
        auto got = result.get(), m0 = mixed.get(), p0 = post.get();
        y.insert(y.end(),z.begin(),z.end());
        y.insert(y.end(),r.begin(),r.end());
        got.insert(got.end(),m0.begin(),m0.end());
        got.insert(got.end(),p0.begin(),p0.end());
        report("ihc_k"+std::to_string(batch),t,got,y);
    }
}

namespace {
F pool_ref(const Pool& p, int n) {
    F result(n*128);
    #pragma omp parallel for
    for (int g = 0; g < n; ++g) {
        double ss = 0, tmp[128];
        for (int r = 0; r < 128; ++r) {
            double v[4]{}, logits[4]{};
            for (int j = 0; j < 4; ++j) {
                logits[j] = p.ape[j*128+r];
                for (int d = 0; d < 128; ++d) {
                    double x = p.keys[(g*4+j)*128+d];
                    logits[j] += x*p.gate[r*128+d];
                    v[j] += x*p.value[r*128+d];
                }
            }
            double maxval = *std::max_element(logits,logits+4), a = 0, b = 0;
            for (int j = 0; j < 4; ++j) {
                double w = std::exp(logits[j]-maxval);
                a += w*v[j];
                b += w;
            }
            tmp[r] = a/b;
            ss += tmp[r]*tmp[r];
        }
        auto y = result.data()+g*128;
        for (int d = 0; d < 128; ++d)
            y[d] = tmp[d]*p.norm[d]/std::sqrt(ss/128+1e-5);
        for (int d = 0; d < 32; ++d) {
            double a = y[64+d], b = y[96+d];
            auto cs = p.cos_sin+g*64;
            y[64+d] = a*cs[d]-b*cs[d+32];
            y[96+d] = b*cs[d]+a*cs[d+32];
        }
    }
    return result;
}

F score_ref(const F& q, const F& weights, const F& keys) {
    int n = int(keys.size()/128);
    F scores(n);
    #pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        double s = 0;
        for (int h = 0; h < 16; ++h) {
            double dot = 0;
            for (int d = 0; d < 128; ++d) dot += double(q[h*128+d])*keys[i*128+d];
            s += weights[h]*std::max(dot,0.);
        }
        scores[i] = s/std::sqrt(2048.);
    }
    return scores;
}

void check_ids(int tokens, const F& scores, const vector<int>& ids) {
    int prior = (tokens-1)/4;
    vector<int> order(prior);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return scores[a] > scores[b];});
    order.resize(std::min(511, prior));
    std::sort(order.begin(),order.end());
    vector<int> ref(2048,-1);
    for (int j = 0; j < int(order.size()); ++j)
        for (int t = 0; t < 4; ++t) ref[j*4+t] = order[j]*4+t;
    for (int t = prior*4; t < tokens; ++t) ref[2044+t%4] = t;
    if (ids != ref) throw std::runtime_error("index top-k/causal padding mismatch at "+std::to_string(tokens));
}
} // namespace

vector<int> indexer(const Manifest& m) {
    auto v = m.load<float>("key_value_projection.weight",128*128);
    auto g = m.load<float>("key_gate_projection.weight",128*128);
    auto a = m.load<float>("intra_group_ape",4*128);
    auto w = m.load<float>("key_norm.weight",128);
    constexpr int n = 4096;
    auto x = random(n*4*128,1.73f), q = random(16*128), h = random(16);
    F cs(n*64);
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < 32; ++d) {
            double angle = 4*i*std::pow(1e7,-d/32.);
            cs[i*64+d] = std::cos(angle);
            cs[i*64+d+32] = std::sin(angle);
        }
    auto ref = pool_ref({v.data(),g.data(),a.data(),w.data(),x.data(),cs.data(),nullptr},n);
    Buffer<> dv(v), dg(g), da(a), dw(w), dx(x), dc(cs), dk(ref.size());
    Pool p{dv.p,dg.p,da.p,dw.p,dx.p,dc.p,dk.p};
    for (int groups : {1,n}) {
        size_t bytes = 4*(v.size()+g.size()+a.size()+w.size()+groups*(512+64+128));
        auto t = timed(bytes,[&]{pool_keys(p,groups,stream);},groups==1 ? 32 : 2);
        auto got = dk.get();
        got.resize(groups*128);
        report("index_pool_g"+std::to_string(groups),t,got,F(ref.begin(),ref.begin()+groups*128));
    }

    Buffer<> dq(q), dh(h), ds(n);
    Buffer<int> di(2048);
    auto scores = score_ref(q,h,ref);
    constexpr int tokens = dsa_tokens;
    auto t = timed(4*(ref.size()+q.size()+h.size()+n+2048),
                   [&]{select_keys(dq.p,dh.p,dk.p,tokens,ds.p,di.p,stream);},8);
    auto ids = di.get();
    check_ids(tokens,scores,ids);
    report("index_score_select_t16387",t,ds.get(),scores);

    // Equal scores force stable selection at the cutoff. Include exact group ends.
    HIP(hipMemset(dh.p,0,h.size()*4));
    for (int count : {1,2,4,5,2048,2049,2050,16384}) {
        select_keys(dq.p,dh.p,dk.p,count,ds.p,di.p,stream);
        HIP(hipStreamSynchronize(stream));
        check_ids(count,F(n),di.get());
    }
    // Maximum model context: check selection and score bandwidth independently
    // of the incremental cache build. Keep the downstream input seed stable.
    constexpr int limit = 1 << 20, groups = limit/4-1;
    auto saved = rng;
    auto keys = random(size_t(groups)*128,1.73f);
    rng = saved;
    dh.put(h.data());
    Buffer<> all(keys), values(groups);
    Buffer<Selection> scratch(1);
    auto truth = score_ref(q,h,keys);
    auto full = timed(4*(keys.size()+q.size()+h.size()+groups+2048),[&] {
        select_keys(dq.p,dh.p,all.p,limit,values.p,di.p,stream,scratch.p);
    });
    check_ids(limit,truth,di.get());
    report("index_score_select_t1048576",full,values.get(),truth);
    HIP(hipMemset(dh.p,0,h.size()*4));
    select_keys(dq.p,dh.p,all.p,limit,values.p,di.p,stream,scratch.p);
    HIP(hipStreamSynchronize(stream));
    check_ids(limit,F(groups),di.get());
    return ids;
}
} // namespace bench
