// CPU-only regression: run the same address list through grouped prefill
// and independent decode batches, comparing all live values, not just top-1.
#include "../kernels/moe.hpp"
#include <cassert>
#include <cstring>
#include <random>

using namespace hy4;

namespace {
bool stress = false;
constexpr int batch = 113;
constexpr int hits[] = {113,97,25,24,23,17,16,9,8,7,6,5,4,3,2,1};
constexpr int count = sizeof(hits)/sizeof(hits[0]);
using Bytes = std::vector<uint8_t>;

Bytes weights(GQuant t, std::mt19937& rng) {
    const int size = gq_block_bytes(t);
    Bytes data(count*gq_tensor_bytes(t));
    for (size_t off = 0; off < data.size(); off += size) {
        auto b = data.data()+off;
        for (int i = 0; i < size; ++i) b[i] = uint8_t(rng());
        // Finite FP16 scales, including subnormals. Remaining scales and
        // the low/high bit planes use different data for every expert.
        auto scale = [&](int i) {
            uint16_t h = 1 + rng()%0x1800;
            std::memcpy(b+i,&h,2);
        };
        if (t == GQuant::Q2_K) { scale(80); scale(82); }
        if (t == GQuant::Q3_K) scale(108);
        if (t == GQuant::IQ4_XS || t == GQuant::Q4_K) scale(0);
        if (t == GQuant::Q4_K) scale(2);
    }
    return data;
}

void check(GQuant gt, GQuant dt) {
    std::mt19937 rng(771);
    auto g = weights(gt,rng), u = weights(gt,rng), d = weights(dt,rng);
    QuantExpertView views[count];
    int ids[batch*routes]{};
    uint16_t mask[batch]{};
    std::vector<float> x(batch*dim), gains(batch*routes);
    for (auto& v : x) v = float(int(rng()%2048)-1024)/1024.f;
    std::vector<Job> jobs;
    std::vector<int> offsets{0};
    for (int e = 0; e < routes; ++e) {
        if (e < count) views[e] = {g.data()+e*gq_tensor_bytes(gt),
                                   u.data()+e*gq_tensor_bytes(gt),
                                   d.data()+e*gq_tensor_bytes(dt)};
        for (int t = 0; t < batch; ++t) {
            int slot = (e+5*t)%routes, r = t*routes+slot;
            ids[r] = e;
            if (e >= count || t >= hits[e]) continue;
            gains[r] = float(1+rng()%127)/512.f;
            mask[t] |= uint16_t(1u<<slot);
            if (t%max_batch == 0) jobs.push_back({e,0,{}});
            Job& j = jobs.back();
            j.route[j.count++] = r;
        }
        offsets.push_back(int(jobs.size()));
    }
    offsets.push_back(int(jobs.size())); // empty group in the final partial wave
    std::vector<float> mid(batch*routes*dim), part(mid.size()), out(batch*dim);
    MoE m{nullptr,jobs.data(),x.data(),gains.data(),mid.data(),part.data(),out.data()};
    m.qviews = views;
    m.qtype[0] = m.qtype[1] = uint8_t(gt);
    m.qtype[2] = uint8_t(dt);
    cpu_grouped_q(m,offsets,mask,batch);
    std::vector<float> mm(max_batch*routes*dim), pp(mm.size()), yy(max_batch*dim);
    for (int t = 0; t < batch; t += max_batch) {
        int n = std::min(max_batch,batch-t);
        Plan plan(n,ids+t*routes,nullptr,gains.data()+t*routes);
        MoE small = m;
        small.jobs = plan.jobs.data();
        small.x += t*dim;
        small.gains += t*routes;
        small.mid = mm.data(); small.part = pp.data(); small.out = yy.data();
        cpu_moe_q(plan,small);
        assert(!std::memcmp(out.data()+t*dim,yy.data(),n*dim*sizeof(float)));
        for (int i = 0; i < n*routes; ++i) if (small.gains[i]) {
            int offset = (t*routes+i)*dim;
            // Only the grouped path with >2 activations stores striped mid.
            // Check all eight lanes of every vector against ordinary decode.
            const bool striped = hits[ids[t*routes+i]] > 2;
            for (int col = 0; col < dim; col += 8) {
                int src = striped ? (col/8%4)*(dim/4)+(col/32)*8 : col;
                assert(!std::memcmp(mid.data()+offset+src,mm.data()+i*dim+col,8*sizeof(float)));
            }
            assert(!std::memcmp(part.data()+offset,pp.data()+i*dim,dim*sizeof(float)));
        }
    }
    if (stress) {
        // Repeat the exact buffer handoff, not just the final argmax. Keep
        // the first buffers immutable after their independent decode check.
        std::vector<float> m2(mid.size()), p2(part.size()), y2(out.size());
        m.mid = m2.data(); m.part = p2.data(); m.out = y2.data();
        for (int run = 0; run < 150; ++run) {
            cpu_grouped_q(m,offsets,mask,batch);
            assert(!std::memcmp(out.data(),y2.data(),out.size()*sizeof(float)));
            for (auto& job : jobs) for (int b = 0; b < job.count; ++b) {
                int off = job.route[b]*dim;
                assert(!std::memcmp(mid.data()+off,m2.data()+off,dim*sizeof(float)));
                assert(!std::memcmp(part.data()+off,p2.data()+off,dim*sizeof(float)));
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    stress = argc == 2 && !std::strcmp(argv[1],"--stress");
    if (argc > 1 && !stress) return 2;
    using Q = GQuant;
    check(Q::Q2_K,Q::Q2_K);
    check(Q::Q2_K,Q::Q3_K);
    check(Q::Q3_K,Q::Q3_K);
    check(Q::Q3_K,Q::Q2_K);
    check(Q::IQ4_XS,Q::Q3_K);
    check(Q::IQ4_XS,Q::IQ4_XS);
    check(Q::Q3_K,Q::IQ4_XS);
    check(Q::Q3_K,Q::Q4_K);
}
