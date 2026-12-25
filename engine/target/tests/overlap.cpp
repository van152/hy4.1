// Exercise production routing, staging and AIO callbacks with delayed DMA,
// distinct stream timelines and small synthetic weights. No ROCm required.
#include "readback.hpp"
#include <atomic>
#include <iostream>

using mock::require;
namespace {
std::atomic<int> gathers{};
std::vector<float> features;
bool shared, fail, corrupt;
int owners(int layer) { return (layer-1)%7+1; } // all nonempty subsets
int owner(int layer, int expert) {
    int mask = owners(layer);
    for (int i = expert%3;; i = (i+1)%3)
        if (mask & (1<<i)) return i == 2 ? -1 : i;
}
}

namespace hy4 {
Shard::Shard(std::string p) : path(std::move(p)) {}
Shard::~Shard() = default;
const std::byte* Shard::read(size_t,size_t n,void* dst,size_t) const {
    std::memset(dst,0,n);
    auto p = static_cast<int*>(dst);
    for (int i = 1; i <= max_batch; ++i) p[i] = i;
    p[0] = 92619;
    p[runtime::pad] = 91804;
    return static_cast<std::byte*>(dst);
}

Catalog::Catalog(const std::string&) {
    auto file = std::make_shared<Shard>("");
    auto add = [&](std::string name,size_t n,DType type) {
        auto& t = tensors_[name];
        t.file = file;
        t.bytes = n;
        t.dtype = type;
    };
    for (int i = 1; i < runtime::layers; ++i) {
        auto p = "model.layers."+std::to_string(i)+".";
        add(p+"mlp.gate.e_score_correction_bias",experts*4,DType::F32);
        if (i%10 != 1 || i > 31) continue;
        p += "engram_layer.";
        add(p+"lookup_table",120818*4,DType::I32);
        for (size_t j = 0; j <= heads; ++j) {
            tables_[i].starts[j] = j*1009;
            if (j < heads)
                add(p+"lookup_per_head_norms."+std::to_string(j)+".weight",row_bytes,DType::BF16);
        }
        add(p+"unified_pre_gamma",target::width*2,DType::BF16);
        for (int j = 0; j < 4; ++j)
            for (auto key : {"norm_key.","norm_query.","unified_per_hc_scales."})
                add(p+key+std::to_string(j)+(key[0]=='n' ? ".weight" : ""),target::width*2,DType::BF16);
    }
}
struct Model::Impl {};
Model::Model(const Catalog&,Budget) {}
Model::~Model() = default;
const Placement& Model::placement() const { throw std::logic_error("no placement"); }
Weight Model::weight(const std::string&,int) const { throw std::logic_error("no weight"); }
View Model::view(const std::string& name,int) const {
    static float bias[experts]{};
    static std::vector<uint16_t> ones(target::width,0x3f80);
    auto src = name.back() == 's' ? static_cast<void*>(bias) : static_cast<void*>(ones.data());
    return {static_cast<const std::byte*>(src),0,0};
}
Pinned::Pinned(size_t n) : ptr_(new std::byte[n]), size_(n) {}
Pinned::~Pinned() { delete[] ptr_; }
struct EngramReader::Impl {};
EngramReader::EngramReader(const Catalog&) {}
EngramReader::~EngramReader() = default;
void EngramReader::gather(const Lookup* r,Row* out,size_t n) {
    ++gathers;
    for (size_t i = 0; i < n; ++i) {
        uint16_t b = 0x3f80+((r[i].row+r[i].layer+i)%128);
        out[i] = {};
        std::memcpy(out[i].data(),&b,2);
        b = 0x3f00;
        std::memcpy(out[i].data()+2,&b,2);
    }
}
namespace target {
void greedy_reduce_rows(const float* x,GreedyKey*,GreedyKey* out,int k,Stream s) {
    s->push([=] {
        for (int i = 0; i < k; ++i) {
            auto row = x+i*vocab;
            int best = host_best(row,vocab);
            uint32_t word;
            std::memcpy(&word,row+best,4);
            out[i] = greedy_key(word,best+int(corrupt));
        }
    });
}
void Weights::linear(const Run& r,const string& name,const float* x,float*,int,int,bool) const {
    if (name.find("value_proj") != string::npos) {
        int count = dim*r.k;
        r.s->push([=]{ ::features.insert(::features.end(),x,x+count); });
    }
}
void rms(float*,BF,int,int,int,Stream,float,const float*) {}
void inject(float*,float*,const float*,const float*,BF,BF,int,int,Stream) {}
}

static void shard(const Plan& plan,MoE p,int scale) {
    for (size_t i = 0; i < plan.jobs.size(); ++i) {
        const auto& j = p.jobs[i];
        require(j.count == plan.batch && j.expert == plan.jobs[i].expert,"split or stale panel");
        for (int t = 0; t < plan.batch; ++t)
            require(j.route[t] == routes*t+j.expert && p.gains[j.route[t]] > 0,"bad route");
    }
    for (int i = 0; i < plan.batch*dim; ++i) p.out[i] = scale*p.x[i];
}
void gpu_moe(const Plan& plan,MoE p,hipStream_t s) {
    s->push([=]{ shard(plan,p,1<<s->device); });
}
void cpu_moe(const Plan& plan,MoE p) {
    require(shared && mock::pending,"shared must be queued before cold work");
    if (fail) throw std::runtime_error("fault");
    shard(plan,p,4);
}
void add_shard(const float* x,float* out,int k,hipStream_t s) {
    s->push([=]{ for (int i = 0; i < k*dim; ++i) out[i] += x[i]; });
}
}

void head_return(hy4::target::Stream s) {
    using namespace hy4::target;
    constexpr int k = hy4::max_batch;
    std::vector<float> logits(k*vocab);
    std::vector<int> expected;
    for (int i = 0; i < k; ++i) {
        expected.push_back(i+5);
        logits[i*vocab+i+5] = logits[i*vocab+2000] = 1.f;
    }
    for (auto mode : {GreedyMode::device,GreedyMode::host,GreedyMode::check}) {
        HeadReadback head(mode);
        StepStats stats;
        Run r{0,k,s,nullptr,{},&stats};
        std::vector<int> ids;
        auto full = head.read(r,logits.data(),&ids);
        size_t bytes = (mode == GreedyMode::device ? 0 : logits.size()*4)
                     + (mode == GreedyMode::host ? 0 : k*sizeof(GreedyKey));
        require(ids == expected && stats.bytes == bytes && stats.head_bytes == bytes,"head packet");
        require(mode == GreedyMode::device ? full.empty() : full == logits,"full toggle");
        require(head.read(r,logits.data(),nullptr) == logits,"sampling fallback");
        if (mode == GreedyMode::check) {
            corrupt = true;
            try {
                head.read(r,logits.data(),&ids);
                throw std::logic_error("missed corrupt packet");
            } catch (const std::runtime_error& e) {
                require(std::string(e.what()) == "device/host argmax mismatch","wrong mismatch");
            }
            corrupt = false;
        }
    }
}

int main() try {
    using namespace hy4;
    using namespace hy4::target;
    Catalog c("");
    Model m(c);
    Queue q(0);
    head_return(q.s);
    Memory memory({c,m});
    static Expert weight{};
    bool overlap = false;
    Routing routing({c,m},[](int l,int e) {
        return Resident{owner(l,e),{weight.gu,weight.gu_scale,weight.down,weight.down_scale}};
    },[&](int,int,int,const int*,const float*) {
        require(shared == overlap,"wrong shared issue point");
    });
    std::vector<float> packet(max_batch*(experts+dim)), merged(max_batch*dim);
    for (int k = 1; k <= max_batch; ++k) {
        auto execute = [&](bool enabled) {
            overlap = enabled;
            mock::joins = mock::waits = gathers = 0;
            features.clear();
            StepStats stats;
            Run r{0,k,q.s,nullptr,{},&stats,enabled};
            std::vector<int> ids(k,k);
            memory.prefetch(r,ids);
            int retired = 0;
            for (int l = 1; l < layers; ++l) {
                memory.add(r,l,ids,nullptr);
                q.s->push([&,l]{
                    std::fill_n(packet.data(),k*experts,0.f);
                    std::fill_n(packet.data()+k*experts,k*dim,float(l));
                });
                shared = false;
                routing.apply(r,l,packet.data(),merged.data(),[&]{
                    require(!shared,"duplicate shared");
                    shared = true;
                    q.s->push([&]{ ++retired; });
                });
                q.s->push([&,l]{
                    require(retired == l,"shared not joined");
                    for (int i = 0; i < k*dim; ++i)
                        require(merged[i] == owners(l)*l,"shard not joined");
                });
            }
            sync(q.s);
            require(!mock::pending && int(features.size()) == 4*k*dim,"unretired work");
            require(gathers == 4*((k+3)/4),"duplicate AIO");
            require(enabled ? mock::joins && mock::waits : !mock::joins && !mock::waits,"wrong fences");
            return features;
        };
        auto ref = execute(false);
        require(execute(true) == ref,"stale Engram features");
    }
    fail = true;
    try {
        shared = false;
        routing.apply({0,8,q.s,nullptr,{},nullptr,true},7,packet.data(),merged.data(),[]{ shared=true; });
        throw std::logic_error("missed injected failure");
    } catch (const std::runtime_error& e) {
        require(std::string(e.what()) == "fault","wrong exception");
        routing.drain(q.s);
    }
    require(!mock::pending && !mock::current,"failed append leaked work");
    std::cout << "head return, 41 layers x K1..8 overlap, AIO and failure drain PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
