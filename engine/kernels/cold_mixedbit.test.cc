// c++ -O3 -std=c++17 -ffp-contract=off -mavx2 -mfma -fopenmp cold_mixedbit.{cpp,pack.cc,test.cc} moe_avx2.cpp -o build/test-cold
#include "cold_mixedbit.hpp"
#ifdef HY4_REFINEMENT
#include "cold_mixedbit.refine.hpp"
namespace hy4::cold::refine {
static const Streams* inject = nullptr;
const Streams* prepare(const std::vector<Job>&, const View*) { return inject; }
}
#endif

#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <immintrin.h>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

// Optional --bench CSV: compile the baseline cold_mixedbit.cpp separately
// with -Dmoe=before_moe -Dvalidate=before_validate -Ddequant=before_dequant
// -Dexpand=before_expand -DLayer=BeforeLayer. Link that object into the test
// with -DHY4_PAIRED=54 (timed rounds). Never link it into the engine.
#ifdef HY4_PAIRED
namespace hy4::cold { void before_moe(const Plan&, const View*, MoE); }
static_assert(HY4_PAIRED > 0 && HY4_PAIRED%6 == 0);
#endif

namespace {
using namespace hy4;
namespace c = hy4::cold;
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
template<class F> void rejects(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("missing rejection");
}
uint32_t le(const uint8_t* p, int n = 2) {
    uint32_t x = 0;
    for (int j = n-1; j >= 0; --j) x = x*256+p[j];
    return x;
}
float bf(unsigned x) {
    x <<= 16;
    float f;
    std::memcpy(&f,&x,4);
    return f;
}

void packets() {
#ifdef _WIN32
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    size_t page = info.dwPageSize;
    auto buf = (uint8_t*)VirtualAlloc(nullptr,2*page,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
    DWORD old;
    check(buf && VirtualProtect(buf+page,page,PAGE_NOACCESS,&old),"protect");
#else
    size_t page = sysconf(_SC_PAGESIZE);
    auto buf = (uint8_t*)mmap(nullptr,2*page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    check(buf != MAP_FAILED && mprotect(buf+page,page,PROT_NONE)==0,"protect");
#endif
    for (int b : {2,3,4}) {
        int mask = (1<<b)-1;
        uint8_t* p = buf+page-16*b;
        for (int z = b==4 ? 8 : 0; z <= (b==4 ? 8 : mask); ++z)
            for (int base = 0; base <= mask; ++base) {
                std::memset(p,0,16*b);
                float out[128], ref[128];
                for (int i = 0; i < 128; ++i) {
                    int v = (base+i*7+i/8*3)&mask;
                    for (int k = 0; k < b; ++k)
                        p[(b*i+k)/8] |= ((v>>k)&1)<<((b*i+k)%8);
                    ref[i] = float(v-z)*bf(0x3eab);
                }
                c::dequant(b,p,0x3eab,z,out);
                check(!std::memcmp(ref,out,sizeof(ref)),"AVX packet/guard page");
            }
    }
#ifdef _WIN32
    VirtualFree(buf,0,MEM_RELEASE);
#else
    munmap(buf,2*page);
#endif
}

int code(const uint8_t* p, int bits, int i) {
    int x = 0;
    for (int k = 0; k < bits; ++k) {
        int pos = bits*i+k;
        x |= ((p[pos/8]>>(pos%8))&1)<<k;
    }
    return x;
}

// Scalar, no shared unpack helpers. Keep 8 independent lane histories exactly
// as in the teacher; a conventional left-to-right sum is not a bit oracle.
void reference(const c::View& v, bool down, int m, const float* x, float* dst) {
    for (int i = 0; i < 3; ++i) {
        const auto& bank = v.banks[3*down+i];
        const int bits = i+2;
        for (int j = 0; j < bank.rows; ++j) {
            float result[2][8]{};
            for (int u = 0; u < 2-down; ++u) {
                float acc[8][8]{};
                for (int g = 0; g < 12; ++g) {
                    int k = ((2-down)*j+u)*12+g;
                    int z = bits==4 ? 8 : bank.zeros[k];
                    auto src = bank.codes+k*16*bits;
                    float s = bf(le(bank.scales+2*k));
                    float group[8][8]{}, decoded[128];
                    c::dequant(bits,src,le(bank.scales+2*k),z,decoded);
                    for (int idx = 0; idx < 128; ++idx) {
                        int lane = idx%8;
                        float w = float(code(src,bits,idx)-z);
                        check(w*s == decoded[idx],"dequant");
                        for (int t = 0; t < m; ++t) {
                            auto a = x[t*dim*(down ? routes : 1)+128*g+idx];
                            group[t][lane] = std::fma(w,a,group[t][lane]);
                        }
                    }
                    for (int t = 0; t < m; ++t)
                        for (int l = 0; l < 8; ++l)
                            acc[t][l] = std::fma(group[t][l],s,acc[t][l]);
                }
                for (int t = 0; t < m; ++t) {
                    const auto a = acc[t];
                    result[u][t] = ((a[0]+a[4])+(a[2]+a[6]))+((a[1]+a[5])+(a[3]+a[7]));
                }
            }
            for (int t = 0; t < m; ++t) {
                float a = result[0][t], gate = std::min(10.f,a);
                dst[t*routes*dim+le(bank.ids+2*j)] = down ? a :
                    gate/(1.f+std::exp(-gate))*std::clamp(result[1][t],-10.f,10.f);
            }
        }
    }
}

struct Scratch {
    std::vector<float> mid, part, out, rounded;
    Scratch(int m) : mid(m*routes*dim), part(mid.size()), out(m*dim), rounded(out.size()) {}
    void compare(const Scratch& b) const {
        for (auto pair : {std::pair(&mid,&b.mid),std::pair(&part,&b.part),std::pair(&out,&b.out)})
            check(!std::memcmp(pair.first->data(),pair.second->data(),pair.first->size()*4),
                  pair.first==&mid ? "GU mismatch" : pair.first==&part ? "D mismatch" : "combine mismatch");
    }
};

void round_row(float* row) {
    float peak = 0;
    for (int i = 0; i < dim; ++i) peak = std::max(peak,std::abs(row[i]));
    float scale = peak ? peak/448.f : 1.f;
    for (int i = 0; i < dim; ++i) {
        float a = std::min(std::abs(row[i])/scale,448.f);
        int exp = a > 0 ? std::max(-6,std::ilogb(a)) : -6;
        float step = std::ldexp(1.f,exp-3);
        row[i] = std::copysign(std::nearbyint(a/step)*step*scale,row[i]);
    }
}

void parity(const Expert& raw, c::View mixed, c::View identity) {
#ifdef HY4_REFINEMENT
    auto patch = std::make_unique<c::refine::Record>();
    const auto n = c::refine::encode(raw,mixed,*patch);
    auto streams = c::refine::validate(mixed,*patch,n);
    rejects([&]{ c::refine::validate(mixed,*patch,n-1); });
    rejects([&]{ c::refine::validate(mixed,*patch,n+1); });
    auto crc = c::refine::crc(patch->data,n);
    auto& width = patch->data[le(patch->data,4)+2];
    auto saved = width;
    width = 5;
    rejects([&]{ c::refine::validate(mixed,*patch,n); });
    check(crc!=c::refine::crc(patch->data,n),"undetected residual damage");
    width = saved;
#endif
    std::mt19937 rng(843);
    for (int m = 1; m <= 8; ++m) {
        std::array<int,experts> slots;
        slots.fill(-1);
        slots[0] = 0;
        std::vector<int> ids(m*routes);
        std::vector<float> x(m*dim), gains(ids.size());
        for (auto& v : x) v = (int(rng()%20001)-10000)*.00013f;
        for (int r = 0; r < m*routes; ++r) {
            ids[r] = r%routes;
            gains[r] = (rng()%100)*.011f;
        }
        Plan plan(m,ids.data(),slots.data());
        auto args = [&](Scratch& y, bool rounded = false) {
            return MoE{&raw,plan.jobs.data(),x.data(),gains.data(),y.mid.data(),y.part.data(),
                       y.out.data(),rounded ? y.rounded.data() : nullptr};
        };
        Scratch ref(m), y(m);
        auto poison = [](Scratch& s) {
            std::fill(s.part.begin(),s.part.end(),123.f);
            std::fill(s.mid.begin(),s.mid.end(),-45.f);
        };
        for (bool qdq : {false,true}) {
            poison(ref);
            auto input = x;
            if (qdq) for (int t = 0; t < m; ++t) round_row(input.data()+t*dim);
            reference(mixed,false,m,input.data(),ref.mid.data());
            if (qdq) for (int t = 0; t < m; ++t) round_row(ref.mid.data()+t*routes*dim);
            reference(mixed,true,m,ref.mid.data(),ref.part.data());
            for (int t = 0; t < m; ++t)
                for (int i = 0; i < dim; ++i)
                    ref.out[t*dim+i] = 0.f+gains[t*routes]*ref.part[t*routes*dim+i];
            poison(y);
            c::moe(plan,&mixed,args(y,qdq));
            ref.compare(y);
            Scratch w(m);
            poison(w);
            cpu_moe(plan,args(w,qdq));
            c::moe(plan,&identity,args(y,qdq));
            w.compare(y);
#ifdef HY4_REFINEMENT
            poison(y);
            c::refine::inject = &streams;
            c::moe(plan,&mixed,args(y,qdq));
            c::refine::inject = nullptr;
            w.compare(y);
#endif
        }
        std::cout << "m=" << m << " mixed scalar + W4, F32/QDQ exact\n";
    }
}

void routing(const Expert& raw) {
    auto weights = std::make_unique<Expert[]>(2);
    weights[0] = weights[1] = raw;
    for (auto& row : weights[1].down) for (auto& word : row) word ^= 0xffff;
    std::array<int,experts> owners{}, slots{};
    slots.fill(-1);
    owners[37] = owners[308] = -1;
    owners[3] = 1;
    slots[37] = 0;
    slots[308] = 1;
    auto a = c::pack(weights[0],7,37), b = c::pack(weights[1],7,308);
    std::array<c::Panel,experts> panels{};
    panels[37] = {a.bytes.data(),a.bytes.size()};
    rejects([&]{ c::Layer missing(7,owners,panels); });
    panels[308] = {b.bytes.data(),b.bytes.size()};
    panels[3] = panels[37];
    rejects([&]{ c::Layer hot(7,owners,panels); });
    panels[3] = {};
    c::Layer layer(7,owners,panels);
    constexpr int m = 8;
    int ids[m*routes];
    std::vector<float> x(m*dim), gains(m*routes);
    for (int i = 0; i < m*dim; ++i) x[i] = (i%67-33)*.027f;
    for (int i = 0; i < m*routes; ++i) {
        ids[i] = i%routes;
        gains[i] = .017f*(i%19);
    }
    for (int t = 0; t < m; ++t) {
        if (t < 5) ids[t*routes+t] = 308;
        if (t%3 == 0) ids[t*routes+15] = 37;
    }
    Plan plan(m,ids,slots.data());
    Scratch ref(m), y(m);
    cpu_moe(plan,{weights.get(),plan.jobs.data(),x.data(),gains.data(),
                  ref.mid.data(),ref.part.data(),ref.out.data()});
    layer.run(m,ids,{nullptr,nullptr,x.data(),gains.data(),y.mid.data(),y.part.data(),y.out.data()});
    ref.compare(y);
    std::cout << "frozen CPU/GPU routing PASS\n";
}

// Optional only; up to ~750 MiB. Distinct backing for every logical expert.
// These are repeated synthetic inputs and logical bytes, NOT DRAM counters.
void bench(const Expert& raw, const c::Result& panel) {
    using Clock = std::chrono::steady_clock;
    auto weights = std::make_unique<Expert[]>(128);
    std::vector<std::vector<uint8_t>> data(128,panel.bytes);
    c::View views[128];
    for (int i = 0; i < 128; ++i) {
        weights[i] = raw;
        data[i][10] = uint8_t(i);
        views[i] = c::validate(data[i].data(),data[i].size(),1,i);
    }
    std::vector<float> x(max_batch*dim), gains(max_batch*routes,1.f/routes);
    for (int i = 0; i < max_batch*dim; ++i) x[i] = .031f*(i%67-33);
    Scratch y(max_batch);
    for (int k : {1,8}) for (int count : {16,64,72,115,128}) {
        if (count > k*routes) continue;
        int ids[max_batch*routes];
        for (int i = 0; i < k*routes; ++i) ids[i] = i%count;
        Plan plan(k,ids);
        check(int(plan.jobs.size())==count,"bench union");
        MoE args{weights.get(),plan.jobs.data(),x.data(),gains.data(),
                 y.mid.data(),y.part.data(),y.out.data()};
#ifdef HY4_PAIRED
        Scratch ref(max_batch);
        c::before_moe(plan,views,{weights.get(),plan.jobs.data(),x.data(),gains.data(),
                                 ref.mid.data(),ref.part.data(),ref.out.data()});
        // Rotate and reverse: all six orders once per six timed triples.
        for (int round = -2; round < HY4_PAIRED; ++round) {
            double ms[3];
            for (int i = 0; i < 3; ++i) {
                int v = ((round+2)/2+i)%3;
                if (round%2) v = 2-v;
                auto start = Clock::now();
                if (!v) cpu_moe(plan,args);
                else if (v == 1) c::before_moe(plan,views,args);
                else c::moe(plan,views,args);
                ms[v] = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                if (v && round < 0) ref.compare(y);
            }
            if (round >= 0)
                std::cout << k << ',' << count << ',' << round << ',' << ms[0] << ','
                          << ms[1] << ',' << ms[2] << '\n';
        }
#else
        double ms[2][5]{};
        for (int round = -1; round < 5; ++round) {
            for (int order : {0,1}) {
                int mixed = order^((round+1)%2);
                auto start = Clock::now();
                if (mixed) c::moe(plan,views,args);
                else cpu_moe(plan,args);
                double elapsed = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                if (round >= 0) ms[mixed][round] = elapsed;
                check(std::isfinite(y.out.front()) && std::isfinite(y.out[k*dim-1]),"bench output");
            }
        }
        for (auto& samples : ms) std::sort(samples,samples+5);
        std::cout << "synthetic k=" << k << " U=" << count << " median5 w4_ms=" << ms[0][2]
                  << " hycb_ms=" << ms[1][2] << " logical_GBps="
                  << count*panel.bytes.size()/ms[1][2]/1e6 << '\n';
#endif
    }
}

void run(bool benchmark) {
    packets();
    std::mt19937 rng(713);
    auto raw = std::make_unique<Expert>();
    auto init = [&](auto& words, auto& scales) {
        for (auto& row : words) for (auto& x : row) x = rng();
        for (auto& row : scales) for (auto& x : row) x = 0x3b00+rng()%400;
    };
    init(raw->gu,raw->gu_scale);
    init(raw->down,raw->down_scale);
    auto teacher = std::make_unique<Expert>(*raw);
    auto w4 = c::pack(*raw,1,0);
    auto w3 = c::pack(*raw,1,0,{c::Mode::W3});
    auto mixed = c::pack(*raw,1,0,{c::Mode::Example});
    auto& bytes = mixed.bytes;
    check(w4.bytes.size()==3655936 && w3.bytes.size()==2826496 &&
          bytes.size()==2379008 && mixed.counts==std::array<int,6>{922,461,153,921,460,155},
          "panel layout");
    check(!std::memcmp(raw.get(),teacher.get(),sizeof(Expert)),"changed source");
    check(c::pack(*raw,1,0,{c::Mode::Calibrated,nullptr,1.}).bytes==w4.bytes,"no stats");
    auto read = [](const auto& p) { return c::validate(p.data(),p.size(),1,0); };
    auto identity = read(w4.bytes);
    c::Moments stats{};
    c::Fit fit{c::Mode::Activation,nullptr,0,&stats};
    auto prior = c::pack(*raw,1,0,fit);
    stats.mass = 2;
    stats.visits = 32;
    for (int i = 0; i < dim; ++i) {
        stats.x[i] = 1+(i%37);
        stats.h[i] = .02f;
        stats.dg[i] = stats.du[i] = i == 123 ? 10000.f : 1.f;
    }
    auto started = std::chrono::steady_clock::now();
    auto trained = c::pack(*raw,1,0,fit);
    std::cout << "activation seconds=" << std::chrono::duration<double>(
        std::chrono::steady_clock::now()-started).count() << '\n';
    check(trained.bytes.size()==c::example_bytes && trained.bytes!=prior.bytes &&
          trained.bytes!=mixed.bytes,"activation allocation");
    auto cal = read(trained.bytes);
    bool protected_row = false;
    for (int i = 0; i < cal.banks[2].rows; ++i)
        protected_row |= le(cal.banks[2].ids+2*i,2) == 123;
    check(protected_row,"sensitive GU row");
    parity(*raw,cal,identity);
    stats.dg[7] = -1;
    rejects([&]{ c::pack(*raw,1,0,fit); });
    rejects([&]{ c::pack(*raw,1,0,{c::Mode::Activation}); });
    for (int d : {0,1}) {
        const auto& b = identity.banks[3*d+2];
        for (int j = 0; j < dim; ++j)
            for (int u = 0; u < 2-d; ++u) {
                int k = j*(2-d)+u;
                check(!std::memcmp(b.codes+k*768,d ? raw->down[j] : raw->gu[j+u*dim],768) &&
                      !std::memcmp(b.scales+k*24,d ? raw->down_scale[j] : raw->gu_scale[j+u*dim],24),
                      "identity payload");
            }
    }
    rejects([&]{ c::validate(bytes.data(),bytes.size()-1,1,0); });
    rejects([&]{ c::validate(bytes.data(),bytes.size(),2,0); });
    auto corrupt = [&](size_t i,uint8_t b) {
        auto bad = bytes;
        bad.at(i) = b;
        rejects([&]{ read(bad); });
    };
    for (int i : {0,4,8,12,16,20,24,28,64,66,67,68,72,76,80,84}) corrupt(i,255);
    auto p = bytes.data()+64;
    corrupt(le(p+16,4),4);
    corrupt(le(p+12,4)+1,0xff);
    corrupt(le(p+4,4)+922*2,1);
    auto bad = bytes;
    bad[258] = bad[256];
    bad[259] = bad[257];
    rejects([&]{ read(bad); });
    parity(*raw,read(bytes),identity);
    routing(*raw);
    if (benchmark) bench(*raw,mixed);
    std::memset(raw.get(),0,sizeof(Expert));
    auto zeros = c::pack(*raw,41,511,{c::Mode::Example});
    auto v = c::validate(zeros.bytes.data(),zeros.bytes.size(),41,511);
    check(v.banks[0].zeros[0]==2 && v.banks[0].codes[0]==0xaa,"canonical zero");
    zeros.bytes[v.banks[0].codes-zeros.bytes.data()] = 0;
    rejects([&]{ c::validate(zeros.bytes.data(),zeros.bytes.size(),41,511); });
    raw->gu_scale[0][0] = 0x7fc0;
    rejects([&]{ c::pack(*raw,1,0); });
    raw->gu_scale[0][0] = 1;
    rejects([&]{ c::pack(*raw,1,0,{c::Mode::W3}); });
    unsigned csr = _mm_getcsr();
    _mm_setcsr(csr|_MM_FLUSH_ZERO_ON);
    rejects([&]{ c::pack(*raw,1,0); });
    _mm_setcsr(csr);
    std::cout << "PASS HYCB " << bytes.size() << "/" << sizeof(Expert) << "\n";
}
}
int main(int argc, char** argv) {
    try { run(argc == 2 && !std::strcmp(argv[1],"--bench")); } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
