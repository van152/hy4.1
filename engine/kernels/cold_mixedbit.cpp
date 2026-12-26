#include "cold_mixedbit.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <memory>

namespace hy4::cold {
namespace {

void require(bool ok) {
    if (!ok) throw std::invalid_argument("invalid HYCB v1 panel");
}
inline unsigned u16(const uint8_t* p) { return p[0] | (unsigned(p[1]) << 8); }
unsigned u32(const uint8_t* p) { return u16(p) | (u16(p+2) << 16); }
inline float bf16(unsigned s) {
    unsigned bits = s << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline __m256i broadcast(const uint8_t* p) {
    int word;
    std::memcpy(&word,p,4);
    return _mm256_set1_epi32(word);
}

template<int B, int S = 0>
inline __m256 unpack(__m256i v, __m256i bias) {
    auto sh = _mm256_setr_epi32(S,S+B,S+2*B,S+3*B,S+4*B,S+5*B,S+6*B,S+7*B);
    v = _mm256_and_si256(_mm256_srlv_epi32(v,sh),_mm256_set1_epi32((1<<B)-1));
    return _mm256_cvtepi32_ps(_mm256_sub_epi32(v,bias));
}

template<int B, typename Fn>
inline void decode(const uint8_t* p, int z, Fn fn) {
    auto bias = _mm256_set1_epi32(z);
    if constexpr (B == 2) {
        // One in-bounds dword load feeds two consecutive eight-lane FMAs.
        #pragma GCC unroll 8
        for (int i = 0; i < 8; ++i) {
            auto v = broadcast(p+4*i);
            fn(16*i,unpack<2>(v,bias));
            fn(16*i+8,unpack<2,16>(v,bias));
        }
    } else {
        #pragma GCC unroll 16
        for (int i = 0; i < (B == 3 ? 15 : 16); ++i)
            fn(8*i,unpack<B>(broadcast(p+B*i),bias));
        // W3's last triple occupies the high 24 bits of the final dword.
        if constexpr (B == 3) fn(120,unpack<3,8>(broadcast(p+44),bias));
    }
}

inline float horizontal(__m256 a) {
    auto b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a,1));
    b = _mm_add_ps(b, _mm_movehl_ps(b,b));
    return _mm_cvtss_f32(_mm_add_ss(b,_mm_shuffle_ps(b,b,0x55)));
}

template<int B, int M>
inline void dot(const Bank& bank, int row, const float* const* x, float* y) {
    __m256 acc[M]{};
    for (int g = 0; g < groups; ++g) {
        const int k = row*groups + g;
        __m256 group[M]{};
        decode<B>(bank.codes+k*16*B, B == 4 ? 8 : bank.zeros[k], [&](int i, __m256 w) {
            for (int t = 0; t < M; ++t)
                group[t] = _mm256_fmadd_ps(w,_mm256_loadu_ps(x[t]+128*g+i),group[t]);
        });
        auto scale = _mm256_set1_ps(bf16(u16(bank.scales+2*k)));
        for (int t = 0; t < M; ++t)
            acc[t] = _mm256_fmadd_ps(group[t],scale,acc[t]);
    }
    for (int t = 0; t < M; ++t) y[t] = horizontal(acc[t]);
}

template<int B, int M, bool Down>
void stripe(const Bank& b, int lo, int hi, const Job& job, MoE p) {
    const float* x[M];
    float* dst[M];
    for (int t = 0; t < M; ++t) {
        int r = job.route[t];
        x[t] = Down ? p.mid+r*dim : p.x+(r/routes)*dim;
        dst[t] = (Down ? p.part : p.mid) + r*dim;
    }
    for (int i = lo; i < hi; ++i) {
        int row = u16(b.ids+2*i);
        float g[M], u[M];
        if constexpr (Down) {
            dot<B,M>(b,i,x,g);
            for (int t = 0; t < M; ++t) dst[t][row] = g[t];
        } else {
            dot<B,M>(b,2*i,x,g);
            dot<B,M>(b,2*i+1,x,u);
            for (int t = 0; t < M; ++t) {
                float gate = std::min(10.f,g[t]);
                dst[t][row] = gate / (1.f+std::exp(-gate)) * std::clamp(u[t],-10.f,10.f);
            }
        }
    }
}

template<int B, bool Down>
void dispatch(const Bank& b, int lo, int hi, const Job& job, MoE p) {
    using Kernel = void(*)(const Bank&,int,int,const Job&,MoE);
    static constexpr Kernel kernels[] = {
        stripe<B,1,Down>, stripe<B,2,Down>, stripe<B,3,Down>, stripe<B,4,Down>,
        stripe<B,5,Down>, stripe<B,6,Down>, stripe<B,7,Down>, stripe<B,8,Down>
    };
    kernels[job.count-1](b,lo,hi,job,p);
}

template<bool Down>
void project(const std::vector<Job>& jobs, const View* views, MoE p) {
    constexpr int tile = 64;
    #pragma omp for schedule(static, 2)
    for (int n = 0; n < int(jobs.size())*(dim/tile); ++n) {
        const auto& j = jobs[n/(dim/tile)];
        const auto* b = views[j.expert].banks + (Down ? 3 : 0);
        int lo = n%(dim/tile)*tile, hi = lo+tile;
        // A tile can straddle a bank boundary, but a dot never does.
        if (lo < b[0].rows) dispatch<2,Down>(b[0],lo,std::min(hi,b[0].rows),j,p);
        lo = std::max(0,lo-b[0].rows);
        hi -= b[0].rows;
        if (hi > 0 && lo < b[1].rows) dispatch<3,Down>(b[1],lo,std::min(hi,b[1].rows),j,p);
        if (hi > b[1].rows) dispatch<4,Down>(b[2],std::max(0,lo-b[1].rows),hi-b[1].rows,j,p);
    }
}

// Match cpu_moe's optional E4M3 activation QDQ, not integer activation dots.
void round_token(const float* x, float* y) {
    float a = 0;
    for (int i = 0; i < dim; ++i) a = std::max(a,std::fabs(x[i]));
    auto scale = _mm256_set1_ps(a > 0 ? a/448.f : 1.f);
    auto sign = _mm256_set1_ps(-0.f);
    for (int i = 0; i < dim; i += 8) {
        auto v = _mm256_loadu_ps(x+i);
        auto z = _mm256_min_ps(_mm256_div_ps(_mm256_andnot_ps(sign,v),scale),_mm256_set1_ps(448.f));
        auto e = _mm256_srli_epi32(_mm256_castps_si256(z),23);
        e = _mm256_sub_epi32(_mm256_max_epi32(e,_mm256_set1_epi32(121)),_mm256_set1_epi32(3));
        auto step = _mm256_castsi256_ps(_mm256_slli_epi32(e,23));
        auto r = _mm256_round_ps(_mm256_div_ps(z,step),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
        auto out = _mm256_mul_ps(_mm256_mul_ps(r,step),scale);
        _mm256_storeu_ps(y+i,_mm256_or_ps(out,_mm256_and_ps(sign,v)));
    }
}

// In the checkpoint a 128-column W4 group is one cache line. Keep that
// layout (also the source for streaming and VII promotions). Split x into
// even/odd signed bytes instead of unpacking weights to floats in the dot.
struct alignas(32) QBlock {
    __m256i x[4], correction;
    float scale;
};
struct QRow { QBlock block[groups]; };

inline __m256i bytes32(const float* x, __m256 inv) {
    auto load = [&](int i) {
        return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+i),inv));
    };
    auto a = _mm256_packs_epi32(load(0),load(8));
    auto b = _mm256_packs_epi32(load(16),load(24));
    return _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a,b),
                                       _mm256_setr_epi32(0,4,1,5,2,6,3,7));
}

// Each i16 holds 8 products at most: 8*15*127 fits even before
// subtracting the offset-binary zero point.
inline __m256i partial(__m256i lo, __m256i hi, const __m256i* x) {
    return _mm256_add_epi16(_mm256_maddubs_epi16(lo,x[0]),
                            _mm256_maddubs_epi16(hi,x[1]));
}

inline void quantize(const float* x, QBlock& q) {
    __m256 peak = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 8)
        peak = _mm256_max_ps(peak,_mm256_andnot_ps(_mm256_set1_ps(-0.f),_mm256_loadu_ps(x+i)));
    float lanes[8];
    _mm256_storeu_ps(lanes,peak);
    float a = *std::max_element(lanes,lanes+8);
    q.scale = a/127.f;
    auto inv = _mm256_set1_ps(a > 0 ? 127.f/a : 0.f);
    for (int i = 0; i < 2; ++i) {
        auto l = bytes32(x+64*i,inv), h = bytes32(x+64*i+32,inv);
        auto even = [](__m256i v) { return _mm256_srai_epi16(_mm256_slli_epi16(v,8),8); };
        auto odd = [](__m256i v) { return _mm256_srai_epi16(v,8); };
        q.x[2*i] = _mm256_permute4x64_epi64(_mm256_packs_epi16(even(l),even(h)),0xd8);
        q.x[2*i+1] = _mm256_permute4x64_epi64(_mm256_packs_epi16(odd(l),odd(h)),0xd8);
    }
    auto eight = _mm256_set1_epi8(8);
    q.correction = _mm256_add_epi16(partial(eight,eight,q.x),partial(eight,eight,q.x+2));
}

// Sum four accumulators together without scalar lane extracts. Preserve
// horizontal()'s (low+high), (0+2), (0+1) summation order.
inline __m128 horizontal4(const __m256* acc) {
    auto fold = [](__m256 x) {
        return _mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    };
    auto a = fold(acc[0]), b = fold(acc[1]), c = fold(acc[2]), d = fold(acc[3]);
    _MM_TRANSPOSE4_PS(a,b,c,d);
    return _mm_add_ps(_mm_add_ps(a,c),_mm_add_ps(b,d));
}

// Eight YMM accumulators at most. Full jobs fan one W4 cache line out
// to eight tokens, narrow tails reuse the Q8 input on two output rows.
template<int M, bool Sparse = false, int N = 1, bool Grouped = false>
inline void w4dot(const uint32_t (*w)[dim/8], const uint16_t (*scales)[groups],
                  const QRow* const* x, float* out, unsigned mask = 0) {
    static_assert(M*N <= 8);
    __m256 acc[N*M]{};
    const auto nibble = _mm256_set1_epi8(15);
    for (int k = 0; Sparse ? mask != 0 : k < groups; ++k) {
        int g = k;
        if constexpr (Sparse) {
            g = __builtin_ctz(mask);
            mask &= mask-1;
        }
        #pragma GCC unroll 2
        for (int n = 0; n < N; ++n) {
            auto p = reinterpret_cast<const __m256i*>(w[n]+16*g);
            auto a = _mm256_loadu_si256(p), b = _mm256_loadu_si256(p+1);
            auto al = _mm256_and_si256(a,nibble), ah = _mm256_and_si256(_mm256_srli_epi16(a,4),nibble);
            auto bl = _mm256_and_si256(b,nibble), bh = _mm256_and_si256(_mm256_srli_epi16(b,4),nibble);
            float scale = bf16(scales[n][g]);
            #pragma GCC unroll 8
            for (int i = 0; i < M; ++i) {
                const auto& q = x[i]->block[g];
                auto sum = _mm256_add_epi16(partial(al,ah,q.x),partial(bl,bh,q.x+2));
                auto z = _mm256_sub_epi16(sum,q.correction);
                auto product = _mm256_madd_epi16(z,_mm256_set1_epi16(1));
                acc[n*M+i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(product),
                                          _mm256_set1_ps(scale*q.scale),acc[n*M+i]);
            }
        }
    }
    if constexpr (Grouped && N*M == 8) {
        _mm_storeu_ps(out,horizontal4(acc));
        _mm_storeu_ps(out+4,horizontal4(acc+4));
    } else for (int i = 0; i < N*M; ++i) out[i] = horizontal(acc[i]);
}

struct Energy { float tile[groups]; };

// Only prefill renumbers cold routes. Keep the original token lookup
// while storing gate, Q8 intermediate and partial sums without GPU holes.
struct PackedInput {
    const QRow* rows;
    const int* token;
};
template<bool Grouped>
using Input = std::conditional_t<Grouped,PackedInput,const QRow*>;
inline const QRow* source(PackedInput x, int r) { return x.rows+x.token[r]; }
inline const QRow* source(const QRow* x, int r) { return x+r/routes; }

// Score the hardware-sized tiles first. The largest squared activation
// across a job lets a strong neuron on any token rescue its block.
template<int M, int N = 1, bool Grouped = false>
void gate_tile(MoE p, const Job& job, int g, Input<Grouped> input, Energy& energy) {
    auto e = p.expert(job.expert);
    const QRow* xs[M];
    for (int i = 0; i < M; ++i) xs[i] = source(input,job.route[i]);
    float sum = 0;
    for (int row = 128*g; row < 128*(g+1); row += N) {
        float gate[N*M];
        w4dot<M,false,N,Grouped>(e.gu+row,e.gu_scale+row,xs,gate);
        for (int n = 0; n < N; ++n) {
            float peak = 0;
            for (int i = 0; i < M; ++i) {
                float a = std::min(10.f,gate[n*M+i]);
                float v = a/(1.f+std::exp(-a));
                p.mid[job.route[i]*dim+row+n] = v;
                peak = std::max(peak,std::fabs(v));
            }
            sum += peak*peak;
        }
    }
    energy.tile[g] = sum;
}

template<int M, bool Grouped = false>
void up_tile(MoE p, const Job& job, int g, int keep, Input<Grouped> input, QRow* mid) {
    auto e = p.expert(job.expert);
    const QRow* xs[M];
    float score[128]{}, ranked[128], values[M][128]{};
    for (int i = 0; i < M; ++i) {
        xs[i] = source(input,job.route[i]);
        const float* gate = p.mid+job.route[i]*dim+128*g;
        for (int j = 0; j < 128; ++j)
            score[j] = std::max(score[j],std::fabs(gate[j]));
    }
    std::copy_n(score,128,ranked);
    auto cut = ranked+128-keep;
    std::nth_element(ranked,cut,ranked+128);
    for (int j = 0; j < 128; ++j) {
        if (score[j] < *cut || !score[j]) continue;
        int row = g*128+j;
        float up[M];
        w4dot<M,false,1,Grouped>(e.gu+dim+row,e.gu_scale+dim+row,xs,up);
        for (int i = 0; i < M; ++i)
            values[i][j] = p.mid[job.route[i]*dim+row]*std::clamp(up[i],-10.f,10.f);
    }
    for (int i = 0; i < M; ++i) quantize(values[i],mid[job.route[i]].block[g]);
}

template<int M, int N = 1, bool Grouped = false, bool Dense = false>
void down_tile(MoE p, const Job& job, int g, unsigned mask, const QRow* mid) {
    auto e = p.expert(job.expert);
    const QRow* xs[M];
    for (int i = 0; i < M; ++i) xs[i] = mid+job.route[i];
    for (int row = g*128; row < (g+1)*128; row += N) {
        float y[N*M];
        w4dot<M,!Dense,N,Grouped>(e.down+row,e.down_scale+row,xs,y,mask);
        for (int n = 0; n < N; ++n)
            for (int i = 0; i < M; ++i) p.part[job.route[i]*dim+row+n] = y[n*M+i];
    }
}

unsigned select_down(const Energy& e, int keep) {
    float rank[groups];
    std::copy_n(e.tile,groups,rank);
    auto cut = rank+groups-keep;
    std::nth_element(rank,cut,rank+groups);
    unsigned mask = 0;
    for (int g = 0; g < groups; ++g)
        if (e.tile[g] >= *cut && e.tile[g] > 0) mask |= 1u << g;
    return mask;
}

template<bool Grouped = false>
void combine(int batch, const uint16_t* active, MoE p, const int* slots = nullptr) {
    #pragma omp for collapse(2)
    for (int t = 0; t < batch; ++t)
        for (int d = 0; d < dim; d += 64) {
            float acc[64]{};
            for (unsigned bits = active[t]; bits; bits &= bits-1) {
                int r = t*routes + __builtin_ctz(bits);
                int slot = Grouped ? slots[r] : r;
                for (int i = 0; i < 64; ++i)
                    acc[i] += p.gains[r]*p.part[slot*dim+d+i];
            }
            std::copy_n(acc,64,p.out+t*dim+d);
        }
}

} // namespace

static GatePolicy parse_policy(const char* key, GatePolicy fallback) {
    const char* arg = std::getenv(key);
    if (!arg) return fallback;
    if (!*arg || !std::strcmp(arg,"0")) return {};
    const char* end = arg+std::strlen(arg);
    int up = 0, down = 0;
    auto a = std::from_chars(arg,end,up);
    if (a.ec == std::errc{} && a.ptr != end && *a.ptr == ',') {
        auto b = std::from_chars(a.ptr+1,end,down);
        if (b.ec == std::errc{} && b.ptr == end && up >= 1 && up <= 100 &&
            down >= 1 && down <= groups) return {(up*128+50)/100,down};
    }
    throw std::invalid_argument(std::string(key)+": 0 or up_percent,down_groups (1..100,1..12)");
}

GatePolicy gate_policy() { return parse_policy("HY4_GATE_KEEP",{}); }
GatePolicy prefill_policy() { return parse_policy("HY4_PP_GATE",{64,12}); }

// One worker owns all M subtiles of this W4 stripe. Quantize common inputs
// once per token; retain only the Q8 mid blocks selected by the gate pass.
void gate_grouped(MoE p, const std::vector<int>& offsets, const uint16_t* active,
                  int batch, GatePolicy policy) {
    static constexpr auto gate = std::array{gate_tile<1,2,true>,gate_tile<2,2,true>,
        gate_tile<3,2,true>,gate_tile<4,2,true>,gate_tile<5,1,true>,gate_tile<6,1,true>,
        gate_tile<7,1,true>,gate_tile<8,1,true>};
    static constexpr auto up = std::array{up_tile<1,true>,up_tile<2,true>,up_tile<3,true>,
        up_tile<4,true>,up_tile<5,true>,up_tile<6,true>,up_tile<7,true>,up_tile<8,true>};
    static constexpr auto down = std::array{down_tile<1,2,true>,down_tile<2,2,true>,
        down_tile<3,2,true>,down_tile<4,2,true>,down_tile<5,1,true>,down_tile<6,1,true>,
        down_tile<7,1,true>,down_tile<8,1,true>};
    static constexpr auto dense = std::array{down_tile<1,2,true,true>,down_tile<2,2,true,true>,
        down_tile<3,2,true,true>,down_tile<4,2,true,true>,down_tile<5,1,true,true>,
        down_tile<6,1,true,true>,down_tile<7,1,true,true>,down_tile<8,1,true,true>};
    const auto& project_down = policy.down_groups == groups ? dense : down;
    int tasks = (int(offsets.size())-1)*groups, jobs = offsets.back();
    std::vector<Job> packed(jobs);
    std::vector<int> token, slots(batch*routes);
    token.reserve(batch*routes);
    for (int n = 0; n < jobs; ++n) {
        auto& job = packed[n] = p.jobs[n];
        for (int i = 0; i < job.count; ++i) {
            int r = job.route[i];
            slots[r] = job.route[i] = int(token.size());
            token.push_back(r/routes);
        }
    }
    p.jobs = packed.data();
    std::unique_ptr<QRow[]> buffer(new QRow[batch+token.size()]);
    PackedInput input{buffer.get(),token.data()};
    QRow* mid = buffer.get()+batch;
    std::vector<Energy> energy(jobs);
    std::vector<unsigned> masks(jobs,(1u<<groups)-1);
    #pragma omp parallel
    {
        #pragma omp for
        for (int t = 0; t < batch; ++t)
            if (active[t])
                for (int g = 0; g < groups; ++g)
                    quantize(p.x+t*dim+128*g,buffer[t].block[g]);
        #pragma omp for schedule(dynamic,1)
        for (int i = 0; i < tasks; ++i) {
            int e = i/groups, g = i%groups;
            for (int n = offsets[e]; n < offsets[e+1]; ++n) {
                const auto& j = p.jobs[n];
                gate[j.count-1](p,j,g,input,energy[n]);
                if (policy.down_groups == groups)
                    up[j.count-1](p,j,g,policy.up_rows,input,mid);
            }
        }
        if (policy.down_groups != groups) {
            #pragma omp for
            for (int n = 0; n < jobs; ++n)
                masks[n] = select_down(energy[n],policy.down_groups);
            #pragma omp for schedule(dynamic,1)
            for (int i = 0; i < tasks; ++i) {
                int e = i/groups, g = i%groups;
                for (int n = offsets[e]; n < offsets[e+1]; ++n) {
                    const auto& j = p.jobs[n];
                    if (masks[n] & (1u<<g)) up[j.count-1](p,j,g,policy.up_rows,input,mid);
                }
            }
        }
        #pragma omp for schedule(dynamic,1)
        for (int i = 0; i < tasks; ++i) {
            int e = i/groups;
            for (int n = offsets[e]; n < offsets[e+1]; ++n) {
                const auto& j = p.jobs[n];
                project_down[j.count-1](p,j,i%groups,masks[n],mid);
            }
        }
        combine<true>(batch,active,p,slots.data());
    }
}

void gate_first(const Plan& plan, MoE p, GatePolicy policy) {
    static constexpr auto gate = std::array{gate_tile<1>,gate_tile<2>,gate_tile<3>,gate_tile<4>,
                                             gate_tile<5>,gate_tile<6>,gate_tile<7>,gate_tile<8>};
    static constexpr auto up = std::array{up_tile<1>,up_tile<2>,up_tile<3>,up_tile<4>,
                                           up_tile<5>,up_tile<6>,up_tile<7>,up_tile<8>};
    static constexpr auto down = std::array{down_tile<1>,down_tile<2>,down_tile<3>,down_tile<4>,
                                             down_tile<5>,down_tile<6>,down_tile<7>,down_tile<8>};
    constexpr int nr = routes*max_batch;
    // Only retained blocks of mid are initialized. The same masks guard
    // their W4 reads in both Up and Down; no shared panel is rewritten.
    QRow input[max_batch], mid[nr];
    Energy energy[nr];
    unsigned masks[nr];
    uint16_t active[max_batch]{};
    for (const auto& j : plan.jobs)
        for (int i = 0; i < j.count; ++i) {
            int r = j.route[i];
            active[r/routes] |= 1u << (r%routes);
        }

    int n = int(plan.jobs.size());
    #pragma omp parallel
    {
        #pragma omp for
        for (int t = 0; t < plan.batch; ++t)
            if (active[t])
                for (int g = 0; g < groups; ++g)
                    quantize(p.x+t*dim+128*g,input[t].block[g]);

        // Plan ends with the widest jobs. Leave singletons to fill tails.
        #pragma omp for schedule(dynamic,1)
        for (int k = 0; k < n*groups; ++k) {
            int id = n-1-k/groups;
            const Job& j = plan.jobs[id];
            gate[j.count-1](p,j,k%groups,input,energy[id]);
        }
        #pragma omp for
        for (int i = 0; i < n; ++i) masks[i] = select_down(energy[i],policy.down_groups);
        #pragma omp for schedule(dynamic,1)
        for (int k = 0; k < n*groups; ++k) {
            int id = n-1-k/groups, g = k%groups;
            if (masks[id] & (1u << g)) {
                const Job& j = plan.jobs[id];
                up[j.count-1](p,j,g,policy.up_rows,input,mid);
            }
        }
        #pragma omp for schedule(dynamic,1)
        for (int k = 0; k < n*groups; ++k) {
            int id = n-1-k/groups;
            const Job& j = plan.jobs[id];
            down[j.count-1](p,j,k%groups,masks[id],mid);
        }
        combine(plan.batch,active,p);
    }
}

View validate(const uint8_t* p, size_t bytes, int layer, int expert) {
    require(p && bytes >= 256 && bytes <= max_bytes && layer >= 1 && layer <= 41 &&
            expert >= 0 && expert < experts);
    require(!std::memcmp(p,"HYCB",4) && u16(p+4)==1 && u16(p+6)==64 &&
            int(u16(p+8))==layer && int(u16(p+10))==expert && u32(p+12)==bytes &&
            u16(p+16)==dim && u16(p+18)==128 && u16(p+20)==6 && !u16(p+22) && u32(p+24)==64);
    auto padding = [&](size_t start, size_t end) {
        require(end <= bytes);
        for (size_t i = start; i < end; ++i) require(!p[i]);
    };
    padding(28,64);
    View v{layer,expert,{}};
    bool seen[2][dim]{};
    size_t cursor = 256;
    for (int i = 0; i < 6; ++i) {
        const uint8_t* d = p+64+32*i;
        const int n = u16(d), bits = i%3+2, down = i/3;
        require(n <= dim && d[2]==bits && d[3]==down);
        padding(d-p+20,d-p+32);
        auto stream = [&](int field, size_t len) -> const uint8_t* {
            const auto offset = u32(d+field);
            if (!len) {
                require(!offset);
                return nullptr;
            }
            require(offset == cursor && len <= bytes-cursor);
            cursor += len;
            size_t end = (cursor+63)&~size_t(63);
            padding(cursor,end);
            cursor = end;
            return p+offset;
        };
        size_t count = size_t(n)*(2-down)*groups;
        auto& b = v.banks[i];
        b = {n,stream(4,2*n),stream(8,count*16*bits),stream(12,2*count),
             stream(16,bits == 4 ? 0 : count)};
        int prev = -1;
        for (int j = 0; j < n; ++j) {
            int r = u16(b.ids+2*j);
            require(r < dim && r > prev && !seen[down][r]);
            seen[down][r] = true;
            prev = r;
        }
        for (size_t k = 0; k < count; ++k) {
            unsigned s = u16(b.scales+2*k);
            require((s & 0x7f80) != 0x7f80);
            if (bits == 4) continue;
            require(b.zeros[k] < (1<<bits));
            if (s) require(s >= 0x80 && s < 0x7f80);
            else {
                require(b.zeros[k] == (1<<(bits-1)));
                unsigned word = 0;
                for (int j = 0; j < 8; ++j) word |= unsigned(b.zeros[k]) << (bits*j);
                for (int j = 0; j < 16*bits; ++j)
                    require(b.codes[16*bits*k+j] == uint8_t(word >> (8*(j%bits))));
            }
        }
    }
    require(cursor == bytes);
    for (auto& projection : seen)
        for (bool present : projection) require(present);
    return v;
}

void dequant(int bits, const uint8_t* codes, uint16_t s, int z, float* out) {
    auto scale = _mm256_set1_ps(bf16(s));
    auto store = [&](int i, __m256 w) { _mm256_storeu_ps(out+i,_mm256_mul_ps(w,scale)); };
    switch (bits) {
    case 2: decode<2>(codes,z,store); break;
    case 3: decode<3>(codes,z,store); break;
    case 4: decode<4>(codes,8,store); break;
    default: throw std::invalid_argument("HYCB width");
    }
}

void expand(const View& v, bool down, float* out) {
    for (int i = 0; i < 3; ++i) {
        const Bank& b = v.banks[3*int(down)+i];
        for (int j = 0; j < b.rows; ++j)
            for (int u = 0; u < (down ? 1 : 2); ++u) {
                int row = u16(b.ids+2*j)+dim*u;
                for (int g = 0; g < groups; ++g) {
                    int k = ((down ? j : 2*j+u)*groups+g);
                    dequant(i+2,b.codes+k*16*(i+2),u16(b.scales+2*k),
                            b.zeros ? b.zeros[k] : 8,out+row*dim+128*g);
                }
            }
    }
}

Layer::Layer(int layer, const std::array<int,experts>& owners,
             const std::array<Panel,experts>& panels) {
    require(layer >= 1 && layer <= 41);
    slots_.fill(-1);
    views_.reserve(std::count(owners.begin(),owners.end(),-1));
    for (int e = 0; e < experts; ++e) {
        auto panel = panels[e];
        if (owners[e] == -1) {
            slots_[e] = int(views_.size());
            views_.push_back(validate(panel.data,panel.bytes,layer,e));
        } else {
            require((owners[e] == 0 || owners[e] == 1) && !panel.data && !panel.bytes);
        }
    }
}

void Layer::run(int batch, const int* ids, MoE p) const {
    Plan plan(batch,ids,slots_.data());
    moe(plan,views_.data(),p);
}

static void run(const std::vector<Job>& jobs, int batch, const View* views, MoE p) {
    // Jobs are grouped by expert, but combine in rank order. As in cpu_moe,
    // never touch peer scratch (up to 768 KiB per buffer at decode width 8).
    static_assert(routes == 16);
    uint16_t small[max_batch]{};
    std::vector<uint16_t> bulk;
    if (batch > max_batch) bulk.resize(batch);
    auto* active = batch > max_batch ? bulk.data() : small;
    for (const auto& job : jobs)
        for (int i = 0; i < job.count; ++i) {
            int r = job.route[i];
            active[r/routes] |= 1u << (r%routes);
        }
    const float* input = p.x;
    if (p.rounded) p.x = p.rounded;
    #pragma omp parallel
    {
        if (p.rounded) {
            #pragma omp for
            for (int i = 0; i < batch; ++i)
                if (active[i]) round_token(input+i*dim,p.rounded+i*dim);
        }
        project<false>(jobs,views,p);
        if (p.rounded) {
            #pragma omp for
            for (int i = 0; i < batch*routes; ++i)
                if (active[i/routes] & (1u << (i%routes)))
                    round_token(p.mid+i*dim,p.mid+i*dim);
        }
        project<true>(jobs,views,p);
        combine(batch,active,p);
    }
}
void moe(const Plan& plan, const View* views, MoE p) {
    run(plan.jobs,plan.batch,views,p);
}

void grouped(const std::vector<Job>& jobs, int batch, const View* views, MoE p) {
    run(jobs,batch,views,p);
}
} // namespace hy4::cold
