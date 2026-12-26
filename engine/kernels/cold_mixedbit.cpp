#include "cold_mixedbit.hpp"
#include "cold_mixedbit.refine.hpp"

#include <cmath>
#include <cstring>
#include <immintrin.h>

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

#ifdef HY4_REFINEMENT
// Reconstruct directly into eight int32 lanes; never expand an expert,
// and keep the original W4 FMA and group-reduction order.
template<int B, int M>
inline void exact_dot(const Bank& bank, int row, const uint8_t* offsets,
                      const float* const* x, float* y) {
    auto h = offsets+u32(offsets+4*row);
    __m256 acc[M]{};
    auto lanes = _mm256_setr_epi32(0,1,2,3,4,5,6,7);
    for (int g = 0; g < groups; ++g) {
        auto scale = _mm256_set1_ps(bf16(u16(h)));
        int n = h[2];
        auto lut = broadcast(h+3);
        auto shift = _mm256_mullo_epi32(lanes,_mm256_set1_epi32(n));
        auto mask = _mm256_set1_epi32((1<<n)-1);
        h += 7;
        const uint8_t* q = bank.codes+(row*groups+g)*16*B;
        __m256 sum[M]{};
        for (int i = 0; i < 16; ++i) {
            unsigned bits = 0;
            std::memcpy(&bits,q+B*i,B);
            auto key = _mm256_srlv_epi32(_mm256_set1_epi32(bits),
                                         _mm256_mullo_epi32(lanes,_mm256_set1_epi32(B)));
            key = _mm256_and_si256(key,_mm256_set1_epi32((1<<B)-1));
            auto base = _mm256_and_si256(_mm256_srlv_epi32(lut,_mm256_slli_epi32(key,2)),
                                         _mm256_set1_epi32(15));
            auto delta = _mm256_and_si256(_mm256_srlv_epi32(broadcast(h),shift),mask);
            h += n;
            auto w = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_add_epi32(base,delta),
                                                        _mm256_set1_epi32(8)));
            for (int t = 0; t < M; ++t)
                sum[t] = _mm256_fmadd_ps(w,_mm256_loadu_ps(x[t]+128*g+8*i),sum[t]);
        }
        for (int t = 0; t < M; ++t) acc[t] = _mm256_fmadd_ps(sum[t],scale,acc[t]);
    }
    for (int t = 0; t < M; ++t) y[t] = horizontal(acc[t]);
}
#endif

template<int B, int M, bool Down>
void stripe(const Bank& b, int lo, int hi, const Job& job, MoE p, const uint8_t* extra) {
    const float* x[M];
    float* dst[M];
    for (int t = 0; t < M; ++t) {
        int r = job.route[t];
        x[t] = Down ? p.mid+r*dim : p.x+(r/routes)*dim;
        dst[t] = (Down ? p.part : p.mid) + r*dim;
    }
    auto multiply = [&](int row, float* y) {
#ifdef HY4_REFINEMENT
        if constexpr (B < 4) {
            if (extra) return exact_dot<B,M>(b,row,extra,x,y);
        }
#else
        (void)extra;
#endif
        dot<B,M>(b,row,x,y);
    };
    for (int i = lo; i < hi; ++i) {
        int row = u16(b.ids+2*i);
        float g[M], u[M];
        if constexpr (Down) {
            multiply(i,g);
            for (int t = 0; t < M; ++t) dst[t][row] = g[t];
        } else {
            multiply(2*i,g);
            multiply(2*i+1,u);
            for (int t = 0; t < M; ++t) {
                float gate = std::min(10.f,g[t]);
                dst[t][row] = gate / (1.f+std::exp(-gate)) * std::clamp(u[t],-10.f,10.f);
            }
        }
    }
}

template<int B, bool Down>
void dispatch(const Bank& b, int lo, int hi, const Job& job, MoE p,
              const uint8_t* extra = nullptr) {
    using Kernel = void(*)(const Bank&,int,int,const Job&,MoE,const uint8_t*);
    static constexpr Kernel kernels[] = {
        stripe<B,1,Down>, stripe<B,2,Down>, stripe<B,3,Down>, stripe<B,4,Down>,
        stripe<B,5,Down>, stripe<B,6,Down>, stripe<B,7,Down>, stripe<B,8,Down>
    };
    kernels[job.count-1](b,lo,hi,job,p,extra);
}

template<bool Down>
void project(const std::vector<Job>& jobs, const View* views, MoE p,
             const refine::Streams* corrections) {
    constexpr int tile = 64;
    #pragma omp for schedule(static, 2)
    for (int n = 0; n < int(jobs.size())*(dim/tile); ++n) {
        const auto& j = jobs[n/(dim/tile)];
        const auto* b = views[j.expert].banks + (Down ? 3 : 0);
        auto extra = corrections ? corrections[j.expert].data()+(Down ? 3 : 0) : nullptr;
        int lo = n%(dim/tile)*tile, hi = lo+tile;
        // A tile can straddle a bank boundary, but a dot never does.
        if (lo < b[0].rows) dispatch<2,Down>(b[0],lo,std::min(hi,b[0].rows),j,p,extra ? extra[0] : nullptr);
        lo = std::max(0,lo-b[0].rows);
        hi -= b[0].rows;
        if (hi > 0 && lo < b[1].rows) dispatch<3,Down>(b[1],lo,std::min(hi,b[1].rows),j,p,extra ? extra[1] : nullptr);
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
} // namespace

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
    const refine::Streams* corrections = nullptr;
#ifdef HY4_REFINEMENT
    corrections = refine::prepare(jobs,views);
#endif
    const float* input = p.x;
    if (p.rounded) p.x = p.rounded;
    #pragma omp parallel
    {
        if (p.rounded) {
            #pragma omp for
            for (int i = 0; i < batch; ++i)
                if (active[i]) round_token(input+i*dim,p.rounded+i*dim);
        }
        project<false>(jobs,views,p,corrections);
        if (p.rounded) {
            #pragma omp for
            for (int i = 0; i < batch*routes; ++i)
                if (active[i/routes] & (1u << (i%routes)))
                    round_token(p.mid+i*dim,p.mid+i*dim);
        }
        project<true>(jobs,views,p,corrections);
        #pragma omp for collapse(2)
        for (int t = 0; t < batch; ++t)
            for (int d = 0; d < dim; d += 64) {
                float acc[64]{};
                for (unsigned bits = active[t]; bits; bits &= bits-1) {
                    int r = t*routes + __builtin_ctz(bits);
                    for (int i = 0; i < 64; ++i)
                        acc[i] += p.gains[r]*p.part[r*dim+d+i];
                }
                std::copy_n(acc,64,p.out+t*dim+d);
            }
    }
}
void moe(const Plan& plan, const View* views, MoE p) {
    run(plan.jobs,plan.batch,views,p);
}

void grouped(const std::vector<Job>& jobs, int batch, const View* views, MoE p) {
    run(jobs,batch,views,p);
}
} // namespace hy4::cold
