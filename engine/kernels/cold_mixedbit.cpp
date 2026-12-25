#include "cold_mixedbit.hpp"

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

struct Packets { __m128i v[4]; };
inline __m128i load16(const uint8_t* p) {
    __m128i v;
    std::memcpy(&v, p, 16);
    return v;
}
template<int B> inline Packets packets(const uint8_t* p) {
    auto a = load16(p), b = load16(p+16);
    if constexpr (B == 2) {
        return {{_mm_cvtepu16_epi32(a), _mm_cvtepu16_epi32(_mm_srli_si128(a, 8)),
                 _mm_cvtepu16_epi32(b), _mm_cvtepu16_epi32(_mm_srli_si128(b, 8))}};
    } else if constexpr (B == 3) {
        // Four triples per lane; never load a fourth vector at the page edge.
        auto c = load16(p+32);
        auto mask = _mm_setr_epi8(0,1,2,-128, 3,4,5,-128, 6,7,8,-128, 9,10,11,-128);
        return {{_mm_shuffle_epi8(a, mask),
                 _mm_shuffle_epi8(_mm_alignr_epi8(b,a,12), mask),
                 _mm_shuffle_epi8(_mm_alignr_epi8(c,b,8), mask),
                 _mm_shuffle_epi8(_mm_srli_si128(c,4), mask)}};
    } else {
        return {{a,b,load16(p+32),load16(p+48)}};
    }
}

template<int B, int S = 0>
inline __m256 unpack(__m256i v, __m256 bias) {
    auto sh = _mm256_setr_epi32(S,S+B,S+2*B,S+3*B,S+4*B,S+5*B,S+6*B,S+7*B);
    v = _mm256_and_si256(_mm256_srlv_epi32(v,sh),_mm256_set1_epi32((1<<B)-1));
    return _mm256_sub_ps(_mm256_castsi256_ps(
        _mm256_or_si256(v,_mm256_set1_epi32(0x4b000000))),bias);
}
template<int B, int J>
inline __m256 unpack(__m128i packet, __m256 bias) {
    return unpack<B>(_mm256_broadcastd_epi32(_mm_srli_si128(packet,4*J)),bias);
}

// One broadcast feeds both live rows. W2 repeats the low 16 bits; no
// shift selects a bit from the high copy. W3's last triple is in bits
// 8..31 of the last in-bounds dword, even at the end of a mapped page.
template<int B, bool Tail = false>
inline __m256 direct(const uint8_t* p, __m256 bias) {
    __m256i v;
    if constexpr (B == 2) {
        short word;
        std::memcpy(&word,p,2);
        v = _mm256_set1_epi16(word);
    } else {
        int word;
        std::memcpy(&word,p-int(Tail),4);
        v = _mm256_set1_epi32(word);
    }
    return unpack<B,Tail ? 8 : 0>(v,bias);
}

template<int B, bool Low = true, typename Fn>
inline void decode(const uint8_t* p, int z, Fn fn) {
    auto bias = _mm256_set1_ps(8388608.f + z);
    if constexpr (Low) {
        constexpr int count = B == 3 ? 15 : 16;
        #pragma GCC unroll 16
        for (int i = 0; i < count; ++i)
            fn(8*i,direct<B>(p+B*i,bias));
        if constexpr (B == 3) fn(120,direct<3,true>(p+45,bias));
        return;
    }
    auto words = packets<B>(p);
    for (int i = 0; i < 4; ++i) {
        fn(32*i,    unpack<B,0>(words.v[i],bias));
        fn(32*i+8,  unpack<B,1>(words.v[i],bias));
        fn(32*i+16, unpack<B,2>(words.v[i],bias));
        fn(32*i+24, unpack<B,3>(words.v[i],bias));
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
        decode<B,(M <= 2)>(bank.codes+k*16*B, B == 4 ? 8 : bank.zeros[k], [&](int i, __m256 w) {
            for (int t = 0; t < M; ++t)
                group[t] = _mm256_fmadd_ps(w,_mm256_loadu_ps(x[t]+128*g+i),group[t]);
        });
        auto scale = _mm256_set1_ps(bf16(u16(bank.scales+2*k)));
        for (int t = 0; t < M; ++t)
            acc[t] = _mm256_fmadd_ps(group[t],scale,acc[t]);
    }
    for (int t = 0; t < M; ++t) y[t] = horizontal(acc[t]);
}

// Split wide M to keep group and row accumulators resident on 16-YMM Zen 2.
template<int B, int M, bool Down>
void stripe(const Bank& b, int lo, int hi, const Job& job, MoE p, int base = 0) {
    if constexpr (M > 4) {
        stripe<B,4,Down>(b,lo,hi,job,p);
        stripe<B,M-4,Down>(b,lo,hi,job,p,4);
    } else {
        const float* x[M];
        float* dst[M];
        for (int t = 0; t < M; ++t) {
            int r = job.route[base+t];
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
}

template<int B, bool Down>
void dispatch(const Bank& b, int lo, int hi, const Job& job, MoE p) {
    using Kernel = void(*)(const Bank&,int,int,const Job&,MoE,int);
    static constexpr Kernel kernels[] = {
        stripe<B,1,Down>, stripe<B,2,Down>, stripe<B,3,Down>, stripe<B,4,Down>,
        stripe<B,5,Down>, stripe<B,6,Down>, stripe<B,7,Down>, stripe<B,8,Down>
    };
    kernels[job.count-1](b,lo,hi,job,p,0);
}

template<bool Down>
void project(const std::vector<Job>& jobs, const View* views, MoE p) {
    constexpr int tile = 64;
    #pragma omp for schedule(static, 4)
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

static void run(const std::vector<Job>& jobs, int batch, bool partial, const View* views, MoE p) {
    if (partial) {
        std::fill_n(p.part,batch*routes*dim,0.f);
        if (p.rounded) std::fill_n(p.mid,batch*routes*dim,0.f);
    }
    const float* input = p.x;
    if (p.rounded) p.x = p.rounded;
    #pragma omp parallel
    {
        if (p.rounded) {
            #pragma omp for
            for (int i = 0; i < batch; ++i)
                round_token(input+i*dim,p.rounded+i*dim);
        }
        project<false>(jobs,views,p);
        if (p.rounded) {
            #pragma omp for
            for (int i = 0; i < batch*routes; ++i)
                round_token(p.mid+i*dim,p.mid+i*dim);
        }
        project<true>(jobs,views,p);
        #pragma omp for collapse(2)
        for (int t = 0; t < batch; ++t)
            for (int d = 0; d < dim; d += 64) {
                float acc[64]{};
                for (int r = t*routes; r < (t+1)*routes; ++r)
                    for (int i = 0; i < 64; ++i)
                        acc[i] += p.gains[r]*p.part[r*dim+d+i];
                std::copy_n(acc,64,p.out+t*dim+d);
            }
    }
}
void moe(const Plan& plan, const View* views, MoE p) {
    run(plan.jobs,plan.batch,plan.partial,views,p);
}

void grouped(const std::vector<Job>& jobs, int batch, const View* views, MoE p) {
    run(jobs,batch,true,views,p);
}
} // namespace hy4::cold
