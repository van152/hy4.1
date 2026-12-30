#include "moe.hpp"
#include <exception>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <type_traits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace hy4 {
namespace {
inline float half_to_float(uint16_t h) {
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) {
        if (!m) { float f; uint32_t u = s; std::memcpy(&f,&u,4); return f; }
        float v = std::ldexp(float(m), -24);
        return s ? -v : v;
    }
    if (e == 31) {
        float f; uint32_t u = s | 0x7f800000u | (m << 13); std::memcpy(&f,&u,4); return f;
    }
    float f; uint32_t u = s | ((e + 112u) << 23) | (m << 13); std::memcpy(&f,&u,4); return f;
#endif
}

// Move each vector at stripe s of a 32-column group into a contiguous
// dim/4 strip. The single-job decoder still uses plain row offsets.
template<bool Striped> inline int stripe(int i) {
    static_assert(dim%32 == 0 && gq_block%32 == 0);
    return Striped ? (i%32/8)*(dim/4)+(i/32)*8+i%8 : i;
}

template<bool Striped = false>
inline void deq_q2(const uint8_t* blk, float* w) {
    const float d = half_to_float(uint16_t(blk[80] | (blk[81] << 8)));
    const float dmin = half_to_float(uint16_t(blk[82] | (blk[83] << 8)));
    const uint8_t* sc = blk;
    const uint8_t* qs = blk + 16;
    const __m256i mask = _mm256_set1_epi8(0x03);
    #pragma GCC unroll 2
    for (int half = 0; half < 2; ++half) {
        const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + half*32));
        auto a = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc+half*8)));
        auto ds = _mm256_and_si256(a,_mm256_set1_epi32(15));
        auto ms = _mm256_srli_epi32(a,4);
        alignas(32) float scale[8], mn[8];
        _mm256_store_ps(scale,_mm256_mul_ps(_mm256_cvtepi32_ps(ds),_mm256_set1_ps(d)));
        _mm256_store_ps(mn,_mm256_mul_ps(_mm256_cvtepi32_ps(ms),_mm256_set1_ps(-dmin)));
        #pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const int sh = 2*j, g0 = half*8 + j*2, g1 = g0 + 1;
            __m256i q = _mm256_and_si256(_mm256_srl_epi16(q32, _mm_cvtsi32_si128(sh)), mask);
            __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q,1);
            __m128i c0 = lo, c1 = _mm_srli_si128(lo,8), c2 = hi, c3 = _mm_srli_si128(hi,8);
            __m256 dlv0 = _mm256_set1_ps(scale[j*2]), nml0 = _mm256_set1_ps(mn[j*2]);
            __m256 dlv1 = _mm256_set1_ps(scale[j*2+1]), nml1 = _mm256_set1_ps(mn[j*2+1]);
            _mm256_storeu_ps(w+stripe<Striped>(g0*16),   _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c0)), dlv0, nml0));
            _mm256_storeu_ps(w+stripe<Striped>(g0*16+8), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c1)), dlv0, nml0));
            _mm256_storeu_ps(w+stripe<Striped>(g1*16),   _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c2)), dlv1, nml1));
            _mm256_storeu_ps(w+stripe<Striped>(g1*16+8), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c3)), dlv1, nml1));
        }
    }
}
template<bool Striped = false>
inline void deq_q3(const uint8_t* blk, float* w) {
    const uint8_t* hm = blk;
    const uint8_t* qs = blk + 32;
    const uint8_t* s12 = blk + 96;
    const float d = half_to_float(uint16_t(blk[108] | (blk[109] << 8)));
    uint32_t a[4]{};
    std::memcpy(a, s12, 12);
    uint32_t tmp = a[2], a0 = a[0], a1 = a[1];
    a[2] = ((a0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
    a[3] = ((a1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
    a[0] = (a0 & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
    a[1] = (a1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
    int8_t scales[16];
    std::memcpy(scales, a, 16);
    const __m256i mask = _mm256_set1_epi8(0x03), four = _mm256_set1_epi8(4);
    const __m256i hm32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hm));
    #pragma GCC unroll 2
    for (int half = 0; half < 2; ++half) {
        const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + half*32));
        auto vals = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(scales+half*8)));
        auto ds = _mm256_sub_epi32(vals,_mm256_set1_epi32(32));
        alignas(32) float scale[8];
        _mm256_store_ps(scale,_mm256_mul_ps(_mm256_cvtepi32_ps(ds),_mm256_set1_ps(d)));
        #pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const int sh = 2*j, g0 = half*8 + j*2, g1 = g0 + 1;
            __m256i q = _mm256_and_si256(_mm256_srl_epi16(q32, _mm_cvtsi32_si128(sh)), mask);
            __m256i bm = _mm256_set1_epi8(char(1 << (half*4 + j)));
            __m256i set = _mm256_cmpeq_epi8(_mm256_and_si256(hm32, bm), bm);
            q = _mm256_sub_epi8(q, _mm256_andnot_si256(set, four));
            __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q,1);
            __m128i c0 = lo, c1 = _mm_srli_si128(lo,8), c2 = hi, c3 = _mm_srli_si128(hi,8);
            auto dv0 = _mm256_set1_ps(scale[j*2]), dv1 = _mm256_set1_ps(scale[j*2+1]);
            _mm256_storeu_ps(w+stripe<Striped>(g0*16),   _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c0)), dv0));
            _mm256_storeu_ps(w+stripe<Striped>(g0*16+8), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c1)), dv0));
            _mm256_storeu_ps(w+stripe<Striped>(g1*16),   _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c2)), dv1));
            _mm256_storeu_ps(w+stripe<Striped>(g1*16+8), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c3)), dv1));
        }
    }
}
template<bool Striped = false>
inline void deq_iq4_xs(const uint8_t* blk, float* w) {
    static constexpr int8_t lut8[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    const float d = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
    uint16_t sh = uint16_t(blk[2] | (blk[3] << 8));
    const uint8_t* sl = blk + 4;
    const uint8_t* qs = blk + 8;
    __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut8));
    for (int ib = 0; ib < 8; ++ib) {
        int ls = ((sl[ib/2] >> (4*(ib&1))) & 15) | (((sh >> (2*ib)) & 3) << 4);
        float dl = d * (ls - 32);
        __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + ib*16));
        for (int h = 0; h < 2; ++h) {
            __m128i nib = h ? _mm_srli_epi16(q,4) : q;
            nib = _mm_and_si128(nib,_mm_set1_epi8(0x0f));
            __m128i vals = _mm_shuffle_epi8(lut,nib);
            __m256i lo = _mm256_cvtepi8_epi32(vals);
            __m256i hi = _mm256_cvtepi8_epi32(_mm_srli_si128(vals,8));
            __m256 dv = _mm256_set1_ps(dl);
            _mm256_storeu_ps(w+stripe<Striped>(ib*32 + h*16), _mm256_mul_ps(_mm256_cvtepi32_ps(lo),dv));
            _mm256_storeu_ps(w+stripe<Striped>(ib*32 + h*16 + 8), _mm256_mul_ps(_mm256_cvtepi32_ps(hi),dv));
        }
    }
}

template<bool Striped = false>
inline void deq_q4_k(const uint8_t* blk, float* w) {
    const float d = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
    const float dmin = half_to_float(uint16_t(blk[2] | (blk[3] << 8)));
    const uint8_t* q = blk + 4;
    const uint8_t* qs = blk + 16;
    uint8_t sc[8], mn[8];
    for (int j = 0; j < 4; ++j) { sc[j] = q[j] & 63; mn[j] = q[j+4] & 63; }
    for (int j = 4; j < 8; ++j) {
        sc[j] = (q[j+4] & 15) | ((q[j-4] >> 6) << 4);
        mn[j] = (q[j+4] >> 4) | ((q[j] >> 6) << 4);
    }
    const __m128i mask = _mm_set1_epi8(0x0f);
    for (int step = 0; step < 4; ++step) {
        __m128i qa = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + step*32));
        __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + step*32 + 16));
        for (int high = 0; high < 2; ++high) {
            int g = step*2 + high;
            float ds = d * sc[g], dm = dmin * mn[g];
            __m256 dsv = _mm256_set1_ps(ds), dmv = _mm256_set1_ps(dm);
            __m128i a = high ? _mm_srli_epi16(qa,4) : qa;
            __m128i b = high ? _mm_srli_epi16(qb,4) : qb;
            a = _mm_and_si128(a,mask); b = _mm_and_si128(b,mask);
            auto conv = [&](__m128i v) {
                return _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v)),dsv),dmv);
            };
            _mm256_storeu_ps(w+stripe<Striped>(g*32 +  0), conv(a));
            _mm256_storeu_ps(w+stripe<Striped>(g*32 +  8), conv(_mm_srli_si128(a,8)));
            _mm256_storeu_ps(w+stripe<Striped>(g*32 + 16), conv(b));
            _mm256_storeu_ps(w+stripe<Striped>(g*32 + 24), conv(_mm_srli_si128(b,8)));
        }
    }
}

template<bool Striped = false>
inline void deq_row(const uint8_t* row, uint8_t type, float* w) {
    const GQuant t = GQuant(type);
    const int bb = gq_block_bytes(t);
    constexpr int step = Striped ? gq_block/4 : gq_block;
    switch (t) {
        case GQuant::Q2_K:
            for (int b = 0; b < gq_blocks_per_row; ++b) deq_q2<Striped>(row + b*bb, w + b*step);
            break;
        case GQuant::Q3_K:
            for (int b = 0; b < gq_blocks_per_row; ++b) deq_q3<Striped>(row + b*bb, w + b*step);
            break;
        case GQuant::IQ4_XS:
            for (int b = 0; b < gq_blocks_per_row; ++b) deq_iq4_xs<Striped>(row + b*bb, w + b*step);
            break;
        case GQuant::Q4_K:
            for (int b = 0; b < gq_blocks_per_row; ++b) deq_q4_k<Striped>(row + b*bb, w + b*step);
            break;
        default:
            throw std::invalid_argument("unsupported compact expert quant type");
    }
}

inline float hsum(__m256 a) {
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a,1));
    b = _mm_add_ps(b, _mm_movehl_ps(b,b));
    return _mm_cvtss_f32(_mm_add_ss(b,_mm_shuffle_ps(b,b,0x55)));
}

// Three simultaneous dots use 12 YMM accumulators. Preserve the four-way
// reduction used by the fused K1/K2 kernels, including the order of adds.
template<int N>
inline void dot_strip(const float* w, const float* const* xs, float* out) {
    static_assert(N >= 1 && N <= 3);
    __m256 acc[N][4]{};
    for (int k = 0; k < dim; k += 32) {
        #pragma GCC unroll 4
        for (int u = 0; u < 4; ++u) {
            const __m256 v = _mm256_load_ps(w+k+8*u);
            #pragma GCC unroll 3
            for (int b = 0; b < N; ++b)
                acc[b][u] = _mm256_fmadd_ps(v,_mm256_loadu_ps(xs[b]+k+8*u),acc[b][u]);
        }
    }
    #pragma GCC unroll 3
    for (int b = 0; b < N; ++b) {
        auto s0 = _mm256_add_ps(acc[b][0],acc[b][1]);
        auto s1 = _mm256_add_ps(acc[b][2],acc[b][3]);
        out[b] = hsum(_mm256_add_ps(s0,s1));
    }
}

inline void dot_rows(const float* w, const float* const* xs, float* out, int n) {
    int b = 0;
    for (; b+3 <= n; b += 3) dot_strip<3>(w,xs+b,out+b);
    if (n-b == 2) dot_strip<2>(w,xs+b,out+b);
    if (n-b == 1) dot_strip<1>(w,xs+b,out+b);
}

template<int T, int B>
inline void row_dot_fused(const uint8_t* row, const float* const* xs, float* out) {
    constexpr int BB = T == int(GQuant::Q2_K) ? 84 : 110;
    const __m256i mask = _mm256_set1_epi8(0x03);
    const __m256i four = _mm256_set1_epi8(4);
    #pragma GCC unroll 4
    for (int b0 = 0; b0 < B; b0 += 2) {
        __m256 a0[4]{}, a1[4]{};
        for (int blk = 0; blk < gq_blocks_per_row; ++blk) {
            const uint8_t* blk_p = row + blk*BB;
            alignas(32) float dl_tab[16], nml_tab[16];
            float d;
            if constexpr (T == int(GQuant::Q2_K)) {
                d = half_to_float(uint16_t(blk_p[80] | (blk_p[81] << 8)));
                float dmin = half_to_float(uint16_t(blk_p[82] | (blk_p[83] << 8)));
                __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_p));
                const __m128i m0f = _mm_set1_epi8(0x0f);
                __m128i lo = _mm_and_si128(sb, m0f);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(sb, 4), m0f);
                __m256 dv = _mm256_set1_ps(d), nmv = _mm256_set1_ps(-dmin);
                __m256i l0 = _mm256_cvtepu8_epi32(lo), l1 = _mm256_cvtepu8_epi32(_mm_srli_si128(lo,8));
                __m256i h0 = _mm256_cvtepu8_epi32(hi), h1 = _mm256_cvtepu8_epi32(_mm_srli_si128(hi,8));
                _mm256_store_ps(dl_tab,    _mm256_mul_ps(_mm256_cvtepi32_ps(l0), dv));
                _mm256_store_ps(dl_tab+8,  _mm256_mul_ps(_mm256_cvtepi32_ps(l1), dv));
                _mm256_store_ps(nml_tab,   _mm256_mul_ps(_mm256_cvtepi32_ps(h0), nmv));
                _mm256_store_ps(nml_tab+8, _mm256_mul_ps(_mm256_cvtepi32_ps(h1), nmv));
            } else {
                d = half_to_float(uint16_t(blk_p[108] | (blk_p[109] << 8)));
                uint32_t a[4]{};
                std::memcpy(a, blk_p + 96, 12);
                uint32_t tmp = a[2], a0w = a[0], a1w = a[1];
                a[2] = ((a0w >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
                a[3] = ((a1w >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
                a[0] = (a0w & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
                a[1] = (a1w & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
                __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
                __m256i s0 = _mm256_cvtepi8_epi32(sb), s1 = _mm256_cvtepi8_epi32(_mm_srli_si128(sb,8));
                __m256 dv = _mm256_set1_ps(d), bias = _mm256_set1_ps(-32.f);
                _mm256_store_ps(dl_tab,    _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(s0), bias), dv));
                _mm256_store_ps(dl_tab+8,  _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(s1), bias), dv));
            }
            const __m256i hm32 = (T == int(GQuant::Q3_K))
                ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk_p))
                : _mm256_setzero_si256();
            const uint8_t* qs = blk_p + (T == int(GQuant::Q2_K) ? 16 : 32);
            #pragma GCC unroll 2
            for (int half = 0; half < 2; ++half) {
                const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + half*32));
                #pragma GCC unroll 4
                for (int j = 0; j < 4; ++j) {
                    const int sh = 2*j, g0 = half*8 + j*2, g1 = g0 + 1;
                    __m256i q = _mm256_and_si256(_mm256_srl_epi16(q32, _mm_cvtsi32_si128(sh)), mask);
                    float dl0 = dl_tab[g0], dl1 = dl_tab[g1], ml0 = 0.f, ml1 = 0.f;
                    if constexpr (T == int(GQuant::Q2_K)) {
                        ml0 = -nml_tab[g0]; ml1 = -nml_tab[g1];
                    } else {
                        __m256i bm = _mm256_set1_epi8(char(1 << (half*4 + j)));
                        __m256i set = _mm256_cmpeq_epi8(_mm256_and_si256(hm32, bm), bm);
                        q = _mm256_sub_epi8(q, _mm256_andnot_si256(set, four));
                    }
                    __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q,1);
                    __m128i c0 = lo, c1 = _mm_srli_si128(lo,8), c2 = hi, c3 = _mm_srli_si128(hi,8);
                    __m256 f0,f1,f2,f3;
                    if constexpr (T == int(GQuant::Q2_K)) {
                        __m256 dlv0 = _mm256_set1_ps(dl0), nml0 = _mm256_set1_ps(-ml0);
                        __m256 dlv1 = _mm256_set1_ps(dl1), nml1 = _mm256_set1_ps(-ml1);
                        f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c0)), dlv0, nml0);
                        f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c1)), dlv0, nml0);
                        f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c2)), dlv1, nml1);
                        f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c3)), dlv1, nml1);
                    } else {
                        __m256 dv0 = _mm256_set1_ps(dl0), dv1 = _mm256_set1_ps(dl1);
                        f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c0)), dv0);
                        f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c1)), dv0);
                        f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c2)), dv1);
                        f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c3)), dv1);
                    }
                    const int col = blk*256 + g0*16;
                    const float* xp = xs[b0] + col;
                    a0[0] = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp),    a0[0]);
                    a0[1] = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp+8),  a0[1]);
                    a0[2] = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp+16), a0[2]);
                    a0[3] = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp+24), a0[3]);
                    if (b0 + 1 < B) {
                        const float* xp1 = xs[b0+1] + col;
                        a1[0] = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp1),    a1[0]);
                        a1[1] = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp1+8),  a1[1]);
                        a1[2] = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp1+16), a1[2]);
                        a1[3] = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp1+24), a1[3]);
                    }
                }
            }
        }
        out[b0] = hsum(_mm256_add_ps(_mm256_add_ps(a0[0],a0[1]), _mm256_add_ps(a0[2],a0[3])));
        if (b0 + 1 < B)
            out[b0+1] = hsum(_mm256_add_ps(_mm256_add_ps(a1[0],a1[1]), _mm256_add_ps(a1[2],a1[3])));
    }
}
template<int T>
inline void row_dot_fused_gu(const uint8_t* rg, const uint8_t* ru, const float* x,
                             float* outg, float* outu) {
    constexpr int BB = T == int(GQuant::Q2_K) ? 84 : 110;
    const __m256i mask = _mm256_set1_epi8(0x03);
    const __m256i four = _mm256_set1_epi8(4);
    __m256 ag[4]{}, au[4]{};
    for (int blk = 0; blk < gq_blocks_per_row; ++blk) {
        const uint8_t* gb = rg + blk*BB;
        const uint8_t* ub = ru + blk*BB;
        alignas(32) float gdl[16], gnml[16], udl[16], unml[16];
        if constexpr (T == int(GQuant::Q2_K)) {
            float gd = half_to_float(uint16_t(gb[80] | (gb[81] << 8)));
            float gdm = half_to_float(uint16_t(gb[82] | (gb[83] << 8)));
            float ud = half_to_float(uint16_t(ub[80] | (ub[81] << 8)));
            float udm = half_to_float(uint16_t(ub[82] | (ub[83] << 8)));
            const __m128i m0f = _mm_set1_epi8(0x0f);
            auto tables = [&](const uint8_t* bp, float d, float dm, float* dl, float* nml) {
                __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp));
                __m128i lo = _mm_and_si128(sb, m0f);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(sb,4), m0f);
                __m256 dv = _mm256_set1_ps(d), nmv = _mm256_set1_ps(-dm);
                __m256i l0 = _mm256_cvtepu8_epi32(lo), l1 = _mm256_cvtepu8_epi32(_mm_srli_si128(lo,8));
                __m256i h0 = _mm256_cvtepu8_epi32(hi), h1 = _mm256_cvtepu8_epi32(_mm_srli_si128(hi,8));
                _mm256_store_ps(dl,    _mm256_mul_ps(_mm256_cvtepi32_ps(l0), dv));
                _mm256_store_ps(dl+8,  _mm256_mul_ps(_mm256_cvtepi32_ps(l1), dv));
                _mm256_store_ps(nml,   _mm256_mul_ps(_mm256_cvtepi32_ps(h0), nmv));
                _mm256_store_ps(nml+8, _mm256_mul_ps(_mm256_cvtepi32_ps(h1), nmv));
            };
            tables(gb, gd, gdm, gdl, gnml);
            tables(ub, ud, udm, udl, unml);
        } else {
            auto tables = [&](const uint8_t* bp, float* dl) {
                float d = half_to_float(uint16_t(bp[108] | (bp[109] << 8)));
                uint32_t a[4]{};
                std::memcpy(a, bp + 96, 12);
                uint32_t tmp = a[2], a0w = a[0], a1w = a[1];
                a[2] = ((a0w >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
                a[3] = ((a1w >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
                a[0] = (a0w & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
                a[1] = (a1w & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
                __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
                __m256i s0 = _mm256_cvtepi8_epi32(sb), s1 = _mm256_cvtepi8_epi32(_mm_srli_si128(sb,8));
                __m256 dv = _mm256_set1_ps(d), bias = _mm256_set1_ps(-32.f);
                _mm256_store_ps(dl,   _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(s0), bias), dv));
                _mm256_store_ps(dl+8, _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(s1), bias), dv));
            };
            tables(gb, gdl); tables(ub, udl);
        }
        const uint8_t* gqs = gb + (T == int(GQuant::Q2_K) ? 16 : 32);
        const uint8_t* uqs = ub + (T == int(GQuant::Q2_K) ? 16 : 32);
        const __m256i ghm = (T == int(GQuant::Q3_K))
            ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gb)) : _mm256_setzero_si256();
        const __m256i uhm = (T == int(GQuant::Q3_K))
            ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ub)) : _mm256_setzero_si256();
        #pragma GCC unroll 2
        for (int half = 0; half < 2; ++half) {
            const __m256i gq32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gqs + half*32));
            const __m256i uq32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uqs + half*32));
            #pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const int sh = 2*j, g0 = half*8 + j*2, g1 = g0 + 1;
                const int col = blk*256 + g0*16;
                __m256 x0 = _mm256_loadu_ps(x + col), x1 = _mm256_loadu_ps(x + col + 8);
                __m256 x2 = _mm256_loadu_ps(x + col + 16), x3 = _mm256_loadu_ps(x + col + 24);
                auto apply = [&](auto tag) {
                    constexpr bool isup = decltype(tag)::value;
                    __m256i q = _mm256_and_si256(_mm256_srl_epi16(isup ? uq32 : gq32, _mm_cvtsi32_si128(sh)), mask);
                    if constexpr (T == int(GQuant::Q3_K)) {
                        __m256i bm = _mm256_set1_epi8(char(1 << (half*4 + j)));
                        __m256i hm = isup ? uhm : ghm;
                        __m256i set = _mm256_cmpeq_epi8(_mm256_and_si256(hm, bm), bm);
                        q = _mm256_sub_epi8(q, _mm256_andnot_si256(set, four));
                    }
                    __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q,1);
                    __m128i c0 = lo, c1 = _mm_srli_si128(lo,8), c2 = hi, c3 = _mm_srli_si128(hi,8);
                    const float* dl = isup ? udl : gdl;
                    const float* nml = isup ? unml : gnml;
                    __m256 f0,f1,f2,f3;
                    if constexpr (T == int(GQuant::Q2_K)) {
                        __m256 d0 = _mm256_set1_ps(dl[g0]), n0 = _mm256_set1_ps(nml[g0]);
                        __m256 d1 = _mm256_set1_ps(dl[g1]), n1 = _mm256_set1_ps(nml[g1]);
                        f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c0)), d0, n0);
                        f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c1)), d0, n0);
                        f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c2)), d1, n1);
                        f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c3)), d1, n1);
                    } else {
                        __m256 d0 = _mm256_set1_ps(dl[g0]), d1 = _mm256_set1_ps(dl[g1]);
                        f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c0)), d0);
                        f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c1)), d0);
                        f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c2)), d1);
                        f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c3)), d1);
                    }
                    if constexpr (isup) {
                        au[0] = _mm256_fmadd_ps(f0, x0, au[0]);
                        au[1] = _mm256_fmadd_ps(f1, x1, au[1]);
                        au[2] = _mm256_fmadd_ps(f2, x2, au[2]);
                        au[3] = _mm256_fmadd_ps(f3, x3, au[3]);
                    } else {
                        ag[0] = _mm256_fmadd_ps(f0, x0, ag[0]);
                        ag[1] = _mm256_fmadd_ps(f1, x1, ag[1]);
                        ag[2] = _mm256_fmadd_ps(f2, x2, ag[2]);
                        ag[3] = _mm256_fmadd_ps(f3, x3, ag[3]);
                    }
                };
                apply(std::integral_constant<bool,false>{});
                apply(std::integral_constant<bool,true>{});
            }
        }
    }
    *outg = hsum(_mm256_add_ps(_mm256_add_ps(ag[0],ag[1]), _mm256_add_ps(ag[2],ag[3])));
    *outu = hsum(_mm256_add_ps(_mm256_add_ps(au[0],au[1]), _mm256_add_ps(au[2],au[3])));
}
template<int B, bool Down>
void panel_q(MoE p, const Job& j, int start, int stop) {
    const auto e = p.qviews[j.expert];
    const float* xs[B];
    for (int b = 0; b < B; ++b) {
        int r = j.route[b < j.count ? b : 0];
        xs[b] = Down ? p.mid + r*dim : p.x + (r/routes)*dim;
    }
    alignas(32) float w[dim];
    const uint8_t gt = p.qtype[0], ut = p.qtype[1], dt = p.qtype[2];
    // Always keep the same four-way FP32 accumulation order for K1 and K8.
    // Fuse unpacking for short jobs; larger jobs reuse a decoded row.
    auto project = [&](const uint8_t* src, uint8_t t, float* dst) {
        if constexpr (B <= 2) {
            if (t == uint8_t(GQuant::Q2_K)) return row_dot_fused<int(GQuant::Q2_K),B>(src,xs,dst);
            if (t == uint8_t(GQuant::Q3_K)) return row_dot_fused<int(GQuant::Q3_K),B>(src,xs,dst);
        }
        deq_row(src,t,w);
        dot_rows(w,xs,dst,B);
    };
    for (int row = start; row < stop; ++row) {
        float a[B], u[B];
        if constexpr (Down) {
            project(e.down + size_t(row)*gq_row_bytes(GQuant(dt)),dt,a);
            for (int b = 0; b < B; ++b)
                if (b < j.count) p.part[j.route[b]*dim + row] = a[b];
        } else {
            const uint8_t* sg = e.gate + size_t(row)*gq_row_bytes(GQuant(gt));
            const uint8_t* su = e.up + size_t(row)*gq_row_bytes(GQuant(ut));
            if (B == 1 && gt == ut && gt == uint8_t(GQuant::Q2_K))
                row_dot_fused_gu<int(GQuant::Q2_K)>(sg,su,xs[0],a,u);
            else if (B == 1 && gt == ut && gt == uint8_t(GQuant::Q3_K))
                row_dot_fused_gu<int(GQuant::Q3_K)>(sg,su,xs[0],a,u);
            else {
                project(sg,gt,a);
                project(su,ut,u);
            }
            for (int b = 0; b < B; ++b) if (b < j.count) {
                float gate = std::min(10.f, a[b]);
                p.mid[j.route[b]*dim + row] = gate/(1.f+std::exp(-gate))*std::clamp(u[b],-10.f,10.f);
            }
        }
    }
}

// The four independent K stripes reduce in the same order as dot_strip.
// Each pass uses 12 YMM accumulators (4 weight rows x 3 token rows).
// Interleave the token groups within one K stripe. Four rows of
// decoded weights for the stripe fit in 6 KiB instead of 24 KiB.
// Save pairwise partials in bounded chunks to keep them in L1 too.
constexpr int strip_jobs = 12, strip_routes = strip_jobs*max_batch;
constexpr int stripe_groups = 8;
template<int B>
inline void panel_dots(const float (&weights)[4][dim], const float* const* xs,
                       float (&out)[4][strip_routes], int base, int groups = 1) {
    static_assert(B >= 1 && B <= 3);
    __m256 partial[2][B == 3 ? stripe_groups : 1][4][B];
    #pragma GCC unroll 1
    for (int s = 0; s < 4; ++s) {
        for (int g = 0; g < groups; ++g) {
            const int col = base+g*B;
            __m256 acc[4][B]{};
            #pragma GCC unroll 2
            for (int i = s*(dim/4); i < (s+1)*(dim/4); i += 8) {
                __m256 x[B];
                #pragma GCC unroll 3
                for (int b = 0; b < B; ++b) x[b] = _mm256_loadu_ps(xs[col+b]+i);
                #pragma GCC unroll 4
                for (int r = 0; r < 4; ++r) {
                    auto v = _mm256_load_ps(weights[r]+i);
                    #pragma GCC unroll 3
                    for (int b = 0; b < B; ++b)
                        acc[r][b] = _mm256_fmadd_ps(v,x[b],acc[r][b]);
                }
            }
            for (int r = 0; r < 4; ++r) for (int b = 0; b < B; ++b) {
                auto& sum = partial[s/2][g][r][b];
                sum = (s&1) ? _mm256_add_ps(sum,acc[r][b]) : acc[r][b];
                if (s == 3) out[r][col+b] = hsum(_mm256_add_ps(partial[0][g][r][b],sum));
            }
        }
    }
}

// Consecutive jobs share one expert. Process two gate/up pairs or four
// down rows together. Row scratch is thread-local, never a repacked model.
template<bool Down>
void grouped_panel(MoE p, int first, int end, int row0, int row1) {
    const float* xs[strip_routes];
    float* dest[strip_routes];
    const auto e = p.qviews[p.jobs[first].expert];
    alignas(32) float weights[4][dim], y[4][strip_routes];
    for (int base = first; base < end; base += strip_jobs) {
        int count = 0;
        for (int j = base; j < std::min(base+strip_jobs,end); ++j) {
            const auto& job = p.jobs[j];
            for (int k = 0; k < job.count; ++k) {
                const int r = job.route[k];
                xs[count] = Down ? p.mid+r*dim : p.part+(r/routes)*dim;
                dest[count++] = (Down ? p.part : p.mid)+r*dim;
            }
        }
        for (int row = row0; row < row1; row += (Down ? 4 : 2)) {
            for (int i = 0; i < 4; ++i) {
                const auto src = Down ? e.down : (i%2 ? e.up : e.gate);
                const auto type = p.qtype[Down ? 2 : i%2];
                const size_t offset = size_t(row+(Down ? i : i/2))*gq_row_bytes(GQuant(type));
                deq_row<true>(src+offset,type,weights[i]);
            }
            int b = 0;
            while (b+3 <= count) {
                const int n = std::min(stripe_groups,(count-b)/3);
                panel_dots<3>(weights,xs,y,b,n);
                b += 3*n;
            }
            if (count-b == 2) panel_dots<2>(weights,xs,y,b);
            if (count-b == 1) panel_dots<1>(weights,xs,y,b);
            for (int j = 0; j < count; ++j) {
                if constexpr (Down) {
                    for (int i = 0; i < 4; ++i) dest[j][row+i] = y[i][j];
                } else {
                    for (int i = 0; i < 2; ++i) {
                        float v = std::min(10.f,y[2*i][j]);
                        dest[j][stripe<true>(row+i)] = v/(1.f+std::exp(-v))*std::clamp(y[2*i+1][j],-10.f,10.f);
                    }
                }
            }
        }
    }
}

template<bool Down, int block>
void grouped_blocks(MoE p, const std::vector<int>& offsets, int prefix) {
    constexpr int per_expert = dim/block;
    static_assert(block%4 == 0 && dim%block == 0);
    const int tasks = (int(offsets.size())-1-prefix)*per_expert;
    #pragma omp for schedule(dynamic,2)
    for (int i = 0; i < tasks; ++i) {
        // Spread the first wave across independent inputs, not twelve
        // simultaneous readers of one freshly produced high-fanout mid.
        // Keep adjacent block pairs together and retain longest-first
        // priority between small groups of experts.
        constexpr int group = 6;
        static_assert(per_expert%2 == 0);
        const int base = prefix+i/(group*per_expert)*group;
        const int count = std::min(group,int(offsets.size())-1-base);
        const int pair = (i%(group*per_expert))/2;
        const int e = base+pair%count;
        const int row = (pair/count*2+i%2)*block;
        const int first = offsets[e], end = offsets[e+1];
        if (first == end) continue;
        const Job& j = p.jobs[first];
        // Use the same test in both passes: fused jobs use plain mid,
        // grouped jobs emit and consume striped mid even for a short tail.
        if (first+1 == end && j.count == 1) panel_q<1,Down>(p,j,row,row+block);
        else if (first+1 == end && j.count == 2) panel_q<2,Down>(p,j,row,row+block);
        else grouped_panel<Down>(p,first,end,row,row+block);
    }
}

template<bool Down>
void grouped_pass(MoE p, const std::vector<int>& offsets, int prefix = 0) {
    // Large cold lists have enough independent experts to amortize a
    // longer row run. Keep the fine-grained split for short prompt tails.
    if (int(offsets.size())-1-prefix >= 48) grouped_blocks<Down,256>(p,offsets,prefix);
    else grouped_blocks<Down,64>(p,offsets,prefix);
}

template<bool Down>
void project_q(MoE p, int jobs) {
    static constexpr auto kernels = std::array{
        panel_q<1,Down>, panel_q<2,Down>, panel_q<3,Down>, panel_q<4,Down>,
        panel_q<5,Down>, panel_q<6,Down>, panel_q<7,Down>, panel_q<8,Down>};
#ifdef _OPENMP
    if (p.jobs[jobs-1].count == 1) {
        constexpr int rows = 16;
        int id = omp_get_thread_num(), team = omp_get_num_threads();
        int units = jobs*(dim/rows);
        int begin = (units*id/team)*rows, end = (units*(id+1)/team)*rows;
        while (begin < end) {
            const auto& j = p.jobs[begin/dim];
            int row = begin%dim, length = std::min(dim-row,end-begin);
            kernels[j.count-1](p,j,row,row+length);
            begin += length;
        }
        #pragma omp barrier
        return;
    }
#endif
    constexpr int block = 64;
    #pragma omp for schedule(dynamic,1)
    for (int n = 0; n < jobs*(dim/block); ++n) {
        const auto& j = p.jobs[jobs-1-n/(dim/block)];
        int row = (n%(dim/block))*block;
        kernels[j.count-1](p,j,row,row+block);
    }
}
} // namespace

void cpu_moe_q(const Plan& plan, MoE p) {
    if (plan.jobs.empty()) {
        std::fill_n(p.out,plan.batch*dim,0.f);
        return;
    }
    unsigned active[max_batch]{};
    for (const auto& j : plan.jobs)
        for (int b = 0; b < j.count; ++b) {
            int r = j.route[b];
            active[r/routes] |= 1u << (r%routes);
        }
    #pragma omp parallel
    {
        project_q<false>(p,int(plan.jobs.size()));
        project_q<true>(p,int(plan.jobs.size()));
        #pragma omp for collapse(2) nowait
        for (int t = 0; t < plan.batch; ++t)
            for (int d = 0; d < dim; d += 64) {
                float acc[64]{};
                for (unsigned bits = active[t]; bits; bits &= bits-1) {
                    int r = t*routes + __builtin_ctz(bits);
                    for (int i = 0; i < 64; ++i) acc[i] += p.gains[r]*p.part[r*dim+d+i];
                }
                std::copy_n(acc,64,p.out+t*dim+d);
            }
    }
}

void cpu_grouped_q(MoE p, const std::vector<int>& offsets, const uint16_t* mask, int batch,
                   int prefix, const std::function<const float*()>& fetch,
                   const std::function<void()>& issue) {
    if (prefix < 0 || prefix >= int(offsets.size()) || (prefix && !fetch))
        throw std::invalid_argument("invalid gate prefix");
    for (int i = 0; i < prefix; ++i) {
        int begin = offsets[i], end = offsets[i+1];
        if (begin >= end || (begin+1 == end && p.jobs[begin].count <= 2))
            throw std::invalid_argument("unstriped gate prefix");
    }
    std::exception_ptr failure;
    auto up = [&] {
        // p.part is unused until the down pass. One striped input per
        // active token suffices, regardless of how many experts use it.
        // Both omp-for barriers are required before reusing this scratch.
        #pragma omp for schedule(static)
        for (int i = 0; i < batch; ++i) {
            if (!mask[i]) continue;
            for (int j = 0; j < dim; j += 8)
                _mm256_storeu_ps(p.part+i*dim+stripe<true>(j),_mm256_loadu_ps(p.x+i*dim+j));
        }
        // No implicit barrier at master exit. The team can start the
        // first dynamic tasks while the caller submits the next GPU tile.
        // Never let an exception escape the OpenMP structured block.
        #pragma omp master
        {
            if (issue) {
                try { issue(); }
                catch (...) { failure = std::current_exception(); }
            }
        }
        grouped_pass<false>(p,offsets,prefix);
    };
    auto down = [&] {
        grouped_pass<true>(p,offsets);
        #pragma omp for nowait
        for (int t = 0; t < batch; ++t) {
            auto y = p.out+t*dim;
            std::fill_n(y,dim,0.f);
            for (int j = 0; j < routes; ++j) if (mask[t] & (1u<<j)) {
                int r = t*routes+j;
                for (int d = 0; d < dim; ++d) y[d] += p.gains[r]*p.part[r*dim+d];
            }
        }
    };
    if (!prefix) {
        #pragma omp parallel
        { up(); down(); }
        if (failure) std::rethrow_exception(failure);
        return;
    }
    // Wait outside OpenMP: errors must propagate on the submitting thread.
    #pragma omp parallel
    { up(); }
    if (failure) std::rethrow_exception(failure);
    const float* gu = fetch();
    if (!gu) throw std::invalid_argument("missing gate results");
    const int count = offsets[prefix]*max_batch;
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < count; ++i) {
            const auto& job = p.jobs[i/max_batch];
            int b = i%max_batch;
            if (b >= job.count) continue;
            auto gate = gu+2*i*dim;
            auto dst = p.mid+job.route[b]*dim;
            for (int d = 0; d < dim; ++d) {
                float v = std::min(10.f,gate[d]);
                dst[stripe<true>(d)] = v/(1.f+std::exp(-v))*std::clamp(gate[dim+d],-10.f,10.f);
            }
        }
        down();
    }
}
} // namespace hy4
