#pragma once
#include "../kernels/moe.hpp"
#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace hy4::target::routing_detail {
// The runner-up in each of eight disjoint stripes gives sixteen scores
// at or above their minimum. Keep equality (including +/-0), and compute
// an independent bound for resident-only backfill. Missing lanes have
// -infinity as their bound and therefore cannot hide a needed fallback.
struct Stripes {
    __m256 best = _mm256_set1_ps(-INFINITY), second = best;
    void offer(__m256 v) {
        second = _mm256_max_ps(second,_mm256_min_ps(best,v));
        best = _mm256_max_ps(best,v);
    }
    __m256 floor() const {
        float lane[8];
        _mm256_storeu_ps(lane,second);
        return _mm256_set1_ps(*std::min_element(lane,lane+8));
    }
};

// A larger integer wins. No mantissa bits are dropped. An exact tie
// prefers the lower expert ID; bit 63 is reserved for the second pass.
using Key = uint64_t;
inline Key key(float score, int e) {
    uint32_t u;
    std::memcpy(&u,&score,sizeof u);
    if (!(u<<1)) u = 0; // signed zero is a tie
    u ^= (u>>31) ? ~0u : 0x80000000u;
    return Key(u)*experts+experts-1-e;
}
inline int expert(Key k) { return experts-1-int(k&(experts-1)); }

// Partition only the leading, at most 16, keys. Retain every displaced
// key for the second pass; sorting the entire candidate array is wasteful.
inline void pick(Key* keys, int n, int want) {
    if (!want || want == n) return;
    std::sort(keys,keys+want,std::greater<Key>{});
    for (int i = want; i < n; ++i) {
        Key k = keys[i];
        if (k <= keys[want-1]) continue;
        int j = want-1;
        keys[i] = keys[j];
        while (j && keys[j-1] < k) {
            keys[j] = keys[j-1];
            --j;
        }
        keys[j] = k;
    }
}

template<bool Resident, bool Probabilities>
inline void select(const float* logits, const float* bias, int* ids, float* gains,
                   const int* cold, int keep) {
    static_assert(routes == 16 && experts == 512);
    alignas(32) float prob[experts], scores[experts];
    const float* p = Probabilities ? logits : prob;
    Stripes any, hot;
    auto invalid = _mm256_setzero_ps();
    for (int i = 0; i < experts; i += 8) {
        if constexpr (!Probabilities) {
            auto raw = _mm256_andnot_ps(_mm256_set1_ps(-0.f),_mm256_loadu_ps(logits+i));
            invalid = _mm256_or_ps(invalid,_mm256_cmp_ps(raw,_mm256_set1_ps(INFINITY),_CMP_NLT_UQ));
            for (int j = i; j < i+8; ++j) prob[j] = 1.f/(1.f+std::exp(-logits[j]));
        }
        auto s = _mm256_add_ps(_mm256_loadu_ps(p+i),_mm256_loadu_ps(bias+i));
        auto abs = _mm256_andnot_ps(_mm256_set1_ps(-0.f),s);
        invalid = _mm256_or_ps(invalid,_mm256_cmp_ps(abs,_mm256_set1_ps(INFINITY),_CMP_NLT_UQ));
        _mm256_store_ps(scores+i,s);
        any.offer(s);
        if constexpr (Resident) {
            auto mask = _mm256_castsi256_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cold+i)));
            hot.offer(_mm256_blendv_ps(_mm256_set1_ps(-INFINITY),s,mask));
        }
    }
    if (_mm256_movemask_ps(invalid)) throw std::runtime_error("nonfinite router logit or score");
    const auto high = any.floor(), low = hot.floor();
    Key keys[experts];
    int n = 0;
    for (int i = 0; i < experts; i += 8) {
        auto cut = high;
        if constexpr (Resident) {
            auto mask = _mm256_castsi256_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cold+i)));
            cut = _mm256_blendv_ps(high,low,mask);
        }
        unsigned bits = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(scores+i),cut,_CMP_GE_OQ));
        for (; bits; bits &= bits-1) {
            int e = i+__builtin_ctz(bits);
            keys[n++] = key(scores[e],e);
        }
    }
    if (n < routes) throw std::logic_error("insufficient route candidates");
    if constexpr (Resident) {
        if (keep < 0 || keep > routes) throw std::invalid_argument("invalid unrestricted route count");
        pick(keys,n,keep);
        for (int i = keep; i < n; ++i) keys[i] |= Key(cold[expert(keys[i])] < 0)<<63;
        pick(keys+keep,n-keep,routes-keep);
    } else pick(keys,n,routes);
    for (int j = 0; j < routes; ++j) ids[j] = expert(keys[j]);
    std::sort(ids,ids+routes);
    float total = 0;
    for (int j = 0; j < routes; ++j) total += p[ids[j]];
    for (int j = 0; j < routes; ++j) gains[j] = (p[ids[j]]/(total+1.e-20f))*3.998f;
}
} // namespace hy4::target::routing_detail
