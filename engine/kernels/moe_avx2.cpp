#include "moe.hpp"
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <type_traits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace hy4 {
namespace {
inline float bf16(uint16_t s) {
    uint32_t bits = uint32_t(s) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void round_token(const float* x, float* y) {
    auto sign = _mm256_set1_ps(-0.f);
    __m256 peak = _mm256_setzero_ps();
    for (int i = 0; i < dim; i += 8)
        peak = _mm256_max_ps(peak, _mm256_andnot_ps(sign,_mm256_loadu_ps(x+i)));
    float maxima[8];
    _mm256_storeu_ps(maxima,peak);
    float a = *std::max_element(maxima,maxima+8);
    auto scale = _mm256_set1_ps(a > 0 ? a/448.f : 1.f);
    for (int i = 0; i < dim; i += 8) {
        auto v = _mm256_loadu_ps(x+i);
        auto z = _mm256_div_ps(_mm256_andnot_ps(sign,v),scale);
        z = _mm256_min_ps(z,_mm256_set1_ps(448.f));
        auto e = _mm256_srli_epi32(_mm256_castps_si256(z),23);
        e = _mm256_sub_epi32(_mm256_max_epi32(e,_mm256_set1_epi32(121)),_mm256_set1_epi32(3));
        auto step = _mm256_castsi256_ps(_mm256_slli_epi32(e,23));
        auto r = _mm256_round_ps(_mm256_div_ps(z,step),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
        auto out = _mm256_mul_ps(_mm256_mul_ps(r,step),scale);
        _mm256_storeu_ps(y+i,_mm256_or_ps(out,_mm256_and_ps(sign,v)));
    }
}

// Put each offset-binary nibble at bit 28. Flipping its high bit before
// sign extension gives exactly [-8,7], including the -8 endpoint.
inline __m256 unpack(uint32_t w) {
    auto v = _mm256_sllv_epi32(_mm256_set1_epi32(w),
                               _mm256_setr_epi32(28,24,20,16,12,8,4,0));
    v = _mm256_xor_si256(v, _mm256_set1_epi32(INT32_MIN));
    return _mm256_cvtepi32_ps(_mm256_srai_epi32(v,28));
}

inline float horizontal(__m256 a) {
    auto b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    b = _mm_add_ps(b, _mm_movehl_ps(b, b));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b,b,0x55)));
}

// One output row x B live tokens. Each packed word is decoded once and
// feeds all B independent dot products before advancing to the next word.
// Keep the 128-wide BF16 scale boundary and FP32 reduction order unchanged.
template<int B>
inline void dot(const uint32_t* w, const uint16_t* scales, const float* const* xs,
                float* result) {
    // Overlap independent scale groups on narrow panels. Each lane still
    // sees the same 16 FMAs, and scaled groups retire in original order.
    constexpr int groups = B == 1 ? 3 : B <= 3 ? 2 : 1;
    static_assert((dim/128) % groups == 0);
    __m256 acc[B]{};
    for (int g = 0; g < dim/128; g += groups) {
        __m256 sum[groups][B]{};
        #pragma GCC unroll 4
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < groups; ++j) {
                int word = (g+j)*16+i;
                auto weight = unpack(w[word]);
                for (int b = 0; b < B; ++b)
                    sum[j][b] = _mm256_fmadd_ps(weight, _mm256_loadu_ps(xs[b]+8*word), sum[j][b]);
            }
        }
        for (int j = 0; j < groups; ++j) {
            auto scale = _mm256_set1_ps(bf16(scales[g+j]));
            for (int b = 0; b < B; ++b)
                acc[b] = _mm256_fmadd_ps(sum[j][b], scale, acc[b]);
        }
    }
    for (int b = 0; b < B; ++b) result[b] = horizontal(acc[b]);
}

template<int B, bool Down>
void panel(MoE p, const Job& j, int start, int stop) {
    const auto e = p.expert(j.expert);
    const float* xs[B];
    for (int b = 0; b < B; ++b) {
        int r = j.route[b];
        xs[b] = Down ? p.mid + r*dim : p.x + (r/routes)*dim;
    }
    for (int row = start; row < stop; ++row) {
        float a[B], u[B];
        if constexpr (Down) {
            dot<B>(e.down[row], e.down_scale[row], xs, a);
            for (int b = 0; b < B; ++b)
                p.part[j.route[b]*dim+row] = a[b];
        } else {
            dot<B>(e.gu[row], e.gu_scale[row], xs, a);
            dot<B>(e.gu[row+dim], e.gu_scale[row+dim], xs, u);
            for (int b = 0; b < B; ++b) {
                float gate = std::min(10.f, a[b]);
                p.mid[j.route[b]*dim+row] =
                    gate / (1.f + std::exp(-gate)) * std::clamp(u[b], -10.f, 10.f);
            }
        }
    }
}

template<bool Down>
void project(MoE p, int jobs) {
    static constexpr auto kernels = std::array{
        panel<1,Down>, panel<2,Down>, panel<3,Down>, panel<4,Down>,
        panel<5,Down>, panel<6,Down>, panel<7,Down>, panel<8,Down>};
    static_assert(kernels.size() == max_batch);

#ifdef _OPENMP
    if (p.jobs[jobs-1].count == 1) {
        // Uniform cost (Plan puts singletons first): give each worker one
        // contiguous span of cache lines, not 12 cyclic stripes per expert.
        constexpr int rows = 16;
        static_assert(dim % rows == 0);
        int id = omp_get_thread_num(), team = omp_get_num_threads();
        int units = jobs*(dim/rows);
        int begin = (units*id/team)*rows, end = (units*(id+1)/team)*rows;
        while (begin < end) {
            const auto& j = p.jobs[begin/dim];
            int row = begin%dim, length = std::min(dim-row, end-begin);
            kernels[j.count-1](p, j, row, row+length);
            begin += length;
        }
        #pragma omp barrier
        return;
    }
#endif

    // Start the widest buckets first; the cheap singleton stripes absorb
    // the tail. Each stripe still owns all input columns and all live rows.
    constexpr int block = 128;
    static_assert(dim % block == 0);
    #pragma omp for schedule(dynamic, 1)
    for (int n = 0; n < jobs*(dim/block); ++n) {
        const auto& j = p.jobs[jobs-1-n/(dim/block)];
        int row = (n % (dim/block))*block;
        kernels[j.count-1](p, j, row, row+block);
    }
}
} // namespace

void cpu_grouped(MoE p, const std::vector<int>& offsets, const uint16_t* mask, int batch) {
    constexpr int block = 64;
    int tasks = (int(offsets.size())-1)*(dim/block);
    #pragma omp parallel
    {
        for (bool down : {false,true}) {
            // Same thread for all m tiles of a packed stripe (~99 KiB).
            #pragma omp for schedule(dynamic,2)
            for (int i = 0; i < tasks; ++i) {
                int e = i/(dim/block), row = i%(dim/block)*block;
                for (int j = offsets[e]; j < offsets[e+1]; ++j) {
                    const Job& job = p.jobs[j];
                    auto run = [&](auto size) {
                        constexpr int b = decltype(size)::value;
                        if (down) panel<b,true>(p,job,row,row+block);
                        else panel<b,false>(p,job,row,row+block);
                    };
                    switch (job.count) {
                        case 1: run(std::integral_constant<int,1>{}); break;
                        case 2: run(std::integral_constant<int,2>{}); break;
                        case 3: run(std::integral_constant<int,3>{}); break;
                        case 4: run(std::integral_constant<int,4>{}); break;
                        case 5: run(std::integral_constant<int,5>{}); break;
                        case 6: run(std::integral_constant<int,6>{}); break;
                        case 7: run(std::integral_constant<int,7>{}); break;
                        default: run(std::integral_constant<int,8>{});
                    }
                }
            }
        }
        #pragma omp for nowait
        for (int t = 0; t < batch; ++t) {
            auto y = p.out+t*dim;
            std::fill_n(y,dim,0.f);
            for (int j = 0; j < routes; ++j) if (mask[t] & (1u<<j)) {
                int r = t*routes+j;
                for (int d = 0; d < dim; ++d) y[d] += p.gains[r]*p.part[r*dim+d];
            }
        }
    }
}

void cpu_moe(const Plan& plan, MoE p) {
    if (plan.jobs.empty()) {
        std::fill_n(p.out, plan.batch*dim, 0.f);
        return;
    }
    // Do not clear or quantize peer slots. The set bits recover rank order
    // even though Plan groups jobs by expert and the GPU's tile buckets.
    unsigned active[max_batch]{};
    for (const auto& j : plan.jobs)
        for (int b = 0; b < j.count; ++b) {
            int r = j.route[b];
            active[r/routes] |= 1u << (r%routes);
        }
    const float* input = p.x;
    if (p.rounded) p.x = p.rounded;
    #pragma omp parallel
    {
        if (p.rounded) {
            #pragma omp for
            for (int i = 0; i < plan.batch; ++i)
                if (active[i]) round_token(input+i*dim,p.rounded+i*dim);
        }
        project<false>(p, int(plan.jobs.size()));
        if (p.rounded) {
            #pragma omp for
            for (int i = 0; i < plan.batch*routes; ++i)
                if (active[i/routes] & (1u << (i%routes)))
                    round_token(p.mid+i*dim,p.mid+i*dim);
        }
        project<true>(p, int(plan.jobs.size()));
        #pragma omp for collapse(2) nowait
        for (int t = 0; t < plan.batch; ++t)
            for (int d = 0; d < dim; d += 64) {
                float acc[64]{};
                for (unsigned bits = active[t]; bits; bits &= bits-1) {
                    int r = t*routes + __builtin_ctz(bits);
                    for (int i = 0; i < 64; ++i)
                        acc[i] += p.gains[r] * p.part[r*dim+d+i];
                }
                std::copy_n(acc, 64, p.out+t*dim+d);
            }
    }
}
} // namespace hy4
