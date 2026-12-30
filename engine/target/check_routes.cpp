#include "route_select.hpp"
#include <cassert>
#include <numeric>
#include <random>

using namespace hy4;
using namespace hy4::target;

// A dense full sort is the independent oracle. In particular, do not use
// the stripe lower bounds, the sortable integer score or the prefix picker.
namespace {
struct Trial {
    float input[experts], bias[experts];
    int cold[experts];

    template<bool Resident, bool Probabilities>
    void compare(int keep) const {
        float p[experts], score[experts];
        int order[experts], got[routes];
        float gains[routes];
        std::iota(order,order+experts,0);
        for (int i = 0; i < experts; ++i) {
            p[i] = Probabilities ? input[i] : 1.f/(1.f+std::exp(-input[i]));
            score[i] = p[i]+bias[i];
        }
        auto better = [&](int a, int b) {
            return score[a] == score[b] ? a < b : score[a] > score[b];
        };
        std::sort(order,order+experts,better);
        if constexpr (Resident) {
            std::stable_partition(order+keep,order+experts,[&](int i) { return cold[i] < 0; });
        }
        std::sort(order,order+routes);
        routing_detail::select<Resident,Probabilities>(input,bias,got,gains,
                                                     Resident ? cold : nullptr,keep);
        assert(std::equal(got,got+routes,order));
        float sum = 0;
        for (int j = 0; j < routes; ++j) sum += p[order[j]];
        for (int j = 0; j < routes; ++j) {
            float expected = p[order[j]]/(sum+1.e-20f)*3.998f;
            assert(!std::memcmp(&expected,gains+j,sizeof(float)));
        }
    }
};
} // namespace

int main() {
    std::mt19937 rng(94);
    Trial test{};
    for (int n = 0; n < 4096; ++n) {
        for (int i = 0; i < experts; ++i) {
            float v = float(int(rng()%2049)-1024);
            float b = float(int(rng()%2049)-1024)/2048.f;
            switch (n%8) {
            case 0: v = b = i%2 ? 0.f : -0.f; break;
            case 1: v = .25f; b = std::ldexp(float(i%13-6),-26); break;
            case 2: v = b = float(i%8); break; // entire winning stripe tied
            case 3: v = float(i)-256; break;
            case 4: v = float(i%3)/8; b = -v; break;
            case 5: v *= 1.e-6f; b = -1.f; break;
            case 6: v = 1.f/(1.f+std::exp(-v/112.f)); break;
            default: v *= .003f; break;
            }
            test.input[i] = v;
            test.bias[i] = b;
            bool hot = n%7 == 0 || (n%7 == 1 ? i < 5 : n%7 > 2 && rng()%3 == 0);
            test.cold[i] = hot ? -1 : i;
        }
        test.compare<false,false>(routes);
        test.compare<false,true>(routes);
        test.compare<true,true>(n%(routes+1));
    }
    float gains[routes];
    int ids[routes];
    for (int which = 0; which < 4; ++which) {
        Trial bad{};
        (which < 2 ? bad.input : bad.bias)[259] = which%2 ? NAN : -INFINITY;
        try {
            routing_detail::select<false,false>(bad.input,bad.bias,ids,gains,nullptr,routes);
            assert(false);
        } catch (const std::runtime_error&) {}
        try {
            routing_detail::select<true,true>(bad.input,bad.bias,ids,gains,bad.cold,routes);
            assert(false);
        } catch (const std::runtime_error&) {}
    }
}
