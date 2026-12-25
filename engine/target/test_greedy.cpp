#include "greedy.hpp"
#include "../runtime/proposal.hpp"
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>
#ifdef HY4_TEST_GPU
#include "runtime.hpp"
#endif

using namespace hy4::target;
namespace {
constexpr int cols = hy4::runtime::vocab, rows = hy4::runtime::block;
static_assert(rows*sizeof(GreedyKey) < 256);

GreedyKey bits(float x, int i) {
    uint32_t word;
    std::memcpy(&word,&x,sizeof(word));
    return greedy_key(word,i);
}

template<class Reduce>
void exercise(Reduce reduce) {
    std::vector<float> x(cols*rows);
    GreedyKey keys[rows];
    std::mt19937 rng(718);
    for (int k = 1; k <= rows; ++k) {
        for (float& a : x) a = -float(rng()%10000+1);
        for (int j = 0; j < k; ++j) {
            float* p = x.data()+j*cols;
            switch ((j+k)%8) {
            case 0: std::fill_n(p,cols,-3.f); break;
            case 1: p[cols-1] = std::numeric_limits<float>::max(); break;
            case 2: p[33] = -0.f; p[256] = 0.f; break;
            case 3: p[0] = 0.f; p[cols-1] = std::numeric_limits<float>::denorm_min(); break;
            case 4: p[255] = p[32768] = p[cols-1] = 17.f; break;
            case 5: p[0] = p[32] = p[64] = p[32768] = 1.f; break;
            case 6: p[63] = std::nextafter(-1.f,0.f); break;
            }
        }
        reduce(x.data(),k,keys);
        for (int j = 0; j < k; ++j) {
            auto p = x.data()+j*cols;
            int expected = host_best(p,cols);
            if (greedy_id(keys[j],cols) != expected || keys[j] != bits(p[expected],expected))
                throw std::runtime_error("wrong target key");
        }
    }
    for (float invalid : {NAN, INFINITY, -INFINITY}) {
        x[cols-1] = invalid;
        reduce(x.data(),1,keys);
        bool host = false, device = false;
        try { host_best(x.data(),cols); } catch (const std::runtime_error&) { host = true; }
        try { greedy_id(keys[0],cols); } catch (const std::runtime_error&) { device = true; }
        if (!host || !device) throw std::runtime_error("accepted nonfinite row");
    }
}
}

int main() try {
#ifdef HY4_TEST_GPU
    static_assert(cols == vocab && rows == hy4::max_batch);
    for (int d : {0,1}) {
        Queue q(d);
        Floats input(rows*cols);
        Buffer<GreedyKey> tmp(rows*greedy_tiles), output(rows);
        exercise([&](const float* x, int k, GreedyKey* out) {
            upload(input.p,x,k*cols*sizeof(float));
            greedy_reduce_rows(input.p,tmp.p,output.p,k,q.s);
            sync(q.s);
            download(out,output.p,k*sizeof(*out));
        });
        std::cout << "GPU" << d << " greedy vs host PASS\n";
    }
#else
    // Exercise the device key and tile partition, not the HIP shuffles.
    exercise([](const float* x, int k, GreedyKey* out) {
        for (int j = 0; j < k; ++j) {
            GreedyKey tile[greedy_tiles]{};
            for (int i = cols-1; i >= 0; --i) {
                auto& top = tile[(i/256)%greedy_tiles];
                top = std::max(top,bits(x[j*cols+i],i));
            }
            out[j] = *std::max_element(tile,tile+greedy_tiles);
        }
    });
    std::cout << "CPU greedy key vs host PASS\n";
#endif
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
