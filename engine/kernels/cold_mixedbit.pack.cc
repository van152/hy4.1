// Offline implementation. Compile without fast-math, with -ffp-contract=off.
#include "cold_mixedbit.hpp"

#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <numeric>
#include <string>

namespace hy4::cold {
namespace {

constexpr double inf = std::numeric_limits<double>::infinity();

struct Candidate {
    double error = inf;
    uint16_t scale = 0;
    uint8_t z = 0;
    uint8_t map[16]{}; // source nibble -> selected low code
};

float bf16(uint16_t b) {
    uint32_t bits = uint32_t(b)<<16;
    float x;
    std::memcpy(&x,&bits,4);
    return x;
}
uint16_t rn(float x) {
    uint32_t bits;
    std::memcpy(&bits,&x,4);
    return uint16_t((bits + 0x7fff + ((bits>>16)&1)) >> 16);
}

struct Row {
    const uint32_t* words;
    const uint16_t* scales;
};
Row source(const Expert& e, int row) {
    return row < 2*dim ? Row{e.gu[row],e.gu_scale[row]}
                       : Row{e.down[row-2*dim],e.down_scale[row-2*dim]};
}
int nibble(const uint32_t* words, int i) {
    return (words[i/8] >> (4*(i%8))) & 15;
}

// Aggregate identical teacher nibbles before enumerating the exact grid.
// The same scale and z uniquely determine all codes, including unobserved bins.
Candidate fit_group(Row row, int g, int bits, const double* importance) {
    const double s4 = bf16(row.scales[g]);
    const int max = (1<<bits)-1;
    double hist[16]{};
    bool nonzero = false;
    for (int i = 0; i < 128; ++i) {
        int c = nibble(row.words+16*g,i);
        double d = importance ? importance[i] : 1.;
        if (!(d >= 0 && std::isfinite(d))) throw std::invalid_argument("bad calibration");
        hist[c] += d;
        nonzero |= c != 8;
    }
    Candidate best;
    if (!nonzero || s4 == 0) {
        best.error = 0;
        best.z = 1<<(bits-1);
        std::fill_n(best.map,16,best.z);
        return best;
    }
    for (double ratio : {.5,.75,1.,1.25,1.5,2.,2.5,3.,4.,6.,8.}) {
        Candidate a;
        a.scale = rn(float(std::abs(s4)*ratio));
        if (a.scale < 0x80 || a.scale >= 0x7f80) continue;
        const double s = bf16(a.scale);
        int q[16];
        for (int c = 0; c < 16; ++c)
            q[c] = int(std::nearbyint(std::clamp((s4*(c-8))/s,-double(max),double(max))));
        for (int z = 0; z <= max; ++z) {
            a.error = 0;
            a.z = uint8_t(z);
            for (int c = 0; c < 16; ++c) {
                // Integer z is added AFTER RN-even (odd offsets change ties).
                int code = std::clamp(q[c]+z,0,max);
                a.map[c] = uint8_t(code);
                double diff = s*(code-z)-s4*(c-8);
                a.error += hist[c]*(diff*diff);
            }
            if (a.error < best.error || (a.error == best.error &&
                std::pair(a.scale,a.z) < std::pair(best.scale,best.z))) best = a;
        }
    }
    return best;
}

struct Score {
    double error[3]{};
    int mode = 2; // index: W2,W3,W4
};
using Scores = std::array<Score,dim>;
void assign(Scores& rows, Fit fit, bool down) {
    if (fit.mode == Mode::Example) {
        // Retain the highest W3 errors, then choose the cheapest W3 -> W2.
        std::array<int,dim> order;
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b) {
            return rows[a].error[1] > rows[b].error[1];
        });
        int n4 = down ? 155 : 153, n2 = down ? 921 : 922;
        if (!std::isfinite(rows[order[n4]].error[1]))
            throw std::runtime_error("insufficient W3 candidates");
        auto cost = [&](int a) { return rows[a].error[0]-rows[a].error[1]; };
        std::stable_sort(order.begin()+n4,order.end(),[&](int a,int b) {
            return cost(a) < cost(b);
        });
        for (int i = n4; i < dim; ++i) rows[order[i]].mode = i < n4+n2 ? 0 : 1;
    } else if (fit.mode == Mode::W3) {
        for (auto& r : rows) r.mode = 1;
    } else if (fit.mode == Mode::Calibrated && fit.importance) {
        for (auto& r : rows) {
            double best = 0;
            for (int i : {1,0}) {
                double cost = r.error[i]-fit.price*(down ? 1 : 2)*groups*(31-16*i);
                if (cost < best) {
                    r.mode = i;
                    best = cost;
                }
            }
        }
    }
    for (const auto& r : rows)
        if (!std::isfinite(r.error[r.mode])) throw std::runtime_error("unrepresentable row");
}

void put(uint8_t* p, unsigned x, int n = 2) {
    for (int i = 0; i < n; ++i) p[i] = uint8_t(x>>(8*i));
}
} // namespace

Result pack(const Expert& e, int layer, int expert, Fit fit) {
    if (layer < 1 || layer > 41 || expert < 0 || expert >= experts ||
        !(fit.price >= 0 && std::isfinite(fit.price)) || fit.mode < Mode::Identity ||
        fit.mode > Mode::Calibrated) throw std::invalid_argument("HYCB pack arguments");
    if (_mm_getcsr() & (_MM_ROUND_MASK | _MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK))
        throw std::runtime_error("pack requires nearest-even and gradual underflow");

    const bool low = fit.mode == Mode::W3 || fit.mode == Mode::Example ||
                     (fit.mode == Mode::Calibrated && fit.importance);
    std::vector<std::array<Candidate,2>> choices(low ? 3*dim*groups : 0);
    Scores rows[2]{};
    for (int r = 0; r < 3*dim; ++r) {
        Row src = source(e,r);
        auto& score = rows[r >= 2*dim][r%dim];
        for (int g = 0; g < groups; ++g) {
            if (!std::isfinite(bf16(src.scales[g]))) throw std::invalid_argument("nonfinite W4");
            if (!low) continue;
            int k = r*groups+g;
            for (int i = (fit.mode == Mode::W3); i < 2; ++i) {
                auto d = fit.importance ? fit.importance + 128*k : nullptr;
                auto& a = choices[k][i];
                a = fit_group(src,g,2+i,d);
                score.error[i] += a.error;
            }
        }
    }
    Result out;
    for (int d : {0,1}) {
        assign(rows[d],fit,d);
        for (const auto& s : rows[d]) {
            ++out.counts[3*d+s.mode];
            out.proxy[d] += s.error[s.mode];
        }
    }
    auto padded = [](size_t n) { return (n+63)&~size_t(63); };
    size_t size = 256;
    for (int i = 0; i < 6; ++i) {
        size_t n = out.counts[i], ng = n*(2-i/3)*groups;
        size += padded(2*n)+padded(ng*16*(2+i%3))+padded(2*ng);
        if (i%3 != 2) size += padded(ng);
    }
    if (size > max_bytes || (fit.mode == Mode::Example && size != example_bytes))
        throw std::logic_error("panel size");
    out.bytes.resize(size);
    auto p = out.bytes.data();
    std::memcpy(p,"HYCB",4);
    put(p+4,1); put(p+6,64); put(p+8,layer); put(p+10,expert);
    put(p+16,dim); put(p+18,128); put(p+20,6); put(p+24,64,4);
    size_t cursor = 256;
    for (int i = 0; i < 6; ++i) {
        const int n = out.counts[i], bits = 2+i%3, down = i/3;
        auto dir = p+64+32*i;
        put(dir,n);
        dir[2] = uint8_t(bits);
        dir[3] = uint8_t(down);
        if (!n) continue;
        auto stream = [&](int field, size_t len) {
            auto q = p+cursor;
            put(dir+field,unsigned(cursor),4);
            cursor = (cursor+len+63)&~size_t(63);
            if (cursor > size) throw std::logic_error("panel capacity");
            return q;
        };
        size_t total = n*(2-down)*groups;
        auto ids = stream(4,n*2);
        auto codes = stream(8,total*16*bits);
        auto scales = stream(12,total*2);
        auto zeros = bits == 4 ? nullptr : stream(16,total);
        int j = 0, k = 0;
        for (int id = 0; id < dim; ++id) {
            if (rows[down][id].mode != bits-2) continue;
            put(ids+2*j++,id);
            for (int u = 0; u < 2-down; ++u) {
                int r = (down ? 2 : u)*dim+id;
                Row src = source(e,r);
                for (int g = 0; g < groups; ++g, ++k) {
                    auto c = codes+k*16*bits;
                    auto w = src.words+g*16;
                    if (bits == 4) {
                        std::memcpy(c,w,64);
                        put(scales+2*k,src.scales[g]);
                        continue;
                    }
                    auto& a = choices[r*groups+g][bits-2];
                    put(scales+2*k,a.scale);
                    zeros[k] = a.z;
                    for (int t = 0; t < 16; ++t) {
                        unsigned v = 0;
                        for (int l = 0; l < 8; ++l)
                            v |= unsigned(a.map[nibble(w,8*t+l)]) << (bits*l);
                        put(c+t*bits,v,bits);
                    }
                }
            }
        }
    }
    put(p+12,unsigned(cursor),4);
    if (cursor != size) throw std::logic_error("incomplete panel");
    validate(p,cursor,layer,expert);
    return out;
}
} // namespace hy4::cold

// Narrow C boundary for cold_mixedbit.py; caller provides fixed-size buffers.
#ifdef _WIN32
#define HYCB_API extern "C" __declspec(dllexport)
#else
#define HYCB_API extern "C"
#endif
HYCB_API const char* hycb_pack(const void* raw, int l, int e, int mode, const double* d,
                               double price, uint8_t* dst, size_t* size, double* proxy) {
    static thread_local std::string error;
    try {
        auto w = std::make_unique<hy4::Expert>();
        std::memcpy(w.get(),raw,sizeof(*w));
        auto r = hy4::cold::pack(*w,l,e,{hy4::cold::Mode(mode),d,price});
        std::memcpy(dst,r.bytes.data(),r.bytes.size());
        *size = r.bytes.size();
        std::copy_n(r.proxy.data(),2,proxy);
        return nullptr;
    } catch (const std::exception& ex) {
        error = ex.what();
        return error.c_str();
    }
}
HYCB_API int hycb_expand(const uint8_t* p, size_t n, int layer, int expert, int down, float* out) {
    try {
        auto v = hy4::cold::validate(p,n,layer,expert);
        hy4::cold::expand(v,down,out);
        return 0;
    } catch (const std::exception&) { return -1; }
}
