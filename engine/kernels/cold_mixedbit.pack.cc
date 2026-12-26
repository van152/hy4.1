// Offline implementation. Compile without fast-math, with -ffp-contract=off.
#include "cold_mixedbit.hpp"

#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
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

// Same ties and accumulation order as the scalar fitter. Cache only
// observed scales; the table is private to one packing worker.
struct GridPoint {
    Candidate candidate;
    double error[16];
};
using Grid = std::vector<GridPoint>;
const Grid& grid(uint16_t scale, int bits) {
    static thread_local std::unique_ptr<Grid> cache[2][65536];
    auto& slot = cache[bits-2][scale];
    if (slot) return *slot;
    slot = std::make_unique<Grid>();
    const double s4 = bf16(scale);
    const int max = (1<<bits)-1;
    for (double ratio : {.5,.75,1.,1.25,1.5,2.,2.5,3.,4.,6.,8.}) {
        uint16_t word = rn(float(std::abs(s4)*ratio));
        if (word < 0x80 || word >= 0x7f80) continue;
        double s = bf16(word);
        for (int z = 0; z <= max; ++z) {
            GridPoint p{};
            p.candidate.scale = word;
            p.candidate.z = z;
            for (int c = 0; c < 16; ++c) {
                int q = int(std::nearbyint(std::clamp((s4*(c-8))/s,-double(max),double(max))));
                int code = std::clamp(q+z,0,max);
                p.candidate.map[c] = uint8_t(code);
                double diff = s*(code-z)-s4*(c-8);
                p.error[c] = diff*diff;
            }
            // Only earlier tie winners may dominate a point; some bins can
            // be empty. Enumerating scale then z is already canonical.
            bool skip = std::any_of(slot->begin(),slot->end(),[&](const GridPoint& old) {
                for (int c = 0; c < 16; ++c) if (old.error[c] > p.error[c]) return false;
                return true;
            });
            if (!skip) slot->push_back(p);
        }
    }
    return *slot;
}

void fit_both(Row row, int g, const double* d, std::array<Candidate,2>& out) {
    double hist[16]{};
    bool nonzero = false;
    for (int i = 0; i < 128; ++i) {
        int c = nibble(row.words+16*g,i);
        hist[c] += d[i];
        nonzero |= c != 8;
    }
    for (int i = 0; i < 2; ++i) {
        auto& best = out[i];
        if (!nonzero || bf16(row.scales[g])==0) {
            best.error = 0;
            best.z = 2<<i;
            std::fill_n(best.map,16,best.z);
            continue;
        }
        for (const auto& p : grid(row.scales[g],i+2)) {
            double cost = 0;
            for (int c = 0; c < 16; ++c) cost += hist[c]*p.error[c];
            if (cost < best.error) {
                best = p.candidate;
                best.error = cost;
            }
        }
        if (!std::isfinite(best.error)) throw std::invalid_argument("invalid fit");
    }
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
// The per-group diagonal is factored into column and row moments. Shrink
// sparse observations towards the expert mean, not towards zero error.
struct Diagonal {
    double x[dim], h[dim], gate[dim], up[dim];

    void init(const Moments& m, const Expert& e) {
        if (!(m.visits >= 0 && std::isfinite(m.visits) && m.mass >= 0 &&
              std::isfinite(m.mass) && (m.visits > 0) == (m.mass > 0)))
            throw std::invalid_argument("invalid visits or gain");
        auto smooth = [&](const float* a, double* out) {
            double sum = 0;
            for (int i = 0; i < dim; ++i) {
                if (!(a[i] >= 0 && std::isfinite(a[i])))
                    throw std::invalid_argument("invalid moment");
                sum += a[i];
            }
            if (!m.mass && sum) throw std::invalid_argument("moment without observations");
            double alpha = .9*m.visits/(m.visits+8.);
            for (int i = 0; i < dim; ++i)
                out[i] = sum ? (alpha*a[i]+(1-alpha)*sum/dim)/m.mass : 1.;
        };
        smooth(m.x,x);
        smooth(m.h,h);
        smooth(m.dg,gate);
        smooth(m.du,up);
        if (!m.mass) return;
        double norm[dim]{};
        for (int r = 0; r < dim; ++r)
            for (int g = 0; g < groups; ++g) {
                double s = bf16(e.down_scale[r][g]);
                for (int i = g*128; i < (g+1)*128; ++i) {
                    double w = s*(nibble(e.down[r],i)-8);
                    norm[i] += w*w;
                }
            }
        for (int i = 0; i < dim; ++i) {
            gate[i] *= norm[i];
            up[i] *= norm[i];
        }
    }
};

// For fixed counts sort by E2-E3. In an optimum every W2 precedes
// every W3 (exchange inverted pairs); W4 is free on either side.
struct Frontier {
    using Order = std::array<int,dim>;
    Order order;
    Scores& rows;

    explicit Frontier(Scores& s) : rows(s) {
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b) {
            return rows[a].error[0]-rows[a].error[1] <
                   rows[b].error[0]-rows[b].error[1];
        });
    }

    double solve(int n2, int n3, bool commit) {
        std::array<double,dim+1> left{}, right{};
        auto scan = [&](int mode, int count, auto& cost) {
            std::priority_queue<std::pair<double,int>> heap;
            double sum = 0;
            for (int k = 1; k <= dim; ++k) {
                int i = order[mode ? dim-k : k-1];
                double e = rows[i].error[mode];
                heap.emplace(e,i);
                sum += e;
                if (int(heap.size()) > count) {
                    sum -= heap.top().first;
                    heap.pop();
                }
                cost[mode ? dim-k : k] = sum;
            }
        };
        scan(0,n2,left);
        scan(1,n3,right);
        int split = n2;
        for (int i = n2+1; i <= dim-n3; ++i)
            if (left[i]+right[i] < left[split]+right[split]) split = i;
        if (commit) {
            auto ids = order;
            auto pick = [&](int lo, int hi, int mode, int n) {
                std::partial_sort(ids.begin()+lo,ids.begin()+lo+n,ids.begin()+hi,[&](int a,int b) {
                    return std::pair(rows[a].error[mode],a) < std::pair(rows[b].error[mode],b);
                });
                for (int j = lo; j < lo+n; ++j) rows[ids[j]].mode = mode;
            };
            pick(0,split,0,n2);
            pick(split,dim,1,n3);
        }
        return left[split]+right[split];
    }
};

void budget(Scores& gu, Scores& down) {
    // Equal *serialized* cost, including every 64-byte alignment. In
    // particular the first three alternatives ban W2 on down entirely.
    struct Quota { int g2,g3,d2,d3; };
    static constexpr Quota choices[] = {
        {1248,224,0,1488}, {1312,143,0,1387}, {1368,40,0,1361},
        {1152,256,359,1080}, {1076,300,600,808}, {937,423,879,561},
        {826,535,1069,403}, {730,567,1410,31}, {925,483,910,427},
        {922,461,921,460}
    };
    Frontier g(gu), d(down);
    double best = inf;
    Quota winner{};
    for (auto q : choices) {
        double e = g.solve(q.g2,q.g3,false)+d.solve(q.d2,q.d3,false);
        if (e < best) { best = e; winner = q; }
    }
    if (!std::isfinite(best)) throw std::runtime_error("invalid activation cost");
    g.solve(winner.g2,winner.g3,true);
    d.solve(winner.d2,winner.d3,true);
}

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
        fit.mode > Mode::Activation || (fit.mode == Mode::Activation) != bool(fit.moments) ||
        (fit.moments && fit.importance)) throw std::invalid_argument("HYCB pack arguments");
    if (_mm_getcsr() & (_MM_ROUND_MASK | _MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK))
        throw std::runtime_error("pack requires nearest-even and gradual underflow");

    Diagonal diag;
    if (fit.moments) diag.init(*fit.moments,e);
    const bool low = fit.moments || fit.mode == Mode::W3 || fit.mode == Mode::Example ||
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
            if (fit.moments) {
                auto d = (r < 2*dim ? diag.x : diag.h)+128*g;
                double factor = r < 2*dim ? (r < dim ? diag.gate : diag.up)[r%dim] : 1.;
                fit_both(src,g,d,choices[k]);
                for (int i : {0,1}) {
#ifdef HY4_CHECK_GRID
                    auto a = fit_group(src,g,2+i,d);
                    auto& b = choices[k][i];
                    if (a.error!=b.error || a.scale!=b.scale || a.z!=b.z ||
                        std::memcmp(a.map,b.map,sizeof(a.map)))
                        throw std::logic_error("grid mismatch");
#endif
                    score.error[i] += choices[k][i].error*factor;
                }
            } else {
                for (int i = (fit.mode == Mode::W3); i < 2; ++i) {
                    auto d = fit.importance ? fit.importance + 128*k : nullptr;
                    auto& a = choices[k][i];
                    a = fit_group(src,g,2+i,d);
                    score.error[i] += a.error;
                }
            }
        }
    }
    if (fit.moments) budget(rows[0],rows[1]);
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
    if (size > max_bytes || ((fit.moments || fit.mode == Mode::Example) && size != example_bytes))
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
