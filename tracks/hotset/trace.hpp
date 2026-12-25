#pragma once
#include "policy.hpp"
#include <bitset>
#include <fstream>
#include <string>

namespace hotset {
struct Request {
    std::string label;
    int start, length;
};

struct Trace {
    std::vector<Request> requests;
    std::array<std::vector<int>, layers> ids;
    int rows = 0;
    explicit Trace(std::istream& f) {
        std::string label;
        int length;
        while (f >> label) {
            if (!(f >> length) || length < 8 || length > 65536)
                throw std::runtime_error("bad request length");
            requests.push_back({label, rows, length});
            rows += length;
            for (int r = 0; r < length; ++r) {
                for (auto& layer : ids) {
                    std::bitset<experts> seen;
                    for (int j = 0; j < routes; ++j) {
                        int e;
                        if (!(f >> e) || e < 0 || e >= experts || seen.test(e))
                            throw std::runtime_error("bad route");
                        seen.set(e);
                        layer.push_back(e);
                    }
                }
            }
        }
        if (rows == 0 || !f.eof()) throw std::runtime_error("invalid trace");
    }
};

struct Config {
    std::string name;
    Mode mode = Mode::fixed;
    int ways = 0;
    std::array<Layout, layers> layout;

    explicit Config(const std::string& key) : name(key) {
        if (name == "lru") mode = Mode::lru;
        else if (name == "lfu") mode = Mode::lfu;
        else if (name == "probation") mode = Mode::probation;
        else if (name != "prefix" && name != "hot" && name != "flat" && name != "block8")
            throw std::invalid_argument("unknown policy");
        if (mode != Mode::fixed) ways = 8;
        std::ifstream in("build/" + (ways ? "hot" : name) + ".txt");
        int g0 = 0, g1 = 0;
        for (auto& l : layout) {
            int a, b;
            if (!(in >> a >> b) || a < 0 || b < ways || a > experts || b > experts - a)
                throw std::runtime_error("invalid layout: " + name);
            l.gpu0 = a;
            l.ids.resize(a + b);
            for (int& e : l.ids)
                if (!(in >> e)) throw std::runtime_error("short layout");
            Policy checked(l, mode, ways);
            if (checked.ram_count() != experts - a - b + ways)
                throw std::logic_error("wrong backing size");
            g0 += a;
            g1 += b;
        }
        if (g0 != layers * 26 || g1 != layers * 101)
            throw std::runtime_error("not comparable to L1 budget");
    }
};

inline std::vector<int> unique(const int* ids, int k) {
    std::vector<int> result;
    result.reserve(k * routes);
    std::bitset<experts> seen;
    for (int i = 0; i < k*routes; ++i) {
        int e = ids[i];
        if (!seen.test(e)) result.push_back(e);
        seen.set(e);
    }
    return result;
}
} // namespace hotset
