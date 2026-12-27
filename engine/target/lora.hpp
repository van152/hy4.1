#pragma once
#include "ops.hpp"
#include "../core/hip_util.hpp"
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace hy4::target {

struct LoraPair {
    const float* a = nullptr; // [r, cols] row-major
    const float* b = nullptr; // [rows, r] row-major
    int r = 0, rows = 0, cols = 0;
    float scale = 1.f;
};

class LoraBank {
public:
    bool active = false;
    int device = 0;
    int max_rank = 0;
    size_t pair_count = 0;
    std::string source;

    static const LoraBank& instance(int dev) {
        static std::mutex mu;
        static std::unordered_map<int, std::unique_ptr<LoraBank>> banks;
        std::lock_guard<std::mutex> lock(mu);
        auto& ptr = banks[dev];
        if (!ptr) ptr = std::make_unique<LoraBank>(dev);
        return *ptr;
    }

    explicit LoraBank(int dev) : device(dev) {
        const char* env = std::getenv("HY4_LORA");
        if (!env || !*env) return;
        load(env);
    }

    ~LoraBank() {
        if (!active && !mid_ && blobs_.empty()) return;
        (void)hipSetDevice(device);
        if (mid_) (void)hipFree(mid_);
        for (float* p : blobs_) (void)hipFree(p);
    }

    LoraBank(const LoraBank&) = delete;
    LoraBank& operator=(const LoraBank&) = delete;

    void apply(const std::string& path, const float* x, float* y,
               int rows, int cols, int k, Stream s) const {
        if (!active) return;
        auto it = pairs_.find(path);
        if (it == pairs_.end()) return;
        const auto& p = it->second;
        if (p.rows != rows || p.cols != cols)
            throw std::runtime_error("LoRA shape mismatch for " + path);
        if (k > 2048) throw std::runtime_error("LoRA batch exceeds scratch capacity");
        lora_add(p.a, p.b, mid_, x, y, rows, cols, p.r, p.scale, k, s);
    }

private:
    float* mid_ = nullptr;
    std::vector<float*> blobs_;
    std::unordered_map<std::string, LoraPair> pairs_;

    static float bf16_to_f32(uint16_t u) {
        uint32_t bits = uint32_t(u) << 16;
        float v;
        std::memcpy(&v, &bits, 4);
        return v;
    }

    static float fp16_to_f32(uint16_t h) {
        uint32_t sign = uint32_t(h >> 15) << 31;
        uint32_t exp = (h >> 10) & 0x1F;
        uint32_t mant = h & 0x3FF;
        uint32_t bits = 0;
        if (exp == 0) {
            if (mant) {
                float v = std::ldexp(float(mant), -24);
                return sign ? -v : v;
            }
            bits = sign;
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
        float v;
        std::memcpy(&v, &bits, 4);
        return v;
    }

    static std::string canonical_module(const std::string& key, bool& is_a) {
        std::string s = key;
        const std::string pfx = "base_model.model.";
        if (s.rfind(pfx, 0) == 0) s.erase(0, pfx.size());
        const std::string sa = ".lora_A.weight";
        const std::string sb = ".lora_B.weight";
        if (s.size() > sa.size() && s.compare(s.size() - sa.size(), sa.size(), sa) == 0) {
            is_a = true;
            return s.substr(0, s.size() - sa.size());
        }
        if (s.size() > sb.size() && s.compare(s.size() - sb.size(), sb.size(), sb) == 0) {
            is_a = false;
            return s.substr(0, s.size() - sb.size());
        }
        return {};
    }

    struct MiniJson {
        const std::string& s;
        size_t i = 0;

        void ws() { while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i; }
        bool eat(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
        void expect(char c) { if (!eat(c)) throw std::runtime_error("Bad JSON in LoRA"); }

        std::string str() {
            expect('"');
            std::string out;
            while (i < s.size() && s[i] != '"') {
                if (s[i] == '\\' && i + 1 < s.size()) {
                    ++i;
                    out.push_back(s[i++]);
                } else {
                    out.push_back(s[i++]);
                }
            }
            expect('"');
            return out;
        }

        double num() {
            ws();
            char* end = nullptr;
            double v = std::strtod(s.c_str() + i, &end);
            if (!end || end == s.c_str() + i) throw std::runtime_error("Bad number in LoRA JSON");
            i = size_t(end - s.c_str());
            return v;
        }

        void skip() {
            ws();
            if (i >= s.size()) return;
            if (s[i] == '"') { (void)str(); return; }
            if (s[i] == '{') {
                ++i;
                if (!eat('}')) {
                    do { (void)str(); expect(':'); skip(); } while (eat(','));
                    expect('}');
                }
                return;
            }
            if (s[i] == '[') {
                ++i;
                if (!eat(']')) {
                    do { skip(); } while (eat(','));
                    expect(']');
                }
                return;
            }
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
                   !std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        }
    };

    static float read_config_scale(const std::filesystem::path& cfg_path) {
        std::ifstream cf(cfg_path);
        if (!cf) return 1.f;
        std::string text((std::istreambuf_iterator<char>(cf)), {});
        MiniJson p{text};
        double r = 0, alpha = 0;
        p.expect('{');
        if (!p.eat('}')) {
            do {
                std::string k = p.str();
                p.expect(':');
                if (k == "r") r = p.num();
                else if (k == "lora_alpha") alpha = p.num();
                else p.skip();
            } while (p.eat(','));
            p.expect('}');
        }
        return (r > 0 && alpha > 0) ? float(alpha / r) : 1.f;
    }

    void load(const std::string& path_str) {
        namespace fs = std::filesystem;
        fs::path root(path_str);
        fs::path sf_path = fs::is_directory(root) ? (root / "adapter_model.safetensors") : root;
        fs::path cfg_path = fs::is_directory(root) ? (root / "adapter_config.json")
                                                   : (root.parent_path() / "adapter_config.json");
        if (!fs::exists(sf_path))
            throw std::runtime_error("HY4_LORA file not found: " + sf_path.string());

        float scale = fs::exists(cfg_path) ? read_config_scale(cfg_path) : 1.f;
        if (const char* senv = std::getenv("HY4_LORA_SCALE"); senv && *senv)
            scale *= std::strtof(senv, nullptr);

        std::ifstream f(sf_path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open LoRA safetensors: " + sf_path.string());
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64u << 20))
            throw std::runtime_error("Bad LoRA safetensors header");
        std::string hdr_str(hdr_len, '\0');
        f.read(hdr_str.data(), hdr_len);
        const uint64_t data_base = 8 + hdr_len;

        HY4_HIP(hipSetDevice(device));
        struct Half { float* ptr = nullptr; int d0 = 0, d1 = 0; };
        std::unordered_map<std::string, Half> a_map, b_map;

        MiniJson p{hdr_str};
        p.expect('{');
        if (!p.eat('}')) {
            do {
                std::string key = p.str();
                p.expect(':');
                if (key == "__metadata__") { p.skip(); continue; }
                bool is_a = false;
                std::string mod = canonical_module(key, is_a);
                if (mod.empty()) { p.skip(); continue; }

                std::string dtype;
                int d0 = 0, d1 = 0;
                uint64_t start = 0, stop = 0;
                p.expect('{');
                if (!p.eat('}')) {
                    do {
                        std::string fk = p.str();
                        p.expect(':');
                        if (fk == "dtype") {
                            dtype = p.str();
                        } else if (fk == "shape") {
                            p.expect('[');
                            d0 = int(p.num());
                            p.expect(',');
                            d1 = int(p.num());
                            p.expect(']');
                        } else if (fk == "data_offsets") {
                            p.expect('[');
                            start = uint64_t(p.num());
                            p.expect(',');
                            stop = uint64_t(p.num());
                            p.expect(']');
                        } else {
                            p.skip();
                        }
                    } while (p.eat(','));
                    p.expect('}');
                }

                size_t elems = size_t(d0) * size_t(d1);
                std::vector<uint8_t> raw(stop - start);
                f.seekg(std::streamoff(data_base + start));
                f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
                if (!f) throw std::runtime_error("Short read on LoRA tensor: " + key);

                std::vector<float> host(elems);
                if (dtype == "F32") {
                    if (raw.size() != elems * 4) throw std::runtime_error("Bad F32 LoRA size");
                    std::memcpy(host.data(), raw.data(), raw.size());
                } else if (dtype == "BF16") {
                    if (raw.size() != elems * 2) throw std::runtime_error("Bad BF16 LoRA size");
                    const auto* u = reinterpret_cast<const uint16_t*>(raw.data());
                    for (size_t idx = 0; idx < elems; ++idx) host[idx] = bf16_to_f32(u[idx]);
                } else if (dtype == "F16") {
                    if (raw.size() != elems * 2) throw std::runtime_error("Bad F16 LoRA size");
                    const auto* u = reinterpret_cast<const uint16_t*>(raw.data());
                    for (size_t idx = 0; idx < elems; ++idx) host[idx] = fp16_to_f32(u[idx]);
                } else {
                    throw std::runtime_error("Unsupported LoRA dtype: " + dtype);
                }

                float* dev_ptr = nullptr;
                HY4_HIP(hipMalloc(&dev_ptr, elems * sizeof(float)));
                blobs_.push_back(dev_ptr);
                HY4_HIP(hipMemcpy(dev_ptr, host.data(), elems * sizeof(float), hipMemcpyHostToDevice));
                (is_a ? a_map : b_map)[mod] = Half{dev_ptr, d0, d1};
            } while (p.eat(','));
            p.expect('}');
        }

        for (const auto& kv : a_map) {
            auto bit = b_map.find(kv.first);
            if (bit == b_map.end()) continue;
            const auto& ha = kv.second;
            const auto& hb = bit->second;
            if (ha.d0 != hb.d1 || ha.d0 <= 0 || ha.d0 > 64)
                throw std::runtime_error("LoRA rank mismatch for " + kv.first);
            pairs_[kv.first] = LoraPair{ha.ptr, hb.ptr, ha.d0, hb.d0, ha.d1, scale};
            if (ha.d0 > max_rank) max_rank = ha.d0;
        }
        if (pairs_.empty())
            throw std::runtime_error("HY4_LORA contained no valid LoRA pairs: " + sf_path.string());

        HY4_HIP(hipMalloc(&mid_, size_t(2048) * size_t(max_rank) * sizeof(float)));
        pair_count = pairs_.size();
        source = root.filename().string();
        active = true;
    }
};

} // namespace hy4::target
