#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace hy4::target {

// Zero-overhead host-side expert routing histogram for offline profile tuning.
// Enabled only when HY4_EXPERT_LOG points to a writable file path.
struct ExpertTelemetry {
    static constexpr int kLayers = 42;
    static constexpr int kExperts = 512;

    bool enabled = false;
    std::string path;
    uint64_t total_routes = 0;
    std::array<std::array<uint64_t, kExperts>, kLayers> hits{};

    static ExpertTelemetry& instance() {
        static ExpertTelemetry inst;
        return inst;
    }

    ExpertTelemetry() {
        const char* env = std::getenv("HY4_EXPERT_LOG");
        if (!env || !*env) return;
        path = env;
        enabled = true;
        std::ifstream f(path, std::ios::binary);
        if (f) {
            f.read(reinterpret_cast<char*>(hits.data()), sizeof(hits));
            if (f.gcount() == sizeof(hits)) {
                for (const auto& row : hits)
                    for (uint64_t c : row) total_routes += c;
            } else {
                hits = {};
            }
        }
    }

    inline void record(int layer, const int* ids, const float* gains, int n) {
        if (!enabled || layer < 0 || layer >= kLayers) return;
        auto& row = hits[layer];
        for (int j = 0; j < n; ++j) {
            int e = ids[j];
            if (unsigned(e) < kExperts && gains[j] != 0.f) {
                ++row[e];
                ++total_routes;
            }
        }
    }

    void flush() const {
        if (!enabled || path.empty()) return;
        try {
            namespace fs = std::filesystem;
            fs::path p(path);
            if (p.has_parent_path()) fs::create_directories(p.parent_path());
            std::string tmp = path + ".tmp";
            {
                std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
                if (!f) return;
                f.write(reinterpret_cast<const char*>(hits.data()), sizeof(hits));
            }
            std::rename(tmp.c_str(), path.c_str());
        } catch (...) {
            // Telemetry must never break serving.
        }
    }
};

} // namespace hy4::target
