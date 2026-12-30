#pragma once
#include "../kv.hpp"
#include "../prefill/plan.hpp"
#include "../core/expert_plan.hpp"
#include "../runtime/cache.hpp"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <sstream>

namespace hy4::target {
inline Topology topology(const char* arg) {
    if (!arg || std::string(arg) == "A0") return Topology::A0;
    if (std::string(arg) == "B25") return Topology::B25;
    throw std::invalid_argument("HY4_TOPOLOGY: A0 | B25");
}

inline bool cascade(const char* arg) {
    if (!arg || std::string(arg) == "0") return false;
    if (std::string(arg) == "1") return true;
    throw std::invalid_argument("HY4_VRAM_CASCADE: 0 | 1");
}

struct Layout {
    int capacity, chunk;
    KVFormat format;

    // Trade only the linear DSA angle table for rewind storage. SWA angles
    // stay fixed-address for graph replay. One saved window survives even
    // an arbitrarily long generation; the rest extends the live SWA ring.
    bool prefix = false;
    static constexpr int angle_page = 4096, swa_layers = 30;
    // Independent of the rotating device checkpoint: one host snapshot
    // near the first Agent prompt, not a second copy of the whole KV.
    static constexpr size_t anchor_bytes = swa_layers*runtime::window*kv_stride(KVFormat::bf16);
    static constexpr int anchor_cut(int end) { return end < 2048 ? 0 : (end-64)/4*4; }
    static constexpr int fallback(int keep, int saved, int anchor) {
        return std::max(saved <= keep ? saved : 0,anchor <= keep ? anchor : 0);
    }
    int spare_rows() const {
        if (!prefix || capacity <= angle_page) return 0;
        constexpr int bytes = swa_layers*kv_stride(KVFormat::bf16);
        return (capacity-angle_page)*64*int(sizeof(float))/bytes/128*128;
    }
    int angle_rows() const { return prefix ? angle_page : capacity; }
    int kv_rows(bool sparse) const {
        if (sparse || capacity <= 4096) return capacity;
        return runtime::window+runtime::block+(prefix ? spare_rows()-runtime::window : 0);
    }
    int allocated_rows(bool sparse) const {
        return kv_rows(sparse)+(prefix && !sparse ? runtime::window : 0);
    }
    int key_rows() const { return capacity <= 4096 ? capacity : 4+runtime::block; }

    size_t mla(int first = 0, int end = runtime::layers) const {
        size_t bytes = 0;
        for (int i = first; i < end; ++i) {
            bool sparse = runtime::dsa(i);
            bytes += allocated_rows(sparse)*kv_stride(layer_format(format,sparse));
        }
        return bytes;
    }
    size_t cache(int first = 0, int end = runtime::layers) const {
        size_t groups = (capacity+3)/4;
        size_t bytes = mla(first,end)+(capacity+angle_rows()+groups)*64*sizeof(float);
        for (int i = first; i < end; ++i)
            if (runtime::dsa(i)) bytes += (groups+key_rows())*128*sizeof(float);
        return bytes;
    }

    // Wave 10 S+ is a ceiling, not evidence of available memory. Charge
    // compact KV here; the live check below also covers L13's FP32 IndexPool,
    // angle tables, linear short SWA and actual per-device scratch.
    size_t compact(int d, bool draft) const {
        size_t n = capacity;
        size_t sparse = n*kv_stride(format)+256*((n+3)/4+12);
        size_t window = std::min(n,size_t(520))*kv_stride(layer_format(format,false));
        return d ? 5*sparse+12*window+(draft ? 5*9*2048*4 : 0)
                 : 7*sparse+18*window;
    }
    void reserve_split(Budget& b) const {
        constexpr size_t total[] = {17095983104,17163091968};
        constexpr size_t baseline[] = {60018688,892379136};
        const size_t fixed[] = {5124006312,6001994940ULL-(b.omit_draft ? 1277709840 : 0)};
        const size_t workspace[] = {384*MiB,256*MiB};
        Layout limit = *this;
        if (!b.reinvest && format == KVFormat::q8_0_v1) limit.format = KVFormat::bf16;
        b.gpu_overhead = std::max(b.gpu_overhead,512*MiB);
        for (int d : {0,1}) {
            size_t kv = limit.compact(d,!b.omit_draft);
            size_t extra = 768*MiB+(d && !b.omit_draft ? 40*MiB : 0);
            size_t fees = baseline[d]+fixed[d]+kv+extra+workspace[d]+512*MiB;
            if (fees > total[d]) throw std::runtime_error("B25 S+ fixed cost exceeds VRAM");
            b.slot_cap[d] = std::min({b.slot_cap[d],(total[d]-fees)/expert_bytes,b.base_slots[d]});
            // Decode-width target tiles only. Each device uses <64 MiB for
            // queues, MoE, selected IDs and projections beyond cache().
            size_t actual = limit.cache(d ? split_layer : 0,d ? runtime::layers : split_layer);
            size_t required = extra+std::max(kv+workspace[d],actual+64*MiB);
            b.gpu_reserve[d] = std::max(b.gpu_reserve[d],required);
        }
        b.host_reserve = std::max(b.host_reserve,2*GiB+512*MiB);
        b.kv_credit = 0; // already counted independently on each card
    }

    // The text-only worker rejects the image protocol. Charge Python,
    // tokenizer and bounded HTTP buffers without the ViT and image pipe.
    void reserve(Budget& b, bool server = false, bool text_only = false, bool tiled = false) const {
        if (capacity < 1 || capacity > max_context || chunk < 0 || chunk > 2*prefill::device_rows)
            throw std::invalid_argument("invalid session geometry");
        b.host_limit = std::min(b.host_limit,host_ceiling);
        if (server) {
            const size_t http = text_only ? 512*MiB : 2*GiB;
            if (b.extra_host_bytes > host_ceiling-http)
                throw std::invalid_argument("server host budget");
            b.extra_host_bytes += http;
        }
        if (b.topology == Topology::B25) return reserve_split(b);
        const size_t staging = chunk > runtime::block ?
            (runtime::window+chunk)*kv_stride(layer_format(format,false)) : 0;
        // Attention, local MoE and Engram reuse the same per-tile arena.
        const auto tile = std::min(chunk,tiled ? prefill::tile_rows : prefill::device_rows);
        // The tile and split arena is shared with the 30 KiB/row Engram site.
        const size_t arena = std::max(tile*192*KiB+prefill::phase_floats*sizeof(float),chunk*30*KiB);
        const size_t restore = b.pack_bf16 ? 64*448*512*sizeof(uint16_t) : 0;
        const size_t bulk = chunk ? 40*MiB+arena+chunk*84*KiB+staging+restore : 0;
        // Keep the same safety and workspace above both formats. The credit
        // is a partition of GPU0's real free space, never added to free VRAM.
        // The CLI has neither the HTTP/ViT process nor the FP32 image pipe.
        // Keep the same 2 GiB live host floor as the worker. On A0 the
        // target and resident draft share GPU0; leave room for HIP's lazy
        // allocations in addition to the loader's planning overhead.
        const bool text = (!server || text_only) && b.omit_vision;
        const size_t required = (text ? 896 : 448)*MiB+bulk+cache(b.first_layer,b.end_layer);
        b.gpu_reserve[0] = text ? std::max(b.gpu_reserve[0],required) : required;
        b.gpu_reserve[1] = std::max(b.gpu_reserve[1],384*MiB+tile*192*KiB+chunk*32*KiB);
        // Wide turbo batches reuse the FP32 gate buffer after packing Q8.
        const char* gate = std::getenv("HY4_PP_GATE");
        bool grouped = b.cold_format == ColdFormat::w4 && tiled && chunk >= prefill::tile_rows && (!gate || (*gate && std::string_view(gate) != "0"));
        // At most one tile of packed routes (96 KiB FP32 + 36 KiB Q8
        // per 16 routes); token data, routing and Engram span the chunk.
        // Two 4-panel pinned slots, short tail and metadata fit in 64 MiB.
        // Per row: latent input/return, router, CPU result, Engram and Q8 input.
        const size_t host = grouped ? 64*MiB+tile*132*KiB+chunk*36*KiB
                                    : 128*MiB+chunk*256*KiB;
        b.host_reserve = std::max(b.host_reserve,(server || text ? 2 : 4)*GiB+
                                  (chunk ? host : 0));
        b.kv_credit = 0;
        if (format == KVFormat::q8_0_v1) {
            // Available only to the marginal allocator; fixed maps cannot grow.
            Layout ref{capacity,chunk,KVFormat::bf16,prefix};
            b.kv_credit = ref.mla(b.first_layer,b.end_layer)-mla(b.first_layer,b.end_layer);
            // Named profiles withhold credit in expert_room, explicit orders
            // in plan_hot. The prefix/rank allocator otherwise spends it even
            // with reinvest=0. Honor a larger caller reserve, never add twice.
            if (b.partial_stripes && !b.reinvest && b.expert_profile.empty() &&
                b.expert_order.empty() && b.expert_map.empty())
                b.gpu_reserve[0] = std::max(b.gpu_reserve[0],required+b.kv_credit);
        }
    }
};

inline const char* name(KVFormat f) {
    return f == KVFormat::fp32 ? "fp32" : f == KVFormat::bf16 ? "bf16" : "q8_0";
}

// Named orders create many more discontiguous loader slices. Exchange one
// ring credit for that metadata, without changing the resident slot budget.
inline unsigned target_ring(const Budget& b) { return b.expert_profile.empty() ? 8 : 7; }

inline KVFormat kv_format(int n, bool serving_defaults = false) {
    auto arg = std::getenv("HY4_KV");
    if (!arg && serving_defaults) return KVFormat::q8_0_v1;
    if (!arg) return n <= 4096 ? KVFormat::fp32 : KVFormat::bf16;
    for (auto f : {KVFormat::fp32,KVFormat::bf16,KVFormat::q8_0_v1})
        if (std::string(arg) == name(f)) return f;
    throw std::invalid_argument("HY4_KV: fp32 | bf16 | q8_0");
}

inline ColdFormat cold_format(const char* arg) {
    if (!arg || std::string(arg) == "w4") return ColdFormat::w4;
    if (std::string(arg) == "mixedbit") return ColdFormat::mixedbit;
    if (std::string(arg) == "ggufq" || std::string(arg) == "gguf") return ColdFormat::gguf_q;
    throw std::invalid_argument("HY4_COLD_FORMAT: w4 | mixedbit | ggufq");
}

// Leave the positional mode/ID grammar intact.
inline const char* target_options(int& argc, char** argv, const char*& max_ctx) {
    const char* selected = nullptr;
    int n = 1;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--profile" || arg.substr(0,10) == "--profile=") {
            if (selected) throw std::invalid_argument("duplicate --profile");
            if (arg == "--profile" && ++i == argc) throw std::invalid_argument("missing --profile");
            selected = arg == "--profile" ? argv[i] : argv[i]+10;
            profile_index(selected);
        } else if (arg == "--max-ctx" || arg.substr(0,10) == "--max-ctx=") {
            if (max_ctx) throw std::invalid_argument("duplicate --max-ctx");
            if (arg == "--max-ctx" && ++i == argc) throw std::invalid_argument("missing --max-ctx");
            max_ctx = arg == "--max-ctx" ? argv[i] : argv[i]+10;
        } else argv[n++] = argv[i];
    }
    argc = n;
    argv[n] = nullptr;
    return selected;
}

inline void expert_policy(Budget& b, const char* selected = nullptr) {
    if (!selected) selected = std::getenv("HY4_EXPERT_PROFILE");
    if (selected) {
        profile_index(selected);
        b.expert_profile = selected;
        if (auto path = std::getenv("HY4_PROFILE_FILE")) b.profile_file = path;
        else b.profile_file = (std::filesystem::read_symlink("/proc/self/exe").parent_path()/
                               "profiles.bin").string();
    }
    b.cold_format = cold_format(std::getenv("HY4_COLD_FORMAT"));
    if (b.cold_format == ColdFormat::mixedbit) {
        const char* path = std::getenv("HY4_COLD_CACHE");
        if (!path || !*path) throw std::invalid_argument("mixedbit requires HY4_COLD_CACHE");
        b.cold_cache = path;
    }
    if (auto path = std::getenv("HY4_EXPERT_MAP")) b.expert_map = path;
    if (auto path = std::getenv("HY4_EXPERT_ORDER")) b.expert_order = path;
    check_policy(b);
    if (auto arg = std::getenv("HY4_BASE_SLOTS")) {
        std::istringstream in(arg);
        char comma;
        auto& s = b.base_slots;
        if ((b.expert_order.empty() && b.expert_profile.empty()) || !(in >> s[0] >> comma >> s[1]) || comma != ',' ||
            !(in >> std::ws).eof() || s[0] > moe_layers*experts || s[1] > moe_layers*experts-s[0])
            throw std::invalid_argument("HY4_BASE_SLOTS requires an order/profile and GPU0,VII caps");
    }
    if (auto arg = std::getenv("HY4_REINVEST")) {
        if (std::string(arg) != "0" && std::string(arg) != "1")
            throw std::invalid_argument("HY4_REINVEST: 0 | 1");
        b.reinvest = std::string(arg) == "1";
    }
}
} // namespace hy4::target
