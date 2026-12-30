#include "tier_loader.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>
#include <unistd.h>

// oak has the Jansson 2.x runtime but not the development package. Use only
// its public C functions, never the private layout of JSON values.
#if __has_include(<jansson.h>)
#include <jansson.h>
#else
extern "C" {
struct json_t;
struct json_error_t;
json_t* json_loadb(const char*, size_t, size_t, json_error_t*);
void json_delete(json_t*);
json_t* json_object_get(const json_t*, const char*);
void* json_object_iter(json_t*);
void* json_object_iter_next(json_t*, void*);
const char* json_object_iter_key(void*);
json_t* json_object_iter_value(void*);
const char* json_string_value(const json_t*);
json_t* json_array_get(const json_t*, size_t);
size_t json_array_size(const json_t*);
int json_unpack(json_t*, const char*, ...);
}
using json_int_t = long long;
constexpr size_t JSON_REJECT_DUPLICATES = 1;
#endif

namespace hy4 {
namespace {

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

size_t aligned(size_t n) { return (n + page - 1) & ~(page - 1); }

using Json = std::unique_ptr<json_t, decltype(&json_delete)>;
constexpr size_t metadata_limit = 16 * MiB;

Json parse(const void* data, size_t n, const std::string& path) {
    Json j(json_loadb(static_cast<const char*>(data), n, JSON_REJECT_DUPLICATES, nullptr),
           json_delete);
    check(bool(j), "invalid JSON or duplicate keys: " + path);
    return j;
}

Json document(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto n = in.tellg();
    check(n > 0 && n <= std::streamoff(metadata_limit), "missing/invalid document: " + path);
    std::string bytes(size_t(n), '\0');
    in.seekg(0);
    check(bool(in.read(bytes.data(), n)), "short document: " + path);
    return parse(bytes.data(), bytes.size(), path);
}

template<class Fn>
void items(json_t* obj, Fn fn) {
    auto* it = json_object_iter(obj);
    check(it, "expected nonempty object");
    for (; it; it = json_object_iter_next(obj, it))
        fn(std::string(json_object_iter_key(it)), json_object_iter_value(it));
}

json_t* get(json_t* obj, const std::string& key) {
    auto* v = json_object_get(obj, key.c_str());
    check(v, "missing field: " + key);
    return v;
}

std::string string(json_t* j) {
    auto* s = json_string_value(j);
    check(s, "expected string");
    return s;
}

size_t number(json_t* j) {
    json_int_t i;
    check(j && json_unpack(j, "I", &i) == 0 && i >= 0, "expected nonnegative integer");
    return size_t(i);
}

using Shape = std::vector<size_t>;
Shape dims(json_t* j) {
    check(json_array_size(j) > 0 && json_array_size(j) <= 16, "invalid dimensions");
    Shape out;
    for (size_t i = 0; i < json_array_size(j); ++i) out.push_back(number(json_array_get(j, i)));
    return out;
}

Json header(const Shard& file, size_t& start) {
    alignas(page) std::byte first[page];
    auto* p = file.read(0, 8, first, page);
    uint64_t n;
    std::memcpy(&n, p, 8);
    check(n > 0 && n <= metadata_limit && n <= file.size() - 8, "bad header: " + file.path);
    start = 8 + n;
    if (start <= page) return parse(p+8, n, file.path);
    const size_t bytes = aligned(start);
    std::unique_ptr<void, decltype(&std::free)> buf(std::aligned_alloc(page, bytes), std::free);
    if (!buf) throw std::bad_alloc();
    return parse(file.read(0, start, buf.get(), bytes) + 8, n, file.path);
}

Tensor decode(std::shared_ptr<const Shard> file, size_t start, json_t* obj,
              const std::string& name) {
    static const std::map<std::string, std::pair<DType, size_t>> types{
        {"BF16", {DType::BF16, 2}}, {"F32", {DType::F32, 4}}, {"F8_E4M3", {DType::F8_E4M3, 1}},
        {"I32", {DType::I32, 4}}, {"I64", {DType::I64, 8}}};
    const auto type = string(get(obj, "dtype"));
    check(types.count(type), "unsupported dtype: " + type);
    auto [dtype, bytes] = types.at(type);
    auto shape = dims(get(obj, "shape"));
    const auto range = dims(get(obj, "data_offsets"));
    for (auto d : shape) {
        check(d && d <= SIZE_MAX / bytes, "bad shape: " + name);
        bytes *= d;
    }
    check(range.size() == 2 && range[0] < range[1] && range[1] <= file->size() - start &&
          range[1] - range[0] == bytes, "invalid offsets: " + name);
    return {std::move(file), start + range[0], bytes, dtype, std::move(shape),
            Kind::hot, Encoding::plain, {}};
}

void quant_config(json_t* cfg) {
    auto* q = get(cfg, "quantization_config");
    check(string(get(q, "quant_method")) == "compressed-tensors" &&
          string(get(q, "format")) == "mixed-precision" &&
          string(get(q, "quantization_status")) == "compressed", "wrong checkpoint format");
    auto* groups = get(q, "config_groups");
    for (std::string name : {"moe_int4", "dfly_lc_proj", "linear_fp8",
                             "draft_fp8_block_dfly", "dfly_private_lm_head"}) {
        const bool packed = name == "moe_int4" || name == "dfly_lc_proj";
        // This export nests both private groups under the draft block.
        auto* parent = (name == "dfly_private_lm_head" || name == "dfly_lc_proj")
                         ? get(groups, "draft_fp8_block_dfly") : groups;
        auto* group = get(parent, name);
        auto* w = get(group, "weights");
        int sym = 0, dynamic = 0;
        check(string(get(group, "format")) == (packed ? "pack-quantized" : "float-quantized") &&
              number(get(w, "num_bits")) == (packed ? 4 : 8) &&
              string(get(w, "type")) == (packed ? "int" : "float") &&
              string(get(w, "strategy")) == (packed ? "group" : "block") &&
              json_unpack(get(w, "symmetric"), "b", &sym) == 0 && sym &&
              json_unpack(get(w, "dynamic"), "b", &dynamic) == 0 && !dynamic &&
              (packed ? number(get(w, "group_size")) == 128 :
                        dims(get(w, "block_structure")) == Shape{128,128}),
              "unsupported quantization: " + name);
    }
}

bool ends(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size()-suffix.size(), suffix.size(), suffix) == 0;
}

void pair_weights(std::map<std::string, Tensor>& ts, bool compact) {
    size_t n_moe = 0, n_draft = 0, n_fp8 = 0, n_compact = 0;
    for (auto& [name, t] : ts) {
        if (t.encoding == Encoding::gguf_q) {
            check(t.kind == Kind::expert && t.expert_layer >= 1 &&
                  t.expert_layer <= moe_layers && gq_valid(GQuant(t.gguf_type)) &&
                  t.bytes == size_t(experts)*gq_tensor_bytes(GQuant(t.gguf_type)),
                  "invalid compact GGUF expert: " + name);
            ++n_compact;
            continue;
        }
        const bool moe = name.find(".mlp.experts.") != std::string::npos;
        if (moe) t.kind = Kind::expert;
        Shape scale;
        if (ends(name, "_packed")) {
            check(t.dtype == DType::I32 && t.shape.size() == (moe ? 3 : 2), "bad pack: " + name);
            const std::string base = name.substr(0, name.size()-7);
            t.encoding = Encoding::int4_group128;
            t.scale = base + "_scale";
            scale = t.shape;
            check(scale.back() % 16 == 0, "bad INT4 group: " + name);
            scale.back() /= 16;  // 8 nibbles per I32, 128 values per scale
            if (moe) {
                ++n_moe;
            } else {
                const auto& s = ts.at(base + "_shape");
                check(s.dtype == DType::I64 && s.shape == Shape{2}, "bad logical shape: " + name);
                alignas(page) std::byte scratch[2*page];
                uint64_t logical[2];
                std::memcpy(logical, s.file->read(s.offset, s.bytes, scratch, sizeof scratch), s.bytes);
                check(logical[0] == t.shape[0] && logical[1] == t.shape[1]*8,
                      "inconsistent weight_shape: " + name);
                ++n_draft;
            }
        } else if (t.dtype == DType::F8_E4M3) {
            check(t.shape.size() == 2, "bad FP8: " + name);
            t.encoding = Encoding::fp8_block128;
            t.scale = name + "_scale";
            scale = {(t.shape[0]+127)/128, (t.shape[1]+127)/128};
            ++n_fp8;
        } else {
            if (moe || ends(name, ".weight_scale")) {
                check(ends(name, "_scale"), "unsupported expert tensor: " + name);
                const auto base = name.substr(0, name.size()-6);
                check(ts.count(base+"_packed") ||
                      (!moe && ts.count(base) && ts.at(base).dtype == DType::F8_E4M3),
                      "orphan scale: " + name);
            }
            continue;
        }
        const auto& s = ts.at(t.scale);
        check(s.shape == scale && s.dtype == DType::BF16, "bad scales: " + t.scale);
    }
    check((compact ? n_moe == 0 && n_compact == moe_layers*3 : n_moe == 82 && n_compact == 0) &&
          n_draft == 4 && n_fp8 == 154, "incomplete Hy4.1 quantized weights");
    for (int i = 1; i <= moe_layers; ++i) {
        const auto base = "model.layers." + std::to_string(i) + ".mlp.experts.";
        if (!compact) {
            check(ts.at(base + "gate_up_proj_packed").shape == Shape{experts,3072,192} &&
                  ts.at(base + "down_proj_packed").shape == Shape{experts,1536,192},
                  "wrong expert layout: " + base);
            for (auto key : {"gate_up_proj_packed", "down_proj_packed"}) {
                auto& weight = ts.at(base + key);
                weight.expert_layer = ts.at(weight.scale).expert_layer = i;
            }
        } else {
            for (int part = 0; part < 3; ++part)
                check(ts.at(Catalog::expert_quant_name(i, part)).expert_layer == i,
                      "wrong compact expert layer: " + base);
        }
    }
}

uint8_t gguf_gquant(const std::string& type) {
    if (type == "Q2_K") return uint8_t(GQuant::Q2_K);
    if (type == "Q3_K") return uint8_t(GQuant::Q3_K);
    if (type == "IQ4_XS") return uint8_t(GQuant::IQ4_XS);
    if (type == "Q4_K") return uint8_t(GQuant::Q4_K);
    throw std::runtime_error("unsupported GGUF expert quant: " + type);
}

}  // namespace

Shard::Shard(std::string p) : path(std::move(p)) {
    fd_ = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC | O_NOFOLLOW);
    if (fd_ < 0) throw std::system_error(errno, std::generic_category(), path);
    struct stat st{};
    if (fstat(fd_, &st) || !S_ISREG(st.st_mode) || st.st_size < 8) {
        close(fd_);
        throw std::runtime_error("invalid shard: " + path);
    }
    size_ = st.st_size;
}

Shard::~Shard() { close(fd_); }

std::array<uint64_t,4> Shard::identity() const {
    struct stat st{};
    if (fstat(fd_,&st)) throw std::system_error(errno,std::generic_category(),path);
    return {st.st_dev,st.st_ino,uint64_t(st.st_size),
            uint64_t(st.st_mtim.tv_sec)*1000000000+st.st_mtim.tv_nsec};
}

const std::byte* Shard::read(size_t off, size_t n, void* buf, size_t capacity) const {
    const size_t skip = off % page;
    if (!buf || !n || off > size_ || n > size_-off || aligned(skip+n) > capacity ||
        uintptr_t(buf) % page) throw std::out_of_range("invalid direct read: " + path);
    ssize_t got;
    do {
        got = pread(fd_, buf, aligned(skip+n), off-skip);
    } while (got < 0 && errno == EINTR);
    if (got < 0) throw std::system_error(errno, std::generic_category(), path);
    // A final direct read may legitimately end partway through a page.
    if (size_t(got) < skip+n) throw std::runtime_error("short direct read: " + path);
    return static_cast<const std::byte*>(buf) + skip;
}

Catalog::Catalog(const std::string& dir) {
    static_assert(sizeof(size_t) == 8 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
    const auto cfg = document(dir + "/config.json");
    quant_config(cfg.get());
    const auto index = document(dir + "/model.safetensors.index.json");
    auto* weights = get(index.get(), "weight_map");
    std::map<std::string, size_t> files;
    items(weights, [&](const auto&, auto* j) {
        const auto file = string(j);
        check(ends(file, ".safetensors") && file.find('/') == std::string::npos,
              "invalid shard name: " + file);
        ++files[file];
    });
    const std::string gpath = dir + "/gguf_experts.json";
    const bool native = std::ifstream(gpath).good();
    size_t total = 0;
    for (const auto& [name, count] : files) {
        auto path = dir + "/" + name;
        // Only native Engram aliases may refer to the external base checkpoint.
        if (native && name.rfind("hy4-engram-",0) == 0) path = std::filesystem::canonical(path).string();
        auto file = std::make_shared<Shard>(path);
        size_t start;
        auto h = header(*file, start);
        std::vector<std::pair<size_t, size_t>> extents;
        items(h.get(), [&](const auto& key, auto* obj) {
            if (key == "__metadata__") return;
            check(string(get(weights, key)) == name, "index/shard disagreement: " + key);
            auto t = decode(file, start, obj, key);
            extents.emplace_back(t.offset, t.bytes);
            check(tensors_.emplace(key, std::move(t)).second, "duplicate tensor: " + key);
        });
        check(extents.size() == count, "missing tensors: " + name);
        std::sort(extents.begin(), extents.end());
        for (auto [offset, bytes] : extents) {
            check(offset == start && bytes <= SIZE_MAX-total, "gap/overlap/overflow: " + name);
            start += bytes;
            total += bytes;
        }
        check(start == file->size(), "unindexed bytes: " + name);
    }
    check(total == number(get(get(index.get(), "metadata"), "total_size")), "wrong total_size");
    // Optional compact GGUF expert manifest. The raw Q2_K/Q3_K/IQ4_XS byte
    // streams are read directly from the GGUF shard, never converted to W4.
    if (native) {
        const auto manifest = document(gpath);
        const auto gguf_path = string(get(manifest.get(), "gguf"));
        auto gguf_file = std::make_shared<Shard>(gguf_path);
        auto* layers = get(manifest.get(), "experts");
        size_t seen_layers = 0;
        std::vector<bool> layer_seen(moe_layers);
        items(layers, [&](const std::string& layer_key, auto* obj) {
            const int layer = std::stoi(layer_key);
            check(layer >= 1 && layer <= moe_layers && layer_key == std::to_string(layer) && !layer_seen[layer-1],
                  "invalid or duplicate compact expert layer: " + layer_key);
            layer_seen[layer-1] = true;
            ++seen_layers;
            for (int part = 0; part < 3; ++part) {
                const char* keys[3] = {"gate", "up", "down"};
                auto* e = get(obj, keys[part]);
                const auto type = gguf_gquant(string(get(e, "type")));
                const auto offset = number(get(e, "offset"));
                const auto bytes = number(get(e, "bytes"));
                check(offset <= gguf_file->size() && bytes <= gguf_file->size() - offset &&
                      bytes == size_t(experts)*gq_tensor_bytes(GQuant(type)),
                      "invalid compact expert range: " + layer_key);
                Tensor t;
                t.file = gguf_file;
                t.offset = offset;
                t.bytes = bytes;
                t.dtype = DType::GGUF_Q;
                t.shape = {size_t(experts), size_t(gq_rows), size_t(gq_cols)};
                t.kind = Kind::expert;
                t.encoding = Encoding::gguf_q;
                t.expert_layer = layer;
                t.gguf_type = type;
                const auto name = Catalog::expert_quant_name(layer, part);
                check(tensors_.emplace(name, std::move(t)).second, "duplicate tensor: " + name);
                if (part == 1) check(type == qtypes_[layer-1][0], "mismatched gate/up formats: " + layer_key);
                qtypes_[layer-1][part] = type;
            }
        });
        check(seen_layers == moe_layers, "incomplete compact expert manifest");
        compact_ = true;
    }
    pair_weights(tensors_, compact_);

    auto* text = get(cfg.get(), "text_config");
    const auto layers = dims(get(text, "engram_layer_ids"));
    check(layers == Shape{2,12,22,32} && number(get(text, "n_routed_experts")) == experts,
          "wrong Hy4.1 configuration");
    for (size_t id : layers) {
        // Config uses one-based layer numbers, checkpoint keys are zero-based.
        auto& table = tables_[id-1];
        table.name = "model.layers." + std::to_string(id-1) +
                     ".engram_layer.multi_head_embedding.embedding.weight";
        auto& t = tensors_.at(table.name);
        t.kind = Kind::engram;
        auto* groups = get(get(text, "engram_layer_head_vocab_sizes"), std::to_string(id));
        check(json_array_size(groups) == 2, "bad Engram groups");
        size_t h = 0;
        table.starts[0] = 0;
        for (int i = 0; i < 2; ++i) {
            const auto sizes = dims(json_array_get(groups, i));
            check(sizes.size() == heads/2, "bad Engram heads");
            for (size_t n : sizes) {
                check(n && n <= SIZE_MAX-table.starts[h], "bad vocabulary");
                table.starts[h+1] = table.starts[h] + n;
                ++h;
            }
        }
        check(t.dtype == DType::BF16 && t.shape == Shape{table.starts.back(), row_bytes/2},
              "Engram row count/width mismatch: " + table.name);
    }
}

}  // namespace hy4
