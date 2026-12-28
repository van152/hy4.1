#pragma once
#include "runtime.hpp"
#include "layout.hpp"
#include "../prefill/history.hpp"
#include <cmath>

namespace hy4::target {

// The extra ring rows protect all earlier queries in a tile and a complete
// speculative rollback. Short sessions keep L7's arbitrary prefix rewinds.
struct LayerState {
    bool dsa;
    KVFormat format;
    int rows, recent;
    Buffer<std::byte> data;
    Floats pooled, tokens;

    LayerState(bool sparse, Layout layout, std::byte* arena = nullptr)
        : dsa(sparse), format(layer_format(layout.format,sparse)), rows(layout.kv_rows(sparse)),
          recent(layout.key_rows()), data(layout.allocated_rows(sparse)*kv_stride(format),arena),
          pooled(sparse ? (layout.capacity+3)/4*128 : 1), tokens(sparse ? recent*128 : 1) {}
    KVView view() const { return {data.p,format,rows}; }

    // In the linear FP32 control, project directly to the final row.
    float* project(const Run& r, float* scratch) {
        if (format == KVFormat::fp32 && r.pos+r.k <= rows)
            return reinterpret_cast<float*>(data.p)+r.pos*576;
        return scratch;
    }
    void publish(const Run& r, const float* src, KVFault* fault) {
        if (format != KVFormat::fp32 || r.pos+r.k > rows)
            store_kv(data.p,format,rows,r.pos,src,r.k,r.s,fault);
    }

    // Only the unsealed prefix of the current group is needed to pool the
    // next chunk. Keep 12 recent projected keys so a rejected tail can be
    // overwritten and re-sealed, even across two four-token boundaries.
    void transfer(int pos, int count, float* block, bool save, Stream s) {
        while (count) {
            int slot = pos%recent, m = std::min(count,recent-slot);
            float* ring = tokens.p+slot*128;
            HY4_HIP(hipMemcpyAsync(save ? ring : block,save ? block : ring,
                                    m*128*sizeof(float),hipMemcpyDeviceToDevice,s));
            count -= m;
            pos += m;
            block += m*128;
        }
    }

    float* index(const Run& r, Weights w, const string& p, const float* mix,
                 const float* angles, float* scratch) {
        prefill::Groups g(r.pos,r.k);
        bool linear = r.pos+r.k <= recent;
        auto keys = linear ? tokens.p+g.first*4*128 : scratch;
        if (!linear) transfer(g.first*4,g.carry,keys,false,r.s);
        auto next = keys+g.carry*128;
        w.linear(r,p+"token_key_projection",mix,next,128,width);
        rms(next,w.bf(p+"token_key_norm.weight",128),128,128,r.k,r.s);
        if (g.completed) {
            Pool pool{w.fp(p+"key_value_projection.weight",128*128),
                      w.fp(p+"key_gate_projection.weight",128*128),
                      w.fp(p+"intra_group_ape",4*128),w.fp(p+"key_norm.weight",128),
                      keys,angles+g.first*64,pooled.p+g.first*128,true};
            pool_keys(pool,g.completed,r.s);
        }
        if (!linear) {
            int skip = std::max(0,r.k-recent);
            transfer(r.pos+skip,r.k-skip,next+skip*128,true,r.s);
        }
        return next;
    }
};

struct Context {
    int capacity, groups;
    KVFormat format;
    std::unique_ptr<Buffer<std::byte>> windows;
    std::unique_ptr<LayerState> layer[layers];
    Floats swa, dsa, group;
    Pinned report{sizeof(int)};
    Buffer<KVFault> fault{1};
    vector<int> history;
    int high_water = 0;
    int angle_rows, angle_base = 0, window_rows;
    int saved = 0, ring_floor = 0;
    Image image;

    // Called after the writer stream has retired, before publishing history.
    // A failed session stays poisoned, even if its logical tip is rewound.
    void check_kv() const {
        int code;
        std::memcpy(&code,report.data(),sizeof(code));
        if (code)
            throw std::runtime_error(string(code > 0 ? "invalid Q8 KV" : "invalid DSA recall") +
                                     " at position " + to_string(std::abs(code)-1));
    }

    bool prefix_cache() const { return angle_rows < capacity; }
    int oldest_window() const {
        return std::max(ring_floor,high_water-(window_rows-runtime::window));
    }
    const float* dsa_angles(int pos) const { return dsa.p+(pos-angle_base)*64; }

    // A checkpoint is always a group boundary, so no projected-key carry
    // is needed. Pooled groups and MLA before it are immutable and linear.
    void window_copy(int end, bool save) {
        if (!prefix_cache() || end < 0 || end > int(history.size()) ||
            end%4 || (!save && end != saved))
            throw std::logic_error("invalid SWA checkpoint");
        int count = std::min(end,runtime::window);
        for (const auto& l : layer) {
            if (l->dsa) continue;
            size_t stride = kv_stride(l->format);
            int slot = (end-count)%l->rows;
            auto copy = [&](int from, int to, int n) {
                if (!n) return;
                auto ring = l->data.p+from*stride;
                auto backup = l->data.p+(l->rows+to)*stride;
                HY4_HIP(hipMemcpy(save ? backup : ring,save ? ring : backup,
                                  n*stride,hipMemcpyDeviceToDevice));
            };
            int first = std::min(count,l->rows-slot);
            copy(slot,0,first);
            copy(0,first,count-first);
        }
        if (save) saved = end;
        else {
            ring_floor = end;
            high_water = end+max_batch; // no projected keys preceding the cut
        }
    }

    void validate(const vector<int>& ids) const {
        int row = int(history.size());
        for (int id : ids) {
            if (id < 0 || id >= vocab || id == runtime::pad || id == 120124 ||
                (id == Image::pad) != image.contains(row++))
                throw std::invalid_argument("unexpected padding or image slot");
        }
    }

    void bind(Run& r) {
        if (r.pos < 0 || r.k < 1 || r.k > angle_rows || r.pos > capacity-r.k)
            throw std::out_of_range("context tile");
        if (r.pos < angle_base || r.pos+r.k > angle_base+angle_rows) {
            // Before launching any layer, never inside a captured graph.
            int base = std::min(r.pos,capacity-angle_rows);
            angles(dsa.p,angle_rows,1,1.e7f,image,base);
            angle_base = base;
        }
        r.image_start = image.start;
        r.image_end = image.end();
    }

    void embed_rows(BF table, Tokens ids, float* out, int n, Stream s, int pos,
                    float* scratch, int* position = nullptr, bool gathered = false) const {
        int first = std::max(image.start,pos), end = std::min(image.end(),pos+n);
        if (first < end) {
            auto data = image.features.data()+(first-image.start)*width;
            HY4_HIP(hipMemcpyAsync(scratch,data,(end-first)*width*sizeof(float),
                                    hipMemcpyHostToDevice,s));
        }
        const float* pixels = first < end ? scratch : nullptr;
        if (gathered) expand_rows(table,ids,out,n,s,pos,position,pixels,first-pos);
        else embed(table,ids,out,n,s,pos,position,pixels,first-pos);
    }

    void set_image(Image next) {
        if (!history.empty()) throw std::logic_error("image requires a cold prefix");
        if (!image.height && !next.height) return;
        if (next.end() > capacity ||
            next.features.size() != size_t(next.height)*next.width*width)
            throw std::invalid_argument("image payload size");
        image = std::move(next);
        positions(image);
    }

    void positions(const Image& grid) {
        angles(swa.p,capacity,1,1.e4f,grid);
        angle_base = 0;
        angles(dsa.p,angle_rows,1,1.e7f,grid);
        angles(group.p,groups,4,1.e7f,grid);
    }

    void angles(float* dst, int count, int stride, float theta, const Image& grid, int base = 0) {
        vector<float> table(count*64);
        for (int j = 0; j < 32; ++j) {
            float inv = 1.f/std::pow(theta,j/32.f);
            for (int i = 0; i < count; ++i) {
                float angle = grid.position(base+i*stride,j)*inv;
                table[i*64+j] = std::cos(angle);
                table[i*64+32+j] = std::sin(angle);
            }
        }
        upload(dst,table.data(),table.size()*sizeof(float));
    }

    Context(const Catalog& c, int n, int chunk, KVFormat f, int lo = 0, int hi = layers,
            bool prefix = false)
        : capacity(n), groups((n+3)/4), format(f), swa(n*64),
          dsa((prefix ? Layout::angle_page : n)*64), group(groups*64),
          angle_rows(prefix ? Layout::angle_page : n) {
        void* alias;
        HY4_HIP(hipHostGetDevicePointer(&alias,report.data(),0));
        KVFault status{0,static_cast<int*>(alias)};
        std::memcpy(report.data(),&status.code,sizeof(status.code));
        upload(fault.p,&status,sizeof(status));
        Layout layout{n,chunk,f,prefix};
        window_rows = layout.kv_rows(false);
        // Avoid per-layer HIP allocation rounding above the 2 MiB boundary.
        size_t stride = layout.allocated_rows(false)*kv_stride(layer_format(f,false));
        if (prefix) windows = std::make_unique<Buffer<std::byte>>(Layout::swa_layers*stride);
        int slot = 0;
        history.reserve(n);
        positions(image);
        for (int i = lo; i < hi; ++i) {
            auto key = "model.layers."+to_string(i)+".self_attn.learnable_sink_param";
            bool sparse = runtime::dsa(i);
            auto& shape = c.at(key).shape;
            if (shape.size()!=1 || shape[0]!=(sparse ? 32 : 64))
                throw std::runtime_error("unexpected attention layer: "+key);
            auto view = windows && !sparse ? windows->p+stride*slot++ : nullptr;
            layer[i] = std::make_unique<LayerState>(sparse,layout,view);
        }
    }
};

} // namespace hy4::target
