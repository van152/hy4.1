// Exercise the same captured kernels with different anchors, positions,
// sparse selections, cache addresses, and streams. No model required.
#include "../runtime/draft_graph.hpp"
#include "../runtime/draft_lc.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace hy4;
using namespace hy4::runtime;
using namespace hy4::runtime::mla;

namespace {
template<class T>
void upload(T* p, const std::vector<T>& x) {
    HY4_HIP(hipMemcpy(p,x.data(),x.size()*sizeof(T),hipMemcpyHostToDevice));
}

// Preserve all output bits, including unselected and padded positions.
template<class T>
void append(std::vector<unsigned char>& out, const T* p, size_t count) {
    if (!count) return;
    auto offset = out.size();
    out.resize(offset+sizeof(T)*count);
    HY4_HIP(hipMemcpy(out.data()+offset,p,count*sizeof(T),hipMemcpyDeviceToHost));
}

constexpr int cap = 4096, words = queries*proj, scores = queries*nh*stride;
struct Check {
    DeviceBuffer<Q8Row> q8{2*cap};
    DeviceBuffer<BF> dense{cap*kv_dim}, q{words}, keys{queries*kv_dim}, sink{nh}, bank{10*width};
    DeviceBuffer<int> ids{2*topk};
    DeviceBuffer<float> x{states}, scale{1};
    DeviceBuffer<_Float16> packed{2*width};
    DeviceBuffer<DraftResult> result{1};
    Scratch scratch;
    DraftGraph replay;
    int captures = 0;
    std::vector<BF> query, kv;

    Check() : query(words), kv(queries*kv_dim) {
        std::mt19937 rng(23701);
        std::vector<Q8Row> rows(2*cap);
        for (auto& row : rows) {
            for (auto& block : row.block) {
                block.d = _Float16((rng()%16+1)/2048.f);
                for (auto& v : block.q) v = int(rng()%255)-127;
            }
            for (auto& v : row.rope) v = kv_bf(float(int(rng()%1025)-512)/512.f);
        }
        upload(q8.ptr,rows);
        std::vector<BF> history(cap*kv_dim), scalars(nh), embeddings(10*width);
        for (auto v : {&query,&kv,&history,&scalars,&embeddings})
            for (auto& y : *v) y = kv_bf(float(int(rng()%2049)-1024)/1024.f);
        upload(dense.ptr,history);
        upload(sink.ptr,scalars);
        upload(bank.ptr,embeddings);
        std::vector<float> state(states);
        for (auto& v : state) v = float(int(rng()%4097)-2048)/1024.f;
        upload(x.ptr,state);
    }

    void submit(hipStream_t s, int path, const DraftInput& data, const DraftInput* live) {
        const mla::History& h = data.history[0];
        auto dynamic = live ? live->history : nullptr;
        auto sel = scratch.sel.ptr;
        auto rows = scratch.rows.ptr;
        auto prob = scratch.prob.ptr;
        auto part = scratch.partial.ptr;
        auto dest = scratch.latent_state.ptr;
        auto error = &result.ptr->invalid;
        compact<<<1,256,0,s>>>(h.selected,h.end,sel,error,dynamic);
        rotate<<<queries*(nh+1),32,0,s>>>(q.ptr,keys.ptr,data.position,live ? &live->position : nullptr);
        if (path) {
            gather_lanes<<<stride,128,0,s>>>(h,keys.ptr,sel,rows,dynamic);
            attend_dot<false,4,true><<<dim3((stride+7)/8,nh),64,0,s>>>(rows,x.ptr,q.ptr,sel,prob,nullptr);
        } else {
            gather<<<stride,128,0,s>>>(h,keys.ptr,sel,rows);
            attend_dot<false,4><<<dim3((stride+15)/16,nh),128,0,s>>>(rows,x.ptr,q.ptr,sel,prob,nullptr);
        }
        softmax<<<queries*nh,256,0,s>>>(prob,sink.ptr,sel,error);
        if (path) {
            fast_mix<4><<<dim3(1,nh,splits),128,0,s>>>(rows,sel,prob,part);
            merge_lanes<<<states/512,128,0,s>>>(sel,part,dest);
        } else {
            fast_mix<2><<<dim3(2,nh,splits),128,0,s>>>(rows,sel,prob,part);
            merge<<<states/256,256,0,s>>>(sel,part,dest);
        }
        ops::pack_lc<<<1,256,0,s>>>(bank.ptr+width,bank.ptr,bank.ptr+2*width,data.anchor,
                                    result.ptr,0,packed.ptr,scale.ptr,nullptr,live ? &live->anchor : nullptr);
    }

    std::vector<unsigned char> run(hipStream_t s, const DraftInput& data, int path, int n, bool invalid) {
        upload(q.ptr,query);
        upload(keys.ptr,kv);
        HY4_HIP(hipMemsetAsync(result.ptr,0,sizeof(DraftResult),s));
        HY4_HIP(hipMemsetAsync(scratch.sel.ptr,0xff,sizeof(Selection),s));
        HY4_HIP(hipMemsetAsync(scratch.prob.ptr,255,scores*sizeof(float),s));
        HY4_HIP(hipMemsetAsync(scratch.latent_state.ptr,255,states*sizeof(float),s));
        HY4_HIP(hipMemsetAsync(scratch.partial.ptr,255,splits*states*sizeof(float),s));
        if (path == 2) {
            replay.submit(s,data,[&](const DraftInput* live) {
                ++captures;
                submit(s,2,DraftInput{},live);
            });
        } else submit(s,path,data,nullptr);
        HY4_HIP(hipGetLastError());
        HY4_HIP(hipStreamSynchronize(s));
        DraftResult host{};
        HY4_HIP(hipMemcpy(&host,result.ptr,sizeof(host),hipMemcpyDeviceToHost));
        if (host.invalid != int(invalid)) throw std::runtime_error("invalid selection handling");
        Selection sel{};
        HY4_HIP(hipMemcpy(&sel,scratch.sel.ptr,sizeof(sel),hipMemcpyDeviceToHost));
        if (sel.n != n) throw std::runtime_error("selection count");
        std::vector<unsigned char> out;
        append(out,scratch.sel.ptr->ids,n);
        append(out,scratch.prob.ptr,scores);
        append(out,scratch.latent_state.ptr,states);
        append(out,q.ptr,query.size());
        append(out,keys.ptr,kv.size());
        append(out,packed.ptr,2*width);
        append(out,scale.ptr,1);
        return out;
    }
};
} // namespace

int main() try {
    HY4_HIP(hipSetDevice(0));
    hipStream_t streams[2];
    for (auto& s : streams) HY4_HIP(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
    Check test;
    int cases = 0;
    for (int count : {0,1,2,59,63,64,65,127,128,129,517,1537,2045,2048,7,2048}) {
        for (int format : {0,1}) {
            int end = 2060+(cases*631)%1900;
            int side = (cases/2)%2;
            bool invalid = count == 7;
            std::vector<int> ids(topk,-1);
            for (int i = 0; i < count; ++i)
                ids[(i*271)%topk] = (i/2*191+cases)%end; // repeated keys and scattered holes
            if (invalid) ids[1] = end;
            auto selected = test.ids.ptr+side*topk;
            upload(selected,ids);
            KVView cache = format ? KVView{test.q8.ptr+side*cap,KVFormat::q8_0_v1,cap}
                                  : KVView{test.dense.ptr,KVFormat::bf16,cap};
            DraftInput data{(cases+3)%10,end,{}};
            for (auto& h : data.history) h = {cache,selected,end};
            auto s = streams[cases%2];
            auto expected = test.run(s,data,0,count,invalid);
            for (int path : {1,2})
                if (expected != test.run(s,data,path,count,invalid))
                    throw std::runtime_error("draft attention or live input mismatch");
            ++cases;
        }
    }
    if (test.captures != 1) throw std::runtime_error("graph was not reused");
    for (auto s : streams) HY4_HIP(hipStreamDestroy(s));
    std::printf("Draft MLA: %d direct/packed and %d graph comparisons passed\n",cases,cases);
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
