#pragma once
#include "draft_mla.hpp"
#include <type_traits>

namespace hy4::runtime {
// All external inputs to the captured body travel in one packet per proposal.
// Fusion consumes the caller-owned hidden row directly, outside the graph.
struct DraftInput {
    int anchor, position;
    mla::History history[shared_layers.size()];
};
static_assert(std::is_trivially_copyable_v<DraftInput>);

__global__ void publish_input(DraftInput* dst, DraftInput input) {
    if (!threadIdx.x) *dst = input;
}

struct DraftGraph {
    DeviceBuffer<DraftInput> input{1};
    hipGraphExec_t exec{};
    size_t launches = 0;
    ~DraftGraph() { if (exec) (void)hipGraphExecDestroy(exec); }

    template<class F> void submit(hipStream_t s, const DraftInput& current, F capture) {
        if (!exec) {
            hipGraph_t graph{};
            HY4_HIP(hipStreamBeginCapture(s,hipStreamCaptureModeThreadLocal));
            try { capture(input.ptr); }
            catch (...) {
                (void)hipStreamEndCapture(s,&graph);
                if (graph) (void)hipGraphDestroy(graph);
                throw;
            }
            HY4_HIP(hipStreamEndCapture(s,&graph));
            if (!graph) throw std::runtime_error("empty draft graph");
            hipGraphExec_t built{};
            auto rc = hipGraphInstantiate(&built,graph,nullptr,nullptr,0);
            (void)hipGraphDestroy(graph);
            HY4_HIP(rc);
            exec = built;
        }
        // This launch takes a by-value copy. Neither a caller stack address
        // nor a previous selection pointer is stored in the graph nodes.
        publish_input<<<1,32,0,s>>>(input.ptr,current);
        HY4_HIP(hipGetLastError());
        HY4_HIP(hipGraphLaunch(exec,s));
        ++launches;
    }
};

} // namespace hy4::runtime
