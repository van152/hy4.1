#pragma once
#include "../core/tier_loader.hpp"
#include "../kernels/cold_mixedbit.hpp"

namespace hy4::target {
// Bind once. Keep logical slots so decode profiling, bulk job offsets and
// both GPU route masks remain identical to those of the W4 placement.
class ColdDispatch {
    std::vector<cold::View> views_;
    cold::GatePolicy gate_;
    bool quant_ = false;
public:
    void bind(const Model& model, int layer) {
        const auto& placement = model.placement();
        quant_ = placement.cold_format == ColdFormat::gguf_q;
        views_.clear();
        if (quant_) return;
        if (placement.cold_format == ColdFormat::w4) {
            gate_ = cold::gate_policy();
            return;
        }
        views_.resize(experts);
        const auto& owners = placement.owner.at(layer-1);
        for (int id = 0; id < experts; ++id) {
            if (owners[id] != host) continue;
            auto p = model.cold_panel(layer,id);
            views_[id] = cold::validate(p.data,p.bytes,layer,id);
        }
    }

    bool owns(int id) const { return !views_.empty() && views_[id].layer != 0; }

    void run(const Plan& plan, MoE m) const {
        if (plan.jobs.empty()) std::fill_n(m.out,plan.batch*dim,0.f);
        else if (quant_) cpu_moe_q(plan,m);
        else if (gate_.up_rows && !m.rounded) cold::gate_first(plan,m,gate_);
        else if (views_.empty()) cpu_moe(plan,m);
        else cold::moe(plan,views_.data(),m);
    }

    void grouped(const std::vector<Job>& jobs, int batch, MoE m,
                 const std::vector<int>& offsets, const uint16_t* mask) const {
        if (quant_) cpu_grouped_q(m,offsets,mask,batch);
        else if (views_.empty()) cpu_grouped(m,offsets,mask,batch);
        else cold::grouped(jobs,batch,views_.data(),m);
    }
};
} // namespace hy4::target
