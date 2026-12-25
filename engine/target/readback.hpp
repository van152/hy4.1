#pragma once
#include "runtime.hpp"

namespace hy4::target {

// One persistent return slot: every append retires its last copy before
// publishing the capture. Full-logit callers (predictions == nullptr)
// include traces and sampling, regardless of the generation setting.
struct HeadReadback {
    GreedyMode mode;
    Buffer<GreedyKey> tiles{max_batch*greedy_tiles}, picks{max_batch};
    Pinned result{max_batch*sizeof(GreedyKey)};

    explicit HeadReadback(GreedyMode m) : mode(m) {}

    vector<float> read(const Run& r, const float* src, vector<int>* predictions) const {
        const bool full = !predictions || r.trace || mode != GreedyMode::device;
        const bool compact = mode == GreedyMode::check || (predictions && mode == GreedyMode::device);
        vector<float> logits(full ? r.k*vocab : 0);
        if (compact) {
            greedy_reduce_rows(src,tiles.p,picks.p,r.k,r.s);
            r.copy(result.data(),picks.p,r.k*sizeof(GreedyKey),hipMemcpyDeviceToHost,r.s);
        }
        if (full) r.copy(logits.data(),src,logits.size()*sizeof(float),hipMemcpyDeviceToHost,r.s);
        if (r.stats)
            r.stats->head_bytes += logits.size()*sizeof(float)+(compact ? r.k*sizeof(GreedyKey) : 0);
        r.wait(r.s);
        // Validate *all* rows before exposing even a prefix, including
        // full-logit callers without statistics and rejected draft rows.
        StepStats checked;
        if (full) checked.classify(logits.data(),r.k);
        if (compact) {
            for (int j = 0; j < r.k; ++j) {
                GreedyKey key;
                std::memcpy(&key,result.data()+j*sizeof(key),sizeof(key));
                int device = greedy_id(key,vocab);
                if (full && checked.top1[j] != device)
                    throw std::runtime_error("device/host argmax mismatch");
                checked.top1[j] = device;
            }
        }
        if (r.stats) r.stats->top1 = checked.top1;
        if (predictions) predictions->assign(checked.top1.begin(),checked.top1.begin()+r.k);
        if (r.trace) r.trace("logits",logits.data(),logits.size()*sizeof(float));
        return logits;
    }
};
} // namespace hy4::target
