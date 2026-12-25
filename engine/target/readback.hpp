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
        if (predictions || compact) {
            for (int j = 0; j < r.k; ++j) {
                int id = full ? host_best(logits.data()+j*vocab,vocab) : -1;
                if (compact) {
                    GreedyKey key;
                    std::memcpy(&key,result.data()+j*sizeof(key),sizeof(key));
                    int device = greedy_id(key,vocab);
                    if (full && id != device) throw std::runtime_error("device/host argmax mismatch");
                    id = device;
                }
                if (predictions) predictions->push_back(id);
            }
        }
        if (r.trace) r.trace("logits",logits.data(),logits.size()*sizeof(float));
        return logits;
    }
};
} // namespace hy4::target
