#pragma once
#include "runtime.hpp"

namespace hy4::target {

// One persistent return slot: every append retires its last copy before
// publishing the capture. Full-logit callers (predictions == nullptr)
// include traces, regardless of the generation setting.
struct HeadReadback {
    GreedyMode mode;
    Buffer<GreedyKey> tiles{max_batch*greedy_tiles}, picks{2*max_batch};
    Pinned result{2*max_batch*sizeof(GreedyKey)};

    explicit HeadReadback(GreedyMode m) : mode(m) {}

    void sample(const Run& r, float* src, const SampleBatch& batch, void* scratch,
                vector<int>& predictions) const {
        // Preserve unmodified argmax evidence and check all rows, including
        // rows after a rejection. Both packets share a single DMA and wait.
        greedy_reduce_rows(src,tiles.p,picks.p,r.k,r.s);
        sample_rows(src,batch,scratch,tiles.p,picks.p+r.k,r.k,r.s);
        size_t bytes = 2*r.k*sizeof(GreedyKey);
        r.copy(result.data(),picks.p,bytes,hipMemcpyDeviceToHost,r.s);
        if (r.stats) r.stats->head_bytes += bytes;
        r.wait(r.s);
        GreedyKey keys[2*max_batch];
        std::memcpy(keys,result.data(),bytes);
        int draws[max_batch];
        for (int i = 0; i < r.k; ++i) {
            int argmax = greedy_id(keys[i],vocab);
            if (r.stats) r.stats->top1[i] = argmax;
            draws[i] = greedy_id(keys[r.k+i],vocab);
        }
        predictions.assign(draws,draws+r.k);
    }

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
