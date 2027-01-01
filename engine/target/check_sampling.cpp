#include "sampling.hpp"
#include "readback.hpp"
#include <cassert>
#include <iostream>
#include <random>
#include <set>

using namespace hy4::target;

static void check_device(int device) {
    HY4_HIP(hipSetDevice(device));
    Queue q(device);
    HeadReadback head(GreedyMode::device);
    constexpr int k = hy4::runtime::block;
    Floats input(k*vocab);
    Buffer<GreedyKey> scratch(2*k*vocab);
    std::vector<int> output(repeat_window,17);
    output.front() = 9;
    int ids[k] = {17,11,11,19,3,9,5,7};
    std::mt19937 rng(127);
    for (int trial = 0; trial < 8; ++trial) {
        Sampling s{.6f,.95f,1.08f,.3f,431};
        if (trial == 0) s.temperature = 0;
        if (trial == 1) s.top_p = 1;
        if (trial == 2) s.top_p = .00001f;
        if (trial == 3) s.presence = -.6f;
        if (trial == 4) s.temperature = 2;
        if (trial == 7) s = {1,1,1,0,42};
        int rows = trial == 5 ? 1 : k;
        SampleBatch batch(s,output,ids,rows);
        std::vector<float> data(rows*vocab,-10);
        if (trial != 4) for (float& x : data) x = std::uniform_real_distribution<float>(-9,0)(rng);
        if (trial != 4) for (int j = 0; j < rows; ++j) {
            float* row = &data[j*vocab];
            row[9] = 8.9f; row[17] = 9; row[11] = 9.1f; row[10] = 8.7f;
        }
        if (trial == 6) data.back() = NAN;
        if (trial == 7) for (int j = 0; j < rows; ++j)
            data[j*vocab+(j%3 == 0 ? 120002 : j%3 == 1 ? 120120 : 120124)] = 99;
        upload(input.p,data.data(),data.size()*sizeof(float));
        std::vector<int> picks;
        StepStats stats;
        Run run{0,rows,q.s,nullptr,{},&stats};
        try {
            head.sample(run,input.p,batch,scratch.p,picks);
            assert(trial != 6);
        } catch (const std::runtime_error&) {
            if (trial != 6) throw;
            assert(picks.empty());
            continue;
        }
        assert(int(picks.size()) == rows && stats.head_bytes == rows*2*sizeof(GreedyKey));
        auto history = output;
        for (int j = 0; j < rows; ++j) {
            if (j) history.push_back(ids[j]);
            float* row = &data[j*vocab];
            assert(stats.top1[j] == best(row));
            std::set<int> seen(history.end()-repeat_window,history.end());
            for (int id : seen) {
                float& x = row[id];
                x = (x > 0 ? x/s.repetition : x*s.repetition)-s.presence;
            }
            int expected = sample_first(row,s,s.draw(history.size()));
            if (picks[j] != expected)
                throw std::runtime_error("trial "+std::to_string(trial)+" row "+std::to_string(j)+
                                         ": "+std::to_string(picks[j])+" != "+std::to_string(expected));
        }
    }
    std::cout << "device " << device << ": sampled rows match CPU, nonfinite rejected\n";
}

int main() {
    check_device(0);
    check_device(1);
}
