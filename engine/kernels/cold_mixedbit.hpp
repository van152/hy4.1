#pragma once

#include "moe.hpp"
#include <cstddef>

namespace hy4::cold {

constexpr size_t example_bytes = 2379008;
constexpr size_t max_bytes = 3655936; // all W4 (rows saved by switching cover padding)
constexpr int groups = dim / 128;

// Borrowed, validated little-endian streams. Keep the panel immutable and alive.
struct Bank {
    int rows;
    const uint8_t *ids, *codes, *scales, *zeros;
};
struct View {
    int layer, expert;
    Bank banks[6]; // GU2, GU3, GU4, D2, D3, D4
};
View validate(const uint8_t* panel, size_t bytes, int layer, int expert);

// One 128-element group, no lookahead. For tests and the FP32 oracle only.
void dequant(int bits, const uint8_t* codes, uint16_t scale, int zero, float* out);
void expand(const View& view, bool down, float* out); // checkpoint row order

// Pass ONLY a CPU Plan (peer slots = -1). No uncompressed weights used; views
// are indexed by local CPU slot. Scratch and QDQ convention as in cpu_moe.
void moe(const Plan& plan, const View* views, MoE p);

// Opt-in approximate W4 decode: HY4_GATE_KEEP=up_percent,down_groups
// (1..100,1..12). E.g. 35,6 keeps the six highest-energy Gate blocks,
// then about 45 Up rows per retained 128. Masks are shared across a
// grouped job, so the result can depend on speculative width. Even
// 100,12 uses Q8 activations; unset or 0 restores the original CPU path.
struct GatePolicy {
    int up_rows = 0, down_groups = 0;
};
GatePolicy gate_policy();
void gate_first(const Plan& plan, MoE p, GatePolicy policy);

GatePolicy prefill_policy();
void gate_grouped(MoE p, const std::vector<int>& offsets, const uint16_t* mask,
                  int batch, GatePolicy policy);

// Bulk prefill jobs are already grouped into <=8-row tiles. Route indices
// remain relative to the entire chunk, with holes for both GPU owners.
void grouped(const std::vector<Job>& jobs, int batch, const View* views, MoE p);

// Bind once per layer, indexed by logical checkpoint ID. owners are the
// frozen placement (-1 RAM, 0/1 GPU). Never accept even a W4 wrapper for
// a GPU expert; their original ExpertView remains authoritative.
struct Panel {
    const uint8_t* data = nullptr;
    size_t bytes = 0;
};
class Layer {
    std::array<int,experts> slots_;
    std::vector<View> views_;
public:
    Layer(int layer, const std::array<int,experts>& owners,
          const std::array<Panel,experts>& panels);
    void run(int batch, const int* ids, MoE p) const;
};

// Offline only (cold_mixedbit.pack.cc). Never fit on the screening prompt.
// Example forces the R2 size fixture, not a recommended deployment policy.
enum class Mode { Identity, W3, Example, Calibrated };
struct Fit {
    Mode mode = Mode::Identity;
    // Optional d[g,i] in original gate/up/down order, 3*dim*dim doubles.
    const double* importance = nullptr;
    double price = 0; // proxy squared error per byte saved
};
struct Result {
    std::vector<uint8_t> bytes;
    std::array<int, 6> counts{};
    std::array<double, 2> proxy{}; // paired gate/up, down
};
Result pack(const Expert& raw, int layer, int expert, Fit fit = {});

} // namespace hy4::cold
