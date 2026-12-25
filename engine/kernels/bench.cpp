#include "bench.hpp"

int main(int argc, char** argv) try {
    using namespace bench;
    if (argc != 3) throw std::runtime_error("usage: bash run.sh cpu|0|1|dual moe|moe-a8 | 0|1 attention");
    string target = argv[1], suite = argv[2];
    Manifest slices;
    cpu = target == "cpu";
    if (cpu) {
        device = "avx2";
    } else if (target == "dual") {
        if (suite != "moe" && suite != "moe-a8") throw std::invalid_argument("dual is MoE only");
        device = "dual+avx2";
    } else {
        if (target != "0" && target != "1") throw std::runtime_error("bad device");
        int id = std::stoi(target);
        HIP(hipSetDevice(id));
        hipDeviceProp_t prop{};
        HIP(hipGetDeviceProperties(&prop, id));
        device = prop.gcnArchName;
        std::fprintf(stderr, "GPU %d %s wave%d\n", id, device.c_str(), prop.warpSize);
        HIP(hipStreamCreate(&stream));
    }
    if (suite == "moe" || suite == "moe-a8") moe(slices,suite=="moe-a8");
    else if (!cpu && suite == "attention") {
        ihc(slices);
        auto ids = indexer(slices);
        attention(slices, ids);
    } else throw std::runtime_error("bad suite");
    if (stream) HIP(hipStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
