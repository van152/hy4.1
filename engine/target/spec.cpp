#include "spec.hpp"
#include "runtime.hpp"

namespace hy4::target {

Generation generate(Target& target, const vector<int>& prompt, int count,
                    runtime::DFly* draft, const Options& options) {
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(0));
    if (!draft) return drive(target,prompt,count,{},options);
    Queue queue(0);
    return drive(target,prompt,count,[&](int anchor, const runtime::TargetPrefix& p, double* us) {
        return draft->propose(anchor,p,queue.s,us);
    },options);
}

} // namespace hy4::target
