#pragma once

#include <hip/hip_runtime_api.h>
#include <stdexcept>
#include <string>

namespace hy4 {

inline void hip_check(hipError_t status, const char* call) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string(call) + ": " + hipGetErrorString(status));
}
#define HY4_HIP(call) ::hy4::hip_check((call), #call)

struct DeviceGuard {
    int previous;
    DeviceGuard() { HY4_HIP(hipGetDevice(&previous)); }
    ~DeviceGuard() { (void)hipSetDevice(previous); }
};

struct GpuInfo {
    std::string name, pci;
    size_t total, used, hip_free;
};
GpuInfo gpu_info(int device);

}  // namespace hy4
