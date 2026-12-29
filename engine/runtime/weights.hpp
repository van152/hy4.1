#pragma once

#include "cache.hpp"
#include "../core/hip_util.hpp"

namespace hy4::runtime {

// Keep the binding device current. Resident DFly: target tail; standalone: GPU0 or GPU1.
// Bind L1 views in production or load only the requested subset standalone.
// Catalog, optional Model, then Weights must outlive their consumers.
class Weights {
public:
    explicit Weights(const Catalog&, const Model* resident = nullptr);
    ~Weights();
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;
    const void* get(const std::string&, DType, std::vector<size_t> shape);
    const BF* bf(const std::string& name, size_t n) {
        return static_cast<const BF*>(get(name, DType::BF16, {n}));
    }
    int device() const { return device_; }
    const Placement* placement() const { return resident_ ? &resident_->placement() : nullptr; }
    size_t bytes() const { return bytes_; }

private:
    const Catalog& catalog_;
    const Model* resident_;
    std::map<std::string, void*> owned_;
    int device_;
    size_t bytes_ = 0;
};

template<class T>
struct DeviceBuffer {
    T* ptr = nullptr;
    explicit DeviceBuffer(size_t n) { HY4_HIP(hipMalloc(reinterpret_cast<void**>(&ptr), n*sizeof(T))); }
    ~DeviceBuffer() { if (ptr) (void)hipFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

}  // namespace hy4::runtime
