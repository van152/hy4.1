#include "weights.hpp"

#include <algorithm>
#include <cstdlib>

namespace hy4::runtime {

Weights::Weights(const Catalog& c, const Model* m) : catalog_(c), resident_(m) {
    HY4_HIP(hipGetDevice(&device_));
    if (device_ < 0 || device_ > 1 || (m && device_ != tail_device(m->placement().topology)))
        throw std::invalid_argument("weight device");
}

Weights::~Weights() {
    for (auto& pair : owned_) (void)hipFree(pair.second);
}

const void* Weights::get(const std::string& name, DType dtype, std::vector<size_t> shape) {
    const auto& t = catalog_.at(name);
    if (t.kind != Kind::hot || t.dtype != dtype || t.shape != shape)
        throw std::invalid_argument("unexpected tensor: " + name);
    if (resident_) {
        const auto v = resident_->view(name);
        if (v.device != device_ || v.bytes != t.bytes) throw std::logic_error("nonlocal " + name);
        return v.data;
    }
    auto& dst = owned_[name];
    if (dst) return dst;
    constexpr size_t chunk = 8*MiB;
    const size_t capacity = std::min(chunk, (t.bytes+page-1)/page*page) + page;
    std::unique_ptr<void, decltype(&std::free)> buf(std::aligned_alloc(page,capacity),std::free);
    if (!buf) throw std::bad_alloc();
    DeviceBuffer<std::byte> tmp(t.bytes);
    for (size_t i = 0; i < t.bytes; i += chunk) {
        auto n = std::min(chunk,t.bytes-i);
        const auto* p = t.file->read(t.offset+i,n,buf.get(),capacity);
        HY4_HIP(hipMemcpy(tmp.ptr+i,p,n,hipMemcpyHostToDevice));
    }
    dst = tmp.ptr;
    tmp.ptr = nullptr;
    bytes_ += t.bytes;
    return dst;
}

}  // namespace hy4::runtime
