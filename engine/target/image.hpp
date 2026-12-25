#pragma once
#include "../runtime/cache.hpp"
#include <algorithm>
#include <cmath>
#include <istream>
#include <stdexcept>
#include <vector>

namespace hy4::target {

// Mirrors vision.image.Plan.merged. The final column is an image newline.
// The trusted pipe sends only this compact geometry, not arbitrary positions.
struct Image {
    static constexpr int pad = 120120;
    int start = 0, height = 0, width = 0;
    std::vector<float> features;
    int end() const { return start+height*width; }
    int delta() const { return std::max(height,width)-height*width; }
    bool contains(int row) const { return start <= row && row < end(); }

    int position(int row, int pair) const {
        if (row < start) return row;
        if (row >= end()) return row+delta();
        int axis = pair < 30 ? pair%3 : 0;
        return start+(axis == 1 ? (row-start)/width : axis == 2 ? (row-start)%width : 0);
    }

    void read(std::istream& in, const std::vector<int>& ids) {
        if (start < 1 || start >= int(ids.size()) || height < 1 || height > 4096 ||
            width < 2 || width > 4097 || height*(width-1) > 4096 || end() >= int(ids.size()) ||
            ids[start-1] != 120118 || ids[end()] != 120119 ||
            std::count(ids.begin(),ids.end(),120118) != 1 ||
            std::count(ids.begin(),ids.end(),120119) != 1)
            throw std::invalid_argument("image grid or boundaries");
        for (int i = 0; i < int(ids.size()); ++i)
            if ((ids[i] == pad) != contains(i)) throw std::invalid_argument("image span");
        features.resize(size_t(height)*width*runtime::width);
        if (!in.read(reinterpret_cast<char*>(features.data()),features.size()*sizeof(float)) ||
            !std::all_of(features.begin(),features.end(),[](float x) { return std::isfinite(x); }))
            throw std::invalid_argument("invalid FP32 image payload");
    }
};

} // namespace hy4::target
