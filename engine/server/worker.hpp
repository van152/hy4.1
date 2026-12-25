#pragma once
#include "../target/decode.hpp"
#include "../vision/span.hpp"
#include <istream>
#include <ostream>
#include <sstream>

namespace hy4::server {

// Mode 2: limit 2 patch_h patch_w expanded_ids... LF, then exactly
// h*w*768 little-endian FP32 values (no delimiter or client-supplied path).
using Progress = std::function<bool()>;
using Attach = std::function<bool(vision::Span,const float*,const Progress&)>;

// Private lock-step protocol over pipes. Each response is at most one
// completed prefill/verify block ahead. No model or socket reader thread.
template<class Backend, class Generate>
void serve(Backend& target, int capacity, Generate generate, std::istream& in, std::ostream& out,
           const Attach& attach = {}) {
    std::vector<int> tip;
    std::string line;
    out << "ready " << capacity << std::endl;
    while (std::getline(in,line)) {
        std::istringstream req(line);
        int count, mode, id;
        if (!(req >> count >> mode) || count < 1 || count >= capacity ||
            mode < 0 || mode > 2) throw std::invalid_argument("worker request");
        bool image = mode == 2;
        vision::Grid grid{};
        if (image && (!attach || !(req >> grid.h >> grid.w) || !grid.valid()))
            throw std::invalid_argument("worker image");
        std::vector<int> prompt;
        while (req >> id) {
            if (unsigned(id) >= runtime::vocab || id == runtime::pad || (!image && id == vision::pad_id) ||
                id == 120124 || int(prompt.size()) >= capacity-count)
                throw std::invalid_argument("worker token or capacity");
            prompt.push_back(id);
        }
        if (!req.eof() || prompt.empty()) throw std::invalid_argument("worker prompt");
        // Linear L7 stores all rows. Recompute the last prompt row even
        // on an exact hit: logits and selections live only for one append.
        size_t keep = 0;
        if (mode == 1)
            while (keep < tip.size() && keep+1 < prompt.size() && tip[keep] == prompt[keep])
                ++keep;
        target.rewind(int(keep));
        tip.clear();
        if (image) {
            auto span = vision::Span::parse(grid,prompt);
            std::vector<float> patches(grid.n()*vision::patch);
            if (!in.read(reinterpret_cast<char*>(patches.data()),patches.size()*sizeof(float)))
                throw std::invalid_argument("short image payload");
            bool cancelled = false;
            auto checkpoint = [&] {
                out << "vision" << std::endl;
                if (!std::getline(in,line) || line == "cancel") {
                    cancelled = true;
                    return false;
                }
                if (line != "go") throw std::invalid_argument("vision acknowledgement");
                return true;
            };
            if (!attach(span,patches.data(),checkpoint)) {
                out << (cancelled ? "done 0" : "unavailable") << std::endl;
                continue;
            }
        }
        out << "begin " << keep << std::endl;
        target::Options options;
        options.progress = [&](const int* ids, int n) {
            out << "block";
            for (int i = 0; i < n; ++i) out << ' ' << ids[i];
            out << std::endl;
            if (!std::getline(in,line) || line == "cancel") return false;
            if (line != "go") throw std::invalid_argument("worker acknowledgement");
            return true;
        };
        auto result = generate(prompt,count,options);
        if (!result.cancelled) {
            tip = std::move(prompt);
            tip.insert(tip.end(),result.tokens.begin(),result.tokens.end()-1);
        }
        if (int(tip.size()) != target.length()) throw std::logic_error("stale worker tip");
        size_t length = tip.size();
        if (image) {
            // PAD IDs alone are never a valid identity for a future turn.
            target.rewind(0);
            tip.clear();
        }
        out << "done " << length << std::endl;
    }
}

} // namespace hy4::server
