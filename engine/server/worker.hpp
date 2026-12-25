#pragma once
#include "../target/decode.hpp"
#include <istream>
#include <ostream>
#include <sstream>

namespace hy4::server {

// Private lock-step protocol over pipes. Each response is at most one
// completed prefill/verify block ahead. No model or socket reader thread.
template<class Backend, class Generate>
void serve(Backend& target, int capacity, Generate generate, std::istream& in, std::ostream& out) {
    std::vector<int> tip;
    std::string line;
    out << "ready " << capacity << std::endl;
    while (std::getline(in,line)) {
        std::istringstream req(line);
        int count, reuse, id;
        if (!(req >> count >> reuse) || count < 1 || count >= capacity ||
            (reuse != 0 && reuse != 1)) throw std::invalid_argument("worker request");
        std::vector<int> prompt;
        while (req >> id) {
            if (unsigned(id) >= runtime::vocab || id == runtime::pad || id == 120120 ||
                id == 120124 || int(prompt.size()) >= capacity-count)
                throw std::invalid_argument("worker token or capacity");
            prompt.push_back(id);
        }
        if (!req.eof() || prompt.empty()) throw std::invalid_argument("worker prompt");
        // Recompute the last prompt row even
        // on an exact hit: logits and selections live only for one append.
        size_t keep = 0;
        if (reuse)
            while (keep < tip.size() && keep+1 < prompt.size() && tip[keep] == prompt[keep])
                ++keep;
        if (!target.reusable(int(keep))) keep = 0; // older SWA rows have been evicted
        target.rewind(int(keep));
        tip.clear();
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
        out << "done " << tip.size() << std::endl;
    }
}

} // namespace hy4::server
