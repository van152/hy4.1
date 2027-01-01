#pragma once
#include "../target/decode.hpp"
#include "../target/image.hpp"
#include "../core/expert_morph.hpp"
#include <istream>
#include <ostream>
#include <sstream>

namespace hy4::server {

using Reference = std::function<std::vector<int>(const std::vector<int>&,int)>;

// Private lock-step protocol over pipes. Each response is at most one
// completed prefill/verify block ahead. No model or socket reader thread.
template<class Backend, class Generate>
void serve(Backend& target, int capacity, Generate generate, std::istream& in, std::ostream& out,
           std::function<MorphResult(const std::string&)> morph = {}, bool vision = true,
           Reference reference = {}, bool prefix = false) {
    uint64_t epoch = 0;
    std::string line;
    out << "ready " << capacity << std::endl;
    while (std::getline(in,line)) {
        std::istringstream req(line);
        // Only the top-level loop can take this command, never a block ACK.
        // An owner change can alter FP32 merge order: retire KV even if a
        // recoverable copy fault later rolls the profile back.
        if (line.rfind("profile ",0) == 0) {
            std::string command, name, expected;
            req >> command >> name >> expected;
            if (!morph || !req || !(req >> std::ws).eof() || expected != std::to_string(epoch))
                throw std::invalid_argument("bad profile request or stale epoch");
            profile_index(name);
            target.rewind(0);
            MorphResult result;
            try {
                result = morph(name);
            } catch (const ProfileFatal&) {
                throw;
            } catch (const std::exception&) {
                out << "profile-error " << name << ' ' << epoch << std::endl;
                continue;
            }
            // Never turn a post-commit protocol or output failure into rollback.
            if (result.epoch != epoch+1) throw ProfileFatal();
            epoch = result.epoch;
            out << "profile " << name << ' ' << epoch << ' '
                << result.swaps[0] << ' ' << result.swaps[1] << std::endl;
            continue;
        }
        // After parsing, the codec can commit full re-tokenized history
        // tiles. Never substitute a decoded row for a bulk prefill row.
        if (prefix && line.rfind("cache ",0) == 0) {
            int start, id;
            req.ignore(6);
            if (!(req >> start) || start != target.length())
                throw std::invalid_argument("stale cache offset");
            std::vector<int> ids;
            while (req >> id) ids.push_back(id);
            if (!req.eof() || int(ids.size()) != target.chunk_size())
                throw std::invalid_argument("invalid cache tile");
            target.prefill(ids,false);
            out << "cached " << target.length() << std::endl;
            continue;
        }
        int count = 0, reuse = 0, id;
        target::Options options;
        if (line.rfind("sample ",0) == 0) {
            auto& s = options.sampling;
            req.ignore(7);
            if (reference || !(req >> s.temperature >> s.top_p >> s.repetition >> s.presence
                                   >> s.seed >> options.think_limit)
                    || !s.valid() || options.think_limit < 0)
                throw std::invalid_argument("bad worker sampling request");
            req >> std::ws;
        }
        target::Image image;
        bool visual = req.peek() == 'i';
        if (visual) {
            std::string command;
            if (!vision || reference || !(req >> command) || command != "image")
                throw std::invalid_argument("invalid image request");
            req >> image.start >> image.height >> image.width >> count;
        } else req >> count >> reuse;
        if (!req || count < 1 || count >= capacity || options.think_limit >= count ||
            (reuse != 0 && reuse != 1)) throw std::invalid_argument("worker request");
        std::vector<int> prompt;
        while (req >> id) {
            if (unsigned(id) >= runtime::vocab || id == runtime::pad || (!visual && id == target::Image::pad) ||
                id == 120124 || int(prompt.size()) >= capacity-count)
                throw std::invalid_argument("worker token or capacity");
            prompt.push_back(id);
        }
        if (!req.eof() || prompt.empty()) throw std::invalid_argument("worker prompt");
        if (visual) image.read(in,prompt);
        // Recompute the last prompt row even
        // on an exact hit: logits and selections live only for one append.
        int keep = reuse && !reference ? target.matched_prefix(prompt) : 0;
        target.rewind(keep);
        if (visual) target.set_image(std::move(image));
        out << "begin " << keep << std::endl;
        // Diagnostic only: same weights, KV format and owners. Never feed
        // the serial labels to the draft, the verifier or the width policy.
        std::vector<int> expected;
        size_t published = 0;
        if (reference) {
            expected = reference(prompt,count);
            target.rewind(0);
        }
        options.retain_prompt = prefix;
        options.progress = [&](const int* ids, int n) {
            if (reference && n) {
                if (published+n > expected.size() ||
                    !std::equal(ids,ids+n,expected.begin()+published))
                    throw std::runtime_error("worker speculative greedy mismatch");
                published += n;
            }
            out << "block";
            for (int i = 0; i < n; ++i) out << ' ' << ids[i];
            out << std::endl;
            if (!std::getline(in,line) || line == "cancel") return false;
            if (line != "go") throw std::invalid_argument("worker acknowledgement");
            return true;
        };
        auto result = generate(prompt,count,options);
        if (reference && !result.cancelled && published != expected.size())
            throw std::runtime_error("worker speculative length mismatch");
        if (visual) target.rewind(0);
        else if (prefix) {
            // A partial final tile, speculation and undelivered output
            // must never become part of the canonical history.
            int chunk = target.chunk_size();
            int end = std::min(int(prompt.size())-1,target.length());
            target.rewind(end-end%chunk);
        } else if (!result.cancelled && target.length() != int(prompt.size()+result.tokens.size()-1))
            throw std::logic_error("stale worker tip");
        out << "done " << target.length() << std::endl;
    }
}

} // namespace hy4::server
