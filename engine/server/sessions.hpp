#pragma once
#include "../target/decode.hpp"
#include "../runtime/prefix_tree.hpp"
#include <istream>
#include <ostream>
#include <sstream>

namespace hy4::server {

// Private protocol v2. A slot is not reusable until "done". One step mask
// describes all ready slots, never two consecutive tokens of one sequence.
namespace detail {
struct Request {
    std::vector<int> prompt;
    int limit = 0, generated = 0, anchor = -1;
    runtime::PrefixTree::Turn turn;

    bool active() const { return !prompt.empty(); }
    bool done() const { return generated == limit || anchor == target::eos; }

    template<class Backend>
    void start(Backend& t, runtime::PrefixTree& tree, int capacity, int slot,
               std::istream& cmd, std::ostream& out) {
        std::string domain;
        if (active() || !(cmd >> limit >> domain) || limit <= 0 || limit >= capacity ||
            domain.size() > 265) throw std::invalid_argument("worker start");
        while (cmd >> std::ws && !cmd.eof()) {
            int id;
            if (!(cmd >> id) || unsigned(id) >= runtime::vocab || id == runtime::pad ||
                id == 120120 || id == 120124 || int(prompt.size()) >= capacity-limit)
                throw std::invalid_argument("worker token or capacity");
            prompt.push_back(id);
        }
        if (prompt.empty()) throw std::invalid_argument("empty prompt");
        t.select(slot);
        turn = t.restore(tree,domain == "-" ? "" : domain,prompt);
        out << "begin " << slot << ' ' << turn.hit() << std::endl;
    }

    void block(int slot, const int* ids, int n, std::ostream& out) {
        if (n) {
            generated += n;
            anchor = ids[n-1];
        }
        out << "block " << slot;
        for (int i = 0; i < n; ++i) out << ' ' << ids[i];
        out << std::endl;
    }

    template<class Backend>
    void finish(Backend& t, runtime::PrefixTree& tree, int slot, int commit, std::ostream& out) {
        if (!active() || (commit != 0 && commit != 1) || (commit && !done()))
            throw std::invalid_argument("premature worker commit");
        t.select(slot);
        if (commit) {
            if (t.length() != int(prompt.size())+generated-1)
                throw std::logic_error("worker lagged anchor");
            tree.stage(turn,t.prefix_view(),t.tokens());
            tree.publish(std::move(turn),t.tokens());
        } else t.rewind(0);
        *this = Request{};
        out << "done " << slot << ' ' << t.length() << std::endl;
    }
};

inline void exact(std::istream& cmd) {
    if (!(cmd >> std::ws).eof()) throw std::invalid_argument("extra worker data");
}
} // namespace detail

template<class Backend, class Generate>
void serve_serial(Backend& t, runtime::PrefixTree& tree, int capacity, Generate generate,
                  std::istream& in, std::ostream& out) {
    out << "ready " << capacity << std::endl;
    std::string line;
    while (std::getline(in,line)) {
        std::istringstream cmd(line);
        std::string op;
        int slot;
        if (!(cmd >> op >> slot) || op != "start" || slot != 0)
            throw std::invalid_argument("serial worker start");
        detail::Request req;
        req.start(t,tree,capacity,0,cmd,out);
        if (!std::getline(in,line)) return;
        if (line == "step 1") {
            target::Options opt;
            opt.progress = [&](const int* ids, int n) {
                // With linear KV, defer all writes until the final HTTP ACK.
                // A long ring must be captured before the next tile wraps it.
                if (capacity > 4096) tree.stage(req.turn,t.prefix_view(),t.tokens());
                req.block(0,ids,n,out);
                if (!std::getline(in,line) || line == "end 0 0") return false;
                if (line != (req.done() ? "end 0 1" : "step 1"))
                    throw std::invalid_argument("serial worker acknowledgement");
                return true;
            };
            auto result = generate(req.prompt,req.limit,opt);
            if (!in) return;
            req.finish(t,tree,0,!result.cancelled,out);
        } else if (line == "end 0 0") req.finish(t,tree,0,0,out);
        else throw std::invalid_argument("serial worker command");
    }
}

template<class Backend>
void serve_pair(Backend& t, runtime::PrefixTree& tree, int capacity,
                std::istream& in, std::ostream& out) {
    if (capacity > 4096 || t.chunk_size()) throw std::invalid_argument("paired worker geometry");
    std::array<detail::Request,2> req;
    std::string line;
    out << "ready " << capacity << std::endl;
    while (std::getline(in,line)) {
        std::istringstream cmd(line);
        std::string op;
        int arg;
        if (!(cmd >> op >> arg)) throw std::invalid_argument("worker command");
        if (op == "start") {
            req.at(arg).start(t,tree,capacity,arg,cmd,out);
        } else if (op == "end") {
            int commit;
            if (!(cmd >> commit)) throw std::invalid_argument("worker end");
            detail::exact(cmd);
            req.at(arg).finish(t,tree,arg,commit,out);
        } else if (op == "step" && arg > 0 && arg <= 3) {
            detail::exact(cmd);
            for (int i : {0,1}) if (arg & (1<<i))
                if (!req[i].active() || req[i].done())
                    throw std::invalid_argument("inactive worker slot");
            if (arg == 3 && req[0].generated && req[1].generated) {
                auto predictions = t.append_pair({req[0].anchor,req[1].anchor});
                for (int i : {0,1}) req[i].block(i,&predictions[i],1,out);
                continue;
            }
            // At most one prefill tile per ready request; no waiting to fill
            // the batch. A peer can proceed while another awaits an SSE ACK.
            for (int i : {0,1}) if (arg & (1<<i)) {
                auto& r = req[i];
                t.select(i);
                std::vector<int> tokens;
                if (r.generated) tokens.push_back(r.anchor);
                else {
                    auto begin = r.prompt.begin()+t.length();
                    tokens.assign(begin,begin+std::min(max_batch,int(r.prompt.end()-begin)));
                }
                target::StepStats stats;
                auto y = t.append(tokens,nullptr,{},&stats);
                if (t.length() < int(r.prompt.size())) r.block(i,nullptr,0,out);
                else {
                    int next = target::best(y.data()+y.size()-runtime::vocab);
                    r.block(i,&next,1,out);
                }
            }
        } else throw std::invalid_argument("invalid worker command");
    }
}
} // namespace hy4::server
