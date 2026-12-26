#include "spec.hpp"
#include "runtime.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>

namespace hy4::target {

namespace {
// Keep diagnostic rows separate from the CLI protocol and outside decode
// timing. Only audit runs on every serial anchor (including the final one).
void shadow(const Generation& g, const vector<runtime::Frontier>& rows) {
    if (rows.size() != g.rounds.size()) throw std::logic_error("incomplete LC audit");
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& f = rows[i];
        auto emit = [&](int parent, const runtime::Shortlist& s, int label) {
            std::fprintf(stderr,
                R"({"pos":%d,"anchor":%d,"parent":%d,"ids":[%d,%d,%d,%d],)"
                R"("logp":[%.9g,%.9g,%.9g,%.9g],"gap":%.9g,"entropy":%.9g,)"
                R"("w_conf":%.9g,"label":%d})" "\n",
                g.rounds[i].position,g.tokens[i],parent,
                s.ids[0],s.ids[1],s.ids[2],s.ids[3],
                s.logp[0],s.logp[1],s.logp[2],s.logp[3],s.logp[0]-s.logp[1],
                s.entropy,s.confidence,label);
        };
        emit(-1,f.root,g.tokens[i+1]);
        for (int j = 0; j < 4; ++j) {
            int id = f.root.ids[j];
            // A wrong parent has no serial label, even if the child ID
            // happens to coincide with the next serial output.
            emit(id,f.children[j],id == g.tokens[i+1] && i+2 < g.tokens.size() ? g.tokens[i+2] : -1);
        }
    }
}
} // namespace

Generation generate(Target& target, const vector<int>& prompt, int count,
                    runtime::DFly* draft, const Options& options) {
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(target.tail()));
    if (!draft) return drive(target,prompt,count,{},options);
    Queue queue(target.tail());
    auto opt = options;
    if (const char* span = std::getenv("HY4_SPAN")) {
        if (string(span) == "1") opt.prompt_span = true;
        else if (string(span) != "0") throw std::invalid_argument("HY4_SPAN: 0 | 1");
    }
    // Optional one-byte-per-text-ID class table, prepared offline with
    // the model tokenizer. It can influence proposals, never acceptance.
    string tags;
    if (const char* file = std::getenv("HY4_SPAN_LEXICON"); file && opt.prompt_span) {
        std::ifstream input(file,std::ios::binary);
        tags.resize(runtime::SuffixIndex::text_ids);
        if (!input.read(tags.data(),tags.size()) || input.peek() != EOF ||
            tags.find_first_not_of(".DHT(R") != string::npos)
            throw std::invalid_argument("invalid HY4_SPAN_LEXICON");
        opt.span_tags = tags;
    }
    vector<runtime::Frontier> rows;
    auto result = drive(target,prompt,count,[&](int anchor, const runtime::TargetPrefix& p, double* us) {
        auto d = draft->propose(anchor,p,queue.s,us);
        if (options.audit && us && d.beam == 4) rows.push_back(d.frontier);
        return d;
    },opt);
    if (opt.prompt_span && opt.trace_appends)
        for (const auto& r : result.rounds) {
            auto x = r.injection;
            if (x.count)
                std::fprintf(stderr,
                    R"({"pos":%d,"copy_row":%d,"count":%d,"order":%d,"name_tokens":%d,"accepted":%d})" "\n",
                    r.position,x.first,x.count,x.order,x.name_tokens,std::max(0,r.committed-x.first));
        }
    if (!rows.empty()) shadow(result,rows);
    return result;
}

} // namespace hy4::target
