#include "spec.hpp"
#include "runtime.hpp"
#include <string_view>

// As in core/safetensors.cpp, oak has the Jansson runtime but not its headers.
#if __has_include(<jansson.h>)
#include <jansson.h>
#else
extern "C" {
struct json_t;
struct json_error_t;
json_t* json_load_file(const char*, size_t, json_error_t*);
void json_delete(json_t*);
json_t* json_object_get(const json_t*, const char*);
void* json_object_iter(json_t*);
void* json_object_iter_next(json_t*, void*);
const char* json_object_iter_key(void*);
json_t* json_object_iter_value(void*);
int json_unpack(json_t*, const char*, ...);
}
#endif

namespace hy4::target {

using runtime::Piece;

// Hy4 ByteLevel: Ġ marks a leading space. Only lower-case word starts
// and whole Han pieces can be relaxed, never ASCII digits or syntax.
static Piece word_class(std::string_view s) {
    bool space = s.substr(0,2) == u8"Ġ";
    if (space) s.remove_prefix(2);
    if (s.empty()) return Piece::other;
    if (space && s.find_first_not_of("abcdefghijklmnopqrstuvwxyz") == s.npos)
        return Piece::word;
    if (s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_") == s.npos)
        return space ? Piece::name : s.front() == '_' ? Piece::snake : Piece::attached;

    // Each Han character is three bytes, each re-encoded as a two-byte
    // glyph. Reverse the continuation-byte mapping for U+4E00..U+9FFF.
    if (space || s.size()%6) return Piece::other;
    for (; !s.empty(); s.remove_prefix(6)) {
        int lead = static_cast<unsigned char>(s[1]);
        if (static_cast<unsigned char>(s[0]) != 0xc3 || lead < 0xa4 || lead > 0xa9)
            return Piece::other;
        for (int j : {2,4}) {
            int glyph = (s[j]&31)*64+(s[j+1]&63);
            int b = glyph == 323 ? 173 : glyph >= 290 && glyph <= 322 ? glyph-162 :
                    glyph >= 161 && glyph <= 191 ? glyph : 0;
            if (!b || (lead == 0xa4 && j == 2 && b < 184)) return Piece::other;
        }
    }
    return Piece::han;
}

std::vector<Piece> word_classes(const std::string& model) {
    std::vector<Piece> words(runtime::vocab);
    std::unique_ptr<json_t,decltype(&json_delete)> doc(
        json_load_file((model+"/tokenizer.json").c_str(),0,nullptr),json_delete);
    auto* tokenizer = doc ? json_object_get(doc.get(),"model") : nullptr;
    auto* vocab = tokenizer ? json_object_get(tokenizer,"vocab") : nullptr;
    if (!vocab) throw std::runtime_error("missing tokenizer vocabulary for relaxed acceptance");
    for (auto it = json_object_iter(vocab); it; it = json_object_iter_next(vocab,it)) {
        int id;
        if (!json_unpack(json_object_iter_value(it),"i",&id) && runtime::SuffixIndex::text(id))
            words[id] = word_class(json_object_iter_key(it));
    }
    return words;
}

Generation generate(Target& target, const vector<int>& prompt, int count,
                    runtime::DFly* draft, const Options& options) {
    DeviceGuard guard;
    HY4_HIP(hipSetDevice(target.tail()));
    if (!draft) return drive(target,prompt,count,{},options);
    Queue queue(target.tail());
    return drive(target,prompt,count,[&](int anchor, const runtime::TargetPrefix& p, double* us) {
        return draft->propose(anchor,p,queue.s,us,options.policy.draft_mode,options.draft_path);
    },options);
}

} // namespace hy4::target
