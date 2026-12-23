// SPDX-License-Identifier: AGPL-3.0-only
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/llama-grammar.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

// A full ordered row against the small, unindexed matcher. Keep the same
// grammar state and include every id, special token and byte fallback.
int main(int argc, char ** argv) {
    assert(argc == 2);
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], params);
    assert(model);
    const auto * vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    assert(n >= 65536);
    for (const char * rule : {
            R"(root ::= ("foo" | "food" | "fall" | "") [0-9]?)",
            R"(root ::= [ \t]{0,4} ("true" | "false" | "\u00e9"))",
            R"(root ::= "a" .+ | "b" <[42]>)",
            R"(root ::= [^"\\\x00-\x1f]* "\"" <[42]>)",
            R"(root ::= [^"\\\x00-\x1f]{0,3})",
            R"(root ::= [^!]+)",
            R"(root ::= <[42]> | [0-9]+)",
            R"(root ::= [a-zA-Z0-9]+)",
            R"(root ::= "")" }) {
        auto * g = llama_grammar_init_impl(vocab, rule, "root", false, nullptr, 0, nullptr, 0);
        assert(g);
        for (int mode = 0; mode < 3; ++mode) {
            g->partial_utf8 = mode == 2 ? llama_partial_utf8{3, 1} : llama_partial_utf8{};
            const auto before = g->stacks;
            std::vector<llama_token_data> a;
            for (int i = 0; i < n; ++i) {
                a.push_back({i, i % 37 ? float(i) : -INFINITY, 0.25f});
            }
            if (mode == 1) {
                std::swap(a.front(), a.back());
                a[2].id = a[3].id;
            }
            auto b = a;
            llama_token_data_array row = {a.data(), a.size(), 7, true};
            llama_grammar_apply_impl(*g, &row);
            assert(g->stacks == before && row.data == a.data() && row.size == a.size() && row.selected == 7 && row.sorted);
            for (size_t i = 0; i < b.size(); i += 509) {
                llama_token_data_array part = {b.data() + i, std::min<size_t>(509, b.size() - i), -1, false};
                llama_grammar_apply_impl(*g, &part);
            }
            for (int i = 0; i < n; ++i) {
                assert(a[i].id == b[i].id && a[i].logit == b[i].logit && a[i].p == 0.25f);
            }
        }
        llama_grammar_free_impl(g);
    }
    llama_model_free(model);
}
