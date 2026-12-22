// SPDX-License-Identifier: AGPL-3.0-only
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/llama-grammar.h"

#include <cassert>
#include <cmath>
#include <vector>

// Run once with the default (filter on) and once with LLAMA_GRAMMAR_PIECE_FILTER=0.
int main(int argc, char ** argv) {
    assert(argc == 2);
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], params);
    assert(model);
    const auto * vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    assert(n > 4096);

    for (const char * rule : {
            R"(root ::= [0-9A-F]* | "XYZ")", R"(root ::= [^!]+)", R"(root ::= [^a-z]*)",
            R"(root ::= [^!]{1,2} "x")", R"(root ::= [^\u00e9]*)", R"(root ::= [A-\u03a9]+)",
            R"(root ::= [0-9]+ | "\u00e9")", R"(root ::= [^!]* "x" <[42]>)",
            R"(root ::= <[42]> | [0-9]*)", R"(root ::= .+)", R"(root ::= "")",
            R"(root ::= [^"\\\x00-\x1f]* "\"")" }) {
        auto * g = llama_grammar_init_impl(vocab, rule, "root", false, nullptr, 0, nullptr, 0);
        assert(g);
        for (int pending : { 0, 1, 2, 3 }) {
            g->partial_utf8 = { 3, pending };
            const auto before = g->stacks;
            std::vector<llama_token_data> row;
            for (int i = 0; i < 17409; ++i) {
                llama_token id = i < 1024 ? i : (i * 7919) % n;
                if (i == 1024 && llama_vocab_eos(vocab) >= 0) {
                    id = llama_vocab_eos(vocab);
                }
                if (i == 1025) {
                    id = 42;
                }
                row.push_back({ id, i % 7 == 0 ? -INFINITY : float(i), 0.125f });
            }
            auto ref = row;
            llama_token_data_array full = { row.data(), row.size(), 42, true };
            llama_grammar_apply_impl(*g, &full);
            // Singletons never use any large-row filter.
            for (auto & candidate : ref) {
                llama_token_data_array one = { &candidate, 1, -1, false };
                llama_grammar_apply_impl(*g, &one);
            }
            assert(g->stacks == before && g->partial_utf8.n_remain == pending);
            assert(full.data == row.data() && full.size == row.size() && full.selected == 42 && full.sorted);
            for (size_t i = 0; i < row.size(); ++i) {
                assert(row[i].id == ref[i].id && row[i].p == ref[i].p && row[i].logit == ref[i].logit);
            }
        }
        llama_grammar_free_impl(g);
    }
    llama_model_free(model);
}
