// SPDX-License-Identifier: AGPL-3.0-only
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/llama-grammar.h"

#include <cassert>
#include <cmath>

int main(int argc, char ** argv) {
    assert(argc == 2);
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], params);
    assert(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    assert(n > 4096);

    for (const char * rule : { "root ::= [a-z]+ | [0-9]+", "root ::= [^0-9]*", "root ::= [^a-zA-Z]+", "root ::= <[42]> | \"x\"", "root ::= .+" }) {
        auto * grammar = llama_grammar_init_impl(vocab, rule, "root", false, nullptr, 0, nullptr, 0);
        assert(grammar);
        for (int pending : { 0, 1 }) {
            grammar->partial_utf8 = { 3, pending };
            std::vector<llama_token_data> row;
            for (int i = 0; i < 4096; ++i) {
                row.push_back({ i == 0 ? 42 : (i * 7919) % n, float(i), 0.25f });
            }
            auto ref = row;
            llama_token_data_array full = { row.data(), row.size(), -1, false };
            llama_grammar_apply_impl(*grammar, &full);
            // Tiny rows always use the original matcher.
            for (size_t i = 0; i < ref.size(); i += 64) {
                llama_token_data_array part = { ref.data() + i, 64, -1, false };
                llama_grammar_apply_impl(*grammar, &part);
            }
            for (size_t i = 0; i < row.size(); ++i) {
                assert(row[i].id == ref[i].id && row[i].logit == ref[i].logit && row[i].p == ref[i].p);
            }
        }
        llama_grammar_free_impl(grammar);
    }
    llama_model_free(model);
}
