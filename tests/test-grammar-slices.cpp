// SPDX-License-Identifier: AGPL-3.0-only
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/llama-grammar.h"

#include <cassert>

int main(int argc, char ** argv) {
    assert(argc == 2);
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], params);
    assert(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    assert(n > 32768);
    for (const char * rule : { "root ::= [^0-9]* | [0-9]+", "root ::= <[42]> | \"x\"", "root ::= .+" }) {
        auto * grammar = llama_grammar_init_impl(vocab, rule, "root", false, nullptr, 0, nullptr, 0);
        assert(grammar);
        std::vector<llama_token_data> row;
        for (int i = 0; i < 32771; ++i) {
            row.push_back({ i % 16384 == 0 ? 42 : (i * 7919) % n, float(i), 0.25f });
        }
        auto ref = row;
        llama_token_data_array full = { row.data(), row.size(), 7, true };
        llama_grammar_apply_impl(*grammar, &full);
        assert(full.data == row.data() && full.size == row.size() && full.selected == 7 && full.sorted);
        // Different boundaries and a short tail, all below the slicing threshold.
        for (size_t i = 0; i < ref.size(); i += 5000) {
            const size_t size = ref.size() - i < 5000 ? ref.size() - i : 5000;
            llama_token_data_array part = { ref.data() + i, size, -1, false };
            llama_grammar_apply_impl(*grammar, &part);
        }
        for (size_t i = 0; i < row.size(); ++i) {
            assert(row[i].id == ref[i].id && row[i].logit == ref[i].logit && row[i].p == ref[i].p);
        }
        llama_grammar_free_impl(grammar);
    }
    llama_model_free(model);
}
