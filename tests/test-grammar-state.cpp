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
    assert(n > 1024);
    const char * rule = "root ::= (<[42]> <[43]> <[44]> <[45]> <[46]>)+";
    auto * smpl = llama_sampler_init_grammar(vocab, rule, "root");
    auto * ref = llama_grammar_init_impl(vocab, rule, "root", false, nullptr, 0, nullptr, 0);
    assert(smpl && ref);

    for (int step = 0; step < 8; ++step) {
        if (step == 6) {
            auto * clone = llama_sampler_clone(smpl);
            llama_sampler_free(smpl);
            smpl = clone;
        } else if (step == 7) {
            llama_sampler_reset(smpl);
            llama_grammar_free_impl(ref);
            ref = llama_grammar_init_impl(vocab, rule, "root", false, nullptr, 0, nullptr, 0);
        }
        const int token = 42 + (step == 7 ? 0 : step % 5);
        for (int pass = 0; pass < 3; ++pass) {
            std::vector<llama_token_data> row(n);
            for (int i = 0; i < n; ++i) {
                row[i] = { i, pass == 0 && i == token ? -INFINITY : float(i + pass), 0.25f };
            }
            if (pass == 2) {
                std::swap(row[0], row[token]);
            }
            auto check = row;
            llama_token_data_array a = { row.data(), row.size(), -1, false };
            llama_token_data_array b = { check.data(), check.size(), -1, false };
            llama_sampler_apply(smpl, &a);
            llama_grammar_apply_impl(*ref, &b);
            for (int i = 0; i < n; ++i) {
                assert(row[i].id == check[i].id && row[i].logit == check[i].logit && row[i].p == check[i].p);
            }
            assert(pass != 1 || row[token].logit == float(token + pass));
        }
        llama_sampler_accept(smpl, token);
        llama_grammar_accept_impl(*ref, token);
    }
    llama_grammar_free_impl(ref);
    llama_sampler_free(smpl);
    llama_model_free(model);
}
