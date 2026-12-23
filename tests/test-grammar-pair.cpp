// SPDX-License-Identifier: AGPL-3.0-only
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/llama-grammar.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

int main(int argc, char ** argv) {
    assert(argc == 2);
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], params);
    assert(model);
    const auto * vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    assert(n > 1024);

    auto * g = llama_grammar_init_impl(vocab, "root ::= [a-z]+ | [0-9]*", "root", false, nullptr, 0, nullptr, 0);
    assert(g);
    for (int pending : { 0, 1 }) {
        g->partial_utf8 = { 3, pending };
        const auto stacks = g->stacks;
        std::vector<llama_token_data> row;
        for (int i = 0; i < 131075; ++i) {
            const llama_token id = i % 16384 == 0 ? 42 : (i * 7919) % n;
            row.push_back({ id, i % 7 == 0 ? -INFINITY : float(i), 0.25f });
        }
        auto expected = row;
        // Compare to the same matcher with rows below the parallel threshold.
        for (size_t i = 0; i < expected.size(); i += 16384) {
            const size_t count = std::min<size_t>(16384, expected.size() - i);
            llama_token_data_array part = { expected.data() + i, count, -1, false };
            llama_grammar_apply_impl(*g, &part);
        }
        llama_token_data_array full = { row.data(), row.size(), 7, true };
        llama_grammar_apply_impl(*g, &full);
        assert(full.data == row.data() && full.size == row.size() && full.selected == 7 && full.sorted);
        assert(g->stacks == stacks && g->partial_utf8.n_remain == pending);
        for (size_t i = 0; i < row.size(); ++i) {
            assert(row[i].id == expected[i].id && row[i].logit == expected[i].logit && row[i].p == expected[i].p);
        }
    }
    llama_grammar_free_impl(g);
    llama_model_free(model);
}
