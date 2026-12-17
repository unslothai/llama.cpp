// SPDX-License-Identifier: AGPL-3.0-only
#include "../common/sampling-grammar-tiles.h"
#include <limits>
#include <numeric>
#include <random>

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    GGML_ASSERT(model);
    const auto * vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    auto * grammar = llama_sampler_init_grammar(vocab, "root ::= [^x]+\n", "root");
    GGML_ASSERT(grammar);
    std::mt19937 rng(7);
    std::vector<float> row(n);
    std::iota(row.begin(), row.end(), -float(n/2));
    std::shuffle(row.begin(), row.end(), rng);

    for (int k : { 1, 20, 64, 128 }) {
        common_params_sampling p;
        p.top_k = k;
        p.penalty_present = 1.5f;
        auto * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(n, 64, 1, 0, p.penalty_present));
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(k));
        int best = int(std::max_element(row.begin(), row.end()) - row.begin());
        llama_sampler_accept(chain, best);
        common_grammar_tiles tiles;
        GGML_ASSERT(tiles.eligible(p, chain) && tiles.init(row.data(), n));
        for (bool mask : { false, true }) {
            std::vector<llama_token_data> full(n), small;
            for (int i = 0; i < n; ++i) {
                full[i] = { i, row[i], 0.0f };
            }
            llama_token_data_array a = { full.data(), full.size(), -1, false };
            llama_token_data_array b = {};
            auto * g = mask ? grammar : nullptr;
            GGML_ASSERT(tiles.select(chain, g, small, b));
            for (auto * v : { &a, &b }) {
                llama_sampler_apply(g, v);
                llama_sampler_apply(chain, v);
            }
            GGML_ASSERT(a.size == b.size && a.sorted == b.sorted && a.selected == b.selected);
            GGML_ASSERT(!std::memcmp(a.data, b.data, a.size*sizeof(llama_token_data)));
        }
        if (k == 20) {
            auto tied = row;
            std::fill(tied.begin(), tied.end(), -INFINITY);
            for (int i = 0; i <= k; ++i) {
                tied[i] = float(k - i);
            }
            tied[k] = tied[k - 1]; // ambiguous kth score
            llama_sampler_reset(chain);
            common_grammar_tiles edge;
            std::vector<llama_token_data> scratch;
            llama_token_data_array arr = {};
            GGML_ASSERT(edge.eligible(p, chain) && edge.init(tied.data(), n));
            GGML_ASSERT(!edge.select(chain, nullptr, scratch, arr));
            auto * narrow = llama_sampler_init_grammar(vocab, "root ::= \"x\"\n", "root");
            GGML_ASSERT(narrow && !tiles.select(chain, narrow, scratch, arr));
            llama_sampler_free(narrow);
        }
        p.penalty_present = -1;
        GGML_ASSERT(!tiles.eligible(p, chain));
        llama_sampler_free(chain);
    }
    common_grammar_tiles bad;
    row[n - 2] = std::numeric_limits<float>::quiet_NaN();
    GGML_ASSERT(!bad.init(row.data(), n - 1));
    llama_sampler_free(grammar);
    llama_model_free(model);
}
