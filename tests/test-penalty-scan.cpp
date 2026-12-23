// SPDX-License-Identifier: AGPL-3.0-only
// Standalone CPU test. Link with llama-common and llama.
#include "sampling-penalty.h"
#include <random>
#include <cstdio>

int main() {
    constexpr int n = 248323;
    std::mt19937 rng(42);
    std::vector<float> raw(n);
    std::vector<llama_token_data> full(n), fast(n);
    common_params_sampling p;
    p.penalty_present = 1.5f;
    p.penalty_repeat = 1.1f;
    p.penalty_freq = 0.125f;
    p.penalty_last_n = 64;
    for (bool with_bias : {true, false})
    for (int k : {1, 20, 128}) {
        // with_bias: user or model suppressions put a logit-bias sampler first; without, the chain starts at penalties
        p.logit_bias.clear();
        if (with_bias) {
            p.logit_bias = {{7, -INFINITY}};
        }
        p.top_k = k;
        auto * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        if (with_bias) {
            llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(n, 1, p.logit_bias.data()));
        }
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(n, 64, 1.1f, 0.125f, 1.5f));
        llama_sampler_chain_add(chain, llama_sampler_init_dry(nullptr, 0, 1.75f, 2, 64, nullptr, 0));
        llama_sampler_chain_add(chain, llama_sampler_init_top_n_sigma(-1));
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(k));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(123));
        for (int i = 0; i < 64; ++i) {
            llama_sampler_accept(chain, i % 13);
        }
        auto * ref = llama_sampler_clone(chain);
        for (int r = 0; r < 12; ++r) {
            for (int i = 0; i < n; ++i) {
                raw[i] = float(i - n/2) / n;
            }
            std::shuffle(raw.begin(), raw.end(), rng);
            raw[7] = 50;
            raw[2] = 2;
            raw[12] = 4;
            raw[n - 1] = 3;
            raw[999] = -INFINITY;
            for (int i = 0; i < n; ++i) {
                full[i] = {i, raw[i], 0.0f};
            }
            if (!common_penalty_scan(p, chain, raw.data(), n, fast.data())) {
                return 1;
            }
            llama_token_data_array a = {full.data(), n, -1, false};
            llama_token_data_array b = {fast.data(), size_t(k), -1, false};
            llama_sampler_apply(ref, &a);
            llama_sampler_apply(chain, &b);
            if (a.size != b.size || a.selected != b.selected || a.sorted != b.sorted ||
                std::memcmp(a.data, b.data, a.size * sizeof(llama_token_data))) {
                return 2;
            }
            llama_sampler_accept(ref, a.data[a.selected].id);
            llama_sampler_accept(chain, b.data[b.selected].id);
        }
        for (float x : {NAN, INFINITY, 100.0f}) {
            raw[942] = raw[943] = x;
            if (common_penalty_scan(p, chain, raw.data(), n, fast.data())) {
                return 3;
            }
        }
        llama_sampler_free(ref);
        llama_sampler_free(chain);
    }
    std::puts("penalty scan OK");
}
