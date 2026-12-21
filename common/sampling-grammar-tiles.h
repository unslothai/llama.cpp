// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

// Host logits only. Keep the maxima of disjoint ranges through the optimistic draw.
// On a grammar rejection we can open more ranges without scanning the whole row again.
struct common_grammar_tiles {
    struct tile { float hi; int base; };
    std::vector<tile> tiles;
    std::vector<llama_token_data> probe;
    const float * row = nullptr;
    int n = 0;
    int k = 0;
    int prefix = 0;
    static constexpr int width = 256;

    static bool enabled() {
        static const bool on = [] {
            const char * s = std::getenv("LLAMA_GRAMMAR_TILES");
            return s && std::strcmp(s, "1") == 0;
        }();
        return on;
    }

    // Only pointwise, non-increasing stages before top-k. These probes do not
    // accept a token or consume RNG. Inspect the actual built-in chain.
    bool eligible(const common_params_sampling & p, llama_sampler * chain) {
        if (p.backend_sampling || p.mirostat || p.top_k < 1 || p.top_k > 128 ||
                !(p.penalty_repeat >= 1 && std::isfinite(p.penalty_repeat)) ||
                !(p.penalty_freq >= 0 && std::isfinite(p.penalty_freq)) ||
                !(p.penalty_present >= 0 && std::isfinite(p.penalty_present))) {
            return false;
        }
        for (const auto & b : p.logit_bias) {
            if (b.bias != -INFINITY) {
                return false;
            }
        }
        k = p.top_k;
        for (prefix = 0; prefix < llama_sampler_chain_n(chain); ++prefix) {
            const char * name = llama_sampler_name(llama_sampler_chain_get(chain, prefix));
            if (std::strcmp(name, "top-k") == 0) {
                return true;
            }
            if (std::strcmp(name, "?penalties") && std::strcmp(name, "?dry") &&
                    std::strcmp(name, "?top-n-sigma") && std::strcmp(name, "logit-bias") &&
                    std::strcmp(name, "penalties")) {
                return false;
            }
        }
        return false;
    }

    bool init(const float * logits, int size) {
        if (!logits || size < 65536) {
            return false;
        }
        row = logits;
        n = size;
        tiles.reserve((n - 1)/width + 1);
        for (int i = 0; i < n; ) {
            const int len = std::min(n - i, int(width));
            float m[8] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY };
            int bad = 0;
            int j = 0;
            for (; j + 8 <= len; j += 8) {
                for (int a = 0; a < 8; ++a) {
                    const float x = row[i + j + a];
                    bad |= !(x < INFINITY);
                    m[a] = std::max(m[a], x);
                }
            }
            float hi = *std::max_element(m, m + 8);
            for (; j < len; ++j) {
                bad |= !(row[i + j] < INFINITY);
                hi = std::max(hi, row[i + j]);
            }
            if (bad) {
                return false;
            }
            tiles.push_back({ hi, i });
            i += len;
        }
        return true;
    }

    // Score all ids above a raw floor. An omitted id cannot beat that floor
    // after masking or penalties. A tie in the winning order needs the original
    // partial_sort over the full row, including a tie across the kth position.
    bool select(llama_sampler * chain, llama_sampler * grammar,
                std::vector<llama_token_data> & cur, llama_token_data_array & cur_p) {
        // Open extra tiles for a retry, where some of the high scores
        // are known to be illegal. Both limits only affect the hit rate.
        const int rank = std::min(int(tiles.size()) - 1, grammar ? 4*k + 32 : k + 16);
        std::nth_element(tiles.begin(), tiles.begin() + rank, tiles.end(),
                [](const tile & a, const tile & b) { return a.hi > b.hi; });
        const float floor = tiles[rank].hi;
        probe.clear();
        probe.reserve(2*rank);
        for (int t = 0; t < rank; ++t) {
            const int base = tiles[t].base;
            const int end = base + std::min(n - base, int(width));
            for (int i = base; i < end; ++i) {
                if (row[i] > floor) {
                    if (probe.size() == 1023) {
                        return false;
                    }
                    probe.push_back({ i, row[i], 0.0f });
                }
            }
        }
        const int count = int(probe.size());
        if (count < k) {
            return false;
        }
        llama_token_data_array tmp = { probe.data(), probe.size(), -1, false };
        llama_sampler_apply(grammar, &tmp);
        for (int i = 0; i < prefix; ++i) {
            llama_sampler_apply(llama_sampler_chain_get(chain, i), &tmp);
        }
        std::partial_sort(probe.begin(), probe.begin() + std::min(count, k + 1), probe.end(),
                [](const llama_token_data & a, const llama_token_data & b) { return a.logit > b.logit; });
        if (!(probe[k - 1].logit > floor)) {
            return false;
        }
        for (int i = 1; i <= k && i < count; ++i) {
            if (!(probe[i - 1].logit > probe[i].logit)) {
                return false;
            }
        }
        // Supply the original scores. The normal chain applies its prefix once
        // to these ids and produces exactly the same ordered array after top-k.
        if (cur.size() < size_t(k)) {
            cur.resize(k);
        }
        for (int i = 0; i < k; ++i) {
            const llama_token id = probe[i].id;
            cur[i] = { id, row[id], 0.0f };
        }
        cur_p = { cur.data(), size_t(k), -1, false };
        return true;
    }
};
