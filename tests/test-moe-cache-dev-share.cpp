// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

// LLAMA_MOE_CPU_MISS on a device lookup (ggml_internal_moe_cache_lookup_cpu): the CPU share that llama_moe_cache passes
// (llama_moe_cache_dev_share_q) must keep admitting experts once the cache is full. The device op is replayed by a serial host model of
// moe_cache_assign in ggml-cuda/moe-cache.cu (hits, first-use misses, the share rule on state [6] / [7], CLOCK victims, insert): with a
// share of 1 the kernel's n_copy is 0 for every lookup after the cache fills, so a change of the routed experts is never admitted.

#include "../src/llama-moe-cache-share.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

// serial model of moe_cache_assign for one layer (il = 0): the warp's CLOCK sweep visits the same slots in the same order
struct dev_cache {
    int n_expert, n_slots;
    int32_t hand = 0, epoch = 0, filled = 0, carry = 0; // state [0], [1], [6], [7]
    std::vector<int32_t> key_of, ref, pin, row;
    int64_t admitted = 0, hits = 0, misses = 0, on_cpu = 0;

    dev_cache(int n_expert, int n_slots) : n_expert(n_expert), n_slots(n_slots),
        key_of(n_slots, -1), ref(n_slots, 0), pin(n_slots, 0), row(n_expert, -1) {}

    // ids: the selected experts of a ubatch; cpu_q: the op's CPU share in 1/65536
    void lookup(const std::vector<int32_t> & ids, int cpu_q) {
        epoch++;
        std::vector<int32_t> slots(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t s = row[ids[i]];
            slots[i] = s;
            if (s >= 0) {
                ref[s] = 1;
                if (pin[s] != epoch) {
                    hits++;
                }
                pin[s] = epoch;
            }
        }
        std::vector<int32_t> miss_e;
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t e = ids[i];
            if (slots[i] < 0 && row[e] == -1) {
                row[e] = -2;
                miss_e.push_back(e);
            }
        }
        int n_miss = (int) miss_e.size();
        misses += n_miss;
        if (cpu_q >= 0 && filled >= n_slots) {
            const uint32_t acc = (uint32_t) carry + (uint32_t) (65536 - cpu_q)*(uint32_t) n_miss;
            const int n_copy = std::min(n_miss, (int) (acc >> 16));
            carry = (int32_t) (acc & 0xffff);
            for (int j = n_copy; j < n_miss; ++j) {
                row[miss_e[j]] = -1;
            }
            on_cpu += n_miss - n_copy;
            n_miss = n_copy;
        }
        std::vector<int32_t> victim;
        while ((int) victim.size() < n_miss) {
            const int s = hand;
            hand = hand + 1 < n_slots ? hand + 1 : 0;
            if (pin[s] == epoch) {
                continue;
            }
            if (ref[s] != 0) {
                ref[s] = 0;
                continue;
            }
            victim.push_back(s);
            pin[s] = epoch;
        }
        int n_new = 0;
        for (int j = 0; j < n_miss; ++j) {
            const int32_t s = victim[j], e = miss_e[j];
            if (key_of[s] >= 0) {
                row[key_of[s]] = -1;
            } else {
                n_new++;
            }
            key_of[s] = e;
            ref[s]    = 1;
            row[e]    = s;
        }
        if (filled >= n_slots) {
            admitted += n_miss;
        }
        filled = std::min(n_slots, filled + n_new);
    }
};

// a decode stream (1 to 3 tokens per ubatch, as with MTP n_max 2) whose experts follow a skewed distribution over a permutation that
// changes once (a new topic): n_tok tokens of topic A, then n_tok of topic B. Returns the hit rate of the last quarter of topic B.
static double run(int cpu_q, int64_t & admitted_b, double & hit_a) {
    const int n_expert = 128, n_used = 8, n_slots = 48;
    const int n_tok = 2000;
    dev_cache c(n_expert, n_slots);
    std::mt19937 rng(1234);
    std::vector<double> w(n_expert);
    for (int i = 0; i < n_expert; ++i) {
        w[i] = 1.0/(1.0 + i);
    }
    std::discrete_distribution<int> rank(w.begin(), w.end());
    std::vector<int32_t> perm_a(n_expert), perm_b(n_expert);
    for (int i = 0; i < n_expert; ++i) {
        perm_a[i] = perm_b[i] = i;
    }
    std::shuffle(perm_a.begin(), perm_a.end(), rng);
    std::shuffle(perm_b.begin(), perm_b.end(), rng);
    double hit_b = 0.0;
    for (int phase = 0; phase < 2; ++phase) {
        const std::vector<int32_t> & perm = phase == 0 ? perm_a : perm_b;
        const int64_t adm0 = c.admitted;
        int64_t h0 = 0, m0 = 0;
        for (int t = 0; t < n_tok; ) {
            const int n = 1 + (int) (rng() % 3);
            std::vector<int32_t> ids;
            for (int k = 0; k < n; ++k) {
                std::vector<int32_t> sel;
                while ((int) sel.size() < n_used) {
                    const int32_t e = perm[rank(rng)];
                    if (std::find(sel.begin(), sel.end(), e) == sel.end()) {
                        sel.push_back(e);
                    }
                }
                ids.insert(ids.end(), sel.begin(), sel.end());
            }
            if (t == 3*n_tok/4) {
                h0 = c.hits;
                m0 = c.misses;
            }
            c.lookup(ids, cpu_q);
            t += n;
        }
        const double hr = (double) (c.hits - h0)/(double) (c.hits - h0 + c.misses - m0);
        if (phase == 0) {
            hit_a = hr;
        } else {
            hit_b = hr;
            admitted_b = c.admitted - adm0;
        }
    }
    return hit_b;
}

int main() {
    // LLAMA_MOE_CPU_MISS=1 sets a CPU share of 1 (cpu_share_q 65536) with a promotion: the share of the device lookup
    const uint32_t q = llama_moe_cache_dev_share_q(65536, true, 4.0f, getenv("LLAMA_MOE_CPU_MISS_DEV_SHARE"));
    int64_t adm_cpu = 0, adm_copy = 0;
    double hit_a_cpu = 0.0, hit_a_copy = 0.0;
    const double hit_cpu  = run((int) q, adm_cpu, hit_a_cpu);
    const double hit_copy = run(-1, adm_copy, hit_a_copy); // reference: every miss copied (the switch off)
    printf("device lookup, CPU share %.2f: topic A hit rate %.3f, topic B: %lld experts admitted, hit rate %.3f\n",
        q/65536.0, hit_a_cpu, (long long) adm_cpu, hit_cpu);
    printf("reference, every miss copied:  topic A hit rate %.3f, topic B: %lld experts admitted, hit rate %.3f\n",
        hit_a_copy, (long long) adm_copy, hit_copy);
    if (adm_cpu == 0) {
        fprintf(stderr, "FAIL: the cache froze: no expert admitted after it filled (topic B hit rate %.3f, %.3f when every miss is copied)\n",
            hit_cpu, hit_copy);
        return 1;
    }
    // the new topic's experts must take over the cache: its hit rate within 0.1 of the copy-every-miss reference
    CHECK(hit_cpu >= hit_copy - 0.1);

    // the share rule itself
    CHECK(llama_moe_cache_dev_share_q(65536, true, 4.0f, nullptr) == 49152);  // LLAMA_MOE_CPU_MISS (Studio: PROMOTE=4), default 0.75
    CHECK(llama_moe_cache_dev_share_q(65536, true, 1.5f, "")      == 49152);
    CHECK(llama_moe_cache_dev_share_q(65536, true, 4.0f, "1")     == 65536);  // the old share
    CHECK(llama_moe_cache_dev_share_q(65536, true, 4.0f, "0.5")   == 32768);
    CHECK(llama_moe_cache_dev_share_q(65536, true, 4.0f, "7")     == 65536);
    CHECK(llama_moe_cache_dev_share_q(65536, true, 4.0f, "-1")    == 0);
    CHECK(llama_moe_cache_dev_share_q(65536, true, 4.0f, "nan")   == 49152);
    CHECK(llama_moe_cache_dev_share_q(32768, false, 4.0f, "0.1")  == 32768);  // an explicit --moe-cache-cpu-share is kept
    CHECK(llama_moe_cache_dev_share_q(65536, true, 0.0f, "0.1")   == 65536);  // no promotion: the share is kept
    CHECK(llama_moe_cache_dev_share_q(70000, false, 0.0f, nullptr) == 65536);

    printf("OK\n");
    return 0;
}
