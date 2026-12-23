// SPDX-License-Identifier: AGPL-3.0-only
// llama_sampler_chain_draw_raw_bsum (LLAMA_LOGITS_BSUM=1) must return the token llama_sampler_chain_draw_raw returns and use
// the RNG the same way, for block sums that carry device-like rounding (expf within 2^-16, FTZ, float sums), on Studio's
// vocabulary sizes, ties, -inf entries, and rows where most draws are too close to call. A mutation whose block sums are
// off by more than the bound it is given must be caught.

#include "llama.h"
#include "../src/llama-ext.h"
#include "../src/llama-logits-bsum.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static llama_sampler * make_chain(uint32_t seed, int32_t top_k) {
    llama_sampler * c = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(c, llama_sampler_init_top_k(top_k)); // top_k <= 0 is an empty stage
    llama_sampler_chain_add(c, llama_sampler_init_dist(seed));
    return c;
}

struct row_ud {
    const float * row;
    int n_part = 0;
    int n_row  = 0;
};

static bool part_cb(void * ud, int32_t j0, int32_t n, float * dst) {
    auto * r = (row_ud *) ud;
    r->n_part++;
    memcpy(dst, r->row + j0, n*sizeof(float));
    return true;
}

static const float * row_cb(void * ud) {
    auto * r = (row_ud *) ud;
    r->n_row++;
    return r->row;
}

// device-like block sums: expf with a relative error up to rel (bias: an extra error on the first half of the row), values
// below FLT_MIN flushed to zero, a float tree sum per block of 64
static void device_bsum(const std::vector<float> & x, float hi, double rel, double bias, std::mt19937 & g, std::vector<float> & out) {
    const int n = (int) x.size();
    std::uniform_real_distribution<double> ud(-rel, rel);
    const int nb = (n + 63)/64;
    out.assign(nb, 0.0f);
    for (int b = 0; b < nb; ++b) {
        float v[64];
        for (int j = 0; j < 64; ++j) {
            const int i = b*64 + j;
            if (i >= n) {
                v[j] = 0.0f; // the zero pad of the last block
                continue;
            }
            double e = std::exp((double) (x[i] - hi)) * (1.0 + ud(g) + (i < n/2 ? bias : 0.0));
            float f = (float) e;
            if (std::fabs(f) < 1.17549435e-38f) {
                f = 0.0f;
            }
            v[j] = f;
        }
        for (int w = 32; w >= 1; w /= 2) {
            for (int j = 0; j < w; ++j) {
                v[j] += v[j + w];
            }
        }
        out[b] = v[0];
    }
}

static float row_max(const std::vector<float> & x) {
    float hi = -INFINITY;
    for (float v : x) {
        hi = std::max(hi, v);
    }
    return hi;
}

enum row_kind { ROW_NORMAL, ROW_PEAKED, ROW_FLAT, ROW_TIES, ROW_NEGINF };

static void make_row(std::vector<float> & x, int n, row_kind kind, std::mt19937 & g) {
    x.resize(n);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> pick(0, n - 1);
    switch (kind) {
        case ROW_NORMAL: for (auto & v : x) v = 3.0f*nd(g); for (int k = 0; k < 40; ++k) x[pick(g)] += 14.0f; break;
        case ROW_PEAKED: for (auto & v : x) v = 2.0f*nd(g) - 20.0f; for (int k = 0; k < 6; ++k) x[pick(g)] = 8.0f + nd(g); break;
        case ROW_FLAT:   for (auto & v : x) v = 0.01f*nd(g); break;                                 // dense running sums: many close calls
        case ROW_TIES:   for (auto & v : x) v = (float) (int) (2.0f*nd(g)); break;                  // many equal logits
        case ROW_NEGINF: for (auto & v : x) v = 3.0f*nd(g); for (int k = 0; k < n/3; ++k) x[pick(g)] = -INFINITY; break;
    }
}

struct result {
    int draws = 0, mism = 0, fast = 0, slow = 0, declined = 0;
    double us_ref = 0.0, us_new = 0.0;
};

static result run(int n, row_kind kind, int rows, int draws_per_row, double dev_rel, double bias, double rel_err, uint32_t seed) {
    result res;
    llama_sampler * a = make_chain(seed, 0);
    llama_sampler * b = make_chain(seed, 0);
    std::mt19937 g(seed*7919u + (uint32_t) kind);
    std::vector<float> x, bsum;
    for (int r = 0; r < rows; ++r) {
        make_row(x, n, kind, g);
        const float hi = row_max(x);
        device_bsum(x, hi, dev_rel, bias, g, bsum);
        for (int d = 0; d < draws_per_row; ++d) {
            const auto t0 = std::chrono::steady_clock::now();
            const llama_token ta = llama_sampler_chain_draw_raw(a, x.data(), n);
            const auto t1 = std::chrono::steady_clock::now();
            row_ud ud = { x.data() };
            int32_t path = -1;
            const llama_token tb = llama_sampler_chain_draw_raw_bsum(b, n, hi, bsum.data(), (int32_t) bsum.size(), rel_err, part_cb, row_cb, &ud, &path);
            const auto t2 = std::chrono::steady_clock::now();
            res.us_ref += std::chrono::duration<double, std::micro>(t1 - t0).count();
            res.us_new += std::chrono::duration<double, std::micro>(t2 - t1).count();
            res.draws++;
            if (tb == LLAMA_TOKEN_NULL) {
                res.declined++;
                continue;
            }
            res.fast += path == 1;
            res.slow += path == 2;
            if (ta != tb) {
                res.mism++;
            }
        }
    }
    // the RNG streams must still agree: one more draw each on a fresh row
    make_row(x, n, ROW_NORMAL, g);
    if (llama_sampler_chain_draw_raw(a, x.data(), n) != llama_sampler_chain_draw_raw(b, x.data(), n)) {
        res.mism += 1000000;
    }
    llama_sampler_free(a);
    llama_sampler_free(b);
    return res;
}

int main() {
    int fails = 0;
    const int    sizes[] = { 200058, 129280, 248320 }; // Inkling-2 (not a multiple of 64), DeepSeek-V4, Qwen
    const char * kinds[] = { "normal", "peaked", "flat", "ties", "-inf" };

    for (int n : sizes) {
        for (int k = 0; k < 5; ++k) {
            const result r = run(n, (row_kind) k, 6, 60, 0x1p-16, 0.0, 0x1p-12, 1234u + n + k);
            printf("n=%6d %-6s draws=%4d same=%s from_bsum=%4d from_row=%4d declined=%d  host us/draw: row %.1f -> bsum %.1f\n",
                n, kinds[k], r.draws, r.mism == 0 ? "yes" : "NO", r.fast, r.slow, r.declined, r.us_ref/r.draws, r.us_new/r.draws);
            if (r.mism != 0 || r.declined != 0) {
                fails++;
            }
            if (k == ROW_NORMAL || k == ROW_PEAKED) {
                // most draws must be decided from the block sums, else there is no gain
                if (r.fast < r.draws*9/10) {
                    printf("  FAIL: too few draws from the block sums\n");
                    fails++;
                }
            }
        }
    }

    // the widest bound the API accepts: more draws read the row, the tokens stay the same
    {
        const result r = run(201088, ROW_NORMAL, 6, 60, 0x1p-16, 0.0, 0x1p-8, 99u);
        printf("rel_err 2^-8: same=%s from_bsum=%d from_row=%d\n", r.mism == 0 ? "yes" : "NO", r.fast, r.slow);
        fails += r.mism != 0;
    }

    // NaN / inf in the block sums: declines without touching the RNG; a chain that is not plain dist declines too
    {
        llama_sampler * a = make_chain(7u, 0);
        llama_sampler * b = make_chain(7u, 0);
        llama_sampler * c = make_chain(7u, 40);
        std::mt19937 g(5u);
        std::vector<float> x, bsum;
        make_row(x, 201088, ROW_NORMAL, g);
        device_bsum(x, row_max(x), 0x1p-16, 0.0, g, bsum);
        std::vector<float> bad = bsum;
        bad[17] = NAN;
        row_ud ud = { x.data() };
        int32_t path = -1;
        const bool d1 = llama_sampler_chain_draw_raw_bsum(b, 201088, row_max(x), bad.data(), (int32_t) bad.size(), 0x1p-12, part_cb, row_cb, &ud, &path) == LLAMA_TOKEN_NULL;
        bad[17] = INFINITY;
        const bool d2 = llama_sampler_chain_draw_raw_bsum(b, 201088, row_max(x), bad.data(), (int32_t) bad.size(), 0x1p-12, part_cb, row_cb, &ud, &path) == LLAMA_TOKEN_NULL;
        const bool d3 = llama_sampler_chain_draw_raw_bsum(c, 201088, row_max(x), bsum.data(), (int32_t) bsum.size(), 0x1p-12, part_cb, row_cb, &ud, &path) == LLAMA_TOKEN_NULL;
        const bool d4 = llama_sampler_chain_draw_raw_bsum(b, 201088 + 64, row_max(x), bsum.data(), (int32_t) bsum.size(), 0x1p-12, part_cb, row_cb, &ud, &path) == LLAMA_TOKEN_NULL;
        const bool same = llama_sampler_chain_draw_raw(a, x.data(), 201088) == llama_sampler_chain_draw_raw(b, x.data(), 201088);
        printf("declines: nan=%d inf=%d not-plain=%d wrong-nb=%d, rng untouched=%d\n", d1, d2, d3, d4, same);
        fails += !(d1 && d2 && d3 && d4 && same) || ud.n_part != 0 || ud.n_row != 0;
        llama_sampler_free(a);
        llama_sampler_free(b);
        llama_sampler_free(c);
    }

    // mutation: block sums off by 2^-7 on half the row while claiming 2^-12 must change some tokens (the test can fail)
    {
        const result r = run(201088, ROW_NORMAL, 4, 400, 0x1p-16, 0x1p-7, 0x1p-12, 4242u);
        printf("mutation (unsound bound): mismatches=%d of %d (must be > 0)\n", r.mism, r.draws);
        fails += r.mism == 0;
    }

    // per-request eligibility (v3): llama_sampler_chain_draw_raw_ok must agree with whether draw_raw draws for the chain, so
    // the server flags exactly the sequences whose draws can come from the block sums
    {
        std::mt19937 g(77u);
        std::vector<float> x;
        make_row(x, 201088, ROW_NORMAL, g);
        llama_sampler * plain = make_chain(1u, 0);
        llama_sampler * k20   = make_chain(1u, 20);
        llama_sampler * grd   = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(grd, llama_sampler_init_top_k(0));
        llama_sampler_chain_add(grd, llama_sampler_init_greedy());
        llama_sampler * tmp   = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(tmp, llama_sampler_init_temp(0.7f));
        llama_sampler_chain_add(tmp, llama_sampler_init_dist(1u));
        llama_sampler * bare  = llama_sampler_init_dist(1u); // not a chain
        llama_sampler * empty = llama_sampler_chain_init(llama_sampler_chain_default_params());
        struct { const char * name; llama_sampler * s; bool want; } cases[] = {
            { "plain dist", plain, true  }, { "top-k 20", k20, false }, { "greedy", grd, false },
            { "temp 0.7", tmp, false }, { "bare dist", bare, false }, { "empty chain", empty, false }, { "null", nullptr, false },
        };
        for (const auto & c : cases) {
            const bool ok    = llama_sampler_chain_draw_raw_ok(c.s);
            const bool draws = c.s != nullptr && llama_sampler_chain_draw_raw(c.s, x.data(), (int32_t) x.size()) != LLAMA_TOKEN_NULL;
            const bool good  = ok == c.want && ok == draws;
            printf("draw_raw_ok %-11s = %d (draw_raw draws %d)%s\n", c.name, ok, draws, good ? "" : "  <-- FAIL");
            fails += !good;
        }
        for (llama_sampler * s : { plain, k20, grd, tmp, bare, empty }) {
            llama_sampler_free(s);
        }
    }

    // per-ubatch gate: a graph computes the block sums only when an output row belongs to a flagged sequence
    {
        // 4 tokens: seq 0 (no output), seq 1 (output), seqs {2, 3} (output), seq 7 (output, outside want)
        llama_seq_id s0[] = { 0 }, s1[] = { 1 }, s23[] = { 2, 3 }, s7[] = { 7 };
        llama_seq_id * sid[] = { s0, s1, s23, s7 };
        int32_t nsid[] = { 1, 1, 2, 1 };
        int8_t  out[]  = { 0, 1, 1, 1 };
        llama_ubatch ub = {};
        ub.n_tokens = 4;
        ub.n_seq_id = nsid;
        ub.seq_id   = sid;
        ub.output   = out;
        auto want = [](std::initializer_list<int> on) {
            std::vector<uint8_t> w(4, 0);
            for (int s : on) {
                w[s] = 1;
            }
            return w;
        };
        struct { const char * name; std::vector<uint8_t> w; bool expect; } cases[] = {
            { "none flagged",          want({}),     false },
            { "only non-output seq 0", want({0}),    false },
            { "seq 1",                 want({1}),    true  },
            { "seq 3 (multi-seq row)", want({3}),    true  },
            { "empty want",            {},           false },
        };
        for (const auto & c : cases) {
            const bool got = llama_ubatch_output_seq_any(ub, c.w);
            printf("ubatch gate %-22s = %d%s\n", c.name, got, got == c.expect ? "" : "  <-- FAIL");
            fails += got != c.expect;
        }
        ub.output = nullptr;
        const bool no_out = llama_ubatch_output_seq_any(ub, want({1}));
        printf("ubatch gate %-22s = %d%s\n", "no output array", no_out, no_out ? "  <-- FAIL" : "");
        fails += no_out;
    }

    printf(fails ? "FAIL (%d)\n" : "OK\n", fails);
    return fails ? 1 : 0;
}
