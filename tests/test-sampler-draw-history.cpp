// SPDX-License-Identifier: AGPL-3.0-only
//
// Speculative decoding with rejection sampling may emit another token than the one the target's sampler chain has drawn. That is
// right only for samplers whose state does not depend on their own draw. This test measures that for every sampler:
//
//   two equal samplers draw from two different rows, then both accept the token that the first one drew. If the next rows come out
//   different, the sampler has remembered its own draw. Several pairs of rows, because some samplers see no difference between two of
//   them: Mirostat 1 keeps one candidate of a row in which all are equally likely, as of a row in which one is certain.
//
// The result must be the same as common_sampler_draw_has_history(), which the verifier and llama-server use. A new sampler type is
// picked up by itself. The second check: a copy continues exactly like the original (a checkpoint restore copies the sampler).

#include "common.h"
#include "llama.h"
#include "reasoning-budget.h"
#include "sampling.h"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

static const int         N_CAND  = 256;
static const llama_token ID_0    = 1000;     // ordinary words in the vocabulary of the test
static const llama_token ID_PEAK = ID_0 + 7;
static const int         N_SEEDS = 4;

typedef std::function<float(int)> row_fn;

static float row_peak  (int i) { return i == ID_PEAK - ID_0 ? 40.0f : 0.0f; }
static float row_flat  (int)   { return 0.0f; }
static float row_slope (int i) { return -0.15f*i; }
static float row_gentle(int i) { return -0.02f*i; }

struct smpl_ptr {
    llama_sampler * s = nullptr;
    explicit smpl_ptr(llama_sampler * s) : s(s) {}
    smpl_ptr(const smpl_ptr &) = delete;
    smpl_ptr & operator=(const smpl_ptr &) = delete;
    ~smpl_ptr() { llama_sampler_free(s); }
};

struct drawn {
    std::vector<llama_token_data> data;
    int64_t selected = -1;

    bool operator==(const drawn & o) const {
        if (selected != o.selected || data.size() != o.data.size()) {
            return false;
        }
        for (size_t i = 0; i < data.size(); ++i) {
            if (data[i].id != o.data[i].id || std::memcmp(&data[i].logit, &o.data[i].logit, sizeof(float)) != 0 ||
                    std::memcmp(&data[i].p, &o.data[i].p, sizeof(float)) != 0) {
                return false;
            }
        }
        return true;
    }
};

static drawn draw(llama_sampler * s, const row_fn & row) {
    std::vector<llama_token_data> cand(N_CAND);
    for (int i = 0; i < N_CAND; ++i) {
        cand[i] = { ID_0 + i, row(i), 0.0f };
    }
    llama_token_data_array cur_p = { cand.data(), cand.size(), -1, false };
    llama_sampler_apply(s, &cur_p);
    drawn r;
    r.data.assign(cur_p.data, cur_p.data + cur_p.size);
    r.selected = cur_p.selected;
    return r;
}

typedef std::function<llama_sampler * (uint32_t seed)> make_fn;

static void warm_up(llama_sampler * s) {
    for (const int i : { 7, 8, 9, 7, 8, 9, 7, 8 }) {
        draw(s, row_slope);
        llama_sampler_accept(s, ID_0 + i);
    }
}

static bool remembers_its_draw(const make_fn & make) {
    const row_fn pairs[][2] = { { row_peak, row_flat }, { row_slope, row_gentle }, { row_gentle, row_peak } };
    for (int seed = 1; seed <= N_SEEDS; ++seed) {
        for (const auto & rows : pairs) {
            smpl_ptr a(make(seed)), b(make(seed));
            warm_up(a.s);
            warm_up(b.s);
            const drawn x = draw(a.s, rows[0]);
            draw(b.s, rows[1]);
            llama_token id = x.selected >= 0 ? x.data[x.selected].id : ID_PEAK;
            for (int k = 0; k < 4; ++k) {
                llama_sampler_accept(a.s, id);
                llama_sampler_accept(b.s, id);
                if (!(draw(a.s, row_slope) == draw(b.s, row_slope))) {
                    return true;
                }
                id = ID_PEAK;
            }
        }
    }
    return false;
}

static bool copy_continues(const make_fn & make) {
    for (int seed = 1; seed <= N_SEEDS; ++seed) {
        smpl_ptr a(make(seed));
        warm_up(a.s);
        smpl_ptr b(llama_sampler_clone(a.s));
        for (int k = 0; k < 8; ++k) {
            const drawn x = draw(a.s, k % 2 ? row_slope : row_flat);
            const drawn y = draw(b.s, k % 2 ? row_slope : row_flat);
            if (!(x == y)) {
                return false;
            }
            const llama_token id = x.selected >= 0 ? x.data[x.selected].id : ID_PEAK;
            llama_sampler_accept(a.s, id);
            llama_sampler_accept(b.s, id);
        }
    }
    return true;
}

static int n_bad = 0;

static void check(const std::string & name, const make_fn & make, bool history) {
    const bool measured = remembers_its_draw(make);
    const bool copied   = copy_continues(make);
    printf("%-18s remembers its own draw: %-3s (list: %-3s)  a copy continues the same: %s\n", name.c_str(),
            measured ? "yes" : "no", history ? "yes" : "no", copied ? "yes" : "NO");
    if (measured != history || !copied) {
        n_bad++;
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s vocab.gguf\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (model == nullptr) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // every sampler does something with these
    common_params_sampling base;
    base.temp               = 1.0f;
    base.top_k              = 40;
    base.top_p              = 0.9f;
    base.min_p              = 0.05f;
    base.typ_p              = 0.9f;
    base.top_n_sigma        = 2.0f;
    base.xtc_probability    = 0.5f;
    base.xtc_threshold      = 0.05f;
    base.dynatemp_range     = 0.5f;
    base.penalty_repeat     = 1.3f;
    base.penalty_freq       = 0.2f;
    base.penalty_present    = 0.2f;
    base.dry_multiplier     = 0.8f;
    base.dry_allowed_length = 1;
    base.adaptive_target    = 0.5f;
    base.samplers           = {};

    const auto chain_of = [&](common_params_sampling p) -> make_fn {
        return [model, p](uint32_t seed) mutable {
            p.seed = seed;
            common_sampler_ptr s(common_sampler_init(model, p));
            assert(s);
            return llama_sampler_clone(common_sampler_get(s.get())); // nothing is drawn yet
        };
    };

    check("dist", chain_of(base), common_sampler_draw_has_history(base));

    int n_types = 0;
    for (int t = 1; t < 16; ++t) { // the enum has no more bits, another value is undefined
        const auto        type = (common_sampler_type) t;
        const std::string name = common_sampler_type_to_str(type);
        if (name.empty()) {
            continue;
        }
        auto p = base;
        p.samplers = { type };
        check(name, chain_of(p), common_sampler_draw_has_history(p));
        n_types++;
    }
    assert(n_types >= 11);

    for (const int v : { 1, 2 }) {
        auto p = base;
        p.mirostat = v;
        check("mirostat " + std::to_string(v), chain_of(p), common_sampler_draw_has_history(p));
    }

    // these stand beside the chain
    check("grammar", [&](uint32_t) { return llama_sampler_init_grammar(vocab, "root ::= [^\\x00]*", "root"); }, false);
    check("reasoning budget", [&](uint32_t) {
        return common_reasoning_budget_init(vocab, { { ID_0 + 8 } }, { { ID_0 + 20 } }, { ID_0 + 20 }, 4);
    }, false);

    llama_model_free(model);
    llama_backend_free();
    if (n_bad > 0) {
        fprintf(stderr, "%d samplers differ from common_sampler_draw_has_history() or lose state in a copy\n", n_bad);
        return 1;
    }
    printf("OK\n");
    return 0;
}
