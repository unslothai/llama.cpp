// SPDX-License-Identifier: AGPL-3.0-only
//
// Rejection-sampling verify across speculative checkpoint restores, as the server runs it for a target whose
// cache cannot drop a partial draft (COMMON_CONTEXT_SEQ_RM_TYPE_FULL, or a draft longer than n_rs_seq):
//   save = clone(smpl); accepted = sample_and_accept_n_rejection(...);
//   partly rejected -> restore the sampler from save, replay the accepted tokens (sample + accept, no draws
//   from the verifier stream), draft again.
// common_sampler_copy rewinds the verifier stream with the rest of the sampler, so every partly rejected round
// reuses the uniforms of the round before: two rejected rounds in a row always emit the same residual token.
// common_sampler_copy_keep_rng (LLAMA_SPEC_REJECT_RNG_CARRY=1 in the server) keeps the stream, and the emitted
// tokens follow the target distribution again.

#include "sampling.h"
#include "llama.h"
#include "common.h"
#include "arg.h"
#include "log.h"

#include <clocale>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

struct run_stats {
    std::unordered_map<llama_token, int> counts;
    int n_rejected      = 0;
    int n_pairs         = 0; // rejected round right after a rejected round
    int n_pairs_same    = 0; // ... that emitted the same residual token
    int n_moved         = 0; // restores where the verifier stream had moved (copy_keep_rng only)
};

// the server's replay of an accepted prefix (server_accept_replay): sample to advance the chain, accept the token
static void replay(common_sampler * smpl, llama_context * ctx, llama_token tok) {
    common_sampler_sample(smpl, ctx, -1);
    common_sampler_accept(smpl, tok, true);
    const llama_token bonus = common_sampler_sample(smpl, ctx, -1);
    common_sampler_accept(smpl, bonus, true);
}

static run_stats run(llama_model * model, llama_context * ctx, const std::vector<llama_token_data> & q, int n_rounds, bool keep_rng) {
    common_params_sampling sampling;
    sampling.seed     = 18;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp     = 1.0f;

    common_sampler_ptr smpl(common_sampler_init(model, sampling));
    GGML_ASSERT(smpl);

    // the draft's own stream, independent of the verifier's (as in the drafters)
    std::mt19937 rng_draft(7);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    run_stats st;
    bool        prev_rejected = false;
    llama_token prev_tok      = LLAMA_TOKEN_NULL;

    for (int r = 0; r < n_rounds; ++r) {
        double u = uni(rng_draft);
        llama_token d = q.back().id;
        for (const auto & e : q) {
            u -= e.p;
            if (u <= 0.0) {
                d = e.id;
                break;
            }
        }

        common_sampler_ptr save(common_sampler_clone(smpl.get()));

        const std::vector<llama_token> acc = common_sampler_sample_and_accept_n_rejection(
                smpl.get(), ctx, { -1, -1 }, { d }, { q }, false);

        const llama_token tok = acc[0];
        st.counts[tok]++;

        const bool rejected = acc.size() == 1;
        if (rejected) {
            st.n_rejected++;
            if (prev_rejected) {
                st.n_pairs++;
                st.n_pairs_same += tok == prev_tok;
            }
            if (keep_rng) {
                st.n_moved += common_sampler_copy_keep_rng(save.get(), smpl.get());
            } else {
                common_sampler_copy(save.get(), smpl.get());
            }
            replay(smpl.get(), ctx, tok);
        }

        prev_rejected = rejected;
        prev_tok      = tok;
    }

    return st;
}

static bool matches_target(const llama_token_data_array * p, const run_stats & st, int n_rounds, const char * tag) {
    bool ok = true;
    int  n_bad = 0;
    double tv = 0.0;
    for (size_t i = 0; i < p->size; ++i) {
        const auto it = st.counts.find(p->data[i].id);
        const double p_e = it == st.counts.end() ? 0.0 : (double) it->second / n_rounds;
        const double p_t = p->data[i].p;
        tv += std::fabs(p_e - p_t);
        const double tol = 6.0 * std::sqrt(p_t * (1.0 - p_t) / n_rounds) + 1e-6;
        if (std::fabs(p_e - p_t) > tol) {
            ok = false;
            n_bad++;
        }
    }
    LOG("%s: total variation vs target %.4f, %d tokens outside 6 sigma, rejected %d of %d rounds, %d of %d back-to-back rejections repeat the token\n",
            tag, 0.5 * tv, n_bad, st.n_rejected, n_rounds, st.n_pairs_same, st.n_pairs);
    return ok;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.n_ctx = 256;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    params.sampling.backend_sampling = false;

    llama_backend_init();

    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (!model || !ctx) {
        LOG_ERR("failed to load the target model\n");
        return 1;
    }

    const llama_tokens prompt = { 1, 2, 3, 1, 2 };
    common_batch batch = common_batch_get_one(ctx, prompt);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("failed to decode the prompt\n");
        return 1;
    }

    // the target distribution at temp 1
    common_params_sampling sampling;
    sampling.seed     = 18;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp     = 1.0f;
    common_sampler_ptr ref(common_sampler_init(model, sampling));
    common_sampler_sample(ref.get(), ctx, -1);
    const llama_token_data_array * p = common_sampler_get_candidates(ref.get(), true);

    // one fixed draft distribution over the whole vocabulary, unrelated to the target
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_token_data> q(n_vocab);
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        float sum = 0.0f;
        for (int i = 0; i < n_vocab; ++i) {
            q[i] = { i, 0.0f, uni(rng) * uni(rng) };
            sum += q[i].p;
        }
        for (auto & e : q) {
            e.p /= sum;
        }
    }

    const char * env_rounds = getenv("SPEC_RNG_CARRY_ROUNDS");
    const int n_rounds = env_rounds && atoi(env_rounds) > 0 ? atoi(env_rounds) : 20000;

    const run_stats old_st = run(model, ctx, q, n_rounds, false);
    const run_stats new_st = run(model, ctx, q, n_rounds, true);

    matches_target(p, old_st, n_rounds, "rewind (stock)");
    const bool new_ok = matches_target(p, new_st, n_rounds, "carry (LLAMA_SPEC_REJECT_RNG_CARRY=1)");

    bool ok = true;

    // the stock restore replays the same uniforms: back-to-back rejections emit one token
    if (old_st.n_pairs == 0 || old_st.n_pairs_same != old_st.n_pairs) {
        LOG_ERR("stock: expected every back-to-back rejection to repeat its token (%d of %d)\n", old_st.n_pairs_same, old_st.n_pairs);
        ok = false;
    }
    if (new_st.n_pairs == 0 || new_st.n_pairs_same == new_st.n_pairs) {
        LOG_ERR("carry: back-to-back rejections still repeat every token (%d of %d)\n", new_st.n_pairs_same, new_st.n_pairs);
        ok = false;
    }
    if (new_st.n_moved != new_st.n_rejected) {
        LOG_ERR("carry: %d of %d restores found the stream moved, expected all\n", new_st.n_moved, new_st.n_rejected);
        ok = false;
    }
    if (!new_ok) {
        LOG_ERR("%s", "carry: emitted tokens do not follow the target distribution\n");
        ok = false;
    }

    LOG("%s\n", ok ? "All tests passed." : "Some tests failed.");

    llama_backend_free();
    return ok ? 0 : 1;
}
