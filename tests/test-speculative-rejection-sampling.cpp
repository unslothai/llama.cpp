// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "sampling.h"
#include "spec-tree.h"
#include "llama.h"
#include "common.h"
#include "arg.h"
#include "log.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <unordered_map>

// Tests that common_sampler_sample_and_accept_n_rejection preserves the target
// distribution regardless of what the draft distribution Q looks like.

static int test_speculative_rejection_sampling(common_params & params, int n_trials) {
    params.sampling.backend_sampling = false;
    auto llama_init = common_init_from_params(params);

    auto * model_tgt = llama_init->model();
    auto * ctx_tgt   = llama_init->context();
    if (!model_tgt || !ctx_tgt) {
        LOG_ERR("failed to initialize target model and context\n");
        return 1;
    }

    const llama_tokens prompt = { 1, 2, 3, 1, 2 };

    // Process the prompt with the target model to get its true distribution for
    // the position right after the prompt.
    common_batch batch = common_batch_get_one(ctx_tgt, prompt);
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("failed to decode the test prompt\n");
        return 1;
    }

    common_params_sampling sampling;
    sampling.seed     = 18;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp     = 1.0f;

    // Initialize the sampler for the target model.
    common_sampler_ptr smpl(common_sampler_init(model_tgt, sampling));
    if (!smpl) {
        LOG_ERR("failed to initialize target sampler\n");
        return 1;
    }

    // Sample once so the sampler chain runs and populates cur_p. We don't need
    // the returned token id itself so the return value is ignored.
    common_sampler_sample(smpl.get(), ctx_tgt, -1);

    // Get the target candidates distribution in sorted order.
    const llama_token_data_array * dist_tgt = common_sampler_get_candidates(smpl.get(), true);

    // Clone smpl before the trial loop starts. We need the dist_tgt pointer to stay valid.
    common_sampler_ptr smpl_verify(common_sampler_clone(smpl.get()));
    if (!smpl_verify) {
        LOG_ERR("failed to clone target sampler\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    // A request can select a sampler that remembers its own draw after a probabilistic drafter has loaded. The emitted tokens
    // are then the chain's own draws, also when a checkpoint restore (llama-server, a cache that cannot drop a partial draft)
    // puts the sampler back and draws the accepted tokens again.
    for (const int mirostat : { 0, 1, 2 }) {
        auto stateful = sampling;
        stateful.mirostat = mirostat;
        if (mirostat == 0) {
            stateful.samplers.push_back(COMMON_SAMPLER_TYPE_ADAPTIVE_P);
            stateful.adaptive_target = 0.1f;
        }
        common_sampler_ptr direct(common_sampler_init(model_tgt, stateful));
        common_sampler_ptr verify(common_sampler_init(model_tgt, stateful));
        for (int i = 0; i < 64; ++i) {
            const llama_tokens draft = { dist_tgt->data[i % dist_tgt->size].id };
            const std::vector<llama_token_data> q = { { draft.front(), 0.0f, 1.0f } };
            common_sampler_ptr save(common_sampler_clone(verify.get()));
            const auto got = common_sampler_sample_and_accept_n_rejection(verify.get(), ctx_tgt, { -1, -1 }, draft, { q });
            const bool restore = i % 2 == 1;
            if (restore) {
                common_sampler_copy_keep_rng(save.get(), verify.get());
            }
            for (const llama_token id : got) {
                const llama_token expected = common_sampler_sample(direct.get(), ctx_tgt, -1);
                common_sampler_accept(direct.get(), expected, true);
                llama_token again = id;
                if (restore) {
                    again = common_sampler_sample(verify.get(), ctx_tgt, -1);
                    common_sampler_accept(verify.get(), id, true);
                }
                if (id != expected || again != expected) {
                    LOG_ERR("mirostat=%d, step=%d%s: emitted %d, drawn again %d, the target alone draws %d\n",
                            mirostat, i, restore ? ", restored" : "", id, again, expected);
                    return 1;
                }
            }
        }
    }

    // A draft whose probability is NaN: the verify step has to return the token a fresh target sampler draws, and leave the
    // sampler in the same state. Without the check the residual drops exactly that token.
    const char * guard = std::getenv("LLAMA_SERVER_NONFINITE_GUARD");
    if (!guard || std::atoi(guard) != 0) {
        common_sampler_ptr direct(common_sampler_init(model_tgt, sampling));
        common_sampler_ptr verify(common_sampler_init(model_tgt, sampling));
        const llama_token expected = common_sampler_sample(direct.get(), ctx_tgt, -1);
        common_sampler_accept(direct.get(), expected, true);
        const std::vector<llama_token_data> bad = { { expected, NAN, NAN } };
        const auto got = common_sampler_sample_and_accept_n_rejection(
                verify.get(), ctx_tgt, { -1, -1 }, { expected }, { bad }, false);
        if (got.size() != 1 || got.front() != expected || common_sampler_last(verify.get()) != expected ||
                common_sampler_sample(verify.get(), ctx_tgt, -1) != common_sampler_sample(direct.get(), ctx_tgt, -1)) {
            LOG_ERR("invalid draft probability changed the target draw or sampler state\n");
            return 1;
        }
    }

    std::mt19937 rng(18);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::unordered_map<llama_token, int> token_counts;

    // XTC drops A with probability .65, otherwise A has probability .60. An A
    // sampled as the anchor must not force XTC to drop A in the first verify row.
    const char * xtc_env = std::getenv("LLAMA_XTC_SEPARATE_SEED");
    if ((!xtc_env || std::strcmp(xtc_env, "0") != 0) && dist_tgt->size >= 2) {
        const llama_token a = dist_tgt->data[0].id;
        const llama_token b = dist_tgt->data[1].id;
        const float * logits = llama_get_logits_ith(ctx_tgt, -1);
        auto xtc = sampling;
        xtc.logit_bias = {{a, 16.0f}, {b, 16.0f + logits[a] - logits[b] - std::log(1.5f)}};
        xtc.top_k = 2;
        xtc.xtc_probability = 0.65f;
        xtc.xtc_threshold = 0.1f;
        xtc.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_XTC, COMMON_SAMPLER_TYPE_TEMPERATURE };
        int pairs = 0;
        for (uint32_t seed = 0; seed < 256; ++seed) {
            xtc.seed = seed;
            common_sampler_ptr s(common_sampler_init(model_tgt, xtc));
            if (common_sampler_sample(s.get(), ctx_tgt, -1) != a) {
                continue;
            }
            common_sampler_accept(s.get(), a, true);
            const auto ids = common_sampler_sample_and_accept_n_rejection(
                    s.get(), ctx_tgt, { -1, -1 }, { a }, { { { a, 0.0f, 1.0f } } }, false);
            pairs += ids.front() == a;
        }
        // Expect about 11 pairs. A shared stream on libstdc++ makes this event impossible.
        if (pairs == 0) {
            LOG_ERR("XTC excluded every repeated top token after the anchor\n");
            return 1;
        }
    }

    std::vector<llama_token_data> q(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        q[i].id = i;
        q[i].logit = 0.0f;
    }

    for (int trial = 0; trial < n_trials; ++trial) {
        float q_sum = 0.0f;

        for (auto & td : q) {
            td.p = uni(rng);
            q_sum += td.p;
        }

        const float inv_sum = 1.0f / q_sum;
        for (auto & td : q) {
            td.p *= inv_sum;
        }

        float u = uni(rng);

        // Fallback to the last bucket to absorb residual probability from FP precision loss
        llama_token draft_tok = q.back().id;
        for (const auto & e : q) {
            u -= e.p;
            if (u <= 0.0f) {
                draft_tok = e.id;
                break;
            }
        }

        // Both indices reuse the prompt's last output logits. The second entry
        // is the bonus draw slot; it is always stale and its result is ignored.
        const llama_tokens draft = { draft_tok };
        const std::vector<std::vector<llama_token_data>> draft_q = { q };
        const std::vector<int> idxs = { -1, -1 };

        const std::vector<llama_token> result =
            common_sampler_sample_and_accept_n_rejection(smpl_verify.get(), ctx_tgt, idxs, draft, draft_q, false);

        token_counts[result[0]]++;
    }

    LOG("\n");
    LOG("Empirical vs target distribution after %d trials:\n", n_trials);

    bool   ok      = true;
    size_t covered = 0;

    auto get_count_for = [&](llama_token id) -> int {
        const auto it = token_counts.find(id);
        return it != token_counts.end() ? it->second : 0;
    };

    // Iterate over the target distribution
    for (size_t i = 0; i < dist_tgt->size; ++i) {
        const llama_token id  = dist_tgt->data[i].id;
        const float       p_t = dist_tgt->data[i].p;

        const int   count = get_count_for(id);
        const float p_e   = (float) count / n_trials;
        const float diff  = std::fabs(p_t - p_e);

        // We only deal with ids in dist_tgt, and if each trial result was one
        // of dist_tgt's candidates then covered ends up equal to the number of
        // trials. If not this inconsistency tells us how many trials produced
        // a token outside of the target's distribution.
        covered += count;

        const float standard_error = std::sqrt(p_t * (1.0f - p_t) / n_trials);
        const float tolerance      = 6.0f * standard_error;

        LOG("token %3d : target = %f, empirical = %f, diff = %f, tol = %f\n", id, p_t, p_e, diff, tolerance);

        if (diff > tolerance) {
            LOG_ERR("token %d: empirical probability %f too far from target %f (diff %f > tol %f)\n",
                    id, p_e, p_t, diff, tolerance);
            ok = false;
        }
    }

    if (covered != (size_t) n_trials) {
        LOG_ERR("%zu of %d trials produced a token outside dist_tgt's candidates\n",
                (size_t) n_trials - covered, n_trials);
        ok = false;
    }

    if (!ok) {
        return 1;
    }

    // One NaN in a verified row must end the whole block, also when the row still gives the drafted token and a later row is healthy.
    common_batch verify = common_batch_get_one(ctx_tgt, llama_tokens{ 1, 2, 3 });
    GGML_ASSERT(verify.set_output(0, true) && verify.set_output(1, true));
    GGML_ASSERT(llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, verify.get()) == 0);
    for (bool rejection : { false, true }) {
        common_params_sampling sparams;
        sparams.top_k    = 1;
        sparams.temp     = rejection ? 1.0f : 0.0f;
        sparams.samplers = { rejection ? COMMON_SAMPLER_TYPE_TOP_K : COMMON_SAMPLER_TYPE_TEMPERATURE };
        for (int bad : { -1, 0, 1, 2 }) {
            for (int i = 0; i < 3; ++i) {
                float * row = llama_get_logits_ith(ctx_tgt, i);
                std::fill_n(row, n_vocab, -1.0f);
                row[4] = 10.0f;
                if (i == bad) {
                    row[1] = NAN;
                }
            }
            for (bool check : { false, true }) {
                common_sampler_ptr probe(common_sampler_init(model_tgt, sparams));
                const llama_tokens ids = rejection
                    ? common_sampler_sample_and_accept_n_rejection(probe.get(), ctx_tgt, { 0, 1, 2 }, { 4, 4 }, { { { 4, 0.0f, 1.0f } }, { { 4, 0.0f, 1.0f } } }, false, check)
                    : common_sampler_sample_and_accept_n(probe.get(), ctx_tgt, { 0, 1, 2 }, { 4, 4 }, false, check);
                LOG("verify rows: rejection %d, NaN in row %2d, check %d: %zu tokens\n", rejection, bad, check, ids.size());
                // the same rows as a tree: the root and one child after another
                common_draft_tree tree;
                tree.nodes.resize(3);
                for (int32_t i = 1; i < 3; ++i) {
                    tree.nodes[i].id     = 4;
                    tree.nodes[i].parent = i - 1;
                    if (rejection) {
                        tree.nodes[i - 1].drawn = i;
                        tree.nodes[i - 1].q     = { { 4, 0.0f, 1.0f } };
                    }
                }
                common_sampler_ptr probe_tree(common_sampler_init(model_tgt, sparams));
                std::vector<int32_t> path;
                GGML_ASSERT(common_sampler_sample_and_accept_tree(probe_tree.get(), ctx_tgt, 0, tree, path, nullptr, false, check) == ids);
                if (check && bad >= 0) {
                    GGML_ASSERT(ids.empty());
                } else {
                    GGML_ASSERT(ids == llama_tokens({ 4, 4, 4 }));
                    // after the block only the last row can still be checked
                    GGML_ASSERT(common_sampler_sampled_nonfinite(probe.get()) == (bad == 2));
                }
            }
        }
    }
    return 0;
}

struct parsed_args {
    int n_trials;
    std::vector<char *> argv;
};

static std::optional<parsed_args> parse_n_trials_arg(int argc, char ** argv, int default_n_trials) {
    parsed_args result;
    result.n_trials = default_n_trials;
    result.argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--n-trials") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("%s: --n-trials requires a number argument\n", __func__);
                return std::nullopt;
            }
            int value = std::atoi(argv[i + 1]);
            if (value <= 0) {
                LOG_ERR("%s: --n-trials requires a positive number argument\n", __func__);
                return std::nullopt;
            }
            result.n_trials = value;
            i++;
        } else {
            result.argv.push_back(argv[i]);
        }
    }
    result.argv.push_back(nullptr);

    return result;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.n_ctx = 256;

    common_init();

    auto parsed = parse_n_trials_arg(argc, argv, 5000);
    if (!parsed) {
        return 1;
    }
    const int fargc = (int) parsed->argv.size() - 1;

    if (!common_params_parse(fargc, parsed->argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    LOG("Using target model '%s'\n", params.model.path.c_str());

    llama_backend_init();

    const int result = test_speculative_rejection_sampling(params, parsed->n_trials);
    if (result == 0) {
        LOG("\nAll tests passed.\n");
    } else {
        LOG("\nSome tests failed.\n");
    }

    llama_backend_free();
    return result;
}
