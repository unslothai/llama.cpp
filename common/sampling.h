// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "llama.h"

#include "common.h"
#include "spec-tree.h"

#include <functional>
#include <string>
#include <vector>

// common_sampler extends llama_sampler with additional functionality:
//
//  - grammar support
//  - custom sampler logic based on the parameters
//  - history of the last accepted tokens
//  - performance metrics
//
// This goal is to have a common implementation of the sampling logic shared across the examples.
// For example, depending on the temperature, the sampling chain can be very simple (greedy) or more
// complex (top-k, top-p, etc).
//
// Another example is related to the grammar. In general, the grammar constraints applied on the full
// vocabulary can be very taxing. To improve performance, the grammar can be applied only to the sampled
// token in order to verify if it fits the grammar. And only if the token doesn't fit the grammar, the
// grammar constraints are applied to the full vocabulary and the token is resampled.
//
// The common_sampler also maintains a container with the last accepted tokens. In the future, this can
// be moved into the core llama library.
//
// For convenience, the common_sampler also maintains a container with the current candidate tokens.
// This can be used to access the probabilities of the rest of the non-sampled tokens.
//
// TODO: measure grammar performance
//

struct common_sampler;

// Observe each accepted token while its candidates are still current, including a
// rejection correction that can differ from the sampler's original selection.
struct common_sampler_accept_scope {
    common_sampler_accept_scope(common_sampler * smpl, std::function<void(llama_token)> fn);
    ~common_sampler_accept_scope();
    common_sampler_accept_scope(const common_sampler_accept_scope &) = delete;
    common_sampler_accept_scope & operator=(const common_sampler_accept_scope &) = delete;

private:
    common_sampler * smpl;
    std::function<void(llama_token)> fn;
    const std::function<void(llama_token)> * prev;
};

// llama_sampler API overloads

// note: can mutate params in some cases
struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params);

void common_sampler_free(struct common_sampler * gsmpl);

// if is_generated is true, the token is accepted by the sampling chain, the reasoning budget sampler, and the grammar sampler
void                    common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated);
void                    common_sampler_reset (struct common_sampler * gsmpl);
struct common_sampler * common_sampler_clone (struct common_sampler * gsmpl);
void                    common_sampler_copy  (const struct common_sampler * src, struct common_sampler * dst);
// like common_sampler_copy, but dst keeps its own rejection-sampling rng; returns true when src->rng != dst->rng
bool                    common_sampler_copy_keep_rng(const struct common_sampler * src, struct common_sampler * dst);

// arguments can be nullptr to skip printing
void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl);

// get the underlying llama_sampler_chain
struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl);

// the number of tokens common_sampler_sample took as the argmax of the logits row instead of running the chain (greedy chains)
uint64_t common_sampler_n_argmax(const struct common_sampler * gsmpl);

// a backend sampler chain that takes the argmax on the device and returns only the token (the caller owns it); attach it
// with llama_set_sampler, and park it with llama_set_sampler_parked while the sequence needs its logits on the host
struct llama_sampler * common_gpu_argmax_init();

// whether the backend took that chain when it was attached (false: detach it, the logits are needed on the host)
bool common_gpu_argmax_ok(const struct llama_sampler * chain);

// greedy chains without biases or penalties can take their token from the device argmax (false with GGML_DISABLE_AUTO_GPU_SAMPLE=1)
bool common_sampler_gpu_argmax_eligible(const struct common_sampler * gsmpl);

// LLAMA_LOGITS_BSUM=1 (default off): tell ctx whether the chain of seq_id draws from the device block sums (plain temp 1
// dist chain on the raw draw path), so only its graphs compute them; call once when a request sets its chain up
// (gsmpl nullptr: no chain). Returns the flag; does nothing and returns false when LLAMA_LOGITS_BSUM is unset.
bool common_sampler_attach_logits_bsum(const struct common_sampler * gsmpl, struct llama_context * ctx, llama_seq_id seq_id);

// whether the device argmax is on at all (false with GGML_DISABLE_AUTO_GPU_SAMPLE=1)
bool common_gpu_argmax_enabled();

// the device argmax of the sampler's sequence is attached and unparked: common_sampler_sample reads its token
void common_sampler_set_gpu_argmax(struct common_sampler * gsmpl, bool on);

// the number of tokens common_sampler_sample took from the device argmax
uint64_t common_sampler_n_gpu_argmax(const struct common_sampler * gsmpl);

// extended sampling implementation:
//
// - set logits
// - apply the configured sampler chain
// - check if the token fits the grammar (if any)
// - if not: resample by first applying the grammar constraints and then sampling again (slower path)
//
// if grammar_first is true, the grammar is applied before the samplers (slower)
// useful in cases where all the resulting candidates (not just the sampled one) must fit the grammar
//
llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first = false);

// Server only. While one is alive on a thread, common_sampler_sample and common_sampler_sample_and_accept_n on that
// thread promise no candidate array (common_sampler_get_candidates) after the draw, which lets a plain temp 1 dist
// chain draw the token straight from the logits row. On by default; LLAMA_SAMPLER_RAW_DRAW=0 (no grammar) and
// LLAMA_SAMPLER_RAW_GRAMMAR=0 (grammar) turn it off, LLAMA_SAMPLER_DISABLE_FAST_DIST turns both off. The drawn token
// and the RNG stream match the full path.
struct common_sampler_ids_only_scope {
    common_sampler_ids_only_scope();
    ~common_sampler_ids_only_scope();
    common_sampler_ids_only_scope(const common_sampler_ids_only_scope &) = delete;
    common_sampler_ids_only_scope & operator=(const common_sampler_ids_only_scope &) = delete;
};

// generalized version of common_sampler_sample
//
// will cross-reference the sampled tokens with a batch of draft tokens and accept those that match
// if the sampler disagrees at some point, we stop and return the accepted tokens up to now
//
//      common_sampler_sample_n(gsmpl, ctx, { idx }, {});
//
// is equivalent to
//
//      common_sampler_sample(gsmpl, ctx, idx);
//      common_sampler_accept(gsmpl, token, true);
//
// requires: idxs.size() == draft.size() + 1
//
// returns at least 1 token, up to idxs.size()
// With check_nonfinite, a bad sample instead returns an empty vector. Discard the sampler and sequence in that case.
//
std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first = false);
std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first, bool check_nonfinite);

// true if the chain's last sampler remembers the token it drew itself (Mirostat 1 and 2, adaptive-p). Rejection sampling
// may emit another token than that one, so these chains are verified by matching: every emitted token is the chain's own draw.
// LLAMA_SPEC_STATEFUL_MATCH=0: always false (old behaviour)
bool common_sampler_draw_has_history(const common_params_sampling & params);

// as above, but verifies by rejection sampling; draft_q holds the draft's candidates per token
// a chain with common_sampler_draw_has_history is verified by matching instead
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first = false);
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first, bool check_nonfinite);

// verifies a draft tree whose node i is at batch index idx0 + i, see common_draft_tree
//
// path gets the batch entries to keep, relative to idx0: the root and the accepted nodes, one per returned token
// entropy (optional) gets the entropy of the target distribution of every returned token
std::vector<llama_token> common_sampler_sample_and_accept_tree(struct common_sampler * gsmpl, struct llama_context * ctx, int idx0, const common_draft_tree & tree, std::vector<int32_t> & path, std::vector<float> * entropy = nullptr, bool grammar_first = false, bool check_nonfinite = false);

// entropy of the distribution that the last token was sampled from
float common_sampler_entropy(const struct common_sampler * gsmpl);

// assume idxs == [ 0, 1, 2, ..., draft.size() ]
std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first = false);

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl);

// Request the reasoning end sequence at the first complete UTF-8 boundary, if counting.
bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl);

// helpers

// Check the current candidates before the next sample replaces them.
bool common_sampler_sampled_nonfinite(common_sampler * smpl);

// access the internal list of current candidate tokens
// if do_sort == true, the candidates are guaranteed to be sorted afterwards (in descending order of probability)
// the .sorted flag of the result indicates whether the returned candidates are sorted
llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort);

// get the last accepted token
llama_token common_sampler_last(const struct common_sampler * gsmpl);

// put the logits that can be in the top k into out as candidates in token order, with p = 0
// llama_sampler_top_k gives the same result on out as on all logits, also when logits are equal
// returns false if k < 1, k > 128 or k >= n_vocab, or if a logit is NaN
bool common_sampler_top_k_logits(const float * logits, int32_t n_vocab, int32_t k, std::vector<llama_token_data> & out);

// print the sampler chain into a string
std::string common_sampler_print(const struct common_sampler * gsmpl);

// get a string representation of the last accepted tokens
std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx, int n);

char        common_sampler_type_to_chr(enum common_sampler_type cnstr);
std::string common_sampler_type_to_str(enum common_sampler_type cnstr);

std::vector<enum common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names);
std::vector<enum common_sampler_type> common_sampler_types_from_chars(const std::string & chars);

// add the strings that are a single token in the vocab to the preserved tokens
void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens);

// add grammar triggers, a trigger word that is a single token becomes a token trigger and must be a preserved token
void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers);

llama_sampler * llama_sampler_init_llg(const llama_vocab * vocab,
                const char * grammar_kind, const char * grammar_data);

struct common_sampler_deleter {
    void operator()(common_sampler * s) { common_sampler_free(s); }
};

typedef std::unique_ptr<common_sampler, common_sampler_deleter> common_sampler_ptr;
