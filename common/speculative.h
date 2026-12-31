// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "llama.h"
#include "common.h"
#include "spec-tree.h"

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// the longest draft the target verifies in one batch: common_speculative_n_max, plus the lookup extension rows on a
// model draft when LLAMA_SPEC_EXTEND is set (equal to common_speculative_n_max when it is off). Size the target
// context's output rows with this (common_speculative_get_output_limits)
int32_t common_speculative_n_max_verify(const common_params_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

// LLAMA_SPEC_LONG_ROWS=N (0 = off): the drafts longer than the model drafter's (n-gram copies, LLAMA_SPEC_EXTEND) share N rows
// of a verify step over all chats. Without it every chat may verify its longest draft in the same step, and the context
// keeps logits rows on the card for that: 4 chats x 65 rows x 1 to 2 MiB
int32_t common_speculative_long_rows();

// the draft length every chat can always verify: the model drafter's n_max, 0 without one
int32_t common_speculative_n_max_base(const common_params_speculative * spec);

// cut the draft lengths of a step so that what they have above n_base fits n_rows together: short ones stay, the others get
// equal parts. Returns the rows left
int32_t common_speculative_share_rows(std::vector<int32_t> & n_draft, int32_t n_base, int32_t n_rows);

// the caller cut the draft of seq_id to n tokens after common_speculative_draft: the drafter judges its hit rate by that
void common_speculative_cut(common_speculative * spec, llama_seq_id seq_id, int32_t n);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // most tokens a draft model (MTP, DFlash, DSpark, ...) drafts in this call, 0: none, -1: no limit. n-gram drafts keep their length
    int32_t n_max_model = -1;

    // set it to make draft-dflash2 draft a tree of common_draft_tree_n() nodes, result then holds the tokens of nodes 1..n-1
    common_draft_tree * result_tree = nullptr;
    // mean entropy of the target distribution over the last tokens, a feature of the tree policy
    float entropy = 0.3f;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// true for drafts of a model (MTP, DFlash, DSpark, ...), false for n-gram drafts
bool common_speculative_is_model_draft(common_speculative_type type);

// optionally call while a prompt is read: pos_end is the position after its last token (-1: not known). A drafter may then leave out
// prompt tokens that its drafts hardly use (LLAMA_MTP_PROMPT_TAIL) or cannot see (LLAMA_DFLASH_PROMPT_TAIL). common_speculative_begin()
// ends the prompt
void common_speculative_set_prompt_end(common_speculative * spec, llama_seq_id seq_id, llama_pos pos_end);

// return true when common_speculative_process() will read nothing of this batch from the target context
bool common_speculative_batch_unread(const common_speculative * spec, const common_batch & batch);

// return true if any drafter reads common_speculative_draft_params::prompt
bool common_speculative_need_prompt(const common_speculative * spec);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// same as common_speculative_process, but an implementation may leave its device work in flight and read the
// outputs later, so the caller can overlap it with host work: call common_speculative_sync before the target
// context runs again (its outputs may still be read by the draft)
bool common_speculative_process_async(common_speculative * spec, const common_batch & batch);

// in-call checkpoints (LLAMA_SERVER_CKPT_INCALL): true when every implementation can process the last target batch in
// segments, each as if the target call had been that segment alone (row0: its first row in the target batch)
bool common_speculative_can_process_segments(const common_speculative * spec);
bool common_speculative_process_segment(common_speculative * spec, const common_batch & batch, int32_t row0);

// finish any work left in flight by common_speculative_process_async
void common_speculative_sync(common_speculative * spec);

// return true when common_speculative_process_overlap() may be queued before llama_synchronize(ctx_tgt)
// (opt-in via LLAMA_MTP_OVERLAP_TARGET=1 on async device h_nextn backends)
bool common_speculative_can_overlap_target(const common_speculative * spec);

// queue speculative catch-up and pinned target h_nextn readback while ctx_tgt is still executing on device;
// call common_speculative_finish_target_read() right after llama_synchronize(ctx_tgt)
bool common_speculative_process_overlap(common_speculative * spec, const common_batch & batch);

// copy pinned target h_nextn rows queued by common_speculative_process_overlap() after llama_synchronize(ctx_tgt)
void common_speculative_finish_target_read(common_speculative * spec);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// the sequence gets the cells of another chat without its state: nothing of the last chat may be left
void common_speculative_clear_state(common_speculative * spec, llama_seq_id seq_id);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

// Lookup extension after a model draft (LLAMA_SPEC_EXTEND=N, off when unset or 0).
// When a sequence's last step accepted its whole draft, the continuation of the latest earlier occurrence of the
// tokens that end the new draft (LLAMA_SPEC_EXTEND_MATCH, default 8) is appended to it, so a step that copies the
// context can accept more than --spec-draft-n-max tokens. It starts at 4 rows, doubles up to N after an extension
// accepted to its end, and backs off (a cooldown of 4, 8, .. 64 steps) after one that took fewer than half its rows.
// The rows are verified like the draft (greedy: target argmax; sampled: rejection with a one-token q), so the output
// distribution is the target's. On a recurrent target the context keeps --spec-draft-n-max + N rollback rows.

// the most rows an extension appends, read once from LLAMA_SPEC_EXTEND (0: off)
int32_t common_speculative_extend_max();

struct common_speculative_extend_state {
    bool    armed     = false; // the last step accepted its whole draft (or most of its extension)
    int32_t n_rows    = 0;     // rows the next extension appends (0: the start value)
    int32_t cool      = 0;     // steps left before an extension may run again
    int32_t cool_next = 4;     // cooldown set by the next failed extension
    int32_t n_draft   = 0;     // size of the last draft: model rows + extension rows
    int32_t n_ext     = 0;     // extension rows of the last draft
};

// rows to try to append to the draft of this step (0: none)
int32_t common_speculative_extend_rows(const common_speculative_extend_state & st, int32_t n_ext_max);

// update the policy after the target accepted n_accepted tokens of the last draft
void common_speculative_extend_accept(common_speculative_extend_state & st, int32_t n_accepted, int32_t n_ext_max);

// continuation (at most n_ext tokens) of the latest earlier occurrence of the last n_match tokens of hist + tail,
// searched at most n_window tokens back (0: all); a match close to the end continues periodically. Empty: no match
llama_tokens common_speculative_extend_lookup(const llama_tokens & hist, const llama_tokens & tail,
        int32_t n_match, int32_t n_ext, int32_t n_window);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
