// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "server-context.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-host-ram.h"
#include "server-park-pool.h"
#include "server-step-plan.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "../../src/llama-ext.h" // staging API: llama_get_embeddings_pool_span
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"

#include <algorithm>
#include <set>
#include <cstddef>
#include <cstring>
#include <cinttypes>
#include <cmath>
#include <deque>
#include <exception>
#include <memory>
#include <filesystem>
#include <optional>
#include <random>
#include <utility>
#include <fstream>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

// rows of a verify step that the drafts above the model drafter's length share (LLAMA_SPEC_LONG_ROWS), 0 = no limit
static int32_t server_long_rows(const common_params & params) {
    const int32_t n_rows = common_speculative_long_rows();
    // at least one a chat, or a draft could be cut to nothing where no model drafter gives it a length
    return n_rows > 0 ? std::max(n_rows, params.n_parallel) : 0;
}

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    if (common_speculative_n_max_verify(&params.speculative) != common_speculative_n_max(&params.speculative)) {
        // LLAMA_SPEC_EXTEND: size the output rows for the longest verified draft (model rows + lookup rows)
        result = common_speculative_get_output_limits(
                params.n_batch, params.n_parallel, common_speculative_n_max_verify(&params.speculative));
    }
    if (const int32_t n_rows = server_long_rows(params); n_rows > 0) {
        const int32_t n_base = common_speculative_n_max_base(&params.speculative);
        result.total   = std::min(result.total,   params.n_parallel*(1 + n_base) + n_rows);
        result.per_seq = std::min(result.per_seq, 1 + n_base + n_rows);
    }

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// LLAMA_SERVER_NONFINITE_GUARD=0 turns off the check below
static bool server_nonfinite_guard_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_SERVER_NONFINITE_GUARD");
        return env == nullptr || std::string(env) != "0";
    }();
    return enabled;
}

// LLAMA_SERVER_VERIFY_ROW_GUARD=0: of a verified draft only the last row is checked, as before. Each sample replaces the candidates
static bool server_verify_row_guard() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_SERVER_VERIFY_ROW_GUARD");
        return server_nonfinite_guard_enabled() && (env == nullptr || std::string(env) != "0");
    }();
    return enabled;
}

// LLAMA_SERVER_CACHE_SPEC_STATE=0: a chat that comes back from the prompt cache drafts from the last hidden row of the chat before it
static bool server_cache_spec_state() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_SERVER_CACHE_SPEC_STATE");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        if (server_verify_row_guard() && common_sampler_sampled_nonfinite(smpl)) {
            return {};
        }
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    if (server_verify_row_guard() && common_sampler_sampled_nonfinite(smpl)) {
        return {};
    }
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        if (server_verify_row_guard() && common_sampler_sampled_nonfinite(smpl)) {
            return {};
        }
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    if (server_verify_row_guard() && common_sampler_sampled_nonfinite(smpl)) {
        return {};
    }
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// a checkpoint restore after a partly rejected draft keeps the verifier's rejection stream where the verify left it.
// LLAMA_SPEC_REJECT_RNG_CARRY=0: the restore rewinds it with the rest of the sampler, the replay draws nothing from it,
// so the next draft is tested with the same uniforms and the reply repeats tokens (old behaviour)
static bool server_spec_reject_rng_carry() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_SPEC_REJECT_RNG_CARRY");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// a stop inside an accepted draft block leaves the draft tokens after it in the slot's cache; a hybrid or recurrent model
// cannot drop them when the next request continues the conversation, so it evaluates the whole history again
// LLAMA_SPEC_STOP_TRIM=0 keeps them
static bool server_spec_stop_trim() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_SPEC_STOP_TRIM");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for the parent or donor slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
    SLOT_STATE_PREEMPTED,  // KV cells freed because the cache was full
    SLOT_STATE_PARKED,  // [TAG_PREEMPT] cells released, everything needed to resume is in host RAM (or re-prefilled)
};

// [TAG_PREEMPT] Server-side preemption: under KV pressure a slot's sequence is parked in host RAM and restored later instead of failing the request.
constexpr int32_t PREEMPT_N_MARGIN   = 8;  // cells left spare on top of the reservation
constexpr int64_t PREEMPT_KEEPALIVE_MS = 2000;  // SSE keepalive period while a streaming slot is parked.

static std::string preempt_notice_comment(const server_task_result_preempt_notice & notice) {
    const std::string suffix = (notice.batched ? " " + std::to_string(notice.index) : "") + "\n\n";

    std::string res = (notice.parked ? ": preempted" : ": resumed") + suffix;

    // [TAG_PREEMPT] The resume re-prefilled from tokens, so the output is not bit-identical to an uninterrupted run.
    if (!notice.parked && notice.recomputed) {
        res += ": recomputed" + suffix;
    }

    return res;
}
constexpr int32_t PREEMPT_N_FAIL_MAX = 8;  // Failed restores before the slot is given up.
constexpr int64_t PREEMPT_FAIL_US    = 60ll * 1000 * 1000;  // Only applies after the slot was parked this long.
constexpr int64_t PREEMPT_ROTATE_US  =  2ll * 1000 * 1000;  // A parked head waiting this long gets a resident rotated out for it, and new prompts wait.
constexpr int64_t PREEMPT_ROTATE_RECOMPUTE_US = 30ll * 1000 * 1000;  // After this long the head may also rotate a resident that would need a re-prefill.
constexpr int32_t PREEMPT_ROTATE_MIN_GEN = 32;  // Tokens a resumed slot decodes before it can be rotated out again.
constexpr int64_t PREEMPT_ROTATE_BOUNDED_US = 30ll * 1000 * 1000;  // A resident that will end by itself is rotated only for a head parked this long, and only if it would run longer than this again.

// [TAG_PREEMPT] Test knob: LLAMA_SERVER_PREEMPT_FAIL_SAVE=N fails the Nth park's host allocation to exercise the recompute fallback.
static bool preempt_fail_save() {
    static int32_t n_left = []() {
        const char * val = getenv("LLAMA_SERVER_PREEMPT_FAIL_SAVE");

        return val ? std::max(0, atoi(val)) : 0;
    }();

    return n_left > 0 && --n_left == 0;
}


struct server_slot; // forward declaration

struct server_mbatch {
    std::shared_ptr<mtmd_batch> batch;
    size_t first = 0;
    size_t last = 0;

    bool contains(size_t idx) const {
        return batch && first <= idx && idx <= last;
    }
};

struct server_media : common_batch::embd_source {
    std::shared_ptr<mtmd_batch> batch;
    const mtmd_input_chunk * chunk;
    llama_pos pos;
    const mtmd_image_tokens * image;

    server_media(const server_mbatch & src, const mtmd_input_chunk * chunk, llama_pos pos, bool mrope) :
        batch(src.batch), chunk(chunk), pos(pos), image(mrope ? mtmd_input_chunk_get_tokens_image(chunk) : nullptr) {}

    int32_t transfer(llama_batch_ext * dst, llama_seq_id seq_id, int32_t offset, int32_t n) const override {
        return mtmd_batch_transfer_output(batch.get(), chunk, dst, seq_id, pos, offset, n);
    }

    void add(common_batch & dst, int32_t row, size_t width, llama_seq_id seq_id, bool output) const {
        const llama_pos p = pos + row;
        llama_pos positions[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (image) {
            const auto v = mtmd_image_tokens_get_decoder_pos(image, pos, row);
            positions[0] = v.t;
            positions[1] = v.y;
            positions[2] = v.x;
            positions[3] = v.z;
        }
        dst.add_embd(*this, row, width, positions, seq_id, output);
    }
};

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t tree_parent = -1; // index in tokens, see llama_batch_ext_set_tree_parent()
        int32_t i_embd = -1;
        const server_media * media = nullptr;
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row
    std::deque<server_media> media;

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool add_media(int32_t id_slot, const server_media & src, bool output) {
        const size_t n = mtmd_input_chunk_get_n_tokens(src.chunk);
        if (n > (size_t) (n_tokens_alloc - size())) {
            return false;
        }
        media.push_back(src);
        for (size_t i = 0; i < n; ++i) {
            tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, {}, output, true });
            tokens.back().i_embd = i;
            tokens.back().media = &media.back();
        }
        return true;
    }

    bool has_embd() const {
        return !embd.empty() || !media.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        media.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = size() - 1; i >= n; --i) {
            if (tokens[i].media && tokens[i].i_embd == 0) {
                media.pop_back();
            } else if (!tokens[i].media && tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
            }
        }
        tokens.resize(n);
    }

    // remove the entries of a slot from index `from` on, only for slots that feed tokens, not embeddings
    void remove_slot(int32_t id_slot, int32_t from) {
        tokens.erase(std::remove_if(tokens.begin() + from, tokens.end(), [&](const auto & t) {
            GGML_ASSERT(t.id_slot != id_slot || t.i_embd < 0);
            return t.id_slot == id_slot;
        }), tokens.end());
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.media) {
                t.media->add(view, t.i_embd, n_embd, t.id_slot, t.output);
            } else if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
            view.tokens.back().tree_parent = t.tree_parent < 0 ? -1 : t.tree_parent - off;
        }
    }
};

// LLAMA_SERVER_ARGMAX_REATTACH=0: a slot re-attaches its already initialised device argmax chain after a request with
// backend_sampling (or a TTS task) took its sampler, which aborts in llama_sampler_chain_backend_init; default: a new chain
static bool server_argmax_reattach_new() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SERVER_ARGMAX_REATTACH");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// whether the prompt of a task may be split over several ubatches
static bool task_can_split(const server_task & task, llama_context * ctx) {
    // a decision over a non-causal context reads the whole prompt in one batch
    if (task.type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx)) {
        return false;
    }
    // MTP supports splitting - uses task.need_embd() not the slot's need_embd()
    if (!task.need_embd()) {
        return true;
    }
    // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
    if (!llama_get_memory(ctx)) {
        return false;
    }
    // context can be chunked/split if the pooling type is LAST
    const auto pooling = llama_pooling_type(ctx);
    if (pooling == LLAMA_POOLING_TYPE_LAST) {
        return true;
    }
    // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
    if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx)) {
        return true;
    }
    // a decision task reads its outputs from the last batch
    if (task.type == SERVER_TASK_TYPE_DECISION) {
        return true;
    }
    return false;
}

struct server_slot {
    int id;

    // the current task restored a context checkpoint, i.e. the client did not resend the cached tokens verbatim
    bool ckpt_restored = false;

    // tokens of the context checkpoint this task was restored to, while nothing was decoded after it: the memory still equals that checkpoint
    int64_t n_ckpt_restored = -1;
    int64_t n_ckpt_kept     = -1; // tokens of the checkpoint that this task kept instead of copying it again: it counts as one of its own

    // the prompt parts from the cached one here, but restarts well before it for want of a checkpoint: one is made here, see ckpt_fork_min
    int32_t n_ckpt_fork = -1;
    int32_t n_ckpt_start = -1; // this task starts here, at a checkpoint that would not be there without forks

    // a batch only starts here because of a fork: no other checkpoint is made
    bool is_ckpt_place(int64_t n_tokens) const {
        return n_tokens == n_ckpt_fork || n_tokens == n_ckpt_start;
    }

    bool one_pass = true; // LLAMA_PROMPT_ONE_PASS_MIN: this request's prompt is decoded in one pass

    // [TAG_PREEMPT] a trim ahead of the batch builder restored one already, see preempt_normalize_started()
    bool preempt_ckpt_restored = false;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    server_mbatch mbatch;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;

    // LLAMA_SPEC_TREE_N: set if the draft is a tree, spec_draft then holds the tokens of its nodes after the root
    common_draft_tree  spec_tree;
    std::vector<float> spec_entropy; // of the target distribution of every generated token
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    std::mt19937 spec_synth_rng;

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;
    int64_t t_idle_saved = -1; // the t_last_used of the last save_idle_slots()

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    int32_t n_progress_sent = -1; // last prompt count reported to this stream, including cache hits

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    // the slot waits for the task of another slot to process the start of the prompt, then copies it
    int     id_slot_donor  = -1;
    int     id_task_donor  = -1;
    int32_t n_tokens_donor = 0;

    // the batch of the prompt ends at this point: a waiting slot copies the state from here, -1 if none
    int32_t n_tokens_split = -1;

    // the prompt tokens before this index have their table rows on the way (LLAMA_LAZY_LOOKAHEAD)
    int32_t n_lookahead = 0;

    // some cells of the sequence may belong to another slot too, they must not be shifted
    // set on both slots by copy_prefix_to(), stays until the sequence is removed
    bool shares_cells = false;
    // KV preemption: tokens to recompute, the state to go back to and the number of releases seen when it was paused
    // the checkpoints stay valid, the recompute makes the same tokens
    llama_tokens preempt_tokens;
    decltype(server_prompt::checkpoints) preempt_checkpoints;
    server_ckpt_forks                    preempt_forks;
    slot_state   preempt_state = SLOT_STATE_IDLE;
    uint64_t     preempt_epoch = 0;

    // copies the next n bytes of the state of this slot. false: error, the copy is of no use
    bool prompt_copy_step(server_prompt_staged & staged, size_t n) const {
        const size_t size_tgt = staged.data.main.size();
        const size_t size_dft = staged.data.drft.size();
        if (staged.n_done < size_tgt) {
            const size_t end = staged.n_done + std::min(n, size_tgt - staged.n_done);
            if (llama_state_seq_get_data_part(ctx_tgt, staged.data.main.data(), size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE, staged.n_done, end) != size_tgt) {
                return false;
            }
            n -= end - staged.n_done;
            staged.n_done = end;
        }
        if (n > 0 && staged.n_done < size_tgt + size_dft) {
            const size_t beg = staged.n_done - size_tgt;
            const size_t end = beg + std::min(n, size_dft - beg);
            if (llama_state_seq_get_data_part(ctx_dft, staged.data.drft.data(), size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE, beg, end) != size_dft) {
                return false;
            }
            staged.n_done = size_tgt + end;
        }
        return true;
    }

    // The draft KV alone cannot recover the previous hidden row for the next MTP input.
    bool prompt_save_spec(std::vector<uint8_t> & data) const {
        if (server_cache_spec_state() && spec != nullptr) {
            try {
                common_speculative_sync(spec);
                common_speculative_get_state(spec, id, data);
            } catch (const std::bad_alloc &) {
                SLT_WRN(*this, "%s", "unable to save drafter state, skipping prompt cache entry\n");
                return false;
            }
        }
        return true;
    }

    bool prompt_save(server_prompt_cache & prompt_cache) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }

        const int64_t t_start = ggml_time_us();
        common_state_trace trace;

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        // a state always has its header, so 0 is the size query's error return: an entry without a state would be restored as
        // these tokens on top of the K/V of another chat
        if (cur_size_tgt == 0 || (ctx_dft && cur_size_dft == 0)) {
            SLT_WRN(*this, "could not size the state of the prompt (%d tokens), it is not saved to the prompt cache\n", (int) prompt.tokens.size());
            return false;
        }

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        prompt_cache.t_last = t_last_used >= 0 ? t_last_used : INT64_MAX;

        // the part of it that was copied while the server was idle
        auto & staged = prompt_cache.staged;
        const bool is_staged = staged.matches(id, t_last_used, prompt.tokens.size(), cur_size_tgt, cur_size_dft);
        if (is_staged) {
            const size_t n_done = staged.n_done;
            const bool ok = prompt_copy_step(staged, SIZE_MAX);
            auto data = std::move(staged.data);
            staged = {};
            if (!ok) {
                SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
                return false;
            }
            if (prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft, &data) == nullptr) {
                return false;
            }
            SLT_TRC(*this, "prompt cache save took %.2f ms (%.3f of %.3f MiB copied before)\n", (ggml_time_us() - t_start) / 1000.0,
                    n_done / (1024.0 * 1024.0), cur_size / (1024.0 * 1024.0));
            return true;
        }
        if (staged.id_slot == id) {
            staged = {}; // of an earlier state of this slot
        }

        std::vector<uint8_t> data_spec;
        if (!prompt_save_spec(data_spec)) {
            return false;
        }
        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft, nullptr, std::move(data_spec));
        if (cur == nullptr) {
            return false;
        }

        llama_synchronize(ctx_tgt); // the copy waits for it anyway
        trace.device_ready();
        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.states.pop_back();
            return false;
        }

        SLT_TRC(*this, "prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
        trace.report("prompt cache", cur_size);

        return true;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, const std::vector<common_adapter_lora_info> & lora_new, int32_t * need_cells = nullptr) {
        std::optional<std::vector<uint8_t>> data_spec;
        bool res = prompt_cache.load(prompt, tokens, lora_new, ctx_tgt, ctx_dft, id, n_ctx, &data_spec, need_cells);
        if (data_spec && server_cache_spec_state()) {
            // what the drafter still has is of the chat that was in this slot before
            if (data_spec->empty()) {
                common_speculative_clear_state(spec, id);
            } else {
                common_speculative_set_state(spec, id, *data_spec);
            }
        }
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);

        prompt.clear();

        shares_cells = false;
    }

    slot_state           state_before_preempt = SLOT_STATE_IDLE;
    std::vector<uint8_t> preempt_state_tgt;
    std::vector<uint8_t> preempt_state_dft;

    bool preempt_is_out() const {
        return state == SLOT_STATE_PARKED;
    }
    int32_t              n_preempt      = 0;   // times the CURRENT task has been preempted
    int32_t              n_recompute    = 0;  // of which recompute parks
    int32_t              n_ctx_shift    = 0;  // a slot cycling through shifts is at the pool's limit
    int32_t              n_preempt_fail = 0;   // consecutive failed restores
    int64_t              t_preempt_us   = 0;
    bool                 preempt_rotation_refused = false;
    bool                 preempt_hold_logged      = false;
    bool                 preempt_passes           = false;  // runs although an older request is parked, see preempt_can_pass()
    int64_t              t_wait_us                = 0;     // since when the prompt gets no rows because others fill the batch, 0 = it gets some
    bool                 wait_notified            = false; // and its stream was told
    int64_t              preempt_rank             = -1;     // fcfs resume order once rotated out, -1 = by arrival

    // [TAG_PREEMPT] The prompt cache may hold a chat this request goes on with, but there was no room for it yet: it is loaded when the request starts.
    bool                 prompt_load_later = false;
    // LLAMA_SERVER_CACHE_WAIT: until when this request waits for the task cache_wait_task, in us. 0 = not yet, -1 = has waited
    int64_t              cache_wait_until  = 0;
    int                  cache_wait_task   = -1;

    // [TAG_PREEMPT] What a swap park saved, checked on restore: the task it belongs to and the end of its positions.
    int32_t              preempt_task_id   = -1;
    llama_pos            preempt_pos_end   = -1;
    bool                 preempt_bad_state = false;  // the restore did not match the park: the request is failed, not retried

    // [TAG_PREEMPT] Last budget refusal: tokens, held capacity and RAM in use then; -1 when none.
    mutable int32_t      preempt_refused_n    = -1;
    mutable size_t       preempt_refused_held = 0;
    mutable size_t       preempt_refused_used = 0;

    // [TAG_PREEMPT] Service since the last resume, so two slots rotating for each other both make progress.
    int64_t              t_preempt_resume_us = 0;
    int32_t              n_gen_resume        = 0;

    void preempt_mark_resumed() {
        t_preempt_resume_us = ggml_time_us();
        n_gen_resume        = (int32_t) stats.n_gen;
    }

    // [TAG_PREEMPT] With --preempt-ram exhausted, a park drops the cells and the resume re-prefills the tokens.
    bool                 preempt_recompute = false;
    bool                 preempt_reprefill = false;
    bool                 backend_sampler   = false;  // see the re-prefill's last token in update_slots
    server_tokens        park_tokens;  // prompt plus generated tokens, for the re-prefill

    size_t preempt_state_size() const {
        return preempt_state_tgt.size() + preempt_state_dft.size();
    }

    void preempt_state_free() {
        // LLAMA_PREEMPT_PARK_KEEP_MIB: the buffers stay warm for the next park (unset: freed as before)
        server_park_pool::instance().give(preempt_state_tgt);
        server_park_pool::instance().give(preempt_state_dft);
    }

    size_t preempt_state_required() const {
        return llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE) +
               (ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0);
    }

    // [TAG_PREEMPT] RAM a park adds beyond what it holds, per buffer: spare target capacity cannot take the draft's state.
    size_t preempt_state_extra() const {
        const size_t need_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t need_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t held_tgt = preempt_state_tgt.size();
        const size_t held_dft = preempt_state_dft.size();

        return (need_tgt > held_tgt ? need_tgt - held_tgt : 0) + (need_dft > held_dft ? need_dft - held_dft : 0);
    }

    // Take the slot out of the next step; the draft is a prediction, so it is dropped with the cells.
    void preempt_detach() {
        // [TAG_PREEMPT] Accepted tokens waiting for a replay after a checkpoint restore are output already decided: keep them, the cells are at the checkpoint.
        if (!spec_is_replay) {
            spec_draft.clear();
            spec_ckpt.clear();
        }
        spec_i_batch.clear();
        spec_tree.clear();
        spec_entropy.clear();

        i_batch = -1;
    }

    bool preempt_resumed() {
        n_preempt_fail = 0;

        state = state_before_preempt;

        preempt_mark_resumed();

        // the per-sequence speculative state stayed live while parked; begin() would reset the draft sampler's random stream

        return true;
    }

    const server_tokens & preempt_input() const {
        return park_tokens.empty() ? task->tokens : park_tokens;
    }

    int32_t preempt_n_input() const {
        return park_tokens.empty() ? (task ? task->n_tokens() : 0) : (int32_t) park_tokens.size();
    }

    // [TAG_PREEMPT] Recompute park: drop the cells, keep the tokens, re-prefill on resume. Sampler and counters are kept, so the stream continues; it is bit-exact only if prefill and decode numerics match.
    bool preempt_save_recompute() {
        preempt_state_free();
        preempt_detach();

        if (state == SLOT_STATE_GENERATING) {
            park_tokens = std::move(prompt.tokens);
            prompt.tokens  = server_tokens();

            prompt.tokens.has_mtmd = park_tokens.has_mtmd;  // the re-prefill pushes the chunk's placeholder back
        }

        prompt_clear();

        state_before_preempt     = state;
        state                    = SLOT_STATE_PARKED;
        t_preempt_us             = ggml_time_us();
        preempt_recompute        = true;
        preempt_rotation_refused = false;

        n_preempt++;
        n_recompute++;

        return true;
    }

    bool preempt_restore_recompute() {
        preempt_recompute = false;
        n_preempt_fail    = 0;

        if (park_tokens.empty()) {
            state = state_before_preempt;  // its prompt was not processed yet, so restart it

            preempt_mark_resumed();

            // The restart skips SLOT_STATE_STARTED, so reset these here or the dropped prefix is counted twice.
            stats.n_prompt_cached    = 0;
            stats.n_prompt_processed = 0;

            return true;
        }

        preempt_reprefill = true;
        state             = SLOT_STATE_PROCESSING_PROMPT;

        return true;
    }

    void preempt_reprefill_done() {
        preempt_reprefill = false;
        park_tokens.clear();

        i_batch = -1;
        state   = SLOT_STATE_GENERATING;

        preempt_mark_resumed();  // a re-prefill is not service

        if (can_speculate()) {
            common_speculative_begin(spec, id, prompt.tokens.get_text_tokens());
        }
    }

    // [TAG_PREEMPT] Copy the target and draft states of the sequence to host RAM, then release its cells.
    bool preempt_save() {
        if (preempt_fail_save()) {
            SLT_ERR(*this, "%s", "failed to allocate the host memory for the preemption state (test knob)\n");
            preempt_state_free();
            return false;
        }

        const size_t size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        // a state always has its header, so 0 is the size query's error return: nothing can be saved, so the cells stay
        if (size_tgt == 0 || (ctx_dft && size_dft == 0)) {
            SLT_ERR(*this, "%s", "could not size the sequence state, so it is not parked to host memory\n");
            preempt_state_free();
            return false;
        }

        try {
            server_park_pool::instance().take(preempt_state_tgt, size_tgt);
            server_park_pool::instance().take(preempt_state_dft, size_dft);
        } catch (const std::bad_alloc & e) {
            SLT_ERR(*this, "failed to allocate %.3f MiB for the preemption state: %s\n",
                    (size_tgt + size_dft) / (1024.0 * 1024.0), e.what());
            preempt_state_free();
            return false;
        }

        if (llama_state_seq_get_data_ext(ctx_tgt, preempt_state_tgt.data(), size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE) != size_tgt) {
            SLT_ERR(*this, "%s", "failed to copy the target sequence out of the KV cache\n");
            preempt_state_free();
            return false;
        }

        if (size_dft > 0 &&
            llama_state_seq_get_data_ext(ctx_dft, preempt_state_dft.data(), size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) != size_dft) {
            SLT_ERR(*this, "%s", "failed to copy the draft sequence out of the KV cache\n");
            preempt_state_free();
            return false;
        }

        preempt_detach();

        if (server_park_pool::instance().enabled()) {
            const auto & pool = server_park_pool::instance();
            SLT_INF(*this, "park buffers: %zu warm / %zu new so far, pool holds %.1f of %.1f MiB (LLAMA_PREEMPT_PARK_KEEP_MIB)\n",
                    pool.n_reused, pool.n_fresh, pool.held_bytes() / (1024.0 * 1024.0), pool.keep_bytes() / (1024.0 * 1024.0));
        }

        preempt_task_id = task ? task->id : -1;
        preempt_pos_end = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id) + 1;

        // prompt.tokens is kept: the resume sizes its request from it.
        mem.seq_rm(id, -1, -1);

        state_before_preempt = state;
        state                = SLOT_STATE_PARKED;
        t_preempt_us         = ggml_time_us();
        preempt_rotation_refused = false;

        n_preempt++;

        return true;
    }

    // [TAG_PREEMPT] Write the parked states back into fresh cells, or start the re-prefill of a recompute park.
    bool preempt_restore() {
        if (preempt_recompute) {
            return preempt_restore_recompute();
        }

        const size_t size_tgt = preempt_state_tgt.size();
        const size_t size_dft = preempt_state_dft.size();

        // the saved bytes belong to the task that was parked; a slot is not handed out while parked, so this is a guard
        if (!task || task->id != preempt_task_id) {
            SLT_ERR(*this, "parked state of task %d does not belong to task %d, not restored\n", preempt_task_id, task ? task->id : -1);
            preempt_bad_state = true;
            return false;
        }

        // target and draft go back together or not at all
        if (llama_state_seq_set_data_ext(ctx_tgt, preempt_state_tgt.data(), size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE) != size_tgt ||
            (size_dft > 0 &&
             llama_state_seq_set_data_ext(ctx_dft, preempt_state_dft.data(), size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) != size_dft)) {
            mem.seq_rm(id, -1, -1);
            n_preempt_fail++;
            return false;
        }

        // the restored cells must end where the parked ones did
        if (const llama_pos pos_end = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id) + 1; pos_end != preempt_pos_end) {
            SLT_ERR(*this, "restored sequence ends at position %d, parked at %d, not restored\n", pos_end, preempt_pos_end);
            mem.seq_rm(id, -1, -1);
            preempt_bad_state = true;
            return false;
        }

        preempt_state_free();

        return preempt_resumed();
    }

    // [TAG_PREEMPT] Rewind prompt.tokens to what the cache holds after a built batch is given up; `sampled` is kept.
    void rewind_to_cache() {
        // With M-RoPE media a position is not a token, so convert before truncating.
        const llama_pos pos_cached = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id) + 1;

        size_t n_cached = pos_cached > 0 ? prompt.tokens.size_up_to_pos(pos_cached) : 0;

        // A cut inside a media chunk drops the whole chunk.
        bool split_chunk = false;

        while (n_cached > 0 && prompt.tokens.pos_next(n_cached) > pos_cached) {
            n_cached--;
            split_chunk = true;
        }

        if (n_cached < (size_t) prompt.n_tokens()) {
            prompt.tokens.keep_first(n_cached);
        }

        if (split_chunk) {
            mem.seq_rm(id, prompt.tokens.pos_next(), -1);
        }

        GGML_ASSERT(prompt.tokens.pos_next() <= pos_cached);

        // The last chunk was marked done when built but never ran.
        if (state == SLOT_STATE_DONE_PROMPT && task && prompt.n_tokens() < preempt_n_input()) {
            state = SLOT_STATE_PROCESSING_PROMPT;
        }

        preempt_detach();
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    // the slot's device argmax for greedy requests (common_gpu_argmax_init): once attached it stays in the context, parked
    // while a request needs the logits on the host, so the graphs keep their topology and no request pays a scheduler re-plan
    llama_sampler_ptr gpu_argmax;
    bool gpu_argmax_on     = false; // attached to ctx_tgt
    bool gpu_argmax_failed = false; // the backend refused it once (no CUDA/ROCm/MUSA output device): not retried
    bool gpu_argmax_inited = false; // llama_set_sampler ran its backend init: the chain cannot be attached again

    // attach (or unpark) the device argmax; false: the logits are read on the host
    bool gpu_argmax_attach() {
        if (gpu_argmax_on) {
            if (llama_set_sampler_parked(ctx_tgt, id, false)) {
                return true;
            }
            gpu_argmax_on = false; // the context no longer has it
        }
        if (gpu_argmax_failed) {
            return false;
        }
        // a sampler chain is initialised for the backend once (llama_sampler_chain_backend_init asserts on a second init):
        // once the context dropped this one (a "backend_sampling" request or a TTS task took the slot's sampler, or the
        // context lost it), attach a new argmax; the context no longer references the old one, so it is freed here.
        // LLAMA_SERVER_ARGMAX_REATTACH=0: re-attach the same chain, as before (aborts the server)
        if (gpu_argmax && gpu_argmax_inited && server_argmax_reattach_new()) {
            gpu_argmax.reset();
            gpu_argmax_inited = false;
        }
        if (!gpu_argmax) {
            gpu_argmax.reset(common_gpu_argmax_init());
        }
        gpu_argmax_inited = gpu_argmax != nullptr;
        gpu_argmax_on = gpu_argmax && llama_set_sampler(ctx_tgt, id, gpu_argmax.get()) && common_gpu_argmax_ok(gpu_argmax.get());
        if (!gpu_argmax_on) {
            llama_set_sampler(ctx_tgt, id, nullptr);
            gpu_argmax_failed = true;
        }
        return gpu_argmax_on;
    }

    // park the device argmax if attached, else detach whatever backend sampler the slot has
    void sampler_park_or_detach() {
        if (gpu_argmax_on) {
            llama_set_sampler_parked(ctx_tgt, id, true);
        } else {
            llama_set_sampler(ctx_tgt, id, nullptr);
        }
    }

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;
        n_progress_sent = -1;

        id_slot_donor  = -1;
        id_task_donor  = -1;
        n_tokens_donor = 0;
        n_tokens_split = -1;
        if (n_lookahead > 0) {
            llama_model_lookahead_clear(llama_get_model(ctx_tgt), id);
            n_lookahead = 0;
        }

        if (can_speculate()) {
            spec_draft.clear();
            spec_i_batch.clear();
            spec_tree.clear();
            spec_entropy.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        preempt_tokens.clear();
        preempt_checkpoints.clear();
        preempt_forks = {};

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        preempt_state_free();
        park_tokens.clear();
        preempt_recompute    = false;
        preempt_reprefill    = false;
        state_before_preempt = SLOT_STATE_IDLE;
        n_preempt            = 0;
        n_recompute          = 0;
        n_preempt_fail       = 0;
        n_ctx_shift          = 0;
        t_preempt_us         = 0;
        t_preempt_resume_us  = 0;
        n_gen_resume         = 0;
        preempt_hold_logged  = false;
        preempt_passes       = false;
        t_wait_us            = 0;
        wait_notified        = false;
        preempt_ckpt_restored = false;
        prompt_load_later    = false;
        cache_wait_until     = 0;
        cache_wait_task      = -1;
        preempt_rank         = -1;
        preempt_refused_n    = -1;
        preempt_task_id      = -1;
        preempt_pos_end      = -1;
        preempt_bad_state    = false;

        sampler_park_or_detach();
        backend_sampler = false;

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch = {};

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        // prompt tokens feed only the penalty and DRY history here (grammar and reasoning budget skip non-generated tokens), so penalize_prompt = false starts that history at the first generated token
        const int n_accept = task->params.sampling.penalize_prompt ? (int) prompt.tokens.size() : 0;

        for (int i = 0; i < n_accept; i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // the spans of a batch are lost when the next one is decoded
        if (!task->pool.span.empty()) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_span(server_batch & batch, int32_t i) const {
        const auto & decision = task->decision;
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, decision.span[i], decision.span_types[decision.span[i] - 1]);
        }
        if (!decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, decision.attn_scope[i]);
        }
        if (!task->pool.span.empty() && task->pool.span[i] != 0) {
            batch.set_span(batch.size() - 1, task->pool.span[i], LLAMA_POOL_SPAN_TYPE_DEFAULT);
        }
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // span ids are per batch, the spans of two tasks would mix
        if (!task->decision.span.empty() || !other_slot.task->decision.span.empty() ||
            !task->pool.span.empty()     || !other_slot.task->pool.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // mirostat and adaptive-p adapt to the token they select themselves, so a drawn draft token would not be exact
    // XTC draws from the seed of the final draw, so its plain replies are not independent draws either: such a chat keeps today's drafts
    bool can_use_tree() const {
        const auto & sp = task->params.sampling;
        return sp.mirostat == 0 && sp.xtc_probability <= 0.0f && std::find(sp.samplers.begin(), sp.samplers.end(), COMMON_SAMPLER_TYPE_ADAPTIVE_P) == sp.samplers.end();
    }

    float spec_entropy_mean() const { // over the last 8 tokens
        const size_t n = std::min<size_t>(spec_entropy.size(), 8);
        float sum = 0.0f;
        for (size_t i = spec_entropy.size() - n; i < spec_entropy.size(); ++i) {
            sum += spec_entropy[i];
        }
        return n > 0 ? sum/n : 0.3f;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    // a sampler that remembers its own draw (Mirostat, adaptive-p) needs matching: greedy drafts, as without probabilistic drafting
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f && !common_sampler_draw_has_history(task->params.sampling);
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        // Only requested probabilities are copied into the final result.
        static const bool skip_unused = [] {
            const char * env = getenv("LLAMA_SERVER_SKIP_UNUSED_PROBS");
            return env == nullptr || std::strcmp(env, "0") != 0;
        }();
        if (!skip_unused || task->params.sampling.n_probs > 0) {
            generated_token_probs.push_back(token);
        }
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (size_t i = 0; i < spec_draft.size(); i++) {
                if (spec_tree.empty()) {
                    add_ok &= batch.add(this->id, spec_draft[i], pos0++, true, false);
                } else {
                    const auto & node = spec_tree.nodes[i + 1];
                    add_ok &= batch.add(this->id, node.id, pos0 + node.depth - 1, true, false);
                    batch.tokens.back().tree_parent = spec_i_batch[node.parent];
                }
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        if (spec_tree.empty()) {
            prompt.tokens.insert(spec_draft); // the path of a tree is added when it is accepted
        }
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            // [TAG_PREEMPT] A parked slot has no cells, so drop the mirror or the next task prefix-matches an empty cache.
            if (preempt_is_out()) {
                SLT_INF(*this, "released while parked: %.3f MiB of host RAM returned%s\n", preempt_state_size() / (1024.0 * 1024.0),
                        preempt_recompute ? " (a recompute park, its tokens dropped)" : "");
                preempt_state_free();
                prompt_clear();
            }

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    // Check only the new bytes. last_nl_pos is the start of the current line, or zero
    // on the first line. Keep the whitespace before a short indent, as in the final reply.
    bool trim_short_indent(size_t piece_size) {
        const size_t min_indent = task->params.n_indent;
        for (size_t i = generated.text.size() - piece_size; i < generated.text.size(); ++i) {
            const char c = generated.text[i];
            if (last_nl_pos > 0 && i - last_nl_pos < min_indent && c != ' ' && c != '\t') {
                // A complete stop may start in held text and end in this piece. Leave
                // it to the usual matcher if it cuts the reply at or before this byte.
                for (const auto & word : task->params.antiprompt) {
                    if (!word.empty() && generated.text.find(word, n_sent_text) <= i) {
                        return false;
                    }
                }
                generated.truncate(i);
                return true;
            }
            if (c == '\n') {
                last_nl_pos = i + 1;
            }
        }
        return false;
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        llama_memory_window_info win;
        if (llama_memory_window_stats(llama_get_memory(ctx_tgt), &win)) {
            SLT_INF(*this,
                    "       KV window = %llu blocks converted, %llu moved to host memory, %llu back (%.1f ms), %llu forced out, %llu tokens without a block, room for %u slots\n",
                    (unsigned long long) win.n_converted, (unsigned long long) win.n_to_host, (unsigned long long) win.n_from_host, win.t_move_ms,
                    (unsigned long long) win.n_forced, (unsigned long long) win.n_uncovered, win.n_seqs);
        }

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",              id},
            {"n_ctx",           n_ctx},
            {"speculative",     can_speculate()},
            {"is_processing",   is_processing()},
            {"is_preempted",    state == SLOT_STATE_PARKED},
            {"n_preempt",       n_preempt},
            {"n_recompute",     n_recompute},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // [TAG_SPEC_FAMILY] the per-sequence state of the speculative decoder goes with the cells: the MTP head pairs the first
    // token of the next batch with the last target row of this sequence (pending_h), so a member that does not get it drafts
    // its first step from a zero or stale row, writes that into its draft cache, and drafts and accepts other tokens than the
    // parent and the same prompt alone. LLAMA_SPEC_FAMILY_STATE=0: not copied
    void copy_spec_state_to(const server_slot & other) const {
        static const bool enabled = [] {
            const char * env = getenv("LLAMA_SPEC_FAMILY_STATE");
            return env == nullptr || atoi(env) != 0;
        }();
        if (!enabled || spec == nullptr || other.spec != spec) {
            return;
        }
        common_speculative_sync(spec);
        std::vector<uint8_t> data;
        if (common_speculative_get_state(spec, id, data)) {
            common_speculative_set_state(spec, other.id, data);
        }
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);
        copy_spec_state_to(other);

        other.prompt = prompt.clone();
    }

    // the other slot continues from the first n_tokens tokens, no data is copied: the cells are shared
    // only for a unified KV cache, see can_share_prompt
    void copy_prefix_to(server_slot & other, int32_t n_tokens, bool exact) {
        mem.seq_rm(other.id, -1, -1);

        other.prompt.tokens = prompt.tokens.clone();
        other.prompt.checkpoints = prompt.checkpoints;
        other.prompt.forks       = prompt.forks;

        if (exact || n_tokens == prompt.n_tokens()) {
            // the receiving slot restores the checkpoint before trimming the KV
            mem.seq_cp(id, other.id, -1, -1);
        } else {
            other.prompt.tokens.keep_first(n_tokens);
            mem.seq_cp(id, other.id, 0, other.prompt.tokens.pos_next());
        }
        // the drafter's last row of the other slot is of its last chat, and the one of this slot is of its last token
        if (server_cache_spec_state()) {
            common_speculative_clear_state(spec, other.id);
            if (n_tokens == prompt.n_tokens()) {
                copy_spec_state_to(other);
            }
        }

        shares_cells       = true;
        other.shares_cells = true;
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);
        copy_spec_state_to(other);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.init_sampler();
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, server_mbatch & cache, size_t idx) {
    if (cache.contains(idx)) {
        return 0;
    }
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mtmd::batch_ptr mbatch(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        if (res == 0) {
            n_added++;
            idx_cur = next_idx;
        }
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    cache = {};
    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    cache = { std::move(mbatch), idx, idx_cur };
    return 0;
}

// LLAMA_SERVER_MEDIA_ROOM=0: a picture or a sound that finds no free cells ends its request, also when idle slots hold them
static bool server_media_make_room() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SERVER_MEDIA_ROOM");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// LLAMA_SERVER_MEDIA_LORA=0: a picture or a sound is read with the adapters of the batch before it
static bool server_media_own_lora() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SERVER_MEDIA_LORA");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// returns 0 on success, 1 if the KV cache has no room
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, server_mbatch & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    const llama_pos pos = slot.prompt.tokens.pos_next();
    struct cb_data_t {
        const server_slot & slot;
        server_media media;
    } data = { slot, { mbatch, chunk.get(), pos, mtmd_decode_use_mrope(mctx) } };

    static mtmd_helper_post_decode_range_callback cb = [](int32_t offset, int32_t n, void * user_data) {
        const auto & data = *static_cast<cb_data_t *>(user_data);
        common_batch batch(data.slot.ctx_tgt);
        const size_t width = llama_model_n_embd_inp(llama_get_model(data.slot.ctx_tgt));
        for (int32_t i = 0; i < n; ++i) {
            data.media.add(batch, offset + i, width, data.slot.id, false);
        }
        try {
            return common_speculative_process(data.slot.spec, batch) ? 0 : 1;
        } catch (const std::exception & e) {
            SLT_ERR(data.slot, "failed to process speculative batch: %s\n", e.what());
            return -1;
        }
    };

    llama_pos new_n_past;
    n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
    return mtmd_helper_decode_batch_chunk(mctx, slot.ctx_tgt, chunk.get(), mbatch.batch.get(), pos, slot.id,
            llama_n_batch(slot.ctx_tgt), &new_n_past, slot.spec ? cb : nullptr, &data);
}

//
// server_context_impl (private implementation)
//

// MTP drafts per verify step when --spec-draft-n-max is not given. The generic default of 3 is slower than 2 on the
// Qwen4-35B-A3B shape (qwen4exp, 256 experts, 2048 wide): its third draft is accepted too rarely to pay for the larger
// verify batch. Other architectures and shapes keep the generic default. LLAMA_SPEC_MTP_SHAPE_DEFAULT=0 turns this off.
static void server_mtp_default_n_max(common_params & params, const llama_model * model) {
    if (params.speculative.draft.n_max_set) {
        return;
    }
    const char * env = getenv("LLAMA_SPEC_MTP_SHAPE_DEFAULT");
    if (env != nullptr && atoi(env) == 0) {
        return;
    }
    char arch[64] = {0};
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 0 || std::string(arch) != "qwen4exp") {
        return;
    }
    char n_expert[32] = {0};
    if (llama_model_meta_val_str(model, "qwen4exp.expert_count", n_expert, sizeof(n_expert)) < 0) {
        return;
    }
    if (atoi(n_expert) != 256 || llama_model_n_embd(model) != 2048) {
        return;
    }
    const int32_t n_max = 2;
    if (params.speculative.draft.n_max != n_max) {
        SRV_INF("MTP drafts %d by default for this model shape (was %d; --spec-draft-n-max sets it, LLAMA_SPEC_MTP_SHAPE_DEFAULT=0 keeps %d)\n",
                n_max, params.speculative.draft.n_max, params.speculative.draft.n_max);
        params.speculative.draft.n_max = n_max;
        params.speculative.draft.n_min = std::min(params.speculative.draft.n_min, n_max);
    }
}

// KV window (--kv-window) with a drafter on Vulkan: attention with several queries, as drafting needs it, is up to 2 times slower
// there than over a q8_0 cache. The whole cache is made in the type of the window instead, never in the smaller type.
// Not on a discrete AMD card: with 2 drafted tokens a call takes 11 to 20% less time there (R9700, Gemma-4-12B, 32K and 100K; Qwen3.5-9B 0 to 13%).
// LLAMA_KV_WINDOW_VULKAN_DRAFT=1 keeps the window.
static void kv_window_check_draft(common_params & params) {
    const auto & types = params.speculative.types;
    const bool drafts = params.speculative.has_dft() ||
        std::any_of(types.begin(), types.end(), [](common_speculative_type t) { return t != COMMON_SPECULATIVE_TYPE_NONE; });
    if (params.kv_window < 0 || !drafts || params.n_gpu_layers == 0 || params.no_kv_offload) {
        return;
    }
    const char * keep = getenv("LLAMA_KV_WINDOW_VULKAN_DRAFT");
    if (keep != nullptr && atoi(keep) != 0) {
        return;
    }
    std::vector<ggml_backend_dev_t> devs = params.devices; // empty: the ones the model loader picks, a null entry ends the list
    if (devs.empty()) {
        // as llama_prepare_model_devices: an integrated GPU only without a discrete one, a card that two backends see only once
        std::vector<ggml_backend_dev_t> igpus;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(dev);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                if (igpus.empty() || reg == ggml_backend_dev_backend_reg(igpus.back())) {
                    igpus.push_back(dev);
                }
            } else if (type == GGML_BACKEND_DEVICE_TYPE_GPU && strcmp(ggml_backend_reg_name(reg), "RPC") != 0) {
                const auto same = [dev](ggml_backend_dev_t other) {
                    ggml_backend_dev_props a, b;
                    ggml_backend_dev_get_props(dev, &a);
                    ggml_backend_dev_get_props(other, &b);
                    return a.device_id != nullptr && b.device_id != nullptr && strcmp(a.device_id, b.device_id) == 0;
                };
                if (std::none_of(devs.begin(), devs.end(), same)) {
                    devs.push_back(dev);
                }
            }
        }
        if (devs.empty()) {
            devs = igpus;
        }
    }
    for (ggml_backend_dev_t dev : devs) {
        ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr || strcmp(ggml_backend_reg_name(reg), "Vulkan") != 0) {
            continue;
        }
        const char * desc = ggml_backend_dev_description(dev);
        if (desc != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU && (strstr(desc, "AMD") != nullptr || strstr(desc, "Radeon") != nullptr)) {
            continue;
        }
        SRV_WRN("KV window off: with a drafter it is slow on Vulkan (%s), the whole cache is made in %s (LLAMA_KV_WINDOW_VULKAN_DRAFT=1 keeps the window)\n",
                ggml_backend_dev_name(dev), ggml_type_name(params.type_kv_window));
        params.kv_window = -1;
        for (ggml_type * type : { &params.cache_type_k, &params.cache_type_v }) {
            if (ggml_row_size(*type, 256) < ggml_row_size(params.type_kv_window, 256)) {
                *type = params.type_kv_window;
            }
        }
        return;
    }
}

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    // its cross attention state is not part of the cached prompt, and it is shared by the slots
    bool is_enc_dec = false;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

    // [TAG_PREEMPT] The first prompt of a request that cannot be served, with its error; false if all pass.
    // Checked up front because a park notice opens the stream with 200, after which a rejection could only be sent in-stream.
    bool tasks_prompt_rejected(const std::vector<server_task> & tasks, json & error) const {
        // only a server that can park opens a stream before the first token; elsewhere the batch builder rejects as before
        if (!preempt_last_resort_possible()) {
            return false;
        }

        std::string msg;
        error_type  type = ERROR_TYPE_SERVER;

        // [TAG_KVU_RSROWS] an n_cmpl family is never parked and each member needs its own recurrent state row at once
        // DO NOT REWORD the message below. Unsloth Studio reads "recurrent state rows in parallel; this server keeps" in the binary and then parks
        // by default; it marks a build with the parking fixes. Builds without them said "at once, but" there, and Studio releases from 2026-12-21
        // on park when they find that text, so it must not come back. Checked by tests/unit/test_studio_parking_marker.py.
        for (const auto & task : tasks) {
            if (preempt_rs_rows > 0 && task.params.n_cmpl > preempt_rs_rows) {
                error = format_error_response(string_format(
                        "n_cmpl = %d needs %d recurrent state rows in parallel; this server keeps %d (--kv-resident-seqs %d), so use n_cmpl <= %d",
                        task.params.n_cmpl, task.params.n_cmpl, preempt_rs_rows, preempt_n_seq_resident, preempt_rs_rows), ERROR_TYPE_INVALID_REQUEST);
                return true;
            }
        }

        for (const auto & task : tasks) {
            if (!task_prompt_rejected(task, msg, type, /* with_sampler */ true)) {
                continue;
            }

            error = format_error_response(msg, type);

            if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
                error["n_prompt_tokens"] = task.n_tokens();
                error["n_ctx"]           = n_ctx_slot();
            }

            return true;
        }

        return false;
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // a new task can wait for a busy slot with the same prompt prefix and copy it, see find_donor()
    bool can_share_prompt = false;

    // the memory has no partial copy: the donor splits its prompt at the end of the shared tokens, see n_tokens_split
    bool share_prompt_exact = false;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    // env: LLAMA_SERVER_CKPT_TAIL_FUSE (default 512, 0 = off)
    // with context checkpoints on, a rest of the prompt of at most this many tokens (and at most n_ubatch) is
    // decoded in one batch instead of being cut at the last user message and 4 tokens before the end.
    // the checkpoint created at the start of that batch then bounds a rollback to the size of the rest
    int ckpt_tail_fuse = 512;

    // env: LLAMA_SERVER_CKPT_FORK_MIN (default 512, 0 = off)
    // a prompt that evaluates at least this many tokens again that it shares with the cached prompt gets a checkpoint where the two part.
    // a client that rewrites what follows a fixed start (e.g. a chat that is compacted) parts there every time and pays for the start once
    // it takes no memory of its own, see server_ckpt_budget (LLAMA_SERVER_CKPT_FORK_RAM_MIB, default 0: MiB that these checkpoints may add)
    int ckpt_fork_min = 512;
    server_ckpt_budget ckpt_budget;

    // see server_ckpt_forks::use_spread
    bool ckpt_spread = true;

    // env: LLAMA_SERVER_CKPT_MIN_SPAN=END[,USER] (default 0 = off)
    // no cut of the prompt for a checkpoint that lies at most END (near the end of the prompt) or USER (at a user message) tokens
    // past the point a later request can restart from without it, see server_ckpt_span
    server_ckpt_span ckpt_span;
    int64_t n_ckpt_span_skip = 0;

    // env: LLAMA_SERVER_CKPT_INCALL (default 0 = off)
    // the prompt tokens past a checkpoint break (the last user message start, 4 + n_ubatch and 4 tokens before the end) stay
    // in the same llama_decode call: the break becomes a ubatch cut (llama_set_batch_cuts), so every ubatch boundary stays
    // where the separate call put it, libllama saves the state at the cut inside the call, and the checkpoint is created
    // from it after the decode with the n_tokens, positions and bytes the separate call would have given it
    bool ckpt_incall = false;

    // LLAMA_ROWS_AHEAD, see llama_set_next_tokens
    const bool rows_ahead = getenv("LLAMA_ROWS_AHEAD") != nullptr && atoi(getenv("LLAMA_ROWS_AHEAD")) != 0;

    // env: LLAMA_PROMPT_ONE_PASS_MIN=<tokens> (default 0 = off), for LLAMA_SERVER_CKPT_INCALL=1, LLAMA_MOE_PROMPT_LEND=1 and a large
    // LLAMA_MOE_LAYER_MAJOR_BATCH: a prompt with at least that many uncached tokens is read in one pass over the layers, a shorter one
    // as without these settings (llama_set_prompt_window): one or two groups of the default n_batch read it, and the memory a larger
    // group borrows costs expert uploads that it does not win back. auto: the default n_batch plus one ubatch. Below that a length that
    // leaves a short ubatch before a checkpoint cut lost up to 15% (Qwen4-35B-A3B, PCIe 3, plans for 16 GB: 5120, and 12 GB: 4608 tokens)
    int32_t one_pass_min    = 0;
    int32_t n_batch_default = 0; // the n_batch without LLAMA_MOE_LAYER_MAJOR_BATCH
    bool    batch_one_pass  = false; // the batch being built holds a prompt of at least one_pass_min tokens
    struct ckpt_incall_cut {
        int32_t idx;      // batch index
        int64_t n_tokens; // prompt position of the cut, the n_tokens of its checkpoint
        bool    create;   // a checkpoint is created at it

        // the draft state at the cut, when the speculative decoding processed the batch in segments (MTP)
        bool               have_dft = false;
        common_state_data  data_dft;
        std::vector<uint8_t> data_spec;
    };
    int32_t                      ckpt_incall_slot = -1; // the slot whose cuts the batch holds, alone in the batch
    std::vector<ckpt_incall_cut> ckpt_incall_cuts;
    size_t                       ckpt_incall_done = 0;  // cuts handled after a decode

    // several chats at once, see server-step-plan.h
    // env: LLAMA_SERVER_WRITE_SHARE (percent, default 0 = off), LLAMA_SPEC_DEPTH_LOAD (default off), LLAMA_SERVER_PROMPT_SHARE (percent, default 0 = off),
    // LLAMA_SERVER_PROMPT_GROUP_SHARED (tokens, default 0 = off)
    server_write_share  write_share;
    server_depth_load   depth_load;
    server_prompt_share prompt_share;
    server_prompt_group prompt_group;
    int32_t plan_n_writers  = 0;  // chats that write in the current step
    int32_t plan_n_draft    = -1; // tokens each of them drafted, -1: not all the same, or the batch also holds a prompt
    int64_t plan_t_start    = 0;

    // env: LLAMA_SERVER_LM_TAIL_MERGE ("1" = on, default off; "2" = also without layer-major prompts, for tests)
    // with layer-major prompts (spilled MoE: one sweep over the host experts per decode call), the checkpoint cut
    // 4 + n_ubatch tokens before the end of the prompt adds one decode call, and so one more expert sweep, for its
    // n_ubatch tokens. When on, that rest stays in the batch and llama_set_ubatch_cut keeps the ubatches of the two
    // calls (the outputs stay bit-identical); the checkpoint 4 tokens before the end is still created, the one at the
    // cut is not. Only for one slot's tokens per batch, no draft or an MTP draft (whose mirror gets the same cut).
    int64_t n_lm_tail_room  = 0;     // tail merges refused for room in the batch (logged, LLAMA_SERVER_LM_TAIL_MERGE)
    bool lm_tail_merge      = false;
    bool lm_tail_merge_any  = false; // "2": also without layer-major prompts (CPU tests of the exactness, no speed gain)
    bool lm_tail_merge_spec = false; // the speculative types read the prompt batch as the target does
    int64_t n_lm_tail_merge = 0;

    int n_empty_consecutive = 0;

    // KV preemption: number of released slots, a paused request retries only after this changes
    uint64_t n_slot_release = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    // --cache-ram auto: the --cache-idle-slots setting asked for, the limit can change on each reload
    bool cache_idle_slots_requested = false;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    // keeps the prompts for the next start, the idle slots included
    void flush_prompt_cache() {
        if (!prompt_cache || !prompt_cache->disk) {
            return;
        }

        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                slot.prompt_save(*prompt_cache);
            }
        }

        prompt_cache->flush_to_disk();
    }

    void destroy() {
        flush_prompt_cache();

        preempt_recompute_logged = false;

        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
            if (prompt_cache && prompt_cache->idle_save) {
                prompt_cache->staged = {};
                common_state_trim();
                idle_save_time = -1;
            }
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;
        kv_window_check_draft(params_base);

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        const std::string media_marker = get_media_marker();
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = media_marker.c_str();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage, also read by --moe-cache-fit as its margin
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && (params_base.fit_params || params_base.moe_cache_fit) && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                // the projector runs in a context of its own: one more backend (cuBLAS handle and workspace) on dev
                                const size_t size_ctx = size + size_t(common_fit_backend_overhead(dev));
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size_ctx / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size_ctx;
                                common_fit_set_sidecar(dev, int64_t(size_ctx));
                                const auto it = mmproj_usage.backend_mem_shareable.find(dev);
                                if (it != mmproj_usage.backend_mem_shareable.end() && common_fit_encoder_worth_sharing(int64_t(it->second))) {
                                    common_fit_set_encoder_compute(dev, int64_t(it->second));
                                }
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model
        // it is created with the target context as its ctx_other below (common_speculative_init_from_params)
        params_base.speculative.draft.ctx_paired = true;

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        const int32_t n_batch_arg = params_base.n_batch;

        llama_init = common_init_from_params(params_base);

        // as common_fit_apply_lm_batch does without LLAMA_MOE_LAYER_MAJOR_BATCH: the largest multiple up to 4096
        n_batch_default = n_batch_arg;
        if (n_batch_arg > 0 && params_base.n_ubatch > 0 && 4096 - 4096 % n_batch_arg >= std::max(n_batch_arg, 2*params_base.n_ubatch)) {
            n_batch_default = 4096 - 4096 % n_batch_arg;
        }

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);

        is_enc_dec = llama_model_has_encoder(model_tgt) && llama_model_has_decoder(model_tgt);
        if (is_enc_dec && params_base.n_parallel != 1) {
            SRV_ERR("%s", "encoder-decoder models only support one slot (-np 1)\n");
            return false;
        }

        try {
            decision.init(model_tgt);
            decision.n_spans_max = llama_n_spans_max(ctx_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        // --fit left a device below its free memory target (fixed context, nothing more to move to system memory): load the
        // projector, then the draft model, on the CPU rather than into the missing memory. LLAMA_FIT_SIDECAR_SPILL=0 keeps them
        const char * spill_env = getenv("LLAMA_FIT_SIDECAR_SPILL");
        if (params_base.fit_params && (spill_env == nullptr || atoi(spill_env) != 0)) {
            for (const common_fit_shortfall & sf : common_fit_last_shortfalls()) {
                int64_t left = sf.deficit;
                const char * dev_name = sf.dev ? ggml_backend_dev_name(sf.dev) : "?";
                if (has_mmproj && mparams.use_gpu) {
                    const auto it = mmproj_usage.backend_mem_usage.find(sf.dev);
                    if (it != mmproj_usage.backend_mem_usage.end()) {
                        mparams.use_gpu = false;
                        left -= int64_t(it->second);
                        SRV_WRN("--fit left %s %.0f MiB below its target: the projector loads on the CPU (LLAMA_FIT_SIDECAR_SPILL=0 to keep it on the GPU)\n",
                            dev_name, sf.deficit / 1048576.0);
                    }
                }
                if (left > 0 && has_draft && sf.extra > 0 && params_base.speculative.draft.n_gpu_layers != 0) {
                    params_base.speculative.draft.n_gpu_layers = 0;
                    left -= sf.extra;
                    SRV_WRN("--fit left %s %.0f MiB below its target: the draft model loads on the CPU (LLAMA_FIT_SIDECAR_SPILL=0 to keep it on the GPU)\n",
                        dev_name, sf.deficit / 1048576.0);
                }
                if (left > 0) {
                    SRV_WRN("%s stays %.0f MiB below its --fit-target: decoding may run out of device memory (lower -c / --fit-ctx or free device memory)\n",
                        dev_name, left / 1048576.0);
                }
            }
        }

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (spec_mtp) {
            server_mtp_default_n_max(params_base, model_tgt);
        }

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            // an encode and a decode are never in flight at the same time here (see yield_to_queue)
            for (const auto & [dev, size] : mmproj_usage.backend_mem_shareable) {
                if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && common_fit_encoder_worth_sharing(int64_t(size))) {
                    mparams.text_ctx = ctx_tgt;
                }
            }
            if (!mparams.use_gpu) {
                mparams.text_ctx = ctx_tgt; // LLAMA_MMPROJ_VISIT
            }
            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        // keep the logits rows of small decodes (generation, draft verification) on the device and read only their top-k:
        // the samplers take the top-k when it settles their candidates, any other reader copies the row on demand
        llama_set_logits_topk(ctx_tgt, 136);

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        // the copy shares the KV cells between 2 slots, and shifting a shared cell would move it for both
        {
            // a part of a sequence can be copied only if all of its cells are kept
            const auto is_exact = [](common_context_seq_rm_type type) {
                return type != COMMON_CONTEXT_SEQ_RM_TYPE_PART;
            };
            share_prompt_exact = is_exact(ctx_tgt_seq_rm_type) || (ctx_dft && is_exact(ctx_dft_seq_rm_type));

            // TODO: test the memory with a bounded rollback (RS), then enable it
            const auto is_supported = [](common_context_seq_rm_type type) {
                return type == COMMON_CONTEXT_SEQ_RM_TYPE_PART || type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
            };

            const char * reason = nullptr;
            if (params_base.n_parallel < 2) {
                reason = "single slot";
            } else if (!params_base.kv_unified) {
                reason = "it needs --kv-unified";
            } else if (params_base.ctx_shift) {
                reason = "not compatible with --context-shift";
            } else if (params_base.n_cache_reuse > 0) {
                reason = "not compatible with --cache-reuse";
            } else if (n_swa > 0) {
                // TODO: the SWA cache reuses a cell only if it has 1 sequence, so the shared cells fill it up
                reason = "not supported with a sliding window, it needs --swa-full";
            } else if (!is_supported(ctx_tgt_seq_rm_type)) {
                reason = "not supported by the memory of this model";
            } else if (ctx_dft && !is_supported(ctx_dft_seq_rm_type)) {
                reason = "not supported by the memory of the draft model";
            } else if (!llama_uses_kv_rows(ctx_tgt)) {
                reason = "the model does not use KV rows";
            } else if (ctx_dft && !llama_uses_kv_rows(ctx_dft)) {
                reason = "the draft model does not use KV rows";
            }

            can_share_prompt = reason == nullptr;
            slot_sched.donor_exact = share_prompt_exact;

            if (can_share_prompt) {
                SRV_INF("prompt sharing between slots is enabled%s\n", share_prompt_exact ? " (copy at the end of the shared tokens only)" : "");
            } else {
                SRV_INF("prompt sharing between slots is disabled: %s\n", reason);
            }
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                n_slot_release++;
                queue_tasks.pop_deferred_tasks(id_slot, /* in_order = */ params_base.preempt_ram_mib != 0);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        // attach every slot's device argmax now and park it, then run the scheduler reserve that asks for here, during
        // the load: otherwise the first greedy request of each slot attaches it, and its decode re-reserves the scheduler
        // (the pinned host compute buffer is freed and allocated again, ~200 ms on a large-vocab model such as gemma-4)
        // GGML_DISABLE_ARGMAX_LOAD_RESERVE=1: attach at the first greedy request, as before
        {
            const char * e = getenv("GGML_DISABLE_ARGMAX_LOAD_RESERVE");
            const bool at_load = (e == nullptr || atoi(e) == 0) && common_gpu_argmax_enabled() &&
                !params_base.embedding && !params_base.sampling.backend_sampling && !has_cap_tts();
            if (at_load) {
                int n_attached = 0;
                for (auto & slot : slots) {
                    if (slot.gpu_argmax_attach()) {
                        slot.sampler_park_or_detach();
                        n_attached++;
                    }
                }
                // also when no slot kept it (no device output): the failed attach asked for a reserve as well
                const int64_t t0 = ggml_time_us();
                llama_sampler_reserve(ctx_tgt);
                SRV_INF("device argmax attached and parked on %d slot(s), scheduler reserve %.1f ms\n",
                        n_attached, (ggml_time_us() - t0) / 1000.0);
            }
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_PASS_PAUSED = getenv("LLAMA_SERVER_PASS_PAUSED");
            slot_sched.pass_paused = LLAMA_SERVER_PASS_PAUSED ? std::max(0, atoi(LLAMA_SERVER_PASS_PAUSED)) : 0;

            if (slot_sched.pass_paused > 0) {
                SRV_WRN("LLAMA_SERVER_PASS_PAUSED = %d: a new request may start while others are paused\n", slot_sched.pass_paused);
            }
        }

        {
            const char * LLAMA_SERVER_PREEMPT_RESUME_ROOM = getenv("LLAMA_SERVER_PREEMPT_RESUME_ROOM");
            preempt_resume_room = LLAMA_SERVER_PREEMPT_RESUME_ROOM ? std::max(0, atoi(LLAMA_SERVER_PREEMPT_RESUME_ROOM)) : 0;
            preempt_resume_room = preempt_resume_room == 1 ? 2048 : preempt_resume_room;

            if (preempt_resume_room > 0) {
                SRV_WRN("LLAMA_SERVER_PREEMPT_RESUME_ROOM = %d: a parked request resumes when each request without a limit has this many tokens left\n", preempt_resume_room);
            }
        }

        {
            const char * LLAMA_SERVER_PREEMPT_EVERY = getenv("LLAMA_SERVER_PREEMPT_EVERY");
            preempt_test_every = LLAMA_SERVER_PREEMPT_EVERY ? atoi(LLAMA_SERVER_PREEMPT_EVERY) : 0;

            if (preempt_test_every > 0) {
                SRV_WRN("LLAMA_SERVER_PREEMPT_EVERY = %d (test knob: preempting every slot every %d tokens)\n",
                        preempt_test_every, preempt_test_every);
            }

            const char * LLAMA_SERVER_PREEMPT_PLANNER = getenv("LLAMA_SERVER_PREEMPT_PLANNER");
            preempt_planner_off = LLAMA_SERVER_PREEMPT_PLANNER && strcmp(LLAMA_SERVER_PREEMPT_PLANNER, "off") == 0;

            if (preempt_planner_off) {
                SRV_WRN("%s", "LLAMA_SERVER_PREEMPT_PLANNER = off (test knob: nothing is parked ahead of the decode, only as a last resort)\n");
            }

            // assigned, not only set: a reload with an attention model after a recurrent one re-enables preemption
            preempt_recurrent = llama_model_is_recurrent(model_tgt);

            if (preempt_recurrent && params_base.preempt_ram_mib != 0) {
                SRV_WRN("%s", "preemption: off, the recurrent cache holds one state per sequence whatever its length, so there is no cell pool to run out of\n");
            }

            // [TAG_PREEMPT] A cache with its own cells per sequence (DeepSeek V4, even when unified): parking one frees nothing another sequence could use.
            preempt_unshared = !preempt_recurrent && llama_get_memory(ctx_tgt) && !llama_memory_shares_cells(llama_get_memory(ctx_tgt));

            if (preempt_unshared && params_base.kv_unified && params_base.preempt_ram_mib != 0) {
                SRV_WRN("%s", "preemption: off, this cache keeps its own cells per sequence even when unified, so parking one frees no room for another\n");
            }

            // [TAG_KVU_RESIDENT] the context sized its SWA windows for this many sequences: the SWA cells are a second pool, and a
            // parked slot comes back only when its window fits there too (LLAMA_KVU_RESIDENT=0 sizes a window per slot again)
            preempt_n_seq_resident = (int32_t) llama_n_seq_resident(ctx_tgt);
            if (preempt_n_seq_resident > 0) {
                if (!preempt_last_resort_possible() || params_base.preempt_ram_mib == 0) {
                    SRV_ERR("--kv-resident-seqs %d needs a shared pool of cells and --preempt-ram to park the other slots\n", preempt_n_seq_resident);
                    return false;
                }
                preempt_swa_cells = std::max(0, llama_swa_n_cells(ctx_tgt, &preempt_swa_window));
                if (preempt_swa_cells > 0) {
                    SRV_INF("preemption: SWA cache of %d cells holds the windows (%d tokens) of %d of %d slots (--kv-resident-seqs); more run while their windows fit, the others are parked in host RAM\n",
                            preempt_swa_cells, preempt_swa_window, preempt_n_seq_resident, (int) slots.size());
                } else if (llama_rs_n_rows(ctx_tgt, nullptr) <= 0) {
                    SRV_INF("preemption: --kv-resident-seqs %d has no effect here (no sliding-window cache smaller than the pool)\n", preempt_n_seq_resident);
                }
            }

            // [TAG_KVU_RSROWS] the recurrent state rows of a hybrid model are sized for the resident sequences too: a third pool, counted in rows
            preempt_rs_rows = preempt_n_seq_resident > 0 ? std::max(0, llama_rs_n_rows(ctx_tgt, nullptr)) : 0;
            if (preempt_rs_rows > 0) {
                SRV_INF("preemption: %d recurrent state rows for %d slots (--kv-resident-seqs); a prompt waits for a free row, the others are parked in host RAM\n",
                        preempt_rs_rows, (int) slots.size());
            }

            // [TAG_PREEMPT] Without --preempt-recompute every park must be a swap, so the number of requests in flight is capped
            // by how many full-size states the budget holds beside one resident; the bound is the whole cache of each context
            // (its memory buffers only: the breakdown's context column also carries a MoE expert cache, which is never parked).
            preempt_full_state = 0;
            for (llama_context * c : { ctx_tgt, ctx_dft }) {
                if (c != nullptr) {
                    preempt_full_state += llama_memory_size_bytes_full(c);
                }
            }

            if (params_base.preempt_ram_mib > 0 && !params_base.preempt_recompute && preempt_full_state > 0) {
                SRV_INF("preemption: swap parks only (--preempt-recompute is off); one full-size state is %.1f MiB, so up to %d requests run at once\n",
                        preempt_full_state / (1024.0 * 1024.0), preempt_max_active());
            }

            // a parked request goes on later than a paused one would: count less for a new request that may pass it
            if (slot_sched.pass_paused == 1 && preempt_last_resort_possible()) {
                slot_sched.pass_paused = 256;
                SRV_INF("LLAMA_SERVER_PASS_PAUSED: requests are parked, %d tokens are counted for a reply without a limit\n", slot_sched.pass_paused);
            }

            // [TAG_PREEMPT] With --preempt-ram the planner parks ahead of the decode and its last resort handles a full cache, so the
            // decode-time pause of --kv-unified-preempt is turned off: both would pick victims among the same slots. Without --preempt-ram
            // (the default) the pause and recompute of --kv-unified-preempt is unchanged.
            if (params_base.kv_unified_preempt && preempt_last_resort_possible()) {
                SRV_INF("%s", "preemption: --preempt-ram parks slots, so the pause and recompute of --kv-unified-preempt is off\n");
                params_base.kv_unified_preempt = false;
            }

            // A paused request resumes when enough of the others end, and no request starts before that. With context shift a request
            // without a limit never ends, so the server would wait for good: there a full cache ends one request, as without the pause.
            // An explicit --kv-unified-preempt is kept.
            if (params_base.kv_unified_preempt && params_base.kv_unified && params_base.ctx_shift && slots.size() >= 2) {
                if (params_base.kv_unified_preempt_set) {
                    SRV_WRN("%s", "--kv-unified-preempt with context shift: a paused request and all new ones can wait forever\n");
                } else {
                    SRV_INF("%s", "context shift is on, so a full KV cache does not pause requests (--kv-unified-preempt turns the pause on)\n");
                    params_base.kv_unified_preempt = false;
                }
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }

            const char * LLAMA_SERVER_CKPT_TAIL_FUSE = getenv("LLAMA_SERVER_CKPT_TAIL_FUSE");
            if (LLAMA_SERVER_CKPT_TAIL_FUSE) {
                ckpt_tail_fuse = std::max(0, atoi(LLAMA_SERVER_CKPT_TAIL_FUSE));
                SRV_WRN("LLAMA_SERVER_CKPT_TAIL_FUSE = %d\n", ckpt_tail_fuse);
            }

            const char * LLAMA_SERVER_CKPT_FORK_MIN = getenv("LLAMA_SERVER_CKPT_FORK_MIN");
            ckpt_fork_min = LLAMA_SERVER_CKPT_FORK_MIN ? atoi(LLAMA_SERVER_CKPT_FORK_MIN) : ckpt_fork_min;

            const char * LLAMA_SERVER_CKPT_FORK_RAM_MIB = getenv("LLAMA_SERVER_CKPT_FORK_RAM_MIB");
            ckpt_budget.extra = LLAMA_SERVER_CKPT_FORK_RAM_MIB ? (size_t) std::max(0, atoi(LLAMA_SERVER_CKPT_FORK_RAM_MIB)) << 20 : 0;

            ckpt_spread = server_ckpt_forks::use_spread(params_base.n_ctx_checkpoints, getenv("LLAMA_SERVER_CKPT_SPREAD"));

            ckpt_span = server_ckpt_span::parse(getenv("LLAMA_SERVER_CKPT_MIN_SPAN"));
            if (ckpt_span.enabled()) {
                SRV_WRN("LLAMA_SERVER_CKPT_MIN_SPAN = %d,%d\n", ckpt_span.n_end, ckpt_span.n_user);
            }

            const char * LLAMA_SERVER_CKPT_INCALL = getenv("LLAMA_SERVER_CKPT_INCALL");
            if (LLAMA_SERVER_CKPT_INCALL && atoi(LLAMA_SERVER_CKPT_INCALL) != 0) {
                ckpt_incall = true;
                SRV_WRN("%s", "LLAMA_SERVER_CKPT_INCALL = 1: checkpoint breaks become ubatch cuts inside the call\n");
            }
            // the model's graph depends on where a call ends (llama_supports_batch_cuts): the checkpoints keep the separate calls
            if (ckpt_incall && !llama_supports_batch_cuts(ctx_tgt)) {
                ckpt_incall = false;
                SRV_WRN("%s", "LLAMA_SERVER_CKPT_INCALL: off, the model's graph depends on where a call ends (llama_supports_batch_cuts)\n");
            }

            const char * LLAMA_PROMPT_ONE_PASS_MIN = getenv("LLAMA_PROMPT_ONE_PASS_MIN");
            one_pass_min = LLAMA_PROMPT_ONE_PASS_MIN ? std::max(0, atoi(LLAMA_PROMPT_ONE_PASS_MIN)) : 0;
            if (LLAMA_PROMPT_ONE_PASS_MIN && strcmp(LLAMA_PROMPT_ONE_PASS_MIN, "auto") == 0) {
                // one ubatch more than the default batch leaves the prompt's last pieces outside the group: slower than today
                one_pass_min = n_batch_default + 2*(int32_t) llama_n_ubatch(ctx_tgt);
            }
            if (one_pass_min > 0) {
                // the h_nextn rows that stay allocated cover the default batches
                llama_set_prompt_window(ctx_tgt, n_batch_default);
                SRV_WRN("LLAMA_PROMPT_ONE_PASS_MIN = %d: shorter prompts keep n_batch %d and the separate checkpoint calls\n", one_pass_min, n_batch_default);
            }

            // these plan the steps of several chats: nothing to do with one slot, or when prompts wait for the writing chats anyway
            if (slots.size() > 1 && params_base.cont_batching) {
                write_share.pct = server_write_share::parse(getenv("LLAMA_SERVER_WRITE_SHARE"));
                if (write_share.pct > 0) {
                    SRV_WRN("LLAMA_SERVER_WRITE_SHARE = %d: writing chats keep %d%% of the time while a long prompt is read\n", write_share.pct, write_share.pct);
                }
                prompt_share.pct = server_prompt_share::parse(getenv("LLAMA_SERVER_PROMPT_SHARE"));
                if (prompt_share.pct > 0) {
                    SRV_WRN("LLAMA_SERVER_PROMPT_SHARE = %d: a short prompt goes ahead of a long one, a longer one that waits gets %d%% of the steps\n", prompt_share.pct, prompt_share.pct);
                }
                prompt_group.n_shared = server_prompt_group::parse(getenv("LLAMA_SERVER_PROMPT_GROUP_SHARED"), llama_n_ubatch(ctx_tgt));
                if (prompt_group.n_shared > 0) {
                    SRV_WRN("LLAMA_SERVER_PROMPT_GROUP_SHARED = %d: prompts are read in batches of at most %d tokens while another chat writes, else %d\n",
                            prompt_group.n_shared, std::min(prompt_group.n_shared, (int32_t) llama_n_batch(ctx_tgt)), (int32_t) llama_n_batch(ctx_tgt));
                    if (one_pass_min == 0 && prompt_group.n_shared < (int32_t) llama_n_batch(ctx_tgt)) {
                        // as above: the h_nextn rows that stay allocated cover the smaller batches
                        llama_set_prompt_window(ctx_tgt, prompt_group.n_shared);
                    }
                }
            }
            if (slots.size() > 1 && spec) {
                const bool model_draft = std::any_of(params_base.speculative.types.begin(), params_base.speculative.types.end(), common_speculative_is_model_draft);
                depth_load.init(getenv("LLAMA_SPEC_DEPTH_LOAD"), model_draft ? params_base.speculative.draft.n_max : 0);
                if (depth_load.on) {
                    SRV_WRN("LLAMA_SPEC_DEPTH_LOAD = %s: the length of the model drafts (%d) follows the number of writing chats\n",
                            getenv("LLAMA_SPEC_DEPTH_LOAD"), depth_load.n_max);
                }
            }

            const char * LLAMA_SERVER_LM_TAIL_MERGE = getenv("LLAMA_SERVER_LM_TAIL_MERGE");
            lm_tail_merge_any = LLAMA_SERVER_LM_TAIL_MERGE != nullptr && strcmp(LLAMA_SERVER_LM_TAIL_MERGE, "2") == 0;
            lm_tail_merge = lm_tail_merge_any || (LLAMA_SERVER_LM_TAIL_MERGE != nullptr && strcmp(LLAMA_SERVER_LM_TAIL_MERGE, "1") == 0);
            lm_tail_merge_spec = true;
            for (const auto t : params_base.speculative.types) {
                lm_tail_merge_spec &= t == COMMON_SPECULATIVE_TYPE_NONE || t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
            }
            if (lm_tail_merge) {
                SRV_INF("LLAMA_SERVER_LM_TAIL_MERGE = %d (layer-major prompts %s, speculative types %s)\n", lm_tail_merge_any ? 2 : 1,
                        llama_layer_major_prompts(ctx_tgt) ? "on" : "off", lm_tail_merge_spec ? "supported" : "not supported: off");
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        // --cache-ram auto: size the prompt cache from the host RAM left after the model and the context are loaded
        if (params_base.cache_ram_auto && decision.type == COMMON_DECISION_TYPE_NONE) {
            if (!is_resume) {
                cache_idle_slots_requested = params_base.cache_idle_slots;
            } else {
                // free the states of the old cache before RAM is sampled, the new limit must not count the cache it replaces
                prompt_cache.reset();
            }
            // mmap-ed weights sit in the page cache, which counts as available but has to stay resident, so they are not free room for the cache (weights read into host buffers already are not available)
            auto mmap_host_weights = [&](llama_context * ctx, const llama_model * model) {
                int64_t bytes = 0;
                if (ctx != nullptr && model != nullptr && server_model_uses_mmap(model, params_base.load_mode)) {
                    for (const auto & row : common_memory_breakdown_rows(ctx)) {
                        if (row.kind == common_memory_breakdown_row::HOST) {
                            bytes += (int64_t) row.model;
                        }
                    }
                }
                return bytes;
            };
            int64_t host_weights = mmap_host_weights(ctx_tgt, model_tgt);
            // a separate draft model maps its own file; an MTP draft context runs on the target model, whose weights are counted already
            if (model_dft != nullptr && model_dft != model_tgt) {
                host_weights += mmap_host_weights(ctx_dft, model_dft);
            }
            const server_host_memory mem = server_get_host_memory(host_weights);
            params_base.cache_ram_mib = server_cache_ram_auto_mib(mem.avail, mem.total);
            SRV_INF("--cache-ram auto: prompt cache size limit %d MiB (host RAM: %" PRId64 " MiB available, %" PRId64 " MiB total, %" PRId64 " MiB of mmap-ed weights, taken off the available figure on Linux only)\n",
                    params_base.cache_ram_mib,
                    mem.avail < 0 ? (int64_t) -1 : mem.avail / (1024 * 1024),
                    mem.total < 0 ? (int64_t) -1 : mem.total / (1024 * 1024),
                    host_weights / (1024 * 1024));
            if (is_resume) {
                server_cache_ram_auto_reload(prompt_cache, params_base.cache_idle_slots, cache_idle_slots_requested, params_base.cache_ram_mib);
            }
        }

        common_state_set_files({ params_base.model.path, params_base.speculative.draft.mparams.path });

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
            prompt_cache->only_ckpt = n_swa > 0 || ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
            prompt_cache->n_swa     = n_swa_reuse;
            if (prompt_cache->idle_save) {
                SRV_INF("%s", "idle save: whole buffers count against --cache-ram, states that are split over devices are read in whole rows (LLAMA_SERVER_IDLE_SAVE)\n");
            }

            if (!params_base.cache_disk_path.empty()) {
                const size_t limit_size = 1024ull*1024ull*(params_base.cache_disk_max_size_mib < 0 ? 0 : params_base.cache_disk_max_size_mib);

                SRV_WRN("%s", "--cache-disk is experimental, its behavior and file format can change in the future\n");

                const auto id_tgt = llama_state_seq_compat_id(ctx_tgt);
                const auto id_dft = ctx_dft ? std::optional<uint64_t>(llama_state_seq_compat_id(ctx_dft)) : std::nullopt;
                prompt_cache->disk = std::make_unique<server_prompt_cache_disk>(
                        params_base.cache_disk_path, server_prompt_cache_disk_compat(params_base, id_tgt, id_dft), limit_size, mctx != nullptr);
                prompt_cache->disk->min_tokens = params_base.cache_disk_min_tokens;
                prompt_cache->disk->lora       = params_base.lora_adapters;
            }
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");

            if (!params_base.cache_disk_path.empty()) {
                SRV_WRN("%s", "--cache-disk needs the prompt cache, it is ignored\n");
            }
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        // all buffers are allocated: a table that stayed on disk may use what is left of the RAM (LLAMA_LAZY_READ_ONCE)
        llama_model_lookahead_read_once(model_tgt);

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_yield_accepts([](const server_task & task) {
            return task_allowed_while_yielding(task);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema,
                /* prompt_hints          */ params_base.prompt_hints,
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        for (const server_slot & slot : slots) {
            server_slot_info info = { slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt, slot.n_ctx };

            info.is_running = slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT || slot.state == SLOT_STATE_GENERATING;
            info.is_paused = slot.state == SLOT_STATE_PREEMPTED;
            info.is_alora = lora_all_alora(slot.lora);
            info.is_text_only = slot.prompt.tokens.n_media() == 0;
            info.audio_wait = slot.audio_wait;
            info.preempt_epoch = slot.preempt_epoch;
            info.n_preempt_tokens = (int32_t) slot.preempt_tokens.size();

            res.push_back(info);
        }
        return res;
    }

    // the tasks that can give or take the start of a prompt
    static bool can_share_task(const server_task & task) {
        return (task.type == SERVER_TASK_TYPE_COMPLETION || task.type == SERVER_TASK_TYPE_INFILL)
            && !task.is_parent()
            && !task.is_child()
            && !task.is_stateless()
            && task.params.cache_prompt
            && task.n_tokens_shared == 0;
    }

    // a busy slot that the task can copy the start of its prompt from, call after the prompt cache update
    server_slot_donor find_donor(const server_slot & slot, const server_task & task) {
        if (!can_share_prompt || !can_share_task(task)) {
            return {};
        }

        // the state is only valid for the same adapters, see launch_slot_with_task()
        const auto task_loras = get_task_lora(task);
        if (lora_all_alora(task_loras)) {
            return {};
        }

        // [TAG_KVU_RSROWS] the copy shares the donor's recurrent state row, and the slot needs one of its own at once. While it waits it can also
        // hold the row its donor waits for. The row gate knows neither, so with fewer rows than slots each prompt is processed on its own.
        if (preempt_rs_rows > 0) {
            return {};
        }

        // [TAG_PREEMPT] every gate makes a request wait for older ones only. A task that was deferred can start behind a newer one: as its donor,
        // the newer one would wait for this task and this task for it, for ever. So with parks only an older request is a donor.
        const bool older_only = params_base.preempt_ram_mib != 0;

        auto infos = get_slot_infos();
        for (size_t i = 0; i < infos.size(); i++) {
            const server_slot & other = slots[i];
            // [TAG_PREEMPT] a parked slot keeps its tokens but holds no cells to share
            infos[i].can_donate = other.is_processing() && !other.preempt_is_out()
                && (!older_only || other.task->id < task.id)
                && other.task->type == task.type
                && can_share_task(*other.task)
                && are_lora_equal(other.lora, task_loras);

            const bool is_started = other.state != SLOT_STATE_IDLE && other.state != SLOT_STATE_WAIT_OTHER && other.state != SLOT_STATE_STARTED;
            infos[i].n_task_done = is_started ? other.prompt.n_tokens() : -1;
        }

        // the cached tokens are kept only if the adapters do not change
        const int32_t n_have = are_lora_equal(slot.lora, task_loras) ? slot.prompt.get_shareable_prefix(task.tokens, share_prompt_exact) : 0;

        return slot_sched.select_donor(infos, task, slot.id, n_have);
    }

    // start the slots that wait for a donor, with the start of the prompt copied from it if possible
    // call only when no token is pending in the batch: the copy takes the cells that exist now
    void start_waiting_slots() {
        for (auto & slot : slots) {
            slot.n_tokens_split = -1;
        }

        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_WAIT_OTHER || slot.id_slot_donor == -1) {
                continue;
            }

            server_slot & donor = *get_slot_by_id(slot.id_slot_donor);

            // [TAG_PREEMPT] a donor parked meanwhile has no cells: the slot starts from what it has instead of taking tokens without their cells
            const bool same_task = donor.is_processing() && !donor.preempt_is_out() && donor.task->id == slot.id_task_donor;
            const bool is_pending = same_task &&
                (donor.state == SLOT_STATE_WAIT_OTHER || donor.state == SLOT_STATE_STARTED || donor.state == SLOT_STATE_PROCESSING_PROMPT);

            const int32_t n_donor = same_task && are_lora_equal(donor.lora, slot.lora)
                ? donor.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact) : 0;

            const bool past_split = donor.state == SLOT_STATE_PROCESSING_PROMPT && donor.prompt.n_tokens() > slot.n_tokens_donor;
            if (is_pending && n_donor < slot.n_tokens_donor && !past_split) {
                // the nearest split first, the donor goes on to the next one after the copy
                if (share_prompt_exact && (donor.n_tokens_split == -1 || donor.n_tokens_split > slot.n_tokens_donor)) {
                    donor.n_tokens_split = slot.n_tokens_donor;
                }
                continue;
            }

            const int32_t n_have = slot.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact);

            if (n_donor > n_have) {
                SLT_INF(slot, "copying the first %d tokens of the prompt from slot %d (n_have = %d, n_wait = %d)\n", n_donor, donor.id, n_have, slot.n_tokens_donor);
                SLT_DBG(slot, "%s", "__TEST_TAG_SHARE_PROMPT__\n");

                donor.copy_prefix_to(slot, n_donor, share_prompt_exact);
            } else {
                SLT_WRN(slot, "nothing to copy from slot %d (n_donor = %d, n_have = %d, n_wait = %d)\n", donor.id, n_donor, n_have, slot.n_tokens_donor);
            }

            slot.id_slot_donor  = -1;
            slot.id_task_donor  = -1;
            slot.n_tokens_donor = 0;

            slot.state = SLOT_STATE_STARTED;
        }
    }

    // save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
    // need_cells = false: a chat that the cache does not take (--cache-ram or the RAM of the system is too small for it, or the only other chat would have to go) stays in its slot, its cells are taken when a prompt needs them (try_clear_idle_slots)
    // next: the slot that has just got a request. Every batch of its prompt goes over the cells of the chats that stay, so with much to read the oldest chat
    // goes from the cache instead. A chat that the cache cannot take at all stays also then: its next message would read all of it again
    void cache_idle_slots(int32_t id_slot_keep = -1, bool need_cells = true, const server_slot * next = nullptr) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        const bool can_stay  = !need_cells && ckpt_ram_keep > 0;
        const bool much_next = params_base.kv_unified && next != nullptr && n_tokens_to_read(*next) > server_prompt_cache::n_short;

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing()) {
                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                prompt_cache->refused  = false;
                prompt_cache->can_stay = can_stay;
                prompt_cache->n_stay   = much_next ? 0 : params_base.kv_unified ? 1 : SIZE_MAX;
                if (save_prompt(slot)) {
                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    prompt_cache->update();
                }
                prompt_cache->can_stay = false;

                if (can_stay && prompt_cache->refused) {
                    continue;
                }

                if (params_base.kv_unified) {
                    // [TAG_IDLE_SLOT_CLEAR]
                    slot.prompt_clear();
                }
            }
        }
    }

    // the tokens of the request that are neither in the slot nor come from another one or from the prompt cache
    int32_t n_tokens_to_read(const server_slot & slot) const {
        if (!slot.task) {
            return 0;
        }
        if (slot.prompt_load_later && prompt_cache->has_better(slot.prompt, slot.task->tokens, slot.lora, slot.n_ctx)) {
            return 0;
        }
        const int n_reused = prompt_cache->n_reused(slot.prompt, slot.task->tokens, (int) slot.prompt.tokens.get_common_prefix(slot.task->tokens));
        return slot.task->n_tokens() - std::max<int32_t>(slot.n_tokens_donor, n_reused);
    }

    // whether the prompt cache takes the state of the slot without giving up another chat, and the RAM of the system has room for it
    bool prompt_cache_has_free_room(const server_slot & slot) {
        const size_t size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        return server_host_ram_missing(size_tgt + size_dft) <= 0 && prompt_cache->make_idle_room(slot.prompt, server_prompt_data::size_of(size_tgt, size_dft, 0));
    }

    // SPDX-SnippetBegin
    // Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
    // SPDX-License-Identifier: AGPL-3.0-only
    // SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
    // The idle slots are saved and cleared when a task starts. A saved prompt that the task continues was restored before that, so its cells came after
    // those of the idle chats. These went a moment later, and every step of the new chat read the empty cells before it. So the idle slots go first, if
    // all of them fit into the prompt cache and into the RAM next to what is in it: no saved chat is lost for it.
    // LLAMA_SERVER_CACHE_IDLE_FIRST=0: after the restore, as before
    void cache_idle_slots_first(const server_slot & slot, const server_task & task, const std::vector<common_adapter_lora_info> & lora) {
        static const bool enabled = [] {
            const char * env = getenv("LLAMA_SERVER_CACHE_IDLE_FIRST");
            return env == nullptr || atoi(env) != 0;
        }();
        if (!enabled || !params_base.kv_unified || !params_base.cache_idle_slots ||
                !prompt_cache->has_better(slot.prompt, task.tokens, lora, slot.n_ctx)) {
            return;
        }

        size_t size       = 0;
        size_t size_ckpts = 0;
        size_t n_tokens   = 0;
        for (const auto & other : slots) {
            if (other.id != slot.id && !other.is_processing() && other.prompt.n_tokens() > 0) {
                size     += other.preempt_state_required();
                n_tokens += other.prompt.n_tokens();
                for (const auto & ckpt : other.prompt.checkpoints) {
                    size_ckpts += ckpt->size();
                }
            }
        }
        if (n_tokens == 0 || !prompt_cache->fits_beside(size, size_ckpts, n_tokens)) {
            return;
        }

        cache_idle_slots(slot.id, /*need_cells =*/ false);
    }
    // SPDX-SnippetEnd

    // call only when the task is sure to launch on the slot
    void update_prompt_cache(server_slot & slot, const server_task & task) {
        SRV_TRC("%s", "updating prompt cache\n");

        const int64_t t_start = ggml_time_us();

        // LLAMA_SERVER_CACHE_KEEP_NEXT: the slot's prompt is saved before the task's best cached prompt is restored,
        // and making room for the save evicted the oldest entry first. with --cache-ram near one long state, a short
        // request between two agent turns pushed out the state the next turn was about to restore.
        if (prompt_cache->keep_next || prompt_cache->ckpt_keep > 0) {
            int lcp = 0;
            float f_keep = -1.0f;
            const auto it_next = prompt_cache->find_better(slot.prompt, task.tokens, get_task_lora(task), lcp, f_keep);
            prompt_cache->keep = it_next != prompt_cache->states.cend() ? &*it_next : nullptr;
        }

        // the entry the task restores also stays when the system is short of RAM
        const auto lora_next = get_task_lora(task);
        prompt_cache->next_tokens = &task.tokens;
        prompt_cache->next_lora   = &lora_next;

        save_prompt(slot, &task.tokens);

        prompt_cache->next_tokens = nullptr;
        prompt_cache->next_lora   = nullptr;
        prompt_cache->keep = nullptr;

        const auto lora = get_task_lora(task);

        cache_idle_slots_first(slot, task, lora);

        slot.prompt_load_later = false;

        // [TAG_KVU_RSROWS] without a free recurrent state row the restore can only fail, after the cells of the whole chat were taken and wiped again
        const bool is_better = preempt_rs_rows > 0 && prompt_cache->has_better(slot.prompt, task.tokens, lora, slot.n_ctx);
        if (is_better && !preempt_rs_free(slot) && preempt_rs_free(slot, /*without_idle =*/ true) && params_base.kv_unified) {
            cache_idle_slots(slot.id);
        }

        if (is_better && !preempt_rs_free(slot)) {
            SLT_INF(slot, "%s", "no recurrent state row is free: the saved chat is loaded when the request starts\n");

            slot.prompt_clear();
            slot.prompt_load_later = true;
        } else if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
            slot.prompt_clear();

            // [TAG_PREEMPT] with parks the request can wait for its cells or its recurrent state row: the saved chat is loaded then
            slot.prompt_load_later = params_base.preempt_ram_mib != 0;

            // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
            // the cache entry is kept on failure, so free those slots and retry once
            if (params_base.kv_unified && params_base.cache_idle_slots) {
                cache_idle_slots(slot.id);

                SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");

                if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
                    slot.prompt_clear();
                } else {
                    slot.prompt_load_later = false;
                }
            }
        }

        prompt_cache->update();

        SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
    }

    // kill switch: restore erroring every slot on a full KV cache
    // cells the KV has or can get: less than n_ctx while KV lending cannot grow it for want of device memory
    int32_t kv_cells_now() const {
        const int32_t n_stuck = (int32_t) llama_kv_lend_stuck_cells(ctx_tgt);
        return n_stuck > 0 ? std::min(n_ctx, n_stuck) : n_ctx;
    }

    // what a request ended for want of cells is told
    std::string kv_full_error() const {
        if (const uint32_t n_stuck = llama_kv_lend_stuck_cells(ctx_tgt); n_stuck > 0) {
            return string_format("Not enough free device memory to grow the KV cache past %u tokens. Close other programs that use the GPU "
                    "and try again, or start a shorter chat.", n_stuck);
        }

        return "Context size has been exceeded.";
    }

    static bool kv_full_abort_all() {
        static const bool v = [] {
            const char * e = getenv("LLAMA_SERVER_KV_FULL_ABORT_ALL");
            return e != nullptr && atoi(e) != 0;
        }();
        return v;
    }

    // a ret == 1 decode committed nothing, so dropping the largest slot's undecoded entries lets the rest continue
    bool terminate_one_slot(int32_t off, const std::string & reason) {
        server_slot * victim = nullptr;
        int n_processing = 0;
        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                continue;
            }
            n_processing++;
            if (victim == nullptr || slot.prompt.n_tokens() > victim->prompt.n_tokens()) {
                victim = &slot;
            }
        }
        if (n_processing < 2) {
            return false;
        }

        SRV_WRN("terminating slot %d (%d tokens) to free space, %d other slot(s) continue\n",
                victim->id, victim->prompt.n_tokens(), n_processing - 1);

        send_error(*victim, reason);
        victim->release();
        victim->prompt_clear();
        victim->i_batch = -1;
        victim->spec_draft.clear();
        victim->spec_i_batch.clear();
        victim->spec_tree.clear();

        // removed entries' embd rows can stay: rows are addressed through i_embd
        std::vector<int32_t> remap(batch.tokens.size(), -1);
        std::vector<server_batch::token> kept;
        kept.reserve(batch.tokens.size());
        for (int32_t i = 0; i < (int32_t) batch.tokens.size(); i++) {
            if (i >= off && batch.tokens[i].id_slot == victim->id) {
                continue;
            }
            remap[i] = (int32_t) kept.size();
            kept.push_back(batch.tokens[i]);
        }
        batch.tokens = std::move(kept);

        // idle slots can keep a stale index from an earlier, larger batch
        auto remap_idx = [&](int32_t & i) {
            i = i >= 0 && i < (int32_t) remap.size() ? remap[i] : -1;
        };
        for (auto & slot : slots) {
            remap_idx(slot.i_batch);
            for (auto & i : slot.spec_i_batch) {
                remap_idx(i);
            }
        }

        return true;
    }

    // a picture or a sound that is longer than a batch: idle slots give the cells for all of it before its first part is read,
    // see can_reread_media()
    void make_media_room(const mtmd_input_chunk * chunk) {
        const int32_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
        if (!server_media_make_room() || !params_base.kv_unified || n_tokens <= (int32_t) llama_n_batch(ctx_tgt)) {
            return;
        }
        while (true) {
            const int32_t n_used = preempt_kv_cells(nullptr);
            if (n_used < 0 || (int64_t) n_used + n_tokens <= (int64_t) llama_n_ctx(ctx_tgt) || !try_clear_idle_slots()) {
                return;
            }
            SRV_WRN("purged an idle slot for a media chunk of %d tokens\n", n_tokens);
        }
    }

    // whether a picture or a sound that begins at pos_media can be read again after an error. If a part of it was read, only a cache that keeps
    // everything can go back: a sliding window has given up cells from before pos_media, a recurrent state and the drafter have moved on
    bool can_reread_media(const server_slot & slot, llama_pos pos_media) const {
        if (llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) < pos_media) {
            return true;
        }
        return ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART && llama_model_n_swa(model_tgt) == 0 && !slot.spec;
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                // the next turn of this chat finds its prompt here, as after a new task that clears the idle slots
                if (params_base.cache_idle_slots && save_prompt(slot)) {
                    prompt_cache->update();
                }

                slot.prompt_clear();

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    // A chat sends the reply back as text. The tokens made of it can differ from the ones that the model wrote (" Schiffs" + "bau" or " Schiffsb" + "au"), then the
    // prompt parts from the cache in the middle of the last reply: the rest of the reply is evaluated again, or the whole chat, if the memory cannot go back
    // (SWA, recurrent) and there is no checkpoint. The text is the same, so the prompt takes the tokens of the cached chat that it shares most text with.
    // LLAMA_SERVER_KEEP_REPLY_TOKENS=0: off
    void take_reply_spelling(server_task & task) const {
        static const bool enabled = [] { const char * e = getenv("LLAMA_SERVER_KEEP_REPLY_TOKENS"); return e == nullptr || atoi(e) != 0; }();

        auto & spans = task.params.message_spans.spans;
        if (!enabled || !task.params.cache_prompt || task.type != SERVER_TASK_TYPE_COMPLETION || spans.empty() || task.is_parent() || task.is_child()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        const auto piece = [&](llama_token id) {
            return llama_vocab_get_attr(vocab, id) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN) ?
                std::string() : common_token_to_piece(vocab, id, false);
        };

        const server_tokens   * cached = nullptr;
        server_tokens::spelling best;
        const auto look = [&](const server_tokens & tokens) {
            auto cur = task.tokens.match_spelling(tokens, piece);
            if (cur.n_match > best.n_match) {
                best   = std::move(cur);
                cached = &tokens;
            }
        };
        for (const auto & slot : slots) {
            look(slot.prompt.tokens);
        }
        if (prompt_cache) {
            for (const auto & state : prompt_cache->states) {
                look(state.prompt.tokens);
            }
            if (prompt_cache->disk) {
                for (const auto & entry : prompt_cache->disk->get_entries()) {
                    look(entry.tokens);
                }
            }
        }
        // a message starts and ends where the template says, no place reaches across: from there on the prompt stays as it is
        for (size_t i = 0; i < best.places.size(); ++i) {
            const auto & p = best.places[i];
            const auto inside = [&](size_t pos) { return pos > p.pos_old && pos < p.pos_old + p.n_old; };
            if (std::any_of(spans.begin(), spans.end(), [&](const auto & span) { return inside(span.pos) || inside(span.pos + span.len); })) {
                best.places.resize(i);
            }
        }
        if (best.places.empty()) {
            return;
        }

        task.tokens.take_spelling(*cached, best);
        for (auto & span : spans) {
            const size_t end = best.moved(span.pos + span.len);
            span.pos = best.moved(span.pos);
            span.len = end - span.pos;
        }
        SRV_TRC("the prompt of task %d takes the tokens that the model wrote at %zu places, the first at n_tokens = %zu of %d (%.2f ms)\n", task.id, best.places.size(), best.places[0].pos,
                task.n_tokens(), (ggml_time_us() - t_start) / 1000.0);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt_clear(); // its cells too: the task can still be refused below, and an idle slot without tokens is never purged
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        slot.prompt.n_system = -1;
        slot.prompt.last_user_pos = task.params.message_spans.last_user_message_pos();
        slot.prompt.last_user_end = task.params.message_spans.last_user_message_end();
        for (const auto & span : task.params.message_spans.spans) {
            if (span.role == COMMON_CHAT_ROLE_USER) {
                slot.prompt.n_system = (int32_t) span.pos;
                break;
            }
        }

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        // a picture or a sound is decoded on its own and leaves no output, so the reply needs a text token behind it: without one the reply would
        // start from the last token of another slot in the batch, or abort the server with an empty batch
        // (only add_prompt_mixed() can end with media). LLAMA_SERVER_MEDIA_LAST=1: not checked
        static const bool media_last_ok = getenv("LLAMA_SERVER_MEDIA_LAST") != nullptr && atoi(getenv("LLAMA_SERVER_MEDIA_LAST")) != 0;
        if (!media_last_ok && !task.tokens.empty() && task.tokens[task.tokens.size() - 1] == LLAMA_TOKEN_NULL && !is_enc_dec &&
                task.type != SERVER_TASK_TYPE_TTS && task.type != SERVER_TASK_TYPE_REALTIME && task.type != SERVER_TASK_TYPE_TRANSCRIBE_RT &&
                !(use_mixed_batch() && !task_can_split(task, ctx_tgt))) {
            send_error(task, "The prompt ends with an image or audio input, add a text after it", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers (the context must not keep a backend sampler of the sampler freed here; the slot's own
        // device argmax stays)
        slot.sampler_park_or_detach();
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                slot.gpu_argmax_on = false;
                slot.backend_sampler = llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else if (!need_pre_sample_logits && task.type != SERVER_TASK_TYPE_TTS &&
                    common_sampler_gpu_argmax_eligible(slot.smpl.get()) && slot.gpu_argmax_attach()) {
                // a greedy chain: take the argmax on the device, and copy one token per output instead of its logits row
                common_sampler_set_gpu_argmax(slot.smpl.get(), true);
            } else if (task.type == SERVER_TASK_TYPE_TTS) {
                slot.gpu_argmax_on = false;
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
                slot.backend_sampler = false;
            }
            // any other chain reads the logits on the host, with the device argmax parked

            // LLAMA_LOGITS_BSUM=1: decided once per request from the chain, so a chain that cannot draw from the block
            // sums never gets graphs that compute them (no-op when the switch is unset)
            common_sampler_attach_logits_bsum(slot.smpl.get(), ctx_tgt, slot.id);

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
            common_sampler_attach_logits_bsum(nullptr, ctx_tgt, slot.id);
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const server_task>(std::move(task));

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot, int32_t n_ahead = 0) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // A partial response cannot be retracted. Trim before publishing even when a
        // token contains both a newline and the beginning of the next line.
        static const bool early_indent = [] {
            const char * env = getenv("LLAMA_SERVER_EARLY_INDENT");
            return env == nullptr || std::strcmp(env, "0") != 0;
        }();
        const bool hit_indent = slot.task->params.n_indent > 0 && early_indent && slot.trim_short_indent(token_str.size());

        // check if there is incomplete UTF-8 character at the end
        const size_t valid = validate_utf8(slot.generated.text);
        bool incomplete = valid < slot.generated.text.size();

        // Plain completions have one probability row (and optionally one ID) per token.
        // Across a UTF-8 boundary, the display chunk and this token's bytes differ.
        // Keep stop filtering in charge of held text when a stop string is configured.
        static const bool token_pieces = [] {
            const char * env = getenv("LLAMA_SERVER_TOKEN_PIECES");
            return env == nullptr || std::strcmp(env, "0") != 0;
        }();
        const auto & params = slot.task->params;
        const bool native = params.res_type == TASK_RESPONSE_TYPE_NONE;
        const bool split_piece = token_pieces && (params.sampling.n_probs > 0 || (native && params.stream && params.return_tokens)) &&
                (native || params.res_type == TASK_RESPONSE_TYPE_OAI_CMPL) && params.antiprompt.empty() &&
                (incomplete || slot.n_sent_text + token_str.size() < slot.generated.text.size());

        auto emit_split_piece = [&](size_t n_text) {
            // Store the original token and send only the complete display bytes.
            // Restore the display string for the newline and time checks below.
            result.text_to_send.swap(token_str);
            slot.add_token(result);
            if (params.stream) {
                send_partial_response(slot, result, false, false, n_text);
            }
            result.text_to_send.swap(token_str);
        };

        static const bool flush_tail = [] {
            const char * env = getenv("LLAMA_SERVER_STOP_TAIL");
            return env == nullptr || std::strcmp(env, "0") != 0;
        }();

        // A token can finish a stop and start a multi-byte character. Waiting for
        // another token can move the stop outside the next token's search window.
        if (incomplete && flush_tail && valid > slot.n_sent_text && !slot.task->params.antiprompt.empty()) {
            const std::string ready = slot.generated.text.substr(slot.n_sent_text, valid - slot.n_sent_text);
            const size_t match = slot.find_stopping_strings(ready, ready.size(), true);
            if (match != std::string::npos) {
                slot.generated.truncate(slot.n_sent_text + match);
                incomplete = false;
            }
        }

        // search stop word and delete it
        bool pending_stop = false;
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (!hit_indent && slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok)) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
                // A prefix is only a possible stop while another token can follow.
                pending_stop = flush_tail && slot.task->params.stream;
            }

            if (split_piece) {
                emit_split_piece(result.text_to_send.size());
            } else {
                slot.add_token(result);
                if (slot.task->params.stream && !pending_stop) {
                    send_partial_response(slot, result, false);
                }
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // A matched stop already ended the reply, even if the next decode would have no room.
        static const bool keep_matched_stop = [] {
            const char * env = getenv("LLAMA_SERVER_KEEP_MATCHED_STOP");
            return env == nullptr || std::strcmp(env, "0") != 0;
        }();

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() - n_ahead + 1 >= slot.n_ctx &&
                (slot.stop != STOP_TYPE_WORD || !keep_matched_stop)) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT_CONTEXT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT_TOKEN;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        const bool hit_token_or_context_limit = slot.stop == STOP_TYPE_LIMIT_TOKEN || slot.stop == STOP_TYPE_LIMIT_CONTEXT;

        // Preserve the more specific budget reason when both limits fire together.
        if (hit_indent && !hit_token_or_context_limit) {
            slot.stop           = STOP_TYPE_LIMIT_INDENTATION;
            slot.has_next_token = false;
        }

        // Stream finalization has no content. If the last piece ends mid-character,
        // release only complete bytes, including a stop prefix held on an earlier step.
        // A piece may contain whole characters before its split suffix even with
        // no stop strings. An empty EOG piece also leaves no next token to finish it.
        static const bool flush_utf8 = [] {
            const char * env = getenv("LLAMA_SERVER_UTF8_TAIL");
            return env == nullptr || std::strcmp(env, "0") != 0;
        }();
        const bool flush_valid = incomplete && slot.task->params.stream && valid > slot.n_sent_text &&
                                 (slot.task->params.antiprompt.empty() ? flush_utf8 : flush_tail) &&
                                 (hit_token_or_context_limit || (flush_utf8 && llama_vocab_is_eog(vocab, result.tok)));
        if ((pending_stop && hit_token_or_context_limit) || flush_valid) {
            result.text_to_send = slot.generated.text.substr(slot.n_sent_text, valid - slot.n_sent_text);
            slot.n_sent_text = valid;
        }

        if (incomplete && split_piece) {
            emit_split_piece(flush_valid ? result.text_to_send.size() : 0);
        } else if (pending_stop || flush_valid) {
            send_partial_response(slot, result, false);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (!early_indent && slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        // Still trim the line if the token or context limit stopped generation.
                        if (!hit_token_or_context_limit) {
                            slot.stop = STOP_TYPE_LIMIT_INDENTATION;
                            SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                        }
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.stop == STOP_TYPE_NONE && slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT_TIME;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    // LLAMA_SERVER_CKPT_FAIL_EVERY=N (test knob): every Nth restore of a checkpoint fails, as if the cache had no room for it.
    const int32_t ckpt_fail_every = [] {
        const char * env = getenv("LLAMA_SERVER_CKPT_FAIL_EVERY");
        return env == nullptr ? 0 : atoi(env);
    }();

    int32_t n_ckpt_load = 0;

    // Restores the checkpoint into the slot. false: a part of the slot's cells is gone, so the caller has to clear the slot or process its prompt again.
    bool ckpt_load(server_slot & slot, const common_prompt_checkpoint & ckpt, bool dft_only = false) {
        if (ckpt_fail_every > 0 && ++n_ckpt_load % ckpt_fail_every == 0) {
            llama_memory_seq_rm(llama_get_memory(dft_only ? ctx_dft : ctx_tgt), slot.id, -1, -1);
            return false;
        }

        return (dft_only || ckpt.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) &&
               ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    }

    // A restore that fails in the middle of a reply ends this request only. The next turn of the chat processes its prompt again.
    void slot_reset_restore(server_slot & slot, const char * where) {
        SLT_ERR(slot, "failed to restore the speculative checkpoint (%s): ending the task and clearing the slot state\n", where);
        send_error(slot, "failed to restore the state of the request after a rejected draft; the slot state was reset", ERROR_TYPE_SERVER);
        slot.prompt_clear();
        slot.release();
    }

    // the slot sampled from non-finite logits: its sequence state (KV cells, recurrent state) is poisoned, and every
    // later request that reuses it would decode garbage again, so end the task with an error and drop all of that state:
    // the cells of its sequence, its context checkpoints and its tokens (an empty prompt is never saved to the prompt cache)
    void slot_reset_nonfinite(server_slot & slot, const char * where) {
        SLT_WRN(slot, "non-finite logits (%s): n_tokens = %d, n_gen = %d, ending the task and clearing the slot state\n",
                where, slot.prompt.n_tokens(), (int) slot.stats.n_gen);
        send_error(slot, "the model produced non-finite logits; the slot state was reset", ERROR_TYPE_SERVER);
        // before prompt_clear(): it only frees the cells, and their NaN rows would then fail every later request that has them in its window
        slot.mem.seq_wipe(slot.id);
        slot.prompt_clear();
        slot.release();
    }

    // removes the rejected draft tokens of a slot from p0 on. A memory can refuse that, for example a recurrent state without a
    // snapshot at p0: false, the sequence then still holds rejected tokens and must not be continued
    // LLAMA_SERVER_ROLLBACK_ERROR=0: abort the server for all requests, as before
    // LLAMA_SERVER_ROLLBACK_REFUSE=N (test knob): the Nth rollback is refused
    bool spec_rollback(server_slot & slot, llama_pos p0, bool dft_only = false) {
        static const bool do_abort = getenv("LLAMA_SERVER_ROLLBACK_ERROR") != nullptr && std::strcmp(getenv("LLAMA_SERVER_ROLLBACK_ERROR"), "0") == 0;
        static int32_t    n_refuse = getenv("LLAMA_SERVER_ROLLBACK_REFUSE") ? atoi(getenv("LLAMA_SERVER_ROLLBACK_REFUSE")) : 0;

        const bool ok = !(n_refuse > 0 && --n_refuse == 0) &&
            (dft_only ? llama_memory_seq_rm(llama_get_memory(slot.ctx_dft), slot.id, p0, -1) : slot.mem.try_seq_rm(slot.id, p0, -1));
        if (!ok) {
            SLT_ERR(slot, "the memory refused to remove the rejected draft tokens from pos %d on\n", p0);
            if (do_abort) {
                GGML_ABORT("failed to remove sequence %d with p0=%d\n", slot.id, p0);
            }
        }
        return ok;
    }

    // ends the request of a slot whose rollback was refused, the other slots go on
    void slot_reset_rollback(server_slot & slot) {
        send_error(slot, "a rejected draft could not be removed from the model's memory, so this reply was stopped; please send the request again", ERROR_TYPE_SERVER);
        slot.prompt_clear();
        slot.release();
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_preempt_notice(server_slot & slot, bool parked, bool recomputed = false) {
        if (!slot.task || !slot.task->params.stream) {
            return;
        }

        auto res = std::make_unique<server_task_result_preempt_notice>();

        res->id         = slot.task->id;
        res->index      = slot.task->index;
        res->id_slot    = slot.id;
        res->parked     = parked;
        res->recomputed = recomputed;
        res->n_preempt  = slot.n_preempt;
        res->batched    = slot.task->batched;

        queue_results.send(std::move(res));
    }

    // The prompts of earlier slots can fill whole batches: a later prompt then gets no rows, and its stream stays silent, without
    // even the response headers, for as long as they take. Tell the client with the notices of a parked slot, so that it does not
    // take the silence for a stall. LLAMA_SERVER_WAIT_NOTICE: after how many ms (default 2000), 0 = stay silent, as before
    void notice_wait(server_slot & slot) {
        static const int64_t t_min_us = 1000ll * (getenv("LLAMA_SERVER_WAIT_NOTICE") ? atoll(getenv("LLAMA_SERVER_WAIT_NOTICE")) : PREEMPT_KEEPALIVE_MS);
        if (t_min_us <= 0 || slot.wait_notified || !slot.task || (slot.state != SLOT_STATE_STARTED && slot.state != SLOT_STATE_PROCESSING_PROMPT)) {
            return;
        }
        const int64_t t_now = ggml_time_us();
        if (slot.t_wait_us == 0) {
            slot.t_wait_us = t_now;
        } else if (t_now - slot.t_wait_us >= t_min_us) {
            slot.wait_notified = true;
            if (slot.cache_wait_until <= 0) {
                SLT_INF(slot, "%s", "prompt waits: the prompts of other slots fill the batch\n");
            }
            send_preempt_notice(slot, true);
        }
    }

    // the prompt gets rows again
    void notice_turn(server_slot & slot) {
        slot.t_wait_us = 0;
        if (slot.wait_notified) {
            slot.wait_notified = false;
            send_preempt_notice(slot, false);
        }
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress,
                               bool is_begin = false, size_t n_text = std::string::npos) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();

            // prompt.tokens also lists the rows of the batch that are not decoded yet, and a view can hold rows of other
            // slots only: report the decoded rows, and only when there are more of them than in the last event
            // a child starts from a copy of its parent's counters and keeps the listed count
            // LLAMA_SERVER_DECODED_PROGRESS=0: the listed count after every view, as before
            static const bool decoded_progress = [] {
                const char * env = getenv("LLAMA_SERVER_DECODED_PROGRESS");
                return env == nullptr || std::strcmp(env, "0") != 0;
            }();
            if (decoded_progress && !slot.task->is_child()) {
                res->progress.processed = slot.stats.n_prompt_cached + slot.stats.n_prompt_processed;
                if (res->progress.processed <= slot.n_progress_sent) {
                    return;
                }
                slot.n_progress_sent = res->progress.processed;
            }
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            if (n_text == std::string::npos) {
                n_text = tkn.text_to_send.size();
            }
            res->content = slot.generated.substr(slot.n_sent_text - n_text, n_text);
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;
        res->n_preempt             = slot.n_preempt;
        res->n_recompute           = slot.n_recompute;
        res->preempt_report        = preempt_last_resort_possible();

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        const auto & pool = slot.task->pool;
        if (!pool.groups.empty()) {
            // join the spans of each group: mean weighted by n_tokens, or the first / last span for cls / last
            const auto pooling = llama_pooling_type(slot.ctx_tgt);
            std::vector<int32_t> n_span_tokens(LLAMA_MAX_POOL_SPANS + 1, 0);
            for (const int32_t id : pool.span) {
                n_span_tokens[id]++;
            }
            for (const auto & group : pool.groups) {
                std::vector<float> sum(n_embd_out, 0.0f);
                int32_t n_tokens = 0;
                for (size_t k = 0; k < group.size(); k++) {
                    const int32_t id = group[k];
                    const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, id);
                    if (embd == nullptr) {
                        send_error(slot, "failed to get the embeddings of a pool group", ERROR_TYPE_SERVER);
                        return;
                    }
                    if (pooling == LLAMA_POOLING_TYPE_MEAN) {
                        for (int j = 0; j < n_embd_out; j++) {
                            sum[j] += embd[j] * n_span_tokens[id];
                        }
                        n_tokens += n_span_tokens[id];
                    } else if ((pooling == LLAMA_POOLING_TYPE_CLS && k == 0) || (pooling == LLAMA_POOLING_TYPE_LAST && k + 1 == group.size())) {
                        std::copy(embd, embd + n_embd_out, sum.begin());
                    }
                }
                if (pooling == LLAMA_POOLING_TYPE_MEAN) {
                    for (float & v : sum) {
                        v /= n_tokens;
                    }
                }
                common_embd_normalize(sum.data(), embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
            }
            queue_results.send(std::move(res));
            return;
        }

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < decision.span_types.size(); i++) {
                if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
            free_slots.push_back(get_slot_by_id(id));
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && save_prompt(*slot)) {
                prompt_cache->update();
            }

            // [TAG_PREEMPT] copy_prompt_to() replaces it once the parent's prompt is in; until then those cells could neither be used nor parked
            if (preempt_last_resort_possible()) {
                slot->prompt_clear();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // checkpoint the generated tokens of a completion every N tokens, before the next batch
    // the count stays bounded: past n_ctx_checkpoints / 8 of them, every other one is dropped and the spacing doubles
    // a follow-up request whose history differs from the cache inside the last answer (a sampled token sequence that
    // does not survive detokenize + tokenize) then restores a checkpoint near the difference instead of the one at the
    // end of the prompt; LLAMA_SERVER_GEN_CHECKPOINT_EVERY sets the spacing (default 1024), 0 turns it off
    void create_gen_checkpoint(server_slot & slot) {
        static const int32_t every = [] {
            const char * env = getenv("LLAMA_SERVER_GEN_CHECKPOINT_EVERY");
            return env == nullptr ? 1024 : std::max(0, atoi(env));
        }();
        if (every <= 0 || params_base.n_ctx_checkpoints <= 0) {
            return;
        }

        if (slot.task->type != SERVER_TASK_TYPE_COMPLETION || slot.task->is_child() || slot.task->is_stateless()) {
            return;
        }

        // the same models as the prompt checkpoints: the memory cannot be rolled back far enough
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_FULL && ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_swa <= 0) {
            return;
        }

        const int64_t n_tokens = slot.prompt.n_tokens();
        const int64_t n_prompt = slot.task->n_tokens();

        // the generation checkpoints of this task, oldest first
        auto & ckpts = slot.prompt.checkpoints;
        std::vector<decltype(ckpts.begin())> gen;
        for (auto it = ckpts.begin(); it != ckpts.end(); ++it) {
            if ((*it)->id_task == slot.task->id && (*it)->n_tokens > n_prompt) {
                gen.push_back(it);
            }
        }

        const int64_t n_last = gen.empty() ? n_prompt : (*gen.back())->n_tokens;
        int64_t step = every;
        if (gen.size() >= 2) {
            step = std::max(step, n_last - (*gen[gen.size() - 2])->n_tokens);
        }
        if (n_tokens - n_last < step) {
            return;
        }

        const size_t n_max = std::max(2, params_base.n_ctx_checkpoints / 8);
        if (gen.size() >= n_max) {
            for (size_t i = 0; i + 1 < gen.size(); i += 2) {
                ckpts.erase(gen[i]);
            }
        }

        const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
        const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
        if (pos_min < 0) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        create_checkpoint(slot, 0, pos_min, pos_max);

        SLT_INF(slot, "generation checkpoint at n_tokens = %" PRId64 " took %.2f ms\n", n_tokens, (ggml_time_us() - t_start) / 1000.0);
    }

    // drops the oldest cached prompts if the system is short of RAM (server-host-ram.h) with `need` bytes more
    void relieve_ram(size_t need) {
        if (!prompt_cache || prompt_cache->states.empty()) {
            return;
        }
        if (const int64_t missing = server_host_ram_missing(need); missing > 0) {
            prompt_cache->release_ram(missing, prompt_cache->last_chat(need));
        }
    }

    // the largest checkpoint so far, the size expected for the next one
    size_t ckpt_size_max = 0;

    // what the last checkpoint took for the target and for the draft
    size_t ckpt_size_last[2] = { 0, 0 };

    // the last slot use when idle_save_step() was done, no need to look again after a mere /slots or /metrics
    int64_t idle_save_time = -1;

    // copies the idle slots that are not in the prompt cache yet, within --cache-ram and only where no other cached chat has to go.
    // in steps of a few ms. false: a request came, the next save of the slot copies only the rest
    bool save_idle_slots() {
        for (auto & slot : slots) {
            if (slot.prompt.tokens.size() == 0 || slot.is_processing() || slot.t_last_used == slot.t_idle_saved) {
                continue;
            }
            const size_t size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            const size_t size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

            auto & staged = prompt_cache->staged;
            if (!staged.matches(slot.id, slot.t_last_used, slot.prompt.tokens.size(), size_tgt, size_dft)) {
                staged = {};
                std::vector<uint8_t> data_spec;
                if (size_tgt == 0 || (ctx_dft && size_dft == 0) || server_host_ram_missing(size_tgt + size_dft) > 0 ||
                        server_host_drive_missing(size_tgt + size_dft) > 0 ||
                        !slot.prompt_save_spec(data_spec) ||
                        !prompt_cache->make_idle_room(slot.prompt, server_prompt_data::size_of(size_tgt, size_dft, data_spec.size()))) {
                    slot.t_idle_saved = slot.t_last_used;
                    continue;
                }
                while (common_state_prepare({ size_tgt, size_dft }, prompt_cache->n_free())) {
                    if (queue_tasks.has_queued()) {
                        return false;
                    }
                }
                try {
                    staged.data.main.resize(size_tgt);
                    staged.data.drft.resize(size_dft);
                    staged.data.spec = std::move(data_spec);
                } catch (const std::bad_alloc &) {
                    staged = {};
                    return true;
                }
                staged.id_slot     = slot.id;
                staged.t_last_used = slot.t_last_used;
                staged.n_tokens    = slot.prompt.tokens.size();
            }
            const bool   is_test = prompt_cache->idle_save == 2;
            const size_t n_step  = is_test ? (size_tgt + size_dft)/3 + 1 : size_t(16) << 20;
            while (staged.n_done < size_tgt + size_dft) {
                if (queue_tasks.has_queued()) {
                    return false;
                }
                if (!slot.prompt_copy_step(staged, n_step)) {
                    staged = {};
                    return true;
                }
                if (is_test && staged.n_done < size_tgt + size_dft) {
                    return false;
                }
            }
            slot.t_idle_saved = slot.t_last_used;
            if (save_prompt(slot)) {
                prompt_cache->update();
            }
        }
        return true;
    }

    // LLAMA_SERVER_IDLE_SAVE: nothing to do now, so do what the next request would wait for before its first token: save the chats of the slots and
    // get the memory for two checkpoints. New memory costs more than the copy into it
    void idle_save_step() {
        if (!prompt_cache || !prompt_cache->idle_save || ctx_tgt == nullptr) {
            return;
        }
        int64_t t_last = -1;
        for (const auto & slot : slots) {
            t_last = std::max(t_last, slot.t_last_used);
        }
        if (t_last == idle_save_time) {
            return;
        }

        const int64_t t_start = ggml_time_us();
        if (!save_idle_slots()) {
            return; // goes on when the server is idle again
        }

        const std::vector<size_t> sizes = { ckpt_size_last[0], ckpt_size_last[1], ckpt_size_last[0], ckpt_size_last[1] };
        const size_t need = 2*(ckpt_size_last[0] + ckpt_size_last[1]);
        if (need > 0 && server_host_ram_missing(need) <= 0) {
            common_state_trim(0, sizes); // no other buffers are kept for later
            while (common_state_prepare(sizes, prompt_cache->n_free())) {
                if (queue_tasks.has_queued()) {
                    return;
                }
            }
        }
        idle_save_time = t_last;
        SRV_TRC("idle save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
    }

    // the cells of an idle slot were replaced: a copy that was begun is of another chat
    void idle_save_reset(server_slot & slot) {
        if (prompt_cache) {
            prompt_cache->staged = {};
        }
        slot.t_idle_saved = -1;
        idle_save_time    = -1;
    }

    // LLAMA_SERVER_RAM_KEEP_CKPT: the checkpoints that each chat keeps on a PC that is short of RAM: the one at its last user message (a reply that used tools
    // comes back without its reasoning) and the newest one.
    // 0 = the earlier way: no new checkpoint then, and a hybrid model or one with a sliding window read the whole chat at every turn
    const size_t ckpt_ram_keep = [] {
        const char * e = getenv("LLAMA_SERVER_RAM_KEEP_CKPT");
        return (size_t) std::max(0, e != nullptr && *e != '\0' ? atoi(e) : 2);
    }();
    bool ckpt_ram_told = false; // the log line below was written, and there was no room since

    // RAM for one more checkpoint. if the system runs short of it, all chats give up their older checkpoints first (ckpt_ram_keep), then the oldest cached prompts go.
    // the last checkpoints of this chat only need SERVER_HOST_RAM_MARGIN_CHAT, or the place of an older one, and the newest cached prompt stays with that much left.
    // false: still no room, so there is no new checkpoint and a later rollback reads more of the prompt again
    bool make_checkpoint_room(server_slot & slot) {
        const int64_t missing = server_host_ram_missing(ckpt_size_max);
        if (missing <= 0) {
            ckpt_ram_told = false;
            return true;
        }

        auto & ckpts = slot.prompt.checkpoints;
        const size_t n_ckpts = ckpts.size();
        const size_t need    = (size_t) missing;
        const size_t n_keep  = ckpt_ram_keep > 0 ? ckpt_ram_keep - 1 : 1; // the new one comes on top

        size_t freed = 0;
        size_t given = 0; // of it from this chat
        const auto left = [&]() { return need - std::min(need, freed); };
        if (ckpt_ram_keep > 0) {
            freed += common_state_trim();
            if (prompt_cache) {
                for (auto & state : prompt_cache->states) {
                    freed += state.prompt.drop_old_ckpts(ckpt_ram_keep, left());
                }
            }
            for (auto & other : slots) {
                const size_t n = other.prompt.drop_old_ckpts(&other == &slot ? n_keep : ckpt_ram_keep, left());
                freed += n;
                given += &other == &slot ? n : 0;
            }
            common_state_trim(); // the freed checkpoints are kept for reuse otherwise
        }
        if (freed < need) {
            freed += prompt_cache ? prompt_cache->release_ram(left(), prompt_cache->last_chat(ckpt_size_max)) : common_state_trim();
        }
        if (ckpt_ram_keep == 0) {
            freed += slot.prompt.drop_old_ckpts(n_keep, left());
            common_state_trim();
        }

        bool fits = freed >= need;
        if (!fits && ckpt_ram_keep > 0) {
            fits = slot.prompt.make_ckpt_place(ckpt_size_max, given);
            common_state_trim();
        }
        if (!fits && !ckpt_ram_told) {
            SLT_WRN(slot, "the system is short of RAM: no room for a context checkpoint (%.0f MiB), so the next prompts of this chat may be read from the start. "
                    "Close other programs or lower --cache-ram (LLAMA_SERVER_RAM_GUARD=0 turns the check off)\n", ckpt_size_max / (1024.0 * 1024.0));
        }
        ckpt_ram_told = !fits;
        if (ckpts.size() < n_ckpts) {
            SLT_TRC(slot, "the system is short of RAM: gave up %zu of %zu context checkpoints\n", n_ckpts - ckpts.size(), n_ckpts);
        }
        return fits;
    }

    // everything that holds context checkpoints, the ones to take from first come first: cached prompts from the oldest on, idle slots, the others, `last`
    // next: the prompt of the next task, the checkpoint it can go back to stays
    std::vector<server_ckpt_budget::view> ckpt_views(server_slot * last, const server_tokens * next) {
        std::vector<server_ckpt_budget::view> res;
        const auto add = [&](server_prompt & prompt) {
            int64_t n_restart = -1;
            if (next != nullptr) {
                const int64_t n = prompt.tokens.get_common_prefix(*next);
                for (const auto & c : prompt.checkpoints) {
                    n_restart = c->n_tokens <= n ? std::max(n_restart, c->n_tokens) : n_restart;
                }
            }
            res.push_back({ &prompt.checkpoints, &prompt.forks, prompt.last_user_pos, n_restart });
        };
        if (prompt_cache) {
            for (auto & state : prompt_cache->states) {
                add(state.prompt);
            }
        }
        for (const bool busy : { false, true }) {
            for (auto & slot : slots) {
                if (&slot != last && slot.is_processing() == busy) {
                    add(slot.prompt);
                }
            }
        }
        for (auto & slot : slots) {
            if (!slot.preempt_checkpoints.empty()) {
                res.push_back({ &slot.preempt_checkpoints, &slot.preempt_forks, slot.prompt.last_user_pos });
            }
        }
        if (last != nullptr) {
            add(last->prompt);
        }
        return res;
    }

    // the other states of chats in host RAM
    size_t ckpt_other_bytes() const {
        size_t res = preempt_ram_used();
        for (const auto & slot : slots) {
            res += server_prompt_data::size_of(slot.spec_ckpt.data_tgt.capacity(), slot.spec_ckpt.data_dft.capacity(), 0); // kept once a slot has it
        }
        if (prompt_cache) {
            res += prompt_cache->staged.data.size();
            for (const auto & state : prompt_cache->states) {
                res += state.data.size();
            }
        }
        return res;
    }

    void ckpt_note() {
        if (ckpt_fork_min > 0) {
            const auto use = ckpt_budget.note(ckpt_views(nullptr, nullptr), ckpt_other_bytes());
            const size_t kept = common_state_set_extra(use.extra, use.now - std::min(use.now, use.before)); // in place of buffers kept for reuse, not next to them
            SRV_TRC("saved states of all chats: %zu bytes, without the checkpoints where prompts part %zu, their peak %zu, %zu for these checkpoints, %zu in kept buffers\n",
                    use.now, use.before, ckpt_budget.peak, use.extra, kept);
        }
    }

    // the slot can hold an older prompt with the same start than the one that got a checkpoint at the fork (the oldest one comes back from the prompt cache):
    // takes over the checkpoint of another chat, if it makes the prompt start far behind n_past. The state is not copied
    bool ckpt_adopt_fork(server_slot & slot, int32_t n_past, int32_t n_prefix) {
        std::shared_ptr<const common_prompt_checkpoint> best;
        const auto look = [&](const server_prompt & prompt) {
            for (const auto & c : prompt.checkpoints) {
                if (prompt.forks.is_fork(c->n_tokens) && c->n_tokens <= n_prefix && c->n_tokens >= n_past + ckpt_fork_min && (!best || c->n_tokens > best->n_tokens) &&
                        are_lora_equal(prompt.lora, slot.prompt.lora) && (int64_t) prompt.tokens.get_common_prefix(slot.task->tokens) >= c->n_tokens) {
                    best = c;
                }
            }
        };
        if (prompt_cache) {
            for (const auto & state : prompt_cache->states) {
                look(state.prompt);
            }
        }
        for (const auto & other : slots) {
            if (other.id != slot.id) {
                look(other.prompt);
            }
        }
        if (!best) {
            return false;
        }
        SLT_TRC(slot, "takes over the context checkpoint at n_tokens = %" PRId64 " of another chat with the same start\n", best->n_tokens);
        slot.prompt.forks.add_fork(slot.prompt.checkpoints, std::move(best));
        return true;
    }

    // see server_ckpt_budget::settle
    bool ckpt_settle(server_slot & slot, size_t n_now, size_t n_before, bool may_drop, const server_tokens * next = nullptr) {
        return ckpt_budget.settle(ckpt_views(&slot, next), ckpt_other_bytes(), n_now, n_before, may_drop);
    }

    // saves the prompt of a slot to the prompt cache
    bool save_prompt(server_slot & slot, const server_tokens * next = nullptr) {
        if (ckpt_fork_min > 0 && slot.prompt.n_tokens() > 0) {
            const size_t size = slot.preempt_state_required();
            ckpt_settle(slot, size, size, true, next);
        }
        const bool res = slot.prompt_save(*prompt_cache);
        ckpt_note();
        return res;
    }

    // the most checkpoints that this slot may hold with the new one. LLAMA_SERVER_CKPT_TOTAL=N: all slots together hold at most N, so that a single chat can use
    // what idle slots do not. The one idle for the longest time gives up its checkpoints first, each slot keeps 2. 0 (default): --ctx-checkpoints for each slot
    int32_t ckpt_share(const server_slot & slot) {
        static const int32_t n_total = [] { const char * e = getenv("LLAMA_SERVER_CKPT_TOTAL"); return e == nullptr ? 0 : std::max(atoi(e), 0); }();
        constexpr int32_t n_min = 2;

        const int32_t n_max = params_base.n_ctx_checkpoints;
        if (n_total == 0 || n_max <= n_min) {
            return n_max;
        }

        const auto count = [](const server_slot & s) { return (int32_t) s.prompt.forks.get_before(s.prompt.checkpoints).size(); };

        const int32_t n_want = std::min(n_max, count(slot) + 1);
        while (true) {
            int32_t       n_others = 0;
            server_slot * from     = nullptr;
            for (auto & other : slots) {
                if (other.id == slot.id) {
                    continue;
                }
                const int32_t n = count(other);
                n_others += n;
                if (n > n_min && (from == nullptr || std::make_pair(other.is_processing(), other.t_last_used) < std::make_pair(from->is_processing(), from->t_last_used))) {
                    from = &other;
                }
            }
            if (n_others + n_want <= n_total || from == nullptr) {
                return std::clamp(n_total - n_others, std::min(n_min, n_max), n_max);
            }
            auto & prompt = from->prompt;
            const int32_t n_from = count(*from);
            prompt.forks.make_room(prompt.checkpoints, prompt.n_tokens(), -1, from->n_ckpt_kept, params_base.checkpoint_min_step, n_from, [&](const server_ckpt_forks::before & cur, bool) {
                SLT_TRC(*from, "gives a context checkpoint to slot %d (n_tokens = %" PRId64 ", size = %.3f MiB)\n", slot.id, cur.n_tokens, (float) cur.size / 1024 / 1024);
            });
            if (count(*from) >= n_from) {
                return std::clamp(n_total - n_others, std::min(n_min, n_max), n_max); // not expected
            }
        }
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    // data_tgt: the target state saved at an in-call cut (LLAMA_SERVER_CKPT_INCALL), else it is read from ctx_tgt now
    // extra: it is only made because the prompts part here
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max,
            const uint8_t * data_tgt = nullptr, size_t size_tgt = 0,
            const common_state_data * data_dft = nullptr, const std::vector<uint8_t> * data_spec = nullptr, bool extra = false) try {
        const int     id_task      = slot.task->id;
        const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;

        auto & forks = slot.prompt.forks;
        if (!extra) {
            forks.set_before(n_tokens_new);
        }

        // The task went back to a checkpoint (a recurrent state: exactly to it) and nothing was decoded since: a new one at the same place would copy the same state again
        // (70 MiB, 30 to 45 ms of the first token of a short Qwen4 chat). LLAMA_SERVER_CKPT_KEEP_RESTORED=0: copied again
        static const bool keep_restored = [] { const char * e = getenv("LLAMA_SERVER_CKPT_KEEP_RESTORED"); return e == nullptr || atoi(e) != 0; }();
        const int64_t n_restored = std::exchange(slot.n_ckpt_restored, -1);
        if (keep_restored && data_tgt == nullptr && data_dft == nullptr && n_restored >= 0 && n_restored == n_tokens_new) {
            for (const auto & cur : slot.prompt.checkpoints) {
                if (cur->n_tokens == n_restored && cur->pos_max == pos_max) {
                    slot.n_ckpt_kept = n_restored;
                    SLT_TRC(slot, "kept the restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ")\n", cur->pos_min, cur->pos_max, cur->n_tokens);
                    return;
                }
            }
        }

        if (!make_checkpoint_room(slot)) {
            return;
        }

        if (!extra) {
            // LLAMA_SERVER_CKPT_LAST=0: a full list does not keep the two of the last message
            static const bool keep_last = [] { const char * e = getenv("LLAMA_SERVER_CKPT_LAST"); return e == nullptr || atoi(e) != 0; }();
            forks.n_last_user  = keep_last ? slot.prompt.last_user_pos : -1;
            forks.n_prompt_end = keep_last ? slot.task->n_tokens()     : -1;
            forks.is_spread    = ckpt_spread;
            forks.make_room(slot.prompt.checkpoints, n_tokens_new, id_task, slot.n_ckpt_kept, params_base.checkpoint_min_step, ckpt_share(slot), [&](const server_ckpt_forks::before & cur, bool full) {
                SLT_TRC(slot, "%s (n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                        full ? "erasing old context checkpoint" : "erasing context checkpoint too close to a later one", cur.n_tokens, (float) cur.size / 1024 / 1024);
            });
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        if (!extra) {
            // it is there again
            forks.given_up.erase(std::remove_if(forks.given_up.begin(), forks.given_up.end(), [&](const auto & g) { return g->n_tokens == n_tokens_new; }), forks.given_up.end());
        }
        if (ckpt_fork_min > 0) {
            const size_t size = data_tgt != nullptr ? server_prompt_data::size_of(size_tgt, data_dft != nullptr ? data_dft->size() : 0, 0) :
                server_prompt_data::size_of(llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY), ckpt_size_last[1], 0);
            if (!ckpt_settle(slot, size, extra ? 0 : size, !extra) && extra) {
                SLT_TRC(slot, "no room for a context checkpoint where the prompts part (n_tokens = %" PRId64 ")\n", n_tokens_new);
                return;
            }
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;
        common_state_trace trace;
        if (data_tgt == nullptr) {
            // the memory first, while the device still computes: fresh pages for a state of tens of MiB take milliseconds
            cur.data_tgt.resize(llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            llama_synchronize(ctx_tgt); // the copy waits for it anyway
        }
        trace.device_ready();

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        if (data_tgt != nullptr) {
            cur.data_tgt.assign(data_tgt, data_tgt + size_tgt);
        } else {
            cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        }
        if (data_dft != nullptr) {
            // the draft state saved after the draft processed the batch up to the cut (LLAMA_SERVER_CKPT_INCALL)
            cur.data_dft  = *data_dft;
            cur.data_spec = *data_spec;
        } else {
            cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            // stash the draft's speculative state with the checkpoint
            common_speculative_get_state(spec.get(), slot.id, cur.data_spec);
        }
        if (cur.data_tgt.empty()) {
            SLT_WRN(slot, "%s", "could not size the state for a context checkpoint, none is made here\n");
            return;
        }
        trace.report("checkpoint", cur.size());
        ckpt_size_max = std::max(ckpt_size_max, cur.size());
        ckpt_size_last[0] = cur.data_tgt.size();
        ckpt_size_last[1] = cur.data_dft.size();

        if (extra) {
            common_state_no_keep(cur.data_tgt.data());
            common_state_no_keep(cur.data_dft.data());
            forks.add_fork(slot.prompt.checkpoints, std::move(ckpt));
        } else {
            slot.prompt.checkpoints.push_back(std::move(ckpt));
        }
        ckpt_note();

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    } catch (const std::bad_alloc & e) {
        SLT_WRN(slot, "no memory for a context checkpoint: %s\n", e.what());
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // gap > 0: leaves out a checkpoint that is at most this many tokens behind the last one kept (or the start of the prompt), so that going back to an
    // earlier message reads at most this many tokens more. The last two and the one at the last user message always stay
    static std::vector<const common_prompt_checkpoint *> slot_checkpoints_to_save(const server_slot & slot, int32_t gap) {
        std::vector<const common_prompt_checkpoint *> all;
        for (const auto & ckpt : slot.prompt.checkpoints) {
            if (!slot.prompt.forks.is_fork(ckpt->n_tokens)) { // the file is as large as without them
                all.push_back(ckpt.get());
            }
        }
        std::vector<const common_prompt_checkpoint *> res;
        int64_t n_last = 0;
        for (size_t i = 0; i < all.size(); ++i) {
            const int64_t n = all[i]->n_tokens;
            if (gap <= 0 || i + 2 >= all.size() || n == slot.prompt.last_user_pos || n - n_last > gap) {
                res.push_back(all[i]);
                n_last = n;
            }
        }
        return res;
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, int32_t gap, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const auto     ckpts   = slot_checkpoints_to_save(slot, gap);
        const uint32_t count   = (uint32_t) ckpts.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto * ckpt : ckpts) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        slot.prompt.forks = {};
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        if (server_cache_spec_state()) {
            // the drafter's last row is of the chat that was in this slot before
            common_speculative_clear_state(spec.get(), slot.id);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // tasks that only read the server state, served by the queue worker while a decode runs (see yield_to_queue)
    static bool task_allowed_while_yielding(const server_task & task) {
        return task.type == SERVER_TASK_TYPE_METRICS || task.type == SERVER_TASK_TYPE_SLOT_GET;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && !task_allowed_while_yielding(task)) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    take_reply_spelling(task);

                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get(), n_slot_release, std::min(kv_cells_now(), (int32_t) llama_n_ctx(ctx_tgt)));

                    server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // [TAG_PREEMPT] an older n_cmpl > 1 request still waits for several free slots at once
                    if (preempt_older_parent_waits(task)) {
                        SRV_DBG("an older n_cmpl > 1 request waits for its slots, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }

                    // the task is not deferred past this point
                    if (plan.update_cache && prompt_cache && (!plan.only_free_room || prompt_cache_has_free_room(*slot))) {
                        update_prompt_cache(*slot, task);
                    } else {
                        // nothing is saved here, but another program can have taken the RAM since the last request
                        relieve_ram(0);
                    }

                    const auto donor = find_donor(*slot, task);

                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    if (donor.id_slot != -1) {
                        const server_slot & slot_donor = *get_slot_by_id(donor.id_slot);

                        SLT_INF(*slot, "waiting for slot %d to process the first %d tokens of the prompt\n", donor.id_slot, donor.n_tokens);
                        SLT_DBG(*slot, "%s", "__TEST_TAG_WAIT_DONOR_SLOT__\n");

                        slot->id_slot_donor  = donor.id_slot;
                        slot->id_task_donor  = slot_donor.task->id;
                        slot->n_tokens_donor = donor.n_tokens;

                        slot->state = SLOT_STATE_WAIT_OTHER;
                    }

                    cache_idle_slots(-1, /*need_cells =*/ false, slot);
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }

                    // [TAG_PREEMPT] the cancelled one may be the n_cmpl > 1 request that newer ones wait for
                    if (params_base.preempt_ram_mib != 0) {
                        queue_tasks.pop_deferred_tasks(-1, /* in_order = */ true);
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;
                    int n_preempted_slots  = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                        if (slot.preempt_is_out()) {
                            n_preempted_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->n_preempted_slots   = n_preempted_slots;
                    res->preempt_ram_bytes   = preempt_ram_used();
                    res->metrics             = metrics;

                    if (prompt_cache && prompt_cache->disk) {
                        res->cache_disk = prompt_cache->disk->get_stats();
                    }

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, task.slot_action.ckpt_gap, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    idle_save_reset(*slot);

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();
                    idle_save_reset(*slot);
                    if (prompt_cache && prompt_cache->idle_save) {
                        prompt_cache->forget(slot->prompt); // an erased chat does not come back, e.g. one that ended in NaN logits
                    }

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        // the failed batch may have left none or only part of a slot's prompt in the memory while slot.prompt lists all of it, so
        // the next task that reuses the prefix finds pos_min == -1 with n_past > 0 and aborts: clear the prompt of every aborted
        // slot before it is released (LLAMA_SERVER_ABORT_KEEP_PROMPT=1 keeps it, the previous behaviour)
        static const bool keep_prompt = getenv("LLAMA_SERVER_ABORT_KEEP_PROMPT") != nullptr && atoi(getenv("LLAMA_SERVER_ABORT_KEEP_PROMPT")) != 0;
        for (auto & slot : slots) {
            // [TAG_PREEMPT] Parked or copying slots took no part in the failure.
            if (slot.is_processing() && !slot.preempt_is_out()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                if (!keep_prompt) {
                    slot.prompt_clear();
                }
                slot.release();

                // the failed batch may not have reached the memory, so the cached prompt cannot be trusted
                slot.prompt_clear();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif


    // LLAMA_SERVER_PREEMPT_EVERY=N: preempt every generating slot every N tokens, for the determinism test.
    int32_t preempt_test_every = 0;

    // [TAG_PREEMPT] --preempt-policy fcfs (the only policy in this version): park the newest arrival, resume and reserve in arrival order.

    // LLAMA_SERVER_PREEMPT_PLANNER=off (test knob): only the KV-full retry ladder.
    bool preempt_planner_off = false;

    bool preempt_recurrent = false;

    bool preempt_unshared = false;  // the sequences do not draw on one pool of cells

    // [TAG_KVU_RESIDENT] sequences that may hold cells at once (--kv-resident-seqs), 0 = every slot
    int32_t preempt_n_seq_resident = 0;

    // [TAG_KVU_RESIDENT] the SWA cache when it holds fewer windows than slots (0 = not modelled): between steps a sequence holds
    // at most preempt_swa_window of its cells there, plus what it decodes next (one step, or one ubatch of its prompt)
    int32_t preempt_swa_cells  = 0;
    int32_t preempt_swa_window = 0;

    // [TAG_KVU_RSROWS] recurrent state rows when fewer than the slots (0 = one per slot): a slot in the cache holds one while it has
    // tokens there; a slot that has none yet takes one with its first ubatch
    int32_t preempt_rs_rows = 0;

    static bool preempt_rs_holds(const server_slot & slot) {
        return slot.state != SLOT_STATE_PARKED && slot.prompt.n_tokens() > 0;
    }

    // is there a row for `slot` beside those that the other slots hold? Idle slots can be cleared for it.
    bool preempt_rs_free(const server_slot & slot, bool without_idle = false) const {
        int32_t n = 0;

        for (const auto & other : slots) {
            n += &other != &slot && preempt_rs_holds(other) && (!without_idle || other.is_processing());
        }

        return preempt_rs_rows <= 0 || n < preempt_rs_rows;
    }

    static bool preempt_rs_wants(const server_slot & slot) {
        return slot.is_processing() && slot.state != SLOT_STATE_PARKED && slot.prompt.n_tokens() == 0 && slot.task;
    }

    // one that waits for the swap budget takes no row before a request in flight ends, so that one does not wait for it
    bool preempt_rs_asks(const server_slot & slot) const {
        return preempt_rs_wants(slot) && !preempt_concurrency_held(slot);
    }

    // rows the processing slots hold, plus the rows of the slots that come before `slot` in fcfs order and still need one
    // (parked ones included, so a prompt does not take the row a parked head waits for)
    int32_t preempt_rs_ahead(const server_slot & slot) const {
        int32_t res = 0;

        for (const auto & other : slots) {
            if (&other == &slot || !other.is_processing()) {
                continue;
            }

            if (preempt_rs_holds(other)) {
                res++;
            } else if ((other.state == SLOT_STATE_PARKED || preempt_rs_asks(other)) && other.task &&
                       preempt_rank(other) < preempt_rank(slot)) {
                res++;
            }
        }

        return res;
    }

    // the rows a prompt takes: an n_cmpl family shares the parent's row after the prompt, then each member needs its own (the
    // children come after the parent, so preempt_rs_ahead() of the parent does not count them)
    static int32_t preempt_rs_need(const server_slot & slot) {
        return slot.task && slot.task->is_parent() ? std::max(1, slot.task->params.n_cmpl) : 1;
    }

    // a request not started yet that already holds a row with the cached prompt of its slot
    static bool preempt_rs_cached(const server_slot & slot) {
        return slot.state == SLOT_STATE_STARTED && slot.task && slot.n_preempt == 0 && !slot.preempt_reprefill && preempt_rs_holds(slot);
    }

    // a prompt that has no row yet waits while the rows are taken, or promised to older requests. So does one whose slot still has a row: with
    // its cached prompt it would start at once, and a stream of those kept an older request without a row out for ever
    bool preempt_rs_held(const server_slot & slot) const {
        return preempt_rs_rows > 0 && !slot.preempt_passes && (preempt_rs_wants(slot) || preempt_rs_cached(slot)) &&
            preempt_rs_ahead(slot) + preempt_rs_need(slot) > preempt_rs_rows;
    }

    // The row gate looks at prompts without a row only, but a request not started yet can hold one with its cached prefix. Two cases take more rows
    // than there are, once an n_cmpl > 1 family is involved: its prompt starts from a cached prefix (one row) and each member needs one, or a newer
    // request loads its prefix into the row a member still has to take (the members share the parent's row until their first own step).
    // The newest such request drops its cached prefix, which only saves a re-prefill, and then waits at the row gate without cells.
    bool preempt_rs_release_over() {
        if (preempt_rs_rows <= 0) {
            return false;
        }

        server_slot * res = nullptr;

        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_STARTED || !slot.task || slot.n_preempt > 0 || slot.preempt_reprefill || !preempt_rs_holds(slot)) {
                continue;
            }

            int32_t n_other = 0;
            if (slot.task->is_parent()) {
                n_other = preempt_rs_ahead(slot);
            } else {
                for (const auto & other : slots) {
                    n_other += &other != &slot && other.is_processing() && other.state != SLOT_STATE_PARKED &&
                        (preempt_rs_holds(other) || preempt_rs_member_starts(other));
                }
            }

            if (n_other + preempt_rs_need(slot) > preempt_rs_rows && (!res || slot.task->id > res->task->id)) {
                res = &slot;
            }
        }

        if (!res) {
            return false;
        }

        preempt_drop_cached(*res, "the recurrent state rows are taken");

        return true;
    }

    // an n_cmpl > 1 member that waits for the end of a prompt under way: it needs a row of its own right after it
    bool preempt_rs_member_starts(const server_slot & slot) const {
        if (!slot.task || !slot.task->is_child() || slot.prompt.n_tokens() > 0) {
            return false;
        }

        for (const auto & other : slots) {
            if (other.task && other.is_processing() && other.task->id == slot.task->id_parent) {
                return other.state != SLOT_STATE_STARTED;
            }
        }

        return false;
    }

    // a request not started yet that still holds the row of its previous prompt, while it waits (for the older request itself, the swap
    // budget, a parked head's reservation): it holds that row against an older request the row gate keeps waiting, and the
    // two would wait on each other. It is parked with its cached prompt, or, if the budget cannot hold that, the cached prompt is
    // dropped (it only saves a re-prefill), so the older one takes the row.
    bool preempt_rs_release_held() {
        if (preempt_rs_rows <= 0) {
            return false;
        }

        const server_slot * older = nullptr;
        for (const auto & slot : slots) {
            if (preempt_rs_wants(slot) && preempt_rs_held(slot) && (!older || preempt_rank(slot) < preempt_rank(*older))) {
                older = &slot;
            }
        }

        if (!older) {
            return false;
        }

        for (auto & slot : slots) {
            if (&slot == older || slot.state != SLOT_STATE_STARTED || !slot.task || slot.n_preempt > 0 || slot.preempt_reprefill ||
                    !preempt_rs_holds(slot) || preempt_is_family(slot) || preempt_rank(slot) < preempt_rank(*older) || !preempt_held(slot)) {
                continue;
            }

            // only the part its request keeps is worth a copy
            preempt_normalize_started(slot);

            if (!preempt_rs_holds(slot)) {
                return true;
            }

            if (preempt_victim_eligible(slot, nullptr, false) && preempt_park(slot)) {
                SLT_INF(slot, "parked before its start with its cached prompt of %d tokens: the older task %d needs its recurrent state row\n",
                        slot.prompt.n_tokens(), older->task->id);
                return true;
            }

            preempt_drop_cached(slot, string_format("the older task %d needs its recurrent state row", older->task->id).c_str());

            return true;
        }

        return false;
    }

    // a parked slot comes back when a row is free for it, beside the rows promised to older requests; rows held by idle slots
    // are not free yet (the caller purges them and asks again)
    bool preempt_rs_room(const server_slot & slot) const {
        if (preempt_rs_rows <= 0) {
            return true;
        }

        if (preempt_rs_ahead(slot) >= preempt_rs_rows) {
            return false;
        }

        int32_t n_free = 0;
        llama_rs_n_rows(ctx_tgt, &n_free);

        int32_t n_older = 0;
        for (const auto & other : slots) {
            if (&other != &slot && preempt_rs_asks(other) && preempt_rank(other) < preempt_rank(slot)) {
                n_older++;
            }
        }

        return n_free > n_older;
    }

    int32_t preempt_swa_step(const server_slot & slot) const {
        switch (slot.state) {
            case SLOT_STATE_GENERATING:
            case SLOT_STATE_DONE_PROMPT:
                return 1 + preempt_n_spec(slot);
            case SLOT_STATE_STARTED:
            case SLOT_STATE_PROCESSING_PROMPT:
                return preempt_held(slot) ? 0 : std::min((int32_t) llama_n_ubatch(ctx_tgt), std::max(0, slot.preempt_n_input() - preempt_n_retained(slot)));
            default:
                return 0;
        }
    }

    // SWA cells the slots in the cache hold or take next (idle slots with a cached prompt included)
    int32_t preempt_swa_used() const {
        int32_t res = 0;

        for (const auto & slot : slots) {
            if (slot.state != SLOT_STATE_PARKED) {
                res += std::min(slot.prompt.n_tokens(), preempt_swa_window) + preempt_swa_step(slot);
            }
        }

        return res;
    }

    // a parked slot's window plus its first step after the resume
    int32_t preempt_swa_need(const server_slot & slot) const {
        const int32_t n_have = preempt_n_retained(slot);
        const int32_t n_step = slot.state_before_preempt == SLOT_STATE_GENERATING ? 1 + preempt_n_spec(slot) :
                std::min((int32_t) llama_n_ubatch(ctx_tgt), std::max(0, slot.preempt_n_input() - n_have));

        return std::min(n_have, preempt_swa_window) + n_step;
    }

    // a parked slot fits the SWA cache beside everyone's next step (with nobody there, any window fits by construction)
    bool preempt_swa_room(const server_slot & slot) const {
        if (preempt_swa_cells <= 0) {
            return true;
        }

        const int32_t used = preempt_swa_used();

        return used == 0 || used + preempt_swa_need(slot) + preempt_n_margin() <= preempt_swa_cells;
    }

    // [TAG_KVU_RESIDENT] The fewest prompt tokens a step should read while the windows of the running requests fill the SWA cache: a quarter of a micro-batch.
    // LLAMA_SERVER_PREEMPT_SWA_READ=0: no limit, a prompt crawls on in steps of one or two tokens (the earlier behaviour)
    int32_t preempt_swa_read_min() const {
        static const bool on = [] {
            const char * env = getenv("LLAMA_SERVER_PREEMPT_SWA_READ");
            return env == nullptr || atoi(env) != 0;
        }();

        return on && preempt_swa_cells > 0 ? std::max(1, (int32_t) llama_n_ubatch(ctx_tgt) / 4) : 0;
    }

    // [TAG_KVU_RESIDENT] Requests that started with room side by side grow until their windows fill the SWA cache. A cell is only free again once its own window
    // has moved on, so a prompt is then read one or two tokens per step, and everyone else gets one token per such batch.
    bool preempt_swa_crowded() const {
        const int32_t n_read_min = preempt_swa_read_min();

        if (n_read_min == 0) {
            return false;
        }

        int32_t n_room = preempt_swa_cells;
        int32_t n_want = 0;

        for (const auto & slot : slots) {
            if (slot.state == SLOT_STATE_PARKED) {
                continue;
            }

            n_room -= std::min(slot.prompt.n_tokens(), preempt_swa_window);

            if (slot.state == SLOT_STATE_GENERATING || slot.state == SLOT_STATE_DONE_PROMPT) {
                n_room -= preempt_swa_step(slot);
            } else {
                n_want = std::max(n_want, std::min(n_read_min, preempt_swa_step(slot)));
            }
        }

        return n_want > 0 && n_room < n_want;
    }

    // LLAMA_SERVER_PREEMPT_TRIM_CKPT=0: a trim drops the context checkpoints with the cells (the earlier behaviour)
    const bool preempt_trim_ckpt = [] {
        const char * env = getenv("LLAMA_SERVER_PREEMPT_TRIM_CKPT");
        return env == nullptr || atoi(env) != 0;
    }();

    bool preempt_batch_abandoned = false;
    bool preempt_in_batch        = false;  // set while decode() asks for a victim

    // [TAG_PREEMPT] Set when preempt_last_resort() rewound the residents to their cached tokens: the batch no longer matches them.
    bool preempt_rewound = false;

    // [TAG_PREEMPT] Bytes of the whole cache (target + draft contexts): an upper bound on one parked sequence's state.
    size_t preempt_full_state = 0;

    // [TAG_PREEMPT] A context shift is pending; llama_decode() would apply it in place, a park must not save it unapplied.
    bool preempt_shift_pending = false;

    int32_t preempt_n_spec_max() const {
        return spec ? std::max(0, common_speculative_n_max(&params_base.speculative)) : 0;
    }

    bool preempt_recompute_logged = false;

    int32_t preempt_n_spec(const server_slot & slot) const {
        int32_t res = preempt_n_spec_max();

        if (res == 0 || !slot.task || !slot.can_speculate()) {
            return 0;
        }

        // A recompute park emptied the prompt, so bound the draft by park_tokens; reading the empty prompt once failed a fitting sequence as impossible.
        // A generating slot reads its own prompt: a context shift made it shorter than the task's, and the task's would undercharge the draft.
        const bool    generating   = slot.state == SLOT_STATE_GENERATING || (slot.preempt_is_out() && slot.state_before_preempt == SLOT_STATE_GENERATING);
        const bool    n_from_input = slot.preempt_recompute || slot.preempt_reprefill || !generating;
        const int32_t n_tokens     = n_from_input ? std::max(slot.prompt.n_tokens(), slot.preempt_n_input()) : slot.prompt.n_tokens();

        res = std::min(res, slot.n_ctx - n_tokens - 2);

        if (slot.n_remaining() > 0) {
            res = std::min(res, slot.n_remaining() - 1);
        }

        return std::max(0, res);
    }

    size_t preempt_ram_used() const {
        size_t res = 0;

        for (const auto & slot : slots) {
            res += slot.preempt_state_size();
        }

        return res;
    }

    size_t preempt_ram_budget() const {
        if (params_base.preempt_ram_mib < 0) {
            return SIZE_MAX;
        }

        // in 64 bits, saturated: a 32-bit size_t wraps 4096 MiB to 0
        const uint64_t bytes = (uint64_t) params_base.preempt_ram_mib * 1024 * 1024;

        return bytes > (uint64_t) SIZE_MAX ? SIZE_MAX : (size_t) bytes;
    }

    bool preempt_fits_budget(const server_slot & slot) {
        // [TAG_PREEMPT] The admission bound promises the whole budget to the requests in flight; a prompt waiting outside it has no swap of its own.
        if (preempt_concurrency_held(slot)) {
            return false;
        }

        const size_t budget = preempt_ram_budget();

        if (budget == SIZE_MAX) {
            return true;  // unlimited: no need to size the state
        }

        // Capacity this slot already holds is reused, so the park costs only the rest.
        const size_t held = slot.preempt_state_size();

        // [TAG_PREEMPT] Sizing walks the pool; a state that only grew cannot fit where it did not, unless RAM was freed.
        if (slot.preempt_refused_n >= 0 && slot.prompt.n_tokens() >= slot.preempt_refused_n &&
            held <= slot.preempt_refused_held && preempt_ram_used() >= slot.preempt_refused_used) {
            return false;
        }

        const size_t extra = slot.preempt_state_extra();

        const bool res = preempt_ram_used() + extra <= budget;

        slot.preempt_refused_n    = res ? -1 : slot.prompt.n_tokens();
        slot.preempt_refused_held = held;
        slot.preempt_refused_used = preempt_ram_used();

        return res;
    }

    void preempt_trim_ram(server_slot & slot) {
        if (preempt_ram_used() > preempt_ram_budget() && slot.preempt_state_size() > 0) {
            SLT_INF(slot, "%.1f MiB of parked RAM returned: the pool is over its budget\n", slot.preempt_state_size() / (1024.0 * 1024.0));
            slot.preempt_state_free();
        }
    }

    // The batch builder reuses a cached prefix only for a stateful task.
    static bool slot_reuses_prefix(const server_task & task) {
        return task.params.cache_prompt && !task.is_stateless();
    }

    size_t preempt_n_keep(const server_slot & slot) const {
        if (!slot_reuses_prefix(*slot.task)) {
            return 0;
        }

        // [TAG_PREEMPT] Cache reuse shifts chunks from beyond the common prefix back in, so the whole cached prompt is kept for it to search.
        if (slot.task->params.n_cache_reuse > 0 && llama_memory_can_shift(llama_get_memory(ctx_tgt)) && !slot.prompt.tokens.has_mtmd) {
            return slot.prompt.tokens.size();
        }

        size_t n_keep = slot.prompt.tokens.get_common_prefix(slot.task->tokens);

        // the bounds the batch builder applies to n_past: a decision group's children start from the shared prefix, and a decision's first position is evaluated
        if (slot.task->n_tokens_shared > 0) {
            n_keep = std::min(n_keep, (size_t) slot.task->n_tokens_shared);
        }

        if (const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1; n_decision_first >= 0) {
            n_keep = std::min(n_keep, (size_t) n_decision_first);
        }

        if (slot.alora_invocation_start > 0) {
            n_keep = std::min(n_keep, (size_t) (slot.alora_invocation_start - 1));
        }

        return n_keep;
    }

    // A freshly assigned slot still mirrors the previous prompt, so count from preempt_n_keep().
    int32_t preempt_n_retained(const server_slot & slot) const {
        if (slot.preempt_recompute) {
            return slot.preempt_n_input();  // a recompute park needs all its cells back at once; a prompt dropped in its prefill restarts, so it waits for room for all of it
        }

        if (slot.state == SLOT_STATE_STARTED && slot.task) {
            return (int32_t) preempt_n_keep(slot);
        }

        return slot.prompt.n_tokens();
    }

    // [TAG_PREEMPT] Cells for media chunks pending at n_have: pre_decode() runs them outside any kv-full retry, so reserve them up front.
    int32_t preempt_n_mtmd_pending(const server_slot & slot, int32_t n_have) const {
        if (!slot.task || !slot.task->tokens.has_mtmd) {
            return 0;
        }

        const auto & tokens = slot.task->tokens;

        int32_t res = 0;

        for (int32_t i = n_have; i >= 0 && i < (int32_t) tokens.size(); ) {
            const int32_t n = (int32_t) tokens.chunk_n_tokens_at(i);

            if (n <= 0) {
                break;
            }

            res += n;
            i   += n;
        }

        return res;
    }

    int32_t preempt_n_need(const server_slot & slot) const {
        int32_t res = preempt_n_retained(slot);

        if (slot.state_before_preempt == SLOT_STATE_GENERATING) {
            res += 1 + preempt_n_spec(slot);
        } else {
            const int32_t n_mtmd = preempt_n_mtmd_pending(slot, res);
            const int32_t n_left = slot.preempt_n_input() - res;

            // a prompt held in full needs no further cell: a non-causal one may be exactly n_ctx long, as admission allows
            res += n_mtmd > 0 ? n_mtmd : std::max(0, std::min(prompt_group.size(llama_n_batch(ctx_tgt)), n_left));
        }

        return res;
    }

    // [TAG_PREEMPT] Prompt tokens a family member shares with the one charged first: n_cmpl > 1 clones share all of it, a decision group only its parent's first n_tokens_shared.
    static int32_t preempt_family_n_shared(const server_task & task) {
        return task.family_n_shared > 0 ? task.family_n_shared : task.n_tokens();
    }

    // [TAG_PREEMPT] Occupancy read from the KV cells themselves: a cell several sequences share counts once, whoever's task tree it came from.
    // With n_idle, also the cells only idle slots hold, which purging them would free. -1 when the memory cannot tell; the estimates below are the fallback.
    // The memory whose cells the planner reads, or null.
    llama_memory_t preempt_kv_mem() const {
        return ctx_tgt ? llama_get_memory(ctx_tgt) : nullptr;
    }

    // [TAG_PREEMPT] Cells freed if these sequences all went: a prefix one of them shares with a sequence that stays is not counted. -1 if unknown.
    int32_t preempt_kv_reclaim(const std::vector<llama_seq_id> & seqs) const {
        llama_memory_t mem = preempt_kv_mem();
        int32_t        res = -1;

        if (!mem || llama_memory_n_cells_used(mem, seqs.data(), seqs.size(), &res) < 0) {
            return -1;
        }

        return res;
    }

    int32_t preempt_kv_cells(int32_t * n_idle) const {
        llama_memory_t mem = preempt_kv_mem();
        if (!mem) {
            return -1;
        }

        std::vector<llama_seq_id> idle;
        if (n_idle) {
            for (const auto & slot : slots) {
                if (!slot.is_processing()) {
                    idle.push_back(slot.id);
                }
            }
        }

        return llama_memory_n_cells_used(mem, idle.data(), idle.size(), n_idle);
    }

    int32_t preempt_kv_used() const {
        if (const int32_t n = preempt_kv_cells(nullptr); n >= 0) {
            return n;
        }

        int32_t res = 0;

        // n_cmpl > 1 siblings share the prompt's cells via seq_cp, so charge them once.
        std::vector<int> charged;

        for (const auto & slot : slots) {
            if (slot.state == SLOT_STATE_PARKED) {
                continue;  // parked: its cells are in host RAM
            }

            if (slot.state == SLOT_STATE_WAIT_OTHER) {
                res += slot.prompt.n_tokens();
                continue;
            }

            // [TAG_PREEMPT] A finished member's cached prompt still shares the family's cells, so an idle slot counts as the member it last served.
            const server_task * member = slot.task ? slot.task.get() : (!slot.is_processing() ? slot.task_prev.get() : nullptr);

            if (member && (member->is_parent() || member->is_child())) {
                const int family = member->is_parent() ? member->id : member->id_parent;

                if (std::find(charged.begin(), charged.end(), family) != charged.end()) {
                    res += (std::max(0, slot.prompt.n_tokens() - preempt_family_n_shared(*member)));
                    continue;
                }

                charged.push_back(family);
            }

            res += slot.prompt.n_tokens();
        }

        return res;
    }

    // env: LLAMA_SERVER_PREEMPT_RESUME_ROOM (0 = off, the default; 1 = on, 2048 tokens; N > 1 = on, N tokens): a parked request comes back as soon as
    // its tokens fit and each request without a real limit has this room left. Off: only when all of them could fill the whole context
    int32_t preempt_resume_room = 0;

    // [TAG_PREEMPT] Cells a slot holds once its output limit is reached; -1 if it has no limit.
    int32_t preempt_n_final(const server_slot & slot) const {
        if (!slot.task || slot.n_remaining() < 0) {
            return -1;
        }

        // a generating slot, also one parked in RAM, reads its own prompt: a context shift made it shorter than the task's
        const bool    generating = slot.state == SLOT_STATE_GENERATING || (slot.preempt_is_out() && slot.state_before_preempt == SLOT_STATE_GENERATING);
        const int32_t n_cur      = std::max(slot.prompt.n_tokens(), !generating || slot.preempt_recompute || slot.preempt_reprefill ? slot.preempt_n_input() : 0);

        // n_predict may be INT32_MAX: sum in 64 bits before clamping
        const int64_t n_final = std::min<int64_t>(slot.n_ctx, int64_t(n_cur) + slot.n_remaining() + 1);

        // a client that knows no limit sends the whole context: the reply may end at any time, so keep only some room for it
        if (preempt_resume_room > 0 && slot_sched.n_pass_max(*slot.task, slot.n_ctx) > 0) {
            return (int32_t) std::min<int64_t>(n_final, int64_t(n_cur) + preempt_resume_room);
        }

        return (int32_t) n_final;
    }

    // Cells the residents hold once each reaches its output limit; -1 if one has no limit, or shares cells with a sibling. 64 bits: many slots of a large context overflow 32.
    int64_t preempt_kv_projected() const {
        int64_t res = 0;

        for (const auto & slot : slots) {
            if (!slot.is_processing() || slot.state == SLOT_STATE_PARKED) {
                continue;
            }

            // when the cache is full, a request that has passed the head is parked first
            if (slot.preempt_passes) {
                continue;
            }

            // [TAG_PREEMPT] A held prompt does not grow before the head has had its turn: charge only the cells it sits on, as preempt_kv_reserve() does.
            if (preempt_held(slot)) {
                res += slot.prompt.n_tokens();
                continue;
            }

            const int32_t n = preempt_n_final(slot);

            if (n < 0 || preempt_is_family(slot) || slot.state == SLOT_STATE_WAIT_OTHER) {
                return -1;
            }

            res += n;
        }

        return res;
    }

    int32_t preempt_n_idle_cells() const {
        if (int32_t n_idle = 0; preempt_kv_cells(&n_idle) >= 0) {
            return n_idle;
        }

        int32_t res = 0;

        for (const auto & slot : slots) {
            if (!slot.is_processing()) {
                res += slot.prompt.n_tokens();
            }
        }

        return res;
    }

    // [TAG_PREEMPT] Cells kept spare on top of the reservation; a synchronous park frees its cells before the decode.
    int32_t preempt_n_margin() const {
        return PREEMPT_N_MARGIN;
    }

    int32_t preempt_kv_reserve() const {
        const int32_t n_batch = prompt_group.size(llama_n_batch(ctx_tgt));

        int32_t res     = 0;
        int32_t res_pmt = 0;
        int32_t res_mm  = 0;
        int32_t n_pmt   = 0;

        for (const auto & slot : slots) {
            switch (slot.state) {
                case SLOT_STATE_GENERATING:
                case SLOT_STATE_DONE_PROMPT:
                    {
                        // [TAG_PREEMPT] A realtime transcription step decodes the audio rows it holds: its first step is the whole prefix at once.
                        const int32_t n_audio = slot.audio_stream ? (int32_t) (slot.inp_embd.size() / batch.n_embd) : 0;

                        res += (n_audio > 0 ? n_audio : 1 + preempt_n_spec(slot));
                    } break;
                case SLOT_STATE_STARTED:
                case SLOT_STATE_PROCESSING_PROMPT:
                    {
                        // [TAG_PREEMPT] A prompt held for a parked head takes no step.
                        if (preempt_held(slot)) {
                            break;
                        }

                        const int32_t n_have = preempt_n_retained(slot);
                        const int32_t n_mtmd = preempt_n_mtmd_pending(slot, n_have);

                        // a media chunk is decoded whole, past the batch cap and the kv-full retry
                        if (n_mtmd > 0) {
                            res_mm += n_mtmd;
                            break;
                        }

                        const int32_t n_left = slot.preempt_n_input() - n_have;

                        // [TAG_PREEMPT] A re-prefill keeps the room it was resumed into, or later restores take it and park it again with no progress.
                        if (slot.preempt_reprefill) {
                            res += (std::max(0, n_left) + 1 + preempt_n_spec(slot));
                            break;
                        }

                        // a prompt held in full needs no further cell: the builder re-evaluates its last token in the cell it frees, as preempt_n_need() counts
                        res_pmt += (std::max(0, std::min(n_batch, n_left)));
                        n_pmt++;
                    } break;
                default:
                    break;
            }
        }

        GGML_UNUSED(n_pmt); // counted for debugging only; clang -Wunused-but-set-variable under -Werror

        return res + res_mm + std::min(res_pmt, n_batch);
    }

    // [TAG_PREEMPT] Trim a just-started slot to its kept prefix first, or it is sized by the previous request's prompt.
    bool preempt_normalize_started_all() {
        bool res = false;

        for (auto & slot : slots) {
            const int32_t before = slot.prompt.n_tokens();

            preempt_normalize_started(slot);

            if (slot.prompt.n_tokens() < before) {
                SLT_INF(slot, "trimmed to the %d cells its request keeps ahead of the batch builder, %d released\n",
                        slot.prompt.n_tokens(), before - slot.prompt.n_tokens());
                res = true;
            }
        }

        return res;
    }

    // Restore the checkpoint the batch builder would pick for this prefix and trim to it; false (nothing changed) if it needs none or has none.
    bool preempt_trim_to_checkpoint(server_slot & slot, size_t n_keep) {
        const llama_pos pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);

        if (n_keep == 0 || pos_min == -1 || slot.prompt.checkpoints.empty()) {
            return false;
        }

        const auto reuse = slot.prompt.get_reuse((int32_t) n_keep, (int32_t) n_keep < slot.task->n_tokens(), n_swa_reuse, pos_min);

        if (!reuse.ckpt || reuse.n_past <= 0) {
            return false;
        }

        const auto & cur = *reuse.ckpt;

        if (!ckpt_load(slot, cur)) {
            SLT_WRN(slot, "%s", "failed to load the context checkpoint ahead of the batch builder, dropping the cached prompt\n");
            slot.prompt_clear();
            return true;
        }

        common_speculative_set_state(spec.get(), slot.id, cur.data_spec);

        slot.prompt.tokens.keep_first(reuse.n_past);
        slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);

        slot.preempt_ckpt_restored = true;

        SLT_INF(slot, "restored context checkpoint ahead of the batch builder (pos_max = %d, n_tokens = %" PRId64 ", n_past = %d)\n",
                cur.pos_max, cur.n_tokens, reuse.n_past);

        return true;
    }

    void preempt_normalize_started(server_slot & slot) {
        if (slot.state != SLOT_STATE_STARTED || !slot.task) {
            return;
        }

        const size_t n_keep = preempt_n_keep(slot);

        if (n_keep >= slot.prompt.tokens.size()) {
            return;
        }

        // A memory without partial removal aborts on one, so drop the whole stale sequence.
        const bool partial_ok = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART &&
                                (!ctx_dft || ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART);

        // [TAG_PREEMPT] A state that cannot be cut at the prefix (recurrent, or a window that moved past it) goes back to the context checkpoint
        // the batch builder would restore: dropped with the cells, the whole conversation is prefilled again. LLAMA_SERVER_PREEMPT_TRIM_CKPT=0: dropped
        if (preempt_trim_ckpt && preempt_trim_to_checkpoint(slot, n_keep)) {
            return;
        }

        if (!partial_ok) {
            slot.prompt.tokens.clear();
            slot.mem.seq_rm(slot.id, -1, -1);
            return;
        }

        slot.prompt.tokens.keep_first(n_keep);
        slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);

        // [TAG_PREEMPT] A sliding window holds only the newest cells: cut below them, nothing of the prefix is left, and the reuse check aborts on an empty sequence that claims tokens.
        if (n_keep > 0 && llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id) == -1) {
            slot.prompt.tokens.clear();
            slot.mem.seq_rm(slot.id, -1, -1);
        }
    }

    // `recompute`: the victim does not fit the host budget, so its cells are dropped instead of copied.
    server_slot * preempt_pick_victim(bool * recompute = nullptr) {
        int32_t n_running = 0;

        for (auto & slot : slots) {
            preempt_normalize_started(slot);
        }

        for (const auto & slot : slots) {
            if (slot.is_processing() && !slot.preempt_is_out()) {
                n_running++;
            }
        }

        if (n_running < 2) {
            // a conversation that does not fit alone is a real overflow
            return nullptr;
        }

        return preempt_pick_victim_fcfs(recompute);
    }

    // [TAG_PREEMPT] The most recently arrived resident, never the oldest, which always runs. Copied if the budget holds it, else dropped.
    server_slot * preempt_pick_victim_fcfs(bool * recompute) {
        // [TAG_PREEMPT] Beside held prompts the oldest can be the only eligible slot; parked, it is resumed first, so it would ping-pong at the window's end instead of finishing.
        const server_slot * oldest = nullptr;

        for (const auto & slot : slots) {
            if (slot.is_processing() && !slot.preempt_is_out() && slot.task && (!oldest || slot.task->id < oldest->task->id)) {
                oldest = &slot;
            }
        }

        const auto pick = [&](const server_slot * exempt) {
            server_slot * res = nullptr;

            for (auto & slot : slots) {
                if (&slot != exempt && preempt_victim_eligible(slot, nullptr, true) && (!res || slot.task->id > res->task->id)) {
                    res = &slot;
                }
            }

            return res;
        };

        server_slot * victim = pick(oldest);

        // [TAG_PREEMPT] Beside slots that cannot be parked (n_cmpl > 1, TTS, realtime transcription) the oldest may be the only one that can; parking it lets them finish. A held one would not take the cells,
        // nor would a member that waits for its parent's prompt, so they do not count: the oldest would be parked for nobody and come back at once, for ever.
        if (!victim && oldest) {
            for (const auto & slot : slots) {
                if (slot.is_processing() && !slot.preempt_is_out() && slot.state != SLOT_STATE_WAIT_OTHER && !preempt_parkable(slot) && !preempt_held(slot)) {
                    victim = pick(nullptr);
                    break;
                }
            }
        }

        if (victim && !preempt_fits_budget(*victim)) {
            // [TAG_PREEMPT] Without --preempt-recompute a generating victim the budget cannot swap stays resident.
            if (!recompute || !preempt_may_drop(*victim)) {
                return nullptr;
            }

            *recompute = true;
        }

        return victim;
    }

    static bool preempt_is_family(const server_slot & slot) {
        return slot.task && (slot.task->is_parent() || slot.task->is_child());
    }

    bool preempt_any_unparkable_running() const {
        for (const auto & slot : slots) {
            if (slot.is_processing() && !slot.preempt_is_out() && !preempt_parkable(slot)) {
                return true;
            }
        }

        return false;
    }

    // Cells a park of this slot releases; a prefix it shares with another sequence stays.
    int32_t preempt_n_freed_cells(const server_slot & slot) const {
        if (const int32_t n = preempt_kv_reclaim({ slot.id }); n >= 0) {
            return n;
        }

        return slot.prompt.n_tokens();
    }

    int32_t preempt_n_freed(const server_slot & slot) const {
        int32_t res = preempt_n_freed_cells(slot);

        if (slot.state == SLOT_STATE_GENERATING) {
            res += (1 + preempt_n_spec(slot));
        } else if (!preempt_held(slot)) {
            const int32_t n_have = preempt_n_retained(slot);
            const int32_t n_mtmd = preempt_n_mtmd_pending(slot, n_have);
            const int32_t n_left = slot.preempt_n_input() - n_have;

            if (n_mtmd == 0 && slot.preempt_reprefill) {
                res += (std::max(0, n_left) + 1 + preempt_n_spec(slot));  // as preempt_kv_reserve() charges it
            } else {
                res += (n_mtmd > 0 ? n_mtmd : std::max(0, std::min(prompt_group.size(llama_n_batch(ctx_tgt)), n_left)));
            }
        }

        return res;
    }

    // [TAG_PREEMPT] The one check every victim and rotation selector applies, and preempt_park() enforces: see server_task::preempt_resumable().
    static bool preempt_parkable(const server_slot & slot) {
        return slot.task && slot.task->preempt_resumable();
    }

    // [TAG_PREEMPT] Dropping cells is token-exact only for a slot that has not generated yet: its prompt restarts and nothing was sent.
    bool preempt_may_drop(const server_slot & slot) const {
        return params_base.preempt_recompute || slot.state != SLOT_STATE_GENERATING;
    }

    // [TAG_PREEMPT] Requests in flight (resident or parked) when only swap parks are allowed: one resident plus as many full-size states as the budget holds.
    int32_t preempt_max_active() const {
        const size_t budget = preempt_ram_budget();

        if (params_base.preempt_recompute || budget == SIZE_MAX || preempt_full_state == 0) {
            return INT32_MAX;
        }

        return (int32_t) std::min<size_t>(INT32_MAX - 1, budget / preempt_full_state) + 1;
    }

    // [TAG_PREEMPT] A request the admission bound can hold back. An n_cmpl > 1 request is held as one, by its parent: it needs no swap itself, but the
    // cells it takes are never given back before it ends, so every other request in flight must fit the swaps.
    static bool preempt_boundable(const server_slot & slot) {
        return preempt_parkable(slot) || (slot.task && slot.task->is_parent());
    }

    // [TAG_PREEMPT] A never-started request waits while the requests in flight already use every swap the budget can hold; released in arrival order.
    // A newer request can be in flight already: a request gets its id before its sampling parameters are read, and joins the queue after that.
    bool preempt_concurrency_held(const server_slot & slot) const {
        if (params_base.preempt_recompute || !slot.task || slot.state != SLOT_STATE_STARTED || slot.n_preempt > 0 || slot.preempt_passes ||
            !preempt_boundable(slot) || !preempt_last_resort_possible()) {
            return false;
        }

        const int32_t n_max = preempt_max_active();

        if (n_max == INT32_MAX) {
            return false;
        }

        int32_t n_active = 0;

        for (const auto & other : slots) {
            if (&other == &slot || !other.task || !other.is_processing() || other.task->is_child()) {
                continue;
            }

            // an older one is in flight, or starts first
            n_active += other.task->id < slot.task->id || preempt_newer_in_flight(other);
        }

        return n_active >= n_max;
    }

    // [TAG_PREEMPT] Whether an older request that has not started counts this newer one. Not one that waits for its own start or for the prompt of its
    // donor (which can be the older one), nor one that may never end: the older one would wait for it for ever.
    bool preempt_newer_in_flight(const server_slot & slot) const {
        const bool waits = slot.state == SLOT_STATE_WAIT_OTHER || (slot.state == SLOT_STATE_STARTED && slot.n_preempt == 0 && preempt_boundable(slot));

        return !waits && !preempt_endless(slot);
    }

    // [TAG_PREEMPT] A never-started prompt that waits holds only the cached prefix of its previous request, which saves a re-prefill and nothing else.
    // It goes to the prompt cache, as an idle chat does, and is loaded again when the request starts.
    void preempt_drop_cached(server_slot & slot, const char * why) {
        SLT_INF(slot, "drops its cached prompt of %d tokens: it waits, and %s\n", slot.prompt.n_tokens(), why);

        if (params_base.cache_idle_slots && slot.task && slot_reuses_prefix(*slot.task)) {
            if (save_prompt(slot)) {
                prompt_cache->update();
            }

            slot.prompt_load_later = true;  // also when an equal prompt was in the cache already
        }

        slot.prompt_clear();
        slot.preempt_ckpt_restored = false;
    }

    // SPDX-SnippetBegin
    // Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
    // SPDX-License-Identifier: AGPL-3.0-only
    // SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
    // LLAMA_SERVER_CACHE_WAIT: a saved chat that fits into the KV cache alone, but not beside the one chat that writes, waits once for
    // that chat. Without it the whole prompt is read again, and the other chat writes at the speed of the prompt's batches meanwhile.
    // 0 (default) = off, 1 = on with the limits below, larger = wait at most that many ms.
    static int64_t cache_wait_ms() {
        static const int64_t ms = [] {
            const char * v = getenv("LLAMA_SERVER_CACHE_WAIT");
            return v ? std::max<int64_t>(0, atoll(v)) : 0;
        }();
        return ms;
    }

    // the only chat in flight, if it writes: not a prompt that is read, a parked chat, or one that may never end. Others that have not started do not count
    const server_slot * cache_wait_writer() const {
        const server_slot * writer = nullptr;
        for (const auto & other : slots) {
            if (!other.is_processing() || (other.state == SLOT_STATE_STARTED && other.prompt.n_tokens() == 0 && other.n_preempt == 0)) {
                continue;
            }
            if (writer || other.state != SLOT_STATE_GENERATING || !other.task || other.task->type != SERVER_TASK_TYPE_COMPLETION ||
                    preempt_is_family(other) || other.preempt_passes || preempt_endless(other)) {
                return nullptr;
            }
            writer = &other;
        }
        return writer;
    }

    // how long to wait at most, in us
    int64_t cache_wait_limit(const server_slot & writer, int32_t need) const {
        if (cache_wait_ms() > 1) {
            return cache_wait_ms()*1000;
        }

        // the time to read the prefix again, only known once the server has read that many tokens
        const auto & read = metrics.prompt;
        if (read.count < (uint64_t) need) {
            return 0;
        }
        const double t_read = (double) read.time/read.count*need;

        // nobody knows when a reply ends, and a wait for nothing comes on top of the reading: a tenth of it at most
        double res = std::min(15e6, 0.1*t_read);

        // the token limit of the reply is the latest end: when it comes in less than half of that time, waiting is shorter in any case
        if (writer.n_remaining() >= 0 && writer.stats.n_gen >= 8) {
            const double t_end = 1.1*writer.n_remaining()*writer.stats.t_gen_us()/writer.stats.n_gen;
            if (t_end < 0.5*t_read) {
                res = std::max(res, t_end);
            }
        }
        return (int64_t) res;
    }

    // the saved prefix of `need` tokens did not fit: wait for the chat that writes, if its cells are the reason. Once per request
    void cache_wait_start(server_slot & slot, int32_t need) {
        if (need <= 0 || slot.cache_wait_until != 0 || slot.n_preempt || slot.preempt_reprefill || slot.preempt_passes ||
                slot.task->type != SERVER_TASK_TYPE_COMPLETION || slot.task->tokens.n_media() > 0 || preempt_is_family(slot) ||
                slot.alora_invocation_start > 0 || slot.task->n_tokens_shared > 0 ||
                slot.task->n_tokens() > kv_cells_now() || llama_kv_lend_stuck_cells(ctx_tgt)) {
            return;
        }

        const auto * writer = cache_wait_writer();
        std::string msg;
        error_type type = ERROR_TYPE_SERVER;
        if (!writer || slot_prompt_rejected(slot, msg, type)) {
            return;
        }

        // the writer has all cells that are in use, and they are too many
        int32_t owned = 0;
        const llama_seq_id seq = writer->id;
        const int32_t used = llama_memory_n_cells_used(preempt_kv_mem(), &seq, 1, &owned);
        if (used <= n_ctx - need || owned != used) {
            return;
        }

        const int64_t limit = cache_wait_limit(*writer, need);
        if (limit <= 0) {
            return;
        }
        slot.cache_wait_until = ggml_time_us() + limit;
        slot.cache_wait_task  = writer->task->id;
        SLT_INF(slot, "its saved chat of %d tokens does not fit beside task %d that writes: waits for it, at most %.1f s (LLAMA_SERVER_CACHE_WAIT)\n",
                need, slot.cache_wait_task, limit/1e6);
    }

    // whether the slot still waits. The end is only decided here, before the restore is tried again, so that a batch in between does not start the prompt.
    bool cache_wait_goes_on(server_slot & slot) {
        if (slot.cache_wait_until <= 0) {
            return false;
        }
        const auto * writer = cache_wait_writer();
        const bool   writes = writer && writer->task->id == slot.cache_wait_task;
        if (writes && ggml_time_us() < slot.cache_wait_until) {
            notice_wait(slot);
            return true;
        }
        slot.cache_wait_until = -1;
        SLT_INF(slot, "%s\n", writes ? "the other chat still writes: no longer waits for it" : "the other chat has ended or another prompt has started: tries its saved chat again");
        return false;
    }
    // SPDX-SnippetEnd

    // [TAG_PREEMPT] A request that starts now gets its saved chat back from the prompt cache, if there was no room for it at its launch. Else the whole
    // chat was read again: with three chats on two recurrent state rows that was nearly every turn.
    void preempt_load_waiting() {
        for (auto & slot : slots) {
            if (cache_wait_goes_on(slot)) {
                continue;
            }

            if (!slot.prompt_load_later || slot.state != SLOT_STATE_STARTED || !slot.task || slot.prompt.n_tokens() > 0 || preempt_held(slot)) {
                continue;
            }

            if (!prompt_cache || !slot_reuses_prefix(*slot.task)) {
                slot.prompt_load_later = false;
                continue;
            }

            const auto lora = get_task_lora(*slot.task);

            // [TAG_KVU_RSROWS] idle slots can still hold the rows
            const bool is_better = preempt_rs_rows > 0 && prompt_cache->has_better(slot.prompt, slot.task->tokens, lora, slot.n_ctx);
            while (is_better && !preempt_rs_free(slot) && try_clear_idle_slots()) {
            }

            // the chat it has waited for is saved now, and that copy must not push out the one it has waited with
            if (slot.cache_wait_until != 0) {
                int   lcp    = 0;
                float f_keep = -1.0f;
                const auto it = prompt_cache->find_better(slot.prompt, slot.task->tokens, lora, lcp, f_keep);
                // the save of a chat removes the saved prompts that it starts with
                const bool stays = it != prompt_cache->states.cend() && std::none_of(slots.begin(), slots.end(), [&](const server_slot & other) {
                    return !other.is_processing() && other.prompt.tokens.get_common_prefix(it->prompt.tokens) == it->prompt.tokens.size();
                });
                prompt_cache->keep = stays ? &*it : nullptr;
            }

            int32_t   need   = 0; // the cells that were missing
            int32_t * p_need = cache_wait_ms() > 0 ? &need : nullptr;
            bool loaded = slot.prompt_load(*prompt_cache, slot.task->tokens, lora, p_need);
            while (!loaded && try_clear_idle_slots()) {
                loaded = slot.prompt_load(*prompt_cache, slot.task->tokens, lora, p_need);
            }
            prompt_cache->keep = nullptr;

            // no room yet: it starts without, or is parked before its first token and tries again when it comes back
            if (!loaded) {
                slot.prompt_clear();
                cache_wait_start(slot, need);
                continue;
            }

            slot.prompt_load_later = false;

            if (slot.prompt.n_tokens() > 0) {
                SLT_INF(slot, "loaded its saved prompt of %d tokens at its start\n", slot.prompt.n_tokens());
                prompt_cache->update();
            }
        }
    }

    // [TAG_PREEMPT] Under pressure the prompts outside the admission bound, and held n_cmpl > 1 prompts, which cannot be parked, give up their cells first (newest first) and keep waiting. Parked
    // instead, they would spend the swaps promised to the requests in flight and come back past the bound.
    // A slot waiting for a prompt donor gets that slot's cells in place of its own, and nothing else can move them meanwhile.
    bool preempt_release_waiting(bool donor_only = false) {
        server_slot * res = nullptr;

        for (auto & slot : slots) {
            const bool on_donor = slot.state == SLOT_STATE_WAIT_OTHER && slot.id_slot_donor != -1;
            const bool on_bound = !donor_only && slot.state == SLOT_STATE_STARTED &&
                (preempt_concurrency_held(slot) || (preempt_is_family(slot) && preempt_held(slot)));

            if ((on_donor || on_bound) && slot.prompt.n_tokens() > 0 && (!res || slot.task->id > res->task->id)) {
                res = &slot;
            }
        }

        if (!res) {
            return false;
        }

        preempt_drop_cached(*res, "the requests in flight need the cells");

        return true;
    }

    // [TAG_PREEMPT] Whether the head comes back once every held prompt has left the cache: they take no step, so the head need not wait its turn for them.
    bool preempt_held_make_room(const server_slot & head) const {
        int32_t n_held = 0;

        for (const auto & slot : slots) {
            if (preempt_held(slot)) {
                n_held += slot.prompt.n_tokens();
            }
        }

        if (n_held == 0) {
            return false;
        }

        const int32_t n_ctx  = kv_cells_now(); // in place of the member
        const int32_t n_left = std::max(0, preempt_kv_used() + preempt_kv_reserve() - n_held);
        const int32_t margin = n_left == 0 ? 0 : preempt_n_margin();

        if (n_left + preempt_n_need(head) + margin > (int32_t) n_ctx) {
            return false;
        }

        const int64_t projected = preempt_kv_projected();
        const int32_t n_final   = preempt_n_final(head);

        return n_left == 0 || projected < 0 || n_final < 0 || projected - n_held + n_final + margin <= (int64_t) n_ctx;
    }

    bool preempt_victim_eligible(server_slot & slot, const server_slot * exempt, bool recompute) {
        // Before the batch is built every slot is at a token boundary; a slot holding no cells is still worth parking.
        // In the middle of a batch a prompt whose last tokens are in it counts too: giving the batch up makes it a prompt being read again.
        if (slot.state != SLOT_STATE_GENERATING &&
            slot.state != SLOT_STATE_PROCESSING_PROMPT &&
            slot.state != SLOT_STATE_STARTED &&
            !(slot.state == SLOT_STATE_DONE_PROMPT && preempt_in_batch)) {
            return false;
        }

        if (&slot == exempt) {
            return false;
        }

        if (preempt_held(slot) && slot.prompt.n_tokens() == 0) {
            return false;
        }

        if (!preempt_parkable(slot)) {
            return false;
        }

        // A started slot about to be rejected gets its own 4xx; a park notice would turn it into 200 plus an in-stream error.
        if (slot.state == SLOT_STATE_STARTED) {
            std::string msg;
            error_type  type = ERROR_TYPE_SERVER;

            if (slot_prompt_rejected(slot, msg, type)) {
                return false;
            }
        }

        if (!recompute && !preempt_fits_budget(slot)) {
            return false;
        }

        return true;
    }

    // [TAG_PREEMPT] The oldest parked slot: no never-resident newer prompt may take its cells.
    const server_slot * preempt_reserved_for = nullptr;

    void preempt_update_reservation() {
        const server_slot * head = nullptr;

        for (const auto & slot : slots) {
            if (slot.state == SLOT_STATE_PARKED && (!head || preempt_resumes_before(slot, *head))) {
                head = &slot;
            }
        }

        // the oldest parked request holds its room against newer ones at once
        preempt_reserved_for = head;
    }

    // the parking side of LLAMA_SERVER_PASS_PAUSED: one new request at a time may run while older ones are parked and cannot come back yet. As in
    // server_slot_sched::can_pass_paused() its prompt and its reply fit next to the running requests and next to each parked one. It also needs a
    // recurrent state row, and room in --preempt-ram that does not stop the rotation of a running request
    bool preempt_can_pass(const server_slot & slot) {
        if (slot.state != SLOT_STATE_STARTED || slot.n_preempt > 0 || !preempt_held(slot) || !server_slot_sched::is_pass_task(*slot.task)) {
            return false;
        }

        const int32_t n_ctx   = std::min(kv_cells_now(), (int32_t) llama_n_ctx(ctx_tgt));
        const int32_t n_max   = slot_sched.n_pass_max(*slot.task, n_ctx);
        const int64_t n_gen   = (int64_t) (n_max > 0 ? n_max : slot.task->params.n_predict) + 1 + preempt_n_spec_max();
        const int64_t n_new   = slot.task->n_tokens() + n_gen;
        const int64_t n_cells = n_ctx - preempt_n_margin();

        int64_t n_running = 0;
        int32_t n_rows    = 1;
        int32_t n_largest = 0; // running request

        const server_slot * running = nullptr;

        for (const auto & other : slots) {
            if (&other == &slot || !other.is_processing()) {
                continue;
            }

            if (other.preempt_passes) {
                return false;
            }

            if (other.state == SLOT_STATE_PARKED) {
                if (preempt_n_need(other) + n_gen + n_new > n_cells) {
                    return false;
                }
                continue;
            }

            const bool    held = preempt_held(other);
            const int32_t n    = held ? other.prompt.n_tokens() : std::max(other.prompt.n_tokens(), other.state == SLOT_STATE_GENERATING ? 0 : other.preempt_n_input());

            n_running += n + (held ? 0 : n_gen);
            n_rows    += preempt_rs_holds(other);

            if (!held && n > n_largest) {
                n_largest = n;
                running   = &other;
            }
        }

        // nobody runs: the head comes back by itself
        if (!running || n_running + n_new > n_cells || (preempt_rs_rows > 0 && n_rows > preempt_rs_rows)) {
            return false;
        }

        const size_t budget = preempt_ram_budget();

        if (budget == SIZE_MAX || params_base.preempt_recompute) {
            return true;
        }

        // an upper bound: the part that does not grow with the tokens, as the running request has it, plus a share of the whole cache
        const size_t n_fixed = llama_state_seq_get_size_ext(ctx_tgt, running->id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) +
            (ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, running->id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) : 0);

        const auto size_of = [&](int64_t n) {
            return n_fixed + (size_t) ((double) preempt_full_state * n / n_ctx);
        };

        const size_t used = preempt_ram_used() + size_of(n_new);

        return used <= budget && (used + size_of(n_largest) <= budget || used - size_of(n_new) + size_of(n_largest) > budget);
    }

    void preempt_update_pass() {
        if (slot_sched.pass_paused == 0) {
            return;
        }

        server_slot * next = nullptr;

        for (auto & slot : slots) {
            if (!preempt_reserved_for || slot.preempt_is_out()) {
                slot.preempt_passes = false;
            }

            if (preempt_reserved_for && (!next || (slot.task && slot.task->id < next->task->id)) && slot.task && preempt_can_pass(slot)) {
                next = &slot;
            }
        }

        if (next) {
            next->preempt_passes = true;
            SLT_INF(*next, "starts although slot %d is parked: prompt and reply fit next to the older requests\n", preempt_reserved_for->id);
        }

        // it has written what was counted for it: it waits behind the older ones
        for (auto & slot : slots) {
            if (!slot.preempt_passes || slot.state != SLOT_STATE_GENERATING) {
                continue;
            }

            const int32_t n_max = slot_sched.n_pass_max(*slot.task, std::min(kv_cells_now(), (int32_t) llama_n_ctx(ctx_tgt)));

            if (n_max > 0 && (int32_t) slot.stats.n_gen >= n_max && preempt_fits_budget(slot) && preempt_park(slot)) {
                slot.preempt_passes = false;
                SLT_WRN(slot, "%d tokens written while an older request is parked, parking this one until that one goes on\n", (int32_t) slot.stats.n_gen);
            }
        }
    }

    // only requests that have passed the head run
    bool preempt_only_passed() const {
        bool res = false;

        for (const auto & slot : slots) {
            if (slot.is_processing() && !slot.preempt_is_out() && !slot.preempt_passes && !preempt_held(slot)) {
                return false;
            }
            res = res || slot.preempt_passes;
        }

        return res;
    }

    // the head could come back without the request that has passed it: that one is held or rotated out like any other now
    void preempt_end_pass(const server_slot & head) {
        for (auto & slot : slots) {
            if (!slot.preempt_passes) {
                continue;
            }

            const int32_t n_cells   = kv_cells_now();
            const int32_t n_left    = preempt_kv_used() + preempt_kv_reserve() - preempt_n_freed(slot) + preempt_n_margin();
            const int64_t projected = preempt_only_passed() ? -1 : preempt_kv_projected();
            const int32_t n_final   = preempt_n_final(head);

            if (n_left + preempt_n_need(head) <= n_cells && (projected < 0 || n_final < 0 || projected + n_final + preempt_n_margin() <= n_cells)) {
                slot.preempt_passes = false;
            }
        }
    }

    // [TAG_PREEMPT] Whether any request takes a step: neither parked, nor held, nor waiting for another one's prompt. If none does, no cell ever comes
    // free by itself.
    bool preempt_any_step() const {
        for (const auto & slot : slots) {
            if (slot.is_processing() && !slot.preempt_is_out() && slot.state != SLOT_STATE_WAIT_OTHER && !preempt_held(slot)) {
                return true;
            }
        }

        return false;
    }

    // [TAG_PREEMPT] The newest held request gives up its cells: a prompt that has not started drops its cached prefix, one under way is parked.
    bool preempt_release_held() {
        server_slot * res = nullptr;

        for (auto & slot : slots) {
            if (slot.is_processing() && !slot.preempt_is_out() && slot.prompt.n_tokens() > 0 && preempt_held(slot) &&
                    (slot.state == SLOT_STATE_STARTED || preempt_parkable(slot)) && (!res || preempt_rank(slot) > preempt_rank(*res))) {
                res = &slot;
            }
        }

        if (!res) {
            return false;
        }

        if (res->state == SLOT_STATE_STARTED) {
            preempt_drop_cached(*res, "nobody runs, so the oldest parked request needs the cells");
            return true;
        }

        return preempt_park(*res, !preempt_fits_budget(*res));
    }

    // [TAG_PREEMPT] A request that may never end by itself: a realtime transcription, or no output limit with context shift.
    bool preempt_endless(const server_slot & slot) const {
        return slot.is_processing() && slot.task && (slot.audio_stream || slot.task->type == SERVER_TASK_TYPE_REALTIME ||
                slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT || (params_base.ctx_shift && slot.n_remaining() < 0));
    }

    // [TAG_PREEMPT] An n_cmpl > 1 request needs all its slots at once. Single requests that came later took every slot that got free, so with parks a
    // stream of them passed it without a limit. They wait for it now, in the order of arrival, unless too many slots run without an end: then it cannot
    // start whatever they do.
    bool preempt_older_parent_waits(const server_task & task) {
        if (params_base.preempt_ram_mib == 0) {
            return false;
        }

        size_t n_ending = 0;
        for (const auto & slot : slots) {
            n_ending += !preempt_endless(slot);
        }

        return queue_tasks.any_deferred([&](const server_task & other) {
            const bool on_endless = other.id_slot != -1 && preempt_endless(slots[other.id_slot % slots.size()]);
            return other.is_parent() && other.id < task.id && !on_endless && other.child_tasks.size() + 1 <= n_ending;
        });
    }

    // [TAG_PREEMPT] Resume order: arrival.
    bool preempt_resumes_before(const server_slot & a, const server_slot & b) const {
        return preempt_rank(a) < preempt_rank(b);
    }

    // [TAG_PREEMPT] fcfs order: twice the task id, or just behind the head a slot was rotated out for, or it would resume at once ahead of it.
    static int64_t preempt_rank(const server_slot & slot) {
        return slot.preempt_rank >= 0 ? slot.preempt_rank : 2 * (int64_t) slot.task->id;
    }

    // [TAG_PREEMPT] A request that cannot be parked (n_cmpl > 1) pushes even the oldest one out when it needs cells. So it does not start before an older
    // resumed request has had its turn (preempt_served()), or a stream of them would swap that one in and out without progress.
    bool preempt_turn_held(const server_slot & slot) const {
        if (slot.state != SLOT_STATE_STARTED || !preempt_is_family(slot) || !preempt_last_resort_possible()) {
            return false;
        }

        for (const auto & other : slots) {
            if (&other != &slot && other.is_processing() && !other.preempt_is_out() && other.n_preempt > 0 && preempt_parkable(other) &&
                    other.task->id < slot.task->id && !preempt_served(other)) {
                return true;
            }
        }

        return false;
    }

    // [TAG_PREEMPT] A never-resident prompt waits while the head's reservation stands. Re-prefills, resumed prompts, and empty or rejected prompts go on.
    bool preempt_held(const server_slot & slot) const {
        if (slot.cache_wait_until > 0 || preempt_concurrency_held(slot)) {
            return true;
        }

        // [TAG_KVU_RSROWS] no free recurrent state row
        if (preempt_rs_held(slot)) {
            return true;
        }

        if (preempt_turn_held(slot)) {
            return true;
        }

        if (!preempt_reserved_for || &slot == preempt_reserved_for || !slot.task || slot.preempt_passes) {
            return false;
        }

        if (slot.n_preempt > 0 || slot.preempt_reprefill) {
            return false;
        }

        // [TAG_PREEMPT] An n_cmpl > 1 prompt being processed cannot be parked or rotated, so holding it keeps the head from the cells it sits on. One that
        // has not started only sits on the slot's previous prompt, which is dropped for the head: let through, a stream of them kept the head out for ever.
        if (preempt_is_family(slot) && slot.prompt.n_tokens() > 0 && slot.state != SLOT_STATE_STARTED) {
            return false;
        }

        if (slot.task->id < preempt_reserved_for->task->id) {
            return false;
        }

        if (slot.state == SLOT_STATE_STARTED) {
            if (slot.preempt_input().empty()) {
                return false;
            }

            std::string msg;
            error_type  type = ERROR_TYPE_SERVER;

            return !slot_prompt_rejected(slot, msg, type);
        }

        if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
            return slot.task->id > preempt_reserved_for->task->id;
        }

        return false;
    }

    void preempt_log_held(server_slot & slot) {
        if (slot.cache_wait_until > 0 || slot.preempt_hold_logged) {
            return;
        }

        slot.preempt_hold_logged = true;

        // [TAG_KVU_RSROWS]
        if (preempt_rs_held(slot) && !preempt_concurrency_held(slot)) {
            SLT_INF(slot, "request waits: the %d recurrent state rows (--kv-resident-seqs) are held or promised to older requests%s\n",
                    preempt_rs_rows, preempt_rs_need(slot) > 1 ? " (an n_cmpl family takes one per member)" : "");
            return;
        }

        if (preempt_concurrency_held(slot) || !preempt_reserved_for) {
            SLT_INF(slot, "request waits: %d requests in flight already use every swap --preempt-ram %d MiB can hold (--preempt-recompute is off)\n",
                    preempt_max_active(), params_base.preempt_ram_mib);
            return;
        }

        SLT_INF(slot, "prompt held: slot %d has been parked %.1f s and is owed the cells first\n",
                preempt_reserved_for->id, (ggml_time_us() - preempt_reserved_for->t_preempt_us) / 1e6);
    }

    // [TAG_PREEMPT] A prompt can be parked partway through. Its remaining prefill is not generation.
    static int64_t preempt_service_start(const server_slot & slot) {
        if (slot.n_preempt == 0) {
            return slot.stats.t_prompt_last;
        }

        static const bool decode_time = [] {
            const char * env = getenv("LLAMA_SERVER_PREEMPT_DECODE_TIME");
            return env == nullptr || strcmp(env, "0") != 0;
        }();

        return decode_time ? std::max(slot.t_preempt_resume_us, slot.stats.t_prompt_last) : slot.t_preempt_resume_us;
    }

    // [TAG_PREEMPT] A resumed slot is not rotated out before PREEMPT_ROTATE_MIN_GEN tokens (or one token and PREEMPT_ROTATE_US), so two slots cannot swap cells without progress.
    bool preempt_served(const server_slot & slot) const {
        const int32_t n_gen = (int32_t) slot.stats.n_gen - slot.n_gen_resume;

        const int64_t t_from = preempt_service_start(slot);

        return n_gen >= PREEMPT_ROTATE_MIN_GEN ||
               (n_gen > 0 && ggml_time_us() - t_from >= PREEMPT_ROTATE_US);
    }

    // [TAG_PREEMPT] Time until a resident ends by itself, at its generation rate this turn; -1 if it may never end (it context-shifts, or may shift with no output limit).
    int64_t preempt_us_to_end(const server_slot & slot) const {
        if (slot.n_ctx_shift > 0 || (params_base.ctx_shift && slot.n_remaining() < 0)) {
            return -1;
        }

        int64_t n_left = slot.n_remaining() >= 0 ? slot.n_remaining() : INT32_MAX;

        if (!params_base.ctx_shift) {
            n_left = std::min<int64_t>(n_left, std::max(0, slot.n_ctx - slot.prompt.n_tokens()));
        }

        const int32_t n_gen  = (int32_t) slot.stats.n_gen - slot.n_gen_resume;
        const int64_t t_from = preempt_service_start(slot);

        if (n_gen <= 0) {
            return INT64_MAX;
        }

        return (int64_t) std::min<double>((double) n_left * (double) (ggml_time_us() - t_from) / n_gen, (double) INT64_MAX / 2);
    }

    // [TAG_PREEMPT] Set by every park and cleared by the first scan that finds nobody out, so an idle or disabled server skips the slot scans.
    bool preempt_maybe_out = false;

    bool preempt_any_out() {
        if (!preempt_maybe_out) {
            return false;
        }

        for (const auto & slot : slots) {
            if (slot.preempt_is_out()) {
                return true;
            }
        }

        preempt_maybe_out = false;

        return false;
    }

    // [TAG_PREEMPT] Sync parks finish here, async ones are counted by update_preempt_copies() when they land. The notice is sent with the save, since the slot is already detached and silent.
    bool preempt_park(server_slot & slot, bool recompute = false) {
        if (!preempt_parkable(slot)) {
            SLT_WRN(slot, "%s", "not parked: this slot cannot be resumed by replaying its prompt\n");
            return false;
        }

        preempt_maybe_out = true;

        // [TAG_PREEMPT] What the pool holds and what only this slot holds, read before the park and checked after it: a memory that
        // claims shared cells must give them back, or the scheduler would keep choosing victims that free nothing.
        int32_t n_expect = -1;
        const int32_t n_used_before = preempt_kv_mem() ? llama_memory_n_cells_used(preempt_kv_mem(), &slot.id, 1, &n_expect) : -1;

        // the cached prompts make room for the parked state. a park is never refused for want of RAM here: a request could end with an error
        if (!recompute && prompt_cache && !prompt_cache->states.empty()) {
            relieve_ram(slot.preempt_state_extra());
        }

        // [TAG_PREEMPT] Budget checks do not guarantee the allocation; preempt_save() unwinds on failure, so fall back to a recompute park.
        if (!recompute && ckpt_fork_min > 0) {
            const size_t size = slot.preempt_state_extra();
            ckpt_settle(slot, size, size, true);
        }
        if (!recompute && !slot.preempt_save()) {
            SLT_WRN(slot, "%s", "the park could not take the host memory the budget allowed, so it drops its cells instead and the resume re-prefills its tokens\n");

            recompute = true;
        }

        // [TAG_PREEMPT] A generating sequence is not dropped without --preempt-recompute: it stays resident and keeps its output exact.
        if (recompute && !preempt_may_drop(slot)) {
            SLT_DBG(slot, "%s", "not parked: the budget cannot swap it and --preempt-recompute is off\n");
            return false;
        }

        if (recompute) {
            if (!slot.preempt_save_recompute()) {
                return false;
            }

            if (!preempt_recompute_logged) {
                preempt_recompute_logged = true;

                SRV_WRN("preemption: --preempt-ram %d MiB holds no further parked sequence, so a park drops its cells and the resume re-prefills its tokens\n",
                        params_base.preempt_ram_mib);
            }
        }

        if (slot.state == SLOT_STATE_PARKED) {
            metrics.n_preempt++;
        }

        if (slot.preempt_recompute) {
            metrics.n_preempt_recompute++;
        }

        if (n_used_before >= 0) {
            const int32_t n_freed = n_used_before - llama_memory_n_cells_used(preempt_kv_mem(), nullptr, 0, nullptr);

            SLT_INF(slot, "park freed %d of %d cells (%d held only by this slot)\n", n_freed, n_used_before, n_expect);

            if (n_freed < n_expect) {
                SLT_WRN(slot, "park freed fewer cells than it was chosen for: %d of %d\n", n_freed, n_expect);
            }
        }

        // a prompt that waited behind the prompts of other slots has told its stream already, see notice_wait()
        if (!slot.wait_notified) {
            send_preempt_notice(slot, true);
        }
        slot.wait_notified = false;
        slot.t_wait_us     = 0;

        return true;
    }

    // [TAG_PREEMPT] Run the pending shift now: a park before the next decode would save moved positions with unshifted K, and removing the sequence drops the pending deltas.
    void preempt_apply_shift() {
        if (!preempt_shift_pending) {
            return;
        }

        // nothing can be parked: leave the shift to llama_decode(), which applies it together with any later one
        if (!preempt_last_resort_possible()) {
            preempt_shift_pending = false;
            return;
        }

        preempt_shift_pending = false;

        // a shift that did not complete stays recorded: a park now would save moved positions with unshifted K and drop the pending deltas
        if (llama_memory_update(ctx_tgt) < 0 || (ctx_dft && llama_memory_update(ctx_dft) < 0)) {
            throw std::runtime_error("the KV cache shift did not complete");
        }
    }

    void update_preemption() {
        preempt_reserved_for = nullptr;

        if (!params_base.kv_unified || slots.size() < 2) {
            return;  // a cache per slot: no slot can take another's cells
        }

        if (!llama_get_memory(ctx_tgt)) {
            return;  // no cache (embedding model): nothing to park
        }

        const bool any_out = preempt_any_out();

        if (params_base.preempt_ram_mib == 0 && !any_out) {
            return;
        }

        if (params_base.preempt_ram_mib == 0 || preempt_recurrent || preempt_unshared) {
            return;  // --preempt-ram 0, or no shared pool of cells: retry ladder only
        }

        const int32_t n_ctx = kv_cells_now(); // in place of the member
        const int32_t n_cells = n_ctx;

        // [TAG_KVU_RSROWS] before a parked slot asks for a row
        while (preempt_rs_release_over()) {
        }

        // nobody parked: nothing to resume
        while (any_out) {
            preempt_update_reservation();

            std::vector<server_slot *> parked;

            for (auto & slot : slots) {
                if (slot.state == SLOT_STATE_PARKED) {
                    parked.push_back(&slot);
                }
            }

            if (parked.empty()) {
                break;
            }

            // head of line: only the first parked request in arrival order may resume
            std::sort(parked.begin(), parked.end(), [this](const server_slot * a, const server_slot * b) {
                return preempt_resumes_before(*a, *b);
            });

            parked.resize(1);

            server_slot * best = nullptr;

            // against the whole context, not n_cells: a KV that could not grow is tried again by the decode of the resumed request
            const auto impossible = std::find_if(parked.begin(), parked.end(),
                    [this](const server_slot * slot) { return preempt_n_need(*slot) > this->n_ctx; });

            if (impossible != parked.end()) {
                SLT_WRN(**impossible, "parked sequence of %d tokens cannot fit the pool of %d cells even alone, failing it\n",
                        preempt_n_need(**impossible), this->n_ctx);
                send_error(**impossible, "Context size has been exceeded.");
                (*impossible)->release();
                continue;
            }

            // Room for the sequence and everyone's next step, or the resume preempts somebody at once; with nobody resident an exact fit is allowed.
            for (;;) {
                const int32_t occupied = preempt_kv_used() + preempt_kv_reserve();
                const int32_t margin   = occupied == 0 ? 0 : preempt_n_margin();

                // [TAG_PREEMPT] With every resident bounded, also wait until all of them can reach their output limit beside it, or the growth parks someone again.
                const int64_t projected = occupied == 0 ? 0 : preempt_only_passed() ? -1 : preempt_kv_projected();

                for (auto * slot : parked) {
                    // [TAG_KVU_RESIDENT] the SWA cache is a second pool when it holds fewer windows than slots
                    if (!preempt_swa_room(*slot)) {
                        continue;
                    }

                    // [TAG_KVU_RSROWS] and the recurrent state rows a third one
                    if (!preempt_rs_room(*slot)) {
                        continue;
                    }

                    // [TAG_PREEMPT] In an empty cache the head always resumes. It may end past the cells a lent KV has while it cannot grow (n_cells < n_ctx),
                    // but only a decode tries the growth again: waiting for it with nobody running would never end.
                    if (occupied == 0) {
                        best = slot;
                        break;
                    }

                    if (occupied + preempt_n_need(*slot) + margin <= n_cells &&
                        (projected < 0 || preempt_n_final(*slot) < 0 || projected + preempt_n_final(*slot) + margin <= (int64_t) n_cells)) {
                        best = slot;
                        break;
                    }
                }

                if (best) {
                    break;
                }

                if (preempt_normalize_started_all()) {
                    continue;
                }

                if (!try_clear_idle_slots() && !preempt_release_waiting(/* donor_only */ true)) {
                    break;
                }
            }

            // [TAG_PREEMPT] Nobody takes a step, so waiting would never end, however few cells are in use: the held requests give theirs up one by one, until
            // the head fits or the cache is empty. With nothing left to give up it resumes all the same, and goes on or ends with an error.
            if (!best && !preempt_any_step()) {
                if (preempt_release_held()) {
                    continue;
                }

                best = parked.front();
            }

            // Nothing fits: once the head has waited its turn, park a resident, since one may hold the room indefinitely.
            // [TAG_PREEMPT] Held prompts on cells go at once when that is enough: with nobody else resident nothing would ever move them.
            if (!best) {
                server_slot * head = parked.front();

                preempt_end_pass(*head);

                const bool waited    = ggml_time_us() - head->t_preempt_us >= PREEMPT_ROTATE_US;
                const bool held_room = preempt_held_make_room(*head);

                if (waited || held_room) {
                    const int32_t occupied = preempt_kv_used() + preempt_kv_reserve();
                    const int32_t need     = preempt_n_need(*head);
                    const int32_t margin   = preempt_n_margin();

                    // [TAG_PREEMPT] The margin is charged on what stays resident after the rotation; with nobody left an exact fit is allowed, as on restore.
                    auto room_after = [&](int32_t n_freed) {
                        const int32_t n_left = occupied - n_freed;

                        return n_left + need + (n_left <= 0 ? 0 : margin) <= n_cells;
                    };

                    server_slot * pick           = nullptr;
                    bool          pick_enough    = false;
                    bool          budget_refused = false;
                    bool          recompute      = false;
                    int32_t       n_freed_all    = 0;

                    auto rotate_pick = [&](bool with_recompute) {
                        n_freed_all = 0;

                        // [TAG_PREEMPT] A prefix two candidates share is freed only if both go, so all of them are read together.
                        std::vector<llama_seq_id> seqs_all;
                        int32_t                   n_steps_all = 0;
                        int32_t                   n_pick      = 0;

                        for (auto & slot : slots) {
                            // [TAG_PREEMPT] Residents that have had their service since resuming, and held prompts sitting on cells.
                            const bool held = preempt_held(slot) && slot.prompt.n_tokens() > 0;

                            // without it the head could not come back either
                            if (slot.preempt_passes) {
                                continue;
                            }

                            if (!held && (!waited || slot.state != SLOT_STATE_GENERATING || !preempt_served(slot))) {
                                continue;
                            }

                            // an n_cmpl > 1 prompt is only dropped, and only while it is held before its start: it has no members on its cells yet
                            const bool drop_only = !preempt_parkable(slot);

                            if (drop_only && !(held && slot.state == SLOT_STATE_STARTED)) {
                                continue;
                            }

                            // [TAG_PREEMPT] Time-slicing residents that end by themselves only trades park copies for nothing; one that would still hold the head long yields once the head has waited long. Under fcfs a resident newer than the head always yields.
                            if (!held && !(preempt_rank(slot) > preempt_rank(*head))) {
                                const int64_t t_end = preempt_us_to_end(slot);

                                if (t_end >= 0 && (ggml_time_us() - head->t_preempt_us < PREEMPT_ROTATE_BOUNDED_US || t_end < PREEMPT_ROTATE_BOUNDED_US)) {
                                    continue;
                                }
                            }

                            // The head's bytes are not credited: the resident is parked before the head is freed, so both states are held at once.
                            // [TAG_PREEMPT] A held prompt has sent nothing, so when the budget cannot swap it, its cells are dropped and it starts over.
                            if (!with_recompute && !(held && (held_room || drop_only)) && !preempt_fits_budget(slot)) {
                                budget_refused = true;
                                continue;
                            }

                            const int32_t n_freed = preempt_n_freed(slot);

                            n_freed_all += n_freed;
                            n_steps_all += n_freed - preempt_n_freed_cells(slot);
                            seqs_all.push_back(slot.id);

                            const bool enough = room_after(n_freed);

                            if (!pick ||
                                (enough && !pick_enough) ||
                                (enough == pick_enough && (enough ? n_freed < n_pick : n_freed > n_pick))) {
                                pick        = &slot;
                                pick_enough = enough;
                                n_pick      = n_freed;
                            }
                        }

                        if (const int32_t n = seqs_all.empty() ? -1 : preempt_kv_reclaim(seqs_all); n >= 0) {
                            n_freed_all = n + n_steps_all;
                        }
                    };

                    // [TAG_PREEMPT] Short alone, a pick is only a first step: if every candidate together cannot make room, it would wait parked beside the head for nothing.
                    auto drop_futile = [&]() {
                        if (pick && !pick_enough && !room_after(n_freed_all)) {
                            pick = nullptr;
                        }
                    };

                    rotate_pick(false);
                    drop_futile();

                    // [TAG_PREEMPT] A resident the budget cannot swap is rotated by dropping its cells, since waiting has no bound. The head waits longer for this, as it costs the resident a full re-prefill.
                    if (!pick && budget_refused && params_base.preempt_recompute && ggml_time_us() - head->t_preempt_us >= PREEMPT_ROTATE_RECOMPUTE_US) {
                        rotate_pick(true);
                        drop_futile();

                        recompute = pick != nullptr;
                    }

                    if (pick && preempt_held(*pick) && (!preempt_parkable(*pick) || !preempt_fits_budget(*pick))) {
                        if (pick->state == SLOT_STATE_STARTED) {
                            preempt_drop_cached(*pick, "the oldest parked request needs the cells");
                            continue;
                        }

                        recompute = true;
                    }

                    const int32_t n_rotated = pick ? pick->prompt.n_tokens() : 0;

                    if (!pick && budget_refused && !head->preempt_rotation_refused) {
                        head->preempt_rotation_refused = true;

                        SLT_WRN(*head, "no rotation: --preempt-ram %d MiB does not hold this parked state and a resident's at once, and the two are held together while the resident is parked and the head restored; the head waits for a resident to finish, or %.0f s for one to be rotated out by dropping its cells\n",
                                params_base.preempt_ram_mib, PREEMPT_ROTATE_RECOMPUTE_US / 1e6);
                    }

                    if (pick && preempt_park(*pick, recompute)) {
                        server_slot & slot = *pick;

                        slot.preempt_rank = std::max(preempt_rank(slot), preempt_rank(*head) + 1);

                        if (slot.preempt_recompute) {
                            SLT_WRN(slot, "rotated out after %d context shifts: %d cells dropped, %d tokens to re-prefill on resume, a head parked %.1f s takes its turn%s, preemptions %d\n",
                                    slot.n_ctx_shift, n_rotated,
                                    slot.preempt_n_input(),
                                    (ggml_time_us() - head->t_preempt_us) / 1e6,
                                    pick_enough ? "" : " (not enough room by itself)",
                                    slot.n_preempt);
                        } else {
                            SLT_WRN(slot, "rotated out after %d context shifts: %d cells released, %.1f MiB parked, a head parked %.1f s takes its turn%s, preemptions %d\n",
                                    slot.n_ctx_shift, slot.prompt.n_tokens(),
                                    slot.preempt_state_size() / (1024.0 * 1024.0),
                                    (ggml_time_us() - head->t_preempt_us) / 1e6,
                                    pick_enough ? "" : " (not enough room by itself)",
                                    slot.n_preempt);
                        }

                        // [TAG_PREEMPT] The park freed its cells, so re-examine the head now.
                        if (slot.state == SLOT_STATE_PARKED) {
                            best = head;
                        }
                    }
                }

                if (best) {
                    continue;
                }

                break;
            }

            const int64_t t_start = ggml_time_us();

            const bool recompute = best->preempt_recompute;

            if (!best->preempt_restore()) {
                if (best->preempt_bad_state) {
                    send_error(*best, "the preempted sequence could not be restored");
                    best->release();
                    continue;
                }

                if (best->n_preempt_fail % 64 == 1) {
                    SLT_WRN(*best, "resume failed (%d in a row, parked %.1f s), staying preempted\n",
                            best->n_preempt_fail, (ggml_time_us() - best->t_preempt_us) / 1e6);
                }

                if (best->n_preempt_fail >= PREEMPT_N_FAIL_MAX &&
                    ggml_time_us() - best->t_preempt_us > PREEMPT_FAIL_US) {
                    send_error(*best, "failed to restore the preempted sequence");
                    best->release();
                }

                break;
            }

            metrics.n_resume++;

            // [TAG_PREEMPT] A prompt restarted before its first token sent nothing, so without --preempt-recompute it is not announced as a recompute.
            send_preempt_notice(*best, false, recompute && (params_base.preempt_recompute || !best->park_tokens.empty()));

            if (recompute) {
                SLT_WRN(*best, "resumed after %.2f s: %d tokens to re-prefill, kv %d/%d, preemptions %d\n",
                        (ggml_time_us() - best->t_preempt_us) / 1e6,
                        best->preempt_n_input(),
                        preempt_kv_used(), n_cells,
                        best->n_preempt);
            } else {
                SLT_WRN(*best, "resumed after %.2f s: %d tokens back in the cache in %.2f ms, kv %d/%d, preemptions %d\n",
                        (ggml_time_us() - best->t_preempt_us) / 1e6,
                        best->prompt.n_tokens(),
                        (ggml_time_us() - t_start) / 1e3,
                        preempt_kv_used(), n_cells,
                        best->n_preempt);
            }
        }

        preempt_update_reservation();
        preempt_update_pass();

        // [TAG_KVU_RSROWS] the prompts that may take a row now find it free: purge idle slots that still hold one
        while (preempt_rs_rows > 0) {
            int32_t n_free = 0;
            llama_rs_n_rows(ctx_tgt, &n_free);

            int32_t n_want = 0;
            for (const auto & slot : slots) {
                n_want += preempt_rs_wants(slot) && !preempt_held(slot) ? 1 : 0;
            }

            if (n_want <= n_free || !try_clear_idle_slots()) {
                break;
            }
        }

        // [TAG_KVU_RSROWS] a waiting request must not keep the row of its previous prompt from an older one the row gate holds
        while (preempt_rs_release_held()) {
        }

        preempt_load_waiting();

        if (preempt_test_every > 0) {
            for (auto & slot : slots) {
                if (slot.state != SLOT_STATE_GENERATING || !preempt_parkable(slot) ||
                    (int32_t) slot.stats.n_gen < (slot.n_preempt + 1) * preempt_test_every) {
                    continue;
                }

                // the budget refusing is the recompute case, so the knob covers it
                const bool recompute = !preempt_fits_budget(slot);

                if (preempt_park(slot, recompute)) {
                    SLT_WRN(slot, "preempted on request after %d generated tokens, %.1f MiB parked\n",
                            (int32_t) slot.stats.n_gen, slot.preempt_state_size() / (1024.0 * 1024.0));
                }
            }
        }

        if (preempt_planner_off) {
            return;  // test knob: leave the pool to the retry ladder
        }

        for (;;) {
            const int32_t n_used = preempt_kv_used() + preempt_kv_reserve();

            if (n_used + preempt_n_margin() <= n_cells) {
                break;
            }

            // [TAG_PREEMPT] A started slot still holds its previous prompt: trim it before the shortfall is believed.
            if (preempt_normalize_started_all()) {
                continue;
            }

            // [TAG_PREEMPT] The step fits and purging idle slots would cover the margin: purging is quick, so keep their caches until the step needs the cells.
            if (n_used <= n_cells && n_used - preempt_n_idle_cells() + preempt_n_margin() <= n_cells) {
                break;
            }

            if (try_clear_idle_slots() || preempt_release_waiting()) {
                continue;
            }

            bool recompute = false;

            server_slot * victim = preempt_pick_victim(&recompute);

            if (!victim) {
                SRV_DBG("the kv pool needs %d of %d cells and nothing can be preempted (parked %.1f MiB of the %d MiB --preempt-ram budget)\n",
                        n_used, n_cells, preempt_ram_used() / (1024.0 * 1024.0), params_base.preempt_ram_mib);
                break;
            }

            const int32_t n_tokens = victim->prompt.n_tokens();
            const int64_t t_start  = ggml_time_us();

            if (!preempt_park(*victim, recompute)) {
                break;  // the retry ladder is still behind us
            }

            if (victim->preempt_recompute) {
                SLT_WRN(*victim, "preempted: %d cells dropped in %.2f ms, %d tokens to re-prefill on resume, kv %d/%d (wanted %d), preemptions %d\n",
                        n_tokens,
                        (ggml_time_us() - t_start) / 1e3,
                        victim->preempt_n_input(),
                        preempt_kv_used(), n_cells, n_used,
                        victim->n_preempt);
            } else {
                SLT_WRN(*victim, "preempted: %d cells released in %.2f ms, %.1f MiB parked, kv %d/%d (wanted %d), preemptions %d\n",
                        n_tokens,
                        (ggml_time_us() - t_start) / 1e3,
                        victim->preempt_state_size() / (1024.0 * 1024.0),
                        preempt_kv_used(), n_cells, n_used,
                        victim->n_preempt);
            }
        }

        // [TAG_KVU_RESIDENT] the SWA cache is a second pool when it holds fewer windows than slots
        while (preempt_swa_crowded()) {
            if (preempt_normalize_started_all() || try_clear_idle_slots() || preempt_release_waiting()) {
                continue;
            }

            bool recompute = false;

            server_slot * victim = preempt_pick_victim(&recompute);

            if (!victim) {
                break;
            }

            const int32_t n_tokens = victim->prompt.n_tokens();

            if (!preempt_park(*victim, recompute)) {
                break;
            }

            SLT_WRN(*victim, "preempted: %d cells %s, %.1f MiB parked: beside the windows of the others a prompt would be read less than %d tokens per step (SWA cache of %d cells), preemptions %d\n",
                    n_tokens,
                    victim->preempt_recompute ? "dropped" : "released",
                    victim->preempt_state_size() / (1024.0 * 1024.0),
                    preempt_swa_read_min(), preempt_swa_cells,
                    victim->n_preempt);
        }
    }

    // Checks a request must pass before its prompt is processed; true if rejected. An empty prompt is a final response, not an error.
    // They run in the order a slot meets them, so a request failing several gets the error it got before they were moved up front:
    // launch_slot_with_task() first (token ids, samplers), then the batch builder (empty prompt, logits, sizes).
    // with_sampler: a task not launched yet, whose sampling parameters are tried when a batch-builder check would refuse it.
    // [TAG_PREEMPT] This also runs on the HTTP thread (tasks_prompt_rejected()), so it reads only what the server loop never changes
    // after loading: the vocabulary and model, the context's sizes and flags, and the task itself. The aLoRA-set check stays in
    // launch_slot_with_task(): it reads params_base.lora_adapters, which POST /lora-adapters replaces on the server loop.
    bool task_prompt_rejected(const server_task & task, std::string & msg, error_type & type, bool with_sampler = false) const {
        // Mirrors launch_slot_with_task(), run earlier so a sibling is not rejected inside an already opened 200 stream.
        if (!task.tokens.validate(ctx_tgt)) {
            msg  = "Prompt contains invalid tokens";
            type = ERROR_TYPE_INVALID_REQUEST;
            return true;
        }

        // as the batch builder: an empty prompt is answered with an empty final response before any check below
        if (task.tokens.empty()) {
            return false;
        }

        if (!task_built_prompt_rejected(task, msg, type)) {
            return false;
        }

        // the launch refuses sampling parameters the samplers cannot take before the batch builder gets to the checks above; tried
        // only on this path, where the request is refused either way, so an accepted one builds its samplers once, at the launch
        if (with_sampler && task.need_sampling()) {
            try {
                common_params_sampling sampling = task.params.sampling; // common_sampler_init() takes them by non-const reference
                common_sampler_ptr     smpl(common_sampler_init(model_tgt, sampling));
            } catch (const std::exception & e) {
                msg  = std::string("Failed to initialize samplers: ") + e.what();
                type = ERROR_TYPE_INVALID_REQUEST;
            }
        }

        return true;
    }

    // The batch builder's checks of a non-empty prompt, in its order; true if rejected.
    bool task_built_prompt_rejected(const server_task & task, std::string & msg, error_type & type) const {
        // TODO: support memory-less logits computation
        if (task.need_logits() && !llama_get_memory(ctx_tgt)) {
            msg  = "the current context does not support logits computation. skipping";
            type = ERROR_TYPE_SERVER;
            return true;
        }

        if (!task_can_split(task, ctx_tgt)) {
            const int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

            if (task.n_tokens() > n_ubatch) {
                msg = string_format(
                    "input (%d tokens) is too large to process. increase the physical batch "
                    "size (current batch size: %d)",
                    task.n_tokens(), n_ubatch);
                type = ERROR_TYPE_SERVER;
                return true;
            }

            if (task.n_tokens() > n_ctx_slot()) {
                msg = string_format(
                    "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                    task.n_tokens(), n_ctx_slot());
                type = ERROR_TYPE_EXCEED_CONTEXT_SIZE;
                return true;
            }

            return false;
        }

        if (task.n_tokens() >= n_ctx_slot()) {
            msg = string_format(
                "request (%d tokens) exceeds the available context size (%d tokens), try increasing it",
                task.n_tokens(), n_ctx_slot());
            type = ERROR_TYPE_EXCEED_CONTEXT_SIZE;
            return true;
        }

        const int32_t n_batch          = llama_n_batch(ctx_tgt);
        const int32_t n_decision_first = task.type == SERVER_TASK_TYPE_DECISION ? task.decision.pos_first() : -1;
        if (n_decision_first >= 0 && task.n_tokens() - n_decision_first > n_batch) {
            msg = string_format(
                "the question and its options (%d tokens) are too large to process. "
                "increase the batch size (current batch size: %d)",
                task.n_tokens() - n_decision_first, n_batch);
            type = ERROR_TYPE_INVALID_REQUEST;
            return true;
        }

        return false;
    }

    bool slot_prompt_rejected(const server_slot & slot, std::string & msg, error_type & type) const {
        if (!slot.task) {
            return false;
        }

        return task_prompt_rejected(*slot.task, msg, type);
    }

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    void update_slots() {
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            // the steps of one copy see the same cells only while nothing is computed
            if (!all_idle && prompt_cache) {
                prompt_cache->staged = {};
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                if (write_share.n_steps[SERVER_STEP_PROMPT] > 0) {
                    SRV_INF("LLAMA_SERVER_WRITE_SHARE: %" PRId64 " prompt steps and %" PRId64 " writing steps taken apart, a writing step takes %.2f ms\n",
                            write_share.n_steps[SERVER_STEP_PROMPT], write_share.n_steps[SERVER_STEP_WRITE], write_share.t_write/1000.0);
                    write_share.n_steps[SERVER_STEP_PROMPT] = write_share.n_steps[SERVER_STEP_WRITE] = 0;
                }
                if (prompt_group.n_groups[1] > 0) {
                    SRV_INF("LLAMA_SERVER_PROMPT_GROUP_SHARED: %" PRId64 " prompt batches beside writing chats, the largest %d tokens; %" PRId64 " others, the largest %d\n",
                            prompt_group.n_groups[1], prompt_group.n_largest[1], prompt_group.n_groups[0], prompt_group.n_largest[0]);
                }
                for (int i = 0; i < 2; ++i) {
                    prompt_group.n_groups[i]  = 0;
                    prompt_group.n_largest[i] = 0;
                }
                if (prompt_share.n_short + prompt_share.n_long > 0) {
                    SRV_INF("LLAMA_SERVER_PROMPT_SHARE: %" PRId64 " steps for short prompts and %" PRId64 " for longer ones while an earlier prompt was read\n",
                            prompt_share.n_short, prompt_share.n_long);
                    prompt_share.n_short = prompt_share.n_long = 0;
                }

                metrics_flush_idle();

                idle_save_step();

                // one-pass prompts leave slots of the expert cache empty: fill them now, a few ms at a time, until a request comes
                if (one_pass_min > 0 && ctx_tgt != nullptr) {
                    while (!queue_tasks.has_queued() && llama_moe_cache_idle_fill(ctx_tgt, (size_t) 32 << 20) > 0) {
                    }
                }

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        try {
            plan_prompt_group();

            // [TAG_PREEMPT] Fit the pool to the next step, after any context shift; inside the guard since a shift or park can throw.
            pre_decode_shift();

            // [TAG_PREEMPT] Take the next audio rows of realtime transcriptions now, so the plan reserves their width; pre_decode() decodes the rows a slot holds.
            // Only where a park can happen: otherwise the rows are taken in pre_decode() as before.
            if (preempt_last_resort_possible()) {
                iterate(slots, [&](server_slot & slot) {
                    if (slot.state == SLOT_STATE_GENERATING && slot.audio_stream &&
                        slot.task->type != SERVER_TASK_TYPE_TTS && slot.task->type != SERVER_TASK_TYPE_REALTIME) {
                        slot_audio_step(slot);
                    }
                });
            }

            // A slot must never be parked with a shift pending on its cells.
            preempt_apply_shift();

            update_preemption();

            // a parked chat can go on writing now. The cells were counted for the larger batch: never the other way round here
            if (prompt_group.n_max == 0) {
                plan_prompt_group();
            }

            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);

        // [TAG_PREEMPT] A --cache-reuse shift is found inside pre_decode(); apply it to the draft too, or a KV-full park saves a draft state with the shift still pending.
        try {
            preempt_apply_shift();
        } catch (const std::exception & e) {
            SRV_ERR("preempt_apply_shift() failed: %s\n", e.what());
            abort_all_slots("preempt_apply_shift() failed: " + std::string(e.what()));

            // the batch holds positions the shift did not move, skip now to avoid UB
            return;
        }

        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = spec_view_size(off, n_batch);
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (preempt_batch_abandoned) {
                    preempt_batch_abandoned = false;
                    break;
                }

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode_shift() {
        start_waiting_slots();
        // the recomputed tokens of a paused request are decoded by now, it goes on where it was
        iterate(slots, [&](server_slot & slot) {
            if (slot.state == SLOT_STATE_PREEMPTED && slot.prompt.n_tokens() == (int32_t) slot.preempt_tokens.size()) {
                SLT_INF(slot, "recomputed %d tokens, resuming the request\n", slot.prompt.n_tokens());
                slot.state = slot.preempt_state;
                slot.preempt_tokens.clear();
                slot.prompt.checkpoints = std::move(slot.preempt_checkpoints);
                slot.prompt.forks       = std::exchange(slot.preempt_forks, {});

                send_preempt_notice(slot, false, true);

                if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }

                // to prevent starvation, requests that waited while a request was paused can start again
                queue_tasks.pop_deferred_tasks(slot.id, /* in_order = */ params_base.preempt_ram_mib != 0);
            }
        });

        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.n_ctx_shift++;
                preempt_shift_pending = true;

                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // [TAG_PREEMPT] the aLoRA invocation moves with its tokens, or a recompute park would replay the adapted tokens without the adapter
                if (slot.alora_invocation_start > 0 && preempt_last_resort_possible()) {
                    const int n_pre = slot.alora_invocation_start - 1;

                    slot.alora_invocation_start = 1 + n_pre - std::clamp(n_pre - n_keep, 0, n_discard);
                }

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;

                retry_deferred_to_pass();
            }
        });
    }

    // several chats at once (server-step-plan.h): what the next step holds. Also closes the timing of the step before
    server_step_kind plan_step() {
        const int64_t t_now = ggml_time_us();

        const server_slot * writer = nullptr;
        int32_t n_writers = 0;
        int64_t n_pending = 0;
        bool    any_live  = false; // an audio stream must not wait

        for (const auto & slot : slots) {
            if (slot.is_processing() && slot.state == SLOT_STATE_GENERATING && !slot.preempt_is_out() && slot.task &&
                    slot.task->type != SERVER_TASK_TYPE_TTS && slot.task->type != SERVER_TASK_TYPE_REALTIME) {
                n_writers++;
                writer = writer ? writer : &slot;
                any_live |= slot.audio_stream != nullptr;
            }
        }
        for (auto & slot : slots) {
            if (writer == nullptr || !slot.is_processing() || slot.preempt_is_out() || !slot.task ||
                    (slot.state != SLOT_STATE_STARTED && slot.state != SLOT_STATE_PROCESSING_PROMPT) ||
                    slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME || !writer->can_batch_with(slot)) {
                continue;
            }
            // Match batch construction: a held prompt cannot use a step of its own.
            static const bool skip_held = [] {
                const char * v = getenv("LLAMA_SERVER_WRITE_SKIP_HELD");
                return !v || atoi(v) != 0;
            }();
            if (write_share.pct > 0 && skip_held && preempt_held(slot)) {
                continue;
            }
            // a slot that has not started yet keeps the prefix its cache shares with the prompt
            const int64_t n_have = slot.state == SLOT_STATE_PROCESSING_PROMPT ? slot.prompt.n_tokens() :
                slot.task->params.cache_prompt ? (int64_t) slot.prompt.tokens.get_common_prefix(slot.task->tokens) : 0;
            n_pending += std::max<int64_t>(1, slot.task->n_tokens() - n_have);
        }

        // the last step held only the rows of the writing chats, and one of them still writes (so there was no idle time)
        if (plan_n_draft >= 0 && n_writers > 0) {
            depth_load.step(plan_n_writers, plan_n_draft, t_now - plan_t_start);
        }
        plan_n_writers = n_writers;
        plan_n_draft   = -1;
        plan_t_start   = t_now;

        return write_share.next(t_now, any_live ? 0 : n_writers, n_pending, llama_n_ubatch(ctx_tgt));
    }

    // SPDX-SnippetBegin
    // Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
    // SPDX-License-Identifier: AGPL-3.0-only
    // SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
    // LLAMA_SERVER_PROMPT_GROUP_SHARED (server-step-plan.h): how many tokens the batch of this step can hold. Set once per step, so that the
    // cells kept free for it and the batch agree
    void plan_prompt_group() {
        if (prompt_group.n_shared <= 0) {
            return;
        }
        int32_t n_writers = 0;
        int32_t n_prompts = 0;
        bool    can_cut   = !use_mixed_batch(); // without a causal mask the whole prompt is one batch
        for (const auto & slot : slots) {
            if (!slot.is_processing() || slot.preempt_is_out() || !slot.task) {
                continue;
            }
            if (slot.state == SLOT_STATE_GENERATING) {
                n_writers += slot.audio_wait ? 0 : 1;
            } else if (slot.state == SLOT_STATE_STARTED || slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                n_prompts++;
                // embeddings and the outputs of a decision are read from one batch
                can_cut = can_cut && (slot.task->type == SERVER_TASK_TYPE_COMPLETION || slot.task->type == SERVER_TASK_TYPE_INFILL);
            }
        }
        const int32_t n_batch = llama_n_batch(ctx_tgt);
        if (prompt_group.next(n_batch, n_prompts > 0 ? n_writers : 0, can_cut)) {
            SRV_INF("LLAMA_SERVER_PROMPT_GROUP_SHARED: batches of at most %d tokens (%d chats write, %d prompts)\n", prompt_group.size(n_batch), n_writers, n_prompts);
        }
    }
    // SPDX-SnippetEnd

    // LLAMA_SERVER_PROMPT_SHARE (server-step-plan.h): all slots in the order in which the next step adds their prompts. The first n_first
    // have the step, the others get a part only if those add nothing. Empty: slot order, as without the switch
    std::vector<server_slot *> plan_prompts(size_t & n_first) {
        std::vector<server_prompt_share::prompt> prompts;
        for (auto & slot : slots) {
            // the KV cache is full and a chat waits to read its tokens again: slot_sched has its own order for that
            if (slot.state == SLOT_STATE_PREEMPTED) {
                return {};
            }
            if (!slot.is_processing() || (slot.state != SLOT_STATE_STARTED && slot.state != SLOT_STATE_PROCESSING_PROMPT) ||
                    slot.preempt_is_out() || preempt_held(slot) || slot.task->type == SERVER_TASK_TYPE_TTS ||
                    slot.task->type == SERVER_TASK_TYPE_REALTIME || slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT ||
                    (batch.slot_batched && !batch.slot_batched->can_batch_with(slot))) {
                continue;
            }
            // a slot that has not started yet keeps the prefix its cache shares with the prompt
            const int64_t n_have = slot.state == SLOT_STATE_PROCESSING_PROMPT ? slot.prompt.n_tokens() :
                slot.task->params.cache_prompt ? (int64_t) slot.prompt.tokens.get_common_prefix(slot.task->tokens) : 0;
            prompts.push_back({ slot.id, slot.task->id, std::max<int64_t>(1, slot.preempt_n_input() - n_have) });
        }

        // LLAMA_PROMPT_ONE_PASS_MIN: a shorter prompt gets no part of a batch that is larger than this
        const int32_t n_batch = prompt_group.size(one_pass_min > 0 ? std::min((int32_t) llama_n_batch(ctx_tgt), n_batch_default) : llama_n_batch(ctx_tgt));

        // the cells of idle slots are freed when they are needed. Without a unified KV cache each slot has its own cells
        const int64_t n_free = !params_base.kv_unified || prompts.size() < 2 ? INT64_MAX : (int64_t) kv_cells_now() - preempt_kv_used() + preempt_n_idle_cells();

        const std::vector<int32_t> ids = prompt_share.next(prompts, n_batch - batch.size(), llama_n_ubatch(ctx_tgt), n_free);
        if (ids.empty()) {
            return {};
        }

        std::vector<server_slot *> res;
        for (const int32_t id : ids) {
            res.push_back(&slots[id]);
        }
        n_first = res.size();
        for (auto & slot : slots) {
            if (std::find(ids.begin(), ids.end(), slot.id) == ids.end()) {
                res.push_back(&slot);
            }
        }
        return res;
    }

    // KV window (--kv-window-slots): with more busy slots than windows in device memory the slots take turns, so that the recent
    // tokens of each move only between turns
    std::vector<int>     window_turn;      // slots of the current turn
    std::vector<int64_t> window_last;      // per slot: when its last turn started
    int64_t              window_turn_t = 0;
    bool                 window_limited = false;

    void update_window_turn() {
        std::vector<server_slot *> busy;
        for (auto & slot : slots) {
            if (slot.is_processing() && !slot.audio_wait && !slot.preempt_is_out() && slot.state != SLOT_STATE_WAIT_OTHER &&
                    slot.task->type != SERVER_TASK_TYPE_TTS && slot.task->type != SERVER_TASK_TYPE_REALTIME) {
                busy.push_back(&slot);
            }
        }
        window_limited = false;
        if (busy.size() < 2) {
            return;
        }
        const uint32_t n_max = llama_memory_window_seqs(llama_get_memory(ctx_tgt), (uint32_t) busy.size());
        if (n_max == 0 || busy.size() <= n_max) {
            return;
        }
        window_limited = true;

        static const int64_t turn_us = [] {
            const char * env = getenv("LLAMA_KV_WINDOW_TURN_MS");
            return (int64_t) (env ? std::max(0, atoi(env)) : 1000)*1000;
        }();

        const int64_t t_now = ggml_time_us();
        window_last.resize(slots.size(), 0);
        if (t_now - window_turn_t >= turn_us) {
            window_turn.clear();
        }
        window_turn.erase(std::remove_if(window_turn.begin(), window_turn.end(), [&](int id) {
            return std::none_of(busy.begin(), busy.end(), [&](const server_slot * s) { return s->id == id; });
        }), window_turn.end());
        if (window_turn.empty()) {
            window_turn_t = t_now;
        }
        std::stable_sort(busy.begin(), busy.end(), [&](const server_slot * a, const server_slot * b) { return window_last[a->id] < window_last[b->id]; });
        for (const server_slot * s : busy) {
            if (window_turn.size() < n_max && std::find(window_turn.begin(), window_turn.end(), s->id) == window_turn.end()) {
                window_turn.push_back(s->id);
                window_last[s->id] = t_now;
                SLT_DBG(*s, "%s", "KV window: turn starts\n");
            }
        }
    }

    bool window_waits(const server_slot & slot) const {
        return window_limited && std::find(window_turn.begin(), window_turn.end(), slot.id) == window_turn.end();
    }

    void pre_decode() {
        update_window_turn();

        // start populating the batch for this iteration
        batch.clear();

        pause_passed_slots();

        const server_step_kind step_kind = write_share.pct > 0 || depth_load.on ? plan_step() : SERVER_STEP_MIXED;
        const int32_t n_max_model = depth_load.on && step_kind != SERVER_STEP_PROMPT ? depth_load.pick(plan_n_writers) : -1;
        if (depth_load.changed) {
            depth_load.changed = false;
            SRV_INF("LLAMA_SPEC_DEPTH_LOAD: %d chats draft %d tokens (%s)\n", plan_n_writers, depth_load.current(plan_n_writers),
                    depth_load.describe(plan_n_writers).c_str());
        }

        ckpt_incall_slot = -1;
        ckpt_incall_cuts.clear();
        ckpt_incall_done = 0;

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            // a prompt has this step for itself
            if (step_kind == SERVER_STEP_PROMPT) {
                slot.i_batch = -1;
                return;
            }

            if (window_waits(slot)) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            create_gen_checkpoint(slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                const int n_draft_max = slot.get_n_draft_max();

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        // avoid an O(n_ctx) copy per step when no drafter reads the prompt
                        // LLAMA_SERVER_SPEC_PROMPT_COPY=1: always copy (previous behavior)
                        static const bool spec_prompt_force_copy = [] {
                            const char * env = getenv("LLAMA_SERVER_SPEC_PROMPT_COPY");
                            return env != nullptr && atoi(env) != 0;
                        }();
                        // a tree has one batch entry per node and is committed by cell: the slot has to be alone in a unified cache,
                        // seq_keep_batch() knows the cells of the last ubatch only
                        const int32_t n_tree   = common_draft_tree_n();
                        const bool    use_tree = n_tree > 0 && n_max_model != 0 && !slot.spec_is_replay && slot.can_use_tree() && n_tree <= (int32_t) std::min(llama_n_batch(ctx_tgt), llama_n_ubatch(ctx_tgt)) &&
                            slot.n_ctx - slot.prompt.n_tokens() > n_tree &&
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART && ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART &&
                            ctx_dft && llama_memory_can_keep_batch(llama_get_memory(ctx_tgt)) && llama_memory_can_keep_batch(llama_get_memory(ctx_dft)) &&
                            (slots.size() == 1 || (params_base.kv_unified &&
                                std::none_of(slots.begin(), slots.end(), [&](const server_slot & s) { return s.id != slot.id && s.is_processing(); }))) &&
                            common_speculative_get_synth_probs(spec.get()).empty();

                        if (spec_prompt_force_copy || use_tree || common_speculative_need_prompt(spec.get())) {
                            slot.spec_prompt = slot.prompt.tokens.get_text_tokens();
                        } else {
                            slot.spec_prompt.clear();
                        }

                        const bool spec_reject = slot.use_spec_rejection();

                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                            /* .n_max_model = */ n_max_model,
                            /* .result_tree = */ use_tree ? &slot.spec_tree : nullptr,
                            /* .entropy  = */ slot.spec_entropy_mean(),
                        };

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // the batch holds max(n_batch, n_parallel) rows: the new drafts share what the sampled tokens and the replayed drafts of
        // all slots leave free. More rows than that do not fit, and handle_last_sampled_token() aborts the server
        if (!drafting.empty()) {
            int32_t n_free = batch.n_tokens_alloc;
            iterate(generating, [&](server_slot & slot) {
                n_free -= slot.inp_embd.empty() ? 1 : (int32_t) (slot.inp_embd.size() / batch.n_embd);
                n_free -= (int32_t) slot.spec_draft.size();
            });
            const int32_t n_draft_share = std::max(0, n_free) / (int32_t) drafting.size();
            iterate(drafting, [&](server_slot & slot) {
                auto & dp = common_speculative_get_draft_params(spec.get(), slot.id);
                if (dp.n_max > n_draft_share) {
                    SLT_DBG(slot, "draft limited to %d tokens, the batch has %d free rows for %zu slots\n", n_draft_share, n_free, drafting.size());
                    dp.n_max    = n_draft_share;
                    dp.drafting = n_draft_share > 0;
                }
            });
        }

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            queue_tasks.yield_to_queue([&]() {
                common_speculative_draft(spec.get());
            });
        }

        // whatever is still too long for the batch is cut: a drafter that returns more than its limit, or a replayed draft next to
        // slots that were not in the batch it was accepted in (a shorter replay is still exact, the rest is sampled again)
        if (!generating.empty()) {
            int32_t n_left = batch.n_tokens_alloc;
            iterate(generating, [&](server_slot & slot) {
                n_left -= slot.inp_embd.empty() ? 1 : (int32_t) (slot.inp_embd.size() / batch.n_embd);
            });
            iterate(generating, [&](server_slot & slot) {
                auto & draft = slot.spec_draft;
                const size_t n_keep = std::max(0, n_left);
                if (draft.size() > n_keep) {
                    SLT_DBG(slot, "draft of %zu tokens cut to the %zu free rows of the batch\n", draft.size(), n_keep);
                    draft.resize(n_keep);
                    if (!slot.spec_draft_q.empty()) {
                        slot.spec_draft_q.resize(n_keep);
                    }
                    if (draft.empty()) {
                        slot.spec_is_replay = false;
                    }
                }
                n_left -= (int32_t) draft.size();
            });
        }

        // the context has rows for LLAMA_SPEC_LONG_ROWS long draft tokens a step: share them before the checkpoints are made
        if (const int32_t n_rows = spec ? server_long_rows(params_base) : 0; n_rows > 0) {
            const int32_t n_base = common_speculative_n_max_base(&params_base.speculative);

            // a replayed draft (tokens the target had accepted) stays whole, it was cut when it was made
            int32_t n_left = n_rows;
            iterate(generating, [&](server_slot & slot) {
                if (std::find(drafting.begin(), drafting.end(), &slot) == drafting.end()) {
                    n_left -= std::max(0, (int32_t) slot.spec_draft.size() - n_base);
                }
            });

            std::vector<int32_t> n_draft;
            iterate(drafting, [&](server_slot & slot) { n_draft.push_back((int32_t) slot.spec_draft.size()); });
            common_speculative_share_rows(n_draft, n_base, n_left);

            for (size_t i = 0; i < drafting.size(); ++i) {
                auto & slot = *drafting[i];
                if (n_draft[i] < (int32_t) slot.spec_draft.size()) {
                    SLT_DBG(slot, "draft cut from %zu to %d tokens (LLAMA_SPEC_LONG_ROWS)\n", slot.spec_draft.size(), n_draft[i]);
                    slot.spec_draft.resize(n_draft[i]);
                    if (!slot.spec_draft_q.empty()) {
                        slot.spec_draft_q.resize(n_draft[i]);
                    }
                    common_speculative_cut(spec.get(), slot.id, n_draft[i]);
                }
            }
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft && !ckpt_load(slot, ckpt, /* dft_only = */ true)) {
                    SLT_WRN(slot, "%s", "failed to restore the draft state, no draft for this token\n");
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                    draft.clear();
                } else if (!spec_rollback(slot, ckpt.pos_max + 1, true)) {
                    slot_reset_rollback(slot);
                    return;
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    if (ckpt_fork_min > 0 && ckpt.data_tgt.capacity() == 0) {
                        const size_t size = llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        ckpt_settle(slot, size, size, true);
                    }

                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    if (ckpt.data_tgt.empty()) {
                        SLT_WRN(slot, "%s", "could not size the state for a speculative checkpoint, no draft for this token\n");
                        draft.clear();
                    }

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        // update the batch with the sampled/drafted tokens
        // a request that ended above takes no part in the batch and must not represent it
        generating.erase(std::remove_if(generating.begin(), generating.end(), [](const server_slot * s) { return s->state != SLOT_STATE_GENERATING; }), generating.end());
        if (slot_batched && !slot_batched->is_processing()) {
            slot_batched = generating.empty() ? nullptr : generating.front();
        }

        if (depth_load.on && !generating.empty() && (int32_t) generating.size() == plan_n_writers) {
            plan_n_draft = (int32_t) generating[0]->spec_draft.size();
            for (const server_slot * slot : generating) {
                if (!slot->can_speculate() || slot->spec_is_replay || (int32_t) slot->spec_draft.size() != plan_n_draft) {
                    plan_n_draft = -1;
                    break;
                }
            }
        }

        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });

        const int32_t n_rows_writing = batch.size();

        // process in chunks of params.n_batch
        int32_t n_batch  = prompt_group.size(llama_n_batch(ctx_tgt));
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);
        const int32_t n_lookahead_max = llama_model_lookahead_n_tokens(model_tgt);

        const int32_t n_batch_full = n_batch;
        batch_one_pass = false;

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if ((params_base.cont_batching || batch.size() == 0) && step_kind != SERVER_STEP_WRITE) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            size_t n_first = 0;
            size_t i_order = 0;
            std::vector<server_slot *> order;
            if (prompt_share.pct > 0) {
                order = plan_prompts(n_first);
            }

            const auto add_prompt = [&](server_slot & slot) {
                // this step belongs to other prompts
                if (n_first > 0 && i_order++ >= n_first && batch.size() > n_rows_writing) {
                    notice_wait(slot);
                    return;
                }

                if (!add_ok || batch.size() >= n_batch) {
                    notice_wait(slot);
                    return; // batch is full, skip remaining slots
                }

                // the cuts of an in-call checkpoint are the call boundaries of the slot alone in the batch
                if (ckpt_incall_slot >= 0) {
                    return;
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // [preempt] a parked slot holds no cells and takes no part in the batch
                if (slot.preempt_is_out() || window_waits(slot)) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot, or a slot that waits for a donor
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    if (slot.id_slot_donor == -1) {
                        SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                        SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    }
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // paused because the KV cache was full: recompute the tokens it had, then go on where it was
                if (slot.state == SLOT_STATE_PREEMPTED) {
                    // the same with the cells there are while KV lending cannot grow the cache
                    if (kv_cells_now() < n_ctx && !slot_sched.can_resume(get_slot_infos(), slot.id, n_slot_release, kv_cells_now())) {
                        return;
                    }

                    if (!slot_sched.can_resume(get_slot_infos(), slot.id, n_slot_release, (int32_t) llama_n_ctx(ctx_tgt))) {
                        return;
                    }

                    // the recomputed tokens are not counted as prompt tokens again, they must not change the prompt timings and metrics
                    while (slot.prompt.n_tokens() < (int32_t) slot.preempt_tokens.size() && batch.size() < n_batch) {
                        const llama_token cur_tok = slot.preempt_tokens[slot.prompt.n_tokens()];
                        add_ok &= batch.add(slot.id, cur_tok, slot.prompt.tokens.pos_next(), slot.need_embd(), /* is_prompt = */ false);
                        slot.prompt.tokens.push_back(cur_tok);
                    }

                    if (!slot_batched) {
                        slot_batched = &slot;
                    }
                    return;
                }

                // [TAG_PREEMPT] A never-resident prompt does not overtake a parked head that has waited its turn.
                if (preempt_held(slot)) {
                    preempt_log_held(slot);
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    notice_turn(slot);

                    const auto & input_tokens = slot.preempt_input();

                    // [TAG_PREEMPT] The re-prefill list of a recompute park, else the request's prompt.
                    const int32_t n_input_tokens = slot.preempt_n_input();

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    const bool just_started = slot.state == SLOT_STATE_STARTED;
                    if (just_started) {
                        slot.stats.update_prompt_start();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;
                        slot.ckpt_restored = slot.preempt_ckpt_restored;
                        slot.n_ckpt_restored = -1;
                        slot.n_ckpt_kept     = -1;
                        slot.n_ckpt_fork     = -1;
                        slot.n_ckpt_start    = -1;
                        slot.preempt_ckpt_restored = false;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            // an encoder-decoder model processes the prompt again, so its media chunks go to the encoder again
                            if (slot.task->params.cache_prompt && !slot.task->is_stateless() && !is_enc_dec) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                // a shared cell cannot be shifted, it would move for the other slot too
                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd &&
                                    !slot.shares_cells;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported%s - ignoring n_cache_reuse = %d\n",
                                            slot.shares_cells ? " for a prompt shared with another slot" : "", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.id, head_p, head_c);
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                            preempt_shift_pending = true;

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            // the cells are gone although the slot still lists the tokens - process the whole prompt again, only this request pays for it
                            // ref: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237
                            if (n_past > 0 && n_past <= slot.prompt.n_tokens() && llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id) == -1) {
                                SLT_ERR(slot, "no cells for %d of %d cached tokens, the whole prompt is processed again\n", n_past, (int) slot.prompt.tokens.size());
                                n_past = 0;
                            }

                            // KV window: after a cut the tokens before it can be left in the smaller type only, evaluate that part again,
                            // so that the answer does not depend on what the slot held before (LLAMA_KV_WINDOW_REDO=0: keep them as they are)
                            static const bool window_redo = [] {
                                const char * env = getenv("LLAMA_KV_WINDOW_REDO");
                                return env == nullptr || atoi(env) != 0;
                            }();
                            if (n_past > 0 && window_redo) {
                                const llama_pos p_end = slot.prompt.tokens.pos_next(n_past);
                                const llama_pos p_new = llama_memory_seq_window_start(llama_get_memory(ctx_tgt), slot.id, p_end);
                                if (p_new < p_end && slot.prompt.tokens.has_mtmd) {
                                    SLT_WRN(slot, "KV window: %d tokens before the cut stay in the smaller type (prompt with images)\n", (int) (p_end - p_new));
                                } else if (p_new < p_end) {
                                    const int n_old = n_past;
                                    while (n_past > 0 && slot.prompt.tokens.pos_next(n_past) > p_new) {
                                        n_past--;
                                    }
                                    SLT_INF(slot, "KV window: evaluating %d cached tokens again (n_past = %d)\n", n_old - n_past, n_past);
                                }
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);
                                if (ckpt_fork_min > 0 && slot.task->type == SERVER_TASK_TYPE_COMPLETION && n_prefix - reuse.n_past >= ckpt_fork_min &&
                                        ckpt_adopt_fork(slot, reuse.n_past, n_prefix)) {
                                    reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);
                                }

                                if (reuse.ckpt) {
                                    const auto & cur = *reuse.ckpt;

                                    // restore the context checkpoint
                                    bool loaded = ckpt_load(slot, cur);

                                    // [TAG_KVU_RESIDENT] With fewer windows than slots (--kv-resident-seqs) the windows of the running requests can leave no
                                    // room for this one, which can be larger than what the slot holds now.
                                    while (!loaded && preempt_n_seq_resident > 0 && try_clear_idle_slots()) {
                                        loaded = ckpt_load(slot, cur);
                                    }

                                    if (!loaded) {
                                        // no room, or restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                        SLT_WRN(slot, "failed to load context checkpoint%s, the whole prompt is processed again\n",
                                                cur.id_task != -1 ? "" : " restored from a slot file");
                                        reuse = {};
                                    } else {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, cur.data_spec);
                                        slot.ckpt_restored = true;
                                        slot.n_ckpt_restored = reuse.n_past == cur.n_tokens ? cur.n_tokens : -1;
                                        slot.n_ckpt_start    = slot.prompt.forks.is_extra(cur.n_tokens) ? reuse.n_past : -1;

                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);
                                    }
                                }

                                if (reuse.n_past == 0 && !reuse.ckpt) {
                                    SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                            "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                }

                                pos_next = reuse.pos_next;
                                n_past   = reuse.n_past;
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }

                            // without forks the prompt would go back to the last one of these as well
                            slot.prompt.forks.keep_first(slot.prompt.checkpoints, n_prefix - (has_new_tokens ? 0 : 1));
                            ckpt_note();
                            const int64_t n_past_before = std::max<int64_t>(n_past, slot.prompt.forks.given_up.empty() ? 0 : slot.prompt.forks.given_up.back()->n_tokens);

                            // behind the fixed start, prompts part at another place almost every time: only 1 of 5 checkpoints there was used again
                            // there has to be room for it next to the two that every prompt gets
                            const size_t ckpt_size = server_prompt_data::size_of(ckpt_size_last[0], ckpt_size_last[1], 0);
                            if (ckpt_fork_min > 0 && params_base.n_ctx_checkpoints > 0 && slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                                    n_prefix - n_past_before >= ckpt_fork_min * (slot.prompt.has_fork() ? 4 : 1) &&
                                    n_prefix != slot.task->params.message_spans.last_user_message_pos()) {
                                const bool room = ckpt_settle(slot, 3*ckpt_size, 2*ckpt_size, false);
                                slot.n_ckpt_fork = room ? n_prefix : -1;
                                SLT_TRC(slot, "%d shared tokens are evaluated again, %s (n_past = %d, n_prefix = %d)\n", n_prefix - n_past,
                                        room ? "a checkpoint is made at their end" : "there is no room for a checkpoint at their end", n_past, n_prefix);
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        metrics.add_prompt_cached(n_past);

                        slot.prompt.tokens.keep_first(n_past);

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    slot.mem.seq_rm(slot.id, p0, -1);

                    // KV lending: between two requests the KV can go back to a smaller step (LLAMA_KV_LEND_SHRINK), and an expert cache that a
                    // failed growth left small gets its size back
                    if (just_started && batch.size() == 0 &&
                            std::none_of(slots.begin(), slots.end(), [&](const server_slot & s) { return s.id != slot.id && s.is_processing(); })) {
                        llama_kv_lend_trim(ctx_tgt, slot.task->n_tokens() - slot.prompt.n_tokens());
                    }

                    // KV lending: the rest of a long prompt can grow the KV in one step (LLAMA_KV_LEND_GROW_ONCE)
                    if (slot.task->n_tokens() > slot.prompt.n_tokens()) {
                        llama_kv_lend_prepare(ctx_tgt, slot.task->n_tokens() - slot.prompt.n_tokens());
                    }

                    if (p0 == 0) {
                        slot.shares_cells = false;
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // a re-prefill walks its own list, which the message spans do not index
                    do_checkpoint = do_checkpoint && !slot.preempt_reprefill;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= n_input_tokens ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL || // encountered a text token
                            cur_token_idx == slot.n_tokens_split
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        const llama_pos pos_media = slot.prompt.tokens.pos_next();
                        // the chunk is decoded here and not with the batch, so the context still has the adapters of the last batch, which can be
                        // another request's
                        if (server_media_own_lora()) {
                            common_set_adapter_lora(ctx_tgt, slot.lora);
                        }
                        make_media_room(input_tokens.find_chunk(cur_token_idx).get());
                        while (true) {
                            queue_tasks.yield_to_queue([&]() {
                                res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                            });
                            // no free cells: an idle slot gives its own, as for a text batch. The chunk stays encoded, and what a first batch of
                            // it has written goes, where the memory can go back
                            if (res != 1 || !server_media_make_room() || !can_reread_media(slot, pos_media) ||
                                    !slot.mem.try_seq_rm(slot.id, pos_media, -1) || !try_clear_idle_slots()) {
                                break;
                            }
                            SLT_WRN(slot, "no free space in the KV cache for the media chunk at %d, trying again after purging an idle slot\n", (int) cur_token_idx);
                        }

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);

                        // [TAG_PREEMPT] A re-prefill is real compute but not the request's prompt.
                        if (!slot.preempt_reprefill) {
                            slot.stats.n_prompt_processed += n_tokens_out;
                            slot.stats.update_prompt_last();
                        }

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    // let the disk read the rows of the next batches too while this one computes (LLAMA_LAZY_LOOKAHEAD)
                    if (n_lookahead_max > 0) {
                        // the next ubatch reads its own rows first, start behind it
                        const int32_t n_beg = std::max(slot.prompt.n_tokens() + n_ubatch, slot.n_lookahead);
                        const int32_t n_end = std::min<int64_t>(slot.task->n_tokens(), (int64_t) slot.prompt.n_tokens() + n_batch + n_lookahead_max);
                        if (n_end > n_beg) {
                            const int32_t n_prev = std::min(n_beg, 2);
                            std::vector<llama_token> toks;
                            for (int32_t i = n_beg - n_prev; i < n_end; ++i) {
                                toks.push_back(input_tokens[i]);
                            }
                            llama_model_lookahead(model_tgt, slot.id, slot.prompt.tokens.pos_next() + (n_beg - slot.prompt.n_tokens()), toks.data(), toks.size(), n_prev);
                            slot.n_lookahead = n_end;
                        }
                    }

                    // LLAMA_PROMPT_ONE_PASS_MIN: decided once per request, from the tokens that are not cached
                    if (one_pass_min > 0 && slot.prompt.n_tokens() <= (int32_t) slot.stats.n_prompt_cached) {
                        slot.one_pass = n_input_tokens - slot.prompt.n_tokens() >= one_pass_min;
                    }
                    // a batch cut for a writing chat is one of the default size
                    const bool    one_pass    = one_pass_min == 0 || (slot.one_pass && prompt_group.n_max == 0);
                    const int32_t n_batch     = one_pass ? n_batch_full : std::min(n_batch_full, n_batch_default);
                    const bool    ckpt_incall = this->ckpt_incall && one_pass;
                    batch_one_pass |= one_pass;

                    // a short rest of the prompt (a typical chat turn) goes in one batch: the checkpoint splits below would
                    // add one or two passes over all weights for a few tokens each. the checkpoint created at the start of
                    // this batch still bounds a rollback to n_rest tokens, which a later request re-processes in the pass
                    // it runs anyway. only when this request extends the cached tokens without a checkpoint restore: a client
                    // that rewrites the end of the previous prompt (e.g. a template dropping the reasoning of past turns)
                    // keeps the split, so the checkpoint 4 tokens before the end stays available to its next request.
                    // also kept off for a prompt decoded from the start, when the rest holds an mtmd chunk, or when this
                    // batch gets no checkpoint. "decoded from the start" is judged by the cached tokens at the start of the
                    // request (stats.n_prompt_cached), not by slot.prompt.n_tokens(): the latter is also > 0 in the later
                    // batches of a cold prompt that was cut at its last user message, whose tail must keep the split
                    bool fuse_rest = false;
                    if (do_checkpoint && ckpt_tail_fuse > 0 && !has_mtmd && slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                            slot.stats.n_prompt_cached > 0 && !slot.ckpt_restored) {
                        const int32_t n_rest = slot.task->n_tokens() - slot.prompt.n_tokens();
                        fuse_rest = n_rest > 4 && n_rest <= std::min(ckpt_tail_fuse, n_ubatch) && n_rest <= n_batch - batch.size();
                        for (int32_t i = slot.prompt.n_tokens(); fuse_rest && i < slot.task->n_tokens(); ++i) {
                            fuse_rest = input_tokens[i] != LLAMA_TOKEN_NULL;
                        }
                        if (fuse_rest) {
                            SLT_DBG(slot, "decoding the last %d prompt tokens in one batch (LLAMA_SERVER_CKPT_TAIL_FUSE = %d)\n", n_rest, ckpt_tail_fuse);
                        }
                    }

                    // LLAMA_SERVER_CKPT_INCALL=1 (see ckpt_incall): each checkpoint break starts a virtual call inside this batch,
                    // which the code below takes through the same steps as a call of its own (the tail fuse, the breaks, the
                    // checkpoint decision at its end). Only for the slot alone in the batch (the cuts are its call boundaries),
                    // without a draft context or a speculative state stashed with the checkpoints (both follow the calls) and
                    // without alora
                    std::vector<uint8_t> incall_spec;
                    const bool incall = ckpt_incall && do_checkpoint && n_tokens_prev == 0 && ckpt_incall_slot < 0 &&
                        ((ctx_dft == nullptr && !common_speculative_get_state(spec.get(), slot.id, incall_spec)) ||
                         (spec && common_speculative_can_process_segments(spec.get()))) &&
                        !lora_all_alora(slot.lora) && alora_scale <= 0.0f && !use_mixed_batch();
                    const int32_t incall_first = slot.prompt.n_tokens(); // the start of the batch
                    int32_t       incall_start = incall_first;           // the start of the current virtual call
                    bool          incall_final_decided = false;          // the last virtual call was decided at its break

                    // the checkpoints of the slot as the separate calls would see them: the list, then those created at the cuts
                    auto incall_ck_empty = [&]() {
                        return slot.prompt.last_ckpt() < 0 && std::none_of(ckpt_incall_cuts.begin(), ckpt_incall_cuts.end(),
                            [&](const ckpt_incall_cut & c) { return c.create && c.n_tokens < incall_start; });
                    };
                    auto incall_ck_back = [&]() -> int64_t {
                        for (auto it = ckpt_incall_cuts.rbegin(); it != ckpt_incall_cuts.rend(); ++it) {
                            if (it->create && it->n_tokens < incall_start) {
                                return it->n_tokens;
                            }
                        }
                        return slot.prompt.last_ckpt();
                    };

                    // the tail fuse of a call that starts at start, with the batch empty
                    auto incall_fuse_rest = [&](int32_t start) {
                        if (!(do_checkpoint && ckpt_tail_fuse > 0 && slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                                slot.stats.n_prompt_cached > 0 && !slot.ckpt_restored)) {
                            return false;
                        }
                        const int32_t n_rest = slot.task->n_tokens() - start;
                        bool fuse = n_rest > 4 && n_rest <= std::min(ckpt_tail_fuse, n_ubatch) && n_rest <= n_batch;
                        for (int32_t i = start; fuse && i < slot.task->n_tokens(); ++i) {
                            fuse = input_tokens[i] != LLAMA_TOKEN_NULL;
                        }
                        return fuse;
                    };

                    // a checkpoint break at the current position: the virtual call [incall_start, here) ends, its checkpoint is decided
                    // as at the end of a call that does not finish the prompt, and the next one starts. false: end the batch here
                    auto incall_cut = [&]() -> bool {
                        const int32_t e = slot.prompt.n_tokens();
                        if (!incall || e >= n_input_tokens || batch.size() >= n_batch || input_tokens[e] == LLAMA_TOKEN_NULL) {
                            return false;
                        }
                        const bool near_end = n_input_tokens < e + n_ubatch;
                        const bool user_start = spans.is_user_start(incall_start);
                        const bool fork       = do_checkpoint && !has_mtmd && incall_start == slot.n_ckpt_fork; // the start of a batch, see below
                        const bool end        = near_end && !slot.is_ckpt_place(incall_start);
                        bool ck = do_checkpoint && (user_start || end);
                        ck = ck && !(incall_start == incall_first && has_mtmd);
                        ck = ck && (incall_ck_empty() || incall_start == last_user_pos || end ||
                                incall_start > incall_ck_back() + params_base.checkpoint_min_step);
                        if (incall_start == incall_first) {
                            // the first call: its checkpoint holds the state before the batch, as now
                            const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                            const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
                            if ((ck || fork) && pos_min >= 0) {
                                create_checkpoint(slot, e - incall_start, pos_min, pos_max, nullptr, 0, nullptr, nullptr, !ck);
                            }
                        } else {
                            ckpt_incall_cuts.back().create = ck;
                        }
                        ckpt_incall_cuts.push_back({ batch.size() - n_tokens_prev, e, false, false, {}, {} });
                        ckpt_incall_slot = slot.id;
                        incall_start = e;
                        fuse_rest    = incall_fuse_rest(e);
                        SLT_TRC(slot, "in-call checkpoint cut at n_tokens = %d (batch index %d)\n", e, batch.size() - n_tokens_prev);
                        return true;
                    };

                    // LLAMA_SERVER_CKPT_MIN_SPAN: the restart point the cuts below are measured from. With LLAMA_SERVER_CKPT_INCALL the
                    // breaks keep their places, they are no batches of their own there
                    const bool span_on = ckpt_span.enabled() && do_checkpoint && !incall;
                    const server_ckpt_restart span_from = !span_on ? server_ckpt_restart { 0, false } :
                        slot.prompt.ckpt_restart(slot.prompt.n_tokens(),
                            !has_mtmd && llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id) >= 0, ckpt_span.n_user);
                    bool span_need_start = false; // a cut was left out because of the checkpoint at the start of this batch

                    auto span_skip = [&](int32_t n_min) {
                        if (!span_on || slot.prompt.n_tokens() - span_from.n_tokens > n_min) {
                            return false;
                        }
                        span_need_start = span_need_start || span_from.at_start;
                        const int64_t k = ++n_ckpt_span_skip;
                        // logged at powers of two
                        if ((k & (k - 1)) == 0) {
                            SLT_INF(slot, "no checkpoint cut at n_tokens = %d, %d past the last restart point (LLAMA_SERVER_CKPT_MIN_SPAN, skip %" PRId64 ")\n",
                                    slot.prompt.n_tokens(), (int) (slot.prompt.n_tokens() - span_from.n_tokens), k);
                        }
                        return true;
                    };

                    if (spec) {
                        // the tokens of a re-prefill after a pause include generated ones: the drafter reads all of them
                        common_speculative_set_prompt_end(spec.get(), slot.id, slot.preempt_reprefill ? -1 : slot.task->tokens.pos_next());
                    }

                    // the prompts part within this batch: end it at the last place before that where an ubatch ends anyway. A cut inside an
                    // ubatch makes one more of them (Qwen4 on a W6800: 0.2 s), and the next prompt reads less than one ubatch more
                    int32_t n_fork_cut = slot.n_ckpt_fork;
                    if (do_checkpoint && !has_mtmd && n_fork_cut > slot.prompt.n_tokens() && n_fork_cut - slot.prompt.n_tokens() <= n_batch - batch.size()) {
                        const int32_t n_full = (n_fork_cut - slot.prompt.n_tokens()) / n_ubatch * n_ubatch;
                        if (n_full > 0) {
                            n_fork_cut = slot.prompt.n_tokens() + n_full;
                        } else if (slot.prompt.n_tokens() - (int32_t) slot.stats.n_prompt_cached >= ckpt_fork_min) {
                            slot.n_ckpt_fork = n_fork_cut = slot.prompt.n_tokens(); // the start of this batch
                        }
                    }

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < n_input_tokens && batch.size() < n_batch) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // a waiting slot copies the state from here in the next iteration
                        if (slot.prompt.n_tokens() == slot.n_tokens_split) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        slot.set_batch_span(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);

                        // the prompts part here. This happens once: the batch ends, also with LLAMA_SERVER_CKPT_INCALL=1 (one state less in memory)
                        if (do_checkpoint && !fuse_rest && slot.prompt.n_tokens() == n_fork_cut) {
                            slot.n_ckpt_fork = n_fork_cut;
                            break;
                        }

                        // LLAMA_SERVER_CKPT_INCALL=1: the breaks below, with the checkpoints the separate calls would have made
                        if (incall) {
                            bool brk = false;
                            if (do_checkpoint && !fuse_rest && spans.is_user_start(slot.prompt.n_tokens())) {
                                const auto pos = slot.prompt.n_tokens();
                                brk = pos == last_user_pos || incall_ck_empty() || pos > incall_ck_back() + params_base.checkpoint_min_step;
                            }
                            if (!brk && do_checkpoint && !fuse_rest) {
                                for (int offset : { 4 + n_ubatch, 4 }) {
                                    const int n_last = std::min(n_batch, offset);
                                    brk = brk || n_input_tokens == slot.prompt.n_tokens() + n_last;
                                }
                            }
                            if (brk && !incall_cut()) {
                                break;
                            }
                            continue;
                        }

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        if (do_checkpoint && !fuse_rest && spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto n_last = slot.prompt.last_ckpt();

                            if ((pos == last_user_pos || n_last < 0 || pos > n_last + params_base.checkpoint_min_step) &&
                                    !span_skip(ckpt_span.n_user)) {
                                break;
                            }
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint && !fuse_rest) {
                            static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                const int n_last = std::min(n_batch, offset);
                                if (n_input_tokens == slot.prompt.n_tokens() + n_last && !span_skip(ckpt_span.n_end)) {
                                    // LLAMA_SERVER_LM_TAIL_MERGE: keep the rest up to 4 tokens before the end in this batch
                                    // (it fits: n_last = offset tokens remain) and split it as the two calls would have
                                    if (lm_tail_merge && lm_tail_merge_spec && offset == 4 + n_ubatch && n_last == offset &&
                                            n_tokens_prev == 0 && !has_mtmd && batch.size() + (offset - 4) <= n_batch &&
                                            (lm_tail_merge_any || llama_layer_major_prompts(ctx_tgt))) {
                                        const llama_pos pos_cut = slot.prompt.tokens.pos_next();
                                        llama_set_ubatch_cut(ctx_tgt, slot.id, pos_cut);
                                        if (ctx_dft) {
                                            llama_set_ubatch_cut(ctx_dft, slot.id, pos_cut);
                                        }
                                        const int64_t k = ++n_lm_tail_merge;
                                        // logged at powers of two
                                        if ((k & (k - 1)) == 0) {
                                            SLT_INF(slot, "checkpoint cut at pos %d kept in this batch (%d + %d tokens, LLAMA_SERVER_LM_TAIL_MERGE, merge %" PRId64 ")\n",
                                                    (int) pos_cut, (int) batch.size(), offset - 4, k);
                                        }
                                        continue;
                                    }
                                    if (lm_tail_merge && lm_tail_merge_spec && offset == 4 + n_ubatch && n_last == offset &&
                                            n_tokens_prev == 0 && !has_mtmd && batch.size() + (offset - 4) > n_batch &&
                                            (lm_tail_merge_any || llama_layer_major_prompts(ctx_tgt))) {
                                        // the rest does not fit next to this batch: the prompt needs this call at this n_batch
                                        // (every split of it into n_batch calls has as many), a larger -b keeps the tail merged
                                        const int64_t k = ++n_lm_tail_room;
                                        if ((k & (k - 1)) == 0) {
                                            SLT_INF(slot, "checkpoint cut at pos %d not kept in this batch: %d + %d tokens > n_batch %d (LLAMA_SERVER_LM_TAIL_MERGE, %" PRId64 ")\n",
                                                    (int) slot.prompt.tokens.pos_next(), (int) batch.size(), offset - 4, n_batch, k);
                                        }
                                    }
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    if (incall && ckpt_incall_slot == slot.id) {
                        if (slot.prompt.n_tokens() == incall_start) {
                            // the batch ended at the last cut: that call is not in this batch
                            ckpt_incall_cuts.pop_back();
                            incall_final_decided = true;
                        } else if (batch.size() >= n_batch && slot.prompt.n_tokens() < n_input_tokens) {
                            // a call of its own would take more tokens than the batch has room for: it starts the next batch instead
                            batch.truncate(n_tokens_prev + ckpt_incall_cuts.back().idx);
                            slot.prompt.tokens.keep_first(incall_start);
                            ckpt_incall_cuts.pop_back();
                            incall_final_decided = true;
                        }
                        if (incall_final_decided) {
                            incall_start = ckpt_incall_cuts.empty() ? incall_first : (int32_t) ckpt_incall_cuts.back().n_tokens;
                        }
                        if (ckpt_incall_cuts.empty()) {
                            ckpt_incall_slot = -1;
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = incall ? slot.prompt.n_tokens() - incall_start : batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool is_place = slot.is_ckpt_place(n_tokens_start);
                    const bool near_prompt_end = n_input_tokens < slot.prompt.n_tokens() + n_ubatch && !is_place;

                    const bool is_user_start = spans.is_user_start(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;
                    bool is_fork = do_checkpoint && !has_mtmd && n_tokens_start == slot.n_ckpt_fork;

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == n_input_tokens) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        // [TAG_PREEMPT] Except a re-prefill's last token under a backend sampler: it was sampled before the park, and sampling again would advance the stream's RNG by one draw.
                        if (!(slot.preempt_reprefill && slot.backend_sampler && !slot.can_speculate())) {
                            batch.set_output(batch.size() - 1, true);
                        }

                        slot.i_batch = batch.size() - 1;

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        if (!slot.preempt_reprefill) {
                            slot.stats.n_gen = 0;

                            slot.init_sampler();
                        }
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message or we are near the end of the prompt
                        if (!is_user_start && !near_prompt_end && !span_need_start) {
                            do_checkpoint = false;
                        }
                    }

                    // LLAMA_SERVER_CKPT_MIN_SPAN: the state at the start of this batch is (almost) the last checkpoint
                    if (span_on && !span_from.at_start) {
                        do_checkpoint = false;
                    }

                    if (is_place && !is_user_start) {
                        do_checkpoint = false;
                    }

                    if (incall && (incall_start != incall_first || incall_final_decided)) {
                        // the last virtual call: its checkpoint is created after the decode from the state at its cut (the memory
                        // checks are made then); a call that ends at its break was decided there
                        if (!incall_final_decided) {
                            ckpt_incall_cuts.back().create = do_checkpoint && (incall_ck_empty() || is_last_user_message ||
                                near_prompt_end || n_tokens_start > incall_ck_back() + params_base.checkpoint_min_step);
                        }
                        do_checkpoint = false;
                        is_fork       = false;
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // no need to create checkpoints that are too close together, unless it's the last user message
                    do_checkpoint = do_checkpoint && (
                            slot.prompt.last_ckpt() < 0 ||
                            is_last_user_message || near_prompt_end || span_need_start ||
                            n_tokens_start > slot.prompt.last_ckpt() + params_base.checkpoint_min_step);
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint || (is_fork && pos_min >= 0)) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max, nullptr, 0, nullptr, nullptr, !do_checkpoint);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            };

            if (order.empty()) {
                iterate(slots, add_prompt);
            } else {
                iterate(order, add_prompt);
            }
        }

        if (prompt_group.n_shared > 0 && batch.size() > n_rows_writing) {
            prompt_group.count(batch.size() - n_rows_writing);
        }

        if (batch.size() != n_rows_writing) {
            plan_n_draft = -1; // prompt tokens beside the drafts: not the time of a writing step
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                slot.set_batch_span(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            int32_t res = 0;
            if (!slot.mbatch.contains(cur_token_idx)) {
                // encode on the worker thread, so we can still handle metrics tasks
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
            }

            const int32_t n_batch_before = batch.size();
            if (res != 0 || !batch.add_media(slot.id, { slot.mbatch, chunk.get(), slot.prompt.tokens.pos_next(), mtmd_decode_use_mrope(slot.mctx) }, slot.need_embd())) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }
            // lfm3-d1: a spoken question is in the attention scope of its question
            if (!slot.task->decision.attn_scope.empty()) {
                for (int32_t i = n_batch_before; i < batch.size(); i++) {
                    batch.set_attn_scope(i, slot.task->decision.attn_scope[cur_token_idx + i - n_batch_before]);
                }
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // LLAMA_SERVER_CKPT_INCALL=1: the speculative decoding processes the view [off, off + n) in the segments between its cuts
    // (view indices), as it processed the separate calls, and the draft state is saved at each cut that gets a checkpoint
    bool incall_spec_segments(int32_t off, int32_t n, const std::vector<int32_t> & cuts) {
        bool ok = true;
        int32_t s0 = 0;
        size_t  i_cut = ckpt_incall_done; // the first cut of this view
        for (size_t j = 0; j <= cuts.size() && ok; ++j) {
            const int32_t s1 = j < cuts.size() ? cuts[j] : n;
            batch.render(off + s0, s1 - s0);
            ok = common_speculative_process_segment(spec.get(), batch.view, s0);
            if (ok && j < cuts.size()) {
                while (i_cut < ckpt_incall_cuts.size() && ckpt_incall_cuts[i_cut].idx < off + s1) {
                    i_cut++;
                }
                GGML_ASSERT(i_cut < ckpt_incall_cuts.size() && ckpt_incall_cuts[i_cut].idx == off + s1);
                auto & cut = ckpt_incall_cuts[i_cut];
                if (cut.create) {
                    common_prompt_checkpoint tmp;
                    tmp.update_dft(ctx_dft, ckpt_incall_slot, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    cut.data_dft = std::move(tmp.data_dft);
                    cut.data_spec.clear();
                    common_speculative_get_state(spec.get(), ckpt_incall_slot, cut.data_spec);
                    cut.have_dft = true;
                }
            }
            s0 = s1;
        }
        // the whole view again, for post_decode()
        batch.render(off, n);
        return ok;
    }

    // LLAMA_SERVER_CKPT_INCALL=1: after the view [off, off + n) is decoded, the checkpoints at the cuts it processed, from
    // the states libllama saved inside the call (a cut at the end of the view: the state now)
    void incall_create(int32_t off, int32_t n) {
        server_slot * slot = nullptr;
        for (auto & s : slots) {
            if (s.id == ckpt_incall_slot) {
                slot = &s;
            }
        }
        GGML_ASSERT(slot != nullptr);

        int32_t i_call = 0; // the index of the cut in the call
        while (ckpt_incall_done < ckpt_incall_cuts.size() && ckpt_incall_cuts[ckpt_incall_done].idx <= off + n) {
            const auto & cut = ckpt_incall_cuts[ckpt_incall_done++];
            const bool in_call = cut.idx < off + n;

            const uint8_t * data = nullptr;
            size_t size = 0;
            llama_pos pos_min = -1;
            llama_pos pos_max = -1;
            if (in_call) {
                if (!llama_get_batch_cut_state(ctx_tgt, i_call++, &data, &size, &pos_min, &pos_max)) {
                    SLT_ERR(*slot, "the state at the in-call cut n_tokens = %" PRId64 " was not saved, no checkpoint there\n", cut.n_tokens);
                    continue;
                }
            } else {
                pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot->id);
                pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot->id);
            }

            // nothing to checkpoint yet, as at the start of a call
            if (!cut.create || pos_min < 0) {
                continue;
            }

            if (in_call && spec && ctx_dft != nullptr && !cut.have_dft) {
                SLT_ERR(*slot, "the draft state at the in-call cut n_tokens = %" PRId64 " was not saved, no checkpoint there\n", cut.n_tokens);
                continue;
            }

            create_checkpoint(*slot, slot->prompt.n_tokens() - cut.n_tokens, pos_min, pos_max, data, size,
                in_call && cut.have_dft ? &cut.data_dft : nullptr, in_call && cut.have_dft ? &cut.data_spec : nullptr);
        }
    }

    // the KV cache is full: pause the request that the scheduler picks so that the others can go on
    // the batch entries from `off` on are not decoded yet, the ones of the paused request are dropped
    // returns false when no request can be paused to make room
    bool preempt_slot(int32_t off) {
        GGML_ASSERT(off >= 0 && off < batch.size());

        // tokens of each slot in the batch that are not decoded yet
        std::vector<int32_t> n_undecoded;
        for (const auto & slot : slots) {
            n_undecoded.push_back((int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.end(), [&](const auto & t) { return t.id_slot == slot.id; }));
        }

        const int id_victim = slot_sched.select_preempt_victim(get_slot_infos(), batch.tokens[off].id_slot, n_undecoded);
        if (id_victim < 0) {
            return false;
        }

        pause_slot(get_slot_by_id(id_victim), off);

        return true;
    }

    // frees the cells of a request, it recomputes its tokens later
    void pause_slot(server_slot * victim, int32_t off) {
        // the entries of the victim that are not decoded yet and sit before batch index i
        const auto n_removed_before = [&](int32_t i) {
            return (int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.begin() + std::max(i, off),
                    [&](const auto & t) { return t.id_slot == victim->id; });
        };

        // fix the batch index of the other slots, then drop the entries of the victim
        victim->i_batch = -1;

        for (auto & slot : slots) {
            if (slot.i_batch >= 0) {
                slot.i_batch -= n_removed_before(slot.i_batch);
            }
            for (auto & i : slot.spec_i_batch) {
                i -= n_removed_before(i);
            }
        }

        const int32_t n_removed = n_removed_before(batch.size());
        batch.remove_slot(victim->id, off);

        victim->prompt.tokens.keep_first(victim->prompt.n_tokens() - n_removed);

        // the drafts were in the entries removed above, they are made again after resuming
        if (victim->can_speculate()) {
            victim->spec_draft.clear();
            victim->spec_draft_q.clear();
            victim->spec_i_batch.clear();
            victim->spec_tree.clear();
            victim->spec_ckpt.clear();
            victim->spec_is_replay = false;
        }

        if (victim->state != SLOT_STATE_PREEMPTED) {
            victim->preempt_tokens = victim->prompt.tokens.get_text_tokens();
            victim->preempt_checkpoints = std::move(victim->prompt.checkpoints);
            victim->preempt_forks       = std::exchange(victim->prompt.forks, {});
            victim->preempt_state  = victim->state == SLOT_STATE_GENERATING ? SLOT_STATE_GENERATING : SLOT_STATE_PROCESSING_PROMPT;
        }

        metrics.n_kv_preempted++;
        metrics.n_kv_preempted_tokens += victim->prompt.n_tokens();

        // cells shared with another slot (see copy_prefix_to) stay with it, only the cells of this request are freed
        // prompt_clear() ends the sharing, the recompute fills cells of its own
        victim->prompt_clear();
        // a pause can last as long as the reply of another chat: tell a streaming client, as for a parked slot
        // a request that is paused again while it recomputes its tokens has been told already
        if (victim->state != SLOT_STATE_PREEMPTED) {
            if (!victim->wait_notified) {
                send_preempt_notice(*victim, true);
            }
            victim->wait_notified = false;
            victim->t_wait_us     = 0;
        }

        victim->state         = SLOT_STATE_PREEMPTED;
        victim->preempt_epoch = n_slot_release;

        retry_deferred_to_pass();
    }

    // cells were freed without a slot release: a waiting request may fit next to the paused one now
    void retry_deferred_to_pass() {
        if (slot_sched.pass_paused > 0) {
            queue_tasks.pop_deferred_tasks(-1, /* in_order = */ true);
        }
    }

    // a request that has passed a paused one slows down the older ones: when it has written what was counted for it, it waits behind them
    void pause_passed_slots() {
        if (slot_sched.pass_paused == 0) {
            return;
        }

        int id_oldest = INT_MAX; // paused task
        for (const auto & slot : slots) {
            if (slot.state == SLOT_STATE_PREEMPTED) {
                id_oldest = std::min(id_oldest, slot.task->id);
            }
        }

        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->id < id_oldest || !server_slot_sched::is_pass_task(*slot.task)) {
                continue;
            }

            const int32_t n_max = slot_sched.n_pass_max(*slot.task, std::min(kv_cells_now(), (int32_t) llama_n_ctx(ctx_tgt)));

            if (n_max > 0 && (int32_t) slot.stats.n_gen >= n_max) {
                SLT_WRN(slot, "%d tokens written while an older request is paused, pausing this one until that one goes on\n", (int32_t) slot.stats.n_gen);
                pause_slot(&slot, 0);
            }
        }
    }

    // [TAG_PREEMPT] For clients deciding whether to rely on parking; notices is the in-stream notice protocol version.
    json preempt_props() const {
        json res = json {
            { "enabled",     params_base.kv_unified && slots.size() >= 2 && params_base.preempt_ram_mib != 0 &&
                             !preempt_recurrent && !preempt_unshared && ctx_tgt && llama_get_memory(ctx_tgt) },
            { "ram_mib",     params_base.preempt_ram_mib },
            { "async",       false },
            { "notices",     2 },
            { "recurrent",   preempt_recurrent },
            { "granularity", 1 },
            { "policy",      "fcfs" },
            { "recompute",   params_base.preempt_recompute },
        };

        // [TAG_KVU_RESIDENT] only with --kv-resident-seqs, so the default contract keeps its keys
        if (preempt_n_seq_resident > 0) {
            res["resident"] = preempt_n_seq_resident;
        }

        return res;
    }

    bool preempt_last_resort_possible() const {
        return params_base.kv_unified && params_base.preempt_ram_mib != 0 && !preempt_recurrent && !preempt_unshared && slots.size() >= 2 && llama_get_memory(ctx_tgt);
    }

    // [TAG_PREEMPT] Retry ladder exhausted: give up the batch, rewind residents to the cache's token boundary and park the smallest. A media chunk mid-prompt keeps the old path.
    bool preempt_last_resort(int32_t off) {
        preempt_rewound = false;

        if (!preempt_last_resort_possible()) {
            return false;
        }

        // [TAG_PREEMPT] A realtime transcription slot's audio rows are consumed when the batch is built and its stream does not produce them again, so the batch cannot be given up and rebuilt: keep the old path.
        for (const auto & slot : slots) {
            if (slot.is_processing() && !slot.preempt_is_out() && slot.audio_stream) {
                return false;
            }
        }

        int32_t n_running = 0;

        for (auto & slot : slots) {
            if (!slot.is_processing() || slot.state == SLOT_STATE_PARKED) {
                continue;
            }

            // A resident mid-prompt on a media chunk cannot be rewound to a token boundary; a generating one can.
            if (slot.prompt.tokens.has_mtmd && slot.state != SLOT_STATE_GENERATING) {
                return false;
            }

            n_running++;
        }

        if (n_running < 2) {
            return false;  // a conversation that does not fit alone is a real overflow
        }

        for (auto & slot : slots) {
            if (slot.is_processing() && slot.state != SLOT_STATE_PARKED && slot.state != SLOT_STATE_WAIT_OTHER) {
                slot.rewind_to_cache();
            }
        }

        preempt_rewound = true;

        const int32_t n_ctx = kv_cells_now(); // in place of the member
        const int32_t n_cells  = n_ctx;
        int32_t       n_parked = 0;

        while (preempt_release_waiting()) {
            n_parked++;
        }

        for (;;) {
            const int32_t n_used = preempt_kv_used() + preempt_kv_reserve();

            if (n_parked > 0 && n_used + preempt_n_margin() <= n_cells) {
                break;
            }

            bool recompute = false;

            server_slot * victim = preempt_pick_victim(&recompute);

            if (!victim) {
                break;
            }

            const int32_t n_tokens = victim->prompt.n_tokens();
            const int64_t t_start  = ggml_time_us();

            if (!preempt_park(*victim, recompute)) {
                break;
            }

            n_parked++;

            SLT_WRN(*victim, "preempted as a last resort%s: %d cells released in %.2f ms, %.1f MiB parked, kv %d/%d (wanted %d), preemptions %d\n",
                    victim->preempt_recompute ? " by dropping its cells" : "",
                    n_tokens,
                    (ggml_time_us() - t_start) / 1e3,
                    victim->preempt_state_size() / (1024.0 * 1024.0),
                    preempt_kv_used(), n_cells, n_used,
                    victim->n_preempt);
        }

        if (n_parked == 0) {
            return preempt_fail_largest_family();  // nothing parked: the error path cleans up the rewind
        }

        SRV_WRN("last resort: batch given up at off = %d, %d slot(s) parked, kv %d/%d resident\n",
                off, n_parked, preempt_kv_used(), n_cells);

        return true;
    }

    // [TAG_PREEMPT] n_cmpl > 1 slots cannot be parked: when nothing else can be, end only the family holding the most cells, not every slot.
    bool preempt_fail_largest_family() {
        auto family_of = [](const server_slot & slot) {
            return slot.task->is_parent() ? slot.task->id : slot.task->id_parent;
        };

        auto running = [](const server_slot & slot) {
            return slot.is_processing() && !slot.preempt_is_out();
        };

        int     family  = -1;
        int32_t n_cells = 0;

        for (const auto & slot : slots) {
            if (!running(slot) || !preempt_is_family(slot)) {
                continue;
            }

            int32_t n = 0;

            std::vector<llama_seq_id> seqs;

            for (const auto & other : slots) {
                if (running(other) && preempt_is_family(other) && family_of(other) == family_of(slot)) {
                    n += other.prompt.n_tokens();
                    seqs.push_back(other.id);
                }
            }

            // [TAG_PREEMPT] The members share their prompt's cells, so the sum of their prompts counts it once per member; read what ending them frees.
            if (const int32_t n_freed = preempt_kv_reclaim(seqs); n_freed >= 0) {
                n = n_freed;
            }

            // one that waits for its start holds no cells: ending it frees nothing, and the next one that comes would be ended as well
            if (n <= 0) {
                continue;
            }

            if (family < 0 || n > n_cells) {
                family  = family_of(slot);
                n_cells = n;
            }
        }

        bool others = false;

        for (const auto & slot : slots) {
            others |= running(slot) && (!preempt_is_family(slot) || family_of(slot) != family);
        }

        if (family < 0 || !others) {
            return false;
        }

        for (auto & slot : slots) {
            if (running(slot) && preempt_is_family(slot) && family_of(slot) == family) {
                SLT_WRN(slot, "%s", "the n_cmpl > 1 request holding the most cells cannot be parked, ending it alone\n");
                send_error(slot, kv_full_error());
                slot.release();
                slot.prompt_clear();
            }
        }

        return true;
    }

    // [TAG_PREEMPT] terminate_one_slot() for a server that parks: a parked slot holds no cells, so only residents are candidates,
    // sized by the cells ending them frees. After the last resort rewound the residents the batch is given up; otherwise the
    // victim's undecoded entries are removed and the rest continue. Returns false when fewer than two residents run.
    bool preempt_terminate_one_resident(int32_t off, const std::string & reason) {
        server_slot * victim   = nullptr;
        int32_t       n_victim = -1;
        int           n_res    = 0;

        for (auto & slot : slots) {
            if (!slot.is_processing() || slot.preempt_is_out()) {
                continue;
            }

            n_res++;

            int32_t n = preempt_kv_reclaim({ slot.id });
            if (n < 0) {
                n = slot.prompt.n_tokens();
            }

            if (!victim || n > n_victim) {
                victim   = &slot;
                n_victim = n;
            }
        }

        if (n_res < 2) {
            return false;
        }

        SRV_WRN("terminating resident slot %d (%d cells) to free space, %d parked slot(s) kept, %d other resident(s) continue\n",
                victim->id, n_victim, (int) std::count_if(slots.begin(), slots.end(), [](const server_slot & s) { return s.preempt_is_out(); }), n_res - 1);

        send_error(*victim, reason);
        victim->release();
        victim->prompt_clear();
        victim->i_batch = -1;
        victim->spec_draft.clear();
        victim->spec_i_batch.clear();
        victim->spec_tree.clear();

        if (preempt_rewound) {
            preempt_rewound = false;
            return true;  // the caller gives the batch up
        }

        std::vector<int32_t> remap(batch.tokens.size(), -1);
        std::vector<server_batch::token> kept;
        kept.reserve(batch.tokens.size());
        for (int32_t i = 0; i < (int32_t) batch.tokens.size(); i++) {
            if (i >= off && batch.tokens[i].id_slot == victim->id) {
                continue;
            }
            remap[i] = (int32_t) kept.size();
            kept.push_back(batch.tokens[i]);
        }
        batch.tokens = std::move(kept);

        auto remap_idx = [&](int32_t & i) {
            i = i >= 0 && i < (int32_t) remap.size() ? remap[i] : -1;
        };
        for (auto & slot : slots) {
            remap_idx(slot.i_batch);
            for (auto & i : slot.spec_i_batch) {
                remap_idx(i);
            }
        }

        return true;
    }

    bool batch_has_spec_groups() const {
        for (const auto & slot : slots) {
            if (!slot.spec_i_batch.empty()) {
                return true;
            }
        }

        return false;
    }

    bool batch_reads_prompt() const {
        return std::any_of(slots.begin(), slots.end(), [](const server_slot & slot) {
            return slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT;
        });
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        // note: model_dft is null when no separate draft model is loaded (ngram-*, draft-mtp)
        if (spec && model_dft && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        // the speculative context processes the batch in the same yield; its outputs are read at the end of
        // post_decode(), so the draft decode overlaps with the sampling of the target outputs
        if (one_pass_min > 0 || prompt_group.n_shared > 0) {
            // LLAMA_SERVER_PROMPT_GROUP_SHARED: a batch cut for a writing chat borrows no more memory than with that --batch-size
            const int32_t n_window = one_pass_min > 0 && !batch_one_pass ? n_batch_default : 0;
            llama_set_prompt_window(ctx_tgt, prompt_group.n_max > 0 ? prompt_group.size(n_window > 0 ? n_window : prompt_group.n_max) : n_window);
        }
        // LLAMA_SERVER_CKPT_INCALL=1: the cuts inside this view (a retry with a smaller n_batch may end a view at one)
        std::vector<int32_t> incall_cuts;
        if (ckpt_incall_slot >= 0) {
            for (size_t i = ckpt_incall_done; i < ckpt_incall_cuts.size(); ++i) {
                const int32_t c = ckpt_incall_cuts[i].idx;
                if (c > off && c < off + batch.view.size()) {
                    incall_cuts.push_back(c - off);
                }
            }
            if (!incall_cuts.empty() &&
                    !llama_set_batch_cuts(ctx_tgt, incall_cuts.data(), (int32_t) incall_cuts.size(), ckpt_incall_slot, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                SRV_ERR("%s", "failed to set the in-call checkpoint cuts\n");
                incall_cuts.clear();
            }
        }

        // LLAMA_ROWS_AHEAD: one prompt goes on behind this batch, its next ubatch can find its rows gathered
        if (rows_ahead && off + batch.view.size() == batch.size()) {
            server_slot * next = nullptr;
            int n_prompts = 0;
            for (auto & slot : slots) {
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT && slot.task) {
                    next = &slot;
                    n_prompts++;
                }
            }
            if (n_prompts == 1 && next->prompt.n_tokens() > 0) {
                std::vector<llama_token> toks;
                const int32_t beg = next->prompt.n_tokens();
                const int32_t end = std::min<int32_t>(next->task->n_tokens(), beg + llama_n_batch(ctx_tgt));
                for (int32_t i = beg; i < end && next->task->tokens[i] != LLAMA_TOKEN_NULL; ++i) {
                    toks.push_back(next->task->tokens[i]);
                }
                llama_set_next_tokens(ctx_tgt, next->prompt.tokens.pos_next(), toks.data(), toks.size());
            }
        }

        int ret = 0;
        bool spec_ok = true;
        queue_tasks.yield_to_queue([&]() {
            // a draft decode left in flight may still read the target outputs this decode overwrites
            common_speculative_sync(spec.get());

            if (spec) {
                llama_set_embeddings_nextn_unread(ctx_tgt, common_speculative_batch_unread(spec.get(), batch.view));
            }

            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());

            if (spec) {
                llama_set_embeddings_nextn_unread(ctx_tgt, false); // the image chunks are decoded elsewhere
            }

            if (ret == 0 && spec && !incall_cuts.empty() && common_speculative_can_process_segments(spec.get())) {
                // the draft processes the batch in the segments of the separate calls, in their order (the target rows of
                // every segment are in this call's outputs), and its state is saved at each cut as a call end left it
                llama_synchronize(ctx_tgt);
                spec_ok = incall_spec_segments(off, batch.view.size(), incall_cuts);
            } else
            if (ret == 0 && has_output && spec && common_speculative_can_overlap_target(spec.get())) {
                spec_ok = common_speculative_process_overlap(spec.get(), batch.view);
                llama_synchronize(ctx_tgt);
                common_speculative_finish_target_read(spec.get());
            } else {
                if (ret == 0 && has_output) {
                    llama_synchronize(ctx_tgt);
                }

                // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
                //       for now, always re-evaluate for simplicity
                //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
                if (ret == 0 && spec) {
                    spec_ok = common_speculative_process_async(spec.get(), batch.view);
                }
            }
        });

        if (ret != 0) {
            // a failing batch is retried in halves, so with a single token the one at `off` is the one that cannot
            // get a cell and no smaller batch can fit: make room by pausing a request.
            // A smaller batch splits the drafts of a slot, which is not supported, so with speculative decoding
            // a request is paused at the first failure
            // TODO: should a request be paused before n_batch is halved down to 1?
            if (ret == 1 && params_base.kv_unified_preempt && params_base.kv_unified && (n_batch == 1 || spec)) {
                // idle slots keep their cells until the next task, free them before pausing a running request
                if (try_clear_idle_slots() || preempt_slot(off)) {
                    return false; // retry, cells were freed
                }
            }

            {
                std::string err;

                // [TAG_PREEMPT] Halving would split a slot's sampled token from its draft and make the verify step throw.
                // [TAG_KVU_RESIDENT] When only the window cache is short, a narrower step still reads the prompt at speed and spec_view_size() keeps the drafts
                // whole. Parked at the first failure, a second chat would wait for the whole reply of the first.
                const bool narrower = (int32_t) batch.view.size() > preempt_swa_read_min() && preempt_swa_read_min() > 0;

                // [TAG_KVU_RESIDENT] The windows filled up in the middle of the batch: the rest of it would crawl through, so the batch is given up and the newest
                // request parked, as preempt_swa_crowded() does between steps. With nobody to park it goes on as before.
                if (ret == 1 && n_batch > 1 && preempt_swa_read_min() > 0 && !narrower && preempt_last_resort_possible() && batch_reads_prompt()) {
                    if (try_clear_idle_slots()) {
                        return false;  // retry at the same width
                    }

                    // asked first: with nobody to park, the last resort ends an n_cmpl > 1 request
                    bool recompute = false;

                    preempt_in_batch = true;
                    const bool any = preempt_pick_victim(&recompute) != nullptr;
                    preempt_in_batch = false;

                    if (any && preempt_last_resort(off)) {
                        preempt_batch_abandoned = true;
                        return true;
                    }
                }

                if (ret == 1 && n_batch > 1 && preempt_last_resort_possible() && batch_has_spec_groups() && !narrower) {
                    if (try_clear_idle_slots()) {
                        SRV_WRN("%s", "failed to find free space in the KV cache, retrying after purging an idle slot\n");
                        return false;  // retry at the same width
                    }

                    n_batch = 1;
                }

                if (n_batch == 1 && ret == 1) {
                    if (preempt_last_resort(off)) {
                        preempt_batch_abandoned = true;
                        return true;
                    }

                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = kv_full_error();
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    // [TAG_PREEMPT] A parked slot holds no cells but keeps its tokens, so it could be taken for the largest; end the residents only, below.
                    if (ret == 1 && preempt_any_out()) {
                        const bool rewound = preempt_rewound;

                        if (!kv_full_abort_all() && preempt_terminate_one_resident(off, err)) {
                            n_batch = llama_n_batch(ctx_tgt);
                            if (rewound) {
                                preempt_batch_abandoned = true;
                                return true;
                            }
                            return false;
                        }

                        SRV_WRN("%s", "parked slots hold no cells: ending the resident slots only\n");
                    } else
                    if (ret == 1 && !kv_full_abort_all() && terminate_one_slot(off, err)) {
                        n_batch = llama_n_batch(ctx_tgt);
                        return false;
                    }

                    for (auto & slot : slots) {
                        if (slot.is_processing() && slot.state != SLOT_STATE_PARKED) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);

            // the checkpoints at the cuts this view processed, in their order
            if (ckpt_incall_slot >= 0) {
                incall_create(off, batch.view.size());
            }
        }

        if (!spec_ok) {
            SRV_ERR("%s", "failed to process speculative batch\n");

            // TODO: handle error
            throw std::runtime_error("failed to process speculative batch");
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            // when the batch was split for lack of cells, the end of the prompt can still be ahead: its members would start from a cut state
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent() && slot.i_batch < off + (int32_t) batch.view.size()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    // LLAMA_SERVER_SPEC_SPLIT_THROW=1: abort every slot when a sub-batch splits a speculative block (the previous behaviour)
    static bool spec_split_throw() {
        static const bool v = getenv("LLAMA_SERVER_SPEC_SPLIT_THROW") != nullptr && atoi(getenv("LLAMA_SERVER_SPEC_SPLIT_THROW")) != 0;
        return v;
    }

    // removes the undecoded draft tokens of the slot from the batch, the slot then samples one token at spec_i_batch[0]
    void spec_drop_draft(server_slot & slot) {
        const int32_t first  = slot.spec_i_batch.front();
        const int32_t n_drop = (int32_t) slot.spec_i_batch.size() - 1;

        batch.tokens.erase(batch.tokens.begin() + first + 1, batch.tokens.begin() + first + 1 + n_drop);
        for (auto & other : slots) {
            if (other.i_batch > first) {
                other.i_batch -= n_drop;
            }
            for (auto & i : other.spec_i_batch) {
                if (i > first) {
                    i -= n_drop;
                }
            }
        }

        // no accept(): the drafter's verify buffers still hold the previous decode, process() of the kept token refreshes them
        if (slot.spec_tree.empty()) {
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_drop);
        }
        slot.spec_draft.clear();
        slot.spec_draft_q.clear();
        slot.spec_i_batch.clear();
        slot.spec_tree.clear();
        slot.spec_is_replay = false;
        slot.i_batch = first;
    }

    // size of the sub-batch at off: every speculative block must get its logits from one decode
    int32_t spec_view_size(int32_t off, int32_t n_batch) {
        int32_t n_tokens = std::min(n_batch, batch.size() - off);
        if (n_tokens == batch.size() - off || spec_split_throw()) {
            return n_tokens;
        }

        for (auto & slot : slots) {
            if (!slot.spec_i_batch.empty() && slot.spec_i_batch.front() == off && slot.spec_i_batch.back() >= off + n_tokens) {
                SLT_WRN(slot, "speculative block of %zu tokens does not fit a sub-batch of %d, dropping the draft\n", slot.spec_i_batch.size(), n_tokens);
                spec_drop_draft(slot);
            }
        }

        n_tokens = std::min(n_batch, batch.size() - off);
        int32_t end = off + n_tokens;
        for (const auto & slot : slots) {
            if (!slot.spec_i_batch.empty() && slot.spec_i_batch.front() < end && slot.spec_i_batch.back() >= end) {
                end = std::min(end, slot.spec_i_batch.front());
            }
        }

        return end - off;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // a block entirely outside this sub-batch is sampled when its own sub-batch is decoded
        auto spec_in_view = [&](const server_slot & slot) {
            return !slot.spec_i_batch.empty() && is_inside_view(slot.spec_i_batch.front());
        };

        iterate(slots, [&](server_slot & slot) {
            const bool check = spec_split_throw() || spec_in_view(slot);
            for (auto & i : slot.spec_i_batch) {
                if (check && !is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress && !slot.preempt_reprefill) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                // [TAG_PREEMPT] The re-prefill is back; the already sampled token is decoded next, so do not sample.
                if (slot.preempt_reprefill) {
                    slot.preempt_reprefill_done();
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // A zero-length completion fills the prompt cache. Finish only once its last row has been decoded.
                if (slot.n_predict_max == 0 && slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                        (slot.task->params.res_type == TASK_RESPONSE_TYPE_NONE || slot.task->params.res_type == TASK_RESPONSE_TYPE_OAI_CMPL)) {
                    static const bool prompt_only = [] {
                        const char * env = getenv("LLAMA_SERVER_ZERO_PREDICT");
                        return env == nullptr || std::strcmp(env, "0") != 0;
                    }();
                    if (prompt_only) {
                        slot.i_batch = -1;
                        slot.stop = STOP_TYPE_LIMIT_TOKEN;
                        slot.print_timings();
                        send_final_response(slot);
                        slot.release();
                        return;
                    }
                }

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                const common_sampler_ids_only_scope ids_only; // only the token is read below
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            if (server_nonfinite_guard_enabled() && common_sampler_sampled_nonfinite(slot.smpl.get())) {
                slot_reset_nonfinite(slot, "sample");
                return;
            }

            if (common_draft_tree_n() > 0 && slot.can_speculate()) {
                slot.spec_entropy.push_back(common_sampler_entropy(slot.smpl.get()));
            }

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || !spec_in_view(slot)) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);
            for (auto & i : spec_i_batch) {
                i -= off;
            }

            // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
            const bool use_ckpt_tgt =
                ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

            // Keep only the requested top probabilities and the emitted token's
            // probability. The sampler reuses its candidate array for the next row.
            std::vector<completion_token_output> post_rows;

            // verify and try to accept the draft
            {
                // only a checkpoint restore needs the sampler as it was before the draft
                // the copy holds the candidates of the last sampling, a full vocab of token data
                common_sampler_ptr smpl_save(use_ckpt_tgt ? common_sampler_clone(slot.smpl.get()) : nullptr);

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();
                const bool guard_rows    = server_verify_row_guard();

                static const bool spec_post_probs = [] {
                    const char * env = getenv("LLAMA_SERVER_SPEC_POST_PROBS");
                    return env == nullptr || std::strcmp(env, "0") != 0;
                }();
                std::optional<common_sampler_accept_scope> observe;
                if (spec_post_probs && slot.task->params.post_sampling_probs && slot.task->params.sampling.n_probs > 0) {
                    post_rows.reserve(spec_i_batch.size());
                    observe.emplace(slot.smpl.get(), [&](llama_token tok) {
                        auto & row = post_rows.emplace_back();
                        row.tok = tok;
                        populate_token_probs(slot, row, true, params_base.special, -1); // reads the candidates, not a batch row
                    });
                }

                std::vector<llama_token> accepted;
                if (!slot.spec_tree.empty()) {
                    std::vector<int32_t> path;
                    accepted = common_sampler_sample_and_accept_tree(slot.smpl.get(), slot.ctx_tgt, spec_i_batch[0], slot.spec_tree, path, &slot.spec_entropy, false, guard_rows);
                    for (auto & i : path) {
                        i = spec_i_batch[i];
                    }
                    spec_i_batch = std::move(path);
                } else if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay) {
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q, false, guard_rows);
                } else {
                    const common_sampler_ids_only_scope ids_only; // only the tokens are read below
                    accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, false, guard_rows);
                }

                observe.reset();

                // A failed row invalidates the entire block, including an already matched prefix.
                const bool invalid = guard_rows ? accepted.empty()
                        : server_nonfinite_guard_enabled() && common_sampler_sampled_nonfinite(slot.smpl.get());
                if (invalid) {
                    slot_reset_nonfinite(slot, "draft verify");
                    return;
                }
                GGML_ASSERT(!accepted.empty());
                GGML_ASSERT(post_rows.empty() || post_rows.size() == accepted.size());

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        if (!ckpt_load(slot, ckpt)) {
                            slot_reset_restore(slot, "draft verify");
                            return;
                        }

                        if (!spec_rollback(slot, ckpt.pos_max + 1)) {
                            slot_reset_rollback(slot);
                            return;
                        }

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        if (server_spec_reject_rng_carry()) {
                            // the rejection test drew from the sampler's stream; the replay re-emits those decisions
                            // without drawing, so rewinding the stream would replay the same uniforms next draft
                            static int64_t n_carried = 0;
                            if (common_sampler_copy_keep_rng(smpl_save.get(), slot.smpl.get())) {
                                n_carried++;
                                if ((n_carried & (n_carried - 1)) == 0) {
                                    SLT_INF(slot, "LLAMA_SPEC_REJECT_RNG_CARRY: rejection stream carried across %lld checkpoint restores\n", (long long) n_carried);
                                }
                            }
                        } else {
                            common_sampler_copy(smpl_save.get(), slot.smpl.get());
                        }

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                // with the stop trim, the drafters are told what the cache keeps once the emitted tokens are known
                if (!server_spec_stop_trim()) {
                    common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);
                }

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            if (depth_load.on && !slot.spec_is_replay) {
                depth_load.accept((int32_t) n_draft, (int32_t) n_accepted);
            }
            slot.spec_is_replay = false;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            if (slot.spec_tree.empty()) {
                slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            } else {
                // rejected nodes share their positions with accepted ones, so they go by cell
                slot.mem.seq_keep_batch(slot.id, spec_i_batch);
                slot.spec_tree.clear();
            }
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            // with the stop trim, the rollback waits until the emitted tokens are known: a recurrent state rolls back
            // at most once per verify batch
            const bool stop_trim = server_spec_stop_trim();

            if (!stop_trim && !spec_rollback(slot, slot.prompt.tokens.pos_next())) {
                slot_reset_rollback(slot);
                return;
            }

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                if (!post_rows.empty()) {
                    result.prob  = post_rows[i].prob;
                    result.probs = std::move(post_rows[i].probs);
                } else if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;

                // The prompt already contains the entire accepted prefix. Count only the
                // positions through this output, just as a single-token decode would.
                static const bool spec_limit = [] {
                    const char * env = getenv("LLAMA_SERVER_SPEC_LIMIT");
                    return env == nullptr || std::strcmp(env, "0") != 0;
                }();
                const int32_t n_ahead = spec_limit ? (int32_t) (ids.size() - 1 - i) : 0;
                if (!process_token(result, slot, n_ahead)) {
                    // the reply is complete: a refused rollback only costs its cached prompt
                    const bool keep_cache = !stop_trim ||
                        spec_stop_trim(slot, n_draft, ids.size() - 1, ids.size() - 1 - i, llama_vocab_is_eog(vocab, ids[i]));

                    slot.print_timings();
                    send_final_response(slot);
                    if (!keep_cache) {
                        slot.prompt_clear();
                    }
                    slot.release();

                    return;
                }
            }

            if (stop_trim) {
                common_speculative_accept(spec.get(), slot.id, ids.size() - 1);
                if (!spec_rollback(slot, slot.prompt.tokens.pos_next())) {
                    slot_reset_rollback(slot);
                    return;
                }
            }

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });

        // the draft decode of this batch ran during the sampling above, collect its outputs
        common_speculative_sync(spec.get());
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    // ids[n_kept - n_drop] of the verify batch stopped the generation: like without a drafter, the cache ends before
    // that token, so a follow-up request continues from the cache instead of evaluating the history again
    // returns false if the memory refused the rollback, the cache of the slot must then be dropped
    bool spec_stop_trim(server_slot & slot, size_t n_draft, size_t n_kept, size_t n_drop, bool stop_eog) {
        bool restored = false;

        if (n_drop > 0) {
            const bool use_ckpt_tgt =
                ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

            if (!use_ckpt_tgt) {
                // within the rollback reach of this verify batch, as for a rejected draft
                slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_drop);
                n_kept -= n_drop;
            } else if (n_drop == 1 && stop_eog) {
                // only the end-of-generation token is cached after the text, and a chat template sends it back
                n_drop = 0;
            } else if (!slot.spec_ckpt.empty()) {
                // back to the state before the verify batch: the cache ends before the token sampled last
                const auto & ckpt = slot.spec_ckpt;

                if (ckpt_load(slot, ckpt)) {
                    if (!spec_rollback(slot, ckpt.pos_max + 1)) {
                        return false;
                    }
                    slot.prompt.tokens.keep_first(ckpt.n_tokens);
                } else {
                    // the reply is complete, only the next turn processes the prompt again
                    SLT_WRN(slot, "%s", "failed to restore the speculative checkpoint after the last token, the cached prompt is dropped\n");
                    slot.prompt_clear();
                }
                restored = true;
            } else {
                n_drop = 0;
            }

            if (n_drop > 0) {
                SLT_INF(slot, "stop inside an accepted draft: %zu cached draft token(s) after it dropped%s, n_tokens = %d\n",
                        n_drop, restored ? " with the speculative checkpoint" : "", slot.prompt.n_tokens());
            }
        }

        common_speculative_accept(spec.get(), slot.id, n_kept);

        return restored || spec_rollback(slot, slot.prompt.tokens.pos_next());
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing() && !slot.preempt_is_out()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            // [TAG_PREEMPT] Replayed tokens were already counted as prompt.
            if (slot.stats.is_set() && !slot.preempt_reprefill) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            // [TAG_PREEMPT] A re-prefill must not move the prompt/generation boundary, since n_gen carries across the park.
            if (t.is_prompt && slot.stats.is_set() && !slot.preempt_reprefill) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* n_ubatch                */ (int) llama_n_ubatch(impl->ctx_tgt),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
        /* preempt                 */ impl->preempt_props(),
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

// Plain OAI completions can carry a token sequence, a batch of token sequences,
// or a batch of strings even when a projector is loaded. Do not admit media objects.
static bool mtmd_completion_array(const json & prompt, const llama_vocab * vocab) {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_SERVER_MTMD_PROMPT_ARRAYS");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    if (!enabled || !prompt.is_array() || prompt.empty()) {
        return false;
    }

    if (prompt.front().is_string()) {
        return std::all_of(prompt.begin(), prompt.end(), [](const json & p) { return p.is_string(); });
    }
    // Check before conversion to llama_token so large JSON integers cannot wrap.
    const uint64_t n_vocab = llama_vocab_n_tokens(vocab);
    const auto tokens = [n_vocab](const json & p) {
        return p.is_array() && !p.empty() && std::all_of(p.begin(), p.end(), [n_vocab](const json & id) {
            return id.is_number_integer() && id.get<uint64_t>() < n_vocab;
        });
    };
    return tokens(prompt) || std::all_of(prompt.begin(), prompt.end(), tokens);
}

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (chat_session.has_template()) {
            // OAI compatible chat path, the session holds the rendered prompt split into template and user input parts
            inputs.push_back(tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, chat_session, files, params.chat_input_special, ctx_server.init_opt));
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_CMPL && ctx_server.mctx != nullptr && files.empty() &&
                   mtmd_completion_array(prompt, ctx_server.vocab)) {
            if (prompt.front().is_string()) {
                // Match scalar MTMD tokenization, including the media marker check.
                for (const auto & text : prompt) {
                    inputs.push_back(process_mtmd_prompt(ctx_server.mctx, text.get<std::string>(), files, ctx_server.init_opt));
                }
            } else {
                inputs = tokenize_input_prompts(ctx_server.vocab, nullptr, prompt, true, true, ctx_server.init_opt);
            }
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // OAI compatible path with MTMD and a raw prompt string. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            // the cross attention reads the output of one encode, a long audio gives one media chunk per segment
            // TODO: one task per media chunk, then join the transcripts
            if (ctx_server.is_enc_dec && inputs[i].n_media() > 1) {
                throw std::invalid_argument("this encoder-decoder model takes a single media chunk, the audio may be too long");
            }

            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        // [TAG_PREEMPT] Validate all prompts before queueing: a parked member's notice opens the stream before another could be rejected.
        {
            json error;

            if (ctx_server.tasks_prompt_rejected(tasks, error)) {
                res->error(error);
                return res;
            }
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                if (arr[0].contains("preempt")) {
                    int64_t n_parks      = 0;
                    int64_t n_recomputes = 0;
                    for (const auto & r : arr) {
                        if (r.contains("preempt")) {
                            n_parks      += json_value(r.at("preempt"), "parks",      (int64_t) 0);
                            n_recomputes += json_value(r.at("preempt"), "recomputes", (int64_t) 0);
                        }
                    }
                    arr[0]["preempt"] = json {
                        {"parks",      n_parks},
                        {"recomputes", n_recomputes},
                    };
                }
                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        // [TAG_PREEMPT] A slot can be parked before any token exists, so its notices are sent before the first result.
        std::string preempt_prefix;
        std::set<size_t> parked_idx;
        auto first_result = rd.next(req.should_stop);
        if (first_result != nullptr && dynamic_cast<server_task_result_preempt_notice*>(first_result.get()) != nullptr) {
            const auto * notice = static_cast<server_task_result_preempt_notice*>(first_result.get());
            preempt_prefix = preempt_notice_comment(*notice);
            if (notice->parked) {
                parked_idx.insert(notice->index);
            } else {
                parked_idx.erase(notice->index);
            }
            first_result.reset();
        } else {
            if (first_result == nullptr) {
                GGML_ASSERT(req.should_stop());
                return res; // connection is closed
            }

            if (first_result->is_error()) {
                res->error(first_result->to_json());
                return res;
            }

            GGML_ASSERT(
                dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
                dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
            );
        }

        json first_result_json = first_result ? first_result->to_json() : json(nullptr);
        if (first_result_json == nullptr) {
            res->data = preempt_prefix; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = preempt_prefix + format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = preempt_prefix + format_oai_resp_sse(first_result_json);
        } else {
            res->data = preempt_prefix + format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval, parked_idx](std::string & output) mutable -> bool {
            const bool parked = !parked_idx.empty();

            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                // [TAG_PREEMPT] A parked slot is silent, so ping at least every 2 s regardless of --sse-ping; a shorter requested interval is kept.
                const int64_t ping_cfg = sse_ping_interval > 0 ? (int64_t) sse_ping_interval * 1000 : -1;
                const int64_t ping_ms  = parked ? (ping_cfg > 0 ? std::min(ping_cfg, PREEMPT_KEEPALIVE_MS) : PREEMPT_KEEPALIVE_MS) : ping_cfg;
                auto result = rd.next([&timeout, &start_time, ping_ms, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (ping_ms > 0 && ggml_time_ms() - start_time > ping_ms) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = parked ? ": preempt-keepalive\n\n" : ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else if (const auto * notice = dynamic_cast<server_task_result_preempt_notice*>(result.get())) {
                    if (notice->parked) {
                        parked_idx.insert(notice->index);
                    } else {
                        parked_idx.erase(notice->index);
                    }
                    output = preempt_notice_comment(*notice);
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_json.is_null()) {
                        // [TAG_PREEMPT] Skip the pre-token empty signal once a notice opened the stream.
                        return true;
                    }
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "preempt",                     meta.preempt },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files,
            meta->chat_params.force_pure_content);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session,
            /* allow_media_marker_parts */ true);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const auto dparams = decision.parse_params(body);
        auto set_ends = decision.split_sets(questions, dparams);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || !set_ends.empty();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (!set_ends.empty()) {
                auto fill_sets = [&]() {
                    tasks.clear();
                    for (size_t i = 0; i < set_ends.size(); i++) {
                        const std::vector<server_decision_question> set(questions.begin() + (i == 0 ? 0 : set_ends[i - 1]), questions.begin() + set_ends[i]);
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                };
                fill_sets();
                // the sizes are only known once tokenized, use smaller sets if one does not fit in a ubatch
                const auto set_ends_fit = decision.split_sets(questions, dparams, server_decision_set_tokens(tasks), meta->n_ubatch);
                if (set_ends_fit != set_ends) {
                    set_ends = set_ends_fit;
                    fill_sets();
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                const size_t n_scores = decision.n_outputs(question);
                GGML_ASSERT(result != nullptr && i_score + n_scores <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + n_scores);
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += n_scores;
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty(), dparams);
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        task.slot_action.ckpt_gap = json_value(request_data, "checkpoint_gap", 0);
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // RANK pooling yields n_cls_out scores per sequence, not an n_embd_out embedding
    if (meta->pooling_type == LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("Pooling type 'rank' does not produce embeddings. Please use the /rerank endpoint instead", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // one output per group of token ranges, pooled with the pooling type of the server
    std::vector<int32_t> pool_span;
    std::vector<std::vector<int32_t>> pool_groups;
    if (body.contains("pool_groups")) {
        if (res_type != TASK_RESPONSE_TYPE_NONE) {
            res->error(format_error_response("\"pool_groups\" is only supported by the /embedding endpoint", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (meta->pooling_type != LLAMA_POOLING_TYPE_MEAN && meta->pooling_type != LLAMA_POOLING_TYPE_CLS && meta->pooling_type != LLAMA_POOLING_TYPE_LAST) {
            res->error(format_error_response("\"pool_groups\" needs the server to be started with --pooling mean, cls or last", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (tokenized_prompts.size() != 1 || tokenized_prompts[0].has_mtmd) {
            res->error(format_error_response("\"pool_groups\" needs exactly one text input", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const std::string unit = json_value(body, "pool_unit", std::string("token"));
        if (unit != "token" && unit != "byte") {
            res->error(format_error_response("\"pool_unit\" must be \"token\" or \"byte\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (unit == "byte" && !prompt.is_string()) {
            res->error(format_error_response("\"pool_unit\": \"byte\" needs the input to be a string", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        try {
            const llama_tokens tokens = tokenized_prompts[0].get_text_tokens();
            std::vector<size_t> byte_offsets;
            if (unit == "byte") {
                byte_offsets = tokens_byte_offsets(ctx_server.vocab, tokens, prompt.get<std::string>());
            }
            parse_pool_groups(body.at("pool_groups"), tokens.size(), unit == "byte" ? &byte_offsets : nullptr, LLAMA_MAX_POOL_SPANS, pool_span, pool_groups);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;
            task.pool.span   = pool_span;
            task.pool.groups = pool_groups;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session;
    oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);

    size_t n_tokens = tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, session, files, params.chat_input_special, ctx_server.init_opt, /* is_placeholder */ true).size();

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
