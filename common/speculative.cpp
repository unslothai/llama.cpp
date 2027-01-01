// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "speculative.h"

#include "common.h"
#include "dflash-prompt-tail.h"
#include "draft-chain-cut.h"
#include "draft-length.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <new>
#include <random>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k (0: no top-k filter).
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed,
        int32_t top_k = 10) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = top_k;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    if (top_k > 0) {
        sparams.samplers.insert(sparams.samplers.begin(), COMMON_SAMPLER_TYPE_TOP_K);
    }

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

// A sampler reset keeps the temperature installed by the previous request. Greedy
// drafts test p_min on the unscaled top ten, as they do on a fresh sequence.
static bool spec_restore_confidence(const std::vector<common_params_sampling> & cfg, llama_seq_id seq_id, float p_min) {
    if (p_min <= 0.0f || (size_t) seq_id >= cfg.size() || std::isnan(cfg[seq_id].temp) || cfg[seq_id].temp == 1.0f) {
        return false;
    }
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_SPEC_RESTORE_CONFIDENCE");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // the last draft of seq_id was cut to n tokens (common_speculative_cut)
    virtual void cut(llama_seq_id /*seq_id*/, int32_t /*n*/) {}

    // set while process() runs from common_speculative_process_async: outputs may be read in sync() instead
    bool defer_outputs = false;

    // set while process() runs from common_speculative_process_overlap (before llama_synchronize(ctx_tgt))
    bool defer_target_read = false;

    // true when process() can be queued before llama_synchronize(ctx_tgt) and completed by finish_target_read()
    virtual bool can_overlap_target() const { return false; }

    // true when process() is a no-op that reads neither target nor draft state
    virtual bool is_process_noop() const { return false; }

    // (optional) the position after the last token of the prompt being read, -1: not known
    virtual void set_prompt_end(llama_seq_id /*seq_id*/, llama_pos /*pos_end*/) {}

    // true when process() will read nothing of this batch from the target context
    virtual bool is_batch_unread(const common_batch & /*batch*/) const { return is_process_noop(); }

    // copy any pinned target readback queued during process() after llama_synchronize(ctx_tgt) completes
    virtual void finish_target_read() {}

    // (optional) finish the work process() left in flight
    virtual void sync() {}

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}
    virtual void clear_state(llama_seq_id /*seq_id*/) {}

    // in-call checkpoints (LLAMA_SERVER_CKPT_INCALL): process() takes a segment of the last target batch that starts at
    // target row tgt_row_off, so the segments of one target call are processed as the separate target calls were
    int32_t tgt_row_off = 0;
    virtual bool supports_segments() const { return is_process_noop(); }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                if (same_width && t.source) {
                    batch.add_embd(*t.source, t.source_row, n_embd, t.pos.data(), t.seq_id, output);
                    continue;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            } else if (spec_restore_confidence(smpls_cfg, seq_id, params.p_min)) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, 1.0f, /*seed*/ 0);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }

    void clear_state(llama_seq_id seq_id) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            pending_pos_last[seq_id] = -1;
        }
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    // when positive, use SWA Bounded Replay
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
    int32_t swa_bound = 0;

    // LLAMA_DFLASH_PROMPT_TAIL=1 (default 0: off): of a long prompt the drafter reads only the last tokens, those that a draft can
    // look back to (see dflash-prompt-tail.h). The server names the end of the prompt (common_speculative_set_prompt_end).
    // Only for a drafter with a sliding window in every layer
    int32_t n_swa_dft   = 0;
    int32_t prompt_keep = 0; // prompt tokens to read, 0: all
    std::vector<llama_pos> prompt_end;    // [n_seq] position after the last prompt token, -1: every token is read
    std::vector<int32_t>   prompt_n_read; // [n_seq] prompt tokens read / left out in this request
    std::vector<int32_t>   prompt_n_skip;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        n_swa_dft = llama_model_n_swa(model_dft);

        prompt_end   .assign(n_seq, -1);
        prompt_n_read.assign(n_seq,  0);
        prompt_n_skip.assign(n_seq,  0);
        if (const char * env = getenv("LLAMA_DFLASH_PROMPT_TAIL"); env != nullptr && atoi(env) != 0) {
            // the next request can restart at the checkpoints 4 and 4 + n_ubatch tokens before the end of the prompt
            const int32_t n_rollback = (int32_t) llama_n_rs_seq(ctx_tgt) + (int32_t) llama_n_ubatch(ctx_tgt) + 4;
            prompt_keep = common_dflash_prompt_keep(n_swa_dft, llama_model_n_layer(model_dft), llama_model_n_layer_swa(model_dft), n_rollback);
            if (prompt_keep > 0) {
                SPC_INF("the drafter reads the last %d tokens of a prompt (LLAMA_DFLASH_PROMPT_TAIL, window %d)\n", prompt_keep, n_swa_dft);
            } else {
                SPC_INF("%s", "LLAMA_DFLASH_PROMPT_TAIL: off, a layer of the drafter has no sliding window\n");
            }
        }

        {
            const bool is_swa_bounded = n_swa_dft > 1 && llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", nullptr, 0) >= 0;
            if (is_swa_bounded) {
                GGML_ASSERT(llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft));
                swa_bound = n_swa_dft - 1 + (int32_t) llama_n_rs_seq(ctx_tgt);
            }
        }

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the hidden state the draft was trained on: the layer input (default) or the attention input
        {
            char tap[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.target_feature_tap", tap, sizeof(tap)) >= 0 &&
                std::strcmp(tap, "layer_input") != 0) {
                if (std::strcmp(tap, "attn_input") != 0) {
                    throw std::runtime_error(std::string("DFlash: unknown target_feature_tap: ") + tap);
                }
                if (!llama_set_embeddings_layer_inp_attn(ctx_tgt, true)) {
                    throw std::runtime_error("DFlash: the draft reads the attention input, which this target does not expose");
                }
            } else if (tap[0] != '\0') {
                // a draft that declares nothing keeps the default of the target (see llama_context)
                llama_set_embeddings_layer_inp_attn(ctx_tgt, false);
            }
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // An M-RoPE image chunk pins all its rows to one position and advances the target position
    // by its grid span. process() skips those rows, so the 1-D draft KV cache is left with a hole
    // and the next draft decode would present a non-consecutive position (llama_batch aborts with
    // "Y = X + 1"). Fill the hole with zero feature rows, the same substitution draft-simple uses
    // for multimodal rows. Drafts right after an image attend over zeros and accept poorly, but
    // decoding no longer fails. The rows are placeholders, so store_context_features is not called.
    // No-op when the cache is already contiguous. LLAMA_DFLASH_NO_GAP_FILL=1 disables it.
    bool ensure_contiguous_to(llama_seq_id seq_id, llama_pos target_pos) {
        static const bool disabled = [] {
            const char * env = getenv("LLAMA_DFLASH_NO_GAP_FILL");
            return env != nullptr && atoi(env) != 0;
        }();
        if (disabled) {
            return true;
        }

        auto * ctx_dft = params.ctx_dft;

        const llama_pos p = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (p + 1 >= target_pos) {
            return true;
        }

        // the hole is what LLAMA_DFLASH_PROMPT_TAIL left out: start over at target_pos, zeros that far back are in no window
        if (prompt_keep > 0 && (p < 0 || target_pos - (p + 1) >= n_swa_dft)) {
            if (p >= 0) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
            }
            return true;
        }

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);
        const std::vector<float> z((size_t) n_embd_enc, 0.0f);

        LOG_DBG("%s: seq_id=%d zero-fill draft KV positions [%d, %d)\n", __func__, (int) seq_id, (int) (p + 1), (int) target_pos);

        for (llama_pos pos = p + 1; pos < target_pos; ) {
            batch_inject.clear();
            for (int32_t i = 0; i < n_ubatch && pos < target_pos; ++i, ++pos) {
                const llama_pos pos_arr[4] = { pos, pos, pos, 0 };
                batch_inject.add_embd({ z.data(), 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
            }
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
            if (rc != 0) {
                LOG_ERR("%s: draft KV zero-fill failed rc=%d (seq_id=%d, target_pos=%d)\n",
                        __func__, rc, (int) seq_id, (int) target_pos);
                return false;
            }
        }

        return true;
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

    // the last injected chunk whose context features are not stored yet (defer_outputs)
    // reading h_nextn waits for the draft decode, so it is put off until the next use of ctx_dft or sync()
    llama_seq_id pending_seq_id  = -1;
    int32_t      pending_n_chunk = 0;

    void store_pending_context_features() {
        if (pending_seq_id < 0) {
            return;
        }
        const llama_seq_id seq_id = pending_seq_id;
        pending_seq_id = -1;
        store_context_features(seq_id, pending_n_chunk);
    }

    // after the decode of batch_inject: store now, or leave it for later; batch_inject must not change until then
    void store_or_defer_context_features(llama_seq_id seq_id, int32_t n_chunk) {
        if (defer_outputs) {
            pending_seq_id  = seq_id;
            pending_n_chunk = n_chunk;
            return;
        }
        store_context_features(seq_id, n_chunk);
    }

    // the heads that read the context features of the token before the block keep them for the last rows positions of each sequence:
    // pos[seq_id*rows + p % rows] == p if the row of position p is there
    struct context_ring {
        size_t rows = 0;
        std::vector<llama_pos> * pos  = nullptr;
        std::vector<float>     * embd = nullptr;
    };
    virtual context_ring get_context_ring() { return {}; }

public:
    void sync() override {
        store_pending_context_features();
    }

    // the rows go with the cells: a sequence that gets the cells of another one (an answer of the same request, a chat from the prompt
    // cache) reads no token before its first draft, and has no row for it, or that of an older chat at the same position
    // data: the positions of all rows, then the rows
    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) override {
        const auto ring = get_context_ring();
        if (ring.rows == 0 || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }
        store_pending_context_features();
        const size_t n_pos  = ring.rows * sizeof(llama_pos);
        const size_t n_embd = ring.rows * (size_t) n_embd_dec * sizeof(float);
        data.resize(n_pos + n_embd);
        std::memcpy(data.data(),         ring.pos->data()  + (size_t) seq_id * ring.rows,                       n_pos);
        std::memcpy(data.data() + n_pos, ring.embd->data() + (size_t) seq_id * ring.rows * (size_t) n_embd_dec, n_embd);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        const auto ring = get_context_ring();
        if (ring.rows == 0 || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        clear_state(seq_id);
        const size_t n_pos  = ring.rows * sizeof(llama_pos);
        const size_t n_embd = ring.rows * (size_t) n_embd_dec * sizeof(float);
        if (data.size() != n_pos + n_embd) {
            return;
        }
        std::memcpy(ring.pos->data()  + (size_t) seq_id * ring.rows,                       data.data(),         n_pos);
        std::memcpy(ring.embd->data() + (size_t) seq_id * ring.rows * (size_t) n_embd_dec, data.data() + n_pos, n_embd);
    }

    void clear_state(llama_seq_id seq_id) override {
        const auto ring = get_context_ring();
        if (ring.rows == 0 || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        store_pending_context_features();
        std::fill_n(ring.pos->begin()  + (size_t) seq_id * ring.rows, ring.rows, -1);
        // LiliCorr reads the row without a look at its position
        std::fill_n(ring.embd->begin() + (size_t) seq_id * ring.rows * (size_t) n_embd_dec, ring.rows * (size_t) n_embd_dec, 0.0f);
    }

    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        if (prompt_end[seq_id] >= 0) {
            SPC_TRC("seq %d: read %d prompt tokens, left out %d (LLAMA_DFLASH_PROMPT_TAIL)\n", (int) seq_id, prompt_n_read[seq_id], prompt_n_skip[seq_id]);
        }
        prompt_end   [seq_id] = -1;
        prompt_n_read[seq_id] = 0;
        prompt_n_skip[seq_id] = 0;

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    void set_prompt_end(llama_seq_id seq_id, llama_pos pos_end) override {
        prompt_end[seq_id] = prompt_keep > 0 ? pos_end : -1;
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            int32_t start_offset = 0;
            if (swa_bound > 0) {
                const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < swa_bound) {
                    --start_offset;
                }
                if (start_offset > 0) {
                    const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                    const llama_pos p_last  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                    if (p_last >= 0 && p_first != p_last + 1) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
            }
            if (prompt_end[seq_id] >= 0) {
                const llama_pos p_keep = common_dflash_prompt_first(prompt_end[seq_id], prompt_keep);
                while (start_offset < n_rows && batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0] < p_keep) {
                    ++start_offset;
                }
                prompt_n_skip[seq_id] += start_offset;
                prompt_n_read[seq_id] += n_rows - start_offset;
                if (start_offset < n_rows) {
                    // rows were left out since the last one read: no draft looks back to those, start over
                    const llama_pos p_last = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                    if (p_last >= 0 && p_last + 1 < p_keep && p_last + 1 < batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0]) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
            }
            for (int32_t offset = start_offset; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                // batch_inject is rebuilt below and h_nextn overwritten by the decode
                store_pending_context_features();

                if (use_dev_features) {
                    // a preceding image chunk may have been skipped (pinned rows), leaving a hole in the
                    // draft KV cache: fill it so this chunk's positions stay consecutive
                    if (offset == 0 && !ensure_contiguous_to(seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0])) {
                        return false;
                    }

                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_or_defer_context_features(seq_id, n_chunk);
                    continue;
                }

                // a preceding image chunk may have been skipped (pinned rows), leaving a hole in the
                // draft KV cache: fill it so this chunk's positions stay consecutive
                if (offset == 0 && !ensure_contiguous_to(seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0])) {
                    return false;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_or_defer_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        store_pending_context_features();

        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            // if an image was the last prompt chunk, the draft KV cache has a hole up to pos0: fill it
            if (!ensure_contiguous_to(seq_id, dp.pos0)) {
                continue;
            }

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    // LLAMA_DSPARK_P_CUM: LLAMA_DFLASH2_P_CUM for the markov context head, see draft-chain-cut.h. The block is drafted whole,
    // the rule sets how many of its tokens the target checks
    common_draft_chain_cut chain_cut;
    int32_t                cut_many = 2; // LLAMA_DSPARK_P_CUM_MANY: tokens each while several sequences draft
    std::vector<uint64_t>  n_cut_len;    // drafts by length

    // LLAMA_DSPARK_GROW=N or N:K (default off): a block has N tokens and grows to n_max once K drafts in a row (default 2) were kept whole,
    // as in a copied text; the first draft with a refused token brings N back. The drafter pays for every place of its block, so a long
    // block is only drafted where long drafts are kept
    int32_t              grow_from = 0;
    int32_t              grow_need = 2;
    std::vector<int32_t> n_whole; // per sequence: drafts kept whole in a row
    std::vector<int32_t> n_sent;  // per sequence: tokens of the last draft
    std::vector<int32_t> n_asked; // per sequence: places of its block

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        // the markov context head returns its draft tokens in h_nextn, so its block logits are not sampled
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ !has_markov_context,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });

        if (const char * env = getenv("LLAMA_DSPARK_GROW")) {
            const char * sep = strchr(env, ':');
            grow_from = has_markov_context && atoi(env) > 0 && atoi(env) < this->params.n_max ? atoi(env) : 0;
            grow_need = sep != nullptr ? std::max(1, atoi(sep + 1)) : 2;
            if (grow_from > 0) {
                LOG_WRN("%s: LLAMA_DSPARK_GROW=%s: blocks of %d tokens, %d after %d drafts kept whole\n", __func__, env, grow_from, this->params.n_max, grow_need);
            }
        }
        n_whole.assign(n_seq, 0);
        n_sent .assign(n_seq, 0);
        n_asked.assign(n_seq, 0);

        const char * env_cut = getenv("LLAMA_DSPARK_P_CUM");
        if (chain_cut.parse(env_cut) && !has_markov_context) {
            chain_cut = {}; // the other heads bring a confidence, see p_min
        }
        if (chain_cut.on()) {
            if (const char * env = getenv("LLAMA_DSPARK_P_CUM_MANY")) {
                cut_many = std::max(1, atoi(env));
            }
            n_cut_len.assign((size_t) this->params.n_max + 1, 0);
            LOG_WRN("%s: LLAMA_DSPARK_P_CUM=%s: the drafter's chance ends a draft of at most %d tokens (%d each while several sequences draft)\n",
                    __func__, env_cut, this->params.n_max, std::min(cut_many, this->params.n_max));
        }
    }

    ~common_speculative_impl_draft_dspark() override {
        std::string by_len;
        uint64_t n = 0;
        for (size_t i = 0; i < n_cut_len.size(); ++i) {
            by_len += " " + std::to_string(i) + ":" + std::to_string(n_cut_len[i]);
            n += n_cut_len[i];
        }
        if (n > 0) {
            LOG_WRN("LLAMA_DSPARK_P_CUM: %" PRIu64 " drafts of one sequence by length:%s\n", n, by_len.c_str());
        }
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    context_ring get_context_ring() override {
        return has_markov_context ? context_ring{ ctx_rows, &ctx_pos, &ctx_embd } : context_ring{};
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            n_whole[seq_id] = 0;
            n_sent [seq_id] = 0;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (grow_from > 0 && seq_id >= 0 && seq_id < (llama_seq_id) n_seq && n_sent[seq_id] > 0) {
            // a draft that the rule of LLAMA_DSPARK_P_CUM ended early says nothing about longer ones
            if (is_other || n_accepted < n_sent[seq_id]) {
                n_whole[seq_id] = 0;
            } else if (n_sent[seq_id] >= std::min(grow_from, n_asked[seq_id])) {
                n_whole[seq_id]++;
            }
            n_sent[seq_id] = 0;
        }

        common_speculative_impl_draft_dflash::accept(seq_id, n_accepted, is_other);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        store_pending_context_features();

        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        // the graph takes blocks of one size: they are long only when every drafting sequence has earned it
        int32_t n_draft_all = params.n_max;
        for (llama_seq_id seq_id = 0; grow_from > 0 && seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (dparams[seq_id].drafting && n_whole[seq_id] < grow_need) {
                n_draft_all = grow_from;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f && std::isfinite(dp.temp);
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            // if an image was the last prompt chunk, the draft KV cache has a hole up to pos0: fill it
            if (!ensure_contiguous_to(seq_id, dp.pos0)) {
                continue;
            }

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = n_draft_all;
            n_asked[seq_id] = n_draft;
            n_sent [seq_id] = 0;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, !has_markov_context);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        const bool many = std::count_if(i_block_beg.begin(), i_block_beg.end(), [](int32_t i) { return i >= 0; }) > 1;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            int32_t       n_block_tokens = n_block[seq_id];

            common_draft_chain_cut cut;
            if (chain_cut.on()) {
                if (many) {
                    n_block_tokens = std::min(n_block_tokens, cut_many + (sample_from_anchor ? 0 : 1));
                } else if (!(sampled[seq_id] && params.n_min > 1)) {
                    // a drawn draft below the minimum length is dropped whole: if the rule ended it there, that would depend on its tokens
                    cut = chain_cut;
                }
            }

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    // the candidates are sorted, the first one has the highest probability
                    if (n_cand < 1 || !cut.next(i - i_draft_beg, row[2 + n_cand])) {
                        break;
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);

                    if (cut.on()) {
                        const auto it = std::find_if(q.begin(), q.end(), [&](const llama_token_data & c) { return c.id == result.back(); });
                        cut.took(it != q.end() ? it->p : 0.0f);
                    }
                }
                if (cut.on() && result.size() < n_cut_len.size()) {
                    n_cut_len[result.size()]++;
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                n_sent[seq_id] = (int32_t) result.size();
                continue;
            } else if (has_markov_context) {
                // greedy drafts: the tokens the graph drew (argmax), read from h_nextn
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec; // [token, chance with LLAMA_DSPARK_P_CUM]
                    if (!cut.next(i - i_draft_beg, cut.on() ? row[1] : 1.0f)) {
                        break;
                    }
                    result.push_back((llama_token) row[0]);
                    cut.took(cut.on() ? row[1] : 1.0f);
                }
                if (cut.on() && result.size() < n_cut_len.size()) {
                    n_cut_len[result.size()]++;
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                n_sent[seq_id] = (int32_t) result.size();
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

// DFlash2 restricted draft head (LLAMA_DFLASH2_HEAD_VIEW=1): per sequence, switch the drafter back to the full
// head when the prompt (>= 16 tokens, >= 1/4 outside the subset) or the generated text (>= 16 tokens, >= 1/8 outside)
// leaves the subset. Inert when the view is off: llama_model_dflash2_head_n_outside() then returns -1.
struct common_dflash2_head_fallback {
    std::vector<uint8_t>   full;
    std::vector<int32_t>   gen_total;
    std::vector<int32_t>   gen_outside;
    std::vector<llama_pos> last_pos;

    void ensure(uint32_t n_seq) {
        if (full.size() < n_seq) {
            full.resize(n_seq, 0);
            gen_total.resize(n_seq, 0);
            gen_outside.resize(n_seq, 0);
            last_pos.resize(n_seq, -1);
        }
    }

    void begin(const llama_model * model, uint32_t n_seq, llama_seq_id seq_id, const llama_tokens & prompt) {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        ensure(n_seq);
        full[seq_id]        = 0;
        gen_total[seq_id]   = 0;
        gen_outside[seq_id] = 0;
        last_pos[seq_id]    = -1;
        if (prompt.size() >= 16) {
            const int32_t n_out = llama_model_dflash2_head_n_outside(model, prompt.data(), (int32_t) prompt.size());
            if (n_out >= 0 && n_out * 4 >= (int32_t) prompt.size()) {
                full[seq_id] = 1;
            }
        }
    }

    // counts each new anchor token once; true when any drafting sequence needs the full head
    bool update(const llama_model * model, uint32_t n_seq, const common_speculative_draft_params_vec & dparams) {
        ensure(n_seq);
        bool any_full = false;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            if (!full[seq_id] && dp.pos0 != last_pos[seq_id] && dp.id_last != LLAMA_TOKEN_NULL) {
                last_pos[seq_id] = dp.pos0;
                const int32_t n_out = llama_model_dflash2_head_n_outside(model, &dp.id_last, 1);
                if (n_out >= 0) {
                    ++gen_total[seq_id];
                    gen_outside[seq_id] += n_out;
                    if (gen_total[seq_id] >= 16 && gen_outside[seq_id] * 8 >= gen_total[seq_id]) {
                        full[seq_id] = 1;
                    }
                }
            }
            any_full = any_full || full[seq_id];
        }
        return any_full;
    }
};

struct common_speculative_impl_inkling2_dspark final : public common_speculative_impl_draft_dflash {
    // fused Inkling2 DSpark drafter (dspark_hidden_out): keeps the committed anchor's context features, since
    // verification can reject the end of a block
    size_t context_rows = 0;
    std::vector<float> context_embd;
    std::vector<llama_pos> context_pos;

    std::vector<common_params_sampling> sampler_cfg;
    std::vector<std::mt19937> rng;
    std::vector<int64_t> seeds;

    common_speculative_impl_inkling2_dspark(const common_params_speculative & config, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(config, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK), rng(n_seq), seeds(n_seq, -1) {
        const auto * model = llama_get_model(params.ctx_dft);
        char buf[32];
        if (llama_model_meta_val_str(model, "dflash.sample_from_anchor", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "false") != 0 || causal_attn || n_embd_tgt != n_embd_dec ||
                target_layer_ids[target_layer_ids_n - 1] != llama_model_n_layer(llama_get_model(params.ctx_tgt))) {
            throw std::runtime_error("invalid Inkling2 DSpark target or attention configuration");
        }
        if (params.p_min > 0) {
            throw std::runtime_error("Inkling2 DSpark has no confidence head: please set --spec-draft-p-min 0");
        }
        if (llama_n_ubatch(params.ctx_dft) < (uint32_t) block_size || llama_n_batch(params.ctx_dft) < (uint32_t) block_size) {
            throw std::runtime_error("Inkling2 DSpark requires a draft batch and ubatch of at least one block");
        }
        context_rows = (size_t) block_size + 1;
        context_embd.resize((size_t) n_seq * context_rows * (size_t) n_embd_dec);
        context_pos.assign((size_t) n_seq * context_rows, -1);
        init({ block_size - 1, false, true, false });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (!projected) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * context_rows + (size_t) pos % context_rows;
            std::memcpy(context_embd.data() + slot * (size_t) n_embd_dec,
                    projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            context_pos[slot] = pos;
        }
    }

    context_ring get_context_ring() override {
        return { context_rows, &context_pos, &context_embd };
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
        if ((size_t) seq_id < seeds.size()) {
            seeds[seq_id] = -1;
        }
        if ((size_t) seq_id < sampler_cfg.size()) {
            sampler_cfg[seq_id].temp = NAN;
        }
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        store_pending_context_features();

        auto * ctx = params.ctx_dft;
        const size_t width = n_embd_dec;
        struct block_data {
            llama_seq_id seq_id;
            int32_t count;
            std::vector<float> hidden;
            std::vector<float> input; // state, hidden row, committed context
        };
        std::vector<block_data> blocks;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || dp.pos0 < 1) {
                continue;
            }
            if ((uint64_t) dp.pos0 + block_size > llama_n_ctx_seq(ctx)) {
                continue;
            }
            const size_t slot = (size_t) seq_id*context_rows + (dp.pos0 - 1) % context_rows;
            if (context_pos[slot] != dp.pos0 - 1) {
                continue;
            }
            const int32_t count = dp.n_max >= 0 ? std::min(params.n_max, dp.n_max) : params.n_max;
            if (count < params.n_min || count == 0) {
                continue;
            }
            const bool sample = params.probabilistic && dp.result_q && dp.temp > 0;
            const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
            const bool backend = params.backend_sampling && n_vocab > 1 && n_vocab <= (1 << 23) && (size_t) count < 2*width;
            std::mt19937 next_rng;
            std::vector<float> input;
            if (backend) {
                input.resize(3*width);
                std::copy_n(context_embd.data() + slot*width, width, input.data());
                if (sample) {
                    if (seeds[seq_id] != dp.seed) {
                        rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
                        seeds[seq_id] = dp.seed;
                    }
                    next_rng = rng[seq_id];
                    input[width] = std::max(dp.temp, std::numeric_limits<float>::min());
                    for (int i = 0; i < count; ++i) {
                        input[width + 1 + i] = float(next_rng() >> 8);
                    }
                }
            }
            batch.clear();
            for (int i = 0; i < block_size; ++i) {
                int row = batch.add(i == 0 ? dp.id_last : mask_token_id, dp.pos0 + i, seq_id, backend && i > 0 && i <= count);
                if (backend) {
                    batch.set_embd_state(row, { input.data(), 1, input.size() });
                }
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_WRN("%s: draft block decode failed for sequence %d\n", __func__, seq_id);
                continue;
            }
            if (backend) {
                bool valid = true;
                for (int i = 1; valid && i <= count; ++i) {
                    const auto id = llama_get_sampled_token_ith(ctx, i);
                    valid = id >= 0 && id < n_vocab;
                    dp.result->push_back(id);
                    if (sample && valid) {
                        const float * probs = llama_get_sampled_probs_ith(ctx, i);
                        if (!probs) {
                            valid = false;
                            break;
                        }
                        auto & row = dp.result_q->emplace_back(n_vocab);
                        double sum = 0;
                        for (int j = 0; j < n_vocab; ++j) {
                            row[j] = { j, 0.0f, probs[j] };
                            valid &= probs[j] >= 0;
                            sum += probs[j];
                        }
                        valid &= sum == 1 && probs[id] > 0;
                    }
                }
                if (!valid) {
                    LOG_WRN("%s: invalid Inkling2 proposal block for sequence %d\n", __func__, seq_id);
                    dp.result->clear();
                    if (dp.result_q) {
                        dp.result_q->clear();
                    }
                } else if (sample) {
                    rng[seq_id] = next_rng;
                }
                continue;
            }
            const float * rows = llama_get_embeddings_nextn(ctx);
            blocks.push_back({ seq_id, count, {}, {} });
            auto & block = blocks.back();
            block.hidden.assign(rows + width, rows + (count + 1)*width);
            block.input.resize(3*width);
            std::copy_n(context_embd.data() + slot*width, width, block.input.data() + 2*width);
            spec_retune(smpls, sampler_cfg, llama_get_model(ctx), seq_id, sample ? dp.temp : 0.0f, dp.seed, 0);
        }

        for (int step = 0; step < params.n_max; ++step) {
            batch.clear();
            std::vector<block_data *> active;
            for (auto & block : blocks) {
                if (step >= block.count) {
                    continue;
                }
                auto & dp = dparams[block.seq_id];
                const llama_token prev = step ? dp.result->back() : dp.id_last;
                const int row = batch.add(prev, dp.pos0 + block_size, block.seq_id, true);
                std::copy_n(block.hidden.data() + step*width, width, block.input.data() + width);
                batch.set_embd_state(row, { block.input.data(), 1, block.input.size() });
                active.push_back(&block);
            }
            if (active.empty()) {
                break;
            }
            const int32_t capacity = std::min(llama_n_batch(ctx), llama_n_ubatch(ctx));
            for (int32_t off = 0; off < batch.size(); off += capacity) {
                const int32_t count = std::min(capacity, batch.size() - off);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get_sub_batch(off, count)) != 0) {
                    LOG_WRN("%s: draft head encode failed\n", __func__);
                    for (int32_t i = 0; i < count; ++i) {
                        active[off + i]->count = step;
                    }
                    continue;
                }
                const float * states = llama_get_embeddings_nextn(ctx);
                for (int32_t i = 0; i < count; ++i) {
                    auto & block = *active[off + i];
                    auto & dp = dparams[block.seq_id];
                    auto * sampler = smpls[block.seq_id].get();
                    const llama_token id = common_sampler_sample(sampler, ctx, i, true);
                    dp.result->push_back(id);
                    if (params.probabilistic && dp.result_q && dp.temp > 0) {
                        const auto * q = common_sampler_get_candidates(sampler, false);
                        dp.result_q->emplace_back(q->data, q->data + q->size);
                    }
                    common_sampler_accept(sampler, id, true);
                    std::copy_n(states + i*width, width, block.input.data());
                }
            }
        }
        for (const auto & block : blocks) {
            auto & dp = dparams[block.seq_id];
            if ((int) dp.result->size() < params.n_min) {
                dp.result->clear();
                if (dp.result_q) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    common_dflash2_head_fallback head_fallback;
    std::vector<int64_t>      dflash2_seed;

    std::vector<common_draft_tree_builder> tree_builders; // LLAMA_SPEC_TREE_N: one per sequence
    common_draft_tree_builder::options     tree_opt = common_draft_tree_builder::options::from_env();

    common_draft_length length; // --spec-draft-adaptive

    // LLAMA_DFLASH2_SEND_MAX=N: draft the whole trained block, hand the target at most N of its tokens (0: all).
    // The first tokens of a longer block are better, and a short verify batch keeps the kernels of a 4-row batch.
    int32_t send_max = 0;

    common_draft_chain_cut chain_cut;     // LLAMA_DFLASH2_P_CUM: the drafter's own chance ends a draft
    int32_t                cut_many = 3;  // LLAMA_DFLASH2_P_CUM_MANY
    std::vector<uint64_t>  n_cut_len;     // drafts by length

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);
        tree_builders.resize(tree_opt.n_nodes > 0 ? n_seq : 0);
        GGML_ASSERT(tree_builders.empty() || selector_top_k <= common_draft_tree_builder::K_MAX);
        if (!tree_builders.empty()) {
            LOG_INF("%s: draft trees of up to %d nodes, depth %d\n", __func__, tree_opt.n_nodes, std::min(block_size - 1, common_draft_tree_depth()));
        }

        if (const char * env = getenv("LLAMA_DFLASH2_SEND_MAX")) {
            send_max = std::max(0, atoi(env));
            LOG_WRN("%s: LLAMA_DFLASH2_SEND_MAX=%d: blocks of %d tokens, at most %d go to the target\n", __func__,
                    send_max, this->params.n_max, send_max > 0 ? std::min(send_max, this->params.n_max) : this->params.n_max);
        }

        const char * env_cut = getenv("LLAMA_DFLASH2_P_CUM");
        chain_cut.parse(env_cut);
        if (const char * env = getenv("LLAMA_DFLASH2_P_CUM_MANY")) {
            cut_many = std::max(1, atoi(env));
        }
        if (chain_cut.on()) {
            n_cut_len.assign((size_t) this->params.n_max + 1, 0);
            LOG_WRN("%s: LLAMA_DFLASH2_P_CUM=%s: the drafter's chance ends a draft of at most %d tokens (%d each while several sequences draft)\n",
                    __func__, env_cut, this->params.n_max, std::min(cut_many, this->params.n_max));
        }

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });

        // after init(), which limits n_max to the block. The drafter's own chance goes first: one rule sets the length
        length.init(this->params.adaptive && !chain_cut.on(),
                { "LLAMA_DFLASH2_ADAPT", "LLAMA_DFLASH2_ADAPT_COST", "LLAMA_DFLASH2_ADAPT_DWELL", "LLAMA_DFLASH2_ADAPT_START", "LLAMA_DFLASH2_ADAPT_LENGTHS" },
                n_seq, this->params.n_min, this->params.n_max, /*n_first*/ this->params.n_max);
        if (this->params.adaptive) {
            LOG_INF("%s: adaptive draft length %s (%s)\n", __func__,
                    length.on ? "on" : chain_cut.on() ? "off (LLAMA_DFLASH2_P_CUM sets the length)" : "off (LLAMA_DFLASH2_ADAPT=0 or n_max <= 2)", length.describe().c_str());
        }
    }

    ~common_speculative_impl_draft_dflash2() override {
        std::string by_len;
        uint64_t n = 0;
        for (size_t i = 0; i < n_cut_len.size(); ++i) {
            by_len += " " + std::to_string(i) + ":" + std::to_string(n_cut_len[i]);
            n += n_cut_len[i];
        }
        if (n > 0) {
            LOG_WRN("LLAMA_DFLASH2_P_CUM: %" PRIu64 " drafts of one sequence by length:%s\n", n, by_len.c_str());
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
            length.reset(seq_id);
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
        head_fallback.begin(llama_get_model(params.ctx_dft), n_seq, seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        store_pending_context_features();

        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        // a tree reads the lattice up to its own depth, whatever --spec-draft-n-max says
        const auto n_draft_of = [&](llama_seq_id seq_id) {
            if (dparams[seq_id].result_tree) {
                return std::min({ block_size - 1, common_draft_tree_depth(), (int32_t) llama_n_ubatch(ctx_dft) - 1 });
            }
            return length.on ? length.get(seq_id) : params.n_max;
        };

        // the graph splits the batch into equal blocks, one per sequence: all of them get the block of the longest draft of this round,
        // and each sequence hands its own number of tokens to the target
        int32_t n_rows = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (dparams[seq_id].drafting) {
                n_rows = std::max(n_rows, n_draft_of(seq_id) + 1);
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            // if an image was the last prompt chunk, the draft KV cache has a hole up to pos0: fill it
            if (!ensure_contiguous_to(seq_id, dp.pos0)) {
                continue;
            }

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = n_draft_of(seq_id);
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_rows; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
            LOG_DBG("%s: seq %d drafts %d of %d tokens\n", __func__, seq_id, n_draft, n_rows - 1);
        }

        if (batch.size() == 0) {
            return;
        }
        llama_set_dflash2_head_full(ctx_dft, head_fallback.update(llama_get_model(ctx_dft), n_seq, dparams));

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        const bool many = std::count_if(i_block_beg.begin(), i_block_beg.end(), [](int32_t i) { return i >= 0; }) > 1;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = (params.probabilistic || dp.result_tree) && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            if (dp.result_tree) {
                draft_tree(dp, lattice + (size_t) (beg + 1) * n_embd_dec, n_block_tokens - 1, seq_id);
                length.drafted(seq_id, 0); // the length rule only learns from linear drafts
                continue;
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            common_draft_chain_cut cut;
            int32_t n_send = send_max;
            if (chain_cut.on()) {
                if (many) {
                    n_send = send_max > 0 ? std::min(send_max, cut_many) : cut_many;
                } else if (!(sample && params.n_min > 1)) {
                    // a drawn draft below the minimum length is dropped whole: if the rule ended it there, that would depend on its tokens
                    cut = chain_cut;
                }
            }

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || sample || cut.on()) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    if (1.0f / sum < params.p_min || !cut.next(i - 1, 1.0f / sum)) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                if (cut.on()) {
                    cut.took(probs[predecessor]);
                }
                result.push_back((llama_token) row[predecessor]);
                if (n_send > 0 && (int32_t) result.size() >= n_send) {
                    break;
                }
            }

            if (cut.on() && result.size() < n_cut_len.size()) {
                n_cut_len[result.size()]++;
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
            length.drafted(seq_id, (int32_t) result.size());
        }
    }

    // Based on glimmer-turbo (MIT License, Copyright (c) 2026 The glimmer-turbo authors), see licenses/LICENSE-glimmer-turbo.
    void draft_tree(common_speculative_draft_params & dp, const float * lattice, int32_t n_rows, llama_seq_id seq_id) {
        auto opt = tree_opt;
        opt.depth_max = dp.n_max;
        opt.draw      = dp.result_q != nullptr; // greedy targets are only matched
        opt.temp      = opt.draw ? dp.temp : 1.0f;
        opt.entropy   = dp.entropy;

        auto & rng     = dflash2_rng[seq_id];
        auto & builder = tree_builders[seq_id];

        builder.set_history(*dp.prompt, dp.id_last);

        *dp.result_tree = builder.build({ lattice, (size_t) n_embd_dec, n_rows, selector_top_k }, opt,
            [&](const auto &, int32_t, const llama_token *, const float * q, int32_t n) {
                double  u   = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                int32_t res = -1;
                for (int32_t k = 0; k < n; ++k) {
                    if (q[k] > 0.0f) {
                        res = k;
                        u  -= q[k];
                        if (u < 0.0) {
                            break;
                        }
                    }
                }
                return res;
            });

        for (size_t i = 1; i < dp.result_tree->nodes.size(); ++i) {
            dp.result->push_back(dp.result_tree->nodes[i].id);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (length.accepted(seq_id, n_accepted)) {
            LOG_DBG("%s: seq %d drafts %d tokens from now on\n", __func__, seq_id, length.get(seq_id));
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

    context_ring get_context_ring() override {
        return { lilicorr_rows, &lilicorr_pos, &lilicorr_embd };
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        store_pending_context_features();

        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            // if an image was the last prompt chunk, the draft KV cache has a hole up to pos0: fill it
            if (!ensure_contiguous_to(seq_id, dp.pos0)) {
                continue;
            }

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // a request with at least 1/8 of its tokens outside the restricted draft head's subset (Chinese, Japanese, Korean,
    // Cyrillic, ...) drafts with the full head until it ends: the subset head drafts those scripts worse. Checked on the
    // prompt in begin(), so the first draft already uses it, then on the generated tokens (an English prompt asking for
    // another language) once 16 are in. Latched, so the draft graph is rebuilt at most once per request.
    // LLAMA_MTP_DRAFT_FALLBACK=0: always the restricted head
    bool    draft_head_fallback = true;
    std::vector<uint8_t> draft_full;   // [n_seq] latched for the current request
    std::vector<size_t>  gen_beg;      // [n_seq] prompt size at begin()
    std::vector<size_t>  gen_seen;     // [n_seq] tokens of the request already counted
    std::vector<int32_t> gen_out;      // [n_seq] generated tokens outside the subset

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    common_draft_length length; // --spec-draft-adaptive

    // LLAMA_MTP_P_CUM: LLAMA_DFLASH2_P_CUM for MTP, see draft-chain-cut.h. MTP decodes once per drafted token, so a draft also ends
    // before the decode whose token the rule would refuse in any case.
    // While several sequences draft each has the length of the first group: their drafts share the rows of one verify batch.
    common_draft_chain_cut chain_cut;
    int32_t                cut_many = 3;
    std::vector<uint64_t>  n_cut_len; // drafts by length

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows    = false;
    int32_t n_batch_tgt = 0;

    // LLAMA_MTP_PROMPT_TAIL=N (default 0: off): of a long prompt the head reads only the first LLAMA_MTP_KV_WINDOW_FIRST (256)
    // positions and the last N. The tokens between them cost prompt time and hardly change the drafts. The server names the end of
    // the prompt (common_speculative_set_prompt_end); the target decodes of the tokens left out make no rows for the head.
    // Only with M-RoPE, whose positions may jump, and only for one head with its own K/V cache
    int32_t prompt_tail  = 0;
    int32_t prompt_first = 256;
    bool    prompt_tail_logged = false;
    std::vector<llama_pos> prompt_end; // [n_seq] position after the last prompt token, -1: every token is read

    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows

    // a verify batch of at most this many rows is read from the device in one go, see process()
    static constexpr int32_t MTP_VERIFY_ROWS_READ_ALL = 16;

    // LLAMA_MTP_ASYNC_HROWS=0 restores the per-row device reads, as in llama_context::h_nextn_dev_alloc()
    static bool mtp_async_hrows_enabled() {
        static const bool enabled = [] {
            const char * env = getenv("LLAMA_MTP_ASYNC_HROWS");
            return env == nullptr || atoi(env) != 0;
        }();
        return enabled;
    }

    // LLAMA_MTP_OVERLAP_TARGET=1 queues catch-up and pinned verify_h D2H before llama_synchronize(ctx_tgt)
    static bool mtp_overlap_target_enabled() {
        static const bool enabled = [] {
            const char * env = getenv("LLAMA_MTP_OVERLAP_TARGET");
            return env != nullptr && strcmp(env, "1") == 0;
        }();
        return enabled;
    }

    struct deferred_h_read {
        llama_seq_id  seq_id;
        const float * src;
        int32_t       n_rows;
        bool          all_rows;
    };
    std::vector<deferred_h_read> pending_reads;
    bool overlap_stage_dirty = false;
    bool overlap_logged      = false;

    bool can_overlap_target() const override {
        return mtp_overlap_target_enabled() && dev_rows && llama_has_embeddings_nextn_async_read(params.ctx_tgt);
    }

    // the catch-up reads the target rows of its own segment (tgt_row_off); a shared KV is written by the target call itself
    bool supports_segments() const override {
        return !is_mem_shared;
    }

    void finish_target_read() override {
        if (!pending_reads.empty()) {
            const size_t row_bytes = (size_t) n_embd * sizeof(float);
            for (const auto & r : pending_reads) {
                if (r.all_rows) {
                    std::memcpy(verify_h[r.seq_id].data(), r.src, (size_t) r.n_rows * row_bytes);
                    std::memcpy(pending_h[r.seq_id].data(),
                            verify_h[r.seq_id].data() + (size_t) (r.n_rows - 1) * n_embd, row_bytes);
                } else {
                    std::memcpy(pending_h[r.seq_id].data(), r.src, row_bytes);
                }
            }
            pending_reads.clear();
        }
        if (overlap_stage_dirty) {
            llama_reset_embeddings_nextn_stage(params.ctx_tgt);
            overlap_stage_dirty = false;
        }
    }

    void sync() override {
        if (!pending_reads.empty() || overlap_stage_dirty) {
            llama_synchronize(params.ctx_tgt);
            finish_target_read();
        }
    }

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_nextn(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_nextn(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;

        if (const char * env = getenv("LLAMA_MTP_DRAFT_FALLBACK")) {
            draft_head_fallback = atoi(env) != 0;
        }
        draft_full.assign(n_seq, 0);
        gen_beg.assign(n_seq, 0);
        gen_seen.assign(n_seq, 0);
        gen_out.assign(n_seq, 0);
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        const char * env_cut = getenv("LLAMA_MTP_P_CUM");
        if (chain_cut.parse(env_cut)) {
            n_cut_len.assign((size_t) this->params.n_max + 1, 0);
            cut_many = std::min({ this->params.n_max, chain_cut.every ? 3 : chain_cut.groups.front().end, 3 });
            LOG_WRN("%s: LLAMA_MTP_P_CUM=%s: the drafter's chance ends a draft of at most %d tokens (%d each while several sequences draft)\n",
                    __func__, env_cut, this->params.n_max, cut_many);
        }

        // MTP decodes once for each drafted token, so a request starts short. The drafter's own chance goes first: one rule sets the length
        length.init(this->params.adaptive && !chain_cut.on(),
                { "LLAMA_MTP_ADAPT", "LLAMA_MTP_ADAPT_COST", "LLAMA_MTP_ADAPT_DWELL", "LLAMA_MTP_ADAPT_START", "LLAMA_MTP_ADAPT_LENGTHS" },
                n_seq, this->params.n_min, this->params.n_max, /*n_first*/ 2);
        if (this->params.adaptive) {
            LOG_INF("%s: adaptive draft length %s (%s)\n", __func__,
                    length.on ? "on" : chain_cut.on() ? "off (LLAMA_MTP_P_CUM sets the length)" : "off (LLAMA_MTP_ADAPT=0 or n_max <= 2)", length.describe().c_str());
        }

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        prompt_end.assign(n_seq, -1);
        if (const char * env = getenv("LLAMA_MTP_PROMPT_TAIL")) {
            const auto rope = llama_model_rope_type(llama_get_model(ctx_dft));
            if (!is_mem_shared && !chain_heads && (rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE)) {
                prompt_tail = std::max(0, atoi(env));
            }
            if (const char * first = getenv("LLAMA_MTP_KV_WINDOW_FIRST")) {
                prompt_first = std::max(0, atoi(first));
            }
        }

        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        if (const char * env = getenv("LLAMA_MTP_CHAIN")) {
            dev_chain = atoi(env) != 0 && !is_mem_shared && !chain_heads;
        }
        dev_chain_seq.resize(n_seq);
        SPC_TRC("- target h rows on the device: %s\n", dev_rows ? "yes" : "no");
    }

    // LLAMA_MTP_CHAIN=1: a chat that drafts alone gets all drafts of a step from one graph, see llama_mtp_chain_begin(). The rules for the
    // length of a draft are those of the other path. Several chats at a time draft as they do without the switch
    bool dev_chain = false;
    struct dev_chain_state {
        bool    seeded = false;
        std::mt19937 rng;
    };
    std::vector<dev_chain_state> dev_chain_seq;
    int64_t n_dev_chain[2] = { 0, 0 }; // steps, drafted tokens
    std::vector<float>       dev_noise, dev_logits;
    std::vector<llama_token> dev_ids, dev_cand;

    int32_t dev_chain_len(llama_seq_id seq_id, const common_speculative_draft_params & dp) const {
        int32_t n = std::min(length.on ? length.get(seq_id) : params.n_max, llama_mtp_chain_n_max());
        if (dp.n_max_model > 0) {
            n = std::min(n, dp.n_max_model);
        }
        return n;
    }

    // the drafts of the one sequence that drafts. false: this step has to take the path with one decode for each draft
    bool draft_dev_chain(llama_seq_id seq_id, common_speculative_draft_params & dp, common_draft_chain_cut & cut) {
        auto & st = dev_chain_seq[seq_id];
        const int32_t n      = dev_chain_len(seq_id, dp);
        const int32_t n_cand = llama_mtp_chain_n_cand();
        const float   temp   = dp.result_q ? dp.temp : 1.0f;
        if (n < 2 || temp <= 0.0f) {
            return false;
        }

        // a draft drawn on the device: highest of logit + temperature*Gumbel
        dev_noise.clear();
        if (dp.result_q) {
            if (!st.seeded) {
                st.seeded = true;
                st.rng.seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed);
            }
            std::uniform_real_distribution<double> uni(0.0, 1.0);
            dev_noise.resize((size_t) n*n_cand);
            for (float & v : dev_noise) {
                const double u = std::min(std::max(uni(st.rng), 1e-300), 1.0 - 1e-16);
                v = (float) (-std::log(-std::log(u))*temp);
            }
        }

        auto * ctx_dft = params.ctx_dft;
        if (!llama_mtp_chain_begin(ctx_dft, n, dev_noise.empty() ? nullptr : dev_noise.data())) {
            return false;
        }

        batch.clear();
        for (int32_t i = 0; i < n; ++i) {
            const int32_t idx = batch.add(dp.id_last, dp.pos0 + i, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });
        }

        dev_ids.resize(n);
        dev_cand.resize((size_t) n*n_cand);
        dev_logits.resize((size_t) n*n_cand);
        const int ret   = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        const int n_got = llama_mtp_chain_end(ctx_dft, dev_ids.data(), dev_cand.data(), dev_logits.data());
        batch.clear();
        if (ret != 0 || n_got != n) {
            SPC_ERR("llama_process of %d drafts in one graph returned %d\n", n, ret);
            return true;
        }
        n_dev_chain[0]++;
        n_dev_chain[1] += n;

        auto & result = *dp.result;
        std::vector<llama_token_data> cur(n_cand);
        for (int32_t i = 0; i < n; ++i) {
            for (int32_t k = 0; k < n_cand; ++k) {
                cur[k] = { dev_cand[(size_t) i*n_cand + k], dev_logits[(size_t) i*n_cand + k], 0.0f };
            }
            std::stable_sort(cur.begin(), cur.end(), [](const llama_token_data & a, const llama_token_data & b) { return a.logit > b.logit; });
            float sum = 0.0f;
            for (auto & c : cur) {
                c.p  = expf((c.logit - cur[0].logit)/temp);
                sum += c.p;
            }
            const llama_token id = dev_ids[i];
            float p_id = 0.0f;
            for (auto & c : cur) {
                c.p /= sum;
                if (c.id == id) {
                    p_id = c.p;
                }
            }
            if (cur[0].p < params.p_min || !cut.next(i, cur[0].p)) {
                break;
            }
            result.push_back(id);
            if (dp.result_q) {
                dp.result_q->push_back(cur);
            }
            if (cut.on()) {
                cut.took(p_id);
                if (!cut.next(i + 1, 1.0f)) {
                    break;
                }
            }
        }
        return true;
    }

    ~common_speculative_impl_draft_mtp() override {
        if (dev_chain) {
            LOG_WRN("LLAMA_MTP_CHAIN: %lld steps with %lld drafts in one graph\n", (long long) n_dev_chain[0], (long long) n_dev_chain[1]);
        }
        if (chain_cut.on()) {
            std::string by_len;
            for (size_t i = 0; i < n_cut_len.size(); ++i) {
                by_len += " " + std::to_string(i) + ":" + std::to_string(n_cut_len[i]);
            }
            LOG_WRN("LLAMA_MTP_P_CUM: drafts of one sequence by length:%s\n", by_len.c_str());
        }
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    // the row after which the next token of seq_id is not read: a token that comes there after all (another request) starts from zeros
    void forget_last_row(llama_seq_id seq_id) {
        std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
        verify_h_rows[seq_id] = 0;
        verify_row0[seq_id]   = -1;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
        length.reset(seq_id);
        dev_chain_seq[seq_id] = {};

        prompt_end[seq_id] = -1;

        const int32_t N = (int32_t) prompt.size();
        auto * ctx_dft = this->params.ctx_dft;

        if (draft_head_fallback) {
            if (N > 0 && llama_model_draft_head_n_outside(llama_get_model(ctx_dft), prompt.data(), N) > 0 &&
                    llama_model_draft_head_n_extra(llama_get_model(ctx_dft)) > 0) {
                // LLAMA_MTP_DRAFT_HEAD_EXTRA: the prompt's outside tokens join the head first, so the count below is only those
                // that did not fit (llama_model_draft_head_add updates the membership llama_model_draft_head_n_outside reads)
                llama_synchronize(ctx_dft);
                llama_model_draft_head_add(llama_get_model(ctx_dft), prompt.data(), N);
            }
            const int32_t n_out = N > 0 ? llama_model_draft_head_n_outside(llama_get_model(ctx_dft), prompt.data(), N) : 0;
            const bool full = n_out > 0 && (int64_t) n_out * 8 >= N;
            llama_set_draft_head_full(ctx_dft, seq_id, full);
            draft_full[seq_id] = full;
            gen_beg[seq_id]    = prompt.size();
            gen_seen[seq_id]   = prompt.size();
            gen_out[seq_id]    = 0;
            if (full) {
                SPC_INF("seq %d: %d of %d prompt tokens outside the draft head subset, drafting with the full head\n", (int) seq_id, n_out, N);
            }
        }

        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    void set_prompt_end(llama_seq_id seq_id, llama_pos pos_end) override {
        prompt_end[seq_id] = prompt_tail > 0 ? pos_end : -1;
    }

    // true for a prompt position between the first and the last ones that the head reads
    bool is_left_out(llama_seq_id seq_id, llama_pos pos) const {
        return prompt_end[seq_id] >= 0 && pos >= prompt_first && pos < prompt_end[seq_id] - prompt_tail;
    }

    // the token after the last one of the batch reads the last row, so that position counts too
    bool is_batch_unread(const common_batch & batch_in) const override {
        if (prompt_tail <= 0 || batch_in.size() <= 0) {
            return false;
        }
        for (const auto & t : batch_in.tokens) {
            if (!is_left_out(t.seq_id, t.pos[0]) || !is_left_out(t.seq_id, t.pos[0] + 1)) {
                return false;
            }
        }
        return true;
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        if (is_batch_unread(batch_in)) {
            if (!prompt_tail_logged) {
                prompt_tail_logged = true;
                SPC_INF("the MTP head reads the first %d and the last %d tokens of a prompt (LLAMA_MTP_PROMPT_TAIL)\n", prompt_first, prompt_tail);
            }
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] >= 0) {
                    forget_last_row(seq_id);
                }
            }
            return true;
        }

        // a new sequence has no previous row - do not reuse the row left by an earlier request
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] >= 0 && batch_in.tokens[i_batch_beg[seq_id]].pos[0] == 0) {
                std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        if (!pending_reads.empty()) {
            llama_synchronize(ctx_tgt);
            finish_target_read();
        }

        const bool overlap_read = defer_target_read && can_overlap_target();
        if (overlap_read) {
            if (!overlap_logged) {
                overlap_logged = true;
                SPC_INF("%s: MTP target overlap active (LLAMA_MTP_OVERLAP_TARGET=1)\n", __func__);
            }
            overlap_stage_dirty = true;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            // the free rows follow the h_nextn device buffer, which holds fewer rows than the n_batch read at init when
            // llama_context::lm_batch_cap capped n_batch at its allocation (or a buffer is sized per decode): read after each target decode
            if (dev_rows) {
                n_batch_tgt = (int32_t) llama_get_embeddings_nextn_tail_row(ctx_tgt);
            }
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                if (is_left_out(seq_id, t.pos[0])) {
                    continue;
                }

                // vision tokens carry an embedding instead of an id
                int32_t idx;
                if (t.id != LLAMA_TOKEN_NULL) {
                    idx = batch.add(t.id, t.pos[0], seq_id, false);
                } else if (t.source) {
                    idx = batch.add_embd(*t.source, t.source_row, t.embd.n_embd, t.pos.data(), seq_id, false);
                } else {
                    idx = batch.add_embd(t.embd, t.pos.data(), seq_id, false);
                }

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : tgt_row_off + k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (tgt_row_off + k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers && batch.size() > 0; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            if (is_left_out(seq_id, batch_in.tokens[i_batch_end[seq_id]].pos[0] + 1)) {
                forget_last_row(seq_id);
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = tgt_row_off + (is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id]);

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows && h_rows <= MTP_VERIFY_ROWS_READ_ALL && mtp_async_hrows_enabled()) {
                // a verify-sized batch: read all its rows at once, so accept() copies on the host instead of
                // doing a second blocking device read whenever a draft token is rejected
                verify_row0[seq_id] = -1;
                verify_h[seq_id].resize((size_t) h_rows * n_embd);
                if (overlap_read) {
                    if (const float * staged = llama_queue_embeddings_nextn_rows(ctx_tgt, h_offset, h_rows)) {
                        pending_reads.push_back({ seq_id, staged, h_rows, true });
                        continue;
                    }
                    if (!pending_reads.empty()) {
                        llama_synchronize(ctx_tgt);
                        finish_target_read();
                    }
                }
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset, h_rows, verify_h[seq_id].data());
                std::memcpy(pending_h[seq_id].data(),
                        verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
                continue;
            }

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id] = h_offset;
                if (overlap_read) {
                    if (const float * staged = llama_queue_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1)) {
                        pending_reads.push_back({ seq_id, staged, 1, false });
                        continue;
                    }
                    if (!pending_reads.empty()) {
                        llama_synchronize(ctx_tgt);
                        finish_target_read();
                    }
                }
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        if (!pending_reads.empty()) {
            sync();
        }
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const bool one = std::count_if(dparams.begin(), dparams.end(), [](const auto & dp) { return dp.drafting; }) == 1;
        common_draft_chain_cut cut;
        if (one && params.n_min <= 1) {
            cut = chain_cut; // a drawn draft below the minimum length is dropped whole, which would depend on its tokens
        }
        const bool cut_rests = chain_cut.on() && !cut.on();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;

            if (draft_head_fallback && !draft_full[seq_id] && dp.prompt != nullptr && dp.prompt->size() >= gen_seen[seq_id]) {
                const llama_tokens & toks = *dp.prompt;
                const size_t n_new = toks.size() - gen_seen[seq_id];
                if (n_new > 0) {
                    gen_out[seq_id] += llama_model_draft_head_n_outside(llama_get_model(ctx_dft), toks.data() + gen_seen[seq_id], (int32_t) n_new);
                    // generated tokens count as outside when they were (they could not be drafted), so a script the subset does
                    // not cover still falls back; with LLAMA_MTP_DRAFT_HEAD_EXTRA they join the head for their next use
                    if (llama_model_draft_head_n_outside(llama_get_model(ctx_dft), toks.data() + gen_seen[seq_id], (int32_t) n_new) > 0 &&
                            llama_model_draft_head_n_extra(llama_get_model(ctx_dft)) > 0) {
                        llama_synchronize(ctx_dft);
                        llama_model_draft_head_add(llama_get_model(ctx_dft), toks.data() + gen_seen[seq_id], (int32_t) n_new);
                    }
                    gen_seen[seq_id] = toks.size();
                }
                const int64_t n_gen = (int64_t) (gen_seen[seq_id] - gen_beg[seq_id]);
                if (n_gen >= 16 && gen_out[seq_id] > 0 && (int64_t) gen_out[seq_id] * 8 >= n_gen) {
                    draft_full[seq_id] = 1;
                    llama_set_draft_head_full(ctx_dft, seq_id, true);
                    SPC_INF("seq %d: %d of %d generated tokens outside the draft head subset, drafting with the full head\n",
                            (int) seq_id, gen_out[seq_id], (int) n_gen);
                }
            }
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            } else if (spec_restore_confidence(smpls_cfg, seq_id, cut.on() ? 1.0f : params.p_min)) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, 1.0f, /*seed*/ 0);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        if (dev_chain && one) {
            const auto it = std::find(drafting.begin(), drafting.end(), true);
            const auto s  = (llama_seq_id) (it - drafting.begin());
            if (draft_dev_chain(s, dparams[s], cut)) {
                n_drafting = 0;
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min || !cut.next((int32_t) dparams.at(seq_id).result->size(), cur_p->data[0].p)) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (cut.on()) {
                    const auto * end = cur_p->data + cur_p->size;
                    const auto * it  = std::find_if((const llama_token_data *) cur_p->data, end, [id](const llama_token_data & d) { return d.id == id; });
                    cut.took(it != end ? it->p : 0.0f);
                }

                const int n_max_seq = length.on ? length.get(seq_id) : cut_rests ? cut_many : params.n_max;
                if (n_max_seq <= (int) result.size() || (dp.n_max_model > 0 && dp.n_max_model <= (int) result.size()) ||
                        !cut.next((int32_t) result.size(), 1.0f)) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            static const bool log_drafts = getenv("LLAMA_MTP_LOG_DRAFTS") != nullptr;
            if (log_drafts) {
                std::string line;
                for (size_t k = 0; k < dp.result->size(); ++k) {
                    line += string_format(" %d", (*dp.result)[k]);
                    if (dp.result_q) {
                        for (const auto & c : (*dp.result_q)[k]) {
                            line += string_format("/%d:%.6g", c.id, c.p);
                        }
                    }
                }
                LOG_WRN("DRAFT seq %d pos %d last %d:%s\n", (int) seq_id, (int) dp.pos0, dp.id_last, line.c_str());
            }

            if (cut.on() && dp.result->size() < n_cut_len.size()) {
                n_cut_len[dp.result->size()]++;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
            length.drafted(seq_id, (int32_t) dp.result->size());
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (!pending_reads.empty()) {
            sync();
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (!is_other && length.accepted(seq_id, n_accepted)) {
            LOG_DBG("%s: seq %d drafts %d tokens from now on\n", __func__, seq_id, length.get(seq_id));
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (dev_rows && verify_row0[seq_id] >= 0) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
    }

    void clear_state(llama_seq_id seq_id) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            forget_last_row(seq_id);
        }
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool is_process_noop() const override { return true; }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool is_process_noop() const override { return true; }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;
    const bool sampled_chain;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;

        std::unique_ptr<common_ngram_mod> local;
        bool skip_lookup = false;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , sampled_chain(params.draft.probabilistic &&
                        std::any_of(params.types.begin(), params.types.end(), common_speculative_is_model_draft))
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.skip_lookup = false;
        if (sinfo.local) {
            sinfo.local.reset();
            sinfo.n_low = 0;
        }
        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        index_prompt(mod, sinfo, prompt);
    }

    static void index_prompt(common_ngram_mod & mod, seq_info & sinfo, const llama_tokens & prompt) {
        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (sinfo.skip_lookup || cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // An inherited match switches rejection sampling to target-only draws.
        // The request seed is first available here. Use the same hash and size
        // as a cold server, including for copies within this request.
        static const bool isolate_seeded = [] {
            const char * env = std::getenv("LLAMA_SPEC_SEEDED_NGRAM");
            return env == nullptr || std::strcmp(env, "0") != 0;
        }();
        if (isolate_seeded && sampled_chain && dparams.result_q && dparams.seed != LLAMA_DEFAULT_SEED && !sinfo.local) {
            try {
                sinfo.local = std::make_unique<common_ngram_mod>(n, mod.size());
            } catch (const std::bad_alloc &) {
                // A lookup miss lets the model drafter run. Never consult the shared
                // table or retry the allocation on every token of this request.
                sinfo.skip_lookup = true;
                SPC_WRN("seq %d: no room for private ngram-mod table, skipping lookup for this request\n", seq_id);
                return;
            }
            index_prompt(*sinfo.local, sinfo, prompt);
            sinfo.n_low = 0;
        }
        auto & table = sinfo.local ? *sinfo.local : mod;

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                table.add(prompt.data() + i);
                if (sinfo.local) {
                    mod.add(prompt.data() + i); // for the requests without a seed
                }
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = table.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool is_process_noop() const override { return true; }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void cut(llama_seq_id seq_id, int32_t n) override {
        auto & sinfo = sinfos[seq_id];
        sinfo.n_draft_last = std::min(sinfo.n_draft_last, (size_t) std::max(0, n));
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    (sinfo.local ? *sinfo.local : mod).reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool is_process_noop() const override { return true; }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;

    // lookup extension after a model draft (LLAMA_SPEC_EXTEND), all zero when off
    int32_t ext_max = 0; // most rows appended
    int32_t ext_cap = 0; // longest draft the target rolls back without a checkpoint (0: no bound)
    int32_t ext_out = 0; // longest draft the target verifies: its contexts have 1 + ext_out output rows per sequence
    std::vector<common_speculative_extend_state> ext;
    uint64_t ext_lookups = 0; // lookups run
    uint64_t ext_steps   = 0; // drafts extended
    uint64_t ext_rows    = 0; // rows appended
    uint64_t ext_acc     = 0; // appended rows accepted
};

static int32_t common_speculative_env_int(const char * name, int32_t def, int32_t lo, int32_t hi) {
    const char * env = getenv(name);
    if (env == nullptr || *env == '\0') {
        return def;
    }
    return std::min(hi, std::max(lo, atoi(env)));
}

int32_t common_speculative_extend_max() {
    static const int32_t v = common_speculative_env_int("LLAMA_SPEC_EXTEND", 0, 0, 32);
    return v;
}

uint32_t common_params_speculative::extend_rows() {
    return (uint32_t) common_speculative_extend_max();
}

static int32_t common_speculative_extend_match() {
    static const int32_t v = common_speculative_env_int("LLAMA_SPEC_EXTEND_MATCH", 8, 2, 64);
    return v;
}

static int32_t common_speculative_extend_window() {
    static const int32_t v = common_speculative_env_int("LLAMA_SPEC_EXTEND_WINDOW", 65536, 0, INT32_MAX);
    return v;
}

static int32_t common_speculative_extend_start(int32_t n_ext_max) {
    return std::min<int32_t>(4, n_ext_max);
}

int32_t common_speculative_extend_rows(const common_speculative_extend_state & st, int32_t n_ext_max) {
    if (n_ext_max <= 0 || !st.armed || st.cool > 0) {
        return 0;
    }
    return st.n_rows > 0 ? std::min(st.n_rows, n_ext_max) : common_speculative_extend_start(n_ext_max);
}

void common_speculative_extend_accept(common_speculative_extend_state & st, int32_t n_accepted, int32_t n_ext_max) {
    if (st.cool > 0) {
        st.cool--;
    }
    if (st.n_draft <= 0) {
        st.armed = false;
        return;
    }
    const bool full = n_accepted >= st.n_draft;
    bool keep = full;
    if (st.n_ext > 0) {
        const int32_t got = std::min(st.n_ext, std::max(0, n_accepted - (st.n_draft - st.n_ext)));
        if (full) {
            st.n_rows    = std::min(2*std::max(st.n_rows, common_speculative_extend_start(n_ext_max)), n_ext_max);
            st.cool_next = 4;
        } else if (2*got >= st.n_ext) {
            keep = true; // most of it was taken: keep the rows
        } else {
            st.n_rows    = common_speculative_extend_start(n_ext_max);
            st.cool      = st.cool_next;
            st.cool_next = std::min(2*st.cool_next, 64);
        }
    }
    st.armed   = keep;
    st.n_draft = 0;
    st.n_ext   = 0;
}

llama_tokens common_speculative_extend_lookup(const llama_tokens & hist, const llama_tokens & tail,
        int32_t n_match, int32_t n_ext, int32_t n_window) {
    llama_tokens out;
    const int64_t n_h = (int64_t) hist.size();
    const int64_t n   = n_h + (int64_t) tail.size();
    if (n_match <= 0 || n_ext <= 0 || n < n_match + 1) {
        return out;
    }
    auto at = [&](int64_t i) { return i < n_h ? hist[i] : tail[i - n_h]; };
    const llama_token last = at(n - 1);
    if (last < 0) {
        return out;
    }
    const int64_t j_min = std::max<int64_t>(n_match - 1, n_window > 0 ? n - 1 - n_window : 0);
    for (int64_t j = n - 2; j >= j_min; --j) {
        if (at(j) != last) {
            continue;
        }
        int32_t k = 1;
        while (k < n_match && at(j - k) == at(n - 1 - k)) {
            ++k;
        }
        if (k < n_match) {
            continue;
        }
        // copy what followed the match; past the end the copy reads its own output (a periodic run)
        for (int64_t i = j + 1; (int32_t) out.size() < n_ext; ++i) {
            const llama_token t = i < n ? at(i) : out[i - n];
            if (t < 0) {
                break;
            }
            out.push_back(t);
        }
        break;
    }
    return out;
}

bool common_speculative_is_model_draft(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            return true;
        default:
            return false;
    }
}

// append the lookup continuation to the model drafts of this call (LLAMA_SPEC_EXTEND)
static void common_speculative_extend_drafts(common_speculative * spec, const std::vector<char> & was_drafting) {
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) spec->dparams.size(); ++seq_id) {
        auto & st = spec->ext[seq_id];
        st.n_draft = 0;
        st.n_ext   = 0;
        if (!was_drafting[seq_id]) {
            continue;
        }
        auto & dp     = spec->dparams[seq_id];
        auto & result = *dp.result;
        if (result.empty() || (dp.result_tree && !dp.result_tree->empty())) {
            continue;
        }
        st.n_draft = (int32_t) result.size();

        const common_speculative_impl * impl = spec->impl_last[seq_id];
        if (impl == nullptr || !common_speculative_is_model_draft(impl->type) || dp.prompt == nullptr) {
            continue;
        }
        int32_t n_add = common_speculative_extend_rows(st, spec->ext_max);
        if (dp.n_max > 0) {
            n_add = std::min(n_add, dp.n_max - (int32_t) result.size());
        }
        if (spec->ext_cap > 0) {
            n_add = std::min(n_add, spec->ext_cap - (int32_t) result.size());
        }
        // the verify batch outputs id_last + every draft row: stay inside the output rows the target context was
        // sized for (common_speculative_n_max_verify), or its decode fails the whole batch
        n_add = std::min(n_add, spec->ext_out - (int32_t) result.size());
        // a sampled draft carries one q row per token: never leave the two out of step
        const bool has_q = dp.result_q != nullptr && !dp.result_q->empty();
        if (n_add <= 0 || (has_q && dp.result_q->size() != result.size())) {
            continue;
        }

        llama_tokens tail;
        tail.reserve(result.size() + 1);
        tail.push_back(dp.id_last);
        tail.insert(tail.end(), result.begin(), result.end());

        spec->ext_lookups++;
        const llama_tokens cont = common_speculative_extend_lookup(*dp.prompt, tail,
                common_speculative_extend_match(), n_add, common_speculative_extend_window());
        if (cont.empty()) {
            continue;
        }
        for (const llama_token t : cont) {
            result.push_back(t);
            if (has_q) {
                // a lookup proposes its token with certainty: rejection accepts it with the target's p
                dp.result_q->push_back({ llama_token_data{ t, 0.0f, 1.0f } });
            }
        }
        st.n_ext   = (int32_t) cont.size();
        st.n_draft = (int32_t) result.size();
        spec->ext_steps++;
        spec->ext_rows += cont.size();
    }
}

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max_verify(const common_params_speculative * spec) {
    int32_t n_max = common_speculative_n_max(spec);

    // LLAMA_SPEC_EXTEND: a model draft can carry up to that many lookup rows on top of --spec-draft-n-max
    const int32_t n_ext = common_speculative_extend_max();
    if (n_ext > 0 && std::any_of(spec->types.begin(), spec->types.end(), common_speculative_is_model_draft)) {
        n_max = std::max(n_max, std::max(0, spec->draft.n_max) + n_ext);
    }

    return n_max;
}

int32_t common_speculative_long_rows() {
    static const int32_t v = common_speculative_env_int("LLAMA_SPEC_LONG_ROWS", 0, 0, 4096);
    return v;
}

int32_t common_speculative_n_max_base(const common_params_speculative * spec) {
    int32_t n = 0;
    for (const auto type : spec->types) {
        if (common_speculative_is_model_draft(type)) {
            n = std::max(n, spec->draft.n_max);
        }
    }
    return n;
}

int32_t common_speculative_share_rows(std::vector<int32_t> & n_draft, int32_t n_base, int32_t n_rows) {
    std::vector<int32_t *> todo;
    for (auto & n : n_draft) {
        if (n > n_base) {
            todo.push_back(&n);
        }
    }
    // the shortest first: what it does not need goes to the others
    std::stable_sort(todo.begin(), todo.end(), [](const int32_t * a, const int32_t * b) { return *a < *b; });
    n_rows = std::max(0, n_rows);
    for (size_t i = 0; i < todo.size(); ++i) {
        const int32_t n = std::min(*todo[i] - n_base, n_rows / (int32_t) (todo.size() - i));
        *todo[i] = n_base + n;
        n_rows  -= n;
    }
    return n_rows;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;
        if (std::any_of(std::begin(params_spec.tensor_split), std::end(params_spec.tensor_split), [](float x) { return x > 0.0f; })) {
            std::copy(std::begin(params_spec.tensor_split), std::end(params_spec.tensor_split), std::begin(result.tensor_split));
        }
        // the mapped K/V file is for the target model (and its MTP head)
        result.kv_offload_dir.clear();

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;
    result.moe_cache_fit  = false;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (common_draft_tree_n() > 0) { // one slot at a time drafts a tree, from a longer block
            result.n_outputs_max = std::max(result.n_outputs_max, common_draft_tree_depth() + 1);
        }
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

// a block drafter (DFlash / DSpark) decodes one block per sequence: unless --spec-draft-n-ubatch is given, the draft ubatch only has to hold those blocks.
// The attention mask of the draft context has n_ctx columns per ubatch row, so the target's prompt ubatch (512 rows by default) costs about 1 GiB of device and pinned host memory at a context of 1M.
// Every other use of the draft ubatch (the injection of target features, the head encodes) is split into ubatch-sized passes.
static void common_speculative_size_block_ubatch(const common_params & params, const llama_model * model_dft, llama_context_params & cparams) {
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (!has_block_draft || params.speculative.draft.n_ubatch > 0) {
        return;
    }
    char buf[32];
    if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) < 0) {
        return;
    }
    const int64_t block = std::atoi(buf);
    if (block <= 0) {
        return;
    }
    // the blocks of every sequence in one ubatch (block + 1 rows covers the anchor of the DFlash variants)
    const int64_t n_ubatch = std::max<int64_t>(64, (int64_t) std::max(1, params.n_parallel)*(block + 1));
    if (n_ubatch < (int64_t) cparams.n_ubatch) {
        LOG_INF("%s: draft n_ubatch = %d (block %d, %d sequences), set --spec-draft-n-ubatch to override\n",
                __func__, (int) n_ubatch, (int) block, std::max(1, params.n_parallel));
        cparams.n_ubatch = (uint32_t) n_ubatch;
    }
}

// a block drafter with every layer on the GPU leaves the CPU only the row gathers from host-resident weights (the
// target's token embedding of the anchor). On the CPU backend such a split wakes every thread of the pool, which costs
// more than the whole draft decode on the GPU: with 96 threads about 0.9-2 ms per draft step against about 0.1 ms with
// one. Unless -td / -tbd are given, such a draft context runs its CPU splits on one thread.
static void common_speculative_size_block_threads(const common_params & params, const llama_model * model_dft,
        const llama_model_params & mparams, llama_context_params & cparams) {
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    const auto & draft = params.speculative.draft;
    if (!has_block_draft || draft.threads_set || !draft.tensor_buft_overrides.empty() || !llama_supports_gpu_offload()) {
        return;
    }
    // every repeating layer and the output layer offloaded, to a GPU when the draft devices are given
    if (mparams.n_gpu_layers >= 0 && mparams.n_gpu_layers <= llama_model_n_layer(model_dft)) {
        return;
    }
    if (!draft.devices.empty() && std::none_of(draft.devices.begin(), draft.devices.end(), [](ggml_backend_dev_t dev) {
            return dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
        })) {
        return;
    }
    if (cparams.n_threads > 1 || cparams.n_threads_batch > 1) {
        LOG_INF("%s: draft n_threads = 1 (every draft layer is offloaded), set --spec-draft-threads to override\n", __func__);
        cparams.n_threads       = 1;
        cparams.n_threads_batch = 1;
    }
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        common_speculative_size_block_ubatch(params, model_dft, cparams);
        common_speculative_size_block_threads(params, model_dft, mparams, cparams);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t n_tree  = common_draft_tree_n(); // rows of a draft tree, only one sequence has one
    const int64_t n_line  = 1 + (int64_t) std::max(0, n_draft);
    const int64_t per_seq = std::max(n_line, n_tree);
    const int64_t total   = std::max((int64_t) n_parallel * n_line, n_tree);

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                const auto variant = llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft));
                switch (variant) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK_INKLING2:
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        if (variant == LLAMA_DFLASH_VARIANT_DSPARK_INKLING2) {
                            impls.push_back(std::make_unique<common_speculative_impl_inkling2_dspark>(config.params, n_seq));
                        } else {
                            impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        }
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
        /* .ext_max     = */ 0,
        /* .ext_cap     = */ 0,
        /* .ext_out     = */ 0,
        /* .ext         = */ {},
        /* .ext_lookups = */ 0,
        /* .ext_steps   = */ 0,
        /* .ext_rows    = */ 0,
        /* .ext_acc     = */ 0,
    });

    result->ext_max = common_speculative_extend_max();
    if (result->ext_max > 0) {
        result->ext.assign(n_seq, common_speculative_extend_state{});
        // a recurrent target rolls back at most n_rs_seq tokens; a longer draft would take the checkpoint path
        result->ext_cap = params.draft.ctx_tgt ? (int32_t) llama_n_rs_seq(params.draft.ctx_tgt) : 0;
        result->ext_out = common_speculative_n_max_verify(&params);
        SPC_INF("lookup extension after model drafts: up to %d rows on a match of %d tokens, draft bound %d, "
                "output bound %d (LLAMA_SPEC_EXTEND)\n", result->ext_max, common_speculative_extend_match(),
                result->ext_cap, result->ext_out);
    }

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

bool common_speculative_need_prompt(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }
    for (const auto & st : spec->ext) {
        if (st.armed && st.cool == 0) {
            return true; // the next draft may be extended by a lookup in the prompt
        }
    }
    for (const auto & impl : spec->impls) {
        switch (impl->type) {
            // these drafters never read common_speculative_draft_params::prompt
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                break;
            // MTP stays on the copy: a restricted MTP draft head can scan the generated tokens
            // to switch to the full head. n-gram drafters and unknown types read the prompt.
            default:
                return true;
        }
    }
    return false;
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    if (seq_id >= 0 && (size_t) seq_id < spec->ext.size()) {
        spec->ext[seq_id] = common_speculative_extend_state{};
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

void common_speculative_set_prompt_end(common_speculative * spec, llama_seq_id seq_id, llama_pos pos_end) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_prompt_end(seq_id, pos_end);
    }
}

bool common_speculative_batch_unread(const common_speculative * spec, const common_batch & batch) {
    return spec != nullptr && std::all_of(spec->impls.begin(), spec->impls.end(),
            [&](const auto & impl) { return impl->is_batch_unread(batch); });
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

bool common_speculative_process_async(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        struct defer_scope {
            bool & flag;
            explicit defer_scope(bool & f) : flag(f) { flag = true; }
            ~defer_scope() { flag = false; }
        } scope(impl->defer_outputs);

        result = result && impl->process(batch);
    }

    return result;
}

bool common_speculative_can_process_segments(const common_speculative * spec) {
    if (spec == nullptr) {
        return true;
    }

    for (const auto & impl : spec->impls) {
        if (!impl->supports_segments()) {
            return false;
        }
    }

    return true;
}

bool common_speculative_process_segment(common_speculative * spec, const common_batch & batch, int32_t row0) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        impl->tgt_row_off = row0;
        result = result && impl->process(batch);
        impl->tgt_row_off = 0;
    }

    return result;
}

void common_speculative_sync(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->sync();
    }
}

bool common_speculative_can_overlap_target(const common_speculative * spec) {
    if (spec == nullptr || spec->impls.empty()) {
        return false;
    }

    bool any_overlap = false;
    for (const auto & impl : spec->impls) {
        if (impl->can_overlap_target()) {
            any_overlap = true;
        } else if (!impl->is_process_noop()) {
            return false;
        }
    }

    return any_overlap;
}

bool common_speculative_process_overlap(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        struct defer_scope {
            bool & f1;
            bool & f2;
            defer_scope(bool & a, bool & b) : f1(a), f2(b) { f1 = true; f2 = true; }
            ~defer_scope() { f1 = false; f2 = false; }
        } scope(impl->defer_outputs, impl->defer_target_read);

        result = result && impl->process(batch);
    }

    return result;
}

void common_speculative_finish_target_read(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->finish_target_read();
    }
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    std::vector<char> was_drafting;
    if (spec->ext_max > 0) {
        was_drafting.resize(dparams.size());
        for (size_t i = 0; i < dparams.size(); ++i) {
            was_drafting[i] = dparams[i].drafting;
        }
    }

    for (auto & impl : spec->impls) {
        const bool is_model = common_speculative_is_model_draft(impl->type);

        // no model draft for these sequences in this call (n_max_model = 0). The implementation still runs, so that it stores what it holds back
        std::vector<llama_seq_id> held;
        for (llama_seq_id seq_id = 0; is_model && seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            if (dparams[seq_id].drafting && dparams[seq_id].n_max_model == 0) {
                dparams[seq_id].drafting = false;
                held.push_back(seq_id);
            }
        }

        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        for (const llama_seq_id seq_id : held) {
            dparams[seq_id].drafting = true;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                int32_t n_max = dp.n_max;
                if (is_model && dp.n_max_model > 0) {
                    n_max = n_max > 0 ? std::min(n_max, dp.n_max_model) : dp.n_max_model;
                }

                if (n_max > 0 && !(dp.result_tree && !dp.result_tree->empty())) {
                    if (!result.empty() && (int) result.size() > n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", n_max);
                        result.resize(n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }

    if (spec->ext_max > 0) {
        common_speculative_extend_drafts(spec, was_drafting);
    }
}

void common_speculative_cut(common_speculative * spec, llama_seq_id seq_id, int32_t n) {
    if (spec == nullptr || seq_id < 0) {
        return;
    }
    if ((size_t) seq_id < spec->ext.size()) {
        auto & st = spec->ext[seq_id];
        if (st.n_draft > n) {
            st.n_ext   = std::max(0, st.n_ext - (st.n_draft - n));
            st.n_draft = n;
        }
    }
    if ((size_t) seq_id < spec->impl_last.size() && spec->impl_last[seq_id] != nullptr) {
        spec->impl_last[seq_id]->cut(seq_id, n);
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    if (seq_id >= 0 && (size_t) seq_id < spec->ext.size()) {
        auto & st = spec->ext[seq_id];
        if (st.n_ext > 0) {
            spec->ext_acc += (uint64_t) std::min(st.n_ext, std::max(0, (int32_t) n_accepted - (st.n_draft - st.n_ext)));
        }
        common_speculative_extend_accept(st, n_accepted, spec->ext_max);
    }

    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_clear_state(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }

    common_speculative_sync(spec);
    for (auto & impl : spec->impls) {
        impl->clear_state(seq_id);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    if (spec->ext_max > 0) {
        SPC_INF("lookup extension: %" PRIu64 " lookups, %" PRIu64 " drafts extended, %" PRIu64 " rows appended, %" PRIu64
                " accepted (LLAMA_SPEC_EXTEND=%d)\n", spec->ext_lookups, spec->ext_steps, spec->ext_rows, spec->ext_acc,
                spec->ext_max);
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
