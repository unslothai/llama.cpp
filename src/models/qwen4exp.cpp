// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "../llama-mtp-chain.h"
#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <vector>

// BF16 activations: the hc residual, the hc mixers and the blocks run in the activation type
// the gates and the state of the gated delta net, the QSA selection and PLE run in F32
// sets the type of the matmul results for a part of the graph
struct qwen4exp_compute_type {
    ggml_context * ctx;
    ggml_type      prev;

    qwen4exp_compute_type(ggml_context * ctx, ggml_type type) : ctx(ctx), prev(ggml_get_compute_type(ctx)) {
        ggml_set_compute_type(ctx, type);
    }
    ~qwen4exp_compute_type() {
        ggml_set_compute_type(ctx, prev);
    }
};

// the hc ops take one type for all their activation inputs
// ggml_cast could return a view when the type does not change, then this helper is not needed [TAG_GGML_VERSION_MAJOR_UPDATE]
static ggml_tensor * qwen4exp_to_type(ggml_context * ctx, ggml_tensor * x, ggml_type type) {
    return x->type == type ? x : ggml_cast(ctx, x, type);
}

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

// LLAMA_QSA_POOL_INPLACE=1: the indexer cache holds one key per cell instead of two (default off, 0 or unset keeps the
// raw | pooled rows). Only the last member of a block of compress_ratio cells ever has a pooled key, so half of every
// row was unused; now that member's row turns from the raw into the pooled key when its block is complete. Same keys and
// arithmetic, half the memory. A saved state is only readable with the same setting (the row size is checked on load).
// The idea of keeping only what the scorer reads is from PolyStrata (MIT), engine/src/poly/qwen4.cu q4_idx_store_pool.
// Read once per process: the cache, the graph and a draft context of the same file must agree.
static bool qsa_pool_inplace_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_QSA_POOL_INPLACE");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return on;
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = hparams.indexer_kpool <= 8 && qsa_pool_inplace_enabled() ? 1 : 2; // raw key | pooled key, or one row for both
    if (hparams.indexer_kpool_row == 1) { // on every load: the server's first, silent look at the file would swallow a single message
        LLAMA_LOG_WARN("qwen4exp: the indexer cache keeps one key per cell (LLAMA_QSA_POOL_INPLACE=1)\n");
    }
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t ple_n_heads = (uint64_t)(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads;
        hparams.ple_head_dim = hparams.n_embd_per_layer;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, trunk_flags);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    if (has_lm_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
        if (output == NULL && tok_embd != NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();

        // 256-block types (K-quants, most IQ) store the table row-paired: stored row r = rows 2r, 2r+1
        int64_t ple_dim = hparams.ple_head_dim;
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[0] == 2*ple_dim) {
                ple_dim  *= 2;
                ple_rows  = (ple_rows + 1) / 2;
            }
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { ple_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

llama_model::memory_layers llama_model_qwen4exp::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            // an MTP block with no QSA layer (nextn compress ratio 0) never touches the indexer cache
            static const bool idx_dense = getenv("LLAMA_MTP_IDX_DENSE") != nullptr && atoi(getenv("LLAMA_MTP_IDX_DENSE")) != 0;
            bool mtp_qsa = false;
            for (uint32_t il = hparams.n_layer(); il < hparams.n_layer_all && il < LLAMA_MAX_LAYERS; ++il) {
                mtp_qsa = mtp_qsa || hparams.dsv4_compress_ratios[il] > 0;
            }
            if (mtp_qsa || idx_dense) {
                res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
            } else {
                res.idx = nullptr;
            }
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// LLAMA_DFLASH2_HC_MEAN=1 forces the stream mean, =0 the attention input (the mixed rows); launchers look for this name in the
// library to know that a Qwen4-35B-A3B draft without a declared tap reads the attention input
static bool hc_tap_stream_mean(bool attn_input) {
    static const int env = [] {
        const char * e = getenv("LLAMA_DFLASH2_HC_MEAN");
        return e != nullptr && *e != '\0' ? (atoi(e) != 0 ? 1 : 0) : -1;
    }();
    return env >= 0 ? env == 1 : !attn_input;
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // the mixer writes the type of the streams: F32 once get_rows has cropped the BF16 residual
    qwen4exp_compute_type ct(ctx0, x->type);

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // "norm" keeps the first op of the layer on the layer's device, so only the residual crosses a device boundary
    // LLAMA_QWEN4_HC_NORM_DEVICE=0 leaves the norm unnamed (the scheduler then places it with its input)
    static const bool hc_norm_device = [] {
        const char * e = getenv("LLAMA_QWEN4_HC_NORM_DEVICE");
        return e == nullptr || !(e[0] == '0' && e[1] == '\0');
    }();
    if (hc_norm_device) {
        cb(xn, "norm", il);
    }
    xn = ggml_mul(ctx0, xn, w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    // F16 and F32 weights write F32 also with BF16 streams
    ggml_tensor * gate = qwen4exp_to_type(ctx0, build_lora_mm(w_up, lo), x->type);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    block_out = qwen4exp_to_type(ctx0, block_out, residual->type);
    inject    = qwen4exp_to_type(ctx0, inject,    residual->type);

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding, in the activation type
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, qwen4exp_to_type(ctx0, inpL, cparams.act_type), n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);
    build_rs_pending_first(inp->get_recr(), res_hc);

    for (int il = 0; il < n_layer; ++il) {
        const bool tap_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];

        if (tap_layer_inp && hc_tap_stream_mean(cparams.embeddings_layer_inp_attn)) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        if (tap_layer_inp && !hc_tap_stream_mean(cparams.embeddings_layer_inp_attn)) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        res_hc = build_cvec(res_hc, il);
        cb(res_hc, "l_last", il);
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// LLAMA_MTP_KV_ONLY=0 builds the whole MTP block for ubatches without outputs, see graph_mtp
static bool mtp_kv_only_env() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_MTP_KV_ONLY");
        return e == nullptr || *e == '\0' || atoi(e) != 0;
    }();
    return on;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    if (cparams.mtp_chain != nullptr) {
        build_chain(params);
        return;
    }

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());

    // a shared head borrows these from the target, see llama_context
    ggml_tensor * tok_embd_w = model.tok_embd ? model.tok_embd : cparams.tok_embd_tgt;
    ggml_tensor * output_w   = model.output   ? model.output   : cparams.output_tgt;
    GGML_ASSERT(tok_embd_w && output_w);

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = build_get_rows_scaled(tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0 && hparams.dsv4_compress_ratios[il] > 0) { // ratio 0: dense MTP block
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    // a ubatch without outputs (the prompt mirror and the accepted-token catch-up) is read only through the K/V this block
    // stores: the next MTP row pairs the target's h with a token, never this block's output. So it stops after the cache
    // writes (K/V, plus the indexer rows of a QSA block), unless something taps the hidden state (unmasked or device
    // h_nextn, embeddings, an eval callback). LLAMA_MTP_KV_ONLY=0 builds the whole block.
    const bool kv_only = mtp_kv_only_env() && n_outputs == 0 && !cparams.training && !cparams.embeddings &&
        (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked) && !cparams.embeddings_nextn_dev &&
        h_nextn_dev == nullptr && cparams.cb_eval == nullptr;

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = kv_only ? nullptr : build_inp_out_ids();

    ggml_tensor * res_hc = build_block(inp_hyb->get_attn(), mctx_hyb, inp_kpool, tok_embd, h, inp_pos, kv_only);
    if (kv_only) {
        // t_h_nextn, t_embd and t_logits stay null: nothing reads them without outputs
        return;
    }

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    ggml_tensor * cur = build_head_input(flat_out);
    res->t_embd = cur;

    cur = build_lora_mm(output_w, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

ggml_tensor * llama_model_qwen4exp::graph_mtp::build_block(
        llm_graph_input_attn_kv * inp_attn,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             tok_embd,
        ggml_tensor *             h,
        ggml_tensor *             inp_pos,
        bool                      kv_only) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int     il = hparams.n_layer();
    const auto & layer = model.layers[il];

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    if (kv_only) {
        build_layer_kv_only(inp_attn, mctx_hyb, inp_kpool, cur, inp_pos, il);
        // logged at powers of two (graph builds, not reuses)
        static int64_t n_kv_only = 0;
        const int64_t k_kv_only = ++n_kv_only;
        if ((k_kv_only & (k_kv_only - 1)) == 0) {
            LLAMA_LOG_INFO("%s: MTP ubatch without outputs (graph %" PRId64 "): the block stops after its K/V writes "
                    "(LLAMA_MTP_KV_ONLY=0 off)\n", __func__, k_kv_only);
        }
        return nullptr;
    }
    cur    = build_layer_attn(inp_attn, mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    return res_hc;
}

ggml_tensor * llama_model_qwen4exp::graph_mtp::build_head_input(ggml_tensor * flat) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int     il = hparams.n_layer();
    const auto & layer = model.layers[il];

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat, n_embd, hc, flat->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cb(head_mix.cur, "result_norm", -1);

    return head_mix.cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                    int64_t   n_seq_tokens,
                    int64_t   n_seqs,
                        int   il) {
    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return build_mul_act(normalized, gated);
}

// LLAMA_QSA_ALLFIT_BYPASS=0 always scores the blocks, even when every visible block fits the selection
static bool qsa_allfit_env() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_QSA_ALLFIT_BYPASS");
        return e == nullptr || *e == '\0' || atoi(e) != 0;
    }();
    return on;
}

// LLAMA_QSA_PROMPT_GROUP=1, 2, 4, 8, 16 or 32: tokens of a prompt that share one list of cells (default 8). A row tile of the flash
// attention kernel walks the whole list, so a list for more tokens than the tile holds makes it read cells that only the
// tokens of other tiles attend to.
static uint32_t qsa_prompt_group() {
    static const uint32_t n_group = [] {
        const char * e = std::getenv("LLAMA_QSA_PROMPT_GROUP");
        const int n = e ? atoi(e) : 0;
        if (n < 1 || n > 32 || (n & (n - 1)) != 0) {
            return 8u;
        }
        LLAMA_LOG_INFO("%s: %d prompt tokens share a list of QSA cells (LLAMA_QSA_PROMPT_GROUP)\n", "qwen4exp", n);
        return (uint32_t) n;
    }();
    return n_group;
}

// LLAMA_QSA_COMPACT_INDEXER=1 enables the compact I32 [2, n_tokens] pool range mask and bounded-scratch
// chunking for QSA indexer scoring and re-pooling (default off). Read once per process.
static bool qsa_compact_indexer_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("LLAMA_QSA_COMPACT_INDEXER");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return enabled;
}

// LLAMA_QSA_PROMPT_RANGE=1 (default off): the ubatches of a prompt give the indexer the range of pools each token sees, two numbers
// per token, in place of the dense mask of [n_pool, n_tokens] fp16 values. The PC writes and uploads that mask for every
// ubatch while the card waits (2048 tokens at position 24K: 28 MB), and a prompt group holds one copy per ubatch on the card.
// Unlike LLAMA_QSA_COMPACT_INDEXER=1 the graph stays the same otherwise: no scoring in chunks, and the short ubatches of a
// reply keep the dense mask and with it their own kernel. Same scores: from 8 tokens on both masks take the same kernel,
// which adds 0 or -inf. CUDA, ROCm and Metal only, as the other backends read an fp16 mask (=2, a test: on every device)
static bool qsa_prompt_range(const llama_model & model, int64_t n_tokens) {
    static const int mode = [] {
        const char * e = std::getenv("LLAMA_QSA_PROMPT_RANGE");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    constexpr int64_t n_min = 64;
    if (mode <= 0 || n_tokens < n_min) {
        return false;
    }
    for (const auto & d : model.devices) {
        if (mode == 2) {
            break;
        }
        const char * name = d.dev == nullptr ? "" : ggml_backend_reg_name(ggml_backend_dev_backend_reg(d.dev));
        if (strcmp(name, "CUDA") != 0 && strcmp(name, "ROCm") != 0 && strcmp(name, "MTL") != 0) {
            return false;
        }
    }
    return true;
}

// LLAMA_QSA_COMPACT_ALLFIT=0 turns the all-fit graph off while LLAMA_QSA_COMPACT_INDEXER=1 is on (the behavior before the
// all-fit mask could be filled from the compact range mask). Default on. Read once per process.
static bool qsa_compact_allfit_env() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_QSA_COMPACT_ALLFIT");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    return on;
}

static int64_t qsa_score_chunk_tokens(int64_t n_pool, int64_t n_tokens, int64_t n_group, int64_t out_bytes) {
    // Chunking score replaces peak (S_full + O) with max(S_chunk + O, 2*O) due to the concat tree on outputs O.
    // Therefore chunking strictly reduces peak memory iff S_full > O, with S_chunk <= O matching the 2*O floor.
    constexpr int64_t k_max_chunks = 24;

    const int64_t align       = std::max<int64_t>(n_group, 8);
    const int64_t score_bytes = n_pool * n_tokens * (int64_t) sizeof(float);
    const int64_t budget_bytes = std::max<int64_t>(out_bytes, 16LL * 1024 * 1024);
    if (n_pool <= 0 || n_tokens <= align || score_bytes <= budget_bytes) {
        return n_tokens;
    }

    const int64_t max_elems = budget_bytes / (int64_t) sizeof(float);
    int64_t chunk = (max_elems / n_pool / align) * align;
    const int64_t min_chunk = ((n_tokens + k_max_chunks - 1) / k_max_chunks + align - 1) / align * align;
    chunk = std::max(chunk, std::max(align, min_chunk));
    return std::min(chunk, n_tokens);
}

// prompts with one bit per cell instead of one fp16 value in the selection mask, see ggml_top_k_mask_bits
static bool qsa_use_bit_mask(const llama_cparams & cparams, int64_t n_tokens, int64_t n_kv) {
    return cparams.qsa_bit_mask && cparams.flash_attn && cparams.fused_top_k_mask && n_tokens >= 32 && n_kv % 256 == 0;
}

static int64_t qsa_new_pool_chunk(int64_t n_new) {
    constexpr int64_t k_min_chunk  = 4096;
    constexpr int64_t k_max_chunks = 16;
    if (n_new <= k_min_chunk) {
        return n_new;
    }
    return std::max<int64_t>(k_min_chunk, (n_new + k_max_chunks - 1) / k_max_chunks);
}

// LLAMA_QSA_ALLFIT_MAX_TOKENS (default 32 on ROCm, 64 on CUDA, no limit elsewhere; 0: no limit) is the largest ubatch that may take the
// all-fit graph. A prompt keeps the scored graph the context reserved for it: switching graphs at the top-k budget made the
// scheduler re-reserve, and then re-reserve every later prompt ubatch of growing n_kv (a backend sync and a full re-plan
// each, about 2 s of an 8K prompt on a 6-core host)
static uint32_t qsa_allfit_max_tokens(const llama_model & model) {
    // -1: not set
    static const int64_t env = [] {
        const char * e = getenv("LLAMA_QSA_ALLFIT_MAX_TOKENS");
        return e != nullptr && *e != '\0' ? (int64_t) std::max(0, atoi(e)) : (int64_t) -1;
    }();
    if (env >= 0) {
        return env == 0 ? UINT32_MAX : (uint32_t) env;
    }
    // CUDA: the all-fit graph sends a mask of n_kv * n_tokens cells to the device. A short prompt or a picture beside a long
    // chat of another slot made that 0.4 to 1.9 GB, which stay allocated: an RTX 4090 was left with 71 MiB, an RTX 5090 with
    // 28 MiB. 64 tokens still cover a step of four chats with drafts of 7 tokens each. The scored prompt graph rounds
    // differently from the all-fit one, so the greedy text can change: the other backends keep the all-fit graph for every ubatch
    for (const auto & d : model.devices) {
        if (d.dev == nullptr) {
            continue;
        }
        const char * name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(d.dev));
        if (strcmp(name, "ROCm") == 0) {
            return 32u;
        }
        if (strcmp(name, "CUDA") == 0) {
            return 64u;
        }
    }
    return UINT32_MAX;
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (mctx == nullptr) {
            set_input_no_mem(ubatch);
            return;
        }
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos);
        // LLAMA_QSA_COMPACT_INDEXER=1: logged once at the first real ubatch (fit and reserve passes never fill inputs)
        if (pool_mask->type == GGML_TYPE_I32) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                if (!qsa_compact_indexer_enabled()) {
                    LLAMA_LOG_INFO("%s: prompt ubatches give the indexer the range of pools of each token, no dense mask "
                            "(LLAMA_QSA_PROMPT_RANGE=1)\n", __func__);
                } else
                LLAMA_LOG_INFO("%s: compact QSA indexer in use: I32 pool range mask, chunked scoring and re-pooling "
                        "(LLAMA_QSA_COMPACT_INDEXER=1)\n", __func__);
            }
        }
        // count the ubatches that score or re-pool in chunks, logged at powers of two
        if (score_chunk_tok > 0 || !new_flat_chunks.empty()) {
            static int64_t n_chunked = 0;
            const int64_t k_chunked = ++n_chunked;
            if ((k_chunked & (k_chunked - 1)) == 0) {
                LLAMA_LOG_INFO("%s: compact QSA indexer: chunked ubatch %" PRId64 " (%zu score chunks of %" PRId64 " tokens, "
                        "%zu re-pool chunks)\n", __func__, k_chunked, pool_mask_chunks.size(), score_chunk_tok, new_flat_chunks.size());
            }
        }
        // graphs that do not read the mask (the MTP draft's K/V-append pass) leave it unallocated
        if (allfit_mask && allfit_mask->buffer) {
            set_input_allfit_mask();
        }
    }

    // every visible block fits the top-k, so the top-k keeps them all whatever their scores
    bool all_fit() const {
        return allfit_on && mctx->get_n_kpool_seq_max() <= allfit_budget;
    }

    // the mask build_qsa_sel would make when all visible blocks fit, from the inputs set_input_kpool just filled:
    // the top-k then holds every visible (finite score) block, so the cells of the blocks the pool mask keeps
    // plus the tail cells, both only below n_kv (padding and missing cells are the n_kv sentinel)
    void set_input_allfit_mask() {
        GGML_ASSERT(ggml_backend_buffer_is_host(allfit_mask->buffer));
        // LLAMA_QSA_COMPACT_INDEXER=1, LLAMA_QSA_PROMPT_RANGE=1: the pool mask holds one I32 [lo, hi) range of visible blocks per token
        if (pool_mask->type == GGML_TYPE_I32) {
            set_input_allfit_mask_range();
            return;
        }
        GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);

        const int64_t n_pool   = pool_mask->ne[0];
        const int64_t n_tokens = pool_mask->ne[1];
        const int64_t n_tail   = tail_idxs->ne[0];
        const int64_t n_cells  = allfit_mask->ne[0];
        GGML_ASSERT(allfit_mask->ne[1] == n_tokens && n_cells == (int64_t) n_kv);
        GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == n_pool);

        const ggml_fp16_t * pm = (const ggml_fp16_t *) pool_mask->data;
        const int32_t     * pi = (const int32_t *) pool_idxs->data;
        const int32_t     * ti = (const int32_t *) tail_idxs->data;

        auto fill = [&](auto * data) {
            using T = std::remove_pointer_t<decltype(data)>;
            const T keep = llama_cast<T>(0.0f);
            const T drop = llama_cast<T>(-INFINITY);

            for (int64_t i = 0; i < n_tokens; ++i) {
                T * row = data + i*n_cells;
                std::fill(row, row + n_cells, drop);
                auto put = [&](int32_t c) {
                    if (c >= 0 && c < n_cells) {
                        row[c] = keep;
                    }
                };
                for (int64_t ip = 0; ip < n_pool; ++ip) {
                    // the indexer adds the pool mask to the score: 0 keeps the block, -inf drops it
                    if (!(ggml_fp16_to_fp32(pm[i*n_pool + ip]) > -INFINITY)) {
                        continue;
                    }
                    for (int64_t k = 0; k < (int64_t) kpool; ++k) {
                        put(pi[ip*kpool + k]);
                    }
                }
                for (int64_t k = 0; k < n_tail; ++k) {
                    put(ti[i*n_tail + k]);
                }
            }
        };
        if (allfit_mask->type == GGML_TYPE_F16) {
            fill((ggml_fp16_t *) allfit_mask->data);
        } else {
            GGML_ASSERT(allfit_mask->type == GGML_TYPE_F32);
            fill((float *) allfit_mask->data);
        }
    }

    // set_input_allfit_mask for the compact I32 [2, n_tokens] pool range mask: the same cells, only the visible
    // blocks [lo, hi) of each token are walked
    void set_input_allfit_mask_range() {
        GGML_ASSERT(pool_mask->type == GGML_TYPE_I32 && pool_mask->ne[0] == 2);

        const int64_t n_pool   = pool_idxs->ne[1];
        const int64_t n_tokens = pool_mask->ne[1];
        const int64_t n_tail   = tail_idxs->ne[0];
        const int64_t n_cells  = allfit_mask->ne[0];
        GGML_ASSERT(allfit_mask->ne[1] == n_tokens && n_cells == (int64_t) n_kv);
        GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool);

        const int32_t * pr = (const int32_t *) pool_mask->data;
        const int32_t * pi = (const int32_t *) pool_idxs->data;
        const int32_t * ti = (const int32_t *) tail_idxs->data;

        auto fill = [&](auto * data) {
            using T = std::remove_pointer_t<decltype(data)>;
            const T keep = llama_cast<T>(0.0f);
            const T drop = llama_cast<T>(-INFINITY);

            for (int64_t i = 0; i < n_tokens; ++i) {
                T * row = data + i*n_cells;
                std::fill(row, row + n_cells, drop);
                auto put = [&](int32_t c) {
                    if (c >= 0 && c < n_cells) {
                        row[c] = keep;
                    }
                };
                const int64_t lo = std::max<int64_t>(0, pr[2*i + 0]);
                const int64_t hi = std::min<int64_t>(n_pool, pr[2*i + 1]);
                for (int64_t ip = lo; ip < hi; ++ip) {
                    for (int64_t k = 0; k < (int64_t) kpool; ++k) {
                        put(pi[ip*kpool + k]);
                    }
                }
                for (int64_t k = 0; k < n_tail; ++k) {
                    put(ti[i*n_tail + k]);
                }
            }
        };
        if (allfit_mask->type == GGML_TYPE_F16) {
            fill((ggml_fp16_t *) allfit_mask->data);
        } else {
            GGML_ASSERT(allfit_mask->type == GGML_TYPE_F32);
            fill((float *) allfit_mask->data);
        }
    }

    // the cells are the ubatch tokens, the blocks are kpool consecutive tokens of one sequence
    void set_input_no_mem(const llama_ubatch * ubatch) {
        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t n_pool   = pool_mask->ne[0];

        GGML_ASSERT(n_kv >= n_tokens && pool_mask->ne[1] == n_tokens);

        std::vector<int32_t> pidx(kpool*n_pool, n_kv);
        std::vector<int32_t> tidx((kpool - 1)*n_tokens, n_kv);
        std::vector<int32_t> ppos(4*n_pool, 0);

        std::vector<llama_seq_id> pool_seq;
        std::vector<int32_t>      pool_last; // a block is visible from its last member on

        std::map<llama_seq_id, std::vector<int32_t>> open;
        for (int32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            auto & members = open[s];
            members.push_back(i);

            if ((int64_t) members.size() < kpool) {
                std::copy(members.begin(), members.end(), tidx.begin() + i*(kpool - 1));
                continue;
            }

            const int64_t b = pool_seq.size();
            GGML_ASSERT(b < n_pool);
            std::copy(members.begin(), members.end(), pidx.begin() + b*kpool);
            for (int64_t k = 0; k < 4; ++k) {
                ppos[k*n_pool + b] = ubatch->pos[k*n_tokens + members[0]];
            }
            pool_seq.push_back(s);
            pool_last.push_back(i);
            members.clear();
        }

        std::vector<ggml_fp16_t> mask(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t i = 0; i < n_tokens; ++i) {
            for (size_t b = 0; b < pool_seq.size(); ++b) {
                if (pool_seq[b] == ubatch->seq_id[i][0] && pool_last[b] <= i) {
                    mask[i*n_pool + b] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }

        ggml_backend_tensor_set(pool_mask,    mask.data(), 0, ggml_nbytes(pool_mask));
        ggml_backend_tensor_set(pool_idxs,    pidx.data(), 0, ggml_nbytes(pool_idxs));
        ggml_backend_tensor_set(tail_idxs,    tidx.data(), 0, ggml_nbytes(tail_idxs));
        ggml_backend_tensor_set(new_pool_pos, ppos.data(), 0, ggml_nbytes(new_pool_pos));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // without memory, the shapes depend only on n_tokens
        if (mctx == nullptr) {
            return params.mctx == nullptr && pool_mask->ne[1] == params.ubatch.n_tokens;
        }

        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();
        res &= identity          == (params.ubatch.n_tokens <= 8 && mctx->kpool_identity());
        res &= n_group           == sel_group(params.cparams, params.ubatch);
        // the all-fit graph has no scorer: rebuild when the context crosses the top-k budget, either way
        res &= (allfit_mask != nullptr) == all_fit();

        return res;
    }

    // length of the cell lists in whole flash attention tiles: n_group times one token's selection, which bounds the
    // union of the group's picked blocks plus each token's own tail. a list then takes the same bytes at every group
    // size, so the prompt-size reserve graph covers them all
    static uint32_t n_sel_rows(uint32_t n_sel, uint32_t n_group) {
        return n_group*GGML_PAD(n_sel, 256);
    }

    // tokens per cell list, 0 for the n_kv-wide mask: flash attention reads only the listed rows, so the other
    // sequences of a unified cache cost nothing
    // with few tokens per sequence (decode, drafts) each token has its own list, a prompt shares one list per 8 tokens,
    // the query tile of the flash attention kernels
    // every graph takes the lists, at any cache size: a graph of another shape replaces the reserved allocation, and
    // the growing graphs of a prompt then re-plan it at every ubatch
    static uint32_t sel_group(const llama_cparams & cparams, const llama_ubatch & ubatch) {
        if (!cparams.flash_attn || !cparams.fused_kv_rows || !cparams.fused_top_k_mask) {
            return 0;
        }
        return ubatch.n_tokens <= 8*ubatch.n_seqs_unq && ubatch.n_tokens <= 64 ? 1 : qsa_prompt_group();
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens], or I32 [2, n_tokens] ranges
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member
    ggml_tensor * allfit_mask   = nullptr; // F16/F32 [n_kv, n_tokens] the selection mask when all visible blocks fit, else null

    // Shared chunk views (populated only when LLAMA_QSA_COMPACT_INDEXER=1 splits re-pooling or scoring)
    std::vector<ggml_tensor *> new_flat_chunks;
    std::vector<ggml_tensor *> new_rep_chunks;
    std::vector<ggml_tensor *> new_pos_chunks;
    std::vector<ggml_tensor *> pool_mask_chunks;
    std::vector<ggml_tensor *> tail_idxs_chunks;
    int64_t score_chunk_tok = 0;

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    bool     identity = false;
    bool     allfit_on     = false; // the bypass may be used (env, not training)
    uint32_t allfit_budget = 0;     // blocks the top-k keeps: indexer_top_k / kpool
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
    uint32_t n_group = 0; // see sel_group
};

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// The inputs of the stages of a draft chain. The whole-ubatch inputs are filled as always, this one hands them out: one I32 list with
// everything a stage reads by index, so the device gets one copy and the stages take views of it.
//
// A block of the indexer that a drafted token completes has to be pooled by the stage of that token, not before: its last raw key
// is written there. Each stage pools a fixed number of blocks so that the graph keeps its shape: the first one all that the list of
// the ubatch can hold, the others one. A stage with nothing to pool works on the row of the next stage's token, which is written
// anew before anything reads it. The last stage takes the row of its own token: no stage reads it again, and the caller decodes
// drafted tokens once more after the target has checked them.
class llama_model_qwen4exp::llm_graph_input_mtp_chain : public llm_graph_input_i {
public:
    llm_graph_input_mtp_chain(const llama_mtp_chain * chain, const llm_graph_input_attn_kv * attn, const llm_graph_input_kpool * kp, int64_t n) :
        chain(chain), attn(attn), kp(kp), n(n), n_first(std::max(kp->n_new, 1u)) {}

    int64_t n_slot(int64_t i) const { return i == 0 ? n_first : 1; }

    // offsets into the list of stage i, all in elements
    int64_t o_tok () const { return 0; }
    int64_t o_cell(int64_t i, int64_t k) const { return 1 + 3*i + k; }                             // k: 0 K, 1 V, 2 indexer
    int64_t o_pos (int64_t i) const { return 1 + 3*n + 4*i; }
    int64_t o_tail(int64_t i) const { return 1 + 7*n + (int64_t) (kp->kpool - 1)*i; }
    int64_t o_slot(int64_t i) const { return o_tail(n) + (i == 0 ? 0 : n_first + i - 1)*(kp->kpool + 5); } // members, rep, 4 positions
    int64_t n_list() const { return o_slot(n - 1) + n_slot(n - 1)*(kp->kpool + 5); }

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch->n_tokens == n && ubatch->n_pos == 4 && ubatch->token);
        const int64_t kpool = kp->kpool;

        const auto host = [](const ggml_tensor * t) {
            GGML_ASSERT(t->buffer && ggml_backend_buffer_is_host(t->buffer));
            return t->data;
        };
        const int64_t * cells[3] = { (const int64_t *) host(attn->self_k_idxs), (const int64_t *) host(attn->self_v_idxs), (const int64_t *) host(kp->k_idxs) };
        const int32_t * tail = (const int32_t *) host(kp->tail_idxs);
        const int32_t * nidx = (const int32_t *) host(kp->new_pool_idxs);
        const int64_t * nrep = (const int64_t *) host(kp->new_pool_rep);
        const int32_t * npos = (const int32_t *) host(kp->new_pool_pos);

        data.assign(n_list(), 0);
        data[o_tok()] = ubatch->token[0];
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t k = 0; k < 3; ++k) {
                data[o_cell(i, k)] = (int32_t) cells[k][i];
            }
            for (int64_t j = 0; j < 4; ++j) {
                data[o_pos(i) + j] = ubatch->pos[j*n + i];
            }
            std::copy(tail + i*(kpool - 1), tail + (i + 1)*(kpool - 1), data.begin() + o_tail(i));

            const int32_t own = (int32_t) cells[2][std::min(i + 1, n - 1)];
            const int64_t m   = n_slot(i);
            std::fill_n(data.begin() + o_slot(i), m*(kpool + 1), own);
        }
        int64_t n_at_first = 0;
        for (int64_t e = 0; e < (int64_t) kp->n_new; ++e) {
            const int64_t * at = std::find(cells[2], cells[2] + n, nrep[e]);
            const int64_t   i  = at == cells[2] + n ? 0 : at - cells[2];
            const int64_t   m  = n_slot(i);
            const int64_t   j  = i == 0 ? n_at_first++ : 0;
            int32_t * d = data.data() + o_slot(i);
            std::copy(nidx + e*kpool, nidx + (e + 1)*kpool, d + j*kpool);
            d[m*kpool + j] = (int32_t) nrep[e];
            for (int64_t k = 0; k < 4; ++k) {
                d[m*(kpool + 1) + k*m + j] = npos[k*kp->new_pool_rep->ne[0] + e];
            }
        }
        ggml_backend_tensor_set(list, data.data(), 0, data.size()*sizeof(int32_t));

        GGML_ASSERT(chain->noise.empty() || (int64_t) chain->noise.size() == ggml_nelements(noise));
        zero.assign(ggml_nelements(noise), 0.0f);
        ggml_backend_tensor_set(noise, chain->noise.empty() ? zero.data() : chain->noise.data(), 0, ggml_nbytes(noise));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // the k-pool input has the same number of blocks to pool, see llm_graph_input_kpool::can_reuse
        return params.cparams.mtp_chain == chain && params.ubatch.n_tokens == n;
    }

    ggml_tensor * list  = nullptr; // I32 [n_list]
    ggml_tensor * noise = nullptr; // F32 [n_cand, n]

    const llama_mtp_chain *         chain;
    const llm_graph_input_attn_kv * attn;
    const llm_graph_input_kpool *   kp;
    const int64_t n;
    const int64_t n_first;
    std::vector<int32_t> data;
    std::vector<float>   zero;
};

void llama_model_qwen4exp::graph_mtp::build_chain(const llm_graph_params & params) {
    const auto &  chain  = *cparams.mtp_chain;
    const int64_t n_cand = llama_mtp_chain::n_cand;
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int     il     = hparams.n_layer();

    GGML_ASSERT(ubatch.token && ubatch.n_seqs_unq == 1 && n_outputs == n_tokens && n_tokens <= llama_mtp_chain::n_max);

    ggml_tensor * output_w = model.output ? model.output : cparams.output_tgt;

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());
    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);
    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());
    GGML_ASSERT(inp->h_rows == nullptr);
    ggml_tensor * h      = inp->h;
    ggml_tensor * tokens = inp->tokens;
    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    auto * attn = inp_hyb->get_attn();
    auto * kp   = build_inp_kpool(mctx_hyb);
    GGML_ASSERT(kp->pool_mask->ne[1] == n_tokens && kp->n_group <= 1 && kp->new_flat_chunks.empty() && kp->score_chunk_tok == 0);

    // filled for the whole ubatch and read on the host by the chain input: a view keeps each one allocated
    for (ggml_tensor * t : { tokens, attn->self_k_idxs, attn->self_v_idxs, kp->k_idxs, kp->new_pool_idxs, kp->new_pool_rep, kp->new_pool_pos }) {
        ggml_build_forward_expand(gf, ggml_view_1d(ctx0, t, ggml_nelements(t), 0));
    }

    auto inp_chain = std::make_unique<llm_graph_input_mtp_chain>(&chain, attn, kp, n_tokens);
    inp_chain->list  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, inp_chain->n_list());
    inp_chain->noise = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_cand, n_tokens);
    ggml_set_input(inp_chain->list);
    ggml_set_input(inp_chain->noise);
    cb(inp_chain->list,  "mtp_chain_list",  -1);
    cb(inp_chain->noise, "mtp_chain_noise", -1);
    const auto * ic = static_cast<const llm_graph_input_mtp_chain *>(res->add_input(std::move(inp_chain)));

    // copies on the device: a view of a host input would be an upload of its own for every stage
    const auto on_device = [&](ggml_tensor * t) {
        t = ggml_cont(ctx0, t);
        ggml_build_forward_expand(gf, t);
        return t;
    };
    ggml_tensor * list    = on_device(ic->list);
    ggml_tensor * noise   = on_device(ic->noise);
    ggml_tensor * mask    = on_device(kp->pool_mask);
    ggml_tensor * allfit  = kp->allfit_mask ? on_device(kp->allfit_mask) : nullptr;

    const auto ints = [&](int64_t n, int64_t offs) { return ggml_view_1d(ctx0, list, n, offs*sizeof(int32_t)); };
    const auto row  = [&](ggml_tensor * t, int64_t i) { return ggml_view_2d(ctx0, t, t->ne[0], 1, t->nb[1], i*t->nb[1]); };

    llm_graph_params sp = params;
    sp.ubatch.n_tokens     = 1;
    sp.ubatch.n_seq_tokens = 1;
    sp.ubatch.n_seqs       = 1;
    sp.n_outputs           = 1;

    ggml_tensor * id = ints(1, ic->o_tok());
    h = row(h, 0);

    for (int64_t i = 0; i < n_tokens; ++i) {
        graph_mtp stage(sp, no_build{});

        llm_graph_input_attn_kv s_attn = *attn;
        s_attn.self_k_idxs = ints(1, ic->o_cell(i, 0));
        s_attn.self_v_idxs = ints(1, ic->o_cell(i, 1));

        const int64_t kpool = kp->kpool;
        const int64_t m     = ic->n_slot(i);
        llm_graph_input_kpool s_kp = *kp;
        s_kp.n_new         = m;
        s_kp.k_idxs        = ints(1, ic->o_cell(i, 2));
        s_kp.tail_idxs     = ggml_reshape_2d(ctx0, ints(kpool - 1, ic->o_tail(i)), kpool - 1, 1);
        s_kp.pool_mask     = row(mask, i);
        s_kp.allfit_mask   = allfit ? row(allfit, i) : nullptr;
        s_kp.new_pool_idxs = nullptr;
        s_kp.new_pool_flat = ints(m*kpool, ic->o_slot(i));
        s_kp.new_pool_rep  = ints(m,       ic->o_slot(i) + m*kpool);
        s_kp.new_pool_pos  = ints(4*m,     ic->o_slot(i) + m*(kpool + 1));

        ggml_tensor * tok_embd = ggml_get_rows(ctx0, chain.tok_embd, id);
        cb(tok_embd, "mtp_tok_embd", il);

        ggml_tensor * res_hc = stage.build_block(&s_attn, mctx_hyb, &s_kp, tok_embd, h, ints(4, ic->o_pos(i)), false);
        h = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, 1);
        ggml_build_forward_expand(gf, h);

        ggml_tensor * cur = stage.build_head_input(h);

        const bool sub = chain.ids != nullptr && !cparams.draft_head_full;
        ggml_tensor * logits = sub ? stage.build_draft_head_rows(output_w, stage.build_hadamard_input(output_w, cur)) : stage.build_lora_mm(output_w, cur);
        cb(logits, "result_output", -1);

        ggml_tensor * top  = ggml_top_k(ctx0, ggml_reshape_1d(ctx0, logits, ggml_nelements(logits)), n_cand);
        ggml_tensor * vals = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, logits, 1, ggml_nelements(logits)), top); // [1, n_cand]
        ggml_tensor * cand = sub ? ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, chain.ids, 1, ggml_nelements(chain.ids)), top) :
                                   ggml_reshape_2d(ctx0, top, 1, n_cand);
        ggml_tensor * best = ggml_argmax(ctx0, ggml_add(ctx0, ggml_reshape_2d(ctx0, vals, n_cand, 1), row(noise, i))); // I32 [1]
        id = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, cand, best), 1);

        const auto out = [&](ggml_tensor * t, std::vector<ggml_tensor *> & to, const char * name) {
            cb(t, name, -1);
            ggml_set_output(t);
            ggml_build_forward_expand(gf, t);
            to.push_back(t);
        };
        out(vals, res->t_chain_logits, "mtp_chain_logits");
        out(cand, res->t_chain_cand,   "mtp_chain_cand");
        out(id,   res->t_chain_id,     "mtp_chain_id");
    }

    // each stage registered its own parameters
    res->set_params(params);
}
// SPDX-SnippetEnd

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    const bool compact_idx = qsa_compact_indexer_enabled();

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask  = compact_idx || qsa_prompt_range(model, n_tokens)
        ? ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 2, n_tokens)
        : ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->identity = n_tokens <= 8 && mctx_hyb->kpool_identity();

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;
    inp->n_group = llm_graph_input_kpool::sel_group(cparams, ubatch);

    const uint32_t n_new_t = std::max(inp->n_new, 1u);
    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_new_t);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*n_new_t);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_new_t);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_new_t);
    ggml_set_input(inp->new_pool_pos);
    if (inp->n_new == 0) {
        for (ggml_tensor * t : { inp->new_pool_idxs, inp->new_pool_rep, inp->new_pool_pos }) {
            ggml_build_forward_expand(gf, ggml_view_1d(ctx0, t, ggml_nelements(t), 0));
        }
    }

    if (compact_idx) {
        const int64_t n_new_i64 = (int64_t) inp->n_new;
        const int64_t c_new     = qsa_new_pool_chunk(n_new_i64);
        if (c_new < n_new_i64) {
            for (int64_t p0 = 0; p0 < n_new_i64; p0 += c_new) {
                const int64_t cn = std::min(c_new, n_new_i64 - p0);
                inp->new_flat_chunks.push_back(ggml_view_1d(ctx0, inp->new_pool_flat,
                        (int64_t) kpool*cn, (size_t) p0*kpool*ggml_type_size(GGML_TYPE_I32)));
                inp->new_rep_chunks.push_back(ggml_view_1d(ctx0, inp->new_pool_rep,
                        cn, (size_t) p0*ggml_type_size(GGML_TYPE_I64)));
                ggml_tensor * pos_v = ggml_view_2d(ctx0, inp->new_pool_pos,
                        cn, 4, (size_t) n_new_i64*ggml_type_size(GGML_TYPE_I32),
                        (size_t) p0*ggml_type_size(GGML_TYPE_I32));
                inp->new_pos_chunks.push_back(ggml_reshape_1d(ctx0, ggml_cont(ctx0, pos_v), 4*cn));
            }
        }

        if (inp->n_group > 0 || cparams.fused_top_k_mask) {
            const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
            int64_t out_bytes = 0;
            if (inp->n_group > 0) {
                const int64_t n_grp = (n_tokens + (int64_t) inp->n_group - 1) / (int64_t) inp->n_group;
                const int64_t n_res = llm_graph_input_kpool::n_sel_rows(inp->n_sel, inp->n_group);
                out_bytes = n_res * n_grp * ((int64_t) sizeof(int32_t) + (int64_t) inp->n_group * (int64_t) ggml_type_size(type_mask));
            } else {
                out_bytes = (int64_t) inp->n_kv * n_tokens * (int64_t) ggml_type_size(type_mask);
                if (qsa_use_bit_mask(cparams, n_tokens, inp->n_kv)) {
                    out_bytes = (int64_t) inp->n_kv / 8 * n_tokens;
                }
            }
            const int64_t c_tok = qsa_score_chunk_tokens((int64_t) n_pool, n_tokens, (int64_t) inp->n_group, out_bytes);
            if (c_tok < n_tokens) {
                inp->score_chunk_tok = c_tok;
                for (int64_t t0 = 0; t0 < n_tokens; t0 += c_tok) {
                    const int64_t nt = std::min(c_tok, n_tokens - t0);
                    inp->pool_mask_chunks.push_back(ggml_view_2d(ctx0, inp->pool_mask,
                            inp->pool_mask->ne[0], nt, inp->pool_mask->nb[1], (size_t) t0*inp->pool_mask->nb[1]));
                    inp->tail_idxs_chunks.push_back(ggml_view_2d(ctx0, inp->tail_idxs,
                            inp->tail_idxs->ne[0], nt, inp->tail_idxs->nb[1], (size_t) t0*inp->tail_idxs->nb[1]));
                }
            }
        }
    }

    // when no token of the ubatch sees more complete blocks than the top-k keeps, the selection is every visible block
    // whatever the scores: the QSA layers then skip the indexer query, scores and top-k and share one mask set on the host
    // off when the model is split by tensor or row across devices: there the host mask changed the greedy text on
    // 2 GPUs and cost decode speed; -sm layer and a single device keep it
    const bool split_rows = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || model.split_mode() == LLAMA_SPLIT_MODE_ROW;
    inp->allfit_on     = qsa_allfit_env() && !cparams.training && !split_rows && n_tokens <= (int64_t) qsa_allfit_max_tokens(model);
    if (!qsa_compact_allfit_env()) {
        inp->allfit_on     = inp->allfit_on && !compact_idx;
    }
    inp->allfit_budget = hparams.indexer_top_k / kpool;
    if (inp->all_fit()) {
        // flash attention requires an f16 mask, as in build_qsa_sel
        const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
        inp->allfit_mask = ggml_new_tensor_2d(ctx0, type_mask, inp->n_kv, n_tokens);
        ggml_set_input(inp->allfit_mask);
        ggml_set_name(inp->allfit_mask, "qsa_allfit_mask");

        // nothing reads the scorer inputs now, but set_input fills them all: a view keeps each one a node source,
        // the only place the graph allocator looks for an input that grew with the cache (see build_layer_kv_only)
        for (ggml_tensor * t : { inp->pool_cells, inp->pool_idxs, inp->pool_mask, inp->tail_idxs }) {
            ggml_build_forward_expand(gf, ggml_view_1d(ctx0, t, ggml_nelements(t), 0));
        }
    }

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// same inputs without memory: one block per kpool tokens, new_pool_pos holds the position of each block
llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool_no_mem() {
    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = std::max<uint32_t>(n_tokens / kpool, 1);

    auto inp = std::make_unique<llm_graph_input_kpool>(nullptr, kpool);

    inp->pool_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask    = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_pool);
    for (ggml_tensor * t : { inp->pool_idxs, inp->pool_mask, inp->tail_idxs, inp->new_pool_pos }) {
        ggml_set_input(t);
        ggml_build_forward_expand(gf, t);
    }

    // padded as build_attn_inp_no_cache() does, the padded cells are never selected
    inp->n_kv  = GGML_PAD(n_tokens, 256);
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// the cells that ggml_top_k_mask keeps, as one list per group of n_group rows for ggml_flash_attn_ext_rows
// internal op "ggml_internal_top_k_rows", see ggml_compute_forward_top_k_rows in ggml-cpu/ops.cpp
//
// top_k, score, blocks, extra: as in ggml_top_k_mask
// type I32: [n_res, ceil(ne1/n_group), ne2, ne3] the cells of the picks that are live in any row of the group, in pick
//           order, then the extra cells of each row of the group, then padding. dead picks, cells out of [0, n_kv)
//           and the padding are -1
// F16, F32: [n_res, ceil(ne1/n_group)*n_group, ne2, ne3] the mask of each row over its group's list: 0 where the entry
//           is a cell of a live pick of the row or one of its own extra cells, else -inf. the rows past ne1 that
//           complete the last group are -inf
// a cell that is listed twice is attended twice, the picks and the extra cells of a row must not overlap
static ggml_tensor * qsa_top_k_rows(
        ggml_context * ctx,
         ggml_tensor * top_k,
         ggml_tensor * score,
         ggml_tensor * blocks,
         ggml_tensor * extra,
             int64_t   n_kv,
             int64_t   n_res,
             int64_t   n_group,
           ggml_type   type) {
    GGML_ASSERT(type == GGML_TYPE_I32 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32 && score->type == GGML_TYPE_F32);
    GGML_ASSERT(blocks->type == GGML_TYPE_I32 && extra->type == GGML_TYPE_I32);
    GGML_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    GGML_ASSERT(extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]);
    GGML_ASSERT(blocks->ne[1] == score->ne[0] && blocks->ne[2] == 1 && blocks->ne[3] == 1);
    GGML_ASSERT(n_kv > 0 && n_kv <= INT32_MAX);
    // a group marks its rows in the bits of one 32-bit word per pick
    GGML_ASSERT(n_group >= 1 && n_group <= 32);
    GGML_ASSERT(n_res >= std::min(blocks->ne[1], n_group*top_k->ne[0])*blocks->ne[0] + n_group*extra->ne[0]);

    const int64_t n_grp1 = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t ne1    = type == GGML_TYPE_I32 ? n_grp1 : n_grp1*n_group;

    ggml_tensor * args[] = { top_k, score, blocks, extra };
    ggml_tensor * res = ggml_custom_4d(ctx, type, n_res, ne1, top_k->ne[2], top_k->ne[3], args, 4,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));

    return res;
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
// returns the selection mask over the n_kv cells, or with row lists (inp_kpool->n_group > 0) the mask of each row
// over its group's list, and sets *sel_rows to the lists
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor **                          sel_rows,
        int                                     il,
        bool                                    writes_only) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // the indexer keys, scores and selection are F32: the top-k block choice is discrete
    qwen4exp_compute_type ct(ctx0, GGML_TYPE_F32);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    // in place there is no second slot: the pooled key replaces the raw key of the block's last member below
    const bool inplace = hparams.indexer_kpool_row == 1;

    ggml_tensor * packed = nullptr;
    if (inplace) {
        packed = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    } else {
        ggml_tensor * pzero = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
        packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    }
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    auto build_repool_chunk = [&](ggml_tensor * flat_idxs, ggml_tensor * rep_idxs, ggml_tensor * pos_idxs, int64_t cn) {
        ggml_tensor * rows = kpool_cache.gather_key_gate(flat_idxs);
        rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, cn);

        // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
        ggml_tensor * pooled_new = nullptr;
        for (int64_t i = 0; i < kpool; ++i) {
            ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, cn, rows->nb[2], i*rows->nb[1]);
            pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
        }
        pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
        pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

        pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, cn);
        pooled_new = build_rope(pooled_new, pos_idxs, il);
        pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, cn);
        cb(pooled_new, "indexer_pool_k_new", il);

        // scatter the fresh pooled keys into their rep rows
        ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, rep_idxs));
    };

    if (n_new == 0) {
        // in place with a full cache and no block to complete: nothing to pool, build_inp_kpool keeps the inputs allocated
        GGML_ASSERT(inplace);
    } else if (!inp_kpool->new_flat_chunks.empty()) {
        for (size_t ic = 0; ic < inp_kpool->new_flat_chunks.size(); ++ic) {
            build_repool_chunk(inp_kpool->new_flat_chunks[ic], inp_kpool->new_rep_chunks[ic],
                    inp_kpool->new_pos_chunks[ic], inp_kpool->new_rep_chunks[ic]->ne[0]);
        }
    } else {
        build_repool_chunk(inp_kpool->new_pool_flat, inp_kpool->new_pool_rep, inp_kpool->new_pool_pos, n_new);
    }

    if (writes_only) {
        return nullptr;
    }
    // every visible block fits the top-k: the scored path below would keep them all, set_input built that mask
    if (inp_kpool->allfit_mask) {
        return inp_kpool->allfit_mask;
    }

    // gather all n_pool pooled keys by cell: the older pools come from the rows earlier ubatches wrote
    ggml_tensor * pooled = inp_kpool->identity ?
        kpool_cache.view_pooled(n_pool, kpool) :
        ggml_reshape_3d(ctx0, kpool_cache.gather_pooled(inp_kpool->pool_cells), idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);

    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, sel_rows, il);
}

// same as build_qsa_sel, without memory: the ubatch holds the whole sequence
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel_no_mem(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_mask->ne[0];

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // zero rows up to the n_kv sentinel of the padded blocks
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_pad(ctx0, k_raw, 0, inp_kpool->n_kv + 1 - n_tokens, 0, 0);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * rows = ggml_get_rows(ctx0, k_raw, ggml_reshape_1d(ctx0, inp_kpool->pool_idxs, kpool*n_pool));
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_pool);

    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_pool, rows->nb[2], i*rows->nb[1]);
        pooled = pooled ? ggml_add(ctx0, pooled, slice) : ggml_cont(ctx0, slice);
    }
    pooled = ggml_scale(ctx0, pooled, 1.0f/(float) kpool);
    pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    pooled = build_rope(pooled, inp_kpool->new_pool_pos, il);
    cb(pooled, "indexer_k", il);

    // n_group is 0 without memory, so there are no row lists
    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, nullptr, il);
}

// score the pooled keys [idx_dim, 1, n_pool], keep the top blocks and the tail
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_mask(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           pooled,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        ggml_tensor **          sel_rows,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = pooled->ne[2];

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
    const bool bits = inp_kpool->mctx && inp_kpool->n_group == 0 && qsa_use_bit_mask(cparams, n_tokens, inp_kpool->n_kv);

    if (inp_kpool->score_chunk_tok > 0 && inp_kpool->score_chunk_tok < n_tokens &&
            (inp_kpool->n_group > 0 || cparams.fused_top_k_mask)) {
        auto concat_dim1_tree = [&](std::vector<ggml_tensor *> chunks) -> ggml_tensor * {
            GGML_ASSERT(!chunks.empty());
            while (chunks.size() > 1) {
                std::vector<ggml_tensor *> next;
                next.reserve((chunks.size() + 1) / 2);
                for (size_t i = 0; i < chunks.size(); i += 2) {
                    if (i + 1 < chunks.size()) {
                        ggml_tensor * merged = ggml_concat(ctx0, chunks[i], chunks[i + 1], 1);
                        ggml_build_forward_expand(gf, merged);
                        next.push_back(merged);
                    } else {
                        next.push_back(chunks[i]);
                    }
                }
                chunks = std::move(next);
            }
            return chunks[0];
        };

        const int64_t c_tok = inp_kpool->score_chunk_tok;
        if (inp_kpool->n_group > 0) {
            GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

            const int64_t n_group = inp_kpool->n_group;
            const int64_t n_res   = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group);

            std::vector<ggml_tensor *> sr_chunks;
            std::vector<ggml_tensor *> sl_chunks;
            sr_chunks.reserve(inp_kpool->pool_mask_chunks.size());
            sl_chunks.reserve(inp_kpool->pool_mask_chunks.size());

            for (size_t ic = 0; ic < inp_kpool->pool_mask_chunks.size(); ++ic) {
                const int64_t t0 = (int64_t) ic * c_tok;
                const int64_t nt = std::min(c_tok, n_tokens - t0);

                ggml_tensor * q_c     = ggml_view_3d(ctx0, q, idx_dim, n_idx_h, nt, q->nb[1], q->nb[2], (size_t) t0*q->nb[2]);
                ggml_tensor * w_c     = ggml_view_2d(ctx0, weights, n_idx_h, nt, weights->nb[1], (size_t) t0*weights->nb[1]);
                ggml_tensor * score_c = ggml_lightning_indexer(ctx0, q_c, pooled, w_c, inp_kpool->pool_mask_chunks[ic]);
                ggml_tensor * top_k_c = ggml_top_k(ctx0, score_c, n_top_pool);

                ggml_tensor * sr_c = qsa_top_k_rows(ctx0, top_k_c, score_c, inp_kpool->pool_idxs, inp_kpool->tail_idxs_chunks[ic],
                        inp_kpool->n_kv, n_res, n_group, GGML_TYPE_I32);
                ggml_tensor * sl_c = qsa_top_k_rows(ctx0, top_k_c, score_c, inp_kpool->pool_idxs, inp_kpool->tail_idxs_chunks[ic],
                        inp_kpool->n_kv, n_res, n_group, type_mask);

                res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sr_c, il});
                res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sl_c, il});

                // expand both consumers inside the loop so score_c and top_k_c are freed before the next chunk
                ggml_build_forward_expand(gf, sr_c);
                ggml_build_forward_expand(gf, sl_c);

                sr_chunks.push_back(sr_c);
                sl_chunks.push_back(sl_c);
            }

            *sel_rows = concat_dim1_tree(std::move(sr_chunks));
            cb(*sel_rows, "indexer_sel_rows", il);

            ggml_tensor * sel = concat_dim1_tree(std::move(sl_chunks));
            cb(sel, "indexer_sel", il);

            return sel;
        }

        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        std::vector<ggml_tensor *> sel_chunks;
        sel_chunks.reserve(inp_kpool->pool_mask_chunks.size());

        for (size_t ic = 0; ic < inp_kpool->pool_mask_chunks.size(); ++ic) {
            const int64_t t0 = (int64_t) ic * c_tok;
            const int64_t nt = std::min(c_tok, n_tokens - t0);

            ggml_tensor * q_c     = ggml_view_3d(ctx0, q, idx_dim, n_idx_h, nt, q->nb[1], q->nb[2], (size_t) t0*q->nb[2]);
            ggml_tensor * w_c     = ggml_view_2d(ctx0, weights, n_idx_h, nt, weights->nb[1], (size_t) t0*weights->nb[1]);
            ggml_tensor * score_c = ggml_lightning_indexer(ctx0, q_c, pooled, w_c, inp_kpool->pool_mask_chunks[ic]);
            ggml_tensor * top_k_c = ggml_top_k(ctx0, score_c, n_top_pool);
            ggml_tensor * sel_c   = ggml_top_k_mask(ctx0, keep, top_k_c, score_c, inp_kpool->pool_idxs, inp_kpool->tail_idxs_chunks[ic]);

            if (bits) { // the fp16 mask above is not part of the graph then
                sel_c = ggml_top_k_mask_bits(ctx0, inp_kpool->n_kv, top_k_c, score_c, inp_kpool->pool_idxs, inp_kpool->tail_idxs_chunks[ic]);
                res->add_fused_node({LLM_FUSED_OP_QSA_BIT_MASK, sel_c, il});
            } else
            res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel_c, il});
            ggml_build_forward_expand(gf, sel_c);
            sel_chunks.push_back(sel_c);
        }

        ggml_tensor * sel = concat_dim1_tree(std::move(sel_chunks));
        cb(sel, "indexer_sel", il);

        return sel;
    }

    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    cb(score, "indexer_score", il);

    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (inp_kpool->n_group > 0) {
        GGML_ASSERT(sel_rows != nullptr);
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        const int64_t n_group = inp_kpool->n_group;
        const int64_t n_res   = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group);

        *sel_rows = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, GGML_TYPE_I32); // [n_res, n_groups]
        cb(*sel_rows, "indexer_sel_rows", il);

        ggml_tensor * sel = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, type_mask); // [n_res, n_groups*n_group]
        cb(sel, "indexer_sel", il);

        // probed with the row-list attention: a backend without the op keeps the mask path
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, *sel_rows, il});
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sel,       il});

        return sel;
    }

    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        if (bits) {
            ggml_tensor * sel = ggml_top_k_mask_bits(ctx0, inp_kpool->n_kv, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv/32, n_tokens]
            res->add_fused_node({LLM_FUSED_OP_QSA_BIT_MASK, sel, il});
            cb(sel, "indexer_sel", il);

            return sel;
        }

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        ggml_tensor *             sel_rows,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // the attention reads Q as F32, as in build_attn
    if (q_cur->type == GGML_TYPE_BF16) {
        q_cur = ggml_cast(ctx0, q_cur, GGML_TYPE_F32);
    }

    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    // K/V in a file: finish the selection on the device before cpy_k/cpy_v so store + host gather stay in one CPU split
    // else these nodes would stand between the rope of k and its store, which the CUDA backend runs as one kernel
    // Only with LLAMA_QSA_SELECT_LATE=1: the late selection makes the compute buffer larger, and next to an expert cache that is memory
    // for experts: Qwen4 35B wrote 1 to 2% slower after a 16K prompt on an RTX 4090 and an RTX 3090.
    static const char * LLAMA_QSA_SELECT_LATE = getenv("LLAMA_QSA_SELECT_LATE");
    const bool late = LLAMA_QSA_SELECT_LATE != nullptr && atoi(LLAMA_QSA_SELECT_LATE) != 0;
    if (sel_rows && (!late || !cparams.kv_offload_dir.empty())) {
        ggml_build_forward_expand(gf, sel_rows);
        ggml_build_forward_expand(gf, sel);
    }

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = nullptr;
    if (sel_rows) {
        // one slice per group of tokens over the group's list of cells, K/V are shared by the slices
        const int64_t n_group  = sel->ne[1]/sel_rows->ne[1];
        const int64_t n_tokens = q->ne[2];
        GGML_ASSERT(k->ne[3] == 1 && sel->ne[1] == n_group*sel_rows->ne[1]);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], n_group, 1, sel_rows->ne[1]);
        cb(sel, "kq_mask_qsa", il);

        // pad the queries to whole groups, the padding rows see no cells and are dropped
        // decode pads by 0 rows: every graph then has the nodes of the reserved prompt graph and reuses its allocation,
        // where a view of q in place of the pad would let q's memory be reused before the attention reads it
        q = ggml_pad(ctx0, q, 0, 0, n_group*sel_rows->ne[1] - n_tokens, 0);
        cb(q, "q_qsa", il);

        cur = build_attn_mha(q, k, v, sel, sel_rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
        cur = ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[1], 0);
    } else {
        // the selection replaces the kq_mask: split it into the streams of the K view
        const int64_t n_stream = k->ne[3];
        const bool bits = sel->type == GGML_TYPE_I32; // [n_kv/32, n_tokens], see ggml_top_k_mask_bits
        if (bits) {
            GGML_ASSERT(32*sel->ne[0] == k->ne[2] && n_stream == 1);
        } else
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        cur = build_attn_mha(q, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
        if (bits) {
            res->add_fused_node({LLM_FUSED_OP_QSA_BIT_MASK, cur, il});
        }
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * sel_rows = nullptr;
    ggml_tensor * sel = nullptr;
    if (qsa) {
        sel = mctx_hyb ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, &sel_rows, il) : build_qsa_sel_no_mem(inp_kpool, cur, inp_pos, il);
    }

    // Each query head packs the query and gate together.
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (inp == nullptr) {
        // no memory: the selection is the mask over the tokens of the ubatch, padded to n_kv
        GGML_ASSERT(sel != nullptr);
        const int64_t n_kv_pad = sel->ne[0] - Kcur->ne[2];
        Kcur = ggml_pad(ctx0, Kcur, 0, 0, n_kv_pad, 0);
        Vcur = ggml_pad(ctx0, Vcur, 0, 0, n_kv_pad, 0);
        cur = build_attn_mha(Qcur, Kcur, Vcur, sel, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
    } else if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, sel_rows, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = build_mul_act(cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

void llama_model_qwen4exp::graph::build_layer_kv_only(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(!cparams.training);

    // as in build_layer_attn; the indexer query, scores and top-k feed only the attention, so only its cache writes are built
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;
    if (qsa) {
        ggml_tensor * sel_rows = nullptr;
        build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, &sel_rows, il, /*writes_only*/ true);

        // nothing reads these k-pool inputs without the scores, but set_input fills them all: a view keeps each one a node
        // source, the only place the graph allocator looks for an input that grew with the cache since the last graph
        for (ggml_tensor * t : { inp_kpool->pool_cells, inp_kpool->pool_idxs, inp_kpool->pool_mask, inp_kpool->tail_idxs }) {
            ggml_build_forward_expand(gf, ggml_view_1d(ctx0, t, ggml_nelements(t), 0));
        }
    }

    // the K and V rows of build_layer_attn (build_qkv there; a fused QKV tensor is only projected whole)
    ggml_tensor * Kcur = nullptr;
    ggml_tensor * Vcur = nullptr;
    if (model.layers[il].wqkv) {
        auto [Qcur_full, Kqkv, Vqkv] = build_qkv(model.layers[il], cur,
                n_embd_head * 2, n_head,
                n_embd_head,     n_head_kv,
                n_embd_head,     n_head_kv,
                il, false);
        GGML_UNUSED(Qcur_full);
        Kcur = Kqkv;
        Vcur = Vqkv;
    } else {
        Kcur = build_lora_mm(model.layers[il].wk, cur);
        Vcur = build_lora_mm(model.layers[il].wv, cur);
    }
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // stored as build_attn_qsa (QSA) or llm_graph_context::build_attn (dense) store them
    if (inp->self_k_rot[il]) {
        Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp->self_k_rot[il]);
    }
    if (inp->self_v_rot[il]) {
        Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp->self_v_rot[il]);
    }

    const auto * mctx_cur = inp->mctx;

    // the QSA path stores without the cache scales
    if (!qsa) {
        if (ggml_tensor * scale = mctx_cur->get_k_scale(il)) {
            Kcur = ggml_div(ctx0, Kcur, scale);
        }
        if (ggml_tensor * scale = mctx_cur->get_v_scale(il)) {
            Vcur = ggml_div(ctx0, Vcur, scale);
        }
    }

    ggml_build_forward_expand(gf, Vcur);
    ggml_build_forward_expand(gf, Kcur);

    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp ? inp->mctx : nullptr;

    // without memory, the ubatch is one sequence that starts from a zero state
    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(!inp || ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, n_seq_tokens, n_seqs, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    // beta and alpha stay F32: the delta net reads F32 gates
    const ggml_type act_type = ggml_get_compute_type(ctx0);
    ggml_set_compute_type(ctx0, GGML_TYPE_F32);

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur ? mctx_cur->get_r_l(il) : nullptr;
    ggml_tensor * ssm_states_all  = mctx_cur ? mctx_cur->get_s_l(il) : nullptr;

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    // gather the state first, so the conv state store directly precedes the conv (fused as one Metal kernel)
    ggml_tensor * state = nullptr;
    if (inp) {
        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    } else {
        state = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hparams.n_embd_s()*n_seqs), 0.0f);
    }
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (inp) {
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else {
        output = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state).first;
    }

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    ggml_set_compute_type(ctx0, act_type);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // the FFN writes the type of the streams: F32 once get_rows has cropped the BF16 residual
    qwen4exp_compute_type ct(ctx0, cur->type);

    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        // float experts (the BF16 MTP layer of NVFP4 files) and experts in host memory write F32, also with BF16 activations
        cur = build_add_act(moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

// the ple_n_heads rows of one token, prev = the n_gram - 1 tokens before it, oldest first
static void qwen4exp_ple_rows(const llama_hparams & hparams, llama_token token, const llama_token * prev, int32_t * rows) {
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;

    // an EOS in the window resets everything at or before it
    // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
    // the EOS of the token itself does not cut its own context, as in the reference
    uint64_t mixed = (uint64_t) token * hparams.ple_layer_multipliers[0];
    bool cut = false;
    for (int64_t s = 1; s < n_gram; ++s) {
        // predecessor s positions back
        const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[n_gram - 1 - s];
        cut = cut || t < 0 || t == eos;
        mixed ^= (uint64_t) (cut ? eos : (int64_t) t) * hparams.ple_layer_multipliers[s];
        const int64_t base = (s - 1) * per_gram;
        for (int64_t g = 0; g < per_gram; ++g) {
            rows[base + g] = (int32_t) (mixed % hparams.ple_head_vocab_sizes[base + g] + hparams.ple_head_offsets[base + g]);
        }
    }
}

std::vector<int32_t> llama_model_qwen4exp::rows_ahead_ids(const llama_token * tokens, size_t n_tokens, size_t n_prev) const {
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    const size_t n_ctx = hparams.ple_ngram_size - 1;

    std::vector<llama_token> toks(n_ctx, LLAMA_TOKEN_NULL);
    for (size_t i = 0; i < n_tokens; ++i) {
        toks.push_back(tokens[i] == LLAMA_TOKEN_NULL ? img_tok : tokens[i]);
    }

    std::vector<int32_t> rows((n_tokens - n_prev)*hparams.ple_n_heads);
    for (size_t i = n_prev; i < n_tokens; ++i) {
        qwen4exp_ple_rows(hparams, toks[i + n_ctx], toks.data() + i, rows.data() + (i - n_prev)*hparams.ple_n_heads);
    }
    return rows;
}

std::vector<int32_t> llama_model_qwen4exp::lookahead_rows(const llama_token * tokens, size_t n_tokens, size_t n_prev) const {
    std::vector<int32_t> rows = rows_ahead_ids(tokens, n_tokens, n_prev);
    if (per_layer_tok_embd->ne[0] == 2*hparams.ple_head_dim) {
        for (int32_t & row : rows) {
            row >>= 1; // row-paired table
        }
    }
    return rows;
}

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = params.mctx ? static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn() : nullptr;
        return ahead == nullptr && rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]
    ggml_tensor * sel  = nullptr;   // I32 [ple_n_heads * n_tokens], row-paired table only

    // llama_rows_ahead: the rows themselves are the input, in this slot
    llama_rows_ahead *       ahead = nullptr;
    llama_rows_ahead::slot * slot  = nullptr;

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok), or in the ubatch if there is no memory
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    if (mctx) {
        // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
        mctx->get_prev_tokens(*ubatch, n_prev, prev);
    } else {
        // the ubatch holds the whole sequences, in order
        prev.assign(n_tokens*n_prev, LLAMA_TOKEN_NULL);
        std::map<llama_seq_id, std::vector<llama_token>> hist;
        for (int64_t i = 0; i < n_tokens; ++i) {
            auto & h = hist[ubatch->seq_id[i][0]];
            std::copy(h.begin(), h.end(), prev.begin() + i*n_prev + (n_prev - (int64_t) h.size()));
            h.push_back(tok_of(i));
            if ((int64_t) h.size() > n_prev) {
                h.erase(h.begin());
            }
        }
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        // prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
        qwen4exp_ple_rows(hparams, tok_of(i), prev.data() + i*n_prev, idx.data() + i*n_heads);
    }

    if (ahead) {
        ahead->finish(slot, llama_rows_ahead::PLE, idx);
        return;
    }

    // row-paired table: gather stored row id/2, then keep half id%2 of each gathered pair
    if (sel) {
        std::vector<int32_t> half(idx.size());
        for (size_t k = 0; k < idx.size(); ++k) {
            half[k] = 2*(int32_t) k + (idx[k] & 1);
            idx[k] >>= 1;
        }
        ggml_backend_tensor_set(sel, half.data(), 0, half.size()*ggml_element_size(sel));
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch && model.lookahead && n_tokens >= 64) {
            // part of a prompt: the rows of most tokens are there already (LLAMA_LAZY_LOOKAHEAD)
            std::vector<int32_t> rest;
            for (int64_t i = 0; i < n_tokens; ++i) {
                if (!model.lookahead->covers(ubatch->seq_id[i][0], ubatch->pos[i])) {
                    rest.insert(rest.end(), idx.begin() + i*n_heads, idx.begin() + (i + 1)*n_heads);
                }
            }
            llama_prefetch_rows(ple, rest.data(), rest.size());
        } else if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    // without memory, the history is zero
    if (inp == nullptr) {
        ggml_tensor * state = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, x->type, state_cols, channels, x->ne[2]), 0.0f);
        return ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);
    }

    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    // a BF16 input reads a BF16 copy of the F32 conv state
    if (state->type != x->type) {
        state = ggml_cast(ctx0, state, x->type);
    }

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb ? mctx_hyb->get_attn() : nullptr);

    ggml_tensor * ahead_emb = nullptr;
    if (rows_ahead != nullptr) {
        ple_inp->slot = rows_ahead->acquire(ubatch);
        ahead_emb = rows_ahead->input(ctx0, ple_inp->slot, llama_rows_ahead::PLE, model.per_layer_tok_embd, hparams.ple_head_dim*n_heads, n_tokens);
    }
    if (ahead_emb != nullptr) {
        ggml_tensor * emb = ahead_emb;
        ple_inp->ahead = rows_ahead;
        res->add_input(std::move(ple_inp));
        if (model.per_layer_tok_embd_s) {
            emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
        }
        cb(emb, "ple_embd", -1);
        return emb;
    }

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    ggml_tensor * sel  = nullptr;
    if (model.per_layer_tok_embd->ne[0] == 2*hparams.ple_head_dim) {
        ple_inp->sel = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
        ggml_set_input(ple_inp->sel);
        sel = ple_inp->sel;
    }
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (sel) {
        emb = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim, 2*emb->ne[1]), sel);
    }
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    // PLE runs in F32 (SUM_ROWS, the conv state and the conv take F32), only its residual add reads the stream type
    qwen4exp_compute_type ct(ctx0, GGML_TYPE_F32);

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(qwen4exp_to_type(ctx0, hidden, GGML_TYPE_F32), model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    // without memory, the ubatch is one sequence
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp ? inp->mctx->get_p_l(il) : nullptr,
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;

    ggml_tensor * conv_out;
    if (cparams.fused_conv_2d_dw) {
        // each channel is an image of one row, so the direct depthwise conv does the whole convolution in one op
        ggml_tensor * img = ggml_reshape_4d(ctx0, padded, padded->ne[0], 1, hc_dim, n_seqs);
        ggml_tensor * knl = ggml_reshape_4d(ctx0, w, kern, 1, 1, hc_dim);
        ggml_tensor * y   = ggml_conv_2d_dw_direct(ctx0, knl, img, 1, 1, 0, 0, dil, 1);
        res->add_fused_node({LLM_FUSED_OP_CONV_2D_DW, y, il});

        // [n_seq_tokens, hc_dim, n_seqs] -> [hc_dim, n_seq_tokens, n_seqs]
        conv_out = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, y, n_seq_tokens, hc_dim, n_seqs)));
    } else {
        // some backends have no dilated depthwise conv, so they keep the im2col + mul_mat form
        ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
        ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
        ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
        ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
        conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
