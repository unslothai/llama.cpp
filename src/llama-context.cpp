// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "llama-context.h"
#include "llama-kv-cache-hot.h"
#include "llama-logits-bsum.h"
#include "llama-lm-batch-cap.h"
#include "llama-kv-lend-step.h"
#include "llama-lm-lend-size.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-resident-dsa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory.h"
#include "llama-memory-recurrent.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-moe-prompt-cpu.h"
#include "llama-lm-floor.h"
#include "llama-lm-reserve.h"
#include "llama-same-rows.h"
#include "llama-swa-rows.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <typeinfo>

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (moe_cache != nullptr) {
            for (const ggml_tensor * cached : moe_cache->get_experts_all(w)) {
                forward.emplace(cached, t);
            }
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

// the layer-major fit sums compare the compute buffers with the free device memory: the CPU backend's buffer is host
// memory, and ggml_gallocr_release keeps it, so it must not count against the device
static bool llama_lm_buf_is_host(ggml_backend_t b) {
    ggml_backend_dev_t dev = ggml_backend_get_device(b);
    return dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_qsa_bit_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_QSA_BIT_MASK,
    /*.name             =*/ "QSA bit mask",
    /*.n_tokens_per_seq =*/ 32,
};

// the routed prompt up staging of the MoE cache (struct llama_context::prompt_up)
#include "llama-context-prompt-up.inc"

// its successor with one tensor more ahead (struct llama_context::prompt_chain)
#include "llama-context-prompt-chain.inc"
#include "llama-context-experts-at.inc"

static const llm_fused_op_probe llm_fused_op_conv_2d_dw_probe = {
    /*.op               =*/ LLM_FUSED_OP_CONV_2D_DW,
    /*.name             =*/ "direct depthwise conv",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_out_prod_probe = {
    /*.op               =*/ LLM_FUSED_OP_OUT_PROD,
    /*.name             =*/ "outer product",
    /*.n_tokens_per_seq =*/ 1,
};

// LLAMA_PROMPT_ONE_PASS_MIN=<tokens> (or auto) is the switch of the one-pass prompts of the server: while it is set, a setting of theirs that the
// environment leaves out takes the value they were measured with
static const char * llama_one_pass_env(const char * name, const char * measured) {
    const char * e = getenv(name);
    if (e != nullptr) {
        return e;
    }
    const char * LLAMA_PROMPT_ONE_PASS_MIN = getenv("LLAMA_PROMPT_ONE_PASS_MIN");
    return LLAMA_PROMPT_ONE_PASS_MIN != nullptr && (strcmp(LLAMA_PROMPT_ONE_PASS_MIN, "auto") == 0 || atoi(LLAMA_PROMPT_ONE_PASS_MIN) > 0) ? measured : nullptr;
}

// LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT=2: the target's output.weight may have another type than the one of the MTP file. The loader has compared
// the two files (llama_model_nemochonk::load_arch_tensors); this looks at the target that the draft really borrows from
static bool llama_same_shared_output_rows(const llama_model & model, const llama_model & tgt) {
    const int64_t t0 = ggml_time_us();
    const ggml_tensor * out = tgt.output;
    const int64_t n_embd  = model.hparams.n_embd;
    const int64_t n_vocab = model.vocab.n_tokens();
    if (out == nullptr || out->ne[0] != n_embd || out->ne[1] != n_vocab || out->nb[1] != ggml_row_size(out->type, n_embd)) {
        return false;
    }
    std::ifstream f(model.output_shared_path, std::ios::binary);
    const llama_same_rows cmp(
            model.output_shared_type, [&](int64_t i, uint8_t * dst, size_t size) {
                f.seekg((std::streamoff) (model.output_shared_offs + (size_t) i*size));
                return (bool) f.read((char *) dst, (std::streamsize) size);
            },
            out->type, [&](int64_t i, uint8_t * dst, size_t size) {
                ggml_backend_tensor_get(out, dst, (size_t) i*size, size);
                return true;
            }, n_embd, n_vocab);
    if (cmp.same) {
        LLAMA_LOG_INFO("%s: NemoChonk MTP draft reads the target's output.weight (%s, %.2f MiB; %s in the MTP file, the same matrix: cosine of its rows at least %.4f, checked in %.0f ms, LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT=2)\n",
            __func__, ggml_type_name(out->type), ggml_nbytes(out)/1024.0/1024.0, ggml_type_name(model.output_shared_type), cmp.low, (ggml_time_us() - t0)/1000.0);
    }
    return cmp.same;
}

// LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT=1: the draft computes its logits with the target's output.weight, so that tensor must be
// the very bytes its own file holds; read both in chunks (the file at its offset, the target from its backend) and compare
static void llama_check_shared_output(const llama_model & model, const llama_model & tgt) {
    const ggml_tensor * out = tgt.output;
    if (out == nullptr || out->type != model.output_shared_type || ggml_nbytes(out) != model.output_shared_bytes ||
            out->ne[0] != model.hparams.n_embd) {
        throw std::runtime_error("LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT=1: the target's output.weight differs in type or size from the MTP file's");
    }
    const int64_t t0 = ggml_time_us();
    FILE * f = fopen(model.output_shared_path.c_str(), "rb");
    if (f == nullptr) {
        throw std::runtime_error("LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT=1: cannot reopen " + model.output_shared_path);
    }
    const size_t chunk = 64u << 20;
    std::vector<uint8_t> a(chunk), b(chunk);
    bool same = true;
    size_t done = 0;
    while (done < model.output_shared_bytes && same) {
        const size_t n = std::min(chunk, model.output_shared_bytes - done);
#ifdef _WIN32
        const bool ok_seek = _fseeki64(f, (__int64) (model.output_shared_offs + done), SEEK_SET) == 0;
#else
        const bool ok_seek = fseeko(f, (off_t) (model.output_shared_offs + done), SEEK_SET) == 0;
#endif
        if (!ok_seek || fread(a.data(), 1, n, f) != n) {
            fclose(f);
            throw std::runtime_error("LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT=1: cannot read output.weight from " + model.output_shared_path);
        }
        ggml_backend_tensor_get(out, b.data(), done, n);
        same = memcmp(a.data(), b.data(), n) == 0;
        done += n;
    }
    fclose(f);
    if (!same) {
        throw std::runtime_error("LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT=1: the MTP file's output.weight is not the target's (different bytes): unset it");
    }
    LLAMA_LOG_INFO("%s: NemoChonk MTP draft reads the target's output.weight (%.2f MiB, same bytes, checked in %.0f ms, LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT=1)\n",
        __func__, model.output_shared_bytes/1024.0/1024.0, (ggml_time_us() - t0)/1000.0);
}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // TODO: consider a dedicated llm_arch_supports_rs_replay helper for the delta-net architecture list
    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE || model.arch == LLM_ARCH_NEMOCHONK ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);
    if (model.arch == LLM_ARCH_NEMOCHONK && cparams.rs_replay) {
        // also the marker Unsloth Studio reads from libllama to keep NemoChonk MTP in Auto
        LLAMA_LOG_DEBUG("%s: NemoChonk GDP layers roll back rejected drafts in place\n", __func__);
    }

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_input_dev    = false;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev  = false;
    // the DFlash2 drafts of Qwen4-35B-A3B were trained on the attention input, and the ones published first do not say so
    cparams.embeddings_layer_inp_attn = model.arch == LLM_ARCH_QWEN4EXP && model.type == LLM_TYPE_35B_A3B;
    cparams.embeddings_nextn_dev      = false;
    cparams.logits_topk               = 0;
    cparams.logits_bsum               = false;
    cparams.ctx_state_src             = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // kept for every architecture, cparams.ctx_other only for the ones that read the parent's state
    ctx_parent = params.ctx_other;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }

        // draft reads the concatenated target layer features
        if (params.ctx_other) {
            const auto & hparams_tgt = llama_get_model(params.ctx_other)->hparams;

            for (const auto id : model.target_layer_ids) {
                if (id < 0 || (uint32_t) id > hparams_tgt.n_layer()) {
                    throw std::runtime_error(format("%s target layer id %d is out of range [0, %u]",
                                                    model.arch_name().c_str(), id, hparams_tgt.n_layer()));
                }
            }

            const uint64_t n_embd_inp_enc = (uint64_t) model.target_layer_ids.size() * hparams_tgt.n_embd;
            if (n_embd_inp_enc != hparams.n_embd_inp_enc()) {
                throw std::runtime_error(model.arch_name() + " encoder width mismatch: draft " +
                                         std::to_string(hparams.n_embd_inp_enc()) + " != target " + std::to_string(n_embd_inp_enc));
            }
        }
    }

    // older DFlash GGUFs for M-RoPE targets have no rope sections
    // NeoX rope == degenerate M-RoPE [n_rot/2, 0, 0, 0], so switch the draft to M-RoPE to follow the target positions
    if (model.arch == LLM_ARCH_DFLASH && params.ctx_other != nullptr &&
            params.ctx_other->get_model().hparams.n_pos_per_embd() > 1 &&
            hparams.rope_type == LLAMA_ROPE_TYPE_NEOX && model.layers[0].rope_freqs == nullptr) {
        LLAMA_LOG_WARN("%s: DFlash draft has no rope sections but the target uses M-RoPE, using [%u, 0, 0, 0]\n", __func__, hparams.n_rot_full / 2);
        auto & hparams_mut = const_cast<llama_model &>(model).hparams;
        hparams_mut.rope_sections = { (int) hparams.n_rot_full / 2, 0, 0, 0 };
        hparams_mut.rope_type     = llama_model_rope_type(&model);
        GGML_ASSERT(hparams.rope_type == LLAMA_ROPE_TYPE_MROPE);
        balloc = std::make_unique<llama_batch_allocr>(hparams.n_pos_per_embd(), llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT);
    }

    // not via ctx_other: for draft-mtp that means the draft shares the target's memory
    cparams.model_tgt    = nullptr;
    cparams.tok_embd_tgt = nullptr;
    cparams.output_tgt   = nullptr;
    // a vocab-only model has no tensors at all
    // a NemoChonk MTP file loaded without its output.weight (LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT=1) borrows the target's the same way
    const bool nemochonk_shared_output = model.arch == LLM_ARCH_NEMOCHONK && model.output == nullptr && !model.output_shared_path.empty();
    if (!hparams.vocab_only && (model.arch == LLM_ARCH_QWEN4EXP || model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE ||
            nemochonk_shared_output) && (model.tok_embd == nullptr || model.output == nullptr)) {
        const llama_model * tgt = params.ctx_other ? llama_get_model(params.ctx_other) : nullptr;
        bool output_own = false;
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && tgt == nullptr && model.no_alloc()) {
            // memory fitting measures the head without a live target
            // the borrowed tensors get placeholders in an empty buffer on the output device, so they count as zero here
            // the target already counts their memory, while the KV cache and compute buffers of the head are measured as usual
            const int64_t n_embd  = model.hparams.n_embd;
            const int64_t n_vocab = model.vocab.n_tokens();
            ggml_init_params ip = {
                /*.mem_size   =*/ 2*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ctx_tgt_placeholder.reset(ggml_init(ip));
            ggml_tensor * tok_embd = ggml_new_tensor_2d(ctx_tgt_placeholder.get(), GGML_TYPE_F16, n_embd, n_vocab);
            ggml_tensor * output   = ggml_new_tensor_2d(ctx_tgt_placeholder.get(), GGML_TYPE_F16, n_embd, n_vocab);
            ggml_set_name(tok_embd, "token_embd_tgt");
            ggml_set_name(output,   "output_tgt");
            buf_tgt_placeholder.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(model.dev_output()), 0));
            if (!buf_tgt_placeholder) {
                throw std::runtime_error("failed to allocate the placeholder buffer for the target tensors");
            }
            tok_embd->buffer = buf_tgt_placeholder.get();
            output->buffer   = buf_tgt_placeholder.get();
            cparams.tok_embd_tgt = tok_embd;
            cparams.output_tgt   = output;
        } else {
            if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || !tgt || !tgt->tok_embd || !tgt->output ||
                tgt->hparams.n_embd != model.hparams.n_embd || tgt->vocab.n_tokens() != model.vocab.n_tokens()) {
                throw std::runtime_error(model.arch_name() + " head without token_embd/output only works as an MTP draft (--spec-type draft-mtp) of a matching target");
            }
            // a measurement next to an allocation-free target (memory fitting) has no bytes to compare
            if (nemochonk_shared_output && !model.no_alloc() && tgt->output->data != nullptr && tgt->output->buffer != nullptr) {
                const char * env = getenv("LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT");
                if (env == nullptr || atoi(env) != 2) {
                    llama_check_shared_output(model, *tgt);
                } else if (!llama_same_shared_output_rows(model, *tgt)) {
                    output_own = true;
                }
            }
            cparams.model_tgt    = tgt;
            cparams.tok_embd_tgt = tgt->tok_embd;
            cparams.output_tgt   = output_own ? load_shared_output() : tgt->output;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // LLAMA_QSA_BIT_MASK=1: only the ROCm and Metal backends know the bit mask, the probe then checks that their attention takes it
    {
        const char * e = getenv("LLAMA_QSA_BIT_MASK");
        cparams.qsa_bit_mask = e && atoi(e) != 0 && hparams.indexer_top_k > 0 && !model.devices.empty();
        for (const auto & dev : model.devices) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev.dev);
            cparams.qsa_bit_mask = cparams.qsa_bit_mask && reg &&
                (strcmp(ggml_backend_reg_name(reg), "ROCm") == 0 || strcmp(ggml_backend_reg_name(reg), "MTL") == 0);
        }
    }

    // only the PLE conv uses it, skip the probe for the other models
    cparams.fused_conv_2d_dw = true;
    cparams.auto_fcdw        = hparams.ple_conv_kernel > 0;

    // only the Inkling 2 depth mix uses it, skip the probe for the other models
    cparams.fused_out_prod = true;
    cparams.auto_fop       = model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    // the ubatch stride (common_fit_apply_lm_batch, LLAMA_MOE_LAYER_MAJOR_STRIDE=1) is the n_batch the caller started from: it must
    // divide the grown n_batch and be smaller than it, else it is off
    cparams.n_ubatch_stride = params.n_ubatch_stride;
    if (cparams.n_ubatch_stride > 0 && (cparams.n_ubatch_stride >= cparams.n_batch || cparams.n_batch % cparams.n_ubatch_stride != 0)) {
        cparams.n_ubatch_stride = 0;
    }

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // resolved for each reserve, see resolve_act_type()
    cparams.act_type_req = params.type_act;
    cparams.act_type     = GGML_TYPE_F32;

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    // [TAG_KVU_RESIDENT] a unified cache whose caller keeps at most n_seq_resident sequences in it (llama-server parks the
    // others with --preempt-ram) needs the SWA windows and the worst-case ubatch of those only; LLAMA_KVU_RESIDENT=0 turns it off
    cparams.n_seq_resident = 0;
    if (params.n_seq_resident > 0 && params.n_seq_resident < cparams.n_seq_max && cparams.kv_unified &&
            !llm_arch_is_recurrent(model.arch) && llama_kvu_resident_enabled()) {
        cparams.n_seq_resident = params.n_seq_resident;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    cparams.kv_window      = params.kv_window;
    cparams.kv_sinks       = params.kv_sinks;
    cparams.kv_window_slots = params.kv_window_slots;
    cparams.type_kv_window = params.type_kv_window;

    // resident KV window, LLAMA_KV_RESIDENT=N overrides the parameter, 0 turns it off
    cparams.kv_resident = params.kv_resident;
    if (const char * env = getenv("LLAMA_KV_RESIDENT")) {
        cparams.kv_resident = (uint32_t) std::max(0, atoi(env));
    }

    if (params.kv_offload_dir != nullptr && params.kv_offload_dir[0] != '\0') {
#if !defined(__linux__) && !defined(__APPLE__)
        throw std::runtime_error("kv_offload_dir is only supported on Linux and macOS");
#endif
        // the memory of the model decides which layers go to the file, see the check after create_memory
        cparams.kv_offload_dir = params.kv_offload_dir;
    }

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            // a unified cache attends to the cells of each sequence only
            // the k-pool (QSA) selection attends through row lists whenever the cache has a single stream
            cparams.auto_fkvr = (cparams.kv_unified && model.arch != LLM_ARCH_NEMOCHONK) ||
                                (hparams.indexer_kpool > 0 && cparams.n_seq_max == 1);
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }

        // the cache of one sequence holds its window and room for a micro-batch, and most of that room is cells the window has left behind.
        // The mask hides them, but the attention still reads them. A step of a few tokens lists the cells inside the window instead, as a
        // unified cache does. LLAMA_SWA_KV_MAX=0: off, 1: on, not set: on where it was timed (llama-swa-rows.h). (On ROCm, which has no row
        // list kernel for the window layers, the same switch bounds the cells of the masked attention, see build_attn_iswa_impl.)
        std::vector<std::string> swa_regs;
        for (const auto & dev : model.devices) {
            ggml_backend_reg_t reg = dev.dev != nullptr ? ggml_backend_dev_backend_reg(dev.dev) : nullptr;
            swa_regs.emplace_back(reg != nullptr ? ggml_backend_reg_name(reg) : "");
        }
        cparams.swa_rows = !LLAMA_KV_ROWS_DISABLE && llama_swa_rows_wanted(getenv("LLAMA_SWA_KV_MAX"), swa_regs) &&
            cparams.n_seq_max == 1 && !cparams.kv_unified && hparams.n_swa > 0 && hparams.swa_type == LLAMA_SWA_TYPE_STANDARD;
        cparams.auto_fkvr = cparams.auto_fkvr || cparams.swa_rows;

        // the banded op and the kq_b fallback index the KQ mask by cell, not by kv_rows
        if (model.arch == LLM_ARCH_INKLING) {
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        // LLAMA_MOE_LAYER_MAJOR=0 off, =1 forced, unset: auto (off with LLAMA_MOE_LAYER_MAJOR_NODRAFT=0)
        const char * env = getenv("LLAMA_MOE_LAYER_MAJOR");
        lm_auto = env == nullptr || strcmp(env, "auto") == 0;
        static const bool lm_nodraft = getenv("LLAMA_MOE_LAYER_MAJOR_NODRAFT") == nullptr || atoi(getenv("LLAMA_MOE_LAYER_MAJOR_NODRAFT")) != 0;
        lm_enabled = (lm_auto ? lm_nodraft && cparams.n_batch >= 2*cparams.n_ubatch : atoi(env) != 0) && cparams.moe_cache_size > 0;
        if (const char * e = getenv("LLAMA_MOE_LAYER_MAJOR_UB_MAX")) {
            lm_ub_max = std::max(1, atoi(e));
        }
        // no group is larger than the ubatches of one batch
        if (cparams.n_ubatch > 0) {
            const int lm_ub_max_env = lm_ub_max;
            lm_ub_max = std::max(1, std::min<int>(lm_ub_max, (int) ((cparams.n_batch + cparams.n_ubatch - 1)/cparams.n_ubatch)));
            if (cparams.n_ubatch_stride > 0) {
                // each stride piece is split on its own (e.g. -b 2048 -ub 1536 grown to 4096: 1536, 512, 1536, 512)
                const int n_ub_stride = (int) ((cparams.n_batch/cparams.n_ubatch_stride)*((cparams.n_ubatch_stride + cparams.n_ubatch - 1)/cparams.n_ubatch));
                lm_ub_max = std::max(1, std::min<int>(lm_ub_max_env, n_ub_stride));
            }
        }
        lm_verbose = getenv("LLAMA_MOE_LAYER_MAJOR_LOG") != nullptr && atoi(getenv("LLAMA_MOE_LAYER_MAJOR_LOG")) != 0;
        // LLAMA_MOE_LAYER_MAJOR_SERVER=0 turns off all of the following (server prompts: samplers, MTP targets, memory reserve and
        // guard, and the n_batch of common_fit_apply_lm_batch), each also has its own switch
        // not measured with more than one device: off there unless LLAMA_MOE_LAYER_MAJOR_SERVER=1
        lm_server = getenv("LLAMA_MOE_LAYER_MAJOR_SERVER") ? atoi(getenv("LLAMA_MOE_LAYER_MAJOR_SERVER")) != 0 : model.devices.size() <= 1;
        // LLAMA_MOE_LAYER_MAJOR_SAMPLERS=0: no layer-major prompts while a backend sampler is attached (the old behaviour)
        lm_samplers = getenv("LLAMA_MOE_LAYER_MAJOR_SAMPLERS") ? atoi(getenv("LLAMA_MOE_LAYER_MAJOR_SAMPLERS")) != 0 : lm_server;
        // LLAMA_MOE_LAYER_MAJOR_NEXTN=0: no layer-major prompts while the h_nextn rows are extracted (MTP target, the old behaviour)
        lm_nextn = getenv("LLAMA_MOE_LAYER_MAJOR_NEXTN") ? atoi(getenv("LLAMA_MOE_LAYER_MAJOR_NEXTN")) != 0 : lm_server;
        // LLAMA_MOE_LAYER_MAJOR_LAYER_INP=0: no layer-major prompts while layer inputs go to the device buffer (a DFlash target)
        lm_layer_inp = getenv("LLAMA_MOE_LAYER_MAJOR_LAYER_INP") ? atoi(getenv("LLAMA_MOE_LAYER_MAJOR_LAYER_INP")) != 0 : lm_server;
        // LLAMA_MOE_LAYER_MAJOR_SYNC=0: no group without the staging slots of the scheduler prefetch (see decode_layer_major)
        lm_sync_ok = getenv("LLAMA_MOE_LAYER_MAJOR_SYNC") ? atoi(getenv("LLAMA_MOE_LAYER_MAJOR_SYNC")) != 0 : lm_server;
        // LLAMA_MOE_LAYER_MAJOR_RELEASE=0: keep the compute buffers a group grew (and the staging slots) after the group
        lm_release = getenv("LLAMA_MOE_LAYER_MAJOR_RELEASE") ? atoi(getenv("LLAMA_MOE_LAYER_MAJOR_RELEASE")) != 0 : lm_server;
        lm_release_to_reserve = getenv("LLAMA_MOE_LAYER_MAJOR_RELEASE_TO_RESERVE") == nullptr || atoi(getenv("LLAMA_MOE_LAYER_MAJOR_RELEASE_TO_RESERVE")) != 0;
        lm_reserve_mode = llama_lm_reserve_mode_from_env(getenv("LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB"), getenv("LLAMA_MOE_LAYER_MAJOR_RESERVE_AUTO"));
        lm_floor_adaptive = llama_lm_floor_adaptive_from_env(getenv("LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"), getenv("LLAMA_MOE_LAYER_MAJOR_RESERVE_AUTO"));
        // LLAMA_MOE_LAYER_MAJOR_GROW_HEADROOM_CAP (llama-lm-reserve.h): the adaptive headroom is capped near what a group needs
        lm_headroom_cap = llama_lm_headroom_cap_from_env(getenv("LLAMA_MOE_LAYER_MAJOR_GROW_HEADROOM_CAP"));
        if (getenv("LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB") != nullptr) {
            lm_grow_floor = (size_t) std::max(0, atoi(getenv("LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"))) << 20;
            if (lm_server) {
                LLAMA_LOG_INFO("%s: layer-major grow floor %zu MiB (env)\n", __func__, lm_grow_floor >> 20);
            }
        } else {
            // unset: 512 MiB on cards of 15 GiB and more, 0 below (see llama-lm-floor.h); GPU devices only (no CPU, host or meta)
            uint64_t min_total = 0;
            for (const auto & dev : model.devices) {
                if (dev.is_meta || dev.dev == nullptr || ggml_backend_dev_type(dev.dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    continue;
                }
                size_t fr = 0, tot = 0;
                ggml_backend_dev_memory(dev.dev, &fr, &tot);
                if (tot > 0 && (min_total == 0 || tot < min_total)) {
                    min_total = tot;
                }
            }
            lm_grow_floor = llama_lm_grow_floor_default(min_total);
            if (lm_server) {
                LLAMA_LOG_INFO("%s: layer-major grow floor %zu MiB (vram-default, smallest device %.0f MiB)\n", __func__,
                    lm_grow_floor >> 20, min_total/1048576.0);
            }
        }
        lm_union_ok = getenv("LLAMA_MOE_LAYER_MAJOR_UNION") == nullptr || atoi(getenv("LLAMA_MOE_LAYER_MAJOR_UNION")) != 0;
        if (getenv("LLAMA_MOE_LAYER_MAJOR_POOL_MIB") != nullptr) {
            lm_pool_reserve = (size_t) std::max(0, atoi(getenv("LLAMA_MOE_LAYER_MAJOR_POOL_MIB"))) << 20;
        }
        if (lm_join() > 0) {
            // the activations of a gate or up product, 8 bit, one row per token and expert: 2.25 KiB x 8 per token of Qwen4-35B-A3B,
            // for 4 ubatches of 1,024 tokens 72 MiB instead of 18
            lm_pool_reserve += 64u << 20;
        }
        if (getenv("LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX") != nullptr) {
            lm_whole_max = atof(getenv("LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX"));
        }
        // LLAMA_MOE_PROMPT_PIPELINE=<n>: see lm_pipe_depth
        if (const char * e = llama_one_pass_env("LLAMA_MOE_PROMPT_PIPELINE", "4")) {
            lm_pipe_depth = lm_server && lm_union_ok && lm_sync_ok ? std::clamp(atoi(e), 0, 8) : 0;
        }
        // a batch of one full ubatch and a shorter one (e.g. -b 2048 -ub 1536, where a larger n_batch would move the ubatch
        // boundaries): the two share one routed-union copy in a sync group, never more bytes than copied one by one;
        // whole copies are not used for such a pair. Opt-in (LLAMA_MOE_LAYER_MAJOR_PARTIAL=1): on a 12 GB card fitted to 512 MiB
        // free the pair rarely fits and gained nothing measurable
        const bool lm_partial = lm_server && getenv("LLAMA_MOE_LAYER_MAJOR_PARTIAL") != nullptr && atoi(getenv("LLAMA_MOE_LAYER_MAJOR_PARTIAL")) != 0;
        lm_lend = getenv("LLAMA_MOE_LAYER_MAJOR_LEND") ? atoi(getenv("LLAMA_MOE_LAYER_MAJOR_LEND")) != 0 : lm_server;
        lm_prompt_lend = getenv("LLAMA_MOE_PROMPT_LEND") != nullptr && atoi(getenv("LLAMA_MOE_PROMPT_LEND")) != 0;
        if (const char * e = getenv("LLAMA_MOE_PROMPT_LEND_FRAC")) {
            lm_prompt_lend_frac = std::clamp(atof(e), 0.0, 0.5);
        }
        // the larger margin: with 32 MiB the main group of a 12 GB plan left 83 MiB of the card free, without one-pass prompts 207
        if (const char * e = llama_one_pass_env("LLAMA_MOE_PROMPT_LEND_MARGIN_MIB", "224")) {
            lm_prompt_lend_margin = (size_t) std::max(0, atoi(e)) << 20;
        }
        if (const char * e = getenv("LLAMA_MOE_PROMPT_LEND_MARGIN_MIB")) {
            lm_prompt_lend_margin = (size_t) std::max(0, atoi(e)) << 20;
        }
        {
            std::lock_guard<std::mutex> lk(lm_ctx_mtx);
            lm_ctxs.push_back(this);
        }
        if (lm_auto && !lm_enabled && lm_partial && lm_nodraft && lm_sync_ok && lm_union_ok && cparams.moe_cache_size > 0 &&
                cparams.n_batch > cparams.n_ubatch && cparams.n_batch < 2*cparams.n_ubatch && cparams.n_batch - cparams.n_ubatch >= 256) {
            lm_enabled   = true;
            lm_whole_max = 0.0;
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    {
        // smallest ubatch whose host weights the scheduler prefetches (see sched_prefetch_mode)
        const char * GGML_SCHED_PREFETCH           = getenv("GGML_SCHED_PREFETCH");
        const char * GGML_SCHED_PREFETCH_MIN_BATCH = getenv("GGML_SCHED_PREFETCH_MIN_BATCH");
        // LLAMA_MOE_CACHE_SEED=0 disables the seed of the MoE cache at the end of a prompt
        const char * LLAMA_MOE_CACHE_SEED = getenv("LLAMA_MOE_CACHE_SEED");
        moe_cache_seed_enabled = LLAMA_MOE_CACHE_SEED == nullptr || atoi(LLAMA_MOE_CACHE_SEED) != 0;

        if (GGML_SCHED_PREFETCH && atoi(GGML_SCHED_PREFETCH) == 0) {
            prefetch_min_batch = INT64_MAX;
        } else if (GGML_SCHED_PREFETCH_MIN_BATCH) {
            prefetch_min_batch = std::max(1, atoi(GGML_SCHED_PREFETCH_MIN_BATCH));
        }

        const char * GGML_SCHED_PREFETCH_EXPERTS = getenv("GGML_SCHED_PREFETCH_EXPERTS");
        prefetch_experts = GGML_SCHED_PREFETCH_EXPERTS != nullptr && atoi(GGML_SCHED_PREFETCH_EXPERTS) != 0;
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    if (cparams.n_ubatch_stride > 0) {
        LLAMA_LOG_INFO("%s: n_ubatch_stride       = %u (ubatches split as in batches of %u tokens, LLAMA_MOE_LAYER_MAJOR_STRIDE)\n", __func__, cparams.n_ubatch_stride, cparams.n_ubatch_stride);
    }
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // a draft head that borrows the target's token_embd/output reads them where the target placed them,
        // so the target's devices need a backend here even when the draft runs on other devices
        if (cparams.model_tgt) {
            for (const auto & dev : cparams.model_tgt->devices) {
                const bool have = std::any_of(backends.begin(), backends.end(),
                        [&](const ggml_backend_ptr & b) { return ggml_backend_get_device(b.get()) == dev.dev; });
                if (have) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        // resident KV window: the QSA layers of qwen4exp read only the cells their selection picks during decode,
        // so the cells outside the window can stay in host memory
        llama_kv_resident_params kvres_params;
        if (cparams.kv_resident > 0 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
            if (!cparams.flash_attn) {
                LLAMA_LOG_WARN("%s: resident KV window off: it needs flash attention\n", __func__);
            } else if (getenv("LLAMA_KV_RESIDENT_ALL_LAYERS") && atoi(getenv("LLAMA_KV_RESIDENT_ALL_LAYERS")) > 0) {
                // testing aid: window every attention layer of any model; dense layers then read host memory over the bus
                LLAMA_LOG_WARN("%s: resident KV window on every attention layer (LLAMA_KV_RESIDENT_ALL_LAYERS)\n", __func__);
                kvres_params.n_cells = cparams.kv_resident;
                kvres_params.layer   = [&hparams = model.hparams](int32_t il) {
                    return il >= 0 && (uint32_t) il < hparams.n_layer() && !hparams.is_recr(il);
                };
            } else if (model.arch == LLM_ARCH_QWEN4EXP && hparams.indexer_head_size > 0 && hparams.indexer_kpool > 0) {
                kvres_params.n_cells = cparams.kv_resident;
                kvres_params.layer   = [&hparams = model.hparams](int32_t il) {
                    return il >= 0 && (uint32_t) il < hparams.n_layer() && !hparams.is_recr(il) && hparams.dsv4_compress_ratios[il] > 0;
                };
            } else if (model.arch == LLM_ARCH_NEMOCHONK && hparams.indexer_top_k > 0 && llama_kv_resident_dsa_enabled()) {
                LLAMA_LOG_INFO("%s: resident KV window on the DSA layers of %s (LLAMA_KV_RESIDENT_DSA=1)\n", __func__, llm_arch_name(model.arch));
                kvres_params.n_cells = std::max<uint32_t>(cparams.kv_resident, 2*hparams.indexer_top_k);
                kvres_params.layer   = [&model = this->model](int32_t il) {
                    return il >= 0 && (uint32_t) il < model.hparams.n_layer() && !model.hparams.is_recr(il) && model.layers[il].indexer_attn_k != nullptr;
                };
            } else {
                LLAMA_LOG_WARN("%s: resident KV window off: %s has no sparse-attention layers\n", __func__, llm_arch_name(model.arch));
            }
        }
        llama_kv_resident_scope kvres_scope(kvres_params.n_cells > 0 ? &kvres_params : nullptr);
        llama_kv_seq_resident_scope seq_res_scope(cparams.n_seq_resident);  // [TAG_KVU_RESIDENT]

        // KV-tail lending (LLAMA_KV_LEND): makes the memory itself, with fewer cells than the context
        if (!kv_lend_init(params_mem)) {
            memory.reset(llama_kv_hot_create_memory(model, params_mem, cparams));
        }

        // a Gemma4 assistant views the KV tensors and cells of its target: when the target lends its KV tail, this
        // memory is made again after each growth of the target's KV (kv_lend_remake)
        if (memory && model.arch == LLM_ARCH_GEMMA4_ASSISTANT && cparams.ctx_other && cparams.ctx_other->kv_lend.active) {
            kv_lend_src        = cparams.ctx_other;
            kv_lend_dep_params = params_mem;
            kv_lend_src->kv_lend.deps.push_back(this);
            LLAMA_LOG_INFO("%s: KV lend: this draft context views the KV of its target (%u of %u cells allocated), "
                "its memory is made again after each growth of the target\n", __func__,
                kv_lend_src->kv_lend.n_phys, kv_lend_src->kv_lend.n_logical);
        }

        // a model whose memory keeps no layer in the file does not support it (the draft heads may have none)
        if (!cparams.kv_offload_dir.empty() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && params.ctx_other == nullptr &&
                (!memory || memory->n_layers_in_file() == 0)) {
            throw std::runtime_error(std::string("kv_offload_dir is not supported for ") + llm_arch_name(model.arch));
        }
        // LLAMA_KV_LEND_DRAFT=1 (default 0): the MTP context of the same model reserves graphs for whole prompt batches at the full context, and its
        // batches use a fraction of that. It gives the buffers back after the reserve, as when a prompt group reclaims them (lm_lend_idle)
        static const bool draft_free = getenv("LLAMA_KV_LEND_DRAFT") != nullptr && atoi(getenv("LLAMA_KV_LEND_DRAFT")) != 0;
        kv_lend_draft_free = draft_free && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && ctx_parent && ctx_parent->kv_lend.active;

        // [TAG_KVU_RESIDENT] a cache with its own cells per sequence cannot park one to make room: created again with full windows
        if (cparams.n_seq_resident > 0 && !(memory && memory->shares_cells())) {
            LLAMA_LOG_WARN("%s: n_seq_resident = %u ignored, this cache does not share its cells between sequences\n", __func__, cparams.n_seq_resident);
            cparams.n_seq_resident = 0;
            llama_kv_seq_resident_scope seq_res_off(0);
            memory.reset();
            memory.reset(llama_kv_hot_create_memory(model, params_mem, cparams));
        }
        if (cparams.n_seq_resident > 0) {
            LLAMA_LOG_INFO("%s: n_seq_resident        = %u (of %u sequences: SWA windows sized for %u, more run while their windows fit)\n",
                    __func__, cparams.n_seq_resident, cparams.n_seq_max, cparams.n_seq_resident);
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.n_layer_weights() &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        // a layer-major group needs device memory the usual graphs (and so the fit) do not: the staging slots of the whole-tensor
        // expert copies (prefetch depth x the largest host expert tensor), the graph results of the other members (about n_embd_out
        // floats per token each) and, for an MTP target with n_batch above 2048, the larger h_nextn device rows. The group guard in
        // decode_layer_major sizes each group to the memory that is free. Taking memory from the MoE cache for it costs decode
        // (Qwen4-35B-A3B 12 GB: 604 MiB, -3.6%; gemma-4-26B-A4B: 702 MiB, -15%), so by default nothing is reserved:
        // LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB=auto reserves the estimate, =<n> reserves n MiB
        if (lm_server && lm_enabled && lm_auto && cparams.moe_cache_size > 0 && cparams.n_ubatch > 0) {
            size_t host_bytes = 0;
            for (const auto & [name, t] : model.tensors_by_name) {
                if (t == nullptr || t->buffer == nullptr || name.find("_exps") == std::string::npos ||
                        !ggml_backend_buffer_is_host(t->buffer)) {
                    continue;
                }
                host_bytes     += ggml_nbytes(t);
                lm_largest_host = std::max(lm_largest_host, ggml_nbytes(t));
            }
            const int64_t n_members = std::min<int64_t>(lm_ub_max, (cparams.n_batch + cparams.n_ubatch - 1)/cparams.n_ubatch);
            lm_per_member = (size_t) cparams.n_ubatch*model.hparams.n_embd_out()*sizeof(float)*5/4;
            const char * GGML_SCHED_PREFETCH_DEPTH = getenv("GGML_SCHED_PREFETCH_DEPTH");
            const size_t depth = (size_t) std::max(1, GGML_SCHED_PREFETCH_DEPTH ? atoi(GGML_SCHED_PREFETCH_DEPTH) : 2);
            // the backend pools (lm_pool_reserve) come out of the fit margin, which stays free beside this
            size_t reserve = depth*lm_largest_host + (size_t) std::max<int64_t>(0, n_members - 1)*lm_per_member;
            if (model.hparams.n_layer_nextn > 0 && cparams.n_batch > 2048) {
                reserve += (size_t) (cparams.n_batch - 2048)*model.hparams.n_embd_out()*sizeof(float);
            }
            {
                const char * e = getenv("LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB");
                if (e == nullptr) {
                    reserve = 0;
                } else if (strcmp(e, "auto") != 0) {
                    reserve = (size_t) std::max(0, atoi(e)) << 20;
                }
            }
            // nothing to share when the cache holds (nearly) every host expert (see lm_cached_frac), and never more than a quarter
            if (host_bytes > 0 && (double) cparams.moe_cache_size < 0.98*(double) host_bytes && reserve > 0) {
                reserve = std::min<size_t>(reserve, cparams.moe_cache_size/4);
                reserve = GGML_PAD(reserve, 1 << 20);
                if (!model.no_alloc()) {
                    LLAMA_LOG_INFO("%s: MoE cache: %.2f MiB kept free for layer-major prompts of %" PRId64 " ubatches (LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB)\n",
                        __func__, reserve/1048576.0, n_members);
                }
                cparams.moe_cache_size -= reserve;
            }
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share, cparams.ctx_type);
        } else if (llama_moe_cache::required(model)) {
            throw std::runtime_error("the experts that are not in host memory need a MoE cache (moe_cache_size > 0)");
        }
        if (lm_enabled && !moe_cache) {
            lm_enabled = false;
        }
        if (lm_enabled && lm_auto) {
            // nothing to share when the cache holds (nearly) every host expert
            const double frac = lm_cached_frac();
            if (!(frac >= 0.0 && frac < 0.98)) {
                lm_enabled = false;
            }
        }
        if (lm_enabled && !model.no_alloc()) {
            LLAMA_LOG_INFO("%s: MoE cache: layer-major prompts, up to %d ubatches of %u tokens per graph (LLAMA_MOE_LAYER_MAJOR_UB_MAX; "
                "LLAMA_MOE_LAYER_MAJOR=0 disables)\n", __func__, lm_ub_max, cparams.n_ubatch);
        }

        while (true) {
            try {
                sched_reserve();
                break;
            } catch (const llama_kv_hot_unsupported & err) {
                // only this cache goes without a pool
                LLAMA_LOG_WARN("%s: KV window off for one cache, it is made in the better type: %s\n", __func__, err.what());
                cparams.kv_window_skip |= err.id < 32 ? 1u << err.id : 0u;
                if (err.id >= 32) {
                    cparams.kv_window = -1;
                }
                params_mem.mem_other = llama_get_memory(cparams.ctx_other);
                memory.reset();
                if (!kv_lend_init(params_mem)) {
                    memory.reset(llama_kv_hot_create_memory(model, params_mem, cparams));
                }
                sched_need_reserve = true;
            }
        }
        // filled after the reserve: it moves layers to the compute buffer (see llama_moe_cache::borrow), which needs the cache still empty
        // KV lend: warmed once the compute buffers at the logical size are measured (the cache may be made again)
        if (moe_cache && !model.no_alloc() && !kv_lend.active) {
            moe_cache->warm();
        }
        if (kv_lend.active) {
            kv_lend_measure_compute();
        }
        for (auto & b : backend_ptrs) {
            if (llama_lm_buf_is_host(b)) {
                continue;
            }
            lm_buf_normal += ggml_backend_sched_get_buffer_size(sched.get(), b);
            lm_buf_normal_dev.emplace_back(b, ggml_backend_sched_get_compute_buffer_size(sched.get(), b));
        }

        // layer-major reserve auto v1 (llama-lm-reserve.h): keep free only what a group needs beyond the free memory after load
        if (lm_reserve_mode == LLAMA_LM_RESERVE_MEASURED && lm_server && lm_enabled && lm_auto && moe_cache && !model.no_alloc() &&
                cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && cparams.n_ubatch > 0 && lm_largest_host > 0) {
            size_t free_dev = SIZE_MAX;
            for (auto & bk : backend_ptrs) {
                ggml_backend_dev_t dev = ggml_backend_get_device(bk);
                if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    size_t fr = 0, tot = 0;
                    ggml_backend_dev_memory(dev, &fr, &tot);
                    free_dev = std::min(free_dev, fr);
                }
            }
            if (free_dev != SIZE_MAX) {
                const char * GGML_SCHED_PREFETCH_DEPTH = getenv("GGML_SCHED_PREFETCH_DEPTH");
                const size_t depth = (size_t) std::max(1, GGML_SCHED_PREFETCH_DEPTH ? atoi(GGML_SCHED_PREFETCH_DEPTH) : 2);
                const char * e_max = getenv("LLAMA_MOE_LAYER_MAJOR_RESERVE_AUTO_MAX_MIB");
                const size_t cap_max = (size_t) std::max(0, e_max ? atoi(e_max) : 1024) << 20;
                llama_lm_reserve_in in;
                in.free_dev     = free_dev;
                in.buf_now      = lm_buf_normal;
                in.base         = lm_buf_normal;
                in.staging      = depth*lm_largest_host;
                in.per_member   = lm_per_member;
                in.grow_floor   = lm_grow_floor;
                in.floor_adaptive = lm_floor_adaptive;
                in.pool_reserve = lm_pool_reserve;
                in.k_want       = lm_ub_max;
                in.sync_ok      = lm_sync_ok;
                in.k_sync_min   = lm_union_ok ? 2 : 3;
                // as the fixed reserve: never more than a quarter of the cache
                in.cap          = std::min(cap_max, cparams.moe_cache_size/4);
                const llama_lm_reserve_out r = llama_lm_reserve_auto(in);
                LLAMA_LOG_INFO("%s: layer-major reserve auto: need %.0f MiB, free %.0f MiB, reserved %.0f MiB (" LLAMA_LM_RESERVE_AUTO_MARKER
                    ", a group of %d needs %.0f MiB, grow floor %s %zu MiB; LLAMA_MOE_LAYER_MAJOR_RESERVE_AUTO=0 disables)\n", __func__,
                    r.need_min/1048576.0, free_dev/1048576.0, r.reserve/1048576.0, lm_ub_max, r.need_want/1048576.0,
                    lm_floor_adaptive ? "adaptive up to" : "fixed", lm_grow_floor >> 20);
                if (r.reserve > 0) {
                    // the cache cannot give memory back: make it again, smaller (a target context, so the default context type)
                    const bool can_resize = moe_cache->resizable();
                    moe_cache.reset();
                    cparams.moe_cache_size -= r.reserve;
                    moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share,
                        LLAMA_CONTEXT_TYPE_DEFAULT, can_resize);
                    sched_need_reserve = true;
                    sched_reserve();
                    moe_cache->warm();
                    lm_buf_normal = 0;
                    lm_buf_normal_dev.clear();
                    for (auto & b : backend_ptrs) {
                        if (llama_lm_buf_is_host(b)) {
                            continue;
                        }
                        lm_buf_normal += ggml_backend_sched_get_buffer_size(sched.get(), b);
                        lm_buf_normal_dev.emplace_back(b, ggml_backend_sched_get_compute_buffer_size(sched.get(), b));
                    }
                    LLAMA_LOG_INFO("%s: MoE cache: %.2f MiB kept free for layer-major prompts (" LLAMA_LM_RESERVE_AUTO_MARKER ")\n", __func__,
                        r.reserve/1048576.0);
                }
            }
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }

        if (kv_lend.active) {
            kv_lend_set_budget();
        }
        if (kv_lend_src) {
            kv_lend_dep_measure();
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // registered last, so that a constructor that throws leaves no dangling child in the parent
    if (sched_child) {
        ctx_parent->ctx_children.push_back(this);
    }
}

llama_context::~llama_context() {
    if (kv_lend_src) {
        auto & deps = kv_lend_src->kv_lend.deps;
        deps.erase(std::remove(deps.begin(), deps.end(), this), deps.end());
    }
    if (kv_lend.active) {
        LLAMA_LOG_INFO("%s: KV lend: %d growths, %u of %u cells allocated at the end, %.1f ms spent growing\n", __func__,
            kv_lend.n_grow, kv_lend.n_phys, kv_lend.n_logical, kv_lend.t_grow_ms);
    }
    {
        std::lock_guard<std::mutex> lk(lm_ctx_mtx);
        lm_ctxs.erase(std::remove(lm_ctxs.begin(), lm_ctxs.end(), this), lm_ctxs.end());
    }
    if (n_small_plan_saves > 0) {
        LLAMA_LOG_INFO("%s: kept graph plans (LLAMA_SCHED_SIZE_CACHE): %" PRIu64 " saved, %" PRIu64 " restored, %" PRIu64 " no longer valid\n",
            __func__, n_small_plan_saves, n_small_plan_restores, n_small_plan_stale);
    }
    experts_at::log(*this);

    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();
    llama_kv_hot_ubatch_scope::forget(this);

    sched_slots_free();

    // the MoE cache reads its counters from the devices
    moe_cache.reset();

    // the children allocate their graphs in the compute buffers of this context, they must be freed first
    GGML_ASSERT(ctx_children.empty());

    if (sched_child) {
        auto & children = ctx_parent->ctx_children;
        children.erase(std::remove(children.begin(), children.end(), this), children.end());
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if ((sched_child || !ctx_children.empty() || sched_encoder) && size_act > size_exp) {
                // shared compute buffers also fit the graphs of the parent or child contexts and of an encoder
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, shared with the parent or child contexts, expectation %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

bool llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            // ACCEL devices run ops of the CPU layers
            const bool is_cpu_accel = device_fused && device_layer &&
                ggml_backend_dev_type(device_fused) == GGML_BACKEND_DEVICE_TYPE_ACCEL &&
                ggml_backend_dev_type(device_layer) == GGML_BACKEND_DEVICE_TYPE_CPU;

            if (device_fused != device_layer && !is_cpu_accel) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    bool fa_auto_disabled = false;
    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
        fa_auto_disabled = !cparams.flash_attn;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        if (cparams.fused_kv_rows && cparams.kv_unified) {
            for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
                if (node.op == LLM_FUSED_OP_FLASH_ATTN) {
                    kv_rows_active = false;
                    break;
                }
                if (node.op == LLM_FUSED_OP_FLASH_ATTN_KV_ROWS) {
                    kv_rows_active = true;
                }
            }
        }
        cparams.swa_rows = cparams.swa_rows && cparams.fused_kv_rows;
        if (cparams.swa_rows) {
            LLAMA_LOG_INFO("%s: a step of a few tokens reads only the cells inside the sliding window (LLAMA_SWA_KV_MAX=0 turns it off)\n", func);
        }
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
        if (cparams.qsa_bit_mask) {
            if (cparams.flash_attn && cparams.fused_top_k_mask && !cparams.fused_kv_rows && (cparams.kv_unified || cparams.n_seq_max == 1) &&
                    cparams.n_ubatch >= 32) {
                resolve(llm_fused_op_qsa_bit_mask_probe, cparams.qsa_bit_mask);
            } else {
                cparams.qsa_bit_mask = false;
            }
        }
    }

    if (cparams.auto_fcdw) {
        resolve(llm_fused_op_conv_2d_dw_probe, cparams.fused_conv_2d_dw);
        cparams.auto_fcdw = false;
    }

    if (cparams.auto_fop) {
        resolve(llm_fused_op_out_prod_probe, cparams.fused_out_prod);
        cparams.auto_fop = false;
    }

    return fa_auto_disabled;
}

void llama_context::resolve_act_type(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    cparams.act_type = GGML_TYPE_F32;

    if (cparams.act_type_req == GGML_TYPE_F32) {
        return;
    }

    const ggml_type act_type = cparams.act_type_req;

    std::string reason;
    std::set<ggml_backend_dev_t> devs;

    if (!llm_arch_supports_act_bf16(model.arch)) {
        reason = "the model architecture is not supported";
    } else if (loras && !loras->empty()) {
        reason = "LoRA adapters are not supported";
    } else if (cparams.cb_eval) {
        // eval callbacks (imatrix, cvector-generator) read the activations as F32
        reason = "eval callbacks are not supported";
    } else if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        reason = "the tensor split mode is not supported";
    } else if (!cparams.offload_kqv) {
        reason = "the KV cache must be offloaded";
    } else if (cparams.moe_cache_size > 0) {
        reason = "the MoE cache is not supported";
    } else {
        // the CPU backend accepts most ops with any type in supports_op, so the check below cannot test the layers on the CPU
        for (int il = 0; il <= (int) model.hparams.n_layer_all; ++il) {
            ggml_backend_dev_t dev = il < (int) model.hparams.n_layer_all ? model.dev_layer(il) : model.dev_output();
            if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                reason = il < (int) model.hparams.n_layer_all ? "layer " + std::to_string(il) + " is on the CPU" : "the output layer is on the CPU";
                break;
            }
            devs.insert(dev);
        }
    }

    // every op of the prompt and token graphs that reads or writes the activation type must be supported by the device that runs it
    // the graphs are checked before they reach the scheduler, which aborts on an op that no backend supports
    if (reason.empty()) {
        // the device of a weight or KV tensor that a GPU uses in place, else nullptr
        auto buffer_dev = [](const ggml_tensor * t) -> ggml_backend_dev_t {
            t = t->view_src ? t->view_src : t;
            if (t->buffer == nullptr || llm_graph_buffer_cpu_only(t->buffer)) {
                return nullptr;
            }
            return ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
        };

        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        // the prompt graph with all sequences and with one, and the token graph
        std::vector<std::pair<uint32_t, uint32_t>> shapes = { { n_tokens, n_seqs }, { n_seqs, n_seqs } };
        if (n_seqs > 1) {
            shapes.push_back({ n_tokens, 1 });
        }

        cparams.act_type = act_type;

        // the backends check the result type of a matmul, but not always the types of the other ops
        // so at least one matmul must write the activation type
        bool mm_writes_act = false;

        for (const auto & [n_tokens_probe, n_seqs_probe] : shapes) {
            ggml_cgraph * gf = graph_build_reserve(n_tokens_probe, n_seqs_probe, std::min(n_tokens_probe, cparams.n_outputs_max), mctx);
            if (!gf) {
                throw std::runtime_error("failed to build graph for the activation type check");
            }

            for (int i = 0; i < ggml_graph_n_nodes(gf) && reason.empty(); ++i) {
                const ggml_tensor * node = ggml_graph_node(gf, i);

                bool uses_act_type = node->type == act_type;
                ggml_backend_dev_t dev_node = nullptr;
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (node->src[j] == nullptr) {
                        continue;
                    }
                    uses_act_type = uses_act_type || node->src[j]->type == act_type;
                    dev_node = dev_node ? dev_node : buffer_dev(node->src[j]);
                }
                if (!uses_act_type) {
                    continue;
                }

                // a matmul with weights in host memory must read and write F32, see llm_graph_f32_act()
                // build_lora_mm() and build_lora_mm_id() do this, this check catches the other matmuls
                const bool is_mm = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID;
                const ggml_tensor * w = is_mm ? (node->src[0]->view_src ? node->src[0]->view_src : node->src[0]) : nullptr;
                if (w && w->buffer != nullptr && buffer_dev(w) == nullptr && (node->type == act_type || node->src[1]->type == act_type)) {
                    reason = format("the weights of %s (%s) are in host memory", ggml_op_desc(node), node->name);
                    break;
                }

                // a node with a weight or KV source runs on the device of that source, the others can run on any layer device
                ggml_backend_dev_t dev_bad = nullptr;
                if (dev_node) {
                    dev_bad = ggml_backend_dev_supports_op(dev_node, node) ? nullptr : dev_node;
                } else {
                    for (ggml_backend_dev_t dev : devs) {
                        if (!ggml_backend_dev_supports_op(dev, node)) {
                            dev_bad = dev;
                            break;
                        }
                    }
                }
                if (dev_bad) {
                    reason = format("%s (%s) is not supported on %s", ggml_op_desc(node), node->name, ggml_backend_dev_name(dev_bad));
                }
                mm_writes_act = mm_writes_act || (is_mm && node->type == act_type);
            }

            if (!reason.empty()) {
                break;
            }
        }

        if (reason.empty() && !mm_writes_act) {
            reason = format("no matmul writes a %s result", ggml_type_name(act_type));
        }

        cparams.act_type = GGML_TYPE_F32;
    }

    if (reason.empty()) {
        cparams.act_type = act_type;
    }

    // sched_reserve() runs again after setting changes, log only a new result
    const std::string msg = reason.empty() ?
        format("act_type = %s", ggml_type_name(act_type)) :
        format("act_type = %s is not used, %s - using f32", ggml_type_name(act_type), reason.c_str());
    if (msg != act_type_msg) {
        act_type_msg = msg;
        if (reason.empty()) {
            LLAMA_LOG_INFO("%s: %s\n", __func__, msg.c_str());
        } else {
            LLAMA_LOG_WARN("%s: %s\n", __func__, msg.c_str());
        }
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    // a draft context becomes a child of its parent when its first scheduler is created
    llama_context * parent = sched == nullptr ? sched_shared_parent() : nullptr;

    // the children allocate their graphs in the compute buffers of this scheduler, and a child in the ones of its parent:
    // neither is replaced (only a pipeline parallelism fallback replaces a scheduler, and both run without it)
    GGML_ASSERT(!sched || (ctx_children.empty() && !sched_child));

    ggml_backend_sched_t sched_next = parent != nullptr
        ? ggml_backend_sched_new_child(parent->sched.get(),
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload)
        : ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload);

    sched.reset(sched_next);

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);
    ggml_backend_sched_set_prefetch_callback(sched.get(), sched_prefetch_mode, this);
    ggml_backend_sched_set_prepare_ahead(sched.get(), prepare_ahead());
    // with the MoE cache a memory measurement counts the staging (see sched_reserve), the cache sizing leaves room for it
    if (moe_cache && getenv("GGML_SCHED_PREFETCH_HEADROOM_MIB") == nullptr) {
        ggml_backend_sched_set_prefetch_headroom(sched.get(), 0);
    }

    if (parent != nullptr) {
        sched_child = true;

        LLAMA_LOG_INFO("%s: sharing the compute buffers of the parent context\n", __func__);

        // the first reservation can grow the shared compute buffers
        sched_sync_family();
        compute_bufs_claim(false);
    }

    sched_params_cur = params;
}

void llama_context::sched_select(int kind) {
    if (kind == sched_kind) {
        return;
    }

    // the kinds share the compute buffers: the last graph of the other kind may still read what this one writes
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }

    {
        auto & slot = sched_slots[sched_kind];
        std::swap(slot.sched,              sched);
        std::swap(slot.gf_res_prev,        gf_res_prev);
        std::swap(slot.gf_res_prev_active, gf_res_prev_active);
    }
    {
        auto & slot = sched_slots[kind];
        std::swap(slot.sched,              sched);
        std::swap(slot.gf_res_prev,        gf_res_prev);
        std::swap(slot.gf_res_prev_active, gf_res_prev_active);
    }
    sched_kind = kind;

    // a meta backend (-sm tensor) maps the tensors of a graph to its per-device tensors when the graph is allocated, and the
    // graphs of the other kinds allocated and computed since then rotated these maps for the buffers they share with it
    // (the views of the KV cache): the graph kept for this kind would compute with nodes that are no longer mapped
    // (GGML_ASSERT(bcj.nodes[i]) in ggml_backend_meta_graph_compute), it is built and allocated again
    if (gf_res_prev_active != nullptr) {
        for (ggml_backend_t backend : backend_ptrs) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META) {
                gf_res_prev_active = nullptr;
                break;
            }
        }
    }

    if (!sched) {
        const auto & params = sched_params_cur;

        LLAMA_LOG_DEBUG("%s: new scheduler for graph kind %d\n", __func__, kind);

        // the graph kinds of a context share one set of compute buffers (of the parent if this context is a child): the memory
        // fitting counts the buffers of one scheduler per context
        ggml_backend_sched_t sched_bufs = sched_child ? ctx_parent->sched.get() : sched_slots_own_bufs() ? nullptr : sched_slots[0].sched.get();
        if (sched_bufs == nullptr) {
            sched.reset(ggml_backend_sched_new(
                    backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));
        } else {
            sched.reset(ggml_backend_sched_new_child(sched_bufs,
                    backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));
        }

        ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
        ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);
        ggml_backend_sched_set_prepare_ahead(sched.get(), prepare_ahead());

        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(graph_max_nodes());
        }
        gf_res_prev_active = nullptr;
    }
}

// the meta backend recycles the per-device tensors in the compute buffer, see sched_shared_parent
bool llama_context::sched_slots_own_bufs() const {
    return model.split_mode() == LLAMA_SPLIT_MODE_TENSOR;
}

void llama_context::sched_slots_free() {
    sched_select(0);

    for (auto & slot : sched_slots) {
        slot.gf_res_prev_active = nullptr;
        for (auto & res : slot.gf_res_prev) {
            res.reset();
        }
        slot.sched.reset();
    }
}

std::vector<std::pair<ggml_backend_t, size_t>> llama_context::moe_cache_borrow_reserve(const llama_memory_context_i * mctx, bool sched_created) {
    std::vector<std::pair<ggml_backend_t, size_t>> res;

    const std::vector<ggml_backend_t> backends = moe_cache->borrow_backends();
    if (backends.empty()) {
        return res;
    }

    // a decode step (one token per sequence) must be a small ubatch
    const uint32_t n_tokens = moe_cache->borrow_n_tokens();
    if (n_tokens == 0) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: every ubatch copies the host experts to the device\n", __func__);
        return res;
    }
    if (std::min(cparams.n_ctx, cparams.n_ubatch) <= n_tokens || cparams.n_seq_max > n_tokens) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: needs n_ubatch > %u and n_seq_max <= %u\n", __func__, n_tokens, n_tokens);
        return res;
    }

    // the buffers of the new scheduler are still empty, so this reserve gives the size that the small ubatches need
    // a ubatch of all the sequences works with a unified KV cache and with a stream per sequence, the size grows about linearly with its tokens
    const uint32_t n_seqs     = cparams.n_seq_max;
    const uint32_t n_measured = n_tokens/n_seqs*n_seqs;
    // without allocations, the reserve gives the sizes that the buffers would have, also for a scheduler that already has buffers
    const bool measure_only = model.no_alloc() || !sched_created;
    std::vector<size_t> sizes(backend_ptrs.size(), 0);
    if (!graph_reserve(n_measured, n_seqs, std::min(n_measured, cparams.n_outputs_max), mctx, measure_only, measure_only ? sizes.data() : nullptr)) {
        LLAMA_LOG_WARN("%s: the MoE cache does not use the compute buffer: failed to reserve a small ubatch graph\n", __func__);
        return res;
    }
    for (ggml_backend_t backend : backends) {
        const size_t ib   = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t size = measure_only ? sizes[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        res.emplace_back(backend, (size_t) ((uint64_t) size*n_tokens/n_measured));
    }
    return res;
}

// what sched_shared_parent needs of each of the two contexts
bool llama_context::sched_shareable() const {
    // also without allocations, where the MoE cache only tells what it would keep in the compute buffers
    if (moe_cache && moe_cache->borrow_size(nullptr) > 0) {
        return false;
    }

    {
        // off by default, LLAMA_SHARE_COMPUTE_BUFFERS=1 turns it on; the memory fitting asks here too (llama_get_compute_shareable)
        const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
        if (env == nullptr || atoi(env) == 0) {
            return false;
        }
    }

    // KV lending and buffer sharing exclude each other, see "KV-tail lending" (LLAMA_SHARE_COMPUTE_BUFFERS=1 keeps the sharing)
    if (kv_lend.active || kv_lend.planned) {
        return false;
    }

    // pipeline parallelism keeps several copies of the split inputs in flight
    return !cparams.pipeline_parallel;
}

// a context with a parent (the target of a draft context: MTP, DFlash, Eagle3, a draft model) never computes at the same
// time as it, so it can allocate its graphs in the compute buffers of the parent
llama_context * llama_context::sched_shared_parent() const {
    llama_context * parent = ctx_parent;
    if (parent == nullptr) {
        return nullptr;
    }

    // a draft graph can overwrite the experts that the parent keeps between decode steps
    if (parent->moe_cache && parent->moe_cache->borrow_active()) {
        LLAMA_LOG_INFO("%s: the MoE cache uses the parent compute buffers, not sharing them\n", __func__);
        return nullptr;
    }

    if (!sched_shareable() || !parent->sched_shareable()) {
        return nullptr;
    }

    // the meta backend (split mode tensor) keeps the per-device tensors of a graph in the compute buffer and recycles them
    // when it builds another graph, so every allocation in a shared buffer would force both contexts to rebuild their graphs
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || parent->get_model().split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        LLAMA_LOG_INFO("%s: split mode tensor, not sharing the parent compute buffers\n", __func__);
        return nullptr;
    }

    bool ok = parent->sched != nullptr && parent->backend_ptrs.size() == backend_ptrs.size();

    for (size_t i = 0; ok && i < backend_ptrs.size(); i++) {
        ok = ggml_backend_get_device(backend_ptrs[i]) == ggml_backend_get_device(parent->backend_ptrs[i]) &&
            backend_buft[i] == parent->backend_buft[i];
    }

    if (!ok) {
        LLAMA_LOG_INFO("%s: the parent context uses other backends, not sharing its compute buffers\n", __func__);
        return nullptr;
    }

    return parent;
}

bool llama_context::sched_encoder_shareable() const {
    {
        const char * env = getenv("LLAMA_SHARE_ENCODER_BUFFERS");
        if (env == nullptr || atoi(env) == 0) {
            return false;
        }
    }

    // the experts that the MoE cache keeps in the compute buffers would be lost with every picture
    if (moe_cache && moe_cache->borrow_size(nullptr) > 0) {
        return false;
    }

    // a lent KV counts on compute buffers that it can free and make again at another size
    if (kv_lend.active || kv_lend.planned) {
        return false;
    }

    // the schedulers must have the same devices: one GPU and the CPU
    return !cparams.pipeline_parallel && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR && backend_ptrs.size() == 2 &&
        ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs.back())) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

ggml_backend_sched_t llama_context::sched_encoder_attach(ggml_backend_dev_t dev) {
    if (!sched || sched_child || dev == nullptr || !sched_encoder_shareable() || ggml_backend_get_device(backend_ptrs.front()) != dev) {
        return nullptr;
    }
    sched_encoder = true;
    return sched.get();
}

void llama_context::sched_encoder_claim() {
    std::lock_guard<std::mutex> compute_lock(compute_mtx);

    // the logits rows and the expert routing that are not read yet, of this context and of its draft contexts
    compute_bufs_claim(true);

    // the queued reads of the last decode (sampled tokens, embeddings) and uploads of the next one
    ggml_backend_sched_synchronize(sched.get());

    // a kept graph stays usable: its addresses change only with the buffers, and all its inputs are set again for each ubatch,
    // as between a context and its draft context
}

ggml_backend_dev_t llama_context::compute_visit_device() const {
    ggml_backend_dev_t res = nullptr;
    size_t res_free = 0;
    for (ggml_backend_t backend : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        size_t n_free = 0, n_total = 0;
        ggml_backend_dev_memory(dev, &n_free, &n_total);
        if (res == nullptr || n_free > res_free) {
            res = dev;
            res_free = n_free;
        }
    }
    return res;
}

ggml_backend_sched_t llama_context::compute_visit_begin(ggml_backend_dev_t dev) {
    // the schedulers must have the same devices: one GPU and the CPU
    if (!sched || sched_child || opt_ctx || dev == nullptr || model.no_alloc() || cparams.pipeline_parallel ||
            model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || backend_ptrs.size() != 2 || ggml_backend_get_device(backend_ptrs.front()) != dev ||
            ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs.back())) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        return nullptr;
    }
    std::unique_lock<std::mutex> compute_lock(compute_mtx);

    // what the last decodes left in the compute buffers, see sched_encoder_claim
    lm_kept_drop();
    compute_bufs_claim(true);
    ggml_backend_sched_synchronize(sched.get());
    if (moe_cache) {
        moe_cache->borrow_invalidate(); // the experts it keeps there are read again
    }

    visit_sizes.clear();
    for (ggml_backend_t backend : backend_ptrs) {
        visit_sizes.push_back(ggml_backend_sched_get_compute_buffer_size(sched.get(), backend));
    }
    size_t n_total = 0;
    ggml_backend_dev_memory(dev, &visit_free, &n_total);
    compute_lock.release(); // held until compute_visit_end
    return sched.get();
}

// some drivers give freed memory back up to about 30 ms late: an allocation right after the release needs both for that time
void llama_context::visit_release_wait(size_t free) {
    ggml_backend_sched_release_buffers(sched.get());
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs.front());
    for (int i = 0; i < 50; ++i) {
        size_t n_free = 0, n_total = 0;
        ggml_backend_dev_memory(dev, &n_free, &n_total);
        if (n_free >= free) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

void llama_context::compute_visit_shrink() {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs.front());
    size_t n_free = 0, n_total = 0;
    ggml_backend_dev_memory(dev, &n_free, &n_total);
    const size_t size = ggml_backend_sched_get_compute_buffer_size(sched.get(), backend_ptrs.front());
    visit_release_wait(n_free + size - size/8);
}

void llama_context::compute_visit_end() {
    // buffers of another size than before: a lent KV and the MoE cache count on the memory next to them
    if (ggml_backend_sched_get_compute_buffer_size(sched.get(), backend_ptrs.front()) != visit_sizes.front()) {
        visit_release_wait(visit_free + visit_sizes.front() - visit_sizes.front()/8);
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            if (visit_sizes[i] > 0 && !ggml_backend_sched_alloc_released(sched.get(), backend_ptrs[i], visit_sizes[i])) {
                LLAMA_LOG_DEBUG("%s: the next graph allocates the compute buffer of %.2f MiB\n", __func__, visit_sizes[i]/1048576.0);
            }
        }
        gf_res_prev_active = nullptr;
    }
    compute_mtx.unlock();
}

// LLAMA_PREPARE_AHEAD=1 (default off): the next ubatch is built, planned and queued while the device still computes the last one. Not with the MoE
// cache, whose uploads and lookups read what the last graph left
bool llama_context::prepare_ahead() const {
    static const bool on = [] { const char * e = getenv("LLAMA_PREPARE_AHEAD"); return e != nullptr && atoi(e) != 0; }();
    return on && !moe_cache && !kv_lend.active && !cparams.pipeline_parallel;
}

void llama_context::sched_follow_family() {
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        ggml_backend_sched_follow(sched.get(), root->sched.get());
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            ggml_backend_sched_follow(sched.get(), child->sched.get());
        }
    }
}

void llama_context::sched_sync_family() {
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        ggml_backend_sched_synchronize(root->sched.get());
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            ggml_backend_sched_synchronize(child->sched.get());
        }
    }
}

void llama_context::sched_reserve() {
    // the contexts that share the compute buffers must be done with them, before this context uses or grows them
    sched_sync_family();

    if (!sched_need_reserve) {
        return;
    }
    lm_kept_drop();

    // a reservation can reallocate the compute buffers, also between two decodes (KV growth before a state is restored)
    compute_bufs_claim(true);

    sched_need_reserve = false;

    sampling.reserved_nodes.clear();
    for (const auto & [seq_id, smpl] : sampling.samplers) {
        sampling.reserved_nodes[seq_id] = llama_sampler_backend_n_nodes(smpl);
    }

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    sched_slots_free();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = llama_kvu_rs_reserve_seqs(memory.get(), cparams.n_seq_max);  // pin-kvu-rsrows
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    // with the MoE cache only the first reserve creates the scheduler (no pipeline parallelism), the later ones reuse it
    const bool sched_created = !sched;

    sched_new({
        /*.max_nodes  =*/ lm_enabled ? max_nodes*(size_t) (lm_ub_max + 1) : max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });
    // the usual graphs keep a table of their own size (the large one slows the decode)
    if (lm_enabled) {
        ggml_backend_sched_set_hash_size_small(sched.get(), max_nodes);
    }

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // the fused-op probes use F32 activations, the activation type is resolved after them
    // a fused op without a BF16 version on its device makes the whole context use F32, the op is not unfused
    cparams.act_type = GGML_TYPE_F32;

    // auto flash attention is resolved only in the first reserve, before anything is stored in the memory
    const bool fa_auto_disabled = resolve_fused_ops(mctx.get(), n_seqs);

    // the memory was created before auto flash attention was resolved, with V laid out for flash attention;
    // without it that layout costs a full V transpose per layer and token, so recreate the (still empty) memory
    if (fa_auto_disabled && memory) {
        LLAMA_LOG_INFO("%s: flash attention disabled, recreating the memory with transposed V\n", __func__);
        mctx.reset();
        memory.reset();
        {
            llama_kv_seq_resident_scope seq_res_scope(cparams.n_seq_resident);  // [TAG_KVU_RESIDENT]
            memory.reset(llama_kv_hot_create_memory(model, params_mem, cparams));
        }
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // only the recreate above uses the memory parameters
    params_mem.mem_other = nullptr;

    resolve_act_type(mctx.get(), n_seqs);

    // the MoE cache borrows the part of the compute buffer that only the large ubatches use
    // only the main decoder uses the borrowed layers
    // without allocations nothing is borrowed, the cache only tells what it would borrow (see llama_get_moe_cache_borrow_size)
    std::vector<std::pair<ggml_backend_t, size_t>> borrow_need;
    // a cache that was made again (KV lending, the layer-major reserve) borrows again, unless a draft context allocates in these buffers
    const bool sched_lent_to_child = std::any_of(ctx_children.begin(), ctx_children.end(), [](const llama_context * c) { return c->sched_child; });
    if (!sched_child && !sched_lent_to_child && !sched_encoder && moe_cache && !moe_cache->borrow_asked() && memory && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training) {
        borrow_need = moe_cache_borrow_reserve(mctx.get(), sched_created);
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // the margin covers the small graphs that need more than the measured one, and the alignment and padding of the banks
    for (const auto & [backend, need] : borrow_need) {
        const size_t ib     = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t have   = model.no_alloc() ? backend_buf_exp_size[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        const size_t margin = need/4;
        LLAMA_LOG_INFO("%s: %s compute buffer = %.2f MiB, the small ubatches need %.2f MiB + %.2f MiB margin\n", __func__,
                ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0);
        moe_cache->borrow(backend, have > need + margin ? have - need - margin : 0, model.no_alloc());
    }

    // fill the MoE cache after borrowing, before the first graph; no_alloc probes skip it
    if (sched_created && !sched_child && moe_cache && memory &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training && !model.no_alloc()) {
        moe_cache->warmup();
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;

        // Inkling 2 decodes one token of a unified multi-sequence cache dense, the tg graph above is banded
        if (n_seqs > 1 && cparams.flash_attn && cparams.kv_unified &&
                (model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP)) {
            std::vector<size_t> sizes(backend_buf_exp_size.size(), 0);
            if (!graph_reserve(1, 1, 1, mctx.get(), model.no_alloc(), model.no_alloc() ? sizes.data() : nullptr)) {
                throw std::runtime_error("failed to allocate compute tg buffers");
            }
            for (size_t i = 0; i < sizes.size(); ++i) {
                backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i], sizes[i]);
            }
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));

    if (kv_lend_draft_free && !sched_child && !model.no_alloc()) {
        LLAMA_LOG_INFO("%s: KV lend: the draft context gives these compute buffers back, each graph allocates what it needs (LLAMA_KV_LEND_DRAFT=1)\n", __func__);
        ggml_backend_sched_release_buffers(sched.get());
        gf_res_prev_active = nullptr;
    }
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // the update graphs compute in the compute buffers, also outside of a decode (llama_memory_update)
        compute_bufs_claim(true);

        gf_small_epoch++;

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;
        for (auto & slot : sched_slots) {
            for (auto & res : slot.gf_res_prev) {
                if (res) {
                    res->reset();
                }
            }
            slot.gf_res_prev_active = nullptr;
        }

        // the memory update graphs use the compute buffer without the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = llama_kvu_rs_reserve_seqs(memory.get(), cparams.n_seq_max);  // pin-kvu-rsrows
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        std::vector<size_t> sizes_prev;
        for (ggml_backend_t backend : backend_ptrs) {
            sizes_prev.push_back(ggml_backend_sched_get_buffer_size(sched.get(), backend));
        }

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }

        // the memory module can raise its worst case with an update
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const size_t size = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            if (size > sizes_prev[i]) {
                backend_buf_exp_size[i] = size;
                LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(backend_buft[i]), size / 1024.0 / 1024.0);
            }
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    logits_dev_fetch(0, n_outputs);

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        logits_dev_fetch(j, 1);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

void llama_context::synchronize_sampling() {
    if (!sampling.outputs_ready) {
        synchronize();
        sampling.outputs_ready = true;
    }
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_nextn();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        // samplers are attached but returned no logits: no row has any
        return sampling.logits_count.empty() ? model.vocab.n_tokens() : 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

bool llama_context::set_embeddings_layer_inp_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // only the hyper-connection graphs have an attention input that differs from the layer input
    if (value && model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }

    if (cparams.embeddings_layer_inp_attn != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_attn = value;

    return true;
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

void llama_context::set_dflash2_head_full(bool value) {
    cparams.dflash2_head_full = value;
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & dev : model.devices) {
        if (ggml_backend_dev_supports_buft(dev.dev, buft)) {
            return true;
        }
    }

    if (backend_cpu && ggml_backend_supports_buft(backend_cpu, buft)) {
        return true;
    }

    // backends also includes the devices added only for ctx_other, e.g. the target's GPU when the draft is on another GPU.
    // On a simple device the rows are gathered there and only they are copied.
    // A meta (tensor split) buffer would be copied whole before GET_ROWS, the host copies are faster then.
    ggml_backend_dev_t src_dev = ggml_backend_buft_get_device(buft);
    if (src_dev == nullptr || ggml_backend_dev_type(src_dev) == GGML_BACKEND_DEVICE_TYPE_META) {
        return false;
    }
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

// A layer-major n_batch raise above the default window (LLAMA_MOE_LAYER_MAJOR_BATCH, a -b above 4096) grows the device buffers
// that hold one row per batch token and are allocated after the fit placed the MoE cache: the DFlash target features
// (n_layers x n_embd floats per token) and the MTP h_nextn rows (n_embd_out floats). The fit did not price them, so the cache
// kept that memory: on an RTX 4090 (Qwen4-35B-A3B + DFlash2, n_batch 16384: 640 MiB of target features) the device ran out on
// the first prompt (cudaGraphInstantiate out of memory). Before such a buffer is allocated, n_batch is capped to the largest
// multiple of n_ubatch whose rows leave LLAMA_MOE_LAYER_MAJOR_BATCH_FLOOR_MIB (default 384) of the device free; never below the
// 4096 window. Nothing comes out of the MoE cache. With n_ubatch dividing the old n_batch the ubatch boundaries stay, so the
// outputs are those of the raised n_batch. Measured: 4090 DFlash, free when the features are allocated ~750 MiB, the default
// window then leaves 248 MiB at the start of a group, n_batch 9216 (360 MiB of features) ran, 16384 (640 MiB) did not.
// LLAMA_MOE_LAYER_MAJOR_BATCH_CAP=0: off (the old behaviour)
void llama_context::lm_batch_cap(size_t row_bytes, size_t rows_extra, ggml_backend_dev_t dev, const char * what) {
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_MOE_LAYER_MAJOR_BATCH_CAP");
        return e == nullptr || atoi(e) != 0;
    }();
    static const size_t floor_bytes = [] {
        const char * e = getenv("LLAMA_MOE_LAYER_MAJOR_BATCH_FLOOR_MIB");
        return (size_t) std::max(0, e ? atoi(e) : 384) << 20;
    }();
    const uint32_t window = 4096;
    if (!enabled || dev == nullptr || row_bytes == 0 || cparams.moe_cache_size == 0 || cparams.n_batch <= window ||
            cparams.n_ubatch == 0 || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return;
    }
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    const size_t   need    = (size_t) (cparams.n_batch + rows_extra)*row_bytes;
    const uint32_t n_batch = llama_lm_batch_cap_rows(cparams.n_batch, cparams.n_ubatch, rows_extra, row_bytes, free, floor_bytes, window);
    if (n_batch >= cparams.n_batch) {
        return;
    }
    LLAMA_LOG_INFO("%s: %s of n_batch %u would take %.2f MiB of %.2f MiB free (floor %zu MiB): n_batch = %u for layer-major prompts (LLAMA_MOE_LAYER_MAJOR_BATCH_CAP=0: off)\n",
        __func__, what, cparams.n_batch, need/1048576.0, free/1048576.0, floor_bytes >> 20, n_batch);
    cparams.n_batch = n_batch;
    // the other per-token buffer follows the smaller n_batch
    if (layer_inp_dev != nullptr && layer_inp_dev->ne[1] > (int64_t) cparams.n_batch) {
        layer_inp_dev_alloc();
    }
    if (h_nextn_dev != nullptr && h_nextn_dev->ne[1] > (int64_t) (cparams.n_batch + cparams.n_seq_max)) {
        h_nextn_dev_alloc();
    }
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    lm_batch_cap((size_t) n_layer_inp*model.hparams.n_embd*sizeof(float), 0, model.dev_output(), "the DFlash target features");

    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

int64_t llama_context::get_h_nextn_tail_row() const {
    return h_nextn_dev != nullptr ? h_nextn_dev->ne[1] - (int64_t) cparams.n_seq_max : -1;
}

// LLAMA_MTP_ASYNC_HROWS=0 keeps the h_nextn row uploads and the reader's wait on the host, see h_nextn_dev_alloc()
static bool llama_h_nextn_async_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_MTP_ASYNC_HROWS");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

static bool llama_h_nextn_overlap_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_MTP_OVERLAP_TARGET");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return enabled;
}

int64_t llama_context::h_nextn_rows_base() const {
    static const bool enabled = [] {
        const char * e = llama_one_pass_env("LLAMA_MTP_HROWS_LEND", "1");
        return e != nullptr && atoi(e) != 0;
    }();
    const int64_t n_batch = cparams.n_batch;
    if (!enabled || !lm_prompt_lend || !moe_cache || !moe_cache->prompt_lendable()) {
        return n_batch;
    }
    return std::min<int64_t>(n_batch, std::max<int64_t>({ 2*(int64_t) cparams.n_ubatch, 2048, (int64_t) lm_window_max }));
}

bool llama_context::h_nextn_dev_fit(int64_t n_tokens) {
    if (h_nextn_dev == nullptr) {
        return true;
    }
    const int64_t n_extra = cparams.n_seq_max;
    const int64_t n_rows  = h_nextn_dev->ne[1] - n_extra;
    const int64_t n_base  = h_nextn_rows_base();
    if (n_tokens <= n_rows && !(h_nextn_grown && n_tokens <= n_base)) {
        return true;
    }
    // the rows of the last batch were read, or copied to the host, before this decode
    synchronize();
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_synchronize(h_nextn_backend);

    auto alloc = [&](int64_t n) {
        h_nextn_dev = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
        ggml_tensor * t = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(), n + n_extra);
        ggml_set_name(t, "h_nextn_dev");
        buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
        h_nextn_dev = buf_h_nextn_dev ? t : nullptr;
        return h_nextn_dev != nullptr;
    };
    const bool   grow = n_tokens > n_base;
    const size_t row  = h_nextn_dev->nb[1];
    size_t lent = 0;
    if (grow) {
        // LLAMA_MTP_HROWS_RESERVE_MIB: what stays free beside the grown rows (64 left 72 MiB at the lowest point on a 12 GB card)
        static const size_t reserve = [] {
            const char * e = getenv("LLAMA_MTP_HROWS_RESERVE_MIB");
            return (size_t) std::max(0, e != nullptr ? atoi(e) : 256) << 20;
        }();
        const size_t need    = (size_t) (n_tokens - n_rows)*row + reserve;
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(h_nextn_dev_dev, &free, &total);
        if (free < need) {
            lent = moe_cache->prompt_lend(h_nextn_backend, need - free, lm_prompt_lend_frac);
        }
    }
    if (!alloc(grow ? n_tokens : n_base)) {
        LLAMA_LOG_ERROR("%s: no memory for the h_nextn rows of %" PRId64 " tokens\n", __func__, n_tokens);
        if (!alloc(n_base)) {
            GGML_ABORT("the h_nextn buffer cannot be allocated again");
        }
        h_nextn_grown = false;
        return n_tokens <= n_base;
    }
    h_nextn_grown = grow;
    if (lm_verbose) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(h_nextn_dev_dev, &free, &total);
        LLAMA_LOG_INFO("%s: %" PRId64 " -> %" PRId64 " h_nextn rows (%.2f MiB), MoE cache lent %.2f MiB, %.2f MiB free (LLAMA_MTP_HROWS_LEND)\n", __func__, n_rows,
            grow ? n_tokens : n_base, (size_t) (h_nextn_dev->ne[1])*row/1048576.0, lent/1048576.0, free/1048576.0);
    }
    return true;
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();
    h_nextn_grown = false;

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
        buf_h_nextn_stage.reset();
        h_nextn_stage_used = 0;
        buf_h_nextn_read.reset();
        h_nextn_read_used  = 0;
        h_nextn_async      = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    // the rows are n_embd_nextn floats wide (4x n_embd_out for Qwen4): at n_embd_out 480 MiB passed as 120 and a 12 GB card ran out of
    // memory after a second 8K prompt. The call after this one counts the same rows at most as wide, so it finds nothing left to cap
    const bool rows_grow = h_nextn_rows_base() < (int64_t) cparams.n_batch; // the buffer does not follow n_batch: nothing to cap
    if (!rows_grow)
    lm_batch_cap(llama_lm_h_nextn_row_bytes(model.hparams), cparams.n_seq_max, h_nextn_dev_dev, "the MTP h_nextn rows");
    if (!rows_grow)
    lm_batch_cap((size_t) model.hparams.n_embd_out()*sizeof(float), cparams.n_seq_max, h_nextn_dev_dev, "the MTP h_nextn rows");

    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(), cparams.n_batch + cparams.n_seq_max);
    if (rows_grow) {
        h_nextn_dev->ne[1] = h_nextn_rows_base() + cparams.n_seq_max;
        h_nextn_dev->nb[2] = h_nextn_dev->nb[3] = h_nextn_dev->nb[1]*h_nextn_dev->ne[1];
    }
    ggml_set_name(h_nextn_dev, "h_nextn_dev");
    GGML_ASSERT(h_nextn_dev->nb[1] == llama_lm_h_nextn_row_bytes(model.hparams) && "the n_batch cap must count the rows at their width");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    // on the CUDA backends the rows set by the host are staged in pinned memory and queued on h_nextn_backend,
    // and the reader waits for them on its stream, so a speculative round needs no host wait to hand them over.
    // other backends keep the host waits: a device-side wait for a whole target batch can trip the Metal
    // command buffer timeout, and the async copy ordering of the rest is not verified
    {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(h_nextn_dev_dev);
        const char * reg_name = reg ? ggml_backend_reg_name(reg) : "";
        const bool cuda_like = strcmp(reg_name, "CUDA") == 0 || strcmp(reg_name, "ROCm") == 0 || strcmp(reg_name, "MUSA") == 0;
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(h_nextn_dev_dev);
        if (llama_h_nextn_async_enabled() && cuda_like && host_buft != nullptr) {
            buf_h_nextn_stage.reset(ggml_backend_buft_alloc_buffer(host_buft, cparams.n_seq_max*h_nextn_dev->nb[1]));
        }
        h_nextn_async = buf_h_nextn_stage != nullptr;
        if (h_nextn_async && llama_h_nextn_overlap_enabled()) {
            const size_t n_read_rows = std::max<size_t>(16, (size_t) cparams.n_seq_max * 4);
            buf_h_nextn_read.reset(ggml_backend_buft_alloc_buffer(host_buft, n_read_rows*h_nextn_dev->nb[1]));
        }
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

ggml_tensor * llama_context::load_shared_output() {
    LLAMA_LOG_WARN("%s: the target's output.weight is not the matrix of the MTP file, the draft reads its own (%.2f MiB, LLAMA_NEMOCHONK_MTP_SHARE_OUTPUT)\n",
            __func__, model.output_shared_bytes/1024.0/1024.0);
    ggml_init_params ip = { /*.mem_size =*/ ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ctx_tgt_placeholder.reset(ggml_init(ip));
    ggml_tensor * out = ggml_new_tensor_2d(ctx_tgt_placeholder.get(), model.output_shared_type, model.hparams.n_embd, model.vocab.n_tokens());
    ggml_set_name(out, "output.weight");
    ggml_backend_dev_t dev = model.dev_output();
    buf_tgt_placeholder.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_tgt_placeholder.get(), dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type()));
    if (!buf_tgt_placeholder) {
        throw std::runtime_error("no memory for the output.weight of the MTP file");
    }
    ggml_backend_buffer_set_usage(buf_tgt_placeholder.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream f(model.output_shared_path, std::ios::binary);
    f.seekg((std::streamoff) model.output_shared_offs);
    std::vector<uint8_t> chunk(64u << 20);
    for (size_t done = 0; done < ggml_nbytes(out); ) {
        const size_t n = std::min(chunk.size(), ggml_nbytes(out) - done);
        if (!f.read((char *) chunk.data(), (std::streamsize) n)) {
            throw std::runtime_error("cannot read output.weight from " + model.output_shared_path);
        }
        ggml_backend_tensor_set(out, chunk.data(), done, n);
        done += n;
    }
    return out;
}

void llama_context::set_draft_head_full(llama_seq_id seq_id, bool value) {
    if (seq_id < 0 || seq_id >= (llama_seq_id) cparams.n_seq_max) {
        return;
    }
    if (draft_head_full_seq.empty()) {
        draft_head_full_seq.assign(cparams.n_seq_max, 0);
    }
    draft_head_full_seq[seq_id] = value;
}

bool llama_context::mtp_chain_begin(int32_t n, const float * noise) {
    const auto & hparams = model.hparams;
    const int il = (int) hparams.n_layer();

    // what the graph of the chain supports, see llama_model_qwen4exp::graph_mtp::build_chain
    if (n < 2 || n > llama_mtp_chain::n_max || (uint32_t) n > cparams.n_ubatch || cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP ||
            model.arch != LLM_ARCH_QWEN4EXP || hparams.n_layer_nextn != 1 || hparams.indexer_kpool == 0 || hparams.dsv4_compress_ratios[il] == 0 ||
            moe_cache || !loras->empty() || cparams.training || cparams.embeddings || cparams.embeddings_nextn_dev || !cparams.embeddings_nextn_masked ||
            cparams.cb_eval != nullptr || !cparams.flash_attn || !cparams.causal_attn || sched_params_cur.parallel ||
            (!cparams.kv_unified && cparams.n_seq_max > 1) || !cparams.kv_offload_dir.empty()) {
        return false;
    }

    if (!mtp_chain_tried) {
        mtp_chain_tried = true;

        ggml_tensor * tok = model.tok_embd ? model.tok_embd : cparams.tok_embd_tgt;
        ggml_tensor * out = model.output   ? model.output   : cparams.output_tgt;
        ggml_backend_dev_t dev = model.dev_layer(il);
        if (!tok || !out || !tok->buffer || !dev) {
            return false;
        }

        auto chain = std::make_unique<llama_mtp_chain>();
        const auto * dh = model.get_draft_head(out, cparams.n_ubatch);
        const bool sub = dh != nullptr && dh->extra_w == nullptr && loras->empty();

        ggml_init_params ip = { /*.mem_size =*/ 2*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        chain->ctx.reset(ggml_init(ip));

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        const bool on_cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        const bool host   = ggml_backend_buffer_is_host(tok->buffer);
        if (on_cpu ? host : ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tok->buffer)) == dev) {
            chain->tok_embd = tok;
        } else if (host && props.caps.buffer_from_host_ptr) {
            // the same memory, without a copy
            ggml_backend_buffer_ptr buf(ggml_backend_dev_buffer_from_host_ptr(dev, tok->data, ggml_nbytes(tok), ggml_nbytes(tok)));
            if (buf) {
                ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_tensor * t = ggml_new_tensor(chain->ctx.get(), tok->type, GGML_MAX_DIMS, tok->ne);
                ggml_set_name(t, "mtp_chain.token_embd");
                if (ggml_backend_tensor_alloc(buf.get(), t, tok->data) == GGML_STATUS_SUCCESS) {
                    chain->tok_embd = t;
                    chain->bufs.push_back(std::move(buf));
                }
            }
        }
        if (!chain->tok_embd) {
            LLAMA_LOG_WARN("%s: the drafter's device cannot read the token embedding, each draft is a graph of its own\n", __func__);
            return false;
        }
        if (sub) {
            const int64_t n_sub = ggml_nelements(dh->d2t);
            std::vector<int64_t> d2t(n_sub);
            ggml_backend_tensor_get(dh->d2t, d2t.data(), 0, n_sub*sizeof(int64_t));
            const std::vector<int32_t> ids(d2t.begin(), d2t.end());

            ggml_tensor * t = ggml_new_tensor_1d(chain->ctx.get(), GGML_TYPE_I32, n_sub);
            ggml_set_name(t, "mtp_chain.ids");
            auto * buft = ggml_backend_dev_buffer_type(dev);
            ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, t)));
            if (!buf || ggml_backend_tensor_alloc(buf.get(), t, ggml_backend_buffer_get_base(buf.get())) != GGML_STATUS_SUCCESS) {
                return false;
            }
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(t, ids.data(), 0, n_sub*sizeof(int32_t));
            chain->ids = t;
            chain->bufs.push_back(std::move(buf));
        }
        mtp_chain = std::move(chain);
        LLAMA_LOG_INFO("%s: all drafts of a step run in one graph (token embedding %s, %" PRId64 " of %d output rows)\n", __func__,
                mtp_chain->tok_embd == tok ? "in place" : "mapped", mtp_chain->ids ? ggml_nelements(mtp_chain->ids) : (int64_t) model.vocab.n_tokens(), (int) model.vocab.n_tokens());
    }
    if (!mtp_chain) {
        return false;
    }

    mtp_chain->n   = n;
    mtp_chain->res = nullptr;
    mtp_chain->noise.clear();
    if (noise) {
        mtp_chain->noise.assign(noise, noise + (size_t) n*llama_mtp_chain::n_cand);
    }
    cparams.mtp_chain = mtp_chain.get();
    return true;
}

int32_t llama_context::mtp_chain_end(llama_token * ids, llama_token * cand, float * logits) {
    if (cparams.mtp_chain == nullptr) {
        return 0;
    }
    cparams.mtp_chain = nullptr;

    const auto * res = mtp_chain->res;
    mtp_chain->res = nullptr;
    const int32_t n = mtp_chain->n;
    if (res == nullptr || (int32_t) res->t_chain_id.size() != n) {
        return 0;
    }
    ggml_backend_sched_synchronize(sched.get());
    for (int32_t i = 0; i < n; ++i) {
        ggml_backend_tensor_get(res->t_chain_id    [i], ids    + i,                                      0, sizeof(int32_t));
        ggml_backend_tensor_get(res->t_chain_cand  [i], cand   + (size_t) i*llama_mtp_chain::n_cand,     0, llama_mtp_chain::n_cand*sizeof(int32_t));
        ggml_backend_tensor_get(res->t_chain_logits[i], logits + (size_t) i*llama_mtp_chain::n_cand,     0, llama_mtp_chain::n_cand*sizeof(float));
    }
    return n;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::set_logits_topk(int32_t k) {
    // LLAMA_LOGITS_TOPK=0 keeps it off, =1 allows it on any GPU backend; by default only on CUDA, where it is measured
    static const int env = [] {
        const char * e = getenv("LLAMA_LOGITS_TOPK");
        return e == nullptr ? -1 : atoi(e);
    }();
    const bool disabled = env == 0;

    const int64_t n_vocab = model.vocab.n_tokens();

    bool ok = !disabled && k > 0 && k < n_vocab;

    // only worth it when the logits live on a GPU that computes top-k itself (else the scheduler copies the rows anyway)
    ggml_backend_dev_t dev = model.dev_output();
    if (ok) {
        ok = dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
    }
    if (ok && env != 1) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        ok = reg != nullptr && strcmp(ggml_backend_reg_name(reg), "CUDA") == 0;
    }
    if (ok) {
        ggml_init_params ip = { ggml_tensor_overhead()*8, nullptr, true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_tensor * lg  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_vocab, LLAMA_LOGITS_TOPK_MAX_ROWS);
        ggml_tensor * ids = ggml_top_k(ctx0, lg, k);
        ggml_tensor * val = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, lg, 1, n_vocab, LLAMA_LOGITS_TOPK_MAX_ROWS), ids);
        ggml_tensor * sum = ggml_sum_rows(ctx0, lg);
        ok = ggml_backend_dev_supports_op(dev, ids) && ggml_backend_dev_supports_op(dev, val) && ggml_backend_dev_supports_op(dev, sum);
        ggml_free(ctx0);
    }

    const uint32_t k_new = ok ? (uint32_t) k : 0;
    if (cparams.logits_topk != k_new) {
        sched_need_reserve = true;
    }
    cparams.logits_topk = k_new;

    // LLAMA_LOGITS_BSUM=1 (default off): the graphs that compute the top-k also compute the block sums of exp(logit - max)
    // that llama_sampler_chain_draw_raw_bsum draws from (read once per process)
    static const bool bsum_env = [] {
        const char * e = getenv("LLAMA_LOGITS_BSUM");
        return e != nullptr && atoi(e) == 1;
    }();
    const bool bsum_new = bsum_env && k_new > 0;
    if (cparams.logits_bsum != bsum_new) {
        sched_need_reserve = true;
    }
    cparams.logits_bsum = bsum_new;
    if (bsum_env) {
        LLAMA_LOG_INFO("%s: LLAMA_LOGITS_BSUM=1: device block sums %s\n", __func__, bsum_new ? "on" : "off (no device top-k)");
    }
    logits_dev_drop();

    LLAMA_LOG_INFO("%s: k = %d -> %u\n", __func__, k, k_new);

    return ok || k == 0;
}

int32_t llama_context::get_logits_topk_ith(int32_t i, const llama_token ** ids, const float ** vals) {
    output_reorder();

    if (!logits_dev.on) {
        return 0;
    }

    try {
        const int64_t j = output_resolve_row(i);
        if (!std::isfinite(logits_dev.rowsum[j])) {
            return 0;
        }
        logits_dev.n_rows_topk++;
        *ids  = logits_dev.ids.data()  + j*logits_dev.k;
        *vals = logits_dev.vals.data() + j*logits_dev.k;
        return logits_dev.k;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
        return 0;
    }
}

int32_t llama_context::get_logits_bsum_ith(int32_t i, float * hi, const float ** bsum) {
    output_reorder();

    if (!logits_dev.on || logits_dev.nb == 0) {
        return 0;
    }

    try {
        const int64_t j = output_resolve_row(i);
        if (!std::isfinite(logits_dev.rowsum[j])) {
            return 0;
        }
        *hi   = logits_dev.bmax[j];
        *bsum = logits_dev.bsum.data() + j*logits_dev.nb;
        return logits_dev.nb;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
        return 0;
    }
}

bool llama_context::get_logits_part_ith(int32_t i, int32_t j0, int32_t n, float * dst) {
    output_reorder();

    const int64_t n_vocab = model.vocab.n_tokens();
    if (!logits_dev.on || logits.data == nullptr || logits_dev.t == nullptr || j0 < 0 || n <= 0 || j0 + n > n_vocab) {
        return false;
    }

    try {
        const int64_t j = output_resolve_row(i);
        if (logits_dev.have[j]) {
            memcpy(dst, logits.data + j*n_vocab + j0, n*sizeof(float));
            return true;
        }
        synchronize();
        ggml_backend_tensor_get(logits_dev.t, dst, (j*n_vocab + j0)*sizeof(float), n*sizeof(float));
        logits_dev.n_rows_part++;
        return true;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
        return false;
    }
}

void llama_context::logits_dev_fetch(int64_t row0, int64_t n_rows) {
    if (!logits_dev.on || logits.data == nullptr) {
        return;
    }

    const int64_t n_vocab = model.vocab.n_tokens();
    const int64_t row1    = std::min<int64_t>(row0 + n_rows, (int64_t) logits_dev.have.size());

    for (int64_t r = row0; r < row1; ++r) {
        if (logits_dev.have[r]) {
            continue;
        }
        int64_t r1 = r + 1;
        while (r1 < row1 && !logits_dev.have[r1]) {
            r1++;
        }
        synchronize();
        ggml_backend_tensor_get(logits_dev.t, logits.data + r*n_vocab, r*n_vocab*sizeof(float), (r1 - r)*n_vocab*sizeof(float));
        std::fill(logits_dev.have.begin() + r, logits_dev.have.begin() + r1, 1);
        logits_dev.n_rows_full += r1 - r;
        r = r1 - 1;
    }
}

bool llama_context::has_h_nextn_async_read() const {
    return h_nextn_dev != nullptr && h_nextn_async && buf_h_nextn_read != nullptr;
}

const float * llama_context::queue_h_nextn_rows(int64_t row0, int64_t n_rows) {
    if (h_nextn_dev == nullptr || !h_nextn_async || !buf_h_nextn_read || !ev_h_nextn_written_recorded ||
            row0 < 0 || n_rows <= 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return nullptr;
    }
    const size_t offset = (size_t) row0 * h_nextn_dev->nb[1];
    const size_t nbytes = (size_t) n_rows * h_nextn_dev->nb[1];
    const size_t n_read = ggml_backend_buffer_get_size(buf_h_nextn_read.get());
    if (h_nextn_read_used + nbytes > n_read) {
        return nullptr;
    }
    char * stage = (char *) ggml_backend_buffer_get_base(buf_h_nextn_read.get()) + h_nextn_read_used;
    ggml_backend_tensor_get_async(h_nextn_backend, h_nextn_dev, stage, offset, nbytes);
    h_nextn_read_used += nbytes;
    return (const float *) stage;
}

void llama_context::reset_h_nextn_stage() {
    h_nextn_stage_used = 0;
    h_nextn_read_used  = 0;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (h_nextn_async && ev_h_nextn_written_recorded) {
        // the decode writes and set_h_nextn_rows() uploads are all queued on h_nextn_backend, so a read queued
        // behind them and one wait for that stream replace the event wait plus the blocking copy
        const size_t offset = (size_t) row0 * h_nextn_dev->nb[1];
        const size_t nbytes = (size_t) n_rows * h_nextn_dev->nb[1];
        const size_t n_read = buf_h_nextn_read ? ggml_backend_buffer_get_size(buf_h_nextn_read.get()) : 0;
        if (buf_h_nextn_read && h_nextn_read_used == 0 && nbytes > 0 && nbytes <= n_read) {
            char * stage = (char *) ggml_backend_buffer_get_base(buf_h_nextn_read.get());
            ggml_backend_tensor_get_async(h_nextn_backend, h_nextn_dev, stage, offset, nbytes);
            ggml_backend_synchronize(h_nextn_backend);
            memcpy(out, stage, nbytes);
            h_nextn_stage_used = 0;
            return true;
        }
        ggml_backend_tensor_get_async(h_nextn_backend, h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
        ggml_backend_synchronize(h_nextn_backend);
        h_nextn_stage_used = 0;
        h_nextn_read_used  = 0;
        return true;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    const size_t offset = row0*h_nextn_dev->nb[1];
    const size_t nbytes = n_rows*h_nextn_dev->nb[1];
    const size_t n_stage = buf_h_nextn_stage ? ggml_backend_buffer_get_size(buf_h_nextn_stage.get()) : 0;
    if (h_nextn_async && nbytes <= n_stage) {
        if (h_nextn_stage_used + nbytes > n_stage) {
            // earlier uploads may still be reading the staging memory
            ggml_backend_synchronize(h_nextn_backend);
            h_nextn_stage_used = 0;
        }
        // a reader may still read these rows: the upload waits for it on the device
        if (ev_h_nextn_read_recorded) {
            ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
        }
        char * stage = (char *) ggml_backend_buffer_get_base(buf_h_nextn_stage.get()) + h_nextn_stage_used;
        memcpy(stage, data, nbytes);
        ggml_backend_tensor_set_async(h_nextn_backend, h_nextn_dev, stage, offset, nbytes);
        h_nextn_stage_used += nbytes;
        // the reader waits for this event before its decode, so it covers the upload too
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
        return true;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, offset, nbytes);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

// GGML_DISABLE_AUTO_GPU_SAMPLE=1: every sampler change re-reserves the scheduler, as before
static bool llama_sampler_keep_reserve() {
    static const bool keep = [] {
        const char * e = getenv("GGML_DISABLE_AUTO_GPU_SAMPLE");
        return e == nullptr || atoi(e) == 0;
    }();
    return keep;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    sampling.parked.erase(seq_id);

    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        // a sequence that had a sampler at least this large at the last reserve keeps it: a new reserve per
        // request rebuilds the scheduler and costs the first token about 10 ms on a large model
        const auto it = sampling.reserved_nodes.find(seq_id);
        if (!llama_sampler_keep_reserve() || it == sampling.reserved_nodes.end() || llama_sampler_backend_n_nodes(sampler) > it->second) {
            sched_need_reserve = true;
        }

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    // fewer nodes than reserved: the graphs are rebuilt (they key on the samplers), the reserve still fits
    if (!llama_sampler_keep_reserve()) {
        sched_need_reserve = true;
    }

    return true;
}

bool llama_context::set_sampler_parked(llama_seq_id seq_id, bool parked) {
    if (sampling.samplers.count(seq_id) == 0) {
        sampling.parked.erase(seq_id);
        return false;
    }

    // the graphs do not change: nothing is rebuilt or reserved
    if (parked) {
        sampling.parked[seq_id] = true;
    } else {
        sampling.parked.erase(seq_id);
    }

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

// LLAMA_SHARED_LOGITS_PRESERVE=0 disables preserving unfetched device logits across shared-compute-buffer siblings
static bool llama_shared_logits_preserve_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SHARED_LOGITS_PRESERVE");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

void llama_context::logits_dev_preserve() {
    if (!logits_dev.on || logits_dev.t == nullptr || logits_dev.t == logits_dev.t_save) {
        return;
    }
    bool any_unfetched = false;
    for (uint8_t h : logits_dev.have) {
        if (!h) {
            any_unfetched = true;
            break;
        }
    }
    if (!any_unfetched) {
        return;
    }

    const size_t nbytes = ggml_nbytes(logits_dev.t);
    ggml_backend_buffer_t src_buf = logits_dev.t->buffer;
    ggml_backend_buffer_type_t buft = src_buf ? ggml_backend_buffer_get_type(src_buf) : nullptr;
    if (buft == nullptr || nbytes == 0) {
        logits_dev_fetch(0, (int64_t) logits_dev.have.size());
        return;
    }

    if (!logits_dev.buf_save || ggml_backend_buffer_get_type(logits_dev.buf_save.get()) != buft ||
            ggml_backend_buffer_get_size(logits_dev.buf_save.get()) < nbytes) {
        logits_dev.buf_save.reset();
        logits_dev.ctx_save.reset();
        ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
        logits_dev.ctx_save.reset(ggml_init(ip));
        ggml_tensor * ts = ggml_new_tensor_1d(logits_dev.ctx_save.get(), GGML_TYPE_F32, (int64_t) (nbytes / sizeof(float)));
        ggml_set_name(ts, "logits_dev_save");
        logits_dev.buf_save.reset(ggml_backend_alloc_ctx_tensors_from_buft(logits_dev.ctx_save.get(), buft));
        if (!logits_dev.buf_save) {
            logits_dev.ctx_save.reset();
            logits_dev.t_save = nullptr;
            logits_dev_fetch(0, (int64_t) logits_dev.have.size());
            return;
        }
        logits_dev.t_save = ts;
    }

    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        logits_dev.t_save->ne[d] = logits_dev.t->ne[d];
        logits_dev.t_save->nb[d] = logits_dev.t->nb[d];
    }

    synchronize();
    ggml_backend_t b = model.dev_output() ? backend_from_dev(model.dev_output()) : nullptr;
    if (b != nullptr) {
        ggml_backend_tensor_copy_async(b, b, logits_dev.t, logits_dev.t_save);
        ggml_backend_synchronize(b);
    } else {
        ggml_backend_tensor_copy(logits_dev.t, logits_dev.t_save);
    }
    logits_dev.t = logits_dev.t_save;

    static std::atomic<uint64_t> n_preserved{0};
    if (n_preserved.fetch_add(1, std::memory_order_relaxed) == 0) {
        LLAMA_LOG_INFO("%s: preserved %.2f MiB unfetched device logits before shared compute buffer reuse (LLAMA_SHARED_LOGITS_PRESERVE=1)\n",
            __func__, nbytes / (1024.0 * 1024.0));
    }
}

static std::vector<int32_t> moe_ids_count(const ggml_tensor * w, const ggml_tensor * ids, bool prompt_cpu) {
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && ids->buffer != nullptr);
    std::vector<int32_t> ids_data;
    std::vector<int32_t> counts;
    ids_data.resize(ggml_nelements(ids));
    ggml_backend_tensor_get(ids, ids_data.data(), 0, ggml_nbytes(ids));
    counts.assign(w->ne[2], 0);
    for (const int32_t id : ids_data) {
        if (id == -1 && prompt_cpu) {
            continue; // on the CPU
        }
        GGML_ASSERT(id >= 0 && id < w->ne[2]);
        counts[id]++;
    }
    return counts;
}

void llama_context::compute_bufs_park(bool to_host) {
    if (to_host && llama_shared_logits_preserve_enabled()) {
        logits_dev_fetch(0, (int64_t) logits_dev.have.size());
    }
    bool synced = false;
    for (auto & [w, ids] : moe_cache_ids) {
        if (ids == nullptr) {
            continue;
        }
        if (!synced) {
            ggml_backend_sched_synchronize(sched.get());
            synced = true;
        }
        moe_cache_ids_counts[w] = moe_ids_count(w, ids, moe_cache->prompt_cpu() != nullptr);
        ids = nullptr;
    }
}

void llama_context::logits_dev_preserve_family() {
    if ((!sched_child && ctx_children.empty()) || !llama_shared_logits_preserve_enabled()) {
        return;
    }
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        root->logits_dev_preserve();
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            child->logits_dev_preserve();
        }
    }
}

void llama_context::compute_bufs_claim(bool self) {
    if (self) {
        compute_bufs_park(true);
        sched_sync_family();
    }
    // the logits rows of the whole family first, then what else each context keeps there
    logits_dev_preserve_family();
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        root->compute_bufs_park(false);
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            child->compute_bufs_park(false);
        }
    }
}

// LLAMA_ROWS_AHEAD: the tokens of the batch, for the rows of its later ubatches
void llama_context::rows_ahead_batch() {
    const llama_batch & b = balloc->get_batch();
    bool ok = b.token != nullptr && b.n_tokens > (int32_t) llama_rows_ahead::n_min;
    if (ok && !rows_ahead_checked) {
        // one device that computes, else the reader of the rows is not known
        ggml_backend_t backend = nullptr;
        int n = 0;
        for (auto & it : backends) {
            if (ggml_backend_dev_type(ggml_backend_get_device(it.get())) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                backend = it.get();
                n++;
            }
        }
        rows_ahead_checked = true;
        if (n == 1) {
            rows_ahead = llama_rows_ahead::create(model, backend, cparams.n_ubatch);
        }
    }
    if (!rows_ahead) {
        return;
    }
    for (int32_t i = 0; ok && i < b.n_tokens; ++i) {
        ok = b.n_seq_id[i] == 1 && b.seq_id[i][0] == b.seq_id[0][0] && (i == 0 || b.pos[i] > b.pos[i - 1]);
    }
    rows_ahead->batch(b.token, b.pos, ok ? b.n_tokens : 0);
    if (ok && next_tokens_pos == b.pos[b.n_tokens - 1] + 1) {
        rows_ahead->batch_add(next_tokens.data(), next_tokens_pos, next_tokens.size());
    }
    next_tokens_pos = -1;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    compute_bufs_claim(false);
    lm_kept_drop();

    // the graph kinds of a draft context alternate every draft step, see sched_slots
    const bool is_draft = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP || cparams.ctx_other != nullptr;
    if (is_draft && !graph_reuse_disable && !sched_params_cur.parallel) {
        sched_select(((ubatch.has_embd() || ubatch.embd_row) ? 1 : 0) | (gtype == LLM_GRAPH_TYPE_ENCODER ? 2 : 0));
    }

    llama_kv_hot_ubatch_scope hot_scope(this, [this]() { for (auto & backend : backends) { ggml_backend_synchronize(backend.get()); } });

    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    // a small ubatch reads the whole MoE cache (and its graph is chosen now): a prompt loan of cache slots goes back first
    if (moe_cache && ubatch.n_tokens <= llama_moe_cache::n_small_max && moe_cache->prompt_loaned()) {
        // the grown h_nextn rows are read after this decode: until then keep room for the CUDA graphs of the small ubatches, and for the compute
        // buffers of the draft context that a group took and that come back when it reads the rows (137 MiB for Qwen4). A one-pass prompt keeps what
        // its groups keep: with 192 MiB alone a 16 GB card went to 175 MiB free here, 384 MiB of rows beside a full cache
        if (h_nextn_grown) {
            static const char * floor_env = llama_one_pass_env("LLAMA_MOE_PROMPT_LEND_FLOOR_MIB", "400");
            static const size_t floor     = floor_env != nullptr ? (size_t) std::max(0, atoi(floor_env)) << 20 : 0;
            moe_cache->prompt_return(std::max((size_t) 192 << 20, floor));
        } else
        moe_cache->prompt_return();
    }

    auto * res = gf_small_select(ubatch, mctx, gtype);
    auto * gf  = res->get_gf();

    // one sequence drafting with the full head takes the ubatch off the restricted one (part of the topology, see allow_reuse)
    if (!draft_head_full_seq.empty()) {
        bool full = false;
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const llama_seq_id id = ubatch.seq_id_unq[s];
            full |= id >= 0 && id < (llama_seq_id) draft_head_full_seq.size() && draft_head_full_seq[id];
        }
        cparams.draft_head_full = full;
    }

    // the routing outputs of the previous graph were read before, if needed (see moe_cache_seed_begin)
    moe_cache_ids.clear();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    auto gparams = graph_params(res, ubatch, mctx, gtype);
    if (rows_ahead) {
        rows_ahead->begin();
        gparams.rows_ahead = rows_ahead.get();
    }

    // the copies of the experts are planned with the seed mode of the MoE cache (see sched_copy_all_experts)
    // the seed mode changes the copy plan only when the experts may be copied whole
    // the graph is no longer allocated if a context that shares the compute buffers reallocated them
    if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams) && (moe_cache_seed_graph == moe_cache_seed || !prefetch_experts) &&
        ggml_backend_sched_can_reuse(sched.get())) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
    } else {
        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        try {
            gf = model.build_graph(gparams);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: failed to build graph: %s\n", __func__, err.what());
            gf = nullptr;
        }

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
        gf_small_save(res);

        prefetch_n_tokens = ubatch.n_tokens;
        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            // a failed allocation can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
            if (moe_cache) {
                moe_cache->borrow_invalidate();
            }
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        gf_res_prev_active   = res;
        moe_cache_seed_graph = moe_cache_seed;
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        // the previous graph may still read the device input
        if (ubatch.has_embd() && cparams.embeddings_input_dev) {
            ggml_backend_sched_synchronize(sched.get());
        }
        ggml_backend_sched_inputs_wait(sched.get());
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    if (moe_cache) {
        moe_cache->prepare(ubatch.n_tokens);
    }

    if (cut_arm_snap >= 0) {
        // the memory state of this ubatch is applied and its inputs are set: the metadata of the snapshot is final
        cut_record(cut_snaps[cut_arm_snap]);
        if (cut_arm((size_t) cut_arm_snap, res->get_gf())) {
            ggml_backend_sched_set_eval_callback(sched.get(), cut_eval_cb, this);
        } else {
            cut_snaps[cut_arm_snap].data.clear();
            cut_snaps[cut_arm_snap].raw.clear();
            cut_snaps[cut_arm_snap].regions.clear();
        }
    }

    if (rows_ahead) {
        rows_ahead->next(ubatch, 1);
    }

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    hot_scope.done();

    if (rows_ahead) {
        rows_ahead->queued();
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

// LLAMA_LOGITS_BSUM: the block sums for a graph that computes the device top-k only when an output row of the ubatch belongs
// to a sequence whose host chain draws from them, as its owner declared when it set the chain up (llama_set_logits_bsum_seq,
// once per request, never per step). A greedy, top-k, penalty or backend-sampled chain is never declared, so its graphs are
// the ones LLAMA_LOGITS_BSUM unset builds from its first decode on (no ops, no readback, no extra graph rebuild). A draw
// whose decode has no block sums reads the row, the same token as before. The reserve keeps them, so the compute buffers
// cover the graphs that do compute them.
bool llama_context::logits_bsum_for(const llama_ubatch & ubatch, uint32_t topk) const {
    if (!cparams.logits_bsum || topk == 0) {
        return false;
    }
    if (logits_topk_reserving || ubatch.output == nullptr) {
        return true;
    }
    return llama_ubatch_output_seq_any(ubatch, logits_bsum_seq);
}

void llama_context::set_logits_bsum_seq(llama_seq_id seq_id, bool want) {
    if (seq_id < 0 || (uint32_t) seq_id >= cparams.n_seq_max) {
        return;
    }
    if (logits_bsum_seq.size() < cparams.n_seq_max) {
        logits_bsum_seq.resize(cparams.n_seq_max, 0);
    }
    logits_bsum_seq[seq_id] = want ? 1 : 0;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    // another context frees this one's compute buffers only while it is idle (see lm_lend_idle)
    std::lock_guard<std::mutex> compute_lock(compute_mtx);

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    if (!cparams.embeddings_input_dev && batch_inp.has_device_embd()) {
        cparams.embeddings_input_dev = true;
        sched_need_reserve = true;
    }

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_nextn();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if ((model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

// while a ubatch's outputs are extracted, the sampled rows of parked sequences are hidden from the copy, so no sampled token
// is returned for them; restored on scope exit, as the graph result can be reused for the next ubatch
struct llama_parked_rows_guard {
    llm_graph_result * res = nullptr;
    std::vector<ggml_tensor *> saved[4];

    llama_parked_rows_guard(const llm_graph_result * res_c, const llama_ubatch & ubatch, const std::map<llama_seq_id, bool> & parked) {
        if (parked.empty() || res_c == nullptr) {
            return;
        }
        // the extraction reads the result through a const pointer; the result itself is owned by the context
        auto * r = const_cast<llm_graph_result *>(res_c);
        std::vector<ggml_tensor *> * rows[4] = { &r->t_sampled, &r->t_sampled_logits, &r->t_sampled_probs, &r->t_candidates };
        uint32_t row = 0;
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            if (!ubatch.output[i]) {
                continue;
            }
            if (parked.count(ubatch.seq_id[i][0]) > 0) {
                if (res == nullptr) {
                    res = r;
                    for (int k = 0; k < 4; ++k) {
                        saved[k] = *rows[k];
                    }
                }
                for (auto * v : rows) {
                    if (row < v->size()) {
                        (*v)[row] = nullptr;
                    }
                }
            }
            ++row;
        }
    }

    ~llama_parked_rows_guard() {
        if (res != nullptr) {
            res->t_sampled        = std::move(saved[0]);
            res->t_sampled_logits = std::move(saved[1]);
            res->t_sampled_probs  = std::move(saved[2]);
            res->t_candidates     = std::move(saved[3]);
        }
    }
};

static const std::map<llama_seq_id, bool> & llama_no_parked() {
    static const std::map<llama_seq_id, bool> none;
    return none;
}

// a parked sampler counts as no sampler: its sequence reads the raw logits
static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers,
        const std::map<llama_seq_id, bool> & parked = llama_no_parked()) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end() || parked.count(seq_id) > 0) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

// llama_set_logits_topk: the k of the device top-k for this ubatch, 0 when its graph should not compute it:
//  - only small decodes (token generation, draft verification) keep their rows on the device, so a prompt ubatch
//    (more than LLAMA_LOGITS_TOPK_MAX_ROWS tokens) never computes it, even for its last output row;
//  - a ubatch whose every output row is sampled in the graph (an active backend sampler, e.g. the greedy device argmax)
//    never reads the raw rows, so the top-k would only cost a vocab-wide sort per row.
// The reserve keeps it for any small ubatch, so the compute buffers cover the graphs that do compute it.
uint32_t llama_context::logits_topk_for(const llama_ubatch & ubatch) const {
    if (cparams.logits_topk == 0 || ubatch.n_tokens > LLAMA_LOGITS_TOPK_MAX_ROWS) {
        return 0;
    }
    if (logits_topk_reserving || ubatch.output == nullptr) {
        return cparams.logits_topk;
    }
    return needs_raw_logits(ubatch, sampling.samplers, sampling.parked) ? cparams.logits_topk : 0;
}

// in-call checkpoints: true if node writes into the bytes [offset, offset + size) of t (a node that is a view of the tensor
// it writes, as ggml_cpy, ggml_set_rows and the inplace ops are)
static bool cut_writes(const ggml_tensor * node, const ggml_tensor * t, size_t offset, size_t size) {
    if (node->view_src == nullptr) {
        return false;
    }
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return false;
        default:
            break;
    }
    const ggml_tensor * root_t = t->view_src ? t->view_src : t;
    const size_t        offs_t = (t->view_src ? t->view_offs : 0) + offset;
    const ggml_tensor * root_n = node->view_src;
    const size_t        offs_n = node->view_offs;
    if (root_n->view_src != nullptr) {
        return false; // ggml keeps view_src at the root, see ggml_new_tensor_impl
    }
    if (root_n != root_t) {
        return false;
    }
    return offs_n < offs_t + size && offs_t < offs_n + ggml_nbytes(node);
}

// only the plain memory modules and the one with an indexer key per cell, the others hold several caches that share their cell indices
static void llama_kv_range_set(llama_memory_i * mem, bool on, bool place) {
    const std::type_info & t = typeid(*mem);
    llama_kv_cache      * kv   = nullptr;
    llama_kv_cache      * idx  = nullptr; // takes the slots of kv, so both have the same cells and the same range
    llama_kv_cache_iswa * iswa = nullptr;
    if (t == typeid(llama_kv_cache)) {
        kv = static_cast<llama_kv_cache *>(mem);
    } else if (t == typeid(llama_kv_cache_iswa)) {
        iswa = static_cast<llama_kv_cache_iswa *>(mem);
    } else if (t == typeid(llama_memory_hybrid)) {
        kv = static_cast<llama_memory_hybrid *>(mem)->get_mem_attn();
    } else if (t == typeid(llama_memory_hybrid_idx)) {
        kv  = static_cast<llama_memory_hybrid_idx *>(mem)->get_mem_attn();
        idx = static_cast<llama_memory_hybrid_idx *>(mem)->get_mem_idx();
    } else if (t == typeid(llama_memory_hybrid_iswa)) {
        iswa = static_cast<llama_memory_hybrid_iswa *>(mem)->get_mem_attn();
    }
    // not together with a KV window: the views would start at another cell than its blocks
    const bool window = kv ? kv->has_window() : iswa && (iswa->get_base()->has_window() || iswa->get_swa()->has_window());
    on = on && !window;
    if (iswa) {
        iswa->get_base()->set_kv_range(on, place);
        iswa->get_swa ()->set_kv_range(on, place);
    }
    if (kv) {
        kv->set_kv_range(on, place);
    }
    if (idx) {
        idx->set_kv_range(on, place);
    }
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    const llama_row_lookahead::use in_use(model.lookahead.get());

    // in-call checkpoints apply to this decode only (llama_set_batch_cuts)
    std::vector<int32_t> cuts;
    cuts.swap(cut_req);
    if (!cut_snaps.empty() || !cuts.empty()) {
        cut_seq      = cut_req_seq;
        cut_flags    = cut_req_flags;
        if (!cut_ask.empty() && sched) {
            ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
        }
        cut_snaps.clear();
        cut_ask.clear();
        cut_next     = 0;
        cut_arm_snap = -1;
    }

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    // another context frees this one's compute buffers only while it is idle (see lm_lend_idle)
    std::lock_guard<std::mutex> compute_lock(compute_mtx);

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    // KV lend: a batch made for this context before its memory was made again still points at the old memory module
    if (mem_epoch > 0 && batch_inp.mem != nullptr && batch_inp.mem != memory.get()) {
        const_cast<llama_batch_ext &>(batch_inp).mem = memory.get();
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    // rows that nobody reads are not made: this decode runs with the graph of a context without nextn rows. Not when a reserve
    // is due, which has to see the full graph
    struct nextn_scope {
        llama_cparams & cp;
        const bool on;
        const bool dev;
        nextn_scope(llama_cparams & cp, bool on) : cp(cp), on(on), dev(cp.embeddings_nextn_dev) {
            if (on) {
                cp.embeddings_nextn     = false;
                cp.embeddings_nextn_dev = false;
            }
        }
        ~nextn_scope() {
            if (on) {
                cp.embeddings_nextn     = true;
                cp.embeddings_nextn_dev = dev;
            }
        }
    } nextn_off(cparams, nextn_unread && cparams.embeddings_nextn && !cparams.embeddings_nextn_masked &&
            !sched_need_reserve && !kv_lend.active && kv_lend_src == nullptr);

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() && sampling.parked.count(seq_id) == 0 && !cparams.mtp_chain &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!cparams.embeddings_input_dev && batch_inp.has_device_embd()) {
        cparams.embeddings_input_dev = true;
        sched_need_reserve = true;
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }
    // init() cleared it: only decode splits by the stride (the memory splits the whole batch in init_batch below)
    balloc->set_ubatch_stride(cparams.n_ubatch_stride);

    // llama_set_ubatch_cut: init() cleared the cut; the memory splits the whole batch in init_batch below
    if (ubatch_cut_pos >= 0) {
        bool passed = false;
        const uint32_t n_cut = balloc->find_cut(ubatch_cut_seq, ubatch_cut_pos, passed);
        if (n_cut > 0) {
            balloc->set_ubatch_cut(n_cut);
            {
                // LLAMA_BATCH_CUTS_BALANCE (off by default and with "0", the split stays bit-identical; "1" with layer-major prompts, "2" also
                // without them, for tests): the first piece does not end in a ubatch too short for the layer-major group (halves instead)
                static const char * balance_str = llama_one_pass_env("LLAMA_BATCH_CUTS_BALANCE", "1"); // on with one-pass prompts
                static const int balance_env = balance_str ? atoi(balance_str) : 0;
                const bool balance = balance_env == 2 || (balance_env == 1 && lm_enabled && moe_cache && prefetch_min_batch != INT64_MAX);
                const uint32_t n_min = balance ? (uint32_t) std::max<int64_t>(llama_moe_cache::n_small_max + 1,
                    std::min<int64_t>(prefetch_min_batch, cparams.n_ubatch)) : 0;
                balloc->set_ubatch_cut_min_piece(n_min);
                if (n_min > 0 && cparams.n_ubatch >= 2*n_min && n_cut > cparams.n_ubatch && n_cut % cparams.n_ubatch != 0 &&
                        n_cut % cparams.n_ubatch < n_min) {
                    LLAMA_LOG_INFO("%s: ubatch cut at token %u: the first piece ends in halves instead of a ubatch of %u tokens (LLAMA_BATCH_CUTS_BALANCE)\n",
                        __func__, n_cut, n_cut % cparams.n_ubatch);
                }
            }
            const int64_t k = ++n_ubatch_cuts;
            // logged at powers of two
            if ((k & (k - 1)) == 0) {
                LLAMA_LOG_INFO("%s: ubatches split as two batches at token %u of %u (pos %d, cut %" PRId64 ")\n", __func__,
                        n_cut, balloc->get_n_tokens(), (int) ubatch_cut_pos, k);
            }
        }
        if (n_cut > 0 || passed) {
            ubatch_cut_seq = -1;
            ubatch_cut_pos = -1;
        }
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (!cuts.empty()) {
        // one sequence only: the cuts are its call boundaries
        bool ok = true;
        for (size_t i = 0; ok && i < cuts.size(); ++i) {
            ok = cuts[i] > 0 && (uint32_t) cuts[i] < n_tokens_all && (i == 0 || cuts[i] > cuts[i - 1]);
        }
        const llama_batch & b = balloc->get_batch();
        for (int32_t i = 0; ok && i < b.n_tokens; ++i) {
            ok = b.n_seq_id[i] == 1 && b.seq_id[i][0] == cut_seq;
        }
        if (!ok) {
            LLAMA_LOG_ERROR("%s: batch cuts need strictly increasing indices in (0, %u) and a batch of seq_id %d only\n", __func__, n_tokens_all, cut_seq);
            return -1;
        }
        balloc->set_cuts(cuts);
        {
            // a ubatch of a few tokens before a cut ends the group of a one-pass prompt, and the ubatches behind it upload every uncached expert
            // again: the piece ends in halves instead (LLAMA_BATCH_CUTS_BALANCE, see set_ubatch_cut_min_piece)
            static const char * balance_str = llama_one_pass_env("LLAMA_BATCH_CUTS_BALANCE", "1");
            const bool balance = balance_str != nullptr && atoi(balance_str) != 0 && lm_enabled && moe_cache && prefetch_min_batch != INT64_MAX;
            balloc->set_ubatch_cut_min_piece(balance ? (uint32_t) std::max<int64_t>(llama_moe_cache::n_small_max + 1, std::min<int64_t>(prefetch_min_batch, cparams.n_ubatch)) : 0);
        }
        cut_snaps.resize(cuts.size());
        for (size_t i = 0; i < cuts.size(); ++i) {
            cut_snaps[i].idx = cuts[i];
        }
    }

    // KV window: no more sequences in a ubatch than the pool has windows for
    if (cuts.empty()) {
        if (const uint32_t n_seqs = balloc->n_seqs(); n_seqs > 1) {
            const uint32_t n_max = memory->window_seqs(n_seqs);
            if (n_max > 0 && n_seqs > n_max) {
                balloc->set_seq_limit(n_max);
            }
        }
    }

    const bool sampled_ids = model.dspark_fuse && batch_inp.tokens.front().has_state;
    const bool sampled_probs = sampled_ids && batch_inp.state[batch_inp.tokens.front().state_off + hparams.n_embd] > 0;
    if (sampled_ids) {
        const auto & first = batch_inp.tokens.front();
        if (n_tokens_all != hparams.dflash_block_size || n_tokens_all > cparams.n_ubatch ||
                n_outputs_all == 0 || n_outputs_all >= n_tokens_all || first.seq_ids.size() != 1 ||
                (sampled_probs && (n_outputs_all + 1 > 2ULL*hparams.n_embd || n_vocab <= 1 || n_vocab > (1 << 23)))) {
            LLAMA_LOG_ERROR("%s: invalid Inkling2 draft block size or output count\n", __func__);
            return -1;
        }
        for (size_t i = 0; i < n_tokens_all; ++i) {
            const auto & row = batch_inp.tokens[i];
            if (row.seq_ids != first.seq_ids || row.id == LLAMA_TOKEN_NULL || row.has_embd ||
                    row.output != (i > 0 && i <= n_outputs_all)) {
                LLAMA_LOG_ERROR("%s: invalid Inkling2 draft block layout\n", __func__);
                return -1;
            }
        }
    }

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    if (kv_lend.broken && kv_lend_rebuild(kv_lend.cache_want) && moe_cache) {
        moe_cache->warm();
    }
    if (kv_lend.active || kv_lend_src != nullptr || kv_lend_draft_free) {
        try {
            if (!kv_lend.broken) {
                sched_reserve();
            }
        } catch (const std::exception & err) { // another program took the memory
            LLAMA_LOG_ERROR("%s: KV lend: no device memory for the compute buffers: %s\n", __func__, err.what());
            sched_need_reserve = true;
            return -2;
        }
    } else if (!sched_need_reserve && sched && prepare_ahead()) {
        ggml_backend_sched_set_prepare_ahead(sched.get(), true);
        sched_follow_family();
    } else {
        sched_reserve();
    }

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    // KV lend: make the KV larger before the batch goes past the allocated cells
    if (kv_lend.active && kv_lend.n_phys >= kv_lend.n_logical) {
        kv_lend.reach = std::max(kv_lend.reach, kv_lend_extent() + n_tokens_all);
    }
    if (kv_lend.active && kv_lend.n_phys < kv_lend.n_logical) {
        // the cells of the batch must come from the same cell indices as in an unlent cache: grow before the slot
        // search would wrap around the allocated cells, not only when they run out
        uint32_t ext = kv_lend_extent();
        if (memory->window_seqs(0) > 0) { // each sequence of the batch can begin a new block of cells
            ext = GGML_PAD(ext, GGML_FA_HOT_BLOCK) + (balloc->n_seqs() - 1)*GGML_FA_HOT_BLOCK;
        }
        kv_lend.reach = std::max(kv_lend.reach, ext + n_tokens_all);
        if (ext + n_tokens_all > kv_lend.n_phys) {
            kv_lend_grow(std::max(kv_lend_used(), ext) + n_tokens_all, "decode");
        }
    }
    if (kv_lend.broken) {
        LLAMA_LOG_ERROR("%s: KV lend: not enough device memory to compute\n", __func__);
        return -2;
    }

    // LLAMA_KV_RANGE=1 (default off): only the cells of the active chat, see llama_kv_cache::set_kv_range. Set again for each batch, the memory
    // can be made again (KV lend). The row lists are cell indices of the whole cache, as are the inputs of the models with an indexer, a k-pool
    // or the relative positions of T5 and Inkling: those read all cells as before. Inkling 2 (n_relative_extent) counts its distances from the
    // first cell of the views and never reads row lists, also where the backend could (its graph holds no such node, the probe finds nothing).
    // The indexer of NemoChonk keeps one key per cell and selects within the views, so its keys, the mask and K/V start at the same cell
    static const bool kv_range = [] { const char * e = getenv("LLAMA_KV_RANGE"); return e != nullptr && atoi(e) != 0; }();
    if (kv_range) {
        llama_kv_range_set(memory.get(), cparams.kv_unified && cparams.n_seq_max > 1 && cparams.flash_attn &&
                (!cparams.fused_kv_rows || hparams.n_relative_extent > 0) && cparams.kv_resident == 0 &&
                (hparams.indexer_top_k == 0 || model.arch == LLM_ARCH_NEMOCHONK) &&
                hparams.n_rel_attn_bkts == 0 && !hparams.use_alibi &&
                hparams.inkling_rel_extent == 0 && hparams.inkling_rel_extent_swa == 0,
                !kv_lend.active); // a lent cache grows when a chat goes past its cells: fill the holes first there
    }

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    // KV lend: the allocated cells are fragmented or the batch counted short: grow and retry. A batch that fits behind the last
                    // cell was refused by a part that keeps its size in a growth (the windows of an SWA cache, the recurrent rows): no growth helps
                    if (kv_lend.active && kv_lend.n_phys < kv_lend.n_logical &&
                            ((!kv_lend_fits((uint64_t) kv_lend_extent() + balloc->get_n_tokens()) &&
                              kv_lend_grow(std::max(2*kv_lend.n_phys, kv_lend_used() + balloc->get_n_tokens()), "no memory slot")) ||
                             kv_lend_share_blocks())) {
                        continue;
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    if (llama_rows_ahead::enabled()) {
        rows_ahead_batch();
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all, sampled_ids, sampled_probs) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    // DeepSeek-V4.1: one line per decode call in which the prompt prune stopped rows (see dsv41_keep_window, LLAMA_DSV41_PRUNE=0 off)
    model.dsv41_rows_cut = 0;
    struct dsv41_prune_log {
        const llama_model & m; const int64_t n;
        ~dsv41_prune_log() {
            if (m.dsv41_rows_cut > 0) {
                int32_t c = 0;
                for (uint32_t il = 0; il < m.hparams.n_layer(); ++il) {
                    c = m.hparams.dsv41_kv_src[il] == (int32_t) il ? (int32_t) il + 1 : c;
                }
                LLAMA_LOG_INFO("decode: DeepSeek-V4.1 prompt prune: %lld of %lld rows stop before layer %d\n", (long long) m.dsv41_rows_cut, (long long) n, c);
            }
            m.dsv41_rows_cut = 0;
        }
    } dsv41_prune_log_guard { model, (int64_t) n_tokens_all };

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded && state_src->h_nextn_async && state_backend) {
            // our graph reads the rows on state_backend, so wait for the writer there instead of on the host
            ggml_backend_event_wait(state_backend, state_src->ev_h_nextn_written.get());
        } else if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    if (!h_nextn_dev_fit(n_tokens_all)) {
        return -2;
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    for (bool more = true; more; ) {
        // afterwards `more` says whether mctx is at a ubatch not processed yet
        if (lm_enabled && !has_embd_row && !has_state_row) {
            int lm_ret = 0;
            const int n_lm = decode_layer_major(mctx.get(), n_outputs_all, n_tokens_all, n_outputs_prev, n_tokens_prev, more, lm_ret);
            if (n_lm < 0) {
                return lm_ret;
            }
            if (n_lm > 0) {
                continue;
            }
        }
        {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        // the MoE cache only serves batches of up to 32 tokens, the end of a prompt seeds it for the generation that follows
        if (moe_cache) {
            const bool large      = ubatch.n_tokens > llama_moe_cache::n_small_max;
            const bool last_large = large && n_tokens_all - n_tokens_prev - ubatch.n_tokens <= llama_moe_cache::n_small_max;
            moe_cache_seed_begin(ubatch, last_large, n_outputs);
            if (large) {
                moe_cache->count_large_ubatch();
            }
        }

        // LLAMA_CKPT_INCALL_GRAPH=1: the ubatch that ends at a cut saves the state from its graph, as a layer-major group does
        cut_arm_snap = -1;
        if (cut_next < cut_snaps.size() && n_tokens_prev + ubatch.n_tokens == cut_snaps[cut_next].idx) {
            static const bool cut_graph = getenv("LLAMA_CKPT_INCALL_GRAPH") != nullptr && atoi(getenv("LLAMA_CKPT_INCALL_GRAPH")) != 0;
            if (cut_graph) {
                cut_arm_snap = (int32_t) cut_next;
            }
        }

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (cparams.mtp_chain) {
            mtp_chain->res = res;
        }

        if (moe_cache) {
            moe_cache_seed_end(ubatch, res ? n_outputs : -1);
        }

        if (res && moe_cache && lm_largest_host > 0 && ubatch.n_tokens == cparams.n_ubatch && ubatch.n_seqs_unq == 1) {
            size_t buf = 0;
            for (auto & b : backend_ptrs) {
                if (llama_lm_buf_is_host(b)) {
                    continue;
                }
                buf += ggml_backend_sched_get_buffer_size(sched.get(), b);
            }
            lm_buf_seen     = buf;
            lm_buf_seen_pos = (int64_t) ubatch.pos[ubatch.n_tokens - 1] + 1;
        }

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers, sampling.parked)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);

                // llama_set_logits_topk: a decode that fits in one ubatch keeps its rows on the device (they stay valid until
                // the next graph runs) and copies only the top-k of each row; a row is copied on first access
                const bool keep_dev = res->t_logits_topk_ids != nullptr && n_outputs_prev == 0 &&
                    (uint32_t) n_outputs == n_outputs_all && ubatch.n_tokens == n_tokens_all &&
                    res->t_logits_topk_ids->ne[1] == n_outputs && t_logits->ne[1] == n_outputs;
                if (keep_dev) {
                    const int64_t k = res->t_logits_topk_ids->ne[0];
                    logits_dev.on = true;
                    logits_dev.n_rows_kept += n_outputs;
                    static const bool stats = getenv("LLAMA_LOGITS_TOPK_STATS") != nullptr;
                    static uint64_t n_dec = 0;
                    if (stats && ++n_dec % 256 == 0) {
                        LLAMA_LOG_INFO("%s: logits top-k: %llu rows kept on the device, %llu served from the top-k, %llu copied in full\n", __func__,
                            (unsigned long long) logits_dev.n_rows_kept, (unsigned long long) logits_dev.n_rows_topk, (unsigned long long) logits_dev.n_rows_full);
                        if (cparams.logits_bsum || logits_dev.n_bsum_on > 0) {
                            LLAMA_LOG_INFO("%s: logits block sums: %llu block reads, %llu decodes with block sums, %llu without\n", __func__,
                                (unsigned long long) logits_dev.n_rows_part, (unsigned long long) logits_dev.n_bsum_on, (unsigned long long) logits_dev.n_bsum_off);
                        }
                    }
                    logits_dev.t  = t_logits;
                    logits_dev.k  = (int32_t) k;
                    logits_dev.have.assign(n_outputs, 0);
                    logits_dev.ids.resize(n_outputs*k);
                    logits_dev.vals.resize(n_outputs*k);
                    logits_dev.rowsum.resize(n_outputs);
                    ggml_backend_tensor_get_async(ggml_backend_sched_get_tensor_backend(sched.get(), res->t_logits_topk_ids),  res->t_logits_topk_ids,  logits_dev.ids.data(),    0, n_outputs*k*sizeof(int32_t));
                    ggml_backend_tensor_get_async(ggml_backend_sched_get_tensor_backend(sched.get(), res->t_logits_topk_vals), res->t_logits_topk_vals, logits_dev.vals.data(),   0, n_outputs*k*sizeof(float));
                    ggml_backend_tensor_get_async(ggml_backend_sched_get_tensor_backend(sched.get(), res->t_logits_rowsum),    res->t_logits_rowsum,    logits_dev.rowsum.data(), 0, n_outputs*sizeof(float));
                    // LLAMA_LOGITS_BSUM: ceil(n_vocab/64) floats per row instead of the row
                    logits_dev.nb = 0;
                    if (res->t_logits_bsum != nullptr && res->t_logits_bmax != nullptr && ggml_nelements(res->t_logits_bmax) == n_outputs &&
                            ggml_nelements(res->t_logits_bsum) == n_outputs*((n_vocab + 63)/64)) {
                        logits_dev.nb = (int32_t) ((n_vocab + 63)/64);
                        logits_dev.bmax.resize(n_outputs);
                        logits_dev.bsum.resize(n_outputs*logits_dev.nb);
                        ggml_backend_tensor_get_async(ggml_backend_sched_get_tensor_backend(sched.get(), res->t_logits_bmax), res->t_logits_bmax, logits_dev.bmax.data(), 0, n_outputs*sizeof(float));
                        ggml_backend_tensor_get_async(ggml_backend_sched_get_tensor_backend(sched.get(), res->t_logits_bsum), res->t_logits_bsum, logits_dev.bsum.data(), 0, logits_dev.bsum.size()*sizeof(float));
                    }
                    if (cparams.logits_bsum) {
                        (logits_dev.nb > 0 ? logits_dev.n_bsum_on : logits_dev.n_bsum_off)++;
                    }
                } else {
                    ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                }
            }
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_nextn();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        // a parked sequence reads the raw logits: its sampled rows are not copied
        const llama_parked_rows_guard parked_rows(res, ubatch, sampling.parked);

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers || sampled_ids) {
            const auto stride = n_vocab;

            if (has_samplers && !output_reserve_sampling(res)) {
                return -2;
            }

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;

        if (cut_next < cut_snaps.size() && n_tokens_prev >= cut_snaps[cut_next].idx) {
            auto & cs = cut_snaps[cut_next++];
            GGML_ASSERT(n_tokens_prev == cs.idx && "a ubatch crosses a batch cut");
            if (cut_arm_snap >= 0) {
                ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
                cut_ask.clear();
                cs.ok = !cs.data.empty() && cut_filled(cs);
                cs.ok = cs.ok || (!cs.raw.empty() && cut_filled(cs));
                cut_arm_snap = -1;
                if (cs.ok) {
                    LLAMA_LOG_DEBUG("%s: the state at batch cut %d was copied from the graph\n", __func__, cs.idx);
                }
            }
            if (!cs.ok) {
                ggml_backend_sched_synchronize(sched.get());
                cut_take(cs);
            }
        }
        }
        more = mctx->next();
    }

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // Device embeddings can replace the worst-case graph reservation used for text prefill.
    if (batch_inp.has_device_embd()) {
        sched_need_reserve = true;
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

bool llama_context::lm_eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);
    const auto it = lctx->lm_ask.find(t);
    const bool mine = it != lctx->lm_ask.end() && !it->second.done;
    if (ask) {
        return mine || (lctx->cparams.cb_eval && lctx->cparams.cb_eval(t, true, lctx->cparams.cb_eval_user_data));
    }
    if (mine) {
        // the routing of the source ubatch for this layer is computed (the scheduler synchronized after t)
        auto & L = it->second;
        L.done = true;
        const ggml_tensor * ids = L.ids;
        const int64_t n_expert = L.w_first->ne[2];
        std::vector<int32_t> ids_data(ggml_nelements(ids));
        ggml_backend_tensor_get(ids, ids_data.data(), 0, ggml_nbytes(ids));
        std::vector<int32_t> counts(n_expert, 0);
        // LLAMA_MOE_PROMPT_CPU: the experts of the CPU are -1 here and not in the staged copy
        const llama_moe_prompt_cpu * pc = lctx->moe_cache->prompt_cpu();
        const std::vector<int32_t> * left = pc != nullptr ? pc->left_out(L.w_first) : nullptr;
        for (const int32_t id : ids_data) {
            GGML_ASSERT(id >= (left != nullptr ? -1 : 0) && id < n_expert);
            if (id >= 0) {
                counts[id]++;
            }
        }
        lctx->moe_cache->set_seed_counts(L.w_first, counts);
        // copies issued later seed in sched_copy_experts
        for (const ggml_tensor * w : L.ws) {
            const auto st = lctx->lm_staged.find(w);
            if (st == lctx->lm_staged.end() || lctx->lm_seeded.count(w) > 0) {
                continue;
            }
            const std::vector<int32_t> * c = lctx->moe_cache->get_seed_counts(w);
            if (c != nullptr && !c->empty()) {
                lctx->lm_seeded.insert(w);
                std::vector<bool> staged(w->ne[2], true);
                for (int64_t e = 0; left != nullptr && e < w->ne[2]; ++e) {
                    staged[e] = (*left)[e] == 0;
                }
                lctx->moe_cache->seed(st->second.first, w, st->second.second, *c, staged);
            }
        }
    }
    if (lctx->cparams.cb_eval && lctx->cparams.cb_eval(t, true, lctx->cparams.cb_eval_user_data)) {
        return lctx->cparams.cb_eval(t, false, lctx->cparams.cb_eval_user_data);
    }
    return true;
}

uint64_t llama_context::lm_host_experts() const {
    uint64_t host = 0;
    for (const auto & layer : model.layers) {
        for (const ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
            if (t != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer)) {
                host += ggml_nbytes(t);
            }
        }
    }
    return host;
}

double llama_context::lm_cached_frac() const {
    if (!moe_cache) {
        return -1.0;
    }
    const uint64_t host = lm_host_experts();
    if (host == 0) {
        return -1.0;
    }
    uint64_t cached = 0;
    for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
        if (!ggml_backend_buft_is_host(buft)) {
            cached += size;
        }
    }
    return (double) cached / (double) host;
}

// prompt ubatch graphs cut at each first host weight use, piece s of all before piece s+1 of any: one copy per host weight per group;
// each ubatch keeps its own graph and op order, so outputs match the ubatch-by-ubatch order
// the contexts of this process, for lm_lend_idle
std::mutex                   llama_context::lm_ctx_mtx;
std::vector<llama_context *> llama_context::lm_ctxs;

size_t llama_context::lm_lend_idle() {
    std::vector<ggml_backend_dev_t> devs;
    for (auto & bk : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(bk);
        if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            devs.push_back(dev);
        }
    }
    size_t freed = 0;
    std::lock_guard<std::mutex> lk(lm_ctx_mtx);
    for (llama_context * o : lm_ctxs) {
        if (o == this || !o->sched) {
            continue;
        }
        // a context that computes now keeps its buffers
        std::unique_lock<std::mutex> ol(o->compute_mtx, std::try_to_lock);
        if (!ol.owns_lock()) {
            continue;
        }
        // it allocates in the compute buffers of this context: freeing them lends nothing
        llama_context * root = o->sched_child ? o->ctx_parent : o;
        if (root == (sched_child ? ctx_parent : this)) {
            continue;
        }
        // the contexts that allocate in the same buffers as it must be idle too
        std::vector<std::unique_lock<std::mutex>> shares;
        if (root != o) {
            shares.emplace_back(root->compute_mtx, std::try_to_lock);
        }
        for (llama_context * c : root->ctx_children) {
            if (c != o) {
                shares.emplace_back(c->compute_mtx, std::try_to_lock);
            }
        }
        if (std::any_of(shares.begin(), shares.end(), [](const auto & l) { return !l.owns_lock(); })) {
            continue;
        }
        size_t size = 0;
        for (auto & bk : o->backend_ptrs) {
            ggml_backend_dev_t dev = ggml_backend_get_device(bk);
            if (dev != nullptr && std::find(devs.begin(), devs.end(), dev) != devs.end()) {
                size += ggml_backend_sched_get_buffer_size(o->sched.get(), bk);
            }
        }
        if (size == 0) {
            continue;
        }
        if (size < (16u << 20)) {
            // too little to be worth the new allocation, but a test lends any size
            if (!lm_lend_any) {
                continue;
            }
        }
        o->compute_bufs_claim(true);
        // its next graph is built and allocated again (the kept graphs see the new allocator generation)
        ggml_backend_sched_release_buffers(o->sched.get());
        o->gf_res_prev_active = nullptr;
        // a new compute buffer at the same address does not hold the MoE cache banks
        if (o->moe_cache) {
            o->moe_cache->borrow_invalidate();
        }
        freed += size;
    }
    return freed;
}

// LLAMA_KV_LEND_GROUP_STAGING=0: a lent context sizes the groups with staging slots from its current compute buffers, and their failures
// turn layer-major prompts off
static bool llama_kv_lend_group_staging() {
    static const bool on = getenv("LLAMA_KV_LEND_GROUP_STAGING") == nullptr || atoi(getenv("LLAMA_KV_LEND_GROUP_STAGING")) != 0;
    return on;
}

// the device memory that a layer-major group grew goes back
void llama_context::lm_release_group_buffers() {
    ggml_backend_sched_release_buffers(sched.get());
    if (moe_cache) {
        moe_cache->borrow_invalidate();
    }
    if (lm_release_to_reserve) {
        // back to the first-reserve size, which every usual graph fits in: otherwise each later ubatch plans its compute
        // buffer at the size its KV length needs and grows it again (a free and a larger allocation per ubatch, whose
        // freed memory amdgpu returns some ms late, so used VRAM briefly holds both)
        for (const auto & [b, size] : lm_buf_normal_dev) {
            if (size > 0 && !ggml_backend_sched_alloc_released(sched.get(), b, size) && lm_verbose) {
                LLAMA_LOG_INFO("%s: compute buffer of %.2f MiB not allocated again after the group\n", __func__, size/1048576.0);
            }
        }
    }
}

// LLAMA_MOE_PROMPT_KEEP=1 (default off): the compute buffers, staging slots and the input arena of a group stay for the next group of the prompt.
// =2: also without a prompt loan; after a prompt that ends with a group they go back with the next decode.
// Not where another context allocates in them, nor with a lent KV (it sizes itself by the free memory), nor below
// LLAMA_MOE_PROMPT_KEEP_FREE_MIB (default 384) free: a draft context computes between two groups
bool llama_context::lm_keep_wanted() const {
    static const int mode = getenv("LLAMA_MOE_PROMPT_KEEP") != nullptr ? atoi(getenv("LLAMA_MOE_PROMPT_KEEP")) : 0;
    if (mode == 0 || !moe_cache || (mode == 1 && moe_cache->prompt_lent() == 0) || kv_lend.active || sched_child ||
            std::any_of(ctx_children.begin(), ctx_children.end(), [](const llama_context * c) { return c->sched_child; })) {
        return false;
    }
    static const size_t free_keep = (size_t) (getenv("LLAMA_MOE_PROMPT_KEEP_FREE_MIB") ? std::max(0, atoi(getenv("LLAMA_MOE_PROMPT_KEEP_FREE_MIB"))) : 384) << 20;
    for (const auto & bk : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(bk);
        if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            size_t fr = 0, tot = 0;
            ggml_backend_dev_memory(dev, &fr, &tot);
            if (fr < free_keep) {
                return false;
            }
        }
    }
    return true;
}

// the prompt is over or continues without a group: before any other graph and before the prompt loan goes back
void llama_context::lm_kept_drop() {
    if (!lm_kept && !lm_kept_host) {
        return;
    }
    ggml_backend_sched_synchronize(sched.get());
    if (lm_kept) {
        ggml_backend_sched_reset(sched.get());
        lm_release_group_buffers();
        gf_res_prev_active = nullptr;
    }
    if (lm_kept_host) {
        lm_arena.reset();
        lm_res.clear();
#if defined(__GLIBC__)
        malloc_trim(0);
#endif
    }
    if (lm_verbose) {
        LLAMA_LOG_INFO("%s: the buffers kept between the groups of the prompt are free (LLAMA_MOE_PROMPT_KEEP)\n", __func__);
    }
    lm_kept = lm_kept_host = false;
}

// LLAMA_MOE_PROMPT_JOIN=<n> (default 0 = off): the expert products of the ubatches of a group run as one product per expert tensor, so each expert is
// read from the device memory once per group and not once per ubatch. n: how many ubatches share a down product (1: all of the group), the gate and
// up products always take the whole group. -ub, -b, the experts on the device and every value that is computed stay as they are
int llama_context::lm_join() {
    static const int n = [] {
        const char * env = getenv("LLAMA_MOE_PROMPT_JOIN");
        const int v = env != nullptr ? atoi(env) : 0;
        return v <= 0 ? 0 : v == 1 ? 1024 : v;
    }();
    return n;
}

void llama_context::lm_join_set(int n) {
    if (lm_join() == 0) {
        return;
    }
    typedef int64_t (*fn_t)(ggml_backend_t backend, int n_max);
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
        const auto fn = reg != nullptr ? (fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_mm_id_join") : nullptr;
        if (fn != nullptr) {
            fn(backend.get(), n);
        }
    }
}

int llama_context::decode_layer_major(llama_memory_context_i * mctx, int64_t n_outputs_all, int64_t n_tokens_all, int64_t & n_outputs_prev,
        int64_t & n_tokens_prev, bool & more, int & ret) {
    const int64_t n_vocab = model.vocab.n_tokens();

    // LLAMA_MOE_PROMPT_CPU: a prompt up to this length is one group that shares its experts with the CPU, windowed or not: it borrows the memory of the group,
    // and each expert is uploaded or computed once
    llama_moe_prompt_cpu * lm_share = moe_cache ? moe_cache->prompt_cpu() : nullptr;
    if (lm_share != nullptr) {
        const double frac = lm_cached_frac();
        if (frac < 0.0 || !lm_sync_ok || !lm_union_ok || n_tokens_all - n_tokens_prev > lm_share->max_tokens((1.0 - std::min(frac, 1.0))*lm_host_experts())) {
            lm_share = nullptr;
        }
    }
    // a prompt decoded in a window (llama_set_prompt_window) neither borrows nor pipelines; these two stand for the members below
    const bool lm_prompt_lend = this->lm_prompt_lend && (lm_window == 0 || lm_share != nullptr);
    // LLAMA_MOE_PROMPT_LEND_FLOOR_MIB: the device memory a group must leave free, checked when its graph is allocated, on the growth the
    // scheduler measures (the ask before it is an estimate). CUDA took up to 152 MiB more than that growth. A windowed prompt has it only
    // where nothing but the pools' reserve is kept free (cards below 15 GiB): there a group of 2 left 131 MiB
    static const char * lm_floor_env = llama_one_pass_env("LLAMA_MOE_PROMPT_LEND_FLOOR_MIB", "400");
    const size_t lm_one_pass_floor = lm_floor_env != nullptr && this->lm_prompt_lend && (lm_window == 0 || lm_share != nullptr || lm_grow_floor <= lm_pool_reserve) ?
        (size_t) std::max(0, atoi(lm_floor_env)) << 20 : 0;
    // LLAMA_MOE_PROMPT_LEND_SHORT=1 (default off): a windowed prompt whose group does not fit borrows the measured difference once instead of
    // splitting the group. On by itself with LLAMA_SERVER_PROMPT_GROUP_SHARED: split groups read a prompt at 0.76x there
    static const bool lm_group_shared = getenv("LLAMA_SERVER_PROMPT_GROUP_SHARED") != nullptr && atoi(getenv("LLAMA_SERVER_PROMPT_GROUP_SHARED")) > 0;
    static const bool lm_lend_short   = getenv("LLAMA_MOE_PROMPT_LEND_SHORT") != nullptr ? atoi(getenv("LLAMA_MOE_PROMPT_LEND_SHORT")) != 0 : lm_group_shared;
    const bool lm_lend_topup = lm_prompt_lend || (this->lm_prompt_lend && lm_lend_short);
    int        lm_ub_max      = this->lm_ub_max;
    // LLAMA_MOE_PROMPT_JOIN was measured with large groups only, so a windowed group does not join
    const int lm_n_join = lm_window == 0 || lm_share != nullptr ? lm_join() : 0;
    // LLAMA_MOE_LAYER_MAJOR_SMALL=<n> (default 0 = off): up to n short ubatches of a prompt (more than llama_moe_cache::n_small_max
    // tokens, fewer than the prefetch takes) join the group and read its expert copies. Such a piece ends at a checkpoint cut when the
    // prompt length leaves a small remainder: on its own it is a sweep over all layers and ends the group, so the ubatches after it
    // upload the uncached experts again. The ubatches up to n_small_max tokens stay outside: they read the cache, their missing
    // experts are computed on the CPU, which rounds differently, and in a group they took longer (5060 Ti, PCIe 3: 8K prompt 2107 -> 1674 tok/s)
    static const char * lm_small_env = llama_one_pass_env("LLAMA_MOE_LAYER_MAJOR_SMALL", "4");
    const int lm_small_max = lm_window > 0 || lm_small_env == nullptr ? 0 : std::clamp(atoi(lm_small_env), 0, 8);
    int       n_small      = 0; // short members of this group: they need little memory and do not count for the group's size
    auto joins_small = [&](const llama_ubatch & ub) {
        return n_small < lm_small_max && prefetch_min_batch != INT64_MAX && ub.n_tokens > llama_moe_cache::n_small_max &&
            (int64_t) ub.n_tokens < prefetch_min_batch && ub.n_seqs_unq == 1;
    };
    auto eligible = [&](const llama_ubatch & ub) {
        if (joins_small(ub)) {
            return true;
        }
        return ub.n_tokens > llama_moe_cache::n_small_max && (int64_t) ub.n_tokens >= prefetch_min_batch && ub.n_seqs_unq == 1;
    };
    // as in decode(): the device buffer replaces the host extraction of the h_nextn rows
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    // a refusal from a batch that ends after this one starts belongs to an earlier prompt: stale
    lm_batch_end = (int64_t) mctx->get_ubatch().pos[0] + (n_tokens_all - n_tokens_prev);
    if (lm_refused_min != SIZE_MAX && (int64_t) mctx->get_ubatch().pos[0] < lm_refused_pos) {
        lm_refused_min = SIZE_MAX;
        lm_refused_pos = 0;
    }
    if (lm_refused_min <= 2) {
        return 0;
    }
    // looped layers: later passes read other experts from the same copy, unless each visit counts as a weight of its own (host_weight
    // below). LLAMA_MOE_LAYER_MAJOR_LOOP=1 (default off): prompt groups for them
    static const bool lm_loop = getenv("LLAMA_MOE_LAYER_MAJOR_LOOP") != nullptr && atoi(getenv("LLAMA_MOE_LAYER_MAJOR_LOOP")) != 0;
    const bool is_loop     = model.arch == LLM_ARCH_INKLING2_LOOP;
    const bool refuse_loop = is_loop && !lm_loop;
    const bool visit_views = is_loop && lm_loop;
    // a sampler reads the outputs of its own graph: an all-outputs batch would need one in every member
    const bool all_out_sampler = !sampling.samplers.empty() && n_outputs_all == n_tokens_all;
    // the server extensions (MTP nextn rows, backend samplers, DFlash layer inputs) only take cases out of the plain refusal
    bool refuse = false;
    if (!moe_cache || cparams.embeddings || cparams.embeddings_nextn || cparams.embeddings_nextn_dev || !cparams.causal_attn ||
            !sampling.samplers.empty() || layer_inp_dev != nullptr ||
            refuse_loop ||
            std::any_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; }) ||
            n_tokens_all - n_tokens_prev <= (int64_t) cparams.n_ubatch + llama_moe_cache::n_small_max || !eligible(mctx->get_ubatch())) {
        refuse = !moe_cache || cparams.embeddings || ((cparams.embeddings_nextn || cparams.embeddings_nextn_dev) && !lm_nextn) || !cparams.causal_attn ||
            (!sampling.samplers.empty() && !lm_samplers) || all_out_sampler || (layer_inp_dev != nullptr && !lm_layer_inp) ||
            refuse_loop ||
            // layer inputs written to the device buffer by set_rows at batch rows (a DFlash target): members write disjoint rows,
            // the read-event wait is before the ubatch loop and the written-event record after it, as in decode(); host extraction refuses
            ((!cparams.embeddings_layer_inp_dev || layer_inp_dev == nullptr || !lm_layer_inp) &&
                std::any_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; })) ||
            n_tokens_all - n_tokens_prev <= (int64_t) cparams.n_ubatch + llama_moe_cache::n_small_max || !eligible(mctx->get_ubatch());
    }
    if (refuse) {
        if (lm_verbose && moe_cache && n_tokens_all - n_tokens_prev > (int64_t) cparams.n_ubatch + llama_moe_cache::n_small_max) {
            const auto & ub = mctx->get_ubatch();
            LLAMA_LOG_INFO("%s: not layer-major: samplers %d embeddings %d nextn %d causal %d ubatch %u (eligible %d, seqs %u)\n", __func__,
                (int) !sampling.samplers.empty(), (int) cparams.embeddings, (int) cparams.embeddings_nextn, (int) cparams.causal_attn,
                ub.n_tokens, (int) eligible(ub), ub.n_seqs_unq);
        }
        return 0;
    }
    if (chain && chain->single) {
        chain.reset(); // its memory counts for the group
    }
    if (n_outputs_all != n_tokens_all) {
        const auto & ub0 = mctx->get_ubatch();
        for (uint32_t i = 0; i < ub0.n_tokens; i++) {
            if (ub0.output[i]) {
                return 0;
            }
        }
    } else {
        return 0;
    }

    compute_bufs_claim(false);

    // the members whose extra device memory (staging slots, graph results) fits next to what is free now; a group that would run
    // the device out of memory mid-graph is not started (LLAMA_MOE_LAYER_MAJOR_GUARD=0 disables the check)
    int ub_max = lm_ub_max;
    if (lm_window > 0 && cparams.n_ubatch > 0) {
        ub_max = std::max(1, std::min<int>(ub_max, (int) ((lm_window + cparams.n_ubatch - 1)/cparams.n_ubatch)));
    }
    bool lm_lent_group = false;
    bool lm_topup_done = false; // one prompt-loan top-up per group (run_range)
    // LLAMA_MOE_PROMPT_TOPUPS=<n> (default 1): more of them, as the graph of the retry can need a little more than the refused one, and
    // a split uploads the uncached experts once more
    static const int lm_topup_max = []() {
        const char * e = llama_one_pass_env("LLAMA_MOE_PROMPT_TOPUPS", "3");
        return e != nullptr ? std::clamp(atoi(e), 1, 8) : 1;
    }();
    int  lm_topup_n = 0;
    // LLAMA_MOE_LAYER_MAJOR_LEND_RETRY: "1" on, any other value off, unset = on with the adaptive grow floor (#705 v2). That floor
    // asks the pre-group fit for the growth only, so the up-front idle lend no longer fires and a group whose real growth
    // exceeds the estimate was split ("split at 2", "0 lends so far" on 16 GB); the retry lends once before splitting
    static const bool lm_lend_retry = []() {
        const char * e = getenv("LLAMA_MOE_LAYER_MAJOR_LEND_RETRY");
        if (e == nullptr) {
            // unset: the same env test that sets lm_floor_adaptive in the constructor
            return llama_lm_floor_adaptive_from_env(getenv("LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"), getenv("LLAMA_MOE_LAYER_MAJOR_RESERVE_AUTO"));
        }
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    static const bool lm_guard = getenv("LLAMA_MOE_LAYER_MAJOR_GUARD") == nullptr || atoi(getenv("LLAMA_MOE_LAYER_MAJOR_GUARD")) != 0;
    // LLAMA_MOE_PROMPT_LEND_SIZE_FROM_GROWTH (default on, =0 restores the earlier asks): the prompt loan sized from the growth the
    // scheduler measures, its staging slots counted, above the merged graph cap too (llama-lm-lend-size.h)
    static const bool lm_lend_from_growth = []() {
        const char * e = getenv("LLAMA_MOE_PROMPT_LEND_SIZE_FROM_GROWTH");
        return e == nullptr || atoi(e) != 0;
    }();
    // a pipelined group (LLAMA_MOE_PROMPT_PIPELINE) raises the scheduler's staging depth for itself only
    bool lm_pipe = false;
    int  lm_pipe_slots = 0; // its staging slots, fewer once the memory beside the measured graph is short
    struct lm_depth_guard {
        ggml_backend_sched_t sched;
        const bool & on;
        ~lm_depth_guard() {
            if (on) {
                ggml_backend_sched_set_prefetch_depth(sched, 0);
                ggml_backend_sched_set_prefetch_hold (sched, false);
            }
        }
    } lm_depth_restore { sched.get(), lm_pipe };
    // LLAMA_MOE_PROMPT_BY_MEMBER=1 (default off): the graph of a pipelined group runs the pieces of a layer member by member. In the usual order the
    // up products of all the members wait for the down experts: 160 MiB per 1024 tokens of NemoChonk (10 experts x 4096 x F32), so a 24 GB card
    // held no group of 16 with more than one staging slot, and with one slot the uploads do not overlap the products. By member, the slots hold the
    // experts of a whole layer until its last product, so only slots for two layers upload all of the next one meanwhile: with fewer wanted
    // (LLAMA_MOE_PROMPT_PIPELINE=4 and a layer of gate, up and down) the usual order is faster. Short memory may still take the slots down to one
    // more than a layer needs
    static const bool lm_by_member_env = getenv("LLAMA_MOE_PROMPT_BY_MEMBER") != nullptr && atoi(getenv("LLAMA_MOE_PROMPT_BY_MEMBER")) != 0;
    int lm_layer_pieces = 1; // the most expert tensors that one layer uploads, known once the group's order is
    auto lm_by_member = [&]() {
        return lm_by_member_env && lm_pipe && lm_layer_pieces > 1 && lm_pipe_depth >= 2*lm_layer_pieces && lm_pipe_slots > lm_layer_pieces;
    };
    // the guard sized the group to the free memory: the scheduler's alloc limit then only keeps the pool margin free
    const bool lm_guarded = lm_guard && lm_largest_host > 0;
    if (lm_guarded) {
        size_t buf_now = 0;
        for (auto & b : backend_ptrs) {
            if (llama_lm_buf_is_host(b)) {
                continue;
            }
            buf_now += ggml_backend_sched_get_buffer_size(sched.get(), b);
        }
        auto measure_free = [&]() {
            size_t fm = SIZE_MAX;
            for (auto & bk : backend_ptrs) {
                ggml_backend_dev_t dev = ggml_backend_get_device(bk);
                if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    size_t fr = 0, tot = 0;
                    ggml_backend_dev_memory(dev, &fr, &tot);
                    fm = std::min(fm, fr);
                }
            }
            return fm;
        };
        size_t free_min = measure_free();
        const char * GGML_SCHED_PREFETCH_DEPTH = getenv("GGML_SCHED_PREFETCH_DEPTH");
        const double frac0 = lm_cached_frac();
        lm_pipe = lm_pipe_depth > 0 && lm_window == 0 && lm_share == nullptr && frac0 >= 0.0 && frac0 < 0.98;
        lm_pipe_slots = lm_pipe ? ggml_backend_sched_set_prefetch_depth(sched.get(), lm_pipe_depth) : 0;
        const std::string depth_pipe = std::to_string(lm_pipe_slots);
        if (lm_pipe) {
            GGML_SCHED_PREFETCH_DEPTH = depth_pipe.c_str();
        }
        // the cached share from which the routed union is copied when its split starts; never for a pipelined group
        double lm_whole_max = lm_pipe ? 2.0 : lm_share != nullptr ? -1.0 : this->lm_whole_max;
        const size_t depth = (size_t) std::max(1, GGML_SCHED_PREFETCH_DEPTH ? atoi(GGML_SCHED_PREFETCH_DEPTH) : 2);
        // prefetch mode: the copies use the scheduler's staging slots and are uploaded while the previous layer computes;
        // sync mode: no staging slots, each copy is made when its split starts (as on the usual path) but once for the group,
        // with the cached experts copied on the device and only the others uploaded
        // the usual graphs at this position: the buffers a usual ubatch of n_ubatch tokens used, plus (flash attention) the larger
        // KQ masks up to the end of the group, bounded by the first reserve (sized for the whole context)
        const int64_t pos0 = (int64_t) mctx->get_ubatch().pos[0];
        auto base = [&](int k) -> size_t {
            if (lm_buf_seen == 0 || !cparams.flash_attn) {
                return lm_buf_normal;
            }
            const int64_t pos_end = pos0 + (int64_t) k*cparams.n_ubatch;
            const size_t  grow    = (size_t) std::max<int64_t>(0, pos_end - lm_buf_seen_pos)*cparams.n_ubatch*sizeof(ggml_fp16_t)*2;
            return std::min(lm_buf_normal, lm_buf_seen + grow);
        };
        // a learned growth applies from the position it was measured at on (the masks grow with the position)
        auto per_member = [&](int k) -> size_t {
            const int64_t pos_end = pos0 + (int64_t) k*cparams.n_ubatch;
            static const char * env = getenv("LLAMA_MOE_LAYER_MAJOR_LEARN_STEPS");
            static const bool steps = env == nullptr || atoi(env) != 0;
            if (steps) {
                return std::max(lm_per_member, lm_learned_steps.at(pos_end));
            }
            return lm_learned_pm > 0 && pos_end >= lm_learned_pos ? std::max(lm_per_member, lm_learned_pm) : lm_per_member;
        };
        const size_t lend_c_log = kv_lend.active && llama_kv_lend_group_staging() ? kv_lend.compute_log : 0;
        auto need = [&](int k, bool pf) -> size_t {
            // a lent context counts a group with staging slots from the compute buffers at the logical context
            const auto & base_now = base;
            const auto   base     = [&](int k) { return llama_lm_lent_base(base_now(k), lend_c_log, pf); };
            // per_member(k) is lm_per_member until a growth was learned
            const size_t want = lm_learned_pm > 0 ? base(k) + (pf ? depth*lm_largest_host : 0) + (size_t) (k - 1)*per_member(k) : [&] {
                const size_t want = base(k) + (pf ? depth*lm_largest_host : 0) + (size_t) (k - 1)*lm_per_member;
                return want;
            }();
            // an adaptive floor (llama-lm-reserve.h) asks only for the pools' reserve here and becomes the headroom that stays free
            // after the growth (lm_grow_headroom)
            if (lm_floor_adaptive) {
                return llama_lm_group_need(want, buf_now, lm_grow_floor, lm_pool_reserve, true);
            }
            // growing the compute buffers must leave lm_grow_floor free (the pools' lm_pool_reserve is part of it)
            if (want > buf_now && lm_grow_floor > lm_pool_reserve) {
                return want - buf_now + lm_grow_floor;
            }
            return (want > buf_now ? want - buf_now : 0) + lm_pool_reserve;
        };
        auto fit = [&](bool pf) {
            if (pf && kv_lend.lm_no_staging) {
                return 0;
            }
            int k = ub_max;
            while (k >= 2 && free_min != SIZE_MAX && need(k, pf) > free_min) {
                k--;
            }
            return k;
        };
        int k_pf_fit = 0, k_sync_fit = 0;
        auto fit_both = [&]() {
            const int k_pf   = fit(true);
            const int k_sync = lm_sync_ok ? fit(false) : 0;
            k_pf_fit   = k_pf;
            k_sync_fit = k_sync;
        };
        fit_both();
        int k_pf   = k_pf_fit;
        int k_sync = k_sync_fit;
        // the largest group the batch allows does not fit: borrow the compute buffers of the idle contexts on these devices
        if (lm_lend && std::max(k_pf, k_sync) < ub_max) {
            const size_t lent = lm_lend_idle();
            if (lent > 0) {
                lm_lent_group = true;
                lm_n_lent++;
                lm_lent_bytes += lent;
                free_min = measure_free();
                fit_both();
                k_pf     = k_pf_fit;
                k_sync   = k_sync_fit;
                if (lm_verbose) {
                    LLAMA_LOG_INFO("%s: %.2f MiB of compute buffers of idle contexts freed (LLAMA_MOE_LAYER_MAJOR_LEND)\n", __func__, lent/1048576.0);
                }
            }
        }
        // the ubatches that the group can hold with in-call checkpoint cuts: it ends before a ubatch too short to join. The loan covers no more
        int ub_max_cuts = ub_max;
        if (!cut_snaps.empty()) {
            std::vector<int64_t> ends;
            for (const auto & cs : cut_snaps) {
                ends.push_back((int64_t) cs.idx);
            }
            const int k = llama_lm_cut_members(ends, n_tokens_prev, n_tokens_all, cparams.n_ubatch, prefetch_min_batch, llama_moe_cache::n_small_max, lm_small_max);
            ub_max_cuts = std::max(1, std::min(ub_max, k));
        }
        // still smaller than the largest group the batch allows: the MoE cache lends slots for the prompt (LLAMA_MOE_PROMPT_LEND),
        // sized to that group's need in the mode the choice below takes for it; the memory comes back before decode
        if (lm_prompt_lend && moe_cache && moe_cache->prompt_lendable()) {
            const int ub_max = ub_max_cuts;
            // a pipelined group needs its staging slots: a group that only fits without them still borrows
            int k_sync = lm_pipe ? 0 : k_sync_fit;
            const int64_t n_left = (n_tokens_all - n_tokens_prev + (int64_t) cparams.n_ubatch - 1)/(int64_t) cparams.n_ubatch;
            const int k_t = (int) std::min<int64_t>(ub_max, n_left);
            if (k_t >= 2 && std::max(k_pf, k_sync) < k_t && free_min != SIZE_MAX) {
                const bool sync_first = lm_sync_ok && lm_union_ok && lm_cached_frac() >= lm_whole_max;
                const size_t need_s = lm_sync_ok ? need(k_t, false) : SIZE_MAX;
                const size_t need_p = need(k_t, true);
                // a growth per member measured on an earlier group, at or before the end of this one, where it is above the estimate
                const int64_t pos_t      = pos0 + (int64_t) k_t*cparams.n_ubatch;
                const size_t  pm_learned = lm_lend_from_growth ? lm_growth_learned.at(!sync_first, pos_t) : 0;
                const size_t  need_t     = sync_first ? need_s : need_p;
                const size_t  need_l     = need_t != SIZE_MAX ? llama_lm_lend_need(need_t, k_t, per_member(k_t), pm_learned) : need_t;
                if (lm_verbose && need_l != need_t) {
                    LLAMA_LOG_INFO("%s: prompt loan of a group of %d sized from a measured growth of %.2f MiB per member (estimate %.2f MiB): "
                        "%.2f -> %.2f MiB (LLAMA_MOE_PROMPT_LEND_SIZE_FROM_GROWTH)\n", __func__, k_t, pm_learned/1048576.0,
                        per_member(k_t)/1048576.0, need_t/1048576.0, need_l/1048576.0);
                }
                // prefetch mode (staging slots, the uploads overlap the previous layer) where the choice below prefers it
                const size_t target = need_l;
                if (target != SIZE_MAX && target > free_min) {
                    const size_t ask = target - free_min + lm_prompt_lend_margin;
                    size_t lent = 0;
                    for (auto & bk : backend_ptrs) {
                        ggml_backend_dev_t dev = ggml_backend_get_device(bk);
                        if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                            lent += moe_cache->prompt_lend(bk, ask, lm_prompt_lend_frac);
                        }
                    }
                    if (lent > 0) {
                        lm_n_prompt_lend++;
                        lm_prompt_lent_bytes += lent;
                        const size_t free_before = free_min;
                        free_min = measure_free();
                        fit_both();
                        k_pf   = k_pf_fit;
                        k_sync = k_sync_fit;
                        if (lm_verbose) {
                            LLAMA_LOG_INFO("%s: MoE cache lent %.2f MiB for a group of %d (asked %.2f): %.2f -> %.2f MiB free (LLAMA_MOE_PROMPT_LEND)\n", __func__,
                                lent/1048576.0, k_t, ask/1048576.0, free_before/1048576.0, free_min/1048576.0);
                        }
                    }
                }
            }
        }
        k_sync = k_sync_fit; // as after the loan above
        // sync mode with the routed union never copies more than the ubatches one by one: two members suffice;
        // whole sync copies (no union) move about the bytes of two routed copies, so they need three or more
        const int k_sync_min = lm_union_ok ? 2 : 3;
        // a large MoE cache: the whole copies upload every host expert, the union only the uncached ones it routes
        const double frac = lm_cached_frac();
        // a smaller group uploads the uncached experts once more: without the memory for the whole group the pipeline steps back
        const int64_t k_all = std::min<int64_t>(ub_max_cuts, (n_tokens_all - n_tokens_prev + (int64_t) cparams.n_ubatch - 1)/(int64_t) cparams.n_ubatch);
        if (lm_pipe && k_pf < k_all && k_sync > k_pf) {
            lm_whole_max = -1.0;
        }
        const bool prefer_sync = lm_union_ok && k_sync >= 2 && frac >= lm_whole_max;
        const int k_min = std::min(3, ub_max);
        if (!prefer_sync && (k_pf >= k_min || (k_pf >= 2 && k_sync < k_sync_min))) {
            ub_max = k_pf;
            lm_sync_mode = false;
        } else if (k_sync >= k_sync_min) {
            ub_max = k_sync;
            lm_sync_mode = true;
        } else {
            if (lm_verbose) {
                LLAMA_LOG_INFO("%s: not layer-major: %.2f MiB free, a group of 2 needs %.2f MiB, of 3 without staging %.2f MiB\n", __func__,
                    free_min/1048576.0, need(2, true)/1048576.0, need(3, false)/1048576.0);
                LLAMA_LOG_INFO("%s: a group of 2 without staging needs %.2f MiB\n", __func__, need(2, false)/1048576.0);
            }
            return 0;
        }
        if (lm_pipe && lm_sync_mode) {
            ggml_backend_sched_set_prefetch_depth(sched.get(), 0);
            lm_pipe = false;
            if (lm_verbose) {
                LLAMA_LOG_INFO("%s: prompt pipeline: no memory for %zu staging slots beside a group of %" PRId64 "\n", __func__, depth, k_all);
            }
        }
        if (lm_pipe) {
            lm_pipe_n++;
        }
        // the group's allocation headroom: the fixed floor, or what stays free after its planned growth (need = growth + pool)
        lm_grow_headroom = llama_lm_grow_headroom(free_min, need(ub_max, !lm_sync_mode) - lm_pool_reserve, lm_grow_floor, lm_pool_reserve,
            lm_floor_adaptive);
        // with memory to spare, keep free only about what the group needs (mult x its growth and the pools' reserve)
        if (lm_floor_adaptive && lm_grow_floor > lm_pool_reserve) {
            lm_grow_headroom = llama_lm_grow_headroom_capped(lm_grow_headroom, need(ub_max, !lm_sync_mode) - lm_pool_reserve, lm_pool_reserve,
                lm_floor_adaptive, lm_headroom_cap);
        }
        // a shortened group (LLAMA_SERVER_PROMPT_GROUP_SHARED) keeps free what the pools need, as with a small --batch-size: a loan for more
        // takes about 90 ms of each group (RTX 4060 Ti behind PCIe 3.0). It does not join products, so without the memory for that
        if (lm_window > 0 && lm_share == nullptr && lm_group_shared) {
            const size_t pool = lm_pool_reserve - (lm_join() > 0 ? std::min(lm_pool_reserve, (size_t) 64 << 20) : 0);
            lm_grow_headroom = std::min(lm_grow_headroom, std::max(pool, (size_t) 256 << 20));
        }
        if (lm_verbose && lm_floor_adaptive && lm_grow_floor > lm_pool_reserve) {
            LLAMA_LOG_INFO("%s: grow floor adaptive: %.2f MiB kept free while the group grows (" LLAMA_LM_RESERVE_AUTO_MARKER ")\n", __func__,
                lm_grow_headroom/1048576.0);
        }
        if (lm_verbose) {
            LLAMA_LOG_INFO("%s: %.2f MiB free, %.0f%% of the host experts cached: groups of up to %d ubatches, %s\n", __func__,
                free_min/1048576.0, 100.0*frac, ub_max,
                lm_sync_mode ? (lm_union_ok ? "routed union copied when its split starts (no staging slots)" : "copies made when their split starts (no staging slots)")
                             : "copies prefetched into staging slots");
        }
    }

    const int64_t t0_us = ggml_time_us();
    const auto gtype = ctx_type_to_graph_type(cparams.ctx_type);

    struct lm_ub {
        const llama_ubatch * ub;
        llm_graph_result   * res;
        ggml_cgraph        * gf;
        int32_t              n_outputs;
        size_t               n_leafs;
        int64_t              n_tokens_before;
    };
    std::vector<lm_ub> group;
    // as decode does for a failed process_ubatch
    auto lm_rollback = [&](const llama_ubatch * cur) {
        llama_pos pos_min[LLAMA_MAX_SEQ];
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            pos_min[s] = std::numeric_limits<llama_pos>::max();
        }
        auto add = [&](const llama_ubatch & ub) {
            for (uint32_t i = 0; i < ub.n_tokens; ++i) {
                const auto & seq_id = ub.seq_id[i][0];
                pos_min[seq_id] = std::min(pos_min[seq_id], ub.pos[i]);
            }
        };
        for (const auto & g : group) {
            add(*g.ub);
        }
        if (cur != nullptr) {
            add(*cur);
        }
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (pos_min[s] != std::numeric_limits<llama_pos>::max()) {
                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);
                memory->seq_rm(s, pos_min[s], -1);
            }
        }
    };

    gf_res_prev_active = nullptr;
    moe_cache_ids.clear();
    ggml_backend_sched_reset(sched.get());
    ggml_backend_sched_use_full_hash(sched.get());
    ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

    moe_cache_seed      = false;
    moe_cache_seed_prev = false;
    moe_cache_record    = false;

    // pageable: the scheduler copies user inputs synchronously, and pinning per prompt costs more than it saves
    ggml_backend_buffer_type_t inp_buft = ggml_backend_cpu_buffer_type();

    // the rows of the CPU for the tokens of the whole group
    struct lm_rows_guard {
        llama_moe_prompt_cpu * pc;
        int64_t n_ubatch;
        ~lm_rows_guard() {
            if (pc != nullptr) {
                pc->set_rows(n_ubatch);
            }
        }
    } lm_rows_restore { lm_share, (int64_t) cparams.n_ubatch };
    if (lm_share != nullptr) {
        lm_share->set_rows(std::min<int64_t>(n_tokens_all - n_tokens_prev, (int64_t) (ub_max + lm_small_max)*cparams.n_ubatch));
    }

    llama_kv_hot_ubatch_scope hot_scope(this, [this]() { for (auto & backend : backends) { ggml_backend_synchronize(backend.get()); } });

    lm_arena_used = 0;
    lm_arena_old.clear();
    if (rows_ahead) {
        rows_ahead->begin();
    }
    int64_t n_outputs_group = 0;
    int64_t n_tokens_group  = 0;
    int64_t t_build_us = 0, t_set_us = 0;
    // in-call checkpoints: the snapshots armed on members of this group (snapshot, member), and one taken after the group
    std::vector<std::pair<size_t, size_t>> cut_armed;
    int64_t cut_after = -1;
    more = true;
    // ub_max <= lm_ub_max: the group size chosen above for the free memory
    // a short ubatch that joins the group makes room for itself
    auto room_small = [&]() {
        if (joins_small(mctx->get_ubatch())) {
            ub_max++;
            lm_ub_max++;
        }
    };
    room_small();
    while ((int) group.size() < lm_ub_max) {
        if ((int) group.size() >= ub_max) {
            break;
        }
        const auto & ub = mctx->get_ubatch();
        if (!group.empty() && !eligible(ub)) {
            break;
        }
        // KV window: the rows of one sequence cannot make room for another one before the group is computed
        if (!group.empty() && ub.seq_id_unq[0] != group.front().ub->seq_id_unq[0] && memory->window_seqs(0) > 0) {
            break;
        }
        int32_t n_out = 0;
        if (n_outputs_all == n_tokens_all) {
            n_out = ub.n_tokens;
        } else {
            for (uint32_t i = 0; i < ub.n_tokens; i++) {
                n_out += (int32_t) (ub.output[i] != 0);
            }
        }
        // the outputs stay allocated until the merged graph ends
        if (!group.empty() && n_outputs_group + n_out > std::max<int64_t>(1, cparams.n_ubatch/4)) {
            break;
        }
        // a backend sampler reads the outputs of its own graph: a ubatch with outputs runs alone after the group
        if (!group.empty() && n_out > 0 && !sampling.samplers.empty()) {
            break;
        }
        n_outputs = n_out;

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
            lm_rollback(&ub);
            ret = -3;
            return -1;
        }

        const size_t k = group.size();
        if (lm_res.size() <= k) {
            lm_res.resize(k + 1);
        }
        if (!lm_res[k]) {
            lm_res[k].reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
        }
        auto * res = lm_res[k].get();
        res->reset();
        const int64_t tb0 = ggml_time_us();
        // the inputs of the members lie in the arena, which is plain host memory. An input that build_inp_embd() gives to the device (picture data
        // that stays there, embeddings_input_dev) would be read by the device at its host address: the scheduler copies only what is assigned to
        // the CPU. So the members take their embeddings as host inputs. LLAMA_MOE_LAYER_MAJOR_EMBD_HOST=0: as before
        static const bool lm_embd_host = getenv("LLAMA_MOE_LAYER_MAJOR_EMBD_HOST") == nullptr || atoi(getenv("LLAMA_MOE_LAYER_MAJOR_EMBD_HOST")) != 0;
        auto build_member = [&]() -> ggml_cgraph * {
            llm_graph_params gp = graph_params(res, ub, mctx, gtype);
            gp.rows_ahead = rows_ahead.get();
            if (lm_embd_host) {
                gp.cparams.embeddings_input_dev = false;
            }
            if (!sampling.samplers.empty()) {
                // with a sampler attached no member has outputs, so no member samples
                gp.samplers.clear();
            }
            return model.build_graph(gp);
        };
        ggml_cgraph * gf = build_member();
        n_small += joins_small(ub);
        t_build_us += ggml_time_us() - tb0;
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to build the graph of ubatch %zu\n", __func__, k);
            lm_rollback(&ub);
            ret = -3;
            return -1;
        }
        // the h_nextn rows go to the device buffer inside the graph (build_h_nextn_dev): no member has to keep them as a
        // graph output until the merged graph ends (an unmasked 1024-token ubatch holds n_embd_out*1024 floats)
        if (write_h_nextn && res->t_h_nextn != nullptr && res->t_h_nextn != res->t_logits && res->t_h_nextn != res->t_embd &&
                res->t_h_nextn != res->t_embd_pooled) {
            res->t_h_nextn->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
        }

        // inputs are set now: later members change the memory state they read
        std::vector<ggml_tensor *> inps;
        size_t inp_size = 0;
        const size_t align = ggml_backend_buft_get_alignment(inp_buft);
        auto add_inp = [&](ggml_tensor * t) {
            if ((t->flags & GGML_TENSOR_FLAG_INPUT) && t->data == nullptr && t->view_src == nullptr && t->buffer == nullptr &&
                    std::find(inps.begin(), inps.end(), t) == inps.end()) {
                inps.push_back(t);
                inp_size += GGML_PAD(ggml_backend_buft_get_alloc_size(inp_buft, t), align);
            }
        };
        // no public accessor for the leaf list
        size_t n_leafs = 0;
        {
            std::unordered_set<const ggml_tensor *> srcs;
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                ggml_tensor * node = ggml_graph_node(gf, i);
                add_inp(node);
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    ggml_tensor * src = node->src[j];
                    if (src != nullptr && src->op == GGML_OP_NONE && srcs.insert(src).second) {
                        add_inp(src);
                        n_leafs++;
                    }
                }
            }
        }
        inp_size += align;
        static const bool lm_host_fast = []() {
            const char * v = getenv("LLAMA_LM_HOST_FAST");
            const bool on = v != nullptr && std::strcmp(v, "1") == 0;
            if (on) {
                LLAMA_LOG_INFO("decode_layer_major: LLAMA_LM_HOST_FAST=1 active (growth-aware warm lm_arena, direct host get_rows, wrapped-ring SWA mask fill)\n");
            }
            return on;
        }();
        // LLAMA_LM_HOST_FAST=1: size a new arena for the ubatches the group can still take plus the growth of their masks,
        // so a group allocates it once; the arena then fits and the usual sizing below is skipped
        if (lm_host_fast && (!lm_arena || lm_arena_used + inp_size > ggml_backend_buffer_get_size(lm_arena.get()))) {
            const size_t rem = (size_t) std::max<int>(1, std::min(lm_ub_max, ub_max) - (int) k);
            size_t growth_extra = 0;
            if (rem > 1) {
                const size_t mask_elem = (cparams.flash_attn ? sizeof(ggml_fp16_t) : sizeof(float)) * (model.hparams.is_swa_any() ? 2u : 1u);
                growth_extra = (rem * (rem - 1) / 2) * (size_t) ub.n_tokens * (size_t) ub.n_tokens * mask_elem;
            }
            const size_t want_fast = std::max<size_t>(inp_size*rem + growth_extra, lm_arena ? ggml_backend_buffer_get_size(lm_arena.get())*3/2 : 0);
            if (lm_arena) {
                lm_arena_old.push_back(std::move(lm_arena));
            }
            lm_arena.reset(ggml_backend_buft_alloc_buffer(inp_buft, want_fast));
            lm_arena_used = 0;
            if (!lm_arena) {
                LLAMA_LOG_ERROR("%s: failed to allocate %.2f MiB of inputs\n", __func__, want_fast/1048576.0);
                lm_rollback(&ub);
                ret = -2;
                return -1;
            }
            if (lm_verbose) {
                LLAMA_LOG_INFO("%s: input arena of %.2f MiB\n", __func__, want_fast/1048576.0);
            }
        }
        // a group that outgrows the arena starts a larger one, the earlier members keep the old one until the group is computed
        if (!lm_arena || lm_arena_used + inp_size > ggml_backend_buffer_get_size(lm_arena.get())) {
            const size_t want = std::max<size_t>(inp_size*(size_t) (lm_ub_max - k), lm_arena ? ggml_backend_buffer_get_size(lm_arena.get())*3/2 : 0);
            if (lm_arena) {
                lm_arena_old.push_back(std::move(lm_arena));
            }
            lm_arena.reset(ggml_backend_buft_alloc_buffer(inp_buft, want));
            lm_arena_used = 0;
            if (!lm_arena) {
                LLAMA_LOG_ERROR("%s: failed to allocate %.2f MiB of inputs\n", __func__, want/1048576.0);
                lm_rollback(&ub);
                ret = -2;
                return -1;
            }
            if (lm_verbose) {
                LLAMA_LOG_INFO("%s: input arena of %.2f MiB\n", __func__, want/1048576.0);
            }
        }
        {
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(lm_arena.get());
            size_t off = lm_arena_used;
            for (ggml_tensor * t : inps) {
                off = GGML_PAD(off, align);
                if (ggml_backend_tensor_alloc(lm_arena.get(), t, base + off) != GGML_STATUS_SUCCESS) {
                    LLAMA_LOG_ERROR("%s: failed to place an input\n", __func__);
                    lm_rollback(&ub);
                    ret = -2;
                    return -1;
                }
                off += ggml_backend_buft_get_alloc_size(inp_buft, t);
            }
            lm_arena_used = GGML_PAD(off, align);
        }
        const int64_t ts0 = ggml_time_us();
        res->set_inputs(&ub);
        t_set_us += ggml_time_us() - ts0;

        group.push_back({ &ub, res, gf, n_out, n_leafs, n_tokens_prev + n_tokens_group });
        n_tokens_group += ub.n_tokens;
        n_outputs_group += n_out;
        moe_cache->count_large_ubatch();

        // a batch cut after this member: its memory state is applied and its inputs are set, so the metadata of the snapshot is
        // final; the tensor bytes are copied right after this member's graph writes them, before a later member overwrites them
        bool cut_stop = false;
        if (cut_next < cut_snaps.size() && n_tokens_prev + n_tokens_group >= cut_snaps[cut_next].idx) {
            GGML_ASSERT(n_tokens_prev + n_tokens_group == cut_snaps[cut_next].idx && "a ubatch crosses a batch cut");
            cut_record(cut_snaps[cut_next]);
            if (cut_arm(cut_next, gf)) {
                cut_armed.emplace_back(cut_next, group.size() - 1);
            } else {
                // a region this member does not write: the group ends here and the state is saved after it
                cut_snaps[cut_next].data.clear();
                cut_snaps[cut_next].raw.clear();
                cut_snaps[cut_next].regions.clear();
                cut_after = (int64_t) cut_next;
                cut_stop  = true;
            }
            cut_next++;
        }

        if (!mctx->next()) {
            more = false;
            break;
        }
        room_small();
        // its narrowed last layer takes the MoE cache lookup, whose host slot maps every graph shares
        if (n_out > 0) {
            break;
        }
        if (cut_stop) {
            break;
        }
    }

    // a later visit of a looped layer reads the weight through its own view of the whole tensor (llama_model_shared_host_views, op NONE):
    // with visit_views it counts as a weight of its own, so each visit gets its cut, its copy and its list of routed experts
    auto host_weight = [visit_views](const ggml_tensor * t) -> const ggml_tensor * {
        while (t->view_src != nullptr && !(visit_views && t->op == GGML_OP_NONE && t->buffer != nullptr && ggml_nbytes(t) == ggml_nbytes(t->view_src))) {
            t = t->view_src;
        }
        return t->buffer != nullptr && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            ggml_backend_buffer_is_host(t->buffer) ? t : nullptr;
    };
    std::vector<std::vector<int>>               cuts(group.size()); // first node of each piece
    std::vector<std::vector<const ggml_tensor *>> cw(group.size());   // weight that starts each piece
    bool aligned = true;
    for (size_t k = 0; k < group.size(); ++k) {
        ggml_cgraph * gf = group[k].gf;
        std::unordered_set<const ggml_tensor *> seen;
        cuts[k].push_back(0);
        cw[k].push_back(nullptr);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            const ggml_tensor * node = ggml_graph_node(gf, i);
            const ggml_tensor * w = nullptr;
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (node->src[j] != nullptr) {
                    const ggml_tensor * hw = host_weight(node->src[j]);
                    if (hw != nullptr && seen.insert(hw).second && w == nullptr) {
                        w = hw;
                    }
                }
            }
            if (w != nullptr) {
                if (i > 0) {
                    cuts[k].push_back(i);
                    cw[k].push_back(w);
                } else {
                    cw[k][0] = w;
                }
            }
        }
    }
    // a cut the first graph lacks (e.g. the lookup of a last layer narrowed to the outputs) goes right after the graph's previous one
    std::vector<const ggml_tensor *> order = cw[0];
    std::vector<std::vector<size_t>> slot(group.size());   // index of each piece in `order`
    {
        std::vector<std::vector<int64_t>> ids(group.size());
        std::vector<int64_t> oid(order.size());
        for (size_t i = 0; i < order.size(); ++i) {
            oid[i] = (int64_t) i;
        }
        int64_t next_id = (int64_t) order.size();
        ids[0] = oid;
        for (size_t k = 1; k < group.size() && aligned; ++k) {
            size_t p = 0;
            for (size_t j = 0; j < cw[k].size(); ++j) {
                const ggml_tensor * w = cw[k][j];
                size_t q = p;
                while (q < order.size() && order[q] != w) {
                    q++;
                }
                if (j == 0 && q != 0) {
                    aligned = false;
                    break;
                }
                if (q == order.size()) {
                    order.insert(order.begin() + (std::ptrdiff_t) p, w);
                    oid.insert(oid.begin() + (std::ptrdiff_t) p, next_id++);
                    q = p;
                }
                ids[k].push_back(oid[q]);
                p = q + 1;
            }
        }
        std::unordered_map<int64_t, size_t> pos;
        for (size_t i = 0; i < oid.size(); ++i) {
            pos[oid[i]] = i;
        }
        for (size_t k = 0; k < group.size() && aligned; ++k) {
            for (int64_t id : ids[k]) {
                slot[k].push_back(pos[id]);
            }
        }
    }
    std::vector<const ggml_tensor *> & cut_w = order;

    // other host tensors read by several graphs (slot maps, a host KV cache) would be copied once for all: run the graphs one by one
    if (aligned && group.size() > 1) {
        std::unordered_map<const ggml_tensor *, size_t> owner;
        for (size_t k = 0; k < group.size() && aligned; ++k) {
            ggml_cgraph * gf = group[k].gf;
            for (int i = 0; i < ggml_graph_n_nodes(gf) && aligned; ++i) {
                const ggml_tensor * node = ggml_graph_node(gf, i);
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    const ggml_tensor * t = node->src[j];
                    while (t != nullptr && t->view_src != nullptr) {
                        t = t->view_src;
                    }
                    if (t == nullptr || t->op != GGML_OP_NONE || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer) ||
                            ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                            t->buffer == lm_arena.get() || std::any_of(lm_arena_old.begin(), lm_arena_old.end(),
                                [&](const ggml_backend_buffer_ptr & b) { return b.get() == t->buffer; })) {
                        continue;
                    }
                    auto it = owner.emplace(t, k).first;
                    if (it->second != k) {
                        LLAMA_LOG_WARN("%s: host tensor %s is read by ubatches %zu and %zu of the group\n", __func__, t->name, it->second, k);
                        aligned = false;
                        break;
                    }
                }
            }
        }
    }

    ggml_context_ptr ctx_m;
    auto build_merged = [&](size_t a, size_t b) -> ggml_cgraph * {
        size_t size = 64;
        for (size_t k = a; k < b; ++k) {
            size += (size_t) ggml_graph_n_nodes(group[k].gf) + group[k].n_leafs;
        }
        const size_t meta = ggml_graph_overhead_custom(size, false) + ggml_tensor_overhead();
        if (lm_meta.size() < meta) {
            lm_meta.resize(meta);
        }
        ggml_init_params ip = { lm_meta.size(), lm_meta.data(), true };
        ctx_m.reset(ggml_init(ip));
        ggml_cgraph * g = ggml_new_graph_custom(ctx_m.get(), size, false);
        const size_t n_pieces = order.size();
        // In a NemoChonk pair the shortcut routes independently of the attention
        // write. Finish the write before the two up products and the down bank
        // overlap, so the attention inputs and recurrent output can be reused.
        static const bool mix_env = [] {
            const char * e = getenv("LLAMA_NEMOCHONK_LM_MIX");
            return e && strcmp(e, "1") == 0;
        }();
        const auto reg = mix_env && model.n_devices() == 1 && model.devices[0].dev ?
                ggml_backend_dev_backend_reg(model.devices[0].dev) : nullptr;
        const bool early_mix = reg && ggml_backend_reg_dev_count(reg) == 1 && strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 &&
                b - a == 2 && n_pieces == 1 + 2*28 && lm_sync_mode && lm_union_ok &&
                !cparams.embeddings_nextn && !cparams.embeddings_nextn_dev && !cparams.cb_eval &&
                cparams.moe_cache_cpu_share == 0 && loras->empty() &&
                strcmp(llm_arch_name(model.arch), "nemochonk") == 0 &&
                group[a].n_outputs == 0 && group[a + 1].n_outputs == 0 &&
                group[a].ub->n_tokens == 2048 && group[a + 1].ub->n_tokens == 2048 && cw[a] == cw[a + 1];
        int mixed = 0;
        std::vector<size_t> next(group.size(), 0);
        // the pieces of the expert tensors of one layer
        auto same_layer = [&](size_t s, size_t t) {
            const char * x = order[s] ? order[s]->name : "";
            const char * y = order[t] ? order[t]->name : "";
            int ix = -1, iy = -2;
            return strstr(x, "_exps") != nullptr && strstr(y, "_exps") != nullptr && sscanf(x, "blk.%d.", &ix) == 1 && sscanf(y, "blk.%d.", &iy) == 1 && ix == iy;
        };
        for (size_t s = 1, n = 1; lm_by_member_env && s < n_pieces; ++s) {
            n = same_layer(s - 1, s) ? n + 1 : 1;
            lm_layer_pieces = std::max(lm_layer_pieces, (int) n);
        }
        const bool by_member = lm_by_member();
        // LLAMA_MOE_PROMPT_JOIN: the products of the members with one expert tensor directly after each other, then what follows each of them.
        // The down products have large outputs (8 rows of n_embd per token), so only a few members at a time
        auto join_width = [&](size_t s) -> size_t {
            if (lm_n_join == 0 || by_member || early_mix || b - a < 2 || order[s] == nullptr || strstr(order[s]->name, "_exps") == nullptr) {
                return 1;
            }
            return strstr(order[s]->name, "ffn_down_exps") != nullptr ? (size_t) lm_n_join : b - a;
        };
        for (size_t s = 0, s_end; s < n_pieces; s = s_end) {
            s_end = s + 1;
            if (const size_t width = join_width(s); width > 1) {
                for (size_t k0 = a; k0 < b; k0 += width) {
                    const size_t k1 = std::min(b, k0 + width);
                    for (int rest = 0; rest < 2; ++rest)
                    for (size_t k = k0; k < k1; ++k) {
                        const size_t j = next[k];
                        if (j >= slot[k].size() || slot[k][j] != s) {
                            continue;
                        }
                        ggml_cgraph * gf = group[k].gf;
                        const int i0 = cuts[k][j];
                        const int i1 = j + 1 < cuts[k].size() ? cuts[k][j + 1] : ggml_graph_n_nodes(gf);
                        if (rest == 0) {
                            if (ggml_graph_node(gf, i0)->op == GGML_OP_MUL_MAT_ID) {
                                ggml_build_forward_order(g, ggml_graph_node(gf, i0));
                            }
                            continue;
                        }
                        for (int i = i0; i < i1; ++i) {
                            ggml_build_forward_order(g, ggml_graph_node(gf, i));
                        }
                        next[k]++;
                    }
                }
                continue;
            }
            while (by_member && s_end < n_pieces && same_layer(s, s_end)) {
                s_end++;
            }
            for (size_t k = a; k < b; ++k)
            for (size_t s_k = s; s_k < s_end; ++s_k) {
                const size_t j = next[k];
                if (j >= slot[k].size() || slot[k][j] != s_k) {
                    continue;
                }
                ggml_cgraph * gf = group[k].gf;
                const int i0 = cuts[k][j];
                const int i1 = j + 1 < cuts[k].size() ? cuts[k][j + 1] : ggml_graph_n_nodes(gf);
                // order only: expand would mark the paths ggml_build_forward_select skipped as computed
                for (int i = i0; i < i1; ++i) {
                    ggml_build_forward_order(g, ggml_graph_node(gf, i));
                }
                if (early_mix && j + 2 < cuts[k].size()) {
                    const auto * up   = ggml_graph_node(gf, cuts[k][j + 1]);
                    const auto * down = ggml_graph_node(gf, cuts[k][j + 2]);
                    if (up->op == GGML_OP_MUL_MAT_ID && down->op == GGML_OP_MUL_MAT_ID &&
                            up->ne[0] == 4096 && up->ne[1] == 10 && up->ne[2] == 2048 &&
                            up->src[0]->type == GGML_TYPE_MXFP4 && down->ne[0] == 768) {
                        // The attention mix is emitted in the down piece by the
                        // normal DFS. Order visits only its missing ancestors and
                        // preserves the compute flags and all operand edges.
                        const int end = j + 3 < cuts[k].size() ? cuts[k][j + 3] : ggml_graph_n_nodes(gf);
                        for (int i = cuts[k][j + 2]; i < end; ++i) {
                            auto * t = ggml_graph_node(gf, i);
                            if (t->op == GGML_OP_ADD && t->ne[0] == 3 && t->ne[1] == 3072*2048 &&
                                    t->src[0]->op == GGML_OP_MUL_MAT && strstr(t->src[0]->src[0]->name, ".hc_attn_mix.weight")) {
                                ggml_build_forward_order(g, t);
                                ++mixed;
                                break;
                            }
                        }
                    }
                }
                next[k]++;
            }
        }
        if (early_mix && lm_verbose) {
            LLAMA_LOG_INFO("LLAMA_NEMOCHONK_LM_MIX: ordered %d attention writes before expert pairs\n", mixed);
        }
        size_t n_nodes_sum = 0;
        for (size_t k = a; k < b; ++k) {
            GGML_ASSERT(next[k] == slot[k].size());
            n_nodes_sum += (size_t) ggml_graph_n_nodes(group[k].gf);
        }
        if ((size_t) ggml_graph_n_nodes(g) != n_nodes_sum) {
            LLAMA_LOG_WARN("%s: merged graph has %d nodes, its graphs %zu (shared nodes run once)\n", __func__, ggml_graph_n_nodes(g), n_nodes_sum);
        }
        return g;
    };
    ggml_cgraph * gm = aligned && group.size() > 1 ? build_merged(0, group.size()) : nullptr;

    // a snapshot is copied after the last write of its member: a later member must not write its bytes before that in the
    // merged order (the pieces of one layer run member by member, so it does not when the graphs cut alike)
    if (gm != nullptr && !cut_armed.empty()) {
        std::unordered_map<const ggml_tensor *, int> index;
        for (int i = 0; i < ggml_graph_n_nodes(gm); ++i) {
            index.emplace(ggml_graph_node(gm, i), i);
        }
        bool ok = true;
        for (const auto & [ask, refs] : cut_ask) {
            const auto ia = index.find(ask);
            if (ia == index.end()) {
                ok = false;
                break;
            }
            for (const auto & [si, ri] : refs) {
                size_t member = SIZE_MAX;
                for (const auto & [sj, m] : cut_armed) {
                    if (sj == si) {
                        member = m;
                    }
                }
                GGML_ASSERT(member != SIZE_MAX);
                const auto & r = cut_snaps[si].regions[ri];
                for (size_t j = member + 1; j < group.size() && ok; ++j) {
                    ggml_cgraph * gj = group[j].gf;
                    for (int i = 0; i < ggml_graph_n_nodes(gj); ++i) {
                        const ggml_tensor * node = ggml_graph_node(gj, i);
                        if (!cut_writes(node, r.t, r.offset, r.size)) {
                            continue;
                        }
                        const auto in = index.find(node);
                        if (in == index.end() || in->second <= ia->second) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if (!ok) {
                break;
            }
        }
        if (!ok) {
            LLAMA_LOG_WARN("%s: a later ubatch of the group writes the state saved at a batch cut first, computed one after the other\n", __func__);
            gm = nullptr;
        }
    }

    // the last large ubatch seeds the MoE cache as in the ubatch-by-ubatch order; its routing exists only mid-graph, so lm_eval_cb seeds
    lm_ask.clear();
    lm_staged.clear();
    lm_seeded.clear();
    moe_cache->clear_seed_counts();
    int seed_k = -1, src_k = -1;
    static const bool lm_seed_env = getenv("LLAMA_MOE_LAYER_MAJOR_SEED") == nullptr || atoi(getenv("LLAMA_MOE_LAYER_MAJOR_SEED")) != 0;
    if (lm_seed_env && moe_cache_seed_enabled) {
        for (size_t k = 0; k < group.size(); ++k) {
            const int64_t nt = group[k].ub->n_tokens;
            if (nt > llama_moe_cache::n_small_max && n_tokens_all - group[k].n_tokens_before - nt <= llama_moe_cache::n_small_max) {
                seed_k = (int) k;
            }
        }
        src_k = seed_k;
    }
    if (src_k >= 0) {
        ggml_cgraph * gf = group[src_k].gf;
        std::unordered_map<const ggml_tensor *, int> index;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            index[ggml_graph_node(gf, i)] = i;
        }
        std::unordered_map<const ggml_tensor *, lm_seed_layer *> by_ids;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            const ggml_tensor * w = host_weight(node->src[0]);
            if (w == nullptr || moe_cache->get_experts(w) == nullptr) {
                continue;
            }
            ggml_tensor * ids = node->src[2];
            if (ggml_nelements(ids) == 0) {
                continue;
            }
            while (ids->view_src != nullptr && index.count(ids) == 0) {
                ids = ids->view_src;
            }
            if (!ggml_is_contiguous(ids) || ids->type != GGML_TYPE_I32 || index.count(ids) == 0) {
                continue;
            }
            auto bi = by_ids.find(ids);
            if (bi == by_ids.end()) {
                const int at = index[ids];
                const auto & c = cuts[src_k];
                const size_t j = (size_t) (std::upper_bound(c.begin(), c.end(), at) - c.begin()) - 1;
                const int last = (j + 1 < c.size() ? c[j + 1] : ggml_graph_n_nodes(gf)) - 1;
                lm_seed_layer L;
                L.ids     = ids;
                L.w_first = w;
                auto & ref = lm_ask[ggml_graph_node(gf, last)];
                if (!ref.ws.empty()) {
                    continue;
                }
                ref = L;
                bi = by_ids.emplace(ids, &ref).first;
            }
            if (std::find(bi->second->ws.begin(), bi->second->ws.end(), w) == bi->second->ws.end()) {
                bi->second->ws.push_back(w);
            }
        }
        lm_seed_active = !lm_ask.empty();
        if (lm_seed_active) {
            ggml_backend_sched_set_eval_callback(sched.get(), lm_eval_cb, this);
        }
    }

    // what moe_cache_record would keep for the last member, taken before the scheduler replaces the weight sources
    std::vector<std::pair<const ggml_tensor *, const ggml_tensor *>> lm_record;
    {
        ggml_cgraph * gf = group.back().gf;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            const ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            const ggml_tensor * w = host_weight(node->src[0]);
            const ggml_tensor * ids = node->src[2];
            if (w != nullptr && moe_cache->get_experts(w) != nullptr && (ids->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_nelements(ids) > 0 &&
                    std::none_of(lm_record.begin(), lm_record.end(), [&](const auto & r) { return r.second == ids; })) {
                lm_record.emplace_back(w, ids);
            }
        }
    }

    // right after the graph that computed them: a later graph of the group reuses their memory
    size_t n_extracted = 0;
    auto extract_upto = [&](size_t n) {
        for (; n_extracted < n; ++n_extracted) {
            const auto & g = group[n_extracted];
            const llama_ubatch & ubatch = *g.ub;
            auto * res = g.res;
            n_outputs = g.n_outputs;

            auto * t_logits  = res->get_logits();

            if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
                ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
                GGML_ASSERT(backend_res != nullptr);
                GGML_ASSERT(n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits.data + n_outputs_prev*n_vocab, 0, n_outputs*n_vocab*sizeof(float));
            }

            // the h_nextn rows on the host, as decode() extracts them (masked: the output rows, else every row)
            auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;
            if (t_h_nextn != nullptr && !write_h_nextn) {
                const bool    masked = cparams.embeddings_nextn_masked;
                const int64_t n_rows = masked ? n_outputs      : (int64_t) ubatch.n_tokens;
                const int64_t offset = masked ? n_outputs_prev : n_tokens_prev;
                // the rows are n_embd_nextn wide, decode() and get_embeddings_nextn_ith() use the same width (4 times n_embd_out on Qwen4)
                const int64_t n_embd_row = model.hparams.n_embd_nextn();
                if (n_embd_row != (int64_t) model.hparams.n_embd_out()) {
                    if (embd_nextn.data && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                        ggml_backend_t backend_row = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                        GGML_ASSERT(backend_row != nullptr);
                        GGML_ASSERT((offset + n_rows)*n_embd_row <= (int64_t) embd_nextn.size);
                        ggml_backend_tensor_get_async(backend_row, t_h_nextn, embd_nextn.data + offset*n_embd_row, 0, n_rows*n_embd_row*sizeof(float));
                        if (!masked) {
                            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
                            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
                            embd_batch_idxs.insert(embd_batch_idxs.end(), ubatch.data->batch_idxs.begin(), ubatch.data->batch_idxs.end());
                        }
                    }
                } else
                if (embd_nextn.data && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                    ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                    GGML_ASSERT(backend_h != nullptr);
                    const uint32_t n_embd = model.hparams.n_embd_out();
                    GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                    ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data + offset*n_embd, 0, n_rows*n_embd*sizeof(float));
                    if (!masked) {
                        GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
                        GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
                        const auto & batch_idxs = ubatch.data->batch_idxs;
                        embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
                    }
                }
            }

            n_outputs_prev += n_outputs;
            n_tokens_prev  += ubatch.n_tokens;
        }
    };

    ggml_status status = GGML_STATUS_SUCCESS;
    const int64_t t1_us = ggml_time_us();
    int64_t n_tokens_max = 0;
    for (const auto & g : group) {
        n_tokens_max = std::max<int64_t>(n_tokens_max, g.ub->n_tokens);
    }

    // the backends that the graph build chose (ggml_backend_sched_set_tensor_backend). A reset of the scheduler forgets them, and every graph of
    // the group after the first one runs after a reset: a MoE cache lookup then ran on the CPU, where nothing loads the missing experts
    std::unordered_map<const ggml_tensor *, ggml_backend_t> lm_pins;
    for (const auto & m : group) {
        for (int i = 0; i < ggml_graph_n_nodes(m.gf); ++i) {
            ggml_tensor * node = ggml_graph_node(m.gf, i);
            if (ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), node)) {
                lm_pins.emplace(node, backend);
            }
        }
    }

    auto run = [&](ggml_cgraph * g) {
        prefetch_n_tokens = n_tokens_max;
        lm_staged.clear();
        for (int i = 0; i < ggml_graph_n_nodes(g) && !lm_pins.empty(); ++i) {
            const auto it = lm_pins.find(ggml_graph_node(g, i));
            if (it != lm_pins.end()) {
                ggml_backend_sched_set_tensor_backend(sched.get(), ggml_graph_node(g, i), it->second);
            }
        }
        if (const llama_moe_prompt_cpu * pc = moe_cache->prompt_cpu()) {
            pc->pin(sched.get(), g);
        }
        ggml_backend_sched_set_reuse_weight_copies(sched.get(), true);
        const bool ok = ggml_backend_sched_alloc_graph(sched.get(), g);
        ggml_backend_sched_set_reuse_weight_copies(sched.get(), false);
        if (!ok) {
            if (ggml_backend_sched_get_alloc_over(sched.get()) == 0) {
                LLAMA_LOG_ERROR("%s: failed to allocate the graph of %zu ubatches\n", __func__, group.size());
            }
            return GGML_STATUS_ALLOC_FAILED;
        }
        moe_cache->prepare(n_tokens_max);
        return graph_compute(g, true);
    };

    size_t buf_before = 0, buf_after = 0;
    for (auto & b : backend_ptrs) {
        if (llama_lm_buf_is_host(b)) {
            continue;
        }
        buf_before += ggml_backend_sched_get_buffer_size(sched.get(), b);
    }
    // a merged graph that would grow the compute buffers by more than LLAMA_MOE_LAYER_MAJOR_GROW_MIB is split in halves
    // 0: no more than 512 MiB (what a group of 4 ubatches needs at 32K tokens), and as always only free memory; negative: never grow
    static const size_t lm_grow_max = [] {
        static const size_t lm_grow_max = (size_t) (getenv("LLAMA_MOE_LAYER_MAJOR_GROW_MIB") ? std::max(0, atoi(getenv("LLAMA_MOE_LAYER_MAJOR_GROW_MIB"))) : 1024) << 20;
        const char * env = getenv("LLAMA_MOE_LAYER_MAJOR_GROW_MIB");
        return env && atoi(env) == 0 ? (size_t) 512 << 20 : lm_grow_max;
    }();
    // the alloc limit of the group's graphs: raised to the measured growth of a range a prompt loan covers; the staging slots are
    // counted while prompt loans can cover them (LLAMA_MOE_PROMPT_LEND_SIZE_FROM_GROWTH)
    size_t lm_grow_lim     = lm_grow_max;
    bool   lm_staging_acct = lm_lend_from_growth && lm_prompt_lend && moe_cache && moe_cache->prompt_lendable();
    // whole expert copies of this group (the auto off rule below)
    const int64_t lm_whole0 = lm_n_whole;
    int n_sub = 0;
    size_t n_done = 0; // a fallback must not compute these again (recurrent states would advance twice)
    bool first_run = true;
    bool retry_ok  = false;
    std::function<ggml_status(size_t, size_t)> run_range = [&](size_t a, size_t b) -> ggml_status {
        if (!first_run) {
            ggml_backend_sched_reset(sched.get());
            ggml_backend_sched_use_full_hash(sched.get());
        }
        first_run = false;
        if (b - a == 1) {
            const ggml_status st = run(group[a].gf);
            if (st == GGML_STATUS_SUCCESS) {
                n_sub++;
                n_done = b;
                extract_upto(n_done);
            }
            // its sources now point at scheduler copies: never retried
            retry_ok = false;
            return st;
        }
        if (b - a >= lm_refused_min) {
            // the growth only rises with the context
            const size_t mid = a + (b - a)/2;
            const ggml_status st = run_range(a, mid);
            return st != GGML_STATUS_SUCCESS ? st : run_range(mid, b);
        }
        ggml_cgraph * g = (a == 0 && b == group.size()) ? gm : build_merged(a, b);
        // the scheduler replaces node sources with its copies: undone if the graph is refused
        std::vector<std::pair<ggml_tensor *, std::array<ggml_tensor *, GGML_MAX_SRC>>> srcs;
        srcs.reserve(ggml_graph_n_nodes(g));
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
            ggml_tensor * node = ggml_graph_node(g, i);
            std::array<ggml_tensor *, GGML_MAX_SRC> arr;
            std::copy(node->src, node->src + GGML_MAX_SRC, arr.begin());
            srcs.emplace_back(node, arr);
        }
        lm_union_ids.clear();
        lm_union_readers.clear();
        if (lm_sync_mode && lm_union_ok) {
            // merged order: piece s of every member runs before piece s+1 of any, so the ids of each member are computed before the
            // split that copies the expert tensor starts; checked here, a tensor read with ids computed later is copied whole
            std::unordered_map<const ggml_tensor *, int> index;
            for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
                index.emplace(ggml_graph_node(g, i), i);
            }
            std::unordered_map<const ggml_tensor *, int> first;
            for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
                const ggml_tensor * node = ggml_graph_node(g, i);
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (node->src[j] != nullptr) {
                        const ggml_tensor * hw = host_weight(node->src[j]);
                        if (hw != nullptr) {
                            first.emplace(hw, i);
                        }
                    }
                }
            }
            std::unordered_set<const ggml_tensor *> bad;
            for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
                const ggml_tensor * node = ggml_graph_node(g, i);
                if (node->op != GGML_OP_MUL_MAT_ID) {
                    continue;
                }
                const ggml_tensor * w = host_weight(node->src[0]);
                if (w == nullptr || bad.count(w)) {
                    continue;
                }
                const ggml_tensor * ids = node->src[2];
                // the ids and the tensor they view must exist before the first use of w
                bool ready = true;
                for (const ggml_tensor * t = ids; t != nullptr; t = t->view_src) {
                    auto it = index.find(t);
                    if (it != index.end() && it->second >= first[w]) {
                        ready = false;
                    }
                }
                // another host tensor read by the same node (e.g. gate and up read together) is fine; other sources are not looked at
                auto & v = lm_union_ids[w];
                if (!ready) {
                    bad.insert(w);
                    v.clear();
                    continue;
                }
                if (std::find(v.begin(), v.end(), ids) == v.end()) {
                    v.push_back(ids);
                }
                lm_union_readers[w].emplace_back(ids, node); // the scheduler replaces the sources of the node later
            }
        }
        // KV lend: the usual graphs of a lent context hold smaller compute buffers than those of an unlent one, so the same group
        // grows them by more. The limit counts from the size at the logical context, as without lending; the headroom below still
        // keeps the group inside the free memory (LLAMA_KV_LEND_GROUP_GROW=0: count from the current size)
        static const bool lend_group_grow = getenv("LLAMA_KV_LEND_GROUP_GROW") == nullptr || atoi(getenv("LLAMA_KV_LEND_GROUP_GROW")) != 0;
        const size_t lend_c_now = kv_lend.active && lend_group_grow ? kv_lend_dev_compute() : 0;
        const size_t lend_grow  = kv_lend.active && lend_group_grow && kv_lend.compute_log > lend_c_now ? kv_lend.compute_log - lend_c_now : 0;
        lm_chain_places(lm_sync_mode && lm_union_ok);
        chain_info.n_tokens = 0;
        for (size_t k = a; k < b; ++k) {
            chain_info.n_tokens += group[k].ub->n_tokens;
        }
        lm_merged_active = true;
        ggml_backend_sched_set_alloc_limit(sched.get(), true, lm_grow_max);
        if (lm_grow_lim != lm_grow_max) {
            // LLAMA_MOE_PROMPT_LEND_SIZE_FROM_GROWTH: a range a prompt loan covers runs with the limit raised to its growth
            ggml_backend_sched_set_alloc_limit(sched.get(), true, lm_grow_lim);
        }
        ggml_backend_sched_set_alloc_limit_staging(sched.get(), lm_staging_acct);
        if (lm_guarded) {
            ggml_backend_sched_set_alloc_headroom(sched.get(), lm_pool_reserve);
            if (lm_grow_floor > lm_pool_reserve) {
                ggml_backend_sched_set_alloc_headroom(sched.get(), lm_grow_floor);
            }
            // adaptive floor: what stays free after the group's planned growth, between lm_pool_reserve and lm_grow_floor
            if (lm_floor_adaptive && lm_grow_floor > lm_pool_reserve) {
                ggml_backend_sched_set_alloc_headroom(sched.get(), lm_grow_headroom);
            }
            if (lm_one_pass_floor > 0) {
                ggml_backend_sched_set_alloc_headroom(sched.get(), std::max(lm_one_pass_floor, lm_floor_adaptive && lm_grow_floor > lm_pool_reserve ? lm_grow_headroom : std::max(lm_pool_reserve, lm_grow_floor)));
            }
        }
        if (lend_grow > 0) {
            ggml_backend_sched_raise_alloc_limit(sched.get(), lm_grow_max + lend_grow);
        }
        const bool by_member = lm_by_member();
        if (by_member) {
            static std::atomic<bool> logged { false };
            if (lm_verbose || !logged.exchange(true)) {
                LLAMA_LOG_INFO("decode_layer_major: a group of %zu ubatches runs each layer member by member, %d staging slots (LLAMA_MOE_PROMPT_BY_MEMBER=1)\n", b - a, lm_pipe_slots);
            }
        }
        ggml_backend_sched_set_prefetch_hold(sched.get(), by_member);
        lm_join_set(lm_n_join > 0 ? b - a : 0);
        ggml_status st = run(g);
        lm_join_set(0);
        ggml_backend_sched_set_prefetch_hold(sched.get(), false);
        ggml_backend_sched_set_alloc_headroom(sched.get(), SIZE_MAX);
        ggml_backend_sched_set_alloc_limit(sched.get(), false, 0);
        ggml_backend_sched_set_alloc_limit_staging(sched.get(), false);
        lm_merged_active = false;
        if (chain_info.places != nullptr) {
            chain_info.places     = nullptr;
            chain_info.n_host_max = chain_info.n_host_now;
        }
        if (lend_grow > 0 && st == GGML_STATUS_SUCCESS) {
            const size_t c_group = kv_lend_dev_compute();
            static std::atomic<bool> logged { false };
            if (c_group > lend_c_now + lm_grow_max && !logged.exchange(true)) {
                LLAMA_LOG_INFO("decode_layer_major: KV lend: a group of %zu ubatches grew the compute buffers %.2f -> %.2f MiB, above the %.0f MiB limit "
                    "without the lent share (LLAMA_KV_LEND_GROUP_GROW=0 disables)\n", b - a, lend_c_now/1048576.0, c_group/1048576.0, lm_grow_max/1048576.0);
            }
        }
        if (st != GGML_STATUS_ALLOC_FAILED) {
            n_sub++;
            if (st == GGML_STATUS_SUCCESS) {
                n_done = b;
                extract_upto(n_done);
            }
            return st;
        }
        // from here on lm_grow_max is the limit this graph had, with the lent share
        const size_t lm_grow_unlent = lm_grow_max;
        const size_t lm_grow_max    = lm_grow_unlent + lend_grow;
        GGML_UNUSED(lm_grow_max);
        const size_t over = ggml_backend_sched_get_alloc_over(sched.get());
        const size_t pending = lm_staging_acct ? ggml_backend_sched_get_alloc_pending(sched.get()) : 0;
        for (auto & [node, arr] : srcs) {
            std::copy(arr.begin(), arr.end(), node->src);
        }
        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_use_full_hash(sched.get());
        const size_t mid = a + (b - a)/2;
        if (over == 0) {
            retry_ok = true;
            return GGML_STATUS_ALLOC_FAILED;
        }
        // an idle peer context (e.g. an MTP draft context that caught up between batches) may still hold its compute buffers
        // when the pre-group guard did not trigger lm_lend_idle(); reclaim once before splitting or updating lm_learned_pm
        if (lm_lend_retry && lm_lend && !lm_lent_group) {
            lm_lent_group = true;
            const size_t lent = lm_lend_idle();
            if (lent > 0) {
                lm_n_lent++;
                lm_lent_bytes += lent;
                static std::atomic<bool> logged { false };
                if (!logged.exchange(true) || lm_verbose) {
                    LLAMA_LOG_INFO("%s: reclaimed %.2f MiB of idle context buffers on alloc retry for ubatches [%zu, %zu) (LLAMA_MOE_LAYER_MAJOR_LEND_RETRY=1)\n",
                        __func__, lent/1048576.0, a, b);
                }
                return run_range(a, b);
            }
        }
        // LLAMA_MOE_PROMPT_LEND_SIZE_FROM_GROWTH: the growth of the first range of a group (the buffers still at their size before
        // it) is kept for the up-front ask of later groups; the second ask covers the measured growth and the staging slots still to
        // allocate, above the merged graph cap too, and a covered range runs with the alloc limit raised to its growth
        // LLAMA_MOE_PROMPT_LEND_NET_GROWTH=1: without the buffers of a usual graph, when these were lent or freed before the group: the ask counts
        // them on its own, and a loan that counts them twice evicts experts that the prompt then uploads
        static const char * lm_net_growth = llama_one_pass_env("LLAMA_MOE_PROMPT_LEND_NET_GROWTH", "1");
        const size_t buf_usual = lm_net_growth != nullptr && atoi(lm_net_growth) != 0 ? (lm_buf_seen > 0 ? lm_buf_seen : lm_buf_normal) : 0;
        const size_t over_net  = over - std::min(over, buf_usual > buf_before ? buf_usual - buf_before : 0);
        if (lm_lend_from_growth && over > 0 && n_sub == 0 && a == 0 && b - a >= 2) {
            const size_t over = over_net;
            const llama_ubatch & ub_last = *group[b - 1].ub;
            lm_growth_learned.add(!lm_sync_mode, (int64_t) ub_last.pos[ub_last.n_tokens - 1] + 1, llama_lm_member_growth(over, b - a));
        }
        const bool lm_prompt_lend = lm_lend_topup;
        if (lm_lend_from_growth && lm_prompt_lend && !lm_topup_done && moe_cache && moe_cache->prompt_lendable()) {
            lm_topup_done = true;
            lm_topup_done = ++lm_topup_n >= lm_topup_max;
            size_t fm = SIZE_MAX;
            for (auto & bk : backend_ptrs) {
                ggml_backend_dev_t dev = ggml_backend_get_device(bk);
                if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    size_t fr = 0, tot = 0;
                    ggml_backend_dev_memory(dev, &fr, &tot);
                    fm = std::min(fm, fr);
                }
            }
            // the headroom the alloc limit of the retry keeps free (as set in run_range above)
            size_t headroom = (size_t) 512 << 20;
            if (lm_guarded) {
                headroom = lm_grow_floor > lm_pool_reserve ? (lm_floor_adaptive ? lm_grow_headroom : lm_grow_floor) : lm_pool_reserve;
            }
            headroom = std::max(headroom, lm_one_pass_floor);
            // the growth is measured here: beside the one-pass floor a smaller margin (rounding, the graph capture of CUDA) is enough
            const size_t lm_prompt_lend_margin = lm_one_pass_floor > 0 ? std::min(this->lm_prompt_lend_margin, (size_t) 64 << 20) : this->lm_prompt_lend_margin;
            const size_t ask  = fm != SIZE_MAX ? llama_lm_topup_ask(over, pending, headroom, fm, lm_prompt_lend_margin) : SIZE_MAX;
            size_t       lent = 0;
            if (ask != SIZE_MAX && ask > 0) {
                for (auto & bk : backend_ptrs) {
                    ggml_backend_dev_t dev = ggml_backend_get_device(bk);
                    if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                        lent += moe_cache->prompt_lend(bk, ask, lm_prompt_lend_frac);
                    }
                }
                if (lent > 0) {
                    lm_n_prompt_lend++;
                    lm_prompt_lent_bytes += lent;
                }
            }
            if (ask != SIZE_MAX && (ask == 0 || lent >= ask - lm_prompt_lend_margin)) {
                lm_grow_lim = llama_lm_topup_limit(over, lm_grow_max, true);
                if (lm_verbose) {
                    LLAMA_LOG_INFO("decode_layer_major: the graph of ubatches [%zu, %zu) would grow the compute buffers by %.2f MiB plus %.2f MiB "
                        "of staging slots (%.2f MiB free): MoE cache lent %.2f MiB more (asked %.2f), alloc limit %.2f MiB, not split "
                        "(LLAMA_MOE_PROMPT_LEND_SIZE_FROM_GROWTH)\n", a, b, over/1048576.0, pending/1048576.0, fm/1048576.0, lent/1048576.0,
                        ask/1048576.0, lm_grow_lim/1048576.0);
                }
                return run_range(a, b);
            }
            if (lm_verbose && lm_pipe && lm_one_pass_floor > 0) {
                LLAMA_LOG_INFO("decode_layer_major: the graph of ubatches [%zu, %zu) would grow the compute buffers by %.2f MiB plus %.2f MiB "
                    "of staging slots (%.2f MiB free): MoE cache lent %.2f of %.2f MiB asked, the loan share is spent "
                    "(LLAMA_MOE_PROMPT_LEND_FRAC)\n", a, b, over/1048576.0, pending/1048576.0, fm == SIZE_MAX ? -1.0 : fm/1048576.0,
                    lent/1048576.0, ask == SIZE_MAX ? -1.0 : ask/1048576.0);
            } else
            if (lm_verbose) {
                LLAMA_LOG_INFO("decode_layer_major: the graph of ubatches [%zu, %zu) would grow the compute buffers by %.2f MiB plus %.2f MiB "
                    "of staging slots (%.2f MiB free): MoE cache lent %.2f of %.2f MiB asked, the loan share is spent "
                    "(LLAMA_MOE_PROMPT_LEND_FRAC)%s\n", a, b, over/1048576.0, pending/1048576.0, fm == SIZE_MAX ? -1.0 : fm/1048576.0,
                    lent/1048576.0, ask == SIZE_MAX ? -1.0 : ask/1048576.0, pending > 0 ? ", retried without counting the staging slots" : "");
            }
            if (pending > 0 && lm_pipe && lm_one_pass_floor > 0 && fm != SIZE_MAX) {
                // a one-pass prompt keeps counting them: with the loan share spent the upload pipeline runs with fewer slots. Without the count
                // the graph and its slots together went below the floor (12 GB, 16K tokens: cudaMalloc failed and the prompt lost the pipeline;
                // Inkling-2 on 16 GB, 2.7 GiB of slots: the pool of a product found no memory and aborted). One slot and still not covered: split
                const int d = llama_lm_pipe_depth_fit(lm_pipe_slots, over, pending, headroom, fm + lent);
                // by member, slots for one layer only do not overlap: two groups that upload the experts twice beside the products are faster
                if (d < lm_pipe_slots && (!by_member || d > lm_layer_pieces)) {
                    if (lm_verbose) {
                        LLAMA_LOG_INFO("decode_layer_major: prompt pipeline: %d of %d staging slots fit beside the graph of ubatches [%zu, %zu)\n", d, lm_pipe_slots, a, b);
                    }
                    lm_pipe_slots = ggml_backend_sched_set_prefetch_depth(sched.get(), d);
                    lm_grow_lim   = llama_lm_topup_limit(over, lm_grow_max, true);
                    return run_range(a, b);
                }
            } else
            if (pending > 0) {
                // not covered: as before this switch, the scheduler alone decides about the staging slots
                lm_staging_acct = false;
                return run_range(a, b);
            }
        }
        // the scheduler measured the real growth of this graph: with prompt loans on, borrow what is missing once per group and
        // compute the range in one graph (the guard's estimate is low before the first group has grown the compute buffers,
        // and splitting copies the routed union once per piece); the growth is learned as on a split
        if (lm_prompt_lend && !lm_topup_done && over <= lm_grow_max && moe_cache && moe_cache->prompt_lendable()) {
            lm_topup_done = true;
            lm_topup_done = ++lm_topup_n >= lm_topup_max;
            size_t fm = SIZE_MAX;
            for (auto & bk : backend_ptrs) {
                ggml_backend_dev_t dev = ggml_backend_get_device(bk);
                if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    size_t fr = 0, tot = 0;
                    ggml_backend_dev_memory(dev, &fr, &tot);
                    fm = std::min(fm, fr);
                }
            }
            const size_t headroom = lm_guarded ? std::max(lm_pool_reserve, lm_grow_floor) : (size_t) 512 << 20;
            if (fm != SIZE_MAX && over + headroom > fm) {
                const size_t ask = over + headroom - fm + lm_prompt_lend_margin;
                size_t lent = 0;
                for (auto & bk : backend_ptrs) {
                    ggml_backend_dev_t dev = ggml_backend_get_device(bk);
                    if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                        lent += moe_cache->prompt_lend(bk, ask, lm_prompt_lend_frac);
                    }
                }
                if (lent > 0) {
                    lm_n_prompt_lend++;
                    lm_prompt_lent_bytes += lent;
                }
                if (lent >= ask - lm_prompt_lend_margin) {
                    if (lm_guarded && b - a >= 2 && lm_buf_seen > 0 && buf_before >= lm_buf_seen && lm_lend) {
                        const llama_ubatch & ub_last = *group[b - 1].ub;
                        const int64_t pos_end = (int64_t) ub_last.pos[ub_last.n_tokens - 1] + 1;
                        if (lm_learned_pm == 0 || pos_end < lm_learned_pos) {
                            lm_learned_pos = pos_end;
                        }
                        lm_learned_pm = std::max(lm_learned_pm, over/(b - a - 1));
                        lm_learned_steps.add(pos_end, over/(b - a - 1));
                    }
                    if (lm_verbose) {
                        LLAMA_LOG_INFO("decode_layer_major: the graph of ubatches [%zu, %zu) would grow the compute buffers by %.2f MiB (%.2f MiB free): "
                            "MoE cache lent %.2f MiB more (asked %.2f), not split (LLAMA_MOE_PROMPT_LEND)\n",
                            a, b, over/1048576.0, fm/1048576.0, lent/1048576.0, ask/1048576.0);
                    }
                    return run_range(a, b);
                }
            }
        }
        lm_n_split++;
        if (lm_guarded && b - a >= 2 && lm_buf_seen > 0 && buf_before >= lm_buf_seen) {
            if (!lm_lend) {
                // LLAMA_MOE_LAYER_MAJOR_LEND=0: the growth learning of #651
                lm_per_member = std::max(lm_per_member, over/(b - a - 1));
            } else {
                const llama_ubatch & ub_last = *group[b - 1].ub;
                const int64_t pos_end = (int64_t) ub_last.pos[ub_last.n_tokens - 1] + 1;
                if (lm_learned_pm == 0 || pos_end < lm_learned_pos) {
                    lm_learned_pos = pos_end;
                }
                lm_learned_pm = std::max(lm_learned_pm, over/(b - a - 1));
                lm_learned_steps.add(pos_end, over/(b - a - 1));
            }
        }
        lm_refused_min = std::min(lm_refused_min, b - a);
        lm_refused_pos = std::max(lm_refused_pos, lm_batch_end);
        if (lm_verbose) {
            size_t free_min = SIZE_MAX;
            for (auto & bk : backend_ptrs) {
                ggml_backend_dev_t dev = ggml_backend_get_device(bk);
                if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    size_t fr = 0, tot = 0;
                    ggml_backend_dev_memory(dev, &fr, &tot);
                    free_min = std::min(free_min, fr);
                }
            }
            LLAMA_LOG_INFO("decode_layer_major: the graph of ubatches [%zu, %zu) would grow the compute buffers by %.2f MiB (%.2f MiB free): split at %zu\n",
                a, b, over/1048576.0, free_min == SIZE_MAX ? -1.0 : free_min/1048576.0, mid);
        }
        st = run_range(a, mid);
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
        return run_range(mid, b);
    };

    if (!cut_ask.empty()) {
        ggml_backend_sched_set_eval_callback(sched.get(), cut_eval_cb, this);
    }

    if (rows_ahead) {
        rows_ahead->next(*group.back().ub, group.size());
    }

    if (gm != nullptr) {
        status = run_range(0, group.size());
        lm_n_graphs += n_sub;
        lm_n_ubatches += (int64_t) group.size();
        if (status == GGML_STATUS_ALLOC_FAILED && retry_ok) {
            LLAMA_LOG_WARN("%s: the graph of %zu ubatches did not allocate, ubatches %zu.. computed one after the other\n", __func__,
                group.size(), n_done);
            lm_n_fallback++;
            lm_seed_active = false;
            moe_cache_seed_prev = false;
            ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
            if (!cut_ask.empty()) {
                ggml_backend_sched_set_eval_callback(sched.get(), cut_eval_cb, this);
            }
            gm = nullptr;
            for (size_t k = n_done; k < group.size(); ++k) {
                ggml_backend_sched_reset(sched.get());
                ggml_backend_sched_use_full_hash(sched.get());
                status = run(group[k].gf);
                if (status != GGML_STATUS_SUCCESS) {
                    break;
                }
                extract_upto(k + 1);
            }
        }
    } else {
        if (group.size() > 1) {
            lm_n_fallback++;
            LLAMA_LOG_WARN("%s: the graphs of %zu ubatches do not cut alike, computed one after the other\n", __func__, group.size());
        }
        for (size_t k = 0; k < group.size(); ++k) {
            if (k > 0) {
                ggml_backend_sched_reset(sched.get());
                ggml_backend_sched_use_full_hash(sched.get());
            }
            status = run(group[k].gf);
            if (status != GGML_STATUS_SUCCESS) {
                break;
            }
            extract_upto(k + 1);
        }
    }
    for (auto & b : backend_ptrs) {
        if (llama_lm_buf_is_host(b)) {
            continue;
        }
        buf_after += ggml_backend_sched_get_buffer_size(sched.get(), b);
    }
    lm_arena_old.clear();
    if (rows_ahead) {
        rows_ahead->queued();
    }
    // A whole copy also follows a transient fallback (the scheduler dropped its prefetch for lack of device memory): the prefetch is
    // re-armed and layer-major turns off only after LLAMA_MOE_LAYER_MAJOR_AUTO_OFF_TRIPS (default 2) such groups in a row, at once
    // where there is nothing to re-arm (llama-lm-auto-off.h; 0 = never off). With LLAMA_MOE_LAYER_MAJOR_AUTO_OFF_TRIPS=1 the rule
    // below decides exactly as before (cumulative, no re-arm); otherwise it is skipped for this group (lm_auto restored after it).
    // LLAMA_MOE_LAYER_MAJOR_PREFETCH_REARM=0 keeps the scheduler state (every trip then turns it off at once)
    const bool lm_auto_rule = lm_auto;
    if (lm_auto) {
        static const int32_t lm_off_trips = llama_lm_auto_off_trips_max(getenv("LLAMA_MOE_LAYER_MAJOR_AUTO_OFF_TRIPS"));
        static const bool    lm_rearm_env = getenv("LLAMA_MOE_LAYER_MAJOR_PREFETCH_REARM") == nullptr ||
            atoi(getenv("LLAMA_MOE_LAYER_MAJOR_PREFETCH_REARM")) != 0;
        lm_off_state.trips_max = lm_off_trips;
        if (lm_off_trips != 1) {
            const int64_t n_whole_group = lm_n_whole - lm_whole0;
            int n_rearm = 0;
            if (n_whole_group > 0 && llama_lm_auto_off_rearm(lm_off_state, lm_rearm_env)) {
                n_rearm = ggml_backend_sched_prefetch_rearm(sched.get());
            }
            const llama_lm_auto_off_verdict verdict = [&] {
                const llama_lm_auto_off_verdict verdict = llama_lm_auto_off_update(lm_off_state, n_whole_group, lm_n_whole, n_rearm > 0);
                // KV lend: the free memory changes with each growth. Where groups without staging slots are possible, only the slots go
                if (verdict == LLAMA_LM_AUTO_OFF_OFF && kv_lend.active && llama_kv_lend_group_staging() && lm_sync_ok && lm_union_ok && !kv_lend.lm_no_staging) {
                    kv_lend.lm_no_staging = true;
                    lm_off_state = {};
                    LLAMA_LOG_INFO("%s: KV lend: no more staging slots, layer-major prompts copy the routed experts\n", __func__);
                    return LLAMA_LM_AUTO_OFF_TRIP;
                }
                return verdict;
            }();
            if (n_whole_group > 0) {
                LLAMA_LOG_INFO("%s: MoE cache: %" PRId64 " expert copies of a group of %zu not prefetched, uploaded whole; tripped group %d "
                    "in a row (%" PRId64 " so far), off at %d (LLAMA_MOE_LAYER_MAJOR_AUTO_OFF_TRIPS)%s\n", __func__, n_whole_group,
                    group.size(), lm_off_state.streak, lm_off_state.n_trips, lm_off_state.trips_max,
                    n_rearm > 0 ? "; scheduler prefetch re-armed" : "; no prefetch to re-arm");
            }
            if (verdict == LLAMA_LM_AUTO_OFF_OFF && lm_enabled) {
                lm_enabled = false;
                LLAMA_LOG_INFO("%s: MoE cache: expert copies were not prefetched, layer-major prompts off\n", __func__);
            }
            lm_auto = false;
        }
    }
    // no scheduler prefetch (e.g. a backend it does not support): whole copies cost more than the cache-aware usual path
    if (lm_auto && lm_n_whole > 0) {
        lm_enabled = false;
        LLAMA_LOG_INFO("%s: MoE cache: expert copies were not prefetched, layer-major prompts off\n", __func__);
    }
    lm_auto = lm_auto_rule;
    if (lm_verbose) {
        LLAMA_LOG_INFO("%s: compute buffers %.2f -> %.2f MiB\n", __func__, buf_before/1048576.0, buf_after/1048576.0);
        LLAMA_LOG_INFO("%s: %" PRId64 " routed-union copies so far\n", __func__, lm_n_union);
        if (lm_n_union_kept > 0) {
            LLAMA_LOG_INFO("%s: %" PRId64 " of them without reading the routing again (LLAMA_MOE_PROMPT_IDS_ONCE)\n", __func__, lm_n_union_kept);
        }
        experts_at::log(*this);
        LLAMA_LOG_INFO("%s: %" PRId64 " lends so far\n", __func__, lm_n_lent);
        LLAMA_LOG_INFO("%s: %zu ubatches (%" PRId64 " tokens each at most), %zu pieces, %d nodes, %d splits: build %.2f ms (graphs %.2f, inputs %.2f), "
            "compute (queued) %.2f ms%s, %d graphs\n",
            __func__, group.size(), n_tokens_max, cut_w.size(), gm ? ggml_graph_n_nodes(gm) : -1, ggml_backend_sched_get_n_splits(sched.get()),
            (t1_us - t0_us)/1000.0, t_build_us/1000.0, t_set_us/1000.0, (ggml_time_us() - t1_us)/1000.0, gm ? "" : " (one by one)", n_sub);
    }

    const bool seeded = lm_seed_active && !lm_seeded.empty();
    if (seeded) {
        lm_n_seeded++;
    }
    if (lm_verbose && src_k >= 0) {
        size_t n_ws = 0;
        for (const auto & a : lm_ask) {
            n_ws += a.second.ws.size();
        }
        std::string miss;
        for (const auto & a : lm_ask) {
            for (const ggml_tensor * w : a.second.ws) {
                if (lm_seeded.count(w) == 0 && miss.size() < 200) {
                    miss += std::string(" ") + w->name + (lm_staged.count(w) ? "(staged)" : "(not staged)") + (a.second.done ? "" : "(no routing)");
                }
            }
        }
        LLAMA_LOG_INFO("%s: seed from the routing of ubatch %d of the group (seeding ubatch %d): %zu layers, %zu of %zu expert tensors seeded%s%s\n",
            __func__, src_k, seed_k, lm_ask.size(), lm_seeded.size(), n_ws, miss.empty() ? "" : "; not:", miss.c_str());
    }
    if (seeded && status == GGML_STATUS_SUCCESS && moe_cache->seed_check()) {
        ggml_backend_sched_synchronize(sched.get());
        moe_cache->seed_verify();
    }
    lm_seed_active      = false;
    moe_cache_seed_prev = false;
    lm_ask.clear();
    lm_staged.clear();
    lm_seeded.clear();
    ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

    for (const auto & [si, member] : cut_armed) {
        auto & cs = cut_snaps[si];
        cs.ok = status == GGML_STATUS_SUCCESS && cut_filled(cs);
        if (!cs.ok && status == GGML_STATUS_SUCCESS) {
            LLAMA_LOG_WARN("%s: the state at batch cut %d (ubatch %zu of the group) was not copied\n", __func__, cs.idx, member);
        } else if (cs.ok) {
            LLAMA_LOG_DEBUG("%s: the state at batch cut %d (ubatch %zu of the group) was copied from the graph\n", __func__, cs.idx, member);
        }
    }
    cut_ask.clear();

    // the state moe_cache_seed_end leaves after the last member
    moe_cache_ids.clear();
    {
        const auto & last = group.back();
        if (status == GGML_STATUS_SUCCESS && last.n_outputs == 0 && last.ub->n_seqs_unq == 1 && prefetch_experts && prefetch_min_batch != INT64_MAX) {
            moe_cache_ids = lm_record;
            llama_pos pos_max = last.ub->pos[0];
            for (uint32_t i = 1; i < last.ub->n_tokens; ++i) {
                pos_max = std::max(pos_max, last.ub->pos[i]);
            }
            moe_cache_seq      = last.ub->seq_id_unq[0];
            moe_cache_pos_next = pos_max + 1;
        } else {
            moe_cache_seq      = -1;
            moe_cache_pos_next = -1;
            moe_cache_ids.clear();
            moe_cache->clear_seed_counts();
        }
    }

    if (status != GGML_STATUS_SUCCESS) {
        lm_rollback(nullptr);
        switch (status) {
            case GGML_STATUS_ABORTED:      ret =  2; break;
            case GGML_STATUS_ALLOC_FAILED: ret = -2; break;
            default:                       ret = -3; break;
        }
        return -1;
    }
    hot_scope.done();

    extract_upto(group.size());

    if (cut_after >= 0) {
        // the group ended at the cut: the memory holds the state at the cut
        ggml_backend_sched_synchronize(sched.get());
        cut_take(cut_snaps[cut_after]);
    }

    gf_res_prev_active = nullptr;

    // free the group's host memory (input arena, graph results) unless the recorded routing still lives in those results
    if (moe_cache_ids.empty()) {
        ggml_backend_sched_synchronize(sched.get());
        ggml_backend_sched_reset(sched.get());
        // the device memory the group grew goes back (the next graphs allocate what they need), so a group borrows free memory
        // only while it runs and decode keeps the headroom it had before the prompt
        // LLAMA_MOE_PROMPT_KEEP=1: the next group of the prompt needs the same buffers. They are kept while a prompt loan is out, as the loan
        // goes back before the first small ubatch and the buffers with it (lm_kept_drop)
        const bool keep = lm_keep_wanted();
        lm_kept = lm_kept || (keep && lm_release && buf_after > buf_before + (16u << 20));
        if (lm_release && !keep && (lm_kept || buf_after > buf_before + (16u << 20))) {
            lm_release_group_buffers();
            lm_kept = false;
        }
        static const bool lm_host_fast_keep = []() {
            const char * v = getenv("LLAMA_LM_HOST_FAST");
            return v != nullptr && std::strcmp(v, "1") == 0;
        }();
        lm_arena_old.clear();
        lm_arena_used = 0;
        // the kept pages of the arena are written again without a page fault each
        lm_kept_host = keep && lm_arena;
        if (lm_kept_host) {
            for (auto & r : lm_res) {
                if (r) {
                    r->reset();
                }
            }
        } else
        if (lm_host_fast_keep && lm_arena && ggml_backend_buffer_get_size(lm_arena.get()) <= (256u << 20)) {
            for (auto & r : lm_res) {
                if (r) {
                    r->reset();
                }
            }
        } else {
            lm_arena.reset();
            lm_res.clear();
#if defined(__GLIBC__)
            // glibc keeps the large metadata blocks otherwise
            malloc_trim(0);
#endif
        }
    } else {
        lm_kept = lm_kept_host = false; // the recorded routing still lives in the buffers and results: they stay as without the switch
    }

    return (int) group.size();
}

//
// output
//

// the host rows for the logits, probabilities and candidates of backend samplers are allocated by the first decode whose graph
// returns them (output_reserve_sampling). A sampler that returns only its token (the device argmax, parked or not) never needs
// them: 65 rows of a 248K vocabulary, the outputs of one n-gram draft, were 194 MiB of pinned memory that nothing read
// LLAMA_OUTPUT_LAZY=0: allocate them with the other outputs
static bool llama_output_lazy() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_OUTPUT_LAZY");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// a caller that announces several outputs per sequence (n_outputs_max_per_seq, the verified draft of a server) gets the rows of
// one such batch with the first allocation: growing the pinned buffer in the middle of a reply stalls it
// LLAMA_OUTPUT_RESERVE_SEQ=0: grow when the batch comes
static bool llama_output_reserve_seq() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_OUTPUT_RESERVE_SEQ");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

uint32_t llama_context::output_reserve(int32_t n_outputs, bool sampled_ids, bool sampled_probs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    sampling.outputs_ready = false;
    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out   = hparams.n_embd_out();
    const auto n_embd_nextn = hparams.n_embd_nextn();

    const bool chain    = cparams.mtp_chain != nullptr; // its results stay in the graph, see mtp_chain_end
    bool has_logits     = !chain && !sampled_ids && (!cparams.embeddings || graph_has_logits);
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_nextn*n_outputs_max : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_nextn * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty() && !chain;
    const bool sampling_lazy = has_sampling && llama_output_lazy();
    if (sampling_lazy) {
        backend_float_count = sampled_probs ? n_vocab * n_outputs_max : 0;
        backend_token_count = n_outputs_max;                    // sampled
    } else if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (sampled_ids && !has_sampling) {
        backend_token_count = n_outputs_max;
        backend_float_count = sampled_probs ? n_vocab*n_outputs_max : 0;
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        const int64_t n_rows_seq = cparams.n_outputs_max_per_seq;
        if (llama_output_reserve_seq() && !model.no_alloc() && n_rows_seq > n_outputs_max && n_rows_seq < (int64_t) n_batch) {
            size_t n_row = (logits.size + embd.size + backend_float_count + backend_token_count) / n_outputs_max * sizeof(float);
            if (has_embd_nextn && cparams.embeddings_nextn_masked) {
                n_row += n_embd_nextn * sizeof(float);
            }
            // one more token per row: a sampler attached later returns it
            const size_t n_more = (n_rows_seq - n_outputs_max) * n_row + n_rows_seq * sizeof(llama_token);
            // no more than 256 MiB ahead of the need
            if (n_more <= 256ull*1024*1024) {
                new_size += n_more;
            }
        }

        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
        n_output_allocs++;
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);
    logits_dev_drop(); // a new decode replaces the rows kept on the device

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (sampling_lazy) {
        // no rows until a graph returns some, see output_reserve_sampling
        sampling.logits     = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.assign(n_outputs_max, 0);
        sampling.candidates_count.assign(n_outputs_max, 0);
    } else if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.candidates_count.clear();
    }

    if (sampling_lazy && !sampled_probs) {
        sampling.probs = {nullptr, 0};
        sampling.probs_count.assign(n_outputs_max, 0);
    } else if (has_sampling || sampled_probs) {
        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);
        sampling.probs_count.assign(n_outputs_max, 0);
    } else {
        sampling.probs = {nullptr, 0};
        sampling.probs_count.clear();
    }
    if (has_sampling || sampled_ids) {
        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);
        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.sampled = {nullptr, 0};
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max || chain);

    return n_outputs_max;
}

size_t llama_context::output_buf_size(uint32_t * n_allocs) const {
    if (n_allocs) {
        *n_allocs = n_output_allocs;
    }
    return (buf_output   ? ggml_backend_buffer_get_size(buf_output.get())   : 0) +
           (buf_sampling ? ggml_backend_buffer_get_size(buf_sampling.get()) : 0);
}

// rows for what the backend samplers of this graph return besides the token, for all outputs of the running decode
bool llama_context::output_reserve_sampling(const llm_graph_result * res) {
    if (sampling.logits.has_data()) {
        return true; // the rows of this decode are there
    }

    const auto any = [](const std::vector<ggml_tensor *> & v) {
        return std::any_of(v.begin(), v.end(), [](const ggml_tensor * t) { return t != nullptr; });
    };
    if (!any(res->t_sampled_logits) && !any(res->t_sampled_probs) && !any(res->t_candidates)) {
        return true;
    }

    const size_t n      = (size_t) model.vocab.n_tokens() * sampling.logits_count.size();
    const size_t n_size = n*(2*sizeof(float) + sizeof(llama_token));

    if (!buf_sampling || ggml_backend_buffer_get_size(buf_sampling.get()) < n_size) {
        ggml_backend_sched_synchronize(sched.get()); // a copy into the old rows may be in flight
        buf_sampling.reset(ggml_backend_buft_alloc_buffer(ggml_backend_buffer_get_type(buf_output.get()), n_size));
        if (!buf_sampling) {
            LLAMA_LOG_ERROR("%s: failed to allocate the sampling output buffer of size %.2f MiB\n", __func__, n_size / (1024.0 * 1024.0));
            return false;
        }
        ggml_backend_buffer_clear(buf_sampling.get(), 0);
        n_output_allocs++;
        LLAMA_LOG_DEBUG("%s: sampling output buffer size = %8.2f MiB\n", __func__, n_size / (1024.0 * 1024.0));
    }

    float * base = (float *) ggml_backend_buffer_get_base(buf_sampling.get());

    sampling.logits     = {base, n};
    sampling.candidates = {(llama_token *) (base + n), n};
    if (!sampling.probs.has_data()) {
        sampling.probs = {base + 2*n, n};
    }

    return true;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    // reordered rows: copy every kept row now, the swaps below work on the host buffers
    if (logits_dev.on && !output_swaps.empty()) {
        logits_dev_fetch(0, (int64_t) logits_dev.have.size());
        logits_dev_drop();
    }

    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();
    const uint64_t n_embd_nextn = model.hparams.n_embd_nextn();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_nextn; k++) {
                std::swap(embd_nextn.data[i0*n_embd_nextn + k], embd_nextn.data[i1*n_embd_nextn + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            if (sampling.logits.has_data()) {
                for (uint64_t k = 0; k < n_vocab; ++k) {
                    std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
                }

                for (uint64_t k = 0; k < n_vocab; ++k) {
                    std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
                }
            }

            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
        if (sampling.probs.has_data()) {
            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }
            std::swap(sampling.probs_count[i0], sampling.probs_count[i1]);
        }
        if (sampling.sampled.has_data()) {
            std::swap(sampling.sampled.data[i0], sampling.sampled.data[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_nextn; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_nextn + k], embd_nextn.data[j*n_embd_nextn + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // a multi-stream KV cache may write K and V with one SET_ROWS per stream (4 nodes each), see llama_kv_cache::cpy_k
    if (!cparams.kv_unified && cparams.n_seq_max > 1) {
        res += 12u*cparams.n_seq_max*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// Drafts of another length are ubatches of another size: with one graph per size each of them runs again instead of being built, split and
// allocated anew (about 11 ms on an RTX 4090 with Qwen4-35B-A3B), also when the experts are read from the MoE cache:
// - a lookup within the graph copies no weight between backends, so the split and allocation of the graph can be kept
//   (ggml_backend_sched_plan_save). A lookup on the host copies its slot map with the callback of the cache: such graphs are never kept,
//   and after 8 of them the shared graph is back
// - banks in the compute buffer (llama_moe_cache::borrow) are the first leafs of every small graph, so they sit at one address in all of
//   them: a graph that runs again finds its experts there, or fills the banks again when a large graph ran in between (borrow_prepare)
// LLAMA_GRAPH_SMALL_CACHE_MOE=0: off, 1: on, not set: on for CUDA devices, where it was timed
bool llama_context::gf_small_moe() const {
    static const char * env = getenv("LLAMA_GRAPH_SMALL_CACHE_MOE");
    static const bool   set = env != nullptr && atoi(env) != 0;
    if (env == nullptr) {
        for (const auto & dev : model.devices) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev.dev);
            if (reg == nullptr || strcmp(ggml_backend_reg_name(reg), "CUDA") != 0) {
                return false;
            }
        }
    }

    return (set || env == nullptr) && moe_cache && !moe_cache_seed && n_small_moe_unkept < 8;
}

llm_graph_result * llama_context::gf_small_select(const llama_ubatch & ubatch, const llama_memory_context_i * mctx, llm_graph_type gtype) {
    static const bool enabled = getenv("LLAMA_GRAPH_SMALL_CACHE") == nullptr || atoi(getenv("LLAMA_GRAPH_SMALL_CACHE")) != 0;

    static const bool plans = getenv("LLAMA_SCHED_SIZE_CACHE") == nullptr || atoi(getenv("LLAMA_SCHED_SIZE_CACHE")) != 0;

    const uint32_t n = ubatch.n_tokens;

    // the scheduler still holds the split and allocation of the kept graph that ran last: keep them for when it is swapped in again
    if (plans && gf_small_cur && gf_small_cur->built && !gf_small_cur->plan && gf_small_cur->res.get() == gf_res_prev_active &&
        gf_small_cur->sched == sched.get() && gf_small_cur->epoch == gf_small_epoch) {
        gf_small_cur->plan.reset(ggml_backend_sched_plan_save(sched.get()));
        n_small_plan_saves += gf_small_cur->plan != nullptr;
        if (moe_cache) {
            n_small_moe_unkept = gf_small_cur->plan ? 0 : n_small_moe_unkept + 1;
        }
    }

    gf_small_cur = nullptr;

    // a MoE cache plans its expert copies per graph, so it keeps the shared graph, except with gf_small_moe()
    const bool moe = plans && gf_small_moe();
    if (!enabled || graph_reuse_disable || (moe_cache && !moe) || gtype == LLM_GRAPH_TYPE_ENCODER || n == 0 || n > GF_SMALL_MAX ||
        (n > 1 && (uint32_t) n_outputs != n && cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP)) {
        return get_gf_res_prev();
    }

    gf_small_entry * ways = &gf_small[(2*n + (n_outputs > 0))*GF_SMALL_WAYS];
    gf_small_entry * e    = nullptr;

    for (uint32_t w = 0; w < GF_SMALL_WAYS && !e; ++w) {
        if (ways[w].res && ways[w].res.get() == gf_res_prev_active) {
            e = &ways[w];
        }
    }

    for (uint32_t w = 0; w < GF_SMALL_WAYS && !e; ++w) {
        auto & c = ways[w];
        if (!c.built || c.epoch != gf_small_epoch || c.sched != sched.get() ||
            !c.res->can_reuse(graph_params(c.res.get(), ubatch, mctx, gtype))) {
            continue;
        }
        // with a MoE cache only the saved split is restored, the graph is not split again
        if (moe && !c.plan) {
            continue;
        }

        // the same graph allocates to the same addresses, so the backend replays its captured graph
        gf_res_prev_active = nullptr;

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        // the tensors are as the saved allocation left them: no other graph writes them
        if (c.plan) {
            if (ggml_backend_sched_plan_restore(sched.get(), c.plan.get())) {
                n_small_plan_restores++;
                gf_res_prev_active = c.res.get();
                e = &c;
                if (moe) {
                    moe_cache_seed_graph = moe_cache_seed; // kept graphs are built without seeding
                    if (!small_moe_logged) {
                        small_moe_logged = true;
                        LLAMA_LOG_INFO("%s: a kept graph of %u tokens runs again with the MoE cache (LLAMA_GRAPH_SMALL_CACHE_MOE=0 disables)\n", __func__, n);
                    }
                }
                continue;
            }
            c.plan.reset();
            n_small_plan_stale++;
            if (moe) {
                c.built = false;
                e = &c;
                continue;
            }
        }

        for (const auto & st : c.state) {
            memcpy(st.t->src, st.src, sizeof(st.src));
            st.t->data   = st.data;
            st.t->buffer = st.buffer;
            st.t->extra  = st.extra;
            st.t->flags  = st.flags;
            if (st.backend) {
                ggml_backend_sched_set_tensor_backend(sched.get(), st.t, st.backend);
            }
        }

        if (ggml_backend_sched_alloc_graph(sched.get(), c.res->get_gf())) {
            gf_res_prev_active = c.res.get();
        } else {
            c.built = false;
        }

        e = &c;
    }

    if (!e) {
        // least recently used, but not a way that may still be current in another scheduler's graph slot
        for (uint32_t w = 0; w < GF_SMALL_WAYS; ++w) {
            auto & c = ways[w];
            if (c.res && c.sched != sched.get() && c.epoch == gf_small_epoch) {
                continue;
            }
            if (!e || c.used < e->used) {
                e = &c;
            }
        }

        if (!e) {
            return get_gf_res_prev();
        }

        if (!e->res) {
            e->res = std::make_unique<llm_graph_result>(graph_max_nodes());
        }
        e->res->set_max_nodes(graph_max_nodes());
        e->built = false;
        e->sched = sched.get();
        e->epoch = gf_small_epoch;
    }

    e->used = ++gf_small_uses;
    gf_small_cur = e;

    return e->res.get();
}

void llama_context::gf_small_save(llm_graph_result * res) {
    if (!gf_small_cur || gf_small_cur->res.get() != res) {
        return;
    }

    auto & e = *gf_small_cur;

    e.plan.reset();
    e.state.clear();
    // with a MoE cache only the plan is used, see gf_small_select
    for (ggml_tensor * t = moe_cache ? nullptr : ggml_get_first_tensor(res->get_ctx()); t; t = ggml_get_next_tensor(res->get_ctx(), t)) {
        gf_small_tensor st;
        st.t = t;
        memcpy(st.src, t->src, sizeof(st.src));
        st.data    = t->data;
        st.buffer  = t->buffer;
        st.extra   = t->extra;
        st.flags   = t->flags;
        st.backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        e.state.push_back(st);
    }

    e.built = true;
    e.epoch = gf_small_epoch;
    e.sched = sched.get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_build_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx) {
    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    logits_topk_reserving = true;
    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));
    logits_topk_reserving = false;

    res->reset();

    auto * gf = model.build_graph(gparams);

    this->n_outputs = save_n_outputs;

    return gf;
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    sched_slots_free();

    ggml_backend_sched_reset(sched.get());
    moe_cache_ids.clear();

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;
    gf_small_epoch++;

    auto * gf = graph_build_reserve(n_tokens, n_seqs, n_outputs, mctx);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    prefetch_n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // as graph_build_reserve rounds it
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        // a failed reserve can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    // llama_set_logits_topk: the device top-k goes only into the graphs whose rows a host sampler may read
    llama_cparams cparams_g = cparams;
    cparams_g.logits_topk = logits_topk_for(ubatch);
    cparams_g.logits_bsum = logits_bsum_for(ubatch, cparams_g.logits_topk);

    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams_g,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.rows_ahead  =*/ nullptr,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    // a merged graph stages its own copies
    if (up_dma && lm_merged_active) {
        up_dma.reset();
    }
    if (chain && (lm_merged_active || !chain->single)) {
        chain.reset();
    }
    chain_info.last    = nullptr;
    chain_info.host_of = nullptr;
    if (experts_at::enabled()) {
        experts_at::begin(*this, gf);
    }

    // set here and not where a scheduler is made: a context can have several, and LLAMA_KV_LEND remakes the cache under a scheduler that stays
    if (moe_cache && moe_cache->early_resident()) {
        ggml_backend_sched_set_early_readback_callback(sched.get(), sched_early_readback, this);
    }

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (experts_at::enabled()) {
        experts_at::end(*this);
    }
    // LLAMA_MOE_PROMPT_STAGE_LOOP: kept between the large ubatches of a prompt, as freeing it waits for the card while the host
    // could build the next graph. The small ubatch at the end of the prompt, or the first decode, frees it
    if (up_dma && (!up_dma->single || status != GGML_STATUS_SUCCESS || prefetch_n_tokens <= llama_moe_cache::n_small_max)) {
        up_dma.reset();
    }
    if (chain && (!chain->single || status != GGML_STATUS_SUCCESS || prefetch_n_tokens <= llama_moe_cache::n_small_max)) {
        chain.reset();
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {
        pause_fn(tp);
    }

    if (moe_cache) {
        moe_cache->seed_end();
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

ggml_backend_sched_prefetch_mode llama_context::sched_prefetch_mode(const ggml_tensor * src, const ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // a memory measurement (e.g. --fit) without the MoE cache prices the weight copies as the graph allocator holds them: the prefetch
    // only takes memory left after the layers (the reserve drops it when the compute buffers do not fit with it or leave no headroom),
    // so a fit places the same layers as without the prefetch, and a run that drops it still has the memory its copies need
    // with the MoE cache the cache takes the memory left after the layers: the measurement keeps the staging
    if (lctx->model.no_alloc() && !lctx->moe_cache) {
        return GGML_BACKEND_SCHED_PREFETCH_NONE;
    }

    // the slot maps of the MoE cache change between graph computations, they must go through the copy callback
    if (lctx->moe_cache && lctx->moe_cache->is_slot_map(src)) {
        return GGML_BACKEND_SCHED_PREFETCH_NONE;
    }

    // small ubatches are not prefetched, their copies reuse the staging arena of the prompt (if any) instead of growing the graph allocator next to it
    if (lctx->prefetch_n_tokens < lctx->prefetch_min_batch) {
        return GGML_BACKEND_SCHED_PREFETCH_SYNC;
    }

    // experts: the copy callback can copy them ahead only if it does not need the ids, which are computed by an earlier split
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_MUL_MAT_ID && node->src[0] == dst && !lctx->sched_copy_all_experts(src, node->src[2])) {
            return GGML_BACKEND_SCHED_PREFETCH_SYNC;
        }
    }

    return GGML_BACKEND_SCHED_PREFETCH_ASYNC;
}

bool llama_context::sched_copy_all_experts(const ggml_tensor * src, const ggml_tensor * ids) const {
    // a merged layer-major graph reads each copy for all of its ubatches; in sync mode the copy is made when its split starts
    if (lm_merged_active) {
        return !lm_sync_mode;
    }
    // by default only the routed experts are copied (see prefetch_experts)
    if (!prefetch_experts) {
        return false;
    }
    // the ubatch that seeds the MoE cache counts the experts used by the layers it caches
    if (moe_cache_seed && moe_cache && moe_cache->get_experts(src) != nullptr) {
        return false;
    }
    // nearly every expert is used, copying all of them avoids waiting for the ids
    return ids->ne[1] >= prefetch_min_batch || ggml_nelements(ids) >= 8*src->ne[2];
}

bool llama_context::sched_early_readback(ggml_backend_t backend, const ggml_cgraph * split_graph, const ggml_cgraph * next_graph,
        const ggml_tensor * next_weight, const ggml_tensor * next_weight_cpy, int * node_after, const ggml_tensor ** src, void ** dst,
        ggml_backend_event_t * event, void * user_data) {
    const auto * lctx = static_cast<const llama_context *>(user_data);
    return lctx->moe_cache && lctx->moe_cache->early_readback(backend, split_graph, next_graph, next_weight, next_weight_cpy, node_after, src, dst, event);
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);
    auto & st = lctx->copy_experts;
    if (st.early == dst) {
        st.early = nullptr;
        prompt_chain::advance(*lctx, backend, src, true);
        return true;
    }
    llama_moe_prompt_cpu * pc = lctx->moe_cache ? lctx->moe_cache->prompt_cpu() : nullptr;
    if (pc != nullptr && pc->is_input(src)) {
        // nothing to save where every expert is copied, routed or not
        const ggml_tensor * w = pc->map_weight(src);
        const bool routed = w != nullptr && ggml_backend_sched_get_n_copies(lctx->sched.get()) <= 1 && (lctx->lm_merged_active ?
            lctx->lm_sync_mode && lctx->lm_union_ids.count(w) > 0 && !lctx->lm_union_ids.at(w).empty() :
            !lctx->sched_copy_all_experts(w, pc->map_ids(dst, graph)));
        // the experts that the cache admits from this copy are still uploaded, so that it holds the same experts afterwards
        const auto seed = lctx->lm_merged_active ? (lctx->lm_seed_active ? llama_moe_prompt_cpu::SEED_LAST : llama_moe_prompt_cpu::SEED_NONE) :
            lctx->moe_cache_seed ? llama_moe_prompt_cpu::SEED_LAST : lctx->moe_cache_seed_prev ? llama_moe_prompt_cpu::SEED_COUNTS : llama_moe_prompt_cpu::SEED_NONE;
        return pc->copy(*lctx->moe_cache, backend, src, dst, graph, routed, seed);
    }
    if (!sched_copy_experts_impl(backend, src, dst, graph, user_data, nullptr)) {
        return false;
    }
    if (pc != nullptr) {
        pc->wait_input();
    }
    static const bool enabled = [] {
        const char * s = getenv("LLAMA_MOE_PROMPT_DOWN_DMA");
        // the two switches together do more for the down experts: the cached ones are not copied, the others are uploaded beside the up product
        return s && strcmp(s, "1") == 0 && !(experts_at::enabled() && prompt_chain::enabled());
    }();
    static const bool hip_enabled = [] {
        const char * s = getenv("LLAMA_HIP_PROMPT_DOWN_DMA");
        return s && strcmp(s, "1") == 0;
    }();
    const auto dev = ggml_backend_get_device(backend);
    const auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    const bool hip = reg && strcmp(ggml_backend_reg_name(reg), "ROCm") == 0;
    if (hip && hip_enabled && lctx->moe_cache && !lctx->moe_cache->direct_io() && !lctx->cparams.cb_eval &&
            lctx->model.arch == LLM_ARCH_QWEN4EXP &&
            src->ne[0] == 2048 && src->ne[1] == 512 && src->ne[2] == 256 &&
            (src->type == GGML_TYPE_Q4_K || src->type == GGML_TYPE_Q5_K)) {
        ggml_tensor * host;
        ggml_tensor * copy;
        ggml_cgraph * next;
        ggml_backend_t queue = ggml_backend_sched_next_expert_copy(lctx->sched.get(), backend, graph, &host, &copy, &next);
        // HIP copy batches can use a registered file mapping held by the device lookup.
        if (queue && lctx->moe_cache->has_device_mapping(host) &&
                sched_copy_experts_impl(backend, host, copy, next, user_data, queue)) {
            st.early = copy;
            if (++lctx->n_prompt_down == 1) {
                LLAMA_LOG_INFO("%s: HIP prompt down overlap, %d up/GLU pairs\n", __func__, ggml_graph_n_nodes(graph)/2);
            }
        }
    }
    if (enabled && lctx->moe_cache && !lctx->cparams.cb_eval && lctx->model.arch == LLM_ARCH_QWEN4EXP &&
            !hip &&
            src->ne[0] == 2048 && src->ne[1] == 512 && src->ne[2] == 256 &&
            (src->type == GGML_TYPE_Q4_K || src->type == GGML_TYPE_Q5_K)) {
        ggml_tensor * host;
        ggml_tensor * copy;
        ggml_cgraph * next;
        ggml_backend_t queue = ggml_backend_sched_next_expert_copy(lctx->sched.get(), backend, graph, &host, &copy, &next);
        if (queue && sched_copy_experts_impl(backend, host, copy, next, user_data, queue)) {
            st.early = copy;
            if (++lctx->n_prompt_down == 1) {
                LLAMA_LOG_INFO("%s: overlapping routed prompt down copies with up projections\n", __func__);
            }
        }
    }
    prompt_chain::advance(*lctx, backend, src, st.early == nullptr);
    return true;
}

bool llama_context::sched_copy_experts_impl(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst,
        ggml_cgraph * graph, void * user_data, ggml_backend_t queue) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph, lctx->sched.get())) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // with n_copies > 1, the scheduler shares one device copy across splits, so later passes would miss experts
    if (ggml_backend_sched_get_n_copies(lctx->sched.get()) > 1) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    // a merged layer-major graph reads the copy for all of its ubatches: copied whole where the scheduler did not prefetch it
    // (sync mode copies every expert below, the cached ones from the MoE cache on the device)
    if (!lctx->lm_sync_mode) {
        if (lctx->lm_merged_active && !std::none_of(lctx->backends.begin(), lctx->backends.end(),
                [backend](const ggml_backend_ptr & b) { return b.get() == backend; })) {
            ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));
            lctx->lm_n_whole++;
            if (lctx->moe_cache && lctx->moe_cache->get_experts(src) != nullptr && lctx->lm_seed_active) {
                const std::vector<int32_t> * counts = lctx->moe_cache->get_seed_counts(src);
                if (counts != nullptr && !counts->empty() && lctx->lm_seeded.insert(src).second) {
                    lctx->moe_cache->seed(backend, src, dst, *counts, std::vector<bool>(src->ne[2], true));
                }
                lctx->lm_staged[src] = { backend, dst };
            }
            return true;
        }
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    // the ubatch that seeds the MoE cache counts the experts used by the layers it caches
    const bool seed = lctx->moe_cache_seed && lctx->moe_cache && lctx->moe_cache->get_experts(src) != nullptr;

    // the scheduler passes its copy queue backend only for prefetched copies (nearly all experts used), which may run before the ids exist: copy all
    // on the regular path the ids are known: copy only the used experts
    // sync mode of a merged layer-major graph: the union of the experts routed by every member (all ids are computed, see lm_union_ids)
    const std::vector<const ggml_tensor *> * union_ids = nullptr;
    std::vector<const ggml_tensor *> union_dev;
    if (lctx->lm_merged_active && lctx->lm_sync_mode) {
        auto it = lctx->lm_union_ids.find(src);
        if (it != lctx->lm_union_ids.end() && !it->second.empty()) {
            // A member can have so few rows left in a layer (the prompt prune of deepseek41 keeps the last rows before a cut) that the device does
            // not take its expert matmul (GGML_OP_OFFLOAD_MIN_BATCH). Where the MoE cache cannot serve it either, e.g. in a layer cached in the
            // compute buffer, it runs on the CPU and does not read this copy. Its ids went to the CPU with its first matmul, their device memory
            // may hold something else by now: only the ids of the matmuls that the scheduler placed on a device are read
            for (const auto & [ids, node] : lctx->lm_union_readers[src]) {
                ggml_backend_t b = ggml_backend_sched_get_tensor_backend(lctx->sched.get(), const_cast<ggml_tensor *>(node));
                const bool on_cpu = b != nullptr && ggml_backend_dev_type(ggml_backend_get_device(b)) == GGML_BACKEND_DEVICE_TYPE_CPU;
                if (!on_cpu && std::find(union_dev.begin(), union_dev.end(), ids) == union_dev.end()) {
                    union_dev.push_back(ids);
                }
            }
            // none: not a copy for the readers above, every expert is copied (sync_all)
            union_ids = union_dev.empty() ? nullptr : &union_dev;
        }
    }

    // a sync-mode group without a union list copies every expert, like a prefetched copy
    const bool sync_all = lctx->lm_merged_active && lctx->lm_sync_mode && union_ids == nullptr;
    const bool all = sync_all || [&] {
        const bool all = std::none_of(lctx->backends.begin(), lctx->backends.end(),
            [backend](const ggml_backend_ptr & b) { return b.get() == backend; });
        return all;
    }();

    // LLAMA_MOE_PROMPT_CPU: the ids of the experts that the CPU computes are -1, they are not copied
    const std::vector<int32_t> * left = lctx->moe_cache && lctx->moe_cache->prompt_cpu() != nullptr ? lctx->moe_cache->prompt_cpu()->left_out(src) : nullptr;

    // LLAMA_MOE_PROMPT_IDS_ONCE=1: the expert tensors of a layer are read with the same ids, so the up and down copies of a group take the union
    // of the gate copy. Reading them again waits until the card has done everything that was queued
    static const bool ids_once = [] {
        const char * env = getenv("LLAMA_MOE_PROMPT_IDS_ONCE");
        return env != nullptr && atoi(env) != 0;
    }();
    if (union_ids != nullptr && ids_once && st.union_ids == *union_ids && (int64_t) st.used.size() == n_expert) {
        lctx->lm_n_union++;
        lctx->lm_n_union_kept++;
    } else if (union_ids != nullptr) {
        size_t n_total = 0;
        for (const ggml_tensor * t : *union_ids) {
            GGML_ASSERT(t->type == GGML_TYPE_I32);
            n_total += ggml_nbytes(t)/sizeof(int32_t);
        }
        st.ids_data.resize(n_total);
        std::vector<ggml_backend_t> to_sync;
        size_t off = 0;
        for (const ggml_tensor * t : *union_ids) {
            ggml_backend_t backend_ids = ggml_backend_sched_get_tensor_backend(lctx->sched.get(), const_cast<ggml_tensor *>(t));
            if (backend_ids == nullptr) {
                backend_ids = backend;
            }
            ggml_backend_tensor_get_async(backend_ids, t, st.ids_data.data() + off, 0, ggml_nbytes(t));
            off += ggml_nbytes(t)/sizeof(int32_t);
            if (std::find(to_sync.begin(), to_sync.end(), backend_ids) == to_sync.end()) {
                to_sync.push_back(backend_ids);
            }
        }
        for (ggml_backend_t b : to_sync) {
            ggml_backend_synchronize(b);
        }
        st.used.assign(n_expert, false);
        st.counts.assign(n_expert, 0);
        off = 0;
        for (const ggml_tensor * t : *union_ids) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                    const int32_t id = st.ids_data[off + i1*t->nb[1]/sizeof(int32_t) + i0*t->nb[0]/sizeof(int32_t)];
                    if (id == -1 && left != nullptr) {
                        continue; // on the CPU
                    }
                    GGML_ASSERT(id >= 0 && id < n_expert);
                    st.used[id] = true;
                    st.counts[id]++;
                }
            }
            off += ggml_nbytes(t)/sizeof(int32_t);
        }
        st.all = false;
        // the next copy reads its ids again
        st.ids = nullptr;
        st.union_ids = *union_ids;
        lctx->lm_n_union++;
    } else if (ids != st.ids || (int64_t) st.used.size() != n_expert || (seed && st.counts.empty()) || all != st.all) {
        st.all = all;
        st.union_ids.clear();
        if (all) {
            st.used.assign(n_expert, true);
            st.counts.clear();
        } else {
            // the ids are computed by an earlier split, on the backend the scheduler assigned to them
            ggml_backend_t backend_ids = ggml_backend_sched_get_tensor_backend(lctx->sched.get(), const_cast<ggml_tensor *>(ids));
            if (backend_ids == nullptr) {
                backend_ids = backend;
            }
            st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
            ggml_backend_tensor_get_async(backend_ids, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
            ggml_backend_synchronize(backend_ids);

            st.used.assign(n_expert, false);
            st.counts.assign(n_expert, 0);
            for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                    const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                    if (id == -1 && left != nullptr) {
                        continue; // on the CPU
                    }
                    GGML_ASSERT(id >= 0 && id < n_expert);
                    st.used[id] = true;
                    st.counts[id]++;
                }
            }
        }

        st.ids = ids;
    }

    // Route only this callback's batched copies through the optional prompt
    // queue. The caller retains the original regions for cache accounting.
    [[maybe_unused]] const auto ggml_backend_tensor_copy_regions_async =
            [&](ggml_backend_t b, auto regions, size_t n) {
        return prompt_chain::submit(*lctx, b, src, regions, n);
    };
    if (!st.all && (int64_t) st.counts.size() == n_expert) {
        prompt_chain::note(*lctx, backend, src, st.counts);
    }

    // Keep routing reads and union selection on the original backend. Move
    // only the transfers and their dependent cache seeds onto the copy queue.
    if (queue) {
        backend = queue;
    }

    // group consecutive experts and copy them together
    // batched (e.g. CUDA >= 12.8): every cached run is copied from the MoE cache in one call with the uploads
    // otherwise only long cached runs are copied from the cache (many small copies cost more than they save), before the uploads
    // with direct I/O the uploads are read from the model files, not copied from the mapping
    // split: when the host experts cannot go in the batch (pageable memory, e.g. mmap without the CUDA 12.8 batch API, as on HIP),
    // the cached runs are still copied from device memory in one batched call and only the misses are uploaded
    // LLAMA_MOE_CACHE_PROMPT_REUSE=0 disables the split (only cached runs of at least 4 MiB are copied then)
    static const bool split_enabled = [] {
        const char * env = getenv("LLAMA_MOE_CACHE_PROMPT_REUSE");
        return env == nullptr || atoi(env) != 0;
    }();
    // LLAMA_MOE_PROMPT_CHAIN_MOVED: no expert of a layer in the compute buffer is cached now, but its uploads go through the prompt chain all the same
    const bool batch = lctx->moe_cache && (lctx->moe_cache->get_experts(src) != nullptr || prompt_chain::moved(*lctx, src)) && !lctx->moe_cache->direct_io() &&
        ggml_backend_tensor_copy_regions_async(backend, nullptr, 0);
    const bool split = split_enabled && lctx->moe_cache && lctx->moe_cache->get_experts(src) != nullptr &&
        ggml_backend_tensor_copy_regions_async(backend, nullptr, 0);

    auto plan = [&](bool batched) {
        st.uploads.clear();
        st.regions.clear();
        for (int64_t first = 0; first < n_expert; ) {
            if (!st.used[first]) {
                first++;
                continue;
            }
            int64_t last = first;
            while (last + 1 < n_expert && st.used[last + 1]) {
                last++;
            }

            // the experts in the MoE cache are copied from device memory, the others are uploaded
            int64_t next = first;
            for (int64_t e = first; e <= last && lctx->moe_cache; ) {
                const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last, batched ? &st.regions : nullptr);
                if (n <= 0) {
                    e += n == 0 ? 1 : -n;
                    continue;
                }
                if (next < e) {
                    st.uploads.push_back({ next*expert_size, (e - next)*expert_size });
                    if (!batched) {
                        lctx->moe_cache->count_upload(src, e - next, (e - next)*expert_size);
                    }
                }
                e   += n;
                next = e;
            }

            // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
            const size_t offset  = next*expert_size;
            const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
            const size_t size    = (last + 1 - next)*expert_size + padding;
            if (size > 0) {
                st.uploads.push_back({ offset, size });
                if (lctx->moe_cache && !batched) {
                    lctx->moe_cache->count_upload(src, last + 1 - next, size);
                }
            }

            first = last + 1;
        }
    };

    bool done = false;
    // a later visit of a looped layer reads its weight through a view, which get_experts does not find: the same two ways for it
    if (!batch && !split && lctx->moe_cache && lctx->moe_cache->has_loop_copies(src) && ggml_backend_tensor_copy_regions_async(backend, nullptr, 0)) {
        plan(true);
        std::vector<ggml_backend_copy_region> uploads;
        for (const auto & [offset, size] : st.uploads) {
            uploads.push_back({ src, offset, dst, offset, size });
        }
        if (!lctx->moe_cache->direct_io()) {
            std::vector<ggml_backend_copy_region> all = st.regions;
            all.insert(all.end(), uploads.begin(), uploads.end());
            // fails (nothing copied) e.g. when the host weights are not pinned
            if (ggml_backend_tensor_copy_regions_async(backend, all.data(), all.size())) {
                lctx->moe_cache->count_loop_copies(src, all, true);
                done = true;
            }
        }
        if (!done && split_enabled && (st.regions.empty() || ggml_backend_tensor_copy_regions_async(backend, st.regions.data(), st.regions.size()))) {
            for (const auto & r : uploads) {
                if (!lctx->moe_cache->upload_experts(src, dst, r.src_offset, r.size)) {
                    ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + r.src_offset, r.dst_offset, r.size);
                }
            }
            if (!st.regions.empty()) {
                lctx->moe_cache->count_loop_copies(src, st.regions, true);
            }
            lctx->moe_cache->count_loop_copies(src, uploads, false);
            done = true;
        }
    }
    bool seeded = false; // LLAMA_MOE_EXPERTS_AT: with the copies
    if (batch) {
        plan(true);
        if (experts_at::enabled() && queue == nullptr && !st.all && left == nullptr) {
            // the seed that follows the copies below, with the routing it takes. A seed from lm_eval_cb reads dst after the products: not here
            const std::vector<int32_t> * counts = seed || lctx->moe_cache_seed_prev ? &st.counts : nullptr;
            if (lctx->lm_seed_active) {
                counts = lctx->moe_cache->get_seed_counts(src);
            }
            const bool ok = !(lctx->lm_seed_active && (seed || lctx->moe_cache_seed_prev || counts == nullptr || lctx->lm_seeded.count(src) > 0)) &&
                (counts == nullptr || (int64_t) counts->size() == n_expert);
            done = ok && experts_at::copy(*lctx, backend, src, dst, graph, counts, [&](const std::vector<ggml_backend_copy_region> & up) {
                if (!ggml_backend_tensor_copy_regions_async(backend, up.data(), up.size())) {
                    for (const auto & r : up) {
                        ggml_backend_tensor_set_async(backend, r.dst, (const uint8_t *) src->data + r.src_offset, r.dst_offset, r.size);
                    }
                }
            });
            seeded = done && counts != nullptr;
        }
        for (const auto & [offset, size] : st.uploads) {
            st.regions.push_back({ src, offset, dst, offset, size });
        }
        if (done) {
            lctx->moe_cache->count_batch(src, st.regions);
        }
    }
    if (batch && !done) {
        // fails (nothing copied) e.g. when the host weights are not pinned
        if (ggml_backend_tensor_copy_regions_async(backend, st.regions.data(), st.regions.size())) {
            lctx->moe_cache->count_batch(src, st.regions);
            done = true;
        }
    }
    if (!done && split) {
        // st.regions: the cached runs (device to device), st.uploads: the misses
        plan(true);
        if (st.regions.empty() || ggml_backend_tensor_copy_regions_async(backend, st.regions.data(), st.regions.size())) {
            if (!st.regions.empty()) {
                lctx->moe_cache->count_batch(src, st.regions);
            }
            for (const auto & [offset, size] : st.uploads) {
                if (!lctx->moe_cache->upload_experts(src, dst, offset, size)) {
                    ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
                }
                lctx->moe_cache->count_upload(src, size/expert_size, size);
            }
            done = true;
        }
    }
    if (!done) {
        plan(false);
        for (const auto & [offset, size] : st.uploads) {
            if (!(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, offset, size))) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
            }
        }
    }

    // the uploads read with direct I/O are only queued above: issue them before a seed copies the staged experts out of dst
    if (lctx->moe_cache) {
        lctx->moe_cache->flush_uploads(backend);
    }

    // st.used: the experts staged in dst, the only ones a seed may copy into the cache
    if (seeded) {
        if (lctx->lm_seed_active) {
            lctx->lm_seeded.insert(src);
        }
    } else if (seed && !st.counts.empty()) {
        lctx->moe_cache->seed(backend, src, dst, st.counts, st.used);
    } else if (lctx->moe_cache_seed_prev && lctx->moe_cache->get_experts(src) != nullptr) {
        // all experts copied (prefetched): use the routing of an earlier ubatch; else the ids of this ubatch were read and only its routed experts staged
        const std::vector<int32_t> * counts = st.all ? lctx->moe_cache->get_seed_counts(src) : &st.counts;
        if (counts != nullptr && !counts->empty()) {
            lctx->moe_cache->seed(backend, src, dst, *counts, st.used);
        }
    }
    // merged layer-major graph: seeds here if its routing is known, else later from this copy (lm_eval_cb)
    if (lctx->lm_seed_active && lctx->moe_cache->get_experts(src) != nullptr) {
        const std::vector<int32_t> * counts = lctx->moe_cache->get_seed_counts(src);
        if (counts != nullptr && !counts->empty() && lctx->lm_seeded.insert(src).second) {
            lctx->moe_cache->seed(backend, src, dst, *counts, st.used);
        }
        lctx->lm_staged[src] = { backend, dst };
    }

    // the routing of a large ubatch is kept for a later seed, once per layer (the expert tensors of a layer share their ids)
    if (lctx->moe_cache_record && (ids->flags & GGML_TENSOR_FLAG_OUTPUT) && lctx->moe_cache->get_experts(src) != nullptr &&
            std::none_of(lctx->moe_cache_ids.begin(), lctx->moe_cache_ids.end(), [&](const auto & r) { return r.second == ids; })) {
        lctx->moe_cache_ids.emplace_back(src, ids);
    }

    return true;
}

void llama_context::moe_cache_seed_begin(const llama_ubatch & ubatch, bool last_large, int64_t n_outputs_ub) {
    const bool large = ubatch.n_tokens > llama_moe_cache::n_small_max;
    if (!moe_cache_seed_enabled) {
        return;
    }

    // the stored routing is used only while the prompt continues: same single sequence at the next position
    // its counts outlive the prompt: the next prompt's first seeding ubatch seeds from them
    const bool cont = ubatch.n_seqs_unq == 1 && ubatch.seq_id_unq[0] == moe_cache_seq && ubatch.pos[0] == moe_cache_pos_next;
    if (!cont) {
        moe_cache_seed_cur = false;
    }

    // a ubatch below the prefetch threshold, or any ubatch without GGML_SCHED_PREFETCH_EXPERTS, copies only its routed experts, so it seeds
    // from its own ids (a stored routing could name unstaged experts)
    const bool prefetch = prefetch_experts && ubatch.n_tokens >= prefetch_min_batch;

    // read the routing outputs of the previous large ubatch before this graph replaces them, unless this ubatch records newer ones without seeding
    // a small ubatch reads them even with outputs (the server's last prompt tokens), so the next prompt seeds from them
    bool read_ids = cont && !moe_cache_ids.empty() && !large;
    if (cont && !moe_cache_ids.empty() && n_outputs_ub == 0 && (!large || (last_large && prefetch))) {
        read_ids = true;
    }
    if (read_ids) {
        ggml_backend_sched_synchronize(sched.get());
        for (const auto & [w, ids] : moe_cache_ids) {
            const std::vector<int32_t> counts = ids != nullptr ? moe_ids_count(w, ids, moe_cache->prompt_cpu() != nullptr) : moe_cache_ids_counts.at(w);
            moe_cache->set_seed_counts(w, counts);
        }
        moe_cache_seed_cur = true;
    }
    moe_cache_ids.clear();

    // the last large ubatch of the batch seeds the cache even without outputs: a caller may run the last prompt tokens as a separate small batch (e.g. server checkpoints)
    // with outputs or without an earlier routing it reads its own ids first; otherwise it seeds from the previous large ubatch, so its copies do not wait for its ids
    moe_cache_record    = large && prefetch_experts && prefetch_min_batch != INT64_MAX;
    moe_cache_seed      = false;
    moe_cache_seed_prev = false;
    // last prompt's counts only for long ubatches: a short one has too little compute to hide the copies
    const bool counts_ok = moe_cache_seed_cur || (int64_t) ubatch.n_tokens / 4 >= prefetch_min_batch; // no 4*m: m may be INT64_MAX
    if (last_large) {
        if (n_outputs_ub == 0 && prefetch && moe_cache->has_seed_counts()) {
            moe_cache_seed_prev = true;
        } else {
            moe_cache_seed = true;
        }
        if (moe_cache_seed_prev && !counts_ok) {
            moe_cache_seed_prev = false;
            moe_cache_seed      = true;
        }
    }
}

void llama_context::moe_cache_seed_end(const llama_ubatch & ubatch, int64_t n_outputs_ub) {
    if (moe_cache->seed_check() && (moe_cache_seed || moe_cache_seed_prev)) {
        ggml_backend_sched_synchronize(sched.get());
        moe_cache->seed_verify();
    }

    moe_cache_seed      = false;
    moe_cache_seed_prev = false;
    moe_cache_record    = false;

    // the prompt ends at a ubatch with outputs (or a failed one), the next one may belong to another prompt
    if (n_outputs_ub != 0 || ubatch.n_seqs_unq != 1) {
        moe_cache_seq      = -1;
        moe_cache_pos_next = -1;
        moe_cache_ids.clear();
        return;
    }
    llama_pos pos_max = ubatch.pos[0];
    for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
        pos_max = std::max(pos_max, ubatch.pos[i]);
    }
    moe_cache_seq      = ubatch.seq_id_unq[0];
    moe_cache_pos_next = pos_max + 1;
}

// ggml_format_name(cur, "%s-%d", name, il) for il >= 0, without vsnprintf
static void set_name_layer(ggml_tensor * cur, const char * name, int il) {
    char num[12];
    char * p = num + sizeof(num) - 1;
    *p = '\0';
    do {
        *--p = (char) ('0' + il%10);
        il /= 10;
    } while (il > 0);
    *--p = '-';

    size_t n = 0;
    for (const char * s : { name, (const char *) p }) {
        for (; n < sizeof(cur->name) - 1 && *s != '\0'; ++s) {
            cur->name[n++] = *s;
        }
    }
    cur->name[n] = '\0';
}

llm_graph_cb llama_context::graph_get_cb() const {
    // the callback runs for every tensor of a graph: count the layers of the model once
    const bool full_offload = model.n_gpu_layers() > model.n_layer_weights();

    return [this, full_offload](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            set_name_layer(cur, name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_layout : public llama_io_write_i {
public:
    bool layout_only() const override { return true; }

    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
        size_written += size;
    }

    void write_tensor(ggml_tensor *, size_t, size_t) override {}

    size_t n_bytes() override { return size_written; }

    uint64_t hash = 14695981039346656037ULL; // FNV-1a
    size_t size_written = 0;
};

uint64_t llama_state_seq_compat_id(const llama_context * ctx) {
    const auto & model   = ctx->get_model();
    const auto & cparams = ctx->get_cparams();

    llama_io_write_layout io;
    const auto add = [&io](const auto & value) {
        io.write(&value, sizeof(value));
    };

    add((uint32_t) LLAMA_STATE_SEQ_VERSION);
    add(model.arch);
    add(cparams.ctx_type);
    add(cparams.n_rs_seq);
    add(cparams.causal_attn);
    add(cparams.rope_freq_base);
    add(cparams.rope_freq_scale);

    for (uint32_t il = 0; il < model.layers.size(); ++il) {
        if (!model.hparams.has_rope(il)) {
            continue;
        }
        const auto rp = model.get_rope_params(cparams, il);
        add(il);
        add(rp.n_rot);
        add(rp.n_offs);
        add(rp.type);
        add(rp.n_ctx_orig);
        add(rp.freq_base);
        add(rp.freq_scale);
        add(rp.ext_factor);
        add(rp.attn_factor);
        add(rp.beta_fast);
        add(rp.beta_slow);
        io.write_string(rp.factors ? ggml_get_name(rp.factors) : "");
    }

    if (const auto * memory = ctx->get_memory()) {
        memory->state_write(io, 0);
    }
    return io.hash;
}

class llama_io_write_dummy : public llama_io_write_i {
public:
    bool in_process() const override { return true; }

    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    bool in_process() const override { return true; }

    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

// what llama_io_write_host writes, but only the bytes [beg, end) of it
class llama_io_write_part : public llama_io_write_i {
public:
    bool in_process() const override { return true; }

    llama_io_write_part(uint8_t * dst, size_t len, size_t beg, size_t end) : dst(dst), len(len), beg(beg), end(end) {}

    void write(const void * src, size_t size) override {
        const auto [a, b] = next(size);
        if (a < b) {
            memcpy(dst + a, (const uint8_t *) src + (a - (pos - size)), b - a);
        }
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const auto [a, b] = next(size);
        if (a < b) {
            tensors.push_back(tensor);
            offsets.push_back(offset + (a - (pos - size)));
            sizes.push_back(b - a);
            data_offsets.push_back(a);
        }
    }

    // the tensor data, once all writes are known
    void copy() {
        if (!tensors.empty()) {
            ggml_backend_tensor_get_n(tensors.data(), dst, offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
        }
    }

    size_t n_bytes() override {
        return pos;
    }

private:
    // moves on by size bytes, returns the bytes of the state among them that are wanted
    std::pair<size_t, size_t> next(size_t size) {
        if (size > len - pos) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        const std::pair<size_t, size_t> res = { std::max(pos, beg), std::min(pos + size, end) };
        pos += size;
        return res;
    }

    uint8_t * dst;
    const size_t len;
    const size_t beg;
    const size_t end;
    size_t pos = 0;

    std::vector<const ggml_tensor *> tensors;
    std::vector<size_t> offsets;
    std::vector<size_t> sizes;
    std::vector<size_t> data_offsets;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

// KV lend: a state read that failed for want of cells (llama_kv_cache_restore_need) grows the KV and reads it again
bool llama_context::kv_lend_restore_can_retry() const {
    return kv_lend.active && kv_lend.n_phys < kv_lend.n_logical && llama_kv_cache_restore_need > 0;
}

bool llama_context::kv_lend_restore_retry(const char * what) {
    if (!kv_lend_restore_can_retry()) {
        return false;
    }
    const uint32_t need = llama_kv_cache_restore_need;
    llama_kv_cache_restore_need = 0;
    // cells that fit: the SWA cache had no room, it keeps its size in a growth
    // With a KV window a sequence needs blocks of its own: enough free cells do not tell that there are any, and in shared blocks the
    // precision of its rows would depend on another chat
    const bool grow = memory->window_seqs(0) > 0 || !kv_lend_fits((uint64_t) kv_lend_used() + need);
    return (grow && kv_lend_grow(kv_lend_used() + need, what)) || kv_lend_share_blocks();
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_kv_cache_restore_need = 0;
    size_t res = state_set_data_once(src, size);
    while (res == 0 && kv_lend_restore_retry("state restore")) {
        res = state_set_data_once(src, size);
    }
    return res;
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    llama_kv_cache_restore_need = 0;
    size_t res = state_seq_set_data_once(seq_id, src, size, flags);
    while (res == 0 && kv_lend_restore_retry("sequence state restore")) {
        res = state_seq_set_data_once(seq_id, src, size, flags);
    }
    return res;
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    // the file readers throw where the host readers return 0: a read that failed for want of cells is tried again as well
    const auto load = [&]() {
        try {
            return state_load_file_once(filepath, tokens_out, n_token_capacity, n_token_count_out);
        } catch (const std::exception &) {
            if (!kv_lend_restore_can_retry()) {
                throw;
            }
            return false;
        }
    };
    llama_kv_cache_restore_need = 0;
    bool res = load();
    while (!res && kv_lend_restore_retry("state file restore")) {
        res = load();
    }
    return res;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    const auto load = [&]() -> size_t {
        try {
            return state_seq_load_file_once(seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
        } catch (const std::exception &) {
            if (!kv_lend_restore_can_retry()) {
                throw;
            }
            return 0;
        }
    };
    llama_kv_cache_restore_need = 0;
    size_t res = load();
    while (res == 0 && kv_lend_restore_retry("sequence state file restore")) {
        res = load();
    }
    return res;
}

size_t llama_context::state_set_data_once(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data_part(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags, size_t beg, size_t end) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        return 0;
    }
    llama_io_write_part io(dst, size, beg, end);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        const size_t res = state_seq_write_data(io, seq_id, flags);
        io.copy();
        return res;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data_once(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

// records the bytes state_write produces, with the tensor bytes left as regions to copy later (in-call checkpoints)
class llama_io_write_record : public llama_io_write_i {
public:
    bool in_process() const override { return true; }

    llama_io_write_record(std::vector<uint8_t> & data, std::vector<llama_context::cut_region> & regions) : data(data), regions(regions) {}

    void write(const void * src, size_t size) override {
        const size_t n = data.size();
        data.resize(n + size);
        if (size > 0) {
            memcpy(data.data() + n, src, size);
        }
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        regions.push_back({ tensor, offset, size, data.size(), false });
        data.resize(data.size() + size);
    }

    size_t n_bytes() override {
        return data.size();
    }

private:
    std::vector<uint8_t> & data;
    std::vector<llama_context::cut_region> & regions;
};

// the same into cut_snap::raw: one allocation of the final size, without zeros below the bytes that the graph copies (the snapshot is
// used only when every region was copied)
class llama_io_write_record_raw : public llama_io_write_i {
public:
    bool in_process() const override { return true; }

    explicit llama_io_write_record_raw(llama_context::cut_snap & cs) : cs(cs) {}

    void write(const void * src, size_t size) override {
        const size_t n = cs.raw.size();
        cs.raw.resize(n + size);
        if (size > 0) {
            memcpy(cs.raw.data() + n, src, size);
        }
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        cs.regions.push_back({ tensor, offset, size, cs.raw.size(), false });
        cs.raw.resize(cs.raw.size() + size);
    }

    size_t n_bytes() override {
        return cs.raw.size();
    }

private:
    llama_context::cut_snap & cs;
};

void llama_context::cut_take(cut_snap & cs) {
    cs.ok = false;
    cs.data.clear();
    cs.raw.clear();
    cs.regions.clear();
    cs.pos_min = memory->seq_pos_min(cut_seq);
    cs.pos_max = memory->seq_pos_max(cut_seq);
    // as llama_state_seq_get_size_ext + llama_state_seq_get_data_ext (the caller synchronized)
    const size_t size = state_seq_get_size(cut_seq, cut_flags);
    cs.data.resize(size);
    if (size == 0 || state_seq_get_data(cut_seq, cs.data.data(), size, cut_flags) != size) {
        LLAMA_LOG_ERROR("%s: failed to save the state at batch cut %d\n", __func__, cs.idx);
        cs.data.clear();
        return;
    }
    cs.ok = true;
}

void llama_context::cut_record(cut_snap & cs) {
    cs.ok = false;
    cs.data.clear();
    cs.regions.clear();
    cs.pos_min = memory->seq_pos_min(cut_seq);
    cs.pos_max = memory->seq_pos_max(cut_seq);
    cs.raw.clear();
    // LLAMA_CKPT_CUT_FAST=1
    static const char * fast = llama_one_pass_env("LLAMA_CKPT_CUT_FAST", "1");
    if (fast != nullptr && atoi(fast) != 0) {
        cs.raw.reserve(state_seq_get_size(cut_seq, cut_flags));
        llama_io_write_record_raw io(cs);
        try {
            io.write(&io_magic, sizeof(io_magic));
            io.write(&cut_seq, sizeof(cut_seq));
            state_seq_write_data(io, cut_seq, cut_flags);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: error recording the state at batch cut %d: %s\n", __func__, cs.idx, err.what());
            cs.raw.clear();
            cs.regions.clear();
        }
        return;
    }
    llama_io_write_record io(cs.data, cs.regions);
    try {
        // as state_seq_get_data
        io.write(&io_magic, sizeof(io_magic));
        io.write(&cut_seq, sizeof(cut_seq));
        state_seq_write_data(io, cut_seq, cut_flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error recording the state at batch cut %d: %s\n", __func__, cs.idx, err.what());
        cs.data.clear();
        cs.regions.clear();
    }
}

bool llama_context::cut_arm(size_t si, ggml_cgraph * gf) {
    auto & cs = cut_snaps[si];
    if (cs.raw.empty())
    if (cs.data.empty()) {
        return false;
    }
    std::vector<const ggml_tensor *> ask(cs.regions.size(), nullptr);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->view_src == nullptr) {
            continue;
        }
        for (size_t ri = 0; ri < cs.regions.size(); ++ri) {
            const auto & r = cs.regions[ri];
            if (cut_writes(node, r.t, r.offset, r.size)) {
                ask[ri] = node; // the last writer in graph order
            }
        }
    }
    for (const ggml_tensor * a : ask) {
        if (a == nullptr) {
            return false;
        }
    }
    for (size_t ri = 0; ri < ask.size(); ++ri) {
        cut_ask[ask[ri]].emplace_back(si, ri);
    }
    return true;
}

bool llama_context::cut_filled(const cut_snap & cs) {
    for (const auto & r : cs.regions) {
        if (!r.done) {
            return false;
        }
    }
    return true;
}

bool llama_context::cut_eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);
    const auto it = lctx->cut_ask.find(t);
    const bool mine = it != lctx->cut_ask.end();
    if (ask) {
        const bool other = lctx->lm_seed_active ? lm_eval_cb(t, true, user_data) :
            (lctx->cparams.cb_eval && lctx->cparams.cb_eval(t, true, lctx->cparams.cb_eval_user_data));
        return mine || other;
    }
    if (mine) {
        // the scheduler synchronized after t: the bytes are those the member left, before a later member writes them
        for (const auto & [si, ri] : it->second) {
            auto & cs = lctx->cut_snaps[si];
            auto & r  = cs.regions[ri];
            if (!r.done) {
                if (!cs.raw.empty()) {
                    ggml_backend_tensor_get(r.t, cs.raw.data() + r.dst, r.offset, r.size);
                } else
                ggml_backend_tensor_get(r.t, cs.data.data() + r.dst, r.offset, r.size);
                r.done = true;
            }
        }
    }
    if (lctx->lm_seed_active) {
        return lm_eval_cb(t, false, user_data);
    }
    if (lctx->cparams.cb_eval && lctx->cparams.cb_eval(t, true, lctx->cparams.cb_eval_user_data)) {
        return lctx->cparams.cb_eval(t, false, lctx->cparams.cb_eval_user_data);
    }
    return true;
}

bool llama_context::state_load_file_once(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file_once(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// KV-tail lending (LLAMA_KV_LEND=<initial cells>)
//
// A chat far below the context never reaches the KV cells at the end of the cache. With LLAMA_KV_LEND the memory is
// made with fewer cells than the context (llama_n_ctx is unchanged), and the device memory the logical context would
// take beyond them (its KV, and the larger compute buffers of its larger n_kv) goes to the MoE cache. When the context
// reaches the allocated cells, the cells are saved through the state API, the MoE cache and the KV are freed, the KV is
// made again with at least twice the cells and the cells are read back, then the MoE cache is made again with what is
// left of the budget (the device bytes of cache + KV + compute buffers at init). The KV cells are copied verbatim and
// the cache contents never change the outputs, so the results are the same as without lending.
//
// on only for a target context on a single GPU with a MoE cache; off with shared compute buffers
// (LLAMA_SHARE_COMPUTE_BUFFERS), non-unified multi-stream KV, the resident KV window and memory modules other than
// llama_kv_cache / _iswa / llama_memory_hybrid / _iswa / _idx. A Gemma4 assistant (draft-mtp on gemma4) views the KV of its
// target: its memory is made again after each growth (kv_lend_remake).
// llama_memory_hybrid_idx (qwen4exp, glm5-next, kimi-k31) keeps an indexer cache beside the attention KV, on the same
// cells and slots: both are lent and grow together, cell for cell at the same indices, so the k-pool layout (which names
// cells) moves over as it is; the recurrent states keep their size and move over by pointer.
//
// Shared compute buffers stay off: the compute lent here is the difference of each context's own buffers (target, and the
// draft view of a Gemma4 assistant), measured as if they were separate. A draft sharing the target's buffers adds
// max(target, draft) to the device, not their sum, so lending the draft's difference on top of the target's would put the
// MoE cache above the planned VRAM; and a growth re-reserves the target's scheduler inside the pool the draft's graphs
// were allocated in. With a drafter ubatch of 2 the sharing saves a few MiB (5 MiB for gemma-4-26B on a 16 GB card),
// so a context that lends does not share (sched_shareable). LLAMA_SHARE_COMPUTE_BUFFERS=1 asks for the sharing: no lending then.
// LLAMA_KV_LEND_ANY_DEVICE=1 (testing aid) skips the GPU and MoE cache conditions, so the growth runs on the CPU.

static llama_kv_cache * llama_kv_lend_attn(llama_memory_i * mem) {
    if (mem == nullptr) {
        return nullptr;
    }
    const std::type_info & t = typeid(*mem);
    if (t == typeid(llama_kv_cache)) {
        return static_cast<llama_kv_cache *>(mem);
    }
    if (t == typeid(llama_kv_cache_iswa)) {
        return static_cast<llama_kv_cache_iswa *>(mem)->get_base();
    }
    if (t == typeid(llama_memory_hybrid)) {
        return static_cast<llama_memory_hybrid *>(mem)->get_mem_attn();
    }
    if (t == typeid(llama_memory_hybrid_iswa)) {
        llama_kv_cache_iswa * kv = static_cast<llama_memory_hybrid_iswa *>(mem)->get_mem_attn();
        return kv ? kv->get_base() : nullptr;
    }
    if (t == typeid(llama_memory_hybrid_idx)) {
        return static_cast<llama_memory_hybrid_idx *>(mem)->get_mem_attn();
    }
    return nullptr;
}

// the indexer cache of a llama_memory_hybrid_idx (it mirrors the attention cells and grows with them), nullptr if none
static llama_kv_cache * llama_kv_lend_idx(llama_memory_i * mem) {
    if (mem == nullptr || typeid(*mem) != typeid(llama_memory_hybrid_idx)) {
        return nullptr;
    }
    return static_cast<llama_memory_hybrid_idx *>(mem)->get_mem_idx();
}

// the caches whose cell count follows the context: the attention KV, then the indexer cache if there is one
static std::vector<llama_kv_cache *> llama_kv_lend_grown(llama_memory_i * mem) {
    std::vector<llama_kv_cache *> res;
    if (llama_kv_cache * kv = llama_kv_lend_attn(mem)) {
        res.push_back(kv);
    }
    if (llama_kv_cache * idx = llama_kv_lend_idx(mem)) {
        res.push_back(idx);
    }
    return res;
}

// the SWA cache of an iswa memory (its size does not follow the context while the cells cover it), nullptr if none
static llama_kv_cache_iswa * llama_kv_lend_iswa(llama_memory_i * mem) {
    if (mem == nullptr) {
        return nullptr;
    }
    const std::type_info & t = typeid(*mem);
    if (t == typeid(llama_kv_cache_iswa)) {
        return static_cast<llama_kv_cache_iswa *>(mem);
    }
    if (t == typeid(llama_memory_hybrid_iswa)) {
        return static_cast<llama_memory_hybrid_iswa *>(mem)->get_mem_attn();
    }
    return nullptr;
}

// a larger copy of a memory takes over the parts whose size does not change (the SWA cache, the recurrent states) as they are,
// so their cells keep their layout; false if a size differs (the caller copies those parts through the state API instead)
static bool llama_kv_lend_transplant(llama_memory_i * mem_old, llama_memory_i * mem_new) {
    const std::type_info & t = typeid(*mem_old);
    if (t != typeid(*mem_new)) {
        return false;
    }
    llama_kv_cache_iswa * iswa_old = llama_kv_lend_iswa(mem_old);
    llama_kv_cache_iswa * iswa_new = llama_kv_lend_iswa(mem_new);
    if (iswa_old && iswa_new) {
        if (iswa_old->get_swa()->get_size() != iswa_new->get_swa()->get_size()) {
            return false;
        }
        iswa_new->lend_swap_swa(*iswa_old);
    }
    if (t == typeid(llama_memory_hybrid)) {
        static_cast<llama_memory_hybrid *>(mem_new)->lend_swap_recr(*static_cast<llama_memory_hybrid *>(mem_old));
    }
    if (t == typeid(llama_memory_hybrid_iswa)) {
        static_cast<llama_memory_hybrid_iswa *>(mem_new)->lend_swap_recr(*static_cast<llama_memory_hybrid_iswa *>(mem_old));
    }
    if (t == typeid(llama_memory_hybrid_idx)) {
        auto * idx_old = llama_kv_lend_idx(mem_old);
        auto * idx_new = llama_kv_lend_idx(mem_new);
        if ((idx_old == nullptr) != (idx_new == nullptr)) {
            return false;
        }
        static_cast<llama_memory_hybrid_idx *>(mem_new)->lend_swap_state(*static_cast<llama_memory_hybrid_idx *>(mem_old));
    }
    return true;
}

static bool llama_kv_lend_any_device() {
    const char * env = getenv("LLAMA_KV_LEND_ANY_DEVICE");
    return env != nullptr && atoi(env) != 0;
}

size_t llama_context::kv_lend_dev_bytes(const llama_memory_i * mem) const {
    size_t res = 0;
    if (mem == nullptr) {
        return res;
    }
    for (const auto & [buft, size] : mem->memory_breakdown()) {
        if (!ggml_backend_buft_is_host(buft)) {
            res += size;
        }
    }
    return res;
}

size_t llama_context::kv_lend_dev_compute() const {
    size_t res = 0;
    if (!sched) {
        return res;
    }
    for (auto * b : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            res += ggml_backend_sched_get_buffer_size(sched.get(), b);
        }
    }
    return res;
}

// the free memory of the GPU, SIZE_MAX without one
size_t llama_context::kv_lend_dev_free() const {
    size_t res = SIZE_MAX;
    for (auto * b : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            size_t fr = 0;
            size_t tot = 0;
            ggml_backend_dev_memory(dev, &fr, &tot);
            res = std::min(res, fr);
        }
    }
    // for tests: a card that is full, without filling it
    static const size_t hide = [] {
        const char * e = getenv("LLAMA_KV_LEND_TEST_HIDE_MIB");
        return e != nullptr ? (size_t) std::max(0, atoi(e)) << 20 : (size_t) 0;
    }();
    return res == SIZE_MAX ? res : res - std::min(res, hide);
}

uint32_t llama_context::kv_lend_extent() const {
    llama_kv_cache * kv = llama_kv_lend_attn(memory.get());
    return kv ? kv->lend_extent() : 0;
}

// while the MoE cache is made again, the host experts stay page-locked until the new cache has locked them too
// (LLAMA_KV_LEND_KEEP_LOCKS=0: unlocked and locked again)
static std::shared_ptr<void> llama_kv_lend_hold_locks(const llama_moe_cache * cache) {
    const char * env = getenv("LLAMA_KV_LEND_KEEP_LOCKS");
    return cache != nullptr && (env == nullptr || atoi(env) != 0) ? cache->hold_host_locks() : nullptr;
}

static bool llama_kv_lend_compact() {
    const char * env = getenv("LLAMA_KV_LEND_COMPACT");
    return env != nullptr && atoi(env) != 0;
}

// LLAMA_KV_LEND_CARRY=1 (default off): a growth fills the MoE cache it makes again with the experts the old one held (the ones
// it would have evicted last first) and its ClassLRU state, instead of starting it empty; read once per process
static bool llama_kv_lend_carry() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_KV_LEND_CARRY");
        return env != nullptr && atoi(env) != 0;
    }();
    return on;
}

// LLAMA_KV_LEND_KEEP=1 (default off): a growth keeps the MoE cache (kv_lend_grow_keep); its use counts start again, as in a cache made
// again. 2: they stay
static bool llama_kv_lend_keep() {
    const char * env = getenv("LLAMA_KV_LEND_KEEP");
    return env != nullptr && atoi(env) != 0;
}

bool llama_context::kv_lend_share_blocks() {
    llama_kv_cache * kv = llama_kv_lend_attn(memory.get());
    return kv && kv->lend_share_blocks();
}

uint32_t llama_context::kv_lend_used() const {
    llama_kv_cache * kv = llama_kv_lend_attn(memory.get());
    if (kv == nullptr) {
        return 0;
    }
    return (uint32_t) std::max<int32_t>(0, kv->n_cells_used(nullptr, 0, nullptr));
}

// whether the allocated cells hold n of them: a memory that refuses all the same is not helped by a growth
// (LLAMA_KV_LEND_GROW_ANY=1: never, every refusal grows the KV, up to the whole context)
bool llama_context::kv_lend_fits(uint64_t n) const {
    const char * env = getenv("LLAMA_KV_LEND_GROW_ANY");
    return n <= kv_lend.n_phys && (env == nullptr || atoi(env) == 0);
}

static void llama_kv_lend_log_drop(ggml_log_level, const char *, void *) {}

bool llama_context::kv_lend_init(const llama_memory_params & params_mem) {
    const char * env = getenv("LLAMA_KV_LEND");
    if (env == nullptr) {
        return false;
    }
    const long long req = atoll(env);
    if (req <= 0) {
        return false;
    }
    // memory fitting measures the whole context, and only needs to know whether the launch lends (see sched_shareable)
    const bool plan_only = model.no_alloc();

    const bool any_dev = llama_kv_lend_any_device();

    int n_gpu = 0;
    for (const auto & d : model.devices) {
        const auto t = ggml_backend_dev_type(d.dev);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            n_gpu++;
        }
    }

    const uint32_t n_logical = cparams.n_ctx;
    const uint64_t want      = std::max<uint64_t>((uint64_t) req, 2ull*cparams.n_ubatch);
    uint32_t       n_phys    = (uint32_t) std::min<uint64_t>(n_logical, GGML_PAD(want, 256));

    const char * share_env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");

    const char * why = nullptr;
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
        why = "not a target context (draft / MTP context)";
    } else if (cparams.ctx_other != nullptr) {
        why = "this context reads another context";
    } else if (!cparams.causal_attn) {
        why = "non-causal attention";
    } else if (!any_dev && n_gpu != 1) {
        why = "single GPU only";
    } else if (!any_dev && cparams.moe_cache_size == 0 && !plan_only) { // the fitting also measures without the cache
        why = "no MoE cache to lend to";
    } else if (share_env != nullptr && strcmp(share_env, "1") == 0) {
        why = "shared compute buffers (LLAMA_SHARE_COMPUTE_BUFFERS=1) are not audited";
    } else if (cparams.n_seq_max > 1 && !cparams.kv_unified) {
        why = "non-unified multi-stream KV is not audited";
    } else if (cparams.n_ctx_seq != cparams.n_ctx) {
        why = "n_ctx_seq differs from n_ctx";
    } else if (cparams.kv_resident > 0) {
        why = "the resident KV window is not audited";
    } else if (!cparams.kv_offload_dir.empty()) {
        why = "the K/V are kept in a file (--kv-offload-dir)";
    } else if (n_phys >= n_logical) {
        why = "the initial cells cover the whole context";
    }

    // the logical memory without allocation: its size, and later the compute buffers at the logical size
    std::unique_ptr<llama_memory_i> mem_log;
    if (why == nullptr) {
        llama_memory_params pm_log = params_mem;
        pm_log.no_alloc = true;

        // it prints the KV sizes of the logical context: keep them out of the log
        ggml_log_callback cb = nullptr;
        void * cb_data = nullptr;
        llama_log_get(&cb, &cb_data);
        llama_log_set(llama_kv_lend_log_drop, nullptr);
        try {
            mem_log.reset(llama_kv_hot_create_memory(model, pm_log, cparams));
        } catch (const std::exception & err) {
            llama_log_set(cb, cb_data);
            LLAMA_LOG_WARN("%s: KV lend off: measuring the logical memory failed: %s\n", __func__, err.what());
            return false;
        }
        llama_log_set(cb, cb_data);

        if (llama_kv_lend_attn(mem_log.get()) == nullptr) {
            why = "this memory module is not audited (llama_kv_cache / _iswa / llama_memory_hybrid / _iswa / _idx only)";
        } else if (llama_kv_cache_iswa * iswa = llama_kv_lend_iswa(mem_log.get())) {
            // the SWA cache keeps its size and its cells across the growths (llama_kv_lend_transplant): the allocated
            // cells cover it from the start, and a full-size SWA cache (swa_full) would have to grow with the KV
            if (params_mem.swa_full) {
                why = "a full-size SWA cache (--swa-full) is not audited";
            } else {
                n_phys = std::max<uint32_t>(n_phys, GGML_PAD(iswa->get_swa()->get_size(), 256));
                if (n_phys >= n_logical) {
                    why = "the initial cells cover the whole context";
                }
            }
        }
    }

    if (plan_only) {
        kv_lend.planned = why == nullptr;
        return false;
    }

    if (why != nullptr) {
        LLAMA_LOG_INFO("%s: KV lend off: %s (LLAMA_KV_LEND=%s)\n", __func__, why, env);
        return false;
    }

    llama_cparams cp = cparams;
    cp.n_ctx     = n_phys;
    cp.n_ctx_seq = n_phys;
    cp.kv_window_n_ctx = n_logical;
    memory.reset(llama_kv_hot_create_memory(model, params_mem, cp));

    const size_t b_log  = kv_lend_dev_bytes(mem_log.get());
    const size_t b_phys = kv_lend_dev_bytes(memory.get());

    kv_lend.active     = true;
    kv_lend.n_logical  = n_logical;
    kv_lend.n_phys     = n_phys;
    kv_lend.n_init     = n_phys;
    kv_lend.lent_kv    = b_log > b_phys ? b_log - b_phys : 0;
    kv_lend.mem_params = params_mem;
    kv_lend.mem_log    = std::move(mem_log);

    if (cparams.moe_cache_size > 0) {
        cparams.moe_cache_size += kv_lend.lent_kv;
    }

    LLAMA_LOG_INFO("%s: KV lend: on, %u of %u cells allocated, %.2f MiB of device KV lent to the MoE cache "
        "(LLAMA_KV_LEND=%s; the KV grows by making it again when the context reaches the allocated cells)\n", __func__,
        n_phys, n_logical, kv_lend.lent_kv/1048576.0, env);

    return true;
}

// device compute buffers of the usual graphs (pp and tg) with the memory mem, measured without allocating
size_t llama_context::kv_lend_measure(llama_memory_i * mem) {
    const uint32_t n_seqs       = cparams.n_seq_max;
    const uint32_t n_tokens     = std::min(cparams.n_ctx, cparams.n_ubatch);
    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);
    llama_memory_context_ptr mctx = mem->init_full();
    if (!mctx) {
        throw std::runtime_error("failed to initialize the memory module");
    }
    std::vector<size_t> pp(backend_ptrs.size(), 0);
    std::vector<size_t> tg(backend_ptrs.size(), 0);
    if (!graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), true, pp.data()) ||
        !graph_reserve(n_seqs,   n_seqs, n_seqs,       mctx.get(), true, tg.data())) {
        throw std::runtime_error("failed to measure the compute buffers");
    }
    size_t res = 0;
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
        if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            res += std::max(pp[i], tg[i]);
        }
    }
    return res;
}

void llama_context::kv_lend_measure_compute() {
    if (moe_cache && kv_lend.mem_log && sched) {
        size_t c_phys = 0;
        size_t c_log  = 0;
        bool   ok     = false;
        const std::shared_ptr<void> host_locks = llama_kv_lend_hold_locks(moe_cache.get());
        try {
            c_phys = kv_lend_measure(memory.get());
            c_log  = kv_lend_measure(kv_lend.mem_log.get());
            ok = true;
        } catch (const std::exception & err) {
            LLAMA_LOG_WARN("%s: KV lend: the compute buffers at the logical size were not measured (%s), only the KV is lent\n", __func__, err.what());
        }

        // the measurements reset the scheduler: allocate the usual graphs again
        sched_need_reserve = true;
        sched_reserve();

        if (ok && c_log > c_phys + (16u << 20)) {
            kv_lend.lent_compute = (c_log - c_phys) & ~(size_t) ((1u << 20) - 1);
        }
        // LLAMA_KV_LEND_KEEP: the cache so far was only there for the measurement, in plain memory, which is allocated much faster than chunks are mapped
        if (kv_lend.lent_compute > 0 || llama_kv_lend_keep()) {
            moe_cache.reset();
            cparams.moe_cache_size += kv_lend.lent_compute;
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share, cparams.ctx_type,
                llama_kv_lend_keep());
            sched_need_reserve = true;
            sched_reserve();
        }
        if (ok) {
            LLAMA_LOG_INFO("%s: KV lend: device compute buffers %.2f MiB at %u cells, %.2f MiB at %u cells: %.2f MiB more lent to the MoE cache\n", __func__,
                c_phys/1048576.0, kv_lend.n_phys, c_log/1048576.0, kv_lend.n_logical, kv_lend.lent_compute/1048576.0);
        }
    }

    if (moe_cache && !model.no_alloc()) {
        moe_cache->warm();
    }
}

// a dependent context (a Gemma4 assistant viewing the KV of a lending target): its compute buffers at the logical size are
// measured with a view of the target's logical memory (no allocation), the difference goes to the target's MoE cache
void llama_context::kv_lend_dep_measure() {
    llama_context * src = kv_lend_src;
    if (src == nullptr || !src->kv_lend.mem_log || !src->moe_cache || !sched || !memory) {
        return;
    }
    size_t c_phys = 0;
    size_t c_log  = 0;
    bool   ok     = false;
    {
        llama_memory_params pm = kv_lend_dep_params;
        pm.mem_other = src->kv_lend.mem_log.get();
        pm.no_alloc  = true;
        ggml_log_callback cb = nullptr;
        void * cb_data = nullptr;
        llama_log_get(&cb, &cb_data);
        llama_log_set(llama_kv_lend_log_drop, nullptr);
        try {
            // the assistant's memory views llama_get_memory(ctx_other) (create_memory), so the target's logical
            // memory stands in for its memory while the view is made
            std::swap(src->memory, src->kv_lend.mem_log);
            llama_memory_ptr mem_log;
            try {
                mem_log.reset(llama_kv_hot_create_memory(model, pm, cparams));
            } catch (...) {
                std::swap(src->memory, src->kv_lend.mem_log);
                throw;
            }
            std::swap(src->memory, src->kv_lend.mem_log);
            llama_log_set(cb, cb_data);
            c_phys = kv_lend_measure(memory.get());
            c_log  = kv_lend_measure(mem_log.get());
            ok = true;
        } catch (const std::exception & err) {
            llama_log_set(cb, cb_data);
            LLAMA_LOG_WARN("%s: KV lend: the compute buffers of this draft context at the logical size were not measured (%s)\n", __func__, err.what());
        }
    }
    sched_need_reserve = true;
    sched_reserve();
    if (ok) {
        const size_t delta = c_log > c_phys + (16u << 20) ? (c_log - c_phys) & ~(size_t) ((1u << 20) - 1) : 0;
        LLAMA_LOG_INFO("%s: KV lend: draft context compute buffers %.2f MiB now, %.2f MiB at %u cells: %.2f MiB lent to the target's MoE cache\n", __func__,
            c_phys/1048576.0, c_log/1048576.0, src->kv_lend.n_logical, delta/1048576.0);
        if (delta > 0) {
            src->kv_lend_take_dep(delta);
        }
    }
}

// the MoE cache grows by delta, which the first growth gives back (the budget and the compute kept for the logical size grow alike)
void llama_context::kv_lend_take_dep(size_t delta) {
    if (!moe_cache) {
        return;
    }
    const std::shared_ptr<void> host_locks = llama_kv_lend_hold_locks(moe_cache.get());
    synchronize();
    moe_cache.reset();
    cparams.moe_cache_size += delta;
    moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share, cparams.ctx_type,
        llama_kv_lend_keep());
    sched_need_reserve = true;
    sched_reserve();
    moe_cache->warm();
    lm_buf_normal = 0;
    lm_buf_normal_dev.clear();
    for (auto & b : backend_ptrs) {
        if (llama_lm_buf_is_host(b)) {
            continue;
        }
        lm_buf_normal += ggml_backend_sched_get_buffer_size(sched.get(), b);
        lm_buf_normal_dev.emplace_back(b, ggml_backend_sched_get_compute_buffer_size(sched.get(), b));
    }
    kv_lend.lent_deps   += delta;
    kv_lend.budget      += delta;
    kv_lend.compute_max += delta;
    kv_lend.cache_made   = cparams.moe_cache_size;
    LLAMA_LOG_INFO("%s: KV lend: MoE cache %.2f MiB (+%.2f MiB from a draft context's compute buffers)\n", __func__,
        cparams.moe_cache_size/1048576.0, delta/1048576.0);
}

void llama_context::kv_lend_set_budget() {
    const size_t kv_dev = kv_lend_dev_bytes(memory.get());
    const size_t c_dev  = kv_lend_dev_compute();
    const size_t cache  = moe_cache ? cparams.moe_cache_size : 0;

    kv_lend.budget      = cache + kv_dev + c_dev;
    kv_lend.compute_max = c_dev + kv_lend.lent_compute;
    kv_lend.compute_init = c_dev;
    kv_lend.kv_init     = kv_dev;
    kv_lend.cache_made  = cache;
    kv_lend.compute_log = kv_lend.compute_max;

    LLAMA_LOG_INFO("%s: KV lend: device budget %.2f MiB = MoE cache %.2f + KV %.2f + compute %.2f MiB; "
        "the cache gives back %.2f MiB (KV) + %.2f MiB (compute) as the KV grows to %u cells\n", __func__,
        kv_lend.budget/1048576.0, cache/1048576.0, kv_dev/1048576.0, c_dev/1048576.0,
        kv_lend.lent_kv/1048576.0, kv_lend.lent_compute/1048576.0, kv_lend.n_logical);
}

// LLAMA_KV_LEND_STEP=N (default 0): the KV has a multiple of N cells after a growth, with room for N/8 more than the cells needed now;
// 0: a growth doubles the cells
static uint32_t llama_kv_lend_step_cells() {
    const char * env = getenv("LLAMA_KV_LEND_STEP");
    const long long n = env != nullptr ? atoll(env) : 0;
    return n > 0 ? (uint32_t) GGML_PAD(std::min<long long>(n, 1 << 24), 256) : 0;
}

// the step of the KV that holds `need` cells
uint32_t llama_context::kv_lend_step(uint64_t need) const {
    const uint32_t step = llama_kv_lend_step_cells();
    uint64_t n = kv_lend.n_init;
    if (step > 0) {
        n = llama_kv_lend_step_for(need, step, llama_kv_lend_reply_room(step, getenv("LLAMA_KV_LEND_REPLY_ROOM")), n);
    } else {
        while (n < need) {
            n *= 2;
        }
    }
    return (uint32_t) std::min<uint64_t>(n, kv_lend.n_logical);
}

// the device compute buffers that the budget keeps next to a KV of n_cells cells
size_t llama_context::kv_lend_compute_at(uint32_t n_cells) const {
    return llama_kv_lend_compute_at(kv_lend.compute_init, kv_lend.compute_max, kv_lend.n_init, kv_lend.n_logical, n_cells,
        llama_kv_lend_compute_mib(getenv("LLAMA_KV_LEND_COMPUTE_STEPS")));
}

// what the budget leaves the MoE cache next to a KV of n_cells cells (kv_bytes on the device): the compute buffers were measured at the
// start and at the logical size, in between they count as at the logical size (LLAMA_KV_LEND_COMPUTE_STEPS: as what they need there)
size_t llama_context::kv_lend_cache_size(uint32_t n_cells, size_t kv_bytes) const {
    const size_t c = n_cells <= kv_lend.n_init ? kv_lend.compute_init : std::max(kv_lend_compute_at(n_cells), kv_lend_dev_compute());
    return kv_lend.budget > kv_bytes + c ? kv_lend.budget - kv_bytes - c : 0;
}

// LLAMA_KV_LEND_GROW_ONCE=1 (default off): a prompt that would grow the KV two or more times grows it once, before it is read. One growth
// is left to decode(): it comes later there, and the MoE cache is larger until then
void llama_context::kv_lend_prepare(uint32_t n_tokens) {
    if (!kv_lend.active || kv_lend.broken || kv_lend.stuck || kv_lend.n_phys >= kv_lend.n_logical) {
        return;
    }
    const uint32_t step = llama_kv_lend_step_cells();
    const char * env = getenv("LLAMA_KV_LEND_GROW_ONCE");
    if (step == 0 && (env == nullptr || atoi(env) == 0)) {
        return;
    }
    const uint64_t end = (uint64_t) std::max(kv_lend_used(), kv_lend_extent()) + n_tokens;
    if (step > 0 ? !llama_kv_lend_grow_first(end, llama_kv_lend_reply_room(step, getenv("LLAMA_KV_LEND_REPLY_ROOM")), kv_lend.n_phys) : end <= 2ull*kv_lend.n_phys) {
        return;
    }
    uint64_t n_new = step > 0 ? end : kv_lend.n_phys;
    while (n_new < end && n_new < kv_lend.n_logical) {
        n_new *= 2;
    }
    if (!kv_lend_grow((uint32_t) std::min<uint64_t>(n_new, kv_lend.n_logical), "prompt")) {
        kv_lend.stuck = false; // decode() may still make a smaller step
    }
}

bool llama_context::kv_lend_grow(uint32_t need, const char * why) {
    if (!kv_lend.active) {
        return false;
    }

    const uint32_t n_old = kv_lend.n_phys;
    uint32_t       n_new = (uint32_t) std::min<uint64_t>(kv_lend.n_logical, GGML_PAD(std::max<uint64_t>(2ull*n_old, need), 256));
    if (const uint32_t step = llama_kv_lend_step_cells(); step > 0) {
        n_new = kv_lend_step(std::max<uint64_t>(need, (uint64_t) n_old + 1));
    }
    if (n_new <= n_old) {
        return false;
    }

    // a growth that failed for want of memory is not tried again for each of the smaller batches the caller falls back to
    if (kv_lend.stuck && ggml_time_us() - kv_lend.t_stuck_us < 1000000) {
        return false;
    }

    const int64_t t_start_us = ggml_time_us();

    synchronize();

    // pending shifts and copies go into the K/V before the cells are saved
    memory_update(false);
    compute_bufs_park(true); // while the MoE cache is there: it can be made again without the compute buffers being freed

    const size_t kv_old    = kv_lend_dev_bytes(memory.get());
    const size_t cache_old = std::max(moe_cache ? cparams.moe_cache_size : 0, kv_lend.cache_want);
    const bool   had_cache = cache_old > 0;
    // LLAMA_KV_LEND_CARRY: what the cache holds, taken before it is freed (host memory only: the experts are not copied)
    llama_moe_cache_carry carry;
    if (moe_cache && llama_kv_lend_carry()) {
        carry = moe_cache->carry_export();
    }

    const std::shared_ptr<void> host_locks = llama_kv_lend_hold_locks(moe_cache.get());

    // the backend allocates too (CUDA graphs, streams) and cannot go on without it: a rebuilt cache leaves this much free
    if (kv_lend.cache_want == 0) {
        kv_lend.mem_total = kv_lend_dev_total();
        const size_t free_old = kv_lend_dev_free();
        kv_lend.free_keep = free_old == SIZE_MAX ? 0 : std::min<size_t>(256u << 20, free_old/2);
    }

    const bool   compact     = llama_kv_lend_compact();
    bool         copied      = false;
    size_t       state_bytes = 0;
    size_t       cache_kept  = 0;

    // LLAMA_KV_LEND_KEEP: the MoE cache gives back only what the larger KV needs and keeps its other experts
    // 4: no memory, the cache has to be made again, 3: no memory, the KV and the cache go on as they are, 2: done, 1: the memory is made again, the MoE cache is not usable, 0: nothing has changed
    // with a KV window the cache is made again: its pool is not measured by the growth that keeps the MoE cache
    const int kept = llama_kv_lend_keep() && moe_cache && !compact && memory->window_seqs(0) == 0 ? kv_lend_grow_keep(n_new, kv_old, cache_old, copied, cache_kept) : 0;
    const bool cache_ok = kept == 2 || kept == 3;

    // 1. the MoE cache makes room
    if (!cache_ok) {
        moe_cache.reset();
    }

    // 2. the memory again, larger, with twice the cells or, if they do not fit, only the cells that are needed
    const uint32_t n_min = (uint32_t) std::min<uint64_t>(n_new, GGML_PAD(std::max<uint64_t>((uint64_t) n_old + 1, need), 256));
    bool         grown       = kept == 1 || kept == 2 || (kept == 0 && kv_lend_remake(n_new, compact, copied, state_bytes));
    if (!grown && kept == 0 && n_min < n_new) {
        n_new = n_min;
        grown = kv_lend_remake(n_new, compact, copied, state_bytes);
    }

    // 3. the MoE cache gets what is left of the budget; the compute buffers keep their size at the logical context
    const size_t kv_new = kv_lend_dev_bytes(memory.get());
    size_t cache_new = 0;
    if (cache_ok) {
        cache_new = cache_kept;
    } else if (had_cache) {
        cache_new = cache_old;
        if (grown) {
            const size_t c_keep = std::max(kv_lend_compute_at(n_new), kv_lend_dev_compute());
            cache_new = kv_lend.budget > kv_new + c_keep ? kv_lend.budget - kv_new - c_keep : 0;
            cache_new = std::min(cache_new, cache_old);
        }
    }
    bool usable = cache_ok || kv_lend_rebuild(cache_new);
    cache_new = moe_cache ? cparams.moe_cache_size : 0;
    if (usable && !cache_ok && grown && moe_cache && kv_lend_compute_at(n_new) < kv_lend.compute_max) {
        // LLAMA_KV_LEND_COMPUTE_STEPS: the buffers are allocated now. If they need more than was kept for them, the cache pays for it
        const size_t c_now = kv_lend_dev_compute();
        if (cache_new + kv_new + c_now > kv_lend.budget && kv_lend.budget > kv_new + c_now) {
            usable    = kv_lend_rebuild(kv_lend.budget - kv_new - c_now);
            cache_new = moe_cache ? cparams.moe_cache_size : 0;
        }
    }

    // after the reserve: it makes the group that borrows the compute buffer, which needs the cache still empty
    if (moe_cache && !cache_ok) {
        moe_cache->warm();
    }
    if (moe_cache && !cache_ok && !carry.groups.empty()) {
        const int64_t t_carry_us = ggml_time_us();
        size_t n_carried = 0;
        size_t n_dropped = 0;
        const size_t carried = moe_cache->carry_import(carry, n_carried, n_dropped);
        LLAMA_LOG_INFO("%s: KV lend: %zu cached experts (%.2f MiB) carried into the new MoE cache, %zu dropped, %.1f ms (LLAMA_KV_LEND_CARRY)\n",
            __func__, n_carried, carried/1048576.0, n_dropped, (ggml_time_us() - t_carry_us)/1000.0);
        carry = {};
    }

    kv_lend_note_buffers();

    const size_t c_new = kv_lend_dev_compute();
    const double t_ms  = (ggml_time_us() - t_start_us)/1000.0;
    kv_lend.stuck = !grown;
    if (!grown) {
        kv_lend.t_stuck_us = ggml_time_us();
        LLAMA_LOG_ERROR("%s: KV lend: growth failed (%s, need %u): not enough device memory for %u cells, the KV keeps its %u of %u cells, "
            "MoE cache %.2f -> %.2f MiB, %.1f ms\n", __func__, why, need, n_new, n_old, kv_lend.n_logical,
            cache_old/1048576.0, cache_new/1048576.0, t_ms);
        return false;
    }
    kv_lend.n_grow++;
    kv_lend.t_grow_ms += t_ms;
    if (kv_lend.n_req_first > 0 && kv_lend.n_req - kv_lend.n_req_first <= 1) {
        kv_lend.n_wait = 8;
    }
    kv_lend.n_req_first = 0;

    LLAMA_LOG_INFO("%s: KV lend: growth %d (%s, need %u): %u -> %u of %u cells, device KV %.2f -> %.2f MiB, "
        "MoE cache %.2f -> %.2f MiB, compute %.2f MiB, %s %.2f MiB, %.1f ms\n", __func__,
        kv_lend.n_grow, why, need, n_old, n_new, kv_lend.n_logical, kv_old/1048576.0, kv_new/1048576.0,
        cache_old/1048576.0, cache_new/1048576.0, c_new/1048576.0, copied ? "cells copied in place, KV" : "state API (packed),",
        copied ? kv_old/1048576.0 : state_bytes/1048576.0, t_ms);
    if (had_cache && cache_new + kv_new + c_new > kv_lend.budget + (16u << 20)) {
        LLAMA_LOG_WARN("%s: KV lend: device use %.2f MiB is above the budget %.2f MiB\n", __func__,
            (cache_new + kv_new + c_new)/1048576.0, kv_lend.budget/1048576.0);
    }

    return usable;
}

// the compute buffers of the draft contexts that view this KV, after it was made again: with the ones of this context, while the MoE cache
// can still give them memory (the budget counts them, see kv_lend_take_dep). Throws as sched_reserve does; the next call tries again
void llama_context::kv_lend_reserve_deps() {
    for (llama_context * d : kv_lend.deps) {
        if (!d->sched || !d->memory || !d->sched_need_reserve) {
            continue;
        }
        try {
            d->sched_reserve();
        } catch (...) {
            d->sched_need_reserve = true;
            throw;
        }
    }
}

// frees the compute buffers: the next sched_reserve allocates them again, at the size that the KV of then needs
void llama_context::kv_lend_release_compute() {
    if (!sched || sched_child || std::any_of(ctx_children.begin(), ctx_children.end(), [](const llama_context * c) { return c->sched_child; })) {
        return; // another context allocates in them
    }
    compute_bufs_park(true); // the logits rows and the expert routing of the last decode are still in them
    ggml_backend_sched_release_buffers(sched.get());
    gf_res_prev_active = nullptr;
    if (moe_cache) {
        moe_cache->borrow_invalidate();
    }
    sched_need_reserve = true;
}

// the device memory that this context can use: what it has now and what is free
size_t llama_context::kv_lend_dev_total() const {
    const size_t free = kv_lend_dev_free();
    return free == SIZE_MAX ? SIZE_MAX :
        free + kv_lend_dev_bytes(memory.get()) + kv_lend_dev_compute() + (moe_cache ? moe_cache->device_size() : 0);
}

// whether another program took a part of it since the start of this growth or way back (or since the MoE cache had its size). A small part
// does not count: the cache makes room for that
bool llama_context::kv_lend_short() const {
    return kv_lend_dev_total() < kv_lend.mem_total - kv_lend.mem_total/128;
}

// the compute buffers again after kv_lend_release_compute(), need bytes on the device. Another program may have taken their memory by now:
// then the MoE cache, which still holds some, gives up slots for them where it is. false: no room, or a cache that has to be made again
bool llama_context::kv_lend_compute_back(size_t need) {
    for (int i = 0; ; ++i) {
        try {
            sched_need_reserve = true;
            sched_reserve();
            kv_lend_reserve_deps();
            return !moe_cache->resize_lost();
        } catch (const std::exception & err) {
            LLAMA_LOG_WARN("%s: KV lend: no memory for the compute buffers next to the kept MoE cache: %s\n", __func__, err.what());
            kv_lend_release_compute(); // the part of them that was allocated
            sched_need_reserve = true;
        }
        if (!kv_lend_short()) {
            return false; // nobody took it: a cache that is made again leaves room for them
        }
        const size_t dev  = moe_cache->device_size();
        const size_t free = kv_lend_dev_free();
        const size_t want = need + need/16 + kv_lend.free_keep;
        const size_t give = std::max(want > free ? want - free : 0, need << i); // more each time: what comes free may be taken again
        size_t n = 0;
        if (i == 4 || moe_cache->resize_lost() || dev <= give || !moe_cache->resize(dev - give, n, n)) {
            return false;
        }
        cparams.moe_cache_size = dev - give;
    }
}

// the usual size of the compute buffers, for the layer-major prompts
void llama_context::kv_lend_note_buffers() {
    lm_buf_normal = 0;
    lm_buf_normal_dev.clear();
    for (auto & b : backend_ptrs) {
        if (llama_lm_buf_is_host(b)) {
            continue;
        }
        lm_buf_normal += ggml_backend_sched_get_buffer_size(sched.get(), b);
        lm_buf_normal_dev.emplace_back(b, ggml_backend_sched_get_compute_buffer_size(sched.get(), b));
    }
}

// LLAMA_KV_LEND_SHRINK=N (default 0: off; with LLAMA_KV_LEND_KEEP=1): the way back. Between two requests the KV goes back to the step that
// the next prompt needs, and the MoE cache gets the memory. The N requests before must have ended within that step too, so that a long chat
// and a short one that take turns do not pay for a growth each time. The cells in use keep their index: if one of them is behind the new
// end, the KV stays as it is until the next request.
// LLAMA_KV_LEND_SHRINK_FIRST=1 (default off): a request that fits in half of the cells does not wait for the ones before it. If the KV has
// to grow again before the second request after it, the following eight wait: a long chat and a short one that take turns pay for this once.
void llama_context::kv_lend_trim(uint32_t n_tokens) {
    if (!kv_lend.active) {
        return;
    }
    const uint64_t need = (uint64_t) std::max(kv_lend_used(), kv_lend_extent()) + n_tokens;
    const char * env = getenv("LLAMA_KV_LEND_SHRINK");
    const size_t n_hold = env != nullptr ? std::clamp(atoi(env), 0, 64) : 0;
    const char * env_first = getenv("LLAMA_KV_LEND_SHRINK_FIRST");
    kv_lend.n_req++;
    const bool wait = kv_lend.n_wait > 0;
    kv_lend.n_wait -= wait;
    auto & before = kv_lend.reach_before;
    before.push_back(kv_lend.reach);
    before.erase(before.begin(), before.end() - std::min(n_hold, before.size()));
    kv_lend.reach = (uint32_t) std::min<uint64_t>(need, UINT32_MAX);
    if (n_hold == 0 || kv_lend.n_phys <= kv_lend.n_init || (!moe_cache && kv_lend.cache_want == 0)) {
        return;
    }
    const uint32_t hold = *std::max_element(before.begin(), before.end());
    uint32_t n_new = kv_lend_step(std::max<uint64_t>(need, hold));
    const uint32_t n_need = kv_lend_step(need);
    const bool     first  = env_first != nullptr && atoi(env_first) != 0 && !wait && n_need < n_new && 2ull*n_need <= kv_lend.n_phys;
    if (first) {
        n_new = n_need;
    }
    if (n_new >= kv_lend.n_phys || (n_new > kv_lend.n_init && (uint64_t) n_new + 2ull*llama_kv_lend_step_cells() > kv_lend.n_phys)) {
        return;
    }
    if (kv_lend_shrink(n_new, (uint32_t) need) && first) {
        kv_lend.n_req_first = kv_lend.n_req;
    }
}

// the time after a try that got less memory than it asked for
static int64_t llama_kv_lend_wait_us() {
    const char * env = getenv("LLAMA_KV_LEND_CACHE_RETRY_S");
    return 1000000ll*(env != nullptr ? std::max(0, atoi(env)) : 30);
}

// After a growth that failed for want of memory the MoE cache is as small as the free memory was then, and only the next growth made it
// larger again. Between two requests it gets back its size, or what fits of it once that is a real gain (LLAMA_KV_LEND_CACHE_RETRY=0: off;
// LLAMA_KV_LEND_CACHE_RETRY_S: seconds after a try that got less than it asked for, default 30)
void llama_context::kv_lend_cache_retry() {
    const char * env = getenv("LLAMA_KV_LEND_CACHE_RETRY");
    if (!kv_lend.active || kv_lend.cache_want == 0 || kv_lend.broken || (env != nullptr && atoi(env) == 0)) {
        return;
    }
    const size_t want      = kv_lend.cache_want;
    const size_t cache_old = moe_cache ? cparams.moe_cache_size : 0;
    const size_t free_old  = kv_lend_dev_free();
    size_t size = want;
    if (free_old != SIZE_MAX) {
        size = std::min(want, cache_old + free_old - std::min(cache_old + free_old, kv_lend.free_keep));
    }
    if (size < want && (size < want/4 || size < 2*cache_old)) {
        return;
    }
    // a try that did not get what the free memory promised is not made again at once: each one empties the cache
    const int64_t t_start_us = ggml_time_us();
    if (kv_lend.t_retry_us != 0 && t_start_us - kv_lend.t_retry_us < llama_kv_lend_wait_us()) {
        return;
    }

    synchronize();
    {
        const std::shared_ptr<void> host_locks = llama_kv_lend_hold_locks(moe_cache.get());
        kv_lend_rebuild(size);
    }
    if (moe_cache) {
        moe_cache->warm();
    }
    kv_lend_note_buffers();

    const size_t cache_new = moe_cache ? cparams.moe_cache_size : 0;
    kv_lend.t_retry_us = cache_new < size ? ggml_time_us() : 0;
    kv_lend.cache_want = cache_new < want ? want : 0;
    kv_lend.stuck      = kv_lend.stuck && cache_new < want;
    LLAMA_LOG_INFO("%s: KV lend: there is device memory again, MoE cache %.2f -> %.2f of %.2f MiB, %.1f ms\n", __func__,
        cache_old/1048576.0, cache_new/1048576.0, want/1048576.0, (ggml_time_us() - t_start_us)/1000.0);
}

bool llama_context::kv_lend_shrink(uint32_t n_new, uint32_t need) {
    static bool logged = false;
    // a cache that a growth made again has no room for more slots than it was made with: it is made again too
    const size_t kv_now  = kv_lend_dev_bytes(memory.get());
    const size_t kv_step = (size_t) ((double) (kv_now - std::min(kv_now, kv_lend.kv_init))*(n_new - kv_lend.n_init)/(kv_lend.n_phys - kv_lend.n_init));
    const size_t want    = kv_lend_cache_size(n_new, kv_lend.kv_init + kv_step);
    const bool   lost    = !moe_cache || kv_lend.broken || kv_lend.cache_want > kv_lend.cache_made || want > kv_lend.cache_made + kv_lend.cache_made/32 ||
        (kv_lend.cache_want != 0 && !kv_lend_short()); // a cache that gave slots away for another program, which is gone
    if (!llama_kv_lend_keep() || (!lost && !moe_cache->resizable())) {
        if (!logged) {
            logged = true;
            LLAMA_LOG_WARN("%s: KV lend: LLAMA_KV_LEND_SHRINK has no effect: %s\n", __func__,
                llama_kv_lend_keep() ? "the device does not map its memory in chunks" : "it needs LLAMA_KV_LEND_KEEP=1");
        }
        return false;
    }
    const int64_t t_start_us = ggml_time_us();
    if (!lost && kv_lend.cache_want != 0 && kv_lend.t_retry_us != 0 && t_start_us - kv_lend.t_retry_us < llama_kv_lend_wait_us()) {
        return false; // another program had the memory a moment ago: each try costs a part of the cache
    }

    synchronize();
    memory_update(false);
    if (kv_lend_extent() > n_new) {
        return false;
    }
    compute_bufs_park(true); // as in kv_lend_grow

    if (kv_lend.cache_want == 0) {
        kv_lend.mem_total = kv_lend_dev_total();
    }
    const uint32_t n_old     = kv_lend.n_phys;
    const size_t   kv_old    = kv_now;
    const size_t   cache_old = moe_cache ? cparams.moe_cache_size : 0;
    bool   copied    = false;
    size_t cache_new = 0;

    // a draft context that views this KV: its next graph allocates its compute buffers again, for the smaller KV
    for (llama_context * d : kv_lend.deps) {
        d->synchronize();
        d->kv_lend_release_compute();
    }

    size_t rejected = 0;
    int res = 0;
    llama_moe_cache_carry carry; // both as in kv_lend_grow
    const std::shared_ptr<void> host_locks = llama_kv_lend_hold_locks(moe_cache.get());
    if (lost) {
        if (moe_cache && llama_kv_lend_carry()) {
            carry = moe_cache->carry_export();
        }
        moe_cache.reset();
        size_t state_bytes = 0;
        // as before if the KV did not shrink: the cache gets the size that it had
        res = 1;
        if (!kv_lend_remake(n_new, false, copied, state_bytes)) {
            LLAMA_LOG_WARN("%s: KV lend: the KV keeps its %u cells\n", __func__, n_old);
        }
        // the smaller KV needs less, but not while another program takes what comes free: then they could not be allocated again
        if (!kv_lend_short()) {
            kv_lend_release_compute();
        }
    } else {
        res = kv_lend_grow_keep(n_new, kv_old, std::max(cache_old, kv_lend.cache_want), copied, cache_new, &rejected);
    }
    if (res == 3) {
        kv_lend.t_retry_us = kv_lend.cache_want != 0 ? ggml_time_us() : kv_lend.t_retry_us;
        kv_lend_note_buffers();
        return false;
    }
    if (res == 0) {
        try {
            sched_reserve(); // the compute buffers are free
            kv_lend_reserve_deps();
            return false;
        } catch (const std::exception & err) { // another program took their memory: a smaller cache makes room for them
            LLAMA_LOG_WARN("%s: KV lend: no memory for the compute buffers: %s\n", __func__, err.what());
            res = 1;
        }
    }
    if (res == 1) {
        // the cache next to the smaller KV has to be made again
        cache_new = kv_lend_cache_size(kv_lend.n_phys, kv_lend_dev_bytes(memory.get()));
        moe_cache.reset();
        if (kv_lend_rebuild(cache_new, rejected) && moe_cache) {
            moe_cache->warm();
            if (!carry.groups.empty()) {
                size_t n_carried = 0;
                size_t n_dropped = 0;
                moe_cache->carry_import(carry, n_carried, n_dropped);
            }
        }
    }
    kv_lend_note_buffers();
    kv_lend.stuck = false;
    kv_lend.n_shrink++;

    LLAMA_LOG_INFO("%s: KV lend: shrink %d (need %u): %u -> %u of %u cells, device KV %.2f -> %.2f MiB, MoE cache %.2f -> %.2f MiB, compute %.2f MiB, "
        "%s%.1f ms\n", __func__, kv_lend.n_shrink, need, n_old, kv_lend.n_phys, kv_lend.n_logical,
        kv_old/1048576.0, kv_lend_dev_bytes(memory.get())/1048576.0, cache_old/1048576.0, cparams.moe_cache_size/1048576.0, kv_lend_dev_compute()/1048576.0,
        res == 1 ? "the cache is made again, " : "", (ggml_time_us() - t_start_us)/1000.0);
    return true;
}

// LLAMA_KV_LEND_KEEP=1: a growth that keeps the MoE cache. The cache unmaps the ends of its banks (llama_moe_cache::resize), the KV
// is made again in the memory that comes free, and the compute buffers are reserved again; no expert goes over the bus. The old KV
// stays until its cells are copied: what the free memory does not cover of the new one beside it comes from the cache for that
// moment and goes back to it after (empty slots). The sizes at the end are those of a growth that makes the cache again.
// kv_lend_shrink() goes the other way through the same steps: n_new is less than the cells now, and the cache is larger at the end.
// Another program can take what comes free: if the KV cannot be made, the cache goes on with the slots that it still has (its size comes back
// in kv_lend_cache_retry), and gives up some of them for the compute buffers if it must.
// returns 4: no memory, the KV has its old size, the cache has to be made again; 3: no memory, the KV has its old size, the cache may be
// smaller; 2: done; 1: the KV has its new size, the cache has to be made again; 0: nothing has changed, the caller grows by making the cache
// again (a device without chunk-mapped memory, a cache that would get too few slots)
int llama_context::kv_lend_grow_keep(uint32_t n_new, size_t kv_old, size_t cache_old, bool & copied, size_t & cache_new, size_t * rejected) {
    if (!moe_cache->resizable() || kv_lend.broken || kv_lend.cache_want > kv_lend.cache_made) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            LLAMA_LOG_WARN("%s: KV lend: LLAMA_KV_LEND_KEEP has no effect on this growth: %s, the MoE cache is made again\n", __func__,
                moe_cache->resizable() ? "the MoE cache is not at its size" : "the device does not map its memory in chunks");
        }
        return 0;
    }
    lm_kept_drop();
    if (moe_cache->prompt_loaned() && !moe_cache->prompt_return()) {
        return 0;
    }

    const int64_t t0       = ggml_time_us();
    const size_t  free_old = kv_lend_dev_free();

    // the device bytes of the new memory, measured without allocating it, and the part of them that is not allocated a second time
    size_t kv_new = 0;
    size_t kv_swa = 0;
    {
        llama_memory_params pm = kv_lend.mem_params;
        pm.no_alloc = true;
        llama_cparams cp = cparams;
        cp.n_ctx     = n_new;
        cp.n_ctx_seq = n_new;
        ggml_log_callback cb = nullptr;
        void * cb_data = nullptr;
        llama_log_get(&cb, &cb_data);
        llama_log_set(llama_kv_lend_log_drop, nullptr);
        try {
            llama_kv_seq_resident_scope seq_res_scope(cparams.n_seq_resident);  // [TAG_KVU_RESIDENT] as the memory kv_lend_remake() makes
            std::unique_ptr<llama_memory_i> mem(llama_kv_hot_create_memory(model, pm, cp));
            kv_new = kv_lend_dev_bytes(mem.get());
            if (llama_kv_cache_iswa * iswa = llama_kv_lend_iswa(mem.get())) {
                kv_swa = kv_lend_dev_bytes(iswa->get_swa());
            }
        } catch (const std::exception &) {
            kv_new = 0;
        }
        llama_log_set(cb, cb_data);
    }

    // the cache at the end: as in kv_lend_grow
    const bool shrink = n_new < kv_lend.n_phys;
    cache_new = kv_lend_cache_size(n_new, kv_new);
    if (!shrink) {
        cache_new = std::min(cache_old, cache_new);
    }
    if (kv_new == 0 || cache_new == 0) {
        return 0;
    }

    // the cache while both memories are allocated: the compute buffers make room for that, they are allocated again for the new size below.
    // On the way back the KV is small, and nothing has to be risked for it: they stay until it is there
    const size_t c_old     = kv_lend_dev_compute();
    const size_t cache_now = cparams.moe_cache_size;
    if (!shrink) {
        kv_lend_release_compute();
    }
    const size_t kv_add = kv_new - std::min(kv_new, kv_swa);
    const size_t margin = kv_add/32; // the allocations are rounded up
    const size_t free0  = kv_lend_dev_free();
    const size_t spare  = free0 == SIZE_MAX || free0 <= kv_lend.free_keep ? 0 : free0 - kv_lend.free_keep;
    const size_t give   = kv_add + margin > spare ? kv_add + margin - spare : 0;
    const size_t cache_dev = moe_cache->device_size(); // less than cache_old if the cache holds every expert
    size_t cache_tmp = std::min(shrink ? cache_dev : cache_new, cache_dev > give ? cache_dev - give : 0);

    size_t n_moved   = 0;
    size_t n_dropped = 0;
    const size_t n_cached = moe_cache->n_cached();
    if (cache_tmp == 0 || (!(shrink && give == 0) && !moe_cache->resize(cache_tmp, n_moved, n_dropped))) {
        LLAMA_LOG_WARN("%s: KV lend: a MoE cache of %.2f MiB cannot be kept, it is made again\n", __func__, cache_tmp/1048576.0);
        // another program is there: the compute buffers first, the memory of the cache comes free next
        return !kv_lend_short() || kv_lend_compute_back(c_old) ? 0 : shrink ? 1 : 4;
    }
    if (moe_cache->resize_lost()) {
        const bool safe = !kv_lend_short() || kv_lend_compute_back(c_old) || kv_lend_dev_compute() > 0;
        return shrink ? 1 : safe ? 0 : 4; // a growth goes on without the cache, the way back makes it again
    }
    const int64_t t1 = ggml_time_us();

    size_t state_bytes = 0;
    cparams.moe_cache_size = cache_tmp;
    bool made = kv_lend_remake(n_new, false, copied, state_bytes);
    if (!made && !shrink && !kv_lend_short()) {
        return 0;
    }
    if (!made && !shrink) {
        // another program has a part of the memory: once more, with what is missing now
        const size_t free = kv_lend_dev_free();
        const size_t dev  = moe_cache->device_size();
        const size_t want = kv_add + margin + kv_lend.free_keep;
        const size_t miss = want > free ? want - free : 0;
        size_t n = 0;
        if (miss == 0 || (dev > miss && moe_cache->resize(dev - miss, n, n) && !moe_cache->resize_lost())) {
            cache_tmp = miss == 0 ? cache_tmp : dev - miss;
            cparams.moe_cache_size = cache_tmp;
            made = kv_lend_remake(n_new, false, copied, state_bytes);
        }
    }
    if (!made) {
        if (!kv_lend_compute_back(c_old)) {
            return shrink ? 1 : 4;
        }
        const size_t dev  = moe_cache->device_size();
        const size_t free = kv_lend_dev_free();
        size_t n = 0;
        if (dev >= cache_dev) {
            cparams.moe_cache_size = cache_now;
        } else if (free >= cache_dev - dev + kv_lend.free_keep && moe_cache->resize(cache_now, n, n)) {
            cparams.moe_cache_size = cache_now;
            if (!kv_lend_compute_back(c_old)) {
                return shrink ? 1 : 4;
            }
        }
        cache_new = cparams.moe_cache_size;
        kv_lend.cache_want = cache_new < cache_old ? cache_old : 0;
        return 3;
    }
    const int64_t t2 = ggml_time_us();

    // the old KV is free now
    if (shrink) {
        kv_lend_release_compute();
    }
    size_t cache_full = cache_new;
    if (cache_tmp < cache_new) {
        size_t n = 0;
        if (!moe_cache->resize(cache_new, n, n)) {
            cache_new = cache_tmp;
        }
    }
    cparams.moe_cache_size = cache_new;

    if (!kv_lend_compute_back(std::max(c_old, kv_lend_compute_at(n_new)))) {
        return 1;
    }
    cache_new = cparams.moe_cache_size;
    try {
        // a draft context that allocates in the compute buffers keeps them at the larger size
        const size_t c_now = kv_lend_dev_compute();
        if ((shrink || kv_lend_compute_at(n_new) < kv_lend.compute_max) &&
                cache_new + kv_new + c_now > kv_lend.budget + (1u << 20) && kv_lend.budget > kv_new + c_now) {
            size_t n = 0;
            const size_t less = kv_lend.budget - kv_new - c_now;
            if (moe_cache->resize(std::min(less, moe_cache->device_size()), n, n)) {
                cparams.moe_cache_size = cache_new = cache_full = less;
                sched_need_reserve = true;
                sched_reserve();
            }
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("%s: KV lend: no memory for the compute buffers next to the kept MoE cache: %s\n", __func__, err.what());
        return 1;
    }
    if (moe_cache->resize_lost()) {
        return 1;
    }
    const size_t free1 = kv_lend_dev_free();
    if (free1 < kv_lend.free_keep) {
        // On a full Windows CUDA card the next rebuild can map the same banks
        // again, see zero free again, then tear them all down a second time.
        static const bool skip = [] {
            const char * e = getenv("LLAMA_KV_LEND_SKIP_REFUSED");
            return e && strcmp(e, "1") == 0;
        }();
        if (skip && rejected && shrink && free1 == 0 && kv_lend.free_keep == (256u << 20) &&
                !lm_prompt_lend && model.n_devices() == 1 && model.devices[0].dev &&
                cache_new == cache_full && cache_new == kv_lend.cache_made) {
            const auto reg = ggml_backend_dev_backend_reg(model.devices[0].dev);
            if (reg && strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 && moe_cache->device_size() + (32u << 20) >= cache_new) {
                *rejected = cache_new;
            }
        }
        LLAMA_LOG_WARN("%s: KV lend: the kept MoE cache leaves only %.2f MiB of device memory free, %.2f MiB are kept: it is made again\n", __func__,
            free1/1048576.0, kv_lend.free_keep/1048576.0);
        return 1;
    }

    LLAMA_LOG_INFO("%s: KV lend: MoE cache kept (LLAMA_KV_LEND_KEEP): %zu of %zu experts stay, %zu moved on the device, %.2f MiB lent back for a moment, "
        "%.2f -> %.2f MiB free, %.1f ms cache + %.1f ms KV + %.1f ms reserve\n", __func__, moe_cache->n_cached(), n_cached, n_moved,
        (cache_new - std::min(cache_new, cache_tmp))/1048576.0, free_old == SIZE_MAX ? 0 : free_old/1048576.0, free1 == SIZE_MAX ? 0 : free1/1048576.0,
        (t1 - t0)/1000.0, (t2 - t1)/1000.0, (ggml_time_us() - t2)/1000.0);
    GGML_UNUSED(kv_old);
    kv_lend.cache_want = cache_new < cache_full ? cache_full : 0;

    return 2;
}

// makes the memory again with n_new cells and moves everything over; false if there is no memory for it: then nothing has changed
bool llama_context::kv_lend_remake(uint32_t n_new, bool compact, bool & copied, size_t & state_bytes) {
    // the attention KV that grows is copied cell for cell into the larger one (llama_kv_cache::lend_copy_from), which
    // keeps the cell layout of an unlent cache; LLAMA_KV_LEND_COMPACT=1 (or a cache the copy does not handle) goes
    // through the state API instead: it saves the cells and their K/V to host memory and reads them back
    // packed from cell 0, a layout that changes the order of the attention sums on some backends (CUDA)
    // the SWA cache and the recurrent states keep their size and move over as they are
    // an indexer cache (llama_memory_hybrid_idx) is copied with the attention KV, both in place or both packed; packed,
    // it takes the cells the attention KV was read into, and every k-pool is grouped and pooled again
    llama_cparams cp = cparams;
    cp.n_ctx     = n_new;
    cp.n_ctx_seq = n_new;
    cp.kv_window_n_ctx = kv_lend.n_logical;

    llama_memory_ptr              mem_new;
    std::vector<llama_memory_ptr> views;
    std::vector<std::pair<llama_kv_cache *, llama_kv_cells_vec>> cells;
    bool moved = false;

    // the views of the dependents share the cells of the attention caches and reset them when they are made: keep the cells
    auto cells_back = [&cells]() {
        for (auto & [kv, c] : cells) {
            kv->lend_set_cells(c);
        }
        cells.clear();
    };

    try {
        // the old memory stays until the new one is complete
        llama_memory_params pm_new = kv_lend.mem_params;
        pm_new.swa_moves = llama_kv_lend_keep(); // llama_kv_lend_transplant
        {
            // [TAG_KVU_RESIDENT] the SWA windows and state rows stay sized for the resident sequences, or the sizes differ from the old memory's
            llama_kv_seq_resident_scope seq_res_scope(cparams.n_seq_resident);
            mem_new.reset(llama_kv_hot_create_memory(model, pm_new, cp));
        }

        const auto kv_src = llama_kv_lend_grown(memory.get());
        const auto kv_dst = llama_kv_lend_grown(mem_new.get());
        copied = !compact && kv_src.size() == kv_dst.size();
        for (size_t i = 0; copied && i < kv_dst.size(); ++i) {
            copied = kv_dst[i]->lend_can_copy_from(*kv_src[i]);
        }
        std::vector<uint8_t> state;
        if (!copied) {
            llama_io_write_dummy io_size(false);
            for (llama_kv_cache * kv : kv_src) {
                kv->state_write(io_size);
            }
            state.resize(io_size.n_bytes());
            llama_io_write_host io(state.data(), state.size());
            for (llama_kv_cache * kv : kv_src) {
                kv->state_write(io);
            }
        }
        state_bytes = state.size();

        if (!llama_kv_lend_transplant(memory.get(), mem_new.get())) {
            GGML_ABORT("KV lend: the parts of the memory that keep their size changed size (%u -> %u cells)", kv_lend.n_phys, n_new);
        }
        moved = true;

        if (copied) {
            for (size_t i = 0; i < kv_dst.size(); ++i) {
                if (!kv_dst[i]->lend_copy_from(*kv_src[i])) {
                    GGML_ABORT("KV lend: the in-place copy of cache %zu failed after its check passed", i);
                }
            }
        } else {
            llama_io_read_host io(state.data(), state.size());
            // the indexer adopts the cells the attention KV was read into, see llama_memory_hybrid_idx::state_read
            llama_kv_cache::slot_info_vec_t sinfos;
            kv_dst[0]->state_read_sinfo(io, -1, 0, kv_dst.size() > 1 ? &sinfos : nullptr, nullptr);
            if (kv_dst.size() > 1) {
                kv_dst[1]->state_read_sinfo(io, -1, 0, nullptr, &sinfos);
                static_cast<llama_memory_hybrid_idx *>(mem_new.get())->lend_stale_all();
            }
        }

        if (!kv_lend.deps.empty()) {
            llama_kv_cache_iswa * iswa = llama_kv_lend_iswa(mem_new.get());
            for (llama_kv_cache * kv : { iswa ? iswa->get_base() : llama_kv_lend_attn(mem_new.get()), iswa ? iswa->get_swa() : nullptr }) {
                if (kv != nullptr) {
                    cells.emplace_back(kv, kv->lend_cells());
                }
            }
            // a view is made of llama_get_memory(ctx_other) (create_memory): the new memory stands in for the old one meanwhile
            std::swap(memory, mem_new);
            try {
                for (llama_context * d : kv_lend.deps) {
                    llama_memory_params pm = d->kv_lend_dep_params;
                    pm.mem_other = memory.get();
                    views.emplace_back(llama_kv_hot_create_memory(d->model, pm, d->cparams));
                }
            } catch (...) {
                std::swap(memory, mem_new);
                throw;
            }
            std::swap(memory, mem_new);
            cells_back();
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("%s: KV lend: %u cells: %s\n", __func__, n_new, err.what());
        cells_back();
        if (moved) {
            llama_kv_lend_transplant(mem_new.get(), memory.get());
        }
        return false;
    }

    // the views go before the memory they view
    for (size_t i = 0; i < views.size(); ++i) {
        llama_context * d = kv_lend.deps[i];
        d->memory = std::move(views[i]);
        d->mem_epoch++;
        d->sched_need_reserve = true;
    }
    memory = std::move(mem_new);
    mem_epoch++;
    kv_lend.n_phys = n_new;

    return true;
}

// the MoE cache and the compute buffers for the memory as it is now; with too little free device memory the cache gets smaller until both fit
// false if nothing fits: then decode() refuses to run, and the next growth or decode tries again
bool llama_context::kv_lend_rebuild(size_t cache_size, size_t rejected) {
    const bool required = llama_moe_cache::required(model);

    kv_lend.broken     = false;
    kv_lend.cache_want = 0;

    // the compute buffers are gone and another program takes memory: they go first, before a new cache that may lose the race for what is free
    moe_cache.reset();
    if (!required && kv_lend_dev_compute() == 0 && kv_lend_short()) {
        const bool lm = lm_enabled;
        lm_enabled             = false;
        cparams.moe_cache_size = 0;
        try {
            sched_need_reserve = true;
            sched_reserve();
        } catch (const std::exception & err) {
            LLAMA_LOG_WARN("%s: KV lend: no memory for the compute buffers without a MoE cache: %s\n", __func__, err.what());
            sched_need_reserve = true;
        }
        lm_enabled = lm;
    }

    const size_t first = rejected ? llama_kv_lend_rebuild_first(cache_size, rejected, kv_lend_dev_free()) : cache_size;
    if (first < cache_size) {
        LLAMA_LOG_INFO("%s: KV lend: skipped duplicate %.2f MiB cache, retrying at %.2f MiB (LLAMA_KV_LEND_SKIP_REFUSED)\n",
                __func__, cache_size/1048576.0, first/1048576.0);
    }
    for (size_t size = first; ; ) {
        moe_cache.reset();
        const char * what = "the MoE cache";
        try {
            if (size > 0) {
                moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, size, cparams.moe_cache_cpu_share, cparams.ctx_type,
                    llama_kv_lend_keep());
            } else if (required) {
                throw std::runtime_error("the experts that are not in host memory need it");
            }
            cparams.moe_cache_size = size;
            kv_lend.cache_made     = size;
            if (cache_size > 0 && !moe_cache && lm_enabled) {
                lm_enabled     = false;
                kv_lend.lm_off = true;
            } else if (moe_cache && kv_lend.lm_off) {
                lm_enabled     = true;
                kv_lend.lm_off = false;
            }
            what = "the compute buffers";
            sched_need_reserve = true;
            sched_reserve();
            what = "the compute buffers of a draft context";
            kv_lend_reserve_deps();
            const size_t free_now  = kv_lend_dev_free();
            const size_t free_keep = size < cache_size ? std::max<size_t>(kv_lend.free_keep, 128u << 20) : kv_lend.free_keep;
            if (size == 0 || free_now >= free_keep) {
                if (size < cache_size) {
                    kv_lend.cache_want = cache_size;
                }
                return true;
            }
            LLAMA_LOG_WARN("%s: KV lend: a MoE cache of %.2f MiB leaves only %.2f MiB of device memory free, %.2f MiB are kept\n", __func__,
                size/1048576.0, free_now/1048576.0, free_keep/1048576.0);
            // a one-pass prompt holds up to 512 MiB of h_nextn rows here: often a few MiB are missing, not a quarter of the cache
            const size_t step = free_keep - free_now + (64u << 20);
            if (lm_prompt_lend && step < size/4) {
                size -= step;
                continue;
            }
        } catch (const std::exception & err) {
            LLAMA_LOG_WARN("%s: KV lend: no memory for %s next to a MoE cache of %.2f MiB: %s\n", __func__, what, size/1048576.0, err.what());
            sched_need_reserve = true;
        }
        if (size == 0) {
            break;
        }
        size = size > (64u << 20) ? size/4*3 : 0;
    }

    moe_cache.reset();
    kv_lend.cache_want = cache_size;
    kv_lend.broken     = true;

    return false;
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        // only MTP graphs read the restricted draft head, so a fit sharing the weights with the target still counts it
        for (const auto & [buft, size] : model.draft_head_memory()) {
            ret[buft].context += size;
        }
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else if (!sched_child) {
        // the compute buffers shared with the parent context are counted by the parent
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (!sched_slots_own_bufs()) {
                continue;
            }
            for (const auto & slot : sched_slots) {
                if (slot.sched) {
                    ret[buft].compute += ggml_backend_sched_get_buffer_size(slot.sched.get(), backend);
                }
            }
        }
    }
    return ret;
}

llama_test_moe_cache_borrow_info llama_context::moe_cache_borrow_info(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_info(dev) : llama_test_moe_cache_borrow_info{};
}

size_t llama_context::moe_cache_borrow_size(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_size(dev) : 0;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // training keeps F32 activations, set before the reserve below
    if (cparams.act_type_req != GGML_TYPE_F32) {
        LLAMA_LOG_WARN("%s: act_type = %s is not used, training is not supported - using f32\n", __func__, ggml_type_name(cparams.act_type_req));
        cparams.act_type_req = GGML_TYPE_F32;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            moe_cache_ids.clear();
            lm_kept_drop();
            if (moe_cache && moe_cache->prompt_loaned()) {
                moe_cache->prompt_return();
            }
            auto * gf = model.build_graph(gparams);
            prefetch_n_tokens = ubatch.n_tokens;

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            // like process_ubatch: the device lookups of small ubatches need the slot map state on the device
            if (moe_cache) {
                moe_cache->prepare(ubatch.n_tokens);
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.type_act                    =*/ GGML_TYPE_F32,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.n_ubatch_stride             =*/ 0,
        /*.kv_resident                 =*/ 0,
        /*.kv_window                   =*/ -1,
        /*.kv_sinks                    =*/ 4,
        /*.kv_window_slots             =*/ 2,
        /*.type_kv_window              =*/ GGML_TYPE_Q8_0,
        /*.kv_offload_dir              =*/ nullptr,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
        /*.n_seq_resident              =*/ 0,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    // quantized V forces the dense path, which transposes V - invalid for a block-quantized tensor
    if (model->arch == LLM_ARCH_INKLING && ggml_is_quantized(params.type_v)) {
        LLAMA_LOG_ERROR("%s: model does not support a quantized V cache (%s)\n",
            __func__, ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM_LOOP ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.type_act != GGML_TYPE_F32 && params.type_act != GGML_TYPE_BF16) {
        LLAMA_LOG_ERROR("%s: activation type %d is not supported, use f32 or bf16\n", __func__, (int) params.type_act);
        return nullptr;
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

void llama_kv_lend_prepare(llama_context * ctx, uint32_t n_tokens) {
    ctx->kv_lend_prepare(n_tokens);
}

void llama_kv_lend_trim(llama_context * ctx, uint32_t n_tokens) {
    ctx->kv_lend_trim(n_tokens);
    ctx->kv_lend_cache_retry();
}

void llama_set_ubatch_cut(llama_context * ctx, llama_seq_id seq_id, llama_pos pos) {
    ctx->set_ubatch_cut(seq_id, pos);
}

bool llama_layer_major_prompts(const llama_context * ctx) {
    return ctx->layer_major_prompts();
}

size_t llama_context::moe_cache_idle_fill(size_t max_bytes) {
    std::lock_guard<std::mutex> lock(compute_mtx);
    return moe_cache ? moe_cache->idle_fill(max_bytes) : 0;
}

size_t llama_moe_cache_idle_fill(llama_context * ctx, size_t max_bytes) {
    return ctx->moe_cache_idle_fill(max_bytes);
}

void llama_set_prompt_window(llama_context * ctx, int32_t n_batch) {
    ctx->set_prompt_window(n_batch);
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

bool llama_uses_kv_rows(const llama_context * ctx) {
    return ctx->uses_kv_rows();
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

bool llama_set_logits_topk(llama_context * ctx, int32_t k) {
    return ctx->set_logits_topk(k);
}

int32_t llama_get_logits_topk_ith(llama_context * ctx, int32_t i, const llama_token ** ids, const float ** vals) {
    ctx->synchronize();

    return ctx->get_logits_topk_ith(i, ids, vals);
}

int32_t llama_get_logits_bsum_ith(llama_context * ctx, int32_t i, float * hi, const float ** bsum) {
    ctx->synchronize();

    return ctx->get_logits_bsum_ith(i, hi, bsum);
}

bool llama_get_logits_part_ith(llama_context * ctx, int32_t i, int32_t j0, int32_t n, float * dst) {
    ctx->synchronize();

    return ctx->get_logits_part_ith(i, j0, n, dst);
}

void llama_set_logits_bsum_seq(llama_context * ctx, llama_seq_id seq_id, bool want) {
    ctx->set_logits_bsum_seq(seq_id, want);
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

uint32_t llama_n_spans_max(const llama_context * ctx) {
    return llm_graph_n_spans_max(ctx->get_cparams());
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

void llama_set_embeddings_nextn_unread(llama_context * ctx, bool value) {
    ctx->set_embeddings_nextn_unread(value);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

void llama_set_draft_head_full(llama_context * ctx, llama_seq_id seq_id, bool value) {
    ctx->set_draft_head_full(seq_id, value);
}

bool llama_mtp_chain_begin(llama_context * ctx, int32_t n, const float * noise) {
    return ctx->mtp_chain_begin(n, noise);
}

int32_t llama_mtp_chain_end(llama_context * ctx, llama_token * ids, llama_token * cand, float * logits) {
    return ctx->mtp_chain_end(ids, cand, logits);
}

int32_t llama_mtp_chain_n_cand() {
    return llama_mtp_chain::n_cand;
}

int32_t llama_mtp_chain_n_max() {
    return llama_mtp_chain::n_max;
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

int64_t llama_get_embeddings_nextn_tail_row(const llama_context * ctx) {
    return ctx->get_h_nextn_tail_row();
}

bool llama_has_embeddings_nextn_async_read(const llama_context * ctx) {
    return ctx->has_h_nextn_async_read();
}

const float * llama_queue_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows) {
    return ctx->queue_h_nextn_rows(row0, n_rows);
}

void llama_reset_embeddings_nextn_stage(llama_context * ctx) {
    ctx->reset_h_nextn_stage();
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

bool llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value) {
    return ctx->set_embeddings_layer_inp_attn(value);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

void llama_set_dflash2_head_full(llama_context * ctx, bool value) {
    ctx->set_dflash2_head_full(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

bool llama_set_sampler_parked(llama_context * ctx, llama_seq_id seq_id, bool parked) {
    return ctx->set_sampler_parked(seq_id, parked);
}

void llama_sampler_reserve(llama_context * ctx) {
    ctx->sched_reserve();
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_wipe(llama_memory_t mem, llama_seq_id seq_id) {
    if (mem) {
        mem->seq_wipe(seq_id);
    }
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

bool llama_memory_can_keep_batch(llama_memory_t mem) {
    return mem && mem->can_keep_batch();
}

bool llama_memory_seq_keep_batch(llama_memory_t mem, llama_seq_id seq_id, const int32_t * idxs, int32_t n_idxs) {
    return mem ? mem->seq_keep_batch(seq_id, idxs, n_idxs) : true;
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_window_start(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p_end) {
    return mem ? mem->seq_window_start(seq_id, p_end) : p_end;
}

bool llama_memory_window_stats(
        llama_memory_t mem,
        llama_memory_window_info * info) {
    *info = {};
    return mem && mem->window_stats(*info);
}

uint32_t llama_memory_window_seqs(
        llama_memory_t mem,
              uint32_t n_want) {
    return mem ? mem->window_seqs(n_want) : 0;
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

uint32_t llama_n_seq_resident(const llama_context * ctx) {
    return ctx ? ctx->get_cparams().n_seq_resident : 0;
}

int32_t llama_swa_n_cells(const llama_context * ctx, int32_t * n_window) {
    if (n_window) {
        *n_window = 0;
    }

    if (!ctx) {
        return -1;
    }

    // [TAG_KVU_RESIDENT] a standard sliding window of a unified iSWA cache whose SWA cells are fewer than the base cache's
    // at the size of the context: while the KV tail is lent the base cache is small for now, and the SWA cells still run out once it has grown
    const auto & hp   = ctx->get_model().hparams;
    const auto * mem  = ctx->memory_full();
    const auto * iswa = dynamic_cast<const llama_kv_cache_iswa *>(mem);

    // a hybrid model with sliding-window layers holds that iSWA cache beside its recurrent state (llama-memory-hybrid-iswa)
    if (!iswa) {
        if (const auto * hyb = dynamic_cast<const llama_memory_hybrid_iswa *>(mem)) {
            iswa = hyb->get_mem_attn();
        }
    }

    if (!iswa || hp.swa_type != LLAMA_SWA_TYPE_STANDARD || hp.n_swa == 0 || !iswa->get_swa() || !iswa->get_base() ||
            iswa->get_swa()->get_size() >= iswa->get_base()->get_size()) {
        return -1;
    }

    if (n_window) {
        *n_window = (int32_t) hp.n_swa;
    }

    return (int32_t) iswa->get_swa()->get_size();
}

bool llama_memory_shares_cells(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->shares_cells();
}

int32_t llama_memory_n_cells_used(llama_memory_t mem, const llama_seq_id * seq_free, size_t n_seq_free, int32_t * n_reclaimable) {
    if (!mem) {
        return -1;
    }

    return mem->n_cells_used(seq_free, n_seq_free, n_reclaimable);
}

size_t llama_memory_size_bytes(llama_memory_t mem) {
    if (!mem) {
        return 0;
    }

    size_t total = 0;
    for (const auto & [buft, size] : mem->memory_breakdown()) {
        GGML_UNUSED(buft);
        total += size;
    }

    return total;
}

size_t llama_memory_size_bytes_full(const llama_context * ctx) {
    const llama_memory_i * mem = ctx ? ctx->memory_full() : nullptr;
    if (!mem) {
        return 0;
    }

    size_t total = 0;
    for (const auto & [buft, size] : mem->memory_breakdown()) {
        GGML_UNUSED(buft);
        total += size;
    }

    return total;
}

int32_t llama_memory_update(llama_context * ctx) {
    if (!ctx) {
        return 0;
    }

    const bool ran = ctx->memory_update(false);

    // memory_update() logs a failed K-shift and returns, leaving the shift recorded; ask the memory whether one is still due
    if (llama_memory_t mem = ctx->get_memory()) {
        const auto mctx = mem->init_update(ctx, false);

        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_NO_UPDATE) {
            return -1;
        }
    }

    return ran ? 1 : 0;
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

// Saving or loading a state reads or writes the cells right away, but a seq_cp between separate caches (kv_unified = false)
// and a shift are only recorded and carried out by the next decode. Do them first: after a load into the source the copy would
// take the loaded cells, after a load into the destination it would overwrite them, and a save of the destination would write
// its old cells.
// false: an update failed, the cells do not match their positions, so the caller neither saves nor loads them
static bool llama_state_prepare(llama_context * ctx, const char * func) {
    ctx->synchronize();

    bool ok = false;
    try {
        ok = llama_memory_update(ctx) >= 0;
        if (!ok) {
            LLAMA_LOG_ERROR("%s: a pending update of the memory failed\n", func);
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: a pending update of the memory failed: %s\n", func, err.what());
    }

    // a shift is started without waiting for it, and the caller reads or writes the cells directly
    ctx->synchronize();

    return ok;
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    if (!llama_state_prepare(ctx, __func__)) {
        return 0;
    }

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    if (!llama_state_prepare(ctx, __func__)) {
        return 0;
    }

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    if (!llama_state_prepare(ctx, __func__)) {
        return false;
    }

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    if (!llama_state_prepare(ctx, __func__)) {
        return false;
    }

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

void llama_set_next_tokens(llama_context * ctx, llama_pos pos, const llama_token * tokens, size_t n_tokens) {
    if (llama_rows_ahead::enabled()) {
        ctx->set_next_tokens(pos, tokens, n_tokens);
    }
}

bool llama_set_batch_cuts(llama_context * ctx, const int32_t * cuts, int32_t n_cuts, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->cut_req.clear();
    if (n_cuts <= 0) {
        return true;
    }
    if (cuts == nullptr || seq_id < 0 || seq_id >= LLAMA_MAX_SEQ || (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) ||
            ctx->get_memory() == nullptr) {
        return false;
    }
    if (!llama_supports_batch_cuts(ctx)) {
        LLAMA_LOG_DEBUG("%s: the model's graph depends on where the call ends, no batch cuts\n", __func__);
        return false;
    }
    for (int32_t i = 0; i < n_cuts; ++i) {
        if (cuts[i] <= 0 || (i > 0 && cuts[i] <= cuts[i - 1])) {
            return false;
        }
    }
    ctx->cut_req.assign(cuts, cuts + n_cuts);
    ctx->cut_req_seq   = seq_id;
    ctx->cut_req_flags = flags;
    return true;
}

bool llama_supports_batch_cuts(const llama_context * ctx) {
    // LLAMA_BATCH_CUTS_FORCE=1: cuts on any model, only to show what the check guards against (test-ckpt-incall)
    const char * e = getenv("LLAMA_BATCH_CUTS_FORCE");
    const bool force = e != nullptr && atoi(e) != 0;
    if (ctx->get_model().batch_cuts_state_reads()) { // the graph keeps the rows that each state read needs
        return true;
    }
    return force || ctx->get_model().batch_cuts_exact(ctx->get_cparams());
}

bool llama_get_batch_cut_state(llama_context * ctx, int32_t i, const uint8_t ** data, size_t * size, llama_pos * pos_min, llama_pos * pos_max) {
    if (i < 0 || (size_t) i >= ctx->cut_snaps.size() || !ctx->cut_snaps[i].ok) {
        return false;
    }
    const auto & cs = ctx->cut_snaps[i];
    if (data) {
        *data = cs.data.data();
        if (!cs.raw.empty()) {
            *data = cs.raw.data();
        }
    }
    if (size) {
        *size = cs.data.size();
        if (!cs.raw.empty()) {
            *size = cs.raw.size();
        }
    }
    if (pos_min) {
        *pos_min = cs.pos_min;
    }
    if (pos_max) {
        *pos_max = cs.pos_max;
    }
    return true;
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // a checkpoint (partial) is still saved and loaded after a failed update, as before: its callers cannot go on without one
    if (!llama_state_prepare(ctx, __func__) && !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
        return 0;
    }

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}

size_t llama_state_seq_get_data_part(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags, size_t beg, size_t end) {
    if (!llama_state_prepare(ctx, __func__) && !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
        return 0;
    }

    return ctx->state_seq_get_data_part(seq_id, dst, size, flags, beg, end);
}

size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (!llama_state_prepare(ctx, __func__) && !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
        return 0;
    }

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    if (!llama_state_prepare(ctx, __func__)) {
        return 0;
    }

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    if (!llama_state_prepare(ctx, __func__)) {
        return 0;
    }

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

size_t llama_state_seq_set_data_cells(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id id, uint32_t & need) {
    llama_kv_cache_restore_need = 0; // a failure before the KV cache is read must not report the last one
    const size_t n = llama_state_seq_set_data_ext(ctx, src, size, id, 0);
    need = n == 0 ? llama_kv_cache_restore_need : 0;
    return n;
}

uint32_t llama_kv_lend_stuck_cells(const llama_context * ctx) {
    return ctx->kv_lend_stuck();
}

llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_info(dev);
}

size_t llama_test_lend_idle(struct llama_context * ctx) {
    return ctx->test_lend_idle();
}

size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_size(dev);
}

bool llama_get_compute_shareable(const struct llama_context * ctx) {
    return ctx->sched_shareable();
}

bool llama_get_compute_encoder_shareable(const struct llama_context * ctx) {
    return ctx->sched_encoder_shareable();
}

ggml_backend_sched_t llama_compute_encoder_attach(struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->sched_encoder_attach(dev);
}

void llama_compute_encoder_claim(struct llama_context * ctx) {
    ctx->sched_encoder_claim();
}

ggml_backend_dev_t llama_compute_visit_device(const struct llama_context * ctx) {
    return ctx->compute_visit_device();
}

ggml_backend_sched_t llama_compute_visit_begin(struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->compute_visit_begin(dev);
}

size_t llama_compute_visit_lend_idle(struct llama_context * ctx) {
    return ctx->compute_visit_lend_idle();
}

void llama_compute_visit_shrink(struct llama_context * ctx) {
    ctx->compute_visit_shrink();
}

void llama_compute_visit_end(struct llama_context * ctx) {
    ctx->compute_visit_end();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

void llama_sched_reserve(struct llama_context * ctx) {
    ctx->sched_reserve();
}
