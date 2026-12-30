// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_input_dev;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool qsa_bit_mask;       // QSA prompts: the selection mask with one bit per cell (LLAMA_QSA_BIT_MASK=1, ROCm and Metal)
    bool fused_conv_2d_dw;   // use the direct depthwise conv instead of im2col + mul_mat
    bool auto_fcdw;
    bool fused_out_prod;     // weighted sums as an outer product instead of a transposed copy and mul_mat
    bool auto_fop;
    bool fused_kv_rows;      // flash attention over K/V row lists (ggml_flash_attn_ext_rows): per-sequence cells of a unified cache, k-pool selections
    bool auto_fkvr;
    bool swa_rows;           // one sequence: a step of a few tokens attends to the cells inside the sliding window only, over row lists (LLAMA_SWA_KV_MAX)
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    uint32_t n_seq_resident; // [TAG_KVU_RESIDENT] SWA windows of a unified iSWA cache sized for this many sequences, 0 = n_seq_max
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    ggml_type act_type_req;  // activation type requested by the user
    ggml_type act_type;      // activation type of the graph: act_type_req if the checks pass, else F32, see resolve_act_type()
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    uint32_t n_ubatch_stride; // see llama_context_params, 0 = off (a multiple of n_batch's pieces, below n_batch)
    uint32_t kv_resident; // see llama_context_params, 0 = off

    std::string kv_offload_dir; // K/V of the sparse attention layers in a mapped file in this dir, empty = off

    int32_t   kv_window; // see llama_context_params, -1 = off
    mutable uint32_t kv_window_skip = 0; // caches (bit = order of creation) that some layer reads or writes in its own way
    uint32_t  kv_sinks;
    uint32_t  kv_window_slots;
    uint32_t  kv_window_n_ctx = 0; // KV lending: the full size of a cache that is made smaller at first, 0 = it has its full size
    ggml_type type_kv_window;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev;  // write enabled layer inputs to a device buffer instead of host
    bool embeddings_layer_inp_attn; // extract the input of the layer's attention instead of the layer input
    bool embeddings_nextn_dev;      // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()
    uint32_t logits_topk;           // device top-k of small decodes, see llama_set_logits_topk()
    bool     logits_bsum;           // LLAMA_LOGITS_BSUM=1: also the row max and block sums of exp, see llama_get_logits_bsum_ith()

    enum llama_context_type ctx_type;
    bool draft_head_full = false; // MTP: skip the restricted draft head for this ubatch, see llama_set_draft_head_full()
    const struct llama_mtp_chain * mtp_chain = nullptr; // MTP: this ubatch drafts all its tokens in one graph, see llama-mtp-chain.h
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;
    bool dflash2_head_full = false; // DFlash2: skip the restricted draft head for this ubatch, see llama_set_dflash2_head_full()

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;
    const llama_model * model_tgt; // target lending token_embd/output to a draft head without them
    ggml_tensor * tok_embd_tgt;    // token_embd of model_tgt, or an unallocated placeholder while fitting without a target
    ggml_tensor * output_tgt;      // output of model_tgt, or an unallocated placeholder while fitting without a target

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
