// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// Host token-only draw for a chain of empty stages followed by dist.
// LLAMA_TOKEN_NULL declines before consuming RNG. Does not accept the token.
LLAMA_API llama_token llama_sampler_chain_draw_raw(llama_sampler * smpl, const float * logits, int32_t n);

// LLAMA_LOGITS_BSUM=1 (default off): the same token as llama_sampler_chain_draw_raw with the same uniform, decided from the
// device's sums of exp(logit - hi) over blocks of 64 (llama_get_logits_bsum_ith) plus the 64 logits of one block. The block
// sums may differ from the host's sequential double sums of expf by up to rel_err of the row total; a draw that lands
// within 2 * rel_err * total of any running sum it could be confused with reads the whole row (get_row) and repeats
// draw_raw's sums with the uniform already drawn. LLAMA_TOKEN_NULL declines before consuming RNG.
// *path: 1 decided from the block sums, 2 decided from the whole row.
typedef bool          (*llama_logits_part_fn)(void * ud, int32_t j0, int32_t n, float * dst);
typedef const float * (*llama_logits_row_fn) (void * ud);
LLAMA_API llama_token llama_sampler_chain_draw_raw_bsum(llama_sampler * smpl, int32_t n, float hi, const float * bsum,
        int32_t nb, double rel_err, llama_logits_part_fn get_part, llama_logits_row_fn get_row, void * ud, int32_t * path);

// LLAMA_LOGITS_BSUM=1: for row i of the last decode that kept its rows on the device (llama_set_logits_topk), the row max
// and the ceil(n_vocab/64) sums of expf(logit - max) over consecutive blocks of 64 (the last one may be shorter), computed
// on the device; returns the block count, or 0 when they are not available or the row is not finite
LLAMA_API int32_t llama_get_logits_bsum_ith(llama_context * ctx, int32_t i, float * hi, const float ** bsum);

// logits [j0, j0 + n) of output row i, from the host copy if the row was fetched, else straight from the device
LLAMA_API bool llama_get_logits_part_ith(llama_context * ctx, int32_t i, int32_t j0, int32_t n, float * dst);

// LLAMA_LOGITS_BSUM=1: whether the host chain of seq_id draws from the block sums (llama_get_logits_bsum_ith). Set once
// when the chain is set up (a request starts), never per step: only graphs with an output row of a flagged sequence
// compute the block sums, so a sequence never flagged (the default) decodes exactly as with LLAMA_LOGITS_BSUM unset.
// Ids outside [0, n_seq_max) are ignored. No effect unless LLAMA_LOGITS_BSUM=1 and llama_set_logits_topk is on.
LLAMA_API void llama_set_logits_bsum_seq(llama_context * ctx, llama_seq_id seq_id, bool want);

// true when llama_sampler_chain_draw_raw / _draw_raw_bsum would draw for this chain (a chain of empty stages ending in
// dist, not initialised as a backend sampler); false for every other sampler or chain
LLAMA_API bool llama_sampler_chain_draw_raw_ok(const llama_sampler * smpl);

// All drafts of an MTP drafter in one graph (a Qwen4 MTP context without an expert cache, one drafting sequence): the next decode of this
// context has to be one batch of n tokens of one sequence, all outputs, at consecutive positions. Token 0 is the last token with its
// hidden state; the ids and states of the others are ignored, each stage reads the token that the stage before chose. noise: n rows of
// llama_mtp_chain_n_cand() values that are added to the candidates' logits before the highest one is taken, or null.
// false: not possible here, nothing changed.
LLAMA_API bool    llama_mtp_chain_begin(llama_context * ctx, int32_t n, const float * noise);
// after that decode, always: waits for it and copies the chosen ids [n], and candidates and logits [n_cand*n] (unordered). Returns n, or 0
// when the decode failed
LLAMA_API int32_t llama_mtp_chain_end(llama_context * ctx, llama_token * ids, llama_token * cand, float * logits);
LLAMA_API int32_t llama_mtp_chain_n_cand();
LLAMA_API int32_t llama_mtp_chain_n_max();

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// TODO: remove this soon when mtmd moves into libllama
// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a llama_batch_ext_add() error code or -4 (allocation failed)
LLAMA_API int32_t llama_batch_ext_add_embd_tensor(
        llama_batch_ext * batch,
        llama_seq_id seq_id,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    bool prefer_loop_experts = false; // single-device fit can prioritize repeatedly visited expert banks
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
    bool encoder_shareable = false; // see llama_get_compute_encoder_shareable
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

// the bytes of the model's weights in host buffer types that no placement moves (also of a no_alloc measurement): input = the
// input-layer tensors (token_embd, per_layer_token_embd, ...) not read lazily, lazy = the tensors read on demand from a mapping
// (TENSOR_READ_LAZY, never resident)
LLAMA_API void llama_model_host_fixed_weights(const struct llama_model * model, size_t * input, size_t * lazy);

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// Number of weight layers for device placement, including NextN and excluding extra KV slots.
LLAMA_API uint32_t llama_model_n_layer_offload(const struct llama_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

// LLAMA_LAZY_LOOKAHEAD: how many prompt tokens ahead to read the rows of a lazily read table in the background
// 0 if off, or if the model has no such table
LLAMA_API size_t llama_model_lookahead_n_tokens(const struct llama_model * model);

// start reading the rows of tokens[n_prev, n_tokens), the next tokens of sequence seq_id from position pos on, does not wait
// the n_prev tokens before them (at most 2 are used) select rows too, LLAMA_TOKEN_NULL = an image token
LLAMA_API void llama_model_lookahead(const struct llama_model * model, llama_seq_id seq_id, llama_pos pos, const llama_token * tokens, size_t n_tokens, size_t n_prev);

// LLAMA_ROWS_AHEAD: the prompt tokens that follow the batch of the next decode, from position pos on, so that the first ubatch of the batch
// after it finds its rows too. A hint for one decode: other tokens than these cost time only
LLAMA_API void llama_set_next_tokens(struct llama_context * ctx, llama_pos pos, const llama_token * tokens, size_t n_tokens);

// LLAMA_LAZY_READ_ONCE: read the whole lazily read table once in the background if the RAM has room for it, does not wait
// call it when everything else is allocated. Does nothing if it is off, or if the model has no such table
LLAMA_API void llama_model_lookahead_read_once(const struct llama_model * model);

// the prompt of the sequence ended or was cancelled: do not read the rest
LLAMA_API void llama_model_lookahead_clear(const struct llama_model * model, llama_seq_id seq_id);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

// smallest MoE cache size that caches every layer with all of its experts in host memory, 0 if no layer would be cached
LLAMA_API size_t llama_model_moe_cache_min_size(const struct llama_model * model);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// LLAMA_SHARE_ENCODER_BUFFERS=1 (default 0): the encoder of a projector (libmtmd) allocates its graphs in the compute buffers of the text
// context, since the two never compute at the same time. False if ctx keeps something there between two decodes or resizes them (experts of
// the MoE cache, a lent KV), and with more than one GPU
LLAMA_API bool llama_get_compute_encoder_shareable(const struct llama_context * ctx);

// the scheduler of ctx, as the parent for ggml_backend_sched_new_child of an encoder on dev, nullptr if they do not share
LLAMA_API ggml_backend_sched_t llama_compute_encoder_attach(struct llama_context * ctx, ggml_backend_dev_t dev);

// call it before the encoder reserves, allocates or computes a graph, with no decode of ctx (or of a context that shares with it) running until
// the results of the encoder are read: waits for the queued work and moves what the last decodes left in the compute buffers
LLAMA_API void llama_compute_encoder_claim(struct llama_context * ctx);

// LLAMA_MMPROJ_VISIT=1: one encode in the compute buffers of the idle ctx, by an encoder that keeps nothing on dev before and after it.
// begin: the scheduler of ctx, as the parent for ggml_backend_sched_new_child, nullptr if they cannot share (then there is no end). ctx is locked
// for its decodes until end, and experts of the MoE cache or a lent KV are allowed. end: free the child first, the buffers get their size back.
// Between the two, if the device is short of memory: lend_idle frees the compute buffers of the other idle contexts on it (a draft context) and
// returns the freed size, shrink frees the ones of ctx, so that the child allocates only what it needs
// device: the GPU of ctx, with several the one with the most free memory (begin refuses then), nullptr if it runs on the CPU only
LLAMA_API ggml_backend_dev_t   llama_compute_visit_device(const struct llama_context * ctx);
LLAMA_API ggml_backend_sched_t llama_compute_visit_begin(struct llama_context * ctx, ggml_backend_dev_t dev);
LLAMA_API size_t               llama_compute_visit_lend_idle(struct llama_context * ctx);
LLAMA_API void                 llama_compute_visit_shrink(struct llama_context * ctx);
LLAMA_API void                 llama_compute_visit_end(struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

// llama_state_seq_set_data_ext with flags 0. need: the cells that the KV cache did not find, 0 on success or when the cause is another one
LLAMA_API size_t llama_state_seq_set_data_cells(struct llama_context * ctx, const uint8_t * src, size_t size,
                                               llama_seq_id id, uint32_t & need);

// LLAMA_KV_LEND: the cells the KV holds while it cannot grow to the size of the context for want of device memory, 0 if nothing is wrong
// llama_decode returns 1 (no memory slot) for the batches that do not fit in them
LLAMA_API uint32_t llama_kv_lend_stuck_cells(const struct llama_context * ctx);

// free the compute buffers of the idle contexts on the devices of this one, as a layer-major prompt group that does not fit does
// returns the freed size. Useful for testing purposes.
LLAMA_API size_t llama_test_lend_idle(struct llama_context * ctx);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// max number of spans pooled in one batch
#define LLAMA_MAX_POOL_SPANS 64

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// draft tree: entry idx attends, among the entries of this batch, only to itself and its chain of parents
// parent is a lower batch index of the same sequence, one position below; entries without a parent are roots
// entries have to be in breadth-first order (non-decreasing positions) and fit in one ubatch, causal KV cache contexts only
LLAMA_API bool llama_batch_ext_set_tree_parent(struct llama_batch_ext * batch, int32_t idx, int32_t parent);

// of the last decoded ubatch keep only the entries with the given batch indices in seq_id and free the cells of the others
// returns false if the memory does not support it
LLAMA_API bool llama_memory_can_keep_batch(llama_memory_t mem);
LLAMA_API bool llama_memory_seq_keep_batch(llama_memory_t mem, llama_seq_id seq_id, const int32_t * idxs, int32_t n_idxs);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Run a pending scheduler reserve now instead of on the next decode, e.g. so that the memory breakdown of an
// allocation-free context reflects flags that change the graph shape
LLAMA_API void llama_sched_reserve(struct llama_context * ctx);

// device holding the output layer of the model (where the speculative decoder keeps its layer-input buffer), nullptr for the CPU
LLAMA_API ggml_backend_dev_t llama_model_get_dev_output(const struct llama_model * model);

// bytes of the weights read on demand from a mapping (TENSOR_READ_LAZY, e.g. a per-layer embedding table with --lazy-mode on,
// or auto and larger than 4 GiB), also of a no_alloc load: they sit in a host buffer type but are never resident
LLAMA_API size_t llama_model_lazy_bytes(const struct llama_model * model);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);

LLAMA_API bool llama_moe_cache_device_lookup_supported(ggml_backend_dev_t dev);

// copies the CPU_Mapped tensors into one new anonymous host buffer and points them at it; the caller owns the buffer, nullptr if none was moved
// used by the MoE cache when the device lookup cannot map memory-mapped experts (hipHostRegister on a read-only file mapping)
LLAMA_API ggml_backend_buffer_t llama_moe_cache_materialize_mapped(struct ggml_tensor ** tensors, size_t n_tensors);

// MemAvailable capped by the cgroup v1/v2 limits of this process and its ancestors, non-shmem page cache counted as reclaimable; 0 if unknown, at least 1 if known (1 when exhausted)
LLAMA_API uint64_t llama_moe_cache_available_memory_linux(const char * root);

LLAMA_API uint64_t llama_moe_cache_available_memory(void);

// bytes of memory-mapped files that a device driver holds locked in RAM for this process (experts registered for the device lookup or for faster
// uploads): the system cannot drop these pages, but Linux and llama_moe_cache_available_memory() still count them as available
LLAMA_API uint64_t llama_moe_cache_locked_file_bytes(void);

// Removes a whole sequence and zeroes the data of the cells that only it used; seq_id < 0 = everything. Freed cells still go
// through the attention math under the mask, so NaN rows left by llama_memory_seq_rm() can reach every later request.
// Call llama_synchronize() first.
LLAMA_API void llama_memory_seq_wipe(llama_memory_t mem, llama_seq_id seq_id);

//
// MTP verify K/V placement (opt-in, LLAMA_MTP_VERIFY_KV=1)
//

// whether the env opt-in is set (read once per process)
LLAMA_API bool llama_mtp_verify_kv_requested();

// process-wide gate under the opt-in; --fit turns it off when the move would cost a target layer
LLAMA_API void llama_mtp_verify_kv_allow(bool allow);

// opt-in set and allowed
LLAMA_API bool llama_mtp_verify_kv_enabled();
