// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-lookahead.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"
#include "llama-lm-auto-off.h"
#include "llama-lm-lend-size.h"
#include "llama-prompt-pace.h"

#include "ggml-cpp.h"
#include "llama-mtp-chain.h"
#include "ggml-opt.h"

#include <mutex>

#include <array>
#include <map>
#include <unordered_set>
#include <unordered_map>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    // bytes of the host output buffers and how often they were allocated (tests)
    size_t output_buf_size(uint32_t * n_allocs = nullptr) const;
    void synchronize_sampling();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    bool uses_kv_rows() const { return kv_rows_active; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    // device top-k of small decodes, see llama_set_logits_topk()
    bool    set_logits_topk(int32_t k);
    int32_t get_logits_topk_ith(int32_t i, const llama_token ** ids, const float ** vals);
    int32_t get_logits_bsum_ith(int32_t i, float * hi, const float ** bsum);
    bool    get_logits_part_ith(int32_t i, int32_t j0, int32_t n, float * dst);
    void    set_logits_bsum_seq(llama_seq_id seq_id, bool want); // LLAMA_LOGITS_BSUM, see llama_set_logits_bsum_seq()

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }
    // row of the h_nextn device buffer free for seq 0 (seq s: + s), see llama_get_embeddings_nextn_tail_row(); -1 if none
    int64_t       get_h_nextn_tail_row() const;

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_nextn_unread(bool value) { nextn_unread = value; }
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    void set_dflash2_head_full(bool value);
    bool set_embeddings_layer_inp_attn(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);

    // see llama_mtp_chain_begin()
    bool    mtp_chain_begin(int32_t n, const float * noise);
    int32_t mtp_chain_end(llama_token * ids, llama_token * cand, float * logits);

    // see llama_set_draft_head_full()
    void set_draft_head_full(llama_seq_id seq_id, bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);
    bool          has_h_nextn_async_read() const;
    const float * queue_h_nextn_rows(int64_t row0, int64_t n_rows);
    void          reset_h_nextn_stage();

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    // see llama_set_next_tokens
    void set_next_tokens(llama_pos pos, const llama_token * tokens, size_t n) {
        next_tokens.assign(tokens, tokens + n);
        next_tokens_pos = n > 0 ? pos : -1;
    }

    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    // only the bytes [beg, end) of the state, at their place in dst
    size_t state_seq_get_data_part(llama_seq_id seq_id,  uint8_t * dst, size_t size, llama_state_seq_flags flags, size_t beg, size_t end);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    llama_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;

    size_t moe_cache_borrow_size(ggml_backend_dev_t dev) const;

    size_t test_lend_idle() {
        lm_lend_any = true;
        const size_t freed = lm_lend_idle();
        lm_lend_any = false;
        return freed;
    }

    // whether this context allows sched_shared_parent, as the parent or as the child
    bool sched_shareable() const;

    // LLAMA_SHARE_ENCODER_BUFFERS, see llama_get_compute_encoder_shareable
    bool                 sched_encoder_shareable() const;
    ggml_backend_sched_t sched_encoder_attach(ggml_backend_dev_t dev);
    void                 sched_encoder_claim();

    // LLAMA_MMPROJ_VISIT, see llama_compute_visit_begin
    ggml_backend_dev_t   compute_visit_device() const;
    ggml_backend_sched_t compute_visit_begin(ggml_backend_dev_t dev);
    size_t               compute_visit_lend_idle() { return test_lend_idle(); } // of any size: without them the CPU takes seconds
    void                 compute_visit_shrink();
    void                 compute_visit_end();

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs, bool sampled_ids = false, bool sampled_probs = false);

    // the rows for the logits, probabilities and candidates of backend samplers, once a graph returns them
    bool output_reserve_sampling(const llm_graph_result * res);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();
    // caps cparams.n_batch so a device buffer of row_bytes per batch row leaves the layer-major floor free (see the definition)
    void lm_batch_cap(size_t row_bytes, size_t rows_extra, ggml_backend_dev_t dev, const char * what);

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();
    // LLAMA_MTP_HROWS_LEND=1: the buffer holds h_nextn_rows_base() rows and grows for a longer batch only, in memory that the MoE cache
    // lends for the prompt; false if it cannot hold n_tokens rows
    int64_t h_nextn_rows_base() const;
    bool h_nextn_dev_fit(int64_t n_tokens);

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);
    bool set_sampler_parked(llama_seq_id seq_id, bool parked);

    // KV-tail lending (LLAMA_KV_LEND=<initial cells>): whether this context allocated fewer KV cells than its context
    // and lent the rest to its MoE cache; the KV is made again (larger) when the context reaches the allocated cells
    bool     kv_lend_on()    const { return kv_lend.active; }
    uint32_t kv_lend_cells() const { return kv_lend.active ? kv_lend.n_phys : 0; }
    int      kv_lend_grows() const { return kv_lend.n_grow; }
    void     kv_lend_prepare(uint32_t n_tokens); // see llama_kv_lend_prepare
    void     kv_lend_trim   (uint32_t n_tokens); // see llama_kv_lend_trim
    void     kv_lend_cache_retry();
    void     kv_lend_reserve_deps();
    uint32_t kv_lend_stuck() const { return kv_lend.active && kv_lend.stuck ? kv_lend.n_phys : 0; }

    // llama_set_ubatch_cut / llama_layer_major_prompts
    void set_ubatch_cut(llama_seq_id seq_id, llama_pos pos) {
        ubatch_cut_seq = pos >= 0 ? seq_id : -1;
        ubatch_cut_pos = pos >= 0 ? pos    : -1;
    }
    bool layer_major_prompts() const { return lm_enabled; }

    // llama_moe_cache_idle_fill
    size_t moe_cache_idle_fill(size_t max_bytes);

    // llama_set_prompt_window
    void set_prompt_window(int32_t n_batch) {
        // the growth learned from the small groups of a windowed prompt does not hold for a one-pass group, and the other way round:
        // each kind keeps its own (a group of 2 whose graph did not fit gave 777 MiB per member, a group of 6 needs 149)
        if ((n_batch > 0) != (lm_window > 0)) {
            std::swap(lm_learned_pm,     lm_learned_other.pm);
            std::swap(lm_learned_pos,    lm_learned_other.pos);
            std::swap(lm_refused_min,    lm_learned_other.refused_min);
            std::swap(lm_refused_pos,    lm_learned_other.refused_pos);
            std::swap(lm_growth_learned, lm_learned_other.growth);
            std::swap(lm_learned_steps,  lm_learned_other.steps);
        }
        lm_window     = std::max(0, n_batch);
        lm_window_max = std::max(lm_window_max, lm_window);
    }

private:
    // see kv_lend_on(), llama-context.cpp "KV-tail lending"
    struct kv_lend_info {
        bool     active      = false;
        bool     planned     = false; // memory fitting (no allocation): the same launch with allocations lends
        uint32_t n_logical   = 0; // cparams.n_ctx
        uint32_t n_phys      = 0; // cells allocated now
        uint32_t n_init      = 0; // cells allocated at the start, the KV never gets smaller
        uint32_t reach       = 0; // the furthest cell that the request now asked for, see kv_lend_trim
        std::vector<uint32_t> reach_before; // the same of the requests before, the last one at the end
        size_t   compute_init = 0; // device compute bytes with n_init cells
        size_t   kv_init      = 0; // device bytes of the KV at the start
        size_t   cache_made   = 0; // the size that the MoE cache was made with: it cannot grow past it
        size_t   budget      = 0; // device bytes of the MoE cache + KV + compute buffers, fixed at init
        size_t   compute_max = 0; // device compute bytes the budget keeps for the logical size
        size_t   lent_kv     = 0;
        size_t   lent_compute = 0;
        size_t   compute_log  = 0; // this context's own device compute buffers at the logical size
        size_t   lent_deps   = 0; // compute buffers of the dependent contexts at their lent size
        int      n_grow      = 0;
        int      n_shrink    = 0;
        int      n_req       = 0;     // requests seen by kv_lend_trim
        int      n_req_first = 0;     // the last one that gave the cells back at once (LLAMA_KV_LEND_SHRINK_FIRST), 0 = none
        int      n_wait      = 0;     // requests that do not do so, because a growth came right after it
        double   t_grow_ms   = 0.0;
        bool     stuck       = false; // the last growth failed for want of memory, the KV kept its size
        int64_t  t_stuck_us  = 0;     // when: no other try for a moment, each one empties the MoE cache
        size_t   cache_want  = 0;     // MoE cache size to go back to once there is memory again, 0 = it has its size
        int64_t  t_retry_us  = 0;     // when a try to go back to it got less than it asked for, see kv_lend_cache_retry
        size_t   free_keep   = 0;     // device memory a rebuilt MoE cache leaves free
        size_t   mem_total   = 0;     // device memory of this context and free, when the MoE cache had its size the last time
        bool     lm_off      = false; // layer-major prompts were turned off with the MoE cache
        bool     lm_no_staging = false; // groups with staging slots failed for want of memory: only groups without them from now on
        bool     broken      = false; // no memory for the compute buffers (or a MoE cache the model needs): nothing can be decoded
        llama_memory_params mem_params = {};
        std::unique_ptr<llama_memory_i> mem_log; // the logical memory without allocation (no device memory), for the compute measurements
        std::vector<llama_context *> deps; // contexts whose memory views this context's KV (Gemma4 assistant)
    };
    kv_lend_info kv_lend;

    // a context whose memory views the KV of a lending context (kv_lend.deps of kv_lend_src)
    llama_context *     kv_lend_src = nullptr;
    llama_memory_params kv_lend_dep_params = {};
    // LLAMA_KV_LEND_DRAFT: the MTP context of a lending target holds no compute buffers until it computes
    bool kv_lend_draft_free = false;

    // bumped when this context's memory module is replaced, so batches that captured the old one are pointed at the new one
    uint32_t mem_epoch = 0;

    bool     kv_lend_init(const llama_memory_params & params_mem);
    void     kv_lend_measure_compute();
    size_t   kv_lend_measure(llama_memory_i * mem);
    void     kv_lend_dep_measure();
    void     kv_lend_take_dep(size_t delta);
    void     kv_lend_set_budget();
    uint32_t kv_lend_used() const;
    bool     kv_lend_share_blocks(); // --kv-window: the cache could not grow, see llama_kv_cache::lend_share_blocks

public:
    // the memory at the size of the context (kv_lend.mem_log while the KV tail is lent), for its sizes only
    const llama_memory_i * memory_full() const { return kv_lend.active && kv_lend.mem_log ? kv_lend.mem_log.get() : memory.get(); }

private:
    uint32_t kv_lend_extent() const;
    bool     kv_lend_fits(uint64_t n) const;
    bool     kv_lend_grow(uint32_t need, const char * why);
    bool     kv_lend_remake(uint32_t n_new, bool compact, bool & copied, size_t & state_bytes);
    bool     kv_lend_rebuild(size_t cache_size, size_t rejected = 0);
    int      kv_lend_grow_keep(uint32_t n_new, size_t kv_old, size_t cache_old, bool & copied, size_t & cache_new, size_t * rejected = nullptr);
    bool     kv_lend_shrink(uint32_t n_new, uint32_t need);
    uint32_t kv_lend_step(uint64_t need) const;
    size_t   kv_lend_cache_size(uint32_t n_cells, size_t kv_bytes) const;
    size_t   kv_lend_compute_at(uint32_t n_cells) const;
    void     kv_lend_note_buffers();
    void     kv_lend_release_compute();
    bool     kv_lend_compute_back(size_t need);
    size_t   kv_lend_dev_total() const;
    bool     kv_lend_short() const;
    size_t   kv_lend_dev_bytes(const llama_memory_i * mem) const;
    size_t   kv_lend_dev_compute() const;
    size_t   kv_lend_dev_free() const;

    // the state reads without the KV lend retry (a sequence longer than the allocated cells grows the KV and is read again)
    size_t state_set_data_once    (const uint8_t * src, size_t size);
    size_t state_seq_set_data_once(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);
    bool   state_load_file_once    (const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out);
    size_t state_seq_load_file_once(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out);
    bool   kv_lend_restore_can_retry() const;
    bool   kv_lend_restore_retry(const char * what);

    llm_graph_result * get_gf_res_prev();

    llm_graph_result * gf_small_select(const llama_ubatch & ubatch, const llama_memory_context_i * mctx, llm_graph_type gtype);
    void               gf_small_save(llm_graph_result * res);

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    static bool sched_copy_experts_impl(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst,
            ggml_cgraph * graph, void * user_data, ggml_backend_t queue);
    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const llama_memory_context_i * mctx, bool sched_created);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    llama_context * sched_shared_parent() const;

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();
    void sched_follow_family(); // the same without waiting on the host, see LLAMA_PREPARE_AHEAD
    bool prepare_ahead() const;

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);
    // ggml_backend_sched early readback callback. It asks the context, not the cache: LLAMA_KV_LEND frees the cache and makes a new one
    // for the same scheduler
    static bool sched_early_readback(ggml_backend_t backend, const ggml_cgraph * split_graph, const ggml_cgraph * next_graph,
            const ggml_tensor * next_weight, const ggml_tensor * next_weight_cpy, int * node_after, const ggml_tensor ** src, void ** dst,
            ggml_backend_event_t * event, void * user_data);
    static ggml_backend_sched_prefetch_mode sched_prefetch_mode(const ggml_tensor * src, const ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    bool sched_copy_all_experts(const ggml_tensor * src, const ggml_tensor * ids) const;

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    // returns true if auto flash attention was resolved to disabled
    bool resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // build the graph of a dummy ubatch of the specified size, without passing it to the scheduler
    ggml_cgraph * graph_build_reserve(uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx);

    // use the requested activation type (BF16) if the model, its devices and every op of the reserve graphs support it, else F32
    void resolve_act_type(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    bool kv_rows_active = false;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_memory_params params_mem = {}; // kept to recreate the memory if auto flash attention resolves to disabled
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // llama_set_logits_topk: the rows of the last decode are still in logits_dev_t; a row is copied on first access
    struct {
        bool                     on      = false;
        ggml_tensor            * t       = nullptr;
        int32_t                  k       = 0;
        std::vector<uint8_t>     have;    // per output row: copied to logits
        std::vector<llama_token> ids;     // [n_outputs][k]
        std::vector<float>       vals;    // [n_outputs][k]
        std::vector<float>       rowsum;  // [n_outputs]
        int32_t                  nb = 0;  // LLAMA_LOGITS_BSUM: blocks per row (0: none)
        std::vector<float>       bmax;    // [n_outputs]
        std::vector<float>       bsum;    // [n_outputs][nb]
        uint64_t                 n_rows_part = 0; // block reads (LLAMA_LOGITS_BSUM)
        uint64_t                 n_bsum_on   = 0; // small decodes with / without the block sums (LLAMA_LOGITS_BSUM)
        uint64_t                 n_bsum_off  = 0;
        uint64_t                 n_rows_kept  = 0; // stats (LLAMA_LOGITS_TOPK_STATS=1)
        uint64_t                 n_rows_full  = 0;
        uint64_t                 n_rows_topk  = 0;
        ggml_context_ptr         ctx_save;
        ggml_backend_buffer_ptr  buf_save;
        ggml_tensor            * t_save       = nullptr;
    } logits_dev;

    void logits_dev_fetch(int64_t row0, int64_t n_rows);
    void logits_dev_preserve();
    // ... of the other contexts that share the compute buffers of this one
    void logits_dev_preserve_family();

    // what a later call still reads from the compute buffers is saved: the unfetched logits rows (to_host: copied to the host,
    // else logits_dev_preserve_family gives them a device buffer of their own) and the routing of the last large ubatch (moe_cache_ids)
    void compute_bufs_park(bool to_host);

    // before this context computes in, grows or frees the compute buffers: the contexts that share them park what they need.
    // self: the caller is not a decode, which replaces the outputs of this context, so its own rows are parked too
    void compute_bufs_claim(bool self);

    // whether each graph kind (sched_slots) keeps compute buffers of its own
    bool sched_slots_own_bufs() const;

    // the k of the device top-k for a graph of this ubatch (0: none), see logits_topk_for() in llama-context.cpp
    uint32_t logits_topk_for(const llama_ubatch & ubatch) const;
    bool     logits_topk_reserving = false;
    // LLAMA_LOGITS_BSUM: the block sums go only into the graphs of ubatches with an output row of a sequence whose host
    // chain draws from them (declared once per request by llama_set_logits_bsum_seq); every other graph is the one
    // LLAMA_LOGITS_BSUM unset builds (no ops, no readback)
    std::vector<uint8_t> logits_bsum_seq; // [n_seq_max], 1: the chain of that sequence draws from the block sums
    bool     logits_bsum_for(const llama_ubatch & ubatch, uint32_t topk) const;
    void logits_dev_drop() { logits_dev.on = false; logits_dev.t = nullptr; }

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    bool nextn_unread = false; // see llama_set_embeddings_nextn_unread()

    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        bool outputs_ready = false;
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        // the backend graph nodes of each sequence's sampler at the last scheduler reserve: a later sampler of
        // that sequence with no more nodes fits the reserve, and attaching it does not need a new one
        std::map<llama_seq_id, uint32_t> reserved_nodes;

        // sequences whose sampler stays in the graph while their outputs are read on the host (llama_set_sampler_parked)
        std::map<llama_seq_id, bool> parked;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // the context passed as llama_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    llama_context * ctx_parent = nullptr;

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // an encoder outside of libllama allocates in the compute buffers of this context, see sched_encoder_attach
    bool sched_encoder = false;

    // the compute buffers before the visit that runs now, compute_mtx is held from its begin to its end
    std::vector<size_t> visit_sizes;
    size_t              visit_free = 0; // of its device
    void                visit_release_wait(size_t free);

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<llama_context *> ctx_children;

    sched_params sched_params_cur;

    // a draft context (an MTP context, or one that reads the target context, e.g. DFlash / DSpark) alternates between
    // graphs of different kinds in every draft step, e.g. the injection of the target features (embd input) and the
    // draft decode (token input)
    // a graph can only be reused while the scheduler still holds its allocation, so each kind gets its own scheduler and
    // graph results: sched, gf_res_prev and gf_res_prev_active belong to graph kind sched_kind, sched_slots[k] holds the
    // ones of kind k while another kind is active
    struct sched_slot {
        ggml_backend_sched_ptr              sched;
        std::array<llm_graph_result_ptr, 2> gf_res_prev;
        llm_graph_result *                  gf_res_prev_active = nullptr;
    };

    std::array<sched_slot, 4> sched_slots; // kind = (embd input) | 2*(encoder graph)
    int                       sched_kind = 0;

    // make the scheduler and graph results of graph kind `kind` active, created on first use
    void sched_select(int kind);

    // make kind 0 active and free the other schedulers, before the scheduler is reserved or reset
    void sched_slots_free();

    bool sched_need_reserve = true;

    // the last result of resolve_act_type(), it is logged again only when it changes
    std::string act_type_msg;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    struct prompt_up;
    std::unique_ptr<prompt_up> up_dma;

    // LLAMA_MOE_PROMPT_CHAIN (llama-context-prompt-chain.inc)
    struct prompt_chain;
    std::unique_ptr<prompt_chain> chain;
    struct prompt_chain_info {
        std::unordered_map<const ggml_tensor *, int> layer; // the expert tensors of the model
        std::unordered_map<const ggml_tensor *, const ggml_tensor *> next; // the tensor copied after this one in the last prompt graph
        std::unordered_map<const ggml_tensor *, std::vector<uint32_t>> used; // tokens per expert in the last prompt ubatches, newer ones count more
        const ggml_tensor * last    = nullptr; // copied last in this graph
        const ggml_tensor * host_of = nullptr; // the tensor of host
        std::vector<std::pair<size_t, size_t>> host; // its byte ranges that are not in the MoE cache
        size_t n_guess = 40u << 20; // bytes to upload before the routing is known
        llama_prompt_pace pace; // LLAMA_MOE_PROMPT_PACE
        llama_prompt_pace pace_moved { SIZE_MAX }; // LLAMA_MOE_PROMPT_CHAIN_MOVED: few layers with many experts to upload
        int64_t n_tokens = 0;   // of the group that is computed
        std::string host_buft; // the memory type that experts are uploaded from, empty: no device for it
        // LLAMA_MOE_PROMPT_CHAIN_LAYER: the places in the MoE cache for the uploads of the group that is computed
        const std::vector<llama_moe_cache::stage_place> * places = nullptr;
        size_t n_host_now = 0, n_host_max = 0; // the most bytes that a group uploaded for one tensor: this group, the group before
    };
    prompt_chain_info chain_info;
    void lm_chain_places(bool on);

    // LLAMA_MOE_EXPERTS_AT (llama-context-experts-at.inc)
    struct experts_at;
    struct experts_at_info {
        const ggml_cgraph * gf = nullptr;                      // the graph that is computed
        std::unordered_map<const ggml_tensor *, int> readers;  // its expert products by their weights
        ggml_backend_t backend = nullptr;                      // has places since the graph started
        std::vector<int32_t> slot, into, taken, at, place;
        std::vector<std::pair<int32_t, int32_t>> fills;
        std::vector<ggml_backend_copy_region> out, up;
        // experts read at a slot without a copy, copied out of a slot that a seed takes, uploaded into the slot of a seed
        int64_t n_products = 0, n_read = 0, n_out = 0, n_into = 0;
        int64_t n_far = 0; // copied as without the switch: the cache and dst lie too far apart
    };
    experts_at_info experts_at_state;

    size_t n_prompt_down = 0;
    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        ggml_tensor * early = nullptr;
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;
        std::vector<int32_t> counts; // tokens per expert, empty if the ids were not read
        std::vector<const ggml_tensor *> union_ids; // LLAMA_MOE_PROMPT_IDS_ONCE: used and counts are those of these ids
        bool                 all = false;

        std::vector<std::pair<size_t, size_t>> uploads;
        std::vector<ggml_backend_copy_region>   regions;

        void reset() {
            ids = nullptr;
            early = nullptr;
            ids_data.clear();
            used.clear();
            counts.clear();
            union_ids.clear();
            all = false;
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    // the MoE cache admits the most used experts at the end of a prompt (see moe_cache_seed_begin): seed reads the ids of this ubatch before its copies;
    // seed_prev seeds from the routing of an earlier ubatch, so the copies of this ubatch do not wait for its ids
    bool moe_cache_seed         = false;
    bool moe_cache_seed_prev    = false;
    bool moe_cache_record       = false;
    bool moe_cache_seed_enabled = true;
    bool moe_cache_seed_cur     = false; // counts read in this prompt, else the last prompt's

    // moe_cache_seed when the current graph was allocated: the scheduler plans the expert copies with it
    bool moe_cache_seed_graph = false;

    // routing of the last large ubatch (expert tensor, ids), valid until the next graph build
    std::vector<std::pair<const ggml_tensor *, const ggml_tensor *>> moe_cache_ids;

    // the counts of the entries of moe_cache_ids that compute_bufs_park read (their ids are nullptr)
    std::map<const ggml_tensor *, std::vector<int32_t>> moe_cache_ids_counts;

    llama_seq_id moe_cache_seq     = -1;
    llama_pos    moe_cache_pos_next = -1;

    bool lm_enabled = false;

    // llama_set_ubatch_cut: the next batch holding ubatch_cut_seq at ubatch_cut_pos is split as two batches (-1 = none)
    llama_seq_id ubatch_cut_seq = -1;
    llama_pos    ubatch_cut_pos = -1;
    int64_t      n_ubatch_cuts  = 0;
    bool lm_auto    = false;
    int  lm_ub_max  = 16;     // LLAMA_MOE_LAYER_MAJOR_UB_MAX
    bool lm_verbose = false;  // LLAMA_MOE_LAYER_MAJOR_LOG
    bool lm_samplers = true;  // LLAMA_MOE_LAYER_MAJOR_SAMPLERS: layer-major prompts with a backend sampler attached
    bool lm_nextn    = true;  // LLAMA_MOE_LAYER_MAJOR_NEXTN: layer-major prompts while the h_nextn rows are extracted
    bool lm_layer_inp = true; // LLAMA_MOE_LAYER_MAJOR_LAYER_INP: layer-major prompts that write layer inputs to the device buffer
    bool lm_server   = true;  // LLAMA_MOE_LAYER_MAJOR_SERVER: default of the switches above, the memory reserve and the guard
    size_t lm_largest_host = 0;         // largest host expert tensor (one staging slot of its whole copy)
    size_t lm_per_member   = 0;         // estimated extra device memory of each further member of a group
    size_t lm_buf_normal   = 0;         // compute buffers of the usual graphs (after the first reserve)
    // compute buffers right after the last usual ubatch of n_ubatch tokens and the position it ended at: the first reserve sizes
    // the graphs for the whole context, so it overstates what a group at an earlier position needs next to them
    size_t  lm_buf_seen     = 0;
    int64_t lm_buf_seen_pos = -1;
    size_t lm_pool_reserve = 128u << 20; // LLAMA_MOE_LAYER_MAJOR_POOL_MIB // free memory a group leaves for the backend pools while it runs
    bool lm_release   = true;  // LLAMA_MOE_LAYER_MAJOR_RELEASE: free the grown compute buffers and staging after a group
    // LLAMA_MOE_LAYER_MAJOR_RELEASE_TO_RESERVE (default 1): the release gives back only the growth, the compute buffers go back to
    // their first-reserve size (lm_buf_normal_dev) instead of to zero; =0: to zero, and the next graphs grow them again at each ubatch
    bool lm_release_to_reserve = true;
    std::vector<std::pair<ggml_backend_t, size_t>> lm_buf_normal_dev; // per device backend: compute buffer after the first reserve
    // LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB (default 512 on devices of 15 GiB and more, 0 below: llama-lm-floor.h): a group grows the
    // compute buffers only while this much device memory stays free (the scheduler's alloc headroom during the group is
    // max(lm_pool_reserve, this)); =0: lm_pool_reserve alone
    size_t lm_grow_floor = 512u << 20;
    // LLAMA_MOE_LAYER_MAJOR_RESERVE_AUTO (default 1, llama-lm-reserve.h): the grow floor is fitted to each group (the headroom that
    // stays free after its growth, up to lm_grow_floor) unless LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB is set, and with
    // LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB unset the MoE cache keeps free what a group needs beyond the free memory after load, only
    // when not even a group of 2 fits; =0: the fixed floor and no reserve (the previous behaviour)
    bool   lm_floor_adaptive = false;
    size_t lm_grow_headroom  = 0;
    // LLAMA_MOE_LAYER_MAJOR_GROW_HEADROOM_CAP (default 1): the adaptive headroom is at most this many times the group's need
    // (its growth and lm_pool_reserve); 0: up to lm_grow_floor
    int    lm_headroom_cap   = 1;
    int lm_reserve_mode = 0; // llama_lm_reserve_mode
    // LLAMA_MOE_LAYER_MAJOR_LEND: a group that does not fit frees the compute buffers of idle contexts on its devices (e.g. the
    // MTP or DFlash draft context, idle while the target computes); they allocate them again at their next graph
    bool    lm_lend     = true;
    std::mutex compute_mtx; // held by encode / decode: another context only frees this one's compute buffers while it is idle
    int64_t lm_n_lent   = 0;
    size_t  lm_lent_bytes = 0;
    // the growth per member learned from a refused graph and the position its group ended at (the masks grow with it)
    size_t  lm_learned_pm  = 0;
    int64_t lm_learned_pos = -1;
    llama_lm_refused_steps lm_learned_steps; // the same with one growth per position (LLAMA_MOE_LAYER_MAJOR_LEARN_STEPS)
    // LLAMA_MOE_PROMPT_LEND=1 (default off): a group that still does not fit borrows MoE cache slots for the prompt; their device
    // memory is unmapped while the prompt runs and mapped again, with the experts uploaded, before the next small ubatch
    // (llama_moe_cache::prompt_lend). _FRAC: at most this share of each cache group's slots (0.25); _MARGIN_MIB: asked beyond the
    // group's need (32)
    bool    lm_prompt_lend        = false;
    int32_t lm_window             = 0; // llama_set_prompt_window: the batches are decoded as with this n_batch, 0 = off
    int32_t lm_window_max         = 0; // the largest window set so far: the h_nextn rows that stay allocated cover it
    double  lm_prompt_lend_frac   = 0.25;
    size_t  lm_prompt_lend_margin = 32u << 20;
    int64_t lm_n_prompt_lend      = 0;
    size_t  lm_prompt_lent_bytes  = 0;
    // frees the compute buffers of the idle contexts on the devices of this one (16 MiB or more each), returns the freed size
    size_t lm_lend_idle();
    bool lm_lend_any = false; // see test_lend_idle
    static std::mutex                   lm_ctx_mtx;
    static std::vector<llama_context *> lm_ctxs;
    int64_t lm_n_union = 0;    // copies of the routed union of a group (sync mode)
    int64_t lm_n_union_kept = 0; // of these, copies that took the union of the copy before them (LLAMA_MOE_PROMPT_IDS_ONCE)
    bool lm_sync_mode = false; // the current group copies host experts when their split starts (no staging slots)
    bool lm_sync_ok   = true;  // LLAMA_MOE_LAYER_MAJOR_SYNC: sync mode allowed when the staging slots do not fit
    // sync mode: the ids of every member reading each host expert tensor of the merged graph, all computed before its first use
    // (an empty list: some are not, the whole tensor is copied); the copy holds only their union (LLAMA_MOE_LAYER_MAJOR_UNION)
    std::unordered_map<const ggml_tensor *, std::vector<const ggml_tensor *>> lm_union_ids;
    std::unordered_map<const ggml_tensor *, std::vector<std::pair<const ggml_tensor *, const ggml_tensor *>>> lm_union_readers; // these ids and the MUL_MAT_ID that reads them
    bool   lm_union_ok   = true;
    // the staging slots (whole copies, prefetched) are used only while the MoE cache holds less than this fraction of the host experts,
    // else a sync group copies the routed union, the cached experts on the device (LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX)
    double lm_whole_max  = 0.25;
    // LLAMA_MOE_PROMPT_PIPELINE=<staging slots>: layer-major prompt groups upload every expert outside the MoE cache on the
    // scheduler's copy queue, in layer order and that many tensors ahead, without waiting for the router (0: off)
    int     lm_pipe_depth  = 0;
    int64_t lm_pipe_n      = 0;    // groups that ran this way
    uint64_t lm_host_experts() const; // bytes of the experts in host memory
    double lm_cached_frac() const; // share of the host expert bytes in the MoE cache, -1 without host experts
    std::vector<llm_graph_result_ptr>    lm_res;
    ggml_backend_buffer_ptr              lm_arena;    // inputs of the group's ubatches
    std::vector<ggml_backend_buffer_ptr> lm_arena_old;
    size_t                               lm_arena_used = 0;
    bool lm_kept      = false; // LLAMA_MOE_PROMPT_KEEP: the grown compute buffers wait for the next group of the prompt
    bool lm_kept_host = false; // and the input arena with the graph results
    void lm_release_group_buffers();
    bool lm_keep_wanted() const;
    void lm_kept_drop();
    std::vector<uint8_t>                 lm_meta;
    int64_t lm_n_graphs = 0, lm_n_ubatches = 0, lm_n_fallback = 0, lm_n_seeded = 0, lm_n_split = 0;
    int64_t lm_n_whole = 0; // expert copies uploaded whole: the scheduler did not prefetch them
    // the auto off rule over groups with whole expert copies (LLAMA_MOE_LAYER_MAJOR_AUTO_OFF_TRIPS, llama-lm-auto-off.h)
    llama_lm_auto_off lm_off_state;
    // growth per member measured on the first range of earlier groups (LLAMA_MOE_PROMPT_LEND_SIZE_FROM_GROWTH, llama-lm-lend-size.h)
    llama_lm_growth_learned lm_growth_learned;
    llama_lm_learned lm_learned_other; // the same of the other kind of prompt (see set_prompt_window)
    // a merged graph is being allocated or computed: expert copies hold every expert
    bool lm_merged_active = false;
    // fewest ubatches of a merged graph refused for its compute buffer growth, and the end position of the batch that refused it
    size_t lm_refused_min = SIZE_MAX;
    int64_t lm_refused_pos = 0;
    int64_t lm_batch_end   = 0;
    // per-layer MoE cache seed of a merged graph, issued once the routing is computed
    struct lm_seed_layer {
        ggml_tensor * ids;
        const ggml_tensor * w_first;            // keys the layer's seed counts
        std::vector<const ggml_tensor *> ws;
        bool done = false;
    };
    bool lm_seed_active = false;
    std::unordered_map<const ggml_tensor *, lm_seed_layer> lm_ask;                                // ask node -> layer
    std::unordered_map<const ggml_tensor *, std::pair<ggml_backend_t, const ggml_tensor *>> lm_staged; // expert tensor -> (copy backend, copy)
    std::unordered_set<const ggml_tensor *> lm_seeded;
    static bool lm_eval_cb(ggml_tensor * t, bool ask, void * user_data);

public:
    // in-call checkpoints (llama_set_batch_cuts): forced ubatch boundaries of the next decode, and the state of one sequence
    // saved at each of them as llama_state_seq_get_data_ext would return it had the decode ended there
    struct cut_region {
        ggml_tensor * t;      // the tensor state_write read from
        size_t        offset; // as passed to write_tensor
        size_t        size;
        size_t        dst;    // offset in cut_snap::data
        bool          done;
    };
    // bytes that a graph fills later: resize leaves them as they are
    struct cut_alloc : std::allocator<uint8_t> {
        template <typename U> struct rebind { using other = cut_alloc; };
        template <typename U> void construct(U * p) noexcept { ::new ((void *) p) U; }
        template <typename U, typename... A> void construct(U * p, A &&... args) { ::new ((void *) p) U(std::forward<A>(args)...); }
    };
    struct cut_snap {
        int32_t   idx;         // batch index of the cut
        bool      ok = false;  // data holds the state at the cut
        llama_pos pos_min = -1;
        llama_pos pos_max = -1;
        std::vector<uint8_t>    data;
        std::vector<uint8_t, cut_alloc> raw; // the same bytes in place of data (LLAMA_CKPT_CUT_FAST=1)
        std::vector<cut_region> regions; // tensor bytes copied by a graph callback (layer-major groups)
    };
    std::vector<int32_t>  cut_req;           // for the next decode
    llama_seq_id          cut_req_seq   = -1;
    llama_state_seq_flags cut_req_flags = 0;
    llama_seq_id          cut_seq       = -1;
    llama_state_seq_flags cut_flags     = 0;
    std::vector<cut_snap> cut_snaps;         // of the current / last decode
    size_t                cut_next      = 0; // the next snapshot to take
    int32_t               cut_arm_snap  = -1; // process_ubatch arms this snapshot on its graph (LLAMA_CKPT_INCALL_GRAPH=1)
    std::unordered_map<const ggml_tensor *, std::vector<std::pair<size_t, size_t>>> cut_ask; // ask node -> (snapshot, region)

    // the state of cut_seq now (the decode synchronized): what llama_state_seq_get_data_ext would return
    void cut_take(cut_snap & cs);
    // the metadata now, with the tensor bytes left as regions to copy later
    void cut_record(cut_snap & cs);
    // asks for each region of snapshot si the last node of gf that writes it; false if a region has no writer in gf
    bool cut_arm(size_t si, ggml_cgraph * gf);
    // true when every region of cs was copied
    static bool cut_filled(const cut_snap & cs);
    static bool cut_eval_cb(ggml_tensor * t, bool ask, void * user_data);
private:
    static int lm_join();     // LLAMA_MOE_PROMPT_JOIN
    void lm_join_set(int n);  // tells the backends how many expert products may be joined

    // ubatches processed (0: none), < 0 on error with ret = the decode() return
    int decode_layer_major(llama_memory_context_i * mctx, int64_t n_outputs_all, int64_t n_tokens_all, int64_t & n_outputs_prev,
            int64_t & n_tokens_prev, bool & more, int & ret);

    void moe_cache_seed_begin(const llama_ubatch & ubatch, bool last_large, int64_t n_outputs_ub);
    void moe_cache_seed_end(const llama_ubatch & ubatch, int64_t n_outputs_ub);

    int64_t prefetch_min_batch = 256;

    // copies the whole host experts ahead of the routing (GGML_SCHED_PREFETCH_EXPERTS=1), off by default: a prompt routes to far fewer than all experts,
    // and on a slow host link (e.g. PCIe x4 with pageable mmap'ed weights) the extra bytes cost more than the overlap gains
    bool prefetch_experts = false;

    int64_t prefetch_n_tokens = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // LLAMA_ROWS_AHEAD, freed before the backends
    std::unique_ptr<llama_rows_ahead> rows_ahead;
    bool rows_ahead_checked = false;
    void rows_ahead_batch();
    std::vector<llama_token> next_tokens;
    llama_pos next_tokens_pos = -1;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // small ubatch graphs kept per size so alternating sizes are re-allocated, not rebuilt (LLAMA_GRAPH_SMALL_CACHE=0 disables)
    static constexpr uint32_t GF_SMALL_MAX  = 8;
    static constexpr uint32_t GF_SMALL_WAYS = 2;

    struct gf_small_tensor {
        ggml_tensor *         t;
        ggml_tensor *         src[GGML_MAX_SRC];
        void *                data;
        ggml_backend_buffer_t buffer;
        void *                extra;
        int32_t               flags;
        ggml_backend_t        backend;
    };

    struct gf_small_plan_free {
        void operator()(ggml_backend_sched_plan_t plan) const { ggml_backend_sched_plan_free(plan); }
    };

    struct gf_small_entry {
        llm_graph_result_ptr res;
        ggml_backend_sched_t sched = nullptr;
        uint64_t             epoch = 0;
        uint64_t             used  = 0;
        bool                 built = false;

        // the tensors as built: allocating rewrites them
        std::vector<gf_small_tensor> state;

        // the scheduler's split and allocation of the graph, saved when the next graph is selected: swapping the graph in again restores
        // them instead of splitting and allocating it (LLAMA_SCHED_SIZE_CACHE=0 disables)
        std::unique_ptr<ggml_backend_sched_plan, gf_small_plan_free> plan;
    };

    std::array<gf_small_entry, (GF_SMALL_MAX + 1)*2*GF_SMALL_WAYS> gf_small;

    gf_small_entry * gf_small_cur   = nullptr;
    uint64_t         gf_small_epoch = 1;
    uint64_t         gf_small_uses  = 0;

    // consecutive graphs with a MoE cache whose split could not be kept, see gf_small_moe
    uint32_t n_small_moe_unkept = 0;
    bool     small_moe_logged   = false;

    // whether the graphs of small ubatches are kept with a MoE cache too
    bool gf_small_moe() const;

    uint64_t n_small_plan_saves    = 0;
    uint64_t n_small_plan_restores = 0;
    uint64_t n_small_plan_stale    = 0;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // host buffer for the logits, probabilities and candidates of backend samplers
    ggml_backend_buffer_ptr buf_sampling;
    uint32_t                n_output_allocs = 0;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_nextn, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    // placeholders for the target tensors of a shared MTP head measured without a target, see cparams.tok_embd_tgt
    ggml_context_ptr        ctx_tgt_placeholder;
    ggml_backend_buffer_ptr buf_tgt_placeholder;
    // the draft of an MTP file whose output matrix is not the target's after all: its own one, in the buffer above
    ggml_tensor * load_shared_output();

    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    bool                    h_nextn_grown = false; // see h_nextn_dev_fit()

    std::unique_ptr<llama_mtp_chain> mtp_chain; // made by the first mtp_chain_begin()
    bool mtp_chain_tried = false;

    std::vector<uint8_t> draft_head_full_seq; // [n_seq_max] seqs drafting with the full head, see llama_set_draft_head_full()
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;
    // pinned host memory for set_h_nextn_rows(), n_seq_max rows, see h_nextn_dev_alloc()
    ggml_backend_buffer_ptr buf_h_nextn_stage;
    size_t                  h_nextn_stage_used = 0;
    // pinned host memory for queued h_nextn readback (LLAMA_MTP_OVERLAP_TARGET=1)
    ggml_backend_buffer_ptr buf_h_nextn_read;
    size_t                  h_nextn_read_used  = 0;
    bool                    h_nextn_async      = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
