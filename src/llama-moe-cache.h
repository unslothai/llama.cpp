#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    bool          biases;            // the gate or up projection of the experts has a bias
    mutable int32_t glu = -1;        // ggml_glu_op of a plain gated FFN of the experts (gate/up GLU, then down), -1 otherwise
};

struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr

    // two passes: slots has -1 for the experts that are copied to the cache within the graph, slots_miss has their slots and -1 for the others
    // the first pass reads the cache while the experts are copied, the second pass follows the copies
    ggml_tensor * slots_miss = nullptr;

    // CPU expert pool: the device lookup that leaves a share of the misses to the pool (slots has -1 for them), and the layer of the pool
    ggml_tensor * pool_lookup = nullptr;
    int32_t       pool_layer  = -1;
    // with the lookup within the graph: the element of pool_lookup where its CPU plane starts (else -1, the layout of the device lookup)
    int32_t       pool_cpu_off = -1;
};

using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

struct llama_moe_cache_stats {
    uint64_t hits   = 0;
    uint64_t misses = 0;
    uint64_t bytes  = 0; // uploaded on misses
};

// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
// for small ubatches the device does both within the graph, if it implements the ops and can read the host experts
class llama_moe_cache {
public:
    static constexpr int64_t n_small_max = 32;

    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, enum llama_context_type ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT);
    ~llama_moe_cache();

    ggml_backend_t backend(int32_t il) const;

    // before computing a ubatch of n_tokens tokens: moves the state of the cache between the host and the devices if the other side uses it
    void prepare(int64_t n_tokens);

    ggml_tensor * get_resident(const ggml_tensor * t) const;

    ggml_tensor * get_experts(const ggml_tensor * w) const;

    bool is_slot_map(const ggml_tensor * t) const;

    ggml_tensor * build_seed_ids(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, ggml_backend_sched_t sched = nullptr);

    // returns the number of experts copied, 0 if expert e is not in the cache, -n if a run of n cached experts is too short to copy
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last, std::vector<ggml_backend_copy_region> * regions = nullptr);

    void count_batch(const ggml_tensor * w, const std::vector<ggml_backend_copy_region> & regions);

    void count_large_ubatch();

    void count_upload(const ggml_tensor * w, size_t n_experts, size_t bytes);

    // must be called for each expert tensor of the layer after dst is filled, the slots are filled from dst
    void seed(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * dst, const std::vector<int32_t> & counts, const std::vector<bool> & staged);

    void seed_end();

    // fills the empty cache at load (LLAMA_MOE_CACHE_WARM=0 disables)
    void warm();

    bool seed_check() const;
    void seed_verify();

    void set_seed_counts(const ggml_tensor * w, const std::vector<int32_t> & counts);
    const std::vector<int32_t> * get_seed_counts(const ggml_tensor * w) const;
    void clear_seed_counts();
    bool has_seed_counts() const;

    // for large batches: queue an upload of size bytes at offset of the host experts w to the copy dst of w with direct I/O
    // returns false if direct I/O is not used for w
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size);

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(ggml_backend_t backend);

    // true if upload_experts reads with direct I/O
    bool direct_io() const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // prompt-time loans (LLAMA_MOE_PROMPT_LEND=1, the device buffers of the cache allocated lendable): evict the experts of windows of
    // slots of the groups on backend's device (each group at most max_frac of its slots) and give the whole chunks of device memory
    // under them back to the device, about `bytes`; the device is synchronized first. Returns the bytes unmapped (0: nothing lent).
    // The loan goes back by itself before the next ubatch of up to n_small_max tokens (prepare), or by prompt_return.
    size_t prompt_lend(ggml_backend_t backend, size_t bytes, double max_frac);
    // map the lent memory again and upload the evicted experts (async on the cache's backend); false if some memory could not be
    // mapped (it stays lent, its slots unused, and is retried)
    bool prompt_return();
    bool prompt_lendable() const;
    bool prompt_loaned() const; // some slots are lent
    size_t prompt_lent() const;

    // cumulative lookups of ubatches up to n_small_max tokens (host and device), the large batch copies are not included
    // read_device = false: the device counters of the last read, no device call (e.g. from a signal handler mid graph)
    llama_moe_cache_stats get_stats(bool read_device = true) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
