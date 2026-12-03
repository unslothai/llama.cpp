#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // the cache serves the ubatches of up to this many tokens, the larger ones (prompts) copy the experts they use
    static constexpr int64_t n_small_max = 32;

    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const;

    // before computing a ubatch of n_tokens tokens: moves the state of the cache between the host and the devices if the other side uses it
    // (small ubatches of the groups with the device lookup look up their slots on the device, see build_lookup)
    void prepare(int64_t n_tokens);

    // device copy of a small per-expert host tensor (bias) of a cached layer, nullptr if there is none
    ggml_tensor * get_resident(const ggml_tensor * t) const;

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // true if t is a slot map (host memory that changes between graph computations)
    bool is_slot_map(const ggml_tensor * t) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 0. for large ubatches of a cached layer: the selected experts as a graph output, so that the end of a prompt can seed the cache
    //    with the experts most used by the last large ubatch; returns selected_experts otherwise (LLAMA_MOE_CACHE_SEED=0: always)
    ggml_tensor * build_seed_ids(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    //    small ubatches of the layers whose device can map the host experts look up their slots on the device (LLAMA_MOE_CACHE_DEVICE=0: never)
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache, -n if a run of n cached experts is too short to copy
    // with regions != nullptr, every cached run is appended to regions instead of being copied (and is not counted)
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last, std::vector<ggml_backend_copy_region> * regions = nullptr);

    // for large batches: count the copies of a batch of the experts of w issued by the caller (copies from the cache and uploads)
    void count_batch(const ggml_tensor * w, const std::vector<ggml_backend_copy_region> & regions);

    // for large batches: count a ubatch of more than 32 tokens (for the copy statistics)
    void count_large_ubatch();

    // for large batches: count the experts of w uploaded from host memory (one copy call)
    void count_upload(const ggml_tensor * w, size_t n_experts, size_t bytes);

    // for large batches: admit the most used experts of the layer of w, counts[e] is the number of tokens routed to expert e
    // must be called for each expert tensor of the layer after dst is filled, the slots are filled from dst
    // staged[e]: expert e was copied to dst for this ubatch (only those can fill a slot)
    void seed(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * dst, const std::vector<int32_t> & counts, const std::vector<bool> & staged);

    // after the graph is computed: drop the admissions of layers that were not seeded for all of their expert tensors
    void seed_end();

    // LLAMA_MOE_CACHE_SEED_CHECK=1 (debug): after the seeding ubatch is synchronized, compare the seeded slots with the host experts
    bool seed_check() const;
    void seed_verify();

    // routing of an earlier large ubatch of the prompt, used to seed when the seeding ubatch copies all experts without reading its ids (counts[e] = tokens routed to e)
    void set_seed_counts(const ggml_tensor * w, const std::vector<int32_t> & counts);
    const std::vector<int32_t> * get_seed_counts(const ggml_tensor * w) const; // nullptr if there are none for the layer of w
    void clear_seed_counts();
    bool has_seed_counts() const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
