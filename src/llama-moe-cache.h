// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

struct llama_model;
struct llm_graph_context;
struct llama_test_moe_cache_borrow_info;
class llama_moe_prompt_cpu;

struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    bool          biases;            // the gate or up projection of the experts has a bias
};

struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr

    // two passes: slots has -1 for the experts that are copied to the cache within the graph, slots_miss has their slots and -1 for the others
    // the first pass reads the cache while the experts are copied, the second pass follows the copies
    ggml_tensor * slots_miss = nullptr;

    // [n_expert_used, n_tokens] misses of a lookup within the graph that the cache computes from the host experts while the graph runs,
    // -1 for the other experts, or nullptr
    ggml_tensor * host_ids = nullptr;

    // the copies and the book op of a device without side streams: build_experts adds them after the host call, so that the host computes
    // while the device copies
    ggml_tensor * late[2] = { nullptr, nullptr };
};

using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// LLAMA_KV_LEND_CARRY=1 (see llama_context::kv_lend_grow): what a cache held, to fill a new cache of the same model and devices
// that is made for another budget, so it does not start empty (see llama_moe_cache::carry_export / carry_import)
struct llama_moe_cache_carry {
    struct group {
        std::vector<int32_t> layers;
        int32_t n_expert = 0;
        std::vector<float>   crf;      // the ClassLRU state of the group, see moe_cache_lru
        std::vector<int64_t> last_use;
        std::vector<int64_t> clock;
        std::vector<std::pair<int32_t, int8_t>> keys; // (key, class list) of the cached experts, the one evicted last first
    };
    std::vector<group> groups;

    size_t n_keys() const {
        size_t n = 0;
        for (const auto & g : groups) {
            n += g.keys.size();
        }
        return n;
    }
};

// keeps recently and repeatedly used experts of MoE layers in CPU memory (host or other CPU buffers) in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
// for small ubatches the device does both within the graph, if it implements the ops and can read the host experts
// with a CPU share it then also calls the host from within the graph for the misses it leaves to the CPU, which are computed while the device computes the others
class llama_moe_cache {
public:
    static constexpr int64_t n_small_max = 32;

    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    // can_resize: with LLAMA_KV_LEND_KEEP=1 the device buffer is mapped in chunks if the backend can do that (see resize), which takes longer
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, enum llama_context_type ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT, bool can_resize = false);
    ~llama_moe_cache();

    ggml_backend_t backend(int32_t il) const;

    // before computing a ubatch of n_tokens tokens: moves the state of the cache between the host and the devices if the other side uses it
    void prepare(int64_t n_tokens);

    ggml_tensor * get_resident(const ggml_tensor * t) const;

    // true if some experts are in a CPU buffer that is not host memory: they can only be read from the cache
    static bool required(const llama_model & model);

    // the experts of w in the cache of its first binding (the device of its layer), nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the experts of w in the cache of the device of layer il, nullptr if w is not cached there
    // for borrowed layers, the banks of the graph being built, nullptr if it has none
    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il) const;

    // w is an expert tensor of a layer that is cached in the compute buffer (see borrow): a prompt that needs the buffer finds none of its experts cached
    bool in_compute_buffer(const ggml_tensor * w) const;

    // the host memory of w is page-locked for the device lookups of its layer: the device can read it in stream order, also from a mapped model file
    bool host_locked(const ggml_tensor * w) const;

    // the experts of w in the caches of all devices
    std::vector<ggml_tensor *> get_experts_all(const ggml_tensor * w) const;

    // a matmul that reads the cached experts of w runs on the device of the cache
    // unlike weights, the banks in a compute buffer do not keep the matmul on their device
    void set_matmul_backend(const llm_graph_context & g, ggml_tensor * mm, const ggml_tensor * w, int32_t il) const;

    bool is_slot_map(const ggml_tensor * t) const;

    ggml_tensor * build_seed_ids(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // true if the experts of layer il are looked up on the device within the graph g (not with random routing),
    // so that independent work built after the lookup overlaps the fills of the missed experts
    bool can_prefetch(const llm_graph_context & g, int32_t il) const;

    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const;

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, ggml_backend_sched_t sched = nullptr);

    // LLAMA_MOE_CACHE_EARLY_RESIDENT=1 and a graph with an early lookup was built, and the answer to ggml_backend_sched_early_readback_callback
    bool early_resident() const;
    bool early_readback(ggml_backend_t backend, const ggml_cgraph * split_graph, const ggml_cgraph * next_graph,
            const ggml_tensor * next_weight, const ggml_tensor * next_weight_cpy, int * node_after, const ggml_tensor ** src, void ** dst,
            ggml_backend_event_t * event);

    // returns the number of experts copied, 0 if expert e is not in the cache, -n if a run of n cached experts is too short to copy
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last, std::vector<ggml_backend_copy_region> * regions = nullptr);

    void count_batch(const ggml_tensor * w, const std::vector<ggml_backend_copy_region> & regions);

    void count_large_ubatch();

    void count_upload(const ggml_tensor * w, size_t n_experts, size_t bytes);

    // true if w is a later visit of a looped layer whose experts are cached: large batches copy them on the device
    // these visits never seed the cache, so its contents do not change; LLAMA_MOE_CACHE_LOOP_COPY=0 uploads all of their experts
    bool has_loop_copies(const ggml_tensor * w) const;

    // statistics of the copies of such a visit
    void count_loop_copies(const ggml_tensor * w, const std::vector<ggml_backend_copy_region> & regions, bool batched);

    // must be called for each expert tensor of the layer after dst is filled, the slots are filled from dst
    void seed(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * dst, const std::vector<int32_t> & counts, const std::vector<bool> & staged);

    // seed() for a caller that writes the new experts into their slots itself, called before it copies anything of w: fills has (expert, slot).
    // The slots can hold experts that copy_experts gave for this copy. No fills where seed() would do nothing
    void seed_slots(ggml_backend_t backend, const ggml_tensor * w, const std::vector<int32_t> & counts, const std::vector<bool> & staged,
            std::vector<std::pair<int32_t, int32_t>> & fills);

    void seed_end();

    // the most experts of the layer of w that a seed admits
    size_t n_seed(const ggml_tensor * w) const;

    // fills the empty cache at load (LLAMA_MOE_CACHE_WARM=0 disables)
    void warm();

    // references to the page locks and device mappings of the host experts: the memory stays locked as long as the returned object lives, so
    // a cache of the same model that replaces this one does not lock it again (45 GiB: 2 to 4 s)
    std::shared_ptr<void> hold_host_locks() const;

    // the cached experts and the ClassLRU state of every group (the device state is read back first); empty if nothing is cached
    llama_moe_cache_carry carry_export();

    // fill this cache, still empty, with the experts of carry (a cache of the same model and devices), the ones the old cache
    // would have evicted last first, as many as its groups hold, and take over their ClassLRU state; the uploads are queued on
    // the cache's backends and waited for. Returns the bytes uploaded; n_carried / n_dropped count the experts
    size_t carry_import(const llama_moe_cache_carry & carry, size_t & n_carried, size_t & n_dropped);

    // KV lending with LLAMA_KV_LEND_KEEP=1 (see llama_context::kv_lend_grow_keep): the device buffer of the cache is mapped in chunks
    bool resizable() const;

    // make the cache as large as one made for `size` bytes, up to the size it was made with, and keep its experts: the ones that would be
    // evicted first are dropped, the others move on the device where they have to, and the memory behind them goes back to the device
    // (or comes back). false: nothing changed. The caller reserves again before the next graph: the graphs made before read other slots
    bool resize(size_t size, size_t & n_moved, size_t & n_dropped);

    // true: a resize() found no device memory for the state of the lookup within the graph. The cache is right but slow: make it again
    bool resize_lost() const;

    size_t device_size() const; // device memory of the cache now, without the experts in the compute buffers
    size_t n_cached();          // experts in the slots (the device state is read back first)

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
    bool has_device_mapping(const ggml_tensor * w) const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // fill the empty slots of every group with whole layers, front to back, until each group is full, once, after borrowing
    // LLAMA_MOE_CACHE_WARMUP=0 disables it
    void warmup();

    // prompt-time loans (LLAMA_MOE_PROMPT_LEND=1, the device buffers of the cache allocated lendable): evict the experts of windows of
    // slots of the groups on backend's device (each group at most max_frac of its slots) and give the whole chunks of device memory
    // under them back to the device, about `bytes`; the device is synchronized first. Returns the bytes unmapped (0: nothing lent).
    // The context returns the loan before selecting the next small graph. prepare() leaves any failed returns for the
    // next ubatch so lookup ownership stays fixed during execution (LLAMA_MOE_PROMPT_LEND_RETRY_SAFE=0 retries in prepare()).
    size_t prompt_lend(ggml_backend_t backend, size_t bytes, double max_frac);
    // map the lent memory again and upload the evicted experts (async on the cache's backend); false if some memory could not be
    // mapped (it stays lent, its slots unused, and is retried)
    bool prompt_return();
    // the same, but a window stays lent while mapping it would leave less than reserve bytes free on its device
    bool prompt_return(size_t reserve);
    bool prompt_lendable() const;
    bool prompt_loaned() const; // some slots are lent
    // LLAMA_MOE_PROMPT_CHAIN_LAYER: device memory for the uploads of a prompt, one place of about `bytes` per expert tensor of a layer. It is the
    // memory of a window of slots (at most max_frac of a group): their experts are evicted and come back with prompt_return(), as after a loan,
    // but the memory stays mapped, so the free device memory does not change. The same places until then; empty if no group has the slots
    struct stage_place {
        ggml_tensor * t;
        size_t offset;
        size_t size;
    };
    const std::vector<stage_place> & prompt_stage(ggml_backend_t backend, size_t bytes, double max_frac);
    size_t idle_fill(size_t max_bytes); // between requests: experts for the slots that a prompt loan gave back empty
    size_t prompt_lent() const;

    // borrowing: each device caches its last layers in the part of its compute buffer that only the large ubatches use
    // the graphs of small ubatches have the banks as their first tensors, the large ubatches overwrite them

    // the largest ubatch that copies no host experts to a device, 0 if none
    uint32_t borrow_n_tokens() const;

    // the same for one device of a model, before a cache exists: 0 also if the device cannot lend its compute buffer (see borrow_backends)
    static uint32_t borrow_n_tokens(const llama_model & model, ggml_backend_dev_t dev);

    // the devices that can lend their compute buffer
    std::vector<ggml_backend_t> borrow_backends() const;

    // borrow up to size bytes of the compute buffer of the device, once per context
    // plan_only: nothing moves to the compute buffer, borrow_size gives what would (for a model that is loaded without allocations)
    void borrow(ggml_backend_t backend, size_t size, bool plan_only = false);
    bool borrow_active() const;

    // the context asked this cache once (borrow_backends): a cache that is made again (KV lending, the layer-major reserve) asks again
    bool borrow_asked() const;

    // size of the experts that the compute buffer of a device holds, nullptr for all the devices
    size_t borrow_size(ggml_backend_dev_t dev) const;

    // the banks must be filled again, e.g. a graph without them used the compute buffer
    void borrow_invalidate();

    // add the banks to the graph of a small ubatch (decoder: not an encoder graph)
    void build_borrow(const llm_graph_context & g, bool decoder) const;

    llama_test_moe_cache_borrow_info borrow_info(ggml_backend_dev_t dev) const;

    // LLAMA_MOE_PROMPT_CPU=1: the CPU computes part of the uncached experts of the large ubatches, else nullptr
    llama_moe_prompt_cpu * prompt_cpu() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
    std::unique_ptr<llama_moe_prompt_cpu> pc;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
