// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "ggml.h"
#include "llama.h"
#include "llama-cpp.h"

#include <string>
#include <vector>

enum common_params_fit_status {
    COMMON_PARAMS_FIT_STATUS_SUCCESS = 0, // found allocations that are projected to fit
    COMMON_PARAMS_FIT_STATUS_FAILURE = 1, // could not find allocations that are projected to fit
    COMMON_PARAMS_FIT_STATUS_ERROR   = 2, // a hard error occurred, e.g. because no model could be found at the specified path
};

// a second model that shares the devices of the main model, e.g. a draft model
//   - its context follows the context of the main model, so its memory is measured again whenever that context changes
//   - shares_model tells the fit that the weights are already counted in the main model, as for an MTP context
//   - backend_sampling adds the backend sampler of the speculative decoder to the measured draft graph
//   - shares_compute tells the fit that its context is created with the context of the main model as its ctx_other: the two
//     then use the same compute buffers if both can (see llama_get_compute_shareable), and only the larger ones are counted
struct common_fit_extra_model {
    std::vector<std::string> paths_model;
    llama_model_params * mparams;
    llama_context_params * cparams;
    bool shares_model;
    bool shares_compute;
    bool backend_sampling = true; // the speculative decoder offloads draft sampling to the backend (its default)
};

// fits mparams and cparams to free device memory (assumes system memory is unlimited)
//   - returns true if the parameters could be successfully modified to fit device memory
//   - this function is NOT thread safe because it modifies the global llama logger state
//   - only parameters that have the same value as in llama_default_model_params are modified
//     with the exception of the context size which is modified if and only if equal to 0
common_params_fit_status common_fit_params(
     const std::vector<std::string> & paths_model,
                 llama_model_params * mparams,
               llama_context_params * cparams,
                              float * tensor_split,          // writable buffer for tensor split, needs at least llama_max_devices elements
   llama_model_tensor_buft_override * tensor_buft_overrides, // writable buffer for overrides, needs at least llama_max_tensor_buft_overrides elements
                             size_t * margins,               // margins of memory to leave per device in bytes
                           uint32_t   n_ctx_min,             // minimum context size to set when trying to reduce memory use
       const common_fit_extra_model * extra,                  // model to fit alongside the main one, nullptr if there is none
                               bool   moe_cache_auto,        // set llama_context_params::moe_cache_size from the free memory
                     ggml_log_level   log_level);            // minimum log level to print during fitting, lower levels go to debug log

// to call after common_fit_params, returns the new n_ubatch
// grows cparams->n_ubatch in powers of 2 up to n_ubatch_max (at most 2048 and n_ctx) without changing the weights or the context
// it stops when a device would go below its margin, system memory below 1 GiB, or the context memory would grow
uint32_t common_fit_n_ubatch(
     const std::vector<std::string> & paths_model,
           const llama_model_params * mparams,
               llama_context_params * cparams,
                       const size_t * margins,       // margins of memory to leave per device in bytes
                           uint32_t   n_ubatch_max,  // largest n_ubatch to try
       const common_fit_extra_model * extra,         // model to fit alongside the main one, nullptr if there is none
                               bool   extra_follows, // the extra context has no n_ubatch of its own and grows with the main one
                            int64_t   host_free,     // available system memory in bytes, -1 to skip the host check
                     ggml_log_level   log_level);

// MoE cache v2 (opt-in, LLAMA_MOE_CACHE_V2=1), to call after common_fit_n_ubatch, returns the new n_ubatch
// a MoE cache that does not hold every expert uploads the experts it misses once per prompt ubatch, so the prompt ubatch grows
// (to 2048 or more, up to n_ubatch_max, raising n_batch with it) and the cache gives up the growth (twice above 2048, as headroom
// for the backend pools): cparams->moe_cache_size shrinks by it, so the device keeps its margin. Only with one device, a cache in
// use (experts in host memory), no context growth (sliding-window cache), at most frac of the cache taken and system memory above
// 1 GiB; n_ubatch is left as is otherwise
uint32_t common_fit_n_ubatch_moe_cache(
     const std::vector<std::string> & paths_model,
           const llama_model_params * mparams,
               llama_context_params * cparams,
                       const size_t * margins,       // margins of memory to leave per device in bytes
                           uint32_t   n_ubatch_max,  // largest n_ubatch to try
                             double   frac,          // largest share of the cache the growth may take
                            int64_t   host_free,     // available system memory in bytes, -1 to skip the host check
                     ggml_log_level   log_level);

// print estimated memory to stdout
void common_fit_print(
     const std::vector<std::string> & paths_model,
                 llama_model_params * mparams,
               llama_context_params * cparams);

void common_memory_breakdown_print(const llama_context * ctx);

// devices the last common_fit_params left below their free memory target, e.g. the context is fixed by --fit-ctx and nothing
// more could move to system memory: the fit still loads, so a projector or draft model loaded next goes into the missing memory
struct common_fit_shortfall {
    ggml_backend_dev_t dev;
    int64_t deficit; // bytes below the target
    int64_t extra;   // bytes of the extra (draft) model the fit placed on the device
    int64_t free;    // projected free bytes, negative if even this placement does not fit
};

std::vector<common_fit_shortfall> common_fit_last_shortfalls();

// used by the fit: record the projection of a device, warn when it is below its target
void common_fit_note_device(ggml_backend_dev_t dev, int64_t projected_free, int64_t target, int64_t extra);
void common_fit_reset_shortfalls();

// bytes of a device's free memory target the server can still move to the CPU (the projector); the fit shrinks n_ubatch only for
// the part of a shortfall that these and the extra model on the device cannot cover
void common_fit_set_sidecar(ggml_backend_dev_t dev, int64_t bytes);
bool common_fit_shortfalls_covered();

// bytes of that target the encoder can take from the compute buffers of the main model (LLAMA_SHARE_ENCODER_BUFFERS=1): where the context
// allows it, the fit counts the larger of the two
void common_fit_set_encoder_compute(ggml_backend_dev_t dev, int64_t bytes);

// whether an encoder with a compute buffer of this size is worth the sharing: the encoder waits for the text that is still computed, a few ms
// per picture. LLAMA_SHARE_ENCODER_MIN_MIB, default 96
bool common_fit_encoder_worth_sharing(int64_t bytes);
// smallest n_ubatch the fit may step down to: n_ubatch itself (no step-down) when it is not the default or LLAMA_FIT_UBATCH_STEPDOWN=0
uint32_t common_fit_ubatch_min(uint32_t n_ubatch);
// available system memory in bytes, -1 if unknown (Linux: MemAvailable capped by the cgroup v2 limit; Windows: min(available
// physical, commit left); macOS: free + inactive + purgeable pages)
int64_t common_fit_host_free();
// the weights in system memory are mapped from the file (page cache), not allocated
bool common_fit_weights_mapped(const llama_model_params * mparams);
// last rung of the fit: a device still below its target after the sidecars move and n_ubatch reached its floor, or system memory
// below host_need + uma_used (integrated GPU buffers) + 1 GiB, fails the fit and refuses the load (no late out-of-memory abort); LLAMA_FIT_ALLOW_SHORTFALL=1 only warns
void common_fit_check_shortfall(llama_model_params * mparams, int64_t host_free, int64_t host_need, int64_t uma_used);
// true (and logs why) if the last fit refused the load: the caller must not load the model
bool common_fit_refuses_load();
// the split of the draft model over its devices when the last fit measured it (free memory, the loader default then) into
// tensor_split[0..n); false if there is none (one device, an explicit split, no draft) or LLAMA_FIT_DRAFT_SPLIT=0
bool common_fit_extra_split(float * tensor_split, size_t n);
// device memory each further context (draft, projector) takes on dev beyond its buffers (backend, cuBLAS handle and workspace)
int64_t common_fit_backend_overhead(ggml_backend_dev_t dev);
// integrated GPUs with weights mapped in system memory: with LLAMA_FIT_IGPU_MAPPED_RESERVE_MIB set (auto or MiB; off by default),
// add common_fit_igpu_mapped_reserve to their target in margins (used by the fit)
// dev_free: free memory per device, model_total: weight bytes of the whole model
void common_fit_add_igpu_mapped_reserve(const std::vector<ggml_backend_dev_t> & devs, const std::vector<int64_t> & dev_free,
        int64_t model_total, bool weights_mapped, std::vector<int64_t> & margins);

// one row of the memory breakdown: a device, the host or another buffer type
struct common_memory_breakdown_row {
    enum kind_t { DEVICE, HOST, BUFFER_TYPE };

    kind_t      kind = DEVICE;
    std::string name;        // device or buffer type name, "Host" for the host row
    std::string description; // device description, empty otherwise
    int64_t     total = 0;   // device memory in bytes, 0 unless kind == DEVICE
    int64_t     free  = 0;   // free device memory in bytes, 0 unless kind == DEVICE
    size_t      model   = 0; // bytes held by this context, by kind of buffer
    size_t      context = 0;
    size_t      compute = 0;
};

// memory a model needs at the min and max context --fit may pick
struct common_memory_reports {
    uint32_t n_ctx_train = 0;
    uint32_t n_ctx_max   = 0; // the largest context that fits the free device memory right now
    uint32_t n_ctx_min   = 0; // --fit-ctx (the smallest context --fit may pick), with the placement set in params
    std::vector<common_memory_breakdown_row> info_max; // breakdown at n_ctx_max
    std::vector<common_memory_breakdown_row> info_min; // breakdown at n_ctx_min
};

// rows of common_memory_breakdown_print: model devices first, then host
std::vector<common_memory_breakdown_row> common_memory_breakdown_rows(const llama_context * ctx);

// load model + context with no_alloc and return the memory breakdown, params are used as-is
// n_ctx_train and n_ctx are optional outputs; throws on failure
std::vector<common_memory_breakdown_row> common_fit_measure(
     const std::vector<std::string> & paths_model,
           const llama_model_params * mparams,
         const llama_context_params * cparams,
                           uint32_t * n_ctx_train,
                           uint32_t * n_ctx,
                     ggml_log_level   log_level);

struct common_params;

// measure min and max without allocating, params may be modified as with --fit; throws on failure
common_memory_reports common_measure_memory(common_params & params);

// after a successful --fit with the layer split on 2+ GPUs: load on the GPU with the most free memory alone (-sm none) if it
// holds the whole model, context, compute and extra model within its margin (LLAMA_FIT_ONE_GPU=0 disables)
void common_fit_one_gpu(
                      common_params & params,
                 llama_model_params & mparams,
               llama_context_params & cparams,
       const common_fit_extra_model * extra,
                     ggml_log_level   log_level);

struct common_device_memory_data {
    int64_t total;
    int64_t free;
    size_t  model;
    size_t  context;
    size_t  compute;
    size_t  model_lazy; // part of model that is read on demand from the mapped file and not loaded (host only)
    uint32_t moe_borrow_n_tokens; // ubatches of up to this many tokens leave the compute buffer to the MoE cache, 0 if it is not lent (devices only)
    size_t  moe_borrow; // size of the experts that the MoE cache keeps in the compute buffer while only such ubatches run (devices only)
    bool    compute_shareable; // the context and one that is paired with it on the same devices (e.g. a draft context) use the same compute buffers
    bool    encoder_shareable; // the encoder of a projector uses the compute buffers of the context, see llama_get_compute_encoder_shareable
};

using common_device_memory_data_vec = std::vector<common_device_memory_data>;

// the model and the context of a measurement, loaded with no_alloc
// for a caller that measures a second context which is created with this one as its ctx_other:
// the context of some draft models (e.g. DFlash) cannot be created without the context of its target
struct common_fit_loaded {
    llama_model_ptr   model;
    llama_context_ptr ctx; // declared last, so it is freed before the model
};

// Load a model + context with no_alloc and return the per-device memory breakdown.
// loaded: if not null, it receives the model and the context, which are freed otherwise
common_device_memory_data_vec common_get_device_memory_data(
     const std::vector<std::string> & paths_model,
           const llama_model_params * mparams,
         const llama_context_params * cparams,
    std::vector<ggml_backend_dev_t> & devs,
                           uint32_t & hp_ngl,
                           uint32_t & hp_ngl_skip,
                           uint32_t & hp_n_ctx_train,
                           uint32_t & hp_n_expert,
                  common_fit_loaded * loaded,
                     ggml_log_level   log_level); // log_level goes last

// unified memory: the free memory an integrated GPU keeps once the host weights no placement moves (the input layer, for example a
// per-layer embedding table of 11-20 GB) are resident in the same memory. host_avail is the free host memory (-1 if unknown: the
// resident bytes are subtracted from dev_free instead)
int64_t common_fit_uma_free(int64_t dev_free, int64_t host_avail, int64_t host_resident);

// unified memory: the part of an integrated GPU's memory that cannot be host RAM, a BIOS carve-out (dedicated VRAM, e.g. 96 GB of a
// 128 GB Strix Halo given to the GPU in firmware, so the OS sees 32 GB). The GPU's reported total then exceeds the host's total
// memory, and at least the difference is device memory the host input layer does not compete for. Counted only when the excess is
// at least max(4 GiB, host_total / 8); 0 = no carve-out (or unknown)
int64_t common_fit_uma_dedicated(int64_t dev_total, int64_t host_total);

// common_fit_uma_free for a device with `dedicated` bytes of carve-out: only the rest of its free memory is capped by the host
int64_t common_fit_uma_free_dedicated(int64_t dev_free, int64_t dedicated, int64_t host_avail, int64_t host_resident);

// unified memory: whether the load maps the input-layer weights instead of holding them resident (then common_fit_uma_free is not
// applied). auto_maps: load mode auto maps on these devices; mlock_maps: mmap+mlock counts as mapped (its lazily read tables are
// never locked)
bool common_fit_uma_load_maps(enum llama_load_mode load_mode, bool auto_maps, bool mlock_maps);
