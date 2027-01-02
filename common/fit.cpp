#include "fit.h"
#include "fit-moe-cache.h"
#include "fit-loop.h"

#include <cstdlib>
#include <cstring>

#include "common.h"
#include "json.h"
#include "llama-cpp.h"
#include "log.h"
#include "fit-host-budget.h"

#include "../src/llama-ext.h"
#include "fit-fine.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <cassert>
#include <cstdlib>
#include <stdexcept>
#include <cinttypes>
#include <memory>
#include <cstdlib>
#include <map>
#include <cstring>
#include <functional>
#include <set>
#include <string>
#include <type_traits>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// this enum is only used in llama_params_fit_impl but needs to be defined outside of it to fix a Windows compilation issue
// enum to identify part of a layer for distributing its tensors:
enum common_layer_fraction_t {
    LAYER_FRACTION_NONE = 0, // nothing
    LAYER_FRACTION_ATTN = 1, // attention
    LAYER_FRACTION_UP   = 2, // attention + up
    LAYER_FRACTION_GATE = 3, // attention + up + gate
    LAYER_FRACTION_MOE  = 4, // everything but sparse MoE weights
};

static std::string g_fit_refusal; // why the last fit refused the load, empty if it did not
static bool g_fit_keeps_user_overrides = false; // the fit works around tensor overrides of the user: what they leave short is a warning, not a refusal

// a measurement that throws ends the fit with an error and leaves the params unfitted; common_fit_refuses_load() then stops the
// load, which would otherwise put the whole model on the device. A measurement error the fit handles (the draft model fits
// without it) is followed by more measurements, so only the last one counts
static thread_local bool g_fit_measure_failed = false; // the last measurement threw
static thread_local bool g_fit_error          = false; // the last fit ended with an exception out of a failed measurement
struct common_fit_measure_guard {
    int n_uncaught = std::uncaught_exceptions();
    ~common_fit_measure_guard() { g_fit_measure_failed = std::uncaught_exceptions() > n_uncaught; }
};
// set around one measurement: receives llama_model_lazy_bytes of the measured model (weights read on demand, never resident)
static size_t * g_fit_lazy_bytes_out = nullptr;
struct common_fit_lazy_bytes_scope {
    explicit common_fit_lazy_bytes_scope(size_t * out) { g_fit_lazy_bytes_out = out; }
    ~common_fit_lazy_bytes_scope() { g_fit_lazy_bytes_out = nullptr; }
};
struct common_fit_impl_guard {
    int n_uncaught = std::uncaught_exceptions();
    common_fit_impl_guard() { g_fit_error = false; g_fit_measure_failed = false; }
    ~common_fit_impl_guard() { g_fit_error = std::uncaught_exceptions() > n_uncaught && g_fit_measure_failed; }
};
static std::vector<float> g_fit_extra_split; // free MiB of each device of the extra model when it was measured (its default split)

class common_params_fit_exception : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// --moe-cache-mib auto keeps the layer split instead of a MoE cache when the split would hold at least this share of the expert weights in device memory (calibrated in the measurements on the pull request)
static constexpr double MOE_CACHE_AUTO_MAX_RESIDENT = 0.80;

// with a draft model every decode step verifies several tokens: the split runs its CPU expert layers for all of them, while the
// cache uploads a missed expert once per step, so on CUDA the split is kept only when it holds nearly every expert
// (RTX 4090, Qwen4-35B-A3B UD-Q4_K_XL + DFlash, 83% resident: the cache decodes 16-29% faster and reads 8K prompts 6% faster,
// 512-token prompts 47% slower); LLAMA_MOE_CACHE_AUTO_DRAFT_RESIDENT sets that share, 0 keeps MOE_CACHE_AUTO_MAX_RESIDENT
static constexpr double MOE_CACHE_AUTO_DRAFT_MAX_RESIDENT = 0.95;

static double common_fit_moe_cache_max_resident(const common_fit_extra_model * extra, ggml_backend_dev_t dev) {
    if (extra == nullptr || dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
            strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") != 0) {
        return MOE_CACHE_AUTO_MAX_RESIDENT;
    }
    double share = MOE_CACHE_AUTO_DRAFT_MAX_RESIDENT;
    if (const char * env = getenv("LLAMA_MOE_CACHE_AUTO_DRAFT_RESIDENT"); env != nullptr && *env != '\0') {
        char * end = nullptr;
        const double v = strtod(env, &end);
        if (end == env || *end != '\0' || !(v >= 0.0)) {
            LOG_WRN("%s: ignoring LLAMA_MOE_CACHE_AUTO_DRAFT_RESIDENT=%s\n", __func__, env);
        } else {
            share = v;
        }
    }
    return share > 0.0 ? std::max(share, MOE_CACHE_AUTO_MAX_RESIDENT) : MOE_CACHE_AUTO_MAX_RESIDENT;
}

// Vulkan: the MoE cache decodes slower than the plain fit split (RX 9060 XT 16 GB, Qwen4-35B-A3B UD-Q4_K_XL spilled:
// MTP 3 decode 10.7 tok/s with the cache vs 27.5 with the split), so --moe-cache-mib auto uses no cache there;
// LLAMA_MOE_CACHE_AUTO_VULKAN=1 keeps the cache. An explicit --moe-cache-mib N is not affected.
static bool common_fit_moe_cache_auto_vulkan_allowed() {
    static const bool allowed = [] {
        const char * env = getenv("LLAMA_MOE_CACHE_AUTO_VULKAN");
        return env != nullptr && atoi(env) != 0;
    }();
    return allowed;
}

// --moe-cache-mib auto: the cache is allocated in whole expert slots, so a budget that overshoots the target by less than a slot
// measures the same after a 1 MiB step and the plain overshoot steps can stall above the target. After those MOE_CACHE_AUTO_TRIES
// tries the back-off keeps shrinking with a step that doubles from 2 MiB per try (at most 8 GiB in total), ending at a smaller cache
// that fits instead of no cache. LLAMA_MOE_CACHE_AUTO_BACKOFF=0 restores giving up after the plain tries.
static constexpr int MOE_CACHE_AUTO_TRIES         = 4;
static constexpr int MOE_CACHE_AUTO_BACKOFF_TRIES = 12;

bool common_fit_moe_cache_backoff_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_MOE_CACHE_AUTO_BACKOFF");
        return env == nullptr || *env == '\0' || atoi(env) != 0;
    }();
    return enabled;
}

int common_fit_moe_cache_plain_tries() {
    return MOE_CACHE_AUTO_TRIES;
}

int64_t common_fit_moe_cache_search(
        int64_t cache, int64_t cache_min, bool backoff,
        const std::function<int64_t(int64_t cache, int64_t & cache_cap)> & measure, int64_t & cache_tested, int * n_tried) {
    const int64_t MiB = 1024*1024;
    cache_tested = cache;
    if (n_tried) {
        *n_tried = 0;
    }
    const int n_tries = MOE_CACHE_AUTO_TRIES + (backoff ? MOE_CACHE_AUTO_BACKOFF_TRIES : 0);
    for (int i = 0; i < n_tries && cache_min > 0 && cache >= cache_min; i++) {
        cache_tested = cache;
        int64_t cache_cap = INT64_MAX;
        const int64_t overshoot = measure(cache, cache_cap);
        if (n_tried) {
            *n_tried = i + 1;
        }
        if (overshoot <= 0) {
            return cache;
        }
        int64_t step = GGML_PAD(overshoot, MiB);
        if (i >= MOE_CACHE_AUTO_TRIES - 1) {
            // the next try is a back-off try
            step = std::max(step, (2*MiB) << (i - (MOE_CACHE_AUTO_TRIES - 1)));
        }
        cache -= step;
        if (cache_cap != INT64_MAX) {
            cache = std::min(cache, cache_cap);
            cache -= cache % MiB;
        }
    }
    return 0;
}

// RAII: send llama logs below min_level to the debug log
struct common_fit_log_scope {
    common_fit_log_scope(ggml_log_level min_level) : min_level(min_level) {
        llama_log_get(&original_logger.callback, &original_logger.user_data);
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            const common_fit_log_scope * self = (const common_fit_log_scope *) user_data;
            const ggml_log_level level_eff = level >= self->min_level ? level : GGML_LOG_LEVEL_DEBUG;
            self->original_logger.callback(level_eff, text, self->original_logger.user_data);
        }, this);
    }

    ~common_fit_log_scope() {
        llama_log_set(original_logger.callback, original_logger.user_data);
    }

    common_fit_log_scope(const common_fit_log_scope &) = delete;
    common_fit_log_scope & operator=(const common_fit_log_scope &) = delete;

private:
    struct {
        ggml_log_callback callback;
        void * user_data;
    } original_logger;
    ggml_log_level min_level;
};

// CPU extra buffers (e.g. repacked weights): host RAM that is neither a host buffer nor a model device
struct common_fit_cpu_extra {
    size_t total = 0;
    size_t model = 0;
};

// RAII: common_get_device_memory_data_impl adds the CPU extra buffers it measures in this scope to out
static thread_local common_fit_cpu_extra * common_fit_cpu_extra_out = nullptr;
struct common_fit_cpu_extra_scope {
    common_fit_cpu_extra_scope(common_fit_cpu_extra & out) : prev(common_fit_cpu_extra_out) {
        common_fit_cpu_extra_out = &out;
    }
    ~common_fit_cpu_extra_scope() {
        common_fit_cpu_extra_out = prev;
    }
    common_fit_cpu_extra_scope(const common_fit_cpu_extra_scope &) = delete;
    common_fit_cpu_extra_scope & operator=(const common_fit_cpu_extra_scope &) = delete;

private:
    common_fit_cpu_extra * prev;
};

// Metal reports a GPU, but its buffers are system RAM on Apple Silicon
static bool common_fit_dev_is_apple_metal(ggml_backend_dev_t dev) {
#if defined(__APPLE__) && defined(__aarch64__)
    return strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "MTL") == 0;
#else
    (void) dev;
    return false;
#endif
}

// free host memory as seen by the OS in bytes, -1 if unknown
static int64_t common_fit_host_avail() {
#if defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        return int64_t(status.ullAvailPhys);
    }
#elif defined(__linux__)
    // the CPU device reports free == total on Linux, MemAvailable is what can still be allocated
    FILE * f = fopen("/proc/meminfo", "r");
    if (f != nullptr) {
        char line[256];
        long long kb = -1;
        while (fgets(line, sizeof(line), f) != nullptr) {
            if (sscanf(line, "MemAvailable: %lld kB", &kb) == 1) {
                break;
            }
        }
        fclose(f);
        if (kb >= 0) {
            return int64_t(kb) * 1024;
        }
    }
#endif
    return -1;
}

bool common_fit_uma_load_maps(enum llama_load_mode load_mode, bool auto_maps, bool mlock_maps) {
    switch (load_mode) {
        case LLAMA_LOAD_MODE_MMAP:       return true;
        // the lazily read tables (which the unmapped measurement counts as input) are mapped and never locked
        case LLAMA_LOAD_MODE_MMAP_MLOCK: return mlock_maps;
        // load mode auto maps the model only where every device supports mmap (an integrated GPU does not)
        case LLAMA_LOAD_MODE_AUTO:       return auto_maps;
        default:                         return false;
    }
}

int64_t common_fit_uma_free(int64_t dev_free, int64_t host_avail, int64_t host_resident) {
    if (host_resident <= 0) {
        return dev_free;
    }
    if (host_avail < 0) {
        return std::max<int64_t>(dev_free - host_resident, 0);
    }
    return std::min(dev_free, std::max<int64_t>(host_avail - host_resident, 0));
}

int64_t common_fit_uma_dedicated(int64_t dev_total, int64_t host_total) {
    if (dev_total <= 0 || host_total <= 0) {
        return 0;
    }
    // only a clear excess counts: rounding, a small carve-out next to a GTT limit at the RAM size or a driver that reports a little
    // more than the RAM it maps keep the old cap
    const int64_t excess = dev_total - host_total;
    const int64_t min_excess = std::max<int64_t>(int64_t(4) << 30, host_total / 8);
    return excess >= min_excess ? excess : 0;
}

int64_t common_fit_uma_free_dedicated(int64_t dev_free, int64_t dedicated, int64_t host_avail, int64_t host_resident) {
    const int64_t capped = common_fit_uma_free(dev_free, host_avail, host_resident);
    if (dedicated <= 0) {
        return capped;
    }
    return std::min(dev_free, std::max<int64_t>(dedicated, 0) + capped);
}

static std::vector<llama_device_memory_data> common_get_device_memory_data_impl(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        common_fit_loaded * loaded,
        ggml_log_level log_level, // log_level goes last, before the optional output
        size_t * moe_cache_min_size = nullptr) {
    common_fit_log_scope log_scope(log_level);
    common_fit_measure_guard measure_guard;

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model * model = common_model_load(paths_model, mparams_copy);
    if (model == nullptr) {
        throw std::runtime_error("failed to load model");
    }
    if (g_fit_lazy_bytes_out != nullptr) {
        *g_fit_lazy_bytes_out = llama_model_lazy_bytes(model);
    }

    llama_context * ctx = llama_init_from_model(model, *cparams);
    if (ctx == nullptr) {
        llama_model_free(model);
        throw std::runtime_error("failed to create llama_context from model");
    }

    // a draft measured next to its target (ctx_other set by common_fit_draft_target): the speculative decoder turns on
    // nextn embeddings for DFlash/DSpark/Eagle3 drafts after creating them and installs the backend samplers only on
    // those (not on DFlash2 / LiliCorr), so do the same and reserve again: the breakdown below then covers the compute
    // graph the draft actually runs with
    if (cparams->ctx_other != nullptr) {
        const bool spec_draft = llama_model_target_layer_ids_n(model) > 0;
        char buf[32] = {};
        const bool is_lilicorr = llama_model_meta_val_str(model, "lilicorr.candidate_topk", buf, sizeof(buf)) >= 0 && std::atoi(buf) > 0;
        const bool is_dflash2  = llama_model_dflash_selector_top_k(model) > 0;
        if (!spec_draft || is_dflash2 || is_lilicorr) {
            for (size_t i = 0; i < cparams->n_samplers; i++) {
                llama_set_sampler(ctx, cparams->samplers[i].seq_id, nullptr);
            }
        }
        if (spec_draft) {
            llama_set_embeddings_nextn(ctx, true, /*masked*/ !is_dflash2 && !is_lilicorr);
        }
        llama_sched_reserve(ctx);
    }

    const size_t nd = llama_model_n_devices(model);
    std::vector<llama_device_memory_data> ret(nd + 1);
    ret.back().model_lazy = llama_model_lazy_size(model);
    for (size_t i = 0; i < nd; i++) {
        ret[i].moe_borrow_n_tokens = llama_model_moe_cache_borrow_n_tokens(model, llama_model_get_device(model, i));
        ret[i].moe_borrow          = llama_get_moe_cache_borrow_size(ctx, llama_model_get_device(model, i));
    }
    for (llama_device_memory_data & dmd : ret) {
        dmd.compute_shareable = llama_get_compute_shareable(ctx);
        dmd.encoder_shareable = llama_get_compute_encoder_shareable(ctx);
    }

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    for (const auto & [buft, mb] : memory_breakdown) {
        if (ggml_backend_buft_is_host(buft)) {
            ret.back().mb.model   += mb.model;
            ret.back().mb.context += mb.context;
            ret.back().mb.compute += mb.compute;
            continue;
        }

        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            continue;
        }
        if (common_fit_cpu_extra_out && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            common_fit_cpu_extra_out->total += mb.model + mb.context + mb.compute;
            common_fit_cpu_extra_out->model += mb.model;
        }
        for (size_t i = 0; i < nd; i++) {
            if (dev == llama_model_get_device(model, i)) {
                ret[i].mb.model   += mb.model;
                ret[i].mb.context += mb.context;
                ret[i].mb.compute += mb.compute;
                break;
            }
        }
    }

    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error("no CPU backend found");
        }
        size_t free;
        size_t total;
        ggml_backend_dev_memory(cpu_dev, &free, &total);
        ret.back().free  = free;
        ret.back().total = total;
    }
    for (size_t i = 0; i < nd; i++) {
        ggml_backend_dev_t dev = llama_model_get_device(model, i);

        size_t free;
        size_t total;
        ggml_backend_dev_memory(dev, &free, &total);

        // Some non-GPU accelerator backends, such as BLAS, report 0/0 and rely on
        // the host-memory fallback. For GPU-like backends, keep 0/0 so --fit does
        // not assign anything to a device with an unknown memory budget.
        if (free == 0 && total == 0) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                LOG_WRN("%s: device %s did not report memory; --fit will not use it\n",
                        __func__, ggml_backend_dev_name(dev));
            } else {
                free  = ret.back().free;
                total = ret.back().total;
            }
        }
        ret[i].free  = free;
        ret[i].total = total;
    }

    // unified memory (every device of the model an integrated GPU): the input-layer weights stay on the host (a per-layer embedding
    // table of 11-20 GB), and unless the load maps them or reads them lazily they are resident in the memory the GPU allocates from,
    // which the GPU's reported free memory does not show. Cap the free memory at the host memory left after them, split over the
    // integrated GPUs by their free memory. LLAMA_FIT_UMA_INPUT=0: the reported free memory, as before
    {
        static const bool uma_input = getenv("LLAMA_FIT_UMA_INPUT") == nullptr || atoi(getenv("LLAMA_FIT_UMA_INPUT")) != 0;
        bool    all_igpu = nd > 0;
        bool    all_mmap = true;
        int64_t sum_free = 0;
        for (size_t i = 0; i < nd; i++) {
            ggml_backend_dev_t dev = llama_model_get_device(model, i);
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);
            all_igpu = all_igpu && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
            all_mmap = all_mmap && props.caps.mmap_support;
            sum_free += int64_t(ret[i].free);
        }
        // LLAMA_FIT_UMA_MLOCK_MAPPED=0: mmap+mlock counts as unmapped, as before
        static const bool mlock_mapped = getenv("LLAMA_FIT_UMA_MLOCK_MAPPED") == nullptr || atoi(getenv("LLAMA_FIT_UMA_MLOCK_MAPPED")) != 0;
        const bool mapped = common_fit_uma_load_maps(mparams->load_mode, all_mmap && llama_supports_mmap(), mlock_mapped);
        size_t input = 0;
        size_t lazy  = 0;
        llama_model_host_fixed_weights(model, &input, &lazy);
        // a BIOS carve-out (the GPU reports more memory than the host has) is dedicated VRAM: only the rest is capped by the host.
        // LLAMA_FIT_UMA_DEDICATED=0: cap all of it, as before
        static const bool uma_dedicated = getenv("LLAMA_FIT_UMA_DEDICATED") == nullptr || atoi(getenv("LLAMA_FIT_UMA_DEDICATED")) != 0;
        if (uma_input && all_igpu && !mapped && input > 0 && sum_free > 0) {
            const int64_t host_avail = common_fit_host_avail();
            for (size_t i = 0; i < nd; i++) {
                const double  share = double(ret[i].free) / double(sum_free);
                const int64_t avail = host_avail < 0 ? -1 : int64_t(double(host_avail) * share);
                const int64_t dedicated = uma_dedicated ? common_fit_uma_dedicated(int64_t(ret[i].total), int64_t(ret.back().total)) : 0;
                const int64_t cap   = common_fit_uma_free_dedicated(int64_t(ret[i].free), dedicated, avail, int64_t(double(input) * share));
                if (dedicated > 0) {
                    LOG_INF("%s: %s reports %" PRId64 " MiB total vs. %" PRId64 " MiB of system memory: %" PRId64 " MiB is dedicated "
                            "(BIOS carve-out) and not capped by free system memory (LLAMA_FIT_UMA_DEDICATED=0 caps it)\n", __func__,
                            ggml_backend_dev_name(llama_model_get_device(model, i)), int64_t(ret[i].total)/(1024*1024),
                            int64_t(ret.back().total)/(1024*1024), dedicated/(1024*1024));
                }
                LOG_DBG("%s: unified memory: %s reports %" PRId64 " MiB free, %zu MiB of input-layer weights resident on the host "
                        "(%zu MiB lazy), host memory available %" PRId64 " MiB -> %" PRId64 " MiB\n", __func__,
                        ggml_backend_dev_name(llama_model_get_device(model, i)), int64_t(ret[i].free)/(1024*1024), input/(1024*1024),
                        lazy/(1024*1024), host_avail < 0 ? int64_t(-1) : host_avail/(1024*1024), cap/(1024*1024));
                ret[i].free = size_t(std::max<int64_t>(cap, 0));
            }
        }
    }

    devs.clear();
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devs.push_back(llama_model_get_device(model, i));
    }

    // without MTP the NextN layers hold no weights but the model loader still counts them for n_gpu_layers
    hp_ngl_skip    = mparams->load_mtp ? 0 : llama_model_n_layer_nextn(model);
    hp_ngl         = llama_model_n_layer_weights(model);
    hp_ngl        += mparams->load_mtp ? llama_model_n_layer_nextn(model) : 0;
    hp_n_ctx_train = llama_model_n_ctx_train(model);
    hp_n_expert    = llama_model_n_expert(model);

    // looped layers share their weights and move to a device once: count the layers that hold weights, whatever the count above includes
    hp_ngl         = std::min<uint32_t>(hp_ngl, llama_model_n_layer_weights(model) + llama_model_n_layer_nextn(model) - hp_ngl_skip);
    // Inkling-2-Mini visits blocks 6-17 three times per token: when its experts spill, keep those banks
    // on the GPU first. Only ordinary single-GPU fits, without an explicit placement or a cache.
    // LLAMA_FIT_LOOP_EXPERTS=0 restores the plain layer order.
    const char * loop = std::getenv("LLAMA_FIT_LOOP_EXPERTS");
    if (!(loop && std::strcmp(loop, "0") == 0) && nd == 1 && hp_ngl == 24 && hp_n_expert == 128 &&
            cparams->moe_cache_size == 0 && !mparams->kv_overrides &&
            (!mparams->tensor_buft_overrides || !mparams->tensor_buft_overrides->pattern) &&
            ggml_backend_dev_type(devs[0]) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        ret[0].prefer_loop_experts = common_fit_inkling_loop([&](const char * key, const char * value) {
            char buf[32];
            return llama_model_meta_val_str(model, key, buf, sizeof(buf)) >= 0 && std::strcmp(buf, value) == 0;
        });
    }

    if (moe_cache_min_size) {
        *moe_cache_min_size = llama_model_moe_cache_min_size(model);
    }

    common_memory_breakdown_print(ctx);

    if (loaded != nullptr) {
        loaded->ctx.reset(ctx);
        loaded->model.reset(model);
    } else {
        llama_free(ctx);
        llama_model_free(model);
    }

    return ret;
}

// the same without the loaded model
static std::vector<llama_device_memory_data> common_get_device_memory_data_impl(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level) {
    return common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_ngl_skip, hp_n_ctx_train, hp_n_expert, nullptr, log_level);
}

std::vector<common_memory_breakdown_row> common_fit_measure(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        uint32_t * n_ctx_train,
        uint32_t * n_ctx,
        ggml_log_level log_level) {
    common_fit_log_scope log_scope(log_level);

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model_ptr model(common_model_load(paths_model, mparams_copy));
    if (!model) {
        throw std::runtime_error("failed to load model");
    }

    llama_context_ptr ctx(llama_init_from_model(model.get(), *cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create llama_context from model");
    }

    if (n_ctx_train) {
        *n_ctx_train = llama_model_n_ctx_train(model.get());
    }
    if (n_ctx) {
        *n_ctx = llama_n_ctx(ctx.get());
    }

    return common_memory_breakdown_rows(ctx.get());
}

common_memory_reports common_measure_memory(common_params & params) {
    const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
    const std::vector<std::string> paths_model = params.model.get_paths();

    common_memory_reports res;

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    // max: what --fit picks now, no-op with -fit off
    auto mparams_fit = mparams;
    auto cparams_fit = cparams;
    common_fit_apply(params, mparams_fit, cparams_fit);
    res.info_max = common_fit_measure(paths_model, &mparams_fit, &cparams_fit, &res.n_ctx_train, &res.n_ctx_max, log_level);

    // min: the smallest context --fit may pick (--fit only changes n_ctx when it is 0)
    uint32_t n_ctx_min = cparams.n_ctx;
    if (n_ctx_min == 0 && params.fit_params) {
        const uint32_t n_streams = cparams.kv_unified ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
        // -c 0 sets fit_params_min_ctx to UINT32_MAX, cap at n_ctx_train like --fit
        n_ctx_min = (uint32_t) std::min<uint64_t>(
            uint64_t(params.fit_params_min_ctx) * n_streams,
            uint64_t(res.n_ctx_train) * n_streams);
    }
    if ((n_ctx_min == 0 || n_ctx_min >= res.n_ctx_max) && cparams_fit.n_ubatch != cparams.n_ubatch) {
        // same context, but the minimum is a refit that keeps the default ubatch
        cparams_fit.n_ubatch = cparams.n_ubatch;
        res.info_min = common_fit_measure(paths_model, &mparams_fit, &cparams_fit, nullptr, &res.n_ctx_min, log_level);
    } else if (n_ctx_min == 0 || n_ctx_min >= res.n_ctx_max) {
        // nothing to reduce, or -fit off with the trained context
        res.n_ctx_min = res.n_ctx_max;
        res.info_min  = res.info_max;
    } else {
        // the fit may have moved the model onto one GPU (common_fit_one_gpu), measure min there too
        mparams.split_mode = params.split_mode;
        mparams.main_gpu   = params.main_gpu;
        cparams.n_ctx = n_ctx_min;
        res.info_min  = common_fit_measure(paths_model, &mparams, &cparams, nullptr, &res.n_ctx_min, log_level);
    }

    return res;
}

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
        ggml_log_level log_level) {
    std::vector<llama_device_memory_data> impl = common_get_device_memory_data_impl(
            paths_model, mparams, cparams, devs, hp_ngl, hp_ngl_skip, hp_n_ctx_train, hp_n_expert, loaded, log_level);

    common_device_memory_data_vec ret(impl.size());
    for (size_t i = 0; i < impl.size(); i++) {
        ret[i].total   = impl[i].total;
        ret[i].free    = impl[i].free;
        ret[i].model   = impl[i].mb.model;
        ret[i].context = impl[i].mb.context;
        ret[i].compute = impl[i].mb.compute;
        ret[i].model_lazy = impl[i].model_lazy;
        ret[i].moe_borrow_n_tokens = impl[i].moe_borrow_n_tokens;
        ret[i].moe_borrow = impl[i].moe_borrow;
        ret[i].compute_shareable = impl[i].compute_shareable;
        ret[i].encoder_shareable = impl[i].encoder_shareable;
    }
    return ret;
}

// drafts that borrow token_embd/output from their target (DFlash, DSpark, Eagle3) cannot create a context on their
// own: while measuring such a draft, give it an allocation-free target context as ctx_other (its memory is counted with
// the main model, not here) and the backend top-k samplers the speculative decoder installs on the draft
struct common_fit_draft_target {
    llama_context_params * cparams_dft;
    llama_context_params   cparams_dft_orig;
    llama_model   * model = nullptr;
    llama_context * ctx   = nullptr;
    std::vector<llama_sampler *>         chains;
    std::vector<llama_sampler_seq_config> configs;

    common_fit_draft_target(const std::vector<std::string> & paths_model, const llama_model_params * mparams, const llama_context_params * cparams,
            llama_context_params * cparams_dft, bool backend_sampling, ggml_log_level log_level)
        : cparams_dft(cparams_dft), cparams_dft_orig(*cparams_dft) {
        struct user_data_t {
            ggml_log_callback callback;
            void * user_data;
            ggml_log_level min_level;
        } ud;
        llama_log_get(&ud.callback, &ud.user_data);
        ud.min_level = log_level;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            const user_data_t * ud = (const user_data_t *) user_data;
            ud->callback(level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG, text, ud->user_data);
        }, &ud);

        llama_model_params mparams_copy = *mparams;
        mparams_copy.no_alloc  = true;
        mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;
        model = common_model_load(paths_model, mparams_copy);
        if (model != nullptr) {
            ctx = llama_init_from_model(model, *cparams);
        }
        llama_log_set(ud.callback, ud.user_data);
        if (ctx == nullptr) {
            return; // the draft is measured on its own, as before
        }

        cparams_dft->ctx_other = ctx;
        if (backend_sampling && cparams_dft->n_samplers == 0) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) std::max<uint32_t>(1, cparams_dft->n_seq_max); ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));
                chains.push_back(chain);
                configs.push_back({ seq_id, chain });
            }
            cparams_dft->samplers   = configs.data();
            cparams_dft->n_samplers = configs.size();
        }
    }

    // what add_hookup measured with the extra model of the current fit
    static inline thread_local std::vector<llama_device_memory_data> hookup;

    // what the speculative decoder adds to the target once the draft is attached (common_speculative_impl_draft_dflash and
    // eagle3): extraction of the target layers the draft reads grows the target's compute buffers, and DFlash/DSpark decoders
    // read them from a device buffer of n_layers x n_embd x n_batch floats on the target's output device
    // (llama_context::layer_inp_dev_alloc); added to dmds_extra (laid out on devs, host last). LLAMA_FIT_DRAFT_HOOKUP=0: off
    void add_hookup(const common_fit_extra_model * extra, const std::vector<ggml_backend_dev_t> & devs,
            std::vector<llama_device_memory_data> & dmds_extra, ggml_log_level log_level) {
        static const bool enabled = [] {
            const char * env = getenv("LLAMA_FIT_DRAFT_HOOKUP");
            return env == nullptr || atoi(env) != 0;
        }();
        if (!enabled || ctx == nullptr || dmds_extra.size() != devs.size() + 1) {
            return;
        }

        std::vector<int32_t> ids;
        char arch[64] = {0};
        {
            struct user_data_t {
                ggml_log_callback callback;
                void * user_data;
                ggml_log_level min_level;
            } ud;
            llama_log_get(&ud.callback, &ud.user_data);
            ud.min_level = log_level;
            llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
                const user_data_t * ud = (const user_data_t *) user_data;
                ud->callback(level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG, text, ud->user_data);
            }, &ud);
            llama_model_params mp = *extra->mparams;
            mp.no_alloc  = true;
            mp.load_mode = LLAMA_LOAD_MODE_NONE;
            llama_model * dft = common_model_load(extra->paths_model, mp);
            llama_log_set(ud.callback, ud.user_data);
            if (dft == nullptr) {
                return;
            }
            const int32_t * p = llama_model_target_layer_ids(dft);
            ids.assign(p, p + llama_model_target_layer_ids_n(dft));
            llama_model_meta_val_str(dft, "general.architecture", arch, sizeof(arch));
            llama_model_free(dft);
        }
        if (ids.empty()) {
            return;
        }

        auto dev_index = [&](ggml_backend_dev_t dev) {
            for (size_t id = 0; id < devs.size(); id++) {
                if (devs[id] == dev) {
                    return id;
                }
            }
            return devs.size(); // host
        };

        const llama_memory_breakdown before = llama_get_memory_breakdown(ctx);
        const int32_t n_layer = llama_model_n_layer(model);
        uint32_t n_inp     = 0;
        bool     ascending = true;
        for (size_t k = 0; k < ids.size(); k++) {
            ascending = ascending && (k == 0 || ids[k] > ids[k - 1]);
            if (ids[k] >= 0 && ids[k] < n_layer) {
                llama_set_embeddings_layer_inp(ctx, (uint32_t) ids[k], true);
                n_inp++;
            }
        }
        llama_sched_reserve(ctx);
        const llama_memory_breakdown after = llama_get_memory_breakdown(ctx);

        std::vector<int64_t> added(devs.size() + 1, 0);
        for (const auto & [buft, mb] : after) {
            const auto it = before.find(buft);
            const int64_t grown = int64_t(mb.compute) - (it == before.end() ? 0 : int64_t(it->second.compute));
            if (grown > 0) {
                added[dev_index(ggml_backend_buft_get_device(buft))] += grown;
            }
        }

        const char * dev_env = getenv("LLAMA_DFLASH_DEV");
        if (strcmp(arch, "dflash") == 0 && ascending && n_inp > 0 && (dev_env == nullptr || atoi(dev_env) != 0)) {
            const int64_t bytes = int64_t(n_inp) * llama_model_n_embd(model) * llama_n_batch(ctx) * int64_t(sizeof(float));
            ggml_backend_dev_t dev = llama_model_get_dev_output(model);
            added[dev == nullptr ? devs.size() : dev_index(dev)] += bytes;
        }

        for (size_t id = 0; id < added.size(); id++) {
            if (added[id] > 0) {
                dmds_extra[id].mb.context += added[id];
                LOG_TRC("%s: the draft's hookup on the target adds %" PRId64 " MiB on %s\n", __func__, added[id]/(1024*1024),
                    id < devs.size() ? ggml_backend_dev_name(devs[id]) : "the host");
            }
        }
    }

    ~common_fit_draft_target() {
        *cparams_dft = cparams_dft_orig;
        for (llama_sampler * chain : chains) {
            llama_sampler_free(chain);
        }
        llama_free(ctx);
        llama_model_free(model);
    }
};

// device memory each further context takes on dev beyond its buffers: its own backend, which on CUDA/HIP with the cuBLAS
// handle created at init (GGML_CUDA_BLAS_PREINIT) holds a handle and workspace. A first backend loads what the process shares
// (BLAS libraries), a second one shows the per-context part. Measured once per device; LLAMA_FIT_CTX_OVERHEAD=0: not counted
int64_t common_fit_backend_overhead(ggml_backend_dev_t dev) {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_FIT_CTX_OVERHEAD");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || dev == nullptr ||
            (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_IGPU)) {
        return 0;
    }
    static std::map<ggml_backend_dev_t, int64_t> measured;
    const auto it = measured.find(dev);
    if (it != measured.end()) {
        return it->second;
    }
    int64_t overhead = 0;
    ggml_backend_t first = ggml_backend_dev_init(dev, nullptr);
    if (first != nullptr) {
        size_t free0 = 0;
        size_t free1 = 0;
        size_t total = 0;
        ggml_backend_dev_memory(dev, &free0, &total);
        ggml_backend_t second = ggml_backend_dev_init(dev, nullptr);
        ggml_backend_dev_memory(dev, &free1, &total);
        if (second != nullptr) {
            overhead = std::max<int64_t>(0, int64_t(free0) - int64_t(free1));
            ggml_backend_free(second);
        }
        ggml_backend_free(first);
    }
    measured[dev] = overhead;
    if (overhead > 0) {
        LOG_INF("%s: each further context on %s takes %" PRId64 " MiB of device memory (LLAMA_FIT_CTX_OVERHEAD=0 to not count it)\n",
            __func__, ggml_backend_dev_name(dev), overhead/(1024*1024));
    }
    return overhead;
}

static std::vector<std::pair<ggml_backend_dev_t, int64_t>> g_fit_encoders; // per device: compute buffer of the projector, counted in the target

bool common_fit_encoder_worth_sharing(int64_t bytes) {
    static const int64_t min_mib = [] {
        const char * env = getenv("LLAMA_SHARE_ENCODER_MIN_MIB");
        return env != nullptr ? int64_t(atoi(env)) : int64_t(96);
    }();
    return bytes > 0 && bytes >= min_mib*1024*1024;
}

void common_fit_set_encoder_compute(ggml_backend_dev_t dev, int64_t bytes) {
    for (auto & enc : g_fit_encoders) {
        if (enc.first == dev) {
            enc.second = bytes;
            return;
        }
    }
    g_fit_encoders.push_back({ dev, bytes });
}

// compute: per device, the size of the compute buffers that the encoder can use. The free memory target counts the whole projector, so the
// smaller of the two is taken off here
static void common_fit_share_encoder(const std::vector<ggml_backend_dev_t> & devs, std::vector<llama_device_memory_data> & dmds, const std::vector<size_t> & compute) {
    static bool logged = false;
    for (const auto & [dev, bytes] : g_fit_encoders) {
        for (size_t id = 0; id < devs.size() && id < dmds.size(); id++) {
            if (devs[id] != dev || !dmds[id].encoder_shareable) {
                continue;
            }
            const size_t saved = std::min(compute[id], size_t(std::max<int64_t>(bytes, 0)));
            dmds[id].mb.compute -= saved;
            // launchers look for the first words of this line in the binary to know that the fit prices the sharing: keep them
            if (saved > 0 && !logged) {
                logged = true;
                LOG_INF("%s: projector shares compute buffers with the text model (LLAMA_SHARE_ENCODER_BUFFERS): saving %.1f MiB VRAM\n",
                    __func__, saved/(1024.0*1024.0));
            }
        }
    }
}

// the extra model runs in a context of its own: one backend overhead on each device of the extra model
static void common_fit_add_extra_ctx_overhead(const std::vector<ggml_backend_dev_t> & devs, const std::vector<ggml_backend_dev_t> & devs_extra,
        std::vector<llama_device_memory_data> & dmds_extra) {
    for (ggml_backend_dev_t dev : devs_extra) {
        for (size_t id = 0; id < devs.size(); id++) {
            if (devs[id] == dev) {
                dmds_extra[id].mb.context += common_fit_backend_overhead(dev);
                break;
            }
        }
    }
}

static void common_params_fit_impl(
        const std::vector<std::string> & paths_model, struct llama_model_params * mparams, struct llama_context_params * cparams,
        float * tensor_split, struct llama_model_tensor_buft_override * tensor_buft_overrides,
        size_t * margins_s, uint32_t n_ctx_min, const common_fit_extra_model * extra, bool moe_cache_auto,
        enum ggml_log_level log_level) {
    if (mparams->split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        throw common_params_fit_exception("llama_params_fit is not implemented for SPLIT_MODE_TENSOR, abort");
    }
    constexpr int64_t MiB = 1024*1024;
    common_fit_reset_shortfalls();
    g_fit_keeps_user_overrides = false;
    g_fit_refusal.clear();
    g_fit_extra_split.clear();
    common_fit_impl_guard impl_guard;
    // stable marker for callers that need to know this build prices sidecars and refuses before loading: bump on behavior changes
    LOG_INF("%s: fit ladder v1 (projector/draft spill, ubatch step-down, refusal before load, host budget, iGPU reserve, draft split, context overhead)\n", __func__);
    typedef std::vector<llama_device_memory_data> dmds_t;
    const llama_model_params default_mparams = llama_model_default_params();

    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nsk = 0; // number of skipped NextN layers, counted by the model loader but not by hp_ngl
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert

    // with non-unified kv, we need to take into account n_streams
    // for example, if memory can hold more than model's trained context size, we must extend the n_ctx to hold enough n_streams
    const uint32_t n_streams  = cparams->kv_unified ? 1 : std::max<uint32_t>(1, cparams->n_seq_max);
    const bool     n_ctx_auto = cparams->n_ctx == 0;

    dmds_t      dmds_extra;       // memory of the extra model, laid out on the devices of the main model
    uint32_t    n_ctx_extra = 0;  // context that memory was measured at
    std::string placement_extra;  // main model placement that memory was measured at, for a shared model

    // a context that shares the main model runs on its weights wherever the fit puts them, so its memory follows the placement of the main model as well as the context size
    auto placement_key = [&](const llama_model_params * mp) {
        std::string key = std::to_string(mp->n_gpu_layers);
        for (const llama_model_tensor_buft_override * o = mp->tensor_buft_overrides; o && o->pattern; o++) {
            key += std::string("|") + o->pattern + "=" + (o->buft ? ggml_backend_buft_name(o->buft) : "");
        }
        if (mp->tensor_split) {
            for (size_t id = 0; id < devs.size(); id++) {
                key += "|" + std::to_string(mp->tensor_split[id]);
            }
        }
        return key;
    };

    // the extra model competes for the same memory as the main model, add it to every measurement
    // its memory is measured again whenever the context it follows changes
    // mp is the main model placement the memory in dmds was measured at
    bool logged_share_compute = false;
    auto add_extra_memory_sum = [&](dmds_t & dmds, const llama_model_params * mp) {
        if (extra == nullptr) {
            return;
        }

        const std::string placement = extra->shares_model ? placement_key(mp) : std::string();
        if (dmds_extra.empty() || n_ctx_extra != cparams->n_ctx || placement_extra != placement) {
            std::vector<ggml_backend_dev_t> devs_extra;
            uint32_t ngl_extra = 0;
            uint32_t nsk_extra = 0;
            uint32_t nct_extra = 0;
            uint32_t nex_extra = 0;

            extra->cparams->n_ctx = cparams->n_ctx;

            LOG_TRC("%s: getting device memory data for the extra model at a context size of %" PRIu32 ":\n",
                __func__, cparams->n_ctx);

            std::unique_ptr<common_fit_draft_target> draft_target;
            if (!extra->shares_model) {
                draft_target.reset(new common_fit_draft_target(
                    paths_model, mparams, cparams, extra->cparams, extra->backend_sampling, log_level));
            }
            // at the placement the extra model is measured with, once per context size: a later placement with fewer target
            // layers on a device usually costs less there, so this errs toward over-pricing
            common_fit_draft_target::hookup = dmds_t(devs.size() + 1);
            if (draft_target) {
                draft_target->add_hookup(extra, devs, common_fit_draft_target::hookup, log_level);
            }

            dmds_t measured;
            try {
                // a paired context is created with the context of the main model as its ctx_other, and the context of some
                // draft models (e.g. DFlash) cannot be created without it: the main model stays loaded for this measurement
                common_fit_loaded loaded_main;
                if (extra->shares_compute) {
                    std::vector<ggml_backend_dev_t> devs_main;
                    uint32_t ngl_main = 0;
                    uint32_t nsk_main = 0;
                    uint32_t nct_main = 0;
                    uint32_t nex_main = 0;
                    common_get_device_memory_data_impl(
                        paths_model, mparams, cparams, devs_main, ngl_main, nsk_main, nct_main, nex_main, &loaded_main, log_level);
                }
                llama_context_params cparams_extra = *extra->cparams;
                cparams_extra.ctx_other = loaded_main.ctx.get();

                measured = common_get_device_memory_data_impl(
                    extra->paths_model, extra->shares_model ? mp : extra->mparams, &cparams_extra,
                    devs_extra, ngl_extra, nsk_extra, nct_extra, nex_extra, nullptr, log_level);
            } catch (const std::runtime_error & e) {
                // the extra model is optional, fit the main model alone rather than giving up
                LOG_WRN("%s: failed to measure the memory of the extra model, fitting without it: %s\n", __func__, e.what());
                dmds_extra = dmds_t(devs.size() + 1);
                n_ctx_extra     = cparams->n_ctx;
                placement_extra = placement;
                return;
            }

            dmds_extra = dmds_t(devs.size() + 1);
            dmds_extra.back().mb = measured.back().mb;

            // with no tensor split the loader splits a model by the free memory of its devices at load time; for a draft that is
            // after the target model took its share, so it lands elsewhere than measured here. Keep the split it was measured with.
            g_fit_extra_split.clear();
            bool split_default = true;
            for (size_t je = 0; extra->mparams->tensor_split != nullptr && je < devs_extra.size(); je++) {
                split_default = split_default && extra->mparams->tensor_split[je] == 0.0f;
            }
            if (!extra->shares_model && split_default && devs_extra.size() > 1) {
                for (size_t je = 0; je < devs_extra.size(); je++) {
                    g_fit_extra_split.push_back(float(std::max<int64_t>(measured[je].free, 0) / MiB));
                }
            }
            for (size_t je = 0; je < devs_extra.size(); je++) {
                for (size_t id = 0; id < devs.size(); id++) {
                    if (devs_extra[je] == devs[id]) {
                        dmds_extra[id].mb.model   += measured[je].mb.model;
                        dmds_extra[id].mb.context += measured[je].mb.context;
                        dmds_extra[id].mb.compute += measured[je].mb.compute;
                        break;
                    }
                }
            }
            common_fit_add_extra_ctx_overhead(devs, devs_extra, dmds_extra);
            if (extra->shares_model) {
                for (llama_device_memory_data & dmd : dmds_extra) {
                    dmd.mb.model = 0;
                }
            }
            for (llama_device_memory_data & dmd : dmds_extra) {
                dmd.compute_shareable = extra->shares_compute && devs_extra == devs && measured.back().compute_shareable;
            }

            n_ctx_extra     = cparams->n_ctx;
            placement_extra = placement;
        }

        for (size_t id = 0; id < dmds.size() && id < common_fit_draft_target::hookup.size(); id++) {
            dmds[id].mb.context += common_fit_draft_target::hookup[id].mb.context;
        }
        size_t saved_compute = 0;
        for (size_t id = 0; id < dmds.size(); id++) {
            // the two contexts use the same compute buffers if both can, see llama_get_compute_shareable
            const bool shared = dmds[id].compute_shareable && dmds_extra[id].compute_shareable;
            if (shared && id < devs.size()) {
                saved_compute += std::min(dmds[id].mb.compute, dmds_extra[id].mb.compute);
            }
            dmds[id].mb.model   += dmds_extra[id].mb.model;
            dmds[id].mb.context += dmds_extra[id].mb.context;
            dmds[id].mb.compute  = shared ? std::max(dmds[id].mb.compute, dmds_extra[id].mb.compute) : dmds[id].mb.compute + dmds_extra[id].mb.compute;
        }
        // launchers look for the first words of this line in the binary to know that the fit prices the sharing: keep them
        if (saved_compute > 0 && !logged_share_compute) {
            logged_share_compute = true;
            LOG_INF("%s: draft shares compute buffers with target (LLAMA_SHARE_COMPUTE_BUFFERS): charging max(target, draft) compute, saving %.1f MiB VRAM\n",
                __func__, saved_compute/double(MiB));
        }
    };
    auto add_extra_memory = [&](dmds_t & dmds, const llama_model_params * mp) {
        // the compute buffers an encoder can use: those of the main model, which can be those of the extra model too
        std::vector<size_t> compute;
        for (const llama_device_memory_data & dmd : dmds) {
            compute.push_back(dmd.mb.compute);
        }
        add_extra_memory_sum(dmds, mp);
        for (size_t id = 0; extra != nullptr && id < dmds.size() && id < dmds_extra.size(); id++) {
            if (dmds[id].compute_shareable && dmds_extra[id].compute_shareable) {
                compute[id] = dmds[id].mb.compute;
            }
        }
        common_fit_share_encoder(devs, dmds, compute);
    };

    // largest MoE cache keeping device 0 <= target with all routed experts in host RAM; mem_base = usage without a cache
    // host_base: host buffers of the same no-cache measurement, counted against the target on unified memory
    auto fit_moe_cache_auto = [&](const int64_t target, const int64_t mem_base, const int64_t host_base, const size_t min_size) {
        // a cache with the slots for the experts of only one token thrashes and is slower than no cache
        const int64_t cache_min = 2*int64_t(min_size);
        int64_t cache = target - mem_base;
        cache -= cache % MiB;
        int64_t cache_tested = 0;
        int     n_measured   = 0;
        // host experts and the cache share RAM on an iGPU and on Apple Silicon Metal (which reports a GPU)
        bool unified = ggml_backend_dev_type(devs[0]) == GGML_BACKEND_DEVICE_TYPE_IGPU;
#if defined(__APPLE__) && defined(__aarch64__)
        unified = unified || strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(devs[0])), "MTL") == 0;
#endif
        if (!common_fit_moe_cache_backoff_enabled()) {
            for (int i = 0; i < 4 && cache_min > 0 && cache >= cache_min; i++) {
                cparams->moe_cache_size = cache;
                cache_tested = cache;
                n_measured++;
                LOG_TRC("%s: getting device memory data with a MoE cache of %" PRId64 " MiB:\n", __func__, cache/MiB);
                dmds_t dmds;
                try {
                    dmds = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
                    add_extra_memory(dmds, mparams);
                } catch (...) {
                    // the caller loads with cparams->moe_cache_size, never leave an unmeasured size there
                    cparams->moe_cache_size = 0;
                    throw;
                }
                const int64_t used      = int64_t(dmds[0].mb.total()) + (unified ? int64_t(dmds.back().mb.total()) : 0);
                const int64_t overshoot = used - target;
                if (overshoot <= 0) {
                    // the cache caps itself at the host expert size, so this is a budget
                    LOG_INF("%s: moe cache auto: all routed experts in host RAM, cache budget %" PRId64 " MiB (margin %" PRId64 " MiB)\n",
                        __func__, cache/MiB, (int64_t(dmds[0].free) - used)/MiB);
                    return true;
                }
                cache -= GGML_PAD(overshoot, MiB);
                if (unified) {
                    // a budget above the cache's own cap does not move the measurement, so shrinking by the overshoot alone can stall
                    cache = std::min(cache, target - mem_base - int64_t(dmds.back().mb.total()));
                    cache -= cache % MiB;
                }
            }
        } else {
            int64_t used     = 0;
            int64_t dev_free = 0;
            auto measure = [&](const int64_t cache_try, int64_t & cache_cap) -> int64_t {
                cparams->moe_cache_size = cache_try;
                LOG_TRC("%s: getting device memory data with a MoE cache of %" PRId64 " MiB:\n", __func__, cache_try/MiB);
                dmds_t dmds;
                try {
                    dmds = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
                    add_extra_memory(dmds, mparams);
                } catch (...) {
                    // the caller loads with cparams->moe_cache_size, never leave an unmeasured size there
                    cparams->moe_cache_size = 0;
                    throw;
                }
                used     = int64_t(dmds[0].mb.total()) + (unified ? int64_t(dmds.back().mb.total()) : 0);
                dev_free = int64_t(dmds[0].free);
                if (unified) {
                    // a budget above the cache's own cap does not move the measurement, so shrinking by the overshoot alone can stall
                    cache_cap = target - mem_base - int64_t(dmds.back().mb.total());
                }
                return used - target;
            };
            const int64_t cache_fit = common_fit_moe_cache_search(
                cache, cache_min, common_fit_moe_cache_backoff_enabled(), measure, cache_tested, &n_measured);
            if (cache_fit > 0) {
                if (n_measured > common_fit_moe_cache_plain_tries()) {
                    LOG_INF("%s: moe cache auto: %" PRId64 " MiB did not fit, backed off to %" PRId64 " MiB after %d tries\n",
                        __func__, cache/MiB, cache_fit/MiB, n_measured);
                }
                // the cache caps itself at the host expert size, so this is a budget
                LOG_INF("%s: moe cache auto: all routed experts in host RAM, cache budget %" PRId64 " MiB (margin %" PRId64 " MiB)\n",
                    __func__, cache_fit/MiB, (dev_free - used)/MiB);
                return true;
            }
        }
        cparams->moe_cache_size = 0;
        // what the smallest useful cache would need against the budget
        const int64_t host_used = unified ? host_base : 0;
        const int64_t need      = mem_base + host_used + cache_min;
        if (cache_min <= 0) {
            LOG_INF("%s: moe cache auto: no layer of this placement can use a MoE cache, not using a MoE cache\n", __func__);
        } else if (need > target) {
            LOG_INF("%s: moe cache auto: budget %" PRId64 " MiB, needed %" PRId64 " MiB (%" PRId64 " without a cache%s, minimum cache %" PRId64 "), "
                "short by %" PRId64 " MiB, not using a MoE cache\n", __func__, target/MiB, need/MiB, (mem_base + host_used)/MiB,
                host_used > 0 ? " incl. host experts in shared memory" : "", cache_min/MiB, (need - target)/MiB);
        } else {
            LOG_INF("%s: moe cache auto: budget %" PRId64 " MiB, a cache of %" PRId64 " MiB still did not fit after %d measurements, not using a MoE cache\n",
                __func__, target/MiB, cache_tested/MiB, n_measured);
        }
        return false;
    };

    // step 1: get data for default parameters and check whether any changes are necessary in the first place

    LOG_TRC("%s: getting device memory data for initial parameters:\n", __func__);
    size_t moe_cache_min_size_user = 0; // minimum MoE cache for the user's placement, used with --cpu-moe
    dmds_t dmds_full = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level,
        moe_cache_auto ? &moe_cache_min_size_user : nullptr);

    // saturate instead of overflowing, this also preserves the UINT32_MAX sentinel of n_ctx_min:
    const uint32_t n_ctx_max       = (uint32_t) std::min<uint64_t>(uint64_t(hp_nct)    * n_streams, UINT32_MAX);
    const uint32_t n_ctx_min_total = (uint32_t) std::min<uint64_t>(uint64_t(n_ctx_min) * n_streams, UINT32_MAX);

    // llama_context would use only hp_nct in total for n_ctx == 0, resolve the context before measuring anything else:
    if (n_ctx_auto) {
        cparams->n_ctx = n_ctx_max;
        if (n_streams > 1) {
            LOG_TRC("%s: context size unset and KV cache not unified -> using %" PRIu32 " for %" PRIu32 " sequences:\n",
                __func__, n_ctx_max, n_streams);
            dmds_full = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
        }
    }
    add_extra_memory(dmds_full, mparams);

    const size_t nd = devs.size(); // number of devices

    if (moe_cache_auto && (hp_nex == 0 || nd != 1)) {
        LOG_WRN("%s: --moe-cache-mib auto needs a MoE model on a single GPU, not using a MoE cache\n", __func__);
        moe_cache_auto = false;
    }
    if (moe_cache_auto && strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(devs[0])), "Vulkan") == 0 &&
            !common_fit_moe_cache_auto_vulkan_allowed()) {
        LOG_WRN("%s: --moe-cache-mib auto: the MoE cache is slower than the fit split on Vulkan, not using a MoE cache "
            "(LLAMA_MOE_CACHE_AUTO_VULKAN=1 keeps it)\n", __func__);
        moe_cache_auto = false;
    }
    // a lone --cpu-moe is the placement auto would choose; any other override would silently give no cache
    const llama_model_tensor_buft_override * tbo_cli = mparams->tensor_buft_overrides;
    const bool has_tbo_cli = tbo_cli && tbo_cli[0].pattern;
    const bool user_cpu_moe = moe_cache_auto && has_tbo_cli && !tbo_cli[1].pattern &&
        strcmp(tbo_cli[0].pattern, LLM_FFN_EXPS_REGEX) == 0 && tbo_cli[0].buft == ggml_backend_cpu_buffer_type();
    if (moe_cache_auto && has_tbo_cli && !user_cpu_moe) {
        LOG_WRN("%s: --moe-cache-mib auto places the tensors itself, drop -ot/--n-cpu-moe or give a size, not using a MoE cache\n", __func__);
        moe_cache_auto = false;
    }

    std::vector<int64_t> margins; // this function uses int64_t rather than size_t for memory sizes to more conveniently handle deficits
    margins.reserve(nd);
    if (nd == 0) {
        margins.push_back(margins_s[0]);
    } else {
        for (size_t id = 0; id < nd; id++) {
            margins.push_back(margins_s[id]);
        }
    }
    {
        // integrated GPUs keep a reserve for the working set of the weights left mapped in system memory
        std::vector<int64_t> dev_free;
        int64_t model_total = int64_t(dmds_full.back().mb.model);
        for (size_t id = 0; id < nd; id++) {
            dev_free.push_back(dmds_full[id].free);
            model_total += int64_t(dmds_full[id].mb.model);
        }
        common_fit_add_igpu_mapped_reserve(devs, dev_free, model_total, common_fit_weights_mapped(mparams), margins);
    }

    std::vector<std::string> dev_names;
    {
        dev_names.reserve(nd);
        size_t max_length = 0;
        for (const auto & dev : devs) {
            std::string name = ggml_backend_dev_name(dev);
            name += " (";
            name += ggml_backend_dev_description(dev);
            name += ")";
            dev_names.push_back(name);
            max_length = std::max(max_length, name.length());
        }
        for (std::string & dn : dev_names) {
            dn.insert(dn.end(), max_length - dn.length(), ' ');
        }
    }

    // the MoE cache (--moe-cache-mib) has the lowest priority: it gets the device memory that is left once the layers are placed,
    // the requested size is only a cap; LLAMA_FIT_MOE_CACHE=0 restores the old behaviour, which kept the requested size and placed the layers around it
    // user tensor overrides (-ot, --cpu-moe, --n-cpu-moe) are then kept as constraints instead of aborting the fit
    const char * fit_moe_cache_env = getenv("LLAMA_FIT_MOE_CACHE");
    const bool   fit_moe_cache     = nd > 0 && hp_nex > 0 && cparams->moe_cache_size > 0 &&
        (fit_moe_cache_env == nullptr || atoi(fit_moe_cache_env) != 0);

    // the user overrides come first in every placement written below: the first matching pattern wins
    // auto starts with no cache, so its accepted --cpu-moe is kept here too, as an explicit size keeps it
    std::vector<llama_model_tensor_buft_override> tbo_user;
    if ((fit_moe_cache || user_cpu_moe) && mparams->tensor_buft_overrides) {
        for (const llama_model_tensor_buft_override * tbo = mparams->tensor_buft_overrides; tbo->pattern != nullptr; tbo++) {
            tbo_user.push_back(*tbo);
        }
    }

    // without a MoE cache the user overrides (-ot, --cpu-moe, --n-cpu-moe, also with --rpc) are kept as constraints too: an -ot that pins a
    // tensor used to abort the whole fit, so every layer stayed in device memory; LLAMA_FIT_USER_OVERRIDES=0 restores that abort
    // --moe-cache-mib auto keeps its own handling (it accepts only a lone --cpu-moe, which is the placement it writes)
    {
        const char * env = getenv("LLAMA_FIT_USER_OVERRIDES");
        const bool keep_user_overrides = nd > 0 && !fit_moe_cache && !moe_cache_auto && (env == nullptr || atoi(env) != 0);
        if (keep_user_overrides && tbo_user.empty() && mparams->tensor_buft_overrides) {
            for (const llama_model_tensor_buft_override * tbo = mparams->tensor_buft_overrides; tbo->pattern != nullptr; tbo++) {
                tbo_user.push_back(*tbo);
            }
            if (!tbo_user.empty()) {
                g_fit_keeps_user_overrides = true;
                LOG_INF("%s: keeping %zu tensor override(s) set by the user, fitting the rest around them (LLAMA_FIT_USER_OVERRIDES=0 disables)\n",
                    __func__, tbo_user.size());

                // the fit never moves a tensor the user placed, so weights the user put on a device that cannot hold them are an error here,
                // not a placement the load would fail on later: measure them with no layers in device memory
                const int32_t ngl_user = mparams->n_gpu_layers;
                mparams->n_gpu_layers = 0;
                const dmds_t dmds_user = common_get_device_memory_data_impl(
                    paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
                mparams->n_gpu_layers = ngl_user;
                for (size_t id = 0; id < nd; id++) {
                    const int64_t model_user = int64_t(dmds_user[id].mb.model);
                    if (model_user > dmds_user[id].free) {
                        throw common_params_fit_exception("the tensor overrides set by the user put " + std::to_string(model_user/MiB) +
                            " MiB of weights on " + dev_names[id] + ", more than its " + std::to_string(dmds_user[id].free/MiB) +
                            " MiB of free memory, abort");
                    }
                    if (model_user + margins[id] > dmds_user[id].free) {
                        LOG_WRN("%s: the tensor overrides set by the user put %" PRId64 " MiB of weights on %s: less than the %" PRId64
                            " MiB margin of its %" PRId64 " MiB of free memory is left\n",
                            __func__, model_user/MiB, dev_names[id].c_str(), margins[id]/MiB, dmds_user[id].free/MiB);
                    }
                }
            }
        }
    }

    // adds the memory of the extra contexts to the memory data d of the placement with model params mp: add_extra_memory takes the
    // placement where it is known (a shared context measured at the placement being tried), else the memory data only
    const auto add_extra_memory_at = [](auto & add, dmds_t & d, const llama_model_params * mp) {
        if constexpr (std::is_invocable_v<decltype(add), dmds_t &, const llama_model_params *>) {
            add(d, mp);
        } else {
            GGML_UNUSED(mp);
            add(d);
        }
    };

    // shrinks the MoE cache until the measured placement dmds (model params mp) meets the targets, returns the remaining total surplus
    // the cache memory is measured (probe without the cache), the slot sizing itself stays in llama_moe_cache
    // with several devices every device must meet its own target: the cache is split over the devices of its layers, so a device short of
    // memory needs the total shrunk by its deficit scaled by its share of the cache (a total surplus can hide a device that misses its target)
    auto fit_moe_cache_size = [&](dmds_t & dmds, const llama_model_params * mp, const bool use_margins) -> int64_t {
        auto margin_of = [&](size_t id) -> int64_t {
            return use_margins ? int64_t(margins[id]) : 0;
        };
        auto surplus_of = [&](const dmds_t & d) {
            int64_t s = 0;
            for (size_t id = 0; id < nd; id++) {
                s += d[id].free;
                s -= int64_t(d[id].mb.total()) + margin_of(id);
            }
            return s;
        };
        auto devices_ok = [&](const dmds_t & d) {
            for (size_t id = 0; id < nd; id++) {
                if (int64_t(d[id].free) - int64_t(d[id].mb.total()) - margin_of(id) < 0) {
                    return false;
                }
            }
            return true;
        };
        auto measure = [&](const llama_context_params * cp) {
            dmds_t res = common_get_device_memory_data_impl(paths_model, mp, cp, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
            add_extra_memory_at(add_extra_memory, res, mp);
            return res;
        };
        const int64_t surplus = surplus_of(dmds);
        if (surplus >= 0 && devices_ok(dmds)) {
            return surplus;
        }
        const int64_t size_requested = cparams->moe_cache_size;

        llama_context_params cparams_nc = *cparams;
        cparams_nc.moe_cache_size = 0;
        LOG_TRC("%s: getting device memory data without the MoE cache:\n", __func__);
        dmds_t dmds_nc = measure(&cparams_nc);
        const int64_t surplus_nc  = surplus_of(dmds_nc);
        const int64_t cache_bytes = surplus_nc - surplus; // device memory the cache takes in this placement
        if (cache_bytes <= 0) {
            return surplus; // no layer of this placement uses the cache
        }

        // bytes of cache to give back so that the total and every device meet their targets, INT64_MAX if a device misses its target
        // even without its share of the cache
        auto shortfall = [&](const dmds_t & d) -> int64_t {
            int64_t need = -surplus_of(d);
            int64_t cache_total = 0;
            for (size_t id = 0; id < nd; id++) {
                cache_total += std::max<int64_t>(0, int64_t(d[id].mb.total()) - int64_t(dmds_nc[id].mb.total()));
            }
            for (size_t id = 0; id < nd; id++) {
                const int64_t s_id = int64_t(d[id].free) - int64_t(d[id].mb.total()) - margin_of(id);
                if (s_id >= 0) {
                    continue;
                }
                const int64_t cache_id = std::max<int64_t>(0, int64_t(d[id].mb.total()) - int64_t(dmds_nc[id].mb.total()));
                if (cache_id <= 0 || cache_total <= 0) {
                    return INT64_MAX;
                }
                need = std::max(need, int64_t(double(-s_id) * double(cache_total) / double(cache_id)));
            }
            return need;
        };

        const int64_t need0 = shortfall(dmds);
        int64_t size = need0 == INT64_MAX ? 0 : std::min(size_requested, cache_bytes) - need0;
        for (int it = 0; it < 6 && size > 0 && surplus_nc > 0; it++) {
            // whole MiB, so that the printed --moe-cache-mib is the size that was measured
            size -= size % MiB;
            if (size <= 0) {
                break;
            }
            cparams->moe_cache_size = size;
            dmds_t dmds_test;
            try {
                dmds_test = measure(cparams);
            } catch (const std::runtime_error &) {
                break; // too small to hold the experts of one token
            }
            const int64_t need = shortfall(dmds_test);
            if (need <= 0) {
                LOG_TRC("%s: MoE cache reduced from %" PRId64 " to %" PRId64 " MiB to keep the layers in device memory\n",
                    __func__, size_requested/MiB, size/MiB);
                dmds = dmds_test;
                return surplus_of(dmds_test);
            }
            if (need == INT64_MAX) {
                break;
            }
            size -= need + MiB;
        }
        LOG_TRC("%s: MoE cache disabled (requested %" PRId64 " MiB) to keep the layers in device memory\n", __func__, size_requested/MiB);
        cparams->moe_cache_size = 0;
        dmds = dmds_nc;
        return surplus_nc;
    };

    // a placement given by the user (host experts through overrides) already holds the cache: shrink it before the context or the layers
    // the margins stay the target with user-fixed layers too: else the context would be reduced to make room for the cache
    // the requested size is kept: the placements with the experts in system memory below get the cache back if it fits next to them
    const size_t moe_cache_size_requested = cparams->moe_cache_size;
    if (fit_moe_cache && !tbo_user.empty()) {
        fit_moe_cache_size(dmds_full, mparams, true);
    }

    int64_t sum_free            = 0;
    int64_t sum_projected_free  = 0;
    int64_t sum_projected_used  = 0;
    int64_t sum_projected_model = 0;
    std::vector<int64_t> projected_free_per_device;
    projected_free_per_device.reserve(nd);

    if (nd == 0) {
        sum_projected_used = dmds_full.back().mb.total();
        sum_free           = dmds_full.back().total;
        sum_projected_free = sum_free - sum_projected_used;
        LOG_TRC("%s: projected to use %" PRId64 " MiB of host memory vs. %" PRId64 " MiB of total host memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (sum_projected_free >= margins[0]) {
            LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of system memory, no changes needed\n",
                __func__, sum_projected_free/MiB, margins[0]/MiB);
            return;
        }
    } else {
        if (nd > 1) {
            LOG_TRC("%s: projected memory use with initial parameters [MiB]:\n", __func__);
        }
        for (size_t id = 0; id < nd; id++) {
            const llama_device_memory_data & dmd = dmds_full[id];

            const int64_t projected_used = dmd.mb.total();
            const int64_t projected_free = dmd.free - projected_used;
            projected_free_per_device.push_back(projected_free);

            sum_free            += dmd.free;
            sum_projected_used  += projected_used;
            sum_projected_free  += projected_free;
            sum_projected_model += dmd.mb.model;

            if (nd > 1) {
                LOG_TRC("%s:   - %s: %6" PRId64 " total, %6" PRId64 " used, %6" PRId64 " free vs. target of %6" PRId64 "\n",
                    __func__, dev_names[id].c_str(), dmd.total/MiB, projected_used/MiB, projected_free/MiB, margins[id]/MiB);
            }
        }
        assert(sum_free >= 0 && sum_projected_used >= 0);
        LOG_TRC("%s: projected to use %" PRId64 " MiB of device memory vs. %" PRId64 " MiB of free device memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (nd == 1) {
            if (projected_free_per_device[0] >= margins[0]) {
                LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of free device memory, no changes needed\n",
                    __func__, projected_free_per_device[0]/MiB, margins[0]/MiB);
                if (user_cpu_moe) {
                    fit_moe_cache_auto(dmds_full[0].free - margins[0], dmds_full[0].mb.total(), dmds_full.back().mb.total(), moe_cache_min_size_user);
                }
                return;
            }
        } else {
            bool changes_needed = false;
            for (size_t id = 0; id < nd; id++) {
                if (projected_free_per_device[id] < margins[id]) {
                    changes_needed = true;
                    break;
                }
            }
            if (!changes_needed) {
                LOG_TRC("%s: targets for free memory can be met on all devices, no changes needed\n", __func__);
                return;
            }
        }
    }

    // step 2: try reducing memory use by reducing the context size

    {
        int64_t global_surplus = sum_projected_free;
        if (nd == 0) {
            global_surplus -= margins[0];
        } else {
            for (size_t id = 0; id < nd; id++) {
                global_surplus -= margins[id];
            }
        }
        if (global_surplus < 0) {
            if (nd <= 1) {
                LOG_TRC("%s: cannot meet free memory target of %" PRId64 " MiB, need to reduce device memory by %" PRId64 " MiB\n",
                    __func__, margins[0]/MiB, -global_surplus/MiB);
            } else {
                LOG_TRC(
                    "%s: cannot meet free memory targets on all devices, need to use %" PRId64 " MiB less in total\n",
                    __func__, -global_surplus/MiB);
            }
            if (n_ctx_auto) {
                if (n_ctx_max > n_ctx_min_total) {
                    int64_t sum_used_target = sum_free;
                    if (nd == 0) {
                        sum_used_target -= margins[0];
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_used_target -= margins[id];
                        }
                    }
                    if (nd > 1) {
                        // for multiple devices we need to be more conservative in terms of how much context we think can fit:
                        //   - for dense models only whole layers can be assigned to devices
                        //   - for MoE models only whole tensors can be assigned to devices, which we estimate to be <= 1/3 of a layer
                        //   - on average we expect a waste of 0.5 layers/tensors per device
                        //   - use slightly more than the expected average for nd devices to be safe
                        const int64_t model_per_layer = sum_projected_model / std::min(uint32_t(mparams->n_gpu_layers), hp_ngl);
                        sum_used_target -= (nd + 1) * model_per_layer / (hp_nex == 0 ? 2 : 6);
                    }

                    int64_t sum_projected_used_min_ctx = 0;
                    cparams->n_ctx = n_ctx_min_total;
                    dmds_t dmds_min_ctx = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
                    add_extra_memory(dmds_min_ctx, mparams);
                    if (nd == 0) {
                        sum_projected_used_min_ctx = dmds_min_ctx.back().mb.total();
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_projected_used_min_ctx += dmds_min_ctx[id].mb.total();
                        }
                    }
                    if (sum_used_target > sum_projected_used_min_ctx) {
                        // linear interpolation between minimum and maximum context size:
                        cparams->n_ctx += (n_ctx_max - n_ctx_min_total) * (sum_used_target - sum_projected_used_min_ctx)
                            / (sum_projected_used - sum_projected_used_min_ctx);
                        // round down context for CUDA backend, keep it divisible by the number of streams:
                        const uint32_t align = 256 * n_streams;
                        cparams->n_ctx = std::max(cparams->n_ctx - cparams->n_ctx % align, n_ctx_min_total);

                        const int64_t bytes_per_ctx = (sum_projected_used - sum_projected_used_min_ctx) / (n_ctx_max - n_ctx_min_total);
                        const int64_t memory_reduction = (n_ctx_max - cparams->n_ctx) * bytes_per_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                        if (nd <= 1) {
                            LOG_TRC("%s: entire model can be fit by reducing context\n", __func__);
                            if (user_cpu_moe && nd == 1) {
                                fit_moe_cache_auto(dmds_full[0].free - margins[0], sum_projected_used - memory_reduction, dmds_full.back().mb.total(), moe_cache_min_size_user);
                            }
                            return;
                        }
                        LOG_TRC("%s: entire model should be fit across devices by reducing context\n", __func__);
                    } else {
                        const int64_t memory_reduction = sum_projected_used - sum_projected_used_min_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                    }
                } else {
                    if (n_ctx_min == UINT32_MAX) {
                        LOG_TRC("%s: user has requested full context size of %" PRIu32 " -> no change\n", __func__, n_ctx_max);
                    } else {
                        LOG_TRC("%s: default model context size is %" PRIu32 " which is <= the min. context size of %" PRIu32 " -> no change\n",
                            __func__, n_ctx_max, n_ctx_min_total);
                    }
                }
            } else {
                LOG_TRC("%s: context size set by user to %" PRIu32 " -> no change\n", __func__, cparams->n_ctx);
            }
        }
    }
    if (nd == 0) {
        throw common_params_fit_exception("was unable to fit model into system memory by reducing context, abort");
    }

    if (mparams->n_gpu_layers != default_mparams.n_gpu_layers) {
        throw common_params_fit_exception("n_gpu_layers already set by user to " + std::to_string(mparams->n_gpu_layers) + ", abort");
    }
    if (nd > 1) {
        if (!tensor_split) {
            throw common_params_fit_exception("did not provide a buffer to write the tensor_split to, abort");
        }
        if (mparams->tensor_split) {
            for (size_t id = 0; id < nd; id++) {
                if (mparams->tensor_split[id] != 0.0f) {
                    throw common_params_fit_exception("model_params::tensor_split already set by user, abort");
                }
            }
        }
        if (mparams->split_mode == LLAMA_SPLIT_MODE_ROW) {
            throw common_params_fit_exception("changing weight allocation for LLAMA_SPLIT_MODE_ROW not implemented, abort");
        }
    }
    if (!tensor_buft_overrides) {
        throw common_params_fit_exception("did not provide buffer to set tensor_buft_overrides, abort");
    }
    if (mparams->tensor_buft_overrides && (mparams->tensor_buft_overrides->pattern || mparams->tensor_buft_overrides->buft) && tbo_user.empty()) {
        throw common_params_fit_exception("model_params::tensor_buft_overrides already set by user, abort");
    }
    if (user_cpu_moe) {
        g_fit_keeps_user_overrides = true; // --moe-cache-mib auto with --cpu-moe aborted the fit above and loaded, so a shortfall stays a warning
    }

    // step 3: iteratively fill the back to front with "dense" layers
    //   - for a dense model simply fill full layers, giving each device a contiguous slice of the model
    //   - for a MoE model, same as dense model but with all MoE tensors in system memory

    // utility function that returns a static C string matching the tensors for a specific layer index and layer fraction:
    auto get_overflow_pattern = [&](const size_t il, const common_layer_fraction_t lf) -> const char * {
        constexpr size_t n_strings = 1000;
        if (il >= n_strings) {
            throw std::runtime_error("at most " + std::to_string(n_strings) + " model layers are supported");
        }
        switch (lf) {
            case LAYER_FRACTION_ATTN: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|up|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_UP: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_GATE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_down.*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_MOE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate_up|gate)_(ch|)exps";
                }
                return patterns[il].c_str();
            }
            default:
                GGML_ABORT("fatal error");
        }
    };

    struct ngl_t {
        uint32_t n_layer = 0; // number of total layers
        uint32_t n_part  = 0; // number of partial layers, <= n_layer

        // for the first partial layer varying parts can overflow, all further layers use LAYER_FRACTION_MOE:
        common_layer_fraction_t overflow_type = LAYER_FRACTION_MOE;

        // fine overflow: number of partial layers after the first one that use LAYER_FRACTION_ATTN instead of MOE
        uint32_t n_attn = 0;

        uint32_t n_full() const {
            assert(n_layer >= n_part);
            return n_layer - n_part;
        }
    };

    const size_t ntbo = llama_max_tensor_buft_overrides();

    // utility function to set n_gpu_layers and tensor_split
    auto set_ngl_tensor_split_tbo = [&](
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts,
            llama_model_params & mparams) {
        mparams.n_gpu_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            mparams.n_gpu_layers += ngl_per_device[id].n_layer;
            if (nd > 1) {
                tensor_split[id] = ngl_per_device[id].n_layer;
            }
        }
        assert(uint32_t(mparams.n_gpu_layers) <= hp_ngl + 1);
        uint32_t il0 = hp_ngl + 1 - mparams.n_gpu_layers; // start index for tensor buft overrides

        // the skipped NextN layers come right before the output layer, put them on the same device as the output layer
        // so that the layers assigned by the model loader match the layers above
        if (hp_nsk > 0 && mparams.n_gpu_layers > 0) {
            mparams.n_gpu_layers += hp_nsk;
            if (nd > 1) {
                // the last devices have no layers if not even the output layer fits
                size_t id_last = nd - 1;
                while (ngl_per_device[id_last].n_layer == 0) {
                    id_last--;
                }
                tensor_split[id_last] += hp_nsk;
            }
        }

        mparams.tensor_split = tensor_split;

        size_t itbo = 0;
        for (const llama_model_tensor_buft_override & tbo : tbo_user) {
            tensor_buft_overrides[itbo++] = tbo;
        }
        for (size_t id = 0; id < nd; id++) {
            il0 += ngl_per_device[id].n_full();
            // Reorder expert overflow only when every dense layer fits. Apply the same
            // permutation to all probes and to the final placement.
            const bool core_first = dmds_full[id].prefer_loop_experts && cparams->moe_cache_size == 0 &&
                    ngl_per_device[id].n_layer == hp_ngl + 1 && il0 < 18;
            if (core_first) {
                LOG_TRC("%s: Inkling loop experts first, first overflow block %u (rank %u)\n",
                        __func__, common_fit_loop_block(il0), il0);
            }
            for (uint32_t il = il0; il < il0 + ngl_per_device[id].n_part; il++) {
                if (itbo + 1 >= ntbo) {
                    tensor_buft_overrides[itbo].pattern = nullptr;
                    tensor_buft_overrides[itbo].buft    = nullptr;
                    itbo++;
                    mparams.tensor_buft_overrides = tensor_buft_overrides;
                    throw common_params_fit_exception("llama_max_tensor_buft_overrides() == "
                        + std::to_string(ntbo) + " is insufficient for model");
                }
                const uint32_t block = core_first ? common_fit_loop_block(il) : il;
                tensor_buft_overrides[itbo].pattern = get_overflow_pattern(block, il == il0 ? ngl_per_device[id].overflow_type : LAYER_FRACTION_MOE);
                tensor_buft_overrides[itbo].buft = il == il0 ? overflow_bufts[id] : ggml_backend_cpu_buffer_type();
                if (il > il0 && il - il0 <= ngl_per_device[id].n_attn) {
                    // same block as the MOE pattern just set (blk\.<block>\....), its shared experts and router overflow too
                    const size_t block = strtoul(tensor_buft_overrides[itbo].pattern + strlen("blk\\."), nullptr, 10);
                    tensor_buft_overrides[itbo].pattern = get_overflow_pattern(block, LAYER_FRACTION_ATTN);
                }
                itbo++;
            }
            il0 += ngl_per_device[id].n_part;
        }
        tensor_buft_overrides[itbo].pattern = nullptr;
        tensor_buft_overrides[itbo].buft    = nullptr;
        itbo++;
        mparams.tensor_buft_overrides = tensor_buft_overrides;
    };

    // utility function that returns the memory use per device for given numbers of layers per device
    auto get_memory_for_layers = [&](
            const char * func_name,
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts) -> std::vector<int64_t> {
        llama_model_params mparams_copy = *mparams;
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, mparams_copy);

        dmds_t dmd_nl = common_get_device_memory_data_impl(
            paths_model, &mparams_copy, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
        add_extra_memory(dmd_nl, &mparams_copy);

        LOG_TRC("%s: memory for test allocation by device:\n", func_name);
        for (size_t id = 0; id < nd; id++) {
            const ngl_t & n = ngl_per_device[id];
            LOG_TRC(
                "%s: id=%zu, n_layer=%2" PRIu32 ", n_part=%2" PRIu32 ", overflow_type=%d, mem=%6" PRId64 " MiB\n",
                func_name, id, n.n_layer, n.n_part, int(n.overflow_type), dmd_nl[id].mb.total()/MiB);
        }

        std::vector<int64_t> ret;
        ret.reserve(nd);
        for (size_t id = 0; id < nd; id++) {
            ret.push_back(dmd_nl[id].mb.total());
        }
        return ret;
    };

    const static std::string pattern_moe_all = "blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps"; // matches all MoE tensors
    int64_t global_surplus_cpu_moe = 0;

    // the placement with every layer in device memory, all experts in system memory and the MoE cache at its requested size, when it fits:
    // steps 3 and 4 below are only used instead if they place every layer in device memory as well
    std::vector<llama_model_tensor_buft_override> tbo_cpu_moe; // empty if that placement does not fit
    int32_t            ngl_cpu_moe = 0;
    const float *      ts_cpu_moe  = nullptr;
    std::vector<float> ts_cpu_moe_vals;
    std::vector<int64_t> mem_ts_cpu_moe; // memory use of every device with that placement

    int64_t mem_cpu_moe            = 0; // memory use of device 0 with all MoE tensors in system memory
    int64_t mem_cpu_moe_host       = 0; // host buffers of that measurement
    int64_t mem_cpu_moe_model      = 0; // model memory of device 0 with all MoE tensors in system memory
    size_t  moe_cache_min_size     = 0;
    if (hp_nex > 0) {
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        const size_t n_user = tbo_user.size();
        if (n_user + 2 > llama_max_tensor_buft_overrides()) {
            throw common_params_fit_exception("too many tensor_buft_overrides set by user, abort");
        }
        for (size_t i = 0; i < n_user; i++) {
            tensor_buft_overrides[i] = tbo_user[i];
        }
        tensor_buft_overrides[n_user + 0] = {pattern_moe_all.c_str(), cpu_buft};
        tensor_buft_overrides[n_user + 1] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;

        // the cache may have been shrunk for the placement of the user at the full context: measured again at its requested size
        if (fit_moe_cache) {
            cparams->moe_cache_size = moe_cache_size_requested;
        }

        LOG_TRC("%s: getting device memory data with all MoE tensors moved to system memory:\n", __func__);
        dmds_t dmds_cpu_moe = common_get_device_memory_data_impl(
            paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level, moe_cache_auto ? &moe_cache_min_size : nullptr);
        add_extra_memory(dmds_cpu_moe, mparams);
        mem_cpu_moe       = dmds_cpu_moe[0].mb.total();
        mem_cpu_moe_host  = dmds_cpu_moe.back().mb.total();
        mem_cpu_moe_model = dmds_cpu_moe[0].mb.model;

        if (fit_moe_cache) {
            // order: the dense weights of all layers, then the cache (up to the requested size), then experts in device memory
            const size_t size_before = cparams->moe_cache_size;
            fit_moe_cache_size(dmds_cpu_moe, mparams, true);
            bool fits_per_device = cparams->moe_cache_size > 0;
            for (size_t id = 0; id < nd; id++) {
                fits_per_device = fits_per_device && int64_t(dmds_cpu_moe[id].free) - int64_t(dmds_cpu_moe[id].mb.total()) >= margins[id];
            }
            bool keep = fits_per_device && cparams->moe_cache_size != size_before;
            if (fits_per_device && !keep) {
                // the cache has its requested size: steps 3 and 4 may add experts in device memory if they fit next to it,
                // their first placement keeps the experts of one layer in device memory, without room for it they would drop layers instead
                // one device: that first placement is probed, if it misses the target the placement with all experts in system memory is final
                // several devices: no single split decides it (the output layer, the compute buffers and the shares of the cache are per-device
                // costs that a split by layers misjudges), a failed probe could discard a placement of steps 3 and 4 with more experts in device
                // memory: they always run, and their placement is replaced at the end only if it cannot keep every layer in device memory
                if (nd == 1) {
                    std::vector<ngl_t> ngl_all(nd);
                    ngl_all[0].n_layer = hp_ngl + 1;
                    ngl_all[0].n_part  = hp_ngl;
                    llama_model_params mparams_all = *mparams;
                    set_ngl_tensor_split_tbo(ngl_all, std::vector<ggml_backend_buffer_type_t>(nd, cpu_buft), mparams_all);
                    LOG_TRC("%s: getting device memory data with all layers in device memory and the experts of one layer:\n", __func__);
                    dmds_t dmds_all = common_get_device_memory_data_impl(
                        paths_model, &mparams_all, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
                    add_extra_memory_at(add_extra_memory, dmds_all, &mparams_all);
                    keep = int64_t(dmds_all[0].free) - int64_t(dmds_all[0].mb.total()) < margins[0];
                    // restore the overrides of the probe with all MoE tensors in system memory
                    for (size_t i = 0; i < n_user; i++) {
                        tensor_buft_overrides[i] = tbo_user[i];
                    }
                    tensor_buft_overrides[n_user + 0] = {pattern_moe_all.c_str(), cpu_buft};
                    tensor_buft_overrides[n_user + 1] = {nullptr, nullptr};
                    mparams->tensor_buft_overrides = tensor_buft_overrides;
                }
                if (!keep) {
                    tbo_cpu_moe.assign(tensor_buft_overrides, tensor_buft_overrides + n_user + 2);
                    ngl_cpu_moe = mparams->n_gpu_layers;
                    ts_cpu_moe  = mparams->tensor_split;
                    for (size_t id = 0; id < nd; id++) {
                        mem_ts_cpu_moe.push_back(dmds_cpu_moe[id].mb.total());
                    }
                    if (ts_cpu_moe != nullptr) {
                        ts_cpu_moe_vals.assign(ts_cpu_moe, ts_cpu_moe + nd);
                    }
                }
            }
            if (keep) {
                // every layer in device memory with all experts in system memory and the cache: the placement of --cpu-moe
                LOG_TRC("%s: all layers in device memory, MoE tensors in system memory, MoE cache of %zu MiB\n",
                    __func__, size_t(cparams->moe_cache_size/MiB));
                for (size_t id = 0; id < nd; id++) {
                    LOG_TRC("%s:   - %s: %6" PRId64 " MiB used, %6" PRId64 " MiB free\n", __func__, dev_names[id].c_str(),
                        int64_t(dmds_cpu_moe[id].mb.total())/MiB, (int64_t(dmds_cpu_moe[id].free) - int64_t(dmds_cpu_moe[id].mb.total()))/MiB);
                }
                return;
            }
        }
        for (size_t id = 0; id < nd; id++) {
            global_surplus_cpu_moe += dmds_cpu_moe[id].free;
            global_surplus_cpu_moe -= int64_t(dmds_cpu_moe[id].mb.total()) + margins[id];
        }

        if (global_surplus_cpu_moe > 0) {
            LOG_TRC("%s: with only dense weights in device memory there is a total surplus of %" PRId64 " MiB\n",
                __func__, global_surplus_cpu_moe/MiB);
        } else {
            LOG_TRC("%s: with only dense weights in device memory there is still a total deficit of %" PRId64 " MiB\n",
                __func__, -global_surplus_cpu_moe/MiB);
        }

        // reset
        tensor_buft_overrides[n_user] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;
    }

    // MoE cache: every routed expert stays in system memory and the device memory that is left over caches the used ones
    // all sizes are relative to the free memory measured at the start, as for the layers below
    //
    // the cache gets the same device memory the layer split below would spend on resident expert layers, so when that memory already holds most of the experts the split wins: its resident layers cost nothing per token, while the cache pays an upload for every miss
    const int64_t target_moe     = dmds_full[0].free - margins[0];
    // compare model memory only: dmds_full can be measured at a larger context than the one the fit settled on
    const int64_t mem_experts    = int64_t(dmds_full[0].mb.model) - mem_cpu_moe_model;
    const double  frac_resident  = mem_experts > 0 ? double(target_moe - mem_cpu_moe) / double(mem_experts) : 1.0;
    const double  max_resident   = common_fit_moe_cache_max_resident(extra, devs.empty() ? nullptr : devs[0]);
    if (moe_cache_auto && global_surplus_cpu_moe > 0 && frac_resident >= max_resident) {
        LOG_INF("%s: moe cache auto: the layer split keeps %.0f%% of the expert weights in device memory, not using a MoE cache\n",
            __func__, 100.0*frac_resident);
    } else if (moe_cache_auto && global_surplus_cpu_moe > 0) {
        if (frac_resident >= MOE_CACHE_AUTO_MAX_RESIDENT) {
            LOG_INF("%s: moe cache auto: the layer split would keep %.0f%% of the expert weights in device memory, the draft model "
                "prefers the MoE cache below %.0f%% (LLAMA_MOE_CACHE_AUTO_DRAFT_RESIDENT=0 keeps the split)\n",
                __func__, 100.0*frac_resident, 100.0*max_resident);
            // an empty cache would cost the first prompt against the split: fill it at load (see llama_moe_cache warm),
            // unless the user set LLAMA_MOE_CACHE_WARM
            if (getenv("LLAMA_MOE_CACHE_WARM") == nullptr) {
                common_set_env("LLAMA_MOE_CACHE_WARM", "1");
                LOG_INF("%s: moe cache auto: the cache is filled at load (LLAMA_MOE_CACHE_WARM=0 disables)\n", __func__);
            }
        }
        const int64_t target = target_moe;

        // on any error, do not load the model with a partially applied MoE cache
        struct rollback_t {
            llama_model_params               * mparams;
            llama_context_params             * cparams;
            llama_model_tensor_buft_override * tbo;
            bool active = true;
            ~rollback_t() {
                if (active) {
                    cparams->moe_cache_size = 0;
                    tbo[0] = {nullptr, nullptr};
                    mparams->tensor_buft_overrides = tbo;
                }
            }
        } rollback = {mparams, cparams, tensor_buft_overrides};

        tensor_buft_overrides[0] = {pattern_moe_all.c_str(), ggml_backend_cpu_buffer_type()};
        tensor_buft_overrides[1] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;

        if (fit_moe_cache_auto(target, mem_cpu_moe, mem_cpu_moe_host, moe_cache_min_size)) {
            rollback.active = false;
            return;
        }
    } else if (moe_cache_auto) {
        LOG_INF("%s: moe cache auto: the dense weights do not fit, not using a MoE cache\n", __func__);
    }

    std::vector<int64_t> targets; // maximum acceptable memory use per device
    targets.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        targets.push_back(dmds_full[id].free - margins[id]);
        LOG_TRC("%s: id=%zu, target=%" PRId64 " MiB\n", __func__, id, targets[id]/MiB);
    }

    std::vector<ggml_backend_buffer_type_t> overflow_bufts; // which bufts the first partial layer of a device overflows to:
    overflow_bufts.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        overflow_bufts.push_back(ggml_backend_cpu_buffer_type());
    }

    // what a placement leaves in system memory (KV cache and compute buffers of layers on the CPU, weights unless mmap, without the
    // weights read lazily: a per-layer embedding table read on demand from its mapping is never resident)
    struct host_use {
        int64_t free;     // -1: unknown
        int64_t need;     // -1: not measured
        int64_t uma_used; // what the integrated GPUs take of it
    };
    auto get_host_use = [&](const char * func_name, const llama_model_params & mparams_host, const std::vector<int64_t> & mem) -> host_use {
        const int64_t host_free = common_fit_host_free();
        int64_t host_need = -1;
        if (host_free >= 0) {
            size_t host_lazy = 0;
            common_fit_cpu_extra host_extra; // repacked weights, private memory next to the host buffers
            dmds_t dmds_host;
            {
                common_fit_lazy_bytes_scope lazy_scope(&host_lazy);
                common_fit_cpu_extra_scope  cpu_extra_scope(host_extra);
                dmds_host = common_get_device_memory_data_impl(
                    paths_model, &mparams_host, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
            }
            // LLAMA_FIT_HOST_LAZY=0: count the lazily read weights as resident, as before (issue 24597)
            static const bool lazy_paged = getenv("LLAMA_FIT_HOST_LAZY") == nullptr || atoi(getenv("LLAMA_FIT_HOST_LAZY")) != 0;
            const llama_memory_breakdown_data & host = dmds_host.back().mb;
            const int64_t host_weights = common_fit_host_resident_weights(int64_t(host.model), lazy_paged ? int64_t(host_lazy) : 0);
            // copies of mapped weights do not refuse the load: common_fit_skip_repack drops them if they do not fit
            host_need = int64_t(host.context + host.compute) + (common_fit_weights_mapped(mparams) ? 0 : host_weights + int64_t(host_extra.total));
            const ptrdiff_t MiB = 1024*1024; // not int64_t: on macOS size_t/int64_t is unsigned long long, which %zu does not take
            LOG_INF("%s: system memory: %" PRId64 " MiB needed (weights %" PRId64 " MiB%s, %zu MiB read lazily not counted, KV cache %zu MiB, "
                "compute %zu MiB, repacked for the CPU %zu MiB) of %" PRId64 " MiB available\n", func_name, host_need/MiB, int64_t(host.model)/MiB,
                common_fit_weights_mapped(mparams) ? " mapped, not counted" : "", lazy_paged ? host_lazy/MiB : size_t(0),
                size_t(host.context/MiB), size_t(host.compute/MiB), size_t(host_extra.total/MiB), host_free/MiB);
        }
        // an integrated GPU's buffers are system RAM too, except what fits its BIOS carve-out (dedicated VRAM, issue 24472).
        // LLAMA_FIT_UMA_DEDICATED=0: count all of them, as before
        static const bool uma_dedicated = getenv("LLAMA_FIT_UMA_DEDICATED") == nullptr || atoi(getenv("LLAMA_FIT_UMA_DEDICATED")) != 0;
        int64_t uma_used = 0;
        for (size_t jd = 0; jd < nd; jd++) {
            if (ggml_backend_dev_type(devs[jd]) != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                continue;
            }
            uma_used += uma_dedicated ? common_fit_igpu_host_used(mem[jd], int64_t(dmds_full[jd].total), int64_t(dmds_full.back().total)) : mem[jd];
        }
        return { host_free, host_need, uma_used };
    };
    bool check_host_last = false; // system memory too small after step 3: decided after step 4

    std::vector<ngl_t> ngl_per_device(nd);
    std::vector<int64_t> mem = get_memory_for_layers(__func__, ngl_per_device, overflow_bufts);

    // optimize the number of layers per device using the method of false position:
    //   - ngl_per_device has 0 layers for each device, lower bound
    //   - try a "high" configuration where a device is given all unassigned layers
    //   - interpolate the memory use / layer between low and high linearly to get a guess where it meets our target
    //   - check memory use of our guess, replace either the low or high bound
    //   - once we only have a difference of a single layer, stop and return the lower bound that just barely still fits
    //   - the last device has the output layer, which cannot be a partial layer
    if (hp_nex == 0) {
        LOG_TRC("%s: filling dense layers back-to-front:\n", __func__);
    } else {
        LOG_TRC("%s: filling dense-only layers back-to-front:\n", __func__);
    }
    for (int id = nd - 1; id >= 0; id--) {
        uint32_t n_unassigned = hp_ngl + 1;
        for (size_t jd = id + 1; jd < nd; ++jd) {
            assert(n_unassigned >= ngl_per_device[jd].n_layer);
            n_unassigned -= ngl_per_device[jd].n_layer;
        }

        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        ngl_per_device_high[id].n_layer = n_unassigned;
        if (hp_nex > 0) {
            ngl_per_device_high[id].n_part = size_t(id) < nd - 1 ? ngl_per_device_high[id].n_layer : ngl_per_device_high[id].n_layer - 1;
        }
        if (ngl_per_device_high[id].n_layer > 0) {
            std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);
            if (mem_high[id] > targets[id]) {
                assert(ngl_per_device_high[id].n_layer > ngl_per_device[id].n_layer);
                uint32_t delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                LOG_TRC("%s: start filling device %" PRIu32 ", delta=%" PRIu32 "\n", __func__, id, delta);
                while (delta > 1) {
                    uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                    step_size = std::max(step_size, uint32_t(1));
                    step_size = std::min(step_size, delta - 1);

                    std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                    ngl_per_device_test[id].n_layer += step_size;
                    if (hp_nex) {
                        ngl_per_device_test[id].n_part += size_t(id) == nd - 1 && ngl_per_device_test[id].n_part == 0 ?
                            step_size - 1 : step_size; // the first layer is the output layer which must always be full
                    }
                    const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                    if (mem_test[id] <= targets[id]) {
                        ngl_per_device = ngl_per_device_test;
                        mem            = mem_test;
                        LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
                    } else {
                        ngl_per_device_high = ngl_per_device_test;
                        mem_high            = mem_test;
                        LOG_TRC("%s: set ngl_per_device_high[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device_high[id].n_layer);
                    }
                    delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                }
            } else {
                assert(ngl_per_device_high[id].n_layer == n_unassigned);
                ngl_per_device = ngl_per_device_high;
                mem            = mem_high;
                LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers, %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, mem[id]/MiB, projected_margin/MiB);
        common_fit_note_device(devs[id], projected_margin, margins[id], dmds_extra.empty() ? 0 : int64_t(dmds_extra[id].mb.total()));
        // last device of the back-to-front fill: a device still below its target holds as few layers as it can and the context is
        // fixed, so shrink the prompt ubatch (the compute buffer scales with context x ubatch) until the projector and the draft
        // model, which the server can still move to the CPU, cover what is missing
        for (uint32_t n_ubatch_min = common_fit_ubatch_min(cparams->n_ubatch);
                id == 0 && cparams->n_ubatch > n_ubatch_min && !common_fit_shortfalls_covered(); ) {
            const uint32_t n_ubatch_prev = cparams->n_ubatch;
            cparams->n_ubatch = std::max(n_ubatch_min, n_ubatch_prev / 2);
            LOG_WRN("%s: n_ubatch %u -> %u: with this context size the compute buffer does not fit the free memory target "
                "(LLAMA_FIT_UBATCH_MIN sets the floor, LLAMA_FIT_UBATCH_STEPDOWN=0 keeps n_ubatch)\n", __func__, n_ubatch_prev, cparams->n_ubatch);
            mem = get_memory_for_layers(__func__, ngl_per_device, overflow_bufts);
            common_fit_reset_shortfalls();
            for (size_t jd = 0; jd < nd; jd++) {
                common_fit_note_device(devs[jd], dmds_full[jd].free - mem[jd], margins[jd], dmds_extra.empty() ? 0 : int64_t(dmds_extra[jd].mb.total()));
            }
        }
        if (id == 0) {
            llama_model_params mparams_host = *mparams;
            set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, mparams_host);
            host_use host = get_host_use(__func__, mparams_host, mem);
            if (hp_nex > 0 && global_surplus_cpu_moe > 0 && !common_fit_host_fits(host.free, host.need, host.uma_used)) {
                // step 4 still moves experts from system memory to the devices: only the devices are checked here,
                // the system memory again after it (issue 29605)
                LOG_INF("%s: system memory does not hold all experts, checked again once the devices are filled with experts\n", __func__);
                check_host_last = true;
                host.need = -1;
            }
            common_fit_check_shortfall(mparams, host.free, host.need, host.uma_used); // throws (and refuses the load) if nothing more can be done
        }
    }
    // writes the placement of steps 3 and 4, or the one with all experts in system memory if they could not place every layer in device memory
    auto set_final_placement = [&]() {
        uint32_t n_layer = 0;
        for (size_t id = 0; id < nd; id++) {
            n_layer += ngl_per_device[id].n_layer;
        }
        if (tbo_cpu_moe.empty() || n_layer >= hp_ngl + 1) {
            set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams);
            return;
        }
        LOG_TRC("%s: %" PRIu32 " of %" PRIu32 " layers in device memory with experts next to the MoE cache: "
            "all layers in device memory, MoE tensors in system memory, MoE cache of %zu MiB instead\n",
            __func__, n_layer, hp_ngl + 1, size_t(cparams->moe_cache_size/MiB));
        std::copy(tbo_cpu_moe.begin(), tbo_cpu_moe.end(), tensor_buft_overrides);
        mparams->tensor_buft_overrides = tensor_buft_overrides;
        mparams->n_gpu_layers = ngl_cpu_moe;
        if (ts_cpu_moe != nullptr && ts_cpu_moe == tensor_split) {
            // the tensor_split of the user is the buffer that set_ngl_tensor_split_tbo writes to
            std::copy(ts_cpu_moe_vals.begin(), ts_cpu_moe_vals.end(), tensor_split);
        }
        mparams->tensor_split = ts_cpu_moe;
        mem = mem_ts_cpu_moe;
    };

    if (hp_nex == 0 || global_surplus_cpu_moe <= 0) {
        set_final_placement();
        return;
    }

    // step 4: for a MoE model where all dense tensors fit,
    //     convert the dense-only layers in the back to full layers in the front until all devices are full
    // essentially the same procedure as for the dense-only layers except front-to-back
    // also, try fitting at least part of one more layer to reduce waste for "small" GPUs with e.g. 24 GiB VRAM

    size_t id_dense_start = nd;
    for (int id = nd - 1; id >= 0; id--) {
        if (ngl_per_device[id].n_layer > 0) {
            id_dense_start = id;
            continue;
        }
        break;
    }
    assert(id_dense_start < nd);

    LOG_TRC("%s: converting dense-only layers to full layers and filling them front-to-back with overflow to next device/system memory:\n", __func__);
    for (size_t id = 0; id <= id_dense_start && id_dense_start < nd; id++) {
        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        for (size_t jd = id_dense_start; jd < nd; jd++) {
            const uint32_t n_layer_move = jd < nd - 1 ? ngl_per_device_high[jd].n_layer : ngl_per_device_high[jd].n_layer - 1;
            ngl_per_device_high[id].n_layer += n_layer_move;
            ngl_per_device_high[jd].n_layer -= n_layer_move;
            ngl_per_device_high[jd].n_part = 0;
        }
        size_t id_dense_start_high = nd - 1;
        std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);

        if (mem_high[id] > targets[id]) {
            assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
            uint32_t delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            while (delta > 1) {
                uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                step_size = std::max(step_size, uint32_t(1));
                step_size = std::min(step_size, delta - 1);

                std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                size_t id_dense_start_test = id_dense_start;
                uint32_t n_converted_test = 0;
                for (;id_dense_start_test < nd; id_dense_start_test++) {
                    const uint32_t n_convert_jd = std::min(step_size - n_converted_test, ngl_per_device_test[id_dense_start_test].n_part);
                    ngl_per_device_test[id_dense_start_test].n_layer -= n_convert_jd;
                    ngl_per_device_test[id_dense_start_test].n_part -= n_convert_jd;
                    ngl_per_device_test[id].n_layer += n_convert_jd;
                    n_converted_test += n_convert_jd;

                    if (ngl_per_device_test[id_dense_start_test].n_part > 0) {
                        break;
                    }
                }
                const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                if (mem_test[id] <= targets[id]) {
                    ngl_per_device = ngl_per_device_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                } else {
                    ngl_per_device_high = ngl_per_device_test;
                    mem_high            = mem_test;
                    id_dense_start_high = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device_high[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start_high=%zu\n",
                        __func__, id, ngl_per_device_high[id].n_layer, ngl_per_device_high[id].n_part, id_dense_start_high);
                }
                assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
                delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            }
        } else {
            ngl_per_device = ngl_per_device_high;
            mem            = mem_high;
            id_dense_start = id_dense_start_high;
            LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
        }

        // try to fit at least part of one more layer
        if (ngl_per_device[id_dense_start].n_layer > (id < nd - 1 ? 0 : 1)) {
            std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
            size_t id_dense_start_test = id_dense_start;
            ngl_per_device_test[id_dense_start_test].n_layer--;
            ngl_per_device_test[id_dense_start_test].n_part--;
            ngl_per_device_test[id].n_layer++;
            ngl_per_device_test[id].n_part++;
            if (ngl_per_device_test[id_dense_start_test].n_part == 0) {
                id_dense_start_test++;
            }
            ngl_per_device_test[id].overflow_type = LAYER_FRACTION_UP;
            std::vector<ggml_backend_buffer_type_t> overflow_bufts_test = overflow_bufts;
            if (id < nd - 1) {
                overflow_bufts_test[id] = ggml_backend_dev_buffer_type(devs[id + 1]);
            }
            LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_UP\n", __func__);
            std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
            if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                ngl_per_device = ngl_per_device_test;
                overflow_bufts = overflow_bufts_test;
                mem            = mem_test;
                id_dense_start = id_dense_start_test;
                LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", UP), id_dense_start=%zu\n",
                    __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);

                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_GATE;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_GATE\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", GATE), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            } else {
                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_ATTN;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_ATTN\n", __func__);
                const int64_t mem_up = mem_test[id];
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", ATTN), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }

                // UP missed by a little: keep UP and move the dense FFN tensors of the next layers off instead
                if (common_fit_fine_overflow_enabled()) {
                    std::vector<ngl_t> ngl_per_device_fine = ngl_per_device_test;
                    ngl_per_device_fine[id].overflow_type = LAYER_FRACTION_UP;
                    std::vector<int64_t> mem_fine;
                    auto measure = [&](uint32_t n_attn) -> int64_t {
                        ngl_per_device_fine[id].n_attn = n_attn;
                        LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_UP and %" PRIu32 " more layers ATTN\n",
                            __func__, n_attn);
                        mem_fine = get_memory_for_layers(__func__, ngl_per_device_fine, overflow_bufts_test);
                        return id + 1 == nd || mem_fine[id + 1] < targets[id + 1] ? mem_fine[id] : INT64_MAX;
                    };
                    int64_t mem_fine_id = 0;
                    const uint32_t n_attn = common_fit_fine_overflow(targets[id], mem_up, mem[id],
                        ngl_per_device_fine[id].n_part - 1, measure, mem_fine_id);
                    if (n_attn > 0) {
                        ngl_per_device_fine[id].n_attn = n_attn;
                        ngl_per_device = ngl_per_device_fine;
                        overflow_bufts = overflow_bufts_test;
                        mem            = mem_fine;
                        id_dense_start = id_dense_start_test;
                        LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type, n_attn)=(%" PRIu32 ", %" PRIu32 ", UP, %" PRIu32 "), id_dense_start=%zu\n",
                            __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, n_attn, id_dense_start);
                    }
                }
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
        common_fit_note_device(devs[id], projected_margin, margins[id], dmds_extra.empty() ? 0 : int64_t(dmds_extra[id].mb.total()));
    }

    // print info for devices that were not changed during the conversion from dense only to full layers:
    for (size_t id = id_dense_start + 1; id < nd; id++) {
        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
        common_fit_note_device(devs[id], projected_margin, margins[id], dmds_extra.empty() ? 0 : int64_t(dmds_extra[id].mb.total()));
    }

    set_final_placement();

    if (check_host_last) {
        const host_use host = get_host_use(__func__, *mparams, mem);
        common_fit_check_shortfall(mparams, host.free, host.need, host.uma_used);
    }
}

// a separate GPU has a host buffer type, which the loader prefers over the repacked ones for the weights on the CPU: nothing to measure
static bool common_fit_may_repack(const llama_model_params * mparams) {
    if (mparams->no_host) {
        return true;
    }
    auto has_host_buft = [](ggml_backend_dev_t dev) {
        return ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU && ggml_backend_dev_host_buffer_type(dev) != nullptr;
    };
    if (mparams->devices != nullptr) {
        for (const ggml_backend_dev_t * dev = mparams->devices; *dev != nullptr; dev++) {
            if (has_host_buft(*dev)) {
                return false;
            }
        }
        return true;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        if (has_host_buft(ggml_backend_dev_get(i))) {
            return false;
        }
    }
    return true;
}

// a mapped load whose repacked CPU weights would not fit in system memory keeps them in the file (slower kernels, but the system can
// drop the pages). Runs on the final placement of every path, also without a device. LLAMA_FIT_REPACK_RAM=0: repack anyway, as before
static void common_fit_skip_repack(
        const std::vector<std::string> & paths_model, llama_model_params * mparams, const llama_context_params * cparams, ggml_log_level log_level) {
    const char * env = getenv("LLAMA_FIT_REPACK_RAM");
    const int64_t host_free = common_fit_host_free();
    if ((env && atoi(env) == 0) || !mparams->use_extra_bufts || !common_fit_weights_mapped(mparams) || host_free < 0 || !common_fit_may_repack(mparams)) {
        return;
    }
    constexpr int64_t MiB = 1024*1024;
    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl, hp_nsk, hp_nct, hp_nex;
    common_fit_cpu_extra extra;
    size_t lazy = 0;
    std::vector<llama_device_memory_data> dmds;
    try {
        common_fit_cpu_extra_scope  extra_scope(extra);
        common_fit_lazy_bytes_scope lazy_scope(&lazy);
        dmds = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
    } catch (const std::runtime_error & e) {
        LOG_WRN("%s: could not measure the repacked weights: %s\n", __func__, e.what());
        return;
    }
    const llama_memory_breakdown_data & host = dmds.back().mb;
    // the weights that stay in the file count too: read at every token, they need the RAM next to the copies
    const int64_t host_need = int64_t(host.context + host.compute + extra.total - extra.model) +
        common_fit_host_resident_weights(int64_t(host.model), int64_t(lazy));
    int64_t shared_used = 0;
    for (size_t id = 0; id < devs.size(); id++) {
        if (common_fit_dev_is_apple_metal(devs[id])) {
            shared_used += int64_t(dmds[id].mb.total());
        } else if (ggml_backend_dev_type(devs[id]) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            if (env == nullptr) {
                return; // not measured on integrated GPUs other than Apple's: only with LLAMA_FIT_REPACK_RAM=1
            }
            shared_used += common_fit_igpu_host_used(int64_t(dmds[id].mb.total()), int64_t(dmds[id].total), int64_t(dmds.back().total));
        }
    }
    if (common_fit_repack_fits(host_free, host_need, shared_used, int64_t(extra.model))) {
        return;
    }
    LOG_WRN("%s: not repacking %" PRId64 " MiB of CPU weights: %" PRId64 " MiB of system memory are available and the rest of the model takes "
        "%" PRId64 " MiB of it, so they stay mapped from the file (LLAMA_FIT_REPACK_RAM=0 repacks them)\n", __func__,
        int64_t(extra.model)/MiB, host_free/MiB, (host_need + shared_used)/MiB);
    mparams->use_extra_bufts = false;
}

enum common_params_fit_status common_fit_params(
        const std::vector<std::string> & paths_model,
        llama_model_params * mparams,
        llama_context_params * cparams,
        float * tensor_split,
        llama_model_tensor_buft_override * tensor_buft_overrides,
        size_t * margins,
        uint32_t n_ctx_min,
        const common_fit_extra_model * extra,
        bool moe_cache_auto,
        ggml_log_level log_level) {
    const int64_t t0_us = llama_time_us();
    auto fit_once = [&]() {
        common_params_fit_status status = COMMON_PARAMS_FIT_STATUS_SUCCESS;
        try {
            common_params_fit_impl(paths_model, mparams, cparams, tensor_split, tensor_buft_overrides, margins, n_ctx_min, extra, moe_cache_auto, log_level);
            LOG_TRC("%s: successfully fit params to free device memory\n", __func__);
        } catch (const common_params_fit_exception & e) {
            LOG_WRN("%s: failed to fit params to free device memory: %s\n", __func__, e.what());
            status = COMMON_PARAMS_FIT_STATUS_FAILURE;
        } catch (const std::runtime_error & e) {
            LOG_ERR("%s: encountered an error while trying to fit params to free device memory: %s\n", __func__, e.what());
            status = COMMON_PARAMS_FIT_STATUS_ERROR;
        }
        return status;
    };
    common_params_fit_status status;
    if (!llama_mtp_verify_kv_requested()) {
        status = fit_once();
    } else {
        // LLAMA_MTP_VERIFY_KV=1 moves K/V banks of CPU layers to the GPU (src/llama-kv-cache.cpp). Fit without and
        // with the move, and keep it only when it costs neither a target layer nor context.
        const size_t nd = llama_max_devices();
        const size_t no = llama_max_tensor_buft_overrides();
        struct snapshot {
            llama_model_params mparams;
            llama_context_params cparams;
            llama_context_params cparams_extra;
            std::vector<float> split;
            std::vector<llama_model_tensor_buft_override> tbo;
        };
        auto save = [&]() {
            snapshot s{*mparams, *cparams, extra && extra->cparams ? *extra->cparams : llama_context_params{},
                       std::vector<float>(tensor_split, tensor_split + nd),
                       std::vector<llama_model_tensor_buft_override>(tensor_buft_overrides, tensor_buft_overrides + no)};
            return s;
        };
        auto restore = [&](const snapshot & s) {
            *mparams = s.mparams;
            *cparams = s.cparams;
            if (extra && extra->cparams) {
                *extra->cparams = s.cparams_extra;
            }
            std::copy(s.split.begin(), s.split.end(), tensor_split);
            std::copy(s.tbo.begin(), s.tbo.end(), tensor_buft_overrides);
        };
        const snapshot in = save();
        llama_mtp_verify_kv_allow(false);
        const common_params_fit_status status_off = fit_once();
        const snapshot off = save();
        restore(in);
        llama_mtp_verify_kv_allow(true);
        status = fit_once();
        const bool on_ok  = status == COMMON_PARAMS_FIT_STATUS_SUCCESS;
        const bool off_ok = status_off == COMMON_PARAMS_FIT_STATUS_SUCCESS;
        if (off_ok && (!on_ok || mparams->n_gpu_layers < off.mparams.n_gpu_layers || cparams->n_ctx < off.cparams.n_ctx)) {
            LOG_INF("%s: MTP verify KV declined: %d GPU layers and %u ctx with it, %d and %u without\n", __func__,
                    on_ok ? mparams->n_gpu_layers : -1, on_ok ? cparams->n_ctx : 0, off.mparams.n_gpu_layers, off.cparams.n_ctx);
            restore(off);
            llama_mtp_verify_kv_allow(false);
            status = status_off;
        } else if (on_ok) {
            LOG_INF("%s: MTP verify KV allowed: %d GPU layers with and without it\n", __func__, mparams->n_gpu_layers);
        }
    }
    if (g_fit_refusal.empty() && status != COMMON_PARAMS_FIT_STATUS_ERROR) {
        common_fit_skip_repack(paths_model, mparams, cparams, log_level);
    }
    const int64_t t1_us = llama_time_us();
    LOG_TRC("%s: fitting params to free memory took %.2f seconds\n", __func__, (t1_us - t0_us) * 1e-6);
    return status;
}

void common_fit_one_gpu(
        common_params & params, llama_model_params & mparams, llama_context_params & cparams,
        const common_fit_extra_model * extra, ggml_log_level log_level) {
    constexpr int64_t MiB = 1024*1024;
    const char * env = getenv("LLAMA_FIT_ONE_GPU");
    if ((env && atoi(env) == 0) || params.split_mode != LLAMA_SPLIT_MODE_LAYER || mparams.split_mode != LLAMA_SPLIT_MODE_LAYER ||
            params.n_gpu_layers != llama_model_default_params().n_gpu_layers || cparams.moe_cache_size != 0 ||
            !params.speculative.draft.devices.empty()) {
        return;
    }
    if (mparams.tensor_buft_overrides && mparams.tensor_buft_overrides->pattern) {
        return;
    }
    // with all layers at the default, a non-zero split is the user's -ts (the fit only writes one with the layer counts it sets)
    if (mparams.n_gpu_layers < 0 && mparams.tensor_split) {
        for (size_t i = 0; i < llama_max_devices(); i++) {
            if (mparams.tensor_split[i] != 0.0f) {
                return;
            }
        }
    }
    // a host accelerator in -dev (e.g. BLAS) reports host memory and must never be picked
    auto is_gpu = [](ggml_backend_dev_t dev) {
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
    };
    size_t n_gpu = 0;
    if (mparams.devices) {
        for (const ggml_backend_dev_t * d = mparams.devices; *d; d++) {
            n_gpu += is_gpu(*d);
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            n_gpu += is_gpu(ggml_backend_dev_get(i));
        }
    }
    if (n_gpu < 2) {
        return;
    }

    int     best      = -1;
    int64_t best_free = 0;
    int64_t need      = 0;
    int64_t need_dft  = 0;
    try {
        std::vector<ggml_backend_dev_t> devs;
        uint32_t hp_ngl = 0, hp_nsk = 0, hp_nct = 0, hp_nex = 0;
        const std::vector<llama_device_memory_data> dmds = common_get_device_memory_data_impl(
            params.model.get_paths(), &mparams, &cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
        if (devs.size() < 2 || (mparams.n_gpu_layers >= 0 && uint32_t(mparams.n_gpu_layers) < hp_ngl + hp_nsk + 1)) {
            return;
        }
        for (size_t i = 0; i < devs.size(); i++) {
            if (is_gpu(devs[i]) && (best < 0 || dmds[i].free > best_free)) {
                best      = int(i);
                best_free = dmds[i].free;
            }
        }
        if (best < 0) {
            return;
        }

        // the host row holds the input layers in every placement, so only the device rows count
        llama_model_params mp = mparams;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mp.main_gpu     = best;
        mp.n_gpu_layers = -1;
        mp.tensor_split = nullptr;
        std::vector<ggml_backend_dev_t> devs_1;
        const std::vector<llama_device_memory_data> dm = common_get_device_memory_data_impl(
            params.model.get_paths(), &mp, &cparams, devs_1, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
        for (size_t i = 0; i + 1 < dm.size(); i++) {
            need += dm[i].mb.total();
        }

        if (extra) {
            llama_model_params   mp_dft = *extra->mparams;
            llama_context_params cp_dft = *extra->cparams;
            mp_dft.split_mode   = LLAMA_SPLIT_MODE_NONE;
            mp_dft.main_gpu     = best;
            mp_dft.tensor_split = nullptr;
            cp_dft.n_ctx        = cparams.n_ctx;
            std::vector<ggml_backend_dev_t> devs_dft;
            const std::vector<llama_device_memory_data> dd = common_get_device_memory_data_impl(
                extra->paths_model, &mp_dft, &cp_dft, devs_dft, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
            int64_t compute = 0, compute_dft = 0;
            for (size_t i = 0; i + 1 < dd.size(); i++) {
                need_dft += (extra->shares_model ? 0 : dd[i].mb.model) + dd[i].mb.context + dd[i].mb.compute;
                compute_dft += dd[i].mb.compute;
            }
            for (size_t i = 0; i + 1 < dm.size(); i++) {
                compute += dm[i].mb.compute;
            }
            if (extra->shares_compute && devs_dft == devs_1 && dm.back().compute_shareable && dd.back().compute_shareable) {
                // only the part of the draft beyond the compute buffers of the target is extra, see common_params_fit_impl
                need_dft -= std::min(compute, compute_dft);
            }
        }
    } catch (const std::exception & e) {
        LOG_INF("%s: --fit: one GPU not measured (%s): the split stays\n", __func__, e.what());
        return;
    }

    const int64_t margin = int64_t(size_t(best) < params.fit_params_target.size() ? params.fit_params_target[best] : params.fit_params_target[0]);
    const bool    holds  = best_free - need - need_dft >= margin;
    LOG_INF("%s: --fit: one GPU (%d) %s the model: needs %" PRId64 " + %" PRId64 " MiB, %" PRId64 " MiB free, margin %" PRId64 " MiB%s\n",
        __func__, best, holds ? "holds" : "does not hold", need/MiB, need_dft/MiB, best_free/MiB, margin/MiB, holds ? ": -sm none on it" : "");
    if (!holds) {
        return;
    }

    // params too: a -md drafter and a reload take their placement from them
    mparams.split_mode   = LLAMA_SPLIT_MODE_NONE;
    mparams.main_gpu     = best;
    mparams.n_gpu_layers = -1;
    params.split_mode    = LLAMA_SPLIT_MODE_NONE;
    params.main_gpu      = best;
    std::fill(std::begin(params.tensor_split), std::end(params.tensor_split), 0.0f);
    mparams.tensor_split = params.tensor_split;
}

// device buffers from host RAM; OpenCL (Adreno, Intel), Hexagon (HTP) and OpenVINO (NPU, iGPU) report these as discrete GPUs.
// An OpenVINO dGPU is counted too, which only makes its check stricter.
static bool common_fit_dev_shares_host_memory(ggml_backend_dev_t dev) {
    const std::string reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
    return ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU || reg == "OpenCL" || reg == "HTP" || reg == "OPENVINO";
}

// whether the loader will mmap the weights instead of copying them into host RAM
static bool common_fit_loads_mapped(const llama_model_params * mparams, const std::vector<ggml_backend_dev_t> & devs) {
    bool mapped = llama_supports_mmap() &&
        (mparams->load_mode == LLAMA_LOAD_MODE_MMAP || mparams->load_mode == LLAMA_LOAD_MODE_AUTO);
    for (ggml_backend_dev_t dev : devs) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        mapped = mapped && (mparams->load_mode != LLAMA_LOAD_MODE_AUTO || props.caps.mmap_support);
    }
    return mapped;
}

// memory of the extra model, laid out on the devices of the main model (as in common_params_fit_impl)
// outside is set if the extra model also uses a device the main model does not
static std::vector<llama_device_memory_data> common_fit_extra_memory(
        const common_fit_extra_model * extra, const std::vector<ggml_backend_dev_t> & devs, bool & outside, ggml_log_level log_level) {
    std::vector<ggml_backend_dev_t> devs_extra;
    uint32_t ngl_extra = 0;
    uint32_t nsk_extra = 0;
    uint32_t nct_extra = 0;
    uint32_t nex_extra = 0;
    common_fit_cpu_extra cpu_extra;
    std::vector<llama_device_memory_data> measured;
    {
        common_fit_cpu_extra_scope cpu_extra_scope(cpu_extra);
        measured = common_get_device_memory_data_impl(
            extra->paths_model, extra->mparams, extra->cparams, devs_extra, ngl_extra, nsk_extra, nct_extra, nex_extra, log_level);
    }

    outside = false;
    std::vector<llama_device_memory_data> ret(devs.size() + 1);
    for (llama_device_memory_data & dmd : ret) {
        dmd.compute_shareable = extra->shares_compute && devs_extra == devs && measured.back().compute_shareable;
    }
    ret.back().mb = measured.back().mb;
    // host RAM always taken, whatever the main model's mmap: CPU extra buffers, and weights the draft copies.
    // An MTP head shares the target's repacked weights, which the main measurement already charges.
    ret.back().mb.context += extra->shares_model ? cpu_extra.total - cpu_extra.model : cpu_extra.total;
    if (!extra->shares_model && !common_fit_loads_mapped(extra->mparams, devs_extra)) {
        ret.back().mb.context += ret.back().mb.model;
        ret.back().mb.model    = 0;
    }
    for (size_t je = 0; je < devs_extra.size(); je++) {
        bool found = false;
        for (size_t id = 0; id < devs.size(); id++) {
            if (devs_extra[je] == devs[id]) {
                ret[id].mb.model   += measured[je].mb.model;
                ret[id].mb.context += measured[je].mb.context;
                ret[id].mb.compute += measured[je].mb.compute;
                found = true;
                break;
            }
        }
        outside = outside || (!found && measured[je].mb.total() > 0);
        if (!found && common_fit_dev_shares_host_memory(devs_extra[je])) {
            ret.back().mb.context += measured[je].mb.total();
        }
    }
    if (extra->shares_model) {
        for (llama_device_memory_data & dmd : ret) {
            dmd.mb.model = 0;
        }
    }
    return ret;
}

uint32_t common_fit_n_ubatch(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        llama_context_params * cparams,
        const size_t * margins,
        uint32_t n_ubatch_max,
        const common_fit_extra_model * extra,
        bool extra_follows,
        int64_t host_free,
        ggml_log_level log_level) {
    constexpr int64_t MiB = 1024*1024;
    constexpr int64_t host_margin = 1024*MiB;

    extra_follows = extra_follows && extra != nullptr;

    // above 2048 the backend pools of a MoE ubatch (not in the measured compute buffers) ran out of memory on a fitted RTX 4090;
    // the context also caps the ubatch, so a larger one would only print a size that is not used
    n_ubatch_max = std::min<uint32_t>(n_ubatch_max, 2048);
    if (cparams->n_ctx > 0) {
        n_ubatch_max = std::min(n_ubatch_max, cparams->n_ctx);
    }

    // memory of the main model's context (KV cache, recurrent state), summed over devices and host
    auto context_bytes = [](const std::vector<llama_device_memory_data> & dmds) {
        size_t ret = 0;
        for (const llama_device_memory_data & dmd : dmds) {
            ret += dmd.mb.context;
        }
        return ret;
    };

    size_t context_ref = 0;
    try {
        std::vector<ggml_backend_dev_t> devs;
        uint32_t hp_ngl = 0;
        uint32_t hp_nsk = 0;
        uint32_t hp_nct = 0;
        uint32_t hp_nex = 0;
        const std::vector<llama_device_memory_data> dmds = common_get_device_memory_data_impl(
            paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
        if (devs.empty()) {
            return cparams->n_ubatch; // the gain is fewer expert passes and uploads on a GPU
        }
        context_ref = context_bytes(dmds);
    } catch (const std::runtime_error & e) {
        LOG_WRN("%s: failed to measure memory at n_ubatch = %" PRIu32 ": %s\n", __func__, cparams->n_ubatch, e.what());
        return cparams->n_ubatch;
    }

    while (cparams->n_ubatch < n_ubatch_max) {
        const uint32_t n_ubatch_prev = cparams->n_ubatch;
        cparams->n_ubatch = std::min(2*n_ubatch_prev, n_ubatch_max);
        if (extra_follows) {
            extra->cparams->n_ubatch = cparams->n_ubatch;
        }

        bool fits = true;
        try {
            std::vector<ggml_backend_dev_t> devs;
            uint32_t hp_ngl = 0;
            uint32_t hp_nsk = 0;
            uint32_t hp_nct = 0;
            uint32_t hp_nex = 0;
            common_fit_cpu_extra cpu_extra;
            std::vector<llama_device_memory_data> dmds;
            {
                common_fit_cpu_extra_scope cpu_extra_scope(cpu_extra);
                dmds = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
            }

            // a cache that grows with the ubatch is a sliding-window cache (n_swa + n_ubatch cells), which every decode step reads
            if (context_bytes(dmds) > context_ref) {
                LOG_TRC("%s: n_ubatch=%" PRIu32 " grows the context memory (sliding-window cache), keeping n_ubatch=%" PRIu32 "\n",
                    __func__, cparams->n_ubatch, n_ubatch_prev);
                fits = false;
            }

            if (extra != nullptr) {
                extra->cparams->n_ctx = cparams->n_ctx;
                bool outside = false;
                const std::vector<llama_device_memory_data> dmds_extra = common_fit_extra_memory(extra, devs, outside, log_level);
                for (size_t id = 0; id < dmds.size(); id++) {
                    dmds[id].mb.model   += dmds_extra[id].mb.model;
                    dmds[id].mb.context += dmds_extra[id].mb.context;
                    if (dmds[id].compute_shareable && dmds_extra[id].compute_shareable) {
                        // max(target, draft) instead of the sum, see common_params_fit_impl
                        dmds[id].mb.compute -= std::min(dmds[id].mb.compute, dmds_extra[id].mb.compute);
                    }
                    dmds[id].mb.compute += dmds_extra[id].mb.compute;
                }
                // a draft device outside the main model's (possibly the same GPU through another backend) has no margin checked here
                if (outside) {
                    fits = false;
                }
            }

            // the host compute buffer (pinned with a GPU) grows with the ubatch; the weights in host memory count even when the loader
            // mmaps them: experts the CPU reads (or uploads) every ubatch must stay resident, and pinned growth would evict their pages
            const llama_memory_breakdown_data & host = dmds.back().mb;
            const int64_t host_used = int64_t(host.context + host.compute + host.model + cpu_extra.total);

            // integrated GPU buffers come from host RAM, and some drivers report heap capacity as free
            int64_t uma_used = 0;
            for (size_t id = 0; id < devs.size(); id++) {
                const llama_device_memory_data & dmd = dmds[id];
                const bool uma = common_fit_dev_shares_host_memory(devs[id]);
                uma_used += uma ? int64_t(dmd.mb.total()) : 0;
                const int64_t projected_free = dmd.free - int64_t(dmd.mb.total()) - (uma ? host_used : 0);
                LOG_TRC("%s: n_ubatch=%" PRIu32 ", id=%zu: %" PRId64 " MiB free vs. target of %" PRId64 " MiB\n",
                    __func__, cparams->n_ubatch, id, projected_free/MiB, int64_t(margins[id])/MiB);
                if (projected_free < int64_t(margins[id])) {
                    fits = false;
                }
            }

            if (host_free >= 0) {
                LOG_TRC("%s: n_ubatch=%" PRIu32 ", host: %" PRId64 " MiB free vs. target of %" PRId64 " MiB\n",
                    __func__, cparams->n_ubatch, (host_free - host_used - uma_used)/MiB, host_margin/MiB);
                if (host_free - host_used - uma_used < host_margin) {
                    fits = false;
                }
            }
        } catch (const std::runtime_error & e) {
            LOG_WRN("%s: failed to measure memory at n_ubatch = %" PRIu32 ": %s\n", __func__, cparams->n_ubatch, e.what());
            fits = false;
        }

        if (!fits) {
            cparams->n_ubatch = n_ubatch_prev;
            if (extra_follows) {
                extra->cparams->n_ubatch = n_ubatch_prev;
            }
            break;
        }
    }

    return cparams->n_ubatch;
}

uint32_t common_fit_n_ubatch_moe_cache(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        llama_context_params * cparams,
        const size_t * margins,
        uint32_t n_ubatch_max,
        double frac,
        int64_t host_free,
        ggml_log_level log_level) {
    constexpr int64_t MiB = 1024*1024;
    constexpr int64_t host_margin = 1024*MiB;

    const uint32_t n_ubatch_ref = cparams->n_ubatch;
    const int64_t  cache        = int64_t(cparams->moe_cache_size);
    if (cache <= 0 || n_ubatch_max <= n_ubatch_ref) {
        return n_ubatch_ref;
    }

    struct probe {
        bool ok = false;
        std::vector<ggml_backend_dev_t> devs;
        std::vector<llama_device_memory_data> dmds;
        int64_t host_used = 0;
    };
    auto measure = [&](const llama_context_params & cp) {
        probe p;
        try {
            uint32_t hp_ngl = 0;
            uint32_t hp_nsk = 0;
            uint32_t hp_nct = 0;
            uint32_t hp_nex = 0;
            common_fit_cpu_extra cpu_extra;
            {
                common_fit_cpu_extra_scope cpu_extra_scope(cpu_extra);
                p.dmds = common_get_device_memory_data_impl(paths_model, mparams, &cp, p.devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
            }
            const bool mapped = common_fit_loads_mapped(mparams, p.devs);
            const llama_memory_breakdown_data & host = p.dmds.back().mb;
            p.host_used = int64_t(host.context + host.compute + (mapped ? 0 : host.model) + cpu_extra.total);
            p.ok = !p.devs.empty() && p.dmds.size() == p.devs.size() + 1;
        } catch (const std::runtime_error & e) {
            LOG_WRN("%s: failed to measure memory at n_ubatch = %" PRIu32 ": %s\n", __func__, cp.n_ubatch, e.what());
        }
        return p;
    };
    auto dev_total = [](const probe & p) {
        return int64_t(p.dmds[0].mb.total());
    };

    const probe ref = measure(*cparams);
    // one device only: the growth is taken from the share of the cache on that device
    if (!ref.ok || ref.devs.size() != 1 || common_fit_dev_shares_host_memory(ref.devs[0])) {
        return n_ubatch_ref;
    }
    // the cache must be in use: the experts are in host memory and the cache takes device memory
    {
        llama_context_params cp = *cparams;
        cp.moe_cache_size = 0;
        const probe nc = measure(cp);
        if (!nc.ok || dev_total(ref) - dev_total(nc) <= 0) {
            return n_ubatch_ref;
        }
    }

    // at least 2048: n_ubatch 1024 measured +15% on an 8K prompt for -7% decode (Qwen4-35B-A3B, 8 GB on an RTX 4090)
    for (uint32_t n_ubatch = n_ubatch_max; n_ubatch >= 2048 && n_ubatch > n_ubatch_ref; n_ubatch /= 2) {
        llama_context_params cp = *cparams;
        cp.n_ubatch = n_ubatch;
        cp.n_batch  = std::max(cp.n_batch, n_ubatch);
        const probe m = measure(cp);
        if (!m.ok || m.devs.size() != 1) {
            continue;
        }
        // a context that grows with the ubatch is a sliding-window cache, which every decode step reads
        if (m.dmds[0].mb.context > ref.dmds[0].mb.context + size_t(MiB)) {
            LOG_TRC("%s: n_ubatch=%" PRIu32 " grows the context memory, skipped\n", __func__, n_ubatch);
            continue;
        }
        int64_t growth = std::max<int64_t>(0, dev_total(m) - dev_total(ref));
        if (n_ubatch > 2048) {
            growth *= 2; // headroom for the backend pools of a large MoE ubatch, which the compute buffers do not hold
        }
        growth += (MiB - growth % MiB) % MiB;
        if (double(growth) > frac*double(cache)) {
            LOG_TRC("%s: n_ubatch=%" PRIu32 " takes %" PRId64 " of %" PRId64 " MiB of the MoE cache, more than %.2f\n",
                __func__, n_ubatch, growth/MiB, cache/MiB, frac);
            continue;
        }
        if (host_free >= 0 && host_free - m.host_used < host_margin) {
            LOG_TRC("%s: n_ubatch=%" PRIu32 " leaves less than %" PRId64 " MiB of system memory\n", __func__, n_ubatch, host_margin/MiB);
            continue;
        }
        // the cache gives up the growth; checked again with the smaller cache (its slots are sized in whole experts)
        cp.moe_cache_size = size_t(cache - growth);
        bool fits = false;
        for (int it = 0; it < 3 && int64_t(cp.moe_cache_size) > 0; it++) {
            const probe c = measure(cp);
            if (!c.ok) {
                break;
            }
            const int64_t over = int64_t(margins[0]) - (c.dmds[0].free - dev_total(c));
            if (over <= 0) {
                fits = true;
                break;
            }
            cp.moe_cache_size -= size_t(over + (MiB - over % MiB) % MiB);
        }
        if (!fits || double(cache - int64_t(cp.moe_cache_size)) > frac*double(cache)) {
            continue;
        }
        cparams->n_ubatch       = cp.n_ubatch;
        cparams->n_batch        = cp.n_batch;
        cparams->moe_cache_size = cp.moe_cache_size;
        return cparams->n_ubatch;
    }
    return n_ubatch_ref;
}

std::vector<common_memory_breakdown_row> common_memory_breakdown_rows(const struct llama_context * ctx) {
    const auto * model = llama_get_model(ctx);

    std::vector<ggml_backend_dev_t> devices;
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devices.push_back(llama_model_get_device(model, i));
    }

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    const std::vector<std::string> desc_prefixes_strip = {"NVIDIA ", "GeForce ", "Tesla ", "AMD ", "Radeon ", "Instinct "};

    // track seen buffer types to avoid double counting:
    std::set<ggml_backend_buffer_type_t> seen_buffer_types;

    // accumulative memory breakdown for each device and for host:
    std::vector<llama_memory_breakdown_data> mb_dev(devices.size());
    llama_memory_breakdown_data              mb_host;

    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (ggml_backend_buft_is_host(buft)) {
            mb_host.model   += mb.model;
            mb_host.context += mb.context;
            mb_host.compute += mb.compute;
            seen_buffer_types.insert(buft);
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev) {
            int i_dev = -1;
            for (size_t i = 0; i < devices.size(); i++) {
                if (devices[i] == dev) {
                    i_dev = i;
                    break;
                }
            }
            if (i_dev != -1) {
                mb_dev[i_dev].model   += mb.model;
                mb_dev[i_dev].context += mb.context;
                mb_dev[i_dev].compute += mb.compute;
                seen_buffer_types.insert(buft);
                continue;
            }
        }
    }

    std::vector<common_memory_breakdown_row> rows;
    rows.reserve(devices.size() + 1 + memory_breakdown.size());

    for (size_t i = 0; i < devices.size(); i++) {
        ggml_backend_dev_t dev = devices[i];

        common_memory_breakdown_row row;
        row.kind        = common_memory_breakdown_row::DEVICE;
        row.name        = ggml_backend_dev_name(dev);
        row.description = ggml_backend_dev_description(dev);
        for (const std::string & prefix : desc_prefixes_strip) {
            if (row.description.length() >= prefix.length() && row.description.substr(0, prefix.length()) == prefix) {
                row.description = row.description.substr(prefix.length());
            }
        }

        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        row.total   = total;
        row.free    = free;
        row.model   = mb_dev[i].model;
        row.context = mb_dev[i].context;
        row.compute = mb_dev[i].compute;
        rows.push_back(std::move(row));
    }

    {
        common_memory_breakdown_row row;
        row.kind    = common_memory_breakdown_row::HOST;
        row.name    = "Host";
        row.model   = mb_host.model;
        row.context = mb_host.context;
        row.compute = mb_host.compute;
        rows.push_back(std::move(row));
    }

    // all remaining buffer types:
    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (seen_buffer_types.count(buft) == 1) {
            continue;
        }
        common_memory_breakdown_row row;
        row.kind    = common_memory_breakdown_row::BUFFER_TYPE;
        row.name    = ggml_backend_buft_name(buft);
        row.model   = mb.model;
        row.context = mb.context;
        row.compute = mb.compute;
        rows.push_back(std::move(row));

        seen_buffer_types.insert(buft);
    }

    return rows;
}

void common_memory_breakdown_print(const struct llama_context * ctx) {
    const std::vector<common_memory_breakdown_row> rows = common_memory_breakdown_rows(ctx);

    std::vector<std::array<std::string, 9>> table_data;
    table_data.reserve(rows.size() + 1);

    // same data as the table below, for --log-jsonl consumers
    common_json json_rows = common_json::array();
    const std::string template_header = "%s: | %s | %s   %s    %s   %s   %s   %s    %s |\n";
    const std::string template_gpu    = "%s: | %s | %s = %s + (%s = %s + %s + %s) + %s |\n";
    const std::string template_other  = "%s: | %s | %s   %s    %s = %s + %s + %s    %s |\n";

    table_data.push_back({template_header, "memory breakdown [MiB]", "total", "free", "self", "model", "context", "compute", "unaccounted"});

    constexpr size_t MiB = 1024 * 1024;

    for (const auto & row : rows) {
        const size_t self = row.model + row.context + row.compute;

        if (row.kind == common_memory_breakdown_row::DEVICE) {
            const int64_t unaccounted = row.total - row.free - static_cast<int64_t>(self);

            table_data.push_back({
                template_gpu,
                "  - " + row.name + " (" + row.description + ")",
                std::to_string(row.total / MiB),
                std::to_string(row.free / MiB),
                std::to_string(self / MiB),
                std::to_string(row.model / MiB),
                std::to_string(row.context / MiB),
                std::to_string(row.compute / MiB),
                std::to_string(unaccounted / static_cast<int64_t>(MiB))});

            json_rows.push_back({
                {"kind",        "device"},
                {"name",        row.name},
                {"description", row.description},
                {"total",       row.total / MiB},
                {"free",        row.free / MiB},
                {"self",        self / MiB},
                {"model",       row.model / MiB},
                {"context",     row.context / MiB},
                {"compute",     row.compute / MiB},
                {"unaccounted", unaccounted / static_cast<int64_t>(MiB)},
            });
            continue;
        }

        table_data.push_back({
            template_other,
            "  - " + row.name,
            "", // total
            "", // free
            std::to_string(self / MiB),
            std::to_string(row.model / MiB),
            std::to_string(row.context / MiB),
            std::to_string(row.compute / MiB),
            ""}); // unaccounted

        json_rows.push_back({
            {"kind",    row.kind == common_memory_breakdown_row::HOST ? "host" : "buffer_type"},
            {"name",    row.name},
            {"self",    self / MiB},
            {"model",   row.model / MiB},
            {"context", row.context / MiB},
            {"compute", row.compute / MiB},
        });
    }

    for (size_t j = 1; j < table_data[0].size(); j++) {
        size_t max_len = 0;
        for (const auto & td : table_data) {
            max_len = std::max(max_len, td[j].length());
        }
        for (auto & td : table_data) {
            td[j].insert(j == 1 ? td[j].length() : 0, max_len - td[j].length(), ' ');
        }
    }
    for (const auto & td : table_data) {
        LOG_TRC(td[0].c_str(),
            __func__, td[1].c_str(), td[2].c_str(), td[3].c_str(), td[4].c_str(), td[5].c_str(),
            td[6].c_str(), td[7].c_str(), td[8].c_str());
    }

    LOG_JSON("fit_memory_breakdown", common_json({
        {"unit", "MiB"},
        {"rows", json_rows},
    }));
}

void common_fit_print(
        const std::vector<std::string> & paths_model,
        llama_model_params * mparams,
        llama_context_params * cparams) {
    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nsk = 0; // number of skipped NextN layers, counted by the model loader but not by hp_ngl
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert

    auto dmd = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, GGML_LOG_LEVEL_ERROR);
    GGML_ASSERT(dmd.size() == devs.size() + 1);

    for (size_t id = 0; id < devs.size(); id++) {
        printf("%s ",  ggml_backend_dev_name(devs[id]));
        printf("%zu ", dmd[id].mb.model/1024/1024);
        printf("%zu ", dmd[id].mb.context/1024/1024);
        printf("%zu ", dmd[id].mb.compute/1024/1024);
        printf("\n");
    }

    printf("Host ");
    printf("%zu ", dmd.back().mb.model/1024/1024);
    printf("%zu ", dmd.back().mb.context/1024/1024);
    printf("%zu ", dmd.back().mb.compute/1024/1024);
    printf("\n");
}

#include "fit-host-budget.h"

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#elif defined(__APPLE__)
#    include <mach/mach.h>
#endif

static std::vector<common_fit_shortfall> g_fit_shortfalls;
static std::vector<std::pair<ggml_backend_dev_t, int64_t>> g_fit_sidecars; // per device: bytes of the target the server can move to the CPU

std::vector<common_fit_shortfall> common_fit_last_shortfalls() {
    return g_fit_shortfalls;
}

void common_fit_reset_shortfalls() {
    g_fit_shortfalls.clear();
}

void common_fit_note_device(ggml_backend_dev_t dev, int64_t projected_free, int64_t target, int64_t extra) {
    // a later placement step reprints every device: its projection replaces the earlier one
    auto it = g_fit_shortfalls.begin();
    while (it != g_fit_shortfalls.end() && it->dev != dev) {
        ++it;
    }
    const bool known = it != g_fit_shortfalls.end() && it->deficit == target - projected_free;
    if (it != g_fit_shortfalls.end()) {
        g_fit_shortfalls.erase(it);
    }
    if (projected_free >= target) {
        return;
    }
    g_fit_shortfalls.push_back({ dev, target - projected_free, extra, projected_free });
    if (!known) {
        constexpr int64_t MiB = 1024*1024;
        LOG_WRN("%s: %s is projected to keep %" PRId64 " MiB free, %" PRId64 " MiB below its target of %" PRId64 " MiB: "
            "nothing more can move to system memory with this context size\n", __func__,
            dev ? ggml_backend_dev_name(dev) : "?", projected_free/MiB, (target - projected_free)/MiB, target/MiB);
    }
}

void common_fit_set_sidecar(ggml_backend_dev_t dev, int64_t bytes) {
    for (auto & sc : g_fit_sidecars) {
        if (sc.first == dev) {
            sc.second += bytes;
            return;
        }
    }
    g_fit_sidecars.push_back({ dev, bytes });
}

bool common_fit_shortfalls_covered() {
    for (const common_fit_shortfall & sf : g_fit_shortfalls) {
        int64_t movable = sf.extra;
        for (const auto & sc : g_fit_sidecars) {
            movable += sc.first == sf.dev ? sc.second : 0;
        }
        if (sf.deficit > movable) {
            return false;
        }
    }
    return true;
}

uint32_t common_fit_ubatch_min(uint32_t n_ubatch) {
    const char * stepdown = getenv("LLAMA_FIT_UBATCH_STEPDOWN");
    if ((stepdown != nullptr && atoi(stepdown) == 0) || n_ubatch != llama_context_default_params().n_ubatch) {
        return n_ubatch; // switched off, or the ubatch was chosen (-ub other than the default)
    }
    const char * min_env = getenv("LLAMA_FIT_UBATCH_MIN");
    const int    n_min   = min_env != nullptr ? atoi(min_env) : 64;
    return uint32_t(std::min<int>(std::max(n_min, 1), int(n_ubatch)));
}

int64_t common_fit_host_free() {
#if defined(__linux__)
    // MemAvailable, capped by this process's cgroup limit (containers)
    int64_t res = -1;
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[256];
        long long kib = -1;
        while (fgets(line, sizeof(line), f) != nullptr) {
            if (sscanf(line, "MemAvailable: %lld kB", &kib) == 1) {
                res = int64_t(kib) * 1024;
                break;
            }
        }
        fclose(f);
    }
    // LLAMA_FIT_HOST_RECLAIMABLE=0: limit - usage without the reclaimable page cache, cgroup v2 only
    const char *  reclaim_env = getenv("LLAMA_FIT_HOST_RECLAIMABLE");
    const int64_t cg_left     = common_fit_cgroup_headroom("/sys/fs/cgroup", reclaim_env == nullptr || atoi(reclaim_env) != 0);
    if (res >= 0 && cg_left >= 0) {
        res = std::min(res, cg_left);
    }
    return res;
#elif defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) {
        return -1;
    }
    return common_fit_host_avail_windows(status.ullAvailPhys, status.ullAvailPageFile);
#elif defined(__APPLE__)
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return -1;
    }
    return common_fit_host_avail_apple(vm.free_count, vm.inactive_count, vm.purgeable_count, vm_page_size);
#else
    return -1; // unknown: no host check
#endif
}

bool common_fit_weights_mapped(const llama_model_params * mparams) {
    return llama_supports_mmap() && (mparams->load_mode == LLAMA_LOAD_MODE_MMAP || mparams->load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK ||
        mparams->load_mode == LLAMA_LOAD_MODE_AUTO);
}

bool common_fit_refuses_load() {
    if (g_fit_refusal.empty() && g_fit_error) {
        g_fit_refusal = common_fit_error_refusal("a measurement failed, see the error above", getenv("LLAMA_FIT_ERROR_REFUSE"));
    }
    if (g_fit_refusal.empty()) {
        return false;
    }
    LOG_ERR("%s: not loading the model: %s\n", __func__, g_fit_refusal.c_str());
    return true;
}

void common_fit_check_shortfall(llama_model_params * mparams, int64_t host_free, int64_t host_need, int64_t uma_used) {
    constexpr int64_t MiB = 1024*1024;
    std::string reason;
    for (const common_fit_shortfall & sf : g_fit_shortfalls) {
        // the projector and the draft model the server can still move to the CPU count as free
        int64_t movable = sf.extra;
        for (const auto & sc : g_fit_sidecars) {
            movable += sc.first == sf.dev ? sc.second : 0;
        }
        if (sf.deficit > movable) {
            reason += string_format("%s%s is %" PRId64 " MiB short of its free memory target with the fewest layers it can hold, "
                "n_ubatch = %s and the projector and draft model on the CPU", reason.empty() ? "" : "; ",
                sf.dev ? ggml_backend_dev_name(sf.dev) : "?", (sf.deficit - movable)/MiB, "the smallest allowed");
        }
    }
    if (host_need >= 0 && !common_fit_host_fits(host_free, host_need, uma_used)) {
        reason += string_format("%ssystem memory: this placement needs %" PRId64 " MiB (KV cache, compute buffers%s%s) of %" PRId64
            " MiB available, keeping %" PRId64 " MiB free", reason.empty() ? "" : "; ", (host_need + uma_used)/MiB,
            common_fit_weights_mapped(mparams) ? "" : ", weights", uma_used > 0 ? ", integrated GPU buffers" : "",
            host_free/MiB, COMMON_FIT_HOST_FLOOR/MiB);
    }
    if (reason.empty()) {
        return;
    }
    reason += ". Lower the context size (-c), use fewer parallel slots, free device or system memory, or lower --fit-target";
    const char * env = getenv("LLAMA_FIT_ALLOW_SHORTFALL");
    if (env != nullptr && atoi(env) != 0) {
        LOG_WRN("%s: %s (loading anyway: LLAMA_FIT_ALLOW_SHORTFALL is set)\n", __func__, reason.c_str());
        return;
    }
    if (g_fit_keeps_user_overrides && env == nullptr) {
        // such a launch loaded before the fit kept the overrides, so it still does (LLAMA_FIT_ALLOW_SHORTFALL=0 refuses it)
        LOG_WRN("%s: %s (loading anyway: the tensor overrides are set by the user)\n", __func__, reason.c_str());
        return;
    }
    LOG_ERR("%s: the model does not fit at this context size: %s\n", __func__, reason.c_str());
    // a failed fit leaves the params unfitted and the caller would load with them: common_fit_refuses_load() stops that load
    g_fit_refusal = reason;
    throw common_params_fit_exception("the model does not fit at this context size (LLAMA_FIT_ALLOW_SHORTFALL=1 loads anyway)");
}


void common_fit_add_igpu_mapped_reserve(const std::vector<ggml_backend_dev_t> & devs, const std::vector<int64_t> & dev_free,
        int64_t model_total, bool weights_mapped, std::vector<int64_t> & margins) {
    constexpr int64_t MiB = 1024*1024;
    if (!weights_mapped) {
        return;
    }
    // off unless asked for: on a shared-memory GPU the weights are in system RAM either way, so moving them from GPU buffers to
    // mapped pages frees no memory, it only makes them pageable and runs them on the CPU. A 222 GB model on a 128 GB Radeon 8060S
    // decoded 7-16% slower with the 13 GiB reserve and still ran with ~0 GiB available at 32K (the page cache takes what is freed).
    // LLAMA_FIT_IGPU_MAPPED_RESERVE_MIB=auto: min(25% of the mapped weights, max(4 GiB, 10% of RAM)); =N: N MiB
    const char * env = getenv("LLAMA_FIT_IGPU_MAPPED_RESERVE_MIB");
    if (env == nullptr) {
        return;
    }
    const int64_t override_mib = strcmp(env, "auto") == 0 ? -1 : std::max(0, atoi(env));
    int64_t host_total = 0;
    if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        size_t free = 0;
        size_t total = 0;
        ggml_backend_dev_memory(cpu, &free, &total);
        host_total = int64_t(total);
    }
    static bool logged = false;
    for (size_t id = 0; id < devs.size() && id < margins.size() && id < dev_free.size(); id++) {
        if (ggml_backend_dev_type(devs[id]) != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        // the weights that cannot be on the GPU even if it fills to its target stay mapped in system memory
        const int64_t on_dev_max = std::max<int64_t>(0, dev_free[id] - margins[id]);
        const int64_t mapped_cpu = std::max<int64_t>(0, model_total - on_dev_max);
        const int64_t reserve    = common_fit_igpu_mapped_reserve(mapped_cpu, host_total, override_mib);
        if (reserve <= 0) {
            continue;
        }
        margins[id] += reserve;
        if (!logged) {
            logged = true;
            LOG_INF("%s: %s shares system memory with %" PRId64 " MiB of mapped weights: keeping %" PRId64 " MiB more free for "
                "their working set (LLAMA_FIT_IGPU_MAPPED_RESERVE_MIB is set)\n", __func__, ggml_backend_dev_name(devs[id]),
                mapped_cpu/MiB, reserve/MiB);
        }
    }
}

bool common_fit_extra_split(float * tensor_split, size_t n) {
    static const bool enabled = []() {
        const char * env = getenv("LLAMA_FIT_DRAFT_SPLIT");
        return env == nullptr || atoi(env) != 0;
    }();
    float sum = 0.0f;
    for (float x : g_fit_extra_split) {
        sum += x;
    }
    if (!enabled || sum <= 0.0f || g_fit_extra_split.size() > n) {
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        tensor_split[i] = i < g_fit_extra_split.size() ? g_fit_extra_split[i] : 0.0f;
    }
    return true;
}
