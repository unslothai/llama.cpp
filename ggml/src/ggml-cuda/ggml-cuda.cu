// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-ext-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common-arch.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/pool-peers.h"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/depth-mix.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/diffusion-sampling.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-fa-hot.h"
#include "ggml-cuda/fattn-banded.cuh"
#include "ggml-cuda/fusion.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/gemma4-fuse.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/hc-mix.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/internal-ops.cuh"
#include "ggml-cuda/keepalive.cuh"
#include "ggml-cuda/u4.cuh"
#include "ggml-cuda/keepalive-fill.cuh"
#include "ggml-cuda/mm.cuh"
#include "ggml-cuda/mmid.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/hc-streams.cuh"
#include "ggml-cuda/mmvq-wide.h"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq-f32.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-cuda/dspark-pair.cuh"
#endif
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/staged-copy.h"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/gdp-step.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/moe-cache.cuh"
#include "ggml-cuda/copy-regions.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/kv-resident.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/qsa-topk-sparse.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml-cuda/input-batch.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <chrono>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
static dl_handle_ptr ggml_cuda_nvml_library() {
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    return library;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// device memory that the pools of temporary buffers hold, all backends of a device together (see ggml_cuda_graph_capture_fits)
static std::atomic<int64_t> ggml_cuda_pool_held[GGML_CUDA_MAX_DEVICES];

// device memory that a prompt borrows from the MoE cache and gives back before the first generated token (ggml_backend_prompt_lent).
// CUDA reports it as free meanwhile, but the executable of a graph captured in that time would hold its part of it for good
static std::atomic<int64_t> ggml_cuda_prompt_lent[GGML_CUDA_MAX_DEVICES];

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static bool ggml_cuda_register_host_enabled() {
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int def = 1;
#else
    // pinning the mmap'd model hung or slowed some Linux systems (#6149), and the open kernel modules cannot pin read-only memory
    const int def = 0;
#endif
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_REGISTER_HOST", def) != 0 && !ggml_cuda_pinned_memory_disabled();
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

// GGML_CUDA_HOST_SYNC=block: the host thread sleeps while the GPU runs (interrupt-driven waits) instead of busy polling.
// The ROCm runtime polls by default, which costs a full CPU core per decoding server; under a CPU quota (container, cgroup)
// the polling thread is throttled and submits the next step late. Off by default: with free cores polling wakes up sooner.
static bool ggml_cuda_host_sync_block() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_HOST_SYNC");
        if (env == nullptr || env[0] == '\0' || strcmp(env, "default") == 0) {
            return false;
        }
        if (strcmp(env, "block") == 0) {
            return true;
        }
        GGML_LOG_WARN("ggml_cuda: ignoring unknown GGML_CUDA_HOST_SYNC=%s (use block)\n", env);
        return false;
    }();
    return enabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

#if defined(GGML_USE_HIP)
// hipFree returns before the driver has given the memory back (4 to 9 ms for 500 MiB, about 110 ms for 10 GiB on an R9700), so a buffer
// that is freed and made again can find the card full although it fits. A device allocation that fails soon after a free is asked for
// again every ms, until GGML_HIP_ALLOC_RETRY_MS (default 300, 0 = never) after that free. All other failures return at once.
static std::atomic<int64_t> ggml_hip_free_us { 0 }; // the last device free

// The same delay makes a buffer that changes its size count twice for a moment: before a prompt group the compute buffer goes from 468 to
// 720 MiB, and with 743 MiB free only 23 were left until the driver took the old one back. So an allocation of 16 MiB or more waits until the
// driver counts the last big frees, at most GGML_HIP_FREE_WAIT_MS (default 20, 0 = never) after them, plus 12 ms for every GiB above 1 (measured:
// 2.3 GiB take 29 ms, 6.2 GiB 66 ms), never more than 150 ms. A driver that keeps the memory (HIP on Windows) must not cost this every
// time: after 3 waits in vain in a row only every 64th free waits, until one of them succeeds. A card on which the new buffer leaves
// GGML_HIP_FREE_WAIT_SPARE free as the driver counts now does not wait at all.
struct ggml_hip_freed {
    std::mutex mutex;    // not held during a wait
    int64_t    t_us = 0; // the last big free, 0 = nothing to wait for
    size_t     want = 0; // free memory once the driver has everything back
    size_t     size = 0; // of all frees waited for
    int        vain = 0; // waits in vain in a row
    int        skip = 0; // waits still to leave out
};
static ggml_hip_freed ggml_hip_freed_dev[GGML_CUDA_MAX_DEVICES];
static constexpr size_t GGML_HIP_FREE_WAIT_MIN   = 16u << 20;
static constexpr size_t GGML_HIP_FREE_WAIT_SPARE = 1u << 30;

static int64_t ggml_hip_free_wait_us(size_t size = 0) {
    static const int64_t wait_us = 1000 * (int64_t) std::min(150, std::max(0, ggml_cuda_env_int("GGML_HIP_FREE_WAIT_MS", 20)));
    const int64_t more_mib = (int64_t) (size >> 20) - 1024;
    return wait_us > 0 && more_mib > 0 ? std::min<int64_t>(150000, wait_us + more_mib*12000/1024) : wait_us;
}

// what the driver counts as free. On Linux from sysfs, which other programs see too. 0 = unknown
static size_t ggml_hip_driver_free(int device) {
#if defined(__linux__)
    static std::string path[GGML_CUDA_MAX_DEVICES];
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    std::call_once(once[device], [device] {
        char id[32] = {};
        if (hipDeviceGetPCIBusId(id, sizeof(id), device) == hipSuccess) {
            path[device] = std::string("/sys/bus/pci/devices/") + id + "/mem_info_vram_";
        }
    });
    const auto read = [device](const char * name) {
        size_t v = 0;
        std::ifstream f(path[device] + name);
        return !path[device].empty() && f >> v ? v : (size_t) 0;
    };
    const size_t total = read("total");
    const size_t used  = read("used");
    if (total > used && used > 0) {
        return total - used;
    }
#endif
    size_t free = 0, total_api = 0;
    if (cudaMemGetInfo(&free, &total_api) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return free;
}

static cudaError_t ggml_hip_free(void * ptr) {
    size_t size   = 0;
    int    device = -1;
    if (ptr != nullptr && ggml_hip_free_wait_us() > 0 &&
            (hipMemPtrGetInfo(ptr, &size) != hipSuccess || size < GGML_HIP_FREE_WAIT_MIN || cudaGetDevice(&device) != cudaSuccess)) {
        (void)cudaGetLastError();
        device = -1;
    }
    const size_t free0 = device >= 0 && device < GGML_CUDA_MAX_DEVICES ? ggml_hip_driver_free(device) : 0;
    const cudaError_t err = cudaFree(ptr);
    const int64_t t_us = ggml_time_us();
    ggml_hip_free_us = t_us;
    if (free0 > 0 && err == cudaSuccess) {
        ggml_hip_freed & f = ggml_hip_freed_dev[device];
        std::lock_guard<std::mutex> lock(f.mutex);
        const bool more = f.t_us > 0 && t_us - f.t_us < ggml_hip_free_wait_us(f.size) && free0 < f.want; // the free before this one is still on its way
        f.want = (more ? f.want : free0) + size;
        f.size = (more ? f.size : 0) + size;
        f.t_us = t_us;
    }
    return err;
}

static void ggml_hip_wait_freed(size_t size) {
    int device = 0;
    if (ggml_hip_free_wait_us() == 0 || size < GGML_HIP_FREE_WAIT_MIN || cudaGetDevice(&device) != cudaSuccess || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    ggml_hip_freed & f = ggml_hip_freed_dev[device];
    int64_t t_us  = 0;
    size_t  freed = 0;
    bool    back  = false;
    const int64_t t0 = ggml_time_us();
    for (bool first = true; !back; first = false) {
        size_t want;
        {
            std::lock_guard<std::mutex> lock(f.mutex);
            if (first && f.t_us != 0 && f.skip > 0) {
                f.skip--;
                f.t_us = 0;
            }
            if (f.t_us == 0) {
                return; // nothing to wait for, or another thread has seen the memory come back and takes it now
            }
            t_us  = f.t_us;
            freed = f.size;
            want  = f.want - freed/16; // small allocations since then
        }
        const size_t now = ggml_hip_driver_free(device);
        back = now >= want;
        if (!back) {
            const bool enough = now >= size + GGML_HIP_FREE_WAIT_SPARE;
            const bool late   = ggml_time_us() - t_us >= ggml_hip_free_wait_us(freed);
            if (enough || (late && first)) {
                std::lock_guard<std::mutex> lock(f.mutex);
                if (f.t_us == t_us) {
                    // the free stays noted for the next buffer, which finds this one on the card. One that is over cost nothing and is forgotten
                    f.want -= std::min(f.want, size);
                    f.t_us  = late ? 0 : t_us;
                }
                if (!first) {
                    GGML_LOG_DEBUG("%s: %.2f MiB freed %.1f ms ago are back as far as needed after waiting %.2f ms (GGML_HIP_FREE_WAIT_MS)\n", __func__,
                        freed/1024.0/1024.0, (ggml_time_us() - t_us)/1000.0, (ggml_time_us() - t0)/1000.0);
                }
                return;
            }
            if (late) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }
    const int64_t t1 = ggml_time_us();
    GGML_LOG_DEBUG("%s: %.2f MiB freed %.1f ms ago %s after waiting %.2f ms (GGML_HIP_FREE_WAIT_MS)\n", __func__, freed/1024.0/1024.0,
        (t1 - t_us)/1000.0, back ? "are back" : "are not back", (t1 - t0)/1000.0);
    std::lock_guard<std::mutex> lock(f.mutex);
    if (f.t_us == t_us) {
        f.t_us = 0;
    }
    if (back) {
        f.vain = 0;
        return;
    }
    static std::atomic<int> told { 0 };
    f.vain++;
    if (f.vain == 1 && told.load() == 0) {
        told = 1;
        GGML_LOG_INFO("%s: the driver does not count %.2f MiB as free %.1f ms after they were freed, the next buffer does not wait longer "
            "(GGML_HIP_FREE_WAIT_MS, said once)\n", __func__, freed/1024.0/1024.0, (t1 - t_us)/1000.0);
    }
    if (f.vain >= 3) {
        f.skip = 63;
        if (told.exchange(2) != 2) {
            GGML_LOG_INFO("%s: %d waits in a row were in vain, from now on only every 64th free waits until one succeeds (said once)\n", __func__, f.vain);
        }
    }
}
#undef  cudaFree
#define cudaFree ggml_hip_free // every device free below

static cudaError_t ggml_hip_malloc_retry(void ** ptr, size_t size, cudaError_t err) {
    static const int64_t wait_us = 1000 * (int64_t) std::max(0, ggml_cuda_env_int("GGML_HIP_ALLOC_RETRY_MS", 300));
    static std::atomic<int> n_waits { 0 };
    const int64_t t_free = ggml_hip_free_us;
    int n = 0;
    while (err == cudaErrorMemoryAllocation && t_free > 0 && ggml_time_us() - t_free < wait_us) {
        (void)cudaGetLastError(); // needed: HIP keeps the error of the failed hipMalloc, and the next kernel launch would report it and abort the server
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        err = cudaMalloc(ptr, size);
        n++;
    }
    if (n > 0) {
        GGML_LOG_DEBUG("%s: wait %d: %.2f MiB %s after %d retries, %.1f ms after the last free (GGML_HIP_ALLOC_RETRY_MS)\n", __func__, ++n_waits,
            size/1024.0/1024.0, err == cudaSuccess ? "allocated" : "still not free", n, (ggml_time_us() - t_free)/1000.0);
    }
    return err;
}
#endif

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // said once: reports of this path going wrong come from users who did not know a front-end set the variable
            GGML_LOG_WARN_ONCE("GGML_CUDA_ENABLE_UNIFIED_MEMORY is set, allocating device memory as managed. "
                               "On integrated GPUs this draws host RAM instead of the device carve-out, which is "
                               "usually slower and can reduce the largest model that will load. Unset the variable "
                               "or set it to 0 to disable it.\n");

            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
#if defined(GGML_USE_HIP)
        ggml_hip_wait_freed(size);
#endif
        err = cudaMalloc(ptr, size);
#if defined(GGML_USE_HIP)
        err = ggml_hip_malloc_retry(ptr, size, err);
#endif
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

// Debug only: GGML_CUDA_DEBUG_BALLAST_MIB=N (or N0,N1,... per physical device) allocates and writes N MiB of device memory
// per device when the backend initializes and keeps it until the process exits, so cudaMemGetInfo, the memory fit and
// everything else in this process see a card with N MiB less free memory. Unlike a separate process holding memory, this
// also works on Windows WDDM, where each process sees its own virtualized budget. Off (no effect) unless the variable is set.
// GGML_CUDA_DEBUG_BALLAST_TOUCH_MS=T (optional) re-writes 4 KiB of every ballast chunk every T ms from a helper thread.
static void ggml_cuda_debug_ballast(int device_count) {
    const char * env = getenv("GGML_CUDA_DEBUG_BALLAST_MIB");
    if (env == nullptr || env[0] == '\0') {
        return;
    }
    struct chunk { int device; void * ptr; };
    static std::vector<chunk> chunks; // never freed: the ballast lives until the process exits
    const size_t chunk_mib = 512;
    std::vector<long long> want;
    for (const char * p = env; *p != '\0';) {
        char * end = nullptr;
        const long long v = strtoll(p, &end, 10);
        if (end == p) {
            break;
        }
        want.push_back(v);
        p = *end == ',' ? end + 1 : end;
    }
    for (int id = 0; id < device_count && !want.empty(); ++id) {
        const long long mib = want[std::min((size_t) id, want.size() - 1)];
        if (mib <= 0) {
            continue;
        }
        CUDA_CHECK(cudaSetDevice(id));
        size_t held = 0;
        while (held < (size_t) mib) {
            const size_t step = std::min(chunk_mib, (size_t) mib - held);
            void * ptr = nullptr;
            if (cudaMalloc(&ptr, step << 20) != cudaSuccess) {
                (void) cudaGetLastError();
                break;
            }
            if (cudaMemset(ptr, 0x5a, step << 20) != cudaSuccess) {
                (void) cudaGetLastError();
            }
            chunks.push_back({id, ptr});
            held += step;
        }
        (void) cudaDeviceSynchronize();
        size_t free_b = 0, total_b = 0;
        (void) cudaMemGetInfo(&free_b, &total_b);
        GGML_LOG_WARN("%s: GGML_CUDA_DEBUG_BALLAST_MIB: device %d holds %zu of %lld MiB, cudaMemGetInfo now %zu MiB free of %zu MiB\n",
                      __func__, id, held, mib, free_b >> 20, total_b >> 20);
    }
    const char * touch_env = getenv("GGML_CUDA_DEBUG_BALLAST_TOUCH_MS");
    const int touch_ms = touch_env ? atoi(touch_env) : 0;
    if (touch_ms > 0 && !chunks.empty()) {
        std::thread([touch_ms]() {
            std::vector<cudaStream_t> streams(GGML_CUDA_MAX_DEVICES, nullptr);
            for (unsigned int i = 1;; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(touch_ms));
                for (const chunk & c : chunks) {
                    if (cudaSetDevice(c.device) != cudaSuccess) {
                        continue;
                    }
                    if (streams[c.device] == nullptr && cudaStreamCreateWithFlags(&streams[c.device], cudaStreamNonBlocking) != cudaSuccess) {
                        (void) cudaGetLastError();
                        continue;
                    }
                    (void) cudaMemsetAsync(c.ptr, (int) (i & 0xff), 4096, streams[c.device]);
                }
                for (cudaStream_t s : streams) {
                    if (s != nullptr) {
                        (void) cudaStreamSynchronize(s);
                    }
                }
                (void) cudaGetLastError();
            }
        }).detach();
        GGML_LOG_WARN("%s: GGML_CUDA_DEBUG_BALLAST_TOUCH_MS: re-writing the ballast every %d ms\n", __func__, touch_ms);
    }
}

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    CUDA_CHECK(cudaDriverGetVersion(&info.driver_version));
    CUDA_CHECK(cudaRuntimeGetVersion(&info.runtime_version));
    GGML_LOG_INFO("%s: driver %d.%d, runtime %d.%d\n", __func__,
                  info.driver_version / 1000, info.driver_version % 1000 / 10,
                  info.runtime_version / 1000, info.runtime_version % 1000 / 10);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    dl_handle_ptr library = ggml_cuda_nvml_library();
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#elif defined(GGML_USE_HGGC)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_HGGC + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)

        // Before the first stream of the device: the ROCm runtime picks the signal type (interrupt or poll only) when it
        // creates a queue, so a later change leaves the existing queues polling.
        if (ggml_cuda_host_sync_block() && info.devices[id].virtual_index == 0) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            const cudaError_t err = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
            if (err != cudaSuccess) {
                GGML_LOG_WARN("%s: device %d: GGML_CUDA_HOST_SYNC=block not applied: %s\n", __func__, id, cudaGetErrorString(err));
            }
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
        // CUDA 13 dropped compute_61, so the Pascal code can only be compiled with an older toolkit
        GGML_LOG_INFO(
            "Consider compiling with CUDA 12, -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing (CUDA 13 cannot compile for compute_61).\n");
#else
        GGML_LOG_INFO(
            "Consider compiling with -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing.\n");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    ggml_cuda_debug_ballast(info.physical_device_count);

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// GGML_CUDA_POOL_PLAN=0: the convolutions' work memory is not reported and a pool that gets no memory ends the process, as before
static bool ggml_cuda_pool_plan_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("GGML_CUDA_POOL_PLAN");
        return s == nullptr || atoi(s) != 0;
    }();
    return enabled;
}

// Set while a graph of an application with extensions runs (ggml-ext.h), which handles a failed graph: a pool that gets no memory
// then fails the graph (GGML_STATUS_ALLOC_FAILED) instead of ending the process. Never set in a program without extensions.
struct ggml_cuda_pool_out_of_memory {};
static thread_local bool ggml_cuda_pool_failure_recoverable = false;

static void ggml_cuda_pool_alloc_failed(int device, size_t size) {
    if (ggml_cuda_pool_failure_recoverable) {
        GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: no %.2f MiB of work memory left on the device\n", device, size/1024.0/1024.0);
        throw ggml_cuda_pool_out_of_memory();
    }
}

// #define DEBUG_CUDA_MALLOC

// GGML_CUDA_POOL_CROSS_FLUSH=1: an allocation that runs out of device memory also frees the idle cached pool buffers
// of the other backend contexts (text model, MTP / draft, mtmd encoder) on the device and retries once, see
// pool-peers.h. Off (unset or 0): no context registers and nothing changes
static bool ggml_cuda_pool_cross_flush_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_CROSS_FLUSH");
    return enabled;
}

static ggml_cuda_pool_peer_registry<ggml_backend_cuda_context> & ggml_cuda_pool_peers() {
    static ggml_cuda_pool_peer_registry<ggml_backend_cuda_context> registry;
    return registry;
}

// the context whose graph this thread computes: its mutex is held, so it is never try_locked from this thread
static thread_local ggml_backend_cuda_context * ggml_cuda_cross_flush_self = nullptr;

// returns the bytes freed in the other contexts, logs every engagement
static size_t ggml_cuda_pool_cross_flush(int device, const ggml_backend_cuda_context * self, const char * what, size_t size) {
    if (!ggml_cuda_pool_cross_flush_enabled()) {
        return 0;
    }
    const auto res = ggml_cuda_pool_peers().flush_others(device, self, ggml_cuda_cross_flush_self);
    GGML_LOG_INFO(GGML_CUDA_NAME "%d: GGML_CUDA_POOL_CROSS_FLUSH: %s of %.2f MiB failed, freed %.2f MiB of idle "
        "pool buffers in %d of %d other contexts (%d busy)\n", device, what, size/1024.0/1024.0, res.freed/1024.0/1024.0,
        res.n_flushed, res.n_peers, res.n_busy);
    ggml_cuda_set_device(device);
    return res.freed;
}

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                ggml_cuda_pool_held[ggml_cuda_get_physical_device(device)] -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    size_t flush_cached() override {
        const size_t cached = pool_size;
        if (cached == 0) {
            return 0;
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        clear_pool();
        invalidate_cuda_graphs();
        return cached - pool_size;
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            } else if (err == cudaErrorMemoryAllocation) {
                ggml_cuda_pool_alloc_failed(device, look_ahead_size);
            }
        }
        if (err == cudaErrorMemoryAllocation && ggml_cuda_pool_cross_flush_enabled()) {
            (void)cudaGetLastError();
            if (ggml_cuda_pool_cross_flush(device, &ctx, "pool alloc", look_ahead_size) > 0) {
                err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
                GGML_LOG_INFO(GGML_CUDA_NAME "%d: GGML_CUDA_POOL_CROSS_FLUSH: pool alloc retry %s\n", device,
                    err == cudaSuccess ? "succeeded" : "failed");
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
        ggml_cuda_pool_held[ggml_cuda_get_physical_device(device)] += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        ggml_cuda_pool_held[ggml_cuda_get_physical_device(device)] -= size;
        invalidate_cuda_graphs();
    }

    size_t missing(size_t size) const override {
        for (const ggml_cuda_buffer & b : buffer_pool) {
            if (b.ptr != nullptr && b.size >= size) {
                return 0;
            }
        }
        return size + size / 20;
    }
};

// HIP: the lendable buffers map their memory in chunks without the pool with virtual memory (GGML_HIP_NO_VMM, the default)
#if (defined(GGML_USE_VMM) || defined(GGML_USE_HIP)) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_LENDABLE_AVAILABLE
#endif

#if defined(GGML_USE_VMM) || defined(GGML_CUDA_LENDABLE_AVAILABLE)
// cuMemSetAccess on a just-mapped range can return a transient CUDA_ERROR_NOT_READY on a nearly full device (Windows / WSL2): retry with a short sleep
static CUresult ggml_cuda_mem_set_access(CUdeviceptr ptr, size_t size, const CUmemAccessDesc * desc, size_t count) {
    CUresult r = cuMemSetAccess(ptr, size, desc, count);
#if !defined(GGML_USE_MUSA)
#if defined(GGML_USE_HIP)
    const CUresult not_ready = hipErrorNotReady;
#else
    const CUresult not_ready = CUDA_ERROR_NOT_READY;
#endif // defined(GGML_USE_HIP)
    for (int i = 0; i < 20 && r == not_ready; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(i < 10 ? 1 : 10));
        r = cuMemSetAccess(ptr, size, desc, count);
    }
#endif // !defined(GGML_USE_MUSA)
    return r;
}
#endif // defined(GGML_USE_VMM) || defined(GGML_CUDA_LENDABLE_AVAILABLE)

// pool with virtual memory
#if defined(GGML_USE_VMM)

struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
            ggml_cuda_pool_held[physical_device] -= pool_size;
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            const CUresult create_result = cuMemCreate(&handle, reserve_size, &prop, 0);
            if (create_result == CUDA_ERROR_OUT_OF_MEMORY) {
                ggml_cuda_pool_alloc_failed(device, reserve_size);
            }
            CU_CHECK(create_result);

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(ggml_cuda_mem_set_access(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(ggml_cuda_mem_set_access(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;
            ggml_cuda_pool_held[physical_device] += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }

    size_t missing(size_t size) const override {
        const size_t avail = pool_size - pool_used;
        return size > avail ? granularity * ((size - avail + granularity - 1) / granularity) : 0;
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()),
    internal_async(std::make_unique<ggml_cuda_internal_async>()) {
    if (ggml_cuda_pool_cross_flush_enabled()) {
        ggml_cuda_pool_peers().add(this);
        cross_flush_registered = true;
    }
}

// called by another context with cross_flush_mutex held: this context is not computing a graph
size_t ggml_backend_cuda_context::peer_flush(int dev) {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    size_t freed = 0;
    for (int is = 0; is < GGML_CUDA_MAX_STREAMS; ++is) {
        if (pools[dev][is] != nullptr) {
            freed += pools[dev][is]->flush_cached();
        }
    }
    return freed;
}

// GGML_CUDA_BLAS_FALLBACK=0: abort when the cuBLAS handle or workspace can not be allocated, as before
static bool ggml_cuda_blas_fallback_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_BLAS_FALLBACK");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// GGML_CUDA_BLAS_PREINIT: create the cuBLAS handle and workspace at backend init (1) or on the first cuBLAS call (0, as before).
// Default on for HIP, where the first hipBLAS call takes about 230 MiB (handle, 32 MiB workspace, hipBLASLt state; ROCm 10.2,
// gfx1201) that a memory fit never saw. Default off for CUDA: a device that never runs a cuBLAS GEMM would pay for it
static bool ggml_cuda_blas_preinit_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_BLAS_PREINIT");
        if (env != nullptr) {
            return atoi(env) != 0;
        }
#if defined(GGML_USE_HIP)
        return true;
#else
        return false;
#endif
    }();
    return enabled;
}

cublasHandle_t ggml_backend_cuda_context::cublas_handle_try() {
    cublasHandle_t & handle = cublas_handles[device][curr_stream_no];
    if (handle != nullptr) {
        return handle;
    }

    const bool fallback = ggml_cuda_blas_fallback_enabled();
    int64_t & fail_us = cublas_fail_us[device][curr_stream_no];
    // an out-of-memory device is tried again at most once per second, not on every matmul
    if (fallback && fail_us != 0 && ggml_time_us() - fail_us < 1000000) {
        return nullptr;
    }

    ggml_cuda_set_device(device);

    // the cached pool buffers of the device are the only memory this context can give back
    auto flush_pools = [&]() {
        size_t freed = 0;
        for (int is = 0; is < GGML_CUDA_MAX_STREAMS; ++is) {
            if (pools[device][is] != nullptr) {
                freed += pools[device][is]->flush_cached();
            }
        }
        return freed;
    };

    cublasStatus_t st = cublasCreate(&handle);
    if (st != CUBLAS_STATUS_SUCCESS && fallback) {
        handle = nullptr;
        (void) cudaGetLastError();
        if (flush_pools() > 0) {
            st = cublasCreate(&handle);
        }
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (!fallback) {
            CUBLAS_CHECK(st);
        }
        handle = nullptr;
        (void) cudaGetLastError();
        if (fail_us == 0) {
            GGML_LOG_WARN("%s: device %d: creating the cuBLAS handle failed (%s), using the non-BLAS matmul kernels where possible\n",
                __func__, device, cublas_get_error_str(st));
        }
        fail_us = std::max<int64_t>(ggml_time_us(), 1);
        return nullptr;
    }
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
    CUBLAS_CHECK(cublasSetStream(handle, stream()));

#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
    if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
        cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
        const int cc = ggml_cuda_info().devices[device].cc;
        cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
    }
    void *& workspace = cublas_workspaces[device][curr_stream_no];
    cudaError_t err = cudaMalloc(&workspace, cublas_workspace_sizes[device]);
    if (err != cudaSuccess && fallback) {
        workspace = nullptr;
        (void) cudaGetLastError();
        if (flush_pools() > 0) {
            err = cudaMalloc(&workspace, cublas_workspace_sizes[device]);
        }
    }
    if (err != cudaSuccess) {
        if (!fallback) {
            CUDA_CHECK(err);
        }
        workspace = nullptr;
        (void) cudaGetLastError();
        // without its workspace the library would allocate on its own and fail inside the GEMM, so give the handle up
        CUBLAS_CHECK(cublasDestroy(handle));
        handle = nullptr;
        if (fail_us == 0) {
            GGML_LOG_WARN("%s: device %d: allocating the %zu MiB cuBLAS workspace failed (out of memory), "
                "using the non-BLAS matmul kernels where possible\n", __func__, device, cublas_workspace_sizes[device] / (1024*1024));
        }
        fail_us = std::max<int64_t>(ggml_time_us(), 1);
        return nullptr;
    }
    CUBLAS_CHECK(cublasSetWorkspace(handle, workspace, cublas_workspace_sizes[device]));
#endif
    if (fail_us != 0) {
        GGML_LOG_INFO("%s: device %d: cuBLAS handle created after an earlier out-of-memory failure\n", __func__, device);
        fail_us = 0;
    }
    return handle;
}

bool ggml_backend_cuda_context::cublas_preinit() {
    const int stream_no_prev = curr_stream_no;
    curr_stream_no = 0;
    size_t free_before = 0;
    size_t free_after  = 0;
    size_t total       = 0;
    ggml_cuda_set_device(device);
    const bool log_mem = cudaMemGetInfo(&free_before, &total) == cudaSuccess;
    const bool ok = cublas_handle_try() != nullptr;
    if (log_mem && cudaMemGetInfo(&free_after, &total) == cudaSuccess) {
        GGML_LOG_DEBUG("%s: device %d: cuBLAS handle and workspace %s at init, %.2f MiB of device memory (GGML_CUDA_BLAS_PREINIT=0 to defer)\n",
            __func__, device, ok ? "created" : "NOT created", (double) ((int64_t) free_before - (int64_t) free_after) / (1024.0*1024.0));
    }
    (void) cudaGetLastError();
    curr_stream_no = stream_no_prev;
    return ok;
}

#ifdef USE_CUDA_GRAPH
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(uint64_t graph_key, int64_t time_now) {
    // Give all cached graphs 10s to be reused after an idle period, without updating each graph.
    if (!cuda_graphs.empty() && time_now - last_graph_use_time >= 10'000'000) {
        next_graph_eviction_time = time_now + 10'000'000;
    }
    last_graph_use_time = time_now;

    // Sweep every 5s during active use, evicting graphs unused for at least 10s.
    if (time_now >= next_graph_eviction_time) {
        next_graph_eviction_time = time_now + 5'000'000;
        for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
            if (it->first != graph_key && time_now - it->second->last_used_time >= 10'000'000) {
                graph_nodes_freed += it->second->n_captured_nodes();
                it = cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto it = cuda_graphs.find(graph_key);
    if (it == cuda_graphs.end()) {
        it = cuda_graphs.emplace(graph_key, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

std::atomic<bool> ggml_cuda_device_has_stream[GGML_CUDA_MAX_DEVICES] = {};

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    if (cross_flush_registered) {
        // before anything is destroyed: a flush in progress holds the registry mutex until it is done with this context
        ggml_cuda_pool_peers().remove(this);
        cross_flush_registered = false;
    }
    if (getenv("GGML_CUDA_Q8_1_REUSE_STATS")) {
        GGML_LOG_INFO("%s: src1 q8_1 reuse: %lld hits, %lld quantizations\n", __func__,
            (long long) src1_cache.n_hit, (long long) src1_cache.n_miss);
    }
    if (mm_id_joined > 0) {
        GGML_LOG_INFO("%s: %lld joined expert products, %lld of them read the packed activations of the one before\n", __func__,
            (long long) mm_id_joined, (long long) mm_id_reused);
    }
    if (n_miss_passes > 0) {
        GGML_LOG_INFO("%s: GGML_CUDA_MOE_MISS_STREAM=1: %lld second expert passes ran beside the first ones\n", __func__, (long long) n_miss_passes);
    }
    if (ggml_cuda_softcap_relu_sqr_enabled()) {
        GGML_LOG_INFO("%s: GGML_CUDA_SOFTCAP_RELU_SQR=1: %lld chains in one kernel, %lld of them packed for their product, %lld separate\n", __func__,
            (long long) softcap_relu_sqr.joined, (long long) softcap_relu_sqr.packed, (long long) softcap_relu_sqr.separate);
    }
    ggml_cuda_hc_streams_report(*this);
    ggml_cuda_gdp_report(*this);
#ifndef GGML_USE_HIP // mmq.cu has it only for CUDA: a call here leaves the ROCm library without a symbol, and it does not load
    ggml_cuda_mmq_pipe_tma_report();
#endif
    mm_id_packed.release();
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (q8_1_once.data != nullptr) {
        CUDA_CHECK(cudaFree(q8_1_once.data));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_cuda_lendable_mem;
static void ggml_cuda_lendable_mem_free(ggml_cuda_lendable_mem * mem);

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;
    ggml_cuda_lendable_mem * lendable = nullptr; // see ggml_backend_cuda_lendable_buffer_alloc: dev_ptr is a VMM range, not a cudaMalloc

#ifdef GGML_USE_HIP
    // hipMemcpyAsync() from pageable memory keeps the source range mapped for DMA.
    // For mmap() models this can exceed the resident memory limit and hang (ggml-org/llama.cpp#19482).
    // Stage large uploads through a 2x1 MiB pinned buffer on two streams.
    // Stream ordering synchronizes each host memcpy with its H2D DMA.

    static constexpr size_t staged_memcpy_min_bytes  = 128 * 1024 * 1024;
    static constexpr size_t staged_memcpy_chunk_size =   1 * 1024 * 1024;

    struct upload_chunk {
        char       * dst;
        const char * src;
        size_t       row_size;
        size_t       stride_src;
        size_t       n_rows;
    };

    static void upload_memcpy(void * user_data) {
        auto * c = (upload_chunk *) user_data;
        if (c->stride_src == c->row_size || c->n_rows == 1) {
            memcpy(c->dst, c->src, c->row_size * c->n_rows);
        } else {
            for (size_t r = 0; r < c->n_rows; r++) {
                memcpy(c->dst + r*c->row_size, c->src + r*c->stride_src, c->row_size);
            }
        }
    }

    std::mutex   staged_mutex;
    cudaStream_t staged_stream   = nullptr;
    char *       staged_host_buf = nullptr;

    bool memcpy_host_to_device_staged(
            char * dst, size_t stride_dst,
            const char * src, size_t stride_src,
            size_t row_size, size_t n_rows, cudaStream_t stream) {
        if (row_size == 0 || n_rows == 0) {
            return true;
        }

        std::lock_guard<std::mutex> lock(staged_mutex);

        if (staged_host_buf == nullptr) {
            staged_host_buf = (char *) ggml_cuda_host_malloc(2 * staged_memcpy_chunk_size);
            if (staged_host_buf == nullptr) {
                return false;
            }
        }

        if (staged_stream == nullptr) {
            if (cudaStreamCreateWithFlags(&staged_stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }

        cudaStream_t strm[2] = { stream, staged_stream };
        std::vector<upload_chunk> chunks;

        if (row_size < staged_memcpy_chunk_size && n_rows > 1) {
            const size_t rows_per_chunk = staged_memcpy_chunk_size / row_size;
            const size_t n_chunks       = (n_rows + rows_per_chunk - 1) / rows_per_chunk;
            chunks.reserve(n_chunks);

            for (size_t r = 0, i = 0; r < n_rows; r += rows_per_chunk, i++) {
                const size_t chunk_rows = std::min(rows_per_chunk, n_rows - r);
                const int    s          = i % 2;
                char *       h          = staged_host_buf + s*staged_memcpy_chunk_size;

                chunks.push_back({ h, src + r*stride_src, row_size, stride_src, chunk_rows });
                CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                if (stride_dst == row_size) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst + r*stride_dst, h, row_size*chunk_rows, cudaMemcpyHostToDevice, strm[s]));
                } else {
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        dst + r*stride_dst, stride_dst, h, row_size, row_size, chunk_rows, cudaMemcpyHostToDevice, strm[s]));
                }
            }
        } else {
            const size_t chunk_size     = std::min(row_size, staged_memcpy_chunk_size);
            const size_t chunks_per_row = (row_size + chunk_size - 1) / chunk_size;
            chunks.reserve(n_rows * chunks_per_row);

            for (size_t r = 0; r < n_rows; r++) {
                for (size_t c = 0; c < chunks_per_row; c++) {
                    const size_t nbytes = std::min(chunk_size, row_size - c*chunk_size);
                    const int    s      = (r*chunks_per_row + c) % 2;
                    char *       h      = staged_host_buf + s*staged_memcpy_chunk_size;

                    chunks.push_back({ h, src + r*stride_src + c*chunk_size, nbytes, nbytes, 1 });
                    CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                    CUDA_CHECK(cudaMemcpyAsync(dst + r*stride_dst + c*chunk_size, h, nbytes, cudaMemcpyHostToDevice, strm[s]));
                }
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(strm[0]));
        CUDA_CHECK(cudaStreamSynchronize(strm[1]));

        return true;
    }
#endif // GGML_USE_HIP

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
#ifdef GGML_USE_HIP
        if (staged_host_buf != nullptr) {
            CUDA_CHECK(cudaFreeHost(staged_host_buf));
        }
        if (staged_stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(staged_stream));
        }
#endif // GGML_USE_HIP
        if (lendable != nullptr) {
            ggml_cuda_lendable_mem_free(lendable);
            return;
        }
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_keepalive_fill_wake(ggml_cuda_get_physical_device(ctx->device), false);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// rows of `size` bytes, see ggml_cuda_staged_copy
static bool ggml_cuda_staged_copy_2d(const int device, const bool to_host, char * dev, const size_t stride_dev, char * host, const size_t stride_host,
        const size_t size, const size_t n_rows) {
    if (!ggml_cuda_staged_copy_enabled(device, false)) {
        return false;
    }
    std::vector<ggml_cuda_staged_seg> segs(n_rows);
    for (size_t i = 0; i < n_rows; i++) {
        segs[i] = { dev + i*stride_dev, host + i*stride_host, size };
    }
    return ggml_cuda_staged_copy(device, to_host, segs.data(), segs.size(), false);
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_keepalive_fill_wake(ggml_cuda_get_physical_device(ctx->device), false);
#ifdef GGML_USE_HIP
    const ggml_cuda_staged_seg seg = { (char *) tensor->data + offset, (char *) data, size };
    if (ggml_cuda_staged_copy(ctx->device, false, &seg, 1, false)) {
        return;
    }
    if (size >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, size,
                (const char *) data, size, size, 1, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    const ggml_cuda_staged_seg seg = { (char *) tensor->data + offset, (char *) data, size };
    if (ggml_cuda_staged_copy(ctx->device, true, &seg, 1, false)) {
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_keepalive_fill_wake(ggml_cuda_get_physical_device(ctx->device), false);
#ifdef GGML_USE_HIP
    if (ggml_cuda_staged_copy_2d(ctx->device, false, (char *) tensor->data + offset, stride_tensor, (char *) data, stride_data, size, n_copies)) {
        return;
    }
    if (size*n_copies >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, stride_tensor,
                (const char *) data, stride_data, size, n_copies, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_staged_copy_2d(ctx->device, true, (char *) tensor->data + offset, stride_tensor, (char *) data, stride_data, size, n_copies)) {
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }
    size_t staged_max = ggml_cuda_staged_copy_write_max(ctx->device);
    std::vector<ggml_cuda_staged_seg> segs;
    for (size_t i = 0; i < n_tensors && staged_max > 0; i++) {
        if (sizes[i] > 0) {
            segs.push_back({ (char *) tensors[i]->data + offsets[i], (char *) data[i], sizes[i] });
        }
    }
    if (staged_max > 0 && staged_max < SIZE_MAX) {
        if (ggml_cuda_staged_overlaps(segs.data(), segs.size(), false)) {
            staged_max = SIZE_MAX; // the last write wins, so all of them stay in one order
        }
        segs.erase(std::remove_if(segs.begin(), segs.end(), [&](const ggml_cuda_staged_seg & s) { return s.size > staged_max; }), segs.end());
    }
    const bool staged = (staged_max == SIZE_MAX || segs.size() > 1) && ggml_cuda_staged_copy(ctx->device, false, segs.data(), segs.size(), true);

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0 || (staged && sizes[i] <= staged_max)) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }
    if (ggml_cuda_staged_copy_enabled(ctx->device, true)) {
        std::vector<ggml_cuda_staged_seg> segs(n_tensors);
        for (size_t i = 0; i < n_tensors; i++) {
            segs[i] = { (char *) tensors[i]->data + offsets[i], (char *) data[i], sizes[i] };
        }
        if (ggml_cuda_staged_copy(ctx->device, true, segs.data(), segs.size(), true)) {
            return;
        }
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_keepalive_fill_wake(ggml_cuda_get_physical_device(ctx->device), false);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err == cudaErrorMemoryAllocation && ggml_cuda_pool_cross_flush_enabled()) {
        (void)cudaGetLastError();
        if (ggml_cuda_pool_cross_flush(buft_ctx->device, nullptr, "buffer alloc", size) > 0) {
            err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
            GGML_LOG_INFO(GGML_CUDA_NAME "%d: GGML_CUDA_POOL_CROSS_FLUSH: buffer alloc retry %s\n", buft_ctx->device,
                err == cudaSuccess ? "succeeded" : "failed");
        }
    }
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

// Lendable device buffers (the MoE cache's prompt-time loan, LLAMA_MOE_PROMPT_LEND): an ordinary CUDA buffer (same interface, so
// every CUDA path treats it as device memory) whose physical memory is mapped in chunks behind one reserved virtual range. The owner
// gives whole chunks of an idle range back to the device (decommit: cudaMemGetInfo sees them free, other allocations may use them)
// and maps them again later (recommit) at the same addresses, so tensors, views and captured graphs keep their pointers. A kernel
// must never touch a decommitted range (it faults): the owner keeps its contents unreferenced while it is lent.
struct ggml_cuda_lendable_mem {
    int    device  = 0;
    int    phys    = 0;
    size_t chunk   = 0;
    size_t n_chunk = 0;
    size_t size    = 0; // reserved bytes, n_chunk*chunk
#ifdef GGML_CUDA_LENDABLE_AVAILABLE
    CUdeviceptr va = 0;
#endif
    std::vector<uint8_t> mapped; // [n_chunk]
    size_t n_unmapped = 0;
    int64_t prompt_lent = 0; // see ggml_backend_cuda_prompt_lent
};

#ifdef GGML_CUDA_LENDABLE_AVAILABLE
static CUmemAccessDesc ggml_cuda_lendable_access(int phys) {
    CUmemAccessDesc acc = {};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id   = phys;
    acc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return acc;
}

// the address of chunk c
static CUdeviceptr ggml_cuda_lendable_at(const ggml_cuda_lendable_mem * mem, size_t c) {
    return (CUdeviceptr) (c*mem->chunk + (uintptr_t) mem->va);
}

// CUDA reads the granularity with the device list. HIP asks for it here, and only with GGML_HIP_LENDABLE=1 (default off):
// 0 = no lendable buffers on this device
static size_t ggml_cuda_lendable_granularity(int device) {
#if defined(GGML_USE_HIP)
    static const bool on = [] {
        const char * env = getenv("GGML_HIP_LENDABLE");
        return env != nullptr && atoi(env) != 0;
    }();
    if (!on) {
        return 0;
    }
    const int phys = ggml_cuda_info().devices[device].physical_device;
    int vmm = 0;
    if (cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, phys) != CUDA_SUCCESS || !vmm) {
        GGML_LOG_WARN("%s: device %d has no virtual memory management\n", __func__, device);
        return 0;
    }
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = phys;
    size_t res = 0;
    if (cuMemGetAllocationGranularity(&res, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) {
        return 0;
    }
    return res;
#else
    return ggml_cuda_info().devices[device].vmm ? ggml_cuda_info().devices[device].vmm_granularity : 0;
#endif // defined(GGML_USE_HIP)
}

// unmap n chunks from chunk c on; HIP unmaps each mapping on its own
static CUresult ggml_cuda_lendable_unmap(ggml_cuda_lendable_mem * mem, size_t c, size_t n) {
#if defined(GGML_USE_HIP)
    for (size_t i = 0; i < n; ++i) {
        const CUresult r = cuMemUnmap(ggml_cuda_lendable_at(mem, c + i), mem->chunk);
        if (r != CUDA_SUCCESS) {
            return r;
        }
    }
    return CUDA_SUCCESS;
#else
    return cuMemUnmap(ggml_cuda_lendable_at(mem, c), n*mem->chunk);
#endif // defined(GGML_USE_HIP)
}

// map chunk c; the handle is released at once, the mapping keeps the memory until it is unmapped
static CUresult ggml_cuda_lendable_map(ggml_cuda_lendable_mem * mem, size_t c, bool access = true) {
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = mem->phys;
    CUmemGenericAllocationHandle h;
    CUresult r = cuMemCreate(&h, mem->chunk, &prop, 0);
    if (r != CUDA_SUCCESS) {
        return r;
    }
    r = cuMemMap(ggml_cuda_lendable_at(mem, c), mem->chunk, 0, h, 0);
    cuMemRelease(h);
    if (r != CUDA_SUCCESS) {
        return r;
    }
    mem->mapped[c] = 1;
    if (access) {
        const CUmemAccessDesc acc = ggml_cuda_lendable_access(mem->phys);
        r = ggml_cuda_mem_set_access(ggml_cuda_lendable_at(mem, c), mem->chunk, &acc, 1);
        if (r != CUDA_SUCCESS) {
            (void) cuMemUnmap(ggml_cuda_lendable_at(mem, c), mem->chunk);
            mem->mapped[c] = 0;
            return r;
        }
    }
    return CUDA_SUCCESS;
}
#endif // GGML_CUDA_LENDABLE_AVAILABLE

static void ggml_cuda_lendable_mem_free(ggml_cuda_lendable_mem * mem) {
    ggml_cuda_prompt_lent[mem->phys] -= mem->prompt_lent;
#ifdef GGML_CUDA_LENDABLE_AVAILABLE
    if (mem->va) {
        ggml_cuda_set_device(mem->device);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (size_t c = 0; c < mem->n_chunk; ++c) {
            if (mem->mapped[c]) {
                (void) cuMemUnmap(ggml_cuda_lendable_at(mem, c), mem->chunk);
            }
        }
        cuMemAddressFree(mem->va, mem->size);
    }
#endif // GGML_CUDA_LENDABLE_AVAILABLE
    delete mem;
}

#ifdef GGML_CUDA_LENDABLE_AVAILABLE
// LLAMA_MOE_EXPERTS_AT=1: the prompt products count the places of experts in the MoE cache and in the compute buffer from one base, in blocks
// with int ("ggml_backend_experts_at"). Without a wish the driver puts a reserved range far away from usual allocations (129,624 GB on Linux with
// driver 580), so a range close to them is asked for. It takes the wish or gives another address: then the next one, at last without a wish
static CUresult ggml_cuda_lendable_reserve(ggml_cuda_lendable_mem * mem) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_MOE_EXPERTS_AT");
        return env != nullptr && atoi(env) != 0;
    }();
    void * usual = nullptr; // where an allocation lies now
    if (enabled && cudaMalloc(&usual, 1 << 20) != cudaSuccess) {
        (void) cudaGetLastError();
        usual = nullptr;
    }
    if (usual != nullptr) {
        CUDA_CHECK(cudaFree(usual));
        const int64_t gib = (int64_t) 1 << 30, at = (int64_t) (uintptr_t) usual, size = (int64_t) mem->size, chunk = (int64_t) mem->chunk;
        // later allocations tend to lie below, so the places above come first
        for (const int64_t d : { 2*gib, 8*gib, 32*gib, -8*gib - size, -32*gib - size }) {
            const int64_t wish = (at + d)/chunk*chunk;
            if (wish <= 0 || cuMemAddressReserve(&mem->va, mem->size, chunk, (CUdeviceptr) wish, 0) != CUDA_SUCCESS) {
                continue;
            }
            const int64_t got = (int64_t) mem->va;
            if (std::max(got + size, at) - std::min(got, at) <= 64*gib) {
                return CUDA_SUCCESS;
            }
            cuMemAddressFree(mem->va, mem->size);
        }
        mem->va = 0;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return cuMemAddressReserve(&mem->va, mem->size, mem->chunk, 0, 0);
}
#endif // GGML_CUDA_LENDABLE_AVAILABLE

// a lendable buffer of buffer type buft (a CUDA device buffer type), nullptr when the device has no VMM; chunk_hint = 0: the
// allocation granularity, at most 8192 chunks
static ggml_backend_buffer_t ggml_backend_cuda_lendable_buffer_alloc(ggml_backend_buffer_type_t buft, size_t size, size_t chunk_hint) {
#ifdef GGML_CUDA_LENDABLE_AVAILABLE
    if (buft == nullptr || buft->iface.get_name != ggml_backend_cuda_buffer_type_get_name || size == 0) {
        return nullptr;
    }
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;
    const int device = buft_ctx->device;
    const size_t gran = ggml_cuda_lendable_granularity(device);
    if (gran == 0) {
        return nullptr;
    }
    ggml_cuda_set_device(device);
    size_t chunk = std::max(gran, GGML_PAD(chunk_hint, gran));
    while ((size + chunk - 1)/chunk > 8192) {
        chunk += gran;
    }
    auto * mem = new ggml_cuda_lendable_mem();
    mem->device  = device;
    mem->phys    = ggml_cuda_info().devices[device].physical_device;
    mem->chunk   = chunk;
    mem->n_chunk = (size + chunk - 1)/chunk;
    mem->size    = mem->n_chunk*chunk;
    mem->mapped.assign(mem->n_chunk, 0);
    CUresult r = ggml_cuda_lendable_reserve(mem);
    if (r != CUDA_SUCCESS) {
        mem->va = 0;
    }
#if defined(GGML_USE_HIP)
    ggml_hip_wait_freed(mem->size); // the chunks take the place of a buffer that was freed right before
#endif // defined(GGML_USE_HIP)
    for (size_t c = 0; r == CUDA_SUCCESS && c < mem->n_chunk; ++c) {
        r = ggml_cuda_lendable_map(mem, c, false);
    }
    if (r == CUDA_SUCCESS) {
        const CUmemAccessDesc acc = ggml_cuda_lendable_access(mem->phys);
        r = ggml_cuda_mem_set_access(mem->va, mem->size, &acc, 1);
    }
    if (r != CUDA_SUCCESS) {
        const char * es = nullptr;
#if defined(GGML_USE_HIP)
        es = hipGetErrorString(r);
#else
        cuGetErrorString(r, &es);
#endif // defined(GGML_USE_HIP)
        GGML_LOG_ERROR("%s: %.2f MiB in chunks of %zu KiB on device %d: %s\n", __func__, size/1048576.0, chunk/1024, device, es ? es : "?");
        ggml_cuda_lendable_mem_free(mem);
        (void) cudaGetLastError();
        return nullptr;
    }
    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(device, (void *) mem->va);
    ctx->lendable = mem;
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
#else
    GGML_UNUSED_VARS(buft, size, chunk_hint);
    return nullptr;
#endif // GGML_CUDA_LENDABLE_AVAILABLE
}

static ggml_cuda_lendable_mem * ggml_cuda_lendable_of(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr || !ggml_backend_buffer_is_cuda(buffer)) {
        return nullptr;
    }
    return ((ggml_backend_cuda_buffer_context *) buffer->context)->lendable;
}

// the chunk size of a lendable buffer, 0 for any other buffer
static size_t ggml_backend_cuda_lendable_chunk(ggml_backend_buffer_t buffer) {
    ggml_cuda_lendable_mem * mem = ggml_cuda_lendable_of(buffer);
    return mem != nullptr ? mem->chunk : 0;
}

// give the whole chunks inside [offset, offset + size) of the buffer back to the device (the device is synchronized first);
// returns the bytes unmapped by this call
static size_t ggml_backend_cuda_lendable_decommit(ggml_backend_buffer_t buffer, size_t offset, size_t size) {
#ifdef GGML_CUDA_LENDABLE_AVAILABLE
    ggml_cuda_lendable_mem * mem = ggml_cuda_lendable_of(buffer);
    if (mem == nullptr || size == 0) {
        return 0;
    }
    const size_t c0 = (offset + mem->chunk - 1)/mem->chunk;
    const size_t c1 = std::min(mem->n_chunk, (offset + size)/mem->chunk);
    if (c0 >= c1) {
        return 0;
    }
    ggml_cuda_set_device(mem->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    size_t freed = 0;
    for (size_t c = c0; c < c1; ) {
        if (!mem->mapped[c]) {
            c++;
            continue;
        }
        size_t e = c;
        while (e < c1 && mem->mapped[e]) {
            e++;
        }
        CU_CHECK(ggml_cuda_lendable_unmap(mem, c, e - c));
        for (size_t k = c; k < e; ++k) {
            mem->mapped[k] = 0;
        }
        freed += (e - c)*mem->chunk;
        c = e;
    }
    mem->n_unmapped += freed/mem->chunk;
    return freed;
#else
    GGML_UNUSED_VARS(buffer, offset, size);
    return 0;
#endif // GGML_CUDA_LENDABLE_AVAILABLE
}

// the owner tells how much of the buffer's unmapped memory a prompt borrows at the moment, 0 when the prompt gave it back
static void ggml_backend_cuda_prompt_lent(ggml_backend_buffer_t buffer, size_t bytes) {
    ggml_cuda_lendable_mem * mem = ggml_cuda_lendable_of(buffer);
    if (mem != nullptr) {
        ggml_cuda_prompt_lent[mem->phys] += (int64_t) bytes - mem->prompt_lent;
        mem->prompt_lent = (int64_t) bytes;
    }
}

// map every unmapped chunk that meets [offset, offset + size) again, filled with zeros; returns the bytes of the range still
// unmapped (0 = done; else the device is out of memory and the caller keeps the range lent)
static size_t ggml_backend_cuda_lendable_recommit(ggml_backend_buffer_t buffer, size_t offset, size_t size) {
#ifdef GGML_CUDA_LENDABLE_AVAILABLE
    ggml_cuda_lendable_mem * mem = ggml_cuda_lendable_of(buffer);
    if (mem == nullptr || size == 0) {
        return 0;
    }
    const size_t c0 = offset/mem->chunk;
    const size_t c1 = std::min(mem->n_chunk, (offset + size + mem->chunk - 1)/mem->chunk);
    ggml_cuda_set_device(mem->device);
#if defined(GGML_USE_HIP)
    ggml_hip_wait_freed(size);
#endif // defined(GGML_USE_HIP)
    size_t left = 0;
    bool any = false;
    for (size_t c = c0; c < c1; ++c) {
        if (mem->mapped[c]) {
            continue;
        }
        if (ggml_cuda_lendable_map(mem, c) != CUDA_SUCCESS) {
            (void) cudaGetLastError();
            left += mem->chunk;
            continue;
        }
        mem->n_unmapped--;
        any = true;
        CUDA_CHECK(cudaMemsetAsync((void *) ggml_cuda_lendable_at(mem, c), 0, mem->chunk, cudaStreamPerThread));
    }
    if (any) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    return left;
#else
    GGML_UNUSED_VARS(buffer, offset, size);
    return 0;
#endif // GGML_CUDA_LENDABLE_AVAILABLE
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = (tensor->op == GGML_OP_FLASH_ATTN_EXT || tensor->op == GGML_OP_FLASH_ATTN_EXT_BANDED)
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. F32 tensors are reduced as FP32 if they are small and as BF16 if they are large
// (bandwidth-bound), then converted back to FP32. F16 and BF16 tensors are reduced in their own type.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const ggml_type type = tensors[0]->type;

    ncclDataType_t nccl_type;
    switch (type) {
        case GGML_TYPE_F32:  nccl_type = ncclFloat;    break;
        case GGML_TYPE_F16:  nccl_type = ncclHalf;     break;
        case GGML_TYPE_BF16: nccl_type = ncclBfloat16; break;
        default:
            return false;
    }

    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    // the reductions below read and write F32, other types take the generic implementation of the meta backend
    if (tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(tensors[i]->type == type);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For F16/BF16 tensors and for small F32 tensors, simply reduce them in their own type.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    const bool small = (n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144);
    if (type != GGML_TYPE_F32 || small) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, nccl_type, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large F32 tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

// mirrors the dispatch of ggml_cuda_mul_mat, so a member never changes kernels
static bool ggml_cuda_mmvq_f32_multi_candidate(const ggml_backend_cuda_context * ctx, const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) || node->view_src != nullptr ||
            node->data == nullptr || ggml_get_src_scale(node, 0) != nullptr || ggml_cuda_op_mul_mat_use_fwht(node)) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    if (src0->op != GGML_OP_NONE || src0->view_src != nullptr || src0->buffer == nullptr || src1->data == nullptr ||
            !ggml_backend_buft_is_cuda(src0->buffer->buft) ||
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx->device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx->device].warp_size;
    return ggml_cuda_should_use_mmvq_f32(src0, src1, node, cc) && !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, node, cc) &&
        !ggml_cuda_should_use_mmvf(src0, src1->type, node->type, cc, warp_size, src1->ne[1], /*mul_mat_id =*/ false, src1->ne[2]*src1->ne[3]) &&
        !ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[1], /*mul_mat_id =*/ false);
}

static bool ggml_cuda_mmvq_f32_multi_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// The convert scratch of a norm is no src and no view of any node, so the checks of the nodes do not see it.
// True if node u writes a scratch that overlaps t, or reads one, see [TAG_CONVERT_SCRATCH].
static bool ggml_cuda_convert_scratch_overlap(const ggml_tensor * u, const ggml_tensor * t) {
    const auto overlap = [t](const ggml_tensor * producer) {
        const ggml_tensor * scratch = ggml_cuda_convert_scratch(producer);
        return scratch != nullptr && ggml_cuda_mmvq_f32_multi_overlap(scratch, t);
    };
    if (overlap(u)) {
        return true;
    }
    if (u->op != GGML_OP_MUL_MAT && u->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * src1 = u->src[1];
    return overlap(src1->view_src != nullptr ? src1->view_src : src1);
}

// later members run early, so no node in between may touch their output or src1; returns true if node i is done
static bool ggml_cuda_mmvq_f32_multi(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_MMVQ_F32_MULTI");
    static constexpr int lookahead = 64;
    if (disabled) {
        return false;
    }

    // members computed early in this pass; a new pass (lower or equal node index, other graph or context) starts empty
    struct pass_state {
        const ggml_backend_cuda_context * ctx    = nullptr;
        const ggml_cgraph *               cgraph = nullptr;
        int                               last_i = -1;
        std::vector<const ggml_tensor *>  done;
    };
    static thread_local pass_state st;
    if (st.ctx != ctx || st.cgraph != cgraph || i <= st.last_i) {
        st.ctx    = ctx;
        st.cgraph = cgraph;
        st.done.clear();
    }
    st.last_i = i;

    ggml_tensor * node = cgraph->nodes[i];
    if (!st.done.empty()) {
        const auto it = std::find(st.done.begin(), st.done.end(), node);
        if (it != st.done.end()) {
            st.done.erase(it);
            return true;
        }
    }
    if (node->op != GGML_OP_MUL_MAT || ctx->curr_stream_no != 0 || !ctx->stream_context().concurrent_events.empty() ||
            !ggml_cuda_mmvq_f32_multi_candidate(ctx, node) || ggml_cuda_mmvq_f32_multi_overlap(node, node->src[1])) {
        return false;
    }

    const ggml_tensor * act = node->src[1];
    ggml_tensor *       dst[MMVQ_F32_MULTI_MAX]  = { node };
    const ggml_tensor * src0[MMVQ_F32_MULTI_MAX] = { node->src[0] };
    int n = 1;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + lookahead && n < MMVQ_F32_MULTI_MAX; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_MUL_MAT && t->src[1] == act && t->src[0]->ne[0] == node->src[0]->ne[0] &&
                ggml_cuda_mmvq_f32_multi_candidate(ctx, t) && !ggml_cuda_mmvq_f32_multi_overlap(t, act)) {
            bool ok = true;
            for (int k = i + 1; k < j && ok; ++k) {
                const ggml_tensor * u = cgraph->nodes[k];
                ok = !ggml_cuda_mmvq_f32_multi_overlap(u, t) && !ggml_cuda_convert_scratch_overlap(u, t) &&
                    (ggml_cuda_is_view_or_noop(u) || !ggml_cuda_mmvq_f32_multi_overlap(u, t->src[0]));
                for (int s = 0; s < GGML_MAX_SRC && ok; ++s) {
                    ok = u->src[s] == nullptr || !ggml_cuda_mmvq_f32_multi_overlap(u->src[s], t);
                }
            }
            for (int m = 0; m < n && ok; ++m) {
                ok = !ggml_cuda_mmvq_f32_multi_overlap(dst[m], t);
            }
            if (ok) {
                dst[n]  = t;
                src0[n] = t->src[0];
                n++;
                continue;
            }
        }
        if (!ggml_cuda_is_view_or_noop(t) && ggml_cuda_mmvq_f32_multi_overlap(t, act)) {
            break;
        }
    }
    if (n < 2) {
        return false;
    }
    ggml_cuda_mul_mat_vec_q_f32_multi(*ctx, n, src0, act, dst);
    st.done.insert(st.done.end(), dst + 1, dst + n);
    return true;
}


static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_op_mul_mat(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT_BANDED:
            ggml_cuda_flash_attn_ext_banded(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_MOE_CACHE_LOOKUP:
            ggml_cuda_op_moe_cache_lookup(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            if (!ggml_cuda_op_internal(ctx, dst)) {
                return false;
            }
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_input_batch_free(cuda_ctx);
    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_keepalive_fill_wake(ggml_cuda_get_physical_device(cuda_ctx->device), false);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_internal_async_serve_copy(*cuda_ctx, data);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

// "ggml_backend_set_tensors_async" (see ggml_backend_sched): copies n small host buffers into tensors in one batch
static bool ggml_backend_cuda_set_tensors_async(ggml_backend_t backend, int n, ggml_tensor ** tensors, const void ** data, const size_t * sizes) {
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    return ggml_cuda_input_batch_set(*cuda_ctx, n, tensors, data, sizes);
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_internal_async_serve_copy(*cuda_ctx, data);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_keepalive_fill_wake(ggml_cuda_get_physical_device(cuda_ctx->device), false);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_internal_async_serve_copy(*cuda_ctx, data);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_internal_async_serve_copy(*cuda_ctx, data);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // the copy runs on the src stream, so it must wait for the work queued on the dst stream that still reads dst
        if (!cuda_ctx_dst->copy_event) {
            ggml_cuda_set_device(cuda_ctx_dst->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));

        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
            ggml_cuda_keepalive_fill_bridge(src_physical, cuda_ctx_src->stream(), dst_physical, cuda_ctx_dst->stream());
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_internal_async_serve(*cuda_ctx);

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    ggml_cuda_internal_mailbox_end(*cuda_ctx);

#if defined(GGML_USE_HIP)
    ggml_cuda_internal_async_idle(*cuda_ctx);
#endif

    GGML_UNUSED(backend);
}

// mirrors the dispatch of ggml_cuda_mul_mat, so a member never changes kernels
static bool ggml_cuda_mmvq_multi_candidate(const ggml_backend_cuda_context * ctx, const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) || node->type != GGML_TYPE_F32 ||
            node->view_src != nullptr || node->data == nullptr || !ggml_is_contiguous(node) || ggml_get_src_scale(node, 0) != nullptr) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    const int64_t       ne11 = src1->ne[1];
    const int           cc   = ggml_cuda_info().devices[ctx->device].cc;
    if (!ggml_cuda_mul_mat_vec_q_multi_supported(src0->type, ne11, cc) || src0->op != GGML_OP_NONE || src0->view_src != nullptr ||
            !ggml_is_matrix(src0) || !ggml_is_contiguous(src0) || src0->buffer == nullptr || !ggml_backend_buft_is_cuda(src0->buffer->buft) ||
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            src1->type != GGML_TYPE_F32 || src1->data == nullptr || !ggml_is_contiguous(src1) || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const int warp_size = ggml_cuda_info().devices[ctx->device].warp_size;
    return !ggml_cuda_op_mul_mat_use_fwht(node) &&
        !ggml_cuda_should_use_mmvf(src0, src1->type, node->type, cc, warp_size, ne11, /*mul_mat_id =*/ false) &&
        !ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false) &&
        !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, node, cc) &&
        (ggml_cuda_should_use_mmvq(src0->type, cc, ne11) || ggml_cuda_mmvq_wide_applies(src0, src1, node, cc)) &&
        (ne11 > 1 || ggml_cuda_mul_mat_vec_q_multi_ncols1_ok(src0->type, src0->ne[0], src0->ne[1], cc));
}

static bool ggml_cuda_mmvq_multi_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// later members run early, so no node in between may touch their output or write their weights or src1
static bool ggml_cuda_mmvq_multi(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_MMVQ_MULTI");
    static constexpr int lookahead = 64;

    std::vector<const ggml_tensor *> & done = ctx->mmvq_multi_done;
    ggml_tensor * node = cgraph->nodes[i];
    if (!done.empty()) {
        const auto it = std::find(done.begin(), done.end(), node);
        if (it != done.end()) {
            done.erase(it);
            return true;
        }
    }
    if (disabled || node->op != GGML_OP_MUL_MAT || ctx->curr_stream_no != 0 || !ctx->stream_context().concurrent_events.empty()) {
        return false;
    }

    const ggml_tensor * act = node->src[1];
    bool any = false;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + lookahead && !any; ++j) {
        any = cgraph->nodes[j]->op == GGML_OP_MUL_MAT && cgraph->nodes[j]->src[1] == act;
    }
    if (!any || !ggml_cuda_mmvq_multi_candidate(ctx, node)) {
        return false;
    }

    ggml_tensor *       dst[MMVQ_MULTI_MAX]  = { node };
    const ggml_tensor * src0[MMVQ_MULTI_MAX] = { node->src[0] };
    int n = 1;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + lookahead && n < MMVQ_MULTI_MAX; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_MUL_MAT && t->src[1] == act && t->src[0]->type == node->src[0]->type &&
                t->src[0]->ne[0] == node->src[0]->ne[0] && t->src[0]->nb[1] == node->src[0]->nb[1] &&
                std::find(done.begin(), done.end(), t) == done.end() && ggml_cuda_mmvq_multi_candidate(ctx, t)) {
            bool ok = true;
            if (ggml_hip_mmvq_multi_enabled() && ggml_cuda_mmvq_multi_overlap(act, t)) {
                ok = false;
            }
            for (int k = i + 1; k < j && ok; ++k) {
                const ggml_tensor * u = cgraph->nodes[k];
                ok = !ggml_cuda_mmvq_multi_overlap(u, t) && !ggml_cuda_convert_scratch_overlap(u, t) &&
                    (ggml_cuda_is_view_or_noop(u) || !ggml_cuda_mmvq_multi_overlap(u, t->src[0]));
                for (int s = 0; s < GGML_MAX_SRC && ok; ++s) {
                    ok = u->src[s] == nullptr || !ggml_cuda_mmvq_multi_overlap(u->src[s], t);
                }
            }
            for (int m = 0; m < n && ok; ++m) {
                ok = !ggml_cuda_mmvq_multi_overlap(dst[m], t);
            }
            if (ok) {
                dst[n]  = t;
                src0[n] = t->src[0];
                n++;
                continue;
            }
        }
        if (!ggml_cuda_is_view_or_noop(t) && ggml_cuda_mmvq_multi_overlap(t, act)) {
            break;
        }
    }
    if (n < 2) {
        return false;
    }
    if (act->ne[1] == 1) {
        // one launch only where every member alone takes the same unrolled few-row kernel: the rows of all members count
        int64_t nrows_total = 0;
        for (int m = 0; m < n; ++m) {
            nrows_total += src0[m]->ne[1];
        }
        const int cc = ggml_cuda_info().devices[ctx->device].cc;
        if (!ggml_cuda_mul_mat_vec_q_multi_ncols1_ok(src0[0]->type, src0[0]->ne[0], nrows_total, cc)) {
            return false;
        }
    }
    if (ggml_hip_mmvq_multi_enabled()) {
        static std::atomic<bool> logged{ false };
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_WARN("%s: GGML_HIP_MMVQ_MULTI engaged (n=%d, type=%s, K=%lld, ncols=%lld)\n",
                __func__, n, ggml_type_name(src0[0]->type), (long long) src0[0]->ne[0], (long long) act->ne[1]);
        }
    }
    ggml_cuda_mul_mat_vec_q_multi(*ctx, n, src0, act, dst);
    done.insert(done.end(), dst + 1, dst + n);
    return true;
}

static bool ggml_cuda_mmq_few_multi_candidate(const ggml_backend_cuda_context * ctx, const ggml_tensor * node, const ggml_tensor ** out_scale) {
    *out_scale = nullptr;
    if (node->op != GGML_OP_MUL_MAT || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) || node->type != GGML_TYPE_F32 ||
            node->view_src != nullptr || node->data == nullptr || !ggml_is_contiguous(node)) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    const int           cc   = ggml_cuda_info().devices[ctx->device].cc;
    if (!ggml_cuda_mul_mat_q_few_multi_supported(cc) || src0 == nullptr || src1 == nullptr ||
            src0->op != GGML_OP_NONE || src0->view_src != nullptr || !ggml_is_matrix(src0) ||
            src0->buffer == nullptr || !ggml_backend_buft_is_cuda(src0->buffer->buft) ||
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || src1->data == nullptr ||
            src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * w_scale = ggml_get_src_scale(node, 0);
    if (w_scale != nullptr) {
        if ((src0->type != GGML_TYPE_NVFP4 && src0->type != GGML_TYPE_F8_E4M3) ||
                w_scale->type != GGML_TYPE_F32 || ggml_nelements(w_scale) != 1 || w_scale->data == nullptr) {
            return false;
        }
        *out_scale = w_scale;
    }
    const int  warp_size    = ggml_cuda_info().devices[ctx->device].warp_size;
    const bool f32_pedantic = src0->type == GGML_TYPE_F32 && ggml_prec(node->op_params[0]) == GGML_PREC_F32_PEDANTIC;
    return !ggml_cuda_op_mul_mat_use_fwht(node) &&
        (f32_pedantic || src1->type != GGML_TYPE_F32 ||
            !ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[1], /*mul_mat_id =*/ false)) &&
        ggml_cuda_should_use_mmq_few(src0, src1, nullptr, node, cc);
}

static bool ggml_cuda_mmq_few_multi(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int i) {
    if (!ggml_cuda_mmq_few_multi_enabled()) {
        return false;
    }
    static constexpr int lookahead = 64;

    std::vector<const ggml_tensor *> & done = ctx->mmvq_multi_done;
    ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || ctx->curr_stream_no != 0 || !ctx->stream_context().concurrent_events.empty()) {
        return false;
    }

    const ggml_tensor * act = node->src[1];
    bool any = false;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + lookahead && !any; ++j) {
        any = cgraph->nodes[j]->op == GGML_OP_MUL_MAT && cgraph->nodes[j]->src[1] == act;
    }
    const ggml_tensor * scale0 = nullptr;
    if (!any || !ggml_cuda_mmq_few_multi_candidate(ctx, node, &scale0)) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    ggml_tensor *       dst[MMQ_FEW_MULTI_MAX]     = { node };
    const ggml_tensor * src0[MMQ_FEW_MULTI_MAX]    = { node->src[0] };
    const ggml_tensor * x_scale[MMQ_FEW_MULTI_MAX] = { scale0 };
    int n = 1;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + lookahead && n < MMQ_FEW_MULTI_MAX; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        const ggml_tensor * scale_t = nullptr;
        if (t->op == GGML_OP_MUL_MAT && t->src[1] == act &&
                std::find(done.begin(), done.end(), t) == done.end() &&
                !ggml_cuda_internal_async_reads(*ctx, t) &&
                ggml_cuda_mmq_few_multi_candidate(ctx, t, &scale_t) &&
                ggml_cuda_mmq_few_multi_same_config(src0[0], node, t->src[0], t, act->ne[1], cc)) {
            bool ok = !ggml_cuda_mmvq_multi_overlap(act, t);
            for (int k = i + 1; k < j && ok; ++k) {
                const ggml_tensor * u = cgraph->nodes[k];
                ok = !ggml_cuda_mmvq_multi_overlap(u, t) && !ggml_cuda_convert_scratch_overlap(u, t) &&
                    (ggml_cuda_is_view_or_noop(u) || !ggml_cuda_mmvq_multi_overlap(u, t->src[0])) &&
                    (scale_t == nullptr || ggml_cuda_is_view_or_noop(u) || !ggml_cuda_mmvq_multi_overlap(u, scale_t));
                for (int s = 0; s < GGML_MAX_SRC && ok; ++s) {
                    ok = u->src[s] == nullptr || !ggml_cuda_mmvq_multi_overlap(u->src[s], t);
                }
            }
            for (int m = 0; m < n && ok; ++m) {
                ok = !ggml_cuda_mmvq_multi_overlap(dst[m], t);
            }
            if (ok) {
                dst[n]     = t;
                src0[n]    = t->src[0];
                x_scale[n] = scale_t;
                n++;
                continue;
            }
        }
        if (!ggml_cuda_is_view_or_noop(t) && ggml_cuda_mmvq_multi_overlap(t, act)) {
            break;
        }
    }
    if (n < 2) {
        return false;
    }

    static std::atomic<bool> logged{ false };
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("%s: GGML_CUDA_MMQ_FEW_MULTI engaged (n=%d, type=%s, K=%lld, ncols=%lld)\n",
            __func__, n, ggml_type_name(src0[0]->type), (long long) src0[0]->ne[0], (long long) act->ne[1]);
    }

    ggml_cuda_mul_mat_q_few_multi(*ctx, n, src0, act, dst, x_scale);
    for (int m = 0; m < n; ++m) {
        ctx->src1_cache.invalidate_if_written(dst[m]);
    }
    ctx->src1_cache.produce = nullptr;
    ctx->src1_cache.fresh   = false;
    done.insert(done.end(), dst + 1, dst + n);
    return true;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

// split = first node's address; shapes = first and last node dims, since a captured graph hard-codes them.
// O(1) on purpose: walking every node would defeat the graph. a collision only re-captures.
static uint64_t ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    if (cgraph->n_nodes == 0) {
        return 0;
    }

    uint64_t key = (uint64_t) (uintptr_t) cgraph->nodes[0];

    auto mix = [&key](uint64_t v) {
        key = (key ^ v) * 0x100000001b3ull;
    };

    mix(cgraph->n_nodes);

    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        mix(cgraph->nodes[0]->ne[d]);
        mix(cgraph->nodes[cgraph->n_nodes - 1]->ne[d]);
    }

    return key;
}

// GGML_CUDA_GRAPH_STABLE=0: a graph whose properties changed runs eagerly, and is captured again on the next evaluation, as before
static bool ggml_cuda_graph_stable_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_STABLE");
        if (env != nullptr) {
            return atoi(env) != 0;
        }
#if defined(GGML_USE_HIP)
        // off by default on ROCm: R9700 (gfx1201) prompt processing was 2% slower with it and decode did not gain;
        // GGML_CUDA_GRAPH_STABLE=1 turns it on
        return false;
#else
        return true;
#endif
    }();
    return enabled;
}

// captures kept per graph beside the current one (GGML_CUDA_GRAPH_STABLE_VARIANTS, default 4)
static size_t ggml_cuda_graph_stable_max_variants() {
    static const size_t n = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_STABLE_VARIANTS");
        return env != nullptr ? (size_t) std::max(0, atoi(env)) : (size_t) 4;
    }();
    return n;
}

static uint64_t ggml_cuda_graph_stable_hash(const std::vector<ggml_cuda_graph::node_properties> & props) {
    // fingerprint of the fields that change between evaluations (addresses and shapes); it only decides whether to keep or
    // capture, a replay always compares the properties byte for byte
    uint64_t h = 0xcbf29ce484222325ull ^ props.size();
    auto mix = [&h](uint64_t w) { h = (h ^ w) * 0x100000001b3ull; h ^= h >> 29; };
    for (const ggml_cuda_graph::node_properties & np : props) {
        mix((uint64_t) (uintptr_t) np.node.data);
        mix((uint64_t) np.node.ne[0] ^ ((uint64_t) np.node.ne[1] << 21) ^ ((uint64_t) np.node.ne[2] << 42) ^ ((uint64_t) np.node.ne[3] << 52));
        mix((uint64_t) (uintptr_t) np.node_src_data_ptrs[0] ^ ((uint64_t) (uintptr_t) np.node_src_data_ptrs[1] << 1));
    }
    return h;
}

// number of times the properties with this fingerprint became current, counting this one (bounded history, least recent dropped)
static int ggml_cuda_graph_stable_seen(ggml_cuda_graph::stable_state & st, uint64_t h, bool add) {
    for (size_t k = 0; k < st.seen.size(); ++k) {
        if (st.seen[k].first == h) {
            std::pair<uint64_t, int> e = st.seen[k];
            e.second += add ? 1 : 0;
            st.seen.erase(st.seen.begin() + k);
            st.seen.push_back(e);
            return e.second;
        }
    }
    if (!add) {
        return 0;
    }
    st.seen.emplace_back(h, 1);
    if (st.seen.size() > 32) {
        st.seen.erase(st.seen.begin());
    }
    return 1;
}

// free device memory needed to keep an executable (GGML_CUDA_GRAPH_STABLE_MIN_FREE_MB, default the larger of 1024 MiB and 4% of the device)
static bool ggml_cuda_graph_stable_memory_ok() {
    size_t free_b = 0, total = 0;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaMemGetInfo(&free_b, &total) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    free_b -= std::min(free_b, (size_t) std::max<int64_t>(0, ggml_cuda_prompt_lent[device].load()));
    static const int64_t min_mb = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_STABLE_MIN_FREE_MB");
        return env != nullptr ? (int64_t) atoll(env) : (int64_t) -1;
    }();
    const size_t need = min_mb >= 0 ? (size_t) min_mb*1024*1024 : std::max<size_t>((size_t) 1024*1024*1024, total/25);
    return free_b >= need;
}

// called before node_props is overwritten by a change: keep the properties the current capture belongs to
static void ggml_cuda_graph_stable_stash(ggml_cuda_graph * graph) {
    ggml_cuda_graph::stable_state & st = graph->stable;
    // a capture is kept only for properties that were current at least twice: properties seen once (the first request at a KV
    // size) leave the executable in place as the update target of the next capture, as before
    st.stashed = ggml_cuda_graph_stable_enabled() && st.match && !graph->instances.empty() && ggml_cuda_graph_stable_max_variants() > 0 &&
                 st.cur_seen >= 2;
    if (st.stashed) {
        st.stash = graph->node_props;
    }
}

// after the property check: 0 = the warmup logic below decides, 1 = replay graph->instances (a kept capture of exactly these
// properties was swapped in), 2 = capture now. A change keeps the outgoing capture as a variant. A graph that ran unchanged at
// least twice since its last change is captured again at once, without the eager pass; one that changes on every evaluation
// warms up as before.
static int ggml_cuda_graph_stable_select(ggml_cuda_graph * graph, bool properties_changed) {
    if (!ggml_cuda_graph_stable_enabled()) {
        return 0;
    }
    ggml_cuda_graph::stable_state & st = graph->stable;
    if (!properties_changed) {
        // the warmup logic captures or replays: either way the instances hold these properties afterwards
        st.n_stable++;
        st.match = true;
        return 0;
    }

    const bool was_stable = st.n_stable >= 2;
    st.n_stable = 0;
    st.match    = false;

    const uint64_t h = ggml_cuda_graph_stable_hash(graph->node_props);
    st.cur_seen = ggml_cuda_graph_stable_seen(st, h, true);

    if (st.stashed && !ggml_cuda_graph_stable_memory_ok()) {
        // a kept executable holds device memory: close to the limit (a --fit placement) none is kept, as before
        st.stashed = false;
        st.stash.clear();
        for (ggml_cuda_graph::stable_variant & v : st.variants) {
            for (ggml_cuda_graph_instance & inst : v.instances) {
                CUDA_CHECK(cudaGraphExecDestroy(inst.handle));
            }
        }
        st.variants.clear();
    }
    if (st.stashed) {
        ggml_cuda_graph::stable_variant v;
        v.instances  = std::move(graph->instances);
        v.node_props = std::move(st.stash);
        graph->instances.clear();
        st.stash.clear();
        st.variants.push_back(std::move(v));
        st.stashed = false;
    }

    int res = 0;
    const size_t n_props = graph->node_props.size();
    for (size_t k = 0; k < st.variants.size(); ++k) {
        ggml_cuda_graph::stable_variant & v = st.variants[k];
        if (v.node_props.size() == n_props &&
            memcmp(v.node_props.data(), graph->node_props.data(), n_props*sizeof(ggml_cuda_graph::node_properties)) == 0) {
            for (ggml_cuda_graph_instance & inst : graph->instances) {
                CUDA_CHECK(cudaGraphExecDestroy(inst.handle));
            }
            graph->instances = std::move(v.instances);
            st.variants.erase(st.variants.begin() + k);
            res = 1;
            break;
        }
    }

    // the least recently used variants go; the oldest one left over becomes the target of the next capture's update
    while (st.variants.size() > ggml_cuda_graph_stable_max_variants()) {
        ggml_cuda_graph::stable_variant & v = st.variants.front();
        if (graph->instances.empty() && res == 0) {
            graph->instances = std::move(v.instances);
        } else {
            for (ggml_cuda_graph_instance & inst : v.instances) {
                CUDA_CHECK(cudaGraphExecDestroy(inst.handle));
            }
        }
        st.variants.erase(st.variants.begin());
    }

    if (res == 0 && was_stable) {
        res = 2;
    }
    if (res == 0 && ggml_cuda_graph_stable_max_variants() > 0) {
        // a graph that changes on every evaluation but returns to recent properties (a draft graph that reads its input from one of
        // two buffers in turn) is captured on the return, so it becomes a kept capture; one that never returns warms up as before
        auto it = std::find(st.recent.begin(), st.recent.end(), h);
        if (it != st.recent.end()) {
            st.recent.erase(it);
            res = 2;
        } else {
            st.recent.push_back(h);
            if (st.recent.size() > 4) {
                st.recent.erase(st.recent.begin());
            }
        }
    }
    if (res != 0) {
        graph->warmup_complete = true;
        st.match = true;
    }
    if (ggml_cuda_graph_debug_enabled()) {
        GGML_LOG_DEBUG("%s: properties changed: %s, %zu kept captures\n", __func__,
            res == 1 ? "replaying a kept capture" : res == 2 ? "capturing again" : "warming up", st.variants.size());
    }
    return res;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const uint64_t graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        ggml_cuda_graph_stable_stash(graph);
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    // with kept captures a graph whose properties match is replayed after other graphs ran with the same key, so the properties
    // must hold everything the captured kernels depend on: also the src types
    const bool stable = ggml_cuda_graph_stable_enabled();
    // The graph key is the shape, so without kept captures too a capture can be replayed after other graphs with the same key
    // ran in between, and F16 and BF16 weights at the same address have the same ne and nb: compare the src types for every
    // capture. GGML_CUDA_GRAPH_SRC_TYPE_CHECK=0 compares them only with kept captures.
    static const bool src_type_check = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_SRC_TYPE_CHECK");
        return env == nullptr || atoi(env) != 0;
    }();

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        // [TAG_CONVERT_SCRATCH] the scratch is not a src of any node, but the captured kernels use its data
        if (const ggml_tensor * scratch = ggml_cuda_convert_scratch(cgraph->nodes[i])) {
            prop.extra_data = scratch->data;
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
                if (stable) {
                    prop.node_src_type[j] = cgraph->nodes[i]->src[j]->type;
                }
                if (src_type_check) {
                    prop.node_src_type[j] = cgraph->nodes[i]->src[j]->type;
                }
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            if (!res) {
                ggml_cuda_graph_stable_stash(graph);
            }
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    // TODO: upper bound once fixed in the CUDA runtime
    if (ggml_cuda_info().runtime_version < 11080 || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

// GGML_CUDA_GRAPH_OOM_FALLBACK (default on, =0 aborts as before): every executable holds device memory, a decode graph of a MoE model
// about 20 MiB, and every graph shape has its own, so on a card that the model, the MoE cache and the compute buffers fill, a capture
// can find no memory. Before a capture that would not fit, and when one fails all the same (another process can take the memory in
// between), the executables that no evaluation used for a second are destroyed. If that is not enough, the graph runs without a capture.
static bool ggml_cuda_graph_oom_fallback() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_OOM_FALLBACK");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// how long an executable must be unused to be destroyed for another one, and how long a graph that did not fit runs without a new capture:
// GGML_CUDA_GRAPH_OOM_WAIT_MS (default 1000). A new reply finds only executables of the last one, all younger than a second, so on a full
// card its first second ran without captures: Qwen4 35B whole on an RTX 5090 wrote 228 instead of 375 tokens/s there with 100
static int64_t ggml_cuda_graph_oom_wait_us() {
    const char * env = getenv("GGML_CUDA_GRAPH_OOM_WAIT_MS"); // read only where a capture is due and memory is short
    return (int64_t) std::max(env != nullptr && *env != '\0' ? atoi(env) : 1000, 0)*1000;
}

// a new capture leaves GGML_CUDA_GRAPH_RESERVE_MIB (default 128) free for other programs as long as there are unused executables to
// recycle. The graphs in use can go further down, since a decode without captures is much slower: to GGML_CUDA_GRAPH_RESERVE_MIN and
// what the pools of temporary buffers do not hold yet of that reserve. A pool grows with the first large batch, it has no fallback, and
// it cannot get the memory of destroyed executables.
static constexpr size_t GGML_CUDA_GRAPH_RESERVE_MIN = (size_t) 16 << 20;

static size_t ggml_cuda_graph_reserve() {
    static const size_t reserve = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_RESERVE_MIB");
        return std::max((size_t) std::max(env != nullptr ? atoi(env) : 128, 0) << 20, GGML_CUDA_GRAPH_RESERVE_MIN);
    }();
    return reserve;
}

// memory of the device that no program uses, as the driver counts it, 0 = unknown.
// tests: GGML_CUDA_GRAPH_OOM_TEST_DRIVER_FREE=N, always N MiB
static size_t ggml_cuda_driver_free(int device) {
    const char * env = getenv("GGML_CUDA_GRAPH_OOM_TEST_DRIVER_FREE");
    if (env != nullptr && *env != '\0') {
        return (size_t) std::max(atoi(env), 0) << 20;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    struct nvml_api {
        dl_handle_ptr library = ggml_cuda_nvml_library();
        decltype(&nvmlDeviceGetHandleByPciBusId_v2) get_device = nullptr;
        decltype(&nvmlDeviceGetMemoryInfo)          get_memory = nullptr;

        nvml_api() {
            const auto get = [&](const char * name) {
#if defined(_WIN32)
                return library ? GetProcAddress(library.get(), name) : nullptr;
#else
                return library ? dlsym(library.get(), name) : nullptr;
#endif
            };
            const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get("nvmlInit_v2"));
            if (init != nullptr && init() == NVML_SUCCESS) {
                get_device = reinterpret_cast<decltype(get_device)>(get("nvmlDeviceGetHandleByPciBusId_v2"));
                get_memory = reinterpret_cast<decltype(get_memory)>(get("nvmlDeviceGetMemoryInfo"));
            }
        }
    };
    static const nvml_api & api = *new nvml_api(); // kept until the process ends, no call into the driver at exit
    char          id[32] = {};
    nvmlDevice_t  dev    = nullptr;
    nvmlMemory_t  mem    = {};
    if (api.get_device != nullptr && api.get_memory != nullptr &&
            cudaDeviceGetPCIBusId(id, sizeof(id), ggml_cuda_get_physical_device(device)) == cudaSuccess &&
            api.get_device(id, &dev) == NVML_SUCCESS && api.get_memory(dev, &mem) == NVML_SUCCESS) {
        return mem.free;
    }
    (void) cudaGetLastError();
#endif
    GGML_UNUSED(device);
    return 0;
}

// GGML_CUDA_GRAPH_OOM_TRY (=1 on, =0 off, default on where Windows manages the memory of the card): cudaMemGetInfo reports less than the
// driver there: an RTX 5090 with 471 free MiB by the driver reported 0, and a decode without captures wrote at 0.64x. So a capture that
// does not fit by that number is tried when the driver still has GGML_CUDA_GRAPH_TRY_SPARE afterwards. Never below that: Windows
// would move memory of this or another program to RAM. If CUDA refuses the capture, the graph runs without one
static constexpr size_t GGML_CUDA_GRAPH_TRY_SPARE = (size_t) 256 << 20;

static bool ggml_cuda_graph_oom_try(int device, size_t size) {
    const char * env = getenv("GGML_CUDA_GRAPH_OOM_TRY"); // read only where a capture is due and memory is short
    bool enabled = env != nullptr && atoi(env) != 0;
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (env == nullptr || *env == '\0') {
        int tcc = 1; // the driver model that leaves the memory to CUDA alone
        if (cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, ggml_cuda_get_physical_device(device)) != cudaSuccess) {
            (void) cudaGetLastError();
        }
        enabled = tcc == 0;
    }
#endif
    return enabled && ggml_cuda_driver_free(device) >= size + GGML_CUDA_GRAPH_TRY_SPARE;
}

// tests: GGML_CUDA_GRAPH_OOM_TEST_FREE=N, the device always reports N MiB free, as CUDA does when only destroyed executables free memory
static bool ggml_cuda_graph_oom_test_free(size_t & free_b) {
    const char * env = getenv("GGML_CUDA_GRAPH_OOM_TEST_FREE");
    if (env == nullptr || *env == '\0') {
        return false;
    }
    free_b = (size_t) std::max(atoi(env), 0) << 20;
    return true;
}

// the memory of destroyed executables takes a graph of n_nodes nodes: up to 1/8 more nodes than they had, a try that fails costs one capture
static bool ggml_cuda_graph_reuse_fits(const ggml_backend_cuda_context * cuda_ctx, size_t n_nodes) {
    return cuda_ctx->graph_nodes_freed + cuda_ctx->graph_nodes_freed/8 >= n_nodes;
}

// destroys unused executables of the backend other than those of `keep`, the least recently used first, until `need` bytes are free or
// executables of `n_nodes` nodes are destroyed; returns the number of graphs, free_b: the free device memory afterwards
static int ggml_cuda_graph_drop_unused(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_graph * keep, size_t need, size_t n_nodes, size_t & free_b) {
    const int64_t now = ggml_time_us();
    size_t total = 0;
    for (int n = 0; ; ++n) {
        if (cudaMemGetInfo(&free_b, &total) != cudaSuccess) {
            (void) cudaGetLastError();
            free_b = SIZE_MAX; // unknown
        }
        ggml_cuda_graph_oom_test_free(free_b);
        if (free_b >= need || ggml_cuda_graph_reuse_fits(cuda_ctx, n_nodes)) {
            return n;
        }
        auto best = cuda_ctx->cuda_graphs.end();
        for (auto it = cuda_ctx->cuda_graphs.begin(); it != cuda_ctx->cuda_graphs.end(); ++it) {
            const ggml_cuda_graph * graph = it->second.get();
            if (graph != keep && (!graph->instances.empty() || !graph->stable.variants.empty()) && now - graph->last_used_time >= ggml_cuda_graph_oom_wait_us() &&
                    (best == cuda_ctx->cuda_graphs.end() || graph->last_used_time < best->second->last_used_time)) {
                best = it;
            }
        }
        if (best == cuda_ctx->cuda_graphs.end()) {
            return n;
        }
        cuda_ctx->graph_nodes_freed += best->second->n_captured_nodes();
        cuda_ctx->cuda_graphs.erase(best);
    }
}

static void ggml_cuda_graph_oom_log(const ggml_backend_cuda_context * cuda_ctx, size_t free_b, int n_dropped, bool captured, bool tried = false) {
    static std::atomic<bool> logged[3] = { { false }, { false }, { false } };
    size_t test_free = 0;
    if (!logged[tried ? 2 : captured].exchange(true) || ggml_cuda_graph_oom_test_free(test_free)) {
        GGML_LOG_WARN("%s: device %d has %zu MiB free, too little for another CUDA graph: %d unused graphs destroyed, %s (GGML_CUDA_GRAPH_OOM_FALLBACK=0 off)\n",
            __func__, cuda_ctx->device, free_b >> 20, n_dropped, tried ? "tried all the same" : captured ? "captured after that" : "this one runs without a capture");
    }
}

// before a new capture of n_nodes nodes: false if the device has no memory for it
static bool ggml_cuda_graph_capture_fits(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, int n_nodes) {
    if (!ggml_cuda_graph_oom_fallback()) {
        return true;
    }
    if (ggml_cuda_prompt_lent[ggml_cuda_get_physical_device(cuda_ctx->device)].load() > 0) {
        return false; // what looks free is lent: the graph runs without a capture until the prompt has given it back
    }
    if (graph->oom_time != 0 && ggml_time_us() - graph->oom_time < ggml_cuda_graph_oom_wait_us()) {
        return false;
    }
    // measured on an RTX 4090: 2 to 8 KiB per node, in steps of 2 or 4 MiB
    const size_t size   = (size_t) n_nodes*4096;
    const size_t held   = std::max<int64_t>(0, ggml_cuda_pool_held[ggml_cuda_get_physical_device(cuda_ctx->device)].load());
    const size_t low    = GGML_CUDA_GRAPH_RESERVE_MIN + ggml_cuda_graph_reserve() - std::min(ggml_cuda_graph_reserve(), held);
    size_t       free_b = 0;
    const int    n      = ggml_cuda_graph_drop_unused(cuda_ctx, graph, size + std::max(low, ggml_cuda_graph_reserve()), n_nodes, free_b);
    // the memory of destroyed executables is not reported as free, but the next ones get it; if another backend took it,
    // the capture fails and the graph runs without it
    const bool   fits   = free_b >= size + low || ggml_cuda_graph_reuse_fits(cuda_ctx, n_nodes);
    const bool   tried  = !fits && ggml_cuda_graph_oom_try(cuda_ctx->device, 2*size); // up to 8 KiB per node
    if (fits) {
        cuda_ctx->graph_nodes_freed -= std::min(cuda_ctx->graph_nodes_freed, (size_t) n_nodes);
    }
    if (n > 0 || !fits) {
        ggml_cuda_graph_oom_log(cuda_ctx, free_b, n, fits, tried);
    }
    graph->oom_time = fits || tried ? 0 : ggml_time_us();
    return fits || tried;
}

// destroys the executables of a graph, the next evaluation starts from the warmup again
static void ggml_cuda_graph_drop(ggml_cuda_graph * graph) {
    for (ggml_cuda_graph_instance & inst : graph->instances) {
        if (inst.handle != nullptr) {
            CUDA_CHECK(cudaGraphExecDestroy(inst.handle));
        }
    }
    graph->instances.clear();
    graph->warmup_complete = false;
    graph->stable.match    = false;
}

// false if the device has no memory for the executable
static bool ggml_cuda_graph_instantiate(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_graph * graph, cudaGraphExec_t * handle, cudaGraph_t cuda_graph) {
    // tests: GGML_CUDA_GRAPH_OOM_TEST=N lets every N-th executable fail as if the memory was full, also after the retry
    static std::atomic<int64_t> n_calls{0};
    const char *  env  = getenv("GGML_CUDA_GRAPH_OOM_TEST");
    const int     n    = env != nullptr ? atoi(env) : 0;
    const bool    fail = n > 0 && ++n_calls % n == 0;

    cudaError_t err = fail ? cudaErrorMemoryAllocation : cudaGraphInstantiate(handle, cuda_graph, nullptr, nullptr, 0);
    if (err != cudaErrorMemoryAllocation || !ggml_cuda_graph_oom_fallback()) {
        CUDA_CHECK(err);
        return true;
    }
    (void) cudaGetLastError();

    // no estimate here: everything unused goes
    size_t    free_b    = 0;
    const int n_dropped = ggml_cuda_graph_drop_unused(cuda_ctx, graph, SIZE_MAX, SIZE_MAX, free_b);
    if (n_dropped > 0 && !fail) {
        err = cudaGraphInstantiate(handle, cuda_graph, nullptr, nullptr, 0);
        if (err != cudaErrorMemoryAllocation) {
            CUDA_CHECK(err);
        } else {
            (void) cudaGetLastError();
        }
    }
    const bool ok = err == cudaSuccess;
    ggml_cuda_graph_oom_log(cuda_ctx, free_b, n_dropped, ok);
    if (!ok) {
        cuda_ctx->graph_nodes_freed = 0; // nothing left to reuse
        *handle = nullptr;
    }
    return ok;
}

static bool ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_graph * graph, ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph) {
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle   = nullptr;
        instance.clusters = std::move(clusters);
        return ggml_cuda_graph_instantiate(cuda_ctx, graph, &instance.handle, cuda_graph);
    }
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        return ggml_cuda_graph_instantiate(cuda_ctx, graph, &instance.handle, cuda_graph);
    }
    GGML_ASSERT(stat == cudaSuccess);
    return true;
}

// The device lookup and its side stream are supplied by the MoE cache pins.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __has_include("ggml-cuda/moe-cache.cuh") && __has_include("ggml-cuda/internal-ops.cuh")
#define GGML_CUDA_HAS_MOE_DOWN
#include "moe-down.cuh"
#endif

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

static bool ggml_cuda_graph_chunk_join() {
    static const bool join = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_JOIN");
        return env == nullptr || atoi(env) != 0;
    }();
    return join;
}

// end the capture of chunk `idx`, update or create its executable and launch it; false if there is no memory for it, nothing of the
// chunk has run then
static bool ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    bool ok = true;
    if (idx < graph->instances.size()) {
        ok = ggml_cuda_graph_update_executable(cuda_ctx, graph, graph->instances[idx], cuda_graph);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        ok = ggml_cuda_graph_instantiate(cuda_ctx, graph, &graph->instances[idx].handle, cuda_graph);
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));
    if (!ok) {
        return false;
    }

    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));

    // the next chunk is instantiated after the host calls of this one: the runtime does not instantiate a graph while a host function waits
    ggml_cuda_internal_async_serve(*cuda_ctx);
    return true;
}
#endif // USE_CUDA_GRAPH

static void ggml_cuda_graph_evaluate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, bool use_cuda_graph, bool cuda_graph_update_required, uint64_t graph_key);

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, uint64_t graph_key) {
    ggml_cuda_graph_evaluate(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
}

// use_cuda_graph and cuda_graph_update_required change to false on the way when the device has no memory for a capture
static void ggml_cuda_graph_evaluate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, bool use_cuda_graph, bool cuda_graph_update_required, uint64_t graph_key) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
#ifdef GGML_CUDA_HAS_MOE_DOWN
    int down_join = -1;
#endif
    size_t            n_chunks   = 0;
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](int i_node) {
        concurrent_event = stream_ctx.fork_at(cgraph->nodes[i_node]);
        // an eval callback can end the evaluated view inside a region: fork only if the join is in this view
        ggml_tensor ** end = cgraph->nodes + cgraph->n_nodes;
        if (concurrent_event != nullptr && std::find(cgraph->nodes + i_node + 1, end, concurrent_event->join_node) == end) {
            concurrent_event = nullptr;
        }
        if (concurrent_event != nullptr) {
            const ggml_tensor * node = cgraph->nodes[i_node];
            is_concurrent_event_active = true;

            // of the regions kept apart from concurrent_events, only the mixer regions join at an attention node
            if (stream_ctx.concurrent_events.count(node) == 0 && concurrent_event->join_node->op == GGML_OP_FLASH_ATTN_EXT) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true)) {
                    GGML_LOG_INFO("%s: the attention projections run on a second stream beside the indexer (GGML_CUDA_DISABLE_MIXER_STREAM=1 off)\n", __func__);
                }
            }

            // logged where it runs: the plan is also made for graphs that are only measured, with the log off
            if (concurrent_event->miss_pass_tokens > 0) {
                cuda_ctx->n_miss_passes++;
                static std::atomic<uint32_t> logged{0};
                const uint32_t form = concurrent_event->late_node != nullptr ? 1 : 2;
                if ((logged.fetch_or(form) & form) == 0) {
                    GGML_LOG_INFO("%s: the pass of the copied experts runs beside the pass of the cached ones%s, %lld tokens (GGML_CUDA_MOE_MISS_STREAM=1)\n", __func__,
                        form == 1 ? " and the shared expert" : "", (long long) concurrent_event->miss_pass_tokens);
                }
            }

            if (concurrent_event->query_pad) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true)) {
                    GGML_LOG_INFO("%s: the attention projections run on the second stream past the block selection too (GGML_CUDA_MIXER_STREAM_PAD=1)\n", __func__);
                }
            }

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
            concurrent_event->late_done = concurrent_event->late_node == nullptr;
        }
    };

    // the late stream of a region waits for the main stream as it is now
    const auto late_fork = [&]() {
        CUDA_CHECK(cudaEventRecord(concurrent_event->late_event, cuda_ctx->stream(cuda_ctx->device, 0)));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(cuda_ctx->device, concurrent_event->late_stream), concurrent_event->late_event));
        concurrent_event->late_done = true;
    };

    // the scheduler's allocation dependency nodes are not part of a region, they launch nothing
    const auto set_concurrent_stream = [&](const ggml_tensor * node) {
        const auto it = concurrent_event->stream_mapping.find(node);
        if (it == concurrent_event->stream_mapping.end()) {
            GGML_ASSERT(ggml_cuda_is_view_or_noop(node));
            return;
        }
        cuda_ctx->curr_stream_no = it->second;
        // late_node, or if a fusion took it: the first node of the late stream (then behind all that the main stream got so far)
        if (!concurrent_event->late_done && (node == concurrent_event->late_node || it->second == concurrent_event->late_stream)) {
            late_fork();
        }
        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
    };

    while (!graph_evaluated_or_captured) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const bool pair_on = dspark_pair_enabled() && !ggml_cuda_fusion_disabled();
        dspark_pair pair;
#endif
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;
            cuda_ctx->mmvq_multi_done.clear();

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }
            cuda_ctx->li_gather.clear();

            static const bool src1_cache_disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_Q8_1_REUSE");
            ggml_cuda_src1_cache & src1_cache = cuda_ctx->src1_cache;
            src1_cache.release();
            cuda_ctx->q8_1_once.begin(ggml_cuda_q8_1_once_enabled() ? cgraph : nullptr);

            int i_first = 0;
#ifdef USE_CUDA_GRAPH
            // what the evaluation knew at the start of the current chunk. A chunk that found no memory for its executable has not run:
            // it is evaluated again from its first node, it and the rest of the graph without a capture. The chunks before it have run.
            struct {
                int                                                            i = 0, prev_i = 0;
                std::vector<const ggml_tensor *>                               mmvq_multi_done;
                decltype(cuda_ctx->li_gather)                                  li_gather;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                dspark_pair                                                    pair;
                ggml_cuda_qsa_plans                                            qsa;
#endif
            } chunk;
            const auto chunk_start = [&](int i) {
                chunk.i               = i;
                chunk.prev_i          = prev_i;
                chunk.mmvq_multi_done = cuda_ctx->mmvq_multi_done;
                chunk.li_gather       = cuda_ctx->li_gather;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                chunk.pair            = pair;
                if (use_cuda_graph && i > 0) {
                    ggml_cuda_qsa_checkpoint(chunk.qsa, false);
                }
#endif
            };
            const auto chunk_restart = [&]() {
                ggml_cuda_graph_drop(graph);
                cuda_ctx->graph_nodes_freed += chunk.i; // the chunks before it had executables
                graph->oom_time = ggml_time_us();
                src1_cache.release();
                i_first                   = chunk.i;
                prev_i                    = chunk.prev_i;
                cuda_ctx->mmvq_multi_done = chunk.mmvq_multi_done;
                cuda_ctx->li_gather       = chunk.li_gather;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                pair                      = chunk.pair;
                ggml_cuda_qsa_checkpoint(chunk.qsa, true);
#endif
#ifdef GGML_CUDA_HAS_MOE_DOWN
                down_join                 = -1;
#endif
                use_cuda_graph             = false;
                cuda_graph_update_required = false;
                std::lock_guard<std::mutex> lock(ggml_cuda_lock);
                if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                    ggml_cuda_lock_cv.notify_all();
                }
            };
            chunk_start(0);
        eval_nodes:
#endif // USE_CUDA_GRAPH
            for (int i = i_first; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH
#ifdef GGML_CUDA_HAS_MOE_DOWN
                // A fused gate/up/GLU can advance i directly to down.
                if (down_join >= 0 && i >= down_join) {
                    CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), cuda_ctx->internal_async->event, 0));
                    down_join = -1;
                }
#endif
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                // the side ops of the MoE cache (copies, book keeping) join at the cut: the book op of a lookup within the graph stays
                // open until the next lookup, so without the join a graph with such lookups is captured whole and the GPU waits for
                // the whole capture (GGML_CUDA_GRAPH_CHUNK_JOIN=0: no cut while a side op is open)
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active &&
                        (!ggml_cuda_internal_async_open(*cuda_ctx) || ggml_cuda_graph_chunk_join())) {
                    ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
                    if (!ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++)) {
                        chunk_restart();
                        goto eval_nodes;
                    }
                    chunk_start(i);
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    // a fusion that spans the join (the fused MoE tail reads the shared expert) joins at its first node
                    const bool join = node == concurrent_event->join_node ||
                        (!ggml_cuda_fusion_disabled() && ggml_cuda_fusion_spans_join(cuda_ctx, cgraph, i, concurrent_event->join_node));
                    if (join) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        set_concurrent_stream(node);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    try_launch_concurrent_event(i - 1);

                    if (is_concurrent_event_active) {
                        set_concurrent_stream(node);
                    }
                }

                prev_i = i;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if (pair_on && pair.run(*cuda_ctx, cgraph, i)) {
                    continue;
                }
#endif

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if (node->op == GGML_OP_GET_ROWS && (node->flags & GGML_TENSOR_FLAG_COMPUTE) && !ggml_cuda_fusion_disabled() &&
                    stream_ctx.concurrent_events.empty() && ggml_cuda_lightning_indexer_gather_skip(*cuda_ctx, cgraph, i)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                ggml_cuda_internal_async_join(*cuda_ctx, node);

                // Pool frees must be LIFO (VMM asserts), so release the cache only when no node allocation is live.
                if (is_concurrent_event_active) {
                    src1_cache.release();
                }
                src1_cache.enabled = !src1_cache_disabled && !is_concurrent_event_active && node->op == GGML_OP_MUL_MAT;
                src1_cache.produce = src1_cache_disabled || is_concurrent_event_active || stream_ctx.concurrent_events.count(node) ? nullptr :
                    ggml_cuda_q8_1_producer_reader(cuda_ctx, cgraph, i);

                cuda_ctx->region_active = is_concurrent_event_active;
                int nodes_to_skip = ggml_cuda_fusion_disabled() ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                src1_cache.enabled = false;
                for (int k = i; k <= i + nodes_to_skip && src1_cache.src1; ++k) {
                    if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                        src1_cache.invalidate_if_written(cgraph->nodes[k]);
                    }
                }

                // only the first node of a fused group can join
                for (int j = i + 1; j <= i + nodes_to_skip; ++j) {
                    GGML_ASSERT(!ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j]));
                }

                if (nodes_to_skip != 0) {
                    src1_cache.produce = nullptr;
                    src1_cache.fresh   = false;
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifdef GGML_CUDA_HAS_MOE_DOWN
                if (use_cuda_graph && node->op == GGML_OP_MOE_CACHE_LOOKUP) {
                    // Never look past a capture boundary, even in a concurrent region.
                    const int end = chunk_size > 0 ? std::min(chunk_end, cgraph->n_nodes) : cgraph->n_nodes;
                    const int join = ggml_cuda_moe_down_start(*cuda_ctx, cgraph->nodes + i, end - i,
                                                               is_concurrent_event_active ? concurrent_event : nullptr);
                    if (join >= 0) {
                        down_join = join > 0 ? i + join : -1;
                        continue;
                    }
                }
#endif
                if (ggml_cuda_mmvq_f32_multi(cuda_ctx, cgraph, i)) {
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG
                if (ggml_cuda_mmvq_multi(cuda_ctx, cgraph, i)) {
                    continue;
                }
                if (ggml_cuda_mmq_few_multi(cuda_ctx, cgraph, i)) {
                    continue;
                }

                src1_cache.enabled = !src1_cache_disabled && !is_concurrent_event_active && node->op == GGML_OP_MUL_MAT;
                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                src1_cache.enabled = false;
                src1_cache.invalidate_if_written(node);
                src1_cache.produce = nullptr;
                src1_cache.fresh   = false;
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(i);
               }
            }
            src1_cache.release();

            ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
#ifdef USE_CUDA_GRAPH
            if (use_cuda_graph && !ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++)) { // End CUDA graph capture
                chunk_restart();
                goto eval_nodes;
            }
#endif // USE_CUDA_GRAPH
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) {
            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(n_chunks);
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        ggml_cuda_internal_mailbox_begin(*cuda_ctx);
#if defined(GGML_USE_HIP)
        ggml_cuda_internal_async_serve(*cuda_ctx); // the host thread of the calls gets ready, it does not wait
#endif
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, uint64_t graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
#if defined(GGML_USE_HIP)
        // HIP graph replay over managed allocations (GGML_CUDA_ENABLE_UNIFIED_MEMORY=1) corrupts small-batch graphs on gfx1151:
        // the KV write (SET_ROWS) of a replayed 2..16-token graph goes wrong and llama-perplexity -ub 8 returns NaN, MTP verify
        // text degenerates; GGML_CUDA_DISABLE_GRAPHS=1 restores the exact non-managed result. Graphs stay off under managed
        // memory on HIP unless GGML_HIP_UMA_GRAPHS=1.
        static const bool hip_uma_graphs_off = ggml_cuda_unified_memory_enabled() && !ggml_cuda_env_flag("GGML_HIP_UMA_GRAPHS");
        if (!graph->disable_due_to_uma && hip_uma_graphs_off) {
            // logged on the first compute, so it is never swallowed by the silent --fit probe (which does not compute)
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) {
                GGML_LOG_WARN("%s: HIP graphs off: GGML_CUDA_ENABLE_UNIFIED_MEMORY is set (managed-memory graph replay is wrong "
                              "on small batches); GGML_HIP_UMA_GRAPHS=1 keeps them\n", __func__);
            }
            graph->disable_due_to_uma = true;
        }
#endif // defined(GGML_USE_HIP)
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph);

// GGML_CUDA_POOL_CROSS_FLUSH: a computing context holds its mutex, so other contexts do not flush its pool meanwhile
static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (!cuda_ctx->cross_flush_registered) {
        return ggml_backend_cuda_graph_compute_impl(backend, cgraph);
    }
    std::lock_guard<std::mutex> lock(cuda_ctx->cross_flush_mutex);
    ggml_backend_cuda_context * prev_self = ggml_cuda_cross_flush_self;
    ggml_cuda_cross_flush_self = cuda_ctx;
    const enum ggml_status status = ggml_backend_cuda_graph_compute_impl(backend, cgraph);
    ggml_cuda_cross_flush_self = prev_self;
    return status;
}

static enum ggml_status ggml_backend_cuda_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_keepalive_touch(ggml_cuda_get_physical_device(cuda_ctx->device));
    cuda_ctx->computes = true;
    cuda_ctx->n_graphs++;

    // the places of the experts change with every call, so such a graph is not captured
    const ggml_tensor * at_w = cuda_ctx->experts_at.w;
    int n_at = 0;
    for (int i = 0; at_w != nullptr && i < cgraph->n_nodes; ++i) {
        n_at += cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[i]->src[0] == at_w;
    }
    const int n_at_left = cuda_ctx->experts_at.n_left - n_at;

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    uint64_t graph_key = 0;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled() && n_at == 0) {
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);
            const size_t n_captured       = graph->n_captured_nodes();
            const int  stable             = ggml_cuda_graph_stable_select(graph, properties_changed);
            cuda_ctx->graph_nodes_freed  += n_captured - std::min(n_captured, graph->n_captured_nodes());

            if (stable != 0) {
                use_cuda_graph = true;
                cuda_graph_update_required = stable == 2 || graph->instances.empty();
            } else if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
            // an update keeps the memory of the executable it replaces
            if (use_cuda_graph && cuda_graph_update_required && graph->instances.empty() && !ggml_cuda_graph_capture_fits(cuda_ctx, graph, cgraph->n_nodes)) {
                use_cuda_graph             = false;
                cuda_graph_update_required = false;
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // it could not be undone, so a failure ends the process here
        ggml_cuda_pool_failure_recoverable = false;
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    // a prompt graph pauses the keep-alive (GGML_CUDA_KEEPALIVE_PROMPT_PAUSE=1), host-side only
    ggml_cuda_keepalive_graph(ggml_cuda_get_physical_device(cuda_ctx->device), cgraph);

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    // a product on another path would have read w->data, where not every expert is
    GGML_ASSERT(cuda_ctx->experts_at.n_left == n_at_left);

    ggml_cuda_depth_mix_shadow_flush(cuda_ctx, cgraph);

    ggml_cuda_keepalive_fill_graph_done(ggml_cuda_get_physical_device(cuda_ctx->device), cuda_ctx->stream());

    // [TAG_CONVERT_SCRATCH]
    cuda_ctx->convert_scratch_clear();
    cuda_ctx->q8_1_once.begin(nullptr);

    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_cuda_graph_compute_recoverable(ggml_backend_t backend, ggml_cgraph * cgraph) {
    if (!ggml_ext_registered() || !ggml_cuda_pool_plan_enabled()) {
        return ggml_backend_cuda_graph_compute(backend, cgraph);
    }
    ggml_cuda_pool_failure_recoverable = true;
    try {
        const enum ggml_status status = ggml_backend_cuda_graph_compute(backend, cgraph);
        ggml_cuda_pool_failure_recoverable = false;
        return status;
    } catch (const ggml_cuda_pool_out_of_memory &) {
        ggml_cuda_pool_failure_recoverable = false;
    }
    // the operations before the failed one may still run, on any stream of a concurrent region
    auto * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    for (cudaStream_t stream : cuda_ctx->streams[cuda_ctx->device]) {
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    cuda_ctx->curr_stream_no = 0;
    cuda_ctx->convert_scratch_clear();
    return GGML_STATUS_ALLOC_FAILED;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// GGML_CUDA_MOE_MISS_STREAM=1 (default off): with a MoE cache that is looked up within the graph, the experts of a step run in two passes, first the cached
// ones, then the ones copied in this step, and their sum. The second pass needs the lookup and the copies, not the first pass, and in most layers nothing was
// copied, so that its kernels only write zeros. It gets a stream of its own beside the first pass and is joined at the sum. Same kernels, same values.
static bool ggml_cuda_moe_miss_stream_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_MOE_MISS_STREAM");
    return enabled;
}

struct ggml_cuda_moe_passes {
    int hit   = -1; // the first MUL_MAT_ID of the first pass
    int miss  = -1; // the second pass is the nodes [miss, merge)
    int merge = -1; // ADD(first pass, second pass)
};

// what may stand between the two products of a pass: a gated unit, or the capped squared ReLU of NemoChonk
static bool ggml_cuda_moe_pass_activation(const ggml_tensor * t) {
    return t->op == GGML_OP_GLU || t->op == GGML_OP_SCALE || t->op == GGML_OP_SQR ||
        (t->op == GGML_OP_UNARY && (ggml_get_unary_op(t) == GGML_UNARY_OP_TANH || ggml_get_unary_op(t) == GGML_UNARY_OP_RELU));
}

// the first pair of passes in the nodes [lo, hi) whose second pass reads nothing of the first one
static bool ggml_cuda_find_moe_passes(ggml_tensor * const * nodes, const int lo, const int hi, ggml_cuda_moe_passes & res) {
    const auto source = [](const ggml_tensor * t) { // the node that computes the values of t
        while (t != nullptr && ggml_cuda_is_view_or_noop(t) && t->op != GGML_OP_NONE) {
            t = t->src[0];
        }
        return t;
    };
    const auto cache_op = [](const ggml_tensor * t, const char * name) {
        const char * id = t->op == GGML_OP_CUSTOM ? ggml_internal_op_id(t) : nullptr;
        return id != nullptr && strcmp(id, name) == 0;
    };
    for (int j = lo; j < hi; ++j) {
        const ggml_tensor * sum = nodes[j];
        if (sum->op != GGML_OP_ADD || sum->src[0]->op != GGML_OP_MUL_MAT_ID || sum->src[1]->op != GGML_OP_MUL_MAT_ID || sum->src[0] == sum->src[1]) {
            continue;
        }
        std::unordered_map<const ggml_tensor *, int> idx;
        for (int k = lo; k < j; ++k) {
            idx[nodes[k]] = k;
        }
        const auto e1 = idx.find(sum->src[0]);
        const auto e2 = idx.find(sum->src[1]);
        if (e1 == idx.end() || e2 == idx.end() || e1->second > e2->second) {
            continue;
        }
        const int first = e1->second + 1;
        // the first pass: back from its last node to the first product of the experts
        int hit = e1->second;
        for (int k = hit; k >= lo; --k) {
            if (nodes[k]->op == GGML_OP_MUL_MAT_ID) {
                hit = k;
            } else if (!ggml_cuda_moe_pass_activation(nodes[k]) && !ggml_cuda_is_view_or_noop(nodes[k])) {
                break;
            }
        }
        // NemoChonk computes the input of the experts before the lookup is read, so it may stand anywhere before the first pass, where the streams part
        const bool input_before = std::any_of(nodes + first, nodes + j, [](const ggml_tensor * t) { return t->op == GGML_OP_SQR; });
        bool ok    = true;
        bool fills = false;
        for (int k = first; k < j && ok; ++k) {
            const ggml_tensor * n = nodes[k];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            ok = (n->op == GGML_OP_MUL_MAT_ID || ggml_cuda_moe_pass_activation(n)) && n->view_src == nullptr;
            for (int s = 0; s < GGML_MAX_SRC && ok; ++s) {
                const ggml_tensor * t = source(n->src[s]);
                const auto it = t != nullptr ? idx.find(t) : idx.end();
                if (it == idx.end() || it->second >= first) {
                    continue; // computed before the region, a weight, or within the pass
                }
                const bool fill = cache_op(t, "ggml_internal_cache_fill");
                fills = fills || fill;
                ok    = fill || cache_op(t, "ggml_internal_cache_assign") || (input_before && it->second < hit);
            }
        }
        if (!ok || !fills) {
            continue;
        }
        res = { hit, first, j };
        return true;
    }
    return false;
}

// nothing that the nodes [lo, passes.merge) read or write is reused before the second pass is done
static void ggml_cuda_moe_passes_add_alloc_deps(ggml_tensor ** nodes, const int lo, const ggml_cuda_moe_passes & passes, ggml_backend_graph_optimize_params * params) {
    int last = passes.merge - 1;
    while (ggml_cuda_is_view_or_noop(nodes[last])) {
        --last;
    }
    for (int k = lo; k <= last; ++k) {
        if (k != last) {
            params->add_alloc_dep(params->user_data, nodes[k], nodes[last]);
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (nodes[k]->src[s] != nullptr) {
                params->add_alloc_dep(params->user_data, nodes[k]->src[s], nodes[last]);
            }
        }
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Move the MoE shared expert (it reads only the FFN input x) before the routed experts and keep it allocated until they
// finish, so a CUDA graph can run it on a second stream beside them. Same kernels, same values.
static void ggml_cuda_shexp_stream_plan(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph,
                                        ggml_backend_graph_optimize_params * params, bool use_cuda_graph) {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_SHEXP_STREAM");
    if (disabled) {
        return;
    }
    static const bool late_fork = ggml_cuda_env_flag("GGML_CUDA_SHEXP_LATE_FORK");
    int n_late_fork = 0;
    // Only plan decode-sized graphs: neither the second stream nor the fused MoE tail takes more than MMVQ_MAX_BATCH_SIZE /
    // MMVF_MAX_BATCH_SIZE tokens. In a prompt ubatch the plan can still match the last layer, cropped to the output rows,
    // and its alloc deps then give the ubatch that returns logits a different node count than the reserved prompt graph,
    // so the scheduler re-reserves it and every later prompt ubatch (sync plus full re-plan each). The token count is the
    // largest MUL_MAT_ID batch, the routed experts the plan needs. GGML_CUDA_SHEXP_PLAN_ALL_BATCHES=1 plans every graph.
    static const bool all_batches = ggml_cuda_env_flag("GGML_CUDA_SHEXP_PLAN_ALL_BATCHES");
    if (!all_batches) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (n->op == GGML_OP_MUL_MAT_ID && n->src[2] != nullptr &&
                    n->src[2]->ne[1] > std::max(MMVQ_MAX_BATCH_SIZE, MMVF_MAX_BATCH_SIZE)) {
                return;
            }
        }
    }
    ggml_tensor ** nodes = cgraph->nodes;
    for (int id = 3; id + 1 < cgraph->n_nodes; ++id) {
        ggml_tensor * d = nodes[id];
        ggml_tensor * g = d->src[1];
        if (d->op != GGML_OP_MUL_MAT || g == nullptr || g->op != GGML_OP_GLU || nodes[id - 1] != g ||
                g->src[0] == nullptr || g->src[0]->op != GGML_OP_MUL_MAT) {
            continue;
        }
        ggml_tensor * a = g->src[0];
        ggml_tensor * b = g->src[1];
        ggml_tensor * x = a->src[1];
        int s = id - 2;
        if (b != nullptr) {
            if (b->op != GGML_OP_MUL_MAT || b->src[1] != x ||
                    !((nodes[id - 3] == a && nodes[id - 2] == b) || (nodes[id - 3] == b && nodes[id - 2] == a))) {
                continue;
            }
            s = id - 3;
        } else if (nodes[id - 2] != a) {
            continue;
        }
        int p = s - 1;
        while (p >= 0 && nodes[p] != x) {
            --p;
        }
        if (p < 0 || p + 1 == s || ggml_cuda_is_view_or_noop(x)) {
            continue;
        }
        const auto in_main = [&](const ggml_tensor * t) {
            for (int j = p + 1; j < s; ++j) {
                if (nodes[j] == t) {
                    return true;
                }
            }
            return false;
        };
        // routed part must not write x; neither the shared expert nor the join node may read it (no fusion across the join)
        bool routed = false;
        bool ok     = true;
        for (int j = p + 1; j < s && ok; ++j) {
            routed = routed || nodes[j]->op == GGML_OP_MUL_MAT_ID;
            ok     = nodes[j]->view_src != x || ggml_cuda_is_view_or_noop(nodes[j]);
        }
        for (int j = s; j <= id + 1 && ok; ++j) {
            for (int k = 0; k < GGML_MAX_SRC && ok; ++k) {
                ok = nodes[j]->src[k] == nullptr || !in_main(nodes[j]->src[k]);
            }
        }
        if (!routed || !ok) {
            continue;
        }

        // GGML_CUDA_SHEXP_LATE_FORK=1 (default off; LLAMA_MOE_CPU_MISS=1 sets it): with a CPU expert job in the routed part, the shared
        // expert goes after the last ggml_internal_host_call instead of after x, as Strata forks it after its doorbell: the
        // router, the lookup and the call then run alone, so that the host gets its job early, and the shared expert runs
        // beside the device's experts and the wait for the host (ggml_internal_host_add) instead of before the call
        int f = p;
        if (late_fork) {
            for (int j = p + 1; j < s; ++j) {
                const char * iid = nodes[j]->op == GGML_OP_CUSTOM ? ggml_internal_op_id(nodes[j]) : nullptr;
                if (iid != nullptr && strcmp(iid, "ggml_internal_host_call") == 0) {
                    f = j;
                }
            }
            if (f != p) {
                n_late_fork++;
                p = f; // the fork node below is the last host call, the lines after it are unchanged
            }
        }
        // GGML_CUDA_MOE_STEP_TAIL: the 1-row product of the shared expert's gate reads only x too. Where it runs in cuBLAS it goes with the shared expert,
        // so that the nodes after the experts are one kernel (the fused tail computes the gate itself where the product is the 1-row MMVF kernel)
        if (id + 3 < cgraph->n_nodes && ggml_cuda_moe_step_tail_enabled(cuda_ctx->device)) {
            const ggml_tensor * g   = nodes[id + 1];
            const ggml_tensor * sig = nodes[id + 2];
            const ggml_tensor * mul = nodes[id + 3];
            const int cc   = ggml_cuda_info().devices[cuda_ctx->device].cc;
            const int warp = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
            if (g->op == GGML_OP_MUL_MAT && g->src[1] == x && g->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && g->src[0]->type == GGML_TYPE_F32 &&
                    ggml_nrows(g->src[0]) == 1 && ggml_nrows(x) <= MMVF_MAX_BATCH_SIZE && sig->op == GGML_OP_UNARY && sig->src[0] == g &&
                    mul->op == GGML_OP_MUL && ((mul->src[0] == d && mul->src[1] == sig) || (mul->src[1] == d && mul->src[0] == sig)) &&
                    !ggml_cuda_should_use_mmvf(g->src[0], x->type, g->type, cc, warp, ggml_nrows(x), /*mul_mat_id =*/ false)) {
                ++id;
            }
        }
        const int n_shexp = id - s + 1; // with the product of the gate
        std::rotate(nodes + p + 1, nodes + s, nodes + id + 1);
        params->add_alloc_dep(params->user_data, x, nodes[id]);
        for (int j = p + 1; j <= p + n_shexp; ++j) {
            params->add_alloc_dep(params->user_data, nodes[j], nodes[id]);
        }

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        // the second stream is CUDA only: HIP / MUSA keep the node order and allocation change
        GGML_UNUSED(cuda_ctx);
        GGML_UNUSED(use_cuda_graph);
#else
        if (use_cuda_graph && ggml_nrows(x) <= MMVQ_MAX_BATCH_SIZE) {
            ggml_cuda_set_device(cuda_ctx->device);
            ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
            ggml_cuda_concurrent_event event;
            event.n_streams   = 1;
            event.fork_event  = stream_ctx.take_event();
            event.join_events = { stream_ctx.take_event() };
            event.join_node   = nodes[id + 1];
            // the second pass of the experts on a third stream: the sum of the passes is the join then, the shared expert is done long before
            ggml_cuda_moe_passes passes;
            const bool two_pass = ggml_cuda_moe_miss_stream_enabled() && ggml_cuda_find_moe_passes(nodes, p + 1 + n_shexp, id + 1, passes);
            if (two_pass) {
                ggml_cuda_moe_passes_add_alloc_deps(nodes, p + 1, passes, params);
                event.n_streams   = 2;
                event.join_events.push_back(stream_ctx.take_event());
                event.join_node   = nodes[passes.merge];
                event.late_node   = nodes[passes.hit];
                event.late_stream = 2;
                event.late_event  = stream_ctx.take_event();
                event.miss_pass_tokens = ggml_nrows(x);
            }
            for (int j = p + 1; j <= (two_pass ? passes.merge - 1 : id); ++j) {
                if (two_pass && ggml_cuda_is_view_or_noop(nodes[j])) {
                    continue; // they launch nothing, and a view of the lookup in the second pass is no value of another stream
                }
                event.stream_mapping[nodes[j]] = j <= p + n_shexp ? 1 : two_pass && j >= passes.miss ? 2 : 0;
            }
            stream_ctx.shexp_events.emplace(nodes[p], std::move(event));
        }
#endif
        ++id;
    }
    if (n_late_fork > 0) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            GGML_LOG_INFO("%s: GGML_CUDA_SHEXP_LATE_FORK: %d shared experts placed after their CPU expert job\n", __func__, n_late_fork);
        }
    }
}

// the same for layers without a shared expert on a second stream: the region starts after the last node before the first pass
static void ggml_cuda_moe_miss_stream_plan(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph,
                                           ggml_backend_graph_optimize_params * params, const bool use_cuda_graph) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(cuda_ctx, cgraph, params, use_cuda_graph);
#else
    if (!use_cuda_graph || !ggml_cuda_moe_miss_stream_enabled()) {
        return;
    }
    ggml_tensor ** nodes = cgraph->nodes;
    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    std::unordered_set<const ggml_tensor *> taken; // the sums that a shared expert region joins at
    for (const auto & [fork, event] : stream_ctx.shexp_events) {
        taken.insert(event.join_node);
    }
    ggml_cuda_moe_passes passes;
    for (int lo = 0; ggml_cuda_find_moe_passes(nodes, lo, cgraph->n_nodes, passes); lo = passes.merge + 1) {
        const ggml_tensor * sum = nodes[passes.merge];
        int fork = passes.hit - 1;
        while (fork >= lo && ggml_cuda_is_view_or_noop(nodes[fork])) {
            --fork;
        }
        if (taken.count(sum) != 0 || fork < lo || stream_ctx.shexp_events.count(nodes[fork]) != 0 || sum->ne[2] > MMVQ_MAX_BATCH_SIZE) {
            continue;
        }
        // not within a region of another plan
        bool inside = false;
        for (const auto & [node, event] : stream_ctx.shexp_events) {
            inside = inside || event.stream_mapping.count(nodes[passes.hit]) != 0;
        }
        if (inside) {
            continue;
        }
        ggml_cuda_moe_passes_add_alloc_deps(nodes, passes.hit, passes, params);
        ggml_cuda_set_device(cuda_ctx->device);
        ggml_cuda_concurrent_event event;
        event.n_streams   = 1;
        event.fork_event  = stream_ctx.take_event();
        event.join_events = { stream_ctx.take_event() };
        event.join_node   = sum;
        event.miss_pass_tokens = sum->ne[2];
        for (int k = passes.hit; k < passes.merge; ++k) {
            if (!ggml_cuda_is_view_or_noop(nodes[k])) {
                event.stream_mapping[nodes[k]] = k >= passes.miss ? 1 : 0;
            }
        }
        stream_ctx.shexp_events.emplace(nodes[fork], std::move(event));
    }
#endif
}

// the QSA row-list attention pads the queries to whole token groups (by 0 rows at decode) past the point where every visible
// block fits the top-k: walking through that pad keeps the projections on the second stream there too
// (GGML_CUDA_MIXER_STREAM_PAD=1; unset or 0: the walk stops at the pad and those regions stay on one stream, as before)
static bool ggml_cuda_mixer_stream_pad() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_MIXER_STREAM_PAD");
    return enabled;
}

// the projection that produces the attention query: q -> [view, norm, rope, ...] -> mul_mat
// With a quantized K/V cache the query is also multiplied by the cache's Hadamard matrix (llama_mul_mat_hadamard): that product is
// not the projection, the walk goes on through its input.
static ggml_tensor * ggml_cuda_mixer_q_proj(ggml_tensor * t, bool * via_pad) {
    *via_pad = false;
    for (int depth = 0; t != nullptr && depth < 16; ++depth) {
        switch (t->op) {
            case GGML_OP_MUL_MAT:
                if (ggml_get_op_params_i32(t, 1) != GGML_HINT_SRC0_IS_HADAMARD) {
                    return t;
                }
                t = t->src[1];
                break;
            case GGML_OP_PAD:
                if (!ggml_cuda_mixer_stream_pad()) {
                    return nullptr;
                }
                *via_pad = true;
                t = t->src[0];
                break;
            case GGML_OP_VIEW:
            case GGML_OP_RESHAPE:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_CONT:
            case GGML_OP_CPY:
            case GGML_OP_ROPE:
            case GGML_OP_RMS_NORM:
            case GGML_OP_NORM:
            case GGML_OP_MUL:
            case GGML_OP_ADD:
            case GGML_OP_SCALE:
                t = t->src[0];
                break;
            default:
                return nullptr;
        }
    }
    return nullptr;
}

// Qwen4 attention layers: the QSA indexer and the attention projections both read the block input x, and meet only at the
// attention. The projections (q, k, v, their norms and rope, the K/V cache stores) go to a second stream, the indexer stays
// on the main stream with its stream-0 fusions (pooled key gather, top-k mask plan); the attention joins them.
// Node order in the window becomes [x, projections..., indexer..., attention]: each stream keeps its own node order, so the
// fusions inside each branch match as before. Only with CUDA graphs, on one device, at most MMVQ_MAX_BATCH_SIZE rows.
static void ggml_cuda_mixer_stream_plan(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph,
                                        ggml_backend_graph_optimize_params * params, bool use_cuda_graph) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(cuda_ctx, cgraph, params, use_cuda_graph);
#else
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_MIXER_STREAM");
    // one device only: once a second device has planned a graph, no device plans regions any more
    static std::atomic<uint64_t> devices{0};
    const uint64_t seen = devices.fetch_or(uint64_t(1) << cuda_ctx->device, std::memory_order_relaxed) | (uint64_t(1) << cuda_ctx->device);
    if (disabled || !use_cuda_graph || (seen & (seen - 1)) != 0) {
        return;
    }
    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    ggml_tensor ** nodes   = cgraph->nodes;
    const int      n_nodes = cgraph->n_nodes;
    constexpr int  max_window = 512;

    std::unordered_map<const ggml_tensor *, int> node_idx;
    bool any_fa = false;
    for (int i = 0; i < n_nodes; ++i) {
        node_idx[nodes[i]] = i;
        any_fa = any_fa || nodes[i]->op == GGML_OP_FLASH_ATTN_EXT;
    }
    if (!any_fa) {
        return;
    }
    // the windows of the regions planned so far, and of the shared expert regions
    std::vector<std::pair<int, int>> taken;
    for (const auto & [fork, event] : stream_ctx.shexp_events) {
        const auto f = node_idx.find(fork);
        const auto j = node_idx.find(event.join_node);
        if (f != node_idx.end() && j != node_idx.end()) {
            taken.emplace_back(f->second, j->second);
        }
    }

    const auto key = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };

    int n_planned     = 0;
    int n_planned_pad = 0;
    for (int jf = 0; jf < n_nodes; ++jf) {
        ggml_tensor * fa = nodes[jf];
        if (fa->op != GGML_OP_FLASH_ATTN_EXT) {
            continue;
        }
        bool          q_pad = false;
        ggml_tensor * q_mm  = ggml_cuda_mixer_q_proj(fa->src[0], &q_pad);
        if (q_mm == nullptr) {
            continue;
        }
        ggml_tensor * x = q_mm->src[1];
        const auto ix_it = node_idx.find(x);
        if (ix_it == node_idx.end()) {
            continue;
        }
        const int ix  = ix_it->second;
        const int len = jf - ix - 1;
        if (len < 2 || len > max_window || ggml_cuda_is_view_or_noop(x) || ggml_nrows(x) > MMVQ_MAX_BATCH_SIZE ||
                stream_ctx.shexp_events.count(x) != 0) {
            continue;
        }
        bool clash = false;
        for (const auto & [a, b] : taken) {
            clash = clash || (a <= jf && ix <= b);
        }
        if (clash) {
            continue;
        }

        // buffers written in the window: two nodes that touch one of them stay on one stream
        std::unordered_map<const ggml_tensor *, int> written;
        for (int p = 0; p < len; ++p) {
            const ggml_tensor * n = nodes[ix + 1 + p];
            if (!ggml_cuda_is_view_or_noop(n)) {
                written.emplace(key(n), p);
            }
        }
        if (written.count(key(x)) != 0) {
            continue;
        }

        // connected parts of the window: a src in the window, or a written buffer in common
        std::vector<int> parent(len);
        for (int p = 0; p < len; ++p) {
            parent[p] = p;
        }
        const auto find = [&](int p) {
            while (parent[p] != p) {
                parent[p] = parent[parent[p]];
                p = parent[p];
            }
            return p;
        };
        const auto unite = [&](int a, int b) {
            a = find(a);
            b = find(b);
            if (a != b) {
                parent[std::max(a, b)] = std::min(a, b);
            }
        };
        std::unordered_map<const ggml_tensor *, int> buffer_pos;
        const auto touch = [&](int p, const ggml_tensor * t) {
            const ggml_tensor * r = key(t);
            if (written.count(r) == 0) {
                return;
            }
            const auto [it, inserted] = buffer_pos.emplace(r, p);
            if (!inserted) {
                unite(p, it->second);
            }
        };
        for (int p = 0; p < len; ++p) {
            const ggml_tensor * n = nodes[ix + 1 + p];
            touch(p, n);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = n->src[s];
                if (src == nullptr) {
                    continue;
                }
                const auto it = node_idx.find(src);
                if (it != node_idx.end() && it->second > ix && it->second < jf) {
                    unite(p, it->second - ix - 1);
                }
                touch(p, src);
            }
        }

        // the projections: the part of q and the parts that store to the K/V buffers the attention reads
        const auto q_it = node_idx.find(q_mm);
        if (q_it == node_idx.end() || q_it->second <= ix || q_it->second >= jf) {
            continue;
        }
        std::vector<char> side(len, 0);
        side[find(q_it->second - ix - 1)] = 1;
        for (int p = 0; p < len; ++p) {
            const ggml_tensor * n = nodes[ix + 1 + p];
            if (!ggml_cuda_is_view_or_noop(n) && (key(n) == key(fa->src[1]) || key(n) == key(fa->src[2]))) {
                side[find(p)] = 1;
            }
        }
        // the indexer: everything else, holding the indexer key projection of x; the mask must not come from the projections
        bool has_indexer = false;
        bool ok          = true;
        int  n_side      = 0;
        int  n_main      = 0;
        for (int p = 0; p < len; ++p) {
            const ggml_tensor * n = nodes[ix + 1 + p];
            const bool in_side = side[find(p)] != 0;
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            n_side += in_side;
            n_main += !in_side;
            if (!in_side && n->op == GGML_OP_MUL_MAT && n->src[1] == x && strncmp(n->name, "indexer_k_raw", 13) == 0) {
                has_indexer = true;
            }
            if (in_side && fa->src[3] != nullptr && (n == fa->src[3] || key(n) == key(fa->src[3]))) {
                ok = false;
            }
        }
        // a multi-matrix mat-vec on the main stream batches later products of x with the same weight type: none may be a projection
        for (int p = 0; p < len && ok; ++p) {
            const ggml_tensor * a = nodes[ix + 1 + p];
            if (side[find(p)] || a->op != GGML_OP_MUL_MAT || a->src[1] != x) {
                continue;
            }
            for (int q = 0; q < len && ok; ++q) {
                const ggml_tensor * b = nodes[ix + 1 + q];
                ok = !side[find(q)] || b->op != GGML_OP_MUL_MAT || b->src[1] != x || b->src[0]->type != a->src[0]->type;
            }
        }
        if (!ok || !has_indexer || n_side == 0 || n_main == 0) {
            continue;
        }

        // reorder: the indexer first (stream 0), then the projections (stream 1), each in its own order:
        // the short indexer kernels are launched before the large q projection takes the SMs
        std::vector<ggml_tensor *> window(nodes + ix + 1, nodes + jf);
        std::vector<char>          in_side(len);
        for (int p = 0; p < len; ++p) {
            in_side[p] = side[find(p)];
        }
        int o = ix + 1;
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < len; ++p) {
                if (in_side[p] == (pass == 1)) {
                    nodes[o]           = window[p];
                    node_idx[window[p]] = o;
                    ++o;
                }
            }
        }

        // neither stream may reuse what the other one reads or writes before the join
        ggml_tensor * last = nodes[jf - 1];
        params->add_alloc_dep(params->user_data, x, last);
        for (int p = 0; p < len; ++p) {
            params->add_alloc_dep(params->user_data, window[p], last);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (window[p]->src[s] != nullptr) {
                    params->add_alloc_dep(params->user_data, window[p]->src[s], last);
                }
            }
        }

        ggml_cuda_set_device(cuda_ctx->device);
        ggml_cuda_concurrent_event event;
        event.n_streams   = 1;
        event.fork_event  = stream_ctx.take_event();
        event.join_events = { stream_ctx.take_event() };
        event.join_node   = fa;
        event.query_pad   = q_pad;
        for (int p = 0; p < len; ++p) {
            if (!ggml_cuda_is_view_or_noop(window[p])) {
                event.stream_mapping[window[p]] = in_side[p] ? 1 : 0;
            }
        }
        stream_ctx.shexp_events.emplace(x, std::move(event));
        taken.emplace_back(ix, jf);
        ++n_planned;
        n_planned_pad += q_pad;
    }

    if (n_planned > 0) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            GGML_LOG_INFO("%s: %d attention regions split from their indexer in a graph of %d nodes\n", __func__, n_planned, n_nodes);
        }
        if (n_planned_pad > 0) {
            static std::atomic<bool> logged_pad{false};
            if (!logged_pad.exchange(true)) {
                GGML_LOG_INFO("%s: %d attention regions split through the QSA row-list query pad in a graph of %d nodes "
                              "(GGML_CUDA_MIXER_STREAM_PAD=0: off)\n", __func__, n_planned_pad, n_nodes);
            }
        }
    }
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

// GGML_CUDA_GRAPH_OPT=1 turns on the concurrent stream interleave of graph_optimize
static bool ggml_cuda_graph_opt_enabled() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_GRAPH_OPT", 0) == 1;
    return enabled;
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    // Gemma 4 one-token attention tail: bring the nodes it takes together (gemma4-fuse.cu)
    ggml_cuda_gemma4_fuse_reorder(cuda_ctx, cgraph);

    ggml_cuda_internal_async_reorder(cgraph);

    if (!ggml_cuda_fusion_disabled()) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);
        ggml_cuda_hc_mix_add_alloc_deps(cuda_ctx, cgraph, params);

        // the concurrent-stream reordering can move the matmuls past the end of the scratch lifetime
        if (!ggml_cuda_graph_opt_enabled()) {
            ggml_cuda_convert_add_scratch(cgraph, params);
        }
    }

#ifdef USE_CUDA_GRAPH
    const uint64_t graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    ggml_cuda_shexp_stream_plan(cuda_ctx, cgraph, params, use_cuda_graph);
    ggml_cuda_moe_miss_stream_plan(cuda_ctx, cgraph, params, use_cuda_graph);

    // the opt-in pass below plans its own attention regions
    if (!ggml_cuda_graph_opt_enabled()) {
        ggml_cuda_mixer_stream_plan(cuda_ctx, cgraph, params, use_cuda_graph);
    }

    if (!ggml_cuda_fusion_disabled()) {
        // the fused MoE tail matches the node order the plan leaves behind
        ggml_cuda_moe_tail_add_alloc_deps(cuda_ctx, cgraph, params);
    }

    if (!ggml_cuda_graph_opt_enabled()) {
        return;
    }

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

// graph_optimize with the MMVQ group reorder, which GGML_CUDA_DISABLE_FUSION=1 turns off
static void ggml_backend_cuda_graph_optimize_mmvq_groups(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    // without the interleave the reorder runs first, so the deps pass and the convert scratch lifetimes see the final order
    if (!ggml_cuda_fusion_disabled() && !ggml_cuda_graph_opt_enabled()) {
        ggml_cuda_fusion_reorder_mul_mat_vec_q(cuda_ctx, cgraph);
    }
    ggml_backend_cuda_graph_optimize(backend, cgraph, params);
    // with GGML_CUDA_GRAPH_OPT=1 (no convert scratch) the reorder runs after the interleave, and only if it added no concurrent events
    if (!ggml_cuda_fusion_disabled() && ggml_cuda_graph_opt_enabled() && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_fusion_reorder_mul_mat_vec_q(cuda_ctx, cgraph)) {
        // the reorder can make other fusions adjacent, add their alloc deps for the new order (deps may repeat a tensor)
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute_recoverable,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize_mmvq_groups,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || defined(GGML_USE_HGGC)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || defined(GGML_USE_HGGC)
}

// maps host memory into the device address space so kernels read it directly (zero-copy), returns the device pointer or nullptr
// mappings are reference counted: if *registered is set, call ggml_backend_cuda_host_unmap(buffer) when done
// pageable memory is never read through HMM/ATS, it is an order of magnitude slower
// the device pointer is taken per device: HIP maps registered memory into the address space of the current device
struct ggml_cuda_host_mapping {
    size_t size;
    void * dev_ptr[GGML_CUDA_MAX_DEVICES];
    int    refs;
};

static std::mutex & ggml_cuda_host_mappings_mutex() {
    static std::mutex m;
    return m;
}

static std::unordered_map<void *, ggml_cuda_host_mapping> & ggml_cuda_host_mappings() {
    static std::unordered_map<void *, ggml_cuda_host_mapping> m;
    return m;
}

static void * ggml_cuda_host_map(int device, void * buffer, size_t size, bool * registered) {
    *registered = false;
    void * dev_ptr = nullptr;

    std::lock_guard<std::mutex> lock(ggml_cuda_host_mappings_mutex());
    auto & mappings = ggml_cuda_host_mappings();

    ggml_cuda_set_device(device);

    // registered here before: one more reference, with the device pointer of this device
    auto it = mappings.find(buffer);
    if (it != mappings.end()) {
        if (size > it->second.size) {
            return nullptr;
        }
        if (it->second.dev_ptr[device] == nullptr) {
            if (cudaHostGetDevicePointer(&dev_ptr, buffer, 0) != cudaSuccess || dev_ptr == nullptr) {
                (void)cudaGetLastError();
                return nullptr;
            }
            it->second.dev_ptr[device] = dev_ptr;
        }
        it->second.refs++;
        *registered = true;
        return it->second.dev_ptr[device];
    }

    // pinned by someone else, for example a CUDA host buffer (registering it again fails): not owned here
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, buffer) == cudaSuccess && attr.type == cudaMemoryTypeHost) {
        if (cudaHostGetDevicePointer(&dev_ptr, buffer, 0) == cudaSuccess && dev_ptr != nullptr) {
            return dev_ptr;
        }
    }
    (void)cudaGetLastError();

    // read-only registration also accepts read-only mappings (mmap), but not every device supports it
    const unsigned int flags = cudaHostRegisterPortable | cudaHostRegisterMapped;
    bool read_only_ok = false;
#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    read_only_ok = cudaHostRegister(buffer, size, flags | cudaHostRegisterReadOnly) == cudaSuccess;
    if (!read_only_ok) {
        (void)cudaGetLastError();
    }
#endif
    cudaError_t err = read_only_ok ? cudaSuccess : cudaHostRegister(buffer, size, flags);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: failed to map %.2f MiB of host memory: %s\n", __func__, size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }
    if (cudaHostGetDevicePointer(&dev_ptr, buffer, 0) != cudaSuccess || dev_ptr == nullptr) {
        (void)cudaGetLastError();
        cudaHostUnregister(buffer);
        (void)cudaGetLastError();
        return nullptr;
    }
    ggml_cuda_host_mapping & m = mappings[buffer];
    m = {};
    m.size = size;
    m.dev_ptr[device] = dev_ptr;
    m.refs = 1;
    *registered = true;
    return dev_ptr;
}

// releases a reference taken by ggml_backend_cuda_host_map, the memory is unregistered with the last one
static void ggml_backend_cuda_host_unmap(void * buffer) {
    std::lock_guard<std::mutex> lock(ggml_cuda_host_mappings_mutex());
    auto & mappings = ggml_cuda_host_mappings();
    auto it = mappings.find(buffer);
    if (it == mappings.end() || --it->second.refs > 0) {
        return;
    }
    const ggml_cuda_host_mapping m = it->second;
    mappings.erase(it);
    // another context may have queued copies from this memory (ggml_backend_cuda_copy_regions_async) or kernels that read it: they finish
    // first, and new copies cannot be queued from it while the lock is held
    // the other devices are left alone: cudaSetDevice creates a context on them, and fails if another process has one in exclusive mode
    const int cur = ggml_cuda_get_device(); // physical
    bool restore = false;
    for (int id = 0; id < ggml_cuda_info().device_count; id++) {
        if (m.dev_ptr[id] == nullptr && !ggml_cuda_device_has_stream[id].load()) {
            continue;
        }
        restore = restore || ggml_cuda_get_physical_device(id) == cur;
        ggml_cuda_set_device(id);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if (cudaHostUnregister(buffer) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    if (restore) {
        CUDA_CHECK(cudaSetDevice(cur));
    }
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

// maps host memory into the address space of the device dev (see ggml_cuda_host_map)
static void * ggml_backend_cuda_host_map(ggml_backend_dev_t dev, void * buffer, size_t size, bool * registered) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_cuda_host_map(ctx->device, buffer, size, registered);
}

#if defined(GGML_USE_HIP)
static void * ggml_backend_cuda_host_alloc_coherent(ggml_backend_dev_t dev, size_t size, void ** dev_ptr) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    return ggml_cuda_hip_alloc_coherent(size, dev_ptr);
}
#endif

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    // the type is read from the driver once: cudaGetDeviceProperties takes 0.8 to 1.1 ms with the CUDA 12 runtime (0.5 microseconds with 13), and
    // programs with a memory limit ask often
    const bool integrated = ggml_cuda_info().devices[ctx->device].type == GGML_BACKEND_DEVICE_TYPE_IGPU;

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = integrated || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_info().devices[ctx->device].type;
}

static bool ggml_backend_cuda_host_buffer_supported() {
    return !ggml_cuda_pinned_memory_disabled();
}

static bool ggml_backend_cuda_device_supports_cuda_host_buft(int device) {
#if defined(GGML_USE_HIP)
    if (ggml_cuda_info().devices[device].integrated) {
        return false;
    }
#else
    GGML_UNUSED(device);
#endif

    return ggml_backend_cuda_host_buffer_supported();
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
        /* .fast_async_host_input = */ true,
    };
}

static ggml_backend_t ggml_backend_cuda_init_impl(int device, bool copy_only);

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    // "copy": the caller only moves data over this queue
    return ggml_backend_cuda_init_impl(ctx->device, params != nullptr && strcmp(params, "copy") == 0);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    if (!ggml_backend_cuda_host_buffer_supported()) {
        return nullptr;
    }

    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU &&
                            (op->src[0]->type == GGML_TYPE_BF16 || !ggml_is_contiguous(op->src[0]))) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->type == GGML_TYPE_Q4_U) {
                    return ggml_cuda_u4_supported(dev_ctx->device, op);
                }
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_BF16) {
                    return false;
                }
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                // the BF16 result paths are not tested on AMD and Moore Threads GPUs
                if (op->type != GGML_TYPE_F32) {
                    return false;
                }
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                // the BF16 result paths are not tested on NVIDIA GPUs below compute capability 8.0
                if (op->type == GGML_TYPE_BF16 && GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE) {
                    return false;
                }
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16) &&
                    (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                    ggml_cuda_should_use_mmvf(a, b->type, op->type, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2],
                        /*mul_mat_id =*/ true);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (ggml_is_quantized(a->type) && !ggml_cuda_mmq_prec_src1_supported(prec_src1) &&
                        !(prec_src1 == GGML_PREC_F16 && op->op == GGML_OP_MUL_MAT)) {
                    return false; // the kernels for quantized weights turn src1 into 8 bits
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16)) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_XS:
                    case GGML_TYPE_IQ1_XXS:
                    case GGML_TYPE_IQ1_XXXS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                if (op->src[2]) { // rows of a K/V cache and its pool, the pairs of ggml_cuda_op_get_rows_hot
                    const ggml_type c = op->src[0]->type;
                    const ggml_type h = op->src[2]->type;
                    return op->type == GGML_TYPE_F32 && (c == GGML_TYPE_Q4_0 || c == GGML_TYPE_Q8_0) &&
                        (h == GGML_TYPE_F16 || h == GGML_TYPE_Q8_0 || (h == GGML_TYPE_Q4_0 && c == GGML_TYPE_Q4_0));
                }
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_MXFP8:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT32_MAX - 1024;
        case GGML_OP_COUNT_EQUAL:
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16/BF16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_ADD_ID:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                op->src[1]->type == GGML_TYPE_F32 && op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
            if (op->src[0]->type != GGML_TYPE_F32) {
                return false;
            }
#ifndef GGML_CUDA_USE_CUB
            // bitonic path: the row padded to a power of 2 must fit in an int
            return op->src[0]->ne[0] <= (1 << 30);
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_LEAKY_RELU:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[0]);
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type;
        case GGML_OP_MOE_CACHE_LOOKUP:
            return ggml_cuda_moe_cache_lookup_supported(op);
        case GGML_OP_DSV4_HC_POST:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type && op->src[2]->type == op->type &&
                (op->src[3] == nullptr || op->src[3]->type == op->type);
        case GGML_OP_FLASH_ATTN_EXT_BANDED:
            return ggml_cuda_flash_attn_ext_banded_supported(dev_ctx->device, op);
        case GGML_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_FILL:
            // BF16 is needed by the generic reduction of BF16 partial sums in the meta backend (the NCCL path takes F32 only)
            return op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16;
        case GGML_OP_CUMSUM:
            // only F32 is implemented, and rows must be contiguous (same as the CPU implementation)
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && op->nb[0] == ggml_type_size(op->type);
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
#ifdef GGML_USE_HIP
            if (op->type == GGML_TYPE_I32) {
                return true; // one bit per cell, see ggml_top_k_mask_bits
            }
#endif // GGML_USE_HIP
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_CUSTOM:
            return ggml_cuda_internal_op_supported(op);
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (ggml_backend_buft_is_cuda_kv_resident(buft)) {
        return buft->device == dev;
    }
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) ||
        (integrated &&
         ggml_backend_buft_is_cuda_host(buft) &&
         ggml_backend_cuda_device_supports_cuda_host_buft(dev_ctx->device));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static bool ggml_backend_cuda_ext_context(ggml_backend_t backend, ggml_ext_cuda_context * context) {
    if (!context || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    context->device = ggml_cuda_info().devices[ctx->device].physical_device;
    context->stream = (void *) ctx->stream();
    return true;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static void * ggml_backend_cuda_ext_blas(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) {
        return nullptr;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    return (void *) ctx->cublas_handle();
}
#endif

static constexpr ggml_ext_gpu_kind ggml_backend_cuda_ext_kind() {
#if defined(GGML_USE_HIP)
    return GGML_EXT_GPU_HIP;
#elif defined(GGML_USE_MUSA)
    return GGML_EXT_GPU_MUSA;
#else
    return GGML_EXT_GPU_CUDA;
#endif
}

static bool ggml_backend_cuda_ext_gpu_device(ggml_backend_dev_t device, ggml_ext_gpu_device_info * info) {
    if (!info || !device || device->iface.get_name != ggml_backend_cuda_device_get_name) {
        return false;
    }
    auto * ctx = static_cast<ggml_backend_cuda_device_context *>(device->context);
    const auto & gpu = ggml_cuda_info().devices[ctx->device];
    *info = {ggml_backend_cuda_ext_kind(), gpu.physical_device, int(gpu.warp_size), size_t(gpu.smpbo),
             turing_mma_available(gpu.cc) || GGML_CUDA_CC_IS_AMD(gpu.cc)};
    return true;
}

static bool ggml_backend_cuda_ext_gpu_context(ggml_backend_t backend, ggml_ext_gpu_context * context) {
    ggml_ext_cuda_context native;
    if (!context || !ggml_backend_cuda_ext_context(backend, &native)) {
        return false;
    }
    *context = {ggml_backend_cuda_ext_kind(), native.device, native.stream};
    return true;
}

static void * ggml_backend_cuda_ext_gpu_blas(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return nullptr;
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    return (void *) ctx->cublas_handle();
}

static int ggml_backend_cuda_ext_device(ggml_backend_dev_t device) {
    if (!device || device->iface.get_name != ggml_backend_cuda_device_get_name) {
        return -1;
    }
    auto * ctx = (ggml_backend_cuda_device_context *) device->context;
    return ggml_cuda_info().devices[ctx->device].physical_device;
}

// device memory the graph's convolutions take from the pool, outside its compute buffer, beyond what the pool already holds
static size_t ggml_backend_cuda_graph_scratch_size(ggml_backend_t backend, ggml_cgraph * cgraph) {
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    size_t size = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_CONV_2D) {
            size = std::max(size, ggml_cuda_conv2d_scratch_size(ctx->device, node));
        } else if (node->op == GGML_OP_CONV_3D) {
            size = std::max(size, ggml_cuda_conv3d_scratch_size(ctx->device, node));
        }
    }
    return size == 0 ? 0 : ctx->pool().missing(size);
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
// host memory that device can read in stream order: registered by ggml_backend_cuda_host_map, or pinned by someone else (which
// ggml_cuda_host_map maps without registering it), for that device or for all of them (portable)
// *same_addr: the device reads the memory at its host address; else (e.g. registered memory on WSL2, where
// cudaDevAttrCanUseHostPointerForRegisteredMem is 0) only cudaMemcpyAsync translates the host address, cudaMemcpyBatchAsync faults
// the caller holds ggml_cuda_host_mappings_mutex() until the copies from ptr are queued (see ggml_backend_cuda_host_unmap)
static bool ggml_cuda_host_is_mapped(int device, const void * ptr, size_t size, bool * same_addr) {
    *same_addr = false;
    {
        for (const auto & [base, m] : ggml_cuda_host_mappings()) {
            if ((const char *) ptr >= (const char *) base && (const char *) ptr + size <= (const char *) base + m.size) {
                *same_addr = m.dev_ptr[device] == base;
                return true;
            }
        }
    }
    // both ends of the range in page-locked memory
    bool same = true;
    for (const char * p : { (const char *) ptr, (const char *) ptr + (size > 0 ? size - 1 : 0) }) {
        cudaPointerAttributes attr;
        unsigned int flags = 0;
        if (cudaPointerGetAttributes(&attr, p) != cudaSuccess || attr.type != cudaMemoryTypeHost ||
            (attr.device != device && (cudaHostGetFlags(&flags, const_cast<char *>(p)) != cudaSuccess || !(flags & cudaHostAllocPortable)))) {
            (void)cudaGetLastError();
            return false;
        }
        same = same && attr.device == device && attr.devicePointer == (const void *) p;
    }
    *same_addr = same;
    return true;
}
#endif

#if defined(GGML_USE_HIP)
// LLAMA_MOE_PROMPT_CHAIN_MAPPED=1 (default 0): ggml_backend_cuda_copy_regions_async also reads memory that ggml_backend_cuda_host_map registered, e.g.
// a mapped model file. Its pages are locked, so hipMemcpyAsync reads them in the order of the stream like those of a host buffer
// the caller holds ggml_cuda_host_mappings_mutex() until the copies from ptr are queued (see ggml_backend_cuda_host_unmap)
static bool ggml_cuda_host_is_registered(int device, const void * ptr, size_t size) {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_MOE_PROMPT_CHAIN_MAPPED");
        return env != nullptr && atoi(env) != 0;
    }();
    if (!enabled) {
        return false;
    }
    for (const auto & [base, m] : ggml_cuda_host_mappings()) {
        if ((const char *) ptr >= (const char *) base && (const char *) ptr + size <= (const char *) base + m.size) {
            return m.dev_ptr[device] != nullptr;
        }
    }
    return false;
}
#endif

// device copies of a copy-only instance (the scheduler copy queue): the kernel, except copy engines on compute capability 10.x where they measured faster (GGML_CUDA_COPY_QUEUE_KERNEL=0/1 overrides)
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
static bool ggml_cuda_copy_queue_kernel(int device) {
    static const std::vector<bool> kernel = [] {
        const char * env = getenv("GGML_CUDA_COPY_QUEUE_KERNEL");
        std::vector<bool> res(ggml_cuda_info().device_count, true);
        for (int id = 0; id < (int) res.size(); id++) {
            const int cc = ggml_cuda_info().devices[id].cc;
            res[id] = env != nullptr ? atoi(env) != 0 : !(cc >= 1000 && cc < 1100);
            GGML_LOG_INFO("ggml_cuda_copy_queue_kernel: device %d: compute capability %d.%d, device copies of a copy queue with the %s\n", id, cc/100, (cc%100)/10,
                res[id] ? "kernel" : "copy engines");
        }
        return res;
    }();
    return device >= 0 && device < (int) kernel.size() ? kernel[device] : true;
}
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#define GGML_CUDA_COPY_BATCH_API
#endif

#if defined(GGML_CUDA_COPY_BATCH_API) && CUDART_VERSION < 13000
// cudaMemcpyBatchAsync is new in the 12.8 runtime. A direct call makes this library fail to load next to an
// older libcudart.so.12 (the 12.6 runtime of a cu126 PyTorch, for one), so ggml registers no CUDA device and
// runs on the CPU. Look it up in the loaded runtime instead; without it the uploads go region by region.
typedef cudaError_t (CUDARTAPI * ggml_cuda_memcpy_batch_async_t)(void **, void **, size_t *, size_t, cudaMemcpyAttributes *, size_t *, size_t, size_t *, cudaStream_t);

static ggml_cuda_memcpy_batch_async_t ggml_cuda_memcpy_batch_async_fn() {
    static const auto fn = [] {
        void * sym = nullptr;
#if defined(_WIN32)
        HMODULE lib = GetModuleHandleW(L"cudart64_12.dll");
        sym = lib ? reinterpret_cast<void *>(GetProcAddress(lib, "cudaMemcpyBatchAsync")) : nullptr;
#else
        void * lib = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
        if (lib) {
            sym = dlsym(lib, "cudaMemcpyBatchAsync");
            dlclose(lib);
        }
#endif // defined(_WIN32)
        return reinterpret_cast<ggml_cuda_memcpy_batch_async_t>(sym);
    }();
    return fn;
}
#endif

// whether a prompt batch of the banded attention runs on a matrix kernel of an AMD device: the model then prefers it to the dense attention
static bool ggml_backend_cuda_banded_prompts(ggml_backend_dev_t dev, enum ggml_type type_k, enum ggml_type type_v, int64_t n_embd_head) {
#ifdef GGML_USE_HIP
    const ggml_backend_cuda_device_context * dev_ctx = (const ggml_backend_cuda_device_context *) dev->context;
    return ggml_cuda_flash_attn_ext_rdna_128_prompts(dev_ctx->device, type_k, type_v, n_embd_head);
#else
    GGML_UNUSED(dev); GGML_UNUSED(type_k); GGML_UNUSED(type_v); GGML_UNUSED(n_embd_head);
    return false;
#endif // GGML_USE_HIP
}

// many small copies in few calls: device copies with one kernel, uploads as one cudaMemcpyBatchAsync (CUDA >= 12.8)
// Without the batch API (HIP, older CUDA) the uploads are one cudaMemcpyAsync per region, so the MoE cache still serves its cached experts from device memory.
// GGML_CUDA_COPY_REGIONS_KERNEL=0 puts the device copies in the batch, GGML_CUDA_COPY_BATCH=0 disables both
static bool ggml_backend_cuda_copy_regions_async(ggml_backend_t backend, const ggml_backend_copy_region * regions, size_t n_regions) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(backend);
    GGML_UNUSED(regions);
    GGML_UNUSED(n_regions);
    return false;
#else
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_COPY_BATCH");
        return env == nullptr || atoi(env) != 0;
    }();
#ifdef GGML_CUDA_COPY_BATCH_API
    // a 12.8+ runtime also runs on older 12.x drivers (minor version compatibility), where cudaMemcpyBatchAsync fails
    static const bool batch_api = [] {
        int driver = 0;
#if CUDART_VERSION < 13000
        if (ggml_cuda_memcpy_batch_async_fn() == nullptr) {
            return false;
        }
#endif
        return cudaDriverGetVersion(&driver) == cudaSuccess && driver >= 12080;
    }();
#else
    static const bool batch_api = false;
#endif
    if (!enabled || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    if (n_regions == 0) {
        return true;
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    // a host mapping found below stays registered until the copies from it are queued (see ggml_backend_cuda_host_unmap)
    std::lock_guard<std::mutex> mappings_lock(ggml_cuda_host_mappings_mutex());

    static const bool d2d_kernel = [] {
        const char * env = getenv("GGML_CUDA_COPY_REGIONS_KERNEL");
        return env == nullptr || atoi(env) != 0;
    }();

    std::vector<void *>       dsts;
    std::vector<const void *> srcs;
    std::vector<size_t>       sizes;
    std::vector<void *>       d2d_dsts;
    std::vector<const void *> d2d_srcs;
    std::vector<size_t>       d2d_sizes;
    std::vector<void *>       d2d_dsts_engine; // device copies without the kernel or the batch API
    std::vector<const void *> d2d_srcs_engine;
    std::vector<size_t>       d2d_sizes_engine;
    std::vector<void *>       h2d_dsts;
    std::vector<const void *> h2d_srcs;
    std::vector<size_t>       h2d_sizes;
    dsts.reserve(n_regions);
    srcs.reserve(n_regions);
    sizes.reserve(n_regions);
    for (size_t i = 0; i < n_regions; i++) {
        const ggml_backend_copy_region & r = regions[i];
        ggml_backend_buffer_t buf_dst = r.dst->view_src ? r.dst->view_src->buffer : r.dst->buffer;
        ggml_backend_buffer_t buf_src = r.src->view_src ? r.src->view_src->buffer : r.src->buffer;
        if (buf_dst == nullptr || !ggml_backend_buffer_is_cuda(buf_dst) ||
            ((ggml_backend_cuda_buffer_context *) buf_dst->context)->device != cuda_ctx->device) {
            return false;
        }
        // device memory of the same device, or pinned host memory (pageable memory cannot be read in stream order)
        const bool src_dev  = buf_src != nullptr && ggml_backend_buffer_is_cuda(buf_src) &&
            ((ggml_backend_cuda_buffer_context *) buf_src->context)->device == cuda_ctx->device;
        bool src_same_addr = true;
#ifdef GGML_CUDA_COPY_BATCH_API
        const bool src_host = buf_src != nullptr && !src_dev &&
            (ggml_backend_buft_is_cuda_host(ggml_backend_buffer_get_type(buf_src)) ||
             (ggml_backend_buffer_is_host(buf_src) && ggml_cuda_host_is_mapped(cuda_ctx->device, (const char *) r.src->data + r.src_offset, r.size, &src_same_addr)));
#elif defined(GGML_USE_HIP)
        const bool src_host = buf_src != nullptr && !src_dev &&
            (ggml_backend_buft_is_cuda_host(ggml_backend_buffer_get_type(buf_src)) ||
             (ggml_backend_buffer_is_host(buf_src) && ggml_cuda_host_is_registered(cuda_ctx->device, (const char *) r.src->data + r.src_offset, r.size)));
#else
        const bool src_host = buf_src != nullptr && !src_dev && ggml_backend_buft_is_cuda_host(ggml_backend_buffer_get_type(buf_src));
#endif
        if (!src_dev && !src_host) {
            return false;
        }
        GGML_ASSERT(r.dst_offset + r.size <= ggml_nbytes(r.dst) && r.src_offset + r.size <= ggml_nbytes(r.src));
        if (r.size == 0) {
            continue;
        }
        void       * d = (char *) r.dst->data + r.dst_offset;
        const void * s = (const char *) r.src->data + r.src_offset;
        // a copy-only instance uses the kernel only where the copy engines are slow for device copies (see above)
#ifdef GGML_CUDA_COPY_BATCH_API
        const bool queue_kernel = ggml_cuda_copy_queue_kernel(cuda_ctx->device);
#else
        const bool queue_kernel = true;
#endif
        if (src_dev && d2d_kernel && (cuda_ctx->computes || queue_kernel)) {
            d2d_dsts.push_back(d);
            d2d_srcs.push_back(s);
            d2d_sizes.push_back(r.size);
        } else if (src_dev && !batch_api) {
            d2d_dsts_engine.push_back(d);
            d2d_srcs_engine.push_back(s);
            d2d_sizes_engine.push_back(r.size);
        } else if (!src_same_addr || !batch_api) {
            // registered host memory the device reads at another address: the batch would read the host address
            h2d_dsts.push_back(d);
            h2d_srcs.push_back(s);
            h2d_sizes.push_back(r.size);
        } else {
            dsts.push_back(d);
            srcs.push_back(s);
            sizes.push_back(r.size);
        }
    }

    ggml_cuda_set_device(cuda_ctx->device);
    if (!d2d_dsts.empty()) {
        ggml_cuda_copy_regions_d2d(cuda_ctx->stream(), ggml_cuda_info().devices[cuda_ctx->device].nsm,
            d2d_dsts.data(), d2d_srcs.data(), d2d_sizes.data(), (int) d2d_dsts.size());
    }
#ifdef GGML_CUDA_COPY_BATCH_API
    cudaMemcpyAttributes attr = {};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attr.flags          = cudaMemcpyFlagPreferOverlapWithCompute;
    size_t attr_idx = 0;

    if (!dsts.empty()) {
#if CUDART_VERSION >= 13000
        CUDA_CHECK(cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), dsts.size(), &attr, &attr_idx, 1, cuda_ctx->stream()));
#else
        size_t fail_idx = 0;
        CUDA_CHECK(ggml_cuda_memcpy_batch_async_fn()(dsts.data(), const_cast<void **>(srcs.data()), sizes.data(), dsts.size(), &attr, &attr_idx, 1, &fail_idx, cuda_ctx->stream()));
#endif
    }
#else
    GGML_ASSERT(dsts.empty());
#endif
    for (size_t i = 0; i < d2d_dsts_engine.size(); i++) {
        CUDA_CHECK(cudaMemcpyAsync(d2d_dsts_engine[i], d2d_srcs_engine[i], d2d_sizes_engine[i], cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
    }
    for (size_t i = 0; i < h2d_dsts.size(); i++) {
        CUDA_CHECK(cudaMemcpyAsync(h2d_dsts[i], h2d_srcs[i], h2d_sizes[i], cudaMemcpyHostToDevice, cuda_ctx->stream()));
    }
    return true;
#endif
}

// "ggml_backend_experts_at": the expert products of graph with the weights w (a MUL_MAT_ID source) read expert e at
// base + place[e]*w->nb[2] instead of w->data + e*w->nb[2], for one computation of the graph, in one piece or in several views.
// The places must stay as they are until the products are done; place[e] >= 0, also for an expert without tokens, which is not read.
// base == nullptr: returns whether every product with w in graph can do this. graph == nullptr: forgets the last call.
// The MMQ kernels take the expert of a tile from a list, only the numbers in this list change (ggml_cuda_launch_mm_ids_place)
static bool ggml_backend_cuda_experts_at(ggml_backend_t backend, const ggml_cgraph * graph, const ggml_tensor * w, const void * base, const int32_t * place) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(backend, graph, w, base, place); // tested on NVIDIA only
    return false;
#else
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_experts_at & at = cuda_ctx->experts_at;
    at.w      = nullptr;
    at.n_left = 0;
    if (graph == nullptr) {
        return true;
    }
    // NVFP4: the kernel also takes the scale by the expert. A row that is no multiple of the padding is read past the end of the expert
    if (w->data == nullptr || w->ne[2] > GGML_CUDA_MM_IDS_PLACE_MAX || w->ne[3] != 1 || w->type == GGML_TYPE_NVFP4 || w->ne[0] % MATRIX_ROW_PADDING != 0) {
        return false;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    int n = 0;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT_ID && node->src[0] != w) {
            return false; // two expert tensors in one graph: a fusion of both products would read w->data
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * s = node->src[k];
            if (s == nullptr || (s != w && s->view_src != w)) {
                continue;
            }
            if (k != 0 || s != w || node->op != GGML_OP_MUL_MAT_ID || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) || !ggml_cuda_mul_mat_id_takes_mmq(node, cc)) {
                return false;
            }
            n++;
        }
    }
    if (n == 0 || base == nullptr) {
        return n > 0;
    }
    // the kernels compute the offset of an expert in blocks with int
    const int64_t stride = w->nb[2]/ggml_type_size(w->type);
    for (int64_t e = 0; e < w->ne[2]; ++e) {
        GGML_ASSERT(place[e] >= 0 && (place[e] + (int64_t) 1)*stride <= INT32_MAX);
    }
    at.w    = w;
    at.base = (const char *) base;
    at.place.assign(place, place + w->ne[2]);
    at.n_left = n;
    return true;
#endif
}

// "ggml_backend_mm_id_join": from now on up to n_max MUL_MAT_ID nodes with the same experts that follow each other in a graph run as one product,
// 0 or 1: each alone (default). Returns how many products were joined so far
static int64_t ggml_backend_cuda_mm_id_join(ggml_backend_t backend, int n_max) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(backend, n_max); // tested on NVIDIA only
    return -1;
#else
    if (!ggml_backend_is_cuda(backend)) {
        return -1;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cuda_ctx->mm_id_join = n_max;
    if (n_max < 2) {
        cuda_ctx->mm_id_packed.release();
    }
    return cuda_ctx->mm_id_joined;
#endif
}

// "ggml_backend_mm_id_reused": how many of the joined products read the packed activations of the product before them (for tests)
static int64_t ggml_backend_cuda_mm_id_reused(ggml_backend_t backend) {
    return ggml_backend_is_cuda(backend) ? ((ggml_backend_cuda_context *) backend->context)->mm_id_reused : -1;
}

// creates the cuBLAS handle and its workspace now instead of with the first GEMM, so that a caller who asks for the free memory sees them taken
static bool ggml_backend_cuda_blas_init(ggml_backend_t backend) {
    return ((ggml_backend_cuda_context *) backend->context)->cublas_preinit();
}

static size_t ggml_backend_cuda_mul_mat_pool_size(ggml_backend_dev_t dev, const ggml_tensor * dst) {
    return ggml_cuda_mul_mat_pool_size(((ggml_backend_cuda_device_context *) dev->context)->device, dst);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_blas_init") == 0) {
        return (void *)ggml_backend_cuda_blas_init;
    }
    if (strcmp(name, "ggml_backend_mul_mat_pool_size") == 0) {
        return (void *)ggml_backend_cuda_mul_mat_pool_size;
    }
    if (strcmp(name, "ggml_backend_mm_id_join") == 0) {
        return (void *)ggml_backend_cuda_mm_id_join;
    }
    if (strcmp(name, "ggml_backend_mm_id_reused") == 0) {
        return (void *)ggml_backend_cuda_mm_id_reused;
    }
    if (strcmp(name, "ggml_backend_fa_hot_in_place") == 0) { // false: decoding copies the cache, one of the better type is read in place
        return (void *)ggml_cuda_fattn_hot_in_place;
    }
    if (strcmp(name, "ggml_backend_fa_hot") == 0) { // ggml-fa-hot.h
        return (void *)ggml_flash_attn_ext_get_hot;
    }
    if (strcmp(name, "ggml_backend_experts_at") == 0) {
        return (void *)ggml_backend_cuda_experts_at;
    }
    if (strcmp(name, "ggml_backend_copy_regions_async") == 0) {
        return (void *)ggml_backend_cuda_copy_regions_async;
    }
    if (strcmp(name, "ggml_backend_banded_prompts") == 0) {
        return (void *)ggml_backend_cuda_banded_prompts;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_graph_scratch_size") == 0) {
        return ggml_cuda_pool_plan_enabled() ? (void *) ggml_backend_cuda_graph_scratch_size : nullptr;
    }
    if (strcmp(name, "ggml_ext_gpu_device_v1") == 0) {
        return (void *) ggml_backend_cuda_ext_gpu_device;
    }
    if (strcmp(name, "ggml_ext_gpu_context_v1") == 0) {
        return (void *) ggml_backend_cuda_ext_gpu_context;
    }
    if (strcmp(name, "ggml_ext_gpu_blas_v1") == 0) {
        return (void *) ggml_backend_cuda_ext_gpu_blas;
    }
    if (strcmp(name, "ggml_ext_cuda_context_v1") == 0) {
        return (void *) ggml_backend_cuda_ext_context;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (strcmp(name, "ggml_ext_cuda_blas_v1") == 0) {
        return (void *) ggml_backend_cuda_ext_blas;
    }
#endif
    if (strcmp(name, "ggml_ext_cuda_device_v1") == 0) {
        return (void *) ggml_backend_cuda_ext_device;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_set_tensors_async") == 0) {
        return (void *)ggml_backend_cuda_set_tensors_async;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_lendable_buffer_alloc") == 0) {
        return (void *)ggml_backend_cuda_lendable_buffer_alloc;
    }
    if (strcmp(name, "ggml_backend_lendable_chunk") == 0) {
        return (void *)ggml_backend_cuda_lendable_chunk;
    }
    if (strcmp(name, "ggml_backend_lendable_decommit") == 0) {
        return (void *)ggml_backend_cuda_lendable_decommit;
    }
    if (strcmp(name, "ggml_backend_lendable_recommit") == 0) {
        return (void *)ggml_backend_cuda_lendable_recommit;
    }
    if (strcmp(name, "ggml_backend_prompt_lent") == 0) {
        return (void *)ggml_backend_cuda_prompt_lent;
    }
    if (strcmp(name, "ggml_backend_kv_resident_buffer_type") == 0) {
        return (void *)ggml_backend_cuda_kv_resident_buffer_type;
    }
    if (strcmp(name, "ggml_backend_kv_resident_set_hot") == 0) {
        return (void *)ggml_backend_cuda_kv_resident_set_hot;
    }
    if (strcmp(name, "ggml_backend_kv_resident_stats") == 0) {
        return (void *)ggml_backend_cuda_kv_resident_stats;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_host_map") == 0) {
        return (void *)ggml_backend_cuda_host_map;
    }
    if (strcmp(name, "ggml_backend_host_unmap") == 0) {
        return (void *)ggml_backend_cuda_host_unmap;
    }
#if defined(GGML_USE_HIP)
    // the host memory of the calls of the MoE cache, only with GGML_HIP_CPU_EXPERTS=1
    if (strcmp(name, "ggml_backend_host_alloc_coherent") == 0) {
        return ggml_cuda_cpu_experts_enabled() ? (void *)ggml_backend_cuda_host_alloc_coherent : nullptr;
    }
    if (strcmp(name, "ggml_backend_host_free_coherent") == 0) {
        return ggml_cuda_cpu_experts_enabled() ? (void *)ggml_cuda_hip_free_coherent : nullptr;
    }
#endif
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_cuda_diffusion_sample") == 0) {
        return (void *)ggml_cuda_diffusion_sample;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

static ggml_backend_t ggml_backend_cuda_init_impl(int device, bool copy_only) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    // the cuBLAS handle and workspace (32 MiB per stream on ROCm 7, 4-32 MiB on CUDA) are created on the first cuBLAS call,
    // e.g. the first F32 matmul of a prompt, after --fit measured free memory and packed the device to its margin, where
    // their allocation could fail and abort the decode. Creating them here puts them in the measured memory (default on HIP)
    // A queue that only copies never calls cuBLAS (if it did, the handle would come then): 89 MiB less per queue on ROCm
    static const bool copy_no_blas = [] {
        const char * env = getenv("GGML_CUDA_BLAS_PREINIT_COPY"); // 1: also for the queues that only copy, as before
        return env == nullptr || atoi(env) == 0;
    }();
    if (ggml_cuda_blas_preinit_enabled() && !(copy_only && copy_no_blas)) {
        ctx->cublas_preinit();
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    if (ggml_cuda_host_sync_block()) {
        // a warning, since the default server verbosity hides info lines of the backend
        GGML_LOG_WARN("%s: device %d: GGML_CUDA_HOST_SYNC=block: host waits block instead of polling\n", __func__, device);
    }

    return cuda_backend;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    return ggml_backend_cuda_init_impl(device, false);
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
