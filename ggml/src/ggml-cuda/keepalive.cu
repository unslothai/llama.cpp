// SPDX-License-Identifier: AGPL-3.0-only
#include "keepalive.cuh"
#include "keepalive-fill.cuh"
#include "keepalive-policy.h"
#include "common.cuh"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ uint64_t keepalive_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// one thread, no memory traffic: it only keeps a kernel resident on the device for `ns` nanoseconds
static __global__ void keepalive_sleep(const uint64_t ns) {
    const uint64_t t0 = keepalive_globaltimer_ns();
    while (keepalive_globaltimer_ns() - t0 < ns) {}
}

// GGML_CUDA_KEEPALIVE_PROMPT_PAUSE / GGML_CUDA_KEEPALIVE_YIELD variant: returns as soon as the host sets *stop (a mapped
// pinned word, may be null), and with yield_ns > 0 waits with __nanosleep so the resident warp takes almost no issue
// slots from the kernels it shares its SM with
static __global__ void keepalive_sleep_ctl(const uint64_t ns, const volatile int * stop, const unsigned int yield_ns) {
    const uint64_t t0 = keepalive_globaltimer_ns();
    while (keepalive_globaltimer_ns() - t0 < ns) {
        if (stop != nullptr && *stop != 0) {
            return;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if (yield_ns != 0) {
            __nanosleep(yield_ns);
        }
#else
        (void) yield_ns;
#endif
    }
}

static constexpr int64_t  KEEPALIVE_WINDOW_US = 200000;  // a device counts as active this long after its last graph
static constexpr uint64_t KEEPALIVE_KERNEL_NS = 4000000; // length of one sleep kernel
static constexpr int      KEEPALIVE_DEPTH     = 4;       // sleep kernels kept queued per device (covers a coarse OS timer)
static constexpr int      KEEPALIVE_POLL_MS   = 1;
static constexpr unsigned KEEPALIVE_YIELD_NS  = 2000;    // __nanosleep per spin with GGML_CUDA_KEEPALIVE_YIELD=1

static void ggml_cuda_keepalive_stop();

struct ggml_cuda_keepalive {
    // opt-in only (GGML_CUDA_KEEPALIVE=1): on by default it was suspected of slowing Windows multi-GPU decode with a
    // drafter and CPU experts, and it was never validated on a real Windows multi-GPU machine
    int mode = 0; // 0 = off, 1 = on for any OS and device count

    std::atomic<int64_t> last_us[GGML_CUDA_MAX_DEVICES] = {};
    std::mutex           mutex;
    std::atomic<bool>    running{false};
    std::atomic<bool>    stop{false};
    bool                 logged = false;

    // GGML_CUDA_KEEPALIVE_PROMPT_PAUSE=1: no sleep kernel while a prompt graph (>= prompt_min tokens) runs, the queued
    // ones return early; GGML_CUDA_KEEPALIVE_YIELD=1: the sleep kernel waits with __nanosleep. Both read once, off by default.
    bool                 prompt_pause = false;
    bool                 yield        = false;
    int64_t              prompt_min   = GGML_CUDA_KEEPALIVE_PROMPT_MIN_DEFAULT;
    std::mutex           pause_mutex;
    ggml_cuda_keepalive_pause_state pause_state[GGML_CUDA_MAX_DEVICES];
    std::atomic<bool>    paused[GGML_CUDA_MAX_DEVICES]    = {};
    std::atomic<int *>   stop_host[GGML_CUDA_MAX_DEVICES] = {}; // mapped pinned word the sleep kernels poll
    std::atomic<bool>    pause_logged{false};
    std::atomic<uint64_t> n_pauses{0};

    // owned by the worker thread
    cudaStream_t stream[GGML_CUDA_MAX_DEVICES]                  = {};
    cudaEvent_t  events[GGML_CUDA_MAX_DEVICES][KEEPALIVE_DEPTH] = {};
    int          next[GGML_CUDA_MAX_DEVICES]                    = {};
    uint64_t     launches                                       = 0;
    int *        stop_dev[GGML_CUDA_MAX_DEVICES]                = {};

    ggml_cuda_keepalive() {
        const char * env = getenv("GGML_CUDA_KEEPALIVE");
        if (env != nullptr) {
            mode = atoi(env) != 0 ? 1 : 0;
        }
        prompt_pause = ggml_cuda_keepalive_env_flag(getenv("GGML_CUDA_KEEPALIVE_PROMPT_PAUSE"));
        yield        = ggml_cuda_keepalive_env_flag(getenv("GGML_CUDA_KEEPALIVE_YIELD"));
        prompt_min   = ggml_cuda_keepalive_env_min_tokens(getenv("GGML_CUDA_KEEPALIVE_PROMPT_MIN"));
    }

    bool ctl_kernel() const {
        return prompt_pause || yield;
    }

    int min_devices() const {
        return mode == 1 ? 1 : 2;
    }

    int active_devices(int64_t now, bool * active) {
        int n = 0;
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            const int64_t t = last_us[d].load(std::memory_order_relaxed);
            active[d] = t != 0 && now - t < KEEPALIVE_WINDOW_US;
            n += active[d];
        }
        return n;
    }

    bool pump(int d) {
        if (cudaSetDevice(d) != cudaSuccess) {
            return false;
        }
        if (stream[d] == nullptr) {
            int least = 0;
            int greatest = 0;
            if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
                cudaStreamCreateWithPriority(&stream[d], cudaStreamNonBlocking, least) != cudaSuccess) {
                stream[d] = nullptr;
                return false;
            }
            // ask for the max-shared-memory SM configuration that the big compute kernels (MMQ, FlashAttention) use,
            // so the sleep block never forces an SM into a configuration those kernels cannot share
            (void) cudaFuncSetAttribute(keepalive_sleep, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            (void) cudaGetLastError();
            if (ctl_kernel()) {
                (void) cudaFuncSetAttribute(keepalive_sleep_ctl, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaGetLastError();
            }
            if (prompt_pause) {
                // without the word the pause still stops new sleep kernels, the queued ones (<= DEPTH x 4 ms) just run out
                int * h = nullptr;
                int * dptr = nullptr;
                if (cudaHostAlloc((void **) &h, sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                    *(volatile int *) h = paused[d].load() ? 1 : 0;
                    if (cudaHostGetDevicePointer((void **) &dptr, h, 0) == cudaSuccess) {
                        stop_dev[d] = dptr;
                        stop_host[d].store(h);
                    } else {
                        (void) cudaFreeHost(h);
                    }
                }
                (void) cudaGetLastError();
            }
            for (int i = 0; i < KEEPALIVE_DEPTH; ++i) {
                if (cudaEventCreateWithFlags(&events[d][i], cudaEventDisableTiming) != cudaSuccess) {
                    return false;
                }
            }
        }
        // refill every slot whose sleep kernel has retired (a never-recorded event also reports cudaSuccess)
        for (int i = 0; i < KEEPALIVE_DEPTH; ++i) {
            cudaEvent_t ev = events[d][next[d]];
            const cudaError_t q = cudaEventQuery(ev);
            if (q == cudaErrorNotReady) {
                break;
            }
            if (q != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (prompt_pause && paused[d].load()) {
                break;
            }
            if (ctl_kernel()) {
                keepalive_sleep_ctl<<<1, 1, 0, stream[d]>>>(KEEPALIVE_KERNEL_NS, stop_dev[d], yield ? KEEPALIVE_YIELD_NS : 0u);
            } else {
                keepalive_sleep<<<1, 1, 0, stream[d]>>>(KEEPALIVE_KERNEL_NS);
            }
            if (cudaGetLastError() != cudaSuccess || cudaEventRecord(ev, stream[d]) != cudaSuccess) {
                return false;
            }
            launches++;
            next[d] = (next[d] + 1) % KEEPALIVE_DEPTH;
        }
        return true;
    }

    void run() {
        bool failed[GGML_CUDA_MAX_DEVICES] = {};
        bool active[GGML_CUDA_MAX_DEVICES];
        const uint64_t launches0 = launches;
        while (!stop.load()) {
            const int n = active_devices(ggml_time_us(), active);
            if (n < min_devices()) {
                break;
            }
            for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
                if (active[d] && !failed[d] && !pump(d)) {
                    failed[d] = true;
                    if (stop.load()) {
                        break;
                    }
                    GGML_LOG_WARN("%s: keep-alive disabled on device %d (%s)\n", __func__, d, cudaGetErrorString(cudaGetLastError()));
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(KEEPALIVE_POLL_MS));
        }
        GGML_LOG_DEBUG("%s: keep-alive idle after %llu sleep kernels\n", __func__, (unsigned long long) (launches - launches0));
        if (prompt_pause) {
            GGML_LOG_DEBUG("%s: keep-alive prompt pauses so far: %llu\n", __func__, (unsigned long long) n_pauses.load());
        }
        running.store(false);
    }

    // a prompt graph pauses this device's keep-alive, the next graph that multiplies fewer tokens resumes it
    void update_pause(int d, const ggml_cgraph * cgraph) {
        const int64_t tokens = ggml_cuda_keepalive_graph_tokens(cgraph);
        int change = 0;
        {
            std::lock_guard<std::mutex> lock(pause_mutex);
            change = pause_state[d].on_graph(tokens, prompt_min);
        }
        if (change == 0) {
            return;
        }
        // pause: flag first, then the word the queued kernels poll; resume: clear the word before the worker refills
        paused[d].store(change > 0);
        int * h = stop_host[d].load();
        if (h != nullptr) {
            *(volatile int *) h = change > 0 ? 1 : 0;
        }
        if (change > 0) {
            n_pauses.fetch_add(1);
            if (!pause_logged.exchange(true)) {
                GGML_LOG_INFO("%s: keep-alive paused on device %d for a %lld-token graph, resumes on the next graph under %lld tokens "
                              "(GGML_CUDA_KEEPALIVE_PROMPT_PAUSE=0 disables)\n", __func__, d, (long long) tokens, (long long) prompt_min);
            }
        }
    }

    void graph(int d, const ggml_cgraph * cgraph) {
        if (mode == 0 || !prompt_pause || d < 0 || d >= GGML_CUDA_MAX_DEVICES) {
            return;
        }
        update_pause(d, cgraph);
    }

    void touch(int d) {
        if (mode == 0 || d < 0 || d >= GGML_CUDA_MAX_DEVICES) {
            return;
        }
        const int64_t now = ggml_time_us();
        last_us[d].store(now, std::memory_order_relaxed);
        if (running.load(std::memory_order_relaxed)) {
            return;
        }
        bool active[GGML_CUDA_MAX_DEVICES];
        const int n = active_devices(now, active);
        if (n < min_devices()) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (running.load() || stop.load()) {
            return;
        }
        if (!logged) {
            logged = true;
            // the worker is detached and the singleton is never destroyed: at exit only tell the worker to return,
            // so no CUDA call or thread join happens while the runtime or the DLL is being torn down
            std::atexit([]() { ggml_cuda_keepalive_stop(); });
            GGML_LOG_INFO("%s: multi-GPU keep-alive on: a 1-thread kernel keeps computing CUDA devices out of the idle clock state "
                          "(GGML_CUDA_KEEPALIVE=0 disables)\n", __func__);
        }
        running.store(true);
        std::thread([this]() { run(); }).detach();
    }
};

static ggml_cuda_keepalive & ggml_cuda_keepalive_get() {
    static ggml_cuda_keepalive * ka = new ggml_cuda_keepalive(); // intentionally leaked, see touch()
    return *ka;
}

static void ggml_cuda_keepalive_stop() {
    ggml_cuda_keepalive & ka = ggml_cuda_keepalive_get();
    ka.stop.store(true);
    // give a running worker (it polls every millisecond) a moment to leave its loop before teardown continues
    for (int i = 0; i < 100 && ka.running.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void ggml_cuda_keepalive_touch(int physical_device) {
    ggml_cuda_keepalive_get().touch(physical_device);
    ggml_cuda_keepalive_fill_wake(physical_device, true);
}

void ggml_cuda_keepalive_graph(int physical_device, const ggml_cgraph * cgraph) {
    ggml_cuda_keepalive_get().graph(physical_device, cgraph);
}

#else

void ggml_cuda_keepalive_touch(int physical_device) {
    GGML_UNUSED(physical_device);
}

void ggml_cuda_keepalive_graph(int physical_device, const ggml_cgraph * cgraph) {
    GGML_UNUSED(physical_device);
    GGML_UNUSED(cgraph);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
