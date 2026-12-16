// SPDX-License-Identifier: AGPL-3.0-only
#include "keepalive.cuh"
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

static constexpr int64_t  KEEPALIVE_WINDOW_US = 200000;  // a device counts as active this long after its last graph
static constexpr uint64_t KEEPALIVE_KERNEL_NS = 4000000; // length of one sleep kernel
static constexpr int      KEEPALIVE_DEPTH     = 4;       // sleep kernels kept queued per device (covers a coarse OS timer)
static constexpr int      KEEPALIVE_POLL_MS   = 1;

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

    // owned by the worker thread
    cudaStream_t stream[GGML_CUDA_MAX_DEVICES]                  = {};
    cudaEvent_t  events[GGML_CUDA_MAX_DEVICES][KEEPALIVE_DEPTH] = {};
    int          next[GGML_CUDA_MAX_DEVICES]                    = {};
    uint64_t     launches                                       = 0;

    ggml_cuda_keepalive() {
        const char * env = getenv("GGML_CUDA_KEEPALIVE");
        if (env != nullptr) {
            mode = atoi(env) != 0 ? 1 : 0;
        }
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
            keepalive_sleep<<<1, 1, 0, stream[d]>>>(KEEPALIVE_KERNEL_NS);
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
        running.store(false);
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
}

#else

void ggml_cuda_keepalive_touch(int physical_device) {
    GGML_UNUSED(physical_device);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
