// SPDX-License-Identifier: AGPL-3.0-only
#include "keepalive-fill.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ uint64_t fill_now_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static __device__ __forceinline__ void fill_pause() {
#if __CUDA_ARCH__ >= 700
    __nanosleep(500);
#endif
}

static __global__ void fill_tail(const volatile uint32_t * word, const uint32_t armed, const uint64_t max_ns) {
    const uint64_t t0 = fill_now_ns();
    while (*word == armed && fill_now_ns() - t0 < max_ns) {
        fill_pause();
    }
}

// wrap-safe: ends once the source stream has released seq or a later one
static __global__ void fill_bridge(const volatile uint32_t * word, const uint32_t seq, const uint64_t max_ns) {
    const uint64_t t0 = fill_now_ns();
    while ((int32_t) (*word - seq) < 0 && fill_now_ns() - t0 < max_ns) {
        fill_pause();
    }
}

static __global__ void fill_release(volatile uint32_t * word, const uint32_t seq) {
    *word = seq;
    __threadfence_system();
}

static __global__ void fill_spin(const uint64_t ns) {
    const uint64_t t0 = fill_now_ns();
    while (fill_now_ns() - t0 < ns) {}
}

static constexpr int64_t  FILL_WINDOW_US = 200000;   // a device counts as active this long after its last graph
static constexpr uint64_t FILL_MAX_NS    = 50000000;
static constexpr uint64_t FILL_PROBE_NS  = 2000000;
static constexpr int64_t  FILL_PROBE_US  = 1000;     // half the probe spin: slower means the streams are serialized
static constexpr int      FILL_PROBES    = 3;        // a descheduled host thread can make one probe look slow

struct fill_stream {
    cudaStream_t stream   = nullptr;
    cudaEvent_t  done     = nullptr;
    bool         recorded = false;
    bool         probed   = false;
    uint32_t   * words    = nullptr; // one release word per destination device
    uint32_t     seq[GGML_CUDA_MAX_DEVICES]     = {};
    uint64_t     graphs                         = 0;
    uint64_t     bridged[GGML_CUDA_MAX_DEVICES] = {}; // graphs + 1 at the last bridge to each device
};

struct fill_device {
    cudaStream_t        side = nullptr;
    volatile uint32_t * tail = nullptr;
    std::atomic<bool>   armed{false};
    std::atomic<bool>   disabled{false};
    std::vector<fill_stream *> streams;
};

struct ggml_cuda_keepalive_fill {
    int min_devices = 0; // 0 = off

    std::atomic<int64_t> last_us[GGML_CUDA_MAX_DEVICES] = {};
    std::mutex           mutex;
    fill_device          dev[GGML_CUDA_MAX_DEVICES];
    uint32_t           * tail_words = nullptr;
    bool                 logged     = false;

    ggml_cuda_keepalive_fill() {
        const char * env = getenv("GGML_CUDA_KEEPALIVE_FILL");
        const int    v   = env != nullptr ? atoi(env) : 0;
        min_devices = v <= 0 ? 0 : v == 1 ? 2 : 1;
    }

    bool usable(int d) const {
        return min_devices != 0 && d >= 0 && d < GGML_CUDA_MAX_DEVICES;
    }

    bool engaged() const {
        const int64_t now = ggml_time_us();
        int n = 0;
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            const int64_t t = last_us[d].load(std::memory_order_relaxed);
            n += t != 0 && now - t < FILL_WINDOW_US;
        }
        return n >= min_devices;
    }

    static uint32_t * alloc_words() {
        void * p = nullptr;
        const size_t size = GGML_CUDA_MAX_DEVICES*sizeof(uint32_t);
        if (cudaHostAlloc(&p, size, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        memset(p, 0, size);
        return (uint32_t *) p;
    }

    // WDDM keeps launches in a software queue until something flushes it; a query does
    static void flush(cudaStream_t stream) {
        if (cudaStreamQuery(stream) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }

    void disable(int d, const char * why) {
        dev[d].disabled = true;
        (void) cudaGetLastError();
        GGML_LOG_WARN("ggml_cuda_keepalive_fill: off on device %d: %s\n", d, why);
    }

    // below: the caller holds the mutex and has made d the current device
    bool init_device(int d) {
        fill_device & kd = dev[d];
        if (kd.disabled) {
            return false;
        }
        if (kd.side != nullptr) {
            return true;
        }
        if (tail_words == nullptr && (tail_words = alloc_words()) == nullptr) {
            disable(d, "no mapped host memory");
            return false;
        }
        if (cudaStreamCreateWithFlags(&kd.side, cudaStreamNonBlocking) != cudaSuccess) {
            kd.side = nullptr;
            disable(d, "no side stream");
            return false;
        }
        kd.tail = tail_words + d;
        // load the kernels now: a lazy load waits for the device to go idle, which a running tail delays
        cudaFuncAttributes attr;
        if (cudaFuncGetAttributes(&attr, fill_tail)    != cudaSuccess || cudaFuncGetAttributes(&attr, fill_bridge) != cudaSuccess ||
            cudaFuncGetAttributes(&attr, fill_release) != cudaSuccess || cudaFuncGetAttributes(&attr, fill_spin)   != cudaSuccess) {
            disable(d, "kernels not loadable");
            return false;
        }
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("ggml_cuda_keepalive_fill: on: a 1-thread kernel fills the waits of computing CUDA devices "
                          "(GGML_CUDA_KEEPALIVE_FILL=0 disables)\n");
        }
        return true;
    }

    fill_stream * get_stream(int d, cudaStream_t stream) {
        for (fill_stream * s : dev[d].streams) {
            if (s->stream == stream) {
                return s;
            }
        }
        fill_stream * s = new fill_stream();
        s->stream = stream;
        if (cudaEventCreateWithFlags(&s->done, cudaEventDisableTiming) != cudaSuccess || (s->words = alloc_words()) == nullptr) {
            (void) cudaGetLastError();
            delete s;
            return nullptr;
        }
        dev[d].streams.push_back(s);
        return s;
    }

    bool probe(int d, fill_stream * s) {
        s->probed = true;
        for (int i = 0; i < FILL_PROBES; ++i) {
            if (cudaStreamSynchronize(s->stream) != cudaSuccess) {
                return false;
            }
            fill_spin<<<1, 1, 0, dev[d].side>>>(FILL_PROBE_NS);
            fill_spin<<<1, 1, 0, s->stream>>>(0); // an event alone on an idle stream can complete without the queue
            if (cudaGetLastError() != cudaSuccess || cudaEventRecord(s->done, s->stream) != cudaSuccess) {
                return false;
            }
            const int64_t t0 = ggml_time_us();
            if (cudaEventSynchronize(s->done) != cudaSuccess) {
                return false;
            }
            const int64_t dt = ggml_time_us() - t0;
            if (cudaStreamSynchronize(dev[d].side) != cudaSuccess) {
                return false;
            }
            if (dt < FILL_PROBE_US) {
                return true;
            }
        }
        disable(d, "the driver runs its compute stream behind the side stream");
        return false;
    }

    void wake(int d, bool graph) {
        if (!usable(d)) {
            return;
        }
        if (graph) {
            last_us[d].store(ggml_time_us(), std::memory_order_relaxed);
        }
        fill_device & kd = dev[d];
        if (!kd.armed.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (kd.armed.exchange(false)) {
            *kd.tail = *kd.tail + 1;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
    }

    void graph_done(int d, cudaStream_t stream) {
        if (!usable(d) || dev[d].disabled || !engaged()) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        int prev = -1;
        if (cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(d) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        fill_device & kd = dev[d];
        fill_stream * s  = init_device(d) ? get_stream(d, stream) : nullptr;
        bool ok = s != nullptr && (s->probed || probe(d, s));
        if (ok) {
            s->graphs++;
            ok = cudaEventRecord(s->done, stream) == cudaSuccess;
            s->recorded = ok;
            for (fill_stream * o : kd.streams) {
                ok = ok && (!o->recorded || cudaStreamWaitEvent(kd.side, o->done, 0) == cudaSuccess);
            }
        }
        if (ok) {
            fill_tail<<<1, 1, 0, kd.side>>>(kd.tail, *kd.tail, FILL_MAX_NS);
            ok = cudaGetLastError() == cudaSuccess;
            kd.armed.store(ok, std::memory_order_release);
            flush(kd.side);
        }
        if (!ok && !kd.disabled) {
            disable(d, cudaGetErrorString(cudaGetLastError()));
        }
        (void) cudaSetDevice(prev);
    }

    void bridge(int src, cudaStream_t src_stream, int dst, cudaStream_t dst_stream) {
        if (!usable(src) || !usable(dst) || src == dst || dev[src].disabled || dev[dst].disabled || !engaged()) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        int prev = -1;
        if (cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(src) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        fill_stream * s = init_device(src) ? get_stream(src, src_stream) : nullptr;
        // one bridge per source graph and destination: the copies that follow it land microseconds later
        if (s != nullptr && s->bridged[dst] != s->graphs + 1) {
            s->bridged[dst] = s->graphs + 1;
            const uint32_t seq = ++s->seq[dst];
            fill_release<<<1, 1, 0, src_stream>>>(s->words + dst, seq);
            const bool ok = cudaGetLastError() == cudaSuccess;
            flush(src_stream);
            if (ok && cudaSetDevice(dst) == cudaSuccess && init_device(dst)) {
                fill_bridge<<<1, 1, 0, dst_stream>>>(s->words + dst, seq, FILL_MAX_NS);
            }
            (void) cudaGetLastError();
        }
        (void) cudaSetDevice(prev);
    }
};

static ggml_cuda_keepalive_fill & fill_get() {
    // intentionally leaked: a tail may still poll its word at exit
    static ggml_cuda_keepalive_fill * f = new ggml_cuda_keepalive_fill();
    return *f;
}

void ggml_cuda_keepalive_fill_wake(int physical_device, bool graph) {
    fill_get().wake(physical_device, graph);
}

void ggml_cuda_keepalive_fill_graph_done(int physical_device, cudaStream_t stream) {
    fill_get().graph_done(physical_device, stream);
}

void ggml_cuda_keepalive_fill_bridge(int src_physical, cudaStream_t src_stream, int dst_physical, cudaStream_t dst_stream) {
    fill_get().bridge(src_physical, src_stream, dst_physical, dst_stream);
}

#else

void ggml_cuda_keepalive_fill_wake(int physical_device, bool graph) {
    GGML_UNUSED_VARS(physical_device, graph);
}

void ggml_cuda_keepalive_fill_graph_done(int physical_device, cudaStream_t stream) {
    GGML_UNUSED_VARS(physical_device, stream);
}

void ggml_cuda_keepalive_fill_bridge(int src_physical, cudaStream_t src_stream, int dst_physical, cudaStream_t dst_stream) {
    GGML_UNUSED_VARS(src_physical, src_stream, dst_physical, dst_stream);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
