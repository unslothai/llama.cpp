// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// The host calls of the MoE cache (see internal-ops.cu) without a host function of the CUDA runtime. A kernel on the stream of the graph
// leaves the arguments in host memory and raises a request, a thread of the backend calls the function and raises the answer, and
// ggml_internal_host_add waits for the answer on the device.
// A call without an element >= 0 of cond does not involve the host at all, and the captured graphs have no host nodes and no fork for the call.
// GGML_CUDA_HOST_MAILBOX (read once): 0 = off, 1 = on, not set = on from compute capability 7.0 on.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <system_error>
#include <thread>

struct ggml_cuda_host_mailbox {
    // pinned host memory, read and written by the device at its host address
    struct header {
        alignas(64) int64_t req_seq;  // raised by the device after the arguments
        uint64_t            fn;       // void (*)(void *)
        uint64_t            user;     // its argument
        alignas(64) int64_t done_seq; // raised by the host after the function
    };

    // device memory
    struct state {
        int64_t seq;  // the last request
        int64_t done; // the last answer that an add has seen
    };

    header * hdr = nullptr;
    state  * dev = nullptr;

    std::mutex              mutex;
    std::condition_variable cv;
    std::atomic<bool>       active{false}; // the stream may have calls that did not run yet
    std::atomic<bool>       asleep{false};
    std::atomic<bool>       stop{false};
    std::thread             thread;

    static bool enabled(const int cc) {
        static const int mode = [] {
            const char * e = getenv("GGML_CUDA_HOST_MAILBOX");
            return e == nullptr ? -1 : atoi(e);
        }();
        return mode < 0 ? cc >= 700 : mode > 0;
    }

    bool init() {
        // on a stream of its own: the stream of the graph may be in a capture
        cudaStream_t stream = nullptr;
        const bool ok = cudaHostAlloc((void **) &hdr, sizeof(header), cudaHostAllocDefault) == cudaSuccess &&
            cudaMalloc((void **) &dev, sizeof(state)) == cudaSuccess && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaMemsetAsync(dev, 0, sizeof(state), stream) == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess;
        if (stream != nullptr) {
            (void) cudaStreamDestroy(stream);
        }
        if (!ok) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: no memory for the mailbox, the host calls use a host function\n", __func__);
            return false;
        }
        memset((void *) hdr, 0, sizeof(header));
        try {
            thread = std::thread([this] { run(); });
        } catch (const std::system_error & e) {
            static const bool fallback = [] {
                const char * v = getenv("GGML_CUDA_HOST_MAILBOX_FALLBACK");
                return !v || strcmp(v, "0") != 0;
            }();
            if (!fallback) {
                throw;
            }
            // No request was queued. The caller releases the mailbox and uses its host function.
            GGML_LOG_WARN("%s: cannot start the mailbox thread (%s), the host calls use a host function\n", __func__, e.what());
            return false;
        }
        GGML_LOG_INFO("%s: a thread of the backend serves the host calls (GGML_CUDA_HOST_MAILBOX=0 turns it off)\n", __func__);
        return true;
    }

    // the device is done with the calls
    ~ggml_cuda_host_mailbox() {
        if (thread.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop.store(true);
            }
            cv.notify_one();
            thread.join();
        }
        if (dev != nullptr) {
            (void) cudaFree(dev);
        }
        if (hdr != nullptr) {
            (void) cudaFreeHost(hdr);
        }
        (void) cudaGetLastError();
    }

    // work was queued on the stream / the stream is idle
    void begin() {
        if (active.exchange(true) || !asleep.load()) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        cv.notify_one();
    }

    void end() {
        active.store(false);
    }

    void run() {
        using clock = std::chrono::steady_clock;
        int64_t done = 0; // only this thread writes done_seq
        auto    last = clock::now();

        while (!stop.load(std::memory_order_relaxed)) {
            const int64_t req = *(const volatile int64_t *) &hdr->req_seq;
            if (req > done) {
                std::atomic_thread_fence(std::memory_order_acquire);
                ((void (*)(void *)) (uintptr_t) hdr->fn)((void *) (uintptr_t) hdr->user);
                done = req;
                std::atomic_thread_fence(std::memory_order_release);
                *(volatile int64_t *) &hdr->done_seq = done;
                last = clock::now();
                continue;
            }
            for (int i = 0; i < 8; ++i) {
                host_call_relax();
            }
            // the calls of a graph follow each other within microseconds and its tokens within milliseconds: spin that long, then
            // only look now and then while the stream has work, and wait for the next graph when it has none
            if (clock::now() - last < std::chrono::milliseconds(25)) {
                continue;
            }
            if (active.load()) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            std::unique_lock<std::mutex> lock(mutex);
            asleep.store(true);
            cv.wait_for(lock, std::chrono::milliseconds(100), [&] { return stop.load() || active.load(); });
            asleep.store(false);
            if (active.load()) {
                last = clock::now();
            }
        }
    }
};

static __device__ __forceinline__ void mailbox_store_release(int64_t * p, const int64_t v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence_system();
    *(volatile int64_t *) p = v;
#endif
}

static __device__ __forceinline__ int64_t mailbox_load_acquire(const int64_t * p) {
    int64_t v;
#if __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.s64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
    v = *(const volatile int64_t *) p;
    __threadfence_system();
#endif
    return v;
}

static __device__ __forceinline__ void mailbox_wait(const ggml_cuda_host_mailbox::header * hdr, const int64_t seq) {
    while (mailbox_load_acquire(&hdr->done_seq) < seq) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(100);
#endif
    }
}

// one block, as host_call_store, but a call without an element >= 0 of cond does not touch the host memory and does not call the function
static __global__ void host_call_store_mailbox(const host_call_args args, char * host_ptr, int32_t * dst_ptr,
        ggml_cuda_host_mailbox::header * hdr, ggml_cuda_host_mailbox::state * dev, const uint64_t fn, const uint64_t user) {
    char    * GGML_CUDA_RESTRICT host = host_ptr;
    int32_t * GGML_CUDA_RESTRICT dst  = dst_ptr;

    __shared__ int count;
    if (threadIdx.x == 0) {
        count = 0;
    }
    __syncthreads();

    const int32_t * cond = (const int32_t *) args.data[0];
    int n = 0;
    for (int64_t i = threadIdx.x; i < args.size[0]/4; i += blockDim.x) {
        n += cond[i] >= 0;
    }
    if (n > 0) {
        atomicAdd(&count, n);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        dst[0] = count;
    }
    if (count == 0) {
        return;
    }

    // the call before is done, also if no add waited for it
    if (threadIdx.x == 0 && dev->done < dev->seq) {
        mailbox_wait(hdr, dev->seq);
    }
    __syncthreads();

    int64_t offset = CUDA_HOST_CALL_ARGS;
    for (int a = 0; a < args.n; ++a) {
        const char * s = args.data[a];
        char       * d = host + offset;
        if ((((uintptr_t) s | (uintptr_t) d | (uintptr_t) args.size[a]) & 15) == 0) {
            for (int64_t i = threadIdx.x; i < args.size[a]/16; i += blockDim.x) {
                ((int4 *) d)[i] = ((const int4 *) s)[i];
            }
        } else if ((((uintptr_t) s | (uintptr_t) args.size[a]) & 3) == 0) {
            for (int64_t i = threadIdx.x; i < args.size[a]/4; i += blockDim.x) {
                ((int32_t *) d)[i] = ((const int32_t *) s)[i];
            }
        } else {
            for (int64_t i = threadIdx.x; i < args.size[a]; i += blockDim.x) {
                d[i] = s[i];
            }
        }
        offset += (args.size[a] + 63) & ~(int64_t) 63;
    }
    if (threadIdx.x == 0) {
        *(int32_t *) host = count;
        hdr->fn           = fn;
        hdr->user         = user;
    }

    // each thread makes its writes visible to the host before the request is raised
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0) {
        const int64_t seq = dev->seq + 1;
        dev->seq = seq;
        mailbox_store_release(&hdr->req_seq, seq);
    }
}

// grid: [rows, chunks of a row], as host_add, but the blocks that add a row wait for the host first
template <bool vec4>
static __global__ void host_add_mailbox(const int32_t * ticket, const int32_t * rows, const ggml_cuda_host_mailbox::header * hdr,
        ggml_cuda_host_mailbox::state * dev, const float * host_ptr, float * dst_ptr, const int64_t ne0) {
    const float * GGML_CUDA_RESTRICT host = host_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t k = blockIdx.x;
    const int64_t i = (int64_t) blockIdx.y*blockDim.x + threadIdx.x;

    if (ticket[0] == 0 || (rows != nullptr && rows[k] < 0)) {
        return;
    }

    if (threadIdx.x == 0) {
        const int64_t seq = dev->seq;
        mailbox_wait(hdr, seq);
        *(volatile int64_t *) &dev->done = seq;
    }
    __syncthreads();

    // 4 elements per load: the reads of the host memory are bound by their latency
    if (vec4) {
        if (i < ne0/4) {
            const int64_t j = k*(ne0/4) + i;
            const float4  a = ((const float4 *) dst)[j];
            const float4  b = __ldcv((const float4 *) host + j);
            ((float4 *) dst)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    } else if (i < ne0) {
        dst[k*ne0 + i] += __ldcv(host + k*ne0 + i);
    }
}
