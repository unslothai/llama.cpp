// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// HIP form of the ops of the MoE expert cache that touch host memory (see internal-ops.cu), only with GGML_HIP_CPU_EXPERTS=1.
// All the kernels run on the stream of the graph: a fork and a join of side streams within a captured HIP graph cost more than they save.
// The host call does not wait on a host function of the runtime. A kernel leaves the arguments in fine-grained (coherent) host memory and
// raises a request there, a thread of the host calls the function and raises the answer, and the add waits for it on the device.

#if defined(GGML_USE_HIP)

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

// the first CUDA_HOST_CALL_ARGS bytes of the host memory of a call
struct hip_host_call_hdr {
    int32_t  count;    // elements >= 0 of cond, the function reads it here
    int32_t  pad0;
    uint64_t fn;       // void (*)(void *)
    uint64_t user;     // its argument
    int64_t  dev_seq;  // the last request, written and read by the device only
    int64_t  req_seq;  // raised by the device after the arguments
    int64_t  done_seq; // raised by the host after the function
    int64_t  pad1[2];
};
static_assert(sizeof(hip_host_call_hdr) == CUDA_HOST_CALL_ARGS, "the header must fit before the arguments");

// system scope: the atomics and what they order are coherent with the host on fine-grained memory
template <typename T>
static __device__ __forceinline__ T hip_load_sys(const T * p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

static __device__ __forceinline__ void hip_wait_done(const hip_host_call_hdr * hdr, const int64_t seq) {
    while (__hip_atomic_load(&hdr->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
        __builtin_amdgcn_s_sleep(2);
    }
}

// the device address of host memory, NULL if the device cannot read it: that of registered memory differs from the host address
static void * hip_host_dev_ptr(const void * ptr) {
    void * res = nullptr;
    if (hipHostGetDevicePointer(&res, const_cast<void *>(ptr), 0) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    return res;
}

// the thread that calls the functions, for all the host memory of ggml_backend_host_alloc_coherent
struct hip_host_worker {
    std::mutex              lifecycle;            // one add or remove at a time
    std::mutex              mutex;
    std::condition_variable cv;
    std::vector<char *>     mailboxes;            // guarded by mutex
    std::atomic<int64_t>    gen{0};               // of mailboxes
    std::atomic<int64_t>    gen_seen{0};          // the thread does not read the mailboxes removed before this one any more
    std::atomic<int>        n_mailboxes{0};
    std::atomic<int>        n_active{0};          // backends with work on their stream
    std::atomic<bool>       asleep{false};
    std::atomic<bool>       stop{false};
    std::thread             thread;

    static hip_host_worker & get() {
        static hip_host_worker * w = new hip_host_worker; // never destroyed: the thread ends with the last mailbox
        return *w;
    }

    void run() {
        using clock = std::chrono::steady_clock;
        std::vector<char *> list;
        int64_t list_gen = -1;
        auto    last     = clock::now();

        while (!stop.load()) {
            if (gen.load() != list_gen) {
                std::lock_guard<std::mutex> lock(mutex);
                list     = mailboxes;
                list_gen = gen.load();
                gen_seen.store(list_gen);
            }
            bool found = false;
            for (char * mb : list) {
                hip_host_call_hdr * hdr = (hip_host_call_hdr *) mb;
                const int64_t req = __atomic_load_n(&hdr->req_seq, __ATOMIC_ACQUIRE);
                if (req > __atomic_load_n(&hdr->done_seq, __ATOMIC_RELAXED)) {
                    ((void (*)(void *)) (uintptr_t) hdr->fn)((void *) (uintptr_t) hdr->user);
                    __atomic_store_n(&hdr->done_seq, req, __ATOMIC_RELEASE);
                    found = true;
                }
            }
            if (found) {
                last = clock::now();
                continue;
            }
            for (int i = 0; i < 8; ++i) {
                host_call_relax();
            }
            // the calls of a graph follow each other within microseconds and its tokens within milliseconds: spin that long, then
            // only look now and then while a backend has work, and wait for the next graph when none has
            if (clock::now() - last < std::chrono::milliseconds(25)) {
                continue;
            }
            if (n_active.load() > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            std::unique_lock<std::mutex> lock(mutex);
            asleep.store(true);
            cv.wait_for(lock, std::chrono::milliseconds(100), [&] { return stop.load() || n_active.load() > 0 || gen.load() != list_gen; });
            asleep.store(false);
            if (n_active.load() > 0) {
                last = clock::now();
            }
        }
        gen_seen.store(INT64_MAX);
    }

    // false if the system has no thread left: nobody would answer the calls of mb
    bool add(char * mb) {
        std::lock_guard<std::mutex> one(lifecycle);
        std::lock_guard<std::mutex> lock(mutex);
        if (!thread.joinable()) {
            stop.store(false);
            gen_seen.store(0);
            try {
                thread = std::thread([this] { run(); });
            } catch (const std::system_error & e) {
                static const bool fallback = [] {
                    const char * v = getenv("GGML_CUDA_HOST_MAILBOX_FALLBACK");
                    return v == nullptr || strcmp(v, "0") != 0;
                }();
                if (!fallback) {
                    throw;
                }
                GGML_LOG_WARN("%s: cannot start the thread for the host calls (%s), the device computes the experts of the CPU share\n", __func__, e.what());
                return false;
            }
        }
        mailboxes.push_back(mb);
        n_mailboxes.fetch_add(1);
        gen.fetch_add(1);
        cv.notify_one();
        return true;
    }

    // on return the thread does not touch mb any more
    void remove(char * mb) {
        std::lock_guard<std::mutex> one(lifecycle);
        int64_t g = 0;
        std::thread done;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = std::find(mailboxes.begin(), mailboxes.end(), mb);
            if (it == mailboxes.end()) {
                return;
            }
            mailboxes.erase(it);
            n_mailboxes.fetch_sub(1);
            g = gen.fetch_add(1) + 1;
            if (mailboxes.empty()) {
                stop.store(true);
                done = std::move(thread);
            }
            cv.notify_one();
        }
        if (done.joinable()) {
            done.join();
            return;
        }
        while (gen_seen.load() < g) {
            std::this_thread::yield();
        }
    }

    // a backend queued work / its stream is idle
    void begin(std::atomic<bool> & active) {
        if (n_mailboxes.load() == 0 || active.exchange(true)) {
            return;
        }
        n_active.fetch_add(1);
        if (asleep.load()) {
            std::lock_guard<std::mutex> lock(mutex);
            cv.notify_one();
        }
    }
    void end(std::atomic<bool> & active) {
        if (active.exchange(false)) {
            n_active.fetch_sub(1);
        }
    }
};

// fine-grained host memory for the calls, dev_ptr is its address on the device (may be NULL)
void * ggml_cuda_hip_alloc_coherent(size_t size, void ** dev_ptr) {
    void * ptr = nullptr;
    if (size < sizeof(hip_host_call_hdr) || hipHostMalloc(&ptr, size, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable) != hipSuccess || ptr == nullptr) {
        (void) hipGetLastError();
        return nullptr;
    }
    void * dev = hip_host_dev_ptr(ptr);
    if (dev == nullptr) {
        (void) hipHostFree(ptr);
        return nullptr;
    }
    if (dev_ptr != nullptr) {
        *dev_ptr = dev;
    }
    memset(ptr, 0, size);
    if (!hip_host_worker::get().add((char *) ptr)) {
        (void) hipHostFree(ptr);
        return nullptr;
    }
    return ptr;
}

// the device must be done with the calls of this memory
void ggml_cuda_hip_free_coherent(void * ptr) {
    if (ptr == nullptr) {
        return;
    }
    hip_host_worker::get().remove((char *) ptr);
    if (hipHostFree(ptr) != hipSuccess) {
        (void) hipGetLastError();
    }
}

// true if ptr is memory of ggml_cuda_hip_alloc_coherent: the kernels would wait forever on memory that the thread does not read
static bool hip_is_mailbox(const void * ptr) {
    hip_host_worker & w = hip_host_worker::get();
    std::lock_guard<std::mutex> lock(w.mutex);
    return std::find(w.mailboxes.begin(), w.mailboxes.end(), (const char *) ptr) != w.mailboxes.end();
}

// one block, as host_call_store, but a call without an element >= 0 of cond does not touch the host memory and does not call the function
static __global__ void host_call_store_hip(const host_call_args args, char * host_ptr, int32_t * dst_ptr, const uint64_t fn, const uint64_t user) {
    char    * GGML_CUDA_RESTRICT host = host_ptr;
    int32_t * GGML_CUDA_RESTRICT dst  = dst_ptr;

    __shared__ int     count;
    __shared__ int64_t seq;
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
    hip_host_call_hdr * hdr = (hip_host_call_hdr *) host;
    if (threadIdx.x == 0) {
        seq = hip_load_sys(&hdr->dev_seq);
        hip_wait_done(hdr, seq);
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

    // each thread makes its writes visible to the host before the request is raised
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0) {
        hdr->count = count;
        hdr->fn    = fn;
        hdr->user  = user;
        __hip_atomic_store(&hdr->dev_seq, seq + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&hdr->req_seq, seq + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// grid: [rows, chunks of a row], as host_add, but the blocks that add a row wait for the host first
template <bool vec4>
static __global__ void host_add_hip(
        const int32_t * ticket, const int32_t * rows, const char * hdr_ptr, const float * host_ptr, float * dst_ptr, const int64_t ne0) {
    const float * GGML_CUDA_RESTRICT host = host_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;

    const int64_t k = blockIdx.x;
    if (ticket[0] == 0 || (rows != nullptr && rows[k] < 0)) {
        return;
    }

    if (threadIdx.x == 0) {
        const hip_host_call_hdr * hdr = (const hip_host_call_hdr *) hdr_ptr;
        hip_wait_done(hdr, hip_load_sys(&hdr->dev_seq));
    }
    __syncthreads();

    const int64_t n  = vec4 ? ne0/4 : ne0;
    const int64_t di = (int64_t) gridDim.y*blockDim.x;
    for (int64_t i = (int64_t) blockIdx.y*blockDim.x + threadIdx.x; i < n; i += di) {
        const int64_t j = k*n + i;
        if (vec4) {
            const float4 a = ((const float4 *) dst)[j];
            const float4 b = ((const float4 *) host)[j];
            ((float4 *) dst)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        } else {
            dst[j] += hip_load_sys(host + j);
        }
    }
}

#endif // defined(GGML_USE_HIP)
