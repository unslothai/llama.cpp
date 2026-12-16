#include "batch-copy.cuh"
#include "batch-copy-plan.h"
#include "common.cuh"
#include "ggml-cpp.h"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <mutex>

// GGML_CUDA_BATCH_COPY_POOL (on by default on CUDA, =1 opts in on HIP, =0 off): stream batched reads/writes through a pinned staging pool, see below.
#if !defined(GGML_USE_MUSA)
struct ggml_cuda_batch_copy_descriptor {
    const unsigned char * src;
    unsigned char * dst;
    size_t size;
};

static __global__ void ggml_cuda_batch_copy_kernel(const ggml_cuda_batch_copy_descriptor * copies, size_t count) {
    // Blocks along y cooperate on each descriptor.
    const size_t index = blockIdx.x;
    if (index >= count) {
        return;
    }
    const size_t first = (size_t) blockIdx.y * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.y * blockDim.x;
    const auto copy = copies[index];
    // Use 16-, 8-, 4-, or 2-byte copies when both pointers meet that alignment; threads copy separate chunks.
    const uintptr_t alignment = (uintptr_t) copy.src | (uintptr_t) copy.dst;
    size_t tail = 0;
    if (alignment % 16 == 0) {
        for (size_t i = first; i < copy.size / 16; i += stride) {
            ggml_cuda_memcpy_1<16>(copy.dst + 16*i, copy.src + 16*i);
        }
        tail = copy.size / 16 * 16;
    } else if (alignment % 8 == 0) {
        for (size_t i = first; i < copy.size / 8; i += stride) {
            ggml_cuda_memcpy_1<8>(copy.dst + 8*i, copy.src + 8*i);
        }
        tail = copy.size / 8 * 8;
    } else if (alignment % 4 == 0) {
        for (size_t i = first; i < copy.size / 4; i += stride) {
            ggml_cuda_memcpy_1<4>(copy.dst + 4*i, copy.src + 4*i);
        }
        tail = copy.size / 4 * 4;
    } else if (alignment % 2 == 0) {
        for (size_t i = first; i < copy.size / 2; i += stride) {
            ggml_cuda_memcpy_1<2>(copy.dst + 2*i, copy.src + 2*i);
        }
        tail = copy.size / 2 * 2;
    }
    // Copy trailing bytes, or the entire range when no wider alignment is available.
    for (size_t i = tail + first; i < copy.size; i += stride) {
        ggml_cuda_memcpy_1<1>(copy.dst + i, copy.src + i);
    }
}

struct ggml_cuda_batch_copy_mapping {
    void * host = nullptr;
    unsigned char * device = nullptr;

    ggml_cuda_batch_copy_mapping(void * host, size_t size) {
        const cudaError_t err = cudaHostRegister(host, size, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
            return;
        }
        this->host = host;
        if (cudaHostGetDevicePointer((void **) &device, host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            device = nullptr;
            return;
        }
    }

    ggml_cuda_batch_copy_mapping(const ggml_cuda_batch_copy_mapping &) = delete;
    ggml_cuda_batch_copy_mapping & operator=(const ggml_cuda_batch_copy_mapping &) = delete;

    ~ggml_cuda_batch_copy_mapping() {
        if (host) {
            // Release only the registration acquired by this object.
            CUDA_CHECK(cudaHostUnregister(host));
        }
    }
};

// GGML_CUDA_BATCH_COPY_POOL (CUDA: on unless =0; HIP: =1): a batch the mapped-gather path below would take goes through a persistent pinned
// staging pool instead: two buffers of GGML_CUDA_BATCH_COPY_POOL_MIB (default 32) MiB per device, the gather/scatter
// kernel above moving each chunk between the tensors and a buffer while the CPU copies the other buffer to or from the
// caller's memory. The caller's memory is never registered (cudaHostRegister/Unregister of the whole state, per call,
// costs more than the copy for large states), and on HIP, where the mapped gather is not built, a fragmented KV
// sequence (one range per cell and tensor once several slots decode together) no longer costs one hipMemcpyAsync per
// range. The bytes copied are the same; =0 (and unset on HIP) keeps the stock path.
static int ggml_cuda_batch_copy_pool_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_BATCH_COPY_POOL");
#if defined(GGML_USE_HIP)
        // not measured on ROCm yet: opt-in there
        const int m = env != nullptr && atoi(env) > 0 ? 1 : 0;
#else
        // removes the per-call cudaHostRegister of the caller's buffer (3-90 ms per hybrid checkpoint in our traces); =0 is the stock path
        const int m = env == nullptr || atoi(env) > 0 ? 1 : 0;
#endif
        if (m && env != nullptr) {
            GGML_LOG_INFO("%s: GGML_CUDA_BATCH_COPY_POOL=1: batched tensor copies use a pinned staging pool\n", __func__);
        }
        return m;
    }();
    return mode;
}

struct ggml_cuda_batch_copy_pool {
    static constexpr int    n_buf      = 2;
    static constexpr size_t max_pieces = 64 * 1024;

    bool   tried = false;
    bool   ok    = false;
    size_t chunk = 0;

    unsigned char * host[n_buf]     = {}; // pinned, mapped
    unsigned char * host_dev[n_buf] = {}; // the same memory, device address
    ggml_cuda_batch_copy_descriptor * desc_host[n_buf] = {}; // pinned
    ggml_cuda_batch_copy_descriptor * desc_dev[n_buf]  = {};
    cudaEvent_t ev[n_buf] = {};

    std::mutex mutex;

    void release() {
        for (int b = 0; b < n_buf; ++b) {
            if (ev[b])        { (void) cudaEventDestroy(ev[b]); ev[b] = nullptr; }
            if (desc_dev[b])  { (void) cudaFree(desc_dev[b]); desc_dev[b] = nullptr; }
            if (desc_host[b]) { (void) cudaFreeHost(desc_host[b]); desc_host[b] = nullptr; }
            if (host[b])      { (void) cudaFreeHost(host[b]); host[b] = nullptr; }
            host_dev[b] = nullptr;
        }
        (void) cudaGetLastError();
    }

    // once per device and process; the caller has set the device
    bool init() {
        if (tried) {
            return ok;
        }
        tried = true;

        size_t mib = 32;
        if (const char * env = getenv("GGML_CUDA_BATCH_COPY_POOL_MIB")) {
            mib = (size_t) std::min(1024, std::max(1, atoi(env)));
        }
        chunk = mib * 1024 * 1024;

        for (int b = 0; b < n_buf; ++b) {
            if (cudaHostAlloc((void **) &host[b], chunk, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer((void **) &host_dev[b], host[b], 0) != cudaSuccess ||
                cudaHostAlloc((void **) &desc_host[b], max_pieces * sizeof(ggml_cuda_batch_copy_descriptor), cudaHostAllocPortable) != cudaSuccess ||
                cudaMalloc((void **) &desc_dev[b], max_pieces * sizeof(ggml_cuda_batch_copy_descriptor)) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming) != cudaSuccess) {
                GGML_LOG_WARN("%s: could not set up the batch copy staging pool (%zu MiB x %d), using the stock path\n",
                              __func__, mib, n_buf);
                release();
                return false;
            }
        }
        ok = true;
        return true;
    }
};

// never destroyed: the CUDA runtime may be gone at exit
static ggml_cuda_batch_copy_pool & ggml_cuda_batch_copy_pool_get(int device) {
    static ggml_cuda_batch_copy_pool * pools = new ggml_cuda_batch_copy_pool[GGML_CUDA_MAX_DEVICES];
    return pools[device];
}

// false (nothing copied) only when the pool cannot be set up
static bool ggml_cuda_copy_tensor_n_pool(int device, bool to_host,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    auto & pool = ggml_cuda_batch_copy_pool_get(device);
    std::lock_guard<std::mutex> lock(pool.mutex);
    if (!pool.init()) {
        return false;
    }

    ggml_batch_copy_plan plan;
    ggml_batch_copy_make_plan(sizes, data, n_tensors, pool.chunk, ggml_cuda_batch_copy_pool::max_pieces, 16, plan);

    cudaStream_t stream = cudaStreamPerThread;
    const size_t nsm = ggml_cuda_info().devices[device].nsm;
    constexpr int n_buf = ggml_cuda_batch_copy_pool::n_buf;

    bool   busy[n_buf]    = {};
    size_t pending[n_buf] = {}; // to_host: chunk index + 1 still to be copied out of the buffer, 0 none

    // buffer b may be refilled: its kernel is done and, for reads, its chunk is in the caller's memory
    auto free_buffer = [&](int b) {
        if (busy[b]) {
            CUDA_CHECK(cudaEventSynchronize(pool.ev[b]));
            busy[b] = false;
        }
        if (pending[b]) {
            const auto & ch = plan.chunks[pending[b] - 1];
            for (size_t r = ch.run_first; r < ch.run_first + ch.run_count; ++r) {
                const auto & run = plan.runs[r];
                memcpy((void *) run.host, pool.host[b] + run.stage, run.size);
            }
            pending[b] = 0;
        }
    };

    for (size_t c = 0; c < plan.chunks.size(); ++c) {
        const int b = (int) (c % n_buf);
        free_buffer(b);

        const auto & ch = plan.chunks[c];
        if (!to_host) {
            for (size_t r = ch.run_first; r < ch.run_first + ch.run_count; ++r) {
                const auto & run = plan.runs[r];
                memcpy(pool.host[b] + run.stage, (const void *) run.host, run.size);
            }
        }
        // pieces over 128 KiB go by DMA between the tensor and the pinned buffer (the copy engine; an SM writing mapped host
        // memory is slower for bulk bytes), the small ones in one gather/scatter kernel
        constexpr size_t dma_min = 128 * 1024;
        size_t n_kernel = 0;
        for (size_t k = 0; k < ch.count; ++k) {
            const auto & p = plan.pieces[ch.first + k];
            unsigned char * tensor = (unsigned char *) tensors[p.idx]->data + offsets[p.idx] + p.offset;
            if (p.size > dma_min) {
                CUDA_CHECK(cudaMemcpyAsync(to_host ? (void *) (pool.host[b] + p.stage) : (void *) tensor,
                                           to_host ? (const void *) tensor : (const void *) (pool.host[b] + p.stage),
                                           p.size, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, stream));
                continue;
            }
            unsigned char * stage  = pool.host_dev[b] + p.stage;
            pool.desc_host[b][n_kernel++] = { to_host ? tensor : stage, to_host ? stage : tensor, p.size };
        }
        if (n_kernel > 0) {
            const size_t blocks_per_copy = std::min<size_t>(UINT16_MAX, std::max<size_t>(1, (nsm + n_kernel - 1) / n_kernel));
            const dim3 blocks((unsigned int) n_kernel, (unsigned int) blocks_per_copy);
            CUDA_CHECK(cudaMemcpyAsync(pool.desc_dev[b], pool.desc_host[b], n_kernel * sizeof(ggml_cuda_batch_copy_descriptor),
                                       cudaMemcpyHostToDevice, stream));
            ggml_cuda_batch_copy_kernel<<<blocks, 256, 0, stream>>>(pool.desc_dev[b], n_kernel);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaEventRecord(pool.ev[b], stream));
        busy[b] = true;
        if (to_host) {
            pending[b] = c + 1;
        }
    }

    // the older chunk first, then the last one
    const size_t n_chunks = plan.chunks.size();
    for (size_t c = n_chunks > (size_t) n_buf ? n_chunks - n_buf : 0; c < n_chunks; ++c) {
        free_buffer((int) (c % n_buf));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}
#endif

static bool ggml_cuda_copy_tensor_n(int device, cudaMemcpyKind direction,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_batch_copy_pool_mode()) {
        GGML_UNUSED(device);
        GGML_UNUSED(direction);
        GGML_UNUSED(tensors);
        GGML_UNUSED(data);
        GGML_UNUSED(offsets);
        GGML_UNUSED(sizes);
        GGML_UNUSED(n_tensors);
        return false;
    }
#endif
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    GGML_UNUSED(direction);
    GGML_UNUSED(tensors);
    GGML_UNUSED(data);
    GGML_UNUSED(offsets);
    GGML_UNUSED(sizes);
    GGML_UNUSED(n_tensors);
    return false;
#else
    const bool to_host = direction == cudaMemcpyDeviceToHost;
    // Provisional dispatch values based on experiments.
    constexpr size_t min_batch_reads = 128;
    constexpr size_t max_kernel_read_bytes = 128 * 1024;
    // Collect destination ranges; repeated sources are allowed.
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    ranges.reserve(n_tensors);
    size_t payload_bytes = 0;
    uintptr_t begin = UINTPTR_MAX;
    uintptr_t end = 0;
    // Number of non-empty reads whose size is at most max_kernel_read_bytes.
    size_t n_reads_small = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        const uintptr_t address = (uintptr_t) data[i];
        GGML_ASSERT(address <= UINTPTR_MAX - sizes[i]);
        GGML_ASSERT(payload_bytes <= SIZE_MAX - sizes[i]);
        payload_bytes += sizes[i];
        n_reads_small += sizes[i] <= max_kernel_read_bytes;
        begin = std::min(begin, address);
        end = std::max(end, address + sizes[i]);
        const uintptr_t destination = to_host ? address : (uintptr_t) tensors[i]->data + offsets[i];
        GGML_ASSERT(destination <= UINTPTR_MAX - sizes[i]);
        ranges.emplace_back(destination, destination + sizes[i]);
    }
    if (ranges.empty()) {
        return true;
    }
    // Total number of non-empty reads.
    const size_t n_reads = ranges.size();
    if (n_reads > SIZE_MAX / sizeof(ggml_cuda_batch_copy_descriptor) || n_reads > INT_MAX) {
        return false;
    }
    if (n_reads < 2 || (n_reads < min_batch_reads && n_reads_small == n_reads)) {
        return false;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        // Preserve the ordered copy path when destinations overlap.
        if (ranges[i].first < ranges[i - 1].second) {
            return false;
        }
    }
    if (ggml_cuda_batch_copy_pool_mode()) {
        if (ggml_cuda_copy_tensor_n_pool(device, to_host, tensors, data, offsets, sizes, n_tensors)) {
            return true;
        }
#if defined(GGML_USE_HIP)
        return false;
#endif
    }
    // Limit gaps in the CPU span without underflow when sources overlap.
    if (end - begin > payload_bytes && end - begin - payload_bytes > payload_bytes) {
        return false;
    }
    // Register and map the CPU span for direct kernel access.
    ggml_cuda_batch_copy_mapping mapping((void *) begin, end - begin);
    if (!mapping.host) {
        return false;
    }
    // Reads selected for the kernel; zero means all reads use DMA.
    size_t n_reads_kernel = mapping.device && n_reads_small >= min_batch_reads ? n_reads_small : 0;
    // Keep descriptor storage alive until the final stream synchronization.
    constexpr size_t max_batch_descriptors = 128 * 1024;
    const size_t bytes = std::min(n_reads_kernel, max_batch_descriptors) * sizeof(ggml_cuda_batch_copy_descriptor);
    ggml_backend_buffer_ptr descriptors(n_reads_kernel ? ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), bytes) : nullptr);
    if (!descriptors) {
        n_reads_kernel = 0;
    }
    const auto host_type = ggml_backend_cuda_host_buffer_type();
    ggml_backend_buffer_ptr host_descriptors(n_reads_kernel ? ggml_backend_buft_alloc_buffer(host_type, bytes) : nullptr);
    if (!host_descriptors || ggml_backend_buffer_get_type(host_descriptors.get()) != host_type) {
        n_reads_kernel = 0;
    }
    if (n_reads_kernel) {
        auto * copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(host_descriptors.get()));
        auto * device_copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(descriptors.get()));
        const int threads = 256;
        const size_t nsm = ggml_cuda_info().devices[device].nsm;
        size_t i = 0;
        for (size_t first = 0; first < n_reads_kernel; first += max_batch_descriptors) {
            const size_t n_batch = std::min(n_reads_kernel - first, max_batch_descriptors);
            size_t count = 0;
            for (; i < n_tensors && count < n_batch; ++i) {
                if (sizes[i] == 0 || sizes[i] > max_kernel_read_bytes) {
                    continue;
                }
                auto * host = mapping.device + ((uintptr_t) data[i] - begin);
                auto * tensor = (unsigned char *) tensors[i]->data + offsets[i];
                copies[count++] = {to_host ? tensor : host, to_host ? host : tensor, sizes[i]};
            }
            const size_t blocks_per_copy = std::min<size_t>(UINT16_MAX, std::max<size_t>(1, (nsm + n_batch - 1) / n_batch));
            const dim3 blocks((unsigned int) n_batch, (unsigned int) blocks_per_copy);
            // Stream ordering keeps each kernel ahead of the next descriptor overwrite.
            CUDA_CHECK(cudaMemcpyAsync(device_copies, copies, n_batch * sizeof(copies[0]), cudaMemcpyHostToDevice, cudaStreamPerThread));
            ggml_cuda_batch_copy_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(device_copies, n_batch);
            CUDA_CHECK(cudaGetLastError());
            if (first + n_batch < n_reads_kernel) {
                // Wait before refilling the pinned host descriptor buffer.
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            }
        }
    }
    // Keep the CPU span pinned for DMA too; overlapping destinations already declined above.
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] && (!n_reads_kernel || sizes[i] > max_kernel_read_bytes)) {
            void * host = const_cast<void *>(data[i]);
            void * tensor = (char *) tensors[i]->data + offsets[i];
            CUDA_CHECK(cudaMemcpyAsync(to_host ? host : tensor, to_host ? tensor : host, sizes[i], direction, cudaStreamPerThread));
        }
    }
    // Wait for transfers before releasing the CPU mapping and descriptor buffers.
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
#endif
}

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyDeviceToHost, tensors, data, offsets, sizes, n_tensors);
}

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyHostToDevice, tensors, data, offsets, sizes, n_tensors);
}
