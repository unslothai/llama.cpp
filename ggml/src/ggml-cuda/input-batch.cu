// SPDX-License-Identifier: AGPL-3.0-only
#include "input-batch.cuh"

#include <mutex>
#include <unordered_map>

// one staging half holds the segment table followed by the data of every segment, 16-byte aligned
static constexpr size_t   INPUT_BATCH_HALF     = 256*1024;
static constexpr size_t   INPUT_BATCH_MAX_SIZE = 64*1024; // largest single input that is batched
static constexpr int      INPUT_BATCH_MAX_SEGS = 64;

struct ggml_cuda_input_seg {
    char *   dst;
    uint32_t off;  // offset of the data in the staging half
    uint32_t size;
};

struct ggml_cuda_input_batch_state {
    int         device = -1;
    char      * host[2] = { nullptr, nullptr }; // pinned
    char      * dev[2]  = { nullptr, nullptr };
    cudaEvent_t ev[2]   = { nullptr, nullptr }; // recorded after the scatter kernel that read half i
    int         half    = 0;
    bool        ok      = false;

    ~ggml_cuda_input_batch_state() {
        if (device >= 0) {
            ggml_cuda_set_device(device);
        }
        for (int i = 0; i < 2; ++i) {
            if (ev[i])   { (void) cudaEventSynchronize(ev[i]); (void) cudaEventDestroy(ev[i]); }
            if (host[i]) { (void) cudaFreeHost(host[i]); }
            if (dev[i])  { (void) cudaFree(dev[i]); }
        }
    }
};

static std::mutex g_input_batch_mutex;
static std::unordered_map<const ggml_backend_cuda_context *, std::unique_ptr<ggml_cuda_input_batch_state>> g_input_batch;

static ggml_cuda_input_batch_state * ggml_cuda_input_batch_get(ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lock(g_input_batch_mutex);
    auto & st = g_input_batch[&ctx];
    if (!st) {
        st = std::make_unique<ggml_cuda_input_batch_state>();
        st->device = ctx.device;
        ggml_cuda_set_device(ctx.device);
        bool ok = true;
        for (int i = 0; i < 2 && ok; ++i) {
            ok = cudaMallocHost((void **) &st->host[i], INPUT_BATCH_HALF) == cudaSuccess &&
                 cudaMalloc((void **) &st->dev[i], INPUT_BATCH_HALF) == cudaSuccess &&
                 cudaEventCreateWithFlags(&st->ev[i], cudaEventDisableTiming) == cudaSuccess;
        }
        if (!ok) {
            (void) cudaGetLastError();
        }
        st->ok = ok;
    }
    return st->ok ? st.get() : nullptr;
}

void ggml_cuda_input_batch_free(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_input_batch_mutex);
    g_input_batch.erase(ctx);
}

static __global__ void k_input_scatter(const char * __restrict__ base, const ggml_cuda_input_seg * __restrict__ segs) {
    const ggml_cuda_input_seg s = segs[blockIdx.x];
    const char * src = base + s.off;
    if ((((uintptr_t) s.dst) | s.size) % 16 == 0) {
        const int4 * src4 = (const int4 *) src;
        int4 *       dst4 = (int4 *) s.dst;
        for (uint32_t i = threadIdx.x; i < s.size/16; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (uint32_t i = threadIdx.x; i < s.size; i += blockDim.x) {
            s.dst[i] = src[i];
        }
    }
}

bool ggml_cuda_input_batch_set(ggml_backend_cuda_context & ctx, int n, ggml_tensor ** tensors, const void ** data, const size_t * sizes) {
    // measured on NVIDIA only: HIP / MUSA builds need GGML_CUDA_INPUT_BATCH=1
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_INPUT_BATCH");
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        return e != nullptr && atoi(e) != 0;
#else
        return e == nullptr || atoi(e) != 0;
#endif
    }();
    if (!enabled || n < 2 || n > INPUT_BATCH_MAX_SEGS) {
        return false;
    }

    const size_t table = GGML_PAD(n*sizeof(ggml_cuda_input_seg), 16);
    size_t total = table;
    for (int i = 0; i < n; ++i) {
        ggml_backend_buffer_t buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        if (sizes[i] == 0 || sizes[i] > INPUT_BATCH_MAX_SIZE || buf == nullptr ||
                ggml_backend_buffer_get_type(buf) != ggml_backend_cuda_buffer_type(ctx.device)) {
            return false;
        }
        total += GGML_PAD(sizes[i], 16);
    }
    if (total > INPUT_BATCH_HALF) {
        return false;
    }

    ggml_cuda_input_batch_state * st = ggml_cuda_input_batch_get(ctx);
    if (st == nullptr) {
        return false;
    }

    ggml_cuda_set_device(ctx.device);

    // the half was last read by a copy and a kernel recorded before this event
    const int h = st->half;
    st->half ^= 1;
    CUDA_CHECK(cudaEventSynchronize(st->ev[h]));

    char * hb = st->host[h];
    ggml_cuda_input_seg * segs = (ggml_cuda_input_seg *) hb;
    size_t off = table;
    for (int i = 0; i < n; ++i) {
        segs[i] = { (char *) tensors[i]->data, (uint32_t) off, (uint32_t) sizes[i] };
        memcpy(hb + off, data[i], sizes[i]);
        off += GGML_PAD(sizes[i], 16);
    }

    cudaStream_t stream = ctx.stream();
    CUDA_CHECK(cudaMemcpyAsync(st->dev[h], hb, off, cudaMemcpyHostToDevice, stream));
    k_input_scatter<<<n, 256, 0, stream>>>(st->dev[h], (const ggml_cuda_input_seg *) st->dev[h]);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(st->ev[h], stream));

    static const bool stats = getenv("GGML_CUDA_INPUT_BATCH_STATS") != nullptr;
    static uint64_t n_batches = 0, n_inputs = 0;
    n_batches++;
    n_inputs += n;
    if (stats && n_batches % 1024 == 0) {
        GGML_LOG_INFO("%s: %llu input batches, %llu inputs\n", __func__, (unsigned long long) n_batches, (unsigned long long) n_inputs);
    }

    return true;
}
