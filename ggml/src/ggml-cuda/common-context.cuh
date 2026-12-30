// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "common.cuh"

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// set once a backend created a stream on the device: only then can the device have ggml work in flight
extern std::atomic<bool> ggml_cuda_device_has_stream[GGML_CUDA_MAX_DEVICES];

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000 || defined(GGML_USE_HGGC)

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present
    int driver_version;         // can be older than CUDART_VERSION; 0 with HIP and MUSA
    int runtime_version;        // 0 with HIP and MUSA

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    // device memory the pool would have to allocate for size more bytes
    virtual size_t missing(size_t size) const { return size; }

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;

    // frees the cached buffers not in use (legacy pool), returns the bytes freed
    virtual size_t flush_cached() { return 0; }
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

struct ggml_cuda_src1_cache {
    bool                enabled = false;
    const ggml_tensor * produce = nullptr; // src1 of the mat-vec reader whose q8_1 copy the running node writes, see ggml_cuda_src1_cache_put
    bool                fresh   = false;   // the entry was written by the running node: its own output does not invalidate it
    const ggml_tensor * src1    = nullptr;
    const void        * data    = nullptr;
    int64_t             ne[GGML_MAX_DIMS] = {};
    size_t              nb[GGML_MAX_DIMS] = {};
    int                 layout  = -1;
    ggml_cuda_pool    * pool    = nullptr;
    void              * ptr     = nullptr;
    size_t              size    = 0;
    int64_t             n_hit   = 0;
    int64_t             n_miss  = 0;

    void release() {
        if (ptr) {
            pool->free(ptr, size);
        }
        src1 = nullptr;
        data = nullptr;
        pool = nullptr;
        ptr  = nullptr;
        size = 0;
    }

    void invalidate_if_written(const ggml_tensor * node) {
        if (!src1 || !node->data) {
            return;
        }
        if (fresh) {
            return;
        }
        const char * lo  = (const char *) data;
        const char * hi  = lo + ggml_nbytes(src1);
        const char * nlo = (const char *) node->data;
        const char * nhi = nlo + ggml_nbytes(node);
        if (nlo < hi && lo < nhi) {
            release();
        }
    }
};

// GGML_CUDA_Q8_1_ONCE=1: the q8_1 rows that mul_mat_vec_q reads are written once, by the kernel that makes the F32 tensor (the gated DSV4_HC_PRE and
// the gated norm of a delta net), for all readers of the graph on all streams. The rows live in a fixed buffer of the context until the graph is done, so
// they need no place in the graph allocation and keep their address in a captured graph.
struct ggml_cuda_q8_1_once {
    static constexpr size_t SIZE = 4u << 20;

    const ggml_cgraph * cgraph = nullptr; // the graph being computed, nullptr: off
    bool   scanned = false;
    bool   failed  = false; // no memory for the buffer
    char * data    = nullptr;
    size_t used    = 0;
    std::unordered_map<const ggml_tensor *, void *> rows; // the tensors with a reader, and their rows once written

    void begin(const ggml_cgraph * graph) {
        cgraph  = graph;
        scanned = false;
        used    = 0;
        rows.clear();
    }
};

// "ggml_backend_experts_at": where the next products with the expert tensor w read their experts (see ggml-cuda.cu)
struct ggml_cuda_experts_at {
    const ggml_tensor *  w      = nullptr;
    const char *         base   = nullptr; // the experts are at base + place[e]*w->nb[2]
    std::vector<int32_t> place;
    int                  n_left = 0;       // products of the graph that have not been launched
};

// ggml_cuda_mul_mat_q_join: the packed activations of the gate products, kept for the up products that follow directly. Both read the same rows, the sort is
// stable, so the order of the rows is the same too
struct ggml_cuda_mm_id_packed {
    static constexpr int MAX = 16;
    int              n = 0;
    const void     * src1[MAX] = {};
    const void     * ids [MAX] = {};
    int64_t          tokens[MAX] = {};
    int64_t          ne10 = 0;
    int64_t          n_experts = 0;
    int              layout  = -1;
    const void     * graph   = nullptr; // where the reader must stand: node i_next of this graph, or (nullptr) the first node of graph number n_graph
    int              i_next  = -1;
    int64_t          n_graph = -1;
    ggml_cuda_pool * pool    = nullptr;
    char           * ptr     = nullptr;
    size_t           size    = 0;

    // only while no later allocation of the pool is live
    void release() {
        if (ptr != nullptr) {
            pool->free(ptr, size);
        }
        ptr = nullptr;
        n   = 0;
    }
};

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
    // time of the last failed handle creation per (device, stream), so an out-of-memory device is not retried on every matmul
    int64_t cublas_fail_us[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // a graph was computed with this instance (a copy-only instance, e.g. the scheduler copy queue, is not a compute instance)
    bool computes = false;

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

#ifdef USE_CUDA_GRAPH
    // only the time-based sweep bounds this map: a count cap would evict in-use graphs (tensor split needs ~2 * n_layers + 1 per device and shape)
    std::unordered_map<uint64_t, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    // nodes of the destroyed executables whose memory no later capture took yet: CUDA keeps that memory for new executables and does not
    // report it as free (see ggml_cuda_graph_capture_fits)
    size_t graph_nodes_freed = 0;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(uint64_t graph_key, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    // indexers whose key gather was skipped: they read the source rows through the gather's ids
    struct li_gather_src { const ggml_tensor * rows; const int32_t * ids; };
    std::unordered_map<const ggml_tensor *, li_gather_src> li_gather;

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    // products an earlier multi-matrix mat-vec launch already computed
    std::vector<const ggml_tensor *> mmvq_multi_done;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
            ggml_cuda_device_has_stream[device].store(true);
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    // creates the cuBLAS handle and its workspace for (device, curr_stream_no) on first use; when that runs out of memory it
    // flushes the cached pool buffers of the device and retries once, then returns nullptr (callers with a non-BLAS path use it)
    // instead of aborting. GGML_CUDA_BLAS_FALLBACK=0 aborts on the failure as before
    cublasHandle_t cublas_handle_try();

    // creates the handle and workspace of (device, stream 0) at backend init, so that a memory fit measured with the backend
    // alive sees them (GGML_CUDA_BLAS_PREINIT, default on for HIP only); false if it could not
    bool cublas_preinit();

    cublasHandle_t cublas_handle() {
        cublasHandle_t h = cublas_handle_try();
        if (h == nullptr) {
            GGML_ABORT("%s: out of memory creating the cuBLAS handle and workspace on device %d stream %d "
                "(free device memory, raise --fit-target, or set GGML_CUDA_BLAS_PREINIT=1 so --fit accounts for it)",
                __func__, device, curr_stream_no);
        }
        return h;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    ggml_cuda_src1_cache src1_cache;
    ggml_cuda_q8_1_once  q8_1_once;

    int64_t n_miss_passes = 0; // GGML_CUDA_MOE_MISS_STREAM=1: second expert passes on their own stream, counted as below

    // GGML_CUDA_SOFTCAP_RELU_SQR=1: chains in one kernel, of them those that packed their result, and chains that took the separate kernels
    // (counted where the nodes are queued: a captured graph that is replayed counts once)
    struct { int64_t joined = 0; int64_t packed = 0; int64_t separate = 0; } softcap_relu_sqr;

    // GGML_CUDA_HC_STREAMS=1 or 2 (hc-streams.cuh), counted the same way
    struct { int64_t joined = 0; int64_t reads = 0; int64_t separate = 0; int64_t reads_separate = 0; int64_t sums = 0; int64_t norms = 0; } hc_streams;

    // GGML_CUDA_GDP_INPUTS=1, GGML_CUDA_GDP_OUTPUT=1 and GGML_CUDA_GDP_CONCAT=1 (gdp-step.cuh), counted the same way
    struct { int64_t inputs = 0; int64_t inputs_separate = 0; int64_t output = 0; int64_t output_packed = 0; int64_t output_separate = 0; int64_t concats = 0; } gdp;

    bool region_active = false; // the node being queued stands in a region of several streams

    ggml_cuda_experts_at experts_at;
    int                  mm_id_join   = 0; // "ggml_backend_mm_id_join": up to so many MUL_MAT_ID with the same experts, one after the other, run as one
    int64_t              mm_id_joined = 0; // the launches that did
    int64_t              mm_id_reused = 0; // of them, those that read the packed activations of the one before
    int64_t              n_graphs     = 0; // graph computations so far
    ggml_cuda_mm_id_packed mm_id_packed;

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }

    // GGML_CUDA_POOL_CROSS_FLUSH (pool-peers.h): held for the whole graph compute while the switch is on, so another
    // context that runs out of memory flushes the idle cached buffers of this one only while it is idle
    std::mutex cross_flush_mutex;
    bool       cross_flush_registered = false;

    bool   peer_try_lock() { return cross_flush_mutex.try_lock(); }
    void   peer_unlock()   { cross_flush_mutex.unlock(); }
    size_t peer_flush(int device);
};

// Cache-owned buffer for src1 in q8_1 `layout` (nullptr if not cacheable); *hit: it already holds src1, skip quantizing.
static inline void * ggml_cuda_src1_cache_get(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int layout, size_t nbytes, bool * hit) {
    ggml_cuda_src1_cache & c = ctx.src1_cache;
    *hit = false;
    if (!c.enabled || !ggml_is_contiguous(src1) || src1->type != GGML_TYPE_F32) {
        return nullptr;
    }
    if (c.src1 == src1 && c.data == src1->data && c.layout == layout && c.size >= nbytes && c.pool == &ctx.pool() &&
            memcmp(c.ne, src1->ne, sizeof(c.ne)) == 0 && memcmp(c.nb, src1->nb, sizeof(c.nb)) == 0) {
        *hit = true;
        c.n_hit++;
        return c.ptr;
    }
    c.release();
    c.pool   = &ctx.pool();
    c.ptr    = c.pool->alloc(nbytes, &c.size);
    c.src1   = src1;
    c.data   = src1->data;
    c.layout = layout;
    memcpy(c.ne, src1->ne, sizeof(c.ne));
    memcpy(c.nb, src1->nb, sizeof(c.nb));
    c.n_miss++;
    return c.ptr;
}

// Cache-owned q8_1 (layout 0) buffer that the running node fills together with its F32 output, for the mat-vec that reads
// that output as c.produce (nullptr if none). The entry stays valid until a later node overwrites the output.
static inline void * ggml_cuda_src1_cache_put(ggml_backend_cuda_context & ctx, const ggml_tensor * out, int64_t * ne10) {
    ggml_cuda_src1_cache & c = ctx.src1_cache;
    const ggml_tensor * src1 = c.produce;
    if (!src1 || src1->data != out->data || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
            ggml_nbytes(src1) != ggml_nbytes(out)) {
        return nullptr;
    }
    c.release();
    c.pool   = &ctx.pool();
    c.ptr    = c.pool->alloc(ggml_nrows(src1)*GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING)/QK8_1*sizeof(block_q8_1), &c.size);
    c.src1   = src1;
    c.data   = src1->data;
    c.layout = 0;
    c.fresh  = true;
    memcpy(c.ne, src1->ne, sizeof(c.ne));
    memcpy(c.nb, src1->nb, sizeof(c.nb));
    c.produce = nullptr;
    *ne10 = src1->ne[0];
    return c.ptr;
}

// The q8_1 (layout 0) copy of src1 if its producer or an earlier reader left it in the cache, for a reader that does not fill the cache itself
static inline const void * ggml_cuda_src1_cache_peek(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    const ggml_cuda_src1_cache & c = ctx.src1_cache;
    const bool hit = c.src1 == src1 && c.ptr != nullptr && c.data == src1->data && c.layout == 0 && c.pool == &ctx.pool() &&
        memcmp(c.ne, src1->ne, sizeof(c.ne)) == 0 && memcmp(c.nb, src1->nb, sizeof(c.nb)) == 0;
    return hit ? c.ptr : nullptr;
}

// GGML_CUDA_Q8_1_ONCE: the place for the q8_1 rows of out, whose kernel is about to be launched (nullptr: do not write them), and the rows
// that the producer of src1 wrote (nullptr: none), see mmvq.cu
bool         ggml_cuda_q8_1_once_enabled();
// GGML_CUDA_JOIN_PROMPTS=1 (default off): GGML_CUDA_HC_STREAMS, GGML_CUDA_GDP_INPUTS and GGML_CUDA_GDP_OUTPUT also act in prompt batches, which need a
// larger compute buffer then
static inline bool ggml_cuda_join_prompts_enabled() {
    static const bool enabled = [] { const char * env = getenv("GGML_CUDA_JOIN_PROMPTS"); return env != nullptr && atoi(env) != 0; }();
    return enabled;
}
void       * ggml_cuda_q8_1_once_put(ggml_backend_cuda_context & ctx, const ggml_tensor * out);
const void * ggml_cuda_q8_1_once_get(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1);

// The src1 whose q8_1 copy node i of cgraph writes into the src1 cache when it is a unary op (or starts a chain
// of GGML_CUDA_SOFTCAP_RELU_SQR) read by a mat-vec, see mmvq.cu
const ggml_tensor * ggml_cuda_q8_1_producer_reader(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i);
