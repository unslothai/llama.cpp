// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"

#include <atomic>
#include <memory>
#include <utility>
#include <vector>

// internal ops (custom ops without a function, see ggml_custom_4d)

bool ggml_cuda_internal_op_supported(const ggml_tensor * op);

// false if the node is not an internal op of this backend
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// internal ops that run on side streams next to the nodes after them, per backend context
struct ggml_cuda_internal_async {
    cudaStream_t streams[5] = {};
    cudaEvent_t  event      = nullptr;
    cudaEvent_t  event_call = nullptr; // the arguments of the last host call are in host memory

    std::vector<const ggml_tensor *> fills; // copies that did not join yet, in turn on the first streams
    std::vector<const ggml_tensor *> books; // book ops that did not join yet, on the stream after them
    std::vector<const ggml_tensor *> calls; // host calls that did not join yet, on the last stream

    // a host call waits on a thread of the CUDA runtime until a thread of the application has called its function:
    // the thread that queues the graph, or the one that waits for the backend (see ggml_cuda_internal_async_serve)
    struct host_request {
        ggml_cuda_internal_async * as;
        void (*fn)(void *);
        void * user;
        std::atomic<int64_t> n_served{0};
    };
    std::vector<std::unique_ptr<host_request>>      requests; // of all the host calls of the context, the captured graphs keep them
    std::atomic<host_request *>                     pending{nullptr};
    std::vector<std::pair<host_request *, int64_t>> waits;    // of calls: n_served of the request after the call, -1 if the call is captured

#if defined(GGML_USE_HIP)
    std::atomic<bool> hip_active{false}; // the stream may have host calls that did not run yet
#endif

    std::shared_ptr<struct ggml_cuda_host_mailbox> mailbox; // the host calls without a host function of the runtime (GGML_CUDA_HOST_MAILBOX=0: off)
    bool mailbox_failed = false;

    ~ggml_cuda_internal_async();
};

#if defined(GGML_USE_HIP)
// GGML_HIP_CPU_EXPERTS=1 (default off, read once): the MoE cache lookup within the graph and its host calls
bool ggml_cuda_cpu_experts_enabled();

// fine-grained host memory for the host calls, a thread of the backend serves the calls until it is freed
void * ggml_cuda_hip_alloc_coherent(size_t size, void ** dev_ptr);
void   ggml_cuda_hip_free_coherent(void * ptr);

// the stream is idle: no host call is left
void ggml_cuda_internal_async_idle(ggml_backend_cuda_context & ctx);
#endif

// mailbox: a graph with host calls is about to run / the stream is idle
void ggml_cuda_internal_mailbox_begin(ggml_backend_cuda_context & ctx);
void ggml_cuda_internal_mailbox_end(ggml_backend_cuda_context & ctx);

// true while such an op did not join, a CUDA graph capture cannot end before
bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx);

// before a node is computed: its stream waits for the side ops that the node depends on, for all of them if node is NULL
void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// true if the node reads the result of a side op that did not join yet
bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// before the backend waits for its stream: call the functions of the host calls of the stream, until it is idle
void ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx);

// before a copy between the device and host memory on the stream: a copy with pageable memory returns only when the stream got there,
// so the calling thread has to call the functions of the host calls first, or each of them runs after its time is up
void ggml_cuda_internal_async_serve_copy(ggml_backend_cuda_context & ctx, const void * host);
