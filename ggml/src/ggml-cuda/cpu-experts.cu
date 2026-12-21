// SPDX-License-Identifier: AGPL-3.0-only
#include "cpu-experts.cuh"
#include "ggml-cpu-experts.h"
#include "moe-cache.cuh"

#include <atomic>
#include <cstdlib>

// send: ggml_internal_cpu_experts_send(cur, lookup[, banks]) -> I32 [2 + n_ids] = the sequence number of the job (0: no CPU
//   slot, no job), then a copy of the slots (the first plane of lookup), for the device's experts: reading them from here orders
//   those experts after this op
//   cur    F32 [n_embd, n_tokens] (any row stride), lookup I32 with the CPU plane (expert or -1 per slot) at element cpu_off
//   banks: the banks of a lookup that left its fetch to this op, which launches it after the job, so that the copy of the
//   copied misses overlaps with the host's experts
//   op params: mailbox address (2), layer handle, n_ids_max, n_tokens_max, cpu_off, then with banks the address of their host
//   addresses (2)
// recv: ggml_internal_cpu_experts_recv(experts, send, lookup) -> F32 like experts [n_embd, n_ids, n_tokens]
//   the experts of the device plus, for each CPU slot, the row the host wrote; waits for the host before reading
//   op params: mailbox address (2), (unused), n_ids_max, n_tokens_max, cpu_off
// The mailbox is pinned host memory, read and written at its host address. The device raises req_seq with a release store
// after the job, the host raises done_seq with a release store after the rows, and recv reads them after an acquire load.

// GGML_HIP_CPU_EXPERTS=1 (HIP only, default off, read once): the ops below on HIP. The mailbox must then be fine-grained (coherent)
// host memory, which the HIP backend hands out through "ggml_backend_host_alloc_coherent" only while the switch is on.
bool ggml_cuda_cpu_experts_enabled() {
#if defined(GGML_USE_HIP)
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_CPU_EXPERTS");
        const bool v = e != nullptr && atoi(e) > 0;
        if (v) {
            GGML_LOG_INFO("%s: GGML_HIP_CPU_EXPERTS=1: CPU expert send / receive and the CPU-share device lookup run on HIP\n", __func__);
        }
        return v;
    }();
    return on;
#elif defined(GGML_USE_MUSA)
    return false;
#else
    return true;
#endif
}

#if !defined(GGML_USE_MUSA)

#define CUDA_CPU_EXPERTS_BLOCK 256

// HIP: system-scope atomics on the fine-grained mailbox (the AMDGPU memory model makes them coherent with the host over PCIe)
static __device__ __forceinline__ void cpx_store_release_sys(int64_t * p, int64_t v) {
#if defined(GGML_USE_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#elif __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence_system();
    *(volatile int64_t *) p = v;
#endif
}

static __device__ __forceinline__ int64_t cpx_load_acquire_sys(const int64_t * p) {
    int64_t v;
#if defined(GGML_USE_HIP)
    v = __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#elif __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.s64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
    v = *(const volatile int64_t *) p;
    __threadfence_system();
#endif
    return v;
}

// a row the host wrote after the acquire above: read past the device caches
static __device__ __forceinline__ float cpx_load_host_row(const float * p) {
#if defined(GGML_USE_HIP)
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return __ldcv(p);
#endif
}

static __device__ __forceinline__ void cpx_backoff() {
#if defined(GGML_USE_HIP)
    __builtin_amdgcn_s_sleep(2);
#elif __CUDA_ARCH__ >= 700
    __nanosleep(100);
#endif
}

static __global__ void cpu_experts_send(
        const char * __restrict__ x, const int64_t x_nb1, const int32_t * __restrict__ cpu, char * mb, int64_t * seq_out,
        const int n_embd, const int n_ids, const int n_tokens, const int layer, const size_t off_ids, const size_t off_x,
        const int32_t * __restrict__ slots, int32_t * __restrict__ slots_out) {
    __shared__ int any;
    const int tid = threadIdx.x;
    if (tid == 0) {
        any = 0;
    }
    __syncthreads();
    for (int i = tid; i < n_ids*n_tokens; i += blockDim.x) {
        if (cpu[i] >= 0) {
            any = 1;
        }
        slots_out[i] = slots[i];
    }
    __syncthreads();
    if (!any) {
        if (tid == 0) {
            *seq_out = 0;
        }
        return;
    }
    int32_t * mids = (int32_t *) (mb + off_ids);
    for (int i = tid; i < n_ids*n_tokens; i += blockDim.x) {
        mids[i] = cpu[i];
    }
    float * mx = (float *) (mb + off_x);
    for (int t = 0; t < n_tokens; ++t) {
        const float * xt = (const float *) (x + t*x_nb1);
        for (int i = tid; i < n_embd; i += blockDim.x) {
            mx[(int64_t) t*n_embd + i] = xt[i];
        }
    }
    if (tid == 0) {
        *(int32_t *) (mb + GGML_CPU_EXPERT_MB_LAYER)    = layer;
        *(int32_t *) (mb + GGML_CPU_EXPERT_MB_N_TOKENS) = n_tokens;
        *(int32_t *) (mb + GGML_CPU_EXPERT_MB_N_IDS)    = n_ids;
    }
    // every thread makes its writes visible to the host before the request is raised
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        int64_t * dev_seq = (int64_t *) (mb + GGML_CPU_EXPERT_MB_DEV_SEQ);
        const int64_t seq = *(volatile int64_t *) dev_seq + 1;
        *(volatile int64_t *) dev_seq = seq;
        cpx_store_release_sys((int64_t *) (mb + GGML_CPU_EXPERT_MB_REQ_SEQ), seq);
        *seq_out = seq;
    }
}

// one block per token
static __global__ void cpu_experts_recv(
        const float * __restrict__ src, float * __restrict__ dst, const int32_t * __restrict__ cpu, const char * mb, const int64_t * __restrict__ seq_in,
        const int n_embd, const int n_ids, const int64_t s1, const int64_t s2, const int64_t d1, const int64_t d2, const size_t off_y) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t seq = *seq_in;
    if (seq > 0) {
        if (tid == 0) {
            const int64_t * done = (const int64_t *) (mb + GGML_CPU_EXPERT_MB_DONE_SEQ);
            while (cpx_load_acquire_sys(done) < seq) {
                cpx_backoff();
            }
        }
        __syncthreads();
    }
    const float * y = (const float *) (mb + off_y);
    for (int k = 0; k < n_ids; ++k) {
        const float * s = src + t*s2 + k*s1;
        float       * d = dst + t*d2 + k*d1;
        const bool on_cpu = seq > 0 && cpu[t*n_ids + k] >= 0;
        const float * yk = y + ((int64_t) t*n_ids + k)*n_embd;
        for (int i = tid; i < n_embd; i += blockDim.x) {
            d[i] = on_cpu ? s[i] + cpx_load_host_row(yk + i) : s[i];
        }
    }
}

static int64_t cpx_op_addr(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 0], sizeof(addr));
    return addr;
}

bool ggml_cuda_internal_cpu_experts_send_supported(const ggml_tensor * op) {
    if (!ggml_cuda_cpu_experts_enabled()) {
        return false;
    }
    const ggml_tensor * x  = op->src[0];
    const ggml_tensor * lk = op->src[1];
    const int n_ids_max = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
    const int n_tok_max = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
    const int64_t n_tokens = x != nullptr ? ggml_nrows(x) : 0;
    if (x == nullptr || lk == nullptr || cpx_op_addr(op) == 0 || x->type != GGML_TYPE_F32 || lk->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 ||
            ggml_nelements(op) != 2 + lk->ne[0]*n_tokens || !ggml_is_contiguous(op)) {
        return false;
    }
    int n_banks = 0;
    while (n_banks < 4 && 2 + n_banks < GGML_MAX_SRC && op->src[2 + n_banks] != nullptr) {
        n_banks++;
    }
    const void * const * host;
    memcpy(&host, &op->op_params[GGML_INTERNAL_OP_PARAMS + 6], sizeof(host));
    if ((n_banks > 0) != (host != nullptr)) {
        return false;
    }
    // rows of n_embd floats, one per token
    return x->nb[0] == sizeof(float) && (x->ne[2] == 1 || x->nb[2] == x->ne[1]*x->nb[1]) && x->ne[3] == 1 &&
        n_tokens <= n_tok_max && lk->ne[0] <= n_ids_max && ggml_is_contiguous(lk);
}

void ggml_cuda_internal_cpu_experts_send(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x  = dst->src[0];
    const ggml_tensor * lk = dst->src[1];
    char * mb = (char *) cpx_op_addr(dst);
    const int layer     = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int n_ids_max = dst->op_params[GGML_INTERNAL_OP_PARAMS + 3];
    const int n_tok_max = dst->op_params[GGML_INTERNAL_OP_PARAMS + 4];
    const int cpu_off   = dst->op_params[GGML_INTERNAL_OP_PARAMS + 5];
    const int n_embd    = (int) x->ne[0];
    const int n_tokens  = (int) ggml_nrows(x);
    const int n_ids     = (int) lk->ne[0];
#if defined(GGML_USE_HIP)
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: GGML_HIP_CPU_EXPERTS: CPU expert send engaged (mailbox %p, %d ids x %d tokens max)\n", __func__, (void *) mb, n_ids_max, n_tok_max);
    }
#endif
    cpu_experts_send<<<1, CUDA_CPU_EXPERTS_BLOCK, 0, ctx.stream()>>>(
        (const char *) x->data, x->nb[1], (const int32_t *) lk->data + cpu_off, mb, (int64_t *) dst->data,
        n_embd, n_ids, n_tokens, layer, ggml_cpu_expert_mb_ids(n_embd, n_ids_max, n_tok_max), ggml_cpu_expert_mb_x(n_embd, n_ids_max, n_tok_max),
        (const int32_t *) lk->data, (int32_t *) dst->data + 2);
    CUDA_CHECK(cudaGetLastError());

    // the deferred fetch of the lookup: after the job is raised, so that it runs while the host computes
    int n_banks = 0;
    while (n_banks < 4 && 2 + n_banks < GGML_MAX_SRC && dst->src[2 + n_banks] != nullptr) {
        n_banks++;
    }
    if (n_banks > 0) {
        const void * const * host;
        memcpy(&host, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 6], sizeof(host));
        ggml_cuda_moe_cache_fetch_launch(ctx.stream(), (const int32_t *) lk->data, (int) (lk->ne[0]*((lk->ne[1] - 1)/4)), (int) lk->ne[0], dst->src + 2,
            host, n_banks);
    }
}

bool ggml_cuda_internal_cpu_experts_recv_supported(const ggml_tensor * op) {
    if (!ggml_cuda_cpu_experts_enabled()) {
        return false;
    }
    const ggml_tensor * e  = op->src[0];
    const ggml_tensor * sq = op->src[1];
    const ggml_tensor * lk = op->src[2];
    const int n_ids_max = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
    const int n_tok_max = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
    if (e == nullptr || sq == nullptr || lk == nullptr || cpx_op_addr(op) == 0 || e->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
            sq->type != GGML_TYPE_I32 || ggml_nelements(sq) < 2 || lk->type != GGML_TYPE_I32 || !ggml_are_same_shape(e, op)) {
        return false;
    }
    return e->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) && e->ne[3] == 1 && e->ne[1] <= n_ids_max && e->ne[2] <= n_tok_max &&
        e->ne[1] == lk->ne[0] && ggml_is_contiguous(lk);
}

void ggml_cuda_internal_cpu_experts_recv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * e  = dst->src[0];
    const ggml_tensor * sq = dst->src[1];
    const ggml_tensor * lk = dst->src[2];
    const char * mb = (const char *) cpx_op_addr(dst);
    const int n_ids_max = dst->op_params[GGML_INTERNAL_OP_PARAMS + 3];
    const int n_tok_max = dst->op_params[GGML_INTERNAL_OP_PARAMS + 4];
    const int cpu_off   = dst->op_params[GGML_INTERNAL_OP_PARAMS + 5];
    const int n_embd    = (int) e->ne[0];
    const int n_ids     = (int) e->ne[1];
    const int n_tokens  = (int) e->ne[2];
    if (n_tokens == 0) {
        return;
    }
    cpu_experts_recv<<<n_tokens, CUDA_CPU_EXPERTS_BLOCK, 0, ctx.stream()>>>(
        (const float *) e->data, (float *) dst->data, (const int32_t *) lk->data + cpu_off, mb, (const int64_t *) sq->data,
        n_embd, n_ids, e->nb[1]/sizeof(float), e->nb[2]/sizeof(float), dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float),
        ggml_cpu_expert_mb_y(n_embd, n_ids_max, n_tok_max));
    CUDA_CHECK(cudaGetLastError());
}

#else

bool ggml_cuda_internal_cpu_experts_send_supported(const ggml_tensor * op) { GGML_UNUSED(op); return false; }
void ggml_cuda_internal_cpu_experts_send(ggml_backend_cuda_context & ctx, ggml_tensor * dst) { GGML_UNUSED_VARS(ctx, dst); GGML_ABORT("not supported"); }
bool ggml_cuda_internal_cpu_experts_recv_supported(const ggml_tensor * op) { GGML_UNUSED(op); return false; }
void ggml_cuda_internal_cpu_experts_recv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) { GGML_UNUSED_VARS(ctx, dst); GGML_ABORT("not supported"); }

#endif
