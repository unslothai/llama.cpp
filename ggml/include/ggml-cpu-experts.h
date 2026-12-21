// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// CPU expert pool: persistent CPU workers that compute the MoE experts a device leaves to the host, while the device keeps running.
//
// A device and the pool share a mailbox in pinned host memory that both can read and write. For one MoE layer of a small batch:
//   1. the device writes the job (the layer, the input rows and the slots whose experts the CPU computes), then raises req_seq
//   2. the workers, which poll req_seq, compute those experts (gate/up, GLU, down) and write their output rows, then raise done_seq
//   3. the device, which meanwhile computes the other experts, waits for done_seq and adds the rows of the CPU
// There is no host round trip and no graph split: the device side is two small kernels and works within a captured graph.
//
// The pool is reached through the CPU backend registry: ggml_backend_reg_get_proc_address(cpu_reg, "ggml_cpu_expert_pool_api")
// returns a ggml_cpu_expert_pool_api_t, which returns the function table below (or NULL if the version differs).

#include "ggml.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_CPU_EXPERT_POOL_VERSION 2

// the experts of one MoE layer in host memory (the tensors are read through their data pointers)
struct ggml_cpu_expert_layer {
    const struct ggml_tensor * gate;    // [n_embd, n_ff,   n_expert], or NULL with gate_up
    const struct ggml_tensor * up;      // [n_embd, n_ff,   n_expert], or NULL with gate_up
    const struct ggml_tensor * gate_up; // [n_embd, 2*n_ff, n_expert] (gate rows first), or NULL
    const struct ggml_tensor * down;    // [n_ff,   n_embd, n_expert]
    int32_t                    glu_op;  // enum ggml_glu_op: GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU or GGML_GLU_OP_SWIGLU_CLAMP, or GGML_CPU_EXPERT_ACT_RELU_SQR
    float                      act_limit; // GGML_CPU_EXPERT_ACT_RELU_SQR: > 0 clamps the up output to limit*tanh(x/limit) before the relu
                                          // GGML_GLU_OP_SWIGLU_CLAMP: the limit of ggml_swiglu_clamp (> 0): min(gate, limit), clamp(up, -limit, limit)
};

// glu_op of ungated experts (up, relu(x)^2, down; gate and gate_up NULL), e.g. NemoChonk. The rows of a layer are the width of its
// experts (gate/up ne[0] = down ne[1]), which is the n_embd of the channel: for a latent MoE that is the latent size, not the model's.
#define GGML_CPU_EXPERT_ACT_RELU_SQR 1000

// mailbox layout (offsets in bytes); the header has one cache line per writer
#define GGML_CPU_EXPERT_MB_REQ_SEQ   0   // int64, written by the device after the job
#define GGML_CPU_EXPERT_MB_LAYER     8   // int32, layer handle of the channel
#define GGML_CPU_EXPERT_MB_N_TOKENS  12  // int32
#define GGML_CPU_EXPERT_MB_N_IDS     16  // int32, slots per token (n_expert_used)
#define GGML_CPU_EXPERT_MB_DONE_SEQ  64  // int64, written by the pool after the output
#define GGML_CPU_EXPERT_MB_DEV_SEQ   128 // int64, the device's own counter
#define GGML_CPU_EXPERT_MB_HDR       192

static inline size_t ggml_cpu_expert_mb_pad(size_t x) { return (x + 63) & ~(size_t) 63; }

// int32 [n_ids_max, n_tokens_max]: expert of each slot that the CPU computes, -1 for the others (row stride n_ids of the job)
static inline size_t ggml_cpu_expert_mb_ids(int64_t n_embd, int32_t n_ids_max, int32_t n_tokens_max) {
    (void) n_embd; (void) n_ids_max; (void) n_tokens_max;
    return GGML_CPU_EXPERT_MB_HDR;
}
// float [n_embd, n_tokens_max]: the input rows
static inline size_t ggml_cpu_expert_mb_x(int64_t n_embd, int32_t n_ids_max, int32_t n_tokens_max) {
    return ggml_cpu_expert_mb_pad(ggml_cpu_expert_mb_ids(n_embd, n_ids_max, n_tokens_max) + sizeof(int32_t)*(size_t) n_ids_max*n_tokens_max);
}
// float [n_embd, n_ids, n_tokens]: the output row of each CPU slot (the rows of the other slots are not written)
static inline size_t ggml_cpu_expert_mb_y(int64_t n_embd, int32_t n_ids_max, int32_t n_tokens_max) {
    return ggml_cpu_expert_mb_pad(ggml_cpu_expert_mb_x(n_embd, n_ids_max, n_tokens_max) + sizeof(float)*(size_t) n_embd*n_tokens_max);
}
static inline size_t ggml_cpu_expert_mb_size(int64_t n_embd, int32_t n_ids_max, int32_t n_tokens_max) {
    return ggml_cpu_expert_mb_pad(ggml_cpu_expert_mb_y(n_embd, n_ids_max, n_tokens_max) + sizeof(float)*(size_t) n_embd*n_ids_max*n_tokens_max);
}

// GGML_CPU_EXPERT_PLAN=1 (default off): the default worker count. The workers spin and the kernel is DRAM bound, so they stay on the
// cores of the package (NUMA node) of the thread that acquires the pool (a remote package reads the experts over the interconnect),
// one per physical core but that thread's own, at most cap (past the memory system's width the per-layer barrier only waits for more
// threads), and within a container quota two CPUs stay free for the thread that feeds the device and the server / driver threads.
//   host_cores: physical cores of the host package in the affinity mask, the acquiring thread's own core included
//   quota:      CPUs the cgroup quota allows (0: none)
// Returns at least 1. Pure, so that tests can call it on mock topologies.
#define GGML_CPU_EXPERT_PLAN_CAP 32
static inline int ggml_cpu_expert_plan_workers(int host_cores, double quota, int cap) {
    int n = host_cores - 1;
    if (cap > 0 && n > cap) {
        n = cap;
    }
    if (quota > 0.0) {
        const int q = (int) quota - 2;
        if (n > q) {
            n = q;
        }
    }
    return n < 1 ? 1 : n;
}

struct ggml_cpu_expert_pool_stats {
    int64_t n_jobs;     // jobs served
    int64_t n_experts;  // (expert, token) pairs computed
    int64_t t_job_us;   // sum over jobs of the time from noticing the request to raising done_seq
    int64_t n_wake;     // jobs that found the workers past the spin window (polling or sleeping)
    int32_t n_threads;
};

typedef struct ggml_cpu_expert_pool ggml_cpu_expert_pool;

struct ggml_cpu_expert_pool_i {
    int32_t version;
    // the process-wide pool, created by the first call with n_threads workers (0: the default), reference counted
    ggml_cpu_expert_pool * (*acquire)(int32_t n_threads);
    void                   (*release)(ggml_cpu_expert_pool * pool);
    // a mailbox of mailbox_size >= ggml_cpu_expert_mb_size(...) bytes, zeroed by the caller; returns a channel id or -1
    int32_t (*add_channel)(ggml_cpu_expert_pool * pool, void * mailbox, size_t mailbox_size, int64_t n_embd, int32_t n_ids_max, int32_t n_tokens_max);
    // the layers of a channel, the job names them by the returned handle (-1: not supported, the caller keeps its own path)
    int32_t (*add_layer)(ggml_cpu_expert_pool * pool, int32_t channel, const struct ggml_cpu_expert_layer * layer);
    // no job of the channel may be in flight
    void    (*remove_channel)(ggml_cpu_expert_pool * pool, int32_t channel);
    // the device is about to run jobs: the workers poll without sleeping for a while
    void    (*kick)(ggml_cpu_expert_pool * pool);
    void    (*get_stats)(ggml_cpu_expert_pool * pool, struct ggml_cpu_expert_pool_stats * stats);
};

typedef const struct ggml_cpu_expert_pool_i * (*ggml_cpu_expert_pool_api_t)(int32_t version);

#ifdef __cplusplus
}
#endif
