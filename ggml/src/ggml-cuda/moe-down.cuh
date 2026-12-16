// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
#pragma once

#include "moe-down-plan.cuh"

// A fork point of a concurrent region (and, with the shared expert side
// stream, of that stream) ends the match. fork_at() covers both when present.
template <typename S>
static auto moe_down_fork(S & sc, const ggml_tensor * node, int) -> decltype(sc.fork_at(node) != nullptr) {
    return sc.fork_at(node) != nullptr;
}
template <typename S>
static bool moe_down_fork(S & sc, const ggml_tensor * node, long) {
    return sc.concurrent_events.count(node) != 0;
}

// The lookup lists each missed expert and its destination once. Walk only
// that list, with a bounded grid so a second kernel can run beside the copy.
static __global__ void moe_down_fetch(const int32_t * __restrict__ info, int n_ids,
                                      const int4 * __restrict__ src, int4 * __restrict__ dst, int stride) {
    const int n = info[n_ids];
    const int32_t * experts = info + n_ids + 8;
    const int32_t * slots   = experts + n_ids;
    for (int m = 0; m < n; ++m) {
        const int4 * s = src + (int64_t) experts[m]*stride;
        int4 * d = dst + (int64_t) slots[m]*stride;
        // Keep several independent mapped loads in flight per warp.
        const int step = gridDim.x*blockDim.x;
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        for (; i + 3*step < stride; i += 4*step) {
            int4 v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = s[i + j*step];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                d[i + j*step] = v[j];
            }
        }
        for (; i < stride; i += step) {
            d[i] = s[i];
        }
    }
}

static int ggml_cuda_moe_down_start(ggml_backend_cuda_context & ctx, ggml_tensor ** nodes, int n,
                                    const ggml_cuda_concurrent_event * region) {
    static const int mode = [] {
        const char * v = getenv("GGML_CUDA_MOE_DOWN_OVERLAP");
        return v && strcmp(v, "1") == 0 ? 1 : v && strcmp(v, "serial") == 0 ? 2 : 0;
    }();
    if (!mode || ggml_cuda_info().device_count != 1 || ctx.curr_stream_no != 0 ||
            ggml_cuda_internal_async_open(ctx)) {
        return -1;
    }
    const int join = ggml_moe_down_join(nodes, std::min(n, 16));
    if (join < 0) {
        return -1;
    }

    // No fork, stream switch or concurrent join up to and including down.
    for (int j = 0; j <= join + 1; ++j) {
        if (moe_down_fork(ctx.stream_context(), nodes[j], 0)) {
            return -1;
        }
        if (region) {
            const auto it = region->stream_mapping.find(nodes[j]);
            if (region->join_node == nodes[j] || (it != region->stream_mapping.end() && it->second != 0)) {
                return -1;
            }
        }
    }

    const ggml_tensor * op = nodes[0];
    const ggml_tensor * bank = op->src[5];
    const int4 * host;
    memcpy(&host, op->op_params + 2 + 2*2, sizeof(host));
    if (!host || (((uintptr_t) host | (uintptr_t) bank->data | bank->nb[2]) % sizeof(int4)) != 0) {
        return -1;
    }

    // Use the existing lookup and CLOCK update exactly once. The private
    // descriptor limits the ordinary blocking transfer to gate and up.
    ggml_tensor first = *op;
    first.op_params[1] = 2;
    ggml_cuda_op_moe_cache_lookup(ctx, &first);

    // The serial control measures the smaller grid without side-stream overlap.
    auto copy = [&](cudaStream_t stream) {
        moe_down_fetch<<<8, 256, 0, stream>>>((const int32_t *) op->data, (int) ggml_nelements(op->src[0]),
                                              host, (int4 *) bank->data, (int) (bank->nb[2]/sizeof(int4)));
        CUDA_CHECK(cudaGetLastError());
    };
    if (mode == 2) {
        copy(ctx.stream());
        return 0;
    }

    // Same lifetime and stream/event ownership as the other cache fills.
    auto & as = *ctx.internal_async;
    if (!as.streams[0]) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&as.streams[0], cudaStreamNonBlocking));
    }
    if (!as.event) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event, ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(as.streams[0], as.event, 0));
    copy(as.streams[0]);
    CUDA_CHECK(cudaEventRecord(as.event, as.streams[0]));
    return join;
}
