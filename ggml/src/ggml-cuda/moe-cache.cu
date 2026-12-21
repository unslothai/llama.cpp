// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

#include "moe-cache.cuh"
#include "cpu-experts.cuh"
#include <cstring>

// device-side lookup of the MoE expert cache, see ggml_moe_cache_lookup and llama-moe-cache.cpp
//
// state: [0] CLOCK hand, [1] epoch (one per lookup), [2..3] hits, [4..5] misses, [6..7] unused, then key_of, ref and pin [n_slots]
// key_of: il*n_expert + expert (-1 if empty); ref: CLOCK reference bits; pin: epoch of the last lookup using the slot (that lookup does not evict it)
// dst:   slots[n_ids], then a row starting with the number of copied experts, then their experts[n_ids] and slots[n_ids]
// with a CPU share (the internal op ggml_internal_moe_cache_lookup_cpu): state [6] counts the filled slots, [7] carries the fraction
// of a copy (1/65536); once every slot is filled, only a share of the misses is copied (the first ones), the others are left to the
// CPU: their slot is -1 and dst has a fifth plane cpu[n_ids] with their expert (-1 for the other ids)

#define MOE_CACHE_HDR   8
#define MOE_CACHE_LANES 32

// the lookup runs in a single block of 32 threads, so a block barrier is a barrier of the warp (also with 64-wide wavefronts)
static __device__ __forceinline__ unsigned moe_cache_ballot(const bool p) {
#if defined(GGML_USE_HIP)
    return (unsigned) __ballot(p);
#else
    return __ballot_sync(0xffffffffu, p);
#endif
}

// ids out of range (never produced by the router) are read as expert 0
static __device__ __forceinline__ int32_t moe_cache_id(const int32_t * ids, const int i, const int n_expert) {
    const int32_t e = ids[i];
    return (uint32_t) e < (uint32_t) n_expert ? e : 0;
}

static __global__ void moe_cache_assign(
        const int32_t * __restrict__ ids, int32_t * __restrict__ map, int32_t * __restrict__ state, int32_t * __restrict__ dst,
        const int cpu_q,
        const int n_ids, const int ne0, const int n_expert, const int il, const int n_slots) {
    extern __shared__ int32_t smem[];
    int32_t * miss_e = smem;         // [n_ids] missing experts, in the order of their first use
    int32_t * victim = smem + n_ids; // [n_ids] slots given to them

    const int lane = threadIdx.x;

    int32_t * key_of = state + MOE_CACHE_HDR;
    int32_t * ref    = key_of + n_slots;
    int32_t * pin    = ref + n_slots;
    int32_t * row    = map + (int64_t) il*n_expert;

    int32_t * slots  = dst;
    int32_t * n_fill = dst + n_ids;
    int32_t * fill_e = dst + n_ids + ne0;
    int32_t * fill_s = fill_e + n_ids;
    int32_t * cpu    = fill_s + n_ids; // with cpu_q >= 0

    uint32_t epoch = (uint32_t) state[1] + 1;
    if (epoch == 0) {
        // wrapped around: no slot may look pinned by this lookup
        for (int s = lane; s < n_slots; s += MOE_CACHE_LANES) {
            pin[s] = 0;
        }
        epoch = 1;
    }
    __syncthreads();
    if (lane == 0) {
        state[1] = (int32_t) epoch;
    }

    // hits: set the reference bit and pin the slot for this lookup
    int n_hit = 0;
    for (int i = lane; i < n_ids; i += MOE_CACHE_LANES) {
        const int32_t s = row[moe_cache_id(ids, i, n_expert)];
        slots[i] = s;
        if (s >= 0) {
            ref[s] = 1;
            if ((uint32_t) atomicExch(&pin[s], (int32_t) epoch) != epoch) {
                n_hit++;
            }
        }
    }
    __syncthreads();

    // misses: the first use of each missing expert claims it, in the order of the ids
    int n_miss = 0;
    for (int i0 = 0; i0 < n_ids; i0 += MOE_CACHE_LANES) {
        const int i = i0 + lane;
        const int32_t e = i < n_ids && slots[i] < 0 ? moe_cache_id(ids, i, n_expert) : -1;
        bool first = e >= 0;
        for (int k = 0; k < MOE_CACHE_LANES; ++k) {
            const int32_t ek = ggml_cuda_shfl(e, k, MOE_CACHE_LANES);
            if (k < lane && ek == e) {
                first = false;
            }
        }
        // a previous group of ids may have claimed it already
        first = first && row[e] == -1;
        const unsigned m = moe_cache_ballot(first);
        if (first) {
            row[e] = -2;
            miss_e[n_miss + __popc(m & ((1u << lane) - 1))] = e;
        }
        n_miss += __popc(m);
        __syncthreads();
    }

    // with a CPU share, once the cache is full only the first n_copy misses are copied, the others are released for the CPU:
    // from here on n_miss counts the copied misses, n_miss_all all of them (for the counters)
    const int n_miss_all = n_miss;
    if (cpu_q >= 0 && state[6] >= n_slots) {
        const uint32_t acc = (uint32_t) state[7] + (uint32_t) (65536 - cpu_q)*(uint32_t) n_miss;
        const int n_copy = min(n_miss, (int) (acc >> 16));
        __syncthreads();
        if (lane == 0) {
            state[7] = (int32_t) (acc & 0xffff);
        }
        for (int j = n_copy + lane; j < n_miss; j += MOE_CACHE_LANES) {
            row[miss_e[j]] = -1;
        }
        n_miss = n_copy;
        __syncthreads();
    }

    // victims: CLOCK sweep, 32 slots at a time, the slots used by this lookup are skipped
    // there are enough unpinned slots because the number of distinct ids is at most the number of slots
    int h = state[0];
    const int width = min(MOE_CACHE_LANES, n_slots);
    int found = 0;
    while (found < n_miss) {
        const bool active = lane < width;
        const int  s      = active ? (h + lane < n_slots ? h + lane : h + lane - n_slots) : 0;
        const bool pinned = active && (uint32_t) pin[s] == epoch;
        const bool r      = active && ref[s] != 0;
        const bool elig   = active && !pinned && !r;

        const unsigned m    = moe_cache_ballot(elig);
        const int      need = n_miss - found;
        int      adv  = width;
        unsigned take = m;
        if (__popc(m) >= need) {
            unsigned mm = m;
            for (int k = 0; k < need - 1; ++k) {
                mm &= mm - 1;
            }
            const int last = __ffs(mm) - 1;
            adv  = last + 1;
            take = last == 31 ? m : m & ((2u << last) - 1);
        }
        if (lane < adv && r && !pinned) {
            ref[s] = 0;
        }
        if (take & (1u << lane)) {
            victim[found + __popc(take & ((1u << lane) - 1))] = s;
            pin[s] = (int32_t) epoch;
        }
        found += __popc(take);
        h += adv;
        if (h >= n_slots) {
            h -= n_slots;
        }
        __syncthreads();
    }

    // evict and insert
    int n_new = 0; // slots that were empty
    for (int j = lane; j < n_miss; j += MOE_CACHE_LANES) {
        const int32_t s   = victim[j];
        const int32_t e   = miss_e[j];
        const int32_t old = key_of[s];
        if (old >= 0) {
            map[old] = -1;
        } else {
            n_new++;
        }
        key_of[s] = il*n_expert + e;
        ref[s]    = 1;
        row[e]    = s;
        fill_e[j] = e;
        fill_s[j] = s;
    }
    __syncthreads();

    for (int i = lane; i < n_ids; i += MOE_CACHE_LANES) {
        if (slots[i] < 0) {
            slots[i] = row[moe_cache_id(ids, i, n_expert)];
        }
        if (cpu_q >= 0) {
            cpu[i] = slots[i] < 0 ? moe_cache_id(ids, i, n_expert) : -1;
        }
    }
    for (int off = MOE_CACHE_LANES/2; off > 0; off >>= 1) {
        n_new += ggml_cuda_shfl_xor(n_new, off, MOE_CACHE_LANES);
    }

    for (int off = MOE_CACHE_LANES/2; off > 0; off >>= 1) {
        n_hit += ggml_cuda_shfl_xor(n_hit, off, MOE_CACHE_LANES);
    }
    if (lane == 0) {
        state[0] = h;
        state[6] = min(n_slots, state[6] + n_new);
        *n_fill  = n_miss;
        n_miss   = n_miss_all;
        *(unsigned long long *) (state + 2) += (unsigned long long) n_hit;
        *(unsigned long long *) (state + 4) += (unsigned long long) n_miss;
    }
}

struct moe_cache_fetch_args {
    const char * src[4];
    char       * dst[4];
    int64_t      nb[4];
};

// copy the missing experts from (mapped) host memory to their slots
static __global__ void moe_cache_fetch(const int32_t * __restrict__ info, const int n_ids, const int ne0, const moe_cache_fetch_args args, const int64_t chunk) {
    const int32_t * n_fill = info + n_ids;
    const int32_t * fill_e = info + n_ids + ne0;
    const int32_t * fill_s = fill_e + n_ids;

    const int j = blockIdx.x;
    if (j >= *n_fill) {
        return;
    }
    const int     b   = blockIdx.y;
    const int64_t nb  = args.nb[b];
    const int64_t beg = blockIdx.z*chunk;
    if (beg >= nb) {
        return;
    }
    const int64_t end = min(beg + chunk, nb);

    const char * src = args.src[b] + fill_e[j]*nb;
    char       * dst = args.dst[b] + fill_s[j]*nb;

    if ((((uintptr_t) (src + beg)) | ((uintptr_t) (dst + beg)) | (uintptr_t) (end - beg)) % 16 == 0) {
        const int4 * s4 = (const int4 *) (src + beg);
        int4       * d4 = (int4 *) (dst + beg);
        const int64_t n = (end - beg)/16;
        constexpr int unroll = 4;
        int64_t i = threadIdx.x;
        for (; i + (unroll - 1)*blockDim.x < n; i += unroll*blockDim.x) {
            int4 v[unroll];
#pragma unroll
            for (int u = 0; u < unroll; ++u) {
                v[u] = s4[i + u*blockDim.x];
            }
#pragma unroll
            for (int u = 0; u < unroll; ++u) {
                d4[i + u*blockDim.x] = v[u];
            }
        }
        for (; i < n; i += blockDim.x) {
            d4[i] = s4[i];
        }
    } else {
        for (int64_t i = beg + threadIdx.x; i < end; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

// Few-token lookups (decode, speculative verify) usually miss zero to a few experts. The chunk grid
// above then schedules n_ids*n_banks*chunks blocks (hundreds) that mostly exit at once; this variant
// walks the copy list with a small fixed grid instead, every thread striding over all bytes.
static __global__ void moe_cache_fetch_compact(const int32_t * __restrict__ info, const int n_ids, const int ne0, const moe_cache_fetch_args args, const int n_banks) {
    const int n = info[n_ids];
    if (n <= 0) {
        return;
    }
    const int32_t * fill_e = info + n_ids + ne0;
    const int32_t * fill_s = fill_e + n_ids;

    const int64_t step = (int64_t) gridDim.x*blockDim.x;
    const int64_t tid  = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;

    for (int j = 0; j < n; ++j) {
        for (int b = 0; b < n_banks; ++b) {
            const int64_t nb  = args.nb[b];
            const char  * src = args.src[b] + fill_e[j]*nb;
            char        * dst = args.dst[b] + fill_s[j]*nb;

            if ((((uintptr_t) src) | ((uintptr_t) dst) | (uintptr_t) nb) % 16 == 0) {
                const int4 * s4 = (const int4 *) src;
                int4       * d4 = (int4 *) dst;
                const int64_t n4 = nb/16;
                int64_t i = tid;
                for (; i + 3*step < n4; i += 4*step) {
                    int4 v[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        v[u] = s4[i + u*step];
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        d4[i + u*step] = v[u];
                    }
                }
                for (; i < n4; i += step) {
                    d4[i] = s4[i];
                }
            } else {
                for (int64_t i = tid; i < nb; i += step) {
                    dst[i] = src[i];
                }
            }
        }
    }
}

// GGML_CUDA_MOE_COMPACT_FETCH=1: lookups of at most 64 ids use the small grid (GGML_CUDA_MOE_COMPACT_BLOCKS, default 16)
static int ggml_cuda_moe_compact_blocks() {
    static const int n_blocks = [] {
        const char * v = getenv("GGML_CUDA_MOE_COMPACT_FETCH");
        if (!v || strcmp(v, "1") != 0) {
            return 0;
        }
        const char * b = getenv("GGML_CUDA_MOE_COMPACT_BLOCKS");
        const int nb = b ? atoi(b) : 16;
        GGML_LOG_INFO("%s: MoE cache compact fetch for lookups of up to 64 ids, %d blocks\n", __func__, std::max(4, std::min(64, nb)));
        return std::max(4, std::min(64, nb));
    }();
    return n_blocks;
}

bool ggml_cuda_moe_cache_lookup_supported(const ggml_tensor * op) {
    const int n_banks = ggml_get_op_params_i32(op, 1);
    if (n_banks < 1 || n_banks > 4) {
        return false;
    }
    const int64_t n_ids = ggml_nelements(op->src[0]);
    return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32 && op->src[2]->type == GGML_TYPE_I32 &&
        n_ids <= 4096;
}

void ggml_cuda_moe_cache_fetch_launch(cudaStream_t stream, const int32_t * lk, const int n_ids, const int ne0, const ggml_tensor * const * banks,
        const void * const * host, const int n_banks) {
    if (n_ids == 0) {
        return;
    }
    moe_cache_fetch_args args = {};
    int64_t max_nb = 0;
    for (int b = 0; b < n_banks; ++b) {
        args.src[b] = (const char *) host[b];
        args.dst[b] = (char *) banks[b]->data;
        args.nb[b]  = banks[b]->nb[2];
        max_nb = std::max(max_nb, (int64_t) banks[b]->nb[2]);
    }
    const int64_t chunk = 64*1024;
    const dim3 grid(n_ids, n_banks, (unsigned) ((max_nb + chunk - 1)/chunk));
    moe_cache_fetch<<<grid, 256, 0, stream>>>(lk, n_ids, ne0, args, chunk);
    CUDA_CHECK(cudaGetLastError());
}

static void moe_cache_lookup_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int il, const int n_banks, const void * const * host, const int cpu_q,
        const bool fetch = true) {
    const ggml_tensor * ids   = dst->src[0];
    ggml_tensor       * map   = dst->src[1];
    ggml_tensor       * state = dst->src[2];

    const int n_ids    = (int) ggml_nelements(ids);
    const int ne0      = (int) ids->ne[0];
    const int n_expert = (int) map->ne[0];
    const int n_slots  = (int) ((ggml_nelements(state) - MOE_CACHE_HDR)/3);

    GGML_ASSERT(ggml_is_contiguous(ids) && ggml_is_contiguous(dst));

    if (n_ids == 0) {
        return; // for example the last layer of a ubatch without outputs
    }

    cudaStream_t stream = ctx.stream();

    moe_cache_assign<<<1, MOE_CACHE_LANES, 2*n_ids*sizeof(int32_t), stream>>>(
        (const int32_t *) ids->data, (int32_t *) map->data, (int32_t *) state->data, (int32_t *) dst->data,
        cpu_q,
        n_ids, ne0, n_expert, il, n_slots);
    CUDA_CHECK(cudaGetLastError());

    if (fetch) {
        ggml_cuda_moe_cache_fetch_launch(stream, (const int32_t *) dst->data, n_ids, ne0, dst->src + 3, host, n_banks);
    }
}

void ggml_cuda_op_moe_cache_lookup(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int il      = ggml_get_op_params_i32(dst, 0);
    const int n_banks = ggml_get_op_params_i32(dst, 1);

    // the assignment without a CPU share, then the copies of the misses
    moe_cache_lookup_impl(ctx, dst, il, n_banks, nullptr, -1, false);

    const int n_ids = (int) ggml_nelements(dst->src[0]);
    const int ne0   = (int) dst->src[0]->ne[0];
    if (n_ids == 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();

    moe_cache_fetch_args args = {};
    int64_t max_nb = 0;
    for (int b = 0; b < n_banks; ++b) {
        const ggml_tensor * bank = dst->src[3 + b];
        memcpy(&args.src[b], (const int32_t *) dst->op_params + 2 + 2*b, sizeof(void *));
        args.dst[b] = (char *) bank->data;
        args.nb[b]  = bank->nb[2];
        max_nb = std::max(max_nb, (int64_t) bank->nb[2]);
    }

    const int n_compact = ggml_cuda_moe_compact_blocks();
    if (n_compact > 0 && n_ids <= 64) {
        moe_cache_fetch_compact<<<n_compact, 256, 0, stream>>>((const int32_t *) dst->data, n_ids, ne0, args, n_banks);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int64_t chunk = 64*1024;
    const dim3 grid(n_ids, n_banks, (unsigned) ((max_nb + chunk - 1)/chunk));
    moe_cache_fetch<<<grid, 256, 0, stream>>>((const int32_t *) dst->data, n_ids, ne0, args, chunk);
    CUDA_CHECK(cudaGetLastError());
}

// the lookup with a CPU share (see the header comment): a custom op with the sources of ggml_moe_cache_lookup and
// op params il, n_banks, cpu share (1/65536), then the address of the n_banks host addresses of the banks' experts, then 1 if the
// fetch of the copied misses is left to ggml_internal_cpu_experts_send (which launches it after the job for the host)
bool ggml_cuda_internal_moe_cache_lookup_cpu_supported(const ggml_tensor * op) {
    if (!ggml_cuda_cpu_experts_enabled()) {
        return false; // HIP without GGML_HIP_CPU_EXPERTS=1: a CPU share keeps the host lookups
    }
    const int n_banks = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int cpu_q   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int defer   = op->op_params[GGML_INTERNAL_OP_PARAMS + 5];
    if ((defer != 0 && defer != 1) || n_banks < 1 || n_banks > 4 || cpu_q < 0 || cpu_q > 65536 || op->type != GGML_TYPE_I32) {
        return false;
    }
    for (int i = 0; i < 3 + n_banks; ++i) {
        if (op->src[i] == nullptr) {
            return false;
        }
    }
    const int64_t n_ids = ggml_nelements(op->src[0]);
    return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32 && op->src[2]->type == GGML_TYPE_I32 &&
        n_ids <= 4096 && op->ne[0] == op->src[0]->ne[0] && op->ne[1] == 4*op->src[0]->ne[1] + 1 && ggml_is_contiguous(op);
}

void ggml_cuda_internal_moe_cache_lookup_cpu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int il      = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int n_banks = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int cpu_q   = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const void * const * host;
    memcpy(&host, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], sizeof(host));
    moe_cache_lookup_impl(ctx, dst, il, n_banks, host, cpu_q, dst->op_params[GGML_INTERNAL_OP_PARAMS + 5] == 0);
}
