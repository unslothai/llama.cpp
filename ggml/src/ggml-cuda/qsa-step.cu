// SPDX-License-Identifier: AGPL-3.0-only
// The one-block radix select follows top-k.cu of this directory
#include "qsa-step.cuh"
#include "common-arch.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fusion.cuh"
#include "graph.cuh"
#include "internal-ops.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#define QSA_DIM      128 // values of an index key
#define QSA_KPOOL    4   // cells of a block
#define QSA_MAX_POOL 4   // blocks pooled in one launch, one warp each

static int qsa_env(const char * name) {
    const char * e = getenv(name);
    return e != nullptr ? atoi(e) : 0;
}

// what every fusion here needs: the nodes i .. last run on the main stream, nothing forks or joins between them
static bool qsa_step_can_run(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const int last) {
    ggml_cuda_stream_context & sc = ctx.stream_context();
    if (ctx.curr_stream_no != 0 || !sc.concurrent_events.empty()) {
        return false;
    }
    for (int k = i; k <= last; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (k > i && ggml_cuda_internal_async_reads(ctx, t)) {
            return false;
        }
        if (k < last && sc.fork_at(t) != nullptr) {
            return false;
        }
    }
    return true;
}

// nodes i .. last are all there is to read the results that the fused kernel does not write (all but the nodes of keep)
static bool qsa_step_private(const ggml_cgraph * cgraph, const int i, const int last, std::initializer_list<const ggml_tensor *> keep) {
    const auto inside = [&](const ggml_tensor * t) {
        for (int k = i; k <= last; ++k) {
            if (cgraph->nodes[k] == t) {
                return true;
            }
        }
        return false;
    };
    for (int k = i; k <= last; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        bool kept = false;
        for (const ggml_tensor * o : keep) {
            kept = kept || t == o;
        }
        // a view of memory that this group does not compute is no result of it
        if (kept || (t->view_src != nullptr && !inside(t->view_src) && ggml_cuda_is_view_or_noop(t))) {
            continue;
        }
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int uses = 0;
        for (int j = k; j <= last; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += cgraph->nodes[j]->src[s] == t;
            }
        }
        if (uses != ggml_node_get_use_count(cgraph, k)) {
            return false;
        }
    }
    return true;
}

// ---- the index keys of a step ----

struct qsa_index_args {
    const float   * k_raw;    // [QSA_DIM, n_tokens]
    const int64_t * raw_rows; // [n_tokens]
    const int32_t * members;  // [QSA_KPOOL, n_pool]
    const float4  * weight;   // [QSA_DIM/4]
    const int32_t * pos;      // [n_pool, 4]
    const int64_t * rep;      // [n_pool]
    half          * cache;    // rows of stride values: the raw key, then the pooled key at pooled_offs (0: in its place)
    int64_t         stride;
    int             pooled_offs;
    int             n_tokens;
    int             n_pool;
    float           clamp_lim; // 0: no clamp
    float           eps;
    float           theta_scale;
};

// Same values as SET_ROWS (raw keys) -> GET_ROWS -> CONT -> 3 ADD -> SCALE -> RMS_NORM, MUL -> ROPE -> SET_ROWS (pooled keys):
// the sums in the order of the graph, the norm with one float4 per lane as rms_norm_f32 does for 128 values, the rope as rope_multi.
// One block: the raw keys are in the cache before any member is read, all members are read before a pooled key is written.
static __global__ void __launch_bounds__(QSA_DIM, 1) qsa_index_step(const qsa_index_args a) {
    ggml_cuda_pdl_lc();

    static_assert(QSA_DIM == 4*32 && QSA_MAX_POOL == QSA_DIM/32, "one warp per pooled block");
    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    __shared__ float4 s_pairs[QSA_MAX_POOL][16];

    ggml_cuda_pdl_sync();

    for (int t = 0; t < a.n_tokens; ++t) {
        float v = a.k_raw[t*QSA_DIM + tid];
        if (a.clamp_lim > 0.0f) {
            v = fminf(fmaxf(v, -a.clamp_lim), a.clamp_lim);
        }
        half * row = a.cache + a.raw_rows[t]*a.stride;
        row[tid] = ggml_cuda_cast<half>(v);
        if (a.pooled_offs > 0) {
            row[a.pooled_offs + tid] = ggml_cuda_cast<half>(0.0f);
        }
    }
    __syncthreads();

    float2 rot  = make_float2(0.0f, 0.0f);
    float4 rest = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (warp < a.n_pool) {
        float4 x;
#pragma unroll
        for (int j = 0; j < QSA_KPOOL; ++j) {
            const half2 * p = (const half2 *) (a.cache + (int64_t) a.members[QSA_KPOOL*warp + j]*a.stride) + 2*lane;
            const float2 lo = __half22float2(p[0]);
            const float2 hi = __half22float2(p[1]);
            if (j == 0) {
                x = make_float4(lo.x, lo.y, hi.x, hi.y);
            } else {
                x.x += lo.x;
                x.y += lo.y;
                x.z += hi.x;
                x.w += hi.y;
            }
        }
        x = make_float4(x.x*0.25f, x.y*0.25f, x.z*0.25f, x.w*0.25f);

        float sum = 0.0f;
        sum += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
        sum = warp_reduce_sum(sum);
        const float  scale = rsqrtf(sum / QSA_DIM + a.eps);
        const float4 w     = a.weight[lane];
        float4 y = make_float4(scale*x.x, scale*x.y, scale*x.z, scale*x.w);
        y.x *= w.x;
        y.y *= w.y;
        y.z *= w.z;
        y.w *= w.w;

        // the first 64 values are the 32 pairs (i, i + 32) of the rope, one per lane; the others stay
        if (lane < 16) {
            s_pairs[warp][lane] = y;
        } else {
            rest = y;
        }
        __syncwarp();
        const float * f     = (const float *) s_pairs[warp];
        const float   theta = a.pos[warp + (lane % 3)*a.n_pool]*powf(a.theta_scale, (float) lane);
        const float   c     = cosf(theta);
        const float   s     = sinf(theta);
        const float   x0    = f[lane];
        const float   x1    = f[lane + 32];
        rot = make_float2(x0*c - x1*s, x0*s + x1*c);
    }
    __syncthreads();

    if (warp < a.n_pool) {
        half * row = a.cache + a.rep[warp]*a.stride + a.pooled_offs;
        row[lane]      = ggml_cuda_cast<half>(rot.x);
        row[lane + 32] = ggml_cuda_cast<half>(rot.y);
        if (lane >= 16) {
            row[4*lane + 0] = ggml_cuda_cast<half>(rest.x);
            row[4*lane + 1] = ggml_cuda_cast<half>(rest.y);
            row[4*lane + 2] = ggml_cuda_cast<half>(rest.z);
            row[4*lane + 3] = ggml_cuda_cast<half>(rest.w);
        }
    }
}

static bool qsa_is(const ggml_tensor * t, const ggml_type type, const int64_t ne0, const int64_t ne1) {
    return t != nullptr && t->data != nullptr && t->type == type && t->ne[0] == ne0 && ggml_nelements(t) == ne0*ne1 && ggml_is_contiguous(t);
}

// t is src, or views of src that keep all of its values in place
static bool qsa_same(const ggml_tensor * t, const ggml_tensor * src) {
    const ggml_tensor * r = t;
    while (r != nullptr && r != src && ggml_cuda_is_view_or_noop(r) && r->op != GGML_OP_NONE) {
        r = r->src[0];
    }
    return r == src && t->data == src->data && t->type == src->type && ggml_nelements(t) == ggml_nelements(src) && ggml_is_contiguous(t) && ggml_is_contiguous(src);
}

static bool qsa_match_index(const ggml_cgraph * cgraph, const int i, qsa_index_args & a, int & last, const ggml_tensor * inputs[6],
                            const ggml_tensor * stores[2]) {
    int j = i;
    const auto next = [&]() -> const ggml_tensor * {
        do {
            ++j;
        } while (j < cgraph->n_nodes && j < i + 48 && ggml_cuda_is_view_or_noop(cgraph->nodes[j]));
        return j < cgraph->n_nodes && j < i + 48 ? cgraph->nodes[j] : nullptr;
    };

    // FILL 0, CONCAT (raw key, 0), [CLAMP], SET_ROWS or, with the pooled key in the place of a raw key, [CLAMP], SET_ROWS
    const ggml_tensor * n      = cgraph->nodes[i];
    const ggml_tensor * k_raw  = nullptr;
    const ggml_tensor * packed = nullptr;
    if (n->op == GGML_OP_FILL) {
        const ggml_tensor * zero = n;
        if (zero->type != GGML_TYPE_F32 || ggml_get_op_params_f32(zero, 0) != 0.0f || zero->ne[0] != QSA_DIM) {
            return false;
        }
        n = next();
        if (n == nullptr || n->op != GGML_OP_CONCAT || n->type != GGML_TYPE_F32 || ggml_get_op_params_i32(n, 0) != 0 || n->src[1] != zero) {
            return false;
        }
        k_raw  = n->src[0];
        packed = n;
        n = next();
    }
    a.clamp_lim = 0.0f;
    if (n != nullptr && n->op == GGML_OP_CLAMP) {
        const float hi = ggml_get_op_params_f32(n, 1);
        if (n->type != GGML_TYPE_F32 || !(hi > 0.0f) || ggml_get_op_params_f32(n, 0) != -hi || (packed != nullptr && !qsa_same(n->src[0], packed))) {
            return false;
        }
        if (packed == nullptr) {
            k_raw = n->src[0];
        }
        a.clamp_lim = hi;
        packed = n;
        n = next();
    }
    if (n == nullptr || n->op != GGML_OP_SET_ROWS || n->type != GGML_TYPE_F16 || n->src[1]->type != GGML_TYPE_I64) {
        return false;
    }
    if (packed == nullptr) {
        k_raw = packed = n->src[0];
    } else if (!qsa_same(n->src[0], packed)) {
        return false;
    }
    const ggml_tensor * raw = n; // a view of the cache
    const int64_t n_tokens = raw->src[1]->ne[0];
    if (n_tokens < 1 || n_tokens > 8 || k_raw->ne[0] != QSA_DIM || !qsa_is(k_raw, GGML_TYPE_F32, QSA_DIM, n_tokens) ||
            !qsa_is(raw->src[1], GGML_TYPE_I64, n_tokens, 1) || raw->ne[2] != 1 || raw->ne[3] != 1 || raw->nb[0] != sizeof(half) ||
            raw->nb[1] % sizeof(half2) != 0 || (raw->ne[0] != QSA_DIM && raw->ne[0] != 2*QSA_DIM) ||
            (raw->ne[0] == 2*QSA_DIM) != (cgraph->nodes[i]->op == GGML_OP_FILL)) {
        return false;
    }

    // the members of the blocks: GET_ROWS, their sum in this order, SCALE 1/4
    n = next();
    if (n == nullptr || n->op != GGML_OP_GET_ROWS || n->type != GGML_TYPE_F32 || n->ne[0] != QSA_DIM || n->ne[1] % QSA_KPOOL != 0) {
        return false;
    }
    const ggml_tensor * rows   = n;
    const ggml_tensor * keys   = rows->src[0];
    const int64_t       n_pool = rows->ne[1]/QSA_KPOOL;
    if (n_pool < 1 || n_pool > QSA_MAX_POOL || !qsa_is(rows, GGML_TYPE_F32, QSA_DIM, QSA_KPOOL*n_pool) || keys->type != GGML_TYPE_F16 ||
            keys->data != raw->data || keys->nb[0] != raw->nb[0] || keys->nb[1] != raw->nb[1] || keys->ne[2] != 1 || keys->ne[3] != 1 ||
            !qsa_is(rows->src[1], GGML_TYPE_I32, QSA_KPOOL*n_pool, 1)) {
        return false;
    }
    const auto is_slice = [&](const ggml_tensor * v, const int k) {
        const ggml_tensor * r = v;
        while (r != nullptr && r != rows && (r->op == GGML_OP_VIEW || r->op == GGML_OP_RESHAPE)) {
            r = r->src[0];
        }
        return r == rows && v->type == GGML_TYPE_F32 && v->ne[0] == QSA_DIM && v->ne[1] == n_pool && v->ne[2] == 1 && v->ne[3] == 1 &&
            v->nb[0] == sizeof(float) && v->nb[1] == QSA_KPOOL*QSA_DIM*sizeof(float) &&
            (const char *) v->data == (const char *) rows->data + k*QSA_DIM*sizeof(float);
    };
    const ggml_tensor * cur = next();
    if (cur == nullptr || cur->op != GGML_OP_CONT || !is_slice(cur->src[0], 0) || !qsa_is(cur, GGML_TYPE_F32, QSA_DIM, n_pool)) {
        return false;
    }
    for (int k = 1; k < QSA_KPOOL; ++k) {
        n = next();
        if (n == nullptr || n->op != GGML_OP_ADD || n->src[0] != cur || !is_slice(n->src[1], k) || !qsa_is(n, GGML_TYPE_F32, QSA_DIM, n_pool)) {
            return false;
        }
        cur = n;
    }
    n = next();
    if (n == nullptr || n->op != GGML_OP_SCALE || n->src[0] != cur || !qsa_is(n, GGML_TYPE_F32, QSA_DIM, n_pool) ||
            ggml_get_op_params_f32(n, 0) != 0.25f || ggml_get_op_params_f32(n, 1) != 0.0f) {
        return false;
    }
    cur = n;

    // norm and rope: only the forms whose separate kernels round like this one
    n = next();
    if (n == nullptr || n->op != GGML_OP_RMS_NORM || n->src[0] != cur || !qsa_is(n, GGML_TYPE_F32, QSA_DIM, n_pool) || ((uintptr_t) cur->data & 15) != 0) {
        return false;
    }
    a.eps = ggml_get_op_params_f32(n, 0);
    cur   = n;
    n     = next();
    if (n == nullptr || n->op != GGML_OP_MUL || n->src[0] != cur || !qsa_is(n, GGML_TYPE_F32, QSA_DIM, n_pool) || ((uintptr_t) n->data & 15) != 0 ||
            !qsa_is(n->src[1], GGML_TYPE_F32, QSA_DIM, 1) || ((uintptr_t) n->src[1]->data & 15) != 0) {
        return false;
    }
    const ggml_tensor * weight = n->src[1];
    cur = n;
    n   = next();
    if (n == nullptr || n->op != GGML_OP_ROPE || !qsa_same(n->src[0], cur) || !qsa_is(n, GGML_TYPE_F32, QSA_DIM, n_pool) || n->ne[1] != 1 ||
            n->src[2] != nullptr || !qsa_is(n->src[1], GGML_TYPE_I32, 4*n_pool, 1) || n->op_params[1] != QSA_DIM/2 ||
            n->op_params[2] != GGML_ROPE_TYPE_IMROPE || n->op_params[11] != 11 || n->op_params[12] != 11 || n->op_params[13] != 10 ||
            n->op_params[14] != 0 || n->op_params[15] != 0 || ggml_get_op_params_f32(n, 6) != 1.0f || ggml_get_op_params_f32(n, 7) != 0.0f ||
            ggml_get_op_params_f32(n, 8) != 1.0f) {
        return false;
    }
    const ggml_tensor * rope = n;
    n = next();
    if (n == nullptr || n->op != GGML_OP_SET_ROWS || n->type != GGML_TYPE_F16 || !qsa_same(n->src[0], rope) || n->ne[0] != QSA_DIM ||
            n->nb[0] != raw->nb[0] || n->nb[1] != raw->nb[1] || n->ne[2] != 1 || n->ne[3] != 1 || !qsa_is(n->src[1], GGML_TYPE_I64, n_pool, 1)) {
        return false;
    }
    const int64_t offs = (const half *) n->data - (const half *) raw->data;
    if (offs != raw->ne[0] - QSA_DIM) {
        return false;
    }
    last = j;

    a.k_raw       = (const float   *) k_raw->data;
    a.raw_rows    = (const int64_t *) raw->src[1]->data;
    a.members     = (const int32_t *) rows->src[1]->data;
    a.weight      = (const float4  *) weight->data;
    a.pos         = (const int32_t *) rope->src[1]->data;
    a.rep         = (const int64_t *) n->src[1]->data;
    a.cache       = (half *) raw->data;
    a.stride      = raw->nb[1]/sizeof(half);
    a.pooled_offs = (int) offs;
    a.n_tokens    = (int) n_tokens;
    a.n_pool      = (int) n_pool;
    a.theta_scale = powf(ggml_get_op_params_f32(rope, 5), -2.0f/(QSA_DIM/2));

    inputs[0] = k_raw;
    inputs[1] = raw->src[1];
    inputs[2] = rows->src[1];
    inputs[3] = weight;
    inputs[4] = rope->src[1];
    inputs[5] = n->src[1];
    stores[0] = raw;
    stores[1] = n;
    return true;
}

int ggml_cuda_try_fuse_qsa_index(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    static const bool enabled = qsa_env("GGML_CUDA_QSA_INDEX_STEP") == 1;
    const ggml_op op = cgraph->nodes[i]->op;
    if (!enabled || (op != GGML_OP_FILL && op != GGML_OP_CLAMP && op != GGML_OP_SET_ROWS)) {
        return 0;
    }
    qsa_index_args a = {};
    const ggml_tensor * inputs[6] = {};
    const ggml_tensor * stores[2] = {};
    int last = i;
    if (!qsa_match_index(cgraph, i, a, last, inputs, stores) || !qsa_step_private(cgraph, i, last, { stores[0], stores[1] }) ||
            !qsa_step_can_run(ctx, cgraph, i, last)) {
        return 0;
    }
    const ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(ctx.device);
    for (const ggml_tensor * t : stores) {
        if (t->buffer == nullptr || t->buffer->buft != buft) {
            return 0;
        }
    }
    for (const ggml_tensor * t : inputs) {
        if (t->buffer == nullptr || t->buffer->buft != buft || ggml_cuda_tensors_overlap(stores[0], t) || ggml_cuda_tensors_overlap(stores[1], t)) {
            return 0;
        }
    }

    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3(1), dim3(QSA_DIM), 0, ctx.stream());
    ggml_cuda_kernel_launch(qsa_index_step, lp, a);

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: index keys of a step (%d tokens, %d pooled blocks) stored and pooled in one kernel (GGML_CUDA_QSA_INDEX_STEP=1)\n",
                __func__, a.n_tokens, a.n_pool);
    }
    return last - i;
}

// ---- the selection of a step: scores -> cell list and mask ----

struct qsa_select_args {
    const float   * score; // [n_pick, rows]
    const int32_t * top_k; // [n_top, rows], only for qsa_rows_pair
    const int32_t * cells; // [n_blk, n_pick]
    const int32_t * extra; // [n_extra, rows]
    int32_t       * list;  // [n_res, rows]
    half          * mask;  // [n_res, rows]
    int             n_pick;
    int             n_top;
    int             n_blk;
    int             n_extra;
    int             n_res;
    int             n_kv;
};

// entries e of the list of a row: cell c, and 0 in the mask where the list has a cell
static __device__ __forceinline__ void qsa_put(int32_t * list, half * mask, const int e, int c, const int n_kv) {
    c = c >= 0 && c < n_kv ? c : -1;
    list[e] = c;
    mask[e] = ggml_cuda_cast<half>(c >= 0 ? 0.0f : -INFINITY);
}

// the cells of the pick of rank r (p < 0: not live), as top_k_rows_kernel lists them
static __device__ __forceinline__ void qsa_put_pick(const qsa_select_args & a, int32_t * list, half * mask, const int r, const int p) {
    if (a.n_blk == 4) {
        int4 c = make_int4(-1, -1, -1, -1);
        if (p >= 0) {
            c = ((const int4 *) a.cells)[p];
        }
        qsa_put(list, mask, 4*r + 0, c.x, a.n_kv);
        qsa_put(list, mask, 4*r + 1, c.y, a.n_kv);
        qsa_put(list, mask, 4*r + 2, c.z, a.n_kv);
        qsa_put(list, mask, 4*r + 3, c.w, a.n_kv);
        return;
    }
    for (int b = 0; b < a.n_blk; ++b) {
        qsa_put(list, mask, r*a.n_blk + b, p >= 0 ? a.cells[p*a.n_blk + b] : -1, a.n_kv);
    }
}

// the extra cells of the row, then the padding
template <int BLOCK_SIZE>
static __device__ __forceinline__ void qsa_put_rest(const qsa_select_args & a, int32_t * list, half * mask, const int row) {
    const int n_list = a.n_top*a.n_blk;
    for (int e = n_list + (int) threadIdx.x; e < a.n_res; e += BLOCK_SIZE) {
        qsa_put(list, mask, e, e - n_list < a.n_extra ? a.extra[row*a.n_extra + e - n_list] : -1, a.n_kv);
    }
}

// larger floats have larger keys, as in top-k.cu
static __device__ __forceinline__ uint32_t qsa_key(const float value) {
    const uint32_t bits = __float_as_uint(value);
    return bits ^ ((uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U);
}

// one block per row: the radix select of top_k_radix_one_block (top-k.cu) with the keys in registers, so the same threshold and the same
// kept ties, then the picks in block order as top_k_rows_kernel ranks them. A pick with a score of -inf keeps its rank and lists no cell.
template <int BLOCK_SIZE, int IPT>
static __global__ void __launch_bounds__(BLOCK_SIZE, 1) qsa_select_one_block(const qsa_select_args a) {
    ggml_cuda_pdl_lc();

    constexpr int RADIX_BITS = 8;
    constexpr int NBINS      = 1 << RADIX_BITS;
    constexpr int NWARPS     = BLOCK_SIZE / 32;
    static_assert(BLOCK_SIZE >= NBINS && BLOCK_SIZE % 32 == 0 && NWARPS <= 32, "one thread per bin");

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int row  = blockIdx.x;
    const int col  = tid*IPT;

    __shared__ int      s_hist[NBINS];
    __shared__ int      s_warp[NWARPS];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rank;
    extern __shared__ int s_pick[]; // [n_top]

    const float * score = a.score + (size_t) row*a.n_pick;
    int32_t *     list  = a.list  + (size_t) row*a.n_res;
    half *        mask  = a.mask  + (size_t) row*a.n_res;

    ggml_cuda_pdl_sync();

    uint32_t key[IPT];
    bool     live[IPT];
#pragma unroll
    for (int j = 0; j < IPT; ++j) {
        const float v = col + j < a.n_pick ? score[col + j] : 0.0f;
        key[j]  = qsa_key(v);
        live[j] = v > -INFINITY;
    }

    uint32_t prefix      = 0;
    uint32_t prefix_mask = 0;
    int      rank        = a.n_top;
#pragma unroll
    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        if (tid < NBINS) {
            s_hist[tid] = 0;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < IPT; ++j) {
            const bool match = col + j < a.n_pick && (key[j] & prefix_mask) == prefix;
            const int  bin   = (key[j] >> shift) & (NBINS - 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            // most keys share their top byte: one atomic per distinct bin of the warp
            const unsigned active = __ballot_sync(0xffffffff, match);
            if (match) {
                const unsigned peers = __match_any_sync(active, bin);
                if (lane == __ffs(peers) - 1) {
                    atomicAdd(&s_hist[bin], __popc(peers));
                }
            }
#else
            if (match) {
                atomicAdd(&s_hist[bin], 1);
            }
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        }
        __syncthreads();

        // the highest bin b whose count of keys in bins >= b reaches the rank
        const int bin  = NBINS - 1 - tid;
        const int h    = tid < NBINS ? s_hist[bin] : 0;
        int       incl = warp_prefix_inclusive_sum<int>(h);
        if (lane == 31) {
            s_warp[warp] = incl;
        }
        __syncthreads();
        if (tid < NBINS) {
            for (int w = 0; w < warp; ++w) {
                incl += s_warp[w];
            }
            const int excl = incl - h;
            if (excl < rank && (incl >= rank || bin == 0)) {
                s_prefix = prefix | ((uint32_t) bin << shift);
                s_rank   = rank - excl;
            }
        }
        __syncthreads();
        prefix       = s_prefix;
        rank         = s_rank;
        prefix_mask |= (uint32_t) (NBINS - 1) << shift;
    }

    // all keys above the threshold and the first rank keys equal to it, in block order; 16 bits hold both counts (at most 8192 keys)
    int n_gt = 0;
    int n_eq = 0;
#pragma unroll
    for (int j = 0; j < IPT; ++j) {
        n_gt += col + j < a.n_pick && key[j] >  prefix;
        n_eq += col + j < a.n_pick && key[j] == prefix;
    }
    const int own  = n_gt | (n_eq << 16);
    const int incl = warp_prefix_inclusive_sum<int>(own);
    if (lane == 31) {
        s_warp[warp] = incl;
    }
    __syncthreads();
    int before = incl - own;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
        before += w < warp ? s_warp[w] : 0;
    }
    int eq  = before >> 16;
    int pos = (before & 0xFFFF) + min(eq, rank);
#pragma unroll
    for (int j = 0; j < IPT; ++j) {
        if (col + j >= a.n_pick || key[j] < prefix) {
            continue;
        }
        if (key[j] == prefix && eq++ >= rank) {
            continue;
        }
        s_pick[pos++] = live[j] ? col + j : -1;
    }
    __syncthreads();

    for (int r = tid; r < a.n_top; r += BLOCK_SIZE) {
        qsa_put_pick(a, list, mask, r, s_pick[r]);
    }
    qsa_put_rest<BLOCK_SIZE>(a, list, mask, row);
}

// one block per row: the picks of a TOP_K node in block order, ranked with one bit per block instead of a loop over all picks for every
// list entry. TOP_K gives n_top different blocks below n_pick
template <int BLOCK_SIZE>
static __global__ void __launch_bounds__(BLOCK_SIZE, 1) qsa_rows_pair(const qsa_select_args a) {
    ggml_cuda_pdl_lc();

    constexpr int NWARPS = BLOCK_SIZE / 32;
    static_assert(NWARPS <= 32, "one warp scans the warp totals");
    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int row  = blockIdx.x;

    __shared__ int s_warp[NWARPS];
    extern __shared__ uint32_t s_bits[]; // [n_words] the picks, [n_words] the picks before each word
    const int  n_words = (a.n_pick + 31)/32;
    uint32_t * s_base  = s_bits + n_words;

    const int32_t * top_k = a.top_k + (size_t) row*a.n_top;
    const float *   score = a.score + (size_t) row*a.n_pick;
    int32_t *       list  = a.list  + (size_t) row*a.n_res;
    half *          mask  = a.mask  + (size_t) row*a.n_res;

    for (int w = tid; w < n_words; w += BLOCK_SIZE) {
        s_bits[w] = 0;
    }
    __syncthreads();

    ggml_cuda_pdl_sync();

    for (int k = tid; k < a.n_top; k += BLOCK_SIZE) {
        const int p = top_k[k];
        atomicOr(&s_bits[p >> 5], 1u << (p & 31));
    }
    __syncthreads();

    // each thread counts a run of words
    const int run = (n_words + BLOCK_SIZE - 1)/BLOCK_SIZE;
    const int w0  = min(n_words, tid*run);
    const int w1  = min(n_words, w0 + run);
    int own = 0;
    for (int w = w0; w < w1; ++w) {
        s_base[w] = own;
        own += __popc(s_bits[w]);
    }
    const int incl = warp_prefix_inclusive_sum<int>(own);
    if (lane == 31) {
        s_warp[warp] = incl;
    }
    __syncthreads();
    int before = incl - own;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
        before += w < warp ? s_warp[w] : 0;
    }
    for (int w = w0; w < w1; ++w) {
        s_base[w] += before;
    }
    __syncthreads();

    for (int k = tid; k < a.n_top; k += BLOCK_SIZE) {
        const int p = top_k[k];
        const int r = s_base[p >> 5] + __popc(s_bits[p >> 5] & ((1u << (p & 31)) - 1));
        qsa_put_pick(a, list, mask, r, score[p] > -INFINITY ? p : -1);
    }
    qsa_put_rest<BLOCK_SIZE>(a, list, mask, row);
}

// the cell list (I32) and the mask (F16) of one list per row, from the same picks
static bool qsa_match_rows(const ggml_tensor * list, const ggml_tensor * mask, qsa_select_args & a) {
    for (const ggml_tensor * t : { list, mask }) {
        const char * id = ggml_internal_op_id(t);
        if (id == nullptr || strcmp(id, "ggml_internal_top_k_rows") != 0 || ggml_get_op_params_i32(t, GGML_INTERNAL_OP_PARAMS + 1) != 1 ||
                (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
    }
    for (int s = 0; s < 4; ++s) {
        if (list->src[s] == nullptr || list->src[s] != mask->src[s]) {
            return false;
        }
    }
    const ggml_tensor * top   = list->src[0];
    const ggml_tensor * score = list->src[1];
    const ggml_tensor * cells = list->src[2];
    const ggml_tensor * extra = list->src[3];
    const int64_t nr = top->ne[1];
    if (nr < 1 || nr > 64 || !qsa_is(top, GGML_TYPE_I32, top->ne[0], nr) || !qsa_is(score, GGML_TYPE_F32, score->ne[0], nr) ||
            !qsa_is(cells, GGML_TYPE_I32, cells->ne[0], score->ne[0]) || !qsa_is(extra, GGML_TYPE_I32, extra->ne[0], nr) ||
            !qsa_is(list, GGML_TYPE_I32, list->ne[0], nr) || !qsa_is(mask, GGML_TYPE_F16, list->ne[0], nr) ||
            ((uintptr_t) cells->data & 15) != 0 || score->ne[1] != nr || extra->ne[1] != nr || list->ne[1] != nr || mask->ne[1] != nr ||
            cells->ne[1] != score->ne[0]) {
        return false;
    }
    a = {};
    a.score   = (const float   *) score->data;
    a.top_k   = (const int32_t *) top->data;
    a.cells   = (const int32_t *) cells->data;
    a.extra   = (const int32_t *) extra->data;
    a.list    = (int32_t *) list->data;
    a.mask    = (half *) mask->data;
    a.n_pick  = (int) score->ne[0];
    a.n_top   = (int) top->ne[0];
    a.n_blk   = (int) cells->ne[0];
    a.n_extra = (int) extra->ne[0];
    a.n_res   = (int) list->ne[0];
    a.n_kv    = ggml_get_op_params_i32(list, GGML_INTERNAL_OP_PARAMS);
    // at most 1024 picks and 8 KiB of counts, rows of scores that a float vector load may read
    return ggml_get_op_params_i32(mask, GGML_INTERNAL_OP_PARAMS) == a.n_kv && a.n_kv > 0 && a.n_top >= 1 && a.n_top <= 1024 && a.n_top <= a.n_pick &&
        a.n_pick <= 65536 && a.n_top*a.n_blk + a.n_extra <= a.n_res;
}

#define QSA_ONE_BLOCK_MAX 8192

int ggml_cuda_try_fuse_qsa_select(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    static const int mode = qsa_env("GGML_CUDA_QSA_STEP_SELECT");
    ggml_tensor * node = cgraph->nodes[i];
    if (mode < 1 || (node->op != GGML_OP_TOP_K && node->op != GGML_OP_CUSTOM)) {
        return 0;
    }
    // [TOP_K,] cell list, mask: one after another, with views between them at most
    int idx[3] = { i, -1, -1 };
    const int count = node->op == GGML_OP_TOP_K ? 3 : 2;
    int j = i;
    for (int k = 1; k < count; ++k) {
        do {
            ++j;
        } while (j < cgraph->n_nodes && j < i + 8 && ggml_cuda_is_view_or_noop(cgraph->nodes[j]));
        if (j >= cgraph->n_nodes || j >= i + 8) {
            return 0;
        }
        idx[k] = j;
    }
    const int last = j;
    ggml_tensor * list = cgraph->nodes[idx[count - 2]];
    ggml_tensor * mask = cgraph->nodes[idx[count - 1]];
    if (list->type != GGML_TYPE_I32) {
        std::swap(list, mask);
    }
    qsa_select_args a = {};
    if (!qsa_match_rows(list, mask, a) || !qsa_step_can_run(ctx, cgraph, i, last)) {
        return 0;
    }
    const int cc  = ggml_cuda_info().devices[ctx.device].cc;
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int nr  = (int) list->ne[1];
    const bool one = count == 3;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_VOLTA || nr > nsm) {
        return 0;
    }
    if (one && (mode != 1 || a.n_pick > QSA_ONE_BLOCK_MAX || list->src[0] != node || node->src[0] != list->src[1] ||
                !qsa_step_private(cgraph, i, last, { list, mask }))) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(list, mask)) {
        return 0;
    }
    for (int s = one ? 1 : 0; s < 4; ++s) {
        if (ggml_cuda_tensors_overlap(list, list->src[s]) || ggml_cuda_tensors_overlap(mask, list->src[s])) {
            return 0;
        }
    }

    const dim3 grid(nr);
    if (one) {
        const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid, dim3(1024), a.n_top*sizeof(int), ctx.stream());
        if (a.n_pick <= 2048) {
            ggml_cuda_kernel_launch(qsa_select_one_block<1024, 2>, lp, a);
        } else if (a.n_pick <= 4096) {
            ggml_cuda_kernel_launch(qsa_select_one_block<1024, 4>, lp, a);
        } else {
            ggml_cuda_kernel_launch(qsa_select_one_block<1024, 8>, lp, a);
        }
    } else {
        const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid, dim3(512), 2*((a.n_pick + 31)/32)*sizeof(uint32_t), ctx.stream());
        ggml_cuda_kernel_launch(qsa_rows_pair<512>, lp, a);
    }

    static std::atomic<int> logged{0};
    const int form = one ? 1 : 2;
    if ((logged.fetch_or(form) & form) == 0) {
        GGML_LOG_INFO("%s: %s of %d blocks for %d tokens in one kernel (GGML_CUDA_QSA_STEP_SELECT=%d)\n", __func__,
                one ? "top-k, cell list and mask" : "cell list and mask", a.n_pick, nr, mode);
    }
    return last - i;
}

#else

int ggml_cuda_try_fuse_qsa_index(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}

int ggml_cuda_try_fuse_qsa_select(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
