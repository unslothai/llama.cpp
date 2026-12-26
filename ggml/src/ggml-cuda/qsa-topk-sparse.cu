// SPDX-License-Identifier: AGPL-3.0-only
#include "qsa-topk-sparse.cuh"
#include "graph.cuh"
#include "common-launch.cuh"

#include <cstdlib>
#include <unordered_map>
#include <unordered_set>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#define QSA_TOPK_SPARSE_MAX_ROWS     16
#define QSA_TOPK_SPARSE_NTHREADS     256
// the default 48 KiB per-block limit covers the dynamic bitmap plus the kernel's static shared memory
#define QSA_TOPK_SPARSE_MAX_BITS_SMEM (48*1024 - QSA_TOPK_SPARSE_NTHREADS*sizeof(int) - 64)

static bool qsa_topk_sparse_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_QSA_TOPK_SPARSE");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// above this many cells the TOP_K_MASK node runs and the attention compacts its mask over many blocks instead (two launches of
// a few us each at 64k cells): the list kernel walks the bitmap of the whole cache in one block per query
// (GGML_CUDA_QSA_TOPK_SPARSE_MAX_NKV, 0: no limit)
// (only with the chunked compaction on: GGML_CUDA_FA_COMPACT_CHUNKS=0 keeps the plan at every length)
static int64_t qsa_topk_sparse_max_nkv() {
    static const int64_t v = [] {
        const char * c = getenv("GGML_CUDA_FA_COMPACT_CHUNKS");
        if (c != nullptr && atoi(c) == 0) {
            return (int64_t) 0;
        }
        const char * e = getenv("GGML_CUDA_QSA_TOPK_SPARSE_MAX_NKV");
        return e != nullptr ? (int64_t) atoll(e) : (int64_t) 16384;
    }();
    return v;
}

// per host thread: graphs are evaluated on one thread, the plan is made and consumed in the same evaluation
static thread_local ggml_cuda_qsa_plans                                    qsa_plans; // attention node -> TOP_K_MASK node
static thread_local std::unordered_set<const ggml_tensor *>                qsa_skip;
static thread_local const ggml_tensor *                                     qsa_gather_mask = nullptr;
static thread_local const ggml_tensor *                                     qsa_gather_topk = nullptr;

// TOP_K_MASK can be in an earlier, already launched chunk. Capturing its attention consumes the plan
// even if the executable cannot be instantiated. The eager retry needs the plans at the cut again.
// Only qsa_plans crosses a node boundary: skip and gather are consumed within their respective ops.
void ggml_cuda_qsa_checkpoint(ggml_cuda_qsa_plans & saved, bool restore) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_QSA_OOM_RETRY");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!enabled || (saved.empty() && qsa_plans.empty())) {
        return;
    }
    if (restore) {
        qsa_plans.swap(saved);
    } else {
        saved = qsa_plans;
    }
}

static bool qsa_is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
           t->op == GGML_OP_TRANSPOSE || ggml_is_empty(t);
}

static bool qsa_reads(const ggml_tensor * node, const ggml_tensor * t) {
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        const ggml_tensor * src = node->src[s];
        if (src && (src == t || src->view_src == t)) {
            return true;
        }
    }
    return false;
}

static bool qsa_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a->data || !b->data) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// the attention node that reads TOP_K_MASK node t as its whole mask, and is its only reader
static int qsa_find_attention(const ggml_cgraph * cgraph, int i, bool sole_reader) {
    const ggml_tensor * t = cgraph->nodes[i];
    int fa = -1;
    for (int j = i + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (!qsa_reads(node, t)) {
            continue;
        }
        if (qsa_is_view(node) && node->view_src == t) {
            if (sole_reader && (node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return -1;
            }
            continue;
        }
        if (fa >= 0 || node->op != GGML_OP_FLASH_ATTN_EXT) {
            return -1;
        }
        const ggml_tensor * m = node->src[3];
        if (!m || (m != t && m->view_src != t) || m->view_offs != 0 || node->src[5] != nullptr) {
            return -1;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (s != 3 && node->src[s] && (node->src[s] == t || node->src[s]->view_src == t)) {
                return -1;
            }
        }
        fa = j;
        if (!sole_reader) {
            break;
        }
    }
    return fa;
}

void ggml_cuda_qsa_topk_sparse_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (!qsa_topk_sparse_enabled()) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * t = cgraph->nodes[i];
        if (t->op != GGML_OP_TOP_K_MASK) {
            continue;
        }
        const int fa = qsa_find_attention(cgraph, i, false);
        if (fa < 0) {
            continue;
        }
        for (int s = 0; s < 5; ++s) {
            if (t->src[s]) {
                params->add_alloc_dep(params->user_data, t->src[s], cgraph->nodes[fa]);
            }
        }
    }
}

bool ggml_cuda_qsa_topk_sparse_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * t = cgraph->nodes[i];
    if (!qsa_topk_sparse_enabled() || t->op != GGML_OP_TOP_K_MASK || (t->flags & GGML_TENSOR_FLAG_OUTPUT) || ctx.curr_stream_no != 0 ||
            !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }
    const ggml_tensor * mask = t->src[0];
    const int64_t n_kv = t->ne[0];
    if (qsa_topk_sparse_max_nkv() > 0 && n_kv > qsa_topk_sparse_max_nkv()) {
        return false;
    }
    if (t->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16 || t->ne[1] > QSA_TOPK_SPARSE_MAX_ROWS || t->ne[2] != 1 ||
            t->ne[3] != 1 || !ggml_is_contiguous(t) || size_t((n_kv + 31)/32)*sizeof(uint32_t) > QSA_TOPK_SPARSE_MAX_BITS_SMEM) {
        return false;
    }

    const int fa = qsa_find_attention(cgraph, i, true);
    if (fa < 0) {
        return false;
    }
    const ggml_tensor * m = cgraph->nodes[fa]->src[3];
    if (m->ne[0] != n_kv || m->nb[1] != t->nb[1] || m->ne[1] != t->ne[1] || m->ne[2] != 1 || m->ne[3] != 1) {
        return false;
    }

    // nothing between the two nodes may write over the picks, the mask they copy or the mask node's memory
    for (int k = i + 1; k < fa; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        if (qsa_is_view(node)) {
            continue;
        }
        if (qsa_overlap(node, t)) {
            return false;
        }
        for (int s = 0; s < 5; ++s) {
            if (t->src[s] && qsa_overlap(node, t->src[s])) {
                return false;
            }
        }
    }

    qsa_plans[cgraph->nodes[fa]] = t;
    qsa_skip.insert(t);
    return true;
}

bool ggml_cuda_qsa_topk_sparse_skip(const ggml_tensor * dst) {
    return !qsa_skip.empty() && qsa_skip.erase(dst) > 0;
}

void ggml_cuda_qsa_topk_sparse_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, bool gather) {
    qsa_gather_mask = nullptr;
    qsa_gather_topk = nullptr;
    if (qsa_plans.empty()) {
        return;
    }
    const auto it = qsa_plans.find(dst);
    if (it == qsa_plans.end()) {
        return;
    }
    ggml_tensor * t = it->second;
    qsa_plans.erase(it);

    if (gather && dst->src[0]->ne[1] <= t->ne[1]) {
        qsa_gather_mask = dst->src[3];
        qsa_gather_topk = t;
        return;
    }
    ggml_cuda_top_k_mask_run(ctx, t);
}

// one block per query: the cells of its live picks and extra cells whose mask value is finite, ascending and once each,
// the same list the dense mask compaction gives; only those mask cells are written
__launch_bounds__(QSA_TOPK_SPARSE_NTHREADS, 1)
static __global__ void qsa_topk_sparse_lists(
        const half * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, half * dst,
        int32_t * indices, int32_t * counts, const int n_kv, const int n_kv_max,
        const int64_t m1, const int64_t sm1, const int64_t sd1,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sk0, const int64_t sk1, const int64_t ss0, const int64_t ss1, const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1) {
    ggml_cuda_pdl_sync();

    extern __shared__ uint32_t qsa_bits[];
    __shared__ int thread_offsets[QSA_TOPK_SPARSE_NTHREADS];
    __shared__ int row_count;

    const int tid = threadIdx.x;
    const int q   = blockIdx.x;
    const int nw  = (n_kv + 31)/32;

    const half    * mask_row  = mask + (q % m1)*sm1;
    half          * dst_row   = dst  + q*sd1;
    const int32_t * top_k_row = top_k + q*sk1;

    for (int w = tid; w < nw; w += blockDim.x) {
        qsa_bits[w] = 0;
    }
    __syncthreads();

    auto keep = [&](const int32_t c) {
        if (c < 0 || c >= n_kv) {
            return;
        }
        const half v = mask_row[c];
        if (isfinite(__half2float(v))) {
            dst_row[c] = v;
            atomicOr(&qsa_bits[c >> 5], 1u << (c & 31));
        }
    };

    for (int64_t i = tid; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            keep(extra[(i - n_top)*se0 + q*se1]);
            continue;
        }
        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + q*ss1] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            keep(p);
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            keep(blocks[k*sb0 + p*sb1]);
        }
    }
    __syncthreads();

    // each thread lists a contiguous run of words, so a prefix over the threads keeps the cells ascending
    const int wpt = (nw + blockDim.x - 1)/blockDim.x;
    const int w0  = min(tid*wpt, nw);
    const int w1  = min(w0 + wpt, nw);
    int n = 0;
    for (int w = w0; w < w1; ++w) {
        n += __popc(qsa_bits[w]);
    }
    thread_offsets[tid] = n;
    __syncthreads();
    if (tid == 0) {
        int offset = 0;
        for (int k = 0; k < (int) blockDim.x; ++k) {
            const int c = thread_offsets[k];
            thread_offsets[k] = offset;
            offset += c;
        }
        row_count = min(offset, n_kv_max);
        counts[q] = row_count;
    }
    __syncthreads();

    int32_t * list = indices + int64_t(q)*n_kv_max;
    int pos = thread_offsets[tid];
    for (int w = w0; w < w1 && pos < n_kv_max; ++w) {
        uint32_t b = qsa_bits[w];
        while (b && pos < n_kv_max) {
            const int bit = __ffs(b) - 1;
            list[pos++] = w*32 + bit;
            b &= b - 1;
        }
    }
    __syncthreads();

    const int count = row_count;
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        list[i] = -1;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}

bool ggml_cuda_qsa_topk_sparse_compact(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max,
        cudaStream_t stream) {
    const ggml_tensor * t = qsa_gather_topk;
    if (!t || mask != qsa_gather_mask) {
        return false;
    }
    qsa_gather_mask = nullptr;
    qsa_gather_topk = nullptr;
    GGML_ASSERT(ncols1 == 1 && mask->ne[3] == 1 && n_queries <= t->ne[1]);

    const ggml_tensor * src    = t->src[0];
    const ggml_tensor * top_k  = t->src[1];
    const ggml_tensor * score  = t->src[2];
    const ggml_tensor * blocks = t->src[3];
    const ggml_tensor * extra  = t->src[4];

    const int64_t n_kv   = t->ne[0];
    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const size_t  si     = sizeof(int32_t);
    const size_t  sf     = sizeof(float);
    const size_t  smem   = size_t((n_kv + 31)/32)*sizeof(uint32_t);

    const ggml_cuda_kernel_launch_params lp(dim3(n_queries, 1, 1), dim3(QSA_TOPK_SPARSE_NTHREADS, 1, 1), smem, stream);
    ggml_cuda_kernel_launch(qsa_topk_sparse_lists, lp,
        (const half *) src->data, (const int32_t *) top_k->data,
        score  ? (const float   *) score->data  : nullptr,
        blocks ? (const int32_t *) blocks->data : nullptr,
        extra  ? (const int32_t *) extra->data  : nullptr,
        (half *) t->data, indices, counts, int(n_kv), n_kv_max,
        src->ne[1], src->nb[1]/sizeof(half), t->nb[1]/sizeof(half),
        top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
        top_k->nb[0]/si, top_k->nb[1]/si,
        score  ? score->nb[0]/sf  : 0, score  ? score->nb[1]/sf  : 0,
        blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
        extra  ? extra->nb[0]/si  : 0, extra  ? extra->nb[1]/si  : 0);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else

void ggml_cuda_qsa_topk_sparse_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    GGML_UNUSED_VARS(cgraph, params);
}

bool ggml_cuda_qsa_topk_sparse_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return false;
}

bool ggml_cuda_qsa_topk_sparse_skip(const ggml_tensor * dst) {
    GGML_UNUSED(dst);
    return false;
}

void ggml_cuda_qsa_topk_sparse_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, bool gather) {
    GGML_UNUSED_VARS(ctx, dst, gather);
}

bool ggml_cuda_qsa_topk_sparse_compact(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max,
        cudaStream_t stream) {
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
