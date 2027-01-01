// SPDX-License-Identifier: AGPL-3.0-only
#include "hc-streams.cuh"

#include "common-launch.cuh"
#include "graph.cuh"
#include "internal-ops.cuh"
#include "mm-small-k.cuh"
#include "norm.cuh"

#include <algorithm>

#if !defined(GGML_USE_MUSA)

static constexpr int HC_STREAMS_BLOCK_SIZE = 256;
static constexpr int HC_STREAMS_MAX_READS  = 2;

// the kernel needs old streams, update and new streams at the same time. In a prompt batch that is a larger compute buffer for little time: only steps
// GGML_CUDA_JOIN_PROMPTS=1: no limit
static size_t hc_streams_max_nbytes() {
    return ggml_cuda_join_prompts_enabled() ? SIZE_MAX : (size_t) 4*1024*1024;
}

static constexpr int HC_STREAMS_NORM_TOKENS = 8; // the kernel with the norms: one block per token

static int hc_streams_mode() {
    static const int mode = [] { const char * env = getenv("GGML_CUDA_HC_STREAMS"); return env != nullptr ? atoi(env) : 0; }();
    return mode;
}

static bool hc_streams_enabled() {
    return hc_streams_mode() != 0;
}

// acc + w*u with the product rounded before it is added, as in the separate kernels
static __device__ __forceinline__ float hc_streams_add_product(const float acc, const float w, const float u) {
#if defined(GGML_USE_HIP)
    // HIP's __fmul_rn and __fadd_rn are plain operations, which -ffp-contract=fast still fuses
#pragma clang fp contract(off)
    const float p = w*u;
    return acc + p;
#else
    return __fadd_rn(acc, __fmul_rn(w, u));
#endif // defined(GGML_USE_HIP)
}

// one thread per value n of the update: K old streams in, K new ones and n_read weighted sums of them out
// the sums are those of mul_mat_small_k, term by term
static __global__ void hc_streams_f32(
        const float * __restrict__ mix, const float * __restrict__ w, const float * __restrict__ r0, const float * __restrict__ r1,
        const float * streams, const float * update, const float * update2, float * dst, float * out0, float * out1,
        const int K, const int64_t N, const int s_mix) {
    ggml_cuda_pdl_lc();
    const int64_t n = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (n >= N) {
        return;
    }
    ggml_cuda_pdl_sync();

    float yv[MM_SMALL_K_MAX_K];
#pragma unroll
    for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
        yv[k] = k < K ? streams[n*K + k] : 0.0f;
    }
    const float u = update2 != nullptr ? update[n] + update2[n] : update[n];

    float nv[MM_SMALL_K_MAX_K];
#pragma unroll
    for (int m = 0; m < MM_SMALL_K_MAX_K; ++m) {
        nv[m] = 0.0f;
        if (m < K) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
                if (k < K) {
                    acc += mix[m*s_mix + k] * yv[k];
                }
            }
            nv[m] = hc_streams_add_product(acc, w[m], u);
            dst[n*K + m] = nv[m];
        }
    }

    const float * r[HC_STREAMS_MAX_READS] = { r0,   r1   };
    float       * o[HC_STREAMS_MAX_READS] = { out0, out1 };
#pragma unroll
    for (int j = 0; j < HC_STREAMS_MAX_READS; ++j) {
        if (o[j] != nullptr) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
                if (k < K) {
                    acc += r[j][k] * nv[k];
                }
            }
            o[j][n] = acc;
        }
    }
}

struct hc_streams_norm_args {
    const float * mix, * w, * streams, * update, * update2;
    float       * dst;
    const float * r[HC_STREAMS_MAX_READS];  // weights of the reads
    const float * g[HC_STREAMS_MAX_READS];  // weights behind their norms
    float       * o[HC_STREAMS_MAX_READS];  // the results, null: no such read
    block_q8_1  * q8[HC_STREAMS_MAX_READS]; // null: no q8_1 rows
    float         eps[HC_STREAMS_MAX_READS];
    int64_t       q8_stride;
    int           K, E, s_mix;
};

// GGML_CUDA_HC_STREAMS=2: as hc_streams_f32, and each read goes through its RMS_NORM and MUL here: the expressions and the reduction of
// rms_norm_f32<float, block_size, 1, true, true>. One block per token
template <int block_size>
static __global__ void __launch_bounds__(block_size, 1) hc_streams_norm_f32(const hc_streams_norm_args p) {
    ggml_cuda_pdl_lc();
    const int64_t c    = blockIdx.x;
    const int     i    = threadIdx.x;
    const bool    used = i < p.E/4;
    const int     K    = p.K;

    __shared__ float s_sum[HC_STREAMS_MAX_READS][32];

    ggml_cuda_pdl_sync();

    float xs[HC_STREAMS_MAX_READS][4] = {};
    if (used) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int64_t n = c*p.E + 4*i + l;
            float yv[MM_SMALL_K_MAX_K];
#pragma unroll
            for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
                yv[k] = k < K ? p.streams[n*K + k] : 0.0f;
            }
            const float u = p.update2 != nullptr ? p.update[n] + p.update2[n] : p.update[n];

            float nv[MM_SMALL_K_MAX_K];
#pragma unroll
            for (int m = 0; m < MM_SMALL_K_MAX_K; ++m) {
                nv[m] = 0.0f;
                if (m < K) {
                    float acc = 0.0f;
#pragma unroll
                    for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
                        if (k < K) {
                            acc += p.mix[m*p.s_mix + k] * yv[k];
                        }
                    }
                    nv[m] = hc_streams_add_product(acc, p.w[m], u);
                    p.dst[n*K + m] = nv[m];
                }
            }
#pragma unroll
            for (int j = 0; j < HC_STREAMS_MAX_READS; ++j) {
                if (p.o[j] != nullptr) {
                    float acc = 0.0f;
#pragma unroll
                    for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
                        if (k < K) {
                            acc += p.r[j][k] * nv[k];
                        }
                    }
                    xs[j][l] = acc;
                }
            }
        }
    }

    // every thread has read its inputs, so a result may take the place of the update
#pragma unroll
    for (int j = 0; j < HC_STREAMS_MAX_READS; ++j) {
        if (p.o[j] == nullptr) {
            continue;
        }
        const float4 x = make_float4(xs[j][0], xs[j][1], xs[j][2], xs[j][3]);
        float tmp = 0.0f;
        if (used) {
            tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum[j]);
        const float scale = rsqrtf(tmp / p.E + p.eps[j]);

        float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (used) {
            const float4 g = ((const float4 *) p.g[j])[i];
            y = make_float4(scale*x.x, scale*x.y, scale*x.z, scale*x.w);
            y.x *= g.x;
            y.y *= g.y;
            y.z *= g.z;
            y.w *= g.w;
            ((float4 *) (p.o[j] + c*p.E))[i] = y;
        }
        if (p.q8[j] != nullptr) {
            norm_store_q8_1(y, used, i, p.q8[j] + c*p.q8_stride);
        }
    }
}

struct hc_streams_match {
    const ggml_tensor * mix     = nullptr; // [K, K]
    const ggml_tensor * w       = nullptr; // [1, K]
    const ggml_tensor * streams = nullptr; // [K, N]
    const ggml_tensor * update  = nullptr; // [1, N]
    const ggml_tensor * add     = nullptr; // the new streams [K, N]
    ggml_tensor *       reshape = nullptr; // the update is a reshape of a sum that nothing else reads
    ggml_tensor *       sum     = nullptr;
    int                 i_mix   = -1;
    int                 i_w     = -1;
    int                 i_add   = -1;
    int                 n_read  = 0;
    int                 i_read[HC_STREAMS_MAX_READS] = {};
    int                 last    = -1;
};

// a model tensor or a view of one: the model reshapes the weights of the write
static bool hc_streams_weight(const ggml_tensor * t, const int64_t ne0, const int64_t ne1) {
    const ggml_tensor * leaf = t->view_src != nullptr ? t->view_src : t;
    return leaf->op == GGML_OP_NONE && (t == leaf || ggml_cuda_is_view_or_noop(t)) && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == 1 && t->ne[3] == 1;
}

// a plain F32 product of a weight [ne0, ne1] and a dense matrix. No check of the number of columns: the reorder must not depend on the batch size
static bool hc_streams_product(const ggml_tensor * t, const int64_t ne0, const int64_t ne1) {
    return t->op == GGML_OP_MUL_MAT && t->type == GGML_TYPE_F32 && t->view_src == nullptr && hc_streams_weight(t->src[0], ne0, ne1) &&
        t->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(t->src[1]) && ggml_is_contiguous(t) && t->src[1]->ne[0] == ne0 &&
        t->src[1]->ne[2] == 1 && t->src[1]->ne[3] == 1 && ggml_get_op_params_i32(t, 1) == GGML_HINT_NONE;
}

static int hc_streams_index(const ggml_cgraph * cgraph, const ggml_tensor * t, const int lo, const int hi) {
    for (int j = hi - 1; j >= lo; --j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// ggml_node_has_n_uses says no for every view. A reshape that one node reads is fine here: what it views is checked by its own use
static bool hc_streams_one_use(const ggml_cgraph * cgraph, const int j) {
    return ggml_node_get_use_count(cgraph, j) == 1 && (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
}

// the write that ends at the ADD at node a, and the reads after it within `ahead` nodes
static bool hc_streams_find(const ggml_cgraph * cgraph, const int a, const int back, const int ahead, hc_streams_match & m) {
    const ggml_tensor * add = cgraph->nodes[a];
    if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || add->view_src != nullptr || !ggml_is_contiguous(add)) {
        return false;
    }
    const ggml_tensor * pm = add->src[0];
    const ggml_tensor * pw = add->src[1];
    const int64_t K = add->ne[0];
    if (K < 2 || K > MM_SMALL_K_MAX_K || pm == pw || !hc_streams_product(pm, K, K) || !hc_streams_product(pw, 1, K) ||
            !ggml_are_same_shape(pm, add) || !ggml_are_same_shape(pw, add)) {
        return false;
    }
    m = {};
    m.mix     = pm->src[0];
    m.streams = pm->src[1];
    m.w       = pw->src[0];
    m.update  = pw->src[1];
    m.add     = add;
    m.i_add   = a;
    m.i_mix   = hc_streams_index(cgraph, pm, std::max(0, a - back), a);
    m.i_w     = hc_streams_index(cgraph, pw, std::max(0, a - back), a);
    if (m.i_mix < 0 || m.i_w < 0 || !ggml_node_has_n_uses(cgraph, m.i_mix, 1) || !ggml_node_has_n_uses(cgraph, m.i_w, 1)) {
        return false;
    }
    if (pw->src[1]->op == GGML_OP_RESHAPE && pw->src[1]->src[0]->op == GGML_OP_ADD) {
        ggml_tensor * sum = pw->src[1]->src[0];
        bool ok = sum->type == GGML_TYPE_F32 && ggml_is_contiguous(sum) && sum->view_src == nullptr;
        for (int s = 0; s < 2; ++s) {
            ok = ok && sum->src[s]->type == GGML_TYPE_F32 && ggml_are_same_shape(sum->src[s], sum) && ggml_is_contiguous(sum->src[s]);
        }
        const int i_sum     = ok ? hc_streams_index(cgraph, sum,        std::max(0, a - back), a) : -1;
        const int i_reshape = ok ? hc_streams_index(cgraph, pw->src[1], std::max(0, a - back), a) : -1;
        if (i_sum >= 0 && i_reshape >= 0 && ggml_node_has_n_uses(cgraph, i_sum, 1) && hc_streams_one_use(cgraph, i_reshape)) {
            m.sum     = sum;
            m.reshape = pw->src[1];
        }
    }
    m.last = a;
    for (int j = a + 1; j < cgraph->n_nodes && j <= a + ahead && m.n_read < HC_STREAMS_MAX_READS; ++j) {
        if (cgraph->nodes[j]->src[1] == add && hc_streams_product(cgraph->nodes[j], K, 1)) {
            m.i_read[m.n_read++] = j;
            m.last = j;
        }
    }
    return true;
}

// move node `from` to position `to` < from, if none of the nodes it passes makes or changes something it reads
static bool hc_streams_move_up(ggml_cgraph * cgraph, const int from, const int to) {
    const ggml_tensor * t = cgraph->nodes[from];
    for (int j = to; j < from; ++j) {
        const ggml_tensor * p = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src != nullptr && (src == p || src->view_src == p || (p->view_src != nullptr && !ggml_cuda_is_view_or_noop(p) &&
                    (p->view_src == src || p->view_src == src->view_src)))) {
                return false;
            }
        }
    }
    std::rotate(cgraph->nodes + to, cgraph->nodes + from, cgraph->nodes + from + 1);
    return true;
}

// move node `from` to right before node `end`, if none of the nodes it passes reads it
static bool hc_streams_move_down(ggml_cgraph * cgraph, const int from, const int end) {
    const ggml_tensor * t = cgraph->nodes[from];
    for (int j = from + 1; j < end; ++j) {
        const ggml_tensor * p = cgraph->nodes[j];
        if (p->view_src == t) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (p->src[s] != nullptr && (p->src[s] == t || p->src[s]->view_src == t)) {
                return false;
            }
        }
        // a node in between that writes the streams in place would change what t reads
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src != nullptr && p->view_src != nullptr && !ggml_cuda_is_view_or_noop(p) && (p->view_src == src || p->view_src == src->view_src)) {
                return false;
            }
        }
    }
    std::rotate(cgraph->nodes + from, cgraph->nodes + from + 1, cgraph->nodes + end);
    return true;
}

// RESHAPE -> RMS_NORM -> MUL of a read, which nothing else uses
struct hc_streams_norm {
    int reshape = -1;
    int norm    = -1;
    int mul     = -1;
};

static hc_streams_norm hc_streams_find_norm(const ggml_cgraph * cgraph, const int read, const int end) {
    hc_streams_norm res;
    const ggml_tensor * want = cgraph->nodes[read];
    for (int j = read + 1; j < end && res.mul < 0; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->src[0] != want) {
            continue;
        }
        if (res.reshape < 0 && t->op == GGML_OP_RESHAPE) {
            res.reshape = j;
        } else if (res.reshape >= 0 && res.norm < 0 && t->op == GGML_OP_RMS_NORM) {
            res.norm = j;
        } else if (res.norm >= 0 && t->op == GGML_OP_MUL) {
            res.mul = j;
        } else {
            break;
        }
        want = t;
    }
    if (res.mul < 0 || !ggml_node_has_n_uses(cgraph, read, 1) || !hc_streams_one_use(cgraph, res.reshape) || !ggml_node_has_n_uses(cgraph, res.norm, 1)) {
        return {};
    }
    return res;
}

void ggml_cuda_hc_streams_reorder(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (!hc_streams_enabled()) {
        return;
    }
    constexpr int back  = 256; // the mix product stands before the whole mixer or feed-forward part
    constexpr int ahead = 12;  // the second read stands behind the norm of the first one
    // all writes or none: the last layer of a prompt batch can be cropped to a few tokens, and a node count other than that of the
    // reserved graph costs a new reserve for each batch
    for (int a = 0; a < cgraph->n_nodes; ++a) {
        hc_streams_match m;
        if (cgraph->nodes[a]->op == GGML_OP_ADD && ggml_nbytes(cgraph->nodes[a]) > hc_streams_max_nbytes() && hc_streams_find(cgraph, a, back, ahead, m)) {
            return;
        }
    }
    for (int a = 0; a < cgraph->n_nodes; ++a) {
        hc_streams_match m;
        if (cgraph->nodes[a]->op != GGML_OP_ADD || !hc_streams_find(cgraph, a, back, ahead, m)) {
            continue;
        }
        const int lo = std::min(m.i_mix, m.i_w);
        const int hi = std::max(m.i_mix, m.i_w);
        // before the later one of the two products, which itself comes right before the ADD
        if (!hc_streams_move_down(cgraph, hi, a) || !hc_streams_move_down(cgraph, lo, a - 1)) {
            continue;
        }
        bool sum_moved = false;
        // the sum in front of its reshape in front of the products. If one of the two cannot move, it stays a kernel of its own
        if (m.sum != nullptr && hc_streams_move_down(cgraph, hc_streams_index(cgraph, m.reshape, std::max(0, a - back - 2), a), a - 2) &&
                hc_streams_move_down(cgraph, hc_streams_index(cgraph, m.sum, std::max(0, a - back - 2), a), a - 3)) {
            sum_moved = true;
        }
        int pos = a + 1;
        for (int j = 0; j < m.n_read; ++j) {
            if (m.i_read[j] != pos && !hc_streams_move_up(cgraph, m.i_read[j], pos)) {
                break;
            }
            ++pos;
        }
        if (hc_streams_mode() >= 2) { // the norms of the reads behind them
            const int n_read = pos - a - 1;
            for (int j = 0; j < n_read; ++j) {
                const hc_streams_norm nm = hc_streams_find_norm(cgraph, a + 1 + j, std::min(cgraph->n_nodes, pos + 32));
                if (nm.mul < 0 || !hc_streams_move_up(cgraph, nm.reshape, pos) || !hc_streams_move_up(cgraph, nm.norm, pos + 1) || !hc_streams_move_up(cgraph, nm.mul, pos + 2)) {
                    break;
                }
                pos += 3;
            }
        }
        // the kernel writes its results while it reads its inputs. The products in between are not written, so they need no longer life
        ggml_tensor * last    = cgraph->nodes[pos - 1];
        ggml_tensor * keep[3] = { cgraph->nodes[a]->src[0]->src[1], sum_moved ? m.sum->src[0] : cgraph->nodes[a]->src[1]->src[1], sum_moved ? m.sum->src[1] : nullptr };
        for (ggml_tensor * t : keep) {
            if (t != nullptr) {
                params->add_alloc_dep(params->user_data, t, last);
            }
        }
        a = pos - 1;
    }
}

static bool hc_streams_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// the reads of m behind each other, then their norms: all of them in the kernel with the norms. Returns the last node, -1 if it does not apply
static int hc_streams_try_norms(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const hc_streams_match & m, const ggml_tensor * update, const ggml_tensor * update2) {
    const int64_t K = m.add->ne[0];
    const int64_t N = m.add->ne[1];
    if (hc_streams_mode() < 2 || m.n_read == 0) {
        return -1;
    }
    hc_streams_norm_args p = {};
    int     last = m.i_read[m.n_read - 1];
    int64_t E    = 0;
    ggml_tensor * scratch[HC_STREAMS_MAX_READS] = {};
    for (int j = 0; j < m.n_read; ++j) {
        const hc_streams_norm nm = hc_streams_find_norm(cgraph, m.i_read[j], std::min(cgraph->n_nodes, last + 5));
        if (nm.mul < 0 || nm.reshape <= last) {
            return -1;
        }
        for (int k = last + 1; k <= nm.mul; ++k) { // nothing else in between
            if (k != nm.reshape && k != nm.norm && k != nm.mul && !ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                return -1;
            }
        }
        const ggml_tensor * read = cgraph->nodes[m.i_read[j]];
        const ggml_tensor * norm = cgraph->nodes[nm.norm];
        ggml_tensor *       mul  = cgraph->nodes[nm.mul];
        const ggml_tensor * g    = mul->src[1];
        E = j == 0 ? norm->ne[0] : E;
        if (((read->flags | cgraph->nodes[nm.reshape]->flags | norm->flags) & GGML_TENSOR_FLAG_OUTPUT) != 0 || (norm->flags & mul->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                cuda_ctx->stream_context().fork_at(norm) != nullptr || cuda_ctx->stream_context().fork_at(mul) != nullptr || ggml_cuda_internal_async_reads(*cuda_ctx, mul)) {
            return -1;
        }
        if (norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || norm->ne[0] != E || norm->ne[1]*E != N || norm->ne[2] != 1 || norm->ne[3] != 1 ||
                !ggml_are_same_shape(norm, mul) || !ggml_is_contiguous(mul) || g->ne[0] != E || ggml_nelements(g) != E || !ggml_is_contiguous(g) ||
                (uintptr_t) g->data % 16 != 0 || (uintptr_t) mul->data % 16 != 0) {
            return -1;
        }
        // a block writes its results after all its threads have read their values, other blocks may still read theirs
        for (const ggml_tensor * t : { (const ggml_tensor *) m.streams, (const ggml_tensor *) m.add, (const ggml_tensor *) m.mix, (const ggml_tensor *) m.w, (const ggml_tensor *) read->src[0], g }) {
            if (hc_streams_overlap(mul, t)) {
                return -1;
            }
        }
        for (const ggml_tensor * t : { update, update2 }) {
            if (t != nullptr && mul->data != t->data && hc_streams_overlap(mul, t)) {
                return -1;
            }
        }
        for (int l = 0; l < j; ++l) {
            if (mul->data == p.o[l] || hc_streams_overlap(mul, cgraph->nodes[m.i_read[l]]->src[0])) {
                return -1;
            }
        }
        p.r[j]   = (const float *) read->src[0]->data;
        p.g[j]   = (const float *) g->data;
        p.o[j]   = (float *) mul->data;
        p.eps[j] = ggml_get_op_params_f32(norm, 0);
        // [TAG_CONVERT_SCRATCH] the q8_1 rows, where rms_norm_f32 writes them too
        scratch[j] = ggml_cuda_convert_scratch(mul);
        last = nm.mul;
    }
    const int64_t T = N/E;
    // the separate norms take one float4 per thread for these lengths, see rms_norm_f32_dispatch
    if (T < 1 || T > HC_STREAMS_NORM_TOKENS || E % MATRIX_ROW_PADDING != 0 || E < 64 || E > 4096) {
        return -1;
    }
    if (m.n_read == 2 && p.o[0] < p.o[1] + N && p.o[1] < p.o[0] + N) {
        return -1;
    }
    p.q8_stride = E/QK8_1;
    for (int j = 0; j < m.n_read; ++j) {
        // the rows are written earlier than their norm stands in the graph
        bool apart = scratch[j] != nullptr;
        for (const ggml_tensor * t : { (const ggml_tensor *) m.streams, (const ggml_tensor *) m.add, update, update2 }) {
            apart = apart && (t == nullptr || !hc_streams_overlap(scratch[j], t));
        }
        for (int l = 0; l < m.n_read; ++l) {
            apart = apart && ((const char *) scratch[j]->data >= (const char *) (p.o[l] + N) || (const char *) p.o[l] >= (const char *) scratch[j]->data + ggml_nbytes(scratch[j]));
        }
        if (apart && cuda_ctx->curr_stream_no == 0 && T*p.q8_stride*(int64_t) sizeof(block_q8_1) <= (int64_t) ggml_nbytes(scratch[j])) {
            p.q8[j] = (block_q8_1 *) scratch[j]->data;
            cuda_ctx->convert_scratch_set(scratch[j], T, GGML_TYPE_Q8_1);
        }
    }
    p.mix     = (const float *) m.mix->data;
    p.w       = (const float *) m.w->data;
    p.streams = (const float *) m.streams->data;
    p.update  = (const float *) update->data;
    p.update2 = update2 != nullptr ? (const float *) update2->data : nullptr;
    p.dst     = (float *) m.add->data;
    p.K       = (int) K;
    p.E       = (int) E;
    p.s_mix   = (int) (m.mix->nb[1]/sizeof(float));

    const auto launch = [&](auto block) {
        constexpr int block_size = decltype(block)::value;
        const ggml_cuda_kernel_launch_params launch_params(dim3(T), block_size, 0, cuda_ctx->stream());
        ggml_cuda_kernel_launch(hc_streams_norm_f32<block_size>, launch_params, p);
    };
    const int64_t n4 = E/4;
    if (n4 <= 32) {
        launch(std::integral_constant<int, 32>{});
    } else if (n4 <= 128) {
        launch(std::integral_constant<int, 128>{});
    } else if (n4 <= 256) {
        launch(std::integral_constant<int, 256>{});
    } else if (n4 <= 512) {
        launch(std::integral_constant<int, 512>{});
    } else {
        launch(std::integral_constant<int, 1024>{});
    }
    return last;
}

int ggml_cuda_try_fuse_hc_streams(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    // the write starts at the first one of its two products, or at the sum that is its update
    const bool at_sum = cgraph->nodes[i]->op == GGML_OP_ADD;
    if (!hc_streams_enabled() || (cgraph->nodes[i]->op != GGML_OP_MUL_MAT && !at_sum) || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    // the nodes of the write follow each other, only views may stand between
    int a = -1;
    for (int j = i + 1, n = at_sum ? -1 : 0; j < cgraph->n_nodes && n < 2; ++j) {
        if (ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            continue;
        }
        if (cgraph->nodes[j]->op != (n <= 0 ? GGML_OP_MUL_MAT : GGML_OP_ADD)) {
            return 0;
        }
        a = j;
        ++n;
    }
    hc_streams_match m;
    if (a < 0 || cgraph->nodes[a]->op != GGML_OP_ADD || !hc_streams_find(cgraph, a, a - i, 0, m) || (at_sum ? m.sum != cgraph->nodes[i] : std::min(m.i_mix, m.i_w) != i)) {
        return 0;
    }
    if (at_sum && ((m.sum->flags | m.reshape->flags) & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }
    const ggml_tensor * update  = at_sum ? m.sum->src[0] : m.update;
    const ggml_tensor * update2 = at_sum ? m.sum->src[1] : nullptr;
    // the reads that follow at once
    for (int j = a + 1; j < cgraph->n_nodes && m.n_read < HC_STREAMS_MAX_READS; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (t->src[1] != m.add || !hc_streams_product(t, m.add->ne[0], 1)) {
            break;
        }
        m.i_read[m.n_read++] = j;
    }

    const int  n_read = m.n_read;
    const auto usable = [&](const int j) {
        const ggml_tensor * t = cgraph->nodes[j];
        return (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && (j == i || (cuda_ctx->stream_context().fork_at(t) == nullptr && !ggml_cuda_internal_async_reads(*cuda_ctx, t)));
    };
    const auto separate = [&] {
        cuda_ctx->hc_streams.separate += !at_sum; // without the sum the write is tried again at its first product
        return 0;
    };
    if (cuda_ctx->region_active || !usable(m.i_mix) || !usable(m.i_w) || !usable(a)) {
        return separate();
    }
    while (m.n_read > 0 && !usable(m.i_read[m.n_read - 1])) {
        --m.n_read;
    }
    // value n of every result depends on value n of the inputs only: streams in place are fine, anything else that overlaps is not
    if ((m.add->data != m.streams->data && hc_streams_overlap(m.add, m.streams)) || hc_streams_overlap(m.add, update) ||
            (update2 != nullptr && hc_streams_overlap(m.add, update2)) || hc_streams_overlap(m.add, m.mix) || hc_streams_overlap(m.add, m.w)) {
        return separate();
    }
    for (int j = 0; j < m.n_read; ++j) {
        const ggml_tensor * out = cgraph->nodes[m.i_read[j]];
        bool ok = !hc_streams_overlap(out, m.streams) && !hc_streams_overlap(out, m.add) && (out->data == update->data || !hc_streams_overlap(out, update)) &&
            (update2 == nullptr || out->data == update2->data || !hc_streams_overlap(out, update2));
        for (int l = 0; l < j; ++l) {
            ok = ok && !hc_streams_overlap(out, cgraph->nodes[m.i_read[l]]);
        }
        if (!ok) {
            m.n_read = j;
            break;
        }
    }

    const int64_t N = m.add->ne[1];
    const int     last_norm = n_read == m.n_read ? hc_streams_try_norms(cuda_ctx, cgraph, m, update, update2) : -1;
    if (N > 0 && last_norm < 0) {
        const auto weight = [&](const int j) { return j < m.n_read ? (const float *) cgraph->nodes[m.i_read[j]]->src[0]->data : nullptr; };
        const auto result = [&](const int j) { return j < m.n_read ? (float *) cgraph->nodes[m.i_read[j]]->data : nullptr; };
        const ggml_cuda_kernel_launch_params launch_params(dim3((N + HC_STREAMS_BLOCK_SIZE - 1)/HC_STREAMS_BLOCK_SIZE), HC_STREAMS_BLOCK_SIZE, 0, cuda_ctx->stream());
        ggml_cuda_kernel_launch(hc_streams_f32, launch_params,
            (const float *) m.mix->data, (const float *) m.w->data, weight(0), weight(1), (const float *) m.streams->data, (const float *) update->data, update2 != nullptr ? (const float *) update2->data : nullptr,
            (float *) m.add->data, result(0), result(1), (int) m.add->ne[0], N, (int) (m.mix->nb[1]/sizeof(float)));
    }
    cuda_ctx->hc_streams.joined++;
    cuda_ctx->hc_streams.sums += at_sum;
    cuda_ctx->hc_streams.reads += m.n_read;
    cuda_ctx->hc_streams.reads_separate += n_read - m.n_read;
    cuda_ctx->hc_streams.norms += last_norm >= 0 ? m.n_read : 0;
    return (last_norm >= 0 ? last_norm : m.n_read > 0 ? m.i_read[m.n_read - 1] : a) - i;
}

void ggml_cuda_hc_streams_report(const ggml_backend_cuda_context & ctx) {
    if (hc_streams_enabled()) {
        GGML_LOG_INFO("%s: GGML_CUDA_HC_STREAMS=%d: %lld writes in one kernel with %lld reads, %lld writes and %lld reads separate, %lld updates summed and %lld reads normed in it\n", __func__,
            hc_streams_mode(),
            (long long) ctx.hc_streams.joined, (long long) ctx.hc_streams.reads, (long long) ctx.hc_streams.separate, (long long) ctx.hc_streams.reads_separate,
            (long long) ctx.hc_streams.sums, (long long) ctx.hc_streams.norms);
    }
}

#else

void ggml_cuda_hc_streams_reorder(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) { GGML_UNUSED(cgraph); GGML_UNUSED(params); }

int ggml_cuda_try_fuse_hc_streams(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    GGML_UNUSED(cuda_ctx); GGML_UNUSED(cgraph); GGML_UNUSED(i);
    return 0;
}

void ggml_cuda_hc_streams_report(const ggml_backend_cuda_context & ctx) { GGML_UNUSED(ctx); }

#endif // !defined(GGML_USE_MUSA)
