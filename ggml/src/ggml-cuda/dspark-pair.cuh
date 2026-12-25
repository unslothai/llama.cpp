// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-reduce.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

// One block per vocabulary row, as in both original four-warp Q8_0 MMVQs.
// Each lane reads one 8-byte weight fragment once for both independent dots.
static __global__ void dspark_pair_q8(const block_q8_0 * __restrict__ w, const block_q8_1 * __restrict__ x,
                                     const block_q8_1 * __restrict__ y, float * __restrict__ out) {
    constexpr int nk = 2304/QK8_0;
    static_assert(QK8_0 == 32 && QK8_1 == 32 && VDR_Q8_0_Q8_1_MMVQ == 2, "Q8_0 MMVQ geometry");
    const int tid = 32*threadIdx.y + threadIdx.x;
    const int iq = 2*(tid % 4);
    float ax = 0.0f, ay = 0.0f;
#pragma unroll
    for (int k = tid/4; k < nk; k += 32) {
        const block_q8_0 & b = w[blockIdx.x*nk+k];
        const int v[2] = { get_int_b2(b.qs, iq), get_int_b2(b.qs, iq+1) };
        const int u[2] = { get_int_b4(x[k].qs, iq), get_int_b4(x[k].qs, iq+1) };
        const int t[2] = { get_int_b4(y[k].qs, iq), get_int_b4(y[k].qs, iq+1) };
        ax += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, b.d, __low2half(x[k].ds));
        ay += vec_dot_q8_0_q8_1_impl<float, 2>(v, t, b.d, __low2half(y[k].ds));
    }

    __shared__ float2 partial[3][32];
    if (threadIdx.y) {
        partial[threadIdx.y-1][threadIdx.x] = make_float2(ax, ay);
    }
    __syncthreads();
    if (!threadIdx.y) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            ax += partial[i][threadIdx.x].x;
            ay += partial[i][threadIdx.x].y;
        }
        ax = warp_reduce_sum<32>(ax);
        ay = warp_reduce_sum<32>(ay);
        if (!threadIdx.x) {
            out[blockIdx.x] = ay + ax;
        }
    }
}

// Both products must be private to the same ordered sum. The first product's
// output is live until that sum, so it can hold the quantized hidden row.
static int dspark_pair_find(const ggml_cgraph * g, int i, ggml_backend_buffer_type_t buft) {
    auto local = [buft](const ggml_tensor * t) {
        return t && t->data && t->buffer && t->buffer->buft == buft && ggml_is_contiguous(t);
    };
    auto overlaps = [](const ggml_tensor * x, const ggml_tensor * y) {
        const uintptr_t l = (uintptr_t) x->data, r = (uintptr_t) y->data;
        return l < r + ggml_nbytes(y) && r < l + ggml_nbytes(x);
    };
    auto column = [&](const ggml_tensor * t, int width) {
        return local(t) && t->type == GGML_TYPE_F32 && t->ne[0] == width && ggml_nrows(t) == 1;
    };
    const ggml_tensor * a = g->nodes[i];
    const ggml_tensor * w = a->src[0];
    if (a->op != GGML_OP_MUL_MAT || a->src[2] || !column(a, 201024) || !local(w) || w->op != GGML_OP_NONE ||
        w->type != GGML_TYPE_Q8_0 || w->ne[0] != 2304 || w->ne[1] != 201024 || !ggml_is_matrix(w) ||
        !column(a->src[1], 2304) || a->src[1]->op != GGML_OP_VIEW || overlaps(a, a->src[1]) ||
        overlaps(a, w) || !ggml_node_has_n_uses(g, i, 1) || !(a->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return -1;
    }
    for (int j = i+1; j+1 < g->n_nodes && j <= i+32; ++j) {
        const ggml_tensor * b = g->nodes[j];
        if (b->op == GGML_OP_MUL_MAT && b->src[0] == w) {
            const ggml_tensor * sum = g->nodes[j+1];
            const ggml_tensor * corr = b->src[1];
            if (j < i+3 || b->src[2] || sum->op != GGML_OP_ADD || sum->src[0] != a || sum->src[1] != b || sum->view_src ||
                !column(b, 201024) || !column(sum, 201024) || !column(corr, 2304) ||
                corr != g->nodes[j-1] || corr->op != GGML_OP_ADD || !corr->src[1] ||
                corr->src[0] != g->nodes[j-2] || corr->src[0]->op != GGML_OP_MUL_MAT ||
                strcmp(corr->src[1]->name, "dspark_hidden_out.bias") != 0 ||
                !(b->flags & sum->flags & GGML_TENSOR_FLAG_COMPUTE) || !ggml_node_has_n_uses(g, j, 1) ||
                overlaps(b, a) || overlaps(b, corr) || overlaps(a, corr) || overlaps(b, w) || overlaps(sum, w) ||
                (overlaps(sum, a) && overlaps(sum, b))) {
                return -1;
            }
            return j;
        }
        // Only cross the ordinary single-stream operations of the correction MLP.
        switch (b->op) {
            case GGML_OP_VIEW:     case GGML_OP_CONT:    case GGML_OP_FILL:
            case GGML_OP_SUB:      case GGML_OP_MUL:     case GGML_OP_ADD:
            case GGML_OP_GET_ROWS: case GGML_OP_CONCAT:  case GGML_OP_UNARY:
            case GGML_OP_MUL_MAT:
                break;
            default:
                return -1;
        }
        if (b->data && (overlaps(b, a) || overlaps(b, w))) {
            return -1;
        }
    }
    return -1;
}

static bool dspark_pair_enabled() {
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_DSPARK_PAIR");
        return s && strcmp(s, "1") == 0;
    }();
    return on;
}

// The src1 cache comes from a separate pin: release it when the context has one, and build without it otherwise.
template<class Ctx>
static auto dspark_pair_release_src1_cache(Ctx & ctx, int) -> decltype(ctx.src1_cache.release(), void()) {
    ctx.src1_cache.release();
}
template<class Ctx>
static void dspark_pair_release_src1_cache(Ctx &, long) {}

static void dspark_pair_pack(ggml_backend_cuda_context & ctx, const ggml_tensor * in, block_q8_1 * dst) {
    constexpr int k = 2304, pad = GGML_PAD(k, MATRIX_ROW_PADDING);
    dspark_pair_release_src1_cache(ctx, 0);
    quantize_row_q8_1_cuda(in->data, in->type, dst, k, k,k,k, pad, 1,1,1, ctx.stream());
}

struct dspark_pair {
    int second = -1;

    bool run(ggml_backend_cuda_context & ctx, ggml_cgraph * g, int & i) {
        ggml_tensor * node = g->nodes[i];
        if (second < 0) {
            if (node->op != GGML_OP_MUL_MAT || node->ne[0] != 201024 ||
                ggml_cuda_info().device_count != 1 || ggml_cuda_info().physical_device_count != 1 ||
                ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty()) {
                return false;
            }
            const int cc = ggml_cuda_info().devices[ctx.device].cc;
            if (cc != GGML_CUDA_CC_AMPERE_GA10X && cc != GGML_CUDA_CC_ADA_LOVELACE && cc != GGML_CUDA_CC_BLACKWELL) {
                return false;
            }
            if (ggml_cuda_internal_async_open(ctx)) {
                return false;
            }
            second = dspark_pair_find(g, i, ggml_backend_cuda_buffer_type(ctx.device));
            if (second < 0) {
                return false;
            }
            dspark_pair_pack(ctx, node->src[1], (block_q8_1 *) node->data);
            return true;
        }
        if (i < second) {
            return false;
        }
        GGML_ASSERT(i == second);
        ggml_tensor * sum = g->nodes[++i];
        auto * row = (block_q8_1 *) sum->src[0]->data;
        constexpr size_t blocks = GGML_PAD(2304, MATRIX_ROW_PADDING)/QK8_1;
        // The allocator may give the sum either operand's buffer. Use the other
        // one as scratch, copying only a 2880-byte packed row when necessary.
        const uintptr_t p = (uintptr_t) row, q = (uintptr_t) sum->data;
        if (p < q + ggml_nbytes(sum) && q < p + ggml_nbytes(sum->src[0])) {
            CUDA_CHECK(cudaMemcpyAsync(node->data, row, blocks*sizeof(*row), cudaMemcpyDeviceToDevice, ctx.stream()));
            row = (block_q8_1 *) node->data;
        }
        dspark_pair_pack(ctx, node->src[1], row + blocks);
        dspark_pair_q8<<<201024, dim3(32,4), 0, ctx.stream()>>>(
            (const block_q8_0 *) node->src[0]->data, row, row + blocks, (float *) sum->data);
        CUDA_CHECK(cudaGetLastError());
        second = -1;
        {   // GGML_CUDA_DSPARK_PAIR_TRACE=1: count fused launches recorded on the host (eager runs and graph captures)
            static const bool tr = [] { const char * t = getenv("GGML_CUDA_DSPARK_PAIR_TRACE"); return t && strcmp(t, "1") == 0; }();
            static long long hits = 0;
            if (tr && (++hits <= 3 || hits % 100 == 0)) {
                fprintf(stderr, "dspark_pair: fused launch %lld\n", hits);
            }
        }
        return true;
    }
};
