// SPDX-License-Identifier: AGPL-3.0-only
#include "gate-mul-add.cuh"
#include "unary.cuh"
#include "common-launch.cuh"

#include <cstdlib>

template <bool silu>
static __global__ void gate_mul_add_f32(const float * g, const float * x, const float * a, float * dst, const int64_t k,
                                        const int64_t n, const int64_t sg, const int64_t sx) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    const int64_t row = i / n;
    ggml_cuda_pdl_sync();
    const float gv = g[row*sg];
    const float s  = silu ? ggml_cuda_op_silu_single(gv) : 1.0f / (1.0f + expf(-gv));
    const float xv = x[row*sx + i % n];
    // rounded like the separate MUL and ADD: no contraction into an fma.
    // HIP's __fmul_rn/__fadd_rn are plain ops that -ffp-contract=fast still fuses.
#if defined(GGML_USE_HIP)
    {
#pragma clang fp contract(off)
        const float p = xv * s;
        dst[i] = a[i] + p;
    }
#else
    dst[i] = __fadd_rn(a[i], __fmul_rn(xv, s));
#endif
}

static bool gate_mul_add_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// in place is fine (each element reads t at its own index), a partial overlap is not
static bool gate_mul_add_alias_ok(const ggml_tensor * dst, const ggml_tensor * t) {
    return !gate_mul_add_overlap(dst, t) || (dst->data == t->data && ggml_are_same_shape(dst, t) && ggml_are_same_stride(dst, t));
}

int ggml_cuda_try_fuse_gate_mul_add(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = [] {
        const char * e = getenv("GGML_CUDA_DISABLE_GATE_MUL_ADD_FUSION");
        return e != nullptr && atoi(e) != 0;
    }();
    const ggml_tensor * unary = cgraph->nodes[i];
    if (disabled || unary->op != GGML_OP_UNARY || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_unary_op uop = ggml_get_unary_op(unary);
    if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU) {
        return 0;
    }
    const ggml_tensor * mul = cgraph->nodes[i + 1];
    ggml_tensor *       add = cgraph->nodes[i + 2];
    if (mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD || !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 2 })) {
        return 0;
    }
    const ggml_tensor * g = unary->src[0];
    const ggml_tensor * x = mul->src[0] == unary ? mul->src[1] : mul->src[1] == unary ? mul->src[0] : nullptr;
    const ggml_tensor * a = add->src[0] == mul ? add->src[1] : add->src[1] == mul ? add->src[0] : nullptr;
    if (x == nullptr || a == nullptr || x == unary || a == mul) {
        return 0;
    }
    if (g->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || unary->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
        return 0;
    }
    if (g->ne[0] != 1 || x->ne[0] < 2 || !ggml_are_same_shape(x, mul) || !ggml_are_same_shape(mul, add) || !ggml_are_same_shape(a, add) ||
        g->ne[1] != x->ne[1] || g->ne[2] != x->ne[2] || g->ne[3] != x->ne[3] || !ggml_is_contiguous_1(g) || !ggml_is_contiguous_1(x) ||
        x->nb[0] != sizeof(float) || !ggml_is_contiguous(a) || !ggml_is_contiguous(add)) {
        return 0;
    }
    if (gate_mul_add_overlap(add, g) || !gate_mul_add_alias_ok(add, a) || !gate_mul_add_alias_ok(add, x)) {
        return 0;
    }

    const int64_t k  = ggml_nelements(add);
    const int64_t n  = x->ne[0];
    const int64_t sg = g->nb[1] / sizeof(float);
    const int64_t sx = x->nb[1] / sizeof(float);
    constexpr int block = 256;
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3((k + block - 1) / block), dim3(block), 0, ctx.stream());
    if (uop == GGML_UNARY_OP_SILU) {
        ggml_cuda_kernel_launch(gate_mul_add_f32<true>, lp, (const float *) g->data, (const float *) x->data, (const float *) a->data,
                                (float *) add->data, k, n, sg, sx);
    } else {
        ggml_cuda_kernel_launch(gate_mul_add_f32<false>, lp, (const float *) g->data, (const float *) x->data, (const float *) a->data,
                                (float *) add->data, k, n, sg, sx);
    }
    return 2;
}
