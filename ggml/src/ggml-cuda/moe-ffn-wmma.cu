// SPDX-License-Identifier: AGPL-3.0-only
// GGML_HIP_MOE_FFN_WMMA=1 (default off): the routed feed-forward block of a MoE model in prompts on RDNA4,
//
//   MUL_MAT_ID (gate), MUL_MAT_ID (up), GLU (SwiGLU), MUL_MAT_ID (down), then the weighted sum over the used experts
//   GGML_HIP_MOE_FFN_SITU=1 (default off), on RDNA3 and RDNA4, a switch of its own: the block of Inkling 2, also with NVFP4 weights,
//   MUL_MAT_ID (gate and up in one matrix), the 11 nodes of the SiTU activation, MUL_MAT_ID (down), then the weighted sum
//
// in three launches after one sort of the routed ids: gate, up and their product, down, sum. The int8 path sorts the ids and quantizes its
// input once per product. The products use fp16 cooperative matrix instructions on dequantized weights and unquantized activations, so the
// result is not bit-identical to the int8 path; it is closer to the fp32 result.
#include "moe-ffn-wmma-fuse.cuh"
#include "mmid.cuh"

#ifdef GGML_USE_HIP

#include "moe-ffn-wmma.cuh"

#include <atomic>
#include <cstdlib>

static bool moe_ffn_wmma_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_HIP_MOE_FFN_WMMA");
        return e != nullptr && atoi(e) != 0;
    }();
    return enabled;
}

static bool moe_ffn_situ_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_HIP_MOE_FFN_SITU");
        return e != nullptr && atoi(e) != 0;
    }();
    return enabled;
}

static int64_t moe_ffn_wmma_min_tokens() {
    static const int64_t v = [] {
        const char * e = getenv("GGML_HIP_MOE_FFN_WMMA_MIN");
        return e != nullptr ? (int64_t) atoll(e) : (int64_t) 64;
    }();
    return v;
}

static bool moe_ffn_type_ok(const ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0;
}

// NVFP4 only for the block of Inkling 2: the other one passes no factors of the weights
static bool moe_ffn_weights_ok(const ggml_tensor * w, const bool nvfp4 = false) {
    return (moe_ffn_type_ok(w->type) || (nvfp4 && w->type == GGML_TYPE_NVFP4)) && ggml_is_contiguous(w) && w->ne[3] == 1 && w->ne[0] % (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_NVFP4 ? 64 : 256) == 0 &&
        (uintptr_t) w->data % 16 == 0;
}

// no factor for the weights, or one per expert
static bool moe_ffn_scale_ok(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return ggml_get_src_scale(mm, 1) == nullptr && (!s || (s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) && ggml_nelements(s) == mm->src[0]->ne[2]));
}

static bool moe_ffn_situ_match(const ggml_cgraph * cgraph, const int i, ggml_cuda_moe_ffn_wmma & m) {
    static constexpr ggml_op ops[] = {
        GGML_OP_MUL_MAT_ID, GGML_OP_VIEW, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL, GGML_OP_MUL_MAT_ID,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);
    if (i + n > cgraph->n_nodes) {
        return false;
    }
    int idx[n];
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k] || cgraph->nodes[i + k]->type != GGML_TYPE_F32) {
            return false;
        }
        idx[k] = i + k;
    }
    ggml_tensor ** nd = cgraph->nodes + i;
    const ggml_tensor * gu = nd[0], * gate = nd[1], * up = nd[7], * down = nd[12];
    const int64_t n_ff = gate->ne[0];
    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * x, const ggml_tensor * y) {
        return (t->src[0] == x && t->src[1] == y) || (t->src[0] == y && t->src[1] == x);
    };
    if (gate->view_src != gu || gate->view_offs != 0 || up->view_src != gu || up->view_offs != n_ff*sizeof(float) || gu->ne[0] != 2*n_ff ||
            !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[11]) || gate->nb[1] != gu->nb[1] || gate->nb[2] != gu->nb[2] ||
            up->nb[1] != gu->nb[1] || up->nb[2] != gu->nb[2] || gate->ne[1] != gu->ne[1] || gate->ne[2] != gu->ne[2] ||
            ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SIGMOID || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH ||
            nd[2]->src[0] != gate || nd[3]->src[0] != nd[2] || nd[4]->src[0] != nd[3] || nd[5]->src[0] != gate || !is_mul_of(nd[6], nd[4], nd[5]) ||
            nd[8]->src[0] != up || nd[9]->src[0] != nd[8] || nd[10]->src[0] != nd[9] || !is_mul_of(nd[11], nd[6], nd[10]) || down->src[1] != nd[11]) {
        return false;
    }
    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, n, ops, &out, 1) || !ggml_node_has_n_uses(cgraph, out, 1) || (down->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * x = gu->src[1], * ids = gu->src[2], * wg = gu->src[0], * wd = down->src[0];
    const int64_t n_embd = x->ne[0], n_tokens = x->ne[2], n_used = ids->ne[0];
    if (down->src[2] != ids || !ggml_is_contiguous(gu) || !ggml_is_contiguous(down) || !moe_ffn_weights_ok(wg, true) || !moe_ffn_weights_ok(wd, true) ||
            !moe_ffn_scale_ok(gu) || !moe_ffn_scale_ok(down) || wd->ne[2] != wg->ne[2] || wg->ne[1] != 2*n_ff || wd->ne[0] != n_ff ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[1] != 1 || x->ne[3] != 1 || (uintptr_t) x->data % 16 != 0 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0 || ids->ne[1] != n_tokens ||
            n_ff % (MOE_FFN_BM/2) != 0 || down->ne[0] % MOE_FFN_BM != 0 || n_embd % 4 != 0 ||
            wg->ne[2] + n_tokens*n_used/MOE_FFN_BN + 1 > 65535) { // grid
        return false;
    }
    m.gate = gu;
    m.up   = gu;
    m.down = down;
    m.next = i + n;
    m.situ = true;
    const int k[4] = { 2, 4, 8, 10 };
    for (int j = 0; j < 4; ++j) {
        m.s[j] = ggml_get_op_params_f32(nd[k[j]], 0);
        m.b[j] = ggml_get_op_params_f32(nd[k[j]], 1);
    }
    return true;
}

bool ggml_cuda_moe_ffn_wmma_match(const ggml_cgraph * cgraph, const int i, ggml_cuda_moe_ffn_wmma & m) {
    const ggml_tensor * a = cgraph->nodes[i];
    if (a->op != GGML_OP_MUL_MAT_ID || a->src[1]->ne[2] < moe_ffn_wmma_min_tokens()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (moe_ffn_situ_enabled() && (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) && moe_ffn_situ_match(cgraph, i, m)) {
        return true;
    }
    if (!moe_ffn_wmma_enabled() || !MOE_FFN_WMMA_CC(cc)) {
        return false;
    }
    int idx[4];
    int n = 0;
    for (int j = i; j < cgraph->n_nodes && n < 4; ++j) {
        const ggml_op op = cgraph->nodes[j]->op;
        if (op == GGML_OP_NONE || op == GGML_OP_RESHAPE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE) {
            continue;
        }
        idx[n++] = j;
    }
    if (n < 4) {
        return false;
    }
    const ggml_tensor * b    = cgraph->nodes[idx[1]];
    const ggml_tensor * glu  = cgraph->nodes[idx[2]];
    const ggml_tensor * down = cgraph->nodes[idx[3]];
    if (b->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || down->op != GGML_OP_MUL_MAT_ID ||
            glu->src[1] == nullptr || !((glu->src[0] == a && glu->src[1] == b) || (glu->src[0] == b && glu->src[1] == a)) || down->src[1] != glu) {
        return false;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    const ggml_tensor * x    = gate->src[1];
    const ggml_tensor * ids  = gate->src[2];
    if (up->src[1] != x || up->src[2] != ids || down->src[2] != ids) {
        return false;
    }
    for (const ggml_tensor * t : { gate, up, down }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !moe_ffn_weights_ok(t->src[0]) || ggml_get_src_scale(t, 0) != nullptr ||
                t->src[0]->ne[2] != gate->src[0]->ne[2]) {
            return false;
        }
    }
    for (int k = 0; k < 4; ++k) {
        if (!ggml_node_has_n_uses(cgraph, idx[k], 1) || (cgraph->nodes[idx[k]]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
    }
    const int64_t n_embd = x->ne[0], n_ff = gate->ne[0], n_tokens = x->ne[2], n_used = ids->ne[0];
    if (gate->src[0]->type != up->src[0]->type || !ggml_are_same_shape(gate->src[0], up->src[0]) ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[1] != 1 || x->ne[3] != 1 || (uintptr_t) x->data % 16 != 0 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0 || ids->ne[1] != n_tokens ||
            n_ff % (MOE_FFN_BM/2) != 0 || down->ne[0] % MOE_FFN_BM != 0 || down->src[0]->ne[0] != n_ff || n_embd % 4 != 0) {
        return false;
    }
    if (gate->src[0]->ne[2] + n_tokens*n_used/MOE_FFN_BN + 1 > 65535) { // grid
        return false;
    }
    m.gate = gate;
    m.up   = up;
    m.down = down;
    m.next = idx[3] + 1;
    return true;
}

// situ: one moe_ffn_situ or nothing
template <bool GU, typename... SITU>
static void moe_ffn_launch(const ggml_type type, const dim3 grid, cudaStream_t stream,
        const void * w0, const void * w1, const int64_t expert_bytes, const int64_t row_bytes, const ggml_cuda_mm_id_tile_spec * tiles,
        const int32_t * rows_in, const _Float16 * act, _Float16 * out, const int K, const int M, const SITU... situ) {
#define MOE_FFN_CASE(T) case T: \
        moe_ffn_wmma_kernel<T, GU, SITU...><<<grid, MOE_FFN_NTHREADS, 0, stream>>>((const uint8_t *) w0, (const uint8_t *) w1, expert_bytes, row_bytes, \
            tiles, rows_in, act, out, K, M, situ...); break
    if constexpr (sizeof...(SITU) > 0) {
        switch (type) {
            MOE_FFN_CASE(GGML_TYPE_Q4_K);
            MOE_FFN_CASE(GGML_TYPE_Q5_K);
            MOE_FFN_CASE(GGML_TYPE_Q6_K);
            MOE_FFN_CASE(GGML_TYPE_Q8_0);
            MOE_FFN_CASE(GGML_TYPE_NVFP4); // needs the factor per expert
            default: GGML_ABORT("fatal error");
        }
    } else {
        switch (type) {
            MOE_FFN_CASE(GGML_TYPE_Q4_K);
            MOE_FFN_CASE(GGML_TYPE_Q5_K);
            MOE_FFN_CASE(GGML_TYPE_Q6_K);
            MOE_FFN_CASE(GGML_TYPE_Q8_0);
            default: GGML_ABORT("fatal error");
        }
    }
#undef MOE_FFN_CASE
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_moe_ffn_wmma(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_ffn_wmma & m, const ggml_tensor * weights, ggml_tensor * dst) {
    const ggml_tensor * x   = m.gate->src[1];
    const ggml_tensor * ids = m.gate->src[2];
    const int64_t n_embd = x->ne[0], n_ff = m.situ ? m.gate->ne[0]/2 : m.gate->ne[0], n_out = m.down->ne[0], n_tokens = x->ne[2], n_used = ids->ne[0], n_rows = n_tokens*n_used;
    const int64_t n_experts = m.gate->src[0]->ne[2];
    const int si1 = ids->nb[1]/sizeof(int32_t);
    cudaStream_t stream = ctx.stream();

    const int64_t n_tiles = ggml_cuda_mm_ids_n_tiles(n_experts, n_rows, MOE_FFN_BN);
    ggml_cuda_pool_alloc<int32_t>  rows_in(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t>  rows_out(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t>  inv(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(), n_tiles);
    ggml_cuda_pool_alloc<_Float16> x16(ctx.pool(), n_tokens*n_embd);
    ggml_cuda_pool_alloc<_Float16> h16(ctx.pool(), n_rows*n_ff);

    // the down product in fp16 takes half of the memory of the down node: the half that dst does not touch
    const size_t d16_bytes = n_rows*n_out*sizeof(_Float16);
    char * const lo = (char *) m.down->data;
    char * const d0 = (char *) dst->data, * const d1 = d0 + ggml_nbytes(dst);
    const auto apart = [&](const char * p) { return d1 <= p || p + d16_bytes <= d0; };
    ggml_cuda_pool_alloc<_Float16> d16_pool(ctx.pool());
    _Float16 * d16 = (_Float16 *) (apart(lo) ? lo : lo + d16_bytes);
    if (!apart((const char *) d16)) {
        d16 = d16_pool.alloc(n_rows*n_out);
    }

    // the dst arguments: zeroed rows of skipped slots, overwritten below
    ggml_cuda_launch_mm_ids_helper(ctx.pool(), (const int32_t *) ids->data, rows_in.ptr, rows_out.ptr, tiles.ptr, n_experts, n_tokens, n_used,
        /*nchannels_y =*/ 1, MOE_FFN_BN, si1, /*sis1 =*/ 1, /*write_inverse =*/ false, m.down->data, n_out, n_out, n_out*n_used, GGML_TYPE_F32, stream);
    CUDA_CHECK(cudaGetLastError());

    const int nt = 256;
    moe_ffn_inv_kernel<<<(n_rows + nt - 1)/nt, nt, 0, stream>>>(rows_out.ptr, (const int32_t *) ids->data, inv.ptr, n_rows, n_used, si1);
    const int64_t n4 = n_tokens*n_embd/4;
    moe_ffn_f16_kernel<<<std::min<int64_t>((n4 + nt - 1)/nt, 4096), nt, 0, stream>>>((const float *) x->data, x16.ptr, n4);
    CUDA_CHECK(cudaGetLastError());

    const ggml_tensor * wg = m.gate->src[0], * wu = m.up->src[0], * wd = m.down->src[0];
    const dim3 grid_gu(2*n_ff/MOE_FFN_BM, n_tiles, 1), grid_down(n_out/MOE_FFN_BM, n_tiles, 1);
    if (m.situ) {
        const ggml_tensor * scale_gu = ggml_get_src_scale(m.gate, 0), * scale_down = ggml_get_src_scale(m.down, 0);
        moe_ffn_situ situ;
        for (int j = 0; j < 4; ++j) {
            situ.s[j] = m.s[j];
            situ.b[j] = m.b[j];
        }
        situ.w_scale = scale_gu ? (const float *) scale_gu->data : nullptr;
        moe_ffn_launch<true>(wg->type, grid_gu, stream, wg->data, (const char *) wg->data + n_ff*wg->nb[1], wg->nb[2], wg->nb[1], tiles.ptr, rows_in.ptr,
            x16.ptr, h16.ptr, n_embd, n_ff, situ);
        situ.w_scale = scale_down ? (const float *) scale_down->data : nullptr;
        moe_ffn_launch<false>(wd->type, grid_down, stream, wd->data, nullptr, wd->nb[2], wd->nb[1], tiles.ptr, nullptr, h16.ptr, d16, n_ff, n_out, situ);
    } else {
        moe_ffn_launch<true>(wg->type, grid_gu, stream, wg->data, wu->data, wg->nb[2], wg->nb[1], tiles.ptr, rows_in.ptr, x16.ptr, h16.ptr, n_embd, n_ff);
        moe_ffn_launch<false>(wd->type, grid_down, stream, wd->data, nullptr, wd->nb[2], wd->nb[1], tiles.ptr, nullptr, h16.ptr, d16, n_ff, n_out);
    }
    const float * wt = (const float *) weights->data;
    ggml_cuda_pool_alloc<float> wt_copy(ctx.pool());
    if ((const char *) wt < d1 && d0 < (const char *) wt + ggml_nbytes(weights)) {
        CUDA_CHECK(cudaMemcpyAsync(wt_copy.alloc(ggml_nelements(weights)), wt, ggml_nbytes(weights), cudaMemcpyDeviceToDevice, stream));
        wt = wt_copy.ptr;
    }
    moe_ffn_sum_kernel<<<dim3(n_tokens, (n_out + 4*128 - 1)/(4*128), 1), 128, 0, stream>>>(d16, inv.ptr, wt,
        (float *) dst->data, n_out, n_used, n_out);
    CUDA_CHECK(cudaGetLastError());

    static std::atomic<int64_t> calls{0};
    if (calls.fetch_add(1) == 0) {
        GGML_LOG_INFO("%s: fused fp16 expert kernels on (%s, %s / %s, %d tokens)\n", __func__,
            m.situ ? "GGML_HIP_MOE_FFN_SITU" : "GGML_HIP_MOE_FFN_WMMA", ggml_type_name(wg->type), ggml_type_name(wd->type), (int) n_tokens);
    }
}

#else

bool ggml_cuda_moe_ffn_wmma_match(const ggml_cgraph *, const int, ggml_cuda_moe_ffn_wmma &) {
    return false;
}

void ggml_cuda_op_moe_ffn_wmma(ggml_backend_cuda_context &, const ggml_cuda_moe_ffn_wmma &, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("fatal error");
}

#endif // GGML_USE_HIP
