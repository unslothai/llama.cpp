// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// LLAMA_KV_RESIDENT_DSA=1: attention over the windowed K/V of a DSA layer (--kv-resident), included by fattn.cu.
//
// The K/V rows outside the window are in host memory, and an attention kernel would read them over PCIe once per query tile.
// Here they cross the bus once per node, into pool memory, and the ordinary kernels run on the copy:
//   gather: n_kv_max > 0 (a few queries): the union of the cells the queries can see, in ascending cell order, with the mask
//           columns of these cells. The summation order is the one of the dense path.
//   copy:   n_kv_max == 0 (a prompt ubatch): all n_kv rows. Same kernel, shapes and values as without the window.
// K/V that are fully in VRAM are left to the ordinary path.
namespace kv_resident_dsa {

static bool enabled() {
    static const bool value = [] {
        const char * env = getenv("LLAMA_KV_RESIDENT_DSA");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return value;
}

// one warp per row. cells == nullptr: row i is cell i. A negative cell is padding: its mask column is -inf, the row reads cell 0
static __global__ void copy_rows(
        const int32_t * __restrict__ cells, const int n_rows, const size_t row_bytes,
        const char * __restrict__ K_src, char * __restrict__ K_dst,
        const char * __restrict__ V_src, char * __restrict__ V_dst) {
    const int64_t i = (int64_t(blockIdx.x)*blockDim.x + threadIdx.x)/WARP_SIZE;
    if (i >= n_rows) {
        return;
    }
    const int     lane = threadIdx.x % WARP_SIZE;
    const int64_t c    = cells ? max(cells[i], 0) : i;
    fattn_kv_resident_copy_row_warp(K_dst + i*row_bytes, K_src + c*row_bytes, row_bytes, lane);
    fattn_kv_resident_copy_row_warp(V_dst + i*row_bytes, V_src + c*row_bytes, row_bytes, lane);
}

static __global__ void copy_mask_cols(
        const int32_t * __restrict__ cells, const int n_rows, const int n_queries,
        const half * __restrict__ src, const int64_t s1, half * __restrict__ dst) {
    const int64_t k = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (k >= int64_t(n_rows)*n_queries) {
        return;
    }
    const int32_t c = cells[k % n_rows];
    dst[k] = c >= 0 ? src[(k/n_rows)*s1 + c] : half(-INFINITY);
}

static void launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const best_fattn_kernel kernel) {
    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:    ggml_cuda_flash_attn_ext_tile(ctx, dst);    break;
        case BEST_FATTN_KERNEL_VEC:     ggml_cuda_flash_attn_ext_vec(ctx, dst);     break;
        case BEST_FATTN_KERNEL_MMA_F16: ggml_cuda_flash_attn_ext_mma_f16(ctx, dst); break;
        case BEST_FATTN_KERNEL_NONE:    GGML_ABORT("fatal error");
    }
}

static bool try_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const best_fattn_kernel kernel) {
    if (!enabled() || dst->op != GGML_OP_FLASH_ATTN_EXT || kernel == BEST_FATTN_KERNEL_NONE) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!ggml_cuda_tensor_is_kv_resident(K) || !ggml_cuda_tensor_is_kv_resident(V) ||
            K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || dst->src[5] != nullptr || ggml_flash_attn_ext_has_bias(dst) ||
            !ggml_cuda_kv_resident_is_cell_rows(K) || !ggml_cuda_kv_resident_is_cell_rows(V) || K->nb[1] != V->nb[1] ||
            Q->ne[3] != 1 || !mask || mask->type != GGML_TYPE_F16 || mask->ne[0] != K->ne[1] || mask->ne[1] < Q->ne[1] ||
            mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }

    const int64_t n_kv      = K->ne[1];
    const int64_t n_queries = Q->ne[1];
    const size_t  row_bytes = K->nb[1];
    const auto in_vram = [&](const ggml_tensor * t) {
        return ggml_backend_cuda_kv_resident_in_vram(t->buffer ? t->buffer : t->view_src->buffer, t->data, n_kv*row_bytes);
    };
    if (in_vram(K) && in_vram(V)) {
        return false;
    }

    const int64_t n_top  = ggml_get_op_params_i32(dst, 4);
    const int64_t n_cap  = GGML_PAD(n_top*n_queries, FATTN_KQ_STRIDE);
    const bool    gather = n_top > 0 && n_queries <= 8 && n_cap < n_kv;
    const int64_t n_rows = gather ? n_cap : n_kv;

    static bool logged[2] = { false, false };
    if (!logged[gather]) {
        logged[gather] = true;
        GGML_LOG_INFO("CUDA: kv-resident DSA %s active (LLAMA_KV_RESIDENT_DSA=1, n_kv=%lld, queries=%lld, rows=%lld, %.2f MiB)\n",
            gather ? "row gather" : "prompt copy", (long long) n_kv, (long long) n_queries, (long long) n_rows, 2.0*n_rows*row_bytes/1024/1024);
    }

    // the mask may still be pending, planned as row lists of this node
    ggml_cuda_qsa_topk_sparse_prepare(ctx, dst, false);

    cudaStream_t     stream = ctx.stream();
    ggml_cuda_pool & pool   = ctx.pool();

    ggml_cuda_pool_alloc<char>    K_rows(pool, n_rows*row_bytes);
    ggml_cuda_pool_alloc<char>    V_rows(pool, n_rows*row_bytes);
    ggml_cuda_pool_alloc<half>    mask_cols(pool);
    ggml_cuda_pool_alloc<int32_t> cells(pool);

    constexpr int threads = 256;
    if (gather) {
        mask_cols.alloc(n_rows*n_queries);
        cells.alloc(n_rows + 1 + FATTN_COMPACT_MASK_MAX_CHUNKS);
        // one list for all queries: ascending, padded with -1
        ggml_cuda_flash_attn_ext_compact_mask(mask, cells.ptr, cells.ptr + n_rows, n_queries, n_queries == 1 ? 1 : 8, n_rows, stream, cells.ptr + n_rows + 1);
        copy_mask_cols<<<(n_rows*n_queries + threads - 1)/threads, threads, 0, stream>>>(
            cells.ptr, n_rows, n_queries, (const half *) mask->data, mask->nb[1]/sizeof(half), mask_cols.ptr);
        CUDA_CHECK(cudaGetLastError());
    }
    constexpr int rows_per_block = threads/WARP_SIZE;
    copy_rows<<<(n_rows + rows_per_block - 1)/rows_per_block, threads, 0, stream>>>(
        cells.ptr, n_rows, row_bytes, (const char *) K->data, K_rows.ptr, (const char *) V->data, V_rows.ptr);
    CUDA_CHECK(cudaGetLastError());

    ggml_tensor K_tmp    = *K;
    ggml_tensor V_tmp    = *V;
    ggml_tensor mask_tmp = *mask;
    ggml_tensor dst_tmp  = *dst;

    K_tmp.data = K_rows.ptr;
    V_tmp.data = V_rows.ptr;
    for (ggml_tensor * t : { &K_tmp, &V_tmp }) {
        t->buffer    = nullptr;
        t->view_src  = nullptr;
        t->view_offs = 0;
        t->ne[1]     = n_rows;
        t->nb[3]     = n_rows*t->nb[1];
    }
    if (gather) {
        mask_tmp.data      = mask_cols.ptr;
        mask_tmp.buffer    = nullptr;
        mask_tmp.view_src  = nullptr;
        mask_tmp.view_offs = 0;
        mask_tmp.ne[0]     = n_rows;
        mask_tmp.ne[1]     = n_queries;
        mask_tmp.nb[1]     = n_rows*sizeof(half);
        mask_tmp.nb[2]     = n_queries*mask_tmp.nb[1];
        mask_tmp.nb[3]     = mask_tmp.nb[2];
        dst_tmp.src[3]     = &mask_tmp;
        ggml_flash_attn_ext_set_n_kv_max(&dst_tmp, 0);
    }
    dst_tmp.src[1] = &K_tmp;
    dst_tmp.src[2] = &V_tmp;

    launch(ctx, &dst_tmp, gather ? ggml_cuda_get_best_fattn_kernel(ctx.device, &dst_tmp) : kernel);
    return true;
}

} // namespace kv_resident_dsa
