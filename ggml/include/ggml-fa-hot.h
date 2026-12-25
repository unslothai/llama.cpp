// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Flash attention over a K/V cache that keeps some of its cells in a second type.
//
// The cells of K and V are cut into blocks of GGML_FA_HOT_BLOCK. A block is cold (its rows are read from K and V as usual) or
// hot (its rows are read from a pool of blocks of another type). One mask covers all cells, and the type changes only
// between blocks. The rows of K / V in a hot block are not read, they can hold anything.
#define GGML_FA_HOT_BLOCK 256

    //   hot:    1-D pool [n_rows*(n_embd_k + n_embd_v)]: n_rows K rows of all heads, then n_rows V rows of all heads
    //           (n_embd_k = K->ne[0]*K->ne[2]); [n_rows*n_embd_k] when V is a view of K, then V is the same view of the pool rows
    //   map:    I32 [ceil(n_kv/GGML_FA_HOT_BLOCK), K->ne[3]], pool block of each block of cells, -1 for a cold one
    //   n_rows: rows of the pool, a multiple of GGML_FA_HOT_BLOCK
    // a node made with a list of rows (ggml_flash_attn_ext_rows) keeps it: the list holds cells, the map stays per block of cells
    // a node with a pool is supported only by backends whose registry exports "ggml_backend_fa_hot"
    GGML_API void ggml_flash_attn_ext_set_hot(
            struct ggml_tensor * a,
            struct ggml_tensor * hot,
            struct ggml_tensor * map,
            int64_t              n_rows);

    // the list of rows of a node with a pool consists of whole blocks: for every b the entries [b*GGML_FA_HOT_BLOCK, (b + 1)*GGML_FA_HOT_BLOCK)
    // are all cells of one block in order, or all -1. Cells that must not be read are masked. Kernels that read K/V in place need it
    GGML_API void ggml_flash_attn_ext_set_hot_block_rows(struct ggml_tensor * a);

    // GET_ROWS of single heads out of such a cache: row r of a [n_embd_head, n_head*n_kv, n_stream] is head r % n_head of cell r/n_head.
    //   hot: [n_head*n_embd_head, n_rows] the pool rows of the same tensor (K or V), map: as above. Cells of hot blocks are read from hot
    GGML_API void ggml_get_rows_set_hot(
            struct ggml_tensor * a,
            struct ggml_tensor * hot,
            struct ggml_tensor * map,
            int64_t              n_head);

    // where the pool rows of a FLASH_ATTN_EXT node are; type is GGML_TYPE_COUNT without a pool
    struct ggml_fa_hot {
        enum ggml_type  type;
        const char    * k;    // K row r of head h: k + r*nbk1 + h*nbk2
        const char    * v;
        size_t          nbk1;
        size_t          nbk2;
        size_t          nbv1;
        size_t          nbv2;
        const int32_t * map;  // block b of stream s: map[s*n_map + b]
        int64_t         n_map;
        int64_t         n_rows;
        bool            block_rows; // see ggml_flash_attn_ext_set_hot_block_rows
    };

    GGML_API struct ggml_fa_hot ggml_flash_attn_ext_get_hot(const struct ggml_tensor * a);

#ifdef __cplusplus
}
#endif
