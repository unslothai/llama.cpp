// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "models.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

ggml_tensor * mtmd_graph_muse_glimmer::build_mm(ggml_tensor * w, ggml_tensor * x) const {
    ggml_tensor * cur = ggml_mul_mat(ctx0, w, x);
    ggml_prec_set_acc(cur, GGML_PREC_BF16);
    return cur;
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
std::vector<mtmd_graph_muse_glimmer::window> mtmd_graph_muse_glimmer::get_windows(int grid_w, int grid_h, int win) {
    std::vector<window> res;
    const int full_w = grid_w / win * win;
    const int full_h = grid_h / win * win;
    // full windows, then the ones cut at the right, at the bottom and in the corner
    for (int part = 0; part < 4; part++) {
        const bool cut_w = part & 1;
        const bool cut_h = part & 2;
        for (int y = cut_h ? full_h : 0; y < (cut_h ? grid_h : full_h); y += win) {
            for (int x = cut_w ? full_w : 0; x < (cut_w ? grid_w : full_w); x += win) {
                res.push_back({ x, y, std::min(win, grid_w - x), std::min(win, grid_h - y) });
            }
        }
    }
    return res;
}

std::vector<float> mtmd_graph_muse_glimmer::get_pos_edge(int n_out, int n_table) {
    std::vector<float> res(n_out);
    for (int i = 0; i < n_out; i++) {
        const float src = (i + 0.5f) * n_table / n_out - 0.5f;
        res[i] = 1.0f - std::max({ 0.0f, -src, src - (n_table - 1) });
    }
    return res;
}

bool mtmd_graph_muse_glimmer::use_dense_mask() {
    const char * env = std::getenv("MTMD_MUSE_DENSE_MASK");
    return env != nullptr && std::strcmp(env, "1") == 0;
}
// SPDX-SnippetEnd

// MuseGlimmer vision encoder: 50-layer ViT with 2D RoPE, sparse block-diagonal
// window attention (every 4th + last layer global), pixel-shuffle downsample, then
// adapter MLP + LLM's vision_projection.
//
// Several quantities are precomputed on host and fed as named graph inputs (filled in
// mtmd-subcontext.cpp set_input, PROJECTOR_TYPE_MUSE_GLIMMER branch):
//   muse_glimmer_pos_w/_h [n_tok] i32         : 1-indexed RoPE positions (sparse-permuted order)
//   muse_glimmer_sp_perm  [n_tok] i32         : window grouping permutation (applied after ln_pre)
//   muse_glimmer_inv_perm [n_tok] i32         : inverse of sp_perm (applied after blocks)
//   muse_glimmer_ds_perm  [n_tok] i32         : pixel-shuffle gather (original order)
//   muse_glimmer_pos_edge [w, h] f32          : weight of the resized position table, below 1 at the picture edge
//   attn_mask             [n_tok, n_tok] f32 (f16 with flash attn) : block-diagonal window mask, only with MTMD_MUSE_DENSE_MASK=1
// The sparse layers attend per window without a mask: over all patches it takes n_tok^2 values, 1 GiB on the host for 4096 tokens.
ggml_cgraph * mtmd_graph_muse_glimmer::build() {
    GGML_ASSERT(n_batch == 1 || n_batch == 2);

    const int ds = hparams.n_merge;                      // pixel-shuffle downsample factor (2)
    const int sf = hparams.muse_glimmer_sparse_factor;   // 4
    const int pf = img_batch->is_video ? hparams.video_pool_factor : 1;
    GGML_ASSERT(n_patches_x % (ds * pf) == 0 && n_patches_y % (ds * pf) == 0);

    const int n_tok     = n_patches;
    const int pooled_x  = n_patches_x / pf;
    const int pooled_y  = n_patches_y / pf;
    const int n_pooled  = pooled_x * pooled_y;
    const int n_out     = (pooled_x / ds) * (pooled_y / ds);
    const float rope_base = hparams.rope_theta;  // 10000

    auto inp_i32 = [&](const char * name, int64_t n) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
        ggml_set_name(t, name);
        ggml_set_input(t);
        return t;
    };

    ggml_tensor * pos_w    = inp_i32("muse_glimmer_pos_w",    n_tok);
    ggml_tensor * pos_h    = inp_i32("muse_glimmer_pos_h",    n_tok);
    ggml_tensor * sp_perm  = inp_i32("muse_glimmer_sp_perm",  n_tok);
    ggml_tensor * inv_perm = inp_i32("muse_glimmer_inv_perm", n_tok);
    ggml_tensor * ds_perm  = inp_i32("muse_glimmer_ds_perm",  n_pooled);

    const bool dense_mask = use_dense_mask();
    ggml_tensor * sp_mask = dense_mask ? build_inp_attn_mask(n_tok, n_tok) : nullptr;

    // patchify + bilinear-resized learned pos-emb
    const int n_per_side = (int) std::sqrt(model.position_embeddings->ne[1]);
    const bool swap_pos_wh = model.proj_type == PROJECTOR_TYPE_MUSE_GLIMMER;
    const int pos_w_out = swap_pos_wh ? n_patches_y : n_patches_x;
    const int pos_h_out = swap_pos_wh ? n_patches_x : n_patches_y;
    ggml_tensor * pos_embd = ggml_reshape_3d(ctx0, model.position_embeddings, n_embd, n_per_side, n_per_side);
    pos_embd = ggml_permute(ctx0, pos_embd, 2, 0, 1, 3);
    pos_embd = ggml_interpolate(ctx0, pos_embd, pos_w_out, pos_h_out, n_embd, 1, GGML_SCALE_MODE_BILINEAR);
    if (pos_w_out > n_per_side || pos_h_out > n_per_side) {
        // the reference reads zeros outside the table, ggml_interpolate repeats the edge: both taps of an edge patch
        // read the same entry, so a weight per column and row gives the reference value
        ggml_tensor * edge = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, pos_w_out, pos_h_out);
        ggml_set_name(edge, "muse_glimmer_pos_edge");
        ggml_set_input(edge);
        pos_embd = ggml_mul(ctx0, pos_embd, edge);
    }
    pos_embd = ggml_permute(ctx0, pos_embd, 1, 2, 0, 3);
    pos_embd = ggml_cont_2d(ctx0, pos_embd, n_embd, n_tok);

    // Exact pt=2 temporal Conv3d via (patch_embeddings_0, patch_embeddings_1) when available;
    // falls back to temporal-average conv2d for legacy folded mmproj files without patch_embeddings_1.
    ggml_tensor * x = nullptr;
    if (model.patch_embeddings_1 != nullptr) {
        x = build_inp_temporal_merge();                                        // [n_patches_x, n_patches_y, n_embd, 1]
        x = ggml_reshape_2d(ctx0, x, n_tok, n_embd);
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x));                          // [n_embd, n_tok]
    } else if (n_batch == 2) {
        ggml_tensor * inp_raw = build_inp_raw();
        const size_t nb1 = ggml_row_size(inp_raw->type, img.nx());
        const size_t nb2 = ggml_row_size(inp_raw->type, img.nx() * img.ny());
        ggml_tensor * inp_0 = ggml_view_3d(ctx0, inp_raw, img.nx(), img.ny(), 3, nb1, nb2, 0);
        ggml_tensor * inp_1 = ggml_view_3d(ctx0, inp_raw, img.nx(), img.ny(), 3, nb1, nb2, nb2 * 3);
        ggml_tensor * inp_avg = ggml_scale(ctx0, ggml_add(ctx0, inp_0, inp_1), 0.5f);
        x = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_avg, patch_size, patch_size, 0, 0, 1, 1);
        x = ggml_reshape_2d(ctx0, x, n_tok, n_embd);
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x));                          // [n_embd, n_tok]
    } else {
        x = build_inp();                                                       // [n_embd, n_tok, 1]
    }
    x = ggml_add(ctx0, x, pos_embd);
    cb(x, "after_posemb", -1);

    // group patches into pgrid x pgrid windows (sparse attention order)
    x = ggml_get_rows(ctx0, x, sp_perm);
    cb(x, "after_sp_perm", -1);

    // sparse layers attend inside their window, global layers (every sf-th and last) over all patches
    build_vit_opts opts;
    opts.attn_mask_layers.resize(n_layer, nullptr);
    opts.attn_windows_layers.resize(n_layer, false);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_global = (il == n_layer - 1) || ((il + 1) % sf == 0);
        opts.attn_mask_layers[il]    = is_global ? nullptr : sp_mask;
        opts.attn_windows_layers[il] = !is_global && !dense_mask;
    }
    for (const auto & w : get_windows(n_patches_x, n_patches_y, n_per_side)) {
        const int64_t n = (int64_t) w.w * w.h;
        if (opts.attn_windows.empty() || opts.attn_windows.back().first != n) {
            opts.attn_windows.push_back({ n, 0 });
        }
        opts.attn_windows.back().second++;
    }

    // 2D RoPE: first half of head_dim uses width pos, second half uses height pos
    auto add_pos = [&](ggml_tensor * cur, const mtmd_layer &) {
        return build_rope_2d(ctx0, cur, pos_w, pos_h, rope_base, false);
    };

    // pre_ln, per-layer transformer, post_ln (all inside build_vit); reference uses exact (erf) GELU
    x = build_vit(x, n_tok, NORM_TYPE_NORMAL, FFN_GELU_ERF, nullptr, add_pos, opts);

    // un-permute back to original raster grid order (post_ln is token-wise, so inv_perm commutes with it)
    x = ggml_get_rows(ctx0, x, inv_perm);
    cb(x, "after_inv_perm", -1);

    // 1.5+ video spatial compression: contiguous pf x pf average pool of raster-order patch grid before pixel shuffle
    if (pf > 1) {
        x = ggml_reshape_3d(ctx0, x, n_embd, n_patches_x, n_patches_y);        // [C, W, H]
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 2, 0, 1, 3));                // [W, H, C]
        x = ggml_pool_2d(ctx0, x, GGML_OP_POOL_AVG, pf, pf, pf, pf, 0, 0);     // [W/pf, H/pf, C]
        x = ggml_permute(ctx0, x, 1, 2, 0, 3);                                 // [C, W/pf, H/pf]
        x = ggml_cont_2d(ctx0, x, n_embd, n_pooled);                           // [C, n_pooled]
        cb(x, "after_video_pool", -1);
    }

    // pixel-shuffle downsample: gather f*f spatial neighbors then concat channel-outer.
    // out[c*(ds*ds)+s, o] = x[ds_perm gathered][o*(ds*ds)+s, c]
    x = ggml_get_rows(ctx0, x, ds_perm);                 // [n_embd, n_pooled], grouped
    x = ggml_reshape_3d(ctx0, x, n_embd, ds * ds, n_out);// [c, s, o]
    x = ggml_permute(ctx0, x, 1, 0, 2, 3);               // [s, c, o]
    x = ggml_cont(ctx0, x);
    x = ggml_reshape_2d(ctx0, x, n_embd * ds * ds, n_out); // [6144, n_out]
    cb(x, "encoder_out", -1);

    // adapter (6144->4096->4096, exact GELU each) + LLM vision_projection (4096->6656)
    x = build_mm(model.mm_0_w, x);
    x = ggml_gelu_erf(ctx0, x);
    x = build_mm(model.mm_1_w, x);
    x = ggml_gelu_erf(ctx0, x);
    x = build_mm(model.mm_2_w, x);                       // [6656, n_out]
    cb(x, "projected", -1);

    ggml_build_forward_expand(gf, x);
    return gf;
}
