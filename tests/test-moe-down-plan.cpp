// SPDX-License-Identifier: AGPL-3.0-only
// Graph matcher of the CUDA MoE cache down-bank overlap (GGML_CUDA_MOE_DOWN_OVERLAP=1).
// Metadata only: no allocation, no backend.
#include "ggml.h"
#include "../ggml/src/ggml-cuda/moe-down-plan.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>

struct shape {
    ggml_type gate = GGML_TYPE_Q4_K;
    ggml_type down = GGML_TYPE_Q5_K;
    int  n_tokens  = 2;
    int  n_banks   = 3;
    bool bias      = false;   // an extra source on down
    bool reorder   = false;   // down before GLU
};

// returns ggml_moe_down_join() at the lookup and the GLU index relative to it
static int run(const shape & s, int & glu_rel) {
    ggml_init_params ip = { 64*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int n_expert = 128, n_used = 8, n_slots = 64, n_embd = 2048, n_ff = 512;

    ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, s.n_tokens);
    ggml_tensor * map   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, 1);
    ggml_tensor * state = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8 + 3*n_slots);
    ggml_tensor * banks[3] = {
        ggml_new_tensor_3d(ctx, s.gate, n_embd, n_ff, n_slots + 1),
        ggml_new_tensor_3d(ctx, s.gate, n_embd, n_ff, n_slots + 1),
        ggml_new_tensor_3d(ctx, s.down, n_ff, n_embd, n_slots + 1),
    };
    const void * host[3] = { nullptr, nullptr, nullptr };
    ggml_tensor * lk  = ggml_moe_cache_lookup(ctx, ids, map, state, banks, host, s.n_banks, 0);
    ggml_tensor * sl  = ggml_view_2d(ctx, lk, n_used, s.n_tokens, lk->nb[1], 0);
    auto bank = [&](int i) { return ggml_view_3d(ctx, banks[i], banks[i]->ne[0], banks[i]->ne[1], banks[i]->ne[2], banks[i]->nb[1], banks[i]->nb[2], 0); };

    ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, s.n_tokens);
    ggml_tensor * gate = ggml_mul_mat_id(ctx, bank(0), x, sl);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, bank(1), x, sl);
    ggml_tensor * glu  = ggml_swiglu_split(ctx, gate, up);
    ggml_tensor * down = ggml_mul_mat_id(ctx, bank(2), s.reorder ? gate : glu, sl);
    if (s.bias) {
        down->src[3] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_slots + 1);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, down);
    if (s.reorder) {
        ggml_build_forward_expand(gf, glu);
    }
    const int n = ggml_graph_n_nodes(gf);
    int i_lk = -1, i_glu = -1;
    for (int i = 0; i < n; ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (t == lk) i_lk = i;
        if (t == glu) i_glu = i;
    }
    int res = -2;
    if (i_lk >= 0) {
        std::vector<ggml_tensor *> v(n);
        for (int i = 0; i < n; ++i) v[i] = ggml_graph_node(gf, i);
        res = ggml_moe_down_join(v.data() + i_lk, n - i_lk);
    }
    glu_rel = i_glu - i_lk;
    ggml_free(ctx);
    return res;
}

int main() {
    int fails = 0;
    auto expect = [&](const char * name, const shape & s, bool match) {
        int glu = 0;
        const int r = run(s, glu);
        const bool ok = match ? r == glu && r > 0 : r == -1;
        printf("%-28s join %3d glu %3d: %s\n", name, r, glu, ok ? "OK" : "FAIL");
        fails += !ok;
    };
    shape s;
    expect("q4_k/q5_k 2 rows", s, true);
    s.n_tokens = 1; expect("q4_k/q5_k 1 row", s, true);
    s.n_tokens = 3; s.down = GGML_TYPE_Q6_K; expect("q4_k/q6_k 3 rows", s, true);
    s = shape(); s.gate = GGML_TYPE_IQ3_XXS; s.down = GGML_TYPE_IQ3_S; expect("iq3_xxs/iq3_s", s, true);
    s = shape(); s.n_tokens = 4; expect("4 rows (declined)", s, false);
    s = shape(); s.down = GGML_TYPE_Q8_0; expect("q4_k/q8_0 (declined)", s, false);
    s = shape(); s.n_banks = 2; expect("two banks (declined)", s, false);
    s = shape(); s.bias = true; expect("extra source (declined)", s, false);
    s = shape(); s.reorder = true; expect("down before GLU (declined)", s, false);
    printf("%s\n", fails ? "FAILED" : "all OK");
    return fails ? 1 : 0;
}
