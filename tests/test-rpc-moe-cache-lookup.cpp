// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

// RPC supports_op on a graph with a MoE cache lookup: the lookup and its direct consumer stay local, and the nodes
// computed from them are still answered by the server instead of the server dropping the connection (client abort)

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", #cond); std::_Exit(1); } } while (0)

int main() {
    const std::string ep = "127.0.0.1:" + std::to_string(40000 + std::random_device{}() % 20000);
    std::thread([ep] {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_rpc_start_server(ep.c_str(), nullptr, 1, 1, &cpu);
    }).detach();
    std::this_thread::sleep_for(std::chrono::seconds(1));

    ggml_backend_reg_t reg = ggml_backend_rpc_add_server(ep.c_str());
    CHECK(reg != nullptr && ggml_backend_reg_dev_count(reg) > 0);
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);

    ggml_init_params p = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 4);
    ggml_tensor * map   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 1);
    ggml_tensor * state = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8 + 3*8);
    ggml_tensor * bank  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 16, 9);
    const void * host[1] = { (const void *) 0x1000 };
    ggml_tensor * lk    = ggml_moe_cache_lookup(ctx, ids, map, state, &bank, host, 1, 0);
    ggml_tensor * slots = ggml_view_2d(ctx, lk, 2, 4, lk->nb[1], 0);
    ggml_tensor * mm    = ggml_mul_mat_id(ctx, bank, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 1, 4), slots);
    ggml_tensor * y     = ggml_add(ctx, mm, mm);
    ggml_tensor * z     = ggml_scale(ctx, y, 2.0f);

    CHECK(!ggml_backend_dev_supports_op(dev, lk));
    CHECK(!ggml_backend_dev_supports_op(dev, mm));
    CHECK(ggml_backend_dev_supports_op(dev, y));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, z);
    auto preprocess = (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess");
    if (preprocess) {
        preprocess(dev, gf);
    }
    CHECK(ggml_backend_dev_supports_op(dev, z));

    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 4);
    CHECK(ggml_backend_dev_supports_op(dev, ggml_add(ctx, a, a)));

    printf("OK\n");
    fflush(stdout);
    // the server thread never returns
    std::_Exit(0);
}
