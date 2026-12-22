// SPDX-License-Identifier: AGPL-3.0-only
// CPU test for the Inkling down-bank copy boundary (built by tests/CMakeLists.txt).
#include "../src/llama-moe-inkling.h"

int main() {
    ggml_context * ctx = ggml_init({ 65536, nullptr, true });
    GGML_ASSERT(ctx);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 32, false);

    ggml_tensor gate = {}, down = {}, gv = {}, dv = {}, read = {}, first = {}, act = {}, last = {};
    gv.op = dv.op = GGML_OP_VIEW;
    gv.src[0] = gv.view_src = &gate;
    dv.src[0] = dv.view_src = &down;
    read.op = GGML_OP_GET_ROWS;
    first.op = last.op = GGML_OP_MUL_MAT_ID;
    first.src[0] = &gv;
    act.op = GGML_OP_SCALE;
    act.src[0] = &first;
    last.src[0] = &dv;
    last.src[1] = &act;

    auto join = [&] { return llama_inkling_dma::boundary(graph, &gate, &down); };
    for (int revisit = 0; revisit <= 1; ++revisit) {
        ggml_graph_clear(graph);
        ggml_graph_add_node(graph, &read);
        if (!revisit) {
            ggml_graph_add_node(graph, &dv);
            ggml_graph_add_node(graph, &gv);
        }
        ggml_graph_add_node(graph, &first);
        ggml_graph_add_node(graph, &act);
        GGML_ASSERT(join() == 0);
        const int expected = ggml_graph_n_nodes(graph);
        ggml_graph_add_node(graph, &last);
        GGML_ASSERT(join() == expected);
        act.op = GGML_OP_UNARY;
        GGML_ASSERT(join() == expected);
        act.op = GGML_OP_MUL;
        act.src[1] = &dv;
        GGML_ASSERT(join() == 0);
        act.src[1] = nullptr;
        GGML_ASSERT(join() == expected);
        act.op = GGML_OP_ADD;
        GGML_ASSERT(join() == 0);
        act.op = GGML_OP_SCALE;
        first.src[0] = &down;
        GGML_ASSERT(join() == 0);
        first.src[0] = &gv;
    }
    ggml_free(ctx);
    return 0;
}
