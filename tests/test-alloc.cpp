// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "ggml-alloc.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-impl.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

extern "C" { GGML_API bool ggml_gallocr_is_other_graph(ggml_gallocr_t galloc); } // ggml-alloc.c

//
// dummy backend with configurable max_buffer_size, tracks allocations

uint8_t * const alloc_base = (uint8_t *) 16;

struct dummy_backend_context {
    size_t max_buffer_size = 64;
    size_t alignment       = 8;
    size_t alloc_limit     = SIZE_MAX;

    ggml_backend_buffer_i              buffer_interface;
    ggml_backend_device                device;
    ggml_backend                       backend;
    std::vector<ggml_backend_buffer_t> buffers;

    bool custom_alloc_buffer_n_called   = false;
    bool custom_get_alloc_size_n_called = false;

    size_t peak = 0; // largest allocated_total() after an allocation

    size_t allocated_total() const {
        size_t n = 0;
        for (ggml_backend_buffer_t buf : buffers) {
            n += ggml_backend_buffer_get_size(buf);
        }
        return n;
    }
};

// ggml_backend_buffer_type interface

static const char * dummy_backend_buffer_type_get_name(ggml_backend_buffer_type_t /*buft*/) {
    return "dummy_buffer_type";
}

static ggml_backend_buffer_t dummy_backend_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    dummy_backend_context * ctx    = (dummy_backend_context *) buft->context;
    if (size > ctx->alloc_limit) {
        return nullptr;
    }
    ggml_backend_buffer_t & buffer = ctx->buffers.emplace_back();
    buffer                         = ggml_backend_buffer_init(buft, ctx->buffer_interface, ctx, size);
    ctx->peak                      = std::max(ctx->peak, ctx->allocated_total());
    return buffer;
}

static size_t dummy_backend_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    return ctx->alignment;
}

static size_t dummy_backend_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    return ctx->max_buffer_size;
}

static ggml_backend_buffer_t dummy_backend_buffer_type_alloc_buffer_n_custom(
        ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    ctx->custom_alloc_buffer_n_called = true;

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, 64);
    if (buffer == nullptr) {
        return nullptr;
    }
    for (int i = 0; i < n_tensors; i++) {
        tensors[i]->buffer = buffer;
        tensors[i]->data   = (char *) ggml_backend_buffer_get_base(buffer);
    }
    return buffer;
}

static size_t dummy_backend_buffer_type_get_alloc_size_n_custom(
        ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    GGML_UNUSED(tensors);
    GGML_UNUSED(n_tensors);
    ctx->custom_get_alloc_size_n_called = true;
    return 64;
}

static bool dummy_backend_buffer_type_is_host(ggml_backend_buffer_type_t /*buft*/) {
    return true;
}

// ggml_backend_buffer interface

static void dummy_backend_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    dummy_backend_context * ctx = (dummy_backend_context *) buffer->context;

    auto i = std::find(ctx->buffers.begin(), ctx->buffers.end(), buffer);
    GGML_ASSERT(i != ctx->buffers.end());
    ctx->buffers.erase(i);
}

static void * dummy_backend_buffer_get_base(ggml_backend_buffer_t /*buft*/) {
    return alloc_base;
}

static ggml_status dummy_backend_buffer_init_tensor(ggml_backend_buffer_t /*buft*/, ggml_tensor * /*x*/) {
    return GGML_STATUS_SUCCESS;
}

static void dummy_backend_buffer_memset_tensor(ggml_backend_buffer_t /*buft*/, ggml_tensor * /*x*/, uint8_t, size_t, size_t) {}

static void dummy_backend_buffer_set_tensor(ggml_backend_buffer_t /*buft*/, ggml_tensor * /*x*/, const void *, size_t, size_t) {}

static void dummy_backend_buffer_get_tensor(ggml_backend_buffer_t /*buft*/, const ggml_tensor * /*x*/, void *, size_t, size_t) {}

static void dummy_backend_buffer_clear(ggml_backend_buffer_t /*buft*/, uint8_t /*val*/) {}

// ggml_backend_device interface

static enum ggml_backend_dev_type dummy_backend_device_get_type(ggml_backend_dev_t /*dev*/) {
    return GGML_BACKEND_DEVICE_TYPE_CPU;
}

static void dummy_backend_device_get_props(ggml_backend_dev_t /*dev*/, ggml_backend_dev_props * /*props*/) {}

static bool dummy_backend_device_supports_op(ggml_backend_dev_t /*dev*/, const ggml_tensor * /*x*/) {
    return true;
}

static bool dummy_backend_device_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    return device->context == buft->context;
}

// ggml_backend interface

static const char * dummy_backend_get_name(ggml_backend_t /*backend*/) {
    return "dummy_backend";
}

// dummy_backend

struct dummy_backend {
    std::unique_ptr<dummy_backend_context> context;
    ggml_backend_buffer_type               buffer_type;
};

static dummy_backend dummy_backend_init(size_t max_buffer_size, size_t alignment = 8) {
    dummy_backend b{};
    b.context                  = std::make_unique<dummy_backend_context>();
    b.context->alignment       = alignment;
    b.context->max_buffer_size = max_buffer_size;

    b.context->buffer_interface.free_buffer   = dummy_backend_buffer_free_buffer;
    b.context->buffer_interface.get_base      = dummy_backend_buffer_get_base;
    b.context->buffer_interface.init_tensor   = dummy_backend_buffer_init_tensor;
    b.context->buffer_interface.memset_tensor = dummy_backend_buffer_memset_tensor;
    b.context->buffer_interface.set_tensor    = dummy_backend_buffer_set_tensor;
    b.context->buffer_interface.get_tensor    = dummy_backend_buffer_get_tensor;
    b.context->buffer_interface.clear         = dummy_backend_buffer_clear;

    b.context->device.context             = b.context.get();
    b.context->device.iface.get_type      = dummy_backend_device_get_type;
    b.context->device.iface.get_props     = dummy_backend_device_get_props;
    b.context->device.iface.supports_op   = dummy_backend_device_supports_op;
    b.context->device.iface.supports_buft = dummy_backend_device_supports_buft;

    b.context->backend.context        = b.context.get();
    b.context->backend.device         = &b.context->device;
    b.context->backend.iface.get_name = dummy_backend_get_name;

    b.buffer_type.device              = &b.context->device;
    b.buffer_type.context             = b.context.get();
    b.buffer_type.iface.get_name      = dummy_backend_buffer_type_get_name;
    b.buffer_type.iface.alloc_buffer  = dummy_backend_buffer_type_alloc_buffer;
    b.buffer_type.iface.get_alignment = dummy_backend_buffer_type_get_alignment;
    b.buffer_type.iface.get_max_size  = dummy_backend_buffer_type_get_max_size;
    b.buffer_type.iface.is_host       = dummy_backend_buffer_type_is_host;
    return b;
}

//
// test utilities

struct test_context_with_graph {
    ggml_context *   ctx;
    ggml_cgraph *    graph;
    ggml_context_ptr ctx_ptr;
};

static test_context_with_graph make_context() {
    ggml_init_params params{};
    params.mem_size = 48 * ggml_tensor_overhead() + ggml_graph_overhead();
    params.no_alloc = true;

    ggml_context *   ctx     = ggml_init(params);
    ggml_context_ptr ctx_ptr = ggml_context_ptr(ctx);
    ggml_cgraph *    graph   = ggml_new_graph(ctx);
    return { ctx, graph, std::move(ctx_ptr) };
}

static ggml_tensor * make_input_1d(ggml_context * ctx, int64_t n_elements) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elements);
    ggml_set_input(t);
    return t;
}

static ggml_tensor * make_input_with_size(ggml_context * ctx, size_t size_bytes) {
    GGML_ASSERT(size_bytes % 4 == 0);
    return make_input_1d(ctx, size_bytes / 4);
}

static void assign_names(ggml_context * ctx, const char * prefix = "x") {
    int i = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        ggml_format_name(t, "%s%d", prefix, i++);
    }
}

static int get_leaf_id(ggml_cgraph * graph, const char * tensor_name) {
    for (int i = 0; i < graph->n_leafs; ++i) {
        if (strncmp(graph->leafs[i]->name, tensor_name, GGML_MAX_NAME) == 0) {
            return i;
        }
    }
    fprintf(stderr, "leaf not found: %s\n", tensor_name);
    return -1;
}

static int get_node_id(ggml_cgraph * graph, const char * tensor_name) {
    for (int i = 0; i < graph->n_nodes; ++i) {
        if (strncmp(graph->nodes[i]->name, tensor_name, GGML_MAX_NAME) == 0) {
            return i;
        }
    }
    fprintf(stderr, "node not found: %s", tensor_name);
    return -1;
}

static ggml_gallocr_ptr allocate_graph(ggml_cgraph * graph, ggml_tensor * out, ggml_backend_buffer_type_t buft) {
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);

    ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new(buft));
    bool             result = ggml_gallocr_alloc_graph(galloc.get(), graph);
    GGML_ASSERT(result);
    return galloc;
}

//
// correctness checks for result allocations

static void check_all_allocated(ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        GGML_ASSERT(t->buffer != nullptr);
        GGML_ASSERT(t->data != nullptr);
    }
}

static void check_max_size(ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        auto * buft     = ggml_backend_buffer_get_type(t->buffer);
        size_t max_size = ggml_backend_buft_get_max_size(buft);
        size_t offset   = (char *) t->data - (char *) ggml_backend_buffer_get_base(t->buffer);
        GGML_ASSERT(t->data >= ggml_backend_buffer_get_base(t->buffer));
        GGML_ASSERT((size_t) offset + ggml_nbytes(t) <= max_size);
    }
}

static bool can_reuse_memory(ggml_cgraph * graph, int current_i, ggml_tensor * current, ggml_tensor * other) {
    if (other->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    // Check if `other` is still "alive", ie. an input to any node after the `current` op
    for (int i = current_i; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (t == current && ggml_op_can_inplace(t->op)) {
                continue;
            }
            if (t->src[s] == other) {
                return false;
            }
            if (t->src[s] && t->src[s]->view_src == other) {
                return false;
            }
        }
    }
    return true;
}

static bool memory_overlap(ggml_tensor * a, ggml_tensor * b) {
    if (a->buffer != b->buffer) {
        return false;
    }
    int64_t a0 = (int64_t) a->data;
    int64_t a1 = a0 + ggml_nbytes(a);
    int64_t b0 = (int64_t) b->data;
    int64_t b1 = b0 + ggml_nbytes(b);
    return a1 > b0 && b1 > a0;
}

static ggml_tensor * get_view_source(ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

static void check_no_overlap(ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        for (int j = 0; j < i; ++j) {
            ggml_tensor * t = ggml_graph_node(graph, i);
            ggml_tensor * o = ggml_graph_node(graph, j);
            GGML_ASSERT(t != o);

            if (get_view_source(t) == get_view_source(o)) {
                continue;
            }
            if (memory_overlap(t, o)) {
                GGML_ASSERT(can_reuse_memory(graph, i, t, o));
            }
        }
    }
}

//
// test cases

// Scenario where the first backend buffer is completely exhausted and there are further
// tensors which require a second buffer
static void test_max_size_too_many_tensors() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[7];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = ggml_mul(ctx, x[0], x[1]);
    x[4] = ggml_add(ctx, x[1], x[2]);
    x[5] = ggml_add(ctx, x[3], x[0]);
    x[6] = ggml_add(ctx, x[4], x[5]);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[6], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 16 + 16);
}

// Scenario where there is some space left in the first buffer, but not enough to accommodate
// a larger tensor, so a second buffer is required
static void test_max_size_tensor_too_large() {
    dummy_backend backend      = dummy_backend_init(32);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[3];
    x[0] = make_input_with_size(ctx, 16);    // chunk 0, [0 , 16)
    x[1] = make_input_with_size(ctx, 8);     // chunk 0, [16, 24)
    x[2] = ggml_concat(ctx, x[0], x[1], 0);  // chunk 1, [0 , 24)
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[2], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 32 + 24);
}

// Scenario where a single tensor exceeds the max buffer size - in this case the allocator
// should try to create a bigger buffer anyway, and wait for the backend to throw an error.
// Backends may report an artificially lower max size in some cases for compatibility reasons.
static void test_tensor_larger_than_max_size() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 24);
    x[1] = ggml_scale(ctx, x[0], 2.0f);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[1], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() == 24);
}

// This test assumes a max of 16 buffer chunks, and tries to allocate tensors that would
// require more. Expectation is that the last buffer should grow to fit everything,
// leaving it to the backend to error out if it can't allocate that much.
static void test_not_enough_chunks() {
    const int max_chunks = 16;
    const int max_size   = 8;

    dummy_backend backend      = dummy_backend_init(max_size);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[max_chunks + 1];
    for (int i = 0; i < max_chunks + 1; ++i) {
        x[i] = make_input_with_size(ctx, max_size);
    }
    ggml_tensor * acc = x[0];
    for (int i = 0; i < max_chunks; ++i) {
        acc = ggml_add(ctx, acc, x[i + 1]);
    }
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, acc, &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() > max_chunks * max_size);
}

// Fill up leftover unallocated space of a chunk after allocating a large tensor that
// requires a new chunk.
static void test_fill_leftover_space() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = ggml_pad(ctx, x[0], 2, 0, 0, 0);
    x[3] = ggml_mean(ctx, x[1]);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[3], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 12 + 16);
}

// Check that views don't require any extra memory
static void test_view_inplace() {
    dummy_backend backend      = dummy_backend_init(32);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[6];
    x[0] = make_input_1d(ctx, 4);                // chunk 0, [0, 16)
    x[1] = ggml_reshape_2d(ctx, x[0], 2, 2);     // view of x0
    x[2] = ggml_permute(ctx, x[1], 1, 0, 2, 3);  // view of x0
    x[3] = ggml_view_1d(ctx, x[2], 2, 4);        // view of x0
    x[4] = make_input_1d(ctx, 2);                // chunk 0, [16, 24)
    x[5] = ggml_add(ctx, x[3], x[4]);            // reuse (inplace add)
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[5], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 24);
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// Check that a split GLU reuses the memory of its gate input with GGML_ALLOC_GLU_INPLACE=1, and has its own memory otherwise
static void test_glu_inplace(bool inplace) {
    set_env("GGML_ALLOC_GLU_INPLACE", inplace ? "1" : "0");
    GGML_ASSERT(ggml_op_can_inplace(GGML_OP_GLU) == inplace);

    dummy_backend backend      = dummy_backend_init(64);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[5];
    x[0] = make_input_1d(ctx, 4);               // chunk 0, [0, 16)
    x[1] = make_input_1d(ctx, 4);               // chunk 0, [16, 32)
    x[2] = ggml_scale(ctx, x[0], 2.0f);         // reuse (inplace scale)
    x[3] = ggml_scale(ctx, x[1], 2.0f);         // reuse (inplace scale)
    x[4] = ggml_swiglu_split(ctx, x[2], x[3]);  // reuse only if in place
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[4], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() == (inplace ? 32 : 48));
    set_env("GGML_ALLOC_GLU_INPLACE", "0");
}

static void test_reuse_and_free() {
    dummy_backend backend      = dummy_backend_init(40);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[9];
    x[0] = make_input_with_size(ctx, 24);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = ggml_add(ctx, x[1], x[2]);        // reuse, free x2
    x[4] = ggml_pad(ctx, x[0], 2, 0, 0, 0);  // alloc new buffer, free x0
    x[5] = ggml_scale(ctx, x[4], 2.0f);      // alloc from free block
    x[6] = ggml_add(ctx, x[4], x[5]);        // reuse, free x5
    x[7] = ggml_view_1d(ctx, x[6], 2, 8);    // view
    x[8] = ggml_add(ctx, x[3], x[7]);        // reuse
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[8], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 40 + 32 + 32);
}

static void test_merge_free_block(size_t max_buffer_size) {
    dummy_backend backend      = dummy_backend_init(max_buffer_size);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[9];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = make_input_with_size(ctx, 16);
    x[2] = make_input_with_size(ctx, 16);
    x[3] = ggml_mean(ctx, x[0]);
    x[4] = ggml_mean(ctx, x[1]);
    x[5] = ggml_pad(ctx, x[2], 2, 0, 0, 0);
    x[6] = ggml_add(ctx, x[3], x[4]);
    x[7] = ggml_pad(ctx, x[6], 5, 0, 0, 0);
    x[8] = ggml_add(ctx, x[5], x[7]);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[8], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 32 + 32 + 24);
}

// Check that freeing a zero-size tensor whose address lies inside a free block does not stop that block from merging with its neighbours
static void test_free_zero_size() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[10];
    x[0]  = make_input_with_size(ctx, 16);      // [0, 16)
    x[1]  = make_input_1d(ctx, 0);              // zero-size, at 16
    x[2]  = make_input_with_size(ctx, 16);      // [16, 32)
    x[3]  = ggml_pad(ctx, x[0], 1, 0, 0, 0);    // [32, 56), frees x0
    x[4]  = ggml_cont(ctx, x[1]);               // x1 is visited before x2, so it is allocated at 16
    x[5]  = ggml_pad(ctx, x[2], 1, 0, 0, 0);    // [56, 80), frees x2: [0, 32) is free
    x[6]  = ggml_cont(ctx, x[1]);               // frees x1 inside the free block [0, 32)
    x[7]  = ggml_concat(ctx, x[3], x[5], 0);    // [80, 120), frees x3 and x5: [0, 80) is free
    x[8]  = ggml_mean(ctx, x[7]);               // [0, 8), frees x7: [8, inf) is free
    x[9]  = ggml_pad(ctx, x[8], 31, 0, 0, 0);   // 128 bytes, fits at 8
    assign_names(ctx);

    for (int i : { 3, 4, 5, 6 }) {
        ggml_build_forward_expand(graph, x[i]);
    }
    ggml_gallocr_ptr galloc = allocate_graph(graph, x[9], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() <= 136);
}

// Check that previously allocated but freed memory is preferred over allocating
// additional memory, even if the remaining space in a chunk would match tensor size better
static void test_prefer_already_allocated_memory() {
    dummy_backend backend      = dummy_backend_init(32, /*align*/ 4);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[3];
    x[0] = make_input_with_size(ctx, 24);  // [24b][8b unused]
    x[1] = ggml_mean(ctx, x[0]);           // [24b free][4b][4b unused]
    x[2] = ggml_mean(ctx, x[1]);           // should be allocated in the 24b block
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[2], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() <= 28);
}

// test for allocating on multiple devices with some tensors in the graph
// allocated externally (not by gallocr).
static void test_multiple_buffer_types() {
    dummy_backend backend_a = dummy_backend_init(32);
    dummy_backend backend_b = dummy_backend_init(SIZE_MAX);

    auto [ctx_a, _a, ctx_a_ptr] = make_context();
    auto [ctx_b, _b, ctx_b_ptr] = make_context();
    auto [ctx, graph, ctx_ptr]  = make_context();

    ggml_tensor * a[2];
    a[0] = make_input_with_size(ctx_a, 16);
    a[1] = make_input_with_size(ctx_a, 16);
    assign_names(ctx_a, "a");

    ggml_tensor * b[2];
    b[0] = make_input_with_size(ctx_b, 24);
    b[1] = make_input_with_size(ctx_b, 4);
    assign_names(ctx_b, "b");

    ggml_tensor * x[9];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_mul(ctx, x[0], a[0]);
    x[2] = ggml_pad(ctx, x[1], 2, 0, 0, 0);
    x[3] = ggml_mul(ctx, x[2], b[0]);
    x[4] = ggml_mean(ctx, x[3]);
    x[5] = ggml_add(ctx, x[4], b[1]);
    x[6] = ggml_pad(ctx, x[5], 3, 0, 0, 0);
    x[7] = ggml_add(ctx, x[6], a[1]);
    x[8] = ggml_scale(ctx, x[7], 2.0f);
    assign_names(ctx, "x");

    ggml_backend_buffer_ptr    buf_a(ggml_backend_alloc_ctx_tensors_from_buft(ctx_a, &backend_a.buffer_type));
    ggml_backend_buffer_ptr    buf_b(ggml_backend_alloc_ctx_tensors_from_buft(ctx_b, &backend_b.buffer_type));
    ggml_backend_buffer_type_t bufts[2] = { &backend_a.buffer_type, &backend_b.buffer_type };

    // assign buffer types manually to avoid extra complexity from backend scheduler
    ggml_set_output(x[8]);
    ggml_build_forward_expand(graph, x[8]);

    GGML_ASSERT(graph->n_leafs == 5);
    int leaf_buffer_ids[5];
    leaf_buffer_ids[get_leaf_id(graph, "a0")] = 0;
    leaf_buffer_ids[get_leaf_id(graph, "a1")] = 0;
    leaf_buffer_ids[get_leaf_id(graph, "b0")] = 1;
    leaf_buffer_ids[get_leaf_id(graph, "b1")] = 1;
    leaf_buffer_ids[get_leaf_id(graph, "x0")] = 0;

    GGML_ASSERT(graph->n_nodes == 8);
    int node_buffer_ids[8];
    node_buffer_ids[get_node_id(graph, "x1")] = 0;
    node_buffer_ids[get_node_id(graph, "x2")] = 0;
    node_buffer_ids[get_node_id(graph, "x3")] = 1;
    node_buffer_ids[get_node_id(graph, "x4")] = 1;
    node_buffer_ids[get_node_id(graph, "x5")] = 1;
    node_buffer_ids[get_node_id(graph, "x6")] = 1;
    node_buffer_ids[get_node_id(graph, "x7")] = 0;
    node_buffer_ids[get_node_id(graph, "x8")] = 0;

    ggml_gallocr_ptr galloc(ggml_gallocr_new_n(bufts, 2));
    ggml_gallocr_reserve_n(galloc.get(), graph, node_buffer_ids, leaf_buffer_ids);
    ggml_gallocr_alloc_graph(galloc.get(), graph);

    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend_a.context->allocated_total() <= 32 + 32 + 24);
    GGML_ASSERT(backend_b.context->allocated_total() <= 32 + 24);
}

static void test_buffer_size_zero() {
    dummy_backend backend_a    = dummy_backend_init(SIZE_MAX);
    dummy_backend backend_b    = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_scale(ctx, x[0], 2.0f);

    ggml_set_output(x[1]);
    ggml_build_forward_expand(graph, x[1]);

    int leaf_buffer_ids[1] = { 0 };
    int node_buffer_ids[1] = { 0 };

    ggml_backend_buffer_type_t bufts[2] = { &backend_a.buffer_type, &backend_b.buffer_type };
    ggml_gallocr_ptr           galloc   = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
    bool                       res1     = ggml_gallocr_reserve_n(galloc.get(), graph, node_buffer_ids, leaf_buffer_ids);
    bool                       res2     = ggml_gallocr_alloc_graph(galloc.get(), graph);
    GGML_ASSERT(res1 && res2);

    check_all_allocated(graph);
    GGML_ASSERT(backend_a.context->allocated_total() == 16);
    GGML_ASSERT(backend_b.context->allocated_total() == 0);
}

// Test re-using gallocr for a different graph. The new graph has the same
// total size, but one of the chunks is larger, so reallocation is required.
static void test_reallocation() {
    dummy_backend    backend = dummy_backend_init(32, /*align*/ 4);
    ggml_gallocr_ptr galloc;
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * x[4];
        x[0] = make_input_with_size(ctx, 24);
        x[1] = make_input_with_size(ctx, 16);
        x[2] = ggml_view_1d(ctx, x[0], 4, 0);
        x[3] = ggml_add(ctx, x[2], x[1]);
        assign_names(ctx);

        galloc = allocate_graph(graph, x[3], &backend.buffer_type);
        check_all_allocated(graph);
        GGML_ASSERT(backend.context->allocated_total() == 40);
    }
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * x[3];
        x[0] = make_input_with_size(ctx, 20);
        x[1] = make_input_with_size(ctx, 20);
        x[2] = ggml_add(ctx, x[0], x[1]);
        assign_names(ctx);
        ggml_set_output(x[2]);
        ggml_build_forward_expand(graph, x[2]);

        bool result = ggml_gallocr_alloc_graph(galloc.get(), graph);
        GGML_ASSERT(result);
        check_all_allocated(graph);
        GGML_ASSERT(backend.context->allocated_total() == 40);
    }
}

// a reserve that fails to allocate its buffer must not leave assignments into the freed buffer for the next alloc_graph
static void test_failed_reserve() {
    dummy_backend backend_a = dummy_backend_init(SIZE_MAX);
    dummy_backend backend_b = dummy_backend_init(SIZE_MAX);
    ggml_backend_buffer_type_t bufts[2] = { &backend_a.buffer_type, &backend_b.buffer_type };
    ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));

    auto build = [](ggml_context * ctx, ggml_cgraph * graph, size_t size) {
        ggml_tensor * x0 = make_input_with_size(ctx, size);
        ggml_tensor * x1 = make_input_with_size(ctx, size);
        ggml_tensor * x2 = ggml_add(ctx, x0, x1);
        ggml_tensor * x3 = ggml_scale(ctx, x2, 2.0f);
        assign_names(ctx);
        ggml_set_output(x3);
        ggml_build_forward_expand(graph, x3);
    };
    const int ids[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        build(ctx, graph, 16);
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, ids, ids));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
        check_all_allocated(graph);
    }
    {
        backend_a.context->alloc_limit = 64;
        auto [ctx, graph, ctx_ptr] = make_context();
        build(ctx, graph, 64);
        GGML_ASSERT(!ggml_gallocr_reserve_n(galloc.get(), graph, ids, ids));
        GGML_ASSERT(!ggml_gallocr_alloc_graph(galloc.get(), graph));

        backend_a.context->alloc_limit = SIZE_MAX;
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, ids, ids));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
        check_all_allocated(graph);
    }
}

// GGML_ALLOC_PLANS: several kinds of graphs take turns, and one tensor grows as a K/V mask does

// a node must not be written over a tensor that it or a later node still reads, unless it takes the place of a source it may take, nor over a node
// that nobody reads: that is a result
static void check_lifetimes(ggml_cgraph * graph) {
    std::vector<ggml_tensor *> all;
    for (int i = 0; i < graph->n_leafs; ++i) {
        all.push_back(graph->leafs[i]);
    }
    const int n_leafs = (int) all.size();
    for (int i = 0; i < graph->n_nodes; ++i) {
        all.push_back(graph->nodes[i]);
    }
    std::vector<int> last(all.size(), -1);
    auto index = [&](ggml_tensor * t) { return int(std::find(all.begin(), all.end(), get_view_source(t)) - all.begin()); };
    for (int i = 0; i < graph->n_nodes; ++i) {
        for (ggml_tensor * src : graph->nodes[i]->src) {
            if (src) {
                last.at(index(src)) = i;
            }
        }
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (node->view_src) {
            continue;
        }
        for (int j = 0; j < n_leafs + i; ++j) {
            ggml_tensor * t = all[j];
            const bool read = last[j] >= i || (t->flags & GGML_TENSOR_FLAG_OUTPUT) || (j >= n_leafs && last[j] < 0);
            if (t->view_src || !read || !memory_overlap(node, t)) {
                continue;
            }
            bool in_place = last[j] == i && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_op_can_inplace(node->op) && t->data == node->data;
            for (ggml_tensor * src : node->src) {
                in_place = in_place && (!src || get_view_source(src) != t || (ggml_are_same_layout(src, node) && src->data == node->data));
            }
            GGML_ASSERT(in_place);
        }
    }
}

struct plan_run {
    int    reserves = 0;
    size_t buffers  = 0;
};

static plan_run run_kept_plans(bool keep, unsigned seed, int headroom) {
    dummy_backend backend_a = dummy_backend_init(SIZE_MAX);
    dummy_backend backend_b = dummy_backend_init(SIZE_MAX);
    ggml_backend_buffer_type_t bufts[2] = { &backend_a.buffer_type, &backend_b.buffer_type };
    ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
    ggml_gallocr_set_keep_plans(galloc.get(), keep);

    plan_run r;
    int kind_prev = -1;

    // kind: the shape of the graph, n: the tokens of the step, m: the cells of the mask
    auto step = [&](int kind, int n, int m, bool only_reserve) {
        ggml_init_params params = { 512*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx_ptr(ggml_init(params));
        ggml_context * ctx   = ctx_ptr.get();
        ggml_cgraph *  graph = ggml_new_graph(ctx);

        std::mt19937 rng(seed + kind);
        auto rnd = [&](size_t k) { return size_t(rng() % k); };

        ggml_tensor * mask = make_input_1d(ctx, m);
        std::vector<ggml_tensor *> t = { make_input_1d(ctx, n) };
        for (int i = 0; i < 24 + kind; ++i) {
            ggml_tensor * a = t[rnd(t.size())];
            ggml_tensor * b = t[t.size() - 1 - rnd(std::min<size_t>(t.size(), 3))];
            switch (rnd(6)) {
                case 0:  t.push_back(ggml_scale(ctx, b, 2.0f)); break;
                case 1:  t.push_back(ggml_mul(ctx, b, a)); break;
                case 2:  t.push_back(ggml_view_1d(ctx, b, n, 0)); break;
                case 3:  t.push_back(ggml_add(ctx, ggml_dup(ctx, a), b)); break;
                case 4:  t.push_back(ggml_add(ctx, b, ggml_mean(ctx, ggml_scale(ctx, mask, 0.5f)))); break;
                default: t.push_back(ggml_sqr(ctx, a)); break;
            }
        }
        ggml_tensor * out = ggml_add(ctx, t.back(), t[t.size()/2]);
        ggml_set_output(out);
        ggml_build_forward_expand(graph, out);
        std::vector<int> ids_n;
        std::vector<int> ids_l;
        for (int i = 0; i < graph->n_nodes; ++i) {
            ids_n.push_back(rnd(8) == 0);
        }
        for (int i = 0; i < graph->n_leafs; ++i) {
            ids_l.push_back(rnd(4) == 0);
        }

        if (only_reserve) {
            GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, ids_n.data(), ids_l.data()));
            kind_prev = kind;
            return;
        }
        // as ggml_backend_sched_alloc_splits does: with one plan it reserves again when nodes changed their backend, here with every other kind
        bool moved = false;
        bool ok = keep ? ggml_gallocr_use_plan(galloc.get(), graph, ids_n.data(), ids_l.data(), &moved) : kind == kind_prev;
        ok = ok && ggml_gallocr_alloc_graph(galloc.get(), graph);
        if (!ok) {
            r.reserves++;
            GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, ids_n.data(), ids_l.data()));
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
        }
        kind_prev = kind;
        check_all_allocated(graph);
        check_lifetimes(graph);
        for (ggml_tensor * x = ggml_get_first_tensor(ctx); x; x = ggml_get_next_tensor(ctx, x)) {
            if (x->buffer) {
                const uint8_t * end = (uint8_t *) ggml_backend_buffer_get_base(x->buffer) + ggml_backend_buffer_get_size(x->buffer);
                GGML_ASSERT((uint8_t *) x->data + ggml_nbytes(x) <= end);
            }
        }
    };

    step(0, 64, 256 + headroom, true); // the largest prompt step
    for (int round = 0; round < 3; ++round) {
        step(1, 1, 8, false);
        for (int m = 16; m <= 256; m += 16) {
            step(0, 64, m, false);
        }
        step(0, 24, 256, false);
        step(2, 4, 256, false);
        for (int m = 256; m <= 320; m += 8) {
            step(1, 1, m/2, false);
        }
    }
    r.buffers = backend_a.context->allocated_total() + backend_b.context->allocated_total();
    return r;
}

static void test_kept_plans() {
    int on  = 0;
    int off = 0;
    for (unsigned seed = 0; seed < 400; ++seed) {
        for (int headroom : { 0, 64, 4096 }) {
            const plan_run a = run_kept_plans(false, 10*seed, headroom);
            const plan_run b = run_kept_plans(true,  10*seed, headroom);
            GGML_ASSERT(b.reserves <= a.reserves);
            GGML_ASSERT(b.buffers  <= a.buffers);
            off += a.reserves;
            on  += b.reserves;
        }
    }
    printf("%s: %d plans with one plan, %d with kept plans\n", __func__, off, on);
    GGML_ASSERT(on*4 < off);
}

// a step with more tokens makes every tensor grow, and there is no room for more than that. After it only the mask grows, and that must get room again
static void test_kept_plans_grow_again() {
    dummy_backend    backend = dummy_backend_init(SIZE_MAX);
    ggml_gallocr_ptr galloc  = ggml_gallocr_ptr(ggml_gallocr_new(&backend.buffer_type));
    ggml_gallocr_set_keep_plans(galloc.get(), true);

    int reserves = 0;
    auto step = [&](int n, int m, bool only_reserve) {
        ggml_init_params params = { 128*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx_ptr(ggml_init(params));
        ggml_context * ctx   = ctx_ptr.get();
        ggml_cgraph *  graph = ggml_new_graph(ctx);

        ggml_tensor * x    = make_input_1d(ctx, n);
        ggml_tensor * mask = make_input_1d(ctx, m);
        ggml_tensor * t[16];
        for (int i = 0; i < 16; ++i) {
            t[i] = ggml_scale(ctx, i == 0 ? x : t[i - 1], 2.0f);
        }
        ggml_tensor * out = ggml_add(ctx, t[15], ggml_mean(ctx, ggml_scale(ctx, mask, 0.5f)));
        for (int i = 0; i < 16; ++i) {
            out = ggml_add(ctx, out, t[i]); // all of them stay until here
        }
        out = only_reserve ? ggml_scale(ctx, out, 2.0f) : out; // a graph of its own: its plan is of no use for the steps
        ggml_set_output(out);
        ggml_build_forward_expand(graph, out);

        bool moved = false;
        if (only_reserve) {
            GGML_ASSERT(ggml_gallocr_reserve(galloc.get(), graph));
        } else if (!ggml_gallocr_use_plan(galloc.get(), graph, nullptr, nullptr, &moved) || !ggml_gallocr_alloc_graph(galloc.get(), graph)) {
            reserves++;
            GGML_ASSERT(ggml_gallocr_reserve(galloc.get(), graph));
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
        }
        if (!only_reserve) {
            check_all_allocated(graph);
            check_lifetimes(graph);
        }
    };

    step(1024, 4096, true); // the buffer of the largest step
    const size_t size = backend.context->allocated_total();
    step(384,  256, false);
    step(1024, 256, false);
    const int before = reserves;
    for (int m = 320; m <= 3072; m += 64) {
        step(1024, m, false);
    }
    printf("%s: %d plans while the mask grew 44 times\n", __func__, reserves - before);
    GGML_ASSERT(reserves - before <= 3);
    GGML_ASSERT(backend.context->allocated_total() == size);
}

// a kept plan must be refused, and the graph planned again, whenever it is not a plan of exactly this graph or does not fit the buffers
static void test_kept_plans_refuse() {
    enum change { SAME, SMALLER, WIRING, IN_PLACE, OUTPUT_FLAG, BACKEND, NODE_GREW, LEAF_GREW, UNREAD_LEAF_GREW, BUFFER_SHRANK, RELEASED, SWITCH_OFF };
    for (change what : { SAME, SMALLER, WIRING, IN_PLACE, OUTPUT_FLAG, BACKEND, NODE_GREW, LEAF_GREW, UNREAD_LEAF_GREW, BUFFER_SHRANK, RELEASED, SWITCH_OFF }) {
        dummy_backend backend_a = dummy_backend_init(SIZE_MAX);
        dummy_backend backend_b = dummy_backend_init(SIZE_MAX);
        ggml_backend_buffer_type_t bufts[2] = { &backend_a.buffer_type, &backend_b.buffer_type };
        ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
        ggml_gallocr_set_keep_plans(galloc.get(), true);

        // the same number of nodes and leafs in every variant
        bool used = false;
        auto step = [&](change c, bool plan) {
            auto [ctx, graph, ctx_ptr] = make_context();
            const int64_t n = c == SMALLER ? 8 : c == NODE_GREW ? 32 : 16;
            ggml_tensor * x = make_input_1d(ctx, n);
            ggml_tensor * m = make_input_1d(ctx, c == LEAF_GREW ? 24 : 4);
            ggml_tensor * u = make_input_1d(ctx, c == UNREAD_LEAF_GREW ? 64 : 4); // no node reads it
            ggml_tensor * a = ggml_sqr(ctx, x);
            ggml_tensor * b = ggml_add(ctx, a, ggml_mean(ctx, m));
            ggml_tensor * d = ggml_scale(ctx, c == WIRING ? a : b, 2.0f);
            ggml_tensor * e = ggml_mul(ctx, d, c == IN_PLACE ? x : d);
            ggml_tensor * f = ggml_add(ctx, e, c == WIRING ? b : a);
            if (c == OUTPUT_FLAG) {
                ggml_set_output(b);
            }
            ggml_set_output(f);
            ggml_build_forward_expand(graph, u);
            ggml_build_forward_expand(graph, f);
            std::vector<int> ids_n(graph->n_nodes, 0);
            std::vector<int> ids_l(graph->n_leafs, 0);
            if (c == BACKEND) {
                ids_n[2] = 1;
            }
            bool moved = false;
            used = !plan && ggml_gallocr_use_plan(galloc.get(), graph, ids_n.data(), ids_l.data(), &moved);
            if (!used) {
                GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, ids_n.data(), ids_l.data()));
            }
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
            check_all_allocated(graph);
            check_lifetimes(graph);
            for (ggml_tensor * t : { x, m, u, a, b, d, e, f }) {
                GGML_ASSERT((uint8_t *) t->data + ggml_nbytes(t) <= (uint8_t *) ggml_backend_buffer_get_base(t->buffer) + ggml_backend_buffer_get_size(t->buffer));
            }
            for (ggml_tensor * t : { x, m, u }) {
                for (ggml_tensor * o : { x, m, u }) {
                    GGML_ASSERT(t == o || !memory_overlap(t, o));
                }
            }
        };

        step(SAME, true);
        const size_t total = backend_a.context->allocated_total() + backend_b.context->allocated_total();
        if (what == BUFFER_SHRANK || what == RELEASED) {
            ggml_gallocr_release(galloc.get());
            if (what == BUFFER_SHRANK) {
                const size_t size = backend_a.context->allocated_total();
                GGML_ASSERT(size == 0);
                GGML_ASSERT(ggml_gallocr_alloc_released(galloc.get(), 0, 64) && ggml_gallocr_alloc_released(galloc.get(), 1, 64));
            }
        }
        if (what == SWITCH_OFF) {
            ggml_gallocr_set_keep_plans(galloc.get(), false);
        }
        step(what, false);
        const bool want = what == SAME || what == SMALLER;
        if (used != want) {
            fprintf(stderr, "\nchange %d: kept plan used = %d\n", (int) what, (int) used);
        }
        GGML_ASSERT(used == want);
        if (want) {
            GGML_ASSERT(backend_a.context->allocated_total() + backend_b.context->allocated_total() == total);
        }
        // and the plan of the changed graph is there the next time
        if (what != SWITCH_OFF) {
            step(what == BUFFER_SHRANK || what == RELEASED ? SAME : what, false);
            GGML_ASSERT(used);
        }
    }
}

//
// host weight prefetch on a mock GPU: buffers in host memory (not marked host), graph_compute needs `workspace` free bytes, like the CUDA pool
//

struct mock_gpu {
    const char * name = "MockGPU";
    size_t total     = 0;
    size_t used      = 0;
    size_t workspace = 0;
    int    n_pf_log  = 0;
    int    n_copy_wait = 0;
    int    n_realloc_unexpected = 0; // graph reallocations with unchanged backend ids and graph size (GGML_SCHED_DEBUG_REALLOC aborts on them)
    ggml_backend_t compute = nullptr;
    ggml_backend_buffer_type buft;
    ggml_backend_device      dev;
};

// each mock device keeps its state in its device and buffer type contexts, mock2 is a second device
static mock_gpu mock;
static mock_gpu mock2;
static void (*mock_cpu_free_buffer)(ggml_backend_buffer_t buffer);

static mock_gpu & mock_of(ggml_backend_dev_t dev) { return *(mock_gpu *) dev->context; }
static mock_gpu & mock_of(ggml_backend_buffer_type_t buft) { return *(mock_gpu *) buft->context; }

static void mock_free_buffer(ggml_backend_buffer_t buffer) {
    mock_of(buffer->buft).used -= ggml_backend_buffer_get_size(buffer);
    mock_cpu_free_buffer(buffer);
}

static ggml_backend_buffer_t mock_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    mock_gpu & mock = mock_of(buft);
    if (mock.used + size > mock.total) {
        return nullptr;
    }
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    if (buffer == nullptr) {
        return nullptr;
    }
    mock_cpu_free_buffer     = buffer->iface.free_buffer;
    buffer->iface.free_buffer = mock_free_buffer;
    buffer->buft              = buft;
    mock.used += ggml_backend_buffer_get_size(buffer);
    return buffer;
}

static const char * mock_buft_get_name(ggml_backend_buffer_type_t buft) { return mock_of(buft).name; }
static size_t mock_buft_get_alignment(ggml_backend_buffer_type_t) { return 64; }
static bool mock_buft_is_host(ggml_backend_buffer_type_t) { return false; }

static const char * mock_backend_get_name(ggml_backend_t backend) { return mock_of(backend->device).name; }

static void mock_backend_free(ggml_backend_t backend) {
    ggml_backend_free((ggml_backend_t) backend->context);
    delete backend;
}

static void mock_set_tensor_async(ggml_backend_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    memcpy((char *) tensor->data + offset, data, size);
}

static void mock_get_tensor_async(ggml_backend_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    memcpy(data, (const char *) tensor->data + offset, size);
}

static enum ggml_status mock_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    const mock_gpu & mock = mock_of(backend->device);
    if (mock.total - mock.used < mock.workspace) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    ggml_backend_t cpu = (ggml_backend_t) backend->context;
    return cpu->iface.graph_compute(cpu, cgraph);
}

static void mock_event_record(ggml_backend_t, ggml_backend_event_t) {}
static void mock_event_wait(ggml_backend_t backend, ggml_backend_event_t) {
    mock_gpu & mock = mock_of(backend->device);
    if (backend != mock.compute) {
        mock.n_copy_wait++;
    }
}

// the CPU backend can be a dynamically loaded module (GGML_BACKEND_DL), so resolve it through the registry
static ggml_backend_t test_cpu_backend_init() {
    static bool loaded = false;
    if (!loaded) {
        ggml_backend_load_all();
        loaded = true;
    }
    return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
}

static ggml_backend_t mock_backend_init(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x4d, 0x6f, 0x63, 0x6b };
    ggml_backend_i iface = {};
    iface.get_name         = mock_backend_get_name;
    iface.free             = mock_backend_free;
    iface.set_tensor_async = mock_set_tensor_async;
    iface.get_tensor_async = mock_get_tensor_async;
    iface.graph_compute    = mock_graph_compute;
    iface.event_record     = mock_event_record;
    iface.event_wait       = mock_event_wait;
    return new ggml_backend { &guid, iface, dev, test_cpu_backend_init() };
}

static const char * mock_dev_get_name(ggml_backend_dev_t dev) { return mock_of(dev).name; }
static void mock_dev_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    *free  = mock_of(dev).total - mock_of(dev).used;
    *total = mock_of(dev).total;
}
static enum ggml_backend_dev_type mock_dev_get_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void mock_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props             = {};
    props->name        = mock_of(dev).name;
    props->description = mock_of(dev).name;
    props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
    mock_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.async  = true;
    props->caps.events = true;
}
static ggml_backend_buffer_type_t mock_dev_get_buffer_type(ggml_backend_dev_t dev) { return &mock_of(dev).buft; }
static bool mock_dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) { return op->op != GGML_OP_SCALE; }
static bool mock_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) { return buft == &mock_of(dev).buft; }
static bool mock_dev_offload_op(ggml_backend_dev_t, const ggml_tensor * op) { return op->op == GGML_OP_MUL_MAT; }
static ggml_backend_event_t mock_dev_event_new(ggml_backend_dev_t dev) { return new ggml_backend_event { dev, nullptr }; }
static void mock_dev_event_free(ggml_backend_dev_t, ggml_backend_event_t event) { delete event; }
static void mock_dev_event_synchronize(ggml_backend_dev_t, ggml_backend_event_t) {}

static ggml_log_callback mock_prev_log;
static void mock_log(enum ggml_log_level level, const char * text, void * user_data) {
    for (mock_gpu * m : { &mock, &mock2 }) {
        char pattern[64];
        snprintf(pattern, sizeof(pattern), "%s host weight prefetch: depth", m->name);
        if (strstr(text, pattern) != nullptr) {
            m->n_pf_log++;
        }
    }
    if (getenv("TEST_ALLOC_VERBOSE") != nullptr) {
        mock_prev_log(level, text, user_data);
    }
}

static void mock_realloc(ggml_backend_sched_t, ggml_cgraph *, bool backend_ids_changed, bool graph_size_changed, void *) {
    if (!backend_ids_changed && !graph_size_changed) {
        mock.n_realloc_unexpected++;
    }
}

static enum ggml_backend_sched_prefetch_mode mock_prefetch_none(const ggml_tensor *, const ggml_tensor *, ggml_cgraph *, void *) {
    return GGML_BACKEND_SCHED_PREFETCH_NONE;
}

enum mock_alloc {
    MOCK_ALLOC_DIRECT,
    MOCK_ALLOC_RESERVE,
    MOCK_ALLOC_RESERVE_UNPREFETCHED,
    MOCK_ALLOC_RESERVE_SMALL,
};

static enum ggml_backend_sched_prefetch_mode mock_prefetch_async(const ggml_tensor *, const ggml_tensor *, ggml_cgraph *, void *) {
    return GGML_BACKEND_SCHED_PREFETCH_ASYNC;
}

static void mock_setup(mock_gpu & mock, const char * name, size_t total, size_t workspace) {
    mock.name      = name;
    mock.total     = total;
    mock.used      = 0;
    mock.workspace = workspace;
    mock.n_pf_log  = 0;
    mock.n_copy_wait = 0;
    mock.buft = { { mock_buft_get_name, mock_buft_alloc_buffer, nullptr, mock_buft_get_alignment, nullptr, nullptr, nullptr, mock_buft_is_host }, &mock.dev, &mock };
    mock.dev  = {};
    mock.dev.iface.get_name          = mock_dev_get_name;
    mock.dev.iface.get_description   = mock_dev_get_name;
    mock.dev.iface.get_memory        = mock_dev_get_memory;
    mock.dev.iface.get_type          = mock_dev_get_type;
    mock.dev.iface.get_props         = mock_dev_get_props;
    mock.dev.iface.init_backend      = mock_backend_init;
    mock.dev.iface.get_buffer_type   = mock_dev_get_buffer_type;
    mock.dev.iface.supports_op       = mock_dev_supports_op;
    mock.dev.iface.supports_buft     = mock_dev_supports_buft;
    mock.dev.iface.offload_op        = mock_dev_offload_op;
    mock.dev.iface.event_new         = mock_dev_event_new;
    mock.dev.iface.event_free        = mock_dev_event_free;
    mock.dev.iface.event_synchronize = mock_dev_event_synchronize;
    mock.dev.context                 = &mock;
}

// returns the device bytes used after alloc_graph; invalidate: recompute with a changed prefetch callback, which must not use the copy queue
static size_t run_prefetch_headroom(size_t total, size_t workspace, size_t headroom, bool prefetch, mock_alloc mode, int * n_pf_log, int batch = 4,
        bool invalidate = false) {
    mock_setup(mock, "MockGPU", total, workspace);

#if defined(_WIN32)
    _putenv_s("GGML_SCHED_PREFETCH", prefetch ? "2" : "0");
#else
    setenv("GGML_SCHED_PREFETCH", prefetch ? "2" : "0", 1);
#endif
    ggml_backend_t gpu = mock_backend_init(&mock.dev, nullptr);
    mock.compute     = gpu;
    mock.n_realloc_unexpected = 0;
    ggml_backend_t cpu = test_cpu_backend_init();
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_buffer_type_t bufts[2] = { &mock.buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 256, false, true);
    ggml_backend_sched_set_prefetch_headroom(sched, headroom);
    ggml_backend_sched_set_realloc_callback(sched, mock_realloc, nullptr);

    const int n = 512;
    ggml_init_params wparams = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(wparams);
    ggml_tensor * w[2];
    for (auto & t : w) {
        t = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n, n);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<float> ident(n*n, 0.0f);
    for (int i = 0; i < n; i++) {
        ident[i*n + i] = 1.0f;
    }
    for (auto & t : w) {
        ggml_backend_tensor_set(t, ident.data(), 0, ggml_nbytes(t));
    }

    // extra: one more node, so the graph size differs (a reserve with a smaller batch is not sufficient for a larger one: llama.cpp reserves the largest batch)
    auto build = [&](ggml_context * ctx, int n_batch, bool extra) {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_batch);
        ggml_set_input(x);
        ggml_set_name(x, "x");
        ggml_tensor * y = ggml_mul_mat(ctx, w[0], x);
        y = ggml_scale(ctx, y, 2.0f);
        y = ggml_mul_mat(ctx, w[1], y);
        if (extra) {
            y = ggml_neg(ctx, y);
        }
        ggml_set_output(y);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        return gf;
    };
    ggml_init_params gparams = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };

    if (mode != MOCK_ALLOC_DIRECT) {
        if (mode == MOCK_ALLOC_RESERVE_UNPREFETCHED) {
            ggml_backend_sched_set_prefetch_callback(sched, mock_prefetch_none, nullptr);
        }
        ggml_context * rctx = ggml_init(gparams);
        GGML_ASSERT(ggml_backend_sched_reserve(sched, mode == MOCK_ALLOC_RESERVE_SMALL ? build(rctx, 4, true) : build(rctx, batch, false)));
        ggml_free(rctx);
        ggml_backend_sched_set_prefetch_callback(sched, nullptr, nullptr);
    }

    ggml_context * ctx = ggml_init(gparams);
    ggml_cgraph * gf = build(ctx, batch, false);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
    const size_t used = mock.used;
    if (getenv("TEST_ALLOC_VERBOSE") != nullptr) {
        fprintf(stderr, "%s: total %zu, prefetch %d, mode %d, batch %d: %zu bytes used\n", __func__, total, (int) prefetch, (int) mode, batch, used);
    }

    ggml_tensor * x = ggml_get_tensor(ctx, "x");
    std::vector<float> xv(ggml_nelements(x));
    for (size_t i = 0; i < xv.size(); i++) {
        xv[i] = (float) i;
    }
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
    const enum ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "\n%s: graph compute failed with status %d, %zu of %zu bytes used, %zu bytes of workspace needed\n",
            __func__, (int) st, used, total, workspace);
    }
    GGML_ASSERT(st == GGML_STATUS_SUCCESS);
    ggml_tensor * out = ggml_graph_node(gf, -1);
    std::vector<float> ov(ggml_nelements(out));
    ggml_backend_tensor_get(out, ov.data(), 0, ggml_nbytes(out));
    for (size_t i = 0; i < ov.size(); i++) {
        GGML_ASSERT(ov[i] == 2.0f*xv[i]);
    }

    if (invalidate) {
        GGML_ASSERT(mock.n_copy_wait > 0);
        ggml_backend_sched_set_prefetch_callback(sched, mock_prefetch_async, nullptr);
        mock.n_copy_wait = 0;
        for (size_t i = 0; i < xv.size(); i++) {
            xv[i] = 3.0f*(float) i;
        }
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, ov.data(), 0, ggml_nbytes(out));
        for (size_t i = 0; i < ov.size(); i++) {
            GGML_ASSERT(ov[i] == 2.0f*xv[i]);
        }
        if (mock.n_copy_wait != 0) {
            fprintf(stderr, "\n%s: %d copy queue waits after the prefetch was invalidated\n", __func__, mock.n_copy_wait);
        }
        GGML_ASSERT(mock.n_copy_wait == 0);
    }

    if (mock.n_realloc_unexpected != 0) {
        fprintf(stderr, "\n%s: %d unexpected graph reallocations (mode %d, prefetch %d)\n", __func__, mock.n_realloc_unexpected, (int) mode, (int) prefetch);
    }
    GGML_ASSERT(mock.n_realloc_unexpected == 0);

    *n_pf_log = mock.n_pf_log;
    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    mock.compute = nullptr;
#if defined(_WIN32)
    _putenv_s("GGML_SCHED_PREFETCH", "");
#else
    unsetenv("GGML_SCHED_PREFETCH");
#endif
    GGML_ASSERT(mock.used == 0);
    return used;
}

// every path that allocates graph buffers with a staging arena must leave the headroom free, else drop the prefetch
static void test_prefetch_headroom() {
    ggml_backend_t cpu = test_cpu_backend_init();
    if (cpu == nullptr) {
        printf("skipped, no CPU backend ");
        return;
    }
    ggml_backend_free(cpu);

    const size_t MiB = 1024*1024;
    void * prev_user_data = nullptr;
    ggml_log_get(&mock_prev_log, &prev_user_data);
    ggml_log_set(mock_log, prev_user_data);
    int n_pf_log = 0;

    const size_t used_off = run_prefetch_headroom(64*MiB, 2*MiB + MiB/2, 2*MiB + MiB/2, false, MOCK_ALLOC_DIRECT, &n_pf_log);
    GGML_ASSERT(n_pf_log == 0);
    const mock_alloc modes[] = { MOCK_ALLOC_DIRECT, MOCK_ALLOC_RESERVE, MOCK_ALLOC_RESERVE_UNPREFETCHED };
    for (mock_alloc mode : modes) {
        const size_t used_on = run_prefetch_headroom(64*MiB, 2*MiB + MiB/2, 2*MiB + MiB/2, true, mode, &n_pf_log);
        GGML_ASSERT(n_pf_log == 1);
        GGML_ASSERT(used_on > used_off + MiB/2);
    }

    for (mock_alloc mode : modes) {
        GGML_ASSERT(run_prefetch_headroom(4*MiB, 2*MiB + MiB/2, 2*MiB + MiB/2, false, mode, &n_pf_log) == used_off);
        GGML_ASSERT(run_prefetch_headroom(4*MiB, 2*MiB + MiB/2, 2*MiB + MiB/2, true,  mode, &n_pf_log) == used_off);
    }

    const size_t used_big = run_prefetch_headroom(6*MiB, 3*MiB + MiB/2, 3*MiB + MiB/2, false, MOCK_ALLOC_RESERVE_SMALL, &n_pf_log, 256);
    GGML_ASSERT(run_prefetch_headroom(6*MiB, 3*MiB + MiB/2, 3*MiB + MiB/2, true, MOCK_ALLOC_RESERVE_SMALL, &n_pf_log, 256) == used_big);
    GGML_ASSERT(n_pf_log == 1);

    run_prefetch_headroom(64*MiB, 2*MiB + MiB/2, 2*MiB + MiB/2, true, MOCK_ALLOC_DIRECT, &n_pf_log, 4, true);
    GGML_ASSERT(n_pf_log == 1);

    ggml_log_set(mock_prev_log, prev_user_data);
}

// a device without the headroom drops its own prefetch, not the prefetch of the other devices
static void test_prefetch_headroom_per_device() {
    ggml_backend_t cpu = test_cpu_backend_init();
    if (cpu == nullptr) {
        printf("skipped, no CPU backend ");
        return;
    }

    const size_t MiB = 1024*1024;
    void * prev_user_data = nullptr;
    ggml_log_get(&mock_prev_log, &prev_user_data);
    ggml_log_set(mock_log, prev_user_data);

    mock_setup(mock,  "MockGPU",   64*MiB, 2*MiB + MiB/2);
    mock_setup(mock2, "MockGPU-B",  3*MiB, MiB);
#if defined(_WIN32)
    _putenv_s("GGML_SCHED_PREFETCH", "2");
#else
    setenv("GGML_SCHED_PREFETCH", "2", 1);
#endif
    ggml_backend_t gpu_a = mock_backend_init(&mock.dev, nullptr);
    ggml_backend_t gpu_b = mock_backend_init(&mock2.dev, nullptr);
    mock.compute  = gpu_a;
    mock2.compute = gpu_b;
    ggml_backend_t backends[3] = { gpu_a, gpu_b, cpu };
    ggml_backend_buffer_type_t bufts[3] = { &mock.buft, &mock2.buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 3, 256, false, true);
    ggml_backend_sched_set_prefetch_headroom(sched, 2*MiB + MiB/2);

    const int n = 512;
    ggml_init_params wparams = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(wparams);
    ggml_tensor * w[2];
    for (auto & t : w) {
        t = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n, n);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<float> ident(n*n, 0.0f);
    for (int i = 0; i < n; i++) {
        ident[i*n + i] = 1.0f;
    }
    for (auto & t : w) {
        ggml_backend_tensor_set(t, ident.data(), 0, ggml_nbytes(t));
    }

    ggml_init_params gparams = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(gparams);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 4);
    ggml_set_input(x);
    ggml_tensor * y0 = ggml_mul_mat(ctx, w[0], x);
    ggml_tensor * y1 = ggml_scale(ctx, y0, 2.0f);
    ggml_tensor * y2 = ggml_mul_mat(ctx, w[1], y1);
    ggml_set_output(y2);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y2);
    ggml_backend_sched_set_tensor_backend(sched, y0, gpu_a);
    ggml_backend_sched_set_tensor_backend(sched, y2, gpu_b);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));

    std::vector<float> xv(ggml_nelements(x));
    for (size_t i = 0; i < xv.size(); i++) {
        xv[i] = (float) i;
    }
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> ov(ggml_nelements(y2));
    ggml_backend_tensor_get(y2, ov.data(), 0, ggml_nbytes(y2));
    for (size_t i = 0; i < ov.size(); i++) {
        GGML_ASSERT(ov[i] == 2.0f*xv[i]);
    }

    // the copy queue of a device with its prefetch waits on the events of its compute queue
    if (mock.n_copy_wait == 0 || mock2.n_copy_wait != 0) {
        fprintf(stderr, "\n%s: copy queue waits: %d on %s, %d on %s\n", __func__, mock.n_copy_wait, mock.name, mock2.n_copy_wait, mock2.name);
    }
    GGML_ASSERT(mock.n_copy_wait > 0);
    GGML_ASSERT(mock2.n_copy_wait == 0);

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(cpu);
    ggml_backend_free(gpu_a);
    ggml_backend_free(gpu_b);
    mock.compute  = nullptr;
    mock2.compute = nullptr;
#if defined(_WIN32)
    _putenv_s("GGML_SCHED_PREFETCH", "");
#else
    unsetenv("GGML_SCHED_PREFETCH");
#endif
    GGML_ASSERT(mock.used == 0 && mock2.used == 0);
    ggml_log_set(mock_prev_log, prev_user_data);
}

static void test_backend_graph_optimize(ggml_backend_t /*backend*/, ggml_cgraph * graph, ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(graph->n_nodes == 3);
    params->add_alloc_dep(params->user_data, graph->nodes[0], graph->nodes[2]);
}

static bool graph_reuses_allocation(bool add_alloc_dep) {
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_scale(ctx, x[0], 2.0f);
    x[2] = ggml_scale(ctx, x[1], 2.0f);
    x[3] = ggml_scale(ctx, x[2], 2.0f);

    ggml_set_output(x[3]);
    ggml_build_forward_expand(graph, x[3]);

    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    if (add_alloc_dep) {
        backend.context->backend.iface.graph_optimize = test_backend_graph_optimize;
    }

    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;
    ggml_backend_sched_ptr     sched(ggml_backend_sched_new(&backend_ptr, &buft, 1, 8, false, true));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));

    return x[1]->data == x[2]->data;
}

static void test_graph_optimize_alloc_dep() {
    GGML_ASSERT(graph_reuses_allocation(false));
    GGML_ASSERT(!graph_reuses_allocation(true));
}

static void test_backend_graph_optimize_no_view_reuse(ggml_backend_t /*backend*/, ggml_cgraph * /*graph*/, ggml_backend_graph_optimize_params * params) {
    params->disable_view_parent_reuse(params->user_data);
}

// x3 = scale(reshape(x1)): x3 is computed in place over the view parent x1 unless the backend turned that off
static bool graph_reuses_view_parent(bool disable) {
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_scale(ctx, x[0], 2.0f);
    x[2] = ggml_reshape_2d(ctx, x[1], 2, 2);
    x[3] = ggml_scale(ctx, x[2], 2.0f);

    ggml_set_output(x[3]);
    ggml_build_forward_expand(graph, x[3]);

    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    if (disable) {
        backend.context->backend.iface.graph_optimize = test_backend_graph_optimize_no_view_reuse;
    }

    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;
    ggml_backend_sched_ptr     sched(ggml_backend_sched_new(&backend_ptr, &buft, 1, 8, false, true));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    check_all_allocated(graph);

    return x[1]->data == x[3]->data;
}

static void test_graph_optimize_no_view_parent_reuse() {
    GGML_ASSERT(graph_reuses_view_parent(false));
    GGML_ASSERT(!graph_reuses_view_parent(true));
}

// scratch tensors requested by test_backend_graph_optimize_scratch
static ggml_tensor * test_scratch[2];

static void test_backend_graph_optimize_scratch(ggml_backend_t /*backend*/, ggml_cgraph * graph, ggml_backend_graph_optimize_params * params) {
    // nodes: x1 = cont(x0), x2 = scale(x1), x3 = scale(x2), x4 = scale(x3)
    GGML_ASSERT(graph->n_nodes == 4);
    // live from before x1 is computed until x2 has been computed
    test_scratch[0] = params->add_scratch(params->user_data, 32, graph->nodes[0], graph->nodes[1]);
    // live only while x3 is computed
    test_scratch[1] = params->add_scratch(params->user_data, 64, graph->nodes[2], graph->nodes[2]);
}

static bool tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uint8_t * a0 = (const uint8_t *) a->data;
    const uint8_t * b0 = (const uint8_t *) b->data;
    return a->buffer == b->buffer && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static void test_graph_optimize_scratch() {
    auto [ctx, graph, ctx_ptr] = make_context();

    // x1 is not computed in place, so x0 is freed once x1 has been computed:
    // a scratch tensor allocated too late would take the memory of x0
    ggml_tensor * x[5];
    x[0] = make_input_with_size(ctx, 32);
    x[1] = ggml_cont(ctx, x[0]);
    for (int i = 2; i < 5; i++) {
        x[i] = ggml_scale(ctx, x[i - 1], 2.0f);
    }
    assign_names(ctx);

    ggml_set_output(x[4]);
    ggml_build_forward_expand(graph, x[4]);

    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.context->backend.iface.graph_optimize = test_backend_graph_optimize_scratch;

    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;
    ggml_backend_sched_ptr     sched(ggml_backend_sched_new(&backend_ptr, &buft, 1, 8, false, true));
    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    check_all_allocated(graph);

    ggml_tensor * s0 = test_scratch[0];
    ggml_tensor * s1 = test_scratch[1];
    GGML_ASSERT(s0 && s1 && s0 != s1);
    GGML_ASSERT(s0->type == GGML_TYPE_I8 && ggml_nbytes(s0) == 32);
    GGML_ASSERT(s1->type == GGML_TYPE_I8 && ggml_nbytes(s1) == 64);
    GGML_ASSERT(s0->data != nullptr && s0->buffer != nullptr);
    GGML_ASSERT(s1->data != nullptr && s1->buffer != nullptr);

    // tensors that are live at some point between `first` and `last` must not share memory with the scratch
    for (int i : { 0, 1, 2 }) {
        GGML_ASSERT(!tensors_overlap(s0, x[i]));
    }
    for (int i : { 2, 3 }) {
        GGML_ASSERT(!tensors_overlap(s1, x[i]));
    }

    // s0 is freed once x2 has been computed: x2-x4 are computed in place over x1,
    // and s1 only fits into the memory that x0 and s0 leave free
    GGML_ASSERT(tensors_overlap(s0, s1));
}

// Check that the size reported by ggml_backend_alloc_ctx_tensors_from_buft_size
// matches the actual size of the buffer allocated for the ctx tensors
static ggml_backend_buffer_ptr check_size_matches(ggml_backend_buffer_type_t buft, ggml_context * ctx) {
    std::vector<ggml_tensor *> tensors;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        tensors.push_back(t);
    }

    const size_t expected_size = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(buft, tensors.data(), (int) tensors.size()) == expected_size);

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft));
    GGML_ASSERT((buffer != nullptr) == (expected_size != 0));
    if (buffer) {
        GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == expected_size);
    }
    return buffer;
}

// Check that all tensors are placed in a single buffer when they fit within the
// backend's max size
static void test_buft_alloc_buffer_n_single_buffer() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[3];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = ggml_add(ctx, x[0], x[1]);
    assign_names(ctx);

    ggml_tensor * tensors[3] = { x[0], x[1], x[2] };
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(!ggml_backend_buffer_is_multi_buffer(buffer.get()));
    GGML_ASSERT(backend.context->buffers.size() == 1);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 24);
    for (ggml_tensor * t : tensors) {
        GGML_ASSERT(t->buffer == buffer.get());
        GGML_ASSERT(t->data != nullptr);
    }
    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            GGML_ASSERT(!memory_overlap(tensors[i], tensors[j]));
        }
    }
}

// Check that tensors are split across multiple underlying buffers when they don't
// fit within the backend's max size
static void test_buft_alloc_buffer_n_multi_buffer() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[4] = { x[0], x[1], x[2], x[3] };
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 4));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer.get()));
    GGML_ASSERT(backend.context->buffers.size() == 2);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 32);
    for (ggml_tensor * t : tensors) {
        GGML_ASSERT(t->buffer != nullptr);
        GGML_ASSERT(t->data != nullptr);
    }
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            GGML_ASSERT(!memory_overlap(tensors[i], tensors[j]));
        }
    }
}

// Check that allocating tensors with zero total size returns nullptr
static void test_buft_alloc_buffer_n_zero_size() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_1d(ctx, 0);
    x[1] = make_input_1d(ctx, 0);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2) == nullptr);
    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type) == nullptr);
    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, &backend.buffer_type) == 0);
}

// Check that tensors already allocated to a buffer are left in place, and only the
// remaining tensors are allocated to a new buffer
static void test_buft_alloc_buffer_n_already_allocated() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * a[2];
    a[0] = make_input_with_size(ctx, 8);
    a[1] = make_input_with_size(ctx, 8);
    assign_names(ctx, "a");

    ggml_backend_buffer_ptr buf_a(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type));
    GGML_ASSERT(buf_a != nullptr);

    ggml_tensor * b = make_input_with_size(ctx, 8);
    assign_names(ctx, "b");

    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, &backend.buffer_type) == 8);
    GGML_ASSERT(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, a, 2) == nullptr);

    ggml_tensor * tensors[3] = { a[0], a[1], b };
    ggml_backend_buffer_ptr buf_b(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buf_b != nullptr);
    GGML_ASSERT(backend.context->buffers.size() == 2);
    GGML_ASSERT(a[0]->buffer == buf_a.get());
    GGML_ASSERT(a[1]->buffer == buf_a.get());
    GGML_ASSERT(b->buffer == buf_b.get());
    GGML_ASSERT(ggml_backend_buffer_get_size(buf_b.get()) == 8);
    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type) == nullptr);
}

// Check that views don't require any extra memory and share the base tensor's data
static void test_buft_alloc_buffer_n_views() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * base  = make_input_1d(ctx, 4);
    ggml_tensor * view  = ggml_view_1d(ctx, base, 2, 0);
    ggml_tensor * extra = make_input_1d(ctx, 2);
    assign_names(ctx);

    ggml_tensor * tensors[3] = { base, view, extra };
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(backend.context->buffers.size() == 1);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 24);
    GGML_ASSERT(base->buffer == buffer.get());
    GGML_ASSERT(view->buffer == buffer.get());
    GGML_ASSERT(extra->buffer == buffer.get());
    GGML_ASSERT(view->data == base->data);
}

// Check that the reported size matches the allocated size in various scenarios:
// single buffer, multi buffer, and views
static void test_alloc_ctx_tensors_from_buft_size_matches() {
    {
        dummy_backend backend      = dummy_backend_init(SIZE_MAX, 8);
        auto [ctx, graph, ctx_ptr] = make_context();

        ggml_tensor * x[3];
        x[0] = make_input_with_size(ctx, 4);
        x[1] = make_input_with_size(ctx, 4);
        x[2] = make_input_with_size(ctx, 8);
        assign_names(ctx);

        GGML_UNUSED(x);

        ggml_backend_buffer_ptr buffer = check_size_matches(&backend.buffer_type, ctx);
        GGML_ASSERT(buffer != nullptr);
        GGML_ASSERT(backend.context->allocated_total() == 24);
    }
    {
        dummy_backend backend      = dummy_backend_init(16);
        auto [ctx, graph, ctx_ptr] = make_context();

        ggml_tensor * x[4];
        x[0] = make_input_with_size(ctx, 8);
        x[1] = make_input_with_size(ctx, 8);
        x[2] = make_input_with_size(ctx, 8);
        x[3] = make_input_with_size(ctx, 8);
        assign_names(ctx);

        GGML_UNUSED(x);

        ggml_backend_buffer_ptr buffer = check_size_matches(&backend.buffer_type, ctx);
        GGML_ASSERT(buffer != nullptr);
        GGML_ASSERT(backend.context->allocated_total() == 32);
    }
    {
        dummy_backend backend      = dummy_backend_init(SIZE_MAX);
        auto [ctx, graph, ctx_ptr] = make_context();

        ggml_tensor * base  = make_input_1d(ctx, 4);
        ggml_tensor * view  = ggml_view_1d(ctx, base, 2, 0);
        ggml_tensor * extra = make_input_1d(ctx, 2);
        assign_names(ctx);

        GGML_UNUSED(view);
        GGML_UNUSED(extra);

        ggml_backend_buffer_ptr buffer = check_size_matches(&backend.buffer_type, ctx);
        GGML_ASSERT(buffer != nullptr);
        GGML_ASSERT(backend.context->allocated_total() == 24);
    }
}

// Check that a backend-provided alloc_buffer_n implementation takes precedence over
// the default one
static void test_buft_alloc_buffer_n_custom_override() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.alloc_buffer_n = dummy_backend_buffer_type_alloc_buffer_n_custom;

    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(backend.context->custom_alloc_buffer_n_called);
    GGML_ASSERT(backend.context->buffers.size() == 1);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 64);
    GGML_ASSERT(x[0]->buffer == buffer.get());
    GGML_ASSERT(x[1]->buffer == buffer.get());
}

// Check that get_alloc_size_n predicts a single buffer allocation
static void test_buft_get_alloc_size_n_single_buffer() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 16);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 16);
}

// Check that get_alloc_size_n accounts for splitting into multiple buffers
static void test_buft_get_alloc_size_n_multi_buffer() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[4] = { x[0], x[1], x[2], x[3] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 4) == 32);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 4));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer.get()));
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 32);
}

// Check that a tensor larger than max_size is still accounted for
static void test_buft_get_alloc_size_n_single_tensor_exceeds_max() {
    dummy_backend backend      = dummy_backend_init(8);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x = make_input_with_size(ctx, 16);
    assign_names(ctx);

    ggml_tensor * tensors[1] = { x };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 1) == 16);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 1));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 16);
}

// Check that zero-size tensors report a total allocation size of 0
static void test_buft_get_alloc_size_n_zero_size() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_1d(ctx, 0);
    x[1] = make_input_1d(ctx, 0);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 0);
    GGML_ASSERT(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2) == nullptr);
}

// Check that already-allocated tensors are not counted again
static void test_buft_get_alloc_size_n_already_allocated() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * a[2];
    a[0] = make_input_with_size(ctx, 8);
    a[1] = make_input_with_size(ctx, 8);
    assign_names(ctx, "a");

    ggml_backend_buffer_ptr buf_a(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type));
    GGML_ASSERT(buf_a != nullptr);

    ggml_tensor * b = make_input_with_size(ctx, 8);
    assign_names(ctx, "b");

    ggml_tensor * tensors[3] = { a[0], a[1], b };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 3) == 8);

    ggml_backend_buffer_ptr buf_b(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buf_b != nullptr);
    GGML_ASSERT(backend.context->buffers.size() == 2);
    GGML_ASSERT(a[0]->buffer == buf_a.get());
    GGML_ASSERT(a[1]->buffer == buf_a.get());
    GGML_ASSERT(b->buffer == buf_b.get());
    GGML_ASSERT(ggml_backend_buffer_get_size(buf_b.get()) == 8);
}

// Check that views do not add to the projected allocation size
static void test_buft_get_alloc_size_n_views() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * base  = make_input_1d(ctx, 4);
    ggml_tensor * view  = ggml_view_1d(ctx, base, 2, 0);
    ggml_tensor * extra = make_input_1d(ctx, 2);
    assign_names(ctx);

    ggml_tensor * tensors[3] = { base, view, extra };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 3) == 24);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 24);
}

// Check that n_tensors == 0 is handled
static void test_buft_get_alloc_size_n_n_tensors_zero() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, nullptr, 0) == 0);
    GGML_ASSERT(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, nullptr, 0) == nullptr);
}

// Check that get_alloc_size_n respects the backend alignment
static void test_buft_get_alloc_size_n_alignment() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX, 16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 4);
    x[1] = make_input_with_size(ctx, 4);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 32);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 32);
}

// Check that a backend-provided get_alloc_size_n implementation takes precedence over
// the default one
static void test_buft_get_alloc_size_n_custom_override() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.alloc_buffer_n   = dummy_backend_buffer_type_alloc_buffer_n_custom;
    backend.buffer_type.iface.get_alloc_size_n = dummy_backend_buffer_type_get_alloc_size_n_custom;

    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 64);
    GGML_ASSERT(backend.context->custom_get_alloc_size_n_called);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(backend.context->custom_alloc_buffer_n_called);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 64);
}

// Check that the custom get_alloc_size_n override is used by the context size helper
static void test_buft_get_alloc_size_n_custom_override_ctx_size() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.get_alloc_size_n = dummy_backend_buffer_type_get_alloc_size_n_custom;

    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    GGML_UNUSED(x);

    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, &backend.buffer_type) == 64);
}

// Check that querying the projected allocation size does not allocate anything
static void test_buft_get_alloc_size_n_does_not_allocate() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 16);
    GGML_ASSERT(backend.context->buffers.empty());
    GGML_ASSERT(x[0]->data == nullptr);
    GGML_ASSERT(x[1]->data == nullptr);
}

// Parent larger than max_size splits off a view-only tail with size 0.
// That tail is not in the alloc plan, so views must be initialized after the split.
static void test_view_init_after_max_size_split() {
    const size_t max_size = 16;
    dummy_backend backend = dummy_backend_init(max_size);
    auto [ctx, graph, ctx_ptr] = make_context();
    (void) graph;

    ggml_tensor * parent = make_input_with_size(ctx, 24); // 6 x f32, > max_size
    ggml_tensor * view0  = ggml_view_1d(ctx, parent, 2, 0);
    ggml_tensor * view1  = ggml_view_1d(ctx, parent, 2, 2 * sizeof(float));
    assign_names(ctx);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type));
    GGML_ASSERT(buf);

    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        GGML_ASSERT(t->buffer != nullptr);
        GGML_ASSERT(t->data != nullptr);
    }
    GGML_ASSERT(view0->view_src == parent);
    GGML_ASSERT(view1->view_src == parent);
}

static void test_sched_grow_graph_size() {
    dummy_backend backend_0 = dummy_backend_init(SIZE_MAX);
    dummy_backend backend_1 = dummy_backend_init(SIZE_MAX);
    ggml_backend_t             backends[2] = { &backend_0.context->backend, &backend_1.context->backend };
    ggml_backend_buffer_type_t bufts[2]    = { &backend_0.buffer_type,      &backend_1.buffer_type      };

    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, 16, false, false));

    auto [ctx_w, graph_w, ctx_w_ptr] = make_context();
    ggml_tensor * w = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, 16);
    ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, bufts[0]));

    ggml_init_params params{};
    params.mem_size = 360 * ggml_tensor_overhead() + 3 * ggml_graph_overhead();
    params.no_alloc = true;
    ggml_context_ptr ctx_ptr(ggml_init(params));
    ggml_context * ctx = ctx_ptr.get();

    // w is used on the other backend: the split puts a copy of w in the context buffer that the growth frees
    ggml_tensor * y = ggml_add(ctx, make_input_1d(ctx, 16), w);
    ggml_cgraph * small = ggml_new_graph(ctx);
    ggml_build_forward_expand(small, y);
    ggml_backend_sched_reset(sched.get());
    ggml_backend_sched_set_tensor_backend(sched.get(), y, backends[1]);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), small));

    ggml_tensor * x = ggml_add(ctx, make_input_1d(ctx, 16), w);
    ggml_backend_sched_set_tensor_backend(sched.get(), x, backends[1]);
    for (int i = 0; i < 40; i++) {
        x = ggml_scale(ctx, x, 2.0f);
    }
    ggml_cgraph * big = ggml_new_graph(ctx);
    ggml_build_forward_expand(big, x);
    GGML_ASSERT(big->n_nodes + big->n_leafs > 16);

    // no reset since the previous graph: the copy of w is still in the hash table
    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), big));

    x = make_input_1d(ctx, 16);
    ggml_tensor * assigned = nullptr;
    for (int i = 0; i < 300; i++) {
        x = ggml_scale(ctx, x, 2.0f);
        if (i == 150) {
            assigned = x;
        }
    }
    ggml_set_output(x);
    ggml_cgraph * huge = ggml_new_graph(ctx);
    ggml_build_forward_expand(huge, x);
    GGML_ASSERT(huge->n_nodes + huge->n_leafs > 4 * (big->n_nodes + big->n_leafs));

    ggml_backend_sched_reset(sched.get());
    // the last backend is the default one, assign to the other one
    ggml_backend_sched_set_tensor_backend(sched.get(), assigned, backends[0]);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), huge));
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), assigned) == backends[0]);
}

// after a release, ggml_gallocr_alloc_released brings the buffer back at a given size (e.g. the first reserve) in one allocation,
// and a later graph that fits in it is planned without allocating again
static void test_alloc_released() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX, /*align*/ 4);
    auto build = [](ggml_context * ctx, ggml_cgraph * graph, size_t size) {
        ggml_tensor * a = make_input_with_size(ctx, size);
        ggml_tensor * b = make_input_with_size(ctx, size);
        ggml_tensor * c = ggml_add(ctx, a, b);
        assign_names(ctx);
        ggml_set_output(c);
        ggml_build_forward_expand(graph, c);
    };
    ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new(&backend.buffer_type));
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        build(ctx, graph, 16);
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
    }
    const size_t first = ggml_gallocr_get_buffer_size(galloc.get(), 0);
    GGML_ASSERT(first > 0);
    // in use: refused
    GGML_ASSERT(!ggml_gallocr_alloc_released(galloc.get(), 0, first));
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        build(ctx, graph, 64);
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
    }
    GGML_ASSERT(ggml_gallocr_get_buffer_size(galloc.get(), 0) > first);

    ggml_gallocr_release(galloc.get());
    GGML_ASSERT(ggml_gallocr_get_buffer_size(galloc.get(), 0) == 0);
    GGML_ASSERT(backend.context->buffers.empty());
    GGML_ASSERT(!ggml_gallocr_alloc_released(galloc.get(), 0, 0));
    GGML_ASSERT(ggml_gallocr_alloc_released(galloc.get(), 0, first));
    GGML_ASSERT(ggml_gallocr_get_buffer_size(galloc.get(), 0) == first);
    GGML_ASSERT(backend.context->buffers.size() == 1);
    ggml_backend_buffer_t buf = backend.context->buffers[0];
    // allocated again: refused
    GGML_ASSERT(!ggml_gallocr_alloc_released(galloc.get(), 0, first));
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        build(ctx, graph, 16);
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
        check_all_allocated(graph);
        GGML_ASSERT(ggml_graph_node(graph, 0)->buffer == buf);
    }
    GGML_ASSERT(backend.context->buffers.size() == 1 && backend.context->buffers[0] == buf);
    GGML_ASSERT(ggml_gallocr_get_buffer_size(galloc.get(), 0) == first);

    // a buffer type used twice keeps the plain release
    ggml_backend_buffer_type_t bufts[2] = { &backend.buffer_type, &backend.buffer_type };
    ggml_gallocr_ptr galloc2 = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
    ggml_gallocr_release(galloc2.get());
    GGML_ASSERT(!ggml_gallocr_alloc_released(galloc2.get(), 0, first));
}

static void run(const char * name, void (*f)()) {
    printf("%s ", name);
    fflush(stdout);
    f();
    printf("PASSED\n");
}

//
// schedulers that share compute buffers

static ggml_tensor * make_scale_graph(ggml_context * ctx, ggml_cgraph * graph, size_t size_bytes) {
    ggml_tensor * out = ggml_scale(ctx, make_input_with_size(ctx, size_bytes), 2.0f);
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);
    return out;
}

static ggml_backend_sched_ptr make_sched(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    return ggml_backend_sched_ptr(ggml_backend_sched_new(&backend, &buft, 1, 16, false, false));
}

static ggml_backend_sched_ptr make_child_sched(ggml_backend_sched_t parent, ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    return ggml_backend_sched_ptr(ggml_backend_sched_new_child(parent, &backend, &buft, 1, 16, false, false));
}

static void test_sched_share_buffers() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;

    ggml_backend_sched_ptr sched_a = make_sched(backend_ptr, buft);
    ggml_backend_sched_ptr sched_b = make_child_sched(sched_a.get(), backend_ptr, buft);

    auto [ctx_a, graph_a, ctx_a_ptr] = make_context();
    ggml_tensor * out_a = make_scale_graph(ctx_a, graph_a, 64);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a));
    const size_t size_a = backend.context->allocated_total();
    GGML_ASSERT(size_a > 0);

    // a smaller graph is allocated in the same buffer
    auto [ctx_b, graph_b, ctx_b_ptr] = make_context();
    ggml_tensor * out_b = make_scale_graph(ctx_b, graph_b, 16);

    GGML_ASSERT(!ggml_backend_sched_can_reuse(sched_b.get()));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_b.get(), graph_b));
    GGML_ASSERT(backend.context->allocated_total() == size_a);
    GGML_ASSERT(out_b->buffer == out_a->buffer);

    // both graphs stay allocated
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_a.get()));
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_b.get()));

    // a larger graph grows the shared buffer: the old one is freed first, and the graph of A is no longer allocated
    auto [ctx_c, graph_c, ctx_c_ptr] = make_context();
    ggml_tensor * out_c = make_scale_graph(ctx_c, graph_c, 256);

    ggml_backend_sched_reset(sched_b.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_b.get(), graph_c));
    const size_t size_c = backend.context->allocated_total();
    GGML_ASSERT(size_c > size_a);
    GGML_ASSERT(backend.context->buffers.size() == 1);
    GGML_ASSERT(backend.context->peak == size_c);
    GGML_ASSERT(!ggml_backend_sched_can_reuse(sched_a.get()));
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_b.get()));

    // A builds its graph again (the old tensors point to the freed buffer) and allocates it in the grown buffer, B keeps its graph
    auto [ctx_a2, graph_a2, ctx_a2_ptr] = make_context();
    ggml_tensor * out_a2 = make_scale_graph(ctx_a2, graph_a2, 64);

    ggml_backend_sched_reset(sched_a.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a2));
    GGML_ASSERT(backend.context->allocated_total() == size_c);
    GGML_ASSERT(out_a2->buffer == out_c->buffer);
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_b.get()));

    // the buffer is freed with the last scheduler that uses it, the parent can go first
    sched_a.reset();
    GGML_ASSERT(backend.context->allocated_total() == size_c);
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_b.get()));
    sched_b.reset();
    GGML_ASSERT(backend.context->allocated_total() == 0);
}

static void dummy_backend_buffer_reset(ggml_backend_buffer_t /*buffer*/) {}

// when a reset of the buffer frees tensor state (e.g. extras), allocating a graph invalidates the graphs of the other schedulers
static void test_sched_share_buffers_reset() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.context->buffer_interface.reset = dummy_backend_buffer_reset;
    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;

    auto [ctx_a, graph_a, ctx_a_ptr] = make_context();
    make_scale_graph(ctx_a, graph_a, 64);
    auto [ctx_b, graph_b, ctx_b_ptr] = make_context();
    make_scale_graph(ctx_b, graph_b, 16);

    ggml_backend_sched_ptr sched_a = make_sched(backend_ptr, buft);
    ggml_backend_sched_ptr sched_b = make_child_sched(sched_a.get(), backend_ptr, buft);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a));

    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_b.get(), graph_b));
    GGML_ASSERT(!ggml_backend_sched_can_reuse(sched_a.get()));
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_b.get()));

    // the tensors of graph_a are already allocated, so A builds its graph again
    auto [ctx_a2, graph_a2, ctx_a2_ptr] = make_context();
    make_scale_graph(ctx_a2, graph_a2, 64);

    ggml_backend_sched_reset(sched_a.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a2));
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_a.get()));
    GGML_ASSERT(!ggml_backend_sched_can_reuse(sched_b.get()));
}

static size_t test_alloc_limit = SIZE_MAX;

static ggml_backend_buffer_t dummy_backend_buffer_type_alloc_buffer_limited(ggml_backend_buffer_type_t buft, size_t size) {
    if (size > test_alloc_limit) {
        return nullptr;
    }
    return dummy_backend_buffer_type_alloc_buffer(buft, size);
}

// a child that fails to grow the shared buffer leaves it freed, the parent allocates it again
static void test_sched_share_buffers_grow_fail() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.alloc_buffer = dummy_backend_buffer_type_alloc_buffer_limited;
    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;

    test_alloc_limit = 128;

    ggml_backend_sched_ptr sched_a = make_sched(backend_ptr, buft);
    ggml_backend_sched_ptr sched_b = make_child_sched(sched_a.get(), backend_ptr, buft);

    auto [ctx_a, graph_a, ctx_a_ptr] = make_context();
    make_scale_graph(ctx_a, graph_a, 64);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a));

    auto [ctx_b, graph_b, ctx_b_ptr] = make_context();
    make_scale_graph(ctx_b, graph_b, 256);
    GGML_ASSERT(!ggml_backend_sched_alloc_graph(sched_b.get(), graph_b));
    GGML_ASSERT(!ggml_backend_sched_can_reuse(sched_a.get()));

    auto [ctx_a2, graph_a2, ctx_a2_ptr] = make_context();
    ggml_tensor * out_a2 = make_scale_graph(ctx_a2, graph_a2, 64);

    ggml_backend_sched_reset(sched_a.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a2));
    GGML_ASSERT(out_a2->buffer != NULL);

    test_alloc_limit = SIZE_MAX;
}

// a scheduler that releases the shared buffers: the graphs of the others are no longer allocated, and a plan larger than
// the buffers allocated since is made again instead of using its old offsets
static void test_sched_share_buffers_release() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;

    ggml_backend_sched_ptr sched_a = make_sched(backend_ptr, buft);
    ggml_backend_sched_ptr sched_b = make_child_sched(sched_a.get(), backend_ptr, buft);

    auto [ctx_a, graph_a, ctx_a_ptr] = make_context();
    make_scale_graph(ctx_a, graph_a, 256);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a));
    const size_t size_a = backend.context->allocated_total();

    auto [ctx_b, graph_b, ctx_b_ptr] = make_context();
    make_scale_graph(ctx_b, graph_b, 16);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_b.get(), graph_b));
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_a.get()));

    ggml_backend_sched_release_buffers(sched_b.get());
    GGML_ASSERT(backend.context->allocated_total() == 0);
    GGML_ASSERT(!ggml_backend_sched_can_reuse(sched_a.get()));

    // B allocates less than the plan of A needs
    auto [ctx_b2, graph_b2, ctx_b2_ptr] = make_context();
    make_scale_graph(ctx_b2, graph_b2, 16);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_b.get(), graph_b2));
    GGML_ASSERT(backend.context->allocated_total() < size_a);

    auto [ctx_a2, graph_a2, ctx_a2_ptr] = make_context();
    ggml_tensor * out_a2 = make_scale_graph(ctx_a2, graph_a2, 256);
    ggml_backend_sched_reset(sched_a.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a2));
    GGML_ASSERT(backend.context->allocated_total() >= size_a);
    GGML_ASSERT((char *) out_a2->data + ggml_nbytes(out_a2) <=
        (char *) ggml_backend_buffer_get_base(out_a2->buffer) + ggml_backend_buffer_get_size(out_a2->buffer));
}

// a graph kept by one scheduler while another one grows the shared buffer: a plan saved after that must not bring the graph back,
// its tensors point to the freed buffer
static void test_sched_share_buffers_stale_plan() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.context->backend.iface.graph_compute = [](ggml_backend_t, ggml_cgraph *) { return GGML_STATUS_SUCCESS; };
    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;

    for (bool child_keeps : { false, true }) {
        ggml_backend_sched_ptr parent = make_sched(backend_ptr, buft);
        ggml_backend_sched_ptr child  = make_child_sched(parent.get(), backend_ptr, buft);
        ggml_backend_sched_t sched_a = child_keeps ? child.get()  : parent.get();
        ggml_backend_sched_t sched_b = child_keeps ? parent.get() : child.get();

        // A keeps a small graph
        auto [ctx_a, graph_a, ctx_a_ptr] = make_context();
        ggml_tensor * out_a = make_scale_graph(ctx_a, graph_a, 64);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a, graph_a));

        ggml_backend_sched_plan_t plan = ggml_backend_sched_plan_save(sched_a);
        GGML_ASSERT(plan != nullptr);

        // B grows the shared buffer
        auto [ctx_b, graph_b, ctx_b_ptr] = make_context();
        make_scale_graph(ctx_b, graph_b, 256);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_b, graph_b));
        GGML_ASSERT(!ggml_backend_sched_can_reuse(sched_a));

        ggml_backend_sched_plan_t plan_late = ggml_backend_sched_plan_save(sched_a);

        // computing the graph would read and write the freed buffer
        GGML_ASSERT(ggml_backend_sched_graph_compute_async(sched_a, graph_a) == GGML_STATUS_FAILED);
        GGML_ASSERT(ggml_backend_sched_graph_compute_async(sched_b, graph_b) == GGML_STATUS_SUCCESS);

        // A allocates another graph in the grown buffer, then selects the kept one again and sets its input
        auto [ctx_c, graph_c, ctx_c_ptr] = make_context();
        make_scale_graph(ctx_c, graph_c, 16);
        ggml_backend_sched_reset(sched_a);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a, graph_c));

        for (ggml_backend_sched_plan_t p : { plan, plan_late }) {
            ggml_backend_sched_reset(sched_a);
            if (ggml_backend_sched_plan_restore(sched_a, p) && ggml_backend_sched_can_reuse(sched_a)) {
                const int32_t data[2] = { 34, 34 };
                ggml_backend_tensor_set(out_a->src[0], data, 0, sizeof(data));
                GGML_ABORT("restored a graph in a freed buffer");
            }
            ggml_backend_sched_plan_free(p);
        }
    }
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// a model split over two devices with four input copies: one plan serves the copies in turn, each copy keeps memory of its own, and steps of another
// shape between prompt steps that grow do not cost a new plan
static void test_sched_keeps_plans_with_copies(bool keeps) {
    // read when a scheduler is created
#ifdef _WIN32
    _putenv_s("GGML_ALLOC_PLANS_COPIES", keeps ? "1" : "0");
#else
    setenv("GGML_ALLOC_PLANS_COPIES", keeps ? "1" : "0", 1);
#endif

    dummy_backend backend_0 = dummy_backend_init(SIZE_MAX);
    dummy_backend backend_1 = dummy_backend_init(SIZE_MAX);
    ggml_backend_t             backends[2] = { &backend_0.context->backend, &backend_1.context->backend };
    ggml_backend_buffer_type_t bufts[2]    = { &backend_0.buffer_type,      &backend_1.buffer_type      };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, 256, /*parallel =*/ true, false));
    const int n_copies = ggml_backend_sched_get_n_copies(sched.get());
    if (n_copies < 2) {
        return; // built with GGML_SCHED_MAX_COPIES=1
    }

    int n_plans = 0;
    ggml_backend_sched_set_realloc_callback(sched.get(), [](ggml_backend_sched_t, ggml_cgraph *, bool, bool, void * data) { ++*(int *) data; }, &n_plans);

    // returns the place of the input that the second device reads in this step
    const auto step = [&](int n_nodes, int64_t size, bool reserve) -> const char * {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * mask = make_input_1d(ctx, size);
        ggml_tensor * x    = make_input_1d(ctx, size);
        for (int i = 0; i < n_nodes; i++) {
            x = ggml_add(ctx, x, mask);
        }
        ggml_set_output(x);
        ggml_build_forward_expand(graph, x);
        ggml_backend_sched_reset(sched.get());
        for (int i = 0; i < n_nodes; i++) {
            ggml_backend_sched_set_tensor_backend(sched.get(), graph->nodes[i], backends[i >= n_nodes/2]);
        }
        if (reserve) {
            GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
            return nullptr;
        }
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
        const ggml_tensor * in = graph->nodes[n_nodes/2]->src[1];
        for (int i = 0; i < n_nodes; i++) {
            const ggml_tensor * t = graph->nodes[i];
            GGML_ASSERT(t->buffer != nullptr && ggml_backend_buffer_get_type(t->buffer) == bufts[i >= n_nodes/2]);
            GGML_ASSERT((const char *) t->data + ggml_nbytes(t) <=
                (const char *) ggml_backend_buffer_get_base(t->buffer) + ggml_backend_buffer_get_size(t->buffer));
            // nothing may write over an input
            for (const ggml_tensor * s : { (const ggml_tensor *) graph->nodes[0]->src[0], (const ggml_tensor *) graph->nodes[0]->src[1], in }) {
                GGML_ASSERT(t->buffer != s->buffer || (const char *) t->data + ggml_nbytes(t) <= (const char *) s->data ||
                    (const char *) s->data + ggml_nbytes(s) <= (const char *) t->data);
            }
        }
        return (const char *) in->data;
    };

    step(20, 256, true);
    std::vector<const char *> at;
    for (int i = 0; i < 2*n_copies; i++) {
        at.push_back(step(20, 256, false));
    }
    GGML_ASSERT(n_plans == 0);
    for (int i = 0; i < n_copies; i++) {
        GGML_ASSERT(at[i] == at[i + n_copies]); // the same copy at the same place
        for (int j = 0; j < i; j++) {
            GGML_ASSERT(at[i] >= at[j] + 256*sizeof(float) || at[j] >= at[i] + 256*sizeof(float));
        }
    }

    for (int64_t size : { 48, 64, 96, 128, 256 }) {
        step(24, 8, false);
        step(20, size - 8, false);
        step(22, size - 8, false); // a third shape that grows
        step(20, size, false);
    }
    GGML_ASSERT(keeps ? n_plans <= 7 : n_plans >= 20);
}
// SPDX-SnippetEnd

static void test_sched_keeps_plans() {
    // read when a scheduler is created
    const char * env_before = getenv("GGML_ALLOC_PLANS");
    const std::string before = env_before ? env_before : "";
#if defined(_WIN32)
    _putenv_s("GGML_ALLOC_PLANS", "1");
#else
    setenv("GGML_ALLOC_PLANS", "1", 1);
#endif

    dummy_backend backend_0 = dummy_backend_init(SIZE_MAX);
    dummy_backend backend_1 = dummy_backend_init(SIZE_MAX);
    ggml_backend_t             backends[2] = { &backend_0.context->backend, &backend_1.context->backend };
    ggml_backend_buffer_type_t bufts[2]    = { &backend_0.buffer_type,      &backend_1.buffer_type      };

    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, 256, false, false));

    int n_plans = 0;
    ggml_backend_sched_set_realloc_callback(sched.get(), [](ggml_backend_sched_t, ggml_cgraph *, bool, bool, void * data) { ++*(int *) data; }, &n_plans);

    // a chain of n_nodes on the last backend, except one node if on_first is set and all if all_first is set;
    // the last node also reads the first one if keep_first is set
    const auto alloc = [&](int n_nodes, int64_t size, bool reserve = false, bool on_first = false, bool keep_first = false, bool all_first = false) {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * x = make_input_1d(ctx, size);
        ggml_tensor * mid = nullptr;
        ggml_tensor * first_node = nullptr;
        for (int i = 0; i < n_nodes; i++) {
            x = ggml_add(ctx, x, keep_first && i == n_nodes - 1 ? first_node : x);
            mid = i == n_nodes/2 ? x : mid;
            first_node = i == 0 ? x : first_node;
        }
        ggml_set_output(x);
        ggml_build_forward_expand(graph, x);

        ggml_backend_sched_reset(sched.get());
        if (on_first) {
            ggml_backend_sched_set_tensor_backend(sched.get(), mid, backends[0]);
        }
        for (int i = 0; all_first && i < graph->n_leafs; i++) {
            ggml_backend_sched_set_tensor_backend(sched.get(), graph->leafs[i], backends[0]);
        }
        for (int i = 0; all_first && i < graph->n_nodes; i++) {
            ggml_backend_sched_set_tensor_backend(sched.get(), graph->nodes[i], backends[0]);
        }
        if (reserve) {
            GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
            return;
        }
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
        for (int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * t = graph->nodes[i];
            // the scheduler may move the neighbors of a node along with it: each tensor must lie in the buffer of the backend it was given
            const bool first = ggml_backend_sched_get_tensor_backend(sched.get(), graph->nodes[i]) == backends[0];
            GGML_ASSERT(on_first ? t != mid || first : first == all_first);
            const ggml_backend_buffer_type_t want = first ? bufts[0] : bufts[1];
            GGML_ASSERT(t->buffer != nullptr && ggml_backend_buffer_get_type(t->buffer) == want);
            const char * base = (const char *) ggml_backend_buffer_get_base(t->buffer);
            GGML_ASSERT((const char *) t->data + ggml_nbytes(t) <= base + ggml_backend_buffer_get_size(t->buffer));
            // nothing may write over the first node before the last node reads it
            GGML_ASSERT(!keep_first || t == first_node || i == graph->n_nodes - 1 || t->data != first_node->data);
        }
    };

    alloc(20, 256, /*reserve =*/ true);
    alloc(20, 64);
    GGML_ASSERT(n_plans == 0);

    alloc(3, 8); // the first of its shape
    GGML_ASSERT(n_plans == 1);

    for (int64_t size : { 64, 96, 128, 256 }) { // each larger than the last one
        alloc(20, size);
        alloc(3, 8);
    }
    GGML_ASSERT(n_plans == 1);

    alloc(20, 512); // larger than the reserved graph
    GGML_ASSERT(n_plans == 2);
    alloc(3, 8);
    alloc(20, 512);
    GGML_ASSERT(n_plans == 2);

    // the same shape with a node on the other backend: a plan with that node elsewhere must not be taken
    alloc(3, 8);
    for (int i = 0; i < 2; i++) {
        alloc(20, 128, /*reserve =*/ false, /*on_first =*/ true);
        alloc(3, 8);
        alloc(20, 128);
        alloc(3, 8);
    }
    GGML_ASSERT(n_plans == 3); // both plans are kept side by side

    // as many nodes, but connected in another way: in the kept plan a later node writes over the first one
    for (int i = 0; i < 2; i++) {
        alloc(20, 128, /*reserve =*/ false, /*on_first =*/ false, /*keep_first =*/ true);
        alloc(3, 8);
        alloc(20, 128);
        alloc(3, 8);
    }
    GGML_ASSERT(n_plans == 4);

    // the same graph on the other backend
    for (int i = 0; i < 2; i++) {
        alloc(20, 128, /*reserve =*/ false, /*on_first =*/ false, /*keep_first =*/ false, /*all_first =*/ true);
        alloc(3, 8);
        alloc(20, 128);
        alloc(3, 8);
    }
    GGML_ASSERT(n_plans == 5);

    // graphs with a limit for the growth of the buffers (layer groups) are planned as without the switch, and the kept plans stay
    ggml_backend_sched_set_alloc_limit(sched.get(), true, SIZE_MAX);
    for (int i = 0; i < 2; i++) {
        alloc(20, 128);
        alloc(3, 8);
    }
    GGML_ASSERT(n_plans == 9);
    ggml_backend_sched_set_alloc_limit(sched.get(), false, 0);
    for (int i = 0; i < 2; i++) {
        alloc(20, 128);
        alloc(3, 8);
    }
    GGML_ASSERT(n_plans == 9);

#if defined(_WIN32)
    _putenv_s("GGML_ALLOC_PLANS", before.c_str());
#else
    if (env_before) {
        setenv("GGML_ALLOC_PLANS", before.c_str(), 1);
    } else {
        unsetenv("GGML_ALLOC_PLANS");
    }
#endif
}

// a short step does not lie in the wide plan of a whole ubatch: it gets a plan of its own size, once, and both are kept (GGML_ALLOC_PLANS_COMPACT)
static void test_sched_compact_plans() {
    const char * names[3] = { "GGML_ALLOC_PLANS", "GGML_ALLOC_PLANS_COMPACT", "GGML_ALLOC_PLANS_COMPACT_GROW" };
    std::string before[3];
    const auto set = [](const char * name, const char * value) {
#if defined(_WIN32)
        _putenv_s(name, value);
#else
        *value ? setenv(name, value, 1) : unsetenv(name);
#endif
    };
    for (int i = 0; i < 3; i++) {
        const char * v = getenv(names[i]);
        before[i] = v ? v : "";
    }

    // grow: the room a compact plan gets where it grew, n_short: the plans for short steps of 8, 16, .. 128 elements
    const struct { bool compact; const char * grow; int n_short; } cases[] = { { false, "8", 0 }, { true, "8", 2 }, { true, "2", 3 }, { true, "1", 5 } };
    for (const auto & [compact, grow, n_short] : cases) {
        set(names[0], "1");
        set(names[1], compact ? "64" : "0");
        set(names[2], grow);

        dummy_backend backend_0 = dummy_backend_init(SIZE_MAX);
        dummy_backend backend_1 = dummy_backend_init(SIZE_MAX);
        ggml_backend_t             backends[2] = { &backend_0.context->backend, &backend_1.context->backend };
        ggml_backend_buffer_type_t bufts[2]    = { &backend_0.buffer_type,      &backend_1.buffer_type      };
        ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, 256, false, false));

        int n_plans = 0;
        ggml_backend_sched_set_realloc_callback(sched.get(), [](ggml_backend_sched_t, ggml_cgraph *, bool, bool, void * data) { ++*(int *) data; }, &n_plans);
        const int base = compact ? 1 : 0;

        // the distance between the first and the last byte of the tensors of a graph of eight inputs
        const auto span = [&](int64_t size, bool reserve = false) -> size_t {
            auto [ctx, graph, ctx_ptr] = make_context();
            ggml_tensor * x[8];
            for (auto & t : x) {
                t = make_input_1d(ctx, size);
            }
            for (int n = 8; n > 1; n /= 2) {
                for (int i = 0; i < n/2; i++) {
                    x[i] = ggml_add(ctx, x[2*i], x[2*i + 1]);
                }
            }
            ggml_set_output(x[0]);
            ggml_build_forward_expand(graph, x[0]);
            ggml_backend_sched_reset(sched.get());
            if (reserve) {
                GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
                return 0;
            }
            GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
            const char * lo = nullptr;
            const char * hi = nullptr;
            const auto add = [&](const ggml_tensor * t) {
                const char * d = (const char *) t->data;
                GGML_ASSERT(d != nullptr);
                lo = lo == nullptr || d < lo ? d : lo;
                hi = hi == nullptr || d + ggml_nbytes(t) > hi ? d + ggml_nbytes(t) : hi;
            };
            for (int i = 0; i < graph->n_leafs; i++) {
                add(graph->leafs[i]);
            }
            for (int i = 0; i < graph->n_nodes; i++) {
                add(graph->nodes[i]);
            }
            return hi - lo;
        };

        const int64_t large = 1 << 16;
        span(large, /*reserve =*/ true);
        const size_t wide = span(large);
        GGML_ASSERT(n_plans == 0);

        const size_t small = span(8);
        GGML_ASSERT(n_plans == base);
        GGML_ASSERT(compact ? small < wide/1000 : small > wide/2);
        for (int i = 0; i < 3; i++) { // both plans are there
            GGML_ASSERT(span(large) == wide);
            GGML_ASSERT(span(8) == small);
        }
        GGML_ASSERT(n_plans == base);

        span(16); // a longer short step: one more plan, with room for the next ones if it may grow
        GGML_ASSERT(n_plans == 2*base);
        for (int i = 0; i < 2; i++) { // the second time all of them are there
            for (const int64_t size : { 8, 16, 32, 64, 128 }) {
                GGML_ASSERT(compact ? span(size) < wide/100 : span(size) > wide/2);
            }
            GGML_ASSERT(n_plans == n_short);
        }
        GGML_ASSERT(span(large) == wide);
        GGML_ASSERT(n_plans == n_short);

        // the large graph grows: its next plan starts from the wide one and does not replace the compact one
        GGML_ASSERT(span(2*large) > wide);
        GGML_ASSERT(n_plans == n_short + 1);
        GGML_ASSERT(compact ? span(8) < wide/100 : span(8) > wide/2);
        span(2*large);
        GGML_ASSERT(n_plans == n_short + 1);
    }

    for (int i = 0; i < 3; i++) {
        set(names[i], before[i].c_str());
    }
}

// a plan that was too small for the graph must not stay the base of the next plan once another kept plan fitted: the next reserve can be for another graph
static void test_kept_plans_base_is_dropped() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    dummy_backend other   = dummy_backend_init(SIZE_MAX);
    ggml_backend_buffer_type_t bufts[2] = { &backend.buffer_type, &other.buffer_type };
    ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
    ggml_gallocr_set_keep_plans(galloc.get(), true);

    // n_more: another graph with more nodes
    const auto step = [&](int64_t n, int64_t m, int n_more, bool reserve) {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * x = make_input_1d(ctx, n);
        ggml_tensor * y = make_input_1d(ctx, m);
        ggml_tensor * a = ggml_sqr(ctx, x);
        ggml_tensor * b = ggml_sqr(ctx, y);
        for (int i = 0; i < n_more; i++) {
            b = ggml_sqr(ctx, b);
        }
        ggml_tensor * out = ggml_add(ctx, ggml_mean(ctx, a), ggml_mean(ctx, b));
        ggml_set_output(out);
        ggml_build_forward_expand(graph, out);
        const std::vector<int> ids(graph->n_nodes + graph->n_leafs, 0);
        bool moved = false;
        const bool used = !reserve && ggml_gallocr_use_plan(galloc.get(), graph, ids.data(), ids.data(), &moved);
        if (!used) {
            GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, ids.data(), ids.data()));
        }
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
        check_all_allocated(graph);
        check_lifetimes(graph);
        return used;
    };

    step(64, 4, 0, true);
    step(4, 64, 0, true);               // a reserve does not look at the kept plans: two plans of one graph, neither has the room of the other
    GGML_ASSERT(step(64, 4, 0, false)); // looks at the plan of the last graph first, which is too small, then finds the other one
    step(4, 4, 30, true);               // must not be planned on top of the plan of the smaller graph (reads behind its end)
}

// graphs with the same sources that need another plan all the same
static void test_kept_plans_same_sources() {
    enum change { NONE, OP_NOT_IN_PLACE, VIEW, BROADCAST };
    for (change what : { NONE, OP_NOT_IN_PLACE, VIEW, BROADCAST }) {
        dummy_backend backend = dummy_backend_init(SIZE_MAX);
        dummy_backend other   = dummy_backend_init(SIZE_MAX);
        ggml_backend_buffer_type_t bufts[2] = { &backend.buffer_type, &other.buffer_type };
        ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
        ggml_gallocr_set_keep_plans(galloc.get(), true);

        const auto step = [&](change c, bool reserve) {
            auto [ctx, graph, ctx_ptr] = make_context();
            ggml_tensor * x = make_input_1d(ctx, 16);
            ggml_tensor * y = make_input_1d(ctx, c == BROADCAST ? 4 : 16);
            ggml_tensor * a = ggml_sqr(ctx, x);
            // SQR may take the place of its source, CUMSUM may not
            ggml_tensor * b = c == OP_NOT_IN_PLACE ? ggml_cumsum(ctx, a) : ggml_sqr(ctx, a);
            // a node of its own, or a view of b: b is needed until d is computed, not only until e is
            ggml_tensor * v = c == VIEW ? ggml_scale_inplace(ctx, b, 2.0f) : ggml_scale(ctx, b, 2.0f);
            ggml_tensor * e = ggml_sqr(ctx, b);
            ggml_tensor * d = ggml_add(ctx, v, e);
            // d is read again, so f takes the place of g, but only if g is as large as f
            ggml_tensor * g = ggml_sqr(ctx, y);
            ggml_tensor * f = ggml_add(ctx, d, g);
            ggml_tensor * out = ggml_add(ctx, f, d);
            ggml_set_output(out);
            ggml_build_forward_expand(graph, out);
            const std::vector<int> ids(graph->n_nodes + graph->n_leafs, 0);
            bool moved = false;
            const bool used = !reserve && ggml_gallocr_use_plan(galloc.get(), graph, ids.data(), ids.data(), &moved);
            if (!used) {
                GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, ids.data(), ids.data()));
            }
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
            check_all_allocated(graph);
            check_lifetimes(graph);
            return used;
        };

        step(NONE, true);
        GGML_ASSERT(step(what, false) == (what == NONE));
        GGML_ASSERT(step(NONE, false));
        GGML_ASSERT(step(what, false));
    }
}

// another allocator of the shared buffers gives them back and takes smaller ones. A kept plan that was used before must not be used again
// without a look at them, also when the plans are paused (prompts read in layer groups) or no longer kept
static void test_kept_plans_end_with_smaller_buffers() {
    for (int what : { 0, 1, 2 }) { // 0: the plans stay on, 1: paused, 2: no longer kept
        dummy_backend backend = dummy_backend_init(SIZE_MAX);
        dummy_backend other   = dummy_backend_init(SIZE_MAX);
        ggml_backend_buffer_type_t bufts[2] = { &backend.buffer_type, &other.buffer_type };
        ggml_gallocr_ptr a = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
        ggml_gallocr_ptr b = ggml_gallocr_ptr(ggml_gallocr_new_child(a.get()));
        ggml_gallocr_set_keep_plans(a.get(), true);

        const auto step = [&](ggml_gallocr_t galloc, int64_t n, int n_nodes) {
            auto [ctx, graph, ctx_ptr] = make_context();
            ggml_tensor * x = make_input_1d(ctx, n);
            ggml_tensor * y = x;
            for (int i = 0; i < n_nodes; i++) {
                y = ggml_add(ctx, ggml_sqr(ctx, y), x);
            }
            ggml_set_output(y);
            ggml_build_forward_expand(graph, y);
            const std::vector<int> ids(graph->n_nodes + graph->n_leafs, 0);
            bool moved = false;
            const bool used = ggml_gallocr_use_plan(galloc, graph, ids.data(), ids.data(), &moved);
            if (!used && (ggml_gallocr_keeps_plans(galloc) || !ggml_gallocr_alloc_graph(galloc, graph))) {
                GGML_ASSERT(ggml_gallocr_reserve_n(galloc, graph, ids.data(), ids.data()));
            }
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, graph));
            check_all_allocated(graph);
            for (int i = 0; i < graph->n_nodes; i++) {
                const ggml_tensor * t = graph->nodes[i];
                GGML_ASSERT((char *) t->data + ggml_nbytes(t) <= (char *) ggml_backend_buffer_get_base(t->buffer) + ggml_backend_buffer_get_size(t->buffer));
            }
            return used;
        };

        step(a.get(), 256, 4);
        step(a.get(), 16, 2);                   // the plan made last is the small one
        GGML_ASSERT(step(a.get(), 256, 4));     // the plan in use is the large one
        ggml_gallocr_release(b.get());
        step(b.get(), 16, 3);
        if (what == 1) {
            ggml_gallocr_pause_plans(a.get(), true);
        } else if (what == 2) {
            ggml_gallocr_set_keep_plans(a.get(), false);
        }
        GGML_ASSERT(!step(a.get(), 256, 4));
    }
}

// a look at the kept plans found one of the same graph with too little room, then another graph with as many nodes is reserved: it must be planned
// by itself, not with the room of that plan
static void test_kept_plans_left_over_base() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    dummy_backend other   = dummy_backend_init(SIZE_MAX);
    ggml_backend_buffer_type_t bufts[2] = { &backend.buffer_type, &other.buffer_type };
    ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
    ggml_gallocr_set_keep_plans(galloc.get(), true);

    // returns whether a kept plan fits
    const auto step = [&](int64_t n, int n_nodes, bool other_op, bool look, bool reserve) {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * x = make_input_1d(ctx, n);
        ggml_tensor * y = x;
        for (int i = 0; i < n_nodes; i++) {
            y = ggml_add(ctx, other_op ? ggml_sqrt(ctx, y) : ggml_sqr(ctx, y), x);
        }
        ggml_set_output(y);
        ggml_build_forward_expand(graph, y);
        const std::vector<int> ids(graph->n_nodes + graph->n_leafs, 0);
        bool moved = false;
        const bool fits = look && ggml_gallocr_use_plan(galloc.get(), graph, ids.data(), ids.data(), &moved);
        if (reserve) {
            GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, ids.data(), ids.data()));
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
            check_all_allocated(graph);
            check_lifetimes(graph);
        }
        return fits;
    };

    step(4096, 6, false, false, true);                 // large buffers
    step(64, 4, false, false, true);                   // the plan of a graph
    GGML_ASSERT(!step(128, 4, false, true, false));    // too small for it now: left over as the base of the next plan
    step(16, 4, true, false, true);                    // another graph
    GGML_ASSERT(!step(64, 4, true, true, false));      // got the room of 16, not of 64
}

// the plan of a graph must not be used for another one that has as many nodes and fits its sizes. As with text and picture ubatches: both
// have the embeddings of the tokens and those of the picture, the layers read one of them, and a copy of the token embeddings is always made.
// In the plan of a picture the token embeddings are free after that copy
static void test_plan_of_another_graph() {
    // 0: plans off, 1: kept plans, 2 and 3: both of them paused, as in prompts that are read in layer groups
    for (int mode : { 0, 1, 2, 3 }) {
        const bool keep = mode == 1;
        for (int n_bufs : { 1, 2 }) {
            dummy_backend backend = dummy_backend_init(SIZE_MAX);
            dummy_backend other   = dummy_backend_init(SIZE_MAX);
            ggml_backend_buffer_type_t bufts[2] = { &backend.buffer_type, &other.buffer_type };
            ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, n_bufs));
            ggml_gallocr_set_keep_plans(galloc.get(), mode == 1 || mode == 2);
            ggml_gallocr_pause_plans(galloc.get(), mode >= 2);

            int reserves = 0;
            const auto step = [&](int64_t n, bool picture, bool first = false) {
                auto [ctx, graph, ctx_ptr] = make_context();
                ggml_tensor * tokens = make_input_1d(ctx, n);
                ggml_tensor * embd   = make_input_1d(ctx, n);
                ggml_tensor * tok    = ggml_sqr(ctx, tokens);
                ggml_build_forward_expand(graph, tok);
                ggml_build_forward_expand(graph, embd);
                ggml_build_forward_expand(graph, ggml_dup(ctx, tok));
                ggml_tensor * inp = picture ? embd : tok;
                ggml_tensor * cur = inp;
                for (int i = 0; i < 4; i++) {
                    cur = ggml_mul(ctx, ggml_dup(ctx, cur), ggml_dup(ctx, cur));
                }
                ggml_tensor * out = ggml_add(ctx, cur, inp);
                ggml_set_output(out);
                ggml_build_forward_expand(graph, out);
                const std::vector<int> ids(graph->n_nodes + graph->n_leafs, 0);
                bool moved = false;
                const bool used = keep && ggml_gallocr_use_plan(galloc.get(), graph, ids.data(), ids.data(), &moved);
                if (n_bufs == 2 && !used && (keep || !ggml_gallocr_alloc_graph(galloc.get(), graph))) {
                    GGML_ASSERT(keep || reserves == 0 || first || ggml_gallocr_is_other_graph(galloc.get()));
                    GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, ids.data(), ids.data()));
                    reserves++;
                }
                GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
                check_all_allocated(graph);
                check_lifetimes(graph);
            };

            step(64, true);
            step(64, false); // stops in check_lifetimes when it gets the plan of the picture
            step(32, false); // the same graph with smaller tensors: no new plan
            step(32, true);  // fits the plan of the text: the embeddings of the picture stay, nobody reads them there
            GGML_ASSERT(n_bufs == 1 || reserves == 2);

            // the first text after a group that ended with a picture
            step(64, true);
            ggml_gallocr_pause_plans(galloc.get(), false);
            step(64, false, true);
        }
    }
}

// the plan writes a product over its second source. In the next graph that source is one number for all of them: written over, it would be gone after
// the first
static void test_plan_in_place_of_a_smaller_source() {
    for (int n_bufs : { 1, 2 }) {
        dummy_backend backend = dummy_backend_init(SIZE_MAX);
        dummy_backend other   = dummy_backend_init(SIZE_MAX);
        ggml_backend_buffer_type_t bufts[2] = { &backend.buffer_type, &other.buffer_type };
        ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, n_bufs));
        ggml_gallocr_set_keep_plans(galloc.get(), false);
        for (int64_t n : { 16, 1, 16 }) {
            auto [ctx, graph, ctx_ptr] = make_context();
            ggml_tensor * a   = make_input_1d(ctx, 16);
            ggml_tensor * b   = ggml_dup(ctx, make_input_1d(ctx, n));
            ggml_tensor * mul = ggml_mul(ctx, a, b);
            ggml_tensor * out = ggml_add(ctx, mul, a);
            ggml_set_output(out);
            ggml_build_forward_expand(graph, out);
            const std::vector<int> ids(graph->n_nodes + graph->n_leafs, 0);
            if (!ggml_gallocr_alloc_graph(galloc.get(), graph)) {
                GGML_ASSERT(n_bufs == 2 && ggml_gallocr_reserve_n(galloc.get(), graph, ids.data(), ids.data()));
                GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
            }
            check_all_allocated(graph);
            GGML_ASSERT((mul->data == b->data) == (n == 16));
            check_lifetimes(graph);
        }
    }
}

// the plan writes a product over its first source. In the next graph the second source is the first number of the first one
static void test_plan_in_place_of_a_source_read_twice() {
    for (int n_bufs : { 1, 2 }) {
        dummy_backend backend = dummy_backend_init(SIZE_MAX);
        dummy_backend other   = dummy_backend_init(SIZE_MAX);
        ggml_backend_buffer_type_t bufts[2] = { &backend.buffer_type, &other.buffer_type };
        ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, n_bufs));
        ggml_gallocr_set_keep_plans(galloc.get(), false);
        for (bool twice : { false, true }) {
            auto [ctx, graph, ctx_ptr] = make_context();
            ggml_tensor * in = make_input_1d(ctx, 16);
            ggml_tensor * a  = ggml_dup(ctx, in);
            ggml_build_forward_expand(graph, a);
            ggml_tensor * b  = ggml_view_1d(ctx, twice ? a : in, 1, 0);
            ggml_build_forward_expand(graph, b);
            ggml_tensor * mul = ggml_mul(ctx, a, b);
            ggml_tensor * out = ggml_add(ctx, mul, in);
            ggml_set_output(out);
            ggml_build_forward_expand(graph, out);
            if (!ggml_gallocr_alloc_graph(galloc.get(), graph)) {
                const std::vector<int> ids(graph->n_nodes + graph->n_leafs, 0);
                GGML_ASSERT(n_bufs == 2 && ggml_gallocr_reserve_n(galloc.get(), graph, ids.data(), ids.data()));
                GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
            }
            check_all_allocated(graph);
            GGML_ASSERT((mul->data == a->data) == !twice);
            check_lifetimes(graph);
        }
    }
}

// a larger input than the one that had its place in the plan. It is read where the plan had a large source, so its size must be compared at its own place
static void test_plan_larger_input() {
    for (int n_bufs : { 1, 2 }) {
        dummy_backend backend = dummy_backend_init(SIZE_MAX);
        dummy_backend other   = dummy_backend_init(SIZE_MAX);
        ggml_backend_buffer_type_t bufts[2] = { &backend.buffer_type, &other.buffer_type };
        ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, n_bufs));
        ggml_gallocr_set_keep_plans(galloc.get(), false);
        for (bool large : { false, true }) {
            auto [ctx, graph, ctx_ptr] = make_context();
            ggml_tensor * a = make_input_1d(ctx, 1024);
            ggml_tensor * b = make_input_1d(ctx, large ? 1024 : 16);
            ggml_tensor * m[4];
            for (int i = 0; i < 4; i++) {
                // small: a b a b, large: a m0 b m0
                m[i] = ggml_mean(ctx, i == 0 ? a : large ? (i == 2 ? b : m[0]) : i == 2 ? a : b);
                ggml_set_output(m[i]);
                ggml_build_forward_expand(graph, m[i]);
            }
            if (!ggml_gallocr_alloc_graph(galloc.get(), graph)) {
                const std::vector<int> ids(graph->n_nodes + graph->n_leafs, 0);
                GGML_ASSERT(n_bufs == 2 && ggml_gallocr_reserve_n(galloc.get(), graph, ids.data(), ids.data()));
                GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
            }
            check_all_allocated(graph);
            check_lifetimes(graph); // m[0] and m[1] must not lie in b
        }
    }
}

// nobody reads x in the second graph, so it is a result as the last node is. The plan was made for a graph that reads x once and writes z over it
static void test_plan_unread_result() {
    for (int n_bufs : { 1, 2 }) {
        dummy_backend backend = dummy_backend_init(SIZE_MAX);
        dummy_backend other   = dummy_backend_init(SIZE_MAX);
        ggml_backend_buffer_type_t bufts[2] = { &backend.buffer_type, &other.buffer_type };
        ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, n_bufs));
        ggml_gallocr_set_keep_plans(galloc.get(), false);
        for (bool read : { true, false }) {
            auto [ctx, graph, ctx_ptr] = make_context();
            ggml_tensor * in = make_input_1d(ctx, 16);
            ggml_tensor * x  = ggml_dup(ctx, in);
            ggml_build_forward_expand(graph, x);
            ggml_tensor * y  = ggml_dup(ctx, read ? x : in);
            ggml_tensor * z  = ggml_dup(ctx, y);
            ggml_tensor * out = ggml_add(ctx, z, in);
            ggml_build_forward_expand(graph, out);
            if (!ggml_gallocr_alloc_graph(galloc.get(), graph)) {
                const std::vector<int> ids(graph->n_nodes + graph->n_leafs, 0);
                GGML_ASSERT(n_bufs == 2 && ggml_gallocr_reserve_n(galloc.get(), graph, ids.data(), ids.data()));
                GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
            }
            check_all_allocated(graph);
            GGML_ASSERT(memory_overlap(x, z) == read);
            check_lifetimes(graph);
        }
    }
}

// random graphs with as many nodes and the same operations that read other tensors: the plan of one is used for the next only if nothing that it
// still reads is written over
static void test_plan_of_other_random_graphs() {
    int n_used = 0;
    int n_new  = 0;
    for (unsigned seed = 0; seed < 3000; ++seed) {
        dummy_backend backend = dummy_backend_init(SIZE_MAX);
        dummy_backend other   = dummy_backend_init(SIZE_MAX);
        ggml_backend_buffer_type_t bufts[2] = { &backend.buffer_type, &other.buffer_type };
        ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
        ggml_gallocr_set_keep_plans(galloc.get(), false);
        for (int round = 0; round < 6; ++round) {
            auto [ctx, graph, ctx_ptr] = make_context();
            std::mt19937 ops(seed);                      // the same operations in each round
            std::mt19937 rng(1000*seed + round + 1);     // the sources
            const auto rnd = [](std::mt19937 & r, size_t k) { return size_t(r() % k); };
            std::vector<ggml_tensor *> t;
            for (int i = 0; i < 3; ++i) {
                t.push_back(make_input_1d(ctx, 16));
                ggml_build_forward_expand(graph, t.back());
            }
            // mostly the source of the first round, so that some graphs read the same or nearly the same
            const auto pick = [&]() {
                const size_t k = rnd(ops, t.size());
                return rnd(rng, 12) == 0 ? t[rnd(rng, t.size())] : t[k];
            };
            for (int i = 0; i < 20; ++i) {
                ggml_tensor * a = pick();
                ggml_tensor * b = pick();
                ggml_tensor * x = nullptr;
                switch (rnd(ops, 5)) {
                    case 0:  x = ggml_scale(ctx, a, 2.0f); break;
                    case 1:  x = ggml_mul(ctx, a, b); break;
                    case 2:  x = ggml_view_1d(ctx, a, 16, 0); break;
                    case 3:  x = ggml_dup(ctx, a); break;
                    default: x = ggml_add(ctx, a, b); break;
                }
                if (rnd(ops, 10) == 0) {
                    ggml_set_output(x);
                }
                ggml_build_forward_order(graph, x);
                t.push_back(x);
            }
            if (!ggml_gallocr_alloc_graph(galloc.get(), graph)) {
                const std::vector<int> ids(graph->n_nodes + graph->n_leafs, 0);
                GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), graph, ids.data(), ids.data()));
                GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
                n_new += round > 0;
            } else {
                n_used++;
            }
            check_all_allocated(graph);
            check_lifetimes(graph);
        }
    }
    printf("%s: the plan of another graph used %d times, a new plan %d times\n", __func__, n_used, n_new);
    GGML_ASSERT(n_used > 1000 && n_new > 1000);
}

int main() {
    run("test_max_size_too_many_tensors", test_max_size_too_many_tensors);
    run("test_max_size_tensor_too_large", test_max_size_tensor_too_large);
    run("test_tensor_larger_than_max_size", test_tensor_larger_than_max_size);
    run("test_not_enough_chunks", test_not_enough_chunks);
    run("test_fill_leftover_space", test_fill_leftover_space);
    run("test_view_inplace", test_view_inplace);
    GGML_ASSERT(!ggml_op_can_inplace(GGML_OP_GLU) || getenv("GGML_ALLOC_GLU_INPLACE"));
    run("test_glu_inplace(off)", []() { test_glu_inplace(false); });
    run("test_glu_inplace(on)", []() { test_glu_inplace(true); });
    run("test_reuse_and_free", test_reuse_and_free);
    run("test_merge_free_block(32)", []() { test_merge_free_block(32); });
    run("test_merge_free_block(SIZE_MAX)", []() { test_merge_free_block(SIZE_MAX); });
    run("test_free_zero_size", test_free_zero_size);
    run("test_prefer_already_allocated_memory", test_prefer_already_allocated_memory);
    run("test_multiple_buffer_types", test_multiple_buffer_types);
    run("test_buffer_size_zero", test_buffer_size_zero);
    run("test_reallocation", test_reallocation);
    run("test_failed_reserve", test_failed_reserve);
    run("test_kept_plans", test_kept_plans);
    run("test_sched_keeps_plans", test_sched_keeps_plans);
    run("test_sched_compact_plans", test_sched_compact_plans);
    run("test_kept_plans_base_is_dropped", test_kept_plans_base_is_dropped);
    run("test_kept_plans_same_sources", test_kept_plans_same_sources);
    run("test_sched_keeps_plans_with_copies on",  [] { test_sched_keeps_plans_with_copies(true); });
    run("test_sched_keeps_plans_with_copies off", [] { test_sched_keeps_plans_with_copies(false); });
    run("test_plan_of_another_graph", test_plan_of_another_graph);
    run("test_plan_in_place_of_a_smaller_source", test_plan_in_place_of_a_smaller_source);
    run("test_plan_in_place_of_a_source_read_twice", test_plan_in_place_of_a_source_read_twice);
    run("test_plan_larger_input", test_plan_larger_input);
    run("test_plan_unread_result", test_plan_unread_result);
    run("test_plan_of_other_random_graphs", test_plan_of_other_random_graphs);
    run("test_kept_plans_end_with_smaller_buffers", test_kept_plans_end_with_smaller_buffers);
    run("test_kept_plans_left_over_base", test_kept_plans_left_over_base);
    run("test_kept_plans_grow_again", test_kept_plans_grow_again);
    run("test_kept_plans_refuse", test_kept_plans_refuse);
    run("test_prefetch_headroom", test_prefetch_headroom);
    run("test_prefetch_headroom_per_device", test_prefetch_headroom_per_device);
    run("test_graph_optimize_alloc_dep", test_graph_optimize_alloc_dep);
    run("test_graph_optimize_no_view_parent_reuse", test_graph_optimize_no_view_parent_reuse);
    run("test_graph_optimize_scratch", test_graph_optimize_scratch);
    run("test_sched_grow_graph_size", test_sched_grow_graph_size);
    run("test_sched_share_buffers", test_sched_share_buffers);
    run("test_sched_share_buffers_reset", test_sched_share_buffers_reset);
    run("test_sched_share_buffers_grow_fail", test_sched_share_buffers_grow_fail);
    run("test_sched_share_buffers_release", test_sched_share_buffers_release);
    run("test_sched_share_buffers_stale_plan", test_sched_share_buffers_stale_plan);
    run("test_buft_alloc_buffer_n_single_buffer", test_buft_alloc_buffer_n_single_buffer);
    run("test_buft_alloc_buffer_n_multi_buffer", test_buft_alloc_buffer_n_multi_buffer);
    run("test_buft_alloc_buffer_n_zero_size", test_buft_alloc_buffer_n_zero_size);
    run("test_buft_alloc_buffer_n_already_allocated", test_buft_alloc_buffer_n_already_allocated);
    run("test_buft_alloc_buffer_n_views", test_buft_alloc_buffer_n_views);
    run("test_alloc_ctx_tensors_from_buft_size_matches", test_alloc_ctx_tensors_from_buft_size_matches);
    run("test_buft_alloc_buffer_n_custom_override", test_buft_alloc_buffer_n_custom_override);
    run("test_buft_get_alloc_size_n_single_buffer", test_buft_get_alloc_size_n_single_buffer);
    run("test_buft_get_alloc_size_n_multi_buffer", test_buft_get_alloc_size_n_multi_buffer);
    run("test_buft_get_alloc_size_n_single_tensor_exceeds_max", test_buft_get_alloc_size_n_single_tensor_exceeds_max);
    run("test_buft_get_alloc_size_n_zero_size", test_buft_get_alloc_size_n_zero_size);
    run("test_buft_get_alloc_size_n_already_allocated", test_buft_get_alloc_size_n_already_allocated);
    run("test_buft_get_alloc_size_n_views", test_buft_get_alloc_size_n_views);
    run("test_buft_get_alloc_size_n_n_tensors_zero", test_buft_get_alloc_size_n_n_tensors_zero);
    run("test_buft_get_alloc_size_n_alignment", test_buft_get_alloc_size_n_alignment);
    run("test_buft_get_alloc_size_n_custom_override", test_buft_get_alloc_size_n_custom_override);
    run("test_buft_get_alloc_size_n_custom_override_ctx_size", test_buft_get_alloc_size_n_custom_override_ctx_size);
    run("test_buft_get_alloc_size_n_does_not_allocate", test_buft_get_alloc_size_n_does_not_allocate);
    run("test_view_init_after_max_size_split", test_view_init_after_max_size_split);
    run("test_alloc_released", test_alloc_released);
    return 0;
}
