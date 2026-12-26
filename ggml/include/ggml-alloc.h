#pragma once

#include "ggml.h"

#ifdef  __cplusplus
extern "C" {
#endif

typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t;
typedef struct      ggml_backend_buffer * ggml_backend_buffer_t;
typedef struct             ggml_backend * ggml_backend_t;

// Tensor allocator
struct ggml_tallocr {
    ggml_backend_buffer_t buffer;
    void * base;
    size_t alignment;
    size_t offset;
};

GGML_API struct ggml_tallocr ggml_tallocr_new(ggml_backend_buffer_t buffer);
GGML_API enum ggml_status    ggml_tallocr_alloc(struct ggml_tallocr * talloc, struct ggml_tensor * tensor);

// Graph allocator
/*
  Example usage:
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());

    // optional: create a worst-case graph and reserve the buffers to avoid reallocations
    ggml_gallocr_reserve(galloc, build_graph(max_batch));

    // allocate the graph
    struct ggml_cgraph * graph = build_graph(batch);
    ggml_gallocr_alloc_graph(galloc, graph);

    printf("compute buffer size: %zu bytes\n", ggml_gallocr_get_buffer_size(galloc, 0));

    // evaluate the graph
    ggml_backend_graph_compute(backend, graph);
*/

// special tensor flags for use with the graph allocator:
//   ggml_set_input(): all input tensors are allocated at the beginning of the graph in non-overlapping addresses
//   ggml_set_output(): output tensors are never freed and never overwritten

typedef struct ggml_gallocr * ggml_gallocr_t;

GGML_API ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft);
GGML_API ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs);
GGML_API void           ggml_gallocr_free(ggml_gallocr_t galloc);

// computing a node in place over a view parent (a view at offset 0 of a tensor with no other users) is on by default; a backend
// whose fused kernels read and write such aliased tensors at once can turn it off for its buffer (GGML_ALLOC_VIEW_REUSE=1 forces it on, =0 off, for every buffer)
GGML_API void           ggml_gallocr_set_view_parent_reuse(ggml_gallocr_t galloc, int buffer_id, bool enable);

// pre-allocate buffers from a measure graph - does not allocate or modify the graph
// call with a worst-case graph to avoid buffer reallocations
// not strictly required for single buffer usage: ggml_gallocr_alloc_graph will reallocate the buffers automatically if needed
// returns false if the buffer allocation failed
// ggml_gallocr_resrve_n_size writes the buffer sizes per galloc buffer that would be allocated by ggml_gallocr_reserve_n to sizes
GGML_API bool ggml_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph * graph);
// buffer sizes the graph needs, without touching the buffers (the next alloc plans again)
GGML_API void ggml_gallocr_measure_n(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids,
    size_t * sizes);
GGML_API void ggml_gallocr_reserve_n_size(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids,
    size_t * sizes);
GGML_API bool ggml_gallocr_reserve_n(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids);

// automatic reallocation if the topology changes when using a single buffer
// returns false if using multiple buffers and a re-allocation is needed (call ggml_gallocr_reserve_n first to set the node buffers)
GGML_API bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph);

// GGML_ALLOC_PLANS=1 (default off): the plans of the last graphs are kept. A step of a few tokens has another graph than a prompt step, or
// needs more room for one tensor: with a single plan each such change plans the graph again (with a synchronization of the backends), and
// after it each prompt step that sees more K/V cells once more. A kept plan is used again when the graph has the same operations on the
// same tensors and fits; otherwise the new plan has the room of both. The buffers never grow for a kept plan.
// use_plan: true if ggml_gallocr_alloc_graph can follow directly; moved: the tensors of the last graph had other addresses
GGML_API bool ggml_gallocr_use_plan(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids,
    bool * moved);
GGML_API bool ggml_gallocr_has_plan(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids);
GGML_API bool ggml_gallocr_keeps_plans(ggml_gallocr_t galloc);
GGML_API void ggml_gallocr_set_keep_plans(ggml_gallocr_t galloc, bool keep);
// while paused, plans are neither compared nor kept: each graph is planned as without the switch. The kept plans stay
GGML_API void ggml_gallocr_pause_plans(ggml_gallocr_t galloc, bool pause);
// the last ggml_gallocr_use_plan found only a plan for a far larger ubatch: the next one is planned for the graph alone
GGML_API bool ggml_gallocr_wants_compact(ggml_gallocr_t galloc);

// Without GGML_ALLOC_PLANS=1: the plan made last (of a reserve) stays next to that of the last other graph, else each prompt step after a step
// of another shape is planned again, and all devices wait for it (GGML_ALLOC_KEEP_RESERVED=0: off)
GGML_API void ggml_gallocr_keep_reserved_plan(ggml_gallocr_t galloc);
// true if the graph fits the plan that was not in use: the tensors of the last graph had other addresses
GGML_API bool ggml_gallocr_use_spare_plan(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids);

GGML_API size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id);
// changes whenever a buffer of the allocator is replaced: tensors allocated earlier keep their addresses while it is unchanged
GGML_API uint64_t ggml_gallocr_get_generation(ggml_gallocr_t galloc);
// free the device buffers (the generation changes); the next ggml_gallocr_alloc_graph / reserve allocates them again at the size it needs.
// CPU and pinned host buffers are kept for the next reserve (GGML_GALLOCR_RELEASE_HOST=1 frees them too)
GGML_API void ggml_gallocr_release(ggml_gallocr_t galloc);
// after ggml_gallocr_release: allocate buffer_id again as one chunk of size bytes (e.g. the size of the first reserve), so that
// the next graphs that fit in it are planned without reallocating; false if the buffer is in use, chunked, or the allocation failed
GGML_API bool ggml_gallocr_alloc_released(ggml_gallocr_t galloc, int buffer_id, size_t size);

// create an allocator that allocates its graphs in the buffers of parent, the buffers grow to fit the graphs of the parent and of all its children
// and are freed with the last of these allocators
// graphs of allocators that share buffers must not be computed at the same time, the caller orders them
GGML_API ggml_gallocr_t ggml_gallocr_new_child(ggml_gallocr_t parent);

// false if not allocated yet, or if an allocator that uses the same buffers reallocated them (or reset them, when the reset frees tensor state) since
GGML_API bool ggml_gallocr_can_reuse(ggml_gallocr_t galloc);

// Utils
// Create a buffer and allocate all the tensors in a ggml_context

// returns the size of the buffer that would be allocated by ggml_backend_alloc_ctx_tensors_from_buft. returns 0 on failure
GGML_API size_t                       ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft);
// returns NULL on failure or if all tensors in ctx are already allocated or zero-sized
GGML_API struct ggml_backend_buffer * ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft);
GGML_API struct ggml_backend_buffer * ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend);

#ifdef  __cplusplus
}
#endif
