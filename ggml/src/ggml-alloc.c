#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-threading.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MAX_FREE_BLOCKS 256

//#define GGML_ALLOCATOR_DEBUG

//#define AT_PRINTF(...) GGML_LOG_DEBUG(__VA_ARGS__)
#define AT_PRINTF(...)

// A GLU that takes over the memory of its gate moves the blocks around it, and the whole plan can get larger: with Qwen4 and
// experts in RAM one compute buffer of an RTX 4090 grew by 144 MiB. GGML_ALLOC_GLU_INPLACE=1 computes it in place.
static bool ggml_glu_can_inplace(void) {
    const char * env = getenv("GGML_ALLOC_GLU_INPLACE");
    return env != NULL && atoi(env) != 0;
}

// ops that return true for this function must not use restrict pointers for their backend implementations
bool ggml_op_can_inplace(enum ggml_op op) {
    switch (op) {
        case GGML_OP_GLU:
            return ggml_glu_can_inplace();

        case GGML_OP_FILL:
        case GGML_OP_SCALE:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_CLAMP:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SOFT_MAX_BACK:
            return true;

        default:
            return false;
    }
}

static size_t aligned_offset(const void * buffer, size_t offset, size_t alignment) {
    assert(alignment && !(alignment & (alignment - 1))); // power of 2
    size_t align = (alignment - (((uintptr_t)buffer + offset) % alignment)) % alignment;
    return offset + align;
}

// tallocr

struct ggml_tallocr ggml_tallocr_new(ggml_backend_buffer_t buffer) {
    void * base = ggml_backend_buffer_get_base(buffer);
    size_t align = ggml_backend_buffer_get_alignment(buffer);

    assert(align && !(align & (align - 1))); // power of 2

    struct ggml_tallocr talloc = (struct ggml_tallocr) {
        /*.buffer    = */ buffer,
        /*.base      = */ base,
        /*.alignment = */ align,
        /*.offset    = */ aligned_offset(base, 0, align),
    };
    return talloc;
}

enum ggml_status ggml_tallocr_alloc(struct ggml_tallocr * talloc, struct ggml_tensor * tensor) {
    size_t size = ggml_backend_buffer_get_alloc_size(talloc->buffer, tensor);
    size = GGML_PAD(size, talloc->alignment);

    if (talloc->offset + size > ggml_backend_buffer_get_size(talloc->buffer)) {
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %s (needed %zu, available %zu)\n",
                __func__, tensor->name, size, ggml_backend_buffer_get_size(talloc->buffer) - talloc->offset);
        GGML_ABORT("not enough space in the buffer");
    }

    void * addr = (char *)ggml_backend_buffer_get_base(talloc->buffer) + talloc->offset;
    talloc->offset += size;

    assert(((uintptr_t)addr % talloc->alignment) == 0);

    return ggml_backend_tensor_alloc(talloc->buffer, tensor, addr);
}

// dynamic tensor allocator

#define GGML_VBUFFER_MAX_CHUNKS 16

// relative memory address within an allocation that can be split into multiple buffers (chunks)
struct buffer_address {
    int chunk;     // index of a backend buffer
    size_t offset; // local memory offset within the buffer
};

static const struct buffer_address GGML_BUFFER_ADDRESS_INVALID = { -1, SIZE_MAX };

static bool ggml_buffer_address_less(struct buffer_address a, struct buffer_address b) {
    return a.chunk != b.chunk ? a.chunk < b.chunk : a.offset < b.offset;
}

struct free_block {
    size_t offset;
    size_t size;
};

struct tallocr_chunk {
    struct free_block free_blocks[MAX_FREE_BLOCKS];
    int n_free_blocks;
    size_t max_size;
};

struct ggml_dyn_tallocr {
    size_t alignment;
    size_t max_chunk_size;
    struct tallocr_chunk * chunks[GGML_VBUFFER_MAX_CHUNKS];
    int n_chunks;

#ifdef GGML_ALLOCATOR_DEBUG
    struct {
        const struct ggml_tensor * tensor;
        struct buffer_address addr;
    } allocated_tensors[1024];
#endif
};

static void ggml_dyn_tallocr_insert_block(struct tallocr_chunk * chunk, size_t offset, size_t size) {
    GGML_ASSERT(chunk->n_free_blocks < MAX_FREE_BLOCKS && "out of free blocks");
    // insert the new block in the correct position to keep the array sorted by address (to make merging blocks faster)
    int insert_pos = 0;
    while (insert_pos < chunk->n_free_blocks && chunk->free_blocks[insert_pos].offset < offset) {
        insert_pos++;
    }
    // shift all blocks from insert_pos onward to make room for the new block
    for (int i = chunk->n_free_blocks; i > insert_pos; i--) {
        chunk->free_blocks[i] = chunk->free_blocks[i-1];
    }
    // insert the new block
    chunk->free_blocks[insert_pos].offset = offset;
    chunk->free_blocks[insert_pos].size = size;
    chunk->n_free_blocks++;
}

static void ggml_dyn_tallocr_remove_block(struct tallocr_chunk * chunk, int idx) {
    // shift all elements after idx by 1 to the left, overwriting the element at idx
    for (int i = idx; i < chunk->n_free_blocks - 1; i++) {
        chunk->free_blocks[i] = chunk->free_blocks[i+1];
    }
    chunk->n_free_blocks--;
}

static int ggml_dyn_tallocr_new_chunk(struct ggml_dyn_tallocr * alloc, size_t min_size) {
    if (alloc->n_chunks >= GGML_VBUFFER_MAX_CHUNKS) {
        return -1;
    }
    struct tallocr_chunk * chunk = calloc(1, sizeof(struct tallocr_chunk));
    chunk->n_free_blocks = 1;
    chunk->free_blocks[0].offset = 0;
    // available space in a chunk is limited to max_chunk_size, but can be higher if:
    // 1. a single tensor exceeds the maximum, and cannot fit any other way
    // 2. we are running out of chunks
    // backends will either manage to allocate the larger size, or report an error.
    chunk->free_blocks[0].size = MAX(min_size, alloc->max_chunk_size);
    if (alloc->n_chunks == GGML_VBUFFER_MAX_CHUNKS - 1) {
        chunk->free_blocks[0].size = SIZE_MAX/2;
    }
    alloc->chunks[alloc->n_chunks] = chunk;
    alloc->n_chunks++;
    return alloc->n_chunks - 1;
}

#ifdef GGML_ALLOCATOR_DEBUG
static void add_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].tensor == NULL) {
            alloc->allocated_tensors[i].tensor = tensor;
            alloc->allocated_tensors[i].addr = addr;
            return;
        }
    }
    GGML_ABORT("out of allocated_tensors");
}
static void remove_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].addr.chunk == addr.chunk && alloc->allocated_tensors[i].addr.offset == addr.offset) {
            alloc->allocated_tensors[i].tensor = NULL;
            return;
        }
    }
    GGML_ABORT("tried to free tensor %s not found\n", tensor->name);
}
#endif

static struct buffer_address ggml_dyn_tallocr_alloc(struct ggml_dyn_tallocr * alloc, size_t size, const struct ggml_tensor * tensor) {
    size = aligned_offset(NULL, size, alloc->alignment);

    AT_PRINTF("%s: allocating %s (%zu bytes) - ", __func__, tensor->name, size);

    int best_fit_chunk = -1;
    int best_fit_block = -1;
    size_t max_avail = 0;

    // find the best fitting free block besides the last block, within any chunk
    for (int c = 0; c < alloc->n_chunks; ++c) {
        struct tallocr_chunk * chunk = alloc->chunks[c];
        size_t best_fit_size = SIZE_MAX;
        for (int i = 0; i < chunk->n_free_blocks - 1; i++) {
            struct free_block * block = &chunk->free_blocks[i];
            max_avail = MAX(max_avail, block->size);
            if (block->size >= size && block->size <= best_fit_size) {
                best_fit_chunk = c;
                best_fit_block = i;
                best_fit_size = block->size;
            }
        }
    }

    if (best_fit_block == -1) {
        // no suitable block found, try the last block (this may grow a chunks size)
        int64_t best_reuse = INT64_MIN;
        for (int c = 0; c < alloc->n_chunks; ++c) {
            struct tallocr_chunk * chunk = alloc->chunks[c];
            if (chunk->n_free_blocks > 0) {
                struct free_block * block = &chunk->free_blocks[chunk->n_free_blocks - 1];
                max_avail = MAX(max_avail, block->size);
                int64_t reuse_factor = chunk->max_size - block->offset - size;
                // reuse_factor < 0 : amount of extra memory that needs to be allocated
                // reuse_factor = 0 : allocated free space exactly matches tensor size
                // reuse_factor > 0 : superfluous memory that will remain unused
                bool better_reuse = best_reuse < 0 && reuse_factor > best_reuse;
                bool better_fit = reuse_factor >= 0 && reuse_factor < best_reuse;
                if (block->size >= size && (better_reuse || better_fit)) {
                    best_fit_chunk = c;
                    best_fit_block = chunk->n_free_blocks - 1;
                    best_reuse = reuse_factor;
                }
            }
        }
    }

    if (best_fit_block == -1) {
        // none of the existing chunks have enough space left
        best_fit_chunk = ggml_dyn_tallocr_new_chunk(alloc, size);
        best_fit_block = 0;
    }
    if (best_fit_chunk == -1) {
        // since the last chunk always has virtually endless memory, this should never happen
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %zu bytes, largest block available %zu bytes\n",
            __func__, size, max_avail);
        GGML_ABORT("graph allocation: failed to reserve memory");
    }

    struct tallocr_chunk * chunk = alloc->chunks[best_fit_chunk];
    struct free_block    * block = &chunk->free_blocks[best_fit_block];
    struct buffer_address  addr  = {.chunk = best_fit_chunk, .offset = block->offset };
    block->offset += size;
    block->size -= size;
    if (block->size == 0) {
        // remove block if empty
        ggml_dyn_tallocr_remove_block(chunk, best_fit_block);
    }

    AT_PRINTF("block %d, offset %zu, chunk %d\n", best_fit_block, addr.offset, addr.chunk);

#ifdef GGML_ALLOCATOR_DEBUG
    add_allocated_tensor(alloc, addr, tensor);
    size_t cur_max = addr.offset + size;
    if (cur_max > chunk->max_size) {
        // sort allocated_tensors by chunk/offset
        for (int i = 0; i < 1024; i++) {
            for (int j = i + 1; j < 1024; j++) {
                if (ggml_buffer_address_less(alloc->allocated_tensors[j].addr, alloc->allocated_tensors[i].addr)) {
                    const struct ggml_tensor * tmp_tensor = alloc->allocated_tensors[i].tensor;
                    struct buffer_address tmp_addr = alloc->allocated_tensors[i].addr;
                    alloc->allocated_tensors[i].tensor = alloc->allocated_tensors[j].tensor;
                    alloc->allocated_tensors[i].addr = alloc->allocated_tensors[j].addr;
                    alloc->allocated_tensors[j].tensor = tmp_tensor;
                    alloc->allocated_tensors[j].addr = tmp_addr;
                }
            }
        }
        GGML_LOG_DEBUG("max_size[%d] = %.2f MB: tensors: ", addr.chunk, cur_max / 1024.0 / 1024.0);
        for (int i = 0; i < 1024; i++) {
            if (alloc->allocated_tensors[i].tensor) {
                GGML_LOG_DEBUG("%s [%d: %zx-%zx] (%.2f MB) ", alloc->allocated_tensors[i].tensor->name,
                    alloc->allocated_tensors[i].addr.chunk,
                    alloc->allocated_tensors[i].addr.offset,
                    alloc->allocated_tensors[i].addr.offset + ggml_nbytes(alloc->allocated_tensors[i].tensor),
                    ggml_nbytes(alloc->allocated_tensors[i].tensor) / 1024.0 / 1024.0);
            }
        }
        GGML_LOG_DEBUG("\n");
    }
#endif

    chunk->max_size = MAX(chunk->max_size, addr.offset + size);

    return addr;

    GGML_UNUSED(tensor);
}

// this is a very naive implementation, but for our case the number of free blocks should be very small
static void ggml_dyn_tallocr_free_bytes(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, size_t size) {
    size = aligned_offset(NULL, size, alloc->alignment);

    // a zero-size alloc takes no space; an empty block inserted inside a free block would stop it from merging with its neighbours
    if (size == 0) {
        return;
    }

    struct tallocr_chunk * chunk = alloc->chunks[addr.chunk];

    // see if we can merge with an existing block
    for (int i = 0; i < chunk->n_free_blocks; i++) {
        struct free_block * block = &chunk->free_blocks[i];
        // check if ptr is at the end of the block
        if (block->offset + block->size == addr.offset) {
            block->size += size;
            // check if we can merge with the next block
            if (i < chunk->n_free_blocks - 1) {
                struct free_block * next = &chunk->free_blocks[i+1];
                if (block->offset + block->size == next->offset) {
                    block->size += next->size;
                    ggml_dyn_tallocr_remove_block(chunk, i+1);
                }
            }
            return;
        }
        // check if ptr is at the beginning of the block
        if (addr.offset + size == block->offset) {
            block->offset = addr.offset;
            block->size += size;
            // check if we can merge with the previous block
            if (i > 0) {
                struct free_block * prev = &chunk->free_blocks[i-1];
                if (prev->offset + prev->size == block->offset) {
                    prev->size += block->size;
                    ggml_dyn_tallocr_remove_block(chunk, i);
                }
            }
            return;
        }
    }
    // otherwise, add a new block
    ggml_dyn_tallocr_insert_block(chunk, addr.offset, size);
}

static void ggml_dyn_tallocr_reset(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; i++) {
        free(alloc->chunks[i]);
        alloc->chunks[i] = NULL;
    }
    alloc->n_chunks = 0;

#ifdef GGML_ALLOCATOR_DEBUG
    for (int i = 0; i < 1024; i++) {
        alloc->allocated_tensors[i].tensor = NULL;
    }
#endif
}

static struct ggml_dyn_tallocr * ggml_dyn_tallocr_new(size_t alignment, size_t max_buffer_size) {
    struct ggml_dyn_tallocr * alloc = (struct ggml_dyn_tallocr *)malloc(sizeof(struct ggml_dyn_tallocr));

    *alloc = (struct ggml_dyn_tallocr) {
        /*.alignment      = */ alignment,
        /*.max_chunk_size = */ MIN(max_buffer_size, SIZE_MAX/2), // clamp to avoid overflows
        /*.chunks         = */ {NULL},
        /*.n_chunks       = */ 0,
#ifdef GGML_ALLOCATOR_DEBUG
        /*.allocated_tensors = */ {{0}},
#endif
    };

    ggml_dyn_tallocr_reset(alloc);

    return alloc;
}

static void ggml_dyn_tallocr_free(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < alloc->n_chunks; ++i) {
        free(alloc->chunks[i]);
    }
    free(alloc);
}

static size_t ggml_dyn_tallocr_max_size(struct ggml_dyn_tallocr * alloc, int chunk) {
    return chunk < alloc->n_chunks ? alloc->chunks[chunk]->max_size : 0;
}


// virtual buffer with contiguous memory range, split into multiple backend buffers (chunks)

struct vbuffer {
    ggml_backend_buffer_t chunks[GGML_VBUFFER_MAX_CHUNKS];
};

static void ggml_vbuffer_free(struct vbuffer * buf) {
    if (buf == NULL) {
        return;
    }
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; ++i) {
        ggml_backend_buffer_free(buf->chunks[i]);
    }
    free(buf);
}

static size_t ggml_vbuffer_chunk_size(struct vbuffer * buf, int chunk) {
    return buf->chunks[chunk] ? ggml_backend_buffer_get_size(buf->chunks[chunk]) : 0;
}

static size_t ggml_vbuffer_size(struct vbuffer * buf) {
    size_t size = 0;
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        size += ggml_backend_buffer_get_size(buf->chunks[i]);
    }
    return size;
}

// with min_sizes, every chunk n is at least min_sizes[n] bytes
static struct vbuffer * ggml_vbuffer_alloc(ggml_backend_buffer_type_t buft, const struct ggml_dyn_tallocr * talloc, const size_t * min_sizes, enum ggml_backend_buffer_usage usage) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }

    for (int n = 0; n < GGML_VBUFFER_MAX_CHUNKS; n++) {
        size_t chunk_size = n < talloc->n_chunks ? talloc->chunks[n]->max_size : 0;
        if (min_sizes != NULL && min_sizes[n] > chunk_size) {
            chunk_size = min_sizes[n];
        }
        if (n >= talloc->n_chunks && chunk_size == 0) {
            break;
        }
        buf->chunks[n] = ggml_backend_buft_alloc_buffer(buft, chunk_size);
        if (buf->chunks[n] == NULL) {
            ggml_vbuffer_free(buf);
            return NULL;
        }
        ggml_backend_buffer_set_usage(buf->chunks[n], usage);
    }
    return buf;
}

static void ggml_vbuffer_tensor_alloc(struct vbuffer * buf, struct ggml_tensor * tensor, struct buffer_address buf_addr) {
    void * base = ggml_backend_buffer_get_base(buf->chunks[buf_addr.chunk]);
    void * addr = (char *)base + buf_addr.offset;
    ggml_backend_tensor_alloc(buf->chunks[buf_addr.chunk], tensor, addr);
}

static void ggml_vbuffer_reset(struct vbuffer * buf) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        ggml_backend_buffer_reset(buf->chunks[i]);
    }
}

// true if a reset frees state of the tensors in the buffer (e.g. tensor extras)
static bool ggml_vbuffer_has_reset(struct vbuffer * buf) {
    return buf->chunks[0] != NULL && buf->chunks[0]->iface.reset != NULL;
}


/////////////////////////////////////

// graph allocator

struct hash_node {
    int n_children;
    int n_views;
    int buffer_id;
    struct buffer_address addr;
    bool allocated;
    int    ref;      // where the tensor is in the graph, see plan_ref_get
    int    in_place; // j + 1: the node took the place of source j
    size_t size_min; // room it gets at least: what a kept plan of the same graph gave it
};

struct tensor_alloc {
    int buffer_id;
    struct buffer_address addr;
    size_t size_max; // 0 = pre-allocated, unused, or view
};

struct leaf_alloc {
    struct tensor_alloc leaf;
};

struct node_alloc {
    struct tensor_alloc dst;
    struct tensor_alloc src[GGML_MAX_SRC];
};

// GGML_ALLOC_PLANS=1 (default off): keep the plans of the last graphs, see ggml_gallocr_use_plan
#define GGML_GALLOCR_MAX_PLANS 16

// a tensor of a kept plan. Tensors are named by their place in the graph (ref): node i = i + 1, leaf i = -(i + 1), 0 = none,
// PLAN_REF_EXTERNAL = allocated elsewhere and not part of the graph
#define PLAN_REF_EXTERNAL INT_MIN

struct plan_tensor {
    struct buffer_address addr;
    size_t   size;      // the room it has
    int      buffer_id; // -1: not allocated by the plan
    int      want_id;   // the buffer the caller asked for
    int      view;      // ref of view_src
    uint16_t op;
    uint16_t flags;     // GGML_TENSOR_FLAG_INPUT / OUTPUT
    uint16_t in_place;  // j + 1: the node took the place of source j
};

struct gallocr_plan {
    uint64_t uid;
    uint64_t used; // time of the last use
    int n_nodes;
    int n_leafs;
    struct plan_tensor * nodes;
    struct plan_tensor * leafs;
    int (* srcs)[GGML_MAX_SRC]; // refs, [n_nodes]
    size_t * chunk_sizes;       // [n_buffers][GGML_VBUFFER_MAX_CHUNKS]
    int * hold;                 // plan_one, [n_nodes + n_leafs]: the last node that can read the tensor, INT_MAX if it stays
    int * root;                 // plan_one, [n_nodes + n_leafs]: the tensor itself or the one it is a view of, -1 if that is allocated elsewhere
    char * moved;               // plan_one, [n_nodes + n_leafs]: a view of another tensor than in the plan, see ggml_gallocr_plan_holds
    bool reserved;              // plan_one, plan_spare: made by ggml_backend_sched_reserve for the largest graph
    int  grow;                  // the first entry of plan_grow that can still fit the buffers
    size_t room;                // the sum of the room of its tensors
};

// a graph gets a plan of its own size instead of a kept one that is too wide for it, at most this many times per allocator
#define PLAN_COMPACT_MAX 64
// more than the room that plan_grow gives, or a plan that grew would be too wide for its own graph
#define PLAN_WIDE_MIN 16

// a tensor that outgrew its plan gets this many quarters of its new size in the next one, as long as the buffers do not have to grow
static const int plan_grow[] = { 32, 8, 5, 4 };
#define PLAN_GROW_SOME 2
#define PLAN_GROW_NONE 4

// the compute buffers of an allocator and of its children, see ggml_gallocr_new_child
struct ggml_gallocr_buf_pool {
    int n_users; // the allocators that use the buffers
    struct vbuffer ** buffers; // [n_buffers]
    int n_buffers;
    uint64_t gen; // incremented when an allocator reallocates a buffer, or resets a buffer whose reset frees tensor state
};

struct ggml_gallocr {
    ggml_backend_buffer_type_t * bufts; // [n_buffers]
    struct ggml_gallocr_buf_pool * pool;
    struct vbuffer ** buffers; // [n_buffers], pool->buffers
    uint64_t alloc_gen; // pool->gen at the last ggml_gallocr_alloc_graph, UINT64_MAX if none
    struct ggml_dyn_tallocr ** buf_tallocs; // [n_buffers]
    int n_buffers;
    bool pack_q;
    bool pack_nc;
    struct nc_plan * nc;

    struct ggml_hash_set hash_set;
    struct hash_node * hash_values; // [hash_set.size]

    struct node_alloc * node_allocs; // [n_nodes]
    int n_nodes;

    struct leaf_alloc * leaf_allocs; // [n_leafs]
    int n_leafs;

    bool * view_parent_reuse; // [n_buffers]

    uint64_t generation; // incremented whenever a buffer is replaced

    // kept plans, see ggml_gallocr_use_plan
    bool keep_plans;
    bool check_graph;               // GGML_ALLOC_CHECK_GRAPH=0: off
    struct gallocr_plan * plan_one; // without kept plans: the plan in node_allocs and leaf_allocs with the graph it was made for, NULL if not known
    struct gallocr_plan * plan_spare; // a second plan next to plan_one, see ggml_gallocr_use_spare_plan
    bool keep_reserved;             // GGML_ALLOC_KEEP_RESERVED=0: off
    bool other_graph;               // the last graph did not fit because it reads a tensor longer than the plan keeps it
    bool plans_paused; // see ggml_gallocr_pause_plans
    bool trace_plans;
    struct gallocr_plan * plans[GGML_GALLOCR_MAX_PLANS];
    struct gallocr_plan * plan_loaded; // the plan in node_allocs and leaf_allocs, NULL if none
    struct gallocr_plan * plan_base;   // a plan of the same graph with too little room, for the next reserve
    const struct gallocr_plan * size_base; // set while a graph is planned on top of plan_base
    int      size_grow;
    bool     plan_ready;               // the next ggml_gallocr_alloc_graph uses plan_loaded
    uint64_t plan_last;                // uid of the plan of the last graph
    uint64_t plan_uid;
    uint64_t plan_time;
    size_t   plan_wide;    // GGML_ALLOC_PLANS_COMPACT: a plan with more than this times the room a graph needs is too wide for it, 0: never
    size_t   plan_need;    // the room the graph of the last ggml_gallocr_plan_is needs
    int      n_compact;
    int      compact_grow; // the first entry of plan_grow for a compact plan (GGML_ALLOC_PLANS_COMPACT_GROW, default 2 times)
    bool     base_compact; // plan_base is a compact plan
    bool     want_compact; // the last ggml_gallocr_use_plan found only a plan that is too wide

    // GGML_ALLOC_PLANS_TRACE=1
    int64_t t_load_us;
    int64_t n_made;
    int64_t n_same;
    int64_t n_switched;
    int64_t t_made_us;
    int64_t t_match_us;
    char trace_not[128];
};

// Cache the process setting when constructing schedulers, outside graph planning.
static bool ggml_gallocr_pack_q(ggml_backend_buffer_type_t * bufts, int n_bufs) {
    if (n_bufs != 2) {
        return false;
    }
    static int enabled = -1;
    ggml_critical_section_start();
    if (enabled < 0) {
        const char * s = getenv("GGML_ALLOC_PACK_Q");
        enabled = s != NULL && strcmp(s, "1") == 0;
    }
    const bool requested = enabled != 0;
    ggml_critical_section_end();
    if (!requested || !ggml_backend_buft_is_host(bufts[1])) {
        return false;
    }

    ggml_backend_dev_t dev = ggml_backend_buft_get_device(bufts[0]);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : NULL;
    return reg && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
           strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 && ggml_backend_reg_dev_count(reg) == 1;
}

static struct ggml_gallocr_buf_pool * ggml_gallocr_buf_pool_new(int n_bufs) {
    struct ggml_gallocr_buf_pool * pool = (struct ggml_gallocr_buf_pool *)calloc(1, sizeof(struct ggml_gallocr_buf_pool));
    GGML_ASSERT(pool != NULL);

    pool->buffers = calloc(n_bufs, sizeof(struct vbuffer *));
    GGML_ASSERT(pool->buffers != NULL);

    pool->n_buffers = n_bufs;
    pool->n_users   = 1;

    return pool;
}

static void ggml_gallocr_buf_pool_release(struct ggml_gallocr_buf_pool * pool) {
    if (--pool->n_users > 0) {
        return;
    }
    for (int i = 0; i < pool->n_buffers; i++) {
        // skip if already freed
        bool freed = false;
        for (int j = 0; j < i; j++) {
            if (pool->buffers[j] == pool->buffers[i]) {
                freed = true;
                break;
            }
        }
        if (!freed) {
            ggml_vbuffer_free(pool->buffers[i]);
        }
    }
    free(pool->buffers);
    free(pool);
}

ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs) {
    ggml_gallocr_t galloc = (ggml_gallocr_t)calloc(1, sizeof(struct ggml_gallocr));
    GGML_ASSERT(galloc != NULL);

    galloc->pack_q = ggml_gallocr_pack_q(bufts, n_bufs);
    const char * nc = getenv("GGML_ALLOC_NEMO_PAIR");
    if (nc && strcmp(nc, "1") == 0 && n_bufs == 2 && ggml_backend_buft_is_host(bufts[1])) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(bufts[0]);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : NULL;
        galloc->pack_nc = reg && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 && ggml_backend_reg_dev_count(reg) == 1;
    }
    const char * keep = getenv("GGML_ALLOC_PLANS");
    galloc->keep_plans = keep && atoi(keep) != 0 && n_bufs <= 32;
    const char * compact = getenv("GGML_ALLOC_PLANS_COMPACT");
    galloc->plan_wide = compact && atoi(compact) > 0 ? MAX(atoi(compact), PLAN_WIDE_MIN) : 0;
    const char * compact_grow = getenv("GGML_ALLOC_PLANS_COMPACT_GROW");
    galloc->compact_grow = compact_grow ? (atoi(compact_grow) >= 8 ? 0 : atoi(compact_grow) >= 2 ? 1 : PLAN_GROW_NONE - 1) : 1;
    const char * check = getenv("GGML_ALLOC_CHECK_GRAPH");
    galloc->check_graph = !check || atoi(check) != 0;
    const char * keep_reserved = getenv("GGML_ALLOC_KEEP_RESERVED");
    galloc->keep_reserved = !keep_reserved || atoi(keep_reserved) != 0;
    const char * trace = getenv("GGML_ALLOC_PLANS_TRACE");
    galloc->trace_plans = trace && atoi(trace) != 0;
    galloc->bufts = calloc(n_bufs, sizeof(ggml_backend_buffer_type_t));
    GGML_ASSERT(galloc->bufts != NULL);

    galloc->pool = ggml_gallocr_buf_pool_new(n_bufs);
    galloc->buffers = galloc->pool->buffers;
    galloc->alloc_gen = UINT64_MAX;

    galloc->buf_tallocs = calloc(n_bufs, sizeof(struct ggml_dyn_tallocr *));
    GGML_ASSERT(galloc->buf_tallocs != NULL);

    galloc->view_parent_reuse = calloc(n_bufs, sizeof(bool));
    GGML_ASSERT(galloc->view_parent_reuse != NULL);

    for (int i = 0; i < n_bufs; i++) {
        galloc->bufts[i] = bufts[i];
        galloc->view_parent_reuse[i] = true;

        // check if the same buffer type is used multiple times and reuse the same allocator
        for (int j = 0; j < i; j++) {
            if (bufts[i] == bufts[j]) {
                galloc->buf_tallocs[i] = galloc->buf_tallocs[j];
                break;
            }
        }

        if (galloc->buf_tallocs[i] == NULL) {
            size_t alignment = ggml_backend_buft_get_alignment(bufts[i]);
            size_t max_size = ggml_backend_buft_get_max_size(bufts[i]);
            galloc->buf_tallocs[i] = ggml_dyn_tallocr_new(alignment, max_size);
        }
    }
    galloc->n_buffers = n_bufs;

    return galloc;
}

ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft) {
    return ggml_gallocr_new_n(&buft, 1);
}

ggml_gallocr_t ggml_gallocr_new_child(ggml_gallocr_t parent) {
    ggml_gallocr_t galloc = ggml_gallocr_new_n(parent->bufts, parent->n_buffers);

    ggml_gallocr_buf_pool_release(galloc->pool);

    galloc->pool = parent->pool;
    galloc->pool->n_users++;
    galloc->buffers = galloc->pool->buffers;

    return galloc;
}

bool ggml_gallocr_buf_pool_shared(ggml_gallocr_t galloc) {
    return galloc->pool->n_users > 1;
}

bool ggml_gallocr_can_reuse(ggml_gallocr_t galloc) {
    return galloc->alloc_gen == galloc->pool->gen;
}

static void ggml_gallocr_plan_free(struct gallocr_plan * p) {
    if (p == NULL) {
        return;
    }
    free(p->nodes);
    free(p->leafs);
    free(p->srcs);
    free(p->chunk_sizes);
    free(p->hold);
    free(p->root);
    free(p->moved);
    free(p);
}

// node_allocs hold a kept plan, but buf_tallocs the one that was made last: without the kept plans ggml_gallocr_needs_realloc would compare the
// buffers with the wrong one. The next graph is planned again
static void ggml_gallocr_unload_plan(ggml_gallocr_t galloc) {
    if (galloc->plan_loaded != NULL) {
        galloc->plan_loaded = NULL;
        galloc->n_nodes     = 0;
        galloc->n_leafs     = 0;
    }
}

static void ggml_gallocr_drop_plans(ggml_gallocr_t galloc) {
    ggml_gallocr_unload_plan(galloc);
    for (int i = 0; i < GGML_GALLOCR_MAX_PLANS; i++) {
        ggml_gallocr_plan_free(galloc->plans[i]);
        galloc->plans[i] = NULL;
    }
    galloc->plan_base   = NULL;
    galloc->plan_ready  = false;
}

void ggml_gallocr_free(ggml_gallocr_t galloc) {
    if (galloc == NULL) {
        return;
    }

    if (galloc->trace_plans && galloc->n_made > 0) {
        GGML_LOG_INFO("ggml_gallocr: plans kept = %d, made = %lld (%.2f ms), used again = %lld, switched = %lld, compared in %.2f ms, loaded in %.2f ms, compact = %d\n",
            galloc->keep_plans, (long long) galloc->n_made, galloc->t_made_us/1000.0, (long long) galloc->n_same, (long long) galloc->n_switched, galloc->t_match_us/1000.0, galloc->t_load_us/1000.0, galloc->n_compact);
    }
    ggml_gallocr_drop_plans(galloc);
    ggml_gallocr_plan_free(galloc->plan_one);
    ggml_gallocr_plan_free(galloc->plan_spare);

    if (galloc->pool != NULL) {
        ggml_gallocr_buf_pool_release(galloc->pool);
    }

    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buf_tallocs != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                ggml_dyn_tallocr_free(galloc->buf_tallocs[i]);
            }
        }
    }

    ggml_hash_set_free(&galloc->hash_set);
    free(galloc->hash_values);
    free(galloc->bufts);
    free(galloc->buf_tallocs);
    free(galloc->node_allocs);
    free(galloc->leaf_allocs);
    free(galloc->view_parent_reuse);
    free(galloc);
}

void ggml_gallocr_set_view_parent_reuse(ggml_gallocr_t galloc, int buffer_id, bool enable) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);
    galloc->view_parent_reuse[buffer_id] = enable;
}

// GGML_ALLOC_VIEW_REUSE=1: reuse view parents in place on every buffer, even where the backend opted out; =0: on no buffer
static bool ggml_gallocr_view_parent_reuse(ggml_gallocr_t galloc, int buffer_id) {
    static int force = -2;
    if (force == -2) {
        const char * env = getenv("GGML_ALLOC_VIEW_REUSE");
        force = env == NULL || *env == '\0' ? -1 : atoi(env) != 0;
    }
    return force >= 0 ? force != 0 : galloc->view_parent_reuse[buffer_id];
}

typedef struct ggml_gallocr * ggml_gallocr_t;

static struct hash_node * ggml_gallocr_hash_get(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    size_t i = ggml_hash_find_or_insert(&galloc->hash_set, t);
    return &galloc->hash_values[i];
}

// the room a tensor gets in the plan that is being made
static size_t ggml_gallocr_size(ggml_gallocr_t galloc, const struct hash_node * hn, struct ggml_tensor * t) {
    const size_t size = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], t);
    return MAX(size, hn->size_min);
}

static bool ggml_gallocr_is_own(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return ggml_gallocr_hash_get(galloc, t)->allocated;
}

static bool ggml_gallocr_is_allocated(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return t->data != NULL // tensor data already set externally
        || t->buffer // tensor on external buffer (but not yet allocated)
        || ggml_gallocr_is_own(galloc, t); // tensor will be allocated by galloc
}

// In a NemoChonk layer-major pair the two 320 MiB up products straddle
// consecutive 816 MiB expert copies. Reuse holes across layers by packing
// entire lifetimes, largest first, after the usual alias and view decisions.
struct nc_span {
    size_t size, offset;
    int first, last;
};

struct nc_plan {
    struct nc_span ** owner; // hash slot -> original allocation, including in-place successors
    struct nc_span * spans;
    int count, tick;
    bool failed;
};

static bool nc_pair(const struct ggml_cgraph * graph, const int * ids) {
    if (!ids || graph->n_nodes > 16384) {
        return false;
    }
    const struct ggml_tensor * bank = NULL;
    int pairs = 0;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const struct ggml_tensor * up = graph->nodes[i];
        if (up->op != GGML_OP_MUL_MAT_ID || up->ne[0] != 4096) {
            continue;
        }
        const struct ggml_tensor * w = up->src[0];
        if (ids[i] != 0 || up->type != GGML_TYPE_F32 || up->ne[1] != 10 || up->ne[2] != 2048 || up->ne[3] != 1 ||
                !w || w->op != GGML_OP_NONE || w->type != GGML_TYPE_MXFP4 || w->ne[0] != 768 || w->ne[1] != 4096 ||
                w->ne[2] != 512 || w->ne[3] != 1 || w->buffer || w->data || w->view_src) {
            return false;
        }
        if (!bank) {
            bank = w;
        } else if (bank == w) {
            bank = NULL;
            ++pairs;
        } else {
            return false;
        }
    }
    return pairs == 28 && !bank;
}

static int nc_largest_first(const void * a, const void * b) {
    const struct nc_span * x = *(struct nc_span * const *) a;
    const struct nc_span * y = *(struct nc_span * const *) b;
    return x->size != y->size ? (x->size > y->size ? -1 : 1) : x->first - y->first;
}

static void nc_pack(ggml_gallocr_t ga, const struct nc_plan * plan) {
    struct ggml_dyn_tallocr * alloc = ga->buf_tallocs[0];
    if (plan->failed || alloc->n_chunks != 1 || plan->count == 0 || plan->count > 4096) {
        return;
    }
    const size_t limit = alloc->chunks[0]->max_size;
    if (limit > SIZE_MAX/2) {
        return;
    }
    struct nc_span ** order = malloc(plan->count * sizeof(*order));
    if (!order) {
        return;
    }
    for (int i = 0; i < plan->count; ++i) {
        order[i] = &plan->spans[i];
    }
    qsort(order, plan->count, sizeof(*order), nc_largest_first);
    size_t peak = 0;
    // The prefix is in offset order. Ignore expired or not yet live objects.
    for (int i = 0; i < plan->count; ++i) {
        struct nc_span * x = order[i];
        size_t off = 0;
        int insert = 0;
        for (int j = 0; j < i; ++j) {
            const struct nc_span * y = order[j];
            if (off + x->size <= y->offset) {
                break;
            }
            if (x->first < y->last && y->first < x->last) {
                off = MAX(off, y->offset + y->size);
            }
        }
        if (off + x->size >= limit) {
            free(order);
            return;
        }
        x->offset = off;
        peak = MAX(peak, off + x->size);
        while (insert < i && order[insert]->offset < off) {
            ++insert;
        }
        memmove(order + insert + 1, order + insert, (i - insert)*sizeof(*order));
        order[insert] = x;
    }
    free(order);
    // No dry-allocator operations follow before reset. Publish only a smaller plan.
    for (size_t i = 0; i < ga->hash_set.size; ++i) {
        if (plan->owner[i]) {
            ga->hash_values[i].addr.offset = plan->owner[i]->offset;
        }
    }
    alloc->chunks[0]->max_size = peak;
    GGML_LOG_INFO("GGML_ALLOC_NEMO_PAIR: packed %d spans, %.2f -> %.2f MiB\n", plan->count, limit/1048576.0, peak/1048576.0);
}

// free the extra space at the end if the new tensor is smaller
static void ggml_gallocr_free_extra_space(ggml_gallocr_t galloc, struct ggml_tensor * node, struct ggml_tensor * parent) {
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);

    size_t parent_size = ggml_gallocr_size(galloc, p_hn, parent);
    size_t node_size = ggml_gallocr_size(galloc, hn, node);

    GGML_ASSERT(parent_size >= node_size);
    // Charge the original extent until the last alias dies, even after a shrink.
    if (galloc->nc && hn->buffer_id == 0) {
        struct nc_span ** owner = galloc->nc->owner;
        struct nc_span * prev = owner[p_hn - galloc->hash_values];
        if (!prev || prev->last != INT_MAX || owner[hn - galloc->hash_values]) {
            galloc->nc->failed = true;
        } else {
            owner[hn - galloc->hash_values] = prev;
        }
    }

    // note: we want after the freeing the chunks to continue to be aligned
    struct ggml_dyn_tallocr * p_alloc = galloc->buf_tallocs[p_hn->buffer_id];
    parent_size = aligned_offset(NULL, parent_size, p_alloc->alignment);
    node_size = aligned_offset(NULL, node_size, p_alloc->alignment);

    if (parent_size > node_size) {
        struct buffer_address p_addr = p_hn->addr;
        p_addr.offset += node_size;
        size_t extra_size = parent_size - node_size;
        AT_PRINTF("freeing extra %zu bytes from parent %s for %s\n", extra_size, parent->name, node->name);
        ggml_dyn_tallocr_free_bytes(p_alloc, p_addr, extra_size);
    }
}

static void ggml_gallocr_allocate_node(ggml_gallocr_t galloc, struct ggml_tensor * node, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0);
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);

    if (!ggml_gallocr_is_allocated(galloc, node) && !ggml_impl_is_view(node)) {
        hn->allocated = true;
        assert(hn->addr.offset == 0);

        // try to reuse a parent's buffer (inplace)
        if (ggml_op_can_inplace(node->op)) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                struct ggml_tensor * parent = node->src[i];
                if (parent == NULL) {
                    continue;
                }

                // if the node's data is external, then we cannot re-use it
                if (!ggml_gallocr_is_own(galloc, parent->view_src ? parent->view_src : parent)) {
                    AT_PRINTF("not reusing parent %s for %s as %p is external\n", parent->name, node->name, parent->data);
                    continue;
                }

                // outputs cannot be reused
                if (parent->flags & GGML_TENSOR_FLAG_OUTPUT || (parent->view_src != NULL && parent->view_src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    AT_PRINTF("not reusing parent %s for %s as it is an output\n", parent->name, node->name);
                    continue;
                }

                if (!ggml_are_same_layout(node, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as layouts are different\n", parent->name, node->name);
                    continue;
                }

                struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
                if (galloc->size_base != NULL && hn->size_min > (parent->view_src ? ggml_gallocr_hash_get(galloc, parent->view_src) : p_hn)->size_min) {
                    continue; // the node has more room to grow than the parent it would take over
                }
                if (p_hn->n_children == 1 && p_hn->n_views == 0) {
                    if (ggml_impl_is_view(parent)) {
                        struct ggml_tensor * view_src = parent->view_src;
                        struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                        if (view_src_hn->n_views == 1 && view_src_hn->n_children == 0 && parent->view_offs == 0 &&
                            ggml_gallocr_view_parent_reuse(galloc, view_src_hn->buffer_id)) {
                            AT_PRINTF("reusing view parent %s (%s) for %s\n", parent->name, view_src->name, node->name);
                            hn->buffer_id = view_src_hn->buffer_id;
                            hn->addr = view_src_hn->addr;
                            hn->in_place = i + 1;
                            view_src_hn->allocated = false; // avoid freeing the parent
                            ggml_gallocr_free_extra_space(galloc, node, view_src);
                            return;
                        }
                    } else {
                        AT_PRINTF("reusing parent %s for %s\n", parent->name, node->name);
                        hn->buffer_id = p_hn->buffer_id;
                        hn->addr = p_hn->addr;
                        hn->in_place = i + 1;
                        p_hn->allocated = false; // avoid freeing the parent
                        ggml_gallocr_free_extra_space(galloc, node, parent);
                        return;
                    }
                }
            }
        }
        // allocate tensor from the buffer
        struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
        hn->buffer_id = buffer_id;
        size_t size = ggml_gallocr_size(galloc, hn, node);
        hn->addr = ggml_dyn_tallocr_alloc(alloc, size, node);
        if (galloc->nc && buffer_id == 0) {
            struct nc_plan * p = galloc->nc;
            struct nc_span ** slot = &p->owner[hn - galloc->hash_values];
            if (*slot || p->count >= 4096) {
                p->failed = true;
            } else {
                *slot = &p->spans[p->count++];
                **slot = (struct nc_span) { aligned_offset(NULL, size, alloc->alignment), 0, ++p->tick, INT_MAX };
            }
        }
    }
}

// In spilled Qwen3.8-27B prefill, the interleaved Q/gate projection and rotated
// query both live across attention. Reserve them together before placing the
// short-lived Q weight copy and normalization scratch. Both are out-of-place
// MUL_MAT nodes. This only extends allocation lifetimes, never moves execution.
static void ggml_gallocr_reserve_q_pair(ggml_gallocr_t galloc, struct ggml_cgraph * graph,
        const int * ids, int i) {
    struct ggml_tensor * node = graph->nodes[i];
    const int p = i + (node->op == GGML_OP_NONE);
    if (p == graph->n_nodes || ids[p] != 0) {
        return;
    }
    struct ggml_tensor * proj = graph->nodes[p];
    if (proj->op != GGML_OP_MUL_MAT || proj->ne[0] != 12288 || proj->ne[1] < 256 || proj->ne[1] > 512 ||
            !ggml_is_matrix(proj) || !proj->src[0] || proj->src[0]->ne[0] != 5120 || (p != i && proj->src[0] != node) ||
            ggml_gallocr_is_allocated(galloc, proj)) {
        return;
    }

    // The first following matmul must be the 256-wide Q rotation (24 heads).
    for (int j = p + 1; j < graph->n_nodes && j - p <= 16; ++j) {
        struct ggml_tensor * rot = graph->nodes[j];
        if (rot->op != GGML_OP_MUL_MAT) {
            continue;
        }
        if (ids[j] == 0 && ggml_is_matrix(rot) && rot->ne[0] == 256 && rot->ne[1] == 24 * proj->ne[1] &&
                rot->src[0] && rot->src[0]->ne[0] == 256 && !ggml_gallocr_is_allocated(galloc, rot)) {
            ggml_gallocr_allocate_node(galloc, proj, 0);
            ggml_gallocr_allocate_node(galloc, rot,  0);
        }
        break;
    }
}

static void ggml_gallocr_free_node(ggml_gallocr_t galloc, struct ggml_tensor * node) {
    // graph outputs are never freed
    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
        AT_PRINTF("not freeing output %s\n", node->name);
        return;
    }

    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    int buffer_id = hn->buffer_id;
    struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
    size_t size = ggml_gallocr_size(galloc, hn, node);

    AT_PRINTF("%s: freeing %s at {chunk=%d, offset=%zu} (%zu bytes) - n_free_blocks = %d\n",
        __func__, node->name, hn->addr.chunk, hn->addr.offset, size, alloc->chunks[hn->addr.chunk]->n_free_blocks);
#ifdef GGML_ALLOCATOR_DEBUG
    remove_allocated_tensor(alloc, hn->addr, node);
#endif

    if (galloc->nc && buffer_id == 0) {
        struct nc_plan * p = galloc->nc;
        struct nc_span * span = p->owner[hn - galloc->hash_values];
        if (!span || span->last != INT_MAX) {
            p->failed = true;
        } else {
            span->last = ++p->tick;
        }
    }
    ggml_dyn_tallocr_free_bytes(alloc, hn->addr, size);
    hn->allocated = false;
}

static int get_node_buffer_id(const int * node_buffer_ids, int i) {
    return node_buffer_ids ? node_buffer_ids[i] : 0;
}

// much larger than before: another number of tokens, not a K/V cache that fills up
static bool plan_size_grows(size_t planned, size_t size) {
    return size > planned && planned > 0 && size/4 <= planned;
}

static size_t plan_size_min(size_t planned, size_t size, int grow) {
    return plan_size_grows(planned, size) ? size*grow/4 : MAX(planned, size);
}

// did more than a quarter of the tensors outgrow the plan: a step with more tokens. When a K/V cache fills up, only the mask and a few others grow
static bool ggml_gallocr_more_tokens(ggml_gallocr_t galloc, const struct gallocr_plan * p, const struct ggml_cgraph * graph) {
    int n      = 0;
    int n_grew = 0;
    for (int i = 0; i < graph->n_leafs + graph->n_nodes; i++) {
        const struct plan_tensor * pt = i < graph->n_leafs ? &p->leafs[i] : &p->nodes[i - graph->n_leafs];
        const struct ggml_tensor * t  = i < graph->n_leafs ? graph->leafs[i] : graph->nodes[i - graph->n_leafs];
        if (pt->buffer_id >= 0 && t->data == NULL && t->view_src == NULL) {
            n++;
            n_grew += ggml_backend_buft_get_alloc_size(galloc->bufts[pt->buffer_id], t) > pt->size;
        }
    }
    return n_grew > n/4;
}

static void ggml_gallocr_set_size_min(ggml_gallocr_t galloc, const struct plan_tensor * pt, struct ggml_tensor * t) {
    if (pt->buffer_id >= 0 && t->data == NULL && t->view_src == NULL) {
        const size_t size = ggml_backend_buft_get_alloc_size(galloc->bufts[pt->buffer_id], t);
        ggml_gallocr_hash_get(galloc, t)->size_min = plan_size_min(pt->size, size, galloc->size_grow);
    }
}

static void ggml_gallocr_alloc_graph_impl(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    // clear hash tables
    // the table only grows: once a large graph sized it, clear only the used entries (unused values stay zero)
    if (galloc->hash_set.size > (1u << 15)) {
        const size_t n_words = ggml_bitset_size(galloc->hash_set.size);
        for (size_t w = 0; w < n_words; ++w) {
            ggml_bitset_t bits = galloc->hash_set.used[w];
            while (bits) {
                const size_t i = (w << BITSET_SHR) + (size_t) ggml_bitset_ctz(bits);
                bits &= bits - 1;
                memset(&galloc->hash_values[i], 0, sizeof(struct hash_node));
            }
        }
        ggml_hash_set_reset(&galloc->hash_set);
    } else {
        ggml_hash_set_reset(&galloc->hash_set);
        memset(galloc->hash_values, 0, sizeof(struct hash_node) * galloc->hash_set.size);
    }

    if (galloc->size_base != NULL) {
        for (int i = 0; i < graph->n_leafs; i++) {
            ggml_gallocr_set_size_min(galloc, &galloc->size_base->leafs[i], graph->leafs[i]);
        }
        for (int i = 0; i < graph->n_nodes; i++) {
            ggml_gallocr_set_size_min(galloc, &galloc->size_base->nodes[i], graph->nodes[i]);
        }
    }

    struct nc_plan plan = { 0 };
    if (galloc->pack_nc && galloc->hash_set.size <= (1u << 19) && nc_pair(graph, node_buffer_ids)) {
        plan.owner = calloc(galloc->hash_set.size, sizeof(*plan.owner));
        plan.spans = calloc(4096, sizeof(*plan.spans));
        if (plan.owner && plan.spans) {
            galloc->nc = &plan;
        }
    }

    // allocate leafs
    // these may be tensors that the application is not using in the graph, but may still want to allocate for other purposes
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        ggml_gallocr_allocate_node(galloc, leaf, get_node_buffer_id(leaf_buffer_ids, i));
    }

    // count number of children and views
    // allocate other graph inputs and leafs first to avoid overwriting them
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];

        // TODO: better way to add external dependencies
        // GGML_OP_NONE does not appear normally in the graph nodes, but is used by ggml-backend to add dependencies to
        // control when some tensors are allocated and freed. in this case, the dependencies are in `src`, but the node
        // itself is never used and should not be considered a dependency
        if (ggml_impl_is_view(node) && node->op != GGML_OP_NONE) {
            struct ggml_tensor * view_src = node->view_src;
            ggml_gallocr_hash_get(galloc, view_src)->n_views += 1;
        }

        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            ggml_gallocr_allocate_node(galloc, graph->nodes[i], get_node_buffer_id(node_buffer_ids, i));
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }

            ggml_gallocr_hash_get(galloc, src)->n_children += 1;

            // allocate explicit inputs
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                ggml_gallocr_allocate_node(galloc, src, get_node_buffer_id(node_buffer_ids, i));
            }
        }
    }

    // allocate tensors
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int buffer_id = get_node_buffer_id(node_buffer_ids, i);

        if (galloc->pack_q && node_buffer_ids && buffer_id == 0 &&
                (node->op == GGML_OP_NONE || node->op == GGML_OP_MUL_MAT)) {
            ggml_gallocr_reserve_q_pair(galloc, graph, node_buffer_ids, i);
        }

        // allocate parents (only leafs need to be allocated at this point)
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            ggml_gallocr_allocate_node(galloc, parent, buffer_id);
        }

        // allocate node
        ggml_gallocr_allocate_node(galloc, node, buffer_id);

        AT_PRINTF("exec: %s (%s) <= ", ggml_op_desc(node), node->name);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            AT_PRINTF("%s", parent->name);
            if (j < GGML_MAX_SRC - 1 && node->src[j + 1] != NULL) {
                AT_PRINTF(", ");
            }
        }
        AT_PRINTF("\n");

        // update parents
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
            p_hn->n_children -= 1;

            AT_PRINTF("parent %s: %d children, %d views, allocated: %d\n",
                parent->name, p_hn->n_children, p_hn->n_views, p_hn->allocated);

            if (p_hn->n_children == 0 && p_hn->n_views == 0) {
                if (ggml_impl_is_view(parent)) {
                    struct ggml_tensor * view_src = parent->view_src;
                    struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                    view_src_hn->n_views -= 1;
                    AT_PRINTF("view_src %s: %d children, %d views\n",
                        view_src->name, view_src_hn->n_children, view_src_hn->n_views);
                    if (view_src_hn->n_views == 0 && view_src_hn->n_children == 0 && view_src_hn->allocated) {
                        ggml_gallocr_free_node(galloc, view_src);
                    }
                }
                else if (p_hn->allocated) {
                    ggml_gallocr_free_node(galloc, parent);
                }
            }
            AT_PRINTF("\n");
        }
    }

    if (galloc->nc) {
        nc_pack(galloc, &plan);
        galloc->nc = NULL;
    }
    free(plan.spans);
    free(plan.owner);
}

//
// kept plans
//

static uint16_t plan_flags(const struct ggml_tensor * t) {
    return (uint16_t) (t->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT));
}

// the plan put the node in the place of a source: may it be there in this graph too?
static bool ggml_gallocr_in_place_ok(ggml_gallocr_t galloc, const struct plan_tensor * pt, const struct ggml_tensor * node) {
    if (pt->in_place == 0) {
        return true;
    }
    const struct ggml_tensor * parent = node->src[pt->in_place - 1];
    return ggml_are_same_layout(node, parent) && (parent->view_src == NULL || (parent->view_offs == 0 && ggml_gallocr_view_parent_reuse(galloc, pt->buffer_id)));
}

static bool plan_is_external(const struct ggml_tensor * t) {
    return t->data != NULL || (t->view_src != NULL && t->view_src->data != NULL);
}

static bool plan_ref_is(const struct ggml_cgraph * graph, int ref, const struct ggml_tensor * t) {
    if (ref == 0 || t == NULL) {
        return ref == 0 && t == NULL;
    }
    if (ref == PLAN_REF_EXTERNAL) {
        return plan_is_external(t);
    }
    return ref > 0 ? graph->nodes[ref - 1] == t : graph->leafs[-ref - 1] == t;
}

// a chunk of the buffers as they are, 0 if it does not exist
static size_t ggml_gallocr_have(ggml_gallocr_t galloc, int buffer_id, int c) {
    const struct vbuffer * buf = galloc->buffers[buffer_id];
    return buf != NULL && buf->chunks[c] != NULL ? ggml_vbuffer_chunk_size(galloc->buffers[buffer_id], c) : 0;
}

static bool ggml_gallocr_plan_in_buffers(ggml_gallocr_t galloc, const struct gallocr_plan * p) {
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] == NULL) {
            return false;
        }
        for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
            if (p->chunk_sizes[i*GGML_VBUFFER_MAX_CHUNKS + c] > ggml_gallocr_have(galloc, i, c)) {
                return false;
            }
        }
    }
    return true;
}

// the same for the plan that was just made and is still in the dynamic allocators
static bool ggml_gallocr_made_in_buffers(ggml_gallocr_t galloc) {
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] == NULL) {
            return false;
        }
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            if (ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c) > ggml_gallocr_have(galloc, i, c)) {
                return false;
            }
        }
    }
    return true;
}

static bool ggml_gallocr_plan_tensor_is(ggml_gallocr_t galloc, const struct ggml_cgraph * graph, const struct plan_tensor * pt, struct ggml_tensor * t, int buffer_id,
        const struct ggml_tensor ** small) {
    if (pt->op != (uint16_t) t->op || pt->flags != plan_flags(t) || galloc->bufts[pt->want_id] != galloc->bufts[buffer_id] || !plan_ref_is(graph, pt->view, t->view_src)) {
        return false;
    }
    if (t->data == NULL && t->view_src == NULL) {
        if (pt->buffer_id < 0) {
            return false;
        }
        const size_t need = ggml_backend_buft_get_alloc_size(galloc->bufts[pt->buffer_id], t);
        galloc->plan_need += need;
        if (*small == NULL && need > pt->size) {
            *small = t;
        }
    }
    return true;
}

static bool ggml_gallocr_plan_not(ggml_gallocr_t galloc, const char * what, const struct ggml_tensor * t) {
    if (galloc->trace_plans) {
        snprintf(galloc->trace_not, sizeof(galloc->trace_not), "%s %.40s (%s) differs", what, t->name, ggml_op_name(t->op));
    }
    return false;
}

// is p a plan of this graph: the same operations on the same tensors in the same buffers, so that every tensor is needed exactly as long as in the plan?
// small: the first tensor that has too little room, NULL if the graph fits
static bool ggml_gallocr_plan_is(ggml_gallocr_t galloc, const struct gallocr_plan * p, const struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids,
        const struct ggml_tensor ** small) {
    *small = NULL;
    galloc->plan_need = 0;
    if (p->n_nodes != graph->n_nodes || p->n_leafs != graph->n_leafs) {
        return false;
    }
    for (int i = 0; i < graph->n_leafs; i++) {
        if (!ggml_gallocr_plan_tensor_is(galloc, graph, &p->leafs[i], graph->leafs[i], get_node_buffer_id(leaf_buffer_ids, i), small)) {
            return ggml_gallocr_plan_not(galloc, "leaf", graph->leafs[i]);
        }
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (!ggml_gallocr_plan_tensor_is(galloc, graph, &p->nodes[i], node, get_node_buffer_id(node_buffer_ids, i), small)) {
            return ggml_gallocr_plan_not(galloc, "node", node);
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (!plan_ref_is(graph, p->srcs[i][j], node->src[j])) {
                return ggml_gallocr_plan_not(galloc, "source of", node);
            }
        }
        if (!ggml_gallocr_in_place_ok(galloc, &p->nodes[i], node)) {
            return ggml_gallocr_plan_not(galloc, "place of", node);
        }
    }
    return true;
}

// the short steps of a generation in a plan for a whole ubatch: their tensors lie far apart
static bool ggml_gallocr_plan_too_wide(ggml_gallocr_t galloc, const struct gallocr_plan * p, size_t need) {
    return galloc->plan_wide > 0 && p->room/galloc->plan_wide > need;
}

static void plan_tensor_load(struct tensor_alloc * ta, const struct plan_tensor * pt) {
    const bool own = pt != NULL && pt->buffer_id >= 0;
    ta->buffer_id = own ? pt->buffer_id : -1;
    ta->addr      = own ? pt->addr : GGML_BUFFER_ADDRESS_INVALID;
    ta->size_max  = own ? pt->size : 0;
}

static void ggml_gallocr_plan_load(ggml_gallocr_t galloc, struct gallocr_plan * p) {
    if (galloc->n_nodes < p->n_nodes) {
        free(galloc->node_allocs);
        galloc->node_allocs = calloc(p->n_nodes, sizeof(struct node_alloc));
        GGML_ASSERT(galloc->node_allocs != NULL);
    }
    if (galloc->n_leafs < p->n_leafs) {
        free(galloc->leaf_allocs);
        galloc->leaf_allocs = calloc(p->n_leafs, sizeof(galloc->leaf_allocs[0]));
        GGML_ASSERT(galloc->leaf_allocs != NULL);
    }
    galloc->n_nodes = p->n_nodes;
    galloc->n_leafs = p->n_leafs;
    for (int i = 0; i < p->n_leafs; i++) {
        plan_tensor_load(&galloc->leaf_allocs[i].leaf, &p->leafs[i]);
    }
    for (int i = 0; i < p->n_nodes; i++) {
        plan_tensor_load(&galloc->node_allocs[i].dst, &p->nodes[i]);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const int ref = p->srcs[i][j];
            plan_tensor_load(&galloc->node_allocs[i].src[j], ref == 0 || ref == PLAN_REF_EXTERNAL ? NULL : ref > 0 ? &p->nodes[ref - 1] : &p->leafs[-ref - 1]);
        }
    }
    galloc->plan_loaded = p;
}

// a kept plan that fits (wide: one that fits, but is too wide, if there is no other), else NULL and plan_base is the last plan of the same graph with too little room (base_small: the first tensor without room)
static struct gallocr_plan * ggml_gallocr_find_plan(ggml_gallocr_t galloc, const struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids,
        const struct ggml_tensor ** base_small, struct gallocr_plan ** wide) {
    const int64_t t_start_us = galloc->trace_plans ? ggml_time_us() : 0;
    *base_small = NULL;
    *wide = NULL;
    galloc->trace_not[0] = 0;
    struct gallocr_plan * found = NULL;
    galloc->plan_base = NULL;
    // the plan of the last graph first: mostly it fits
    for (int i = -1; i < GGML_GALLOCR_MAX_PLANS && found == NULL; i++) {
        struct gallocr_plan * p = i < 0 ? galloc->plan_loaded : galloc->plans[i];
        const struct ggml_tensor * small;
        if (p == NULL || (i >= 0 && p == galloc->plan_loaded) || !ggml_gallocr_plan_is(galloc, p, graph, node_buffer_ids, leaf_buffer_ids, &small)) {
            continue;
        }
        if (small == NULL && ggml_gallocr_plan_in_buffers(galloc, p)) {
            if (ggml_gallocr_plan_too_wide(galloc, p, galloc->plan_need)) {
                *wide = p;
            } else {
                found = p;
            }
        } else if (small != NULL && (galloc->plan_base == NULL || (galloc->plan_wide > 0 ? p->room > galloc->plan_base->room : p->used > galloc->plan_base->used))) {
            galloc->plan_base = p;
            *base_small = small;
        }
    }
    if (found != NULL) {
        galloc->plan_base = NULL;
    }
    if (galloc->trace_plans) {
        galloc->t_match_us += ggml_time_us() - t_start_us;
    }
    return found;
}

bool ggml_gallocr_keeps_plans(ggml_gallocr_t galloc) {
    return galloc->keep_plans && !galloc->plans_paused;
}

void ggml_gallocr_pause_plans(ggml_gallocr_t galloc, bool pause) {
    if (galloc->plans_paused == pause) {
        return;
    }
    galloc->plans_paused = pause;
    if (!pause) {
        // the graphs of the pause were not remembered: the next one is planned
        galloc->n_nodes = 0;
        galloc->n_leafs = 0;
    }
    ggml_gallocr_unload_plan(galloc);
    galloc->plan_base    = NULL;
    galloc->plan_ready   = false;
    galloc->plan_last    = 0; // the graphs of the pause have addresses of their own
}

// the last ggml_gallocr_alloc_graph did not use the plan because it was made for another graph with as many nodes (not in ggml-alloc.h: only the scheduler and test-alloc ask)
GGML_API bool ggml_gallocr_is_other_graph(ggml_gallocr_t galloc);
bool ggml_gallocr_is_other_graph(ggml_gallocr_t galloc) {
    return galloc->other_graph;
}

void ggml_gallocr_set_keep_plans(ggml_gallocr_t galloc, bool keep) {
    galloc->keep_plans = keep;
    if (!keep) {
        ggml_gallocr_drop_plans(galloc);
    }
}

bool ggml_gallocr_wants_compact(ggml_gallocr_t galloc) {
    return galloc->want_compact;
}

bool ggml_gallocr_has_plan(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    const struct ggml_tensor * small;
    struct gallocr_plan * wide;
    return ggml_gallocr_keeps_plans(galloc) && (ggml_gallocr_find_plan(galloc, graph, node_buffer_ids, leaf_buffer_ids, &small, &wide) != NULL || wide != NULL);
}

bool ggml_gallocr_use_plan(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, bool * moved) {
    galloc->plan_ready   = false;
    galloc->want_compact = false;
    if (!ggml_gallocr_keeps_plans(galloc)) {
        return false;
    }
    const struct ggml_tensor * small;
    struct gallocr_plan * wide;
    struct gallocr_plan * p = ggml_gallocr_find_plan(galloc, graph, node_buffer_ids, leaf_buffer_ids, &small, &wide);
    galloc->base_compact = p == NULL && wide != NULL && galloc->plan_base != NULL;
    if (p == NULL && wide != NULL && galloc->n_compact++ >= PLAN_COMPACT_MAX) {
        p = wide;
        galloc->plan_base = NULL;
    }
    if (p == NULL) {
        galloc->want_compact = wide != NULL;
        if (galloc->trace_plans) {
            GGML_LOG_INFO("ggml_gallocr: new plan, %d nodes: %s %s\n", graph->n_nodes,
                small ? "too little room for" : galloc->trace_not[0] ? galloc->trace_not : "new graph", small ? small->name : "");
        }
        return false;
    }
    if (p != galloc->plan_loaded) {
        const int64_t t_start_us = galloc->trace_plans ? ggml_time_us() : 0;
        ggml_gallocr_plan_load(galloc, p);
        galloc->t_load_us += galloc->trace_plans ? ggml_time_us() - t_start_us : 0;
    }
    *moved = p->uid != galloc->plan_last;
    galloc->n_same     += !*moved;
    galloc->n_switched += *moved;
    galloc->plan_last  = p->uid;
    galloc->plan_ready = true;
    p->used = ++galloc->plan_time;
    return true;
}

static int plan_ref_get(ggml_gallocr_t galloc, const struct ggml_tensor * t, bool * ok) {
    if (t == NULL) {
        return 0;
    }
    const size_t i = ggml_hash_find(&galloc->hash_set, t);
    if (i != GGML_HASHSET_FULL && ggml_bitset_get(galloc->hash_set.used, i) && galloc->hash_values[i].ref != 0) {
        return galloc->hash_values[i].ref;
    }
    *ok = *ok && plan_is_external(t);
    return PLAN_REF_EXTERNAL;
}

static void ggml_gallocr_plan_tensor_set(ggml_gallocr_t galloc, struct plan_tensor * pt, struct ggml_tensor * t, int buffer_id, bool * ok) {
    const struct hash_node * hn = ggml_gallocr_hash_get(galloc, t);
    const bool own = t->data == NULL && t->view_src == NULL;
    pt->addr      = own ? hn->addr : GGML_BUFFER_ADDRESS_INVALID;
    pt->size      = own ? ggml_gallocr_size(galloc, hn, t) : 0;
    pt->buffer_id = own ? hn->buffer_id : -1;
    pt->want_id   = buffer_id;
    pt->view      = plan_ref_get(galloc, t->view_src, ok);
    pt->op        = (uint16_t) t->op;
    pt->flags     = plan_flags(t);
    pt->in_place  = own ? (uint16_t) hn->in_place : 0;
}

// does p give every tensor at least the room it has in old, a plan of the same graph?
static bool plan_covers(const struct gallocr_plan * p, const struct gallocr_plan * old) {
    for (int i = 0; i < p->n_leafs; i++) {
        if (p->leafs[i].size < old->leafs[i].size) {
            return false;
        }
    }
    for (int i = 0; i < p->n_nodes; i++) {
        if (p->nodes[i].size < old->nodes[i].size) {
            return false;
        }
    }
    return true;
}

// the plan that was just made: node_allocs and leaf_allocs hold it, the hash table still has the tensors of the graph
// NULL: a tensor of the graph hangs on one that is neither in it nor allocated
static struct gallocr_plan * ggml_gallocr_plan_make(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, int grow) {
    struct gallocr_plan * p = calloc(1, sizeof(*p));
    GGML_ASSERT(p != NULL);
    p->nodes       = calloc(MAX(graph->n_nodes, 1), sizeof(*p->nodes));
    p->leafs       = calloc(MAX(graph->n_leafs, 1), sizeof(*p->leafs));
    p->srcs        = calloc(MAX(graph->n_nodes, 1), sizeof(*p->srcs));
    p->chunk_sizes = calloc(galloc->n_buffers*GGML_VBUFFER_MAX_CHUNKS, sizeof(size_t));
    GGML_ASSERT(p->nodes != NULL && p->leafs != NULL && p->srcs != NULL && p->chunk_sizes != NULL);
    p->uid        = ++galloc->plan_uid;
    p->used       = ++galloc->plan_time;
    p->n_nodes    = graph->n_nodes;
    p->n_leafs    = graph->n_leafs;
    p->grow       = grow;
    for (int i = 0; i < galloc->n_buffers; i++) {
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            p->chunk_sizes[i*GGML_VBUFFER_MAX_CHUNKS + c] = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
        }
    }

    for (int i = 0; i < graph->n_leafs; i++) {
        ggml_gallocr_hash_get(galloc, graph->leafs[i])->ref = -(i + 1);
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        ggml_gallocr_hash_get(galloc, graph->nodes[i])->ref = i + 1;
    }
    bool ok = true;
    for (int i = 0; i < graph->n_leafs; i++) {
        ggml_gallocr_plan_tensor_set(galloc, &p->leafs[i], graph->leafs[i], get_node_buffer_id(leaf_buffer_ids, i), &ok);
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        ggml_gallocr_plan_tensor_set(galloc, &p->nodes[i], node, get_node_buffer_id(node_buffer_ids, i), &ok);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            p->srcs[i][j] = plan_ref_get(galloc, node->src[j], &ok);
        }
    }

    for (int i = 0; i < p->n_leafs; i++) {
        p->room += p->leafs[i].size;
    }
    for (int i = 0; i < p->n_nodes; i++) {
        p->room += p->nodes[i].size;
    }
    if (galloc->trace_plans) {
        GGML_LOG_INFO("ggml_gallocr: plan of %d nodes: tensors %.3f MiB, buffer %.3f MiB\n", p->n_nodes, p->room/1048576.0, p->chunk_sizes[0]/1048576.0);
    }

    if (!ok) {
        ggml_gallocr_plan_free(p);
        return NULL;
    }
    return p;
}

// keep the plan that was just made
static void ggml_gallocr_plan_save(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, int grow) {
    struct gallocr_plan * p = ggml_gallocr_plan_make(galloc, graph, node_buffer_ids, leaf_buffer_ids, grow);

    galloc->plan_last   = galloc->plan_uid;
    galloc->plan_loaded = NULL;
    if (p == NULL) {
        return; // such a graph is planned each time
    }

    // in the place of a plan of the same graph that it covers, else of the one not used for the longest time
    int slot = -1;
    for (int i = 0; i < GGML_GALLOCR_MAX_PLANS && slot < 0; i++) {
        const struct ggml_tensor * small;
        if (galloc->plans[i] != NULL && ggml_gallocr_plan_is(galloc, galloc->plans[i], graph, node_buffer_ids, leaf_buffer_ids, &small) &&
                !ggml_gallocr_plan_too_wide(galloc, p, galloc->plans[i]->room) && plan_covers(p, galloc->plans[i])) {
            slot = i;
        }
    }
    for (int i = 0; i < GGML_GALLOCR_MAX_PLANS && slot < 0; i++) {
        if (galloc->plans[i] == NULL) {
            slot = i;
        }
    }
    if (slot < 0) {
        slot = 0;
        for (int i = 1; i < GGML_GALLOCR_MAX_PLANS; i++) {
            if (galloc->plans[i]->used < galloc->plans[slot]->used) {
                slot = i;
            }
        }
    }
    ggml_gallocr_plan_free(galloc->plans[slot]);
    galloc->plans[slot] = p;
    galloc->plan_loaded = p;
}

static int plan_index(const struct gallocr_plan * p, int ref) {
    return ref > 0 ? ref - 1 : p->n_nodes - ref - 1;
}

// how long does the plan keep each tensor? Its memory is free for others after the last node that reads it or a view of it. A tensor that nobody
// reads and an output stay
static void ggml_gallocr_plan_set_hold(struct gallocr_plan * p) {
    const int n = p->n_nodes + p->n_leafs;
    p->hold  = calloc(MAX(n, 1), sizeof(*p->hold));
    p->root  = calloc(MAX(n, 1), sizeof(*p->root));
    p->moved = calloc(MAX(n, 1), sizeof(*p->moved));
    GGML_ASSERT(p->hold != NULL && p->root != NULL && p->moved != NULL);
    for (int i = 0; i < n; i++) {
        const struct plan_tensor * pt = i < p->n_nodes ? &p->nodes[i] : &p->leafs[i - p->n_nodes];
        p->root[i] = pt->view == 0 ? i : pt->view == PLAN_REF_EXTERNAL ? -1 : plan_index(p, pt->view);
        p->hold[i] = INT_MAX;
    }
    for (int i = 0; i < p->n_nodes; i++) {
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const int ref = p->srcs[i][j];
            const int r   = ref == 0 || ref == PLAN_REF_EXTERNAL ? -1 : p->root[plan_index(p, ref)];
            if (r >= 0 && !((r < p->n_nodes ? &p->nodes[r] : &p->leafs[r - p->n_nodes])->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                p->hold[r] = i;
            }
        }
    }
}

// the index of a tensor of the graph in front of node n, -1 if it is allocated elsewhere, -2 if it is not in the graph
static int plan_find(const struct ggml_cgraph * graph, const struct ggml_tensor * t, int n) {
    if (plan_is_external(t)) {
        return -1; // a weight or a K/V cell: its memory is not the plan's
    }
    for (int i = n - 1; i >= 0; i--) {
        if (graph->nodes[i] == t) {
            return i;
        }
    }
    for (int i = 0; i < graph->n_leafs; i++) {
        if (graph->leafs[i] == t) {
            return graph->n_nodes + i;
        }
    }
    return -2;
}

// does a node of the graph read node r or a view of it? The last reader in the plan is asked first, mostly it still does
static bool plan_reads(const struct ggml_cgraph * graph, int r, int last) {
    const struct ggml_tensor * t = graph->nodes[r];
    for (int k = last; k > r; k--) {
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const struct ggml_tensor * src = graph->nodes[k]->src[j];
            if (src != NULL && (src == t || src->view_src == t)) {
                return true;
            }
        }
    }
    return false;
}

// the node is written over parent: does it read that memory only in the order in which it writes it?
static bool plan_reads_in_order(const struct ggml_tensor * node, const struct ggml_tensor * parent) {
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const struct ggml_tensor * src = node->src[j];
        if (src != NULL && (src->view_src ? src->view_src : src) == (parent->view_src ? parent->view_src : parent) &&
                (src->view_offs != parent->view_offs || !ggml_are_same_layout(node, src))) {
            return false;
        }
    }
    return true;
}

// can the graph run in the plan p of a graph with as many nodes? The nodes may read other tensors than in p, but none after p gave its memory
// away. Sizes are not checked here. What is read as in p needs no check
static bool ggml_gallocr_plan_holds(ggml_gallocr_t galloc, struct gallocr_plan * p, const struct ggml_cgraph * graph) {
    bool ok      = true;
    int  n_moved = 0;
    for (int i = 0; ok && i < graph->n_leafs; i++) {
        const struct ggml_tensor * leaf = graph->leafs[i];
        // the size of a node is compared where it is computed, that of a leaf only where it is read, with the source the plan had there
        const bool own = leaf->data == NULL && leaf->view_src == NULL;
        if (p->leafs[i].flags != plan_flags(leaf) || !plan_ref_is(graph, p->leafs[i].view, leaf->view_src) ||
                (own && (p->leafs[i].buffer_id < 0 || ggml_backend_buft_get_alloc_size(galloc->bufts[p->leafs[i].buffer_id], leaf) > p->leafs[i].size))) {
            ok = ggml_gallocr_plan_not(galloc, "leaf", leaf);
        }
    }
    for (int i = 0; ok && i < graph->n_nodes; i++) {
        const struct plan_tensor * pt   = &p->nodes[i];
        const struct ggml_tensor * node = graph->nodes[i];
        if (pt->op != (uint16_t) node->op || pt->flags != plan_flags(node) || (pt->view == 0) != (node->view_src == NULL)) {
            ok = ggml_gallocr_plan_not(galloc, "node", node);
            break;
        }
        if (!plan_ref_is(graph, pt->view, node->view_src)) {
            const int r = plan_find(graph, node->view_src, i);
            if (r == -2) {
                ok = ggml_gallocr_plan_not(galloc, "view", node);
                break;
            }
            p->moved[i] = 1;
            n_moved++;
        }
        for (int j = 0; ok && j < GGML_MAX_SRC; j++) {
            const struct ggml_tensor * src = node->src[j];
            const int  ref  = p->srcs[i][j];
            const bool same = plan_ref_is(graph, ref, src);
            if (src == NULL || (same && (n_moved == 0 || ref == PLAN_REF_EXTERNAL || !p->moved[plan_index(p, ref)]))) {
                continue;
            }
            const struct ggml_tensor * t = src->view_src != NULL ? src->view_src : src;
            const int r = plan_find(graph, t, i);
            if (r == -2 || (r >= 0 && p->hold[r] < i)) {
                ok = ggml_gallocr_plan_not(galloc, "source of", node);
            }
        }
        // the plan put the node in the place of a source: only if it is still that source
        if (ok && pt->in_place != 0 && (!plan_ref_is(graph, p->srcs[i][pt->in_place - 1], node->src[pt->in_place - 1]) ||
                (n_moved > 0 && p->moved[plan_index(p, p->srcs[i][pt->in_place - 1])]) || !ggml_gallocr_in_place_ok(galloc, pt, node) ||
                !plan_reads_in_order(node, node->src[pt->in_place - 1]))) {
            ok = ggml_gallocr_plan_not(galloc, "place of", node);
        }
    }
    // a result that nobody in this graph reads must be whole at the end, also if the plan was made for a graph that read it and gave its memory away
    for (int r = 0; ok && r < graph->n_nodes; r++) {
        if (p->hold[r] == INT_MAX || p->nodes[r].view != 0 || plan_reads(graph, r, p->hold[r])) {
            continue;
        }
        ok = ggml_gallocr_plan_not(galloc, "result", graph->nodes[r]);
    }
    if (n_moved > 0) {
        memset(p->moved, 0, p->n_nodes + p->n_leafs);
    }
    return ok;
}

static bool ggml_gallocr_reserve_n_impl(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, bool no_alloc) {
    size_t min_hash_size = graph->n_nodes + graph->n_leafs;
    // add 25% margin to avoid hash collisions
    min_hash_size += min_hash_size / 4;

    // initialize hash table
    if (galloc->hash_set.size < min_hash_size) {
        ggml_hash_set_free(&galloc->hash_set);
        galloc->hash_set = ggml_hash_set_new(min_hash_size);
        GGML_ASSERT(galloc->hash_set.keys != NULL);

        free(galloc->hash_values);
        galloc->hash_values = calloc(galloc->hash_set.size, sizeof(struct hash_node));
        GGML_ASSERT(galloc->hash_values != NULL);
    }

    const int64_t t_start_us = galloc->trace_plans ? ggml_time_us() : 0;

    // the plan before gave some tensor too little room: give each tensor the larger of both sizes, and room to grow where it grew, if that fits the buffers as they are
    struct gallocr_plan * base = no_alloc || (galloc->pack_nc && nc_pair(graph, node_buffer_ids)) ? NULL : galloc->plan_base;
    for (int i = 0; i < galloc->n_buffers; i++) {
        base = galloc->buffers[i] == NULL ? NULL : base; // released: the graph gets buffers of its own size
    }
    const struct ggml_tensor * small;
    if (base != NULL && !ggml_gallocr_plan_is(galloc, base, graph, node_buffer_ids, leaf_buffer_ids, &small)) {
        base = NULL; // left over from another graph
    }
    int grow = base != NULL ? base->grow : PLAN_GROW_NONE;
    // in a step with more tokens every tensor grows. What fits then says nothing about the next steps, where only the K/V mask does
    const bool more_tokens = base != NULL && ggml_gallocr_more_tokens(galloc, base, graph);
    if (base != NULL && galloc->base_compact && grow < galloc->compact_grow) {
        grow = galloc->compact_grow;
    }
    galloc->base_compact = false;
    galloc->plan_base  = NULL;
    galloc->plan_ready = false;
    for (;; grow++) {
        if (more_tokens && grow == PLAN_GROW_SOME) {
            grow++; // a little more for all of them would take the room of the mask
        }
        galloc->size_base = grow < PLAN_GROW_NONE ? base : NULL;
        galloc->size_grow = grow < PLAN_GROW_NONE ? plan_grow[grow] : 4;

        // reset allocators
        for (int i = 0; i < galloc->n_buffers; i++) {
            ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
        }

        // allocate in hash table
        ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);

        if (galloc->size_base == NULL || ggml_gallocr_made_in_buffers(galloc)) {
            break;
        }
    }
    galloc->size_base = NULL;
    int grow_next = 0;
    if (base != NULL) {
        base->grow = more_tokens ? base->grow : grow;
        grow_next  = base->grow;
    }

    // set the node_allocs from the hash table
    if (galloc->n_nodes < graph->n_nodes) {
        free(galloc->node_allocs);
        galloc->node_allocs = calloc(graph->n_nodes, sizeof(struct node_alloc));
        GGML_ASSERT(galloc->node_allocs != NULL);
    }
    galloc->n_nodes = graph->n_nodes;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        if (node->view_src || node->data) {
            node_alloc->dst.buffer_id = -1;
            node_alloc->dst.addr = GGML_BUFFER_ADDRESS_INVALID;
            node_alloc->dst.size_max = 0;
        } else {
            struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
            node_alloc->dst.buffer_id = hn->buffer_id;
            node_alloc->dst.addr = hn->addr;
            node_alloc->dst.size_max  = ggml_gallocr_size(galloc, hn, node);
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (!src || src->view_src || src->data) {
                node_alloc->src[j].buffer_id = -1;
                node_alloc->src[j].addr = GGML_BUFFER_ADDRESS_INVALID;
                node_alloc->src[j].size_max = 0;
            } else {
                struct hash_node * hn = ggml_gallocr_hash_get(galloc, src);
                node_alloc->src[j].buffer_id = hn->buffer_id;
                node_alloc->src[j].addr = hn->addr;
                node_alloc->src[j].size_max = ggml_gallocr_size(galloc, hn, src);
            }
        }
    }
    if (galloc->n_leafs < graph->n_leafs) {
        free(galloc->leaf_allocs);
        galloc->leaf_allocs = calloc(graph->n_leafs, sizeof(galloc->leaf_allocs[0]));
        GGML_ASSERT(galloc->leaf_allocs != NULL);
    }
    galloc->n_leafs = graph->n_leafs;
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct hash_node * hn = ggml_gallocr_hash_get(galloc, leaf);
        if (leaf->view_src || leaf->data) {
            galloc->leaf_allocs[i].leaf.buffer_id = -1;
            galloc->leaf_allocs[i].leaf.addr = GGML_BUFFER_ADDRESS_INVALID;
            galloc->leaf_allocs[i].leaf.size_max = 0;
        } else {
            galloc->leaf_allocs[i].leaf.buffer_id = hn->buffer_id;
            galloc->leaf_allocs[i].leaf.addr = hn->addr;
            galloc->leaf_allocs[i].leaf.size_max = ggml_gallocr_size(galloc, hn, leaf);
        }
    }

    galloc->plan_loaded = NULL;
    bool grown = false;

    // reallocate buffers if needed
    for (int i = 0; i < galloc->n_buffers; i++) {
        // if the buffer type is used multiple times, we reuse the same buffer
        for (int j = 0; j < i; j++) {
            if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                galloc->buffers[i] = galloc->buffers[j];
                break;
            }
        }

        // even if there are no tensors allocated in this buffer, we still need to allocate it to initialize views
        bool realloc = galloc->buffers[i] == NULL;
        size_t new_size = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            size_t cur_chunk_size = galloc->buffers[i] ? ggml_vbuffer_chunk_size(galloc->buffers[i], c) : 0;
            size_t new_chunk_size = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
            new_size += new_chunk_size;
            if (new_chunk_size > cur_chunk_size) {
                realloc = true;
            }
        }
        const bool shared = ggml_gallocr_buf_pool_shared(galloc);
        if (realloc && shared && no_alloc) {
            // only measuring, keep the buffer of the other allocators
            realloc = false;
        }
        if (realloc) {
#ifndef NDEBUG
            {
                size_t cur_size = galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0;
                if (cur_size > 0) {
                    GGML_LOG_DEBUG("%s: reallocating %s buffer from size %.02f MiB to %.02f MiB\n",
                        __func__, ggml_backend_buft_name(galloc->bufts[i]), cur_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
                }
            }
#endif
            // a shared buffer keeps the size of every chunk, the other allocators may need it
            // free the old buffer first, so that growing it does not need room for both
            size_t prev_sizes[GGML_VBUFFER_MAX_CHUNKS] = { 0 };
            if (shared && galloc->buffers[i] != NULL) {
                for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
                    prev_sizes[c] = ggml_vbuffer_chunk_size(galloc->buffers[i], c);
                }
            }
            grown = grown || galloc->buffers[i] != NULL;
            if (galloc->trace_plans && !no_alloc) {
                GGML_LOG_INFO("ggml_gallocr: %s compute buffer %.2f -> %.2f MiB for %d nodes\n", ggml_backend_buft_name(galloc->bufts[i]),
                    galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i])/1048576.0 : 0.0, new_size/1048576.0, graph->n_nodes);
            }
            ggml_vbuffer_free(galloc->buffers[i]);
            galloc->buffers[i] = NULL;
            galloc->generation++;
            // the tensors allocated in the old buffer are no longer valid
            galloc->pool->gen++;
            if (!no_alloc) {
                galloc->buffers[i] = ggml_vbuffer_alloc(galloc->bufts[i], galloc->buf_tallocs[i], shared ? prev_sizes : NULL, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                if (galloc->buffers[i] == NULL) {
                    GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(galloc->bufts[i]), new_size);
                    // the assignments point into the freed buffer: the next ggml_gallocr_alloc_graph must reserve again instead of using them
                    galloc->n_nodes = 0;
                    galloc->n_leafs = 0;
                    return false;
                }
            }
        }
    }

    if (galloc->plan_one != NULL && galloc->plan_one->reserved) {
        ggml_gallocr_plan_free(galloc->plan_spare);
        galloc->plan_spare = galloc->plan_one;
    } else {
        ggml_gallocr_plan_free(galloc->plan_one);
    }
    galloc->plan_one = NULL;
    if (galloc->check_graph && !ggml_gallocr_keeps_plans(galloc)) { // also while the kept plans are paused
        galloc->plan_one = ggml_gallocr_plan_make(galloc, graph, node_buffer_ids, leaf_buffer_ids, 0);
        if (galloc->plan_one != NULL) {
            ggml_gallocr_plan_set_hold(galloc->plan_one);
        } else if (galloc->trace_plans) {
            GGML_LOG_INFO("ggml_gallocr: the plan of %d nodes is not checked, the graph hangs on a tensor without memory\n", graph->n_nodes);
        }
    }
    if (ggml_gallocr_keeps_plans(galloc) && !no_alloc) {
        if (grow == PLAN_GROW_NONE) {
            grow_next = grown ? PLAN_GROW_NONE : 0; // planned without the room of the plans before
        }
        ggml_gallocr_plan_save(galloc, graph, node_buffer_ids, leaf_buffer_ids, base != NULL ? grow_next : 0);
        // the larger buffers can have room for more in the other plans; they were made as large as this one needs
        for (int i = 0; i < GGML_GALLOCR_MAX_PLANS && grown; i++) {
            if (galloc->plans[i] != NULL && galloc->plans[i] != galloc->plan_loaded) {
                galloc->plans[i]->grow = 0;
            }
        }
    }
    if (galloc->trace_plans && !no_alloc) {
        const int64_t t_us = ggml_time_us() - t_start_us;
        galloc->n_made++;
        galloc->t_made_us += t_us;
        GGML_LOG_INFO("ggml_gallocr: plan made: %d nodes, %.2f ms, growth %d%s\n", graph->n_nodes, t_us/1000.0, base != NULL ? grow : -1, more_tokens ? " (more tokens)" : "");
    }

    return true;
}

// the plan is dropped afterwards: the buffers may be smaller than it
void ggml_gallocr_measure_n(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, size_t * sizes) {
    size_t min_hash_size = graph->n_nodes + graph->n_leafs;
    min_hash_size += min_hash_size / 4;
    if (galloc->hash_set.size < min_hash_size) {
        ggml_hash_set_free(&galloc->hash_set);
        galloc->hash_set = ggml_hash_set_new(min_hash_size);
        GGML_ASSERT(galloc->hash_set.keys != NULL);

        free(galloc->hash_values);
        galloc->hash_values = calloc(galloc->hash_set.size, sizeof(struct hash_node));
        GGML_ASSERT(galloc->hash_values != NULL);
    }
    for (int i = 0; i < galloc->n_buffers; i++) {
        ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
    }
    ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            sizes[i] += galloc->buf_tallocs[i]->chunks[c]->max_size;
        }
    }
    galloc->n_nodes = 0;
    galloc->n_leafs = 0;
    galloc->plan_loaded = NULL;
    galloc->plan_ready  = false;
}

void ggml_gallocr_reserve_n_size(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, size_t * sizes) {
    GGML_ASSERT(ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ true));
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            sizes[i] += galloc->buf_tallocs[i]->chunks[c]->max_size;
        }
    }
}

bool ggml_gallocr_reserve_n(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    return ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ false);
}

bool ggml_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph *graph) {
    return ggml_gallocr_reserve_n(galloc, graph, NULL, NULL);
}

static void ggml_gallocr_init_tensor(ggml_gallocr_t galloc, struct ggml_tensor * tensor, struct tensor_alloc * tensor_alloc) {
    int buffer_id = tensor_alloc->buffer_id;
    assert(tensor->data || tensor->view_src || ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);

    if (tensor->view_src != NULL) {
        if (tensor->buffer == NULL) {
            assert(tensor_alloc->addr.offset == SIZE_MAX);
            if (tensor->view_src->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
            ggml_backend_view_init(tensor);
        }
    } else {
        if (tensor->data == NULL) {
            assert(tensor_alloc->addr.offset != SIZE_MAX);
            assert(ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);
            ggml_vbuffer_tensor_alloc(galloc->buffers[buffer_id], tensor, tensor_alloc->addr);
        } else {
            if (tensor->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
        }
    }
}

static bool ggml_gallocr_node_needs_realloc(ggml_gallocr_t galloc, struct ggml_tensor * node, struct tensor_alloc * talloc) {
    size_t node_size = 0;
    if (!node->data && !node->view_src) {
        // If we previously had data but don't now then reallocate
        if (talloc->buffer_id < 0) {
            return false;
        }
        node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[talloc->buffer_id], node);
    }
    return talloc->size_max >= node_size;
}

// GGML_ALLOC_CHECK_CHUNKS=trace: log each plan that the chunk check below sends back to a reserve
static bool ggml_gallocr_trace_chunks(void) {
    static int trace = -1;
    ggml_critical_section_start();
    if (trace < 0) {
        const char * s = getenv("GGML_ALLOC_CHECK_CHUNKS");
        trace = s != NULL && strcmp(s, "trace") == 0;
    }
    const bool on = trace != 0;
    ggml_critical_section_end();
    return on;
}

// an allocator that shares the buffers can release them (ggml_gallocr_release), after which a smaller plan allocates them again:
// every planned chunk must still exist and be large enough before the offsets of the plan are used again
static bool ggml_gallocr_chunks_lost(ggml_gallocr_t galloc) {
    for (int i = 0; i < galloc->n_buffers; i++) {
        // buf_tallocs hold the plan made last, which is not plan_one after ggml_gallocr_use_spare_plan
        const size_t * planned = galloc->plan_one != NULL ? galloc->plan_one->chunk_sizes + i*GGML_VBUFFER_MAX_CHUNKS : NULL;
        const int n_chunks = planned != NULL ? GGML_VBUFFER_MAX_CHUNKS : galloc->buf_tallocs[i]->n_chunks;
        for (int c = 0; c < n_chunks; c++) {
            const size_t need = planned != NULL ? planned[c] : ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
            if (planned != NULL && need == 0) {
                continue;
            }
            const size_t have = ggml_vbuffer_chunk_size(galloc->buffers[i], c);
            if (galloc->buffers[i]->chunks[c] == NULL || need > have) {
                if (ggml_gallocr_trace_chunks()) {
                    GGML_LOG_INFO("%s: replan %s chunk %d: have %zu need %zu bytes\n",
                        __func__, ggml_backend_buft_name(galloc->bufts[i]), c, have, need);
                }
                return true;
            }
        }
    }
    return false;
}

static bool ggml_gallocr_needs_realloc(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    galloc->other_graph = false;
    // an allocator that shares the buffers frees a buffer before it grows it, and leaves it freed if the growth fails
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] == NULL) {
            return true;
        }
    }
    if (ggml_gallocr_chunks_lost(galloc)) {
        return true;
    }

    if (galloc->trace_plans && (galloc->n_nodes != graph->n_nodes || galloc->n_leafs != graph->n_leafs)) {
        GGML_LOG_INFO("ggml_gallocr: new plan, %d nodes: %d nodes before\n", graph->n_nodes, galloc->n_nodes);
    }

    if (galloc->n_nodes != graph->n_nodes) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of nodes\n", __func__);
#endif
        return true;
    }

    if (galloc->n_leafs != graph->n_leafs) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of leafs\n", __func__);
#endif
        return true;
    }

    // as many nodes and enough room are not enough: a graph with other sources can read a tensor after the plan gave its memory away
    if (galloc->plan_one != NULL && !ggml_gallocr_plan_holds(galloc, galloc->plan_one, graph)) {
        galloc->other_graph = true;
        if (galloc->trace_plans) {
            GGML_LOG_INFO("ggml_gallocr: new plan, %d nodes: another graph, %s\n", graph->n_nodes, galloc->trace_not);
        }
        return true;
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];

        if (!ggml_gallocr_node_needs_realloc(galloc, node, &node_alloc->dst)) {
            if (galloc->trace_plans) {
                GGML_LOG_INFO("ggml_gallocr: new plan, %d nodes: too little room for %s (%zu)\n", graph->n_nodes, node->name, node_alloc->dst.size_max);
            }
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: node %s is not valid\n", __func__, node->name);
#endif
            return true;
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            if (!ggml_gallocr_node_needs_realloc(galloc, src, &node_alloc->src[j])) {
                if (galloc->trace_plans) {
                    GGML_LOG_INFO("ggml_gallocr: new plan, %d nodes: too little room for source %s (%zu)\n", graph->n_nodes, src->name, node_alloc->src[j].size_max);
                }
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: src %d (%s) of node %s is not valid\n", __func__, j, src->name, node->name);
#endif
                return true;
            }
        }
    }

    return false;
}

void ggml_gallocr_keep_reserved_plan(ggml_gallocr_t galloc) {
    ggml_gallocr_plan_free(galloc->plan_spare);
    galloc->plan_spare = NULL;
    if (galloc->plan_one != NULL) {
        galloc->plan_one->reserved = galloc->keep_reserved;
    }
}

bool ggml_gallocr_use_spare_plan(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    struct gallocr_plan * p = galloc->plan_spare;
    if (p == NULL || ggml_gallocr_keeps_plans(galloc) || p->n_nodes != graph->n_nodes || p->n_leafs != graph->n_leafs ||
            !ggml_gallocr_plan_in_buffers(galloc, p)) {
        return false;
    }
    for (int i = 0; i < graph->n_leafs; i++) {
        if (galloc->bufts[p->leafs[i].want_id] != galloc->bufts[get_node_buffer_id(leaf_buffer_ids, i)]) {
            return false;
        }
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        if (galloc->bufts[p->nodes[i].want_id] != galloc->bufts[get_node_buffer_id(node_buffer_ids, i)]) {
            return false;
        }
    }

    struct gallocr_plan * one = galloc->plan_one;
    const bool other_graph = galloc->other_graph;
    galloc->plan_one = p;
    ggml_gallocr_plan_load(galloc, p);
    galloc->plan_loaded = NULL; // only for the plans of GGML_ALLOC_PLANS
    if (ggml_gallocr_needs_realloc(galloc, graph)) {
        galloc->plan_one    = one;
        galloc->other_graph = other_graph;
        galloc->n_nodes     = 0; // neither plan fits: the caller reserves
        galloc->n_leafs     = 0;
        return false;
    }
    galloc->plan_spare = one;
    if (galloc->trace_plans) {
        GGML_LOG_INFO("ggml_gallocr: spare plan used, %d nodes\n", graph->n_nodes);
    }
    return true;
}

bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    bool planned = galloc->plan_ready;
    galloc->plan_ready = false;
    if (!planned && ggml_gallocr_keeps_plans(galloc) && galloc->n_buffers == 1) {
        bool moved;
        planned = ggml_gallocr_use_plan(galloc, graph, NULL, NULL, &moved) || ggml_gallocr_reserve(galloc, graph);
        galloc->plan_ready = false;
        if (!planned) {
            return false;
        }
    }
    if (!planned && ggml_gallocr_needs_realloc(galloc, graph)) {
        if (galloc->n_buffers == 1) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: reallocating buffers automatically\n", __func__);
#endif
            if (!ggml_gallocr_reserve(galloc, graph)) {
                return false;
            }
        } else {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: cannot reallocate multi buffer graph automatically, call reserve\n", __func__);
#endif
            return false;
        }
    }

    // reset buffers
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] != NULL) {
            ggml_vbuffer_reset(galloc->buffers[i]);
            if (ggml_gallocr_buf_pool_shared(galloc) && ggml_vbuffer_has_reset(galloc->buffers[i])) {
                // the reset also freed the state of the tensors of the other allocators
                galloc->pool->gen++;
            }
        }
    }
    galloc->alloc_gen = galloc->pool->gen;

    // allocate the graph tensors from the previous assignments
    // leafs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct leaf_alloc * leaf_alloc = &galloc->leaf_allocs[i];
        ggml_gallocr_init_tensor(galloc, leaf, &leaf_alloc->leaf);
    }
    // nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            ggml_gallocr_init_tensor(galloc, src, &node_alloc->src[j]);
        }
        ggml_gallocr_init_tensor(galloc, node, &node_alloc->dst);
    }

    return true;
}

uint64_t ggml_gallocr_get_generation(ggml_gallocr_t galloc) {
    // pool->gen: another allocator of a shared pool replaced or reset a buffer
    return galloc->generation + galloc->pool->gen;
}

// a host buffer the allocator keeps across ggml_gallocr_release: the plain CPU type or a device's pinned host type (CUDA_Host).
// freeing it returns no device memory, and on CUDA a free + re-pin costs tens of ms per call (cudaFreeHost / cudaMallocHost)
// in the gaps of a layer-major prompt. A unified-memory device type (Metal) is neither, so it is still released.
// GGML_GALLOCR_RELEASE_HOST=1 releases these too (the previous behaviour)
static bool ggml_gallocr_keeps_on_release(ggml_backend_buffer_type_t buft) {
    static int release_host = -1;
    if (release_host < 0) {
        const char * s = getenv("GGML_GALLOCR_RELEASE_HOST");
        release_host = s != NULL && atoi(s) != 0;
    }
    if (release_host || buft == NULL) {
        return false;
    }
    if (buft == ggml_backend_cpu_buffer_type()) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return dev != NULL && ggml_backend_dev_host_buffer_type(dev) == buft;
}

void ggml_gallocr_release(ggml_gallocr_t galloc) {
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (ggml_gallocr_keeps_on_release(galloc->bufts[i])) {
            continue; // kept: the next reserve reuses it while it is large enough
        }
        bool freed = false;
        for (int j = 0; j < i; j++) {
            if (galloc->buffers[j] == galloc->buffers[i]) {
                freed = true;
                break;
            }
        }
        if (!freed) {
            ggml_vbuffer_free(galloc->buffers[i]);
        }
    }
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (!ggml_gallocr_keeps_on_release(galloc->bufts[i])) {
            galloc->buffers[i] = NULL;
        }
    }
    galloc->generation++;
    // the graphs of the allocators that share the buffers are no longer allocated either
    galloc->pool->gen++;
    // the assignments point into the freed buffers: the next ggml_gallocr_alloc_graph must reserve again
    galloc->n_nodes = 0;
    galloc->n_leafs = 0;
    galloc->plan_loaded = NULL;
    galloc->plan_ready  = false;
}

bool ggml_gallocr_alloc_released(ggml_gallocr_t galloc, int buffer_id, size_t size) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);
    if (size == 0 || galloc->buffers[buffer_id] != NULL || galloc->buf_tallocs[buffer_id]->n_chunks > 1) {
        return false;
    }
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (i != buffer_id && galloc->bufts[i] == galloc->bufts[buffer_id]) {
            return false; // the buffer type is used twice: keep the plain release
        }
    }
    if (size > ggml_backend_buft_get_max_size(galloc->bufts[buffer_id])) {
        return false;
    }
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return false;
    }
    buf->chunks[0] = ggml_backend_buft_alloc_buffer(galloc->bufts[buffer_id], size);
    if (buf->chunks[0] == NULL) {
        free(buf);
        return false;
    }
    ggml_backend_buffer_set_usage(buf->chunks[0], GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    galloc->buffers[buffer_id] = buf;
    galloc->generation++;
    // no plan points into the new buffer: the next ggml_gallocr_alloc_graph reserves again (and keeps it while the graph fits)
    galloc->n_nodes = 0;
    galloc->n_leafs = 0;
    galloc->plan_loaded = NULL;
    galloc->plan_ready  = false;
    return true;
}

size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);

    if (galloc->buffers[buffer_id] == NULL) {
        return 0;
    }

    for (int i = 0; i < buffer_id; i++) {
        if (galloc->buffers[i] == galloc->buffers[buffer_id]) {
            // this buffer is the same as a previous one due to the same buffer type being used multiple times
            // only return the buffer size the first time it appears to avoid double counting
            return 0;
        }
    }

    return ggml_vbuffer_size(galloc->buffers[buffer_id]);
}

// utils

static struct ggml_tensor ** ggml_backend_alloc_ctx_tensors_from_buft_collect(
        struct ggml_context * ctx, int * n_tensors) {
    int n = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        n++;
    }
    *n_tensors = n;
    if (n == 0) {
        return NULL;
    }

    struct ggml_tensor ** tensors = (struct ggml_tensor **) malloc(n * sizeof(struct ggml_tensor *));
    if (tensors == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, n * sizeof(struct ggml_tensor *));
        return NULL;
    }
    int i = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        tensors[i++] = t;
    }
    return tensors;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct ggml_tensor ** tensors = ggml_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return NULL;
    }

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer_n(buft, tensors, n_tensors);
    free(tensors);
    return buffer;
}

size_t ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct ggml_tensor ** tensors = ggml_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return 0;
    }

    size_t nbytes_total = ggml_backend_buft_get_alloc_size_n(buft, tensors, n_tensors);
    free(tensors);
    return nbytes_total;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend) {
    return ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
}
