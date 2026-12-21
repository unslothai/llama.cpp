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

// ops that return true for this function must not use restrict pointers for their backend implementations
bool ggml_op_can_inplace(enum ggml_op op) {
    switch (op) {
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

static struct vbuffer * ggml_vbuffer_alloc(ggml_backend_buffer_type_t buft, const struct ggml_dyn_tallocr * talloc, enum ggml_backend_buffer_usage usage) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }

    for (int n = 0; n < talloc->n_chunks; n++) {
        size_t chunk_size = talloc->chunks[n]->max_size;
        buf->chunks[n] = ggml_backend_buft_alloc_buffer(buft, chunk_size);
        if (buf->chunks[n] == NULL) {
            ggml_vbuffer_free(buf);
            return NULL;
        }
        ggml_backend_buffer_set_usage(buf->chunks[n], usage);
    }
    return buf;
}

// like ggml_vbuffer_alloc, each chunk at least min_sizes[n] bytes (a shared buffer keeps the chunks the other allocators need)
static struct vbuffer * ggml_vbuffer_alloc_min(ggml_backend_buffer_type_t buft, const struct ggml_dyn_tallocr * talloc, const size_t * min_sizes, enum ggml_backend_buffer_usage usage) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }

    for (int n = 0; n < GGML_VBUFFER_MAX_CHUNKS; n++) {
        size_t chunk_size = n < talloc->n_chunks ? talloc->chunks[n]->max_size : 0;
        if (min_sizes[n] > chunk_size) {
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

static bool ggml_vbuffer_has_reset(struct vbuffer * buf) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        if (buf->chunks[i]->iface.reset != NULL) {
            return true;
        }
    }
    return false;
}


/////////////////////////////////////

// graph allocator

struct hash_node {
    int n_children;
    int n_views;
    int buffer_id;
    struct buffer_address addr;
    bool allocated;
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

// the compute buffers of the allocators that share them, see ggml_gallocr_new_child
struct ggml_gallocr_buf_pool {
    struct vbuffer ** buffers; // [n_buffers], the buffers array of every allocator of the pool
    int n_users;
    bool shared; // an allocator joined the pool once: a peer may have freed or resized its buffers
    uint64_t gen; // incremented whenever a buffer is replaced, released, or reset with state loss
};

static struct ggml_gallocr_buf_pool * ggml_gallocr_buf_pool_new(struct vbuffer ** buffers) {
    struct ggml_gallocr_buf_pool * pool = (struct ggml_gallocr_buf_pool *)calloc(1, sizeof(struct ggml_gallocr_buf_pool));
    GGML_ASSERT(pool != NULL);
    pool->buffers = buffers;
    pool->n_users = 1;
    pool->shared  = false;
    pool->gen     = 0;
    return pool;
}

// false if other allocators still use the pool; the last user frees the buffers and their array itself
static bool ggml_gallocr_buf_pool_detach(struct ggml_gallocr_buf_pool * pool) {
    if (--pool->n_users > 0) {
        return true;
    }
    free(pool);
    return false;
}

struct ggml_gallocr {
    ggml_backend_buffer_type_t * bufts; // [n_buffers]
    struct vbuffer ** buffers; // [n_buffers]
    struct ggml_gallocr_buf_pool * pool; // buffers is pool->buffers
    uint64_t alloc_gen; // pool->gen when the last graph was allocated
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
    galloc->bufts = calloc(n_bufs, sizeof(ggml_backend_buffer_type_t));
    GGML_ASSERT(galloc->bufts != NULL);

    galloc->buffers = calloc(n_bufs, sizeof(struct vbuffer *));
    GGML_ASSERT(galloc->buffers != NULL);
    galloc->pool = ggml_gallocr_buf_pool_new(galloc->buffers);
    galloc->alloc_gen = UINT64_MAX;

    galloc->buf_tallocs = calloc(n_bufs, sizeof(struct ggml_dyn_tallocr *));
    GGML_ASSERT(galloc->buf_tallocs != NULL);

    galloc->view_parent_reuse = calloc(n_bufs, sizeof(bool));
    GGML_ASSERT(galloc->view_parent_reuse != NULL);

    for (int i = 0; i < n_bufs; i++) {
        galloc->bufts[i] = bufts[i];
        galloc->buffers[i] = NULL;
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

    // nothing is allocated yet: drop the own pool and join the one of the parent
    const bool own_pool_used = ggml_gallocr_buf_pool_detach(galloc->pool);
    GGML_ASSERT(!own_pool_used);
    free(galloc->buffers);

    galloc->pool = parent->pool;
    galloc->pool->n_users++;
    galloc->pool->shared = true;
    galloc->buffers = galloc->pool->buffers;

    return galloc;
}

bool ggml_gallocr_buf_pool_shared(ggml_gallocr_t galloc) {
    return galloc->pool->n_users > 1;
}

bool ggml_gallocr_can_reuse(ggml_gallocr_t galloc) {
    return galloc->alloc_gen == galloc->pool->gen;
}

void ggml_gallocr_free(ggml_gallocr_t galloc) {
    if (galloc == NULL) {
        return;
    }

    if (galloc->pool != NULL && ggml_gallocr_buf_pool_detach(galloc->pool)) {
        // the other allocators of the pool keep its buffers
        galloc->buffers = NULL;
    }

    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers != NULL) {
            // skip if already freed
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
    free(galloc->buffers);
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

    size_t parent_size = ggml_backend_buft_get_alloc_size(galloc->bufts[p_hn->buffer_id], parent);
    size_t node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);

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
                if (p_hn->n_children == 1 && p_hn->n_views == 0) {
                    if (ggml_impl_is_view(parent)) {
                        struct ggml_tensor * view_src = parent->view_src;
                        struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                        if (view_src_hn->n_views == 1 && view_src_hn->n_children == 0 && parent->view_offs == 0 &&
                            ggml_gallocr_view_parent_reuse(galloc, view_src_hn->buffer_id)) {
                            AT_PRINTF("reusing view parent %s (%s) for %s\n", parent->name, view_src->name, node->name);
                            hn->buffer_id = view_src_hn->buffer_id;
                            hn->addr = view_src_hn->addr;
                            view_src_hn->allocated = false; // avoid freeing the parent
                            ggml_gallocr_free_extra_space(galloc, node, view_src);
                            return;
                        }
                    } else {
                        AT_PRINTF("reusing parent %s for %s\n", parent->name, node->name);
                        hn->buffer_id = p_hn->buffer_id;
                        hn->addr = p_hn->addr;
                        p_hn->allocated = false; // avoid freeing the parent
                        ggml_gallocr_free_extra_space(galloc, node, parent);
                        return;
                    }
                }
            }
        }
        // allocate tensor from the buffer
        struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
        ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
        size_t size = ggml_backend_buft_get_alloc_size(buft, node);
        hn->buffer_id = buffer_id;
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
    ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
    size_t size = ggml_backend_buft_get_alloc_size(buft, node);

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

// reallocates buffer i of an allocator whose pool other allocators share
static bool ggml_gallocr_realloc_shared(ggml_gallocr_t galloc, int i, size_t new_size) {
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
    if (galloc->buffers[i] != NULL) {
        for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
            prev_sizes[c] = ggml_vbuffer_chunk_size(galloc->buffers[i], c);
        }
    }
    ggml_vbuffer_free(galloc->buffers[i]);
    galloc->buffers[i] = NULL;
    galloc->generation++;
    galloc->pool->gen++;
    galloc->buffers[i] = ggml_vbuffer_alloc_min(galloc->bufts[i], galloc->buf_tallocs[i], prev_sizes, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    if (galloc->buffers[i] == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(galloc->bufts[i]), new_size);
        // the assignments point into the freed buffer: the next ggml_gallocr_alloc_graph must reserve again instead of using them
        galloc->n_nodes = 0;
        galloc->n_leafs = 0;
        return false;
    }
    return true;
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

    // reset allocators
    for (int i = 0; i < galloc->n_buffers; i++) {
        ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
    }

    // allocate in hash table
    ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);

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
            node_alloc->dst.size_max  = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);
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
                node_alloc->src[j].size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], src);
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
            galloc->leaf_allocs[i].leaf.size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], leaf);
        }
    }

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
            if (galloc->pool->shared && galloc->buffers[i] != NULL && galloc->buffers[i]->chunks[c] == NULL) {
                // a peer of the shared pool left fewer chunks
                realloc = true;
            }
        }
        if (realloc && ggml_gallocr_buf_pool_shared(galloc)) {
            // only measuring: keep the buffer of the other allocators
            if (!no_alloc && !ggml_gallocr_realloc_shared(galloc, i, new_size)) {
                return false;
            }
            continue;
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
            ggml_vbuffer_free(galloc->buffers[i]);
            galloc->generation++;
            galloc->pool->gen++;
            if (no_alloc) {
                galloc->buffers[i] = NULL;
            } else {
                galloc->buffers[i] = ggml_vbuffer_alloc(galloc->bufts[i], galloc->buf_tallocs[i], GGML_BACKEND_BUFFER_USAGE_COMPUTE);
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

    if (no_alloc && ggml_gallocr_buf_pool_shared(galloc)) {
        // measurement did not grow the shared buffers: drop the plan so alloc_graph never uses oversized offsets
        galloc->n_nodes = 0;
        galloc->n_leafs = 0;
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

// a shared allocator can have its buffers freed (e.g. ggml_gallocr_release / lm_release) or reallocated
// smaller by a peer: verify every planned chunk still exists and fits before reusing node_allocs offsets
static bool ggml_gallocr_shared_chunks_lost(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] == NULL) {
            return true;
        }
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            const size_t need = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
            const size_t have = ggml_vbuffer_chunk_size(galloc->buffers[i], c);
            if (galloc->buffers[i]->chunks[c] == NULL || need > have) {
                if (ggml_gallocr_trace_chunks()) {
                    GGML_LOG_INFO("%s: replan %s chunk %d: have %zu need %zu bytes, %d nodes\n",
                        __func__, ggml_backend_buft_name(galloc->bufts[i]), c, have, need, graph->n_nodes);
                }
                return true;
            }
        }
    }
    return false;
}

static bool ggml_gallocr_needs_realloc(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (galloc->pool->shared && ggml_gallocr_shared_chunks_lost(galloc, graph)) {
        return true;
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

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];

        if (!ggml_gallocr_node_needs_realloc(galloc, node, &node_alloc->dst)) {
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
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: src %d (%s) of node %s is not valid\n", __func__, j, src->name, node->name);
#endif
                return true;
            }
        }
    }

    return false;
}

bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (ggml_gallocr_needs_realloc(galloc, graph)) {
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
    // the generation of the buffers, which the other allocators of a shared pool change too
    // (equal to galloc->generation while the pool has never been shared)
    if (galloc->pool != NULL) {
        return galloc->pool->gen;
    }
    return galloc->generation;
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
    galloc->pool->gen++;
    // the assignments point into the freed buffers: the next ggml_gallocr_alloc_graph must reserve again
    galloc->n_nodes = 0;
    galloc->n_leafs = 0;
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
