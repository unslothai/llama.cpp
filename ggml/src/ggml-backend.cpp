// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-ext-impl.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

// shared planning logic for allocating a list of tensors into one or more buffers of the given type
struct ggml_backend_buft_alloc_buffer_n_plan_item {
    size_t size;  // total bytes for this buffer
    int    first; // first tensor index (inclusive)
    int    last;  // last tensor index (exclusive)
};

using ggml_backend_buft_alloc_buffer_n_plan_t = std::vector<ggml_backend_buft_alloc_buffer_n_plan_item>;

static ggml_backend_buft_alloc_buffer_n_plan_t ggml_backend_buft_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_buft_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = ggml_backend_buft_get_max_size(buft);

    size_t cur_buf_size = 0;
    int    first        = 0;

    for (int i = 0; i < n_tensors; i++) {
        size_t this_size = 0;
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        // flush the current buffer if adding this tensor would exceed max_size
        if (this_size > 0 && cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            plan.push_back({ cur_buf_size, first, i });
            cur_buf_size = this_size;
            first        = i;
        } else {
            cur_buf_size += this_size;
        }
    }

    if (cur_buf_size > 0) {
        plan.push_back({ cur_buf_size, first, n_tensors });
    }

    return plan;
}

// default implementation of alloc_buffer_n
// allocates tensors from a list into one or more buffers of the given type
static ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        // allocate tensors in the current buffer
        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    // view of a pre-allocated tensor
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

// default implementation of get_alloc_size_n
// returns the total size that alloc_buffer_n_default would allocate for the given tensors
static size_t ggml_backend_buft_get_alloc_size_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        total += item.size;
    }
    return total;
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.alloc_buffer_n) {
        return buft->iface.alloc_buffer_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_alloc_buffer_n_default(buft, tensors, n_tensors);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

size_t ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.get_alloc_size_n) {
        return buft->iface.get_alloc_size_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_get_alloc_size_n_default(buft, tensors, n_tensors);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    if (ggml_ext_active()) {
        ggml_ext_backend_free(backend);
    }
    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

template <typename cb_get_buffer>
static void ggml_backend_tensor_buft_groups(size_t n_tensors, cb_get_buffer && get_buffer, std::vector<std::vector<size_t>> & groups) {
    std::unordered_map<ggml_backend_buffer_type_t, size_t> buft_idx;
    groups.clear();
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t buf = get_buffer(i);
        auto it = buft_idx.find(buf->buft);
        if (it == buft_idx.end()) {
            buft_idx[buf->buft] = groups.size();
            groups.emplace_back();
        }
        groups[buft_idx[buf->buft]].push_back(i);
    }
}

static bool ggml_backend_tensor_batch_is_2d(
        const struct ggml_tensor * const * tensors,
        const size_t * offsets,
        const size_t * sizes,
        const size_t * data_offsets,
        size_t n_tensors,
        size_t * base_offset,
        size_t * size,
        size_t * stride_tensor,
        size_t * stride_data) {
    if (n_tensors <= 1) {
        return false;
    }

    const struct ggml_tensor * tensor = tensors[0];
    const size_t size0 = sizes[0];

    if (size0 == 0 || offsets[1] < offsets[0] || data_offsets[1] < data_offsets[0]) {
        return false;
    }

    const size_t stride_tensor0 = offsets[1] - offsets[0];
    const size_t stride_data0   = data_offsets[1] - data_offsets[0];

    for (size_t i = 1; i < n_tensors; i++) {
        if (tensors[i] != tensor || sizes[i] != size0) {
            return false;
        }
        if (offsets[i] != offsets[0] + i*stride_tensor0 || data_offsets[i] != data_offsets[0] + i*stride_data0) {
            return false;
        }
    }

    *base_offset   = offsets[0];
    *size          = size0;
    *stride_tensor = stride_tensor0;
    *stride_data   = stride_data0;

    return true;
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set_n(struct ggml_tensor * const * tensors, const void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<const void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (const char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor write out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.set_tensor_n != NULL) {
        buf->iface.set_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_set_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_set_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_set(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_get_n(const struct ggml_tensor * const * tensors, void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor read out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.get_tensor_n != NULL) {
        buf->iface.get_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_get_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_get_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_get(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (buf->iface.memset_tensor == NULL) {
        GGML_ASSERT(buf->iface.set_tensor != NULL && "memset not implemented by backend buffer");

        // fallback: write the value in chunks with set_tensor
        const std::vector<uint8_t> chunk(std::min(size, (size_t) 1024*1024), value);
        for (size_t chunk_offset = 0; chunk_offset < size; chunk_offset += chunk.size()) {
            ggml_backend_tensor_set(tensor, chunk.data(), offset + chunk_offset, std::min(size - chunk_offset, chunk.size()));
        }
        return;
    }

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    if (ggml_ext_active()) {
        // the scheduler has planned its splits already
        ggml_ext_plan * plan = ggml_ext_plan_find(cgraph);
        if (plan) {
            return ggml_ext_plan_compute(plan, cgraph);
        }
        plan = ggml_ext_plan_create(backend, cgraph, nullptr, false);
        if (plan) {
            enum ggml_status status = ggml_ext_plan_compute(plan, cgraph);
            ggml_ext_plan_free(plan);
            return status;
        }
    }
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_n(const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        GGML_ASSERT(ggml_are_same_layout(srcs[i], dsts[i]) && "cannot copy tensors with different layouts");
    }

    ggml_backend_buffer_t buf = dsts[0]->view_src ? dsts[0]->view_src->buffer : dsts[0]->buffer;
    bool same_buft = true;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        if (dst_buf->buft != buf->buft) {
            same_buft = false;
            break;
        }
    }

    // if cpy_tensor_n returns false, it must not have performed any copies
    if (same_buft && buf->iface.cpy_tensor_n != NULL) {
        if (buf->iface.cpy_tensor_n(buf, srcs, dsts, n_tensors)) {
            return;
        }
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_srcs;
            std::vector<ggml_tensor *> g_dsts;
            g_srcs.reserve(groups[g].size());
            g_dsts.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_srcs.push_back(srcs[i]);
                g_dsts.push_back(dsts[i]);
            }

            ggml_backend_tensor_copy_n(g_srcs.data(), g_dsts.data(), g_srcs.size());
        }
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_tensor_copy(srcs[i], dsts[i]);
    }
}

typedef bool (*ggml_backend_copy_regions_async_t)(ggml_backend_t backend, const struct ggml_backend_copy_region * regions, size_t n_regions);

bool ggml_backend_tensor_copy_regions_async(ggml_backend_t backend, const struct ggml_backend_copy_region * regions, size_t n_regions) {
    GGML_ASSERT(backend);
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : NULL;
    if (reg == NULL) {
        return false;
    }
    auto fn = (ggml_backend_copy_regions_async_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_copy_regions_async");
    return fn != NULL && fn(backend, regions, n_regions);
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    if (ggml_ext_active()) {
        return; // ggml_ext_plan_create does it for the nodes without an extension kernel
    }
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    if (ggml_ext_active()) {
        if (ggml_ext_dev_supports_op(device, op)) {
            return true;
        }
        if (ggml_ext_op_get(op)) {
            return false;
        }
    }
    GGML_ASSERT(device);
    // K/V blocks in a second type (ggml-fa-hot.h): only where the backend says it reads them
    if ((op->op == GGML_OP_FLASH_ATTN_EXT && op->src[8] != NULL) || (op->op == GGML_OP_GET_ROWS && op->src[2] != NULL)) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        if (reg == NULL || ggml_backend_reg_get_proc_address(reg, "ggml_backend_fa_hot") == NULL) {
            return false;
        }
    }
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    // the meta device of a tensor split has no registry
    return reg ? reg->iface.get_name(reg) : "";
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

#ifndef GGML_SCHED_MAX_PREFETCH_DEPTH
#define GGML_SCHED_MAX_PREFETCH_DEPTH 8
#endif

struct ggml_backend_sched_split_input {
    struct ggml_tensor * tensor;
    struct ggml_tensor * copy; // copy of tensor when n_copies == 1, a host weight can have a copy in each split
    bool is_split_copy;        // true if this split owns its own copy (not shared across splits)
    bool requires_copy;        // for split-local copies, true if a computed node in this split reads it
};

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    // kernels registered by the application (ggml-ext.h), NULL if there are none
    struct ggml_ext_plan * ext_plan;
    struct ggml_backend_sched_split_input * inputs;
    int n_inputs;
    int inputs_capacity;
    // Graph identities for the two views on a deferred copy. Reset at every re-split.
    int wait_at;
    uint64_t prefix_uid, suffix_uid;
    // Graph identities for the views of ggml_backend_sched_run_split_sliced. Reset at every re-split.
    struct {
        int s;
        int e;
        uint64_t uid;
    } view_uids[6];
    int n_view_uids;
    // graph view of this split
    struct ggml_cgraph graph;
    // host weight prefetch: index among the prefetched splits of its backend (-1 if none), the copies use staging slot pf_ordinal % depth
    int  pf_ordinal;
    size_t pf_size; // bytes of its weight copies in the slot
    int    pf_last; // last split that reads the slot, the split itself unless pf_hold is set
    // copies issued ahead on the copy queue, else the regular path fills the slot (a callback changed since the graph was allocated)
    bool pf_async;
};

// host weight prefetch state of a backend: the copies live in a staging arena of `depth` slots outside the graph allocator, so they never alias
// depth = 2: even ordinals start at the arena start, odd ones end at its end, so the arena needs the largest sum of two consecutive splits
// slot s: copy queue waits retire[s], fills s, records ready[s]; compute waits ready[s], reads s, records retire[s]
struct ggml_backend_sched_prefetch {
    bool checked;  // eligibility evaluated
    bool eligible; // the backend supports async copies and events
    bool failed;   // initialization or allocation failed, use the regular path

    ggml_backend_t        copy_backend; // second instance on the same device, used only for transfers
    ggml_backend_buffer_t arena;
    size_t                arena_size;
    ggml_backend_event_t  ready [GGML_SCHED_MAX_PREFETCH_DEPTH];
    ggml_backend_event_t  retire[GGML_SCHED_MAX_PREFETCH_DEPTH];
    ggml_backend_event_t  start; // recorded on the backend when a graph computation starts, the copy queue waits for it

    // prefetched splits of the current graph
    int * split_ids;
    int   n_bound;
    int   n_async;
    int   split_ids_capacity;
    size_t need;    // largest split of the current graph (uniform slot size)
    size_t staging; // arena size needed by the current graph

    // progress during graph compute
    int issued;
    int consumed;
    int retired; // splits whose slot was read for the last time, in order: equal to consumed after each split unless slots are held longer
    bool pending; // work was queued on the copy queue since it was last synchronized
};

struct ggml_backend_sched {
    int expert_split;
    bool expert_tried;
    bool expert_pending;
    ggml_backend_t expert_copy;
    ggml_backend_event_t expert_start;
    ggml_backend_event_t expert_done;

    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    // hash_set.size in use: hash_size_full, or hash_size_small (if set) after every reset
    size_t                hash_size_full;
    size_t                hash_size_small;
    int                 * hv_tensor_backend_ids;   // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;        // [hash_set.size][n_backends][n_copies]
    bool                * hv_tensor_requires_copy; // [hash_set.size] decides if input needs to be copied to each split

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;
    // the graph split last copies weights between backends (see ggml_backend_sched_plan_save)
    bool copies_weights;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    ggml_backend_sched_compute_callback callback_compute;
    void * callback_compute_user_data;

    ggml_backend_sched_copy_callback callback_copy;
    void * callback_copy_user_data;

    struct ggml_cgraph * copy_graph;
    ggml_backend_event_t copy_ready;
    int copy_before;
    int split_start;

    ggml_backend_sched_early_readback_callback callback_early_readback;
    void * callback_early_readback_user_data;
    int early_split;
    const struct ggml_tensor * early_weight;
    int early_after;
    const struct ggml_tensor * early_src;
    void * early_dst;
    ggml_backend_event_t early_event;

    ggml_backend_sched_realloc_callback callback_realloc;
    void * callback_realloc_user_data;

    ggml_backend_sched_prefetch_callback callback_prefetch;
    void * callback_prefetch_user_data;

    bool   reuse_weight_copies;
    bool   alloc_limit_on;
    size_t alloc_limit;
    size_t alloc_over;
    size_t alloc_headroom; // free memory the alloc limit leaves; SIZE_MAX: max(pf_headroom, 512 MiB)
    bool   alloc_limit_staging; // the alloc limit also counts the staging arena the graph still allocates (default off)
    size_t alloc_pending;       // the staging bytes a refused graph would still have allocated

    // host weight prefetch [GGML_SCHED_PREFETCH]
    int  pf_mode;      // 0 = off, 1 = CUDA-family backends, 2 = any backend with async copies and events
    int  pf_depth;     // number of staging slots per backend
    int  pf_depth_init; // pf_depth at creation, see ggml_backend_sched_set_prefetch_depth
    bool pf_hold;       // see ggml_backend_sched_set_prefetch_hold
    size_t pf_headroom; // free device memory a reserve must leave with a staging arena, else the prefetch is dropped
    bool pf_active;    // the current graph has prefetched splits
    bool pf_check;     // a staging arena was allocated since the headroom was last checked
    struct ggml_backend_sched_prefetch pf[GGML_SCHED_MAX_BACKENDS];

    char * context_buffer;
    size_t context_buffer_size;
    bool   fit_context;         // the context buffer grows to what each graph needs (GGML_SCHED_FIT_CONTEXT=0: sized for the largest possible graph)

    bool op_offload;

    int debug;

    // graph size of the current and the previous scheduling, used by the realloc callback and for debugging
    // graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int graph_size;
    int prev_graph_size;

    size_t nodes_capacity; // size of node_backend_ids, leaf_backend_ids and their prev_ copies

    int debug_realloc;

    // inputs of the next split read from the backend of the current split before it computes, see ggml_backend_sched_prefetch_inputs
    ggml_backend_event_t prefetch_events[GGML_SCHED_MAX_BACKENDS]; // created on first use, NULL if the backend has no events
    bool                 prefetch_tried [GGML_SCHED_MAX_BACKENDS];

    // backends that take host inputs with set_tensor_async, see ggml_backend_dev_caps
    bool fast_async_host_input[GGML_SCHED_MAX_BACKENDS];

    // see ggml_backend_sched_set_prepare_ahead
    bool                 ahead;
    int                  ahead_backend;     // the device backend, -1 if this scheduler cannot prepare ahead
    ggml_backend_event_t ahead_inputs;      // recorded after the last reads of host inputs
    ggml_backend_event_t ahead_done;        // for ggml_backend_sched_follow
    bool                 ahead_pending;     // host inputs may still be read, ahead_inputs tells when they were
    // both are set when a graph is split: its tensors may be gone when the next one is prepared
    bool                 ahead_dev_input;   // the last graph has an input from the user in device memory
    bool                 ahead_weights;     // the last graph copies weights from host memory while it runs
    int64_t              n_ahead;           // graphs planned and graphs queued without a wait for the device
    int64_t              n_ahead_queued;

    struct ggml_tensor * prefetched[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_prefetched;
    int prefetch_split;     // the split that reads the prefetched inputs
    int prefetch_backend_id; // the backend that copies them
};

static void ggml_backend_sched_free_ext_plans(ggml_backend_sched_t sched) {
    for (int i = 0; ggml_ext_active() && sched != NULL && i < sched->n_splits; i++) {
        ggml_ext_plan_free(sched->splits[i].ext_plan);
        sched->splits[i].ext_plan = NULL;
    }
}

static size_t ggml_backend_sched_ext_size(ggml_backend_sched_t sched, int backend_id) {
    size_t size = 0;
    for (int i = 0; ggml_ext_active() && i < sched->n_splits; i++) {
        if (sched->splits[i].backend_id == backend_id) {
            size += ggml_ext_plan_workspace_size(sched->splits[i].ext_plan);
        }
    }
    return size;
}

// adds the work memory of the extension kernels to the sizes of the compute buffers when it goes out of scope
struct ggml_backend_sched_add_ext_sizes {
    ggml_backend_sched_t sched;
    size_t * sizes;
    ~ggml_backend_sched_add_ext_sizes() {
        for (int b = 0; b < sched->n_backends; b++) {
            sizes[b] += ggml_backend_sched_ext_size(sched, b);
        }
    }
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_backend_sched_split_input *) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_backend_sched_split_input));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_backend_sched_split_input));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    split->inputs_capacity = new_cap;
}

static struct ggml_tensor * ggml_backend_sched_split_input_copy(ggml_backend_sched_t sched, const struct ggml_backend_sched_split * split, int i) {
    if (sched->n_copies == 1) {
        return split->inputs[i].copy;
    }
    return tensor_copy(split->inputs[i].tensor, split->backend_id, sched->cur_copy);
}

static bool ggml_backend_sched_split_input_requires_copy(ggml_backend_sched_t sched, const struct ggml_backend_sched_split_input * split_input) {
    if (split_input->is_split_copy) {
        return split_input->requires_copy;
    }
    return sched->hv_tensor_requires_copy[hash_id(split_input->tensor)];
}

static bool ggml_backend_sched_is_host_weight(const struct ggml_tensor * t) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf != NULL &&
        ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(buf);
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j].tensor->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j].tensor)));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                size_t src_id = ggml_hash_find(&sched->hash_set, src);
                int src_backend_id = (src_id != GGML_HASHSET_FULL && ggml_bitset_get(sched->hash_set.used, src_id))
                    ? sched->hv_tensor_backend_ids[src_id] : -1;
                ggml_backend_t src_backend = src_backend_id != -1 ? sched->backends[src_backend_id] : NULL;
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// A large shared attention mask is copied at the first global layer and stays live
// until the last. Place its device copy with the inputs, before short-lived expert
// buffers fragment the arena. This does not move the upload or keep it as an output.
static bool ggml_backend_sched_early_mask(ggml_backend_sched_t sched, ggml_backend_t backend, const ggml_tensor * node) {
    static const bool enabled = [] {
        const char * s = getenv("GGML_SCHED_EARLY_FA_MASK");
        return s && strcmp(s, "1") == 0;
    }();
    if (!enabled || sched->n_backends != 2 || backend != sched->backends[0]) {
        return false;
    }
    const ggml_tensor * mask = node->src[3];
    const ggml_tensor * q = node->src[0];
    if (mask->type != GGML_TYPE_F16 || !(mask->flags & GGML_TENSOR_FLAG_INPUT) ||
            mask->ne[0] < 131072 || mask->ne[0] > 262144 || mask->ne[1] != 896 ||
            mask->ne[2] != 1 || mask->ne[3] != 1 || !ggml_is_contiguous(mask) ||
            q->ne[0] != 512 || q->ne[1] != 896 || q->ne[2] != 16 || q->ne[3] != 1) {
        return false;
    }
    for (int i = 1; i <= 2; ++i) {
        const ggml_tensor * kv = node->src[i];
        if (kv->type != GGML_TYPE_Q8_0 || kv->ne[0] != 512 || kv->ne[1] != mask->ne[0] ||
                kv->ne[2] != 2 || kv->ne[3] != 1) {
            return false;
        }
    }
    ggml_backend_dev_t host = ggml_backend_get_device(sched->backends[1]);
    if (!host || ggml_backend_dev_type(host) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 && ggml_backend_reg_dev_count(reg) == 1;
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// grows node_backend_ids, leaf_backend_ids and their prev_ copies to n entries, the new ones are 0
static void ggml_backend_sched_grow_ids(ggml_backend_sched_t sched, size_t n) {
    if (n <= sched->nodes_capacity) {
        return;
    }
    int ** ids[] = { &sched->node_backend_ids, &sched->leaf_backend_ids, &sched->prev_node_backend_ids, &sched->prev_leaf_backend_ids };
    for (int ** p : ids) {
        *p = (int *) realloc(*p, n * sizeof(int));
        GGML_ASSERT(*p != NULL);
        memset(*p + sched->nodes_capacity, 0, (n - sched->nodes_capacity) * sizeof(int));
    }
    sched->nodes_capacity = n;
}

// makes the context for the split inputs of a graph whose tensors all have a backend. The buffer is sized for this graph: room for
// GGML_SCHED_MAX_SPLIT_INPUTS inputs of a split per node is gigabytes for a large graph, never used, and Windows charges it to commit
static void ggml_backend_sched_init_context(ggml_backend_sched_t sched, const struct ggml_cgraph * graph) {
    ggml_free(sched->ctx);
    sched->ctx = NULL;

    if (sched->fit_context) {
        // each copy made for a split is for a source on another backend, and has a view in the graph copy
        size_t n_tensors = 0;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            const int node_backend_id = tensor_backend_id(node);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src != NULL && tensor_backend_id(src) != node_backend_id && !ggml_backend_sched_buffer_supported(sched, src, node_backend_id)) {
                    n_tensors += sched->n_copies + 1;
                }
            }
        }
        if (sched->n_copies > 1) {
            for (int i = 0; i < graph->n_leafs; i++) {
                n_tensors += (graph->leafs[i]->flags & GGML_TENSOR_FLAG_INPUT) ? sched->n_copies : 0;
            }
        }
        // the scratch tensors and allocation dependencies of the backends, a few per fused node
        n_tensors += 4*(size_t) graph->n_nodes + 1024;

        const size_t size = n_tensors*ggml_tensor_overhead();
        if (size > sched->context_buffer_size) {
            // the previous graph may still use the split inputs in the context buffer
            for (int i = 0; i < sched->n_backends; i++) {
                ggml_backend_synchronize(sched->backends[i]);
            }
            free(sched->context_buffer);
            sched->context_buffer_size = size + size/4;
            sched->context_buffer = (char *) malloc(sched->context_buffer_size);
            GGML_ASSERT(sched->context_buffer != NULL);
        }
    }

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }
}

// SPDX-SnippetEnd

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    ggml_backend_sched_free_ext_plans(sched);
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;
    sched->pf_active = false;

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL) {
            const int view_backend_id = tensor_backend_id(node->view_src);
            if (view_backend_id != -1 && (*cur_backend_id == -1 || !ggml_backend_sched_buffer_supported(sched, node->view_src, *cur_backend_id))) {
                // An in-place result must be written to the original buffer even if the scheduler copies its inputs.
                *cur_backend_id = -1;
                ggml_backend_sched_set_if_supported(sched, node, view_backend_id, cur_backend_id);
                for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
                    if (ggml_backend_sched_buffer_supported(sched, node->view_src, b)) {
                        ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
                    }
                }
                GGML_ASSERT(*cur_backend_id != -1);
                SET_CAUSE(node, "4.vsrc");
            }
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // prepare ahead: an input that the user writes in device memory
    sched->ahead_dev_input = false;
    if (sched->ahead) {
        const auto on_device = [&](struct ggml_tensor * t) {
            const int b = tensor_backend_id(t);
            return (t->flags & GGML_TENSOR_FLAG_INPUT) && t->view_src == NULL &&
                (t->buffer != NULL ? !ggml_backend_buffer_is_host(t->buffer) : b >= 0 && !ggml_backend_buft_is_host(sched->bufts[b]));
        };
        for (int i = 0; i < graph->n_leafs && !sched->ahead_dev_input; i++) {
            sched->ahead_dev_input = on_device(graph->leafs[i]);
        }
        for (int i = 0; i < graph->n_nodes && !sched->ahead_dev_input; i++) {
            sched->ahead_dev_input = on_device(graph->nodes[i]);
        }
    }

    // the split inputs of this graph go into the context, the passes above do not use it
    ggml_backend_sched_init_context(sched, graph);

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        split->pf_ordinal = -1;
        split->pf_async = false;
        int cur_backend_id = split->backend_id;
        bool split_has_nodes = false;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            // this also applies to a split without inputs, e.g. one that follows a split that only writes to a host buffer
            bool need_new_split = false;
            if (node_backend_id == cur_backend_id && split_has_nodes) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
                    if (src_buf != NULL && src_buf->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id) &&
                                !(sched->reuse_weight_copies && tensor_id_copy(hash_id(src), cur_backend_id, 0) != NULL)) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                split->pf_ordinal = -1;
                split->pf_async = false;
                cur_backend_id = node_backend_id;
            }
            split_has_nodes = true;

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    // with reuse_weight_copies (layer-major graphs) a host weight is copied once and the later splits read that copy
                    const bool is_split_host_copy = sched->n_copies == 1 && ggml_backend_sched_is_host_weight(src) && !sched->reuse_weight_copies;
                    bool new_copy = tensor_id_copy(src_id, cur_backend_id, 0) == NULL;
                    int split_input_id = -1;
                    // a host weight read by several splits (e.g. a looped layer) gets a new copy in each split
                    // so the copy is freed after the split and the copy callback runs for each split
                    if (!new_copy && is_split_host_copy) {
                        new_copy = true;
                        for (int k = 0; k < split->n_inputs; k++) {
                            if (split->inputs[k].tensor == src) {
                                split_input_id = k;
                                new_copy = false;
                                break;
                            }
                        }
                    }
                    // create a copy of the input in the split's backend
                    if (new_copy) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            if (is_split_host_copy) {
                                ggml_format_name(tensor_copy, "%s#%s#s%d", ggml_backend_name(backend), src->name, i_split);
                            } else {
                                ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            }
                            if (sched->n_copies > 1) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            } else if (j == 3 && node->op == GGML_OP_FLASH_ATTN_EXT &&
                                    ggml_backend_sched_early_mask(sched, backend, node)) {
                                ggml_set_input(tensor_copy);
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        if (n_inputs >= split->inputs_capacity) {
                            ggml_backend_sched_split_inputs_grow(split);
                        }
                        split->inputs[n_inputs] = { src, tensor_id_copy(src_id, cur_backend_id, 0), is_split_host_copy, false };
                        split_input_id = n_inputs;
                    }
                    // inputs of nodes that are not computed (e.g. the unselected branches of ggml_build_forward_select)
                    // stay in the split so that the allocation does not change, but they do not need to be copied
                    if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                        if (is_split_host_copy) {
                            GGML_ASSERT(split_input_id >= 0);
                            split->inputs[split_input_id].requires_copy = true;
                        } else {
                            sched->hv_tensor_requires_copy[src_id] = true;
                        }
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // pass 6: collect all input tensors into graph_inputs
    //         this includes inputs not consumed by any node (e.g. the embeddings input of a text-only batch) so that
    //         the graph composition does not depend on which inputs are used, which would otherwise cause graph
    //         reallocations when switching between different types of batches [GGML_SCHED_DEBUG_REALLOC]
    if (sched->n_copies > 1) {
        for (int i = 0; i < graph->n_leafs; i++) {
            struct ggml_tensor * leaf = graph->leafs[i];
            if ((leaf->flags & GGML_TENSOR_FLAG_INPUT) == 0) {
                continue;
            }

            const size_t leaf_id = hash_id(leaf);
            const int leaf_backend_id = tensor_backend_id(leaf);
            GGML_ASSERT(leaf_backend_id != -1); // all leafs should be assigned by now

            if (tensor_id_copy(leaf_id, leaf_backend_id, 0) == NULL) {
                ggml_backend_t backend = sched->backends[leaf_backend_id];
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * tensor_copy;
                    if (c == sched->cur_copy) {
                        tensor_copy = leaf; // use the original tensor as the current copy
                    } else {
                        tensor_copy = ggml_dup_tensor_layout(sched->ctx, leaf);
                        ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), leaf->name, c);
                    }
                    ggml_set_input(tensor_copy);
                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                    tensor_id_copy(leaf_id, leaf_backend_id, c) = tensor_copy;
                    SET_CAUSE(tensor_copy, "6.cpy");
                }
            }

            int n_graph_inputs = sched->n_graph_inputs++;
            if (n_graph_inputs >= sched->graph_inputs_capacity) {
                ggml_backend_sched_graph_inputs_grow(sched);
            }
            sched->graph_inputs[n_graph_inputs] = leaf;
        }
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies and scratch tensors added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    struct optimize_state {
        ggml_context * ctx;
        // node -> tensors kept allocated until the node has been computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;
        // node -> scratch tensors allocated before the node is computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> scratch;
        // backend of the split being optimized, and the backends that turned off view parent reuse
        int backend_id = -1;
        bool no_view_parent_reuse[GGML_SCHED_MAX_BACKENDS] = {};
    } opt_state;
    opt_state.ctx = sched->ctx;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & state = *(optimize_state *) user_data;
            std::vector<ggml_tensor *> & keep = state.alloc_deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .add_scratch   = */ [](void * user_data, size_t nbytes, ggml_tensor * first, ggml_tensor * last) {
            auto & state = *(optimize_state *) user_data;
            GGML_ASSERT(nbytes > 0);
            ggml_tensor * t = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I8, (int64_t) nbytes);
            std::vector<ggml_tensor *> & first_scratch = state.scratch[first];
            ggml_format_name(t, "scratch-%zu (%s)", first_scratch.size(), first->name);
            first_scratch.push_back(t);
            // the scratch tensor has no other users, the dep at `last` is what frees it
            state.alloc_deps[last].push_back(t);
            return t;
        },
        /* .user_data     = */ &opt_state,
        /* .disable_view_parent_reuse = */ [](void * user_data) {
            auto & state = *(optimize_state *) user_data;
            state.no_view_parent_reuse[state.backend_id] = true;
        },
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        opt_state.backend_id = split->backend_id;
        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
        if (ggml_ext_active()) {
            // a split that these callbacks can cut runs node by node: a fused intermediate has no memory of its own
            const bool allow_fusion = sched->n_copies == 1 && !sched->callback_eval && !sched->callback_copy && !sched->callback_early_readback;
            split->ext_plan = ggml_ext_plan_create(sched->backends[split->backend_id], &split->graph, &opt_params, allow_fusion);
        }
    }

    for (int b = 0; b < sched->n_backends; b++) {
        ggml_gallocr_set_view_parent_reuse(sched->galloc, b, !opt_state.no_view_parent_reuse[b]);
    }

    const auto & alloc_deps = opt_state.alloc_deps;

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    // each scratch tensor is added to graph_copy as a GGML_OP_NONE node right before its first user
    // scratch tensors not yet added to graph_copy
    std::unordered_set<ggml_tensor *> scratch_pending;
    for (const auto & it : opt_state.scratch) {
        scratch_pending.insert(it.second.begin(), it.second.end());
    }
    const int n_scratch_nodes = (int) scratch_pending.size();

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }
    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + n_dep_nodes + n_scratch_nodes;

    // remember the actual graph_size for performing reallocation checks later
    sched->prev_graph_size = sched->graph_size;
    sched->graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    ggml_backend_sched_grow_ids(sched, graph_size);
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j].tensor;
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, j);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            // add the scratch tensors first so that they are allocated before this node is computed
            if (!scratch_pending.empty()) {
                auto it = opt_state.scratch.find(graph->nodes[j]);
                if (it != opt_state.scratch.end()) {
                    for (ggml_tensor * t : it->second) {
                        assert(graph_copy->size > graph_copy->n_nodes);
                        sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                        graph_copy->nodes[graph_copy->n_nodes++] = t;
                        scratch_pending.erase(t);
                    }
                }
            }

            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(graph->nodes[j]);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        // a scratch tensor freed before it was allocated: its `last` comes before its `first`
                        GGML_ASSERT(scratch_pending.count(keep[k + s]) == 0 && "add_scratch: last is before first");
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);
    // a scratch tensor left over means a backend passed a `first` tensor that is not a node of the optimized graph
    GGML_ASSERT(scratch_pending.empty() && "add_scratch: first is not a node of the graph");

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j].tensor;
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
        sched->splits[i].wait_at = 0;
        sched->splits[i].n_view_uids = 0;
    }

    sched->copies_weights = false;
    for (int i = 0; i < sched->n_splits && !sched->copies_weights; i++) {
        for (int j = 0; j < sched->splits[i].n_inputs; j++) {
            const struct ggml_tensor * input = sched->splits[i].inputs[j].tensor;
            const struct ggml_tensor * src   = input->view_src ? input->view_src : input;
            if (src->buffer && ggml_backend_buffer_get_usage(src->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                sched->copies_weights = true;
                break;
            }
        }
    }

    if (sched->ahead) {
        sched->ahead_weights = false;
        for (int i = 0; i < sched->n_splits && !sched->ahead_weights; i++) {
            for (int j = 0; j < sched->splits[i].n_inputs && !sched->ahead_weights; j++) {
                sched->ahead_weights = ggml_backend_sched_is_host_weight(sched->splits[i].inputs[j].tensor);
            }
        }
    }
}

static bool ggml_backend_sched_prefetch_drop_low_headroom(ggml_backend_sched_t sched);
static bool ggml_backend_sched_prefetch_disable(ggml_backend_sched_t sched, int backend_id = -1);

static void ggml_backend_sched_check_realloc(ggml_backend_sched_t sched, bool backend_ids_changed, bool graph_size_changed) {
    if (sched->debug_realloc > 0) {
        // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
        // example: https://github.com/ggml-org/llama.cpp/pull/17143
        const bool unexpected = !backend_ids_changed && !graph_size_changed;

        if (unexpected || sched->debug_realloc > 1) {
            GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                    sched->graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
        }
    }
}

static void ggml_backend_sched_on_realloc(ggml_backend_sched_t sched, bool backend_ids_changed, bool graph_size_changed) {
    if (sched->callback_realloc != NULL) {
        sched->callback_realloc(sched, &sched->graph, backend_ids_changed, graph_size_changed, sched->callback_realloc_user_data);
    }

    // with kept plans each new kind of graph gets a plan of its own in the buffers as they are, only a growth of the buffers is checked
    if (!ggml_gallocr_keeps_plans(sched->galloc)) {
        ggml_backend_sched_check_realloc(sched, backend_ids_changed, graph_size_changed);
    }
}

// GGML_ALLOC_PLANS_COPIES=1 (default off): the plans are also kept with several input copies (a model split by layers over several cards): each new plan
// waits for all cards, which ends the overlap of the prompt steps. One plan serves all copies: they are leafs with memory of their own that is never
// given away, and the one in use is also a node at a fixed place. Without it GGML_ALLOC_PLANS=1 does nothing for such a scheduler
static void ggml_backend_sched_keep_plans_of_copies(ggml_backend_sched_t sched) {
    if (sched->n_copies > 1) {
        const char * keep = getenv("GGML_ALLOC_PLANS_COPIES");
        ggml_gallocr_set_keep_plans(sched->galloc, keep && atoi(keep) != 0);
    }
}

static size_t ggml_backend_sched_get_buffers_size(ggml_backend_sched_t sched) {
    size_t size = 0;
    for (int i = 0; i < sched->n_backends; i++) {
        size += ggml_gallocr_get_buffer_size(sched->galloc, i);
    }
    return size;
}

extern "C" { GGML_API bool ggml_gallocr_is_other_graph(ggml_gallocr_t galloc); } // ggml-alloc.c

// whether the current graph may be planned and queued while the device still computes, see ggml_backend_sched_set_prepare_ahead
static bool ggml_backend_sched_ahead_ok(ggml_backend_sched_t sched) {
    if (!sched->ahead || sched->ahead_backend < 0 || sched->ahead_dev_input || sched->ahead_weights || sched->pf_active || sched->expert_pending || sched->callback_eval != NULL) {
        return false;
    }
    if (sched->pf[sched->ahead_backend].arena != NULL || ggml_gallocr_has_reset(sched->galloc)) {
        return false;
    }
    return true;
}

// a later split on the host may write where the queued copies still read
static bool ggml_backend_sched_host_split_after(ggml_backend_sched_t sched, int split_id) {
    for (int i = split_id + 1; i < sched->n_splits; i++) {
        if (sched->splits[i].backend_id != sched->ahead_backend) {
            return true;
        }
    }
    return false;
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    // like ggml_backend_sched_reserve: a staging arena allocated for this graph must leave the headroom, also when the graph fits the current buffers
    if (sched->pf_check) {
        ggml_backend_sched_prefetch_drop_low_headroom(sched);
    }
    sched->pf_check = false;

    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // the user writes the inputs of this graph next
    ggml_backend_sched_inputs_wait(sched);
    const bool ahead = ggml_backend_sched_ahead_ok(sched);
    sched->n_ahead += ahead;

    const bool keep_plans = ggml_gallocr_keeps_plans(sched->galloc);
    bool moved = false;
    if (keep_plans && ggml_gallocr_use_plan(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, &moved)) {
        if (moved && !ahead) {
            // the split inputs are at other addresses than those of the last graph
            for (int i = 0; i < sched->n_backends; i++) {
                ggml_backend_synchronize(sched->backends[i]);
            }
        }
        return ggml_gallocr_alloc_graph(sched->galloc, &sched->graph);
    }

    // allocate graph
    if (keep_plans || backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        // a reallocation with an unchanged graph size means that the previous reservation was not sufficient
        // (a short step that gets a plan of its own size follows a graph of another ubatch)
        const bool graph_size_changed = sched->prev_graph_size != sched->graph_size || (keep_plans ? ggml_gallocr_wants_compact(sched->galloc) : ggml_gallocr_is_other_graph(sched->galloc));

        // a scheduler that shares its buffers plans each new graph in buffers sized for the graphs of all its users,
        // so only a growth of the buffers is a reallocation
        const bool shared = ggml_gallocr_buf_pool_shared(sched->galloc);
        if (!shared) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        // when preparing ahead the new graph runs after the last one on the same queue: only a buffer that is replaced has to be idle
        if (ahead) {
            ggml_gallocr_set_before_realloc(sched->galloc, [](void * user_data) {
                ggml_backend_sched_t sched = (ggml_backend_sched_t) user_data;
                for (int i = 0; i < sched->n_backends; i++) {
                    ggml_backend_synchronize(sched->backends[i]);
                }
            }, sched);
        } else {
            for (int i = 0; i < sched->n_backends; i++) {
                ggml_backend_synchronize(sched->backends[i]);
            }
        }

        const size_t size_prev = shared || keep_plans ? ggml_backend_sched_get_buffers_size(sched) : 0;

        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }
        // the larger graph buffers next to the staging arena must leave the headroom, else drop the arena and reserve again
        if (ggml_backend_sched_prefetch_drop_low_headroom(sched) &&
            !ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }

        ggml_gallocr_set_before_realloc(sched->galloc, NULL, NULL);

        if ((shared || keep_plans) && ggml_backend_sched_get_buffers_size(sched) > size_prev) {
            if (shared) {
                ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
            }
            if (keep_plans) {
                ggml_backend_sched_check_realloc(sched, backend_ids_changed, graph_size_changed);
            }
        }
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

//
// host weight prefetch: the host weight copies of a split use one of `depth` staging slots and are uploaded on a copy queue up to `depth` splits ahead, ordered with events
//

static bool ggml_backend_sched_prefetch_backend_ok(ggml_backend_sched_t sched, int backend_id) {
    struct ggml_backend_sched_prefetch * pf = &sched->pf[backend_id];
    if (!pf->checked) {
        pf->checked  = true;
        pf->eligible = false;

        ggml_backend_t     backend = sched->backends[backend_id];
        ggml_backend_dev_t dev     = backend->device;
        if (dev == NULL || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || ggml_backend_buft_is_host(sched->bufts[backend_id])) {
            return false;
        }
        if (backend->iface.event_record == NULL || backend->iface.event_wait == NULL) {
            return false;
        }
        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.events) {
            return false;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const char * reg_name = reg ? ggml_backend_reg_name(reg) : "";
        if (sched->pf_mode == 1) {
            // other backends have not been validated yet, they can be enabled with GGML_SCHED_PREFETCH=2
            if (strcmp(reg_name, "CUDA") != 0 && strcmp(reg_name, "ROCm") != 0 && strcmp(reg_name, "MUSA") != 0) {
                return false;
            }
        }
        // SYCL: weights in mmap'ed memory must be uploaded through the pinned staging of set_tensor, which the async copies skip
        if (strcmp(reg_name, "SYCL") == 0) {
            return false;
        }
        pf->eligible = true;
    }
    return pf->eligible && !pf->failed;
}

static const struct ggml_tensor * ggml_backend_sched_view_root(const struct ggml_tensor * t) {
    while (t->view_src != NULL) {
        t = t->view_src;
    }
    return t;
}

// written: the host weights that nodes of the graph write to (directly or through a view)
static enum ggml_backend_sched_prefetch_mode ggml_backend_sched_prefetch_candidate(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, int input_id,
        const std::unordered_set<const ggml_tensor *> & written) {
    struct ggml_tensor * input = split->inputs[input_id].tensor;
    if (!ggml_backend_sched_is_host_weight(input)) {
        return GGML_BACKEND_SCHED_PREFETCH_NONE;
    }
    // inputs from the user (also through views) may be overwritten as soon as the computation is queued
    for (const struct ggml_tensor * t = input; t != NULL; t = t->view_src) {
        if (t->flags & GGML_TENSOR_FLAG_INPUT) {
            return GGML_BACKEND_SCHED_PREFETCH_NONE;
        }
    }
    // the copy of a weight written by the graph must follow the split that writes it
    if (written.count(ggml_backend_sched_view_root(input)) > 0) {
        return GGML_BACKEND_SCHED_PREFETCH_NONE;
    }
    if (sched->callback_prefetch != NULL) {
        const struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, input_id);
        return sched->callback_prefetch(input, input_cpy, &split->graph, sched->callback_prefetch_user_data);
    }
    // the copy callback may be required for some weights, so prefetch only if the user tells which ones
    return sched->callback_copy == NULL ? GGML_BACKEND_SCHED_PREFETCH_ASYNC : GGML_BACKEND_SCHED_PREFETCH_NONE;
}

// wait for the work queued on the copy queues (graphs without prefetched splits, e.g. generation, queue none)
static void ggml_backend_sched_prefetch_drain(ggml_backend_sched_t sched) {
    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->pf[b].copy_backend != NULL && sched->pf[b].pending) {
            ggml_backend_synchronize(sched->pf[b].copy_backend);
        }
        sched->pf[b].pending = false;
    }
}

static void ggml_backend_sched_prefetch_sync(ggml_backend_sched_t sched) {
    for (int b = 0; b < sched->n_backends; b++) {
        ggml_backend_synchronize(sched->backends[b]);
    }
    ggml_backend_sched_prefetch_drain(sched);
}

static void ggml_backend_sched_prefetch_release(ggml_backend_sched_t sched, int backend_id) {
    struct ggml_backend_sched_prefetch * pf = &sched->pf[backend_id];
    for (int s = 0; s < GGML_SCHED_MAX_PREFETCH_DEPTH; s++) {
        if (pf->ready[s] != NULL) {
            ggml_backend_event_free(pf->ready[s]);
            pf->ready[s] = NULL;
        }
        if (pf->retire[s] != NULL) {
            ggml_backend_event_free(pf->retire[s]);
            pf->retire[s] = NULL;
        }
    }
    if (pf->start != NULL) {
        ggml_backend_event_free(pf->start);
        pf->start = NULL;
    }
    if (pf->arena != NULL) {
        ggml_backend_buffer_free(pf->arena);
        pf->arena = NULL;
    }
    pf->arena_size = 0;
    if (pf->copy_backend != NULL) {
        ggml_backend_free(pf->copy_backend);
        pf->copy_backend = NULL;
    }
}

// how far ahead of the retired slots the copies are issued
static int ggml_backend_sched_prefetch_ahead(ggml_backend_sched_t sched) {
    // with a depth set for this graph (ggml_backend_sched_set_prefetch_depth) one split more: the last reader of its slot is already queued,
    // so the copy queue waits for it on the device and the look-ahead does not shrink while the host is blocked
    return sched->pf_depth != sched->pf_depth_init ? sched->pf_depth : std::max(sched->pf_depth - 1, 1);
}

// make sure that the arena of a backend can hold pf->staging bytes
static bool ggml_backend_sched_prefetch_ensure(ggml_backend_sched_t sched, int backend_id) {
    struct ggml_backend_sched_prefetch * pf = &sched->pf[backend_id];
    ggml_backend_t backend = sched->backends[backend_id];

    // a depth raised after the copy queue was created needs events for the new slots (below)
    const bool pf_events = pf->ready[sched->pf_depth - 1] != NULL && pf->retire[sched->pf_depth - 1] != NULL;
    if (pf_events)
    if (pf->arena != NULL && pf->arena_size >= pf->staging) {
        return true;
    }

    // the old arena (if any) may still be read or written
    ggml_backend_sched_prefetch_sync(sched);

    if (pf->copy_backend == NULL) {
        pf->copy_backend = ggml_backend_dev_init(backend->device, "copy");
        bool ok = pf->copy_backend != NULL &&
            pf->copy_backend->iface.set_tensor_async != NULL &&
            pf->copy_backend->iface.event_record     != NULL &&
            pf->copy_backend->iface.event_wait       != NULL &&
            ggml_backend_supports_buft(pf->copy_backend, sched->bufts[backend_id]);
        if (ok) {
            pf->start = ggml_backend_event_new(backend->device);
            ok = pf->start != NULL;
        }
        for (int s = 0; ok && s < sched->pf_depth; s++) {
            pf->ready[s]  = ggml_backend_event_new(backend->device);
            pf->retire[s] = ggml_backend_event_new(backend->device);
            ok = pf->ready[s] != NULL && pf->retire[s] != NULL;
        }
        if (!ok) {
            GGML_LOG_WARN("%s: %s: cannot create a copy queue, host weight prefetch disabled\n", __func__, ggml_backend_name(backend));
            ggml_backend_sched_prefetch_release(sched, backend_id);
            pf->failed = true;
            return false;
        }
    }

    for (int s = 0; s < sched->pf_depth; s++) {
        if (pf->ready[s] == NULL) {
            pf->ready[s] = ggml_backend_event_new(backend->device);
        }
        if (pf->retire[s] == NULL) {
            pf->retire[s] = ggml_backend_event_new(backend->device);
        }
        if (pf->ready[s] == NULL || pf->retire[s] == NULL) {
            GGML_LOG_WARN("%s: %s: cannot create the events of %d staging slots, host weight prefetch disabled\n", __func__, ggml_backend_name(backend), sched->pf_depth);
            ggml_backend_sched_prefetch_release(sched, backend_id);
            pf->failed = true;
            return false;
        }
    }

    if (pf->arena != NULL) {
        ggml_backend_buffer_free(pf->arena);
        pf->arena      = NULL;
        pf->arena_size = 0;
    }

    pf->arena = ggml_backend_buft_alloc_buffer(sched->bufts[backend_id], pf->staging);
    if (pf->arena == NULL) {
        GGML_LOG_WARN("%s: %s: failed to allocate %.2f MiB of staging memory, host weight prefetch disabled\n",
            __func__, ggml_backend_name(backend), pf->staging / 1024.0 / 1024.0);
        ggml_backend_sched_prefetch_release(sched, backend_id);
        pf->failed = true;
        return false;
    }
    // the copies behave like graph allocator tensors (e.g. kernels clear the padding of quantized tensors in compute buffers)
    ggml_backend_buffer_set_usage(pf->arena, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    pf->arena_size = pf->staging;
    sched->pf_check = true;

    GGML_LOG_INFO("%s: %s host weight prefetch: depth = %d, staging = %.2f MiB (largest split %.2f MiB), eligible splits = %d (%d async) of %d\n",
        __func__, ggml_backend_name(backend), sched->pf_depth, pf->arena_size / 1024.0 / 1024.0, pf->need / 1024.0 / 1024.0, pf->n_bound, pf->n_async, sched->n_splits);

    return true;
}

// bind the weight copies of the prefetched splits to their staging slots, must run after splitting the graph and before the graph allocator
// dry: only measure (no device memory is allocated), the copies get a placeholder address so that the graph allocator skips them
static void ggml_backend_sched_prefetch_bind(ggml_backend_sched_t sched, bool dry) {
    sched->pf_active = false;
    for (int b = 0; b < sched->n_backends; b++) {
        sched->pf[b].n_bound = 0;
        sched->pf[b].n_async = 0;
        sched->pf[b].need    = 0;
        sched->pf[b].staging = 0;
    }
    for (int i = 0; i < sched->n_splits; i++) {
        sched->splits[i].pf_ordinal = -1;
        sched->splits[i].pf_async   = false;
        sched->splits[i].pf_last    = i;
    }

    // pipeline parallelism keeps n_copies versions of every input, it is never used together with host weights
    if (sched->pf_mode == 0 || sched->n_copies > 1) {
        return;
    }

    // host weights written by the graph
    std::unordered_set<const ggml_tensor *> written;
    for (int i = 0; i < sched->n_splits; i++) {
        const struct ggml_backend_sched_split * split = &sched->splits[i];
        for (int n = 0; n < split->graph.n_nodes; n++) {
            const struct ggml_tensor * node = split->graph.nodes[n];
            if (ggml_op_is_empty(node->op)) {
                continue;
            }
            const struct ggml_tensor * root = ggml_backend_sched_view_root(node);
            if (ggml_backend_sched_is_host_weight(root)) {
                written.insert(root);
            }
        }
    }

    // candidate copies, the split that copies them and how
    std::unordered_map<const ggml_tensor *, int> owner;
    std::unordered_set<const ggml_tensor *> sync_copies;
    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        if (!ggml_backend_sched_prefetch_backend_ok(sched, split->backend_id)) {
            continue;
        }
        for (int j = 0; j < split->n_inputs; j++) {
            const enum ggml_backend_sched_prefetch_mode mode = ggml_backend_sched_prefetch_candidate(sched, split, j, written);
            if (mode != GGML_BACKEND_SCHED_PREFETCH_NONE) {
                const ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, j);
                owner[input_cpy] = i;
                if (mode == GGML_BACKEND_SCHED_PREFETCH_SYNC) {
                    sync_copies.insert(input_cpy);
                }
            }
        }
    }
    if (owner.empty()) {
        return;
    }

    // a weight used by several splits of the same backend has a single copy, made by the first split
    // the later splits read it after the slot may have been reused, so the copy stays with the graph allocator
    std::unordered_set<const ggml_tensor *> shared;
    std::unordered_map<const ggml_tensor *, int> last; // the last split that reads a shared copy
    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        for (int n = 0; n < split->graph.n_nodes; n++) {
            const struct ggml_tensor * node = split->graph.nodes[n];
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                for (const struct ggml_tensor * t = node->src[k]; t != NULL; t = t->view_src) {
                    auto it = owner.find(t);
                    if (it != owner.end() && it->second != i) {
                        shared.insert(t);
                        last[t] = i;
                    }
                }
            }
        }
    }

    // ggml_backend_sched_set_prefetch_hold: the slots are retired in order, each after its last reader. Every split must still find its own
    // slot issued when it starts, else the shared copies stay with the graph allocator
    if (sched->pf_hold && !shared.empty() && sync_copies.empty()) {
        const int ahead = ggml_backend_sched_prefetch_ahead(sched);
        std::vector<std::vector<int>> lasts(sched->n_backends);
        std::vector<std::pair<int, int>> held;
        bool ok = true;
        for (int i = 0; i < sched->n_splits && ok; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int  end = i;
            bool own = false;
            for (int j = 0; j < split->n_inputs; j++) {
                const struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, j);
                const auto it = owner.find(input_cpy);
                if (it == owner.end() || it->second != i) {
                    continue;
                }
                own = true;
                const auto il = last.find(input_cpy);
                if (il != last.end()) {
                    end = std::max(end, il->second);
                    ok  = ok && sched->splits[il->second].backend_id == split->backend_id;
                }
            }
            if (!own) {
                continue;
            }
            auto & l = lasts[split->backend_id];
            if (!l.empty()) {
                end = std::max(end, l.back());
            }
            int live = 0;
            for (size_t k = l.size(); k > 0 && l[k - 1] >= i; k--) {
                live++;
            }
            ok = ok && live < ahead;
            l.push_back(end);
            held.emplace_back(i, end);
        }
        if (ok) {
            shared.clear();
            for (const auto & h : held) {
                sched->splits[h.first].pf_last = h.second;
            }
        }
    }

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        const int b = split->backend_id;
        struct ggml_backend_sched_prefetch * pf = &sched->pf[b];
        const size_t align = ggml_backend_buft_get_alignment(sched->bufts[b]);

        size_t bytes = 0;
        bool   async = true;
        for (int j = 0; j < split->n_inputs; j++) {
            struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, j);
            auto it = owner.find(input_cpy);
            if (it == owner.end() || it->second != i || shared.count(input_cpy) > 0) {
                continue;
            }
            bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(sched->bufts[b], input_cpy), align);

            // e.g. small MoE batches upload only the routed experts, which needs the ids computed by an earlier split
            if (sync_copies.count(input_cpy) > 0) {
                async = false;
            }
        }
        // a split with a SYNC copy is not prefetched: its copies are made when it starts, like the regular path, but still in a staging slot
        if (bytes == 0) {
            continue;
        }

        if (pf->n_bound >= pf->split_ids_capacity) {
            pf->split_ids_capacity = std::max(16, 2*pf->split_ids_capacity);
            pf->split_ids = (int *) realloc(pf->split_ids, pf->split_ids_capacity*sizeof(int));
            GGML_ASSERT(pf->split_ids != NULL);
        }
        split->pf_ordinal = pf->n_bound;
        split->pf_async   = async;
        split->pf_size    = bytes;
        pf->split_ids[pf->n_bound++] = i;
        pf->n_async += async ? 1 : 0;
        pf->need = std::max(pf->need, bytes);
    }

    // arena size: two consecutive splits are live at once with depth = 2 (the copy of k + 1 overlaps the compute of k)
    for (int b = 0; b < sched->n_backends; b++) {
        struct ggml_backend_sched_prefetch * pf = &sched->pf[b];
        if (pf->n_async > 0 && pf->n_async < pf->n_bound) {
            // next to prefetched splits, a SYNC split gains nothing from a staging slot (its copies are made when it starts), while the graph
            // allocator can reuse the memory of its copies: only the prefetched splits keep slots, so the arena is sized for them alone
            int    n    = 0;
            size_t need = 0;
            for (int k = 0; k < pf->n_bound; k++) {
                struct ggml_backend_sched_split * split = &sched->splits[pf->split_ids[k]];
                if (!split->pf_async) {
                    split->pf_ordinal = -1;
                    continue;
                }
                split->pf_ordinal  = n;
                pf->split_ids[n++] = pf->split_ids[k];
                need = std::max(need, split->pf_size);
            }
            pf->n_bound = n;
            pf->need    = need;
        }
        if (pf->n_async == 0 && !dry && pf->arena != NULL && pf->need > pf->arena_size) {
            // SYNC copies reuse the arena of an earlier graph only if they fit in it, else the graph allocator holds them like when there is no arena
            for (int k = 0; k < pf->n_bound; k++) {
                sched->splits[pf->split_ids[k]].pf_ordinal = -1;
            }
            pf->n_bound = 0;
            pf->need    = 0;
            continue;
        }
        if (pf->n_async == 0 && (dry || pf->arena == NULL)) {
            // only SYNC copies and no arena to reuse: the graph allocator holds them (e.g. prefetch disabled by the threshold), no arena is created for them
            for (int k = 0; k < pf->n_bound; k++) {
                sched->splits[pf->split_ids[k]].pf_ordinal = -1;
            }
            pf->n_bound = 0;
            pf->need    = 0;
            continue;
        }
        if (pf->n_async == 0) {
            // the SYNC copies of a split are made on the compute stream after the previous split, so all of them can use the same slot
            // the arena of an earlier graph holds them: the graph allocator never stages the same weights next to it (e.g. small batches, the ubatch that seeds the MoE cache)
            pf->staging = pf->need;
            continue;
        }
        if (sched->pf_depth != 2) {
            pf->staging = sched->pf_depth * pf->need;
            continue;
        }
        for (int k = 0; k < pf->n_bound; k++) {
            size_t live = sched->splits[pf->split_ids[k]].pf_size;
            if (k + 1 < pf->n_bound) {
                live += sched->splits[pf->split_ids[k + 1]].pf_size;
            }
            pf->staging = std::max(pf->staging, live);
        }
    }

    static char dry_placeholder;

    for (int b = 0; b < sched->n_backends; b++) {
        struct ggml_backend_sched_prefetch * pf = &sched->pf[b];

        if (pf->n_bound == 0) {
            continue;
        }

        if (!dry && !ggml_backend_sched_prefetch_ensure(sched, b)) {
            for (int k = 0; k < pf->n_bound; k++) {
                sched->splits[pf->split_ids[k]].pf_ordinal = -1;
                sched->splits[pf->split_ids[k]].pf_async   = false;
            }
            pf->n_bound = 0;
            pf->n_async = 0;
            pf->need    = 0;
            pf->staging = 0;
            continue;
        }

        // like the graph allocator, release the per-tensor state of the previous graph (e.g. tensor extras)
        if (!dry) {
            ggml_backend_buffer_reset(pf->arena);
        }

        const size_t align = ggml_backend_buft_get_alignment(sched->bufts[b]);
        for (int k = 0; k < pf->n_bound; k++) {
            struct ggml_backend_sched_split * split = &sched->splits[pf->split_ids[k]];
            // depth = 2: odd ordinals end at the arena end so consecutive splits never overlap (the arena size is only known when not dry)
            size_t offset = (size_t) (k % sched->pf_depth) * pf->need;
            if (pf->n_async == 0) {
                offset = 0;
            } else if (sched->pf_depth == 2) {
                offset = k % 2 == 0 ? 0 : (dry ? pf->staging : pf->arena_size) - split->pf_size;
            }
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, j);
                auto it = owner.find(input_cpy);
                if (it == owner.end() || it->second != pf->split_ids[k] || shared.count(input_cpy) > 0) {
                    continue;
                }
                GGML_ASSERT(input_cpy->data == NULL && input_cpy->buffer == NULL && input_cpy->view_src == NULL);
                if (dry) {
                    input_cpy->data = &dry_placeholder;
                } else {
                    void * base = ggml_backend_buffer_get_base(pf->arena);
                    enum ggml_status st = ggml_backend_tensor_alloc(pf->arena, input_cpy, (char *) base + offset);
                    GGML_ASSERT(st == GGML_STATUS_SUCCESS);
                }
                offset += GGML_PAD(ggml_backend_buft_get_alloc_size(sched->bufts[b], input_cpy), align);
            }
        }
        if (!dry) {
            sched->pf_active = true;
        }
    }
}

static bool ggml_backend_sched_prefetch_is_bound(ggml_backend_sched_t sched, const struct ggml_backend_sched_split * split, int input_id) {
    if (!sched->pf_active || split->pf_ordinal < 0) {
        return false;
    }
    const struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, input_id);
    return input_cpy->buffer != NULL && input_cpy->buffer == sched->pf[split->backend_id].arena;
}

// a staging arena that a memory measurement (e.g. --fit) did not count only takes the memory that is left: a device with less than
// pf_headroom free after the reserve drops its prefetch, the backends allocate more while computing (e.g. the CUDA pool)
// returns true if an arena was freed
static bool ggml_backend_sched_prefetch_drop_low_headroom(ggml_backend_sched_t sched) {
    if (sched->pf_headroom == 0) {
        return false;
    }
    bool freed = false;
    for (int b = 0; b < sched->n_backends; b++) {
        const struct ggml_backend_sched_prefetch * pf = &sched->pf[b];
        ggml_backend_dev_t dev = sched->backends[b]->device;
        if (pf->arena == NULL || dev == NULL || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        size_t free  = 0;
        size_t total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        if (total > 0 && free < sched->pf_headroom) {
            GGML_LOG_WARN("%s: %s: %.2f MiB free after %.2f MiB of staging memory, less than %.0f MiB of headroom: host weight prefetch disabled "
                "(GGML_SCHED_PREFETCH_HEADROOM_MIB)\n", __func__, ggml_backend_name(sched->backends[b]), free/1024.0/1024.0,
                pf->arena_size/1024.0/1024.0, sched->pf_headroom/1024.0/1024.0);
            freed = ggml_backend_sched_prefetch_disable(sched, b) || freed;
        }
    }
    return freed;
}

// the graph allocator failed with the staging arenas allocated: unbind the copies, free the arenas and disable prefetch, so the allocation can retry with that memory
// backend_id >= 0: only on that backend; returns false if nothing was freed
static bool ggml_backend_sched_prefetch_disable(ggml_backend_sched_t sched, int backend_id) {
    bool freed      = false;
    bool pf_remains = false;
    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        if (backend_id >= 0 && split->backend_id != backend_id) {
            pf_remains = pf_remains || split->pf_ordinal >= 0;
            continue;
        }
        for (int j = 0; j < split->n_inputs; j++) {
            if (ggml_backend_sched_prefetch_is_bound(sched, split, j)) {
                struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, j);
                input_cpy->data   = NULL;
                input_cpy->buffer = NULL;
            }
        }
        split->pf_ordinal = -1;
        split->pf_async   = false;
    }
    sched->pf_active = sched->pf_active && pf_remains;

    ggml_backend_sched_prefetch_sync(sched);
    for (int b = 0; b < sched->n_backends; b++) {
        if (backend_id >= 0 && b != backend_id) {
            continue;
        }
        struct ggml_backend_sched_prefetch * pf = &sched->pf[b];
        pf->n_bound = 0;
        pf->n_async = 0;
        pf->need    = 0;
        pf->staging = 0;
        if (pf->arena != NULL || pf->copy_backend != NULL) {
            GGML_LOG_WARN("%s: %s: graph allocation failed, host weight prefetch disabled\n", __func__, ggml_backend_name(sched->backends[b]));
            ggml_backend_sched_prefetch_release(sched, b);
            pf->failed = true;
            freed = true;
        }
    }
    return freed;
}

// issue the copies of the next prefetched splits of every backend, up to depth - 1 splits ahead of the `retired` slots, whose readers are queued for compute
// a copy only waits for computes queued before the last one: with depth = 2, the copy of split k + 1 overlaps the compute of split k
static void ggml_backend_sched_prefetch_issue(ggml_backend_sched_t sched) {
    const int ahead = ggml_backend_sched_prefetch_ahead(sched);
    for (int b = 0; b < sched->n_backends; b++) {
        struct ggml_backend_sched_prefetch * pf = &sched->pf[b];
        while (pf->issued < pf->n_bound && pf->issued < pf->retired + ahead) {
            struct ggml_backend_sched_split * split = &sched->splits[pf->split_ids[pf->issued]];
            if (split->pf_async) {
                const int slot = pf->issued % sched->pf_depth;
                // the slot is free once the split that read it last has been computed
                ggml_backend_event_wait(pf->copy_backend, pf->retire[slot]);
                for (int j = 0; j < split->n_inputs; j++) {
                    struct ggml_tensor * input = split->inputs[j].tensor;
                    // inputs of nodes that are not computed are not copied (see ggml_backend_sched_compute_splits)
                    if (ggml_backend_sched_prefetch_is_bound(sched, split, j) && ggml_backend_sched_split_input_requires_copy(sched, &split->inputs[j])) {
                        struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, j);
                        // the copy callback may copy parts of the weight from device memory (e.g. a cache of MoE experts)
                        if (sched->callback_copy == NULL ||
                            !sched->callback_copy(pf->copy_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
                            ggml_backend_tensor_set_async(pf->copy_backend, input_cpy, input->data, 0, ggml_nbytes(input));
                        }
                    }
                }
                ggml_backend_event_record(pf->ready[slot], pf->copy_backend);
                pf->pending = true;
            }
            pf->issued++;
        }
    }
}

// returns true if the copy is reading asynchronously from host memory, to safely write to the memory a synchronization on the split backend is then needed
static bool ggml_backend_sched_copy_input(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, int input_id) {
    const int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];
    struct ggml_tensor * input = split->inputs[input_id].tensor;
    ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
    struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, input_id);

    // read before the previous split, wait for the copy only
    if (split == &sched->splits[sched->prefetch_split]) {
        for (int i = 0; i < sched->n_prefetched; i++) {
            if (sched->prefetched[i] == input) {
                ggml_backend_event_synchronize(sched->prefetch_events[sched->prefetch_backend_id]);
                return false;
            }
        }
    }

    // without pipeline parallelism the input copy has a single slot, so it can be written in order on the split backend
    ggml_backend_buffer_t input_buf = input->view_src ? input->view_src->buffer : input->buffer;
    if (sched->fast_async_host_input[split_backend_id] && sched->events[split_backend_id][sched->cur_copy] == NULL &&
            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
            ggml_backend_buffer_is_host(input_buf) && !ggml_backend_sched_is_host_weight(input) && ggml_nbytes(input) > 0) {
        ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
        return true;
    }

    if (input->flags & GGML_TENSOR_FLAG_INPUT) {
        // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(split_backend);
        }
        ggml_backend_tensor_copy(input, input_cpy);
        return false;
    }

    // wait for the split backend to finish using the input before overwriting it
    const bool skip_early_sync = sched->early_split >= 0 &&
        split == &sched->splits[sched->early_split] &&
        input == sched->early_weight &&
        sched->events[split_backend_id][sched->cur_copy] == NULL &&
        sched->callback_copy != NULL &&
        ggml_backend_sched_is_host_weight(input);
    if (!skip_early_sync) {
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(split_backend);
        }
    }

    sched->copy_graph = &split->graph;
    if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&
        sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
        if (skip_early_sync) {
            sched->early_split  = -1;
            sched->early_weight = NULL;
        }
        return false;
    }
    if (skip_early_sync) {
        sched->early_split  = -1;
        sched->early_weight = NULL;
        ggml_backend_synchronize(split_backend);
    }

    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
        ggml_backend_synchronize(input_backend);
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(split_backend);
        }
        ggml_backend_tensor_copy(input, input_cpy);
    }
    return false;
}

// The next copy normally reuses storage from this split. Only issue it early
// when it misses every operand and result, including the in-place GLU inputs.
static bool ggml_sched_disjoint_up(const ggml_cgraph * up, const ggml_cgraph * next, const ggml_tensor * dst) {
    if (!dst->data || dst->view_src || !ggml_is_contiguous(dst) || next->n_nodes == 0 ||
            up->n_nodes < 2 || up->n_nodes > 8 || up->n_nodes % 2 != 0) {
        return false;
    }
    const uintptr_t start = (uintptr_t) dst->data;
    const size_t size = ggml_nbytes(dst);
    auto separate = [=](const ggml_tensor * t) {
        const uintptr_t p = (uintptr_t) t->data;
        return p && (p < start ? start - p >= ggml_nbytes(t) : p - start >= size);
    };
    // Every down reader must use exactly the routing already available to its
    // up product. Never pull a readback across the node that produces its IDs.
    int j = 0;
    for (int i = 0; i < up->n_nodes; i += 2) {
        const ggml_tensor * mm = up->nodes[i];
        const ggml_tensor * glu = up->nodes[i+1];
        if (mm->op != GGML_OP_MUL_MAT_ID || mm->src[0] != up->nodes[0]->src[0] ||
                mm->ne[0] != 512 || mm->ne[1] != 8 || mm->ne[2] != 1024 || mm->ne[3] != 1 ||
                glu->op != GGML_OP_GLU || glu->src[1] != mm) {
            return false;
        }
        for (const ggml_tensor * t : { mm, glu }) {
            if (!separate(t)) {
                return false;
            }
            for (const auto * src : t->src) {
                if (src && !separate(src)) {
                    return false;
                }
            }
        }
        while (j < next->n_nodes && next->nodes[j]->src[0] != dst) {
            ++j;
        }
        if (j == next->n_nodes || next->nodes[j]->op != GGML_OP_MUL_MAT_ID ||
                next->nodes[j]->src[1] != glu || next->nodes[j]->src[2] != mm->src[2]) {
            return false;
        }
        ++j;
    }
    for (; j < next->n_nodes; ++j) {
        if (next->nodes[j]->src[0] == dst) {
            return false;
        }
    }
    return true;
}

// ROCm (LLAMA_HIP_PROMPT_DOWN_DMA): as ggml_sched_disjoint_up, with at least two up/GLU pairs, and the last
// MUL_MAT_ID may hold 1008..1023 rows
static bool ggml_sched_disjoint_up_hip(const ggml_cgraph * up, const ggml_cgraph * next, const ggml_tensor * dst) {
    const bool hip = true;
    if (hip && up->n_nodes < 4) {
        return false;
    }
    if (!dst->data || dst->view_src || !ggml_is_contiguous(dst) || next->n_nodes == 0 ||
            up->n_nodes < 2 || up->n_nodes > 8 || up->n_nodes % 2 != 0) {
        return false;
    }
    const uintptr_t start = (uintptr_t) dst->data;
    const size_t size = ggml_nbytes(dst);
    auto separate = [=](const ggml_tensor * t) {
        const uintptr_t p = (uintptr_t) t->data;
        return p && (p < start ? start - p >= ggml_nbytes(t) : p - start >= size);
    };
    // Every down reader must use exactly the routing already available to its
    // up product. Never pull a readback across the node that produces its IDs.
    int j = 0;
    for (int i = 0; i < up->n_nodes; i += 2) {
        const ggml_tensor * mm = up->nodes[i];
        const ggml_tensor * glu = up->nodes[i+1];
        if (mm->op != GGML_OP_MUL_MAT_ID || mm->src[0] != up->nodes[0]->src[0] ||
                mm->ne[0] != 512 || mm->ne[1] != 8 || mm->ne[3] != 1 ||
                (mm->ne[2] != 1024 && !(hip && i + 2 == up->n_nodes && mm->ne[2] >= 1008 && mm->ne[2] < 1024)) ||
                glu->op != GGML_OP_GLU || glu->src[1] != mm) {
            return false;
        }
        for (const ggml_tensor * t : { mm, glu }) {
            if (!separate(t)) {
                return false;
            }
            for (const auto * src : t->src) {
                if (src && !separate(src)) {
                    return false;
                }
            }
        }
        while (j < next->n_nodes && next->nodes[j]->src[0] != dst) {
            ++j;
        }
        if (j == next->n_nodes || next->nodes[j]->op != GGML_OP_MUL_MAT_ID ||
                next->nodes[j]->src[1] != glu || next->nodes[j]->src[2] != mm->src[2]) {
            return false;
        }
        ++j;
    }
    for (; j < next->n_nodes; ++j) {
        if (next->nodes[j]->src[0] == dst) {
            return false;
        }
    }
    return true;
}

ggml_backend_t ggml_backend_sched_next_expert_copy(ggml_backend_sched_t sched, ggml_backend_t backend,
        ggml_cgraph * graph, ggml_tensor ** src, ggml_tensor ** dst, ggml_cgraph ** next) {
    if (sched->n_copies != 1 || sched->n_backends != 2 || backend != sched->backends[0] ||
            sched->expert_pending || sched->events[0][0] || !sched->backends[1]->device ||
            ggml_backend_dev_type(sched->backends[1]->device) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        return nullptr;
    }
    auto dev = backend->device;
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    const bool hip = reg && strcmp(ggml_backend_reg_name(reg), "ROCm") == 0;
    if (hip) {
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_reg_dev_count(reg) != 1) {
            return nullptr;
        }
    } else {
        if (!reg || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
                strcmp(ggml_backend_reg_name(reg), "CUDA") || ggml_backend_reg_dev_count(reg) != 1) {
            return nullptr;
        }
    }
    const int i = sched->expert_split;
    if (i < 0 || i + 1 >= sched->n_splits || graph != &sched->splits[i].graph ||
            sched->splits[i].n_inputs != 1 || sched->splits[i].backend_id != 0) {
        return nullptr;
    }
    auto * down = &sched->splits[i+1];
    if (down->backend_id != 0 || !down->n_inputs || !down->graph.n_nodes) {
        return nullptr;
    }
#ifdef GGML_SCHED_MAX_PREFETCH_DEPTH
    // The host-prefetch pin has per-split input records and its own events.
    if (sched->pf_active || !ggml_backend_sched_split_input_requires_copy(sched, &down->inputs[0])) {
        return nullptr;
    }
    *src = down->inputs[0].tensor;
    *dst = ggml_backend_sched_split_input_copy(sched, down, 0);
#else
    *src = down->inputs[0];
    *dst = tensor_copy(*src, 0, 0);
#endif
    *next = &down->graph;
    if (hip) {
        // pinned ROCm host buffers or mapped model files (registered by the device lookup, see has_device_mapping)
        if (!*src || !(*src)->buffer || (*src)->view_src || !*dst || (*next)->nodes[0]->src[0] != *dst || !ggml_backend_sched_is_host_weight(*src) ||
                !(*src)->data || (strcmp(ggml_backend_buffer_name((*src)->buffer), "ROCm_Host") &&
                                  strcmp(ggml_backend_buffer_name((*src)->buffer), "CPU_Mapped")) ||
                (*src)->ne[0] != 512 || (*src)->ne[1] != 2048 || (*src)->ne[2] != 256 || (*src)->ne[3] != 1 ||
                ((*src)->type != GGML_TYPE_Q5_K && (*src)->type != GGML_TYPE_Q6_K) ||
                !ggml_sched_disjoint_up_hip(graph, *next, *dst)) {
            return nullptr;
        }
    } else {
        if (!*src || !(*src)->buffer || (*src)->view_src || !*dst || (*next)->nodes[0]->src[0] != *dst || !ggml_backend_sched_is_host_weight(*src) ||
                !(*src)->data || strcmp(ggml_backend_buffer_name((*src)->buffer), "CUDA_Host") ||
                (*src)->ne[0] != 512 || (*src)->ne[1] != 2048 || (*src)->ne[2] != 256 || (*src)->ne[3] != 1 ||
                ((*src)->type != GGML_TYPE_Q5_K && (*src)->type != GGML_TYPE_Q6_K) ||
                !ggml_sched_disjoint_up(graph, *next, *dst)) {
            return nullptr;
        }
    }
    if (!sched->expert_tried) {
        sched->expert_tried = true;
        sched->expert_copy = ggml_backend_dev_init(dev, "copy"); // no hipBLAS handle for a queue that only copies
        sched->expert_start = ggml_backend_event_new(dev);
        sched->expert_done  = ggml_backend_event_new(dev);
    }
    auto queue = sched->expert_copy;
    if (!queue || !sched->expert_start || !sched->expert_done || !queue->iface.set_tensor_async ||
            !queue->iface.event_wait || !queue->iface.event_record || !backend->iface.event_wait || !backend->iface.event_record) {
        return nullptr;
    }
    // All earlier users of this arena and writes to the expert cache precede the fork.
    ggml_backend_event_record(sched->expert_start, backend);
    ggml_backend_event_wait(queue, sched->expert_start);
    sched->expert_pending = true;
    return queue;
}

// Join even if submitting the up split fails. The next split can then reuse
// the arena as usual and the ordinary scheduler synchronization covers both streams.
struct ggml_sched_expert_join {
    ggml_backend_sched_t sched;
    ~ggml_sched_expert_join() {
        if (sched->expert_pending) {
            ggml_backend_event_record(sched->expert_done, sched->expert_copy);
            ggml_backend_event_wait(sched->backends[0], sched->expert_done);
            sched->expert_pending = false;
        }
    }
};

// the inputs of the next split that are computed on the backend of this split before it, and copied to host memory,
// are copied before this split computes, so that the next split waits for these copies instead of this split
// e.g. a CPU split runs while a GPU split computes, if it reads only the results of the earlier splits
static void ggml_backend_sched_prefetch_inputs(ggml_backend_sched_t sched, int split_id) {
    sched->n_prefetched = 0;
    if (split_id + 1 >= sched->n_splits) {
        return;
    }
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    struct ggml_backend_sched_split * next  = &sched->splits[split_id + 1];
    const int backend_id = split->backend_id;
    ggml_backend_t backend = sched->backends[backend_id];
    if (backend->iface.get_tensor_async == NULL) {
        return;
    }

    for (int i = 0; i < next->n_inputs && sched->n_prefetched < GGML_SCHED_MAX_SPLIT_INPUTS; i++) {
        struct ggml_tensor * input = next->inputs[i].tensor;
        if ((input->flags & GGML_TENSOR_FLAG_INPUT) || tensor_backend_id(input) != backend_id) {
            continue;
        }
        struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, next, i);
        if (input_cpy->buffer == NULL || !ggml_backend_buffer_is_host(input_cpy->buffer)) {
            continue;
        }

        // only results of earlier splits, the copy callback of this split runs later and can write other tensors (e.g. the MoE cache)
        const struct ggml_tensor * base = input->view_src ? input->view_src : input;
        if (base->buffer == NULL || ggml_backend_buffer_get_usage(base->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            continue;
        }

        // not if this split computes or writes the input
        bool written = false;
        for (int j = 0; j < split->graph.n_nodes && !written; j++) {
            const struct ggml_tensor * node = split->graph.nodes[j];
            written = !ggml_is_view_op(node->op) && (node == base || node->view_src == base);
        }
        if (written) {
            continue;
        }

        if (!sched->prefetch_tried[backend_id]) {
            sched->prefetch_tried[backend_id]  = true;
            sched->prefetch_events[backend_id] = ggml_backend_event_new(backend->device);
        }
        if (sched->prefetch_events[backend_id] == NULL) {
            return;
        }

        ggml_backend_tensor_get_async(backend, input, input_cpy->data, 0, ggml_nbytes(input));
        sched->prefetched[sched->n_prefetched++] = input;
    }

    if (sched->n_prefetched > 0) {
        sched->prefetch_split      = split_id + 1;
        sched->prefetch_backend_id = backend_id;
        ggml_backend_event_record(sched->prefetch_events[backend_id], backend);
    }
}

bool ggml_backend_sched_set_copy_wait(ggml_backend_sched_t sched, struct ggml_cgraph * graph, int i, ggml_backend_event_t event) {
    // the copy must wait inside the part of the split that runs (see ggml_backend_sched_set_split_offset)
    if (sched != nullptr && i <= sched->split_start) {
        return false;
    }
    if (!sched || !graph || sched->copy_graph != graph || sched->n_copies != 1 || sched->callback_eval ||
            sched->copy_ready || !event || i <= 0 || i >= graph->n_nodes) {
        return false;
    }
    sched->copy_ready = event;
    sched->copy_before = i;
    return true;
}

bool ggml_backend_sched_set_split_offset(ggml_backend_sched_t sched, struct ggml_cgraph * graph, int i) {
    if (!sched || !graph || sched->copy_graph != graph || sched->n_copies != 1 || sched->callback_eval ||
            sched->copy_ready || sched->split_start != 0 || i <= 0 || i > graph->n_nodes) {
        return false;
    }
    sched->split_start = i;
    return true;
}

void ggml_backend_sched_set_early_readback_callback(
        ggml_backend_sched_t sched,
        ggml_backend_sched_early_readback_callback callback,
        void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_early_readback           = callback;
    sched->callback_early_readback_user_data = user_data;
}

static struct ggml_cgraph ggml_backend_sched_graph_slice(
        struct ggml_backend_sched_split * split,
        struct ggml_cgraph * graph,
        int s,
        int e) {
    if (s == 0 && e == graph->n_nodes) {
        return *graph;
    }
    struct ggml_cgraph view = ggml_graph_view(graph, s, e);
    // Graph views normally have uid 0. Keep separate reusable identities for each
    // fixed range, never the uid of the unsliced graph.
    if (graph->uid != 0) {
        for (int i = 0; i < split->n_view_uids; ++i) {
            if (split->view_uids[i].s == s && split->view_uids[i].e == e) {
                view.uid = split->view_uids[i].uid;
                return view;
            }
        }
        if (split->n_view_uids < 6) {
            const uint64_t uid = ggml_graph_next_uid();
            split->view_uids[split->n_view_uids++] = { s, e, uid };
            view.uid = uid;
        }
    }
    return view;
}

// The parts of a split when an early readback callback is set: an optional start offset, the wait for a deferred copy, the readback.
static enum ggml_status ggml_backend_sched_run_split_sliced(ggml_backend_sched_t sched, ggml_backend_t backend, struct ggml_backend_sched_split * split) {
    struct ggml_cgraph * graph = &split->graph;

    const int start_at  = sched->split_start;
    const int early_at  = sched->early_after;
    sched->split_start  = 0;
    sched->early_after  = 0;

    ggml_backend_event_t wait_ev = sched->copy_ready;
    const int            wait_at = wait_ev ? sched->copy_before : 0;
    sched->copy_ready = NULL;

    if (start_at == 0 && !wait_ev && early_at == 0) {
        return ggml_backend_graph_compute_async(backend, graph);
    }

    int cur = start_at;
    enum ggml_status ec = GGML_STATUS_SUCCESS;

    if (wait_ev) {
        if (cur < wait_at) {
            struct ggml_cgraph first = ggml_backend_sched_graph_slice(split, graph, cur, wait_at);
            ec = ggml_backend_graph_compute_async(backend, &first);
            cur = wait_at;
        }
        // Retire the external transfer even if submitting the first view failed.
        ggml_backend_event_wait(backend, wait_ev);
        if (ec != GGML_STATUS_SUCCESS) {
            sched->early_split  = -1;
            sched->early_weight = NULL;
            return ec;
        }
    }

    if (early_at > cur) {
        struct ggml_cgraph mid = ggml_backend_sched_graph_slice(split, graph, cur, early_at);
        ec = ggml_backend_graph_compute_async(backend, &mid);
        if (ec != GGML_STATUS_SUCCESS) {
            sched->early_split  = -1;
            sched->early_weight = NULL;
            return ec;
        }
        ggml_backend_tensor_get_async(backend, sched->early_src, sched->early_dst, 0, ggml_nbytes(sched->early_src));
        ggml_backend_event_record(sched->early_event, backend);
        cur = early_at;
    }

    if (cur < graph->n_nodes) {
        struct ggml_cgraph rest = ggml_backend_sched_graph_slice(split, graph, cur, graph->n_nodes);
        ec = ggml_backend_graph_compute_async(backend, &rest);
        if (ec != GGML_STATUS_SUCCESS && sched->early_split >= 0) {
            ggml_backend_synchronize(backend);
            sched->early_split  = -1;
            sched->early_weight = NULL;
        }
    }
    return ec;
}

static enum ggml_status ggml_backend_sched_run_split(ggml_backend_sched_t sched, ggml_backend_t backend, struct ggml_backend_sched_split * split) {
    struct ggml_cgraph * graph = &split->graph;
    GGML_ASSERT(!sched->copy_ready || graph == sched->copy_graph);
    sched->copy_graph = NULL;
    if (sched->callback_early_readback != NULL || sched->split_start != 0) {
        return ggml_backend_sched_run_split_sliced(sched, backend, split);
    }
    if (!sched->copy_ready) {
        return ggml_backend_graph_compute_async(backend, graph);
    }
    struct ggml_cgraph first = ggml_graph_view(graph, 0, sched->copy_before);
    struct ggml_cgraph rest  = ggml_graph_view(graph, sched->copy_before, graph->n_nodes);
    // Graph views normally have uid 0. Keep separate reusable identities for these
    // two fixed ranges, never the uid of the unsliced graph used on a cache hit.
    if (graph->uid != 0) {
        if (split->wait_at != sched->copy_before) {
            split->wait_at = sched->copy_before;
            split->prefix_uid = ggml_graph_next_uid();
            split->suffix_uid = ggml_graph_next_uid();
        }
        first.uid = split->prefix_uid;
        rest.uid  = split->suffix_uid;
    }
    // Retire the external transfer even if submitting the first view failed.
    enum ggml_status ec = ggml_backend_graph_compute_async(backend, &first);
    ggml_backend_event_wait(backend, sched->copy_ready);
    sched->copy_ready = NULL;
    return ec == GGML_STATUS_SUCCESS ? ggml_backend_graph_compute_async(backend, &rest) : ec;
}

// optional backend proc "ggml_backend_set_tensors_async": copies n small host buffers into tensors of the backend at once;
// true when it did and the host data is no longer read (no synchronize is needed before overwriting it)
typedef bool (*ggml_backend_set_tensors_async_t)(ggml_backend_t backend, int n, struct ggml_tensor ** tensors, const void ** data, const size_t * sizes);

// copies the non-weight inputs of a split; returns true when an async copy may still read host memory
static bool ggml_backend_sched_copy_split_inputs(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split) {
    const int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];

    // the small host inputs that would take the async path one by one go to the backend in one call, when it can
    // (GGML_SCHED_INPUT_BATCH=0 disables it)
    static const bool batch_enabled = [] {
        const char * e = getenv("GGML_SCHED_INPUT_BATCH");
        return e == nullptr || atoi(e) != 0;
    }();
    constexpr int max_batch = 64;
    struct ggml_tensor * batch_src[max_batch];
    struct ggml_tensor * batch_dst[max_batch];
    const void *         batch_data[max_batch];
    size_t               batch_size[max_batch];
    int                  n_batch = 0;

    // only when the scheduler drives a single GPU (multi-GPU launches copy their inputs with events, see below)
    int n_gpu = 0;
    if (batch_enabled && sched->fast_async_host_input[split_backend_id] && sched->events[split_backend_id][sched->cur_copy] == NULL) {
        for (int b = 0; b < sched->n_backends; b++) {
            ggml_backend_dev_t dev = ggml_backend_get_device(sched->backends[b]);
            n_gpu += dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
        }
    }

    // the proc is looked up once per backend (one-entry cache per thread)
    ggml_backend_set_tensors_async_t set_tensors_async = nullptr;
    if (n_gpu == 1) {
        static thread_local ggml_backend_t                   cached_backend = nullptr;
        static thread_local ggml_backend_set_tensors_async_t cached_fn      = nullptr;
        if (cached_backend != split_backend) {
            ggml_backend_dev_t dev = ggml_backend_get_device(split_backend);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            cached_fn      = reg ? (ggml_backend_set_tensors_async_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_tensors_async") : nullptr;
            cached_backend = split_backend;
        }
        set_tensors_async = cached_fn;
    }

    if (set_tensors_async != nullptr) {
        const bool prefetch_split = split == &sched->splits[sched->prefetch_split];
        for (int input_id = 0; input_id < split->n_inputs && n_batch < max_batch; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id].tensor;
            if (ggml_backend_sched_is_host_weight(input) || !ggml_backend_sched_split_input_requires_copy(sched, &split->inputs[input_id])) {
                continue;
            }
            bool prefetched = false;
            for (int i = 0; prefetch_split && i < sched->n_prefetched; i++) {
                prefetched |= sched->prefetched[i] == input;
            }
            ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
            ggml_backend_buffer_t input_buf = input->view_src ? input->view_src->buffer : input->buffer;
            if (prefetched || ggml_backend_dev_type(ggml_backend_get_device(input_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU ||
                    !ggml_backend_buffer_is_host(input_buf) || ggml_nbytes(input) == 0) {
                continue;
            }
            batch_src[n_batch]  = input;
            batch_dst[n_batch]  = ggml_backend_sched_split_input_copy(sched, split, input_id);
            batch_data[n_batch] = input->data;
            batch_size[n_batch] = ggml_nbytes(input);
            n_batch++;
        }
        if (n_batch >= 2 && !set_tensors_async(split_backend, n_batch, batch_dst, batch_data, batch_size)) {
            n_batch = 0;
        }
        if (n_batch < 2) {
            n_batch = 0;
        }
    }

    bool host_read_pending = false;
    for (int input_id = 0; input_id < split->n_inputs; input_id++) {
        struct ggml_tensor * input = split->inputs[input_id].tensor;
        if (!ggml_backend_sched_is_host_weight(input) && ggml_backend_sched_split_input_requires_copy(sched, &split->inputs[input_id])) {
            bool done = false;
            for (int i = 0; i < n_batch && !done; i++) {
                done = batch_src[i] == input;
            }
            if (!done) {
                host_read_pending |= ggml_backend_sched_copy_input(sched, split, input_id);
            }
        }
    }
    return host_read_pending;
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    struct ggml_backend_sched_split * splits = sched->splits;

    int prev_backend_id = -1;

    sched->copy_ready   = NULL;
    sched->copy_graph   = NULL;
    sched->split_start  = 0;
    sched->early_split  = -1;
    sched->early_weight = NULL;
    sched->early_after  = 0;

    for (int b = 0; b < sched->n_backends; b++) {
        struct ggml_backend_sched_prefetch * pf = &sched->pf[b];
        pf->issued   = 0;
        pf->consumed = 0;
        pf->retired  = 0;
        // the copies of this graph run after the work queued on the backend before it (e.g. earlier graphs writing memory a copy callback reads)
        if (sched->pf_active && pf->n_async > 0 && pf->start != NULL) {
            ggml_backend_event_record(pf->start, sched->backends[b]);
            ggml_backend_event_wait(pf->copy_backend, pf->start);
            pf->pending = true;
        }
    }

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        sched->expert_split = split_id;
        ggml_sched_expert_join join { sched };
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];

        if (sched->pf_active) {
            ggml_backend_sched_prefetch_issue(sched);
        }

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits
        if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
            if (sched->events[prev_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_synchronize(sched->events[prev_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_synchronize(sched->backends[prev_backend_id]);
            }
        }

        // copy the input tensors to the split backend
        // the weights in host memory are copied last, so that the copy callback can read the other inputs of the split
        const bool host_read_pending = ggml_backend_sched_copy_split_inputs(sched, split);
        // the host data of async copies can be overwritten by later splits or by the user after this function returns
        if (host_read_pending) {
            if (split_backend_id == sched->ahead_backend && ggml_backend_sched_ahead_ok(sched) && !ggml_backend_sched_host_split_after(sched, split_id)) {
                ggml_backend_event_record(sched->ahead_inputs, split_backend);
                sched->ahead_pending = true;
                sched->n_ahead_queued++;
            } else {
                ggml_backend_synchronize(split_backend);
            }
        }
        // after the copies above, which may read host memory reused by the copies of the next split
        // before the weights, whose copy callback may queue large uploads
        ggml_backend_sched_prefetch_inputs(sched, split_id);
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id].tensor;
            if (ggml_backend_sched_is_host_weight(input) && ggml_backend_sched_split_input_requires_copy(sched, &split->inputs[input_id])) {
                if (split->pf_async && ggml_backend_sched_prefetch_is_bound(sched, split, input_id)) {
                    continue; // already issued on the copy queue
                }
                ggml_backend_sched_copy_input(sched, split, input_id);
            }
        }
        if (sched->callback_compute != NULL) {
            sched->callback_compute(split_backend, sched->callback_compute_user_data);
        }

        const bool pf_split = sched->pf_active && split->pf_ordinal >= 0;
        const int  pf_slot  = pf_split ? split->pf_ordinal % sched->pf_depth : -1;
        if (pf_split) {
            GGML_ASSERT(sched->pf[split_backend_id].consumed == split->pf_ordinal);
            GGML_ASSERT(sched->pf[split_backend_id].issued    > split->pf_ordinal);
            if (split->pf_async) {
                ggml_backend_event_wait(split_backend, sched->pf[split_backend_id].ready[pf_slot]);
            }
        }

        if (!sched->callback_eval) {
            sched->early_after = 0;
            if (sched->callback_early_readback != NULL && sched->n_copies == 1 &&
                    split_id + 1 < sched->n_splits && split_backend->iface.get_tensor_async != NULL &&
                    split_backend->iface.event_record != NULL) {
                struct ggml_backend_sched_split * next = &splits[split_id + 1];
                if (next->backend_id == split_backend_id && !next->pf_async &&
                        sched->events[split_backend_id][sched->cur_copy] == NULL) {
                    const struct ggml_tensor * next_w     = NULL;
                    const struct ggml_tensor * next_w_cpy = NULL;
                    int n_host_weights = 0;
                    for (int j = 0; j < next->n_inputs; j++) {
                        struct ggml_tensor * in = next->inputs[j].tensor;
                        if (ggml_backend_sched_is_host_weight(in) &&
                                ggml_backend_sched_split_input_requires_copy(sched, &next->inputs[j])) {
                            next_w     = in;
                            next_w_cpy = ggml_backend_sched_split_input_copy(sched, next, j);
                            n_host_weights++;
                        }
                    }
                    int node_after = 0;
                    const struct ggml_tensor * rd_src = NULL;
                    void * rd_dst = NULL;
                    ggml_backend_event_t rd_ev = NULL;
                    if (n_host_weights == 1 &&
                            sched->callback_early_readback(split_backend, &split->graph, &next->graph,
                                next_w, next_w_cpy, &node_after, &rd_src, &rd_dst, &rd_ev,
                                sched->callback_early_readback_user_data)) {
                        const int min_after = sched->copy_ready ? sched->copy_before : sched->split_start;
                        if (node_after > min_after && node_after < split->graph.n_nodes &&
                                rd_src != NULL && rd_dst != NULL && rd_ev != NULL) {
                            sched->early_split  = split_id + 1;
                            sched->early_weight = next_w;
                            sched->early_after  = node_after;
                            sched->early_src    = rd_src;
                            sched->early_dst    = rd_dst;
                            sched->early_event  = rd_ev;
                        }
                    }
                }
            }
            enum ggml_status ec = ggml_backend_sched_run_split(sched, split_backend, split);
            if (ec != GGML_STATUS_SUCCESS) {
                ggml_backend_sched_prefetch_drain(sched);
                return ec;
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    ggml_backend_sched_prefetch_drain(sched);
                    return ec;
                }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                if (need) {
                    ggml_backend_synchronize(split_backend);
                }

                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        // the slots whose last reader is this split can be refilled once it has been computed
        if (sched->pf_active) {
            struct ggml_backend_sched_prefetch * pf = &sched->pf[split_backend_id];
            pf->consumed += pf_split ? 1 : 0;
            bool retired = false;
            while (pf->retired < pf->consumed && splits[pf->split_ids[pf->retired]].pf_last <= split_id) {
                ggml_backend_event_record(pf->retire[pf->retired % sched->pf_depth], split_backend);
                pf->retired++;
                retired = true;
            }
            if (retired) {
                ggml_backend_sched_prefetch_issue(sched);
            }
        }

        prev_backend_id = split_backend_id;
    }

    return GGML_STATUS_SUCCESS;
}

// the tensors already in the hash table keep their backend assignment (e.g. ggml_backend_sched_set_tensor_backend) and the backend ids of the previous graph are kept
// the tensor copies are not kept, the ones created by the split live in the context buffer freed below
static void ggml_backend_sched_set_graph_size(ggml_backend_sched_t sched, size_t graph_size) {
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph_size);

    const size_t n_copies = sched->n_backends * sched->n_copies;

    int                 * backend_ids   = (int *) malloc(hash_set.size * sizeof(int));
    struct ggml_tensor ** copies        = (ggml_tensor **) malloc(hash_set.size * n_copies * sizeof(struct ggml_tensor *));
    bool                * requires_copy = (bool *) malloc(hash_set.size * sizeof(bool));
    GGML_ASSERT(backend_ids != NULL && copies != NULL && requires_copy != NULL);

    memset(backend_ids,   -1, hash_set.size * sizeof(int));
    memset(copies,         0, hash_set.size * n_copies * sizeof(struct ggml_tensor *));
    memset(requires_copy,  0, hash_set.size * sizeof(bool));

    for (size_t i = 0; i < sched->hash_set.size; i++) {
        if (!ggml_bitset_get(sched->hash_set.used, i)) {
            continue;
        }
        const size_t j = ggml_hash_insert(&hash_set, sched->hash_set.keys[i]);
        backend_ids[j]   = sched->hv_tensor_backend_ids[i];
        requires_copy[j] = sched->hv_tensor_requires_copy[i];
    }

    ggml_hash_set_free(&sched->hash_set);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->hv_tensor_requires_copy);

    sched->hash_set                = hash_set;
    sched->hv_tensor_backend_ids   = backend_ids;
    sched->hv_tensor_copies        = copies;
    sched->hv_tensor_requires_copy = requires_copy;
    // a later reset shrinks hash_set.size to hash_size_small again, if it is still smaller
    sched->hash_size_full          = hash_set.size;
    if (sched->hash_size_small >= sched->hash_size_full) {
        sched->hash_size_small = 0;
    }

    if (sched->fit_context) {
        return; // the ids and the context buffer are sized for each graph when it is split
    }

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    ggml_backend_sched_grow_ids(sched, graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2);

    free(sched->context_buffer);
    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);
    GGML_ASSERT(sched->context_buffer != NULL);
}

static void ggml_backend_sched_fit_graph(ggml_backend_sched_t sched, const struct ggml_cgraph * graph) {
    const size_t n = graph->n_nodes + graph->n_leafs;
    if (sched->hash_set.size >= n) {
        return;
    }
    if (sched->is_reset && sched->hash_set.size < sched->hash_size_full && sched->hash_size_full >= n) {
        // the small hash size is in use and the graph fits the full one: the reset table is empty, no entries to move
        sched->hash_set.size = sched->hash_size_full;
        return;
    }
    // the previous graph may still use the split inputs in the context buffer
    // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    // twice the size keeps the hash table at most half full, as the hash table of a graph
    ggml_backend_sched_set_graph_size(sched, 2*n);
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
    sched->alloc_headroom = SIZE_MAX;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;

    const char * GGML_SCHED_FIT_CONTEXT = getenv("GGML_SCHED_FIT_CONTEXT");
    sched->fit_context = GGML_SCHED_FIT_CONTEXT == NULL || atoi(GGML_SCHED_FIT_CONTEXT) != 0;

    ggml_backend_sched_set_graph_size(sched, graph_size);
    sched->hash_size_small = 0;

    sched->graph_size      = 0;
    sched->prev_graph_size = 0;

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_get_device(backends[b]), &props);
        sched->fast_async_host_input[b] = props.caps.fast_async_host_input && backends[b]->iface.set_tensor_async != NULL && !ggml_backend_is_meta(backends[b]);

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    ggml_backend_sched_keep_plans_of_copies(sched);
    sched->op_offload = op_offload;

    {
        const char * GGML_SCHED_PREFETCH           = getenv("GGML_SCHED_PREFETCH");
        const char * GGML_SCHED_PREFETCH_DEPTH     = getenv("GGML_SCHED_PREFETCH_DEPTH");
        sched->pf_mode      = GGML_SCHED_PREFETCH           ? atoi(GGML_SCHED_PREFETCH)           : 1;
        sched->pf_depth     = GGML_SCHED_PREFETCH_DEPTH     ? atoi(GGML_SCHED_PREFETCH_DEPTH)     : 2;
        sched->pf_depth     = std::min(std::max(sched->pf_depth, 1), GGML_SCHED_MAX_PREFETCH_DEPTH);
        sched->pf_depth_init = sched->pf_depth;
        const char * GGML_SCHED_PREFETCH_HEADROOM_MIB = getenv("GGML_SCHED_PREFETCH_HEADROOM_MIB");
        sched->pf_headroom  = (size_t) (GGML_SCHED_PREFETCH_HEADROOM_MIB ? std::max(0, atoi(GGML_SCHED_PREFETCH_HEADROOM_MIB)) : 512)*1024*1024;
    }

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    ggml_backend_sched_free_ext_plans(sched);
    if (sched == NULL) {
        return;
    }
    if (sched->expert_copy) {
        ggml_backend_synchronize(sched->expert_copy);
        ggml_backend_free(sched->expert_copy);
    }
    ggml_backend_event_free(sched->expert_start);
    ggml_backend_event_free(sched->expert_done);
    if (sched->ahead_pending) {
        ggml_backend_event_synchronize(sched->ahead_inputs);
    }
    if (sched->n_ahead > 0) {
        GGML_LOG_INFO("%s: prepared ahead: %" PRId64 " graphs planned, %" PRId64 " queued without a wait for the device\n", __func__, sched->n_ahead, sched->n_ahead_queued);
    }
    ggml_backend_event_free(sched->ahead_inputs);
    ggml_backend_event_free(sched->ahead_done);
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
        ggml_backend_event_free(sched->prefetch_events[b]);
    }
    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->pf[b].copy_backend != NULL) {
            ggml_backend_synchronize(sched->pf[b].copy_backend);
        }
        ggml_backend_sched_prefetch_release(sched, b);
        free(sched->pf[b].split_ids);
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->hv_tensor_requires_copy);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched);
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        if (sched->hash_set.size > (1u << 15)) {
            // every per-tensor entry is written through hash_id, which marks it used: clear only those
            const size_t n_words = ggml_bitset_size(sched->hash_set.size);
            const size_t per     = (size_t) sched->n_backends * sched->n_copies;
            for (size_t w = 0; w < n_words; ++w) {
                ggml_bitset_t bits = sched->hash_set.used[w];
                while (bits) {
                    const size_t i = (w << BITSET_SHR) + (size_t) ggml_bitset_ctz(bits);
                    bits &= bits - 1;
                    sched->hv_tensor_backend_ids[i]   = -1;
                    sched->hv_tensor_requires_copy[i] = false;
                    memset(sched->hv_tensor_copies + i*per, 0, per * sizeof(struct ggml_tensor *));
                }
            }
            ggml_hash_set_reset(&sched->hash_set);
        } else {
            ggml_hash_set_reset(&sched->hash_set);
            memset(sched->hv_tensor_backend_ids,  -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
            memset(sched->hv_tensor_copies,        0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
            memset(sched->hv_tensor_requires_copy, 0, sched->hash_set.size * sizeof(sched->hv_tensor_requires_copy[0]));
        }
        sched->is_reset = true;
    }
    if (sched->hash_size_small > 0) {
        sched->hash_set.size = sched->hash_size_small;
    }
    sched->is_alloc = false;
}

void ggml_backend_sched_set_hash_size_small(ggml_backend_sched_t sched, size_t graph_size) {
    GGML_ASSERT(sched);
    ggml_backend_sched_reset(sched);
    const size_t s = graph_size > 0 ? ggml_hash_size(graph_size) : 0;
    sched->hash_size_small = s > 0 && s < sched->hash_size_full ? s : 0;
    sched->hash_set.size   = sched->hash_size_small > 0 ? sched->hash_size_small : sched->hash_size_full;
}

void ggml_backend_sched_use_full_hash(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    GGML_ASSERT(sched->is_reset && "ggml_backend_sched_use_full_hash: call it right after ggml_backend_sched_reset");
    sched->hash_set.size = sched->hash_size_full;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT(sizes);
    ggml_backend_sched_fit_graph(sched, measure_graph);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);
    ggml_backend_sched_add_ext_sizes add_ext_sizes = { sched, sizes };

    ggml_backend_sched_prefetch_bind(sched, /*dry =*/ true);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);

    // the staging slots of the prefetched weights
    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->pf[b].n_bound > 0) {
            sizes[b] += sched->pf[b].staging;
        }
    }

    // like ggml_backend_sched_reserve: the copies of the measured graph hold placeholder addresses
    ggml_backend_sched_reset(sched);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    ggml_backend_sched_fit_graph(sched, measure_graph);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_backend_sched_prefetch_bind(sched, /*dry =*/ false);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        // retry without the staging memory
        if (!ggml_backend_sched_prefetch_disable(sched) ||
            !ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            return false;
        }
    } else if (ggml_backend_sched_prefetch_drop_low_headroom(sched)) {
        // the arena would take the memory the backends allocate while computing: dropped on that device
        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            return false;
        }
    }
    sched->pf_check = false;

    ggml_backend_sched_reset(sched);

    return true;
}

ggml_backend_sched_t ggml_backend_sched_new_child(
        ggml_backend_sched_t parent,
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(parent && n_backends == parent->n_backends);

    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, n_backends, graph_size, parallel, op_offload);

    for (int i = 0; i < n_backends; i++) {
        GGML_ASSERT(ggml_backend_get_device(sched->backends[i]) == ggml_backend_get_device(parent->backends[i]));
        GGML_ASSERT(sched->bufts[i] == parent->bufts[i]);
    }

    ggml_gallocr_free(sched->galloc);
    sched->galloc = ggml_gallocr_new_child(parent->galloc);
    ggml_backend_sched_keep_plans_of_copies(sched);

    return sched;
}

bool ggml_backend_sched_can_reuse(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->is_alloc && ggml_gallocr_can_reuse(sched->galloc);
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    ggml_backend_sched_fit_graph(sched, graph);
    GGML_ASSERT(!sched->is_alloc);

    const int cur_copy_prev = sched->cur_copy;
    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    ggml_backend_sched_split_graph(sched, graph);

    sched->alloc_over = 0;
    sched->alloc_pending = 0;
    if (sched->alloc_limit_on) {
        // measured with the prefetched copies bound as placeholders; otherwise a too large graph would drop the prefetch for good
        ggml_backend_sched_prefetch_bind(sched, /*dry =*/ true);
        size_t sizes[GGML_SCHED_MAX_BACKENDS] = { 0 };
        // with a kept plan nothing grows
        if (!ggml_gallocr_has_plan(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            ggml_gallocr_measure_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
        }
        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, j);
                if (input_cpy != NULL && input_cpy->data != NULL && input_cpy->buffer == NULL && input_cpy->view_src == NULL) {
                    input_cpy->data   = NULL;
                    input_cpy->buffer = NULL;
                }
            }
        }
        // a layer-major group sets its own limit (alloc_headroom), otherwise the staging headroom as before
        const size_t headroom = sched->alloc_headroom != SIZE_MAX ? sched->alloc_headroom : [&] {
            const size_t headroom = std::max<size_t>(sched->pf_headroom, (size_t) 512 << 20);
            return headroom;
        }();
        size_t over = 0;
        size_t over_pending = 0;
        for (int b = 0; b < sched->n_backends; b++) {
            ggml_backend_dev_t dev = sched->backends[b]->device;
            if (dev == NULL || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                continue;
            }
            const size_t cur = ggml_gallocr_get_buffer_size(sched->galloc, b);
            if (sizes[b] <= cur) {
                continue;
            }
            const size_t grow = sizes[b] - cur;
            size_t free  = 0;
            size_t total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            // the staging arena the bind below still allocates comes out of the same free memory (measured: the dry bind sized it)
            size_t pending = 0;
            if (sched->alloc_limit_staging) {
                const struct ggml_backend_sched_prefetch * pf = &sched->pf[b];
                const size_t have = pf->arena != NULL ? pf->arena_size : 0;
                pending = pf->n_bound > 0 && pf->staging > have ? pf->staging - have : 0;
            }
            free = free > pending ? free - pending : 0;
            const size_t allow = std::min(sched->alloc_limit, free > headroom ? free - headroom : 0);
            if (grow > allow) {
                over = std::max(over, grow);
                over_pending = std::max(over_pending, pending);
            }
        }
        if (over > 0) {
            sched->alloc_over = over;
            sched->alloc_pending = over_pending;
            sched->next_copy  = sched->cur_copy;
            sched->cur_copy   = cur_copy_prev;
            return false;
        }
    }

    ggml_backend_sched_prefetch_bind(sched, /*dry =*/ false);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        // retry without the staging memory
        if (!ggml_backend_sched_prefetch_disable(sched) || !ggml_backend_sched_alloc_splits(sched)) {
            return false;
        }
    }

    sched->is_alloc = true;

    return true;
}

// the split and allocation of one graph: the scheduler tables, the graph copy and the split context (input copies) as they were after
// ggml_backend_sched_alloc_graph; the tensors of the graph itself are not saved, they keep their sources and addresses until the
// caller changes them
struct ggml_backend_sched_plan {
    ggml_backend_sched_t sched;
    uint64_t             generation; // ggml_gallocr_get_generation at save

    const char *      ctx_buffer; // the buffer of the split context, which the tensors below point into
    std::vector<char> ctx_bytes; // the used part of the split context

    size_t                            hash_size;
    std::vector<size_t>               h_idx; // used hash slots
    std::vector<struct ggml_tensor *> h_key;
    std::vector<int>                  h_bid;
    std::vector<char>                 h_req;
    std::vector<struct ggml_tensor *> h_cpy; // [h_idx.size()][n_backends]

    struct ggml_tensor **             graph_nodes; // the arrays of the graph copy, which the split views point into
    struct ggml_tensor **             graph_leafs;
    std::vector<struct ggml_tensor *> nodes;
    std::vector<struct ggml_tensor *> leafs;

    std::vector<struct ggml_backend_sched_split>   splits;
    std::vector<std::vector<struct ggml_backend_sched_split_input>> split_inputs;
    std::vector<struct ggml_tensor *>                               graph_inputs;
};

ggml_backend_sched_plan_t ggml_backend_sched_plan_save(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // a scheduler that shares the buffers replaced them since this graph was allocated: its tensors point to freed buffers
    if (sched->is_alloc && !ggml_gallocr_can_reuse(sched->galloc)) {
        return NULL;
    }
    // weights copied between backends may have state of their own beside the split (a host weight prefetch): such graphs are split and
    // allocated each time, and a plan is not restored over them
    if (!sched->is_alloc || sched->n_copies != 1 || sched->ctx == NULL || sched->copies_weights) {
        return NULL;
    }
    // a meta backend (-sm tensor) maps each tensor to its per-device tensors when the graph is allocated: a restored graph would read
    // the maps of the graph allocated last
    for (int b = 0; b < sched->n_backends; b++) {
        ggml_backend_dev_t dev = ggml_backend_get_device(sched->backends[b]);
        if (dev != NULL && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META) {
            return NULL;
        }
    }

    auto * p = new ggml_backend_sched_plan();
    p->sched      = sched;
    p->generation = ggml_gallocr_get_generation(sched->galloc);

    p->ctx_buffer = sched->context_buffer;
    p->ctx_bytes.assign(sched->context_buffer, sched->context_buffer + ggml_used_mem(sched->ctx));

    const size_t n_backends = sched->n_backends;
    p->hash_size = sched->hash_set.size;
    for (size_t w = 0; w < ggml_bitset_size(sched->hash_set.size); ++w) {
        ggml_bitset_t bits = sched->hash_set.used[w];
        for (size_t b = 0; bits != 0; ++b, bits >>= 1) {
            if (!(bits & 1)) {
                continue;
            }
            const size_t i = (w << BITSET_SHR) + b;
            p->h_idx.push_back(i);
            p->h_key.push_back(sched->hash_set.keys[i]);
            p->h_bid.push_back(sched->hv_tensor_backend_ids[i]);
            p->h_req.push_back(sched->hv_tensor_requires_copy[i]);
            p->h_cpy.insert(p->h_cpy.end(), sched->hv_tensor_copies + i*n_backends, sched->hv_tensor_copies + (i + 1)*n_backends);
        }
    }

    p->graph_nodes = sched->graph.nodes;
    p->graph_leafs = sched->graph.leafs;
    p->nodes.assign(sched->graph.nodes, sched->graph.nodes + sched->graph.n_nodes);
    p->leafs.assign(sched->graph.leafs, sched->graph.leafs + sched->graph.n_leafs);

    p->splits.assign(sched->splits, sched->splits + sched->n_splits);
    p->split_inputs.resize(sched->n_splits);
    for (int i = 0; i < sched->n_splits; i++) {
        p->split_inputs[i].assign(sched->splits[i].inputs, sched->splits[i].inputs + sched->splits[i].n_inputs);
    }
    p->graph_inputs.assign(sched->graph_inputs, sched->graph_inputs + sched->n_graph_inputs);

    return p;
}

bool ggml_backend_sched_plan_restore(ggml_backend_sched_t sched, ggml_backend_sched_plan_t p) {
    GGML_ASSERT(sched);
    if (p == NULL || p->sched != sched || sched->is_alloc || sched->n_copies != 1 || sched->copies_weights ||
        p->generation  != ggml_gallocr_get_generation(sched->galloc) || p->hash_size != sched->hash_set.size ||
        p->graph_nodes != sched->graph.nodes || p->graph_leafs != sched->graph.leafs || p->ctx_buffer != sched->context_buffer) {
        return false;
    }

    // the input copies of this graph go back in place in the split context's buffer; the context's own records are those of the graph
    // split last, so it is dropped (the next split creates it again on the same buffer)
    ggml_free(sched->ctx);
    sched->ctx = NULL;
    memcpy(sched->context_buffer, p->ctx_bytes.data(), p->ctx_bytes.size());

    if (!sched->is_reset) {
        ggml_backend_sched_reset(sched);
    }
    const size_t n_backends = sched->n_backends;
    for (size_t k = 0; k < p->h_idx.size(); ++k) {
        const size_t i = p->h_idx[k];
        ggml_bitset_set(sched->hash_set.used, i);
        sched->hash_set.keys[i]            = p->h_key[k];
        sched->hv_tensor_backend_ids[i]    = p->h_bid[k];
        sched->hv_tensor_requires_copy[i]  = p->h_req[k];
        memcpy(sched->hv_tensor_copies + i*n_backends, p->h_cpy.data() + k*n_backends, n_backends*sizeof(struct ggml_tensor *));
    }

    // the backend ids and graph sizes are left as they are: they describe the graph the allocator holds, the next allocation compares
    // against them
    sched->graph.n_nodes = (int) p->nodes.size();
    sched->graph.n_leafs = (int) p->leafs.size();
    memcpy(sched->graph.nodes, p->nodes.data(), p->nodes.size()*sizeof(struct ggml_tensor *));
    memcpy(sched->graph.leafs, p->leafs.data(), p->leafs.size()*sizeof(struct ggml_tensor *));

    const int n_splits = (int) p->splits.size();
    if (sched->splits_capacity < n_splits) {
        auto * splits = (struct ggml_backend_sched_split *) realloc(sched->splits, n_splits*sizeof(struct ggml_backend_sched_split));
        GGML_ASSERT(splits != NULL);
        memset(splits + sched->splits_capacity, 0, (n_splits - sched->splits_capacity)*sizeof(struct ggml_backend_sched_split));
        sched->splits          = splits;
        sched->splits_capacity = n_splits;
    }
    for (int i = 0; i < n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        struct ggml_backend_sched_split_input * inputs   = split->inputs;
        int                                     capacity = split->inputs_capacity;
        *split = p->splits[i];
        split->inputs          = inputs;
        split->inputs_capacity = capacity;
        split->n_inputs        = 0;
        while (split->inputs_capacity < (int) p->split_inputs[i].size()) {
            ggml_backend_sched_split_inputs_grow(split);
        }
        if (!p->split_inputs[i].empty()) {
            memcpy(split->inputs, p->split_inputs[i].data(), p->split_inputs[i].size()*sizeof(struct ggml_backend_sched_split_input));
        }
        split->n_inputs = (int) p->split_inputs[i].size();
    }
    sched->n_splits = n_splits;

    while (sched->graph_inputs_capacity < (int) p->graph_inputs.size()) {
        ggml_backend_sched_graph_inputs_grow(sched);
    }
    if (!p->graph_inputs.empty()) {
        memcpy(sched->graph_inputs, p->graph_inputs.data(), p->graph_inputs.size()*sizeof(struct ggml_tensor *));
    }
    sched->n_graph_inputs = (int) p->graph_inputs.size();

    sched->cur_copy  = 0;
    sched->next_copy = 0;
    sched->is_reset  = false;
    sched->is_alloc  = true;

    return true;
}

void ggml_backend_sched_plan_free(ggml_backend_sched_plan_t plan) {
    delete plan;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    // allocating the graph again would not help: its tensors keep the addresses in the freed buffers
    if (sched->is_alloc && !ggml_gallocr_can_reuse(sched->galloc)) {
        GGML_LOG_ERROR("%s: a scheduler that shares the compute buffers replaced them after this graph was allocated\n", __func__);
        return GGML_STATUS_FAILED;
    }
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    return ggml_backend_sched_compute_splits(sched);
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    ggml_backend_sched_prefetch_drain(sched);
    sched->ahead_pending = false;
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
void ggml_backend_sched_set_prepare_ahead(ggml_backend_sched_t sched, bool enable) {
    GGML_ASSERT(sched);
    if (sched->ahead == enable) {
        return;
    }
    ggml_backend_sched_inputs_wait(sched);
    sched->ahead = enable;
    // unknown until the next graph is split
    sched->ahead_dev_input = true;
    sched->ahead_weights   = true;
    if (!enable || sched->ahead_inputs != NULL) {
        return;
    }
    int gpu = -1;
    int n_other = 0;
    for (int b = 0; b < sched->n_backends; b++) {
        ggml_backend_dev_t dev = sched->backends[b]->device;
        const bool cpu = dev != NULL && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        gpu = cpu ? gpu : b;
        n_other += !cpu;
    }
    sched->ahead_backend = -1;
    if (n_other == 1 && sched->n_copies == 1 && sched->fast_async_host_input[gpu] && sched->backends[gpu]->iface.event_record != NULL &&
            sched->backends[gpu]->iface.event_wait != NULL && !ggml_backend_buft_is_host(sched->bufts[gpu])) {
        sched->ahead_inputs = ggml_backend_event_new(sched->backends[gpu]->device);
        sched->ahead_done   = ggml_backend_event_new(sched->backends[gpu]->device);
        if (sched->ahead_inputs != NULL && sched->ahead_done != NULL) {
            sched->ahead_backend = gpu;
        }
    }
    static std::atomic<bool> logged { false };
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: graphs are %s\n", __func__, sched->ahead_backend >= 0 ? "prepared while the device computes the last one" :
                "not prepared ahead here (one device with events and asynchronous inputs is needed)");
    }
}

void ggml_backend_sched_inputs_wait(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    if (sched->ahead && sched->ahead_dev_input) {
        // the inputs are written past the queue of the device
        for (int i = 0; i < sched->n_backends; i++) {
            ggml_backend_synchronize(sched->backends[i]);
        }
        sched->ahead_pending = false;
    }
    if (sched->ahead_pending) {
        ggml_backend_event_synchronize(sched->ahead_inputs);
        sched->ahead_pending = false;
    }
}

void ggml_backend_sched_follow(ggml_backend_sched_t sched, ggml_backend_sched_t other) {
    GGML_ASSERT(sched && other);
    const int b = sched->ahead_backend;
    if (!ggml_backend_sched_ahead_ok(sched) || !ggml_backend_sched_ahead_ok(other) || other->ahead_backend != b ||
            sched->backends[b]->device != other->backends[b]->device) {
        ggml_backend_sched_synchronize(other);
        return;
    }
    // the host inputs share a buffer too
    if (other->ahead_pending) {
        ggml_backend_event_synchronize(other->ahead_inputs);
        other->ahead_pending = false;
    }
    if (sched->backends[b] != other->backends[b]) {
        ggml_backend_event_record(other->ahead_done, other->backends[b]);
        ggml_backend_event_wait(sched->backends[b], other->ahead_done);
    }
}

// SPDX-SnippetEnd

void ggml_backend_sched_set_compute_callback(ggml_backend_sched_t sched, ggml_backend_sched_compute_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_compute = callback;
    sched->callback_compute_user_data = user_data;
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

// the copies of the allocated graph were selected with the old callbacks: the regular path fills their slots until the next allocation
static void ggml_backend_sched_prefetch_invalidate(ggml_backend_sched_t sched) {
    for (int i = 0; i < sched->n_splits; i++) {
        sched->splits[i].pf_async = false;
    }
    // no copy is issued on the copy queues: the computation does not order them after the compute queues either
    for (int b = 0; b < sched->n_backends; b++) {
        sched->pf[b].n_async = 0;
    }
}

void ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    if (sched->callback_copy != callback || sched->callback_copy_user_data != user_data) {
        ggml_backend_sched_prefetch_invalidate(sched);
    }
    sched->callback_copy = callback;
    sched->callback_copy_user_data = user_data;
}

void ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_realloc = callback;
    sched->callback_realloc_user_data = user_data;
}

void ggml_backend_sched_set_reuse_weight_copies(ggml_backend_sched_t sched, bool enable) {
    GGML_ASSERT(sched);
    sched->reuse_weight_copies = enable;
}

void ggml_backend_sched_release_buffers(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    ggml_backend_sched_synchronize(sched);
    ggml_backend_sched_prefetch_drain(sched);
    for (int b = 0; b < sched->n_backends; b++) {
        struct ggml_backend_sched_prefetch * pf = &sched->pf[b];
        if (pf->arena != NULL) {
            ggml_backend_buffer_free(pf->arena);
            pf->arena      = NULL;
            pf->arena_size = 0;
        }
    }
    ggml_backend_sched_reset(sched);
    ggml_gallocr_release(sched->galloc);
}

size_t ggml_backend_sched_get_compute_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    const int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

bool ggml_backend_sched_alloc_released(ggml_backend_sched_t sched, ggml_backend_t backend, size_t size) {
    GGML_ASSERT(sched);
    GGML_ASSERT(!sched->is_alloc);
    const int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    return ggml_gallocr_alloc_released(sched->galloc, backend_index, size);
}

void ggml_backend_sched_raise_alloc_limit(ggml_backend_sched_t sched, size_t max_grow) {
    GGML_ASSERT(sched);
    sched->alloc_limit = std::max(sched->alloc_limit, max_grow);
}

void ggml_backend_sched_set_alloc_limit(ggml_backend_sched_t sched, bool enable, size_t max_grow) {
    GGML_ASSERT(sched);
    sched->alloc_limit_on = enable;
    sched->alloc_limit    = max_grow;
    // these graphs (prompts read in layer groups) each need more room than the last one: hardly any kept plan fits, and to compare and store
    // the plans of such large graphs costs more than it saves
    ggml_gallocr_pause_plans(sched->galloc, enable);
}

void ggml_backend_sched_set_alloc_headroom(ggml_backend_sched_t sched, size_t headroom) {
    GGML_ASSERT(sched);
    sched->alloc_headroom = headroom;
}

void ggml_backend_sched_set_alloc_limit_staging(ggml_backend_sched_t sched, bool enable) {
    GGML_ASSERT(sched);
    sched->alloc_limit_staging = enable;
}

size_t ggml_backend_sched_get_alloc_pending(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->alloc_pending;
}

size_t ggml_backend_sched_get_alloc_over(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->alloc_over;
}

void ggml_backend_sched_set_prefetch_callback(ggml_backend_sched_t sched, ggml_backend_sched_prefetch_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    if (sched->callback_prefetch != callback || sched->callback_prefetch_user_data != user_data) {
        ggml_backend_sched_prefetch_invalidate(sched);
    }
    sched->callback_prefetch = callback;
    sched->callback_prefetch_user_data = user_data;
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

int ggml_backend_sched_prefetch_rearm(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    int n = 0;
    for (int b = 0; b < sched->n_backends; b++) {
        struct ggml_backend_sched_prefetch * pf = &sched->pf[b];
        if (pf->checked && pf->eligible && pf->failed) {
            // the copy queue, its events and the arena were released with the failure: the next graph creates them again
            pf->failed = false;
            n++;
        }
    }
    return n;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    size_t size = ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
    size += ggml_backend_sched_ext_size(sched, backend_index);
    if (sched->pf[backend_index].arena != NULL) {
        size += ggml_backend_buffer_get_size(sched->pf[backend_index].arena);
    }
    return size;
}

int ggml_backend_sched_set_prefetch_depth(ggml_backend_sched_t sched, int depth) {
    GGML_ASSERT(sched);
    depth = depth <= 0 ? sched->pf_depth_init : std::min(depth, GGML_SCHED_MAX_PREFETCH_DEPTH);
    if (depth != sched->pf_depth) {
        // the copies in flight use the slots of the old depth
        ggml_backend_sched_prefetch_drain(sched);
        sched->pf_depth = depth;
    }
    return sched->pf_depth;
}

void ggml_backend_sched_set_prefetch_hold(ggml_backend_sched_t sched, bool hold) {
    GGML_ASSERT(sched);
    sched->pf_hold = hold;
}

void ggml_backend_sched_set_prefetch_headroom(ggml_backend_sched_t sched, size_t headroom) {
    GGML_ASSERT(sched);
    sched->pf_headroom = headroom;
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_FLASH_ATTN_EXT_BANDED:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_ARGMAX:
        case GGML_OP_CONV_2D:
        case GGML_OP_GATED_DELTA_NET:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}
