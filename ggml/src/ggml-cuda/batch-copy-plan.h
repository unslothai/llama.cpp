// SPDX-License-Identifier: AGPL-3.0-only
// Staging plan for GGML_CUDA_BATCH_COPY_POOL (batch-copy.cu): host code only, so it can be tested without a GPU.
//
// A batch of tensor reads (or writes) goes through a small pinned staging buffer instead of registering the caller's
// memory: the batch is cut into chunks that fit the buffer, a read longer than the buffer is split, and every piece
// gets an aligned offset in the buffer. The GPU gathers (or scatters) the pieces of a chunk with one kernel, and the
// CPU copies the chunk between the staging buffer and the caller's memory as runs: pieces that are contiguous both in
// the caller's memory and in the buffer are one memcpy.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_batch_copy_plan_piece {
    size_t idx;    // the read/write of the batch this piece belongs to
    size_t offset; // byte offset inside that read/write
    size_t stage;  // byte offset in the staging buffer
    size_t size;
};

struct ggml_batch_copy_plan_run {
    uintptr_t host;  // caller memory
    size_t    stage; // byte offset in the staging buffer
    size_t    size;
};

struct ggml_batch_copy_plan_chunk {
    size_t first;     // pieces [first, first + count)
    size_t count;
    size_t run_first; // runs [run_first, run_first + run_count)
    size_t run_count;
    size_t bytes;     // staging bytes the chunk spans
};

struct ggml_batch_copy_plan {
    std::vector<ggml_batch_copy_plan_piece> pieces;
    std::vector<ggml_batch_copy_plan_run>   runs;
    std::vector<ggml_batch_copy_plan_chunk> chunks;
};

// sizes[i] bytes at host[i] for i < n; chunk_bytes: staging buffer size, a multiple of align; max_pieces: pieces per
// chunk (the descriptor buffer); align: staging offset alignment, a power of two. Zero-sized reads are skipped.
static inline void ggml_batch_copy_make_plan(
        const size_t * sizes, const void * const * host, size_t n,
        size_t chunk_bytes, size_t max_pieces, size_t align, ggml_batch_copy_plan & plan) {
    plan.pieces.clear();
    plan.runs.clear();
    plan.chunks.clear();

    ggml_batch_copy_plan_chunk cur = { 0, 0, 0, 0, 0 };

    auto close_chunk = [&]() {
        if (cur.count > 0) {
            cur.run_count = plan.runs.size() - cur.run_first;
            plan.chunks.push_back(cur);
        }
        cur = { plan.pieces.size(), 0, plan.runs.size(), 0, 0 };
    };

    for (size_t i = 0; i < n; ++i) {
        size_t off = 0;
        while (off < sizes[i]) {
            size_t stage = (cur.bytes + align - 1) & ~(align - 1);
            if (stage >= chunk_bytes || cur.count >= max_pieces) {
                close_chunk();
                stage = 0;
            }
            const size_t take = sizes[i] - off < chunk_bytes - stage ? sizes[i] - off : chunk_bytes - stage;
            const uintptr_t h = (uintptr_t) host[i] + off;

            plan.pieces.push_back({ i, off, stage, take });
            cur.count++;
            cur.bytes = stage + take;

            if (plan.runs.size() > cur.run_first) {
                auto & last = plan.runs.back();
                if (last.host + last.size == h && last.stage + last.size == stage) {
                    last.size += take;
                    off += take;
                    continue;
                }
            }
            plan.runs.push_back({ h, stage, take });
            off += take;
        }
    }
    close_chunk();
}
