// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common.cuh"

// Clock keep-alive for multi-GPU splits that only fills waits (GGML_CUDA_KEEPALIVE_FILL=1, off by default).
//
// The sleep kernels of keepalive.cuh stay resident next to the device's own kernels. A cooperative launch that needs
// every SM (hc_mix_f32), or a compute stream that shares a hardware queue with them, then waits for them to retire.
// Here a one-thread kernel runs only while the device has nothing to do:
// - tail: after each graph, on a side stream behind every compute stream of the device, until the host queues more work;
// - bridge: on a cross-device copy, on the destination stream, until the source stream has finished the copy.
// Both poll a word in mapped host memory and end after 50 ms at most. A device whose compute stream cannot run past
// the side stream (probed once per stream) turns it off for itself.
//
// 1 = while 2+ CUDA devices compute, 2 = also with one device (testing). Leave GGML_CUDA_KEEPALIVE off with it.

// the host is about to queue work on the device: ends its tail. graph = a graph compute (called by
// ggml_cuda_keepalive_touch), which marks the device active
void ggml_cuda_keepalive_fill_wake(int physical_device, bool graph);

// a graph compute was queued on stream
void ggml_cuda_keepalive_fill_graph_done(int physical_device, cudaStream_t stream);

// a copy from src to dst was queued on src_stream, and dst_stream is about to wait for it
void ggml_cuda_keepalive_fill_bridge(int src_physical, cudaStream_t src_stream, int dst_physical, cudaStream_t dst_stream);
