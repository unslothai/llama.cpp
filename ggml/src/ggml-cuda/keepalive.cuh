// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// Clock keep-alive for multi-GPU splits on Windows.
//
// With a layer split each GPU computes only its share of every token and then waits for the others.
// On Windows (WDDM) the driver can read that as idle and keep the GPU in a low P-state with a low memory clock,
// which makes bandwidth-bound decode many times slower. While CUDA devices are computing, a
// background thread keeps one single-thread sleep kernel queued on each of them, on a separate stream with no
// dependencies, so the driver sees continuous work. It stops on its own about 0.2 s after the last graph.
//
// GGML_CUDA_KEEPALIVE: unset or 0 = off, 1 = on for any OS and device count. On a multi-GPU split it can slow decode, see keepalive-fill.cuh.
// GGML_CUDA_KEEPALIVE_PROMPT_PAUSE=1: pause it while a prompt graph runs (GGML_CUDA_KEEPALIVE_PROMPT_MIN tokens, default 128);
// GGML_CUDA_KEEPALIVE_YIELD=1: the sleep kernel waits with __nanosleep. Both default off (stock keep-alive).

struct ggml_cgraph;

// called at the start of every graph compute with the physical CUDA device id
void ggml_cuda_keepalive_touch(int physical_device);

// called once per graph compute after ggml_cuda_keepalive_touch, before the graph runs, with the graph (may be null); only reads it with GGML_CUDA_KEEPALIVE_PROMPT_PAUSE=1
void ggml_cuda_keepalive_graph(int physical_device, const struct ggml_cgraph * cgraph);
