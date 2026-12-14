// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// Clock keep-alive for multi-GPU splits on Windows.
//
// With a layer split each GPU computes only its share of every token and then waits for the others.
// On Windows (WDDM) the driver can read that as idle and keep the GPU in a low P-state with a low memory clock,
// which makes bandwidth-bound decode many times slower. While two or more CUDA devices are computing, a
// background thread keeps one single-thread sleep kernel queued on each of them, on a separate stream with no
// dependencies, so the driver sees continuous work. It stops on its own about 0.2 s after the last graph.
//
// GGML_CUDA_KEEPALIVE: unset = on for Windows when 2+ CUDA devices compute, 0 = off, 1 = on for any OS and device count.

// called at the start of every graph compute with the physical CUDA device id
void ggml_cuda_keepalive_touch(int physical_device);
