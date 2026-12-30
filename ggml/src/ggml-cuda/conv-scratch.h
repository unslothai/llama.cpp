// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

// Work memory of the direct F16 convolutions (conv2d.cu, conv3d.cu). They take it from the backend's memory pool,
// outside the graph's compute buffer, so a memory planner has to ask for it. Host code only: no card needed.
#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>

struct ggml_cuda_conv_shape {
    int64_t iw, ih, id;  // input
    int64_t ow, oh, od;  // output
    int64_t kw, kh, kd;  // kernel
    int64_t sx, sy, sz;  // stride
    int64_t px, py, pz;  // padding
    int64_t dx, dy, dz;  // dilation
    int64_t ic, oc, b;
};

struct ggml_cuda_conv_plan {
    bool    fits    = false;  // within the kernel's index limits; otherwise the convolution needs no work memory
    int64_t padded  = 0;      // elements of the padded F16 input
    int     split_k = 1;      // partial sums per output element
    size_t  scratch = 0;      // bytes from the pool
};

static inline ggml_cuda_conv_plan ggml_cuda_plan_conv(const ggml_cuda_conv_shape & s, bool use_blas, int nsm) {
    ggml_cuda_conv_plan plan;
    const int64_t limit = INT_MAX - 256;
    const int64_t pw = s.iw + 2 * s.px, ph = s.ih + 2 * s.py, pd = s.id + 2 * s.pz;
    const int64_t total = s.b * s.oc * s.ow * s.oh * s.od;
    const bool padded_fits = pw > 0 && pw <= limit && ph > 0 && ph <= limit && pd > 0 && pd <= limit &&
                             pw * ph <= limit / pd && s.ic * s.b <= limit / (pw * ph * pd);
    if (!padded_fits || s.iw * s.ih * s.id * s.ic * s.b > limit || s.kw <= 0 || s.kh <= 0 || s.kd <= 0 ||
        s.kw * s.kh * s.kd * s.ic * s.oc > limit || total > limit ||
        s.px < 0 || s.py < 0 || s.pz < 0 || s.sx <= 0 || s.sy <= 0 || s.sz <= 0 || s.dx <= 0 || s.dy <= 0 || s.dz <= 0 ||
        (s.ow - 1) * s.sx + (s.kw - 1) * s.dx >= pw || (s.oh - 1) * s.sy + (s.kh - 1) * s.dy >= ph ||
        (s.od - 1) * s.sz + (s.kd - 1) * s.dz >= pd || (s.oc + 63) / 64 > 65535 || s.b > 65535) {
        return plan;
    }
    plan.fits   = true;
    plan.padded = pw * ph * pd * s.ic * s.b;
    if (!use_blas) {
        // Split long reductions so small spatial maps still occupy the GPU.
        const int64_t blocks = ((s.ow * s.oh * s.od + 63) / 64) * ((s.oc + 63) / 64) * s.b;
        const int64_t target = 8 * (int64_t) nsm;
        plan.split_k = int(std::min({ int64_t(32), int64_t(65535) / s.b, (s.ic * s.kw * s.kh * s.kd + 63) / 64,
                                      std::max(int64_t(1), (target + blocks - 1) / blocks) }));
    }
    const auto aligned = [](int64_t bytes) { return size_t((bytes + 127) / 128 * 128); };
    plan.scratch = aligned(plan.padded * 2) + (plan.split_k > 1 ? aligned(total * plan.split_k * 4) : 0);
    return plan;
}
