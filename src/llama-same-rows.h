// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

// Are two matrices of different types the same one, up to the rounding of the smaller type? Rows from all over it are unpacked: each has
// to point the same way as its counterpart and to be as long
struct llama_same_rows {
    static constexpr int64_t n_check   = 256;
    static constexpr double  min_cos   = 0.97;
    static constexpr double  max_ratio = 1.10;

    // reads the packed row i, false: not possible
    using read_row = std::function<bool(int64_t i, uint8_t * dst, size_t size)>;

    bool    same = false;
    int64_t row  = -1;  // the first row that differs, or that could not be read
    double  low  = 1.0; // the lowest cosine

    static bool readable(ggml_type type) {
        return type == GGML_TYPE_F32 || ggml_get_type_traits(type)->to_float != nullptr;
    }

    llama_same_rows(ggml_type type_a, const read_row & read_a, ggml_type type_b, const read_row & read_b, int64_t n_embd, int64_t n_rows) {
        if (!readable(type_a) || !readable(type_b) || n_embd % ggml_blck_size(type_a) != 0 || n_embd % ggml_blck_size(type_b) != 0 || n_rows <= 0) {
            return;
        }
        std::vector<uint8_t> a(ggml_row_size(type_a, n_embd)), b(ggml_row_size(type_b, n_embd));
        std::vector<float>   x(n_embd), y(n_embd);
        const auto unpack = [n_embd](ggml_type type, const std::vector<uint8_t> & src, std::vector<float> & dst) {
            if (type == GGML_TYPE_F32) {
                memcpy(dst.data(), src.data(), src.size());
            } else {
                ggml_get_type_traits(type)->to_float(src.data(), dst.data(), n_embd);
            }
        };
        const int64_t n = std::min(n_check, n_rows);
        for (int64_t i = 0; i < n; ++i) {
            row = n > 1 ? i*(n_rows - 1)/(n - 1) : 0;
            if (!read_a(row, a.data(), a.size()) || !read_b(row, b.data(), b.size())) {
                return;
            }
            unpack(type_a, a, x);
            unpack(type_b, b, y);
            double xx = 0.0, yy = 0.0, xy = 0.0;
            for (int64_t k = 0; k < n_embd; ++k) {
                xx += (double) x[k]*x[k];
                yy += (double) y[k]*y[k];
                xy += (double) x[k]*y[k];
            }
            if (xx == 0.0 && yy == 0.0) {
                continue;
            }
            const double c = xx > 0.0 && yy > 0.0 ? xy/std::sqrt(xx*yy) : 0.0;
            low = std::min(low, c);
            if (!(c >= min_cos) || xx > yy*max_ratio*max_ratio || yy > xx*max_ratio*max_ratio) {
                return;
            }
        }
        row  = -1;
        same = true;
    }
};
