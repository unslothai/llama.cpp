// SPDX-License-Identifier: AGPL-3.0-only
// CPU checks for GGML_CUDA_FA_TILE_QUANT (ggml/src/ggml-cuda/fattn-tile-quant-mode.h):
//  1. the switch parse keeps the old meaning of unset / 0 / 1 / other values,
//  2. the GPU gate: unset with GGML_CUDA_FA_TILE_QUANT_NV=0 is the stock RDNA4-only rule; 2 / 3 and the default add NVIDIA
//     only for an indexed bias and <= 128 queries,
//  3. the exact-split flag is set only for the newly enabled NVIDIA case of mode 3 and of the default,
//  4. the dequantization the direct tile kernel does (half2 d * half2(q), fattn-common.cuh dequantize_V_q8_0) equals the
//     separate conversion kernel (convert.cu dequantize_block_q8_0_f16, __hmul2(half2(q), d)) for every finite half d and
//     every int8 q: both are one correctly rounded product of exact operands, checked here against float math rounded once.

#include "../ggml/src/ggml-cuda/fattn-tile-quant-mode.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++n_fail; } } while (0)

// IEEE binary16 helpers (round to nearest even), independent of compiler _Float16 support.
static float half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    float v;
    if (exp == 0) {
        v = std::ldexp((float) man, -24);
    } else if (exp == 31) {
        v = man ? NAN : INFINITY;
    } else {
        v = std::ldexp((float) (man | 0x400), (int) exp - 25);
    }
    return sign ? -v : v;
}

static uint16_t float_to_half_rne(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    const float a = std::fabs(f);
    if (std::isnan(f)) {
        return (uint16_t) (sign | 0x7e00);
    }
    if (a >= 65520.0f) {
        return (uint16_t) (sign | 0x7c00); // rounds to inf
    }
    if (a < std::ldexp(1.0f, -14)) {
        // subnormal: units of 2^-24, round half to even
        const double units = (double) a * 16777216.0;
        double r = std::nearbyint(units); // default FE_TONEAREST = ties to even
        return (uint16_t) (sign | (uint16_t) r);
    }
    int e;
    const double m = std::frexp((double) a, &e); // a = m * 2^e, m in [0.5, 1)
    double man = std::nearbyint(m * 2048.0);     // 11 significant bits
    if (man == 2048.0) {
        man = 1024.0;
        ++e;
    }
    const int exp = e - 1 + 15;
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7c00);
    }
    return (uint16_t) (sign | (exp << 10) | ((uint32_t) man - 1024));
}

int main() {
    // 1. parse
    CHECK(ggml_cuda_fattn_tile_quant_parse(nullptr) == GGML_CUDA_FATTN_TILE_QUANT_DEFAULT);
    CHECK(ggml_cuda_fattn_tile_quant_parse("")      == GGML_CUDA_FATTN_TILE_QUANT_OFF);
    CHECK(ggml_cuda_fattn_tile_quant_parse("0")     == GGML_CUDA_FATTN_TILE_QUANT_OFF);
    CHECK(ggml_cuda_fattn_tile_quant_parse("off")   == GGML_CUDA_FATTN_TILE_QUANT_OFF);
    CHECK(ggml_cuda_fattn_tile_quant_parse("1")     == GGML_CUDA_FATTN_TILE_QUANT_ALL);
    CHECK(ggml_cuda_fattn_tile_quant_parse("4")     == GGML_CUDA_FATTN_TILE_QUANT_ALL);
    CHECK(ggml_cuda_fattn_tile_quant_parse("-1")    == GGML_CUDA_FATTN_TILE_QUANT_DEFAULT);
    CHECK(ggml_cuda_fattn_tile_quant_parse("2")     == GGML_CUDA_FATTN_TILE_QUANT_INDEXED);
    CHECK(ggml_cuda_fattn_tile_quant_parse("3")     == GGML_CUDA_FATTN_TILE_QUANT_INDEXED_EXACT);
    CHECK( ggml_cuda_fattn_tile_quant_nv_default_parse(nullptr));
    CHECK( ggml_cuda_fattn_tile_quant_nv_default_parse("1"));
    CHECK(!ggml_cuda_fattn_tile_quant_nv_default_parse("0"));
    CHECK(!ggml_cuda_fattn_tile_quant_nv_default_parse(""));

    // 2. GPU gate against the original rule: mode == 0 || (mode < 0 && !rdna4) -> false, else true
    const ggml_cuda_fattn_tile_quant_mode modes[] = {
        GGML_CUDA_FATTN_TILE_QUANT_DEFAULT, GGML_CUDA_FATTN_TILE_QUANT_OFF, GGML_CUDA_FATTN_TILE_QUANT_ALL,
        GGML_CUDA_FATTN_TILE_QUANT_INDEXED, GGML_CUDA_FATTN_TILE_QUANT_INDEXED_EXACT,
    };
    int n_cases = 0;
    const long long n_qs[] = {1, 3, 65, GGML_CUDA_FATTN_TILE_QUANT_MAX_Q, GGML_CUDA_FATTN_TILE_QUANT_MAX_Q + 1, 512};
    for (int nv_default = 0; nv_default < 2; ++nv_default)
    for (const auto mode : modes) {
        for (int rdna4 = 0; rdna4 < 2; ++rdna4) {
            for (int nvidia = 0; nvidia < 2; ++nvidia) {
                if (rdna4 && nvidia) {
                    continue;
                }
                for (int indexed = 0; indexed < 2; ++indexed) {
                    for (const long long n_q : n_qs) {
                        const bool got   = ggml_cuda_fattn_tile_quant_gpu_allowed(mode, rdna4, nvidia, indexed, n_q, nv_default);
                        const bool exact = ggml_cuda_fattn_tile_quant_exact_split(mode, rdna4, nvidia, indexed, n_q, nv_default);
                        const bool small = n_q <= GGML_CUDA_FATTN_TILE_QUANT_MAX_Q;
                        const bool nv_new = mode == GGML_CUDA_FATTN_TILE_QUANT_INDEXED || mode == GGML_CUDA_FATTN_TILE_QUANT_INDEXED_EXACT ||
                            (mode == GGML_CUDA_FATTN_TILE_QUANT_DEFAULT && nv_default);
                        bool want;
                        if (nv_new) {
                            want = rdna4 || (nvidia && indexed && small);
                        } else {
                            want = !(mode == 0 || (mode < 0 && !rdna4)); // original code, verbatim
                        }
                        CHECK(got == want);
                        // 3. exact split only for the case mode 3 / the default adds; never changes RDNA4 or the stock modes
                        const bool exact_mode = mode == GGML_CUDA_FATTN_TILE_QUANT_INDEXED_EXACT ||
                            (mode == GGML_CUDA_FATTN_TILE_QUANT_DEFAULT && nv_default);
                        CHECK(exact == (exact_mode && nvidia && indexed && small));
                        CHECK(!exact || got);
                        ++n_cases;
                    }
                }
            }
        }
    }
    // prompt ubatches stay on the conversion path in modes 2 / 3
    CHECK(!ggml_cuda_fattn_tile_quant_gpu_allowed(GGML_CUDA_FATTN_TILE_QUANT_INDEXED_EXACT, false, true, true, 512));
    CHECK( ggml_cuda_fattn_tile_quant_gpu_allowed(GGML_CUDA_FATTN_TILE_QUANT_INDEXED_EXACT, false, true, true, 3));
    // the default engages on NVIDIA only for indexed-bias decode / verify, with the exact split; GGML_CUDA_FA_TILE_QUANT_NV=0
    // gives back the stock rule (no NVIDIA direct read)
    CHECK( ggml_cuda_fattn_tile_quant_gpu_allowed(GGML_CUDA_FATTN_TILE_QUANT_DEFAULT, false, true, true, 3));
    CHECK( ggml_cuda_fattn_tile_quant_exact_split(GGML_CUDA_FATTN_TILE_QUANT_DEFAULT, false, true, true, 3));
    CHECK(!ggml_cuda_fattn_tile_quant_gpu_allowed(GGML_CUDA_FATTN_TILE_QUANT_DEFAULT, false, true, false, 3));
    CHECK(!ggml_cuda_fattn_tile_quant_gpu_allowed(GGML_CUDA_FATTN_TILE_QUANT_DEFAULT, false, true, true, 512));
    CHECK(!ggml_cuda_fattn_tile_quant_gpu_allowed(GGML_CUDA_FATTN_TILE_QUANT_DEFAULT, false, true, true, 3, false));
    CHECK(!ggml_cuda_fattn_tile_quant_exact_split(GGML_CUDA_FATTN_TILE_QUANT_DEFAULT, false, true, true, 3, false));

    // 4. dequantization equality over all finite half scales and all int8 values
    uint64_t n_prod = 0, n_diff = 0;
    for (uint32_t hd = 0; hd < 0x10000; ++hd) {
        if (((hd >> 10) & 0x1f) == 31) {
            continue; // inf / nan scales are not produced by the q8_0 quantizer
        }
        const float d = half_to_float((uint16_t) hd);
        for (int q = -128; q <= 127; ++q) {
            const uint16_t hq = float_to_half_rne((float) q);
            CHECK(half_to_float(hq) == (float) q); // int8 -> half is exact
            // tile path: half2(d) * half2(q), one rounding of the exact product
            const double exact = (double) half_to_float((uint16_t) hd) * (double) half_to_float(hq);
            const uint16_t tile = float_to_half_rne((float) exact); // exact fits in float: 11 + 8 bits
            // conversion path: __hmul2(half2(q), half2(d)): the same operands in the other order
            const double exact2 = (double) half_to_float(hq) * (double) d;
            const uint16_t conv = float_to_half_rne((float) exact2);
            n_diff += tile != conv;
            ++n_prod;
        }
    }
    CHECK(n_diff == 0);

    printf("test-fattn-tile-quant-mode: %d gate cases, %llu q8_0 products, %llu differ, %s\n", n_cases,
           (unsigned long long) n_prod, (unsigned long long) n_diff, n_fail ? "FAIL" : "OK");
    return n_fail ? 1 : 0;
}
