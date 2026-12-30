// SPDX-License-Identifier: AGPL-3.0-only
// The places of hc-upmix-pipe.cu (GGML_CUDA_HC_UPMIX), without a card: a scalar run of its tiles, thread by thread, against the two steps it
// replaces, the gate product and the gated read. Every output value must be written once and have the same bits, for all tile shapes, for a
// token count that ends inside a tile and for both forms of the norm weight. Control: rows in plain order must be found.

#include "../ggml/src/ggml-cuda/hc-upmix-tile.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static constexpr int HC = HC_UPMIX_STREAMS;

struct data {
    int n_embd, K, nt;
    std::vector<int8_t> wq, zq;   // [K][n_embd*HC], [K][nt]
    std::vector<float>  wd, zd;   // scale per 32 values
    std::vector<float>  x, w_norm, inv_rms;
    bool  norm_hc;
    float scale = 1.0f/HC;
};

static float gate(const data & d, const int64_t row, const int t) {
    float s = 0.0f;
    for (int b = 0; b < d.K/32; ++b) {
        int dot = 0;
        for (int k = 0; k < 32; ++k) {
            dot += d.wq[row*d.K + b*32 + k] * d.zq[(size_t) t*d.K + b*32 + k];
        }
        s = std::fmaf((float) dot * d.wd[row*(d.K/32) + b], d.zd[(size_t) t*(d.K/32) + b], s);
    }
    return s;
}

static float read_term(const data & d, const int h, const int i, const int t, const float g, const float s) {
    const float xn = (d.x[((size_t) t*HC + h)*d.n_embd + i] * d.inv_rms[t*HC + h]) * d.w_norm[(d.norm_hc ? h*d.n_embd : 0) + i];
    return std::fmaf(xn, 1.0f/(1.0f + expf(-g)), s);
}

static bool same(const data & d, const int BM, const int BN, const int WN, const bool control) {
    std::vector<float> ref((size_t) d.n_embd*d.nt), out(ref.size(), NAN);
    std::vector<int>   n(ref.size(), 0);
    for (int t = 0; t < d.nt; ++t) {
        for (int i = 0; i < d.n_embd; ++i) {
            float s = 0.0f;
            for (int h = 0; h < HC; ++h) {
                s = read_term(d, h, i, t, gate(d, (int64_t) h*d.n_embd + i, t), s);
            }
            ref[(size_t) t*d.n_embd + i] = d.scale*s;
        }
    }
    const int WM = BM/(16*HC), NTL = BN/WN/8, ntn = (d.nt + BN - 1)/BN, ntiles = d.n_embd/(BM/HC)*ntn;
    for (int tile = 0; tile < ntiles; ++tile) {
        const int     col0 = (tile % ntn)*BN;
        const int64_t i0   = (int64_t) (tile / ntn)*(BM/HC);
        for (int tid = 0; tid < WM*WN*32; ++tid) {
            const int warp = tid >> 5, lane = tid & 31, wm = warp/WN, wn0 = (warp % WN)*(BN/WN);
            for (int nt = 0; nt < NTL; ++nt) {
                for (int slot = 0; slot < 4; ++slot) {
                    const int     t = col0 + wn0 + nt*8 + hc_upmix_slot_token(lane, slot);
                    const int64_t i = i0 + 16*wm + hc_upmix_slot_value(lane, slot);
                    if (t >= d.nt) {
                        continue;
                    }
                    float s = 0.0f;
                    for (int h = 0; h < HC; ++h) {
                        // the row of the tile that compute_block multiplies for m16 tile h, thread lane and this slot
                        const int     r   = wm*16*HC + h*16 + (lane >> 2) + (slot >= 2 ? 8 : 0);
                        const int64_t row = control ? i0*HC + r : hc_upmix_weight_row(r, i0, d.n_embd);
                        s = read_term(d, h, (int) i, t, gate(d, row, t), s);
                    }
                    out[(size_t) t*d.n_embd + i] = d.scale*s;
                    n[(size_t) t*d.n_embd + i]++;
                }
            }
        }
    }
    for (const int c : n) {
        if (c != 1) {
            return false;
        }
    }
    return std::memcmp(ref.data(), out.data(), ref.size()*sizeof(float)) == 0;
}

int main() {
    std::mt19937 rng(34);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> q(-127, 127);
    int bad = 0, n = 0;
    for (const int nt : { 128, 150 }) {
        for (const bool norm_hc : { false, true }) {
            data d{ 64, 256, nt, {}, {}, {}, {}, {}, {}, {}, norm_hc };
            const size_t rows = (size_t) d.n_embd*HC;
            d.wq.resize(rows*d.K);       for (auto & v : d.wq) { v = (int8_t) q(rng); }
            d.zq.resize((size_t) nt*d.K); for (auto & v : d.zq) { v = (int8_t) q(rng); }
            d.wd.resize(rows*d.K/32);    for (auto & v : d.wd) { v = 0.001f*std::fabs(nd(rng)); }
            d.zd.resize((size_t) nt*d.K/32); for (auto & v : d.zd) { v = 0.01f*std::fabs(nd(rng)); }
            d.x.resize(rows*nt);         for (auto & v : d.x) { v = nd(rng); }
            d.w_norm.resize(rows);       for (auto & v : d.w_norm) { v = nd(rng); }
            d.inv_rms.resize((size_t) HC*nt); for (auto & v : d.inv_rms) { v = std::fabs(nd(rng)); }
            const int shapes[3][3] = { { 128, 128, 4 }, { 64, 64, 4 }, { 128, 64, 4 } };
            for (const auto & s : shapes) {
                const bool ok = same(d, s[0], s[1], s[2], false), found = !same(d, s[0], s[1], s[2], true);
                printf("test-hc-upmix-tile: tile %3d x %3d, %3d tokens, norm per stream %d: %s, control %s\n", s[0], s[1], nt, norm_hc, ok ? "equal" : "DIFFERENT", found ? "found" : "NOT FOUND");
                bad += !ok || !found;
                ++n;
            }
        }
    }
    printf("test-hc-upmix-tile: %s (%d of %d)\n", bad ? "FAIL" : "OK", n - bad, n);
    return bad != 0;
}
