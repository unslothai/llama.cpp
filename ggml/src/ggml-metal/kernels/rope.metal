#include "common.h"

constant bool FC_rope_is_imrope [[function_constant(FC_ROPE + 0)]];
constant bool FC_rope_is_back   [[function_constant(FC_ROPE + 1)]];

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
static void rope_yarn(
    float theta_extrap, float freq_scale, float corr_dims[2], int i0, float ext_factor, float mscale,
    thread float * cos_theta, thread float * sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * log(1.0f / freq_scale);
    }
    *cos_theta = cos(theta) * mscale;
    *sin_theta = sin(theta) * mscale;
    if (FC_rope_is_back) {
        *sin_theta *= -1.0f;
    }
}

// Apparently solving `n_rot = 2pi * x * base^((2 * max_pos_emb) / n_dims)` for x, we get
// `corr_fac(n_rot) = n_dims * log(max_pos_emb / (n_rot * 2pi)) / (2 * log(base))`
static float rope_yarn_corr_factor(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * log(n_ctx_orig / (n_rot * 2 * M_PI_F)) / (2 * log(base));
}

static void rope_yarn_corr_dims(
    int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow, float dims[2]
) {
    // start and end correction dims
    dims[0] = max(0.0f,         floor(rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_fast, freq_base)));
    dims[1] = min(n_dims - 1.0f, ceil(rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_slow, freq_base)));
}

template<typename T>
kernel void kernel_rope_norm(
        constant ggml_metal_kargs_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 tptg [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    const int i3 = tgpig[2];
    const int i2 = tgpig[1];
    const int i1 = tgpig[0];

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float theta_base = (float) pos[i2];
    const float inv_ndims = -1.f/args.n_dims;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne0; i0 += 2*tptg.x) {
        if (i0 >= args.n_offs && i0 < args.n_offs + args.n_dims) {
            const int iw = i0 - args.n_offs; // relative idx
            const int ic = iw/2;

            const float theta = theta_base * pow(args.freq_base, inv_ndims*iw);

            const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            const float x0 = src[0];
            const float x1 = src[1];

            dst_data[0] = x0*cos_theta - x1*sin_theta;
            dst_data[1] = x0*sin_theta + x1*cos_theta;
        } else {
            if (args.inplace) {
                continue;
            }

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            dst_data[0] = src[0];
            dst_data[1] = src[1];
        }
    }
}

template<typename T>
kernel void kernel_rope_neox(
        constant ggml_metal_kargs_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 tptg [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    const int i3 = tgpig[2];
    const int i2 = tgpig[1];
    const int i1 = tgpig[0];

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float theta_base = (float) pos[i2];
    const float inv_ndims = -1.f/args.n_dims;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne0; i0 += 2*tptg.x) {
        if (i0 >= args.n_offs && i0 < args.n_offs + args.n_dims) {
            const int iw = i0 - args.n_offs; // relative idx
            const int ic = iw/2;

            const float theta = theta_base * pow(args.freq_base, inv_ndims*iw);

            const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + (args.n_offs + ic)*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + (args.n_offs + ic)*args.nb0);

            const float x0 = src[0];
            const float x1 = src[args.n_dims/2];

            dst_data[0]             = x0*cos_theta - x1*sin_theta;
            dst_data[args.n_dims/2] = x0*sin_theta + x1*cos_theta;
        } else {
            if (args.inplace) {
                continue;
            }

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            dst_data[0] = src[0];
            dst_data[1] = src[1];
        }
    }
}

template<typename T>
kernel void kernel_rope_multi(
        constant ggml_metal_kargs_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 tptg [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    const int i3 = tgpig[2];
    const int i2 = tgpig[1];
    const int i1 = tgpig[0];

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float inv_ndims = -1.f/args.n_dims;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne0; i0 += 2*tptg.x) {
        if (i0 >= args.n_offs && i0 < args.n_offs + args.n_dims) {
            const int iw = i0 - args.n_offs; // relative idx
            const int ic = iw/2;

            // mrope theta calculations
            // note: the rest is the same as kernel_rope_neox
            const int sect_dims = args.sect_0 + args.sect_1 + args.sect_2 + args.sect_3;
            const int sec_w01   = args.sect_0 + args.sect_1;               // end of section 1
            const int sec_w012  = args.sect_0 + args.sect_1 + args.sect_2; // end of section 2
            const int sector    = ic % sect_dims;

            float theta_base;
            if (FC_rope_is_imrope) {
                if (sector % 3 == 1 && sector < 3 * args.sect_1) { // h
                    theta_base = (float) pos[i2 + args.ne02 * 1];
                } else if (sector % 3 == 2 && sector < 3 * args.sect_2) { // w
                    theta_base = (float) pos[i2 + args.ne02 * 2];
                } else if (sector % 3 == 0 && sector < 3 * args.sect_0) { // t
                    theta_base = (float) pos[i2 + args.ne02 * 0];
                } else { // e
                    theta_base = (float) pos[i2 + args.ne02 * 3];
                }
            } else {
                if (sector < args.sect_0) {
                    theta_base = (float) pos[i2];
                } else if (sector < sec_w01) {
                    theta_base = (float) pos[i2 + args.ne02 * 1];
                } else if (sector < sec_w012) {
                    theta_base = (float) pos[i2 + args.ne02 * 2];
                } else {
                    theta_base = (float) pos[i2 + args.ne02 * 3];
                }
            }
            // end of mrope

            const float theta = theta_base * pow(args.freq_base, inv_ndims*iw);

            const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + (args.n_offs + ic)*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + (args.n_offs + ic)*args.nb0);

            const float x0 = src[0];
            const float x1 = src[args.n_dims/2];

            dst_data[0]             = x0*cos_theta - x1*sin_theta;
            dst_data[args.n_dims/2] = x0*sin_theta + x1*cos_theta;
        } else {
            if (args.inplace) {
                continue;
            }

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            dst_data[0] = src[0];
            dst_data[1] = src[1];
        }
    }
}

template<typename T>
kernel void kernel_rope_vision(
        constant ggml_metal_kargs_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 tptg [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    const int i3 = tgpig[2];
    const int i2 = tgpig[1];
    const int i1 = tgpig[0];

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float inv_ndims = -1.f/args.n_dims;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne0; i0 += 2*tptg.x) {
        if (i0 < 2*args.n_dims) { // different from kernel_rope_multi
            const int ic = i0/2;

            // mrope theta calculations (only support 2 dimensions)
            const int sect_dims = args.sect_0 + args.sect_1;
            const int sector    = ic % sect_dims;

            float p;
            float theta_base;
            if (sector < args.sect_1) {
                p = (float) sector;
                theta_base = (float) pos[i2];
            } else {
                p = (float) sector - args.sect_0;
                theta_base = (float) pos[i2 + args.ne02];
            }

            const float theta = theta_base * pow(args.freq_base, 2.0f * inv_ndims * p);
            // end of mrope

            const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, i0, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + ic*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + ic*args.nb0);

            const float x0 = src[0];
            const float x1 = src[args.n_dims]; // different from kernel_rope_multi

            dst_data[0]           = x0*cos_theta - x1*sin_theta;
            dst_data[args.n_dims] = x0*sin_theta + x1*cos_theta; // different from kernel_rope_multi
        } else {
            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            dst_data[0] = src[0];
            dst_data[1] = src[1];
        }
    }
}

typedef decltype(kernel_rope_norm<float>) kernel_rope_norm_t;
typedef decltype(kernel_rope_neox<float>) kernel_rope_neox_t;
typedef decltype(kernel_rope_multi<float>) kernel_rope_multi_t;
typedef decltype(kernel_rope_vision<float>) kernel_rope_vision_t;

template [[host_name("kernel_rope_norm_f32")]] kernel kernel_rope_norm_t kernel_rope_norm<float>;
template [[host_name("kernel_rope_norm_f16")]] kernel kernel_rope_norm_t kernel_rope_norm<half>;

template [[host_name("kernel_rope_neox_f32")]] kernel kernel_rope_neox_t kernel_rope_neox<float>;
template [[host_name("kernel_rope_neox_f16")]] kernel kernel_rope_neox_t kernel_rope_neox<half>;

template [[host_name("kernel_rope_multi_f32")]] kernel kernel_rope_multi_t kernel_rope_multi<float>;
template [[host_name("kernel_rope_multi_f16")]] kernel kernel_rope_multi_t kernel_rope_multi<half>;

template [[host_name("kernel_rope_vision_f32")]] kernel kernel_rope_vision_t kernel_rope_vision<float>;
template [[host_name("kernel_rope_vision_f16")]] kernel kernel_rope_vision_t kernel_rope_vision<half>;

constant bool  FC_norm_rope_multi [[function_constant(FC_NORM_ROPE + 0)]]; // multi-section (else neox)
constant short FC_norm_rope_n_set [[function_constant(FC_NORM_ROPE + 1)]]; // SET_ROWS outputs: 0, 1 (rope rows), 2 (+ second source)
constant bool  FC_norm_rope_k_f16 [[function_constant(FC_NORM_ROPE + 2)]];
constant bool  FC_norm_rope_k_i64 [[function_constant(FC_NORM_ROPE + 3)]];
constant bool  FC_norm_rope_v_f16 [[function_constant(FC_NORM_ROPE + 4)]];
constant bool  FC_norm_rope_v_i64 [[function_constant(FC_NORM_ROPE + 5)]];

static inline void norm_rope_store(device char * row, int i, float v, bool is_f16) {
    if (is_f16) {
        ((device half  *) row)[i] = (half) v;
    } else {
        ((device float *) row)[i] = v;
    }
}

// RMS_NORM + MUL + ROPE [+ SET_ROWS of the rotated rows] [+ SET_ROWS of a second f32 source split into the same rows]
// one threadgroup per rope row: the norm of kernel_rms_norm_mul_f32_4 with the same thread count, the normed row in
// threadgroup memory, then the pairs of kernel_rope_neox / kernel_rope_multi; the cache rows get the same casts as
// kernel_set_rows_f
kernel void kernel_rms_norm_mul_rope_f32(
        constant ggml_metal_kargs_norm_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * pos,
        device       char * dst,
        device const char * kidx,
        device       char * kdst,
        device const char * vsrc,
        device const char * vidx,
        device       char * vdst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    threadgroup float  * ssum  = shmem_f32;
    threadgroup float  * srow  = shmem_f32 + 32;
    threadgroup float4 * srow4 = (threadgroup float4 *) srow;

    if (sgitg == 0) {
        ssum[tiisg] = 0.0f;
    }

    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    // the norm input row of this rope row (the rope input can be a reshape of the norm output)
    const int ir  = i1 + args.ne01*(i2 + args.ne02*i3);
    const int ix1 = ir % args.xne1;
    const int ix2 = (ir / args.xne1) % args.xne2;
    const int ix3 = ir / (args.xne1*args.xne2);

    device const float4 * x  = (device const float4 *) (src0 + ix3*args.nb03 + ix2*args.nb02 + ix1*args.nb01);
    device const float4 * f0 = (device const float4 *) (src1);

    float sumf = 0.0f;

    for (int i00 = tiitg; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        ssum[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = ssum[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    // the RMS_NORM + MUL result, rounded as the stored output of kernel_rms_norm_mul_f32_4
    for (int i00 = tiitg; i00 < args.ne00_t; i00 += ntg.x) {
        srow4[i00] = fp_round_barrier((x[i00]*scale)*f0[i00], args.fbz);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * ppos = (device const int32_t *) pos;

    const float inv_ndims = -1.f/args.n_dims;

    device float * y = (device float *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1);

    // the rope rows of a token are one SET_ROWS row
    device char * krow = kdst;
    if (FC_norm_rope_n_set > 0) {
        const int64_t r = FC_norm_rope_k_i64 ? *((device const int64_t *) (kidx + i2*args.nbki0))
                                             : (int64_t) *((device const int32_t *) (kidx + i2*args.nbki0));
        krow = kdst + r*args.nbk1 + (uint64_t) i1*args.ne00*(FC_norm_rope_k_f16 ? sizeof(half) : sizeof(float));
    }

    const int half_dims = args.n_dims/2;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne00; i0 += 2*ntg.x) {
        if (i0 >= args.n_offs && i0 < args.n_offs + args.n_dims) {
            const int iw = i0 - args.n_offs; // relative idx
            const int ic = iw/2;

            float theta_base;
            if (FC_norm_rope_multi) {
                const int sect_dims = args.sect_0 + args.sect_1 + args.sect_2 + args.sect_3;
                const int sec_w01   = args.sect_0 + args.sect_1;
                const int sec_w012  = args.sect_0 + args.sect_1 + args.sect_2;
                const int sector    = ic % sect_dims;

                if (FC_rope_is_imrope) {
                    if (sector % 3 == 1 && sector < 3 * args.sect_1) { // h
                        theta_base = (float) ppos[i2 + args.ne02 * 1];
                    } else if (sector % 3 == 2 && sector < 3 * args.sect_2) { // w
                        theta_base = (float) ppos[i2 + args.ne02 * 2];
                    } else if (sector % 3 == 0 && sector < 3 * args.sect_0) { // t
                        theta_base = (float) ppos[i2 + args.ne02 * 0];
                    } else { // e
                        theta_base = (float) ppos[i2 + args.ne02 * 3];
                    }
                } else {
                    if (sector < args.sect_0) {
                        theta_base = (float) ppos[i2];
                    } else if (sector < sec_w01) {
                        theta_base = (float) ppos[i2 + args.ne02 * 1];
                    } else if (sector < sec_w012) {
                        theta_base = (float) ppos[i2 + args.ne02 * 2];
                    } else {
                        theta_base = (float) ppos[i2 + args.ne02 * 3];
                    }
                }
            } else {
                theta_base = (float) ppos[i2];
            }

            const float theta = theta_base * pow(args.freq_base, inv_ndims*iw);

            // a runtime 1.0f, as args.src2 == false in kernel_rope_multi
            const float freq_factor = args.freq_factor;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            const int j0 = args.n_offs + ic;
            const int j1 = j0 + half_dims;

            const float x0 = srow[j0];
            const float x1 = srow[j1];

            // the expressions of kernel_rope_multi / kernel_rope_neox, rounded before the stores and the cache casts
            const float y0 = fp_round_barrier(x0*cos_theta - x1*sin_theta, args.fbz);
            const float y1 = fp_round_barrier(x0*sin_theta + x1*cos_theta, args.fbz);

            y[j0] = y0;
            y[j1] = y1;

            if (FC_norm_rope_n_set > 0) {
                norm_rope_store(krow, j0, y0, FC_norm_rope_k_f16);
                norm_rope_store(krow, j1, y1, FC_norm_rope_k_f16);
            }
        } else {
            const float y0 = srow[i0 + 0];
            const float y1 = srow[i0 + 1];

            y[i0 + 0] = y0;
            y[i0 + 1] = y1;

            if (FC_norm_rope_n_set > 0) {
                norm_rope_store(krow, i0 + 0, y0, FC_norm_rope_k_f16);
                norm_rope_store(krow, i0 + 1, y1, FC_norm_rope_k_f16);
            }
        }
    }

    // the second SET_ROWS: this row's slice of the source token row
    if (FC_norm_rope_n_set > 1) {
        const int64_t r = FC_norm_rope_v_i64 ? *((device const int64_t *) (vidx + i2*args.nbvi0))
                                             : (int64_t) *((device const int32_t *) (vidx + i2*args.nbvi0));

        device const float * vs   = (device const float *) (vsrc + i2*args.nbv01) + (uint64_t) i1*args.ne00;
        device       char  * vrow = vdst + r*args.nbv1 + (uint64_t) i1*args.ne00*(FC_norm_rope_v_f16 ? sizeof(half) : sizeof(float));

        for (int i = tiitg; i < args.ne00; i += ntg.x) {
            norm_rope_store(vrow, i, vs[i], FC_norm_rope_v_f16);
        }
    }
}
