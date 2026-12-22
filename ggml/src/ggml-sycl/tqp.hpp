//
// MIT license
// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

// Trellis (TQ2_T, TQK6/7, TQP5/6/7) decoders for the SYCL backend, decoded on the
// fly from the tq2t_lut_f16 codebook: the same math as the CPU reference in
// ggml-quants.c and the Vulkan shader tq2_t.glsl. PTQ1_0 is a trit codebook and
// has no kernels here.

#ifndef GGML_SYCL_TQP_HPP
#define GGML_SYCL_TQP_HPP

#include "common.hpp"
#include "ggml-common.h"
#include "type.hpp"
#include "quants.hpp"
#include "dequantize.hpp"

// the six trellis types with decoders here (PTQ1_0 is a trit codebook with none)
static inline bool ggml_sycl_is_trellis_type(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_TQ2_T:
        case GGML_TYPE_TQK6:
        case GGML_TYPE_TQK7:
        case GGML_TYPE_TQP5:
        case GGML_TYPE_TQP6:
        case GGML_TYPE_TQP7:
            return true;
        default:
            return false;
    }
}

// one codebook point as two floats, from the fp16 pair tq2t_lut_f16[2*hyb + 0/1]
static __dpct_inline__ void tq2t_point_f32(const uint32_t hyb, float & v0, float & v1) {
    v0 = (float) sycl::bit_cast<sycl::half>(tq2t_lut_f16[2 * hyb + 0]);
    v1 = (float) sycl::bit_cast<sycl::half>(tq2t_lut_f16[2 * hyb + 1]);
}

// the 4 weights of trellis state s, scaled by d: weights 2i + j = d * point(hyb(2*s + i))[j]
static __dpct_inline__ void tq2t_quad_from_state(const uint32_t s, const float d, float * v) {
    float ax, ay, bx, by;
    tq2t_point_f32(tq2t_hyb_index(2 * s + 0), ax, ay);
    tq2t_point_f32(tq2t_hyb_index(2 * s + 1), bx, by);
    v[0] = d * ax;
    v[1] = d * ay;
    v[2] = d * bx;
    v[3] = d * by;
}

// TQ2_T state of step t (0..31): 16 bits of qs[(t + 31) % 32] << 8 | qs[t]
static __dpct_inline__ uint32_t tq2t_state(const uint8_t * qs, const int t) {
    return ((uint32_t) qs[(t + 31) % 32] << 8) | (uint32_t) qs[t];
}

// weight iqs (0..127) of a TQ2_T/TQK block: step iqs/4, element iqs%4
static __dpct_inline__ float tq2t_weight_at(const uint8_t * qs, const int k, const int iqs, const float d) {
    float v[4];
    tq2t_quad_from_state(tqk_state(qs, k, iqs >> 2), d, v);
    return v[iqs & 3];
}

static __dpct_inline__ float tq2t_weight_at_t(const uint8_t * qs, const int iqs, const float d) {
    float v[4];
    tq2t_quad_from_state(tq2t_state(qs, iqs >> 2), d, v);
    return v[iqs & 3];
}

// both weights of a TQP pair from its 16-bit state, scaled by d: one hash and
// one codebook read serve the pair
static __dpct_inline__ void tqp_pair(const uint32_t s, const float d, float & v0, float & v1) {
    float ax, ay;
    tq2t_point_f32(tq2t_hyb_index(2 * s), ax, ay);
    v0 = d * ax;
    v1 = d * ay;
}

// weights iqs and iqs + 1 of a TQP block. Callers start pair-aligned (even iqs)
// except get_rows and the converters; an odd start straddles two pairs.
static __dpct_inline__ void tqp_weights2(const uint8_t * qs, const int k, const int iqs, const float d,
                                         float & v0, float & v1) {
    if ((iqs & 1) == 0) {
        tqp_pair(tqp_state(qs, k, iqs >> 1), d, v0, v1);
    } else {
        float p0, p1;
        tqp_pair(tqp_state(qs, k, iqs >> 1), d, p0, p1);
        tqp_pair(tqp_state(qs, k, (iqs >> 1) + 1), d, v0, v1);
        v0 = p1;
    }
}

// the 16-bit TQP states of steps 4l..4l+3 (s[j] = step 4l + j), same values as
// tqp_state. Step t's window starts at stream bit (63 - t)*k, so the lane's
// windows lie in the 48 bits from S = (60 - 4l)*k: step 4l + j at offset
// (3 - j)*k. S is a multiple of 4k bits (u16 aligned), r = S & 15 is 0 or 8,
// and r + 3k + 16 <= 41, so four words of the circular 4k-word stream cover it.
template <int k>
static __dpct_inline__ void tqp_states4(const uint8_t * qs, const int l, uint32_t s[4]) {
    const int        nwords = 4*k;
    const uint16_t * qs16   = (const uint16_t *) qs;
    const int        S      = (60 - 4*l)*k;
    const int        wb     = S >> 4;
    const int        r      = S & 15;
    const int        w1     = wb + 1 >= nwords ? wb + 1 - nwords : wb + 1;
    const int        w2     = wb + 2 >= nwords ? wb + 2 - nwords : wb + 2;
    const int        w3     = wb + 3 >= nwords ? wb + 3 - nwords : wb + 3;
    const uint64_t   v      = (uint64_t) qs16[wb] | ((uint64_t) qs16[w1] << 16) |
                              ((uint64_t) qs16[w2] << 32) | ((uint64_t) qs16[w3] << 48);
    for (int j = 0; j < 4; ++j) {
        s[j] = (uint32_t) (v >> (r + (3 - j)*k)) & 0xffffu;
    }
}

// the 8 weights of lane l (steps 4l..4l+3) in stream order, for batched gemm tiles
template <int k>
static __dpct_inline__ void tqp_lane_weights(const uint8_t * qs, const int l, const float d, float w[8]) {
    uint32_t s[4];
    tqp_states4<k>(qs, l, s);
    for (int j = 0; j < 4; ++j) {
        tqp_pair(s[j], d, w[2*j + 0], w[2*j + 1]);
    }
}

// --------------------------------------------------------------------------------
// MMVQ vec_dot: one warp over one 128-weight block against one Q8_1 block.
// With qi = 16 the lane covers 8 weights, weights 8*iqs..8*iqs+7, against the
// int8s at the same offset.

#define VDR_TQ2T_Q8_1_MMVQ 1
#define QI_TQ              16  // 16 lanes * 8 weights = 128; k = 0 is TQ2_T itself

// k = 0 selects the TQ2_T pair-byte stream, k = 6/7 the TQK bit stream
template <int k>
static __dpct_inline__ float vec_dot_tqk_q8_1(const void * __restrict__ vbq,
                                              const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
    const uint8_t * qs = (const uint8_t *) vbq + sizeof(ggml_half);
    const float   d    = (float) sycl::bit_cast<sycl::half>(*(const ggml_half *) vbq);

    const int8_t * b = (const int8_t *) bq8_1[iqs >> 2].qs + 8 * (iqs & 3);

    float v[4];
    float sumi = 0.0f;
    for (int step = 0; step < 2; ++step) {
        const uint32_t s = k ? tqk_state(qs, k, 2 * iqs + step) : tq2t_state(qs, 2 * iqs + step);
        tq2t_quad_from_state(s, d, v);
        for (int j = 0; j < 4; ++j) sumi += v[j] * (float) b[4 * step + j];
    }
    return sumi * bq8_1[iqs >> 2].ds[0];
}

#define VDR_TQP_Q8_1_MMVQ 1
#define QI_TQP             16  // 16 lanes * 8 weights = 128

// lane iqs covers weights 8*iqs..8*iqs+7 = steps 4*iqs..4*iqs+3
template <int k>
static __dpct_inline__ float vec_dot_tqp_q8_1(const void * __restrict__ vbq,
                                              const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
    const uint8_t * qs = (const uint8_t *) vbq + sizeof(ggml_half);
    const float   d    = (float) sycl::bit_cast<sycl::half>(*(const ggml_half *) vbq);

    const int8_t * b = (const int8_t *) bq8_1[iqs >> 2].qs + 8 * (iqs & 3);

    uint32_t s[4];
    tqp_states4<k>(qs, iqs, s);

    float sumi = 0.0f;
    for (int j = 0; j < 4; ++j) {
        float v0, v1;
        tqp_pair(s[j], d, v0, v1);
        sumi += v0 * (float) b[2*j + 0];
        sumi += v1 * (float) b[2*j + 1];
    }
    return sumi * bq8_1[iqs >> 2].ds[0];
}

// --------------------------------------------------------------------------------
// dequantize kernels for DMMV, get_rows and the to_fp16/to_fp32 converters.
// With qr = 1 the kernel writes weight iqs to v.x() and weight iqs + 1 to v.y().
// ib is the block inside the tensor, so the kernels take the tensor base.

// the ggml block of each trellis type; k = 0 is TQ2_T itself
template <int k> struct tqk_block_type;
template <> struct tqk_block_type<0> { using type = block_tq2_t; };
template <> struct tqk_block_type<6> { using type = block_tqk6; };
template <> struct tqk_block_type<7> { using type = block_tqk7; };

template <int k> struct tqp_block_type;
template <> struct tqp_block_type<5> { using type = block_tqp5; };
template <> struct tqp_block_type<6> { using type = block_tqp6; };
template <> struct tqp_block_type<7> { using type = block_tqp7; };

static void dequantize_row_tq2_t_sycl(const void * vx, const int64_t ib, const int iqs, dfloat2 & v) {
    const block_tq2_t * x = (const block_tq2_t *) vx + ib;
    const float d = (float) sycl::bit_cast<sycl::half>(x->d);
    v.x() = tq2t_weight_at_t(x->qs, iqs + 0, d);
    v.y() = tq2t_weight_at_t(x->qs, iqs + 1, d);
}

template <int k>
static void dequantize_row_tqk_sycl(const void * vx, const int64_t ib, const int iqs, dfloat2 & v) {
    typedef typename tqk_block_type<k>::type block_t;
    const block_t * x = (const block_t *) vx + ib;
    const float d = (float) sycl::bit_cast<sycl::half>(x->d);
    v.x() = tq2t_weight_at(x->qs, k, iqs + 0, d);
    v.y() = tq2t_weight_at(x->qs, k, iqs + 1, d);
}

template <int k>
static void dequantize_row_tqp_sycl(const void * vx, const int64_t ib, const int iqs, dfloat2 & v) {
    typedef typename tqp_block_type<k>::type block_t;
    const block_t * x = (const block_t *) vx + ib;
    const float d = (float) sycl::bit_cast<sycl::half>(x->d);
    float v0, v1;
    tqp_weights2(x->qs, k, iqs, d, v0, v1);
    v.x() = v0;
    v.y() = v1;
}

static void dequantize_row_tq2_t_f32(const void * vx, const int64_t ib, const int iqs, float & v0, float & v1) {
    const block_tq2_t * x = (const block_tq2_t *) vx + ib;
    const float d = (float) sycl::bit_cast<sycl::half>(x->d);
    v0 = tq2t_weight_at_t(x->qs, iqs + 0, d);
    v1 = tq2t_weight_at_t(x->qs, iqs + 1, d);
}

template <int k>
static void dequantize_row_tqk_f32(const void * vx, const int64_t ib, const int iqs, float & v0, float & v1) {
    typedef typename tqk_block_type<k>::type block_t;
    const block_t * x = (const block_t *) vx + ib;
    const float d = (float) sycl::bit_cast<sycl::half>(x->d);
    v0 = tq2t_weight_at(x->qs, k, iqs + 0, d);
    v1 = tq2t_weight_at(x->qs, k, iqs + 1, d);
}

template <int k>
static void dequantize_row_tqp_f32(const void * vx, const int64_t ib, const int iqs, float & v0, float & v1) {
    typedef typename tqp_block_type<k>::type block_t;
    const block_t * x = (const block_t *) vx + ib;
    const float d = (float) sycl::bit_cast<sycl::half>(x->d);
    tqp_weights2(x->qs, k, iqs, d, v0, v1);
}

// --------------------------------------------------------------------------------
// per-row int8 requantization for the oneDNN s8 gemm path. dnnl matmul scales are
// per-row/per-col only, so the per-128-block d gets folded into one per-row scale
// (scales[row] = max|w| / 127). One workgroup per row, two passes: max, then quantize.

struct trellis_quad_tq2t {
    static __dpct_inline__ void get(const uint8_t * qs, const int iqs, const float d, float * v) {
        tq2t_quad_from_state(tq2t_state(qs, iqs >> 2), d, v);
    }
};

template <int k> struct trellis_quad_tqk {
    static __dpct_inline__ void get(const uint8_t * qs, const int iqs, const float d, float * v) {
        tq2t_quad_from_state(tqk_state(qs, k, iqs >> 2), d, v);
    }
};

template <int k> struct trellis_quad_tqp {
    static __dpct_inline__ void get(const uint8_t * qs, const int iqs, const float d, float * v) {
        tqp_weights2(qs, k, iqs + 0, d, v[0], v[1]);
        tqp_weights2(qs, k, iqs + 2, d, v[2], v[3]);
    }
};

template <int QK, typename block_t, typename quad_op>
static void trellis_row_to_s8_sycl(const void * vx, int8_t * y, float * s,
                                   const int64_t ne00, const int64_t ne, dpct::queue_ptr stream) {
    const int64_t nrows = ne / ne00;
    const int     nquad = (int) (ne00 / 4);

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nrows) * sycl::range<3>(1, 1, 128),
                          sycl::range<3>(1, 1, 128)),
        [=](sycl::nd_item<3> item_ct1) {
            const int64_t row = item_ct1.get_group(2);
            const int     tid = item_ct1.get_local_id(2);

            const block_t * blocks = (const block_t *) vx + row * (ne00 / QK);
            float           mx     = 0.0f;
            for (int q = tid; q < nquad; q += 128) {
                const block_t * b = blocks + q / (QK/4);
                const float     d = (float) sycl::bit_cast<sycl::half>(b->d);
                float           v[4];
                quad_op::get(b->qs, (q % (QK/4)) * 4, d, v);
                for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fabsf(v[j]));
            }
            mx = sycl::reduce_over_group(item_ct1.get_group(), mx, sycl::maximum<float>());

            const float ds = mx / 127.0f;
            if (tid == 0) {
                s[row] = ds;
            }
            int8_t * yr = y + row * ne00;
            for (int q = tid; q < nquad; q += 128) {
                const block_t * b = blocks + q / (QK/4);
                const float     d = (float) sycl::bit_cast<sycl::half>(b->d);
                float           v[4];
                quad_op::get(b->qs, (q % (QK/4)) * 4, d, v);
                for (int j = 0; j < 4; ++j) {
                    float w = ds > 0.0f ? rintf(v[j] / ds) : 0.0f;
                    yr[4*q + j] = (int8_t) fminf(fmaxf(w, -127.0f), 127.0f);
                }
            }
        });
}

// same per-row scheme for the f32 activations: one workgroup per column (token)
static void f32_row_to_s8_sycl(const float * x, int8_t * y, float * s,
                               const int64_t ne00, const int64_t ncols, dpct::queue_ptr stream) {
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, ncols) * sycl::range<3>(1, 1, 128),
                          sycl::range<3>(1, 1, 128)),
        [=](sycl::nd_item<3> item_ct1) {
            const int64_t col = item_ct1.get_group(2);
            const int     tid = item_ct1.get_local_id(2);

            const float * xr = x + col * ne00;
            float         mx = 0.0f;
            for (int64_t i = tid; i < ne00; i += 128) mx = fmaxf(mx, fabsf(xr[i]));
            mx = sycl::reduce_over_group(item_ct1.get_group(), mx, sycl::maximum<float>());

            const float ds = mx / 127.0f;
            if (tid == 0) {
                s[col] = ds;
            }
            int8_t * yr = y + col * ne00;
            for (int64_t i = tid; i < ne00; i += 128) {
                float w = ds > 0.0f ? rintf(xr[i] / ds) : 0.0f;
                yr[i] = (int8_t) fminf(fmaxf(w, -127.0f), 127.0f);
            }
        });
}

static void ggml_sycl_trellis_to_s8_sycl(enum ggml_type type, const void * vx, int8_t * y, float * s,
                                         const int64_t ne00, const int64_t ne, dpct::queue_ptr stream) {
    switch (type) {
        case GGML_TYPE_TQ2_T:
            trellis_row_to_s8_sycl<QK_TQ2_T, block_tq2_t, trellis_quad_tq2t>(vx, y, s, ne00, ne, stream); break;
        case GGML_TYPE_TQK6:
            trellis_row_to_s8_sycl<QK_TQK, block_tqk6, trellis_quad_tqk<6>>(vx, y, s, ne00, ne, stream); break;
        case GGML_TYPE_TQK7:
            trellis_row_to_s8_sycl<QK_TQK, block_tqk7, trellis_quad_tqk<7>>(vx, y, s, ne00, ne, stream); break;
        case GGML_TYPE_TQP5:
            trellis_row_to_s8_sycl<QK_TQP, block_tqp5, trellis_quad_tqp<5>>(vx, y, s, ne00, ne, stream); break;
        case GGML_TYPE_TQP6:
            trellis_row_to_s8_sycl<QK_TQP, block_tqp6, trellis_quad_tqp<6>>(vx, y, s, ne00, ne, stream); break;
        case GGML_TYPE_TQP7:
            trellis_row_to_s8_sycl<QK_TQP, block_tqp7, trellis_quad_tqp<7>>(vx, y, s, ne00, ne, stream); break;
        default:
            GGML_ABORT("trellis s8 requant: unsupported type %s", ggml_type_name(type));
    }
}

// --------------------------------------------------------------------------------
// batched gemm with in-kernel decode (tqp.cpp), ggml_sycl_op_mul_mat_t shape

void ggml_sycl_op_mul_mat_tqp_gemm(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const char * src0_dd_i, const float * src1_ddf_i, const char * src1_ddq_i,
    float * dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const queue_ptr & stream);

// s8 dpas gemm over a batch of consecutive expert weight slices (mmid padded
// layout): w is the first slice (M x ne10 trellis blocks), batch steps by
// w_stride bytes; x rows step by x_stride f32, y rows step by y_stride floats
size_t tqp_weight_slice_bytes(int tqp_k, int64_t M, int64_t K);
void mul_mat_tqp_gemm_s8_batched(int tqp_k, const char * w, size_t w_stride,
                                 const float * x, size_t x_stride,
                                 float * y, size_t y_stride,
                                 int ncols, int nrows, int ldc, int ne10,
                                 int batch, queue_ptr stream);

#endif // GGML_SYCL_TQP_HPP
