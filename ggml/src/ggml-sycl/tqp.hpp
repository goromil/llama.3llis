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

// weight iqs (0..127) of a TQP block: pair iqs/2 of step iqs>>1
static __dpct_inline__ float tqp_weight_at(const uint8_t * qs, const int k, const int iqs, const float d) {
    float v0, v1;
    tq2t_point_f32(tq2t_hyb_index(2 * tqp_state(qs, k, iqs >> 1)), v0, v1);
    return d * (iqs & 1 ? v1 : v0);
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

    float sumi = 0.0f;
    for (int t = 0; t < 4; ++t) {
        sumi += tqp_weight_at(qs, k, 8 * iqs + 2 * t + 0, d) * (float) b[2 * t + 0];
        sumi += tqp_weight_at(qs, k, 8 * iqs + 2 * t + 1, d) * (float) b[2 * t + 1];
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
    v.x() = tqp_weight_at(x->qs, k, iqs + 0, d);
    v.y() = tqp_weight_at(x->qs, k, iqs + 1, d);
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
    v0 = tqp_weight_at(x->qs, k, iqs + 0, d);
    v1 = tqp_weight_at(x->qs, k, iqs + 1, d);
}

#endif // GGML_SYCL_TQP_HPP
