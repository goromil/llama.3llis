//
// MIT license
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Batched TQP gemm with in-kernel trellis decode: the SYCL analog of the Vulkan
// mmk path. Replaces the dequantize-to-f16 + oneDNN fallback for TQP5/6/7
// mul_mat/mul_mat_id with ne11 > MMVQ_MAX_BATCH_SIZE.
//
// The fast path is an ESIMD dpas kernel (XMX f16): one ESIMD thread computes a
// 16 weight rows x 16 tokens tile. Both dpas operands stay in registers: the
// A operand (weights) is row-major, the B operand (tokens) uses the VNNI dword
// order [k-pair][token], assembled with strided region selects. SLM operand
// staging is not usable on this backend (see the comment at the dpas kernel).
// The SIMT scalar kernel below stays for small tiles (rows or cols < 16) and
// non-Intel builds.
//

#include "common.hpp"
#include "tqp.hpp"

#if defined(__INTEL_LLVM_COMPILER)
    #include <sycl/ext/intel/esimd.hpp>
    #define TQP_HAS_ESIMD
#endif

// SIMT fallback workgroup: 2 rows x 16 cols, one subgroup (16 lanes) per row,
// lane l owns weights 8l..8l+7 of the 128-weight block via tqp_lane_weights
#define TQP_GEMM_ROWS_WG 2
#define TQP_GEMM_NCB     WARP_SIZE

// batch strides step to the next matrix in a batch (mmid expert runs); the dense
// path uses batch=1 with zero strides
template <int k>
static void tqp_gemm_kernel(const char * __restrict__ w, const float * __restrict__ x,
                            float * __restrict__ y, const int ncols, const int nrows,
                            const int ldc, const int ne10, sycl::nd_item<3> item_ct1,
                            float * xloc, const size_t w_stride, const size_t x_stride,
                            const size_t y_stride) {
    typedef typename tqp_block_type<k>::type block_t;

    const sycl::group grp  = item_ct1.get_group();
    const sycl::sub_group sg = item_ct1.get_sub_group();

    const size_t b = item_ct1.get_group(2);
    w += b*w_stride;
    x += b*x_stride;
    y += b*y_stride;

    const int lane   = item_ct1.get_local_id(2);
    const int col0   = grp.get_group_id(0) * TQP_GEMM_NCB;
    const int row    = grp.get_group_id(1) * TQP_GEMM_ROWS_WG + item_ct1.get_local_id(1);
    const int nblocks = ne10 / QK_TQP;
    const int lid    = item_ct1.get_local_linear_id();

    // out-of-range rows keep their subgroup on the barriers, read and write nothing
    const block_t * wrow = (const block_t *) w + (size_t) (row < nrows ? row : nrows - 1) * nblocks;

    float acc[TQP_GEMM_NCB] = {};

    for (int kb = 0; kb < nblocks; ++kb) {
        for (int i = lid; i < TQP_GEMM_NCB * QK_TQP; i += TQP_GEMM_ROWS_WG * WARP_SIZE) {
            const int col = col0 + i / QK_TQP;
            xloc[i] = col < ncols ? x[(size_t) col * ne10 + (size_t) kb * QK_TQP + i % QK_TQP] : 0.0f;
        }
        sycl::group_barrier(item_ct1.get_group());

        float w8[8] = {};
        if (row < nrows) {
            const block_t * blk = wrow + kb;
            const float d = (float) sycl::bit_cast<sycl::half>(blk->d);
            tqp_lane_weights<k>(blk->qs, lane, d, w8);
        }

        const float * xv = xloc + lane * 8;
        for (int c = 0; c < TQP_GEMM_NCB; ++c) {
            acc[c] += w8[0] * xv[0] + w8[1] * xv[1] + w8[2] * xv[2] + w8[3] * xv[3]
                    + w8[4] * xv[4] + w8[5] * xv[5] + w8[6] * xv[6] + w8[7] * xv[7];
            xv += QK_TQP;
        }
        sycl::group_barrier(item_ct1.get_group());
    }

    for (int c = 0; c < TQP_GEMM_NCB; ++c) {
        const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
        const int col = col0 + c;
        if (row < nrows && lane == c && col < ncols) {
            y[(size_t) row + (size_t) col * ldc] = s;
        }
    }
}

// w/x/y span ncols x nrows; batch matrices step by w_stride bytes / x_stride,
// y_stride elements
template <int k>
static void mul_mat_tqp_gemm_sycl(const char * w, const float * x, float * y,
                                  const int ncols, const int nrows, const int ldc,
                                  const int ne10, queue_ptr stream,
                                  const int batch = 1, const size_t w_stride = 0,
                                  const size_t x_stride = 0, const size_t y_stride = 0) {
    const sycl::range<3> grid((ncols + TQP_GEMM_NCB - 1) / TQP_GEMM_NCB,
                              (nrows + TQP_GEMM_ROWS_WG - 1) / TQP_GEMM_ROWS_WG, batch);
    const sycl::range<3> block_dims(1, TQP_GEMM_ROWS_WG, WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> xloc(sycl::range<1>(TQP_GEMM_NCB * QK_TQP), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(grid * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                tqp_gemm_kernel<k>(w, x, y, ncols, nrows, ldc, ne10, item_ct1,
                                   xloc.get_multi_ptr<sycl::access::decorated::yes>().get(),
                                   w_stride, x_stride, y_stride);
            });
    });
}

#ifdef TQP_HAS_ESIMD

// dpas kernel: WG of 4 ESIMD threads, thread tile 16 weight rows x 16 tokens,
// the threads split the 128-k blocks, C reduced through SLM at the end.
// One dpas is M=8 rows x K=16 x N=16 tokens (f16, f32 C), C[m][n] at lane
// position m*16 + n. The A operand (weights) is row-major [row][k]; the B
// operand (tokens) is VNNI: dwords in order [k-pair][token]. Both operands
// stay in registers: the decoded rows are held per-thread and the fragments
// are assembled with strided region selects (mapping verified on device by
// probe). SLM operand staging is not usable on this backend: half SLM
// block_stores below 64 elements are silently dropped and SLM gathers read
// back zeros (slm18 / tqp-dp2 probes).
// SLM per WG: 4x 1KB C partials = 4KB.
#define TQP_GEMM_WG 4

template <int k>
ESIMD_INLINE void tqp_gemm_dp_kernel(const char * w, const float * x, float * y,
                                     const int ldc, const int ne10,
                                     sycl::local_accessor<float, 1> c_slm,
                                     const sycl::nd_item<3> & it) {
    using namespace sycl::ext::intel::esimd;
    typedef typename tqp_block_type<k>::type block_t;

    const int tid   = it.get_local_id(2);
    const int row0  = it.get_group(1)*16;
    const int tok0  = it.get_group(0)*16;
    const int nblks = ne10 / QK_TQP;

    // C partials, reached through the generic address space
    float * cs = (float *) (void *) c_slm.get_multi_ptr<sycl::access::decorated::yes>().get();

    const simd<uint32_t, 32> li(0u, 1u);

    simd<float, 128> C0 = 0.0f;  // rows  0..7
    simd<float, 128> C1 = 0.0f;  // rows  8..15

    // tiles are always full: the caller runs dpas on 16-aligned row/col spans
    // and the SIMT kernel on the tails
    for (int kb = tid; kb < nblks; kb += TQP_GEMM_WG) {
        // x tile: 16 token rows x 128 f32 -> f16, kept in registers
        simd<sycl::half, 128> xh16[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK_TQP);
            xh16[r] = convert<sycl::half>(v);
        }

        // w tile: 16 rows x 128 weights decoded to f16, kept in registers. A lane
        // j of half-block h decodes pair t = 32h + j: the 16-bit state window is
        // the circular stream bits at off = (63-t)*k, read as the two aligned
        // dwords starting at the window byte (the stream is only 2-aligned, so
        // the gather base is the aligned dword below qs and the byte phase
        // folds into off). Lanes whose window crosses the 64k-bit wrap (only in
        // h == 0) are rebuilt from the stream's last 2 bytes plus its first 4.
        // block (row, kb) is at w[row*nblks + kb]: rows are strided by nblks
        const block_t * wrow = (const block_t *) w + (size_t) row0*nblks + kb;
        simd<sycl::half, 128> wd16[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const block_t * blk = wrow + (size_t) r*nblks;
            const uintptr_t qa = (uintptr_t) blk->qs;
            const uint32_t pa  = (uint32_t) (qa & 3);            // stream byte phase
            const char *   wa  = (const char *) (qa & ~3ull);    // 4-aligned base
            const uint32_t nby = 8*k + pa;                       // stream bytes from wa
            const float d = (float) sycl::bit_cast<sycl::half>(blk->d);
            // stream's first 32 bits, from the 4 bytes at qs (in bounds, 8k >= 40)
            const uint32_t sd0 = (uint8_t) wa[pa]      | ((uint8_t) wa[pa + 1] << 8) |
                                 ((uint8_t) wa[pa + 2] << 16) | ((uint8_t) wa[pa + 3] << 24);
            // stream's last 16 bits (2-aligned)
            const uint32_t qt = (uint32_t) *(const uint16_t *) (blk->qs + 8*k - 2);

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const simd<uint32_t, 32> offA = (uint32_t) ((63 - 32*h)*k + pa*8) - li*(uint32_t) k;
                const simd<uint32_t, 32> by   = min(offA >> 3, nby - 4u);  // gather byte offset
                const simd<uint32_t, 32> w0   = gather<uint32_t>((const uint32_t *) wa, by);
                simd<uint32_t, 32> s = (w0 >> min(offA - 8u*by, 31u)) & 0xffffu;

                if (h == 0) {
                    const simd<uint32_t, 32> rem = (uint32_t) (64*k + pa*8) - offA;
                    const simd_mask<32> wrap = rem < 16u;
                    const simd<uint32_t, 32> rc = merge(rem, simd<uint32_t, 32>(16u), wrap);
                    // wrapped window = the stream's last rc bits, then its first 16-rc
                    const simd<uint32_t, 32> fix = (qt >> (16u - rc)) |
                                                   ((sd0 & ((simd<uint32_t, 32>(1u) << (16u - rc)) - 1u)) << rc);
                    s = merge(fix, s, wrap);
                }
                const simd<uint32_t, 32> e = ((s & TQ_STATE_MASK) * 0x9e3779b1u) >> 21;
                // one gather per pair: the u32 at lut + 4*idx holds both halves
                simd<uint32_t, 32> plut = gather<uint32_t>(
                        (const uint32_t *) &tq2t_lut_f16[0], e*4u);
                simd<sycl::half, 64> hl = plut.template bit_cast_view<sycl::half>();
                simd<sycl::half, 64> wd = convert<sycl::half>(convert<float>(hl)*d);
                wd16[r].template select<64, 1>(h*64) = wd;
            }
        }

#pragma unroll
        for (int q = 0; q < 8; ++q) {
            // B: VNNI dwords, token n's 8 dwords of slice q at stride 16
            simd<uint32_t, 128> Bdw = 0u;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                simd<uint32_t, 64> xdu = xh16[n].template bit_cast_view<uint32_t>();
                Bdw.template select<8, 16>(n) = xdu.template select<8, 1>(q*8);
            }
            simd<sycl::half, 256> B = Bdw.template bit_cast_view<sycl::half>();
            // A: row r's 16 halves of slice q at stride 16, rows 0..7 / 8..15
            simd<sycl::half, 128> A0 = 0.0f, A1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                A0.template select<16, 1>(r*16) = wd16[r].template select<16, 1>(q*16);
                A1.template select<16, 1>(r*16) = wd16[r + 8].template select<16, 1>(q*16);
            }
            C0 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(C0, B, A0);
            C1 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(C1, B, A1);
        }
    }

    // sum the per-thread C partials (threads split the k blocks), store the tile
    block_store(cs + tid*256, C0);
    block_store(cs + tid*256 + 128, C1);
    sycl::group_barrier(it.get_group());

    if (tid == 0) {
#pragma unroll
        for (int t = 1; t < TQP_GEMM_WG; ++t) {
            C0 += block_load<float, 128>(cs + t*256);
            C1 += block_load<float, 128>(cs + t*256 + 128);
        }
        block_store(cs, C0);
        block_store(cs + 128, C1);
    }
    sycl::group_barrier(it.get_group());

    // y is col-major so the 16 rows of a token are contiguous: each thread
    // transposes its 4 columns out of the SLM tile and stores them as 4
    // 16-float runs
    float * ycol = y + row0 + (size_t) (tok0 + tid*4)*ldc;
    simd<float, 128> c0 = block_load<float, 128>(cs);
    simd<float, 128> c1 = block_load<float, 128>(cs + 128);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        simd<float, 16> v;
        v.select<8, 1>(0) = c0.select<8, 16>(tid*4 + c);
        v.select<8, 1>(8) = c1.select<8, 16>(tid*4 + c);
        block_store(ycol + c*ldc, v);
    }
}

// w/x/y span ncols x nrows and must be multiples of 16 in both dims
template <int k>
static void mul_mat_tqp_gemm_dp(const char * w, const float * x, float * y,
                                const int ncols, const int nrows, const int ldc,
                                const int ne10, queue_ptr stream) {
    const sycl::range<3> grid(ncols / 16, nrows / 16, 1);
    const sycl::range<3> block_dims(1, 1, TQP_GEMM_WG);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> c_slm(sycl::range<1>(TQP_GEMM_WG*256), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(grid * block_dims, block_dims),
            [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                tqp_gemm_dp_kernel<k>(w, x, y, ldc, ne10, c_slm, it);
            });
    });
}

#endif // TQP_HAS_ESIMD

#ifdef TQP_HAS_ESIMD

// C1 int8 fused lever: same WG/tile structure as the f16 dp kernel, but the
// dpas operands are s8 (XMX s8 rate is 2x f16, and per-block weights decode to
// 64B of s8 instead of 128B of f16). The per-128-block d is NOT folded into
// the s8 weights: weights decode to one global-scale s8 codebook, each block's
// s32 partial is rescaled by d * sx before the f32 accumulate. Tokens are
// quantized to s8 per (token, block) with scale sx = max|x|/127, in-register.
// Operand layouts device-probed (s8dpas-probe, 2026-12-22):
// dpas<8,8,int,int,s8,s8> exec 16, K=32 per dpas, B dword = 4 s8 k-values of
// one token, token n's 8 slice dwords at stride 16, C[m][n] at lane m*16+n.
// The codebook s8 table is the CUDA tq_lut-i8.cuh one, computed here from
// tq2t_lut_f16 (RMS err 0.0085 of codebook std, far below the trellis err).
#define TQ_LUT_I8_SCALE (3.984375f / 127.0f)
#define TQ_LUT_I8_INV   (127.0f / 3.984375f)

template <int k>
ESIMD_INLINE void tqp_gemm_dp_s8_kernel(const char * w, const float * x, float * y,
                                        const int ldc, const int ne10,
                                        sycl::local_accessor<float, 1> c_slm,
                                        const sycl::nd_item<3> & it,
                                        const size_t w_stride, const size_t x_stride,
                                        const size_t y_stride) {
    using namespace sycl::ext::intel::esimd;
    typedef typename tqp_block_type<k>::type block_t;

    const size_t b = it.get_group(2);
    w += b*w_stride;
    x += b*x_stride;
    y += b*y_stride;

    const int tid   = it.get_local_id(2);
    const int row0  = it.get_group(1)*16;
    const int tok0  = it.get_group(0)*16;
    const int nblks = ne10 / QK_TQP;

    // C partials, reached through the generic address space
    float * cs = (float *) (void *) c_slm.get_multi_ptr<sycl::access::decorated::yes>().get();

    const simd<uint32_t, 32> li(0u, 1u);

    simd<float, 128> C0 = 0.0f;  // rows  0..7
    simd<float, 128> C1 = 0.0f;  // rows  8..15

    // sxv[e] = sx[e%16] needs per-element scalars: size-1 regions are illegal,
    // so merge a broadcast scalar through constant e%16==n masks
    const simd<uint32_t, 128> ei(0u, 1u);
    simd_mask<128> sxm[16];
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        sxm[n] = (ei % 16u == (uint32_t) n);
    }

    // tiles are always full: the caller runs dpas on 16-aligned row/col spans
    // and the SIMT kernel on the tails
    for (int kb = tid; kb < nblks; kb += TQP_GEMM_WG) {
        // x tile: 16 tokens x 128 f32 -> s8, per (token, block) scale sx
        simd<int8_t, 128> xi8[16];
        float sx[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK_TQP);
            const float  mx = hmax<float>(abs(v));
            const float  isx = mx > 0.0f ? 127.0f / mx : 0.0f;
            sx[r] = mx * (1.0f / 127.0f);
            // esimd convert float->int truncates, so round through floor(x+0.5)
            xi8[r] = convert<int8_t>(min(max(floor<float>(v * isx + 0.5f), -127.0f), 127.0f));
        }

        // w tile: 16 rows x 128 weights decoded to s8 (d kept for the rescale).
        // Decode is the f16 kernel's (see the comment there); only the lut
        // tail differs: the f16 pair becomes an s8 pair at TQ_LUT_I8_SCALE.
        const block_t * wrow = (const block_t *) w + (size_t) row0*nblks + kb;
        simd<int8_t, 128> wd8[16];
        float dv[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const block_t * blk = wrow + (size_t) r*nblks;
            const uintptr_t qa = (uintptr_t) blk->qs;
            const uint32_t pa  = (uint32_t) (qa & 3);            // stream byte phase
            const char *   wa  = (const char *) (qa & ~3ull);    // 4-aligned base
            const uint32_t nby = 8*k + pa;                       // stream bytes from wa
            dv[r] = (float) sycl::bit_cast<sycl::half>(blk->d);
            // stream's first 32 bits, from the 4 bytes at qs (in bounds, 8k >= 40)
            const uint32_t sd0 = (uint8_t) wa[pa]      | ((uint8_t) wa[pa + 1] << 8) |
                                 ((uint8_t) wa[pa + 2] << 16) | ((uint8_t) wa[pa + 3] << 24);
            // stream's last 16 bits (2-aligned)
            const uint32_t qt = (uint32_t) *(const uint16_t *) (blk->qs + 8*k - 2);

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const simd<uint32_t, 32> offA = (uint32_t) ((63 - 32*h)*k + pa*8) - li*(uint32_t) k;
                const simd<uint32_t, 32> by   = min(offA >> 3, nby - 4u);  // gather byte offset
                const simd<uint32_t, 32> w0   = gather<uint32_t>((const uint32_t *) wa, by);
                simd<uint32_t, 32> s = (w0 >> min(offA - 8u*by, 31u)) & 0xffffu;

                if (h == 0) {
                    const simd<uint32_t, 32> rem = (uint32_t) (64*k + pa*8) - offA;
                    const simd_mask<32> wrap = rem < 16u;
                    const simd<uint32_t, 32> rc = merge(rem, simd<uint32_t, 32>(16u), wrap);
                    // wrapped window = the stream's last rc bits, then its first 16-rc
                    const simd<uint32_t, 32> fix = (qt >> (16u - rc)) |
                                                   ((sd0 & ((simd<uint32_t, 32>(1u) << (16u - rc)) - 1u)) << rc);
                    s = merge(fix, s, wrap);
                }
                const simd<uint32_t, 32> e = ((s & TQ_STATE_MASK) * 0x9e3779b1u) >> 21;
                // one gather per pair: the u32 at lut + 4*idx holds both halves
                simd<uint32_t, 32> plut = gather<uint32_t>(
                        (const uint32_t *) &tq2t_lut_f16[0], e*4u);
                simd<sycl::half, 64> hl = plut.template bit_cast_view<sycl::half>();
                wd8[r].template select<64, 1>(h*64) =
                    convert<int8_t>(min(max(floor<float>(convert<float>(hl) * TQ_LUT_I8_INV + 0.5f), -127.0f), 127.0f));
            }
        }

        simd<int, 128> P0 = 0;  // s32 partials for this block
        simd<int, 128> P1 = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            // B: VNNI dwords, token n's 8 dwords of slice q at stride 16
            simd<uint32_t, 128> Bdw = 0u;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                simd<uint32_t, 32> xdu = xi8[n].template bit_cast_view<uint32_t>();
                Bdw.template select<8, 16>(n) = xdu.template select<8, 1>(q*8);
            }
            simd<int8_t, 512> Bq = Bdw.template bit_cast_view<int8_t>();
            // A: row r's 32 s8 of slice q at stride 32, rows 0..7 / 8..15
            simd<int8_t, 256> A0 = 0, A1 = 0;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                A0.template select<32, 1>(r*32) = wd8[r].template select<32, 1>(q*32);
                A1.template select<32, 1>(r*32) = wd8[r + 8].template select<32, 1>(q*32);
            }
            P0 = xmx::dpas<8, 8, int, int, int8_t, int8_t>(P0, Bq, A0);
            P1 = xmx::dpas<8, 8, int, int, int8_t, int8_t>(P1, Bq, A1);
        }

        // rescale the block's s32 partial: value = s32 * (d*TQ_LUT_I8_SCALE) * sx.
        // C element e is row e/16, token e%16, so per-row d and per-token sx
        // are uniform-scalar region fills (e/16 and e%16 patterns).
        simd<float, 128> d0v = 0.0f, d1v = 0.0f, sxv = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            d0v.template select<16, 1>(r*16) = dv[r] * TQ_LUT_I8_SCALE;
            d1v.template select<16, 1>(r*16) = dv[r + 8] * TQ_LUT_I8_SCALE;
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            sxv = merge(simd<float, 128>(sx[n]), sxv, sxm[n]);
        }
        C0 += convert<float>(P0) * d0v * sxv;
        C1 += convert<float>(P1) * d1v * sxv;
    }

    // sum the per-thread C partials (threads split the k blocks), store the tile
    block_store(cs + tid*256, C0);
    block_store(cs + tid*256 + 128, C1);
    sycl::group_barrier(it.get_group());

    if (tid == 0) {
#pragma unroll
        for (int t = 1; t < TQP_GEMM_WG; ++t) {
            C0 += block_load<float, 128>(cs + t*256);
            C1 += block_load<float, 128>(cs + t*256 + 128);
        }
        block_store(cs, C0);
        block_store(cs + 128, C1);
    }
    sycl::group_barrier(it.get_group());

    // y is col-major so the 16 rows of a token are contiguous: each thread
    // transposes its 4 columns out of the SLM tile and stores them as 4
    // 16-float runs
    float * ycol = y + row0 + (size_t) (tok0 + tid*4)*ldc;
    simd<float, 128> c0 = block_load<float, 128>(cs);
    simd<float, 128> c1 = block_load<float, 128>(cs + 128);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        simd<float, 16> v;
        v.select<8, 1>(0) = c0.select<8, 16>(tid*4 + c);
        v.select<8, 1>(8) = c1.select<8, 16>(tid*4 + c);
        block_store(ycol + c*ldc, v);
    }
}

// w/x/y span ncols x nrows and must be multiples of 16 in both dims; batch
// matrices step by w_stride bytes / x_stride, y_stride elements
template <int k>
static void mul_mat_tqp_gemm_dp_s8(const char * w, const float * x, float * y,
                                   const int ncols, const int nrows, const int ldc,
                                   const int ne10, queue_ptr stream,
                                   const int batch = 1, const size_t w_stride = 0,
                                   const size_t x_stride = 0, const size_t y_stride = 0) {
    const sycl::range<3> grid(ncols / 16, nrows / 16, batch);
    const sycl::range<3> block_dims(1, 1, TQP_GEMM_WG);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> c_slm(sycl::range<1>(TQP_GEMM_WG*256), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(grid * block_dims, block_dims),
            [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                tqp_gemm_dp_s8_kernel<k>(w, x, y, ldc, ne10, c_slm, it,
                                         w_stride, x_stride, y_stride);
            });
    });
}

#endif // TQP_HAS_ESIMD

// dpas for the 16-aligned row x col block, SIMT kernel for the tails
template <int k>
static void run_tqp_gemm(const char * w, const float * x, float * y,
                         const int ncols, const int nrows, const int ldc,
                         const int ne10, queue_ptr stream) {
#ifdef TQP_HAS_ESIMD
    const int nrows_full = nrows & ~15;
    const int ncols_full = ncols & ~15;
    if (nrows_full >= 16 && ncols_full >= 16) {
        const int nblks = ne10 / QK_TQP;
        if (g_ggml_sycl_enable_tqp_gemm == 2) {
            mul_mat_tqp_gemm_dp_s8<k>(w, x, y, ncols_full, nrows_full, ldc, ne10, stream);
        } else {
            mul_mat_tqp_gemm_dp<k>(w, x, y, ncols_full, nrows_full, ldc, ne10, stream);
        }
        if (nrows_full < nrows) {
            mul_mat_tqp_gemm_sycl<k>(w + (size_t) nrows_full*nblks*sizeof(typename tqp_block_type<k>::type),
                                      x, y + nrows_full, ncols_full, nrows - nrows_full, ldc, ne10, stream);
        }
        if (ncols_full < ncols) {
            mul_mat_tqp_gemm_sycl<k>(w, x + (size_t) ncols_full*ne10, y + (size_t) ncols_full*ldc,
                                      ncols - ncols_full, nrows, ldc, ne10, stream);
        }
        return;
    }
#endif
    mul_mat_tqp_gemm_sycl<k>(w, x, y, ncols, nrows, ldc, ne10, stream);
}

// batched entry for the mmid padded layout: batch = consecutive experts, the
// matrices step by uniform strides (see mul_mat_tqp_gemm_s8_batched)
template <int k>
static void run_tqp_gemm_batched(const char * w, size_t w_stride, const float * x,
                                 size_t x_stride, float * y, size_t y_stride,
                                 const int ncols, const int nrows, const int ldc,
                                 const int ne10, const int batch, queue_ptr stream) {
#ifdef TQP_HAS_ESIMD
    const int nrows_full = nrows & ~15;
    const int ncols_full = ncols & ~15;
    if (nrows_full >= 16 && ncols_full >= 16) {
        const int nblks = ne10 / QK_TQP;
        mul_mat_tqp_gemm_dp_s8<k>(w, x, y, ncols_full, nrows_full, ldc, ne10, stream,
                                  batch, w_stride, x_stride, y_stride);
        if (nrows_full < nrows) {
            mul_mat_tqp_gemm_sycl<k>(w + (size_t) nrows_full*nblks*sizeof(typename tqp_block_type<k>::type),
                                      x, y + nrows_full, ncols_full, nrows - nrows_full, ldc, ne10, stream,
                                      batch, w_stride, x_stride, y_stride);
        }
        if (ncols_full < ncols) {
            mul_mat_tqp_gemm_sycl<k>(w, x + (size_t) ncols_full*ne10, y + (size_t) ncols_full*ldc,
                                      ncols - ncols_full, nrows, ldc, ne10, stream,
                                      batch, w_stride, x_stride, y_stride);
        }
        return;
    }
#endif
    mul_mat_tqp_gemm_sycl<k>(w, x, y, ncols, nrows, ldc, ne10, stream,
                             batch, w_stride, x_stride, y_stride);
}

size_t tqp_weight_slice_bytes(int tqp_k, int64_t M, int64_t K) {
    const int64_t nblks = K / QK_TQP;
    switch (tqp_k) {
        case 5: return (size_t) M*nblks*sizeof(block_tqp5);
        case 6: return (size_t) M*nblks*sizeof(block_tqp6);
        case 7: return (size_t) M*nblks*sizeof(block_tqp7);
        default:
            GGML_ABORT("tqp gemm batched: unsupported type %d", tqp_k);
    }
}

void mul_mat_tqp_gemm_s8_batched(int tqp_k, const char * w, size_t w_stride,
                                 const float * x, size_t x_stride,
                                 float * y, size_t y_stride,
                                 int ncols, int nrows, int ldc, int ne10,
                                 int batch, queue_ptr stream) {
    switch (tqp_k) {
        case 5: run_tqp_gemm_batched<5>(w, w_stride, x, x_stride, y, y_stride, ncols, nrows, ldc, ne10, batch, stream); break;
        case 6: run_tqp_gemm_batched<6>(w, w_stride, x, x_stride, y, y_stride, ncols, nrows, ldc, ne10, batch, stream); break;
        case 7: run_tqp_gemm_batched<7>(w, w_stride, x, x_stride, y, y_stride, ncols, nrows, ldc, ne10, batch, stream); break;
        default:
            GGML_ABORT("tqp gemm batched: unsupported type %d", tqp_k);
    }
}

void ggml_sycl_op_mul_mat_tqp_gemm(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const char * src0_dd_i, const float * src1_ddf_i, const char * src1_ddq_i,
    float * dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const queue_ptr & stream) {

    GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(row_low);
    GGML_UNUSED(src1_padded_row_size);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne00 == ne10 && ne00 % QK_TQP == 0);

    const int64_t row_diff = row_high - row_low;

    int id;
    SYCL_CHECK(CHECK_TRY_ERROR(id = get_current_device_id()));
    const int ldc = id == ctx.device ? (int) dst->ne[0] : (int) row_diff;

    static bool logged[GGML_SYCL_MAX_DEVICES] = {};
    if (!logged[id]) {
        logged[id] = true;
        fprintf(stderr, "[tqp-gemm] dev=%d type=%s rows=%lld cols=%lld ldc=%d ne10=%lld\n",
                id, ggml_type_name(src0->type), (long long) row_diff, (long long) src1_ncols, ldc, (long long) ne10);
        fflush(stderr);
    }

    switch (src0->type) {
        case GGML_TYPE_TQP5:
            run_tqp_gemm<5>(src0_dd_i, src1_ddf_i, dst_dd_i, (int) src1_ncols, (int) row_diff, ldc, (int) ne10, stream);
            break;
        case GGML_TYPE_TQP6:
            run_tqp_gemm<6>(src0_dd_i, src1_ddf_i, dst_dd_i, (int) src1_ncols, (int) row_diff, ldc, (int) ne10, stream);
            break;
        case GGML_TYPE_TQP7:
            run_tqp_gemm<7>(src0_dd_i, src1_ddf_i, dst_dd_i, (int) src1_ncols, (int) row_diff, ldc, (int) ne10, stream);
            break;
        default:
            GGML_ABORT("tqp gemm: unsupported type");
    }
}
