// standalone probe for the tqp.cpp ESIMD dpas kernel: exact kernel copy, host
// reference decode+gemm, run modes 0 (dpas) / 1 (FMA) / 2 (no decode, const C)
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>

using namespace sycl;
#ifndef QK_TQP
#define QK_TQP 128
#endif
#define fabs(x) std::fabs((double)(x))

#define WARP_SIZE 16

template <int k> struct tqp_block_type;
struct tqp5_t { uint16_t d; uint8_t qs[40]; };
struct tqp6_t { uint16_t d; uint8_t qs[48]; };
struct tqp7_t { uint16_t d; uint8_t qs[56]; };
template <> struct tqp_block_type<5> { using type = tqp5_t; };
template <> struct tqp_block_type<6> { using type = tqp6_t; };
template <> struct tqp_block_type<7> { using type = tqp7_t; };

#define TQP_GEMM_WG 4

// ---- exact copy of tqp.cpp tqp_gemm_dp_kernel (mode 2 = debug const) ----
// probe variant: mode is a template parameter, no runtime branch in the body
template <int k, int mode>
ESIMD_INLINE void tqp_gemm_dp_kernel(const char * w, const float * x, float * y,
                                     const int ldc, const int ne10,
                                     sycl::local_accessor<uint16_t, 1> slm,
                                     const sycl::nd_item<3> & it) {
    using namespace sycl::ext::intel::esimd;
    typedef typename tqp_block_type<k>::type block_t;

    const int tid   = it.get_local_id(2);
    const int row0  = it.get_group(1)*16;
    const int tok0  = it.get_group(0)*16;
    const int nblks = ne10 / QK_TQP;

    // ONE fused SLM allocation: xs slabs, then ws slabs, then the C region.
    // separate local_accessors of the same type get folded onto ONE address by
    // the 2026.1 backend (slm17 probe), so they must not be used.
    constexpr size_t xs_sz = (size_t) TQP_GEMM_WG*16*QK_TQP;  // u16 elements
    uint16_t * base = slm.get_pointer();
    const size_t slab = (size_t) tid*(8*16*16);
    sycl::half * xs = (sycl::half *) base + slab;
    sycl::half * ws = (sycl::half *) (base + xs_sz) + slab;
    float *      cs = (float *) (void *) (base + 2*xs_sz);

    const simd<uint32_t, 32> li(0u, 1u);

    simd<float, 128> C0 = 0.0f;
    simd<float, 128> C1 = 0.0f;
    simd<float, 16>  Csum = 0.0f;  // roundtrip-mode accumulator (lanes 0..15 sum)
    simd<float, 16>  Csum1 = 0.0f;

    for (int kb = tid; kb < nblks; kb += TQP_GEMM_WG) {
        if constexpr (mode == 2) {  // no SLM/dpas: pure reg accumulation, tests barrier+epilogue
            C0 += (float) (tid + 1) + kb;
            C1 -= (float) (tid + 1) + kb;
            continue;
        }
        if constexpr (mode == 3) {  // SLM write/read with the real accessor layout, no decode
            float * cs2 = cs + tid*256;
            simd<float, 128> v((float) (tid + 1));
            block_store(cs2, v);
            block_store(cs2 + 128, v);
            continue;  // fall into the shared barrier + epilogue
        }
        if constexpr (mode == 4) {  // x staging roundtrip: token-major 128-half runs, gather readback
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK_TQP);
                block_store(xs + r*128, convert<sycl::half>(v));
            }
            const simd<uint32_t, 128> e16(0u, 1u);
            const simd<uint32_t, 128> ob = (e16 % 16u)*256u + (e16 / 16u)*4u;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                simd<uint32_t, 128> bd = gather<uint32_t>((const uint32_t *) xs, ob + (uint32_t) q*32u);
                simd<sycl::half, 256> bh = bd.template bit_cast_view<sycl::half>();
                simd<float, 256> bf = convert<float>(bh);
#pragma unroll
                for (int s = 0; s < 16; ++s) Csum += bf.select<16, 16>(s);
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) C0.select<16, 1>(m*16) = Csum;
            block_store(cs + tid*256, C0);
            block_store(cs + tid*256 + 128, C1);
            continue;
        }
        if constexpr (mode == 5) {  // w decode + ws staging roundtrip, no dpas
            const block_t * wrow = (const block_t *) w + (size_t) row0*nblks + kb;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const block_t * blk = wrow + (size_t) r*nblks;
                const uintptr_t qa = (uintptr_t) blk->qs;
                const uint32_t pa  = (uint32_t) (qa & 3);
                const char *   wa  = (const char *) (qa & ~3ull);
                const uint32_t nby = 8*k + pa;
                const uint16_t db = gather<uint16_t>((const uint16_t *) blk, simd<uint32_t, 1>(0u))[0];
                const float d = (float) sycl::bit_cast<sycl::half>(db);
                const uint32_t sd0 = gather<uint32_t>((const uint32_t *) wa, simd<uint32_t, 1>(pa))[0];
                const uint32_t qt = (uint32_t) gather<uint16_t>((const uint16_t *) blk->qs,
                                                                simd<uint32_t, 1>((uint32_t) (8*k - 2)))[0];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const simd<uint32_t, 32> offA = (uint32_t) ((63 - 32*h)*k + pa*8) - li*(uint32_t) k;
                    const simd<uint32_t, 32> by   = min(offA >> 3, nby - 4u);
                    const simd<uint32_t, 32> w0   = gather<uint32_t>((const uint32_t *) wa, by);
                    simd<uint32_t, 32> s = (w0 >> min(offA - 8u*by, 31u)) & 0xffffu;
                    if (h == 0) {
                        const simd<uint32_t, 32> rem = (uint32_t) (64*k + pa*8) - offA;
                        const simd_mask<32> wrap = rem < 16u;
                        const simd<uint32_t, 32> rc = merge(rem, simd<uint32_t, 32>(16u), wrap);
                        const simd<uint32_t, 32> fix = (qt >> (16u - rc)) |
                                                       ((sd0 & ((simd<uint32_t, 32>(1u) << (16u - rc)) - 1u)) << rc);
                        s = merge(fix, s, wrap);
                    }
                    const simd<uint32_t, 32> e = ((s & TQ_STATE_MASK) * 0x9e3779b1u) >> 21;
                    simd<uint32_t, 32> plut = gather<uint32_t>(
                            (const uint32_t *) &tq2t_lut_f16[0], e*4u);
                    simd<sycl::half, 64> hl = plut.template bit_cast_view<sycl::half>();
                    simd<sycl::half, 64> wd = convert<sycl::half>(convert<float>(hl)*d);
                    block_store(ws + r*128 + h*64, wd);
                }
            }
            const simd<uint32_t, 128> e16(0u, 1u);
            const simd<uint32_t, 128> oa = (e16 / 16u)*256u + (e16 % 16u)*2u;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                simd<sycl::half, 128> a0 = gather<sycl::half>((const sycl::half *) ws,
                                                              oa + (uint32_t) q*32u);
                simd<sycl::half, 128> a1 = gather<sycl::half>((const sycl::half *) ws,
                                                              oa + (uint32_t) q*32u + 2048u);
                simd<float, 128> f0 = convert<float>(a0), f1 = convert<float>(a1);
#pragma unroll
                for (int s = 0; s < 16; ++s) {
                    Csum  += f0.select<16, 8>(s);
                    Csum1 += f1.select<16, 8>(s);
                }
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                C0.select<16, 1>(m*16) = Csum;
                C1.select<16, 1>(m*16) = Csum1;
            }
            block_store(cs + tid*256, C0);
            block_store(cs + tid*256 + 128, C1);
            continue;
        }
        if constexpr (mode == 6) {  // x staging into xs, no readback; tid0 scalar-reads run0 and dumps it
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK_TQP);
                simd<sycl::half, 128> hv = convert<sycl::half>(v);
                simd<uint16_t, 128> hu = hv.template bit_cast_view<uint16_t>();
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    block_store(xs + q*256 + r*16, hu.select<16, 1>(q*16));
                }
            }
            if (tid == 0) {
                simd<float, 32> v = 0.0f;
                for (int l = 0; l < 16; ++l) { sycl::half hh = xs[l]; v[l] = (float) hh; }
                block_store(y + (size_t) tok0*ldc + row0, v);
            }
            continue;
        }
        if constexpr (mode == 7) {  // same-thread SLM block_store -> block_load, no x/w traffic
            simd<uint16_t, 32> pat((uint16_t) (tid + 1));
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                block_store(xs + q*256, pat.select<16, 1>(0));
            }
            simd<sycl::half, 128> a = block_load<sycl::half, 128>(xs);
            simd<float, 16> a0 = a.select<16, 1>(0);
            simd<float, 128> f = 0.0f;
#pragma unroll
            for (int m = 0; m < 8; ++m) f.select<16, 1>(m*16) = a0;
            block_store(cs + tid*256, f);
            block_store(cs + tid*256 + 128, f);
            continue;
        }
        if constexpr (mode == 8) {  // c_slm via uint16_t*: store+load roundtrip
            uint16_t * c16 = (uint16_t *) (void *) cs + tid*256;
            simd<uint16_t, 32> pat((uint16_t) ((tid + 1) << 10));  // half (tid+1)
            block_store(c16, pat);
            simd<uint16_t, 32> a = block_load<uint16_t, 32>(c16);
            simd<sycl::half, 32> ah = a.template bit_cast_view<sycl::half>();
            simd<float, 128> f = 0.0f;
            simd<float, 16> s = 0.0f;
            for (int l = 0; l < 16; ++l) { sycl::half hh = ah[l]; s[l] = (float) hh; }
#pragma unroll
            for (int m = 0; m < 8; ++m) f.select<16, 1>(m*16) = s;
            block_store(cs + tid*256, f);
            block_store(cs + tid*256 + 128, f);
            continue;
        }
        if constexpr (mode == 9) {  // xs_slm own-slab store+load roundtrip, no global traffic
            uint16_t * x16 = base + (size_t) tid*2048;
            simd<uint16_t, 32> pat((uint16_t) ((tid + 1) << 10));  // half (tid+1)
            block_store(x16, pat);
            simd<uint16_t, 32> a = block_load<uint16_t, 32>(x16);
            simd<sycl::half, 32> ah = a.template bit_cast_view<sycl::half>();
            simd<float, 128> f = 0.0f;
            simd<float, 16> s = 0.0f;
            for (int l = 0; l < 16; ++l) { sycl::half hh = ah[l]; s[l] = (float) hh; }
#pragma unroll
            for (int m = 0; m < 8; ++m) f.select<16, 1>(m*16) = s;
            block_store(cs + tid*256, f);
            block_store(cs + tid*256 + 128, f);
            continue;
        }
        if constexpr (mode == 10) {  // same shape as mode 9 but SLM is c_slm (float accessor, cast to u16)
            uint16_t * c16 = (uint16_t *) (void *) cs + (size_t) tid*256;
            simd<uint16_t, 32> pat((uint16_t) ((tid + 1) << 10));
            block_store(c16, pat);
            simd<uint16_t, 32> a = block_load<uint16_t, 32>(c16);
            simd<sycl::half, 32> ah = a.template bit_cast_view<sycl::half>();
            simd<float, 128> f = 0.0f;
            simd<float, 16> s = 0.0f;
            for (int l = 0; l < 16; ++l) { sycl::half hh = ah[l]; s[l] = (float) hh; }
#pragma unroll
            for (int m = 0; m < 8; ++m) f.select<16, 1>(m*16) = s;
            block_store(cs + tid*256, f);
            block_store(cs + tid*256 + 128, f);
            continue;
        }
        if constexpr (mode == 11) {  // control: tid0 reads global x directly, no SLM
            if (tid == 0) {
                simd<float, 128> v = block_load<float, 128>(x + (size_t) tok0*ne10);
                block_store(cs + tid*256, v.select<16, 1>(0));
                block_store(cs + tid*256 + 128, v.select<16, 1>(0));
            } else {
                simd<float, 128> z = 0.0f;
                block_store(cs + tid*256, z);
                block_store(cs + tid*256 + 128, z);
            }
            continue;
        }
        if constexpr (mode == 12) {  // x global->convert->select<16,1>->store cs, no xs staging
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10);
                simd<sycl::half, 128> hv = convert<sycl::half>(v);
                simd<uint16_t, 128> hu = hv.template bit_cast_view<uint16_t>();
                simd<uint16_t, 16> s16 = hu.select<16, 1>(0);
                simd<sycl::half, 16> hs = s16.template bit_cast_view<sycl::half>();
                simd<float, 16> sf = 0.0f;
#pragma unroll
                for (int l = 0; l < 16; ++l) { sycl::half hh = hs[l]; sf[l] = (float) hh; }
                block_store(cs + tid*256 + r*16, sf);
            }
            continue;
        }
        if constexpr (mode == 13) {  // global->SLM full 128 block_store, no select
            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + tid)*ne10);
            block_store(cs + tid*256, v);
            block_store(cs + tid*256 + 128, v);
            continue;
        }
        if constexpr (mode == 14) {  // const -> SLM store, then SLM block_load -> select -> GLOBAL store
            simd<float, 128> v((float) (tid + 1));
            block_store(cs + tid*256, v);
            it.barrier(sycl::access::fence_space::local_space);
            simd<float, 128> a = block_load<float, 128>(cs);  // thread 0's values
            simd<float, 16> a0 = a.select<16, 1>(0);
            block_store(y + (size_t) tok0*ldc + row0, a0);
            continue;
        }
        if constexpr (mode == 16) {  // control: global block_load -> global block_store, no SLM at all
            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + tid)*ne10);
            block_store(y + (size_t) tok0*ldc + row0 + tid*16, v.select<16, 1>(0));
            continue;
        }
        if constexpr (mode == 17) {  // global block_load, SLM store of reg-const; epilogue reads cs
            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + tid)*ne10);
            simd<float, 128> w = v + (float) (tid + 1);
            block_store(cs + tid*256, w);
            block_store(cs + tid*256 + 128, w);
            continue;
        }
        if constexpr (mode == 15) {  // select-derived value copied to plain simd, then SLM store
            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + tid)*ne10);
            simd<float, 16> s = v.select<16, 1>(0);
            simd<float, 16> p = 0.0f;
#pragma unroll
            for (int l = 0; l < 16; ++l) p[l] = s[l];
            block_store(cs + tid*256, p);
            block_store(cs + tid*256 + 128, p);
            continue;
        }
        const block_t * wrow = (const block_t *) w + (size_t) row0*nblks + kb;
        if constexpr (mode == 18) {  // register-only dpas: no SLM operands (gather + sub-64B
                                     // half SLM stores are both broken on 2026.1)
            simd<sycl::half, 128> xh16[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK_TQP);
                xh16[r] = convert<sycl::half>(v);
            }
            simd<sycl::half, 128> wd16[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const block_t * blk = wrow + (size_t) r*nblks;
                const uintptr_t qa = (uintptr_t) blk->qs;
                const uint32_t pa  = (uint32_t) (qa & 3);
                const char *   wa  = (const char *) (qa & ~3ull);
                const uint32_t nby = 8*k + pa;
                const uint16_t db = gather<uint16_t>((const uint16_t *) blk, simd<uint32_t, 1>(0u))[0];
                const float d = (float) sycl::bit_cast<sycl::half>(db);
                const uint32_t sd0 = gather<uint32_t>((const uint32_t *) wa, simd<uint32_t, 1>(pa))[0];
                const uint32_t qt = (uint32_t) gather<uint16_t>((const uint16_t *) blk->qs,
                                                                simd<uint32_t, 1>((uint32_t) (8*k - 2)))[0];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const simd<uint32_t, 32> offA = (uint32_t) ((63 - 32*h)*k + pa*8) - li*(uint32_t) k;
                    const simd<uint32_t, 32> by   = min(offA >> 3, nby - 4u);
                    const simd<uint32_t, 32> w0   = gather<uint32_t>((const uint32_t *) wa, by);
                    simd<uint32_t, 32> s = (w0 >> min(offA - 8u*by, 31u)) & 0xffffu;
                    if (h == 0) {
                        const simd<uint32_t, 32> rem = (uint32_t) (64*k + pa*8) - offA;
                        const simd_mask<32> wrap = rem < 16u;
                        const simd<uint32_t, 32> rc = merge(rem, simd<uint32_t, 32>(16u), wrap);
                        const simd<uint32_t, 32> fix = (qt >> (16u - rc)) |
                                                       ((sd0 & ((simd<uint32_t, 32>(1u) << (16u - rc)) - 1u)) << rc);
                        s = merge(fix, s, wrap);
                    }
                    const simd<uint32_t, 32> e = ((s & TQ_STATE_MASK) * 0x9e3779b1u) >> 21;
                    simd<uint32_t, 32> plut = gather<uint32_t>(
                            (const uint32_t *) &tq2t_lut_f16[0], e*4u);
                    simd<sycl::half, 64> hl = plut.template bit_cast_view<sycl::half>();
                    simd<sycl::half, 64> wd = convert<sycl::half>(convert<float>(hl)*d);
                    wd16[r].template select<64, 1>(h*64) = wd;
                }
            }
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                simd<uint32_t, 128> Bdw = 0u;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    simd<uint32_t, 64> xdu = xh16[n].template bit_cast_view<uint32_t>();
                    Bdw.template select<8, 16>(n) = xdu.template select<8, 1>(q*8);
                }
                simd<sycl::half, 256> B = Bdw.template bit_cast_view<sycl::half>();
                simd<sycl::half, 128> A0 = 0.0f, A1 = 0.0f;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    A0.template select<16, 1>(r*16) = wd16[r].template select<16, 1>(q*16);
                    A1.template select<16, 1>(r*16) = wd16[r+8].template select<16, 1>(q*16);
                }
                C0 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(C0, B, A0);
                C1 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(C1, B, A1);
            }
            continue;
        }
        // token-major 128-half runs: sub-64B half SLM block_stores are silently
        // dropped by the 2026.1 backend (slm18 probe), so never stage as 16-runs
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK_TQP);
            block_store(xs + r*128, convert<sycl::half>(v));
        }

#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const block_t * blk = wrow + (size_t) r*nblks;
            const uintptr_t qa = (uintptr_t) blk->qs;
            const uint32_t pa  = (uint32_t) (qa & 3);
            const char *   wa  = (const char *) (qa & ~3ull);
            const uint32_t nby = 8*k + pa;
            const uint16_t db = gather<uint16_t>((const uint16_t *) blk, simd<uint32_t, 1>(0u))[0];
            const float d = (float) sycl::bit_cast<sycl::half>(db);
            const uint32_t sd0 = gather<uint32_t>((const uint32_t *) wa, simd<uint32_t, 1>(pa))[0];
            const uint32_t qt = (uint32_t) gather<uint16_t>((const uint16_t *) blk->qs,
                                                            simd<uint32_t, 1>((uint32_t) (8*k - 2)))[0];

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const simd<uint32_t, 32> offA = (uint32_t) ((63 - 32*h)*k + pa*8) - li*(uint32_t) k;
                const simd<uint32_t, 32> by   = min(offA >> 3, nby - 4u);
                const simd<uint32_t, 32> w0   = gather<uint32_t>((const uint32_t *) wa, by);
                simd<uint32_t, 32> s = (w0 >> min(offA - 8u*by, 31u)) & 0xffffu;

                if (h == 0) {
                    const simd<uint32_t, 32> rem = (uint32_t) (64*k + pa*8) - offA;
                    const simd_mask<32> wrap = rem < 16u;
                    const simd<uint32_t, 32> rc = merge(rem, simd<uint32_t, 32>(16u), wrap);
                    const simd<uint32_t, 32> fix = (qt >> (16u - rc)) |
                                                   ((sd0 & ((simd<uint32_t, 32>(1u) << (16u - rc)) - 1u)) << rc);
                    s = merge(fix, s, wrap);
                }
                const simd<uint32_t, 32> e = ((s & TQ_STATE_MASK) * 0x9e3779b1u) >> 21;
                simd<uint32_t, 32> plut = gather<uint32_t>(
                        (const uint32_t *) &tq2t_lut_f16[0], e*4u);
                simd<sycl::half, 64> hl = plut.template bit_cast_view<sycl::half>();
                simd<sycl::half, 64> wd = convert<sycl::half>(convert<float>(hl)*d);
                block_store(ws + r*128 + h*64, wd);
            }
        }

        if constexpr (mode == 0) {
            const simd<uint32_t, 128> e16(0u, 1u);
            const simd<uint32_t, 128> ob = (e16 % 16u)*256u + (e16 / 16u)*4u;
            const simd<uint32_t, 128> oa = (e16 / 16u)*256u + (e16 % 16u)*2u;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                simd<uint32_t, 128> bd = gather<uint32_t>((const uint32_t *) xs,
                                                          ob + (uint32_t) q*32u);
                simd<sycl::half, 256> B = bd.template bit_cast_view<sycl::half>();
                simd<sycl::half, 128> A0 = gather<sycl::half>((const sycl::half *) ws,
                                                              oa + (uint32_t) q*32u);
                simd<sycl::half, 128> A1 = gather<sycl::half>((const sycl::half *) ws,
                                                              oa + (uint32_t) q*32u + 2048u);
                C0 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(C0, B, A0);
                C1 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(C1, B, A1);
            }
        } else {
            simd<float, 16> acc[16];
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < 8) {
                    acc[m] = C0.select<16, 1>(m*16);
                } else {
                    acc[m] = C1.select<16, 1>((m - 8)*16);
                }
            }
#pragma unroll
            for (int q = 0; q < 8; ++q) {
#pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    simd<float, 16> xv;
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        xv[n] = (float) xs[n*128 + q*16 + kk];
                    }
#pragma unroll
                    for (int m = 0; m < 16; ++m) {
                        acc[m] += (float) ws[m*128 + q*16 + kk]*xv;
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                C0.select<16, 1>(m*16) = acc[m];
            }
#pragma unroll
            for (int m = 8; m < 16; ++m) {
                C1.select<16, 1>((m - 8)*16) = acc[m];
            }
        }
    }

    if constexpr (mode == 6 || mode == 14 || mode == 16) return;  // these modes write y directly

    block_store(cs + tid*256, C0);
    block_store(cs + tid*256 + 128, C1);
    it.barrier(sycl::access::fence_space::local_space);

    if (tid == 0) {
#pragma unroll
        for (int t = 1; t < TQP_GEMM_WG; ++t) {
            C0 += block_load<float, 128>(cs + t*256);
            C1 += block_load<float, 128>(cs + t*256 + 128);
        }
        block_store(cs, C0);
        block_store(cs + 128, C1);
    }
    it.barrier(sycl::access::fence_space::local_space);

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

template <int k, int mode>
void mul_mat_tqp_gemm_dp(queue & q, const char * w, const float * x, float * y,
                         const int ncols, const int nrows, const int ldc,
                         const int ne10) {
    const sycl::range<3> grid(ncols / 16, nrows / 16, 1);
    const sycl::range<3> block_dims(1, 1, TQP_GEMM_WG);

    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint16_t, 1> slm(
            sycl::range<1>(TQP_GEMM_WG*(2*16*QK_TQP + 2*256)), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(grid * block_dims, block_dims),
            [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                tqp_gemm_dp_kernel<k, mode>(w, x, y, ldc, ne10, slm, it);
            });
    });
}

// ---- host reference ----
static float h2f(uint16_t b) { return (float) sycl::bit_cast<sycl::half>(b); }
static uint16_t f2h(float v) { const sycl::half h = sycl::half(v); return (uint16_t) sycl::bit_cast<uint16_t>(h); }

static uint32_t rng = 12345;
static float frand() {
    rng = rng*1664525u + 1013904223u;
    return ((rng >> 8) & 0xffff) / 65536.0f - 0.5f;
}

static float ref_w(const uint8_t * qs, int k, int iqs, float d) {
    const uint32_t s = tqp_state(qs, k, iqs >> 1);
    const uint32_t e = tq2t_hyb_index(2*s);
    return d * h2f(tq2t_lut_f16[2*e + (iqs & 1)]);
}

int main(int argc, char ** argv) {
    const int kk   = argc > 1 ? atoi(argv[1]) : 5;
    const int mode = argc > 2 ? atoi(argv[2]) : 0;
    const int nrows = argc > 3 ? atoi(argv[3]) : 16;
    const int ncols = argc > 4 ? atoi(argv[4]) : 16;
    const int nblks = argc > 5 ? atoi(argv[5]) : 1;
    const int ne10  = nblks*QK_TQP;

    queue q;
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str()); fflush(stdout);

    const size_t wbsz = kk == 5 ? sizeof(tqp5_t) : kk == 6 ? sizeof(tqp6_t) : sizeof(tqp7_t);
    const size_t wbytes = (size_t) nrows*nblks*wbsz;
    char * w = sycl::malloc_device<char>(wbytes, q);
    float * x = sycl::malloc_device<float>((size_t) ncols*ne10, q);
    float * y = sycl::malloc_device<float>((size_t) nrows*ncols, q);

    // host data
    std::vector<char> hw(wbytes);
    std::vector<float> hx((size_t) ncols*ne10);
    for (size_t i = 0; i < wbytes; ++i) hw[i] = (char) ((rng = rng*1664525u + 1013904223u) >> 24);
    // d: sane scale halves (exponent bias range), avoid denormal/NaN
    for (int r = 0; r < nrows; ++r) {
        for (int b = 0; b < nblks; ++b) {
            uint16_t dh = f2h(0.01f + 0.02f*(float)((r*b + r + b) % 37));
            memcpy(hw.data() + ((size_t) r*nblks + b)*wbsz, &dh, 2);
        }
    }
    for (auto & v : hx) v = frand();

    q.memcpy(w, hw.data(), wbytes).wait();
    q.memcpy(x, hx.data(), sizeof(float)*hx.size()).wait();
    q.fill(y, 0.0f, sizeof(float)*nrows*ncols).wait();

#define DISPATCH(KK) \
    switch (mode) { \
        case 0: mul_mat_tqp_gemm_dp<KK,0>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 1: mul_mat_tqp_gemm_dp<KK,1>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 2: mul_mat_tqp_gemm_dp<KK,2>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 4: mul_mat_tqp_gemm_dp<KK,4>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 5: mul_mat_tqp_gemm_dp<KK,5>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 6: mul_mat_tqp_gemm_dp<KK,6>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 7: mul_mat_tqp_gemm_dp<KK,7>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 8: mul_mat_tqp_gemm_dp<KK,8>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 9: mul_mat_tqp_gemm_dp<KK,9>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 10: mul_mat_tqp_gemm_dp<KK,10>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 11: mul_mat_tqp_gemm_dp<KK,11>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 12: mul_mat_tqp_gemm_dp<KK,12>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 13: mul_mat_tqp_gemm_dp<KK,13>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 14: mul_mat_tqp_gemm_dp<KK,14>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 15: mul_mat_tqp_gemm_dp<KK,15>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 16: mul_mat_tqp_gemm_dp<KK,16>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 17: mul_mat_tqp_gemm_dp<KK,17>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        case 18: mul_mat_tqp_gemm_dp<KK,18>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
        default: mul_mat_tqp_gemm_dp<KK,3>(q, w, x, y, ncols, nrows, nrows, ne10); break; \
    }
    if (kk == 5)      DISPATCH(5)
    else if (kk == 6) DISPATCH(6)
    else              DISPATCH(7)
#undef DISPATCH
    q.wait_and_throw();
    printf("kernel done\n"); fflush(stdout);

    std::vector<float> hy((size_t) nrows*ncols);
    q.memcpy(hy.data(), y, sizeof(float)*hy.size()).wait();

    // reference
    int bad = 0;
    if (mode == 6) {  // only y[0..15] meaningful: run0 of staged xs
        for (int r = 0; r < 16; ++r) {
            float want = (float) sycl::half(hx[r]);
            float got = hy[r];
            if (got != want) { if (bad < 8) printf("  m6 r=%d got %.6f want %.6f\n", r, got, want); ++bad; }
        }
        printf("k=%d mode=%d: bad=%d\n", kk, mode, bad);
        return bad ? 1 : 0;
    }
    if (mode == 7 || mode == 8 || mode == 9 || mode == 10) {  // every output = sum(tid+1) = 10
        for (int i = 0; i < nrows*ncols; ++i) {
            if (hy[i] != 10.0f) { if (bad < 8) printf("  m%d i=%d got %.1f want 10\n", mode, i, hy[i]); ++bad; }
        }
        printf("k=%d mode=%d: bad=%d\n", kk, mode, bad);
        return bad ? 1 : 0;
    }
    if (mode == 11 || mode == 12) {  // y[r][n] pattern: hx[n*ne10 + r] (col n, row r)
        for (int n = 0; n < ncols; ++n)
            for (int r = 0; r < nrows; ++r) {
                float want = (mode == 12) ? (float) sycl::half(hx[(size_t) n*ne10 + r])
                                          : hx[(size_t) n*ne10 + r];
                float got = hy[(size_t) n*nrows + r];
                if (got != want) { if (bad < 8) printf("  m%d n=%d r=%d got %.6f want %.6f\n", mode, n, r, got, want); ++bad; }
            }
        printf("k=%d mode=%d: bad=%d\n", kk, mode, bad);
        return bad ? 1 : 0;
    }
    if (mode == 13) {  // y[n][r] = sum_t hx[n*ne10 + t*16 + r]
        for (int n = 0; n < ncols; ++n)
            for (int r = 0; r < nrows; ++r) {
                float want = 0;
                for (int t = 0; t < 4; ++t) want += hx[(size_t) n*ne10 + t*16 + r];
                float got = hy[(size_t) n*nrows + r];
                if (got != want) { if (bad < 8) printf("  m13 n=%d r=%d got %.6f want %.6f\n", n, r, got, want); ++bad; }
            }
        printf("k=%d mode=%d: bad=%d\n", kk, mode, bad);
        return bad ? 1 : 0;
    }
    if (mode == 14) {  // y[0..15] = 1.0 (thread0 SLM value via block_load+select->global), rest untouched
        for (int r = 0; r < 16; ++r) {
            float got = hy[r];
            if (got != 1.0f) { if (bad < 8) printf("  m14 r=%d got %.6f want 1.0\n", r, got); ++bad; }
        }
        printf("k=%d mode=%d: bad=%d\n", kk, mode, bad);
        return bad ? 1 : 0;
    }
    if (mode == 15) {  // y[n][r] = sum_t hx[n*ne10 + t*16]
        for (int n = 0; n < ncols; ++n)
            for (int r = 0; r < nrows; ++r) {
                float want = 0;
                for (int t = 0; t < 4; ++t) want += hx[(size_t) n*ne10 + t*16];
                float got = hy[(size_t) n*nrows + r];
                if (got != want) { if (bad < 8) printf("  m15 n=%d r=%d got %.6f want %.6f\n", n, r, got, want); ++bad; }
            }
        printf("k=%d mode=%d: bad=%d\n", kk, mode, bad);
        return bad ? 1 : 0;
    }
    if (mode == 16) {  // global->global: y[tid*16+l] = hx[tid*ne10 + l]
        for (int i = 0; i < nrows*ncols; ++i) {
            int t = i/16, l = i%16;
            float want = hx[(size_t) t*ne10 + l];
            float got = hy[i];
            if (got != want) { if (bad < 8) printf("  m16 i=%d got %.6f want %.6f\n", i, got, want); ++bad; }
        }
        printf("k=%d mode=%d: bad=%d\n", kk, mode, bad);
        return bad ? 1 : 0;
    }
    if (mode == 17) {  // y[n][r] = sum_t (hx[n*ne10 + t*16 + r] + t+1)
        for (int n = 0; n < ncols; ++n)
            for (int r = 0; r < nrows; ++r) {
                float want = 10.0f;
                for (int t = 0; t < 4; ++t) want += hx[(size_t) n*ne10 + t*16 + r];
                float got = hy[(size_t) n*nrows + r];
                if (got != want) { if (bad < 8) printf("  m17 n=%d r=%d got %.6f want %.6f\n", n, r, got, want); ++bad; }
            }
        printf("k=%d mode=%d: bad=%d\n", kk, mode, bad);
        return bad ? 1 : 0;
    }
    for (int n = 0; n < ncols; ++n) {
        for (int r = 0; r < nrows; ++r) {
            double acc = 0.0;
            if (mode == 2) {   // const kernel: sum of (tid+1+kb) over the WG's k blocks
                for (int t = 0; t < 4; ++t)
                    for (int kb = t; kb < nblks; kb += 4) acc += (t + 1) + kb;
                if (r >= 8) acc = -acc;   // C1 branch
            } else if (mode == 4) {  // xs roundtrip: B gather pattern hits all 16 tokens x full k
                for (int t = 0; t < 4; ++t)
                    for (int kb = t; kb < nblks; kb += 4)
                        for (int i = 0; i < QK_TQP; ++i)
                            acc += (double) h2f(f2h(hx[(size_t) n*ne10 + kb*QK_TQP + i]));
                if (r >= 8) acc = 0.0;
            } else if (mode == 5) {  // ws roundtrip: A0 sums decoded rows 0..7, A1 sums rows 8..15
                for (int t = 0; t < 4; ++t)
                    for (int kb = t; kb < nblks; kb += 4) {
                        for (int m = (r < 8 ? 0 : 8); m < (r < 8 ? 8 : 16); ++m) {
                            const char * blk0 = hw.data() + ((size_t) m*nblks + kb)*wbsz;
                            uint16_t dh; memcpy(&dh, blk0, 2);
                            const float d = h2f(dh);
                            const uint8_t * qs = (const uint8_t *) blk0 + 2;
                            for (int q = 0; q < 8; ++q) {
                                double v = (double) h2f(f2h(ref_w(qs, kk, q*16 + n, d)));
                                acc += v;
                            }
                        }
                    }
            } else {
            for (int b = 0; b < nblks; ++b) {
                const char * blk = hw.data() + ((size_t) r*nblks + b)*wbsz;
                uint16_t dh; memcpy(&dh, blk, 2);
                const float d = h2f(dh);
                const uint8_t * qs = (const uint8_t *) blk + 2;
                for (int i = 0; i < QK_TQP; ++i) {
                    acc += (double) ref_w(qs, kk, i, d) * (double) hx[(size_t) n*ne10 + b*QK_TQP + i];
                }
                }
            }
            const float got = hy[(size_t) n*nrows + r];
            const float scale = 1.0f + (float) fabs(acc);
            const float diff = (float) fabs(acc - (double) got);
            if (!(diff <= 5e-3f*scale)) {
                if (bad < 8) printf("  n=%d r=%d got %.6f want %.6f diff %.6f\n", n, r, got, (float) acc, diff);
                ++bad;
            }
        }
    }
    printf("k=%d mode=%d %dx%dx%d: bad=%d\n", kk, mode, nrows, ncols, nblks, bad);
    sycl::free(w, q); sycl::free(x, q); sycl::free(y, q);
    return bad ? 1 : 0;
}
