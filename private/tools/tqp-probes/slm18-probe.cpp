// micro probe 18: exact real-kernel loop skeleton, staged bisection.
// WG=4 ESIMD threads, 3D nd_item like the real kernel. loop kb=tid..nblks step 4.
// v0: global x block_load -> convert -> select -> block_store xs slabs (no readback),
//     C0 += tid (so output nonzero); normal epilogue.
// v1: v0 + readback of own slab region 0 rows 0..7, C0 += converted values.
// v2: staging to xs + readback ws (unwritten) -> shows whether xs/ws alias.
// v3: staging + readback via ws slab instead (tests ws pointer).
// v4: v1 + it.barrier after staging (RAW fence test).
// v5: v1 + gather readback of 16 halves instead of block_load.
// want (v0): C0[m][n] = niter(tid)*tid summed over threads; epilogue -> y col n row m.
// want (v1): C = sum_t sum_kb sum_q? (keep q=0 only) x[tok0+r][kb*128 + e%16]... see below.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

using namespace sycl;
using namespace sycl::ext::intel::esimd;

#define WG 4
#define QK 128
#define XSZ (WG*16*QK)

template <int variant>
void run(queue & q, float * y, const float * x, const int ne10, const int ncols) {
    const int nblks = ne10 / QK;
    q.submit([&](handler & cgh) {
        local_accessor<uint16_t, 1> slm(range<1>(2*XSZ + WG*512 + WG*4096), cgh);
        cgh.parallel_for(nd_range<3>(range<3>(ncols/16, 1, 1) * range<3>(1, 1, WG), range<3>(1, 1, WG)),
            [=](nd_item<3> it) [[intel::sycl_explicit_simd]] {
                const int tid  = (int) it.get_local_id(2);
                const int row0 = (int) it.get_group(1)*16;
                const int tok0 = (int) it.get_group(0)*16;
                uint16_t * base = slm.get_pointer();
                const size_t slab = (size_t) tid*(8*16*16);
                half * xs = (half *) base + slab;
                half * ws = (half *) (base + XSZ) + slab;
                float * cs = (float *) (void *) (base + 2*XSZ);

                simd<float, 128> C0 = 0.0f, C1 = 0.0f;
                for (int kb = tid; kb < nblks; kb += WG) {
                    if constexpr (variant == 0 || variant == 1 || variant == 2 ||
                                  variant == 4 || variant == 5 || variant == 6) {
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK);
                            simd<half, 128> hv = convert<half>(v);
                            simd<uint16_t, 128> hu = hv.template bit_cast_view<uint16_t>();
#pragma unroll
                            for (int qq = 0; qq < 8; ++qq) {
                                block_store(xs + qq*256 + r*16, hu.template select<16, 1>(qq*16));
                            }
                        }
                    }
                    if constexpr (variant == 3) {
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK);
                            simd<half, 128> hv = convert<half>(v);
                            simd<uint16_t, 128> hu = hv.template bit_cast_view<uint16_t>();
#pragma unroll
                            for (int qq = 0; qq < 8; ++qq) {
                                block_store(ws + qq*256 + r*16, hu.template select<16, 1>(qq*16));
                            }
                        }
                    }
                    if constexpr (variant == 4) {
                        fence<0x20>();  // SLM barrier bit only, no workgroup sync
                    }
                    if constexpr (variant == 6) {
                        fence<memory_kind::local>();
                    }
                    if constexpr (variant == 1 || variant == 4 || variant == 6) {
                        simd<half, 128> a = block_load<half, 128>(xs);
                        C0 += convert<float>(a);
                    }
                    if constexpr (variant == 5) {
                        simd<half, 128> a = 0.0f;
#pragma unroll
                        for (int rr = 0; rr < 8; ++rr) {
                            a.template select<16, 1>(rr*16) =
                                gather<half>(xs + rr*16, simd<uint32_t, 16>(0u, 2u));
                        }
                        C0 += convert<float>(a);
                    }
                    if constexpr (variant == 2 || variant == 3) {
                        simd<half, 128> a = block_load<half, 128>(ws);
                        C0 += convert<float>(a);
                    }
                    if constexpr (variant == 7) {  // float SLM, 16-float runs, float readback
                        float * xf = cs + 256*WG + (size_t) tid*2048;
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK);
#pragma unroll
                            for (int qq = 0; qq < 8; ++qq) {
                                block_store(xf + qq*256 + r*16, v.select<16, 1>(qq*16));
                            }
                        }
                        C0 += block_load<float, 128>(xf);
                    }
                    if constexpr (variant == 8) {  // float SLM, 32-float runs
                        float * xf = cs + 256*WG + (size_t) tid*2048;
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK);
#pragma unroll
                            for (int qq = 0; qq < 4; ++qq) {
                                block_store(xf + qq*512 + r*32, v.select<32, 1>(qq*32));
                            }
                        }
                        C0 += block_load<float, 128>(xf);
                    }
                    if constexpr (variant == 9) {  // float SLM, 16-float runs from PLAIN simd source
                        float * xf = cs + 256*WG + (size_t) tid*2048;
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK);
                            simd<float, 128> p = 0.0f;
#pragma unroll
                            for (int l = 0; l < 128; ++l) p[l] = (float) (half) v[l];
#pragma unroll
                            for (int qq = 0; qq < 8; ++qq) {
                                block_store(xf + qq*256 + r*16, p.select<16, 1>(qq*16));
                            }
                        }
                        C0 += block_load<float, 128>(xf);
                    }
                    if constexpr (variant == 10) {  // half SLM, 32-half runs, 128 read
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK);
                            simd<half, 128> hv = convert<half>(v);
                            simd<uint16_t, 128> hu = hv.template bit_cast_view<uint16_t>();
#pragma unroll
                            for (int qq = 0; qq < 4; ++qq) {
                                block_store(xs + qq*512 + r*32, hu.template select<32, 1>(qq*32));
                            }
                        }
                        C0 += convert<float>(block_load<half, 128>(xs));
                    }
                    if constexpr (variant == 11) {  // half SLM, 16-half runs, gather readback
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10 + kb*QK);
                            simd<half, 128> hv = convert<half>(v);
                            simd<uint16_t, 128> hu = hv.template bit_cast_view<uint16_t>();
#pragma unroll
                            for (int qq = 0; qq < 8; ++qq) {
                                block_store(xs + qq*256 + r*16, hu.template select<16, 1>(qq*16));
                            }
                        }
                        simd<half, 128> a = 0.0f;
#pragma unroll
                        for (int rr = 0; rr < 8; ++rr) {
                            a.template select<16, 1>(rr*16) =
                                gather<half>(xs + rr*16, simd<uint32_t, 16>(0u, 2u));
                        }
                        C0 += convert<float>(a);
                    }
                    if constexpr (variant == 0) {
                        C0 += (float) tid;
                    }
                }
                if constexpr (variant == 12) {  // half roundtrip OUTSIDE the loop
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10);
                        simd<half, 128> hv = convert<half>(v);
                        simd<uint16_t, 128> hu = hv.template bit_cast_view<uint16_t>();
#pragma unroll
                        for (int qq = 0; qq < 8; ++qq) {
                            block_store(xs + qq*256 + r*16, hu.template select<16, 1>(qq*16));
                        }
                    }
                    C0 += convert<float>(block_load<half, 128>(xs));
                }
                if constexpr (variant == 13) {  // half SLM, full-128-half runs
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10);
                        simd<half, 128> hv = convert<half>(v);
                        block_store(xs + r*128, hv);
                    }
                    C0 += convert<float>(block_load<half, 128>(xs));
                }
                if constexpr (variant == 14) {  // halves packed into dwords, stored as u32
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10);
                        simd<half, 128> hv = convert<half>(v);
                        simd<uint16_t, 128> hu = hv.template bit_cast_view<uint16_t>();
                        simd<uint32_t, 64> d;
#pragma unroll
                        for (int l = 0; l < 64; ++l) d[l] = hu[2*l] | ((uint32_t) hu[2*l+1] << 16);
                        block_store((uint32_t *) (void *) xs + r*64, d);
                    }
                    C0 += convert<float>(block_load<half, 128>(xs));
                }
                if constexpr (variant == 15) {  // half SLM, 16-runs from PLAIN u16 source
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10);
                        simd<uint16_t, 128> p = 0;
#pragma unroll
                        for (int l = 0; l < 128; ++l) {
                            const half h = (half) v[l];
                            p[l] = *(uint16_t *) (void *) &h;
                        }
#pragma unroll
                        for (int qq = 0; qq < 8; ++qq) {
                            block_store(xs + qq*256 + r*16, p.select<16, 1>(qq*16));
                        }
                    }
                    C0 += convert<float>(block_load<half, 128>(xs));
                }
                if constexpr (variant == 16) {  // half SLM, 64-half (128B) runs
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        simd<float, 128> v = block_load<float, 128>(x + (size_t) (tok0 + r)*ne10);
                        simd<half, 128> hv = convert<half>(v);
#pragma unroll
                        for (int qq = 0; qq < 2; ++qq) {
                            block_store(xs + r*128 + qq*64, hv.template select<64, 1>(qq*64));
                        }
                    }
                    C0 += convert<float>(block_load<half, 128>(xs));
                }
                block_store(cs + tid*256, C0);
                block_store(cs + tid*256 + 128, C1);
                it.barrier(sycl::access::fence_space::local_space);
                if (tid == 0) {
#pragma unroll
                    for (int t = 1; t < WG; ++t) {
                        C0 += block_load<float, 128>(cs + t*256);
                    }
                    block_store(cs, C0);
                }
                it.barrier(sycl::access::fence_space::local_space);
                float * ycol = y + row0 + (size_t) (tok0 + tid*4)*ncols;
                simd<float, 128> c0 = block_load<float, 128>(cs);
                simd<float, 128> c1 = block_load<float, 128>(cs + 128);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    simd<float, 16> v;
                    v.select<8, 1>(0) = c0.select<8, 16>(tid*4 + c);
                    v.select<8, 1>(8) = c1.select<8, 16>(tid*4 + c);
                    block_store(ycol + c*ncols, v);
                }
            });
    });
}

int main(int argc, char ** argv) {
    const int ne10 = argc > 1 ? atoi(argv[1]) : 128;   // nblks = ne10/128
    const int ncols = 16;
    queue q;
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str()); fflush(stdout);
    float * y = malloc_device<float>(16*16, q);
    float * x = malloc_device<float>(16*ne10, q);
    std::vector<float> hx(16*ne10);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = (float) ((i*37u) % 101u) * 0.01f - 0.5f;
    q.memcpy(x, hx.data(), sizeof(float)*hx.size()).wait();

    int badall = 0;
#define RUN(V) case V: run<V>(q, y, x, ne10, ncols); break;
    for (int variant = 0; variant <= 16; ++variant) {
        q.fill(y, -9.0f, sizeof(float)*16*16).wait();
        switch (variant) { RUN(0) RUN(1) RUN(2) RUN(3) RUN(4) RUN(5) RUN(6) RUN(7) RUN(8) RUN(9)
                           RUN(10) RUN(11) RUN(12) RUN(13) RUN(14) RUN(15) RUN(16) }
#undef RUN
        q.wait_and_throw();
        std::vector<float> hy(16*16);
        q.memcpy(hy.data(), y, sizeof(float)*hy.size()).wait();
        int bad = 0;
        for (int n = 0; n < 16; ++n) {
            for (int m = 0; m < 16; ++m) {
                float want;
                if (variant == 0) {
                    want = 0;      // C1 stays 0: only m<8 nonzero
                    if (m < 8) for (int t = 0; t < WG; ++t) { int ni = 0; for (int kb = t; kb < ne10/QK; kb += WG) ++ni; want += ni*t; }
                } else if (variant == 13 || variant == 14 || variant == 16) {
                    // full-row layouts: e = kk of row 0 -> y[n][m] = x[0][m*16+n], x4 reduce
                    want = 0;
                    if (m < 8) want = WG*(float)(half)hx[m*16 + n];
                } else if (variant == 12 || variant == 15) {
                    // outside loop, kb=0 only: e = r*16+kk -> y[n][m] = x[m][n]
                    want = 0;
                    if (m < 8) want = WG*(float)(half)hx[m*ne10 + n];
                } else if (variant == 8 || variant == 10) {
                    // 32-wide runs: e = r*32+kk -> m = 2r + kk/16, n = kk%16; readback rows 0..3
                    want = 0;
                    if (m < 8)
                        for (int kb = 0; kb < ne10/QK; ++kb)
                            want += (float)(half)hx[(m/2)*ne10 + kb*QK + (m%2)*16 + n];
                } else if (variant == 2) {
                    want = hy[n*16 + m];  // ws unwritten: report only
                } else {  // 1,3,4,5,6,7,9,11: 16-wide runs -> y[n][m] = sum_kb x[m][kb*128+n]
                    want = 0;
                    if (m < 8)
                        for (int kb = 0; kb < ne10/QK; ++kb)
                            want += (float)(half)hx[m*ne10 + kb*QK + n];
                }
                const float tol = 1e-3f*(1.0f + std::fabs(want));
                if (std::fabs(hy[n*16 + m] - want) > tol) ++bad;
            }
        }
        printf("variant=%d ne10=%d bad=%d  y[0][0..3]=%.3f %.3f %.3f %.3f\n",
               variant, ne10, bad, hy[0], hy[1], hy[2], hy[3]); fflush(stdout);
        badall += (variant == 2) ? 0 : bad;
    }
    return badall ? 1 : 0;
}
