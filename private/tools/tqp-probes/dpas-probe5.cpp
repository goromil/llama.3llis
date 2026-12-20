// probe 5: dpas + 2d block ops, one step per run (crash-safe): dpas-probe5 <n>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdlib>
#include <cmath>

using namespace sycl;
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

int main(int argc, char ** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 0;
    printf("step %d start\n", n); fflush(stdout);
    queue q;

    half * Ah = malloc_device<half>(8 * 16, q);
    half * Bh = malloc_device<half>(16 * 16, q);
    float * Cout = malloc_device<float>(128, q);
    half ha[128], hb[256];
    for (int m = 0; m < 8; ++m)
        for (int k = 0; k < 16; ++k) ha[m*16 + k] = half(100.0f * m + k);
    for (int nn = 0; nn < 16; ++nn)
        for (int k = 0; k < 16; ++k) hb[nn*16 + k] = half((float) nn + (float) k / 16.0f);
    q.memcpy(Ah, ha, sizeof(ha)).wait();
    q.memcpy(Bh, hb, sizeof(hb)).wait();
    printf("buffers ok\n"); fflush(stdout);

    if (n == 0) {  // plain loads + stores, no dpas
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<half, 128> A = block_load<half, 128>(Ah);
                    simd<half, 256> B = block_load<half, 256>(Bh);
                    simd<float, 128> C = convert<float>(A);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        simd<float, 16> c16;
#pragma unroll
                        for (int e = 0; e < 16; ++e) c16[e] = C[i*16 + e];
                        block_store(Cout + i*16, c16);
                    }
                });
        }).wait();
        float hc[128];
        q.memcpy(hc, Cout, 128 * sizeof(float)).wait();
        printf("s0_no_dpas: hc[0]=%g hc[127]=%g\n", hc[0], hc[127]); fflush(stdout);
    }

    if (n == 1) {  // dpas, row-major expectation check + raw dump
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<half, 128> A = block_load<half, 128>(Ah);
                    simd<half, 256> B = block_load<half, 256>(Bh);
                    simd<float, 128> C = 0.0f;
                    C = xmx::dpas<8, 8, float, float, half, half>(C, B, A);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        simd<float, 16> c16;
#pragma unroll
                        for (int e = 0; e < 16; ++e) c16[e] = C[i*16 + e];
                        block_store(Cout + i*16, c16);
                    }
                });
        }).wait();
        float hc[128];
        q.memcpy(hc, Cout, 128 * sizeof(float)).wait();
        printf("s1_dpas raw dump (128 floats as 8 rows of 16):\n"); fflush(stdout);
        for (int i = 0; i < 8; ++i) {
            printf("r%d: ", i);
            for (int j = 0; j < 16; ++j) printf("%7.0f", hc[i*16 + j]);
            printf("\n"); fflush(stdout);
        }
        int bad = 0;
        for (int m = 0; m < 8; ++m)
            for (int nn = 0; nn < 16; ++nn) {
                float want = 0;
                for (int k = 0; k < 16; ++k) want += (100.0f*m + k) * (nn + k/16.0f);
                if (std::fabs(hc[m*16 + nn] - want) > 0.5f) ++bad;
            }
        printf("dpas_rowmajor: bad=%d\n", bad); fflush(stdout);
    }

    if (n == 2) {  // dpas with WG=4 (like the real kernel)
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(4), range<1>(4)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<half, 128> A = block_load<half, 128>(Ah);
                    simd<half, 256> B = block_load<half, 256>(Bh);
                    simd<float, 128> C = 0.0f;
                    C = xmx::dpas<8, 8, float, float, half, half>(C, B, A);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        simd<float, 16> c16;
#pragma unroll
                        for (int e = 0; e < 16; ++e) c16[e] = C[i*16 + e];
                        block_store(Cout + i*16, c16);
                    }
                });
        }).wait();
        float hc[128];
        q.memcpy(hc, Cout, 128 * sizeof(float)).wait();
        int bad = 0;
        for (int m = 0; m < 8; ++m)
            for (int nn = 0; nn < 16; ++nn) {
                float want = 0;
                for (int k = 0; k < 16; ++k) want += (100.0f*m + k) * (nn + k/16.0f);
                if (std::fabs(hc[m*16 + nn] - want) > 0.5f) ++bad;
            }
        printf("s2_dpas_wg4: bad=%d\n", bad); fflush(stdout);
    }

    if (n == 4) {  // P1: A[m][k]=m+1, B=1 -> C[p] = 16*(m+1) -> m at each C position
        half ha4[128], hb4[256];
        for (int m = 0; m < 8; ++m)
            for (int k = 0; k < 16; ++k) ha4[m*16 + k] = half((float) (m + 1));
        for (int i = 0; i < 256; ++i) hb4[i] = half(1.0f);
        q.memcpy(Ah, ha4, sizeof(ha4)).wait();
        q.memcpy(Bh, hb4, sizeof(hb4)).wait();
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<half, 128> A = block_load<half, 128>(Ah);
                    simd<half, 256> B = block_load<half, 256>(Bh);
                    simd<float, 128> C = 0.0f;
                    C = xmx::dpas<8, 8, float, float, half, half>(C, B, A);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        simd<float, 16> c16;
#pragma unroll
                        for (int e = 0; e < 16; ++e) c16[e] = C[i*16 + e];
                        block_store(Cout + i*16, c16);
                    }
                });
        }).wait();
        float hc[128];
        q.memcpy(hc, Cout, 128 * sizeof(float)).wait();
        printf("P1_m_at_pos: ");
        for (int p = 0; p < 128; ++p) printf("%d,", (int) (hc[p] / 16.0f + 0.5f) - 1);
        printf("\n"); fflush(stdout);
    }

    if (n == 5) {  // P5: A flat = f+1 unique, B token-major identity -> C[p] = a(m_p,n_p)+1
        half ha5[128], hb5[256];
        for (int f = 0; f < 128; ++f) ha5[f] = half((float) (f + 1));
        for (int i = 0; i < 256; ++i) hb5[i] = half(0.0f);
        for (int k = 0; k < 16; ++k) hb5[k*16 + k] = half(1.0f);
        q.memcpy(Ah, ha5, sizeof(ha5)).wait();
        q.memcpy(Bh, hb5, sizeof(hb5)).wait();
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<half, 128> A = block_load<half, 128>(Ah);
                    simd<half, 256> B = block_load<half, 256>(Bh);
                    simd<float, 128> C = 0.0f;
                    C = xmx::dpas<8, 8, float, float, half, half>(C, B, A);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        simd<float, 16> c16;
#pragma unroll
                        for (int e = 0; e < 16; ++e) c16[e] = C[i*16 + e];
                        block_store(Cout + i*16, c16);
                    }
                });
        }).wait();
        float hc[128];
        q.memcpy(hc, Cout, 128 * sizeof(float)).wait();
        printf("P5_flat_at_pos: ");
        for (int p = 0; p < 128; ++p) printf("%d,", (int) (hc[p] + 0.5f) - 1);
        printf("\n"); fflush(stdout);
    }

    if (n == 6) {  // P10: A naive row-major, B token-major with columns permuted by inter
        half ha6[128], hb6[256];
        for (int m = 0; m < 8; ++m)
            for (int k = 0; k < 16; ++k) ha6[m*16 + k] = half(100.0f * m + k);
        for (int nn = 0; nn < 16; ++nn)
            for (int p = 0; p < 16; ++p) {
                int k = 2*(p % 8) + p / 8;
                hb6[nn*16 + p] = half((float) nn + (float) k / 16.0f);
            }
        q.memcpy(Ah, ha6, sizeof(ha6)).wait();
        q.memcpy(Bh, hb6, sizeof(hb6)).wait();
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<half, 128> A = block_load<half, 128>(Ah);
                    simd<half, 256> B = block_load<half, 256>(Bh);
                    simd<float, 128> C = 0.0f;
                    C = xmx::dpas<8, 8, float, float, half, half>(C, B, A);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        simd<float, 16> c16;
#pragma unroll
                        for (int e = 0; e < 16; ++e) c16[e] = C[i*16 + e];
                        block_store(Cout + i*16, c16);
                    }
                });
        }).wait();
        float hc[128];
        q.memcpy(hc, Cout, 128 * sizeof(float)).wait();
        int bad = 0;
        for (int m = 0; m < 8; ++m)
            for (int nn = 0; nn < 16; ++nn) {
                float want = 0;
                for (int k = 0; k < 16; ++k) want += (100.0f*m + k) * (nn + k/16.0f);
                if (std::fabs(hc[m*16 + nn] - want) > 0.5f) {
                    if (bad < 6) printf("P10 C[%d][%d]: got %g want %g\n", m, nn, hc[m*16+nn], want);
                    ++bad;
                }
            }
        printf("P10_dpas_interleaved_B: bad=%d\n", bad); fflush(stdout);
    }

    if (n == 7) {  // P12: A[m][k]=129m+k+1 unique, B[n][k]=n+1 -> C[p] = (n+1)(129 m_p + k_p + 1)
        half ha7[128], hb7[256];
        for (int m = 0; m < 8; ++m)
            for (int k = 0; k < 16; ++k) ha7[m*16 + k] = half(129.0f * m + k + 1);
        for (int nn = 0; nn < 16; ++nn)
            for (int p = 0; p < 16; ++p) hb7[nn*16 + p] = half((float) (nn + 1));
        q.memcpy(Ah, ha7, sizeof(ha7)).wait();
        q.memcpy(Bh, hb7, sizeof(hb7)).wait();
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<half, 128> A = block_load<half, 128>(Ah);
                    simd<half, 256> B = block_load<half, 256>(Bh);
                    simd<float, 128> C = 0.0f;
                    C = xmx::dpas<8, 8, float, float, half, half>(C, B, A);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        simd<float, 16> c16;
#pragma unroll
                        for (int e = 0; e < 16; ++e) c16[e] = C[i*16 + e];
                        block_store(Cout + i*16, c16);
                    }
                });
        }).wait();
        float hc[128];
        q.memcpy(hc, Cout, 128 * sizeof(float)).wait();
        printf("P12 raw: \n"); fflush(stdout);
        for (int p = 0; p < 128; ++p) {
            printf("%d: %g\n", p, hc[p]);
        }
        fflush(stdout);
    }

    if (n == 8) {  // P13: A naive row-major, B VNNI [k/2][n][k%2] identity markers -> ka(kb^-1)
        half ha8[128], hb8[256];
        for (int m = 0; m < 8; ++m)
            for (int k = 0; k < 16; ++k) ha8[m*16 + k] = half(100.0f * m + k);
        for (int i = 0; i < 256; ++i) hb8[i] = half(0.0f);
        for (int n = 0; n < 16; ++n) {
            int k = n;  // delta at k=n
            hb8[2*((k/2)*16 + n) + (k%2)] = half((float) (n + 1));
        }
        q.memcpy(Ah, ha8, sizeof(ha8)).wait();
        q.memcpy(Bh, hb8, sizeof(hb8)).wait();
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<half, 128> A = block_load<half, 128>(Ah);
                    simd<half, 256> B = block_load<half, 256>(Bh);
                    simd<float, 128> C = 0.0f;
                    C = xmx::dpas<8, 8, float, float, half, half>(C, B, A);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        simd<float, 16> c16;
#pragma unroll
                        for (int e = 0; e < 16; ++e) c16[e] = C[i*16 + e];
                        block_store(Cout + i*16, c16);
                    }
                });
        }).wait();
        float hc[128];
        q.memcpy(hc, Cout, 128 * sizeof(float)).wait();
        printf("P13 raw (want C[m*16+n] = (n+1)*(100m + ka(kb^-1(n)))): \n"); fflush(stdout);
        for (int p = 0; p < 128; ++p) printf("%d: %g\n", p, hc[p]);
        fflush(stdout);
    }

    if (n == 9) {  // P14: A row-major, B VNNI [k/2][n][k%2] = x[n][k] -> full dot product check
        half ha9[128], hb9[256];
        for (int m = 0; m < 8; ++m)
            for (int k = 0; k < 16; ++k) ha9[m*16 + k] = half(100.0f * m + k);
        for (int n = 0; n < 16; ++n)
            for (int k = 0; k < 16; ++k) hb9[2*((k/2)*16 + n) + (k%2)] = half((float) n + (float) k / 16.0f);
        q.memcpy(Ah, ha9, sizeof(ha9)).wait();
        q.memcpy(Bh, hb9, sizeof(hb9)).wait();
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<half, 128> A = block_load<half, 128>(Ah);
                    simd<half, 256> B = block_load<half, 256>(Bh);
                    simd<float, 128> C = 0.0f;
                    C = xmx::dpas<8, 8, float, float, half, half>(C, B, A);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        simd<float, 16> c16;
#pragma unroll
                        for (int e = 0; e < 16; ++e) c16[e] = C[i*16 + e];
                        block_store(Cout + i*16, c16);
                    }
                });
        }).wait();
        float hc[128];
        q.memcpy(hc, Cout, 128 * sizeof(float)).wait();
        int bad = 0;
        for (int m = 0; m < 8; ++m)
            for (int nn = 0; nn < 16; ++nn) {
                float want = 0;
                for (int k = 0; k < 16; ++k) want += (100.0f*m + k) * (nn + k/16.0f);
                if (std::fabs(hc[m*16 + nn] - want) > 0.5f) {
                    if (bad < 8) printf("P14 C[%d][%d]: got %g want %g\n", m, nn, hc[m*16+nn], want);
                    ++bad;
                }
            }
        printf("P14_dpas_vnni_B: bad=%d\n", bad); fflush(stdout);
    }

    if (n == 10) {  // kernel path: B memory token-major, VNNI dword order via rdregion in-kernel
        half ha10[128], hb10[256];
        for (int m = 0; m < 8; ++m)
            for (int k = 0; k < 16; ++k) ha10[m*16 + k] = half(100.0f * m + k);
        for (int n = 0; n < 16; ++n)
            for (int k = 0; k < 16; ++k) hb10[n*16 + k] = half((float) n + (float) k / 16.0f);
        q.memcpy(Ah, ha10, sizeof(ha10)).wait();
        q.memcpy(Bh, hb10, sizeof(hb10)).wait();
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<half, 128> A = block_load<half, 128>(Ah);
                    simd<uint32_t, 128> bu = block_load<uint32_t, 128>((const uint32_t *) Bh);
                    simd<uint32_t, 128> bp;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        bp.template select<16, 1>(p*16) = bu.template select<16, 8>(p);
                    }
                    simd<half, 256> B = bp.template bit_cast_view<half>();
                    simd<float, 128> C = 0.0f;
                    C = xmx::dpas<8, 8, float, float, half, half>(C, B, A);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        simd<float, 16> c16;
#pragma unroll
                        for (int e = 0; e < 16; ++e) c16[e] = C[i*16 + e];
                        block_store(Cout + i*16, c16);
                    }
                });
        }).wait();
        float hc[128];
        q.memcpy(hc, Cout, 128 * sizeof(float)).wait();
        int bad = 0;
        for (int m = 0; m < 8; ++m)
            for (int nn = 0; nn < 16; ++nn) {
                float want = 0;
                for (int k = 0; k < 16; ++k) want += (100.0f*m + k) * (nn + k/16.0f);
                if (std::fabs(hc[m*16 + nn] - want) > 0.5f) {
                    if (bad < 8) printf("P15 C[%d][%d]: got %g want %g\\n", m, nn, hc[m*16+nn], want);
                    ++bad;
                }
            }
        printf("P15_kernel_vnni_permute: bad=%d\\n", bad); fflush(stdout);
    }

    free(Ah, q); free(Bh, q); free(Cout, q);
    printf("done\n"); fflush(stdout);
    return 0;
}
