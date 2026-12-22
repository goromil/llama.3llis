// s8 xmx dpas ground truth: does dpas<8,8,int,int,s8,s8> accept exec size 16,
// is K=32 per dpas (OpsPerChannel 4), and is the B VNNI dword order
// [token n][k-group] at stride 16 (the tqp.cpp f16 idiom) correct for s8.
// C[m][n] expected at lane position m*16 + n.
//
// build: build-s8dpas-probe.cmd   run: s8dpas-probe.exe

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

using namespace sycl;
using namespace sycl::ext::intel::esimd;

// one tile: C[8][16] = A[8][K] (row-major) x B[K][16] (token-major: n*K+k)
template <int K, int NDPAS>
ESIMD_INLINE void k_s8dpas(const int8_t * a, const int8_t * b, float * y) {
    constexpr int M = 8, N = 16;
    simd<int8_t, M*K> A = block_load<int8_t, M*K>(a);
    simd<int8_t, K*N> Bk = block_load<int8_t, K*N>(b);  // element e = n*K + k

    simd<uint32_t, K/4*N> bdu = Bk.template bit_cast_view<uint32_t>();
    // dword d = token d/(K/4), k-group d%(K/4); VNNI: token n's dwords at stride 16

    simd<int, M*N> C = 0;
#pragma unroll
    for (int q = 0; q < NDPAS; ++q) {
        simd<int8_t, M*32> Aq = 0;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            Aq.template select<32, 1>(m*32) =
                A.template select<32, 1>(m*K + q*32);
        }
        // slice q covers k [q*32, q*32+32) = k-groups [q*8, q*8+8) per token
        simd<uint32_t, 8*N> Bdw = 0u;
#pragma unroll
        for (int n = 0; n < N; ++n) {
            Bdw.template select<8, N>(n) = bdu.template select<8, 1>(n*(K/4) + q*8);
        }
        simd<int8_t, 32*N> Bq = Bdw.template bit_cast_view<int8_t>();
        C = xmx::dpas<8, 8, int, int, int8_t, int8_t>(C, Bq, Aq);
    }
    block_store(y, convert<float>(C));
}

template <int K, int NDPAS>
static void run(queue & q, const int8_t * ha, const int8_t * hb, float * hy) {
    int8_t * a = malloc_device<int8_t>(8*K + K*16, q);
    int8_t * b = a + 8*K;
    float *  y = malloc_device<float>(8*16, q);
    q.memcpy(a, ha, 8*K);
    q.memcpy(b, hb, K*16);
    q.submit([&](handler & cgh) {
        cgh.single_task([=]() [[intel::sycl_explicit_simd]] {
            k_s8dpas<K, NDPAS>(a, b, y);
        });
    });
    q.wait();
    q.memcpy(hy, y, 8*16*sizeof(float)).wait();
    free(a, q);
    free(y, q);
}

int main() {
    queue q{ gpu_selector_v };
    printf("dev: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    struct { int K, ndpas; } cases[] = { {32, 1}, {64, 2}, {128, 4} };
    int fails = 0;
    for (auto & c : cases) {
        const int K = c.K, NDPAS = c.ndpas;
        std::vector<int8_t> a(8*K), b(K*16);
        std::vector<float>  y(8*16, 0.f);
        srand(1234 + K);
        for (auto & v : a) v = (int8_t) (rand() % 255 - 127);
        for (auto & v : b) v = (int8_t) (rand() % 255 - 127);

        switch (K) {
            case 32:  run<32, 1>(q, a.data(), b.data(), y.data()); break;
            case 64:  run<64, 2>(q, a.data(), b.data(), y.data()); break;
            case 128: run<128, 4>(q, a.data(), b.data(), y.data()); break;
        }

        int bad = 0;
        double worst = 0;
        for (int m = 0; m < 8; ++m) {
            for (int n = 0; n < 16; ++n) {
                int32_t ref = 0;
                for (int k = 0; k < K; ++k) ref += (int32_t) a[m*K + k] * (int32_t) b[n*K + k];
                double err = (double) y[m*16 + n] - (double) ref;
                if (err < 0) err = -err;
                if (err > 0) { bad++; if (err > worst) worst = err; }
            }
        }
        printf("K=%3d dpas=%d: %s (bad=%d worst=%g)\n", K, NDPAS, bad ? "FAIL" : "OK", bad, worst);
        fails += bad ? 1 : 0;
    }
    printf("%s\n", fails ? "S8 DPAS PROBE FAIL" : "S8 DPAS PROBE OK");
    return fails;
}
