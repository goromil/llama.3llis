// probe 4: gather variants, one per process run: gather-probe <n>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdlib>

using namespace sycl;
using namespace sycl::ext::intel::esimd;

int main(int argc, char ** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 0;
    queue q;
    uint8_t * buf = malloc_device<uint8_t>(256, q);
    float * gout = malloc_device<float>(64, q);
    uint8_t hbuf[256];
    for (int i = 0; i < 256; ++i) hbuf[i] = (uint8_t) (i * 7 + 3);
    q.memcpy(buf, hbuf, 256).wait();

    if (n == 0) {  // no gather: just iota-derived u32 -> f32 store
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<uint32_t, 32> offs(0u, 4u);
                    block_store(gout, convert<float>(offs));
                });
        }).wait();
        printf("s0_no_gather: ok\n");
    }

    if (n == 1) {  // gather u32, 16 offsets (1/channel), unaligned
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<uint32_t, 16> offs(3u, 4u);
                    simd<uint32_t, 16> v = gather<uint32_t>((const uint32_t *) buf, offs);
                    block_store(gout, convert<float>(v));
                });
        }).wait();
        float hv[16];
        q.memcpy(hv, gout, 16 * sizeof(float)).wait();
        int bad = 0;
        for (int j = 0; j < 16; ++j) {
            uint32_t want = (uint32_t) buf[3+4*j] | ((uint32_t) buf[3+4*j+1] << 8) |
                            ((uint32_t) buf[3+4*j+2] << 16) | ((uint32_t) buf[3+4*j+3] << 24);
            if ((uint32_t) hv[j] != want) ++bad;
        }
        printf("s1_gather_u32_x16_unaligned: bad=%d\n", bad);
    }

    if (n == 2) {  // gather u32, 32 offsets (2/channel), unaligned
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<uint32_t, 32> offs(3u, 4u);
                    simd<uint32_t, 32> v = gather<uint32_t>((const uint32_t *) buf, offs);
                    block_store(gout, convert<float>(v));
                });
        }).wait();
        float hv[32];
        q.memcpy(hv, gout, 32 * sizeof(float)).wait();
        int bad = 0;
        for (int j = 0; j < 32; ++j) {
            uint32_t want = (uint32_t) buf[3+4*j] | ((uint32_t) buf[3+4*j+1] << 8) |
                            ((uint32_t) buf[3+4*j+2] << 16) | ((uint32_t) buf[3+4*j+3] << 24);
            if ((uint32_t) hv[j] != want) ++bad;
        }
        printf("s2_gather_u32_x32_unaligned: bad=%d\n", bad);
    }

    if (n == 3) {  // gather u8, 32 offsets
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<uint32_t, 32> offs(0u, 3u);
                    simd<uint8_t, 32> b0 = gather<uint8_t>((const uint8_t *) buf, offs);
                    block_store(gout, convert<float>(convert<uint32_t>(b0)));
                });
        }).wait();
        float hv[32];
        q.memcpy(hv, gout, 32 * sizeof(float)).wait();
        int bad = 0;
        for (int j = 0; j < 32; ++j) {
            if ((uint32_t) hv[j] != (uint32_t) buf[3*j]) ++bad;
        }
        printf("s3_gather_u8_x32: bad=%d\n", bad);
    }

    if (n == 4) {  // gather u16, 32 offsets, arbitrary byte parity
        q.submit([&](handler & h) {
            h.parallel_for(nd_range<1>(range<1>(16), range<1>(16)),
                [=] (nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    simd<uint32_t, 32> offs(0u, 3u);
                    simd<uint16_t, 32> v = gather<uint16_t>((const uint16_t *) buf, offs);
                    block_store(gout, convert<float>(convert<uint32_t>(v)));
                });
        }).wait();
        float hv[32];
        q.memcpy(hv, gout, 32 * sizeof(float)).wait();
        int bad = 0;
        for (int j = 0; j < 32; ++j) {
            uint32_t want = (uint32_t) buf[3*j] | ((uint32_t) buf[3*j+1] << 8);
            if ((uint32_t) hv[j] != want) ++bad;
        }
        printf("s4_gather_u16_x32: bad=%d\n", bad);
    }

    free(buf, q); free(gout, q);
    return 0;
}
