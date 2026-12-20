// gather offset semantics probe: does esimd gather offset count BYTES or
// ELEMENTS, for global and SLM bases, u32/u16, N-explicit and N-deduced.
// ground truth after the oneAPI 2026.2 migration (2026-12-07).
// buf[i] and slm[i] = i*1000+7. structured like tqp-dp2-probe (nd_range<3>,
// WG of 4 symmetric ESIMD threads, no early return): the 1-lane variant with
// early return fastfails the host on this driver, so never do that.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

using namespace sycl;
using namespace sycl::ext::intel::esimd;

#define GSEM_WG 4

static void probe(queue & q, uint32_t * buf, float * out, int mode) {
    q.submit([&](handler & h) {
        local_accessor<uint16_t, 1> slm(range<1>(2 * GSEM_WG * 256), h);
        h.parallel_for(nd_range<3>(range<3>(1, 1, GSEM_WG), range<3>(1, 1, GSEM_WG)),
            [=](nd_item<3> it) [[intel::sycl_explicit_simd]] {
                const int tid = it.get_local_id(2);
                uint32_t * sp = (uint32_t *) (void *) (slm.get_pointer() + tid*512);
                const simd<uint32_t, 16> ramp(7u, 1000u);
                if (mode == 8) {  // env control: no gather, plain SLM roundtrip
                    block_store(sp, ramp);
                    block_store(out + tid*16, convert<float>(block_load<uint32_t, 16>(sp)));
                    return;
                }
                block_store(sp, ramp);  // SLM fill for every gather mode
                const simd<uint32_t, 16> o(0u,
                    (uint32_t) (mode == 0 || mode == 2 || mode == 3 || mode == 4 ? 1 : 4));
                if (mode == 0 || mode == 1) {  // global u32, stride 1 / 4
                    block_store(out + tid*16, convert<float>(gather<uint32_t, 16>(buf, o)));
                } else if (mode == 2 || mode == 3) {  // global u16, stride 1 / 4
                    auto g = gather<uint16_t, 16>((const uint16_t *) buf, o);
                    block_store(out + tid*16, convert<float>(convert<uint32_t>(g)));
                } else if (mode == 4 || mode == 5) {  // SLM typed ptr, stride 1 / 4
                    block_store(out + tid*16, convert<float>(gather<uint32_t, 16>(sp, o)));
                } else if (mode == 6) {  // global u32, N-deduced, stride 4
                    block_store(out + tid*16, convert<float>(gather(buf, o)));
                } else {  // mode 7: SLM store + block_load control
                    block_store(out + tid*16, convert<float>(block_load<uint32_t, 16>(sp)));
                }
            });
    }).wait();
}

int main(int argc, char ** argv) {
    const int mode = argc > 1 ? atoi(argv[1]) : 0;
    queue q;
    printf("gsem4 mode=%d device: %s\n", mode,
           q.get_device().get_info<sycl::info::device::name>().c_str()); fflush(stdout);

    uint32_t * buf = malloc_device<uint32_t>(256, q);
    float * out    = malloc_device<float>(16*GSEM_WG, q);
    uint32_t hbuf[256];
    for (int i = 0; i < 256; ++i) hbuf[i] = (uint32_t) (i*1000 + 7);
    q.memcpy(buf, hbuf, sizeof(hbuf)).wait();
    q.memset(out, 0, 16*GSEM_WG*sizeof(float)).wait();

    probe(q, buf, out, mode);
    printf("  kernel done\n"); fflush(stdout);

    float hv[16*GSEM_WG];
    q.memcpy(hv, out, sizeof(hv)).wait();
    printf("  v[0..3]=%.0f %.0f %.0f %.0f v[15]=%.0f\n",
           hv[0], hv[1], hv[2], hv[3], hv[15]);

    int bad = 0;

    // unified byte/element evaluator. buf and slm both hold dword ramp
    // hbuf[i]=i*1000+7 (slm only the first 16 dwords, the fill window). A gather
    // at simd offset o[l]=l*stride reads esz bytes little-endian; BYTES model
    // uses byte position o[l], ELEMENTS model uses byte position o[l]*esz.
    auto le = [&](const uint8_t * hb, size_t p, int esz) -> uint32_t {
        uint32_t v = 0;
        for (int b = 0; b < esz; ++b) v |= (uint32_t) hb[p + b] << (8*b);
        return v;
    };
    const uint8_t * gbytes = (const uint8_t *) hbuf;
    auto verdict = [&](const char * tag, const uint8_t * hb, size_t valid, int esz, int stride) {
        int bytes_bad = 0, elem_bad = 0;
        for (int l = 0; l < 16; ++l) {
            const size_t o = (size_t) l*stride;
            if (o < valid)                     if (hv[l] != (float) le(hb, o, esz))         ++bytes_bad;
            if (o*esz + esz <= valid)          if (hv[l] != (float) le(hb, o*esz, esz))     ++elem_bad;
        }
        printf("  -> %s BYTES match: %s, ELEMENTS match: %s\n",
               tag, bytes_bad ? "no" : "yes", elem_bad ? "no" : "yes");
        return bytes_bad ? (elem_bad ? 2 : 0) : (elem_bad ? 0 : 3);
    };

    switch (mode) {
    case 0: verdict("global-u32-stride1", gbytes, sizeof(hbuf), 4, 1); break;  // BYTES read misaligned dwords
    case 1: verdict("global-u32-stride4", gbytes, sizeof(hbuf), 4, 4); break;  // BYTES->hbuf[l], ELEMENTS->hbuf[4l]
    case 2: verdict("global-u16-stride1", gbytes, sizeof(hbuf), 2, 1); break;
    case 3: verdict("global-u16-stride4", gbytes, sizeof(hbuf), 2, 4); break;
    case 6: verdict("global-u32-deduced-stride4", gbytes, sizeof(hbuf), 4, 4); break;
    case 4: verdict("slm-u32-stride1", gbytes, 64, 4, 1); break;   // slm fill window = 16 dwords
    case 5: verdict("slm-u32-stride4", gbytes, 64, 4, 4); break;
    case 8:  // env control: plain SLM store+load ramp per thread
        for (int l = 0; l < 16; ++l) if (hv[l] != (float) (l*1000 + 7)) { ++bad; printf("  lane %d got %.0f\n", l, hv[l]); }
        printf("  -> env control: %s\n", bad ? "BROKEN" : "ok");
        break;
    default: // mode 7: SLM store + block_load control, plain ramp
        for (int l = 0; l < 16; ++l) if (hv[l] != (float) (l*1000 + 7)) { ++bad; printf("  lane %d got %.0f\n", l, hv[l]); }
        printf("  -> SLM block_load control: %s\n", bad ? "BROKEN" : "ok");
        break;
    }
    printf("gsem4 mode=%d: bad=%d\n", mode, bad);
    sycl::free(buf, q); sycl::free(out, q);
    return bad ? 1 : 0;
}
