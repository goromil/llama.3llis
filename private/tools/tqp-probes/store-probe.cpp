// device probe: minimal ESIMD launch/store sanity. mode 1..4, one per process.
// 1 = scalar global store by tid==0; 2 = simd store full width; 3 = simd store
// width 4 (= exec size); 4 = scalar stores all threads
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

using namespace sycl;
using namespace sycl::ext::intel::esimd;

int main(int argc, char ** argv) {
    int mode = argc > 1 ? atoi(argv[1]) : 1;
    printf("store probe mode=%d\n", mode); fflush(stdout);

    queue q(default_selector_v);
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str()); fflush(stdout);

    uint16_t * odev = malloc_device<uint16_t>(64, q);
    q.memset(odev, 0xff, 64*sizeof(uint16_t)).wait();

    q.submit([&](handler & h) {
        h.parallel_for(nd_range<1>(range<1>(4), range<1>(4)),
            [=](nd_item<1> it) [[intel::sycl_explicit_simd]] {
                int tid = (int) it.get_local_id(0);
                if (mode == 1) {
                    if (tid == 0) odev[0] = 1234;
                } else if (mode == 2) {
                    if (tid == 0) block_store(odev, simd<uint16_t, 32>(7u));
                } else if (mode == 3) {
                    if (tid == 0) block_store(odev, simd<uint16_t, 4>(9u));
                } else {
                    odev[16 + tid] = (uint16_t) (4321 + tid);
                }
            });
    }).wait();
    printf("kernel done\n"); fflush(stdout);

    std::vector<uint16_t> hout(64);
    q.memcpy(hout.data(), odev, 64*sizeof(uint16_t)).wait();
    for (int i = 0; i < 24; ++i) printf("%d ", hout[i]);
    printf("\ndone\n"); fflush(stdout);
    return 0;
}
