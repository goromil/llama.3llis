// minimal probe: is a sycl::local_accessor shared between ESIMD threads of a workgroup?
// modes: 0 = write own slot via local_accessor, barrier, tid0 reads all -> out
//        1 = same but NO barrier
//        2 = raw global char* + __syncthreads-style: write via local_accessor, group barrier via nd_item barrier(sycl::scope::group)
#include <cstdio>
#include <cstdlib>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

using namespace sycl;

int main(int argc, char ** argv) {
    const int mode = argc > 1 ? atoi(argv[1]) : 0;
    queue q;
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str()); fflush(stdout);

    float * out = malloc_device<float>(16, q);
    q.fill(out, -1.0f, 16*sizeof(float)).wait();

    q.submit([&](handler & cgh) {
        local_accessor<float, 1> slm(range<1>(64), cgh);
        cgh.parallel_for(
            nd_range<1>(range<1>(4), range<1>(4)),
            [=](nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                const int tid = (int) it.get_local_id(0);
                float * cs = (float *) slm.get_pointer();
                cs[tid] = (float) (tid + 1);
                if (mode != 1) {
                    it.barrier(sycl::access::fence_space::local_space);
                    //it.barrier(sycl::scope::group{});
                }
                if (tid == 0) {
                    simd<float, 4> v;
                    for (int t = 0; t < 4; ++t) v[t] = cs[t];
                    block_store(out, v);
                }
            });
    });
    q.wait_and_throw();

    float h[4];
    q.memcpy(h, out, 4*sizeof(float)).wait();
    printf("mode=%d slm readback: %.1f %.1f %.1f %.1f (want 1 2 3 4)\n", mode, h[0], h[1], h[2], h[3]);
    return 0;
}
