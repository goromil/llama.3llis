// micro probe 17: do three separate local_accessors in one explicit_simd kernel
// get distinct SLM addresses? v0: 3 accessors; v1: 3 accessors, one submit each
// (unused); v2: single fused accessor split by offset.
// stores d12=d2-d1, d13=d3-d1, d23=d3-d2 (bytes) as floats via one ESIMD thread.
#include <cstdio>
#include <cstdint>
#include <vector>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

using namespace sycl;
using namespace sycl::ext::intel::esimd;

template <int variant>
void run(queue & q, float * y) {
    q.submit([&](handler & cgh) {
        if constexpr (variant == 0) {
            local_accessor<uint16_t, 1> a1(range<1>(8192), cgh);
            local_accessor<uint16_t, 1> a2(range<1>(8192), cgh);
            local_accessor<float, 1>    a3(range<1>(1024), cgh);
            cgh.parallel_for(nd_range<1>(range<1>(4), range<1>(4)),
                [=](nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    uintptr_t p1 = (uintptr_t) (void *) a1.get_pointer();
                    uintptr_t p2 = (uintptr_t) (void *) a2.get_pointer();
                    uintptr_t p3 = (uintptr_t) (void *) a3.get_pointer();
                    simd<float, 16> o = 0.0f;
                    o[0] = (float) (int64_t) (p2 - p1);
                    o[1] = (float) (int64_t) (p3 - p1);
                    o[2] = (float) (int64_t) (p3 - p2);
                    block_store(y, o);
                });
        } else {
            local_accessor<uint16_t, 1> a(range<1>(8192*2 + 2048), cgh);
            cgh.parallel_for(nd_range<1>(range<1>(4), range<1>(4)),
                [=](nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    uint16_t * p = a.get_pointer();
                    uintptr_t p1 = (uintptr_t) (void *) p;
                    uintptr_t p2 = (uintptr_t) (void *) (p + 8192);
                    uintptr_t p3 = (uintptr_t) (void *) (float *)(p + 16384);
                    simd<float, 16> o = 0.0f;
                    o[0] = (float) (int64_t) (p2 - p1);
                    o[1] = (float) (int64_t) (p3 - p1);
                    o[2] = (float) (int64_t) (p3 - p2);
                    block_store(y, o);
                });
        }
    });
}

int main() {
    queue q;
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str()); fflush(stdout);
    float * y = malloc_device<float>(16, q);
    for (int v = 0; v <= 2; ++v) {
        q.memset(y, 0, sizeof(float)*16).wait();
        switch (v) { case 0: run<0>(q, y); break; case 1: run<0>(q, y); break; case 2: run<2>(q, y); break; }
        q.wait_and_throw();
        std::vector<float> hy(16);
        q.memcpy(hy.data(), y, sizeof(float)*16).wait();
        printf("v%d: a2-a1=%.0f a3-a1=%.0f a3-a2=%.0f\n", v, hy[0], hy[1], hy[2]); fflush(stdout);
    }
    return 0;
}
