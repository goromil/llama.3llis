// dnnl matmul dtype probe on the level_zero GPU (Arc Pro B70).
// answers: does bf16 x bf16 -> f32 compute correctly (D7 scratch decision),
// and does s8 x s8 -> s32/f32 exist at all (C3 int8 decision).
// one process, host-side dnnl calls only, no device kernels to fault.
#include <sycl/sycl.hpp>
#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#include <cstdio>
#include <cstring>
#include <vector>
#include <cmath>

using namespace dnnl;

static size_t dt_size(memory::data_type dt) {
    switch (dt) {
        case memory::data_type::f32:  return 4;
        case memory::data_type::f16:  return 2;
        case memory::data_type::bf16: return 2;
        case memory::data_type::s8:   return 1;
        case memory::data_type::s32:  return 4;
        default: return 0;
    }
}

static const char* dt_name(memory::data_type dt) {
    switch (dt) {
        case memory::data_type::f32:  return "f32";
        case memory::data_type::f16:  return "f16";
        case memory::data_type::bf16: return "bf16";
        case memory::data_type::s8:   return "s8";
        case memory::data_type::s32:  return "s32";
        default: return "?";
    }
}

// fill with small integers so every dtype stores them exactly
static void fill(std::vector<uint8_t>& buf, size_t count, memory::data_type dt, int seed) {
    buf.resize(count * dt_size(dt));
    for (size_t i = 0; i < count; i++) {
        int v = int((i + seed) % 9) - 4; // [-4, 4]
        switch (dt) {
            case memory::data_type::f32: {
                float f = float(v);
                memcpy(buf.data() + i * 4, &f, 4);
                break;
            }
            case memory::data_type::f16: {
                sycl::half h = sycl::half(float(v));
                memcpy(buf.data() + i * 2, &h, 2);
                break;
            }
            case memory::data_type::bf16: {
                sycl::ext::oneapi::bfloat16 b{float(v)};
                memcpy(buf.data() + i * 2, &b, 2);
                break;
            }
            case memory::data_type::s8: {
                int8_t s = int8_t(v);
                memcpy(buf.data() + i, &s, 1);
                break;
            }
            default: break;
        }
    }
}

static double decode(const uint8_t* p, memory::data_type dt) {
    switch (dt) {
        case memory::data_type::f32:  { float f;  memcpy(&f, p, 4); return f; }
        case memory::data_type::f16:  { sycl::half h; memcpy(&h, p, 2); return double(h); }
        case memory::data_type::bf16: { sycl::ext::oneapi::bfloat16 b; memcpy(&b, p, 2); return double(b); }
        case memory::data_type::s8:   { int8_t s; memcpy(&s, p, 1); return s; }
        case memory::data_type::s32:  { int32_t s; memcpy(&s, p, 4); return s; }
        default: return 0;
    }
}

static double host_val(const std::vector<uint8_t>& buf, size_t i, memory::data_type dt) {
    return decode(buf.data() + i * dt_size(dt), dt);
}

static bool run_combo(sycl::queue& q, engine& eng,
                      memory::data_type at, memory::data_type bt, memory::data_type ct,
                      bool scales, int m, int n, int k, bool f16math = false, bool d3 = false) {
    char label[96];
    snprintf(label, sizeof(label), "%s x %s -> %s%s%s%s", dt_name(at), dt_name(bt), dt_name(ct),
             scales ? " +scales" : "", f16math ? " fmath16" : "", d3 ? " 3d" : "");

    memory::desc a_md = d3 ? memory::desc({ 1, m, k }, at, memory::dims { (dnnl_dim_t)(k * m), k, 1 })
                           : memory::desc({ m, k }, at, memory::format_tag::ab);
    memory::desc b_md = d3 ? memory::desc({ 1, k, n }, bt, memory::dims { (dnnl_dim_t)(k * n), 1, k })
                           : memory::desc({ k, n }, bt, memory::format_tag::ab);
    memory::desc c_md = d3 ? memory::desc({ 1, m, n }, ct, memory::dims { (dnnl_dim_t)(m * n), 1, m })
                           : memory::desc({ m, n }, ct, memory::format_tag::ab);

    primitive_attr attr;
    attr.set_scratchpad_mode(scratchpad_mode::user);
    if (f16math) attr.set_fpmath_mode(fpmath_mode::f16);
    if (scales) {
        // per-row scales on src, per-col scales on weights; dims shift by 1 in the 3d form
        attr.set_scales_mask(DNNL_ARG_SRC, d3 ? (1 << 1) : (1 << 0));
        attr.set_scales_mask(DNNL_ARG_WEIGHTS, d3 ? (1 << 2) : (1 << 1));
    }

    matmul::primitive_desc pd;
    try {
        pd = matmul::primitive_desc(eng, a_md, b_md, c_md, attr);
    } catch (const dnnl::error& e) {
        printf("%-24s CREATE: REJECTED (%s)\n", label, e.what());
        return false;
    }

    std::vector<uint8_t> ha, hb;
    fill(ha, size_t(m) * k, at, 1);
    fill(hb, size_t(k) * n, bt, 3);
    std::vector<float> sa(m), sb(n);
    for (int i = 0; i < m; i++) sa[i] = 1.0f + 0.125f * float(i % 5);
    for (int j = 0; j < n; j++) sb[j] = 0.5f + 0.0625f * float(j % 7);

    void* da = sycl::malloc_device(ha.size(), q);
    void* db = sycl::malloc_device(hb.size(), q);
    void* dc = sycl::malloc_device(size_t(m) * n * dt_size(ct), q);
    void* dsa = scales ? sycl::malloc_device(m * 4, q) : nullptr;
    void* dsb = scales ? sycl::malloc_device(n * 4, q) : nullptr;
    q.memcpy(da, ha.data(), ha.size());
    q.memcpy(db, hb.data(), hb.size());
    if (scales) {
        q.memcpy(dsa, sa.data(), m * 4);
        q.memcpy(dsb, sb.data(), n * 4);
    }
    q.wait();

    // replicate gemm.hpp: raw descs for src/weights (keeps the given strides),
    // pd.dst_desc() for c
    memory a_mem(a_md, eng, da);
    memory b_mem(b_md, eng, db);
    memory c_mem(pd.dst_desc(), eng, dc);
    std::unordered_map<int, memory> args = {
        { DNNL_ARG_SRC, a_mem }, { DNNL_ARG_WEIGHTS, b_mem }, { DNNL_ARG_DST, c_mem },
    };
    if (scales) {
        memory sa_mem(d3 ? memory::desc({ 1, m, 1 }, memory::data_type::f32, { 0, 1, 0 })
                         : memory::desc({ m }, memory::data_type::f32, { 1 }),
                      eng, dsa);
        memory sb_mem(d3 ? memory::desc({ 1, 1, n }, memory::data_type::f32, { 0, 0, 1 })
                         : memory::desc({ n }, memory::data_type::f32, { 1 }),
                      eng, dsb);
        args.insert({ DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, sa_mem });
        args.insert({ DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, sb_mem });
    }
    const auto smd = pd.scratchpad_desc();
    void* dsc = smd.get_size() > 0 ? sycl::malloc_device(smd.get_size(), q) : nullptr;
    args.insert({ DNNL_ARG_SCRATCHPAD, memory(smd, eng, dsc) });

    std::vector<uint8_t> hc(size_t(m) * n * dt_size(ct));
    bool ran = false;
    try {
        matmul prim(pd);
        stream strm = sycl_interop::make_stream(eng, q);
        prim.execute(strm, args);
        q.wait();
        q.memcpy(hc.data(), dc, hc.size()).wait();
        ran = true;
    } catch (const dnnl::error& e) {
        printf("%-24s EXEC: FAIL (%s)\n", label, e.what());
    }

    if (ran) {
        double worst = 0;
        int worst_ij = -1;
        double got_v = 0, ref_v = 0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double ref = 0;
                for (int kk = 0; kk < k; kk++) {
                    // 3d layout matches row_gemm: b is [n][k] with ld k
                    size_t bi = d3 ? (size_t(j) * k + kk) : (size_t(kk) * n + j);
                    ref += host_val(ha, size_t(i) * k + kk, at) * host_val(hb, bi, bt);
                }
                if (scales) ref *= double(sa[i]) * double(sb[j]);
                // c matches gemm(): 3d dst is col-major [m,n] ld m; 2d probe uses ab tag
                size_t ci = d3 ? (size_t(j) * m + i) : (size_t(i) * n + j);
                double got = decode(hc.data() + ci * dt_size(ct), ct);
                double err = std::abs(got - ref) / std::max(1.0, std::abs(ref));
                if (err > worst) { worst = err; worst_ij = i * n + j; got_v = got; ref_v = ref; }
            }
        }
        printf("%-24s %s max_rel_err=%.3g", label, worst < 0.02 ? "OK" : "WRONG", worst);
        if (worst >= 0.02) printf("  (ij=%d got=%.4f ref=%.4f)", worst_ij, got_v, ref_v);
        printf("\n");
    }

    sycl::free(da, q);
    sycl::free(db, q);
    sycl::free(dc, q);
    if (dsa) sycl::free(dsa, q);
    if (dsb) sycl::free(dsb, q);
    if (dsc) sycl::free(dsc, q);
    q.wait();
    return true;
}

int main() {
    sycl::device dev = sycl::device(sycl::gpu_selector_v);
    sycl::queue q(dev, sycl::property::queue::enable_profiling{});
    printf("device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    engine eng = sycl_interop::make_engine(dev, q.get_context());

    const int m = 16, n = 32, k = 128;
    run_combo(q, eng, memory::data_type::f16,  memory::data_type::f16,  memory::data_type::f32, false, m, n, k);
    run_combo(q, eng, memory::data_type::f16,  memory::data_type::f16,  memory::data_type::f32, false, m, n, k, false, true);
    run_combo(q, eng, memory::data_type::f16,  memory::data_type::f16,  memory::data_type::f32, false, m, n, k, true, true);
    run_combo(q, eng, memory::data_type::bf16, memory::data_type::bf16, memory::data_type::f32, false, m, n, k);
    run_combo(q, eng, memory::data_type::bf16, memory::data_type::bf16, memory::data_type::f32, false, m, n, k, false, true);
    run_combo(q, eng, memory::data_type::bf16, memory::data_type::bf16, memory::data_type::f32, false, m, n, k, true, false);
    run_combo(q, eng, memory::data_type::bf16, memory::data_type::bf16, memory::data_type::f32, false, m, n, k, true, true);
    run_combo(q, eng, memory::data_type::s8,   memory::data_type::s8,   memory::data_type::s32, false, m, n, k);
    run_combo(q, eng, memory::data_type::s8,   memory::data_type::s8,   memory::data_type::f32, false, m, n, k);
    run_combo(q, eng, memory::data_type::s8,   memory::data_type::s8,   memory::data_type::bf16, false, m, n, k);
    run_combo(q, eng, memory::data_type::s8,   memory::data_type::s8,   memory::data_type::f32, true,  m, n, k);
    run_combo(q, eng, memory::data_type::s8,   memory::data_type::s8,   memory::data_type::s32, true,  m, n, k);
    run_combo(q, eng, memory::data_type::s8,   memory::data_type::s8,   memory::data_type::f32, false, m, n, k, false, true);
    run_combo(q, eng, memory::data_type::s8,   memory::data_type::s8,   memory::data_type::f32, true,  m, n, k, false, true);
    run_combo(q, eng, memory::data_type::s8,   memory::data_type::s8,   memory::data_type::f32, true,  m, n, k, true,  true);
    // odd m (real ggml row counts hit this); f16 control vs bf16 suspect
    run_combo(q, eng, memory::data_type::f16,  memory::data_type::f16,  memory::data_type::f32, false, 17, 32, 128, false, true);
    run_combo(q, eng, memory::data_type::bf16, memory::data_type::bf16, memory::data_type::f32, false, 17, 32, 128, false, true);
    run_combo(q, eng, memory::data_type::bf16, memory::data_type::bf16, memory::data_type::f32, false, 129, 16, 640, false, true);
    run_combo(q, eng, memory::data_type::f16,  memory::data_type::f16,  memory::data_type::f32, false, 129, 16, 640, false, true);
    return 0;
}
