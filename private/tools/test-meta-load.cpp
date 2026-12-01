// Unit test for the meta tensor-split weight load paths:
//   - meta async set/get vs sync set/get round-trips (chunked windows like llama-model-loader)
//   - meta event fan-out (record/synchronize), including sync of a never-recorded event
//   - SYCL batched 2D strided copies (set/get_tensor_2d_async via L0 region copy)
// Split states are forced via a custom callback keyed on tensor name, mimicking
// llama's qkv (segmented) and ffn-expert (axis-1, strided) layouts.
//
// Run foreground with the oneAPI env on PATH and ggml.dll reachable, e.g.:
//   call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
//   test-meta-load.exe  (place next to build-sycl\bin\ggml.dll or add bin to PATH)

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

static int g_n_pass = 0;
static int g_n_fail = 0;

static void fill_pattern(std::vector<uint8_t> & v, uint64_t seed) {
    uint64_t x = seed;
    for (uint8_t & b : v) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        b = (uint8_t) (x >> 33);
    }
}

// PARTIAL set/get divides by n_contributors per device and sums on read,
// so patterns must be exact under halving: real floats (no NaN/denormals),
// fp16/bf16 integers whose halves are representable, even integers
static void fill_pattern_floats(std::vector<uint8_t> & v, uint64_t seed, enum ggml_type type) {
    uint64_t x = seed;
    const size_t n = v.size() / ggml_type_size(type);
    for (size_t i = 0; i < n; i++) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        switch (type) {
            case GGML_TYPE_F32:  ((float *) v.data())[i]       = (float) (int32_t) (x >> 32) / 4096.0f; break;
            case GGML_TYPE_F16:  ((ggml_fp16_t *) v.data())[i] = GGML_FP32_TO_FP16((float) ((int32_t) (x >> 33) % 2048)); break;
            case GGML_TYPE_BF16: ((ggml_bf16_t *) v.data())[i] = GGML_FP32_TO_BF16((float) ((int32_t) (x >> 33) % 256)); break;
            case GGML_TYPE_I64:  ((int64_t *) v.data())[i]     = (int64_t) (x >> 16) & ~1ULL; break;
            case GGML_TYPE_I32:  ((int32_t *) v.data())[i]     = (int32_t) (x >> 32) & ~1; break;
            case GGML_TYPE_I16:  ((int16_t *) v.data())[i]     = (int16_t) ((x >> 32) & ~1); break;
            case GGML_TYPE_I8:   ((int8_t *) v.data())[i]      = (int8_t) ((x >> 32) & ~1); break;
            default: GGML_ASSERT(!"unsupported PARTIAL test type");
        }
    }
}

static void check(const char * name, const char * dir, const std::vector<uint8_t> & got,
                  const std::vector<uint8_t> & want) {
    size_t n_bad = 0;
    size_t first = 0, last = 0;
    for (size_t i = 0; i < want.size(); i++) {
        if (got[i] != want[i]) {
            if (n_bad < 5) {
                printf("  byte %zu (row %zu): got 0x%02x want 0x%02x\n", i, i / 576, got[i], want[i]);
            }
            n_bad++;
            last = i;
        }
    }
    if (n_bad == 0) {
        printf("PASS %-10s [%s] %zu bytes\n", name, dir, want.size());
        g_n_pass++;
        return;
    }
    first = 0;
    while (first < want.size() && got[first] == want[first]) {
        first++;
    }
    printf("FAIL %-10s [%s] %zu/%zu bytes mismatch, first=%zu last=%zu\n",
           name, dir, n_bad, want.size(), first, last);
    g_n_fail++;
}

// split states keyed on tensor name, 2 devices assumed (n_bufs = 2)
static ggml_backend_meta_split_state cb_split_state(const ggml_tensor * t, void * ud) {
    GGML_UNUSED(ud);
    ggml_backend_meta_split_state s = {};
    s.n_segments = 1;
    s.nr[0] = 1;
    const std::string n = t->name;

    if (n == "mir") {
        s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        return s;
    }
    if (n.rfind("part", 0) == 0) {
        s.axis = GGML_BACKEND_SPLIT_AXIS_PARTIAL;
        return s;
    }
    if (n == "pout") {
        // exact output.weight geometry: Q8_0 (248320, 2560), axis-1 1536/1024
        s.axis = GGML_BACKEND_SPLIT_AXIS_1;
        s.ne[0] = 1536; s.ne[1] = 1024;
        return s;
    }
    if (n.rfind("pdown", 0) == 0) {
        // exact blk.N.ffn_down_exps geometry: (512, 2560, 640), axis-0 256/256, half-row strided copies
        s.axis = GGML_BACKEND_SPLIT_AXIS_0;
        s.ne[0] = 256; s.ne[1] = 256;
        return s;
    }
    if (n == "pgate") {
        // exact blk.0.ffn_gate_exps geometry: TQP6 (512, 640, 2560), axis-1 384/256
        s.axis = GGML_BACKEND_SPLIT_AXIS_1;
        s.ne[0] = 384; s.ne[1] = 256;
        return s;
    }
    if (n.rfind("a0odd", 0) == 0) {
        // q8_0, ne0 = 512 elements -> 576 B rows, split 288/224 = 8/7 blocks
        s.axis = GGML_BACKEND_SPLIT_AXIS_0;
        s.ne[0] = 288;
        s.ne[1] = 224;
        return s;
    }
    if (n.rfind("seg", 0) == 0) {
        // q|kv fused layout along axis 1: q 60/40 once, kv 30/20 repeating twice -> ne1 = 200
        s.axis = GGML_BACKEND_SPLIT_AXIS_1;
        s.n_segments = 2;
        s.ne[0] = 60; s.ne[1] = 40; s.nr[0] = 1;
        s.ne[2] = 30; s.ne[3] = 20; s.nr[1] = 2;
        return s;
    }
    if (n.rfind("a1", 0) == 0) {
        s.axis = GGML_BACKEND_SPLIT_AXIS_1;
        s.ne[0] = t->ne[1] * 3 / 5;
        s.ne[1] = t->ne[1] - s.ne[0];
        return s;
    }
    // default: axis 0, 60/40
    s.axis = GGML_BACKEND_SPLIT_AXIS_0;
    s.ne[0] = t->ne[0] * 3 / 5;
    s.ne[1] = t->ne[0] - s.ne[0];
    return s;
}

// set when META_TEST_BACKEND_SYNC=1: full backend synchronize instead of event record/sync
static bool g_use_backend_sync = false;

// chunked async upload through rotating staging buffers, mirroring llama-model-loader:
// sync a (possibly never-recorded) event, refill, set_async, record
// stage_buft/n_bufs match the loader when called with the meta host buffer type and 4 buffers
static void upload_chunks(ggml_backend_t be, ggml_backend_dev_t dev, ggml_tensor * t,
                          const std::vector<uint8_t> & pattern, size_t chunk,
                          ggml_backend_buffer_type_t stage_buft, int n_bufs) {
    ggml_backend_buffer_t sb[4];
    ggml_backend_event_t ev[4];
    for (int i = 0; i < n_bufs; i++) {
        sb[i] = ggml_backend_buft_alloc_buffer(stage_buft, chunk);
        ev[i] = ggml_backend_event_new(dev);
        if (!sb[i] || !ev[i]) {
            printf("FAIL upload setup\n");
            g_n_fail++;
            return;
        }
    }

    size_t idx = 0;
    size_t off = 0;
    while (off < pattern.size()) {
        const size_t len = std::min(chunk, pattern.size() - off);
        if (g_use_backend_sync) {
            ggml_backend_synchronize(be);
        } else {
            ggml_backend_event_synchronize(ev[idx]);
        }
        char * base = (char *) ggml_backend_buffer_get_base(sb[idx]);
        memcpy(base, pattern.data() + off, len);
        ggml_backend_tensor_set_async(be, t, base, off, len);
        if (g_use_backend_sync) {
            ggml_backend_synchronize(be);
        } else {
            ggml_backend_event_record(ev[idx], be);
        }
        off += len;
        idx = (idx + 1) % n_bufs;
    }
    for (int i = 0; i < n_bufs; i++) {
        ggml_backend_event_synchronize(ev[i]);
        ggml_backend_event_free(ev[i]);
        ggml_backend_buffer_free(sb[i]);
    }
}

// chunked async download, sync after each record
static void download_chunks(ggml_backend_t be, ggml_backend_dev_t dev, const ggml_tensor * t,
                            uint8_t * dst, size_t off0, size_t size, size_t chunk) {
    ggml_backend_buffer_t sb = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), chunk);
    ggml_backend_event_t ev = ggml_backend_event_new(dev);
    char * base = (char *) ggml_backend_buffer_get_base(sb);

    size_t off = off0;
    size_t done = 0;
    while (done < size) {
        const size_t len = std::min(chunk, size - done);
        ggml_backend_tensor_get_async(be, t, base, off, len);
        if (g_use_backend_sync) {
            ggml_backend_synchronize(be);
        } else {
            ggml_backend_event_record(ev, be);
            ggml_backend_event_synchronize(ev);
        }
        memcpy(dst + done, base, len);
        off += len;
        done += len;
    }
    ggml_backend_event_free(ev);
    ggml_backend_buffer_free(sb);
}

struct Case {
    const char * name;
    ggml_type type;
    int64_t ne0, ne1, ne2;
    size_t chunk;
};

// run a set/get roundtrip rep times, report a single line (counting bad reps)
static void roundtrip(const char * name, const char * dir, int reps,
                      const std::vector<uint8_t> & pattern, std::vector<uint8_t> & back,
                      const std::function<void (void)> & set_fn, const std::function<void (void)> & get_fn) {
    int bad = 0;
    for (int rep = 0; rep < reps; rep++) {
        set_fn();
        std::fill(back.begin(), back.end(), 0);
        get_fn();
        if (!std::equal(pattern.begin(), pattern.end(), back.begin())) {
            bad++;
            printf("  rep %d mismatch\n", rep);
            for (size_t i = 0; i < pattern.size(); i++) {
                if (back[i] != pattern[i]) {
                    printf("  byte %zu: got 0x%02x want 0x%02x\n", i, back[i], pattern[i]);
                    break;
                }
            }
        }
    }
    if (bad == 0) {
        printf("PASS %-10s [%s x%d] %zu bytes\n", name, dir, reps, pattern.size());
        g_n_pass++;
    } else {
        printf("FAIL %-10s [%s x%d] %d/%d reps bad\n", name, dir, reps, bad, reps);
        g_n_fail++;
    }
}

static ggml_tensor * alloc_case(ggml_backend_buffer_type_t buft, const Case & c, ggml_context * ctx) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, c.type, c.ne0, c.ne1, c.ne2);
    ggml_set_name(t, c.name);
    return t;
}

static void run_case(ggml_backend_t meta_be, ggml_backend_dev_t meta_dev,
                     ggml_backend_buffer_type_t buft,
                     ggml_backend_buffer_type_t host_buft, const Case & c) {
    ggml_init_params params = { /*.mem_size =*/ 4 * ggml_tensor_overhead(),
                                /*.mem_ptr =*/ nullptr,
                                /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * t = alloc_case(buft, c, ctx);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr || t->data == nullptr) {
        printf("FAIL %-10s [alloc]\n", c.name);
        g_n_fail++;
        ggml_free(ctx);
        return;
    }

    const size_t n = ggml_nbytes(t);
    const bool is_part = std::string(c.name).rfind("part", 0) == 0;
    std::vector<uint8_t> pattern(n), back(n, 0);
    if (is_part) {
        fill_pattern_floats(pattern, 0x9e3779b97f4a7c15ULL + n, c.type);
    } else {
        fill_pattern(pattern, 0x9e3779b97f4a7c15ULL + n);
    }
    const int reps = getenv("META_TEST_REPS") ? atoi(getenv("META_TEST_REPS")) : 6;

    // async set (chunked, pageable staging) -> sync get
    roundtrip(c.name, "async set -> sync get", reps, pattern, back,
        [&] { ggml_backend_buffer_clear(buf, 0); upload_chunks(meta_be, meta_dev, t, pattern, c.chunk, ggml_backend_cpu_buffer_type(), 2); },
        [&] { ggml_backend_synchronize(meta_be); ggml_backend_tensor_get(t, back.data(), 0, n); });

    // async set (loader-style pinned staging, 4 rotating buffers) -> sync get
    if (host_buft) {
        roundtrip(c.name, "pinned set -> sync get", reps, pattern, back,
            [&] { ggml_backend_buffer_clear(buf, 0); upload_chunks(meta_be, meta_dev, t, pattern, c.chunk, host_buft, 4); },
            [&] { ggml_backend_synchronize(meta_be); ggml_backend_tensor_get(t, back.data(), 0, n); });
    }

    // sync set -> async get (chunked)
    roundtrip(c.name, "sync set -> async get", reps, pattern, back,
        [&] { ggml_backend_buffer_clear(buf, 0); ggml_backend_tensor_set(t, pattern.data(), 0, n); },
        [&] { download_chunks(meta_be, meta_dev, t, back.data(), 0, n, c.chunk); });

    // async set of a middle window only -> sync get, only window may change
    // PARTIAL set works on floats, so keep offset/size aligned and use a float-clean fill
    {
        const uint8_t fill = is_part ? 0x00 : 0xAA;
        ggml_backend_buffer_clear(buf, fill);
        const size_t align = is_part ? ggml_type_size(c.type) : 1;
        size_t wo = n / 3;
        size_t wl = std::min(n - wo, c.chunk * 2 + 12345);
        wo = (wo / align) * align;
        wl = (wl / align) * align;
        std::vector<uint8_t> win(wl);
        if (is_part) {
            fill_pattern_floats(win, 0xdeadbeef, c.type);
        } else {
            fill_pattern(win, 0xdeadbeef);
        }
        ggml_backend_tensor_set_async(meta_be, t, win.data(), wo, wl);
        ggml_backend_synchronize(meta_be);
        std::vector<uint8_t> got(n);
        ggml_backend_tensor_get(t, got.data(), 0, n);
        bool ok = true;
        for (size_t i = 0; i < n && ok; i++) {
            const uint8_t want = (i >= wo && i < wo + wl) ? win[i - wo] : fill;
            ok = got[i] == want;
        }
        if (ok) {
            printf("PASS %-10s [window set off=%zu len=%zu]\n", c.name, wo, wl);
            g_n_pass++;
        } else {
            printf("FAIL %-10s [window set off=%zu len=%zu]\n", c.name, wo, wl);
            g_n_fail++;
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// interleaved upload of 3 tensors through one rotating buffer set (event reuse across tensors)
static void run_interleaved(ggml_backend_t meta_be, ggml_backend_dev_t meta_dev,
                            ggml_backend_buffer_type_t buft) {
    ggml_init_params params = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    const char * names[3] = { "a0x", "segr", "a1x" };
    ggml_tensor * ts[3];
    ts[0] = alloc_case(buft, { names[0], GGML_TYPE_F32, 4000, 64, 1 }, ctx);
    ts[1] = alloc_case(buft, { names[1], GGML_TYPE_F32, 64, 200, 8 }, ctx);
    ts[2] = alloc_case(buft, { names[2], GGML_TYPE_F32, 1024, 205, 1 }, ctx);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        printf("FAIL %-10s [alloc]\n", "interleaved");
        g_n_fail++;
        ggml_free(ctx);
        return;
    }

    const size_t chunk = 99991;
    ggml_backend_buffer_t sb = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), chunk);
    ggml_backend_event_t ev = ggml_backend_event_new(meta_dev);
    char * base = (char *) ggml_backend_buffer_get_base(sb);

    std::vector<std::vector<uint8_t>> patterns(3);
    for (int k = 0; k < 3; k++) {
        patterns[k].resize(ggml_nbytes(ts[k]));
        fill_pattern(patterns[k], 0xabc0 + k);
        ggml_backend_buffer_clear(buf, 0);
    }

    for (int k = 0; k < 3; k++) {
        ggml_backend_tensor_set_async(meta_be, ts[k], patterns[k].data(), 0, 0); // no-op
    }
    // one big pass: issue every chunk of every tensor back-to-back on one event
    std::vector<size_t> offs(3, 0);
    size_t pending = 1;
    while (pending) {
        pending = 0;
        for (int k = 0; k < 3; k++) {
            const size_t n = patterns[k].size();
            if (offs[k] >= n) {
                continue;
            }
            const size_t len = std::min(chunk, n - offs[k]);
            ggml_backend_event_synchronize(ev);
            memcpy(base, patterns[k].data() + offs[k], len);
            ggml_backend_tensor_set_async(meta_be, ts[k], base, offs[k], len);
            ggml_backend_event_record(ev, meta_be);
            offs[k] += len;
            pending = 1;
        }
    }
    ggml_backend_event_synchronize(ev);
    ggml_backend_synchronize(meta_be);

    for (int k = 0; k < 3; k++) {
        std::vector<uint8_t> back(patterns[k].size());
        ggml_backend_tensor_get(ts[k], back.data(), 0, back.size());
        check(names[k], "interleaved async set", back, patterns[k]);
    }

    ggml_backend_event_free(ev);
    ggml_backend_buffer_free(sb);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// production-like upload: llama-model-loader keeps one rotating set of 4 pinned staging buffers and
// 4 events alive across tensors (buffer_idx is never reset), 1 MiB chunks, so chunks of consecutive
// tensors are in flight together on both device queues
static void run_rotation(ggml_backend_t meta_be, ggml_backend_dev_t meta_dev,
                         ggml_backend_buffer_type_t buft, ggml_backend_buffer_type_t stage_buft) {
    const int n_blocks = getenv("META_TEST_ROT_BLOCKS") ? atoi(getenv("META_TEST_ROT_BLOCKS")) : 2;

    std::vector<std::string> names;
    names.reserve(2 + n_blocks);
    names.push_back("pout");   // Q8_0 (248320, 2560), axis-1, contiguous rows per device
    names.push_back("pgate");  // TQP6 (512, 640, 2560), axis-1
    for (int i = 0; i < n_blocks; i++) {
        names.push_back("pdown" + std::to_string(i)); // TQP7 (512, 2560, 640), axis-0, 116 B rows / 232 B pitch
    }

    ggml_init_params params = { (names.size() + 1) * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    std::vector<ggml_tensor *> ts;
    for (size_t k = 0; k < names.size(); k++) {
        ggml_tensor * t = k == 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 248320, 2560)
                    : k == 1 ? ggml_new_tensor_3d(ctx, GGML_TYPE_TQP6, 512, 640, 2560)
                             : ggml_new_tensor_3d(ctx, GGML_TYPE_TQP7, 512, 2560, 640);
        ggml_set_name(t, names[k].c_str());
        ts.push_back(t);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        printf("FAIL %-10s [alloc]\n", "rotation");
        g_n_fail++;
        ggml_free(ctx);
        return;
    }
    ggml_backend_buffer_clear(buf, 0);

    const size_t chunk = 1048576;
    const int    n_bufs = 4;
    ggml_backend_buffer_t sb[4];
    ggml_backend_event_t  ev[4];
    for (int i = 0; i < n_bufs; i++) {
        sb[i] = ggml_backend_buft_alloc_buffer(stage_buft, chunk);
        ev[i] = ggml_backend_event_new(meta_dev);
        if (!sb[i] || !ev[i]) {
            printf("FAIL %-10s [staging]\n", "rotation");
            g_n_fail++;
            return;
        }
    }

    size_t idx = 0;
    size_t total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t k = 0; k < ts.size(); k++) {
        const size_t n = ggml_nbytes(ts[k]);
        std::vector<uint8_t> pattern(n);
        fill_pattern(pattern, 0x51a7 + k * 0x1111);
        total += n;

        size_t off = 0;
        while (off < n) {
            const size_t len = std::min(chunk, n - off);
            if (g_use_backend_sync) {
                ggml_backend_synchronize(meta_be);
            } else {
                ggml_backend_event_synchronize(ev[idx]);
            }
            char * base = (char *) ggml_backend_buffer_get_base(sb[idx]);
            memcpy(base, pattern.data() + off, len);
            ggml_backend_tensor_set_async(meta_be, ts[k], base, off, len);
            if (g_use_backend_sync) {
                ggml_backend_synchronize(meta_be);
            } else {
                ggml_backend_event_record(ev[idx], meta_be);
            }
            off += len;
            idx = (idx + 1) % n_bufs;
        }
        for (int i = 0; i < n_bufs; i++) {
            ggml_backend_event_synchronize(ev[i]);
        }
        std::vector<uint8_t> back(n);
        ggml_backend_tensor_get(ts[k], back.data(), 0, n);
        check(names[k].c_str(), "rotation async set", back, pattern);
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("  rotation: %zu MiB uploaded in %.1f s (%.0f MiB/s)\n", total >> 20, sec, total / 1048576.0 / sec);

    for (int i = 0; i < n_bufs; i++) {
        ggml_backend_event_free(ev[i]);
        ggml_backend_buffer_free(sb[i]);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// direct 2D strided copy test on a plain device buffer (exercises the backend iface slot)
static void run_2d_case(ggml_backend_t dev_be, ggml_backend_buffer_type_t buft, const char * name,
                        size_t size, size_t stride_tensor, size_t stride_data, size_t n_copies,
                        size_t offset, size_t tensor_bytes) {
    ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) (tensor_bytes / 4));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        printf("FAIL %-10s [alloc]\n", name);
        g_n_fail++;
        ggml_free(ctx);
        return;
    }

    std::vector<uint8_t> src(stride_data * n_copies);
    fill_pattern(src, 0x5eed + size);

    // set_2d into a cleared tensor, verify copied rows and untouched fill
    ggml_backend_buffer_clear(buf, 0xEE);
    ggml_backend_tensor_set_2d_async(dev_be, t, src.data(), offset, size, n_copies, stride_tensor, stride_data);
    ggml_backend_synchronize(dev_be);
    std::vector<uint8_t> whole(tensor_bytes);
    ggml_backend_tensor_get(t, whole.data(), 0, tensor_bytes);
    bool ok = true;
    for (size_t i = 0; i < tensor_bytes && ok; i++) {
        uint8_t want = 0xEE;
        for (size_t r = 0; r < n_copies; r++) {
            const size_t lo = offset + r * stride_tensor;
            if (i >= lo && i < lo + size) {
                want = src[r * stride_data + (i - lo)];
                break;
            }
        }
        ok = whole[i] == want;
    }
    if (ok) {
        printf("PASS %-10s [set2d size=%zu st=%zu sd=%zu n=%zu off=%zu]\n",
               name, size, stride_tensor, stride_data, n_copies, offset);
        g_n_pass++;
    } else {
        printf("FAIL %-10s [set2d size=%zu st=%zu sd=%zu n=%zu off=%zu]\n",
               name, size, stride_tensor, stride_data, n_copies, offset);
        g_n_fail++;
    }

    // reverse: sync-set whole tensor with a pattern, then get_2d_async out and verify
    {
        std::vector<uint8_t> full(tensor_bytes);
        fill_pattern(full, 0xc0ffee);
        ggml_backend_tensor_set(t, full.data(), 0, tensor_bytes);
        std::vector<uint8_t> out(stride_data * n_copies, 0x11);
        ggml_backend_tensor_get_2d_async(dev_be, t, out.data(), offset, size, n_copies, stride_tensor, stride_data);
        ggml_backend_synchronize(dev_be);
        bool ok2 = true;
        for (size_t r = 0; r < n_copies && ok2; r++) {
            for (size_t b = 0; b < size && ok2; b++) {
                ok2 = out[r * stride_data + b] == full[offset + r * stride_tensor + b];
            }
        }
        if (ok2) {
            printf("PASS %-10s [get2d size=%zu st=%zu sd=%zu n=%zu off=%zu]\n",
                   name, size, stride_tensor, stride_data, n_copies, offset);
            g_n_pass++;
        } else {
            printf("FAIL %-10s [get2d size=%zu st=%zu sd=%zu n=%zu off=%zu]\n",
                   name, size, stride_tensor, stride_data, n_copies, offset);
            g_n_fail++;
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    g_use_backend_sync = getenv("META_TEST_BACKEND_SYNC") != nullptr;
    if (g_use_backend_sync) {
        printf("mode: backend synchronize instead of events\n");
    }

    std::vector<ggml_backend_dev_t> gpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            printf("device %zu: %s\n", i, ggml_backend_dev_name(d));
            gpus.push_back(d);
        }
    }
    if (gpus.size() < 2) {
        printf("need at least 2 GPU devices for meta split, found %zu\n", gpus.size());
        return 2;
    }

    // ---- direct 2D copies on the first simple device
    {
        ggml_backend_dev_t dev = gpus[0];
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        if (be == nullptr) {
            printf("FAIL: cannot init backend for %s\n", ggml_backend_dev_name(dev));
            return 2;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

        run_2d_case(be, buft, "2dodd",   515, 4096, 515,  1000, 64,     4u << 20);
        run_2d_case(be, buft, "2dunal",  517, 4096, 517,  800,  3,      4u << 20);
        run_2d_case(be, buft, "2dpack",  4096, 4096, 4096, 100, 0,      2u << 20);
        run_2d_case(be, buft, "2dsstrd", 4096, 8192, 4096, 100, 1024,   2u << 20);
        run_2d_case(be, buft, "2dtiny",  64,   128,  64,   16384, 0,    2u << 20);

        ggml_backend_free(be);
    }

    // ---- meta device with forced split states
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(gpus.data(), gpus.size(), cb_split_state, nullptr);
    if (meta_dev == nullptr) {
        printf("FAIL: cannot create meta device\n");
        return 2;
    }
    ggml_backend_t meta_be = ggml_backend_dev_init(meta_dev, nullptr);
    if (meta_be == nullptr) {
        printf("FAIL: cannot init meta backend\n");
        return 2;
    }
    ggml_backend_buffer_type_t meta_buft = ggml_backend_dev_buffer_type(meta_dev);
    ggml_backend_buffer_type_t meta_host_buft = ggml_backend_dev_host_buffer_type(meta_dev);
    printf("meta host buft: %s\n", meta_host_buft ? ggml_backend_buft_name(meta_host_buft) : "none");

    const Case cases[] = {
        { "a0f32",  GGML_TYPE_F32, 4000, 1000, 1, 1048576 },
        { "a0odd",  GGML_TYPE_Q8_0, 512, 8192, 1, 1000003 },
        { "a1x",    GGML_TYPE_F32, 1024, 512,  4, 1000003 },
        { "seg",    GGML_TYPE_F32, 64,   200,  64, 1000003 },
        { "mir",    GGML_TYPE_F32, 1024, 512,  1, 99991   },
        { "part",   GGML_TYPE_F32, 1024, 512,  1, 99984   },
        { "part16",  GGML_TYPE_F16,  1024, 512, 1, 99984   },
        { "partbf",  GGML_TYPE_BF16, 1024, 512, 1, 99984   },
        { "parti32", GGML_TYPE_I32,  1024, 512, 1, 99984   },
        { "parti64", GGML_TYPE_I64,  1024, 512, 1, 99984   },
        { "parti16", GGML_TYPE_I16,  1024, 512, 1, 99984   },
        { "parti8",  GGML_TYPE_I8,   1024, 512, 1, 99984   },
        // exact production shapes from the Gyro L GGUF (see llama_meta_device_get_split_state)
        { "pout",   GGML_TYPE_Q8_0, 248320, 2560, 1,   1048576 },
        { "pdown",  GGML_TYPE_TQP6, 512, 2560, 640,   1048576 },
        { "pgate",  GGML_TYPE_TQP6, 512, 640,  2560,  1048576 },
    };
    for (const Case & c : cases) {
        run_case(meta_be, meta_dev, meta_buft, meta_host_buft, c);
    }

    run_interleaved(meta_be, meta_dev, meta_buft);

    if (!getenv("META_TEST_ROT") || atoi(getenv("META_TEST_ROT")) != 0) {
        run_rotation(meta_be, meta_dev, meta_buft, meta_host_buft);
    }

    ggml_backend_free(meta_be);

    printf("\n%d passed, %d failed\n", g_n_pass, g_n_fail);
    return g_n_fail == 0 ? 0 : 1;
}
