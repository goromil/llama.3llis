// ple-quantize : requantize the per_layer_token_embd PLE table GGUF (single tensor)
//
//   ple-quantize.exe <in.gguf> <out.gguf> [n_threads]
//
// The input file must contain exactly one tensor, per_layer_token_embd.weight,
// stored as Q8_0. Rows (ne0 elements, multiple of 32) are dequantized to f32
// and requantized to IQ4_NL, writing a new GGUF with the same metadata (the
// tensor type field in the header is patched in place).

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static void die(const std::string & msg) {
    fprintf(stderr, "ple-quantize: %s\n", msg.c_str());
    exit(1);
}

static const uint64_t CHUNK_ROWS = 1000000;

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <in.gguf> <out.gguf> [n_threads]\n", argv[0]);
        return 1;
    }
    const std::string in_path  = argv[1];
    const std::string out_path = argv[2];
    const int n_threads = argc > 3 ? std::atoi(argv[3]) : (int) std::max<uint32_t>(1, std::thread::hardware_concurrency());
    if (n_threads < 1) die("n_threads must be >= 1");

    // ---- read the input header ----
    struct gguf_init_params params = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    struct gguf_context * ctx = gguf_init_from_file(in_path.c_str(), params);
    if (!ctx) die("failed to read header of " + in_path);

    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    if (n_tensors != 1) {
        char b[64]; snprintf(b, sizeof(b), "expected 1 tensor, got %" PRId64, n_tensors);
        die(b);
    }
    const int64_t tid = gguf_find_tensor(ctx, "per_layer_token_embd.weight");
    if (tid < 0) die("no tensor per_layer_token_embd.weight");
    const char * tname   = gguf_get_tensor_name(ctx, tid);
    const int64_t * ne   = gguf_get_tensor_ne(ctx, tid);
    const enum ggml_type in_type = gguf_get_tensor_type(ctx, tid);
    const size_t data_off = gguf_get_data_offset(ctx);

    if (in_type != GGML_TYPE_Q8_0) die("input tensor is not Q8_0");
    const int64_t ne0 = ne[0];
    if (ne0 <= 0 || ne0 % 32 != 0) die("ne0 must be a positive multiple of 32");
    const int64_t ne1 = ne[1];
    if (ne1 <= 0) die("ne1 must be positive");
    int ndim = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (ne[i] != 1) ndim = i + 1;
    }
    if (ndim != 2) die("expected a 2D tensor (ne0, ne1)");

    const size_t in_row  = ggml_row_size(GGML_TYPE_Q8_0, ne0);
    const size_t out_row = ggml_row_size(GGML_TYPE_IQ4_NL, ne0);
    const uint64_t out_size = (uint64_t) data_off + (uint64_t) ne1 * out_row;
    printf("in:   %s  (%" PRId64 " x %" PRId64 ", Q8_0, %zu B/row)\n",
           in_path.c_str(), ne1, ne0, in_row);
    printf("out:  %s  (%zu B/row, IQ4_NL, %.1f GiB expected)\n",
           out_path.c_str(), out_row, (double) out_size / (1024.0 * 1024.0 * 1024.0));
    printf("rows: %" PRId64 "  threads: %d\n", ne1, n_threads);

    // ---- header: copy raw bytes, patch the tensor type field ----
    FILE * fin = std::fopen(in_path.c_str(), "rb");
    if (!fin) die("failed to open input file");
    std::vector<uint8_t> hdr(data_off);
    if (std::fread(hdr.data(), 1, data_off, fin) != data_off) die("short header read");

    // tensor record layout: name (u64 len + bytes), ndim (u32), dims (u64 x ndim), type (u32), offset (u64)
    const std::string tname_s(tname);
    const uint64_t nlen = tname_s.size();
    size_t name_pos = 0;
    bool found = false;
    for (size_t off = 24; off + 8 + nlen <= data_off; ++off) {
        uint64_t v;
        std::memcpy(&v, &hdr[off], 8);
        if (v == nlen && std::memcmp(&hdr[off + 8], tname_s.data(), nlen) == 0) {
            name_pos = off;
            found = true;
            break;
        }
    }
    if (!found) die("tensor name record not found in header");
    const size_t type_pos = name_pos + 8 + (size_t) nlen + 4 + 8 * (size_t) ndim;
    if (type_pos + 4 > data_off) die("tensor type field out of range");
    uint32_t t;
    std::memcpy(&t, &hdr[type_pos], 4);
    if (t != (uint32_t) in_type) die("header type field does not match the tensor type");
    const uint32_t out_type = (uint32_t) GGML_TYPE_IQ4_NL;
    std::memcpy(&hdr[type_pos], &out_type, 4);

    FILE * fout = std::fopen(out_path.c_str(), "wb");
    if (!fout) die("failed to open output file");
    if (std::fwrite(hdr.data(), 1, hdr.size(), fout) != hdr.size()) die("short header write");

    // ---- stream the rows ----
    const ggml_to_float_t to_f32 = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
    if (!to_f32) die("no Q8_0 dequantizer");
    ggml_quantize_init(GGML_TYPE_IQ4_NL);
    if (ggml_quantize_requires_imatrix(GGML_TYPE_IQ4_NL)) die("IQ4_NL requires an imatrix");

    std::vector<uint8_t> in_buf (CHUNK_ROWS * in_row);
    std::vector<uint8_t> out_buf(CHUNK_ROWS * out_row);

    uint64_t row = 0;
    uint64_t chunks = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (row < (uint64_t) ne1) {
        const uint64_t n = std::min<uint64_t>(CHUNK_ROWS, (uint64_t) ne1 - row);
        const size_t nread = n * in_row;
        if (std::fread(in_buf.data(), 1, nread, fin) != nread) die("short data read");

        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            const uint64_t r0 = n * (uint64_t) t / (uint64_t) n_threads;
            const uint64_t r1 = n * (uint64_t) (t + 1) / (uint64_t) n_threads;
            if (r0 == r1) continue;
            workers.emplace_back([&in_buf, &out_buf, to_f32, ne0, in_row, out_row, r0, r1]() {
                std::vector<float> f((size_t) ne0);
                for (uint64_t r = r0; r < r1; ++r) {
                    const uint8_t * src = &in_buf[r * in_row];
                    to_f32(src, f.data(), ne0);
                    ggml_quantize_chunk(GGML_TYPE_IQ4_NL, f.data(), &out_buf[r * out_row], 0, 1, ne0, nullptr);
                }
            });
        }
        for (auto & w : workers) w.join();

        const size_t nwrite = n * out_row;
        if (std::fwrite(out_buf.data(), 1, nwrite, fout) != nwrite) die("short data write");

        row += n;
        ++chunks;
        const double sec  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double frac = (double) row / (double) ne1;
        const double rate = sec > 0 ? (double) row / sec : 0.0;
        printf("\r%.1f%%  %" PRId64 "/%" PRId64 " rows  %.1f GiB/s in  ETA %d s     ",
               frac * 100.0, row, (uint64_t) ne1, rate * (double) in_row / (1024.0 * 1024.0 * 1024.0),
               rate > 0 ? (int) ((double) ((uint64_t) ne1 - row) / rate) : -1);
        std::fflush(stdout);
    }
    printf("\n");

    std::fclose(fin);
    if (std::fclose(fout) != 0) die("output file close failed");

    // ---- verify the written size ----
    fin = std::fopen(out_path.c_str(), "rb");
    if (!fin) die("failed to reopen output file");
#if defined(_MSC_VER)
    _fseeki64(fin, 0, SEEK_END);
    const long long sz = _ftelli64(fin);
#else
    fseeko(fin, 0, SEEK_END);
    const long long sz = (long long) ftello(fin);
#endif
    std::fclose(fin);
    if ((uint64_t) sz != out_size) {
        char b[128];
        snprintf(b, sizeof(b), "output size mismatch: got %lld, expected %llu", sz, (unsigned long long) out_size);
        die(b);
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("done in %.1f s (%.1f GiB/s), %llu bytes written\n",
           sec, (double) out_size / (1024.0 * 1024.0 * 1024.0) / sec, (unsigned long long) out_size);
    return 0;
}
