// TQP5 / TQP6 / TQP7 reference-vector test.
//   test-tqp [dir containing tqp5_ref.bin, tqp6_ref.bin and tqp7_ref.bin]
// Each file (from agention-infer examples/tq2t_vectors.rs) is: u32 n_blocks, then
// n_blocks x (2 + 8*K)-byte blocks, then n_blocks x 128 little-endian f32 expected values.
// Checks, per type:
//   1. the CPU reference decoder (type_traits->to_float), bit-exact,
//   2. a C++ transcription of the Vulkan state extraction (tqp.glsl: the byte view used by
//      dequant/get_rows, and the 64-bit window view used by the mat-vec and the matmul A-load,
//      which yields the 15 state bits the hash uses)
//      against the literal format definition, on the reference blocks plus random ones,
//   3. GET_ROWS on every available backend device (CPU, Vulkan, ...), bit-exact,
//   4. MUL_MAT / MUL_MAT_ID on every available backend device against the decoded
//      weights (tolerance: an 8-bit block scale on the activations),
//   5. CPU vec_dot against the decoded weights (tolerance: Q8_0 activations),
//   6. a placeholder-encoder round trip.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifndef TQP_REF_DIR
#define TQP_REF_DIR "."
#endif

static int compare(const char * what, const float * got, const float * want, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (memcmp(&got[i], &want[i], sizeof(float)) != 0) {
            if (bad < 5) {
                fprintf(stderr, "  %s: mismatch at %zu: got %.9g want %.9g\n", what, i, got[i], want[i]);
            }
            bad++;
        }
    }
    printf("%-44s %s (%zu/%zu bit-exact)\n", what, bad ? "FAIL" : "OK", n - bad, n);
    return bad ? 1 : 0;
}

// Literal format definition: 16 stream bits from (63 - t)*K, LSB-first, circular.
static uint32_t state_spec(const uint8_t * qs, uint32_t K, uint32_t t) {
    const uint32_t nbits = 64*K;
    const uint32_t off = (63 - t)*K;
    uint32_t s = 0;
    for (uint32_t b = 0; b < 16; ++b) {
        const uint32_t i = (off + b) % nbits;
        s |= (uint32_t) ((qs[i >> 3] >> (i & 7)) & 1) << b;
    }
    return s;
}

// ---- transcription of tqp.glsl (keep in sync) ----
struct tqp_glsl {
    uint32_t K;
    uint32_t qs_bytes() const { return 8*K; }
    uint32_t qs_words() const { return 4*K; }
    uint32_t off(uint32_t t) const { return (63u - t) * K; }
    uint32_t byte_wrap(uint32_t i) const { return i >= qs_bytes() ? i - qs_bytes() : i; }
    uint32_t word_wrap(uint32_t i) const { return i >= qs_words() ? i - qs_words() : i; }
    static uint32_t state_bytes(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t off) {
        const uint32_t w = b0 | (b1 << 8u) | (b2 << 16u);
        return (w >> (off & 7u)) & 0xFFFFu;
    }
    static void window64(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t r, uint32_t & lo, uint32_t & hi) {
        lo = (p0 >> r) | ((p1 << 1u) << (31u - r));
        hi = (p1 >> r) | ((p2 << 1u) << (31u - r));
    }
    static uint32_t bits15(uint32_t lo, uint32_t hi, uint32_t c) {
        if (c + 15u <= 32u) {
            return (lo >> c) & 0x7FFFu;
        } else if (c >= 32u) {
            return (hi >> (c - 32u)) & 0x7FFFu;
        }
        return ((lo >> c) | (hi << (32u - c))) & 0x7FFFu;
    }
    // dequant_funcs.glsl tqp_state / dequant_tqp.glsl
    uint32_t state_byte_view(const uint8_t * qs, uint32_t t) const {
        const uint32_t o = off(t);
        const uint32_t i0 = o >> 3u;
        return state_bytes(qs[i0], qs[byte_wrap(i0 + 1u)], qs[byte_wrap(i0 + 2u)], o);
    }
    // mul_mat_vec.comp accumulate_tqp (spl steps per lane) and mul_mm_funcs.glsl (spl = 4,
    // which reads four words only: w4 = 0)
    void lane_states(const uint8_t * qs, uint32_t spl, uint32_t lane, bool load_w4, uint32_t * st) const {
        auto word = [&](uint32_t i) { return (uint32_t) qs[2*i] | ((uint32_t) qs[2*i + 1] << 8); }; // packed16 view, LE
        const uint32_t S = off(spl*lane + spl - 1u);
        const uint32_t wb = S >> 4u;
        const uint32_t r = S & 15u;
        const uint32_t w0 = word(wb);
        const uint32_t w1 = word(word_wrap(wb + 1u));
        const uint32_t w2 = word(word_wrap(wb + 2u));
        const uint32_t w3 = word(word_wrap(wb + 3u));
        const uint32_t w4 = load_w4 ? word(word_wrap(wb + 4u)) : 0u;
        uint32_t lo, hi;
        window64(w0 | (w1 << 16u), w2 | (w3 << 16u), w4, r, lo, hi);
        for (uint32_t i = 0; i < spl; ++i) {
            st[i] = bits15(lo, hi, (spl - 1u - i)*K);
        }
    }
};

static int check_shader_extraction(uint32_t K, const std::vector<uint8_t> & blocks, size_t nb, size_t bs) {
    const tqp_glsl g = { K };
    std::vector<uint8_t> all = blocks;
    std::mt19937 rng(4321 + K);
    for (int i = 0; i < 4096; ++i) {
        for (size_t b = 0; b < bs; ++b) {
            all.push_back((uint8_t) rng());
        }
    }
    const size_t n_all = nb + 4096;
    size_t bad_b = 0, bad_8 = 0, bad_4 = 0;
    for (size_t ib = 0; ib < n_all; ++ib) {
        const uint8_t * qs = all.data() + ib*bs + 2;
        for (uint32_t t = 0; t < 64; ++t) {
            bad_b += g.state_byte_view(qs, t) != state_spec(qs, K, t);
        }
        uint32_t st[8];
        for (uint32_t lane = 0; lane < 8; ++lane) {
            g.lane_states(qs, 8, lane, 7*K + 31 > 64, st);
            for (uint32_t i = 0; i < 8; ++i) {
                bad_8 += st[i] != (state_spec(qs, K, 8*lane + i) & 0x7FFFu);
            }
        }
        for (uint32_t lane = 0; lane < 16; ++lane) {
            g.lane_states(qs, 4, lane, false, st);
            for (uint32_t i = 0; i < 4; ++i) {
                bad_4 += st[i] != (state_spec(qs, K, 4*lane + i) & 0x7FFFu);
            }
        }
    }
    const size_t n = n_all * 64;
    printf("%-44s %s (%zu/%zu states)\n", "shader byte-view states", bad_b ? "FAIL" : "OK", n - bad_b, n);
    printf("%-44s %s (%zu/%zu states)\n", "shader mat-vec 8-step window states", bad_8 ? "FAIL" : "OK", n - bad_8, n);
    printf("%-44s %s (%zu/%zu states)\n", "shader matmul 4-step window states", bad_4 ? "FAIL" : "OK", n - bad_4, n);
    return (bad_b ? 1 : 0) + (bad_8 ? 1 : 0) + (bad_4 ? 1 : 0);
}

// mat-vec results against the decoded weights: the device kernels pass the
// activations through a Q8_1 block scale, so half a step per weight bounds the
// error by the weight magnitude; the ratio printed is the bound used
static int compare_mat(const char * what, const float * got, const double * ref, const double * bound, size_t n) {
    size_t bad = 0;
    double worst = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double err = std::fabs((double) got[i] - ref[i]);
        if (err > bound[i]) {
            if (bad < 5) {
                fprintf(stderr, "  %s: mismatch at %zu: got %.9g ref %.9g bound %.6g\n",
                        what, i, got[i], ref[i], bound[i]);
            }
            bad++;
        }
        worst = std::max(worst, err / bound[i]);
    }
    printf("%-44s %s (%zu/%zu within %.3g of the bound)\n", what, bad ? "FAIL" : "OK", n - bad, n, worst);
    return bad ? 1 : 0;
}

static int check_device_mul_mat(ggml_type type, const std::vector<uint8_t> & blocks,
                                const std::vector<float> & want, size_t nb) {
    const int64_t qk  = ggml_blck_size(type);
    const int64_t bpr = nb % 4 == 0 ? 4 : 1;  // a few blocks per row so the kernel's block loop runs
    const int64_t ne00 = qk*bpr, ne01 = (int64_t) nb/bpr;
    std::mt19937 rng(1234 + (unsigned) type);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    int fails = 0;

    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(di);
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        if (!be) {
            continue;
        }
        // batch 1..8 take the mat-vec kernels, 9 the dequantize + gemm one
        for (const int batch : { 1, 2, 3, 8, 9 }) {
            const std::string name = "mul_mat batch " + std::to_string(batch) + " on " + ggml_backend_dev_name(dev);
            ggml_init_params ip = { 4 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * a   = ggml_new_tensor_2d(ctx, type, ne00, ne01);
            ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne00, batch);
            ggml_tensor * out = ggml_mul_mat(ctx, a, x);
            if (!ggml_backend_supports_op(be, out)) {
                printf("%-44s skipped (unsupported)\n", name.c_str());
                ggml_free(ctx);
                continue;
            }
            std::vector<float> xv(ne00*batch);
            for (auto & v : xv) {
                v = dist(rng);
            }
            std::vector<double> colmax(batch, 0.0), rowabs(ne01, 0.0), ref(ne01*batch), bound(ne01*batch);
            for (int64_t i = 0; i < batch; ++i) {
                for (int64_t k = 0; k < ne00; ++k) {
                    colmax[i] = std::max(colmax[i], (double) std::fabs(xv[i*ne00 + k]));
                }
            }
            for (int64_t j = 0; j < ne01; ++j) {
                for (int64_t k = 0; k < ne00; ++k) {
                    rowabs[j] += std::fabs((double) want[j*ne00 + k]);
                }
            }
            for (int64_t i = 0; i < batch; ++i) {
                for (int64_t j = 0; j < ne01; ++j) {
                    double s = 0.0;
                    for (int64_t k = 0; k < ne00; ++k) {
                        s += (double) want[j*ne00 + k] * (double) xv[i*ne00 + k];
                    }
                    ref[j + ne01*i]   = s;
                    bound[j + ne01*i] = colmax[i]/127.0*rowabs[j] + 1e-4*(1.0 + std::fabs(s));
                }
            }
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(a, blocks.data(), 0, (int64_t) blocks.size());
            ggml_backend_tensor_set(x, xv.data(), 0, xv.size()*sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "%s: compute failed\n", name.c_str());
                fails++;
            } else {
                std::vector<float> res(ne01*batch);
                ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
                fails += compare_mat(name.c_str(), res.data(), ref.data(), bound.data(), res.size());
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        ggml_backend_free(be);
    }
    return fails;
}

static int check_device_mul_mat_id(ggml_type type, const std::vector<uint8_t> & blocks,
                                   const std::vector<float> & want, size_t nb) {
    if (nb % 2) {
        return 0;  // one expert per half needs an even block count
    }
    const int64_t qk = ggml_blck_size(type);
    const int64_t ne00 = qk, ne01 = (int64_t) nb/2, n_expert = 2, n_used = 2;
    std::mt19937 rng(99 + (unsigned) type);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    int fails = 0;

    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(di);
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        if (!be) {
            continue;
        }
        // one token takes the fused expert kernel, two the per-token loop
        for (const int tokens : { 1, 2 }) {
            const std::string name = "mul_mat_id x" + std::to_string(tokens) + " on " + ggml_backend_dev_name(dev);
            ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * as   = ggml_new_tensor_3d(ctx, type, ne00, ne01, n_expert);
            ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne00, 1, tokens);  // broadcast
            ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, tokens);
            ggml_tensor * out  = ggml_mul_mat_id(ctx, as, x, ids);
            if (!ggml_backend_supports_op(be, out)) {
                printf("%-44s skipped (unsupported)\n", name.c_str());
                ggml_free(ctx);
                continue;
            }
            std::vector<float> xv(ne00*tokens);
            for (auto & v : xv) {
                v = dist(rng);
            }
            std::vector<int32_t> idv(n_used*tokens);
            for (auto & v : idv) {
                v = (int32_t) (rng() % n_expert);
            }
            std::vector<double> colmax(tokens, 0.0), rowabs(n_expert*ne01), ref(ne01*n_used*tokens), bound(ref.size());
            for (int64_t t = 0; t < tokens; ++t) {
                for (int64_t k = 0; k < ne00; ++k) {
                    colmax[t] = std::max(colmax[t], (double) std::fabs(xv[t*ne00 + k]));
                }
            }
            for (int64_t s = 0; s < n_expert; ++s) {
                for (int64_t j = 0; j < ne01; ++j) {
                    double r = 0.0;
                    for (int64_t k = 0; k < ne00; ++k) {
                        r += std::fabs((double) want[s*ne00*ne01 + j*ne00 + k]);
                    }
                    rowabs[s*ne01 + j] = r;
                }
            }
            for (int64_t t = 0; t < tokens; ++t) {
                for (int64_t e = 0; e < n_used; ++e) {
                    const int32_t s = idv[e + n_used*t];
                    for (int64_t j = 0; j < ne01; ++j) {
                        double d = 0.0;
                        for (int64_t k = 0; k < ne00; ++k) {
                            d += (double) want[s*ne00*ne01 + j*ne00 + k] * (double) xv[t*ne00 + k];
                        }
                        const size_t o = (size_t) (j + ne01*(e + n_used*t));
                        ref[o]   = d;
                        bound[o] = colmax[t]/127.0*rowabs[s*ne01 + j] + 1e-4*(1.0 + std::fabs(d));
                    }
                }
            }
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(as, blocks.data(), 0, (int64_t) blocks.size());
            ggml_backend_tensor_set(x, xv.data(), 0, xv.size()*sizeof(float));
            ggml_backend_tensor_set(ids, idv.data(), 0, idv.size()*sizeof(int32_t));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "%s: compute failed\n", name.c_str());
                fails++;
            } else {
                std::vector<float> res(ne01*n_used*tokens);
                ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
                fails += compare_mat(name.c_str(), res.data(), ref.data(), bound.data(), res.size());
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        ggml_backend_free(be);
    }
    return fails;
}

static int run_type(ggml_type type, uint32_t K, const std::string & path) {
    printf("== %s (K=%u) from %s\n", ggml_type_name(type), K, path.c_str());
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        return 1;
    }
    uint32_t nb = 0;
    if (fread(&nb, 4, 1, f) != 1 || nb == 0) {
        fprintf(stderr, "bad header\n");
        fclose(f);
        return 1;
    }
    const size_t bs = ggml_type_size(type);
    const int64_t qk = ggml_blck_size(type);
    if (bs != 2 + 8*K || qk != 128) {
        fprintf(stderr, "unexpected %s block: %zu bytes / %lld weights\n", ggml_type_name(type), bs, (long long) qk);
        fclose(f);
        return 1;
    }
    std::vector<uint8_t> blocks(nb * bs);
    std::vector<float> want(nb * qk);
    if (fread(blocks.data(), 1, blocks.size(), f) != blocks.size() ||
        fread(want.data(), sizeof(float), want.size(), f) != want.size()) {
        fprintf(stderr, "short file\n");
        fclose(f);
        return 1;
    }
    fclose(f);

    int fails = 0;

    // 1. CPU reference decoder
    std::vector<float> got(nb * qk);
    ggml_get_type_traits(type)->to_float(blocks.data(), got.data(), nb * qk);
    fails += compare("cpu to_float", got.data(), want.data(), got.size());

    // 2. shader state extraction, transcribed
    fails += check_shader_extraction(K, blocks, nb, bs);

    // 3. GET_ROWS on each backend device: a [128 x nb] matrix, all rows gathered.
    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(di);
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        if (!be) {
            continue;
        }
        ggml_init_params ip = { 4 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a   = ggml_new_tensor_2d(ctx, type, qk, nb);
        ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nb);
        ggml_tensor * out = ggml_get_rows(ctx, a, idx);
        std::string name = std::string("get_rows on ") + ggml_backend_dev_name(dev);
        if (!ggml_backend_supports_op(be, out)) {
            printf("%-44s skipped (unsupported)\n", name.c_str());
            ggml_free(ctx);
            ggml_backend_free(be);
            continue;
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ggml_backend_tensor_set(a, blocks.data(), 0, blocks.size());
        std::vector<int32_t> rows(nb);
        for (uint32_t i = 0; i < nb; ++i) {
            rows[i] = (int32_t) i;
        }
        ggml_backend_tensor_set(idx, rows.data(), 0, rows.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: compute failed\n", name.c_str());
            fails++;
        } else {
            std::vector<float> res(nb * qk);
            ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
            fails += compare(name.c_str(), res.data(), want.data(), res.size());
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(be);
    }

    // 4. MUL_MAT and MUL_MAT_ID on each backend device, against the decoded weights
    fails += check_device_mul_mat(type, blocks, want, nb);
    fails += check_device_mul_mat_id(type, blocks, want, nb);

    // 5. CPU vec_dot vs the decoded weights (activations go through Q8_0, so tolerance)
    {
        const auto * cpu = ggml_get_type_traits_cpu(type);
        const ggml_type vt = cpu->vec_dot_type;
        const int64_t n = nb * qk;
        std::vector<float> x(n);
        for (int64_t i = 0; i < n; ++i) {
            x[i] = 0.1f + std::cos(0.37f * (float) i);
        }
        std::vector<uint8_t> xq(ggml_row_size(vt, n));
        ggml_get_type_traits_cpu(vt)->from_float(x.data(), xq.data(), n);
        std::vector<float> xd(n);
        ggml_get_type_traits(vt)->to_float(xq.data(), xd.data(), n);
        double ref = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            ref += (double) want[i] * xd[i];
        }
        float res = 0.0f;
        cpu->vec_dot(n, &res, 0, blocks.data(), 0, xq.data(), 0, 1);
        const bool ok = std::fabs(res - ref) <= 1e-4 * (1.0 + std::fabs(ref));
        printf("%-44s %s (got %.6f ref %.6f)\n", "cpu vec_dot", ok ? "OK" : "FAIL", res, ref);
        fails += ok ? 0 : 1;
    }

    // 6. placeholder encoder: valid rows that decode, and beat the all-zero-codes baseline
    {
        const int64_t n = 8 * qk;
        std::vector<float> x(n), y(n);
        for (int64_t i = 0; i < n; ++i) {
            x[i] = std::sin(1.3f * (float) i) + 0.5f * std::cos(0.21f * (float) i);
        }
        std::vector<uint8_t> q(ggml_row_size(type, n));
        ggml_quantize_chunk(type, x.data(), q.data(), 0, 1, n, nullptr);
        const bool valid = ggml_validate_row_data(type, q.data(), q.size());
        ggml_get_type_traits(type)->to_float(q.data(), y.data(), n);
        double se = 0.0, sx = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            se += (x[i] - y[i]) * (x[i] - y[i]);
            sx += x[i] * x[i];
        }
        const double rel = se / sx;
        const bool ok = valid && rel < 0.5;
        printf("%-44s %s (valid %d, relative MSE %.4f)\n", "placeholder encoder round trip", ok ? "OK" : "FAIL", valid, rel);
        fails += ok ? 0 : 1;
    }

    return fails;
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : TQP_REF_DIR;
    ggml_backend_load_all();
    int fails = 0;
    fails += run_type(GGML_TYPE_TQP5, 5, dir + "/tqp5_ref.bin");
    fails += run_type(GGML_TYPE_TQP6, 6, dir + "/tqp6_ref.bin");
    fails += run_type(GGML_TYPE_TQP7, 7, dir + "/tqp7_ref.bin");
    printf("%s\n", fails ? "FAILED" : "ALL OK");
    return fails ? 1 : 0;
}
