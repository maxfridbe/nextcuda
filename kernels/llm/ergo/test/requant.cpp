// requant.cpp: the GPU quantizer on Ergo's own matrices: the weighted error left, in dB of the matrix's weighted energy, with the
// imatrix and without, read back with nh's decoder (ns_nh_dequant_f32), and the time of whole matrices.
//   requant ergo-imatrix.gguf model-shards...
#include <chrono>
#include <cmath>
#include "ergo.h"
#include "gg.h"
extern "C" {
int ns_gpu_open(int, ns_gpu**); int ns_alloc(ns_gpu*, size_t, void**); int ns_sync(ns_gpu*);
int ns_copy_to(ns_gpu*, void*, const void*, size_t); int ns_copy_from(ns_gpu*, void*, const void*, size_t);
int ns_nh_dequant_f32(ns_gpu*, int, const void*, int64_t, float*); const char* ns_last_error(void);
}
#define OK(c) do { if (c) { printf("FAILED %s: %s\n", #c, ns_last_error()); return 1; } } while (0)
int main(int c, char** v) {
    G g, im; im.add(v[1]); for (int i = 2; i < c; ++i) g.add(v[i]);
    ns_gpu* q; OK(ns_gpu_open(0, &q));
    const long R = 256; void *s, *w, *d, *f; OK(ns_alloc(q, 256 << 20, &s)); OK(ns_alloc(q, 1 << 20, &w)); OK(ns_alloc(q, 256 << 20, &d)); OK(ns_alloc(q, 256 << 20, &f));
    printf("%-15s  Q4_K plain / imatrix    Q5_K plain / imatrix   (dB)\n", "");
    for (auto cl : {"attn_qkv", "attn_output", "ffn_up_shexp", "ffn_down_shexp", "output"}) { double err[4] = {}; int nl = 0;
        for (int l : {1, 11, 22, 33, 44, 55, 63}) { const bool head = !strcmp(cl, "output"); std::string n = head ? "output.weight" : "blk." + std::to_string(l) + "." + cl + ".weight"; if (!g.t.count(n)) continue;
            auto& t = g.t.at(n); const long K = t.ne[0], st = t.ne[1] / R; const size_t sb = G::rs(t.type, K); std::vector<uint8_t> b(R * sb); std::vector<float> m(K, 1.f), x(R * K), y(R * K);
            for (long r = 0; r < R; ++r) g.read(n, &b[r * sb], (r * st + l % st) * sb, sb);
            if (im.t.count(n + ".in_sum2")) { auto a = im.read(n + ".in_sum2"); memcpy(m.data(), a.data(), K * 4); double z = 0; for (float a : m) z += a; for (auto& a : m) a *= K / z; }
            OK(ns_copy_to(q, s, b.data(), b.size())); OK(ns_copy_to(q, w, m.data(), K * 4)); OK(ns_nh_dequant_f32(q, t.type, s, R * K, (float*) f)); OK(ns_copy_from(q, x.data(), f, R * K * 4)); OK(ns_sync(q));
            double den = 0; for (long i = 0; i < R * K; ++i) den += (double) m[i % K] * x[i] * x[i];
            for (int k = 0; k < 4; ++k) { const int to = k < 2 ? 12 : 13; OK(ns_llm_ergo_requant(q, t.type, s, k & 1 ? (float*) w : nullptr, R, K, to, d)); OK(ns_nh_dequant_f32(q, to, d, R * K, (float*) f)); OK(ns_copy_from(q, y.data(), f, R * K * 4)); OK(ns_sync(q));
                double e = 0; for (long i = 0; i < R * K; ++i) e += (double) m[i % K] * (y[i] - x[i]) * (y[i] - x[i]); err[k] += e / den; }
            ++nl; if (head) break; }
        printf("%-15s", cl); for (double e : err) printf("  %8.2f  ", 10 * log10(e / nl)); printf("\n"); }
    for (int to : {12, 13}) { OK(ns_sync(q)); auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < 4; ++i) OK(ns_llm_ergo_requant(q, 8, s, (float*) w, 8192, 8192, to, d)); OK(ns_sync(q));
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); printf("to type %d: %.2f G values/s\n", to, 4 * 8192. * 8192 / dt / 1e9); }
    return 0;
}
