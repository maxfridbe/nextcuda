// many.cpp: ns_llm_ergo_experts_many against ns_nh_mmvq_ptrs: the largest difference over each row's largest value, rows alone
// against rows together bit for bit, and the time; 8 experts a call, a uneven split of the rows among them.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "ergo.h"
extern "C" {
int ns_gpu_open(int, ns_gpu**); int ns_alloc(ns_gpu*, size_t, void**); int ns_sync(ns_gpu*); int ns_copy_to(ns_gpu*, void*, const void*, size_t); int ns_copy_from(ns_gpu*, void*, const void*, size_t);
int ns_nh_mmvq_ptrs(ns_gpu*, int, const void*, const int32_t*, const void*, float*, int64_t, int64_t, int64_t);
size_t ns_nh_row_bytes(int, int64_t); int ns_nh_quantize(ns_gpu*, const float*, int64_t, int64_t, void*); const char* ns_last_error(void);
}
#define OK(c) do { if (c) { printf("FAILED %s: %s\n", #c, ns_last_error()); return 1; } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    ns_gpu* g; OK(ns_gpu_open(0, &g)); const size_t W = 512 << 20; char* w; OK(ns_alloc(g, W, (void**) &w));
    { std::vector<uint64_t> h(W / 8); uint64_t r = 88172645463325252ull; for (auto& a : h) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; a = r; }
      // half scales of a usual size: IQ2_XXS and IQ1_S hold d in their first half, IQ1_M in the top nibbles of its last four
      OK(ns_copy_to(g, w, h.data(), W)); OK(ns_sync(g)); }
    const int MX = 1024; float *x, *y, *y2; void* xq; char* dv;
    OK(ns_alloc(g, (size_t) MX * 8192 * 4, (void**) &x)); OK(ns_alloc(g, (size_t) MX * 8192 * 4, (void**) &y)); OK(ns_alloc(g, (size_t) MX * 8192 * 4, (void**) &y2)); OK(ns_alloc(g, 16 << 20, &xq)); OK(ns_alloc(g, 1 << 20, (void**) &dv));
    std::vector<float> hx((size_t) MX * 8192); for (auto& a : hx) a = rand() / (float) RAND_MAX - .5f; OK(ns_copy_to(g, x, hx.data(), hx.size() * 4)); OK(ns_sync(g));
    struct E { const char* n; int ty; long in, out; } es[] = {{"up IQ1_M", 29, 8192, 4096}, {"up IQ2_XXS", 16, 8192, 4096}, {"down IQ2_XXS", 16, 4096, 8192}, {"up IQ1_S", 19, 8192, 4096}, {"down IQ1_S", 19, 4096, 8192}};
    int bad = 0;
    for (auto& e : es) { const size_t rb = ns_nh_row_bytes(e.ty, e.in), mb = rb * e.out; const int N = 4; printf("%-13s", e.n);
        // blocks whose half scale is finite and not tiny
        { std::vector<uint8_t> h(N * 8 * mb); uint64_t r = 99; for (auto& a : h) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; a = (uint8_t) r; } const int bb = e.ty == 29 ? 56 : e.ty == 16 ? 66 : 50;
          for (size_t i = 0; i + bb <= h.size(); i += bb) { const unsigned d = 0x1000 | (h[i] & 0xff) << 2; if (e.ty == 29) for (int k = 0; k < 4; ++k) h[i + 49 + 2 * k] = (h[i + 49 + 2 * k] & 15) | ((d >> (4 * k)) & 15) << 4; else h[i] = d & 255, h[i + 1] = d >> 8; }
          OK(ns_copy_to(g, w, h.data(), h.size())); OK(ns_sync(g)); }
        for (int R : {1, 4, 8, 16, 60, 128}) { const int n = 8 * R; std::vector<int32_t> f(9), xr(n); for (int i = 0; i < 9; ++i) f[i] = i * R + (i > 0 && i < 8 ? (i * 5 % 7) * R / 8 : 0); for (int i = 0; i < n; ++i) xr[i] = (i * 7) % (n < 512 ? n : 512);
            OK(ns_nh_quantize(g, x, n < 512 ? n : 512, e.in, xq)); std::vector<uint64_t> p(N * 8), pp(N * n); for (int l = 0; l < N; ++l) for (int i = 0; i < 8; ++i) { p[l * 8 + i] = (uint64_t) (w + (l * 8 + i) * mb); for (int j = f[i]; j < f[i + 1]; ++j) pp[l * n + j] = p[l * 8 + i]; }
            OK(ns_copy_to(g, dv, xr.data(), n * 4)); OK(ns_copy_to(g, dv + 65536, pp.data(), pp.size() * 8)); OK(ns_sync(g));
            double t[2] = {1e9, 1e9}; for (int rep = 0; rep < 4; ++rep) for (int k = 0; k < 2; ++k) { const double t0 = now(); for (int l = 0; l < N; ++l) if (k == 0) OK(ns_nh_mmvq_ptrs(g, e.ty, dv + 65536 + l * n * 8, (int32_t*) dv, xq, y, e.in, e.out, n)); else OK(ns_llm_ergo_experts_many(g, e.ty, &p[l * 8], f.data(), (int32_t*) dv, xq, y2, e.in, e.out, 8)); OK(ns_sync(g)); t[k] = fmin(t[k], (now() - t0) / N / 8 * 1e3); }
            std::vector<float> a((size_t) n * e.out), b(a.size()), c(e.out); OK(ns_copy_from(g, a.data(), y, a.size() * 4)); OK(ns_copy_from(g, b.data(), y2, b.size() * 4)); OK(ns_sync(g));
            double worst = 0; for (int j = 0; j < n; ++j) { double mx = 0, d = 0; for (long i = 0; i < e.out; ++i) { const double u = a[j * e.out + i], v = b[j * e.out + i]; mx = fmax(mx, fabs(u)); d = std::isfinite(v) ? fmax(d, fabs(u - v)) : INFINITY; } worst = fmax(worst, mx > 0 ? d / mx : INFINITY); }
            // entry 3's expert and row alone
            const int j = n / 2; int32_t one[2] = {0, 1}; OK(ns_llm_ergo_experts_many(g, e.ty, &pp[(N - 1) * n + j], one, (int32_t*) dv + j, xq, y, e.in, e.out, 1)); OK(ns_copy_from(g, c.data(), y, e.out * 4)); OK(ns_sync(g));
            const bool same = !memcmp(c.data(), &b[j * e.out], e.out * 4); bad += !(worst < 1e-5) || !same;
            printf("  %dr %.3f -> %.3f ms (%.0e%s)", R, t[0], t[1], worst, same ? "" : " ALONE DIFFERS"); }
        // the few-row kernel, groups of 1 to 8 rows: mmvq_ptrs's bits
        { const int32_t f[9] = {0, 1, 3, 6, 10, 15, 21, 28, 36}; std::vector<int32_t> xr(36); std::vector<uint64_t> p(8), pp(36); for (int i = 0; i < 8; ++i) { p[i] = (uint64_t) (w + i * mb); for (int j = f[i]; j < f[i + 1]; ++j) pp[j] = p[i], xr[j] = (j * 5) % 8; }
          OK(ns_copy_to(g, dv, xr.data(), 144)); OK(ns_copy_to(g, dv + 4096, f, 36)); OK(ns_copy_to(g, dv + 8192, p.data(), 64)); OK(ns_copy_to(g, dv + 12288, pp.data(), 288)); OK(ns_sync(g)); OK(ns_nh_quantize(g, x, 8, e.in, xq));
          OK(ns_nh_mmvq_ptrs(g, e.ty, dv + 12288, (int32_t*) dv, xq, y, e.in, e.out, 36)); OK(ns_llm_ergo_experts(g, e.ty, dv + 8192, (int32_t*) (dv + 4096), (int32_t*) dv, xq, y2, e.in, e.out, 8, 8));
          std::vector<float> a(36 * e.out), b(a.size()); OK(ns_copy_from(g, a.data(), y, a.size() * 4)); OK(ns_copy_from(g, b.data(), y2, b.size() * 4)); OK(ns_sync(g)); const bool same = !memcmp(a.data(), b.data(), a.size() * 4); bad += !same; printf("  few, uneven: %s", same ? "same bits" : "DIFFER"); }
        printf("\n"); }
    printf(bad ? "FAILED %d\n" : "ok\n", bad); return bad != 0;
}
