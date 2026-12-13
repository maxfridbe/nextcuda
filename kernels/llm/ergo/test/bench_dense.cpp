// bench_dense.cpp: the routed experts from VRAM with every expert read once for its rows (ns_llm_ergo_experts) against a read an
// entry (ns_nh_mmvq_ptrs): the same values, and the time; and the dense products in the formats the card may hold them in.
// Each call takes the next weights of 2 GB.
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
int ns_nh_mmvq(ns_gpu*, int, const void*, const void*, float*, int64_t, int64_t, int64_t); size_t ns_nh_row_bytes(int, int64_t);
int ns_nh_quantize(ns_gpu*, const float*, int64_t, int64_t, void*); const char* ns_last_error(void);
}
#define OK(c) do { if (c) { printf("FAILED %s: %s\n", #c, ns_last_error()); return 1; } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    ns_gpu* g; OK(ns_gpu_open(0, &g)); const size_t W = 2ull << 30; char* w; OK(ns_alloc(g, W, (void**) &w));
    { std::vector<uint64_t> h(W / 8); uint64_t r = 88172645463325252ull; for (auto& a : h) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; a = r & 0xbfbfbfbfbfbfbfbfull; } OK(ns_copy_to(g, w, h.data(), W)); OK(ns_sync(g)); }
    float *x, *y, *y2; void* xq; OK(ns_alloc(g, 8 * 32768 * 4, (void**) &x)); OK(ns_alloc(g, 64 * 32768 * 4, (void**) &y)); OK(ns_alloc(g, 64 * 32768 * 4, (void**) &y2)); OK(ns_alloc(g, 4 << 20, &xq));
    std::vector<float> hx(8 * 32768); for (auto& a : hx) a = rand() / (float) RAND_MAX - .5f; OK(ns_copy_to(g, x, hx.data(), hx.size() * 4));
    char* dv; OK(ns_alloc(g, 1 << 20, (void**) &dv));
    printf("8 experts from VRAM, us a layer's matrix (one read a row -> one read an expert)\n");
    struct E { const char* n; int ty; long in, out; } es[] = {{"up IQ1_M", 29, 8192, 4096}, {"up IQ2_XXS", 16, 8192, 4096}, {"down IQ2_XXS", 16, 4096, 8192}, {"up IQ1_S", 19, 8192, 4096}};
    for (auto& e : es) { const size_t mb = ns_nh_row_bytes(e.ty, e.in) * e.out; const int N = 12; printf("%-13s", e.n);
        for (int R : {1, 2, 3, 4, 8}) { OK(ns_nh_quantize(g, x, R, e.in, xq)); std::vector<unsigned long long> p1(N * 64), p2(N * 8); std::vector<int32_t> f(9), xr(64);
            for (int i = 0; i < 8 * R; ++i) xr[i] = i % R; for (int i = 0; i < 9; ++i) f[i] = i * R;
            for (int l = 0; l < N; ++l) for (int i = 0; i < 8; ++i) { p2[l * 8 + i] = (unsigned long long) (w + (l * 8 + i) * mb); for (int r = 0; r < R; ++r) p1[l * 64 + i * R + r] = p2[l * 8 + i]; }
            char *a = dv, *b = dv + 65536, *c = dv + 131072, *d = dv + 196608; OK(ns_copy_to(g, a, p1.data(), p1.size() * 8)); OK(ns_copy_to(g, b, p2.data(), p2.size() * 8)); OK(ns_copy_to(g, c, f.data(), 36)); OK(ns_copy_to(g, d, xr.data(), 256)); OK(ns_sync(g));
            double t[2] = {1e9, 1e9}; for (int rep = 0; rep < 6; ++rep) for (int k = 0; k < 2; ++k) { const double t0 = now(); for (int l = 0; l < N; ++l) if (k == 0) OK(ns_nh_mmvq_ptrs(g, e.ty, a + l * 512, (int32_t*) d, xq, y, e.in, e.out, 8 * R)); else OK(ns_llm_ergo_experts(g, e.ty, b + l * 64, (int32_t*) c, (int32_t*) d, xq, y2, e.in, e.out, 8, R)); OK(ns_sync(g)); t[k] = fmin(t[k], (now() - t0) / N * 1e6); }
            std::vector<float> h1(8 * R * e.out), h2(h1.size()); OK(ns_copy_from(g, h1.data(), y, h1.size() * 4)); OK(ns_copy_from(g, h2.data(), y2, h2.size() * 4)); OK(ns_sync(g));
            printf("  %dr %4.0f -> %4.0f%s", R, t[0], t[1], memcmp(h1.data(), h2.data(), h1.size() * 4) ? " DIFFER" : ""); }
        printf("  (%.1f MB each)\n", mb / 1e6); }
    printf("dense, us a matrix of 8192 inputs (GB/s of weights at 1 row)\n");
    struct D { const char* n; int ty; } ds[] = {{"Q8_0", 8}, {"Q6_K", 14}, {"Q5_K", 13}, {"Q4_K", 12}, {"IQ4_XS", 23}};
    for (auto& d : ds) for (long out : {8192l, 10240l}) { const size_t mb = ns_nh_row_bytes(d.ty, 8192) * out; const int N = (int) (W / mb) > 16 ? 16 : (int) (W / mb); printf("%-7s x %5ld", d.n, out); double one = 0;
        for (int R : {1, 2, 4, 8}) { OK(ns_nh_quantize(g, x, R, 8192, xq)); OK(ns_sync(g)); double t = 1e9; for (int rep = 0; rep < 5; ++rep) { const double t0 = now(); for (int l = 0; l < N; ++l) OK(ns_nh_mmvq(g, d.ty, w + l * ((mb + 255) / 256 * 256), xq, y, 8192, out, R)); OK(ns_sync(g)); t = fmin(t, (now() - t0) / N * 1e6); } if (R == 1) one = t; printf("  %dr %5.0f", R, t); }
        printf("  (%.0f GB/s)\n", mb / one / 1e3); }
    return 0;
}
