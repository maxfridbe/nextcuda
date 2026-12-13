// bench.cpp: a layer's 8 routed experts (IQ1_M up 8192 -> 4096, relu^2, IQ2_XXS down 4096 -> 8192) on the card, at 1 to 8
// rows each: from VRAM, copied from pinned host memory first, and read in place from it; each pass takes the next 8
// experts of a few GB, so nothing is used twice in a row. Wall clock around the whole batch of layers.
//   bench [host GB] [VRAM GB]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "ergo.h"
extern "C" {
int ns_gpu_open(int, ns_gpu**); int ns_alloc(ns_gpu*, size_t, void**); int ns_alloc_host(ns_gpu*, size_t, void**); int ns_sync(ns_gpu*);
int ns_copy_to(ns_gpu*, void*, const void*, size_t); int ns_copy_dev(ns_gpu*, void*, const void*, size_t);
int ns_nh_mmvq_ptrs(ns_gpu*, int, const void*, const int32_t*, const void*, float*, int64_t, int64_t, int64_t);
int ns_nh_quantize(ns_gpu*, const float*, int64_t, int64_t, void*); int ns_nh_relu2(ns_gpu*, float*, int64_t);
const char* ns_last_error(void);
}
#define OK(c) do { if (c) { printf("FAILED %s: %s\n", #c, ns_last_error()); return 1; } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    const double hg = argc > 1 ? atof(argv[1]) : 3, vg = argc > 2 ? atof(argv[2]) : 3;
    const size_t UB = 4096ull * 32 * 56, DB = 8192ull * 16 * 66, EB = UB + DB;
    const int nh = (int) (hg * 1e9 / EB) / 8, nv = (int) (vg * 1e9 / EB) / 8, L = 8;
    ns_gpu* g; OK(ns_gpu_open(0, &g));
    char *h, *v, *st; OK(ns_alloc_host(g, nh * 8 * EB, (void**) &h)); OK(ns_alloc(g, nv * 8 * EB, (void**) &v)); OK(ns_alloc(g, L * EB, (void**) &st));
    uint64_t r = 88172645463325252ull;
    for (size_t i = 0; i < nh * 8 * EB / 8; ++i) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; ((uint64_t*) h)[i] = r & 0xbfbfbfbfbfbfbfbfull; }
    for (int i = 0; i < nv; ++i) OK(ns_copy_to(g, v + i * 8 * EB, h + (i % nh) * 8 * EB, 8 * EB));
    float *x, *u, *y; void *xq, *uq; int32_t* rows; unsigned long long* pd;
    OK(ns_alloc(g, 8 * 8192 * 4, (void**) &x)); OK(ns_alloc(g, 64 * 4096 * 4, (void**) &u)); OK(ns_alloc(g, 64 * 8192 * 4, (void**) &y));
    OK(ns_alloc(g, 1 << 20, &xq)); OK(ns_alloc(g, 1 << 20, &uq)); OK(ns_alloc(g, 1024, (void**) &rows));
    std::vector<float> hx(8 * 8192); for (auto& a : hx) a = rand() / (float) RAND_MAX - .5f; OK(ns_copy_to(g, x, hx.data(), hx.size() * 4));
    const int N = 64;                                  // layers a timing
    unsigned long long* hp; OK(ns_alloc_host(g, N * 128 * 8, (void**) &hp)); OK(ns_alloc(g, N * 128 * 8, (void**) &pd)); OK(ns_sync(g));
    printf("%.1f GB pinned, %.1f GB VRAM, an expert %.2f MB; ms a layer of 8 experts, queued and then waited for\n", nh * 8 * EB / 1e9, nv * 8 * EB / 1e9, EB / 1e6);
    { double t = now(); for (int l = 0; l < N; ++l) OK(ns_copy_to(g, st, h + (l % nh) * 8 * EB, 8 * EB)); OK(ns_sync(g)); t = now() - t; printf("copy alone: %.2f ms, %.2f GB/s\n", t / N * 1e3, N * 8 * EB / t / 1e9); }
    int32_t hr[2][64];
    for (int R : {1, 2, 3, 4, 8}) {
        const int E = 8 * R;
        for (int i = 0; i < E; ++i) hr[0][i] = i % R, hr[1][i] = i;
        OK(ns_copy_to(g, rows, hr, sizeof hr)); OK(ns_sync(g));
        printf("%d rows:", R);
        for (int mode = 0; mode < 3; ++mode) {          // VRAM, copied, in place
            double best = 1e9;
            for (int rep = 0; rep < 3; ++rep) {
                for (int l = 0; l < N; ++l) for (int i = 0; i < E; ++i) {
                    const char* b = mode == 0 ? v + ((l % nv) * 8 + i / R) * EB : mode == 1 ? st + (i / R) * EB : h + (((l + rep * N) % nh) * 8 + i / R) * EB;
                    hp[l * 128 + i] = (unsigned long long) b; hp[l * 128 + 64 + i] = (unsigned long long) (b + UB);
                }
                OK(ns_copy_to(g, pd, hp, N * 128 * 8)); OK(ns_sync(g));
                const double t = now();
                for (int l = 0; l < N; ++l) {
                    if (mode == 1) OK(ns_copy_to(g, st, h + ((l + rep * N) % nh) * 8 * EB, 8 * EB));
                    OK(ns_nh_quantize(g, x, R, 8192, xq));
                    OK(ns_nh_mmvq_ptrs(g, 29, pd + l * 128, rows, xq, u, 8192, 4096, E));
                    OK(ns_nh_relu2(g, u, (int64_t) E * 4096)); OK(ns_nh_quantize(g, u, E, 4096, uq));
                    OK(ns_nh_mmvq_ptrs(g, 16, pd + l * 128 + 64, rows + 64, uq, y, 4096, 8192, E));
                }
                OK(ns_sync(g)); const double s = (now() - t) / N * 1e3; if (s < best) best = s;
            }
            printf("  %s %.2f ms (%.3f an expert)", mode == 0 ? "VRAM" : mode == 1 ? "copied" : "in place", best, best / 8);
        }
        printf("\n");
    }
    return 0;
}
