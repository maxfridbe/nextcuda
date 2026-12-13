// check.cpp: the Ergo kernels against host arithmetic in double, on random rows - the rotation, the key / value ring,
// windowed and global attention (one row at a time and several, a ring that has wrapped), the residual step and the sum of normalized
// experts. Prints each largest difference relative to the reference's largest value; exit 1 past 2e-5.
//   g++ -O2 -std=c++17 check.cpp -I.. -L dist -lnextcuda-llm -o check
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "ergo.h"
extern "C" {
int ns_gpu_open(int, ns_gpu**); int ns_alloc(ns_gpu*, size_t, void**); int ns_free(ns_gpu*, void*); int ns_sync(ns_gpu*);
int ns_copy_to(ns_gpu*, void*, const void*, size_t); int ns_copy_from(ns_gpu*, void*, const void*, size_t);
const char* ns_last_error(void);
}
using V = std::vector<float>;
static ns_gpu* g;
static int bad = 0;
#define OK(c) do { if (c) { printf("FAILED %s: %s\n", #c, ns_last_error()); return 1; } } while (0)
static std::mt19937 rng(7);
static V randn(size_t n, float s = 1.f) { std::normal_distribution<float> d(0, s); V v(n); for (auto& a : v) a = d(rng); return v; }
template<class T> static T* up(const std::vector<T>& v) { void* p; ns_alloc(g, v.size() * sizeof(T), &p); ns_copy_to(g, p, v.data(), v.size() * sizeof(T)); ns_sync(g); return (T*) p; }
static float* dev(size_t n) { void* p; ns_alloc(g, n * 4, &p); return (float*) p; }
static V down(const float* p, size_t n) { V v(n); ns_copy_from(g, v.data(), p, n * 4); ns_sync(g); return v; }
static void cmp(const char* what, const V& a, const std::vector<double>& b) {
    double m = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { m = fmax(m, fabs(b[i])); d = fmax(d, fabs(a[i] - b[i])); if (std::isnan(a[i])) d = INFINITY; }
    const bool ok = d / m < 2e-5;
    bad += !ok;
    printf("%-44s %.2e %s\n", what, d / m, ok ? "ok" : "BAD");
}
// a half's value after rounding, as the cache keeps it
static float h(float f) {
    if (f == 0) return f;
    int e; frexpf(f, &e);
    const float ulp = ldexpf(1.f, (e < -13 ? -13 : e) - 11);
    return nearbyintf(f / ulp) * ulp;
}

int main() {
    OK(ns_gpu_open(0, &g));
    const int D = 128, Hq = 64, Hkv = 8, C = 8192;
    {
        const int T = 3, p0 = 5000, P = 5010;
        V cs(P * D), x = randn(T * Hq * D);
        for (int p = 0; p < P; ++p) for (int i = 0; i < D / 2; ++i) { const double a = p * pow(1e6, -2.0 * i / D); cs[p * D + 2 * i] = cos(a); cs[p * D + 2 * i + 1] = sin(a); }
        std::vector<double> r(x.size());
        for (int t = 0; t < T; ++t) for (int q = 0; q < Hq; ++q) for (int i = 0; i < D / 2; ++i) {
            const size_t o = (size_t) (t * Hq + q) * D + 2 * i; const double an = (p0 + t) * pow(1e6, -2.0 * i / D);
            r[o] = x[o] * cos(an) - x[o + 1] * sin(an); r[o + 1] = x[o] * sin(an) + x[o + 1] * cos(an);
        }
        float* dx = up(x); OK(ns_llm_ergo_rope(g, dx, T, Hq, D, up(cs), p0)); cmp("rope", down(dx, x.size()), r);
    }
    struct A { int T, p0, cap, window; } as[] = {{1, 0, 64, 0}, {5, 0, 64, 512}, {1, 700, 1024, 0}, {4, 700, 520, 512}, {8, 2000, 519, 512}, {1, 3000, 4096, 0}, {3, 3000, 4096, 512}, {40, 260, 300, 0}};
    for (auto& a : as) {
        const int N = a.p0 + a.T; V k = randn((size_t) N * Hkv * D), v = randn(k.size()), q = randn((size_t) a.T * Hq * D, 2.f);
        float *kc = dev((size_t) Hkv * a.cap * D / 2), *vc = dev((size_t) Hkv * a.cap * D / 2), *dk = up(k), *dv = up(v), *dq = up(q), *o = dev(q.size());
        for (int p = 0; p < N; p += 64) OK(ns_llm_ergo_kv_store(g, dk + (size_t) p * Hkv * D, Hkv * D, dv + (size_t) p * Hkv * D, Hkv * D, N - p < 64 ? N - p : 64, Hkv, D, a.cap, p, kc, vc));
        OK(ns_llm_ergo_attn(g, dq, kc, vc, a.T, Hq, Hkv, D, a.cap, a.p0, a.window, o));
        std::vector<double> r(q.size());
        for (int t = 0; t < a.T; ++t) for (int hq = 0; hq < Hq; ++hq) {
            const int p = a.p0 + t, lo = a.window && p - a.window + 1 > 0 ? p - a.window + 1 : 0; std::vector<double> s; double mx = -1e30, z = 0;
            for (int j = lo; j <= p; ++j) { double d = 0; for (int i = 0; i < D; ++i) d += (double) q[((size_t) t * Hq + hq) * D + i] * h(k[((size_t) j * Hkv + hq / 8) * D + i]); s.push_back(d / sqrt(128.0)); mx = fmax(mx, s.back()); }
            for (auto& e : s) z += e = exp(e - mx);
            for (int j = lo; j <= p; ++j) for (int i = 0; i < D; ++i) r[((size_t) t * Hq + hq) * D + i] += s[j - lo] / z * h(v[((size_t) j * Hkv + hq / 8) * D + i]);
        }
        char n[99]; snprintf(n, 99, "attn T %d at %d, %d slots, window %d", a.T, a.p0, a.cap, a.window);
        const V got = down(o, q.size()); cmp(n, got, r);
        // a row alone gives the bits it gives among others
        for (int t = 0; t < a.T; ++t) { OK(ns_llm_ergo_attn(g, dq + (size_t) t * Hq * D, kc, vc, 1, Hq, Hkv, D, a.cap, a.p0 + t, a.window, o));
            const V one = down(o, Hq * D); if (memcmp(one.data(), &got[(size_t) t * Hq * D], Hq * D * 4)) { printf("  row %d alone differs\n", t); ++bad; } }
        for (void* p : {kc, vc, dk, dv, dq, o}) ns_free(g, p);
    }
    {
        const int T = 4; V a = randn(T * C, 3.f), w = randn(C), hh = randn(T * C), s = randn(C); std::vector<double> r(T * C);
        for (int t = 0; t < T; ++t) { double m = 0; for (int c = 0; c < C; ++c) m += (double) a[t * C + c] * a[t * C + c]; m = sqrt(m / C + 1e-12); for (int c = 0; c < C; ++c) r[t * C + c] = w[c] * (a[t * C + c] / m) + (double) s[c] * hh[t * C + c]; }
        float *da = up(a), *dh = up(hh), *dw = up(w), *ds = up(s), *o = dev(T * C);
        OK(ns_llm_ergo_resid(g, da, dw, dh, ds, o, T, C, 1e-12f)); cmp("resid", down(o, T * C), r);
        OK(ns_llm_ergo_resid(g, da, dw, dh, ds, dh, T, C, 1e-12f)); cmp("resid into h", down(dh, T * C), r);
    }
    {
        const int T = 3, E = 20, M = 30; V dn = randn(E * C, 50.f), en = randn(M * C), w = randn(E), base = randn(T * C);
        std::vector<int32_t> tp = {0, 8, 8, 20}, ids(E), xs(E); for (int i = 0; i < E; ++i) ids[i] = (i * 7) % E, xs[i] = (i * 11 + 3) % M;
        std::vector<double> r(T * C), r1;
        for (int t = 0; t < T; ++t) for (int e = tp[t]; e < tp[t + 1]; ++e) { const int j = ids[e]; double m = 0; for (int c = 0; c < C; ++c) m += (double) dn[(size_t) j * C + c] * dn[(size_t) j * C + c]; m = w[j] / sqrt(m / C + 1e-12);
            for (int c = 0; c < C; ++c) r[t * C + c] += m * dn[(size_t) j * C + c] * en[(size_t) xs[j] * C + c]; }
        r1 = r; for (int i = 0; i < T * C; ++i) r1[i] += base[i];
        float *o = up(base), *a = up(dn), *b = up(w), *c = up(en); int32_t *p = up(tp), *i = up(ids), *x = up(xs);
        OK(ns_llm_ergo_moe_combine(g, o, a, p, i, x, b, c, T, C, 1e-12f, 1)); cmp("moe_combine, added", down(o, T * C), r1);
        OK(ns_llm_ergo_moe_combine(g, o, a, p, i, x, b, c, T, C, 1e-12f, 0)); cmp("moe_combine", down(o, T * C), r);
    }
    printf(bad ? "%d BAD\n" : "all ok\n", bad);
    return bad != 0;
}
