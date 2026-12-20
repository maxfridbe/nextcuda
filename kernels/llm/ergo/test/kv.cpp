// kv.cpp: the smaller caches (ergo_kv.cu) against host arithmetic in double, on random rows.
//  - the store: each row the card wrote, read back and decoded here, against this file's own encoding of the same row (the
//    indices / int8 that differ, which only a value on a boundary may) and against the row itself (its relative squared error,
//    which the form sets: q8_0 ~1e-5, turbo4 ~0.0093, turbo3 ~0.034);
//  - attention: the card's against double sums over the rows as the card stored them (exit 1 past 2e-5), and, for scale, against
//    the rows before rounding (the error the form costs);
//  - half keys and values through the new kernels give ns_llm_ergo_attn's values.
//   g++ -O2 -std=c++17 kv.cpp -I.. -L dist -lnextcuda-llm -o kv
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
using W = std::vector<double>;
static ns_gpu* g;
static int bad = 0;
#define OK(c) do { if (c) { printf("FAILED %s: %s\n", #c, ns_last_error()); return 1; } } while (0)
static std::mt19937 rng(11);
static V randn(size_t n, float s = 1.f) { std::normal_distribution<float> d(0, s); V v(n); for (auto& a : v) a = d(rng); return v; }
template<class T> static T* up(const std::vector<T>& v) { void* p; ns_alloc(g, v.size() * sizeof(T), &p); ns_copy_to(g, p, v.data(), v.size() * sizeof(T)); ns_sync(g); return (T*) p; }
static void* dev(size_t n) { void* p; ns_alloc(g, n, &p); return p; }
static std::vector<uint8_t> bytes(const void* p, size_t n) { std::vector<uint8_t> v(n); ns_copy_from(g, v.data(), p, n); ns_sync(g); return v; }
static V down(const float* p, size_t n) { V v(n); ns_copy_from(g, v.data(), p, n * 4); ns_sync(g); return v; }
static double rel(const V& a, const W& b) {
    double m = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { m = fmax(m, fabs(b[i])); d = fmax(d, fabs(a[i] - b[i])); if (std::isnan(a[i])) d = INFINITY; }
    return d / m;
}

const int D = 128;
const uint32_t SIGNS[4] = {0x9b8b425au, 0x16fb6803u, 0x890f6f48u, 0xf450609eu};
const double CB4[16] = {-2.6900316, -2.0472931, -1.6058309, -1.2492916, -0.9385149, -0.6547967, -0.3871726, -0.1281524,
                        0.1281524, 0.3871726, 0.6547967, 0.9385149, 1.2492916, 1.6058309, 2.0472931, 2.6900316};
const double CB3[8] = {-2.1318416, -1.3369901, -0.7536271, -0.2445359, 0.2445359, 0.7536271, 1.3369901, 2.1318416};
// (kv/lloyd2.py)
const double CB5[32] = {-3.1886464, -2.6466291, -2.2871696, -2.0068027, -1.7712023, -1.5644225, -1.3776537, -1.2054661, -1.0442318, -0.8913663,
                        -0.7449498, -0.6034916, -0.4658002, -0.3308737, -0.1978197, -0.0658280, 0.0658280, 0.1978197, 0.3308737, 0.4658002,
                        0.6034916, 0.7449498, 0.8913663, 1.0442318, 1.2054661, 1.3776537, 1.5644225, 1.7712023, 2.0068027, 2.2871696, 2.6466291, 3.1886464};
const double CB6[64] = {-3.6400673, -3.1704908, -2.8656288, -2.6323845, -2.4399886, -2.2741865, -2.1271534, -1.9941240, -1.8719302, -1.7583448,
                        -1.6517823, -1.5510566, -1.4552267, -1.3635429, -1.2754218, -1.1903883, -1.1080231, -1.0279623, -0.9499268, -0.8736629,
                        -0.7989472, -0.7255821, -0.6533713, -0.5821745, -0.5118506, -0.4422592, -0.3732875, -0.3048229, -0.2367527, -0.1689643,
                        -0.1013448, -0.0337816, 0.0337816, 0.1013448, 0.1689643, 0.2367527, 0.3048229, 0.3732875, 0.4422592, 0.5118506,
                        0.5821745, 0.6533713, 0.7255821, 0.7989472, 0.8736629, 0.9499268, 1.0279623, 1.1080231, 1.1903883, 1.2754218,
                        1.3635429, 1.4552267, 1.5510566, 1.6517823, 1.7583448, 1.8719302, 1.9941240, 2.1271534, 2.2741865, 2.4399886,
                        2.6323845, 2.8656288, 3.1704908, 3.6400673};
static const double* cbook(int t) { return t == 2 ? CB4 : t == 3 ? CB3 : t == 4 ? CB5 : CB6; }
static int npts(int t) { return t == 2 ? 16 : t == 3 ? 8 : t == 4 ? 32 : 64; }
static double sgn(int i) { return (SIGNS[i >> 5] >> (i & 31)) & 1 ? -1 : 1; }
static void fwht(double* x) { for (int len = 1; len < D; len <<= 1) for (int i = 0; i < D; ++i) if (!(i & len)) { double a = x[i], b = x[i + len]; x[i] = a + b; x[i + len] = a - b; } }
// R x and R^T y
static void turn(const double* x, double* y) { for (int i = 0; i < D; ++i) y[i] = x[i] * sgn(i); fwht(y); for (int i = 0; i < D; ++i) y[i] /= sqrt(128.0); }
static void back(const double* y, double* x) { for (int i = 0; i < D; ++i) x[i] = y[i]; fwht(x); for (int i = 0; i < D; ++i) x[i] *= sgn(i) / sqrt(128.0); }
static float half(float f) {   // a half's value after rounding
    if (f == 0) return f;
    int e; frexpf(f, &e);
    const float ulp = ldexpf(1.f, (e < -13 ? -13 : e) - 11);
    return nearbyintf(f / ulp) * ulp;
}
static uint16_t h16(const uint8_t* p) { return (uint16_t) (p[0] | p[1] << 8); }
static float unhalf(uint16_t h) {
    const int s = h >> 15, e = h >> 10 & 31, m = h & 1023;
    const float v = e == 0 ? ldexpf((float) m, -24) : ldexpf((float) (m | 1024), e - 25);
    return s ? -v : v;
}
static int rb(int t) { return (int) ns_llm_ergo_kv_row_bytes(t, D); }
// a stored row decoded, in the original basis; idx: the indices / int8 it holds
static void decode(int t, const uint8_t* r, double* x, int* idx) {
    if (t == 0) { for (int i = 0; i < D; ++i) x[i] = unhalf(h16(r + 2 * i)), idx[i] = h16(r + 2 * i); return; }
    if (t == 1) { for (int i = 0; i < D; ++i) idx[i] = (int8_t) r[i], x[i] = idx[i] * (double) unhalf(h16(r + D + 2 * (i / 32))); return; }
    double y[D]; float a; memcpy(&a, r + rb(t) - 4, 4);
    for (int i = 0; i < D; ++i) {
        const int lo = r[i / 2] >> (i % 2 * 4) & 15;
        idx[i] = t == 2 ? lo : t == 3 ? (r[i / 4] >> (i % 4 * 2) & 3) | (r[D / 4 + i / 8] >> (i % 8) & 1) << 2
               : t == 4 ? lo | (r[D / 2 + i / 8] >> (i % 8) & 1) << 4 : lo | (r[D / 2 + i / 4] >> (i % 4 * 2) & 3) << 4;
        y[i] = a * cbook(t)[idx[i]];
    }
    back(y, x);
}
// this file's encoding of row x: the indices / int8 and the scale(s)
static void encode(int t, const float* x, int* idx, double* sc) {
    if (t == 1) {
        for (int b = 0; b < 4; ++b) { float m = 0; for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(x[32 * b + i])); const float d = m / 127.f, id = d ? 1.f / d : 0.f;
            sc[b] = half(d); for (int i = 0; i < 32; ++i) idx[32 * b + i] = (int) roundf(x[32 * b + i] * id); }
        return;
    }
    const int K = npts(t); const double* cb = cbook(t);
    double xd[D], y[D], n = 0, cn = 0; for (int i = 0; i < D; ++i) xd[i] = x[i];
    turn(xd, y); for (int i = 0; i < D; ++i) n += y[i] * y[i]; n = sqrt(n);
    for (int i = 0; i < D; ++i) { const double u = n > 0 ? y[i] * sqrt(128.0) / n : 0; int k = 0; for (int j = 0; j < K - 1; ++j) k += u > 0.5 * (cb[j] + cb[j + 1]); idx[i] = k; cn += cb[k] * cb[k]; }
    sc[0] = cn > 0 ? n / sqrt(cn) : 0;
}

int main() {
    OK(ns_gpu_open(0, &g));
    const int Hq = 64, Hkv = 8;
    const char* name[] = {"half", "q8_0", "turbo4", "turbo3", "turbo5", "turbo6"};
    struct F { int kt, vt; } fs[] = {{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}, {1, 2}, {0, 2}, {2, 0}, {1, 5}, {5, 1}, {4, 5}};
    struct A { int T, p0, cap, window; } as[] = {{1, 0, 64, 0}, {5, 0, 64, 512}, {1, 700, 1024, 0}, {4, 700, 520, 512}, {8, 2000, 519, 512}, {1, 3000, 4096, 0}, {3, 3000, 4096, 512}, {40, 260, 300, 0}};
    for (int center = 0; center < 2; ++center)
    for (auto f : fs) {
        if (center && f.kt == 0) continue;
        printf("== keys %s, values %s: %d / %d bytes a row%s\n", name[f.kt], name[f.vt], rb(f.kt), rb(f.vt),
               center ? "; keys with a common part (60 % of their mean square), stored less the mean of the first 64 rows" : "");
        for (auto& a : as) {
            const int N = a.p0 + a.T;
            // keys as the model's (RMS-normed rows with a few large coordinates), values plain
            V k = randn((size_t) N * Hkv * D), v = randn(k.size(), 0.5f), q = randn((size_t) a.T * Hq * D, 2.f);
            for (size_t i = 0; i < k.size(); i += 37) k[i] *= 4.f;
            V off = randn((size_t) Hkv * D, 1.3f);
            if (center) for (size_t i = 0; i < k.size(); ++i) k[i] += off[i % (Hkv * D)];
            void *kc = dev((size_t) Hkv * a.cap * rb(f.kt)), *vc = dev((size_t) Hkv * a.cap * rb(f.vt));
            float *dk = up(k), *dv = up(v), *dq = up(q), *o = (float*) dev(q.size() * 4), *mu = nullptr;
            V hmu((size_t) Hkv * D, 0.f);
            if (center) {
                const int n0 = N < 64 ? N : 64;
                mu = (float*) dev(hmu.size() * 4);
                OK(ns_llm_ergo_kv_mean(g, dk, Hkv * D, n0, Hkv, D, mu));
                hmu = down(mu, hmu.size());
                W m(hmu.size()); for (int t = 0; t < n0; ++t) for (size_t i = 0; i < m.size(); ++i) m[i] += k[t * m.size() + i] / (double) n0;
                const double em = rel(hmu, m); if (em > 1e-5) { printf("  kv_mean %.2e BAD\n", em); ++bad; }
            }
            for (int p = 0; p < N; p += 64) OK(ns_llm_ergo_kv_store_q(g, f.kt, f.vt, dk + (size_t) p * Hkv * D, Hkv * D, dv + (size_t) p * Hkv * D, Hkv * D, N - p < 64 ? N - p : 64, Hkv, D, a.cap, p, kc, vc, mu));
            OK(ns_llm_ergo_attn_q(g, f.kt, f.vt, dq, kc, vc, a.T, Hq, Hkv, D, a.cap, a.p0, a.window, o));
            const auto kb = bytes(kc, (size_t) Hkv * a.cap * rb(f.kt)), vb = bytes(vc, (size_t) Hkv * a.cap * rb(f.vt));
            // the rows still in the ring, decoded
            const int lo0 = N > a.cap ? N - a.cap : 0;
            std::vector<double> kd((size_t) N * Hkv * D), vd(kd.size());
            size_t diff = 0, all = 0; double ek = 0, nk = 0, ev = 0, nv = 0;
            for (int j = lo0; j < N; ++j) for (int h = 0; h < Hkv; ++h) {
                const size_t at = (size_t) (j * Hkv + h) * D, slot = (size_t) h * a.cap + j % a.cap;
                int gi[D], hi[D]; double sc[4];
                float xc[D]; for (int i = 0; i < D; ++i) xc[i] = k[at + i] - hmu[h * D + i];   // what the card rounds
                for (int c = 0; c < 2; ++c) {
                    const int t = c ? f.vt : f.kt; const float* x = (c ? v : k).data() + at; double* out = (c ? vd : kd).data() + at;
                    decode(t, (c ? vb : kb).data() + slot * rb(t), out, gi);
                    if (!c) for (int i = 0; i < D; ++i) out[i] += hmu[h * D + i];   // (the attention below sees the keys less mu: the same softmax)
                    if (t) { encode(t, c ? x : xc, hi, sc); for (int i = 0; i < D; ++i) diff += gi[i] != hi[i]; all += D; }
                    for (int i = 0; i < D; ++i) { const double e = out[i] - x[i]; (c ? ev : ek) += e * e; (c ? nv : nk) += (double) x[i] * x[i]; }
                }
            }
            // attention in double over the stored rows, and over the rows themselves
            W r(q.size()), r0(q.size());
            for (int t = 0; t < a.T; ++t) for (int hq = 0; hq < Hq; ++hq) {
                const int p = a.p0 + t, lo = a.window && p - a.window + 1 > 0 ? p - a.window + 1 : 0;
                for (int which = 0; which < 2; ++which) {
                    const double* K = which ? nullptr : kd.data(); const double* Vv = which ? nullptr : vd.data();
                    std::vector<double> s; double mx = -1e300, z = 0;
                    for (int j = lo; j <= p; ++j) { double d = 0; const size_t at = ((size_t) j * Hkv + hq / 8) * D;
                        for (int i = 0; i < D; ++i) d += (double) q[((size_t) t * Hq + hq) * D + i] * (K ? K[at + i] : k[at + i]);
                        s.push_back(d / sqrt(128.0)); mx = fmax(mx, s.back()); }
                    for (auto& e : s) z += e = exp(e - mx);
                    W& R = which ? r0 : r;
                    for (int j = lo; j <= p; ++j) { const size_t at = ((size_t) j * Hkv + hq / 8) * D;
                        for (int i = 0; i < D; ++i) R[((size_t) t * Hq + hq) * D + i] += s[j - lo] / z * (Vv ? Vv[at + i] : v[at + i]); }
                }
            }
            const V got = down(o, q.size());
            const double e = rel(got, r), e0 = rel(got, r0);
            const bool ok = e < 2e-5;
            bad += !ok;
            // the rows rounded to half (kv_store's) must give attn's values exactly
            if (f.kt == 0 && f.vt == 0 && !center) {
                void *kh = dev((size_t) Hkv * a.cap * 256), *vh = dev((size_t) Hkv * a.cap * 256); float* o2 = (float*) dev(q.size() * 4);
                for (int p = 0; p < N; p += 64) OK(ns_llm_ergo_kv_store(g, dk + (size_t) p * Hkv * D, Hkv * D, dv + (size_t) p * Hkv * D, Hkv * D, N - p < 64 ? N - p : 64, Hkv, D, a.cap, p, kh, vh));
                OK(ns_llm_ergo_attn(g, dq, kh, vh, a.T, Hq, Hkv, D, a.cap, a.p0, a.window, o2));
                const bool same = bytes(kh, kb.size()) == kb && bytes(vh, vb.size()) == vb, same_o = down(o2, q.size()) == got;
                if (!same || !same_o) { printf("  half: cache %s, attention %s ns_llm_ergo_kv_store / _attn's\n", same ? "same as" : "NOT", same_o ? "same as" : "NOT"); bad += !same; }
                for (void* p : {kh, vh, (void*) o2}) ns_free(g, p);
            }
            // a row alone gives the bits it gives among others
            int alone = 0;
            for (int t = 0; t < a.T; ++t) { OK(ns_llm_ergo_attn_q(g, f.kt, f.vt, dq + (size_t) t * Hq * D, kc, vc, 1, Hq, Hkv, D, a.cap, a.p0 + t, a.window, o));
                const V one = down(o, Hq * D); alone += memcmp(one.data(), &got[(size_t) t * Hq * D], Hq * D * 4) != 0; }
            bad += alone > 0;
            printf("  T %2d at %4d, %4d slots, window %3d: attention %.2e %s; rows' squared error keys %.2e values %.2e; codes differing %zu of %zu; "
                   "attention against unrounded rows %.2e%s\n", a.T, a.p0, a.cap, a.window, e, ok ? "ok" : "BAD", ek / nk, ev / nv, diff, all, e0, alone ? "; ROWS ALONE DIFFER" : "");
            for (void* p : {kc, vc, (void*) dk, (void*) dv, (void*) dq, (void*) o}) ns_free(g, p);
            if (mu) ns_free(g, mu);
        }
    }
    printf(bad ? "%d BAD\n" : "all ok\n", bad);
    return bad != 0;
}
