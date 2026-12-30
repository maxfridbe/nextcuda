// check.cpp: each kernel of glm.h on made-up data against its definition written plainly in double, and the rows of a pass
// against the same rows one at a time (the same bits). Prints the largest difference over the largest value; exits 1 when
// one is off. Needs a card and about 300 MB of it.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <vector>
#include "glm.h"
extern "C" {
int ns_gpu_open(int, ns_gpu**); int ns_alloc(ns_gpu*, size_t, void**); int ns_sync(ns_gpu*); int ns_free(ns_gpu*, void*);
int ns_copy_to(ns_gpu*, void*, const void*, size_t); int ns_copy_from(ns_gpu*, void*, const void*, size_t);
const char* ns_last_error(void);
int ns_nh_quantize(ns_gpu*, const float*, int64_t, int64_t, void*); size_t ns_nh_q8_1_bytes(int64_t, int64_t);
int ns_nh_mmvq(ns_gpu*, int, const void*, const void*, float*, int64_t, int64_t, int64_t);
int ns_nh_mmvq_ptrs(ns_gpu*, int, const void*, const int32_t*, const void*, float*, int64_t, int64_t, int64_t);
}
#define OK(c) do { if (c) { printf("FAILED %s: %s\n", #c, ns_last_error()); exit(1); } } while (0)
typedef std::vector<float> V;
static ns_gpu* g;
static int bad = 0;
static uint64_t r = 88172645463325252ull;
static uint32_t rnd() { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return (uint32_t) (r >> 32); }
static V rv(size_t n, float a = 1.f) { V v(n); for (auto& x : v) x = ((rnd() >> 8) / 8388608.f - 1.f) * a; return v; }
struct Dev {
    char* p = nullptr; size_t n;
    Dev(size_t bytes) : n(bytes) { OK(ns_alloc(g, bytes, (void**) &p)); }
    Dev(const V& v) : Dev(v.size() * 4) { OK(ns_copy_to(g, p, v.data(), n)); OK(ns_sync(g)); }
    Dev(const std::vector<int32_t>& v) : Dev(v.size() * 4) { OK(ns_copy_to(g, p, v.data(), n)); OK(ns_sync(g)); }
    Dev(const std::vector<uint16_t>& v) : Dev(v.size() * 2) { OK(ns_copy_to(g, p, v.data(), n)); OK(ns_sync(g)); }
    ~Dev() { ns_sync(g); ns_free(g, p); }
    Dev(const Dev&) = delete;
    float* f(size_t at = 0) { return (float*) p + at; }
    int32_t* i(size_t at = 0) { return (int32_t*) p + at; }
    V get() { V v(n / 4); OK(ns_copy_from(g, v.data(), p, n)); return v; }
};
static uint16_t to_half(float f) { _Float16 h = (_Float16) f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float half(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float) h; }
static std::vector<uint16_t> halves(V& v) { std::vector<uint16_t> h(v.size()); for (size_t i = 0; i < v.size(); ++i) { h[i] = to_half(v[i]); v[i] = half(h[i]); } return h; }
static void cmp(const char* what, const V& got, const std::vector<double>& want, double tol) {
    double m = 0, d = 0;
    for (size_t i = 0; i < want.size(); ++i) { m = std::max(m, std::fabs(want[i])); const double e = std::fabs(got[i] - want[i]); d = e > d || std::isnan(e) ? (std::isnan(e) ? 1e300 : e) : d; }
    const bool ok = d <= tol * m;
    printf("%-28s off by %.2e of %.3g  %s\n", what, d / m, m, ok ? "ok" : "WRONG"); bad += !ok;
}
static void same(const char* what, const float* a, const float* b, size_t n) { const bool ok = !memcmp(a, b, n * 4); if (!ok) printf("%-28s rows alone and together differ  WRONG\n", what); bad += !ok; }
static double sig(double x) { return 1 / (1 + std::exp(-x)); }

static void hc() {
    const int C = 4096, T = 5, it = 20; const double eps = 1e-5, he = 1e-6;
    V x = rv(T * 4 * C, 3), fn = rv(24 * 4 * C, .02f), sc = {0.7f, 1.3f, 2.1f}, base = rv(24), nw = rv(C);
    const auto fh = halves(fn);
    Dev dx(x), df(fh), ds(sc), db(base), dn(nw), no(T * C * 4), po(T * 16), co(T * 64), pt(T * ns_llm_glm5next_hc_part() * 4);
    OK(ns_llm_glm5next_hc_pre(g, dx.f(), df.p, ds.f(), db.f(), dn.f(), no.f(), po.f(), co.f(), pt.f(), T, C, eps, he, it));
    std::vector<double> wn(T * C), wp(T * 4), wc(T * 16), wo(T * 4 * C), wm(T * C);
    const V y = rv(T * C);
    for (int t = 0; t < T; ++t) {
        double ss = 0, m[24] = {}; const float* xr = &x[t * 4 * C];
        for (int c = 0; c < 4 * C; ++c) { ss += (double) xr[c] * xr[c]; for (int o = 0; o < 24; ++o) m[o] += (double) fn[o * 4 * C + c] * xr[c]; }
        for (auto& v : m) v /= std::sqrt(ss / (4 * C) + eps);
        double pre[4], c[4][4];  // c[src][dst]
        for (int i = 0; i < 4; ++i) { pre[i] = sig(m[i] * sc[0] + base[i]) + he; wp[t * 4 + i] = 2 * sig(m[4 + i] * sc[1] + base[4 + i]); }
        for (int s = 0; s < 4; ++s) { double q = 0; for (int d = 0; d < 4; ++d) q += c[s][d] = std::exp(m[8 + d + 4 * s] * sc[2] + base[8 + d + 4 * s]); for (int d = 0; d < 4; ++d) c[s][d] = c[s][d] / q + he; }
        const auto cols = [&] { for (int d = 0; d < 4; ++d) { double q = he; for (int s = 0; s < 4; ++s) q += c[s][d]; for (int s = 0; s < 4; ++s) c[s][d] /= q; } };
        const auto rows = [&] { for (int s = 0; s < 4; ++s) { double q = he; for (int d = 0; d < 4; ++d) q += c[s][d]; for (int d = 0; d < 4; ++d) c[s][d] /= q; } };
        cols(); for (int i = 1; i < it; ++i) { rows(); cols(); }
        for (int s = 0; s < 4; ++s) for (int d = 0; d < 4; ++d) wc[t * 16 + d + 4 * s] = c[s][d];
        ss = 0;
        for (int k = 0; k < C; ++k) { double v = 0, me = 0; for (int s = 0; s < 4; ++s) { v += pre[s] * xr[s * C + k]; me += xr[s * C + k]; } wn[t * C + k] = v; wm[t * C + k] = me / 4; ss += v * v; }
        for (int k = 0; k < C; ++k) {
            wn[t * C + k] *= nw[k] / std::sqrt(ss / C + eps);
            for (int d = 0; d < 4; ++d) { double v = wp[t * 4 + d] * y[t * C + k]; for (int s = 0; s < 4; ++s) v += c[s][d] * xr[s * C + k]; wo[(t * 4 + d) * C + k] = v; }
        }
    }
    const V n5 = no.get(), p5 = po.get(), c5 = co.get();
    cmp("hc_pre normed", n5, wn, 3e-6); cmp("hc_pre post", p5, wp, 2e-6); cmp("hc_pre comb", c5, wc, 5e-6);
    Dev dy(y), dout(T * 4 * C * 4), dm(T * C * 4);
    OK(ns_llm_glm5next_hc_post(g, dy.f(), dx.f(), po.f(), co.f(), dout.f(), T, C)); cmp("hc_post", dout.get(), wo, 3e-6);
    OK(ns_llm_glm5next_hc_mean(g, dx.f(), dm.f(), T, C)); cmp("hc_mean", dm.get(), wm, 1e-6);
    for (int t = 0; t < T; ++t) OK(ns_llm_glm5next_hc_pre(g, dx.f(t * 4 * C), df.p, ds.f(), db.f(), dn.f(), no.f(t * C), po.f(t * 4), co.f(t * 16), pt.f(), 1, C, eps, he, it));
    same("hc_pre", no.get().data(), n5.data(), n5.size()); same("hc_pre", co.get().data(), c5.data(), c5.size());
}

static void products() {
    const int T = 7, R = 300, C = 1536;
    V w = rv(R * C), x = rv(T * C), b = rv(128), s = rv(128), z = rv(T * 128, 5); const auto wh = halves(w);
    Dev dw(wh), dx(x), dy(T * R * 4), dz(z), ds(s), db(b), dl(T * 128 * 4);
    OK(ns_llm_glm5next_gemv_half(g, dw.p, dx.f(), dy.f(), T, R, C));
    std::vector<double> want(T * R), wl(T * 128);
    for (int t = 0; t < T; ++t) for (int i = 0; i < R; ++i) for (int c = 0; c < C; ++c) want[t * R + i] += (double) w[i * C + c] * x[t * C + c];
    const V all = dy.get(); cmp("gemv_half", all, want, 2e-6);
    for (int t = 0; t < T; ++t) OK(ns_llm_glm5next_gemv_half(g, dw.p, dx.f(t * C), dy.f(t * R), 1, R, C));
    same("gemv_half", dy.get().data(), all.data(), all.size());
    OK(ns_llm_glm5next_layer_norm(g, dz.f(), ds.f(), db.f(), dl.f(), T, 128, 1e-6f));
    for (int t = 0; t < T; ++t) {
        double m = 0, v = 0; for (int c = 0; c < 128; ++c) m += z[t * 128 + c] / 128.; for (int c = 0; c < 128; ++c) v += (z[t * 128 + c] - m) * (z[t * 128 + c] - m) / 128;
        for (int c = 0; c < 128; ++c) wl[t * 128 + c] = (z[t * 128 + c] - m) / std::sqrt(v + 1e-6) * s[c] + b[c];
    }
    cmp("layer_norm", dl.get(), wl, 2e-6);
}

static void kda() {
    const int T = 37, H = 64, D = H * 128, k = 4; const double eps = 1e-5;
    V x = rv(3 * T * D, 2), st = rv(3 * 3 * D, 2), w = rv(3 * D * k);
    Dev dx(x), ds(st), dw(w), dout(3 * T * D * 4), dst(3 * 3 * D * 4);
    OK(ns_llm_glm5next_conv(g, dx.f(), T, ds.f(), dw.f(), dout.f(), dst.f(), T, D, k));
    std::vector<double> wo(3 * T * D), ws(3 * 3 * D);
    for (int m = 0; m < 3; ++m) for (int c = 0; c < D; ++c) {
        const auto in = [&](int t) { return t >= 0 ? x[(m * T + t) * D + c] : st[(m * 3 + 3 + t) * D + c]; };
        for (int t = 0; t < T; ++t) { double s = 0; for (int j = 0; j < k; ++j) s += (double) in(t - 3 + j) * w[(m * D + c) * k + j]; wo[(m * T + t) * D + c] = s * sig(s); }
        for (int j = 0; j < 3; ++j) ws[(m * 3 + j) * D + c] = in(T - 3 + j);
    }
    const V conv = dout.get(), cst = dst.get(); cmp("conv", conv, wo, 1e-6); cmp("conv state", cst, ws, 0);
    {   // the first two rows, then the rest: the same rows, the same state
        Dev s2(3 * 3 * D * 4), s3(3 * 3 * D * 4), o2(3 * T * D * 4);
        OK(ns_llm_glm5next_conv(g, dx.f(), T, ds.f(), dw.f(), o2.f(), s2.f(), 2, D, k)); OK(ns_llm_glm5next_conv(g, dx.f(2 * D), T, s2.f(), dw.f(), o2.f(2 * D), s3.f(), T - 2, D, k));
        same("conv", o2.get().data(), conv.data(), conv.size()); same("conv state", s3.get().data(), cst.data(), cst.size());
    }
    V n = rv(T * D, 3); Dev dn(n); OK(ns_llm_glm5next_l2_norm(g, dn.f(), T * H, 128, 1e-6f));
    std::vector<double> wn(n.size());
    for (int i = 0; i < T * H; ++i) { double s = 1e-6; for (int c = 0; c < 128; ++c) s += (double) n[i * 128 + c] * n[i * 128 + c]; for (int c = 0; c < 128; ++c) wn[i * 128 + c] = n[i * 128 + c] / std::sqrt(s); }
    cmp("l2_norm", dn.get(), wn, 1e-6);
    V ga = rv(T * D, 4), bi = rv(D), A = rv(H, 2), be = rv(T * H, 3); Dev dg(ga), db(bi), dA(A), dbe(be);
    OK(ns_llm_glm5next_kda_gate(g, dg.f(), db.f(), dA.f(), dbe.f(), T, H, 128, -5.f));
    std::vector<double> wg(ga.size()), wb(be.size());
    for (size_t i = 0; i < ga.size(); ++i) { const int c = i % D; wg[i] = std::exp(-5 * sig(-(((double) ga[i] + bi[c]) * A[c / 128]))); }
    for (size_t i = 0; i < be.size(); ++i) wb[i] = sig(be[i]);
    const V dec = dg.get(), bet = dbe.get(); cmp("kda_gate", dec, wg, 2e-6); cmp("kda beta", bet, wb, 1e-6);
    V q = dn.get(), kk = rv(T * D, .1f), v = rv(T * D), S = rv(H * 128 * 128, .2f), gt = rv(T * D, 3), nw = rv(128);
    Dev dq(q), dk(kk), dv(v), dS(S), So(S.size() * 4), d_o(T * D * 4), dgt(gt), dnw(nw), dy(T * D * 4);
    OK(ns_llm_glm5next_kda_scan(g, dq.f(), dk.f(), dv.f(), dg.f(), dbe.f(), dS.f(), So.f(), d_o.f(), T, H));
    std::vector<double> sw(S.begin(), S.end()), ow(T * D), yw(T * D);
    for (int t = 0; t < T; ++t) for (int h = 0; h < H; ++h) for (int j = 0; j < 128; ++j) {
        const int at = (t * H + h) * 128; double d = 0, o = 0;
        for (int i = 0; i < 128; ++i) { double& s = sw[(h * 128 + i) * 128 + j]; s *= dec[at + i]; d += s * kk[at + i]; }
        for (int i = 0; i < 128; ++i) { double& s = sw[(h * 128 + i) * 128 + j]; s += kk[at + i] * bet[t * H + h] * (v[at + j] - d); o += s * q[at + i]; }
        ow[at + j] = o / std::sqrt(128.);
    }
    const V o1 = d_o.get(), s1 = So.get(); cmp("kda_scan", o1, ow, 3e-6); cmp("kda_scan state", s1, sw, 3e-6);
    {   // a row at a time, the state in place; and the state alone
        Dev s2(S), o2(T * D * 4), s3(S.size() * 4);
        for (int t = 0; t < T; ++t) OK(ns_llm_glm5next_kda_scan(g, dq.f(t * D), dk.f(t * D), dv.f(t * D), dg.f(t * D), dbe.f(t * H), s2.f(), s2.f(), o2.f(t * D), 1, H));
        same("kda_scan", o2.get().data(), o1.data(), o1.size()); same("kda_scan state", s2.get().data(), s1.data(), s1.size());
        OK(ns_llm_glm5next_kda_scan(g, dq.f(), dk.f(), dv.f(), dg.f(), dbe.f(), dS.f(), s3.f(), nullptr, T, H)); same("kda_scan state alone", s3.get().data(), s1.data(), s1.size());
    }
    OK(ns_llm_glm5next_kda_out(g, d_o.f(), dgt.f(), dnw.f(), dy.f(), T, H, 128, eps));
    for (int i = 0; i < T * H; ++i) { double s = 0; for (int c = 0; c < 128; ++c) s += (double) o1[i * 128 + c] * o1[i * 128 + c] / 128; for (int c = 0; c < 128; ++c) yw[i * 128 + c] = o1[i * 128 + c] / std::sqrt(s + eps) * nw[c] * sig(gt[i * 128 + c]); }
    cmp("kda_out", dy.get(), yw, 2e-6);
}

static void middle() {
    const int n = 10000; V a = rv(n, 15), u = rv(n, 15); Dev da(a), du(u), d(n * 4), h(n * 2);
    OK(ns_llm_glm5next_swiglu(g, da.f(), du.f(), d.f(), n, 10)); OK(ns_llm_glm5next_swiglu_half(g, da.f(), du.f(), h.p, n, 10));
    std::vector<double> w(n); for (int i = 0; i < n; ++i) { const double x = std::min(a[i], 10.f); w[i] = x * sig(x) * std::min(std::max(u[i], -10.f), 10.f); }
    cmp("swiglu", d.get(), w, 1e-6);
    std::vector<uint16_t> hv(n); OK(ns_copy_from(g, hv.data(), h.p, n * 2)); V hf(n); for (int i = 0; i < n; ++i) hf[i] = half(hv[i]);
    cmp("swiglu_half", hf, w, 6e-4);
}

// the cache's rows as the attention reads them
static V latents(Dev& c, int n) {
    std::vector<uint8_t> b(c.n); OK(ns_copy_from(g, b.data(), c.p, c.n)); V v(n * 512);
    for (int i = 0; i < n; ++i) { const uint8_t* r = &b[i * 544]; for (int e = 0; e < 512; ++e) { uint16_t h; memcpy(&h, r + e / 32 * 2, 2); v[i * 512 + e] = half(h) * (int8_t) r[32 + e]; } }
    return v;
}
static void attention() {
    const int N = 4000, H = 64, K = 512; const float scale = 1 / 16.f;
    V x = rv(N * 512); for (int i = 0; i < N; i += 7) x[i * 512 + 5] = 40; Dev dx(x), c(N * ns_llm_glm5next_latent_bytes());
    OK(ns_llm_glm5next_latent_put(g, dx.f(), c.p, N)); const V lat = latents(c, N);
    cmp("latent_put", lat, std::vector<double>(x.begin(), x.end()), 40 / 127. / 2 / 40 * 1.01);
    // T rows ending at position p: dense, then a selection, then a pass over both
    for (int mode = 0; mode < 3; ++mode) {
        const int T = 3, p0 = mode == 0 ? 1001 : mode == 1 ? N - T : 2049;
        V qa = rv(T * H * 512, 3); std::vector<int32_t> sel(T * K), cnt(T);
        for (int t = 0; t < T; ++t) {
            const int np = (p0 + t + 1) / 4; cnt[t] = mode == 0 || np <= K ? -1 : K;
            std::vector<int> o(np); std::iota(o.begin(), o.end(), 0); for (int i = 0; i < np; ++i) std::swap(o[i], o[rnd() % np]); std::sort(o.begin(), o.begin() + std::min(K, np));
            for (int i = 0; i < K && i < np; ++i) sel[t * K + i] = o[i];
        }
        Dev dq(qa), ds(sel), dc(cnt), u(T * H * 512 * 4);
        OK(ns_llm_glm5next_attend(g, dq.f(), c.p, u.f(), T, H, p0, scale, mode ? ds.i() : nullptr, mode ? dc.i() : nullptr, K));
        std::vector<double> w(T * H * 512);
        for (int t = 0; t < T; ++t) {
            const int p = p0 + t; std::vector<int> cells;
            if (cnt[t] < 0) for (int i = 0; i <= p; ++i) cells.push_back(i);
            else { for (int i = 0; i < cnt[t]; ++i) for (int m = 0; m < 4; ++m) cells.push_back(sel[t * K + i] * 4 + m); for (int i = (p + 1) / 4 * 4; i <= p; ++i) cells.push_back(i); }
            for (int h = 0; h < H; ++h) {
                std::vector<double> s; double mx = -1e300, sum = 0; const float* q = &qa[(t * H + h) * 512];
                for (int i : cells) { double d = 0; for (int e = 0; e < 512; ++e) d += (double) q[e] * lat[i * 512 + e]; s.push_back(d * scale); mx = std::max(mx, d * scale); }
                for (auto& v : s) sum += v = std::exp(v - mx);
                for (size_t i = 0; i < cells.size(); ++i) for (int e = 0; e < 512; ++e) w[(t * H + h) * 512 + e] += s[i] / sum * lat[cells[i] * 512 + e];
            }
        }
        const V all = u.get(); cmp(mode == 0 ? "attend, dense" : mode == 1 ? "attend, selected" : "attend, both", all, w, 1e-5);
        for (int t = 0; t < T; ++t) OK(ns_llm_glm5next_attend(g, dq.f(t * H * 512), c.p, u.f(t * H * 512), 1, H, p0 + t, scale, mode ? ds.i(t * K) : nullptr, mode ? dc.i(t) : nullptr, K));
        same("attend", u.get().data(), all.data(), all.size());
        OK(ns_llm_glm5next_attend_many(g, dq.f(), c.p, u.f(), T, H, p0, scale, mode ? ds.i() : nullptr, mode ? dc.i() : nullptr, K));
        cmp(mode == 0 ? "attend_many, dense" : mode == 1 ? "attend_many, selected" : "attend_many, both", u.get(), w, 2e-3);
    }
}

static void indexer() {
    const int N = 4099, D = 128, H = 32; V ik = rv(N * D), ig = rv(N * D, 2), ape = rv(4 * D); const auto ah = halves(ape);
    Dev dk(ik), dg(ig), da(ah), ring(8 * 2 * D * 4), ring2(8 * 2 * D * 4), p1(N / 4 * D * 4), p2(N / 4 * D * 4);
    std::vector<double> w(N / 4 * D);
    for (int j = 0; j < N / 4; ++j) for (int c = 0; c < D; ++c) { double s = 0, a = 0; for (int m = 0; m < 4; ++m) { const double e = std::exp((double) ig[(4 * j + m) * D + c] + ape[m * D + c]); s += e; a += e * ik[(4 * j + m) * D + c]; } w[j * D + c] = a / s; }
    for (int p = 0, n; p < N; p += n) {   // passes of changing lengths
        n = std::min<int>(N - p, 1 + rnd() % (p % 3 ? 5 : 600));
        OK(ns_llm_glm5next_idx_pool(g, ring.f(), dk.f(p * D), dg.f(p * D), da.p, p1.f(), p, n, D));
        // a pass taken back and run again finds the ring as it needs it (up to 5 rows)
        if (n <= 5) { OK(ns_llm_glm5next_idx_pool(g, ring.f(), dk.f(p * D), dg.f(p * D), da.p, p1.f(), p, 1, D)); n = 1; }
    }
    const V pooled = p1.get(); cmp("idx_pool", pooled, w, 2e-6);
    OK(ns_llm_glm5next_idx_pool(g, ring2.f(), dk.f(), dg.f(), da.p, p2.f(), 0, N, D)); same("idx_pool", p2.get().data(), pooled.data(), pooled.size());
    const int T = 6, p0 = N - T, n = N / 4, K = 512; V iq = rv(T * H * D), hw = rv(T * H); Dev dq(iq), dw(hw), sc(T * n * 4), sel(T * K * 4);
    OK(ns_llm_glm5next_idx_score(g, dq.f(), dw.f(), p1.f(), sc.f(), T, H, D, n, n, p0)); const V s = sc.get();
    std::vector<double> ws; V gs;
    for (int t = 0; t < T; ++t) for (int j = 0; j < n; ++j) {
        double v = 0; for (int h = 0; h < H; ++h) { double d = 0; for (int c = 0; c < D; ++c) d += (double) iq[(t * H + h) * D + c] * pooled[j * D + c]; v += std::max(d, 0.) * hw[t * H + h]; }
        if (j < (p0 + t + 1) / 4) ws.push_back(v), gs.push_back(s[t * n + j]); else if (s[t * n + j] != -INFINITY) printf("idx_score: an unseen pool has a score  WRONG\n"), ++bad;
    }
    cmp("idx_score", gs, ws, 2e-6);
    for (int ties = 0; ties < 2; ++ties) {
        V z = s; if (ties) for (auto& v : z) v = v == -INFINITY ? v : std::round(v); Dev dz(z);
        OK(ns_llm_glm5next_topk(g, dz.f(), sel.i(), T, n, n, K)); std::vector<int32_t> got(T * K); OK(ns_copy_from(g, got.data(), sel.p, sel.n));
        int wrong = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<int> o(n); std::iota(o.begin(), o.end(), 0); std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return z[t * n + a] > z[t * n + b]; });
            std::sort(o.begin(), o.begin() + K); for (int i = 0; i < K; ++i) wrong += got[t * K + i] != o[i];
        }
        printf("topk%s: %d places wrong  %s\n", ties ? " with ties" : "", wrong, wrong ? "WRONG" : "ok"); bad += wrong != 0;
    }
}

static void combine() {
    const int T = 3, C = 4096, E = 10; V y = rv(T * C), rows = rv(E * C), w = rv(E); std::vector<int32_t> tp = {0, 4, 4, 10}, e = {3, 1, 9, 0, 2, 4, 5, 6, 7, 8};
    Dev dy(y), dr(rows), dw(w), dt(tp), de(e); OK(ns_llm_glm5next_combine(g, dy.f(), dr.f(), dt.i(), de.i(), dw.f(), T, C));
    std::vector<double> x(y.begin(), y.end()); for (int t = 0; t < T; ++t) for (int j = tp[t]; j < tp[t + 1]; ++j) for (int c = 0; c < C; ++c) x[t * C + c] += (double) w[j] * rows[e[j] * C + c];
    cmp("combine", dy.get(), x, 1e-6);
}

static void router() {
    const int T = 77, R = 288, C = 4096;
    V w = rv(R * C, .02f), x = rv(T * C); Dev dw(w), dx(x), dy(T * R * 4);
    OK(ns_llm_glm5next_gemm_f32(g, dw.f(), dx.f(), dy.f(), T, R, C));
    std::vector<double> y(T * R);
    for (int t = 0; t < T; ++t) for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) y[t * R + r] += (double) w[r * C + c] * x[t * C + c];
    cmp("gemm_f32", dy.get(), y, 1e-6);
    const int H = 6, N = 70, In = 256, Out = 96;
    V v = rv(H * Out * In, .05f), z = rv(N * H * In); for (float& q : z) q = std::round(q * 128) / 128;
    const auto vh = halves(v), zh = halves(z); Dev dv(vh), dz(zh), du(N * H * Out * 4);
    OK(ns_llm_glm5next_heads(g, dv.p, dz.p, du.f(), N, H, Out, In));
    std::vector<double> u(N * H * Out);
    for (int t = 0; t < N; ++t) for (int h = 0; h < H; ++h) for (int r = 0; r < Out; ++r) for (int c = 0; c < In; ++c) u[(t * H + h) * Out + r] += (double) v[(h * Out + r) * In + c] * z[(t * H + h) * In + c];
    cmp("heads", du.get(), u, 1e-6);
}

// glm_mv.cu against nemotronh's products on made-up blocks: the same bits, a column alone (one) or beside others, and the heads
static void mv() {
    struct S { int type, in, out; } shapes[] = {{8, 4096, 1100}, {8, 1536, 2050}, {8, 128, 700}, {8, 8192, 300}, {12, 4096, 900}, {12, 1024, 3000}};
    for (const S& sh : shapes) {
        const int bk = sh.type == 8 ? 32 : 256, by = sh.type == 8 ? 34 : 144, nb = sh.in / bk;
        std::vector<uint8_t> wb((size_t) sh.out * nb * by);
        for (auto& b : wb) b = (uint8_t) rnd();
        for (size_t k = 0; k < (size_t) sh.out * nb; ++k)
            for (int h = 0; h < (sh.type == 8 ? 1 : 2); ++h) { const uint16_t u = to_half(((rnd() >> 8) / 8388608.f - 1.f) * .01f); memcpy(&wb[k * by + 2 * h], &u, 2); }
        Dev dw(wb.size()); OK(ns_copy_to(g, dw.p, wb.data(), wb.size()));
        const int T = 8; V x = rv((size_t) T * sh.in, 2.f); Dev dx(x), dq(ns_nh_q8_1_bytes(sh.in, T)), da((size_t) T * sh.out * 4), db((size_t) T * sh.out * 4);
        OK(ns_nh_quantize(g, dx.f(), T, sh.in, dq.p));
        const size_t qrow = ns_nh_q8_1_bytes(sh.in, 1);
        char what[64];
        for (int nc = 1; nc <= T; ++nc) {
            // one: each column the bits of nemotronh's product of that column alone
            for (int c = 0; c < nc; ++c) OK(ns_nh_mmvq(g, sh.type, dw.p, dq.p + c * qrow, da.f((size_t) c * sh.out), sh.in, sh.out, 1));
            OK(ns_llm_glm5next_mv(g, sh.type, dw.p, dq.p, db.f(), sh.in, sh.out, nc, 1));
            V a = da.get(), b = db.get();
            snprintf(what, sizeof what, "mv %d %dx%d, %d one", sh.type, sh.out, sh.in, nc); same(what, a.data(), b.data(), (size_t) nc * sh.out);
            // and of nemotronh's product of all of them together
            OK(ns_nh_mmvq(g, sh.type, dw.p, dq.p, da.f(), sh.in, sh.out, nc));
            OK(ns_llm_glm5next_mv(g, sh.type, dw.p, dq.p, db.f(), sh.in, sh.out, nc, 0));
            a = da.get(); b = db.get();
            snprintf(what, sizeof what, "mv %d %dx%d, %d together", sh.type, sh.out, sh.in, nc); same(what, a.data(), b.data(), (size_t) nc * sh.out);
        }
    }
    // the heads: 64 of k_b (256 -> 512) and v_b (512 -> 256), x rows by an index
    for (int kind = 0; kind < 2; ++kind) {
        const int in = kind ? 512 : 256, out = kind ? 256 : 512, E = 64, rb = in / 32 * 34;
        std::vector<uint8_t> wb((size_t) E * out * rb);
        for (auto& b : wb) b = (uint8_t) rnd();
        for (size_t k = 0; k < wb.size() / 34; ++k) { const uint16_t u = to_half(((rnd() >> 8) / 8388608.f - 1.f) * .01f); memcpy(&wb[k * 34], &u, 2); }
        Dev dw(wb.size()); OK(ns_copy_to(g, dw.p, wb.data(), wb.size()));
        std::vector<uint64_t> ptr(E); std::vector<int32_t> xr(E);
        for (int e = 0; e < E; ++e) { ptr[e] = (uint64_t) (dw.p + (size_t) ((e * 37) % E) * out * rb); xr[e] = (e * 11) % E; }
        Dev dp(ptr.size() * 8); OK(ns_copy_to(g, dp.p, ptr.data(), ptr.size() * 8));
        Dev di(xr); V x = rv((size_t) E * in, 2.f); Dev dx(x), dq(ns_nh_q8_1_bytes(in, E)), da((size_t) E * out * 4), db((size_t) E * out * 4);
        OK(ns_nh_quantize(g, dx.f(), E, in, dq.p));
        OK(ns_nh_mmvq_ptrs(g, 8, dp.p, di.i(), dq.p, da.f(), in, out, E));
        OK(ns_llm_glm5next_mv_ptrs(g, 8, dp.p, di.i(), dq.p, db.f(), in, out, E));
        const V a = da.get(), b = db.get();
        same(kind ? "mv_ptrs v_b" : "mv_ptrs k_b", a.data(), b.data(), a.size());
    }
    printf("%-28s %s\n", "mv, mv_ptrs", bad ? "" : "the same bits");
}

int main() {
    OK(ns_gpu_open(0, &g));
    hc(); router(); products(); kda(); middle(); attention(); indexer(); combine(); mv();
    printf(bad ? "%d checks FAILED\n" : "all ok\n", bad);
    return bad != 0;
}
