// check.cpp: the deepseek41 kernels (ds41.h) against references, on the GPU.
//  1. The weights: each row type's expansion against ggml's own dequantize_row_* (ggml-quants.c of llama.cpp, built
//     with -ffp-contract=off: each operation rounded as written), bit for bit - on real blocks from the model's files
//     (the first rows and a middle expert's, wherever a tensor's bytes are already on the disk: the files may still be
//     downloading) and on made-up blocks of every type. Then the decode products (1, 3 and 8 columns; the experts'
//     pointer form) against the host's sums in double of ggml's values, and a column's bits the same in every form.
//  2. The other kernels on made-up data against their definitions written plainly in double (float where the definition
//     is ggml's float arithmetic: the rope).
// Prints a line a check; exits 1 when one is off. Needs a card and a few hundred MB of it.
//   check [GGUF ...]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "ds41.h"
extern "C" {
int ns_gpu_open(int, ns_gpu**);
int ns_alloc(ns_gpu*, size_t, void**);
int ns_sync(ns_gpu*);
int ns_free(ns_gpu*, void*);
int ns_copy_to(ns_gpu*, void*, const void*, size_t);
int ns_copy_from(ns_gpu*, void*, const void*, size_t);
const char* ns_last_error(void);
// ggml-quants.c
void dequantize_row_q8_0(const void*, float*, int64_t);
void dequantize_row_q2_K(const void*, float*, int64_t);
void dequantize_row_q3_K(const void*, float*, int64_t);
void dequantize_row_q5_K(const void*, float*, int64_t);
void dequantize_row_q6_K(const void*, float*, int64_t);
void dequantize_row_iq2_xxs(const void*, float*, int64_t);
void dequantize_row_iq2_xs(const void*, float*, int64_t);
void dequantize_row_iq2_s(const void*, float*, int64_t);
void dequantize_row_iq3_xxs(const void*, float*, int64_t);
void dequantize_row_iq3_s(const void*, float*, int64_t);
void dequantize_row_iq1_s(const void*, float*, int64_t);
void dequantize_row_iq1_m(const void*, float*, int64_t);
void dequantize_row_mxfp4(const void*, float*, int64_t);
}

#define OK(c) do { if (c) { printf("FAILED %s: %s\n", #c, ns_last_error()); exit(1); } } while (0)
typedef std::vector<float> V;
static ns_gpu* g;
static int bad = 0;
static uint64_t rs = 88172645463325252ull;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t) (rs >> 32); }
static float rf(float a = 1.f) { return ((rnd() >> 8) / 8388608.f - 1.f) * a; }
static V rv(size_t n, float a = 1.f) { V v(n); for (auto& x : v) x = rf(a); return v; }

struct Dev {
    char* p = nullptr;
    size_t n;
    explicit Dev(size_t bytes) : n(bytes) { OK(ns_alloc(g, bytes ? bytes : 4, (void**) &p)); }
    explicit Dev(const V& v) : Dev(v.size() * 4) { put(v.data()); }
    explicit Dev(const std::vector<int32_t>& v) : Dev(v.size() * 4) { put(v.data()); }
    explicit Dev(const std::vector<uint8_t>& v) : Dev(v.size()) { put(v.data()); }
    ~Dev() { ns_sync(g); ns_free(g, p); }
    Dev(const Dev&) = delete;
    void put(const void* h) { OK(ns_copy_to(g, p, h, n)); OK(ns_sync(g)); }
    float* f(size_t at = 0) { return (float*) p + at; }
    int32_t* i(size_t at = 0) { return (int32_t*) p + at; }
    V get() { V v(n / 4); OK(ns_sync(g)); OK(ns_copy_from(g, v.data(), p, n)); return v; }
    std::vector<int32_t> geti() { std::vector<int32_t> v(n / 4); OK(ns_sync(g)); OK(ns_copy_from(g, v.data(), p, n)); return v; }
};

// largest difference over the largest reference value
static void cmp(const char* what, const V& got, const std::vector<double>& want, double tol) {
    double md = 0, mv = 1e-30;
    size_t at = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = std::fabs((double) got[i] - want[i]);
        if (!(d <= md)) { md = d; at = i; }
        mv = std::max(mv, std::fabs(want[i]));
    }
    const double r = md / mv;
    const bool ok = r <= tol;
    if (!ok) ++bad;
    printf("%-44s %s  max err %.2e of %.2e (rel %.2e, tol %.0e)%s\n", what, ok ? "ok  " : "BAD ", md, mv, r, tol,
           ok ? "" : (" at " + std::to_string(at) + ": " + std::to_string(got[at]) + " vs " + std::to_string(want[at])).c_str());
}

// ---- 1. the weights

struct Type { int code; const char* name; int sb; void (*deq)(const void*, float*, int64_t); };
static const Type TYPES[] = {
    {8, "Q8_0", 8 * 34, dequantize_row_q8_0},      {10, "Q2_K", 84, dequantize_row_q2_K},         {11, "Q3_K", 110, dequantize_row_q3_K},
    {13, "Q5_K", 176, dequantize_row_q5_K},        {14, "Q6_K", 210, dequantize_row_q6_K},        {16, "IQ2_XXS", 66, dequantize_row_iq2_xxs},
    {17, "IQ2_XS", 74, dequantize_row_iq2_xs},     {18, "IQ3_XXS", 98, dequantize_row_iq3_xxs},   {19, "IQ1_S", 50, dequantize_row_iq1_s},
    {21, "IQ3_S", 110, dequantize_row_iq3_s},      {22, "IQ2_S", 82, dequantize_row_iq2_s},       {29, "IQ1_M", 56, dequantize_row_iq1_m},
    {30, "BF16", 512, nullptr},                    {39, "MXFP4", 8 * 17, dequantize_row_mxfp4},   {0, "F32", 1024, nullptr},
};
static const Type* type_of(int code) { for (auto& t : TYPES) if (t.code == code) return &t; return nullptr; }

// the host reference of n values: ggml's, or the definitions of BF16 / F32
static V host_deq(const Type& t, const uint8_t* raw, int64_t n) {
    V out(n);
    if (t.deq) t.deq(raw, out.data(), n);
    else if (t.code == 30) for (int64_t i = 0; i < n; ++i) { uint32_t u = (uint32_t) (raw[2 * i] | raw[2 * i + 1] << 8) << 16; memcpy(&out[i], &u, 4); }
    else memcpy(out.data(), raw, n * 4);
    return out;
}

// a GGUF's tensors, read from its header alone (a file still downloading is fine: what is on the disk so far)
struct Tensor { std::string name; int type; int64_t ne[4]; int nd; uint64_t off; std::string path; uint64_t have; };
static std::vector<Tensor> read_gguf(const char* path) {
    std::vector<Tensor> r;
    const int fd = open(path, O_RDONLY);
    if (fd < 0) { printf("%s: cannot open\n", path); return r; }
    struct stat st; fstat(fd, &st);
    std::vector<uint8_t> b(64 << 20);
    b.resize(std::max<ssize_t>(0, pread(fd, b.data(), b.size(), 0)));
    close(fd);
    size_t a = 8;
    auto need = [&](size_t n) { if (a + n > b.size()) throw 1; };
    auto u32 = [&] { need(4); uint32_t v; memcpy(&v, &b[a], 4); a += 4; return v; };
    auto u64 = [&] { need(8); uint64_t v; memcpy(&v, &b[a], 8); a += 8; return v; };
    auto str = [&] { size_t l = u64(); need(l); std::string s((char*) &b[a], l); a += l; return s; };
    try {
        if (b.size() < 24 || memcmp(b.data(), "GGUF", 4)) throw 1;
        const uint64_t nt = (a = 8, u64()), nk = u64();
        static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        uint64_t align = 32;
        for (uint64_t i = 0; i < nk; ++i) {
            const std::string k = str();
            const uint32_t ty = u32();
            if (ty == 8) str();
            else if (ty == 9) { const uint32_t e = u32(); const uint64_t n = u64(); for (uint64_t j = 0; j < n; ++j) { if (e == 8) str(); else { need(sz[e]); a += sz[e]; } } }
            else { need(sz[ty]); if (k == "general.alignment") { uint32_t v; memcpy(&v, &b[a], 4); align = v; } a += sz[ty]; }
        }
        for (uint64_t i = 0; i < nt; ++i) {
            Tensor t{str(), 0, {1, 1, 1, 1}, 0, 0, path, (uint64_t) st.st_size};
            t.nd = (int) u32();
            for (int d = 0; d < t.nd; ++d) t.ne[d] = (int64_t) u64();
            t.type = (int) u32();
            t.off = u64();
            r.push_back(t);
        }
        const uint64_t base = (a + align - 1) / align * align;
        for (auto& t : r) t.off += base;
    } catch (int) {
        printf("%s: header not readable\n", path);
    }
    return r;
}

static bool expand_and_products(const Type& t, const std::vector<uint8_t>& raw, int64_t rows, int64_t cols, const std::string& what) {
    const int64_t n = rows * cols;
    const V ref = host_deq(t, raw.data(), n);
    bool finite = true;
    for (float v : ref) finite &= std::isfinite(v);
    Dev w(raw), out(n * 4), out16(n * 2);
    OK(ns_llm_deepseek41_dequant(g, t.code, w.p, rows, cols, out.p, 0));
    OK(ns_llm_deepseek41_dequant(g, t.code, w.p, rows, cols, out16.p, 1));
    const V mine = out.get();
    int64_t diff = 0;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t a, b;
        memcpy(&a, &mine[i], 4); memcpy(&b, &ref[i], 4);
        diff += a != b;
    }
    std::vector<uint16_t> h(n);
    OK(ns_copy_from(g, h.data(), out16.p, n * 2));
    int64_t d16 = 0;
    for (int64_t i = 0; i < n; ++i) {
        _Float16 x = (_Float16) ref[i];
        uint16_t u; memcpy(&u, &x, 2);
        d16 += u != h[i];
    }
    if (diff || d16) ++bad;
    // the products: x [8][cols]; y against the host's double sums of ggml's values
    const V x = rv(8 * cols);
    Dev xd(x), y8(8 * rows * 4), y3(3 * rows * 4), y1(rows * 4);
    OK(ns_llm_deepseek41_mv(g, t.code, w.p, xd.f(), cols, y8.f(), rows, rows, cols, 8));
    OK(ns_llm_deepseek41_mv(g, t.code, w.p, xd.f(), cols, y3.f(), rows, rows, cols, 3));
    OK(ns_llm_deepseek41_mv(g, t.code, w.p, xd.f(), cols, y1.f(), rows, rows, cols, 1));
    // the experts' form: 3 entries on the same matrix, x rows 2, 0, 1
    std::vector<uint64_t> ptrs = {(uint64_t) (uintptr_t) w.p, (uint64_t) (uintptr_t) w.p, (uint64_t) (uintptr_t) w.p};
    Dev pd(ptrs.size() * 8), xr(std::vector<int32_t>{2, 0, 1}), yp(3 * rows * 4);
    pd.put(ptrs.data());
    OK(ns_llm_deepseek41_mv_ptrs(g, t.code, pd.p, xr.i(), xd.f(), yp.f(), rows, cols, 3));
    const V a8 = y8.get(), a3 = y3.get(), a1 = y1.get(), ap = yp.get();
    double worst = 0;
    for (int c = 0; c < 8; ++c)
        for (int64_t r = 0; r < rows; ++r) {
            double s = 0, m = 0;
            for (int64_t k = 0; k < cols; ++k) { const double p = (double) ref[r * cols + k] * x[c * cols + k]; s += p; m += std::fabs(p); }
            worst = std::max(worst, std::fabs(a8[c * rows + r] - s) / std::max(m, 1e-30));
        }
    bool same = true;
    for (int64_t r = 0; r < rows; ++r) {
        same &= !memcmp(&a8[r], &a1[r], 4) && !memcmp(&a3[r], &a1[r], 4) && !memcmp(&a8[2 * rows + r], &a3[2 * rows + r], 4);
        same &= !memcmp(&ap[r], &a8[2 * rows + r], 4) && !memcmp(&ap[rows + r], &a8[r], 4) && !memcmp(&ap[2 * rows + r], &a8[rows + r], 4);
    }
    const bool ok = !diff && !d16 && worst < 2e-6 && same && finite;
    if (!ok && !diff && !d16) ++bad;
    printf("%-8s %-44s %5lld x %-5lld expand %s, half %s; products rel err %.1e, %s%s\n", t.name, what.c_str(), (long long) rows, (long long) cols,
           diff ? (std::to_string(diff) + " differ").c_str() : "exact", d16 ? (std::to_string(d16) + " differ").c_str() : "exact", worst,
           same ? "1/3/8 columns and experts the same bits" : "COLUMNS DIFFER", finite ? "" : " (non-finite values)");
    return ok;
}

// made-up blocks: random bytes, the f16 scales set to sane values (a NaN / inf scale is no test of a decoder)
static std::vector<uint8_t> made_up(const Type& t, int64_t blocks) {
    std::vector<uint8_t> b(blocks * t.sb);
    for (auto& x : b) x = (uint8_t) rnd();
    auto half = [&](uint8_t* p) {
        const _Float16 h = (_Float16) (rf(1.f) * 0.01f);
        memcpy(p, &h, 2);
    };
    for (int64_t i = 0; i < blocks; ++i) {
        uint8_t* p = &b[i * t.sb];
        switch (t.code) {
            case 8: for (int k = 0; k < 8; ++k) half(p + 34 * k); break;
            case 10: half(p + 80); half(p + 82); break;
            case 11: half(p + 108); break;
            case 13: half(p); half(p + 2); break;
            case 14: half(p + 208); break;
            case 16: case 17: case 18: case 19: case 21: case 22: half(p); break;
            case 29: { // the f16 is the top nibbles of four u16: an exponent below 31, small
                p[48 + 7] = (uint8_t) ((p[48 + 7] & 0x0f) | ((rnd() & 1) << 7) | 0x10);   // sign, exponent bits 4..2 = 001
                p[48 + 5] = (uint8_t) ((p[48 + 5] & 0x0f) | ((rnd() & 3) << 6));          // exponent bits 1..0, mantissa 9..8
                break;
            }
            case 30: for (int k = 0; k < 256; ++k) p[2 * k + 1] = (uint8_t) ((p[2 * k + 1] & 0x80) | (0x3c + (rnd() & 3))); break;
            case 39: for (int k = 0; k < 8; ++k) p[17 * k] = (uint8_t) (110 + (rnd() & 31)); break;
            case 0: for (int k = 0; k < 256; ++k) { const float f = rf(); memcpy(p + 4 * k, &f, 4); } break;
        }
    }
    return b;
}

static void weights(const std::vector<std::string>& files) {
    std::vector<Tensor> all;
    for (auto& f : files) { auto v = read_gguf(f.c_str()); all.insert(all.end(), v.begin(), v.end()); }
    std::map<int, int> real;
    for (auto& t : TYPES) {
        // real blocks: up to 3 tensors of the type, the first 64 rows and (an expert stack) expert 192's
        for (auto& x : all) {
            if (x.type != t.code || x.nd < 2 || real[t.code] >= 3 || x.ne[0] % 256) continue;
            const int64_t cols = x.ne[0], rb = cols / 256 * t.sb, nrows = x.ne[1];
            for (int64_t e : {(int64_t) 0, x.nd >= 3 ? x.ne[2] / 2 : (int64_t) -1}) {
                if (e < 0) continue;
                const int64_t rows = std::min<int64_t>(64, nrows);
                const uint64_t at = x.off + (uint64_t) (e * nrows) * rb;
                if (at + rows * rb > x.have) continue;
                std::vector<uint8_t> raw(rows * rb);
                const int fd = open(x.path.c_str(), O_RDONLY);
                const ssize_t got = pread(fd, raw.data(), raw.size(), at);
                close(fd);
                if (got != (ssize_t) raw.size()) continue;
                expand_and_products(t, raw, rows, cols, x.name + (e ? "[expert " + std::to_string(e) + "]" : ""));
                ++real[t.code];
            }
        }
        // made-up blocks: 24 rows of 1024 values
        expand_and_products(t, made_up(t, 24 * 4), 24, 1024, "(made-up blocks)");
    }
    printf("real blocks checked:");
    for (auto& t : TYPES) printf(" %s %d", t.name, real[t.code]);
    printf("\n");
}

// ---- 2. the other kernels

static double sigm(double x) { return 1 / (1 + std::exp(-x)); }

static void norms_and_sums() {
    const int64_t T = 3, C = 5120;
    const V x = rv(T * C, 3.f), w = rv(C);
    Dev xd(x), wd(w), y(T * C * 4);
    OK(ns_llm_deepseek41_rms_norm(g, xd.f(), C, wd.f(), y.f(), C, T, C, 1e-20f));
    std::vector<double> want(T * C), want2(T * C);
    for (int64_t t = 0; t < T; ++t) {
        double s = 0;
        for (int64_t c = 0; c < C; ++c) s += (double) x[t * C + c] * x[t * C + c];
        const double inv = 1 / std::sqrt(s / C + 1e-20);
        for (int64_t c = 0; c < C; ++c) { want[t * C + c] = x[t * C + c] * inv * w[c]; want2[t * C + c] = x[t * C + c] * inv; }
    }
    cmp("rms_norm (weight, eps 1e-20)", y.get(), want, 1e-6);
    OK(ns_llm_deepseek41_rms_norm(g, xd.f(), C, nullptr, y.f(), C, T, C, 1e-20f));
    cmp("rms_norm (no weight)", y.get(), want2, 1e-6);
    // swiglu with the clamp at 10
    const int64_t n = 4096;
    const V ga = rv(n, 30.f), up = rv(n, 30.f);
    Dev gd(ga), ud(up), od(n * 4);
    OK(ns_llm_deepseek41_swiglu(g, gd.f(), ud.f(), od.f(), n, 10.f));
    std::vector<double> sw(n);
    for (int64_t i = 0; i < n; ++i) { const double a = std::min<double>(ga[i], 10), u = std::clamp<double>(up[i], -10, 10); sw[i] = a * sigm(a) * u; }
    cmp("swiglu (clamp 10)", od.get(), sw, 1e-6);
    // combine 6 experts' rows
    const int64_t K = 6;
    const V d = rv(T * K * C), wt = rv(T * K);
    Dev dd(d), wd2(wt), yd(T * C * 4);
    OK(ns_llm_deepseek41_combine(g, dd.f(), wd2.f(), yd.f(), T, K, C));
    std::vector<double> cw(T * C, 0);
    for (int64_t t = 0; t < T; ++t) for (int64_t k = 0; k < K; ++k) for (int64_t c = 0; c < C; ++c) cw[t * C + c] += (double) wt[t * K + k] * d[(t * K + k) * C + c];
    cmp("combine (6 experts)", yd.get(), cw, 1e-6);
}

static void hyper() {
    const int64_t T = 3, C = 5120, n = 4 * C;
    const V x = rv(T * n, 2.f), fn = rv(24 * n, 0.02f), scale = {0.7f, 1.3f, 2.1f}, base = rv(24);
    Dev xd(x), fd(fn), sd(scale), bd(base), pre(T * 16), post(T * 16), comb(T * 64), part(T * ns_llm_deepseek41_hc_part() * 4);
    const float eps = 1e-20f, hce = 1e-6f;
    OK(ns_llm_deepseek41_hc_mix(g, xd.f(), fd.f(), sd.f(), bd.f(), pre.f(), post.f(), comb.f(), part.f(), T, C, eps, hce, 20));
    std::vector<double> wpre(T * 4), wpost(T * 4), wcomb(T * 16);
    for (int64_t t = 0; t < T; ++t) {
        double ss = 0;
        for (int64_t c = 0; c < n; ++c) ss += (double) x[t * n + c] * x[t * n + c];
        const double inv = 1 / std::sqrt(ss / n + eps);
        double m[24];
        for (int o = 0; o < 24; ++o) { double s = 0; for (int64_t c = 0; c < n; ++c) s += (double) fn[o * n + c] * x[t * n + c] * inv; m[o] = s; }
        for (int h = 0; h < 4; ++h) { wpre[t * 4 + h] = sigm(m[h] * scale[0] + base[h]) + hce; wpost[t * 4 + h] = 2 * sigm(m[4 + h] * scale[1] + base[4 + h]); }
        double cm[4][4];   // [s][d]
        for (int s = 0; s < 4; ++s) {
            double mx = -1e300;
            for (int d = 0; d < 4; ++d) { cm[s][d] = m[8 + 4 * s + d] * scale[2] + base[8 + 4 * s + d]; mx = std::max(mx, cm[s][d]); }
            double z = 0;
            for (int d = 0; d < 4; ++d) { cm[s][d] = std::exp(cm[s][d] - mx); z += cm[s][d]; }
            for (int d = 0; d < 4; ++d) cm[s][d] = cm[s][d] / z + hce;
        }
        auto cols = [&] { for (int d = 0; d < 4; ++d) { double z = 0; for (int s = 0; s < 4; ++s) z += cm[s][d]; for (int s = 0; s < 4; ++s) cm[s][d] /= z + hce; } };
        auto rws = [&] { for (int s = 0; s < 4; ++s) { double z = 0; for (int d = 0; d < 4; ++d) z += cm[s][d]; for (int d = 0; d < 4; ++d) cm[s][d] /= z + hce; } };
        cols();
        for (int k = 1; k < 20; ++k) { rws(); cols(); }
        for (int s = 0; s < 4; ++s) for (int d = 0; d < 4; ++d) wcomb[t * 16 + d + 4 * s] = cm[s][d];
    }
    V gp = pre.get(), gq = post.get(), gc = comb.get();
    gp.resize(T * 4); gq.resize(T * 4); gc.resize(T * 16);
    cmp("hc_mix pre", gp, wpre, 1e-5);
    cmp("hc_mix post", gq, wpost, 1e-5);
    cmp("hc_mix comb (Sinkhorn 20)", gc, wcomb, 1e-5);
    // pre, post, mean
    const V w = rv(T * 4), y = rv(T * C), pst = rv(T * 4), cb = rv(T * 16);
    Dev wd(w), yd(y), pd(pst), cd(cb), o1(T * C * 4), o2(T * n * 4), o3(T * C * 4), o4(T * C * 4);
    OK(ns_llm_deepseek41_hc_pre(g, xd.f(), wd.f(), o1.f(), T, C));
    OK(ns_llm_deepseek41_hc_pre(g, xd.f(), nullptr, o4.f(), T, C));
    OK(ns_llm_deepseek41_hc_post(g, yd.f(), xd.f(), pd.f(), cd.f(), o2.f(), T, C));
    OK(ns_llm_deepseek41_hc_mean(g, xd.f(), o3.f(), T, C));
    std::vector<double> a(T * C), b(T * n), c(T * C), d0(T * C);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t k = 0; k < C; ++k) {
            double s = 0, mn = 0;
            for (int h = 0; h < 4; ++h) { s += (double) w[t * 4 + h] * x[t * n + h * C + k]; mn += x[t * n + h * C + k]; }
            a[t * C + k] = s; c[t * C + k] = mn / 4; d0[t * C + k] = x[t * n + k];
            for (int dd = 0; dd < 4; ++dd) {
                double v = (double) pst[t * 4 + dd] * y[t * C + k];
                for (int s2 = 0; s2 < 4; ++s2) v += (double) cb[t * 16 + dd + 4 * s2] * x[t * n + s2 * C + k];
                b[t * n + dd * C + k] = v;
            }
        }
    cmp("hc_pre", o1.get(), a, 1e-6);
    cmp("hc_pre (stream 0)", o4.get(), d0, 0);
    cmp("hc_post", o2.get(), b, 1e-6);
    cmp("hc_mean", o3.get(), c, 1e-6);
}

// ggml-cpu's rope cache and rotation, float as there
static void host_rope(float* x, int64_t rs, int64_t T, int64_t H, int64_t hs, int64_t off, int64_t nd, int64_t pos0, int64_t pstep, float ts, float fs, float ef,
                      float c0, float c1, float ms, float sign) {
    for (int64_t t = 0; t < T; ++t) {
        float theta = (float) (pos0 + t * pstep);
        for (int64_t i0 = 0; i0 < nd; i0 += 2) {
            const float ti = fs * theta;
            float th = ti, m = ms;
            if (ef != 0.0f) {
                const float y = (float) (i0 / 2 - c0) / std::max(0.001f, c1 - c0);
                const float rm = (1 - std::min(1.f, std::max(0.f, y))) * ef;
                th = ti * (1 - rm) + theta * rm;
                m *= 1.0f + 0.1f * logf(1.0f / fs);
            }
            const float c = cosf(th) * m, s = sinf(th) * m * sign;
            for (int64_t h = 0; h < H; ++h) {
                float* v = x + t * rs + h * hs + off + i0;
                const float a = v[0], b = v[1];
                v[0] = a * c - b * s;
                v[1] = a * s + b * c;
            }
            theta *= ts;
        }
    }
}

static void rope() {
    // q's 64 heads of 512, the last 64 dims; both of the model's parameter sets (plain base 1e4; YaRN base 1.6e5 x16)
    const int64_t T = 4, H = 64, D = 512;
    for (int yarn = 0; yarn < 2; ++yarn) {
        const float base = yarn ? 160000.f : 10000.f, ts = powf(base, -2.0f / 64), fs = yarn ? 1.f / 16 : 1.f, ef = yarn ? 1.f : 0.f;
        const float c0 = yarn ? 15.f : 0.f, c1 = yarn ? 25.f : 0.f, ms = yarn ? 1.f / (1.f + 0.1f * logf(16.f)) : 1.f;
        const V x = rv(T * H * D);
        V want = x;
        host_rope(want.data(), H * D, T, H, D, D - 64, 64, 70001, 1, ts, fs, ef, c0, c1, ms, 1.f);
        Dev xd(x);
        OK(ns_llm_deepseek41_rope(g, xd.f(), H * D, T, H, D, D - 64, 64, 70001, 1, ts, fs, ef, c0, c1, ms, 0));
        const V got = xd.get();
        cmp(yarn ? "rope (YaRN, pos 70001..)" : "rope (plain, pos 70001..)", got, std::vector<double>(want.begin(), want.end()), 2e-6);
        OK(ns_llm_deepseek41_rope(g, xd.f(), H * D, T, H, D, D - 64, 64, 70001, 1, ts, fs, ef, c0, c1, ms, 1));
        cmp(yarn ? "rope then back (YaRN): the input" : "rope then back (plain): the input", xd.get(), std::vector<double>(x.begin(), x.end()), 2e-6);
    }
}

static void attention() {
    // the raw window over a ring, then 512 picked compressed rows (some not yet visible), 64 heads of 512 with sinks
    const int64_t T = 3, H = 64, D = 512, cap = 128 + 8, window = 128, ratio = 2, ncomp = 700, K = 512, pos0 = 1300;
    const V q = rv(T * H * D, 0.1f), sinks = rv(H, 3.f), rows = rv((pos0 + T) * D), comp = rv(ncomp * 640);
    std::vector<float> ring(cap * D);
    for (int64_t p = 0; p < pos0 + T; ++p) memcpy(&ring[(p % cap) * D], &rows[p * D], D * 4);
    Dev qd(q), sd(sinks), rd((V) ring), cd(comp), od(T * H * D * 4), xin(V(rows.begin() + (pos0 - 10) * D, rows.begin() + (pos0 + T) * D));
    // the ring written by window_put for the last 10 + T rows: the same ring
    Dev r2((V) ring);
    OK(ns_llm_deepseek41_window_put(g, xin.f(), r2.f(), cap, pos0 - 10, 10 + T, D));
    std::vector<int32_t> sel(T * K);
    for (auto& s : sel) s = (int32_t) (rnd() % ncomp);
    Dev seld(sel);
    const float scale = 1.f / std::sqrt(512.f);
    OK(ns_llm_deepseek41_attend(g, qd.f(), r2.f(), cap, cd.f(), 640, seld.i(), K, sd.f(), od.f(), T, H, D, pos0, window, ratio, scale));
    std::vector<double> want(T * H * D);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < H; ++h) {
            const int64_t p = pos0 + t;
            std::vector<const float*> keys;
            for (int64_t pp = std::max<int64_t>(0, p - window + 1); pp <= p; ++pp) keys.push_back(&rows[pp * D]);
            for (int64_t k = 0; k < K; ++k) if (sel[t * K + k] < (p + 1) / ratio) keys.push_back(&comp[(int64_t) sel[t * K + k] * 640]);
            std::vector<double> s(keys.size());
            double m = sinks[h];
            for (size_t k = 0; k < keys.size(); ++k) {
                double d = 0;
                for (int64_t i = 0; i < D; ++i) d += (double) q[(t * H + h) * D + i] * keys[k][i];
                s[k] = d * scale;
                m = std::max(m, s[k]);
            }
            double z = std::exp(sinks[h] - m);
            for (auto& v : s) { v = std::exp(v - m); z += v; }
            for (int64_t i = 0; i < D; ++i) {
                double v = 0;
                for (size_t k = 0; k < keys.size(); ++k) v += s[k] * keys[k][i];
                want[(t * H + h) * D + i] = v / z;
            }
        }
    cmp("window_put + attend (window, 512 picked, sinks)", od.get(), want, 1e-5);
    // the window alone (layers 0, 1)
    OK(ns_llm_deepseek41_attend(g, qd.f(), r2.f(), cap, nullptr, 0, nullptr, 0, sd.f(), od.f(), T, H, D, 5, window, 0, scale));
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < H; ++h) {
            const int64_t p = 5 + t;
            std::vector<double> s(p + 1);
            double m = sinks[h];
            for (int64_t k = 0; k <= p; ++k) { double d = 0; for (int64_t i = 0; i < D; ++i) d += (double) q[(t * H + h) * D + i] * ring[(k % cap) * D + i]; s[k] = d * scale; m = std::max(m, s[k]); }
            double z = std::exp(sinks[h] - m);
            for (auto& v : s) { v = std::exp(v - m); z += v; }
            for (int64_t i = 0; i < D; ++i) { double v = 0; for (int64_t k = 0; k <= p; ++k) v += s[k] * ring[(k % cap) * D + i]; want[(t * H + h) * D + i] = v / z; }
        }
    cmp("attend (window only, positions 5..7)", od.get(), want, 1e-5);
}

static void compressor_indexer() {
    // pooling: ratio 2 with a gate, ratio 1 without
    const int64_t nb = 5, D = 512;
    const V kv = rv(nb * 2 * D, 2.f), sc = rv(nb * 2 * D, 4.f);
    Dev kd(kv), sd(sc), od(nb * D * 4);
    OK(ns_llm_deepseek41_comp_pool(g, kd.f(), sd.f(), od.f(), nb, 2, D));
    std::vector<double> want(nb * D);
    for (int64_t b = 0; b < nb; ++b)
        for (int64_t d = 0; d < D; ++d) {
            const double a = sc[(2 * b) * D + d], c = sc[(2 * b + 1) * D + d], m = std::max(a, c), ea = std::exp(a - m), ec = std::exp(c - m);
            want[b * D + d] = (kv[(2 * b) * D + d] * ea + kv[(2 * b + 1) * D + d] * ec) / (ea + ec);
        }
    cmp("comp_pool (ratio 2)", od.get(), want, 1e-6);
    OK(ns_llm_deepseek41_comp_pool(g, kd.f(), nullptr, od.f(), nb, 1, D));
    cmp("comp_pool (ratio 1)", od.get(), std::vector<double>(kv.begin(), kv.begin() + nb * D), 0);
    // scores of 32 heads of 128 against the 640-wide rows' last 128, visibility, candidates
    const int64_t T = 3, H = 32, Di = 128, n = 3000, ld = 3008, pos0 = 2990, blk = 8, nc = 40;
    const V iq = rv(T * H * Di), w = rv(T * H), keys = rv(n * 640);
    std::vector<int32_t> cand(T * nc);
    for (auto& c : cand) c = (int32_t) (rnd() % (n / blk));
    Dev qd(iq), wd(w), kd2(keys), sco(T * ld * 4), cd(cand);
    for (int use = 0; use < 2; ++use) {
        OK(ns_llm_deepseek41_idx_score(g, qd.f(), wd.f(), kd2.f(), 640, 512, sco.f(), T, H, Di, n, ld, pos0, 1, use ? cd.i() : nullptr, nc, blk));
        const V got = sco.get();
        std::vector<double> ws(T * n);
        V gs(T * n);
        int64_t inf_bad = 0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t j = 0; j < n; ++j) {
                bool vis = j < (pos0 + t + 1);
                if (use) vis = vis && std::find(&cand[t * nc], &cand[t * nc] + nc, (int32_t) (j / blk)) != &cand[t * nc] + nc;
                double s = 0;
                if (vis) for (int64_t h = 0; h < H; ++h) { double d = 0; for (int64_t c = 0; c < Di; ++c) d += (double) iq[(t * H + h) * Di + c] * keys[j * 640 + 512 + c]; s += std::max(d, 0.0) * w[t * H + h]; }
                const float gv = got[t * ld + j];
                if (!vis) { inf_bad += !(std::isinf(gv) && gv < 0); gs[t * n + j] = 0; ws[t * n + j] = 0; }
                else { gs[t * n + j] = gv; ws[t * n + j] = s; }
            }
        if (inf_bad) { ++bad; printf("idx_score: %lld keys not masked\n", (long long) inf_bad); }
        cmp(use ? "idx_score (visibility, candidate blocks)" : "idx_score (visibility)", gs, ws, 1e-5);
        if (!use) {
            // the candidate blocks' maxima with the pin, then their top-k
            const int64_t nblk = (n + blk - 1) / blk, nbld = 384;
            Dev bs(T * nbld * 4), sl(T * 64 * 4);
            OK(ns_llm_deepseek41_block_max(g, sco.f(), bs.f(), T, n, ld, blk, nbld, pos0 - 2000, 2));
            const V b = bs.get();
            std::vector<double> wb(T * nblk);
            V gb(T * nblk);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t k = 0; k < nblk; ++k) {
                    float m = -INFINITY;
                    for (int64_t j = k * blk; j < std::min(n, k * blk + blk); ++j) m = std::max(m, got[t * ld + j]);
                    const int64_t nv = (pos0 - 2000 + t + 1) / 2;
                    if (nv > 0 && k == (nv - 1) / blk) m += 1e30f;
                    wb[t * nblk + k] = std::isinf(m) ? 0 : m;
                    gb[t * nblk + k] = std::isinf(b[t * nbld + k]) ? 0 : b[t * nbld + k];
                }
            cmp("block_max (with the pin)", gb, wb, 0);
            OK(ns_llm_deepseek41_topk(g, bs.f(), sl.i(), T, nblk, nbld, 64));
            const auto s = sl.geti();
            int64_t wrong = 0;
            for (int64_t t = 0; t < T; ++t) {
                std::vector<int32_t> idx(nblk);
                for (int64_t k = 0; k < nblk; ++k) idx[k] = (int32_t) k;
                std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t c) { return b[t * nbld + a] > b[t * nbld + c]; });
                std::vector<int32_t> top(idx.begin(), idx.begin() + 64), mine(&s[t * 64], &s[t * 64] + 64);
                std::sort(top.begin(), top.end());
                wrong += top != mine;
            }
            if (wrong) ++bad;
            printf("%-44s %s\n", "topk (64 of 375 blocks, ascending)", wrong ? "BAD " : "ok  ");
        }
    }
    // the top-k with ties: equal values picked by place
    const int64_t nt = 1000, kk = 100;
    V tv(nt);
    for (int64_t i = 0; i < nt; ++i) tv[i] = (float) (i % 7);
    Dev tvd(tv), ts(kk * 4);
    OK(ns_llm_deepseek41_topk(g, tvd.f(), ts.i(), 1, nt, nt, kk));
    const auto got = ts.geti();
    std::vector<int32_t> want2;
    for (int64_t i = 0; i < nt && (int64_t) want2.size() < kk; ++i) if (i % 7 == 6) want2.push_back((int32_t) i);
    for (int64_t i = 0; i < nt && (int64_t) want2.size() < kk; ++i) if (i % 7 == 5) want2.push_back((int32_t) i);
    std::sort(want2.begin(), want2.end());
    const bool tie_ok = got == want2;
    if (!tie_ok) ++bad;
    printf("%-44s %s\n", "topk (ties by place)", tie_ok ? "ok  " : "BAD ");
}

static void engram() {
    const int64_t T = 2, C = 5120;
    const V x = rv(T * 4 * C, 2.f), kv = rv(T * 5 * C, 2.f), gate = rv(4 * C, 3.f);
    Dev xd(x), kd(kv), gd(gate);
    OK(ns_llm_deepseek41_engram(g, xd.f(), kd.f(), gd.f(), T, C, 1e-20f));
    std::vector<double> want(T * 4 * C);
    for (int64_t t = 0; t < T; ++t)
        for (int h = 0; h < 4; ++h) {
            double sx = 0, sk = 0;
            for (int64_t c = 0; c < C; ++c) { sx += (double) x[(t * 4 + h) * C + c] * x[(t * 4 + h) * C + c]; sk += (double) kv[t * 5 * C + h * C + c] * kv[t * 5 * C + h * C + c]; }
            const double ix = 1 / std::sqrt(sx / C + 1e-20), ik = 1 / std::sqrt(sk / C + 1e-20);
            double d = 0;
            for (int64_t c = 0; c < C; ++c) d += x[(t * 4 + h) * C + c] * ix * kv[t * 5 * C + h * C + c] * ik * gate[h * C + c];
            d /= std::sqrt((double) C);
            const double mag = std::sqrt(std::max(std::fabs(d), 1e-6)), gg = sigm(d < 0 ? -mag : mag);
            for (int64_t c = 0; c < C; ++c) want[(t * 4 + h) * C + c] = x[(t * 4 + h) * C + c] + kv[t * 5 * C + 4 * C + c] * gg;
        }
    cmp("engram (gate on 4 streams)", xd.get(), want, 1e-6);
}

int main(int argc, char** argv) {
    OK(ns_gpu_open(0, &g));
    std::vector<std::string> files(argv + 1, argv + argc);
    weights(files);
    norms_and_sums();
    hyper();
    rope();
    attention();
    compressor_indexer();
    engram();
    printf(bad ? "%d checks FAILED\n" : "all checks passed\n", bad);
    return bad ? 1 : 0;
}
