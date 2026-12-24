// mvbench.cu: ns_mg_mv (mg_mv.cu, compiled in) against nemotronh's one-column products, on real weights
// usage: mvbench W.bin TYPE N_IN N_OUT
#define MG_MV_TYPES(X) X(12) X(13) X(18) X(21) X(22)
#include "mg_mv.cu"   // this folder's experiment, compiled in
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>

extern "C" {
int ns_nh_quantize(ns_gpu* g, const float* x, int64_t T, int64_t C, void* out);
int ns_nh_mmvq_one(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols);
size_t ns_nh_q8_1_bytes(int64_t C, int64_t T);
int ns_q35_mmq_supported(int type);
int ns_q35_mmq_reserve(ns_gpu* g);
size_t ns_q35_mmq_q8_bytes(int64_t K, int64_t T);
int ns_q35_mmq_quantize(ns_gpu* g, int type, const float* x, int64_t T, int64_t K, void* xq);
int ns_q35_mmq(ns_gpu* g, int type, const void* w, int64_t n_out, int64_t K, const void* xq, int64_t T, float* y);
}

// the exact product (double sums over the decoded values and the float activation): a thread a (row, column)
template<int T> __global__ void ref_k(const uint8_t* w, size_t rb, const float* x, double* y, int ni, int no, int C) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
    if (r >= no) return;
    constexpr int spb = nsq::Fmt<T>::qk / 32;
    double acc = 0;
    for (int j = 0; j < ni / 32; ++j) {
        nsq::Sub sb;
        nsq::sub<T>(w + (size_t) r * rb + (size_t) (j / spb) * nsq::Fmt<T>::bytes, j % spb, sb);
        for (int k = 0; k < 32; ++k) {
            const int8_t q = (int8_t) (sb.v[k / 4] >> (8 * (k % 4)));
            const bool hi = k >= 16;
            double v = (double) (hi ? sb.s1 : sb.s0) * q;
            if (nsq::Fmt<T>::mins != 0) v += hi ? sb.m1 : sb.m0;
            acc += v * x[(size_t) c * ni + j * 32 + k];
        }
    }
    y[(size_t) c * no + r] = acc;
}

static void ck(cudaError_t e, const char* w) { if (e) { printf("%s: %s\n", w, cudaGetErrorString(e)); exit(1); } }

int main(int argc, char** argv) {
    const char* path = argv[1];
    int type = atoi(argv[2]), ni = atoi(argv[3]), no = atoi(argv[4]);
    FILE* f = fopen(path, "rb"); fseek(f, 0, SEEK_END); size_t nb = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> hw(nb); if (fread(hw.data(), 1, nb, f) != nb) return 1; fclose(f);
    ns_gpu* g; if (ns_gpu_open(0, &g)) { printf("open\n"); return 1; }
    void* dw; ck(cudaMalloc(&dw, nb), "w"); ck(cudaMemcpy(dw, hw.data(), nb, cudaMemcpyHostToDevice), "cp");
    const int C = 32;
    std::vector<float> hx((size_t) C * ni); std::mt19937 rng(1); std::normal_distribution<float> nd(0, 1);
    for (auto& v : hx) v = nd(rng);
    float* dx; ck(cudaMalloc(&dx, hx.size() * 4), "x"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "cpx");
    const size_t rowq = ns_nh_q8_1_bytes(ni, 1);
    void* xq; ck(cudaMalloc(&xq, ns_nh_q8_1_bytes(ni, C)), "xq");
    ns_nh_quantize(g, dx, C, ni, xq);
    // the planar activations of every column offset (a pass from column c0: its own buffer)
    std::vector<void*> xp(C);
    for (int c = 0; c < C; ++c) { ck(cudaMalloc(&xp[c], ns_mg_mv_xq_bytes(ni, C - c)), "xp"); ns_mg_mv_quantize(g, dx + (size_t) c * ni, C - c, ni, xp[c]); }
    float* part; ck(cudaMalloc(&part, (size_t) ns_mg_mv_scratch(ni, no, C) * 4 + 4), "part");
    int* cnt; ck(cudaMalloc(&cnt, ns_mg_mv_counts(no) * 4), "cnt"); ck(cudaMemset(cnt, 0, ns_mg_mv_counts(no) * 4), "z");
    float *y0, *y1, *y2; ck(cudaMalloc(&y0, (size_t) C * no * 4), "y"); ck(cudaMalloc(&y1, (size_t) C * no * 4), "y"); ck(cudaMalloc(&y2, (size_t) C * no * 4), "y");
    for (int c = 0; c < C; ++c) ns_nh_mmvq_one(g, type, dw, (char*) xq + c * rowq, y0 + (size_t) c * no, ni, no, 1);
    auto L = [&](int c0, int nt, float* y) {
        if (ns_mg_mv(g, type, dw, xp[c0], y + (size_t) c0 * no, ni, no, nt, part, cnt)) { printf("mv: %s\n", ns_last_error()); exit(1); }
    };
    printf("decode check: %lld pieces differ, half decode: %lld halves differ\n", (long long) ns_mg_mv_dec_check(g, type, dw, (int64_t) no * ni / 32), (long long) ns_mg_hv_dec_check(g, type, dw, (int64_t) no * ni / 32));
    ns_mg_mv_mode(0, 0);
    L(0, C, y1);
    ck(cudaStreamSynchronize(g->q), "sync");
    std::vector<float> a((size_t) C * no), b((size_t) C * no), cc((size_t) C * no);
    cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost);
    double num = 0, den = 0; for (size_t i = 0; i < a.size(); ++i) { num += (a[i] - b[i]) * (double) (a[i] - b[i]); den += (double) a[i] * a[i]; }
    int bad = 0;
    for (int mode : {1, 2}) { ns_mg_mv_mode(mode, 0);
    for (int nc : {1, 3, 8, 13, 16, 31}) {
        cudaMemset(y2, 0, cc.size() * 4);
        for (int c0 = 0; c0 + nc <= C; c0 += nc) L(c0, nc, y2);
        cudaStreamSynchronize(g->q);
        cudaMemcpy(cc.data(), y2, cc.size() * 4, cudaMemcpyDeviceToHost);
        for (int c = 0; c < (C / nc) * nc; ++c) bad += memcmp(&cc[(size_t) c * no], &b[(size_t) c * no], (size_t) no * 4) != 0;
    } }
    printf("type %d %dx%d split %d: rel vs one-column %.2e, columns differing between pass sizes %d\n", type, no, ni, ns_mg_mv_split(ni, no), sqrt(num / den), bad);
    // the exact product, and each product's error against it
    double* yr; ck(cudaMalloc(&yr, (size_t) C * no * 8), "yr");
    {
        const size_t rbw = nb / no;
        switch (type) {
#define RK(T) case T: ref_k<T><<<dim3((no + 127) / 128, C), 128>>>((const uint8_t*) dw, rbw, dx, yr, ni, no, C); break;
            MG_MV_TYPES(RK)
#undef RK
        }
        ck(cudaDeviceSynchronize(), "ref");
    }
    std::vector<double> ex((size_t) C * no); cudaMemcpy(ex.data(), yr, ex.size() * 8, cudaMemcpyDeviceToHost);
    auto err = [&](const std::vector<float>& v) { double n = 0, d = 0; for (size_t i = 0; i < v.size(); ++i) { n += (v[i] - ex[i]) * (v[i] - ex[i]); d += ex[i] * ex[i]; } return sqrt(n / d); };
    // the half products: every column offset's own half rows
    std::vector<void*> xh(C);
    for (int c = 0; c < C; ++c) { ck(cudaMalloc(&xh[c], ns_mg_hv_xbytes(ni, C - c)), "xh"); ns_mg_hv_quantize(g, dx + (size_t) c * ni, C - c, ni, xh[c]); }
    auto H = [&](int c0, int nt, float* y) {
        if (ns_mg_hv(g, type, dw, xh[c0], y + (size_t) c0 * no, ni, no, nt, part, cnt)) { printf("hv: %s\n", ns_last_error()); exit(1); }
    };
    H(0, C, y2);
    ck(cudaStreamSynchronize(g->q), "hsync");
    std::vector<float> hb((size_t) C * no); cudaMemcpy(hb.data(), y2, hb.size() * 4, cudaMemcpyDeviceToHost);
    int hbad = 0;
    for (int nc : {1, 3, 8, 13, 16, 31}) {
        cudaMemset(y2, 0, cc.size() * 4);
        for (int c0 = 0; c0 + nc <= C; c0 += nc) H(c0, nc, y2);
        cudaStreamSynchronize(g->q);
        cudaMemcpy(cc.data(), y2, cc.size() * 4, cudaMemcpyDeviceToHost);
        for (int c = 0; c < (C / nc) * nc; ++c) hbad += memcmp(&cc[(size_t) c * no], &hb[(size_t) c * no], (size_t) no * 4) != 0;
    }
    printf("  error vs exact: mmvq %.2e, mv %.2e, hv %.2e; hv columns differing between pass sizes %d\n", err(a), err(b), err(hb), hbad);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto time = [&](auto fn) {
        for (int i = 0; i < 3; ++i) fn();
        float best = 1e30f;
        for (int r = 0; r < 7; ++r) {
            cudaEventRecord(e0, g->q); for (int i = 0; i < 10; ++i) fn(); cudaEventRecord(e1, g->q); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1); best = fminf(best, ms / 10 * 1000);
        }
        return best;
    };
    float base1 = time([&] { ns_nh_mmvq_one(g, type, dw, xq, y0, ni, no, 1); });
    float base8 = time([&] { ns_nh_mmvq_one(g, type, dw, xq, y0, ni, no, 8); });
    printf("  mmvq_one: 1 %.1f us (%.0f GB/s), 8 %.1f us\n", base1, nb / base1 / 1e3, base8);
    // the tile products (the engine's verify path with the drafter)
    void* xt; ck(cudaMalloc(&xt, ns_q35_mmq_q8_bytes(ni, C)), "xt");
    const bool tiles = ns_q35_mmq_supported(type) && ns_q35_mmq_reserve(g) == 0;
    auto Q = [&](int nt) {
        ns_q35_mmq_quantize(g, type, dx, nt, ni, xt);
        if (ns_q35_mmq(g, type, dw, no, ni, xt, nt, y1)) { printf("mmq: %s\n", ns_last_error()); exit(1); }
    };
    // interleaved: each row count timed for hv, mma and the tiles, best of the rounds
    const int rows[] = {1, 2, 4, 8, 9, 16, 17, 24, 32};
    float th[9], tm[9], tt[9];
    for (int i = 0; i < 9; ++i) th[i] = tm[i] = tt[i] = 1e30f;
    ns_mg_mv_mode(2, 0);
    for (int round = 0; round < 3; ++round)
        for (int i = 0; i < 9; ++i) {
            const int nc = rows[i];
            th[i] = fminf(th[i], time([&] { H(0, nc, y1); }));
            tm[i] = fminf(tm[i], time([&] { L(0, nc, y1); }));
            if (tiles) tt[i] = fminf(tt[i], time([&] { Q(nc); }));
        }
    if (tiles) { printf("  tile:"); for (int i = 0; i < 9; ++i) printf(" %d:%.1f(%.0f)", rows[i], tt[i], nb / tt[i] / 1e3); printf("  [rows:us(GB/s), with its quantize]\n"); }
    printf("  hv  :"); for (int i = 0; i < 9; ++i) printf(" %d:%.1f(%.0f)", rows[i], th[i], nb / th[i] / 1e3); printf("  [rows:us(GB/s)]\n");
    printf("  mma :"); for (int i = 0; i < 9; ++i) printf(" %d:%.1f(%.0f)", rows[i], tm[i], nb / tm[i] / 1e3); printf("  [rows:us(GB/s)]\n");
    ck(cudaGetLastError(), "end");
    return 0;
}
