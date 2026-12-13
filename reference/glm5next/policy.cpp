// policy.cpp: what expert caches could do on a routing trace: the engine's moving heat, other rules, and the best possible one
// (it knows the future). policy DIR < names, as places.cpp. Tuned on one half of the texts, shown for the other.
// One row a pass. `in`: crossings beside the CPU's products (at most 1 a layer); `bg`: experts just missed, copied while the
// card does its dense part (the link and the RAM are idle then) for later tokens.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
constexpr int L = 42, E = 288, N = L * E;
struct Text { std::vector<int32_t> r[L]; std::vector<std::vector<int>> at; int rows, prompt; };
struct Rule { int kind; double hl, hl2, w, prior; int in, bg; };   // kind 0: heat; 1: the future; 2: heat, a layer's places fixed
struct Out { double hit = 0, cross = 0, cpu = 0, bg = 0, ms = 0; };
static Out sim(const std::vector<Text>& T, const std::vector<double>& prior, int n, Rule R) {
    Out o; double z = 0;
    for (auto& t : T) {
        std::vector<double> a(N, 0), b(N, 0); std::vector<int> last(N, 0), owner; std::vector<char> in(N, 0);
        auto touch = [&](int x, int i) { a[x] = a[x] * std::exp2(-(i - last[x]) / R.hl) + 1; b[x] = b[x] * std::exp2(-(i - last[x]) / R.hl2) + 1; last[x] = i; };
        auto val = [&](int x, int i) -> double {
            if (R.kind == 1) { auto& v = t.at[x]; auto k = std::upper_bound(v.begin(), v.end(), i); return k == v.end() ? -1e9 : -double(*k) - (x / E) * 1e-3; }
            return a[x] * std::exp2(-(i - last[x]) / R.hl) + R.w * b[x] * std::exp2(-(i - last[x]) / R.hl2) + R.prior * prior[x];
        };
        for (int i = std::max(0, t.prompt - 600); i < t.prompt; ++i) for (int l = 0; l < L; ++l) for (int j = 0; j < 8; ++j) touch(l * E + t.r[l][i * 8 + j], i);
        std::vector<std::pair<double, int>> ord;
        for (int x = 0; x < N; ++x) ord.push_back({-val(x, t.prompt - 1), x});
        std::sort(ord.begin(), ord.end());
        if (R.kind == 2) { std::vector<int> c(L, 0); for (auto& p : ord) if (c[p.second / E] < n / L) ++c[p.second / E], owner.push_back(p.second); }
        else for (int i = 0; i < n; ++i) owner.push_back(ord[i].second);
        for (int x : owner) in[x] = 1;
        for (int i = t.prompt; i < t.rows; ++i) {
            z += 1;
            for (int l = 0; l < L; ++l) {
                std::vector<int> miss; int hit = 0;
                for (int j = 0; j < 8; ++j) { int x = l * E + t.r[l][i * 8 + j]; touch(x, i); in[x] ? ++hit : (miss.push_back(x), 0); }
                std::vector<std::pair<double, int>> m; for (int x : miss) m.push_back({-val(x, i), x});
                std::sort(m.begin(), m.end());
                int done = 0, lim = R.in + R.bg;
                for (auto& p : m) {
                    if (done >= lim) break;
                    int best = -1; double h = 1e300;
                    for (int q = 0; q < (int) owner.size(); ++q) {
                        const int y = owner[q]; if (R.kind == 2 && y / E != l) continue;
                        // (what lies a layer behind was read at i, what lies ahead not yet: its next use is this row's)
                        const double v = val(y, R.kind == 1 && y / E > l ? i - 1 : i);
                        if (v < h && !(y / E == l && std::find_if(m.begin(), m.end(), [&](auto& k) { return k.second == y; }) != m.end())) h = v, best = q;
                    }
                    if (best < 0 || h >= -p.first) break;
                    in[owner[best]] = 0; owner[best] = p.second; in[p.second] = 1; ++done;
                }
                const int c = std::min(done, R.in), k = (int) miss.size() - c;
                o.hit += hit; o.cross += c; o.bg += done - c; o.cpu += k; o.ms += std::max({c * .57, k * .215, (c + k) * 7.08 / 38});
            }
        }
    }
    o.hit /= z * L; o.cross /= z * L; o.cpu /= z * L; o.bg /= z * L; o.ms /= z; return o;
}
int main(int, char** v) {
    std::vector<Text> A, B; std::string s; int k = 0;
    while (std::cin >> s) {
        Text t; std::string d = std::string(v[1]) + "/" + s; std::ifstream g(d + "/gen.tsv"); int n = 0; for (std::string x; std::getline(g, x);) ++n;
        for (int l = 0; l < L; ++l) { std::ifstream f(d + "/ffn_moe_topk-" + std::to_string(l + 3) + ".i32", std::ios::binary | std::ios::ate); t.r[l].resize(f.tellg() / 4); f.seekg(0); f.read((char*) t.r[l].data(), t.r[l].size() * 4); }
        t.rows = t.r[0].size() / 8; t.prompt = t.rows - (n - 1); t.at.resize(N);
        for (int i = 0; i < t.rows; ++i) for (int l = 0; l < L; ++l) for (int j = 0; j < 8; ++j) t.at[l * E + t.r[l][i * 8 + j]].push_back(i);
        (k++ % 2 ? B : A).push_back(std::move(t));
    }
    // how often each expert is used in the tuning half: what a saved profile of earlier runs knows
    std::vector<double> prior(N, 0); double rows = 0; for (auto& t : A) { rows += t.rows; for (int x = 0; x < N; ++x) prior[x] += t.at[x].size(); }
    for (auto& p : prior) p /= rows;
    const auto show = [&](const char* name, int n, Rule R) {
        Out o = sim(B, prior, n, R);
        printf("%-44s %4d: %4.1f %% in VRAM; cross %.2f behind %.2f CPU %.2f a layer; experts %.1f ms; admissions %.0f MB a token\n", name, n, o.hit / 8 * 100, o.cross, o.bg, o.cpu, o.ms, (o.cross + o.bg) * L * 7.08); fflush(stdout);
    };
    const int n = 786;
    show("engine (half-life 12, 1 in)", n, {0, 12, 1e9, 0, 0, 1, 0});
    show("the future, 1 in", n, {1, 12, 1e9, 0, 0, 1, 0});
    show("the future, 1 in 1 behind", n, {1, 12, 1e9, 0, 0, 1, 1});
    show("the future, all admitted", n, {1, 12, 1e9, 0, 0, 1, 7});
    show("LRU, all admitted", n, {0, .01, 1e9, 0, 0, 1, 7});
    show("LFU (no decay)", n, {0, 1e9, 1e9, 0, 0, 1, 0});
    show("a layer's places fixed", n, {2, 12, 1e9, 0, 0, 1, 0});
    // the best rule found on the other half
    for (int bg : {0, 1, 2, 7}) {
        Rule best{}; double ms = 1e9;
        for (double hl : {3., 6., 12., 24.}) for (double w : {0., .1, .3}) for (double hl2 : {60., 200.}) for (double pr : {0., 1., 4.}) {
            if (w == 0 && hl2 != 60) continue;
            Rule R{0, hl, hl2, w, pr, 1, bg}; const double m = sim(A, prior, n, R).ms; if (m < ms) ms = m, best = R;
        }
        char t[100]; snprintf(t, 100, "tuned: hl %g +%g of %g, prior %g, %d behind", best.hl, best.w, best.hl2, best.prior, bg); show(t, n, best);
    }
    for (int m : {686, 786, 886, 986, 1086, 1286, 1486}) { show("engine", m, {0, 12, 1e9, 0, 0, 1, 0}); show("engine, 1 behind", m, {0, 12, 1e9, 0, 0, 1, 1}); }
}
