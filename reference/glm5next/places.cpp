// places.cpp: the moving cache on a routing trace, for many sizes. places DIR < names; each text: ffn_moe_topk-3 .. -44.i32 and
// gen.tsv of glm-ref. Texts are split in two halves (by place in the list): settings are chosen on the first, shown for the second.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
constexpr int L = 42, E = 288;
struct Text { std::string name; std::vector<int32_t> r[L]; int rows, prompt; };
struct Out { double hit = 0, cross = 0, cpu = 0, ms = 0; };
// a pass of `rows` rows; at most `b` crossings; tp, tc: ms an expert takes over PCIe and on the CPU
static Out sim(const std::vector<Text>& T, int n, double hl, int b, int rows, double tp, double tc) {
    Out o; double z = 0;
    for (auto& t : T) {
        std::vector<double> heat(L * E, 0); std::vector<int> owner; std::vector<char> in(L * E, 0);
        auto w = [&](int row) { return std::exp2((row - t.prompt) / hl); };
        for (int i = std::max(0, t.prompt - 600); i < t.prompt; ++i) for (int l = 0; l < L; ++l) for (int j = 0; j < 8; ++j) heat[l * E + t.r[l][i * 8 + j]] += w(i);
        std::vector<int> ord(L * E); for (int i = 0; i < L * E; ++i) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int c) { return heat[a] > heat[c]; });
        owner.assign(ord.begin(), ord.begin() + n); for (int x : owner) in[x] = 1;
        for (int i = t.prompt; i + rows <= t.rows; i += rows) {
            z += 1;
            for (int l = 0; l < L; ++l) {
                std::vector<int> u;
                for (int k = 0; k < rows; ++k) for (int j = 0; j < 8; ++j) { int x = l * E + t.r[l][(i + k) * 8 + j]; heat[x] += w(i + k); if (std::find(u.begin(), u.end(), x) == u.end()) u.push_back(x); }
                std::vector<int> miss; for (int x : u) if (!in[x]) miss.push_back(x);
                std::sort(miss.begin(), miss.end(), [&](int a, int c) { return heat[a] > heat[c]; });
                int m = miss.size(), c = 0;
                while (c < std::min(b, m) && (c + 1) * tp <= (m - c) * tc) ++c;   // the engine's rule
                int done = 0;
                for (; done < c; ++done) {
                    int best = -1; double h = 1e300;
                    for (int p = 0; p < n; ++p) if (heat[owner[p]] < h && std::find(u.begin(), u.end(), owner[p]) == u.end()) h = heat[owner[p]], best = p;
                    if (best < 0 || h >= heat[miss[done]]) break;
                    in[owner[best]] = 0; owner[best] = miss[done]; in[miss[done]] = 1;
                }
                o.hit += u.size() - m; o.cross += done; o.cpu += m - done; o.ms += std::max(done * tp, (m - done) * tc);
            }
        }
    }
    o.hit /= z * L; o.cross /= z * L; o.cpu /= z * L; o.ms /= z; return o;
}
int main(int, char** v) {
    std::vector<Text> A, B; std::string s; int k = 0;
    while (std::cin >> s) {
        Text t; t.name = s; std::string d = std::string(v[1]) + "/" + s; std::ifstream g(d + "/gen.tsv"); int n = 0; for (std::string x; std::getline(g, x);) ++n;
        for (int l = 0; l < L; ++l) { std::ifstream f(d + "/ffn_moe_topk-" + std::to_string(l + 3) + ".i32", std::ios::binary | std::ios::ate); t.r[l].resize(f.tellg() / 4); f.seekg(0); f.read((char*) t.r[l].data(), t.r[l].size() * 4); }
        t.rows = t.r[0].size() / 8; t.prompt = t.rows - (n - 1); (k++ % 2 ? B : A).push_back(t);
    }
    const double tp = .57, tc = .215;
    for (int rows : {1, 2, 3}) for (int n : {700, 900, 1000, 1200, 1500, 2000}) {
        double hl = 0; int b = 0; double best = 1e9;
        for (double h : {6., 12., 24., 48.}) for (int c : {1, 2, 3}) { double m = sim(A, n, h, c, rows, tp, tc).ms; if (m < best) best = m, hl = h, b = c; }
        Out o = sim(B, n, hl, b, rows, tp, tc);
        printf("%d rows, %4d places (half-life %2.0f, up to %d cross): %5.2f in VRAM %4.2f cross %5.2f CPU; experts %.1f ms a pass\n", rows, n, hl, b, o.hit, o.cross, o.cpu, o.ms); fflush(stdout);
    }
}
