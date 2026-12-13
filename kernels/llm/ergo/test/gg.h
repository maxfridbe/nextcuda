#pragma once
#include <fcntl.h>
#include <unistd.h>
#include <string>
#include <map>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
struct TI { long ne[4]; int type; size_t off; int fd; };
struct G { std::map<std::string, TI> t;
  static size_t rs(int ty, long k) { switch (ty) { case 0: return k * 4; case 8: return k / 32 * 34; case 14: return k / 256 * 210; case 12: return k / 256 * 144; case 13: return k / 256 * 176; case 11: return k / 256 * 110; case 23: return k / 256 * 136; case 19: return k / 256 * 50; case 29: return k / 256 * 56; case 16: return k / 256 * 66; case 21: return k/256*110; } printf("type %d\n", ty); exit(1); }
  void add(const char* p) { int fd = open(p, O_RDONLY); std::vector<uint8_t> b(64 << 20); b.resize(pread(fd, b.data(), b.size(), 0)); size_t a = 8; auto u32 = [&] { uint32_t v; memcpy(&v, &b[a], 4); a += 4; return v; }; auto u64 = [&] { uint64_t v; memcpy(&v, &b[a], 8); a += 8; return v; }; auto s = [&] { size_t l = u64(); std::string r((char*) &b[a], l); a += l; return r; };
    uint64_t nt = u64(), nk = u64(); static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}; for (uint64_t i = 0; i < nk; ++i) { s(); uint32_t ty = u32(); if (ty == 8) s(); else if (ty == 9) { uint32_t e = u32(); uint64_t n = u64(); for (uint64_t j = 0; j < n; ++j) if (e == 8) s(); else a += sz[e]; } else a += sz[ty]; }
    std::vector<std::pair<std::string, TI>> v; for (uint64_t i = 0; i < nt; ++i) { std::string n = s(); TI t{{1, 1, 1, 1}, 0, 0, fd}; uint32_t nd = u32(); for (uint32_t d = 0; d < nd; ++d) t.ne[d] = u64(); t.type = u32(); t.off = u64(); v.push_back({n, t}); }
    a = (a + 31) / 32 * 32; for (auto& p : v) { p.second.off += a; t[p.first] = p.second; } }
  size_t bytes(const std::string& n) { auto& i = t.at(n); return rs(i.type, i.ne[0]) * i.ne[1] * i.ne[2]; }
  void read(const std::string& n, void* d, size_t at, size_t len) { auto& i = t.at(n); for (size_t o = 0; o < len;) { ssize_t r = pread(i.fd, (char*) d + o, len - o, i.off + at + o); if (r <= 0) { printf("read %s\n", n.c_str()); exit(1); } o += r; } }
  std::vector<uint8_t> read(const std::string& n) { std::vector<uint8_t> b(bytes(n)); read(n, b.data(), 0, b.size()); return b; } };
static std::vector<std::string> dense(G& g) { std::vector<std::string> r; for (int l = 0; l < 64; ++l) for (const char* s : {"attn_qkv", "attn_output", "ffn_up", "ffn_down", "ffn_up_shexp", "ffn_down_shexp"}) { std::string n = "blk." + std::to_string(l) + "." + s + ".weight"; if (g.t.count(n)) r.push_back(n); } r.push_back("output.weight"); return r; }
