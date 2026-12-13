#!/usr/bin/env python3
"""Routing and draft statistics of ergo-ref's output (README.md).
  analyze.py routes OUT...            skew, reuse, distinct experts of k consecutive rows
  analyze.py draft OUT... [--dense MS --expert MS --row MS --draft MS]
      acceptance by position and by confidence, and the modelled tokens/s of each draft length and threshold: a pass of
      r rows costs dense + expert * (distinct experts of those rows) + row * r * 504, a draft costs draft"""
import argparse, os
import numpy as np

def routes(d):
    m = dict(l.split() for l in open(f"{d}/meta.txt"))
    return np.fromfile(f"{d}/route.u8", np.uint8).reshape(int(m["rows"]), int(m["moe_layers"]), 8), int(m["prompt"])

def distinct(r, k):
    """mean number of different experts (all layers) k consecutive rows use"""
    s = range(0, len(r) - k + 1, max(1, k // 2))
    return np.mean([sum(len(np.unique(r[i:i + k, l])) for l in range(r.shape[1])) for i in s])

def counts(r, n):
    return np.stack([np.bincount(r[:, l].ravel(), minlength=n) for l in range(r.shape[1])])

def cmd_routes(dirs):
    rs = {os.path.basename(d.rstrip("/")): routes(d)[0] for d in dirs}
    n = max(int(r.max()) for r in rs.values()) + 1
    cs = {k: counts(r, n) for k, r in rs.items()}
    print("text        rows  share of expert uses the most used 1/2/5/10/25/50% of (layer, expert) pairs take; used at all")
    tot = sum(c / c.sum() for c in cs.values())
    for k, c in list(cs.items()) + [("all", tot)]:
        f = np.sort(c.ravel())[::-1]; f = f / f.sum()
        print(f"{k:11s} {len(rs[k]) if k in rs else 0:5d}  " + " ".join(f"{f[:int(len(f) * p)].sum():.3f}" for p in (.01, .02, .05, .1, .25, .5)), f"{(f > 0).mean():.3f}")
    print("\nleave one text out: hit rate of N experts chosen by the other texts' counts (and by its own, the ceiling)")
    for k in cs if len(cs) > 1 else ():
        oth = sum(c / c.sum() for j, c in cs.items() if j != k).ravel(); own = cs[k].ravel() / cs[k].sum()
        o, s = np.argsort(-oth), np.argsort(-own)
        print(f"{k:11s} " + "  ".join(f"{N}: {own[o[:N]].sum():.3f}/{own[s[:N]].sum():.3f}" for N in (50, 100, 200, 400, 800)))
    print("\nexpert uses a row: repeated from the row before / from the last 4 / 16 / 64 rows")
    for k, r in rs.items():
        out = []
        for w in (1, 4, 16, 64):
            h = [np.isin(r[i, l], r[max(0, i - w):i, l]).mean() for i in range(w, len(r), 3) for l in range(0, r.shape[1], 4)]
            out.append(np.mean(h) if h else np.nan)
        print(f"{k:11s} " + " ".join(f"{x:.3f}" for x in out))
    print("\ndistinct experts of k consecutive rows, as a multiple of one row's 504")
    for k, r in rs.items():
        print(f"{k:11s} " + " ".join(f"{j}:{distinct(r, j) / (r.shape[1] * 8):.2f}" for j in range(1, 10)))

def load_draft(d):
    t = np.fromfile(f"{d}/tokens.i32", np.int32)
    b = np.fromfile(f"{d}/draft.bin", np.dtype([("p", "<i4"), ("ids", "<i4", 8), ("conf", "<f4", 8)]))
    return t, {int(x["p"]): (x["ids"], x["conf"]) for x in b}

def matched(t, p, ids):
    n = 0
    while n < 8 and p + 1 + n < len(t) and ids[n] == t[p + 1 + n]: n += 1
    return n

def cmd_draft(dirs, a):
    for d in dirs:
        r, np_ = routes(d); t, b = load_draft(d)
        ps = [p for p in sorted(b) if p >= np_ - 1 and p + 8 < len(t)]
        m = np.array([matched(t, p, b[p][0]) for p in ps])
        print(f"== {d}: {len(ps)} draft positions; accepted per draft of 8: {m.mean():.2f}")
        print("   P(first j all right):  " + " ".join(f"{(m >= j).mean():.3f}" for j in range(1, 9)))
        cf = np.concatenate([b[p][1][: min(8, k + 1)] for p, k in zip(ps, m)])
        ok = np.concatenate([np.arange(min(8, k + 1)) < k for k in m])
        for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .9), (.9, 1.01)):
            s = (cf >= lo) & (cf < hi)
            if s.any(): print(f"   confidence {lo:.1f}-{min(hi, 1):.1f}: {s.sum():4d} drafts, right {ok[s].mean():.3f}")
        dis = [0] + [distinct(r[np_:], k) for k in range(1, 10)]
        cost = lambda n: a.dense + a.expert * dis[n] + a.row * n * r.shape[1] * 8
        def walk(pick, dcost):
            p, ms, made, passes = min(b), 0.0, 0, 0
            while p in b and p + 9 < len(t):
                n = pick(b[p]); g = min(n, matched(t, p, b[p][0]))
                ms += cost(1 + n) + dcost; made += g + 1; passes += 1; p += g + 1
            return made / ms * 1000, made / max(1, passes)
        base = 1000 / cost(1)
        print(f"   model: plain {base:.2f} tok/s; pass of 1..9 rows ms: " + " ".join(f"{cost(i):.0f}" for i in range(1, 10)))
        print("   fixed k: " + "  ".join(f"{k}:{walk(lambda _: k, a.draft)[0] / base:.2f}x({walk(lambda _: k, a.draft)[1]:.2f})" for k in (1, 2, 3, 4, 5, 6, 8)))
        def till(th, joint):
            def f(x):
                c = np.cumprod(x[1]) if joint else x[1]
                return int(np.argmax(np.append(c, -1) < th))
            return f
        for j in (0, 1):
            print(f"   stop at {'product' if j else 'confidence'} <: " + "  ".join(f"{th}:{walk(till(th, j), a.draft)[0] / base:.2f}x({walk(till(th, j), a.draft)[1]:.2f})" for th in (.2, .3, .4, .5, .6, .7, .8)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("dirs", nargs="+")
    for k, v in (("dense", 60.), ("expert", .22), ("row", .0), ("draft", 25.)): ap.add_argument("--" + k, type=float, default=v)
    a = ap.parse_args()
    cmd_routes(a.dirs) if a.cmd == "routes" else cmd_draft(a.dirs, a)
