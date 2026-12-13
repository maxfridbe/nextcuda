#!/usr/bin/env python3
"""What drafting buys when experts are read from SSD: replays ergo-ref's trajectories (route.u8, tokens.i32, draft.bin) through
an LRU cache of experts and a cost model, for draft policies.
  simulate.py DIR... [--cache N] [--warm DIR...] [--miss MS] [--dense MS] [--draft MS] [--cpu A,B] [--layers-reject other|same]
A pass: dense + sum over its distinct experts of (A + B * rows using it) + miss * (experts not in the cache) ms.
A rejected row's experts are not in the trace (its token was never passed): `other` takes those of a random row of the same
text (an upper bound of what it costs), `same` those of the true token at its position (a lower bound), `real` the
recorded ones where that very draft was refused in the recording, else `other`."""
import argparse
from collections import OrderedDict
import numpy as np
from analyze import routes, load_draft, matched

class Cache:
    def __init__(s, n): s.n, s.d = n, OrderedDict()
    def use(s, keys):
        miss = 0
        for k in keys:
            if k in s.d: s.d.move_to_end(k)
            else:
                miss += 1; s.d[k] = None
                if len(s.d) > s.n: s.d.popitem(last=False)
        return miss

def copy_draft(t, p, n, least=3, longest=8):
    """tokens after the latest earlier occurrence of the longest suffix of t[..=p] (at least `least` tokens)"""
    h = t[: p + 1]
    for m in range(longest, least - 1, -1):
        if len(h) <= m: continue
        w = np.lib.stride_tricks.sliding_window_view(h[:-1], m)
        hit = np.flatnonzero((w == h[-m:]).all(1))
        if len(hit): return h[hit[-1] + m: hit[-1] + m + n], m
    return h[:0], 0

def run(d, a, pick, warm):
    r, np_ = routes(d); t, b = load_draft(d)
    L = r.shape[1]; key = r.astype(np.int32) + np.arange(L)[None, :, None] * 256
    c = Cache(a.cache)
    for w in warm:
        for x in routes(w)[0].astype(np.int32) + np.arange(L)[None, :, None] * 256: c.use(x.ravel().tolist())
    for x in key[:np_]: c.use(x.ravel().tolist())
    rng = np.random.default_rng(0)
    real = {}
    if a.reject == "real": # the experts of drafts that were really refused (record's reject.u8), by position and token
        x = np.fromfile(d + "/reject.u8", np.uint8).reshape(-1, 8 + L * 8)
        for row in x: real[tuple(row[:8].view(np.uint32))] = row[8:].reshape(L, 8).astype(np.int32) + np.arange(L)[:, None] * 256
    p, ms, made, passes, sent, took, misses, uses = np_, 0.0, 0, 0, 0, 0, 0, 0
    while p in b and p + 9 < len(t):
        dr, extra = pick(t, p, b[p]); n = len(dr)
        g = 0
        while g < n and dr[g] == t[p + 1 + g]: g += 1
        rows = [key[p + i] for i in range(g + 1)]
        for i in range(g + 1, n + 1): rows.append(real.get((p + i, int(dr[i - 1])), key[rng.integers(np_, len(key))]) if a.reject != "same" else key[min(p + i, len(key) - 1)])
        u, cnt = np.unique(np.stack(rows), return_counts=True)
        m = c.use(u.tolist())
        ms += a.dense + extra + len(u) * a.A + cnt.sum() * a.B + m * a.miss
        made += g + 1; passes += 1; sent += n; took += g; misses += m; uses += 8 * L * (g + 1); p += g + 1
    return made / ms * 1e3, made / passes, took / max(1, sent), misses / made

def policies(a):
    def cut(x, n, floor, single):
        c = np.cumprod(x[1]); k = 0
        while k < n and c[k] >= floor and x[1][k] >= single: k += 1
        return x[0][:k]
    yield "plain", lambda t, p, x: ([], 0)
    for k in (1, 2, 3, 4, 8): yield f"dspark {k}", lambda t, p, x, k=k: (x[0][:k], a.draft)
    for f in (.3, .5, .6, .7, .8, .9): yield f"dspark product >= {f}", lambda t, p, x, f=f: (cut(x, 8, f, 0), a.draft)
    yield "copy >= 3", lambda t, p, x: (copy_draft(t, p, 8)[0], 0)
    yield "copy >= 5", lambda t, p, x: (copy_draft(t, p, 8, 5)[0], 0)
    def both(t, p, x, f):
        c, m = copy_draft(t, p, 8, 5)
        return (c, 0) if len(c) else (cut(x, 8, f, 0), a.draft)
    for f in (.5, .7, .8): yield f"copy >= 5 else dspark >= {f}", lambda t, p, x, f=f: both(t, p, x, f)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--warm", nargs="*", default=[])
    ap.add_argument("--cache", type=int, default=6200); ap.add_argument("--miss", type=float, default=2.4); ap.add_argument("--dense", type=float, default=80.)
    ap.add_argument("--draft", type=float, default=25.); ap.add_argument("--cpu", default="0.45,0.10"); ap.add_argument("--reject", default="other")
    a = ap.parse_args(); a.A, a.B = map(float, a.cpu.split(","))
    print(f"{'policy':28s} " + "  ".join(f"{d.rstrip('/').split('/')[-1][:20]:>24s}" for d in a.dirs) + "   (tok/s modelled, tokens a pass, drafts right, misses a token)")
    for name, f in policies(a):
        print(f"{name:28s} " + "  ".join("{:6.2f} {:5.2f} {:4.0%} {:6.1f}".format(*run(d, a, f, a.warm)) for d in a.dirs))
