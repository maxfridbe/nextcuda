#!/usr/bin/env python3
"""budget.py DIR...: as skew.py, with what a changing cache costs: per pass of r rows and per layer at most b of the missing
experts cross to VRAM (the hottest, if hotter than the coldest inside by the factor m); the rest are the CPU's. Prints, a pass
and a layer: experts found in VRAM, crossing, left to the CPU."""
import glob, os, re, sys
import numpy as np
T = {}
for d in sys.argv[1:]:
    f = sorted(glob.glob(d + '/ffn_moe_topk-*.i32'), key=lambda p: int(re.findall(r'-(\d+)\.', p)[0]))
    r = np.stack([np.fromfile(p, np.int32).reshape(-1, 8) for p in f], 1)
    T[os.path.basename(d)] = (r, len(r) - (sum(1 for _ in open(d + '/gen.tsv')) - 1))
L, E = 42, 288
def sim(n, hl, b, rows, margin=1.0):
    hit = cross = cpu = passes = 0
    keep = .5 ** (1 / hl)
    for k, (r, p) in T.items():
        heat = np.zeros(L * E)
        q = r + np.arange(L)[None, :, None] * E
        for row in q[:p]: heat *= keep; heat[row.ravel()] += 1
        inn = np.zeros(L * E, bool); inn[np.argsort(-heat, kind='stable')[:n]] = True
        g = q[p:]
        for i in range(0, len(g) - rows + 1, rows):
            passes += 1
            heat *= keep ** rows
            for l in range(L):
                u, c = np.unique(g[i:i + rows, l], return_counts=True)
                heat[u] += c
                miss = u[~inn[u]]; hit += len(u) - len(miss)
                miss = miss[np.argsort(-heat[miss], kind='stable')]
                x = 0
                for m in miss[:b]:
                    w = np.where(inn, heat, np.inf); w[u] = np.inf; y = int(np.argmin(w))
                    if heat[m] <= margin * w[y]: break
                    inn[y] = False; inn[m] = True; x += 1
                cross += x; cpu += len(miss) - x
    z = passes * L
    return hit / z, cross / z, cpu / z
for n in (700, 900, 1100):
    for rows in (1, 2, 3):
        for b, hl, m in ((1, 8, 1), (1, 16, 1), (1, 16, 1.5), (2, 8, 1), (2, 16, 1), (8, 8, 1)):
            h, x, c = sim(n, hl, b, rows, m)
            print(f'VRAM {n}, {rows} rows, at most {b} cross, half-life {hl}, margin {m}: {h:.2f} in VRAM, {x:.2f} cross, {c:.2f} CPU', flush=True)
