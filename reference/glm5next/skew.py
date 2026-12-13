#!/usr/bin/env python3
"""skew.py DIR...: what a cache of N experts in VRAM would serve of the routing in glm-ref's ffn_moe_topk-*.i32 (the text's
rows, then the generated ones). Each text is judged by what the others teach (leave one out), on its generated rows.
  static: the N most used in the other texts; lru / lfu: changing as the text goes, started from static (heat with a
  half-life in tokens); best: the N most used in this very text (no choice fixed in advance does better)
and how many different experts k rows in a row use, over 8 k."""
import glob, os, re, sys
import numpy as np

T = {}
for d in sys.argv[1:]:
    f = sorted(glob.glob(d + '/ffn_moe_topk-*.i32'), key=lambda p: int(re.findall(r'-(\d+)\.', p)[0]))
    if not f or not os.path.exists(d + '/gen.tsv'): continue
    r = np.stack([np.fromfile(p, np.int32).reshape(-1, 8) for p in f], 1)  # [rows][layers][8]
    n = sum(1 for _ in open(d + '/gen.tsv')) - 1  # the last token drawn is not fed
    T[os.path.basename(d)] = (r, len(r) - n)
L = next(iter(T.values()))[0].shape[1]
E = 288
idx = {k: r + np.arange(L)[None, :, None] * E for k, (r, _) in T.items()}
count = lambda a: np.bincount(a.ravel(), minlength=L * E).astype(float)
print(f'{len(T)} texts, {sum(len(r) for r, _ in T.values())} rows, {L} layers')
sizes = [600, 760, 900, 1100, 1300, 1600, 2000]
print('experts in VRAM    ' + ''.join(f'{n:8d}' for n in sizes) + f'\nshare of experts % ' + ''.join(f'{100*n/L/E:8.1f}' for n in sizes))
tot = {}
for k, (r, p) in T.items():
    g = idx[k][p:]
    if not len(g): continue
    other = sum(count(idx[j]) / len(idx[j]) for j in T if j != k) / max(1, len(T) - 1)
    own = count(g)
    for n in sizes:
        top = np.argsort(-other, kind='stable')[:n]
        tot.setdefault(('static', n), []).append(own[top].sum() / own.sum())
        tot.setdefault(('best', n), []).append(np.sort(own)[::-1][:n].sum() / own.sum())
        for hl in (8, 32, 128):
            heat = other * hl / np.log(2)          # what a steady stream at these rates would have
            keep = .5 ** (1 / hl)
            heat = heat.copy()
            for row in idx[k][:p]: heat *= keep; heat[row.ravel()] += 1
            inn = np.zeros(L * E, bool); inn[np.argsort(-heat, kind='stable')[:n]] = True
            hit = 0
            for row in g:
                q = row.ravel(); hit += inn[q].sum(); heat *= keep; heat[q] += 1
                # the misses of this token that are now worth more than the coldest inside
                for x in q[~inn[q]]:
                    c = np.flatnonzero(inn); y = c[np.argmin(heat[c])]
                    if heat[x] > heat[y]: inn[y] = False; inn[x] = True
            tot.setdefault((f'heat {hl}', n), []).append(hit / g.size)
for pol in ('static', 'heat 8', 'heat 32', 'heat 128', 'best'):
    print(f'{pol:18s} ' + ''.join(f'{100*np.mean(tot[pol, n]):8.1f}' for n in sizes))
print('by text, static / heat 32 / best at 900: ' + '; '.join(f'{k} {100*tot["static",900][i]:.0f}/{100*tot["heat 32",900][i]:.0f}/{100*tot["best",900][i]:.0f}' for i, k in enumerate(k for k in T if len(T[k][0]) > T[k][1])))
for m in (1, 2, 3, 4, 5, 8):
    u = [sum(len(np.unique(g[i:i+m, l])) for l in range(L)) / (8 * L) for r, p in T.values() for g in [r[p:]] for i in range(0, len(g) - m + 1, m)]
    print(f'{m} rows: {np.mean(u):.2f} x one row\'s experts')
