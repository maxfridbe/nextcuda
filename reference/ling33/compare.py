#!/usr/bin/env python3
"""compare.py REF OURS [--layers]: one text's directories of ling-ref and of the engine (`nextcuda llm generate ... --tap-dir`), or any two of them.
Logits of the text's rows: top-1 agreement, KL(ref || ours), and the greedy continuation; with --layers every tensor both have,
as |ours - ref| / |ref| over all rows and for the worst row."""
import glob, os, sys
import numpy as np
a, b = sys.argv[1:3]
V = 157184
if '--layers' in sys.argv:
    key = lambda p: (int(p.rsplit('-', 1)[1].split('.')[0]) if '-' in p else 99, p)
    for p in sorted((os.path.basename(x) for x in glob.glob(a + '/*-*.*32')), key=key):
        q = p.replace('.i32', '.f32')
        if not os.path.exists(f'{b}/{q}'): continue
        x, y = np.fromfile(f'{a}/{p}', np.int32 if p.endswith('i32') else np.float32), np.fromfile(f'{b}/{q}', np.float32)
        if x.size != y.size: print(f'{p}: {x.size} values and {y.size}'); continue
        if 'topk' in p:
            x, y = x.reshape(-1, 8), y.reshape(-1, 8)
            print(f'{p:32s} {np.mean([len(set(m) & set(n)) for m, n in zip(x, y.astype(int))]):.2f} of 8 experts the same'); continue
        t = np.fromfile(a + '/logits.f32', np.float32).size // V
        x, y = x.reshape(t, -1).astype(float), y.reshape(t, -1).astype(float)
        e = np.linalg.norm(x - y, axis=1) / np.linalg.norm(x, axis=1)
        print(f'{p:32s} off by {np.linalg.norm(x - y) / np.linalg.norm(x):.4f}, worst row {e.max():.4f} (row {e.argmax()})')
# (in pieces: a few thousand rows of a vocabulary are gigabytes)
x, y = (np.memmap(d + '/logits.f32', np.float32, 'r').reshape(-1, V) for d in (a, b))
lp = lambda z: z - z.max(1, keepdims=True) - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True))
kl, top = [], []
for i in range(0, len(x), 64):
    p, q = lp(x[i:i + 64].astype(np.float64)), lp(y[i:i + 64].astype(np.float64))
    kl.append((np.exp(p) * (p - q)).sum(1)); top.append(p.argmax(1) == q.argmax(1))
kl, top = np.concatenate(kl), np.concatenate(top)
print(f'{os.path.basename(a)}: {len(x)} rows, top-1 the same {100 * top.mean():.1f} %, KL mean {kl.mean():.4f} median {np.median(kl):.4f} worst {kl.max():.3f}')
for lo in range(0, len(x), 1024) if len(x) > 1500 else []:
    print(f'   rows {lo:5d} ..: top-1 {100 * top[lo:lo + 1024].mean():.1f} %, KL mean {kl[lo:lo + 1024].mean():.4f}')
g = [[int(l.split()[0]) for l in open(d + '/gen.tsv')] for d in (a, b)]
n = next((i for i, (m, k) in enumerate(zip(*g)) if m != k), min(map(len, g)))
print(f'greedy: the first {n} of {min(map(len, g))} tokens the same')
