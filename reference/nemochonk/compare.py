#!/usr/bin/env python3
"""compare.py REF OURS [--layers]: one text's directories of nc-ref and of the engine (`nextcuda llm generate ... --tap-dir`), or any two of them.
Logits of the text's rows: top-1 agreement, KL(ref || ours), and the greedy continuation; with --layers every tensor both have,
as |ours - ref| / |ref| over all rows and for the worst row."""
import glob, os, sys
import numpy as np
a, b = sys.argv[1:3]
V = 262144
if '--layers' in sys.argv:
    key = lambda p: (int(p.rsplit('-', 1)[1].split('.')[0]) if '-' in p else 99, p)
    for p in sorted((os.path.basename(x) for x in glob.glob(a + '/*-*.*32')), key=key):
        q = p.replace('.i32', '.f32')
        if not os.path.exists(f'{b}/{q}'): continue
        x, y = np.fromfile(f'{a}/{p}', np.int32 if p.endswith('i32') else np.float32), np.fromfile(f'{b}/{q}', np.float32)
        if x.size != y.size: print(f'{p}: {x.size} values and {y.size}'); continue
        if 'topk' in p:
            x, y = x.reshape(-1, 10), y.reshape(-1, 10)
            print(f'{p:32s} {np.mean([len(set(m) & set(n)) for m, n in zip(x, y.astype(int))]):.2f} of 10 experts the same'); continue
        t = np.fromfile(a + '/logits.f32', np.float32).size // V
        x, y = x.reshape(t, -1).astype(float), y.reshape(t, -1).astype(float)
        e = np.linalg.norm(x - y, axis=1) / np.linalg.norm(x, axis=1)
        print(f'{p:32s} off by {np.linalg.norm(x - y) / np.linalg.norm(x):.4f}, worst row {e.max():.4f} (row {e.argmax()})')
x, y = (np.fromfile(d + '/logits.f32', np.float32).reshape(-1, V).astype(np.float64) for d in (a, b))
lp = lambda z: z - z.max(1, keepdims=True) - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True))
p, q = lp(x), lp(y)
kl = (np.exp(p) * (p - q)).sum(1)
print(f'{os.path.basename(a)}: {len(x)} rows, top-1 the same {100 * np.mean(x.argmax(1) == y.argmax(1)):.1f} %, KL mean {kl.mean():.4f} median {np.median(kl):.4f} worst {kl.max():.3f}')
g = [[int(l.split()[0]) for l in open(d + '/gen.tsv')] for d in (a, b)]
n = next((i for i, (m, k) in enumerate(zip(*g)) if m != k), min(map(len, g)))
print(f'greedy: the first {n} of {min(map(len, g))} tokens the same')
