#!/usr/bin/env python3
"""to_check.py DIR: a ds41-ref text directory as `nextcuda llm check MODEL DIR` reads it - tokens.txt (the text's ids),
next.txt (the greedy next token), index.tsv (each tensor's values). The .f32 files stay as they are; .i32 ones get a .f32
copy (ids as floats)."""
import array, glob, os, sys
d = sys.argv[1]
toks = array.array('i', open(f'{d}/tokens.i32', 'rb').read())
gen = [int(l.split()[0]) for l in open(f'{d}/gen.tsv')]
n = len(toks) - len(gen)
open(f'{d}/tokens.txt', 'w').write(' '.join(map(str, toks[:n])) + '\n')
if gen:
    open(f'{d}/next.txt', 'w').write(f'{gen[0]}\n')
# int32 tensors (ffn_moe_topk-N: the experts chosen) as floats, the form the engine taps them in
for p in glob.glob(f'{d}/*.i32'):
    if not p.endswith('/tokens.i32'):
        v = array.array('i', open(p, 'rb').read())
        array.array('f', [float(x) for x in v]).tofile(open(p[:-4] + '.f32', 'wb'))
with open(f'{d}/index.tsv', 'w') as f:
    for p in sorted(glob.glob(f'{d}/*.f32')):
        name = os.path.basename(p)[:-4]
        if name != 'logits':
            f.write(f'{name}\tf32\t{os.path.getsize(p) // 4}\t1\t1\t1\n')
print(f'{d}: {n} tokens, next {gen[:1]}')
