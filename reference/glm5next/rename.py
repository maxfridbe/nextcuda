#!/usr/bin/env python3
"""rename.py SRC DST: ds4's GLM-5.3-Flash GGUF as llama.cpp (6790357d4) reads it, without a second copy of its 96 GB: a
new header (llama.cpp's tensor names and metadata) before the same data blocks, shared by reflink (btrfs, xfs), then the
KDA decay vectors rewritten from A_log to -exp(A_log). SRC is only read."""
import fcntl, math, os, re, struct, sys

src, dst = sys.argv[1:3]
f = open(src, 'rb')
u = lambda s: struct.unpack('<' + s, f.read(struct.calcsize(s)))[0]
assert f.read(4) == b'GGUF' and u('I') == 3
nt, nk = u('Q'), u('Q')
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

def string():
    return f.read(u('Q'))

def skip(t):
    if t == 8:
        string()
    elif t == 9:
        e, n = u('I'), u('Q')
        if e == 8:
            for _ in range(n):
                string()
        else:
            f.seek(n * SIZE[e], 1)
    else:
        f.seek(SIZE[t], 1)

kv = {}  # key -> (type, raw bytes of the value)
for _ in range(nk):
    k, t = string().decode(), u('I')
    a = f.tell()
    skip(t)
    b = f.tell()
    f.seek(a)
    kv[k] = (t, f.read(b - a))
tensors = []
for _ in range(nt):
    name = string().decode()
    dims = [u('Q') for _ in range(u('I'))]
    tensors.append([name, dims, u('I'), u('Q')])
tensors.sort(key=lambda t: t[3])  # ggml wants the infos in the data's order
align = struct.unpack('<I', kv['general.alignment'][1])[0] if 'general.alignment' in kv else 32
data = (f.tell() + align - 1) // align * align

A = 'glm5-next.'
num = lambda k: struct.unpack('<' + FMT[kv[A + k][0]], kv[A + k][1])[0]
def array(k):
    _, raw = kv[A + k]
    e, n = struct.unpack('<IQ', raw[:12])
    return struct.unpack(f'<{n}{FMT[e]}', raw[12:])
u32 = lambda v: (4, struct.pack('<I', v))
f32 = lambda v: (6, struct.pack('<f', v))
arr = lambda f_, t, v: (9, struct.pack('<IQ', t, len(v)) + struct.pack(f'<{len(v)}{f_}', *v))
blocks = num('block_count')
new = {
    'attention.head_count_kv': arr('I', 4, [int(x != 0) for x in array('layer_types')]),
    'attention.key_length': u32(num('attention.kv_lora_rank')), 'attention.value_length': u32(num('attention.kv_lora_rank')),
    'attention.key_length_mla': u32(num('attention.key_length')), 'attention.value_length_mla': u32(num('attention.value_length')),
    'attention.layer_norm_epsilon': f32(1e-6),
    'attention.indexer.kpool': u32(num('attention.indexer.pool_size')),
    'rope.dimension_count': u32(0),
    'ssm.conv_kernel': u32(num('linear_attention.conv_kernel')), 'kda.head_dim': u32(num('linear_attention.head_dimension')),
    'kda.gate_lower_bound': f32(num('linear_attention.gate_lower_bound')),
    'swiglu_clamp_exp': arr('f', 6, [num('swiglu_limit')] * blocks), 'swiglu_clamp_shexp': arr('f', 6, [num('swiglu_limit')] * blocks),
}
assert len(array('layer_types')) == blocks
for k in ['layer_types', 'trunk_block_count', 'swiglu_limit', 'attention.indexer.pool_size', 'linear_attention.head_count', 'linear_attention.conv_kernel',
          'linear_attention.head_dimension', 'linear_attention.gate_lower_bound']:
    kv.pop(A + k, None)
kv.update({A + k: v for k, v in new.items()})
for k, (t, v) in list(kv.items()):
    if k.startswith(A) and t == 10:  # llama.cpp reads these as 32-bit numbers only
        kv[k] = u32(struct.unpack('<Q', v)[0])

NAMES = {'kda_q.weight': 'attn_q.weight', 'kda_k.weight': 'attn_k.weight', 'kda_v.weight': 'attn_v.weight', 'kda_output.weight': 'attn_output.weight',
         'kda_q_conv.weight': 'ssm_conv1d_q.weight', 'kda_k_conv.weight': 'ssm_conv1d_k.weight', 'kda_v_conv.weight': 'ssm_conv1d_v.weight',
         'kda_f_a.weight': 'ssm_f_a.weight', 'kda_f_b.weight': 'ssm_f_b.weight', 'kda_g_a.weight': 'ssm_g_a.weight', 'kda_g_b.weight': 'ssm_g_b.weight',
         'kda_dt_bias.weight': 'ssm_dt.bias', 'kda_a_log.weight': 'ssm_a', 'kda_beta.weight': 'ssm_beta.weight', 'kda_o_norm.weight': 'ssm_norm.weight',
         'indexer.pool_ape.weight': 'indexer_compressor_ape.weight', 'indexer.pool_gate.weight': 'indexer_compressor_gate.weight'}
logs = []
for t in tensors:
    m = re.match(r'(blk\.\d+\.)(.*)', t[0])
    if m and m[2] in NAMES:
        if m[2] == 'kda_a_log.weight':
            assert t[2] == 0 and len(t[1]) == 1
            logs.append((t[3], t[1][0]))
        t[0] = m[1] + NAMES[m[2]]

def header(pad):
    kv['rename.pad'] = (8, struct.pack('<Q', pad) + b' ' * pad)
    s = lambda b: struct.pack('<Q', len(b)) + b
    h = [b'GGUF', struct.pack('<IQQ', 3, nt, len(kv))]
    h += [s(k.encode()) + struct.pack('<I', t) + v for k, (t, v) in kv.items()]
    h += [s(n.encode()) + struct.pack('<I', len(d)) + struct.pack(f'<{len(d)}Q', *d) + struct.pack('<IQ', t, o) for n, d, t, o in tensors]
    return b''.join(h)

# the header's end at the same place in a 4 KiB block as the data's start in SRC: whole blocks can be shared
B = 4096
pad = (data - len(header(0))) % B
h = header(pad)
at = len(h)
assert at % B == data % B and at % align == 0
size = os.path.getsize(src)
out = open(dst, 'wb+')
out.write(h)
f.seek(data)
head = (-data) % B
out.write(f.read(head))
out.flush()
FICLONERANGE = 0x4020940D
fcntl.ioctl(out.fileno(), FICLONERANGE, struct.pack('<qQQQ', f.fileno(), data + head, 0, at + head))
assert os.path.getsize(dst) == size - data + at
for o, n in logs:
    f.seek(data + o)
    v = struct.unpack(f'<{n}f', f.read(4 * n))
    out.seek(at + o)
    out.write(struct.pack(f'<{n}f', *[-math.exp(x) for x in v]))
out.close()
print(f'{dst}: {nt} tensors, data at {at} (from {data}), {len(logs)} decay vectors rewritten')
