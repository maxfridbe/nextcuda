#!/usr/bin/env python3
"""Qwen4-35B-A3B in transformers' own code (modeling_qwen4_moe.py, float32 on the CPU) with a Basalt pack's weights: the
reference nextcuda's qwen4 engine (llm/qwen4) is checked against. The difference left is the engine's arithmetic.

    python -I hf_ref.py PACK.basalt CONFIG.json --ids IDS_FILE --out LOGITS.f32 [--from N]

IDS_FILE: comma-separated token ids. LOGITS.f32: the logits of positions FROM .. end (float32 rows of the vocabulary:
the format `nextcuda llm generate --score ... --ref` reads, row i predicting token FROM + 1 + i). Also prints each row's
argmax.

How the pack's tensors go back to the checkpoint's (the converter's transforms undone, tools/convert/checkpoint.py's
LAYER table): the RMS norm weights are stored + 1; the DeltaNet's value heads in llama.cpp's order (GGUF head j is the
checkpoint's (j % k_heads) * (v_heads / k_heads) + j // k_heads); A as -exp(A_log); the indexer's fused projection split
in q and k. Projections are dequantized (Q6_K / Q8_0 / BF16) with gguf-py. The routed experts (NVFP4 blobs) and the
n-gram table (Q8_0 rows) are read from the pack when a token asks for them - the model is built on the meta device and
only the dense weights are materialized (about 11 GB of float32).

Requires: torch (CPU), transformers with qwen4_moe (5.27.0.dev0 used), gguf, numpy.
"""
import argparse
import json
import math
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType, dequantize


def sections(path):
    with open(path, "rb") as f:
        h = f.read(65536)
    assert h[:8] == b"BASALTMF", "not a .basalt pack"
    n = struct.unpack_from("<I", h, 12)[0]
    out = {}
    for i in range(n):
        o = 64 + 128 * i
        name = h[o:o + 64].rstrip(b"\0").decode()
        out[name] = struct.unpack_from("<QQ", h, o + 64)
    return out


class Pack:
    def __init__(self, path):
        self.path = path
        self.sec = sections(path)
        self.f = open(path, "rb")
        off, n = self.sec["meta"]
        self.f.seek(off)
        self.meta = json.loads(self.f.read(n))
        self.kv = self.meta["gguf_kv"]
        self.t = self.meta["tensors"]
        self.goff = self.sec["gguf"][0]
        lay = self.read(*self.sec["experts.layout"]).decode().splitlines()
        self.experts = {}
        for line in lay:
            if line.startswith("#") or not line.strip():
                continue
            l, gu, dn, o, blob = map(int, line.split()[:5])
            self.experts[l] = (self.sec["experts"][0] + o, blob)

    def read(self, off, n):
        self.f.seek(off)
        return self.f.read(n)

    def values(self, name):
        """A tensor's values, float32, in the checkpoint's shape ([rows, cols]: GGUF's ne reversed)."""
        t = self.t[name]
        raw = np.frombuffer(self.read(self.goff + t["offset"], t["bytes"]), dtype=np.uint8)
        shape = list(reversed(t["shape"]))
        ty = t["type"]
        if ty == "F32":
            v = raw.view("<f4")
        elif ty == "F16":
            v = raw.view("<f2").astype(np.float32)
        elif ty == "BF16":
            v = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            v = dequantize(raw, GGMLQuantizationType[ty]).astype(np.float32)
        return v.reshape(shape).copy()


E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def _ue4m3():
    t = np.zeros(256, np.float32)
    for x in range(128):
        e, m = (x >> 3) & 15, x & 7
        t[x] = 0.0 if x == 0x7F else (m * 2.0 ** -9 if e == 0 else (8 + m) * 2.0 ** (e - 10))
    return t


UE4M3 = _ue4m3()


def fp4_rows(buf, rows, cols, scale):
    """ggml NVFP4 rows (64 values: four UE4M3 scales, then sub-block s's value j in the low nibble of byte 8 s + j and
    j + 8 in its high nibble) times the matrix scale."""
    b = buf.reshape(rows, cols // 64, 36)
    sc = UE4M3[b[:, :, :4]]
    q = b[:, :, 4:].reshape(rows, cols // 64, 4, 8)
    vals = np.concatenate([E2M1[q & 15], E2M1[q >> 4]], axis=-1)
    return (vals * sc[..., None]).reshape(rows, cols) * np.float32(scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("config")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="start", type=int, default=0)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    p = Pack(a.pack)
    tc = json.load(open(a.config))["text_config"]
    cfg = Qwen4MoeTextConfig(**tc)
    cfg._attn_implementation = "eager"
    L, H = cfg.num_hidden_layers, cfg.hidden_size
    kh, vh, hd = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_value_head_dim
    src = (np.arange(vh) % kh) * (vh // kh) + np.arange(vh) // kh   # GGUF head j holds checkpoint head src[j]

    def unheads(x, first=0, axis=0):
        """GGUF value-head order -> the checkpoint's, on blocks of hd past `first` along `axis` (blocks of 1 when heads)"""
        x = np.moveaxis(x, axis, 0)
        blk = (x.shape[0] - first) // vh
        out = x.copy()
        for j in range(vh):
            out[first + src[j] * blk:first + (src[j] + 1) * blk] = x[first + j * blk:first + (j + 1) * blk]
        return np.moveaxis(out, 0, axis)

    sd = {}
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    norm = lambda n: p.values(n) - 1.0
    sd["model.embed_tokens.weight"] = t(p.values("token_embd.weight"))
    sd["lm_head.weight"] = t(p.values("output.weight"))
    for k, g in (("hc_norm.weight", None), ("input_mix_weight_down.weight", "output_hc_down.weight"), ("input_mix_weight_up.weight", "output_hc_up.weight")):
        sd["model.hyper_connection_mixer." + k] = t(norm("output_hc_norm.weight") if g is None else p.values(g))
    for l in range(L):
        b, P = f"blk.{l}.", f"model.layers.{l}."
        for hc, mine in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
            sd[P + hc + ".hc_norm.weight"] = t(norm(b + mine + "_norm.weight"))
            sd[P + hc + ".input_mix_weight_down.weight"] = t(p.values(b + mine + "_down.weight"))
            sd[P + hc + ".input_mix_weight_up.weight"] = t(p.values(b + mine + "_up.weight"))
            sd[P + hc + ".block_inject_weight.weight"] = t(p.values(b + mine + "_inject.weight"))
        if cfg.layer_types[l] == "linear_attention":
            A = P + "linear_attn."
            sd[A + "in_proj_qkv.weight"] = t(unheads(p.values(b + "attn_qkv.weight"), first=2 * kh * cfg.linear_key_head_dim))
            sd[A + "in_proj_z.weight"] = t(unheads(p.values(b + "attn_gate.weight")))
            sd[A + "in_proj_a.weight"] = t(unheads(p.values(b + "ssm_alpha.weight")))
            sd[A + "in_proj_b.weight"] = t(unheads(p.values(b + "ssm_beta.weight")))
            sd[A + "A_log"] = t(np.log(-unheads(p.values(b + "ssm_a"))))
            sd[A + "dt_bias"] = t(unheads(p.values(b + "ssm_dt.bias")))
            sd[A + "conv1d.weight"] = t(unheads(p.values(b + "ssm_conv1d.weight"), first=2 * kh * cfg.linear_key_head_dim)[:, None, :])
            sd[A + "norm.weight"] = t(p.values(b + "ssm_norm.weight"))
            sd[A + "out_proj.weight"] = t(unheads(p.values(b + "ssm_out.weight"), axis=1))
        else:
            A = P + "self_attn."
            for mine, hf in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")):
                sd[A + hf + ".weight"] = t(p.values(b + mine + ".weight"))
            sd[A + "q_norm.weight"] = t(norm(b + "attn_q_norm.weight"))
            sd[A + "k_norm.weight"] = t(norm(b + "attn_k_norm.weight"))
            sd[A + "indexer.index_qk_proj.weight"] = t(np.concatenate([p.values(b + "indexer.q_proj.weight"), p.values(b + "indexer.k_proj.weight")]))
            sd[A + "indexer.q_layernorm.weight"] = t(norm(b + "indexer.q_norm.weight"))
            sd[A + "indexer.k_layernorm.weight"] = t(norm(b + "indexer.k_norm.weight"))
        sd[P + "mlp.gate.weight"] = t(p.values(b + "ffn_gate_inp.weight"))
        sd[P + "mlp.shared_expert.gate_proj.weight"] = t(p.values(b + "ffn_gate_shexp.weight"))
        sd[P + "mlp.shared_expert.up_proj.weight"] = t(p.values(b + "ffn_up_shexp.weight"))
        sd[P + "mlp.shared_expert.down_proj.weight"] = t(p.values(b + "ffn_down_shexp.weight"))
        sd[P + "mlp.shared_expert_gate.weight"] = t(p.values(b + "ffn_gate_inp_shexp.weight"))
        if b + "ple_key.weight" in p.t:
            sd[P + "ple.key_proj.weight"] = t(p.values(b + "ple_key.weight"))
            sd[P + "ple.value_proj.weight"] = t(p.values(b + "ple_value.weight"))
            for k in ("norm_key", "norm_query", "norm_conv"):
                sd[P + f"ple.{k}.weight"] = t(norm(b + f"ple_{k}.weight"))
            sd[P + "ple.conv1d.weight"] = t(p.values(b + "ple_conv1d.weight")[:, None, :])
        print(f"layer {l} read", file=sys.stderr, flush=True)

    with torch.device("meta"):
        model = M.Qwen4MoeForCausalLM(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    # the experts and the n-gram table are read from the pack when asked for; the hashing constants are set below
    missing = [m for m in missing if ".mlp.experts." not in m and ".ple_embedding." not in m]
    assert not unexpected, unexpected
    assert not missing, missing
    del sd

    # the buffers the meta device left empty: the rotary frequencies and the n-gram hashing constants (the pack's)
    rot = model.model.rotary_emb
    inv, _ = rot.compute_default_rope_parameters(cfg)
    rot.inv_freq = inv
    rot.original_inv_freq = inv.clone()
    A_ = "qwen4exp.ple."
    D = cfg.hidden_size

    class Rows(torch.nn.Module):
        """The n-gram table, rows read from the pack (Q8_0, 128 values a row)"""

        def __init__(self):
            super().__init__()
            self.weight = torch.empty(0)
            tt = p.t["per_layer_token_embd.weight"]
            self.base, self.dim = p.goff + tt["offset"], tt["shape"][0]
            self.rb = self.dim // 32 * 34

        def forward(self, ids):
            flat = ids.reshape(-1).tolist()
            out = np.empty((len(flat), self.dim), np.float32)
            for i, r in enumerate(flat):
                raw = np.frombuffer(p.read(self.base + r * self.rb, self.rb), np.uint8)
                out[i] = dequantize(raw, GGMLQuantizationType.Q8_0).reshape(-1)
            return torch.from_numpy(out).reshape(*ids.shape, self.dim)

    for layer in model.model.layers:
        if layer.ple is not None:
            e = layer.ple.ple_embedding
            e.layer_multipliers = torch.tensor(p.kv[A_ + "layer_multipliers"], dtype=torch.long)
            e.ngram_heads_vocab_sizes = torch.tensor(p.kv[A_ + "head_vocab_sizes"], dtype=torch.long)
            e.ngram_heads_offsets = torch.tensor(p.kv[A_ + "head_offsets"], dtype=torch.long)
            assert e.head_vocab_sizes == p.kv[A_ + "head_vocab_sizes"], "the n-gram vocabularies differ from the pack's"
            e.ngram_embedding = Rows()

    # the routed experts, dequantized from the pack's blobs when routed to
    F_ = cfg.moe_intermediate_size
    gu = F_ * H // 64 * 36
    def expert(l, x):
        """(gate, up, down) float32, dequantized when the layer runs (not kept: every expert would be ~120 GB)"""
        off, blob = p.experts[l]
        b = np.frombuffer(p.read(off + x * blob, blob), np.uint8)
        sg, su, sdn, _ = np.frombuffer(b[3 * gu:3 * gu + 16].tobytes(), "<f4")
        return t(fp4_rows(b[:gu], F_, H, sg)), t(fp4_rows(b[gu:2 * gu], F_, H, su)), t(fp4_rows(b[2 * gu:3 * gu], H, F_, sdn))

    def experts_forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for x in torch.unique(top_k_index).tolist():
            tok, pos = torch.where(top_k_index == x)
            g, u, dn = expert(self._layer, x)
            h = hidden_states[tok]
            y = (F.silu(h @ g.T) * (h @ u.T)) @ dn.T
            out.index_add_(0, tok, y * top_k_weights[tok, pos, None])
        return out

    for l, layer in enumerate(model.model.layers):
        layer.mlp.experts._layer = l
        layer.mlp.experts.forward = experts_forward.__get__(layer.mlp.experts)

    for n, b in list(model.named_buffers()) + list(model.named_parameters()):
        if b.is_meta and ".mlp.experts." not in n:
            raise SystemExit(f"left on the meta device: {n}")

    ids = [int(v) for v in open(a.ids).read().replace("\n", ",").split(",") if v.strip()]
    logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float()
    rows = logits[a.start:].numpy().astype("<f4")
    rows.tofile(a.out)
    am = rows.argmax(-1).tolist()
    print("argmax:", ",".join(map(str, am)))
    print(f"wrote {rows.shape[0]} rows of {rows.shape[1]} to {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
