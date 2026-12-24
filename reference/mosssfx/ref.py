"""MOSS-SoundEffect v2.0's own pipeline (OpenMOSS/MOSS-TTS moss_soundeffect_v2, MossSoundEffectPipeline), with every stage
the port checks dumped.

    TORCHDYNAMO_DISABLE=1 PYTHONPATH=MOSS-TTS python reference/mosssfx/ref.py --model ORIG_DIR --out DIR \
        [--prompt TEXT] [--seconds 3] [--steps 4] [--full 4] [--cfg 4.0] [--seed 0]

ORIG_DIR is OpenMOSS-Team/MOSS-SoundEffect-v2.0 as downloaded (text_encoder, transformer, vae, tokenizer, scheduler).
Offline diagnosis only (Python is never at runtime). On the CPU (no card needed), in the pipeline's bfloat16 autocast,
with two things put back as its CUDA run has them: the time embedding and projection in float32 (model_fn_wan_video's
`autocast("cuda", float32)`, a no-op on the CPU) and the DAC decode in float32 (WanAudioPipeline's own
`autocast("cuda", float32)` around it). `--full` is the seconds the sampler denoises (the pipeline's
max_inference_seconds: 30; less keeps a CPU run short - the port's check makes the same length).

    request.json        the request, the prompts as formatted, the sigmas / timesteps
    text.json           the tokenizer's ids of the prompt and of the negative prompt (before padding to 512)
    ctx_posi.npy        the prompt embedder's output [512, 2048] (Qwen3's last hidden state, zeros past the prompt)
    ctx_nega.npy        the same of the negative prompt
    noise.npy           the starting noise [128, T] (float32, before the cast to bfloat16)
    step_<i>_x.npy      the latents into step i [128, T]; step_<i>_vp / _vn: the DiT's output with the prompt / the
                        negative prompt [128, T]
    dit0_t.npy, dit0_tmod.npy, dit0_ctx.npy, dit0_tok.npy, dit0_blk0.npy, dit0_blk29.npy   the first DiT call's insides
                        (the time embedding [1536], its projection [6, 1536], the text embedding [512, 1536], the
                        patch embedding [T, 1536], block 0's and the last block's output)
    latents.npy         the sampler's output [128, T]
    audio.npy           the waveform, cropped to --seconds [n] (48 kHz mono)
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

OUT = None


def save(name, t):
    a = t.detach().float().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
    np.save(os.path.join(OUT, name + ".npy"), a)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="A single leather boot steps firmly onto a damp stone floor.")
    ap.add_argument("--negative", default="")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--full", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 4)

    from moss_soundeffect_v2 import MossSoundEffectPipeline
    from moss_soundeffect_v2.diffsynth.pipelines import wan_audio as wa

    pipe = MossSoundEffectPipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16, device="cpu")
    eng = pipe.engine
    dit = eng.dit

    # the time embedding / projection in float32, as the CUDA run's autocast("cuda", float32) has them
    def f32(mod):
        def fwd(x):
            with torch.autocast("cpu", enabled=False):
                y = x.float()
                for m in mod:
                    if isinstance(m, torch.nn.Linear):
                        y = torch.nn.functional.linear(y, m.weight.float(), m.bias.float() if m.bias is not None else None)
                    else:
                        y = m(y)
                return y
        return fwd
    dit.time_embedding.forward = f32(dit.time_embedding)
    dit.time_projection.forward = f32(dit.time_projection)

    # the DAC decode in float32 (its own autocast("cuda", float32))
    vae = eng.vae
    dec = vae.decode
    def decode(z):
        with torch.autocast("cpu", enabled=False):
            return dec(z.float())
    vae.decode = decode

    # the prompt embedder: ids and output
    tok = eng.prompter.tokenizer
    enc = eng.prompter.encode_prompt
    ctx = []  # the prompt's, then the negative prompt's (the units' order; `positive` is not set by them)
    def encode_prompt(prompt, positive=True, device="cpu"):
        out = enc(prompt, positive=positive, device=device)
        ctx.append(out[0])
        return out
    eng.prompter.encode_prompt = encode_prompt

    # the noise
    gen = eng.generate_noise
    def generate_noise(shape, seed=None, rand_device="cpu", rand_torch_dtype=torch.float32, device=None, torch_dtype=None):
        g = torch.Generator(rand_device).manual_seed(seed)
        n = torch.randn(shape, generator=g, device=rand_device, dtype=rand_torch_dtype)
        save("noise", n[0])
        return gen(shape, seed=seed, rand_device=rand_device, rand_torch_dtype=rand_torch_dtype, device=device, torch_dtype=torch_dtype)
    eng.generate_noise = generate_noise

    # each DiT call: input and output; the first call's insides
    calls = []
    first = {}
    def hook(name):
        def h(m, i, o):
            if len(calls) == 0 and name not in first:
                first[name] = o[0] if isinstance(o, torch.Tensor) else o
        return h
    dit.time_embedding.register_forward_hook(hook("t"))
    dit.time_projection.register_forward_hook(hook("tmod"))
    dit.text_embedding.register_forward_hook(hook("ctx"))
    dit.patch_embedding.register_forward_hook(hook("tok"))
    dit.blocks[0].register_forward_hook(hook("blk0"))
    dit.blocks[-1].register_forward_hook(hook("blk29"))
    mf = eng.model_fn
    def model_fn(*args, **kw):
        x = kw["latents"]
        out = mf(*args, **kw)
        calls.append((x[0].detach().float().clone(), out[0].detach().float().clone(), float(kw["timestep"][0])))
        return out
    eng.model_fn = model_fn

    audio = pipe(prompt=a.prompt, seconds=a.seconds, num_inference_steps=a.steps, cfg_scale=a.cfg, sigma_shift=a.shift,
                 seed=a.seed, negative_prompt=a.negative, max_inference_seconds=a.full, progress_bar_cmd=lambda x: x)

    fmt = f"{a.prompt.strip()} duration: {round(a.seconds, 1):.1f}s"
    ids_p = tok.tokenizer(tok._clean(fmt), add_special_tokens=True).input_ids
    ids_n = tok.tokenizer(tok._clean(a.negative), add_special_tokens=True).input_ids
    json.dump({"prompt": fmt, "negative": a.negative, "ids": ids_p, "neg_ids": ids_n}, open(os.path.join(OUT, "text.json"), "w"))
    save("ctx_posi", ctx[0])
    save("ctx_nega", ctx[1])
    per = 2 if a.cfg != 1.0 else 1
    ts = []
    for i in range(len(calls) // per):
        x, vp, t = calls[i * per]
        save(f"step_{i}_x", x)
        save(f"step_{i}_vp", vp)
        if per == 2:
            save(f"step_{i}_vn", calls[i * per + 1][1])
        ts.append(t)
    save("dit0_t", first["t"])
    save("dit0_tmod", first["tmod"].reshape(6, -1))
    save("dit0_ctx", first["ctx"])
    save("dit0_tok", first["tok"].transpose(0, 1).contiguous())
    save("dit0_blk0", first["blk0"])
    save("dit0_blk29", first["blk29"])
    # the sampler's output: the last step's input moved by its guided velocity is what the VAE got; recompute it
    sched = eng.scheduler
    x, vp, _ = calls[-per]
    v = vp if per == 1 else calls[-1][1] + a.cfg * (vp - calls[-1][1])
    lat = sched.step(v.unsqueeze(0), sched.timesteps[-1], x.unsqueeze(0))[0]
    save("latents", lat)
    save("audio", audio[0, 0])
    json.dump({"prompt": fmt, "seconds": a.seconds, "full": a.full, "steps": a.steps, "cfg": a.cfg, "shift": a.shift, "seed": a.seed,
               "sigmas": sched.sigmas.tolist(), "timesteps": ts, "frames": int(x.shape[-1]), "samples": int(audio.shape[-1])},
              open(os.path.join(OUT, "request.json"), "w"), indent=1)
    import soundfile
    soundfile.write(os.path.join(OUT, "audio.wav"), audio[0, 0].float().numpy(), 48000)
    print("done", OUT)


if __name__ == "__main__":
    main()
