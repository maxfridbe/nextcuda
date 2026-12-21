"""Cosmos3-Edge (NVIDIA's 4B omni world model) as its own Diffusers pipeline runs it (Cosmos3OmniPipeline, diffusers
0a0bdb3, bfloat16 on a GPU, the scheduler the model card sets: UniPC with flow_shift and no Karras sigmas) - the
reference for nextcuda's port (crates/cosmos3, video/cosmos3, image/cosmos3). Never at run time.

    python -I ref.py MODEL_DIR OUT_DIR --mode t2v|i2v|t2i|v2v [--prompt TEXT | --prompt-file F] [--negative TEXT |
        --negative-file F] [--image PNG] [--video MP4] [--width W --height H --frames N --fps F --steps S --cfg G
        --shift X --seed N] [--no-templates] [--dump-steps]

The starting noise is drawn from a CPU generator (torch.Generator("cpu").manual_seed(seed)), so the engine draws the
very same numbers (nextcuda_diffusion::torch_rng). Dumps (OUT_DIR, .npy float32 unless said):
  request.json          what was asked, the token ids (cond / uncond), the sigmas and timesteps
  x0.npy                the conditioning latents [48, T, h, w] (normalized; zeros where nothing conditions)
  noise.npy             the starting noise, the same shape
  t0_cond_*.npy         the transformer's first cond pass: und_in / gen_in (the rows entering layer 0), the gen rows
                        after layers 0, 13, 27, after the final norm, the velocity [48, T, h, w]; und_k0 / und_v0 (layer
                        0's key rows of the und path as the gen path sees them, roped), t_emb (the timestep embedding)
  t0_uncond_v.npy       the first uncond pass's velocity
  step_NN.npy           the latents after step NN (--dump-steps)
  latents.npy           the final latents
  video.npy             the decoded frames [F, H, W, 3] in [0, 1] (float16), also out.mp4
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch


def save(out, name, t):
    a = t.detach().float().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    np.save(os.path.join(out, name + ".npy"), a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--mode", default="t2v", choices=["t2v", "i2v", "t2i", "v2v", "fd", "id", "policy"])
    ap.add_argument("--actions-file", help="fd: a JSON file of action rows [chunk, width] (or the model's example chunks file and --chunk-index)")
    ap.add_argument("--chunk-index", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--domain", default="umi")
    ap.add_argument("--tier", type=int, default=256)
    ap.add_argument("--view", default="ego_view")
    ap.add_argument("--prompt", default="A red fox trots through fresh snow in a pine forest at dawn, its breath steaming.")
    ap.add_argument("--prompt-file")
    ap.add_argument("--negative", default=None)
    ap.add_argument("--negative-file")
    ap.add_argument("--image")
    ap.add_argument("--video")
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=6.0)
    ap.add_argument("--shift", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-templates", action="store_true")
    ap.add_argument("--dump-steps", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--offload", action="store_true", help="enable_model_cpu_offload: the transformer leaves the card before the VAE decodes (a full-size clip on a 12 GB card)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from diffusers import Cosmos3OmniPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
    from diffusers.utils import export_to_video, load_image, load_video

    prompt = open(a.prompt_file).read() if a.prompt_file else a.prompt
    negative = open(a.negative_file).read() if a.negative_file else a.negative
    if a.prompt_file and a.prompt_file.endswith(".json"):
        prompt = json.dumps(json.loads(prompt))
    if a.negative_file and a.negative_file.endswith(".json"):
        negative = json.dumps(json.loads(negative))

    pipe = Cosmos3OmniPipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16, enable_safety_checker=False)
    if a.offload:
        pipe.enable_model_cpu_offload(device=a.device)
    else:
        pipe.to(a.device)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=a.shift, use_karras_sigmas=False)
    tr = pipe.transformer

    frames = 1 if a.mode == "t2i" else a.frames
    templates = not a.no_templates
    action = None
    acts = None
    if a.mode in ("fd", "id", "policy"):
        from diffusers import CosmosActionCondition
        from diffusers.utils import load_image as _li, load_video as _lv
        if a.actions_file:
            j = json.load(open(a.actions_file))
            acts = j["action_chunks"][a.chunk_index] if isinstance(j, dict) else j
        mode = {"fd": "forward_dynamics", "id": "inverse_dynamics", "policy": "policy"}[a.mode]
        action = CosmosActionCondition(mode=mode, chunk_size=a.chunk, domain_name=a.domain, resolution_tier=a.tier,
                                       raw_actions=torch.tensor(acts, dtype=torch.float32) if acts is not None else None,
                                       image=_li(a.image) if a.image and a.mode != "id" else None,
                                       video=_lv(a.video) if a.mode == "id" else None, view_point=a.view)
        frames = a.chunk + 1
        probe = pipe.video_processor.preprocess_video([action.image] if action.image is not None else action.video)
        from diffusers.video_processor import VideoProcessor
        from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import _ACTION_RESOLUTION_BINS
        a.height, a.width = VideoProcessor.classify_height_width_bin(int(probe.shape[-2]), int(probe.shape[-1]), ratios=_ACTION_RESOLUTION_BINS[str(a.tier)])
        templates = False
    cond_ids, uncond_ids = pipe.tokenize_prompt(prompt, negative, num_frames=frames, height=a.height, width=a.width, fps=a.fps,
                                                add_resolution_template=templates, add_duration_template=templates,
                                                action_mode=action.mode if action is not None else None,
                                                action_view_point=a.view if action is not None else None)

    # the first cond pass's rows, by hooks (pass 0 of step 0 is cond, pass 1 uncond)
    calls = {"n": 0}
    grab = {}

    def layer_hook(i):
        def f(mod, args, out):
            if calls["n"] == 0:
                if i == 0:
                    grab["und_in"] = args[0].clone()
                    grab["gen_in"] = args[1].clone()
                grab[f"gen_l{i}"] = out[1].clone()
                if i == 27:
                    grab["und_l27"] = out[0].clone()
        return f

    for i in (0, 13, 27):
        tr.layers[i].register_forward_hook(layer_hook(i))

    def norm_hook(mod, args, out):
        if calls["n"] == 0:
            grab["gen_norm"] = out.clone()
    tr.norm_moe_gen.register_forward_hook(norm_hook)

    def temb_hook(mod, args, out):
        if calls["n"] == 0 and "t_emb" not in grab:
            grab["t_emb"] = out.clone()
    tr.time_embedder.register_forward_hook(temb_hook)

    orig_fwd = tr.forward

    def fwd(*args, **kw):
        r = orig_fwd(*args, **kw)
        if calls["n"] == 0:
            grab["v_cond"] = r[0][0].clone()
            grab["position_ids"] = kw["position_ids"].clone()
        elif calls["n"] == 1:
            grab["v_uncond"] = r[0][0].clone()
        calls["n"] += 1
        return r
    tr.forward = fwd

    # the starting noise and conditioning latents, by wrapping prepare_latents
    orig_prep = pipe.prepare_latents

    def prep(*args, **kw):
        r = orig_prep(*args, **kw)
        grab["start"] = r[0].clone()
        grab["mask"] = r[5].clone()
        return r
    pipe.prepare_latents = prep

    steps_seen = []
    stamps = []

    def on_step(p, i, t, kw):
        if a.dump_steps:
            save(a.out, f"step_{i:02d}", kw["latents"])
        steps_seen.append(float(t))
        torch.cuda.synchronize()
        stamps.append(time.time())
        return kw

    image = load_image(a.image) if a.image else None
    video = load_video(a.video) if a.video else None
    gen = torch.Generator("cpu").manual_seed(a.seed)
    torch.cuda.synchronize()
    t0 = time.time()
    act_kw = {"action": action, "num_frames": None, "height": None, "width": None} if action is not None else {
        "image": image if a.mode == "i2v" else None, "video": video if a.mode == "v2v" else None, "num_frames": frames, "height": a.height,
        "width": a.width}
    res = pipe(prompt=prompt, negative_prompt=negative, fps=a.fps, **act_kw,
               num_inference_steps=a.steps, guidance_scale=a.cfg, generator=gen, output_type="np",
               add_resolution_template=templates, add_duration_template=templates, enable_safety_check=False,
               callback_on_step_end=on_step, callback_on_step_end_tensor_inputs=["latents"])
    torch.cuda.synchronize()
    secs = time.time() - t0
    vid = res.video  # [F, H, W, 3] float in [0, 1]
    if res.action is not None:
        save(a.out, "actions", res.action[0])

    # the conditioning latents: what the mask keeps of the start
    m = grab["mask"].float()
    save(a.out, "mask", m.flatten())
    save(a.out, "start", grab["start"])
    for k, v in grab.items():
        if k in ("start", "mask"):
            continue
        save(a.out, "t0_" + k, v)
    np.save(os.path.join(a.out, "video.npy"), np.asarray(vid, dtype=np.float16))
    export_to_video(list(vid), os.path.join(a.out, "out.mp4"), fps=int(a.fps), macro_block_size=1) if frames > 1 else None
    if frames == 1:
        from PIL import Image
        Image.fromarray((np.asarray(vid[0]) * 255).round().clip(0, 255).astype(np.uint8)).save(os.path.join(a.out, "out.png"))
    sched = pipe.scheduler
    json.dump({"mode": a.mode, "prompt": prompt, "prompt_raw": prompt if action is not None else None, "chunk": a.chunk, "domain": a.domain,
               "tier": a.tier, "view_point": a.view, "actions": acts, "negative": negative, "width": a.width, "height": a.height, "frames": frames,
               "fps": a.fps, "steps": a.steps, "cfg": a.cfg, "shift": a.shift, "seed": a.seed, "templates": templates,
               "image": os.path.abspath(a.image) if a.image else None, "video": os.path.abspath(a.video) if a.video else None,
               "cond_ids": list(map(int, cond_ids)), "uncond_ids": list(map(int, uncond_ids)),
               "sigmas": [float(s) for s in sched.sigmas], "timesteps": [float(t) for t in sched.timesteps], "seconds": secs, "denoise_seconds": stamps[-1] - t0 if stamps else None,
               "peak_gib": torch.cuda.max_memory_allocated() / 2**30},
              open(os.path.join(a.out, "request.json"), "w"), indent=1)
    print(f"done in {secs:.1f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", file=sys.stderr)


if __name__ == "__main__":
    main()
