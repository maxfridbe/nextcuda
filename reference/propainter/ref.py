"""ProPainter (video inpainting) on the CPU in float32 - the reference for nextcuda's engine (image/propainter): the
official pipeline (github.com/sczhou/ProPainter @ 3267825: inference_propainter.py's video_inpainting path,
model/propainter.py's InpaintGenerator, model/recurrent_flow_completion.py, model/modules/flow_comp_raft.py and RAFT/)
run as it is, its modules loaded from the source tree; this file only reads the inputs, runs the same steps in the same
order with the same settings and dumps what each stage made. Nothing of the model is reimplemented here.

The inputs are a directory of frames and one of masks (PNG, the same count and size, the size a multiple of 8: the
script does not resize), read as inference_propainter.py reads them (cv2 BGR -> RGB; masks through PIL 'L',
scipy's binary_dilation `--mask_dilation` times for both the flow masks and the dilated masks).

    CUDA_VISIBLE_DEVICES= python -I ref.py --src PROPAINTER_SRC --weights DIR --frames PNG_DIR --masks PNG_DIR --out DIR
        [--subvideo_length 80] [--neighbor_length 10] [--ref_stride 10] [--raft_iter 20] [--mask_dilation 4]

Dumps (DIR, .npy float32 unless said):
  frames [T, 3, H, W] in [-1, 1]; flow_masks, masks [T, 1, H, W] (0 / 1); frames_u8 [T, H, W, 3] and masks_raw [T, H, W]
    uint8 (the inputs as read, before the dilation)
  RAFT, the first pair forward (frame 0 -> 1): raft_fmap1, raft_fmap2 [256, H/8, W/8], raft_cnet [256, H/8, W/8]
    (the context network's output before its split), raft_delta0 [2, H/8, W/8] (the first iteration's flow update),
    raft_up0 [2, H, W] (the first iteration's upsampled flow); flows_f, flows_b [T-1, 2, H, W] (every pair)
  flow completion, its first sub-video forward: fc_x [32, t, H/2, W/2] (the downsample), fc_e1, fc_e2, fc_mid,
    fc_prop [t, 128, H/8, W/8], fc_flow [t, 2, H, W]; pred_f, pred_b [T-1, 2, H, W] (completed and combined)
  image propagation: upd_frames [T, 3, H, W], upd_masks [T, 1, H, W]
  the generator's first two windows (w0, w1): wK_ids (int64: the neighbour then the reference frames), wK_enc
    [t, 128, H/4, W/4], wK_prop [l_t, 128, H/4, W/4] (after the feature propagation), wK_ss [1, t, fh, fw, 512],
    wK_tb0, wK_tb7 (the transformer's blocks 0 and 7), wK_sc [t, 128, H/4, W/4], wK_dec [l_t, 3, H, W] (before tanh),
    wK_img [l_t, 3, H, W] (after tanh)
  comp [T, H, W, 3] uint8 (the finished frames, as inference_propainter.py composes them); comp_NNNN.png
"""
import argparse
import os
import sys

import numpy as np
import torch

torch.set_grad_enabled(False)

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--weights", required=True)
p.add_argument("--frames", required=True)
p.add_argument("--masks", required=True)
p.add_argument("--out", required=True)
p.add_argument("--subvideo_length", type=int, default=80)
p.add_argument("--neighbor_length", type=int, default=10)
p.add_argument("--ref_stride", type=int, default=10)
p.add_argument("--raft_iter", type=int, default=20)
p.add_argument("--mask_dilation", type=int, default=4)
a = p.parse_args()

sys.path.insert(0, a.src)
os.chdir(a.src)
import cv2  # noqa: E402
import scipy.ndimage  # noqa: E402
from PIL import Image  # noqa: E402

import inference_propainter as ip  # noqa: E402  (its helpers: read_mask, get_ref_index, to_tensors)
from model.modules.flow_comp_raft import RAFT_bi  # noqa: E402
from model.recurrent_flow_completion import RecurrentFlowCompleteNet  # noqa: E402
from model.propainter import InpaintGenerator  # noqa: E402

os.makedirs(a.out, exist_ok=True)


def dump(name, t):
    t = t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    if t.dtype == np.float64 or t.dtype == np.float16:
        t = t.astype(np.float32)
    np.save(os.path.join(a.out, name + ".npy"), t)


# hooks: a module's output on its Nth call
calls = {}


def hook(module, name, want, pick=lambda o: o):
    def f(_m, _i, o):
        n = calls.get(name, 0)
        calls[name] = n + 1
        if n in want:
            dump(want[n], pick(o))
    module.register_forward_hook(f)


# ---- inputs, as inference_propainter.py reads them ----
names = sorted(os.listdir(a.frames))
frames = [Image.fromarray(cv2.cvtColor(cv2.imread(os.path.join(a.frames, n)), cv2.COLOR_BGR2RGB)) for n in names]
w, h = frames[0].size
assert w % 8 == 0 and h % 8 == 0, "the frames' size must be a multiple of 8 (this reference does not resize)"
flow_masks, masks_dilated = ip.read_mask(a.masks, len(frames), (w, h), flow_mask_dilates=a.mask_dilation, mask_dilates=a.mask_dilation)
frames_inp = [np.array(f).astype(np.uint8) for f in frames]
frames = ip.to_tensors()(frames).unsqueeze(0) * 2 - 1
flow_masks = ip.to_tensors()(flow_masks).unsqueeze(0)
masks_dilated = ip.to_tensors()(masks_dilated).unsqueeze(0)
dump("frames", frames[0]); dump("flow_masks", flow_masks[0]); dump("masks", masks_dilated[0])
dump("frames_u8", np.stack(frames_inp))
dump("masks_raw", np.stack([np.array(Image.open(os.path.join(a.masks, n)).convert('L')) for n in sorted(os.listdir(a.masks))]))

fix_raft = RAFT_bi(os.path.join(a.weights, "raft-things.pth"), "cpu")
fix_flow_complete = RecurrentFlowCompleteNet(os.path.join(a.weights, "recurrent_flow_completion.pth"))
fix_flow_complete.eval()
model = InpaintGenerator(model_path=os.path.join(a.weights, "ProPainter.pth"))
model.eval()

r = fix_raft.fix_raft
hook(r.fnet, "fnet", {0: "raft_fmap1"}, lambda o: o[0][0])
hook(r.fnet, "fnet2", {0: "raft_fmap2"}, lambda o: o[1][0])
hook(r.cnet, "cnet", {0: "raft_cnet"}, lambda o: o[0])
hook(r.update_block, "upd", {0: "raft_delta0"}, lambda o: o[2][0])
_up = r.upsample_flow
_n_up = [0]


def upsample_flow(flow, mask):
    o = _up(flow, mask)
    if _n_up[0] == 0:
        dump("raft_up0", o[0])
    _n_up[0] += 1
    return o


r.upsample_flow = upsample_flow
fc = fix_flow_complete
hook(fc.downsample, "fc_x", {0: "fc_x"}, lambda o: o[0])
hook(fc.encoder1, "fc_e1", {0: "fc_e1"}, lambda o: o[0])
hook(fc.encoder2, "fc_e2", {0: "fc_e2"}, lambda o: o[0])
hook(fc.mid_dilation, "fc_mid", {0: "fc_mid"}, lambda o: o[0])
hook(fc.feat_prop_module, "fc_prop", {0: "fc_prop"}, lambda o: o[0])
hook(fc.upsample, "fc_flow", {0: "fc_flow"})
for k in (0, 1):
    hook(model.encoder, f"enc{k}", {k: f"w{k}_enc"})
    hook(model.feat_prop_module, f"prop{k}", {k: f"w{k}_prop"}, lambda o: o[2][0])
    hook(model.ss, f"ss{k}", {k: f"w{k}_ss"})
    hook(model.transformers.transformer[0], f"tb0{k}", {k: f"w{k}_tb0"})
    hook(model.transformers.transformer[7], f"tb7{k}", {k: f"w{k}_tb7"})
    hook(model.sc, f"sc{k}", {k: f"w{k}_sc"})
    hook(model.decoder, f"dec{k}", {k: f"w{k}_dec"})

video_length = frames.size(1)
# ---- flow (RAFT, float32), in the official short clips ----
short_clip_len = 12 if w <= 640 else 8 if w <= 720 else 4 if w <= 1280 else 2
ff, fb = [], []
for f in range(0, video_length, short_clip_len):
    end_f = min(video_length, f + short_clip_len)
    x, y = fix_raft(frames[:, f:end_f] if f == 0 else frames[:, f - 1:end_f], iters=a.raft_iter)
    ff.append(x); fb.append(y)
gt_flows_bi = (torch.cat(ff, dim=1), torch.cat(fb, dim=1))
dump("flows_f", gt_flows_bi[0][0]); dump("flows_b", gt_flows_bi[1][0])

# ---- flow completion, in sub-videos (inference_propainter.py's loop) ----
flow_length = gt_flows_bi[0].size(1)
if flow_length > a.subvideo_length:
    pf, pb = [], []
    pad_len = 5
    for f in range(0, flow_length, a.subvideo_length):
        s_f = max(0, f - pad_len)
        e_f = min(flow_length, f + a.subvideo_length + pad_len)
        pad_len_s = max(0, f) - s_f
        pad_len_e = e_f - min(flow_length, f + a.subvideo_length)
        sub, _ = fc.forward_bidirect_flow((gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f]), flow_masks[:, s_f:e_f + 1])
        sub = fc.combine_flow((gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f]), sub, flow_masks[:, s_f:e_f + 1])
        pf.append(sub[0][:, pad_len_s:e_f - s_f - pad_len_e]); pb.append(sub[1][:, pad_len_s:e_f - s_f - pad_len_e])
    pred_flows_bi = (torch.cat(pf, dim=1), torch.cat(pb, dim=1))
else:
    pred_flows_bi, _ = fc.forward_bidirect_flow(gt_flows_bi, flow_masks)
    pred_flows_bi = fc.combine_flow(gt_flows_bi, pred_flows_bi, flow_masks)
dump("pred_f", pred_flows_bi[0][0]); dump("pred_b", pred_flows_bi[1][0])

# ---- image propagation ----
masked_frames = frames * (1 - masks_dilated)
sub_len = min(100, a.subvideo_length)
if video_length > sub_len:
    uf, um = [], []
    pad_len = 10
    for f in range(0, video_length, sub_len):
        s_f = max(0, f - pad_len)
        e_f = min(video_length, f + sub_len + pad_len)
        pad_len_s = max(0, f) - s_f
        pad_len_e = e_f - min(video_length, f + sub_len)
        b, t, _, _, _ = masks_dilated[:, s_f:e_f].size()
        sub = (pred_flows_bi[0][:, s_f:e_f - 1], pred_flows_bi[1][:, s_f:e_f - 1])
        prop, upd = model.img_propagation(masked_frames[:, s_f:e_f], sub, masks_dilated[:, s_f:e_f], 'nearest')
        upd_f = frames[:, s_f:e_f] * (1 - masks_dilated[:, s_f:e_f]) + prop.view(b, t, 3, h, w) * masks_dilated[:, s_f:e_f]
        uf.append(upd_f[:, pad_len_s:e_f - s_f - pad_len_e]); um.append(upd.view(b, t, 1, h, w)[:, pad_len_s:e_f - s_f - pad_len_e])
    updated_frames, updated_masks = torch.cat(uf, dim=1), torch.cat(um, dim=1)
else:
    b, t, _, _, _ = masks_dilated.size()
    prop, upd = model.img_propagation(masked_frames, pred_flows_bi, masks_dilated, 'nearest')
    updated_frames = frames * (1 - masks_dilated) + prop.view(b, t, 3, h, w) * masks_dilated
    updated_masks = upd.view(b, t, 1, h, w)
dump("upd_frames", updated_frames[0]); dump("upd_masks", updated_masks[0])

# ---- feature propagation + transformer, window by window ----
comp_frames = [None] * video_length
neighbor_stride = a.neighbor_length // 2
ref_num = a.subvideo_length // a.ref_stride if video_length > a.subvideo_length else -1
for k, f in enumerate(range(0, video_length, neighbor_stride)):
    neighbor_ids = list(range(max(0, f - neighbor_stride), min(video_length, f + neighbor_stride + 1)))
    ref_ids = ip.get_ref_index(f, neighbor_ids, video_length, a.ref_stride, ref_num)
    if k < 2:
        dump(f"w{k}_ids", np.array(neighbor_ids + ref_ids, dtype=np.int64))
    sel_imgs = updated_frames[:, neighbor_ids + ref_ids]
    sel_masks = masks_dilated[:, neighbor_ids + ref_ids]
    sel_upd = updated_masks[:, neighbor_ids + ref_ids]
    sel_flows = (pred_flows_bi[0][:, neighbor_ids[:-1]], pred_flows_bi[1][:, neighbor_ids[:-1]])
    l_t = len(neighbor_ids)
    pred_img = model(sel_imgs, sel_flows, sel_masks, sel_upd, l_t).view(-1, 3, h, w)
    if k < 2:
        dump(f"w{k}_img", pred_img)
    pred_img = ((pred_img + 1) / 2).cpu().permute(0, 2, 3, 1).numpy() * 255
    binary_masks = masks_dilated[0, neighbor_ids].cpu().permute(0, 2, 3, 1).numpy().astype(np.uint8)
    for i, idx in enumerate(neighbor_ids):
        img = np.array(pred_img[i]).astype(np.uint8) * binary_masks[i] + frames_inp[idx] * (1 - binary_masks[i])
        if comp_frames[idx] is None:
            comp_frames[idx] = img
        else:
            comp_frames[idx] = comp_frames[idx].astype(np.float32) * 0.5 + img.astype(np.float32) * 0.5
        comp_frames[idx] = comp_frames[idx].astype(np.uint8)
    print(f"window {k} (frame {f}) done", flush=True)

comp = np.stack(comp_frames)
dump("comp", comp)
for i, c in enumerate(comp_frames):
    cv2.imwrite(os.path.join(a.out, f"comp_{i:04d}.png"), cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
print("done:", a.out)
