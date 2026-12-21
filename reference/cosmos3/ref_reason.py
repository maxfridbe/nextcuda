"""Cosmos3-Edge's reasoner as transformers runs it (Cosmos3EdgeForConditionalGeneration and Cosmos3EdgeProcessor,
transformers 5.27.1, bfloat16 on a GPU) - the reference for crates/cosmos3/src/reason.rs. Greedy, so the port's
tokens can be compared one for one. Never at run time.

    python -I ref_reason.py MODEL_DIR OUT_DIR --image PNG --prompt TEXT [--max-tokens N] [--no-thinking]

Dumps: reason.json (the prompt's ids, the image grid, the tokens written, the text), logits0.npy (the first written
token's logits, float32 [vocab]), image_embeds.npy (the projector's image tokens [n, 2048]).
"""

import argparse
import json
import os

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--image")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--no-thinking", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from PIL import Image
    from transformers import AutoProcessor, Cosmos3EdgeForConditionalGeneration

    proc = AutoProcessor.from_pretrained(a.model)
    model = Cosmos3EdgeForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    content = []
    if a.image:
        content.append({"type": "image", "image": Image.open(a.image).convert("RGB")})
    content.append({"type": "text", "text": a.prompt})
    msgs = [{"role": "user", "content": content}]
    inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                                      enable_thinking=not a.no_thinking).to("cuda")
    grab = {}
    if a.image:
        h = model.model.projector.register_forward_hook(lambda m, i, o: grab.setdefault("img", o.detach().float().cpu()))
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=a.max_tokens, do_sample=False, output_scores=True, return_dict_in_generate=True)
    ids = inputs["input_ids"][0].tolist()
    new = out.sequences[0][len(ids):].tolist()
    np.save(os.path.join(a.out, "logits0.npy"), out.scores[0][0].float().cpu().numpy())
    if "img" in grab:
        np.save(os.path.join(a.out, "image_embeds.npy"), grab["img"].numpy())
    json.dump({"prompt": a.prompt, "image": os.path.abspath(a.image) if a.image else None, "thinking": not a.no_thinking, "ids": ids,
               "grid": inputs["image_grid_thw"][0].tolist() if "image_grid_thw" in inputs else None, "tokens": new,
               "text": proc.decode(new, skip_special_tokens=False), "max_tokens": a.max_tokens},
              open(os.path.join(a.out, "reason.json"), "w"), indent=1)
    print(proc.decode(new, skip_special_tokens=False)[:2000])


if __name__ == "__main__":
    main()
