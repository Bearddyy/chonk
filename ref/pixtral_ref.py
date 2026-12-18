#!/usr/bin/env python3
"""CPU reference for NemoChonk's Pixtral vision tower (30 layers) + patch merger + adapter.

Written from vLLM's pixtral.py (VisionTransformer, PatchMerger, VisionLanguageAdapter) as wrapped by
Mistral5-NemoChonk-Preview (mistral_large5/nvidia/model.py: GELU tanh, pre_mm_projector_norm eps = text norm_eps)
and mistral_common's ImageEncoder (resize to a multiple of 28 with cv2 INTER_AREA, CLIP mean/std).

usage: pixtral_ref.py --weights DIR --image PNG --out DIR [--mode f32|bf16]
Writes tokens.json (the image's [IMG]/[IMG_BREAK]/[IMG_END] tokens and grid), pixels.npy (C,H,W float32, the
processed image) and embeds.npy ([h*w][3072] float32, the rows that replace the [IMG] tokens).
Also --make-test PNG writes a synthetic test image (shapes and text).
"""
import argparse, json, math, os, sys

import numpy as np


def make_test(path):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (448, 336), (245, 245, 235))
    d = ImageDraw.Draw(img)
    d.ellipse((30, 40, 170, 180), fill=(220, 30, 30))
    d.rectangle((250, 60, 400, 210), fill=(30, 60, 210))
    d.polygon([(110, 300), (190, 200), (270, 300)], fill=(40, 170, 60))
    try:
        font = ImageFont.load_default(size=40)
    except TypeError:
        font = ImageFont.load_default()
    d.text((300, 250), "42", fill=(0, 0, 0), font=font)
    img.save(path)


ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="/home/dan/repos/chonk/weights")
ap.add_argument("--image")
ap.add_argument("--out")
ap.add_argument("--mode", default="f32", choices=["f32", "bf16"])
ap.add_argument("--make-test")
ap.add_argument("--threads", type=int, default=16)
a = ap.parse_args()
if a.make_test:
    make_test(a.make_test)
    sys.exit(0)

import torch
from PIL import Image
from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs
from safetensors import safe_open

torch.set_num_threads(a.threads)
params = json.load(open(os.path.join(a.weights, "params.json")))
vc = params["vision_encoder"]
D, L, NH, FF, P, M = vc["hidden_size"], vc["num_hidden_layers"], vc["num_attention_heads"], vc["intermediate_size"], \
    vc["patch_size"], vc["spatial_merge_size"]
HD = D // NH
enc = ImageEncoder(ImageConfig(P, vc["max_image_size"], M),
                   SpecialImageIDs(vc["image_token_id"], vc["image_break_token_id"], vc["image_end_token_id"]))
image = Image.open(a.image)
encoding = enc(ImageChunk(image=image))
pixels = encoding.image.astype(np.float32)  # (3, H, W)
H, W = pixels.shape[1] // P, pixels.shape[2] // P
os.makedirs(a.out, exist_ok=True)
json.dump({"tokens": encoding.tokens, "grid_h": H, "grid_w": W, "size": [pixels.shape[2], pixels.shape[1]],
           "source_size": list(image.size)}, open(os.path.join(a.out, "tokens.json"), "w"))
np.save(os.path.join(a.out, "pixels.npy"), pixels)
pixels.tofile(os.path.join(a.out, "pixels.f32"))
open(os.path.join(a.out, "size.txt"), "w").write(f"{pixels.shape[2]} {pixels.shape[1]}\n")

index = json.load(open(os.path.join(a.weights, "consolidated.safetensors.index.json")))["weight_map"]
dt = torch.float32 if a.mode == "f32" else torch.bfloat16


def w(name):
    with safe_open(os.path.join(a.weights, index[name]), "pt") as f:
        return f.get_tensor(name).to(dt)


def rms(x, g, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(dt) * g


def lin(x, wt):
    return (x.float() @ wt.float().T).to(dt) if dt == torch.bfloat16 else x @ wt.T


# patch_conv as a linear over (c, y, x) patches, patches in raster order.
x = torch.from_numpy(pixels).to(dt)
patches = x.reshape(3, H, P, W, P).permute(1, 3, 0, 2, 4).reshape(H * W, 3 * P * P)
h = lin(patches, w("vision_encoder.patch_conv.weight").reshape(D, -1))
h = rms(h, w("vision_encoder.ln_pre.weight"), 1e-5)
np.save(os.path.join(a.out, "h_layer0.npy"), h.float().numpy())

# 2-D RoPE: freqs over head_dim pairs; pair i < HD/4 rotates by row * freqs[2i], else col * freqs[2(i-HD/4)+1].
freqs = 1.0 / (vc["rope_theta"] ** (torch.arange(0, HD, 2).float() / HD))
rows = torch.arange(H).repeat_interleave(W).float()
cols = torch.arange(W).repeat(H).float()
ang = torch.cat([rows[:, None] * freqs[None, ::2], cols[:, None] * freqs[None, 1::2]], dim=-1)  # [N][HD/2]
cos, sin = torch.cos(ang), torch.sin(ang)


def rope(t):  # t [N][NH][HD]
    tf = t.float().reshape(t.shape[0], NH, HD // 2, 2)
    re, im = tf[..., 0], tf[..., 1]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.stack((re * c - im * s, re * s + im * c), -1).reshape(t.shape).to(dt)


N = H * W
for l in range(L):
    pre = f"vision_encoder.transformer.layers.{l}."
    hn = rms(h, w(pre + "attention_norm.weight"), 1e-5)
    q = rope(lin(hn, w(pre + "attention.wq.weight")).reshape(N, NH, HD))
    k = rope(lin(hn, w(pre + "attention.wk.weight")).reshape(N, NH, HD))
    v = lin(hn, w(pre + "attention.wv.weight")).reshape(N, NH, HD)
    att = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(0, 1), k.float().transpose(0, 1), v.float().transpose(0, 1)).transpose(0, 1)
    h = h + lin(att.to(dt).reshape(N, D), w(pre + "attention.wo.weight"))
    hn = rms(h, w(pre + "ffn_norm.weight"), 1e-5)
    g = lin(hn, w(pre + "feed_forward.w1.weight"))
    u = lin(hn, w(pre + "feed_forward.w3.weight"))
    act = (torch.nn.functional.silu(g.float()) * u.float()).to(dt)
    h = h + lin(act, w(pre + "feed_forward.w2.weight"))
    if l in (0, 1, 3, 9, 19):
        np.save(os.path.join(a.out, f"h_layer{l + 1}.npy"), h.float().numpy())
    print(f"layer {l} done", file=sys.stderr, flush=True)

h = rms(h, w("pre_mm_projector_norm.weight"), params["norm_eps"])
# PatchMerger: each 2x2 block -> one row, channel-major (d * 4 + (dy * 2 + dx)).
grid = torch.arange(N).reshape(H // M, M, W // M, M).permute(0, 2, 1, 3).reshape(-1, M * M)
merged = h[grid].transpose(1, 2).reshape(grid.shape[0], -1)
h = lin(merged, w("patch_merger.merging_layer.weight"))
h = lin(h, w("vision_language_adapter.w_in.weight"))
h = torch.nn.functional.gelu(h.float(), approximate="tanh").to(dt)
h = lin(h, w("vision_language_adapter.w_out.weight"))
np.save(os.path.join(a.out, "embeds.npy"), h.float().numpy())
print(json.dumps({"grid": [H, W], "rows": h.shape[0], "norm_mean": float(h.float().norm(dim=-1).mean())}))
