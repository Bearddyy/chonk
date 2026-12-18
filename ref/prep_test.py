#!/usr/bin/env python3
"""Synthetic test images and mistral-common's preprocessing of them, for the C++ port (probe --prep-image).
usage: prep_test.py make DIR | compare DIR"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs

SIZES = {"up_x": (1000, 700), "down_area": (2000, 1500), "down_2x": (3080, 3080), "tiny": (50, 30),
         "mixed": (1500, 40), "alpha": (300, 200), "exact": (448, 336)}
cmd, d = sys.argv[1], sys.argv[2]
enc = ImageEncoder(ImageConfig(14, 1540, 2), SpecialImageIDs(10, 12, 13))
rng = np.random.default_rng(0)
for name, (w, h) in SIZES.items():
    path = os.path.join(d, name + ".png")
    if cmd == "make":
        os.makedirs(os.path.join(d, name), exist_ok=True)
        arr = rng.integers(0, 256, (h, w, 4 if name == "alpha" else 3), dtype=np.uint8)
        if name == "down_2x":  # compressible (gufo caps encoded images at 20 MB)
            arr = (np.add.outer(np.arange(h), np.arange(w))[:, :, None] * np.array([1, 3, 7]) % 256).astype(np.uint8)
        img = Image.fromarray(arr, "RGBA" if name == "alpha" else "RGB")
        ImageDraw.Draw(img).ellipse((w // 4, h // 4, 3 * w // 4, 3 * h // 4), fill=(200, 40, 40, 255))
        img.save(path)
        e = enc(ImageChunk(image=Image.open(path)))
        np.save(os.path.join(d, name, "ref_pixels.npy"), e.image.astype(np.float32))
    else:
        ref = np.load(os.path.join(d, name, "ref_pixels.npy"))
        W, H = map(int, open(os.path.join(d, name, "size.txt")).read().split())
        got = np.fromfile(os.path.join(d, name, "pixels.f32"), dtype=np.float32).reshape(3, H, W)
        if got.shape != ref.shape:
            print(name, "SHAPE", got.shape, ref.shape)
            continue
        diff = np.abs(got - ref)
        print(f"{name:10s} {W}x{H} max abs diff {diff.max():.2e} mean {diff.mean():.2e}")
