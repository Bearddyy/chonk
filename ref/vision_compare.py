#!/usr/bin/env python3
"""Compare GPU vision rows (DIR/gpu_embeds.bf16) with reference embeds.npy files: cosine and relative error."""
import sys
import numpy as np

gpu_dir, refs = sys.argv[1], sys.argv[2:]
raw = np.fromfile(f"{gpu_dir}/gpu_embeds.bf16", dtype=np.uint16)
g = (raw.astype(np.uint32) << 16).view(np.float32).reshape(-1, 3072)
for r in refs:
    e = np.load(r)
    cos = (g * e).sum(1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(e, axis=1))
    rel = np.linalg.norm(g - e) / np.linalg.norm(e)
    print(f"{r}: rows {g.shape[0]}/{e.shape[0]} cos min {cos.min():.6f} mean {cos.mean():.6f} rel {rel:.5f}")
