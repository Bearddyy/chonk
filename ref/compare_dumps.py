#!/usr/bin/env python3
"""Compare GPU per-block dumps (nemochonk_probe --dump) with the CPU reference dumps (nemochonk_ref.py --dump).

Usage: compare_dumps.py REF_DIR GPU_DIR
Reports per block: relative L2 and cosine of the mixer output and of the streams, and MoE id agreement,
over every position both sides dumped.
"""
import glob
import os
import re
import sys

import numpy as np
import torch


def load_gpu(path):
    raw = open(path, "rb").read()
    T, Dm, NS, nids = np.frombuffer(raw[:16], dtype=np.int32)
    off = 16
    mo = np.frombuffer(raw[off:off + T * Dm * 2], dtype=np.uint16); off += T * Dm * 2
    st = np.frombuffer(raw[off:off + T * NS * Dm * 2], dtype=np.uint16); off += T * NS * Dm * 2
    ids = np.frombuffer(raw[off:off + nids * 4], dtype=np.int32)
    bf = lambda a: torch.from_numpy(a.astype(np.int32) << 16).view(torch.float32)
    return bf(mo).reshape(T, Dm), bf(st).reshape(T, NS, Dm), torch.from_numpy(ids.copy()).reshape(T, -1) if nids else None


def by_block(d, pat):
    out = {}
    for p in glob.glob(os.path.join(d, "blk" + pat)):
        m = re.search(r"blk(\d+)_pos(\d+)\.", p)
        out.setdefault(int(m.group(1)), []).append((int(m.group(2)), p))
    return out


def stats(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    rel = float((a - b).norm() / (b.norm() + 1e-30))
    cos = float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-30))
    return rel, cos


MAXPOS = int(sys.argv[3]) if len(sys.argv) > 3 else 1 << 30
ref, gpu = by_block(sys.argv[1], "*.pt"), by_block(sys.argv[2], "*.bin")
print(f"{'blk':>3} {'mixer rel':>10} {'mixer cos':>10} {'stream rel':>10} {'stream cos':>10} {'ids eq':>7}")
for b in sorted(ref):
    # assemble per-position rows on both sides
    R = {}
    for p0, path in ref[b]:
        d = torch.load(path)
        for t in range(d["mixer_out"].shape[0]):
            ids = d.get(next((k for k in d if k.endswith("_ids")), ""), None)
            R[p0 + t] = (d["mixer_out"][t].float(), d["streams"][t].float(), None if ids is None else ids[t])
    G = {}
    for p0, path in gpu.get(b, []):
        mo, st, ids = load_gpu(path)
        for t in range(mo.shape[0]):
            G[p0 + t] = (mo[t], st[t], None if ids is None else ids[t])
    pos = sorted(p for p in set(R) & set(G) if p < MAXPOS)
    if not pos:
        continue
    m_rel, m_cos = stats(torch.stack([G[p][0] for p in pos]), torch.stack([R[p][0] for p in pos]))
    s_rel, s_cos = stats(torch.stack([G[p][1] for p in pos]), torch.stack([R[p][1] for p in pos]))
    ideq = ""
    if R[pos[0]][2] is not None and G[pos[0]][2] is not None:
        same = sum(len(set(R[p][2].tolist()) & set(G[p][2].tolist())) for p in pos)
        ideq = f"{same / (10 * len(pos)):.3f}"
    print(f"{b:3d} {m_rel:10.2e} {m_cos:10.6f} {s_rel:10.2e} {s_cos:10.6f} {ideq:>7}")
