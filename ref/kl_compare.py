#!/usr/bin/env python3
"""KL(P||Q) and top-1 agreement between two teacher-forced f16 logit dumps ([positions][vocab]).

usage: kl_compare.py P.f16 Q.f16 [vocab]   (P is the reference)
"""
import sys

import numpy as np
import torch

vocab = int(sys.argv[3]) if len(sys.argv) > 3 else 262144
p = torch.from_numpy(np.fromfile(sys.argv[1], dtype=np.float16).reshape(-1, vocab)).float()
q = torch.from_numpy(np.fromfile(sys.argv[2], dtype=np.float16).reshape(-1, vocab)).float()
n = min(len(p), len(q))
p, q = p[:n], q[:n]
lp, lq = torch.log_softmax(p, -1), torch.log_softmax(q, -1)
kl = (lp.exp() * (lp - lq)).sum(-1)
top1 = (p.argmax(-1) == q.argmax(-1)).float()
print({"positions": n, "kl_mean": round(kl.mean().item(), 6), "kl_p99": round(kl.quantile(0.99).item(), 6),
       "kl_max": round(kl.max().item(), 5), "top1_agree": round(top1.mean().item(), 4),
       "ref_entropy_mean": round(-(lp.exp() * lp).sum(-1).mean().item(), 4)})
