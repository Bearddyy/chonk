#!/usr/bin/env python3
"""Prefill and decode speed at context depths through a running gufo server (stage 7 baselines).

usage: bench_depth.py [--base URL] [--depths 0,4096,...] [--runs 3] [--gen 256] [--src DIR] [--sampled]
Context: C++ sources from --src (a coding-agent-like prompt), cut to about `depth` tokens, then a coding request.
Greedy unless --sampled (the model's defaults). Cache off, so every run prefills the whole prompt.
Prints one JSON line per run and a median line per depth.
"""
import argparse, glob, json, os, statistics, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:8080")
ap.add_argument("--depths", default="0,4096,16384,32768,131072")
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--gen", type=int, default=256)
ap.add_argument("--src", default="/work/ext/gufo/src")
ap.add_argument("--sampled", action="store_true")
a = ap.parse_args()
MODEL = json.loads(urllib.request.urlopen(a.base + "/v1/models", timeout=60).read())["data"][0]["id"]
files = sorted(glob.glob(os.path.join(a.src, "**", "*.cpp"), recursive=True))
corpus = ""
for f in files:
    corpus += f"\n// ===== {os.path.relpath(f, a.src)}\n" + open(f, errors="replace").read()
    if len(corpus) > 3_000_000:
        break
ASK = ("Write a Python function `parse_iso8601(s)` that parses an ISO-8601 date-time string (date, optional time, "
       "optional fraction and offset) without libraries, returning a tuple, plus unit tests.")
CHARS_PER_TOKEN = 3.9  # C++ in Tekken (measured: 4096 x 3.1 chars -> 3274 tokens); the server reports the real count

for depth in [int(d) for d in a.depths.split(",")]:
    ctx = corpus[: int(depth * CHARS_PER_TOKEN)]
    content = (f"Here is part of a C++ code base:\n```cpp\n{ctx}\n```\n\n" if depth else "") + ASK
    res = []
    for run in range(a.runs):
        body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": a.gen,
                "reasoning_effort": "low", "cache_prompt": False}
        if not a.sampled:
            body["temperature"] = 0
        t = time.time()
        out = json.loads(urllib.request.urlopen(urllib.request.Request(
            a.base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}),
            timeout=7200).read())
        u = out["usage"]
        r = {"depth": depth, "run": run, "prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
             "prefill_tps": round(u.get("prompt_tokens_per_second", 0), 1),
             "decode_tps": round(u.get("completion_tokens_per_second", 0), 2), "seconds": round(time.time() - t, 1)}
        print(json.dumps(r), flush=True)
        res.append(r)
    print(json.dumps({"depth": depth, "prompt_tokens": res[0]["prompt_tokens"],
                      "median_prefill_tps": statistics.median(x["prefill_tps"] for x in res),
                      "median_decode_tps": statistics.median(x["decode_tps"] for x in res),
                      "runs": a.runs, "sampled": a.sampled}), flush=True)
