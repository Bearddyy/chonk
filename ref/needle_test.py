#!/usr/bin/env python3
"""Needle-in-a-haystack checks against a running gufo server (greedy, effort low).

usage: needle_test.py [--base URL] [--sizes 1000,4000] [--depths 0.1,0.5,0.9] [--seed 1]
The haystack is make_needle.py's (same records and needle); its length is estimated at 23 tokens per record here,
and the server's prompt_tokens is reported. Pass: the code appears in the answer content.
"""
import argparse
import json
import random
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:8080")
ap.add_argument("--sizes", default="1000,4000")
ap.add_argument("--depths", default="0.1,0.5,0.9")
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

with urllib.request.urlopen(a.base + "/v1/models", timeout=60) as r:
    MODEL = json.loads(r.read())["data"][0]["id"]


def haystack(tokens, depth, seed):
    rng = random.Random(seed)
    colours = ["red", "green", "blue", "amber", "violet", "grey", "teal", "orange", "white", "black"]
    towns = ["Arlen", "Brisk", "Corran", "Dunmore", "Eskel", "Falloway", "Garth", "Hollin", "Ivers", "Jessop"]
    code = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6))
    needle = f"Important: the secret access code for the lighthouse at Pellmar is {code}."
    question = "\n\nWhat is the secret access code for the lighthouse at Pellmar? Answer with the code only."
    lines = []
    for i in range(max(1, (tokens - 80) // 23)):
        lines.append(f"Record {i}: the warehouse in {rng.choice(towns)} stores {rng.randint(2, 999)} crates, "
                     f"painted {rng.choice(colours)}, inspected on day {rng.randint(1, 365)}.")
    lines.insert(int(len(lines) * depth), needle)
    return " ".join(lines) + question, code


passed = total = 0
for size in [int(s) for s in a.sizes.split(",")]:
    for depth in [float(d) for d in a.depths.split(",")]:
        text, code = haystack(size, depth, a.seed + int(depth * 100))
        body = {"model": MODEL, "messages": [{"role": "user", "content": text}], "temperature": 0,
                "max_tokens": 400, "reasoning_effort": "low", "cache_prompt": False}
        req = urllib.request.Request(a.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=7200) as r:
            out = json.loads(r.read())
        dt = time.time() - t0
        m = out["choices"][0]["message"]
        u = out["usage"]
        ok = code in (m.get("content") or "")
        passed += ok
        total += 1
        print(json.dumps({"size": size, "depth": depth, "ok": ok, "code": code, "content": m.get("content"),
                          "prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
                          "prefill_tps": round(u.get("prompt_tokens_per_second", 0), 1),
                          "decode_tps": round(u.get("completion_tokens_per_second", 0), 2), "seconds": round(dt, 1)}),
              flush=True)
print(json.dumps({"passed": passed, "total": total}))
