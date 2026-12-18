#!/usr/bin/env python3
"""Aggregate decode throughput with N simultaneous requests through a running gufo server.

usage: concurrency_bench.py [--base URL] [--seats 1,2,4] [--gen 384] [--depth 0] [--sampled]
Each seat sends a different coding request (distinct prompts, cache off) at the same moment. Per level it prints
each request's server-reported decode tok/s and the aggregate: completion tokens of all seats / wall time from the
first prefill's end to the last completion (prefill excluded as far as the server reports it).
"""
import argparse, concurrent.futures as cf, glob, json, os, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:8080")
ap.add_argument("--seats", default="1,2,4")
ap.add_argument("--gen", type=int, default=384)
ap.add_argument("--depth", type=int, default=0, help="approximate prompt tokens of C++ context per seat")
ap.add_argument("--src", default="/work/ext/gufo/src")
ap.add_argument("--sampled", action="store_true")
a = ap.parse_args()
MODEL = json.loads(urllib.request.urlopen(a.base + "/v1/models", timeout=60).read())["data"][0]["id"]
ASKS = [
    "Write a Python function `parse_iso8601(s)` that parses ISO-8601 date-times without libraries, with unit tests.",
    "Write a C function that reverses a singly linked list in place, plus a small test harness.",
    "Implement an LRU cache class in Python with O(1) get and put, and explain the design briefly.",
    "Write a Rust function that tokenizes arithmetic expressions with + - * / ( ) and numbers, with tests.",
    "Write a JavaScript debounce and throttle implementation with comments and usage examples.",
    "Write a Go HTTP handler that serves JSON from an in-memory map with a mutex, plus a test.",
    "Implement binary search over a sorted array in C++ templates, handling duplicates, with tests.",
    "Write a bash script that finds the ten largest files under a directory and prints human sizes.",
]
corpus = ""
if a.depth:
    for f in sorted(glob.glob(os.path.join(a.src, "**", "*.cpp"), recursive=True)):
        corpus += f"\n// ===== {os.path.relpath(f, a.src)}\n" + open(f, errors="replace").read()
        if len(corpus) > 8 * a.depth * 4:
            break


def one(i):
    ctx = corpus[i * int(a.depth * 3.9):(i + 1) * int(a.depth * 3.9)] if a.depth else ""
    content = (f"Here is part of a C++ code base:\n```cpp\n{ctx}\n```\n\n" if ctx else "") + ASKS[i % len(ASKS)]
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": a.gen,
            "reasoning_effort": "low", "cache_prompt": False}
    if not a.sampled:
        body["temperature"] = 0
    t0 = time.time()
    out = json.loads(urllib.request.urlopen(urllib.request.Request(
        a.base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}),
        timeout=7200).read())
    t1 = time.time()
    u = out["usage"]
    pre = u["prompt_tokens"] / u["prompt_tokens_per_second"] if u.get("prompt_tokens_per_second") else 0.0
    return {"seat": i, "prompt": u["prompt_tokens"], "gen": u["completion_tokens"],
            "decode_tps": round(u.get("completion_tokens_per_second", 0), 2), "start": t0, "prefill_s": pre, "end": t1}


for n in [int(x) for x in a.seats.split(",")]:
    with cf.ThreadPoolExecutor(n) as ex:
        res = list(ex.map(one, range(n)))
    start = min(r["start"] + r["prefill_s"] for r in res)
    wall = max(r["end"] for r in res) - start
    gen = sum(r["gen"] for r in res)
    for r in res:
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
                          if k not in ("start", "end")}), flush=True)
    print(json.dumps({"seats": n, "total_gen": gen, "wall_s": round(wall, 1), "aggregate_tps": round(gen / wall, 1),
                      "per_seat_tps": [r["decode_tps"] for r in res], "depth": a.depth, "sampled": a.sampled}),
          flush=True)
