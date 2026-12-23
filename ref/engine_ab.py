#!/usr/bin/env python3
"""Engine-neutral OpenAI-API benchmark (client-side timing, streaming), for comparing gufo with other servers.

usage: engine_ab.py --base URL --model ID [--src DIR] [--tests single,depth,conc] [--gen 512] [--tag NAME]
Every prompt starts with a unique run id so no server can reuse a cached prefix. Timing per request:
  prefill_tps = prompt_tokens / time to the first streamed token (reasoning or content)
  decode_tps  = (completion_tokens - 1) / (last token time - first token time)
Concurrent rows: aggregate = all completion tokens / (last end - earliest first token).
"""
import argparse, concurrent.futures as cf, glob, json, os, time, urllib.request, uuid

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--src", default="/home/dan/repos/chonk/ext/gufo/src")
ap.add_argument("--tests", default="single,depth,conc")
ap.add_argument("--gen", type=int, default=512)
ap.add_argument("--depths", default="16384,65536,131072")
ap.add_argument("--effort", default="low")
ap.add_argument("--tag", default="")
a = ap.parse_args()

ASKS = [
    "Write a Python function `parse_iso8601(s)` that parses ISO-8601 date-times without libraries, with unit tests.",
    "Write a C function that reverses a singly linked list in place, plus a small test harness.",
    "Implement an LRU cache class in Python with O(1) get and put, and explain the design briefly.",
    "Write a Rust function that tokenizes arithmetic expressions with + - * / ( ) and numbers, with tests.",
]
corpus = ""
for f in sorted(glob.glob(os.path.join(a.src, "**", "*.cpp"), recursive=True)):
    corpus += f"\n// ===== {os.path.relpath(f, a.src)}\n" + open(f, errors="replace").read()
    if len(corpus) > 4 * 140000 * 4:
        break


def req(content, sampled=False, gen=None):
    body = {"model": a.model, "messages": [{"role": "user", "content": f"(run {uuid.uuid4().hex[:8]})\n" + content}],
            "max_tokens": gen or a.gen, "reasoning_effort": a.effort, "stream": True,
            "stream_options": {"include_usage": True}, "cache_prompt": False}
    if not sampled:
        body["temperature"] = 0
    t0 = time.time(); first = last = None; usage = None; pieces = 0
    r = urllib.request.urlopen(urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=7200)
    for line in r:
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        d = json.loads(data)
        if d.get("usage"):
            usage = d["usage"]
        for ch in d.get("choices", []):
            dl = ch.get("delta", {})
            if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning") or dl.get("tool_calls"):
                now = time.time(); first = first or now; last = now; pieces += 1
    pt = usage["prompt_tokens"] if usage else None
    ct = usage["completion_tokens"] if usage else pieces
    return {"prompt": pt, "gen": ct, "ttft_s": round(first - t0, 3),
            "prefill_tps": round(pt / (first - t0), 1) if pt else None,
            "decode_tps": round((ct - 1) / (last - first), 2) if last > first else None,
            "t_first": first, "t_end": last}


def out(kind, r, **kw):
    print(json.dumps({"tag": a.tag, "test": kind, **kw, **{k: v for k, v in r.items() if not k.startswith("t_")}}),
          flush=True)


tests = a.tests.split(",")
if "single" in tests:
    for i, ask in enumerate(ASKS):
        out("single", req(ask), ask=i)
if "depth" in tests:
    for d in [int(x) for x in a.depths.split(",")]:
        ctx = corpus[:int(d * 3.9)]
        out("depth", req(f"Here is part of a C++ code base:\n```cpp\n{ctx}\n```\n\n" + ASKS[1], gen=256), depth=d)
if "conc" in tests:
    for sampled in (False, True):
        with cf.ThreadPoolExecutor(4) as ex:
            res = list(ex.map(lambda i: req(ASKS[i], sampled), range(4)))
        start = min(r["t_first"] for r in res); end = max(r["t_end"] for r in res)
        gen = sum(r["gen"] for r in res)
        print(json.dumps({"tag": a.tag, "test": "conc4", "sampled": sampled, "total_gen": gen,
                          "aggregate_tps": round(gen / (end - start), 1),
                          "per_seat_tps": [r["decode_tps"] for r in res]}), flush=True)
