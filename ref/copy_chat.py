#!/usr/bin/env python3
"""Copy/edit chat requests (a source file, rewrite it with a rename): decode speed after the first token, reply hash.
Args: label. Env TEMPS (comma list, 'd' = server default sampling)."""
import hashlib, json, os, sys, time, urllib.request
BASE = "http://127.0.0.1:8080"
MODEL = json.loads(urllib.request.urlopen(BASE + "/v1/models").read())["data"][0]["id"]
src = open("/work/nemochonk/src/continuation.hpp").read()[:6000]
q = ("Here is a C++ header:\n\n```cpp\n" + src + "\n```\n\nRename the class ContinuationAdapter to SessionAdapter "
     "everywhere and reply with the complete updated header in one code block, nothing else.")
def metrics():
    t = urllib.request.urlopen(BASE + "/metrics").read().decode()
    out = {}
    for line in t.splitlines():
        if line.startswith(("gufo_spec_lookup", "gufo_spec_draft")):
            k, v = line.rsplit(" ", 1); out[k] = float(v)
    return out
for temp in os.environ.get("TEMPS", "0,d").split(","):
    body = {"model": MODEL, "messages": [{"role": "user", "content": q}], "max_tokens": 3000,
            "reasoning_effort": "low", "stream": True, "stream_options": {"include_usage": True}}
    if temp != "d": body["temperature"] = float(temp)
    m0 = metrics()
    t = time.time(); first = None; text = ""; usage = None
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for raw in urllib.request.urlopen(req, timeout=1200):
        line = raw.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]": continue
        ev = json.loads(line[5:])
        if ev.get("usage"): usage = ev["usage"]
        for ch in ev.get("choices", []):
            d = ch.get("delta", {})
            piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
            if piece:
                if first is None: first = time.time()
                text += piece
    end = time.time(); m1 = metrics()
    n = usage["completion_tokens"] if usage else None
    dm = {k.replace("gufo_spec_", ""): m1[k] - m0.get(k, 0) for k in m1 if m1[k] != m0.get(k, 0)}
    open(f"/work/build/copy_out_{temp}.txt", "w").write(text)
    print(json.dumps({"label": sys.argv[1] if len(sys.argv) > 1 else "", "temp": temp, "tokens": n,
                      "ttft": round(first - t, 2), "decode_tok_s": round((n - 1) / (end - first), 1) if n else None,
                      "sha": hashlib.sha1(text.encode()).hexdigest()[:12], "spec": dm, "head": text[:120]}))
