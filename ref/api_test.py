#!/usr/bin/env python3
"""OpenAI-API checks against a running gufo server: reasoning split, efforts, tool calls, tool results, streaming.

usage: api_test.py [BASE_URL]   (default http://127.0.0.1:8080)
Greedy (temperature 0) so results repeat. Prints one JSON line per case and a summary.
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"

with urllib.request.urlopen(BASE + "/v1/models", timeout=60) as _r:
    MODEL = json.loads(_r.read())["data"][0]["id"]

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
            "required": ["city"],
        },
    },
}]


def post(body, stream=False):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = urllib.request.urlopen(req, timeout=1800)
    except urllib.error.HTTPError as e:
        print(json.dumps({"http_error": e.code, "body": e.read().decode(errors="replace")}))
        raise
    with r:
        if not stream:
            return json.loads(r.read()), time.time() - t0
        chunks = []
        for line in r:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                chunks.append(json.loads(line[6:]))
        return chunks, time.time() - t0


def chat(messages, **kw):
    body = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": kw.pop("max_tokens", 400)}
    body.update(kw)
    return post(body)


results = []


def case(name, ok, **info):
    results.append(ok)
    print(json.dumps({"case": name, "ok": ok, **info}, ensure_ascii=False))


q = [{"role": "user", "content": "How many primes are there below 100? Answer with the number only."}]
for effort in ["low", "high"]:
    r, dt = chat(q, reasoning_effort=effort, max_tokens=2000)
    m = r["choices"][0]["message"]
    case(f"primes_{effort}", "25" in (m.get("content") or "") and bool(m.get("reasoning_content")),
         content=m.get("content"), reasoning_chars=len(m.get("reasoning_content") or ""),
         finish=r["choices"][0]["finish_reason"], usage=r.get("usage"), seconds=round(dt, 1))

w = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}]
r, dt = chat(w, tools=TOOLS, reasoning_effort="low")
m = r["choices"][0]["message"]
calls = m.get("tool_calls") or []
args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
case("tool_call", bool(calls) and calls[0]["function"]["name"] == "get_weather" and "paris" in
     str(args.get("city", "")).lower(), tool_calls=calls, content=m.get("content"),
     finish=r["choices"][0]["finish_reason"], seconds=round(dt, 1))

if calls:
    follow = w + [{"role": "assistant", "content": m.get("content") or "", "tool_calls": calls},
                  {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"temp_c": 17, "sky": "rain"})}]
    r, dt = chat(follow, tools=TOOLS, reasoning_effort="low")
    m2 = r["choices"][0]["message"]
    text = (m2.get("content") or "").lower()
    case("tool_result", "17" in text and "rain" in text, content=m2.get("content"),
         finish=r["choices"][0]["finish_reason"], seconds=round(dt, 1))

chunks, dt = post({"model": MODEL, "messages": q, "temperature": 0, "max_tokens": 2000,
                   "reasoning_effort": "low", "stream": True}, stream=True)
content = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content") or "" for c in chunks if c.get("choices"))
case("stream", "25" in content and bool(reasoning), content=content, reasoning_chars=len(reasoning),
     seconds=round(dt, 1))

print(json.dumps({"passed": sum(results), "total": len(results)}))
