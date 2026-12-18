#!/usr/bin/env python3
"""A tool call that writes a file (greedy): prints the call's hash and the server's decode speed. Arg: label."""
import hashlib, json, sys, urllib.request
B = "http://127.0.0.1:8080"
M = json.loads(urllib.request.urlopen(B + "/v1/models").read())["data"][0]["id"]
tools = [{"type": "function", "function": {"name": "write", "description": "Create or overwrite a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                         "required": ["path", "content"]}}}]
import os
for temp in [None if t == "d" else float(t) for t in os.environ.get("TEMPS", "0,d").split(",")]:
    body = {"model": M, "messages": [{"role": "user", "content": "Use the write tool to create calc.py: a small "
            "recursive-descent calculator for + - * / ^ ! and parentheses with a few doctests."}],
            "tools": tools, "max_tokens": 4000, "reasoning_effort": "low"}
    if temp is not None: body["temperature"] = temp
    r = json.loads(urllib.request.urlopen(urllib.request.Request(B + "/v1/chat/completions", json.dumps(body).encode(),
                                                                 {"Content-Type": "application/json"}), timeout=1200).read())
    m = r["choices"][0]["message"]; t = r.get("timings", {})
    calls = m.get("tool_calls") or []
    args = calls[0]["function"]["arguments"] if calls else ""
    ok = False
    try: ok = "content" in json.loads(args)
    except Exception: pass
    print(json.dumps({"label": sys.argv[1], "temp": temp, "finish": r["choices"][0]["finish_reason"], "calls": len(calls),
                      "args_json_ok": ok, "args_chars": len(args), "sha": hashlib.sha1(args.encode()).hexdigest()[:12],
                      "tokens": r["usage"]["completion_tokens"], "decode_tps": round(t.get("predicted_per_second", 0), 1),
                      "drafts": [t.get("draft_n"), t.get("draft_n_accepted")]}))
    if not ok:
        print("  reasoning:", (m.get("reasoning_content") or "")[-400:].replace("\n", " | "))
        print("  content:", (m.get("content") or "")[:600].replace("\n", " | "))
