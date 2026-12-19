"""Same prompt with no effort, medium, low and high (greedy): reasoning length shows which v15 effort ran."""
import json, urllib.request
P = "Write a Python function that reverses a linked list, then explain it in two sentences."
for eff in [None, "medium", "low", "high"]:
    body = {"messages": [{"role": "user", "content": P}], "temperature": 0, "max_tokens": 4096}
    if eff: body["reasoning_effort"] = eff
    r = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=600))
    m = d["choices"][0]["message"]; u = d.get("usage", {})
    rs = m.get("reasoning_content") or m.get("reasoning") or ""
    print(json.dumps({"effort": eff, "reasoning_chars": len(rs), "content_chars": len(m.get("content") or ""),
                      "completion_tokens": u.get("completion_tokens"), "reasoning_head": rs[:90]}))
