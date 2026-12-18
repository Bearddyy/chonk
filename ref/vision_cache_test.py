#!/usr/bin/env python3
"""Image prompts and the prompt cache: a follow-up turn about an image restores the cached prefix (image rows
included) and still answers from the image; the same question about a different image must not reuse the first.
usage: vision_cache_test.py [BASE]"""
import base64, json, os, sys, urllib.request

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
root = "/work/" if os.path.exists("/work/ref") else "/home/dan/repos/chonk/"
A, B = root + "ref/out/vision/test1.png", root + "ref/out/vision/test2.png"
model = json.loads(urllib.request.urlopen(base + "/v1/models").read())["data"][0]["id"]


def img(p):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()}}


def ask(msgs):
    body = {"model": model, "messages": msgs, "temperature": 0, "reasoning_effort": "low", "max_tokens": 600}
    r = json.loads(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                                                   {"Content-Type": "application/json"}), timeout=600).read())
    u = r["usage"]
    return r["choices"][0]["message"]["content"], u["prompt_tokens"], u.get("prompt_tokens_details", {}).get("cached_tokens", 0)


q1 = [{"role": "user", "content": [img(A), {"type": "text", "text": "What number is written in the image? Answer with the number only."}]}]
a1, p1, c1 = ask(q1)
print("turn1:", repr(a1), p1, "prompt tokens,", c1, "cached")
q2 = q1 + [{"role": "assistant", "content": a1},
           {"role": "user", "content": "What colour is the circle? One word."}]
a2, p2, c2 = ask(q2)
print("turn2:", repr(a2), p2, "prompt tokens,", c2, "cached")
q3 = [{"role": "user", "content": [img(B), {"type": "text", "text": "What number is written in the image? Answer with the number only."}]}]
a3, p3, c3 = ask(q3)
print("other image:", repr(a3), p3, "prompt tokens,", c3, "cached")
a1b, _, c1b = ask(q1)
print("turn1 again:", repr(a1b), c1b, "cached")
ok = "42" in a1 and "red" in a2.lower() and c2 > 200 and "17" in a3 and c3 < 100 and a1b == a1
print("PASS" if ok else "FAIL")
