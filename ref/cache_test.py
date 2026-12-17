#!/usr/bin/env python3
"""Prompt-cache checks against a running gufo server (greedy): every cached answer must equal the cold answer.

usage: cache_test.py [BASE_URL]
Cases: repeat (live/RAM reuse), shared prefix with a different question (restore from a shallower checkpoint after
another conversation used the slot), multi-turn continuation, and N concurrent requests vs their serial answers.
"""
import json
import sys
import threading
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
with urllib.request.urlopen(BASE + "/v1/models", timeout=60) as _r:
    MODEL = json.loads(_r.read())["data"][0]["id"]

SYSTEM = ("You are a careful assistant. " + "Answer briefly and precisely. " * 120).strip()


def chat(messages, cache=True, max_tokens=160):
    body = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "reasoning_effort": "low", "cache_prompt": cache}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.loads(r.read())
    m = out["choices"][0]["message"]
    u = out["usage"]
    return {"text": (m.get("reasoning_content") or "") + "|" + (m.get("content") or ""),
            "cached": u.get("prompt_tokens_details", {}).get("cached_tokens", 0), "prompt": u["prompt_tokens"],
            "completion": u["completion_tokens"]}


results = []


def check(name, cold, warm, need_cache=True):
    ok = cold["text"] == warm["text"] and (warm["cached"] > 0 or not need_cache)
    results.append(ok)
    print(json.dumps({"case": name, "ok": ok, "cached": warm["cached"], "prompt": warm["prompt"],
                      "same_text": cold["text"] == warm["text"], "text": warm["text"][:160]}, ensure_ascii=False))
    if cold["text"] != warm["text"]:
        print(json.dumps({"cold": cold["text"][:400], "warm": warm["text"][:400]}, ensure_ascii=False))


def conv(q):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]


qa = conv("Name the three largest moons of Jupiter.")
qb = conv("What is the boiling point of water at sea level in Fahrenheit?")
other = [{"role": "user", "content": "Write one sentence about owls."}]

# Warm requests run before their cold twins: a cache_prompt=false request still leaves a checkpoint behind.
first_a = chat(qa)
cold_a = chat(qa, cache=False)
check("repeat", cold_a, chat(qa))
chat(other)  # another conversation takes the slot
warm_b = chat(qb)  # shares only the system prompt with qa: restore from a shallower checkpoint
check("shared_prefix_other_question", chat(qb, cache=False), warm_b)
check("repeat_after_other", cold_a, chat(qa))

turn2 = qa + [{"role": "assistant", "content": first_a["text"].split("|", 1)[1]},
              {"role": "user", "content": "Which of them is the largest?"}]
warm2 = chat(turn2)
check("multi_turn", chat(turn2, cache=False), warm2)

# Concurrency: answers under parallel load equal the serial (cold) answers.
qs = [conv(q) for q in ["Name a prime number greater than 50.", "What colour is the sky on a clear day?",
                        "Spell 'cat' backwards."]]
serial = [chat(q, cache=False) for q in qs]
par = [None] * len(qs)


def run(i):
    par[i] = chat(qs[i])


threads = [threading.Thread(target=run, args=(i,)) for i in range(len(qs))]
for t in threads:
    t.start()
for t in threads:
    t.join()
for i in range(len(qs)):
    check(f"concurrent_{i}", serial[i], par[i], need_cache=False)
# The same, with prompts no earlier request has seen.
qs = [conv(q) for q in ["Name a mammal that can fly.", "What is 12 times 12?", "Name the capital of Japan."]]
par = [None] * len(qs)
threads = [threading.Thread(target=run, args=(i,)) for i in range(len(qs))]
for t in threads:
    t.start()
for t in threads:
    t.join()
for i in range(len(qs)):
    check(f"concurrent_fresh_{i}", chat(qs[i], cache=False), par[i], need_cache=False)

print(json.dumps({"passed": sum(results), "total": len(results)}))
