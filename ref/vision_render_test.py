#!/usr/bin/env python3
"""Rendering of image prompts: the server's /apply-template text vs mistral-common's tokens (decoded, specials kept).
usage: vision_render_test.py gen OUT.json (chonk .venv) | check OUT.json [--base URL] (server)"""
import base64, json, sys, urllib.request

import os
ROOT = "/work/" if os.path.exists("/work/ref") else "/home/dan/repos/chonk/"
IMG = ROOT + "ref/out/vision/test1.png"
IMG2 = ROOT + "ref/out/vision/prep/alpha.png"


def url(p):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()}}


def T(t):
    return {"type": "text", "text": t}


CASES = {
    "text_then_image": [{"role": "user", "content": [T("What is this?"), url(IMG)]}],
    "image_then_text": [{"role": "user", "content": [url(IMG), T("What is this?")]}],
    "two_images": [{"role": "user", "content": [T("Compare"), url(IMG), T("with"), url(IMG2), T("please.")]}],
    "multi_turn": [{"role": "user", "content": [url(IMG2), T("Describe.")]},
                   {"role": "assistant", "content": "A noisy picture with a red disc."},
                   {"role": "user", "content": [T("And this one?"), url(IMG)]}],
    "system_and_images": [{"role": "system", "content": "Be brief."},
                          {"role": "user", "content": [T("One"), url(IMG), url(IMG2)]}],
}
if sys.argv[1] == "gen":
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    tok = MistralTokenizer.from_file("/home/dan/repos/chonk/weights/tekken.json")
    out = {}
    for name, msgs in CASES.items():
        r = ChatCompletionRequest(messages=msgs, reasoning_effort="high")
        t = tok.encode_chat_completion(r).tokens
        out[name] = {"tokens": len(t), "text": tok.instruct_tokenizer.tokenizer.decode(t, special_token_policy=SpecialTokenPolicy.KEEP)}
    json.dump(out, open(sys.argv[2], "w"))
else:
    ref = json.load(open(sys.argv[2]))
    base = sys.argv[4] if len(sys.argv) > 4 else "http://127.0.0.1:8080"
    ok = 0
    for name, msgs in CASES.items():
        body = {"messages": msgs, "reasoning_effort": "high"}
        r = json.loads(urllib.request.urlopen(urllib.request.Request(base + "/apply-template", json.dumps(body).encode(),
                                                                       {"Content-Type": "application/json"})).read())
        got = r.get("prompt", r)
        same = got == ref[name]["text"]
        ok += same
        print(name, "OK" if same else "DIFF", ref[name]["tokens"], "tokens")
        if not same:
            print("  ours:", repr(got[:300])); print("  ref: ", repr(ref[name]["text"][:300]))
    print(f"{ok}/{len(CASES)} identical")
