#!/usr/bin/env python3
"""Ask the server about images (data URLs); prints the reply and usage.
usage: vision_chat.py [--base URL] [--temp T] [--effort low] IMAGE [IMAGE...] -- QUESTION
--count-only: print mistral-common's prompt token count for the same request (run with the chonk .venv)."""
import base64, json, sys, time, urllib.request

args = sys.argv[1:]
base, temp, effort, count_only, model = "http://127.0.0.1:8080", 0.0, "low", False, None
while args and args[0].startswith("--") and args[0] != "--":
    k = args.pop(0)
    if k == "--base": base = args.pop(0)
    elif k == "--temp": temp = float(args.pop(0))
    elif k == "--effort": effort = args.pop(0)
    elif k == "--count-only": count_only = True
    elif k == "--model": model = args.pop(0)
sep = args.index("--")
images, question = args[:sep], " ".join(args[sep + 1:])
content = [{"type": "text", "text": question}] + [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()}}
    for p in images]
if count_only:
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    tok = MistralTokenizer.from_file("/home/dan/repos/chonk/weights/tekken.json")
    req = ChatCompletionRequest(messages=[UserMessage(content=content)], reasoning_effort=effort)
    out = tok.encode_chat_completion(req)
    print(json.dumps({"mistral_common_prompt_tokens": len(out.tokens), "images": len(out.images)}))
    sys.exit(0)
model = model or json.loads(urllib.request.urlopen(base + "/v1/models").read())["data"][0]["id"]
body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": temp,
        "reasoning_effort": effort, "max_tokens": 1500}
t = time.time()
r = json.loads(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                                               {"Content-Type": "application/json"}), timeout=600).read())
m = r["choices"][0]["message"]
print(json.dumps({"usage": r["usage"], "seconds": round(time.time() - t, 1)}))
print("REASONING:", (m.get("reasoning_content") or "")[:1500])
print("REPLY:", m.get("content"))
