#!/usr/bin/env python3
"""Golden tokenizations from mistral-common (the oracle) for the C++ tekken tokenizer.

Writes JSON lines {"text": ..., "ids": [...]} for raw encodes (no BOS/EOS, specials as text),
and {"chat": request, "ids": [...]} for rendered chat requests.
"""
import json
import random
import sys

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

tekken, out = sys.argv[1], sys.argv[2]
mt = MistralTokenizer.from_file(tekken)
tok = mt.instruct_tokenizer.tokenizer

texts = [
    "", " ", "  ", "\n", "\n\n", "\r\n", "\t", "Hello world", "hello  world", " leading space",
    "trailing space ", "Hello, world! How's it going?", "I'm can't won't they'll we've",
    "12345", "1234567", "3.14159", "$1,234.56", "phone: +1 (555) 123-4567", "2026-12-17T21:42:00Z",
    "ünïcødé façade naïve coöperate", "Привет, как дела?", "日本語のテキストです。", "中文测试，标点符号！",
    "한국어 텍스트", "مرحبا بالعالم", "हिन्दी पाठ", "ไทยภาษา", "emoji 😀🎉👍🏽 family 👨‍👩‍👧",
    "def f(x):\n    return x**2  # square\n", "if (a && b || !c) { x += 1; }", "<html><body>hi</body></html>",
    "[INST] not a special token [/INST]", "<s></s> plain", "CamelCaseWordsAndHTTPServer XMLHttpRequest",
    "ALLCAPS WORDS", "mIxEd CaSe", "a b c　d", "zero​width", "tab\tseparated\tvalues",
    "    indented\n        more\n", "...!!!???", "--- *** ___", "a" * 300, "ab" * 200, " " * 50 + "x",
    "\n" * 10 + "end", "Ω≈ç√∫˜µ≤≥÷", "ﬁﬂ ligatures", "é combining", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢",
]
rng = random.Random(1217)
alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n\t.,;:!?'\"()[]{}<>-_=+*/\\|@#$%^&~`éüñßøåçΩπ中文日本한국😀"
for _ in range(200):
    texts.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 120))))

chats = [
    {"messages": [{"role": "user", "content": "How many primes are there below 100?"}], "reasoning_effort": "high"},
    {"messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Hi"}], "reasoning_effort": "low"},
    {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "max"},
    {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"},
                  {"role": "user", "content": "Tell me a joke."}], "reasoning_effort": "high"},
    {"messages": [{"role": "user", "content": "Weather in Paris?"},
                  {"role": "assistant", "content": None, "tool_calls": [{"id": "abc123def", "type": "function",
                   "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                  {"role": "tool", "tool_call_id": "abc123def", "name": "get_weather", "content": "Sunny, 22C"}],
     "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
     "reasoning_effort": "high"},
]

with open(out, "w") as fh:
    for t in texts:
        fh.write(json.dumps({"text": t, "ids": tok.encode(t, bos=False, eos=False)}, ensure_ascii=False) + "\n")
    for c in chats:
        ids = mt.encode_chat_completion(ChatCompletionRequest.from_openai(**c)).tokens
        fh.write(json.dumps({"chat": c, "ids": ids}, ensure_ascii=False) + "\n")
print(f"{len(texts)} texts, {len(chats)} chats -> {out}")
