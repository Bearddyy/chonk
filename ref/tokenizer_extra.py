#!/usr/bin/env python3
"""Hard tokenizer cases (whitespace classes, digit grouping, scripts) -> ref/goldens/tokenizer_extra.jsonl."""
import json, os, random
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
here = os.path.dirname(os.path.abspath(__file__))
t = MistralTokenizer.from_file(os.path.join(here, "..", "weights", "tekken.json")).instruct_tokenizer.tokenizer
cases = ["a\x0bb", "a\x85b", "x\x0c\x0b\x85  y", " 　 z", "1", "12", "123", "1234", "1234567", "12345678901",
         "v1.23.456", "3.14159e-10", "é café", "\U0001F468‍\U0001F469‍\U0001F467", "ﷺ", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢",
         "العربية", "हिन्दी", "日本語のテキスト", "한국어", "ΑΒΓ αβγ", "ǅungla", "  \n  \n\n   x", "a\r\r\nb", "\t\t\tdef f():\n\t\treturn 1",
         "[INST] not special [/INST] <s> </s>", "MiXeD CaSe WORDS andWords", "foo...bar!!! ???", "x" * 300, "\u0000\u0001\u007f",
         "😀😃😄", "<|im_start|>", "http://example.com/a?b=c&d=e#f", "'s 're 've 'll", "ÀÉÎÕÜ àéîõü"]
rng = random.Random(7)
alphabet = "abcXYZ019 \n\t.,;'\"-_()[]{}éßøЖж中文🙂́ \x0b"
for _ in range(200):
    cases.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40))))
with open(os.path.join(here, "goldens", "tokenizer_extra.jsonl"), "w") as f:
    for s in cases:
        f.write(json.dumps({"text": s, "ids": t.encode(s, bos=False, eos=False)}, ensure_ascii=False) + "\n")
print(len(cases))
