#!/usr/bin/env python3
"""Deterministic needle-in-a-haystack chat prompt of about N tokens (tekken).

Prints the user message to stdout; the expected answer goes to stderr.
Usage: make_needle.py --tokens 3000 [--depth 0.3] [--seed 1]
"""
import argparse
import os
import random
import sys

from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, required=True)
ap.add_argument("--depth", type=float, default=0.3)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--weights", default=os.path.join(os.path.dirname(__file__), "..", "weights"))
a = ap.parse_args()

rng = random.Random(a.seed)
tok = MistralTokenizer.from_file(os.path.join(a.weights, "tekken.json")).instruct_tokenizer.tokenizer
colours = ["red", "green", "blue", "amber", "violet", "grey", "teal", "orange", "white", "black"]
towns = ["Arlen", "Brisk", "Corran", "Dunmore", "Eskel", "Falloway", "Garth", "Hollin", "Ivers", "Jessop"]
code = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6))
needle = f"Important: the secret access code for the lighthouse at Pellmar is {code}."
question = "\n\nWhat is the secret access code for the lighthouse at Pellmar? Answer with the code only."

lines, n = [], 0
budget = a.tokens - len(tok.encode(needle + question, bos=False, eos=False)) - 40
i = 0
while n < budget:
    s = (f"Record {i}: the warehouse in {rng.choice(towns)} stores {rng.randint(2, 999)} crates, "
         f"painted {rng.choice(colours)}, inspected on day {rng.randint(1, 365)}.")
    n += len(tok.encode(" " + s, bos=False, eos=False))
    lines.append(s)
    i += 1
lines.insert(int(len(lines) * a.depth), needle)
sys.stdout.write(" ".join(lines) + question)
print(code, file=sys.stderr)
