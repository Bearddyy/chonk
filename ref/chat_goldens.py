#!/usr/bin/env python3
"""Chat-rendering goldens from mistral-common (v15 tekken) for the C++ renderer.

Each case is written in a neutral form that maps onto gufo's ChatRequest:
  {"name", "effort": "low"|"high"|"max"|null, "tools": [{name, description, parameters}],
   "messages": [{"role", "content", "thought", "tool_calls": [{id, name, arguments}], "tool_call_id", "name"}],
   "prefix": bool (last assistant message is a prefix), "ids": [...]}
Writes ref/goldens/chat.jsonl.
"""
import json
import os

from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, ToolMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

here = os.path.dirname(os.path.abspath(__file__))
tok = MistralTokenizer.from_file(os.path.join(here, "..", "weights", "tekken.json"))

WEATHER = {"name": "get_weather", "description": "Get the current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                                           "unit": {"type": "string", "enum": ["c", "f"]}},
                          "required": ["city"]}}
TIME = {"name": "get_time", "description": "Current local time in a timezone.",
        "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}


def to_mc(m):
    r = m["role"]
    if r == "system":
        return SystemMessage(content=m["content"])
    if r == "user":
        return UserMessage(content=m["content"])
    if r == "tool":
        return ToolMessage(content=m["content"], tool_call_id=m["tool_call_id"], name=m.get("name"))
    content = []
    if m.get("thought"):
        content.append(ThinkChunk(thinking=m["thought"], closed=True))
    if m.get("content"):
        content.append(TextChunk(text=m["content"]))
    if content and len(content) == 1 and isinstance(content[0], TextChunk):
        content = content[0].text
    calls = [ToolCall(id=c["id"], function=FunctionCall(name=c["name"], arguments=c["arguments"]))
             for c in m.get("tool_calls", [])] or None
    return AssistantMessage(content=content or None, tool_calls=calls, prefix=m.get("prefix", False))


def case(name, messages, effort="high", tools=None):
    req = ChatCompletionRequest(messages=[to_mc(m) for m in messages],
                                tools=[Tool(function=Function(**t)) for t in tools] if tools else None,
                                reasoning_effort=effort)
    ids = tok.encode_chat_completion(req).tokens
    return {"name": name, "effort": effort, "tools": tools or [], "messages": messages, "ids": ids}


U = lambda s: {"role": "user", "content": s}
A = lambda s, thought=None: {"role": "assistant", "content": s, **({"thought": thought} if thought else {})}
S = lambda s: {"role": "system", "content": s}

cases = [
    case("single", [U("How many primes are there below 100?")]),
    case("single_low", [U("Hi there!")], effort="low"),
    case("single_max", [U("Prove that sqrt(2) is irrational.")], effort="max"),
    case("no_effort", [U("Say hello.")], effort=None),
    case("system", [S("You are a terse assistant."), U("What is 2+2?")]),
    case("multi_turn", [U("Name a colour."), A("Blue."), U("Another one?")]),
    case("multi_turn_think", [U("What is 7*6?"), A("42.", thought="7*6 = 42."), U("And 7*7?")]),
    case("merge_users", [U("First part."), U("Second part.")]),
    case("two_systems", [S("You are terse."), S("Answer in French."), U("How are you?")]),
    case("unicode", [U("Grüße aus Köln — 東京で会いましょう 🙂\n\tTabs and\r\nCRLF  spaces   ")]),
    case("tools_first_turn", [U("What's the weather in Paris?")], tools=[WEATHER, TIME]),
    case("tool_roundtrip", [
        U("What's the weather in Paris?"),
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "abc123def", "name": "get_weather", "arguments": "{\"city\": \"Paris\", \"unit\": \"c\"}"}]},
        {"role": "tool", "content": "{\"temp\": 18, \"sky\": \"cloudy\"}", "tool_call_id": "abc123def",
         "name": "get_weather"},
    ], tools=[WEATHER]),
    case("parallel_tools_reordered", [
        U("Weather in Oslo and the time in Tokyo?"),
        {"role": "assistant", "content": "", "thought": "Two calls needed.", "tool_calls": [
            {"id": "call00001", "name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"},
            {"id": "call00002", "name": "get_time", "arguments": "{\"tz\":\"Asia/Tokyo\"}"}]},
        {"role": "tool", "content": "09:14", "tool_call_id": "call00002", "name": "get_time"},
        {"role": "tool", "content": "{\"temp\":-3}", "tool_call_id": "call00001", "name": "get_weather"},
        A("Oslo is -3 C and it is 09:14 in Tokyo."),
        U("Thanks. Now Paris?"),
    ], tools=[WEATHER, TIME]),
    case("assistant_prefix", [U("Write a haiku."), {"role": "assistant", "content": "Autumn ", "prefix": True}]),
]
out = os.path.join(here, "goldens", "chat.jsonl")
with open(out, "w") as f:
    for c in cases:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
print(f"wrote {len(cases)} cases to {out}")
for c in cases:
    print(c["name"], len(c["ids"]))
