"""Render chat requests with mistral-common (the tokenizer/template oracle) and print text + token ids."""
import json, sys
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

TEKKEN = sys.argv[1]
tok = MistralTokenizer.from_file(TEKKEN)

def render(req):
    r = ChatCompletionRequest.from_openai(**req) if hasattr(ChatCompletionRequest, "from_openai") else ChatCompletionRequest(**req)
    out = tok.encode_chat_completion(r)
    ids = out.tokens
    text = tok.instruct_tokenizer.tokenizer.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)
    return text, ids

cases = {
  "plain": {"messages": [{"role": "user", "content": "How many primes are there below 100?"}]},
  "system_low": {"messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Hi"}], "reasoning_effort": "low"},
  "max": {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "max"},
  "tools": {"messages": [{"role": "user", "content": "Weather in Paris?"},
                         {"role": "assistant", "content": None, "tool_calls": [{"id": "abc123def", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                         {"role": "tool", "tool_call_id": "abc123def", "name": "get_weather", "content": "Sunny, 22C"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
            "reasoning_effort": "high"},
}
for name, req in cases.items():
    try:
        text, ids = render(req)
        print(f"=== {name}\n{text!r}\n{ids[:80]}{' ...' if len(ids) > 80 else ''} (n={len(ids)})")
    except Exception as e:
        print(f"=== {name} ERROR {type(e).__name__}: {e}")
