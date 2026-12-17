// Tokenizer and chat-format goldens from mistral-common (ref/tokenizer_goldens.py, ref/chat_goldens.py).
// Usage: nemochonk_format_test <tekken.json> <tokenizer.jsonl> <chat.jsonl> [params.json]
#include <chrono>
#include <cstdio>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "chat_format.hpp"
#include "config.hpp"
#include "tekken.hpp"

using namespace nemochonk;
using gufo::json::Value;

namespace {

std::vector<TokenId> Ids(const Value& v) {
  std::vector<TokenId> ids;
  for (const auto& x : v.items()) ids.push_back(static_cast<TokenId>(x.as_size()));
  return ids;
}

std::string Show(const std::vector<TokenId>& v) {
  std::string s;
  for (std::size_t i = 0; i < v.size() && i < 40; ++i) s += (i ? "," : "") + std::to_string(v[i]);
  if (v.size() > 40) s += ",...";
  return "[" + s + "] (" + std::to_string(v.size()) + ")";
}

ChatPrompt FromGolden(const Value& c) {
  ChatPrompt p;
  const std::string effort = c.find("effort") && c.find("effort")->is_string() ? c.member_str("effort") : "high";
  p.effort = effort == "low" ? Effort::kLow : effort == "max" ? Effort::kMax : Effort::kHigh;
  for (const auto& t : c.find("tools")->items()) {
    ChatToolDef d;
    d.name = t.member_str("name");
    d.description = t.member_str("description");
    d.parameters_json = t.find("parameters")->tojson();
    p.tools.push_back(d);
  }
  for (const auto& m : c.find("messages")->items()) {
    ChatMsg msg;
    const std::string role = m.member_str("role");
    msg.role = role == "system" ? ChatMsg::Role::kSystem
               : role == "assistant" ? ChatMsg::Role::kAssistant
               : role == "tool" ? ChatMsg::Role::kTool
                                : ChatMsg::Role::kUser;
    if (const Value* v = m.find("content"); v && v->is_string()) msg.content = v->str();
    if (const Value* v = m.find("thought"); v && v->is_string()) msg.thought = v->str();
    if (const Value* v = m.find("tool_call_id"); v && v->is_string()) msg.tool_call_id = v->str();
    if (const Value* v = m.find("prefix")) msg.prefix = v->as_bool();
    if (const Value* calls = m.find("tool_calls"))
      for (const auto& tc : calls->items())
        msg.tool_calls.push_back({tc.member_str("id"), tc.member_str("name"), tc.member_str("arguments")});
    p.messages.push_back(msg);
  }
  return p;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s tekken.json tokenizer.jsonl chat.jsonl [params.json]\n", argv[0]);
    return 2;
  }
  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  auto tok = Tekken::Load(argv[1], &err);
  if (!tok) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("tekken %s: %u ids, %u special, loaded in %.2f s\n", tok->Version().c_str(), tok->VocabSize(),
              tok->NumSpecial(), load_s);
  int fails = 0, n = 0;
  {
    std::ifstream f(argv[2]);
    std::string line;
    while (std::getline(f, line)) {
      const Value v = gufo::json::parse(line);
      if (!v.contains("text")) continue;
      ++n;
      const auto want = Ids(*v.find("ids"));
      const auto got = tok->Encode(v.member_str("text"));
      const std::string back = tok->Decode(got, true);
      if (got != want || back != v.member_str("text")) {
        ++fails;
        std::printf("TEXT FAIL %s\n  want %s\n  got  %s\n", Value(v.member_str("text")).dump().c_str(),
                    Show(want).c_str(), Show(got).c_str());
      }
    }
  }
  std::printf("text goldens: %d/%d pass\n", n - fails, n);
  int cfails = 0, cn = 0;
  {
    std::ifstream f(argv[3]);
    std::string line;
    while (std::getline(f, line)) {
      const Value c = gufo::json::parse(line);
      ++cn;
      const auto want = Ids(*c.find("ids"));
      std::vector<TokenId> got;
      try {
        got = RenderChat(*tok, FromGolden(c));
      } catch (const std::exception& e) {
        std::printf("CHAT %s threw: %s\n", c.member_str("name").c_str(), e.what());
        ++cfails;
        continue;
      }
      if (got != want) {
        ++cfails;
        std::size_t d = 0;
        while (d < got.size() && d < want.size() && got[d] == want[d]) ++d;
        std::printf("CHAT FAIL %s: first difference at %zu\n  want %s\n  got  %s\n  got text %s\n",
                    c.member_str("name").c_str(), d, Show(want).c_str(), Show(got).c_str(),
                    Value(tok->Decode(got, true)).dump().c_str());
      }
    }
  }
  std::printf("chat goldens: %d/%d pass\n", cn - cfails, cn);
  if (argc > 4) {
    auto cfg = LoadConfig(argv[4], &err);
    if (!cfg) {
      std::printf("config: %s\n", err.c_str());
      ++fails;
    } else {
      std::printf("config: dim %d, %zu blocks (%d GDP, %d DSA, %d MoE, %d dense)\n", cfg->dim, cfg->blocks.size(),
                  cfg->n_gdp, cfg->n_dsa, cfg->n_moe, cfg->n_dense);
      if (cfg->blocks.size() != 40 || cfg->n_gdp != 32 || cfg->n_dsa != 8 || cfg->n_moe != 28 || cfg->n_dense != 4)
        ++fails;
    }
  }
  return fails + cfails ? 1 : 0;
}
