#include "chat_format.hpp"

#include <algorithm>
#include <gufo/ext/json.hpp>
#include <limits>
#include <map>
#include <stdexcept>

namespace nemochonk {
namespace {

using Role = ChatMsg::Role;
constexpr const char* kJoin = "\n\n";  // mistral-common _DEFAULT_JOIN_STR between merged messages

// One content element of an aggregated message.
struct Chunk {
  bool think = false;
  std::string text;
  long image = -1;  // an image chunk: its number
};

struct Aggregated {
  Role role;
  std::vector<Chunk> chunks;  // user/system/assistant/tool content
  std::vector<ChatToolCall> calls;
  std::string tool_call_id;
  bool prefix = false;
};

// json.loads + json.dumps(ensure_ascii=False); a string that is not JSON stays as is ("raw").
// Returns true when the text parsed.
bool NormalizeJson(const std::string& text, std::string* out) {
  try {
    *out = gufo::json::parse(text).tojson(gufo::json::Value::Numbers::kAsParsed);
    return true;
  } catch (const std::exception&) {
    *out = text;
    return false;
  }
}

// _aggregate_content_chunks_impl: text from consecutive messages joined with "\n\n", empty text skipped.
void AppendText(std::vector<Chunk>* chunks, const std::string& text, bool new_message, bool* text_open) {
  if (text.empty()) return;
  if (*text_open && !chunks->empty() && !chunks->back().think) {
    chunks->back().text += (new_message ? kJoin : "") + text;
  } else {
    chunks->push_back({false, text});
  }
  *text_open = true;
}

std::vector<Aggregated> Aggregate(const std::vector<ChatMsg>& msgs) {
  std::vector<Aggregated> out;
  long next_image = 0;
  std::vector<std::string> latest_call_ids;
  std::size_t i = 0;
  while (i < msgs.size()) {
    const Role role = msgs[i].role;
    std::size_t j = i;
    while (j < msgs.size() && msgs[j].role == role) ++j;
    if (role == Role::kSystem) {
      for (std::size_t k = i; k < j; ++k)
        if (!msgs[k].image_offsets.empty()) throw std::invalid_argument("images are only supported in user messages");
      for (std::size_t k = i; k < j; ++k) out.push_back({role, {{false, msgs[k].content}}, {}, {}, false});
    } else if (role == Role::kTool) {
      std::vector<Aggregated> tools;
      for (std::size_t k = i; k < j; ++k) {
        if (!msgs[k].image_offsets.empty()) throw std::invalid_argument("images are only supported in user messages");
        Aggregated a{role, {}, {}, msgs[k].tool_call_id, false};
        if (!msgs[k].content.empty()) a.chunks.push_back({false, msgs[k].content});
        tools.push_back(std::move(a));
      }
      // Order by the latest assistant turn's call order, then by arrival (stable sort).
      auto call_pos = [&](const std::string& id) {
        auto it = std::find(latest_call_ids.begin(), latest_call_ids.end(), id);
        return it == latest_call_ids.end() ? std::numeric_limits<std::size_t>::max()
                                           : static_cast<std::size_t>(it - latest_call_ids.begin());
      };
      std::stable_sort(tools.begin(), tools.end(), [&](const Aggregated& a, const Aggregated& b) {
        return call_pos(a.tool_call_id) < call_pos(b.tool_call_id);
      });
      for (auto& t : tools) out.push_back(std::move(t));
      latest_call_ids.clear();
    } else {
      Aggregated a{role, {}, {}, {}, false};
      bool text_open = false;
      for (std::size_t k = i; k < j; ++k) {
        const ChatMsg& m = msgs[k];
        bool new_message = true;
        if (role == Role::kAssistant && !m.thought.empty()) {
          a.chunks.push_back({true, m.thought});
          new_message = false;  // a think chunk flushes the text run
          text_open = false;
        }
        if (!m.image_offsets.empty() && role != Role::kUser)
          throw std::invalid_argument("images are only supported in user messages");
        // Text between images; an image flushes the text run (_aggregate_content_chunks_impl).
        std::size_t at = 0;
        for (const std::size_t off : m.image_offsets) {
          if (off < at || off > m.content.size()) throw std::invalid_argument("image offset out of order");
          if (off > at) {
            AppendText(&a.chunks, m.content.substr(at, off - at), new_message, &text_open);
            new_message = false;
          }
          a.chunks.push_back({false, {}, next_image++});
          text_open = false;
          at = off;
        }
        AppendText(&a.chunks, m.content.substr(at), new_message, &text_open);
        for (const auto& c : m.tool_calls) {
          ChatToolCall n = c;
          if (n.arguments_json.empty()) n.arguments_json = "{}";
          else NormalizeJson(c.arguments_json, &n.arguments_json);
          a.calls.push_back(std::move(n));
        }
        a.prefix |= m.prefix;
      }
      if (role == Role::kAssistant) {
        for (const auto& c : a.calls) latest_call_ids.push_back(c.id);
      }
      // _maybe_put_image_first: text then one trailing image renders the image first.
      if (role == Role::kUser && a.chunks.size() >= 2 && a.chunks.back().image >= 0 &&
          std::all_of(a.chunks.begin(), a.chunks.end() - 1, [](const Chunk& c) { return c.image < 0 && !c.think; }))
        std::rotate(a.chunks.begin(), a.chunks.end() - 1, a.chunks.end());
      out.push_back(std::move(a));
    }
    i = j;
  }
  return out;
}

void Append(std::vector<TokenId>* out, const std::vector<TokenId>& v) { out->insert(out->end(), v.begin(), v.end()); }

}  // namespace

ControlTokens::ControlTokens(const Tekken& t)
    : bos(t.Special("<s>")),
      eos(t.Special("</s>")),
      inst(t.Special("[INST]")),
      end_inst(t.Special("[/INST]")),
      system(t.Special("[SYSTEM_PROMPT]")),
      end_system(t.Special("[/SYSTEM_PROMPT]")),
      tools(t.Special("[AVAILABLE_TOOLS]")),
      end_tools(t.Special("[/AVAILABLE_TOOLS]")),
      tool_results(t.Special("[TOOL_RESULTS]")),
      end_tool_results(t.Special("[/TOOL_RESULTS]")),
      tool_calls(t.Special("[TOOL_CALLS]")),
      args(t.Special("[ARGS]")),
      think(t.Special("[THINK]")),
      end_think(t.Special("[/THINK]")),
      settings(t.Special("[MODEL_SETTINGS]")),
      end_settings(t.Special("[/MODEL_SETTINGS]")) {}

const char* EffortName(Effort e) {
  switch (e) {
    case Effort::kLow: return "low";
    case Effort::kHigh: return "high";
    case Effort::kMax: return "max";
  }
  return "high";
}

std::vector<TokenId> RenderChat(const Tekken& tok, const ChatPrompt& prompt) {
  const ControlTokens ct(tok);
  const auto msgs = Aggregate(prompt.messages);
  std::size_t first_user = msgs.size();
  for (std::size_t i = 0; i < msgs.size(); ++i)
    if (msgs[i].role == Role::kUser) {
      first_user = i;
      break;
    }
  if (first_user == msgs.size()) throw std::invalid_argument("the Mistral chat format needs a user message");
  for (std::size_t i = 0; i < msgs.size(); ++i)
    if (msgs[i].prefix && (msgs[i].role != Role::kAssistant || i + 1 != msgs.size()))
      throw std::invalid_argument("only the last message may be an assistant prefix");

  std::vector<TokenId> out{ct.bos};
  for (std::size_t i = 0; i < msgs.size(); ++i) {
    const Aggregated& m = msgs[i];
    switch (m.role) {
      case Role::kSystem:
        out.push_back(ct.system);
        Append(&out, tok.Encode(m.chunks.empty() ? std::string() : m.chunks[0].text));
        out.push_back(ct.end_system);
        break;
      case Role::kUser: {
        if (i == first_user) {
          if (!prompt.tools.empty()) {
            auto arr = gufo::json::Value::array();
            for (const auto& t : prompt.tools) {
              auto fn = gufo::json::Value::object();
              fn.append_member("name", t.name);
              fn.append_member("description", t.description);
              gufo::json::Value params;
              try {
                params = gufo::json::parse(t.parameters_json.empty() ? "{}" : t.parameters_json);
              } catch (const std::exception&) {
                throw std::invalid_argument("tool " + t.name + ": parameters are not JSON");
              }
              fn.append_member("parameters", std::move(params));
              auto tool = gufo::json::Value::object();
              tool.append_member("type", "function");
              tool.append_member("function", std::move(fn));
              arr.push_back(std::move(tool));
            }
            out.push_back(ct.tools);
            Append(&out, tok.Encode(arr.tojson(gufo::json::Value::Numbers::kAsParsed)));
            out.push_back(ct.end_tools);
          }
          out.push_back(ct.settings);
          Append(&out, tok.Encode(std::string("{\"reasoning_effort\": \"") + EffortName(prompt.effort) + "\"}"));
          out.push_back(ct.end_settings);
        }
        out.push_back(ct.inst);
        for (const auto& c : m.chunks) {
          if (c.image < 0) {
            Append(&out, tok.Encode(c.text));
          } else {
            if (!prompt.image_tokens) throw std::invalid_argument("image input is not available");
            Append(&out, prompt.image_tokens(static_cast<std::size_t>(c.image)));
          }
        }
        out.push_back(ct.end_inst);
        break;
      }
      case Role::kAssistant: {
        if (m.chunks.empty() && m.calls.empty()) throw std::invalid_argument("empty assistant message");
        const bool plain = m.chunks.size() == 1 && !m.chunks[0].think;
        for (const auto& c : m.chunks) {
          if (c.think) {
            out.push_back(ct.think);
            Append(&out, tok.Encode(c.text));
            out.push_back(ct.end_think);
          } else if (plain && m.prefix) {
            std::string s = c.text;
            while (!s.empty() && s.back() == ' ') s.pop_back();  // content.rstrip(" ") for a prefix
            Append(&out, tok.Encode(s));
          } else {
            Append(&out, tok.Encode(c.text));
          }
        }
        for (const auto& call : m.calls) {
          out.push_back(ct.tool_calls);
          Append(&out, tok.Encode(call.name));
          out.push_back(ct.args);
          // _prepare_function_call parses the arguments; a non-JSON string is dumped as a JSON string.
          std::string args;
          if (!NormalizeJson(call.arguments_json, &args)) args = gufo::json::Value(call.arguments_json).tojson();
          Append(&out, tok.Encode(args));
        }
        if (!m.prefix) out.push_back(ct.eos);
        break;
      }
      case Role::kTool:
        out.push_back(ct.tool_results);
        for (const auto& c : m.chunks) Append(&out, tok.Encode(c.text));
        out.push_back(ct.end_tool_results);
        break;
    }
  }
  return out;
}

}  // namespace nemochonk
