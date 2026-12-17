// Mistral v15 chat rendering (mistral-common InstructTokenizerV15 + InstructRequestNormalizerV15).
#ifndef NEMOCHONK_CHAT_FORMAT_HPP_
#define NEMOCHONK_CHAT_FORMAT_HPP_

#include <string>
#include <vector>

#include "tekken.hpp"

namespace nemochonk {

enum class Effort { kLow, kHigh, kMax };

struct ChatToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;
};

struct ChatMsg {
  enum class Role { kSystem, kUser, kAssistant, kTool };
  Role role = Role::kUser;
  std::string content;
  std::string thought;  // assistant reasoning, rendered as [THINK]...[/THINK] before content
  std::vector<ChatToolCall> tool_calls;
  std::string tool_call_id;
  bool prefix = false;  // last assistant message continues (no </s>)
};

struct ChatToolDef {
  std::string name;
  std::string description;
  std::string parameters_json = "{}";
};

struct ChatPrompt {
  std::vector<ChatMsg> messages;
  std::vector<ChatToolDef> tools;
  Effort effort = Effort::kHigh;
};

// Control tokens of the v15 format.
struct ControlTokens {
  explicit ControlTokens(const Tekken& t);
  TokenId bos, eos, inst, end_inst, system, end_system, tools, end_tools, tool_results, end_tool_results,
      tool_calls, args, think, end_think, settings, end_settings;
};

// Token ids for the prompt, starting with BOS. Throws std::invalid_argument for a request the format cannot carry.
std::vector<TokenId> RenderChat(const Tekken& tok, const ChatPrompt& prompt);

const char* EffortName(Effort e);

}  // namespace nemochonk
#endif
