// Mistral v15 tool calls as the host reads and constrains them.
//
// The model writes each call as the control token [TOOL_CALLS], the function name, the control token [ARGS] and
// the arguments as a JSON object; parallel calls repeat [TOOL_CALLS]. The host requires call markers to contain
// '<', so the runner spells the [TOOL_CALLS] token as kToolCallsText in streamed and decoded text; every other
// token keeps its own spelling.
#ifndef NEMOCHONK_TOOL_DIALECT_HPP_
#define NEMOCHONK_TOOL_DIALECT_HPP_

#include <gufo/ext/text.hpp>
#include <string_view>

namespace nemochonk {

inline constexpr std::string_view kToolDialectId = "nemochonk-mistral-v15";
inline constexpr std::string_view kToolCallsText = "<[TOOL_CALLS]>";
inline constexpr std::string_view kArgsText = "[ARGS]";
// The end of a call: Mistral's </s>, or the next call's [TOOL_CALLS] (runner.cpp, kEndCall).
inline constexpr std::string_view kEndCallText = "</s>";
inline constexpr std::string_view kNextCallText = "</s><[TOOL_CALLS]>";

[[nodiscard]] gufo::ext::ToolDialect MakeToolDialect();

}  // namespace nemochonk
#endif
