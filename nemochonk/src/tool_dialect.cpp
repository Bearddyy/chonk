#include "tool_dialect.hpp"

#include "tool_scan.hpp"

namespace nemochonk {
namespace {

const gufo::sampling::JsonConstraint::ToolSyntax& Syntax() {
  static const auto syntax = [] {
    gufo::sampling::JsonConstraint::ToolSyntax s;
    s.open = std::string(kToolCallsText);
    s.name_suffix = std::string(kArgsText);
    s.close = std::string(kEndCallText);
    s.name_delimiters = "[{";
    // mistral-common renders arguments with json.dumps defaults ("key": value, ", ").
    s.values.whitespace = true;
    return s;
  }();
  return syntax;
}

void Scan(std::string_view text, std::span<const std::string_view> markers,
          std::vector<gufo::ext::ScannedToolCall>* calls, std::vector<std::pair<std::size_t, std::size_t>>* spans,
          bool partial) {
  tool_scan::ScanCalls(Syntax(), text, markers, calls, spans, partial);
}

}  // namespace

gufo::ext::ToolDialect MakeToolDialect() {
  gufo::ext::ToolDialect d;
  d.id = std::string(kToolDialectId);
  d.markers = {kToolCallsText};
  d.scan_tool_calls = &Scan;
  d.syntax = Syntax();
  return d;
}

}  // namespace nemochonk
