#include <gufo/ext/generated/nemochonk_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "runner.hpp"

namespace {

bool Probe(std::string_view root) { return nemochonk::ProbeModelDir(root); }

std::shared_ptr<gufo::ext::TextModelRunner> Create(const gufo::ext::TextRunnerOptions& options, std::string* error) {
  return nemochonk::CreateRunner(options, error);
}

}  // namespace

void nemochonk_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_nemochonk::kProvider_nemochonk);
  registry.AddTextProvider({
      .id = "nemochonk",
      .probe = &Probe,
      .probe_gguf = nullptr,
      .create = &Create,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
      .speculative_defaults = {{.backend = "mtp", .max_draft_tokens = 3, .min_draft_tokens = 1}},
  });
}
