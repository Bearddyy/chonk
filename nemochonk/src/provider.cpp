#include <gufo/ext/generated/nemochonk_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"

namespace {

bool Probe(std::string_view root) { return nemochonk::ProbeModelDir(root); }

std::shared_ptr<gufo::ext::TextModelRunner> Create(const gufo::ext::TextRunnerOptions&, std::string* error) {
  if (error) *error = "nemochonk: the GPU runner is not implemented yet";
  return nullptr;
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
  });
}
