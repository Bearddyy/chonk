#ifndef NEMOCHONK_PROBE_HPP_
#define NEMOCHONK_PROBE_HPP_
#include <string_view>
namespace nemochonk {
// A Mistral consolidated checkpoint directory of this model: params.json with the NemoChonk layout,
// consolidated.safetensors.index.json and tekken.json.
bool ProbeModelDir(std::string_view model_root);
}  // namespace nemochonk
#endif
