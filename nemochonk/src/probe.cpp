#include "probe.hpp"

#include <filesystem>

#include "config.hpp"

namespace nemochonk {

bool ProbeModelDir(std::string_view model_root) {
  try {
    const std::filesystem::path root(model_root);
    if (!std::filesystem::is_directory(root) || !std::filesystem::exists(root / "tekken.json") ||
        !std::filesystem::exists(root / "consolidated.safetensors.index.json"))
      return false;
    return LoadConfig(root.string(), nullptr).has_value();
  } catch (...) {
    return false;
  }
}

}  // namespace nemochonk
