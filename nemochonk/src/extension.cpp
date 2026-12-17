#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "tool_dialect.hpp"

void nemochonk_register(gufo::ext::Registry& registry) {
  (void)registry;
  gufo::ext::RegisterToolDialect(nemochonk::MakeToolDialect());
}
