#ifndef NEMOCHONK_RUNNER_HPP_
#define NEMOCHONK_RUNNER_HPP_

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace nemochonk {

// Loads the checkpoint in options.model_path and returns its text runner, or null with *error set.
std::shared_ptr<gufo::ext::TextModelRunner> CreateRunner(const gufo::ext::TextRunnerOptions& options,
                                                         std::string* error);

}  // namespace nemochonk
#endif
