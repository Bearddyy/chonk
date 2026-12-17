// Tekken (tiktoken-style byte BPE) tokenizer, as mistral-common's Tekkenizer.
#ifndef NEMOCHONK_TEKKEN_HPP_
#define NEMOCHONK_TEKKEN_HPP_

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <unicode/regex.h>

namespace nemochonk {

using TokenId = std::uint32_t;

class Tekken {
 public:
  // Reads tekken.json. Returns null and sets *error on failure.
  static std::unique_ptr<Tekken> Load(const std::string& path, std::string* error);
  ~Tekken();
  Tekken(const Tekken&) = delete;
  Tekken& operator=(const Tekken&) = delete;

  // Plain text to ids, no BOS/EOS; special-token strings in the text are ordinary text.
  [[nodiscard]] std::vector<TokenId> Encode(std::string_view text) const;
  // The bytes of one token; a special token gives its string ("[INST]") when keep_special.
  [[nodiscard]] std::string_view TokenBytes(TokenId id) const;
  [[nodiscard]] std::string Decode(std::span<const TokenId> ids, bool keep_special) const;

  [[nodiscard]] bool IsSpecial(TokenId id) const { return id < num_special_; }
  // Id of a special token by its string; throws std::out_of_range if absent.
  [[nodiscard]] TokenId Special(std::string_view name) const;
  [[nodiscard]] std::uint32_t VocabSize() const { return vocab_size_; }
  [[nodiscard]] std::uint32_t NumSpecial() const { return num_special_; }
  [[nodiscard]] const std::string& Version() const { return version_; }

 private:
  Tekken() = default;
  void EncodePiece(std::string_view piece, std::vector<TokenId>* out) const;

  std::uint32_t num_special_ = 0;
  std::uint32_t vocab_size_ = 0;
  std::string version_;
  std::vector<std::string> bytes_;                 // by id; special ids hold their string
  std::unordered_map<std::string, std::uint32_t> rank_;  // byte string -> rank (id - num_special)
  std::unordered_map<std::string, TokenId> special_;
  std::unique_ptr<icu::RegexPattern> pattern_;
};

}  // namespace nemochonk
#endif
