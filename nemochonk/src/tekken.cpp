#include "tekken.hpp"

#include <unicode/regex.h>
#include <unicode/utext.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace nemochonk {
namespace {

bool Base64Decode(std::string_view in, std::string* out) {
  static const auto table = [] {
    std::array<int, 256> t{};
    t.fill(-1);
    const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) t[static_cast<unsigned char>(a[i])] = i;
    return t;
  }();
  out->clear();
  unsigned acc = 0;
  int bits = 0;
  for (char c : in) {
    if (c == '=') break;
    const int v = table[static_cast<unsigned char>(c)];
    if (v < 0) return false;
    acc = (acc << 6) | static_cast<unsigned>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out->push_back(static_cast<char>((acc >> bits) & 0xFF));
    }
  }
  return true;
}

}  // namespace

Tekken::~Tekken() = default;

std::unique_ptr<Tekken> Tekken::Load(const std::string& path, std::string* error) {
  auto fail = [&](const std::string& why) -> std::unique_ptr<Tekken> {
    if (error) *error = path + ": " + why;
    return nullptr;
  };
  std::ifstream f(path, std::ios::binary);
  if (!f) return fail("cannot open");
  std::stringstream ss;
  ss << f.rdbuf();
  gufo::json::Value root;
  try {
    root = gufo::json::parse(ss.str());
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  const auto* config = root.find("config");
  const auto* vocab = root.find("vocab");
  const auto* special = root.find("special_tokens");
  if (!config || !vocab || !special || !vocab->is_array() || !special->is_array())
    return fail("not a tekken.json (config, vocab, special_tokens)");
  std::unique_ptr<Tekken> t(new Tekken());
  t->num_special_ = static_cast<std::uint32_t>(config->member_size("default_num_special_tokens"));
  t->vocab_size_ = static_cast<std::uint32_t>(config->member_size("default_vocab_size"));
  t->version_ = config->member_str("version");
  const std::string pattern = config->member_str("pattern");
  if (t->num_special_ == 0 || t->vocab_size_ <= t->num_special_ || pattern.empty())
    return fail("bad config");
  if (special->size() != t->num_special_) return fail("special token count mismatch");
  const std::size_t ranks = t->vocab_size_ - t->num_special_;
  if (vocab->size() < ranks) return fail("vocab shorter than default_vocab_size");

  t->bytes_.resize(t->vocab_size_);
  for (const auto& s : special->items()) {
    const auto rank = s.member_size("rank", std::numeric_limits<std::size_t>::max());
    if (rank >= t->num_special_) return fail("bad special rank");
    const std::string str = s.member_str("token_str");
    t->bytes_[rank] = str;
    t->special_.emplace(str, static_cast<TokenId>(rank));
  }
  t->rank_.reserve(ranks * 2);
  std::string bytes;
  for (std::size_t i = 0; i < ranks; ++i) {
    const auto& v = vocab->items()[i];
    if (v.member_size("rank", std::numeric_limits<std::size_t>::max()) != i) return fail("vocab not in rank order");
    if (!Base64Decode(v.member_str("token_bytes"), &bytes)) return fail("bad base64");
    t->bytes_[t->num_special_ + i] = bytes;
    t->rank_.emplace(bytes, static_cast<std::uint32_t>(i));
  }

  UErrorCode status = U_ZERO_ERROR;
  UParseError perr{};
  // tiktoken's regex (Rust fancy-regex) takes \s as Unicode White_Space; ICU's \s is [\t\n\f\r\p{Z}], which
  // misses U+000B and U+0085.
  std::string pat;
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] == '\\' && i + 1 < pattern.size() && (pattern[i + 1] == 's' || pattern[i + 1] == 'S')) {
      pat += pattern[i + 1] == 's' ? "\\p{White_Space}" : "\\P{White_Space}";
      ++i;
    } else if (pattern[i] == '\\' && i + 1 < pattern.size()) {
      pat += pattern.substr(i, 2);
      ++i;
    } else {
      pat += pattern[i];
    }
  }
  t->pattern_.reset(icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pat), 0, perr, status));
  if (U_FAILURE(status)) return fail(std::string("regex: ") + u_errorName(status));
  return t;
}

TokenId Tekken::Special(std::string_view name) const {
  auto it = special_.find(std::string(name));
  if (it == special_.end()) throw std::out_of_range("no special token " + std::string(name));
  return it->second;
}

std::string_view Tekken::TokenBytes(TokenId id) const {
  if (id >= bytes_.size()) return {};
  return bytes_[id];
}

// tiktoken's byte-pair merge: repeatedly merge the adjacent pair whose concatenation has the lowest rank.
void Tekken::EncodePiece(std::string_view piece, std::vector<TokenId>* out) const {
  if (auto it = rank_.find(std::string(piece)); it != rank_.end()) {
    out->push_back(num_special_ + it->second);
    return;
  }
  constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
  // parts[i] = start offset of part i; parts.back() == piece.size().
  std::vector<std::size_t> parts(piece.size() + 1);
  for (std::size_t i = 0; i <= piece.size(); ++i) parts[i] = i;
  auto pair_rank = [&](std::size_t i) -> std::uint32_t {  // rank of parts[i]..parts[i+2]
    if (i + 2 >= parts.size()) return kNone;
    auto it = rank_.find(std::string(piece.substr(parts[i], parts[i + 2] - parts[i])));
    return it == rank_.end() ? kNone : it->second;
  };
  std::vector<std::uint32_t> ranks(parts.size());
  for (std::size_t i = 0; i < parts.size(); ++i) ranks[i] = pair_rank(i);
  while (parts.size() > 2) {
    std::uint32_t best = kNone;
    std::size_t at = 0;
    for (std::size_t i = 0; i + 2 < parts.size(); ++i)
      if (ranks[i] < best) best = ranks[i], at = i;
    if (best == kNone) break;
    parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(at) + 1);
    ranks.erase(ranks.begin() + static_cast<std::ptrdiff_t>(at) + 1);
    ranks[at] = pair_rank(at);
    if (at > 0) ranks[at - 1] = pair_rank(at - 1);
  }
  for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
    auto it = rank_.find(std::string(piece.substr(parts[i], parts[i + 1] - parts[i])));
    if (it == rank_.end()) throw std::logic_error("tekken: byte missing from vocab");
    out->push_back(num_special_ + it->second);
  }
}

std::vector<TokenId> Tekken::Encode(std::string_view text) const {
  std::vector<TokenId> out;
  if (text.empty()) return out;
  UErrorCode status = U_ZERO_ERROR;
  UText* ut = utext_openUTF8(nullptr, text.data(), static_cast<int64_t>(text.size()), &status);
  if (U_FAILURE(status)) throw std::runtime_error("tekken: utext_openUTF8 failed");
  std::unique_ptr<icu::RegexMatcher> m(pattern_->matcher(status));
  if (U_FAILURE(status)) {
    utext_close(ut);
    throw std::runtime_error("tekken: matcher failed");
  }
  m->reset(ut);
  while (m->find(status) && U_SUCCESS(status)) {
    const auto b = static_cast<std::size_t>(m->start64(status));
    const auto e = static_cast<std::size_t>(m->end64(status));
    if (e > b) EncodePiece(text.substr(b, e - b), &out);
  }
  utext_close(ut);
  if (U_FAILURE(status)) throw std::runtime_error(std::string("tekken: regex ") + u_errorName(status));
  return out;
}

std::string Tekken::Decode(std::span<const TokenId> ids, bool keep_special) const {
  std::string s;
  for (TokenId id : ids) {
    if (id >= bytes_.size()) continue;
    if (IsSpecial(id) && !keep_special) continue;
    s += bytes_[id];
  }
  return s;
}

}  // namespace nemochonk
