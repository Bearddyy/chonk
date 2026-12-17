#include "checkpoint.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/sha256.hpp>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>

namespace nemochonk {

float Bf16ToF32(std::uint16_t h) {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::uint16_t F32ToBf16(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

Checkpoint::Checkpoint(const std::string& dir) : dir_(dir) {
  namespace fs = std::filesystem;
  const fs::path index = fs::path(dir) / "consolidated.safetensors.index.json";
  std::ifstream f(index, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + index.string());
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();
  const auto root = gufo::json::parse(text);
  const auto* map = root.find("weight_map");
  if (!map || !map->is_object()) throw std::runtime_error(index.string() + ": no weight_map");
  std::map<std::string, int> shard_of;
  for (const auto& [name, file] : map->members()) shard_of.emplace(file.str(), 0);
  int i = 0;
  std::string identity_text = gufo::crypto::Sha256Hex(
      std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
  for (auto& [file, idx] : shard_of) {
    idx = i++;
    const fs::path path = fs::path(dir) / file;
    std::string error;
    auto mapped = gufo::platform::ReadOnlyMappedFile::Open(path, &error);
    if (!mapped.valid()) throw std::runtime_error("cannot map " + path.string() + ": " + error);
    const auto header = gufo::safetensors::Parse(
        std::span<const std::byte>(reinterpret_cast<const std::byte*>(mapped.data()), mapped.size()));
    for (const auto& t : header.tensors) {
      TensorRef r;
      r.dtype = t.dtype;
      r.shape = t.shape;
      r.offset = header.payload_offset + t.begin;
      r.data = mapped.data() + r.offset;
      r.bytes = static_cast<std::size_t>(t.end - t.begin);
      r.shard = idx;
      tensors_.emplace(t.name, std::move(r));
    }
    identity_text += ":" + file + "=" + std::to_string(mapped.size());
    regions_.push_back({mapped.data(), mapped.size(), mapped.PlatformHandle(), path});
    files_.push_back(std::move(mapped));
  }
  identity_ = gufo::crypto::Sha256Hex(std::span<const std::uint8_t>(
                                          reinterpret_cast<const std::uint8_t*>(identity_text.data()),
                                          identity_text.size()))
                  .substr(0, 16);
}

const TensorRef& Checkpoint::Get(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::out_of_range("checkpoint has no tensor " + name);
  return it->second;
}

float Checkpoint::ScalarF32(const std::string& name, std::size_t i) const {
  const auto& t = Get(name);
  using D = gufo::safetensors::Dtype;
  if (t.dtype == D::kBF16) {
    std::uint16_t h;
    std::memcpy(&h, t.data + 2 * i, 2);
    return Bf16ToF32(h);
  }
  if (t.dtype == D::kF32) {
    float v;
    std::memcpy(&v, t.data + 4 * i, 4);
    return v;
  }
  throw std::runtime_error(name + ": expected BF16 or F32");
}

std::vector<float> Checkpoint::F32(const std::string& name) const {
  const auto& t = Get(name);
  std::vector<float> v(t.Elements());
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = ScalarF32(name, i);
  return v;
}

}  // namespace nemochonk
