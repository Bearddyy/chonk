// Mistral consolidated safetensors checkpoint: memory-mapped shards and tensor lookup.
#ifndef NEMOCHONK_CHECKPOINT_HPP_
#define NEMOCHONK_CHECKPOINT_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <string>
#include <unordered_map>
#include <vector>

namespace nemochonk {

struct TensorRef {
  gufo::safetensors::Dtype dtype;
  std::vector<std::uint64_t> shape;
  const std::uint8_t* data = nullptr;  // in the mapping
  std::size_t bytes = 0;
  int shard = 0;
  std::uint64_t offset = 0;  // file offset

  [[nodiscard]] std::uint64_t Elements() const {
    std::uint64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
  }
};

class Checkpoint {
 public:
  // Maps every shard named by consolidated.safetensors.index.json. Throws std::runtime_error.
  explicit Checkpoint(const std::string& dir);
  [[nodiscard]] bool Has(const std::string& name) const { return tensors_.count(name) != 0; }
  // Throws std::out_of_range naming the tensor.
  [[nodiscard]] const TensorRef& Get(const std::string& name) const;
  [[nodiscard]] float ScalarF32(const std::string& name, std::size_t i) const;  // element i as f32 (BF16/F32)
  [[nodiscard]] std::vector<float> F32(const std::string& name) const;
  [[nodiscard]] const std::vector<gufo::core::GgufMappedRegion>& Regions() const { return regions_; }
  [[nodiscard]] const std::string& Dir() const { return dir_; }
  // SHA-256 of the index file and the shard sizes: the identity of the converted-weight cache.
  [[nodiscard]] const std::string& Identity() const { return identity_; }

 private:
  std::string dir_;
  std::vector<gufo::platform::ReadOnlyMappedFile> files_;
  std::vector<gufo::core::GgufMappedRegion> regions_;
  std::unordered_map<std::string, TensorRef> tensors_;
  std::string identity_;
};

float Bf16ToF32(std::uint16_t h);
std::uint16_t F32ToBf16(float f);

}  // namespace nemochonk
#endif
