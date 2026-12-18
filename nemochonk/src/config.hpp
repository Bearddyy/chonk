// NemoChonk (Mistral 5 Nano) hyperparameters from Mistral's params.json.
#ifndef NEMOCHONK_CONFIG_HPP_
#define NEMOCHONK_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace nemochonk {

enum class Mixer : std::uint8_t { kGdp, kDsa };
enum class Ffn : std::uint8_t { kNone, kDense, kMoe };

// One decoder block: a mixer and an optional FFN. Tensor prefixes are "layers.<index>.".
struct Block {
  Mixer mixer;
  Ffn ffn;
  int mixer_index;  // sublayer index of the mixer (its tensors)
  int ffn_index;    // tensor index of the FFN: own sublayer for dense, the mixer's for MoE; -1 if none
  int gdp_slot = -1;  // 0.. among GDP blocks
  int dsa_slot = -1;  // 0.. among DSA blocks
  int moe_slot = -1;  // 0.. among MoE blocks
};

struct Config {
  int dim = 0;
  int vocab = 0;
  float norm_eps = 0;
  int max_positions = 0;
  float clamp = 0;  // squared-ReLU tanh clamp
  // GDP
  int gdp_heads = 0, gdp_k = 0, gdp_v = 0, gdp_conv = 0, gdp_updates = 0;
  // DSA attention
  int n_heads = 0, head_dim = 0;
  int idx_heads = 0, idx_dim = 0, idx_topk = 0;
  float idx_eps = 0;
  bool fp8_kv = false;
  // FFNs
  int hidden = 0;  // dense / shared FFN hidden
  int n_experts = 0, top_k = 0, expert_hidden = 0, latent = 0;
  float routed_scale = 0;
  // residual streams
  int streams = 0;
  float max_forget = 0;
  // MTP
  int mtp_depth = 0;
  bool mtp_fp8_kv = false;
  // Pixtral vision encoder (vision_encoder in params.json; vision_layers 0 when absent)
  int vision_dim = 0, vision_layers = 0, vision_heads = 0, vision_hidden = 0, patch = 0, merge = 0;
  int max_image = 0, image_token = 0, image_break = 0, image_end = 0;
  float vision_theta = 0;

  std::string pattern;
  std::vector<Block> blocks;
  int n_gdp = 0, n_dsa = 0, n_moe = 0, n_dense = 0;
};

// Parses params.json text. Returns nullopt and sets *error for a model this extension does not run.
std::optional<Config> ParseConfig(const std::string& params_json, std::string* error);
std::optional<Config> LoadConfig(const std::string& model_dir, std::string* error);

}  // namespace nemochonk
#endif
