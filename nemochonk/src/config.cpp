#include "config.hpp"

#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>

namespace nemochonk {
namespace {

using gufo::json::Value;

const Value* Obj(const Value& v, const char* key) {
  const Value* m = v.find(key);
  return m && m->is_object() ? m : nullptr;
}

}  // namespace

std::optional<Config> ParseConfig(const std::string& text, std::string* error) {
  auto fail = [&](const std::string& why) -> std::optional<Config> {
    if (error) *error = "params.json: " + why;
    return std::nullopt;
  };
  Value p;
  try {
    p = gufo::json::parse(text);
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  const Value* gdp = Obj(p, "gdp");
  const Value* dsa = Obj(p, "dsa");
  const Value* moe = Obj(p, "moe");
  const Value* res = Obj(p, "residual");
  const Value* wide = res ? Obj(*res, "wide_residual") : nullptr;
  const Value* ret = wide ? Obj(*wide, "retention") : nullptr;
  if (!gdp || !dsa || !moe || !wide || !ret || !p.contains("hybrid_layer_pattern"))
    return fail("not a NemoChonk params.json (gdp, dsa, moe, residual.wide_residual, hybrid_layer_pattern)");

  Config c;
  c.dim = static_cast<int>(p.member_size("dim"));
  c.vocab = static_cast<int>(p.member_size("vocab_size"));
  c.norm_eps = static_cast<float>(p.member_double("norm_eps"));
  c.max_positions = static_cast<int>(p.member_size("max_position_embeddings"));
  c.clamp = static_cast<float>(p.member_double("squared_relu_tanh_clamp_scale"));
  c.hidden = static_cast<int>(p.member_size("hidden_dim"));
  c.n_heads = static_cast<int>(p.member_size("n_heads"));
  c.head_dim = static_cast<int>(p.member_size("head_dim"));
  c.gdp_heads = static_cast<int>(gdp->member_size("n_qk_heads"));
  c.gdp_k = static_cast<int>(gdp->member_size("qk_head_dim"));
  c.gdp_v = static_cast<int>(gdp->member_size("v_head_dim"));
  c.gdp_conv = static_cast<int>(gdp->member_size("conv_kernel_size"));
  c.gdp_updates = static_cast<int>(gdp->member_size("num_householder"));
  c.idx_heads = static_cast<int>(dsa->member_size("n_heads"));
  c.idx_dim = static_cast<int>(dsa->member_size("head_dim"));
  c.idx_topk = static_cast<int>(dsa->member_size("topk"));
  c.idx_eps = static_cast<float>(dsa->member_double("norm_eps"));
  c.fp8_kv = dsa->find("fp8_kv_cache") && dsa->find("fp8_kv_cache")->as_bool();
  c.n_experts = static_cast<int>(moe->member_size("num_experts"));
  c.top_k = static_cast<int>(moe->member_size("num_experts_per_tok"));
  c.expert_hidden = static_cast<int>(moe->member_size("expert_hidden_dim"));
  c.latent = static_cast<int>(moe->member_size("expert_latent_dim"));
  c.routed_scale = static_cast<float>(moe->member_double("routed_scale"));
  c.streams = static_cast<int>(wide->member_size("num_residuals"));
  c.max_forget = static_cast<float>(ret->member_double("max_forget"));
  if (const Value* mtp = Obj(p, "mtp")) {
    c.mtp_depth = static_cast<int>(mtp->member_size("depth"));
    if (const Value* md = Obj(*mtp, "dsa"))
      c.mtp_fp8_kv = md->find("fp8_kv_cache") && md->find("fp8_kv_cache")->as_bool();
  }
  c.pattern = p.member_str("hybrid_layer_pattern");
  if (const Value* v = Obj(p, "vision_encoder")) {
    c.vision_dim = static_cast<int>(v->member_size("hidden_size"));
    c.vision_layers = static_cast<int>(v->member_size("num_hidden_layers"));
    c.vision_heads = static_cast<int>(v->member_size("num_attention_heads"));
    c.vision_hidden = static_cast<int>(v->member_size("intermediate_size"));
    c.patch = static_cast<int>(v->member_size("patch_size"));
    c.merge = static_cast<int>(v->member_size("spatial_merge_size"));
    c.max_image = static_cast<int>(v->member_size("max_image_size"));
    c.image_token = static_cast<int>(v->member_size("image_token_id"));
    c.image_break = static_cast<int>(v->member_size("image_break_token_id"));
    c.image_end = static_cast<int>(v->member_size("image_end_token_id"));
    c.vision_theta = static_cast<float>(v->member_double("rope_theta"));
    // What this port implements (vLLM pixtral.py as wrapped by mistral_large5): patch merge, pre-projector
    // RMSNorm, bias-free adapter with tanh GELU, 128-wide heads.
    if (v->member_str("mm_projector_id") != "patch_merge" || !v->find("add_pre_mm_projector_layer_norm") ||
        !v->find("add_pre_mm_projector_layer_norm")->as_bool() || v->member_size("num_channels") != 3 ||
        (v->find("adapter_bias") && v->find("adapter_bias")->as_bool()) || c.merge != 2 ||
        !v->find("projector_gelu_tanh_approximate") || !v->find("projector_gelu_tanh_approximate")->as_bool() ||
        c.vision_dim != 128 * c.vision_heads)
      c.vision_layers = 0;
  }

  // Semantics this port implements; anything else is a different model.
  if (p.member_str("nope") != "nope") return fail("only NoPE attention is supported");
  if (moe->member_str("renorm_strategy") != "NORMALIZED_SIGMOID" || moe->member_str("router_bias_space") != "score")
    return fail("unsupported router");
  if (moe->member_size("num_shared_experts") != 1) return fail("expected one shared expert");
  if (p.member_str("ffn_type") != "squared_relu") return fail("expected squared_relu FFNs");
  if (c.n_heads <= 0 || c.head_dim <= 0 || c.dim <= 0 || c.gdp_heads <= 0 || c.streams <= 0)
    return fail("missing dimensions");
  if (static_cast<int>(p.member_size("n_kv_heads")) != 1) return fail("expected one KV head");

  for (int i = 0; i < static_cast<int>(c.pattern.size()); ++i) {
    const char s = c.pattern[static_cast<std::size_t>(i)];
    if (s == 'M' || s == '*') {
      Block b{};
      b.mixer = s == 'M' ? Mixer::kGdp : Mixer::kDsa;
      b.ffn = Ffn::kNone;
      b.mixer_index = i;
      b.ffn_index = -1;
      if (b.mixer == Mixer::kGdp) b.gdp_slot = c.n_gdp++;
      else b.dsa_slot = c.n_dsa++;
      c.blocks.push_back(b);
    } else if (s == '-' || s == 'E') {
      if (c.blocks.empty() || c.blocks.back().ffn != Ffn::kNone) return fail("bad hybrid_layer_pattern");
      Block& b = c.blocks.back();
      if (s == '-') {
        b.ffn = Ffn::kDense;
        b.ffn_index = i;
        ++c.n_dense;
      } else {
        // The checkpoint stores an 'E' FFN's tensors under its mixer's sublayer index.
        b.ffn = Ffn::kMoe;
        b.ffn_index = b.mixer_index;
        b.moe_slot = c.n_moe++;
      }
    } else {
      return fail(std::string("unknown pattern symbol ") + s);
    }
  }
  if (static_cast<int>(p.member_size("n_layers")) != static_cast<int>(c.pattern.size()))
    return fail("n_layers does not match hybrid_layer_pattern");
  return c;
}

std::optional<Config> LoadConfig(const std::string& model_dir, std::string* error) {
  const auto path = std::filesystem::path(model_dir) / "params.json";
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    if (error) *error = "cannot open " + path.string();
    return std::nullopt;
  }
  std::stringstream ss;
  ss << f.rdbuf();
  return ParseConfig(ss.str(), error);
}

}  // namespace nemochonk
