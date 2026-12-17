// The gufo text runner: prompts, tokens and decode steps over the engine. Follows the LFM3 extension's runner.
#include "runner.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/sampling.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "chat_format.hpp"
#include "continuation.hpp"
#include "engine.hpp"
#include "tekken.hpp"
#include "tool_dialect.hpp"

namespace nemochonk {
namespace {
namespace ext = gufo::ext;
namespace sampling = gufo::sampling;
using ext::TextRunnerToken;

// Mistral's recommendation (model card): temperature 1.0, top_p 1.0, min_p 0.005, for every effort.
sampling::TextSamplingDefaults SamplingDefaults() {
  const sampling::TextSamplingValues values{.temperature = 1.0F, .top_p = 1.0F, .min_p = 0.005F};
  return {values, values, values};
}

// The host's tool grammar needs a literal after each call's arguments, where Mistral writes [TOOL_CALLS] for
// the next call or </s>. While a call is open, two unused control tokens stand in for those: kEndCall, spelled
// "</s>", carries EOS's logit and kNextCall, spelled "</s>" + kToolCallsText, carries [TOOL_CALLS]'s, and the
// originals are masked. The model is advanced with the original token, so it sees Mistral's sequence and the
// distribution is unchanged; after kEndCall the next selection stops.
constexpr TokenId kEndCall = 999;   // <SPECIAL_999>
constexpr TokenId kNextCall = 998;  // <SPECIAL_998>

// Without an explicit context, sessions hold 256K tokens (about 1.4 GB of DSA rows each); the model allows 1M.
constexpr std::uint32_t kDefaultContext = 262144;

class State final : public ext::TextRunnerState {
 public:
  State(Session& session, gufo::cache::Adapter& adapter, gufo::cache::Slot& slot, std::size_t vocab)
      : session(&session), logits(vocab), adapter_(&adapter), slot_(&slot) {}
  Session* session;
  std::vector<float> logits;
  bool logits_ready{};
  // Tool-call framing of the current reply (see kEndCall).
  bool in_call{}, ended{};
  void NewReply() {
    in_call = false;
    ended = false;
  }
  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    logits_ready = false;
  }

 private:
  gufo::cache::Adapter* adapter_;
  gufo::cache::Slot* slot_;
};

State& Get(ext::TextRunnerState& state) { return dynamic_cast<State&>(state); }
const State& Get(const ext::TextRunnerState& state) { return dynamic_cast<const State&>(state); }

Effort MapEffort(const gufo::ReasoningOptions& r) {
  // v15 has no "off": a request without reasoning gets the least.
  if (r.enabled && !*r.enabled) return Effort::kLow;
  if (!r.effort) return Effort::kHigh;
  switch (*r.effort) {
    case gufo::ReasoningEffort::kMinimal:
    case gufo::ReasoningEffort::kLow: return Effort::kLow;
    case gufo::ReasoningEffort::kMedium:
    case gufo::ReasoningEffort::kHigh: return Effort::kHigh;
    case gufo::ReasoningEffort::kXHigh:
    case gufo::ReasoningEffort::kMax: return Effort::kMax;
  }
  return Effort::kHigh;
}

std::string ArgumentsJson(const ext::ChatMessage::ToolCall& call) {
  if (call.arguments.empty() && call.partial_arguments) return *call.partial_arguments;
  std::string out = "{";
  for (std::size_t i = 0; i < call.arguments.size(); ++i) {
    const auto& a = call.arguments[i];
    if (i) out += ", ";
    out += gufo::json::Value(a.name).tojson() + ": " + (a.is_string ? gufo::json::Value(a.value).tojson() : a.value);
  }
  return out + "}";
}

class Runner final : public ext::HipTextModelRunner {
 public:
  Runner(std::shared_ptr<Engine> engine, std::unique_ptr<Tekken> tok, std::uint32_t context)
      : engine_(std::move(engine)), tok_(std::move(tok)), ctl_(*tok_), context_(context) {
    const std::string identity = "schema=gufo-text-continuation-v2\nmodel_kind=nemochonk\n" + engine_->Identity() +
                                 "state_abi=nemochonk-v1\ntokenizer=tekken-" + tok_->Version() +
                                 "\nchat_template=mistral-v15\ncontext_tokens=" + std::to_string(context_) + "\n";
    identity_.assign(identity.begin(), identity.end());
    // Control-token spellings, longest first, for TokenizeControl.
    for (TokenId id = 0; id < tok_->NumSpecial(); ++id) {
      const auto text = Piece(id);
      if (id != kEndCall && id != kNextCall && !text.empty() && !text.starts_with("<SPECIAL_")) controls_.emplace_back(std::string(text), id);
    }
    std::ranges::sort(controls_, [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  }

  std::unique_ptr<ext::ComponentCacheResources> CreateComponentCacheResources(gufo::cache::ResourceLedger& ledger,
                                                                              std::size_t) const override {
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<ContinuationAdapter>(engine_, context_, identity_), ledger,
        {[] { return ext::HostSnapshotCeilingBytes(); }, [](std::string_view) {}, [](std::string_view) {}});
  }
  std::unique_ptr<ext::TextRunnerState> BindComponentState(gufo::cache::Adapter& adapter,
                                                           gufo::cache::Slot& slot) const override {
    auto& a = dynamic_cast<ContinuationAdapter&>(adapter);
    return std::make_unique<State>(a.GetSession(slot), adapter, slot, engine_->Cfg().vocab);
  }
  void ReconcileComponentState(ext::TextRunnerState& state, std::size_t) const override {
    Get(state).logits_ready = false;  // read from the restored frontier on demand
    Get(state).NewReply();
  }
  void SetPromptContext(ext::TextRunnerState& state,
                        std::shared_ptr<const ext::TextPromptContext> context) const override {
    if (context) throw std::invalid_argument("nemochonk takes no prompt context");
    Get(state).NewReply();
  }
  ext::TextRunnerDescriptor Descriptor() const override {
    return {.model_id = "NemoChonk-Nano-95B-A7B-Preview",
            .state_abi = "nemochonk-v1",
            .max_context = context_,
            .capabilities = {.incremental_prefill = true,
                             .final_token_advance_required = true,
                             .incremental_text_is_exact = true,
                             .prefix_reuse = true,
                             .partial_prefill_retention = true},
            .sampling_defaults = SamplingDefaults(),
            .scheduling = gufo::sched::TextSchedulingProfile{
                .pass_tokens = ContinuationAdapter::kPrefillPass, .max_layer_groups = 1, .max_yield_decode_width = 1}};
  }
  ext::TextRunnerResourceClaim ResourceClaim() const override {
    return {.resident_weights_bytes = 0,
            .state_capacity_bytes = 0,
            .per_request_state_bytes = 0,
            .temporary_scratch_bytes = 0,
            .retained_snapshot_capacity_bytes = ext::HostSnapshotBudgetBytes(),
            .retained_snapshot_ceiling_bytes = ext::HostSnapshotCeilingBytes()};
  }
  std::shared_ptr<const sampling::ConstraintVocabulary> BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(VocabularySize(), [this](std::uint32_t id) {
      return sampling::ConstraintVocabulary::Piece{std::string(Piece(id)), id == ctl_.eos};
    });
  }
  std::string ToolDialectId() const override { return std::string(kToolDialectId); }
  ReasoningTags ReasoningBudgetTags() const override { return {"[THINK]", "[/THINK]", {"[/THINK]"}}; }
  std::vector<ext::TextExecutionPlan> SupportedPlans() const override {
    return {{ext::TextExecutionPlanKind::kSerial, 1}};
  }
  std::uint32_t VocabularySize() const override { return static_cast<std::uint32_t>(engine_->Cfg().vocab); }

  std::vector<TextRunnerToken> Tokenize(std::string_view text) const override {
    auto ids = tok_->Encode(text);
    return {ids.begin(), ids.end()};
  }
  // Text with control tokens spelled out ("[THINK]", "</s>", kToolCallsText).
  std::vector<TextRunnerToken> TokenizeControl(std::string_view text) const override {
    std::vector<TextRunnerToken> out;
    std::size_t plain = 0, at = 0;
    const auto flush = [&](std::size_t end) {
      if (end > plain) {
        const auto ids = tok_->Encode(text.substr(plain, end - plain));
        out.insert(out.end(), ids.begin(), ids.end());
      }
    };
    while (at < text.size()) {
      const auto match = std::ranges::find_if(controls_, [&](const auto& c) { return text.substr(at).starts_with(c.first); });
      if (match == controls_.end()) {
        ++at;
        continue;
      }
      flush(at);
      out.push_back(match->second);
      at += match->first.size();
      plain = at;
    }
    flush(text.size());
    return out;
  }
  std::optional<std::string> RenderPrompt(const ext::ChatRequest& request) const override {
    const auto ids = RenderTokens(request);
    return Decode(ids);
  }
  std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(const ext::ChatRequest& request) const override {
    return RenderTokens(request);
  }
  std::optional<ext::TextPreparedPrompt> PreparePrompt(const ext::ChatRequest& request) const override {
    // The rendered prompt ends at [/INST] or [/TOOL_RESULTS]; there is no mutable assistant opening. New
    // conversations repeat everything before [MODEL_SETTINGS]: BOS, system prompts and tool declarations.
    auto tokens = RenderTokens(request);
    const auto settings = std::ranges::find(tokens, ctl_.settings);
    const auto shared = settings == tokens.end() ? 0 : static_cast<std::size_t>(settings - tokens.begin());
    return ext::TextPreparedPrompt{std::move(tokens), {}, 0, shared > 1 ? shared : 0};
  }
  ext::InitialOutputState InitialOutputState(const ext::ChatRequest&) const override {
    // The model opens its reasoning itself with [THINK]; the host's parsers take a leading block as reasoning.
    return ext::InitialOutputState::kAuto;
  }
  std::string Decode(std::span<const TextRunnerToken> tokens) const override {
    std::string out;
    for (const auto t : tokens) out += Piece(t);
    return out;
  }

  ext::TextPrefillStep Prefill(ext::TextRunnerState& state, std::span<const TextRunnerToken> prompt,
                               std::size_t offset, std::size_t max_input_tokens) const override {
    auto& s = Get(state);
    s.NewReply();
    if (offset != static_cast<std::size_t>(s.session->pos) || offset >= prompt.size())
      throw std::logic_error("nemochonk prefill frontier mismatch");
    const auto count =
        std::min<std::size_t>({ContinuationAdapter::kPrefillPass, max_input_tokens, prompt.size() - offset});
    if (!count) throw std::invalid_argument("nemochonk prefill budget must be positive");
    const bool last = offset + count == prompt.size();
    const std::vector<std::int32_t> ids(prompt.begin() + offset, prompt.begin() + offset + count);
    engine_->Forward(*s.session, std::span<const std::int32_t>(ids), last ? s.logits.data() : nullptr);
    s.logits_ready = last;
    return {count, last};
  }
  ext::TextDecodeSelection SelectNext(ext::TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& s = Get(state);
    if (!s.logits_ready) {
      engine_->ReadLogits(*s.session, s.logits.data());
      s.logits_ready = true;
    }
    if (s.ended) return {.stop = true, .token = ctl_.eos, .piece = {}, .logprobs = {}};
    constexpr float kMasked = -std::numeric_limits<float>::infinity();
    if (s.in_call) {
      s.logits[kEndCall] = s.logits[ctl_.eos];
      s.logits[kNextCall] = s.logits[ctl_.tool_calls];
      s.logits[ctl_.eos] = s.logits[ctl_.tool_calls] = kMasked;
    } else {
      s.logits[kEndCall] = s.logits[kNextCall] = kMasked;
    }
    const auto token = sampler.Sample(s.logits);
    if (token == ctl_.tool_calls || token == kNextCall) s.in_call = true;
    if (token == kEndCall) s.ended = true;
    const bool stop = state.stop_at_eos() && token == ctl_.eos;
    auto logprobs = sampling::CollectLogprobs(s.logits, token, sampler.config().logprobs);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string() : std::string(Piece(token)),
            .logprobs = std::move(logprobs)};
  }
  void Advance(ext::TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = Get(state);
    const std::int32_t id = static_cast<std::int32_t>(token == kEndCall    ? ctl_.eos
                                                      : token == kNextCall ? ctl_.tool_calls
                                                                           : token);
    engine_->Forward(*s.session, std::span<const std::int32_t>(&id, 1), s.logits.data());
    s.logits_ready = true;
  }
  std::size_t CheckpointPosition(const ext::TextRunnerState& state) const override {
    return static_cast<std::size_t>(Get(state).session->pos);
  }

 private:
  std::string_view Piece(TextRunnerToken id) const {
    if (id == ctl_.tool_calls) return kToolCallsText;
    if (id == kEndCall) return kEndCallText;
    if (id == kNextCall) return kNextCallText;
    return tok_->TokenBytes(id);
  }

  std::vector<TextRunnerToken> RenderTokens(const ext::ChatRequest& request) const {
    ChatPrompt p;
    p.effort = MapEffort(request.reasoning);
    const bool keep_thoughts = request.reasoning.preserve_thinking.value_or(true);
    if (request.tool_choice != ext::ChatRequest::ToolChoice::kNone)
      for (const auto& t : request.tools) p.tools.push_back({t.name, t.description, t.parameters_json});
    for (const auto& m : request.messages) {
      if (!m.images.empty()) throw std::invalid_argument("nemochonk is text only");
      ChatMsg c;
      c.content = m.content;
      switch (m.role) {
        case ext::ChatRole::kSystem:
        case ext::ChatRole::kDeveloper: c.role = ChatMsg::Role::kSystem; break;
        case ext::ChatRole::kUser: c.role = ChatMsg::Role::kUser; break;
        case ext::ChatRole::kAssistant:
          c.role = ChatMsg::Role::kAssistant;
          if (keep_thoughts) c.thought = m.thought;
          for (const auto& call : m.tool_calls) c.tool_calls.push_back({call.id, call.name, ArgumentsJson(call)});
          break;
        case ext::ChatRole::kTool:
          c.role = ChatMsg::Role::kTool;
          c.tool_call_id = m.tool_call_id;
          break;
      }
      p.messages.push_back(std::move(c));
    }
    // A final assistant message is a prefix the reply continues.
    if (!p.messages.empty() && p.messages.back().role == ChatMsg::Role::kAssistant &&
        p.messages.back().tool_calls.empty())
      p.messages.back().prefix = true;
    const auto ids = RenderChat(*tok_, p);
    if (ids.size() >= context_) throw std::invalid_argument("nemochonk prompt exceeds the context");
    return {ids.begin(), ids.end()};
  }

  std::shared_ptr<Engine> engine_;
  std::unique_ptr<Tekken> tok_;
  ControlTokens ctl_;
  std::uint32_t context_;
  gufo::cache::Identity identity_;
  std::vector<std::pair<std::string, TokenId>> controls_;
};

}  // namespace

std::shared_ptr<gufo::ext::TextModelRunner> CreateRunner(const gufo::ext::TextRunnerOptions& options,
                                                         std::string* error) {
  const auto fail = [&](std::string message) -> std::shared_ptr<gufo::ext::TextModelRunner> {
    if (error) *error = "nemochonk: " + std::move(message);
    return nullptr;
  };
  if (options.speculative.backend != gufo::ext::TextSpeculativeBackend::kDisabled)
    return fail("speculative decoding is not supported yet");
  if (options.lora.Requested()) return fail("adapters are not supported");
  try {
    std::string err;
    auto tok = Tekken::Load(options.model_path + "/tekken.json", &err);
    if (!tok) return fail(err);
    LoadOptions lo;
    // Temporary switch until the quality comparison decides the default (NOTES.md).
    if (const char* v = std::getenv("NEMOCHONK_BF16"); v && *v == '1') lo.gdp_bf16 = lo.head_bf16 = true;
    lo.verbose = false;
    auto engine = std::make_shared<Engine>(options.model_path, lo);
    const auto native = static_cast<std::uint32_t>(engine->Cfg().max_positions);
    const std::uint32_t context = options.max_context ? options.max_context : std::min(native, kDefaultContext);
    if (context < 2 || context > native) return fail("context must be 2.." + std::to_string(native));
    return std::make_shared<Runner>(std::move(engine), std::move(tok), context);
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

}  // namespace nemochonk
