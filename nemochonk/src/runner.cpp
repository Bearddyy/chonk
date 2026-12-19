// The gufo text runner: prompts, tokens and decode steps over the engine. Follows the LFM3 extension's runner.
#include "runner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/sha256.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/prompt_lookup.hpp>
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
#include "vision_prep.hpp"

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

// Without an explicit context, sessions hold 512K tokens (about 2.8 GB of DSA rows each); the model allows 1M.
constexpr std::uint32_t kDefaultContext = 524288;

// Rows a copy verifies (the anchor and its copied proposals): kNarrowCopyRows, kMaxVerify after a copy is kept
// whole, back to narrow after a rejected one (each verified row costs about 5 ms).
constexpr int kNarrowCopyRows = 4;

// One image of a prompt: its token block starts at pos ([IMG] * cols + [IMG_BREAK]) * rows, the last [IMG_END].
// The encoder's rows replace the [IMG] tokens; they are computed on the first prefill that needs them.
struct PromptImage {
  int pos = 0;
  std::shared_ptr<const PreparedImage> prep;
};

// The prompt's tokens, for copy drafts: a request whose whole prompt is restored from the cache never prefills.
// Copies only propose, so another tokenization of the same text costs drafts, never output. With images, also
// the images (positions and pixels) and their cache identity.
struct PromptTokens final : ext::TextPromptContext {
  std::vector<std::int32_t> tokens;
  std::vector<PromptImage> images;
  [[nodiscard]] bool TokenizationIndependent() const override { return images.empty(); }
  [[nodiscard]] std::shared_ptr<const ext::TextPromptContext> Realigned(std::span<const TextRunnerToken> aligned,
                                                                       std::size_t, std::size_t,
                                                                       std::size_t) const override {
    if (!images.empty()) return nullptr;
    auto out = std::make_shared<PromptTokens>();
    out->tokens.assign(aligned.begin(), aligned.end());
    return out;
  }
};

class State final : public ext::TextRunnerState {
 public:
  State(Session& session, gufo::cache::Adapter& adapter, gufo::cache::Slot& slot, std::size_t vocab)
      : session(&session), logits(vocab), adapter_(&adapter), slot_(&slot) {}
  Session* session;
  std::vector<float> logits;
  HostFloats verify_logits;  // [Engine::kMaxVerify][vocab], page-locked
  bool logits_ready{};
  // logits came from a screened head (Engine::Verify head_margin): rows below max + logits_margin are -inf.
  double logits_margin = std::numeric_limits<double>::quiet_NaN();
  // Prompt lookup (copy drafts): the tokens run so far (history.size() == session->pos while history_ok) and
  // their index. Copies only propose; the target verifies every token.
  std::vector<std::int32_t> history;
  bool history_ok{};
  gufo::speculative::PromptLookup<std::int32_t> lookup;
  std::shared_ptr<const PromptTokens> prompt;
  // Restores the history from the request's prompt when the session's tokens are its prefix (a cache restore).
  void SyncHistory() {
    const auto pos = static_cast<std::size_t>(session->pos);
    if (history_ok || !prompt || prompt->tokens.size() < pos) return;
    history.assign(prompt->tokens.begin(), prompt->tokens.begin() + static_cast<std::ptrdiff_t>(pos));
    history_ok = true;
  }
  int copy_rows{kNarrowCopyRows};  // rows a copy may verify (anchor included): widens after a whole copy is kept
  int copy_skip{}, copy_penalty{};  // steps without copying after a copy that kept less than half
  // Tool-call framing of the current reply (see kEndCall).
  bool in_call{}, ended{};
  void NewReply() {
    in_call = false;
    ended = false;
  }
  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    logits_ready = false;
    history_ok = false;
  }
  void ResetCopies() {
    lookup.BeginRequest();
    copy_rows = kNarrowCopyRows;
    copy_skip = copy_penalty = 0;
  }

 private:
  gufo::cache::Adapter* adapter_;
  gufo::cache::Slot* slot_;
};

// NEMOCHONK_STEP_PROF=1: per-step timing of DecodeStep (draft, verify, commit, the rest inside it) and of the time
// between steps (gufo's loop outside the runner); a line every 64 steps (stderr).
struct StepProf {
  using Clock = std::chrono::steady_clock;
  bool on = [] { const char* v = std::getenv("NEMOCHONK_STEP_PROF"); return v && *v == '1'; }();
  Clock::time_point last{};
  double outside{}, draft{}, verify{}, commit{}, inside{};
  int steps{}, tokens{};
  static double Ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }
  void Report(int pos) {
    if (++steps < 64) return;
    std::fprintf(stderr, "[step_prof] pos %d steps %d tok %d | per step ms: outside %.2f draft %.2f verify %.2f "
                 "commit %.2f other %.2f\n", pos, steps, tokens, outside / steps, draft / steps, verify / steps,
                 commit / steps, (inside - draft - verify - commit) / steps);
    outside = draft = verify = commit = inside = 0;
    steps = tokens = 0;
  }
};
StepProf& Prof() {
  static StepProf p;
  return p;
}
State& Get(ext::TextRunnerState& state) { return dynamic_cast<State&>(state); }
const State& Get(const ext::TextRunnerState& state) { return dynamic_cast<const State&>(state); }

Effort MapEffort(const gufo::ReasoningOptions& r) {
  // v15 has only low/high/max and no "off": reasoning off gets the least. A request that names no effort
  // and "medium" also get low: clients send medium (Hermes) or nothing (pi) by default, and v15 "high"
  // researches at length before acting. Only an explicit high asks for high.
  if (r.enabled && !*r.enabled) return Effort::kLow;
  if (!r.effort) return Effort::kLow;
  switch (*r.effort) {
    case gufo::ReasoningEffort::kMinimal:
    case gufo::ReasoningEffort::kLow:
    case gufo::ReasoningEffort::kMedium: return Effort::kLow;
    case gufo::ReasoningEffort::kHigh: return Effort::kHigh;
    case gufo::ReasoningEffort::kXHigh:
    case gufo::ReasoningEffort::kMax: return Effort::kMax;
  }
  return Effort::kLow;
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
  Runner(std::shared_ptr<Engine> engine, std::unique_ptr<Tekken> tok, std::uint32_t context, int drafts)
      : engine_(std::move(engine)), tok_(std::move(tok)), ctl_(*tok_), context_(context), drafts_(drafts) {
    const std::string identity = "schema=gufo-text-continuation-v2\nmodel_kind=nemochonk\n" + engine_->Identity() +
                                 "state_abi=nemochonk-v2\ntokenizer=tekken-" + tok_->Version() +
                                 "\nchat_template=mistral-v15\ncontext_tokens=" + std::to_string(context_) + "\n";
    identity_.assign(identity.begin(), identity.end());
    const Config& cfg = engine_->Cfg();
    if (engine_->HasVision())
      geometry_ = {cfg.patch, cfg.merge, cfg.max_image, cfg.image_token, cfg.image_break, cfg.image_end};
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
    // The restored tokens are unknown here; the next Prefill (which gets the whole prompt) restores the history.
    Get(state).history_ok = false;
    Get(state).ResetCopies();
  }
  void SetPromptContext(ext::TextRunnerState& state,
                        std::shared_ptr<const ext::TextPromptContext> context) const override {
    auto& s = Get(state);
    s.prompt = std::dynamic_pointer_cast<const PromptTokens>(context);
    if (context && !s.prompt) throw std::invalid_argument("nemochonk: unexpected prompt context");
    s.NewReply();
  }
  ext::TextRunnerDescriptor Descriptor() const override {
    return {.model_id = "NemoChonk-Nano-95B-A7B-Preview",
            .state_abi = "nemochonk-v2",
            .max_context = context_,
            .capabilities = {.supports_vision = engine_->HasVision(),
                             .incremental_prefill = true,
                             .final_token_advance_required = true,
                             .incremental_text_is_exact = true,
                             .multi_token_decode = drafts_ > 0,
                             .batched_multi_token_decode = drafts_ > 0 && batch_ > 1,
                             .batched_multi_token_decode_max_width = drafts_ > 0 && batch_ > 1 ? batch_ : 0,
                             .prefix_reuse = true,
                             .partial_prefill_retention = true},
            .sampling_defaults = SamplingDefaults(),
            .scheduling = gufo::sched::TextSchedulingProfile{
                .pass_tokens = ContinuationAdapter::kPrefillPass,
                .max_layer_groups = 1,
                .max_yield_decode_width = drafts_ > 0 && batch_ > 1 ? batch_ : 1}};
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
    // Batched decode (MTP steps): one verify pass for up to batch_ sessions (DecodeBatch).
    std::vector<ext::TextExecutionPlan> plans{{ext::TextExecutionPlanKind::kSerial, 1}};
    if (drafts_ > 0)
      for (std::size_t w = 2; w <= batch_; ++w) plans.push_back({ext::TextExecutionPlanKind::kBatched, w});
    return plans;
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
    std::vector<PromptImage> images;
    auto tokens = RenderTokens(request, &images);
    const auto settings = std::ranges::find(tokens, ctl_.settings);
    const auto shared = settings == tokens.end() ? 0 : static_cast<std::size_t>(settings - tokens.begin());
    std::shared_ptr<PromptTokens> context;
    if ((drafts_ > 0 && lookup_) || !images.empty()) {
      context = std::make_shared<PromptTokens>();
      context->tokens.assign(tokens.begin(), tokens.end());
    }
    if (!images.empty()) {
      // Identity of the images up to each one (position, size, processed pixels); a prefix that ends at or before
      // an image holds only the earlier ones, so it shares the cache with prompts that differ after it.
      gufo::crypto::Sha256Hasher hash;
      std::vector<std::uint8_t> before;
      for (const auto& im : images) {
        context->cache_prefixes.push_back({static_cast<std::size_t>(im.pos), before});
        const std::int32_t hdr[3] = {im.pos, im.prep->width, im.prep->height};
        hash.Update({reinterpret_cast<const std::uint8_t*>(hdr), sizeof(hdr)});
        hash.Update(im.prep->digest);
        const auto d = hash.Digest();
        before.assign(d.begin(), d.end());
      }
      context->cache_identity = before;
      context->images = std::move(images);
    }
    return ext::TextPreparedPrompt{std::move(tokens), std::move(context), 0, shared > 1 ? shared : 0};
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
    s.history_ok = false;
    // Image rows of this pass: one run per image row ([IMG] * cols), encoded on first use.
    std::vector<ImageRun> runs;
    std::vector<std::shared_ptr<const std::vector<std::uint16_t>>> keep;
    if (s.prompt) {
      for (const auto& im : s.prompt->images) {
        const std::size_t end = static_cast<std::size_t>(im.pos) + im.prep->TokenCount();
        if (end <= offset || static_cast<std::size_t>(im.pos) >= offset + count) continue;
        keep.push_back(ImageRows(*im.prep));
        const auto dim = static_cast<std::size_t>(engine_->Cfg().dim);
        for (int r = 0; r < im.prep->rows; ++r)
          runs.push_back({im.pos + r * (im.prep->cols + 1), im.prep->cols,
                          keep.back()->data() + static_cast<std::size_t>(r) * im.prep->cols * dim});
      }
    }
    if (runs.empty() && std::ranges::find(ids, engine_->Cfg().image_token) != ids.end())
      throw std::invalid_argument("nemochonk: image tokens without their image");
    engine_->Prefill(*s.session, std::span<const std::int32_t>(ids), last ? s.logits.data() : nullptr, runs);
    s.logits_ready = last;
    s.logits_margin = std::numeric_limits<double>::quiet_NaN();
    s.history.assign(prompt.begin(), prompt.begin() + offset + count);
    s.history_ok = true;
    s.ResetCopies();
    if (Prof().on) {
      Prof().last = StepProf::Clock::now();
      if (last) std::fprintf(stderr, "[step_prof] prefill done at pos %d\n", s.session->pos);
    }
    return {count, last};
  }
  ext::TextDecodeSelection SelectNext(ext::TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& s = Get(state);
    if (s.logits_ready && !std::isnan(s.logits_margin) && !Serves(s.logits_margin, sampler)) s.logits_ready = false;
    if (!s.logits_ready) {
      engine_->ReadLogits(*s.session, s.logits.data());
      s.logits_ready = true;
      s.logits_margin = std::numeric_limits<double>::quiet_NaN();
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
    s.SyncHistory();
    const bool track = s.history_ok && s.history.size() == static_cast<std::size_t>(s.session->pos);
    s.history_ok = false;
    engine_->Forward(*s.session, std::span<const std::int32_t>(&id, 1), s.logits.data());
    s.logits_ready = true;
    s.logits_margin = std::numeric_limits<double>::quiet_NaN();
    if (track) {
      s.history.push_back(id);
      s.history_ok = true;
    }
  }
  // MTP speculative step: the next token, up to drafts_ drafts from the MTP head, one verify pass over them, and
  // standard speculative acceptance (exact for greedy and for sampling). The host accepts the returned tokens;
  // this works on a copy of the sampler and publishes only its draw state.
  ext::TextDecodeStep DecodeStep(ext::TextRunnerState& state, std::size_t max_tokens,
                                 sampling::SamplerState& sampler) const override {
    Spec sp = Begin(state, max_tokens, sampler);
    if (sp.done) return std::move(sp.step);
    Session& ss = *sp.s->session;
    sp.p_v0 = StepProf::Clock::now();
    engine_->Verify(ss, std::span<const std::int32_t>(sp.cand.data(), sp.m + 1), sp.s->verify_logits.data(),
                    sp.margin);
    sp.p_v1 = StepProf::Clock::now();
    return Finish(sp, sp.margin);
  }
  // Several requests' steps with one verify pass over all their rows (Engine::VerifyBatch): drafts are made per
  // request first, then the rows (at most Engine::kMaxBatchRows in all; drafts are trimmed to fit) run together.
  std::vector<ext::TextDecodeStep> DecodeBatch(std::span<const ext::TextRunnerDecode> decodes) const override {
    // NEMOCHONK_BATCH_PROF=1: per batched step, ms in Begin (selection), drafts, verify, Finish (acceptance and
    // commit) and outside (between calls), averaged over 64 steps.
    static const bool bprof = [] { const char* v = std::getenv("NEMOCHONK_BATCH_PROF"); return v && *v == '1'; }();
    static thread_local StepProf::Clock::time_point b_last{};
    static thread_local double b_out = 0, b_begin = 0, b_draft = 0, b_verify = 0, b_finish = 0, b_seats = 0;
    static thread_local int b_steps = 0;
    const auto b0 = StepProf::Clock::now();
    StepProf::Clock::time_point b1 = b0, b2 = b0, b3 = b0;
    std::vector<ext::TextDecodeStep> steps(decodes.size());
    std::vector<std::optional<Spec>> specs(decodes.size());
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      try {
        if (decodes[i].max_tokens == 0) continue;
        specs[i].emplace(Begin(decodes[i].state.get(), decodes[i].max_tokens, decodes[i].sampler.get(), true));
        if (specs[i]->done) {
          steps[i] = std::move(specs[i]->step);
          specs[i].reset();
        }
      } catch (...) {
        steps[i].failure = std::current_exception();
        specs[i].reset();
      }
    }
    b1 = b2 = b3 = StepProf::Clock::now();
    // Greedy MTP drafts of all the requests together (one MTP pass per draft step).
    std::vector<std::size_t> drafting;
    for (std::size_t i = 0; i < decodes.size(); ++i)
      if (specs[i] && specs[i]->draft_n) drafting.push_back(i);
    if (!drafting.empty()) {
      // Drafts that fit the verify rows: one row per request, plus the drafts already made (sampled requests).
      int budget = Engine::kMaxBatchRows;
      for (std::size_t i = 0; i < decodes.size(); ++i)
        if (specs[i]) budget -= 1 + (specs[i]->draft_n ? 0 : specs[i]->n);
      budget = std::max(budget, 1);
      std::vector<Engine::DraftItem> ditems;
      for (const auto i : drafting) {
        Spec& sp = *specs[i];
        ditems.push_back({sp.s->session, sp.cand[0], sp.draft_n, sp.cand.data() + 1, sp.probs.data()});
      }
      std::exception_ptr failed;
      try {
        if (ditems.size() == 1)
          engine_->Draft(*ditems[0].s, ditems[0].t0, ditems[0].n, ditems[0].drafts, {}, ditems[0].probs, MtpConf());
        else
          engine_->DraftBatch(ditems, MtpConf(), budget);
      } catch (...) {
        failed = std::current_exception();
      }
      for (const auto i : drafting) {
        if (failed) {
          steps[i] = {};
          steps[i].failure = failed;
          specs[i]->s->Invalidate();
          specs[i].reset();
          continue;
        }
        try {
          Plan(*specs[i]);
        } catch (...) {
          steps[i] = {};
          steps[i].failure = std::current_exception();
          specs[i].reset();
        }
      }
    }
    std::vector<std::size_t> live;
    for (std::size_t i = 0; i < decodes.size(); ++i)
      if (specs[i]) live.push_back(i);
    if (!live.empty()) {
      // Row budget: trim the longest draft runs first (fewer verified drafts is always valid).
      int rows = 0;
      for (const auto i : live) rows += specs[i]->m + 1;
      while (live.size() > 1 && rows > Engine::kMaxBatchRows) {
        Spec* longest = nullptr;
        for (const auto i : live)
          if (!longest || specs[i]->m > longest->m) longest = &*specs[i];
        if (longest->m == 0) break;
        --longest->m;
        --rows;
      }
      double margin = std::numeric_limits<double>::infinity();
      for (const auto i : live) {
        const double m = specs[i]->margin;
        margin = std::isnan(m) || std::isnan(margin) ? std::numeric_limits<double>::quiet_NaN() : std::min(margin, m);
      }
      std::vector<Engine::VerifyItem> items;
      for (const auto i : live) {
        Spec& sp = *specs[i];
        items.push_back({sp.s->session, std::span<const std::int32_t>(sp.cand.data(), sp.m + 1),
                         sp.s->verify_logits.data()});
      }
      const auto p_v0 = b2 = StepProf::Clock::now();
      std::exception_ptr failed;
      try {
        if (live.size() == 1) engine_->Verify(*items[0].s, items[0].tokens, items[0].logits, margin);
        else engine_->VerifyBatch(items, margin);
      } catch (...) {
        failed = std::current_exception();
      }
      const auto p_v1 = b3 = StepProf::Clock::now();
      for (const auto i : live) {
        Spec& sp = *specs[i];
        if (failed) {
          steps[i] = {};
          steps[i].failure = failed;
          sp.s->Invalidate();
          continue;
        }
        sp.p_v0 = p_v0, sp.p_v1 = p_v1;
        try {
          steps[i] = Finish(sp, margin);
        } catch (...) {
          steps[i] = {};
          steps[i].failure = std::current_exception();
        }
      }
    }
    if (bprof) {
      const auto b4 = StepProf::Clock::now();
      if (b_last != StepProf::Clock::time_point{}) b_out += StepProf::Ms(b_last, b0);
      b_begin += StepProf::Ms(b0, b1), b_draft += StepProf::Ms(b1, b2), b_verify += StepProf::Ms(b2, b3);
      b_finish += StepProf::Ms(b3, b4), b_seats += static_cast<double>(decodes.size());
      b_last = b4;
      if (++b_steps == 64) {
        std::fprintf(stderr, "[batch_prof] seats %.1f | per step ms: outside %.2f begin %.2f draft %.2f verify %.2f "
                     "finish %.2f\n", b_seats / b_steps, b_out / b_steps, b_begin / b_steps, b_draft / b_steps,
                     b_verify / b_steps, b_finish / b_steps);
        b_out = b_begin = b_draft = b_verify = b_finish = b_seats = 0;
        b_steps = 0;
      }
    }
    for (auto& st : steps)
      st.execution_plan = {.kind = ext::TextExecutionPlanKind::kBatched, .physical_width = decodes.size()};
    return steps;
  }
  // One request's speculative step between Begin and Finish.
  struct Spec {
    State* s = nullptr;
    ext::TextRunnerState* state = nullptr;
    sampling::SamplerState* sampler = nullptr;
    std::optional<sampling::SamplerState> work;
    ext::TextDecodeStep step;
    bool done = false;  // complete without a verify
    std::array<std::int32_t, Engine::kMaxVerify> cand{};
    int m = 0, copies = 0;  // drafts to verify (rows m + 1); copied proposals
    int n = 0;              // drafts made
    int draft_n = 0;        // Begin(defer): greedy drafts still to make
    std::size_t copy_start = 0;
    bool track = false, greedy = false;
    std::array<sampling::SamplingDistribution, Engine::kMaxVerify - 1> q;
    std::array<float, Engine::kMaxVerify> probs{};
    double margin = std::numeric_limits<double>::quiet_NaN();
    StepProf::Clock::time_point p_enter, p_d0, p_v0, p_v1;
  };
  // The step up to its verify: the next token, then the drafts (or copies) and the rows to verify. done: the step
  // is complete without a verify (a stop, a plain step, or no room for drafts).
  // defer: a greedy MTP draft is left to the caller (sp.draft_n > 0: Engine::DraftBatch, then Plan).
  Spec Begin(ext::TextRunnerState& state, std::size_t max_tokens, sampling::SamplerState& sampler,
             bool defer = false) const {
    Spec sp;
    auto& s = Get(state);
    sp.s = &s;
    sp.state = &state;
    sp.sampler = &sampler;
    Session& ss = *s.session;
    auto& prof = Prof();
    sp.p_enter = StepProf::Clock::now();
    if (prof.on && prof.last != StepProf::Clock::time_point{}) {
      const double gap = StepProf::Ms(prof.last, sp.p_enter);
      if (gap >= 3) std::fprintf(stderr, "[step_prof] gap %.1f ms before step at pos %d\n", gap, ss.pos);
      if (gap < 1000) prof.outside += gap;
    }
    const int room = ss.capacity - ss.pos;
    // Speculation runs inside tool calls too (their arguments, e.g. written files, are much of an agent's output):
    // verify rows get SelectNext's call framing (kEndCall / kNextCall carry EOS / [TOOL_CALLS]).
    if (drafts_ == 0 || max_tokens < 2 || s.ended || room < 2) {
      sp.step = TextModelRunner::DecodeStep(state, max_tokens, sampler);
      sp.done = true;
      return sp;
    }
    const std::size_t vocab = static_cast<std::size_t>(engine_->Cfg().vocab);
    sp.work.emplace(sampler);
    sampling::SamplerState& work = *sp.work;
    ext::TextDecodeStep& step = sp.step;
    auto first = SelectNext(state, work);
    step.stop = first.stop;
    if (first.stop) {
      step.terminal_logprobs = std::move(first.logprobs);
      sampler.CopyDrawStateFrom(work);
      sp.done = true;
      return sp;
    }
    const auto t0 = first.token;
    step.selections.push_back(std::move(first));
    const int n = std::min<int>({drafts_, static_cast<int>(std::min<std::size_t>(max_tokens - 1, 64)), room - 1});
    sp.n = n;
    if (s.ended || n < 1) {
      sampler.CopyDrawStateFrom(work);
      Advance(state, t0);
      sp.done = true;
      return sp;
    }
    work.Accept(t0);
    const bool greedy = sp.greedy = !work.config().uses_random_sampling() || work.ForcedToken().has_value();
    auto& cand = sp.cand;
    cand[0] = static_cast<std::int32_t>(t0 == kNextCall ? ctl_.tool_calls : t0);  // the token the model runs
    // Copy drafts: when the last tokens repeat an earlier stretch of the context (PromptLookup's rules: 12
    // matching tokens, 24 for sampled requests, which copy only from their prompt; 5 where an accepted copy left
    // off), the tokens that followed it are proposed instead of the MTP head's.
    s.SyncHistory();
    sp.track = s.history_ok && s.history.size() == static_cast<std::size_t>(ss.pos);
    s.history_ok = false;  // until the step's tokens are committed
    if (sp.track) s.history.push_back(cand[0]);
    int copies = 0;
    if (sp.track && lookup_ && s.lookup.Step(static_cast<std::size_t>(ss.pos))) {
      using Lookup = gufo::speculative::PromptLookup<std::int32_t>;
      s.lookup.Extend(s.history, !greedy);
      if (s.copy_skip > 0) {
        --s.copy_skip;
      } else if (const auto m = s.lookup.Find(s.history, {}, greedy ? Lookup::kMinMatch : Lookup::kSampledMinMatch);
                 m.length) {
        const std::size_t limit = std::min<std::size_t>(
            {static_cast<std::size_t>(s.copy_rows - 1), max_tokens - 1, static_cast<std::size_t>(room - 1),
             s.lookup.IndexedTokens() - m.start});
        // Control tokens (EOS, [TOOL_CALLS], [THINK] ...) end a copy: their framing is decided by the target.
        while (static_cast<std::size_t>(copies) < limit && static_cast<std::uint32_t>(s.history[m.start + copies]) >= tok_->NumSpecial()) {
          cand[copies + 1] = s.history[m.start + copies];
          ++copies;
        }
        sp.copy_start = m.start;
      }
    }
    sp.copies = copies;
    auto& q = sp.q;
    auto& probs = sp.probs;
    sp.p_d0 = StepProf::Clock::now();
    if (copies) {
      // a copied proposal is a point mass: accepted with the target's probability of it
    } else if (greedy && defer) {
      sp.draft_n = n;
      return sp;
    } else if (greedy) {
      engine_->Draft(ss, cand[0], n, cand.data() + 1, {}, probs.data(), MtpConf());
    } else {
      auto ds = work.WithoutConstraint();
      engine_->Draft(ss, cand[0], n, cand.data() + 1, [&](const float* l, int k) {
        q[k] = ds.Distribution(std::span<const float>(l, vocab));
        const auto d = q[k].Sample(ds.mutable_rng_state());
        probs[k] = static_cast<float>(q[k].probability(d));
        ds.Accept(d);
        return static_cast<std::int32_t>(d);
      });
    }
    Plan(sp);
    return sp;
  }
  // After the drafts: the rows to verify and the head margin.
  void Plan(Spec& sp) const {
    State& s = *sp.s;
    const std::size_t vocab = static_cast<std::size_t>(engine_->Cfg().vocab);
    const int copies = sp.copies;
    auto& cand = sp.cand;
    auto& probs = sp.probs;
    sp.draft_n = 0;
    // Verify only the drafts likely enough to be accepted (each verified row costs ~5 ms).
    int m = copies ? copies : Engine::DraftsToVerify(probs.data(), sp.n, MtpConf());
    for (int k = 0; k < m; ++k)  // the framing stand-ins are never proposed (the target's selection decides them)
      if (cand[k + 1] == kEndCall || cand[k + 1] == kNextCall) m = k;
    sp.m = m;
    s.verify_logits.resize(Engine::kMaxVerify * vocab);
    sp.margin = HeadMargin(*sp.work);
  }
  static float MtpConf() {
    static const float conf = [] {
      const char* v = std::getenv("NEMOCHONK_MTP_CONF");
      return v ? std::strtof(v, nullptr) : kDefaultMtpConf;
    }();
    return conf;
  }
  // The step after its verify (with head margin `margin`, at most as large as sp.margin): acceptance and commit.
  ext::TextDecodeStep Finish(Spec& sp, double margin) const {
    State& s = *sp.s;
    Session& ss = *s.session;
    auto& prof = Prof();
    sampling::SamplerState& work = *sp.work;
    ext::TextDecodeStep& step = sp.step;
    const auto& cand = sp.cand;
    const auto& q = sp.q;
    const int m = sp.m, copies = sp.copies;
    const bool greedy = sp.greedy;
    const std::size_t vocab = static_cast<std::size_t>(engine_->Cfg().vocab);
    constexpr float kMasked = -std::numeric_limits<float>::infinity();
    int accepted = 0;
    const bool in_call = s.in_call;  // constant in the loop: a call opening ends the step
    std::array<std::pair<float, float>, Engine::kMaxVerify> saved{};  // rows' EOS / [TOOL_CALLS] logits
    int framed = 0;  // rows given the call framing (restored below)
    for (int k = 0; k < m; ++k) {
      // Screened rows serve the sampler only while it needs no row below the margin (a grammar or forced token
      // may start mid-step): otherwise stop here, and the next selection reads the frontier's full logits.
      if (!std::isnan(margin) && !Serves(margin, work)) break;
      float* row = s.verify_logits.data() + k * vocab;
      if (in_call) {  // as SelectNext
        saved[k] = {row[ctl_.eos], row[ctl_.tool_calls]};
        framed = k + 1;
        row[kEndCall] = row[ctl_.eos];
        row[kNextCall] = row[ctl_.tool_calls];
        row[ctl_.eos] = row[ctl_.tool_calls] = kMasked;
      } else {
        row[kEndCall] = row[kNextCall] = kMasked;
      }
      const std::span<const float> vr(row, vocab);
      const auto d = static_cast<TextRunnerToken>(cand[k + 1]);
      if (greedy) {
        auto probe = work;
        if (probe.Sample(vr) != d) break;
        work = std::move(probe);
      } else {
        const auto p = work.Distribution(vr);
        const double pp = p.probability(d), qp = copies ? 1.0 : q[k].probability(d);
        if (!(qp > 0.0 && work.Uniform() * qp < pp)) {
          std::vector<sampling::TokenId> ids;
          std::vector<float> probs;
          if (copies) {
            ids.push_back(d);
            probs.push_back(1.0F);
          } else {
            for (const auto& e : q[k].entries()) {
              ids.push_back(e.token);
              probs.push_back(static_cast<float>(e.value));
            }
          }
          work.DeferSample(p.SampleResidual(ids, probs, work.mutable_rng_state()));
          break;
        }
      }
      if (sp.state->stop_at_eos() && d == ctl_.eos) {
        step.stop = true;
        step.terminal_logprobs = sampling::CollectLogprobs(vr, d, work.config().logprobs);
        break;
      }
      step.selections.push_back({.stop = false,
                                 .token = d,
                                 .piece = std::string(Piece(d)),
                                 .logprobs = sampling::CollectLogprobs(vr, d, work.config().logprobs)});
      work.Accept(d);
      ++accepted;
      if (d == ctl_.tool_calls) {
        s.in_call = true;
        break;
      }
    }
    const auto p_c0 = StepProf::Clock::now();
    engine_->Commit(ss, accepted + 1);
    const auto p_c1 = StepProf::Clock::now();
    if (accepted < framed) {  // SelectNext applies the framing to the raw row
      float* row = s.verify_logits.data() + accepted * vocab;
      row[ctl_.eos] = saved[accepted].first;
      row[ctl_.tool_calls] = saved[accepted].second;
    }
    std::copy_n(s.verify_logits.data() + accepted * vocab, vocab, s.logits.data());
    s.logits_ready = true;
    s.logits_margin = margin;
    if (sp.track) {
      for (int k = 0; k < accepted; ++k) s.history.push_back(cand[k + 1]);
      s.history_ok = true;
    }
    if (copies) {
      s.lookup.Observe(sp.copy_start, static_cast<std::size_t>(copies), static_cast<std::size_t>(accepted));
      if (2 * accepted < copies) {  // back off: 4 steps, doubling to 64
        s.copy_penalty = std::clamp(s.copy_penalty ? 2 * s.copy_penalty : 4, 4, 64);
        s.copy_skip = s.copy_penalty;
      } else {
        s.copy_penalty = 0;
      }
      s.copy_rows = accepted == copies ? Engine::kMaxVerify : kNarrowCopyRows;
      step.lookup_tokens = static_cast<std::size_t>(copies);
      step.lookup_accepted_tokens = static_cast<std::size_t>(accepted);
    }
    sp.sampler->CopyDrawStateFrom(work);
    step.draft_rounds = 1;
    step.draft_tokens = static_cast<std::size_t>(m);
    step.draft_accepted_tokens = static_cast<std::size_t>(accepted);
    if (prof.on) {
      prof.last = StepProf::Clock::now();
      prof.draft += StepProf::Ms(sp.p_d0, sp.p_v0);
      prof.verify += StepProf::Ms(sp.p_v0, sp.p_v1);
      prof.commit += StepProf::Ms(p_c0, p_c1);
      prof.inside += StepProf::Ms(sp.p_enter, prof.last);
      prof.tokens += accepted + 1;
      prof.Report(ss.pos);
    }
    return std::move(step);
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

  // Exact LM-head screening (Engine::Verify head_margin) for this sampler: 0 for greedy (argmax only), and for
  // plain temperature + min-p sampling (gufo's linear path: weight 0 below max + temperature * ln(min_p)) that
  // margin less a slack; NaN (every row) for anything that reads rows below the max otherwise (logprobs,
  // penalties, top-k/top-p, min_keep, an active grammar or forced token).
  double HeadMargin(const sampling::SamplerState& w) const {
    constexpr double kAll = std::numeric_limits<double>::quiet_NaN();
    if (!screen_ || !engine_->CanScreenHead()) return kAll;
    const auto& c = w.config();
    if (c.logprobs || c.penalties_enabled() || c.min_keep > 1 || w.NeedsConstraintMask()) return kAll;
    if (c.temperature == 0.0F) return 0.0;
    if (c.top_k == 0 && c.top_p == 1.0F && c.min_p > 0.0F)
      return static_cast<double>(c.temperature) * std::log(static_cast<double>(c.min_p)) - 1e-3;
    return kAll;
  }
  // Whether rows screened with `margin` hold every row this sampler can use.
  bool Serves(double margin, const sampling::SamplerState& w) const {
    const double need = HeadMargin(w);
    return !std::isnan(need) && need >= margin;
  }

  // Encoder rows of a prepared image: from the cache (by processed-pixel digest), else encoded now (scheduler
  // thread, between passes). The cache keeps the most recent images up to kImageCacheBytes.
  static constexpr std::size_t kImageCacheBytes = 512ull << 20;
  std::shared_ptr<const std::vector<std::uint16_t>> ImageRows(const PreparedImage& im) const {
    std::lock_guard lock(image_mu_);
    for (auto it = image_cache_.begin(); it != image_cache_.end(); ++it)
      if (it->first == im.digest) {
        image_cache_.splice(image_cache_.begin(), image_cache_, it);
        return it->second;
      }
    auto rows = std::make_shared<const std::vector<std::uint16_t>>(
        engine_->EncodeImage(im.pixels.data(), im.width, im.height));
    image_cache_.emplace_front(im.digest, rows);
    image_cache_bytes_ += rows->size() * 2;
    while (image_cache_bytes_ > kImageCacheBytes && image_cache_.size() > 1) {
      image_cache_bytes_ -= image_cache_.back().second->size() * 2;
      image_cache_.pop_back();
    }
    return rows;
  }

  std::vector<TextRunnerToken> RenderTokens(const ext::ChatRequest& request,
                                            std::vector<PromptImage>* images_out = nullptr) const {
    ChatPrompt p;
    std::vector<std::shared_ptr<const PreparedImage>> prepared;
    std::vector<std::size_t> order;  // image numbers in rendering order
    p.effort = MapEffort(request.reasoning);
    const bool keep_thoughts = request.reasoning.preserve_thinking.value_or(true);
    if (request.tool_choice != ext::ChatRequest::ToolChoice::kNone)
      for (const auto& t : request.tools) p.tools.push_back({t.name, t.description, t.parameters_json});
    for (const auto& m : request.messages) {
      ChatMsg c;
      c.content = m.content;
      if (!m.images.empty()) {
        if (!engine_->HasVision()) throw std::invalid_argument("model does not support image input");
        auto parts = m.images;
        std::ranges::stable_sort(parts, {}, &ext::ChatMessage::ImagePart::offset);
        for (const auto& im : parts) {
          if (!im.bytes) throw std::invalid_argument("image has no data");
          c.image_offsets.push_back(im.offset);
          prepared.push_back(std::make_shared<const PreparedImage>(PrepareImage(*im.bytes, geometry_)));
        }
      }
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
    p.image_tokens = [&](std::size_t i) {
      order.push_back(i);
      const auto t = prepared.at(i)->Tokens(geometry_);
      return std::vector<TokenId>(t.begin(), t.end());
    };
    const auto ids = RenderChat(*tok_, p);
    if (ids.size() >= context_) throw std::invalid_argument("nemochonk prompt exceeds the context");
    if (images_out && !order.empty()) {
      // Each image's block, in rendering order: a block starts at an [IMG] that does not follow [IMG]/[IMG_BREAK].
      std::size_t k = 0;
      const TokenId img = geometry_.image_token, brk = geometry_.break_token;
      for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != img || (i && (ids[i - 1] == img || ids[i - 1] == brk))) continue;
        if (k >= order.size()) throw std::logic_error("nemochonk: unexpected image block");
        const auto& prep = prepared[order[k++]];
        const auto block = prep->Tokens(geometry_);
        if (i + block.size() > ids.size() ||
            !std::equal(block.begin(), block.end(), ids.begin() + static_cast<std::ptrdiff_t>(i),
                        [](std::int32_t a, TokenId b) { return static_cast<TokenId>(a) == b; }))
          throw std::logic_error("nemochonk: image block mismatch");
        images_out->push_back({static_cast<int>(i), prep});
      }
      if (k != order.size()) throw std::logic_error("nemochonk: image blocks missing");
    }
    return {ids.begin(), ids.end()};
  }

  std::shared_ptr<Engine> engine_;
  std::unique_ptr<Tekken> tok_;
  ControlTokens ctl_;
  std::uint32_t context_;
  int drafts_;  // MTP drafts per step; 0 decodes one token per step
  bool screen_ = [] {  // exact LM-head screening in verify; NEMOCHONK_SCREEN=0 turns it off
    const char* v = std::getenv("NEMOCHONK_SCREEN");
    return !(v && *v == '0');
  }();
  // Sessions per batched verify (DecodeBatch); NEMOCHONK_BATCH sets it (1 turns batching off).
  std::size_t batch_ = [] {
    const char* v = std::getenv("NEMOCHONK_BATCH");
    return static_cast<std::size_t>(std::clamp(v ? std::atoi(v) : 8, 1, Engine::kMaxBatchRows));
  }();
  bool lookup_ = [] {  // copy drafts (prompt lookup); NEMOCHONK_LOOKUP=0 turns them off
    const char* v = std::getenv("NEMOCHONK_LOOKUP");
    return !(v && *v == '0');
  }();
  gufo::cache::Identity identity_;
  std::vector<std::pair<std::string, TokenId>> controls_;
  ImageGeometry geometry_;
  mutable std::mutex image_mu_;
  mutable std::list<std::pair<std::array<std::uint8_t, 32>, std::shared_ptr<const std::vector<std::uint16_t>>>>
      image_cache_;
  mutable std::size_t image_cache_bytes_ = 0;
};

}  // namespace

std::shared_ptr<gufo::ext::TextModelRunner> CreateRunner(const gufo::ext::TextRunnerOptions& options,
                                                         std::string* error) {
  const auto fail = [&](std::string message) -> std::shared_ptr<gufo::ext::TextModelRunner> {
    if (error) *error = "nemochonk: " + std::move(message);
    return nullptr;
  };
  // MTP (the checkpoint's own head) drafts by default; --speculative off or NEMOCHONK_MTP=0 turns it off.
  // Two drafts: fastest at long context (70K: 53.3 tok/s vs 51.3 with three; short prompts 59.0 vs 60.8).
  int drafts = 2;
  switch (options.speculative.backend) {
    case gufo::ext::TextSpeculativeBackend::kDisabled:
      if (options.speculative.off) drafts = 0;
      break;
    case gufo::ext::TextSpeculativeBackend::kMtp:
      drafts = static_cast<int>(std::clamp<std::uint32_t>(options.speculative.max_draft_tokens, 1,
                                                          Engine::kMaxVerify - 1));
      break;
    default: return fail("only --speculative mtp is supported");
  }
  if (const char* v = std::getenv("NEMOCHONK_MTP"); v && *v) drafts = std::clamp(std::atoi(v), 0, Engine::kMaxVerify - 1);
  if (options.lora.Requested()) return fail("adapters are not supported");
  try {
    std::string err;
    auto tok = Tekken::Load(options.model_path + "/tekken.json", &err);
    if (!tok) return fail(err);
    LoadOptions lo;
    // Temporary switch until the quality comparison decides the default (NOTES.md).
    if (const char* v = std::getenv("NEMOCHONK_BF16"); v && *v == '1') lo.gdp_bf16 = lo.head_bf16 = true;
    lo.verbose = false;
    lo.mtp = drafts > 0;
    auto engine = std::make_shared<Engine>(options.model_path, lo);
    const auto native = static_cast<std::uint32_t>(engine->Cfg().max_positions);
    const std::uint32_t context = options.max_context ? options.max_context : std::min(native, kDefaultContext);
    if (context < 2 || context > native) return fail("context must be 2.." + std::to_string(native));
    if (!engine->HasMtp()) drafts = 0;
    return std::make_shared<Runner>(std::move(engine), std::move(tok), context, drafts);
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

}  // namespace nemochonk
