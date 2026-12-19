// NemoChonk GPU model: device weights, per-sequence state and the forward pass.
#ifndef NEMOCHONK_ENGINE_HPP_
#define NEMOCHONK_ENGINE_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "config.hpp"
#include "hip/ops.hpp"

namespace nemochonk {

class Checkpoint;

struct LoadOptions {
  bool gdp_bf16 = false;    // keep GDP projections in BF16 (as Mistral) instead of Q8_0
  bool head_bf16 = false;   // keep the LM head in BF16
  std::string cache_dir;    // converted-weight cache; empty disables it
  bool mtp = true;          // load the MTP head and keep its rows (speculative decoding)
  bool vision = true;       // load the Pixtral vision encoder when the checkpoint has one (NEMOCHONK_VISION=0: no)
  bool verbose = true;
};

// Device memory owned by the model or a session.
class DeviceAlloc {
 public:
  DeviceAlloc() = default;
  ~DeviceAlloc();
  DeviceAlloc(const DeviceAlloc&) = delete;
  DeviceAlloc& operator=(const DeviceAlloc&) = delete;
  void* Get(std::size_t bytes);  // 256-byte aligned, zeroed
  [[nodiscard]] std::size_t Bytes() const { return bytes_; }

 private:
  std::vector<void*> blocks_;
  char* cur_ = nullptr;
  std::size_t left_ = 0, bytes_ = 0;
};

struct Model;

// Installed by the cache adapter. Called on the host before the session changes; may throw to refuse.
class SessionHooks {
 public:
  virtual ~SessionHooks() = default;
  virtual void BeforeWrite(std::uint32_t first, std::uint32_t end) = 0;  // rows [first, end) are written
  virtual void BeforeReset() = 0;
};

// One sequence's recurrent and attention state.
// Most extra draft-vocabulary ids a session tracks (see Session::draft_map).
inline constexpr std::size_t kMaxDraftExtra = 65536;
// Default threshold of Engine::DraftsToVerify (NEMOCHONK_MTP_CONF overrides).
inline constexpr float kDefaultMtpConf = 0.45f;

struct Session {
  int pos = 0;
  bool coherent = true;             // false while restoring or after a failed forward
  SessionHooks* hooks = nullptr;
  gpu::bf16* frontier = nullptr;    // the last token's residual streams [streams][dim]
  int capacity = 0;
  std::vector<float*> ssm;          // per GDP slot [H][V][K]
  std::vector<gpu::bf16*> conv;     // per GDP slot [3][C]
  // Per DSA slot (the trunk's, then the MTP layer's when loaded): K, V codes [cap][256]; indexer key codes
  // [cap][128]. MTP row r holds the MTP layer's keys for token r and the trunk's hidden state at r - 1.
  std::vector<std::uint8_t*> kc, vc, ic;
  std::vector<float*> ks, vs, is;   // scales: [cap][2], [cap][2], [cap]
  // Draft vocabulary (MTP with a subset head): the static ids, then ids this session has run that are not among
  // them (context tokens are often copied). Kept across Reset and restores; it only affects draft acceptance.
  std::int32_t* draft_map = nullptr;          // device [static + kMaxDraftExtra]
  std::vector<std::int32_t> draft_extra_ids;  // host copy of the extras (reserved, never reallocated)
  std::vector<std::uint64_t> draft_seen;      // vocab bits
  DeviceAlloc mem;
};

// Input rows that replace the token embeddings at positions pos .. pos + count - 1 (an image's [IMG] run):
// host bf16 [count][dim], from Engine::EncodeImage.
struct ImageRun {
  int pos = 0;
  int count = 0;
  const std::uint16_t* rows = nullptr;
};

struct BlockDump {
  int block;
  std::vector<std::uint16_t> mixer_out;  // [T][dim] bf16
  std::vector<std::uint16_t> streams;    // [T][streams][dim]
  std::vector<std::int32_t> moe_ids;     // [T][topk]
};

// Page-locked host floats (the verify logits): device copies land directly, where pageable memory is staged through
// a bounce buffer in chunks (~0.5 ms per verified session at 8 seats). Contents are not kept across a growing resize.
class HostFloats {
 public:
  HostFloats() = default;
  HostFloats(const HostFloats&) = delete;
  HostFloats& operator=(const HostFloats&) = delete;
  HostFloats(HostFloats&& o) noexcept : p_(o.p_), cap_(o.cap_), size_(o.size_) { o.p_ = nullptr, o.cap_ = o.size_ = 0; }
  HostFloats& operator=(HostFloats&& o) noexcept {
    std::swap(p_, o.p_), std::swap(cap_, o.cap_), std::swap(size_, o.size_);
    return *this;
  }
  ~HostFloats() {
    if (p_) (void)hipHostFree(p_);
  }
  void resize(std::size_t n) {
    if (n > cap_) {
      if (p_) (void)hipHostFree(p_);
      p_ = nullptr, cap_ = 0;
      void* q = nullptr;
      if (hipHostMalloc(&q, n * sizeof(float), hipHostMallocDefault) != hipSuccess)
        throw std::runtime_error("nemochonk: pinned host allocation failed");
      p_ = static_cast<float*>(q), cap_ = n;
    }
    size_ = n;
  }
  [[nodiscard]] float* data() { return p_; }
  [[nodiscard]] const float* data() const { return p_; }
  [[nodiscard]] std::size_t size() const { return size_; }
  [[nodiscard]] float* begin() { return p_; }
  [[nodiscard]] float* end() { return p_ + size_; }

 private:
  float* p_ = nullptr;
  std::size_t cap_ = 0, size_ = 0;
};

// Rows [r0, r0 + T) of an engine pass that belong to session s at positions pos0.. (batched verify; internal).
struct RowGroup {
  Session* s = nullptr;
  int r0 = 0, T = 0, pos0 = 0;
  gpu::bf16* hp = nullptr;   // the MTP input hidden state before the first row [dim]
  float* ghist = nullptr;    // verify: GDP state history, per GDP slot ghist_ld rows of [H][V][K]
  int ghist_ld = 0;
  gpu::bf16* chist = nullptr;  // verify: conv history, per GDP slot [3 + kMaxVerify][C]
};

class Engine {
 public:
  Engine(const std::string& model_dir, const LoadOptions& opt);
  ~Engine();
  [[nodiscard]] const Config& Cfg() const { return cfg_; }

  [[nodiscard]] std::unique_ptr<Session> NewSession(int capacity);
  // Runs tokens (any count) at session->pos and advances it. With logits non-null, writes the f32 logits of
  // the last token (vocab floats, host). With dump, calls it after every block of every chunk.
  void Forward(Session& s, const std::vector<std::int32_t>& tokens, std::vector<float>* logits,
               const std::function<void(const BlockDump&)>& dump = {});
  // Same, from a span; logits (vocab floats, host) may be null. Synchronises before returning. prompt: run the
  // prefill kernels at every pass size, so a prompt's state does not depend on where it is split (cache restores).
  // images: runs (absolute positions) whose rows replace the embeddings of the tokens they cover.
  void Forward(Session& s, std::span<const std::int32_t> tokens, float* logits,
               const std::function<void(const BlockDump&)>& dump = {}, bool prompt = false,
               std::span<const ImageRun> images = {});
  void Prefill(Session& s, std::span<const std::int32_t> tokens, float* logits, std::span<const ImageRun> images = {}) {
    Forward(s, tokens, logits, {}, true, images);
  }
  // Pixtral vision encoder (HasVision): pixels [3][height][width] f32, normalized, width and height multiples of
  // patch * merge. Returns the (height / 28) * (width / 28) input rows [rows][dim] (bf16, raster order) that replace
  // the image's [IMG] tokens. Runs on the engine's stream: call it where the forward passes run.
  [[nodiscard]] bool HasVision() const { return vision_; }
  [[nodiscard]] std::vector<std::uint16_t> EncodeImage(const float* pixels, int width, int height);
  // Logits of the token at the frontier (pos - 1), from the saved residual streams.
  void ReadLogits(Session& s, float* logits);
  void Reset(Session& s);
  void BeginRestore(Session& s);
  void FinishRestore(Session& s, std::uint32_t pos);
  [[nodiscard]] std::int32_t Greedy(const std::vector<float>& logits) const;

  // Speculative decoding with the MTP head (HasMtp). Rows verified per step: the next token and its drafts.
  static constexpr int kMaxVerify = 8;
  [[nodiscard]] bool HasMtp() const { return mtp_; }
  [[nodiscard]] int DsaSlots() const { return cfg_.n_dsa + (mtp_ ? 1 : 0); }
  // Drafts n (1..kMaxVerify - 1) tokens to follow t0, the token at s.pos (not yet run), into drafts. With pick
  // empty, greedily on the device; else pick(logits of draft k: vocab floats on the host, k) chooses each.
  // Writes MTP rows s.pos .. s.pos + n - 1 (past the frontier); the session does not advance.
  // probs (greedy only): the draft head's probability of each draft (softmax over the draft vocabulary).
  // stop_below > 0 (greedy): stop once the product of the draft probabilities is below it, as DraftBatch does.
  void Draft(Session& s, std::int32_t t0, int n, std::int32_t* drafts,
             const std::function<std::int32_t(const float*, int)>& pick = {}, float* probs = nullptr,
             float stop_below = 0.0f);
  // Greedy Draft for several sessions (at most kMaxBatchRows): each draft step is one MTP pass over the sessions
  // that still need drafts, so each MTP weight is read once per step for all of them.
  struct DraftItem {
    Session* s = nullptr;
    std::int32_t t0 = 0;
    int n = 0;
    std::int32_t* drafts = nullptr;  // [n], host
    float* probs = nullptr;          // [n], host (may be null)
  };
  // stop_below > 0: a session stops drafting once the product of its draft probabilities is below it (the drafts a
  // DraftsToVerify with that threshold would not verify); budget > 0: at most that many drafts in all (sessions with
  // the highest products continue). Drafts not made read as token 0 with probability 0. Each step after the first
  // then waits for the previous one (a small read of its tokens and probabilities).
  void DraftBatch(std::span<const DraftItem> items, float stop_below = 0.0f, int budget = 0);
  // How many of n drafts to verify: the longest prefix whose cumulative draft probability is >= threshold
  // (each verified row costs about a quarter of a token; rows unlikely to be accepted are not worth it).
  static int DraftsToVerify(const float* probs, int n, float threshold) {
    float c = 1.0f;
    int m = 0;
    while (m < n && (c *= probs[m]) >= threshold) ++m;
    return m;
  }
  // Runs tokens (1..kMaxVerify) at s.pos and writes the logits of every row ([T][vocab], host). The session stays
  // incoherent until Commit keeps the first `accepted` (1..T) of them; nothing else may run in between.
  // head_margin (finite): screen the LM head exactly (gpu::HeadScreen) and leave -inf in every row that can be
  // neither the argmax (margin 0) nor within margin of it (min-p: temperature * ln(min_p)); NaN: every row.
  void Verify(Session& s, std::span<const std::int32_t> tokens, float* logits,
              double head_margin = std::numeric_limits<double>::quiet_NaN());
  // Verify for several sessions in one pass: their rows run together (kMaxBatchRows in all), so each weight is
  // read once for all of them. Each session's logits are the same as from Verify alone. Every session then needs
  // its Commit (any order) before anything else runs. head_margin applies to every row (the smallest margin any
  // session needs; NaN if one needs every row).
  static constexpr int kMaxBatchRows = 16;
  struct VerifyItem {
    Session* s = nullptr;
    std::span<const std::int32_t> tokens;
    float* logits = nullptr;  // [tokens][vocab], host
  };
  void VerifyBatch(std::span<const VerifyItem> items,
                   double head_margin = std::numeric_limits<double>::quiet_NaN());
  [[nodiscard]] bool CanScreenHead() const;
  // Rows rescored exactly in the last screened verify, summed over its rows (diagnostic).
  [[nodiscard]] std::uint32_t LastScreenKept() const;
  void Commit(Session& s, int accepted);
  [[nodiscard]] std::size_t WeightBytes() const;
  // Checkpoint identity and the weight formats: what makes two engines compute the same state.
  [[nodiscard]] const std::string& Identity() const { return identity_; }

 private:
  // logit_rows: 0, 1 (the last row) or T (every row). verify keeps per-token GDP state for Commit.
  // The groups' rows run as one pass (groups in row order; their sessions advance by their rows).
  void Chunk(std::span<const RowGroup> groups, const std::int32_t* tokens, int logit_rows, bool verify, bool prompt,
             const std::function<void(const BlockDump&)>& dump);
  // The MTP layer over the groups' rows (T in all), whose input rows the caller has put in scratch. full (one
  // group of one row): through the head (logits of the row, its hidden state); else only the rows' keys.
  // Full passes over several groups (one row each, DraftBatch) write row r's head logits at head_out + r * head_ld.
  void MtpPass(std::span<const RowGroup> groups, int T, bool full, bool prompt, float* head_out = nullptr,
               std::size_t head_ld = 0);
  void NoteDraftTokens(Session& s, const std::int32_t* tokens, int T);
  void MtpFrontierHidden(Session& s);
  void ApplyImages(Session& s, int pos0, int T);
  Config cfg_;
  bool mtp_ = false;
  bool vision_ = false;
  std::span<const ImageRun> images_;  // during Forward
  std::vector<RowGroup> pending_;  // verified groups awaiting Commit
  double head_margin_ = std::numeric_limits<double>::quiet_NaN();  // for Chunk's logit rows (Verify)
  std::string identity_;
  std::unique_ptr<Model> m_;
  hipStream_t stream_ = nullptr;
};

}  // namespace nemochonk
#endif
