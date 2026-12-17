// NemoChonk GPU model: device weights, per-sequence state and the forward pass.
#ifndef NEMOCHONK_ENGINE_HPP_
#define NEMOCHONK_ENGINE_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "config.hpp"
#include "hip/ops.hpp"

namespace nemochonk {

class Checkpoint;

struct LoadOptions {
  bool gdp_bf16 = false;    // keep GDP projections in BF16 (as Mistral) instead of Q8_0
  bool head_bf16 = false;   // keep the LM head in BF16
  std::string cache_dir;    // converted-weight cache; empty disables it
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
struct Session {
  int pos = 0;
  bool coherent = true;             // false while restoring or after a failed forward
  SessionHooks* hooks = nullptr;
  gpu::bf16* frontier = nullptr;    // the last token's residual streams [streams][dim]
  int capacity = 0;
  std::vector<float*> ssm;          // per GDP slot [H][V][K]
  std::vector<gpu::bf16*> conv;     // per GDP slot [3][C]
  std::vector<std::uint8_t*> kc, vc, ic;  // per DSA slot: K, V codes [cap][256]; indexer key codes [cap][128]
  std::vector<float*> ks, vs, is;   // scales: [cap][2], [cap][2], [cap]
  DeviceAlloc mem;
};

struct BlockDump {
  int block;
  std::vector<std::uint16_t> mixer_out;  // [T][dim] bf16
  std::vector<std::uint16_t> streams;    // [T][streams][dim]
  std::vector<std::int32_t> moe_ids;     // [T][topk]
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
  // Same, from a span; logits (vocab floats, host) may be null. Synchronises before returning.
  void Forward(Session& s, std::span<const std::int32_t> tokens, float* logits,
               const std::function<void(const BlockDump&)>& dump = {});
  // Logits of the token at the frontier (pos - 1), from the saved residual streams.
  void ReadLogits(Session& s, float* logits);
  void Reset(Session& s);
  void BeginRestore(Session& s);
  void FinishRestore(Session& s, std::uint32_t pos);
  [[nodiscard]] std::int32_t Greedy(const std::vector<float>& logits) const;
  [[nodiscard]] std::size_t WeightBytes() const;
  // Checkpoint identity and the weight formats: what makes two engines compute the same state.
  [[nodiscard]] const std::string& Identity() const { return identity_; }

 private:
  void Chunk(Session& s, const std::int32_t* tokens, int T, bool want_logits,
             const std::function<void(const BlockDump&)>& dump);
  Config cfg_;
  std::string identity_;
  std::unique_ptr<Model> m_;
  hipStream_t stream_ = nullptr;
};

}  // namespace nemochonk
#endif
