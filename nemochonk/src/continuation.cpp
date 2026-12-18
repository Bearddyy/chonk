// Adapted from the LFM3 gufo extension's continuation adapter (MIT, gufo contributors).
#include "continuation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <gufo/ext/snapshot_copy.hpp>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace nemochonk {
namespace {
using cache::Rows;
using cache::TransferResult;

void Check(hipError_t result) {
  if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}

struct Metadata {
  std::uint32_t version{1};
  std::uint32_t position{};
};
static_assert(sizeof(Metadata) <= kMetadataBytes);

using Coverage = std::vector<std::pair<std::size_t, std::size_t>>;
bool Covered(Coverage ranges, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = 0;
  for (const auto& [first, last] : ranges) {
    if (first > frontier) return false;
    frontier = std::max(frontier, last);
  }
  return frontier == end;
}
}  // namespace

class ContinuationAdapter::State final : public cache::Slot, public SessionHooks {
 public:
  State(ContinuationAdapter& adapter, cache::MutationGuard& guard, std::unique_ptr<Session> session)
      : adapter(adapter), guard(guard), session(std::move(session)) {
    this->session->hooks = this;
  }
  struct Job {
    State* owner;
    bool load;
    std::optional<cache::Completion> completion;
    std::optional<TransferResult> result;
    mutable std::mutex mutex;
    bool Settled() const noexcept {
      const std::lock_guard lock(mutex);
      return result.has_value();
    }
    bool Ready() const noexcept {
      const std::lock_guard lock(mutex);
      return result || completion->Ready();
    }
    TransferResult Wait() noexcept {
      const std::lock_guard lock(mutex);
      if (!result) {
        result = completion->Wait();
        completion.reset();
        if (load && *result == TransferResult::kFailed) owner->failed = true;
        --owner->pending;
      }
      return *result;
    }
  };
  class Signal final : public cache::CompletionSignal {
   public:
    explicit Signal(std::shared_ptr<Job> job) : job_(std::move(job)) {}
    bool Ready() const noexcept override { return job_->Ready(); }
    TransferResult Wait() noexcept override { return job_->Wait(); }

   private:
    std::shared_ptr<Job> job_;
  };
  ~State() override {
    for (const auto& job : jobs) (void)job->Wait();
    Release();
    session->hooks = nullptr;
  }
  bool IsValid() const noexcept override { return !restoring && !failed && session->coherent; }
  void RequireIdle() const {
    if (restoring || failed || pending) throw std::logic_error("nemochonk slot is not ready for execution");
  }
  void BeforeWrite(std::uint32_t first, std::uint32_t end) override {
    RequireIdle();
    for (const auto& c : adapter.components_)
      if (c.descriptor.kind == cache::ComponentKind::kAppendRows) guard.BeforeOverwrite(c.descriptor.id, first, end);
  }
  void BeforeReset() override {
    if (invalidating) return;
    RequireIdle();
    GuardAll();
  }
  void GuardAll() {
    for (const auto& c : adapter.components_)
      if (c.descriptor.kind == cache::ComponentKind::kAppendRows)
        guard.BeforeOverwrite(c.descriptor.id, 0, adapter.context_);
  }
  void Release() noexcept {
    for (const auto& c : adapter.components_)
      if (c.descriptor.kind == cache::ComponentKind::kAppendRows)
        guard.BeforeRelease(c.descriptor.id, 0, adapter.context_);
  }
  ContinuationAdapter& adapter;
  cache::MutationGuard& guard;
  std::unique_ptr<Session> session;
  bool restoring{false}, invalidating{false};
  std::atomic<bool> failed{false};
  std::atomic<std::size_t> pending{0};
  std::mutex jobs_mutex;
  std::vector<std::shared_ptr<Job>> jobs;
  std::vector<cache::ComponentPosition> expected;
  std::vector<Coverage> coverage;
  std::array<std::byte, kMetadataBytes> metadata{};
};

ContinuationAdapter::ContinuationAdapter(std::shared_ptr<Engine> engine, std::uint32_t context,
                                         cache::Identity identity)
    : engine_(std::move(engine)), context_(context), identity_(std::move(identity)) {
  if (!engine_ || !context_ || identity_.empty()) throw std::invalid_argument("invalid nemochonk adapter");
  const Config& c = engine_->Cfg();
  const auto add = [&](Part part, std::size_t row, std::size_t state, int slot = 0) {
    const auto id = static_cast<std::uint32_t>(components_.size() + 1);
    components_.push_back(
        {{{id}, 1, row ? cache::ComponentKind::kAppendRows : cache::ComponentKind::kPrivateState, row,
          row ? Rows{256} : 0, state},
         part,
         slot});
  };
  const int conv_channels = c.gdp_heads * (c.gdp_k + c.gdp_updates * (c.gdp_k + c.gdp_v));
  add(Part::kMetadata, 0, kMetadataBytes);
  add(Part::kFrontier, 0, 2 * static_cast<std::size_t>(c.streams) * c.dim);
  for (int i = 0; i < c.n_gdp; ++i) {
    add(Part::kSsm, 0, sizeof(float) * c.gdp_heads * c.gdp_v * c.gdp_k, i);
    add(Part::kConv, 0, 2 * static_cast<std::size_t>(c.gdp_conv - 1) * conv_channels, i);
  }
  const std::size_t scale_groups = c.head_dim / 128;
  for (int i = 0; i < engine_->DsaSlots(); ++i) {  // the trunk's, then the MTP layer's rows
    add(Part::kKeyCodes, c.head_dim, 0, i);
    add(Part::kKeyScales, 4 * scale_groups, 0, i);
    add(Part::kValueCodes, c.head_dim, 0, i);
    add(Part::kValueScales, 4 * scale_groups, 0, i);
    add(Part::kIdxCodes, c.idx_dim, 0, i);
    add(Part::kIdxScales, 4, 0, i);
  }
  for (const auto& comp : components_) descriptors_.push_back(comp.descriptor);
  const auto put = [&](std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) identity_.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
  };
  put(1);  // component layout version
  put(context);
}

ContinuationAdapter::~ContinuationAdapter() = default;

std::vector<cache::BackingClass> ContinuationAdapter::BackingPlan(std::size_t ram) const {
  // As LFM3: contiguous 64 KiB pages with per-block metadata, 90% of the budget past 4 MiB.
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header) return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks) return {};
  return {{page, blocks, header + blocks * per_block}};
}

ContinuationAdapter::State& ContinuationAdapter::As(cache::Slot& slot) const {
  auto& state = dynamic_cast<State&>(slot);
  if (&state.adapter != this) throw std::invalid_argument("slot belongs to another nemochonk adapter");
  return state;
}
const ContinuationAdapter::State& ContinuationAdapter::As(const cache::Slot& slot) const {
  return As(const_cast<cache::Slot&>(slot));
}
Session& ContinuationAdapter::GetSession(cache::Slot& slot) {
  auto& state = As(slot);
  state.RequireIdle();
  return *state.session;
}
cache::Capabilities ContinuationAdapter::GetCapabilities() const {
  return {.continuation = true, .persistent_encoding = true};
}
std::span<const cache::ComponentDescriptor> ContinuationAdapter::Components() const { return descriptors_; }
cache::Identity ContinuationAdapter::CompatibilityIdentity() const { return identity_; }

std::unique_ptr<cache::Slot> ContinuationAdapter::CreateSlot(cache::MutationGuard& guard) {
  return std::make_unique<State>(*this, guard, engine_->NewSession(static_cast<int>(context_)));
}

std::vector<cache::ComponentPosition> ContinuationAdapter::PositionsAt(std::uint32_t position) const {
  if (position > context_) throw std::invalid_argument("invalid nemochonk frontier");
  std::vector<cache::ComponentPosition> positions;
  positions.reserve(components_.size());
  for (const auto& c : components_) positions.push_back({c.descriptor.id, position});
  return positions;
}

std::vector<cache::ComponentPosition> ContinuationAdapter::Positions(const cache::Slot& slot) const {
  const auto& state = As(slot);
  if (!state.IsValid()) throw std::logic_error("cannot query an invalid nemochonk slot");
  return PositionsAt(static_cast<std::uint32_t>(state.session->pos));
}

std::vector<Rows> ContinuationAdapter::PlanPrefill(const cache::Slot& slot, Rows first, Rows end) const {
  const auto& state = As(slot);
  if (!state.IsValid() || first > end || end > context_) throw std::invalid_argument("invalid nemochonk prefill plan");
  std::vector<Rows> result;
  while (first < end) {
    first += std::min(end - first, kPrefillPass);
    result.push_back(first);
  }
  return result;
}

const Component& ContinuationAdapter::Get(cache::ComponentId id) const {
  if (!id.value || id.value > components_.size()) throw std::invalid_argument("invalid nemochonk component ID");
  return components_[id.value - 1];
}

void* ContinuationAdapter::Data(State& state, const Component& c) const {
  Session& s = *state.session;
  switch (c.part) {
    case Part::kMetadata: return state.metadata.data();
    case Part::kFrontier: return s.frontier;
    case Part::kSsm: return s.ssm[c.slot];
    case Part::kConv: return s.conv[c.slot];
    case Part::kKeyCodes: return s.kc[c.slot];
    case Part::kKeyScales: return s.ks[c.slot];
    case Part::kValueCodes: return s.vc[c.slot];
    case Part::kValueScales: return s.vs[c.slot];
    case Part::kIdxCodes: return s.ic[c.slot];
    case Part::kIdxScales: return s.is[c.slot];
  }
  throw std::invalid_argument("unknown nemochonk component");
}

void ContinuationAdapter::BeginRestore(cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  state.RequireIdle();
  if (positions.size() != descriptors_.size()) throw std::invalid_argument("incomplete nemochonk restore positions");
  std::vector<cache::ComponentPosition> ordered;
  ordered.reserve(descriptors_.size());
  for (const auto& d : descriptors_) {
    if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) != 1)
      throw std::invalid_argument("missing or duplicate nemochonk frontier");
    ordered.push_back(*std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
  }
  if (ordered.front().valid_rows > context_) throw std::invalid_argument("nemochonk frontier exceeds context");
  const auto target = static_cast<std::uint32_t>(ordered.front().valid_rows);
  if (ordered != PositionsAt(target)) throw std::invalid_argument("inconsistent nemochonk component frontiers");
  state.GuardAll();
  engine_->BeginRestore(*state.session);
  state.expected = std::move(ordered);
  state.coverage.assign(descriptors_.size(), {});
  state.metadata.fill(std::byte{});
  state.restoring = true;
}

cache::Completion ContinuationAdapter::Transfer(State& state, bool load, cache::Stream& stream,
                                                const std::function<void(gufo::hip::TransferStream&)>& submit) {
  auto& hip_stream = dynamic_cast<gufo::hip::TransferStream&>(stream);
  auto job = std::make_shared<State::Job>();
  job->owner = &state;
  job->load = load;
  auto signal = std::make_unique<State::Signal>(job);
  {
    const std::lock_guard lock(state.jobs_mutex);
    std::erase_if(state.jobs, [](const auto& previous) { return previous->Settled(); });
    state.jobs.push_back(job);
  }
  ++state.pending;
  try {
    submit(hip_stream);
    job->completion.emplace(hip_stream.Complete());
  } catch (...) {
    (void)hip_stream.Synchronize();
    job->result = TransferResult::kFailed;
    --state.pending;
    if (load) state.failed = true;
    throw;
  }
  return cache::Completion(std::move(signal));
}

cache::Completion ContinuationAdapter::CapturePrivate(const cache::Slot& slot, cache::ComponentId id,
                                                      std::span<std::byte> bytes, cache::Stream& stream) {
  if (bytes.size() != Get(id).descriptor.state_bytes) throw std::invalid_argument("incorrect nemochonk private size");
  return CapturePrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion ContinuationAdapter::CapturePrivatePiece(const cache::Slot& slot, cache::ComponentId id,
                                                           std::size_t offset, std::span<std::byte> bytes,
                                                           cache::Stream& stream) {
  auto& state = As(const_cast<cache::Slot&>(slot));
  if (!state.IsValid()) throw std::logic_error("cannot capture an invalid nemochonk frontier");
  const auto& c = Get(id);
  const auto total = c.descriptor.state_bytes;
  if (c.descriptor.kind != cache::ComponentKind::kPrivateState || offset > total || bytes.size() > total - offset)
    throw std::invalid_argument("invalid nemochonk private piece");
  if (c.part == Part::kMetadata) {
    std::array<std::byte, kMetadataBytes> host{};
    const Metadata m{.position = static_cast<std::uint32_t>(state.session->pos)};
    std::memcpy(host.data(), &m, sizeof(m));
    return Transfer(state, false, stream, [&](gufo::hip::TransferStream&) {
      std::memcpy(bytes.data(), host.data() + offset, bytes.size());
    });
  }
  auto* source = static_cast<std::byte*>(Data(state, c)) + offset;
  return Transfer(state, false, stream, [&](gufo::hip::TransferStream& transfer) {
    if (!bytes.empty()) Check(gufo::hip::CopySnapshotToHost(bytes.data(), source, bytes.size(), transfer.Native()));
  });
}

cache::Completion ContinuationAdapter::LoadPrivate(cache::Slot& slot, cache::ComponentId id,
                                                   std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) throw std::logic_error("nemochonk load requires an unfailed restore");
  try {
    if (bytes.size() != Get(id).descriptor.state_bytes)
      throw std::invalid_argument("incorrect nemochonk private size");
    return LoadPrivatePiece(slot, id, 0, bytes, stream);
  } catch (...) {
    state.failed = true;
    throw;
  }
}

cache::Completion ContinuationAdapter::LoadPrivatePiece(cache::Slot& slot, cache::ComponentId id,
                                                        std::size_t offset, std::span<const std::byte> bytes,
                                                        cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) throw std::logic_error("nemochonk load requires an unfailed restore");
  try {
    const auto& c = Get(id);
    const auto total = c.descriptor.state_bytes;
    if (c.descriptor.kind != cache::ComponentKind::kPrivateState || offset > total || bytes.size() > total - offset)
      throw std::invalid_argument("invalid nemochonk private piece");
    {
      const std::lock_guard lock(state.jobs_mutex);
      state.coverage[id.value - 1].emplace_back(offset, offset + bytes.size());
    }
    auto* destination = static_cast<std::byte*>(Data(state, c)) + offset;
    const bool host = c.part == Part::kMetadata;
    return Transfer(state, true, stream, [&](gufo::hip::TransferStream& transfer) {
      if (bytes.empty()) return;
      if (host)
        std::memcpy(destination, bytes.data(), bytes.size());
      else
        Check(gufo::hip::CopySnapshotToDevice(destination, bytes.data(), bytes.size(), transfer.Native()));
    });
  } catch (...) {
    state.failed = true;
    throw;
  }
}

cache::Completion ContinuationAdapter::CopyRowsOut(const cache::Slot& slot, cache::ComponentId id, Rows first,
                                                   Rows end, std::span<std::byte> bytes, cache::Stream& stream) {
  auto& state = As(const_cast<cache::Slot&>(slot));
  const auto& c = Get(id);
  if (!state.IsValid()) throw std::logic_error("cannot read an invalid nemochonk slot");
  const auto row = c.descriptor.row_bytes;
  if (!row || first > end || end > static_cast<Rows>(state.session->pos) || bytes.size() != (end - first) * row)
    throw std::invalid_argument("invalid nemochonk row capture");
  auto* source = bytes.empty() ? nullptr : static_cast<std::byte*>(Data(state, c)) + first * row;
  return Transfer(state, false, stream, [&](gufo::hip::TransferStream& transfer) {
    if (!bytes.empty()) Check(gufo::hip::CopySnapshotToHost(bytes.data(), source, bytes.size(), transfer.Native()));
  });
}

cache::Completion ContinuationAdapter::CopyRowsIn(cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
                                                  std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) throw std::logic_error("nemochonk load requires an unfailed restore");
  try {
    const auto& c = Get(id);
    const auto row = c.descriptor.row_bytes;
    if (!row || first > end || end > state.expected[id.value - 1].valid_rows || bytes.size() != (end - first) * row)
      throw std::invalid_argument("invalid nemochonk row restore");
    auto* destination = bytes.empty() ? nullptr : static_cast<std::byte*>(Data(state, c)) + first * row;
    {
      const std::lock_guard lock(state.jobs_mutex);
      state.coverage[id.value - 1].emplace_back(first * row, end * row);
    }
    return Transfer(state, true, stream, [&](gufo::hip::TransferStream& transfer) {
      if (!bytes.empty())
        Check(gufo::hip::CopySnapshotToDevice(destination, bytes.data(), bytes.size(), transfer.Native()));
    });
  } catch (...) {
    state.failed = true;
    throw;
  }
}

bool ContinuationAdapter::Validate(cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (!state.restoring) throw std::logic_error("nemochonk validation requires an active restore");
  const auto refuse = [&] {
    state.failed = true;
    return false;
  };
  if (state.failed || state.pending || positions.size() != state.expected.size()) return refuse();
  for (std::size_t i = 0; i < state.expected.size(); ++i) {
    const auto& expected = state.expected[i];
    if (std::ranges::count(positions, expected) != 1) return refuse();
    const auto& d = descriptors_[i];
    const auto total = d.row_bytes ? expected.valid_rows * d.row_bytes : d.state_bytes;
    if (!Covered(state.coverage[i], total)) return refuse();
  }
  Metadata m{};
  std::memcpy(&m, state.metadata.data(), sizeof(m));
  if (m.version != 1 || m.position != state.expected.front().valid_rows) return refuse();
  engine_->FinishRestore(*state.session, m.position);
  state.restoring = false;
  state.coverage.clear();
  state.expected.clear();
  return true;
}

bool ContinuationAdapter::Invalidate(cache::Slot& slot) noexcept {
  try {
    auto& state = As(slot);
    if (state.pending) return false;
    state.Release();
    struct ResetScope {
      bool& active;
      ~ResetScope() { active = false; }
    } reset_scope{state.invalidating};
    state.invalidating = true;
    engine_->Reset(*state.session);
    state.failed = false;
    state.restoring = false;
    state.expected.clear();
    state.coverage.clear();
    state.guard.AfterReset();
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace nemochonk
