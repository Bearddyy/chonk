// The component cache adapter: which session state a continuation holds and how it moves.
// Adapted from the LFM3 gufo extension's continuation adapter (MIT, gufo contributors).
#ifndef NEMOCHONK_CONTINUATION_HPP_
#define NEMOCHONK_CONTINUATION_HPP_

#include <cstdint>
#include <functional>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <memory>
#include <span>
#include <vector>

#include "engine.hpp"

namespace nemochonk {

namespace cache = gufo::cache;

// State inventory. GDP state and the frontier are private per checkpoint; DSA K/V and indexer rows are final
// once written and are shared as append rows.
enum class Part { kMetadata, kFrontier, kSsm, kConv, kKeyCodes, kKeyScales, kValueCodes, kValueScales, kIdxCodes,
                  kIdxScales };

struct Component {
  cache::ComponentDescriptor descriptor;
  Part part;
  int slot = 0;  // GDP or DSA slot
};

inline constexpr std::size_t kMetadataBytes = 16;

class ContinuationAdapter final : public cache::Adapter {
 public:
  ContinuationAdapter(std::shared_ptr<Engine> engine, std::uint32_t context, cache::Identity identity);
  ~ContinuationAdapter() override;
  [[nodiscard]] Session& GetSession(cache::Slot&);
  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(std::size_t ram_bytes) const override;
  [[nodiscard]] cache::Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components() const override;
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(cache::MutationGuard&) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(const cache::Slot&) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(const cache::Slot&, cache::Rows first,
                                                     cache::Rows end) const override;
  void BeginRestore(cache::Slot&, std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&, cache::ComponentId, std::span<std::byte>,
                                                 cache::Stream&) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(const cache::Slot&, cache::ComponentId, std::size_t,
                                                      std::span<std::byte>, cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId, std::span<const std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(cache::Slot&, cache::ComponentId, std::size_t,
                                                   std::span<const std::byte>, cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot&, cache::ComponentId, cache::Rows first,
                                              cache::Rows end, std::span<std::byte>, cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId, cache::Rows first, cache::Rows end,
                                             std::span<const std::byte>, cache::Stream&) override;
  [[nodiscard]] bool Validate(cache::Slot&, std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] bool Invalidate(cache::Slot&) noexcept override;

  // Prefill rows per engine call; PlanPrefill splits at these.
  static constexpr cache::Rows kPrefillPass = 4096;  // = the engine pass: bigger passes amortise expert weight reads

 private:
  class State;
  [[nodiscard]] State& As(cache::Slot&) const;
  [[nodiscard]] const State& As(const cache::Slot&) const;
  [[nodiscard]] const Component& Get(cache::ComponentId) const;
  [[nodiscard]] void* Data(State&, const Component&) const;
  [[nodiscard]] std::vector<cache::ComponentPosition> PositionsAt(std::uint32_t position) const;
  [[nodiscard]] cache::Completion Transfer(State&, bool load, cache::Stream&,
                                           const std::function<void(gufo::hip::TransferStream&)>&);
  std::shared_ptr<Engine> engine_;
  std::uint32_t context_;
  std::vector<Component> components_;
  std::vector<cache::ComponentDescriptor> descriptors_;
  cache::Identity identity_;
};

}  // namespace nemochonk
#endif
