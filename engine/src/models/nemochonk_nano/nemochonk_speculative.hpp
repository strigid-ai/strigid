// NemoChonk bindings of the core speculative verifier: the engine as an
// ISpeculativeTargetExecutor (Verify/Accept, VerifyBatch across sessions) and
// its MTP head as an IDraftBackend.

#ifndef GUFO_MODELS_NEMOCHONK_NANO_NEMOCHONK_SPECULATIVE_HPP_
#define GUFO_MODELS_NEMOCHONK_NANO_NEMOCHONK_SPECULATIVE_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/draft_backend.hpp>
#include <gufo/ext/speculative_verifier.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/strigid_speculative_lookup.hpp"

namespace nemochonk::text {
class Tokenizer;
}

namespace gufo::models::nemochonk {

class NemoChonkSlot;
class NemoChonkTargetExecutor;

/// What every session's executor of one engine shares: the verification
/// logits and the executors whose verification is not yet accepted. Callers
/// hold the engine lock across every call.
class NemoChonkVerifyShared {
public:
  NemoChonkVerifyShared(Engine& engine,
                        const ::nemochonk::text::Tokenizer& tok);
  ~NemoChonkVerifyShared();
  NemoChonkVerifyShared(const NemoChonkVerifyShared&) = delete;
  NemoChonkVerifyShared& operator=(const NemoChonkVerifyShared&) = delete;

  /// Accepts every pending verification (each keeps the rows its verifier
  /// committed, or all of them) and waits for the device.
  void SettleAll();
  /// Drops pending verifications after a failure (their sessions are then
  /// invalid).
  void Abandon() noexcept;

  [[nodiscard]] Engine& engine() const { return *engine_; }
  [[nodiscard]] const ::nemochonk::text::Tokenizer& tokenizer() const {
    return *tok_;
  }
  /// [Engine::kMaxBatchRows][vocab]: the rows of the last verification pass.
  [[nodiscard]] float* verify_logits() const { return verify_logits_; }
  static constexpr std::size_t kMaxFastSurvivors = 16384;
  static constexpr int kMaxDeviceTopK = 64;

  /// Copies `rows` (at most Engine::kMaxBatchRows) device rows of the
  /// verification logits' layout into pinned host memory and waits; valid
  /// until the next call.
  [[nodiscard]] const float* CopyRowsToHost(const float* device_rows,
                                            std::size_t rows);

  /// Copies the compact `ScreenHead` survivor list (`<= kMaxFastSurvivors`
  /// `(row, token_id, exact_logit)` triples across `rows` rows) and per-row
  /// exact lower-bound thresholds (`lmax`) into pinned host memory and
  /// buckets/sorts per row in ascending `TokenId` order.
  /// Returns true when all `rows` have finite, complete survivor sets.
  bool CaptureScreenedSurvivors(std::size_t rows, std::size_t vocab,
                                float margin = 0.0F);
  /// Extracts the exact top-`k` (`1 <= k <= kMaxDeviceTopK`) finite logits per
  /// row from unscreened `verify_logits_` on device via `hipk::TopRows` and
  /// copies only `rows * k * 8` bytes to pinned host memory (`640 bytes` for
  /// `rows=4, k=20` vs `4.19 MB` full-vocab D2H copy). Throws `NonfiniteLogits`
  /// if any row contains a non-finite logit.
  bool CaptureExactTopK(std::size_t rows, std::size_t vocab, int k);
  void ClearScreenedSurvivors() noexcept;
  [[nodiscard]] bool HasCompactRow(std::size_t global_row) const noexcept {
    return global_row < row_compact_valid_.size() &&
           row_compact_valid_[global_row];
  }
  [[nodiscard]] int CompactRowExactTopK(std::size_t global_row) const noexcept {
    return global_row < row_exact_topk_.size() ? row_exact_topk_[global_row]
                                               : 0;
  }
  [[nodiscard]] std::span<const sampling::TokenId> CompactRowIds(
      std::size_t global_row) const noexcept {
    return row_ids_[global_row];
  }
  [[nodiscard]] std::span<const float> CompactRowVals(
      std::size_t global_row) const noexcept {
    return row_vals_[global_row];
  }
  [[nodiscard]] sampling::TokenId CompactRowArgmax(
      std::size_t global_row) const noexcept {
    return row_argmax_[global_row];
  }
  [[nodiscard]] float CompactRowUpperCut(
      std::size_t global_row) const noexcept {
    return row_upper_cut_[global_row];
  }
  void EnsureRowUnscreened(std::size_t global_row);

private:
  friend class NemoChonkTargetExecutor;
  Engine* engine_;
  const ::nemochonk::text::Tokenizer* tok_;
  float* verify_logits_{nullptr};
  float* host_rows_{nullptr};  // pinned [Engine::kMaxBatchRows][kVocabRow]
  std::uint32_t* survivor_hdr_{nullptr};  // pinned [kMaxScreenRows lmax + count]
  std::int32_t* survivor_codes_{nullptr};
  float* survivor_vals_{nullptr};
  std::int32_t* topk_ids_dev_{nullptr};   // device [kMaxBatchRows * kMaxDeviceTopK]
  float* topk_vals_dev_{nullptr};         // device [kMaxBatchRows * kMaxDeviceTopK]
  std::array<std::vector<sampling::TokenId>, Engine::kMaxBatchRows> row_ids_{};
  std::array<std::vector<float>, Engine::kMaxBatchRows> row_vals_{};
  std::array<sampling::TokenId, Engine::kMaxBatchRows> row_argmax_{};
  std::array<float, Engine::kMaxBatchRows> row_upper_cut_{};
  std::array<int, Engine::kMaxBatchRows> row_exact_topk_{};
  std::array<bool, Engine::kMaxBatchRows> row_compact_valid_{};
  std::array<bool, Engine::kMaxBatchRows> row_unscreened_{};
  std::vector<NemoChonkTargetExecutor*> pending_;
};

/// One session's target. Verification is accepted lazily: the core verifier
/// reads the rows' logits after FinishVerification and only then names the
/// rows it keeps (RestoreState + CommitVerificationChunk), so the engine's
/// Accept runs when that is known (Settle, SettleAll, or this executor's
/// next pass).
class NemoChonkTargetExecutor final
    : public speculative::ISpeculativeTargetExecutor {
public:
  NemoChonkTargetExecutor(
      NemoChonkVerifyShared& shared, NemoChonkSlot& slot,
      std::shared_ptr<strigid::StrigidSessionLookup> lookup =
          std::make_shared<strigid::StrigidSessionLookup>());
  ~NemoChonkTargetExecutor() override;

  void Reset() noexcept override {
    if (lookup_)
      lookup_->Clear();
  }
  /// The screen margin of the next verifications' captured (sampled) rows:
  /// every row that can come within it of its row's maximum keeps its
  /// logit (NemoChonkSampledScreen); none: captured rows are whole.
  void SetSampledScreen(std::optional<float> margin) noexcept {
    sampled_screen_ = margin;
  }
  void SetSampledTopK(std::optional<int> top_k) noexcept {
    sampled_top_k_ = top_k;
  }
  [[nodiscard]] sampling::TokenId ForwardPromptBatch(
      std::span<const sampling::TokenId> prompt_tokens) override;
  [[nodiscard]] sampling::TokenId ForwardToken(sampling::TokenId token_id,
                                               std::uint32_t pos,
                                               bool compute_logits) override;
  void SaveState(std::uint32_t valid_context) override;
  void RestoreState() override;
  [[nodiscard]] bool SupportsDeviceResidentSampling() const noexcept override {
    return sampled_screen_.has_value() || sampled_top_k_.has_value();
  }
  [[nodiscard]] sampling::TokenId SampleVerificationLogits(
      std::size_t row, sampling::SamplerState& sampler) override;
  [[nodiscard]] speculative::SampledVerificationResult VerifySampledToken(
      std::size_t row, sampling::TokenId draft_token,
      std::span<const sampling::TokenId> draft_candidate_ids,
      std::span<const float> draft_candidate_probabilities,
      double draft_token_probability,
      sampling::SamplerState& sampler) override;
  [[nodiscard]] std::span<const float> CopyLastLogits() override;
  [[nodiscard]] std::span<const float> CopyVerificationLogits(
      std::size_t row) override;
  [[nodiscard]] std::size_t VocabularySize() const noexcept override;
  [[nodiscard]] speculative::VerificationChunkResult ForwardVerificationChunk(
      std::span<const sampling::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_hidden,
      bool capture_logits) override;
  [[nodiscard]] speculative::TargetVerificationBatch ForwardVerificationBatch(
      std::span<const speculative::TargetVerificationItem> items) override;
  void CommitVerificationChunk(
      std::span<const sampling::TokenId> committed_tokens,
      std::uint32_t start_pos) override;
  [[nodiscard]] sampling::TokenId GetEosTokenId() const noexcept override;
  [[nodiscard]] bool IsStopToken(
      sampling::TokenId token) const noexcept override;
  [[nodiscard]] std::string_view DecodeToken(
      sampling::TokenId token_id) const noexcept override;

  /// Accepts this session's pending verification (no device wait).
  void Settle();

  /// Dynamic 4-row greedy speculative tree verification ([a, d0, d1, d2],
  /// [a, d0, d1, d0_alt], or [a, d0, d1, d1_alt]). Supports `reasoning_budget`
  /// via tentative `sampler` tracking. Returns std::nullopt when context lookup
  /// hits (so the caller uses the wider lookup=7 chain) or when tree
  /// verification does not apply.
  [[nodiscard]] std::optional<speculative::SpeculativeVerifier::StepResult>
  TryVerifyGreedyTree(sampling::TokenId current_token, std::uint32_t budget,
                      const sampling::SamplerState* sampler = nullptr);

private:
  friend class NemoChonkVerifyShared;
  struct Pending {
    std::size_t pos0{0};
    int rows{0};
    int row0{0};           // first row in the shared verification logits
    int keep{0};           // rows to keep (0: all)
    bool screened{false};  // screened logits
  };
  [[nodiscard]] Session& session() const;
  /// Starts a verification pass of `rows` rows from the session's position.
  void BeginPass(std::uint32_t start_pos, std::size_t rows);
  /// Argmax of `rows` device logits rows (the tokenizer's ids), each checked
  /// finite.
  [[nodiscard]] std::vector<sampling::TokenId> Predictions(const float* logits,
                                                           int rows);
  [[nodiscard]] std::span<const float> HostRow(const float* device_row);
  [[nodiscard]] sampling::SamplingDistribution BuildRowDistribution(
      std::size_t local_row, const sampling::SamplerState& sampler);

  NemoChonkVerifyShared* shared_;
  NemoChonkSlot* slot_;
  std::optional<Pending> pending_;
  std::optional<float> sampled_screen_;
  std::optional<int> sampled_top_k_;
  int last_row0_{0};  // the last pass's first row (CopyVerificationLogits)
  std::vector<float> host_;
  std::shared_ptr<strigid::StrigidSessionLookup> lookup_;
};

/// Up to Engine::kDraftDepth MTP drafts, a further one only after one the
/// head gives at least Engine::kDraftGate probability. Sampled requests
/// sample each draft from the head's tempered distribution over the
/// kSampledCandidates most likely tokens of its shortlist, the exact sparse
/// rows lossless rejection sampling needs.
class NemoChonkMtpDraftBackend final : public speculative::IDraftBackend {
public:
  static constexpr std::size_t kSampledCandidates = 32;
  NemoChonkMtpDraftBackend(
      NemoChonkVerifyShared& shared, NemoChonkSlot& slot,
      std::shared_ptr<strigid::StrigidSessionLookup> lookup =
          std::make_shared<strigid::StrigidSessionLookup>());

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "nemochonk-mtp";
  }
  /// `prompt_tokens` ends with the request's current token: the one the
  /// verification runs first, at `current_pos`.
  [[nodiscard]] speculative::DraftProposal Propose(
      std::span<const sampling::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) override;
  [[nodiscard]] speculative::DraftProposal ProposeSampled(
      std::span<const sampling::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
      std::uint64_t* rng_state) override;
  [[nodiscard]] bool SupportsSampledProposals() const noexcept override {
    return true;
  }
  void Reset() noexcept {
    if (lookup_)
      lookup_->Clear();
  }
  [[nodiscard]] speculative::DraftProposal ProposeForRequest(
      const speculative::DraftProposalRequest& request) override;
  [[nodiscard]] std::vector<speculative::DraftProposal> ProposeBatch(
      std::span<const speculative::DraftProposalRequest> requests) override;
  void SetCpuLookupOnly(bool cpu_only) noexcept { cpu_lookup_only_ = cpu_only; }
  [[nodiscard]] bool cpu_lookup_only() const noexcept {
    return cpu_lookup_only_;
  }

private:
  [[nodiscard]] speculative::DraftProposal Run(
      std::span<const sampling::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
      std::uint64_t* rng_state,
      const sampling::SamplerState* sampler = nullptr);

  NemoChonkVerifyShared* shared_;
  NemoChonkSlot* slot_;
  std::shared_ptr<strigid::StrigidSessionLookup> lookup_;
  bool cpu_lookup_only_{false};
};

/// The verifier options of the MTP policy: a fixed depth of `max_drafts`
/// (clamped to 1..Engine::kLookupDepth; MTP chains stop at
/// Engine::kDraftDepth), gated in Propose.
[[nodiscard]] speculative::SpeculativeOptions NemoChonkSpeculativeOptions(
    std::uint32_t max_drafts, std::uint32_t min_drafts);

}  // namespace gufo::models::nemochonk

#endif  // GUFO_MODELS_NEMOCHONK_NANO_NEMOCHONK_SPECULATIVE_HPP_
