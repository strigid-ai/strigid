#include "src/models/nemochonk_nano/nemochonk_speculative.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <gufo/ext/experimental/device_error.hpp>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/models/nemochonk_nano/nemochonk_cache_adapter.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"

namespace gufo::models::nemochonk {
namespace {

void Hip(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw hip::DeviceError(std::string("nemochonk speculative: ") + what +
                               ": " + hipGetErrorString(e),
                           hip::IsDeviceLoss(e));
}

constexpr std::size_t kVocabRow = Config::kVocab;

}  // namespace

// ---- shared ----

NemoChonkVerifyShared::NemoChonkVerifyShared(
    Engine& engine, const ::nemochonk::text::Tokenizer& tok)
    : engine_(&engine), tok_(&tok) {
  Hip(hipMalloc(&verify_logits_,
                std::size_t{Engine::kMaxBatchRows} * kVocabRow * sizeof(float)),
      "verification logits");
  Hip(hipHostMalloc(
          reinterpret_cast<void**>(&host_rows_),
          std::size_t{Engine::kMaxBatchRows} * kVocabRow * sizeof(float),
          hipHostMallocDefault),
      "verification logits");
  Hip(hipHostMalloc(reinterpret_cast<void**>(&survivor_hdr_),
                    (hipk::kMaxScreenRows + 1) * sizeof(std::uint32_t),
                    hipHostMallocDefault),
      "screen survivor header");
  Hip(hipHostMalloc(reinterpret_cast<void**>(&survivor_codes_),
                    kMaxFastSurvivors * sizeof(std::int32_t),
                    hipHostMallocDefault),
      "screen survivor codes");
  Hip(hipHostMalloc(reinterpret_cast<void**>(&survivor_vals_),
                    kMaxFastSurvivors * sizeof(float), hipHostMallocDefault),
      "screen survivor vals");
  const std::size_t topk_elems =
      std::size_t{Engine::kMaxBatchRows} * static_cast<std::size_t>(kMaxDeviceTopK);
  Hip(hipMalloc(&topk_ids_dev_, topk_elems * sizeof(std::int32_t)),
      "device topk ids");
  Hip(hipMalloc(&topk_vals_dev_, topk_elems * sizeof(float)),
      "device topk vals");
}

NemoChonkVerifyShared::~NemoChonkVerifyShared() {
  if (verify_logits_ != nullptr)
    (void)hipFree(verify_logits_);
  if (topk_ids_dev_ != nullptr)
    (void)hipFree(topk_ids_dev_);
  if (topk_vals_dev_ != nullptr)
    (void)hipFree(topk_vals_dev_);
  if (host_rows_ != nullptr)
    (void)hipHostFree(host_rows_);
  if (survivor_hdr_ != nullptr)
    (void)hipHostFree(survivor_hdr_);
  if (survivor_codes_ != nullptr)
    (void)hipHostFree(survivor_codes_);
  if (survivor_vals_ != nullptr)
    (void)hipHostFree(survivor_vals_);
}

void NemoChonkVerifyShared::ClearScreenedSurvivors() noexcept {
  row_compact_valid_.fill(false);
  row_unscreened_.fill(false);
  row_upper_cut_.fill(INFINITY);
  row_exact_topk_.fill(0);
}

void NemoChonkVerifyShared::EnsureRowUnscreened(std::size_t global_row) {
  if (global_row >= row_unscreened_.size() || row_unscreened_[global_row])
    return;
  engine_->UnscreenVerifyRow(static_cast<int>(global_row), verify_logits_);
  row_unscreened_[global_row] = true;
}

bool NemoChonkVerifyShared::CaptureScreenedSurvivors(std::size_t rows,
                                                     std::size_t vocab,
                                                     float margin) {
  ClearScreenedSurvivors();
  if (rows == 0 || rows > static_cast<std::size_t>(Engine::kMaxBatchRows))
    return false;
  const int* count_dev = nullptr;
  const std::int32_t* codes_dev = nullptr;
  const float* vals_dev = nullptr;
  const std::uint32_t* lmax_dev = nullptr;
  engine_->ScreenSurvivorsDevice(&count_dev, &codes_dev, &vals_dev, &lmax_dev);
  if (count_dev == nullptr || codes_dev == nullptr || vals_dev == nullptr ||
      lmax_dev == nullptr)
    return false;
  // Stage `lmax[0..kMaxScreenRows)` + `count` (68 contiguous bytes) and the
  // first `kFirstCopy` survivors together so `top_k`/`top_p`/`min_p` steps
  // (`m <= 2048`) complete in a single stream synchronization.
  constexpr int kFirstCopy = 2048;
  static_assert(static_cast<std::size_t>(kFirstCopy) <= kMaxFastSurvivors);
  survivor_hdr_[hipk::kMaxScreenRows] = ~std::uint32_t{0};
  Hip(hipMemcpyAsync(survivor_hdr_, lmax_dev,
                     hipk::kMaxScreenRows * sizeof(std::uint32_t),
                     hipMemcpyDeviceToHost, engine_->stream()),
      "screen survivor lmax");
  Hip(hipMemcpyAsync(survivor_hdr_ + hipk::kMaxScreenRows, count_dev,
                     sizeof(int), hipMemcpyDeviceToHost, engine_->stream()),
      "screen survivor count");
  Hip(hipMemcpyAsync(survivor_codes_, codes_dev,
                     static_cast<std::size_t>(kFirstCopy) *
                         sizeof(std::int32_t),
                     hipMemcpyDeviceToHost, engine_->stream()),
      "screen survivor codes head");
  Hip(hipMemcpyAsync(survivor_vals_, vals_dev,
                     static_cast<std::size_t>(kFirstCopy) * sizeof(float),
                     hipMemcpyDeviceToHost, engine_->stream()),
      "screen survivor vals head");
  Hip(hipStreamSynchronize(engine_->stream()), "screen survivors");
  int m = 0;
  std::memcpy(&m, survivor_hdr_ + hipk::kMaxScreenRows, sizeof(m));
  if (m <= 0 || static_cast<std::size_t>(m) > kMaxFastSurvivors)
    return false;
  if (m > kFirstCopy) {
    const auto tail = static_cast<std::size_t>(m - kFirstCopy);
    Hip(hipMemcpyAsync(survivor_codes_ + kFirstCopy, codes_dev + kFirstCopy,
                       tail * sizeof(std::int32_t), hipMemcpyDeviceToHost,
                       engine_->stream()),
        "screen survivor codes tail");
    Hip(hipMemcpyAsync(survivor_vals_ + kFirstCopy, vals_dev + kFirstCopy,
                       tail * sizeof(float), hipMemcpyDeviceToHost,
                       engine_->stream()),
        "screen survivor vals tail");
    Hip(hipStreamSynchronize(engine_->stream()), "screen survivors tail");
  }

  std::array<std::vector<std::pair<sampling::TokenId, float>>,
             Engine::kMaxBatchRows>
      pairs;
  for (std::size_t r = 0; r < rows; ++r) {
    pairs[r].reserve(128);
    const float lmax = hipk::ScreenUnkey(survivor_hdr_[r]);
    if (!std::isfinite(lmax))
      return false;
    row_upper_cut_[r] = lmax + margin;
  }
  for (int j = 0; j < m; ++j) {
    const int code = survivor_codes_[j];
    const float val = survivor_vals_[j];
    if (code < 0 || !std::isfinite(val))
      return false;
    const auto r = static_cast<std::size_t>(code) / kVocabRow;
    const auto tok = static_cast<std::size_t>(code) % kVocabRow;
    if (r >= rows)
      return false;
    if (tok < vocab)
      pairs[r].emplace_back(static_cast<sampling::TokenId>(tok), val);
  }
  for (std::size_t r = 0; r < rows; ++r) {
    if (pairs[r].empty())
      return false;
    std::sort(pairs[r].begin(), pairs[r].end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    row_ids_[r].resize(pairs[r].size());
    row_vals_[r].resize(pairs[r].size());
    float best_v = -INFINITY;
    sampling::TokenId best_id = pairs[r].front().first;
    for (std::size_t k = 0; k < pairs[r].size(); ++k) {
      row_ids_[r][k] = pairs[r][k].first;
      row_vals_[r][k] = pairs[r][k].second;
      if (k == 0 || pairs[r][k].second > best_v) {
        best_v = pairs[r][k].second;
        best_id = pairs[r][k].first;
      }
    }
    row_argmax_[r] = best_id;
  }
  for (std::size_t r = 0; r < rows; ++r)
    row_compact_valid_[r] = true;
  return true;
}

bool NemoChonkVerifyShared::CaptureExactTopK(std::size_t rows,
                                             std::size_t vocab, int k) {
  ClearScreenedSurvivors();
  if (rows == 0 || rows > static_cast<std::size_t>(Engine::kMaxBatchRows) ||
      vocab == 0 || k <= 0 || k > kMaxDeviceTopK)
    return false;
  const int kk = static_cast<int>(std::min<std::size_t>(
      static_cast<std::size_t>(k), vocab));
  const std::size_t total = rows * static_cast<std::size_t>(kk);
  static_assert(std::size_t{Engine::kMaxBatchRows} *
                    static_cast<std::size_t>(kMaxDeviceTopK) <=
                kMaxFastSurvivors);
  hipk::TopRows(engine_->stream(), verify_logits_, static_cast<int>(kVocabRow),
                static_cast<int>(vocab), static_cast<int>(rows), kk,
                topk_ids_dev_, topk_vals_dev_);
  Hip(hipMemcpyAsync(survivor_codes_, topk_ids_dev_,
                     total * sizeof(std::int32_t), hipMemcpyDeviceToHost,
                     engine_->stream()),
      "topk survivor ids");
  Hip(hipMemcpyAsync(survivor_vals_, topk_vals_dev_, total * sizeof(float),
                     hipMemcpyDeviceToHost, engine_->stream()),
      "topk survivor vals");
  Hip(hipStreamSynchronize(engine_->stream()), "topk survivors");

  std::pair<sampling::TokenId, float> buf[kMaxDeviceTopK];
  for (std::size_t r = 0; r < rows; ++r) {
    const std::int32_t* rids =
        survivor_codes_ + r * static_cast<std::size_t>(kk);
    const float* rvals = survivor_vals_ + r * static_cast<std::size_t>(kk);
    if (!std::isfinite(rvals[0]))
      throw sampling::NonfiniteLogits("NemoChonk logits are not finite");
    if (rids[0] < 0 || static_cast<std::size_t>(rids[0]) >= vocab)
      return false;
    row_argmax_[r] = static_cast<sampling::TokenId>(rids[0]);
    std::size_t cnt = 0;
    for (int j = 0; j < kk; ++j) {
      if (rids[j] >= 0 && static_cast<std::size_t>(rids[j]) < vocab &&
          std::isfinite(rvals[j])) {
        buf[cnt++] = {static_cast<sampling::TokenId>(rids[j]), rvals[j]};
      }
    }
    if (cnt == 0)
      return false;
    std::sort(buf, buf + cnt,
              [](const auto& a, const auto& b) { return a.first < b.first; });
    row_ids_[r].resize(cnt);
    row_vals_[r].resize(cnt);
    for (std::size_t j = 0; j < cnt; ++j) {
      row_ids_[r][j] = buf[j].first;
      row_vals_[r][j] = buf[j].second;
    }
    row_exact_topk_[r] = kk;
    row_compact_valid_[r] = true;
  }
  return true;
}

const float* NemoChonkVerifyShared::CopyRowsToHost(const float* device_rows,
                                                   std::size_t rows) {
  if (rows > static_cast<std::size_t>(Engine::kMaxBatchRows))
    throw std::logic_error("NemoChonk host rows out of range");
  Hip(hipMemcpyAsync(host_rows_, device_rows, rows * kVocabRow * sizeof(float),
                     hipMemcpyDeviceToHost, engine_->stream()),
      "logits copy");
  Hip(hipStreamSynchronize(engine_->stream()), "logits copy");
  return host_rows_;
}

void NemoChonkVerifyShared::SettleAll() {
  // Settle removes the executor from pending_.
  while (!pending_.empty())
    pending_.back()->Settle();
  Hip(hipStreamSynchronize(engine_->stream()), "accept");
}

void NemoChonkVerifyShared::Abandon() noexcept {
  engine_->AbandonVerify();
  for (auto* executor : pending_)
    executor->pending_.reset();
  pending_.clear();
}

// ---- target ----

NemoChonkTargetExecutor::NemoChonkTargetExecutor(
    NemoChonkVerifyShared& shared, NemoChonkSlot& slot,
    std::shared_ptr<strigid::StrigidSessionLookup> lookup)
    : shared_(&shared), slot_(&slot), lookup_(std::move(lookup)) {}

NemoChonkTargetExecutor::~NemoChonkTargetExecutor() {
  if (pending_)
    shared_->Abandon();
}

Session& NemoChonkTargetExecutor::session() const {
  return slot_->session();
}

sampling::TokenId NemoChonkTargetExecutor::ForwardPromptBatch(
    std::span<const sampling::TokenId>) {
  throw std::logic_error("NemoChonk prompts run through the runner's prefill");
}

void NemoChonkTargetExecutor::BeginPass(std::uint32_t start_pos,
                                        std::size_t rows) {
  // A pass reuses the verification snapshots and rows: every verification
  // still pending keeps what its verifier committed first.
  shared_->SettleAll();
  Session& s = session();
  if (start_pos != s.position())
    throw std::logic_error("NemoChonk verification position mismatch");
  if (s.position() + rows > shared_->engine().max_context())
    throw std::runtime_error("NemoChonk context is full");
  slot_->BeforeWrite(s.position(), s.position() + rows);
  slot_->has_logits = false;
}

std::span<const float> NemoChonkTargetExecutor::HostRow(
    const float* device_row) {
  host_.resize(VocabularySize());
  auto& e = shared_->engine();
  Hip(hipMemcpyAsync(host_.data(), device_row, host_.size() * sizeof(float),
                     hipMemcpyDeviceToHost, e.stream()),
      "logits copy");
  Hip(hipStreamSynchronize(e.stream()), "logits copy");
  return host_;
}

std::vector<sampling::TokenId> NemoChonkTargetExecutor::Predictions(
    const float* logits, int rows) {
  auto& e = shared_->engine();
  std::int32_t ids[Engine::kMaxBatchRows];
  float values[Engine::kMaxBatchRows];
  e.ArgmaxHost(logits, rows, ids, values);
  std::vector<sampling::TokenId> out(static_cast<std::size_t>(rows));
  const std::size_t vocab = VocabularySize();
  for (int r = 0; r < rows; ++r) {
    if (!std::isfinite(values[r]))
      throw sampling::NonfiniteLogits("NemoChonk logits are not finite");
    if (ids[r] >= 0 && static_cast<std::size_t>(ids[r]) < vocab) {
      out[static_cast<std::size_t>(r)] = static_cast<sampling::TokenId>(ids[r]);
      continue;
    }
    // The winner is a padding row: the argmax among the tokenizer's ids.
    const auto row = HostRow(logits + static_cast<std::size_t>(r) * kVocabRow);
    out[static_cast<std::size_t>(r)] = static_cast<sampling::TokenId>(
        std::max_element(row.begin(), row.end()) - row.begin());
  }
  return out;
}

sampling::TokenId NemoChonkTargetExecutor::ForwardToken(
    sampling::TokenId token_id, std::uint32_t pos, bool compute_logits) {
  BeginPass(pos, 1);
  Session& s = session();
  auto& e = shared_->engine();
  const auto id = static_cast<std::int32_t>(token_id);
  e.Decode(s, std::span<const std::int32_t>(&id, 1), nullptr);
  slot_->has_logits = true;
  if (!compute_logits) {
    Hip(hipStreamSynchronize(e.stream()), "decode");
    return 0;
  }
  return Predictions(s.logits(), 1).front();
}

void NemoChonkTargetExecutor::SaveState(std::uint32_t) {
  // Verification records every row's recurrent state itself (Engine::Verify).
}

void NemoChonkTargetExecutor::RestoreState() {
  if (!pending_)
    throw std::logic_error("NemoChonk restore without a verification");
}

std::span<const float> NemoChonkTargetExecutor::CopyLastLogits() {
  Settle();
  shared_->engine().FullLogits(session());
  return HostRow(session().logits());
}

std::span<const float> NemoChonkTargetExecutor::CopyVerificationLogits(
    std::size_t row) {
  return HostRow(shared_->verify_logits() +
                 (static_cast<std::size_t>(last_row0_) + row) * kVocabRow);
}

std::size_t NemoChonkTargetExecutor::VocabularySize() const noexcept {
  return std::min<std::size_t>(shared_->tokenizer().VocabSize(), kVocabRow);
}

sampling::SamplingDistribution NemoChonkTargetExecutor::BuildRowDistribution(
    std::size_t local_row, const sampling::SamplerState& sampler) {
  const std::size_t vocab = VocabularySize();
  if (const auto forced = sampler.ForcedToken()) {
    if (*forced >= vocab)
      throw std::invalid_argument("forced token exceeds vocabulary");
    return sampling::SamplingDistribution(
        std::vector<sampling::Probability>{{*forced, 1.0}});
  }
  const std::size_t gr = static_cast<std::size_t>(last_row0_) + local_row;
  const auto& c = sampler.config();
  if (shared_->HasCompactRow(gr) && !sampler.NeedsConstraintMask() &&
      !c.penalties_enabled()) {
    const auto ids = shared_->CompactRowIds(gr);
    const auto vals = shared_->CompactRowVals(gr);
    const bool exact_topk =
        c.top_k > 0 &&
        shared_->CompactRowExactTopK(gr) >= static_cast<int>(c.top_k);
    if (exact_topk ||
        strigid::ProveCompactSampledRowExact(
            vals, shared_->CompactRowUpperCut(gr), vocab, c.temperature,
            c.top_k, c.top_p, c.min_p, c.min_keep)) {
      const auto compact = sampler.Distribution(vals, ids);
      std::vector<sampling::Probability> mapped;
      mapped.reserve(compact.entries().size());
      for (const auto& entry : compact.entries())
        mapped.push_back({ids[entry.token], entry.value});
      return sampling::SamplingDistribution(std::move(mapped));
    }
  }
  if (pending_ && pending_->screened)
    shared_->EnsureRowUnscreened(gr);
  const auto full = CopyVerificationLogits(local_row).first(vocab);
  return sampler.Distribution(full);
}

sampling::TokenId NemoChonkTargetExecutor::SampleVerificationLogits(
    std::size_t row, sampling::SamplerState& sampler) {
  if (sampler.ForcedToken().has_value()) {
    const std::size_t vocab = VocabularySize();
    const auto forced = *sampler.ForcedToken();
    if (forced >= vocab)
      throw std::invalid_argument("forced token exceeds vocabulary");
    return forced;
  }
  const std::size_t gr = static_cast<std::size_t>(last_row0_) + row;
  if (!shared_->HasCompactRow(gr) || sampler.NeedsConstraintMask() ||
      sampler.config().penalties_enabled()) {
    if (pending_ && pending_->screened)
      shared_->EnsureRowUnscreened(gr);
    const auto full = CopyVerificationLogits(row).first(VocabularySize());
    return sampler.Sample(full);
  }
  const auto dist = BuildRowDistribution(row, sampler);
  return dist.Sample(sampler.mutable_rng_state());
}

speculative::SampledVerificationResult
NemoChonkTargetExecutor::VerifySampledToken(
    std::size_t row, sampling::TokenId draft_token,
    std::span<const sampling::TokenId> draft_candidate_ids,
    std::span<const float> draft_candidate_probabilities,
    double draft_token_probability, sampling::SamplerState& sampler) {
  const auto target_distribution = BuildRowDistribution(row, sampler);
  const double target_probability =
      target_distribution.probability(draft_token);
  if (sampler.Uniform() * draft_token_probability < target_probability) {
    sampler.Accept(draft_token);
    return {.token = draft_token, .accepted = true};
  }
  return {
      .token = target_distribution.SampleResidual(
          draft_candidate_ids, draft_candidate_probabilities,
          sampler.mutable_rng_state()),
      .accepted = false,
  };
}

speculative::VerificationChunkResult
NemoChonkTargetExecutor::ForwardVerificationChunk(
    std::span<const sampling::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_hidden, bool capture_logits) {
  if (capture_hidden)
    throw std::logic_error("NemoChonk MTP needs no verification hidden states");
  const auto rows = candidate_tokens.size();
  if (rows < 1 || rows > static_cast<std::size_t>(Engine::kMaxVerifyRows))
    throw std::logic_error("NemoChonk verification rows out of range");
  BeginPass(start_pos, rows);
  std::vector<std::int32_t> ids(candidate_tokens.begin(),
                                candidate_tokens.end());
  auto& e = shared_->engine();
  // Greedy verification reads only each row's argmax, sampled rows only
  // the tokens their filters can keep: a screened head.
  const std::optional<float> screen =
      sampled_screen_.has_value()
          ? sampled_screen_
          : ((capture_logits || sampled_top_k_.has_value())
                 ? std::nullopt
                 : std::optional<float>(0.0F));
  shared_->ClearScreenedSurvivors();
  e.Verify(session(), ids, shared_->verify_logits(), screen);
  pending_ = Pending{.pos0 = start_pos,
                     .rows = static_cast<int>(rows),
                     .row0 = 0,
                     .keep = 0,
                     .screened = screen.has_value()};
  shared_->pending_.push_back(this);
  last_row0_ = 0;
  speculative::VerificationChunkResult result;
  const std::size_t vocab = VocabularySize();
  if (!capture_logits &&
      ((sampled_screen_.has_value() &&
        shared_->CaptureScreenedSurvivors(rows, vocab, *sampled_screen_)) ||
       (!sampled_screen_.has_value() && sampled_top_k_.has_value() &&
        shared_->CaptureExactTopK(rows, vocab, *sampled_top_k_)))) {
    result.predictions.resize(rows);
    for (std::size_t r = 0; r < rows; ++r)
      result.predictions[r] = shared_->CompactRowArgmax(r);
    return result;
  }
  result.predictions =
      Predictions(shared_->verify_logits(), static_cast<int>(rows));
  if (capture_logits) {
    result.vocab_size = vocab;
    // One copy of every row into pinned memory (one wait), then the
    // tokenizer's ids of each row: the values CopyVerificationLogits returns.
    const float* host = shared_->CopyRowsToHost(
        shared_->verify_logits() +
            static_cast<std::size_t>(last_row0_) * kVocabRow,
        rows);
    result.logits.reserve(rows * result.vocab_size);
    for (std::size_t r = 0; r < rows; ++r) {
      const float* row = host + r * kVocabRow;
      result.logits.insert(result.logits.end(), row, row + result.vocab_size);
    }
  }
  return result;
}

speculative::TargetVerificationBatch
NemoChonkTargetExecutor::ForwardVerificationBatch(
    std::span<const speculative::TargetVerificationItem> items) {
  if (items.size() < 2)
    return ISpeculativeTargetExecutor::ForwardVerificationBatch(items);
  std::vector<NemoChonkTargetExecutor*> executors;
  std::size_t rows = 0;
  for (const auto& item : items) {
    auto* executor = dynamic_cast<NemoChonkTargetExecutor*>(item.executor);
    if (executor == nullptr || executor->shared_ != shared_)
      throw std::logic_error("NemoChonk verification batch mixes engines");
    if (item.capture_hidden)
      throw std::logic_error(
          "NemoChonk MTP needs no verification hidden states");
    if (item.tokens.empty() ||
        item.tokens.size() > static_cast<std::size_t>(Engine::kMaxVerifyRows))
      throw std::logic_error("NemoChonk verification rows out of range");
    executors.push_back(executor);
    rows += item.tokens.size();
  }
  if (items.size() > static_cast<std::size_t>(Engine::kMaxVerifyBatch) ||
      rows > static_cast<std::size_t>(Engine::kMaxBatchRows))
    throw std::logic_error("NemoChonk verification batch too wide");
  shared_->SettleAll();
  std::vector<Session*> sessions;
  std::vector<std::vector<std::int32_t>> ids;
  std::vector<std::span<const std::int32_t>> spans;
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto* x = executors[i];
    Session& s = x->session();
    if (items[i].position != s.position())
      throw std::logic_error("NemoChonk verification position mismatch");
    x->slot_->BeforeWrite(s.position(), s.position() + items[i].tokens.size());
    x->slot_->has_logits = false;
    sessions.push_back(&s);
    ids.emplace_back(items[i].tokens.begin(), items[i].tokens.end());
  }
  for (const auto& v : ids)
    spans.emplace_back(v);
  // One margin for the pass: the widest of its sessions' (every session's
  // rows stay exact for its own).
  std::optional<float> screen = 0.0F;
  bool any_sampled_screen = false;
  int max_sampled_top_k = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].capture_logits) {
      screen = std::nullopt;
    } else if (executors[i]->sampled_screen_.has_value()) {
      any_sampled_screen = true;
      if (screen.has_value())
        screen = std::min(*screen, *executors[i]->sampled_screen_);
    } else if (executors[i]->sampled_top_k_.has_value()) {
      screen = std::nullopt;
      max_sampled_top_k =
          std::max(max_sampled_top_k, *executors[i]->sampled_top_k_);
    }
  }
  shared_->ClearScreenedSurvivors();
  shared_->engine().VerifyBatch(sessions, spans, shared_->verify_logits(),
                                screen);
  // Register all lanes in `shared_->pending_` immediately after `VerifyBatch`
  // populates `engine_.verify_lanes_` so no exception during argmax/logit
  // unpacking can strand uncommitted lanes on the engine.
  const bool pass_screened =
      screen.has_value() &&
      rows <= static_cast<std::size_t>(hipk::kMaxScreenRows);
  {
    int r0 = 0;
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto* x = executors[i];
      const int n = static_cast<int>(items[i].tokens.size());
      x->pending_ = Pending{.pos0 = items[i].position,
                            .rows = n,
                            .row0 = r0,
                            .keep = 0,
                            .screened = pass_screened};
      x->last_row0_ = r0;
      shared_->pending_.push_back(x);
      r0 += n;
    }
  }

  speculative::TargetVerificationBatch result;
  result.physical_width = items.size();
  try {
    // Coalesce batch-wide argmax and pinned host DMA across all sessions.
    auto& e = shared_->engine();
    bool any_capture_logits = false;
    for (const auto& item : items)
      any_capture_logits = any_capture_logits || item.capture_logits;
    const std::size_t shared_vocab = executors.front()->VocabularySize();
    const bool fast_compact =
        !any_capture_logits &&
        ((screen.has_value() && any_sampled_screen &&
          rows <= static_cast<std::size_t>(hipk::kMaxScreenRows) &&
          shared_->CaptureScreenedSurvivors(rows, shared_vocab, *screen)) ||
         (!screen.has_value() && max_sampled_top_k > 0 &&
          shared_->CaptureExactTopK(rows, shared_vocab, max_sampled_top_k)));
    std::int32_t all_ids[Engine::kMaxBatchRows]{};
    float all_values[Engine::kMaxBatchRows]{};
    const float* pinned_host = nullptr;
    if (fast_compact) {
      for (std::size_t r = 0; r < rows; ++r) {
        all_ids[r] = static_cast<std::int32_t>(shared_->CompactRowArgmax(r));
        all_values[r] = 0.0F;
      }
    } else {
      e.ArgmaxHost(shared_->verify_logits(), static_cast<int>(rows), all_ids,
                   all_values);
      if (any_capture_logits)
        pinned_host = shared_->CopyRowsToHost(shared_->verify_logits(), rows);
    }

    int row0 = 0;
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto* x = executors[i];
      const int n = static_cast<int>(items[i].tokens.size());
      auto& chunk = result.chunks.emplace_back();
      try {
        const std::size_t vocab = x->VocabularySize();
        chunk.predictions.resize(static_cast<std::size_t>(n));
        for (int r = 0; r < n; ++r) {
          const std::size_t gr = static_cast<std::size_t>(row0 + r);
          if (!std::isfinite(all_values[gr]))
            throw sampling::NonfiniteLogits("NemoChonk logits are not finite");
          if (all_ids[gr] >= 0 &&
              static_cast<std::size_t>(all_ids[gr]) < vocab) {
            chunk.predictions[static_cast<std::size_t>(r)] =
                static_cast<sampling::TokenId>(all_ids[gr]);
          } else if (pinned_host != nullptr) {
            const float* row = pinned_host + gr * kVocabRow;
            chunk.predictions[static_cast<std::size_t>(r)] =
                static_cast<sampling::TokenId>(
                    std::max_element(row, row + vocab) - row);
          } else {
            const auto row =
                x->HostRow(shared_->verify_logits() + gr * kVocabRow);
            chunk.predictions[static_cast<std::size_t>(r)] =
                static_cast<sampling::TokenId>(
                    std::max_element(row.begin(), row.end()) - row.begin());
          }
        }
        if (items[i].capture_logits) {
          chunk.vocab_size = vocab;
          chunk.logits.reserve(static_cast<std::size_t>(n) * vocab);
          for (int r = 0; r < n; ++r) {
            const float* row =
                pinned_host + static_cast<std::size_t>(row0 + r) * kVocabRow;
            chunk.logits.insert(chunk.logits.end(), row, row + vocab);
          }
        }
      } catch (const sampling::NonfiniteLogits&) {
        if (items[i].failure == nullptr)
          throw;
        *items[i].failure = std::current_exception();
        chunk = {};
      }
      row0 += n;
    }
  } catch (...) {
    shared_->Abandon();
    throw;
  }
  return result;
}

void NemoChonkTargetExecutor::CommitVerificationChunk(
    std::span<const sampling::TokenId> committed_tokens,
    std::uint32_t start_pos) {
  if (!pending_)
    throw std::logic_error("NemoChonk commit without a verification");
  const std::size_t end = start_pos + committed_tokens.size();
  if (end <= pending_->pos0 ||
      end > pending_->pos0 + static_cast<std::size_t>(pending_->rows))
    throw std::logic_error("NemoChonk commit outside its verification");
  pending_->keep = static_cast<int>(end - pending_->pos0);
  Settle();
}

void NemoChonkTargetExecutor::Settle() {
  if (!pending_)
    return;
  const Pending p = *pending_;
  pending_.reset();
  auto& list = shared_->pending_;
  list.erase(std::remove(list.begin(), list.end(), this), list.end());
  const int keep = p.keep > 0 ? p.keep : p.rows;
  auto& e = shared_->engine();
  Session& s = session();
  e.Accept(s, keep);
  // The frontier's logits: SelectNext's and the cache's.
  e.SetFrontierLogits(
      s,
      shared_->verify_logits() +
          static_cast<std::size_t>(p.row0 + keep - 1) * kVocabRow,
      p.screened);
  slot_->has_logits = true;
}

sampling::TokenId NemoChonkTargetExecutor::GetEosTokenId() const noexcept {
  return shared_->tokenizer().eos_id();
}

bool NemoChonkTargetExecutor::IsStopToken(
    sampling::TokenId token) const noexcept {
  return shared_->tokenizer().IsStop(token);
}

std::string_view NemoChonkTargetExecutor::DecodeToken(
    sampling::TokenId token_id) const noexcept {
  if (token_id >= shared_->tokenizer().VocabSize())
    return {};
  return shared_->tokenizer().TokenBytes(token_id);
}

std::optional<speculative::SpeculativeVerifier::StepResult>
NemoChonkTargetExecutor::TryVerifyGreedyTree(
    sampling::TokenId current_token, std::uint32_t budget,
    const sampling::SamplerState* sampler) {
  auto& e = shared_->engine();
  Session& s = session();
  const std::size_t pos0 = s.position();
  if (budget < 3 || pos0 == 0 || s.mtp_rows() + 1 != pos0)
    return std::nullopt;
  const std::size_t max_rows = std::min<std::size_t>(
      {static_cast<std::size_t>(Engine::kMaxVerifyRows),
       static_cast<std::size_t>(budget) + 1, e.max_context() - pos0});
  if (max_rows < 4)
    return std::nullopt;
  if (sampler != nullptr && sampler->ForcedToken().has_value())
    return std::nullopt;
  // Defer to zero-GPU-cost lookup=7 linear chain when root lookup matches.
  if (lookup_) {
    const auto hist = s.history();
    if (hist.size() == pos0 &&
        lookup_->HasMatch(hist, static_cast<std::int32_t>(current_token),
                          Engine::kDraftDepth, Engine::kLookupDepth,
                          /*sampled=*/false)) {
      return std::nullopt;
    }
  }

  // Settle any pending verifications and reserve up to `max_rows` (<= 8) rows
  // before device-chained MTP tree drafting touches `decode_scratch_`.
  BeginPass(static_cast<std::uint32_t>(pos0), max_rows);
  const std::size_t prev_mtp_rows = s.mtp_rows();
  const auto cur = static_cast<std::int32_t>(current_token);
  const std::size_t vocab = VocabularySize();
  const auto is_stop_tok = [&](std::int32_t tok) {
    return IsStopToken(static_cast<sampling::TokenId>(tok));
  };
  const auto valid_tok = [&](std::int32_t tok) {
    return tok >= 0 && static_cast<std::size_t>(tok) < vocab &&
           !is_stop_tok(tok);
  };
  std::int32_t ids0[8]{}, ids1a[8]{}, ids2[4]{};
  float lg0[8]{}, lg1a[8]{}, lg2[4]{};
  int k2 = 0;
  strigid::HybridTreePlan plan;
  try {
    // Run 2-step M=1 device-chained MTP drafting first (avoiding M=2 MTP MoE
    // expert bloat on the >90% of steps where d0 is unimodal).
    e.MtpDraftTree2(s, cur, 8, ids0, lg0, ids1a, lg1a);

    float p0[3]{}, p1a[3]{};
    strigid::TopProbsFromLogits(lg0, 8, p0, 3);
    strigid::TopProbsFromLogits(lg1a, 8, p1a, 3);
    const bool d0_ok = valid_tok(ids0[0]);
    const bool d1_ok = d0_ok && valid_tok(ids1a[0]);
    const float spine_p1 = d1_ok ? (p0[0] * p1a[0]) : 0.0F;
    const float ev0 = d1_ok ? (spine_p1 * 0.45F) : -1.0F;
    const float ev1 = p0[1];
    const float ev2 = d0_ok ? (p0[0] * p1a[1]) : -1.0F;

    std::vector<std::int32_t> tail;
    bool tail_from_session = false;
    bool tail_from_d1 = false;
    // Stay inside lean 4-row `GemvQ8<4>` / `MoeGroup<4>` unless an active
    // session exact-match continuation yields >= 2 extra tokens (`rows >= 6`)
    // that amortize the `GemvQ8<4> -> GemvQ8<8>` + MXFP4 MoE bandwidth step.
    int tree_row_cap = 4;

    if (d1_ok && ev0 > ev1 && ev0 > ev2) {
      const auto hist = lookup_ ? s.history() : std::span<const std::int32_t>{};
      const bool hist_ok = lookup_ && hist.size() == pos0;
      if (hist_ok) {
        const std::int32_t spine2[2] = {ids0[0], ids1a[0]};
        tail = lookup_->DraftTail(
            hist, cur, std::span<const std::int32_t>(spine2, 2), max_rows - 3,
            /*sampled=*/false, /*session_only=*/true);
      }
      if (!tail.empty()) {
        // Active-session exact 4-gram hit on `[hist..., cur, d0, d1]`: skip
        // the Step-2 MTP GPU pass completely!
        tail_from_d1 = true;
        tail_from_session = true;
        if (tail.size() >= 3 && max_rows >= 6 && spine_p1 >= 0.50F) {
          tree_row_cap = static_cast<int>(max_rows);
        } else {
          tail.resize(1);  // Fill seat 3 inside GemvQ8<4> at zero GPU draft cost
        }
      } else {
        e.MtpDraftTop(s, ids1a[0], 2, 4, ids2, lg2);
        k2 = 4;
        if (hist_ok && max_rows >= 6 && spine_p1 >= 0.50F &&
            valid_tok(ids2[0])) {
          const std::int32_t spine3[3] = {ids0[0], ids1a[0], ids2[0]};
          tail = lookup_->DraftTail(
              hist, cur, std::span<const std::int32_t>(spine3, 3), max_rows - 4,
              /*sampled=*/false, /*session_only=*/true);
          if (tail.size() >= 2) {
            tail_from_session = true;
            tree_row_cap = static_cast<int>(max_rows);
          } else {
            tail.clear();
          }
        }
      }
    }

    strigid::HybridDraftInputs in;
    in.root_token = cur;
    in.max_rows = tree_row_cap;
    in.vocab_size = vocab;
    in.ids0 = ids0;
    in.lg0 = lg0;
    in.k0 = 8;
    in.ids1a = ids1a;
    in.lg1a = lg1a;
    in.k1a = 8;
    in.ids2 = k2 > 0 ? ids2 : nullptr;
    in.lg2 = k2 > 0 ? lg2 : nullptr;
    in.k2 = k2;
    in.lookup_tail = tail;
    in.tail_from_session = tail_from_session;
    in.tail_from_d1 = tail_from_d1;
    plan = strigid::BuildHybridGreedyTree(in, is_stop_tok);

    e.Verify(s,
             std::span<const std::int32_t>(plan.tokens.data(),
                                           static_cast<std::size_t>(plan.rows)),
             shared_->verify_logits(), 0.0F, plan.topo);
  } catch (...) {
    s.set_mtp_rows(prev_mtp_rows);
    throw;
  }

  const auto best = Predictions(shared_->verify_logits(), plan.rows);
  speculative::SpeculativeVerifier::StepResult result;
  result.draft_count = static_cast<std::uint32_t>(plan.rows - 1);
  result.physical_width = 1;
  std::optional<sampling::SamplerState> probe;
  if (sampler != nullptr && sampler->config().reasoning_budget != nullptr)
    probe.emplace(*sampler);
  const auto can_emit_argmax = [&](std::size_t row) {
    return !probe || probe->CanSelectArgmax(best[row]);
  };
  const auto accepted_rows = strigid::WalkAcceptedGreedyTree(
      plan, [&](int parent_row, int /*child_row*/, std::int32_t child_tok) {
        const auto pr = static_cast<std::size_t>(parent_row);
        if (!can_emit_argmax(pr) ||
            best[pr] != static_cast<sampling::TokenId>(child_tok) ||
            IsStopToken(best[pr]))
          return false;
        result.emitted_tokens.push_back(best[pr]);
        if (probe)
          probe->Accept(best[pr]);
        return true;
      });

  result.accepted_count = result.emitted_tokens.size();
  const int frontier_row = accepted_rows.back();
  sampling::TokenId final_tok =
      best[static_cast<std::size_t>(frontier_row)];
  if (probe) {
    if (const auto forced = probe->ForcedToken())
      final_tok = *forced;
  }
  result.emitted_tokens.push_back(final_tok);
  e.AcceptTree(s, accepted_rows);
  e.SetFrontierLogits(s,
                      shared_->verify_logits() +
                          static_cast<std::size_t>(frontier_row) * kVocabRow,
                      true);
  slot_->has_logits = true;
  Hip(hipStreamSynchronize(e.stream()), "tree accept");
  return result;
}

// ---- MTP draft ----

NemoChonkMtpDraftBackend::NemoChonkMtpDraftBackend(
    NemoChonkVerifyShared& shared, NemoChonkSlot& slot,
    std::shared_ptr<strigid::StrigidSessionLookup> lookup)
    : shared_(&shared), slot_(&slot), lookup_(std::move(lookup)) {}

speculative::DraftProposal NemoChonkMtpDraftBackend::ProposeForRequest(
    const speculative::DraftProposalRequest& request) {
  if (request.temperature > 0.0F) {
    if (!std::isfinite(request.temperature) || request.rng_state == nullptr)
      throw std::invalid_argument("invalid NemoChonk sampled draft request");
    return Run(request.tokens, request.position, request.max_tokens,
               request.temperature, request.rng_state, request.sampler);
  }
  return Run(request.tokens, request.position, request.max_tokens, 0.0F,
             nullptr, request.sampler);
}

std::vector<speculative::DraftProposal> NemoChonkMtpDraftBackend::ProposeBatch(
    std::span<const speculative::DraftProposalRequest> requests) {
  if (requests.size() <= 1)
    return speculative::IDraftBackend::ProposeBatch(requests);

  std::vector<NemoChonkMtpDraftBackend*> backends(requests.size(), nullptr);
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto* b = dynamic_cast<NemoChonkMtpDraftBackend*>(requests[i].backend);
    if (b == nullptr || b->shared_ != shared_)
      return speculative::IDraftBackend::ProposeBatch(requests);
    if (requests[i].temperature > 0.0F &&
        (!std::isfinite(requests[i].temperature) ||
         requests[i].rng_state == nullptr))
      throw std::invalid_argument("invalid NemoChonk sampled draft request");
    backends[i] = b;
  }

  std::vector<speculative::DraftProposal> proposals(requests.size());
  auto& e = shared_->engine();
  const std::size_t vocab = shared_->tokenizer().VocabSize();

  struct ActiveItem {
    std::size_t req_idx{0};
    NemoChonkMtpDraftBackend* backend{nullptr};
    Session* session{nullptr};
    int slot{0};
    int depth{0};
    bool sampled{false};
    float temperature{0.0F};
    std::uint64_t* rng_state{nullptr};
    std::int32_t cur_tok{0};
    std::int32_t last{0};
    std::uint32_t current_pos{0};
    std::int32_t mtp_ids[Engine::kDraftDepth]{};
    std::size_t mtp_count{0};
    float last_mtp_prob{0.0F};
    bool active{true};
  };

  const auto append_point_mass = [&](speculative::DraftProposal& prop,
                                     sampling::TokenId t) {
    for (std::size_t c = 0; c < kSampledCandidates; ++c) {
      prop.candidate_ids.push_back(
          static_cast<sampling::TokenId>((t + c) % vocab));
      prop.candidate_probabilities.push_back(c == 0 ? 1.0F : 0.0F);
    }
  };

  std::vector<ActiveItem> pending_gpu;
  pending_gpu.reserve(requests.size());

  // 1. Run zero-GPU-cost grammar and context/ngram lookups first for every
  //    request so only sessions requiring neural GPU MTP enter the batch.
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& req = requests[i];
    auto* b = backends[i];
    auto& prop = proposals[i];
    prop.start_pos = req.position;
    Session& s = b->slot_->session();
    if (req.tokens.empty() || req.position == 0 ||
        req.position + 1 >= e.max_context() ||
        req.position != s.position() || s.mtp_rows() + 1 != req.position)
      continue;
    const std::size_t room = e.max_context() - req.position - 1;
    const int depth = static_cast<int>(std::min<std::size_t>(
        {static_cast<std::size_t>(Engine::kDraftDepth), req.max_tokens, room}));
    const std::size_t long_limit = std::min<std::size_t>(
        {static_cast<std::size_t>(Engine::kLookupDepth), req.max_tokens, room});
    const bool sampled = req.temperature > 0.0F;
    if (sampled)
      prop.candidates_per_token = kSampledCandidates;

    if (req.sampler != nullptr && req.sampler->HasConstraint() &&
        long_limit > 0) {
      const auto g_tokens = req.sampler->DraftGrammarTokens(
          b->cpu_lookup_only_ ? static_cast<std::size_t>(depth) : long_limit);
      if (!g_tokens.empty()) {
        prop.tokens.reserve(g_tokens.size());
        for (const sampling::TokenId tid : g_tokens) {
          if (tid >= vocab) {
            prop.tokens.clear();
            break;
          }
          prop.tokens.push_back(tid);
        }
        if (!prop.tokens.empty()) {
          if (sampled) {
            for (const sampling::TokenId tid : prop.tokens)
              append_point_mass(prop, tid);
          }
          continue;
        }
      }
    }

    const auto cur_tok = static_cast<std::int32_t>(req.tokens.back());
    if (b->lookup_) {
      const auto hist = s.history();
      if (hist.size() == req.position) {
        const auto raw_hit = b->lookup_->Draft(
            hist, cur_tok, static_cast<std::size_t>(depth),
            b->cpu_lookup_only_ ? static_cast<std::size_t>(depth) : long_limit,
            sampled, b->cpu_lookup_only_);
        if (!raw_hit.empty()) {
          prop.tokens.reserve(raw_hit.size());
          for (const std::int32_t id : raw_hit) {
            if (id < 0 || static_cast<std::size_t>(id) >= vocab) {
              prop.tokens.clear();
              break;
            }
            prop.tokens.push_back(static_cast<sampling::TokenId>(id));
          }
          if (!prop.tokens.empty()) {
            prop.from_lookup = true;
            if (sampled) {
              for (const sampling::TokenId t : prop.tokens)
                append_point_mass(prop, t);
            }
            continue;
          }
        }
      }
    }

    if (b->cpu_lookup_only_ || depth <= 0)
      continue;

    ActiveItem item;
    item.req_idx = i;
    item.backend = b;
    item.session = &s;
    item.depth = depth;
    item.sampled = sampled;
    item.temperature = req.temperature;
    item.rng_state = req.rng_state;
    item.cur_tok = cur_tok;
    item.last = cur_tok;
    item.current_pos = req.position;
    pending_gpu.push_back(item);
  }

  // 2. Process GPU MTP sessions in sub-batches of up to `kMaxDraftBatch` (4).
  for (std::size_t g0 = 0; g0 < pending_gpu.size();
       g0 += Engine::kMaxDraftBatch) {
    const std::size_t gn = std::min<std::size_t>(
        Engine::kMaxDraftBatch, pending_gpu.size() - g0);
    auto group = std::span<ActiveItem>(pending_gpu.data() + g0, gn);
    for (std::size_t k = 0; k < gn; ++k)
      group[k].slot = static_cast<int>(k);

    for (int d = 0; d < Engine::kDraftDepth; ++d) {
      Engine::BatchDraftReq step_reqs[Engine::kMaxDraftBatch];
      Engine::BatchDraftOut step_outs[Engine::kMaxDraftBatch];
      std::size_t step_map[Engine::kMaxDraftBatch]{};
      std::size_t m = 0;
      for (std::size_t k = 0; k < gn; ++k) {
        const int gpu_depth = std::min(group[k].depth, 2);
        if (!group[k].active || d >= gpu_depth)
          continue;
        step_reqs[m] = {
            .session = group[k].session,
            .slot = group[k].slot,
            .token = group[k].last,
            .top_k = group[k].sampled ? static_cast<int>(kSampledCandidates) : 1,
        };
        step_map[m] = k;
        ++m;
      }
      if (m == 0)
        break;

      e.MtpDraftStepBatch(
          std::span<const Engine::BatchDraftReq>(step_reqs, m), d,
          std::span<Engine::BatchDraftOut>(step_outs, m));

      for (std::size_t j = 0; j < m; ++j) {
        auto& item = group[step_map[j]];
        auto& prop = proposals[item.req_idx];
        const auto& out = step_outs[j];
        std::int32_t token = -1;
        float prob = 0.0F;

        if (!item.sampled) {
          token = out.greedy.token;
          prob = out.greedy.prob;
          if (token < 0 || static_cast<std::size_t>(token) >= vocab) {
            item.active = false;
            continue;
          }
        } else {
          constexpr std::size_t k = kSampledCandidates;
          const float best = out.top_logits[0];
          bool bad_id = false;
          for (std::size_t c = 0; c < k; ++c) {
            if (out.top_ids[c] < 0 ||
                static_cast<std::size_t>(out.top_ids[c]) >= vocab) {
              bad_id = true;
              break;
            }
          }
          if (!std::isfinite(best) || bad_id) {
            item.active = false;
            continue;
          }
          double weights[kSampledCandidates];
          double total = 0.0;
          for (std::size_t c = 0; c < k; ++c) {
            const float v = out.top_logits[c];
            weights[c] =
                std::isfinite(v)
                    ? std::exp(static_cast<double>(v - best) / item.temperature)
                    : 0.0;
            total += weights[c];
          }
          const double u = sampling::Uniform(item.rng_state) * total;
          double acc = 0.0;
          std::size_t chosen = 0;
          for (std::size_t c = 0; c < k; ++c) {
            acc += weights[c];
            if (u < acc) {
              chosen = c;
              break;
            }
            chosen = c;
          }
          token = out.top_ids[chosen];
          prob = static_cast<float>(weights[chosen] / total);
          for (std::size_t c = 0; c < k; ++c) {
            prop.candidate_ids.push_back(
                static_cast<sampling::TokenId>(out.top_ids[c]));
            prop.candidate_probabilities.push_back(
                static_cast<float>(weights[c] / total));
          }
        }

        prop.tokens.push_back(static_cast<sampling::TokenId>(token));
        if (item.mtp_count < Engine::kDraftDepth)
          item.mtp_ids[item.mtp_count++] = token;
        item.last_mtp_prob = prob;
        item.last = token;
        if (prob < Engine::kDraftGate)
          item.active = false;
      }
    }

    // 3. Zero-GPU-cost DraftTail after partial MTP chains: in-session suffix
    //    lookup always runs; static `.sngram` runs when MTP prob >= 0.35.
    for (auto& item : group) {
      if (item.mtp_count > 0 && static_cast<int>(item.mtp_count) < item.depth &&
          item.backend->lookup_) {
        const auto hist = item.session->history();
        if (hist.size() == item.current_pos) {
          const auto tail = item.backend->lookup_->DraftTail(
              hist, item.cur_tok,
              std::span<const std::int32_t>(item.mtp_ids, item.mtp_count),
              static_cast<std::size_t>(item.depth) - item.mtp_count,
              item.sampled, /*session_only=*/(item.last_mtp_prob < 0.35F));
          auto& prop = proposals[item.req_idx];
          for (const std::int32_t id : tail) {
            if (id < 0 || static_cast<std::size_t>(id) >= vocab)
              break;
            const auto tid = static_cast<sampling::TokenId>(id);
            prop.tokens.push_back(tid);
            if (item.sampled)
              append_point_mass(prop, tid);
          }
        }
      }
    }
  }

  return proposals;
}

speculative::DraftProposal NemoChonkMtpDraftBackend::Propose(
    std::span<const sampling::TokenId> prompt_tokens, std::uint32_t current_pos,
    std::uint32_t max_tokens) {
  return Run(prompt_tokens, current_pos, max_tokens, 0.0F, nullptr, nullptr);
}

speculative::DraftProposal NemoChonkMtpDraftBackend::ProposeSampled(
    std::span<const sampling::TokenId> prompt_tokens, std::uint32_t current_pos,
    std::uint32_t max_tokens, float temperature, std::uint64_t* rng_state) {
  if (!std::isfinite(temperature) || temperature <= 0.0F ||
      rng_state == nullptr)
    throw std::invalid_argument("invalid NemoChonk sampled draft request");
  return Run(prompt_tokens, current_pos, max_tokens, temperature, rng_state,
             nullptr);
}

speculative::DraftProposal NemoChonkMtpDraftBackend::Run(
    std::span<const sampling::TokenId> prompt_tokens, std::uint32_t current_pos,
    std::uint32_t max_tokens, float temperature, std::uint64_t* rng_state,
    const sampling::SamplerState* sampler) {
  speculative::DraftProposal proposal;
  proposal.start_pos = current_pos;
  auto& e = shared_->engine();
  Session& s = slot_->session();
  // MTP row position - 1 needs the session's exact rows below it.
  if (prompt_tokens.empty() || current_pos == 0 ||
      current_pos + 1 >= e.max_context() ||
      current_pos != s.position() || s.mtp_rows() + 1 != current_pos)
    return proposal;
  // Rows [current_pos, current_pos + 1 + drafts) must fit the context.
  const std::size_t room = e.max_context() - current_pos - 1;
  const int depth = static_cast<int>(std::min<std::size_t>(
      {static_cast<std::size_t>(Engine::kDraftDepth), max_tokens, room}));
  const std::size_t long_limit = std::min<std::size_t>(
      {static_cast<std::size_t>(Engine::kLookupDepth), max_tokens, room});
  const std::size_t vocab = shared_->tokenizer().VocabSize();
  const bool sampled = temperature > 0.0F;
  if (sampled)
    proposal.candidates_per_token = kSampledCandidates;
  const auto append_point_mass = [&](sampling::TokenId t) {
    for (std::size_t i = 0; i < kSampledCandidates; ++i) {
      proposal.candidate_ids.push_back(
          static_cast<sampling::TokenId>((t + i) % vocab));
      proposal.candidate_probabilities.push_back(i == 0 ? 1.0F : 0.0F);
    }
  };
  // 1. Lossless grammar-forced draft tokens (JSON schema keys/quotes, tool-call
  //    tags & argument framing): 100% acceptance at zero GPU MTP cost.
  if (sampler != nullptr && sampler->HasConstraint() && long_limit > 0) {
    const auto g_tokens = sampler->DraftGrammarTokens(
        cpu_lookup_only_ ? static_cast<std::size_t>(depth) : long_limit);
    if (!g_tokens.empty()) {
      proposal.tokens.reserve(g_tokens.size());
      for (const sampling::TokenId tid : g_tokens) {
        if (tid >= vocab) {
          proposal.tokens.clear();
          break;
        }
        proposal.tokens.push_back(tid);
      }
      if (!proposal.tokens.empty()) {
        if (sampled) {
          for (const sampling::TokenId tid : proposal.tokens)
            append_point_mass(tid);
        }
        return proposal;
      }
    }
  }
  const auto cur_tok = static_cast<std::int32_t>(prompt_tokens.back());
  auto last = cur_tok;
  // 2. Zero-copy hash-indexed context + resume + page-cached `.sngram` lookup
  //    drafts without invoking the GPU MTP head.
  if (lookup_) {
    const auto hist = s.history();
    if (hist.size() == current_pos) {
      const auto raw_hit = lookup_->Draft(
          hist, last, static_cast<std::size_t>(depth),
          cpu_lookup_only_ ? static_cast<std::size_t>(depth) : long_limit,
          sampled, cpu_lookup_only_);
      if (!raw_hit.empty()) {
        proposal.tokens.reserve(raw_hit.size());
        for (const std::int32_t id : raw_hit) {
          if (id < 0 || static_cast<std::size_t>(id) >= vocab) {
            proposal.tokens.clear();
            break;
          }
          proposal.tokens.push_back(static_cast<sampling::TokenId>(id));
        }
        if (!proposal.tokens.empty()) {
          proposal.from_lookup = true;
          if (sampled) {
            for (const sampling::TokenId t : proposal.tokens)
              append_point_mass(t);
          }
          return proposal;
        }
      }
    }
  }
  if (cpu_lookup_only_)
    return proposal;
  std::int32_t mtp_ids[Engine::kDraftDepth]{};
  std::size_t mtp_count = 0;
  float last_mtp_prob = 0.0F;
  for (int d = 0; d < depth; ++d) {
    std::int32_t token = -1;
    float prob = 0.0F;
    if (!sampled) {
      const auto pick = e.MtpDraftGreedy(s, last, d);
      token = pick.token;
      prob = pick.prob;
      if (token < 0 || static_cast<std::size_t>(token) >= vocab)
        break;
    } else {
      constexpr std::size_t k = kSampledCandidates;
      std::int32_t top[kSampledCandidates];
      float topv[kSampledCandidates];
      e.MtpDraftTop(s, last, d, static_cast<int>(k), top, topv);
      const float best = topv[0];
      if (!std::isfinite(best) ||
          std::any_of(std::begin(top), std::end(top), [&](std::int32_t id) {
            return id < 0 || static_cast<std::size_t>(id) >= vocab;
          }))
        break;
      double weights[kSampledCandidates];
      double total = 0.0;
      for (std::size_t i = 0; i < k; ++i) {
        const float v = topv[i];
        weights[i] = std::isfinite(v)
                         ? std::exp(static_cast<double>(v - best) / temperature)
                         : 0.0;
        total += weights[i];
      }
      const double u = sampling::Uniform(rng_state) * total;
      double acc = 0.0;
      std::size_t chosen = 0;
      for (std::size_t i = 0; i < k; ++i) {
        acc += weights[i];
        if (u < acc) {
          chosen = i;
          break;
        }
        chosen = i;
      }
      token = static_cast<std::int32_t>(top[chosen]);
      prob = static_cast<float>(weights[chosen] / total);
      for (std::size_t i = 0; i < k; ++i) {
        proposal.candidate_ids.push_back(
            static_cast<sampling::TokenId>(top[i]));
        proposal.candidate_probabilities.push_back(
            static_cast<float>(weights[i] / total));
      }
    }
    proposal.tokens.push_back(static_cast<sampling::TokenId>(token));
    if (mtp_count < Engine::kDraftDepth)
      mtp_ids[mtp_count++] = token;
    last_mtp_prob = prob;
    last = token;
    if (prob < Engine::kDraftGate)
      break;
  }
  // 3. Hybrid [MTP + CPU Tail]: if neural MTP stopped early at 1 or 2 drafts,
  //    `StrigidSessionLookup` always checks for an exact >= 4/5-token in-session
  //    copy match (critical for bridging into prompt-file code blocks on
  //    `edit-sampled`), and falls back to high-confidence `.sngram` tails when
  //    `last_mtp_prob >= 0.35`.
  if (mtp_count > 0 && static_cast<int>(mtp_count) < depth && lookup_) {
    const auto hist = s.history();
    if (hist.size() == current_pos) {
      const auto tail = lookup_->DraftTail(
          hist, cur_tok, std::span<const std::int32_t>(mtp_ids, mtp_count),
          static_cast<std::size_t>(depth) - mtp_count, sampled,
          /*session_only=*/(last_mtp_prob < 0.35F));
      for (const std::int32_t id : tail) {
        if (id < 0 || static_cast<std::size_t>(id) >= vocab)
          break;
        const auto tid = static_cast<sampling::TokenId>(id);
        proposal.tokens.push_back(tid);
        if (sampled)
          append_point_mass(tid);
      }
    }
  }
  return proposal;
}

speculative::SpeculativeOptions NemoChonkSpeculativeOptions(
    std::uint32_t max_drafts, std::uint32_t min_drafts) {
  const auto depth = static_cast<std::uint32_t>(Engine::kLookupDepth);
  speculative::SpeculativeOptions o;
  o.max_draft_tokens = std::clamp<std::uint32_t>(max_drafts, 1, depth);
  o.min_draft_tokens =
      std::clamp<std::uint32_t>(min_drafts, 1, o.max_draft_tokens);
  o.initial_draft_tokens = o.max_draft_tokens;
  o.enable_adaptive_draft_length = false;
  // Verification is one pass of the token and its drafts (Engine::Verify).
  o.use_batched_verification = true;
  o.retain_frontier_logits = false;
  return o;
}

}  // namespace gufo::models::nemochonk
