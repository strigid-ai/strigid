#ifndef GUFO_MODELS_NEMOCHONK_NANO_STRIGID_SPECULATIVE_LOOKUP_HPP_
#define GUFO_MODELS_NEMOCHONK_NANO_STRIGID_SPECULATIVE_LOOKUP_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace gufo::models::nemochonk::strigid {

/// Binary file header (64 bytes) of an `mmap`-able `.sngram` continuation
/// table. Lives entirely in unpinned OS page cache (`PROT_READ, MAP_SHARED` +
/// `MADV_RANDOM`) so zero bytes of GPU / pinned host memory are consumed.
struct alignas(64) StrigidNgramHeader {
  char magic[8];                // "SNGM\x01\x00\x00\x00"
  std::uint32_t version;        // 1
  std::uint32_t flags;          // reserved (0)
  std::uint64_t bucket_count;   // power of two >= 16
  std::uint32_t max_order;      // 4 (supports 4-gram and 3-gram keys)
  std::uint32_t max_cont;       // 5 tokens per bucket
  std::uint8_t reserved[32];
};
static_assert(sizeof(StrigidNgramHeader) == 64);

/// 32-byte cache-line-half bucket (exact 2 buckets per 64-byte cache line).
struct alignas(32) StrigidNgramBucket {
  std::uint64_t key_hash;       // non-zero SplitMix64 digest; 0 = empty slot
  std::uint8_t count;           // 1..5 valid continuation tokens
  std::uint8_t order;           // 3 or 4
  std::uint16_t confidence_q16; // round(prob * 65535)
  std::int32_t tokens[5];       // proposed continuation token IDs
};
static_assert(sizeof(StrigidNgramBucket) == 32);

inline constexpr char kStrigidNgramMagic[8] = {'S', 'N', 'G', 'M', 1, 0, 0, 0};

/// Deterministic 64-bit hash of a 3-gram or 4-gram token suffix (never 0).
[[nodiscard]] std::uint64_t HashTokenGram(
    std::span<const std::int32_t> gram) noexcept;

/// Read-only `mmap` wrapper over a `.sngram` file in OS page cache.
class StrigidNgramTable {
public:
  StrigidNgramTable() = default;
  ~StrigidNgramTable();

  StrigidNgramTable(const StrigidNgramTable&) = delete;
  StrigidNgramTable& operator=(const StrigidNgramTable&) = delete;
  StrigidNgramTable(StrigidNgramTable&& other) noexcept;
  StrigidNgramTable& operator=(StrigidNgramTable&& other) noexcept;

  /// Maps `path` read-only. Returns nullptr and sets `*error` on failure.
  [[nodiscard]] static std::shared_ptr<const StrigidNgramTable> Open(
      const std::filesystem::path& path, std::string* error = nullptr);

  /// Loads the global process table configured via `STRIGID_NGRAM_PATH` or
  /// `HALOGEN_NGRAM_PATH` (cached once; nullptr if unset).
  [[nodiscard]] static std::shared_ptr<const StrigidNgramTable> GlobalFromEnv();

  /// Builds an `.sngram` file on disk from one or more token sequences.
  [[nodiscard]] static bool BuildToFile(
      std::span<const std::span<const std::int32_t>> sequences,
      std::size_t bucket_count_pow2, const std::filesystem::path& out_path,
      std::string* error = nullptr);

  [[nodiscard]] bool valid() const noexcept { return buckets_ != nullptr; }
  [[nodiscard]] std::size_t bucket_count() const noexcept {
    return bucket_count_;
  }

  /// Looks up up to `max_tokens` continuations following `(history, current)`.
  /// Tries 4-gram first, then 3-gram, requiring `confidence >= min_conf_q16`.
  [[nodiscard]] std::vector<std::int32_t> Lookup(
      std::span<const std::int32_t> history, std::int32_t current_token,
      std::size_t max_tokens, std::uint16_t min_conf_q16 = 0) const;

private:
  void Reset() noexcept;

  const void* map_base_{nullptr};
  std::size_t map_bytes_{0};
  const StrigidNgramBucket* buckets_{nullptr};
  std::size_t bucket_count_{0};
#if !defined(_WIN32)
  bool used_mmap_{false};
#endif
  std::vector<std::uint8_t> fallback_buf_;
};

/// Per-slot zero-copy, hash-indexed full-context lookup + code-edit resume
/// tracker + `.sngram` fallback drafter for `NemoChonk-Nano-95B-A7B`.
///
/// Eliminates the `O(pos)` vector copy per token in upstream `LookupDrafts`,
/// indexes the full `131k+` session history with a compact 3-gram ring hash
/// table, resumes drafting after 4 matching tokens following a localized code
/// edit, and falls back to the OS-page-cached `StrigidNgramTable` when no
/// in-context match exists.
class StrigidSessionLookup {
public:
  static constexpr std::size_t kKeyTokens = 3;
  static constexpr std::size_t kMinMatchGreedy = 6;
  static constexpr std::size_t kMinMatchSampled = 8;
  static constexpr std::size_t kResumeMinMatch = 4;
  static constexpr std::size_t kLongMatch = 7;
  static constexpr std::size_t kMaxMatch = 48;
  static constexpr std::size_t kResumeWindow = 512;
  static constexpr std::size_t kResumeBack = 8;
  static constexpr std::size_t kHashBuckets = 65536;  // power of 2 (1 MiB/slot)
  static constexpr std::size_t kSlotsPerBucket = 4;   // 4 most recent hits

  explicit StrigidSessionLookup(
      std::shared_ptr<const StrigidNgramTable> ngram_table =
          StrigidNgramTable::GlobalFromEnv());

  void Clear() noexcept;

  /// Zero-copy check whether `(history, current_token)` produces a draft hit.
  [[nodiscard]] bool HasMatch(std::span<const std::int32_t> history,
                              std::int32_t current_token,
                              std::size_t short_depth, std::size_t long_depth,
                              bool sampled = false);

  /// Proposes up to `long_depth` (or `short_depth`) tokens from session history
  /// or the page-cached `.sngram` table. Never allocates a copy of `history`.
  /// When `cpu_only` is false (GPU MTP active), `.sngram` only pre-empts GPU
  /// MTP on ultra-high-confidence (>= 0.82) multi-token idioms; when `cpu_only`
  /// is true (`conc=3..4` batched verification), medium-high (>= 0.55 / 0.68)
  /// `.sngram` hits propose zero-GPU-cost drafts.
  [[nodiscard]] std::vector<std::int32_t> Draft(
      std::span<const std::int32_t> history, std::int32_t current_token,
      std::size_t short_depth, std::size_t long_depth, bool sampled = false,
      bool cpu_only = false);

  /// Extends a partial 1–2 token neural MTP draft chain (`mtp_drafts`) by up to
  /// `max_extra` zero-GPU-cost CPU tokens from session history (or `.sngram`
  /// when `!session_only`), filling unused rows of the 4-row verification tile.
  [[nodiscard]] std::vector<std::int32_t> DraftTail(
      std::span<const std::int32_t> history, std::int32_t current_token,
      std::span<const std::int32_t> mtp_drafts, std::size_t max_extra,
      bool sampled = false, bool session_only = false);

private:
  void SyncIndex(std::span<const std::int32_t> history);
  void InsertPosition(std::span<const std::int32_t> history,
                      std::size_t end_pos) noexcept;

  struct Bucket {
    std::uint32_t ends[kSlotsPerBucket]{0, 0, 0, 0};
    std::uint8_t next{0};
  };

  std::vector<Bucket> table_;
  std::size_t indexed_len_{0};
  std::int32_t anchor_first_{0};
  std::int32_t anchor_mid_{0};
  std::int32_t anchor_last_{0};

  // Code-edit resume tracking: when a previous draft at `last_query_pos_`
  // copied from `last_source_end_` and `history.size()` subsequently advanced
  // by >= 2 accepted draft tokens, nearby continuations require kResumeMinMatch
  // until `resume_armed_pos_ + kResumeWindow`.
  std::size_t last_query_pos_{0};
  std::size_t last_source_end_{0};
  std::size_t last_proposed_len_{0};
  std::size_t resume_source_pos_{0};
  std::size_t resume_armed_pos_{0};
  bool has_resume_{false};

  // 1-entry memoization so `HasMatch()` followed immediately by `Draft()` on
  // the exact same step neither mutates resume state twice nor scans twice.
  bool cache_valid_{false};
  std::size_t cache_hist_len_{0};
  std::int32_t cache_hist_last_{0};
  std::int32_t cache_cur_tok_{0};
  std::size_t cache_short_depth_{0};
  std::size_t cache_long_depth_{0};
  bool cache_sampled_{false};
  bool cache_cpu_only_{false};
  std::vector<std::int32_t> cache_result_;

  std::shared_ptr<const StrigidNgramTable> ngram_table_;
};

}  // namespace gufo::models::nemochonk::strigid

#endif  // GUFO_MODELS_NEMOCHONK_NANO_STRIGID_SPECULATIVE_LOOKUP_HPP_
