#include "src/models/nemochonk_nano/strigid_speculative_lookup.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <unordered_map>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace gufo::models::nemochonk::strigid {
namespace {

constexpr std::uint64_t SplitMix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31U);
}

constexpr std::size_t Hash3(std::int32_t a, std::int32_t b,
                            std::int32_t c) noexcept {
  std::uint64_t h = static_cast<std::uint32_t>(a);
  h = SplitMix64(h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(b))
                      << 21U));
  h = SplitMix64(h ^ static_cast<std::uint32_t>(c));
  return static_cast<std::size_t>(h);
}

inline std::int32_t TokenAt(std::span<const std::int32_t> history,
                            std::int32_t current_token,
                            std::size_t idx) noexcept {
  return idx < history.size() ? history[idx] : current_token;
}

}  // namespace

std::uint64_t HashTokenGram(std::span<const std::int32_t> gram) noexcept {
  std::uint64_t h = 0xcbf29ce484222325ULL ^ gram.size();
  for (const std::int32_t tok : gram) {
    h = SplitMix64(h ^ static_cast<std::uint32_t>(tok));
  }
  return h == 0 ? 1ULL : h;
}

// ---------------------------------------------------------------------------
// StrigidNgramTable
// ---------------------------------------------------------------------------

StrigidNgramTable::~StrigidNgramTable() { Reset(); }

StrigidNgramTable::StrigidNgramTable(StrigidNgramTable&& other) noexcept {
  *this = std::move(other);
}

StrigidNgramTable& StrigidNgramTable::operator=(StrigidNgramTable&& other) noexcept {
  if (this != &other) {
    Reset();
    map_base_ = other.map_base_;
    map_bytes_ = other.map_bytes_;
    buckets_ = other.buckets_;
    bucket_count_ = other.bucket_count_;
#if !defined(_WIN32)
    used_mmap_ = other.used_mmap_;
    other.used_mmap_ = false;
#endif
    fallback_buf_ = std::move(other.fallback_buf_);
    other.map_base_ = nullptr;
    other.map_bytes_ = 0;
    other.buckets_ = nullptr;
    other.bucket_count_ = 0;
  }
  return *this;
}

void StrigidNgramTable::Reset() noexcept {
#if !defined(_WIN32)
  if (used_mmap_ && map_base_ != nullptr && map_bytes_ > 0) {
    (void)::munmap(const_cast<void*>(map_base_), map_bytes_);
  }
  used_mmap_ = false;
#endif
  map_base_ = nullptr;
  map_bytes_ = 0;
  buckets_ = nullptr;
  bucket_count_ = 0;
  fallback_buf_.clear();
}

std::shared_ptr<const StrigidNgramTable> StrigidNgramTable::Open(
    const std::filesystem::path& path, std::string* error) {
  auto table = std::make_shared<StrigidNgramTable>();
#if !defined(_WIN32)
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (error)
      *error = "cannot open ngram table '" + path.string() + "'";
    return nullptr;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(StrigidNgramHeader))) {
    ::close(fd);
    if (error)
      *error = "ngram table '" + path.string() + "' is truncated";
    return nullptr;
  }
  const auto file_bytes = static_cast<std::size_t>(st.st_size);
  void* mapped = ::mmap(nullptr, file_bytes, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (mapped == MAP_FAILED) {
    if (error)
      *error = "mmap failed for ngram table '" + path.string() + "'";
    return nullptr;
  }
#if defined(POSIX_MADV_RANDOM)
  (void)::posix_madvise(mapped, file_bytes, POSIX_MADV_RANDOM);
#endif
  table->map_base_ = mapped;
  table->map_bytes_ = file_bytes;
  table->used_mmap_ = true;
  const auto* base = static_cast<const std::uint8_t*>(mapped);
#else
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    if (error)
      *error = "cannot open ngram table '" + path.string() + "'";
    return nullptr;
  }
  const auto file_bytes = static_cast<std::size_t>(in.tellg());
  if (file_bytes < sizeof(StrigidNgramHeader)) {
    if (error)
      *error = "ngram table is truncated";
    return nullptr;
  }
  table->fallback_buf_.resize(file_bytes);
  in.seekg(0);
  in.read(reinterpret_cast<char*>(table->fallback_buf_.data()),
          static_cast<std::streamsize>(file_bytes));
  const auto* base = table->fallback_buf_.data();
  table->map_base_ = base;
  table->map_bytes_ = file_bytes;
#endif

  StrigidNgramHeader hdr{};
  std::memcpy(&hdr, base, sizeof(hdr));
  constexpr std::uint64_t kMaxBuckets =
      (std::numeric_limits<std::size_t>::max() - sizeof(StrigidNgramHeader)) /
      sizeof(StrigidNgramBucket);
  if (((hdr.magic[0] != 'S' && hdr.magic[0] != 'X') || std::memcmp(hdr.magic + 1, kStrigidNgramMagic + 1, sizeof(kStrigidNgramMagic) - 1) != 0) ||
      hdr.version != 1 || hdr.bucket_count < 16 ||
      hdr.bucket_count > kMaxBuckets ||
      (hdr.bucket_count & (hdr.bucket_count - 1)) != 0 ||
      hdr.max_order < 3 || hdr.max_order > 4 ||
      hdr.max_cont < 1 || hdr.max_cont > 5) {
    if (error)
      *error = "invalid .sngram header in '" + path.string() + "'";
    return nullptr;
  }
  const std::size_t expected_bytes =
      sizeof(StrigidNgramHeader) +
      static_cast<std::size_t>(hdr.bucket_count) * sizeof(StrigidNgramBucket);
  if (file_bytes < expected_bytes) {
    if (error)
      *error = "ngram table '" + path.string() + "' smaller than bucket count";
    return nullptr;
  }
  table->buckets_ = reinterpret_cast<const StrigidNgramBucket*>(
      base + sizeof(StrigidNgramHeader));
  table->bucket_count_ = static_cast<std::size_t>(hdr.bucket_count);
  return table;
}

std::shared_ptr<const StrigidNgramTable> StrigidNgramTable::GlobalFromEnv() {
  static std::once_flag once;
  static std::shared_ptr<const StrigidNgramTable> cached;
  std::call_once(once, [] {
    for (const char* var : {"STRIGID_NGRAM_PATH", "HALOGEN_NGRAM_PATH"}) {
      if (const char* raw = std::getenv(var); raw != nullptr && *raw != '\0') {
        cached = Open(std::filesystem::path(raw), nullptr);
        break;
      }
    }
  });
  return cached;
}

bool StrigidNgramTable::BuildToFile(
    std::span<const std::span<const std::int32_t>> sequences,
    std::size_t bucket_count_pow2, const std::filesystem::path& out_path,
    std::string* error) {
  if (bucket_count_pow2 < 16 ||
      (bucket_count_pow2 & (bucket_count_pow2 - 1)) != 0) {
    if (error)
      *error = "bucket_count_pow2 must be a power of two >= 16";
    return false;
  }

  // Track Misra-Gries heavy hitters independently at every prefix length
  // L in {1..5}. Keying a single 8-slot pool on full 5-grams caused common
  // 1..3 token deterministic idioms (e.g. `return `, `": `) followed by >8
  // distinct 4th/5th tokens to thrash all slots down to hits=1 and get dropped.
  struct PrefixCandidate {
    std::array<std::int32_t, 5> prefix{};
    std::uint32_t hits{0};
    std::uint32_t exact_hits{0};
  };
  struct LengthPool {
    std::uint8_t num{0};
    std::array<PrefixCandidate, 6> slots{};
  };
  struct KeyEntry {
    std::uint8_t order{0};
    std::uint32_t total{0};
    std::array<LengthPool, 5> by_len{};  // index = len - 1 (len in 1..5)
  };

  std::size_t approx_tokens = 0;
  for (const auto seq : sequences)
    approx_tokens += seq.size();

  std::unordered_map<std::uint64_t, KeyEntry> stats;
  stats.reserve(std::min<std::size_t>(bucket_count_pow2 * 2,
                                      approx_tokens * 2 + 64));
  for (const auto seq : sequences) {
    for (const std::size_t order : {std::size_t{4}, std::size_t{3}}) {
      if (seq.size() <= order)
        continue;
      for (std::size_t i = order; i < seq.size(); ++i) {
        const std::uint64_t h = HashTokenGram(seq.subspan(i - order, order));
        auto& entry = stats[h];
        entry.order = static_cast<std::uint8_t>(order);
        ++entry.total;
        const std::size_t take = std::min<std::size_t>(5, seq.size() - i);
        std::array<std::int32_t, 5> cont{};
        for (std::size_t k = 0; k < take; ++k)
          cont[k] = seq[i + k];

        for (std::size_t len = 1; len <= take; ++len) {
          auto& pool = entry.by_len[len - 1];
          bool found = false;
          for (std::uint8_t vi = 0; vi < pool.num; ++vi) {
            auto& s = pool.slots[vi];
            if (std::equal(cont.begin(),
                           cont.begin() + static_cast<std::ptrdiff_t>(len),
                           s.prefix.begin())) {
              ++s.hits;
              ++s.exact_hits;
              found = true;
              break;
            }
          }
          if (!found) {
            if (pool.num < pool.slots.size()) {
              PrefixCandidate cand{};
              for (std::size_t k = 0; k < len; ++k)
                cand.prefix[k] = cont[k];
              cand.hits = 1;
              cand.exact_hits = 1;
              pool.slots[pool.num++] = cand;
            } else {
              std::uint8_t min_vi = 0;
              for (std::uint8_t vi = 1; vi < pool.num; ++vi) {
                if (pool.slots[vi].hits < pool.slots[min_vi].hits)
                  min_vi = vi;
              }
              if (pool.slots[min_vi].hits <= 1) {
                PrefixCandidate cand{};
                for (std::size_t k = 0; k < len; ++k)
                  cand.prefix[k] = cont[k];
                cand.hits = 1;
                cand.exact_hits = 1;
                pool.slots[min_vi] = cand;
              } else {
                --pool.slots[min_vi].hits;
              }
            }
          }
        }
      }
    }
  }

  std::vector<StrigidNgramBucket> buckets(bucket_count_pow2);
  std::memset(buckets.data(), 0,
              buckets.size() * sizeof(StrigidNgramBucket));
  const std::size_t mask = bucket_count_pow2 - 1;

  for (const auto& [key_hash, entry] : stats) {
    // Require >= 2 observations so 1-hit corpus noise never pollutes buckets
    // with synthetic high confidence.
    if (entry.by_len[0].num == 0 || entry.total < 2)
      continue;

    const auto pick_prefix =
        [&](std::size_t min_len, std::uint64_t min_conf_q16,
            std::array<std::int32_t, 5>* out_tokens, std::size_t* out_len,
            std::uint64_t* out_conf) -> bool {
      for (std::size_t len = 5; len >= min_len; --len) {
        const auto& pool = entry.by_len[len - 1];
        std::uint64_t best_hits = 0;
        std::uint8_t best_vi = 0;
        for (std::uint8_t vi = 0; vi < pool.num; ++vi) {
          if (pool.slots[vi].exact_hits > best_hits) {
            best_hits = pool.slots[vi].exact_hits;
            best_vi = vi;
          }
        }
        if (best_hits > 0) {
          // Laplace +1 smoothing prevents 2/2 coincidences (2/3 = 0.667) from
          // masquerading as >= 0.82 single-stream MTP-pre-empting idioms while
          // keeping 5/5 (5/6 = 0.833) and 10/11 (10/12 = 0.833) in Tier 1.
          const std::uint64_t conf =
              (best_hits * 65535ULL) /
              (static_cast<std::uint64_t>(entry.total) + 1ULL);
          if (conf >= min_conf_q16) {
            *out_tokens = pool.slots[best_vi].prefix;
            *out_len = len;
            *out_conf = conf;
            return true;
          }
        }
        if (len == min_len)
          break;
      }
      return false;
    };

    std::array<std::int32_t, 5> chosen_tokens{};
    std::size_t chosen_len = 0;
    std::uint64_t conf = 0;
    // Tier 1: keep ultra-high-confidence (>= 0.82) multi-token idioms undiluted
    // by divergent 4th/5th tokens so single-stream Draft can pre-empt GPU MTP.
    // Tier 2: longest >= 0.55 prefix for conc=4 CPU-only batching.
    // Tier 3: >= 0.49 floor for explicit table lookups; drop < 0.49 noise.
    if (!pick_prefix(2, 53739ULL, &chosen_tokens, &chosen_len, &conf) &&
        !pick_prefix(1, 36044ULL, &chosen_tokens, &chosen_len, &conf) &&
        !pick_prefix(1, 32000ULL, &chosen_tokens, &chosen_len, &conf)) {
      continue;
    }

    StrigidNgramBucket candidate{};
    candidate.key_hash = key_hash;
    candidate.count = static_cast<std::uint8_t>(chosen_len);
    candidate.order = entry.order;
    candidate.confidence_q16 = static_cast<std::uint16_t>(
        std::min<std::uint64_t>(65535ULL, conf));
    for (std::size_t k = 0; k < chosen_len; ++k)
      candidate.tokens[k] = chosen_tokens[k];

    // Linear probe up to 4 slots; evict lowest-confidence entry if full.
    std::size_t victim = key_hash & mask;
    for (std::size_t probe = 0; probe < 4; ++probe) {
      const std::size_t slot = (key_hash + probe) & mask;
      if (buckets[slot].key_hash == 0) {
        victim = slot;
        break;
      }
      if (buckets[slot].confidence_q16 < buckets[victim].confidence_q16) {
        victim = slot;
      }
    }
    if (buckets[victim].key_hash == 0 ||
        candidate.confidence_q16 >= buckets[victim].confidence_q16) {
      buckets[victim] = candidate;
    }
  }

  StrigidNgramHeader hdr{};
  std::memcpy(hdr.magic, kStrigidNgramMagic, sizeof(kStrigidNgramMagic));
  hdr.version = 1;
  hdr.flags = 0;
  hdr.bucket_count = bucket_count_pow2;
  hdr.max_order = 4;
  hdr.max_cont = 5;

  std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    if (error)
      *error = "cannot write '" + out_path.string() + "'";
    return false;
  }
  out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  out.write(reinterpret_cast<const char*>(buckets.data()),
            static_cast<std::streamsize>(buckets.size() *
                                         sizeof(StrigidNgramBucket)));
  if (!out.good()) {
    if (error)
      *error = "failed writing '" + out_path.string() + "'";
    return false;
  }
  return true;
}

std::vector<std::int32_t> StrigidNgramTable::Lookup(
    std::span<const std::int32_t> history, std::int32_t current_token,
    std::size_t max_tokens, std::uint16_t min_conf_q16) const {
  std::vector<std::int32_t> out;
  if (!valid() || max_tokens == 0)
    return out;
  const std::size_t total_len = history.size() + 1;
  const std::size_t mask = bucket_count_ - 1;

  for (const std::size_t order : {std::size_t{4}, std::size_t{3}}) {
    if (total_len < order)
      continue;
    std::int32_t key_buf[4]{};
    for (std::size_t j = 0; j < order; ++j) {
      key_buf[j] = TokenAt(history, current_token, total_len - order + j);
    }
    const std::uint64_t key_hash =
        HashTokenGram(std::span<const std::int32_t>(key_buf, order));
    for (std::size_t probe = 0; probe < 4; ++probe) {
      const StrigidNgramBucket& b = buckets_[(key_hash + probe) & mask];
      if (b.key_hash == 0)
        break;
      if (b.key_hash == key_hash && b.order == order && b.count > 0 &&
          b.confidence_q16 >= min_conf_q16) {
        const std::size_t valid_count = std::min<std::size_t>(5, b.count);
        const std::size_t take = std::min<std::size_t>(max_tokens, valid_count);
        out.assign(b.tokens, b.tokens + take);
        return out;
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// StrigidSessionLookup
// ---------------------------------------------------------------------------

StrigidSessionLookup::StrigidSessionLookup(
    std::shared_ptr<const StrigidNgramTable> ngram_table)
    : table_(kHashBuckets), ngram_table_(std::move(ngram_table)) {}

void StrigidSessionLookup::Clear() noexcept {
  std::fill(table_.begin(), table_.end(), Bucket{});
  indexed_len_ = 0;
  anchor_first_ = 0;
  anchor_mid_ = 0;
  anchor_last_ = 0;
  last_query_pos_ = 0;
  last_source_end_ = 0;
  last_proposed_len_ = 0;
  resume_source_pos_ = 0;
  resume_armed_pos_ = 0;
  has_resume_ = false;
  cache_valid_ = false;
  cache_result_.clear();
}

void StrigidSessionLookup::InsertPosition(std::span<const std::int32_t> history,
                                        std::size_t end_pos) noexcept {
  if (end_pos < kKeyTokens || end_pos > history.size())
    return;
  const std::size_t idx =
      Hash3(history[end_pos - 3], history[end_pos - 2], history[end_pos - 1]) &
      (kHashBuckets - 1);
  Bucket& b = table_[idx];
  b.ends[b.next & (kSlotsPerBucket - 1)] = static_cast<std::uint32_t>(end_pos);
  b.next = static_cast<std::uint8_t>((b.next + 1) & (kSlotsPerBucket - 1));
}

void StrigidSessionLookup::SyncIndex(std::span<const std::int32_t> history) {
  const std::size_t n = history.size();
  if (n < kKeyTokens) {
    Clear();
    return;
  }
  const std::int32_t first = history.front();
  // Detect session reuse on a different conversation prefix, shared-prefix
  // suffix divergence (`history[indexed_len_ - 1] != anchor_last_`), or rewind.
  if (indexed_len_ > n ||
      (indexed_len_ >= kKeyTokens &&
       (first != anchor_first_ ||
        history[indexed_len_ / 2] != anchor_mid_ ||
        history[indexed_len_ - 1] != anchor_last_))) {
    Clear();
  }
  if (indexed_len_ == 0) {
    anchor_first_ = first;
    indexed_len_ = kKeyTokens - 1;
  }
  for (std::size_t end_pos = indexed_len_ + 1; end_pos <= n; ++end_pos) {
    InsertPosition(history, end_pos);
  }
  indexed_len_ = n;
  anchor_mid_ = history[n / 2];
  anchor_last_ = history[n - 1];

  // Evaluate acceptance of the immediately preceding lookup proposal (even when
  // 0 drafts were accepted, i.e. `n == last_query_pos_`) and clear
  // `last_proposed_len_` unconditionally so subsequent MTP acceptances can
  // never falsely arm `has_resume_`.
  if (last_proposed_len_ > 0 && n >= last_query_pos_) {
    const std::size_t accepted = n - last_query_pos_;
    if (accepted * 2 >= last_proposed_len_ && accepted >= 2) {
      has_resume_ = true;
      resume_source_pos_ = last_source_end_ + accepted;
      resume_armed_pos_ = n;
    }
    last_proposed_len_ = 0;
  }
  if (has_resume_ && n > resume_armed_pos_ + kResumeWindow) {
    has_resume_ = false;
  }
}

bool StrigidSessionLookup::HasMatch(std::span<const std::int32_t> history,
                                  std::int32_t current_token,
                                  std::size_t short_depth,
                                  std::size_t long_depth, bool sampled) {
  return !Draft(history, current_token, short_depth, long_depth, sampled,
                /*cpu_only=*/false)
              .empty();
}

std::vector<std::int32_t> StrigidSessionLookup::Draft(
    std::span<const std::int32_t> history, std::int32_t current_token,
    std::size_t short_depth, std::size_t long_depth, bool sampled,
    bool cpu_only) {
  std::vector<std::int32_t> out;
  const std::size_t total_len = history.size() + 1;  // virtual [history, cur]
  if (short_depth == 0 || total_len < kKeyTokens)
    return out;

  const std::int32_t hist_last = history.empty() ? 0 : history.back();
  if (cache_valid_ && cache_hist_len_ == history.size() &&
      cache_hist_last_ == hist_last && cache_cur_tok_ == current_token &&
      cache_short_depth_ == short_depth && cache_long_depth_ == long_depth &&
      cache_sampled_ == sampled && cache_cpu_only_ == cpu_only) {
    return cache_result_;
  }

  const auto memoize = [&](std::vector<std::int32_t> res) {
    cache_valid_ = true;
    cache_hist_len_ = history.size();
    cache_hist_last_ = hist_last;
    cache_cur_tok_ = current_token;
    cache_short_depth_ = short_depth;
    cache_long_depth_ = long_depth;
    cache_sampled_ = sampled;
    cache_cpu_only_ = cpu_only;
    cache_result_ = res;
    return res;
  };

  if (total_len >= kResumeMinMatch + short_depth + 1) {
    SyncIndex(history);

    const std::int32_t k0 = TokenAt(history, current_token, total_len - 3);
    const std::int32_t k1 = TokenAt(history, current_token, total_len - 2);
    const std::int32_t k2 = current_token;
    const Bucket& bucket =
        table_[Hash3(k0, k1, k2) & (kHashBuckets - 1)];

    const std::size_t std_min_match =
        sampled ? kMinMatchSampled : kMinMatchGreedy;
    std::size_t best_len = 0;
    std::size_t best_end = 0;
    bool best_is_resume = false;

    // Examine most-recent bucket slots first.
    for (std::size_t s = 0; s < kSlotsPerBucket; ++s) {
      const std::size_t slot =
          (bucket.next + kSlotsPerBucket - 1 - s) & (kSlotsPerBucket - 1);
      const std::size_t cand_end = bucket.ends[slot];
      if (cand_end < kKeyTokens || cand_end + short_depth > total_len - 1)
        continue;
      if (history[cand_end - 1] != k2 || history[cand_end - 2] != k1 ||
          history[cand_end - 3] != k0) {
        continue;
      }
      std::size_t len = 3;
      const std::size_t limit = std::min({kMaxMatch, cand_end, total_len});
      while (len < limit &&
             history[cand_end - 1 - len] ==
                 TokenAt(history, current_token, total_len - 1 - len)) {
        ++len;
      }

      const bool in_resume_window =
          has_resume_ &&
          cand_end + kResumeBack >= resume_source_pos_ &&
          cand_end <= resume_source_pos_ + kResumeWindow;
      const std::size_t required =
          in_resume_window ? kResumeMinMatch : std_min_match;
      if (len >= required &&
          (len > best_len || (len == best_len && cand_end > best_end))) {
        best_len = len;
        best_end = cand_end;
        best_is_resume = in_resume_window;
        if (best_len == kMaxMatch)
          break;
      }
    }

    if (best_len > 0) {
      const std::size_t desired =
          (best_len >= kLongMatch || best_is_resume) ? long_depth : short_depth;
      // Copy only from committed `history` (`best_end .. history.size()`).
      const std::size_t avail =
          best_end < history.size() ? (history.size() - best_end) : 0;
      const std::size_t take = std::min(desired, avail);
      if (take > 0) {
        out.assign(history.begin() + static_cast<std::ptrdiff_t>(best_end),
                   history.begin() +
                       static_cast<std::ptrdiff_t>(best_end + take));
        last_query_pos_ = total_len;
        last_source_end_ = best_end;
        last_proposed_len_ = take;
        return memoize(std::move(out));
      }
    }
  } else if (history.size() >= kKeyTokens) {
    SyncIndex(history);
  }

  // Fallback: OS-page-cached `.sngram` table (active as soon as total_len >= 3).
  if (ngram_table_ && ngram_table_->valid()) {
    if (cpu_only) {
      const std::uint16_t min_conf =
          sampled ? 44564U /* ~0.68 */ : 36044U /* ~0.55 */;
      out = ngram_table_->Lookup(history, current_token, short_depth, min_conf);
    } else {
      const std::uint16_t min_conf =
          sampled ? 55705U /* ~0.85 */ : 53739U /* ~0.82 */;
      auto hit =
          ngram_table_->Lookup(history, current_token, short_depth, min_conf);
      if (hit.size() >= std::min<std::size_t>(2, short_depth))
        out = std::move(hit);
    }
  }
  return memoize(std::move(out));
}

std::vector<std::int32_t> StrigidSessionLookup::DraftTail(
    std::span<const std::int32_t> history, std::int32_t current_token,
    std::span<const std::int32_t> mtp_drafts, std::size_t max_extra,
    bool sampled, bool session_only) {
  std::vector<std::int32_t> out;
  if (max_extra == 0 || mtp_drafts.empty())
    return out;
  const std::size_t virt_len = history.size() + 1 + mtp_drafts.size();
  if (virt_len < kKeyTokens)
    return out;

  SyncIndex(history);

  const auto virt_at = [&](std::size_t idx) noexcept -> std::int32_t {
    if (idx < history.size())
      return history[idx];
    if (idx == history.size())
      return current_token;
    return mtp_drafts[idx - history.size() - 1];
  };

  const std::int32_t k0 = virt_at(virt_len - 3);
  const std::int32_t k1 = virt_at(virt_len - 2);
  const std::int32_t k2 = virt_at(virt_len - 1);
  const Bucket& bucket =
      table_[Hash3(k0, k1, k2) & (kHashBuckets - 1)];

  std::size_t best_len = 0;
  std::size_t best_end = 0;
  for (std::size_t s = 0; s < kSlotsPerBucket; ++s) {
    const std::size_t slot =
        (bucket.next + kSlotsPerBucket - 1 - s) & (kSlotsPerBucket - 1);
    const std::size_t cand_end = bucket.ends[slot];
    if (cand_end < kKeyTokens || cand_end >= history.size())
      continue;
    if (history[cand_end - 1] != k2 || history[cand_end - 2] != k1 ||
        history[cand_end - 3] != k0) {
      continue;
    }
    std::size_t len = 3;
    const std::size_t limit = std::min({kMaxMatch, cand_end, virt_len});
    while (len < limit &&
           history[cand_end - 1 - len] == virt_at(virt_len - 1 - len)) {
      ++len;
    }
    const bool in_resume_window =
        has_resume_ &&
        cand_end + kResumeBack >= resume_source_pos_ &&
        cand_end <= resume_source_pos_ + kResumeWindow;
    const std::size_t required =
        in_resume_window ? kResumeMinMatch
                         : (sampled ? kMinMatchGreedy : std::size_t{5});
    if (len >= required &&
        (len > best_len || (len == best_len && cand_end > best_end))) {
      best_len = len;
      best_end = cand_end;
      if (best_len == kMaxMatch)
        break;
    }
  }

  if (best_len > 0 && best_end < history.size()) {
    const std::size_t take = std::min(max_extra, history.size() - best_end);
    out.assign(history.begin() + static_cast<std::ptrdiff_t>(best_end),
               history.begin() +
                   static_cast<std::ptrdiff_t>(best_end + take));
    return out;
  }

  if (!session_only && ngram_table_ && ngram_table_->valid()) {
    const std::size_t h_count = std::min<std::size_t>(3, virt_len - 1);
    std::int32_t tail_hist[3]{};
    for (std::size_t j = 0; j < h_count; ++j) {
      tail_hist[j] = virt_at(virt_len - 1 - h_count + j);
    }
    const std::uint16_t min_conf =
        sampled ? 49151U /* ~0.75 */ : 42598U /* ~0.65 */;
    out = ngram_table_->Lookup(
        std::span<const std::int32_t>(tail_hist, h_count),
        virt_at(virt_len - 1), max_extra, min_conf);
  }
  return out;
}

}  // namespace gufo::models::nemochonk::strigid
