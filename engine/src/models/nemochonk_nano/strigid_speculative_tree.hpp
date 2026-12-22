#ifndef GUFO_MODELS_NEMOCHONK_NANO_STRIGID_SPECULATIVE_TREE_HPP_
#define GUFO_MODELS_NEMOCHONK_NANO_STRIGID_SPECULATIVE_TREE_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gufo::models::nemochonk::strigid {

inline constexpr int kMaxTreeRows = 8;

/// Portable 8-node speculative tree topology shared by host tree builders and
/// `hipk::TreeTopo` device kernels (`sizeof == 24`, passed by value).
///
/// When `linear != 0`, row `t` (`0..rows-1`) is a standard causal sequence with
/// `parent[t] = t - 1` and zero masking overhead.
/// When `linear == 0`:
///   - `parent[t]` (`0 <= parent[t] < t` for `t > 0`) names the row whose
///     post-token GDP state and conv history row `t` continues from (`snap`).
///   - `anc_mask[t]` has bit `u` (`0 <= u <= t`) set iff row `u` lies on the
///     path from the root to row `t` (inclusive), so key `pos0 + u` (`u >= 0`)
///     is masked for row `t` iff `((anc_mask[t] >> u) & 1u) == 0u`.
///   - Multi-root sibling passes (such as batched step-1 MTP drafting of
///     `[d0, d0_alt]` at `mpos0 + 1` and `mpos0 + 2` sharing parent `mpos0`)
///     set `anc_mask[0] = 0x01`, `anc_mask[1] = 0x02` (`linear = 0`) so row 1
///     masks `pos0 + 0` while attending to all `< pos0`.
struct StrigidTreeTopo {
  std::uint8_t parent[kMaxTreeRows]{0, 0, 1, 2, 3, 4, 5, 6};
  std::uint8_t anc_mask[kMaxTreeRows]{0x01, 0x03, 0x07, 0x0F,
                                      0x1F, 0x3F, 0x7F, 0xFF};
  std::uint8_t linear{1};
  std::uint8_t pad[7]{};
};
static_assert(sizeof(StrigidTreeTopo) == 24);

/// Builds a two-sibling root topology (`rows == 2`) where row 0 and row 1
/// share the external parent at `pos0 - 1` and do not attend to each other.
[[nodiscard]] constexpr StrigidTreeTopo MakeSiblingPairTopo() noexcept {
  StrigidTreeTopo t{};
  t.parent[0] = 0;
  t.parent[1] = 0;
  t.anc_mask[0] = 0x01;
  t.anc_mask[1] = 0x02;
  t.linear = 0;
  return t;
}

/// Host reference of device `TreeMasked` for unit tests.
[[nodiscard]] constexpr bool IsTreeKeyMasked(const StrigidTreeTopo& topo, int t,
                                             int pos0, int key) noexcept {
  if (topo.linear != 0 || key < pos0)
    return false;
  const int rel = key - pos0;
  return rel >= kMaxTreeRows || ((topo.anc_mask[t] >> rel) & 1u) == 0u;
}

/// Softmax probabilities of the top-`n` logits in a `k`-element shortlist slice.
inline void TopProbsFromLogits(const float* lg, int k, float* probs_out,
                               int n_out) noexcept {
  for (int i = 0; i < n_out; ++i)
    probs_out[i] = 0.0F;
  if (k <= 0 || n_out <= 0 || !std::isfinite(lg[0]))
    return;
  float mx = lg[0];
  for (int i = 1; i < k; ++i) {
    if (std::isfinite(lg[i]))
      mx = std::max(mx, lg[i]);
  }
  double sum = 0.0;
  for (int i = 0; i < k; ++i) {
    if (std::isfinite(lg[i]))
      sum += std::exp(static_cast<double>(lg[i] - mx));
  }
  if (!(sum > 0.0) || !std::isfinite(sum))
    return;
  const int lim = std::min(k, n_out);
  for (int i = 0; i < lim; ++i) {
    probs_out[i] = std::isfinite(lg[i])
                       ? static_cast<float>(
                             std::exp(static_cast<double>(lg[i] - mx)) / sum)
                       : 0.0F;
  }
}

struct HybridDraftInputs {
  std::int32_t root_token{0};
  int max_rows{kMaxTreeRows};  // clamped to [1, kMaxTreeRows]
  std::size_t vocab_size{262144};
  // Step 0 (`root_token` -> top candidates):
  const std::int32_t* ids0{nullptr};
  const float* lg0{nullptr};
  int k0{0};
  // Step 1a (`ids0[0]` -> top candidates):
  const std::int32_t* ids1a{nullptr};
  const float* lg1a{nullptr};
  int k1a{0};
  // Step 1b (`ids0[1]` -> top candidates via SignScoresChunkTopPair):
  const std::int32_t* ids1b{nullptr};
  const float* lg1b{nullptr};
  int k1b{0};
  // Step 2 (`ids1a[0]` -> top candidates):
  const std::int32_t* ids2{nullptr};
  const float* lg2{nullptr};
  int k2{0};
  // Optional zero-GPU-cost CPU continuation tokens extending `[root, d0, d1, d2]`
  // (or `[root, d0, d1]` when `tail_from_d1` is true).
  std::span<const std::int32_t> lookup_tail{};
  bool tail_from_session{false};
  bool tail_from_d1{false};
  // Margin thresholds calibrated to gfx1151 MXFP4 MoE bandwidth:
  //   - Seats 1..3 (`rows <= 4`) stay inside `GemvQ8<4>` / `MoeGroup<4>`
  //     and take the highest-EV candidates unconditionally.
  //   - Seat 4 (`rows == 5`, transitioning `GemvQ8<4>` -> `GemvQ8<8>`) requires
  //     marginal expected acceptance >= `seat4_min_ev` (~0.20 tokens).
  //   - Seats 5..7 (`rows == 6..8`, already in `GemvQ8<8>`) require marginal
  //     expected acceptance >= `extra_seat_min_ev` (~0.16 tokens).
  float seat4_min_ev{0.20F};
  float extra_seat_min_ev{0.16F};
};

struct HybridTreePlan {
  int rows{1};
  std::array<std::int32_t, kMaxTreeRows> tokens{};
  StrigidTreeTopo topo{};
};

/// Constructs an EV-gated 1..8-row speculative verification tree in valid
/// topological order (`parent[t] < t` for all `t > 0`), skipping stop-token
/// draft seats (whose parent row already emits the stop token directly).
template<typename StopPred>
[[nodiscard]] inline HybridTreePlan BuildHybridGreedyTree(
    const HybridDraftInputs& in, StopPred is_stop) {
  HybridTreePlan plan{};
  const int cap = std::clamp(in.max_rows, 1, kMaxTreeRows);
  plan.rows = 1;
  plan.tokens[0] = in.root_token;
  plan.topo.parent[0] = 0;
  plan.topo.anc_mask[0] = 0x01;
  plan.topo.linear = 1;
  if (cap <= 1 || in.ids0 == nullptr || in.lg0 == nullptr || in.k0 <= 0)
    return plan;

  const auto valid_nonstop = [&](std::int32_t tok) {
    return tok >= 0 && static_cast<std::size_t>(tok) < in.vocab_size &&
           !is_stop(tok);
  };
  const auto has_child = [&](int parent, std::int32_t tok) {
    for (int r = 1; r < plan.rows; ++r) {
      if (plan.topo.parent[r] == static_cast<std::uint8_t>(parent) &&
          plan.tokens[static_cast<std::size_t>(r)] == tok)
        return true;
    }
    return false;
  };
  const auto add_node = [&](int parent, std::int32_t tok) -> int {
    if (plan.rows >= cap || parent < 0 || parent >= plan.rows ||
        !valid_nonstop(tok) || has_child(parent, tok))
      return -1;
    const int idx = plan.rows++;
    plan.tokens[static_cast<std::size_t>(idx)] = tok;
    plan.topo.parent[idx] = static_cast<std::uint8_t>(parent);
    plan.topo.anc_mask[idx] = static_cast<std::uint8_t>(
        plan.topo.anc_mask[parent] | (1u << static_cast<unsigned>(idx)));
    if (parent != idx - 1)
      plan.topo.linear = 0;
    return idx;
  };

  float p0[3]{}, p1a[3]{}, p1b[2]{}, p2[3]{};
  TopProbsFromLogits(in.lg0, in.k0, p0, 3);
  if (in.ids1a != nullptr && in.lg1a != nullptr && in.k1a > 0)
    TopProbsFromLogits(in.lg1a, in.k1a, p1a, 3);
  if (in.ids1b != nullptr && in.lg1b != nullptr && in.k1b > 0)
    TopProbsFromLogits(in.lg1b, in.k1b, p1b, 2);
  if (in.ids2 != nullptr && in.lg2 != nullptr && in.k2 > 0)
    TopProbsFromLogits(in.lg2, in.k2, p2, 3);

  // Seat 1: primary depth-1 draft `d0` (or `d0_alt` if `d0` is an EOS/stop
  // token, since `best[0] == EOS` stops generation from row 0 without needing
  // a child row for EOS).
  int s_d0 = -1;
  int s_d0_alt = -1;
  float ev_d0 = 0.0F;
  if (valid_nonstop(in.ids0[0])) {
    s_d0 = add_node(0, in.ids0[0]);
    ev_d0 = p0[0];
  } else if (in.k0 >= 2 && valid_nonstop(in.ids0[1])) {
    // `ids0[0]` was stop; `ids0[1]` (whose continuation is `ids1b`!) becomes
    // seat 1 so we don't waste seat 1 on an uncommittable stop token.
    s_d0_alt = add_node(0, in.ids0[1]);
  }
  if (plan.rows == 1)
    return plan;

  // Candidate pool: we repeatedly pick the highest-EV available candidate whose
  // parent is already seated in `plan`, ensuring topological order (`parent < t`)
  // and allowing strong multi-step branches (`d0_alt -> d0_alt_1`) or spine
  // extensions (`d1 -> d2 -> lookup_tail`) to compete fairly by expected gain.
  enum class CandKind : std::uint8_t {
    kD1 = 0,
    kD0Alt = 1,
    kD2 = 2,
    kD1Alt = 3,
    kD0Alt1 = 4,
    kD2Alt = 5,
    kD0Alt2 = 6,
    kTail0 = 7,
    kTail1 = 8,
    kTail2 = 9,
    kTail3 = 10,
    kTail4 = 11,
  };

  int s_d1 = -1;
  int s_d2 = -1;
  int s_tail[5]{-1, -1, -1, -1, -1};
  bool used[12]{};
  if (s_d0_alt >= 0)
    used[static_cast<int>(CandKind::kD0Alt)] = true;

  const float ev_d1 = (s_d0 >= 0) ? (ev_d0 * p1a[0]) : 0.0F;
  const float ev_d2 = ev_d1 * p2[0];
  const float tail_base = in.tail_from_d1 ? ev_d1 : ev_d2;
  const float tail_decay = in.tail_from_session ? 0.84F : 0.66F;

  while (plan.rows < cap) {
    const float min_ev =
        plan.rows < 4 ? 0.005F
                      : (plan.rows == 4 ? in.seat4_min_ev : in.extra_seat_min_ev);
    int best_k = -1;
    int best_parent = -1;
    std::int32_t best_tok = -1;
    float best_ev = -1.0F;

    const auto consider = [&](CandKind kind, int parent, std::int32_t tok,
                              float ev) {
      const int k = static_cast<int>(kind);
      if (used[k] || parent < 0 || ev < min_ev || !valid_nonstop(tok) ||
          has_child(parent, tok))
        return;
      if (ev > best_ev) {
        best_ev = ev;
        best_k = k;
        best_parent = parent;
        best_tok = tok;
      }
    };

    if (s_d0 >= 0 && in.ids1a != nullptr && in.k1a >= 1)
      consider(CandKind::kD1, s_d0, in.ids1a[0], ev_d1);
    if (in.k0 >= 2)
      consider(CandKind::kD0Alt, 0, in.ids0[1], p0[1]);
    if (s_d1 >= 0 && in.ids2 != nullptr && in.k2 >= 1)
      consider(CandKind::kD2, s_d1, in.ids2[0], ev_d2);
    if (s_d0 >= 0 && in.ids1a != nullptr && in.k1a >= 2)
      consider(CandKind::kD1Alt, s_d0, in.ids1a[1], ev_d0 * p1a[1]);
    if (s_d0_alt >= 0 && in.ids1b != nullptr && in.k1b >= 1) {
      const float base_alt = (s_d0 < 0) ? p0[1] : p0[1];
      consider(CandKind::kD0Alt1, s_d0_alt, in.ids1b[0], base_alt * p1b[0]);
    }
    if (s_d1 >= 0 && in.ids2 != nullptr && in.k2 >= 2)
      consider(CandKind::kD2Alt, s_d1, in.ids2[1], ev_d1 * p2[1]);
    if (in.k0 >= 3)
      consider(CandKind::kD0Alt2, 0, in.ids0[2], p0[2]);

    // Zero-GPU-cost CPU lookup / `.sngram` continuation along the spine:
    const int tail_anchor = in.tail_from_d1 ? s_d1 : s_d2;
    if (tail_anchor >= 0 && !in.lookup_tail.empty()) {
      float tev =
          in.tail_from_session ? std::max(tail_base, 0.36F) * tail_decay
                               : tail_base * tail_decay;
      const std::size_t n_tail = std::min<std::size_t>(5, in.lookup_tail.size());
      for (std::size_t ti = 0; ti < n_tail; ++ti) {
        const int p_seat = (ti == 0) ? tail_anchor : s_tail[ti - 1];
        consider(static_cast<CandKind>(static_cast<int>(CandKind::kTail0) +
                                       static_cast<int>(ti)),
                 p_seat, in.lookup_tail[ti], tev);
        tev *= tail_decay;
      }
    }

    if (best_k < 0)
      break;
    used[best_k] = true;
    const int seat = add_node(best_parent, best_tok);
    if (seat < 0)
      break;
    switch (static_cast<CandKind>(best_k)) {
      case CandKind::kD1:
        s_d1 = seat;
        break;
      case CandKind::kD0Alt:
        s_d0_alt = seat;
        break;
      case CandKind::kD2:
        s_d2 = seat;
        break;
      case CandKind::kTail0:
        s_tail[0] = seat;
        break;
      case CandKind::kTail1:
        s_tail[1] = seat;
        break;
      case CandKind::kTail2:
        s_tail[2] = seat;
        break;
      case CandKind::kTail3:
        s_tail[3] = seat;
        break;
      case CandKind::kTail4:
        s_tail[4] = seat;
        break;
      default:
        break;
    }
  }

  return plan;
}

/// Walks a verified greedy tree from root `0`, matching `predictions[cur]`
/// against all children `r` with `topo.parent[r] == cur` in seat order.
/// Returns the strictly increasing root-to-frontier row indices
/// `path = [0, r1, ..., r_{keep-1}]` (`1 <= path.size() <= rows`).
template<typename MatchChildFn>
[[nodiscard]] inline std::vector<int> WalkAcceptedGreedyTree(
    const HybridTreePlan& plan, MatchChildFn match_child) {
  std::vector<int> path;
  path.reserve(static_cast<std::size_t>(plan.rows));
  int cur = 0;
  path.push_back(0);
  while (true) {
    int next = -1;
    for (int r = cur + 1; r < plan.rows; ++r) {
      if (plan.topo.parent[r] == static_cast<std::uint8_t>(cur) &&
          match_child(cur, r, plan.tokens[static_cast<std::size_t>(r)])) {
        next = r;
        break;
      }
    }
    if (next < 0)
      break;
    path.push_back(next);
    cur = next;
  }
  return path;
}

struct SlotMove {
  int src{0};
  int dst{0};
};

/// Groups `(src = path[i], dst = i)` slot compaction moves (`src > dst`) into
/// minimal parallel waves so no wave writes to a `dst` slot that an earlier
/// move in the SAME wave reads from `src` (eliminating GPU `CopyRegions`
/// read-after-write hazards on paths such as `[0, 2, 3]`).
[[nodiscard]] inline std::vector<std::vector<SlotMove>> PlanHazardFreeCompaction(
    std::span<const int> accepted_rows) {
  std::vector<std::vector<SlotMove>> waves;
  std::uint32_t active_srcs_mask = 0u;
  for (std::size_t i = 1; i < accepted_rows.size(); ++i) {
    const int dst = static_cast<int>(i);
    const int src = accepted_rows[i];
    if (src == dst)
      continue;
    if (waves.empty() ||
        (active_srcs_mask & (1u << static_cast<unsigned>(dst))) != 0u) {
      waves.emplace_back();
      active_srcs_mask = 0u;
    }
    waves.back().push_back({.src = src, .dst = dst});
    active_srcs_mask |= (1u << static_cast<unsigned>(src));
  }
  return waves;
}

/// Sound mathematical certificate that a `ScreenHead` compact survivor row
/// (`vals`, where every dropped token in `[0..vocab_size)` had exact logit
/// strictly below `upper_cut`) yields the EXACT same post-filter (`top_k` ->
/// `top_p` -> `min_p`, `min_keep <= 1`, no penalties) probability distribution
/// as the full `vocab_size`-element logit row.
///
/// Whenever this returns `false` (rare edge case where dropped tail mass could
/// straddle the `top_p` cumulative threshold or enter `top_k`), the caller
/// recomputes that single row with `GemvQ8` for 0-ULP exactness.
[[nodiscard]] inline bool ProveCompactSampledRowExact(
    std::span<const float> vals, float upper_cut, std::size_t vocab_size,
    float temperature, int top_k, float top_p, float min_p,
    int min_keep) noexcept {
  if (vals.empty() || !(temperature > 0.0F) || !std::isfinite(temperature) ||
      !std::isfinite(upper_cut) || min_keep > 1 || vocab_size == 0)
    return false;
  if (vals.size() >= vocab_size)
    return true;

  // Widen `upper_cut` slightly for float bound slack: every dropped token is
  // strictly below `tcut`.
  const double tcut =
      static_cast<double>(upper_cut) +
      1e-3 * (1.0 + std::fabs(static_cast<double>(upper_cut)));
  const double temp = static_cast<double>(temperature);

  double vmax = -INFINITY;
  std::size_t n_proven = 0;
  for (const float v : vals) {
    if (!std::isfinite(v))
      return false;
    const double dv = static_cast<double>(v);
    if (dv > vmax)
      vmax = dv;
    if (dv >= tcut)
      ++n_proven;
  }
  if (!std::isfinite(vmax) || n_proven == 0)
    return false;

  // 1. Pure `min_p` (with optional `top_k`, `top_p >= 1.0`): `top_k` and
  //    `min_p` commute, and `min_p` eliminates every token `< vmax + T ln(min_p)`.
  if (top_p >= 1.0F) {
    if (min_p > 0.0F) {
      const double min_p_thresh =
          vmax + temp * std::log(static_cast<double>(min_p));
      if (tcut < min_p_thresh)
        return true;
    }
    if (top_k > 0 && n_proven >= static_cast<std::size_t>(top_k))
      return true;
    return false;
  }

  // 2. `top_p < 1.0` with `top_k > 0`: if at least `top_k` survivors are
  //    proven `>= tcut`, then `vals` contains the exact global top-`top_k`
  //    tokens, so `apply_top_k` truncates `vals` to the exact same `top_k`
  //    list before `apply_top_p` and `apply_min_p` run!
  if (top_k > 0 && n_proven >= static_cast<std::size_t>(top_k))
    return true;

  // 3. `top_p < 1.0` when `< top_k` tokens (or `top_k == 0`) lie above `tcut`:
  //    On both the compact row and the full row, the top `pool_cap` tokens
  //    match `sorted[0..n_proven)` on the first `min(n_proven, pool_cap)`
  //    entries, and the remaining `pool_cap - min(n_proven, pool_cap)` entries
  //    all have logit `< tcut`.
  std::vector<double> sorted;
  sorted.reserve(vals.size());
  for (const float v : vals)
    sorted.push_back(static_cast<double>(v));
  std::sort(sorted.begin(), sorted.end(), std::greater<double>());
  const std::size_t pool_cap =
      top_k > 0 ? std::min<std::size_t>(static_cast<std::size_t>(top_k),
                                        vocab_size)
                : vocab_size;
  const std::size_t proven_in_pool = std::min(n_proven, pool_cap);
  double sum_proven = 0.0;
  for (std::size_t i = 0; i < proven_in_pool; ++i)
    sum_proven += std::exp((sorted[i] - vmax) / temp);
  const std::size_t missing_in_pool = pool_cap - proven_in_pool;
  const double max_tail_mass =
      static_cast<double>(missing_in_pool) * std::exp((tcut - vmax) / temp);
  // Both `sum_compact` and `sum_full` lie inside `[sum_proven, sum_proven + max_tail_mass]`!
  const double thresh_lo = static_cast<double>(top_p) * sum_proven;
  const double thresh_hi =
      static_cast<double>(top_p) * (sum_proven + max_tail_mass);

  auto keep_for = [&](double target) -> std::size_t {
    double cum = 0.0;
    for (std::size_t i = 0; i < proven_in_pool; ++i) {
      cum += std::exp((sorted[i] - vmax) / temp);
      if (cum >= target)
        return i + 1;
    }
    return proven_in_pool + 1;  // spills past proven prefix
  };
  const std::size_t k_lo = keep_for(thresh_lo);
  const std::size_t k_hi = keep_for(thresh_hi);
  // Safety slack of 1e-6 around `thresh_lo` / `thresh_hi` for FP64 summation order:
  if (k_lo == k_hi && k_hi <= proven_in_pool &&
      keep_for(thresh_lo * (1.0 - 1e-6)) == k_hi &&
      keep_for(thresh_hi * (1.0 + 1e-6)) == k_hi) {
    return true;
  }
  return false;
}

}  // namespace gufo::models::nemochonk::strigid

#endif  // GUFO_MODELS_NEMOCHONK_NANO_STRIGID_SPECULATIVE_TREE_HPP_
