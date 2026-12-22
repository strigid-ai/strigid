// The screened output head of greedy verification: a Q4 copy of the Q8
// head bounds every logit, and only the rows that can be a row's maximum are
// computed with the Q8 head, in the arithmetic of GemvQ8. Every other logit
// is -inf, so a screened row's argmax (lowest index on ties) and the logits
// of its candidates are those of the full head.
//
// Bound: the Q4 copy w4 of a row w8 satisfies |w8.x - w4.x| <= |w8 - w4| |x|
// (Cauchy-Schwarz); each row stores c >= |w8 - w4| plus a margin for the
// float rounding of both dot products (relative to |w| |x|). The threshold
// is the exact logit of each shard's best screened row (a logit of the row,
// so at most its maximum): a row whose screened value plus c |x| stays below
// it cannot win, and only the others are computed exactly.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace gufo::models::nemochonk::hipk {

/// Q4 copy of a Q8 matrix: per row k / 2 nibble bytes (byte j holds values
/// 2 j (low) and 2 j + 1, each q + 8 for q in [-8, 7]), a scale per 32
/// values, and each row's bound coefficient.
struct ScreenMatrix {
  const std::uint8_t* qs{nullptr};  // [n][k / 2]
  const __half* d{nullptr};         // [n][k / 32]
  const float* c{nullptr};          // [n]
  int n{0};
  int k{0};
};

/// Device bytes of the screen of an n x k matrix.
[[nodiscard]] std::size_t ScreenBytes(int n, int k);

/// The screen of `src` into qs, d and c (ScreenBytes laid out by the caller).
void BuildScreen(hipStream_t s, const Q8Matrix& src, std::uint8_t* qs,
                 __half* d, float* c);

/// Maximum rows ScreenHead screens in a single pass (matches kMaxBatchRows).
inline constexpr int kMaxScreenRows = 16;

/// Scratch of ScreenHead for up to `rows` rows of an n-row head.
[[nodiscard]] std::size_t ScreenScratchBytes(int n, int rows);

/// Device pointers inside `scratch` populated by the last `ScreenHead` call:
/// `*count_dev` holds total surviving `(row * n + vocab_id)` entries across
/// all `rows`, `list_dev[0..count)` holds their encoded indices,
/// `vals_dev[0..count)` holds their exact Q8 logits, and optional `lmax_dev`
/// points to `lmax[0..kMaxScreenRows)` (ordered keys of each row's exact lower
/// bound threshold; `lmax[0..16)` sits immediately before `count` in memory).
void ScreenScratchView(const void* scratch, int n, const int** count_dev,
                       const std::int32_t** list_dev,
                       const float** vals_dev,
                       const std::uint32_t** lmax_dev = nullptr) noexcept;

/// Decodes an ordered unsigned key from `ScreenScratchView`'s `lmax_dev` back
/// into its IEEE-754 float threshold.
[[nodiscard]] inline float ScreenUnkey(std::uint32_t k) noexcept {
  const std::uint32_t u = (k & 0x80000000u) != 0u ? (k & 0x7FFFFFFFu) : ~k;
  float f = 0.0f;
  __builtin_memcpy(&f, &u, sizeof(f));
  return f;
}

/// logits[t][0..n) for t < rows (row stride ldy): the screened head of rows
/// x[t] (stride ldx) against the Q8 head `w` (same n, k) and its screen.
/// `margin` (<= 0) widens the candidates to every row that can come within
/// it of the row's maximum (0: those that can be the maximum).
void ScreenHead(hipStream_t s, const Q8Matrix& w, const ScreenMatrix& screen,
                const float* x, int ldx, float* logits, int ldy, int rows,
                void* scratch, float margin);

}  // namespace gufo::models::nemochonk::hipk
