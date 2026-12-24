// Exact IEEE-754 FP64 full-vocabulary NLL, entropy, top-1 agreement, and
// KL-divergence GPU reduction over unscreened NemoChonk logits.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::nemochonk::ppl {

struct PosEvalMetrics {
  double nll{0.0};
  double ref_nll{0.0};
  double entropy{0.0};
  double kl_ref_to_cur{0.0};
  double kl_cur_to_ref{0.0};
  double abs_dlogit_ref_top1{0.0};
  std::int32_t top1_id{0};
  std::int32_t ref_top1_id{0};
};

void ScoreVocabRowsHip(hipStream_t stream, const float* cur_logits,
                       const float* ref_logits, const std::int32_t* targets,
                       int rows, int vocab, PosEvalMetrics* out_dev);

}  // namespace gufo::models::nemochonk::ppl
