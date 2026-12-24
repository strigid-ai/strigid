// Exact FP64 full-vocabulary NLL, entropy, top-1, and KL(P_ref || P_cur)
// reduction kernel (1 workgroup of 256 threads per token position).
#include "src/models/nemochonk_nano/tests/oracle/nemochonk_ppl_kernels.hpp"

#include <cmath>

namespace gufo::models::nemochonk::ppl {

namespace {

constexpr int kBlockThreads = 256;

__device__ inline bool BetterPick(float val_a, int id_a, float val_b,
                                  int id_b) {
  return (val_a > val_b) || (val_a == val_b && id_a < id_b);
}

__global__ __launch_bounds__(kBlockThreads) void ScoreVocabRowsKernel(
    const float* __restrict__ cur_logits,
    const float* __restrict__ ref_logits,
    const std::int32_t* __restrict__ targets, int rows, int vocab,
    PosEvalMetrics* __restrict__ out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows)
    return;

  const int tid = static_cast<int>(threadIdx.x);
  const bool has_ref = (ref_logits != nullptr);
  const float* __restrict__ q =
      cur_logits + static_cast<std::size_t>(row) * vocab;
  const float* __restrict__ p =
      has_ref ? (ref_logits + static_cast<std::size_t>(row) * vocab) : nullptr;

  __shared__ float s_val_q[kBlockThreads];
  __shared__ int s_id_q[kBlockThreads];
  __shared__ float s_val_p[kBlockThreads];
  __shared__ int s_id_p[kBlockThreads];
  __shared__ double s_acc0[kBlockThreads];
  __shared__ double s_acc1[kBlockThreads];
  __shared__ double s_acc2[kBlockThreads];

  float loc_max_q = -INFINITY;
  int loc_id_q = 0;
  float loc_max_p = -INFINITY;
  int loc_id_p = 0;

  for (int v = tid; v < vocab; v += kBlockThreads) {
    const float qv = q[v];
    if (BetterPick(qv, v, loc_max_q, loc_id_q)) {
      loc_max_q = qv;
      loc_id_q = v;
    }
    if (has_ref) {
      const float pv = p[v];
      if (BetterPick(pv, v, loc_max_p, loc_id_p)) {
        loc_max_p = pv;
        loc_id_p = v;
      }
    }
  }

  s_val_q[tid] = loc_max_q;
  s_id_q[tid] = loc_id_q;
  if (has_ref) {
    s_val_p[tid] = loc_max_p;
    s_id_p[tid] = loc_id_p;
  }
  __syncthreads();

  for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      if (BetterPick(s_val_q[tid + stride], s_id_q[tid + stride], s_val_q[tid],
                     s_id_q[tid])) {
        s_val_q[tid] = s_val_q[tid + stride];
        s_id_q[tid] = s_id_q[tid + stride];
      }
      if (has_ref && BetterPick(s_val_p[tid + stride], s_id_p[tid + stride],
                                s_val_p[tid], s_id_p[tid])) {
        s_val_p[tid] = s_val_p[tid + stride];
        s_id_p[tid] = s_id_p[tid + stride];
      }
    }
    __syncthreads();
  }

  const double max_q = static_cast<double>(s_val_q[0]);
  const int best_q = s_id_q[0];
  const double max_p = has_ref ? static_cast<double>(s_val_p[0]) : 0.0;
  const int best_p = has_ref ? s_id_p[0] : best_q;

  double sum_exp_q = 0.0;
  double sum_exp_p = 0.0;
  for (int v = tid; v < vocab; v += kBlockThreads) {
    sum_exp_q += ::exp(static_cast<double>(q[v]) - max_q);
    if (has_ref)
      sum_exp_p += ::exp(static_cast<double>(p[v]) - max_p);
  }
  s_acc0[tid] = sum_exp_q;
  s_acc1[tid] = sum_exp_p;
  __syncthreads();

  for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_acc0[tid] += s_acc0[tid + stride];
      if (has_ref)
        s_acc1[tid] += s_acc1[tid + stride];
    }
    __syncthreads();
  }

  const double lse_q = max_q + ::log(s_acc0[0]);
  const double lse_p = has_ref ? (max_p + ::log(s_acc1[0])) : 0.0;

  double ent_q = 0.0;
  double kl_pq = 0.0;
  double kl_qp = 0.0;
  for (int v = tid; v < vocab; v += kBlockThreads) {
    const double lq = static_cast<double>(q[v]) - lse_q;
    const double pq = ::exp(lq);
    ent_q -= pq * lq;
    if (has_ref) {
      const double lp = static_cast<double>(p[v]) - lse_p;
      const double pp = ::exp(lp);
      kl_pq += pp * (lp - lq);
      kl_qp += pq * (lq - lp);
    }
  }
  s_acc0[tid] = ent_q;
  s_acc1[tid] = kl_pq;
  s_acc2[tid] = kl_qp;
  __syncthreads();

  for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_acc0[tid] += s_acc0[tid + stride];
      if (has_ref) {
        s_acc1[tid] += s_acc1[tid + stride];
        s_acc2[tid] += s_acc2[tid + stride];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    const int target = targets[row];
    PosEvalMetrics m{};
    m.nll = lse_q - static_cast<double>(q[target]);
    m.ref_nll = has_ref ? (lse_p - static_cast<double>(p[target])) : 0.0;
    m.entropy = s_acc0[0];
    m.kl_ref_to_cur = has_ref ? (s_acc1[0] > 0.0 ? s_acc1[0] : 0.0) : 0.0;
    m.kl_cur_to_ref = has_ref ? (s_acc2[0] > 0.0 ? s_acc2[0] : 0.0) : 0.0;
    m.abs_dlogit_ref_top1 =
        has_ref
            ? ::fabs(static_cast<double>(p[best_p]) -
                     static_cast<double>(q[best_p]))
            : 0.0;
    m.top1_id = best_q;
    m.ref_top1_id = best_p;
    out[row] = m;
  }
}

}  // namespace

void ScoreVocabRowsHip(hipStream_t stream, const float* cur_logits,
                       const float* ref_logits, const std::int32_t* targets,
                       int rows, int vocab, PosEvalMetrics* out_dev) {
  if (rows <= 0)
    return;
  ScoreVocabRowsKernel<<<dim3(rows), dim3(kBlockThreads), 0, stream>>>(
      cur_logits, ref_logits, targets, rows, vocab, out_dev);
}

}  // namespace gufo::models::nemochonk::ppl
