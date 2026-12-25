// Paired pure-autoregressive (AR) Perplexity (PPL) and exact 262,144-vocab
// FP64 KL-divergence evaluator for NemoChonk-Nano-95B on Strix Halo (gfx1151).
//
// Loads ONLY the 40-layer trunk (`mtp_model = {}`), leaving `has_mtp() == false`
// and `ScreenHead` unallocated so every evaluated position produces full,
// unscreened 262,144-wide float32 logits.
//
// Modes:
//   --mode decode   (default) Step-by-step single-token AR decode via
//                   `Engine::DecodeBatch(..., screen=std::nullopt)` across up
//                   to 8 independent chunks in parallel (verified bit-identical
//                   to serial 1-token `Engine::Decode`).
//   --mode prefill  Causal chunk teacher-forcing via `Engine::PrefillRows`.

#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/tests/oracle/nemochonk_ppl_kernels.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"

namespace {

using namespace gufo::models::nemochonk;
using ppl::PosEvalMetrics;

struct RefHeader {
  char magic[8];  // "STRGPPL1"
  std::uint32_t mode;
  std::uint32_t batch;
  std::uint32_t n_chunks;
  std::uint32_t chunk_len;
  std::uint32_t vocab;
  std::uint32_t bos_per_chunk;
};
static_assert(sizeof(RefHeader) == 32);

void HipCheck(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error (%s): %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

void WriteFull(int fd, const void* buf, std::size_t bytes) {
  const auto* p = static_cast<const char*>(buf);
  std::size_t done = 0;
  while (done < bytes) {
    const ssize_t n = ::write(fd, p + done, bytes - done);
    if (n <= 0) {
      std::perror("write ref logits");
      std::exit(1);
    }
    done += static_cast<std::size_t>(n);
  }
}

void ReadFull(int fd, void* buf, std::size_t bytes) {
  auto* p = static_cast<char*>(buf);
  std::size_t done = 0;
  while (done < bytes) {
    const ssize_t n = ::read(fd, p + done, bytes - done);
    if (n <= 0) {
      std::fprintf(stderr, "unexpected EOF or error reading ref logits\n");
      std::exit(1);
    }
    done += static_cast<std::size_t>(n);
  }
}

bool ReadFileBytes(const std::string& path, std::string* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

double PercentileSorted(const std::vector<double>& sorted, double pct) {
  if (sorted.empty())
    return 0.0;
  const double idx = (pct / 100.0) * static_cast<double>(sorted.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
  const std::size_t hi = std::min(sorted.size() - 1, lo + 1);
  const double frac = idx - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

struct WindowSummary {
  std::string name;
  int start_step{0};
  std::size_t positions{0};
  double mean_nll{0.0};
  double ppl{0.0};
  double mean_entropy{0.0};
  double target_top1_acc{0.0};
  bool has_ref{false};
  double ref_mean_nll{0.0};
  double ref_ppl{0.0};
  double delta_nll_mean{0.0};
  double delta_nll_chunk_se{0.0};
  double delta_ppl_abs{0.0};
  double delta_ppl_pct{0.0};
  double kl_mean{0.0}, kl_std{0.0}, kl_p50{0.0}, kl_p90{0.0}, kl_p95{0.0},
      kl_p99{0.0}, kl_p999{0.0}, kl_max{0.0};
  double rev_kl_mean{0.0}, rev_kl_p99{0.0}, rev_kl_max{0.0};
  std::size_t top1_agree_count{0};
  double top1_agree_rate{0.0};
  double ref_target_top1_acc{0.0};
  double mean_abs_dlogit_ref_top1{0.0};
};

WindowSummary SummarizeWindow(const std::string& name, int start_step,
                              int steps_per_chunk, int n_chunks,
                              const std::vector<PosEvalMetrics>& metrics,
                              const std::vector<std::int32_t>& targets,
                              bool has_ref) {
  WindowSummary w;
  w.name = name;
  w.start_step = start_step;
  w.has_ref = has_ref;

  double sum_nll = 0.0, sum_ref_nll = 0.0, sum_ent = 0.0;
  double sum_kl = 0.0, sum_kl_sq = 0.0, sum_rkl = 0.0, sum_dlog = 0.0;
  std::size_t hit_cur = 0, hit_ref = 0, agree = 0, count = 0;
  std::vector<double> kls, rkls, chunk_dnll;
  if (has_ref) {
    const std::size_t cap =
        static_cast<std::size_t>(n_chunks) * (steps_per_chunk - start_step);
    kls.reserve(cap);
    rkls.reserve(cap);
    chunk_dnll.reserve(static_cast<std::size_t>(n_chunks));
  }

  for (int c = 0; c < n_chunks; ++c) {
    double c_dnll = 0.0;
    int c_cnt = 0;
    for (int t = start_step; t < steps_per_chunk; ++t) {
      const std::size_t idx =
          static_cast<std::size_t>(c) * steps_per_chunk + t;
      const PosEvalMetrics& m = metrics[idx];
      const std::int32_t tgt = targets[idx];
      sum_nll += m.nll;
      sum_ent += m.entropy;
      if (m.top1_id == tgt)
        ++hit_cur;
      if (has_ref) {
        sum_ref_nll += m.ref_nll;
        c_dnll += (m.nll - m.ref_nll);
        ++c_cnt;
        sum_kl += m.kl_ref_to_cur;
        sum_kl_sq += m.kl_ref_to_cur * m.kl_ref_to_cur;
        sum_rkl += m.kl_cur_to_ref;
        sum_dlog += m.abs_dlogit_ref_top1;
        kls.push_back(m.kl_ref_to_cur);
        rkls.push_back(m.kl_cur_to_ref);
        if (m.top1_id == m.ref_top1_id)
          ++agree;
        if (m.ref_top1_id == tgt)
          ++hit_ref;
      }
      ++count;
    }
    if (has_ref && c_cnt > 0)
      chunk_dnll.push_back(c_dnll / static_cast<double>(c_cnt));
  }

  w.positions = count;
  if (count == 0)
    return w;
  const double inv = 1.0 / static_cast<double>(count);
  w.mean_nll = sum_nll * inv;
  w.ppl = std::exp(w.mean_nll);
  w.mean_entropy = sum_ent * inv;
  w.target_top1_acc = static_cast<double>(hit_cur) * inv;

  if (has_ref) {
    w.ref_mean_nll = sum_ref_nll * inv;
    w.ref_ppl = std::exp(w.ref_mean_nll);
    w.delta_nll_mean = w.mean_nll - w.ref_mean_nll;
    w.delta_ppl_abs = w.ppl - w.ref_ppl;
    w.delta_ppl_pct = 100.0 * w.delta_ppl_abs / w.ref_ppl;
    if (chunk_dnll.size() > 1) {
      double m = 0.0;
      for (double v : chunk_dnll)
        m += v;
      m /= static_cast<double>(chunk_dnll.size());
      double var = 0.0;
      for (double v : chunk_dnll)
        var += (v - m) * (v - m);
      var /= static_cast<double>(chunk_dnll.size() - 1);
      w.delta_nll_chunk_se =
          std::sqrt(var / static_cast<double>(chunk_dnll.size()));
    }
    w.kl_mean = sum_kl * inv;
    const double kl_var = std::max(0.0, sum_kl_sq * inv - w.kl_mean * w.kl_mean);
    w.kl_std = std::sqrt(kl_var);
    std::sort(kls.begin(), kls.end());
    w.kl_p50 = PercentileSorted(kls, 50.0);
    w.kl_p90 = PercentileSorted(kls, 90.0);
    w.kl_p95 = PercentileSorted(kls, 95.0);
    w.kl_p99 = PercentileSorted(kls, 99.0);
    w.kl_p999 = PercentileSorted(kls, 99.9);
    w.kl_max = kls.back();

    w.rev_kl_mean = sum_rkl * inv;
    std::sort(rkls.begin(), rkls.end());
    w.rev_kl_p99 = PercentileSorted(rkls, 99.0);
    w.rev_kl_max = rkls.back();

    w.top1_agree_count = agree;
    w.top1_agree_rate = static_cast<double>(agree) * inv;
    w.ref_target_top1_acc = static_cast<double>(hit_ref) * inv;
    w.mean_abs_dlogit_ref_top1 = sum_dlog * inv;
  }
  return w;
}

void WriteWindowJson(std::ostream& os, const WindowSummary& w) {
  os << std::setprecision(10) << "{\n"
     << "      \"window\": \"" << w.name << "\",\n"
     << "      \"first_target_offset\": " << (w.start_step + 1) << ",\n"
     << "      \"scored_positions\": " << w.positions << ",\n"
     << "      \"mean_nll_nats\": " << w.mean_nll << ",\n"
     << "      \"ppl\": " << w.ppl << ",\n"
     << "      \"mean_entropy_nats\": " << w.mean_entropy << ",\n"
     << "      \"target_top1_accuracy\": " << w.target_top1_acc;
  if (w.has_ref) {
    os << ",\n"
       << "      \"ref_mean_nll_nats\": " << w.ref_mean_nll << ",\n"
       << "      \"ref_ppl\": " << w.ref_ppl << ",\n"
       << "      \"delta_nll_nats\": " << w.delta_nll_mean << ",\n"
       << "      \"delta_nll_chunk_se\": " << w.delta_nll_chunk_se << ",\n"
       << "      \"delta_ppl_abs\": " << w.delta_ppl_abs << ",\n"
       << "      \"delta_ppl_pct\": " << w.delta_ppl_pct << ",\n"
       << "      \"kl_ref_to_cur_nats\": {\n"
       << "        \"mean\": " << w.kl_mean << ",\n"
       << "        \"std\": " << w.kl_std << ",\n"
       << "        \"p50\": " << w.kl_p50 << ",\n"
       << "        \"p90\": " << w.kl_p90 << ",\n"
       << "        \"p95\": " << w.kl_p95 << ",\n"
       << "        \"p99\": " << w.kl_p99 << ",\n"
       << "        \"p999\": " << w.kl_p999 << ",\n"
       << "        \"max\": " << w.kl_max << "\n"
       << "      },\n"
       << "      \"kl_cur_to_ref_nats\": {\n"
       << "        \"mean\": " << w.rev_kl_mean << ",\n"
       << "        \"p99\": " << w.rev_kl_p99 << ",\n"
       << "        \"max\": " << w.rev_kl_max << "\n"
       << "      },\n"
       << "      \"top1_agreement_count\": " << w.top1_agree_count << ",\n"
       << "      \"top1_agreement_rate\": " << w.top1_agree_rate << ",\n"
       << "      \"top1_agreement_pct\": " << (100.0 * w.top1_agree_rate) << ",\n"
       << "      \"ref_target_top1_accuracy\": " << w.ref_target_top1_acc << ",\n"
       << "      \"mean_abs_dlogit_at_ref_top1\": "
       << w.mean_abs_dlogit_ref_top1 << "\n";
  } else {
    os << "\n";
  }
  os << "    }";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, text_path, ids_path, out_json, label = "model";
  std::string write_ref, read_ref, mode = "decode";
  int chunk_len = 512, max_chunks = 0, batch = std::min(8, Engine::kMaxDecodeBatch);
  int bos_per_chunk = 1;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model")
      model = next();
    else if (a == "--text")
      text_path = next();
    else if (a == "--ids")
      ids_path = next();
    else if (a == "--out-json")
      out_json = next();
    else if (a == "--label")
      label = next();
    else if (a == "--mode")
      mode = next();
    else if (a == "--chunk-len")
      chunk_len = std::atoi(next().c_str());
    else if (a == "--max-chunks")
      max_chunks = std::atoi(next().c_str());
    else if (a == "--batch")
      batch = std::atoi(next().c_str());
    else if (a == "--bos-per-chunk")
      bos_per_chunk = std::atoi(next().c_str());
    else if (a == "--write-ref-logits")
      write_ref = next();
    else if (a == "--read-ref-logits")
      read_ref = next();
    else {
      std::fprintf(stderr, "unknown option: %s\n", a.c_str());
      return 2;
    }
  }

  if (model.empty() || (text_path.empty() && ids_path.empty()) ||
      out_json.empty()) {
    std::fprintf(
        stderr,
        "Usage: strigid-ppl-eval --model GGUF (--text FILE | --ids IDS) "
        "--out-json OUT.json [--label L] [--mode decode|prefill] "
        "[--chunk-len 512] [--max-chunks N] [--batch 8] [--bos-per-chunk 1|0] "
        "[--write-ref-logits REF.f32 | --read-ref-logits REF.f32]\n");
    return 2;
  }
  const bool decode_mode = (mode == "decode");
  if (!decode_mode && mode != "prefill") {
    std::fprintf(stderr, "--mode must be decode or prefill\n");
    return 2;
  }
  if (chunk_len < 4 || chunk_len > Engine::kNarrowPassRows ||
      batch < 1 || batch > Engine::kMaxDecodeBatch ||
      (!write_ref.empty() && !read_ref.empty())) {
    std::fprintf(stderr, "invalid chunk-len/batch or conflicting ref flags\n");
    return 2;
  }

  std::vector<std::int32_t> corpus_ids;
  std::size_t raw_bytes = 0;
  if (!ids_path.empty()) {
    std::string raw;
    if (!ReadFileBytes(ids_path, &raw)) {
      std::fprintf(stderr, "cannot read ids: %s\n", ids_path.c_str());
      return 1;
    }
    raw_bytes = raw.size();
    corpus_ids.resize(raw.size() / 4);
    std::memcpy(corpus_ids.data(), raw.data(), corpus_ids.size() * 4);
  } else {
    std::string err, body;
    const auto tok = nemochonk::text::Tokenizer::CreateFromGguf(model, &err);
    if (!tok || !ReadFileBytes(text_path, &body)) {
      std::fprintf(stderr, "tokenizer/text load failed: %s\n", err.c_str());
      return 1;
    }
    raw_bytes = body.size();
    corpus_ids.push_back(1);  // leading <s> BOS
    std::vector<nemochonk::text::TokenId> t;
    tok->EncodeOrdinary(body, &t);
    corpus_ids.reserve(1 + t.size());
    for (const auto id : t)
      corpus_ids.push_back(static_cast<std::int32_t>(id));
  }

  int n_chunks = static_cast<int>(corpus_ids.size()) / chunk_len;
  if (max_chunks > 0 && max_chunks < n_chunks)
    n_chunks = max_chunks;
  if (n_chunks <= 0) {
    std::fprintf(stderr, "corpus too short (%zu tokens < chunk_len %d)\n",
                 corpus_ids.size(), chunk_len);
    return 1;
  }

  const int steps = chunk_len - 1;
  std::vector<std::int32_t> chunks(static_cast<std::size_t>(n_chunks) *
                                   chunk_len);
  std::vector<std::int32_t> all_targets(static_cast<std::size_t>(n_chunks) *
                                        steps);
  for (int c = 0; c < n_chunks; ++c) {
    std::memcpy(&chunks[static_cast<std::size_t>(c) * chunk_len],
                &corpus_ids[static_cast<std::size_t>(c) * chunk_len],
                static_cast<std::size_t>(chunk_len) * sizeof(std::int32_t));
    if (bos_per_chunk != 0)
      chunks[static_cast<std::size_t>(c) * chunk_len] = 1;
    for (int t = 0; t < steps; ++t)
      all_targets[static_cast<std::size_t>(c) * steps + t] =
          chunks[static_cast<std::size_t>(c) * chunk_len + t + 1];
  }

  std::string err;
  const auto t_load0 = std::chrono::steady_clock::now();
  auto engine = Engine::Load(model, static_cast<std::size_t>(chunk_len + 16),
                             &err, /*mtp_model=*/{});
  if (!engine) {
    std::fprintf(stderr, "Engine::Load failed: %s\n", err.c_str());
    return 1;
  }
  if (engine->has_mtp()) {
    std::fprintf(stderr, "FATAL: MTP must be disabled in pure AR eval!\n");
    return 1;
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0)
          .count();

  const int V = Config::kVocab;
  const std::uint32_t eff_batch = decode_mode ? static_cast<std::uint32_t>(batch) : 1U;
  int ref_fd = -1;
  if (!write_ref.empty()) {
    ref_fd = ::open(write_ref.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ref_fd < 0) {
      std::perror("open write-ref-logits");
      return 1;
    }
    RefHeader hdr{};
    std::memcpy(hdr.magic, "STRGPPL1", 8);
    hdr.mode = decode_mode ? 1U : 2U;
    hdr.batch = eff_batch;
    hdr.n_chunks = static_cast<std::uint32_t>(n_chunks);
    hdr.chunk_len = static_cast<std::uint32_t>(chunk_len);
    hdr.vocab = static_cast<std::uint32_t>(V);
    hdr.bos_per_chunk = static_cast<std::uint32_t>(bos_per_chunk != 0);
    WriteFull(ref_fd, &hdr, sizeof(hdr));
  } else if (!read_ref.empty()) {
    ref_fd = ::open(read_ref.c_str(), O_RDONLY);
    if (ref_fd < 0) {
      std::perror("open read-ref-logits");
      return 1;
    }
    RefHeader hdr{};
    ReadFull(ref_fd, &hdr, sizeof(hdr));
    if (std::memcmp(hdr.magic, "STRGPPL1", 8) != 0 ||
        hdr.mode != (decode_mode ? 1U : 2U) || hdr.batch != eff_batch ||
        hdr.n_chunks != static_cast<std::uint32_t>(n_chunks) ||
        hdr.chunk_len != static_cast<std::uint32_t>(chunk_len) ||
        hdr.vocab != static_cast<std::uint32_t>(V) ||
        hdr.bos_per_chunk != static_cast<std::uint32_t>(bos_per_chunk != 0)) {
      std::fprintf(stderr, "ref-logits header mismatch with current flags\n");
      return 1;
    }
  }

  const bool has_ref = !read_ref.empty();
  const bool do_write = !write_ref.empty();
  std::fprintf(
      stderr,
      "[strigid-ppl-eval] label=%s mode=%s chunks=%d chunk_len=%d "
      "chunked_tokens=%d scored_positions=%d load=%.1fs\n",
      label.c_str(), mode.c_str(), n_chunks, chunk_len, n_chunks * chunk_len,
      n_chunks * steps, load_s);

  std::vector<PosEvalMetrics> all_metrics(static_cast<std::size_t>(n_chunks) *
                                          steps);
  const int max_rows = decode_mode ? batch : chunk_len;
  const int io_steps = 64;
  const std::size_t ring_floats =
      decode_mode ? (static_cast<std::size_t>(io_steps) * batch * V)
                  : (static_cast<std::size_t>(steps) * V);

  float* d_cur = nullptr;
  float* d_ref = nullptr;
  std::int32_t* d_tgt = nullptr;
  PosEvalMetrics* d_out = nullptr;
  HipCheck(
      hipMalloc(&d_cur, static_cast<std::size_t>(max_rows) * V * sizeof(float)),
      "d_cur");
  if (has_ref)
    HipCheck(hipMalloc(&d_ref,
                       static_cast<std::size_t>(decode_mode ? batch : io_steps) *
                           V * sizeof(float)),
             "d_ref");
  HipCheck(hipMalloc(&d_tgt,
                     static_cast<std::size_t>(max_rows) * sizeof(std::int32_t)),
           "d_tgt");
  HipCheck(hipMalloc(&d_out,
                     static_cast<std::size_t>(max_rows) * sizeof(PosEvalMetrics)),
           "d_out");

  float* ring[2]{nullptr, nullptr};
  if (do_write || has_ref) {
    HipCheck(hipHostMalloc(reinterpret_cast<void**>(&ring[0]),
                           ring_floats * sizeof(float), hipHostMallocDefault),
             "ring0");
    HipCheck(hipHostMalloc(reinterpret_cast<void**>(&ring[1]),
                           ring_floats * sizeof(float), hipHostMallocDefault),
             "ring1");
  }

  std::thread io_thread;
  auto join_io = [&]() {
    if (io_thread.joinable())
      io_thread.join();
  };

  const auto t_eval0 = std::chrono::steady_clock::now();
  if (decode_mode) {
    std::vector<PosEvalMetrics> step_out(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> step_toks, step_tgts;
    int w_buf = 0;

    for (int c0 = 0; c0 < n_chunks; c0 += batch) {
      const int cur_B = std::min(batch, n_chunks - c0);
      std::vector<std::unique_ptr<Session>> owned(static_cast<std::size_t>(cur_B));
      std::vector<Session*> ptrs(static_cast<std::size_t>(cur_B));
      for (int b = 0; b < cur_B; ++b) {
        owned[b] = engine->NewSession();
        ptrs[b] = owned[b].get();
      }
      step_toks.resize(static_cast<std::size_t>(cur_B));
      step_tgts.resize(static_cast<std::size_t>(cur_B));

      int r_buf = 0;
      auto launch_read = [&](int s_begin, int buf_idx) {
        const int cnt = std::min(io_steps, steps - s_begin);
        const std::size_t bytes =
            static_cast<std::size_t>(cnt) * cur_B * V * sizeof(float);
        io_thread = std::thread([ref_fd, dst = ring[buf_idx], bytes]() {
          ReadFull(ref_fd, dst, bytes);
        });
      };

      if (has_ref) {
        join_io();
        launch_read(0, r_buf);
      }

      for (int s0 = 0; s0 < steps; s0 += io_steps) {
        const int s_cnt = std::min(io_steps, steps - s0);
        if (has_ref) {
          join_io();
          if (s0 + io_steps < steps)
            launch_read(s0 + io_steps, 1 - r_buf);
        }

        for (int ds = 0; ds < s_cnt; ++ds) {
          const int t = s0 + ds;
          for (int b = 0; b < cur_B; ++b) {
            const auto* ch =
                &chunks[static_cast<std::size_t>(c0 + b) * chunk_len];
            step_toks[b] = ch[t];
            step_tgts[b] = ch[t + 1];
          }
          engine->DecodeBatch(ptrs, step_toks, /*screen=*/std::nullopt);
          for (int b = 0; b < cur_B; ++b) {
            HipCheck(hipMemcpyAsync(
                         d_cur + static_cast<std::size_t>(b) * V,
                         ptrs[b]->logits(),
                         static_cast<std::size_t>(V) * sizeof(float),
                         hipMemcpyDeviceToDevice, engine->stream()),
                     "copy session logits");
          }
          HipCheck(hipMemcpyAsync(
                       d_tgt, step_tgts.data(),
                       static_cast<std::size_t>(cur_B) * sizeof(std::int32_t),
                       hipMemcpyHostToDevice, engine->stream()),
                   "copy targets");
          if (has_ref) {
            const float* src =
                ring[r_buf] + static_cast<std::size_t>(ds) * cur_B * V;
            HipCheck(hipMemcpyAsync(
                         d_ref, src,
                         static_cast<std::size_t>(cur_B) * V * sizeof(float),
                         hipMemcpyHostToDevice, engine->stream()),
                     "copy ref logits");
          }
          ScoreVocabRowsHip(engine->stream(), d_cur, has_ref ? d_ref : nullptr,
                            d_tgt, cur_B, V, d_out);
          if (do_write) {
            float* dst =
                ring[w_buf] + static_cast<std::size_t>(ds) * cur_B * V;
            HipCheck(hipMemcpyAsync(
                         dst, d_cur,
                         static_cast<std::size_t>(cur_B) * V * sizeof(float),
                         hipMemcpyDeviceToHost, engine->stream()),
                     "stage write logits");
          }
          HipCheck(hipMemcpyAsync(
                       step_out.data(), d_out,
                       static_cast<std::size_t>(cur_B) * sizeof(PosEvalMetrics),
                       hipMemcpyDeviceToHost, engine->stream()),
                   "copy metrics");
          HipCheck(hipStreamSynchronize(engine->stream()), "sync step");
          for (int b = 0; b < cur_B; ++b)
            all_metrics[static_cast<std::size_t>(c0 + b) * steps + t] =
                step_out[b];
        }

        if (do_write) {
          join_io();
          const std::size_t bytes =
              static_cast<std::size_t>(s_cnt) * cur_B * V * sizeof(float);
          const int flush_buf = w_buf;
          io_thread = std::thread([ref_fd, src = ring[flush_buf], bytes]() {
            WriteFull(ref_fd, src, bytes);
          });
          w_buf = 1 - w_buf;
        }
        if (has_ref)
          r_buf = 1 - r_buf;
      }

      const double elapsed = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t_eval0)
                                 .count();
      const int done_chunks = c0 + cur_B;
      if (done_chunks == n_chunks || (done_chunks / batch) % 4 == 0) {
        std::fprintf(stderr,
                     "  [%s] %d/%d chunks (%.1f%%) elapsed=%.1fs (%.1f tok/s)\n",
                     label.c_str(), done_chunks, n_chunks,
                     100.0 * done_chunks / n_chunks, elapsed,
                     (static_cast<double>(done_chunks) * steps) / elapsed);
      }
    }
    join_io();
  } else {
    int rw_buf = 0;
    const std::size_t chunk_bytes =
        static_cast<std::size_t>(steps) * V * sizeof(float);
    if (has_ref) {
      io_thread = std::thread([ref_fd, dst = ring[0], chunk_bytes]() {
        ReadFull(ref_fd, dst, chunk_bytes);
      });
    }
    for (int c = 0; c < n_chunks; ++c) {
      if (has_ref) {
        join_io();
        if (c + 1 < n_chunks) {
          const int next_b = 1 - rw_buf;
          io_thread = std::thread([ref_fd, dst = ring[next_b], chunk_bytes]() {
            ReadFull(ref_fd, dst, chunk_bytes);
          });
        }
      }
      auto s = engine->NewSession();
      const std::span<const std::int32_t> sp(
          &chunks[static_cast<std::size_t>(c) * chunk_len],
          static_cast<std::size_t>(chunk_len));
      engine->PrefillRows(*s, sp, d_cur);
      HipCheck(hipMemcpyAsync(
                   d_tgt, &all_targets[static_cast<std::size_t>(c) * steps],
                   static_cast<std::size_t>(steps) * sizeof(std::int32_t),
                   hipMemcpyHostToDevice, engine->stream()),
               "copy chunk targets");
      for (int s0 = 0; s0 < steps; s0 += io_steps) {
        const int cnt = std::min(io_steps, steps - s0);
        if (has_ref) {
          HipCheck(hipMemcpyAsync(
                       d_ref, ring[rw_buf] + static_cast<std::size_t>(s0) * V,
                       static_cast<std::size_t>(cnt) * V * sizeof(float),
                       hipMemcpyHostToDevice, engine->stream()),
                   "copy chunk ref");
        }
        ScoreVocabRowsHip(engine->stream(),
                          d_cur + static_cast<std::size_t>(s0) * V,
                          has_ref ? d_ref : nullptr, d_tgt + s0, cnt, V,
                          d_out + s0);
      }
      if (do_write) {
        join_io();
        HipCheck(hipMemcpyAsync(ring[rw_buf], d_cur, chunk_bytes,
                                hipMemcpyDeviceToHost, engine->stream()),
                 "stage chunk write");
      }
      HipCheck(hipMemcpyAsync(&all_metrics[static_cast<std::size_t>(c) * steps],
                              d_out,
                              static_cast<std::size_t>(steps) *
                                  sizeof(PosEvalMetrics),
                              hipMemcpyDeviceToHost, engine->stream()),
               "copy chunk metrics");
      HipCheck(hipStreamSynchronize(engine->stream()), "sync chunk");
      if (do_write) {
        const int flush_b = rw_buf;
        io_thread = std::thread([ref_fd, src = ring[flush_b], chunk_bytes]() {
          WriteFull(ref_fd, src, chunk_bytes);
        });
      }
      rw_buf = 1 - rw_buf;
      if ((c + 1) == n_chunks || (c + 1) % 64 == 0) {
        const double elapsed = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - t_eval0)
                                   .count();
        std::fprintf(stderr,
                     "  [%s] %d/%d chunks (%.1f%%) elapsed=%.1fs (%.1f tok/s)\n",
                     label.c_str(), c + 1, n_chunks, 100.0 * (c + 1) / n_chunks,
                     elapsed, (static_cast<double>(c + 1) * chunk_len) / elapsed);
      }
    }
    join_io();
  }

  const double eval_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_eval0)
          .count();
  if (ref_fd >= 0)
    ::close(ref_fd);
  if (ring[0] != nullptr)
    (void)hipHostFree(ring[0]);
  if (ring[1] != nullptr)
    (void)hipHostFree(ring[1]);
  (void)hipFree(d_cur);
  if (d_ref != nullptr)
    (void)hipFree(d_ref);
  (void)hipFree(d_tgt);
  (void)hipFree(d_out);

  const WindowSummary full_w = SummarizeWindow(
      "full_chunk", 0, steps, n_chunks, all_metrics, all_targets, has_ref);
  const WindowSummary half_w =
      SummarizeWindow("second_half_ctx_warmed", chunk_len / 2 - 1, steps,
                      n_chunks, all_metrics, all_targets, has_ref);

  std::ofstream jf(out_json);
  jf << std::setprecision(10) << "{\n"
     << "  \"label\": \"" << label << "\",\n"
     << "  \"model_path\": \"" << model << "\",\n"
     << "  \"text_path\": \"" << text_path << "\",\n"
     << "  \"ids_path\": \"" << ids_path << "\",\n"
     << "  \"mode\": \"" << mode << "\",\n"
     << "  \"speculative_mtp\": false,\n"
     << "  \"logits_screened\": false,\n"
     << "  \"vocab_size\": " << V << ",\n"
     << "  \"bos_per_chunk\": " << (bos_per_chunk != 0 ? "true" : "false")
     << ",\n"
     << "  \"raw_input_bytes\": " << raw_bytes << ",\n"
     << "  \"total_corpus_tokens\": " << corpus_ids.size() << ",\n"
     << "  \"chunk_length\": " << chunk_len << ",\n"
     << "  \"evaluated_chunks\": " << n_chunks << ",\n"
     << "  \"chunked_tokens\": " << (static_cast<std::size_t>(n_chunks) * chunk_len)
     << ",\n"
     << "  \"batch_chunks\": " << eff_batch << ",\n"
     << "  \"weight_bytes\": " << engine->weight_bytes() << ",\n"
     << "  \"load_seconds\": " << load_s << ",\n"
     << "  \"eval_seconds\": " << eval_s << ",\n"
     << "  \"throughput_tok_per_s\": "
     << ((static_cast<double>(n_chunks) * steps) / eval_s) << ",\n"
     << "  \"metrics\": {\n"
     << "    \"full_chunk\": ";
  WriteWindowJson(jf, full_w);
  jf << ",\n    \"second_half_ctx_warmed\": ";
  WriteWindowJson(jf, half_w);
  jf << "\n  }\n}\n";
  jf.close();

  std::printf(
      "SUMMARY [%s | mode=%s | chunks=%d x %d = %d tok | %.1f s (%.1f tok/s)]\n",
      label.c_str(), mode.c_str(), n_chunks, chunk_len, n_chunks * chunk_len,
      eval_s, (static_cast<double>(n_chunks) * steps) / eval_s);
  for (const WindowSummary* w : {&full_w, &half_w}) {
    std::printf("  %-24s pos=%zu  PPL=%.6f  NLL=%.6f  top1_gt=%.2f%%",
                w->name.c_str(), w->positions, w->ppl, w->mean_nll,
                100.0 * w->target_top1_acc);
    if (w->has_ref) {
      std::printf(
          "  | dPPL=%+.6f (%+.4f%%)  KL_mean=%.6e  KL_p99=%.6e  top1_agree=%.4f%%",
          w->delta_ppl_abs, w->delta_ppl_pct, w->kl_mean, w->kl_p99,
          100.0 * w->top1_agree_rate);
    }
    std::printf("\n");
  }
  return 0;
}
