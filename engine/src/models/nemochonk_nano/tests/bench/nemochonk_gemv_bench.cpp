// Decode GEMV bandwidth per NemoChonk weight shape (random Q8_0 and IQ4_NL
// weights, rotated over more than the 32 MiB MALL so every call reads DRAM),
// preceded by an exact GPU vs CPU self-check of RepackIq4Nl + GemvQ8 across
// all 16 IQ4_NL codebook entries.
//
//   nemochonk_nano_gemv_bench [--iq4nl] [rows ...]   (default rows: 1 3)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_prefill.hpp"

namespace hipk = gufo::models::nemochonk::hipk;

namespace {

struct Shape {
  const char* name;
  int n, k;
};

void Check(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
    std::exit(1);
  }
}

void VerifyIq4NlSelfCheck() {
  static constexpr std::int8_t kTab[16] = {-127, -104, -83, -65, -49, -35,
                                           -22,  -10,  1,   13,  25,  38,
                                           53,   69,   89,  113};
  constexpr int kN = 320, kK = 3072, kMaxRows = 145;
  constexpr int kKb = kK / 32;
  const int ldq = hipk::Iq4NlRowStride(kK);
  std::vector<std::uint8_t> raw(static_cast<std::size_t>(kN) * kKb * 18);
  std::vector<float> w_ref(static_cast<std::size_t>(kN) * kK);
  for (int r = 0; r < kN; ++r) {
    for (int b = 0; b < kKb; ++b) {
      const std::size_t bi = static_cast<std::size_t>(r) * kKb + b;
      std::uint8_t* dst = raw.data() + bi * 18;
      const float df = ((r + b) & 1 ? -1.0f : 1.0f) *
                       (0.0025f + 0.0005f * static_cast<float>((r + 3 * b) % 7));
      const __half dh = __float2half(df);
      std::uint16_t du = 0;
      std::memcpy(&du, &dh, 2);
      dst[0] = static_cast<std::uint8_t>(du & 0xFFu);
      dst[1] = static_cast<std::uint8_t>(du >> 8);
      const float d_exact = __half2float(dh);
      for (int j = 0; j < 16; ++j) {
        const unsigned lo = static_cast<unsigned>((r * 7 + b * 5 + j) & 15);
        const unsigned hi =
            static_cast<unsigned>((r * 11 + b * 3 + j + 9) & 15);
        dst[2 + j] = static_cast<std::uint8_t>(lo | (hi << 4));
        w_ref[static_cast<std::size_t>(r) * kK + b * 32 + j] =
            d_exact * static_cast<float>(kTab[lo]);
        w_ref[static_cast<std::size_t>(r) * kK + b * 32 + 16 + j] =
            d_exact * static_cast<float>(kTab[hi]);
      }
    }
  }
  std::vector<float> h_x(static_cast<std::size_t>(kMaxRows) * kK);
  std::vector<_Float16> h_x16(h_x.size());
  for (std::size_t i = 0; i < h_x.size(); ++i) {
    h_x[i] = 0.03f * static_cast<float>(static_cast<int>(i % 29) - 14);
    h_x16[i] = static_cast<_Float16>(h_x[i]);
  }

  void* d_raw = nullptr;
  std::int8_t* d_qs = nullptr;
  __half* d_d = nullptr;
  float *d_x = nullptr, *d_y = nullptr;
  _Float16 *d_x16 = nullptr, *d_y16 = nullptr;
  Check(hipMalloc(&d_raw, raw.size()));
  Check(hipMalloc(&d_qs, static_cast<std::size_t>(kN) * ldq));
  Check(hipMalloc(&d_d, static_cast<std::size_t>(kN) * kKb * sizeof(__half)));
  Check(hipMalloc(&d_x, h_x.size() * sizeof(float)));
  Check(hipMalloc(&d_x16, h_x16.size() * sizeof(_Float16)));
  Check(
      hipMalloc(&d_y, static_cast<std::size_t>(kMaxRows) * kN * sizeof(float)));
  Check(hipMalloc(&d_y16,
                  static_cast<std::size_t>(kMaxRows) * kN * sizeof(_Float16)));
  Check(hipMemcpy(d_raw, raw.data(), raw.size(), hipMemcpyHostToDevice));
  Check(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float),
                  hipMemcpyHostToDevice));
  Check(hipMemcpy(d_x16, h_x16.data(), h_x16.size() * sizeof(_Float16),
                  hipMemcpyHostToDevice));
  hipk::RepackIq4Nl(nullptr, d_raw, d_qs, d_d,
                    static_cast<std::size_t>(kN) * kKb, kK, ldq);
  const hipk::Q8Matrix wm{d_qs, d_d, kN, kK, ldq, false, true};
  auto check_rows = [&](int rows, const std::vector<float>& h_y, float tol,
                        const char* tag) {
    float max_err = 0.0f;
    for (int t = 0; t < rows; ++t) {
      for (int r = 0; r < kN; ++r) {
        double ref = 0.0;
        for (int c = 0; c < kK; ++c)
          ref += static_cast<double>(w_ref[static_cast<std::size_t>(r) * kK + c]) *
                 static_cast<double>(h_x[static_cast<std::size_t>(t) * kK + c]);
        max_err = std::max(
            max_err, std::fabs(h_y[static_cast<std::size_t>(t) * kN + r] -
                               static_cast<float>(ref)));
      }
    }
    if (max_err > tol) {
      std::fprintf(stderr, "IQ4_NL %s FAILED (rows=%d max_err=%g > %g)\n", tag,
                   rows, max_err, tol);
      std::exit(1);
    }
  };
  for (int rows : {1, 2, 3, 5, 7, 12}) {
    hipk::GemvQ8(nullptr, wm, d_x, kK, d_y, kN, rows, hipk::Epilogue::kStore);
    Check(hipDeviceSynchronize());
    std::vector<float> h_y(static_cast<std::size_t>(rows) * kN);
    Check(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
    check_rows(rows, h_y, 1e-3f, "GemvQ8");
  }
  std::vector<float> h_full_f16;
  for (int rows : {1, 17, 64, kMaxRows}) {
    hipk::GemmQ8(nullptr, wm, d_x, kK, d_y, kN, rows, hipk::Epilogue::kStore,
                 hipk::ActPrecision::kF16);
    Check(hipDeviceSynchronize());
    std::vector<float> h_y(static_cast<std::size_t>(rows) * kN);
    Check(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
    check_rows(rows, h_y, 2e-2f, "GemmQ8-kF16");
    if (rows == kMaxRows)
      h_full_f16 = h_y;

    hipk::GemmQ8(nullptr, wm, d_x, kK, d_y, kN, rows, hipk::Epilogue::kStore,
                 hipk::ActPrecision::kF16x2);
    Check(hipDeviceSynchronize());
    Check(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
    check_rows(rows, h_y, 2e-3f, "GemmQ8-kF16x2");
  }
  // Verify batch-split row invariance across tail and SwapHalves RegW tiles.
  for (int bt : {1, 7, 64}) {
    Check(hipMemset(d_y, 0xFF,
                    static_cast<std::size_t>(kMaxRows) * kN * sizeof(float)));
    for (int t0 = 0; t0 < kMaxRows; t0 += bt)
      hipk::GemmQ8(nullptr, wm, d_x + static_cast<std::size_t>(t0) * kK, kK,
                   d_y + static_cast<std::size_t>(t0) * kN, kN,
                   std::min(bt, kMaxRows - t0), hipk::Epilogue::kStore,
                   hipk::ActPrecision::kF16);
    Check(hipDeviceSynchronize());
    std::vector<float> h_split(static_cast<std::size_t>(kMaxRows) * kN);
    Check(hipMemcpy(h_split.data(), d_y, h_split.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
    if (std::memcmp(h_split.data(), h_full_f16.data(),
                    h_split.size() * sizeof(float)) != 0) {
      std::fprintf(stderr, "IQ4_NL GemmQ8-kF16 row invariance FAILED (bt=%d)\n",
                   bt);
      std::exit(1);
    }
  }
  {
    hipk::GemmQ8(nullptr, wm, d_x16, kK, d_y16, kN, kMaxRows,
                 hipk::Epilogue::kStore);
    Check(hipDeviceSynchronize());
    std::vector<_Float16> h_y16(static_cast<std::size_t>(kMaxRows) * kN);
    Check(hipMemcpy(h_y16.data(), d_y16, h_y16.size() * sizeof(_Float16),
                    hipMemcpyDeviceToHost));
    std::vector<float> h_y(h_y16.size());
    for (std::size_t i = 0; i < h_y.size(); ++i)
      h_y[i] = static_cast<float>(h_y16[i]);
    check_rows(kMaxRows, h_y, 3e-2f, "GemmQ8-F16xF16");
  }
  std::printf(
      "IQ4_NL GPU self-check (GemvQ8 + GemmQ8 kF16/kF16x2/F16xF16): PASS\n");
  (void)hipFree(d_raw);
  (void)hipFree(d_qs);
  (void)hipFree(d_d);
  (void)hipFree(d_x);
  (void)hipFree(d_x16);
  (void)hipFree(d_y);
  (void)hipFree(d_y16);
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> rows_list;
  int pad = -1;  // -1: the engine's Q8RowStride / Iq4NlRowStride
  bool run_iq4nl = false;
  bool run_both = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--pad" && i + 1 < argc)
      pad = std::atoi(argv[++i]);
    else if (std::string(argv[i]) == "--iq4nl")
      run_iq4nl = true;
    else if (std::string(argv[i]) == "--compare")
      run_both = true;
    else
      rows_list.push_back(std::atoi(argv[i]));
  }
  if (rows_list.empty())
    rows_list = {1, 3};
  VerifyIq4NlSelfCheck();
  const Shape shapes[] = {
      {"gdp_proj", 18528, 3072},  {"gdp_qkvg", 18432, 3072},
      {"gdp_gate", 1536, 3072},   {"gdp_out", 3072, 1536},
      {"mqa_proj", 4736, 3072},   {"mqa_out", 3072, 4096},
      {"dense_up", 12288, 3072},  {"dense_down", 3072, 12288},
      {"up_shexp", 4096, 3072},   {"down_shexp", 3072, 4096},
      {"latent_down", 768, 3072}, {"latent_up", 3072, 768},
      {"idx_q_b", 512, 3072},     {"eh_proj", 3072, 6144},
      {"head", 262144, 3072},
  };
  float *x = nullptr, *y = nullptr;
  Check(hipMalloc(&x, 16 * 12288 * sizeof(float)));
  Check(hipMalloc(&y, 16 * 262144 * sizeof(float)));
  Check(hipMemset(x, 0, 16 * 12288 * sizeof(float)));
  hipEvent_t a, b;
  Check(hipEventCreate(&a));
  Check(hipEventCreate(&b));
  const std::vector<bool> modes =
      run_both ? std::vector<bool>{false, true}
               : std::vector<bool>{run_iq4nl};
  for (bool iq4 : modes) {
    if (run_both)
      std::printf("=== %s ===\n", iq4 ? "IQ4_NL (4.50 bpw)" : "Q8_0 (8.50 bpw)");
    for (const Shape& sh : shapes) {
      const int ldq =
          pad < 0 ? (iq4 ? hipk::Iq4NlRowStride(sh.k) : hipk::Q8RowStride(sh.k))
                  : (iq4 ? sh.k / 2 : sh.k) + pad;
      const std::size_t qbytes = static_cast<std::size_t>(sh.n) * ldq;
      const std::size_t bytes =
          static_cast<std::size_t>(sh.n) * sh.k * (iq4 ? 18 : 34) / 32;
      const int copies = static_cast<int>(
          std::max<std::size_t>(1, (std::size_t{256} << 20) / bytes));
      std::vector<hipk::Q8Matrix> m(copies);
      for (auto& w : m) {
        std::int8_t* qs = nullptr;
        __half* d = nullptr;
        Check(hipMalloc(&qs, qbytes));
        const std::size_t dbytes =
            static_cast<std::size_t>(sh.n) * sh.k / 32 * 2;
        Check(hipMalloc(&d, dbytes));
        Check(hipMemset(qs, 1, qbytes));
        Check(hipMemset(d, 0, dbytes));
        w = {qs, d, sh.n, sh.k, ldq, false, iq4};
        if (!iq4 && pad < 0)
          w.tail = hipk::PackQ8Tails(nullptr, w);
      }
      for (int rows : rows_list) {
        const int iters = std::max(copies * 4, 20);
        for (int i = 0; i < copies; ++i)
          hipk::GemvQ8(nullptr, m[i], x, sh.k, y, sh.n, rows,
                       hipk::Epilogue::kStore);
        Check(hipEventRecord(a, nullptr));
        for (int i = 0; i < iters; ++i)
          hipk::GemvQ8(nullptr, m[i % copies], x, sh.k, y, sh.n, rows,
                       hipk::Epilogue::kStore);
        Check(hipEventRecord(b, nullptr));
        Check(hipEventSynchronize(b));
        float ms = 0;
        Check(hipEventElapsedTime(&ms, a, b));
        const double us = 1e3 * ms / iters;
        std::printf("%-12s %-6s n=%6d k=%5d rows=%2d %8.1f us %6.1f GB/s\n",
                    sh.name, iq4 ? "IQ4_NL" : "Q8_0", sh.n, sh.k, rows, us,
                    bytes / us / 1e3);
      }
      for (auto& w : m) {
        (void)hipFree(const_cast<std::int8_t*>(w.qs));
        (void)hipFree(const_cast<__half*>(w.d));
      }
    }
  }
  return 0;
}
