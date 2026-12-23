// Streaming BF16-dense + MXFP4-experts GGUF quantizer for NemoChonk-Nano-95B.
//
// Converts an upstream BF16-dense + MXFP4-experts master GGUF (such as
// Nu0p/NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf) directly to a mixed
// IQ4_NL + Q8_0 + MXFP4 GGUF with zero intermediate Q8_0 double-quantization
// and < 512 MiB peak RSS:
//   - Copies all MXFP4 expert tensors and F32 tensors byte-for-byte.
//   - Widens any BF16/F16 1D norms, hyper-connections, conv1d, indexer.proj,
//     or router tensors to exact F32 as required by Strigid's TrunkWeights.
//   - Quantizes selected trunk (blk.0..39) dense/GDP projections directly from
//     BF16 to IQ4_NL (optimal FP16-rounded RMSE scale search over ggml's
//     16-entry non-linear Gaussian codebook) and all remaining dense/MTP/head
//     projections directly from BF16 to Q8_0.
//
// Presets:
//   --preset safe
//     IQ4_NL on trunk blk.0..39: ffn_up, ffn_up_shexp, attn_output, attn_gate.
//     Keeps all attn_{q,k,v}, ssm_{alpha,beta}, indexer.*, ffn_down*,
//     ffn_latent_*, token_embd, output, and blk.40 (MTP) in Q8_0.
//   --preset aggressive
//     Adds trunk GDP blocks' attn_{q,k,v}.weight (32 layers, 1.66B weights) in
//     IQ4_NL while keeping the 8 global MQA layers' attn_{q,k,v}.weight and
//     96-row ssm_{alpha,beta}.weight in Q8_0.
//   --preset ultra
//     Adds the 8 global MQA layers' attn_{q,k,v}.weight in IQ4_NL as well.
//
// Usage:
//   strigid-quantize-dense --in <master-bf16-mxfp4.gguf> --out <out.gguf>
//                          [--preset safe|aggressive|ultra]

#include <fcntl.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

enum class GgmlType : std::uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ8_0 = 8,
  kIQ4_NL = 20,
  kBF16 = 30,
  kMXFP4 = 39,
};

enum class Preset {
  kSafe,
  kAggressive,
  kUltra,
};

constexpr std::int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

std::uint64_t AlignUp(std::uint64_t v, std::uint64_t a) {
  return (v + a - 1) / a * a;
}

float Bf16ToF32(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float Fp16ToF32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x3FFu;
  std::uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      const float f =
          (static_cast<float>(mant) / 1024.0f) * std::ldexp(1.0f, -14);
      return (h & 0x8000u) ? -f : f;
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

std::uint16_t F32ToFp16(float f) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const std::uint32_t sign = (u >> 16) & 0x8000u;
  const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
  std::uint32_t mant = u & 0x7FFFFFu;
  if (((u >> 23) & 0xFFu) == 0xFFu) {
    return static_cast<std::uint16_t>(sign | 0x7C00u |
                                      (mant ? ((mant >> 13) | 1u) : 0u));
  }
  if (exp <= 0) {
    if (exp < -10)
      return static_cast<std::uint16_t>(sign);
    mant |= 0x800000u;
    const int shift = 14 - exp;
    const std::uint32_t half_bit = 1u << (shift - 1);
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    std::uint32_t h = mant >> shift;
    if (rem > half_bit || (rem == half_bit && (h & 1u)))
      ++h;
    return static_cast<std::uint16_t>(sign | h);
  }
  if (exp >= 31)
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  const std::uint32_t rem = mant & 0x1FFFu;
  std::uint32_t h = (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13);
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))
    ++h;
  return static_cast<std::uint16_t>(sign | h);
}

// Lookup table mapping clamp(round(2 * u) + 256, 0, 511) -> nearest index in
// kIq4NlValues[0..15] (exact because all 15 midpoints are half-integers).
struct Iq4Lut {
  std::array<std::uint8_t, 512> idx{};
  constexpr Iq4Lut() {
    for (int k = 0; k < 512; ++k) {
      const int u2 = k - 256;  // represents u = u2 * 0.5
      int best = 0;
      int best_dist = 1000000;
      for (int i = 0; i < 16; ++i) {
        const int diff = u2 - 2 * static_cast<int>(kIq4NlValues[i]);
        const int d = diff < 0 ? -diff : diff;
        if (d < best_dist) {
          best_dist = d;
          best = i;
        }
      }
      idx[static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(best);
    }
  }
  [[nodiscard]] inline std::uint8_t Nearest(float u) const noexcept {
    const int k = std::clamp(static_cast<int>(std::lrintf(2.0f * u)) + 256, 0,
                             511);
    return idx[static_cast<std::size_t>(k)];
  }
};

constexpr Iq4Lut kLut{};

#pragma pack(push, 1)
struct BlockQ8_0 {
  std::uint16_t d;
  std::int8_t qs[32];
};
struct BlockIq4Nl {
  std::uint16_t d;
  std::uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34);
static_assert(sizeof(BlockIq4Nl) == 18);

void QuantizeBlockQ8_0(const float* x, BlockQ8_0* out) noexcept {
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i)
    amax = std::max(amax, std::fabs(x[i]));
  const float d = amax / 127.0f;
  const std::uint16_t dh = F32ToFp16(d);
  const float d_f32 = Fp16ToF32(dh);
  const float id = d_f32 != 0.0f ? 1.0f / d_f32 : 0.0f;
  out->d = dh;
  for (int i = 0; i < 32; ++i) {
    const int q = std::clamp(static_cast<int>(std::lrintf(x[i] * id)), -127,
                             127);
    out->qs[i] = static_cast<std::int8_t>(q);
  }
}

void QuantizeBlockIq4Nl(const float* x, BlockIq4Nl* out) noexcept {
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i)
    amax = std::max(amax, std::fabs(x[i]));
  if (amax == 0.0f) {
    out->d = 0;
    std::memset(out->qs, 0x88, sizeof(out->qs));
    return;
  }

  std::uint16_t best_dh = 0;
  float best_err = 1e38f;
  std::uint8_t best_q[32]{};

  auto eval_d = [&](float cand_d) {
    if (cand_d == 0.0f || !std::isfinite(cand_d))
      return;
    const std::uint16_t dh = F32ToFp16(cand_d);
    const float df = Fp16ToF32(dh);
    if (df == 0.0f)
      return;
    const float id = 1.0f / df;
    std::uint8_t q[32];
    float err = 0.0f;
    float sum_xq = 0.0f;
    float sum_qq = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const std::uint8_t qi = kLut.Nearest(x[i] * id);
      q[i] = qi;
      const float kv = static_cast<float>(kIq4NlValues[qi]);
      const float diff = x[i] - df * kv;
      err += diff * diff;
      sum_xq += x[i] * kv;
      sum_qq += kv * kv;
    }
    if (err < best_err) {
      best_err = err;
      best_dh = dh;
      std::memcpy(best_q, q, 32);
    }
    // One Lloyd-Max least-squares scale refinement step from this assignment.
    if (sum_qq > 0.0f) {
      const std::uint16_t dh2 = F32ToFp16(sum_xq / sum_qq);
      if (dh2 != dh) {
        const float df2 = Fp16ToF32(dh2);
        if (df2 != 0.0f) {
          const float id2 = 1.0f / df2;
          float err2 = 0.0f;
          for (int i = 0; i < 32; ++i) {
            const std::uint8_t qi = kLut.Nearest(x[i] * id2);
            q[i] = qi;
            const float diff = x[i] - df2 * static_cast<float>(kIq4NlValues[qi]);
            err2 += diff * diff;
          }
          if (err2 < best_err) {
            best_err = err2;
            best_dh = dh2;
            std::memcpy(best_q, q, 32);
          }
        }
      }
    }
  };

  // Search both positive and negative scales across [-127, 113] asymmetry.
  static constexpr float kScales[] = {
      1.0f / 127.0f, 1.0f / 122.0f, 1.0f / 117.0f, 1.0f / 113.0f,
      1.0f / 108.0f, 1.0f / 103.0f, 1.0f / 98.0f,  1.0f / 132.0f};
  for (float s : kScales) {
    eval_d(amax * s);
    eval_d(-amax * s);
  }

  out->d = best_dh;
  for (int j = 0; j < 16; ++j)
    out->qs[j] = static_cast<std::uint8_t>((best_q[j] & 0x0Fu) |
                                           ((best_q[j + 16] & 0x0Fu) << 4));
}

void ReadExact(int fd, void* buf, std::size_t n, std::uint64_t off) {
  auto* p = static_cast<std::uint8_t*>(buf);
  std::size_t done = 0;
  while (done < n) {
    const ssize_t r =
        ::pread(fd, p + done, std::min<std::size_t>(n - done, 1u << 26),
                static_cast<off_t>(off + done));
    if (r <= 0)
      throw std::runtime_error("unexpected EOF or read error");
    done += static_cast<std::size_t>(r);
  }
}

void WriteExact(int fd, const void* buf, std::size_t n) {
  const auto* p = static_cast<const std::uint8_t*>(buf);
  std::size_t done = 0;
  while (done < n) {
    const ssize_t w =
        ::write(fd, p + done, std::min<std::size_t>(n - done, 1u << 26));
    if (w <= 0)
      throw std::runtime_error("write error");
    done += static_cast<std::size_t>(w);
  }
}

class HeaderCursor {
public:
  explicit HeaderCursor(int fd) : fd_(fd) {}

  template<class T>
  T ReadScalar() {
    T v{};
    ReadBytes(&v, sizeof(T));
    return v;
  }

  std::string ReadString() {
    const auto len = ReadScalar<std::uint64_t>();
    if (len > (1ull << 26))
      throw std::runtime_error("unreasonable GGUF string length");
    std::string s(static_cast<std::size_t>(len), '\0');
    if (len > 0)
      ReadBytes(s.data(), static_cast<std::size_t>(len));
    return s;
  }

  void SkipValue(std::uint32_t vtype) {
    switch (vtype) {
      case 0:
      case 1:
      case 7:
        off_ += 1;
        return;
      case 2:
      case 3:
        off_ += 2;
        return;
      case 4:
      case 5:
      case 6:
        off_ += 4;
        return;
      case 8: {
        const auto len = ReadScalar<std::uint64_t>();
        off_ += len;
        return;
      }
      case 9: {
        const auto elem_type = ReadScalar<std::uint32_t>();
        const auto count = ReadScalar<std::uint64_t>();
        if (elem_type == 8 || elem_type == 9) {
          for (std::uint64_t i = 0; i < count; ++i)
            SkipValue(elem_type);
        } else {
          static constexpr std::size_t kElemBytes[13] = {1, 1, 2, 2, 4, 4, 4,
                                                         1, 0, 0, 8, 8, 8};
          if (elem_type >= 13 || kElemBytes[elem_type] == 0)
            throw std::runtime_error("invalid GGUF array element type");
          off_ += count * kElemBytes[elem_type];
        }
        return;
      }
      case 10:
      case 11:
      case 12:
        off_ += 8;
        return;
      default:
        throw std::runtime_error("unknown GGUF metadata value type");
    }
  }

  [[nodiscard]] std::uint64_t offset() const noexcept { return off_; }

private:
  void ReadBytes(void* dst, std::size_t n) {
    ReadExact(fd_, dst, n, off_);
    off_ += n;
  }
  int fd_;
  std::uint64_t off_{0};
};

struct TensorEntry {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::uint32_t src_type{0};
  std::uint64_t src_offset{0};
  std::uint64_t src_bytes{0};
  std::uint32_t dst_type{0};
  std::uint64_t dst_offset{0};
  std::uint64_t dst_bytes{0};

  [[nodiscard]] std::uint64_t Elements() const noexcept {
    std::uint64_t n = 1;
    for (auto d : dims)
      n *= d;
    return n;
  }
};

std::uint64_t EncodedBytes(std::uint32_t type, std::uint64_t elems) {
  switch (static_cast<GgmlType>(type)) {
    case GgmlType::kF32:
      return elems * 4;
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return elems * 2;
    case GgmlType::kQ8_0:
      return (elems / 32) * 34;
    case GgmlType::kIQ4_NL:
      return (elems / 32) * 18;
    case GgmlType::kMXFP4:
      return (elems / 32) * 17;
  }
  throw std::runtime_error("unsupported GGML tensor type " +
                           std::to_string(type));
}

bool EndsWith(std::string_view s, std::string_view suf) {
  return s.size() >= suf.size() &&
         s.substr(s.size() - suf.size()) == suf;
}

int ParseBlockIndex(std::string_view name) {
  if (name.rfind("blk.", 0) != 0)
    return -1;
  std::size_t dot = name.find('.', 4);
  if (dot == std::string_view::npos)
    return -1;
  int idx = 0;
  for (std::size_t i = 4; i < dot; ++i) {
    if (name[i] < '0' || name[i] > '9')
      return -1;
    idx = idx * 10 + (name[i] - '0');
  }
  return idx;
}

bool NeedsF32InStrigid(const TensorEntry& t) {
  if (t.dims.size() <= 1)
    return true;
  if (EndsWith(t.name, "_mix.weight") ||
      EndsWith(t.name, ".ssm_conv1d.weight") ||
      EndsWith(t.name, ".indexer.proj.weight") ||
      EndsWith(t.name, ".ffn_gate_inp.weight"))
    return true;
  return false;
}

std::uint32_t ChooseTargetType(const TensorEntry& t, Preset preset,
                               const std::set<int>& gdp_layers) {
  if (t.src_type == static_cast<std::uint32_t>(GgmlType::kMXFP4))
    return t.src_type;
  if (NeedsF32InStrigid(t))
    return static_cast<std::uint32_t>(GgmlType::kF32);
  if (t.src_type == static_cast<std::uint32_t>(GgmlType::kF32))
    return t.src_type;
  if (t.dims.empty() || t.dims[0] % 32 != 0)
    throw std::runtime_error("cannot quantize misaligned tensor " + t.name);

  const int il = ParseBlockIndex(t.name);
  // Trunk blocks are 0..39; block 40 is the embedded MTP head (stays Q8_0).
  if (il >= 0 && il < 40) {
    if (EndsWith(t.name, ".ffn_up.weight") ||
        EndsWith(t.name, ".ffn_up_shexp.weight") ||
        EndsWith(t.name, ".attn_output.weight") ||
        EndsWith(t.name, ".attn_gate.weight")) {
      return static_cast<std::uint32_t>(GgmlType::kIQ4_NL);
    }
    if (EndsWith(t.name, ".attn_q.weight") ||
        EndsWith(t.name, ".attn_k.weight") ||
        EndsWith(t.name, ".attn_v.weight")) {
      const bool is_gdp = gdp_layers.count(il) > 0;
      if (preset == Preset::kUltra ||
          (preset == Preset::kAggressive && is_gdp)) {
        return static_cast<std::uint32_t>(GgmlType::kIQ4_NL);
      }
    }
  }
  return static_cast<std::uint32_t>(GgmlType::kQ8_0);
}

void AppendScalar(std::vector<std::uint8_t>* out, const void* p,
                  std::size_t n) {
  const auto* b = static_cast<const std::uint8_t*>(p);
  out->insert(out->end(), b, b + n);
}

template<class T>
void AppendVal(std::vector<std::uint8_t>* out, T v) {
  AppendScalar(out, &v, sizeof(T));
}

void AppendString(std::vector<std::uint8_t>* out, std::string_view s) {
  AppendVal<std::uint64_t>(out, s.size());
  if (!s.empty())
    AppendScalar(out, s.data(), s.size());
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string in_path, out_path, preset_str = "safe";
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--in" && i + 1 < argc)
        in_path = argv[++i];
      else if (a == "--out" && i + 1 < argc)
        out_path = argv[++i];
      else if (a == "--preset" && i + 1 < argc)
        preset_str = argv[++i];
      else
        throw std::runtime_error("unknown or incomplete flag: " + a);
    }
    if (in_path.empty() || out_path.empty()) {
      std::fprintf(
          stderr,
          "usage: %s --in <master.gguf> --out <out.gguf> "
          "[--preset safe|aggressive|ultra]\n",
          argv[0]);
      return 2;
    }
    Preset preset = Preset::kSafe;
    if (preset_str == "safe")
      preset = Preset::kSafe;
    else if (preset_str == "aggressive")
      preset = Preset::kAggressive;
    else if (preset_str == "ultra")
      preset = Preset::kUltra;
    else
      throw std::runtime_error("unknown preset: " + preset_str);

    const int in_fd = ::open(in_path.c_str(), O_RDONLY);
    if (in_fd < 0)
      throw std::runtime_error("cannot open input GGUF: " + in_path);

    HeaderCursor cur(in_fd);
    const auto magic = cur.ReadScalar<std::uint32_t>();
    if (magic != 0x46554747u)
      throw std::runtime_error("not a GGUF file");
    const auto version = cur.ReadScalar<std::uint32_t>();
    if (version != 3)
      throw std::runtime_error("expected GGUF v3, got " +
                               std::to_string(version));
    const auto n_tensors = cur.ReadScalar<std::uint64_t>();
    const auto n_kv = cur.ReadScalar<std::uint64_t>();

    const std::uint64_t kv_start = cur.offset();
    std::uint64_t alignment = 32;
    for (std::uint64_t i = 0; i < n_kv; ++i) {
      const std::string key = cur.ReadString();
      const auto vtype = cur.ReadScalar<std::uint32_t>();
      if (key == "general.alignment" && vtype == 4) {
        alignment = cur.ReadScalar<std::uint32_t>();
      } else {
        cur.SkipValue(vtype);
      }
    }
    const std::uint64_t kv_end = cur.offset();

    std::vector<TensorEntry> tensors(static_cast<std::size_t>(n_tensors));
    std::set<int> gdp_layers;
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
      auto& t = tensors[static_cast<std::size_t>(i)];
      t.name = cur.ReadString();
      const auto nd = cur.ReadScalar<std::uint32_t>();
      t.dims.resize(nd);
      for (std::uint32_t d = 0; d < nd; ++d)
        t.dims[d] = cur.ReadScalar<std::uint64_t>();
      t.src_type = cur.ReadScalar<std::uint32_t>();
      t.src_offset = cur.ReadScalar<std::uint64_t>();
      t.src_bytes = EncodedBytes(t.src_type, t.Elements());
      if (EndsWith(t.name, ".attn_gate.weight")) {
        const int il = ParseBlockIndex(t.name);
        if (il >= 0)
          gdp_layers.insert(il);
      }
    }
    const std::uint64_t src_data_start = AlignUp(cur.offset(), alignment);

    std::uint64_t dst_off = 0;
    std::size_t n_iq4 = 0, n_q8 = 0, n_mx = 0, n_f32 = 0;
    std::uint64_t b_iq4 = 0, b_q8 = 0, b_mx = 0, b_f32 = 0;
    for (auto& t : tensors) {
      t.dst_type = ChooseTargetType(t, preset, gdp_layers);
      t.dst_bytes = EncodedBytes(t.dst_type, t.Elements());
      t.dst_offset = dst_off;
      dst_off = AlignUp(dst_off + t.dst_bytes, alignment);
      if (t.dst_type == static_cast<std::uint32_t>(GgmlType::kIQ4_NL)) {
        ++n_iq4;
        b_iq4 += t.dst_bytes;
      } else if (t.dst_type == static_cast<std::uint32_t>(GgmlType::kQ8_0)) {
        ++n_q8;
        b_q8 += t.dst_bytes;
      } else if (t.dst_type == static_cast<std::uint32_t>(GgmlType::kMXFP4)) {
        ++n_mx;
        b_mx += t.dst_bytes;
      } else {
        ++n_f32;
        b_f32 += t.dst_bytes;
      }
    }

    std::printf(
        "strigid-quantize-dense (%s): %llu tensors (%zu GDP blocks detected)\n"
        "  IQ4_NL : %4zu tensors (%6.2f GiB)\n"
        "  Q8_0   : %4zu tensors (%6.2f GiB)\n"
        "  MXFP4  : %4zu tensors (%6.2f GiB)\n"
        "  F32    : %4zu tensors (%6.2f GiB)\n",
        preset_str.c_str(), static_cast<unsigned long long>(n_tensors),
        gdp_layers.size(), n_iq4, static_cast<double>(b_iq4) / (1ull << 30),
        n_q8, static_cast<double>(b_q8) / (1ull << 30), n_mx,
        static_cast<double>(b_mx) / (1ull << 30), n_f32,
        static_cast<double>(b_f32) / (1ull << 30));
    std::fflush(stdout);

    const std::string tmp_path = out_path + ".part";
    const int out_fd =
        ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (out_fd < 0)
      throw std::runtime_error("cannot open output GGUF: " + tmp_path);

    // 1. Write GGUF header + verbatim metadata KV section + updated tensor infos.
    std::vector<std::uint8_t> hdr;
    hdr.reserve(static_cast<std::size_t>((kv_end - kv_start) + 4096));
    AppendVal<std::uint32_t>(&hdr, 0x46554747u);
    AppendVal<std::uint32_t>(&hdr, 3u);
    AppendVal<std::uint64_t>(&hdr, n_tensors);
    AppendVal<std::uint64_t>(&hdr, n_kv);
    {
      std::vector<std::uint8_t> kv_raw(static_cast<std::size_t>(kv_end - kv_start));
      ReadExact(in_fd, kv_raw.data(), kv_raw.size(), kv_start);
      hdr.insert(hdr.end(), kv_raw.begin(), kv_raw.end());
    }
    for (const auto& t : tensors) {
      AppendString(&hdr, t.name);
      AppendVal<std::uint32_t>(&hdr, static_cast<std::uint32_t>(t.dims.size()));
      for (auto d : t.dims)
        AppendVal<std::uint64_t>(&hdr, d);
      AppendVal<std::uint32_t>(&hdr, t.dst_type);
      AppendVal<std::uint64_t>(&hdr, t.dst_offset);
    }
    const std::uint64_t dst_data_start = AlignUp(hdr.size(), alignment);
    hdr.resize(static_cast<std::size_t>(dst_data_start), 0);
    WriteExact(out_fd, hdr.data(), hdr.size());
    hdr.clear();
    hdr.shrink_to_fit();

    // 2. Stream tensors in chunked windows (<= 64 MiB elements per chunk) so
    // peak RAM stays < 384 MiB even alongside a running 95B model.
    constexpr std::size_t kChunkElems = 32ull * 1024 * 1024;  // 32M elems
    std::vector<std::uint8_t> raw_buf;
    std::vector<float> f32_buf;
    std::vector<std::uint8_t> out_buf;
    std::uint64_t written_off = 0;

    for (std::size_t ti = 0; ti < tensors.size(); ++ti) {
      const auto& t = tensors[ti];
      if (t.dst_offset > written_off) {
        const std::vector<std::uint8_t> pad(
            static_cast<std::size_t>(t.dst_offset - written_off), 0);
        WriteExact(out_fd, pad.data(), pad.size());
        written_off = t.dst_offset;
      }

      if (t.src_type == t.dst_type) {
        constexpr std::size_t kCopyBytes = 64ull << 20;
        raw_buf.resize(std::min<std::uint64_t>(t.src_bytes, kCopyBytes));
        std::uint64_t rem = t.src_bytes;
        std::uint64_t soff = src_data_start + t.src_offset;
        while (rem > 0) {
          const auto step =
              static_cast<std::size_t>(std::min<std::uint64_t>(rem, kCopyBytes));
          ReadExact(in_fd, raw_buf.data(), step, soff);
          WriteExact(out_fd, raw_buf.data(), step);
          soff += step;
          rem -= step;
        }
        written_off += t.dst_bytes;
        continue;
      }

      // Decode BF16 / F16 / Q8_0 -> F32 in chunks of kChunkElems (multiple of 32)
      // and encode to F32 / Q8_0 / IQ4_NL in parallel with OpenMP.
      const std::uint64_t total_elems = t.Elements();
      std::uint64_t done_elems = 0;
      while (done_elems < total_elems) {
        const std::size_t step_elems = static_cast<std::size_t>(
            std::min<std::uint64_t>(total_elems - done_elems, kChunkElems));
        const std::uint64_t step_src_bytes =
            EncodedBytes(t.src_type, step_elems);
        const std::uint64_t step_src_off =
            src_data_start + t.src_offset +
            EncodedBytes(t.src_type, done_elems);
        raw_buf.resize(static_cast<std::size_t>(step_src_bytes));
        ReadExact(in_fd, raw_buf.data(), raw_buf.size(), step_src_off);

        f32_buf.resize(step_elems);
        if (t.src_type == static_cast<std::uint32_t>(GgmlType::kBF16)) {
          const auto* src16 =
              reinterpret_cast<const std::uint16_t*>(raw_buf.data());
#pragma omp parallel for schedule(static)
          for (std::ptrdiff_t i = 0;
               i < static_cast<std::ptrdiff_t>(step_elems); ++i)
            f32_buf[static_cast<std::size_t>(i)] =
                Bf16ToF32(src16[static_cast<std::size_t>(i)]);
        } else if (t.src_type == static_cast<std::uint32_t>(GgmlType::kF16)) {
          const auto* src16 =
              reinterpret_cast<const std::uint16_t*>(raw_buf.data());
#pragma omp parallel for schedule(static)
          for (std::ptrdiff_t i = 0;
               i < static_cast<std::ptrdiff_t>(step_elems); ++i)
            f32_buf[static_cast<std::size_t>(i)] =
                Fp16ToF32(src16[static_cast<std::size_t>(i)]);
        } else if (t.src_type == static_cast<std::uint32_t>(GgmlType::kQ8_0)) {
          const auto* blks =
              reinterpret_cast<const BlockQ8_0*>(raw_buf.data());
          const std::ptrdiff_t nb =
              static_cast<std::ptrdiff_t>(step_elems / 32);
#pragma omp parallel for schedule(static)
          for (std::ptrdiff_t b = 0; b < nb; ++b) {
            const float d = Fp16ToF32(blks[b].d);
            for (int j = 0; j < 32; ++j)
              f32_buf[static_cast<std::size_t>(b * 32 + j)] =
                  d * static_cast<float>(blks[b].qs[j]);
          }
        } else {
          throw std::runtime_error("unsupported source type " +
                                   std::to_string(t.src_type) + " on " +
                                   t.name);
        }

        if (t.dst_type == static_cast<std::uint32_t>(GgmlType::kF32)) {
          WriteExact(out_fd, f32_buf.data(), step_elems * sizeof(float));
        } else if (t.dst_type == static_cast<std::uint32_t>(GgmlType::kQ8_0)) {
          const std::ptrdiff_t nb =
              static_cast<std::ptrdiff_t>(step_elems / 32);
          out_buf.resize(static_cast<std::size_t>(nb) * sizeof(BlockQ8_0));
          auto* dst = reinterpret_cast<BlockQ8_0*>(out_buf.data());
#pragma omp parallel for schedule(static)
          for (std::ptrdiff_t b = 0; b < nb; ++b)
            QuantizeBlockQ8_0(f32_buf.data() + b * 32, dst + b);
          WriteExact(out_fd, out_buf.data(), out_buf.size());
        } else if (t.dst_type ==
                   static_cast<std::uint32_t>(GgmlType::kIQ4_NL)) {
          const std::ptrdiff_t nb =
              static_cast<std::ptrdiff_t>(step_elems / 32);
          out_buf.resize(static_cast<std::size_t>(nb) * sizeof(BlockIq4Nl));
          auto* dst = reinterpret_cast<BlockIq4Nl*>(out_buf.data());
#pragma omp parallel for schedule(static)
          for (std::ptrdiff_t b = 0; b < nb; ++b)
            QuantizeBlockIq4Nl(f32_buf.data() + b * 32, dst + b);
          WriteExact(out_fd, out_buf.data(), out_buf.size());
        } else {
          throw std::runtime_error("unexpected target type on " + t.name);
        }
        done_elems += step_elems;
      }
      written_off += t.dst_bytes;
      if ((ti + 1) % 100 == 0 || ti + 1 == tensors.size()) {
        std::printf("  [%4zu/%4zu] %.2f GiB written (%s)\n", ti + 1,
                    tensors.size(),
                    static_cast<double>(written_off) / (1ull << 30),
                    t.name.c_str());
        std::fflush(stdout);
      }
    }

    if (::fsync(out_fd) != 0)
      throw std::runtime_error("fsync failed");
    ::close(out_fd);
    ::close(in_fd);
    if (::rename(tmp_path.c_str(), out_path.c_str()) != 0)
      throw std::runtime_error("rename failed: " + out_path);

    std::printf("DONE: %s (%.2f GiB total)\n", out_path.c_str(),
                static_cast<double>(dst_data_start + written_off) /
                    (1ull << 30));
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "strigid-quantize-dense: ERROR: %s\n", ex.what());
    return 1;
  }
}
