// strigid-ngram-build: Build an mmap-ready `.sngram` continuation table from one
// or more raw int32_t token-ID files or `--ascii` integer token streams (such
// as `nemochonk_nano_tokenize` or `llama-tokenize --ids --no-bos`).
//
// Usage:
//   strigid-ngram-build --buckets 4194304 --out model.sngram corpus1.ids ...
//   strigid-ngram-build --ascii --buckets 4194304 --out model.sngram ids.txt ...

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/nemochonk_nano/strigid_speculative_lookup.hpp"

namespace {

bool ReadBinaryTokenFile(const std::filesystem::path& path,
                         std::vector<std::int32_t>* out, std::string* error) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    *error = "cannot open token file '" + path.string() + "'";
    return false;
  }
  const auto bytes = static_cast<std::size_t>(in.tellg());
  if (bytes % sizeof(std::int32_t) != 0) {
    *error = "token file '" + path.string() + "' size is not a multiple of 4";
    return false;
  }
  out->resize(bytes / sizeof(std::int32_t));
  in.seekg(0);
  in.read(reinterpret_cast<char*>(out->data()),
          static_cast<std::streamsize>(bytes));
  if (!in.good() && !in.eof()) {
    *error = "failed reading '" + path.string() + "'";
    return false;
  }
  return true;
}

bool ParseAsciiTokens(std::string_view buf, std::vector<std::int32_t>* out) {
  out->clear();
  out->reserve(buf.size() / 4 + 16);
  std::size_t i = 0;
  const std::size_t n = buf.size();
  while (i < n) {
    const char c = buf[i];
    const bool neg = (c == '-' && i + 1 < n && buf[i + 1] >= '0' &&
                      buf[i + 1] <= '9');
    if (!neg && (c < '0' || c > '9')) {
      ++i;
      continue;
    }
    const std::size_t start = i;
    if (neg)
      ++i;
    while (i < n && buf[i] >= '0' && buf[i] <= '9')
      ++i;
    std::int32_t val = 0;
    const auto [end, ec] =
        std::from_chars(buf.data() + start, buf.data() + i, val);
    if (ec == std::errc{} && end == buf.data() + i && val >= 0)
      out->push_back(val);
  }
  return true;
}

bool ReadAsciiTokenFile(const std::filesystem::path& path,
                        std::vector<std::int32_t>* out, std::string* error) {
  if (path == "-") {
    const std::string text((std::istreambuf_iterator<char>(std::cin)),
                           std::istreambuf_iterator<char>());
    return ParseAsciiTokens(text, out);
  }
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    *error = "cannot open ascii token file '" + path.string() + "'";
    return false;
  }
  const std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  return ParseAsciiTokens(text, out);
}

}  // namespace

int main(int argc, char** argv) {
  std::size_t buckets = 1048576;
  bool ascii_mode = false;
  std::filesystem::path out_path;
  std::vector<std::filesystem::path> inputs;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--ascii") {
      ascii_mode = true;
    } else if ((arg == "--buckets" || arg == "-b") && i + 1 < argc) {
      const std::string_view v(argv[++i]);
      const auto [end, ec] =
          std::from_chars(v.data(), v.data() + v.size(), buckets);
      if (ec != std::errc{} || end != v.data() + v.size()) {
        std::cerr << "Error: invalid --buckets '" << v << "'\n";
        return 2;
      }
    } else if ((arg == "--out" || arg == "-o") && i + 1 < argc) {
      out_path = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: strigid-ngram-build [--ascii] [--buckets POW2] --out "
                   "FILE.sngram TOKENS...\n";
      return 0;
    } else {
      inputs.emplace_back(arg);
    }
  }

  if (out_path.empty() || inputs.empty()) {
    std::cerr << "Usage: strigid-ngram-build [--ascii] [--buckets POW2] --out "
                 "FILE.sngram TOKENS...\n";
    return 2;
  }

  std::vector<std::vector<std::int32_t>> storage;
  storage.reserve(inputs.size());
  std::size_t total_tokens = 0;
  for (const auto& p : inputs) {
    std::vector<std::int32_t> seq;
    std::string err;
    const bool ok = ascii_mode ? ReadAsciiTokenFile(p, &seq, &err)
                               : ReadBinaryTokenFile(p, &seq, &err);
    if (!ok) {
      std::cerr << "Error: " << err << "\n";
      return 1;
    }
    total_tokens += seq.size();
    storage.push_back(std::move(seq));
  }

  std::vector<std::span<const std::int32_t>> spans;
  spans.reserve(storage.size());
  for (const auto& seq : storage)
    spans.emplace_back(seq);

  std::string err;
  if (!gufo::models::nemochonk::strigid::StrigidNgramTable::BuildToFile(
          spans, buckets, out_path, &err)) {
    std::cerr << "Error: " << err << "\n";
    return 1;
  }
  std::cout << "strigid-ngram-build: wrote " << out_path.string() << " ("
            << buckets << " buckets, " << total_tokens << " corpus tokens)\n";
  return 0;
}
