// strigid-tokenize: Tokenize one or more UTF-8 text/code corpus files using
// NemoChonk's exact Tekken GGUF BPE vocabulary (`parse_special = false`) into
// binary `int32_t` token-ID streams for `strigid-ngram-build`.
//
// Usage:
//   strigid-tokenize --model MODEL.gguf --out corpus.ids file1.txt [file2.cpp ...]

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"

int main(int argc, char** argv) {
  std::string model_path;
  std::filesystem::path out_path;
  bool parse_special = false;
  std::vector<std::filesystem::path> inputs;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if ((arg == "--model" || arg == "-m") && i + 1 < argc) {
      model_path = argv[++i];
    } else if ((arg == "--out" || arg == "-o") && i + 1 < argc) {
      out_path = argv[++i];
    } else if (arg == "--parse-special") {
      parse_special = true;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: strigid-tokenize --model MODEL.gguf --out TOKENS.ids "
                   "[--parse-special] TEXT_FILES...\n";
      return 0;
    } else {
      inputs.emplace_back(arg);
    }
  }

  if (model_path.empty() || out_path.empty() || inputs.empty()) {
    std::cerr << "Usage: strigid-tokenize --model MODEL.gguf --out TOKENS.ids "
                 "[--parse-special] TEXT_FILES...\n";
    return 2;
  }

  std::string err;
  const auto tok = nemochonk::text::Tokenizer::CreateFromGguf(model_path, &err);
  if (!tok) {
    std::cerr << "Error loading tokenizer from '" << model_path
              << "': " << err << "\n";
    return 1;
  }

  std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    std::cerr << "Error: cannot open output '" << out_path.string() << "'\n";
    return 1;
  }

  std::size_t total_tokens = 0;
  std::size_t total_bytes = 0;
  std::vector<nemochonk::text::TokenId> raw_ids;
  std::vector<std::int32_t> i32_ids;

  for (const auto& p : inputs) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) {
      std::cerr << "Error: cannot read '" << p.string() << "'\n";
      return 1;
    }
    const std::string text((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    total_bytes += text.size();
    raw_ids.clear();
    tok->Encode(text, parse_special, &raw_ids);
    i32_ids.resize(raw_ids.size());
    for (std::size_t k = 0; k < raw_ids.size(); ++k)
      i32_ids[k] = static_cast<std::int32_t>(raw_ids[k]);
    if (!i32_ids.empty()) {
      out.write(reinterpret_cast<const char*>(i32_ids.data()),
                static_cast<std::streamsize>(i32_ids.size() *
                                             sizeof(std::int32_t)));
    }
    total_tokens += i32_ids.size();
  }

  if (!out.good()) {
    std::cerr << "Error: failed writing '" << out_path.string() << "'\n";
    return 1;
  }
  std::cout << "strigid-tokenize: encoded " << inputs.size() << " file(s) ("
            << total_bytes << " bytes -> " << total_tokens << " tokens) into "
            << out_path.string() << "\n";
  return 0;
}
