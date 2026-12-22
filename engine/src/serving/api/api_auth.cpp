#include "src/serving/api/api_auth.hpp"

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace gufo::server {
namespace {

std::string_view TrimAscii(std::string_view s) noexcept {
  while (!s.empty() &&
         (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' ||
          s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() &&
         (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' ||
          s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

bool EqualsIgnoreCaseAscii(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size())
    return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

bool IsEnvAssignmentName(std::string_view lhs) noexcept {
  if (lhs.empty())
    return false;
  const auto first = static_cast<unsigned char>(lhs.front());
  if (!(std::isalpha(first) || first == '_'))
    return false;
  for (const char ch : lhs) {
    const auto u = static_cast<unsigned char>(ch);
    if (!(std::isalnum(u) || u == '_'))
      return false;
  }
  return true;
}

std::string_view Unquote(std::string_view v) noexcept {
  if (v.size() >= 2 &&
      ((v.front() == '"' && v.back() == '"') ||
       (v.front() == '\'' && v.back() == '\''))) {
    return v.substr(1, v.size() - 2);
  }
  return v;
}

/// Constant-time byte comparison that leaks neither prefix match length nor
/// early-exit branch timing. Lengths fold into `diff` before examining the
/// overlapping span.
bool ConstantTimeEquals(std::string_view secret,
                        std::string_view candidate) noexcept {
  volatile std::size_t diff = secret.size() ^ candidate.size();
  const std::size_t n = secret.size();
  for (std::size_t i = 0; i < n; ++i) {
    const unsigned char a = static_cast<unsigned char>(secret[i]);
    const unsigned char b =
        i < candidate.size() ? static_cast<unsigned char>(candidate[i]) : 0U;
    diff = diff | static_cast<std::size_t>(a ^ b);
  }
  return diff == 0;
}

std::optional<std::string_view> ExtractBearerToken(
    std::string_view auth_value) noexcept {
  auth_value = TrimAscii(auth_value);
  constexpr std::string_view kScheme = "Bearer";
  if (auth_value.size() <= kScheme.size())
    return std::nullopt;
  if (!EqualsIgnoreCaseAscii(auth_value.substr(0, kScheme.size()), kScheme))
    return std::nullopt;
  const char sep = auth_value[kScheme.size()];
  if (sep != ' ' && sep != '\t')
    return std::nullopt;
  const std::string_view token =
      TrimAscii(auth_value.substr(kScheme.size() + 1));
  if (token.empty())
    return std::nullopt;
  return token;
}

}  // namespace

std::optional<ApiKeyStore> ApiKeyStore::ParseContent(
    std::string_view content, std::string_view source_label,
    std::string* error) {
  ApiKeyStore store;
  std::size_t pos = 0;
  while (pos <= content.size()) {
    const std::size_t nl = content.find('\n', pos);
    const std::string_view raw_line =
        nl == std::string_view::npos ? content.substr(pos)
                                     : content.substr(pos, nl - pos);
    std::string_view line = TrimAscii(raw_line);
    if (!line.empty() && line.front() != '#') {
      if (line.starts_with("export ") || line.starts_with("export\t")) {
        line = TrimAscii(line.substr(7));
      }
      if (const std::size_t eq = line.find('='); eq != std::string_view::npos) {
        const std::string_view lhs = TrimAscii(line.substr(0, eq));
        if (IsEnvAssignmentName(lhs)) {
          line = Unquote(TrimAscii(line.substr(eq + 1)));
        }
      } else {
        line = Unquote(line);
      }
      if (!line.empty()) {
        store.keys_.emplace_back(line);
      }
    }
    if (nl == std::string_view::npos)
      break;
    pos = nl + 1;
  }
  if (store.keys_.empty()) {
    if (error != nullptr) {
      *error = "API key file '" + std::string(source_label) +
               "' contains no keys";
    }
    return std::nullopt;
  }
  return store;
}

std::optional<ApiKeyStore> ApiKeyStore::LoadFromFile(
    const std::filesystem::path& path, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (error != nullptr) {
      *error = "cannot open API key file '" + path.string() + "'";
    }
    return std::nullopt;
  }
  std::ostringstream buffer;
  buffer << in.rdbuf();
  if (in.bad()) {
    if (error != nullptr) {
      *error = "failed reading API key file '" + path.string() + "'";
    }
    return std::nullopt;
  }
  return ParseContent(buffer.str(), path.string(), error);
}

std::optional<ApiKeyStore> ApiKeyStore::LoadFromConfigOrEnv(
    std::string_view explicit_path, std::string* error) {
  std::string chosen(TrimAscii(explicit_path));
  if (chosen.empty()) {
    for (const char* var :
         {"STRIGID_API_KEY_FILE", "HALOGEN_API_KEY_FILE", "GUFO_API_KEY_FILE"}) {
      if (const char* val = std::getenv(var); val != nullptr) {
        const std::string_view trimmed = TrimAscii(val);
        if (!trimmed.empty()) {
          chosen.assign(trimmed);
          break;
        }
      }
    }
  }
  if (chosen.empty()) {
    return ApiKeyStore{};
  }
  return LoadFromFile(std::filesystem::path(chosen), error);
}

bool ApiKeyStore::IsPublicProbeRoute(std::string_view method,
                                     std::string_view path) noexcept {
  if (method == "OPTIONS")
    return true;
  if (method != "GET" && method != "HEAD")
    return false;
  if (const auto q = path.find('?'); q != std::string_view::npos)
    path = path.substr(0, q);
  return path == "/" || path == "/health" || path == "/v1/health" ||
         path == "/healthz" || path == "/ready" || path == "/v1/ready" ||
         path == "/readyz" || path == "/metrics" || path == "/v1/metrics";
}

bool ApiKeyStore::MatchesKey(std::string_view candidate) const noexcept {
  if (keys_.empty())
    return true;
  if (candidate.empty())
    return false;
  unsigned int matched = 0U;
  for (const std::string& key : keys_) {
    matched |= static_cast<unsigned int>(ConstantTimeEquals(key, candidate));
  }
  return matched != 0U;
}

bool ApiKeyStore::AuthorizeHeaders(
    std::span<const std::pair<std::string, std::string>> headers)
    const noexcept {
  if (keys_.empty())
    return true;
  std::optional<std::string_view> candidate;
  for (const auto& [name, value] : headers) {
    if (EqualsIgnoreCaseAscii(name, "authorization")) {
      if (const auto bearer = ExtractBearerToken(value)) {
        candidate = *bearer;
        break;
      }
    } else if (!candidate && EqualsIgnoreCaseAscii(name, "x-api-key")) {
      const std::string_view trimmed = TrimAscii(value);
      if (!trimmed.empty())
        candidate = trimmed;
    }
  }
  if (!candidate)
    return false;
  return MatchesKey(*candidate);
}

}  // namespace gufo::server
