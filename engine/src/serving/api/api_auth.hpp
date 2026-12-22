#ifndef GUFO_SERVING_API_API_AUTH_HPP_
#define GUFO_SERVING_API_API_AUTH_HPP_

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::server {

/// Constant-time Bearer / x-api-key authenticator for `gufo serve`.
///
/// Accepts either plain line-delimited secret files (such as
/// `/run/halogen-api-keys` written by `llm-engine prestart`) or `KEY_*=secret`
/// environment-style files (`/etc/llama-swap/keys.env`). When enabled, public
/// probe routes (`/health`, `/ready`, `/metrics`, and `OPTIONS` preflights)
/// remain unauthenticated for local health/scrape daemons while all model and
/// management endpoints require a valid key.
class ApiKeyStore {
public:
  ApiKeyStore() = default;

  /// Parses keys from in-memory file contents. Fails (returns nullopt and sets
  /// `*error`) if zero valid keys are found.
  [[nodiscard]] static std::optional<ApiKeyStore> ParseContent(
      std::string_view content, std::string_view source_label,
      std::string* error);

  /// Loads keys from `path`. Fails closed if the file cannot be opened or
  /// yields zero keys.
  [[nodiscard]] static std::optional<ApiKeyStore> LoadFromFile(
      const std::filesystem::path& path, std::string* error);

  /// Resolves `explicit_path`, falling back to `STRIGID_API_KEY_FILE`,
  /// `HALOGEN_API_KEY_FILE`, then `GUFO_API_KEY_FILE`. When none is set,
  /// returns an empty (disabled) store.
  [[nodiscard]] static std::optional<ApiKeyStore> LoadFromConfigOrEnv(
      std::string_view explicit_path, std::string* error);

  [[nodiscard]] bool enabled() const noexcept { return !keys_.empty(); }
  [[nodiscard]] std::size_t key_count() const noexcept { return keys_.size(); }

  /// True for CORS preflights (`OPTIONS`) and unauthenticated liveness,
  /// readiness, and Prometheus scrape endpoints.
  [[nodiscard]] static bool IsPublicProbeRoute(std::string_view method,
                                               std::string_view path) noexcept;

  /// Extracts a token from `Authorization: Bearer <token>` or `x-api-key` and
  /// validates it in constant time across all loaded keys. Returns true when
  /// authentication is disabled (`!enabled()`).
  [[nodiscard]] bool AuthorizeHeaders(
      std::span<const std::pair<std::string, std::string>> headers)
      const noexcept;

  /// Constant-time check of a single candidate secret against all loaded keys.
  [[nodiscard]] bool MatchesKey(std::string_view candidate) const noexcept;

private:
  std::vector<std::string> keys_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_API_AUTH_HPP_
