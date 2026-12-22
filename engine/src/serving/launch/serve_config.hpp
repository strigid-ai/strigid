#ifndef GUFO_SERVING_LAUNCH_SERVE_CONFIG_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_CONFIG_HPP_

// The parts of a `gufo serve` configuration every modality shares, and the
// result a launch returns. The modality configurations live with their
// launchers in the serving contexts; serve_launch.hpp combines them.
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/api_auth.hpp"

namespace gufo::server {

/// Listener, limit and logging options every modality shares.
struct ServeServerConfig {
  std::string host = "127.0.0.1";
  int port = 8080;
  std::size_t session_count = 1;
  std::size_t max_connections = 16;
  std::size_t max_request_body_bytes =
      static_cast<std::size_t>(128) * 1024 * 1024;
  /// `-v/--verbose`: shorthand for `--log-level=debug`.
  bool verbose = false;
  /// `--log-level`, when given. Together with `verbose` it is a conflict.
  std::optional<LogLevel> log_level;
  /// `--api-key-file`, when given on the command line.
  std::string api_key_file;
  /// Resolved API keys (`--api-key-file` or `STRIGID_API_KEY_FILE` /
  /// `HALOGEN_API_KEY_FILE` / `GUFO_API_KEY_FILE`).
  ApiKeyStore api_keys;
};

/// Provider-declared options as captured on the command line: tokens in
/// `ext::ParseOptions` form for `command`.
struct ServeProviderOptions {
  std::string command;
  std::vector<std::string> tokens;
};

struct ServeResult {
  int exit_code = 0;
  /// The front end prints the modality's usage after the error.
  bool print_usage = false;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_SERVE_CONFIG_HPP_
