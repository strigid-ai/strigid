#ifndef GUFO_SERVING_TEXT_THINKING_ANSWER_ROOM_HPP_
#define GUFO_SERVING_TEXT_THINKING_ANSWER_ROOM_HPP_

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string_view>

namespace gufo::server {

/// Answer-room guard for reasoning models (`STRIGID_THINKING_ANSWER_ROOM` /
/// `HALOGEN_THINKING_ANSWER_ROOM` / `--thinking-answer-room`).
///
/// Ensures a request with a bounded `max_tokens` reserves enough room after
/// closing the thinking block (`[/THINK]` or `</think>`) to finish its answer
/// or tool call with `finish_reason="stop"` / `"tool_calls"` rather than
/// hitting `finish_reason="length"` mid-thought.
///
/// Default policy (`min_room_tokens = 1024`, `fraction_percent = 15`):
///   - When `max_tokens > min_room_tokens`:
///       reserved = max(min_room_tokens, ceil(0.15 * max_tokens))
///       (e.g. `max_tokens = 1500` reserves `1024` answer tokens and caps
///        thinking at `1500 - 1024 = 476` tokens).
///   - When `max_tokens <= min_room_tokens` (such as `max_tokens = 600` on
///     tool-call benchmarks):
///       reserved = min(max_tokens, max(256, ceil(0.68 * max_tokens)))
///       (e.g. `max_tokens = 600` reserves `408` tokens for the tool call JSON
///        and caps thinking at `192` tokens).
struct ThinkingAnswerRoomConfig {
  bool enabled{true};
  std::size_t min_room_tokens{1024};
  std::size_t fraction_percent{15};

  [[nodiscard]] static std::optional<ThinkingAnswerRoomConfig> ParseSpec(
      std::string_view spec) noexcept {
    while (!spec.empty() && (spec.front() == ' ' || spec.front() == '\t'))
      spec.remove_prefix(1);
    while (!spec.empty() && (spec.back() == ' ' || spec.back() == '\t'))
      spec.remove_suffix(1);
    if (spec.empty() || spec == "auto" || spec == "on" || spec == "true") {
      return ThinkingAnswerRoomConfig{.enabled = true, .min_room_tokens = 1024};
    }
    if (spec == "0" || spec == "off" || spec == "false" || spec == "none") {
      return ThinkingAnswerRoomConfig{.enabled = false, .min_room_tokens = 0};
    }
    std::size_t value = 0;
    const auto [end, ec] =
        std::from_chars(spec.data(), spec.data() + spec.size(), value);
    if (ec != std::errc{} || end != spec.data() + spec.size())
      return std::nullopt;
    if (value == 0)
      return ThinkingAnswerRoomConfig{.enabled = false, .min_room_tokens = 0};
    // "1" in env vars (`STRIGID_THINKING_ANSWER_ROOM=1`) means enable with the
    // standard 1024-token minimum room rather than a 1-token room.
    if (value == 1)
      return ThinkingAnswerRoomConfig{.enabled = true, .min_room_tokens = 1024};
    return ThinkingAnswerRoomConfig{.enabled = true, .min_room_tokens = value};
  }

  [[nodiscard]] static ThinkingAnswerRoomConfig ResolveFromEnv(
      std::optional<ThinkingAnswerRoomConfig> cli_override = std::nullopt,
      bool default_enabled = false) noexcept {
    if (cli_override.has_value())
      return *cli_override;
    for (const char* var :
         {"STRIGID_THINKING_ANSWER_ROOM", "HALOGEN_THINKING_ANSWER_ROOM"}) {
      if (const char* raw = std::getenv(var); raw != nullptr && *raw != '\0') {
        if (const auto parsed = ParseSpec(raw))
          return *parsed;
      }
    }
    return ThinkingAnswerRoomConfig{.enabled = default_enabled,
                                    .min_room_tokens = 1024};
  }
};

/// Computes the effective reasoning budget for a request given:
/// - `requested_budget`: explicit per-request or server `--reasoning-budget`
/// - `max_tokens`: generation limit for the request (`0` = unbounded)
/// - `thinking_enabled`: `request.reasoning.enabled` (`false` = explicitly off)
/// - `room_cfg`: answer-room configuration
[[nodiscard]] inline std::optional<std::size_t> EffectiveReasoningBudget(
    std::optional<std::size_t> requested_budget, std::size_t max_tokens,
    std::optional<bool> thinking_enabled,
    const ThinkingAnswerRoomConfig& room_cfg) noexcept {
  if (thinking_enabled == false) {
    return requested_budget;
  }
  if (!room_cfg.enabled || max_tokens == 0) {
    return requested_budget;
  }
  // Only apply answer-room clamping when either a reasoning budget is active or
  // answer-room protection is explicitly enabled on a bounded request.
  //
  // Strictly monotonic piecewise-linear thinking cap (`room_cap(m+1) >=
  // room_cap(m)` for every `m >= 1`, never 0 since Gufo treats `0` as
  // unlimited, and always `< max_tokens` for `max_tokens >= 2`):
  //   - `m <= 2`: 1 thinking token
  //   - `3 <= m <= 256` (e.g. 200-token coding-agent turns): ~16% (`200 -> 32`,
  //     `256 -> 40`), reserving >= 84% for tool-call JSON
  //   - `257 <= m <= min_room` (e.g. 600-token tool-call benchmark): smooth
  //     ramp `40 + 0.32 * (m - 256)` (`600 -> 150`, `1024 -> 285`), reserving
  //     >= 72% for answer/tool JSON with zero cliff at 257 or 1025
  //   - `m > min_room`: `max(boundary_cap, m - max(min_room, ceil(frac * m)))`
  //     (`1500 -> 476`, `2048 -> 1024`, smoothly rising without a 1025 cliff).
  std::size_t room_cap = 1;
  if (max_tokens <= 2) {
    room_cap = 1;
  } else if (max_tokens <= 256) {
    room_cap = std::max<std::size_t>(1, (max_tokens * 16) / 100);
  } else {
    const std::size_t boundary = std::max<std::size_t>(256, room_cfg.min_room_tokens);
    const std::size_t cap_at_256 = (std::size_t{256} * 16) / 100;  // 40
    if (max_tokens <= boundary) {
      room_cap = cap_at_256 + ((max_tokens - 256) * 32) / 100;
      room_cap = std::min(room_cap, max_tokens - 16);
    } else {
      const std::size_t boundary_cap =
          std::min(boundary - 16, cap_at_256 + ((boundary - 256) * 32) / 100);
      const std::size_t proportional =
          (max_tokens * room_cfg.fraction_percent + 99) / 100;
      const std::size_t reserved =
          std::max(room_cfg.min_room_tokens, proportional);
      const std::size_t above =
          max_tokens > reserved ? (max_tokens - reserved) : 1;
      room_cap = std::min(max_tokens - 1, std::max(boundary_cap, above));
    }
  }
  room_cap = std::max<std::size_t>(1, room_cap);
  if (requested_budget.has_value()) {
    return std::min(*requested_budget, room_cap);
  }
  return room_cap;
}

/// Computes the effective reasoning budget for a chat request, unifying:
/// - Explicit thinking-off (`requested_thinking_enabled == false`, e.g.
///   `reasoning_effort: "none"` / `"off"`, `chat_template_kwargs.enable_thinking:
///   false`, or `thinking.type: "disabled"`) on models whose chat template still
///   allows opening a thinking block (`!output_is_content`, such as NemoChonk):
///   forces `reasoning_budget = 0` so any `[THINK]` opener is closed immediately
///   with `[/THINK]` (0 reasoning tokens), overriding server `--reasoning-budget`.
/// - Normal requests on `!output_is_content` models: applies answer-room clamping
///   via `EffectiveReasoningBudget` so bounded `max_tokens` replies never
///   truncate inside `[THINK]`.
/// - Native no-think templates (`output_is_content == true`): returns
///   `std::nullopt` (no reasoning budget sampler needed).
[[nodiscard]] inline std::optional<std::size_t> ResolveChatReasoningBudget(
    std::optional<std::size_t> requested_budget, std::size_t max_tokens,
    std::optional<bool> requested_thinking_enabled, bool output_is_content,
    const ThinkingAnswerRoomConfig& room_cfg) noexcept {
  if (output_is_content) {
    return std::nullopt;
  }
  if (requested_thinking_enabled == false) {
    return std::size_t{0};
  }
  return EffectiveReasoningBudget(requested_budget, max_tokens,
                                  std::optional<bool>(true), room_cfg);
}

}  // namespace gufo::server

#endif  // GUFO_SERVING_TEXT_THINKING_ANSWER_ROOM_HPP_
