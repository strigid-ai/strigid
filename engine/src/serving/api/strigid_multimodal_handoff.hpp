#ifndef GUFO_SERVING_API_STRIGID_MULTIMODAL_HANDOFF_HPP_
#define GUFO_SERVING_API_STRIGID_MULTIMODAL_HANDOFF_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/serving/api/api_routes.hpp"

namespace gufo::server {

/// Reads Linux `/proc/meminfo` `MemAvailable` (or returns nullopt on platforms
/// without `/proc/meminfo`). Exposed for unit tests.
[[nodiscard]] std::optional<std::uint64_t> ParseProcMemAvailableBytes(
    std::string_view meminfo_text) noexcept;
[[nodiscard]] std::optional<std::uint64_t> ReadHostMemAvailableBytes() noexcept;

/// Two-stage unified-memory arbiter for AMD Strix Halo (128 GB LPDDR5X).
///
/// Guarantees that co-resident media hand-off jobs (`MiniMax-H3-Image`) never
/// breach the 6 GiB host `MemAvailable` safety floor:
///   1. Checks current `MemAvailable` against `target_free_bytes` (default
///      16 GiB).
///   2. Invokes an optional host-RAM cache trim hook if below `target_free`.
///   3. Refuses admission (`AdmitResult::allowed == false`) if `MemAvailable`
///      remains below `hard_floor_bytes + estimated_job_bytes` (or below
///      `hard_floor_bytes` alone when `estimated_job_bytes == 0`).
class StrigidMemoryArbiter {
public:
  using MemorySampler = std::function<std::optional<std::uint64_t>()>;
  using PressureReliever = std::function<void(std::uint64_t bytes_needed)>;
  using TwoTierPressureReliever = std::function<void(
      std::uint64_t required_avail_bytes, std::uint64_t desired_avail_bytes)>;

  struct Config {
    std::uint64_t hard_floor_bytes{static_cast<std::uint64_t>(6144) * 1024 *
                                   1024};  // 6 GiB host safety floor
    std::uint64_t target_free_bytes{static_cast<std::uint64_t>(16384) * 1024 *
                                    1024};  // 16 GiB pre-diffusion target
    static Config FromEnv() noexcept;
  };

  struct AdmitResult {
    bool allowed{true};
    bool trimmed_cache{false};
    std::optional<std::uint64_t> available_bytes{};
    std::string reason{};
  };

  explicit StrigidMemoryArbiter(
      Config config = Config::FromEnv(),
      MemorySampler sampler = &ReadHostMemAvailableBytes,
      PressureReliever reliever = {});

  [[nodiscard]] static StrigidMemoryArbiter WithTwoTierReliever(
      Config config, MemorySampler sampler,
      TwoTierPressureReliever two_tier_reliever);

  [[nodiscard]] AdmitResult CheckAndPrepare(
      std::uint64_t estimated_job_bytes = 0,
      std::uint64_t relief_headroom_bytes = 0) const;

  [[nodiscard]] const Config& config() const noexcept { return config_; }

private:
  Config config_;
  MemorySampler sampler_;
  PressureReliever reliever_;
  TwoTierPressureReliever two_tier_reliever_;
};

/// Tuning options for polling asynchronous scheduler-thread prompt-cache
/// eviction (`TextRunnerPool::RequestHostMemoryReserve`, applied on `Idle()`).
struct HostMemoryReliefWaitOptions {
  std::uint64_t max_wait_ms{15000};
  std::uint64_t poll_ms{200};
  std::uint64_t initial_grace_ms{4000};
  std::uint64_t stagnant_ms{3000};
  std::uint64_t floor_settled_ms{1000};
  std::uint64_t progress_step_bytes{static_cast<std::uint64_t>(64) << 20};

  static HostMemoryReliefWaitOptions FromEnv() noexcept;
};

/// Polls asynchronous host-RAM/GTT prompt-cache pressure relief until:
///   1. `MemAvailable >= desired_avail_bytes` (returns immediately),
///   2. `MemAvailable >= required_avail_bytes` and progress has settled for
///      `floor_settled_ms` (default 1.0 s) — fast-admitting once all
///      reclaimable cache has freed and the safety floor is satisfied without
///      waiting for unreachable extra headroom, or
///   3. While still below `required_avail_bytes`, no `>64 MiB` gain occurs for
///      `initial_grace_ms + stagnant_ms` before first progress (default 7.0 s,
///      covering an in-flight chat decode step + first ROCm GTT `hipFree`) or
///      for `stagnant_ms` after progress begins (default 3.0 s, covering
///      multi-pass 1.0–1.6 s `hipFree` calls across `Idle()` ticks), or
///      `max_wait_ms` (default 15.0 s) expires.
std::uint64_t WaitForHostMemoryRelief(
    std::uint64_t required_avail_bytes, std::uint64_t desired_avail_bytes,
    const StrigidMemoryArbiter::MemorySampler& sampler,
    const std::function<void(std::uint64_t target_avail_bytes)>& request_fn,
    const std::function<void(std::chrono::milliseconds)>& sleep_fn = {},
    HostMemoryReliefWaitOptions opts = HostMemoryReliefWaitOptions::FromEnv());

/// Hand-off service for `POST /v1/images/generations` and
/// `POST /v1/images/edits` backed by `MiniMax-H3-Image` (`sd-server` `#2324`
/// or an OpenAI-compatible image backend on loopback).
///
/// Environment configuration:
///   - `STRIGID_IMAGE_BACKEND_URL`: upstream image worker base URL
///     (e.g. `http://127.0.0.1:18733`)
///   - `STRIGID_IMAGE_MODEL_ID`: advertised model ID (default `minimax-h3-image`)
///   - `STRIGID_MINIMAX_H3_DEFAULT_STEPS`: default distilled steps (default `6`)
///   - `STRIGID_MINIMAX_H3_DEFAULT_CFG`: default CFG scale (default `1.0`)
///   - `STRIGID_SD_SERVER_BIN` + `STRIGID_MINIMAX_H3_DIT` (+ optional
///     `STRIGID_MINIMAX_H3_LLM`, `STRIGID_MINIMAX_H3_VAE`,
///     `STRIGID_IMAGE_IDLE_TTL_SEC`): on-demand managed `sd-server` subprocess
///     with automatic idle teardown so DiT/encoder memory returns to the OS.
class StrigidImageHandoffService {
public:
  using TransportFn = std::function<HttpResponse(
      std::string_view method, std::string_view url,
      std::string_view content_type, std::string_view body,
      std::uint64_t timeout_ms)>;

  struct Options {
    std::string backend_url;
    std::string model_id{"minimax-h3-image"};
    int default_steps{6};
    double default_cfg_scale{1.0};
    std::uint64_t request_timeout_ms{300000};
    std::string sd_server_bin;
    std::string dit_path;
    std::string llm_path;
    std::string vae_path;
    int managed_port{18733};
    std::chrono::seconds idle_ttl{300};
    std::uint64_t cold_job_bytes{static_cast<std::uint64_t>(34816) * 1024ULL *
                                 1024ULL};
    std::uint64_t cold_relief_headroom_bytes{static_cast<std::uint64_t>(16384) *
                                             1024ULL * 1024ULL};
    std::uint64_t warm_job_bytes{static_cast<std::uint64_t>(2048) * 1024ULL *
                                 1024ULL};

    static Options FromEnv();
  };

  explicit StrigidImageHandoffService(
      Options options = Options::FromEnv(),
      StrigidMemoryArbiter arbiter = StrigidMemoryArbiter{},
      TransportFn transport = {});
  ~StrigidImageHandoffService();

  StrigidImageHandoffService(const StrigidImageHandoffService&) = delete;
  StrigidImageHandoffService& operator=(const StrigidImageHandoffService&) = delete;

  [[nodiscard]] bool configured() const noexcept;
  [[nodiscard]] const std::string& model_id() const noexcept {
    return options_.model_id;
  }

  /// Normalizes a JSON `/v1/images/generations` body with MiniMax-H3-Image
  /// distilled defaults (`steps = 6`, `cfg_scale = 1.0`) when omitted.
  [[nodiscard]] std::string NormalizeGenerationJson(
      std::string_view raw_body, std::string* error) const;

  /// Executes `/v1/images/generations` or `/v1/images/edits` under serialized
  /// memory-arbitrated admission.
  [[nodiscard]] HttpResponse HandleRequest(const HttpRequest& req);

  /// Stops any managed child worker immediately, freeing its memory.
  void StopManagedWorker() noexcept;

private:
  bool EnsureManagedWorkerLocked(std::string* error);
  void StopManagedWorkerLocked() noexcept;
  void ArmIdleReaperLocked() noexcept;

  Options options_;
  StrigidMemoryArbiter arbiter_;
  TransportFn transport_;

  mutable std::mutex mutex_;
  int child_pid_{-1};
  std::chrono::steady_clock::time_point last_used_{};
};

/// Tier-2 Vision Relay fallback (`STRIGID_VISION_RELAY_URL`) with SHA-256 LRU
/// caching for text-only checkpoints running without `--mmproj`.
class StrigidVisionRelay {
public:
  using CompletionFn = std::function<std::optional<std::string>(
      std::string_view image_data_url, std::string_view user_prompt,
      std::string* error)>;

  struct Options {
    std::string relay_url;
    std::string relay_model{"qwen3-vl-4b"};
    std::size_t cache_capacity{128};
    std::uint64_t timeout_ms{60000};

    static Options FromEnv();
  };

  explicit StrigidVisionRelay(Options options = Options::FromEnv(),
                            CompletionFn completion_fn = {});

  [[nodiscard]] bool configured() const noexcept {
    return !options_.relay_url.empty() || static_cast<bool>(completion_fn_);
  }
  [[nodiscard]] std::size_t cache_size() const;

  /// Rewrites any `ChatMessage::images` in `chat` into cached structured
  /// `[Visual Grounding ...]` text blocks and clears `message.images`.
  [[nodiscard]] bool GroundChatImages(ChatRequest* chat,
                                      std::string* error) const;

  [[nodiscard]] static const StrigidVisionRelay& GlobalFromEnv();

private:
  [[nodiscard]] std::optional<std::string> LookupCache(
      const std::string& key) const;
  void StoreCache(const std::string& key, std::string value) const;

  Options options_;
  CompletionFn completion_fn_;

  mutable std::mutex cache_mutex_;
  mutable std::list<std::pair<std::string, std::string>> lru_;
  mutable std::unordered_map<
      std::string, std::list<std::pair<std::string, std::string>>::iterator>
      index_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_STRIGID_MULTIMODAL_HANDOFF_HPP_
