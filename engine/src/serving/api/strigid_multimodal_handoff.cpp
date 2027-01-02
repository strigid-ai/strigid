#include "src/serving/api/strigid_multimodal_handoff.hpp"

#include <gufo/http_client.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>

#if !defined(_WIN32)
#include <csignal>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::server {
namespace {

std::string_view Trim(std::string_view s) noexcept {
  while (!s.empty() &&
         (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' ||
          s.front() == '\n'))
    s.remove_prefix(1);
  while (!s.empty() &&
         (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' ||
          s.back() == '\n'))
    s.remove_suffix(1);
  return s;
}

std::string EnvString(const char* name, std::string_view fallback = {}) {
  if (const char* v = std::getenv(name); v != nullptr) {
    const std::string_view t = Trim(v);
    if (!t.empty())
      return std::string(t);
  }
  return std::string(fallback);
}

std::uint64_t EnvUint64(const char* name, std::uint64_t fallback) noexcept {
  if (const char* v = std::getenv(name); v != nullptr) {
    const std::string_view t = Trim(v);
    std::uint64_t out = 0;
    const auto [end, ec] = std::from_chars(t.data(), t.data() + t.size(), out);
    if (ec == std::errc{} && end == t.data() + t.size())
      return out;
  }
  return fallback;
}

HttpResponse JsonError(int status, const char* reason, std::string_view message,
                       const char* type, const char* code) {
  json::Value root = json::Value::object();
  json::Value err = json::Value::object();
  err["message"] = std::string(message);
  err["type"] = type;
  err["code"] = code;
  root["error"] = std::move(err);
  return HttpResponse{
      .status = status,
      .reason = reason,
      .body = root.dump(),
  };
}

HttpResponse DefaultHttpTransport(std::string_view method, std::string_view url,
                                  std::string_view content_type,
                                  std::string_view body,
                                  std::uint64_t timeout_ms) {
  struct Capture {
    std::string body;
    std::string response_content_type{"application/json"};
  } cap;

  std::vector<GufoHttpHeader> headers;
  const std::string ct_name = "Content-Type";
  const std::string ct_val(content_type);
  if (!ct_val.empty()) {
    headers.push_back(GufoHttpHeader{
        .name = {reinterpret_cast<const std::uint8_t*>(ct_name.data()),
                 ct_name.size()},
        .value = {reinterpret_cast<const std::uint8_t*>(ct_val.data()),
                  ct_val.size()},
    });
  }

  GufoHttpRequest req{};
  req.method = method == "GET" ? GUFO_HTTP_GET : GUFO_HTTP_POST;
  req.url = {reinterpret_cast<const std::uint8_t*>(url.data()), url.size()};
  req.headers = headers.empty() ? nullptr : headers.data();
  req.header_count = headers.size();
  if (req.method == GUFO_HTTP_POST) {
    req.body = {reinterpret_cast<const std::uint8_t*>(body.data()),
                body.size()};
  }
  req.connect_timeout_ms = 5000;
  req.total_timeout_ms = timeout_ms;
  req.max_body_bytes = static_cast<std::uint64_t>(128) * 1024 * 1024;
  req.flags = GUFO_HTTP_DIRECT;
  req.head = [](void* ctx, const GufoHttpResponse* resp) -> int {
    auto* c = static_cast<Capture*>(ctx);
    for (std::size_t i = 0; i < resp->header_count; ++i) {
      const std::string_view hname(
          reinterpret_cast<const char*>(resp->headers[i].name.data),
          resp->headers[i].name.len);
      if (hname == "content-type") {
        c->response_content_type.assign(
            reinterpret_cast<const char*>(resp->headers[i].value.data),
            resp->headers[i].value.len);
      }
    }
    return 0;
  };

  const GufoHttpBodySink sink = [](void* ctx, const std::uint8_t* data,
                                   std::size_t len) -> int {
    auto* c = static_cast<Capture*>(ctx);
    c->body.append(reinterpret_cast<const char*>(data), len);
    return 0;
  };

  std::uint16_t status_code = 0;
  const char* error_code = nullptr;
  const std::int32_t rc =
      gufo_http_fetch(&req, sink, &cap, &status_code, &error_code);
  if (rc != GUFO_HTTP_OK) {
    const std::string msg =
        std::string("image worker transport failed: ") +
        (error_code != nullptr ? error_code : "io_error");
    return JsonError(502, "Bad Gateway", msg, "server_error",
                     "image_backend_unreachable");
  }
  HttpResponse out;
  out.status = static_cast<int>(status_code);
  out.reason = status_code == 200 ? "OK" : "Upstream Status";
  out.body = std::move(cap.body);
  if (!cap.response_content_type.empty()) {
    out.headers.emplace_back("Content-Type",
                             std::move(cap.response_content_type));
  }
  return out;
}

std::string DetectImageMime(std::span<const std::uint8_t> bytes) noexcept {
  if (bytes.size() >= 8 && bytes[0] == 0x89 && bytes[1] == 'P' &&
      bytes[2] == 'N' && bytes[3] == 'G') {
    return "image/png";
  }
  if (bytes.size() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 &&
      bytes[2] == 0xFF) {
    return "image/jpeg";
  }
  if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
      std::memcmp(bytes.data() + 8, "WEBP", 4) == 0) {
    return "image/webp";
  }
  return "application/octet-stream";
}

}  // namespace

// ---------------------------------------------------------------------------
// Procfs memory parser & StrigidMemoryArbiter
// ---------------------------------------------------------------------------

std::optional<std::uint64_t> ParseProcMemAvailableBytes(
    std::string_view meminfo_text) noexcept {
  std::size_t pos = 0;
  while (pos < meminfo_text.size()) {
    const std::size_t nl = meminfo_text.find('\n', pos);
    const std::string_view line =
        nl == std::string_view::npos ? meminfo_text.substr(pos)
                                     : meminfo_text.substr(pos, nl - pos);
    if (line.starts_with("MemAvailable:")) {
      std::string_view rest = Trim(line.substr(13));
      std::uint64_t kib = 0;
      const auto [end, ec] =
          std::from_chars(rest.data(), rest.data() + rest.size(), kib);
      if (ec == std::errc{} && end > rest.data()) {
        return kib * 1024ULL;
      }
      return std::nullopt;
    }
    if (nl == std::string_view::npos)
      break;
    pos = nl + 1;
  }
  return std::nullopt;
}

std::optional<std::uint64_t> ReadHostMemAvailableBytes() noexcept {
  std::ifstream in("/proc/meminfo");
  if (!in.is_open())
    return std::nullopt;
  std::ostringstream ss;
  ss << in.rdbuf();
  return ParseProcMemAvailableBytes(ss.str());
}

StrigidMemoryArbiter::Config StrigidMemoryArbiter::Config::FromEnv() noexcept {
  Config cfg;
  cfg.hard_floor_bytes =
      EnvUint64("STRIGID_HARD_RAM_FLOOR_MIB", 6144) * 1024ULL * 1024ULL;
  cfg.target_free_bytes =
      EnvUint64("STRIGID_IMAGE_FREE_TARGET_MIB", 16384) * 1024ULL * 1024ULL;
  if (cfg.target_free_bytes < cfg.hard_floor_bytes)
    cfg.target_free_bytes = cfg.hard_floor_bytes;
  return cfg;
}

StrigidMemoryArbiter::StrigidMemoryArbiter(Config config, MemorySampler sampler,
                                       PressureReliever reliever)
    : config_(config),
      sampler_(std::move(sampler)),
      reliever_(std::move(reliever)) {}

StrigidMemoryArbiter StrigidMemoryArbiter::WithTwoTierReliever(
    Config config, MemorySampler sampler,
    TwoTierPressureReliever two_tier_reliever) {
  StrigidMemoryArbiter out(config, std::move(sampler), {});
  out.two_tier_reliever_ = std::move(two_tier_reliever);
  return out;
}

HostMemoryReliefWaitOptions HostMemoryReliefWaitOptions::FromEnv() noexcept {
  HostMemoryReliefWaitOptions opts;
  opts.max_wait_ms = EnvUint64("STRIGID_IMAGE_RELIEF_WAIT_MS", 15000);
  opts.poll_ms = EnvUint64("STRIGID_IMAGE_RELIEF_POLL_MS", 200);
  if (opts.poll_ms == 0)
    opts.poll_ms = 200;
  opts.initial_grace_ms =
      EnvUint64("STRIGID_IMAGE_RELIEF_INITIAL_GRACE_MS", 4000);
  opts.stagnant_ms = EnvUint64("STRIGID_IMAGE_RELIEF_STAGNANT_MS", 3000);
  opts.floor_settled_ms =
      EnvUint64("STRIGID_IMAGE_RELIEF_FLOOR_SETTLED_MS", 1000);
  return opts;
}

std::uint64_t WaitForHostMemoryRelief(
    std::uint64_t required_avail_bytes, std::uint64_t desired_avail_bytes,
    const StrigidMemoryArbiter::MemorySampler& sampler,
    const std::function<void(std::uint64_t target_avail_bytes)>& request_fn,
    const std::function<void(std::chrono::milliseconds)>& sleep_fn,
    HostMemoryReliefWaitOptions opts) {
  const std::uint64_t desired =
      std::max(desired_avail_bytes, required_avail_bytes);
  std::uint64_t last_avail =
      sampler ? sampler().value_or(0) : 0;
  if (last_avail >= desired)
    return last_avail;

  if (opts.poll_ms == 0)
    opts.poll_ms = 200;
  const std::uint64_t max_ticks = std::max<std::uint64_t>(
      1, (opts.max_wait_ms + opts.poll_ms - 1) / opts.poll_ms);
  const auto sleep_dur = std::chrono::milliseconds(opts.poll_ms);

  bool saw_progress = false;
  std::uint64_t stagnant_ms_acc = 0;
  std::uint64_t elapsed_ms = 0;

  for (std::uint64_t tick = 0; tick < max_ticks; ++tick) {
    if (request_fn)
      request_fn(desired);
    if (sleep_fn) {
      sleep_fn(sleep_dur);
    } else {
      std::this_thread::sleep_for(sleep_dur);
    }
    elapsed_ms += opts.poll_ms;

    const std::uint64_t now_avail =
        sampler ? sampler().value_or(last_avail) : last_avail;
    if (now_avail >= desired)
      return now_avail;

    if (now_avail > last_avail + opts.progress_step_bytes) {
      last_avail = now_avail;
      saw_progress = true;
      stagnant_ms_acc = 0;
    } else {
      stagnant_ms_acc += opts.poll_ms;
    }

    if (now_avail >= required_avail_bytes) {
      if (elapsed_ms >= opts.floor_settled_ms &&
          stagnant_ms_acc >= opts.floor_settled_ms) {
        return now_avail;
      }
    } else {
      const std::uint64_t max_stagnant =
          saw_progress ? opts.stagnant_ms
                       : (opts.initial_grace_ms + opts.stagnant_ms);
      if (stagnant_ms_acc >= max_stagnant) {
        return now_avail;
      }
    }
  }
  return sampler ? sampler().value_or(last_avail) : last_avail;
}

StrigidMemoryArbiter::AdmitResult StrigidMemoryArbiter::CheckAndPrepare(
    std::uint64_t estimated_job_bytes,
    std::uint64_t relief_headroom_bytes) const {
  AdmitResult res;
  if (!sampler_)
    return res;
  auto avail = sampler_();
  if (!avail.has_value()) {
    // Non-Linux test hosts without /proc/meminfo allow execution.
    return res;
  }
  res.available_bytes = *avail;
  const std::uint64_t required_floor =
      config_.hard_floor_bytes + estimated_job_bytes;
  const std::uint64_t desired =
      std::max(config_.target_free_bytes,
               required_floor + relief_headroom_bytes);
  if (*avail < desired && (two_tier_reliever_ || reliever_)) {
    if (two_tier_reliever_) {
      two_tier_reliever_(required_floor, desired);
    } else {
      reliever_(desired - *avail);
    }
    res.trimmed_cache = true;
    if (auto after = sampler_(); after.has_value()) {
      avail = after;
      res.available_bytes = *after;
    }
  }
  if (*avail < required_floor) {
    res.allowed = false;
    res.reason = "MemAvailable (" +
                 std::to_string(*avail / (1024ULL * 1024ULL)) +
                 " MiB) is below required safety floor (" +
                 std::to_string(required_floor / (1024ULL * 1024ULL)) +
                 " MiB; 6 GiB host memory floor guard)";
  }
  return res;
}

// ---------------------------------------------------------------------------
// StrigidImageHandoffService
// ---------------------------------------------------------------------------

StrigidImageHandoffService::Options StrigidImageHandoffService::Options::FromEnv() {
  Options opt;
  opt.backend_url = EnvString("STRIGID_IMAGE_BACKEND_URL");
  opt.model_id = EnvString("STRIGID_IMAGE_MODEL_ID", "minimax-h3-image");
  opt.default_steps =
      static_cast<int>(EnvUint64("STRIGID_MINIMAX_H3_DEFAULT_STEPS", 6));
  if (const std::string cfg_raw = EnvString("STRIGID_MINIMAX_H3_DEFAULT_CFG");
      !cfg_raw.empty()) {
    char* end_ptr = nullptr;
    const double parsed = std::strtod(cfg_raw.c_str(), &end_ptr);
    if (end_ptr != cfg_raw.c_str() && std::isfinite(parsed) && parsed >= 0.0)
      opt.default_cfg_scale = parsed;
  }
  opt.request_timeout_ms =
      EnvUint64("STRIGID_IMAGE_TIMEOUT_MS", 300000);
  opt.sd_server_bin = EnvString("STRIGID_SD_SERVER_BIN");
  opt.dit_path = EnvString("STRIGID_MINIMAX_H3_DIT");
  opt.llm_path = EnvString("STRIGID_MINIMAX_H3_LLM");
  opt.vae_path = EnvString("STRIGID_MINIMAX_H3_VAE");
  opt.managed_port =
      static_cast<int>(EnvUint64("STRIGID_IMAGE_MANAGED_PORT", 18733));
  opt.idle_ttl =
      std::chrono::seconds(EnvUint64("STRIGID_IMAGE_IDLE_TTL_SEC", 60));
  opt.cold_job_bytes =
      EnvUint64("STRIGID_IMAGE_COLD_RAM_MIB", 34816) * 1024ULL * 1024ULL;
  opt.cold_relief_headroom_bytes =
      EnvUint64("STRIGID_IMAGE_RELIEF_HEADROOM_MIB", 16384) * 1024ULL * 1024ULL;
  opt.warm_job_bytes =
      EnvUint64("STRIGID_IMAGE_WARM_RAM_MIB", 2048) * 1024ULL * 1024ULL;
  if (opt.backend_url.empty() && !opt.sd_server_bin.empty() &&
      !opt.dit_path.empty()) {
    opt.backend_url =
        "http://127.0.0.1:" + std::to_string(opt.managed_port);
  }
  return opt;
}

StrigidImageHandoffService::StrigidImageHandoffService(Options options,
                                                   StrigidMemoryArbiter arbiter,
                                                   TransportFn transport)
    : options_(std::move(options)),
      arbiter_(std::move(arbiter)),
      transport_(transport ? std::move(transport) : &DefaultHttpTransport) {}

StrigidImageHandoffService::~StrigidImageHandoffService() { StopManagedWorker(); }

bool StrigidImageHandoffService::configured() const noexcept {
  return !options_.backend_url.empty();
}

std::string StrigidImageHandoffService::NormalizeGenerationJson(
    std::string_view raw_body, std::string* error) const {
  json::Value body;
  try {
    body = json::parse(raw_body);
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return {};
  }
  if (!body.is_object()) {
    if (error)
      *error = "image generation body must be a JSON object";
    return {};
  }
  const auto* prompt = body.find("prompt");
  if (prompt == nullptr || !prompt->is_string() || prompt->str().empty()) {
    if (error)
      *error = "'prompt' must be a non-empty string";
    return {};
  }
  if (body.find("model") == nullptr) {
    body["model"] = options_.model_id;
  }
  if (body.find("size") == nullptr) {
    body["size"] = "1024x1024";
  }
  if (body.find("steps") == nullptr && options_.default_steps > 0) {
    body["steps"] = options_.default_steps;
  }
  if (body.find("cfg_scale") == nullptr) {
    body["cfg_scale"] = options_.default_cfg_scale;
  }
  // Inject sd.cpp extra args marker only if neither steps field nor marker is
  // already embedded and a managed sd-server binary is configured.
  if (!options_.sd_server_bin.empty()) {
    const std::string p = body["prompt"].str();
    if (p.find("<sd_cpp_extra_args>") == std::string::npos) {
      json::Value extra = json::Value::object();
      extra["steps"] = body.find("steps") ? body["steps"] : json::Value(options_.default_steps);
      extra["cfg_scale"] = body.find("cfg_scale") ? body["cfg_scale"] : json::Value(options_.default_cfg_scale);
      body["prompt"] =
          p + " <sd_cpp_extra_args>" + extra.dump() + "</sd_cpp_extra_args>";
    }
  }
  return body.dump();
}

bool StrigidImageHandoffService::EnsureManagedWorkerLocked(std::string* error) {
  if (options_.sd_server_bin.empty() || options_.dit_path.empty()) {
    return true;  // External backend URL mode.
  }
#if !defined(_WIN32)
  if (child_pid_ > 0) {
    int status = 0;
    const pid_t r = ::waitpid(child_pid_, &status, WNOHANG);
    if (r == 0) {
      if (last_used_ != std::chrono::steady_clock::time_point{} &&
          std::chrono::steady_clock::now() - last_used_ > options_.idle_ttl) {
        StopManagedWorkerLocked();
      } else {
        return true;
      }
    } else {
      child_pid_ = -1;
    }
  }
  const std::string port_str = std::to_string(options_.managed_port);
  std::ostringstream cfg_ss;
  cfg_ss << options_.default_cfg_scale;
  std::vector<std::string> argv_store{
      options_.sd_server_bin,
      "--listen-ip",
      "127.0.0.1",
      "--listen-port",
      port_str,
      "--flash-attn",
      "auto",
      "--offload-to-cpu",
      "--vae-tiling",
      "--sampling-method",
      "euler",
      "--sigmas",
      "minimax-h3-image",
      "--steps",
      std::to_string(options_.default_steps),
      "--cfg-scale",
      cfg_ss.str(),
      "--weight-residency-ttl",
      std::to_string(options_.idle_ttl.count()),
      "--diffusion-model",
      options_.dit_path,
  };
  if (!options_.llm_path.empty()) {
    argv_store.push_back("--llm");
    argv_store.push_back(options_.llm_path);
  }
  if (!options_.vae_path.empty()) {
    argv_store.push_back("--vae");
    argv_store.push_back(options_.vae_path);
  }
  std::vector<char*> argv_ptrs;
  argv_ptrs.reserve(argv_store.size() + 1);
  for (auto& arg : argv_store)
    argv_ptrs.push_back(arg.data());
  argv_ptrs.push_back(nullptr);

  pid_t pid = -1;
  const int spawn_rc = ::posix_spawn(
      &pid, options_.sd_server_bin.c_str(), nullptr, nullptr,
      argv_ptrs.data(), environ);
  if (spawn_rc != 0 || pid <= 0) {
    if (error)
      *error = "posix_spawn() failed starting MiniMax-H3-Image sd-server";
    return false;
  }
  child_pid_ = static_cast<int>(pid);
  const std::string probe_url = options_.backend_url + "/v1/models";
  for (int attempt = 0; attempt < 120; ++attempt) {
    int status = 0;
    if (::waitpid(pid, &status, WNOHANG) == pid) {
      child_pid_ = -1;
      if (error)
        *error = "MiniMax-H3-Image sd-server exited during startup";
      return false;
    }
    const HttpResponse probe =
        transport_("GET", probe_url, "", "", 2000);
    if (probe.status == 200)
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }
  StopManagedWorkerLocked();
  if (error)
    *error = "MiniMax-H3-Image sd-server timed out waiting for readiness";
  return false;
#else
  (void)error;
  return true;
#endif
}

void StrigidImageHandoffService::StopManagedWorkerLocked() noexcept {
#if !defined(_WIN32)
  if (child_pid_ > 0) {
    (void)::kill(child_pid_, SIGTERM);
    for (int i = 0; i < 30; ++i) {
      int status = 0;
      if (::waitpid(child_pid_, &status, WNOHANG) == child_pid_) {
        child_pid_ = -1;
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    (void)::kill(child_pid_, SIGKILL);
    int status = 0;
    (void)::waitpid(child_pid_, &status, 0);
    child_pid_ = -1;
  }
#endif
}

void StrigidImageHandoffService::StopManagedWorker() noexcept {
  const std::lock_guard lock(mutex_);
  StopManagedWorkerLocked();
}

void StrigidImageHandoffService::ArmIdleReaperLocked() noexcept {
  last_used_ = std::chrono::steady_clock::now();
}

HttpResponse StrigidImageHandoffService::HandleRequest(const HttpRequest& req) {
  if (!configured()) {
    return JsonError(503, "Service Unavailable",
                     "MiniMax-H3-Image hand-off is not configured",
                     "server_error", "image_service_unavailable");
  }
  if (req.method != "POST") {
    return JsonError(405, "Method Not Allowed", "POST required",
                     "invalid_request_error", "method_not_allowed");
  }

  std::string content_type = req.header("content-type");
  if (content_type.empty())
    content_type = "application/json";
  std::string payload = req.body;
  if (req.path == "/v1/images/generations" &&
      content_type.find("application/json") != std::string::npos) {
    std::string parse_err;
    payload = NormalizeGenerationJson(req.body, &parse_err);
    if (payload.empty()) {
      return JsonError(400, "Bad Request", parse_err, "invalid_request_error",
                       "invalid_image_request");
    }
  }

  const std::lock_guard lock(mutex_);
  // Both managed and external `--weight-residency-ttl` `sd-server` backends
  // reload ~16-20 GiB of MiniMax-H3-Image weights when cold (first run or after
  // `idle_ttl` has elapsed), and require ~2 GiB transient activation headroom
  // when already warm.
  const auto now = std::chrono::steady_clock::now();
  const bool worker_warm =
      (!options_.sd_server_bin.empty())
          ? (child_pid_ > 0 &&
             last_used_ != std::chrono::steady_clock::time_point{} &&
             (now - last_used_) <= options_.idle_ttl)
          : (last_used_ != std::chrono::steady_clock::time_point{} &&
             (now - last_used_) <= options_.idle_ttl);
  const std::uint64_t needed_bytes =
      worker_warm ? options_.warm_job_bytes : options_.cold_job_bytes;
  const std::uint64_t relief_headroom =
      worker_warm ? 0ULL : options_.cold_relief_headroom_bytes;
  const auto admission =
      arbiter_.CheckAndPrepare(needed_bytes, relief_headroom);
  if (!admission.allowed) {
    Logger::Warn("strigid-image",
                 "event=image_rejected_low_memory reason=" + admission.reason);
    return JsonError(503, "Service Unavailable", admission.reason,
                     "server_error", "insufficient_memory");
  }

  std::string spawn_err;
  if (!EnsureManagedWorkerLocked(&spawn_err)) {
    return JsonError(503, "Service Unavailable", spawn_err, "server_error",
                     "image_worker_start_failed");
  }

  std::string base = options_.backend_url;
  if (!base.empty() && base.back() == '/')
    base.pop_back();
  const std::string target_url = base + req.path;
  HttpResponse resp = transport_("POST", target_url, content_type, payload,
                                 options_.request_timeout_ms);
  if (resp.status >= 200 && resp.status < 300) {
    ArmIdleReaperLocked();
  }
  return resp;
}

// ---------------------------------------------------------------------------
// StrigidVisionRelay (Tier-2 fallback with SHA-256 LRU cache)
// ---------------------------------------------------------------------------

namespace {

std::string_view Utf8SafePrefix(std::string_view s,
                                std::size_t max_bytes) noexcept {
  if (s.size() <= max_bytes)
    return s;
  std::size_t end = max_bytes;
  // Back off up to 3 UTF-8 continuation bytes (`10xxxxxx`) so truncation never
  // splits a multi-byte codepoint mid-sequence.
  std::size_t back = 0;
  while (end > 0 && back < 4 &&
         (static_cast<unsigned char>(s[end]) & 0xC0u) == 0x80u) {
    --end;
    ++back;
  }
  return s.substr(0, end);
}

}  // namespace

StrigidVisionRelay::Options StrigidVisionRelay::Options::FromEnv() {
  Options opt;
  opt.relay_url = EnvString("STRIGID_VISION_RELAY_URL");
  opt.relay_model = EnvString("STRIGID_VISION_RELAY_MODEL", "qwen3-vl-4b");
  opt.cache_capacity =
      static_cast<std::size_t>(EnvUint64("STRIGID_VISION_CACHE_ENTRIES", 128));
  opt.timeout_ms = EnvUint64("STRIGID_VISION_RELAY_TIMEOUT_MS", 60000);
  return opt;
}

StrigidVisionRelay::StrigidVisionRelay(Options options, CompletionFn completion_fn)
    : options_(std::move(options)), completion_fn_(std::move(completion_fn)) {
  if (!completion_fn_ && !options_.relay_url.empty()) {
    std::string base = options_.relay_url;
    if (!base.empty() && base.back() == '/')
      base.pop_back();
    const std::string endpoint = base + "/v1/chat/completions";
    const std::string model = options_.relay_model;
    const std::uint64_t timeout = options_.timeout_ms;
    completion_fn_ = [endpoint, model, timeout](
                         std::string_view image_data_url,
                         std::string_view user_prompt,
                         std::string* error) -> std::optional<std::string> {
      json::Value req = json::Value::object();
      req["model"] = model;
      req["temperature"] = 0.0;
      req["max_tokens"] = 1024;
      json::Value parts = json::Value::array();
      json::Value img_part = json::Value::object();
      img_part["type"] = "image_url";
      json::Value url_obj = json::Value::object();
      url_obj["url"] = std::string(image_data_url);
      img_part["image_url"] = std::move(url_obj);
      parts.push_back(std::move(img_part));
      json::Value txt_part = json::Value::object();
      txt_part["type"] = "text";
      txt_part["text"] =
          "Extract an exact, structured visual description of this image, "
          "including all verbatim OCR text, numbers, UI controls, tables, and "
          "layout details relevant to: " +
          std::string(Utf8SafePrefix(user_prompt, 500));
      parts.push_back(std::move(txt_part));
      json::Value msg = json::Value::object();
      msg["role"] = "user";
      msg["content"] = std::move(parts);
      json::Value msgs = json::Value::array();
      msgs.push_back(std::move(msg));
      req["messages"] = std::move(msgs);

      const HttpResponse resp = DefaultHttpTransport(
          "POST", endpoint, "application/json", req.dump(), timeout);
      if (resp.status != 200) {
        if (error)
          *error = "vision relay returned HTTP " + std::to_string(resp.status);
        return std::nullopt;
      }
      try {
        const json::Value parsed = json::parse(resp.body);
        const auto* choices = parsed.find("choices");
        if (choices && choices->is_array() && !choices->items().empty()) {
          if (const auto* m = choices->items().front().find("message")) {
            return m->member_str("content");
          }
        }
      } catch (const std::exception& e) {
        if (error)
          *error = e.what();
        return std::nullopt;
      }
      if (error)
        *error = "vision relay returned empty choices";
      return std::nullopt;
    };
  }
}

const StrigidVisionRelay& StrigidVisionRelay::GlobalFromEnv() {
  static const StrigidVisionRelay instance;
  return instance;
}

std::size_t StrigidVisionRelay::cache_size() const {
  const std::lock_guard lock(cache_mutex_);
  return index_.size();
}

std::optional<std::string> StrigidVisionRelay::LookupCache(
    const std::string& key) const {
  const std::lock_guard lock(cache_mutex_);
  const auto it = index_.find(key);
  if (it == index_.end())
    return std::nullopt;
  lru_.splice(lru_.begin(), lru_, it->second);
  return it->second->second;
}

void StrigidVisionRelay::StoreCache(const std::string& key,
                                  std::string value) const {
  if (options_.cache_capacity == 0)
    return;
  const std::lock_guard lock(cache_mutex_);
  if (const auto it = index_.find(key); it != index_.end()) {
    it->second->second = std::move(value);
    lru_.splice(lru_.begin(), lru_, it->second);
    return;
  }
  if (lru_.size() >= options_.cache_capacity) {
    index_.erase(lru_.back().first);
    lru_.pop_back();
  }
  lru_.emplace_front(key, std::move(value));
  index_[lru_.front().first] = lru_.begin();
}

bool StrigidVisionRelay::GroundChatImages(ChatRequest* chat,
                                        std::string* error) const {
  if (chat == nullptr || !configured())
    return true;
  std::size_t image_ordinal = 0;
  for (auto& msg : chat->messages) {
    if (msg.images.empty())
      continue;
    std::string grounded_prefix;
    for (const auto& img : msg.images) {
      ++image_ordinal;
      if (!img.bytes || img.bytes->empty())
        continue;
      const std::span<const std::uint8_t> raw(*img.bytes);
      const std::string img_sha = crypto::Sha256Hex(raw);
      const std::string_view prompt_prefix = Utf8SafePrefix(msg.content, 500);
      crypto::Sha256Hasher key_hasher;
      key_hasher.Update(raw);
      const std::uint8_t sep = 0;
      key_hasher.Update(std::span<const std::uint8_t>(&sep, 1));
      key_hasher.Update(std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t*>(prompt_prefix.data()),
          prompt_prefix.size()));
      const std::string cache_key = key_hasher.FinishHex();
      std::optional<std::string> summary = LookupCache(cache_key);
      if (!summary.has_value()) {
        const std::string mime = DetectImageMime(raw);
        const std::string data_url =
            "data:" + mime + ";base64," + core::EncodeBase64(raw);
        summary = completion_fn_(data_url, msg.content, error);
        if (!summary.has_value())
          return false;
        StoreCache(cache_key, *summary);
      }
      grounded_prefix += "[Visual Grounding image#" +
                         std::to_string(image_ordinal) +
                         " sha256=" + img_sha.substr(0, 12) + "]\n" + *summary +
                         "\n[/Visual Grounding]\n\n";
    }
    msg.content = grounded_prefix + msg.content;
    msg.images.clear();
  }
  return true;
}

}  // namespace gufo::server
