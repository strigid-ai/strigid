// Portable C++20 unit test suite for Strigid's clean-room enhancements:
//   1. Constant-time Bearer & x-api-key authentication + public probe routing
//   2. Thinking answer-room budget clamping (`EffectiveReasoningBudget`)
//   3. Zero-copy 131k+ hash-indexed prompt lookup, 4-token code-edit resume,
//      and `mmap` OS-page-cached `.sngram` continuation table
//   4. Linux `/proc/meminfo` `MemAvailable` parsing & 6 GiB host memory floor
//      unified-memory arbiter (`StrigidMemoryArbiter`)
//   5. `MiniMax-H3-Image` `/v1/images/*` normalization/hand-off & Tier-2
//      SHA-256 cached `StrigidVisionRelay`
//   6. `STRIGID_NEMOCHONK_MEDIUM_EFFORT=low` reasoning effort mapping override

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <unistd.h>
namespace gufo::platform {
bool LocalTime(std::time_t seconds, std::tm* out) noexcept {
  return ::localtime_r(&seconds, out) != nullptr;
}
bool StderrIsTerminal() noexcept { return ::isatty(STDERR_FILENO) != 0; }
}  // namespace gufo::platform
#endif

#include "src/models/nemochonk_nano/text/nemochonk_gufo_adapter.hpp"
#include "src/models/nemochonk_nano/strigid_speculative_lookup.hpp"
#include "src/models/nemochonk_nano/strigid_speculative_tree.hpp"
#include "src/serving/api/api_auth.hpp"
#include "src/serving/api/strigid_multimodal_handoff.hpp"
#include "src/serving/text/thinking_answer_room.hpp"

namespace {

void TestApiAuth() {
  using gufo::server::ApiKeyStore;

  std::string err;
  auto empty = ApiKeyStore::ParseContent("  \n# comment only\n\n", "mem", &err);
  assert(!empty.has_value());
  assert(!err.empty());

  const std::string mixed_keys =
      "# llama-swap style keys.env and plain halogen-api-keys lines\n"
      "KEY_HERMES=testval-alpha-111\n"
      "export KEY_OPENWEBUI=\"testval-beta-222\"\n"
      "testval-plain-333\r\n"
      "  'testval-quoted-444'  \n";
  auto store = ApiKeyStore::ParseContent(mixed_keys, "keys.env", &err);
  assert(store.has_value());
  assert(store->enabled());
  assert(store->key_count() == 4);

  assert(store->MatchesKey("testval-alpha-111"));
  assert(store->MatchesKey("testval-beta-222"));
  assert(store->MatchesKey("testval-plain-333"));
  assert(store->MatchesKey("testval-quoted-444"));
  assert(!store->MatchesKey(""));
  assert(!store->MatchesKey("testval-alpha-11"));
  assert(!store->MatchesKey("testval-alpha-1110"));
  assert(!store->MatchesKey("wrong"));

  const std::vector<std::pair<std::string, std::string>> ok_bearer{
      {"Content-Type", "application/json"},
      {"Authorization", "bearer   testval-beta-222  "},
  };
  assert(store->AuthorizeHeaders(ok_bearer));

  const std::vector<std::pair<std::string, std::string>> ok_x_api_key{
      {"X-Api-Key", "testval-plain-333"},
  };
  assert(store->AuthorizeHeaders(ok_x_api_key));

  const std::vector<std::pair<std::string, std::string>> bad_scheme{
      {"Authorization", "Basic testval-alpha-111"},
  };
  assert(!store->AuthorizeHeaders(bad_scheme));

  const std::vector<std::pair<std::string, std::string>> no_headers{};
  assert(!store->AuthorizeHeaders(no_headers));

  // Public probe routes vs protected API routes (including query parameters).
  assert(ApiKeyStore::IsPublicProbeRoute("OPTIONS", "/v1/chat/completions"));
  assert(ApiKeyStore::IsPublicProbeRoute("GET", "/health"));
  assert(ApiKeyStore::IsPublicProbeRoute("GET", "/health?probe=1&ts=123"));
  assert(ApiKeyStore::IsPublicProbeRoute("HEAD", "/v1/ready?check=k8s"));
  assert(ApiKeyStore::IsPublicProbeRoute("GET", "/ready"));
  assert(ApiKeyStore::IsPublicProbeRoute("GET", "/metrics"));
  assert(ApiKeyStore::IsPublicProbeRoute("GET", "/metrics?format=prom"));
  assert(!ApiKeyStore::IsPublicProbeRoute("POST", "/health"));
  assert(!ApiKeyStore::IsPublicProbeRoute("POST", "/health?probe=1"));
  assert(!ApiKeyStore::IsPublicProbeRoute("GET", "/v1/models"));
  assert(!ApiKeyStore::IsPublicProbeRoute("GET", "/v1/models?health=1"));
  assert(!ApiKeyStore::IsPublicProbeRoute("POST", "/v1/chat/completions"));
  assert(!ApiKeyStore::IsPublicProbeRoute("POST", "/v1/images/generations"));
  assert(!ApiKeyStore::IsPublicProbeRoute("GET", "/slots"));
  assert(!ApiKeyStore::IsPublicProbeRoute("GET", "/props"));
}

void TestThinkingAnswerRoom() {
  using gufo::server::EffectiveReasoningBudget;
  using gufo::server::ThinkingAnswerRoomConfig;

  const auto cfg = ThinkingAnswerRoomConfig::ParseSpec("1024");
  assert(cfg.has_value() && cfg->enabled && cfg->min_room_tokens == 1024);

  // `llm-ab-bench` `decode think`: max_tokens = 1500, default budget = 4096 ->
  // reserves max(1024, 15% of 1500 = 225) = 1024 tokens for the answer,
  // clamping thinking to exactly 1500 - 1024 = 476 tokens.
  const auto think_1500 =
      EffectiveReasoningBudget(4096, 1500, std::nullopt, *cfg);
  assert(think_1500.has_value() && *think_1500 == 476);

  // `llm-ab-bench` `decode toolcall`: max_tokens = 600 -> smooth monotonic ramp
  // caps thinking at 150 tokens (reserving 450 tokens = 75% for tool call JSON)
  // with zero cliff at 257 or 1025.
  const auto tool_600 =
      EffectiveReasoningBudget(4096, 600, std::nullopt, *cfg);
  assert(tool_600.has_value() && *tool_600 == 150);

  // Verify strict monotonicity across every `max_tokens` in [1 .. 8192]
  // (eliminating the former 1024->1025 cliff where 327 collapsed to 1).
  std::size_t prev_cap = 1;
  for (std::size_t m = 1; m <= 8192; ++m) {
    const auto cap = EffectiveReasoningBudget(4096, m, std::nullopt, *cfg);
    assert(cap.has_value() && *cap >= 1);
    if (m >= 2)
      assert(*cap < m);
    assert(*cap >= prev_cap);
    prev_cap = *cap;
  }

  // `llm-ab-bench` `agent` turns: max_tokens = 200 -> reserves 84% (168) for
  // tool call JSON and caps thinking at 32 tokens (never 0, which Gufo treats
  // as unlimited).
  const auto agent_200 =
      EffectiveReasoningBudget(4096, 200, std::nullopt, *cfg);
  assert(agent_200.has_value() && *agent_200 == 32);

  // Long 8192-token generation: 15% is 1230 reserved -> 6962 cap, so explicit
  // 4096 budget wins.
  const auto long_8192 =
      EffectiveReasoningBudget(4096, 8192, std::nullopt, *cfg);
  assert(long_8192.has_value() && *long_8192 == 4096);

  // Huge 32768-token default: explicit 4096 budget wins.
  const auto default_32k =
      EffectiveReasoningBudget(4096, 32768, std::nullopt, *cfg);
  assert(default_32k.has_value() && *default_32k == 4096);

  // Explicit `enable_thinking: false` leaves requested_budget untouched.
  const auto disabled_think =
      EffectiveReasoningBudget(std::nullopt, 1500, false, *cfg);
  assert(!disabled_think.has_value());

  const auto off_cfg = ThinkingAnswerRoomConfig::ParseSpec("off");
  assert(off_cfg.has_value() && !off_cfg->enabled);
  assert(*EffectiveReasoningBudget(4096, 1500, std::nullopt, *off_cfg) == 4096);

  // `ResolveChatReasoningBudget`: explicit thinking-off (`reasoning_effort:
  // "none"` / `"off"`, `enable_thinking: false`, `thinking.type: "disabled"`)
  // on a model whose template still allows `[THINK]` (`output_is_content=false`,
  // e.g. NemoChonk) MUST force `reasoning_budget = 0`, overriding server default
  // `--reasoning-budget` regardless of answer-room state.
  using gufo::server::ResolveChatReasoningBudget;
  const auto none_nemochonk =
      ResolveChatReasoningBudget(2048, 12288, false, false, *cfg);
  assert(none_nemochonk.has_value() && *none_nemochonk == 0);
  const auto none_nemochonk_no_room =
      ResolveChatReasoningBudget(2048, 64, false, false, *off_cfg);
  assert(none_nemochonk_no_room.has_value() && *none_nemochonk_no_room == 0);
  const auto none_nemochonk_unset_budget =
      ResolveChatReasoningBudget(std::nullopt, 64, false, false, *cfg);
  assert(none_nemochonk_unset_budget.has_value() &&
         *none_nemochonk_unset_budget == 0);

  // Native no-think templates (`output_is_content=true`, e.g. Qwen) need no
  // reasoning budget sampler at all.
  assert(!ResolveChatReasoningBudget(2048, 12288, false, true, *cfg).has_value());

  // Normal requests (`enabled=nullopt` or `true`) on NemoChonk preserve
  // answer-room clamping and explicit server budgets.
  const auto normal_nemochonk =
      ResolveChatReasoningBudget(2048, 12288, std::nullopt, false, *cfg);
  assert(normal_nemochonk.has_value() && *normal_nemochonk == 2048);
  const auto bounded_nemochonk =
      ResolveChatReasoningBudget(2048, 600, true, false, *cfg);
  assert(bounded_nemochonk.has_value() && *bounded_nemochonk == 150);
  // Explicit `reasoning_budget_tokens: 0` without `reasoning_effort: "none"`:
  const auto explicit_zero =
      ResolveChatReasoningBudget(0, 12288, std::nullopt, false, *cfg);
  assert(explicit_zero.has_value() && *explicit_zero == 0);
}

void TestSpeculativeLookupAndNgram() {
  using gufo::models::nemochonk::strigid::StrigidNgramTable;
  using gufo::models::nemochonk::strigid::StrigidSessionLookup;

  // 1. Build and mmap an `.sngram` table on disk:
  //    - [101..104] -> [201..205] appears 2 times (Laplace smoothed 2/3 = 0.667:
  //      medium tier for `cpu_only` conc=4 and `DraftTail`, does NOT pre-empt
  //      single-stream neural GPU MTP).
  //    - [601..604] -> [701, 702, 703, <divergent 4th/5th>] appears 6 times:
  //      prefix trimmer trims away divergent 4th/5th tokens and preserves the
  //      3-token shared prefix [701, 702, 703] at 6/7 = 0.857 (>= 0.82), which
  //      DOES pre-empt single-stream GPU MTP!
  //    - [301..303] -> [401..403] appears once (singleton noise -> dropped!).
  const auto tmp_ngram =
      std::filesystem::temp_directory_path() / "strigid_test_table.sngram";
  const std::vector<std::int32_t> corpus{
      101, 102, 103, 104, 201, 202, 203, 204, 205,
      101, 102, 103, 104, 201, 202, 203, 204, 205,
      601, 602, 603, 604, 701, 702, 703, 801, 802,
      601, 602, 603, 604, 701, 702, 703, 803, 804,
      601, 602, 603, 604, 701, 702, 703, 805, 806,
      601, 602, 603, 604, 701, 702, 703, 807, 808,
      601, 602, 603, 604, 701, 702, 703, 809, 810,
      601, 602, 603, 604, 701, 702, 703, 811, 812,
      301, 302, 303, 401, 402, 403};
  const std::span<const std::int32_t> corpus_span(corpus);
  std::string err;
  const bool built = StrigidNgramTable::BuildToFile(
      std::span<const std::span<const std::int32_t>>(&corpus_span, 1), 128,
      tmp_ngram, &err);
  assert(built && err.empty());

  auto table = StrigidNgramTable::Open(tmp_ngram, &err);
  assert(table != nullptr && table->valid());
  const std::vector<std::int32_t> query_hist{9, 101, 102, 103};
  const auto ngram_hit = table->Lookup(query_hist, 104, 4, 32000);
  assert((ngram_hit == std::vector<std::int32_t>{201, 202, 203, 204}));
  // Singleton [301, 302, 303] was filtered out:
  assert(table->Lookup(std::vector<std::int32_t>{301, 302}, 303, 3, 1).empty());
  // 1b. Verify 25-way branching on tokens 3..5 does NOT thrash a 100%-consistent
  //     2-token prefix `[901, 902, 903, 904] -> [951, 952, <25 distinct tails>]`.
  std::vector<std::int32_t> branch_corpus = corpus;
  for (int b = 0; b < 25; ++b) {
    branch_corpus.insert(branch_corpus.end(),
                         {901, 902, 903, 904, 951, 952, 2000 + b, 3000 + b, 4000 + b});
  }
  const std::span<const std::int32_t> branch_span(branch_corpus);
  assert(StrigidNgramTable::BuildToFile(
      std::span<const std::span<const std::int32_t>>(&branch_span, 1), 256,
      tmp_ngram, &err));
  table = StrigidNgramTable::Open(tmp_ngram, &err);
  assert(table != nullptr && table->valid());
  const auto branch_hit =
      table->Lookup(std::vector<std::int32_t>{901, 902, 903}, 904, 5, 53739);
  assert((branch_hit == std::vector<std::int32_t>{951, 952}));

  // 2. Full-context (> 64k tokens back, beyond upstream's 16k window!) lookup
  //    plus 4-token code-edit resume after an inserted parameter.
  StrigidSessionLookup session_lookup(table);
  std::vector<std::int32_t> history;
  history.reserve(80000);
  // Original `rate_limiter.py` function at offset 100..130:
  for (int i = 0; i < 100; ++i)
    history.push_back(1000 + i);
  // Function header + body tokens:
  // [50,51,52,53,54,55,56,57,58,59,60,61, 70,71,72,73, 80,81,82,83,84,85,86,87]
  const std::vector<std::int32_t> fn_tokens{
      50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
      70, 71, 72, 73, 80, 81, 82, 83, 84, 85, 86, 87};
  history.insert(history.end(), fn_tokens.begin(), fn_tokens.end());
  // Add 70,000 filler tokens (simulating a long 70k coding-agent conversation).
  for (int i = 0; i < 70000; ++i)
    history.push_back(5000 + (i % 997));

  // Now the model starts reproducing the function header [50..55], current=56
  // (7 matching tokens, 70,000 tokens earlier!).
  history.insert(history.end(), {50, 51, 52, 53, 54, 55});
  const auto draft1 = session_lookup.Draft(history, 56, 3, 7, false);
  assert((draft1 == std::vector<std::int32_t>{57, 58, 59, 60, 61, 70, 71}));

  // Simulate accepting the first 5 tokens [57..61] (with 56 committed), then
  // inserting a code edit [9991, 9992] in place of [70..73], then rejoining
  // the original body with ONLY 4 matching tokens [80, 81, 82], current=83!
  history.push_back(56);
  history.insert(history.end(), {57, 58, 59, 60, 61});
  // Trigger SyncIndex so the accepted copy arms `has_resume_`, then add edit:
  (void)session_lookup.Draft(history, 9991, 3, 7, false);
  history.insert(history.end(), {9991, 9992, 80, 81, 82});
  // Only 4 tokens [80, 81, 82, 83] match, which standard min_match=6 would
  // reject — the resume gate immediately drafts full long_depth=7 tokens
  // ([84, 85, 86, 87] plus the 3 following prompt tokens [5000, 5001, 5002])!
  const auto resumed = session_lookup.Draft(history, 83, 3, 7, false);
  assert((resumed ==
          std::vector<std::int32_t>{84, 85, 86, 87, 5000, 5001, 5002}));

  // Medium-confidence (2/3 = 0.667) `.sngram` entry does NOT pre-empt single-
  // stream GPU MTP (`cpu_only=false`), DOES fire in `conc=4` (`cpu_only=true`)
  // and in `DraftTail` after partial MTP drafts!
  history.insert(history.end(), {101, 102});
  assert(session_lookup.Draft(history, 103, 3, 7, false, false).empty());
  history.push_back(103);
  assert(session_lookup.Draft(history, 104, 3, 7, false, false).empty());
  const auto conc4_cpu_draft =
      session_lookup.Draft(history, 104, 1, 1, false, /*cpu_only=*/true);
  assert((conc4_cpu_draft == std::vector<std::int32_t>{201}));

  // Hybrid [MTP + CPU Tail]: suppose current_token=103 and neural MTP stopped
  // early after 1 draft `{104}` -> `DraftTail` fills the 2 remaining slots
  // `{201, 202}` from `.sngram` (or context suffix)!
  const std::vector<std::int32_t> mtp_one{104};
  const auto tail_ngram =
      session_lookup.DraftTail(history, 9999, std::vector<std::int32_t>{101, 102, 103, 104}, 2, false);
  assert((tail_ngram == std::vector<std::int32_t>{201, 202}));
  (void)mtp_one;

  // `session_only=true` skips static `.sngram` fallback on non-copy turns while
  // still matching genuine in-session copy streaks:
  assert(session_lookup
             .DraftTail(history, 9999,
                        std::vector<std::int32_t>{101, 102, 103, 104}, 2, false,
                        /*session_only=*/true)
             .empty());

  // In-context DraftTail: current_token=50, MTP drafted {51, 52, 53, 54} ->
  // matches fn_tokens [50..54] from 70k tokens back and fills {55, 56}!
  const auto tail_ctx = session_lookup.DraftTail(
      history, 50, std::vector<std::int32_t>{51, 52, 53, 54}, 2, false,
      /*session_only=*/true);
  assert((tail_ctx == std::vector<std::int32_t>{55, 56}));

  // Verify `has_resume_` expires cleanly after `kResumeWindow` (512) tokens:
  for (int i = 0; i < 600; ++i)
    history.push_back(7000 + (i % 113));
  history.insert(history.end(), {80, 81, 82});
  assert(session_lookup.Draft(history, 83, 3, 7, false).empty());

  // Ultra-high-confidence (6/7 = 0.857 >= 0.82) `.sngram` idiom DOES pre-empt
  // single-stream GPU MTP (`cpu_only=false`), including on short (< 8 token) prompts!
  const std::vector<std::int32_t> short_hist{601, 602, 603};
  StrigidSessionLookup short_lookup(table);
  const auto high_conf_preempt =
      short_lookup.Draft(short_hist, 604, 3, 7, false, /*cpu_only=*/false);
  assert((high_conf_preempt == std::vector<std::int32_t>{701, 702, 703}));
  assert(short_lookup.HasNgramIdiom(short_hist, 604, 3, /*sampled=*/false));
  assert(!short_lookup.HasNgramIdiom(query_hist, 104, 3, /*sampled=*/false));

  // v0.7.1: `FindLongRangeCopy` retrieves 15-token (`kCopyDepth`) zero-MTP
  // copies from > 70,000 tokens earlier in the conversation (well beyond
  // upstream `FindCopy`'s 16,384-token window).
  history.insert(history.end(),
                 {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 70, 71, 72});
  const auto lr_copy =
      session_lookup.FindLongRangeCopy(history, 73, /*least=*/16, /*depth=*/15);
  assert(lr_copy.match == 16);
  assert((lr_copy.tokens ==
          std::vector<std::int32_t>{80, 81, 82, 83, 84, 85, 86, 87, 5000, 5001,
                                    5002, 5003, 5004, 5005, 5006}));

  std::filesystem::remove(tmp_ngram);
}

void TestMemoryArbiter() {
  using gufo::server::ParseProcMemAvailableBytes;
  using gufo::server::StrigidMemoryArbiter;

  const std::string sample_meminfo =
      "MemTotal:       131891200 kB\n"
      "MemFree:         12400128 kB\n"
      "MemAvailable:    35651584 kB\n"
      "Buffers:           512000 kB\n";
  const auto parsed = ParseProcMemAvailableBytes(sample_meminfo);
  assert(parsed.has_value());
  assert(*parsed == 35651584ULL * 1024ULL);  // 34 GiB

  constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
  std::uint64_t simulated_free = 10 * kGiB;
  bool reliever_called = false;

  StrigidMemoryArbiter arbiter(
      StrigidMemoryArbiter::Config{
          .hard_floor_bytes = 6 * kGiB,
          .target_free_bytes = 16 * kGiB,
      },
      [&] { return std::optional<std::uint64_t>(simulated_free); },
      [&](std::uint64_t needed) {
        reliever_called = true;
        // Simulate shrinking Strigid's host-RAM prompt cache by `needed`.
        simulated_free += needed;
      });

  // Requesting an image job when 10 GiB is free triggers elastic cache trim to
  // 22 GiB (6 GiB floor + 16 GiB cold DiT job) and admits the job!
  const auto ok = arbiter.CheckAndPrepare(16 * kGiB);
  assert(ok.allowed);
  assert(ok.trimmed_cache);
  assert(reliever_called);

  // When memory stays below the 6 GiB floor even after cache trim, admission is
  // refused cleanly to protect unified memory from swap/OOM.
  simulated_free = 4 * kGiB;
  StrigidMemoryArbiter tight_arbiter(
      StrigidMemoryArbiter::Config{
          .hard_floor_bytes = 6 * kGiB,
          .target_free_bytes = 16 * kGiB,
      },
      [&] { return std::optional<std::uint64_t>(simulated_free); },
      [&](std::uint64_t) { /* nothing reclaimable */ });
  const auto denied = tight_arbiter.CheckAndPrepare(0);
  assert(!denied.allowed);
  assert(denied.reason.find("6 GiB host memory floor") != std::string::npos);

  // Asynchronous two-tier host memory relief (`WaitForHostMemoryRelief`):
  //   (a) Strix Halo concurrent-chat + multi-pass ROCm GTT `hipFree` scenario:
  //       Starts at 30 GiB (< 40 GiB required floor, 56 GiB desired); an active
  //       chat decode step delays `Idle()` for 3.6 s (18 ticks x 200 ms), then
  //       pass 1 frees cache to 34 GiB after 1.2 s (`hipFree` > 600 ms!), and
  //       pass 2 frees cache to 42 GiB (>= 40 GiB required, < 56 GiB desired)
  //       1.4 s later. Must wait through both passes and fast-settle 1.0 s
  //       (5 ticks) after reaching 42 GiB, admitting the image job!
  using gufo::server::HostMemoryReliefWaitOptions;
  using gufo::server::WaitForHostMemoryRelief;
  HostMemoryReliefWaitOptions wait_opts;
  wait_opts.max_wait_ms = 15000;
  wait_opts.poll_ms = 200;
  wait_opts.initial_grace_ms = 4000;
  wait_opts.stagnant_ms = 3000;
  wait_opts.floor_settled_ms = 1000;

  std::uint64_t async_avail = 30 * kGiB;
  std::uint64_t sim_ms = 0;
  std::uint64_t last_requested_target = 0;
  bool simulate_release = true;
  auto async_arbiter = StrigidMemoryArbiter::WithTwoTierReliever(
      StrigidMemoryArbiter::Config{
          .hard_floor_bytes = 6 * kGiB,
          .target_free_bytes = 16 * kGiB,
      },
      [&] { return std::optional<std::uint64_t>(async_avail); },
      [&](std::uint64_t req_avail, std::uint64_t des_avail) {
        (void)WaitForHostMemoryRelief(
            req_avail, des_avail,
            [&] { return std::optional<std::uint64_t>(async_avail); },
            [&](std::uint64_t target) { last_requested_target = target; },
            [&](std::chrono::milliseconds dt) {
              sim_ms += static_cast<std::uint64_t>(dt.count());
              if (simulate_release) {
                if (sim_ms >= 6200) {
                  async_avail = 42 * kGiB;
                } else if (sim_ms >= 4800) {
                  async_avail = 34 * kGiB;
                }
              }
            },
            wait_opts);
      });
  const auto async_admitted =
      async_arbiter.CheckAndPrepare(34 * kGiB, 16 * kGiB);
  assert(async_admitted.allowed);
  assert(async_admitted.trimmed_cache);
  assert(last_requested_target == 56 * kGiB);
  assert(*async_admitted.available_bytes == 42 * kGiB);
  // 6,200 ms to reach 42 GiB + 1,000 ms floor_settled_ms = 7,200 ms (< 15,000 ms max).
  assert(sim_ms == 7200);

  //   (b) Genuine non-reclaimable shortfall (stays at 30 GiB with 0 progress):
  //       Exits cleanly at `initial_grace_ms + stagnant_ms` (7,000 ms) and
  //       refuses admission below the 40 GiB floor.
  simulate_release = false;
  async_avail = 30 * kGiB;
  sim_ms = 0;
  const auto async_denied =
      async_arbiter.CheckAndPrepare(34 * kGiB, 16 * kGiB);
  assert(!async_denied.allowed);
  assert(sim_ms == 7000);

  //   (c) Already above required floor (44 GiB >= 40 GiB, < 56 GiB desired)
  //       with 0 reclaimable cache: settles after `floor_settled_ms` (1,000 ms)
  //       and admits without waiting 7–15 s.
  async_avail = 44 * kGiB;
  sim_ms = 0;
  const auto already_safe =
      async_arbiter.CheckAndPrepare(34 * kGiB, 16 * kGiB);
  assert(already_safe.allowed);
  assert(sim_ms == 1000);
}

void TestImageHandoffAndVisionRelay() {
  using gufo::server::ChatRequest;
  using gufo::server::HttpRequest;
  using gufo::server::HttpResponse;
  using gufo::server::StrigidImageHandoffService;
  using gufo::server::StrigidMemoryArbiter;
  using gufo::server::StrigidVisionRelay;

  // 1. MiniMax-H3-Image JSON normalization + proactive cache relief + 503 floor.
  constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
  // Simulate post-100k-prefill state on 128 GB Strix Halo: 44 GiB free + 12 GiB
  // reclaimable prompt cache -> proactive relief lifts free RAM to 56 GiB before cold DiT!
  std::uint64_t free_ram = 44 * kGiB;
  std::uint64_t reclaimable_cache = 12 * kGiB;
  bool relief_triggered = false;
  std::string captured_url;
  std::string captured_body;

  StrigidImageHandoffService::Options img_opts;
  img_opts.backend_url = "http://127.0.0.1:18733";
  img_opts.model_id = "minimax-h3-image";
  img_opts.default_steps = 6;
  img_opts.default_cfg_scale = 1.0;

  StrigidImageHandoffService handoff(
      img_opts,
      StrigidMemoryArbiter(
          StrigidMemoryArbiter::Config{
              .hard_floor_bytes = 6 * kGiB,
              .target_free_bytes = 16 * kGiB,
          },
          [&] { return std::optional<std::uint64_t>(free_ram); },
          [&](std::uint64_t needed) {
            relief_triggered = true;
            const std::uint64_t give = std::min(needed, reclaimable_cache);
            free_ram += give;
            reclaimable_cache -= give;
          }),
      [&](std::string_view method, std::string_view url,
          std::string_view /*content_type*/, std::string_view body,
          std::uint64_t /*timeout_ms*/) {
        assert(method == "POST");
        captured_url.assign(url);
        captured_body.assign(body);
        return HttpResponse{.status = 200,
                            .reason = "OK",
                            .body = R"({"data":[{"b64_json":"AAAA"}]})"};
      });

  assert(handoff.configured());
  HttpRequest gen_req;
  gen_req.method = "POST";
  gen_req.path = "/v1/images/generations";
  gen_req.headers.emplace_back("Content-Type", "application/json");
  gen_req.body = R"({"prompt":"Strix Halo circuit board macro"})";

  const HttpResponse ok_resp = handoff.HandleRequest(gen_req);
  assert(ok_resp.status == 200);
  assert(relief_triggered);
  assert(free_ram == 56 * kGiB);
  assert(captured_url == "http://127.0.0.1:18733/v1/images/generations");
  assert(captured_body.find(R"("model":"minimax-h3-image")") !=
         std::string::npos);
  assert(captured_body.find(R"("steps":6)") != std::string::npos);
  assert(captured_body.find(R"("size":"1024x1024")") != std::string::npos);

  // Simulate expiring worker residency TTL + insufficient RAM (35 GiB < 40 GiB
  // cold MiniMax-H3-Image safety floor, 0 reclaimable cache) -> must reject 503.
  StrigidImageHandoffService cold_low_handoff(
      img_opts,
      StrigidMemoryArbiter(
          StrigidMemoryArbiter::Config{
              .hard_floor_bytes = 6 * kGiB,
              .target_free_bytes = 16 * kGiB,
          },
          [&] { return std::optional<std::uint64_t>(35 * kGiB); },
          [&](std::uint64_t) { /* 0 reclaimable */ }),
      [](std::string_view, std::string_view, std::string_view, std::string_view,
         std::uint64_t) { return HttpResponse{.status = 200, .reason = "OK"}; });
  const HttpResponse low_mem_resp = cold_low_handoff.HandleRequest(gen_req);
  assert(low_mem_resp.status == 503);
  assert(low_mem_resp.body.find("insufficient_memory") != std::string::npos);

  // 1b. Failed backend HTTP 502 must NOT arm `last_used_` (worker is still
  //     cold, so a subsequent retry at 35 GiB free RAM must still enforce the
  //     40 GiB cold floor instead of dropping to the 8 GiB warm floor).
  int flaky_status = 502;
  std::uint64_t flaky_ram = 56 * kGiB;
  StrigidImageHandoffService flaky_handoff(
      img_opts,
      StrigidMemoryArbiter(
          StrigidMemoryArbiter::Config{
              .hard_floor_bytes = 6 * kGiB,
              .target_free_bytes = 16 * kGiB,
          },
          [&] { return std::optional<std::uint64_t>(flaky_ram); },
          [&](std::uint64_t) {}),
      [&](std::string_view, std::string_view, std::string_view, std::string_view,
          std::uint64_t) {
        return HttpResponse{.status = flaky_status, .reason = "Upstream"};
      });
  assert(flaky_handoff.HandleRequest(gen_req).status == 502);
  flaky_ram = 35 * kGiB;  // Above warm floor (8 GiB), below cold floor (40 GiB)
  const HttpResponse retry_still_cold = flaky_handoff.HandleRequest(gen_req);
  assert(retry_still_cold.status == 503);
  // Once a cold call succeeds (HTTP 200 at 56 GiB), `last_used_` IS armed so a
  // warm follow-up at 10 GiB (>= 6 + 2 = 8 GiB) is admitted:
  flaky_ram = 56 * kGiB;
  flaky_status = 200;
  assert(flaky_handoff.HandleRequest(gen_req).status == 200);
  flaky_ram = 10 * kGiB;
  assert(flaky_handoff.HandleRequest(gen_req).status == 200);

  // 2. Tier-2 Vision Relay with prompt-aware SHA-256 LRU caching & UTF-8 safe
  //    500-byte prompt truncation across turns.
  int relay_calls = 0;
  std::string last_relay_prompt;
  StrigidVisionRelay::Options vis_opts;
  vis_opts.cache_capacity = 8;
  StrigidVisionRelay relay(
      vis_opts,
      [&](std::string_view data_url, std::string_view prompt,
          std::string* /*error*/) -> std::optional<std::string> {
        ++relay_calls;
        last_relay_prompt.assign(prompt);
        assert(data_url.starts_with("data:image/png;base64,"));
        assert(!prompt.empty());
        return "OCR(" + std::to_string(relay_calls) + "): PORT 8080 READY";
      });
  assert(relay.configured());

  const auto png_bytes = std::make_shared<const std::vector<std::uint8_t>>(
      std::vector<std::uint8_t>{0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A,
                                1,    2,   3,   4});

  ChatRequest turn1;
  gufo::ext::ChatMessage user1;
  user1.role = gufo::ext::ChatRole::kUser;
  user1.content = "What text is shown on the status badge?";
  user1.images.push_back({.offset = 0, .bytes = png_bytes});
  turn1.messages.push_back(user1);

  std::string relay_err;
  assert(relay.GroundChatImages(&turn1, &relay_err));
  assert(relay_calls == 1);
  assert(relay.cache_size() == 1);
  assert(turn1.messages[0].images.empty());
  assert(turn1.messages[0].content.find("OCR(1): PORT 8080 READY") !=
         std::string::npos);

  // Turn 2 resends the exact same PNG bytes + same prompt -> SHA-256 cache hit!
  ChatRequest turn2;
  turn2.messages.push_back(user1);
  assert(relay.GroundChatImages(&turn2, &relay_err));
  assert(relay_calls == 1);
  assert(turn2.messages[0].images.empty());

  // Turn 3 sends the SAME PNG bytes with a DIFFERENT question -> must NOT
  // return stale prompt-specific grounding from Turn 1!
  ChatRequest turn3;
  gufo::ext::ChatMessage user3 = user1;
  user3.content = "Count how many red LED indicators are lit.";
  turn3.messages.push_back(user3);
  assert(relay.GroundChatImages(&turn3, &relay_err));
  assert(relay_calls == 2);
  assert(relay.cache_size() == 2);
  assert(turn3.messages[0].content.find("OCR(2):") != std::string::npos);

  // Turn 4 tests multi-byte UTF-8 emoji (`\xF0\x9F\x9A\x80` at bytes 498..501)
  // straddling the 500-byte prefix boundary: truncation for the cache key backs
  // off cleanly to byte 498 (valid UTF-8 boundary), so differing bytes AFTER
  // the 4-byte emoji at 498..501 share the exact 498-byte prefix key.
  ChatRequest turn4a;
  gufo::ext::ChatMessage u4a = user1;
  u4a.content = std::string(498, 'a') + "\xF0\x9F\x9A\x80" + " suffix-one";
  turn4a.messages.push_back(u4a);
  assert(relay.GroundChatImages(&turn4a, &relay_err));
  assert(relay_calls == 3);

  ChatRequest turn4b;
  gufo::ext::ChatMessage u4b = user1;
  u4b.content = std::string(498, 'a') + "\xF0\x9F\x9F\xA2" + " suffix-two";
  turn4b.messages.push_back(u4b);
  assert(relay.GroundChatImages(&turn4b, &relay_err));
  assert(relay_calls == 3);  // Both backed off cleanly to the 498-byte boundary!
}

void TestNemoChonkMediumEffortOverride() {
  gufo::ReasoningOptions opts;
  opts.effort = gufo::ReasoningEffort::kMedium;

  ::unsetenv("STRIGID_NEMOCHONK_MEDIUM_EFFORT");
  assert(nemochonk::text::gufo_adapter::EffortName(opts) == "high");

  ::setenv("STRIGID_NEMOCHONK_MEDIUM_EFFORT", "low", 1);
  assert(nemochonk::text::gufo_adapter::EffortName(opts) == "low");

  // Explicit high/xhigh remain unaffected by the medium override.
  opts.effort = gufo::ReasoningEffort::kHigh;
  assert(nemochonk::text::gufo_adapter::EffortName(opts) == "high");
  opts.effort = gufo::ReasoningEffort::kXHigh;
  assert(nemochonk::text::gufo_adapter::EffortName(opts) == "max");

  ::unsetenv("STRIGID_NEMOCHONK_MEDIUM_EFFORT");

  // Unset effort defaults to "high" unless STRIGID_NEMOCHONK_DEFAULT_EFFORT is
  // set to "low" (concise thinking for default requests).
  gufo::ReasoningOptions unset_opts;
  ::unsetenv("STRIGID_NEMOCHONK_DEFAULT_EFFORT");
  assert(nemochonk::text::gufo_adapter::EffortName(unset_opts) == "high");
  ::setenv("STRIGID_NEMOCHONK_DEFAULT_EFFORT", "low", 1);
  assert(nemochonk::text::gufo_adapter::EffortName(unset_opts) == "low");
  // Explicit high still overrides STRIGID_NEMOCHONK_DEFAULT_EFFORT=low:
  assert(nemochonk::text::gufo_adapter::EffortName(opts) == "max");
  ::unsetenv("STRIGID_NEMOCHONK_DEFAULT_EFFORT");
}

// Host-portable verification of Stage C's register FP8 E4M3FN <-> FP16 bitwise
// codec (`FloatToFp8E4m3` & `Fp8x16ToHalf16` in `nemochonk_kernels.hip`).
std::uint8_t HostFloatToFp8E4m3(float x) {
  if (!(std::fabs(x) >= 0.015625f))
    return 0u;
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  const std::uint32_t sgn = (u >> 24) & 0x80u;
  const float ax = std::fmin(std::fabs(x), 448.0f);
  std::uint32_t au = 0;
  std::memcpy(&au, &ax, sizeof(au));
  const std::uint32_t lsb = (au >> 20) & 1u;
  au += 0x0007FFFFu + lsb;
  if (au > 0x43E00000u)
    au = 0x43E00000u;
  const int e4 = static_cast<int>((au >> 23) & 0xFFu) - 120;
  if (e4 <= 0)
    return 0u;
  const std::uint32_t m3 = (au >> 20) & 7u;
  const std::uint32_t mag =
      std::min<std::uint32_t>(0x7Eu, (static_cast<std::uint32_t>(e4) << 3) | m3);
  return static_cast<std::uint8_t>(sgn | mag);
}

float HostFp16BitsToFloat(std::uint16_t h) {
  const std::uint32_t s = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t e = (h >> 10) & 0x1Fu;
  const std::uint32_t m = h & 0x03FFu;
  if (e == 0)
    return 0.0f;
  const std::uint32_t bits = s | ((e + (127 - 15)) << 23) | (m << 13);
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

void HostUnpackFp8PairToFp16Bits(std::uint8_t b0, std::uint8_t b1,
                                 std::uint16_t* h0, std::uint16_t* h1) {
  // Exact replica of `p01 = __builtin_amdgcn_perm(0u, w, 0x010C000Cu)` +
  // `(m01 + b01) | (s01 & (b01 << 2))` across two packed 16-bit lanes.
  const std::uint32_t p01 =
      (static_cast<std::uint32_t>(b0) << 8) |
      (static_cast<std::uint32_t>(b1) << 24);
  const std::uint32_t s01 = p01 & 0x80008000u;
  const std::uint32_t m01 = (p01 & 0x7F007F00u) >> 1;
  const std::uint32_t bias01 = ((m01 + 0x3FFF3FFFu) >> 1) & 0x20002000u;
  const std::uint32_t packed = (m01 + bias01) | (s01 & (bias01 << 2));
  *h0 = static_cast<std::uint16_t>(packed & 0xFFFFu);
  *h1 = static_cast<std::uint16_t>(packed >> 16);
}

void TestFp8E4m3Codec() {
  // 1. Zero, negative zero, NaN, and subnormal flush (< 2^-6 = 0.015625).
  assert(HostFloatToFp8E4m3(0.0f) == 0x00u);
  assert(HostFloatToFp8E4m3(-0.0f) == 0x00u);
  assert(HostFloatToFp8E4m3(0.015f) == 0x00u);
  assert(HostFloatToFp8E4m3(-0.015f) == 0x00u);
  assert(HostFloatToFp8E4m3(std::numeric_limits<float>::quiet_NaN()) == 0x00u);

  // 2. Saturation at +-448.0 without ever emitting 0x7F/0xFF (E4M3 NaN).
  assert(HostFloatToFp8E4m3(448.0f) == 0x7Eu);
  assert(HostFloatToFp8E4m3(1000.0f) == 0x7Eu);
  assert(HostFloatToFp8E4m3(std::numeric_limits<float>::infinity()) == 0x7Eu);
  assert(HostFloatToFp8E4m3(-448.0f) == 0xFEu);
  assert(HostFloatToFp8E4m3(-std::numeric_limits<float>::infinity()) == 0xFEu);

  // 3. Exhaustive check of all 240 normal signed E4M3 values + zero in packed
  //    adjacent pairs (verifying zero carry bleed from low 16-bit lane to high).
  std::vector<std::uint8_t> valid_bytes{0x00u};
  for (unsigned e4 = 1; e4 <= 15; ++e4) {
    for (unsigned m3 = 0; m3 < 8; ++m3) {
      if (e4 == 15 && m3 == 7)
        continue;  // 0x7F is E4M3 NaN
      const auto mag = static_cast<std::uint8_t>((e4 << 3) | m3);
      valid_bytes.push_back(mag);
      valid_bytes.push_back(static_cast<std::uint8_t>(0x80u | mag));
    }
  }
  for (const std::uint8_t a : valid_bytes) {
    for (const std::uint8_t b : valid_bytes) {
      std::uint16_t h0 = 0, h1 = 0;
      HostUnpackFp8PairToFp16Bits(a, b, &h0, &h1);
      const float fa = HostFp16BitsToFloat(h0);
      const float fb = HostFp16BitsToFloat(h1);
      assert(HostFloatToFp8E4m3(fa) == a);
      assert(HostFloatToFp8E4m3(fb) == b);
    }
  }

  // 4. Relative quantization error across LayerNorm range [-6, +6].
  for (int i = -6000; i <= 6000; ++i) {
    const float x = static_cast<float>(i) * 0.001f;
    const std::uint8_t code = HostFloatToFp8E4m3(x);
    assert(code != 0x7Fu && code != 0xFFu);
    std::uint16_t h0 = 0, h1 = 0;
    HostUnpackFp8PairToFp16Bits(code, 0x38u, &h0, &h1);
    const float y = HostFp16BitsToFloat(h0);
    if (std::fabs(x) >= 0.015625f) {
      const float rel = std::fabs(y - x) / std::fabs(x);
      assert(rel <= 0.0626f);  // <= 1/16 (half of 3-bit mantissa step 1/8)
    } else {
      assert(y == 0.0f);
    }
  }
}

void TestV031KernelMathParity() {
  // 1. 0-ULP (`memcmp`-identical, including signed zero) equivalence of v0.3.1
  //    `MoeDownPairsDot` (`pm_lo` / `pm_hi` split without `w[16]`) against
  //    dense 32-element MXFP4 FMA accumulation across `M = 4` grouped tokens.
  static constexpr float kFp4Lut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
  const auto next_u32 = [&]() -> std::uint32_t {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return static_cast<std::uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
  };

  for (int trial = 0; trial < 2000; ++trial) {
    std::uint32_t packed_w[16];
    for (int t = 0; t < 16; ++t)
      packed_w[t] = next_u32();

    // Generate ReLU^2 (~25% density) activations across m in 1..4 grouped rows,
    // explicitly testing all-zero, lo-only, hi-only, and overlapping pairs.
    const int m = (trial % 4) + 1;
    float x[4][32]{};
    unsigned any = 0;
    for (int p = 0; p < m; ++p) {
      for (int lane = 0; lane < 32; ++lane) {
        const bool active =
            (trial % 17 != 0) && ((next_u32() & 3u) == 0u);
        if (active) {
          const float u =
              static_cast<float>((next_u32() & 0xFFFFu) + 1u) * 0.00031f;
          x[p][lane] = u * u;
          any |= (1u << lane);
        } else {
          x[p][lane] = 0.0f;  // ReLU^2 exact +0.0f
        }
      }
    }

    // Reference: dense 32-element accumulation (`t = 0..15` then `16..31`).
    float ref[4][4]{};
    for (int p = 0; p < m; ++p) {
      for (int i = 0; i < 4; ++i) {
        float s = 0.0f;
        for (int t = 0; t < 16; ++t) {
          const std::uint32_t nib = (packed_w[t] >> (8 * i)) & 15u;
          s = std::fmaf(kFp4Lut[nib], x[p][t], s);
        }
        for (int t = 0; t < 16; ++t) {
          const std::uint32_t nib = (packed_w[t] >> (8 * i + 4)) & 15u;
          s = std::fmaf(kFp4Lut[nib], x[p][16 + t], s);
        }
        ref[p][i] = s;
      }
    }

    // v0.3.1 `MoeDownPairsDot`: split `pm_lo` / `pm_hi` without `w[16]`.
    float got[4][4]{};
    if (any != 0u) {
      const unsigned pm_lo = any & 0xFFFFu;
      const unsigned pm_hi = (any >> 16) & 0xFFFFu;
      for (unsigned m0 = pm_lo; m0 != 0u; m0 &= m0 - 1u) {
        const int t = __builtin_ctz(m0);
        const std::uint32_t wt = packed_w[t];
        float wv[4];
        for (int i = 0; i < 4; ++i)
          wv[i] = kFp4Lut[(wt >> (8 * i)) & 15u];
        for (int p = 0; p < m; ++p) {
          const float x0 = x[p][t];
          for (int i = 0; i < 4; ++i)
            got[p][i] = std::fmaf(wv[i], x0, got[p][i]);
        }
      }
      for (unsigned m1 = pm_hi; m1 != 0u; m1 &= m1 - 1u) {
        const int t = __builtin_ctz(m1);
        const std::uint32_t wt = packed_w[t];
        float wv[4];
        for (int i = 0; i < 4; ++i)
          wv[i] = kFp4Lut[(wt >> (8 * i + 4)) & 15u];
        for (int p = 0; p < m; ++p) {
          const float x1 = x[p][16 + t];
          for (int i = 0; i < 4; ++i)
            got[p][i] = std::fmaf(wv[i], x1, got[p][i]);
        }
      }
    }

    assert(std::memcmp(ref, got, sizeof(ref)) == 0);
  }

  // 2. 0-ULP (`memcmp`-identical across all 8 subgroup lanes) equivalence of
  //    `GdpRecurFusedKernel`'s 3-step `__shfl_xor` (4, 2, 1) butterfly vs the
  //    prior LDS `((x0+x4)+(x2+x6))+((x1+x5)+(x3+x7))` reduction.
  for (int trial = 0; trial < 5000; ++trial) {
    float lane_v[8];
    for (int l = 0; l < 8; ++l) {
      if (trial == 0) {
        lane_v[l] = (l & 1) ? -0.0f : +0.0f;
      } else {
        const auto raw = static_cast<std::int32_t>(next_u32());
        lane_v[l] = static_cast<float>(raw) * 1.0e-7f;
      }
    }
    const float lds_ref =
        ((lane_v[0] + lane_v[4]) + (lane_v[2] + lane_v[6])) +
        ((lane_v[1] + lane_v[5]) + (lane_v[3] + lane_v[7]));

    float cur[8];
    std::memcpy(cur, lane_v, sizeof(cur));
    for (const int mask : {4, 2, 1}) {
      float next[8];
      for (int l = 0; l < 8; ++l)
        next[l] = cur[l] + cur[l ^ mask];
      std::memcpy(cur, next, sizeof(cur));
    }
    for (int l = 0; l < 8; ++l)
      assert(std::memcmp(&lds_ref, &cur[l], sizeof(float)) == 0);
  }
}

void TestV040HybridTreeAndSampledScreen() {
  using namespace gufo::models::nemochonk::strigid;

  // 1. Sibling-pair topology (`MtpDraftTree` Step 1 `M = 2`): row 0 (`d0`) at
  //    `pos0` attends to `[0..pos0]`, while row 1 (`d0_alt`) at `pos0 + 1`
  //    attends to `[0..pos0 - 1]` and `pos0 + 1` while masking `pos0` (`d0`).
  const auto sib = MakeSiblingPairTopo();
  assert(sib.linear == 0);
  assert(!IsTreeKeyMasked(sib, 0, 100, 99));
  assert(!IsTreeKeyMasked(sib, 0, 100, 100));
  assert(!IsTreeKeyMasked(sib, 1, 100, 99));
  assert(IsTreeKeyMasked(sib, 1, 100, 100));   // masks sibling d0!
  assert(!IsTreeKeyMasked(sib, 1, 100, 101));  // sees self d0_alt!

  // 2. EV-gated 8-seat hybrid tree construction (`BuildHybridGreedyTree`):
  //    Forked distribution at depth 0 (`p0 ~ 0.60 / 0.34`) with strong branches
  //    and a 2-token session lookup tail -> expands up to 8 valid topological
  //    rows (`parent[t] < t`), with exact ancestor bitmasks.
  const std::int32_t ids0[4] = {10, 20, 30, 40};
  const float lg0[4] = {5.0f, 4.43f, -4.0f, -5.0f};  // p0 ~ [0.635, 0.359, ...]
  const std::int32_t ids1a[4] = {11, 12, 13, 14};
  const float lg1a[4] = {5.0f, 4.1f, -4.0f, -5.0f};  // p1a ~ [0.708, 0.288, ...]
  const std::int32_t ids1b[4] = {21, 22, 23, 24};
  const float lg1b[4] = {6.0f, 1.0f, -4.0f, -5.0f};  // p1b ~ [0.993, ...]
  const std::int32_t ids2[4] = {111, 112, 113, 114};
  const float lg2[4] = {6.0f, 1.0f, -4.0f, -5.0f};   // p2 ~ [0.993, ...]
  const std::int32_t tail[2] = {501, 502};

  HybridDraftInputs in;
  in.root_token = 1;
  in.max_rows = 8;
  in.vocab_size = 262144;
  in.ids0 = ids0;
  in.lg0 = lg0;
  in.k0 = 4;
  in.ids1a = ids1a;
  in.lg1a = lg1a;
  in.k1a = 4;
  in.ids1b = ids1b;
  in.lg1b = lg1b;
  in.k1b = 4;
  in.ids2 = ids2;
  in.lg2 = lg2;
  in.k2 = 4;
  in.lookup_tail = tail;
  in.tail_from_session = true;

  const auto plan = BuildHybridGreedyTree(in, [](std::int32_t t) {
    return t == 2;  // token 2 is EOS
  });
  assert(plan.rows == 8);
  assert(plan.topo.linear == 0);
  for (int r = 1; r < plan.rows; ++r) {
    const int p = plan.topo.parent[r];
    assert(p >= 0 && p < r);
    // Row r must see all ancestors of p plus itself, and mask non-ancestors.
    assert(plan.topo.anc_mask[r] ==
           static_cast<std::uint8_t>(plan.topo.anc_mask[p] | (1u << r)));
    assert(!IsTreeKeyMasked(plan.topo, r, 500, 499));
    assert(!IsTreeKeyMasked(plan.topo, r, 500, 500));
    assert(!IsTreeKeyMasked(plan.topo, r, 500, 500 + p));
    assert(!IsTreeKeyMasked(plan.topo, r, 500, 500 + r));
  }

  // Simulate trunk choosing `d0_alt -> d0_alt_1` (`20 -> 21`): must accept both
  // branch tokens in a single pass!
  int seat_20 = -1, seat_21 = -1;
  for (int r = 1; r < plan.rows; ++r) {
    if (plan.tokens[static_cast<std::size_t>(r)] == 20)
      seat_20 = r;
    if (plan.tokens[static_cast<std::size_t>(r)] == 21)
      seat_21 = r;
  }
  assert(seat_20 > 0 && seat_21 > seat_20);
  std::array<std::int32_t, 8> fake_pred{};
  fake_pred.fill(999);
  fake_pred[0] = 20;
  fake_pred[static_cast<std::size_t>(seat_20)] = 21;
  fake_pred[static_cast<std::size_t>(seat_21)] = 777;
  const auto accepted = WalkAcceptedGreedyTree(
      plan, [&](int pr, int /*cr*/, std::int32_t ctok) {
        return fake_pred[static_cast<std::size_t>(pr)] == ctok;
      });
  assert((accepted == std::vector<int>{0, seat_20, seat_21}));

  // 3. Stop-token promotion: if `ids0[0]` is EOS (2), seat 1 promotes `ids0[1]`
  //    (20) rather than wasting a verification row on EOS.
  const std::int32_t ids0_eos[2] = {2, 20};
  const float lg0_eos[2] = {5.0f, 4.0f};
  HybridDraftInputs eos_in = in;
  eos_in.ids0 = ids0_eos;
  eos_in.lg0 = lg0_eos;
  eos_in.k0 = 2;
  eos_in.lookup_tail = {};
  const auto eos_plan =
      BuildHybridGreedyTree(eos_in, [](std::int32_t t) { return t == 2; });
  assert(eos_plan.rows >= 2 && eos_plan.tokens[1] == 20);

  // 4. Low-EV gating: when one linear path is confident and all branches have
  //    negligible probability (< 0.01), `plan.rows` stays at 4 (`GemvQ8<4>`,
  //    `linear == 1`) instead of wasting MoE bandwidth on 1% branches.
  const float lg_sharp[4] = {12.0f, 0.0f, -5.0f, -8.0f};
  HybridDraftInputs sharp_in = in;
  sharp_in.lg0 = lg_sharp;
  sharp_in.lg1a = lg_sharp;
  sharp_in.lg2 = lg_sharp;
  sharp_in.lookup_tail = {};
  const auto sharp_plan =
      BuildHybridGreedyTree(sharp_in, [](std::int32_t t) { return t == 2; });
  assert(sharp_plan.rows == 4);
  assert(sharp_plan.topo.linear == 1);

  // 4b. `tail_from_d1` session lookup short-circuit (skips Step-2 MTP GPU pass
  //     and extends `[root, d0, d1]` with up to 5 session tokens -> 8 rows):
  const std::int32_t d1_tail[5] = {50, 51, 52, 53, 54};
  HybridDraftInputs d1_tail_in = sharp_in;
  d1_tail_in.ids2 = nullptr;
  d1_tail_in.lg2 = nullptr;
  d1_tail_in.k2 = 0;
  d1_tail_in.tail_from_d1 = true;
  d1_tail_in.tail_from_session = true;
  d1_tail_in.lookup_tail = d1_tail;
  const auto d1_tail_plan =
      BuildHybridGreedyTree(d1_tail_in, [](std::int32_t t) { return t == 2; });
  assert(d1_tail_plan.rows == 8);
  assert(d1_tail_plan.topo.linear == 1);
  assert(d1_tail_plan.tokens[3] == 50 && d1_tail_plan.tokens[7] == 54);

  // 5. Hazard-free GPU KV/hidden compaction wave planner:
  //    - `[0, 4, 5]` (`dst = {1, 2}`, `src = {4, 5}` disjoint) -> 1 wave!
  //    - `[0, 2, 3]` (`2 -> 1` then `3 -> 2`, `dst 2 == src 2`) -> 2 waves!
  const auto w_disjoint = PlanHazardFreeCompaction(std::vector<int>{0, 4, 5});
  assert(w_disjoint.size() == 1 && w_disjoint[0].size() == 2);
  const auto w_overlap = PlanHazardFreeCompaction(std::vector<int>{0, 2, 3});
  assert(w_overlap.size() == 2 && w_overlap[0].size() == 1 &&
         w_overlap[1].size() == 1);
  assert(w_overlap[0][0].src == 2 && w_overlap[0][0].dst == 1);
  assert(w_overlap[1][0].src == 3 && w_overlap[1][0].dst == 2);

  // 6. Soundness certificate `ProveCompactSampledRowExact`:
  //    - `llm-ab-bench` `SAMPLED` (`T=1.0, top_p=0.95, top_k=20, min_p=0.005`)
  //      with 25 survivors above `upper_cut = 10.0` -> proven exact!
  std::vector<float> surv25;
  for (int i = 0; i < 25; ++i)
    surv25.push_back(21.0f - 0.4f * static_cast<float>(i));  // 21.0 .. 11.4
  assert(ProveCompactSampledRowExact(surv25, 10.0f, 262144, 1.0f, 20, 0.95f,
                                     0.005f, 1));
  //    - Peaked row with only 3 survivors `[25.0, 21.0, 19.0]` above
  //      `upper_cut = 14.0` (`T=1.0, top_p=0.95, top_k=20`): first 2 tokens
  //      already carry > 99.7% mass even if 17 missing tokens sat at `14.0` ->
  //      proven exact!
  const std::vector<float> peaked{25.0f, 21.0f, 19.0f};
  assert(ProveCompactSampledRowExact(peaked, 14.0f, 262144, 1.0f, 20, 0.95f,
                                     0.005f, 1));
  //    - Loose screen `upper_cut = 24.5` with `top_k = 0, top_p = 0.95` where
  //      262k missing tokens at `24.5` could overwhelm `[25.0]` -> MUST return
  //      `false` so `EnsureRowUnscreened` falls back to exact full Q8 row!
  assert(!ProveCompactSampledRowExact(peaked, 24.5f, 262144, 1.0f, 0, 0.95f,
                                      0.0f, 1));
}

}  // namespace

int main() {
  TestApiAuth();
  TestThinkingAnswerRoom();
  TestSpeculativeLookupAndNgram();
  TestMemoryArbiter();
  TestImageHandoffAndVisionRelay();
  TestNemoChonkMediumEffortOverride();
  TestFp8E4m3Codec();
  TestV031KernelMathParity();
  TestV040HybridTreeAndSampledScreen();
  std::cout << "strigid_core_tests: ALL 9 TEST SUITES PASSED.\n";
  return 0;
}
