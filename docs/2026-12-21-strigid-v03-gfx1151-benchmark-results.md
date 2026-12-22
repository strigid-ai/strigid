# Strigid 0.3.0 & 0.3.1 + NemoChonk-Nano-95B-A7B on Strix Halo (`gfx1151`): Audit & Evaluation Results

Date: 2026-12-21  
Hardware: AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, 128 GB LPDDR5X / 120 GiB GTT, Linux 7.0, ROCm 10.1.0 + `rocr-fixed-cwsr-rocm10.patch`)  
Builds: `Strigid 0.3.1` (`8755b2fb3402`) / `0.3.0` (`1819e327a707`) / `0.2.0` (`26db0991b48e`) — MIT clean-room fork of `gufo-org/gufo` `v0.44.0` (led by Google Gemini and assisted by xAI Grok)  
Raw data: [`docs/assets/generated/`](assets/generated/) (`strigid-nemochonk-v031-summary.json`, `parity_v031_mtp.json`, `strigid-nemochonk-v03-summary.json`, `parity_v03_mtp.json`, `gemv_bench_v03.txt`)

---

## 1. Executive Summary (`v0.3.0` Ranks 1–9 + `v0.3.1` Hardening & Kernel Polish)

Following an independent **`Gemini Neon (Extra-High)`** kernel and speculative-runtime audit of `v0.2.0` (`v0.3.0`, Ranks 1–9) and a 13-item codebase safety and register-pressure review by **xAI Grok** (`v0.3.1`, refined for `gfx1151`), **Strigid `v0.3.1`** delivers our highest single-stream, long-context, and multi-stream throughput on 128 GB Strix Halo while preserving full 8-bit `Q8_0` dense precision and `4/4` byte-identical greedy output:

1. **Rank 1 — Greedy `ScreenHead` & Dynamic 4-Row Tree Verification Under `reasoning_budget`:** Decoupled `prepared.capture_logits` from `reasoning_budget` on greedy steps and short-circuited `select_row()` on `ForcedToken()` (`speculative_verifier.cpp`), unlocking the 4-bit Cauchy-Schwarz `ScreenHead` and 2-step device-chained tree verification (`TryVerifyGreedyTree` + `MtpDraftTree2`) across 100% of greedy thinking, coding, and agent turns; eliminated the discontinuous `EffectiveReasoningBudget` cliff at `max_tokens=1025`.
2. **Rank 2 — Zero-GPU-Cost Grammar Drafting, Per-Length Misra-Gries `.sngram`, and `ScreenHead` on `Decode`:** Added `DraftGrammarTokens()` in `NemoChonkMtpDraftBackend` (`ProposeForRequest` & `ProposeBatch`) for deterministic JSON-schema/tool-call syntax, rebuilt the `128 MiB` (`4,194,304`-bucket) continuation table using 5 independent per-prefix-length `[1..5]` Misra-Gries heavy-hitter pools, expanded `StrigidSessionLookup` to `65,536` buckets (`1 MiB`) with shared-prefix `SyncIndex` invalidation and 512-token resume expiration, and enabled `ScreenHead` on greedy single-token `Decode` / `DecodeBatch` (while skipping `ScreenHead` via `last_decode_screen` on sampled `--speculative off` runs).
3. **Rank 3 — Pinned Token Ring, Single-Sync `ArgmaxHost`, and 2-Step Device-Chained `MtpDraftTree2`:** Replaced synchronous per-step H2D `hipMemcpy` token uploads with an 8-slot pinned ring (`Scratch::CopyTokens`), merged `Argmax` value/index readback into a single pinned stream sync (`Engine::ArgmaxHost`), and chained tree MTP steps 0 and 1 on device (`Engine::MtpDraftTree2`) with one host sync instead of two.
4. **Rank 4 + `v0.3.1` Refinement — Register `v_perm_b32` MXFP4 Unpack & Zero-Array `pm_lo`/`pm_hi` ReLU² Ballot MoE Down-Projection:** Replaced constant-array `Fp4()` table loads with branchless `__builtin_amdgcn_perm` register selection (`0` ULP), vectorized `MoeGroupEntries` via `__builtin_amdgcn_ballot_w32`, and in `v0.3.1` split `MoeDownPairsDot`'s ballot mask into `pm_lo = any & 0xFFFFu` and `pm_hi = (any >> 16) & 0xFFFFu` while eliminating the dynamically indexed `unsigned w[16]` VGPR array (~44% fewer FMAs, single scalar load shared across all 4 columns and `m` grouped tokens, `0` ULP change).
5. **Rank 5 + `v0.3.1` Batch Ceiling — Antisymmetric Two-Row `SignScoresChunkTopPair`, Pinned `MtpDraftStepBatch`, & Strict `<= 8`-Row `GemvQ8<8>` Ceiling:** Added a `48 KiB` FP32 LDS lookup kernel scoring two sessions against the `101 MB` 1-bit sign matrix in one DRAM read, staged all `MtpDraftStepBatch` D2H copies through pinned memory, and capped `DecodeBatch` `lane_rows` against `kSinglePassBatchRows = 8` (`4` rows/lane at `conc=2`, `2` rows/lane at `conc=3..4`, `1` row/lane at `conc=5..8`) so `VerifyBatch` never spills into `9..16` rows (`grid.y = 2`), lifting `conc=2` to **`98.75 tok/s`** and `conc=4` to **`106.56 tok/s`**.
6. **Rank 6 — `ScreenHead<12>` / `<16>` & Narrow-Row `GemvQ8` Occupancy:** Extended `ScreenHead` up to `kMaxScreenRows = 16` (with `v0.3.1` `tt >= rows` bounds guards) and preserved hoisted `qw[kRows][16]` register unpacking in `GemvQ8Kernel` (`head` sustaining **`232.9–237.2 GB/s`** across `rows=1..8`, `gdp_proj` **`224.1–229.8 GB/s`**, `0` ULP change).
7. **Rank 7 + `v0.3.1` Coalescing — Single-Sync Sparse `ScreenHead` Survivor Sampling:** Speculatively stages `survivor_count_` + the first `512` `(row, token_id, exact_logit)` triples (`~4 KiB` vs `4–16 MiB`) in a single stream sync for `min_p` sampled requests.
8. **Rank 8 + `v0.3.1` Shuffle — Fused Zero-LDS `GdpRecurFused`:** Fused `GdpPrep` (`beta`, `g` computation) directly into `GdpRecurKernel`'s `load()` wave prefetch (saving 24 kernel launches/pass) and replaced `__shared__ float red[32]` with a 3-step `__shfl_xor` (`4, 2, 1`) butterfly (`0` bytes LDS, `0` ULP across all 8 subgroup lanes).
9. **Rank 9 + `v0.3.1` Zero-Sync Filter — OCP FP8 E4M3FN Indexer Cache (`1 B`), `32k` Filtered DSA, & 16-Way V-Prefetch:** Converted `Session::Mqa::idx` from FP16 (`2 B`) to **OCP FP8 E4M3FN (`1 B`, `kStateLayoutVersion = 3`)** with branchless `v_perm_b32` `Fp8x16ToHalf16` unpacking, saving `~2.1 GiB` unified RAM, lowered `IndexerTopKFiltered` threshold to `32,768`, and added the `per_split >= max_per_split` early-return guard eliminating per-MQA-block host syncs (`1,998.4 tok/s` at `100k` prefill).
10. **Safety, Speculative State & Multimodal Hardening (`v0.3.0` + `v0.3.1`):** Ordered `BeginPass` ahead of `MtpDraftTree2`, registered `VerifyBatch` `pending_` lanes prior to logit unpacking with an outer `Abandon()` guard, replaced `fork()` with `posix_spawn`, raised cold `MiniMax-H3-Image` admission accounting to `34 GiB` + `16 GiB` relief cushion (`56 GiB` target, `40 GiB` hard floor) armed only after HTTP `2xx`, keyed `StrigidVisionRelay` on UTF-8 codepoint-safe 500-byte prompt prefixes, and stripped `?query` suffixes on public probe routes.

---

## 2. End-to-End Streaming HTTP Comparison on 128 GB Strix Halo (`gfx1151`)

| Benchmark / Gate (`gfx1151`, 128 GB LPDDR5X) | `llama.cpp` (`Flash-Next` GGUF) | `Halogen 0.21.0` (`Flash-Next v2`, closed) | `Strigid 0.2.0` (`26db0991b48e`) | `Strigid 0.3.0` (`1819e327a707`) | **`Strigid 0.3.1` (`8755b2fb3402`, MIT)** |
|---|---:|---:|---:|---:|---:|
| Model scale (total / active) | ~80B / ~3–6B | ~80B / ~3–6B | 95.2B / ~6.7B | 95.2B / ~6.7B | **95.2B / ~6.7B (`A7B`, `Q8_0` dense)** |
| Cold prefill ~8k (`tok/s`) | 790 | 2,068 | 2,202 (`2,226` pk) | 2,120 | **2,134.3** (`3.25 s` TTFT) |
| Cold prefill ~32k (`tok/s`) | 774 | 2,209 | 2,168 (`2,228` pk) | 2,070 | **2,088.5** (`13.88 s` TTFT) |
| Cold prefill ~100–105k (`tok/s`) | 749 | 2,061 | 2,093 | 1,972 | **1,998.4** (FP8 indexer `-2.1 GiB` RAM) |
| Agent warm turn ~36–38k TTFT (`s`) | 2.49 | 0.95 | 0.79 | 0.78 (`0.685 s` min) | **0.79** (`0.696 s` min, `16/16` ok, `0` err) |
| Decode — Code (`greedy / sampled tok/s`) | 49.5 / 51.7 | 95 / 95 | 57.7 / 58.6 | 59.3 / 61.8 (`63.2` pk) | **62.68 / 57.56** (**`69.64 / 60.93` peak**) |
| Decode — Prose (`greedy / sampled tok/s`) | 33.9 / 36.3 | 63 / 63 | 54.6 / 53.5 | 55.3 / 52.7 | **53.41 / 54.13** (`59.45 / 54.21` peak) |
| Decode — Code edit (`greedy / sampled tok/s`) | 60.8 / 60.8 | 131 / 110 | 89.2 / 92.1 (`104.1` pk) | 83.9 / 62.9 (`99.5` pk) | **90.12 / 62.15** (**`92.75 / 88.51` peak**) |
| Decode — Tool call (`greedy / sampled tok/s`) | 52.4 / 52.8 | 100 / 98 | 69.9 / 63.3 | 72.9 / 66.6 (`76.6` pk) | **68.81 / 60.12** (`69.23 / 62.02` peak) |
| Decode — Thinking (`greedy / sampled tok/s`) | 41.9 / 39.6 | 73 / 71 | 59.9 / 59.2 | 61.3 / 57.8 (`6/6` `stop`) | **62.88 / 57.23** (`63.15 / 63.25` pk, `6/6` `stop`) |
| Concurrency — 2 streams (`total tok/s`) | 50.4 | 115 | 92.7 | 93.9 (`96.1` pk) | **98.75** (`52.49`/stream, `0.323 s` max TTFT) |
| Concurrency — 4 streams (`total tok/s`) | 50.1 (`17.5 s` wait) | 146 | 105.2 | 105.1 (`0.634 s` TTFT) | **106.56** (`27.77`/stream, `0.655 s` max TTFT) |
| Quality — JSON (`30`) / Tool calls (`80`) | 30/30 / 80/80 (`1.68 s`) | 30/30 / 80/80 (`1.03 s`) | 30/30 / 80/80 (`0.72 s`) | 30/30 / 80/80 (`0.73 s`) | **30/30 / 80/80 (`0.72 s` median)** |
| Greedy parity (`speculative on` vs `off`) | — | 2 / 4 | 4 / 4 (`2.14x`) | 4 / 4 (`2.18x`) | **4 / 4 byte-identical** (**`2.09x – 2.26x`**, up to **`89.81 tok/s`**) |
| Native 30-layer HIP ViT vision (`turn 1 / 2`) | Preset swap | No | `0.48 s` / `0.44 s` | `0.48 s` / `0.46 s` | **`0.39 s` / `0.47 s`** |
| Post-118k `MiniMax-H3-Image` co-residency | Engine swap | No (`404`) | Cold boot (`26.1 GiB`) | `21.7 GiB` free, `0.27 s` chat | **`21.9 GiB` free (`17.1 GiB` under concurrent 1.3k LLM prefill), `0.29 s` chat** |

---

## 3. `strigid-gemv-bench` `gfx1151` Bandwidth & Single-Pass `GemvQ8<8>` Cliff

Measured directly on 40-CU `gfx1151` (256 GB/s theoretical LPDDR5X peak; raw log in [`gemv_bench_v03.txt`](assets/generated/gemv_bench_v03.txt)):

| Projection | Shape (`n x k`) | `rows=1` | `rows=3` | `rows=4` | `rows=8` (`grid.y=1`) | `rows=12` (`grid.y=2`) |
|---|---|---:|---:|---:|---:|---:|
| `gdp_proj` | `18528 x 3072` | `269.9 us` (`224.1 GB/s`) | `263.1 us` (**`229.8 GB/s`**) | `265.9 us` (`227.5 GB/s`) | `276.0 us` (`219.1 GB/s`) | `533.4 us` (`113.4 GB/s`) |
| `dense_up` | `12288 x 3072` | `181.8 us` (`220.7 GB/s`) | `177.9 us` (**`225.5 GB/s`**) | `179.8 us` (`223.1 GB/s`) | `185.5 us` (`216.2 GB/s`) | `355.5 us` (`112.8 GB/s`) |
| `dense_down` | `3072 x 12288` | `185.6 us` (`216.1 GB/s`) | `177.5 us` (**`226.0 GB/s`**) | `189.5 us` (`211.7 GB/s`) | `213.8 us` (`187.6 GB/s`) | `314.1 us` (`127.7 GB/s`) |
| `eh_proj` (MTP) | `3072 x 6144` | `99.0 us` (`202.5 GB/s`) | `92.9 us` (**`215.8 GB/s`**) | `99.2 us` (`202.2 GB/s`) | `109.1 us` (`183.8 GB/s`) | `142.1 us` (`141.1 GB/s`) |
| `latent_down` | `768 x 3072` | `13.5 us` (**`185.1 GB/s`**) | `14.3 us` (`175.7 GB/s`) | `14.4 us` (`174.4 GB/s`) | `18.3 us` (`136.9 GB/s`) | `28.4 us` (`88.2 GB/s`) |
| `idx_q_b` | `512 x 3072` | `9.6 us` (**`174.2 GB/s`**) | `10.7 us` (`156.8 GB/s`) | `10.9 us` (`153.5 GB/s`) | `15.9 us` (`105.3 GB/s`) | `20.3 us` (`82.4 GB/s`) |
| `head` | `262144 x 3072` | `3648.5 us` (**`234.5 GB/s`**) | `3607.4 us` (**`237.2 GB/s`**) | `3636.8 us` (`235.3 GB/s`) | `3673.9 us` (`232.9 GB/s`) | `7281.9 us` (`117.5 GB/s`) |

---

## 4. Greedy Speculative Parity Progression (`--speculative off` vs `v0.2.0` / `v0.3.0` / `v0.3.1`)

| Prompt | `--speculative off` (`tok/s`) | `Strigid 0.2.0` (`tok/s`) | `Strigid 0.3.0` (`tok/s`) | **`Strigid 0.3.1` (`tok/s`)** | Speedup (`v0.3.1`) | Output Parity |
|---|---:|---:|---:|---:|---:|---|
| `math` (`47 * 70 + 15 = 3305`) | 39.54 | 84.76 | 85.72 | **88.39** | **2.24x** | **Byte-identical** |
| `code` (`merge_intervals`) | 39.53 | 84.92 | 85.34 | **87.47** | **2.21x** | **Byte-identical** |
| `logic` (`\$0.05` bat & ball) | 39.67 | 83.32 | 80.47 | **83.04** | **2.09x** | **Byte-identical** |
| `json` (`primes < 15`, `sum: 41`) | 39.66 | 83.59 | 86.51 | **89.81** | **2.26x** | **Byte-identical** |
