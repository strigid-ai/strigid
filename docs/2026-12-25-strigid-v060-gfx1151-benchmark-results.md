# 2026-12-25 Strigid `v0.6.0` — Gufo `v0.45.0` Synchronization, `IQ4_NL` Megakernel Fusion & Strix Halo (`gfx1151`) Benchmarks

This document records the architecture, bit-exactness verification, and controlled hardware evaluation of **Strigid `v0.6.0`** on a 128 GB unified-LPDDR5X **AMD Strix Halo** (`Ryzen AI Max+ 395` / `Radeon 8060S`, `gfx1151`) host running **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`)** with Strigid's direct-from-`BF16` **`Aggressive IQ4_NL` mixed-dense** checkpoint (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf`, `50.20 GiB`) + native 30-layer `BF16` ViT (`3.14 GiB`) + `128 MiB` `.sngram` table.

---

## 1. Engineering Scope (`Phase 1` + `Phase 2` + `IQ4_NL` Megakernel Fusion)

Upstream [`gufo-org/gufo` `v0.45.0`](https://github.com/gufo-org/gufo/releases/tag/v0.45.0) (MIT, 2026-12-24) introduced major algorithmic, speculative, batching, and prefill improvements for `nemochonk_nano` targeting `Q8_0`-repacked dense projections. Because Strigid `v0.5.0` already halved active trunk dense DRAM traffic (`86.4%` of non-head trunk dense traffic in 4.5-bit `IQ4_NL`), porting Gufo `v0.45.0` and extending every new megakernel and WMMA tile to Strigid's mixed `IQ4_NL + Q8_0 + MXFP4 + FP8-DSA` layout made both sets of optimisations **compound multiplicatively**:

### Phase 1 — Single-Stream Decode, RaBitQ Head Screening, Zero-Copy Rollback & Bugfixes
1. **RaBitQ 1-Bit + 2-Bit Walsh-Hadamard Rotated `ScreenHead` ([`nemochonk_head_screen.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_head_screen.hip)):**
   - Replaces the 4-bit Cauchy-Schwarz screen with a randomized 2-round `1,024`-point Walsh-Hadamard rotated 1-bit + 2-bit sketch (`8.33 σ`, $2^{-50}$ miss bound) over the `Q8_0` `262,144 × 3,072` LM head, eliminating `~348 MB`/step of full-head DRAM reads on both greedy and `min_p`-screened verification/decode steps while shrinking resident screen tables by `~250 MB`.
   - Lifts pure single-token autoregressive decode (`MTP off`) on `Aggressive IQ4_NL` to **`72.6 tok/s`** (`59.5 tok/s` unscreened full head; `0` tokens or surviving logits differ from `FullLogits`).
2. **Half-Column (`1,536`-Dim) MTP Sign Shortlist, Fused MTP Kernels & Pinned `HostOut` ([`nemochonk_draft_head.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_draft_head.hip)):**
   - Ranks the `262,144`-token vocabulary using the 1-bit signs of the `1,536` highest-energy LM-head columns (`50%` less sign-head traffic) before exact `Q8_0` `GatherGemvQ8` rescoring of the top `2,048` shortlist candidates, with fused `MtpInput` / `MtpResidualNorm` / `MtpOutput` kernels and direct device writes to pinned `HostOut` (`1.77 ms` per draft step).
3. **`IQ4_NL`-Fused `GdpMegaKernel`, Dual-Stream `QueueExperts` Overlap & Zero-Copy GDP Row-Log ([`nemochonk_mega_gdp.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_mega_gdp.hip), [`nemochonk_gdp_settle.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_gdp_settle.hip)):**
   - Extended `GdpMegaKernel` with `ab_w` (`gdp_tail1`) and `kIq4Proj` / `kIq4Out` specializations so all 32 GDP blocks fuse `18,432` `IQ4_NL` `q|k|v|gate` rows + `96` `Q8_0` `alpha|beta` rows + causal conv1d + Householder recurrence + RMSNorm + striped `IQ4_NL` `gdp_out` into **one single megakernel launch** (`19.30 ms` for a complete 3-row 95B verification pass).
   - Overlaps MoE router + latent projections (`QueueExperts` on `side_`) and MQA indexer head projections (`idx_side_`) concurrently with the sequence mixer, plus idle-DRAM LLC `Prefetch` ([`nemochonk_prefetch.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_prefetch.hip)).
   - Replaces `48 MB`/step `CopyRegions` GDP state snapshots and the `1.5 GB` `batch_snap_` arena with a zero-copy two-sided row log (`GdpReplayRows`, `0.10 ms` accept overhead).
4. **Dynamic `VerifyPlanner`, `CoupledSampling`, Screened Guided Grammar & Safety Fixes ([`nemochonk_coupled.cpp`](../engine/src/models/nemochonk_nano/nemochonk_coupled.cpp), [`inference_backend.cpp`](../engine/src/serving/text/inference_backend.cpp)):**
   - Calibrated logistic `VerifyPlanner` chooses dynamically between `1..3` chain drafts and 4-row branch trees (`mode 1 / 2`) while deferring to `StrigidSessionLookup` / `.sngram` (`up to 7` drafts) on context hits — raising end-to-end accepted draft yield from **`54.22%` to `74.29%`** (`25,682 / 34,571` drafts accepted).
   - Enables `CoupledSampling` (Gumbel-max with `min_p`), `CollectNear` GPU survivor compaction, and multi-token `GuidedForced` grammar verification on **both greedy and sampled** constrained tool-call/JSON requests (`#2366`), plus `#2331` (`FP8 E4M3FN` `TopKCandKernel` tie-overflow fix), `#2336` (`HostAllocations` pinned vision/engine buffers, cutting 30-layer ViT latency from `0.51 s` to **`0.14 s`**), unified sub-`256` `AttentionSplitCombine`, and answer-room clamping whenever `!IsContent(initial)` (protecting short `max_tokens` replies when `[THINK]` still opens at `"low"` effort).

### Phase 2 — 16-Row Multi-User Batched MTP & Half-Wave `v_permlanex16` `IQ4_NL` WMMA Prefill
1. **16-Row `BatchVerifyPlanner`, `MtpDraftLanes` & `IQ4_NL` `GdpBatchMega` ([`nemochonk_mega_batch.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_mega_batch.hip)):**
   - Runs lockstep multi-session GPU MTP drafting (`MtpDraftLanes` / `SignScoresChunkTopLanes`, mixed greedy + sampled top-`k`) and dynamically allocates a shared `16`-row verification budget across up to `16` concurrent sessions (`--sessions 8` default).
   - Extended `GdpBatchKernel` with `ab_w` + `kIq4Proj` across `rows = 1..16` alongside cross-lane fused `AttentionSplitCombineLanes`, `MqaProjEpilogueLanes` (`FP8 E4M3FN`), `IndexerScoresLanes`, `TopKSmallLanes`, and `LanesFollowOne`.
2. **Half-Wave `v_permlanex16` (`SwapHalves`) `IQ4_NL` WMMA Prefill & 112-Row Work-Stealing `MoeRegW` ([`nemochonk_prefill.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_prefill.hip), [`nemochonk_gdp_prefill.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_gdp_prefill.hip)):**
   - Extended `GemmQ8RegWKernel`'s half-wave `v_permlanex16` (`SwapHalves`) WMMA weight-fragment sharing to `UnpackIq4Nl16U`, **halving per-WMMA `IQ4_NL` VALU unpack instructions** and saving 8 VGPRs per `WB` pair — turning `v0.5.0`'s `-3.4%` `IQ4_NL` prefill deficit into a **`+18.7%` to `+21.7%` prefill speedup** (`2,723 tok/s` at `8k`, `2,669 tok/s` at `32k`, `2,570 tok/s` at `100k` — **`+14.5%` faster than `v0.4.0` `Q8_0`!**).
   - Combines 112-row atomic work-stealing `MoeRegWKernel`, load-time `-0 -> +0` `MXFP4` nibble normalization, `Relu2x8` / `Silu8` batched activations, VGPR-bank-scheduled `GdpRecurPrefill`, prefetched `AttentionPrefill`, and `4,096`-row shared / `5,632`-row solo final prompt pass planning ([`nemochonk_pass_plan.hpp`](../engine/src/models/nemochonk_nano/nemochonk_pass_plan.hpp)).

---

## 2. Bit-Exactness & GPU Parity Verification (`gfx1151`)

Every CPU unit test, micro-kernel exhaustive/invariance test, and full-model `Aggressive IQ4_NL` + embedded-MTP GPU oracle passed with **`0` differences** (archived in [`assets/generated/oracle_parity_v060.txt`](assets/generated/oracle_parity_v060.txt)):

| Verification Suite | Scope on `gfx1151` (`Aggressive IQ4_NL` + `__embedded__` MTP) | Result |
|---|---|---|
| `strigid_core_tests` · `probe_test` · `text_test` · `coupled_test` | 9 Strigid core suites, GGUF probe, 122 chat/tool goldens, coupled chi-square + `400,000/400,000` `CollectNear` proofs + `VerifyPlanner`/`BatchVerifyPlanner` | **`ALL PASS` (`0` failed)** |
| `strigid-activations-test` | `Relu2x8` & `Silu8` vs scalar reference over **all $2^{32}$ IEEE-754 `FP32` inputs** | **`0 / 2^32` differ (`PASS`)** |
| `strigid-recurrence-test` | `GdpRecurPrefill` vs `GdpRecur` across `1..333` rows (outputs, final state, in-pass captured states) | **`Bit-identical (`PASS`)** |
| `strigid-indexer-test` | `FP8 E4M3FN` `#2331` tie-overflow stress (`4,000` / `5,000` / all-tied keys × `decode`, `prompt`, `tree 1`, `tree 2`) | **`32/32` exact (`0` ids differ)** |
| `strigid-gemv-bench` & `strigid-prefill-bench --check-only` | `IQ4_NL` + `Q8_0` `GemvQ8` (`rows=1..12`), `SwapHalves` `GemmQ8`, `MoeRegW` (`fold` & `f16`), `AttentionPrefill` batch invariance (`1, 7, 64, 333, 512, 2048, 4096`) | **`ALL CHECKS PASS` (`0` failures)** |
| `strigid-rollback-check` | Zero-copy `GdpReplayRows` across prompts `32`, `240`, `2030` (crossing `256` & `2048`), `verify 1..8 keep 1..8`, `tree 1/2 row 0..3`, `VerifyBatch`, `AbandonVerify` vs 1-token AR | **`yes` (`0` differences)** |
| `strigid-spec-check` | `AR == RaBitQ Screened (72.6 tok/s) == MTP2 == Chunk 77 == Tree4 == VerifyPlanner (98.5 tok/s) == CoupledSampling == Guided Grammar (110.5 tok/s)` | **Every check `yes` (`0` diffs)** |
| `strigid-batch-check` | 8 sessions (`300..4096` tok): `DecodeBatch (200.6 tok/s) == VerifyBatch (179.5 tok/s) == MtpDraftLanes == Coupled == serial` | **Every check `yes` (`0` diffs)** |

---

## 3. End-to-End Strix Halo (`gfx1151`) Benchmark Results (`v0.6.0` vs `v0.5.0` vs `v0.4.0`)

![Strigid v0.5.0 → v0.6.0 Gufo v0.45.0 + IQ4_NL Megakernel Fusion Gains Summary](assets/images/strigid-v060-gains.png)

All HTTP benchmarks were measured on client wall-clock over streaming `/v1/chat/completions` on isolated loopback (`127.0.0.1:18735`) with identical model weights (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf` + `mmproj-BF16.gguf` + `nemochonk.sngram`), `--context 262144 --max-tokens 32768 --reasoning-budget 2048 --thinking-answer-room 1024 --cache-ram-bytes 17179869184 --speculative mtp`, and `--sessions 8`.

Raw outputs: [`strigid-v060-summary.json`](assets/generated/strigid-v060-summary.json), [`strigid-v060-det.json`](assets/generated/strigid-v060-det.json), [`strigid-v060-conc-sweep.json`](assets/generated/strigid-v060-conc-sweep.json), and [`gemv_bench_v060.txt`](assets/generated/gemv_bench_v060.txt).

### 3.1 Deterministic Speed & Reasoning/Math Accuracy (`temperature = 0`)

| Task (`Verification Criterion`) | `v0.4.0` (`Q8_0`) | `v0.5.0` (`Aggr. IQ4_NL`) | `v0.6.0` (`Aggr. IQ4_NL`) | `v0.5.0 → v0.6.0` Gain | `v0.4.0 → v0.6.0` Gain | Verification |
|---|---:|---:|---:|---:|---:|---|
| **`math`** (`47 * 70 + 15 = 3305`) | `86.78` | `103.56` | **`152.81 tok/s`** (`133.51` wall) | **`+47.6%`** | **`+76.1%`** | Exact `3305` |
| **`code`** (`C++20 binary search`) | `67.18` | `89.75` | **`138.17 tok/s`** (`129.67` wall) | **`+54.0%`** | **`+105.7%` (`2.06×`)** | Complete C++20 + 3 `assert`s |
| **`json`** (`primes < 15, count: 6, sum: 41`) | `79.39` | `95.14` | **`127.94 tok/s`** (`106.83` wall) | **`+34.5%`** | **`+61.2%`** | Exact `{"primes":[2,3,5,7,11,13],"count":6,"sum":41}` |
| **`logic`** (`bat & ball = 5 cents`) | `76.82` | `90.14` | **`125.62 tok/s`** (`118.14` wall) | **`+39.4%`** | **`+63.5%`** | Exact `5 cents` + algebraic proof |
| **`hard_dag_json`** (`shortest path 0..4`) | `79.02` | `99.51` | **`124.83 tok/s`** (`112.21` wall) | **`+25.4%`** | **`+58.0%`** | Exact `{"dist":[0,3,2,8,10],"path_to_4":[0,2,1,3,4]}` |
| **`hard_mod_math`** (`7^2026 + 13^2026 mod 100`) | `77.44` | `90.50` | **`118.18 tok/s`** (`116.45` wall) | **`+30.6%`** | **`+52.6%`** | Exact `ANSWER: 58` |

### 3.2 `llm-ab-bench` Single-Stream Decode (3-Trial Medians, Random UUID Nonce per Trial)

| Workload | `v0.4.0` (`Q8_0`) | `v0.5.0` (`IQ4_NL`) | `v0.6.0` Median (`tok/s`) | `v0.6.0` Peak Trial | `v0.5.0 → v0.6.0` | `v0.4.0 → v0.6.0` |
|---|---:|---:|---:|---:|---:|---:|
| **`edit-greedy`** | `73.38` | `83.32` | **`155.41`** (`145.56` wall) | **`156.05`** | **`+86.5%`** | **`+111.8%` (`2.12×`)** |
| **`edit-sampled`** (`T=1, p=0.95, k=20`) | `85.48` | `100.11` | **`134.53`** (`127.08` wall) | **`136.77`** | **`+34.4%`** | **`+57.4%`** |
| **`toolcall-greedy`** | `66.32` | `77.56` | **`119.50`** (`115.27` wall) | **`119.77`** | **`+54.1%`** | **`+80.2%`** |
| **`code-greedy`** | `60.09` | `71.09` | **`107.87`** (`105.61` wall) | **`112.04`** | **`+51.7%`** | **`+79.5%`** |
| **`code-sampled`** (`T=1, p=0.95, k=20`) | `58.00` | `69.49` | **`98.40`** (`96.57` wall) | **`98.55`** | **`+41.6%`** | **`+69.7%`** |
| **`toolcall-sampled`** (`T=1, p=0.95, k=20`) | `64.13` | `75.73` | **`93.97`** (`90.93` wall) | **`95.67`** | **`+24.1%`** | **`+46.5%`** |
| **`think-greedy`** | `62.41` | `74.50` | **`91.78`** (`90.11` wall) | **`94.81`** | **`+23.2%`** | **`+47.1%`** |
| **`prose-greedy`** | `55.22` | `64.24` | **`84.11`** (`82.90` wall) | **`86.47`** | **`+30.9%`** | **`+52.3%`** |
| **`think-sampled`** (`T=1, p=0.95, k=20`) | `59.16` | `71.66` | **`80.49`** (`79.16` wall) | **`85.34`** | **`+12.3%`** | **`+36.1%`** |
| **`prose-sampled`** (`T=1, p=0.95, k=20`) | `52.28` | `62.66` | **`74.96`** (`73.99` wall) | **`75.49`** | **`+19.6%`** | **`+43.4%`** |

### 3.3 Multi-User Concurrency (`1..8` Streams), Cold Prefill (`8k..100k`), Agent TTFT & Multimodal Gates

| Metric | `v0.4.0` (`Q8_0`) | `v0.5.0` (`IQ4_NL`) | `v0.6.0` (`IQ4_NL`, `--sessions 8`) | `v0.5.0 → v0.6.0` Gain & Notes |
|---|---:|---:|---:|---|
| **`llm-ab-bench` `conc=2`** (greedy wall agg) | `96.72 tok/s` | `106.61 tok/s` | **`156.56 tok/s`** (`86.04`/stream) | **`+46.9%`** (`166.3 tok/s` sustained decode; `0.263 s` max TTFT) |
| **`llm-ab-bench` `conc=4`** (greedy wall agg) | `108.39 tok/s` | `122.68 tok/s` | **`180.49 – 186.85 tok/s`** (`51.80`/stream) | **`+47.1% to +52.3%`** (`205.7 tok/s` sustained decode; `0.575 s` max TTFT) |
| **8-Stream Concurrency `conc=8`** (`greedy` / `sampled`) | *(4-slot cap)* | *(4-slot cap)* | **`175.6 / 172.3 tok/s` wall (`190.2 / 185.7` decode)** | `8 × 262k` slots; `82.8% / 86.5%` `BatchVerifyPlanner` acceptance (`200.6` `batch_check`) |
| **Cold Prefill `8k` (`6,956` tok)** | `2,379.0 tok/s` | `2,290.3 tok/s` (`3.04 s`) | **`2,723.4 tok/s` (`2.56 s` TTFT)** | **`+18.9%`** over `v0.5.0` (**`+14.5%`** faster than `Q8_0` via `SwapHalves` WMMA!) |
| **Cold Prefill `32k` (`27,821` tok)** | `2,328.0 tok/s` | `2,193.6 tok/s` (`12.69 s`) | **`2,668.8 tok/s` (`10.42 s` TTFT)** | **`+21.7%`** over `v0.5.0` (**`+14.6%`** faster than `Q8_0`; `-2.27 s` TTFT) |
| **Cold Prefill `100k` (`99,834` tok)** | `2,166.0 tok/s` | `2,166.0 tok/s` | **`2,570.1 tok/s` (`38.85 s` TTFT)** | **`+18.7%`** over `v0.5.0` (`FP8 E4M3FN` DSA + `SwapHalves` + 112-row `MoeRegW`) |
| **Coding-Agent `38k` Warm TTFT (`16` turns)** | `0.79 s` | `0.79 s` | **`0.68 s` median (`0.80 s` max)** | `16 / 16` tool-call turns up to `38,117` tok (`1.69 s` median full turn wall) |
| **MTP Draft Acceptance Rate (`45,450` gen tok)** | `53.13%` | `54.22%` | **`74.29%` (`25,682 / 34,571`)** | **`+20.07 pp`** from calibrated `VerifyPlanner` / `BatchVerifyPlanner` |
| **Structured JSON & Multi-Turn Tool Calls** | `30/30` · `80/80` (`0.71 s`) | `30/30` · `80/80` (`0.63 s`) | **`30/30` JSON · `80/80` Tools (`0.52 s`)** | **`100%` accuracy · `-17.5%` tool latency** (`-26.8%` vs `v0.4.0`) |
| **30-Layer HIP ViT Vision (`--mmproj`)** | `0.39 – 0.47 s` | `0.51 s` | **`0.14 s` turn-1 & turn-2** | **`3.6×` faster** (`#2336` `HostAllocations` pinned vision upload) |
| **Loaded Host `MemAvailable` (`--sessions 8`)** | `50.7 – 52.2 GiB` | `53.7 GiB` (`54,959 MiB`) | **`55.2 GiB` (`56,522 MiB`, `58.4 GiB` text-only)** | **`+1.53 GiB` extra RAM** even after doubling `--sessions` from `4` to `8` (`20.0 GiB` free during post-118k `1024×1024` `MiniMax-H3-Image`) |

### 3.4 `strigid-gemv-bench --compare 1 3` Microbenchmark (`gfx1151`, [`gemv_bench_v060.txt`](assets/generated/gemv_bench_v060.txt))

| Projection | Shape (`N × K`) | `v0.6.0 Q8_0` (`rows=1 / 3`, tail scales) | `v0.6.0 IQ4_NL` (`rows=1 / 3`) | Peak Bandwidth (`%` of `256 GB/s`) | Notes |
|---|---|---:|---:|---:|---|
| **`head`** (`Q8_0` LM head) | `262,144 × 3,072` | `3,500.1 / 3,524.9 µs` | `1,898.8 / 1,938.1 µs` | **`244.5 GB/s` (`95.5%`)** | Screened via RaBitQ 1+2-bit `ScreenHead` (`~537` exact rows/step) |
| **`gdp_qkvg`** (32× GDP `q|k|v|gate`) | `18,432 × 3,072` | `257.8 / 257.6 µs` (`233.5 GB/s`) | **`142.7 / 146.8 µs`** | **`223.1 GB/s` (`87.1%`)** | **`1.81×` faster** than `v0.6.0 Q8_0` (`1.88×` vs `v0.5.0 Q8_0`); fused in `GdpMegaKernel` |
| **`dense_up`** (4× dense FFN) | `12,288 × 3,072` | `175.9 / 174.1 µs` (`230.3 GB/s`) | **`98.7 / 100.6 µs`** | **`215.1 GB/s` (`84.0%`)** | **`1.78×` faster** than `v0.6.0 Q8_0` |
| **`mqa_out`** (8× global MQA out) | `3,072 × 4,096` | `60.3 / 67.9 µs` (`221.8 GB/s`) | **`34.1 / 38.1 µs`** | **`207.7 GB/s` (`81.1%`)** | **`1.77× / 1.78×` faster** |
| **`up_shexp`** (28× shared expert) | `4,096 × 3,072` | `62.0 / 60.5 µs` (`221.0 GB/s`) | **`35.8 / 38.1 µs`** | **`197.7 GB/s` (`77.2%`)** | Overlapped on `side_` beside routed `MXFP4` experts |
| **`gdp_out`** (32× short-`K` GDP out) | `3,072 × 1,536` | `23.7 / 24.5 µs` (`211.3 GB/s`) | **`14.4 / 15.8 µs`** | **`183.9 GB/s` (`71.8%`)** | Fused striped tail inside `GdpMegaKernel` |
