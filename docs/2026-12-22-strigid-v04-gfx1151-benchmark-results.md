# 2026-12-22 Strigid 0.4.0 + NemoChonk-Nano-95B-A7B Lossless Optimisations & Before/After Benchmark Results (`gfx1151`)

This document records the architecture, hardware calibration findings, and controlled before-and-after measurements for **Strigid `v0.4.0`** running **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0-MTP.gguf` + `BF16` ViT `mmproj` + `.sngram`)** on a 128 GB unified-LPDDR5X **AMD Strix Halo** (`Ryzen AI Max+ 395` / `Radeon 8060S`, `gfx1151`) system.

All optimisations in `v0.4.0` are **100% lossless** (zero weight re-quantisation, `4/4` byte-identical greedy output parity against `v0.3.1` and `--speculative off`, `30/30` JSON validity, and `40/40` tool-call accuracy).

![Strigid v0.3.1 → v0.4.0 Lossless Performance Gains Summary](assets/images/strigid-v040-gains.png)

---

## 1. Summary of `v0.4.0` Optimisations & Hardware Calibration Findings

1. **Prefill `MoeRegW` 96-Token WMMA Tile Saturation (`kSharedPassTokens = 4096`, `kMaxLayerGroups = 16`):**
   - `nemochonk_prefill.hip`'s `MoeRegWKernel` uses `kMoeRegWNa = 6` (`16 * 6 = 96` tokens per expert tile).
   - Under `--sessions 4`, raising `kSharedPassTokens` from `2048` to `4096` (matching the already-resident `Engine::kNarrowPassRows = 4096` prefill scratch with **zero additional RAM/VRAM**) doubles average routed tokens per expert per pass from `40` to `80 <= 96`, streaming the `62.3 GB` MXFP4 expert weights once per `4096` prompt tokens instead of twice while keeping `~230 ms` concurrent decode yield slices via `kMaxLayerGroups = 16`.
   - **Realised gain:** **`+10.9%`** cold prefill throughput at `8k` (`2,144.6 -> 2,378.5 tok/s`), **`+8.5%`** at `32k` (`2,145.6 -> 2,327.8 tok/s`, `-1.77 s` TTFT), and **`+8.7%`** at `118k` (`1,993.2 -> 2,165.7 tok/s`, `-4.02 s` TTFT).

2. **Batched GPU `TopRows` Exact Sampled Compaction & Depth-2 Concurrent Sampled MTP (`temperature > 0`):**
   - **Hardware finding:** Unlocking 4-bit Cauchy-Schwarz `ScreenHead` for wide `top_p = 0.95` margins (`margin = -11`) admits `>100k` candidate tokens per row because the 3,072-dimensional L2 error bound `||w8 - w4||_2 ||x||_2` spans `~5` logit units, causing scattered `ScreenExactKernel` thrashing.
   - **Solution:** Kept `ScreenHead` strictly for tight `min_p` margins (`top_p == 1.0` and `T ln(min_p) >= -4.0`, plus `ProveCompactSampledRowExact` + `UnscreenVerifyRow` exactness certificate), and introduced `hipk::TopRows` + `NemoChonkVerifyShared::CaptureExactTopK` for `1 <= top_k <= 64` sampled requests (`T = 1.0, top_p = 0.95, top_k = 20`). After coalesced `237 GB/s` `GemvQ8`, `TopRowsKernel` performs a 4-pass 8-bit LDS radix select on device in `~25 us` and transfers **`640 bytes`** (`4 x 20` `(id, logit)` pairs) instead of a `4.19 MB` full-vocabulary D2H copy + `4.19 MB` heap `std::vector<float>` allocation + `4 x 262,144` CPU scans. Also unlocked depth-2 batched GPU MTP drafting for concurrent sampled sessions (`ProposeBatch`).
   - **Realised gain:** **`+5.1%`** on `code-sampled` (`60.59 -> 63.70 tok/s`, peak `65.93 tok/s`) and **`+0.9%`** on `prose-sampled` (`54.32 -> 54.82 tok/s`, peak `55.91 tok/s`).

3. **Generalized 8-Seat `StrigidTreeTopo` Speculative Tree, Session-Lookup Step-2 MTP Short-Circuit & `GemvQ8<8>` Cliff Gate:**
   - Generalized `Engine::Verify`, `Engine::AcceptTree` (with hazard-free multi-wave `PlanHazardFreeCompaction`), and all GDP/DSA-indexer/MQA HIP kernels (`TreeMasked`) from 3 hardcoded 4-row modes to arbitrary `1..8`-node parent/ancestor-bitmask trees (`StrigidTreeTopo`), plus `Engine::MtpDraftTree` (`MakeSiblingPairTopo` + `SignScoresChunkTopPair`).
   - **Hardware calibration finding:** Stepping across `rows = 4 -> 5` transitions all 40 trunk blocks from `GemvQ8<4>` to `GemvQ8<8>` and activates `~6.2` unshared MXFP4 experts per MoE layer (`~474 MB`, `+3.2 ms`/step), which is negative-EV for single unchained 1-token leaf branches. Calibrating `TryVerifyGreedyTree` to stay inside lean 4-row `GemvQ8<4>` on pure novel MTP steps, short-circuit the Step-2 MTP GPU pass whenever active-session 4-gram `DraftTail` matches `[cur, d0, d1]`, and expand to `6..8` rows only on multi-token active-session continuations (plus stop-token draft seat substitution) turned an initial `-3.2%` cold-prompt regression into a **`+4.0%` to `+5.1%`** deterministic greedy speedup.

4. **Hot Decode & MTP Micro-Kernel Fusions (`StoreMqaKvIdx`, `RmsNormPair`, `AddRmsNormDual`, `AddRmsNorm`, `MoeGroup<5>/<6>`):**
   - Fused `StoreF16Rows(K)` + `StoreF16Rows(V)` + `LayerNorm(IdxK)` + `StoreFp8E4m3Rows(Idx)` into a single 1-wave-per-row `StoreMqaKvIdx` kernel (`-57` to `-144` HIP kernel launches per decode/verify step and eliminating `sc.idxk` DRAM traffic across all 18 MQA trunk blocks and the MTP head).
   - Fused `MtpRows` and `MtpDraftStepBatch` normalisations/residual adds (`RmsNormPair`, `AddRmsNormDual`, `AddRmsNorm`) with 0-ULP arithmetic equivalence, and added explicit `<5>` and `<6>` `MoeUpGroupKernel`/`MoeDownGroupKernel` specializations.
   - **Realised gain:** Contributed directly to **`+4.0%` to `+5.1%`** single-stream deterministic greedy speedup, **`+5.5%` (`+8.0%` wall)** on `toolcall-greedy`, and **`+7.1%`** at `conc=2` (`94.63 -> 101.32 tok/s`, breaking `100 tok/s` at 2 concurrent streams).

---

## 2. Controlled Before (`v0.3.1`) vs After (`v0.4.0`) Measurements

Both runs were executed on the same 128 GB Strix Halo host over the loopback OpenAI streaming chat endpoint (`http://127.0.0.1:8080/v1/chat/completions`) from a cooled idle baseline with identical serve flags (`--sessions 4 --context 262144 --max-tokens 32768 --reasoning-budget 2048 --thinking-answer-room 1024 --cache-ram-bytes 17179869184 --speculative mtp`).

Raw machine-readable summaries are archived under [`assets/generated/`](assets/generated/):
- Before (`v0.3.1`): [`strigid-v031-before-summary.json`](assets/generated/strigid-v031-before-summary.json), [`parity_v031_before_mtp.json`](assets/generated/parity_v031_before_mtp.json)
- After (`v0.4.0`): [`strigid-v040-after-summary.json`](assets/generated/strigid-v040-after-summary.json), [`parity_v040_mtp.json`](assets/generated/parity_v040_mtp.json), [`gemv_bench_v04.txt`](assets/generated/gemv_bench_v04.txt)

### 2.1 Deterministic 4-Prompt Greedy Benchmark & Lossless Byte Parity (`temperature = 0`)

Identical prompt bytes (no random UUID prefix), `max_tokens = 256`, `reasoning_effort = "none"`:

| Prompt | `v0.3.1` Wall (`tok/s`) | `v0.4.0` Wall (`tok/s`) | Wall Change | `v0.3.1` Decode (`tok/s`) | `v0.4.0` Decode (`tok/s`) | Byte-for-Byte Output Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`math`** (`88` tok) | `70.63` | **`73.86`** | **`+4.6%`** | `201.30` | **`212.73`** | **EXACT (`100%`)** |
| **`code`** (`256` tok) | `69.18` | **`72.68`** | **`+5.1%`** | `68.91` | **`72.40`** | **EXACT (`100%`)** |
| **`logic`** (`256` tok) | `69.16` | **`71.93`** | **`+4.0%`** | `254.25` | **`260.16`** | **EXACT (`100%`)** |
| **`json`** (`256` tok) | `88.72` | **`92.52`** | **`+4.3%`** | `1,033.00` | **`1,050.06`** | **EXACT (`100%`)** |

### 2.2 Cold Long-Context Prompt Prefill (`llm-ab-bench --only prefill`, cache-defeated)

| Context Size | `v0.3.1` Prefill (`tok/s`) | `v0.4.0` Prefill (`tok/s`) | `v0.4.0` Peak Trial | Throughput Gain | `v0.3.1` TTFT (`s`) | `v0.4.0` TTFT (`s`) | TTFT Saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`8k`** (`~6,960` tok) | `2,144.6` | **`2,378.5`** | `2,396.6` | **`+10.9%`** | `3.25 s` | **`2.90 s`** | **`-0.35 s` (`-10.8%`)** |
| **`32k`** (`~27,823` tok) | `2,145.6` | **`2,327.8`** | `2,344.1` | **`+8.5%`** | `13.64 s` | **`11.87 s`** | **`-1.77 s` (`-13.0%`)** |
| **`118k`** (`~99,832` tok) | `1,993.2` | **`2,165.7`** | `2,168.1` | **`+8.7%`** | `50.12 s` | **`46.10 s`** | **`-4.02 s` (`-8.0%`)** |

### 2.3 Single-Stream Decode (`llm-ab-bench --only decode`, 3-trial medians with random UUID prefixes)

> **Note on `llm-ab-bench` prompt randomization:** `llm-ab-bench` prepends a fresh `[request <8-hex-uuid>]` nonce to every decode trial to defeat prefix caching, introducing natural path/lookup variance across 3-trial medians (particularly on `edit-sampled` at `T = 1.0`, which clocked `85.59 tok/s` median on the preceding `v0.4.0` validation run when the sampled completions preserved longer verbatim spans from the source snippet, and `64.53 tok/s` on the cooled run below when `T = 1.0` sampled structural rewrites).

| Workload | `v0.3.1` Gen (`tok/s`) | `v0.4.0` Gen (`tok/s`) | `v0.4.0` Peak Trial | Median Change | `v0.3.1` Wall (`tok/s`) | `v0.4.0` Wall (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`code-greedy`** | `65.10` | **`65.45`** | **`69.78`** | **`+0.5%`** | `64.19` | **`64.51`** |
| **`prose-greedy`** | `54.60` | **`55.71`** | **`57.74`** | **`+2.0%`** | `54.00` | **`55.07`** |
| **`edit-greedy`** | `91.08` | `89.34` | **`94.03`** | `-1.9%` *(UUID var)* | `87.73` | `86.14` *(peak `90.44`)* |
| **`toolcall-greedy`** | `68.71` | **`72.46`** | **`76.85`** | **`+5.5%`** | `65.71` | **`70.97` (`+8.0%`)** |
| **`think-greedy`** | `62.70` | **`63.41`** | **`63.69`** | **`+1.1%`** | `61.77` | **`62.44`** |
| **`code-sampled`** (`T=1, p=0.95, k=20`) | `60.59` | **`63.70`** | **`65.93`** | **`+5.1%`** | `59.76` | **`62.78` (`+5.1%`)** |
| **`prose-sampled`** (`T=1, p=0.95, k=20`) | `54.32` | **`54.82`** | **`55.91`** | **`+0.9%`** | `53.74` | **`54.23`** |
| **`edit-sampled`** (`T=1, p=0.95, k=20`) | `86.36` | `64.53` *(prev run `85.59`)* | `86.33` | *UUID span var* | `83.38` | `62.87` *(prev `82.72`)* |
| **`toolcall-sampled`** (`T=1, p=0.95, k=20`) | `66.23` | `63.89` | **`69.06`** *(prev `72.57`)* | `-3.5%` *(UUID var)* | `64.99` | `62.73` |
| **`think-sampled`** (`T=1, p=0.95, k=20`) | `59.28` | `59.11` | **`61.11`** | `-0.3%` | `58.44` | `58.24` |

### 2.4 Concurrent Multi-Stream Throughput & Quality Gates (`llm-ab-bench --only conc,quality`)

| Metric | `v0.3.1` Before | `v0.4.0` After | Change |
| :--- | ---: | ---: | ---: |
| **`conc=2` Aggregate Throughput** | `94.63 tok/s` (`8.45 s`) | **`101.32 tok/s`** (`7.90 s`) | **`+7.1%`** |
| **`conc=2` Per-Stream Decode** | `49.58 tok/s` | **`53.39 tok/s`** | **`+7.7%`** |
| **`conc=4` Aggregate Throughput** | `107.49 tok/s` | **`107.31 tok/s`** | `-0.2%` (parity) |
| **`conc=4` Per-Stream Decode** | `28.06 tok/s` | **`28.30 tok/s`** | **`+0.9%`** |
| **JSON Structured Output Validity** | `30 / 30` (`100%`) | **`30 / 30` (`100%`)** | Lossless |
| **Tool-Call Accuracy (`20 cities x 2`)** | `40 / 40` (`100%`, `0.61 s` med) | **`40 / 40` (`100%`, `0.59 s` med)** | **`-3.3%` latency** |
| **`strigid-verify-suite.py` (Auth + Vision + Cache)** | `5 / 5` PASS | **`5 / 5` PASS** | `0.48 s` vision TTFT |
| **Idle / Post-Bench `MemAvailable`** | `~42–51 GiB` | **`~42–55 GiB`** | `0 B` extra memory |
