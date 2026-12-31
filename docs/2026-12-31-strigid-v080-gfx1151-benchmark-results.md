# Strigid `v0.8.0` — Non-Temporal `LoadOnce` (`IQ4_NL` + `Q8_0`), `top-p`/`top-k` Screened Head, 2-Stage MTP Shortlist & `PromptViews` Copies (`gfx1151`, Counterbalanced A/B/B/A Validated)

Date: 2026-12-31  
Host: `ai` — AMD Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 40 CUs / 20 WGPs, 32 MiB MALL/LLC, 128 GB unified LPDDR5X @ 256 GB/s theoretical peak, Linux `7.0.0-56-generic`, `ttm.pages_limit=31457280`, `amd_iommu=off`)  
Baseline (`A`): `Strigid v0.7.2` (`60be216c`, `localhost/strigid:v0.7.2` `d87eea7f2f51`)  
Candidate (`B`): `Strigid v0.8.0` (`localhost/strigid:v0.8.0` `ad1abd5505fe`)  
Checkpoint (unchanged): `NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf` (`50.20 GiB`) + `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (`3.15 GiB`) + `nemochonk.sngram` (`128 MiB`)

![Strigid v0.7.2 → v0.8.0 Counterbalanced A/B/B/A Gains](assets/images/strigid-v080-gains.png)

---

## 1. Executive Summary

Strigid `v0.8.0` ports four post-`v0.45.0` [`gufo-org/gufo`](https://github.com/gufo-org/gufo) engineering updates (`#2704`, `#2664` + `#2686` + `#2696`, `#2725`, and `#2690`) onto `Strigid v0.7.2` (`60be216c`) while extending non-temporal single-pass weight streaming (`LoadOnce` / `__builtin_nontemporal_load`) into Strigid's custom RDNA 3.5 `IQ4_NL` GEMV (`GemvQ8Rows<..., kIq4Nl=true>`) and `GdpMegaKernel` (`OutGemvStriped<..., kIq4Out=true>`) decode paths and preserving Strigid's `O(1)` `262k`-context `StrigidSessionLookup::FindLongRangeCopy`:

1. **Non-temporal `LoadOnce` across `IQ4_NL`, `Q8_0`, `MXFP4`, `PackDense12`, `ScreenHead`, and 1-row KV reads (`#2704` + Strigid `IQ4_NL` port):** Decode passes read `~3.8–5.5 GB` of weights once per forward pass — over `100×` Strix Halo's `32 MiB` MALL/LLC. Bypassing normal cache allocation on single-use weight reads keeps activations, row logs, prefetched weights, and the `17 MiB` first-stage MTP draft sketch resident in LLC. In `strigid-gemv-bench --compare 1 3`, `gdp_qkvg IQ4_NL` (`[18432 × 3072]`) climbs from `223.6` to **`248.4 GB/s` (`97.0%` of the `256 GB/s` LPDDR5X roofline, `+11.1%`)**, `dense_up IQ4_NL` from `215.4` to **`233.2 GB/s` (`+8.2%`)**, `mqa_out IQ4_NL` from `207.2` to **`224.8 GB/s` (`+8.6%`)**, and `head Q8_0` from `244.6` to **`247.0 GB/s` (`96.5%` of roofline)**. Pure-AR screened decode rises from `74.0` to **`76.9 tok/s` (`+3.9%`)**, 3-row screened verification drops from `18.74` to **`17.90 ms` (`-4.5%`)**, and 8-/16-session GPU `DecodeBatch` rises by **`+7.4%` / `+7.5%`** to **`231.7` / `291.1 tok/s`** (`0` diffs).
2. **`PromptViews` line-numbered & JSON-escaped coding-agent copies (`#2664`, `#2686`, `#2696`):** Asynchronously indexes stripped plain views of line-numbered source blocks (`123→`, `cat -n`, `123:` / `123|`) and JSON-escaped views (`\n`, `\"`, `\\`) of prompt files during prefill, feeding Strigid's 15-token zero-MTP copy verifier (`WithViewCopy`). Under 4-trial counterbalanced A/B/B/A reruns with identical reply lengths, editing a line-numbered file (`edit-numbered-greedy`, `500` matched tokens, byte-identical output) jumps from **`153.57` to `241.35 tok/s` (`+57.2%` gen, `243.17` max; `+46.6%` wall)**, and a realistic coding-agent `read_file` (numbered) → `write_file` (JSON tool call) turn (`edit-jsontool-greedy`, `595–598` matched tokens) jumps from **`150.65` to `226.81 tok/s` (`+50.6%` gen; `+40.8%` wall)**.
3. **Screened 262k LM head for `top-p`/`top-k` + 2-bit `ScreenBoundKernel`, 2-stage MTP shortlist & `1.5×` coupled draft sharpness (`#2704`):** Screens `top-k` and `top-k + top-p + min-p` requests (`-11.5 * T` window, falling back to full head only when unproven) and pure `top-p` without `top_k` (`-15 * T` exact window + 2-bit upper bounds on all remaining `262,144` rows via `ScreenBoundKernel`, verified at `72.9 tok/s` pure-AR with `0` wrong bounds across `262,144` rows). Combined with the 2-stage column-weighted MTP draft shortlist (`512` std-weighted lead columns → `1,024` second-stage columns on the top `~19%` rows, cutting draft reads from `50` to `23 MB/draft` and draft latency from `1.77` to **`1.53 ms`, `-13.6%`**), `PrefetchNext(drafting)` LLC preservation, and `1.5×` coupled draft logit-gap sharpness, single-stream `minp005-coupled` climbs **`+8.5%`** (`110.86 → 120.30 tok/s`), `code-sampled` (`top_p=0.95, top_k=20`, previously unscreened!) climbs **`+6.1%`** (`107.02 → 113.54 tok/s`), full-budget `700`-token pure `top_p=0.95` (`top_k=0`) climbs **`+2.6%` to `+6.2%`** (`95.86 tok/s` median, `104.62` max at `T=1.0`), and matched-mix MTP acceptance across `~103,000` tokens rises **`+1.04 pp`** (`73.64% → 74.68%`).
4. **2 MiB `DeviceHeapBytes` KFD queue-hang prevention & Windows VA reservation (`#2725`, `#2690`):** Rounds `hip::AllocateDevice`'s managed-memory fallback up to whole `2 MiB` blocks so freeing session scratch/rollback buffers on unified-memory `gfx1151` never splits a shared huge page and stalls a KFD `BARRIER_AND` queue, and holds low device VAs for registered host memory on Windows (`platform_pages_test`).

---

## 2. Counterbalanced A/B/B/A Protocol & Baseline Continuity (`v0.7.1 → v0.7.2`)

All HTTP benchmarks were executed back-to-back on `ai` (`127.0.0.1:18735`, live `strigid.service` and `strigid-image.service` stopped, silicon cooled to `<= 35°C` edge / `~11 W` PPT before every boot, `MemAvailable >= 42.4 GiB` throughout) in strict counterbalanced **A/B/B/A** order:

- **Phase 1 (`A1`):** `v0.7.2` (`d87eea7f2f51`), round 1 (`trials = [0, 1]`)
- **Phase 2 (`B1`):** `v0.8.0` (`ad1abd5505fe`), round 1 (`trials = [0, 1]`)
- **Phase 3 (`B2`):** `v0.8.0` (`ad1abd5505fe`), round 2 (`trials = [2, 3]`)
- **Phase 4 (`A2`):** `v0.7.2` (`d87eea7f2f51`), round 2 (`trials = [2, 3]`)

**Note on `v0.7.1 → v0.7.2` baseline continuity:** `v0.7.2` (PR `#11`, `60be216c`) enforced `reasoning_budget = 0` (`0` thinking tokens) whenever a request explicitly disables thinking (`chat_template_kwargs.enable_thinking: false` / `reasoning_effort: "none"`). Because non-thinking benchmark prompts (`code-greedy`, `edit-greedy`, `toolcall-greedy`, and `38k` agent turns) no longer emit a `~150–250`-token `[THINK]` preamble before the answer, `v0.7.2`'s own baseline speeds on those prompts are higher than `v0.7.1`'s (`edit-greedy` `166.8 → 228.45 tok/s` as 100% of tokens are now copyable code; `code-greedy` `122.8 → 131.44 tok/s`; `38k` agent warm turn `1.55 s` at `~80` tok → `0.932 s` at `37` pure tool tokens), while thinking-enabled workloads (`think-greedy` `105.71 tok/s`, default-effort `8`-stream greedy `222.37 tok/s`, `8`-stream sampled `203.73 tok/s`) match `v0.7.1` (`105.7`, `221.1`, `202.2 tok/s`) within `< 0.8%`. Every delta in this report is strictly **`v0.7.2` vs `v0.8.0`** under identical flags, prompts, seeds, and token budgets.

---

## 3. Single-Stream Decode & Coding-Agent Copy Results (4 Paired A/B/B/A Trials)

| Workload (4 Paired Trials unless noted) | `v0.7.2` Gen Median `[Min..Max]` | `v0.8.0` Gen Median `[Min..Max]` | Gen Δ | `v0.7.2 → v0.8.0` Wall Median (Wall Δ) | Matched Tokens / Byte Parity |
|---|---:|---:|---:|---:|---|
| **`edit-numbered-greedy`** (`N→` line numbers → plain file) | `153.57` `[148.98..156.18]` | **`241.35`** `[239.52..243.17]` | **`+57.16%`** | `135.70 → 198.95` (**`+46.61%`**) | `500` all 4 (`byte_eq=True`) |
| **`edit-jsontool-greedy`** (`read_file` `N→` → `write_file` JSON) | `150.65` `[149.40..152.53]` | **`226.81`** `[225.44..227.84]` | **`+50.55%`** | `131.24 → 184.81` (**`+40.82%`**) | `[595, 598, 598, 598]` exact |
| **`edit-greedy`** (plain markdown full-file edit) | `228.45` `[225.45..232.19]` | **`240.07`** `[237.18..243.68]` | **`+5.09%`** | `197.91 → 206.55` (**`+4.37%`**) | `500` all 4 (`byte_eq=True`) |
| **`patch-edit-greedy`** (2-sentence root cause + unified diff) | `126.36` `[121.90..128.98]` | **`134.62`** `[130.08..137.47]` | **`+6.54%`** | `111.88 → 117.95` (**`+5.43%`**) | `[294, 376, 366, 369]` (`byte_eq=True`) |
| **`toolcall-greedy`** (`write_file` Python CLI tool) | `145.22` `[143.61..148.74]` | **`156.58`** `[155.03..159.62]` | **`+7.82%`** | `131.75 → 141.82` (**`+7.64%`**) | `[257, 253, 253, 260]` exact |
| **`code-greedy`** (thread-safe TTL LRU + pytest, `700` tok) | `131.44` `[129.10..136.43]` | **`141.30`** `[138.68..145.99]` | **`+7.50%`** | `128.10 → 137.56` (**`+7.38%`**) | `700` all 4 (`byte_eq=True`) |
| **`think-greedy`** (RAID analysis, `reasoning_effort=medium`) | `105.71` `[102.73..107.08]` | **`112.47`** `[109.07..113.83]` | **`+6.39%`** | `103.59 → 110.10` (**`+6.28%`**) | `[741, 731, 708, 700]` (`byte_eq=True`) |
| **`prose-greedy`** (600-word historical essay) | `99.02` `[96.97..103.52]` | **`104.64`** `[102.38..109.43]` | **`+5.68%`** | `97.09 → 102.53` (**`+5.60%`**) | `[679, 660, 602, 658]` (`byte_eq=True`) |
| **`longctx16k-ordinary-greedy`** (15k C++ review, no code copy) | `94.31` `[90.57..128.06]` | **`100.47`** `[95.98..137.20]` | **`+6.53%`** | `43.62 → 44.53` (`+2.09%`, 5.3s prefill) | `[354, 31, 500, 500]` (`byte_eq=True`) |
| **`minp005-coupled-minp`** (`T=0.8, min_p=0.05`, coupled) | `110.86` `[104.81..111.33]` | **`120.30`** `[112.95..120.75]` | **`+8.52%`** | `108.23 → 117.32` (**`+8.40%`**) | `700` all 4 (`byte_eq=True`) |
| **`code-sampled`** (`T=1.0, top_p=0.95, top_k=20`, now screened) | `107.02` `[105.62..108.56]` | **`113.54`** `[112.10..116.96]` | **`+6.09%`** | `104.38 → 110.66` (**`+6.02%`**) | `700` all 4 |
| **`edit-sampled`** (`T=1.0, top_p=0.95, top_k=20`, now screened) | `183.38` `[180.16..186.01]` | **`191.97`** `[190.60..194.46]` | **`+4.68%`** | `162.29 → 169.19` (**`+4.25%`**) | `500` all 4 (`byte_eq=True`) |
| **`toolcall-sampled`** (`T=1.0, top_p=0.95, top_k=20`) | `108.47` `[99.95..111.78]` | **`114.34`** `[102.77..121.60]` | **`+5.41%`** | `88.26 → 92.56` (**`+4.87%`**) | `[36, 349, 46, 282]` vs `[36, 349, 46, 318]` |
| **`prose-sampled`** (`T=1.0, top_p=0.95, top_k=20`) | `77.89` `[75.79..81.58]` | **`81.46`** `[79.10..83.52]` | **`+4.58%`** | `76.48 → 79.86` (**`+4.42%`**) | `592–700` tok |
| **`think-sampled`** (`T=1.0, top_p=0.95, top_k=20`, thinking on) | `82.98` `[81.59..84.46]` | **`85.34`** `[83.90..86.34]` | **`+2.84%`** | `81.66 → 84.01` (**`+2.88%`**) | `704–822` tok |
| **`topp095-code-t10`** (`T=1.0, top_p=0.95`, **no `top_k`**, 2-bit bound) | `90.31` `[79.88..102.02]` | **`95.86`** `[83.06..104.62]` | **`+6.15%`** | `88.28 → 93.70` (**`+6.14%`**) | `700` all 4 (`4/4` full budget) |
| **`topp095-code-t08`** (`T=0.8, top_p=0.95`, **no `top_k`**, 2-bit bound) | `91.53` `[81.03..98.13]` | **`93.87`** `[86.25..103.13]` | **`+2.56%`** | `89.49 → 91.68` (**`+2.45%`**) | `700` all 4 (`4/4` full budget; `+3.49%` chat) |

*Note on `tool_call_id` randomness:* In `edit-jsontool-greedy`, `toolcall-greedy`, and `toolcall-fixed400-greedy` (`125.09 → 133.70 tok/s`, `+6.88%`, `[32, 32, 30, 32]` exact tokens), generated function arguments and token counts match identically while the server generates fresh random alphanumeric `tool_calls[].id` strings per request (`byte_eq=False` on response JSON hash).

### Deterministic 6-Prompt Suite (3 Paired A/B/B/A Trials, 100% Byte-Identical)

| Probe | Tokens (`v0.7.2` & `v0.8.0`) | `v0.7.2` Gen Median `[Min..Max]` | `v0.8.0` Gen Median `[Min..Max]` | Gen Δ |
|---|---:|---:|---:|---:|
| **`hard_mod_math`** (thinking on) | `[874, 879, 865]` | `128.50` `[127.47..130.35]` | **`138.55`** `[137.66..140.49]` | **`+7.82%`** |
| **`math`** (`47 * 70 + 15`) | `[67, 65, 68]` | `151.15` `[144.67..156.89]` | **`162.62`** `[152.28..168.64]` | **`+7.59%`** |
| **`hard_dag_json`** (thinking on) | `[170, 170, 170]` | `129.87` `[126.79..130.92]` | **`139.63`** `[136.44..140.95]` | **`+7.52%`** |
| **`json`** (primes schema) | `[41, 41, 36]` | `172.96` `[167.59..180.51]` | **`185.88`** `[180.17..194.22]` | **`+7.47%`** |
| **`logic`** (bat & ball algebra) | `[256, 256, 250]` | `131.46` `[120.78..133.26]` | **`141.22`** `[129.06..142.95]` | **`+7.42%`** |
| **`code`** (C++20 `std::span` binary search) | `[256, 256, 256]` | `125.34` `[119.15..136.57]` | **`133.29`** `[127.22..146.59]` | **`+6.34%`** |

---

## 4. Multi-Stream HTTP Concurrency & GPU Batch Results (100% Full-Budget Verified)

In `v0.7.2+`, forcing `enable_thinking: false` (`reasoning_budget = 0`) occasionally causes reasoning-trained NemoChonk to finish 1 of 8 complex coding streams early (`< 400` tokens). Table 4A therefore reports counterbalanced 4-phase A/B/B/A multi-stream sweeps under the server's normal default concise thinking tier (`STRIGID_NEMOCHONK_DEFAULT_EFFORT=low`, `4/4` greedy trials and `6/6` sampled seeds hitting **100% of their `800`, `1,600`, and `3,200` token budgets**), alongside the full-budget `enable_thinking: false` `1..4`-stream sweeps from the primary run in Table 4B:

### 4A. Full-Budget Default-Effort Multi-Stream Sweeps (`abba_fullbudget_sweeps_report.json`)

| Concurrency & Sampler | Full-Budget Runs | `v0.7.2` Wall Median `[Min..Max]` (Sustained Decode) | `v0.8.0` Wall Median `[Min..Max]` (Sustained Decode) | Ratio-of-Medians Wall Δ | Paired Per-Trial/Seed Wall Gain Median `[Min..Max]` |
|---|---:|---:|---:|---:|---:|
| **2 Streams Greedy** (`800/800` tok) | **`4/4`** | `150.12` `[145.17..152.18]` (`159.8` dec) | **`158.81`** `[156.29..160.66]` (**`169.4` dec**) | **`+5.79%`** | **`+5.79%`** `[+5.57%..+7.66%]` |
| **4 Streams Greedy** (`1,600/1,600` tok) | **`4/4`** | `186.01` `[185.23..191.44]` (`201.7` dec) | **`194.64`** `[194.02..200.15]` (**`211.3` dec**) | **`+4.64%`** | **`+4.64%`** `[+4.55%..+4.75%]` |
| **8 Streams Greedy** (`3,200/3,200` tok) | **`4/4`** | `222.37` `[221.74..223.64]` (`246.8` dec) | **`229.44`** `[228.46..229.82]` (**`254.7` dec**, `256.3` max) | **`+3.18%`** | **`+2.89%`** `[+2.74%..+3.64%]` |
| **8 Streams Sampled** (`T=1, top_p=0.95, top_k=20`, `3,200/3,200`) | **`6/6` seeds** | `203.73` `[200.44..211.05]` (`224.9` dec) | **`207.10`** `[204.91..210.03]` (**`228.7` dec**, `231.8` max) | **`+1.65%`** | **`+2.24%`** `[-2.91%..+3.12%]` |
| **8 Streams Pure `top_p=0.95`** (`T=0.8, top_k=0`, `3,200/3,200`) | **`6/6` seeds** | `196.75` `[193.65..197.57]` (`216.9` dec) | **`199.68`** `[197.43..201.05]` (**`220.2` dec**, `222.0` max) | **`+1.49%`** | **`+1.95%`** `[-0.07%..+2.72%]` |

### 4B. `enable_thinking: false` Concurrency Sweeps & GPU `strigid-batch-check`

- **Full-budget `enable_thinking: false` HTTP sweeps (`abba_aggregated_report.json`):**
  - `1` stream greedy (`4/4` full `400` tok): `117.76 → 127.67 tok/s` wall (**`+8.42%`**, `126.8 → 136.2 tok/s` decode).
  - `2` streams greedy (`4/4` full `800` tok): `144.99 → 154.76 tok/s` wall (**`+6.74%`**, `154.8 → 166.2 tok/s` decode).
  - `2` streams sampled (`4/4` full `800` tok): `126.48 → 135.33 tok/s` wall (**`+7.00%`**, `134.8 → 144.9 tok/s` decode).
  - `4` streams sampled (`4/4` full `1,600` tok): `156.14 → 161.80 tok/s` wall (**`+3.62%`**, `169.1 → 175.5 tok/s` decode).
  - `llm-ab-bench`-style short greedy concurrency (`4` paired trials): `conc=2` `154.00 → 163.88 tok/s` (**`+6.42%`**); `conc=4` `190.86 → 199.60 tok/s` (**`+4.58%`**, `201.29` max).
  -*(Early-stop runs excluded from headline medians per policy and logged in `abba_aggregated_report.json`: `2/4` `enable_thinking: false` greedy `n=4` trials at `1,250–1,254/1,600` tok, `3/4` greedy `n=8` trials at `2,845–2,859/3,200` tok where the 1 full-budget trial measured `212.06 → 224.40 tok/s` `+5.82%`, `3/4` sampled `n=1` seeds at `77–177/400` tok, and `7/8` `enable_thinking: false` sampled `n=8` seeds at `2,155–2,982/3,200` tok where the 1 full-budget seed `1300` measured `194.59 → 200.68 tok/s` `+3.13%`.)*
- **GPU `strigid-batch-check` (`0` parity diffs vs serial decode across mixed `< 2,048` and `> 2,048` DSA contexts):**
  - **8-session screened `DecodeBatch`:** `215.8` (`v0.7.1`/`v0.7.2`) → **`231.7 tok/s` (`+7.4%`)**; speculative `VerifyBatch`: `202.4` → **`208.2 tok/s` (`+2.9%`)**; coupled `VerifyBatch`: **`172.7 tok/s`**.
  - **16-session screened `DecodeBatch`:** `270.9` (`v0.7.1`/`v0.7.2`) → **`291.1 tok/s` (`+7.5%`)**; coupled `VerifyBatch`: **`281.6 tok/s`**.

---

## 5. Prefill, 38k Agent Loop, Wave32 Kernel Bandwidth, Memory & Quality Gates

### Cold Prefill & 38k-Token Multi-Turn Coding Agent (`abba_aggregated_report.json`)

- **Cold prefill (`8k / 32k / 100k`, identical prompt token counts `[7160, 6949, 6539, 6966]`, `[29691, 27818, 25847, 30102]`, `[101661, 98003, 101330]`):**
  - `8k`: `2,839.9` `[2,823.5..2,846.9]` → **`2,835.4 tok/s`** `[2,775.9..2,845.0]` (`-0.16%`, flat)
  - `32k`: `2,851.2` `[2,824.8..2,872.2]` → **`2,830.6 tok/s`** `[2,816.5..2,837.3]` (`-0.72%`, flat)
  - `100k`: `2,668.4` `[2,665.1..2,689.6]` → **`2,656.9 tok/s`** `[2,656.7..2,657.2]` (`-0.43%`, flat)
- **38k-token multi-turn coding agent (`4` sessions × `8` warm turns = `32` warm turns, `32/32` exact token-matched pairs, median `37` completion tokens):**
  - Warm turn wall time: `0.932 s` → **`0.916 s` (`-1.72%`)** (`0.677 → 0.684 s` incremental-prefill TTFT; fixed-64 warm turn `0.868 → 0.861 s`, `-0.81%`, `[22, 12, 51, 12]` exact matched tokens).
- **Matched Prometheus MTP acceptance (`~103,000` generated tokens across identical A/B/B/A phases):**
  - `v0.7.2`: `56,148 / 76,244` = **`73.64%`** (`slots 4..7`: `7,017 / 9,025` = `77.75%`)
  - `v0.8.0`: `56,673 / 75,889` = **`74.68%` (`+1.04 pp`)** (`slots 4..7`: `7,057 / 8,984` = **`78.55%`**, **`+0.80 pp`**)

### `gfx1151` Wave32 `LoadOnce` Kernel Bandwidth (`strigid-gemv-bench --compare 1 3`)

| Projection | Shape (`N × K`) | `v0.8.0 Q8_0` (`rows=1 / 3`) | `v0.8.0 IQ4_NL` (`rows=1 / 3`) | `v0.8.0` Bandwidth (% of 256 GB/s) & Gain vs `v0.7.1` |
|---|---|---:|---:|---|
| **`gdp_qkvg`** (32× GDP fused Q/K/V/Gate) | `18,432 × 3,072` | `252.4 / 252.0 µs` (`238.7 GB/s`) | **`128.2 / 129.6 µs`** | **`248.4 GB/s` (`97.0%`)** · **`+11.1%`** vs `v0.7.1` `223.6 GB/s` (`1.97×` vs `Q8_0`) |
| **`head`** (`Q8_0` LM head + 3-stage/2-bit `ScreenHead`) | `262,144 × 3,072` | **`3,471.8 / 3,464.5 µs`** | `1,889.9 / 1,910.0 µs` (`239.7`) | **`247.0 GB/s` (`96.5%`)** · screened to **`21.6` cand/row** (`76.9 tok/s` pure AR) |
| **`dense_up`** (4× dense MLP up/gate) | `12,288 × 3,072` | `171.8 / 170.7 µs` (`234.9 GB/s`) | **`91.1 / 93.0 µs`** | **`233.2 GB/s` (`91.1%`)** · **`+8.2%`** vs `v0.7.1` `215.4 GB/s` (`1.89×` vs `Q8_0`) |
| **`mqa_out` / `down_shexp`** | `3,072 × 4,096` | `56.6 / 62.2 µs` (`236.0 GB/s`) | **`31.5 / 35.3 µs`** | **`224.8 GB/s` (`87.8%`)** · **`+8.6%`** vs `v0.7.1` `207.2 GB/s` (`1.80×` vs `Q8_0`) |
| **`up_shexp`** (28× shared expert on 2-queue `side_`) | `4,096 × 3,072` | `59.7 / 60.0 µs` (`224.0 GB/s`) | **`34.2 / 35.6 µs`** | **`207.2 GB/s` (`80.9%`)** · **`+4.6%`** vs `v0.7.1` `198.0 GB/s` (`1.75×` vs `Q8_0`) |
| **`gdp_out`** (striped inside `GdpMegaKernel`) | `3,072 × 1,536` | `22.3 / 23.0 µs` (`224.9 GB/s`) | **`13.1 / 14.7 µs`** | **`203.3 GB/s` (`79.4%`)** · **`+10.2%`** vs `v0.7.1` `184.5 GB/s` (`1.70×` vs `Q8_0`) |
| **`latent_up` / `latent_down`** (`Q8_0` MoE latents) | `3,072 × 768` / `768 × 3,072` | **`12.5 / 13.9 µs`** | `9.6 / 8.9 µs` | **`201.0 / 182.0 GB/s`** (kept `Q8_0` in Aggressive preset) |

### Parity Oracles, Vision, Unified Memory & Longevity Gates

- **11 GPU parity & kernel oracles (`v080_parity_reconfirm.txt`):** `0` differences across `strigid-dense-test` (`PackDense12` 12-bit router packing bit-identical to BF16 across `1..8` rows), GPU `strigid-coupled-test` (`54` device picks, `1,094/2,160` exact + `399/720` 2-bit bounded `FilteredRowsMatch` proven exact vs host sampler), `strigid-activations-test` (`2^32` F32 sweep), `strigid-recurrence-test` (`1..333` rows), `strigid-indexer-test` (`40/40` tie tests), `strigid-stream-kernels-test` (`queues=1` & `queues=2`, `5/5` concurrent after 25-stream churn), `strigid-vision-kernels-test` (`max relative L2 = 3.01e-4 <= 5e-4`), `strigid-rollback-check` (`1..16` copy rows, `0` diffs), `strigid-spec-check` (`AR bounded head: 72.9 tok/s, 5,774.6 exact rows/step, 0 values wrong; verify 4 rows: 12,955.5 exact, 0 wrong`), and `strigid-batch-check` (`--batch 8` & `--batch 16`, `0` diffs).
- **Structured output, ViT & `side_stream` longevity:** `llm-ab-bench --only quality` passed **`30/30`** valid JSON schemas and **`80/80`** multi-turn tool calls (**`0.44 s`** median latency, down from `0.46 s`); 4-resolution uncached noise-image ViT (`v080_vit_val.json`, encoder untouched in `v0.8.0`) measured `0.172 / 0.432 / 1.233 / 2.985 s` (`99..3,109` prompt tokens with stdlib level-1 PNGs; `0.157 / 0.407 / 1.159 / 2.864 s` on `90..3,098`-token Pillow PNGs, `0.10 s` cached turn 2); `event=side_stream concurrent=true at_init=true after_load=true` logged **`0` post-idle concurrency flips** across all 9 clean-boot runs and the `11 s` post-idle gate re-probe; settled clean-boot `MemAvailable` with `--sessions 8` is **`50.09 GiB`** vs `50.12 GiB` on `v0.7.2` (`+24 MiB` `gpu_device_used_mib`).

---

## 6. Build Provenance & Committed Validation Artifacts

### Cryptographic Verification of `v0.8.0-rc1` / `v0.8.0` (`ad1abd5505fe`) Against Tagged `v0.8.0` (`cc531955` / `823fe7dc`)

Because the 11 GPU parity oracles and counterbalanced A/B/B/A sweeps (`~81 min`, `00:59–02:20 UTC`) were run on `localhost/strigid:v0.8.0-rc1` (`ad1abd5505fe`, built `2026-12-31T00:59:12Z`) before committing the code alongside the resulting benchmark logs and infographics (`823fe7dc` at `02:30 UTC`, merged at `cc531955`), image `ad1abd5505fe` and its cached Podman builder layer (`eb992525769b`) were verified directly against `git archive v0.8.0` (`cc531955`) on `ai`:

- **Content-addressed Nix derivation output (`outPath`):** `readlink -f /usr/local/bin/strigid` inside `ad1abd5505fe` resolves to `/nix/store/8zrvjw44mqq9aaw1p2h8c9ib1vyb77kx-gufo-strigid-0.8.0/bin/gufo`, matching `nix --accept-flake-config eval --raw 'path:./engine#strigid.outPath'` evaluated on a clean `git archive` of `v0.8.0` (`cc531955`).
- **Build-context SHA-256 verification:** `0` content differences across all `3,296` `.containerignore`-filtered files in `engine/` (`ONLY_IN_BUILDER: 0`), and exact Nix NAR SHA-256 matches on `tools/` (`sha256-BEfYgPen3mPQyIXQjICwx5eMJ+iKflhvL7k/VJPO3W8=`) and `tests/` (`sha256-ZP4lYTc0H7YrLCSco7r6VlBXpWhRyycm7H7U1Cni9Is=`).

All raw per-request `.jsonl` traces, per-phase JSON summaries, Prometheus `/metrics` start/end snapshots, clean-boot thermal/memory logs, parity outputs, and harness scripts are archived under [`docs/assets/generated/v080_validation/`](assets/generated/v080_validation/).
