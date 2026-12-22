# Strigid 0.2.0 + NemoChonk-Nano-95B-A7B on Strix Halo (`gfx1151`): Baseline Evaluation Results

Date: 2026-12-20  
Hardware: AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, 128 GB LPDDR5X / 120 GiB GTT, Linux 7.0, ROCm 10.1.0 + `rocr-fixed-cwsr-rocm10.patch`)  
Build: `Strigid 0.2.0` (`26db0991b48e`, MIT clean-room fork of `gufo-org/gufo` `v0.44.0`, led by Gemini and assisted by Grok)  
Raw data: [`docs/assets/generated/`](assets/generated/) (`strigid-nemochonk-v02-summary.json`, `strigid-nemochonk-m1-summary.json`, `strigid-nemochonk-m1-agent-v2-summary.json`, `parity_v02_mtp.json`, `parity_mtp.json`, `parity_off.json`, `gemv_bench_v02.txt`)

---

## 1. Executive Summary

- **End-to-end Strix Halo `gfx1151` bring-up verified:** Strigid booted the single-file combined **95.2B-total / 6.7B-active** `NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0-MTP.gguf` (`52 GB`) + 30-layer 14px HIP ViT `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (`3.2 GB`) + OS-page-cached `.sngram` continuation table (`128 MiB`, `4,194,304` buckets) across `4 x 131,072` sessions in **`23.38–25.98 s`**, stopped cleanly in **`0.41–0.77 s`**, enforced constant-time Bearer auth, and left **`54–58 GiB` `MemAvailable` free** in steady state.
- **Strigid `v0.2.0` `gfx1151` & speculative highlights:**
  - **40-CU narrow-row `GemvQ8` Wave32 dispatch (`hip/nemochonk_kernels.hip`):** Eliminated 80%-idle tail waves on `latent_down` (`n=768`, 33x/step -> **`185.4 GB/s`**, `13.5 us`) and `idx_q_b` (`n=512`, 8x/step -> **`174.2 GB/s`**, `9.6 us`), with primary Q8 projections sustaining **`220–236.4 GB/s`** (>92% of Strix Halo's 256 GB/s LPDDR5X peak) at **`0` ULP difference**.
  - **Cold prefill:** **`2,202 tok/s` median (`2,226` peak) at `8k`**, **`2,168 tok/s` median (`2,228` peak) at `32k`**, and **`2,093 tok/s` median (`2,096` peak) at `~100k` tokens** (`2.79x` faster than `llama.cpp` GGUF serving at `749 tok/s`).
  - **Code-edit speculative blitz (`.sngram` + `DraftTail` + 4-token resume):** Jumped from `78.6 / 83.0 tok/s` (`v0.1.0`) to **`89.2 / 92.1 tok/s` median** and **`102.6 / 104.1 tok/s` peak** (`greedy / sampled`).
  - **Coalesced pinned-DMA + CPU-draft 4-stream `VerifyBatch`:** Reached **`105.2 tok/s`** aggregate throughput at `conc=4` (`0.73 s` max TTFT, `0` errors).
  - **Multi-turn coding agent (`25k–38k` context, 16 warm turns):** **`11.11–11.56 s` cold TTFT** and **`0.74–0.79 s` warm-turn TTFT** (`0` errors).
  - **Quality & tool latency:** **`30/30` valid JSON schemas** and **`80/80` correct tool calls** at **`0.71–0.72 s` median per tool call**.
  - **Exact greedy speculative parity:** **`4/4` byte-identical** (`--speculative mtp` vs `--speculative off`, `2.14x` over `39.5 tok/s` AR decode).
  - **Multimodal vision + `MiniMax-H3-Image` co-residency:** **`0.47–0.48 s`** Turn 1 / **`0.44 s`** Turn 2 native 30-layer HIP ViT vision, and **`60.00 s`** cold `1024x1024` `MiniMax-H3-Image` generation keeping **`26.1 GiB` `MemAvailable` free** with a **`0.30 s`** immediate post-image LLM chat turn.

---

## 2. Black-Box Streaming HTTP Benchmark Comparison (`gfx1151`, 128 GB)

All runs measured over streaming OpenAI `/v1/chat/completions` on the identical 128 GB Ryzen AI Max+ 395 host:

| Metric | `llama.cpp` (`Flash-Next` GGUF) | `Halogen 0.21.0` (`Flash-Next v2`, closed) | `Strigid 0.1.0` (`NemoChonk-95B`) | **`Strigid 0.2.0` (`NemoChonk-95B + .sngram`, MIT)** |
|---|---:|---:|---:|---:|
| Model scale (total / active) | ~80B / ~3–6B | ~80B / ~3–6B | 95.2B / ~6.7B | **95.2B / ~6.7B (`A7B`)** |
| Cold prefill ~8k (`tok/s`) | 790 | 2,068 | 1,883 (`2,217` pk) | **2,202** (`2,226` peak, `3.12 s` TTFT) |
| Cold prefill ~32k (`tok/s`) | 774 | 2,209 | 2,126 | **2,168** (`2,228` peak, `12.93 s` TTFT) |
| Cold prefill ~100–105k (`tok/s`) | 749 | 2,061 | 2,055 | **2,093** (`2,096` peak, `47.70 s` TTFT) |
| Agent cold turn ~25k TTFT (`s`) | 33.30 | 11.87 | 11.11 | **11.56** |
| Agent warm turn ~36–38k TTFT (`s`) | 2.49 | 0.95 | 0.74 | **0.79** (`0.68 s` min, `16/16` ok) |
| Decode — Code (`greedy / sampled tok/s`) | 49.5 / 51.7 | 95 / 95 | 61.0 / 62.7 | **57.7 / 58.6** (`84.9` non-think) |
| Decode — Prose (`greedy / sampled tok/s`) | 33.9 / 36.3 | 63 / 63 | 54.3 / 55.5 | **54.6 / 53.5** (`83.3` non-think) |
| Decode — Code edit (`greedy / sampled tok/s`) | 60.8 / 60.8 | 131 / 110 | 78.6 / 83.0 | **89.2 / 92.1** (**`102.6 / 104.1` peak**) |
| Decode — Tool call (`greedy / sampled tok/s`) | 52.4 / 52.8 | 100 / 98 | 71.3 / 70.2 | **69.9 / 63.3** (`72.4` peak) |
| Decode — Thinking (`greedy / sampled tok/s`) | 41.9 / 39.6 | 73 / 71 | 59.8 / 60.9 | **59.9 / 59.2** (`6/6` `stop`) |
| Concurrency — 2 streams (`total tok/s`) | 50.4 | 115 | 93.1 | **92.7** (`52.2 tok/s` per stream) |
| Concurrency — 4 streams (`total tok/s`) | 50.1 (`17.5 s` wait) | 146 | 103.8 | **105.2** (`0.73 s` max TTFT) |
| Quality — JSON schema (`valid / 30`) | 30 / 30 | 30 / 30 | 30 / 30 | **30 / 30** |
| Quality — Tool calls (`correct / 80`) | 80 / 80 | 80 / 80 | 80 / 80 | **80 / 80** |
| Median single tool-call latency (`s`) | 1.68 | 1.03 | 0.71 | **0.72** |
| Greedy parity (`speculative on` vs `off`) | — | 2 / 4 | 4 / 4 | **4 / 4 byte-identical** (`2.14x`) |
| Steady-state `MemAvailable` free (`GiB`) | ~42 | ~31 | 55.1 – 58.1 | **54.0 – 58.1** |
| Native Vision (`image_url`) | Only via preset swap | No | Yes (`0.47 s`) | **Yes — 30-layer HIP ViT (`0.48 s` / `0.44 s` cached)** |
| Co-Resident Image Gen (`/v1/images/*`) | Only via engine swap | No (`404`) | Yes (`26.1 GiB` free) | **Yes — `MiniMax-H3-Image` (`26.1 GiB` free)** |

---

## 3. Greedy Speculative Parity & Speedup (`v0.1.0` / `v0.2.0` Baseline)

| Prompt | `--speculative off` (`tok/s`) | `--speculative mtp` + Lookup (`tok/s`) | Speedup | Output Parity |
|---|---:|---:|---:|---|
| `math` (`47 * 70 + 15 = 3305`) | 39.54 | **85.91** | **2.17x** | **Byte-identical** |
| `code` (`merge_intervals`) | 39.53 | **85.47** | **2.16x** | **Byte-identical** |
| `logic` (`\$0.05` bat & ball) | 39.67 | **84.18** | **2.12x** | **Byte-identical** |
| `json` (`primes < 15`, `sum: 41`) | 39.66 | **85.12** | **2.15x** | **Byte-identical** |

*(Superseded by `Strigid 0.3.0` and `0.3.1`, reaching **`83.04–89.81 tok/s`** (`2.09x–2.26x`); see [2026-12-21 Strigid 0.3.0 & 0.3.1 evaluation results](2026-12-21-strigid-v03-gfx1151-benchmark-results.md).)*
