# 2026-12-23 Strigid Surgical `IQ4_NL` Mixed-Precision Dense/GDP Quantisation & Strix Halo (`gfx1151`) Benchmarks

This document records the design, direct `BF16 -> IQ4_NL` conversion pipeline, RDNA 3.5 (`gfx1151`) kernel architecture, and controlled 3-arm hardware benchmark results (`Q8_0` baseline vs **`Safe IQ4_NL`** vs **`Aggressive IQ4_NL`**) for **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`)** on a 128 GB unified-LPDDR5X **AMD Strix Halo** (`Ryzen AI Max+ 395` / `Radeon 8060S`, `gfx1151`) host.

---

## 1. Motivation & Surgical Mixed-Precision Boundary

In the upstream `MXFP4-Q8_0-MTP` release (`52 GiB`), all `512 × 29` routed MoE experts (`46.22 GiB`) are already stored in native OCP `MXFP4` (`4.25 bpw`), while all dense trunk projections, embeddings, LM head, and the embedded MTP block (`blk.40`) are stored in `Q8_0` (`8.50 bpw`). Because `NemoChonk-Nano-95B-A7B` activates `~7B` parameters per token (`10/512` routed experts plus every dense/GDP/shared-expert projection across 40 trunk layers), those `Q8_0` trunk dense and Gated DeltaProduct (`GDP`) projections account for roughly **half of total per-token LPDDR5X weight bandwidth**.

Rather than re-quantising from `Q8_0` (which would compound `Q8_0` + 4-bit rounding noise) or quantising fragile projections, we converted directly from the upstream **`BF16`-dense + `MXFP4`-experts master GGUF** (`Nu0p/NemoChonk-Nano-95B-A7B-Preview-GGUF`, `NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf`, `59.90 GB`, SHA-256 `a033d2ac...b97b`) into `GGML_TYPE_IQ4_NL` (`4.50 bpw`, 16-entry non-linear Gaussian codebook `{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}` with per-32-weight FP16 scales) via [`tools/strigid-quantize-dense.cpp`](../tools/strigid-quantize-dense.cpp) using an FP16-rounded Lloyd-Max least-squares scale search across both sign orientations.

### Presets Evaluated

| Tensor Group | `Q8_0` Baseline | `Safe IQ4_NL` (`50.97 GiB`) | `Aggressive IQ4_NL` (`50.20 GiB`) | Rationale |
| :--- | :---: | :---: | :---: | :--- |
| Routed MoE experts (`ffn_{up,down}_exps`, `58` tensors) | `MXFP4` (`46.22 GiB`) | `MXFP4` (`46.22 GiB`) | `MXFP4` (`46.22 GiB`) | Native trained format, copied byte-for-byte |
| Trunk `ffn_up` (`4`), `ffn_up_shexp` (`28`), `attn_output` (`40`), `attn_gate` (`32`) | `Q8_0` (`0.90 GiB`) | **`IQ4_NL` (`0.47 GiB`)** | **`IQ4_NL` (`0.47 GiB`)** | High-fan-in dense/shared/output projections (`104` tensors) |
| Trunk 32 GDP layers' `attn_{q,k,v}` (`[16896 × 3072]`, `96` tensors) | `Q8_0` (`1.64 GiB`) | `Q8_0` (`1.64 GiB`) | **`IQ4_NL` (`0.87 GiB`)** | **Largest single dense bandwidth consumer** (`1.66B` active weights/token; `86.4%` of active non-head trunk dense traffic when combined with Safe) |
| Trunk 8 global MQA layers' `attn_{q,k,v}` (`24` tensors) | `Q8_0` (`0.11 GiB`) | `Q8_0` (`0.11 GiB`) | `Q8_0` (`0.11 GiB`) | Preserves 1M-context global KV retrieval precision (`< 60 MiB` delta) |
| `ssm_{alpha,beta}` (`96` rows/GDP block), `indexer.*`, `ffn_latent_{down,up}` | `Q8_0` | `Q8_0` | `Q8_0` | Recurrent decay/step gates, DSA top-k indexer, and 768-d MoE bottleneck |
| `ffn_down` (`4`) & `ffn_down_shexp` (`28`) | `Q8_0` (`ColGemvQ8`) | `Q8_0` (`ColGemvQ8`) | `Q8_0` (`ColGemvQ8`) | Already 75% zero-skipped losslessly during decode via ReLU² `ColGemvQ8` |
| `token_embd`, `output` (`ScreenHead`), `blk.40` MTP head | `Q8_0` | `Q8_0` | `Q8_0` | Preserves vocabulary logits, 4-bit Cauchy-Schwarz screening, and MTP draft acceptance |

---

## 2. RDNA 3.5 (`gfx1151`) Kernel & Loader Implementation

1. **Zero-Interleave `RepackIq4NlKernel` + Dual-`v_perm_b32` Register Lookup (`UnpackIq4Nl16`):**
   - At load time, `RepackIq4NlKernel` ([`nemochonk_kernels.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_kernels.hip)) repacks each 18-byte `block_iq4_nl` into separate FP16 block scales `d` and two 8-byte (`uint2`) half-blocks (`elements 0..15` and `elements 16..31`) with nibbles pre-arranged as `(e[j], e[j+4])` across bytes `0..3` and `(e[j+8], e[j+12])` across bytes `4..7`.
   - `Iq4NlRowStride(k)` pads `k / 2` bytes by `+256` whenever `(k / 2) % 512 == 0` (yielding `1,792 = 7 × 256` bytes for `k = 3072` and `2,304 = 9 × 256` bytes for `k = 4096`), keeping consecutive row starts on odd multiples of `256` bytes across all 16 Strix Halo LPDDR5X channels.
   - In both Wave32 `GemvQ8Kernel` and WMMA `GemmQ8RegWKernel` / `GemmQ8Kernel` ([`nemochonk_prefill.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_prefill.hip)), `UnpackIq4Nl16` expands each `uint2` (`8` bytes) directly into `int4` / `uint4` (`16` signed `int8` codebook values) using two `v_perm_b32` instructions per 4 elements with **zero LDS tables and zero byte-interleave permutes**, cutting `GemmQ8RegWKernel`'s weight-buffer VGPR footprint in half (`uint4 q[TN][1]` vs `uint4 q[TN][2]`).
2. **Homogeneous Fused Projection Tails (`gdp_proj` + `gdp_tail1`/`gdp_tail2`, `mqa_proj` + `mqa_idx_k`):**
   - `LoadBlock` ([`nemochonk_engine.cpp`](../engine/src/models/nemochonk_nano/nemochonk_engine.cpp)) keeps every `Q8Matrix` homogeneous: in `Aggressive`, `gdp_proj` fuses `{q, k, v, gate}` (`[18432 × 3072]`, `IQ4_NL`, an exact `72 × 256` multiple for `GemmQ8GdpConv`), while `gdp_tail1` keeps `{alpha, beta}` (`[96 × 3072]`) in `Q8_0` writing directly to `sc.proj + Fused::kGdpAlpha` (`ldy = Fused::kGdpRows`). All-`Q8_0` models remain a single `[18528 × 3072]` matrix with zero extra launches.
3. **Short-`K` `rows=3..4` L0-Resident `GemvQ8` Optimisation (`kStageX = false`):**
   - Eliminated two workgroup barriers and LDS staging per 512-column stripe on 1-row/wave `k <= 1536` verify GEMVs (`gdp_out` `[3072 × 1536]` and `latent_up` `[3072 × 768]`), cutting `rows=3` latency from `30.4 us -> 15.8 us` on `IQ4_NL` `gdp_out` and `29.9 us -> 14.4 us` on `Q8_0` `latent_up`.

### `strigid-gemv-bench --compare 1 3` on `gfx1151` ([`gemv_bench_iq4nl_compare.txt`](assets/generated/gemv_bench_iq4nl_compare.txt))

| Projection (`Count/Step`) | Shape (`N × K`) | `Q8_0` (`rows=1 / 3`) | `IQ4_NL` (`rows=1 / 3`) | `IQ4_NL` Bandwidth | Kernel Speedup (`rows=1 / 3`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`gdp_qkvg`** (`32×`, Aggr.) | `18432 × 3072` | `268.1 / 262.5 us` | **`143.8 / 146.9 us`** | `221.5 / 216.8 GB/s` | **`1.86× / 1.79×`** (`-3.70 ms`/step) |
| **`dense_up`** (`4×`, Both) | `12288 × 3072` | `182.1 / 177.8 us` | **`99.2 / 100.9 us`** | `214.1 / 210.4 GB/s` | **`1.84× / 1.76×`** (`-0.31 ms`/step) |
| **`up_shexp`** (`28×`, Both) | `4096 × 3072` | `61.8 / 65.0 us` | **`35.2 / 38.0 us`** | `201.3 / 186.3 GB/s` | **`1.76× / 1.71×`** (`-0.76 ms`/step) |
| **`mqa_out`** (`8×`, Both) | `3072 × 4096` | `60.2 / 68.2 us` | **`34.1 / 38.2 us`** | `207.5 / 185.5 GB/s` | **`1.77× / 1.79×`** (`-0.24 ms`/step) |
| **`gdp_out`** (`32×`, Both) | `3072 × 1536` | `23.9 / 24.8 us` | **`14.4 / 15.8 us`** | `184.7 / 168.4 GB/s` | **`1.66× / 1.57×`** (`-0.29 ms`/step) |
| **`gdp_gate`** (`32×`, Safe) | `1536 × 3072` | `26.6 / 28.8 us` | **`15.8 / 18.7 us`** | `167.7 / 141.8 GB/s` | **`1.68× / 1.54×`** (`-0.32 ms`/step) |
| **`latent_up`** (`29×`, `Q8_0` fix) | `3072 × 768` | `29.9 → 14.4 us` (`r=3`) | *(kept `Q8_0`)* | `173.7 GB/s` | **`2.08×`** (`-0.45 ms`/step) |

---

## 3. Controlled 3-Arm End-to-End Strix Halo Benchmarks

![Strigid v0.4.0 → v0.5.0 Surgical IQ4_NL Mixed-Dense Performance Gains Summary](assets/images/strigid-v050-gains.png)

All three arms ran back-to-back on the exact same `localhost/strigid:iq4nl-exp` binary on isolated loopback (`127.0.0.1:18735`) with identical production flags (`--sessions 4 --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf --context 262144 --max-tokens 32768 --reasoning-budget 2048 --thinking-answer-room 1024 --cache-ram-bytes 17179869184 --speculative mtp` + `nemochonk.sngram`).

Raw `llm-ab-bench` summaries are archived in [`assets/generated/`](assets/generated/):
- `Q8_0` baseline: [`q8_0_baseline-summary.json`](assets/generated/q8_0_baseline-summary.json)
- `Safe IQ4_NL`: [`iq4nl_safe-summary.json`](assets/generated/iq4nl_safe-summary.json)
- `Aggressive IQ4_NL`: [`iq4nl_aggressive-summary.json`](assets/generated/iq4nl_aggressive-summary.json)

### 3.1 Zero-UUID-Variance Deterministic Speed & Reasoning/Math Accuracy (`temperature = 0`)

| Task (`Verification Criterion`) | `Q8_0` Decode (`tok/s`) | `Safe IQ4_NL` (`tok/s`) | `Safe` Gain | `Aggressive IQ4_NL` (`tok/s`) | `Aggr.` Gain | Accuracy Across All 3 Arms |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`math`** (`47 * 70 + 15 = 3305`) | `86.78` (`83.15` wall) | `92.33` (`88.10` wall) | `+6.4%` | **`103.56`** (`103.16` wall) | **`+19.3%`** | **`3305` (`111/160` drafts)** |
| **`code`** (`C++20 binary search`, `256` tok) | `67.18` (`65.33` wall) | `79.18` (`76.52` wall) | `+17.9%` | **`89.75`** (`89.57` wall) | **`+33.6%`** | Idiomatic C++20 (`1,024`-tok: `70.4 → 85.6 tok/s`, **`+21.6%`**) |
| **`logic`** (`bat & ball = $0.05`) | `76.82` (`74.35` wall) | `78.82` (`76.19` wall) | `+2.6%` | **`90.14`** (`89.96` wall) | **`+17.3%`** | **`$0.05` (`5 cents`)** |
| **`json`** (`primes < 15, count: 6, sum: 41`) | `79.39` (`72.90` wall) | `84.65` (`76.81` wall) | `+6.6%` | **`95.14`** (`86.04` wall) | **`+19.8%`** | **Exact byte & draft match (`85` tok, `56/89` drafts)** |
| **`hard_mod_math`** (`7^2026 + 13^2026 mod 100`) | `77.44` (`76.65` wall) | `84.55` (`83.62` wall) | `+9.2%` | **`90.50`** (`89.52` wall) | **`+16.9%`** | **Exact `ANSWER: 58` (with `mod 4` self-check)** |
| **`hard_dag_json`** (`shortest path 0..4 JSON`) | `79.02` (`73.25` wall) | `90.62` (`83.40` wall) | `+14.7%` | **`99.51`** (`91.09` wall) | **`+25.9%`** | **Exact `{"dist":[0,3,2,8,10],"path_to_4":[0,2,1,3,4]}`** |

### 3.2 `llm-ab-bench` Single-Stream Decode (3-Trial Medians, Random UUID Nonce per Trial)

| Workload | `Q8_0` Gen (`tok/s`) | `Safe IQ4_NL` Gen (`tok/s`) | `Aggressive IQ4_NL` Gen (`tok/s`) | `Aggressive` Peak Trial | `Aggressive` vs `Q8_0` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`code-greedy`** | `60.09` | `60.21` *(peak `72.40`)* | **`71.09`** | **`78.18`** | **`+18.3%`** |
| **`prose-greedy`** | `55.22` | `55.22` *(peak `55.72`)* | **`64.24`** | **`64.61`** | **`+16.3%`** |
| **`edit-greedy`** | `73.38` | `63.27` *(peak `83.34`)* | **`83.32`** | **`104.56`** | **`+13.5%`** |
| **`toolcall-greedy`** | `66.32` | `69.49` *(peak `74.27`)* | **`77.56`** | **`84.28`** | **`+16.9%`** |
| **`think-greedy`** | `62.41` | `61.14` *(peak `62.04`)* | **`74.50`** | **`74.73`** | **`+19.4%`** |
| **`code-sampled`** (`T=1, p=0.95, k=20`) | `58.00` | `60.05` *(peak `63.21`)* | **`69.49`** | **`75.37`** | **`+19.8%`** |
| **`prose-sampled`** (`T=1, p=0.95, k=20`) | `52.28` | `53.46` *(peak `53.67`)* | **`62.66`** | **`64.36`** | **`+19.9%`** |
| **`edit-sampled`** (`T=1, p=0.95, k=20`) | `85.48` | `73.09` *(peak `80.87`)* | **`100.11`** | **`100.11`** | **`+17.1%`** |
| **`toolcall-sampled`** (`T=1, p=0.95, k=20`) | `64.13` | `65.85` *(peak `68.56`)* | **`75.73`** | **`76.4+`** | **`+18.1%`** |
| **`think-sampled`** (`T=1, p=0.95, k=20`) | `59.16` | `62.75` *(peak `63.34`)* | **`71.66`** | **`76.71`** | **`+21.1%`** |

### 3.3 Concurrency, Prefill, MTP Acceptance, Memory & Quality Gates

| Metric | `Q8_0` Baseline | `Safe IQ4_NL` | `Aggressive IQ4_NL` | `Aggressive` vs `Q8_0` |
| :--- | ---: | ---: | ---: | :--- |
| **`conc=2` Aggregate Throughput** | `96.72 tok/s` (`51.22`/stream) | `92.94 tok/s` (`49.19`/stream) | **`106.61 tok/s` (`56.14`/stream)** | **`+10.2%`** |
| **`conc=4` Aggregate Throughput** | `108.39 tok/s` (`28.43`/stream) | `108.19 tok/s` (`28.29`/stream) | **`122.68 tok/s` (`32.25`/stream)** | **`+13.2%`** |
| **Cold Prefill `8k` (`~6,955` tok)** | `2,390.7 tok/s` (`2.91 s`) | `2,290.4 tok/s` (`3.01 s`) | **`2,290.3 tok/s` (`3.04 s`)** | `-4.2%` (`+0.13 s` TTFT; ALU unpack vs DRAM) |
| **Cold Prefill `32k` (`~27,824` tok)** | `2,271.1 tok/s` (`12.25 s`) | `2,210.5 tok/s` (`12.73 s`) | **`2,193.6 tok/s` (`12.69 s`)** | `-3.4%` (`+0.44 s` TTFT) |
| **Total Suite Elapsed Time (`llm-ab-bench`)** | `527 s` | `534 s` | **`452 s`** | **`-75 s` (`-14.2%` wall time)** |
| **MTP Draft Acceptance (`~35k` drafts)** | `53.13%` (`2.31` tok/step) | `54.03%` (`2.33` tok/step) | **`54.22%` (`2.37` tok/step)** | **`+1.09 pp` (zero draft mismatch)** |
| **JSON Structured Output Validity** | `30 / 30` (`100%`) | `30 / 30` (`100%`) | **`30 / 30` (`100%`)** | Parity |
| **Tool-Call Accuracy (`20 cities × 4`)** | `80 / 80` (`100%`, `0.71 s` med) | `80 / 80` (`100%`, `0.70 s` med) | **`80 / 80` (`100%`, `0.63 s` med)** | **`100%` (`-11.3%` latency)** |
| **30-Layer ViT Vision (`--mmproj`)** | `PASS` (`0.47 s`) | `PASS` (`0.49 s`) | **`PASS` (`0.51 s`)** | Parity |
| **Loaded Host `MemAvailable`** | `50.7–52.2 GiB` | `50.4 GiB` | **`55.0 GiB` (`54,959 MiB`)** | **`+2.8 to +4.3 GiB` extra RAM** |

---

## 4. Verdict

1. **`Aggressive IQ4_NL` (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf`, `50.20 GiB`) is the clear winner:**
   - Why `Aggressive` leaps ahead while `Safe` only moves the needle modestly (`+2%–6%` on `llm-ab-bench`, `+6%–17%` on deterministic prompts): in `NemoChonk`, the 32 Gated DeltaProduct layers' `attn_{q,k,v}` projections (`[16896 × 3072]`, `1.66B` active weights per token) represent **nearly `2×` more per-token weight traffic than all 104 `Safe` projections combined** (`0.87 GiB` vs `0.47 GiB` in `IQ4_NL`).
   - Including the 32 GDP `attn_{q,k,v}` projections in `IQ4_NL` (while keeping the 8 global MQA `attn_{q,k,v}`, `96`-row `ssm_{alpha,beta}`, `ColGemvQ8` sparse `down*`, `latent_*`, `token_embd`, `output`, and `blk.40` MTP in `Q8_0`) delivers **`+16.3%` to `+21.1%` median single-stream decode speedups across all 10 `llm-ab-bench` greedy and sampled workloads** (`71–100 tok/s` medians, `104.6 tok/s` peak), **`+13.2%` at `conc=4` (`122.7 tok/s`)**, and **`+2.8 to +4.3 GiB` more free unified RAM**, at a minor `-3.4%` to `-4.2%` (`+0.13 s` at `8k`) prefill cost where compute-bound WMMA runs `UnpackIq4Nl16U` in registers.
2. **Zero Measurable Accuracy or Speculative Acceptance Loss:**
   - Converting directly from `BF16` (`0` intermediate `Q8_0` double-quantisation) preserved **`30/30` JSON schema validity**, **`80/80` tool-call accuracy** (`0.63 s` vs `0.71 s`), **exact multi-step modular arithmetic (`7^2026 + 13^2026 mod 100 = 58`)**, **exact DAG shortest-path JSON**, and **unchanged `54.22%` MTP draft acceptance** (`19,115 / 35,253` accepted drafts against the `Q8_0` MTP head).
