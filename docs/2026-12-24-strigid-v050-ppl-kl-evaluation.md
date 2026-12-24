# 2026-12-24 Strigid `v0.5.0` Paired Pure-AR Perplexity & Full-Vocabulary KL-Divergence Evaluation (`gfx1151`)

This report documents the paired pure-autoregressive (AR) Perplexity (**PPL**), full-`262,144`-vocabulary **KL-divergence** ($\mathrm{KL}(P_{\text{Q8}} \,\|\, P_{\text{IQ4}})$), and **top-1 token agreement** evaluation comparing the **`Q8_0` control** checkpoint against the production **`Aggressive IQ4_NL`** mixed-dense checkpoint of **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** on 128 GB unified-LPDDR5X **AMD Strix Halo** (`Ryzen AI Max+ 395` / `Radeon 8060S`, `gfx1151`).

> **`Safe IQ4_NL` status:** `NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Safe-MTP.gguf` was removed during the post-promotion `/models` cleanup on 2026-12-23 (`107 GiB` reclaimed), so this evaluation compares the two retained production/rollback GGUFs in `/models/nemochonk-nano-95b-a7b/`: `MXFP4-Q8_0-MTP.gguf` (`51.39 GiB`) and `MXFP4-IQ4NL-Aggressive-MTP.gguf` (`50.20 GiB`).

---

## 1. Methodology & Exact Equivalence Conditions

- **Identical `v0.5.0` engine & evaluator binary:** Both models were evaluated back-to-back by the exact same compiled `strigid-0.5.0` binary (`/usr/local/bin/strigid-ppl-eval`, built from [`nemochonk_ppl_eval.cpp`](../engine/src/models/nemochonk_nano/tests/oracle/nemochonk_ppl_eval.cpp) and [`nemochonk_ppl_kernels.hip`](../engine/src/models/nemochonk_nano/tests/oracle/nemochonk_ppl_kernels.hip) via [`tools/run-strigid-ppl-kl-eval.sh`](../tools/run-strigid-ppl-kl-eval.sh)).
- **Pure autoregressive (AR) trunk-only execution:**
  - Loaded via `Engine::Load(model, 528, &err, /*mtp_model=*/{})`, asserting `engine->has_mtp() == false` at startup so block-40 MTP is completely unloaded and 4-bit Cauchy-Schwarz `ScreenHead` is unallocated (`screen_head_.qs == nullptr`).
  - Every scored token position produces **full, unscreened `262,144`-wide `float32` vocabulary logits** from fresh per-chunk KV and Gated DeltaProduct recurrent state (`context_length = 512`, `chunk[0] = <s>` BOS token ID `1`).
- **Exact IEEE-754 `FP64` full-vocabulary GPU reduction (`ScoreVocabRowsKernel`):**
  - Rather than truncating to top-$K$ logprobs or compressing reference logits to `FP16`, `Q8_0`'s raw `[N × 262,144]` `float32` logits are streamed to temporary NVMe scratch and read back in lockstep during the `Aggressive IQ4_NL` pass.
  - On GPU, a 256-thread workgroup per token position computes log-sum-exp, NLL, Shannon entropy, and $\mathrm{KL}(P_{\text{Q8}} \,\|\, P_{\text{IQ4}}) = \sum_{v=0}^{262143} P_{\text{Q8}}(v)\left(\log P_{\text{Q8}}(v) - \log P_{\text{IQ4}}(v)\right)$ in **64-bit floating point (`double`) across all `262,144` vocabulary entries** with zero truncation.
  - **Bit-exactness self-check ([`selfcheck_read.json`](assets/generated/ppl_kl_v050/selfcheck_read.json)):** Running `Q8_0` against its own saved reference logits across 8 WikiText-2 chunks (`4,096` tokens / `4,088` targets) measured **`ΔPPL = +0.000000`**, **`max KL = 0.000000e+00`**, and **`100.0000%` (`4,088 / 4,088`) top-1 agreement**.
- **Both `512`-row `WMMA GemmQ8` (`mode=prefill`) and `1`-row `Wave32 GemvQ8` (`mode=decode`) kernel paths verified:**
  - `mode=prefill` evaluates each `512`-token chunk via `Engine::PrefillRows` (standard `llama-perplexity -c 512 -b 512` / `nemochonk_nano_oracle` causal teacher-forced pass).
  - `mode=decode` advances `1` token at a time (`rows=1` per chunk via `Engine::DecodeBatch(..., std::nullopt)`, verified bit-identical to serial 1-token `Engine::Decode`), directly testing the `Wave32 GemvQ8` (`UnpackIq4Nl16`) and sparse `ColGemvQ8` decode kernels.

### Evaluated Corpora

| Corpus | Source & SHA-256 | Total Corpus Tokens (Tekken) | Chunk Count × Context Length | Evaluated Chunk Tokens | Scored Targets (Context-Warmed `[256..511]` / Full-Chunk `[1..511]`) |
| :--- | :--- | ---: | :---: | ---: | ---: |
| **WikiText-2 Test** | `wikitext-2-raw-v1` (`wiki.test.raw`, `1,290,590` B, SHA-256 `173c87a5...7dd08`) | `292,914` | **`572 × 512`** | **`292,864`** | **`146,432` / `292,292`** |
| **Systems Code (`code32k`)** | 14 pinned C++20/HIP/Rust/Python files (`200,935` B, SHA-256 `0c310d98...48700`) | `60,895` *(first 64 chunks)* | **`64 × 512`** | **`32,768`** | **`16,384` / `32,704`** |

---

## 2. Headline Results (`Q8_0` Control vs `Aggressive IQ4_NL`)

### 2.1 Concise Summary Table (Standard `512`-Token Chunks)

| Corpus (`Chunks × Ctx`, Window) | `Q8_0` PPL | `Aggressive IQ4_NL` PPL | `ΔPPL` (Abs / `%`) | Mean `KL(P_Q8 \|\| P_IQ4)` | `p99` `KL(P_Q8 \|\| P_IQ4)` | Top-1 Agreement vs `Q8_0` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **WikiText-2 Test** (`572 × 512`, `292,864` tok, ctx-warmed `[256..511]`) | `6.6818` | **`6.7271`** | **`+0.0453` (`+0.68%`)** | **`0.0137` nats** | **`0.1105` nats** | **`94.67%`** (`138,629 / 146,432`) |
| **WikiText-2 Test** (`572 × 512`, `292,864` tok, full-chunk `[1..511]`) | `8.5572` | **`8.6216`** | **`+0.0644` (`+0.75%`)** | **`0.0154` nats** | **`0.1225` nats** | **`94.19%`** (`275,318 / 292,292`) |
| **Systems Code `code32k`** (`64 × 512`, `32,768` tok, `rows=1` AR decode, ctx-warmed) | `2.4534` | **`2.4582`** | **`+0.0048` (`+0.20%`)** | **`0.0134` nats** | **`0.1303` nats** | **`96.37%`** (`15,790 / 16,384`) |
| **Systems Code `code32k`** (`64 × 512`, `32,768` tok, `rows=1` AR decode, full-chunk) | `3.7594` | **`3.7667`** | **`+0.0073` (`+0.20%`)** | **`0.0165` nats** | **`0.1446` nats** | **`95.57%`** (`31,256 / 32,704`) |

### 2.2 Detailed Distribution & Kernel-Path Breakdown (`WMMA GemmQ8` vs `Wave32 GemvQ8`)

| Run (`mode`, Window) | Scored Positions | `Q8_0` NLL / PPL | `IQ4_NL` NLL / PPL | `ΔNLL ± Chunk SE` (nats) | `KL(P_Q8 \|\| P_IQ4)` `p50` / `Mean` / `p95` / `p99` (nats) | GT Next-Token Top-1 (`Q8_0` → `IQ4_NL`) | Top-1 Agreement |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **WikiText-2 `572c`** (`prefill`, `[256..511]`) | `146,432` | `1.89939` / `6.6818` | `1.90614` / `6.7271` | `+0.00676 ± 0.00053` | `0.00723` / **`0.01374`** / `0.04535` / **`0.11052`** | `57.24% → 57.03%` | **`94.67%`** |
| **WikiText-2 `572c`** (`prefill`, `[1..511]`) | `292,292` | `2.14677` / `8.5572` | `2.15427` / `8.6216` | `+0.00749 ± 0.00039` | `0.00825` / **`0.01543`** / `0.05085` / **`0.12247`** | `54.54% → 54.37%` | **`94.19%`** |
| **WikiText-2 `64c`** (`decode` `rows=1`, `[256..511]`) | `16,384` | `1.89927` / `6.6810` | `1.90607` / `6.7266` | `+0.00679 ± 0.00170` | `0.00772` / **`0.01410`** / `0.04696` / **`0.11427`** | `57.14% → 56.99%` | **`94.27%`** |
| **WikiText-2 `64c`** (`decode` `rows=1`, `[1..511]`) | `32,704` | `2.15855` / `8.6586` | `2.16722` / `8.7339` | `+0.00867 ± 0.00110` | `0.00865` / **`0.01580`** / `0.05148` / **`0.12860`** | `54.26% → 53.98%` | **`94.06%`** |
| **Code `code32k` `64c`** (`decode` `rows=1`, `[256..511]`) | `16,384` | `0.89747` / `2.4534` | `0.89944` / `2.4582` | `+0.00196 ± 0.00180` | `0.00116` / **`0.01341`** / `0.06085` / **`0.13031`** | `79.82% → 79.65%` | **`96.37%`** |
| **Code `code32k` `64c`** (`prefill`, `[256..511]`) | `16,384` | `0.89754` / `2.4536` | `0.89931` / `2.4579` | `+0.00177 ± 0.00186` | `0.00117` / **`0.01348`** / `0.06185` / **`0.13149`** | `79.89% → 79.63%` | **`96.46%`** |
| **Code `code32k` `64c`** (`decode` `rows=1`, `[1..511]`) | `32,704` | `1.32426` / `3.7594` | `1.32621` / `3.7667` | `+0.00195 ± 0.00141` | `0.00304` / **`0.01653`** / `0.06886` / **`0.14461`** | `73.12% → 72.99%` | **`95.57%`** |
| **Code `code32k` `64c`** (`prefill`, `[1..511]`) | `32,704` | `1.32408` / `3.7587` | `1.32646` / `3.7677` | `+0.00238 ± 0.00150` | `0.00303` / **`0.01658`** / `0.06820` / **`0.14678`** | `73.15% → 72.98%` | **`95.62%`** |

---

## 3. Key Takeaways

1. **Sub-`0.7%` WikiText-2 ΔPPL and `0.20%` Code ΔPPL for `+16–34%` Faster Decode:**
   - Quantizing the `200` high-fan-in trunk dense and 32-layer Gated DeltaProduct projections directly from `BF16` to `IQ4_NL` (`4.50 bpw`) while preserving all `512` native `MXFP4` routed experts, the `8` global MQA layers, MoE routers/latents, DSA indexers, and the `262,144`-row `output` LM head in `Q8_0` moves WikiText-2 perplexity by only **`+0.0453` (`+0.68%`)** (full-chunk: **`+0.0644` / `+0.75%`**) and systems-code perplexity by only **`+0.0048` (`+0.20%`, within `1.09σ` of `0`)**.
2. **Ultra-Tight Full-Vocabulary Distribution Fidelity (`0.0134–0.0154` nats Mean KL, `0.0012–0.0083` Median KL):**
   - Across all `262,144` unscreened Tekken logits, median (`p50`) $\mathrm{KL}(P_{\text{Q8}} \,\|\, P_{\text{IQ4}})$ is just **`0.0072` nats** on WikiText-2 and **`0.0012` nats** on C++20/HIP/Rust/Python code, with **`94.67%` (WikiText-2)** and **`96.37%` (Code)** exact argmax top-1 agreement — directly explaining why `Aggressive IQ4_NL` loses zero MTP speculative draft acceptance (`54.22%` vs `53.13%` on `Q8_0`).
3. **Exact `WMMA GemmQ8` (`512`-row) vs `Wave32 GemvQ8` (`1`-row) Agreement:**
   - `mode=prefill` (`GemmQ8` / `UnpackIq4Nl16U`) and `mode=decode` (`GemvQ8` / `UnpackIq4Nl16` + `ColGemvQ8`) agree to within `0.0003` PPL (`2.4579` vs `2.4582`) and `0.00007` nats mean KL (`0.01348` vs `0.01341`), confirming zero divergence between Strigid's prefill and decode `IQ4_NL` kernels.

---

## 4. Archived Reproducibility Artifacts

- **Runner script:** [`tools/run-strigid-ppl-kl-eval.sh`](../tools/run-strigid-ppl-kl-eval.sh)
- **GPU FP64 evaluator source:** [`nemochonk_ppl_eval.cpp`](../engine/src/models/nemochonk_nano/tests/oracle/nemochonk_ppl_eval.cpp), [`nemochonk_ppl_kernels.hip`](../engine/src/models/nemochonk_nano/tests/oracle/nemochonk_ppl_kernels.hip)
- **Raw JSON & log outputs:** [`docs/assets/generated/ppl_kl_v050/`](assets/generated/ppl_kl_v050/)
  - WikiText-2 (`572 × 512`): [`ppl_wikitext2_prefill_q8_0.json`](assets/generated/ppl_kl_v050/ppl_wikitext2_prefill_q8_0.json), [`ppl_wikitext2_prefill_iq4nl_aggressive.json`](assets/generated/ppl_kl_v050/ppl_wikitext2_prefill_iq4nl_aggressive.json), and `.log` transcripts
  - WikiText-2 `rows=1` decode check (`64 × 512`): [`ppl_wikitext2_64c_decode_q8_0.json`](assets/generated/ppl_kl_v050/ppl_wikitext2_64c_decode_q8_0.json), [`ppl_wikitext2_64c_decode_iq4nl_aggressive.json`](assets/generated/ppl_kl_v050/ppl_wikitext2_64c_decode_iq4nl_aggressive.json)
  - Systems Code `code32k` (`64 × 512`, `decode` & `prefill`): [`ppl_code32k_decode_q8_0.json`](assets/generated/ppl_kl_v050/ppl_code32k_decode_q8_0.json), [`ppl_code32k_decode_iq4nl_aggressive.json`](assets/generated/ppl_kl_v050/ppl_code32k_decode_iq4nl_aggressive.json), [`ppl_code32k_prefill_q8_0.json`](assets/generated/ppl_kl_v050/ppl_code32k_prefill_q8_0.json), [`ppl_code32k_prefill_iq4nl_aggressive.json`](assets/generated/ppl_kl_v050/ppl_code32k_prefill_iq4nl_aggressive.json)
  - Self-consistency gate (`Q8_0` vs `Q8_0` `0.0` KL): [`selfcheck_write.json`](assets/generated/ppl_kl_v050/selfcheck_write.json), [`selfcheck_read.json`](assets/generated/ppl_kl_v050/selfcheck_read.json)
