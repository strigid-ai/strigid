# Strigid

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Target: AMD Strix Halo gfx1151](https://img.shields.io/badge/AMD_Strix_Halo-gfx1151_(Radeon_8060S)-ED1C24.svg)](docs/strix-halo-build-and-benchmark-guide.md)
[![Runtime: ROCm 10.1 HIP + Rust](https://img.shields.io/badge/ROCm_10.1-C%2B%2B20_%2F_HIP_%2B_Rust-444444.svg)](docs/architecture-and-roadmap.md)
[![Release: v0.5.0](https://img.shields.io/badge/Release-v0.5.0-2ea44f.svg)](https://github.com/strigid-ai/strigid/releases)

**Clean-room, roofline-optimised inference engine for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) on 128 GB AMD Strix Halo (`gfx1151`).**

![Strigid v0.5.0 — AMD Strix Halo (gfx1151) Inference Engine Infographic](docs/assets/images/strigid-infographic.png)

---

## TL;DR

- **What it is:** **Strigid** (from *Strigidae*, the true-owl family uniting AMD *Strix* Halo and *Gufo*) is an open-source (MIT) `C++20/HIP` + `Rust` inference server built on [`gufo-org/gufo`](https://github.com/gufo-org/gufo) `v0.44.0` for **128 GB AMD Strix Halo** systems (Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 40 CUs, `256 GB/s` unified LPDDR5X). It was built from scratch in a strict clean room — **led by Google Gemini** (Antigravity + an independent `Gemini Neon (Extra-High)` kernel & roofline audit) and **assisted by xAI Grok** (`v0.3.1` safety, exception-handling, and VGPR register-pressure review).
- **What it achieves with Mistral 5 Nano (`95.2B` total / `6.7B` active, native `MXFP4` 512-expert + surgical `IQ4_NL` / `Q8_0` mixed-dense in `v0.5.0`):**
  - **`89.8 – 103.6 tok/s`** single-stream greedy decode on deterministic math, code, logic, JSON, and DAG probes (**`+16.9%` to `+33.6%`** over `Q8_0`-dense; **`1,050+ tok/s`** post-TTFT burst on structured JSON; **`54.22%`** MTP draft acceptance across `35,253` drafted tokens).
  - **`83.3 – 100.1 tok/s`** median (**`104.6 tok/s`** peak) on localized code-edit turns; **`75.7 – 77.6 tok/s`** (`84.3` pk) on tool calls; **`69.5 tok/s`** (`75.4` pk) on sampled code (`T=1.0, top_p=0.95, top_k=20`); **`71.1 – 74.5 tok/s`** (`78.2` pk) on sustained reasoning and code generation (**`+13.5%` to `+21.1%`** across every `llm-ab-bench` workload vs `Q8_0`-dense, with **`55.0 GiB`** steady-state `MemAvailable` free).
  - **`106.6 tok/s`** (`2` concurrent streams, `56.1 tok/s`/stream) and **`122.7 tok/s`** (`4` concurrent streams across `4 x 262,144` context slots, **`+13.2%`** over `v0.4.0`).
  - **`2,290 tok/s`** (`8k`, `2,379` on `Q8_0`), **`2,194 tok/s`** (`32k`), and **`2,166 tok/s`** (`100k`) cold prefill (`4096`-token `MoeRegW` 96-row tile saturation + custom RDNA 3.5 `IQ4_NL` WMMA `GemmQ8`), **`0.79 s`** warm TTFT across `38k`-token coding-agent loops, **`30/30`** schema-valid JSON responses, and **`80/80`** multi-turn tool calls (`0.63 s` median).
  - **Multimodal on one port without model swapping:** **`0.39 – 0.51 s`** native 30-layer HIP ViT vision (`--mmproj`) *plus* optional co-resident **`MiniMax-H3-Image`** (`/v1/images/{generations,edits}`) while keeping the 95B LLM hot in memory (`>= 17.1 – 21.9 GiB` `MemAvailable` free; `0.29 s` immediate chat resume).
- **How it works:**
  1. **Roofline `gfx1151` Wave32 `IQ4_NL` + `Q8_0` + `MXFP4` HIP kernels:** Surgical mixed-dense quantization (`strigid-quantize-dense --preset aggressive`) converts the 32 Gated DeltaProduct layers' `attn_{q,k,v,gate}` plus trunk shared/dense `ffn_up` and `attn_output` (`200` tensors, `86.4%` of active trunk dense traffic) directly from `BF16` to non-linear 4.5-bit `IQ4_NL` (`1.76× – 1.86×` faster Wave32 GEMV via dual-`v_perm_b32` register unpack with zero LDS tables), while keeping the 8 global MQA layers, 512-way routers, latent projections, DSA indexers, `ColGemvQ8` sparse `ffn_down*`, `output` (`ScreenHead`), and `blk.40` MTP in `Q8_0` and all 512 routed experts in native `MXFP4`.
  2. **4-tier stacked speculative decoding + GPU `TopRows` (`0` extra pinned VRAM):** Combines the checkpoint's embedded block-40 neural MTP head (8-seat `StrigidTreeTopo` tree verification with session-lookup Step-2 GPU MTP short-circuit, 4-bit Cauchy-Schwarz `ScreenHead`, and `~25 µs` batched GPU `TopRows` 640-byte sampled compaction) with zero-GPU-cost JSON/tool-call grammar drafting, `O(1)` `131k+` in-session 3-gram hash lookup (`StrigidSessionLookup`), and an optional `128 MiB` OS-page-cached `.sngram` table.
  3. **Unified-memory arbitration (`StrigidMemoryArbiter`):** Exploits Strix Halo's shared CPU/GPU LPDDR5X pool by maintaining a `16 GiB` host-RAM prompt checkpoint cache during chat/agent workloads and automatically reclaiming cache pages in `< 0.8 s` when admitting an on-demand `MiniMax-H3-Image` diffusion job — enforcing a hard `6 GiB` host `MemAvailable` floor.

---

## Architecture at a Glance

```mermaid
flowchart LR
    Client["OpenAI-Compatible Clients (:8080) — Chat, Responses, Tools, Vision, Images"]
    subgraph Strigid["Strigid v0.5.0 (ROCm 10.1 HIP + Rust on gfx1151)"]
        Router["Constant-Time Auth & HTTP Router (Answer-Room Cap, Model Aliases)"]
        Spec["4-Tier Speculative Drafter, 8-Seat Tree Verifier & GPU TopRows (IQ4_NL/Q8_0 MTP, Grammar, 131k 3-Gram, .sngram)"]
        Trunk["Mistral 5 Nano Trunk (95.2B / 6.7B Active — 512 MXFP4 Experts, Gated DeltaProduct, FP8 DSA)"]
        ViT["Native 30-Layer HIP ViT (BF16 mmproj, 0.39 s)"]
        Cache["16 GiB Host-RAM Prompt Cache (0.79 s Warm Agent TTFT)"]
        Arb["StrigidMemoryArbiter (6 GiB Hard RAM Floor & Auto Cache Relief)"]
    end
    SD["Optional Co-Resident Sidecar — stable-diffusion.cpp sd-server (60 s TTL, MiniMax-H3-Image)"]

    Client --> Router
    Router --> Spec
    Router --> ViT
    ViT --> Trunk
    Spec <--> Trunk
    Cache <--> Trunk
    Router --> Arb
    Arb -->|"Reclaim <= 16 GiB (<0.8 s)"| Cache
    Arb -->|"127.0.0.1:18733"| SD
```

---

## Verified Strix Halo (`gfx1151`, 128 GB LPDDR5X) Benchmarks (`v0.5.0` vs `v0.4.0`)

![Strigid v0.4.0 → v0.5.0 Surgical IQ4_NL Mixed-Dense Performance Gains Summary](docs/assets/images/strigid-v050-gains.png)

Measured end-to-end on client wall-clock over streaming HTTP on an AMD Ryzen AI Max+ 395 / Radeon 8060S (`40 CUs`, `128 GB` unified LPDDR5X / `120 GiB` dynamic GTT) comparing **`v0.5.0` `Aggressive IQ4_NL` mixed-dense** (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf`, `50.2 GiB`) against **`v0.4.0` full `Q8_0`-dense** (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0-MTP.gguf`, `51.4 GiB`) + **`mmproj-BF16`** (`3.1 GiB`) + **`nemochonk.sngram`** (`128 MiB`) across `4 x 262,144` context slots:

| Workload | `v0.4.0` (`Q8_0` Control) | `v0.5.0` (`Aggressive IQ4_NL`) | `v0.4.0 → v0.5.0` Gain & Notes |
|---|---:|---:|---|
| **Deterministic probes** (`math` / `code` / `logic` / `JSON` / `DAG`) | `67.2 – 86.8 tok/s` | **`89.8 – 103.6 tok/s`** | **`+16.9% to +33.6%`**; `6/6` exact answers & valid DAG JSON |
| **Code-edit decode** (`greedy` / `sampled` `llm-ab-bench`) | `73.4 – 85.5 tok/s` | **`83.3 – 100.1 tok/s`** (`104.6` pk) | **`+13.5% to +17.1%`** median over paired `Q8_0` control |
| **Thinking decode — tool call** (`greedy` / `sampled`) | `64.1 – 66.3 tok/s` | **`75.7 – 77.6 tok/s`** (`84.3` pk) | **`+16.9% to +18.1%`**; `80/80` valid multi-turn tool calls (`0.63 s` vs `0.71 s`) |
| **Thinking decode — code gen / reasoning** (`greedy`) | `60.1 – 62.4 tok/s` | **`71.1 – 74.5 tok/s`** (`78.2` pk) | **`+18.3% to +19.4%`**; **`54.22%`** MTP draft acceptance (`19,115 / 35,253`) |
| **Sampled decode — code / prose** (`T=1.0, top_p=0.95, top_k=20`) | `52.3 – 58.0 tok/s` | **`62.7 – 69.5 tok/s`** (`75.4` pk) | **`+19.8% to +19.9%`** (`+21.1%` on `think-sampled` to `71.7 tok/s`) |
| **Multi-stream concurrency** (`2` / `4` streams) | `96.7` / `108.4 tok/s` | **`106.6` / `122.7 tok/s`** | **`+10.2%` @ `conc=2` · `+13.2%` @ `conc=4`**; `55.0 GiB` free RAM (`+2.8 – 4.3 GiB`) |
| **Cold prefill** (`~8k` / `~32k` / `~100k` tokens) | `2,379` / `2,328` / `2,166` | **`2,290` / `2,194` / `2,166 tok/s`** | `4096`-tok `MoeRegW` 96-row tile + RDNA 3.5 `IQ4_NL` WMMA `GemmQ8` |
| **Structured JSON, ViT vision & co-resident `MiniMax-H3-Image`** | `30/30` · `0.39 – 0.48 s` | **`30/30` JSON · `0.51 s` ViT** | `>= 17.1 – 21.9 GiB` free during `1024x1024` image gen; `0.29 s` chat resume |

### `gfx1151` Wave32 Kernel Bandwidth (`strigid-gemv-bench --compare 1 3`)

| Projection | Matrix Shape (`n x k`) | `Q8_0` (`rows=3`) | `IQ4_NL` (`rows=3`) | `Q8_0 → IQ4_NL` Speedup (`rows=1` / `rows=3`) |
|---|---|---:|---:|---:|
| `gdp_qkvg` (32× GDP fused Q/K/V/Gate) | `18,432 x 3,072` | `262.5 us` (`229.2 GB/s`) | **`146.9 us`** (`216.8 GB/s`) | **`1.86x` / `1.79x`** (`-3.70 ms`/step; `221.5 GB/s` @ `r=1`) |
| `dense_up` / `up_shexp` (4× dense + 28× shared) | `12,288 x 3,072` / `4,096 x 3,072` | `177.8` / `65.0 us` | **`100.9` / `38.0 us`** | **`1.84x` / `1.76x`** & **`1.76x` / `1.71x`** (`-1.07 ms`/step) |
| `mqa_out` / `gdp_out` (`k <= 1536` un-staged) | `3,072 x 4,096` / `3,072 x 1,536` | `68.2` / `24.8 us` | **`38.2` / `15.8 us`** | **`1.77x` / `1.79x`** & **`1.66x` / `1.57x`** (`-0.53 ms`/step) |
| `head` (`Q8_0` LM head) / `latent_up` (`Q8_0` fix) | `262,144 x 3,072` / `3,072 x 768` | `3,607.0` / `14.4 us` | *(kept `Q8_0`)* | **`237.2 GB/s` (`92.7%`)** & **`2.08x`** (`29.9 → 14.4 us` @ `r=3`) |

Full raw JSON summaries and parity logs are tracked in [`docs/assets/generated/`](docs/assets/generated/) and analysed in [`docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md`](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md), [`docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md`](docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md), [`docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md`](docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md), and [`docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md`](docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md).

### Paired Pure-AR Perplexity & Full-262k-Vocab KL Divergence (`Q8_0` vs `Aggressive IQ4_NL`)

Evaluated with the exact same `v0.5.0` binary (`/usr/local/bin/strigid-ppl-eval`, [`tools/run-strigid-ppl-kl-eval.sh`](tools/run-strigid-ppl-kl-eval.sh)) in pure trunk-only autoregressive mode (`speculative/MTP = off`, `ScreenHead = off`, full unscreened `262,144`-wide `float32` logits accumulated in IEEE-754 `FP64` on GPU; see [`docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md`](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md) and [`docs/assets/generated/ppl_kl_v050/`](docs/assets/generated/ppl_kl_v050/)):

| Corpus (`Chunks × Ctx`, Scored Window) | `Q8_0` PPL | `Aggressive IQ4_NL` PPL | `ΔPPL` (Abs / `%`) | Mean `KL(P_Q8 \|\| P_IQ4)` | `p99` `KL(P_Q8 \|\| P_IQ4)` | Top-1 Agreement |
|---|---:|---:|---:|---:|---:|---:|
| **WikiText-2 Test** (`572 × 512` = `292,864` tok, ctx-warmed `[256..511]`) | `6.6818` | **`6.7271`** | **`+0.0453` (`+0.68%`)** | **`0.0137` nats** | **`0.1105` nats** | **`94.67%`** |
| **WikiText-2 Test** (`572 × 512` = `292,864` tok, full-chunk `[1..511]`) | `8.5572` | **`8.6216`** | **`+0.0644` (`+0.75%`)** | **`0.0154` nats** | **`0.1225` nats** | **`94.19%`** |
| **Systems Code `code32k`** (`64 × 512` = `32,768` tok, `rows=1` AR, ctx-warmed) | `2.4534` | **`2.4582`** | **`+0.0048` (`+0.20%`)** | **`0.0134` nats** | **`0.1303` nats** | **`96.37%`** |
| **Systems Code `code32k`** (`64 × 512` = `32,768` tok, `rows=1` AR, full-chunk) | `3.7594` | **`3.7667`** | **`+0.0073` (`+0.20%`)** | **`0.0165` nats** | **`0.1446` nats** | **`95.57%`** |

---

## Clean-Room Provenance & AI-Led Development

- **Strict clean-room boundary:** Strigid was engineered under an uncompromising clean-room rule. No proprietary or closed-source inference binaries, container images, or model archives (such as Peonist `halogen-flash-server` or `.hgn` files) were ever inspected, disassembled, decompiled, or referenced. Every architectural mechanism and HIP kernel derives solely from public model specifications (`params.json` / GGUF schemas), AMD RDNA 3.5 (`gfx1151`) ISA/ROCm documentation, MIT open-source code (`gufo-org/gufo` `v0.44.0`, `stable-diffusion.cpp`), and black-box client-clock benchmarks.
- **AI-led engineering attribution:**
  - **Led by Google Gemini** (via Antigravity) — end-to-end architecture, single-file Trunk+MTP loader, `gfx1151` Wave32 HIP kernels, 4-tier speculative decoding, unified-memory multimodal co-residency, verification tooling, and an independent **`Gemini Neon (Extra-High)`** roofline & speculative-runtime audit (`v0.3.0`).
  - **Assisted by xAI Grok** — 13-item codebase safety, exception-handling, and VGPR register-pressure review (`v0.3.1`) plus external reproducibility audit.

---

## Quick Start (`128 GB` Strix Halo + Linux + Podman)

See the [**Strix Halo Build & Benchmark Guide**](docs/strix-halo-build-and-benchmark-guide.md) for complete BIOS UMA (`<= 2 GB`), Linux `120 GiB` GTT (`ttm.pages_limit=31457280 amd_iommu=off`), Hugging Face weight download + `strigid-quantize-dense --preset aggressive` (`MXFP4-IQ4NL-Aggressive-MTP`, or full 8-bit `MXFP4-Q8_0-MTP`) conversion, `.sngram` corpus building, and hardened systemd Quadlet setup.

```bash
# 1. Clone and build the gfx1151 container (fetches pinned ROCm 10.1 + CWSR patch via Nix/Cachix):
git clone https://github.com/strigid-ai/strigid.git
cd strigid
sudo podman build --network=host --memory=32g \
  -t localhost/strigid:active \
  -f deploy/strix-halo/Containerfile .

# 2. Launch Strigid on port 8080 against staged NemoChonk-Nano-95B-A7B weights:
sudo podman run -d --name strigid \
  --device /dev/kfd --device /dev/dri --ipc=host --ulimit memlock=-1:-1 \
  -p 8080:8080 \
  -v /models/nemochonk-nano-95b-a7b:/models:ro \
  -e STRIGID_ACCEPT_ANY_MODEL=1 \
  -e STRIGID_THINKING_ANSWER_ROOM=1024 \
  -e STRIGID_NEMOCHONK_MEDIUM_EFFORT=low \
  -e STRIGID_NEMOCHONK_DEFAULT_EFFORT=low \
  -e STRIGID_NGRAM_PATH=/models/nemochonk.sngram \
  localhost/strigid:active \
  serve --host 0.0.0.0 --port 8080 --sessions 4 --max-request-bytes 33554432 \
  llm --model /models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf \
      --mmproj /models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
      --served-model-name nemochonk-nano-95b-a7b \
      --accept-any-model --context 262144 --max-tokens 32768 \
      --reasoning-budget 2048 --thinking-answer-room 1024 \
      --cache-ram-bytes 17179869184 --speculative mtp

# 3. Run the end-to-end verification suite (probes, greedy MTP parity, JSON, tools, ViT vision):
python3 tools/strigid-verify-suite.py \
  --url http://127.0.0.1:8080 \
  --model nemochonk-nano-95b-a7b \
  --check-vision
```

---

## Documentation & Repository Map

| Path | Description |
|---|---|
| [`docs/strix-halo-build-and-benchmark-guide.md`](docs/strix-halo-build-and-benchmark-guide.md) | Step-by-step BIOS/kernel `120 GiB` GTT setup, Hugging Face weight staging (`MXFP4-IQ4NL-Aggressive-MTP`, `MXFP4-Q8_0-MTP`, & Unsloth `UD-Q4_K_XL`), `.sngram` builder, and Quadlet deployment |
| [`docs/architecture-and-roadmap.md`](docs/architecture-and-roadmap.md) | Clean-room architecture, `gfx1151` `IQ4_NL` / `Q8_0` / `MXFP4` HIP kernel optimisations, 4-tier speculative decoding, and `StrigidMemoryArbiter` design |
| [`docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md`](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md) | Paired pure-AR `Q8_0` vs `Aggressive IQ4_NL` Perplexity & full-262k-vocab `FP64` `KL(P_Q8 \|\| P_IQ4)` report (`+0.68%` WikiText-2 ΔPPL, `+0.20%` Code ΔPPL, `0.0134–0.0137` mean KL, `94.7–96.4%` top-1 agreement) |
| [`docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md`](docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md) | 3-arm `Q8_0` vs `Safe IQ4_NL` vs `Aggressive IQ4_NL` (`v0.5.0`) benchmark report (`+16.3% – +21.1%` median decode, `122.7 tok/s` `conc=4`, `54.22%` MTP acceptance) |
| [`docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md`](docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md) | Controlled `v0.3.1 → v0.4.0` before-and-after evaluation (`+8.5% – +10.9%` cold prefill, `+7.1%` `conc=2` to `101.3 tok/s`, `+5.1%` sampled code, `4/4` byte-exact greedy parity) |
| [`docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md`](docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md) | Full `v0.3.0` / `v0.3.1` Strix Halo benchmark report, `strigid-gemv-bench` kernel timings, and greedy parity tables |
| [`docs/2026-12-20-strigid-v02-gfx1151-benchmark-results.md`](docs/2026-12-20-strigid-v02-gfx1151-benchmark-results.md) | Initial `v0.1` -> `v0.2` bring-up and speculative lookup ablation |
| [`deploy/strix-halo/`](deploy/strix-halo/) | Multi-stage `gfx1151` [`Containerfile`](deploy/strix-halo/Containerfile) and hardened Podman Quadlet / socket-proxy / `MiniMax-H3-Image` sidecar templates |
| [`tools/`](tools/) & [`tests/`](tests/) | Offline `.sngram` Misra-Gries builder, GGUF Tekken tokenizer CLI, 6-gate HTTP verifier, and standalone C++20 unit test suite |
| [`engine/`](engine/) | Clean-room MIT fork of [`gufo-org/gufo`](https://github.com/gufo-org/gufo) `v0.44.0` (`C++20/HIP` + `Rust`) |
| [`LICENSE`](LICENSE) | MIT License (`gufo` contributors & `Strigid` contributors) |
