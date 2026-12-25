# Strigid

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Target: AMD Strix Halo gfx1151](https://img.shields.io/badge/AMD_Strix_Halo-gfx1151_(Radeon_8060S)-ED1C24.svg)](docs/strix-halo-build-and-benchmark-guide.md)
[![Runtime: ROCm 10.1 HIP + Rust](https://img.shields.io/badge/ROCm_10.1-C%2B%2B20_%2F_HIP_%2B_Rust-444444.svg)](docs/architecture-and-roadmap.md)
[![Release: v0.6.0](https://img.shields.io/badge/Release-v0.6.0-2ea44f.svg)](https://github.com/strigid-ai/strigid/releases)

**Clean-room, roofline-optimised inference engine for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) on 128 GB AMD Strix Halo (`gfx1151`).**

![Strigid v0.6.0 — AMD Strix Halo (gfx1151) Inference Engine Infographic](docs/assets/images/strigid-infographic.png)

---

## TL;DR

- **What it is:** **Strigid** (from *Strigidae*, the true-owl family uniting AMD *Strix* Halo and *Gufo*) is an open-source (MIT) `C++20/HIP` + `Rust` inference server built on [`gufo-org/gufo`](https://github.com/gufo-org/gufo) (`v0.44.0` core synchronized with `v0.45.0` `nemochonk_nano` megakernels) for **128 GB AMD Strix Halo** systems (Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 40 CUs, `256 GB/s` unified LPDDR5X). It was built from scratch in a strict clean room — **led by Google Gemini** (Antigravity + an independent `Gemini Neon (Extra-High)` kernel & roofline audit) and **assisted by xAI Grok** (`v0.3.1` safety, exception-handling, and VGPR register-pressure review).
- **What it achieves with Mistral 5 Nano (`95.2B` total / `6.7B` active, native `MXFP4` 512-expert + surgical `IQ4_NL` / `Q8_0` mixed-dense in `v0.6.0`):**
  - **`118.2 – 152.8 tok/s`** single-stream greedy decode on deterministic math, code, logic, JSON, and DAG probes (**`+25.4%` to `+54.0%`** over `v0.5.0`; **`72.6 tok/s`** pure single-token autoregressive decode with **zero speculation**; **`74.29%`** MTP draft acceptance across `34,571` drafted tokens).
  - **`134.5 – 155.4 tok/s`** median (**`156.1 tok/s`** peak, **`2.12×`** over `v0.4.0`) on localized code-edit turns; **`119.5 tok/s`** greedy / **`94.0 tok/s`** sampled on tool calls; **`107.9 tok/s`** (`112.0` pk) greedy / **`98.4 tok/s`** sampled (`T=1.0, top_p=0.95, top_k=20`) on code generation; **`91.8 tok/s`** (`94.8` pk) on sustained reasoning (**`55.2 GiB`** steady-state `MemAvailable` free across `8 x 262,144` context slots).
  - **`156.6 tok/s`** (`2` concurrent streams, `86.0 tok/s`/stream), **`180.5 – 186.9 tok/s`** (`4` concurrent streams, **`205.7 tok/s`** sustained decode, **`+47.1%`** over `v0.5.0`), and **`175.6 tok/s` wall / `190.2 tok/s` sustained decode** across **`8` concurrent streams** (`172.3` wall / `185.7 tok/s` decode under `T=1.0` sampling).
  - **`2,723 tok/s`** (`8k`, `2.56 s` TTFT), **`2,669 tok/s`** (`32k`, `10.42 s` TTFT), and **`2,570 tok/s`** (`100k`, `38.85 s` TTFT) cold prefill (**`+18.7%` to `+21.7%`** over `v0.5.0` via half-wave `v_permlanex16` `SwapHalves` `IQ4_NL` WMMA + 112-row work-stealing `MoeRegW`), **`0.68 s`** warm TTFT across `38k`-token coding-agent loops, **`30/30`** schema-valid JSON responses, and **`80/80`** multi-turn tool calls (**`0.52 s`** median).
  - **Multimodal on one port without model swapping:** **`0.14 s`** native 30-layer HIP ViT vision (`--mmproj`) *plus* optional co-resident **`MiniMax-H3-Image`** (`/v1/images/{generations,edits}`) while keeping the 95B LLM hot in memory (`20.0 GiB` `MemAvailable` free post-118k stress; `0.79 s` immediate chat resume).
- **How it works:**
  1. **Single-launch `IQ4_NL` + `Q8_0` + `MXFP4` megakernels & `SwapHalves` WMMA:** Surgical mixed-dense quantization (`strigid-quantize-dense --preset aggressive`) converts the 32 Gated DeltaProduct layers' `attn_{q,k,v,gate}` plus trunk shared/dense `ffn_up` and `attn_output` (`200` tensors, `86.4%` of active trunk dense traffic) directly from `BF16` to 4.5-bit `IQ4_NL`. `GdpMegaKernel` and 16-row `GdpBatchMega` fuse `18,432` `IQ4_NL` `q|k|v|gate` rows + `96` `Q8_0` `alpha|beta` rows + conv1d + Householder recurrence + striped `IQ4_NL` `gdp_out` into a single launch (`19.30 ms` 3-row 95B verify), overlapped on `side_` with `QueueExperts` MoE routing/latents, while `SwapHalves` `v_permlanex16` halves `IQ4_NL` WMMA unpack instructions during prefill.
  2. **RaBitQ 1+2-bit `ScreenHead`, calibrated `VerifyPlanner` / `BatchVerifyPlanner` & 4-tier speculative stack:** Screens the `262,144 × 3,072` `Q8_0` LM head with a 2-round Walsh-Hadamard rotated 1+2-bit RaBitQ sketch (`-348 MB`/step DRAM, `-250 MB` VRAM), ranks MTP drafts on the `1,536` highest-energy head columns (`MtpDraftLanes`), eliminates `1.5 GB` `batch_snap_` via zero-copy `GdpReplayRows`, and combines dynamic tree/batch `VerifyPlanner` + `CoupledSampling` + greedy/sampled `GuidedForced` grammar verification with `131k+` `StrigidSessionLookup` and `128 MiB` `.sngram` `mmap` drafting (`74.29%` draft acceptance).
  3. **Unified-memory arbitration (`StrigidMemoryArbiter`):** Exploits Strix Halo's shared CPU/GPU LPDDR5X pool by maintaining a `16 GiB` host-RAM prompt checkpoint cache during chat/agent workloads and automatically reclaiming cache pages in `< 0.8 s` when admitting an on-demand `MiniMax-H3-Image` diffusion job — enforcing a hard `6 GiB` host `MemAvailable` floor.

---

## Architecture at a Glance

```mermaid
flowchart LR
    Client["OpenAI-Compatible Clients (:8080) — Chat, Responses, Tools, Vision, Images"]
    subgraph Strigid["Strigid v0.6.0 (ROCm 10.1 HIP + Rust on gfx1151)"]
        Router["Constant-Time Auth & HTTP Router (Answer-Room Cap, Model Aliases)"]
        Spec["RaBitQ 1+2b ScreenHead, 16-Row BatchVerifyPlanner, MtpDraftLanes, Coupled/Guided & 131k/.sngram"]
        Trunk["Mistral 5 Nano Trunk (95.2B / 6.7B Active — IQ4_NL GdpMega/SwapHalves, side_ MXFP4 MoE, FP8 DSA)"]
        ViT["Native 30-Layer HIP ViT (BF16 mmproj, 0.14 s)"]
        Cache["16 GiB Host-RAM Prompt Cache (0.68 s Warm Agent TTFT)"]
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

## Verified Strix Halo (`gfx1151`, 128 GB LPDDR5X) Benchmarks (`v0.6.0` vs `v0.5.0` vs `v0.4.0`)

![Strigid v0.5.0 → v0.6.0 Gufo v0.45.0 + IQ4_NL Megakernel Fusion Gains Summary](docs/assets/images/strigid-v060-gains.png)

Measured end-to-end on client wall-clock over streaming HTTP on an AMD Ryzen AI Max+ 395 / Radeon 8060S (`40 CUs`, `128 GB` unified LPDDR5X / `120 GiB` dynamic GTT) comparing **`v0.6.0`** and **`v0.5.0`** on identical **`Aggressive IQ4_NL` mixed-dense** weights (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf`, `50.2 GiB`) against **`v0.4.0` full `Q8_0`-dense** (`51.4 GiB`) + **`mmproj-BF16`** (`3.1 GiB`) + **`nemochonk.sngram`** (`128 MiB`):

| Workload | `v0.4.0` (`Q8_0`) | `v0.5.0` (`Aggr. IQ4_NL`) | `v0.6.0` (`Aggr. IQ4_NL`) | `v0.5.0 → v0.6.0` Gain & Notes |
|---|---:|---:|---:|---|
| **Pure-AR decode** (`speculative=off`, 1 tok/step) | `39.6 tok/s` | `~50 tok/s` | **`72.6 tok/s`** (`59.5` full) | **`1.83×` over `v0.4.0` AR** (`0` token/logit diffs vs `FullLogits`) |
| **Deterministic probes** (`math` / `code` / `logic` / `JSON` / `DAG`) | `67.2 – 86.8` | `89.8 – 103.6` | **`118.2 – 152.8 tok/s`** | **`+25.4% to +54.0%`** over `v0.5.0` (**`2.06×`** C++20 vs `v0.4.0`); `6/6` exact |
| **Code-edit decode** (`edit-greedy` / `edit-sampled`) | `73.4` / `85.5` | `83.3` / `100.1` | **`155.4` / `134.5 tok/s`** (`156.1` pk) | **`+86.5%` greedy (`2.12×` vs `v0.4.0`) · `+34.4%` sampled** |
| **Tool-call decode** (`toolcall-greedy` / `toolcall-sampled`) | `66.3` / `64.1` | `77.6` / `75.7` | **`119.5` / `94.0 tok/s`** (`119.8` pk) | **`+54.1%` greedy · `+24.1%` sampled**; `80/80` tools (`0.52 s` vs `0.63 s`) |
| **Code & reasoning decode** (`code` / `think` greedy) | `60.1` / `62.4` | `71.1` / `74.5` | **`107.9` / `91.8 tok/s`** (`112.0` pk) | **`+51.7%` code · `+23.2%` think**; **`74.29%`** MTP acceptance (`+20.1 pp`) |
| **Sampled decode** (`code` / `think` / `prose`, `T=1, p=0.95, k=20`) | `58.0 / 59.2 / 52.3` | `69.5 / 71.7 / 62.7` | **`98.4 / 80.5 / 75.0 tok/s`** | **`+41.6%` sampled code** (`CoupledPicker` + `CollectNear`) |
| **Multi-stream concurrency** (`2` / `4` / `8` active streams) | `96.7` / `108.4` / — | `106.6` / `122.7` / — | **`156.6` / `180.5–186.9` / `175.6`** | **`+46.9%` @ `2` · `+47.1%` @ `4` (`205.7` decode) · `190.2` decode @ `8`** (`8 × 262k` slots) |
| **Cold prefill** (`~8k` / `~32k` / `~100k` tokens) | `2,379 / 2,328 / 2,166` | `2,290 / 2,194 / 2,166` | **`2,723 / 2,669 / 2,570 tok/s`** | **`+18.7% to +21.7%`** (`SwapHalves` `v_permlanex16` WMMA); **`0.68 s`** warm `38k` agent TTFT |
| **JSON, ViT vision & co-resident `MiniMax-H3-Image`** | `30/30` · `0.39 s` | `30/30` · `0.51 s` | **`30/30` JSON · `0.14 s` ViT** | **`55.2 GiB`** free RAM (`8` slots); **`20.0 GiB`** free during post-118k `1024×1024` image gen |

### `gfx1151` Wave32 Kernel Bandwidth (`strigid-gemv-bench --compare 1 3`)

| Projection | Matrix Shape (`n x k`) | `v0.6.0 Q8_0` (`rows=1 / 3`) | `v0.6.0 IQ4_NL` (`rows=1 / 3`) | Peak Bandwidth & `Q8_0 → IQ4_NL` Speedup |
|---|---|---:|---:|---:|
| `head` (`Q8_0` LM head + RaBitQ `ScreenHead`) | `262,144 x 3,072` | `3,500.1 / 3,524.9 us` | *(kept `Q8_0`)* | **`244.5 GB/s` (`95.5%` of `256 GB/s`)**; screened to `~537` rows/step |
| `gdp_qkvg` (32× GDP fused Q/K/V/Gate) | `18,432 x 3,072` | `257.8 / 257.6 us` (`233.5 GB/s`) | **`142.7 / 146.8 us`** | **`223.1 GB/s` · `1.81x` / `1.75x`** (`1.88x` vs `v0.5.0 Q8_0`; fused in `GdpMegaKernel`) |
| `dense_up` / `up_shexp` (4× dense + 28× shared) | `12,288 x 3,072` / `4,096 x 3,072` | `175.9` / `62.0 us` | **`98.7` / `35.8 us`** | **`215.1` / `197.7 GB/s` · `1.78x` & `1.73x`** (`up_shexp` overlapped on `side_`) |
| `mqa_out` / `gdp_out` (striped `GdpMegaKernel` tail) | `3,072 x 4,096` / `3,072 x 1,536` | `60.3` / `23.7 us` | **`34.1` / `14.4 us`** | **`207.7` / `183.9 GB/s` · `1.77x` & `1.65x`** (`0` separate `gdp_out` launch) |

Full raw JSON summaries and parity logs are tracked in [`docs/assets/generated/`](docs/assets/generated/) and analysed in [`docs/2026-12-25-strigid-v060-gfx1151-benchmark-results.md`](docs/2026-12-25-strigid-v060-gfx1151-benchmark-results.md), [`docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md`](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md), [`docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md`](docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md), and [`docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md`](docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md).

### Paired Pure-AR Perplexity & Full-262k-Vocab KL Divergence (`Q8_0` vs `Aggressive IQ4_NL`)

Evaluated with `/usr/local/bin/strigid-ppl-eval` ([`tools/run-strigid-ppl-kl-eval.sh`](tools/run-strigid-ppl-kl-eval.sh)) in pure trunk-only autoregressive mode (`speculative/MTP = off`, `ScreenHead = off`, full unscreened `262,144`-wide `float32` logits accumulated in IEEE-754 `FP64` on GPU; see [`docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md`](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md) and [`docs/assets/generated/ppl_kl_v050/`](docs/assets/generated/ppl_kl_v050/)):

| Corpus (`Chunks × Ctx`, Scored Window) | `Q8_0` PPL | `Aggressive IQ4_NL` PPL | `ΔPPL` (Abs / `%`) | Mean `KL(P_Q8 \|\| P_IQ4)` | `p99` `KL(P_Q8 \|\| P_IQ4)` | Top-1 Agreement |
|---|---:|---:|---:|---:|---:|---:|
| **WikiText-2 Test** (`572 × 512` = `292,864` tok, ctx-warmed `[256..511]`) | `6.6818` | **`6.7271`** | **`+0.0453` (`+0.68%`)** | **`0.0137` nats** | **`0.1105` nats** | **`94.67%`** |
| **WikiText-2 Test** (`572 × 512` = `292,864` tok, full-chunk `[1..511]`) | `8.5572` | **`8.6216`** | **`+0.0644` (`+0.75%`)** | **`0.0154` nats** | **`0.1225` nats** | **`94.19%`** |
| **Systems Code `code32k`** (`64 × 512` = `32,768` tok, `rows=1` AR, ctx-warmed) | `2.4534` | **`2.4582`** | **`+0.0048` (`+0.20%`)** | **`0.0134` nats** | **`0.1303` nats** | **`96.37%`** |
| **Systems Code `code32k`** (`64 × 512` = `32,768` tok, `rows=1` AR, full-chunk) | `3.7594` | **`3.7667`** | **`+0.0073` (`+0.20%`)** | **`0.0165` nats** | **`0.1446` nats** | **`95.57%`** |

---

## Clean-Room Provenance & AI-Led Development

- **Strict clean-room boundary:** Strigid was engineered under an uncompromising clean-room rule. No proprietary or closed-source inference binaries, container images, or model archives (such as Peonist `halogen-flash-server` or `.hgn` files) were ever inspected, disassembled, decompiled, or referenced. Every architectural mechanism and HIP kernel derives solely from public model specifications (`params.json` / GGUF schemas), AMD RDNA 3.5 (`gfx1151`) ISA/ROCm documentation, MIT open-source code (`gufo-org/gufo` `v0.44.0`–`v0.45.0`, `stable-diffusion.cpp`), and black-box client-clock benchmarks.
- **AI-led engineering attribution:**
  - **Led by Google Gemini** (via Antigravity) — end-to-end architecture, single-file Trunk+MTP loader, `gfx1151` Wave32 `IQ4_NL` megakernel & `SwapHalves` WMMA fusion, 4-tier speculative decoding, unified-memory multimodal co-residency, verification tooling, and an independent **`Gemini Neon (Extra-High)`** roofline & speculative-runtime audit (`v0.3.0`).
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

# 2. Launch Strigid on port 8080 against staged NemoChonk-Nano-95B-A7B weights (--sessions 8):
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
  serve --host 0.0.0.0 --port 8080 --sessions 8 --max-request-bytes 33554432 \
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
| [`docs/architecture-and-roadmap.md`](docs/architecture-and-roadmap.md) | Clean-room architecture, `gfx1151` `IQ4_NL` / `Q8_0` / `MXFP4` HIP megakernel optimisations, 4-tier speculative decoding, and `StrigidMemoryArbiter` design |
| [`docs/2026-12-25-strigid-v060-gfx1151-benchmark-results.md`](docs/2026-12-25-strigid-v060-gfx1151-benchmark-results.md) | `v0.6.0` Gufo `v0.45.0` + `IQ4_NL` megakernel fusion report (`72.6 tok/s` pure-AR, `155.4 tok/s` `edit-greedy`, `180.5–186.9 tok/s` `conc=4` / `205.7` decode, `2,723 tok/s` `8k` prefill, `74.29%` MTP acceptance, `0.14 s` ViT) |
| [`docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md`](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md) | Paired pure-AR `Q8_0` vs `Aggressive IQ4_NL` Perplexity & full-262k-vocab `FP64` `KL(P_Q8 \|\| P_IQ4)` report (`+0.68%` WikiText-2 ΔPPL, `+0.20%` Code ΔPPL, `0.0134–0.0137` mean KL, `94.7–96.4%` top-1 agreement) |
| [`docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md`](docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md) | 3-arm `Q8_0` vs `Safe IQ4_NL` vs `Aggressive IQ4_NL` (`v0.5.0`) benchmark report (`+16.3% – +21.1%` median decode, `122.7 tok/s` `conc=4`, `54.22%` MTP acceptance) |
| [`docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md`](docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md) | Controlled `v0.3.1 → v0.4.0` before-and-after evaluation (`+8.5% – +10.9%` cold prefill, `+7.1%` `conc=2` to `101.3 tok/s`, `+5.1%` sampled code, `4/4` byte-exact greedy parity) |
| [`docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md`](docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md) | Full `v0.3.0` / `v0.3.1` Strix Halo benchmark report, `strigid-gemv-bench` kernel timings, and greedy parity tables |
| [`docs/2026-12-20-strigid-v02-gfx1151-benchmark-results.md`](docs/2026-12-20-strigid-v02-gfx1151-benchmark-results.md) | Initial `v0.1` -> `v0.2` bring-up and speculative lookup ablation |
| [`deploy/strix-halo/`](deploy/strix-halo/) | Multi-stage `gfx1151` [`Containerfile`](deploy/strix-halo/Containerfile) and hardened Podman Quadlet / socket-proxy / `MiniMax-H3-Image` sidecar templates |
| [`tools/`](tools/) & [`tests/`](tests/) | Offline `.sngram` Misra-Gries builder, `BF16 -> IQ4_NL` streaming quantizer, GGUF Tekken tokenizer CLI, 6-gate HTTP verifier, and C++20/HIP unit & oracle suites |
| [`engine/`](engine/) | Clean-room MIT fork of [`gufo-org/gufo`](https://github.com/gufo-org/gufo) (`v0.44.0`–`v0.45.0`, `C++20/HIP` + `Rust`) |
| [`LICENSE`](LICENSE) | MIT License (`gufo` contributors & `Strigid` contributors) |
