# Strigid

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Target: AMD Strix Halo gfx1151](https://img.shields.io/badge/AMD_Strix_Halo-gfx1151_(Radeon_8060S)-ED1C24.svg)](docs/strix-halo-build-and-benchmark-guide.md)
[![Runtime: ROCm 10.1 HIP + Rust](https://img.shields.io/badge/ROCm_10.1-C%2B%2B20_%2F_HIP_%2B_Rust-444444.svg)](docs/architecture-and-roadmap.md)
[![Release: v0.4.0](https://img.shields.io/badge/Release-v0.4.0-2ea44f.svg)](https://github.com/strigid-ai/strigid/releases/tag/v0.4.0)

**Clean-room, roofline-optimised inference engine for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) on 128 GB AMD Strix Halo (`gfx1151`).**

![Strigid v0.4.0 — AMD Strix Halo (gfx1151) Inference Engine Infographic](docs/assets/images/strigid-infographic.png)

---

## TL;DR

- **What it is:** **Strigid** (from *Strigidae*, the true-owl family uniting AMD *Strix* Halo and *Gufo*) is an open-source (MIT) `C++20/HIP` + `Rust` inference server built on [`gufo-org/gufo`](https://github.com/gufo-org/gufo) `v0.44.0` for **128 GB AMD Strix Halo** systems (Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 40 CUs, `256 GB/s` unified LPDDR5X). It was built from scratch in a strict clean room — **led by Google Gemini** (Antigravity + an independent `Gemini Neon (Extra-High)` kernel & roofline audit) and **assisted by xAI Grok** (`v0.3.1` safety, exception-handling, and VGPR register-pressure review).
- **What it achieves with Mistral 5 Nano (`95.2B` total / `6.7B` active, native `MXFP4` 512-expert + `Q8_0` dense):**
  - **`71.9 – 92.5 tok/s`** single-stream greedy decode wall throughput (**`1,050 tok/s`** post-TTFT burst on structured JSON; **`2.34x`** peak over `39.6 tok/s` autoregressive, verified **`4/4` byte-identical** to non-speculative output).
  - **`89.3 – 90.1 tok/s`** median (**`94.0 – 104.1 tok/s`** peak) on thinking + localized code-edit turns; **`72.5 tok/s`** (`76.9` pk) on greedy tool calls; **`63.7 tok/s`** (`65.9` pk) on sampled code (`T=1.0, top_p=0.95, top_k=20`); **`63.4 tok/s`** (`69.8` pk) on sustained reasoning and code generation.
  - **`101.3 tok/s`** (`2` concurrent streams, **`53.4 tok/s`** per stream) and **`107.3 tok/s`** (`4` concurrent streams across `4 x 262,144` context slots).
  - **`2,379 tok/s`** (`8k`, `2,397` pk), **`2,328 tok/s`** (`32k`), and **`2,166 tok/s`** (`100k`) cold prefill (`+8.5%` to `+10.9%` in `v0.4.0` via `4096`-token `MoeRegW` 96-row tile saturation at `0 B` extra memory), **`0.79 s`** warm TTFT across `38k`-token coding-agent loops, **`30/30`** schema-valid JSON responses, and **`40/40`** / **`80/80`** multi-turn tool calls (`0.59 s` median).
  - **Multimodal on one port without model swapping:** **`0.39 – 0.48 s`** native 30-layer HIP ViT vision (`--mmproj`) *plus* optional co-resident **`MiniMax-H3-Image`** (`/v1/images/{generations,edits}`) while keeping the 95B LLM hot in memory (`>= 17.1 – 21.9 GiB` `MemAvailable` free; `0.29 s` immediate chat resume).
- **How it works:**
  1. **92.7%-of-roofline `gfx1151` Wave32 HIP kernels:** 40-CU narrow-row `GemvQ8` (`237.2 GB/s` out of `256 GB/s` peak on the 262k LM head), `4096`-token `MoeRegW` 96-row prefill tile saturation (`80 <= 96` routed tokens/expert), register `v_perm_b32` `MXFP4` unpacking + ReLU²-ballot sparse MoE down-projection (~44% fewer FMAs), fused `StoreMqaKvIdx` + MTP norm micro-kernels (`-66` kernel launches/step), zero-LDS `__shfl_xor` fused Gated DeltaProduct recurrence, and an **OCP FP8 E4M3FN** DeepSeek Sparse Attention (`dsa.topk=2048`) indexer cache (`-2.1 GiB` RAM, zero per-layer host syncs).
  2. **4-tier stacked speculative decoding + GPU `TopRows` (`0` extra pinned VRAM):** Combines the checkpoint's embedded block-40 neural MTP head (8-seat `StrigidTreeTopo` tree verification with session-lookup Step-2 GPU MTP short-circuit, 4-bit Cauchy-Schwarz `ScreenHead`, and `~25 µs` batched GPU `TopRows` 640-byte sampled compaction) with zero-GPU-cost JSON/tool-call grammar drafting, `O(1)` `131k+` in-session 3-gram hash lookup (`StrigidSessionLookup`), and an optional `128 MiB` OS-page-cached `.sngram` table.
  3. **Unified-memory arbitration (`StrigidMemoryArbiter`):** Exploits Strix Halo's shared CPU/GPU LPDDR5X pool by maintaining a `16 GiB` host-RAM prompt checkpoint cache during chat/agent workloads and automatically reclaiming cache pages in `< 0.8 s` when admitting an on-demand `MiniMax-H3-Image` diffusion job — enforcing a hard `6 GiB` host `MemAvailable` floor.

---

## Architecture at a Glance

```mermaid
flowchart LR
    Client["OpenAI-Compatible Clients (:8080) — Chat, Responses, Tools, Vision, Images"]
    subgraph Strigid["Strigid v0.4.0 (ROCm 10.1 HIP + Rust on gfx1151)"]
        Router["Constant-Time Auth & HTTP Router (Answer-Room Cap, Model Aliases)"]
        Spec["4-Tier Speculative Drafter, 8-Seat Tree Verifier & GPU TopRows (Q8_0 MTP, Grammar, 131k 3-Gram, .sngram)"]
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

## Verified Strix Halo (`gfx1151`, 128 GB LPDDR5X) Benchmarks (`v0.4.0`)

![Strigid v0.3.1 → v0.4.0 Lossless Performance Gains Summary](docs/assets/images/strigid-v040-gains.png)

Measured end-to-end on client wall-clock over streaming HTTP on an AMD Ryzen AI Max+ 395 / Radeon 8060S (`40 CUs`, `128 GB` unified LPDDR5X / `120 GiB` dynamic GTT) running **`NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0-MTP.gguf`** (`51.4 GiB`, full 8-bit `Q8_0` dense/shared layers + untouched native `MXFP4` 512-expert top-10 weights) + **`mmproj-BF16`** (`3.1 GiB`) + **`nemochonk.sngram`** (`128 MiB`) across `4 x 262,144` context slots:

| Workload | `Strigid v0.4.0` | `v0.3.1 → v0.4.0` Gain & Notes |
|---|---:|---|
| **Greedy decode — non-thinking** (`math` / `code` / `logic` / `json`) | **`71.9 – 92.5 tok/s`** (`1,050` JSON burst) | **`+4.0% to +5.1%`** over `v0.3.1` (`2.34x` peak over `39.6` AR); **`4/4` byte-identical** |
| **Thinking decode — code edit** (`greedy`) | **`89.3 – 90.1 tok/s`** (`94.0 – 104.1` pk) | 4-token re-lock into `131k+` zero-copy prompt 3-gram index + Step-2 MTP short-circuit |
| **Thinking decode — tool call** (`greedy`) | **`72.5 tok/s`** (`76.9` pk; `71.0` wall) | **`+5.5%` decode / `+8.0%` wall**; deterministic CPU grammar drafting + fused `StoreMqaKvIdx` |
| **Thinking decode — code gen / reasoning** (`greedy`) | **`65.5` (`69.8` pk) / `63.4 tok/s`** | Greedy `ScreenHead` + cliff-gated `StrigidTreeTopo` active inside `<think>` |
| **Sampled decode — code / prose** (`T=1.0, top_p=0.95, top_k=20`) | **`63.7` (`65.9` pk) / `54.8 tok/s`** | **`+5.1%` sampled code** via batched GPU `TopRows` (`4.19 MB → 640 B` D2H copy) |
| **Multi-stream concurrency** (`2` / `4` streams) | **`101.3` / `107.3 tok/s`** | **`+7.1%` @ `conc=2`** (`53.4 tok/s` per stream); `<= 8`-row `GemvQ8` batch ceiling |
| **Cold prefill** (`~8k` / `~32k` / `~100k` tokens) | **`2,379` / `2,328` / `2,166 tok/s`** | **`+10.9%` / `+8.5%` / `+8.7%`** via `4096`-tok `MoeRegW` 96-row tile saturation (`-4.02 s` @ `100k`) |
| **Warm coding-agent loop** (`25k -> 38k` context, 16 turns) | **`0.79 s` median TTFT** | `0.696 s` min TTFT, `16/16` completed, `0` errors |
| **Structured JSON & tool-call accuracy** | **`30/30` JSON · `40/40` & `80/80` tools** | **`0.59 s` median tool-call wall time** (`-3.3%` vs `v0.3.1`) |
| **Native 30-layer HIP ViT vision** (`224x224` PNG) | **`0.39 – 0.48 s`** | Turn 1 / Turn 2 end-to-end wall time, zero model swap |
| **Co-resident `1024x1024` `MiniMax-H3-Image`** (`/v1/images/*`) | **`>= 17.1 – 21.9 GiB` free** | Tested right after `118k` stress; `0.29 s` immediate LLM chat |

### `gfx1151` Wave32 Kernel Bandwidth (`strigid-gemv-bench`)

| Projection (`Q8_0`) | Matrix Shape (`n x k`) | Latency (`rows=3`) | Effective Bandwidth (`% of 256 GB/s`) |
|---|---|---:|---:|
| `head` (Tekken 262k LM head) | `262,144 x 3,072` | `3,607.4 us` | **`237.2 GB/s` (`92.7%`)** |
| `gdp_proj` (Gated DeltaProduct) | `18,528 x 3,072` | `263.1 us` | **`229.8 GB/s` (`89.8%`)** |
| `dense_down` / `dense_up` | `3,072 x 12,288` / `12,288 x 3,072` | `177.5` / `177.9 us` | **`226.0` / `225.5 GB/s` (`88.3%`)** |
| `latent_down` / `idx_q_b` (narrow-row `rows=1`) | `768 x 3,072` / `512 x 3,072` | `13.5` / `9.6 us` | **`185.1` / `174.2 GB/s`** |

Full raw JSON summaries and parity logs are tracked in [`docs/assets/generated/`](docs/assets/generated/) and analysed in [`docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md`](docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md) and [`docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md`](docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md).

---

## Clean-Room Provenance & AI-Led Development

- **Strict clean-room boundary:** Strigid was engineered under an uncompromising clean-room rule. No proprietary or closed-source inference binaries, container images, or model archives (such as Peonist `halogen-flash-server` or `.hgn` files) were ever inspected, disassembled, decompiled, or referenced. Every architectural mechanism and HIP kernel derives solely from public model specifications (`params.json` / GGUF schemas), AMD RDNA 3.5 (`gfx1151`) ISA/ROCm documentation, MIT open-source code (`gufo-org/gufo` `v0.44.0`, `stable-diffusion.cpp`), and black-box client-clock benchmarks.
- **AI-led engineering attribution:**
  - **Led by Google Gemini** (via Antigravity) — end-to-end architecture, single-file Trunk+MTP loader, `gfx1151` Wave32 HIP kernels, 4-tier speculative decoding, unified-memory multimodal co-residency, verification tooling, and an independent **`Gemini Neon (Extra-High)`** roofline & speculative-runtime audit (`v0.3.0`).
  - **Assisted by xAI Grok** — 13-item codebase safety, exception-handling, and VGPR register-pressure review (`v0.3.1`) plus external reproducibility audit.

---

## Quick Start (`128 GB` Strix Halo + Linux + Podman)

See the [**Strix Halo Build & Benchmark Guide**](docs/strix-halo-build-and-benchmark-guide.md) for complete BIOS UMA (`<= 2 GB`), Linux `120 GiB` GTT (`ttm.pages_limit=31457280 amd_iommu=off`), Hugging Face weight download + `MXFP4-Q8_0-MTP` conversion, `.sngram` corpus building, and hardened systemd Quadlet setup.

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
  llm --model /models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0-MTP.gguf \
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
| [`docs/strix-halo-build-and-benchmark-guide.md`](docs/strix-halo-build-and-benchmark-guide.md) | Step-by-step BIOS/kernel `120 GiB` GTT setup, Hugging Face weight staging (`MXFP4-Q8_0-MTP` & Unsloth `UD-Q4_K_XL`), `.sngram` builder, and Quadlet deployment |
| [`docs/architecture-and-roadmap.md`](docs/architecture-and-roadmap.md) | Clean-room architecture, `gfx1151` HIP kernel optimisations, 4-tier speculative decoding, and `StrigidMemoryArbiter` design |
| [`docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md`](docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md) | Controlled `v0.3.1 → v0.4.0` before-and-after evaluation (`+8.5% – +10.9%` cold prefill, `+7.1%` `conc=2` to `101.3 tok/s`, `+5.1%` sampled code, `4/4` byte-exact greedy parity) |
| [`docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md`](docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md) | Full `v0.3.0` / `v0.3.1` Strix Halo benchmark report, `strigid-gemv-bench` kernel timings, and greedy parity tables |
| [`docs/2026-12-20-strigid-v02-gfx1151-benchmark-results.md`](docs/2026-12-20-strigid-v02-gfx1151-benchmark-results.md) | Initial `v0.1` -> `v0.2` bring-up and speculative lookup ablation |
| [`deploy/strix-halo/`](deploy/strix-halo/) | Multi-stage `gfx1151` [`Containerfile`](deploy/strix-halo/Containerfile) and hardened Podman Quadlet / socket-proxy / `MiniMax-H3-Image` sidecar templates |
| [`tools/`](tools/) & [`tests/`](tests/) | Offline `.sngram` Misra-Gries builder, GGUF Tekken tokenizer CLI, 6-gate HTTP verifier, and standalone C++20 unit test suite |
| [`engine/`](engine/) | Clean-room MIT fork of [`gufo-org/gufo`](https://github.com/gufo-org/gufo) `v0.44.0` (`C++20/HIP` + `Rust`) |
| [`LICENSE`](LICENSE) | MIT License (`gufo` contributors & `Strigid` contributors) |
