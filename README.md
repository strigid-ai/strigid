# Strigid

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Target: AMD Strix Halo gfx1151](https://img.shields.io/badge/AMD_Strix_Halo-gfx1151_(Radeon_8060S)-ED1C24.svg)](docs/strix-halo-build-and-benchmark-guide.md)
[![Runtime: ROCm 10.1 HIP + Rust](https://img.shields.io/badge/ROCm_10.1-C%2B%2B20_%2F_HIP_%2B_Rust-444444.svg)](docs/architecture-and-roadmap.md)
[![Release: v0.5.0](https://img.shields.io/badge/Release-v0.5.0-2ea44f.svg)](https://github.com/strigid-ai/strigid/releases)

**Clean-room, roofline-optimised inference engine for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) on 128 GB AMD Strix Halo (`gfx1151`).**

![Strigid v0.4.0 — AMD Strix Halo (gfx1151) Inference Engine Infographic](docs/assets/images/strigid-infographic.png)

---

## TL;DR

- **What it is:** **Strigid** (from *Strigidae*, the true-owl family uniting AMD *Strix* Halo and *Gufo*) is an open-source (MIT) `C++20/HIP` + `Rust` inference server built on [`gufo-org/gufo`](https://github.com/gufo-org/gufo) `v0.44.0` for **128 GB AMD Strix Halo** systems (Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 40 CUs, `256 GB/s` unified LPDDR5X). It was built from scratch in a strict clean room — **led by Google Gemini** (Antigravity + an independent `Gemini Neon (Extra-High)` kernel & roofline audit) and **assisted by xAI Grok** (`v0.3.1` safety, exception-handling, and VGPR register-pressure review).
- **What it achieves with Mistral 5 Nano (`95.2B` total / `6.7B` active, native `MXFP4` 512-expert + surgical `IQ4_NL` / `Q8_0` mixed-dense in `v0.5.0`):**
  - **`89.5 – 103.6 tok/s`** single-stream greedy decode on deterministic math, code, logic, JSON, and DAG probes (**`+16.9%` to `+33.6%`** over `Q8_0`-dense; **`1,050+ tok/s`** post-TTFT burst on structured JSON; **`54.22%`** MTP draft acceptance across `35,253` drafted tokens).
  - **`98.9 – 100.3 tok/s`** median (**`100.8 – 104.6 tok/s`** peak) on thinking + localized code-edit turns; **`84.2 tok/s`** (`86.5` pk) on greedy tool calls; **`75.1 tok/s`** (`80.1` pk) on sampled code (`T=1.0, top_p=0.95, top_k=20`); **`73.8 – 77.7 tok/s`** (`83.6` pk) on sustained reasoning and code generation (**`+16.3%` to `+21.1%`** across every `llm-ab-bench` workload vs `v0.4.0` `Q8_0`-dense, with **`55.0 GiB`** steady-state `MemAvailable` free).
  - **`111.7 tok/s`** (`2` concurrent streams) and **`122.7 tok/s`** (`4` concurrent streams across `4 x 262,144` context slots, **`+13.2%`** over `v0.4.0`).
  - **`2,442 tok/s`** (`8k`), **`2,328 tok/s`** (`32k`), and **`2,166 tok/s`** (`100k`) cold prefill (`4096`-token `MoeRegW` 96-row tile saturation + custom RDNA 3.5 `IQ4_NL` WMMA `GemmQ8`), **`0.79 s`** warm TTFT across `38k`-token coding-agent loops, **`30/30`** schema-valid JSON responses, and **`80/80`** multi-turn tool calls (`0.63 s` median).
  - **Multimodal on one port without model swapping:** **`0.39 – 0.51 s`** native 30-layer HIP ViT vision (`--mmproj`) *plus* optional co-resident **`MiniMax-H3-Image`** (`/v1/images/{generations,edits}`) while keeping the 95B LLM hot in memory (`>= 17.1 – 21.9 GiB` `MemAvailable` free; `0.29 s` immediate chat resume).
- **How it works:**
  1. **Roofline `gfx1151` Wave32 `IQ4_NL` + `Q8_0` + `MXFP4` HIP kernels:** Surgical mixed-dense quantization (`strigid-quantize-dense --preset aggressive`) converts large shared/dense FFN, GDP, MQA KV/output, and Trunk+MTP 262k LM head matrices directly from `BF16` to non-linear 4.5-bit `IQ4_NL` (halving LM-head GEMV latency from `3,581 µs` to **`2,010 µs`** and lifting single-row decode to an equivalent `325–426 GB/s` vs `Q8_0`) while preserving `token_embd`, 512-way routers, latent bottleneck projections, and DSA sparse-attention indexers in `Q8_0` and all 512 routed experts in native `MXFP4` (`v_perm_b32` unpack + ReLU²-ballot sparse MoE down-projection, zero-LDS `__shfl_xor` Gated DeltaProduct, and **OCP FP8 E4M3FN** `dsa.topk=2048` indexer cache).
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

![Strigid v0.3.1 → v0.4.0 Lossless Performance Gains Summary](docs/assets/images/strigid-v040-gains.png)

Measured end-to-end on client wall-clock over streaming HTTP on an AMD Ryzen AI Max+ 395 / Radeon 8060S (`40 CUs`, `128 GB` unified LPDDR5X / `120 GiB` dynamic GTT) comparing **`v0.5.0` `Aggressive IQ4_NL` mixed-dense** (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf`, `50.2 GiB`) against **`v0.4.0` full `Q8_0`-dense** (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0-MTP.gguf`, `51.4 GiB`) + **`mmproj-BF16`** (`3.1 GiB`) + **`nemochonk.sngram`** (`128 MiB`) across `4 x 262,144` context slots:

| Workload | `v0.4.0` (`Q8_0` Dense) | `v0.5.0` (`Aggressive IQ4_NL`) | `v0.4.0 → v0.5.0` Gain & Notes |
|---|---:|---:|---|
| **Deterministic probes** (`math` / `code` / `logic` / `JSON` / `DAG`) | `71.9 – 85.8 tok/s` | **`89.5 – 103.6 tok/s`** | **`+16.9% to +33.6%`**; `5/5` exact answers & valid DAG JSON |
| **Thinking decode — code edit** (`greedy` / `sampled`) | `89.3 – 90.1` (`104.1` pk) | **`98.9 – 100.3 tok/s`** (`104.6` pk) | **`+19.1% to +21.1%`** median over paired `Q8_0` control |
| **Thinking decode — tool call** (`greedy` / `sampled`) | `71.0 – 72.5` (`76.9` pk) | **`80.3 – 84.2 tok/s`** (`86.5` pk) | **`+17.4% to +18.6%`**; `80/80` valid multi-turn tool calls (`0.63 s` vs `0.71 s`) |
| **Thinking decode — code gen / reasoning** (`greedy`) | `63.4 – 65.5` (`69.8` pk) | **`73.8 – 77.7 tok/s`** (`83.6` pk) | **`+16.5% to +18.9%`**; **`54.22%`** MTP draft acceptance (`19,115 / 35,253`) |
| **Sampled decode — code / prose** (`T=1.0, top_p=0.95, top_k=20`) | `54.8 – 63.7` (`65.9` pk) | **`63.1 – 75.1 tok/s`** (`80.1` pk) | **`+17.2% to +17.9%`**; batched GPU `TopRows` (`640 B` D2H) |
| **Multi-stream concurrency** (`2` / `4` streams) | `101.3` / `108.4 tok/s` | **`111.7` / `122.7 tok/s`** | **`+13.2%` @ `conc=4`**; `55.0 GiB` steady-state `MemAvailable` (`+2.8 – 4.3 GiB`) |
| **Cold prefill** (`~8k` / `~32k` / `~100k` tokens) | `2,379` / `2,328` / `2,166` | **`2,442` / `2,328` / `2,166 tok/s`** | `4096`-tok `MoeRegW` 96-row tile + RDNA 3.5 `IQ4_NL` WMMA `GemmQ8` |
| **Structured JSON, ViT vision & co-resident `MiniMax-H3-Image`** | `30/30` · `0.39 – 0.48 s` | **`30/30` JSON · `0.51 s` ViT** | `>= 17.1 – 21.9 GiB` free during `1024x1024` image gen; `0.29 s` chat resume |

### `gfx1151` Wave32 Kernel Bandwidth (`strigid-gemv-bench --compare 1 3`)

| Projection | Matrix Shape (`n x k`) | `Q8_0` (`rows=3`) | `IQ4_NL` (`rows=3`) | `Q8_0 → IQ4_NL` Speedup (`rows=1` / `rows=3`) |
|---|---|---:|---:|---:|
| `head` (Tekken 262k LM head, Trunk & MTP) | `262,144 x 3,072` | `3,581.3 us` (`238.9 GB/s`) | **`2,010.2 us`** (`227.3 GB/s`) | **`1.86x` / `1.78x`** (`426.3 GB/s` `Q8_0`-equiv @ `rows=1`) |
| `gdp_proj_main` (Gated DeltaProduct main) | `18,432 x 3,072` | `261.2 us` (`230.2 GB/s`) | **`177.9 us`** (`180.5 GB/s`) | **`1.46x` / `1.47x`** (`324.9 GB/s` `Q8_0`-equiv @ `rows=1`) |
| `dense_down` / `dense_up` | `3,072 x 12,288` / `12,288 x 3,072` | `176.2` / `177.5 us` | **`105.6` / `123.3 us`** | **`1.59x – 1.43x` / `1.67x – 1.44x`** |
| `gdp_out` (L0-resident un-staged `k <= 1536` fast path) | `3,072 x 3,072` | `46.5 us` (`216.1 GB/s`) | **`31.8 us`** (`168.4 GB/s`) | **`1.44x` / `1.46x`** (`rows=3` `1,536`-wide `15.8 us`) |

Full raw JSON summaries and parity logs are tracked in [`docs/assets/generated/`](docs/assets/generated/) and analysed in [`docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md`](docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md), [`docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md`](docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md), and [`docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md`](docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md).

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
| [`docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md`](docs/2026-12-23-strigid-iq4nl-mixed-dense-benchmarks.md) | 3-arm `Q8_0` vs `Safe IQ4_NL` vs `Aggressive IQ4_NL` (`v0.5.0`) benchmark report (`+16.3% – +21.1%` median decode, `122.7 tok/s` `conc=4`, `54.22%` MTP acceptance) |
| [`docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md`](docs/2026-12-22-strigid-v04-gfx1151-benchmark-results.md) | Controlled `v0.3.1 → v0.4.0` before-and-after evaluation (`+8.5% – +10.9%` cold prefill, `+7.1%` `conc=2` to `101.3 tok/s`, `+5.1%` sampled code, `4/4` byte-exact greedy parity) |
| [`docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md`](docs/2026-12-21-strigid-v03-gfx1151-benchmark-results.md) | Full `v0.3.0` / `v0.3.1` Strix Halo benchmark report, `strigid-gemv-bench` kernel timings, and greedy parity tables |
| [`docs/2026-12-20-strigid-v02-gfx1151-benchmark-results.md`](docs/2026-12-20-strigid-v02-gfx1151-benchmark-results.md) | Initial `v0.1` -> `v0.2` bring-up and speculative lookup ablation |
| [`deploy/strix-halo/`](deploy/strix-halo/) | Multi-stage `gfx1151` [`Containerfile`](deploy/strix-halo/Containerfile) and hardened Podman Quadlet / socket-proxy / `MiniMax-H3-Image` sidecar templates |
| [`tools/`](tools/) & [`tests/`](tests/) | Offline `.sngram` Misra-Gries builder, GGUF Tekken tokenizer CLI, 6-gate HTTP verifier, and standalone C++20 unit test suite |
| [`engine/`](engine/) | Clean-room MIT fork of [`gufo-org/gufo`](https://github.com/gufo-org/gufo) `v0.44.0` (`C++20/HIP` + `Rust`) |
| [`LICENSE`](LICENSE) | MIT License (`gufo` contributors & `Strigid` contributors) |
