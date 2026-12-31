# Strigid

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Target: AMD Strix Halo gfx1151](https://img.shields.io/badge/AMD_Strix_Halo-gfx1151_(Radeon_8060S)-ED1C24.svg)](docs/strix-halo-build-and-benchmark-guide.md)
[![Runtime: ROCm 10.1 HIP + Rust](https://img.shields.io/badge/ROCm_10.1-C%2B%2B20_%2F_HIP_%2B_Rust-444444.svg)](docs/architecture-and-roadmap.md)
[![Release: v0.8.0](https://img.shields.io/badge/Release-v0.8.0-2ea44f.svg)](https://github.com/strigid-ai/strigid/releases)

Run **Mistral 5 Nano 95B** at **141+ tok/s** (**227–241 tok/s** on code edits) on a 128 GB AMD Strix Halo system with an OpenAI-compatible API, native vision, and optional co-resident image generation.

**141.3–241.4 tok/s** single-stream greedy (**243.7** max) · **229.4 tok/s** across 8 concurrent users (**254.7 tok/s** sustained decode) · **262k context** at **2,835 tok/s** prefill · **0.16–1.23 s** (`224²`–`1024²`) vision TTFT

[**Quick Start →**](#quick-start) · [Spec Sheet](#spec-sheet) · [Benchmarks](#benchmarks) · [Architecture](docs/architecture-and-roadmap.md) · [Changelog](CHANGELOG.md)

---

## Why Strigid

- **Fast single-user and coding-agent responses:** Streams code and tool calls at **141.3–156.6 tok/s**, full-file and line-numbered / JSON-tool code edits at **226.8–241.4 tok/s** via `PromptViews` 15-token context copies, and sustained reasoning at **112.5 tok/s** (**76.9 tok/s** pure autoregressive with speculation off).
- **8 concurrent users out of the box:** Serves **8 simultaneous 262k-context sessions** at **229.4 tok/s** greedy and **207.1 tok/s** sampled aggregate HTTP throughput (**254.7 / 228.7 tok/s** sustained decode; **291.1 tok/s** 16-session GPU batch) with **50.1 GiB** of unified RAM still free after page-pool warmup.
- **262k context and sub-second agent loops:** Cold prompts prefill at **2,657–2,835 tok/s** out to 100k+ tokens, while a demotion-safe 16 GiB RAM prompt cache keeps 38k-token coding-agent turn TTFT at **0.68 s** (**0.92 s** non-thinking tool turn, **30/30** schema-valid JSON, **80/80** multi-turn tool calls at **0.44 s** median), and `reasoning_effort: "none"` enforces **0 reasoning tokens** for auxiliary calls.
- **Native vision and co-resident image generation on one port:** RDNA 3.5 WMMA ViT vision handles images in **0.16–1.23 s** (`224×224` to `1024×1024`), and an optional memory-arbitrated MiniMax-H3-Image sidecar serves `/v1/images/{generations,edits}` without unloading the 95B LLM (**0.30 s** chat resume).
- **MIT open source:** Clean-room C++20/HIP and Rust engine built on [Gufo](https://github.com/gufo-org/gufo), bundled with streaming GGUF quantization (Linux & Windows MSVC), 11 GPU parity oracles, and reproducible Podman builds.

<a id="spec-sheet"></a>
<p align="center">
  <img src="docs/assets/images/strigid-spec-sheet.png" alt="Strigid v0.8.0 Spec Sheet — Mistral 5 Nano 95B on AMD Strix Halo" width="540">
</p>

---

## Quick Start

**Prerequisites:** 128 GB AMD Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S with 120 GiB Linux GTT enabled), Linux, and Podman (ROCm 10.1 is fetched automatically during the container build).

1. **Stage weights:** Download Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`), convert to the mixed-dense Aggressive IQ4_NL checkpoint (or full Q8_0), and place the `mmproj` vision file under `/models/nemochonk-nano-95b-a7b` using the [Strix Halo Build & Weight Staging Guide](docs/strix-halo-build-and-benchmark-guide.md).

2. **Build and run the server:**

```bash
git clone https://github.com/strigid-ai/strigid.git
cd strigid

sudo podman build --network=host --memory=32g \
  -t localhost/strigid:active \
  -f deploy/strix-halo/Containerfile .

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
```

3. **Send a test chat completion:**

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nemochonk-nano-95b-a7b",
    "temperature": 0,
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Explain why Strix Halo suits 95B sparse MoE inference in two sentences."}]
  }'
```

**Production deployment:** Use the hardened systemd Podman Quadlet in [`deploy/strix-halo/strigid.container`](deploy/strix-halo/strigid.container) for Bearer token auth, isolated networking, and optional co-resident MiniMax-H3-Image serving.

![Strigid v0.8.0 — AMD Strix Halo (gfx1151) Inference Engine Infographic](docs/assets/images/strigid-infographic.png)

---

## Benchmarks

End-to-end streaming HTTP throughput measured on an AMD Ryzen AI Max+ 395 / Radeon 8060S (40 CUs, 128 GB unified LPDDR5X, 8 × 262k session slots) in counterbalanced **A/B/B/A** validation passes (`A1: v0.7.2 → B1: v0.8.0 → B2: v0.8.0 → A2: v0.7.2`, 4–6 matched full-budget trials/seeds per workload, identical deterministic prompts, clean-boot settled thermals) on identical Aggressive IQ4_NL mixed-dense weights (50.2 GiB GGUF + 3.1 GiB BF16 ViT + 128 MiB `.sngram`):

| Workload (Counterbalanced A/B/B/A Medians) | v0.7.2 | v0.8.0 | Delta & Notes |
|---|---:|---:|---|
| **Coding-agent copies** (numbered / JSON `write_file` / plain edit) | 153.6 / 150.7 / 228.5 tok/s | **241.4 / 226.8 / 240.1 tok/s** | **+57.2% / +50.6% / +5.1%** (`PromptViews` 15-tok copy; **134.6 tok/s** diff **+6.5%**, **100.5** 16k QA **+6.5%**) |
| **Single-stream greedy** (tool / code / think / prose) | 145.2 / 131.4 / 105.7 / 99.0 tok/s | **156.6 / 141.3 / 112.5 / 104.6 tok/s** | **+5.7% to +7.8%** (100% matched lengths; **76.9 tok/s** pure AR **+3.9%**, **248.4 GB/s** `IQ4_NL` `LoadOnce`) |
| **Single-stream sampled** (coupled / `top_k+p` code / pure `top_p` / think) | 110.9 / 107.0 / 90.3 / 83.0 tok/s | **120.3 / 113.5 / 95.9 / 85.3 tok/s** | **+8.5% / +6.1% / +6.2% / +2.8%** (2-bit `top_p` bound + 2-stage MTP draft **1.53 ms**; **74.68%** MTP **+1.04 pp**) |
| **Concurrent sweep, greedy** (2 / 4 / 8 streams, `4/4` full budget) | 150.1 / 186.0 / 222.4 tok/s | **158.8 / 194.6 / 229.4 tok/s** | **+5.8% / +4.6% / +3.2%** (**254.7 tok/s** 8-stream decode; `1`-stream thinking-off **127.7** **+8.4%**; **231.7 / 291.1** 8-/16-sess batch **+7.5%**) |
| **Concurrent sweep, sampled** (8-stream `top_k+p` / pure `top_p`, `6/6` seeds) | 203.7 / 196.8 tok/s | **207.1 / 199.7 tok/s** | **+1.7% / +1.5%** (**+2.2% / +2.0%** paired seed medians; **228.7 / 220.2 tok/s** decode; 2-/4-stream **+7.0% / +3.6%**) |
| **Cold prefill & 38k agent** (8k / 32k / 100k · 32 matched turns) | 2,840 / 2,851 / 2,668 · 0.932 s | **2,835 / 2,831 / 2,657 · 0.916 s** | **-0.2% to -0.7%** (flat prefill) · **-1.7%** 38k agent turn (**0.68 s** TTFT, `32/32` token-matched) |

*Notes on baseline continuity, flat workloads, and memory:* `v0.7.2` (PR `#11`) enforced `0` reasoning tokens when `enable_thinking: false`, raising `v0.7.2`'s non-thinking baseline speeds above `v0.7.1` before `v0.8.0`'s gains above (thinking-on workloads such as `think-greedy` and default-effort `2/4/8`-stream sweeps match `v0.7.1` within `< 0.8%`). Cold `8k–100k` prefill (`-0.2%` to `-0.7%`) and incremental-prefill `38k` agent TTFT (`0.677 → 0.684 s`) are unchanged within run-to-run noise because `LoadOnce` targets single-use decode GEMVs rather than multi-row WMMA prefill tiles. At `8` sampled streams (`228.7 tok/s` sustained decode), LPDDR5X bandwidth saturation narrows the multi-seed wall gain to `+1.5%–1.7%` (`[-2.9%..+3.1%]` across 6 full-budget `3,200`-token seeds). WMMA ViT vision code is untouched (`0.157–0.172 s` at `224²`, `1.159–1.233 s` at `1024²`), structured gates pass **30/30** JSON and **80/80** tools (**0.44 s** median), and settled clean-boot free RAM is **50.09 GiB** (vs **50.12 GiB** on `v0.7.2`). Raw per-trial logs, scripts, and JSONs live in the [v0.8.0 Benchmark Report](docs/2026-12-31-strigid-v080-gfx1151-benchmark-results.md), [docs/assets/generated/v080_validation/](docs/assets/generated/v080_validation/), and [CHANGELOG.md](CHANGELOG.md).

### Quantization Accuracy — Q8_0 vs Aggressive IQ4_NL (Measured on v0.5.0)

Evaluated on v0.5.0 in pure trunk-only autoregressive mode (speculation off, full unscreened 262,144-vocab logits reduced in FP64 on GPU). Model weights are unchanged in v0.8.0, and all 11 v0.8.0 GPU parity oracles verify **0 differences** ([full PPL/KL report](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md)):

| Corpus (Chunks × Context, Scored Window) | Q8_0 PPL | Aggressive IQ4_NL PPL | ΔPPL | Mean KL (nats) | p99 KL (nats) | Top-1 Agreement |
|---|---:|---:|---:|---:|---:|---:|
| **WikiText-2 Test** (572 × 512 = 292,864 tok, ctx-warmed) | 6.6818 | **6.7271** | **+0.0453 (+0.68%)** | **0.0137** | **0.1105** | **94.67%** |
| **WikiText-2 Test** (572 × 512 = 292,864 tok, full-chunk) | 8.5572 | **8.6216** | **+0.0644 (+0.75%)** | **0.0154** | **0.1225** | **94.19%** |
| **Systems Code 32k** (64 × 512 = 32,768 tok, ctx-warmed) | 2.4534 | **2.4582** | **+0.0048 (+0.20%)** | **0.0134** | **0.1303** | **96.37%** |
| **Systems Code 32k** (64 × 512 = 32,768 tok, full-chunk) | 3.7594 | **3.7667** | **+0.0073 (+0.20%)** | **0.0165** | **0.1446** | **95.57%** |

---

## Repository Map

| Path | Description |
|---|---|
| [`CHANGELOG.md`](CHANGELOG.md) | Per-version summary of releases and benchmark milestones (`v0.1.0` through `v0.8.0`) |
| [`docs/strix-halo-build-and-benchmark-guide.md`](docs/strix-halo-build-and-benchmark-guide.md) | BIOS/kernel 120 GiB GTT setup, weight download and quantization, `.sngram` builder, and Quadlet setup |
| [`docs/architecture-and-roadmap.md`](docs/architecture-and-roadmap.md) | Clean-room provenance, HIP megakernel design, wave32 bandwidth tables, memory budget, and roadmap |
| [`docs/2026-12-31-strigid-v080-gfx1151-benchmark-results.md`](docs/2026-12-31-strigid-v080-gfx1151-benchmark-results.md) | Full v0.8.0 counterbalanced A/B/B/A validation report (`LoadOnce`, `top-p`/`top-k` `ScreenHead`, 2-stage MTP, `PromptViews`) |
| [`docs/2026-12-28-strigid-v071-gfx1151-benchmark-results.md`](docs/2026-12-28-strigid-v071-gfx1151-benchmark-results.md) | v0.7.1 counterbalanced A/B/B/A validation report (3-stage `ScreenHead`, 15-token copies, multi-seed sweeps) |
| [`docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md`](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md) | Paired pure-AR perplexity and full-vocabulary KL-divergence evaluation (Q8_0 vs Aggressive IQ4_NL) |
| [`docs/index.md`](docs/index.md) | Index of all architecture notes, historical benchmark reports (`v0.2`–`v0.8`), and generated JSON artifacts |
| [`deploy/strix-halo/`](deploy/strix-halo/) | Multi-stage Strix Halo `Containerfile`, systemd Podman Quadlet, and MiniMax-H3-Image sidecar templates |
| [`tools/`](tools/) & [`tests/`](tests/) | Streaming `BF16 → IQ4_NL/Q8_0` quantizer, `.sngram` builder, tokenizer CLI, HTTP verifier, and unit/oracle suites |
| [`engine/`](engine/) | MIT fork of [`gufo-org/gufo`](https://github.com/gufo-org/gufo) (`C++20/HIP` + `Rust`) |
| [`LICENSE`](LICENSE) | MIT License (`gufo` contributors and `Strigid` contributors) |

---

## Provenance & Attribution

Strigid was developed from scratch in a strict clean room (no proprietary binaries, containers, or closed archives were ever inspected) — led by **Google Gemini** (via Antigravity, including an independent Gemini Neon Extra-High kernel and roofline audit) and assisted by **xAI Grok** (safety and register-pressure review) on top of MIT-licensed [`gufo-org/gufo`](https://github.com/gufo-org/gufo). Etymology, clean-room rules, and full attribution live in [`docs/architecture-and-roadmap.md`](docs/architecture-and-roadmap.md#1-goal-clean-room-provenance--ai-led-attribution).
