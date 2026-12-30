# Strigid

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Target: AMD Strix Halo gfx1151](https://img.shields.io/badge/AMD_Strix_Halo-gfx1151_(Radeon_8060S)-ED1C24.svg)](docs/strix-halo-build-and-benchmark-guide.md)
[![Runtime: ROCm 10.1 HIP + Rust](https://img.shields.io/badge/ROCm_10.1-C%2B%2B20_%2F_HIP_%2B_Rust-444444.svg)](docs/architecture-and-roadmap.md)
[![Release: v0.7.2](https://img.shields.io/badge/Release-v0.7.2-2ea44f.svg)](https://github.com/strigid-ai/strigid/releases)

Run **Mistral 5 Nano 95B** at **122+ tok/s** (**166.8 tok/s** on code edits) on a 128 GB AMD Strix Halo system with an OpenAI-compatible API, native vision, and optional co-resident image generation.

**122.8–166.8 tok/s** single-stream greedy (**170.4** max) · **221.1 tok/s** across 8 concurrent users (**246.1 tok/s** sustained decode) · **262k context** at **2,852 tok/s** prefill · **0.16 s** (224×224) to **1.16 s** (1024×1024) vision TTFT

[**Quick Start →**](#quick-start) · [Benchmarks](#benchmarks) · [Architecture](docs/architecture-and-roadmap.md) · [Changelog](CHANGELOG.md)

---

## Why Strigid

- **Fast single-user responses:** Streams code, tool calls, and code edits at **122.8–166.8 tok/s** (**105.7 tok/s** on sustained reasoning; **74.0 tok/s** pure autoregressive with speculation off).
- **8 concurrent users out of the box:** Serves **8 simultaneous 262k-context sessions** at **221.1 tok/s** greedy and **202.2 tok/s** sampled aggregate HTTP throughput (**246.1 / 222.9 tok/s** sustained decode) with **50.4 GiB** of unified RAM still free after page-pool warmup.
- **262k context and sub-second agent loops:** Cold prompts prefill at **2,656–2,852 tok/s** out to 100k+ tokens, while a demotion-safe 16 GiB RAM prompt cache keeps 38k-token coding-agent turn TTFT at **0.66 s** (**1.55 s** matched-length turn, **30/30** schema-valid JSON, **80/80** multi-turn tool calls), and `reasoning_effort: "none"` enforces **0 reasoning tokens** for fast auxiliary calls (titles, compaction, summaries).
- **Native vision and co-resident image generation on one port:** RDNA 3.5 WMMA ViT vision handles images in **0.16–1.16 s**, and an optional memory-arbitrated MiniMax-H3-Image sidecar serves `/v1/images/{generations,edits}` without unloading the 95B LLM (**0.30 s** chat resume).
- **MIT open source:** Clean-room C++20/HIP and Rust engine built on [Gufo](https://github.com/gufo-org/gufo), bundled with streaming GGUF quantization, 10 GPU parity oracles, and reproducible Podman builds.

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

![Strigid v0.7.2 — AMD Strix Halo (gfx1151) Inference Engine Infographic](docs/assets/images/strigid-infographic.png)

---

## Benchmarks

End-to-end streaming HTTP throughput measured on an AMD Ryzen AI Max+ 395 / Radeon 8060S (40 CUs, 128 GB unified LPDDR5X, 8 × 262k session slots) in a counterbalanced **A/B/B/A** validation pass (`A1: v0.7.0 → B1: v0.7.1 → B2: v0.7.1 → A2: v0.7.0`, 4–7 matched full-budget trials/seeds per workload, identical deterministic prompts, clean-boot settled thermals) on identical Aggressive IQ4_NL mixed-dense weights (50.2 GiB GGUF + 3.1 GiB BF16 ViT + 128 MiB `.sngram`):

| Workload (Counterbalanced A/B/B/A Medians) | v0.7.0 | v0.7.1 | Delta & Notes |
|---|---:|---:|---|
| **Code edits & 16k analysis** (full-file / diff / 16k QA) | 157.1 / 114.6 / 91.8 tok/s | **166.8 / 116.5 / 96.0 tok/s** | **+6.2% / +1.6% / +4.5%** (170.4 max edit via 15-tok copy; **+7.4%** on 874-tok math probe) |
| **Single-stream greedy** (tool / code / think / prose) | 129.8 / 121.6 / 103.2 / 93.9 tok/s | **130.3 / 122.8 / 105.7 / 95.5 tok/s** | **+0.4% to +2.5%** (100% matched reply lengths; **74.0 tok/s** pure AR, **32.9** cand/row) |
| **Single-stream sampled** (code / think / prose) | 101.7 / 81.5 / 80.3 tok/s | **102.4 / 84.5 / 77.1 tok/s** | **+3.8%** `think-sampled`, flat `code`/`edit`/`tool`, **-3.9%** `prose`; **75.07%** MTP acc (**+1.55 pp**) |
| **Concurrent sweep, greedy** (1 / 2 / 4 / 8 streams, full budget) | 110.0 / 147.2 / 186.7 / 220.9 tok/s | **112.0 / 147.7 / 186.9 / 221.1 tok/s** | **+1.8% / +0.3% / +0.1% / +0.1%** (**246.1 tok/s** 8-stream decode; **+4.1%** 8-sess `VerifyBatch` to **202.4**) |
| **Concurrent sweep, sampled** (1 / 2 / 4 / 8 streams, 4–7 seeds) | 96.7 / 130.0 / 168.8 / 200.6 tok/s | **99.8 / 131.6 / 170.3 / 202.2 tok/s** | **+3.2% / +1.3% / +0.9% / +0.8%** (**222.9 tok/s** 8-stream decode across 7 full-budget seeds) |
| **Cold prefill & 38k agent** (8k / 32k / 100k · 32 warm turns) | 2,868 / 2,867 / 2,677 · 1.59 s | **2,852 / 2,842 / 2,656 · 1.55 s** | **-0.6% to -0.9%** (preserves full 20-WGP prefill) · **-2.7%** matched-length turn (**0.66 s** TTFT) |

*Notes on flat workloads, variance, and memory:* Under counterbalanced A/B/B/A reruns with matched prompts and seeds, `edit-sampled` (`134.5 → 134.6 tok/s`), `toolcall-sampled` (`98.9 → 99.6 tok/s`), matched-length `toolcall-greedy` (`129.8 → 130.3 tok/s`, `+0.4%`; `+1.8%` on fixed-cap trials), 2–8 stream HTTP sweeps (`+0.1%` to `+1.3%`, bandwidth-saturated around `~221 tok/s` greedy / `~202 tok/s` sampled), and `8k–100k` cold prefill (`-0.6%` to `-0.9%`, keeping all 20 WGPs active on `idx_side_` when decode's `side_` is masked to 16 WGPs) sit within run-to-run spread, while `prose-sampled` dipped `-3.9%` (`80.3 → 77.1 tok/s`). 8- and 16-session GPU `DecodeBatch` reach `215.8` and `270.9 tok/s` (`0` diffs), uncached WMMA ViT vision TTFT is unchanged (`0.157 / 0.407 / 1.159 / 2.864 s` at `224² / 640×480 / 1024² / 1540²`), structured gates pass **30/30** JSON and **80/80** tools (`0.46 s` median), and settled clean-boot free RAM is **50.40 GiB** (`+17 MiB` for 3-stage `ScreenHead`). Raw per-trial logs, scripts, and JSONs live in the [v0.7.1 Benchmark Report](docs/2026-12-28-strigid-v071-gfx1151-benchmark-results.md), [docs/assets/generated/v071_validation/](docs/assets/generated/v071_validation/), and [CHANGELOG.md](CHANGELOG.md).

### Quantization Accuracy — Q8_0 vs Aggressive IQ4_NL (Measured on v0.5.0)

Evaluated on v0.5.0 in pure trunk-only autoregressive mode (speculation off, full unscreened 262,144-vocab logits reduced in FP64 on GPU). Model weights are unchanged in v0.7.1, and all 10 v0.7.1 GPU parity oracles verify **0 differences** ([full PPL/KL report](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md)):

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
| [`CHANGELOG.md`](CHANGELOG.md) | Per-version summary of releases and benchmark milestones (`v0.1.0` through `v0.7.2`) |
| [`docs/strix-halo-build-and-benchmark-guide.md`](docs/strix-halo-build-and-benchmark-guide.md) | BIOS/kernel 120 GiB GTT setup, weight download and quantization, `.sngram` builder, and Quadlet setup |
| [`docs/architecture-and-roadmap.md`](docs/architecture-and-roadmap.md) | Clean-room provenance, HIP megakernel design, wave32 bandwidth tables, memory budget, and roadmap |
| [`docs/2026-12-28-strigid-v071-gfx1151-benchmark-results.md`](docs/2026-12-28-strigid-v071-gfx1151-benchmark-results.md) | Full v0.7.1 counterbalanced A/B/B/A validation report (3-stage `ScreenHead`, 15-token copies, multi-seed sweeps) |
| [`docs/2026-12-27-strigid-v070-gfx1151-benchmark-results.md`](docs/2026-12-27-strigid-v070-gfx1151-benchmark-results.md) | v0.7.0 benchmark report, clean-boot `PagePool::Warm` memory audit, and 4-resolution WMMA ViT timings |
| [`docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md`](docs/2026-12-24-strigid-v050-ppl-kl-evaluation.md) | Paired pure-AR perplexity and full-vocabulary KL-divergence evaluation (Q8_0 vs Aggressive IQ4_NL) |
| [`docs/index.md`](docs/index.md) | Index of all architecture notes, historical benchmark reports (`v0.2`–`v0.7`), and generated JSON artifacts |
| [`deploy/strix-halo/`](deploy/strix-halo/) | Multi-stage Strix Halo `Containerfile`, systemd Podman Quadlet, and MiniMax-H3-Image sidecar templates |
| [`tools/`](tools/) & [`tests/`](tests/) | Streaming `BF16 → IQ4_NL` quantizer, `.sngram` builder, tokenizer CLI, HTTP verifier, and unit/oracle suites |
| [`engine/`](engine/) | MIT fork of [`gufo-org/gufo`](https://github.com/gufo-org/gufo) (`C++20/HIP` + `Rust`) |
| [`LICENSE`](LICENSE) | MIT License (`gufo` contributors and `Strigid` contributors) |

---

## Provenance & Attribution

Strigid was developed from scratch in a strict clean room (no proprietary binaries, containers, or closed archives were ever inspected) — led by **Google Gemini** (via Antigravity, including an independent Gemini Neon Extra-High kernel and roofline audit) and assisted by **xAI Grok** (safety and register-pressure review) on top of MIT-licensed [`gufo-org/gufo`](https://github.com/gufo-org/gufo). Etymology, clean-room rules, and full attribution live in [`docs/architecture-and-roadmap.md`](docs/architecture-and-roadmap.md#1-goal-clean-room-provenance--ai-led-attribution).
