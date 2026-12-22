# strigid — docs

Map of content for **Strigid** (from *Strigidae*, the true-owl family uniting *Strix* and *Gufo*), a clean-room MIT inference engine for **AMD Strix Halo** (`gfx1151`, Ryzen AI Max+ 395 / Radeon 8060S, 128 GB unified LPDDR5X) built on [`gufo-org/gufo`](https://github.com/gufo-org/gufo) `v0.44.0` and purpose-optimised for **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B`) with native 30-layer ViT + cached relay vision and unified-memory-arbitrated **MiniMax-H3-Image** generation/editing hand-off.

Strigid's clean-room architecture, `gfx1151` HIP kernel optimisations, stacked speculative decoding, and multimodal co-residency were **led by Google Gemini** (Antigravity — Gemini Carbon & Gemini Neon `XHigh`) and **assisted by xAI Grok**.

## Design, build guides & evaluation results
- [Architecture, Clean-Room Provenance, Multimodal Stack & Roadmap](architecture-and-roadmap.md) — Clean-room engineering boundary and AI-led attribution (Gemini + Grok), `NemoChonk-Nano-95B-A7B` (`gufo v0.44.0`) `gfx1151` architecture & 128 GB unified-memory budget, single-file combined `MXFP4+MTP` loader, constant-time Bearer auth, wildcard model routing, answer-room thinking guard, zero-copy `131k+` prompt lookup + `.sngram` `mmap` drafter, and two-stage `MiniMax-H3-Image` hand-off.
- [Strix Halo Staging, Container Build & Benchmark Guide](strix-halo-build-and-benchmark-guide.md) — Weight staging layout on `/models`, pinned Nix + ROCm 10.1 `localhost/strigid:active` Podman build, `.sngram` continuation-table generation, systemd Quadlet deployment, and `strigid-verify-suite.py` verification procedure.
- [2026-12-21 Strigid 0.3.0 & 0.3.1 + NemoChonk-Nano-95B-A7B Audit & Evaluation Results (`gfx1151`)](2026-12-21-strigid-v03-gfx1151-benchmark-results.md) — Implementation and hardware verification of the `Gemini Neon (XHigh)` Ranks 1–9 optimisation suite (`v0.3.0`) plus the 13-item Grok review hardening & kernel polish suite (`v0.3.1`: `pm_lo`/`pm_hi` zero-array `MoeDownPairsDot`, zero-LDS `__shfl_xor` `GdpRecurFused`, pinned `MtpDraftStepBatch`, strict `<= 8`-row `GemvQ8<8>` batch ceiling, single-sync `CaptureScreenedSurvivors`, zero-sync `IndexerTopKFiltered`, OCP FP8 E4M3 DSA indexer, and post-118k-prefill proactive `MiniMax-H3-Image` cache relief).
- [2026-12-20 Strigid 0.2.0 + NemoChonk-Nano-95B-A7B Baseline Evaluation Results (`gfx1151`)](2026-12-20-strigid-v02-gfx1151-benchmark-results.md) — Initial 6-gate multimodal verification, `strigid-gemv-bench` Wave32 bandwidth measurements, full 5-suite black-box HTTP benchmarks, and `4/4` byte-identical greedy speculative parity results on 128 GB Strix Halo.

## Reference
Collected upstream model specifications (`params.json` and Hugging Face manifests) live in [`assets/reference/`](assets/reference/).

## Generated
Produced benchmark summaries and parity exports (`strigid-nemochonk-v031-summary.json`, `parity_v031_mtp.json`, `strigid-nemochonk-v03-summary.json`, `parity_v03_mtp.json`, `gemv_bench_v03.txt`, `strigid-nemochonk-v02-summary.json`, `strigid-nemochonk-m1-summary.json`, `strigid-nemochonk-m1-agent-v2-summary.json`, `parity_v02_mtp.json`, `parity_mtp.json`, `parity_off.json`, `gemv_bench_v02.txt`) live in [`assets/generated/`](assets/generated/).

## Images
Diagrams, infographics, and figures — including the [Strigid `v0.3.1` Overview Infographic](assets/images/strigid-infographic.png) — live in [`assets/images/`](assets/images/).
