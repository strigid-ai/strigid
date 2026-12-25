# Strigid: Architecture, Clean-Room Provenance, Multimodal Stack & Roadmap

Date: 2026-12-25  
Target hardware: AMD Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 40 CUs, 128 GB LPDDR5X / 120 GiB GPU-addressable GTT, Linux 7.0, `amd_iommu=off`)  
License & base: MIT clean-room fork of [`gufo-org/gufo`](https://github.com/gufo-org/gufo) `v0.44.0` synchronized with `v0.45.0` `nemochonk_nano` kernels (`C++20/HIP` + `Rust`) under [`engine/`](../engine/)

---

## 1. Goal, Clean-Room Provenance & AI-Led Attribution

**Strigid** (named after *Strigidae*, the true-owl family uniting *Strix* and *Gufo*) is an open-source (MIT), clean-room inference engine purpose-built for running **Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview` and its non-preview successors) at roofline throughput on 128 GB AMD Strix Halo (`gfx1151`), while integrating **native 30-layer ViT vision** and **memory-arbitrated `MiniMax-H3-Image` generation/editing hand-off** behind a single authenticated OpenAI-compatible HTTP endpoint.

### Clean-Room Boundary
No proprietary or closed-source inference binary, container image, or model archive (such as Peonist `halogen-flash-server` or `.hgn` files) was ever inspected, disassembled, decompiled, string-dumped, or referenced at any point in Strigid's development. Every architectural and kernel decision derives exclusively from:
1. Public model specifications (`params.json`, GGUF headers, Hugging Face manifests),
2. MIT-licensed open-source software (`gufo-org/gufo` `v0.44.0`, `stable-diffusion.cpp`, ROCm 10.1 / `rocWMMA` headers),
3. Public AMD RDNA 3.5 (`gfx1151`) architecture documentation and black-box client-clock HTTP benchmarks.

### AI-Led Engineering Attribution
Strigid's development was **led by Google Gemini** (via Antigravity — primary design, C++20/HIP/Rust implementation, live hardware bring-up, plus an independent `Gemini Neon (XHigh)` kernel & roofline audit) and **assisted by xAI Grok** (`v0.3.1` codebase safety, exception-handling, and VGPR register-pressure review) under human direction.

---

## 2. Target Model Profile & `gufo v0.44.0` Baseline (`NemoChonk-Nano-95B-A7B`)

Inspection of [`mistralai__NemoChonk-Nano-95B-A7B-Preview__params.json`](assets/reference/mistralai__NemoChonk-Nano-95B-A7B-Preview__params.json) and upstream `gufo v0.44.0` (`engine/src/models/nemochonk_nano/`) establishes the hardware profile on `gfx1151`:

| Property | Upstream Specification (`params.json`) | `Strigid v0.6.0` Path on `gfx1151` |
|---|---|---|
| Total / active parameters | **95.2B total / ~6.7B active (`A7B`)** across **40 hybrid blocks (72 sublayers)** (`dim = 3072`, `vocab = 262144`) | Combined `MXFP4-IQ4NL-Aggressive-MTP.gguf` (`50.2 GiB`, surgical `IQ4_NL` GDP/shared/dense/output + `Q8_0` global-MQA/routers/latents/DSA/LM-head + native `MXFP4` experts) + `BF16` ViT (`3.1 GiB`) boots in **`~19.8–21.9 s`**. |
| MoE & residual topology | **512 routed experts (top-10, `mxfp4`, `expert_latent_dim = 768`, `squared_relu`) + 1 shared expert**, **3-stream wide residual** (`hyper_connection.count = 3`) | Dual-stream `QueueExperts` (`side_` + `idx_side_`) overlap + `v_perm_b32` MXFP4 unpack + 112-row work-stealing `MoeRegW` + `SwapHalves` `v_permlanex16` `IQ4_NL` WMMA + Wave32 `GemvQ8` (`244.5 GB/s` = `95.5%` on `Q8_0` LM head; `223.1 GB/s` on `IQ4_NL` `gdp_qkvg`). |
| Hybrid sequence mixer | **Gated DeltaProduct** (24 heads, `head_dim = 128`, `num_householder = 3`, `conv_kernel = 4`) interleaved with **FP8 DSA sparse MQA** (`n_heads = 16`, `n_kv_heads = 1`, `dsa.topk = 2048`, up to 1M context) | Single-launch `IQ4_NL`-fused `GdpMegaKernel` & 16-row `GdpBatchMega` (`18,432` `IQ4_NL` + `96` `Q8_0` `ab_w` + striped `IQ4_NL` `gdp_out`), zero-copy `GdpReplayRows` verification log (`-1.5 GB` VRAM), and **OCP FP8 E4M3FN (`1 B`)** DSA indexer (`2,570–2,723 tok/s` cold prefill out to `100k+`). |
| Speculative pipeline | Built-in **MTP head** (`nextn_predict_layers = 1`) | RaBitQ 1+2-bit rotated `ScreenHead` (`72.6 tok/s` pure-AR!) + `1,536`-dim MTP shortlist + calibrated `VerifyPlanner` / 16-row `BatchVerifyPlanner` + `MtpDraftLanes` + `CoupledSampling` + `GuidedForced` + `131k+` `StrigidSessionLookup` + `.sngram` (**`118.2–152.8 tok/s`** probes, **`134.5–155.4 tok/s`** code-edit, **`156.6 / 180.5–186.9 / 175.6 tok/s`** at `conc=2/4/8`, **`74.29%`** MTP acceptance). |
| Multimodal stack | Native **30-layer, 14px-patch ViT** (`dim = 1152`, `mmproj-BF16.gguf`) | Tier-1 native HIP ViT (**`0.14 s`** with `HostAllocations` pinned upload) + Tier-2 SHA-256 cached VLM relay + unified-memory-arbitrated `/v1/images/{generations,edits}` `MiniMax-H3-Image` hand-off (`20.0 GiB` free during post-118k `1024×1024` generation). |

### Steady-State Unified-Memory Budget (128 GB LPDDR5X / 120 GiB GTT)

- `NemoChonk-Nano-95B-A7B` (`MXFP4` experts + `Q8_0` dense + `Q8_0` MTP) + `BF16` ViT + `4 x 262,144` demand-mapped session slots: **`~62–66 GiB`**
- Elastic host-RAM component prompt cache (`--cache-ram-bytes 17179869184`): **`0–16 GiB`** (proactively trimmed on demand before co-resident diffusion jobs)
- **Steady-state `MemAvailable`:** **`~54–58 GiB`** free (`>= 17.1–21.9 GiB` free even at peak concurrent `1024x1024` `MiniMax-H3-Image` generation).

---

## 3. Enhancements Over Stock `gufo v0.44.0`

### 3.1 Constant-Time Bearer & `x-api-key` Authentication
- **Files:** [`api_auth.hpp`](../engine/src/serving/api/api_auth.hpp), [`api_auth.cpp`](../engine/src/serving/api/api_auth.cpp), [`api_routes.cpp`](../engine/src/serving/api/api_routes.cpp), [`mod.rs`](../engine/src/cli/dispatch/src/serve/mod.rs), [`serve_launch.cpp`](../engine/src/serving/launch/serve_launch.cpp).
- **Behaviour:** Loads keys via `--api-key-file` (or `STRIGID_API_KEY_FILE` / `HALOGEN_API_KEY_FILE` / `GUFO_API_KEY_FILE`), parsing both `KEY_*=secret` env files and line-delimited key lists. Fails closed on missing/empty files, leaves `OPTIONS` and `GET/HEAD` on `/`, `/health`, `/v1/health`, `/healthz`, `/ready`, `/v1/ready`, `/readyz`, `/metrics`, `/v1/metrics` (with or without `?query` parameters) probe-open, and enforces constant-time token comparison (`401 Unauthorized`) on all `/v1/*` and management routes.

### 3.2 Model-Name Wildcard Routing (`--accept-any-model`)
- **Files:** [`text.rs`](../engine/src/cli/dispatch/src/serve/text.rs), [`text_serve_launch.cpp`](../engine/src/serving/text/text_serve_launch.cpp), [`text_generation_backend.hpp`](../engine/src/serving/text/text_generation_backend.hpp).
- **Behaviour:** `--accept-any-model` (or `STRIGID_ACCEPT_ANY_MODEL=1`) lets a single resident `NemoChonk-Nano-95B-A7B` instance serve auxiliary agent/client model aliases without `404 model_not_found` errors.

### 3.3 Monotonic Answer-Room Thinking Guard & Effort Tuning
- **Files:** [`thinking_answer_room.hpp`](../engine/src/serving/text/thinking_answer_room.hpp), [`inference_backend.cpp`](../engine/src/serving/text/inference_backend.cpp), [`nemochonk_gufo_adapter.cpp`](../engine/src/models/nemochonk_nano/text/nemochonk_gufo_adapter.cpp).
- **Behaviour:** `--thinking-answer-room 1024` (or `STRIGID_THINKING_ANSWER_ROOM=1024`) smoothly and monotonically caps per-request reasoning tokens across `max_tokens in [1..32768]` so final answers and JSON tool-call payloads never truncate mid-thought (`6/6` `think` and `16/16` `200`-token coding-agent turns finish cleanly). `STRIGID_NEMOCHONK_MEDIUM_EFFORT=low` and `STRIGID_NEMOCHONK_DEFAULT_EFFORT=low` select NemoChonk's concise thinking tier unless `"high"` or `"xhigh"` is explicitly requested.

### 3.4 Stacked Full-Context Speculative Decoding (`StrigidSessionLookup` + `.sngram` + Grammar + Tree MTP)
- **Files:** [`strigid_speculative_lookup.hpp`](../engine/src/models/nemochonk_nano/strigid_speculative_lookup.hpp), [`strigid_speculative_lookup.cpp`](../engine/src/models/nemochonk_nano/strigid_speculative_lookup.cpp), [`nemochonk_speculative.hpp`](../engine/src/models/nemochonk_nano/nemochonk_speculative.hpp), [`nemochonk_speculative.cpp`](../engine/src/models/nemochonk_nano/nemochonk_speculative.cpp), [`nemochonk_runner.cpp`](../engine/src/models/nemochonk_nano/nemochonk_runner.cpp), [`strigid-ngram-build.cpp`](../tools/strigid-ngram-build.cpp), [`strigid-tokenize.cpp`](../tools/strigid-tokenize.cpp).
- **Behaviour:**
  - **Greedy `ScreenHead` & 2-step device-chained tree verification (`TryVerifyGreedyTree` + `MtpDraftTree2`):** Decouples `capture_logits` from `reasoning_budget` on greedy steps, chains MTP steps 0 and 1 on device without intermediate host sync, and dynamically picks between a 3-draft chain (`[a, d0, d1, d2]`) and 2-branch trees (`[a, d0, d1, d0_alt]` / `[a, d0, d1, d1_alt]`).
  - **Zero-GPU-cost grammar drafting (`DraftGrammarTokens`):** Deterministically drafts forced JSON-schema and tool-call framing tokens at 100% acceptance without running the GPU MTP block.
  - **Zero-copy `131k+` 3-gram hash lookup & 4-token code-edit resume (`StrigidSessionLookup`):** `65,536`-bucket x 4-way ring (`1 MiB/slot`) indexing the full prompt/output history in `O(1)` time with 4-token re-lock after localized code edits (`90.1 tok/s` median, `99.5–104.1 tok/s` peak).
  - **Per-length `[1..5]` Misra-Gries `.sngram` (`STRIGID_NGRAM_PATH`):** `128 MiB` (`4,194,304` buckets) read-only `mmap` table in unpinned OS page cache (`0` bytes pinned VRAM), also backwards-compatible with `.xngram` (`XNGM`) headers.

### 3.5 `gfx1151` HIP Kernel, Batching & FP8 DSA Optimisations (`v0.2` – `v0.3.1`)
- **Files:** [`nemochonk_kernels.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_kernels.hip), [`nemochonk_draft_head.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_draft_head.hip), [`nemochonk_head_screen.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_head_screen.hip), [`nemochonk_engine.cpp`](../engine/src/models/nemochonk_nano/nemochonk_engine.cpp).
- **Highlights:**
  - **40-CU narrow-row Wave32 `GemvQ8`:** Lifts `w.n <= 1536` (`latent_down` `n=768`, `idx_q_b` `n=512`) bandwidth from `124–166 GB/s` to **`174.2–185.4 GB/s`**, while large projections (`gdp_proj`, `head`) sustain **`224.1–237.2 GB/s`** (`0` ULP change).
  - **Register `v_perm_b32` MXFP4 unpack & zero-array `pm_lo`/`pm_hi` ReLU² ballot `MoeDownPairsDot`:** Eliminates constant-memory table loads, skips zero ReLU² halves independently (~44% fewer FMAs), and eliminates the 16-VGPR dynamically indexed `w[16]` array (`0` ULP change).
  - **Fused zero-LDS `__shfl_xor` `GdpRecurFused`:** Fuses `GdpPrep` (`beta`, `g`) into `GdpRecurKernel` (saving 24 kernel launches/pass) and replaces LDS reduction with a 3-step `__shfl_xor` (`4, 2, 1`) butterfly (`0` bytes LDS, `0` ULP across all 8 subgroup lanes).
  - **Antisymmetric two-row `SignScoresChunkTopPair`, pinned `MtpDraftStepBatch`, & `<= 8`-row `GemvQ8<8>` batch ceiling:** Scores 2 concurrent sessions against the `101 MB` 1-bit sign head in one DRAM read and caps `VerifyBatch` at `kSinglePassBatchRows = 8` (`98.75 tok/s` at `conc=2`, `106.56 tok/s` at `conc=4`).
  - **OCP FP8 E4M3FN (`1 B`) DSA Indexer Cache & Zero-Sync `IndexerTopKFiltered`:** Halves `100k` sparse-attention indexer bandwidth, saves `~2.1 GiB` unified RAM, and eliminates per-MQA-block host stream syncs (`1,998.4 tok/s` at `100k` prefill).
  - **Single-sync compact `ScreenHead` survivor sampling:** Copies only surviving `min_p` `(row, token_id, exact_logit)` triples (`~1–4 KiB` vs `4–16 MiB`) in one stream sync.

### 3.6 Two-Stage Memory-Arbitrated `MiniMax-H3-Image` Hand-Off & Vision Relay
- **Files:** [`strigid_multimodal_handoff.hpp`](../engine/src/serving/api/strigid_multimodal_handoff.hpp), [`strigid_multimodal_handoff.cpp`](../engine/src/serving/api/strigid_multimodal_handoff.cpp), [`api_routes.cpp`](../engine/src/serving/api/api_routes.cpp), [`component_text_cache.cpp`](../engine/src/serving/text/component_text_cache.cpp).
- **Behaviour:** Exposes authenticated `/v1/images/generations` and `/v1/images/edits` on the same port, proactively trims up to `16 GiB` of host-RAM prompt checkpoints (`RelieveHostPressure` -> `ReclaimState`) in `< 0.8 s` so cold `MiniMax-H3-Image` (`34 GiB` cold job + `16 GiB` cushion = `56 GiB` target, `40 GiB` hard floor) runs co-resident without unloading the 95B LLM, and arms warm residency state only after HTTP `200..299` completion. Includes a prompt-keyed, UTF-8 codepoint-safe SHA-256 LRU `StrigidVisionRelay` (`STRIGID_VISION_RELAY_URL`) for text-only GGUFs without `--mmproj`.

### 3.7 Surgical `IQ4_NL` Mixed-Dense RDNA 3.5 Kernels & Direct-From-`BF16` Converter (`v0.5.0`)
- **Files:** [`nemochonk_kernels.hpp`](../engine/src/models/nemochonk_nano/hip/nemochonk_kernels.hpp), [`nemochonk_kernels.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_kernels.hip), [`nemochonk_prefill.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_prefill.hip), [`nemochonk_weights.cpp`](../engine/src/models/nemochonk_nano/nemochonk_weights.cpp), [`nemochonk_engine.cpp`](../engine/src/models/nemochonk_nano/nemochonk_engine.cpp), [`strigid-quantize-dense.cpp`](../tools/strigid-quantize-dense.cpp).
- **Highlights:**
  - **Zero-interleave `RepackIq4NlKernel` + dual-`v_perm_b32` Wave32 `UnpackIq4Nl16`:** Repacks GGUF `IQ4_NL` (`18 B / 32` weights) into separate FP16 scales `d[]` and pre-swizzled `uint2` half-blocks with odd-256B row strides (`Iq4NlRowStride`) across all 16 LPDDR5X channels, expanding 16 signed Gaussian weights in registers with two `v_perm_b32` instructions per 4 elements and zero LDS tables (`1.76×–1.86×` faster Wave32 GEMV; half the WMMA `GemmQ8RegWKernel` weight-VGPR footprint).
  - **Short-`K` (`k <= 1536`) L0-resident `GemvQ8` fast path (`kStageX = false`):** Bypasses workgroup LDS staging barriers on `rows=3..4` verification passes for narrow-`K` matrices (`gdp_out` `[3072 × 1536]` and `latent_up` `[3072 × 768]`), cutting 3-row `gdp_out` `IQ4_NL` latency from `30.4 µs` to `15.8 µs` and `latent_up` `Q8_0` from `29.9 µs` to `14.4 µs`.
  - **Homogeneous concat projection tails (`gdp_tail1`/`gdp_tail2`, `mqa_idx_k`) & WMMA `GemmQ8`/`GemmQ8GdpConv` `IQ4_NL` tiles:** Splits 96-row `ssm_{alpha,beta}` into homogeneous `Q8_0` tails alongside `IQ4_NL` `gdp_proj` (`[18432 × 3072]`) while preserving the 8 global MQA layers, routers, `ColGemvQ8` sparse `ffn_down*`, `output` (`ScreenHead`), and `blk.40` MTP in `Q8_0`.
  - **Zero-double-quantization `strigid-quantize-dense`:** Streams directly from pristine `BF16` + `MXFP4` GGUFs (`--preset aggressive` / `--preset safe` / `--preset ultra`, `< 512 MiB` RSS) using FP16-rounded Lloyd-Max scale search.

### 3.8 Gufo `v0.45.0` Synchronization, `IQ4_NL` Megakernel Fusion & `SwapHalves` WMMA Prefill (`v0.6.0`)
- **Files:** [`nemochonk_head_screen.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_head_screen.hip), [`nemochonk_draft_head.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_draft_head.hip), [`nemochonk_mega_gdp.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_mega_gdp.hip), [`nemochonk_mega_batch.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_mega_batch.hip), [`nemochonk_mega_misc.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_mega_misc.hip), [`nemochonk_gdp_settle.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_gdp_settle.hip), [`nemochonk_gdp_prefill.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_gdp_prefill.hip), [`nemochonk_prefetch.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_prefetch.hip), [`nemochonk_coupled.cpp`](../engine/src/models/nemochonk_nano/nemochonk_coupled.cpp), [`nemochonk_prefill.hip`](../engine/src/models/nemochonk_nano/hip/nemochonk_prefill.hip).
- **Highlights:**
  - **RaBitQ 1+2-bit Walsh-Hadamard `ScreenHead` & `1,536`-dim MTP shortlist:** Eliminates `~348 MB`/step of full-head DRAM reads (`72.6 tok/s` pure-AR decode, `-250 MB` VRAM) and halves MTP sign-head reads (`1.77 ms` draft step).
  - **`IQ4_NL`-fused `GdpMegaKernel` & 16-row `GdpBatchMega` + zero-copy `GdpReplayRows` + `side_` `QueueExperts`:** Fuses `18,432` `IQ4_NL` `q|k|v|gate` rows + `96` `Q8_0` `alpha|beta` rows (`ab_w`) + striped `IQ4_NL` `gdp_out` in one launch (`19.30 ms` 3-row verify), removes `1.5 GB` `batch_snap_`, and overlaps MoE routing/latent projections on `side_`.
  - **Calibrated `VerifyPlanner` / 16-row `BatchVerifyPlanner` + `MtpDraftLanes` + `CoupledSampling` + sampled `GuidedForced`:** Raises MTP draft acceptance from `54.22%` to **`74.29%`**, lifts single-stream decode to **`118.2–155.4 tok/s`**, and scales `conc=2 / 4 / 8` to **`156.6 / 180.5–186.9 / 175.6 tok/s`** (`205.7 tok/s` sustained decode) across `8 × 262,144` demand-mapped slots.
  - **Half-wave `v_permlanex16` (`SwapHalves`) `IQ4_NL` WMMA & 112-row `MoeRegW`:** Halves per-WMMA `IQ4_NL` VALU unpack instructions, lifting `8k / 32k / 100k` cold prefill to **`2,723 / 2,669 / 2,570 tok/s`** (`+18.7%–21.7%` over `v0.5.0`, `+14.5%` faster than `Q8_0`).

---

## 4. Development Milestones

| Milestone | Scope | Result (`gfx1151`, 128 GB LPDDR5X) |
|---|---|---|
| **M1–M2 (`v0.1.0`)** | Clean-room `gufo v0.44.0` fork, single-file Trunk+MTP loader, constant-time auth, wildcard routing, answer-room cap, native 30-layer ViT, and `MiniMax-H3-Image` arbiter. | `26 s` boot, `30/30` JSON, `80/80` tool calls (`0.71 s` median), `0.47 s` ViT vision, `26.1 GiB` free during cold `1024x1024` `MiniMax-H3-Image` gen. |
| **M3–M4 (`v0.2.0`)** | 40-CU narrow-row Wave32 `GemvQ8`, zero-copy `131k+` `StrigidSessionLookup`, 4-token code-edit resume, `.sngram` `mmap` drafter, and 4-stream CPU drafting. | `4/4` byte-identical greedy parity (`83.3–85.9 tok/s`), `104.1 tok/s` peak `edit`, `105.2 tok/s` at `conc=4`, `2,093–2,228 tok/s` prefill. |
| **M5 (`v0.3.0`)** | `Gemini Neon (XHigh)` Ranks 1–9 audit suite (tree MTP under `reasoning_budget`, per-length Misra-Gries `.sngram`, grammar drafting, pinned ring, `v_perm_b32` MXFP4 + sparse ReLU² MoE, `SignScoresChunkTopPair`, `GdpRecurFused`, OCP FP8 E4M3 indexer, post-118k cache relief). | `85.3–88.4 tok/s` greedy parity (`2.23x`), `93.9–96.1 tok/s` `conc=2`, `105.1–108.0 tok/s` `conc=4`, `791 ms` cache trim + `21.7 GiB` free post-118k stress. |
| **M6 (`v0.3.1`)** | Grok 13-item review hardening + `gfx1151` register/batch polish (`pm_lo`/`pm_hi` zero-array `MoeDownPairsDot`, zero-LDS `__shfl_xor` `GdpRecur`, pinned `MtpDraftStepBatch`, strict `<= 8`-row batch ceiling, zero-sync `IndexerTopKFiltered`, multimodal/auth hardening). | **`83.0–89.8 tok/s` (`2.26x`)** byte-identical greedy parity, **`62.7` (`69.6` pk) `code`**, **`90.1` `edit`**, **`98.8 tok/s` `conc=2` (`+5.2%`)**, **`106.6 tok/s` `conc=4`**, **`1,998–2,134 tok/s` prefill**, **`0.39 s` ViT vision**. |
| **M7 (`v0.4.0`)** | `4096`-token `MoeRegW` 96-row prefill tile saturation (`0 B` extra memory), batched GPU `TopRows` 640-byte exact sampled compaction, generalized 8-seat `StrigidTreeTopo` hybrid tree with session-lookup Step-2 MTP short-circuit & `GemvQ8<8>` cliff gating, and fused `StoreMqaKvIdx` + MTP norm micro-kernels (`-66` launches/step). | **`2,379 / 2,328 / 2,166 tok/s`** cold `8k / 32k / 100k` prefill (**`+10.9% / +8.5% / +8.7%`**), **`101.3 tok/s` `conc=2` (`+7.1%`)**, **`72.5 tok/s` `toolcall-greedy` (`+5.5%`)**, **`63.7 tok/s` `code-sampled` (`+5.1%`)**, **`+4.0%–+5.1%`** across all `4/4` byte-identical greedy parity prompts (`92.5 tok/s` wall / `1,050 tok/s` JSON burst). |
| **M8 (`v0.5.0`)** | Surgical `IQ4_NL` + `Q8_0` + `MXFP4` mixed-dense RDNA 3.5 Wave32 `GemvQ8` & WMMA `GemmQ8` kernels, `k <= 1536` L0-resident un-staged GEMV fast path, homogeneous GDP/MQA split tails, and direct-from-`BF16` `strigid-quantize-dense` (`--preset aggressive`). | **`+16.3% – +21.1%`** median single-stream decode across all 10 `llm-ab-bench` workloads (**`71–100 tok/s`** medians, **`104.6 tok/s`** peak; **`89.5–103.6 tok/s`** deterministic probes), **`122.7 tok/s` `conc=4` (`+13.2%`)**, **`54.22%`** MTP draft acceptance (`+1.09 pp`), `30/30` JSON, `80/80` tools, `0.51 s` ViT vision, **`55.0 GiB`** free RAM. |
| **M9 (`v0.6.0`)** | Gufo `v0.45.0` Phase 1+2 synchronization fused with Strigid `Aggressive IQ4_NL`: RaBitQ 1+2-bit `ScreenHead`, `1,536`-dim MTP shortlist, `IQ4_NL` `GdpMegaKernel` & 16-row `GdpBatchMega`, zero-copy `GdpReplayRows` (`-1.5 GB` VRAM), `side_` `QueueExperts` overlap, `VerifyPlanner` / `BatchVerifyPlanner` + `MtpDraftLanes` + `CoupledSampling` + sampled `GuidedForced`, and `SwapHalves` `v_permlanex16` `IQ4_NL` WMMA + 112-row `MoeRegW` prefill. | **`72.6 tok/s` pure-AR**, **`118.2–152.8 tok/s`** deterministic probes (**`+25%–54%`**), **`155.4 tok/s`** `edit-greedy` (**`+86.5%`**), **`119.5 tok/s`** `toolcall-greedy` (**`+54.1%`**), **`98.4 tok/s`** `code-sampled` (**`+41.6%`**), **`156.6 / 180.5–186.9 / 175.6 tok/s`** (`205.7` decode) at `conc=2/4/8`, **`2,723 / 2,669 / 2,570 tok/s`** `8k/32k/100k` prefill (**`+18.7%–21.7%`**), **`74.29%`** MTP acceptance, **`0.14 s`** ViT, **`55.2 GiB`** free RAM (`8 × 262k` slots). |
