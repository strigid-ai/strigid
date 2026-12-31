# Strix Halo Staging, Container Build & Benchmark Guide (`gfx1151`)

Date: 2026-12-31  
Target hardware: AMD Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, Linux x86_64 with `/dev/kfd` and `/dev/dri`)

---

## 1. Host Prerequisites: BIOS UMA & `120 GiB` Linux GTT Pool

On a stock Linux install, `ttm.pages_limit` caps the dynamic GPU GTT pool at 50% of system RAM (`64 GiB`), which will fail to allocate `51.4 GiB` of model weights + `3.1 GiB` ViT + `4 x 262,144` KV/recurrent state. Configure your 128 GB Strix Halo host as follows:

1. **BIOS UMA Frame Buffer Size — keep small (`512 MB` – `2 GB`, e.g. `Auto` / `2G`):**
   Do **not** carve out 64–96 GB of static UMA VRAM in BIOS. Static UMA removes memory from Linux `/proc/meminfo`, starving Strigid's `16 GiB` host-RAM prompt cache (`--cache-ram-bytes`), unpinned OS page-cached `.sngram` table, and co-resident CPU-offloaded image encoders. Keeping BIOS UMA at `2 GiB` leaves ~124 GiB visible to Linux while allowing ROCm/HIP to allocate up to `120 GiB` dynamically via TTM/GTT.
2. **Kernel command line (`120 GiB` GTT + `amd_iommu=off`):**
   Create `/etc/default/grub.d/60-strix-halo.cfg` (Ubuntu/Debian) or add the equivalent parameters to your bootloader:
   ```bash
   # 31,457,280 x 4 KiB pages = 120 GiB dynamic GTT pool.
   # amd_iommu=off adds ~13-16% prefill throughput on gfx1151 (note: disables IOMMU and amdxdna NPU).
   echo 'GRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT ttm.pages_limit=31457280 amd_iommu=off"' \
     | sudo tee /etc/default/grub.d/60-strix-halo.cfg
   sudo update-grub
   sudo reboot
   ```
   After rebooting on Linux kernel `>= 6.14` (tested on `7.0`), verify the `120 GiB` (`128,849,018,880` bytes) GTT limit:
   ```bash
   cat /sys/class/drm/card*/device/mem_info_gtt_total   # expect: 128849018880
   cat /sys/module/ttm/parameters/pages_limit           # expect: 31457280
   ```
3. **6 GiB `MemAvailable` safety floor:** Keep `/proc/meminfo` `MemAvailable >= 6 GiB` at all times. Build container images with `--memory=32g` so compilation never crowds unified RAM (`strigid` leaves `~51–58 GiB` `MemAvailable` free in steady state, so `--memory=32g` builds run safely even alongside a live engine).

---

## 2. Downloading & Staging Model Weights (`/models`)

Create the staging directory:
```bash
sudo mkdir -p /models/nemochonk-nano-95b-a7b
sudo chown "$USER" /models/nemochonk-nano-95b-a7b
```

### 2.1 Option A (Recommended — `v0.8.0` `MXFP4-IQ4NL-Aggressive-MTP` or `MXFP4-Q8_0-MTP`)

Strigid `v0.8.0`'s recommended production configuration (`133.3–185.9 tok/s` deterministic probes (`194.2` max), `226.8–241.4 tok/s` code-edit (`243.7` max), `156.6 tok/s` `toolcall-greedy`, `141.3 tok/s` `code-greedy`, `194.6 tok/s` 4-stream / `229.4 tok/s` 8-stream concurrency (`254.7 tok/s` sustained decode; `231.7 / 291.1 tok/s` 8-/16-session GPU `DecodeBatch`), `2,831–2,835 tok/s` `8k–32k` prefill, `74.68%` MTP acceptance) uses **native `MXFP4` 512-expert weights + surgical `IQ4_NL` GDP/shared/dense/output + `Q8_0` global-MQA/routers/latents/DSA/LM-head** (`53.90 GB` / `50.20 GiB`), converted directly from [`Nu0p/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/Nu0p/NemoChonk-Nano-95B-A7B-Preview-GGUF) (derived from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)) using the bundled `/usr/local/bin/strigid-quantize-dense` tool — no external `llama.cpp` clone required:

1. **Download the native `MXFP4 + BF16 + MTP` master GGUF and 30-layer `BF16` ViT `mmproj`:**
   ```bash
   pip install -U "huggingface_hub[cli]"
   hf download Nu0p/NemoChonk-Nano-95B-A7B-Preview-GGUF \
     --revision 0d525ba91cf51a674ae7ee58d756006839d42fbb \
     NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf \
     mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
     SHA256SUMS LICENSE.md \
     --local-dir /models/nemochonk-nano-95b-a7b
   (cd /models/nemochonk-nano-95b-a7b && sha256sum -c SHA256SUMS)
   ```
   Expected upstream SHA-256 checksums:
   - `a033d2ac3eb7b4a82fd0a6ebc9f93af69e94db5f82da407a18b051b92af5b97b` — `NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf` (`59.90 GB`)
   - `ebee84979a8702cc1ae89ec99b68bd1e21ae43a39217625f34205e643f7a2872` — `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (`3.38 GB`)

2. **Build `localhost/strigid:active` (see §3), then run `strigid-quantize-dense --preset aggressive` (~60 s OpenMP streaming directly from `BF16`, zero double-quantization):**
   `strigid-quantize-dense` copies all 58 `MXFP4` routed-expert tensors and `F32` norm/gate tensors byte-for-byte, quantizes the 32 Gated DeltaProduct layers' `attn_{q,k,v,gate}` plus trunk `ffn_up`, `ffn_up_shexp`, and `attn_output` (`200` tensors, `86.4%` of active trunk dense traffic) directly from `BF16` to `IQ4_NL`, and keeps the 8 global MQA layers' `attn_{q,k,v}`, `96`-row `ssm_{alpha,beta}`, DSA indexers, latent projections, `ColGemvQ8` sparse `ffn_down*`, `token_embd`, `output` (`ScreenHead`), and `blk.40` MTP in `Q8_0` (`59.90 GB -> 53.90 GB` / `50.20 GiB`):
   ```bash
   sudo podman run --rm -v /models/nemochonk-nano-95b-a7b:/models \
     --entrypoint /usr/local/bin/strigid-quantize-dense localhost/strigid:active \
     --preset aggressive \
     --in /models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf \
     --out /models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf

   # Optional: remove the 59.9 GB BF16-dense master source file once verified:
   rm -f /models/nemochonk-nano-95b-a7b/NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf
   ```
   *(Variants: pass `--preset safe` to keep the 32 GDP `attn_{q,k,v}` projections in `Q8_0` as well (`50.97 GiB`), or pass `--preset q8` to quantize all dense/MTP/head projections directly from `BF16` to `Q8_0` while copying the native `MXFP4` experts byte-for-byte — the `v0.4.0` full 8-bit dense `NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0-MTP.gguf` (`51.39 GiB`). Prefer `--preset q8` over `llama-quantize ... Q8_0`, because current `llama-quantize` releases may re-quantize the `MXFP4` experts to `Q8_0` and cast small `F32` hyper-connection tensors to `F16`.)*

   On Windows, build `strigid-quantize-dense` with MSVC x64 (no container required):
   ```bat
   cl /nologo /O2 /std:c++20 /EHsc /openmp /Fe:strigid-quantize-dense.exe tools\strigid-quantize-dense.cpp
   strigid-quantize-dense.exe --preset q8 ^
     --in NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf ^
     --out NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0-MTP.gguf
   ```

| Final Staged File (`/models/nemochonk-nano-95b-a7b/`) | Size | Role |
|---|---:|---|
| `NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf` | 53.9 GB (`50.2 GiB`) | Single-file combined 40-block (72-sublayer) 95B-A7B trunk (`MXFP4` 512 routed experts top-10 + `IQ4_NL` GDP/shared/dense/output + `Q8_0` global-MQA/routers/latents/DSA/LM-head) **plus** embedded block-40 `Q8_0` MTP head (`nextn_predict_layers = 1`) |
| `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` | 3.4 GB (`3.1 GiB`) | Native 30-layer 14px-patch ViT vision encoder + projector (`BF16`) |
| `nemochonk.sngram` *(optional, see §3.1)* | 128 MiB | Unpinned OS-page-cached `.sngram` continuation table (`4,194,304` buckets, per-length `[1..5]` Misra-Gries builder; `STRIGID_NGRAM_PATH=/models/nemochonk.sngram`) |

> **Sibling `--mmproj` grafting:** When evaluating a fine-tuned `NemoChonk-Nano-95B-A7B` GGUF checkpoint that omits vision tensors without changing `embedding_length = 3072`, pass the stock `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` above via `--mmproj`.

### 2.2 Option B (Zero-Conversion Direct Download — Unsloth Split `UD-Q4_K_XL` + Sidecar MTP)

If you prefer not to run `llama-quantize`, Strigid also loads the split two-shard `UD-Q4_K_XL` GGUF + separate `Q8_0` MTP sidecar directly from [`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF):

```bash
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  --include "UD-Q4_K_XL/*" "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" "mmproj-BF16.gguf" \
  --local-dir /models/nemochonk-nano-95b-a7b
```
When serving Option B, replace `--model` and `--mmproj` with:
```text
--model /models/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
--mtp-model /models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
--mmproj /models/mmproj-BF16.gguf
```

### 2.3 Optional Co-Resident Image Generation Hand-Off (`MiniMax-H3-Image`)

To serve `POST /v1/images/generations` and `POST /v1/images/edits` on the same port without unloading the 95B LLM, stage `MiniMax-H3-Image` under `/models/minimax-h3-image/` for [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) `sd-server` (Vulkan RADV `gfx1151`, commit `f036d77` or newer; see [`deploy/strix-halo/strigid-image.service`](../deploy/strix-halo/strigid-image.service)):

| File (`/models/minimax-h3-image/`) | Source Repo | Size | SHA-256 |
|---|---|---:|---|
| `minimax_h3_image_pruned_int8_convrot.safetensors` | `Comfy-Org/MiniMax-H3-Image` | 20 GB | `83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622` |
| `minimax_h3_image_vae_fp16.safetensors` | `Comfy-Org/MiniMax-H3-Image` | 1.1 GB | `d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af` |
| `qwen3vl_32b_minimax_h3-Q4_K_M.gguf` | `leejet/MiniMax-H3-GGUF` | 17 GB | `11e6efe70a57ce7f4838c47bdbd1a1c4b8ce10e2b7747f1b065990b70f4b05fc` |

---

## 3. Building `localhost/strigid:active`

From the repository root on your Strix Halo host (`--network=host` fetches Gufo's pinned ROCm 10.1.0 + `rocr-fixed-cwsr-rocm10.patch` + GCC 16.2 + Rust 1.100.1 binary substitutes from `cache.nixos.org` and `gufo.cachix.org`):

```bash
git clone https://github.com/strigid-ai/strigid.git
cd strigid
sudo podman build \
  --network=host \
  --memory=32g \
  -t localhost/strigid:dev \
  -f deploy/strix-halo/Containerfile \
  .
sudo podman tag localhost/strigid:dev localhost/strigid:active
```

The multi-stage [`Containerfile`](../deploy/strix-halo/Containerfile):
1. Compiles `strigid` (`v0.8.0`) for `AMDGPU_TARGETS=gfx1151` (`RelWithDebInfo`) and runs 8 CPU/host verification gates (`strigid_core_tests`, `cache_retention_test`, `cache_streaming_test`, `json_schema_test`, `prompt_views_test`, `nemochonk_nano_probe_test`, `nemochonk_nano_text_test`, `nemochonk_nano_coupled_test`) during the build.
2. Builds `/usr/local/bin/strigid-quantize-dense` (`BF16 -> IQ4_NL/Q8_0` streaming converter), `/usr/local/bin/strigid-ngram-build`, `/usr/local/bin/strigid-tokenize`, `/usr/local/bin/strigid-gemv-bench`, `/usr/local/bin/strigid-prefill-bench`, `/usr/local/bin/strigid-ppl-eval`, and the bit-exactness GPU oracles (`strigid-spec-check`, `strigid-batch-check`, `strigid-rollback-check`, `strigid-vision-check`, `strigid-dense-test`, `strigid-coupled-test`, `strigid-activations-test`, `strigid-recurrence-test`, `strigid-indexer-test`, `strigid-stream-kernels-test`, `strigid-vision-kernels-test`).
3. Stages the runtime closure into `ghcr.io/gufo-org/toolboxes/gufo-runtime:0.43.0` with `ENTRYPOINT ["/usr/local/bin/strigid"]`.

### 3.1 Optional: Building a Custom `.sngram` Continuation Table

`.sngram` is **optional** — Strigid starts cleanly without it and still runs neural MTP tree drafting, deterministic JSON/tool-call grammar drafting, and `131k+` zero-copy in-session `StrigidSessionLookup` (which drives the `90.1 tok/s` `edit-greedy` throughput from prompt context alone). Adding a `128 MiB` `.sngram` table (`0` bytes pinned GPU memory; `mmap`ed in OS page cache) boosts cold-turn acceptance on domain idioms before long session history accumulates.

To build one, concatenate `~20–100 MB` of representative UTF-8 source files, Markdown documentation, and JSON/tool-call transcripts from your own repositories into `/var/tmp/corpus/corpus.txt` (for example, `find ~/src -type f \( -name '*.py' -o -name '*.rs' -o -name '*.cpp' -o -name '*.hpp' -o -name '*.ts' -o -name '*.md' \) -exec cat {} + > /var/tmp/corpus/corpus.txt`), then tokenize, build, and install into `/models/nemochonk-nano-95b-a7b/`:

```bash
# 1. Tokenize your corpus into raw int32 token IDs:
sudo podman run --rm -v /models/nemochonk-nano-95b-a7b:/models:ro -v /var/tmp/corpus:/work \
  --entrypoint /usr/local/bin/strigid-tokenize localhost/strigid:active \
  --model /models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf \
  --out /work/corpus.ids /work/corpus.txt

# 2. Build a 128 MiB mmap-ready power-of-two `.sngram` continuation table:
sudo podman run --rm -v /var/tmp/corpus:/work \
  --entrypoint /usr/local/bin/strigid-ngram-build localhost/strigid:active \
  --buckets 4194304 --out /work/nemochonk.sngram /work/corpus.ids

# 3. Install beside the GGUF so `/models:ro` exposes `/models/nemochonk.sngram`:
sudo install -m 0644 /var/tmp/corpus/nemochonk.sngram /models/nemochonk-nano-95b-a7b/nemochonk.sngram
```

---

## 4. Running & Verifying Strigid

### 4.1 Option 1 — Direct Podman Run (Quickest Smoke Test)

```bash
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

### 4.2 Option 2 — Production Systemd Quadlet (Isolated No-Egress Network + Bearer Auth)

Hardened systemd Quadlet and socket-proxy templates live in [`deploy/strix-halo/`](../deploy/strix-halo/):
- [`strigid.network`](../deploy/strix-halo/strigid.network) & [`strigid.container`](../deploy/strix-halo/strigid.container) -> `/etc/containers/systemd/`
- [`strigid-proxy.socket`](../deploy/strix-halo/strigid-proxy.socket) & [`strigid-proxy.service`](../deploy/strix-halo/strigid-proxy.service) -> `/etc/systemd/system/`
- [`strigid-image.service`](../deploy/strix-halo/strigid-image.service) *(optional co-resident `MiniMax-H3-Image` sidecar)* -> `/etc/systemd/system/`

Before starting `strigid.service`:
1. **Create `/etc/strigid/api-keys`** (one Bearer API key per line; `#` comments and blank lines are ignored; `/health`, `/ready`, and `/metrics` remain unauthenticated for probes):
   ```bash
   sudo install -d -m 0750 /etc/strigid
   openssl rand -hex 32 | sudo tee /etc/strigid/api-keys >/dev/null
   sudo chmod 0644 /etc/strigid/api-keys   # or 0640 chgrp'd to your container GID
   ```
   *(If you do not want API-key authentication, remove the `/etc/strigid/api-keys` `Volume=`, `STRIGID_API_KEY_FILE`, and `--api-key-file` flag from `strigid.container`.)*
2. **Match your host's UID/GIDs** in `strigid.container`: set `User=` / `Group=` to an unprivileged host UID/GID and `GroupAdd=` to your numeric `render` and `video` GIDs (`getent group render video`).
3. **Reload and start:**
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now strigid-proxy.socket strigid.service
   ```

### 4.3 Running the 6-Gate Verification Suite

```bash
KEY="<your-bearer-key-if-enabled>" \
  python3 tools/strigid-verify-suite.py \
    --url http://127.0.0.1:8080 \
    --model nemochonk-nano-95b-a7b \
    --check-auth \
    --check-vision
```

*(Omit `KEY=...` and `--check-auth` when running Option 1 without `--api-key-file`; add `--check-image-gen` when `strigid-image.service` / `STRIGID_IMAGE_BACKEND_URL` is enabled.)*
