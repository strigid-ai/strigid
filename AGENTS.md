# strigid — operational & clean-room rules

All human contributors and coding agents working in this repository MUST follow every rule below without exception.

## 1. Strict clean-room boundary & provenance

- **NEVER inspect, disassemble, decompile, string-dump, or copy from any closed-source or proprietary inference binary, container layer, or proprietary model archive (such as Peonist `halogen-flash-server` or `.hgn` files).**
- All architecture, kernel design, weight layouts, and speculative decoding mechanisms in `strigid` derive exclusively from:
  1. Open-source MIT code (`gufo-org/gufo`, `ggml-org/llama.cpp`, `leejet/stable-diffusion.cpp`, ROCm/`rocWMMA` headers),
  2. Public model cards, papers, and `params.json` / GGUF / safetensors schemas (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `MiniMaxAI/MiniMax-H3-Image`),
  3. AMD RDNA 3.5 (`gfx1151`) public architecture documentation, black-box client-clock HTTP benchmarks, and hardware profiling (`rocprofv3`).
- Development of `strigid` was led by Google Gemini (Antigravity) and assisted by xAI Grok; preserve accurate clean-room and MIT `gufo-org/gufo` attribution in [`LICENSE`](LICENSE) and [`README.md`](README.md).

## 2. Unified-memory safety & testing boundaries on Strix Halo (`gfx1151`)

- **6 GiB host memory floor:** Never start a benchmark, weight load, or co-resident image-generation worker on a unified-memory Strix Halo host unless `/proc/meminfo` `MemAvailable` remains at least **6 GiB** above exhaustion. Cap container builds with `--memory=32g` when building alongside a live engine.
- **Gufo & infographic CI checks:** Before opening or updating a PR, run `strigid_core_tests`, `python3 tools/check-infographic-sync.py --require-pr-update --base origin/main`, and all static checks under `engine/tools/ci/check-{extension-isolation,extension-api,source-layout,rust-abi,rust-workspace}.py`.
- **Mandatory infographic update on EVERY PR:** Every pull request MUST update [`docs/assets/images/src/strigid-infographic.html`](docs/assets/images/src/strigid-infographic.html) and re-render [`docs/assets/images/strigid-infographic.png`](docs/assets/images/strigid-infographic.png) via `uv run --with playwright python3 tools/render-infographics.py` (plus [`docs/assets/images/src/strigid-v050-gains.html`](docs/assets/images/src/strigid-v050-gains.html) or a new `strigid-vXYZ-gains.html` banner whenever benchmark numbers or release versions change). Run `./tools/install-git-hooks.sh` once per clone so `.git/hooks/pre-push` mechanically blocks pushing any PR branch where `tools/check-infographic-sync.py --require-pr-update --base origin/main` fails (`strigid-infographic.png` missing from the PR diff or out of sync with its HTML source or `engine/flake.nix` `releaseVersion`).
- **No secrets in git:** Never place API keys, tokens, or private host addresses in files, commits, tests, or logs.

## 3. Documentation & repository layout

- All markdown documentation lives in `docs/` and MUST be linked in [`docs/index.md`](docs/index.md). The only markdown files in the repository root are `README.md`, `CHANGELOG.md`, and `AGENTS.md`.
- Collected upstream specs/configs go in `docs/assets/reference/`; benchmark outputs/summaries go in `docs/assets/generated/`; rendered diagrams/infographics go in `docs/assets/images/` with their canonical editable HTML/JSON sources in `docs/assets/images/src/`.
- Build artefacts (`target/`, `build/`, `.build/`) and model weights stay gitignored outside `docs/`.

## 4. Mandatory release deliverables (mobile spec sheet in `README.md` + X post draft)

- **Programmatic mobile-friendly spec sheet on EVERY release:** Every release MUST update [`docs/assets/images/src/strigid-spec-sheet.json`](docs/assets/images/src/strigid-spec-sheet.json) across all 7 engine comparison categories (single-user speed, multi-user speed, prompt processing, context size, 128 GB memory footprint, quality/verification, and API/multimodal features), regenerate [`docs/assets/images/src/strigid-spec-sheet.html`](docs/assets/images/src/strigid-spec-sheet.html) via `python3 tools/generate-spec-sheet.py`, re-render [`docs/assets/images/strigid-spec-sheet.png`](docs/assets/images/strigid-spec-sheet.png) via `uv run --with playwright python3 tools/render-infographics.py --only strigid-spec-sheet`, and embed `docs/assets/images/strigid-spec-sheet.png` in [`README.md`](README.md) with matching `Strigid vX.Y.Z Spec Sheet` alt text (enforced mechanically by `tools/check-infographic-sync.py`). All spec sheets and infographics MUST remain 100% programmatically generated in repo code — never rely on cloud LLM image generation.
- **Draft a sized X announcement (`<= 280` characters) after EVERY release:** For every release, update `x_post` in [`docs/assets/images/src/strigid-spec-sheet.json`](docs/assets/images/src/strigid-spec-sheet.json), validate its character count with `python3 tools/generate-spec-sheet.py --print-x-post` (strictly `<= 280` X-weighted and raw characters, no emojis, hashtags, or marketing fluff), and include the ready-to-copy X post in your release reply to the user alongside [`docs/assets/images/strigid-spec-sheet.png`](docs/assets/images/strigid-spec-sheet.png) using this exact format:

```text
Strigid vX.Y.Z for Mistral 5 Nano on AMD Strix Halo:

• <Workload 1> <speed> tok/s (+<delta>%)
• <Workload 2> <speed> tok/s (+<delta>%)
• <Workload 3> <speed> tok/s (+<delta>%)
• <Workload 4> <speed> tok/s (+<delta>%)

github.com/strigid-ai/strigid
```
