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
- **Gufo CI checks:** Before opening a PR or building a release image, run `strigid_core_tests` and all static checks under `engine/tools/ci/check-{extension-isolation,extension-api,source-layout,rust-abi,rust-workspace}.py`.
- **No secrets in git:** Never place API keys, tokens, or private host addresses in files, commits, tests, or logs.

## 3. Documentation & repository layout

- All markdown documentation lives in `docs/` and MUST be linked in [`docs/index.md`](docs/index.md). The only markdown files in the repository root are `README.md` and `AGENTS.md`.
- Collected upstream specs/configs go in `docs/assets/reference/`; benchmark outputs/summaries go in `docs/assets/generated/`; diagrams go in `docs/assets/images/`.
- Build artefacts (`target/`, `build/`, `.build/`) and model weights stay gitignored outside `docs/`.
