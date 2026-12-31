## Summary

- **Goal:**
- **What changed:**

## Verification & Mandatory Infographic Checklist

- [ ] Updated `docs/assets/images/src/strigid-infographic.html` (and on releases: `docs/assets/images/src/strigid-spec-sheet.json` via `python3 tools/generate-spec-sheet.py` + gains banner HTML) and re-rendered `@2x` PNGs with `uv run --with playwright python3 tools/render-infographics.py`
- [ ] On releases: `docs/assets/images/strigid-spec-sheet.png` is embedded in `README.md` at `vX.Y.Z` and `python3 tools/generate-spec-sheet.py --print-x-post` validates the `<= 280`-character X post draft
- [ ] `python3 tools/check-infographic-sync.py --require-pr-update --base origin/main` passes
- [ ] `engine/tools/ci/check-{extension-isolation,extension-api,source-layout,rust-abi,rust-workspace}.py` pass
- [ ] No secrets, tokens, or internal hostnames/IPs in diff
