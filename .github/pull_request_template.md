## Summary

- **Goal:**
- **What changed:**

## Verification & Mandatory Infographic Checklist

- [ ] Updated `docs/assets/images/src/strigid-infographic.html` (and gains banner HTML if benchmarks/version changed) and re-rendered `@2x` PNGs with `uv run --with playwright python3 tools/render-infographics.py`
- [ ] `python3 tools/check-infographic-sync.py --require-pr-update --base origin/main` passes
- [ ] `engine/tools/ci/check-{extension-isolation,extension-api,source-layout,rust-abi,rust-workspace}.py` pass
- [ ] No secrets, tokens, or internal hostnames/IPs in diff
