#!/usr/bin/env python3
"""Verify Strigid infographic & spec-sheet freshness, version parity, X-post sizing, and PR update policy.

Checks performed (pure Python stdlib, zero third-party packages):
  1. `releaseVersion = "strigid-X.Y.Z"` in `engine/flake.nix` matches:
     - `Release-vX.Y.Z` badge, `Strigid vX.Y.Z Spec Sheet` embed (`docs/assets/images/strigid-spec-sheet.png`),
       and `![Strigid vX.Y.Z` landscape infographic alt text in `README.md`
     - `<span class="version-tag">vX.Y.Z` in `docs/assets/images/src/strigid-infographic.html`
     - `"version": "vX.Y.Z"` and `<= 280`-char `x_post` in `docs/assets/images/src/strigid-spec-sheet.json`
  2. `docs/assets/images/src/strigid-spec-sheet.html` carries an embedded
     `<!-- strigid-spec-json-sha256: <hex> -->` stamp matching `strigid-spec-sheet.json`.
  3. Every `docs/assets/images/src/<stem>.html` has a rendered
     `docs/assets/images/<stem>.png` whose embedded PNG `tEXt` chunk
     (`strigid-html-sha256`) matches the SHA-256 of the HTML source.
  4. When `--require-pr-update --base <git-ref>` is passed (used in `.git/hooks/pre-push`
     and before opening a PR):
     - verifies `docs/assets/images/strigid-infographic.png` is modified in `<base>...HEAD`
     - if `engine/flake.nix` or `CHANGELOG.md` is modified in `<base>...HEAD` (release PRs),
       also verifies `docs/assets/images/strigid-spec-sheet.png` is modified in `<base>...HEAD`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
import unicodedata
from pathlib import Path

PNG_SIG = b"\x89PNG\r\n\x1a\n"
TEXT_KEY = b"strigid-html-sha256"
X_MAX_CHARS = 280
X_TCO_URL_LEN = 23


def read_png_text_chunk(png_path: Path, key: bytes) -> str | None:
    data = png_path.read_bytes()
    if not data.startswith(PNG_SIG):
        raise ValueError(f"{png_path}: invalid PNG signature")
    pos = len(PNG_SIG)
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"tEXt" and payload.startswith(key + b"\x00"):
            return payload[len(key) + 1 :].decode("ascii", errors="replace")
    return None


def check_spec_sheet_and_x_post(root: Path, version: str, readme_text: str, errors: list[str]) -> None:
    spec_json_path = root / "docs" / "assets" / "images" / "src" / "strigid-spec-sheet.json"
    spec_html_path = root / "docs" / "assets" / "images" / "src" / "strigid-spec-sheet.html"

    if not spec_json_path.is_file():
        errors.append("docs/assets/images/src/strigid-spec-sheet.json is missing")
        return
    if not spec_html_path.is_file():
        errors.append(
            "docs/assets/images/src/strigid-spec-sheet.html is missing "
            "(run `python3 tools/generate-spec-sheet.py`)"
        )
        return

    raw_json = spec_json_path.read_bytes()
    json_sha = hashlib.sha256(raw_json).hexdigest()
    spec = json.loads(raw_json.decode("utf-8"))
    spec_html = spec_html_path.read_text(encoding="utf-8")

    stamp = f"<!-- strigid-spec-json-sha256: {json_sha} -->"
    if stamp not in spec_html:
        errors.append(
            "docs/assets/images/src/strigid-spec-sheet.html is out of sync with "
            "strigid-spec-sheet.json (re-run `python3 tools/generate-spec-sheet.py`)"
        )

    if version:
        if spec.get("version") != f"v{version}":
            errors.append(
                f"docs/assets/images/src/strigid-spec-sheet.json: version is {spec.get('version')!r}, "
                f"expected 'v{version}' from engine/flake.nix"
            )
        if "docs/assets/images/strigid-spec-sheet.png" not in readme_text:
            errors.append("README.md: must embed docs/assets/images/strigid-spec-sheet.png")
        if f"Strigid v{version} Spec Sheet" not in readme_text:
            errors.append(
                f"README.md: spec sheet alt text must include 'Strigid v{version} Spec Sheet'"
            )

    mem = spec.get("memory_128gb", {})
    total_gib = float(mem.get("total_gib", 0.0))
    seg_sum = round(sum(float(s.get("gib", 0.0)) for s in mem.get("segments", [])), 2)
    if abs(seg_sum - total_gib) > 0.05:
        errors.append(
            f"strigid-spec-sheet.json: memory_128gb segments sum to {seg_sum} GiB (expected {total_gib} GiB)"
        )

    xp = spec.get("x_post", {})
    bullets = xp.get("bullets", [])
    url = xp.get("url", "").strip()
    header = xp.get("header", "").strip()
    post_text = f"{header}\n\n" + "\n".join(f"• {b.strip()}" for b in bullets) + f"\n\n{url}"
    if version and not header.startswith(f"Strigid v{version} "):
        errors.append(
            f"strigid-spec-sheet.json: x_post.header must start with 'Strigid v{version} '"
        )
    if not (3 <= len(bullets) <= 5):
        errors.append("strigid-spec-sheet.json: x_post.bullets must have 3 to 5 bullets")
    if url != "github.com/strigid-ai/strigid":
        errors.append("strigid-spec-sheet.json: x_post.url must be 'github.com/strigid-ai/strigid'")

    without_url = post_text.replace(url, "")
    weighted = 0
    for ch in without_url:
        cp = ord(ch)
        eaw = unicodedata.east_asian_width(ch)
        if cp <= 0x10FF or (0x2000 <= cp <= 0x203A):
            weighted += 1
        elif eaw in ("W", "F") or cp >= 0x1F000:
            weighted += 2
        else:
            weighted += 2
    if url in post_text:
        weighted += X_TCO_URL_LEN
    if len(post_text) > X_MAX_CHARS or weighted > X_MAX_CHARS:
        errors.append(
            f"strigid-spec-sheet.json: x_post exceeds {X_MAX_CHARS} chars "
            f"(raw={len(post_text)}, x_weighted={weighted})"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--require-pr-update",
        action="store_true",
        help="Require docs/assets/images/strigid-infographic.png (and strigid-spec-sheet.png on releases) to be updated in <base>...HEAD",
    )
    ap.add_argument(
        "--base",
        default="origin/main",
        help="Base git ref/commit for --require-pr-update (default: origin/main)",
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    errors: list[str] = []

    flake_text = (root / "engine" / "flake.nix").read_text(encoding="utf-8")
    m_flake = re.search(r'releaseVersion\s*=\s*"strigid-([0-9]+\.[0-9]+\.[0-9]+)"', flake_text)
    if not m_flake:
        errors.append('engine/flake.nix: could not find releaseVersion = "strigid-X.Y.Z"')
        version = ""
    else:
        version = m_flake.group(1)

    readme_text = (root / "README.md").read_text(encoding="utf-8")
    hero_html_path = root / "docs" / "assets" / "images" / "src" / "strigid-infographic.html"
    if not hero_html_path.is_file():
        errors.append("docs/assets/images/src/strigid-infographic.html is missing")
    elif version:
        hero_html = hero_html_path.read_text(encoding="utf-8")
        if f"Release-v{version}-" not in readme_text:
            errors.append(f"README.md: Release badge does not match v{version} from engine/flake.nix")
        if f"![Strigid v{version}" not in readme_text:
            errors.append(
                f"README.md: hero infographic alt text must begin with '![Strigid v{version}' (matches engine/flake.nix)"
            )
        if f"v{version} · gfx1151" not in hero_html:
            errors.append(
                f"docs/assets/images/src/strigid-infographic.html: version-tag does not match 'v{version} · gfx1151'"
            )

    check_spec_sheet_and_x_post(root, version, readme_text, errors)

    src_dir = root / "docs" / "assets" / "images" / "src"
    img_dir = root / "docs" / "assets" / "images"
    html_files = sorted(src_dir.glob("*.html"))
    if not html_files:
        errors.append("docs/assets/images/src/: no HTML infographic sources found")

    for html_path in html_files:
        png_path = img_dir / f"{html_path.stem}.png"
        if not png_path.is_file():
            errors.append(f"{png_path.relative_to(root)}: missing rendered PNG for {html_path.name}")
            continue
        expected_sha = hashlib.sha256(html_path.read_bytes()).hexdigest()
        recorded_sha = read_png_text_chunk(png_path, TEXT_KEY)
        if recorded_sha != expected_sha:
            errors.append(
                f"{png_path.relative_to(root)}: out of sync with {html_path.relative_to(root)} "
                f"(png recorded {recorded_sha!r}, html sha256 is {expected_sha[:12]}...; "
                f"re-run `python3 tools/render-infographics.py`)"
            )

    if args.require_pr_update:
        proc = subprocess.run(
            ["git", "-C", str(root), "diff", "--name-only", f"{args.base}...HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            errors.append(f"git diff {args.base}...HEAD failed: {proc.stderr.strip()}")
        else:
            changed = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
            if "docs/assets/images/strigid-infographic.png" not in changed:
                errors.append(
                    "Every Strigid PR must update `docs/assets/images/strigid-infographic.png` "
                    "(edit `docs/assets/images/src/strigid-infographic.html` and run "
                    "`uv run --with playwright python3 tools/render-infographics.py`)."
                )
            if ("engine/flake.nix" in changed or "CHANGELOG.md" in changed) and (
                "docs/assets/images/strigid-spec-sheet.png" not in changed
            ):
                errors.append(
                    "Release PRs touching `engine/flake.nix` or `CHANGELOG.md` must update "
                    "`docs/assets/images/strigid-spec-sheet.png` (update `strigid-spec-sheet.json`, "
                    "run `python3 tools/generate-spec-sheet.py`, and render via `tools/render-infographics.py`)."
                )

    if errors:
        for err in errors:
            print(f"infographic-sync FAILED: {err}", file=sys.stderr)
        return 1

    extra = ""
    if args.require_pr_update:
        extra = f", PR diff vs {args.base} updates strigid-infographic.png & spec-sheet sync verified"
    print(f"infographic-sync OK: v{version}, {len(html_files)} infographic(s) verified{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
