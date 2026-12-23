#!/usr/bin/env python3
"""Verify Strigid infographic freshness, version parity, and per-PR update policy.

Checks performed (pure Python stdlib, zero third-party packages):
  1. `releaseVersion = "strigid-X.Y.Z"` in `engine/flake.nix` matches:
     - `Release-vX.Y.Z` badge and `![Strigid vX.Y.Z` hero infographic alt text in `README.md`
     - `<span class="version-tag">vX.Y.Z` in `docs/assets/images/src/strigid-infographic.html`
  2. Every `docs/assets/images/src/<stem>.html` has a rendered
     `docs/assets/images/<stem>.png` whose embedded PNG `tEXt` chunk
     (`strigid-html-sha256`) matches the SHA-256 of the HTML source.
  3. When `--require-pr-update --base <git-ref>` is passed (used in GitHub Actions
     on pull requests and locally before opening a PR), verifies that
     `docs/assets/images/strigid-infographic.png` is modified in `<base>...HEAD`.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import struct
import subprocess
import sys
from pathlib import Path

PNG_SIG = b"\x89PNG\r\n\x1a\n"
TEXT_KEY = b"strigid-html-sha256"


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--require-pr-update",
        action="store_true",
        help="Require docs/assets/images/strigid-infographic.png to be updated in <base>...HEAD",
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
        errors.append("engine/flake.nix: could not find releaseVersion = \"strigid-X.Y.Z\"")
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
                    "`python3 tools/render-infographics.py`)."
                )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"infographic-sync OK: v{version}, {len(html_files)} infographic(s) verified"
        + (f", PR diff vs {args.base} updates strigid-infographic.png" if args.require_pr_update else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
