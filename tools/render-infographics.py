#!/usr/bin/env python3
"""Render Strigid HTML infographics under docs/assets/images/src/*.html to @2x PNGs.

Each rendered PNG in docs/assets/images/<stem>.png also receives an embedded PNG
`tEXt` chunk (`strigid-html-sha256`) recording the SHA-256 of its HTML source so
`tools/check-infographic-sync.py` can verify source-to-PNG freshness in CI
without needing a headless browser on CI runners.

Usage:
  uv run --with playwright python3 tools/render-infographics.py
  # or, if playwright is installed in your active python3 environment:
  python3 tools/render-infographics.py
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import zlib
from pathlib import Path

PNG_SIG = b"\x89PNG\r\n\x1a\n"
TEXT_KEY = b"strigid-html-sha256"


def inject_png_text_chunk(png_bytes: bytes, key: bytes, value: bytes) -> bytes:
    """Insert or replace a PNG tEXt chunk immediately before IEND."""
    if not png_bytes.startswith(PNG_SIG):
        raise ValueError("not a valid PNG file")

    out = bytearray(PNG_SIG)
    pos = len(PNG_SIG)
    inserted = False
    payload = key + b"\x00" + value
    text_chunk = (
        struct.pack(">I", len(payload))
        + b"tEXt"
        + payload
        + struct.pack(">I", zlib.crc32(b"tEXt" + payload) & 0xFFFFFFFF)
    )

    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        raw_chunk = png_bytes[pos:chunk_end]
        if ctype == b"tEXt":
            data = png_bytes[pos + 8 : pos + 8 + length]
            if data.startswith(key + b"\x00"):
                pos = chunk_end
                continue
        if ctype == b"IEND" and not inserted:
            out.extend(text_chunk)
            inserted = True
        out.extend(raw_chunk)
        pos = chunk_end

    if not inserted:
        raise ValueError("PNG missing IEND chunk")
    return bytes(out)


def find_chrome_executable() -> str | None:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for c in candidates:
        if Path(c).is_file():
            return c
    return None


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "docs" / "assets" / "images" / "src"
    out_dir = repo_root / "docs" / "assets" / "images"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--only",
        help="Optional stem to render (e.g. 'strigid-infographic')",
        default="",
    )
    args = ap.parse_args()

    html_files = sorted(src_dir.glob("*.html"))
    if args.only:
        html_files = [p for p in html_files if p.stem == args.only]
    if not html_files:
        raise SystemExit(f"No matching HTML files found in {src_dir}")

    from playwright.sync_api import sync_playwright

    chrome_path = find_chrome_executable()
    with sync_playwright() as pw:
        launch_kwargs: dict = {"headless": True}
        if chrome_path:
            launch_kwargs["executable_path"] = chrome_path
        browser = pw.chromium.launch(**launch_kwargs)
        context = browser.new_context(
            viewport={"width": 1440, "height": 1400},
            device_scale_factor=2,
        )
        page = context.new_page()
        for html_path in html_files:
            sha = hashlib.sha256(html_path.read_bytes()).hexdigest()
            page.goto(html_path.as_uri(), wait_until="networkidle")
            page.evaluate("() => document.fonts && document.fonts.ready")
            poster = page.locator("#poster")
            raw_png = poster.screenshot(type="png")
            stamped = inject_png_text_chunk(raw_png, TEXT_KEY, sha.encode("ascii"))
            out_path = out_dir / f"{html_path.stem}.png"
            out_path.write_bytes(stamped)
            print(f"Rendered {out_path.relative_to(repo_root)} ({len(stamped):,} bytes, html_sha256={sha[:12]})")
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
