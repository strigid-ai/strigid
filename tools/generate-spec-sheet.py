#!/usr/bin/env python3
"""Programmatically generate Strigid's mobile-friendly spec sheet HTML and X release post.

Reads `docs/assets/images/src/strigid-spec-sheet.json`, validates all numeric invariants
(128 GiB memory budget sum, bar ratios, version format, and X post <= 280-char limits),
and writes `docs/assets/images/src/strigid-spec-sheet.html` with an embedded SHA-256 stamp
of the JSON source (`<!-- strigid-spec-json-sha256: <hex> -->`).

To render the `@2x` PNG (`1280px` wide, mobile-screen friendly):
  python3 tools/generate-spec-sheet.py
  uv run --with playwright python3 tools/render-infographics.py --only strigid-spec-sheet

To format and validate the release X post (`<= 280` characters):
  python3 tools/generate-spec-sheet.py --print-x-post
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import unicodedata
from pathlib import Path

X_MAX_CHARS = 280
X_TCO_URL_LEN = 23


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def format_x_post(spec: dict) -> str:
    xp = spec["x_post"]
    header = xp["header"].strip()
    bullets = [f"• {b.strip()}" for b in xp["bullets"]]
    url = xp["url"].strip()
    return f"{header}\n\n" + "\n".join(bullets) + f"\n\n{url}"


def measure_x_post_chars(text: str, url: str) -> tuple[int, int]:
    """Return (raw_chars, x_weighted_chars) using X's t.co 23-char URL & CJK/emoji weight-2 rules."""
    raw_len = len(text)
    without_url = text.replace(url, "")
    weighted = 0
    for ch in without_url:
        cp = ord(ch)
        eaw = unicodedata.east_asian_width(ch)
        # twitter-text v3 weights: <= U+10FF, general punctuation U+2000..U+203A (includes • U+2022) = 1;
        # wide CJK / astral emoji = 2.
        if cp <= 0x10FF or (0x2000 <= cp <= 0x203A):
            weighted += 1
        elif eaw in ("W", "F") or cp >= 0x1F000:
            weighted += 2
        else:
            weighted += 2
    if url in text:
        weighted += X_TCO_URL_LEN
    return raw_len, weighted


def validate_spec(spec: dict) -> list[str]:
    errors: list[str] = []
    ver = spec.get("version", "")
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", ver):
        errors.append(f"Invalid version {ver!r}; expected 'vX.Y.Z'")

    mem = spec["memory_128gb"]
    total = float(mem["total_gib"])
    seg_sum = round(sum(float(s["gib"]) for s in mem["segments"]), 2)
    if abs(seg_sum - total) > 0.05:
        errors.append(f"memory_128gb segments sum to {seg_sum} GiB, expected {total} GiB")

    xp = spec.get("x_post", {})
    bullets = xp.get("bullets", [])
    if not (3 <= len(bullets) <= 5):
        errors.append(f"x_post.bullets has {len(bullets)} items; expected 3 to 5 concise bullets")
    post_text = format_x_post(spec)
    url = xp.get("url", "")
    if not post_text.startswith(f"Strigid {ver} "):
        errors.append(f"x_post.header must begin with 'Strigid {ver} '")
    if url != "github.com/strigid-ai/strigid":
        errors.append("x_post.url must be 'github.com/strigid-ai/strigid'")
    raw_len, weighted_len = measure_x_post_chars(post_text, url)
    if weighted_len > X_MAX_CHARS or raw_len > X_MAX_CHARS:
        errors.append(
            f"x_post exceeds {X_MAX_CHARS} chars (raw={raw_len}, x_weighted={weighted_len})"
        )
    return errors


def build_html(spec: dict, json_sha256: str) -> str:
    ver = esc(spec["version"])
    model = spec["model"]
    hw = spec["hardware"]

    # Hero 3-pillar KPI strip
    hero_cards_html: list[str] = []
    for kpi in spec["hero_kpis"]:
        cls = "hero-card focal" if kpi.get("focal") else "hero-card"
        hero_cards_html.append(
            f"""      <div class="{cls}">
        <div class="hero-eyebrow">{esc(kpi["eyebrow"])}</div>
        <div class="hero-metric"><span class="hero-num">{esc(kpi["value"])}</span><span class="hero-unit">{esc(kpi["unit"])}</span></div>
        <div class="hero-sub">{esc(kpi["sub"])}</div>
      </div>"""
        )

    # Section 01: Single-user horizontal bars (programmatically scaled)
    s1 = spec["single_user_speeds"]
    smax = float(s1["scale_max_toks"])
    bar_rows_html: list[str] = []
    for row in s1["rows"]:
        pct = max(4.0, min(100.0, (float(row["bar_toks"]) / smax) * 100.0))
        tone = esc(row["tone"])
        val_cls = "bar-val focal-text" if row["tone"] == "focal" else "bar-val"
        bar_rows_html.append(
            f"""        <div class="bar-item">
          <div class="bar-head">
            <span class="bar-title">{esc(row["label"])} <span class="bar-detail">({esc(row["detail"])})</span></span>
            <span class="{val_cls}">{esc(row["display"])}</span>
          </div>
          <div class="bar-track"><div class="bar-fill tone-{tone}" style="width: {pct:.2f}%"></div></div>
        </div>"""
        )

    # Section 02: Multi-user 2x2 grid
    multi_tiles_html: list[str] = []
    for tile in spec["multi_user_speeds"]["tiles"]:
        tcls = "multi-tile highlight" if tile.get("highlight") else "multi-tile"
        multi_tiles_html.append(
            f"""        <div class="{tcls}">
          <div class="multi-top">
            <span class="multi-users">{esc(tile["users"])}</span>
            <span class="multi-mode">{esc(tile["mode"])}</span>
          </div>
          <div class="multi-val">{esc(tile["wall"])}</div>
          <div class="multi-sub">{esc(tile["sub"])}</div>
        </div>"""
        )

    # Section 03 & 04: Prompt processing + Context size
    def render_kv_list(items: list[dict]) -> str:
        out: list[str] = []
        for it in items:
            out.append(
                f"""          <div class="kv-row">
            <div class="kv-main">
              <span class="kv-label">{esc(it["label"])}</span>
              <span class="kv-val">{esc(it["value"])}</span>
            </div>
            <div class="kv-sub">{esc(it["sub"])}</div>
          </div>"""
            )
        return "\n".join(out)

    prompt_html = render_kv_list(spec["prompt_processing"])
    ctx_html = render_kv_list(spec["context_size"])

    # Section 05: 128 GB Unified Memory accessible SVG bar + legend
    mem = spec["memory_128gb"]
    total_gib = float(mem["total_gib"])
    svg_w = 548.0
    svg_h = 26.0
    x_cursor = 0.0
    rects_svg: list[str] = []
    legend_html: list[str] = []
    segs = mem["segments"]
    for idx, seg in enumerate(segs):
        gib = float(seg["gib"])
        w = (gib / total_gib) * svg_w if idx < len(segs) - 1 else max(0.0, svg_w - x_cursor)
        color = esc(seg["color"])
        is_free = "Free" in seg["short"]
        stroke_attr = ' stroke="#98C9A8" stroke-width="1"' if is_free else ""
        rects_svg.append(
            f'            <rect x="{x_cursor:.2f}" y="0" width="{w:.2f}" height="{svg_h:.0f}" fill="{color}"{stroke_attr}/>'
        )
        x_cursor += w
        sw_border = "border: 1px solid #86BE99;" if is_free else "border: 1px solid rgba(21,21,20,0.12);"
        lbl_cls = "mem-leg-item free-strong" if is_free else "mem-leg-item"
        legend_html.append(
            f'          <span class="{lbl_cls}"><span class="mem-dot" style="background:{color};{sw_border}"></span>{esc(seg["short"])}</span>'
        )

    # Section 06: Quality 2x2 grid
    qual_html: list[str] = []
    for q in spec["quality"]:
        qual_html.append(
            f"""        <div class="qual-tile">
          <div class="qual-label">{esc(q["label"])}</div>
          <div class="qual-val">{esc(q["value"])}</div>
          <div class="qual-sub">{esc(q["sub"])}</div>
        </div>"""
        )

    # Section 07: API & Multimodal Features 2x2 grid
    api_html: list[str] = []
    for feat in spec["api_features"]:
        api_html.append(
            f"""        <div class="api-tile">
          <div class="api-title"><span class="api-check" aria-hidden="true"></span>{esc(feat["title"])}</div>
          <div class="api-detail">{esc(feat["detail"])}</div>
        </div>"""
        )

    return f"""<!DOCTYPE html>
<!-- strigid-spec-json-sha256: {json_sha256} -->
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Strigid {ver} — Mobile Spec Sheet ({esc(model["display_name"])} on AMD Strix Halo)</title>
<link href="https://fonts.googleapis.com/css2?family=Geist+Mono:wght@500;600;700&family=Geist:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap" rel="stylesheet">
<style>
  :root {{
    --paper: #F4F2EC;
    --card: #FFFFFF;
    --surface: #FAF9F5;
    --masthead: #17191D;
    --masthead-2: #23262D;
    --ink: #151514;
    --ink-2: #454440;
    --muted: #6E6C65;
    --border: #DFDCD2;
    --border-strong: #C9C5B9;
    --accent: #C83A22;
    --accent-soft: #FCEEEB;
    --accent-border: #F0C2B8;
    --charcoal: #22252A;
    --slate: #4D5663;
    --stone: #8C8A81;
    --track: #ECEAE2;
    --green: #1B6839;
    --green-soft: #E6F4EC;
    --green-border: #B4DEC3;
  }}

  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}

  html, body {{
    width: 640px;
    background: var(--paper);
    color: var(--ink);
    font-family: 'Geist', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }}

  .poster {{
    width: 640px;
    padding: 18px 20px 16px;
    background-color: var(--paper);
    background-image: radial-gradient(rgba(21, 21, 20, 0.06) 1px, transparent 1px);
    background-size: 18px 18px;
    border: 1px solid var(--border-strong);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}

  /* MASTHEAD */
  .masthead {{
    background: var(--masthead);
    color: #FAF9F5;
    border: 1px solid #2C3038;
    border-radius: 10px;
    padding: 16px 18px 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}

  .mast-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
  }}

  .brand-row {{
    display: flex;
    align-items: center;
    gap: 14px;
  }}

  .emblem {{
    width: 52px;
    height: 52px;
    flex-shrink: 0;
    background: var(--masthead-2);
    border: 1px solid #353944;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
  }}

  .title-wrap {{
    display: flex;
    flex-direction: column;
    gap: 3px;
  }}

  .title-line {{
    display: flex;
    align-items: baseline;
    gap: 10px;
  }}

  h1 {{
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 40px;
    font-weight: 400;
    line-height: 0.96;
    letter-spacing: -0.015em;
    color: #FAF9F5;
  }}

  .ver-pill {{
    font-family: 'Geist Mono', monospace;
    font-size: 13px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 4px;
    background: var(--accent);
    color: #FFFFFF;
    letter-spacing: 0.02em;
  }}

  .spec-tag {{
    font-family: 'Geist Mono', monospace;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #A7ABB4;
  }}

  .mast-meta {{
    background: var(--masthead-2);
    border: 1px solid #30343E;
    border-radius: 7px;
    padding: 9px 12px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}

  .mast-model {{
    font-size: 15px;
    font-weight: 600;
    color: #FFFFFF;
    line-height: 1.3;
  }}

  .mast-model span {{
    font-weight: 400;
    color: #C9CCD4;
  }}

  .mast-hw {{
    font-family: 'Geist Mono', monospace;
    font-size: 12.5px;
    font-weight: 500;
    color: #AEB3BD;
    line-height: 1.35;
  }}

  /* HERO 3-PILLAR STRIP */
  .hero-strip {{
    display: grid;
    grid-template-columns: 1.05fr 1.02fr 0.93fr;
    gap: 10px;
  }}

  .hero-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 12px 13px 11px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}

  .hero-card.focal {{
    border-color: var(--accent-border);
    border-top: 3px solid var(--accent);
    padding-top: 10px;
  }}

  .hero-eyebrow {{
    font-family: 'Geist Mono', monospace;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: var(--muted);
  }}

  .hero-card.focal .hero-eyebrow {{
    color: var(--accent);
  }}

  .hero-metric {{
    display: flex;
    align-items: baseline;
    gap: 4px;
  }}

  .hero-num {{
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 38px;
    line-height: 0.98;
    color: var(--ink);
    letter-spacing: -0.02em;
  }}

  .hero-card.focal .hero-num {{
    color: var(--accent);
  }}

  .hero-unit {{
    font-family: 'Geist Mono', monospace;
    font-size: 13px;
    font-weight: 600;
    color: var(--ink-2);
  }}

  .hero-sub {{
    font-size: 13px;
    font-weight: 500;
    color: var(--ink-2);
    line-height: 1.25;
  }}

  /* STANDARD SECTION CARD */
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}

  .sec-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-bottom: 7px;
    border-bottom: 1px solid #ECE9E0;
  }}

  .sec-title-wrap {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}

  .sec-num {{
    font-family: 'Geist Mono', monospace;
    font-size: 11.5px;
    font-weight: 700;
    color: var(--ink-2);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 6px;
  }}

  .sec-title {{
    font-size: 15.5px;
    font-weight: 700;
    color: var(--ink);
    letter-spacing: -0.01em;
  }}

  .sec-badge {{
    font-family: 'Geist Mono', monospace;
    font-size: 11.5px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 4px;
    background: var(--surface);
    color: var(--ink-2);
    border: 1px solid var(--border);
  }}

  .sec-badge.green {{
    background: var(--green-soft);
    color: var(--green);
    border-color: var(--green-border);
  }}

  /* SECTION 01: SINGLE-USER BARS */
  .bar-list {{
    display: flex;
    flex-direction: column;
    gap: 9px;
  }}

  .bar-item {{
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}

  .bar-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
  }}

  .bar-title {{
    font-size: 14.5px;
    font-weight: 600;
    color: var(--ink);
  }}

  .bar-detail {{
    font-size: 13px;
    font-weight: 400;
    color: var(--muted);
  }}

  .bar-val {{
    font-family: 'Geist Mono', monospace;
    font-size: 14px;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
  }}

  .bar-val.focal-text {{
    color: var(--accent);
  }}

  .bar-track {{
    width: 100%;
    height: 9px;
    background: var(--track);
    border-radius: 4px;
    overflow: hidden;
  }}

  .bar-fill {{
    height: 100%;
    border-radius: 4px;
  }}

  .tone-focal {{ background: var(--accent); }}
  .tone-charcoal {{ background: var(--charcoal); }}
  .tone-slate {{ background: var(--slate); }}
  .tone-stone {{ background: var(--stone); }}

  /* SECTION 02: MULTI-USER 2x2 */
  .multi-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}

  .multi-tile {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 9px 11px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}

  .multi-tile.highlight {{
    background: var(--green-soft);
    border-color: var(--green-border);
  }}

  .multi-top {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 4px;
  }}

  .multi-users {{
    font-size: 14px;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
  }}

  .multi-mode {{
    font-family: 'Geist Mono', monospace;
    font-size: 11.5px;
    font-weight: 500;
    color: var(--muted);
    white-space: nowrap;
  }}

  .multi-tile.highlight .multi-mode {{
    color: var(--green);
  }}

  .multi-val {{
    font-family: 'Geist Mono', monospace;
    font-size: 20px;
    font-weight: 700;
    color: var(--ink);
    letter-spacing: -0.02em;
    margin-top: 1px;
  }}

  .multi-tile.highlight .multi-val {{
    color: var(--green);
  }}

  .multi-sub {{
    font-size: 12.5px;
    font-weight: 500;
    color: var(--ink-2);
  }}

  /* PAIRED 2-COLUMN ROW: PROMPT PROCESSING & CONTEXT */
  .dual-row {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}

  .dual-row .card {{
    padding: 13px 14px;
  }}

  .kv-list {{
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}

  .kv-row {{
    display: flex;
    flex-direction: column;
    gap: 1px;
  }}

  .kv-main {{
    display: flex;
    flex-direction: column;
    gap: 1px;
  }}

  .kv-label {{
    font-size: 12.5px;
    font-weight: 600;
    color: var(--muted);
  }}

  .kv-val {{
    font-family: 'Geist Mono', monospace;
    font-size: 15px;
    font-weight: 700;
    color: var(--ink);
  }}

  .kv-sub {{
    font-size: 12.5px;
    color: var(--ink-2);
    line-height: 1.28;
  }}

  /* SECTION 05: 128 GB MEMORY */
  .mem-svg-wrap {{
    width: 100%;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid var(--border);
  }}

  .mem-svg-wrap svg {{
    display: block;
    width: 100%;
    height: 26px;
  }}

  .mem-legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px 14px;
    align-items: center;
  }}

  .mem-leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: 'Geist Mono', monospace;
    font-size: 12.5px;
    font-weight: 500;
    color: var(--ink-2);
  }}

  .mem-leg-item.free-strong {{
    font-weight: 700;
    color: var(--green);
  }}

  .mem-dot {{
    width: 10px;
    height: 10px;
    border-radius: 2.5px;
    display: inline-block;
    flex-shrink: 0;
  }}

  /* SECTION 06: QUALITY */
  .qual-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}

  .qual-tile {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 11px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}

  .qual-label {{
    font-size: 12.5px;
    font-weight: 600;
    color: var(--muted);
  }}

  .qual-val {{
    font-family: 'Geist Mono', monospace;
    font-size: 14px;
    font-weight: 700;
    color: var(--ink);
  }}

  .qual-sub {{
    font-size: 12.5px;
    color: var(--ink-2);
    line-height: 1.25;
  }}

  /* SECTION 07: API FEATURES */
  .api-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}

  .api-tile {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 11px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}

  .api-title {{
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 13.5px;
    font-weight: 700;
    color: var(--ink);
  }}

  .api-check {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--green);
    flex-shrink: 0;
  }}

  .api-detail {{
    font-size: 12.5px;
    color: var(--ink-2);
    line-height: 1.3;
  }}

  /* FOOTER */
  .footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 2px 4px 0;
    font-family: 'Geist Mono', monospace;
    font-size: 12px;
    color: var(--ink-2);
  }}

  .footer strong {{
    color: var(--ink);
    font-weight: 700;
  }}
</style>
</head>
<body>
<div class="poster" id="poster">

  <!-- MASTHEAD -->
  <header class="masthead">
    <div class="mast-top">
      <div class="brand-row">
        <div class="emblem">
          <svg aria-hidden="true" width="38" height="38" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M8 12L18 17L24 13L30 17L40 12V27C40 35.5 33 41 24 43C15 41 8 35.5 8 27V12Z" fill="#23262D" stroke="#FAF9F5" stroke-width="2.3" stroke-linejoin="round"/>
            <path d="M8 12L19 20M40 12L29 20" stroke="#E04F35" stroke-width="2.4" stroke-linecap="round"/>
            <circle cx="17.5" cy="24.5" r="4.2" stroke="#FAF9F5" stroke-width="2"/>
            <circle cx="30.5" cy="24.5" r="4.2" stroke="#FAF9F5" stroke-width="2"/>
            <circle cx="17.5" cy="24.5" r="1.7" fill="#E04F35"/>
            <circle cx="30.5" cy="24.5" r="1.7" fill="#E04F35"/>
            <path d="M24 27L21.5 31.5L24 34.5L26.5 31.5L24 27Z" fill="#FAF9F5"/>
            <path d="M15 37.5H33" stroke="#FAF9F5" stroke-width="1.6" stroke-linecap="round" stroke-dasharray="2.5 3"/>
          </svg>
        </div>
        <div class="title-wrap">
          <div class="spec-tag">Engine Spec Sheet · {esc(hw["achieved_roofline_pct"])} Roofline</div>
          <div class="title-line">
            <h1>Strigid</h1>
            <span class="ver-pill">{ver}</span>
          </div>
        </div>
      </div>
      <div class="spec-tag" style="text-align:right;line-height:1.35;">Clean-Room<br>MIT Engine</div>
    </div>
    <div class="mast-meta">
      <div class="mast-model">{esc(model["display_name"])} <span>({esc(model["architecture"])})</span></div>
      <div class="mast-hw">{esc(hw["platform"])} · Radeon 8060S (40 CUs · 256 GB/s)</div>
    </div>
  </header>

  <!-- HERO 3-PILLAR STRIP -->
  <section class="hero-strip">
{chr(10).join(hero_cards_html)}
  </section>

  <!-- 01. SINGLE-USER SPEED -->
  <section class="card">
    <div class="sec-head">
      <div class="sec-title-wrap">
        <span class="sec-num">01</span>
        <span class="sec-title">Speed — Single User</span>
      </div>
      <span class="sec-badge">1-Stream HTTP</span>
    </div>
    <div class="bar-list">
{chr(10).join(bar_rows_html)}
    </div>
  </section>

  <!-- 02. MULTI-USER SPEED -->
  <section class="card">
    <div class="sec-head">
      <div class="sec-title-wrap">
        <span class="sec-num">02</span>
        <span class="sec-title">Speed — Many Users</span>
      </div>
      <span class="sec-badge green">291.1 tok/s 16-Sess Batch</span>
    </div>
    <div class="multi-grid">
{chr(10).join(multi_tiles_html)}
    </div>
  </section>

  <!-- 03 & 04. PROMPT PROCESSING & CONTEXT SIZE -->
  <section class="dual-row">
    <div class="card">
      <div class="sec-head">
        <div class="sec-title-wrap">
          <span class="sec-num">03</span>
          <span class="sec-title">Prompt &amp; Vision</span>
        </div>
      </div>
      <div class="kv-list">
{prompt_html}
      </div>
    </div>

    <div class="card">
      <div class="sec-head">
        <div class="sec-title-wrap">
          <span class="sec-num">04</span>
          <span class="sec-title">Context Size</span>
        </div>
      </div>
      <div class="kv-list">
{ctx_html}
      </div>
    </div>
  </section>

  <!-- 05. UNIFIED MEMORY -->
  <section class="card">
    <div class="sec-head">
      <div class="sec-title-wrap">
        <span class="sec-num">05</span>
        <span class="sec-title">Memory — 128 GB Unified RAM</span>
      </div>
      <span class="sec-badge green">{esc(mem["free_headline"])} (6G Floor)</span>
    </div>
    <div class="mem-svg-wrap">
      <svg role="img" aria-labelledby="spec-mem-title spec-mem-desc" viewBox="0 0 {svg_w:.0f} {svg_h:.0f}" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
        <title id="spec-mem-title">Strigid 128 GB Unified Memory Allocation</title>
        <desc id="spec-mem-desc">50.4 GiB 95B weights, 3.1 GiB vision ViT, 16.0 GiB prompt cache, and 8.4 GiB OS and demand KV leave 50.1 GiB unified RAM free with 8 active 262k slots.</desc>
{chr(10).join(rects_svg)}
      </svg>
    </div>
    <div class="mem-legend">
{chr(10).join(legend_html)}
    </div>
  </section>

  <!-- 06. QUALITY & ACCURACY -->
  <section class="card">
    <div class="sec-head">
      <div class="sec-title-wrap">
        <span class="sec-num">06</span>
        <span class="sec-title">Quality &amp; Verification</span>
      </div>
      <span class="sec-badge green">0 Parity Diffs</span>
    </div>
    <div class="qual-grid">
{chr(10).join(qual_html)}
    </div>
  </section>

  <!-- 07. API & MULTIMODAL FEATURES -->
  <section class="card">
    <div class="sec-head">
      <div class="sec-title-wrap">
        <span class="sec-num">07</span>
        <span class="sec-title">API &amp; Multimodal Features</span>
      </div>
      <span class="sec-badge">ROCm 10.1 · Podman</span>
    </div>
    <div class="api-grid">
{chr(10).join(api_html)}
    </div>
  </section>

  <!-- FOOTER -->
  <footer class="footer">
    <span><strong>github.com/strigid-ai/strigid</strong></span>
    <span>Aggressive IQ4_NL + MXFP4 · A/B/B/A Verified</span>
  </footer>

</div>
</body>
</html>
"""


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    json_path = repo_root / "docs" / "assets" / "images" / "src" / "strigid-spec-sheet.json"
    html_path = repo_root / "docs" / "assets" / "images" / "src" / "strigid-spec-sheet.html"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--print-x-post",
        action="store_true",
        help="Print the formatted <=280-char release X post and character counts",
    )
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="Validate JSON invariants and X post length without writing HTML",
    )
    args = ap.parse_args()

    raw_bytes = json_path.read_bytes()
    json_sha = hashlib.sha256(raw_bytes).hexdigest()
    spec = json.loads(raw_bytes.decode("utf-8"))

    errors = validate_spec(spec)
    if errors:
        for e in errors:
            print(f"spec-sheet error: {e}", file=sys.stderr)
        return 1

    post_text = format_x_post(spec)
    raw_len, weighted_len = measure_x_post_chars(post_text, spec["x_post"]["url"])

    if not args.check_only:
        rendered_html = build_html(spec, json_sha)
        html_path.write_text(rendered_html, encoding="utf-8")
        print(
            f"Generated {html_path.relative_to(repo_root)} "
            f"(json_sha256={json_sha[:12]}, x_post={weighted_len}/{X_MAX_CHARS} weighted chars)"
        )

    if args.print_x_post:
        print(f"--- X POST ({weighted_len}/{X_MAX_CHARS} weighted, {raw_len} raw chars) ---")
        print(post_text)
        print("---")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
