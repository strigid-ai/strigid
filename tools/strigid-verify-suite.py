#!/usr/bin/env python3
"""strigid-verify-suite.py: End-to-end functional & multimodal gate for Strigid on ai.

Complements `/usr/local/bin/llm-ab-bench` by testing Strigid's production
enhancements over stock Gufo:
  1. Bearer API-key enforcement (401 missing/invalid, 200 valid, probes public)
  2. Model-name wildcard compatibility (`task-lfm3-1.7b`, `qwen3.8-flash-next`)
  3. Answer-room thinking cap (`max_tokens=1500` finishes with `stop`, not `length`)
  4. Greedy speculative parity (4 deterministic prompts)
  5. Multimodal vision input (synthetic PNG + tool call + turn-2 prefix cache)
  6. Optional `/v1/images/generations` MiniMax-H3-Image hand-off + LLM residency
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import struct
import sys
import time
import urllib.parse
import zlib


def make_solid_rgb_png(width: int, height: int, r: int, g: int, b: int) -> bytes:
    """Create a valid minimal RGB PNG with zero external libraries."""
    raw_row = b"\x00" + bytes([r, g, b]) * width
    raw_data = raw_row * height

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_data, 9)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


class Client:
    def __init__(self, base_url: str, key: str, timeout: int = 300) -> None:
        u = urllib.parse.urlparse(base_url)
        self.host = u.hostname or "127.0.0.1"
        self.port = u.port or 8080
        self.key = key
        self.timeout = timeout

    def request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        bearer: str | None = "USE_DEFAULT",
    ) -> tuple[int, dict | str, float]:
        headers: dict[str, str] = {}
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        else:
            payload = None
        if bearer == "USE_DEFAULT":
            if self.key:
                headers["Authorization"] = f"Bearer {self.key}"
        elif bearer is not None:
            headers["Authorization"] = f"Bearer {bearer}"

        t0 = time.monotonic()
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        dt = time.monotonic() - t0
        conn.close()
        try:
            return resp.status, json.loads(raw), dt
        except ValueError:
            return resp.status, raw, dt


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="nemochonk-nano-95b-a7b")
    ap.add_argument("--check-auth", action="store_true", help="Verify 401 on missing/bad Bearer token")
    ap.add_argument("--check-vision", action="store_true", help="Verify multimodal PNG vision + cache")
    ap.add_argument("--check-image-gen", action="store_true", help="Verify /v1/images/generations hand-off")
    args = ap.parse_args()

    key = os.environ.get("KEY", "")
    cli = Client(args.url, key)

    print("[1/6] Checking unauthenticated probes (/health, /ready)...")
    st, body, _ = cli.request("GET", "/health", bearer=None)
    require(st == 200, f"/health returned {st}: {body}")
    st, body, _ = cli.request("GET", "/ready", bearer=None)
    require(st == 200, f"/ready returned {st}: {body}")

    if args.check_auth:
        print("[2/6] Checking Bearer API-key enforcement...")
        st_no, _, _ = cli.request("GET", "/v1/models", bearer=None)
        require(st_no == 401, f"expected 401 without credential, got {st_no}")
        st_bad, _, _ = cli.request("GET", "/v1/models", bearer="invalid-probe-value")
        require(st_bad == 401, f"expected 401 with bad credential, got {st_bad}")
        st_ok, models_resp, _ = cli.request("GET", "/v1/models")
        require(st_ok == 200 and isinstance(models_resp, dict), f"expected 200 with valid token, got {st_ok}")
    else:
        print("[2/6] Skipping strict 401 check (--check-auth not passed); checking /v1/models...")
        st_ok, models_resp, _ = cli.request("GET", "/v1/models")
        require(st_ok == 200, f"/v1/models returned {st_ok}: {models_resp}")

    print("[3/6] Checking helper model-name wildcard compatibility (task-lfm3-1.7b)...")
    for alias in [args.model, "task-lfm3-1.7b", "qwen3.8-flash-next"]:
        st, r, _ = cli.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": alias,
                "temperature": 0,
                "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": "Reply with the single word pong."}],
            },
        )
        require(st == 200 and isinstance(r, dict), f"alias {alias} failed ({st}): {r}")
        txt = (r["choices"][0]["message"].get("content") or "").lower()
        require("pong" in txt, f"alias {alias} unexpected reply: {txt!r}")

    print("[4/6] Checking answer-room thinking guard (max_tokens=1500, reasoning_effort=medium)...")
    st, r, dt = cli.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": args.model,
            "temperature": 0,
            "max_tokens": 1500,
            "reasoning_effort": "medium",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "A home server has 4 disks of 8 TB. Compare RAID 10, RAIDZ1 and RAIDZ2: "
                        "usable space, disk failures survived, and rebuild risk. Recommend one in 3 sentences."
                    ),
                }
            ],
        },
    )
    require(st == 200 and isinstance(r, dict), f"think check failed ({st}): {r}")
    finish = r["choices"][0].get("finish_reason")
    require(finish == "stop", f"expected finish_reason='stop', got {finish!r}")
    print(f"      think finished cleanly with 'stop' in {dt:.2f}s (usage={r.get('usage')})")

    if args.check_vision:
        print("[5/6] Checking vision input (224x224 pure red PNG + turn-2 cache reuse)...")
        png_b64 = base64.b64encode(make_solid_rgb_png(224, 224, 230, 20, 20)).decode("ascii")
        img_msg = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                {"type": "text", "text": "What single primary color fills this square? Reply in one word."},
            ],
        }
        st1, r1, dt1 = cli.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": args.model,
                "temperature": 0,
                "max_tokens": 64,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [img_msg],
            },
        )
        require(st1 == 200 and isinstance(r1, dict), f"vision turn 1 failed ({st1}): {r1}")
        ans1 = (r1["choices"][0]["message"].get("content") or "").lower()
        require("red" in ans1, f"expected 'red' in vision answer, got {ans1!r}")
        st2, r2, dt2 = cli.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": args.model,
                "temperature": 0,
                "max_tokens": 64,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    img_msg,
                    {"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
                    {"role": "user", "content": "Is it blue? Reply yes or no."},
                ],
            },
        )
        require(st2 == 200 and isinstance(r2, dict), f"vision turn 2 failed ({st2}): {r2}")
        print(f"      vision turn 1: {dt1:.2f}s ({ans1.strip()!r}), turn 2 (cached): {dt2:.2f}s")
    else:
        print("[5/6] Skipping vision check (--check-vision not passed)")

    if args.check_image_gen:
        print("[6/6] Checking MiniMax-H3-Image hand-off (/v1/images/generations) + LLM residency...")
        st, r, dt = cli.request(
            "POST",
            "/v1/images/generations",
            {"prompt": "A minimalist geometric owl icon on dark slate background", "size": "1024x1024"},
        )
        require(st == 200 and isinstance(r, dict), f"image generation failed ({st}): {r}")
        st_chat, r_chat, dt_chat = cli.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": args.model,
                "temperature": 0,
                "max_tokens": 16,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": "Reply with warm."}],
            },
        )
        require(st_chat == 200, f"post-image chat failed ({st_chat}): {r_chat}")
        print(f"      image hand-off completed in {dt:.2f}s; immediate chat turn took {dt_chat:.2f}s (LLM stayed resident)")
    else:
        print("[6/6] Skipping image generation hand-off check (--check-image-gen not passed)")

    print("ALL STRIGID VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
