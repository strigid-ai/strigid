#!/usr/bin/env python3
"""4-resolution uncached noise-image WMMA ViT TTFT benchmark (pure stdlib PNG generator)."""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
import statistics
import struct
import sys
import time
import zlib
from pathlib import Path


def make_noise_png_b64(w: int, h: int, seed_str: str) -> str:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = bytearray()
    block = hashlib.sha256(seed_str.encode("utf-8")).digest()
    row_len = w * 3
    stream = bytearray()
    ctr = 0
    while len(stream) < row_len + 64:
        stream.extend(hashlib.sha256(block + ctr.to_bytes(4, "little")).digest())
        ctr += 1
    for y in range(h):
        off = (y * 17) % 64
        raw.append(0)
        raw.extend(stream[off : off + row_len])
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 1)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def measure_one(port: int, model: str, w: int, h: int, trial: int) -> tuple[int, float]:
    b64 = make_noise_png_b64(w, h, f"strigid-v080-vit-{w}x{h}-t{trial}")
    body = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "max_tokens": 8,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": f"[vit-{w}x{h}-t{trial}] Reply OK."},
            ],
        }],
    }
    payload = json.dumps(body).encode("utf-8")
    t0 = time.monotonic()
    t_first = None
    pt = 0
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:200]!r}")
    while True:
        raw_line = resp.fp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].lstrip()
        if data == "[DONE]":
            break
        d = json.loads(data)
        if d.get("usage"):
            pt = d["usage"].get("prompt_tokens", 0) or pt
        for ch in d.get("choices") or []:
            if (ch.get("delta") or {}).get("content") and t_first is None:
                t_first = time.monotonic()
    conn.close()
    if t_first is None:
        raise RuntimeError("No content token emitted")
    return pt, round(t_first - t0, 4)


def main() -> None:
    port = int(sys.argv[1])
    out_path = Path(sys.argv[2])
    model = "nemochonk-nano-95b-a7b"
    # Warmup ViT kernels once
    _ = measure_one(port, model, 224, 224, 999)
    out: dict = {}
    for w, h in ((224, 224), (640, 480), (1024, 1024), (1540, 1540)):
        key = f"{w}x{h}"
        trials_s = []
        pt_last = 0
        for t in range(3):
            pt, ttft = measure_one(port, model, w, h, t)
            pt_last = pt
            trials_s.append(ttft)
        out[key] = {
            "prompt_tokens": pt_last,
            "ttft_median_s": round(statistics.median(trials_s), 4),
            "ttft_min_s": round(min(trials_s), 4),
            "trials_s": trials_s,
        }
        print(f"ViT {key:10s}: pt={pt_last:4d} median={out[key]['ttft_median_s']:.4f}s trials={trials_s}", flush=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
