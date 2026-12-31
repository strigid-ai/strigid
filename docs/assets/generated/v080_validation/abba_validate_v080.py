#!/usr/bin/env python3
"""Independent paired A/B/B/A benchmark validator for Strigid v0.7.2 vs v0.8.0.

Executed once per clean-boot phase in strict counterbalanced order:
  Phase 1 (A1): v0.7.2 (60be216c), round=1 (trials [0, 1], sampled8 seeds [500, 700, 900, 1100])
  Phase 2 (B1): v0.8.0,            round=1 (trials [0, 1], sampled8 seeds [500, 700, 900, 1100])
  Phase 3 (B2): v0.8.0,            round=2 (trials [2, 3], sampled8 seeds [1300, 1500, 1700, 1900])
  Phase 4 (A2): v0.7.2 (60be216c), round=2 (trials [2, 3], sampled8 seeds [1300, 1500, 1700, 1900])

Design guarantees:
  1. Every trial uses a deterministic per-(suite, workload, trial/seed, stream) nonce:
     - Within any clean-boot server instance, no two requests share a prefix (0 unintended cache hits).
     - Across v0.7.2 and v0.8.0, corresponding trials send byte-for-byte identical prompts, seeds,
       and token budgets.
  2. Covers all baseline v0.7.1/v0.7.2 workloads PLUS realistic v0.8.0 workloads:
     - `topp095-chat-sampled` (`temperature=0.8, top_p=0.95`, `top_k=0`): standard OpenAI nucleus sampling
       without `top_k` (tests 2-bit bounded `ScreenBoundKernel`).
     - `minp005-coupled-sampled` (`temperature=0.8, min_p=0.05`): coupled Gumbel-max sampling (tests
       `LoadOnce` + `1.5x` coupled draft gap ranking + 2-stage MTP draft shortlist).
     - `edit-numbered-greedy`: file edit where source in prompt has `1→...` line numbers (Claude Code /
       `cat -n` format) and reply writes unnumbered Python code (tests `PromptViews` plain view + 15-tok copy).
     - `edit-jsontool-greedy`: coding-agent turn where `read_file` returned JSON-escaped file contents in
       a `tool` message and the model invokes `write_file` in JSON (tests `PromptViews` JSON view copy).
  3. Logs every individual HTTP request and snapshots Prometheus /metrics before and after every phase.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import http.client
import json
import os
import statistics
import threading
import time
from pathlib import Path

SAMPLED = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
TOPP_ONLY = {"temperature": 0.8, "top_p": 0.95}
COUPLED_MINP = {"temperature": 0.8, "min_p": 0.05}
GREEDY = {"temperature": 0}
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}

AGENT_SYS = """You are a coding agent working in a C++ repository. You fix bugs by reading files,
searching the code, running commands and writing files, one tool call at a time. Before each
tool call, say in one short sentence what you are about to check and why. Never guess at file
contents; read them. Keep changes minimal and in the style of the surrounding code. When the
bug is fixed and the tests pass, reply with a short summary of the change and stop."""

AGENT_TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a file, replacing its content.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "search_code", "description": "Search the repository with a regular expression.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "glob": {"type": "string"}},
                    "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command in the repository root.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout_s": {"type": "integer"}},
                    "required": ["command"]}}},
    {"type": "function", "function": {"name": "list_dir", "description": "List a directory.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
]

EDIT_SRC = '''import time
import threading


class RateLimiter:
    """Token bucket: `rate` tokens per second, at most `burst` saved up."""

    def __init__(self, rate, burst):
        self.rate = float(rate)
        self.burst = float(burst)
        self.tokens = float(burst)
        self.stamp = time.monotonic()
        self.lock = threading.Lock()

    def _refill(self):
        now = time.monotonic()
        self.tokens = min(self.burst, self.tokens + (now - self.stamp) * self.rate)
        self.stamp = now

    def try_acquire(self, n=1):
        with self.lock:
            self._refill()
            if self.tokens >= n:
                self.tokens -= n
                return True
            return False

    def acquire(self, n=1):
        while True:
            with self.lock:
                self._refill()
                if self.tokens >= n:
                    self.tokens -= n
                    return
                wait = (n - self.tokens) / self.rate
            time.sleep(wait)

    def available(self):
        with self.lock:
            self._refill()
            return self.tokens


class KeyedLimiter:
    """One RateLimiter per key, created on first use."""

    def __init__(self, rate, burst):
        self.rate = rate
        self.burst = burst
        self.limiters = {}
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            lim = self.limiters.get(key)
            if lim is None:
                lim = self.limiters[key] = RateLimiter(self.rate, self.burst)
            return lim

    def try_acquire(self, key, n=1):
        return self.get(key).try_acquire(n)

    def acquire(self, key, n=1):
        return self.get(key).acquire(n)

    def drop(self, key):
        with self.lock:
            self.limiters.pop(key, None)
'''

EDIT_NUMBERED_SRC = "".join(
    f"{idx:4d}\u2192{line}"
    for idx, line in enumerate(EDIT_SRC.splitlines(keepends=True), start=1)
)

DECODE_SPECS = {
    "code": {
        "max_tokens": 700,
        "modes": ("greedy", "sampled"),
        "messages": [{"role": "user", "content":
            "Write a complete Python module that implements an LRU cache with a per-entry TTL. It must be thread "
            "safe, have type hints and docstrings, and include a pytest test class with at least six tests. "
            "Output the code only."}],
    },
    "prose": {
        "max_tokens": 700,
        "modes": ("greedy", "sampled"),
        "messages": [{"role": "user", "content":
            "Write an essay of about 600 words on how canals changed inland trade in Ireland in the 18th and "
            "19th centuries, and why the railways replaced them."}],
    },
    "edit": {
        "max_tokens": 900,
        "modes": ("greedy", "sampled"),
        "messages": [{"role": "user", "content":
            "Here is rate_limiter.py:\n\n```python\n" + EDIT_SRC + "```\n\nAdd an optional `timeout` argument (seconds, "
            "default None) to RateLimiter.acquire and KeyedLimiter.acquire; when it runs out, return False instead "
            "of waiting, and return True on success. Output the complete updated file only."}],
    },
    "edit-numbered": {
        "max_tokens": 900,
        "modes": ("greedy",),
        "messages": [{"role": "user", "content":
            "Output of `read_file` on `rate_limiter.py` (with line numbers `N→`):\n\n```\n"
            + EDIT_NUMBERED_SRC
            + "```\n\nAdd an optional `timeout` argument (seconds, default None) to RateLimiter.acquire and "
            "KeyedLimiter.acquire; when it runs out, return False instead of waiting, and return True on success. "
            "Output the complete updated Python file only, without line numbers."}],
    },
    "edit-jsontool": {
        "max_tokens": 900,
        "modes": ("greedy",),
        "tools": AGENT_TOOLS,
        "messages": [
            {"role": "system", "content": AGENT_SYS},
            {"role": "user", "content":
                "Add an optional `timeout` argument (seconds, default None) to RateLimiter.acquire and "
                "KeyedLimiter.acquire in `rate_limiter.py`; when it runs out, return False instead of waiting, "
                "and return True on success. Read the file and write the complete updated file with write_file."},
            {"role": "assistant", "content": "I will read `rate_limiter.py` first to inspect its implementation.",
             "tool_calls": [{"id": "call_read_1", "type": "function",
                             "function": {"name": "read_file", "arguments": "{\"path\":\"rate_limiter.py\"}"}}]},
            {"role": "tool", "tool_call_id": "call_read_1", "content": EDIT_NUMBERED_SRC},
        ],
        "nonce_target": 1,
    },
    "patch-edit": {
        "max_tokens": 600,
        "modes": ("greedy",),
        "messages": [{"role": "user", "content":
            "Here is rate_limiter.py:\n\n```python\n" + EDIT_SRC + "```\n\nAdd an optional `timeout` argument (seconds, "
            "default None) to RateLimiter.acquire and KeyedLimiter.acquire; when it runs out, return False instead "
            "of waiting, and return True on success. First explain the subtle lock/deadline edge case in two sentences, "
            "then output a minimal unified diff (`--- a/rate_limiter.py` / `+++ b/rate_limiter.py`) with 3 lines of context "
            "instead of repeating the whole file."}],
    },
    "toolcall": {
        "max_tokens": 600,
        "modes": ("greedy", "sampled"),
        "tools": AGENT_TOOLS,
        "messages": [
            {"role": "system", "content": AGENT_SYS},
            {"role": "user", "content":
                "Create tools/check_ports.py: a script that takes host:port pairs as arguments, tries a "
                "TCP connect to each with a 2 second timeout, prints one line for each with OK or FAIL and the time it took, "
                "and exits 1 if any failed. Write the file with the write_file tool now."},
        ],
    },
    "toolcall-fixed400": {
        "max_tokens": 400,
        "modes": ("greedy",),
        "tools": AGENT_TOOLS,
        "messages": [
            {"role": "system", "content": AGENT_SYS},
            {"role": "user", "content":
                "Create tools/http_health_probe.py: a complete Python 3.12 CLI tool using only the standard library "
                "that accepts multiple URLs, `--timeout`, `--retries`, `--expect-status`, `--json-out`, and `--concurrency`, "
                "measures DNS/TCP/TTFB/total latency with exponential backoff, prints an aligned table plus exit codes, "
                "and includes 8 unit tests using unittest.mock at the bottom. Write the file with the write_file tool now."},
        ],
    },
    "think": {
        "max_tokens": 1500,
        "modes": ("greedy", "sampled"),
        "think": True,
        "messages": [{"role": "user", "content":
            "A home server has 4 disks of 8 TB. Compare RAID 10, RAIDZ1 and RAIDZ2 for it: usable space, how many "
            "disk failures each survives, and rebuild risk. Then recommend one for family photos that are also "
            "backed up off site, and say why in three sentences."}],
    },
    "topp095-chat": {
        "max_tokens": 700,
        "modes": ("topp",),
        "messages": [{"role": "user", "content":
            "Write a clear, thorough architectural guide (~550 words) explaining how Linux unified-memory APUs "
            "manage GTT page tables, CPU/GPU cache coherency, and demand-mapped KV caches for local LLM serving."}],
    },
    "minp005-coupled": {
        "max_tokens": 700,
        "modes": ("minp",),
        "messages": [{"role": "user", "content":
            "Write a complete Python 3.12 module implementing a lock-free-read copy-on-write routing table with "
            "longest-prefix CIDR matching for IPv4 and IPv6, type hints, docstrings, and six pytest unit tests. "
            "Output Python code only."}],
    },
}

SWEEP_TASKS = [
    "an RFC-compliant INI & TOML-subset configuration parser supporting nested sections, multiline quoted strings, escape sequences, inline comments, type coercion, and line-numbered syntax error reporting",
    "an ISO-8601 calendar & business-day interval library supporting custom holiday calendars, timezone-aware half-day cutoffs, fiscal quarter rollups, and iterator slicing",
    "an async & sync exponential-backoff retry framework with decorrelated jitter, circuit-breaker state machine, per-exception predicates, and structured telemetry hooks",
    "a sandboxed virtual-path normalizer rejecting symlink escapes, Unicode confusable traversal, Windows/POSIX mixed separators, null bytes, and reserved device names",
    "a thread-safe sharded LRU+LFU segmented cache with monotonic TTL expiration, size-weighted eviction, stampede-coalescing loader locks, and hit-rate histograms",
    "a hierarchical token-bucket and leaky-bucket rate limiter supporting burst borrowing, per-tenant dynamic quotas, monotonic clock injection, and retry-after calculation",
    "a deterministic incremental DAG topological scheduler with Tarjan strongly-connected-component cycle diagnostics, priority tie-breaking, and critical-path analysis",
    "a streaming CRC32C, FNV-1a, and xxHash-style rolling buffer checksum module supporting chunked updates, state serialization, and bit-error test vectors",
]

DET_CASES = [
    ("math", False, 256, "Compute 47 * 70 + 15 step by step, then state the final integer."),
    ("code", False, 256, "Write a complete, idiomatic C++20 binary search function template over std::span<const T> returning std::optional<std::size_t>, plus 3 unit test assertions in main()."),
    ("logic", False, 256, "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Explain why the intuitive answer is wrong and solve algebraically."),
    ("json", False, 256, "Return a compact JSON object with keys \"primes\" (sorted array of all prime numbers below 15), \"count\", and \"sum\"."),
    ("hard_mod_math", True, 1500, "Find the remainder when 7^2026 + 13^2026 is divided by 100. Show the modular arithmetic clearly and end with ANSWER: <integer>."),
    ("hard_dag_json", True, 1500, "A directed graph has edges 0->1 (w=4), 0->2 (w=2), 2->1 (w=1), 1->3 (w=5), 2->3 (w=8), 2->4 (w=10), 3->4 (w=2). Compute the shortest path distance from 0 to every vertex 0..4 and return ONLY valid JSON {\"dist\":[d0,d1,d2,d3,d4],\"path_to_4\":[...]}."),
]


def det_hex(key: str, n: int = 8) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:n]


def parse_prom_metrics(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


class PhaseRunner:
    CPT = 3.129

    def __init__(self, args: argparse.Namespace):
        self.a = args
        self.out_dir = Path(args.out)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.out_dir / f"{args.phase_id}_{args.version}_r{args.round}.jsonl"
        self.log_f = open(self.jsonl_path, "w", encoding="utf-8")
        self.lock = threading.Lock()
        files = sorted(glob.glob(args.corpus))
        if not files:
            raise SystemExit(f"No corpus files match {args.corpus}")
        self.code = "".join(
            f"\n// FILE {os.path.basename(f)}\n" + open(f, errors="ignore").read()
            for f in files
        )

    def say(self, msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')} {self.a.phase_id}/{self.a.version}/r{self.a.round}] {msg}", flush=True)

    def slice_code(self, tokens: int, offset_tokens: int = 0) -> str:
        span = int(tokens * self.CPT)
        start = int(offset_tokens * self.CPT) % max(1, len(self.code) - span - 1)
        return self.code[start : start + span]

    def get_metrics(self) -> tuple[str, dict[str, float]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.a.port, timeout=15)
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        conn.close()
        return raw, parse_prom_metrics(raw)

    def chat(self, tag: str, body: dict, think: bool = False, record: bool = True) -> dict:
        req = dict(body, model=self.a.model, stream=True, stream_options={"include_usage": True})
        if think:
            req.setdefault("reasoning_effort", "medium")
        else:
            req.update(NOTHINK)
        payload = json.dumps(req).encode("utf-8")
        text, reason, calls, usage = [], [], {}, {}
        finish = None
        events = 0
        err = None
        t0 = time.monotonic()
        t_first = None
        t_last = None
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.a.port, timeout=600)
            conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                err = f"HTTP {resp.status}: {resp.read()[:400].decode('utf-8', 'replace')}"
            else:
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
                        usage = d["usage"]
                    for ch in d.get("choices") or []:
                        finish = ch.get("finish_reason") or finish
                        delta = ch.get("delta") or {}
                        got = False
                        rc = delta.get("reasoning_content") or delta.get("reasoning")
                        if rc:
                            reason.append(rc)
                            got = True
                        if delta.get("content"):
                            text.append(delta["content"])
                            got = True
                        for tc in delta.get("tool_calls") or []:
                            e = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                            f = tc.get("function") or {}
                            e["id"] = e["id"] or tc.get("id") or ""
                            e["name"] += f.get("name") or ""
                            e["arguments"] += f.get("arguments") or ""
                            got = True
                        if got:
                            events += 1
                            now = time.monotonic()
                            if t_first is None:
                                t_first = now
                            t_last = now
            conn.close()
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        t_end = time.monotonic()

        pt = usage.get("prompt_tokens", 0) or 0
        ct = usage.get("completion_tokens", 0) or 0
        dt = usage.get("draft_tokens", 0) or 0
        da = usage.get("draft_tokens_accepted", 0) or 0
        det = usage.get("prompt_tokens_details") or {}
        cached = det.get("cached_tokens", 0) or 0

        full_text = "".join(text)
        full_reason = "".join(reason)
        ordered_calls = [calls[k] for k in sorted(calls)]
        out_sig = hashlib.sha256(
            json.dumps({"text": full_text, "reason": full_reason, "calls": ordered_calls}, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

        raw_wall = t_end - t0
        raw_ttft = (t_first - t0) if t_first is not None else None
        raw_gen = (t_last - t_first) if (t_first is not None and t_last is not None) else None

        gen_tps = round((ct - 1) / raw_gen, 2) if (ct > 1 and raw_gen and raw_gen > 0) else 0.0
        wall_tps = round(ct / raw_wall, 2) if (ct > 0 and raw_wall > 0) else 0.0
        prefill_tps = round(pt / raw_ttft, 1) if (pt > 0 and raw_ttft and raw_ttft > 0) else 0.0

        rec = {
            "phase_id": self.a.phase_id,
            "version": self.a.version,
            "round": self.a.round,
            "tag": tag,
            "ts": time.time(),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "cached_tokens": cached,
            "draft_tokens": dt,
            "draft_tokens_accepted": da,
            "ttft_s": round(raw_ttft, 4) if raw_ttft is not None else None,
            "gen_s": round(raw_gen, 4) if raw_gen is not None else None,
            "wall_s": round(raw_wall, 4),
            "gen_tps": gen_tps,
            "wall_tps": wall_tps,
            "prefill_tps": prefill_tps,
            "finish": finish,
            "events": events,
            "output_sha256_16": out_sig,
            "error": err,
        }
        if record:
            with self.lock:
                self.log_f.write(json.dumps(rec) + "\n")
                self.log_f.flush()
        rec["_text"] = full_text
        rec["_calls"] = ordered_calls
        return rec

    def run_prefill(self, trials: list[int]) -> dict:
        out: dict[str, list[dict]] = {"8k": [], "32k": [], "100k": []}
        specs = [
            ("8k", 8000, trials),
            ("32k", 32000, trials),
            ("100k", 118000, [trials[0], trials[1]] if len(trials) >= 2 else trials),
        ]
        for bucket, tok_est, t_list in specs:
            if bucket == "100k" and self.a.round == 2:
                t_list = [trials[0]]
            for t in t_list:
                doc = self.slice_code(tok_est, offset_tokens=37000 * (t % 3) + 5000 + (11000 if t >= 3 else 0))
                nonce = det_hex(f"prefill-{bucket}-t{t}", 12)
                msgs = [
                    {"role": "system", "content": "You are a code reviewer."},
                    {"role": "user", "content": f"// bench run abba-{bucket}-t{t}-{nonce}\n{doc}\n\nReply with the single word OK."},
                ]
                r = self.chat(f"prefill-{bucket}-t{t}", {"messages": msgs, "max_tokens": 4, **GREEDY})
                clean = {k: v for k, v in r.items() if not k.startswith("_")}
                out[bucket].append(clean)
                self.say(
                    f"prefill {bucket} t={t}: prompt={r['prompt_tokens']} ttft={r['ttft_s']:.4f}s "
                    f"prefill_tps={r['prefill_tps']:.1f} tok/s err={r['error']}"
                )
        return out

    def run_decode(self, trials: list[int]) -> dict:
        out: dict[str, list[dict]] = {}
        mode_map = {
            "greedy": GREEDY,
            "sampled": SAMPLED,
            "topp": TOPP_ONLY,
            "minp": COUPLED_MINP,
        }
        for mode, samp in mode_map.items():
            for name, spec in DECODE_SPECS.items():
                if mode not in spec["modes"]:
                    continue
                key = f"{name}-{mode}"
                out[key] = []
                for t in trials:
                    nonce = det_hex(f"decode-{key}-t{t}", 8)
                    msgs = [dict(m) for m in spec["messages"]]
                    tgt_idx = spec.get("nonce_target", -1)
                    msgs[tgt_idx]["content"] = f"[request {nonce}] " + msgs[tgt_idx]["content"]
                    body = {"messages": msgs, "max_tokens": spec["max_tokens"], "seed": 100 + t, **samp}
                    if spec.get("tools"):
                        body["tools"] = spec["tools"]
                    r = self.chat(f"decode-{key}-t{t}", body, think=spec.get("think", False))
                    clean = {k: v for k, v in r.items() if not k.startswith("_")}
                    out[key].append(clean)
                    self.say(
                        f"decode {key:26s} t={t}: ct={r['completion_tokens']:4d} gen={r['gen_tps']:6.2f} "
                        f"wall={r['wall_tps']:6.2f} dt={r['draft_tokens']:3d} da={r['draft_tokens_accepted']:3d} "
                        f"finish={r['finish']} sig={r['output_sha256_16']}"
                    )

        # Ordinary 16k-context engineering analysis (no verbatim file copying)
        out["longctx16k-ordinary-greedy"] = []
        for t in trials:
            nonce = det_hex(f"longctx16k-t{t}", 8)
            ctx_doc = self.slice_code(16000, offset_tokens=15000 + 23000 * t)
            msgs = [
                {"role": "system", "content": "You are a principal C++ systems engineer. Explain architecture concisely in your own words without copying raw source blocks."},
                {"role": "user", "content": (
                    f"[review {nonce}]\n{ctx_doc}\n\n"
                    "Analyze the control flow, memory lifetime invariants, error handling, and concurrency "
                    "trade-offs in the code above in five structured technical paragraphs (no code blocks)."
                )},
            ]
            r = self.chat(f"decode-longctx16k-ordinary-greedy-t{t}", {"messages": msgs, "max_tokens": 500, "seed": 100 + t, **GREEDY})
            out["longctx16k-ordinary-greedy"].append({k: v for k, v in r.items() if not k.startswith("_")})
            self.say(
                f"decode {'longctx16k-ordinary-greedy':26s} t={t}: pt={r['prompt_tokens']} ct={r['completion_tokens']:4d} "
                f"ttft={r['ttft_s']:.3f}s gen={r['gen_tps']:6.2f} finish={r['finish']}"
            )
        return out

    def run_det_probes(self, trials: list[int]) -> dict:
        out: dict[str, list[dict]] = {c[0]: [] for c in DET_CASES}
        t_list = trials if self.a.round == 1 else [trials[0]]
        for t in t_list:
            for name, think, max_tok, prompt in DET_CASES:
                prefix = "" if t == 0 else f"[probe-{det_hex(f'{name}-t{t}', 6)}] "
                body = {
                    "temperature": 0,
                    "max_tokens": max_tok,
                    "messages": [{"role": "user", "content": prefix + prompt}],
                }
                r = self.chat(f"det-{name}-t{t}", body, think=think)
                clean = {k: v for k, v in r.items() if not k.startswith("_")}
                clean["answer_preview"] = r["_text"][:140]
                out[name].append(clean)
                self.say(
                    f"det {name:14s} t={t}: ct={r['completion_tokens']:4d} gen={r['gen_tps']:6.2f} "
                    f"wall={r['wall_tps']:6.2f} sig={r['output_sha256_16']}"
                )
        return out

    def run_agent(self, session_ids: list[int]) -> dict:
        sessions_out = []
        fixed_warm_out = []
        for s in session_ids:
            ctx = self.slice_code(28000, offset_tokens=60000 * (s % 2) + 11000 + (17000 if s >= 2 else 0))
            sess_nonce = det_hex(f"abba-agent-session-{s}", 12)
            msgs = [
                {"role": "system", "content": AGENT_SYS},
                {"role": "user", "content": (
                    f"Session abba-s{s}-{sess_nonce}. The unit test for prompt-cache reuse fails after a slot "
                    "switch. Here are the files I think matter. Find the bug and fix it.\n" + ctx
                )},
            ]
            turns = []
            for t in range(9):
                r = self.chat(f"agent-s{s}-t{t}", {"messages": msgs, "tools": AGENT_TOOLS, "max_tokens": 200, **GREEDY})
                turns.append({k: v for k, v in r.items() if not k.startswith("_")})
                if r.get("error"):
                    self.say(f"agent s={s} t={t} ERROR: {r['error']}")
                    break
                result = "```\n" + self.slice_code(1500, offset_tokens=200000 + 9000 * (s * 9 + t)) + "\n```"
                if r["_calls"]:
                    for i, c in enumerate(r["_calls"]):
                        c["id"] = c["id"] or f"call_{t}_{i}"
                    msgs.append({
                        "role": "assistant",
                        "content": r["_text"] or "",
                        "tool_calls": [
                            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                            for c in r["_calls"]
                        ],
                    })
                    for i, c in enumerate(r["_calls"]):
                        msgs.append({"role": "tool", "tool_call_id": c["id"], "content": result if i == 0 else "ok"})
                else:
                    msgs.append({"role": "assistant", "content": r["_text"] or "(no answer)"})
                    msgs.append({"role": "user", "content": "Here is the next file. Carry on.\n" + result})
                self.say(
                    f"agent s={s} t={t}: pt={r['prompt_tokens']} cached={r['cached_tokens']} "
                    f"ttft={r['ttft_s']:.3f}s wall={r['wall_s']:.3f}s ct={r['completion_tokens']} sig={r['output_sha256_16']}"
                )
            rf = self.chat(f"agent-s{s}-fixed64", {"messages": msgs, "tools": AGENT_TOOLS, "max_tokens": 64, **GREEDY})
            fixed_warm_out.append({k: v for k, v in rf.items() if not k.startswith("_")})
            self.say(
                f"agent s={s} fixed64: pt={rf['prompt_tokens']} cached={rf['cached_tokens']} "
                f"ttft={rf['ttft_s']:.3f}s wall={rf['wall_s']:.3f}s ct={rf['completion_tokens']} finish={rf['finish']}"
            )
            sessions_out.append({"session_id": s, "turns": turns})
        return {"sessions": sessions_out, "fixed64_warm_turns": fixed_warm_out}

    def _one_sweep_stream(self, i: int, n: int, sampled: bool, seed_or_trial: int) -> dict:
        task = SWEEP_TASKS[i % len(SWEEP_TASKS)]
        mode_str = "samp" if sampled else "grdy"
        nonce = det_hex(f"sweep-{mode_str}-n{n}-st{seed_or_trial}-i{i}", 8)
        body: dict = {
            "max_tokens": 400,
            "messages": [{
                "role": "user",
                "content": (
                    f"[bench {nonce}] Write a complete, self-contained Python 3.12 module (#{i+1}) implementing {task}. "
                    "Include exhaustive type annotations, docstrings for every class and method, edge-case validation, "
                    "and at least 12 thorough pytest unit tests covering normal, boundary, and error paths. Output Python code only."
                ),
            }],
        }
        stream_seed = (seed_or_trial + n * 10 + i) if sampled else 0
        if sampled:
            body.update({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": stream_seed})
        else:
            body["temperature"] = 0
        r = self.chat(f"sweep-{mode_str}-n{n}-st{seed_or_trial}-i{i}", body)
        return {
            "stream_idx": i,
            "seed": stream_seed,
            "ct": r["completion_tokens"],
            "finish": r["finish"],
            "ttft_s": r["ttft_s"] or 0.0,
            "wall_s": r["wall_s"],
            "gen_tps": r["gen_tps"],
            "draft_tokens": r["draft_tokens"],
            "draft_tokens_accepted": r["draft_tokens_accepted"],
            "output_sha256_16": r["output_sha256_16"],
            "error": r["error"],
        }

    def _run_sweep_group(self, n: int, sampled: bool, seed_or_trial: int) -> dict:
        rows: list[dict | None] = [None] * n

        def worker(idx: int) -> None:
            rows[idx] = self._one_sweep_stream(idx, n, sampled, seed_or_trial)

        t0 = time.monotonic()
        ths = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        wall = time.monotonic() - t0
        valid_rows = [r for r in rows if r is not None]
        toks = sum(r["ct"] for r in valid_rows)
        dt_tot = sum(r["draft_tokens"] for r in valid_rows)
        da_tot = sum(r["draft_tokens_accepted"] for r in valid_rows)
        ttft_max = max(r["ttft_s"] for r in valid_rows)
        decode_window = max(1e-6, wall - ttft_max)
        sustained_decode_tps = round(toks / decode_window, 1)
        mean_acc = round(100.0 * da_tot / dt_tot, 2) if dt_tot > 0 else 0.0
        rec = {
            "mode": "sampled" if sampled else "greedy",
            "concurrency": n,
            "seed_base": seed_or_trial if sampled else 0,
            "trial_id": seed_or_trial,
            "stream_seeds": [r["seed"] for r in valid_rows],
            "expected_completion_tokens": 400 * n,
            "total_completion_tokens": toks,
            "per_stream_completion_tokens": [r["ct"] for r in valid_rows],
            "per_stream_finish_reasons": [r["finish"] for r in valid_rows],
            "all_streams_full_budget": all(r["ct"] == 400 for r in valid_rows),
            "median_per_stream_gen_tps": round(statistics.median([r["gen_tps"] for r in valid_rows]), 2),
            "ttft_s_max": round(ttft_max, 3),
            "server_wall_s": round(wall, 3),
            "wall_aggregate_tps": round(toks / wall, 2),
            "sustained_decode_aggregate_tps": sustained_decode_tps,
            "draft_tokens_total": dt_tot,
            "draft_tokens_accepted_total": da_tot,
            "mean_acceptance_pct": mean_acc,
            "errors": sum(1 for r in valid_rows if r.get("error")),
        }
        self.say(
            f"sweep {rec['mode']:7s} n={n} seed/trial={seed_or_trial:4d}: "
            f"{toks:4d}/{400*n:4d} full={str(rec['all_streams_full_budget']):5s} "
            f"wall={rec['wall_aggregate_tps']:6.2f} dec={sustained_decode_tps:5.1f} "
            f"acc={mean_acc:5.2f}%"
        )
        return rec

    def run_sweeps(self, trials: list[int], sampled124_seeds: list[int], sampled8_seeds: list[int]) -> dict:
        out: dict = {
            "greedy": {"1": [], "2": [], "4": [], "8": []},
            "sampled": {"1": [], "2": [], "4": [], "8": []},
            "ab_short_conc": {"2": [], "4": []},
        }
        for t in trials:
            for n in (1, 2, 4, 8):
                out["greedy"][str(n)].append(self._run_sweep_group(n, False, t))
        for sb in sampled124_seeds:
            for n in (1, 2, 4):
                out["sampled"][str(n)].append(self._run_sweep_group(n, True, sb))
        for sb in sampled8_seeds:
            out["sampled"]["8"].append(self._run_sweep_group(8, True, sb))

        for t in trials:
            for n in (2, 4):
                rows: list[dict | None] = [None] * n

                def one_ab(idx: int) -> None:
                    nonce = det_hex(f"ab-conc{n}-t{t}-i{idx}", 8)
                    msgs = [{
                        "role": "user",
                        "content": (
                            f"[request {nonce}] Write a Python function number {idx + 1} of a utilities module: "
                            "pick a different useful task (parsing, dates, retries, paths), write it with a "
                            "docstring and three pytest tests. Output the code only."
                        ),
                    }]
                    rows[idx] = self.chat(f"ab-conc{n}-t{t}-i{idx}", {"messages": msgs, "max_tokens": 400, **GREEDY})

                t0 = time.monotonic()
                ths = [threading.Thread(target=one_ab, args=(i,)) for i in range(n)]
                for th in ths:
                    th.start()
                for th in ths:
                    th.join()
                wall = time.monotonic() - t0
                vrows = [r for r in rows if r is not None]
                toks = sum(r["completion_tokens"] for r in vrows)
                rec = {
                    "trial_id": t,
                    "concurrency": n,
                    "total_completion_tokens": toks,
                    "per_stream_completion_tokens": [r["completion_tokens"] for r in vrows],
                    "wall_s": round(wall, 3),
                    "total_tps": round(toks / wall, 2),
                    "per_stream_gen_tps": round(statistics.median([r["gen_tps"] for r in vrows]), 2),
                    "ttft_s_max": round(max(r["ttft_s"] or 0.0 for r in vrows), 3),
                    "errors": sum(1 for r in vrows if r.get("error")),
                }
                out["ab_short_conc"][str(n)].append(rec)
                self.say(f"ab-conc n={n} t={t}: toks={toks} wall={wall:.2f}s total_tps={rec['total_tps']:.2f}")
        return out

    def run(self) -> None:
        if self.a.round == 1:
            trials = [0, 1]
            agent_sessions = [0, 1]
            sampled124_seeds = [500, 700]
            sampled8_seeds = [500, 700, 900, 1100]
        else:
            trials = [2, 3]
            agent_sessions = [2, 3]
            sampled124_seeds = [900, 1100]
            sampled8_seeds = [1300, 1500, 1700, 1900]

        w = self.chat("warmup", {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 16, **GREEDY}, record=False)
        if w.get("error"):
            raise SystemExit(f"Warmup failed: {w['error']}")

        raw_m0, m0 = self.get_metrics()
        (self.out_dir / f"{self.a.phase_id}_{self.a.version}_r{self.a.round}_metrics_start.txt").write_text(raw_m0, encoding="utf-8")

        t_phase0 = time.time()
        prefill_res = self.run_prefill(trials)
        decode_res = self.run_decode(trials)
        det_res = self.run_det_probes(trials)
        agent_res = self.run_agent(agent_sessions)
        sweeps_res = self.run_sweeps(trials, sampled124_seeds, sampled8_seeds)
        elapsed_s = round(time.time() - t_phase0, 1)

        raw_m1, m1 = self.get_metrics()
        (self.out_dir / f"{self.a.phase_id}_{self.a.version}_r{self.a.round}_metrics_end.txt").write_text(raw_m1, encoding="utf-8")

        def mdelta(k: str) -> float:
            return round(m1.get(k, 0.0) - m0.get(k, 0.0), 3)

        s47_dt = sum(mdelta(f'gufo_slot_draft_tokens_total{{slot="{s}"}}') for s in range(4, 8))
        s47_da = sum(mdelta(f'gufo_slot_draft_accepted_tokens_total{{slot="{s}"}}') for s in range(4, 8))
        dt_all = mdelta("llamacpp:spec_decode_num_draft_tokens_total")
        da_all = mdelta("llamacpp:spec_decode_num_accepted_tokens_total")

        phase_summary = {
            "phase_id": self.a.phase_id,
            "version": self.a.version,
            "round": self.a.round,
            "elapsed_s": elapsed_s,
            "trials": trials,
            "sampled124_seeds": sampled124_seeds,
            "sampled8_seeds": sampled8_seeds,
            "prefill": prefill_res,
            "decode": decode_res,
            "det_probes": det_res,
            "agent": agent_res,
            "sweeps": sweeps_res,
            "mtp_metrics_delta": {
                "tokens_predicted_total": int(mdelta("llamacpp:tokens_predicted_total")),
                "num_drafts_total": int(mdelta("llamacpp:spec_decode_num_drafts_total")),
                "draft_tokens_total": int(dt_all),
                "accepted_tokens_total": int(da_all),
                "overall_acceptance_pct": round(100.0 * da_all / dt_all, 2) if dt_all > 0 else 0.0,
                "slots_4_to_7_draft_tokens": int(s47_dt),
                "slots_4_to_7_accepted_tokens": int(s47_da),
                "slots_4_to_7_acceptance_pct": round(100.0 * s47_da / s47_dt, 2) if s47_dt > 0 else 0.0,
            },
        }
        out_json = self.out_dir / f"{self.a.phase_id}_{self.a.version}_r{self.a.round}_summary.json"
        out_json.write_text(json.dumps(phase_summary, indent=2) + "\n", encoding="utf-8")
        self.log_f.close()
        self.say(f"COMPLETED phase in {elapsed_s}s -> {out_json.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=18735)
    ap.add_argument("--model", default="nemochonk-nano-95b-a7b")
    ap.add_argument("--phase-id", required=True, help="e.g. A1, B1, B2, A2")
    ap.add_argument("--version", required=True, help="e.g. v0.7.2 or v0.8.0")
    ap.add_argument("--round", type=int, choices=(1, 2), required=True)
    ap.add_argument("--corpus", default="/opt/llama/src/upstream/src/*.cpp")
    ap.add_argument("--out", required=True)
    PhaseRunner(ap.parse_args()).run()


if __name__ == "__main__":
    main()
