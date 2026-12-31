#!/usr/bin/env python3
"""Counterbalanced A/B/B/A full-budget concurrency & pure top-p supplement for Strigid v0.7.2 vs v0.8.0.

Why this supplement exists:
  In `v0.7.2` (PR #11), `enable_thinking: false` strictly enforces `reasoning_budget = 0` (0 thinking tokens).
  Because all 400 tokens in `abba_validate_v080.py`'s `SWEEP_TASKS` are now pure Python code rather than
  ~180 `[THINK]` tokens + ~220 code tokens, 1-2 concise tasks finished naturally (`finish=stop`) around
  250-350 tokens, leaving only 1/4 `greedy n=8` trials and 1/8 `sampled n=8` seeds at full 3,200/3,200 budget,
  and 3/4 `topp095-chat-topp` prose trials stopped under 700 tokens.

  To satisfy Strigid's strict full-budget benchmark regime ("every stream must reach its full token budget" +
  multi-seed paired medians/ranges), this supplement uses long multi-class code specifications (~900-1,200
  tokens natural length) capped at `max_tokens=400` (sweeps) and `max_tokens=700` (single-stream pure `top_p`),
  run in the exact same counterbalanced 4-phase clean-boot A1 -> B1 -> B2 -> A2 protocol:
    - Single-stream `topp095-code` (`temperature=0.8, top_p=0.95`, NO `top_k`, `max_tokens=700`): 4 paired trials
    -Single-stream `topp095-coupled-compare` (`temperature=1.0, top_p=0.95`, NO `top_k`, `max_tokens=700`): 4 paired trials
    - `greedy` concurrency `n=4` (`1,600` tok) & `n=8` (`3,200` tok): 4 paired trials (`t=0..3`)
    - `sampled` (`T=1.0, top_p=0.95, top_k=20`) `n=8` (`3,200` tok): 6 paired seeds (`500, 700, 900, 1100, 1300, 1500`)
    - `topp_only` (`T=0.8, top_p=0.95`, NO `top_k`) `n=8` (`3,200` tok): 6 paired seeds (`500, 700, 900, 1100, 1300, 1500`)
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import statistics
import sys
import threading
import time
from pathlib import Path

NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}

LONG_TASKS = [
    "a complete RFC-compliant INI & TOML configuration parser and serializer with 4 classes (Lexer, ASTNode, Parser, Serializer), nested table/array-of-tables support, escape sequences, line/column error diagnostics, and 24 pytest unit tests",
    "a complete ISO-8601 calendar, recurrence-rule, and business-day interval engine with 4 classes (HolidayCalendar, BusinessClock, RecurrenceIter, FiscalSchedule), timezone-aware cutoffs, and 24 pytest unit tests",
    "a complete async and sync retry, hedging, and circuit-breaker resilience framework with 4 classes (BackoffPolicy, CircuitBreaker, HedgedExecutor, MetricsSink), decorrelated jitter, sliding failure windows, and 24 pytest unit tests",
    "a complete virtual-filesystem path sanitizer and capability-scoped directory jail with 4 classes (PathPolicy, JailRoot, SymlinkResolver, AuditLogger), Unicode normalization, traversal proofs, and 24 pytest unit tests",
    "a complete sharded W-TinyLFU + LRU segmented in-memory cache with 4 classes (CountMinSketch, SegmentedShard, StampedeFlight,SegmentedCache), monotonic TTL expiration, byte-budget eviction, and 24 pytest unit tests",
    "a complete hierarchical token-bucket and GCRA rate-limiting engine with 4 classes (MonotonicClock, GcraCell, TenantQuotaTree, RateLimitMiddleware), burst borrowing, retry-after headers, and 24 pytest unit tests",
    "a complete incremental DAG scheduler with Tarjan strongly-connected-component cycle reports, topological work-stealing queues, critical-path latency calculation, cancellation propagation, and 24 pytest unit tests",
    "a complete binary framing protocol codec with CRC32C, FNV-1a, varint headers, chunked ring-buffer reassembly, backpressure watermarks, corruption fault-injection helpers, and 24 pytest unit tests",
]


def det_hex(key: str, n: int = 8) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:n]


def chat_stream(port: int, model: str, body: dict) -> dict:
    req = dict(body, model=model, stream=True, stream_options={"include_usage": True}, **NOTHINK)
    payload = json.dumps(req).encode("utf-8")
    text, usage = [], {}
    finish = None
    err = None
    t0 = time.monotonic()
    t_first = None
    t_last = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            err = f"HTTP {resp.status}: {resp.read()[:300].decode('utf-8', 'replace')}"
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
                    if delta.get("content"):
                        text.append(delta["content"])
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
    raw_wall = t_end - t0
    raw_ttft = (t_first - t0) if t_first is not None else None
    raw_gen = (t_last - t_first) if (t_first is not None and t_last is not None) else None
    gen_tps = round((ct - 1) / raw_gen, 2) if (ct > 1 and raw_gen and raw_gen > 0) else 0.0
    wall_tps = round(ct / raw_wall, 2) if (ct > 0 and raw_wall > 0) else 0.0
    sig = hashlib.sha256("".join(text).encode("utf-8")).hexdigest()[:16]
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "draft_tokens": dt,
        "draft_tokens_accepted": da,
        "ttft_s": round(raw_ttft, 4) if raw_ttft is not None else None,
        "wall_s": round(raw_wall, 4),
        "gen_tps": gen_tps,
        "wall_tps": wall_tps,
        "finish": finish,
        "output_sha256_16": sig,
        "error": err,
    }


def run_phase(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_f = open(out_dir / f"FB_{args.phase_id}_{args.version}_r{args.round}.jsonl", "w", encoding="utf-8")
    lock = threading.Lock()

    def say(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')} FB-{args.phase_id}/{args.version}/r{args.round}] {msg}", flush=True)

    def logged_chat(tag: str, body: dict) -> dict:
        r = chat_stream(args.port, args.model, body)
        rec = {"phase_id": args.phase_id, "version": args.version, "round": args.round, "tag": tag, **r}
        with lock:
            jsonl_f.write(json.dumps(rec) + "\n")
            jsonl_f.flush()
        return rec

    w = chat_stream(args.port, args.model, {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 16, "temperature": 0})
    if w.get("error"):
        raise SystemExit(f"Warmup failed: {w['error']}")

    trials = [0, 1] if args.round == 1 else [2, 3]
    seeds = [500, 700, 900] if args.round == 1 else [1100, 1300, 1500]

    single_out: dict[str, list[dict]] = {"topp095-code-t08": [], "topp095-code-t10": []}
    for label, temp in (("topp095-code-t08", 0.8), ("topp095-code-t10", 1.0)):
        for t in trials:
            nonce = det_hex(f"fb-{label}-t{t}", 8)
            body = {
                "max_tokens": 700,
                "temperature": temp,
                "top_p": 0.95,
                "seed": 200 + t,
                "messages": [{
                    "role": "user",
                    "content": (
                        f"[req {nonce}] Write a complete, self-contained Python 3.12 module implementing "
                        "an MVCC snapshot-isolated in-memory key-value store with conflict detection, "
                        "garbage collection watermarks, range scans, serialization, exhaustive type hints "
                        "and docstrings, and 24 pytest unit tests. Output Python code only."
                    ),
                }],
            }
            r = logged_chat(f"{label}-t{t}", body)
            single_out[label].append(r)
            say(f"single {label:18s} t={t}: ct={r['completion_tokens']} gen={r['gen_tps']:.2f} wall={r['wall_tps']:.2f} dt={r['draft_tokens']} da={r['draft_tokens_accepted']} finish={r['finish']}")

    def run_sweep_group(mode: str, n: int, seed_or_trial: int) -> dict:
        rows: list[dict | None] = [None] * n

        def worker(idx: int) -> None:
            nonce = det_hex(f"fb-{mode}-n{n}-st{seed_or_trial}-i{idx}", 8)
            stream_seed = (seed_or_trial + n * 10 + idx) if mode != "greedy" else 0
            body: dict = {
                "max_tokens": 400,
                "messages": [{
                    "role": "user",
                    "content": (
                        f"[fb {nonce}] Write a complete, production-grade Python 3.12 module (#{idx+1}) implementing "
                        f"{LONG_TASKS[idx % len(LONG_TASKS)]}. Include full type annotations and docstrings on every "
                        "class and method. Output Python code only."
                    ),
                }],
            }
            if mode == "greedy":
                body["temperature"] = 0
            elif mode == "sampled":
                body.update({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": stream_seed})
            elif mode == "topp_only":
                body.update({"temperature": 0.8, "top_p": 0.95, "seed": stream_seed})
            r = logged_chat(f"sweep-{mode}-n{n}-st{seed_or_trial}-i{idx}", body)
            rows[idx] = {"stream_idx": idx, "seed": stream_seed, **r}

        t0 = time.monotonic()
        ths = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        wall = time.monotonic() - t0
        vrows = [r for r in rows if r is not None]
        toks = sum(r["completion_tokens"] for r in vrows)
        dt_tot = sum(r["draft_tokens"] for r in vrows)
        da_tot = sum(r["draft_tokens_accepted"] for r in vrows)
        ttft_max = max(r["ttft_s"] or 0.0 for r in vrows)
        dec_tps = round(toks / max(1e-6, wall - ttft_max), 1)
        acc = round(100.0 * da_tot / dt_tot, 2) if dt_tot > 0 else 0.0
        rec = {
            "mode": mode,
            "concurrency": n,
            "trial_id": seed_or_trial,
            "stream_seeds": [r["seed"] for r in vrows],
            "expected_completion_tokens": 400 * n,
            "total_completion_tokens": toks,
            "per_stream_completion_tokens": [r["completion_tokens"] for r in vrows],
            "all_streams_full_budget": all(r["completion_tokens"] == 400 for r in vrows),
            "median_per_stream_gen_tps": round(statistics.median([r["gen_tps"] for r in vrows]), 2),
            "ttft_s_max": round(ttft_max, 3),
            "server_wall_s": round(wall, 3),
            "wall_aggregate_tps": round(toks / wall, 2),
            "sustained_decode_aggregate_tps": dec_tps,
            "draft_tokens_total": dt_tot,
            "draft_tokens_accepted_total": da_tot,
            "mean_acceptance_pct": acc,
            "errors": sum(1 for r in vrows if r.get("error")),
        }
        say(f"sweep {mode:9s} n={n} st={seed_or_trial:4d}: {toks}/{400*n} full={rec['all_streams_full_budget']} wall={rec['wall_aggregate_tps']:.2f} dec={dec_tps:.1f} acc={acc:.2f}%")
        return rec

    sweeps_out = {"greedy": {"4": [], "8": []}, "sampled": {"8": []}, "topp_only": {"8": []}}
    for t in trials:
        sweeps_out["greedy"]["4"].append(run_sweep_group("greedy", 4, t))
        sweeps_out["greedy"]["8"].append(run_sweep_group("greedy", 8, t))
    for sb in seeds:
        sweeps_out["sampled"]["8"].append(run_sweep_group("sampled", 8, sb))
    for sb in seeds:
        sweeps_out["topp_only"]["8"].append(run_sweep_group("topp_only", 8, sb))

    jsonl_f.close()
    summary = {
        "phase_id": args.phase_id,
        "version": args.version,
        "round": args.round,
        "trials": trials,
        "seeds": seeds,
        "single": single_out,
        "sweeps": sweeps_out,
    }
    (out_dir / f"FB_{args.phase_id}_{args.version}_r{args.round}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    say("COMPLETED full-budget supplement phase")


def stats_summary(vals: list[float], ndigits: int = 2) -> dict:
    if not vals:
        return {}
    lo, hi = min(vals), max(vals)
    med = statistics.median(vals)
    return {
        "n": len(vals),
        "median": round(med, ndigits),
        "mean": round(statistics.mean(vals), ndigits),
        "min": round(lo, ndigits),
        "max": round(hi, ndigits),
        "spread": round(hi - lo, ndigits),
        "trials": [round(v, ndigits) for v in vals],
    }


def analyze(raw_dir: Path) -> None:
    a1 = json.loads((raw_dir / "FB_A1_v0.7.2_r1_summary.json").read_text())
    b1 = json.loads((raw_dir / "FB_B1_v0.8.0_r1_summary.json").read_text())
    b2 = json.loads((raw_dir / "FB_B2_v0.8.0_r2_summary.json").read_text())
    a2 = json.loads((raw_dir / "FB_A2_v0.7.2_r2_summary.json").read_text())

    out: dict = {"single_pure_topp": {}, "sweeps": {}}
    print("=== FULL-BUDGET SINGLE-STREAM PURE TOP-P (NO TOP-K) ===")
    for k in ("topp095-code-t08", "topp095-code-t10"):
        ra = a1["single"][k] + a2["single"][k]
        rb = b1["single"][k] + b2["single"][k]
        sa = stats_summary([r["gen_tps"] for r in ra], 2)
        sb = stats_summary([r["gen_tps"] for r in rb], 2)
        cta = [r["completion_tokens"] for r in ra]
        ctb = [r["completion_tokens"] for r in rb]
        d = round(100.0 * (sb["median"] - sa["median"]) / sa["median"], 2)
        out["single_pure_topp"][k] = {
            "v072_gen_tps": sa,
            "v080_gen_tps": sb,
            "v072_completion_tokens": cta,
            "v080_completion_tokens": ctb,
            "all_full_budget_700": all(c == 700 for c in cta + ctb),
            "median_delta_pct": d,
        }
        print(f"  {k:20s}: v0.7.2={sa['median']} [{sa['min']}..{sa['max']}] ct={cta} -> v0.8.0={sb['median']} [{sb['min']}..{sb['max']}] ct={ctb} | delta={d:+.2f}%")

    print("\n=== FULL-BUDGET MULTI-SEED CONCURRENCY SWEEPS ===")
    for mode, ns in (("greedy", ("4", "8")), ("sampled", ("8",)), ("topp_only", ("8",))):
        out["sweeps"][mode] = {}
        for n in ns:
            ra = a1["sweeps"][mode][n] + a2["sweeps"][mode][n]
            rb = b1["sweeps"][mode][n] + b2["sweeps"][mode][n]
            paired_full = [(x, y) for x, y in zip(ra, rb) if x["all_streams_full_budget"] and y["all_streams_full_budget"]]
            sa_w = stats_summary([x["wall_aggregate_tps"] for x, _ in paired_full], 2)
            sb_w = stats_summary([y["wall_aggregate_tps"] for _, y in paired_full], 2)
            sa_d = stats_summary([x["sustained_decode_aggregate_tps"] for x, _ in paired_full], 1)
            sb_d = stats_summary([y["sustained_decode_aggregate_tps"] for _, y in paired_full], 1)
            gains = [round(100.0 * (y["wall_aggregate_tps"] - x["wall_aggregate_tps"]) / x["wall_aggregate_tps"], 2) for x, y in paired_full]
            gs = stats_summary(gains, 2)
            md = round(100.0 * (sb_w["median"] - sa_w["median"]) / sa_w["median"], 2) if paired_full else None
            dd = round(100.0 * (sb_d["median"] - sa_d["median"]) / sa_d["median"], 2) if paired_full else None
            out["sweeps"][mode][n] = {
                "total_paired_runs": len(ra),
                "full_budget_paired_runs": len(paired_full),
                "full_budget_seeds_or_trials": [x["trial_id"] for x, _ in paired_full],
                "v072_wall_tps": sa_w,
                "v080_wall_tps": sb_w,
                "v072_sustained_decode_tps": sa_d,
                "v080_sustained_decode_tps": sb_d,
                "ratio_of_medians_wall_delta_pct": md,
                "ratio_of_medians_decode_delta_pct": dd,
                "paired_per_seed_wall_gain_pct": gs,
                "raw_v072_runs": ra,
                "raw_v080_runs": rb,
            }
            print(
                f"  {mode:9s} n={n} ({len(paired_full)}/{len(ra)} full {400*int(n)} tok): "
                f"v0.7.2={sa_w.get('median')} [{sa_w.get('min')}..{sa_w.get('max')}] (dec {sa_d.get('median')}) -> "
                f"v0.8.0={sb_w.get('median')} [{sb_w.get('min')}..{sb_w.get('max')}] (dec {sb_d.get('median')}) | "
                f"med_ratio={md}% | paired_seed_gain_med={gs.get('median')}% [{gs.get('min')}..{gs.get('max')}%]"
            )
    dest = raw_dir / "abba_fullbudget_supplement_report.json"
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {dest}")


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--analyze":
        analyze(Path(sys.argv[2]))
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=18735)
    ap.add_argument("--model", default="nemochonk-nano-95b-a7b")
    ap.add_argument("--phase-id", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--round", type=int, choices=(1, 2), required=True)
    ap.add_argument("--out", required=True)
    run_phase(ap.parse_args())


if __name__ == "__main__":
    main()
