#!/usr/bin/env python3
"""Counterbalanced A/B/B/A full-budget multi-seed 4/8-stream sweep validator (default thinking effort).

In `v0.7.2+`, `enable_thinking: false` enforces `reasoning_budget = 0` (`[THINK][/THINK]`) for short
auxiliary tasks, which causes reasoning-trained NemoChonk to occasionally finish complex multi-class
requests early (`finish=stop` under 400 tokens). Real multi-user chat and coding sessions run with the
server's default concise thinking tier (`STRIGID_NEMOCHONK_DEFAULT_EFFORT=low`, `enable_thinking` omitted),
where every stream reliably fills its full 400-token budget (`1,600/1,600` at `n=4`, `3,200/3,200` at `n=8`).

Protocol:
  Phase 1 (A1): v0.7.2 (60be216c), round=1 (trials [0, 1], seeds [500, 700, 900])
  Phase 2 (B1): v0.8.0,            round=1 (trials [0, 1], seeds [500, 700, 900])
  Phase 3 (B2): v0.8.0,            round=2 (trials [2, 3], seeds [1100, 1300, 1500])
  Phase 4 (A2): v0.7.2 (60be216c), round=2 (trials [2, 3], seeds [1100, 1300, 1500])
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


def det_hex(key: str, n: int = 8) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:n]


def chat_stream(port: int, model: str, body: dict) -> dict:
    req = dict(body, model=model, stream=True, stream_options={"include_usage": True})
    payload = json.dumps(req).encode("utf-8")
    text, reason, usage = [], [], {}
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
                    got = False
                    rc = delta.get("reasoning_content") or delta.get("reasoning")
                    if rc:
                        reason.append(rc)
                        got = True
                    if delta.get("content"):
                        text.append(delta["content"])
                        got = True
                    if got:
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
    sig = hashlib.sha256(("".join(reason) + "\n" + "".join(text)).encode("utf-8")).hexdigest()[:16]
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
    jsonl_f = open(out_dir / f"FBSWEEP_{args.phase_id}_{args.version}_r{args.round}.jsonl", "w", encoding="utf-8")
    lock = threading.Lock()

    def say(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')} FBSWEEP-{args.phase_id}/{args.version}/r{args.round}] {msg}", flush=True)

    def logged_chat(tag: str, body: dict) -> dict:
        r = chat_stream(args.port, args.model, body)
        rec = {"phase_id": args.phase_id, "version": args.version, "round": args.round, "tag": tag, **r}
        with lock:
            jsonl_f.write(json.dumps(rec) + "\n")
            jsonl_f.flush()
        return rec

    w = chat_stream(
        args.port,
        args.model,
        {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 16, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}},
    )
    if w.get("error"):
        raise SystemExit(f"Warmup failed: {w['error']}")

    trials = [0, 1] if args.round == 1 else [2, 3]
    seeds = [500, 700, 900] if args.round == 1 else [1100, 1300, 1500]

    def run_sweep_group(mode: str, n: int, seed_or_trial: int) -> dict:
        rows: list[dict | None] = [None] * n

        def worker(idx: int) -> None:
            nonce = det_hex(f"fbsw-{mode}-n{n}-st{seed_or_trial}-i{idx}", 8)
            stream_seed = (seed_or_trial + n * 10 + idx) if mode != "greedy" else 0
            body: dict = {
                "max_tokens": 400,
                "messages": [{
                    "role": "user",
                    "content": (
                        f"[bench {nonce}] Write a complete, self-contained Python 3.12 module (#{idx+1}) implementing "
                        f"{SWEEP_TASKS[idx % len(SWEEP_TASKS)]}. Include exhaustive type annotations, docstrings for "
                        "every class and method, edge-case validation, and at least 12 thorough pytest unit tests "
                        "covering normal, boundary, and error paths. Output Python code only."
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

    sweeps_out = {"greedy": {"2": [], "4": [], "8": []}, "sampled": {"8": []}, "topp_only": {"8": []}}
    for t in trials:
        sweeps_out["greedy"]["2"].append(run_sweep_group("greedy", 2, t))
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
        "sweeps": sweeps_out,
    }
    (out_dir / f"FBSWEEP_{args.phase_id}_{args.version}_r{args.round}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    say("COMPLETED full-budget default-effort sweep phase")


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
    a1 = json.loads((raw_dir / "FBSWEEP_A1_v0.7.2_r1_summary.json").read_text())
    b1 = json.loads((raw_dir / "FBSWEEP_B1_v0.8.0_r1_summary.json").read_text())
    b2 = json.loads((raw_dir / "FBSWEEP_B2_v0.8.0_r2_summary.json").read_text())
    a2 = json.loads((raw_dir / "FBSWEEP_A2_v0.7.2_r2_summary.json").read_text())

    out: dict = {"sweeps": {}}
    print("=== FULL-BUDGET DEFAULT-EFFORT MULTI-SEED CONCURRENCY SWEEPS ===")
    for mode, ns in (("greedy", ("2", "4", "8")), ("sampled", ("8",)), ("topp_only", ("8",))):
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
    dest = raw_dir / "abba_fullbudget_sweeps_report.json"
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
