#!/usr/bin/env python3
"""Aggregate and cross-check all 4 paired A/B/B/A validation phases (A1, B1, B2, A2) for v0.7.2 vs v0.8.0."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def stats_summary(vals: list[float], ndigits: int = 2) -> dict:
    if not vals:
        return {}
    lo = min(vals)
    hi = max(vals)
    med = statistics.median(vals)
    mean = statistics.mean(vals)
    spread = hi - lo
    spread_pct = (100.0 * spread / med) if med else 0.0
    return {
        "n": len(vals),
        "median": round(med, ndigits),
        "mean": round(mean, ndigits),
        "min": round(lo, ndigits),
        "max": round(hi, ndigits),
        "spread": round(spread, ndigits),
        "spread_pct": round(spread_pct, 2),
        "trials": [round(v, ndigits) for v in vals],
    }


def main() -> int:
    raw_dir = Path(sys.argv[1])
    a1 = json.loads((raw_dir / "A1_v0.7.2_r1_summary.json").read_text())
    b1 = json.loads((raw_dir / "B1_v0.8.0_r1_summary.json").read_text())
    b2 = json.loads((raw_dir / "B2_v0.8.0_r2_summary.json").read_text())
    a2 = json.loads((raw_dir / "A2_v0.7.2_r2_summary.json").read_text())

    report: dict = {
        "protocol": "Strict counterbalanced A1 (v0.7.2 r1) -> B1 (v0.8.0 r1) -> B2 (v0.8.0 r2) -> A2 (v0.7.2 r2) on identical weights, flags, prompts, seeds, and clean-boot settled thermals",
        "prefill": {},
        "decode": {},
        "det_probes": {},
        "agent": {},
        "sweeps": {"greedy": {}, "sampled": {}, "ab_short_conc": {}},
        "mtp_acceptance": {},
    }

    print("=== 1. COLD PREFILL (A1+A2 vs B1+B2) ===")
    for bucket in ("8k", "32k", "100k"):
        rows_a = a1["prefill"][bucket] + a2["prefill"][bucket]
        rows_b = b1["prefill"][bucket] + b2["prefill"][bucket]
        sa = stats_summary([r["prefill_tps"] for r in rows_a], 1)
        sb = stats_summary([r["prefill_tps"] for r in rows_b], 1)
        pta = [r["prompt_tokens"] for r in rows_a]
        ptb = [r["prompt_tokens"] for r in rows_b]
        delta = round(100.0 * (sb["median"] - sa["median"]) / sa["median"], 2)
        report["prefill"][bucket] = {
            "prompt_tokens_v072": pta,
            "prompt_tokens_v080": ptb,
            "prompt_tokens_identical": pta == ptb,
            "v072": sa,
            "v080": sb,
            "ttft_v072_s": [r["ttft_s"] for r in rows_a],
            "ttft_v080_s": [r["ttft_s"] for r in rows_b],
            "median_delta_pct": delta,
        }
        print(
            f"  {bucket:4s}: v0.7.2 med={sa['median']:6.1f} [{sa['min']:.1f}..{sa['max']:.1f}] (pt={pta}) -> "
            f"v0.8.0 med={sb['median']:6.1f} [{sb['min']:.1f}..{sb['max']:.1f}] (pt={ptb}) | delta={delta:+.2f}%"
        )

    print("\n=== 2. SINGLE-STREAM DECODE (4 PAIRED A/B/B/A TRIALS PER WORKLOAD) ===")
    for key in a1["decode"]:
        rows_a = a1["decode"][key] + a2["decode"][key]
        rows_b = b1["decode"][key] + b2["decode"][key]
        sa = stats_summary([r["gen_tps"] for r in rows_a], 2)
        sb = stats_summary([r["gen_tps"] for r in rows_b], 2)
        wa = stats_summary([r["wall_tps"] for r in rows_a], 2)
        wb = stats_summary([r["wall_tps"] for r in rows_b], 2)
        cta = [r["completion_tokens"] for r in rows_a]
        ctb = [r["completion_tokens"] for r in rows_b]
        siga = [r["output_sha256_16"] for r in rows_a]
        sigb = [r["output_sha256_16"] for r in rows_b]
        fina = [r["finish"] for r in rows_a]
        finb = [r["finish"] for r in rows_b]
        delta = round(100.0 * (sb["median"] - sa["median"]) / sa["median"], 2)
        wdelta = round(100.0 * (wb["median"] - wa["median"]) / wa["median"], 2)
        report["decode"][key] = {
            "v072_gen_tps": sa,
            "v080_gen_tps": sb,
            "v072_wall_tps": wa,
            "v080_wall_tps": wb,
            "v072_completion_tokens": cta,
            "v080_completion_tokens": ctb,
            "v072_finish_reasons": fina,
            "v080_finish_reasons": finb,
            "token_counts_identical": cta == ctb,
            "outputs_byte_identical": siga == sigb,
            "median_gen_delta_pct": delta,
            "median_wall_delta_pct": wdelta,
        }
        print(
            f"  {key:28s}: v0.7.2={sa['median']:6.2f} [{sa['min']:6.2f}..{sa['max']:6.2f}] ct={cta} -> "
            f"v0.8.0={sb['median']:6.2f} [{sb['min']:6.2f}..{sb['max']:6.2f}] ct={ctb} | "
            f"delta={delta:+6.2f}% | byte_eq={siga == sigb}"
        )

    print("\n=== 3. DETERMINISTIC 6-PROMPT PROBES (3 PAIRED A/B/B/A TRIALS) ===")
    for key in a1["det_probes"]:
        rows_a = a1["det_probes"][key] + a2["det_probes"][key]
        rows_b = b1["det_probes"][key] + b2["det_probes"][key]
        sa = stats_summary([r["gen_tps"] for r in rows_a], 2)
        sb = stats_summary([r["gen_tps"] for r in rows_b], 2)
        cta = [r["completion_tokens"] for r in rows_a]
        ctb = [r["completion_tokens"] for r in rows_b]
        siga = [r["output_sha256_16"] for r in rows_a]
        sigb = [r["output_sha256_16"] for r in rows_b]
        delta = round(100.0 * (sb["median"] - sa["median"]) / sa["median"], 2)
        report["det_probes"][key] = {
            "v072_gen_tps": sa,
            "v080_gen_tps": sb,
            "v072_completion_tokens": cta,
            "v080_completion_tokens": ctb,
            "outputs_byte_identical": siga == sigb,
            "median_gen_delta_pct": delta,
        }
        print(
            f"  {key:14s}: v0.7.2={sa['median']:6.2f} [{sa['min']:6.2f}..{sa['max']:6.2f}] ct={cta} -> "
            f"v0.8.0={sb['median']:6.2f} [{sb['min']:6.2f}..{sb['max']:6.2f}] ct={ctb} | "
            f"delta={delta:+6.2f}% | byte_eq={siga == sigb}"
        )

    print("\n=== 4. MULTI-TURN CODING AGENT (4 SESSIONS = 32 WARM TURNS + 4 FIXED-64 WARM TURNS) ===")
    sessa = a1["agent"]["sessions"] + a2["agent"]["sessions"]
    sessb = b1["agent"]["sessions"] + b2["agent"]["sessions"]
    warma = [t for s in sessa for t in s["turns"][1:]]
    warmb = [t for s in sessb for t in s["turns"][1:]]
    matched_pairs = [(x, y) for x, y in zip(warma, warmb) if x["completion_tokens"] == y["completion_tokens"]]
    fixa = a1["agent"]["fixed64_warm_turns"] + a2["agent"]["fixed64_warm_turns"]
    fixb = b1["agent"]["fixed64_warm_turns"] + b2["agent"]["fixed64_warm_turns"]

    all_walla = stats_summary([r["wall_s"] for r in warma], 3)
    all_wallb = stats_summary([r["wall_s"] for r in warmb], 3)
    all_ttfta = stats_summary([r["ttft_s"] for r in warma], 3)
    all_ttftb = stats_summary([r["ttft_s"] for r in warmb], 3)
    ct_meda = statistics.median([r["completion_tokens"] for r in warma])
    ct_medb = statistics.median([r["completion_tokens"] for r in warmb])

    m_walla = stats_summary([x["wall_s"] for x, _ in matched_pairs], 3) if matched_pairs else {}
    m_wallb = stats_summary([y["wall_s"] for _, y in matched_pairs], 3) if matched_pairs else {}
    f_walla = stats_summary([r["wall_s"] for r in fixa], 3)
    f_wallb = stats_summary([r["wall_s"] for r in fixb], 3)
    f_ttfta = stats_summary([r["ttft_s"] for r in fixa], 3)
    f_ttftb = stats_summary([r["ttft_s"] for r in fixb], 3)

    report["agent"] = {
        "warm_turns_total": len(warma),
        "warm_turns_exact_token_matched": len(matched_pairs),
        "all_warm_v072_ct_median": ct_meda,
        "all_warm_v080_ct_median": ct_medb,
        "all_warm_v072_wall_s": all_walla,
        "all_warm_v080_wall_s": all_wallb,
        "all_warm_v072_ttft_s": all_ttfta,
        "all_warm_v080_ttft_s": all_ttftb,
        "all_warm_wall_delta_pct": round(100.0 * (all_wallb["median"] - all_walla["median"]) / all_walla["median"], 2),
        "token_matched_v072_wall_s": m_walla,
        "token_matched_v080_wall_s": m_wallb,
        "token_matched_wall_delta_pct": round(100.0 * (m_wallb["median"] - m_walla["median"]) / m_walla["median"], 2) if matched_pairs else None,
        "fixed64_v072_ct": [r["completion_tokens"] for r in fixa],
        "fixed64_v080_ct": [r["completion_tokens"] for r in fixb],
        "fixed64_v072_wall_s": f_walla,
        "fixed64_v080_wall_s": f_wallb,
        "fixed64_v072_ttft_s": f_ttfta,
        "fixed64_v080_ttft_s": f_ttftb,
        "fixed64_wall_delta_pct": round(100.0 * (f_wallb["median"] - f_walla["median"]) / f_walla["median"], 2),
    }
    print(f"  All 32 warm turns: v0.7.2 med wall={all_walla['median']:.3f}s (ttft={all_ttfta['median']:.3f}s, ct_med={ct_meda}) -> "
          f"v0.8.0 med wall={all_wallb['median']:.3f}s (ttft={all_ttftb['median']:.3f}s, ct_med={ct_medb}) | "
          f"delta={report['agent']['all_warm_wall_delta_pct']:+.2f}%")
    print(f"  Exact token-matched turns ({len(matched_pairs)}/{len(warma)}): "
          f"v0.7.2={m_walla.get('median')}s -> v0.8.0={m_wallb.get('median')}s | delta={report['agent']['token_matched_wall_delta_pct']}%")
    print(f"  Fixed-64 warm turns (4): v0.7.2={f_walla['median']:.3f}s ct={[r['completion_tokens'] for r in fixa]} -> "
          f"v0.8.0={f_wallb['median']:.3f}s ct={[r['completion_tokens'] for r in fixb]} | delta={report['agent']['fixed64_wall_delta_pct']:+.2f}%")

    print("\n=== 5. CONCURRENCY SWEEPS (FULL-BUDGET FILTERED & ALL-SEED TRANSPARENT) ===")
    for mode in ("greedy", "sampled"):
        for n in ("1", "2", "4", "8"):
            rows_a = a1["sweeps"][mode][n] + a2["sweeps"][mode][n]
            rows_b = b1["sweeps"][mode][n] + b2["sweeps"][mode][n]
            paired_full = [(x, y) for x, y in zip(rows_a, rows_b) if x["all_streams_full_budget"] and y["all_streams_full_budget"]]
            early = [
                {
                    "seed_or_trial": x["trial_id"],
                    "v072_tokens": x["total_completion_tokens"],
                    "v072_full": x["all_streams_full_budget"],
                    "v072_wall_tps": x["wall_aggregate_tps"],
                    "v080_tokens": y["total_completion_tokens"],
                    "v080_full": y["all_streams_full_budget"],
                    "v080_wall_tps": y["wall_aggregate_tps"],
                }
                for x, y in zip(rows_a, rows_b)
                if not (x["all_streams_full_budget"] and y["all_streams_full_budget"])
            ]
            sa_w = stats_summary([x["wall_aggregate_tps"] for x, _ in paired_full], 2)
            sb_w = stats_summary([y["wall_aggregate_tps"] for _, y in paired_full], 2)
            sa_d = stats_summary([x["sustained_decode_aggregate_tps"] for x, _ in paired_full], 1)
            sb_d = stats_summary([y["sustained_decode_aggregate_tps"] for _, y in paired_full], 1)
            per_seed_gains = [
                round(100.0 * (y["wall_aggregate_tps"] - x["wall_aggregate_tps"]) / x["wall_aggregate_tps"], 2)
                for x, y in paired_full
            ]
            med_delta = round(100.0 * (sb_w["median"] - sa_w["median"]) / sa_w["median"], 2) if paired_full else None
            dec_delta = round(100.0 * (sb_d["median"] - sa_d["median"]) / sa_d["median"], 2) if paired_full else None
            paired_gain_stats = stats_summary(per_seed_gains, 2) if per_seed_gains else {}
            report["sweeps"][mode][n] = {
                "total_paired_runs": len(rows_a),
                "full_budget_paired_runs": len(paired_full),
                "full_budget_seeds_or_trials": [x["trial_id"] for x, _ in paired_full],
                "early_stop_runs_excluded_from_headline": early,
                "v072_wall_tps": sa_w,
                "v080_wall_tps": sb_w,
                "v072_sustained_decode_tps": sa_d,
                "v080_sustained_decode_tps": sb_d,
                "ratio_of_medians_wall_delta_pct": med_delta,
                "ratio_of_medians_decode_delta_pct": dec_delta,
                "paired_per_seed_wall_gain_pct": paired_gain_stats,
                "raw_v072_runs": rows_a,
                "raw_v080_runs": rows_b,
            }
            print(
                f"  {mode:7s} n={n} ({len(paired_full)}/{len(rows_a)} full {400*int(n)} tok): "
                f"v0.7.2={sa_w.get('median')} [{sa_w.get('min')}..{sa_w.get('max')}] (dec {sa_d.get('median')}) -> "
                f"v0.8.0={sb_w.get('median')} [{sb_w.get('min')}..{sb_w.get('max')}] (dec {sb_d.get('median')}) | "
                f"med_ratio={med_delta}% | paired_seed_gain_med={paired_gain_stats.get('median')}% [{paired_gain_stats.get('min')}..{paired_gain_stats.get('max')}%]"
            )
            if early:
                print(f"    [early-stop excluded]: {early}")

    for n in ("2", "4"):
        ra = a1["sweeps"]["ab_short_conc"][n] + a2["sweeps"]["ab_short_conc"][n]
        rb = b1["sweeps"]["ab_short_conc"][n] + b2["sweeps"]["ab_short_conc"][n]
        sa = stats_summary([x["total_tps"] for x in ra], 2)
        sb = stats_summary([y["total_tps"] for y in rb], 2)
        d = round(100.0 * (sb["median"] - sa["median"]) / sa["median"], 2)
        report["sweeps"]["ab_short_conc"][n] = {
            "v072_total_tps": sa,
            "v080_total_tps": sb,
            "v072_tokens": [x["total_completion_tokens"] for x in ra],
            "v080_tokens": [y["total_completion_tokens"] for y in rb],
            "median_delta_pct": d,
        }
        print(f"  ab_short_conc n={n}: v0.7.2={sa['median']} {sa['trials']} -> v0.8.0={sb['median']} {sb['trials']} | delta={d:+.2f}%")

    print("\n=== 6. MATCHED PROMETHEUS MTP ACCEPTANCE (EXACT SAME WORKLOAD MIX) ===")
    ma_dt = a1["mtp_metrics_delta"]["draft_tokens_total"] + a2["mtp_metrics_delta"]["draft_tokens_total"]
    ma_da = a1["mtp_metrics_delta"]["accepted_tokens_total"] + a2["mtp_metrics_delta"]["accepted_tokens_total"]
    ma_tp = a1["mtp_metrics_delta"]["tokens_predicted_total"] + a2["mtp_metrics_delta"]["tokens_predicted_total"]
    ma_s47_dt = a1["mtp_metrics_delta"]["slots_4_to_7_draft_tokens"] + a2["mtp_metrics_delta"]["slots_4_to_7_draft_tokens"]
    ma_s47_da = a1["mtp_metrics_delta"]["slots_4_to_7_accepted_tokens"] + a2["mtp_metrics_delta"]["slots_4_to_7_accepted_tokens"]

    mb_dt = b1["mtp_metrics_delta"]["draft_tokens_total"] + b2["mtp_metrics_delta"]["draft_tokens_total"]
    mb_da = b1["mtp_metrics_delta"]["accepted_tokens_total"] + b2["mtp_metrics_delta"]["accepted_tokens_total"]
    mb_tp = b1["mtp_metrics_delta"]["tokens_predicted_total"] + b2["mtp_metrics_delta"]["tokens_predicted_total"]
    mb_s47_dt = b1["mtp_metrics_delta"]["slots_4_to_7_draft_tokens"] + b2["mtp_metrics_delta"]["slots_4_to_7_draft_tokens"]
    mb_s47_da = b1["mtp_metrics_delta"]["slots_4_to_7_accepted_tokens"] + b2["mtp_metrics_delta"]["slots_4_to_7_accepted_tokens"]

    acca = round(100.0 * ma_da / ma_dt, 2)
    accb = round(100.0 * mb_da / mb_dt, 2)
    s47_a = round(100.0 * ma_s47_da / ma_s47_dt, 2) if ma_s47_dt else 0.0
    s47_b = round(100.0 * mb_s47_da / mb_s47_dt, 2) if mb_s47_dt else 0.0
    report["mtp_acceptance"] = {
        "v072": {
            "tokens_predicted_total": ma_tp,
            "draft_tokens_total": ma_dt,
            "accepted_tokens_total": ma_da,
            "overall_acceptance_pct": acca,
            "slots_4_to_7_draft_tokens": ma_s47_dt,
            "slots_4_to_7_accepted_tokens": ma_s47_da,
            "slots_4_to_7_acceptance_pct": s47_a,
        },
        "v080": {
            "tokens_predicted_total": mb_tp,
            "draft_tokens_total": mb_dt,
            "accepted_tokens_total": mb_da,
            "overall_acceptance_pct": accb,
            "slots_4_to_7_draft_tokens": mb_s47_dt,
            "slots_4_to_7_accepted_tokens": mb_s47_da,
            "slots_4_to_7_acceptance_pct": s47_b,
        },
        "overall_delta_pp": round(accb - acca, 2),
        "slots_4_to_7_delta_pp": round(s47_b - s47_a, 2),
    }
    print(f"  v0.7.2 ({ma_tp} tok): {ma_da}/{ma_dt} = {acca:.2f}% (slots 4..7: {ma_s47_da}/{ma_s47_dt} = {s47_a:.2f}%)")
    print(f"  v0.8.0 ({mb_tp} tok): {mb_da}/{mb_dt} = {accb:.2f}% (slots 4..7: {mb_s47_da}/{mb_s47_dt} = {s47_b:.2f}%) | delta={accb - acca:+.2f} pp")

    out_path = raw_dir / "abba_aggregated_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
