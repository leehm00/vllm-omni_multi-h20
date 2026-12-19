# SPDX-License-Identifier: Apache-2.0
"""Aggregate Phase-2 (v2) H0-H3 shards (including H3FQ_a+H3FQ_b merge) into h20_v2_summary.{md,json}."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from h20_suite.h3_system_ortho_finaltest import aggregate_final36_rows
from h20_suite.h4_naive_baselines import aggregate_h4_eval_rows
from h20_suite.h4_public_datasets import _aggregate_public_rows
from h20_suite.run_h20_v2 import ALL_V2_1_SHARDS, ALL_V2_SHARDS, V2_2_PROBE_SHARDS


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _fmt_ci(ci: dict[str, Any] | None, *, digits: int = 4, suffix: str = "") -> str:
    if not ci or ci.get("mean") is None:
        return "-"
    m = float(ci["mean"])
    lo = float(ci["ci_low"])
    hi = float(ci["ci_high"])
    return f"{m:.{digits}f}{suffix} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _fmt_psnr_cols(a: dict[str, Any]) -> tuple[str, str, str]:
    mse_p = a.get("mse_psnr") if "mse_psnr" in a else a.get("psnr_mean")
    ex = a.get("exact_match_rate")
    fin_p = a.get("finite_psnr")
    if mse_p is None and ex is not None and float(ex) >= 0.999:
        ps_s = "Exact"
    elif mse_p is not None and float(mse_p) >= 998.0:
        ps_s = "Exact"
    elif mse_p is not None:
        ps_s = f"{float(mse_p):.2f}"
    else:
        ps_s = "-"
    fp_s = f"{float(fin_p):.2f}" if fin_p is not None else "-"
    ex_s = f"{100.0 * float(ex):.1f}%" if ex is not None else "-"
    return ps_s, fp_s, ex_s


def _render_val_table(title: str, obj: dict[str, Any]) -> list[str]:
    out = [f"### {title}", ""]
    out.append(f"- Cases: `{obj.get('n_cases')}` | Eval Points: `{obj.get('n_eval_points')}`")
    sc = obj.get("scorecard") or {}
    out.append(
        f"- Top-1 Sensitive-Ref Acc: `{sc.get('sensitive_ref_top1_acc')}` (`{sc.get('sensitive_ref_top1_counts')}`) | "
        f"Beats WholeBundle LPIPS: `{sc.get('beats_wholebundle_lpips')}` | Beats Within: `{sc.get('beats_within_lpips_or_speedup')}` | "
        f"Beats Random: `{sc.get('beats_random_lpips')}` | Beats Fixed-Ref0: `{sc.get('beats_fixed_ref0_lpips')}`"
    )
    out.extend(
        [
            "",
            "| Arm | N | MSE-PSNR | Fin-PSNR | Exact% | LPIPS [95% CI] | <=0.05 | dCLIP-T | dCLIP-I | dCLIP-I(min) | MAC Spd | E2E Spd [95% CI] | FB% |",
            "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|",
        ]
    )
    for a in obj.get("arm_summary", []):
        ps_s, fp_s, ex_s = _fmt_psnr_cols(a)
        dct = (a.get("delta_clip_t_ci") or {}).get("mean")
        dci = (a.get("delta_mean_ref_clip_i_ci") or {}).get("mean")
        dcm = (a.get("delta_min_ref_clip_i_ci") or {}).get("mean")
        out.append(
            f"| {a['arm']} | {a['n']} | {ps_s} | {fp_s} | {ex_s} | {_fmt_ci(a.get('lpips_ci'))} | "
            f"{a.get('lpips_pass_05', '-')} | {'-' if dct is None else f'{dct:+.4f}'} | "
            f"{'-' if dci is None else f'{dci:+.4f}'} | {'-' if dcm is None else f'{dcm:+.4f}'} | "
            f"{a.get('mac_speedup_mean', 1.0):.3f}x | {_fmt_ci(a.get('e2e_speedup_ci'), digits=3, suffix='x')} | "
            f"{100.0 * float(a.get('fallback_rate', 0.0)):.1f}% |"
        )
    out.append("")
    return out


def _render_final36_table(title: str, obj: dict[str, Any]) -> list[str]:
    out = [f"### {title}", ""]
    out.append(f"- Cases: `{obj.get('n_cases')}` | Eval Points: `{obj.get('n_eval_points')}`")
    out.extend(
        [
            "",
            "| Arm | N | MSE-PSNR | Fin-PSNR | Exact% | LPIPS [95% CI] | <=0.05 | dCLIP-T | dCLIP-I | E2E Spd [95% CI] | FB% |",
            "|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|",
        ]
    )
    for a in obj.get("arm_summary", []):
        ps_s, fp_s, ex_s = _fmt_psnr_cols(a)
        dct = (a.get("delta_clip_t_ci") or {}).get("mean")
        dci = (a.get("delta_mean_ref_clip_i_ci") or {}).get("mean")
        out.append(
            f"| {a['arm']} | {a['n']} | {ps_s} | {fp_s} | {ex_s} | {_fmt_ci(a.get('lpips_ci'))} | "
            f"{a.get('lpips_pass_05', '-')} | {'-' if dct is None else f'{dct:+.4f}'} | "
            f"{'-' if dci is None else f'{dci:+.4f}'} | {_fmt_ci(a.get('e2e_speedup_ci'), digits=3, suffix='x')} | "
            f"{100.0 * float(a.get('fallback_rate', 0.0)):.1f}% |"
        )
    cats = obj.get("category_breakdown") or []
    if cats:
        out.extend(
            [
                "",
                "| Category | Arm | N | Mean LPIPS | Mean E2E Spd |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for c in cats:
            out.append(
                f"| {c['category']} | {c['arm']} | {c['n']} | {c['mean_lpips'] if c['mean_lpips'] is not None else '-'} | {c['mean_e2e_speedup']:.3f}x |"
            )
    out.append("")
    return out


def summarize_v2_run_directory(run_dir: Path) -> dict[str, Path]:
    run_dir = Path(run_dir).expanduser().resolve()
    plan = _read_json(run_dir / "RUN_PLAN_V2.json") or {}
    shards: dict[str, dict[str, Any]] = {}
    for sid in (*ALL_V2_SHARDS, *ALL_V2_1_SHARDS, *V2_2_PROBE_SHARDS):
        obj = _read_json(run_dir / sid / "result.json")
        if obj is not None:
            shards[sid] = obj

    # Merge Qwen Final36 slices (H3FQ_a + H3FQ_b) when present & ok
    q_rows: list[dict[str, Any]] = []
    for q_sid in ("H3FQ_a", "H3FQ_b"):
        q_obj = shards.get(q_sid)
        if q_obj and q_obj.get("status") == "ok" and q_obj.get("rows"):
            q_rows.extend(q_obj["rows"])
    final36_qwen_merged = aggregate_final36_rows(q_rows, model_label="qwen-2509") if q_rows else None

    # Merge H4B Qwen Final36 slices (H4BQ_f36_a + H4BQ_f36_b) when present & ok
    q_h4_rows: list[dict[str, Any]] = []
    for q_sid in ("H4BQ_f36_a", "H4BQ_f36_b"):
        q_obj = shards.get(q_sid)
        if q_obj and q_obj.get("status") == "ok" and q_obj.get("rows"):
            q_h4_rows.extend(q_obj["rows"])
    final36_qwen_h4b_merged = (
        aggregate_h4_eval_rows(q_h4_rows, model_label="qwen-2509", split_label="Final36") if q_h4_rows else None
    )

    show_sids = (
        list(ALL_V2_SHARDS)
        + (list(ALL_V2_1_SHARDS) if any(s in shards for s in ALL_V2_1_SHARDS) else [])
        + (list(V2_2_PROBE_SHARDS) if any(s in shards for s in V2_2_PROBE_SHARDS) else [])
    )

    md: list[str] = [
        "# H20 Phase-2 (v2) Multi-Reference Multi-Round Summary",
        "",
        f"- **Run Dir**: `{run_dir}`",
        f"- **Host**: `{plan.get('host', 'unknown')}` | **Mode**: `{plan.get('mode', 'unknown')}`",
        "",
        "## Shard Execution Overview",
        "",
        "| Shard | Status | GPU | Wall(s) |",
        "|---|---|---|---:|",
    ]
    for sid in show_sids:
        s = shards.get(sid)
        if s is None:
            md.append(f"| {sid} | not_present | - | - |")
        else:
            md.append(
                f"| {sid} | `{s.get('status', '?')}` | {s.get('gpu_idx', '-')} | {s.get('wall_seconds', '-')} |"
            )
    md.append("")

    # H0
    h0 = shards.get("H0")
    if h0 and h0.get("status") == "ok":
        md.extend(["## H0: Fair Timing Audit, Packed Single-DMA INT8 & Online Parity", ""])
        md.extend(
            [
                "| Model | Res | Arm | Denoise(s) | Total(s) | Preload(s) | Overhead(ms) |",
                "|---|---:|---|---:|---:|---:|---:|",
            ]
        )
        for r in h0.get("audit1_fair_timing", []):
            md.append(
                f"| {r['model']} | {r['resolution']} | {r['arm']} | {r['denoise_s']:.4f} | "
                f"{r['total_request_s']:.4f} | {r['resident_preload_s']:.4f} | {r['overhead_vs_uninst_ms']:.2f} |"
            )
        md.extend(
            [
                "",
                "| Model | Res | Transfer Arm | Denoise(s) | H2D(MiB) | DMAs | CPU Stage(ms) | Launch(ms) | Wait(ms) | LPIPS |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in h0.get("audit2_int8_transfer", []):
            lp = "-" if r["lpips_to_native"] is None else f"{r['lpips_to_native']:.4f}"
            md.append(
                f"| {r['model']} | {r['resolution']} | {r['arm']} | {r['denoise_s']:.4f} | {r['h2d_mib']:.2f} | "
                f"{r['n_dma_calls']} | {r['cpu_stage_ms']:.2f} | {r['dma_launch_ms']:.2f} | {r['wait_event_ms']:.2f} | {lp} |"
            )
        md.extend(
            [
                "",
                "| Model | Res | Online Reuse | FB | Probe(ms) | PSNR Live/Static | Exact RGB | Passed |",
                "|---|---:|---|---|---:|---:|---|---|",
            ]
        )
        for r in h0.get("audit3_online_parity", []):
            md.append(
                f"| {r['model']} | {r['resolution']} | {r['reuse_refs']} | {r['fallback_mode']} | "
                f"{r['total_probe_ms']:.2f} | {r['psnr_live_vs_static']:.3f} | {r['exact_rgb_match']} | {r['passed']} |"
            )
        md.append("")

    # H1 Cal
    cal_items = [shards.get("H1F_cal"), shards.get("H1Q_cal")]
    if any(x and x.get("status") == "ok" for x in cal_items):
        md.extend(["## H1 Calibration: Frozen Cal12 Thresholds (Zero Leakage)", ""])
        for cobj in cal_items:
            if cobj and cobj.get("status") == "ok":
                cal = cobj["calibration"]
                oc = cal["online_cross"]
                tc = cal["teacache"]
                md.append(
                    f"- **{cobj['model']}**: `tau_reuse={oc['tau_reuse']}`, `tau_fallback={oc['tau_fallback']}`, "
                    f"`hetero={oc['always_keep_top1_fresh_if_hetero']}` (`Cal12`: {cal['online_cross_cal_summary']}) | "
                    f"`TeaCache`: `safe={tc['safe_thresh']}`, `fast={tc['fast_thresh']}`"
                )
        md.append("")

    # H1 Val
    h1f, h1q = shards.get("H1F"), shards.get("H1Q")
    if (h1f and h1f.get("status") == "ok") or (h1q and h1q.get("status") == "ok"):
        md.extend(["## H1 Validation: Val12 10-Arm Evaluation", ""])
        if h1f and h1f.get("status") == "ok":
            md.extend(_render_val_table("FLUX.2-klein-4B (Val12)", h1f))
        if h1q and h1q.get("status") == "ok":
            md.extend(_render_val_table("Qwen-2509 (Val12)", h1q))

    # H2
    for sid, label in (("H2F", "FLUX.2-klein-4B"), ("H2Q", "Qwen-2509")):
        h2 = shards.get(sid)
        if not (h2 and h2.get("status") == "ok"):
            continue
        md.extend([f"## {sid}: Unified Multi-Round Sessions & Anchor Pool ({label})", ""])
        md.extend(
            [
                "| Case | Res | K | Arm | Bank(MiB) | Cum(s) | Spd | Break-Even | Mean LPIPS | Worst LPIPS | FB% |",
                "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in h2.get("s12_sessions", []):
            md.append(
                f"| {r['case_id']} | {r['resolution']} | {r['k_refs']} | {r['arm']} | {r['bank_mib']:.1f} | "
                f"{r['cum_total_s']:.2f} | {r['amortized_speedup']:.3f}x | {r['break_even_round'] if r['break_even_round'] is not None else '-'} | "
                f"{r['mean_lpips'] if r['mean_lpips'] is not None else '-'} | {r['worst_lpips'] if r['worst_lpips'] is not None else '-'} | {100.0 * r['fallback_rate']:.1f}% |"
            )
        md.extend(["", "| Op / Swap | Dir | Arm | Reuse | FB | PSNR | LPIPS | Ghost dCLIP | E2E Spd |", "|---|---|---|---|---|---:|---:|---:|---:|"])
        for r in h2.get("s3_swap", []):
            md.append(
                f"| {r['swap_id']} | {r['direction']} | {r['arm']} | {r['reuse_refs']} | {r['fallback_mode']} | "
                f"{r['psnr']:.3f} | {r['lpips'] if r['lpips'] is not None else '-'} | {r['ghost_dclip'] if r['ghost_dclip'] is not None else '-'} | {r['e2e_speedup']:.3f}x |"
            )
        for r in h2.get("s4_dynamic", []):
            md.append(
                f"| {r['op']} | dyn | {r['arm']} | {r['reuse_refs']} | {r['fallback_mode']} | "
                f"{r['psnr']:.3f} | {r['lpips'] if r['lpips'] is not None else '-'} | {r['ghost_b_dclip'] if r['ghost_b_dclip'] is not None else '-'} | {r['e2e_speedup']:.3f}x |"
            )
        md.extend(["", "| Case | R | Pool Arm | Cum(s) | Spd | Mean LPIPS | Worst LPIPS | Promotions |", "|---|---:|---|---:|---:|---:|---:|---:|"])
        for r in h2.get("r10_pool", []):
            md.append(
                f"| {r['case_id']} | {r['rounds']} | {r['arm']} | {r['cum_total_s']:.2f} | {r['amortized_speedup']:.3f}x | "
                f"{r['mean_lpips']:.4f} | {r['worst_lpips']:.4f} | {r['anchor_promotions']} |"
            )
        md.append("")

    # H3S
    h3s = shards.get("H3S")
    if h3s and h3s.get("status") == "ok":
        md.extend(["## H3S: Real Host-RAM Eviction, 2-Session Contention & Orthogonal Composition", ""])
        md.extend(["| Budget(MiB) | Policy | Hits | Misses | Hit Rate | Evicted(MiB) | Recompute(s) |", "|---:|---|---:|---:|---:|---:|---:|"])
        for r in h3s.get("real_host_ram_eviction", []):
            md.append(
                f"| {r['ram_budget_mib']} | {r['policy']} | {r['hits']} | {r['misses']} | {100.0 * r['hit_rate']:.1f}% | {r['evicted_mib']:.1f} | {r['recompute_cost_s']:.2f} |"
            )
        md.extend(["", "| Res | BW | Contention Policy | Thr(req/s) | P95(s) | Overlap | FB% |", "|---:|---|---|---:|---:|---:|---:|"])
        for r in h3s.get("two_session_contention", []):
            md.append(
                f"| {r['resolution']} | {r['bw_label']} | {r['policy_label']} | {r['throughput_req_s']:.3f} | {r['p95_s']:.3f} | {100.0 * r['overlap_eff']:.1f}% | {100.0 * r['fallback_rate']:.1f}% |"
            )
        md.extend(["", "| Model | Case | Ortho Arm | PSNR | LPIPS | dCLIP-T | MAC Spd | E2E Spd |", "|---|---|---|---:|---:|---:|---:|---:|"])
        for r in h3s.get("orthogonal_composition", []):
            dct = "-" if r["delta_clip_t"] is None else f"{r['delta_clip_t']:+.4f}"
            lp_s = "-" if r["lpips"] is None else f"{r['lpips']:.4f}"
            md.append(
                f"| {r['model']} | {r['case_id']} | {r['arm']} | {r['psnr']:.3f} | {lp_s} | {dct} | {r['mac_speedup']:.3f}x | {r['e2e_speedup']:.3f}x |"
            )
        md.append("")

    # H3 Final36
    h3ff = shards.get("H3FF")
    if (h3ff and h3ff.get("status") == "ok") or final36_qwen_merged is not None:
        md.extend(["## H3 Final36: Strictly Frozen 36-Case Test-Set Generalization", ""])
        if h3ff and h3ff.get("status") == "ok":
            md.extend(_render_final36_table("FLUX.2-klein-4B (Final36)", h3ff))
        if final36_qwen_merged is not None:
            md.extend(_render_final36_table("Qwen-2509 (Final36 Merged H3FQ_a+H3FQ_b)", final36_qwen_merged))

    # H4B: Naive External Baselines Calibration & Eval (v2.1)
    h4_cals = [shards.get("H4B_cal_F"), shards.get("H4B_cal_Q")]
    if any(x and x.get("status") == "ok" for x in h4_cals):
        md.extend(["## H4B Calibration: Cal12 Frozen Naive Baselines (Cache-DiT / ToCa / RegionE / TeaCache)", ""])
        for cobj in h4_cals:
            if cobj and cobj.get("status") == "ok":
                cal = cobj["calibration"]
                md.append(
                    f"- **{cobj['model']}** (`v2_src={cal.get('v2_cal_source')}`): "
                    f"`Cache-DiT`: `safe={cal['cache_dit']['safe_thresh']}, fast={cal['cache_dit']['fast_thresh']}` | "
                    f"`ToCa`: `safe={cal['toca']['safe_fresh_ratio']}, fast={cal['toca']['fast_fresh_ratio']}` | "
                    f"`RegionE`: `{cal['regione'].get('partition_threshold') or cal['regione'].get('safe_cfg')}`"
                )
        md.append("")

    def _render_h4_section(title: str, obj: dict[str, Any]) -> list[str]:
        out = _render_final36_table(title, obj)
        pdeltas = obj.get("paired_deltas") or {}
        if pdeltas:
            out.extend(["| Paired Comparison | N | dLPIPS [95% CI] | dE2E Speedup [95% CI] |", "|---|---:|---|---|"])
            for k_cmp, pd in sorted(pdeltas.items()):
                out.append(
                    f"| {k_cmp} | {pd['n']} | {_fmt_ci(pd.get('delta_lpips_ci'))} | {_fmt_ci(pd.get('delta_e2e_speedup_ci'), digits=3, suffix='x')} |"
                )
            out.append("")
        return out

    h4bf = shards.get("H4BF")
    h4bq_v = shards.get("H4BQ_val")
    if (h4bf and h4bf.get("status") == "ok") or (h4bq_v and h4bq_v.get("status") == "ok") or final36_qwen_h4b_merged is not None:
        md.extend(
            [
                "## H4B: Calibrated-Naive External Baselines vs Online-PerRef (AlgoOnly & FullSystem)",
                "",
                "- External baseline regime: `Calibrated-Naive` (pure-PyTorch native `diffusers` without system opts; `Online-PerRef` CIs clustered by `case_id`).",
                "",
            ]
        )
        if h4bf and h4bf.get("status") == "ok":
            v12_f = aggregate_h4_eval_rows(h4bf["val12"]["rows"], model_label="flux2-klein-4b", split_label="Val12") if h4bf["val12"].get("rows") else h4bf["val12"]
            f36_f = aggregate_h4_eval_rows(h4bf["final36"]["rows"], model_label="flux2-klein-4b", split_label="Final36") if h4bf["final36"].get("rows") else h4bf["final36"]
            md.extend(_render_h4_section("FLUX.2-klein-4B (Val12)", v12_f))
            md.extend(_render_h4_section("FLUX.2-klein-4B (Final36)", f36_f))
        if h4bq_v and h4bq_v.get("status") == "ok":
            v12_q = aggregate_h4_eval_rows(h4bq_v["val12"]["rows"], model_label="qwen-2509", split_label="Val12") if h4bq_v["val12"].get("rows") else h4bq_v["val12"]
            md.extend(_render_h4_section("Qwen-2509 (Val12)", v12_q))
        if final36_qwen_h4b_merged is not None:
            md.extend(_render_h4_section("Qwen-2509 (Final36 Merged H4BQ_f36_a+H4BQ_f36_b)", final36_qwen_h4b_merged))

        r5_all = []
        if h4bf and h4bf.get("status") == "ok":
            r5_all.extend(h4bf.get("r5_sessions", []))
        if h4bq_v and h4bq_v.get("status") == "ok":
            r5_all.extend(h4bq_v.get("r5_sessions", []))
        if r5_all:
            md.extend(["### H4B R=5 Multi-Round Session Amortization", "", "| Model | Case | K | R | Arm | Cum(s) | Spd | Break-Even | Mean LPIPS | Worst LPIPS | FB% |", "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"])
            for r in r5_all:
                md.append(
                    f"| {r['model']} | {r['case_id']} | {r['k_refs']} | {r['rounds']} | {r['arm']} | "
                    f"{r['cum_total_s']:.2f} | {r['amortized_speedup']:.3f}x | {r['break_even_round'] if r['break_even_round'] is not None else '-'} | "
                    f"{r['mean_lpips'] if r['mean_lpips'] is not None else '-'} | {r['worst_lpips'] if r['worst_lpips'] is not None else '-'} | {100.0 * r['fallback_rate']:.1f}% |"
                )
            md.append("")

    # H4D: Optional Public Multi-Turn Datasets (MagicBrush / ImgEdit-Bench)
    h4d_items = [(sid, shards.get(sid)) for sid in ("H4DF", "H4DQ") if shards.get(sid) is not None]
    if h4d_items:
        md.extend(["## H4D: Public Multi-Turn Datasets (MagicBrush / ImgEdit-Bench, K=1 Fallback Boundary)", ""])
        for sid, h4d in h4d_items:
            assert h4d is not None
            if h4d.get("status") != "ok":
                md.append(f"- **{sid}**: `{h4d.get('status')}` ({h4d.get('reason', '')})")
                continue
            md.append(f"### {sid} ({h4d.get('datasets_found')})")
            md.extend(["", "| Dataset | Protocol | Arm | Sessions | MSE-PSNR | Fin-PSNR | Exact% | LPIPS | Amort Spd | FB% | C1-Hit% |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
            sum_rows = _aggregate_public_rows(h4d["rows"]) if h4d.get("rows") else h4d.get("summary", [])
            for sr in sum_rows:
                ps_s, fp_s, ex_s = _fmt_psnr_cols(sr)
                md.append(
                    f"| {sr['dataset']} | {sr['protocol']} | {sr['arm']} | {sr['n_sessions']} | {ps_s} | {fp_s} | {ex_s} | "
                    f"{sr['mean_lpips'] if sr['mean_lpips'] is not None else '-'} | {sr['mean_amortized_speedup']:.3f}x | "
                    f"{100.0 * float(sr.get('fallback_rate', 0.0)):.1f}% | {100.0 * float(sr.get('c1_hit_rate', 0.0)):.1f}% |"
                )
            md.append("")

    # H5: Plan A P2 Orthogonal Composition & K/Resolution Scaling Probes
    h5_items = [(sid, shards.get(sid)) for sid in V2_2_PROBE_SHARDS if shards.get(sid) is not None]
    if h5_items:
        md.extend(["## H5: Orthogonal Composition (Online-PerRef + CacheDiT) & K/Res Scaling Probes", ""])
        h5p = shards.get("H5Q_probe")
        if h5p is not None:
            if h5p.get("status") != "ok":
                md.append(f"- **H5Q_probe**: `{h5p.get('status')}` ({h5p.get('reason', '')})")
            else:
                tc_th = (h5p.get("teacache_conservative_cal") or {}).get("conservative_thresh")
                md.extend(
                    [
                        "### H5Q_probe: Qwen-2509 4-Arm Orthogonal Discriminator + TeaCache-Conservative",
                        "",
                        f"- **Cases**: `{h5p.get('n_cases')}` | **Eval Points**: `{h5p.get('n_eval_points')}` | **TeaCache-Conservative Thresh**: `{tc_th}` | **Go/No-Go**: `{h5p.get('go_no_go')}`",
                        "",
                        "| Arm | N | MSE-PSNR | Fin-PSNR | Exact% | LPIPS [95% CI] | <=0.05 | MAC Spd | Den Spd | E2E Spd [95% CI] | FB% | Skip% |",
                        "|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|",
                    ]
                )
                for a in h5p.get("arm_summary", []):
                    ps_s, fp_s, ex_s = _fmt_psnr_cols(a)
                    den_c = a.get("denoise_speedup_ci") or {}
                    den_s = f"{float(den_c['mean']):.3f}x" if den_c.get("mean") is not None else "-"
                    sk_s = f"{100.0 * float(a['cachedit_skip_rate']):.1f}%" if a.get("cachedit_skip_rate") is not None else "-"
                    md.append(
                        f"| {a['arm']} | {a['n']} | {ps_s} | {fp_s} | {ex_s} | {_fmt_ci(a.get('lpips_ci'))} | "
                        f"{a.get('lpips_pass_05', '-')} | {a['mac_speedup_mean']:.3f}x | {den_s} | "
                        f"{_fmt_ci(a.get('e2e_speedup_ci'), digits=3, suffix='x')} | {100.0 * float(a['fallback_rate']):.1f}% | {sk_s} |"
                    )
                md.append("")

        for sid in ("H5Q_scale", "H5F_scale"):
            h5s = shards.get(sid)
            if h5s is None:
                continue
            if h5s.get("status") != "ok":
                md.append(f"- **{sid}**: `{h5s.get('status')}` ({h5s.get('reason', '')})")
                continue
            md.extend(
                [
                    f"### {sid}: K=1..4 x 512/1024 Scaling",
                    "",
                    "| Res | K | Case | Arm | PSNR | LPIPS | Total(s) | Den Spd | E2E Spd | FB | H2D(MiB) |",
                    "|---:|---:|---|---|---:|---:|---:|---:|---:|---|---:|",
                ]
            )
            for r in h5s.get("rows", []):
                ps_s = "Exact" if r.get("exact_match") else f"{float(r['psnr']):.2f}"
                lp_s = f"{float(r['lpips']):.4f}" if r.get("lpips") is not None else "-"
                md.append(
                    f"| {r['resolution']} | {r['k_refs']} | {r['case_id']} | {r['arm']} | {ps_s} | {lp_s} | "
                    f"{float(r['total_request_s']):.2f} | {float(r['denoise_speedup']):.3f}x | {float(r['e2e_speedup']):.3f}x | "
                    f"{r.get('fallback_mode', 'none')} | {float(r.get('h2d_mib', 0.0)):.1f} |"
                )
            md.append("")

    summary_json = {
        "run_dir": str(run_dir),
        "plan": plan,
        "shards": shards,
        "final36_qwen_merged": final36_qwen_merged,
        "final36_qwen_h4b_merged": final36_qwen_h4b_merged,
    }
    json_path = run_dir / "h20_v2_summary.json"
    md_path = run_dir / "h20_v2_summary.md"
    json_path.write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    md_path.write_text("\n".join(md).rstrip() + "\n", encoding="utf-8")
    return {"summary_json": json_path, "summary_md": md_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a Phase-2 (v2) H20 run directory")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    out = summarize_v2_run_directory(args.run_dir)
    print(json.dumps({k: str(v) for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
