# SPDX-License-Identifier: Apache-2.0
"""Aggregate Phase-2 (v2) H0-H3 shards (including H3FQ_a+H3FQ_b merge) into h20_v2_summary.{md,json}."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from h20_suite.h3_system_ortho_finaltest import aggregate_final36_rows
from h20_suite.h4_naive_baselines import aggregate_h4_eval_rows
from h20_suite.h4_public_datasets import _aggregate_public_rows
from h20_suite.h6_matrix_closure import aggregate_dense_eval_rows
from h20_suite.metrics import cluster_bootstrap_ci, summarize_psnr_mse
from h20_suite.run_h20_v2 import (
    ALL_V2_1_SHARDS,
    ALL_V2_3_SHARDS,
    ALL_V2_6_SHARDS,
    ALL_V2_SHARDS,
    V2_2_PROBE_SHARDS,
    V2_4_SUPP_SHARDS,
    V2_5_P0_GATE_SHARDS,
    V2_7_AGING_MAIN_SHARDS,
)


MAIN_TABLE_ARMS = (
    "Native",
    "Strong-Within-PerRef",
    "Cross-WholeBundle",
    "Online-PerRef-AlgoOnly",
    "Online-PerRef-FullSystem",
    "Online-PerRef-Aging",
    "Combined-Online+CacheDiT",
    "Combined-Online-Aging+CacheDiT",
    "TeaCache-Safe",
    "TeaCache-Conservative",
    "CacheDiT-Safe",
    "ToCa-Safe",
    "RegionE-Safe",
    "RegionE-4Step-NoAVD",
)
PUBLIC_TABLE_ARMS = (
    "Native",
    "Online-PerRef-AlgoOnly",
    "Online-PerRef-FullSystem",
    "Combined-Online+CacheDiT",
    "TeaCache-Safe",
    "CacheDiT-Safe",
    "ToCa-Safe",
    "RegionE-Safe",
    "RegionE-4Step-NoAVD",
)
MAIN_TABLE_MODELS = ("Qwen-Image-Edit-2509", "Qwen-Image-Edit-2509-Lightning-8Step", "FLUX.2-klein-4B", "OmniGen2")
CANONICAL_PUBLIC_DATASETS = ("MagicBrush", "ImgEdit")
CANONICAL_PUBLIC_PROTOCOLS = ("Chained-Anchored-MultiTurn", "FixedOrig-MultiRound")
CANONICAL_SCALE_PAIRS = tuple((res, k) for res in (512, 1024) for k in (1, 2, 3, 4))
STRUCTURALLY_NA_MODEL_ARMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("FLUX.2-klein-4B", "Combined-Online+CacheDiT"),
        ("FLUX.2-klein-4B", "Combined-Online-Aging+CacheDiT"),
        ("FLUX.2-klein-4B", "TeaCache-Conservative"),
        ("FLUX.2-klein-4B", "RegionE-Safe"),
        ("Qwen-Image-Edit-2509", "RegionE-4Step-NoAVD"),
        ("Qwen-Image-Edit-2509-Lightning-8Step", "RegionE-4Step-NoAVD"),
        ("OmniGen2", "RegionE-4Step-NoAVD"),
    }
)


def _normalise_arm(arm: Any) -> str:
    arm_s = str(arm or "")
    return {
        "Online-PerRef-AsyncPackedINT8": "Online-PerRef-FullSystem",
        "Online-PerRef": "Online-PerRef-FullSystem",
    }.get(arm_s, arm_s)


def _normalise_dataset_name(dataset: Any) -> str:
    ds_s = str(dataset or "")
    return {"ImgEdit-Bench": "ImgEdit"}.get(ds_s, ds_s)


def _rows_from_obj(obj: dict[str, Any] | None, *paths: str) -> list[dict[str, Any]]:
    if not obj or obj.get("status") not in (None, "ok"):
        return []
    for path in paths:
        cur: Any = obj
        for part in path.split("."):
            if not isinstance(cur, dict):
                cur = None
                break
            cur = cur.get(part)
        if isinstance(cur, list):
            return [r for r in cur if isinstance(r, dict)]
    return []


def _infer_round_idx(row: dict[str, Any]) -> int | None:
    r_idx = _coerce_round(row.get("round_idx"))
    if r_idx is not None:
        return r_idx
    eid = str(row.get("eval_id") or "")
    m = re.search(r"_r(\d+)$", eid)
    return int(m.group(1)) if m else None


def _aligned_final_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the common two-round Final36 evaluation points when round metadata exists."""
    with_round = [r for r in rows if _infer_round_idx(r) is not None]
    if not with_round:
        return list(rows)
    return [r for r in rows if _infer_round_idx(r) in (1, 2)]


def _merge_dedup_rows(
    row_groups: list[list[dict[str, Any]]],
    key_fn: Any,
) -> list[dict[str, Any]]:
    """Merge multi-shard row lists preserving deterministic order while keeping latest row per key."""
    merged: dict[Any, dict[str, Any]] = {}
    for group in row_groups:
        for row in group:
            merged[key_fn(row)] = row
    return list(merged.values())


def _eval_point_arm_key(row: dict[str, Any]) -> tuple[Any, str]:
    pt_key = row.get("eval_id")
    if pt_key is None:
        pt_key = (row.get("case_id"), row.get("round_idx"))
    return (pt_key, _normalise_arm(row.get("arm")))


def _count_unique_eval_points(rows: list[dict[str, Any]]) -> int:
    pts: set[Any] = set()
    for idx, row in enumerate(rows):
        pt = row.get("eval_id")
        if pt is None:
            cid = row.get("case_id")
            r_idx = row.get("round_idx")
            pt = (cid, r_idx) if (cid is not None or r_idx is not None) else idx
        pts.add(pt)
    return len(pts)


def _coerce_round(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _numeric(row: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = row.get(key)
        if value is None:
            continue
        try:
            value_f = float(value)
        except (TypeError, ValueError):
            continue
        if value_f == value_f:
            return value_f
    return None


def _is_h11_main_eligible(row: dict[str, Any]) -> bool:
    """True when an H11 row belongs in MAIN_TABLE_MATRIX (non-Native, 512px, non-diagnostic, non-swap, valid)."""
    arm = _normalise_arm(row.get("arm"))
    if not arm or arm == "Native":
        return False
    if bool(row.get("is_diagnostic_overcap", False)):
        return False
    if bool(row.get("is_swap_spot", False)) or bool(row.get("is_swap", False)):
        return False
    res = _coerce_round(row.get("resolution"))
    if res is not None and res != 512:
        return False
    if row.get("mechanism_valid") is False:
        return False
    return True


def _extend_arms(base_arms: tuple[str, ...], extra_rows_by_model: dict[str, list[dict[str, Any]]]) -> tuple[str, ...]:
    extras: list[str] = []
    seen = set(base_arms)
    for model in MAIN_TABLE_MODELS:
        for r in extra_rows_by_model.get(model, []):
            arm = _normalise_arm(r.get("arm"))
            if arm and arm not in seen:
                seen.add(arm)
                extras.append(arm)
    return (*base_arms, *extras) if extras else base_arms


def _arm_row_type(arm: str) -> str:
    if arm == "Native":
        return "Native"
    if arm.startswith(("Online", "Combined", "Expanded", "R5-Expanded")):
        return "Online"
    return "Baseline"


def _aggregate_matrix_arm(
    rows: list[dict[str, Any]],
    model: str,
    arm: str,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if (model, arm) in STRUCTURALLY_NA_MODEL_ARMS:
        na_row: dict[str, Any] = {
            "model": model,
            "method": arm,
            "arm": arm,
            "type": _arm_row_type(arm),
            "n": 0,
            "na": True,
            "mse_psnr": None,
            "finite_psnr": None,
            "exact_match_rate": None,
            "lpips": None,
            "lpips_ci": {"mean": None, "ci_low": None, "ci_high": None},
            "lpips_pass_05": "N/A",
            "delta_clip_t": None,
            "delta_clip_i": None,
            "clip_t": None,
            "clip_i": None,
            "min_clip_i": None,
            "clip_sim": None,
            "mac_speedup": None,
            "e2e_speedup": None,
            "e2e_speedup_ci": {"mean": None, "ci_low": None, "ci_high": None},
            "e2e_speedup_ratio_of_sums": None,
            "fallback_pct": None,
        }
        if extra_fields:
            na_row.update(extra_fields)
        return na_row
    items = [r for r in rows if _normalise_arm(r.get("arm")) == arm]
    psnr_values: list[float] = []
    mse_values: list[float] = []
    exact_flags: list[bool] = []
    have_psnr_signal = False
    for r in items:
        turn_mses = r.get("mses")
        turn_exacts = r.get("exact_flags")
        turn_psnrs = r.get("psnrs")
        if isinstance(turn_mses, list) and turn_mses:
            have_psnr_signal = True
            for j, m_v in enumerate(turn_mses):
                m_f = float(m_v)
                mse_values.append(m_f)
                ex_j = bool(turn_exacts[j]) if isinstance(turn_exacts, list) and j < len(turn_exacts) else (m_f <= 0.0)
                exact_flags.append(ex_j)
                if isinstance(turn_psnrs, list) and j < len(turn_psnrs) and turn_psnrs[j] is not None:
                    psnr_values.append(float(turn_psnrs[j]))
                else:
                    psnr_values.append(999.0 if (ex_j or m_f <= 0.0) else float(10.0 * math.log10(1.0 / m_f)))
            continue
        ex_r = r.get("exact_match")
        ex_rate = _numeric(r, "exact_match_rate")
        mse_r = _numeric(r, "mse")
        ps_r = _numeric(r, "psnr", "mse_psnr", "finite_psnr")
        if ex_r is True or (ex_rate is not None and ex_rate >= 0.9999) or (ps_r is not None and ps_r >= 998.0):
            have_psnr_signal = True
            psnr_values.append(999.0)
            mse_values.append(0.0 if mse_r is None else mse_r)
            exact_flags.append(True)
        elif ps_r is not None or mse_r is not None:
            have_psnr_signal = True
            if mse_r is None and ps_r is not None:
                mse_r = 10.0 ** (-ps_r / 10.0)
            if ps_r is None and mse_r is not None:
                ps_r = 999.0 if mse_r <= 0.0 else float(10.0 * math.log10(1.0 / mse_r))
            psnr_values.append(float(ps_r))
            mse_values.append(float(mse_r))
            exact_flags.append(bool(ex_r) if ex_r is not None else (mse_r <= 0.0))

    p_info = (
        summarize_psnr_mse(
            psnr_values,
            mse_values=mse_values if len(mse_values) == len(psnr_values) and mse_values else None,
            exact_flags=exact_flags if len(exact_flags) == len(psnr_values) else None,
        )
        if have_psnr_signal and psnr_values
        else {"mse_psnr": None, "finite_psnr": None, "exact_match_rate": None}
    )
    def _row_nat_key(r: dict[str, Any]) -> tuple[Any, ...]:
        return (
            r.get("shard"),
            r.get("model"),
            r.get("case_id"),
            r.get("eval_id") or r.get("prompt_key") or r.get("round_idx"),
            _coerce_round(r.get("resolution")),
            _coerce_round(r.get("k_refs")),
        )

    nat_tot_by_key: dict[tuple[Any, ...], float] = {}
    for r in rows:
        if _normalise_arm(r.get("arm")) == "Native":
            nt = _numeric(r, "total_request_s")
            if nt is not None and nt > 0.0:
                nat_tot_by_key[_row_nat_key(r)] = nt

    lp_by_case: dict[str, list[float]] = {}
    e2e_by_case: dict[str, list[float]] = {}
    dct: list[float] = []
    dci: list[float] = []
    abs_ct: list[float] = []
    abs_ci: list[float] = []
    abs_min_ci: list[float] = []
    abs_csim: list[float] = []
    macs: list[float] = []
    sum_nat_tot = 0.0
    sum_arm_tot = 0.0
    fb = 0.0
    for idx, row in enumerate(items):
        cid = str(row.get("case_id", row.get("eval_id", idx)))
        lp = _numeric(row, "lpips", "mean_lpips")
        if lp is not None:
            lp_by_case.setdefault(cid, []).append(lp)
        spd = _numeric(row, "e2e_speedup", "amortized_speedup", "speedup")
        if spd is not None:
            e2e_by_case.setdefault(cid, []).append(spd)
        arm_tot = _numeric(row, "total_request_s")
        if arm_tot is not None and arm_tot > 0.0:
            nat_tot_val = nat_tot_by_key.get(_row_nat_key(row))
            if nat_tot_val is None:
                nat_tot_val = _numeric(row, "native_total_request_s")
            if nat_tot_val is not None:
                sum_nat_tot += nat_tot_val
                sum_arm_tot += arm_tot
        value = _numeric(row, "delta_clip_t", "mean_delta_clip_t")
        if value is not None:
            dct.append(value)
        value = _numeric(row, "delta_mean_ref_clip_i", "mean_delta_clip_i")
        if value is not None:
            dci.append(value)
        value = _numeric(row, "clip_t_cand")
        if value is not None:
            abs_ct.append(value)
        value = _numeric(row, "mean_ref_clip_i_cand")
        if value is not None:
            abs_ci.append(value)
        value = _numeric(row, "min_ref_clip_i_cand")
        if value is not None:
            abs_min_ci.append(value)
        value = _numeric(row, "clip_sim_to_native")
        if value is not None:
            abs_csim.append(value)
        value = _numeric(row, "mac_speedup", "theoretical_macs_speedup")
        if value is not None:
            macs.append(value)
        if row.get("fallback_mode") in ("late25", "full_fresh"):
            fb += 1.0
        elif row.get("fallback_rate") is not None:
            fb += float(row.get("fallback_rate") or 0.0)
    lp_ci = cluster_bootstrap_ci(lp_by_case)
    e2e_ci = cluster_bootstrap_ci(e2e_by_case)
    e2e_ratio_of_sums = (sum_nat_tot / sum_arm_tot) if sum_arm_tot > 0.0 else None
    pass_count = sum(1 for values in lp_by_case.values() for value in values if value <= 0.05)
    n_lp = sum(len(values) for values in lp_by_case.values())
    out_row = {
        "model": model,
        "method": arm,
        "arm": arm,
        "type": _arm_row_type(arm),
        "n": len(items),
        "mse_psnr": p_info.get("mse_psnr"),
        "finite_psnr": p_info.get("finite_psnr"),
        "exact_match_rate": p_info.get("exact_match_rate"),
        "lpips": lp_ci.get("mean"),
        "lpips_ci": lp_ci,
        "lpips_pass_05": f"{pass_count}/{n_lp}" if n_lp else "—",
        "delta_clip_t": (sum(dct) / len(dct)) if dct else None,
        "delta_clip_i": (sum(dci) / len(dci)) if dci else None,
        "clip_t": (sum(abs_ct) / len(abs_ct)) if abs_ct else None,
        "clip_i": (sum(abs_ci) / len(abs_ci)) if abs_ci else None,
        "min_clip_i": (sum(abs_min_ci) / len(abs_min_ci)) if abs_min_ci else None,
        "clip_sim": (sum(abs_csim) / len(abs_csim)) if abs_csim else None,
        "mac_speedup": (sum(macs) / len(macs)) if macs else None,
        "e2e_speedup": e2e_ci.get("mean"),
        "e2e_speedup_ci": e2e_ci,
        "e2e_speedup_ratio_of_sums": e2e_ratio_of_sums,
        "fallback_pct": (100.0 * fb / len(items)) if items else None,
    }
    if extra_fields:
        out_row.update(extra_fields)
    return out_row


def _build_matrix_table(rows_by_model: dict[str, list[dict[str, Any]]], arms: tuple[str, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for model in MAIN_TABLE_MODELS:
        out.extend(_aggregate_matrix_arm(rows_by_model.get(model, []), model, arm) for arm in arms)
    return out


def _fmt_matrix_value(value: Any, digits: int = 3, suffix: str = "") -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_matrix_psnr_cells(row: dict[str, Any]) -> tuple[str, str]:
    mse_p = row.get("mse_psnr")
    fin_p = row.get("finite_psnr")
    ex = row.get("exact_match_rate")
    if row.get("n", 0) <= 0:
        return "—", "—"
    if (ex is not None and float(ex) >= 0.999) or (mse_p is not None and float(mse_p) >= 998.0):
        mse_s = "Exact"
    elif mse_p is not None:
        mse_s = f"{float(mse_p):.2f}"
    else:
        mse_s = "—"
    fin_s = "—" if fin_p is None else ("Exact" if float(fin_p) >= 998.0 else f"{float(fin_p):.2f}")
    return mse_s, fin_s


def _render_matrix_md(
    title: str,
    rows: list[dict[str, Any]],
    *,
    extra_cols: tuple[tuple[str, str], ...] = (),
    include_abs_clip: bool = False,
) -> list[str]:
    extra_hdr = [label for label, _ in extra_cols]
    extra_align = [":---" for _ in extra_cols]
    abs_hdr = ["CLIP-T", "CLIP-I", "min-CLIP-I", "CLIP-Sim"] if include_abs_clip else []
    abs_sep = ["---:", "---:", "---:", "---:"] if include_abs_clip else []
    hdr_cells = ["Model", *extra_hdr, "Method", "Type", "N", "MSE-PSNR", "Fin-PSNR", "LPIPS [95% CI]", "<=0.05", "dCLIP-T", "dCLIP-I", *abs_hdr, "MAC Spd", "E2E Spd [95% CI]", "FB%"]
    sep_cells = ["---", *extra_align, "---", "---", "---:", "---:", "---:", "---", "---:", "---:", "---:", *abs_sep, "---:", "---", "---:"]
    out = [f"## {title}", "", "| " + " | ".join(hdr_cells) + " |", "|" + "|".join(sep_cells) + "|"]
    for r in rows:
        extra_vals = [str(r.get(k, "—")) for _, k in extra_cols]
        if r.get("na"):
            na_abs = ["N/A", "N/A", "N/A", "N/A"] if include_abs_clip else []
            cells = [
                str(r["model"]),
                *extra_vals,
                str(r["method"]),
                str(r["type"]),
                "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", *na_abs, "N/A", "N/A", "N/A",
            ]
            out.append("| " + " | ".join(cells) + " |")
            continue
        lp_ci = r.get("lpips_ci") or {}
        e_ci = r.get("e2e_speedup_ci") or {}
        lp_s = "—" if lp_ci.get("mean") is None else f"{lp_ci['mean']:.4f} [{lp_ci.get('ci_low', lp_ci['mean']):.4f}, {lp_ci.get('ci_high', lp_ci['mean']):.4f}]"
        e_s = "—" if e_ci.get("mean") is None else f"{e_ci['mean']:.3f}x [{e_ci.get('ci_low', e_ci['mean']):.3f}x, {e_ci.get('ci_high', e_ci['mean']):.3f}x]"
        mse_s, fin_s = _fmt_matrix_psnr_cells(r)
        abs_vals = (
            [
                _fmt_matrix_value(r.get("clip_t"), 4),
                _fmt_matrix_value(r.get("clip_i"), 4),
                _fmt_matrix_value(r.get("min_clip_i"), 4),
                _fmt_matrix_value(r.get("clip_sim"), 4),
            ]
            if include_abs_clip
            else []
        )
        cells = [
            str(r["model"]),
            *extra_vals,
            str(r["method"]),
            str(r["type"]),
            str(r["n"]),
            mse_s,
            fin_s,
            lp_s,
            str(r.get("lpips_pass_05", "—")),
            _fmt_matrix_value(r.get("delta_clip_t"), 4),
            _fmt_matrix_value(r.get("delta_clip_i"), 4),
            *abs_vals,
            _fmt_matrix_value(r.get("mac_speedup"), 3, "x"),
            e_s,
            _fmt_matrix_value(r.get("fallback_pct"), 1, "%"),
        ]
        out.append("| " + " | ".join(cells) + " |")
    out.append("")
    return out


def _tex_escape(value: Any) -> str:
    text = str(value)
    for old, new in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("<=", r"$\le$")):
        text = text.replace(old, new)
    return text.replace("—", "--")


def _render_matrix_tex(
    title: str,
    rows: list[dict[str, Any]],
    *,
    extra_cols: tuple[tuple[str, str], ...] = (),
    include_abs_clip: bool = False,
) -> list[str]:
    col_spec = "l" * (3 + len(extra_cols)) + "r" * (14 if include_abs_clip else 10)
    extra_hdr = " & ".join(_tex_escape(label) for label, _ in extra_cols)
    mid_hdr = f" {extra_hdr} &" if extra_hdr else ""
    abs_tex_hdr = " CLIP-T & CLIP-I & min-CLIP-I & CLIP-Sim &" if include_abs_clip else ""
    out = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{_tex_escape(title)}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"Model &{mid_hdr} Method & Type & N & MSE-PSNR & Fin-PSNR & LPIPS [95\\% CI] & $\\le$0.05 & dCLIP-T & dCLIP-I &{abs_tex_hdr} MAC Spd & E2E Spd [95\\% CI] & FB\\% \\\\",
        r"\midrule",
    ]
    for r in rows:
        extra_vals = [r.get(k, "--") for _, k in extra_cols]
        if r.get("na"):
            na_abs = ["N/A", "N/A", "N/A", "N/A"] if include_abs_clip else []
            cells = [
                r["model"],
                *extra_vals,
                r["method"],
                r["type"],
                "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", *na_abs, "N/A", "N/A", "N/A",
            ]
            out.append(" & ".join(_tex_escape(v) for v in cells) + r" \\")
            continue
        lp_ci = r.get("lpips_ci") or {}
        e_ci = r.get("e2e_speedup_ci") or {}
        lp_s = "--" if lp_ci.get("mean") is None else f"{lp_ci['mean']:.4f} [{lp_ci.get('ci_low', lp_ci['mean']):.4f}, {lp_ci.get('ci_high', lp_ci['mean']):.4f}]"
        e_s = "--" if e_ci.get("mean") is None else f"{e_ci['mean']:.3f}x [{e_ci.get('ci_low', e_ci['mean']):.3f}x, {e_ci.get('ci_high', e_ci['mean']):.3f}x]"
        mse_s, fin_s = _fmt_matrix_psnr_cells(r)
        abs_vals = (
            [
                _fmt_matrix_value(r.get("clip_t"), 4),
                _fmt_matrix_value(r.get("clip_i"), 4),
                _fmt_matrix_value(r.get("min_clip_i"), 4),
                _fmt_matrix_value(r.get("clip_sim"), 4),
            ]
            if include_abs_clip
            else []
        )
        cells = [
            r["model"],
            *extra_vals,
            r["method"],
            r["type"],
            r["n"],
            mse_s,
            fin_s,
            lp_s,
            r.get("lpips_pass_05", "--"),
            _fmt_matrix_value(r.get("delta_clip_t"), 4),
            _fmt_matrix_value(r.get("delta_clip_i"), 4),
            *abs_vals,
            _fmt_matrix_value(r.get("mac_speedup"), 3, "x"),
            e_s,
            _fmt_matrix_value(r.get("fallback_pct"), 1, "%"),
        ]
        out.append(" & ".join(_tex_escape(v) for v in cells) + r" \\")
    out.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return out


def _write_main_matrix(
    run_dir: Path, shards: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    # Collect eligible H11 Final36 / Val12 / R=5 rows without altering legacy MAIN_TABLE_ARMS when absent
    h11_final_by_model: dict[str, list[dict[str, Any]]] = {m: [] for m in MAIN_TABLE_MODELS}
    h11_val_by_model: dict[str, list[dict[str, Any]]] = {m: [] for m in MAIN_TABLE_MODELS}
    h11_r5_by_model: dict[str, list[dict[str, Any]]] = {m: [] for m in MAIN_TABLE_MODELS}
    for sid, obj in sorted(shards.items()):
        if not (_is_h11_shard(sid) and isinstance(obj, dict) and obj.get("status") in (None, "ok")):
            continue
        shard_model = _normalise_model_name(obj.get("model") or obj.get("model_key") or "")
        sid_low = sid.lower()
        if "smoke" in sid_low or "cal_scan" in sid_low:
            continue
        if isinstance(obj.get("r5_sessions"), list):
            for r in obj["r5_sessions"]:
                if isinstance(r, dict):
                    rm = _normalise_model_name(r.get("model") or shard_model)
                    if rm in h11_r5_by_model:
                        h11_r5_by_model[rm].append({**r, "model": rm, "shard": sid})
        if sid_low.endswith("_val_gate") or str(obj.get("split") or "").lower() == "val12":
            vr = _rows_from_obj(obj, "val12.rows", "val12_rows", "rows")
            for r in vr:
                if not _is_h11_main_eligible(r):
                    continue
                rm = _normalise_model_name(r.get("model") or shard_model)
                if rm in h11_val_by_model:
                    h11_val_by_model[rm].append({**r, "model": rm, "shard": sid})
        elif "_f36" in sid_low or str(obj.get("split") or "").lower() == "final36":
            fr = _rows_from_obj(obj, "final36.rows", "final36_rows", "rows")
            for r in fr:
                if not _is_h11_main_eligible(r):
                    continue
                rm = _normalise_model_name(r.get("model") or shard_model)
                if rm in h11_final_by_model:
                    h11_final_by_model[rm].append({**r, "model": rm, "shard": sid})

    q_final = _aligned_final_rows(
        _merge_dedup_rows(
            [
                _rows_from_obj(shards.get("H3FQ_a"), "rows"),
                _rows_from_obj(shards.get("H3FQ_b"), "rows"),
                _rows_from_obj(shards.get("H4BQ_f36_a"), "rows"),
                _rows_from_obj(shards.get("H4BQ_f36_b"), "rows"),
                _rows_from_obj(shards.get("H6Q_f36_ortho_a"), "rows"),
                _rows_from_obj(shards.get("H6Q_f36_ortho_b"), "rows"),
                _rows_from_obj(shards.get("H10A_Q_a"), "rows"),
                _rows_from_obj(shards.get("H10A_Q_b"), "rows"),
                h11_final_by_model["Qwen-Image-Edit-2509"],
            ],
            _eval_point_arm_key,
        )
    )
    f_final = _aligned_final_rows(
        _merge_dedup_rows(
            [
                _rows_from_obj(shards.get("H3FF"), "rows"),
                _rows_from_obj(shards.get("H4BF"), "final36.rows"),
                _rows_from_obj(shards.get("H6F_ortho"), "final36.rows"),
                _rows_from_obj(shards.get("H10A_F"), "rows"),
                h11_final_by_model["FLUX.2-klein-4B"],
            ],
            _eval_point_arm_key,
        )
    )
    o_final = _aligned_final_rows(
        _merge_dedup_rows(
            [
                _rows_from_obj(shards.get("H6O_f36_a"), "rows"),
                _rows_from_obj(shards.get("H6O_f36_b"), "rows"),
                _rows_from_obj(shards.get("H10A_O_a"), "rows"),
                _rows_from_obj(shards.get("H10A_O_b"), "rows"),
                h11_final_by_model["OmniGen2"],
            ],
            _eval_point_arm_key,
        )
    )
    ql_final = _aligned_final_rows(
        _merge_dedup_rows(
            [
                _rows_from_obj(shards.get("H9QL_f36_a"), "rows"),
                _rows_from_obj(shards.get("H9QL_f36_b"), "rows"),
                _rows_from_obj(shards.get("H10A_QL_a"), "rows"),
                _rows_from_obj(shards.get("H10A_QL_b"), "rows"),
                h11_final_by_model["Qwen-Image-Edit-2509-Lightning-8Step"],
            ],
            _eval_point_arm_key,
        )
    )
    final_by_model = {
        "Qwen-Image-Edit-2509": q_final,
        "Qwen-Image-Edit-2509-Lightning-8Step": ql_final,
        "FLUX.2-klein-4B": f_final,
        "OmniGen2": o_final,
    }
    eff_table1_arms = _extend_arms(MAIN_TABLE_ARMS, h11_final_by_model)
    table1 = _build_matrix_table(final_by_model, eff_table1_arms)
    final_pts_by_model = {m: _count_unique_eval_points(rs) for m, rs in final_by_model.items()}
    final_aligned_pts = final_pts_by_model.get("Qwen-Image-Edit-2509") or max(final_pts_by_model.values(), default=0)

    q_val = _merge_dedup_rows(
        [
            _rows_from_obj(shards.get("H1Q"), "val12.rows", "rows"),
            _rows_from_obj(shards.get("H4BQ_val"), "val12.rows", "rows"),
            _rows_from_obj(shards.get("H5Q_probe"), "rows"),
            _rows_from_obj(shards.get("H10A_Q_a"), "val12.rows", "rows"),
            _rows_from_obj(shards.get("H10A_Q_b"), "val12.rows", "rows"),
            h11_val_by_model["Qwen-Image-Edit-2509"],
        ],
        _eval_point_arm_key,
    )
    f_val = _merge_dedup_rows(
        [
            _rows_from_obj(shards.get("H1F"), "val12.rows", "rows"),
            _rows_from_obj(shards.get("H4BF"), "val12.rows", "rows"),
            _rows_from_obj(shards.get("H6F_ortho"), "val12.rows", "rows"),
            _rows_from_obj(shards.get("H10A_F"), "val12.rows", "rows"),
            h11_val_by_model["FLUX.2-klein-4B"],
        ],
        _eval_point_arm_key,
    )
    o_val = _merge_dedup_rows(
        [
            _rows_from_obj(shards.get("H6O_val"), "val12.rows", "rows"),
            _rows_from_obj(shards.get("H10A_O_a"), "val12.rows", "rows"),
            _rows_from_obj(shards.get("H10A_O_b"), "val12.rows", "rows"),
            h11_val_by_model["OmniGen2"],
        ],
        _eval_point_arm_key,
    )
    ql_val = _merge_dedup_rows(
        [
            _rows_from_obj(shards.get("H9QL_val"), "val12.rows", "rows"),
            _rows_from_obj(shards.get("H10A_QL_a"), "val12.rows", "rows"),
            _rows_from_obj(shards.get("H10A_QL_b"), "val12.rows", "rows"),
            h11_val_by_model["Qwen-Image-Edit-2509-Lightning-8Step"],
        ],
        _eval_point_arm_key,
    )
    val_by_model = {
        "Qwen-Image-Edit-2509": q_val,
        "Qwen-Image-Edit-2509-Lightning-8Step": ql_val,
        "FLUX.2-klein-4B": f_val,
        "OmniGen2": o_val,
    }
    eff_table2_arms = _extend_arms(MAIN_TABLE_ARMS, h11_val_by_model)
    table2 = _build_matrix_table(val_by_model, eff_table2_arms)
    val_pts_by_model = {m: _count_unique_eval_points(rs) for m, rs in val_by_model.items()}
    val_aligned_pts = val_pts_by_model.get("Qwen-Image-Edit-2509") or max(val_pts_by_model.values(), default=0)

    def _pub_key(row: dict[str, Any]) -> tuple[Any, Any, Any, str]:
        return (
            _normalise_dataset_name(row.get("dataset")),
            str(row.get("protocol", "")),
            row.get("case_id"),
            _normalise_arm(row.get("arm")),
        )

    public_rows = {
        "Qwen-Image-Edit-2509": _merge_dedup_rows([_rows_from_obj(shards.get("H4DQ"), "rows")], _pub_key),
        "Qwen-Image-Edit-2509-Lightning-8Step": _merge_dedup_rows([_rows_from_obj(shards.get("H9QL_pub"), "rows")], _pub_key),
        "FLUX.2-klein-4B": _merge_dedup_rows([_rows_from_obj(shards.get("H4DF"), "rows")], _pub_key),
        "OmniGen2": _merge_dedup_rows([_rows_from_obj(shards.get("H6O_pub"), "rows")], _pub_key),
    }
    discovered_pub_pairs = {
        (_normalise_dataset_name(r.get("dataset")), str(r.get("protocol", "")))
        for rs in public_rows.values()
        for r in rs
        if r.get("dataset") or r.get("protocol")
    }
    canonical_pub_pairs = [(ds, pr) for ds in CANONICAL_PUBLIC_DATASETS for pr in CANONICAL_PUBLIC_PROTOCOLS]
    ordered_pub_pairs = list(canonical_pub_pairs) + sorted(discovered_pub_pairs - set(canonical_pub_pairs))
    table3: list[dict[str, Any]] = []
    for ds, proto in ordered_pub_pairs:
        for model in MAIN_TABLE_MODELS:
            sub = [
                r for r in public_rows.get(model, [])
                if _normalise_dataset_name(r.get("dataset")) == ds and str(r.get("protocol", "")) == proto
            ]
            for arm in PUBLIC_TABLE_ARMS:
                table3.append(_aggregate_matrix_arm(sub, model, arm, extra_fields={"dataset": ds, "protocol": proto}))

    def _r5_key(row: dict[str, Any]) -> tuple[Any, str]:
        return (row.get("case_id"), _normalise_arm(row.get("arm")))

    h6q_r5 = _rows_from_obj(shards.get("H6Q_f36_ortho_a"), "r5_sessions")
    h6f_r5 = _rows_from_obj(shards.get("H6F_ortho"), "r5_sessions")
    r5_rows = {
        "Qwen-Image-Edit-2509": _merge_dedup_rows(
            (
                [h6q_r5]
                if len({_normalise_arm(r.get("arm")) for r in h6q_r5}) >= 8
                else [_rows_from_obj(shards.get("H4BQ_val"), "r5_sessions"), h6q_r5]
            )
            + [_rows_from_obj(shards.get("H10A_Q_a"), "r5_sessions"), h11_r5_by_model["Qwen-Image-Edit-2509"]],
            _r5_key,
        ),
        "Qwen-Image-Edit-2509-Lightning-8Step": _merge_dedup_rows(
            [
                _rows_from_obj(shards.get("H9QL_val"), "r5_sessions"),
                _rows_from_obj(shards.get("H10A_QL_a"), "r5_sessions"),
                h11_r5_by_model["Qwen-Image-Edit-2509-Lightning-8Step"],
            ],
            _r5_key,
        ),
        "FLUX.2-klein-4B": _merge_dedup_rows(
            (
                [h6f_r5]
                if len({_normalise_arm(r.get("arm")) for r in h6f_r5}) >= 8
                else [_rows_from_obj(shards.get("H4BF"), "r5_sessions"), h6f_r5]
            )
            + [_rows_from_obj(shards.get("H10A_F"), "r5_sessions"), h11_r5_by_model["FLUX.2-klein-4B"]],
            _r5_key,
        ),
        "OmniGen2": _merge_dedup_rows(
            [
                _rows_from_obj(shards.get("H6O_val"), "r5_sessions"),
                _rows_from_obj(shards.get("H10A_O_a"), "r5_sessions"),
                h11_r5_by_model["OmniGen2"],
            ],
            _r5_key,
        ),
    }
    eff_table4_arms = _extend_arms(MAIN_TABLE_ARMS, h11_r5_by_model)
    table4 = _build_matrix_table(r5_rows, eff_table4_arms)

    def _scale_key(row: dict[str, Any]) -> tuple[Any, Any, Any, str]:
        return (
            _coerce_round(row.get("resolution")),
            _coerce_round(row.get("k_refs")),
            row.get("case_id"),
            _normalise_arm(row.get("arm")),
        )

    def _tag_scale_contract(rows_in: list[dict[str, Any]], shard_obj: dict[str, Any] | None) -> list[dict[str, Any]]:
        shard_contract = str((shard_obj or {}).get("prompt_contract") or "")
        tagged: list[dict[str, Any]] = []
        for r in rows_in:
            pc = str(r.get("prompt_contract") or shard_contract or "bare_delta_legacy")
            tagged.append({**r, "prompt_contract": pc})
        return tagged

    h6q_sc = _tag_scale_contract(_rows_from_obj(shards.get("H6Q_scale_all"), "rows"), shards.get("H6Q_scale_all"))
    h5q_sc = _tag_scale_contract(_rows_from_obj(shards.get("H5Q_scale"), "rows"), shards.get("H5Q_scale"))
    h9ql_sc = _tag_scale_contract(_rows_from_obj(shards.get("H9QL_scale"), "rows"), shards.get("H9QL_scale"))
    h6f_sc = _tag_scale_contract(_rows_from_obj(shards.get("H6F_scale_all"), "rows"), shards.get("H6F_scale_all"))
    h5f_sc = _tag_scale_contract(_rows_from_obj(shards.get("H5F_scale"), "rows"), shards.get("H5F_scale"))
    h6o_sc = _tag_scale_contract(_rows_from_obj(shards.get("H6O_scale"), "rows"), shards.get("H6O_scale"))

    def _select_unified_scale(primary: list[dict[str, Any]], fallback: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
        if primary:
            prim_unified = [r for r in primary if r.get("prompt_contract") == "refinement_append"]
            return (_merge_dedup_rows([prim_unified or primary], _scale_key), "refinement_append")
        fb_unified = [r for r in fallback if r.get("prompt_contract") == "refinement_append"]
        if fb_unified:
            return (_merge_dedup_rows([fb_unified], _scale_key), "refinement_append")
        if fallback:
            return (_merge_dedup_rows([fallback], _scale_key), "bare_delta_legacy")
        return ([], "missing")

    q_sc_rows, q_sc_contract = _select_unified_scale(h6q_sc, h5q_sc)
    ql_sc_rows, ql_sc_contract = _select_unified_scale(h9ql_sc, [])
    f_sc_rows, f_sc_contract = _select_unified_scale(h6f_sc, h5f_sc)
    o_sc_rows, o_sc_contract = _select_unified_scale(h6o_sc, [])
    scale_rows = {
        "Qwen-Image-Edit-2509": q_sc_rows,
        "Qwen-Image-Edit-2509-Lightning-8Step": ql_sc_rows,
        "FLUX.2-klein-4B": f_sc_rows,
        "OmniGen2": o_sc_rows,
    }
    scale_contract_provenance = {
        "Qwen-Image-Edit-2509": q_sc_contract,
        "Qwen-Image-Edit-2509-Lightning-8Step": ql_sc_contract,
        "FLUX.2-klein-4B": f_sc_contract,
        "OmniGen2": o_sc_contract,
    }
    discovered_scale_pairs = {
        (int(_coerce_round(r.get("resolution"))), int(_coerce_round(r.get("k_refs"))))
        for rs in scale_rows.values()
        for r in rs
        if _coerce_round(r.get("resolution")) is not None and _coerce_round(r.get("k_refs")) is not None
    }
    ordered_scale_pairs = sorted(set(CANONICAL_SCALE_PAIRS) | discovered_scale_pairs)
    table5: list[dict[str, Any]] = []
    for model in MAIN_TABLE_MODELS:
        m_rows = scale_rows.get(model, [])
        for res, k_refs in ordered_scale_pairs:
            sub = [
                r for r in m_rows
                if _coerce_round(r.get("resolution")) == res and _coerce_round(r.get("k_refs")) == k_refs
            ]
            for arm in PUBLIC_TABLE_ARMS:
                table5.append(
                    _aggregate_matrix_arm(sub, model, arm, extra_fields={"resolution": res, "k_refs": k_refs})
                )

    tables = [
        {
            "title": "Table 1. OmniContext-Final36, 72-pt Aligned",
            "rows": table1,
            "aligned_points": final_aligned_pts,
            "aligned_points_by_model": final_pts_by_model,
            "extra_cols": [],
            "include_abs_clip": True,
        },
        {
            "title": "Table 2. OmniContext-Val12, 24-pt",
            "rows": table2,
            "aligned_points": val_aligned_pts,
            "aligned_points_by_model": val_pts_by_model,
            "extra_cols": [],
            "include_abs_clip": True,
        },
        {
            "title": "Table 3. Public Multi-Turn Datasets: MagicBrush & ImgEdit-Bench",
            "rows": table3,
            "extra_cols": [("Dataset", "dataset"), ("Protocol", "protocol")],
            "include_abs_clip": True,
        },
        {
            "title": "Table 4. R=5 Multi-Round Session Amortization",
            "rows": table4,
            "extra_cols": [],
            "include_abs_clip": False,
        },
        {
            "title": "Table 5. K=1..4 x {512^2, 1024^2} Dense Scaling Matrix",
            "rows": table5,
            "extra_cols": [("Res", "resolution"), ("K", "k_refs")],
            "include_abs_clip": False,
        },
    ]
    md_lines = [
        "# MAIN_TABLE_MATRIX",
        "",
        "This matrix retains every registered model, dataset block, and baseline arm. Missing results are shown as `—`; structurally inapplicable model/method combinations (e.g., 4-step FLUX.2 `Combined-Online+CacheDiT` / `TeaCache-Conservative` / `RegionE-Safe`, and 28-step `RegionE-4Step-NoAVD`) are shown as `N/A`.",
        "",
    ]
    tex_lines: list[str] = []
    for table in tables:
        ex_cols = tuple((a, b) for a, b in table.get("extra_cols", []))
        abs_clip_flag = bool(table.get("include_abs_clip", False))
        md_lines.extend(_render_matrix_md(table["title"], table["rows"], extra_cols=ex_cols, include_abs_clip=abs_clip_flag))
        if table["title"].startswith(("Table 1.", "Table 5.")):
            md_lines.extend(
                [
                    "*Note: `E2E Spd` reports mean ratio across cases; aggregate ratio-of-sums `sum(nat_tot)/sum(arm_tot)` is tracked as `e2e_speedup_ratio_of_sums` in `MAIN_TABLE_MATRIX.json` and `h20_v2_summary.json`.*",
                    "",
                ]
            )
        tex_lines.extend(_render_matrix_tex(table["title"], table["rows"], extra_cols=ex_cols, include_abs_clip=abs_clip_flag))
    matrix = {
        "run_dir": str(run_dir),
        "arms": list(MAIN_TABLE_ARMS),
        "scale_prompt_contracts": scale_contract_provenance,
        "tables": tables,
    }
    (run_dir / "MAIN_TABLE_MATRIX.md").write_text("\n".join(md_lines).rstrip() + "\n", encoding="utf-8")
    (run_dir / "MAIN_TABLE_MATRIX.tex").write_text("\n".join(tex_lines).rstrip() + "\n", encoding="utf-8")
    (run_dir / "MAIN_TABLE_MATRIX.json").write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    return matrix, final_by_model, scale_rows, val_by_model


def _binomial_sign_test_p(wins: int, losses: int) -> float | None:
    """Exact two-sided binomial sign-test p-value over non-tied paired differences."""
    n = int(wins) + int(losses)
    if n <= 0:
        return None
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def _fmt_p(p_val: float | None) -> str:
    if p_val is None:
        return "—"
    if p_val < 1e-4:
        return "<0.0001"
    return f"{p_val:.4f}"


def _render_simple_md_table(title: str, headers: list[str], rows: list[list[Any]], alignments: list[str] | None = None) -> list[str]:
    seps = alignments if (alignments and len(alignments) == len(headers)) else ["---"] * len(headers)
    out = [f"## {title}", "", "| " + " | ".join(headers) + " |", "|" + "|".join(seps) + "|"]
    for row in rows:
        out.append("| " + " | ".join("—" if v is None else str(v) for v in row) + " |")
    out.append("")
    return out


def _render_simple_tex_table(title: str, headers: list[str], rows: list[list[Any]], col_spec: str | None = None) -> list[str]:
    spec = col_spec if col_spec else ("l" + "r" * max(0, len(headers) - 1))
    out = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{_tex_escape(title)}}}",
        f"\\begin{{tabular}}{{{spec}}}",
        r"\toprule",
        " & ".join(_tex_escape(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        out.append(" & ".join(_tex_escape("--" if v is None else v) for v in row) + r" \\")
    out.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return out


def _write_supplementary_tables(
    run_dir: Path,
    shards: dict[str, dict[str, Any]],
    final_by_model: dict[str, list[dict[str, Any]]],
    scale_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Generate SUPPLEMENTARY_TABLES.{md,tex,json} covering Tables S1-S9 and visual grids."""
    md: list[str] = [
        "# SUPPLEMENTARY_TABLES",
        "",
        "Comprehensive supplementary tables spanning Final36 breakdowns, paired statistical significance, "
        "3-model system audits, dynamic lifecycles, Val12 ablations, Pareto frontiers, multi-seed stability, "
        "memory footprint scaling, and qualitative visual grid paths.",
        "",
    ]
    tex: list[str] = []
    tables_json: dict[str, Any] = {}

    def _emit_table(key: str, title: str, headers: list[str], rows: list[list[Any]], col_spec: str | None = None, align: list[str] | None = None) -> None:
        tables_json[key] = {"title": title, "headers": headers, "rows": rows}
        md.extend(_render_simple_md_table(title, headers, rows, alignments=align))
        tex.extend(_render_simple_tex_table(title, headers, rows, col_spec=col_spec))

    # Table S1: Final36 Per-Category & Per-K Breakdown (3 models)
    s1_rows: list[list[Any]] = []
    for model in MAIN_TABLE_MODELS:
        m_rows = final_by_model.get(model, [])
        if not m_rows:
            continue
        for axis_lbl, axis_key in (("Category", "category"), ("K", "k_refs")):
            groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for r in m_rows:
                arm = _normalise_arm(r.get("arm"))
                if (model, arm) in STRUCTURALLY_NA_MODEL_ARMS:
                    continue
                gv = r.get(axis_key)
                if gv is None or str(gv) == "":
                    continue
                groups.setdefault((str(gv), arm), []).append(r)
            for (gv, arm), items in sorted(groups.items()):
                lps = [float(x["lpips"]) for x in items if _numeric(x, "lpips") is not None]
                spds = [float(x["e2e_speedup"]) for x in items if _numeric(x, "e2e_speedup") is not None]
                macs = [float(x["mac_speedup"]) for x in items if _numeric(x, "mac_speedup") is not None]
                pass05 = f"{sum(1 for v in lps if v <= 0.05)}/{len(lps)}" if lps else "—"
                fbs = sum(1 for x in items if x.get("fallback_mode") in ("late25", "full_fresh"))
                s1_rows.append(
                    [
                        model,
                        axis_lbl,
                        gv,
                        arm,
                        len(items),
                        f"{(sum(lps) / len(lps)):.4f}" if lps else "—",
                        pass05,
                        f"{(sum(macs) / len(macs)):.3f}x" if macs else "—",
                        f"{(sum(spds) / len(spds)):.3f}x" if spds else "—",
                        f"{(100.0 * fbs / max(1, len(items))):.1f}%",
                    ]
                )
    _emit_table(
        "S1_final36_breakdown",
        "Table S1. Final36 Per-Category and Per-K Breakdown (3 Models)",
        ["Model", "Axis", "Group", "Method", "N", "Mean LPIPS", "<=0.05", "MAC Spd", "E2E Spd", "FB%"],
        s1_rows,
        col_spec="llllrrrrrr",
    )

    # Table S2: Final36 Paired Statistical Significance (cluster-bootstrap 95% CI + exact sign test)
    s2_rows: list[list[Any]] = []
    s2_alignment_mismatches: list[dict[str, Any]] = []
    cmp_baselines = (
        "Aging-Base50",
        "Cross-WholeBundle",
        "TeaCache-Safe",
        "TeaCache-Conservative",
        "CacheDiT-Safe",
        "ToCa-Safe",
        "RegionE-Safe",
        "RegionE-4Step-NoAVD",
    )
    for model in MAIN_TABLE_MODELS:
        m_rows = final_by_model.get(model, [])
        if not m_rows:
            continue
        by_pt_arm: dict[tuple[Any, str], dict[str, Any]] = {}
        eval_ids: set[Any] = set()
        for r in m_rows:
            pt = r.get("eval_id")
            if pt is None:
                pt = (r.get("case_id"), _infer_round_idx(r))
            arm = _normalise_arm(r.get("arm"))
            by_pt_arm[(pt, arm)] = r
            eval_ids.add(pt)
        present_arms = {_normalise_arm(r.get("arm")) for r in m_rows}
        dyn_expanded = sorted(a for a in present_arms if a.startswith(("Expanded-Safe", "Expanded-Fast")))
        s2_ours_list = (
            "Online-PerRef-FullSystem",
            "Online-PerRef-Aging",
            "Combined-Online+CacheDiT",
            "Combined-Online-Aging+CacheDiT",
            *dyn_expanded,
        )
        for ours in s2_ours_list:
            if (model, ours) in STRUCTURALLY_NA_MODEL_ARMS:
                continue
            if ours == "Online-PerRef-Aging":
                eff_bases: tuple[str, ...] = ("Online-PerRef-FullSystem", *cmp_baselines)
            elif ours == "Combined-Online-Aging+CacheDiT":
                eff_bases = ("Combined-Online+CacheDiT", *cmp_baselines)
            elif ours.startswith(("Expanded-Safe", "Expanded-Fast")):
                eff_bases = tuple(dict.fromkeys(("Online-PerRef-Aging", "Online-PerRef-FullSystem", "Aging-Base50", *cmp_baselines)))
            else:
                eff_bases = cmp_baselines
            for base in eff_bases:
                if (model, base) in STRUCTURALLY_NA_MODEL_ARMS:
                    continue
                dlp_c: dict[str, list[float]] = {}
                dsp_c: dict[str, list[float]] = {}
                lp_w = lp_l = sp_w = sp_l = 0
                for pt in sorted(eval_ids, key=str):
                    ro = by_pt_arm.get((pt, ours))
                    rb = by_pt_arm.get((pt, base))
                    if ro is None or rb is None:
                        continue
                    ro_cid, ro_r, ro_s = str(ro.get("case_id", "")), _infer_round_idx(ro), ro.get("seed")
                    rb_cid, rb_r, rb_s = str(rb.get("case_id", "")), _infer_round_idx(rb), rb.get("seed")
                    seed_ok = (ro_s is None) or (rb_s is None) or (ro_s == rb_s)
                    if (ro_cid, ro_r) != (rb_cid, rb_r) or not seed_ok:
                        s2_alignment_mismatches.append(
                            {
                                "model": model,
                                "comparison": f"{ours} vs {base}",
                                "eval_id": str(pt),
                                "ours_key": [ro_cid, ro_r, ro_s],
                                "base_key": [rb_cid, rb_r, rb_s],
                            }
                        )
                        continue
                    cid = str(ro.get("case_id", pt))
                    lo, lb = _numeric(ro, "lpips"), _numeric(rb, "lpips")
                    if lo is not None and lb is not None:
                        d_lp = lo - lb
                        dlp_c.setdefault(cid, []).append(d_lp)
                        if d_lp < -1e-6:
                            lp_w += 1
                        elif d_lp > 1e-6:
                            lp_l += 1
                    so, sb = _numeric(ro, "e2e_speedup"), _numeric(rb, "e2e_speedup")
                    if so is not None and sb is not None:
                        d_sp = so - sb
                        dsp_c.setdefault(cid, []).append(d_sp)
                        if d_sp > 1e-6:
                            sp_w += 1
                        elif d_sp < -1e-6:
                            sp_l += 1
                n_pairs = sum(len(v) for v in dsp_c.values())
                n_lp_pairs = sum(len(v) for v in dlp_c.values())
                if n_pairs <= 0:
                    continue
                lp_tot = lp_w + lp_l
                lp_ties = max(0, n_lp_pairs - lp_tot)
                sp_tot = sp_w + sp_l
                sp_ties = max(0, n_pairs - sp_tot)
                s2_rows.append(
                    [
                        model,
                        f"{ours} vs {base}",
                        n_pairs,
                        _fmt_ci(cluster_bootstrap_ci(dlp_c), digits=4),
                        f"{100.0 * lp_w / lp_tot:.1f}% ({lp_w}/{lp_l}/{lp_ties})" if lp_tot else f"— (0/0/{lp_ties})",
                        _fmt_p(_binomial_sign_test_p(lp_w, lp_l)),
                        _fmt_ci(cluster_bootstrap_ci(dsp_c), digits=3, suffix="x"),
                        f"{100.0 * sp_w / sp_tot:.1f}% ({sp_w}/{sp_l}/{sp_ties})" if sp_tot else f"— (0/0/{sp_ties})",
                        _fmt_p(_binomial_sign_test_p(sp_w, sp_l)),
                    ]
                )
    _emit_table(
        "S2_paired_significance",
        "Table S2. Final36 Paired Statistical Significance (Cluster-Bootstrap 95% CI & Exact Sign Test; W/L/T)",
        ["Model", "Comparison", "N", "dLPIPS [95% CI]", "LPIPS Win% (W/L/T)", "p(LPIPS)", "dE2E [95% CI]", "E2E Win% (W/L/T)", "p(E2E)"],
        s2_rows,
        col_spec="llrlrrlrr",
    )
    tables_json["S2_paired_significance"]["alignment_mismatch_count"] = len(s2_alignment_mismatches)
    tables_json["S2_paired_significance"]["alignment_mismatches"] = s2_alignment_mismatches
    if s2_alignment_mismatches:
        md.extend(
            [
                f"> **WARNING**: Refused to pair `{len(s2_alignment_mismatches)}` misaligned row(s) in Table S2 where `(case_id, round_idx, seed)` differed on the same `eval_id`.",
                "",
            ]
        )

    # Table S3: 3-Model System Audit (H0 + H7O_audit)
    s3_rows: list[list[Any]] = []
    for sid in ("H0", "H7O_audit"):
        obj = shards.get(sid)
        if not (obj and obj.get("status") == "ok"):
            continue
        for r in obj.get("audit1_fair_timing", []):
            s3_rows.append(
                [
                    "Audit1-Timing", r.get("model"), r.get("resolution"), r.get("arm"),
                    f"{float(r['denoise_s']):.4f}s", f"{float(r['total_request_s']):.4f}s",
                    f"ovh={float(r['overhead_vs_uninst_ms']):.2f}ms", "—",
                ]
            )
        for r in obj.get("audit2_int8_transfer", []):
            lp_s = "—" if r.get("lpips_to_native") is None else f"{float(r['lpips_to_native']):.4f}"
            s3_rows.append(
                [
                    "Audit2-DMA", r.get("model"), r.get("resolution"), r.get("arm"),
                    f"{float(r['denoise_s']):.4f}s", f"{float(r['total_request_s']):.4f}s",
                    f"H2D={float(r['h2d_mib']):.1f}MiB, DMAs={r.get('n_dma_calls')}, wait={float(r['wait_event_ms']):.1f}ms",
                    f"LPIPS={lp_s}",
                ]
            )
        for r in obj.get("audit3_online_parity", []):
            s3_rows.append(
                [
                    "Audit3-Parity", r.get("model"), r.get("resolution"), f"Live/Static ({r.get('fallback_mode')})",
                    f"probe={float(r['total_probe_ms']):.2f}ms", f"reuse={r.get('reuse_refs')}",
                    f"PSNR={float(r['psnr_live_vs_static']):.2f}", f"exact={r.get('exact_rgb_match')}, pass={r.get('passed')}",
                ]
            )
    _emit_table(
        "S3_system_audit",
        "Table S3. 3-Model System Audit (Fair Timing, Single-DMA INT8 Breakdown & Online Parity)",
        ["Section", "Model", "Res", "Arm", "Col1", "Col2", "Detail", "Parity/LPIPS"],
        s3_rows,
        col_spec="llrlllll",
    )

    # Table S4: 3-Model Dynamic Lifecycle (H2F + H2Q + H7O_lifecycle)
    s4_rows: list[list[Any]] = []
    for sid, m_lbl in (("H2F", "FLUX.2-klein-4B"), ("H2Q", "Qwen-Image-Edit-2509"), ("H7O_lifecycle", "OmniGen2")):
        h2 = shards.get(sid)
        if not (h2 and h2.get("status") == "ok"):
            continue
        for r in h2.get("s12_sessions", []):
            s4_rows.append(
                [
                    m_lbl, f"R{r.get('rounds')}-S12", f"{r.get('case_id')}@{r.get('resolution')}", r.get("arm"),
                    f"{float(r['amortized_speedup']):.3f}x", "—" if r.get("mean_lpips") is None else f"{float(r['mean_lpips']):.4f}",
                    f"BE={r.get('break_even_round')}, FB={100.0 * float(r.get('fallback_rate', 0.0)):.1f}%",
                ]
            )
        for r in h2.get("s3_swap", []):
            s4_rows.append(
                [
                    m_lbl, f"S3-{r.get('direction')}", str(r.get("swap_id")), r.get("arm"),
                    f"{float(r['e2e_speedup']):.3f}x", "—" if r.get("lpips") is None else f"{float(r['lpips']):.4f}",
                    f"ghost={r.get('ghost_dclip')}, reuse={r.get('reuse_refs')}",
                ]
            )
        for r in h2.get("s4_dynamic", []):
            s4_rows.append(
                [
                    m_lbl, "S4-Dyn", str(r.get("op")), r.get("arm"),
                    f"{float(r['e2e_speedup']):.3f}x", "—" if r.get("lpips") is None else f"{float(r['lpips']):.4f}",
                    f"ghostB={r.get('ghost_b_dclip')}, reuse={r.get('reuse_refs')}",
                ]
            )
        for r in h2.get("r10_pool", []):
            s4_rows.append(
                [
                    m_lbl, f"R{r.get('rounds')}-Pool", str(r.get("case_id")), r.get("arm"),
                    f"{float(r['amortized_speedup']):.3f}x", f"{float(r['mean_lpips']):.4f}",
                    f"worst={float(r['worst_lpips']):.4f}, promo={r.get('anchor_promotions')}",
                ]
            )
    _emit_table(
        "S4_dynamic_lifecycle",
        "Table S4. 3-Model Dynamic Lifecycle (R=5 512/1024, S3 Swap, S4 Add/Drop, R=10 CleanAnchorPool)",
        ["Model", "Stage", "Case/Op", "Arm", "Spd", "Mean LPIPS", "Notes"],
        s4_rows,
        col_spec="llllrrl",
    )

    # Table S5: 3-Model Progressive Component Ablation Ladder (Val12)
    s5_rows: list[list[Any]] = []
    for sid in ("H7Q_ablation", "H7F_ablation", "H7O_ablation"):
        obj = shards.get(sid)
        if not (obj and obj.get("status") == "ok"):
            continue
        for a in obj.get("ladder_summary", []):
            ps_s, _, _ = _fmt_psnr_cols(a)
            s5_rows.append(
                [
                    a.get("model"), a.get("arm"), a.get("n"), ps_s,
                    _fmt_ci(a.get("lpips_ci")), a.get("lpips_pass_05", "—"),
                    f"{float(a.get('mac_speedup_mean', 1.0)):.3f}x",
                    _fmt_ci(a.get("e2e_speedup_ci"), digits=3, suffix="x"),
                    f"{float(a.get('fallback_pct', 0.0)):.1f}%",
                ]
            )
    _emit_table(
        "S5_component_ladder",
        "Table S5. 3-Model Progressive Component Ablation Ladder (Val12)",
        ["Model", "Step", "N", "MSE-PSNR", "LPIPS [95% CI]", "<=0.05", "MAC Spd", "E2E Spd [95% CI]", "FB%"],
        s5_rows,
        col_spec="llrrlrrlr",
    )

    # Table S6: 3-Model Selector Scorecard + Hyperparameter Sensitivity (Val12)
    s6_rows: list[list[Any]] = []
    for sid, m_lbl in (("H1Q", "qwen-2509"), ("H1F", "flux2-klein-4b"), ("H7O_ablation", "omnigen2")):
        obj = shards.get(sid)
        if not (obj and obj.get("status") == "ok"):
            continue
        sc = obj.get("selector_scorecard") if sid == "H7O_ablation" else obj.get("scorecard")
        arms = obj.get("selector_arm_summary") if sid == "H7O_ablation" else obj.get("arm_summary")
        sc = sc or {}
        arms = list(arms or [])
        if sid == "H7O_ablation" and not any(a.get("arm") == "Strong-Within-PerRef" for a in arms):
            h6o_v = shards.get("H6O_val")
            steps_match = (
                h6o_v is not None
                and (
                    h6o_v.get("steps") is None
                    or obj.get("steps") is None
                    or int(h6o_v["steps"]) == int(obj["steps"])
                )
            )
            if h6o_v and h6o_v.get("status") == "ok" and steps_match:
                for a in (h6o_v.get("val12") or {}).get("arm_summary", []):
                    if a.get("arm") == "Strong-Within-PerRef":
                        arms.append(a)
        top1_s = f"{sc.get('sensitive_ref_top1_acc')} ({sc.get('sensitive_ref_top1_counts')})"
        for a in arms:
            if a.get("arm") not in ("Native", "Strong-Within-PerRef", "Cross-WholeBundle", "Fixed-Ref0", "Random-PerRef", "Online-PerRef", "Oracle-PerRef"):
                continue
            s6_rows.append(
                [
                    m_lbl, "Scorecard", a.get("arm"), a.get("n"),
                    _fmt_ci(a.get("lpips_ci")), f"{float(a.get('mac_speedup_mean', 1.0)):.3f}x",
                    _fmt_ci(a.get("e2e_speedup_ci"), digits=3, suffix="x"),
                    f"{100.0 * float(a.get('fallback_rate', 0.0)):.1f}%",
                    top1_s if a.get("arm") == "Online-PerRef" else "—",
                ]
            )
    for sid in ("H7Q_ablation", "H7F_ablation", "H7O_ablation"):
        obj = shards.get(sid)
        if not (obj and obj.get("status") == "ok"):
            continue
        for a in obj.get("sensitivity_summary", []):
            s6_rows.append(
                [
                    a.get("model"), f"Sens:{a.get('axis')}", a.get("setting"), a.get("n"),
                    _fmt_ci(a.get("lpips_ci")), f"{float(a.get('mac_speedup_mean', 1.0)):.3f}x",
                    _fmt_ci(a.get("e2e_speedup_ci"), digits=3, suffix="x"),
                    f"{float(a.get('fallback_pct', 0.0)):.1f}%", "—",
                ]
            )
    _emit_table(
        "S6_selector_and_sensitivity",
        "Table S6. 3-Model Selector Scorecard (Oracle/Random/Fixed-Ref0/Top-1) and Sensitivity Sweep (Val12)",
        ["Model", "Axis", "Arm / Setting", "N", "LPIPS [95% CI]", "MAC Spd", "E2E Spd [95% CI]", "FB%", "Top-1 Acc"],
        s6_rows,
        col_spec="lllrlrlrr",
    )

    # Table S7: 3-Model Speedup-vs-LPIPS Pareto Frontier (Val12)
    s7_rows: list[list[Any]] = []
    for sid in ("H7Q_ablation", "H7F_ablation", "H7O_ablation"):
        obj = shards.get(sid)
        if not (obj and obj.get("status") == "ok"):
            continue
        for a in obj.get("pareto_summary", []):
            ps_s, _, _ = _fmt_psnr_cols(a)
            s7_rows.append(
                [
                    a.get("model"), a.get("family"), a.get("operating_point"), a.get("n"), ps_s,
                    _fmt_ci(a.get("lpips_ci")), a.get("lpips_pass_05", "—"),
                    f"{float(a.get('mac_speedup_mean', 1.0)):.3f}x",
                    _fmt_ci(a.get("e2e_speedup_ci"), digits=3, suffix="x"),
                ]
            )
    _emit_table(
        "S7_pareto_frontier",
        "Table S7. 3-Model Speedup-vs-LPIPS Pareto Frontier (Val12)",
        ["Model", "Family", "Operating Point", "N", "MSE-PSNR", "LPIPS [95% CI]", "<=0.05", "MAC Spd", "E2E Spd [95% CI]"],
        s7_rows,
        col_spec="lllrrlrrl",
    )

    # Table S8: 3-Model Multi-Seed Stability (Val12)
    s8_rows: list[list[Any]] = []
    for sid in ("H7Q_ablation", "H7F_ablation", "H7O_ablation"):
        obj = shards.get(sid)
        if not (obj and obj.get("status") == "ok"):
            continue
        for a in obj.get("multiseed_summary", []):
            lp_ms = "—" if a.get("lpips_mean") is None else f"{float(a['lpips_mean']):.4f} +/- {float(a.get('lpips_std', 0.0)):.4f}"
            sp_ms = f"{float(a['e2e_speedup_mean']):.3f}x +/- {float(a.get('e2e_speedup_std', 0.0)):.3f}x"
            ag_s = "—" if a.get("decision_agreement_rate") is None else f"{100.0 * float(a['decision_agreement_rate']):.1f}%"
            s8_rows.append(
                [
                    a.get("model"), a.get("arm"), a.get("n_cases"), a.get("n_seeds"),
                    lp_ms, sp_ms, f"{float(a.get('mac_speedup_mean', 1.0)):.3f}x",
                    f"{float(a.get('fallback_pct', 0.0)):.1f}%", ag_s,
                ]
            )
    _emit_table(
        "S8_multiseed_stability",
        "Table S8. 3-Model Multi-Seed Stability (Val12, 4 Seeds)",
        ["Model", "Arm", "Cases", "Seeds", "LPIPS (mean +/- std)", "E2E Spd (mean +/- std)", "MAC Spd", "FB%", "Decision Agree%"],
        s8_rows,
        col_spec="llrrllrrr",
    )

    # Table S9: 3-Model Memory Footprint Scaling (K=1..4 x {512^2, 1024^2})
    s9_rows: list[list[Any]] = []
    for model in MAIN_TABLE_MODELS:
        m_sc = [r for r in scale_rows.get(model, []) if _normalise_arm(r.get("arm")) == "Online-PerRef-FullSystem"]
        m_sc.sort(key=lambda r: (int(_coerce_round(r.get("resolution")) or 0), int(_coerce_round(r.get("k_refs")) or 0)))
        for r in m_sc:
            bf = _numeric(r, "bank_bf16_mib")
            i8 = _numeric(r, "bank_int8_mib")
            comp = f"{(bf / i8):.2f}x" if (bf is not None and i8 is not None and i8 > 0) else "—"
            h2d = _numeric(r, "h2d_mib")
            vram = _numeric(r, "peak_vram_mib")
            s9_rows.append(
                [
                    model,
                    _coerce_round(r.get("resolution")),
                    _coerce_round(r.get("k_refs")),
                    f"{bf:.2f}" if bf is not None else "—",
                    f"{i8:.2f}" if i8 is not None else "—",
                    comp,
                    f"{h2d:.2f}" if h2d is not None else "—",
                    f"{vram:.1f}" if vram is not None else "—",
                ]
            )
    _emit_table(
        "S9_memory_footprint",
        "Table S9. 3-Model Memory Footprint Scaling (K=1..4 x {512^2, 1024^2})",
        ["Model", "Res", "K", "BF16 Bank (MiB)", "INT8 Bank (MiB)", "Comp Ratio", "H2D (MiB)", "Peak VRAM (MiB)"],
        s9_rows,
        col_spec="lrrrrrrr",
    )

    # Table S10: Final36 Aging Main-Table System Savings (H10A_*)
    if any(shards.get(s) and shards[s].get("status") == "ok" for s in V2_7_AGING_MAIN_SHARDS):
        s10_rows: list[list[Any]] = []
        for model in MAIN_TABLE_MODELS:
            m_rows = final_by_model.get(model, [])
            nat_tot_by_pt: dict[tuple[str, Any], float] = {}
            nat_tot_by_eval: dict[Any, float] = {}
            for r in m_rows:
                if _normalise_arm(r.get("arm")) == "Native":
                    nt = _numeric(r, "total_request_s")
                    if nt is not None and nt > 0.0:
                        pt_k = r.get("eval_id") or _infer_round_idx(r)
                        nat_tot_by_pt[(str(r.get("case_id", "")), pt_k)] = nt
                        if r.get("eval_id") is not None:
                            nat_tot_by_eval[r.get("eval_id")] = nt
            for arm in ("Online-PerRef-Aging", "Combined-Online-Aging+CacheDiT"):
                if (model, arm) in STRUCTURALLY_NA_MODEL_ARMS:
                    continue
                sub = [r for r in m_rows if _normalise_arm(r.get("arm")) == arm]
                if not sub:
                    continue
                lps = [float(x["lpips"]) for x in sub if _numeric(x, "lpips") is not None]
                spds = [float(x["e2e_speedup"]) for x in sub if _numeric(x, "e2e_speedup") is not None]
                h2ds = [float(x["h2d_mib"]) for x in sub if _numeric(x, "h2d_mib") is not None]
                waits = [float(x["h2d_wait_ms"]) for x in sub if _numeric(x, "h2d_wait_ms") is not None]
                savs = [float(x["cross_ram_saving_pct"]) for x in sub if _numeric(x, "cross_ram_saving_pct") is not None]
                banks = [float(x["bank_int8_mib"]) for x in sub if _numeric(x, "bank_int8_mib") is not None]
                sum_nat_tot = 0.0
                sum_arm_tot = 0.0
                for x in sub:
                    arm_tot = _numeric(x, "total_request_s")
                    if arm_tot is not None and arm_tot > 0.0:
                        pt_k = x.get("eval_id") or _infer_round_idx(x)
                        nat_val = nat_tot_by_pt.get((str(x.get("case_id", "")), pt_k))
                        if nat_val is None and x.get("eval_id") is not None:
                            nat_val = nat_tot_by_eval.get(x.get("eval_id"))
                        if nat_val is None:
                            nat_val = _numeric(x, "native_total_request_s")
                        if nat_val is not None and nat_val > 0.0:
                            sum_nat_tot += nat_val
                            sum_arm_tot += arm_tot
                ros_s = f"{(sum_nat_tot / sum_arm_tot):.3f}x" if sum_arm_tot > 0.0 else "—"
                hs = sorted({int(_coerce_round(x.get("handoff_age"))) for x in sub if _coerce_round(x.get("handoff_age")) is not None})
                h_s = ",".join(str(v) for v in hs) if hs else "—"
                pass05 = f"{sum(1 for v in lps if v <= 0.05)}/{len(lps)}" if lps else "—"
                s10_rows.append(
                    [
                        model,
                        arm,
                        h_s,
                        len(sub),
                        f"{(sum(lps) / len(lps)):.4f}" if lps else "—",
                        pass05,
                        f"{(sum(spds) / len(spds)):.3f}x" if spds else "—",
                        ros_s,
                        f"{(sum(h2ds) / len(h2ds)):.2f}" if h2ds else "—",
                        f"{(sum(waits) / len(waits)):.2f}" if waits else "—",
                        f"{(sum(savs) / len(savs)):.1f}%" if savs else "—",
                        f"{(sum(banks) / len(banks)):.2f}" if banks else "—",
                    ]
                )
        if s10_rows:
            _emit_table(
                "S10_aging_system_savings",
                "Table S10. Final36 Online-PerRef-Aging System Savings (H10A)",
                ["Model", "Method", "h_cal", "N", "Mean LPIPS", "<=0.05", "Mean E2E Spd", "Ratio-of-Sums E2E Spd", "Mean H2D(MiB)", "H2D Wait(ms)", "Cross-RAM Saved%", "Bank INT8(MiB)"],
                s10_rows,
                col_spec="llrrrrrrrrrr",
            )

    # Qualitative Visual Grids Index
    grid_rows: list[list[Any]] = []
    for sid in ("H7Q_ablation", "H7F_ablation", "H7O_ablation"):
        obj = shards.get(sid)
        if not (obj and obj.get("status") == "ok"):
            continue
        for g in obj.get("visual_grids", []):
            grid_rows.append([obj.get("model"), g.get("case_id"), len(g.get("panels", [])), g.get("grid_path")])
    if grid_rows:
        tables_json["visual_grids"] = {"title": "Qualitative Visual Grids", "rows": grid_rows}
        md.extend(_render_simple_md_table("Appendix. Qualitative Visual Comparison Grids", ["Model", "Case", "Panels", "Grid Path"], grid_rows))

    supp = {
        "run_dir": str(run_dir),
        "tables": tables_json,
        "s2_alignment_mismatch_count": len(s2_alignment_mismatches),
        "s2_alignment_mismatches": s2_alignment_mismatches,
    }
    (run_dir / "SUPPLEMENTARY_TABLES.md").write_text("\n".join(md).rstrip() + "\n", encoding="utf-8")
    (run_dir / "SUPPLEMENTARY_TABLES.tex").write_text("\n".join(tex).rstrip() + "\n", encoding="utf-8")
    (run_dir / "SUPPLEMENTARY_TABLES.json").write_text(json.dumps(supp, indent=2) + "\n", encoding="utf-8")
    return supp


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


def _normalise_model_name(model: Any) -> str:
    m = str(model or "").strip()
    return {
        "qwen-2509": "Qwen-Image-Edit-2509",
        "qwen": "Qwen-Image-Edit-2509",
        "qwen-lightning8": "Qwen-Image-Edit-2509-Lightning-8Step",
        "qwen_lightning8": "Qwen-Image-Edit-2509-Lightning-8Step",
        "qwen-2509-lightning-8step": "Qwen-Image-Edit-2509-Lightning-8Step",
        "qwen-image-2.1": "Qwen-Image-2.1",
        "qwen21": "Qwen-Image-2.1",
        "flux2-klein-4b": "FLUX.2-klein-4B",
        "flux2": "FLUX.2-klein-4B",
        "omnigen2": "OmniGen2",
    }.get(m.lower(), m)


def _is_h11_shard(sid: str) -> bool:
    return sid.startswith(("H11_", "H11Q_", "H11O_", "H11QL_", "H11F_"))


def _is_h12_shard(sid: str) -> bool:
    return sid.startswith("H12")


def _discover_and_load_shards(
    run_dir: Path,
    extra_run_dirs: Sequence[Path | str] = (),
) -> tuple[dict[str, dict[str, Any]], list[Path], dict[str, str]]:
    """Load shard result.json files read-only; primary run_dir always takes precedence."""
    resolved_extras: list[Path] = []
    seen_dirs: set[Path] = {run_dir}
    for raw_item in extra_run_dirs:
        for part in str(raw_item).split(","):
            part_s = part.strip()
            if not part_s:
                continue
            cand = Path(part_s).expanduser().resolve()
            if cand not in seen_dirs:
                seen_dirs.add(cand)
                resolved_extras.append(cand)

    search_dirs = [run_dir, *resolved_extras]
    known_sids: list[str] = [
        *ALL_V2_SHARDS,
        *ALL_V2_1_SHARDS,
        *V2_2_PROBE_SHARDS,
        *ALL_V2_3_SHARDS,
        *V2_4_SUPP_SHARDS,
        *V2_5_P0_GATE_SHARDS,
        *ALL_V2_6_SHARDS,
        *V2_7_AGING_MAIN_SHARDS,
    ]
    h11_sids_set: set[str] = set()
    h12_sids_set: set[str] = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        try:
            for sub in d.iterdir():
                if sub.is_dir() and (sub / "result.json").is_file():
                    if _is_h11_shard(sub.name):
                        h11_sids_set.add(sub.name)
                    elif _is_h12_shard(sub.name):
                        h12_sids_set.add(sub.name)
        except OSError:
            continue

    all_sids = [*known_sids, *sorted(h11_sids_set), *sorted(h12_sids_set)]
    shards: dict[str, dict[str, Any]] = {}
    provenance: dict[str, str] = {}
    for sid in all_sids:
        for d in search_dirs:
            res_path = d / sid / "result.json"
            obj = _read_json(res_path)
            if obj is not None:
                shards[sid] = obj
                provenance[sid] = str(res_path)
                break
    return shards, resolved_extras, provenance


def _mean_opt(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return (sum(clean) / len(clean)) if clean else None


def _extract_bytes(row: dict[str, Any], bytes_key: str, mib_key: str) -> float | None:
    b_val = _numeric(row, bytes_key)
    if b_val is not None:
        return b_val
    mib_val = _numeric(row, mib_key)
    if mib_val is not None:
        return float(mib_val) * 1024.0 * 1024.0
    return None


def _audit_val(row: dict[str, Any], key: str) -> float | None:
    v = _numeric(row, key)
    if v is not None:
        return v
    aa = row.get("action_audit")
    if isinstance(aa, dict):
        return _numeric(aa, key)
    return None


def _psnr_from_rows(items: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    psnr_values: list[float] = []
    mse_values: list[float] = []
    exact_flags: list[bool] = []
    for r in items:
        ex_r = r.get("exact_match")
        mse_r = _numeric(r, "mse")
        ps_r = _numeric(r, "psnr", "mse_psnr", "finite_psnr")
        if ex_r is True or (ps_r is not None and ps_r >= 998.0):
            psnr_values.append(999.0)
            mse_values.append(0.0 if mse_r is None else mse_r)
            exact_flags.append(True)
        elif ps_r is not None or mse_r is not None:
            if mse_r is None and ps_r is not None:
                mse_r = 10.0 ** (-ps_r / 10.0)
            if ps_r is None and mse_r is not None:
                ps_r = 999.0 if mse_r <= 0.0 else float(10.0 * math.log10(1.0 / mse_r))
            psnr_values.append(float(ps_r))  # type: ignore[arg-type]
            mse_values.append(float(mse_r))  # type: ignore[arg-type]
            exact_flags.append(bool(ex_r) if ex_r is not None else (mse_r <= 0.0))  # type: ignore[operator]
    if not psnr_values:
        return None, None
    p_info = summarize_psnr_mse(
        psnr_values,
        mse_values=mse_values if len(mse_values) == len(psnr_values) else None,
        exact_flags=exact_flags if len(exact_flags) == len(psnr_values) else None,
    )
    return p_info.get("mse_psnr"), p_info.get("finite_psnr")


def _sub_group_breakdown(items: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in items:
        gv = r.get(key)
        if gv is None or str(gv) == "":
            continue
        grouped.setdefault(str(gv), []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for gv in sorted(grouped):
        sub = grouped[gv]
        mse_p, fin_p = _psnr_from_rows(sub)
        out[gv] = {
            "n": len(sub),
            "mean_lpips": _mean_opt([_numeric(r, "lpips", "mean_lpips") for r in sub]),
            "psnr": mse_p,
            "finite_psnr": fin_p,
            "mean_mac_speedup": _mean_opt([_numeric(r, "mac_speedup", "theoretical_macs_speedup") for r in sub]),
            "mean_e2e_speedup": _mean_opt([_numeric(r, "e2e_speedup", "amortized_speedup", "speedup") for r in sub]),
        }
    return out


def _fallback_reason_breakdown(items: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in items:
        reason = r.get("fallback_reason")
        if reason is None or str(reason).strip() == "":
            dec = r.get("online_decision")
            if isinstance(dec, dict):
                reason = dec.get("fallback_reason")
        key = str(reason).strip() if (reason is not None and str(reason).strip() != "") else "unknown"
        counts[key] = counts.get(key, 0) + 1
    return counts


def _aggregate_h11_cal12_arm(model: str, block: str, arm: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    mse_p, fin_p = _psnr_from_rows(items)
    mv_flags = [bool(r.get("mechanism_valid", True)) for r in items]
    mv_rate = (sum(1 for ok in mv_flags if ok) / len(mv_flags)) if mv_flags else None
    return {
        "model": model,
        "block": block,
        "arm": arm,
        "n": len(items),
        "mechanism_valid_rate": mv_rate,
        "mechanism_valid": (mv_rate is not None and mv_rate > 0.0) if mv_rate is not None else None,
        "n_fresh_steps": _mean_opt([_audit_val(r, "n_fresh_steps") for r in items]),
        "n_within_steps": _mean_opt([_audit_val(r, "n_within_steps") for r in items]),
        "n_cross_steps": _mean_opt([_audit_val(r, "n_cross_steps") for r in items]),
        "n_refresh_steps": _mean_opt([_audit_val(r, "n_refresh_steps") for r in items]),
        "n_noisy_skipped_sites": _mean_opt([_audit_val(r, "n_noisy_skipped_sites") for r in items]),
        "n_noisy_skipped_blocks": _mean_opt([_audit_val(r, "n_noisy_skipped_blocks") for r in items]),
        "n_late_cfg_skipped_steps": _mean_opt([_audit_val(r, "n_late_cfg_skipped_steps") for r in items]),
        "h2d_bytes": _mean_opt([_extract_bytes(r, "h2d_bytes", "h2d_mib") for r in items]),
        "bank_ram_bytes": _mean_opt([_extract_bytes(r, "bank_ram_bytes", "bank_int8_mib") for r in items]),
        "lpips": _mean_opt([_numeric(r, "lpips", "mean_lpips") for r in items]),
        "psnr": mse_p,
        "finite_psnr": fin_p,
        "clip_t_cand": _mean_opt([_numeric(r, "clip_t_cand") for r in items]),
        "mean_ref_clip_i_cand": _mean_opt([_numeric(r, "mean_ref_clip_i_cand") for r in items]),
        "min_ref_clip_i_cand": _mean_opt([_numeric(r, "min_ref_clip_i_cand") for r in items]),
        "clip_sim_to_native": _mean_opt([_numeric(r, "clip_sim_to_native") for r in items]),
        "delta_clip_t": _mean_opt([_numeric(r, "delta_clip_t", "mean_delta_clip_t") for r in items]),
        "delta_mean_ref_clip_i": _mean_opt([_numeric(r, "delta_mean_ref_clip_i", "mean_delta_clip_i") for r in items]),
        "delta_min_ref_clip_i": _mean_opt([_numeric(r, "delta_min_ref_clip_i") for r in items]),
        "mac_speedup": _mean_opt([_numeric(r, "mac_speedup", "theoretical_macs_speedup") for r in items]),
        "e2e_speedup": _mean_opt([_numeric(r, "e2e_speedup", "amortized_speedup", "speedup") for r in items]),
        "category_breakdown": _sub_group_breakdown(items, "category"),
        "k_refs_breakdown": _sub_group_breakdown(items, "k_refs"),
        "fallback_reason_breakdown": _fallback_reason_breakdown(items),
    }


def _apply_honest_naming(arm: str, target_tier: str | None, mean_lpips: float | None) -> tuple[str | None, str | None]:
    tier = target_tier
    if tier is None:
        low = arm.lower()
        if "safe" in low:
            tier = "Safe"
        elif "fast" in low:
            tier = "Fast"
    if tier == "Safe" and mean_lpips is not None and mean_lpips > 0.040:
        return tier, ("Fast" if mean_lpips <= 0.050 else "Aggressive-OverCap")
    if tier == "Fast" and mean_lpips is not None and mean_lpips > 0.050:
        return tier, "Aggressive-OverCap"
    return tier, None


def _summarize_h11_operating_points(
    split_rows: list[dict[str, Any]],
    ref_rows_by_model: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in split_rows:
        m = _normalise_model_name(r.get("model") or "")
        arm = _normalise_arm(r.get("arm"))
        grouped.setdefault((m, arm), []).append(r)

    out: list[dict[str, Any]] = []
    for (m, arm), items in sorted(grouped.items()):
        lp_by_case: dict[str, list[float]] = {}
        e2e_by_case: dict[str, list[float]] = {}
        lps: list[float] = []
        for idx, r in enumerate(items):
            cid = str(r.get("case_id", r.get("eval_id", idx)))
            lp = _numeric(r, "lpips", "mean_lpips")
            if lp is not None:
                lps.append(lp)
                lp_by_case.setdefault(cid, []).append(lp)
            spd = _numeric(r, "e2e_speedup", "amortized_speedup", "speedup")
            if spd is not None:
                e2e_by_case.setdefault(cid, []).append(spd)

        lp_ci = cluster_bootstrap_ci(lp_by_case)
        e2e_ci = cluster_bootstrap_ci(e2e_by_case)
        mean_lpips = lp_ci.get("mean")
        mean_e2e = e2e_ci.get("mean")
        mse_p, fin_p = _psnr_from_rows(items)
        pass_04 = sum(1 for v in lps if v <= 0.04)
        pass_05 = sum(1 for v in lps if v <= 0.05)
        pass_rate_04 = (pass_04 / len(lps)) if lps else None
        pass_rate_05 = (pass_05 / len(lps)) if lps else None
        worst_case_lpips = max(lps) if lps else None

        cat_bd = _sub_group_breakdown(items, "category")
        cat_with_lp = [(c, info["mean_lpips"]) for c, info in cat_bd.items() if info.get("mean_lpips") is not None]
        worst_category = max(cat_with_lp, key=lambda kv: (float(kv[1]), kv[0]))[0] if cat_with_lp else None

        explicit_tier = next((str(r["target_tier"]) for r in items if r.get("target_tier")), None)
        if explicit_tier is None:
            tgt_lbl = next((str(r["target_label"]) for r in items if r.get("target_label")), None)
            if tgt_lbl:
                if "safe" in tgt_lbl.lower():
                    explicit_tier = "Safe"
                elif "fast" in tgt_lbl.lower():
                    explicit_tier = "Fast"
        target_tier, downgraded_label = _apply_honest_naming(
            arm,
            explicit_tier,
            float(mean_lpips) if mean_lpips is not None else None,
        )

        # Pair vs Online-PerRef-Aging or Aging-Base50 across split_rows + main/val reference rows
        pool_rows = [
            *items,
            *[r for r in split_rows if _normalise_model_name(r.get("model") or "") == m],
            *ref_rows_by_model.get(m, []),
        ]
        by_pt_arm: dict[tuple[Any, str], dict[str, Any]] = {}
        for pr in pool_rows:
            pt = pr.get("eval_id")
            if pt is None:
                pt = (pr.get("case_id"), _infer_round_idx(pr))
            by_pt_arm[(pt, _normalise_arm(pr.get("arm")))] = pr

        paired_dlpip_vs_aging: dict[str, Any] | None = None
        paired_de2e_vs_aging: dict[str, Any] | None = None
        for base_arm in ("Online-PerRef-Aging", "Aging-Base50"):
            dlp_c: dict[str, list[float]] = {}
            dsp_c: dict[str, list[float]] = {}
            seed_missing_paired = 0
            for r in items:
                pt = r.get("eval_id")
                if pt is None:
                    pt = (r.get("case_id"), _infer_round_idx(r))
                rb = by_pt_arm.get((pt, base_arm))
                if rb is None:
                    continue
                r_cid, r_r, r_s = str(r.get("case_id", "")), _infer_round_idx(r), r.get("seed")
                rb_cid, rb_r, rb_s = str(rb.get("case_id", "")), _infer_round_idx(rb), rb.get("seed")
                seed_ok = (r_s is None) or (rb_s is None) or (r_s == rb_s)
                if (r_cid, r_r) != (rb_cid, rb_r) or not seed_ok:
                    continue
                if (r_s is None) != (rb_s is None):
                    seed_missing_paired += 1
                cid = str(r.get("case_id", pt))
                lo, lb = _numeric(r, "lpips", "mean_lpips"), _numeric(rb, "lpips", "mean_lpips")
                if lo is not None and lb is not None:
                    dlp_c.setdefault(cid, []).append(lo - lb)
                so, sb = _numeric(r, "e2e_speedup", "amortized_speedup"), _numeric(rb, "e2e_speedup", "amortized_speedup")
                if so is not None and sb is not None:
                    dsp_c.setdefault(cid, []).append(so - sb)
            if dlp_c or dsp_c:
                paired_dlpip_vs_aging = {
                    "baseline_arm": base_arm,
                    "n": sum(len(v) for v in dlp_c.values()),
                    "seed_missing_paired_count": seed_missing_paired,
                    "ci": cluster_bootstrap_ci(dlp_c),
                }
                paired_de2e_vs_aging = {
                    "baseline_arm": base_arm,
                    "n": sum(len(v) for v in dsp_c.values()),
                    "seed_missing_paired_count": seed_missing_paired,
                    "ci": cluster_bootstrap_ci(dsp_c),
                }
                break

        if paired_de2e_vs_aging is not None and (paired_de2e_vs_aging["ci"] or {}).get("mean") is not None:
            e2e_positive_delta = bool(float(paired_de2e_vs_aging["ci"]["mean"]) > 0.0)
        else:
            e2e_positive_delta = bool(mean_e2e is not None and float(mean_e2e) > 1.0)

        mv_flags = [bool(r.get("mechanism_valid", True)) for r in items]
        mv_rate = (sum(1 for ok in mv_flags if ok) / len(mv_flags)) if mv_flags else None
        gate_status = next((str(r["gate_status"]) for r in items if r.get("gate_status")), None)
        if not gate_status:
            is_safe_target = "safe" in str(target_tier or arm).lower()
            if mv_rate is not None and mv_rate <= 0.0:
                gate_status = "failed_mechanism_invalid"
            elif mean_lpips is None or not math.isfinite(float(mean_lpips)):
                gate_status = "unscored"
            elif float(mean_lpips) <= 0.040 and is_safe_target:
                gate_status = "passed_safe"
            elif float(mean_lpips) <= 0.050:
                gate_status = "passed_fast"
            else:
                gate_status = "failed_overcap_diagnostic"
        out.append(
            {
                "model": m,
                "arm": arm,
                "target_tier": target_tier,
                "downgraded_label": downgraded_label,
                "honest_label": downgraded_label if downgraded_label is not None else (target_tier or arm),
                "gate_status": gate_status,
                "mechanism_valid_rate": mv_rate,
                "n": len(items),
                "lpips": mean_lpips,
                "lpips_ci": lp_ci,
                "psnr": mse_p,
                "finite_psnr": fin_p,
                "lpips_pass_04": f"{pass_04}/{len(lps)}" if lps else "—",
                "pass_rate_04": pass_rate_04,
                "lpips_pass_05": f"{pass_05}/{len(lps)}" if lps else "—",
                "pass_rate_05": pass_rate_05,
                "worst_case_lpips": worst_case_lpips,
                "worst_category": worst_category,
                "paired_dlpip_vs_aging": paired_dlpip_vs_aging,
                "paired_de2e_vs_aging": paired_de2e_vs_aging,
                "mac_speedup": _mean_opt([_numeric(r, "mac_speedup", "theoretical_macs_speedup") for r in items]),
                "e2e_speedup": mean_e2e,
                "e2e_speedup_ci": e2e_ci,
                "e2e_positive_delta": e2e_positive_delta,
                "clip_t_cand": _mean_opt([_numeric(r, "clip_t_cand") for r in items]),
                "mean_ref_clip_i_cand": _mean_opt([_numeric(r, "mean_ref_clip_i_cand") for r in items]),
                "min_ref_clip_i_cand": _mean_opt([_numeric(r, "min_ref_clip_i_cand") for r in items]),
                "clip_sim_to_native": _mean_opt([_numeric(r, "clip_sim_to_native") for r in items]),
                "delta_clip_t": _mean_opt([_numeric(r, "delta_clip_t", "mean_delta_clip_t") for r in items]),
                "delta_mean_ref_clip_i": _mean_opt([_numeric(r, "delta_mean_ref_clip_i", "mean_delta_clip_i") for r in items]),
                "fallback_reason_breakdown": _fallback_reason_breakdown(items),
                "n_fresh_steps": _mean_opt([_audit_val(r, "n_fresh_steps") for r in items]),
                "n_within_steps": _mean_opt([_audit_val(r, "n_within_steps") for r in items]),
                "n_cross_steps": _mean_opt([_audit_val(r, "n_cross_steps") for r in items]),
                "n_refresh_steps": _mean_opt([_audit_val(r, "n_refresh_steps") for r in items]),
                "n_noisy_skipped_sites": _mean_opt([_audit_val(r, "n_noisy_skipped_sites") for r in items]),
                "n_noisy_skipped_blocks": _mean_opt([_audit_val(r, "n_noisy_skipped_blocks") for r in items]),
                "n_late_cfg_skipped_steps": _mean_opt([_audit_val(r, "n_late_cfg_skipped_steps") for r in items]),
            }
        )
    return out


def _build_and_write_h11_expanded_scan(
    run_dir: Path,
    shards: dict[str, dict[str, Any]],
    final_by_model: dict[str, list[dict[str, Any]]],
    val_by_model: dict[str, list[dict[str, Any]]],
    provenance: dict[str, str] | None = None,
) -> tuple[dict[str, Any], Path, Path] | None:
    h11_shards = {
        sid: obj
        for sid, obj in sorted(shards.items())
        if _is_h11_shard(sid) and isinstance(obj, dict) and obj.get("status") in (None, "ok")
    }
    if not h11_shards:
        return None

    cal12_raw_rows: list[dict[str, Any]] = []
    cal12_preagg_arms: list[dict[str, Any]] = []
    val12_rows: list[dict[str, Any]] = []
    final36_rows: list[dict[str, Any]] = []
    frozen_candidates: list[dict[str, Any]] = []
    h11_r5_sessions: list[dict[str, Any]] = []
    h11_scale_1024: list[dict[str, Any]] = []
    h11_swap_spot: list[dict[str, Any]] = []
    h11_paired_timing_3x: list[dict[str, Any]] = []
    h11_contact_sheets: dict[str, dict[str, str | None]] = {}

    for sid, obj in h11_shards.items():
        shard_model = _normalise_model_name(obj.get("model") or obj.get("model_key") or "")

        def _tag(r: dict[str, Any]) -> dict[str, Any]:
            return {**r, "model": _normalise_model_name(r.get("model") or shard_model), "shard": sid}

        if isinstance(obj.get("r5_sessions"), list):
            h11_r5_sessions.extend(_tag(r) for r in obj["r5_sessions"] if isinstance(r, dict))
        if isinstance(obj.get("scale_1024_records"), list):
            h11_scale_1024.extend(_tag(r) for r in obj["scale_1024_records"] if isinstance(r, dict))
        if isinstance(obj.get("swap_spot_records"), list):
            h11_swap_spot.extend(_tag(r) for r in obj["swap_spot_records"] if isinstance(r, dict))
        if isinstance(obj.get("paired_timing_3x"), list):
            h11_paired_timing_3x.extend(_tag(r) for r in obj["paired_timing_3x"] if isinstance(r, dict))
        if isinstance(obj.get("contact_sheets"), dict) and obj["contact_sheets"]:
            h11_contact_sheets[sid] = {str(k): (str(v) if v is not None else None) for k, v in obj["contact_sheets"].items()}

        cal_items: list[Any] | None = None
        if isinstance(obj.get("cal12_all_arms"), list) and obj["cal12_all_arms"]:
            cal_items = obj["cal12_all_arms"]
        else:
            cal_json_raw = obj.get("cal12_all_arms_json")
            if isinstance(cal_json_raw, str) and cal_json_raw.strip():
                cal_json_path = Path(cal_json_raw)
                if not cal_json_path.is_file() and provenance and sid in provenance:
                    local_alt = Path(provenance[sid]).parent / cal_json_path.name
                    if local_alt.is_file():
                        cal_json_path = local_alt
                if cal_json_path.is_file():
                    try:
                        loaded_cal = json.loads(cal_json_path.read_text(encoding="utf-8"))
                        if isinstance(loaded_cal, list):
                            cal_items = loaded_cal
                    except Exception:
                        cal_items = None
            if cal_items is None and isinstance(obj.get("arm_summaries"), list):
                cal_items = obj["arm_summaries"]

        if cal_items is not None:
            for it in cal_items:
                if not isinstance(it, dict):
                    continue
                tagged = _tag(it)
                if ("eval_id" in tagged or "case_id" in tagged) and "n" not in tagged:
                    cal12_raw_rows.append(tagged)
                else:
                    if "lpips" not in tagged and tagged.get("mean_lpips") is not None:
                        tagged["lpips"] = tagged["mean_lpips"]
                    if "e2e_speedup" not in tagged and tagged.get("mean_e2e_speedup") is not None:
                        tagged["e2e_speedup"] = tagged["mean_e2e_speedup"]
                    if "mac_speedup" not in tagged and tagged.get("mean_mac_speedup") is not None:
                        tagged["mac_speedup"] = tagged["mean_mac_speedup"]
                    cal12_preagg_arms.append(tagged)
        if isinstance(obj.get("cal12"), dict) and isinstance(obj["cal12"].get("rows"), list):
            cal12_raw_rows.extend(_tag(r) for r in obj["cal12"]["rows"] if isinstance(r, dict))
        if isinstance(obj.get("cal12_rows"), list):
            cal12_raw_rows.extend(_tag(r) for r in obj["cal12_rows"] if isinstance(r, dict))
        if isinstance(obj.get("val12"), dict) and isinstance(obj["val12"].get("rows"), list):
            val12_rows.extend(_tag(r) for r in obj["val12"]["rows"] if isinstance(r, dict))
        if isinstance(obj.get("val12_rows"), list):
            val12_rows.extend(_tag(r) for r in obj["val12_rows"] if isinstance(r, dict))
        if isinstance(obj.get("frozen_candidates"), list):
            for fc in obj["frozen_candidates"]:
                if isinstance(fc, dict):
                    frozen_candidates.append(_tag(fc))
        if isinstance(obj.get("final36"), dict) and isinstance(obj["final36"].get("rows"), list):
            final36_rows.extend(_tag(r) for r in obj["final36"]["rows"] if isinstance(r, dict))
        if isinstance(obj.get("final36_rows"), list):
            final36_rows.extend(_tag(r) for r in obj["final36_rows"] if isinstance(r, dict))
        if isinstance(obj.get("rows"), list) and obj["rows"]:
            split_hint = str(obj.get("split") or "").lower()
            sid_low = sid.lower()
            if split_hint == "cal12" or "cal" in sid_low:
                cal12_raw_rows.extend(_tag(r) for r in obj["rows"] if isinstance(r, dict))
            elif split_hint == "val12" or "val" in sid_low:
                val12_rows.extend(_tag(r) for r in obj["rows"] if isinstance(r, dict))
            else:
                final36_rows.extend(_tag(r) for r in obj["rows"] if isinstance(r, dict))

    cal12_grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in cal12_raw_rows:
        m = _normalise_model_name(r.get("model") or "")
        blk = str(r.get("block") or "")
        arm = _normalise_arm(r.get("arm"))
        cal12_grouped.setdefault((m, blk, arm), []).append(r)

    cal12_all_arms: list[dict[str, Any]] = list(cal12_preagg_arms)
    for (m, blk, arm), items in sorted(cal12_grouped.items()):
        cal12_all_arms.append(_aggregate_h11_cal12_arm(m, blk, arm, items))

    val12_ops = _summarize_h11_operating_points(val12_rows, val_by_model)
    final36_ops = _summarize_h11_operating_points(final36_rows, final_by_model)

    expanded_summary = {
        "run_dir": str(run_dir),
        "h11_shards": sorted(h11_shards.keys()),
        "cal12_all_arms": cal12_all_arms,
        "cal12_raw_rows": cal12_raw_rows,
        "frozen_candidates": frozen_candidates,
        "val12_operating_points": val12_ops,
        "final36_operating_points": final36_ops,
        "r5_sessions": h11_r5_sessions,
        "scale_1024_records": h11_scale_1024,
        "swap_spot_records": h11_swap_spot,
        "paired_timing_3x": h11_paired_timing_3x,
        "contact_sheets": h11_contact_sheets,
    }

    md_lines: list[str] = [
        "# H11 Expanded-Scan Report",
        "",
        f"- **Run Dir**: `{run_dir}`",
        f"- **H11 Shards**: `{', '.join(sorted(h11_shards.keys()))}`",
        f"- **Retained Cal12 Arms**: `{len(cal12_all_arms)}` (100% retained across Blocks A–D)",
        "",
    ]

    if cal12_all_arms:
        md_lines.extend(
            [
                "## Cal12 All Arms (Blocks A–D)",
                "",
                "| Model | Block | Arm | N | Mech Valid | Fresh/Within/Cross/Refresh | Skipped (Sites/Blocks/LateCFG) | H2D (B) | Bank RAM (B) | PSNR | LPIPS | CLIP-T | CLIP-I | MAC Spd | E2E Spd |",
                "|---|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for a in cal12_all_arms:
            steps_s = "/".join(
                "—" if a.get(k) is None else f"{float(a[k]):.1f}"
                for k in ("n_fresh_steps", "n_within_steps", "n_cross_steps", "n_refresh_steps")
            )
            skip_s = "/".join(
                "—" if a.get(k) is None else f"{float(a[k]):.1f}"
                for k in ("n_noisy_skipped_sites", "n_noisy_skipped_blocks", "n_late_cfg_skipped_steps")
            )
            md_lines.append(
                f"| {a.get('model')} | {a.get('block', '')} | {a.get('arm')} | {a.get('n', '—')} | "
                f"{_fmt_matrix_value(a.get('mechanism_valid_rate'), 2)} | {steps_s} | {skip_s} | "
                f"{_fmt_matrix_value(a.get('h2d_bytes'), 0)} | {_fmt_matrix_value(a.get('bank_ram_bytes'), 0)} | "
                f"{_fmt_matrix_value(a.get('psnr'), 2)} | {_fmt_matrix_value(a.get('lpips'), 4)} | "
                f"{_fmt_matrix_value(a.get('clip_t_cand'), 4)} | {_fmt_matrix_value(a.get('mean_ref_clip_i_cand'), 4)} | "
                f"{_fmt_matrix_value(a.get('mac_speedup'), 3, 'x')} | {_fmt_matrix_value(a.get('e2e_speedup'), 3, 'x')} |"
            )
        md_lines.append("")

    for split_title, ops in (("Val12 Operating Points", val12_ops), ("Final36 Operating Points", final36_ops)):
        if not ops:
            continue
        md_lines.extend(
            [
                f"## {split_title} (Honest Naming: Safe <= 0.040, Fast <= 0.050)",
                "",
                "| Model | Arm | Target | Downgraded | Gate Status | Mech Valid | N | LPIPS [95% CI] | <=0.04 | <=0.05 | Worst LPIPS (Cat) | Paired dLPIPS vs Aging [95% CI] | E2E Spd | E2E+ |",
                "|---|---|---|---|---|---:|---:|---|---:|---:|---|---|---:|---|",
            ]
        )
        for op in ops:
            p_dl = op.get("paired_dlpip_vs_aging") or {}
            p_ci_s = f"{p_dl.get('baseline_arm')}: {_fmt_ci(p_dl.get('ci'), digits=4)}" if p_dl else "—"
            worst_s = (
                f"{float(op['worst_case_lpips']):.4f} ({op.get('worst_category') or '—'})"
                if op.get("worst_case_lpips") is not None
                else "—"
            )
            md_lines.append(
                f"| {op['model']} | {op['arm']} | {op.get('target_tier') or '—'} | {op.get('downgraded_label') or '—'} | "
                f"{op.get('gate_status') or '—'} | {_fmt_matrix_value(op.get('mechanism_valid_rate'), 2)} | "
                f"{op['n']} | {_fmt_ci(op.get('lpips_ci'), digits=4)} | {op.get('lpips_pass_04', '—')} | "
                f"{op.get('lpips_pass_05', '—')} | {worst_s} | {p_ci_s} | "
                f"{_fmt_matrix_value(op.get('e2e_speedup'), 3, 'x')} | {op.get('e2e_positive_delta')} |"
            )
        md_lines.append("")

    if h11_r5_sessions:
        md_lines.extend(
            [
                "## H11 R=5 Sessions (0R vs 1R / Handoff+1)",
                "",
                "| Model | Case | K | Arm | Base Arm | Variant | Cmp Type | Rounds | Mean LPIPS | Worst LPIPS | Amort Spd | MAC Spd | R0(s) | Bank(MiB) |",
                "|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in h11_r5_sessions:
            md_lines.append(
                f"| {r.get('model')} | {r.get('case_id')} | {r.get('k_refs', '—')} | {r.get('arm')} | "
                f"{r.get('r5_base_arm') or '—'} | {r.get('r5_variant') or '—'} | {r.get('r5_comparison_type') or '—'} | "
                f"{r.get('rounds', '—')} | {_fmt_matrix_value(r.get('mean_lpips'), 4)} | {_fmt_matrix_value(r.get('worst_lpips'), 4)} | "
                f"{_fmt_matrix_value(r.get('amortized_speedup'), 3, 'x')} | {_fmt_matrix_value(r.get('mac_speedup'), 3, 'x')} | "
                f"{_fmt_matrix_value(r.get('r0_capture_s'), 2)} | {_fmt_matrix_value(r.get('bank_int8_mib'), 1)} |"
            )
        md_lines.append("")

    if h11_scale_1024:
        md_lines.extend(
            [
                "## H11 1024 K=3/4 Scaling (Base50 vs Expanded)",
                "",
                "| Model | Case | K | Arm | Status | LPIPS | PSNR | CLIP-T | CLIP-I | MAC Spd | E2E Spd | Bank(MiB) |",
                "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in h11_scale_1024:
            md_lines.append(
                f"| {r.get('model')} | {r.get('case_id')} | {r.get('k_refs', '—')} | {r.get('arm') or 'Scale1024-Base50'} | "
                f"`{r.get('status', 'ok')}` | {_fmt_matrix_value(r.get('lpips'), 4)} | {_fmt_matrix_value(r.get('psnr'), 2)} | "
                f"{_fmt_matrix_value(r.get('clip_t_cand'), 4)} | {_fmt_matrix_value(r.get('mean_ref_clip_i_cand'), 4)} | "
                f"{_fmt_matrix_value(r.get('mac_speedup'), 3, 'x')} | {_fmt_matrix_value(r.get('e2e_speedup'), 3, 'x')} | "
                f"{_fmt_matrix_value(r.get('bank_int8_mib'), 1)} |"
            )
        md_lines.append("")

    if h11_swap_spot:
        md_lines.extend(
            [
                "## H11 Dynamic Swap Spot Checks",
                "",
                "| Model | Swap ID | Dir | Arm | LPIPS | PSNR | Ghost dCLIP | NewRef dCLIP | E2E Spd |",
                "|---|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in h11_swap_spot:
            md_lines.append(
                f"| {r.get('model')} | {r.get('swap_id') or r.get('case_id')} | {r.get('direction') or 'tail_swap'} | "
                f"{r.get('arm')} | {_fmt_matrix_value(r.get('lpips'), 4)} | {_fmt_matrix_value(r.get('psnr'), 2)} | "
                f"{_fmt_matrix_value(r.get('ghost_dclip'), 4)} | {_fmt_matrix_value(r.get('new_ref_dclip'), 4)} | "
                f"{_fmt_matrix_value(r.get('e2e_speedup'), 3, 'x')} |"
            )
        md_lines.append("")

    if h11_paired_timing_3x or h11_contact_sheets:
        md_lines.extend(["## H11 3x Interleaved Paired Timing & Visual Contact Sheets", ""])
        if h11_paired_timing_3x:
            md_lines.extend(
                [
                    "| Model | Case | Repeat | Order | Arm | Total(s) | Denoise(s) | Native(s) | E2E Spd |",
                    "|---|---|---:|---:|---|---:|---:|---:|---:|",
                ]
            )
            for r in h11_paired_timing_3x:
                md_lines.append(
                    f"| {r.get('model')} | {r.get('case_id')} | {r.get('repeat_idx')} | {r.get('order_pos')} | "
                    f"{r.get('arm')} | {_fmt_matrix_value(r.get('total_request_s'), 4)} | {_fmt_matrix_value(r.get('denoise_s'), 4)} | "
                    f"{_fmt_matrix_value(r.get('nat_total_s'), 4)} | {_fmt_matrix_value(r.get('e2e_speedup'), 3, 'x')} |"
                )
            md_lines.append("")
        if h11_contact_sheets:
            md_lines.extend(["| Shard | Bucket | Path |", "|---|---|---|"])
            for sid_cs, buckets_cs in sorted(h11_contact_sheets.items()):
                for b_name, b_path in sorted(buckets_cs.items()):
                    md_lines.append(f"| {sid_cs} | {b_name} | `{b_path or '—'}` |")
            md_lines.append("")

    json_p = run_dir / "expanded_scan_summary.json"
    md_p = run_dir / "expanded_scan_report.md"
    json_p.write_text(json.dumps(expanded_summary, indent=2) + "\n", encoding="utf-8")
    md_p.write_text("\n".join(md_lines).rstrip() + "\n", encoding="utf-8")
    return expanded_summary, md_p, json_p


def summarize_v2_run_directory(
    run_dir: Path,
    extra_run_dirs: Sequence[Path | str] = (),
) -> dict[str, Path]:
    run_dir = Path(run_dir).expanduser().resolve()
    plan = _read_json(run_dir / "RUN_PLAN_V2.json") or {}
    shards, resolved_extras, merged_shard_provenance = _discover_and_load_shards(run_dir, extra_run_dirs)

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
    main_matrix, final_by_model, scale_rows, val_by_model = _write_main_matrix(run_dir, shards)
    supp_tables = _write_supplementary_tables(run_dir, shards, final_by_model, scale_rows)
    expanded_res = _build_and_write_h11_expanded_scan(
        run_dir, shards, final_by_model, val_by_model, provenance=merged_shard_provenance
    )
    h12_res: dict[str, Any] | None = None
    if any(_is_h12_shard(s) for s in shards):
        from h20_suite.h12_multiref_baselines import summarize_h12_run_directory

        h12_res = summarize_h12_run_directory(run_dir)

    show_sids = (
        list(ALL_V2_SHARDS)
        + (list(ALL_V2_1_SHARDS) if any(s in shards for s in ALL_V2_1_SHARDS) else [])
        + (list(V2_2_PROBE_SHARDS) if any(s in shards for s in V2_2_PROBE_SHARDS) else [])
        + (list(ALL_V2_3_SHARDS) if any(s in shards for s in ALL_V2_3_SHARDS) else [])
        + (list(V2_4_SUPP_SHARDS) if any(s in shards for s in V2_4_SUPP_SHARDS) else [])
        + (list(V2_5_P0_GATE_SHARDS) if any(s in shards for s in V2_5_P0_GATE_SHARDS) else [])
        + (list(ALL_V2_6_SHARDS) if any(s in shards for s in ALL_V2_6_SHARDS) else [])
        + (list(V2_7_AGING_MAIN_SHARDS) if any(s in shards for s in V2_7_AGING_MAIN_SHARDS) else [])
        + sorted(s for s in shards if _is_h11_shard(s))
        + sorted(s for s in shards if _is_h12_shard(s))
    )

    md: list[str] = [
        "# H20 Phase-2 (v2) Multi-Reference Multi-Round Summary",
        "",
        "## Unified SparseEdit-Style Main Matrix",
        "",
        f"The dense five-table matrix is available in [`MAIN_TABLE_MATRIX.md`](MAIN_TABLE_MATRIX.md), [`MAIN_TABLE_MATRIX.tex`](MAIN_TABLE_MATRIX.tex), and [`MAIN_TABLE_MATRIX.json`](MAIN_TABLE_MATRIX.json). Final36 aligned points are `{main_matrix['tables'][0].get('aligned_points', 0)}`.",
        "",
        "Comprehensive supplementary tables (Tables S1–S9 and visual grid index) are available in [`SUPPLEMENTARY_TABLES.md`](SUPPLEMENTARY_TABLES.md), [`SUPPLEMENTARY_TABLES.tex`](SUPPLEMENTARY_TABLES.tex), and [`SUPPLEMENTARY_TABLES.json`](SUPPLEMENTARY_TABLES.json).",
        "",
        f"- **Run Dir**: `{run_dir}`",
        f"- **Extra Run Dirs (Read-Only)**: `{[str(d) for d in resolved_extras]}`",
        f"- **Host**: `{plan.get('host', 'unknown')}` | **Mode**: `{plan.get('mode', 'unknown')}`",
        "",
    ]
    if merged_shard_provenance:
        md.extend(["## Merged Shard Provenance", "", "| Shard | Source `result.json` |", "|---|---|"])
        for sid_p, src_p in merged_shard_provenance.items():
            md.append(f"| {sid_p} | `{src_p}` |")
        md.append("")
    md.extend(
        [
            "## Shard Execution Overview",
            "",
            "| Shard | Status | GPU | Wall(s) |",
            "|---|---|---|---:|",
        ]
    )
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

        for sid, sup_sid in (("H5Q_scale", "H6Q_scale_all"), ("H5F_scale", "H6F_scale_all")):
            h5s = shards.get(sid)
            if h5s is None:
                continue
            if h5s.get("status") != "ok":
                md.append(f"- **{sid}**: `{h5s.get('status')}` ({h5s.get('reason', '')})")
                continue
            sup_obj = shards.get(sup_sid)
            if sup_obj and sup_obj.get("status") == "ok":
                md.append(f"- **{sid}**: Superseded by `{sup_sid}` (unified `refinement_append` prompt contract).")
                md.append("")
                continue
            h5_pc = str(h5s.get("prompt_contract") or "bare_delta_legacy")
            md.extend(
                [
                    f"### {sid}: K=1..4 x 512/1024 Scaling (prompt_contract={h5_pc})",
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

    # H6: OmniGen2 & Matrix Closure Extension
    h6_shards = [
        "H6O_cal", "H6Q_cal_ortho", "H6O_val", "H6O_f36_a", "H6O_f36_b", "H6O_pub", "H6O_scale",
        "H6Q_f36_ortho_a", "H6Q_f36_ortho_b", "H6Q_scale_all",
        "H6F_ortho", "H6F_scale_all",
    ]
    if any(shards.get(s) and shards[s].get("status") == "ok" for s in h6_shards):
        md.extend(["## H6: OmniGen2 & Full Matrix Closure", ""])
        h6o_cal = shards.get("H6O_cal")
        if h6o_cal and h6o_cal.get("status") == "ok":
            cal = h6o_cal.get("calibration") or {}
            md.append(
                f"- **OmniGen2 Cal12 (`{cal.get('v2_cal_source')}`)**: "
                f"`Cache-DiT`: `safe={(cal.get('cache_dit') or {}).get('safe_thresh')}, fast={(cal.get('cache_dit') or {}).get('fast_thresh')}` | "
                f"`ToCa`: `safe={(cal.get('toca') or {}).get('safe_fresh_ratio')}` | "
                f"`TeaCache`: `safe={(cal.get('teacache') or {}).get('safe_thresh')}, cons={(cal.get('teacache') or {}).get('conservative_thresh')}`"
            )
            md.append("")

        h6o_val = shards.get("H6O_val")
        if h6o_val and h6o_val.get("status") == "ok":
            v12_o = h6o_val.get("val12") or {}
            if v12_o.get("arm_summary"):
                md.extend(_render_h4_section("OmniGen2 (Val12)", v12_o))

        h6o_a = shards.get("H6O_f36_a")
        h6o_b = shards.get("H6O_f36_b")
        if (h6o_a and h6o_a.get("status") == "ok") or (h6o_b and h6o_b.get("status") == "ok"):
            o_rows = _aligned_final_rows(_rows_from_obj(h6o_a, "rows") + _rows_from_obj(h6o_b, "rows"))
            if o_rows:
                md.extend(_render_h4_section("OmniGen2 (Final36 Merged H6O_f36_a+H6O_f36_b)", aggregate_dense_eval_rows(o_rows, model_label="omnigen2", split_label="Final36")))

        h6q_a = shards.get("H6Q_f36_ortho_a")
        h6q_b = shards.get("H6Q_f36_ortho_b")
        if (h6q_a and h6q_a.get("status") == "ok") or (h6q_b and h6q_b.get("status") == "ok"):
            q_o_rows = _aligned_final_rows(_rows_from_obj(h6q_a, "rows") + _rows_from_obj(h6q_b, "rows"))
            if q_o_rows:
                md.extend(_render_h4_section("Qwen-2509 (Final36 Ortho H6Q_f36_ortho_a+b)", aggregate_dense_eval_rows(q_o_rows, model_label="qwen-2509", split_label="Final36-Ortho")))

        h6f_o = shards.get("H6F_ortho")
        if h6f_o and h6f_o.get("status") == "ok":
            if (h6f_o.get("val12") or {}).get("arm_summary"):
                md.extend(_render_h4_section("FLUX.2-klein-4B (Val12 Ortho)", h6f_o["val12"]))
            if (h6f_o.get("final36") or {}).get("arm_summary"):
                md.extend(_render_h4_section("FLUX.2-klein-4B (Final36 Ortho)", h6f_o["final36"]))

        h6_r5 = (
            _rows_from_obj(h6o_val, "r5_sessions")
            + _rows_from_obj(h6q_a, "r5_sessions")
            + _rows_from_obj(h6f_o, "r5_sessions")
        )
        if h6_r5:
            md.extend(["### H6 R=5 Multi-Round Session Amortization", "", "| Model | Case | K | R | Arm | Cum(s) | Spd | Break-Even | Mean LPIPS | Worst LPIPS | FB% |", "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"])
            for r in h6_r5:
                md.append(
                    f"| {r['model']} | {r['case_id']} | {r['k_refs']} | {r['rounds']} | {r['arm']} | "
                    f"{r['cum_total_s']:.2f} | {r['amortized_speedup']:.3f}x | {r['break_even_round'] if r['break_even_round'] is not None else '-'} | "
                    f"{'-' if r.get('mean_lpips') is None else f'{r['mean_lpips']:.4f}'} | "
                    f"{'-' if r.get('worst_lpips') is None else f'{r['worst_lpips']:.4f}'} | "
                    f"{100.0 * float(r.get('fallback_rate', 0.0)):.1f}% |"
                )
            md.append("")

        h6o_pub = shards.get("H6O_pub")
        if h6o_pub and h6o_pub.get("status") == "ok" and h6o_pub.get("summary"):
            md.extend(["### H6O_pub: OmniGen2 Public Multi-Turn Datasets", "", "| Dataset | Protocol | Arm | Sessions | MSE-PSNR | Fin-PSNR | Exact% | LPIPS | Amort Spd | FB% | C1-Hit% |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
            for r in h6o_pub.get("summary", []):
                ps_s, fp_s, ex_s = _fmt_psnr_cols(r)
                lp_s = "-" if r.get("mean_lpips") is None else f"{r['mean_lpips']:.4f}"
                md.append(
                    f"| {r['dataset']} | {r['protocol']} | {r['arm']} | {r['n_sessions']} | {ps_s} | {fp_s} | {ex_s} | {lp_s} | "
                    f"{r['mean_amortized_speedup']:.3f}x | {100.0 * float(r.get('fallback_rate', 0.0)):.1f}% | {100.0 * float(r.get('c1_hit_rate', 0.0)):.1f}% |"
                )
            md.append("")

        for s_id in ("H6Q_scale_all", "H6F_scale_all", "H6O_scale"):
            s_obj = shards.get(s_id)
            if s_obj and s_obj.get("status") == "ok":
                md.append(f"- `{s_id}`: `{len(s_obj.get('rows', []))}` scaling rows recorded (see Table 5 in `MAIN_TABLE_MATRIX.md`).")
        md.append("")

    if any(shards.get(s) and shards[s].get("status") == "ok" for s in V2_4_SUPP_SHARDS):
        md.extend(["## H7: Comprehensive Supplementary Audits & Val12 Ablations", ""])
        for s_id in V2_4_SUPP_SHARDS:
            s_obj = shards.get(s_id)
            if not (s_obj and s_obj.get("status") == "ok"):
                continue
            if s_id == "H7O_audit":
                md.append(f"- `{s_id}`: Audit1={len(s_obj.get('audit1_fair_timing', []))}, Audit2={len(s_obj.get('audit2_int8_transfer', []))}, Audit3={len(s_obj.get('audit3_online_parity', []))}")
            elif s_id == "H7O_lifecycle":
                md.append(f"- `{s_id}`: S12={len(s_obj.get('s12_sessions', []))}, S3={len(s_obj.get('s3_swap', []))}, S4={len(s_obj.get('s4_dynamic', []))}, R10={len(s_obj.get('r10_pool', []))}")
            else:
                md.append(
                    f"- `{s_id}`: Ladder={len(s_obj.get('component_ladder', []))}, Sens={len(s_obj.get('sensitivity', []))}, "
                    f"Pareto={len(s_obj.get('pareto', []))}, MultiSeed={len(s_obj.get('multiseed', []))}, Grids={len(s_obj.get('visual_grids', []))}"
                )
        md.append("")

    p0_report_path: Path | None = None
    if any(shards.get(s) and shards[s].get("status") == "ok" for s in (*V2_5_P0_GATE_SHARDS, "H9QL_mech_oracle")):
        p0_lines = ["# P0_GATE_REPORT", ""]
        md.extend(["## H8: P0 Gate Verification & Mechanism Oracles", ""])

        h8o_vg = shards.get("H8O_p0_val_guard")
        if h8o_vg and h8o_vg.get("status") == "ok":
            cal_o = h8o_vg.get("calibration") or {}
            oc = cal_o.get("online_cross") or {}
            wlt = h8o_vg.get("val12_win_loss_tie_vs_wb") or {}
            lg = h8o_vg.get("lifecycle_guard") or {}
            ch = h8o_vg.get("chained_isolation") or {}
            sec = [
                "### P0-1 & P0-2 (`H8O_p0_val_guard`)",
                "",
                f"- **Tail-Safe Cal12**: `tau_reuse={oc.get('tau_reuse')}`, `tau_fallback={oc.get('tau_fallback')}`, `hetero={oc.get('always_keep_top1_fresh_if_hetero')}`",
                f"- **Val12 W/L/T vs Cross-WholeBundle**: AlgoOnly=`{wlt.get('algo_only')}`, FullSystem=`{wlt.get('full_system')}`",
                f"- **Structural Guard**: guarded `stale_ref_reads={lg.get('guarded_stale_ref_reads')}` across `{len(lg.get('rows') or [])}` lifecycle rows",
                f"- **Chained 4-Way Isolation Verdict**: `{ch.get('verdict')}` (`c1c2_effect={ch.get('c1c2_effect_lpips')}`, `int8_effect={ch.get('int8_effect_lpips')}`, `max_pos_embeds_diff={ch.get('max_pos_embeds_abs_diff')}`)",
                "",
            ]
            p0_lines.extend(sec)
            md.extend(sec)

        for sid_m, lbl_m in (
            ("H8O_p0_mech_oracle", "OmniGen2"),
            ("H8Q_p0_mech_oracle", "Qwen-2509"),
            ("H9QL_mech_oracle", "Qwen-Image-Edit-2509-Lightning-8Step"),
        ):
            hm = shards.get(sid_m)
            if hm and hm.get("status") == "ok":
                os_d = hm.get("oracle_summary") or {}
                ds_d = hm.get("drift_summary") or {}
                sec = [
                    f"### P0-3 {lbl_m} (`{sid_m}`)",
                    "",
                    f"- **Drift Decomposition**: `mean_delta_c_k={ds_d.get('mean_delta_c_k')}`, `mean_delta_t_anchor_k={ds_d.get('mean_delta_t_anchor_k')}`, `mean_delta_t_adj1_k={ds_d.get('mean_delta_t_adj1_k')}`",
                    f"- **3-Way Oracle Gate Verdict**: `{os_d.get('gate_verdict')}`",
                ]
                by_bud = os_d.get("by_budget") or {}
                if isinstance(by_bud, dict) and by_bud:
                    def _fmt_p0_ci(ci: Any) -> str:
                        if not isinstance(ci, dict) or ci.get("ci_low") is None or ci.get("ci_high") is None:
                            return ""
                        return f" [{float(ci['ci_low']):+.4f}, {float(ci['ci_high']):+.4f}]"

                    for b_key in sorted(by_bud.keys()):
                        bo = by_bud.get(b_key) or {}
                        parts = [
                            f"dMAC={bo.get('delta_mac_3way_vs_cf')}{_fmt_p0_ci(bo.get('delta_mac_3way_vs_cf_ci'))}",
                            f"dLPIPS={bo.get('delta_lpips_3way_vs_cf')}{_fmt_p0_ci(bo.get('delta_lpips_3way_vs_cf_ci'))}",
                        ]
                        if bo.get("same_mac_delta_lpips_3way_vs_cf") is not None:
                            parts.append(
                                f"sameMAC_dLPIPS={bo.get('same_mac_delta_lpips_3way_vs_cf')}"
                                f"{_fmt_p0_ci(bo.get('same_mac_delta_lpips_3way_vs_cf_ci'))}"
                            )
                        sec.append(f"  - Budget `LPIPS<={b_key}` (3-way vs CF): " + " | ".join(parts))
                kv_d = hm.get("kv_sketch_diagnostic") or {}
                if kv_d.get("top1_accuracy"):
                    sec.append(f"- **Probe Top-1 Acc (K/V/KVmean/KVmax)**: `{kv_d.get('top1_accuracy')}` (`n={kv_d.get('n_cases')}`)")
                sec.append("")
                p0_lines.extend(sec)
                md.extend(sec)

        h8q_ss = shards.get("H8Q_p0_sparse_stride")
        if h8q_ss and h8q_ss.get("status") == "ok":
            sec = [
                "### P0-4 Qwen Temporal Sparse Anchor Storage (`H8Q_p0_sparse_stride`)",
                "",
                f"- **Decision Exact Match (stride=2 live vs stride=1)**: `{h8q_ss.get('decision_exact_match_rate')}`",
                "",
                "| Stride | N | Stored Steps | Host RAM(MiB) | RAM Red% | H2D(MiB) | MAC Spd | E2E Spd | LPIPS | dLPIPS |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for sr in h8q_ss.get("stride_summary") or []:
                sec.append(
                    f"| {sr['anchor_step_stride']} | {sr['n']} | {sr['mean_stored_steps']} | {sr['mean_bank_host_ram_mib']:.2f} | "
                    f"{sr['mean_bank_ram_reduction_pct']:.1f}% | {sr['mean_h2d_mib']:.2f} | {sr['mean_mac_speedup']:.3f}x | "
                    f"{sr['mean_e2e_speedup']:.3f}x | {sr['mean_lpips']} | {sr['mean_delta_lpips_vs_stride1']} |"
                )
            sec.append("")
            p0_lines.extend(sec)
            md.extend(sec)

        p0_sc = main_matrix.get("scale_prompt_contracts") or {}
        sec_p5 = [
            "### P0-5 Scaling Prompt Contract Provenance",
            "",
            f"- **Table 5 Prompt Contracts**: `{p0_sc}`",
            "",
        ]
        p0_lines.extend(sec_p5)
        md.extend(sec_p5)

        aging_models = [
            (sid_m, lbl_m, shards.get(sid_m))
            for sid_m, lbl_m in (
                ("H8O_p0_mech_oracle", "OmniGen2"),
                ("H8Q_p0_mech_oracle", "Qwen-2509"),
                ("H9QL_mech_oracle", "Qwen-Image-Edit-2509-Lightning-8Step"),
            )
            if shards.get(sid_m)
            and shards[sid_m].get("status") == "ok"
            and isinstance(shards[sid_m].get("aging_summary"), dict)
            and any(
                shards[sid_m]["aging_summary"].get(k)
                for k in ("by_age", "post_refresh_by_age", "handoff_by_arm")
            )
        ]

        if aging_models:
            def _fmt_opt(val: Any, fmt: str = ".5f", suffix: str = "") -> str:
                if val is None:
                    return "—"
                return f"{float(val):{fmt}}{suffix}"

            sec_p6 = [
                "## P0-6. Cache-Aging Curve (dT(age) vs dC(step)) & Post-Refresh Reset",
                "",
            ]
            by_age_rows_md: list[str] = []
            post_ref_rows_md: list[str] = []
            for sid_m, lbl_m, hm in aging_models:
                asum = hm["aging_summary"]
                cs = asum.get("crossover_stats") or {}
                sec_p6.append(
                    f"- **{lbl_m} (`{sid_m}`)**: `n_ref_cases={cs.get('n_ref_cases')}`, "
                    f"`pct_within_wins_at_age1={cs.get('pct_within_wins_at_age1')}%`, "
                    f"`pct_cross_already_wins_at_age1={cs.get('pct_cross_already_wins_at_age1')}%`, "
                    f"`pct_eventually_crosses_to_cross={cs.get('pct_eventually_crosses_to_cross')}%`, "
                    f"`pct_never_crosses={cs.get('pct_never_crosses')}%`, "
                    f"`median_crossover_age_pos_only={cs.get('median_crossover_age')}`"
                )
                by_br = asum.get("by_branch_age") or {}
                if isinstance(by_br, dict) and len(by_br) > 1:
                    br_parts: list[str] = []
                    for br_k in sorted(by_br.keys()):
                        br_rows = by_br.get(br_k) or []
                        if not br_rows:
                            continue
                        peak_pct = max(float(r.get("pct_cross_beats_within_k") or 0.0) for r in br_rows)
                        age1 = next((r for r in br_rows if int(r.get("age", -1)) == 1), None)
                        if age1 is not None:
                            br_parts.append(
                                f"{br_k}: age1 dT/dC={_fmt_opt(age1.get('mean_delta_t_k'), '.5f')}/{_fmt_opt(age1.get('mean_delta_c_k'), '.5f')}, peak_cross_win={peak_pct:.1f}%"
                            )
                        else:
                            br_parts.append(f"{br_k}: peak_cross_win={peak_pct:.1f}%")
                    if br_parts:
                        sec_p6.append(f"  - Per-branch verification ({lbl_m}): " + " | ".join(br_parts))
                for br in asum.get("by_age") or []:
                    by_age_rows_md.append(
                        f"| {lbl_m} | {br.get('age')} | {br.get('n')} | "
                        f"{_fmt_opt(br.get('mean_delta_t_k'), '.5f')} | "
                        f"{_fmt_opt(br.get('mean_delta_c_k'), '.5f')} | "
                        f"{_fmt_opt(br.get('pct_cross_beats_within_k'), '.1f', '%')} | "
                        f"{_fmt_opt(br.get('mean_ratio_dt_over_dc'), '.3f')} |"
                    )
                for pr in asum.get("post_refresh_by_age") or []:
                    post_ref_rows_md.append(
                        f"| {lbl_m} | {pr.get('post_refresh_age')} | {pr.get('n')} | "
                        f"{_fmt_opt(pr.get('mean_delta_t_post_refresh_k'), '.5f')} | "
                        f"{_fmt_opt(pr.get('mean_delta_c_k'), '.5f')} | "
                        f"{_fmt_opt(pr.get('pct_within_wins_after_refresh'), '.1f', '%')} |"
                    )
            sec_p6.append("")
            if by_age_rows_md:
                sec_p6.extend(
                    [
                        "| Model | Age | N | dT(age) K | dC(step) K | Cross Beats Within% | dT/dC |",
                        "|---|---:|---:|---:|---:|---:|---:|",
                        *by_age_rows_md,
                        "",
                    ]
                )
            if post_ref_rows_md:
                sec_p6.extend(
                    [
                        "| Model | Post-Refresh Age | N | dT_post K | dC(step) K | Within Wins After Refresh% |",
                        "|---|---:|---:|---:|---:|---:|",
                        *post_ref_rows_md,
                        "",
                    ]
                )
            p0_lines.extend(sec_p6)
            md.extend(sec_p6)

            handoff_rows_md: list[str] = []
            cal12_sel_lines: list[str] = []
            for _, lbl_m, hm in aging_models:
                cal_sel = hm.get("cal12_handoff_selection") or {}
                if isinstance(cal_sel, dict) and cal_sel.get("selected_h_cal") is not None:
                    cal12_sel_lines.append(
                        f"- **{lbl_m} Cal12 Handoff Selection**: `h_cal={cal_sel.get('selected_h_cal')}` "
                        f"(`n_cal={cal_sel.get('n_cal_cases')}`, `candidates={cal_sel.get('candidates')}`)"
                    )
                asum = hm["aging_summary"]
                for hr in asum.get("handoff_by_arm") or []:
                    handoff_rows_md.append(
                        f"| {lbl_m} | {hr.get('arm')} | {hr.get('n')} | "
                        f"{_fmt_opt(hr.get('mean_lpips'), '.4f')} | "
                        f"{hr.get('pass_str_05', '—')} | "
                        f"{_fmt_opt(hr.get('mean_mac_speedup'), '.3f', 'x')} | "
                        f"{_fmt_opt(hr.get('mean_e2e_speedup'), '.3f', 'x')} | "
                        f"{_fmt_opt(hr.get('mean_cross_calls_needed'), '.1f')} | "
                        f"{_fmt_opt(hr.get('mean_cross_ram_saving_pct'), '.1f', '%')} | "
                        f"{_fmt_opt(hr.get('mean_h2d_mib'), '.2f')} | "
                        f"{_fmt_opt(hr.get('mean_h2d_wait_ms'), '.2f')} |"
                    )
            if handoff_rows_md:
                sec_p7 = [
                    "## P0-7. Within→Cross Age-Handoff Verification (Matched-MAC + Post-Hoc Oracle & +1-Refresh Control)",
                    "",
                    "> Note: `Handoff-h*` are fixed matched-MAC handoff policies; `Handoff-Cal12` applies the frozen stratified Cal4 (`K=2,3` from `multiref_cal12`) handoff age on Val12; `Handoff-KVPred-Oracle` uses future probe KV trajectories (post-hoc diagnostic); `Within-MidRefresh-MatchedMAC` matches fresh-step count via an earlier start + mid refresh while `Within-MidRefresh` adds +1 extra refresh step; `Online-PerRef-h0` vs `Online-PerRef-Aging-Cal12` compare live online gating with and without `handoff_age`.",
                    "",
                    *cal12_sel_lines,
                    *(["", ] if cal12_sel_lines else []),
                    "| Model | Arm | N | Mean LPIPS | <=0.05 | MAC Spd | E2E Spd | Cross Calls | Cross-RAM Saved% | Mean H2D(MiB) | H2D Wait(ms) |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                    *handoff_rows_md,
                    "",
                ]
                p0_lines.extend(sec_p7)
                md.extend(sec_p7)

        p0_report_path = run_dir / "P0_GATE_REPORT.md"
        p0_report_path.write_text("\n".join(p0_lines).rstrip() + "\n", encoding="utf-8")

    if any(shards.get(s) and shards[s].get("status") == "ok" for s in ALL_V2_6_SHARDS):
        md.extend(["## H9: Qwen-Image-Edit-2509-Lightning-8Step Full Matrix", ""])

        h9_cal = shards.get("H9QL_cal")
        if h9_cal and h9_cal.get("status") == "ok":
            cal = h9_cal.get("calibration") or {}
            oc = cal.get("online_cross") or {}
            cd = cal.get("cache_dit") or {}
            tc = cal.get("teacache") or {}
            toca = cal.get("toca") or {}
            md.append(
                f"- **H9QL_cal (`steps={cal.get('steps', h9_cal.get('steps', 8))}`)**: "
                f"`tau_reuse={oc.get('tau_reuse')}`, `tau_fallback={oc.get('tau_fallback')}`, "
                f"`hetero={oc.get('always_keep_top1_fresh_if_hetero')}` | "
                f"`Cache-DiT`: `safe={cd.get('safe_thresh')}, fast={cd.get('fast_thresh')}` | "
                f"`ToCa`: `safe={toca.get('safe_fresh_ratio')}` | "
                f"`TeaCache`: `safe={tc.get('safe_thresh')}, cons={tc.get('conservative_thresh')}`"
            )
            md.append("")

        h9_val = shards.get("H9QL_val")
        if h9_val and h9_val.get("status") == "ok":
            v12_ql = h9_val.get("val12") or {}
            if not v12_ql.get("arm_summary"):
                val_raw = _rows_from_obj(h9_val, "val12.rows", "rows")
                if val_raw:
                    norm_val = [
                        {
                            "case_id": r.get("case_id", f"case_{idx}"),
                            "mac_speedup": 1.0,
                            "e2e_speedup": 1.0,
                            **r,
                            "eval_id": r.get("eval_id") or f"{r.get('case_id', idx)}_r{r.get('round_idx', 1)}",
                        }
                        for idx, r in enumerate(val_raw)
                    ]
                    v12_ql = aggregate_dense_eval_rows(norm_val, model_label="qwen-lightning8", split_label="Val12")
            if v12_ql.get("arm_summary"):
                md.extend(_render_h4_section("Qwen-Image-Edit-2509-Lightning-8Step (Val12)", v12_ql))

            h9_r5 = _rows_from_obj(h9_val, "r5_sessions")
            if h9_r5:
                md.extend(
                    [
                        "### H9 R=5 Multi-Round Session Amortization",
                        "",
                        "| Model | Case | K | R | Arm | Cum(s) | Spd | Break-Even | Mean LPIPS | Worst LPIPS | FB% |",
                        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
                    ]
                )
                for r in h9_r5:
                    m_lp = "-" if r.get("mean_lpips") is None else f"{float(r['mean_lpips']):.4f}"
                    w_lp = "-" if r.get("worst_lpips") is None else f"{float(r['worst_lpips']):.4f}"
                    md.append(
                        f"| {r.get('model', 'qwen-lightning8')} | {r.get('case_id')} | {r.get('k_refs')} | {r.get('rounds')} | {r.get('arm')} | "
                        f"{float(r.get('cum_total_s', 0.0)):.2f} | {float(r.get('amortized_speedup', 1.0)):.3f}x | "
                        f"{r.get('break_even_round') if r.get('break_even_round') is not None else '-'} | "
                        f"{m_lp} | {w_lp} | {100.0 * float(r.get('fallback_rate', 0.0)):.1f}% |"
                    )
                md.append("")

        h9_a = shards.get("H9QL_f36_a")
        h9_b = shards.get("H9QL_f36_b")
        if (h9_a and h9_a.get("status") == "ok") or (h9_b and h9_b.get("status") == "ok"):
            ql_rows = _aligned_final_rows(_rows_from_obj(h9_a, "rows") + _rows_from_obj(h9_b, "rows"))
            if ql_rows:
                norm_ql = [
                    {
                        "case_id": r.get("case_id", f"case_{idx}"),
                        "mac_speedup": 1.0,
                        "e2e_speedup": 1.0,
                        **r,
                        "eval_id": r.get("eval_id") or f"{r.get('case_id', idx)}_r{r.get('round_idx', 1)}",
                    }
                    for idx, r in enumerate(ql_rows)
                ]
                md.extend(
                    _render_h4_section(
                        "Qwen-Image-Edit-2509-Lightning-8Step (Final36 Merged H9QL_f36_a+H9QL_f36_b)",
                        aggregate_dense_eval_rows(norm_ql, model_label="qwen-lightning8", split_label="Final36"),
                    )
                )

        h9_pub = shards.get("H9QL_pub")
        if h9_pub and h9_pub.get("status") == "ok":
            pub_sum = h9_pub.get("summary") or (_aggregate_public_rows(h9_pub["rows"]) if h9_pub.get("rows") else [])
            if pub_sum:
                md.extend(
                    [
                        "### H9QL_pub: Public Multi-Turn Datasets",
                        "",
                        "| Dataset | Protocol | Arm | Sessions | MSE-PSNR | Fin-PSNR | Exact% | LPIPS | Amort Spd | FB% | C1-Hit% |",
                        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                    ]
                )
                for r in pub_sum:
                    ps_s, fp_s, ex_s = _fmt_psnr_cols(r)
                    lp_s = "-" if r.get("mean_lpips") is None else f"{float(r['mean_lpips']):.4f}"
                    md.append(
                        f"| {r['dataset']} | {r['protocol']} | {r['arm']} | {r['n_sessions']} | {ps_s} | {fp_s} | {ex_s} | {lp_s} | "
                        f"{float(r['mean_amortized_speedup']):.3f}x | {100.0 * float(r.get('fallback_rate', 0.0)):.1f}% | "
                        f"{100.0 * float(r.get('c1_hit_rate', 0.0)):.1f}% |"
                    )
                md.append("")

        h9_scale = shards.get("H9QL_scale")
        if h9_scale and h9_scale.get("status") == "ok":
            md.append(f"- `H9QL_scale`: `{len(h9_scale.get('rows', []))}` scaling rows recorded (see Table 5 in `MAIN_TABLE_MATRIX.md`).")
            md.append("")

        h9_mo = shards.get("H9QL_mech_oracle")
        if h9_mo and h9_mo.get("status") == "ok":
            os_d = h9_mo.get("oracle_summary") or {}
            ds_d = h9_mo.get("drift_summary") or {}
            kv_d = h9_mo.get("kv_sketch_diagnostic") or {}
            md.append(
                f"- **H9QL_mech_oracle**: `gate_verdict={os_d.get('gate_verdict')}` | "
                f"`drift=(c={ds_d.get('mean_delta_c_k')}, t_anc={ds_d.get('mean_delta_t_anchor_k')}, t_adj1={ds_d.get('mean_delta_t_adj1_k')})` | "
                f"`top1_acc={kv_d.get('top1_accuracy')}`"
            )
            md.append("")

    if any(shards.get(s) and shards[s].get("status") == "ok" for s in V2_7_AGING_MAIN_SHARDS):
        md.extend(["## H10: Online-PerRef-Aging Main-Table Backfill", ""])
        for sid in V2_7_AGING_MAIN_SHARDS:
            obj = shards.get(sid)
            if not (obj and obj.get("status") == "ok"):
                continue
            md.append(
                f"- **{sid}** (`model={obj.get('model')}`): `h_cal={obj.get('handoff_age')}` "
                f"(`source={obj.get('handoff_age_source')}`) | "
                f"`Final36={len(obj.get('rows') or [])}`, "
                f"`Val12={len((obj.get('val12') or {}).get('rows') or [])}`, "
                f"`R5={len(obj.get('r5_sessions') or [])}`"
            )
        md.append("")

    if expanded_res is not None:
        exp_summary, exp_md_p, exp_json_p = expanded_res
        md.extend(
            [
                "## H11: Expanded-Scan Operating Points & Cal12 Retention",
                "",
                f"The H11 expanded-scan report is available in [`expanded_scan_report.md`](expanded_scan_report.md) and [`expanded_scan_summary.json`](expanded_scan_summary.json). Retained Cal12 arms: `{len(exp_summary.get('cal12_all_arms') or [])}`, Val12 operating points: `{len(exp_summary.get('val12_operating_points') or [])}`, Final36 operating points: `{len(exp_summary.get('final36_operating_points') or [])}`.",
                "",
            ]
        )

    if h12_res is not None:
        md.extend(
            [
                "## H12: External Multi-Ref Baselines & Native-Resolution Summary",
                "",
                f"The H12 baselines report is available in [`H12_BASELINES_SUMMARY.md`](H12_BASELINES_SUMMARY.md) and [`H12_BASELINES_SUMMARY.json`](H12_BASELINES_SUMMARY.json). Shards loaded: `{h12_res.get('shards_loaded', 0)}`.",
                "",
            ]
        )

    summary_json = {
        "run_dir": str(run_dir),
        "extra_run_dirs": [str(d) for d in resolved_extras],
        "merged_shard_provenance": merged_shard_provenance,
        "plan": plan,
        "shards": shards,
        "final36_qwen_merged": final36_qwen_merged,
        "final36_qwen_h4b_merged": final36_qwen_h4b_merged,
        "main_matrix": main_matrix,
        "supplementary_tables": supp_tables,
        "expanded_scan": (expanded_res[0] if expanded_res is not None else None),
        "h12_baselines": h12_res,
    }
    json_path = run_dir / "h20_v2_summary.json"
    md_path = run_dir / "h20_v2_summary.md"
    json_path.write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    md_path.write_text("\n".join(md).rstrip() + "\n", encoding="utf-8")
    out_paths = {
        "summary_json": json_path,
        "summary_md": md_path,
        "main_matrix_json": run_dir / "MAIN_TABLE_MATRIX.json",
        "main_matrix_md": run_dir / "MAIN_TABLE_MATRIX.md",
        "main_matrix_tex": run_dir / "MAIN_TABLE_MATRIX.tex",
        "supplementary_json": run_dir / "SUPPLEMENTARY_TABLES.json",
        "supplementary_md": run_dir / "SUPPLEMENTARY_TABLES.md",
        "supplementary_tex": run_dir / "SUPPLEMENTARY_TABLES.tex",
    }
    if p0_report_path is not None:
        out_paths["p0_gate_report_md"] = p0_report_path
    if expanded_res is not None:
        out_paths["expanded_scan_report_md"] = exp_md_p
        out_paths["expanded_scan_summary_json"] = exp_json_p
    if h12_res is not None:
        out_paths["h12_summary_md"] = Path(h12_res["summary_md"])
        out_paths["h12_summary_json"] = Path(h12_res["summary_json"])
    return out_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a Phase-2 (v2) H20 run directory")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--extra-run-dirs",
        action="append",
        default=[],
        help="Additional read-only run directories to logically merge (repeatable or comma-separated); primary run_dir takes precedence.",
    )
    args = parser.parse_args()
    out = summarize_v2_run_directory(args.run_dir, extra_run_dirs=args.extra_run_dirs)
    print(json.dumps({k: str(v) for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
