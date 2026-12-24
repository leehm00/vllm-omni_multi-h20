# SPDX-License-Identifier: Apache-2.0
"""H11 (v2.8): Expanded Condition & Noisy Scan Suite (Smoke, Cal12 Blocks A-D, Val12 Gate, Final36).

Shards handled by ``run_shard(cfg)``:
- ``H11_smoke``: 3 mandatory preflight smoke checks (early-start contract, mid-refresh capture, N1/N2/N3 active skips).
- ``H11Q_cal_scan``, ``H11O_cal_scan``, ``H11QL_cal_scan``, ``H11F_cal_scan``: Block A-D shared-resource Cal12 scans.
- ``H11Q_val_gate``, ``H11O_val_gate``, ``H11QL_val_gate``, ``H11F_val_gate``: Val12 24-pt gate & Pareto freeze.
- ``H11Q_f36_a/b``, ``H11O_f36_a/b``, ``H11QL_f36_a/b``, ``H11F_f36``: Final36 blind eval, R=5 0R vs 1R, 1024 K=3/4, visual grid.
"""

from __future__ import annotations

import contextlib
import csv
import gc
import hashlib
import inspect
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from PIL import Image, ImageDraw

from .common import (
    clean_cuda,
    load_multiref_bundle,
    load_waterfall_bundle,
    percentile,
    skipped_by_flag_result,
    skipped_shard_result,
    synthesize_r3_prompts,
    synthesize_r5_prompts,
    write_shard_outputs,
)
from .env_paths import (
    REPO_ROOT,
    GpuLease,
    discover_environment,
    find_clip_model,
    find_flux2_model,
    find_omnigen2_model,
    find_qwen_lightning_lora,
    find_qwen_model,
    utc_now,
)
from .flux2_runtime import (
    Flux2C1Cache,
    load_flux2_pipeline,
    mutate_flux2_plans_from_decision,
    run_flux2_request,
)
from .h5_ortho_scaling_probe import _load_frozen_cal, load_qwen_ortho_cal
from .h6_matrix_closure import (
    _build_r5_row,
    _default_cfg_from_cal,
    _load_omnigen2_cal,
    _record_eval_row,
    aggregate_dense_eval_rows,
)
from .h8_p0_gates import _extract_h2d_metrics, _select_stratified_cal_cases
from .h9_qwen_lightning8 import (
    MODEL_LABEL as QL_MODEL_LABEL,
    _lightning8_layout,
    _load_lightning8_cal,
    _parse_cal_params as _ql_parse_cal_params,
)
from .h10_aging_main import (
    _calibrate_handoff_flux2,
    _calibrate_handoff_omnigen2,
    _calibrate_handoff_qwen_like,
    post_handoff_cross_calls,
    post_handoff_cross_steps,
    resolve_frozen_handoff_age,
)
from .metrics import (
    OfflineClipImageMetric,
    OfflineLpipsMetric,
    cluster_bootstrap_ci,
    compute_image_metrics,
    summarize_psnr_mse,
)
from .naive_baselines import (
    DBCacheConfig,
    run_qwen_online_plus_cachedit,
    run_qwen_online_plus_teacache,
)
from .noisy_ffn_skip import (
    LateCFGExtrapolationConfig,
    WholeSiteNoisyFFNConfig,
    WholeSiteNoisyFFNController,
    build_obs_steps,
    build_whole_site_skip_plan,
    default_layer_groups,
)
from .omnigen2_runtime import (
    OMNIGEN2_CFG_BRANCHES,
    OMNIGEN2_NUM_STEPS,
    OMNIGEN2_PROBE_LAYERS,
    OMNIGEN2_PROBE_STEP,
    OmniGen2ZeroDriftFrontendCache,
    PerRefOmniGen2SCARuntime,
    build_aging_handoff_omnigen2_schedule,
    build_omnigen2_schedule,
    load_omnigen2_pipeline,
    mutate_omnigen2_schedule_from_decision,
    run_omnigen2_online_plus_cachedit,
)
from .online_selector import (
    GpuOnlineDriftObserver,
    GpuSketchBank,
    OnlineDecision,
    OnlineSelectorConfig,
    decide_per_ref_action,
    diagnose_fallback_reasons_from_rows,
)
from .qwen_runtime import (
    BRANCHES as QWEN_BRANCHES,
    QWEN_LIGHTNING8_BRANCHES,
    QWEN_LIGHTNING8_STEPS,
    TOTAL_STEPS as QWEN_TOTAL_STEPS,
    PerRefQwenSCARuntime,
    QwenZeroDriftFrontendCache,
    build_aging_handoff_qwen_schedule,
    build_qwen_schedule,
    load_qwen_lightning8_pipeline,
    load_qwen_pipeline,
    mutate_qwen_schedule_from_decision,
)
from .v2_helpers import (
    FLUX2_PROBE_LAYERS,
    FLUX2_PROBE_STEP,
    FLUX2_REUSE_STEPS,
    QWEN_PROBE_LAYERS,
    QWEN_PROBE_STEP,
    build_selective_flux2_plans,
    make_gpu_observer,
    remap_kv_bank_refs,
    remap_sketch_bank_refs,
    resize_case_images,
    selector_search_grid,
    warmup_flux2_pipeline,
    warmup_omnigen2_runtime,
    warmup_qwen_runtime,
)

VALID_H11_BLOCKS: tuple[str, ...] = ("A", "B", "C", "D")
VALID_H11_MODELS: tuple[str, ...] = ("qwen", "omnigen2", "qwen_lightning8", "flux2")
CANONICAL_MODEL_LABELS: dict[str, str] = {
    "qwen": "qwen-2509",
    "omnigen2": "omnigen2",
    "qwen_lightning8": QL_MODEL_LABEL,
    "flux2": "flux2-klein-4b",
}
_R5_CASE_IDS: tuple[str, ...] = ("dev_mo2", "dev_mc1", "dev_sco1")
_CODE_HASH_PATHS: tuple[str, ...] = (
    "h20_suite/h11_expanded_scan.py",
    "h20_suite/online_selector.py",
    "h20_suite/noisy_ffn_skip.py",
    "h20_suite/qwen_runtime.py",
    "h20_suite/omnigen2_runtime.py",
    "h20_suite/flux2_runtime.py",
    "h20_suite/naive_baselines.py",
)


# ---------------------------------------------------------------------------
# Pure-Python Testable Helpers
# ---------------------------------------------------------------------------


def parse_h11_blocks(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    """Parse comma/space-separated Block A-D selector into canonical ordered tuple."""
    if raw is None:
        return VALID_H11_BLOCKS
    tokens: list[str] = []
    if isinstance(raw, str):
        parts = [p.strip().upper() for p in raw.replace(" ", ",").split(",") if p.strip()]
        tokens.extend(parts)
    else:
        for item in raw:
            parts = [p.strip().upper() for p in str(item).replace(" ", ",").split(",") if p.strip()]
            tokens.extend(parts)
    if not tokens:
        return VALID_H11_BLOCKS
    invalid = [t for t in tokens if t not in VALID_H11_BLOCKS]
    if invalid:
        raise ValueError(f"Invalid H11 block(s) {invalid!r}; expected subset of {VALID_H11_BLOCKS}")
    seen = set(tokens)
    return tuple(b for b in VALID_H11_BLOCKS if b in seen)


def parse_h11_models(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    """Normalize model aliases into canonical H11 model identifiers."""
    if raw is None:
        return VALID_H11_MODELS
    tokens: list[str] = []
    if isinstance(raw, str):
        tokens = [p.strip().lower() for p in raw.replace(" ", ",").split(",") if p.strip()]
    else:
        for item in raw:
            tokens.extend(p.strip().lower() for p in str(item).replace(" ", ",").split(",") if p.strip())
    if not tokens or "all" in tokens:
        return VALID_H11_MODELS
    aliases = {
        "qwen": "qwen",
        "qwen2509": "qwen",
        "qwen-2509": "qwen",
        "omnigen2": "omnigen2",
        "omni": "omnigen2",
        "ql": "qwen_lightning8",
        "lightning8": "qwen_lightning8",
        "qwen_lightning8": "qwen_lightning8",
        "qwen-lightning8": "qwen_lightning8",
        "flux2": "flux2",
        "flux": "flux2",
    }
    out_set: set[str] = set()
    for tok in tokens:
        if tok not in aliases:
            raise ValueError(f"Invalid H11 model {tok!r}; expected subset of {VALID_H11_MODELS}")
        out_set.add(aliases[tok])
    return tuple(m for m in VALID_H11_MODELS if m in out_set)


def clamp_h_grid(values: Iterable[int], *, min_h: int = 0, max_h: int) -> tuple[int, ...]:
    """Clamp candidate handoff ages to ``[min_h, max_h]`` and return sorted unique tuple."""
    lo = int(min_h)
    hi = max(lo, int(max_h))
    return tuple(sorted({max(lo, min(hi, int(v))) for v in values}))


def select_block_b_anchors(
    block_a_rows: list[dict[str, Any]],
    *,
    base_s0: int,
    valid_early_s0s: Sequence[int],
) -> tuple[int, int, int]:
    """Select 3 Block B anchor start steps ``(aggressive_viable_s0, moderate_safe_s0, base_s0)``."""
    base = int(base_s0)
    early_cands = sorted({int(s) for s in valid_early_s0s if int(s) < base})
    if not early_cands:
        return (base, base, base)

    by_s0: dict[int, list[dict[str, Any]]] = {}
    for row in block_a_rows:
        s0_val = row.get("s0")
        if s0_val is None:
            continue
        s0_i = int(s0_val)
        if s0_i in early_cands:
            by_s0.setdefault(s0_i, []).append(row)

    stats_by_s0: dict[int, tuple[float, float]] = {}
    for s0_i in early_cands:
        rows_s = by_s0.get(s0_i, [])
        online_rows = [r for r in rows_s if str(r.get("arm", "")).startswith("Online")]
        use_rows = online_rows or rows_s
        lps = [float(r["lpips"]) for r in use_rows if r.get("lpips") is not None]
        spds = [float(r["e2e_speedup"]) for r in use_rows if r.get("e2e_speedup") is not None]
        mean_lp = float(statistics.mean(lps)) if lps else 1.0
        mean_spd = float(statistics.mean(spds)) if spds else 1.0
        stats_by_s0[s0_i] = (mean_lp, mean_spd)

    viable = [s for s in early_cands if stats_by_s0[s][0] <= 0.050]
    if viable:
        aggressive = min(viable)
    else:
        aggressive = min(early_cands, key=lambda s: (stats_by_s0[s][0], s))

    safe_pool = [s for s in early_cands if stats_by_s0[s][0] <= 0.040]
    distinct_safe = [s for s in safe_pool if s > aggressive]
    if distinct_safe:
        moderate = distinct_safe[0]
    elif safe_pool:
        moderate = safe_pool[-1]
    else:
        distinct_early = [s for s in early_cands if s > aggressive]
        moderate = min(distinct_early, key=lambda s: (stats_by_s0[s][0], s)) if distinct_early else aggressive

    return (int(aggressive), int(moderate), base)


def enforce_honest_operating_point_label(target: str, achieved_lpips: float | None) -> str:
    """Enforce honest Val12 operating-point naming based on achieved mean LPIPS."""
    tgt = str(target)
    if achieved_lpips is None or not math.isfinite(float(achieved_lpips)):
        return tgt
    lp = float(achieved_lpips)
    if "Safe" in tgt:
        prefix = tgt.replace("Safe", "")
        if lp <= 0.040:
            return f"{prefix}Safe"
        if lp <= 0.050:
            return f"{prefix}Fast"
        return f"{prefix}Aggressive-OverCap"
    if "Fast" in tgt:
        prefix = tgt.replace("Fast", "")
        if lp <= 0.050:
            return f"{prefix}Fast"
        return f"{prefix}Aggressive-OverCap"
    if lp > 0.050:
        return f"{tgt}-OverCap"
    return tgt


def compute_non_additive_lpips_interaction(
    lpips_joint: float,
    lpips_cond: float,
    lpips_noisy: float,
    lpips_base50: float,
) -> float:
    """Compute non-additive LPIPS interaction ``LPIPS(C+N) - (LPIPS(C) + LPIPS(N) - LPIPS(Base50))``."""
    return float(lpips_joint) - (float(lpips_cond) + float(lpips_noisy) - float(lpips_base50))


def compute_ratio_of_sums_e2e(rows: Sequence[dict[str, Any]]) -> float | None:
    """Compute formal ratio-of-sums E2E speedup ``sum(native_total_request_s) / sum(total_request_s)``."""
    num = 0.0
    den = 0.0
    cnt = 0
    for r in rows:
        nt = r.get("native_total_request_s")
        ct = r.get("total_request_s")
        if nt is None or ct is None:
            continue
        ntf = float(nt)
        ctf = float(ct)
        if ntf > 0.0 and ctf > 0.0:
            num += ntf
            den += ctf
            cnt += 1
    if cnt == 0 or den <= 0.0:
        return None
    return round(num / den, 4)


def compute_code_sha256s(paths: Sequence[str | Path], *, repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Return SHA-256 checksums for provenance-tracked code files."""
    out: dict[str, str] = {}
    for raw_p in paths:
        p = Path(raw_p)
        full = p if p.is_absolute() else (repo_root / p)
        if full.is_file():
            out[str(raw_p)] = hashlib.sha256(full.read_bytes()).hexdigest()
    return out


def evaluate_mechanism_execution_validity(
    arm_spec: dict[str, Any],
    cand_st: dict[str, Any],
    *,
    is_quality_sim: bool = False,
) -> tuple[bool, str]:
    """Verify every requested N1/N2/N3 acceleration mechanism actually executed skips."""
    aa = cand_st.get("action_audit") or {}
    n1_cfg = arm_spec.get("noisy_ffn")
    if isinstance(n1_cfg, dict) and bool(n1_cfg.get("enabled", False)):
        n1_audit = aa.get("noisy_ffn_audit") or cand_st.get("noisy_ffn_audit") or {}
        if int(aa.get("n_noisy_skipped_sites", 0) or 0) <= 0 or int(n1_audit.get("executed_total_skips", 0) or 0) <= 0:
            return False, "n1_zero_skips"
    n3_cfg = arm_spec.get("late_cfg")
    if isinstance(n3_cfg, dict) and bool(n3_cfg.get("enabled", False)):
        if int(aa.get("n_late_cfg_skipped_steps", 0) or 0) <= 0:
            return False, "n3_zero_skips"
    n2_kind = arm_spec.get("n2_kind")
    if n2_kind == "cachedit":
        if int((cand_st.get("cachedit_stats") or {}).get("skipped_calls", 0) or 0) <= 0:
            return False, "n2_cachedit_zero_skips"
    elif n2_kind == "teacache":
        if int((cand_st.get("teacache_stats") or {}).get("skipped_calls", 0) or 0) <= 0:
            return False, "n2_teacache_zero_skips"
    if arm_spec.get("flux2_noisy_skip_blocks") and not is_quality_sim:
        nsa = cand_st.get("noisy_skip_audit") or aa.get("noisy_skip_audit") or {}
        if not bool(nsa.get("compute_skip_executed", False)):
            return False, "n2_flux2_zero_compute_skips"
    return True, "ok"


def classify_val12_gate_status(
    target_label: str,
    mean_lpips: float | None,
    mechanism_valid_rate: float,
) -> tuple[str, str, bool]:
    """Classify Val12 candidate into strict pass/fail gate status and honest label."""
    if float(mechanism_valid_rate) <= 0.0:
        return "failed_mechanism_invalid", f"Invalid-ZeroSkip-{target_label}", False
    if mean_lpips is not None and float(mean_lpips) <= 0.040 and "Safe" in str(target_label):
        return "passed_safe", str(target_label), True
    if mean_lpips is not None and float(mean_lpips) <= 0.050:
        h_lbl = enforce_honest_operating_point_label(target_label, mean_lpips)
        return "passed_fast", h_lbl, True
    return "failed_overcap_diagnostic", f"Diagnostic-OverCap-{target_label}", False


def _aggregate_cal_arm_summaries(cal_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in cal_rows:
        if bool(r.get("is_probe_only", False)):
            continue
        arm = str(r.get("arm", ""))
        if not arm or arm == "Native":
            continue
        by_arm.setdefault(arm, []).append(r)

    summaries: list[dict[str, Any]] = []
    for arm, items in by_arm.items():
        lps = [float(x["lpips"]) for x in items if x.get("lpips") is not None]
        spds = [float(x["e2e_speedup"]) for x in items if x.get("e2e_speedup") is not None]
        macs = [float(x["mac_speedup"]) for x in items if x.get("mac_speedup") is not None]
        if not lps:
            continue
        spec = None
        for x in items:
            if isinstance(x.get("arm_spec"), dict):
                spec = dict(x["arm_spec"])
                break
        if spec is None:
            continue
        mech_flags = [bool(x.get("mechanism_valid", True)) for x in items]
        mech_valid_rate = sum(1 for ok in mech_flags if ok) / max(1, len(mech_flags))
        invalid_reasons: dict[str, int] = {}
        for x in items:
            if x.get("mechanism_valid") is False:
                rsn = str(x.get("mechanism_invalid_reason") or "invalid")
                invalid_reasons[rsn] = invalid_reasons.get(rsn, 0) + 1
        is_qsim = any(bool(x.get("is_quality_sim", False)) for x in items)
        summaries.append(
            {
                "arm": arm,
                "block": str(items[0].get("block", "")),
                "n": len(items),
                "mean_lpips": round(float(statistics.mean(lps)), 4),
                "max_lpips": round(float(max(lps)), 4),
                "pass_04": round(sum(1 for v in lps if v <= 0.040) / len(lps), 4),
                "pass_05": round(sum(1 for v in lps if v <= 0.050) / len(lps), 4),
                "mean_e2e_speedup": round(float(statistics.mean(spds)), 4) if spds else 1.0,
                "e2e_speedup_ratio_of_sums": compute_ratio_of_sums_e2e(items),
                "mean_mac_speedup": round(float(statistics.mean(macs)), 4) if macs else 1.0,
                "mechanism_valid_rate": round(mech_valid_rate, 4),
                "mechanism_valid": bool(mech_valid_rate > 0.0),
                "mechanism_invalid_reasons": invalid_reasons,
                "is_quality_sim": is_qsim,
                "arm_spec": spec,
            }
        )
    return summaries


def select_val_candidates_from_cal_scan(
    cal_rows: list[dict[str, Any]],
    *,
    model: str,
) -> list[dict[str, Any]]:
    """Select at most 3 pre-registered candidates from Cal12 rows for Val12 gate evaluation.

    Excludes ``Native``, ``Probe-LateCFG-*`` (``is_probe_only=True``), ``is_quality_sim=True``,
    and zero-skip invalid candidates (``mechanism_valid=False``).
    """
    all_summaries = _aggregate_cal_arm_summaries(cal_rows)
    summaries = [
        s for s in all_summaries
        if s.get("mechanism_valid", True) is not False and not bool(s.get("is_quality_sim", False))
    ]
    if not summaries:
        return []

    def _safe_rank(s: dict[str, Any]) -> tuple[Any, ...]:
        return (float(s["mean_e2e_speedup"]), float(s["mean_mac_speedup"]), -float(s["mean_lpips"]), s["arm"])

    def _min_lp_rank(s: dict[str, Any]) -> tuple[Any, ...]:
        return (-float(s["mean_lpips"]), float(s["mean_e2e_speedup"]), s["arm"])

    safe_pool = [s for s in summaries if float(s["mean_lpips"]) <= 0.040]
    chosen_safe = max(safe_pool, key=_safe_rank) if safe_pool else max(summaries, key=_min_lp_rank)

    fast_pool = [s for s in summaries if float(s["mean_lpips"]) <= 0.050]
    fast_diff = [s for s in fast_pool if s["arm"] != chosen_safe["arm"]]
    if fast_diff:
        chosen_fast = max(fast_diff, key=_safe_rank)
    elif fast_pool:
        chosen_fast = max(fast_pool, key=_safe_rank)
    else:
        chosen_fast = max(summaries, key=_safe_rank)

    picked: list[dict[str, Any]] = [
        {
            "target_label": "Expanded-Safe",
            "source_arm": chosen_safe["arm"],
            "cal12_metrics": {k: v for k, v in chosen_safe.items() if k != "arm_spec"},
            "arm_spec": chosen_safe["arm_spec"],
        }
    ]
    used_arms = {chosen_safe["arm"]}
    if chosen_fast["arm"] not in used_arms:
        picked.append(
            {
                "target_label": "Expanded-Fast",
                "source_arm": chosen_fast["arm"],
                "cal12_metrics": {k: v for k, v in chosen_fast.items() if k != "arm_spec"},
                "arm_spec": chosen_fast["arm_spec"],
            }
        )
        used_arms.add(chosen_fast["arm"])

    # At most 1 runner-up / risk control (preferring Cond-Only or 1R control <= 0.050)
    cond_only_pool = [
        s
        for s in summaries
        if s["arm"] not in used_arms
        and float(s["mean_lpips"]) <= 0.050
        and str(s.get("block", "")) in ("A", "B", "C")
    ]
    runner_pool = cond_only_pool or [
        s for s in summaries if s["arm"] not in used_arms and float(s["mean_lpips"]) <= 0.050
    ]
    if runner_pool:
        runner = max(runner_pool, key=_safe_rank)
        ctrl_lbl = "Cond-Only-Control" if str(runner.get("block", "")) in ("A", "B", "C") else "RunnerUp-Control"
        picked.append(
            {
                "target_label": ctrl_lbl,
                "source_arm": runner["arm"],
                "cal12_metrics": {k: v for k, v in runner.items() if k != "arm_spec"},
                "arm_spec": runner["arm_spec"],
            }
        )

    assert len(picked) <= 3, f"Expected <=3 candidates for {model}, got {len(picked)}"
    return picked


def select_visual_audit_buckets(
    rows: list[dict[str, Any]],
    *,
    max_per_bucket: int = 4,
) -> dict[str, list[dict[str, Any]]]:
    """Select 3-bucket balanced visual audit rows: ``wins``, ``worst_lpips_failures``, ``1024_and_swap``."""
    non_nat = [r for r in rows if str(r.get("arm", "")) != "Native" and r.get("lpips") is not None]

    def _dedup_by_case(cand_list: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_cases: set[str] = set()
        for r in cand_list:
            cid = str(r.get("case_id", r.get("eval_id", "")))
            if cid in seen_cases:
                continue
            seen_cases.add(cid)
            out.append(r)
            if len(out) >= limit:
                return out
        for r in cand_list:
            if r not in out:
                out.append(r)
                if len(out) >= limit:
                    break
        return out

    wins_sorted = sorted(
        [r for r in non_nat if float(r["lpips"]) <= 0.040],
        key=lambda r: (-float(r.get("e2e_speedup", 1.0)), float(r["lpips"])),
    )
    worst_sorted = sorted(
        non_nat,
        key=lambda r: (-float(r["lpips"]), str(r.get("eval_id", ""))),
    )
    hi_swap = [
        r
        for r in non_nat
        if int(r.get("resolution", 512) or 512) >= 1024
        or bool(r.get("is_swap", False))
        or "swap" in str(r.get("case_id", "")).lower()
        or "1024" in str(r.get("eval_id", "")).lower()
    ]
    hi_swap_sorted = sorted(hi_swap, key=lambda r: (-int(r.get("resolution", 512) or 512), float(r["lpips"])))

    return {
        "wins": _dedup_by_case(wins_sorted, max_per_bucket),
        "worst_lpips_failures": _dedup_by_case(worst_sorted, max_per_bucket),
        "1024_and_swap": _dedup_by_case(hi_swap_sorted, max_per_bucket),
    }


def serialize_cal_scan_rows(rows: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    """Persist 100% of raw Cal12 rows to ``cal12_all_arms.json`` and ``cal12_all_arms.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "cal12_all_arms.json"
    csv_path = out_dir / "cal12_all_arms.csv"
    json_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    # Collect deterministic column order
    cols: list[str] = []
    seen_cols: set[str] = set()
    preferred = [
        "eval_id",
        "case_id",
        "category",
        "k_refs",
        "block",
        "arm",
        "is_probe_only",
        "s0",
        "probe_step",
        "refresh_steps",
        "handoff_age",
        "handoff_age_by_tier",
        "tiered_start_steps",
        "tier_low_ratio",
        "anchor_step_stride",
        "noisy_mech",
        "alpha",
        "skip_fraction",
        "obs_interval",
        "noisy_mode",
        "teacache_thresh",
        "cachedit_thresh",
        "flux2_noisy_skip",
        "late_cfg_k",
        "lpips",
        "psnr",
        "ssim",
        "mse",
        "e2e_speedup",
        "denoise_speedup",
        "mac_speedup",
        "total_request_s",
        "denoise_s",
        "native_total_request_s",
        "native_denoise_s",
        "h2d_mib",
        "h2d_wait_ms",
        "bank_ram_bytes",
        "fallback_mode",
        "fallback_reason",
        "lpips_interaction",
        "n_fresh_steps",
        "n_within_steps",
        "n_cross_steps",
        "n_refresh_steps",
        "n_noisy_skipped_sites",
        "n_noisy_skipped_blocks",
        "n_late_cfg_skipped_steps",
    ]
    for col in preferred:
        if any(col in r for r in rows):
            cols.append(col)
            seen_cols.add(col)
    for r in rows:
        for k in r.keys():
            if k not in seen_cols and k != "arm_spec":
                cols.append(k)
                seen_cols.add(k)

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            flat: dict[str, Any] = {}
            for c in cols:
                v = r.get(c)
                if isinstance(v, (dict, list, tuple)):
                    flat[c] = json.dumps(v)
                else:
                    flat[c] = v
            writer.writerow(flat)
    return json_path, csv_path


def build_contact_sheet_grid(
    entries: list[dict[str, Any]],
    out_path: Path,
    *,
    title: str,
    thumb_size: int = 256,
) -> Path | None:
    """Render side-by-side PIL contact sheet (Native vs Candidate) for a visual audit bucket."""
    valid = [
        e
        for e in entries
        if e.get("native_path") and e.get("cand_path")
        and Path(str(e["native_path"])).is_file()
        and Path(str(e["cand_path"])).is_file()
    ]
    if not valid:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_h = 34
    row_label_h = 22
    pad = 8
    cols = 2
    sheet_w = pad + cols * (thumb_size + pad)
    sheet_h = header_h + len(valid) * (row_label_h + thumb_size + pad) + pad
    canvas = Image.new("RGB", (sheet_w, sheet_h), color=(245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=(20, 20, 20))

    y = header_h
    for e in valid:
        lbl = str(e.get("caption", f"{e.get('eval_id')} | {e.get('arm')} | LPIPS={e.get('lpips')}"))
        draw.text((pad, y), lbl[:95], fill=(30, 30, 30))
        y += row_label_h
        with Image.open(str(e["native_path"])) as im_n_raw, Image.open(str(e["cand_path"])) as im_c_raw:
            im_n = im_n_raw.convert("RGB").resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
            im_c = im_c_raw.convert("RGB").resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        canvas.paste(im_n, (pad, y))
        canvas.paste(im_c, (pad + thumb_size + pad, y))
        y += thumb_size + pad

    canvas.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Internal Model Context & Runtime Helpers
# ---------------------------------------------------------------------------


@dataclass
class _ModelMeta:
    model: str
    model_key: str
    n_steps: int
    branches: int
    base_s0: int
    default_probe_step: int
    probe_layers: tuple[int, ...]
    early_s0s: tuple[int, ...]
    valid_probe_steps: tuple[int, ...]


def _model_meta(model: str, n_layers: int) -> _ModelMeta:
    if model == "qwen":
        return _ModelMeta(
            model="qwen",
            model_key=CANONICAL_MODEL_LABELS["qwen"],
            n_steps=QWEN_TOTAL_STEPS,
            branches=QWEN_BRANCHES,
            base_s0=15,
            default_probe_step=QWEN_PROBE_STEP,
            probe_layers=QWEN_PROBE_LAYERS,
            early_s0s=(6, 8, 10, 12, 15),
            valid_probe_steps=(4,),
        )
    if model == "omnigen2":
        p_layers = tuple(l for l in OMNIGEN2_PROBE_LAYERS if l < n_layers) or (0,)
        return _ModelMeta(
            model="omnigen2",
            model_key=CANONICAL_MODEL_LABELS["omnigen2"],
            n_steps=OMNIGEN2_NUM_STEPS,
            branches=OMNIGEN2_CFG_BRANCHES,
            base_s0=14,
            default_probe_step=OMNIGEN2_PROBE_STEP,
            probe_layers=p_layers,
            early_s0s=(6, 8, 10, 12, 14),
            valid_probe_steps=(5, 7),
        )
    if model == "qwen_lightning8":
        lay = _lightning8_layout(QWEN_LIGHTNING8_STEPS, n_layers=n_layers)
        return _ModelMeta(
            model="qwen_lightning8",
            model_key=CANONICAL_MODEL_LABELS["qwen_lightning8"],
            n_steps=QWEN_LIGHTNING8_STEPS,
            branches=QWEN_LIGHTNING8_BRANCHES,
            base_s0=4,
            default_probe_step=int(lay["probe_step"]),
            probe_layers=tuple(lay["probe_layers"]),
            early_s0s=(2, 3, 4),
            valid_probe_steps=(1, 2),
        )
    if model == "flux2":
        return _ModelMeta(
            model="flux2",
            model_key=CANONICAL_MODEL_LABELS["flux2"],
            n_steps=4,
            branches=1,
            base_s0=2,
            default_probe_step=FLUX2_PROBE_STEP,
            probe_layers=FLUX2_PROBE_LAYERS,
            early_s0s=(1, 2),
            valid_probe_steps=(0, 1),
        )
    raise ValueError(f"Unsupported H11 model: {model!r}")


def _probe_step_for_s0(model: str, s0: int) -> int:
    if model == "qwen":
        return 4
    if model == "omnigen2":
        return 5 if int(s0) <= 6 else 7
    if model == "qwen_lightning8":
        return 1 if int(s0) <= 2 else 2
    if model == "flux2":
        return 0 if int(s0) <= 1 else 1
    raise ValueError(f"Unknown model={model!r}")


class _FixedDecisionObserver:
    """Drop-in observer returning a precomputed ``OnlineDecision`` for exact Block C3 stride parity."""

    def __init__(self, cfg: OnlineSelectorConfig, fixed_decision: OnlineDecision) -> None:
        self.cfg = cfg
        self.probe_step = int(cfg.probe_step)
        self.probe_layers = frozenset(int(l) for l in cfg.probe_layers)
        self._fixed = fixed_decision
        self.decision: OnlineDecision | None = None

    def observe_layer(self, layer_idx: int, ref_k: int, k_pre_gpu: torch.Tensor) -> None:
        del layer_idx, ref_k, k_pre_gpu

    def finalize_and_decide(self) -> OnlineDecision:
        dec = OnlineDecision(
            per_ref_scores=dict(self._fixed.per_ref_scores),
            sensitive_ref=self._fixed.sensitive_ref,
            heterogeneity_ratio=self._fixed.heterogeneity_ratio,
            reuse_refs=tuple(self._fixed.reuse_refs),
            fresh_refs=tuple(self._fixed.fresh_refs),
            fallback_mode=self._fixed.fallback_mode,
            selected_anchor_idx=self._fixed.selected_anchor_idx,
            fallback_reason=self._fixed.fallback_reason,
            structural_guard=self._fixed.structural_guard,
        )
        self.decision = dec
        return dec


@contextlib.contextmanager
def _inject_noisy_ffn_ctrl(rt: Any, nctrl: WholeSiteNoisyFFNController | None):
    """Temporarily inject ``noisy_ffn_ctrl`` into ``rt.generate`` when calling naive composition helpers."""
    if nctrl is None:
        yield
        return
    orig_gen = rt.generate

    def _wrapped(*args: Any, **kwargs: Any):
        kwargs.setdefault("noisy_ffn_ctrl", nctrl)
        return orig_gen(*args, **kwargs)

    rt.generate = _wrapped  # type: ignore[method-assign]
    try:
        yield
    finally:
        rt.generate = orig_gen  # type: ignore[method-assign]


def _check_model_skip_or_path(
    model: str,
    cfg: dict[str, Any],
    shard_id: str,
    out_dir: Path,
    env_info: dict[str, Any],
) -> tuple[Path | None, Path | None, dict[str, Any] | None]:
    if model == "qwen":
        if bool(cfg.get("skip_qwen", False)):
            return None, None, skipped_by_flag_result(shard_id, "qwen skipped by flag", out_dir, env_info)
        mp = find_qwen_model(cfg.get("qwen_model"))
        if mp is None:
            return None, None, skipped_shard_result(shard_id, "Missing qwen model", out_dir, env_info)
        return mp, None, None
    if model == "qwen_lightning8":
        if bool(cfg.get("skip_qwen", False)) or bool(cfg.get("skip_qwen_lightning", False)):
            return None, None, skipped_by_flag_result(shard_id, "qwen_lightning skipped by flag", out_dir, env_info)
        mp = find_qwen_model(cfg.get("qwen_model"))
        if mp is None:
            return None, None, skipped_shard_result(shard_id, "Missing qwen model", out_dir, env_info)
        lp = find_qwen_lightning_lora(cfg.get("qwen_lightning_lora"), qwen_model_path=mp, validate=True)
        if lp is None:
            return None, None, skipped_shard_result(shard_id, "Missing qwen_lightning8 LoRA", out_dir, env_info)
        return mp, lp, None
    if model == "omnigen2":
        if bool(cfg.get("skip_omnigen2", False)):
            return None, None, skipped_by_flag_result(shard_id, "omnigen2 skipped by flag", out_dir, env_info)
        mp = find_omnigen2_model(cfg.get("omnigen2_model"))
        if mp is None:
            return None, None, skipped_shard_result(shard_id, "Missing omnigen2 model", out_dir, env_info)
        return mp, None, None
    if model == "flux2":
        if bool(cfg.get("skip_flux2", False)):
            return None, None, skipped_by_flag_result(shard_id, "flux2 skipped by flag", out_dir, env_info)
        mp = find_flux2_model(cfg.get("flux2_model"))
        if mp is None:
            return None, None, skipped_shard_result(shard_id, "Missing flux2 model", out_dir, env_info)
        return mp, None, None
    raise ValueError(f"Unknown model={model!r}")


def _load_model_bundle(
    model: str,
    model_path: Path,
    lora_path: Path | None,
    *,
    device: str,
    cfg: dict[str, Any],
    out_dir: Path,
    lpips_m: OfflineLpipsMetric,
    cal_cases_for_h: list[dict[str, Any]],
    mode: str,
    frozen_h_cal: int | None = None,
) -> dict[str, Any]:
    """Load pipeline/runtime, frozen base calibration, and zero-leakage ``h_cal``."""
    dev = torch.device(device)
    if model == "qwen":
        pipe, load_info = load_qwen_pipeline(str(model_path), device=device)
        rt: Any = PerRefQwenSCARuntime(pipe, height=512, width=512, cfg=4.0)
        cal_obj, cal_src = _load_frozen_cal("qwen", cfg, out_dir)
        _, dc_combined, tc_cons = load_qwen_ortho_cal(cfg, out_dir, cal_obj)
        cross_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
    elif model == "qwen_lightning8":
        assert lora_path is not None
        pipe, load_info = load_qwen_lightning8_pipeline(str(model_path), str(lora_path), device=device)
        rt = PerRefQwenSCARuntime(pipe, height=512, width=512, cfg=1.0)
        cal_obj, cal_src = _load_lightning8_cal(cfg, out_dir, mode="formal", n_layers=rt.n_layers)
        pars = _ql_parse_cal_params(cal_obj, rt.n_layers)
        cross_cfg = pars["cross_cfg"]
        dc_combined = pars["dc_combined"]
        tc_cons = float(pars.get("tc_cons", 0.08))
    elif model == "omnigen2":
        pipe, load_info = load_omnigen2_pipeline(str(model_path), device=device)
        rt = PerRefOmniGen2SCARuntime(pipe, height=512, width=512)
        cal_obj = _load_omnigen2_cal(cfg, out_dir, mode="formal", n_layers=rt.n_layers)
        cal_src = "omnigen2_cal"
        pars = _default_cfg_from_cal(cal_obj, rt.n_layers)
        cross_cfg = pars["cross_cfg"]
        dc_combined = pars["dc_combined"]
        tc_cons = float(pars.get("tc_cons", 0.08))
    elif model == "flux2":
        pipe, load_info = load_flux2_pipeline(str(model_path), device=device)
        rt = pipe
        cal_obj, cal_src = _load_frozen_cal("flux2", cfg, out_dir)
        cross_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
        dc_b = cal_obj["cache_dit"]["base"]
        dc_combined = DBCacheConfig(
            fn_blocks=int(dc_b["fn_blocks"]),
            bn_blocks=int(dc_b["bn_blocks"]),
            max_warmup_steps=int(dc_b["max_warmup_steps"]),
            max_continuous_cached_steps=int(dc_b["max_continuous_cached_steps"]),
            residual_diff_threshold=float(cal_obj["cache_dit"]["safe_thresh"]),
        )
        tc_cons = float(cal_obj["teacache"]["safe_thresh"])
    else:
        raise ValueError(f"Unknown model={model!r}")

    n_layers = (
        len(rt.transformer.single_transformer_blocks)
        if model == "flux2"
        else int(rt.n_layers)
    )
    meta = _model_meta(model, n_layers)

    if model == "flux2":
        warmup_flux2_pipeline(rt, cal_cases_for_h[0], resolution=512)
    elif model == "omnigen2":
        warmup_omnigen2_runtime(rt, cal_cases_for_h[0], num_inference_steps=meta.n_steps)
    else:
        warmup_qwen_runtime(rt, cal_cases_for_h[0], steps=meta.n_steps, branches=meta.branches)

    if frozen_h_cal is not None:
        h_cal = int(frozen_h_cal)
        h_src = "frozen_h11"
    else:
        h_cal_disk, h_src, _ = resolve_frozen_handoff_age(model, cfg, out_dir)
        if h_cal_disk is None:
            cal_sub = _select_stratified_cal_cases(cal_cases_for_h, mode=mode, n_formal=4)
            if model == "flux2":
                h_cal, _ = _calibrate_handoff_flux2(
                    rt, cal_sub, start_step=int(cross_cfg.reuse_start_cross), n_steps=meta.n_steps, lpips_m=lpips_m, dev=dev
                )
            elif model == "omnigen2":
                h_cal, _ = _calibrate_handoff_omnigen2(
                    rt,
                    cal_sub,
                    start_step=int(cross_cfg.reuse_start_cross),
                    within_anc=int(cross_cfg.within_anchor_step),
                    n_steps=meta.n_steps,
                    mode=mode,
                    lpips_m=lpips_m,
                    dev=dev,
                )
            else:
                h_cal, _ = _calibrate_handoff_qwen_like(
                    rt,
                    cal_sub,
                    start_step=int(cross_cfg.reuse_start_cross),
                    within_anc=int(cross_cfg.within_anchor_step),
                    n_steps=meta.n_steps,
                    branches=meta.branches,
                    mode=mode,
                    lpips_m=lpips_m,
                    dev=dev,
                )
            h_src = "cal12_inline"
        else:
            h_cal = int(h_cal_disk)

    return {
        "model": model,
        "meta": meta,
        "rt": rt,
        "dev": dev,
        "load_info": load_info,
        "cal_obj": cal_obj,
        "cal_src": cal_src,
        "cross_cfg": cross_cfg,
        "dc_combined": dc_combined,
        "tc_cons": tc_cons,
        "h_cal": h_cal,
        "h_src": h_src,
    }


def _close_model_bundle(bundle: dict[str, Any]) -> None:
    dev = bundle.get("dev")
    rt = bundle.get("rt")
    if rt is not None:
        del rt
        bundle["rt"] = None
    clean_cuda(dev)


def _capture_shared_r0_asset(
    bundle: dict[str, Any],
    case: dict[str, Any],
    *,
    prompt_r1: str,
    seed_r1: int,
    clip_m: OfflineClipImageMetric,
    need_probe_steps: tuple[int, ...] | None = None,
    capture_bank: bool = True,
) -> dict[str, Any]:
    """Capture ONE Native reference + probe sketches (+ optional R0 cross-round bank) for a case."""
    model = bundle["model"]
    meta: _ModelMeta = bundle["meta"]
    rt = bundle["rt"]
    dev = bundle["dev"]
    imgs, hashes, ch, cw = resize_case_images(case, resolution=512)
    k_refs = len(imgs)
    probe_steps = tuple(sorted(set(need_probe_steps or meta.valid_probe_steps)))
    earliest_s0 = min(meta.early_s0s)

    if model == "flux2":
        c1 = Flux2C1Cache()
        cap_steps = tuple(range(earliest_s0, meta.n_steps)) if capture_bank else ()
        cap = run_flux2_request(
            rt,
            images=imgs,
            image_hashes=hashes,
            prompt=str(case["p1_prompt"]),
            height=ch,
            width=cw,
            num_inference_steps=meta.n_steps,
            seed=0,
            use_c1_cache=True,
            c1_cache=c1,
            capture_steps=cap_steps,
            capture_dtype="int8",
            packed_int8=True,
            capture_sketch_step=probe_steps[0],
            capture_sketch_layers=meta.probe_layers,
        )
        bank = cap["capture_bank"]
        if capture_bank:
            assert bank is not None
        assert cap["sketch_bank"] is not None
        sketches: dict[int, GpuSketchBank] = {probe_steps[0]: cap["sketch_bank"]}
        for ps in probe_steps[1:]:
            cap_ps = run_flux2_request(
                rt,
                images=imgs,
                image_hashes=hashes,
                prompt=str(case["p1_prompt"]),
                height=ch,
                width=cw,
                num_inference_steps=meta.n_steps,
                seed=0,
                use_c1_cache=True,
                c1_cache=c1,
                capture_sketch_step=ps,
                capture_sketch_layers=meta.probe_layers,
            )
            assert cap_ps["sketch_bank"] is not None
            sketches[ps] = cap_ps["sketch_bank"]
        nat_r = run_flux2_request(
            rt,
            images=imgs,
            image_hashes=hashes,
            prompt=prompt_r1,
            height=ch,
            width=cw,
            num_inference_steps=meta.n_steps,
            seed=seed_r1,
            use_c1_cache=False,
            uninstrumented=True,
        )
        nat_im = nat_r["image"]
        nat_tot = float(nat_r["timings"]["total_request_s"])
        nat_den = float(nat_r["timings"]["denoise_s"])
        fe: Any = c1
    elif model == "omnigen2":
        fe = OmniGen2ZeroDriftFrontendCache()
        nat_sched = build_omnigen2_schedule("Native", k_refs, steps=meta.n_steps)
        cap_calls = (
            tuple(s * meta.branches + b for s in range(earliest_s0, meta.n_steps) for b in range(meta.branches))
            if capture_bank
            else ()
        )
        _, bank, cap_st = rt.generate(
            imgs,
            str(case["p1_prompt"]),
            image_hashes=hashes,
            schedule=nat_sched,
            num_inference_steps=meta.n_steps,
            capture_cross_calls=cap_calls,
            capture_dtype="int8",
            packed_int8=True,
            frontend_cache=fe,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            populate_frontend_cache=True,
            seed=0,
            capture_sketch_step=probe_steps[-1],
            capture_sketch_layers=meta.probe_layers,
        )
        if capture_bank:
            assert bank is not None
        assert cap_st["sketch_bank"] is not None
        sketches = {probe_steps[-1]: cap_st["sketch_bank"]}
        for ps in probe_steps[:-1]:
            _, _, ps_st = rt.generate(
                imgs,
                str(case["p1_prompt"]),
                image_hashes=hashes,
                schedule=nat_sched,
                num_inference_steps=meta.n_steps,
                frontend_cache=fe,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                seed=0,
                capture_sketch_step=ps,
                capture_sketch_layers=meta.probe_layers,
            )
            assert ps_st["sketch_bank"] is not None
            sketches[ps] = ps_st["sketch_bank"]
        nat_im, _, nat_st = rt.generate(
            imgs,
            prompt_r1,
            image_hashes=hashes,
            schedule=nat_sched,
            num_inference_steps=meta.n_steps,
            seed=seed_r1,
            uninstrumented=True,
        )
        assert nat_im is not None
        nat_tot = float(nat_st["timings"]["total_request_s"])
        nat_den = float(nat_st["timings"]["denoise_s"])
    else:
        fe = QwenZeroDriftFrontendCache()
        nat_sched = build_qwen_schedule("Native", k_refs, steps=meta.n_steps, branches=meta.branches)
        cap_calls = (
            tuple(s * meta.branches + b for s in range(earliest_s0, meta.n_steps) for b in range(meta.branches))
            if capture_bank
            else ()
        )
        _, bank, cap_st = rt.generate(
            imgs,
            str(case["p1_prompt"]),
            image_hashes=hashes,
            schedule=nat_sched,
            capture_cross_calls=cap_calls,
            capture_dtype="int8",
            packed_int8=True,
            frontend_cache=fe,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            populate_frontend_cache=True,
            seed=0,
            capture_sketch_step=probe_steps[-1],
            capture_sketch_layers=meta.probe_layers,
        )
        if capture_bank:
            assert bank is not None
        assert cap_st["sketch_bank"] is not None
        sketches = {probe_steps[-1]: cap_st["sketch_bank"]}
        for ps in probe_steps[:-1]:
            _, _, ps_st = rt.generate(
                imgs,
                str(case["p1_prompt"]),
                image_hashes=hashes,
                schedule=nat_sched,
                frontend_cache=fe,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                seed=0,
                capture_sketch_step=ps,
                capture_sketch_layers=meta.probe_layers,
            )
            assert ps_st["sketch_bank"] is not None
            sketches[ps] = ps_st["sketch_bank"]
        nat_im, _, nat_st = rt.generate(
            imgs,
            prompt_r1,
            image_hashes=hashes,
            schedule=nat_sched,
            seed=seed_r1,
            uninstrumented=True,
        )
        assert nat_im is not None
        nat_tot = float(nat_st["timings"]["total_request_s"])
        nat_den = float(nat_st["timings"]["denoise_s"])

    nat_ct = clip_m.text_image_sim(nat_im, prompt_r1) if clip_m.available else None
    nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None
    clean_cuda(dev)
    return {
        "case": case,
        "imgs": imgs,
        "hashes": hashes,
        "ch": ch,
        "cw": cw,
        "k_refs": k_refs,
        "fe": fe,
        "bank": bank,
        "sketches": sketches,
        "nat_im": nat_im,
        "nat_tot": nat_tot,
        "nat_den": nat_den,
        "nat_ct": nat_ct,
        "nat_ci": nat_ci,
        "prompt": prompt_r1,
        "seed": seed_r1,
    }


@contextlib.contextmanager
def _with_case_bank(
    bundle: dict[str, Any],
    asset: dict[str, Any],
    *,
    min_s0: int,
) -> Iterable[dict[str, Any]]:
    """Ensure ``asset['bank']`` exists for the duration of the block, streaming & freeing when lazy."""
    if asset.get("bank") is not None:
        yield asset
        return
    model = bundle["model"]
    meta: _ModelMeta = bundle["meta"]
    rt = bundle["rt"]
    dev = bundle["dev"]
    imgs = asset["imgs"]
    hashes = asset["hashes"]
    k_refs = int(asset["k_refs"])
    p1_prompt = str(asset["case"]["p1_prompt"])
    eff_min_s0 = max(0, min(int(min_s0), max(0, meta.n_steps - 1)))

    if model == "flux2":
        cap_steps = tuple(range(eff_min_s0, meta.n_steps))
        cap = run_flux2_request(
            rt,
            images=imgs,
            image_hashes=hashes,
            prompt=p1_prompt,
            height=asset["ch"],
            width=asset["cw"],
            num_inference_steps=meta.n_steps,
            seed=0,
            use_c1_cache=True,
            c1_cache=asset["fe"],
            capture_steps=cap_steps,
            capture_dtype="int8",
            packed_int8=True,
        )
        bank = cap["capture_bank"]
    elif model == "omnigen2":
        nat_sched = build_omnigen2_schedule("Native", k_refs, steps=meta.n_steps)
        cap_calls = tuple(
            s * meta.branches + b for s in range(eff_min_s0, meta.n_steps) for b in range(meta.branches)
        )
        _, bank, _ = rt.generate(
            imgs,
            p1_prompt,
            image_hashes=hashes,
            schedule=nat_sched,
            num_inference_steps=meta.n_steps,
            capture_cross_calls=cap_calls,
            capture_dtype="int8",
            packed_int8=True,
            frontend_cache=asset["fe"],
            use_c1_cache=True,
            use_c2_vit_cache=True,
            populate_frontend_cache=False,
            seed=0,
        )
    else:
        nat_sched = build_qwen_schedule("Native", k_refs, steps=meta.n_steps, branches=meta.branches)
        cap_calls = tuple(
            s * meta.branches + b for s in range(eff_min_s0, meta.n_steps) for b in range(meta.branches)
        )
        _, bank, _ = rt.generate(
            imgs,
            p1_prompt,
            image_hashes=hashes,
            schedule=nat_sched,
            capture_cross_calls=cap_calls,
            capture_dtype="int8",
            packed_int8=True,
            frontend_cache=asset["fe"],
            use_c1_cache=True,
            use_c2_vit_cache=True,
            populate_frontend_cache=False,
            seed=0,
        )
    assert bank is not None
    asset["bank"] = bank
    try:
        yield asset
    finally:
        if hasattr(bank, "clear"):
            bank.clear()
        asset["bank"] = None
        gc.collect()
        clean_cuda(dev)


def _release_shared_r0_asset(asset: dict[str, Any]) -> None:
    bank = asset.get("bank")
    if bank is not None and hasattr(bank, "clear"):
        bank.clear()
    for sk in (asset.get("sketches") or {}).values():
        if hasattr(sk, "clear"):
            sk.clear()


def _subset_bank_for_calls_or_steps(model: str, bank: Any, needed_indices: set[int]) -> Any:
    """Return lightweight zero-copy view bank restricted to ``needed_indices`` to measure true RAM."""
    if model == "flux2":
        from .flux2_runtime import Flux2PreRopeStepBank

        out_f = Flux2PreRopeStepBank(
            payload_dtype=bank.payload_dtype,
            group_size=bank.group_size,
            pin_memory=bank.pin_memory,
            packed_int8=bank.packed_int8,
            keep_on_device=bank.keep_on_device,
            capture_steps=tuple(sorted(s for s in bank.capture_steps if s in needed_indices)),
            ref_sha_by_k=dict(bank.ref_sha_by_k),
            ref_tokens_by_k=dict(bank.ref_tokens_by_k),
            source_ref_hashes=tuple(bank.source_ref_hashes),
            bank_version=bank.bank_version,
        )
        for (s_i, l_i, r_k), val in bank.entries.items():
            if int(s_i) in needed_indices:
                out_f.entries[(s_i, l_i, r_k)] = val
        return out_f
    if model == "omnigen2":
        from .omnigen2_runtime import PreRopeOmniGen2KVBank

        out_o = PreRopeOmniGen2KVBank(
            payload_dtype=bank.payload_dtype,
            group_size=bank.group_size,
            pin_memory=bank.pin_memory,
            packed_int8=bank.packed_int8,
            keep_on_device=bank.keep_on_device,
            group_sizes=list(bank.group_sizes) if bank.group_sizes is not None else None,
            n_layers=bank.n_layers,
            capture_calls=tuple(sorted(c for c in bank.capture_calls if c in needed_indices)),
            ref_sha_by_k=dict(bank.ref_sha_by_k),
            source_ref_hashes=tuple(bank.source_ref_hashes),
            bank_version=bank.bank_version,
        )
        for (c_i, l_i, r_k), val in bank.entries.items():
            if int(c_i) in needed_indices:
                out_o.entries[(c_i, l_i, r_k)] = val
        return out_o
    from .qwen_runtime import PreRopeQwenKVBank

    out_q = PreRopeQwenKVBank(
        payload_dtype=bank.payload_dtype,
        group_size=bank.group_size,
        pin_memory=bank.pin_memory,
        packed_int8=bank.packed_int8,
        keep_on_device=bank.keep_on_device,
        group_sizes=list(bank.group_sizes) if bank.group_sizes is not None else None,
        n_layers=bank.n_layers,
        sigmas=list(bank.sigmas),
        capture_calls=tuple(sorted(c for c in bank.capture_calls if c in needed_indices)),
        ref_sha_by_k=dict(bank.ref_sha_by_k),
        source_ref_hashes=tuple(bank.source_ref_hashes),
        bank_version=bank.bank_version,
    )
    for (c_i, l_i, r_k), val in bank.entries.items():
        if int(c_i) in needed_indices:
            out_q.entries[(c_i, l_i, r_k)] = val
    return out_q


def _build_noisy_ctrl_from_spec(
    spec: dict[str, Any] | None,
    sensitivity: dict[tuple[int, int, int], float] | None,
    *,
    meta: _ModelMeta,
    n_layers: int,
) -> WholeSiteNoisyFFNController | None:
    if not spec or not spec.get("enabled", False):
        return None
    if "skip_sites" in spec and spec.get("layer_groups"):
        cfg_n = WholeSiteNoisyFFNConfig(
            enabled=True,
            layer_groups=tuple(tuple(int(x) for x in grp) for grp in spec["layer_groups"]),
            obs_steps=tuple(int(x) for x in spec["obs_steps"]),
            skip_sites=frozenset(tuple(int(y) for y in site) for site in spec["skip_sites"]),
            alpha=float(spec.get("alpha", 0.0)),
            mode=spec.get("mode", "noisy_only"),
            start_step=int(spec.get("start_step", 8)),
        )
        return WholeSiteNoisyFFNController(cfg_n, profiling=False)

    assert sensitivity is not None
    layer_groups = default_layer_groups(n_layers, n_groups=3)
    start_step = int(spec["start_step"])
    obs_steps = build_obs_steps(meta.n_steps, start_step=start_step, interval=int(spec["obs_interval"]))
    cfg_n = build_whole_site_skip_plan(
        sensitivity,
        num_steps=meta.n_steps,
        branches=meta.branches,
        layer_groups=layer_groups,
        obs_steps=obs_steps,
        start_step=start_step,
        skip_fraction=float(spec["skip_fraction"]),
        alpha=float(spec["alpha"]),
        mode=spec.get("mode", "noisy_only"),
    )
    return WholeSiteNoisyFFNController(cfg_n, profiling=False)


def _execute_arm_on_shared_asset(
    bundle: dict[str, Any],
    asset: dict[str, Any],
    *,
    arm_name: str,
    arm_spec: dict[str, Any],
    sensitivity: dict[tuple[int, int, int], float] | None = None,
    fixed_decision: OnlineDecision | None = None,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    eval_id: str,
    round_idx: int | None = None,
) -> tuple[Image.Image, dict[str, Any], dict[str, Any]]:
    """Execute one candidate arm specification on a shared R0/Native asset and return (img, stats, row)."""
    model = bundle["model"]
    meta: _ModelMeta = bundle["meta"]
    rt = bundle["rt"]
    dev = bundle["dev"]
    imgs = asset["imgs"]
    hashes = asset["hashes"]
    k_refs = asset["k_refs"]
    fe = asset["fe"]
    bank = asset["bank"]
    prompt = asset["prompt"]
    seed = int(asset["seed"])
    ch, cw = asset["ch"], asset["cw"]

    kind = str(arm_spec["kind"])
    n_layers = len(rt.transformer.single_transformer_blocks) if model == "flux2" else int(rt.n_layers)
    nctrl = _build_noisy_ctrl_from_spec(arm_spec.get("noisy_ffn"), sensitivity, meta=meta, n_layers=n_layers)
    late_cfg_dict = arm_spec.get("late_cfg")
    late_cfg = (
        LateCFGExtrapolationConfig(
            enabled=bool(late_cfg_dict.get("enabled", False)),
            last_k_steps=int(late_cfg_dict.get("last_k_steps", 0)),
            omnigen2_skip_mode=late_cfg_dict.get("omnigen2_skip_mode", "img_uncond_only"),
        )
        if isinstance(late_cfg_dict, dict)
        else None
    )

    if kind == "static_cond":
        s0 = int(arm_spec["s0"])
        h_val = int(arm_spec.get("handoff_age", bundle["h_cal"]))
        ref_steps = tuple(sorted({int(x) for x in (arm_spec.get("refresh_steps") or ()) if s0 <= int(x) < meta.n_steps}))
        reuse_refs_raw = arm_spec.get("reuse_refs")
        active_refs = (
            list(range(k_refs))
            if reuse_refs_raw is None
            else [int(k) for k in reuse_refs_raw if 0 <= int(k) < k_refs]
        )
        handoff_by_ref = [h_val if k in active_refs else None for k in range(k_refs)]
        if model == "flux2":
            ref_set = set(ref_steps)
            reuse_steps = tuple(s for s in range(s0, meta.n_steps) if s not in ref_set)
            anc_w = max(0, s0 - 1)
            cur_anc = anc_w
            within_list: list[int] = []
            for s in range(s0, meta.n_steps):
                if s in ref_set:
                    cur_anc = s
                    continue
                if h_val > 0 and (s - cur_anc) <= h_val:
                    within_list.append(s)
            within_steps = tuple(within_list)
            has_cross = any(s not in within_steps for s in reuse_steps)
            plans = build_selective_flux2_plans(
                hashes,
                active_refs,
                reuse_steps=reuse_steps,
                mode=("cross" if has_cross else "within"),
                anchor_step=(None if has_cross else anc_w),
            )
            for p in plans.values():
                p.within_reuse_steps = list(within_steps)
            kw: dict[str, Any] = {
                "plans": plans,
                "capture_within_step": (anc_w if within_steps else None),
                "supply_mode": ("async_h2d_int8" if has_cross else "native"),
                "cross_bank": (bank if has_cross else None),
                "packed_int8": has_cross,
            }
            if nctrl is not None and "noisy_ffn_ctrl" in inspect.signature(run_flux2_request).parameters:
                kw["noisy_ffn_ctrl"] = nctrl
            res = run_flux2_request(
                rt, images=imgs, image_hashes=hashes, prompt=prompt, height=ch, width=cw,
                num_inference_steps=meta.n_steps, seed=seed, use_c1_cache=True, c1_cache=fe, **kw
            )
            cand_im, cand_st = res["image"], res
        elif model == "omnigen2":
            sc = build_aging_handoff_omnigen2_schedule(
                arm_name, k_refs, handoff_age_by_ref=handoff_by_ref,
                start_step=s0, within_anchor_step=max(0, s0 - 1), refresh_steps=ref_steps, steps=meta.n_steps,
            )
            has_cross = len(sc.cross_calls_needed()) > 0
            gen_kw: dict[str, Any] = {}
            if nctrl is not None:
                gen_kw["noisy_ffn_ctrl"] = nctrl
            if late_cfg is not None:
                gen_kw["late_cfg_cfg"] = late_cfg
            cand_im, _, cand_st = rt.generate(
                imgs, prompt, image_hashes=hashes, schedule=sc, num_inference_steps=meta.n_steps,
                supply_mode=("async_h2d_int8" if has_cross else "native"),
                cross_bank=(bank if has_cross else None), packed_int8=has_cross,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=seed, **gen_kw
            )
        else:
            sc = build_aging_handoff_qwen_schedule(
                arm_name, k_refs, handoff_age_by_ref=handoff_by_ref,
                start_step=s0, within_anchor_step=max(0, s0 - 1), refresh_steps=ref_steps,
                steps=meta.n_steps, branches=meta.branches,
            )
            has_cross = len(sc.cross_calls_needed()) > 0
            cand_im, _, cand_st = rt.generate(
                imgs, prompt, image_hashes=hashes, schedule=sc,
                supply_mode=("async_h2d_int8" if has_cross else "native"),
                cross_bank=(bank if has_cross else None), packed_int8=has_cross,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=seed,
                noisy_ffn_ctrl=nctrl, late_cfg_cfg=late_cfg,
            )
    else:
        sel_cfg = OnlineSelectorConfig.from_dict(arm_spec["selector_cfg"])
        ps = int(sel_cfg.probe_step)
        sk_bank = asset["sketches"].get(ps) or next(iter(asset["sketches"].values()))
        if fixed_decision is not None:
            obs: Any = _FixedDecisionObserver(sel_cfg, fixed_decision)
        else:
            obs = make_gpu_observer(sel_cfg, [sk_bank], k_refs, dev)

        n2_kind = arm_spec.get("n2_kind")
        if model == "flux2":
            flux2_skip = tuple(int(x) for x in (arm_spec.get("flux2_noisy_skip_blocks") or ()))
            flux2_kw: dict[str, Any] = {
                "images": imgs,
                "image_hashes": hashes,
                "prompt": prompt,
                "height": ch,
                "width": cw,
                "num_inference_steps": meta.n_steps,
                "seed": seed,
                "use_c1_cache": True,
                "c1_cache": fe,
                "supply_mode": "async_h2d_int8",
                "cross_bank": bank,
                "packed_int8": True,
                "online_observer": obs,
            }
            if flux2_skip:
                flux2_kw["noisy_skip_blocks"] = flux2_skip
                flux2_kw["noisy_reuse_steps"] = tuple(int(x) for x in arm_spec.get("flux2_noisy_reuse_steps", (3,)))
                flux2_kw["record_noisy_delta_step"] = int(arm_spec.get("flux2_record_step", 2))
                sig_p = inspect.signature(run_flux2_request).parameters
                if "noisy_skip_mode" in sig_p:
                    flux2_kw["noisy_skip_mode"] = str(arm_spec.get("flux2_noisy_skip_mode", "sliced_noisy_delta"))
                if "assert_noisy_skip_executed" in sig_p:
                    flux2_kw["assert_noisy_skip_executed"] = bool(arm_spec.get("assert_noisy_skip_executed", False))
            if nctrl is not None and "noisy_ffn_ctrl" in inspect.signature(run_flux2_request).parameters:
                flux2_kw["noisy_ffn_ctrl"] = nctrl
            res = run_flux2_request(rt, **flux2_kw)
            cand_im, cand_st = res["image"], res
        elif model == "omnigen2":
            if n2_kind == "cachedit":
                dc_cfg = DBCacheConfig(**arm_spec["cachedit_cfg"])
                with _inject_noisy_ffn_ctrl(rt, nctrl):
                    cand_im, cand_st = run_omnigen2_online_plus_cachedit(
                        rt, images=imgs, image_hashes=hashes, prompt=prompt, seed=seed,
                        cross_bank=bank, sketch_banks=[sk_bank], cross_cfg=sel_cfg, dbcache_cfg=dc_cfg,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                        packed_int8=True, num_inference_steps=meta.n_steps,
                    )
            elif n2_kind == "teacache":
                from .omnigen2_runtime import run_omnigen2_online_plus_teacache

                with _inject_noisy_ffn_ctrl(rt, nctrl):
                    cand_im, cand_st = run_omnigen2_online_plus_teacache(
                        rt, images=imgs, image_hashes=hashes, prompt=prompt, seed=seed,
                        cross_bank=bank, sketch_banks=[sk_bank], cross_cfg=sel_cfg,
                        rel_l1_thresh=float(arm_spec["teacache_thresh"]),
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                        packed_int8=True, num_inference_steps=meta.n_steps,
                    )
            else:
                sched = build_omnigen2_schedule("Native", k_refs, steps=meta.n_steps)
                gen_kw = {}
                if nctrl is not None:
                    gen_kw["noisy_ffn_ctrl"] = nctrl
                if late_cfg is not None:
                    gen_kw["late_cfg_cfg"] = late_cfg
                cand_im, _, cand_st = rt.generate(
                    imgs, prompt, image_hashes=hashes, schedule=sched, num_inference_steps=meta.n_steps,
                    supply_mode="async_h2d_int8", cross_bank=bank, packed_int8=True,
                    frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                    online_observer=obs, seed=seed, **gen_kw
                )
        else:
            if n2_kind == "cachedit":
                dc_cfg = DBCacheConfig(**arm_spec["cachedit_cfg"])
                with _inject_noisy_ffn_ctrl(rt, nctrl):
                    cand_im, cand_st = run_qwen_online_plus_cachedit(
                        rt, images=imgs, image_hashes=hashes, prompt=prompt, seed=seed,
                        cross_bank=bank, sketch_banks=[sk_bank], cross_cfg=sel_cfg, dbcache_cfg=dc_cfg,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                        packed_int8=True, num_steps=meta.n_steps, branches=meta.branches,
                    )
            elif n2_kind == "teacache":
                with _inject_noisy_ffn_ctrl(rt, nctrl):
                    cand_im, cand_st = run_qwen_online_plus_teacache(
                        rt, images=imgs, image_hashes=hashes, prompt=prompt, seed=seed,
                        cross_bank=bank, sketch_banks=[sk_bank], cross_cfg=sel_cfg,
                        rel_l1_thresh=float(arm_spec["teacache_thresh"]),
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                        packed_int8=True, num_steps=meta.n_steps, branches=meta.branches,
                    )
            else:
                sched = build_qwen_schedule("Native", k_refs, steps=meta.n_steps, branches=meta.branches)
                cand_im, _, cand_st = rt.generate(
                    imgs, prompt, image_hashes=hashes, schedule=sched,
                    supply_mode="async_h2d_int8", cross_bank=bank, packed_int8=True,
                    frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                    online_observer=obs, seed=seed, noisy_ffn_ctrl=nctrl, late_cfg_cfg=late_cfg,
                )

    assert cand_im is not None
    rows_tmp: list[dict[str, Any]] = []
    row = _record_eval_row(
        rows=rows_tmp,
        eval_id=eval_id,
        case=asset["case"],
        imgs=imgs,
        prompt=prompt,
        ev_seed=seed,
        arm_lbl=arm_name,
        nat_im=asset["nat_im"],
        nat_tot=asset["nat_tot"],
        nat_den=asset["nat_den"],
        nat_ct=asset["nat_ct"],
        nat_ci=asset["nat_ci"],
        cand_im=cand_im,
        cand_st=cand_st,
        lpips_m=lpips_m,
        clip_m=clip_m,
        round_idx=round_idx,
    )
    h2d_mib, h2d_wait_ms = _extract_h2d_metrics(cand_st)
    row["model"] = meta.model_key
    row["native_total_request_s"] = round(float(asset["nat_tot"]), 4)
    row["native_denoise_s"] = round(float(asset["nat_den"]), 4)
    row["h2d_mib"] = h2d_mib
    row["h2d_wait_ms"] = h2d_wait_ms
    mech_ok, mech_reason = evaluate_mechanism_execution_validity(
        arm_spec,
        cand_st,
        is_quality_sim=(arm_spec.get("flux2_noisy_skip_mode") == "sliced_noisy_delta"),
    )
    row["mechanism_valid"] = bool(mech_ok)
    row["mechanism_invalid_reason"] = str(mech_reason)
    row["arm_spec"] = arm_spec
    if cand_st.get("online_decision") is not None:
        row["online_decision"] = cand_st["online_decision"]
    if cand_st.get("teacache_stats") is not None:
        row["teacache_skip_rate"] = cand_st["teacache_stats"].get("skip_rate")
    if cand_st.get("noisy_skip_audit") is not None:
        row["noisy_skip_audit"] = cand_st["noisy_skip_audit"]
    clean_cuda(dev)
    return cand_im, cand_st, row


# ---------------------------------------------------------------------------
# Preflight Smoke Checks (H11_smoke)
# ---------------------------------------------------------------------------


def _run_h11_smoke(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H11_smoke"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        qwen_lightning_lora_override=cfg.get("qwen_lightning_lora"),
        flux2_override=cfg.get("flux2_model"),
        omnigen2_override=cfg.get("omnigen2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    models = parse_h11_models(cfg.get("h11_models"))
    cal_all = load_multiref_bundle("multiref_cal12")["cases"]
    smoke_case = _select_stratified_cal_cases(cal_all, mode="smoke", n_formal=1)[0]
    lpips_m = OfflineLpipsMetric(enabled=False)
    clip_m = OfflineClipImageMetric(None)

    smoke_results: dict[str, Any] = {}
    with GpuLease(gpu_idx, out_dir) as lease:
        for model in models:
            mp, lp, skip_res = _check_model_skip_or_path(model, cfg, shard_id, out_dir, env_info)
            if skip_res is not None:
                smoke_results[model] = {"status": skip_res["status"], "reason": skip_res["reason"]}
                continue
            assert mp is not None
            bundle = _load_model_bundle(
                model, mp, lp, device=lease.torch_device, cfg=cfg, out_dir=out_dir,
                lpips_m=lpips_m, cal_cases_for_h=[smoke_case], mode="smoke",
            )
            meta: _ModelMeta = bundle["meta"]
            try:
                asset = _capture_shared_r0_asset(
                    bundle, smoke_case, prompt_r1=str(smoke_case["s1_prompt"]), seed_r1=1, clip_m=clip_m
                )
                m_res: dict[str, Any] = {}

                # Smoke 1: Early-Start Online Contract (non-fallback tau so contract executes)
                s1_params = {
                    "omnigen2": (8, 7, 6),
                    "qwen": (8, 4, 6),
                    "qwen_lightning8": (3, 2, 2),
                    "flux2": (1, 0, 0),
                }[model]
                s0_1, ps_1, h_1 = s1_params
                sel_s1 = OnlineSelectorConfig(
                    model=("qwen" if model == "qwen_lightning8" else model),  # type: ignore[arg-type]
                    mode="cross",
                    probe_step=ps_1,
                    probe_layers=meta.probe_layers,
                    tau_reuse=0.80,
                    tau_fallback=1.20,
                    min_reuse_count=1,
                    always_keep_top1_fresh_if_hetero=None,
                    reuse_start_cross=s0_1,
                    within_anchor_step=max(0, s0_1 - 1),
                    handoff_age=h_1,
                )
                _, st_1, _ = _execute_arm_on_shared_asset(
                    bundle, asset, arm_name=f"Smoke1-{model}",
                    arm_spec={"kind": "online_cond", "selector_cfg": sel_s1.to_dict()},
                    lpips_m=lpips_m, clip_m=clip_m, eval_id=f"smoke1_{model}",
                )
                aa1 = st_1.get("action_audit") or {}
                assert st_1.get("online_decision") is not None, f"[{model}] Smoke 1 missing online_decision"
                assert int(aa1.get("n_cross_steps", 0)) > 0, f"[{model}] Smoke 1 n_cross_steps == 0: {aa1}"
                if model in ("qwen", "omnigen2", "qwen_lightning8"):
                    assert int(aa1.get("n_within_steps", 0)) > 0, f"[{model}] Smoke 1 n_within_steps == 0: {aa1}"
                    anc_s = max(0, s0_1 - 1)
                    if anc_s == ps_1:
                        within_origins = {int(x) for x in aa1.get("actual_within_origins_read", [])}
                        assert anc_s in within_origins, f"[{model}] Silent skip when anc_s == probe_step={ps_1}: {aa1}"
                if model == "flux2":
                    # Verify Wave 2A ValueError guard on reuse_start_cross <= probe_step
                    bad_cfg = OnlineSelectorConfig(
                        model="flux2", mode="cross", probe_step=1, probe_layers=meta.probe_layers,
                        reuse_start_cross=1, within_anchor_step=0,
                    )
                    bad_plans = build_selective_flux2_plans(asset["hashes"], list(range(asset["k_refs"])))
                    try:
                        mutate_flux2_plans_from_decision(
                            bad_plans,
                            asset["hashes"],
                            OnlineDecision(
                                per_ref_scores={0: 0.1},
                                sensitive_ref=0,
                                heterogeneity_ratio=1.0,
                                reuse_refs=(0,),
                                fresh_refs=(),
                                fallback_mode="none",
                            ),
                            bad_cfg,
                            num_inference_steps=4,
                        )
                        raise AssertionError("FLUX.2 failed to raise ValueError when reuse_start_cross <= probe_step")
                    except ValueError:
                        pass
                m_res["smoke1"] = {"passed": True, "action_audit": aa1}

                # Smoke 2: Mid-Refresh Real Capture (Qwen & OmniGen2 s0=8, refresh=(16,), h=6)
                if model in ("qwen", "omnigen2"):
                    ps_2 = 4 if model == "qwen" else 7
                    sel_s2 = OnlineSelectorConfig(
                        model=model,  # type: ignore[arg-type]
                        mode="cross",
                        probe_step=ps_2,
                        probe_layers=meta.probe_layers,
                        tau_reuse=0.80,
                        tau_fallback=1.20,
                        min_reuse_count=1,
                        always_keep_top1_fresh_if_hetero=None,
                        reuse_start_cross=8,
                        within_anchor_step=7,
                        handoff_age=6,
                        refresh_steps=(16,),
                    )
                    _, st_2, _ = _execute_arm_on_shared_asset(
                        bundle, asset, arm_name=f"Smoke2-{model}",
                        arm_spec={"kind": "online_cond", "selector_cfg": sel_s2.to_dict()},
                        lpips_m=lpips_m, clip_m=clip_m, eval_id=f"smoke2_{model}",
                    )
                    aa2 = st_2.get("action_audit") or {}
                    cap_steps = {
                        int(e[0]) if isinstance(e, (list, tuple)) else int(e)
                        for e in aa2.get("actual_within_anchor_captures", [])
                    }
                    read_origins = {int(x) for x in aa2.get("actual_within_origins_read", [])}
                    assert 16 in cap_steps, f"[{model}] Smoke 2 missing step 16 in captures: {aa2}"
                    assert 16 in read_origins, f"[{model}] Smoke 2 missing step 16 in origins read: {aa2}"
                    m_res["smoke2"] = {"passed": True, "captured_steps": sorted(cap_steps), "origins_read": sorted(read_origins)}

                # Smoke 3: N1 + N2 + N3 Active Execution
                s3_info: dict[str, Any] = {}
                # N1
                n_layers = len(bundle["rt"].transformer.single_transformer_blocks) if model == "flux2" else int(bundle["rt"].n_layers)
                n1_start = 8 if meta.n_steps == 28 else (4 if meta.n_steps == 8 else 2)
                n1_iv = 3 if meta.n_steps == 28 else 2
                if model != "flux2" or "noisy_ffn_ctrl" in inspect.signature(run_flux2_request).parameters:
                    prof_cfg = WholeSiteNoisyFFNConfig(
                        enabled=True,
                        layer_groups=default_layer_groups(n_layers, 3),
                        obs_steps=(),
                        skip_sites=frozenset(),
                        alpha=0.5,
                        mode=("single_ffn_only" if model == "flux2" else "noisy_only"),  # type: ignore[arg-type]
                        start_step=n1_start,
                    )
                    prof_ctrl = WholeSiteNoisyFFNController(prof_cfg, profiling=True)
                    base_sel = OnlineSelectorConfig.from_dict(
                        {**bundle["cross_cfg"].to_dict(), "tau_reuse": 0.80, "tau_fallback": 1.20, "handoff_age": bundle["h_cal"]}
                    )
                    sched_p = (
                        build_omnigen2_schedule("Native", asset["k_refs"], steps=meta.n_steps)
                        if model == "omnigen2"
                        else (None if model == "flux2" else build_qwen_schedule("Native", asset["k_refs"], steps=meta.n_steps, branches=meta.branches))
                    )
                    if model == "flux2":
                        run_flux2_request(
                            bundle["rt"], images=asset["imgs"], image_hashes=asset["hashes"],
                            prompt=asset["prompt"], height=asset["ch"], width=asset["cw"],
                            num_inference_steps=meta.n_steps, seed=1, use_c1_cache=True, c1_cache=asset["fe"],
                            noisy_ffn_ctrl=prof_ctrl,
                        )
                    else:
                        bundle["rt"].generate(
                            asset["imgs"], asset["prompt"], image_hashes=asset["hashes"], schedule=sched_p,
                            supply_mode="async_h2d_int8", cross_bank=asset["bank"], packed_int8=True,
                            frontend_cache=asset["fe"], use_c1_cache=True, use_c2_vit_cache=True,
                            online_observer=make_gpu_observer(base_sel, [asset["sketches"][meta.default_probe_step]], asset["k_refs"], bundle["dev"]),
                            seed=1, noisy_ffn_ctrl=prof_ctrl,
                        )
                    sens = prof_ctrl.get_profile_sensitivity()
                    obs_st = (1, 2) if meta.n_steps <= 4 else build_obs_steps(meta.n_steps, start_step=n1_start, interval=n1_iv)
                    plan_n1 = build_whole_site_skip_plan(
                        sens, num_steps=meta.n_steps, branches=meta.branches,
                        layer_groups=default_layer_groups(n_layers, 3), obs_steps=obs_st,
                        start_step=n1_start, skip_fraction=0.20, alpha=0.5,
                        mode=("single_ffn_only" if model == "flux2" else "noisy_only"),  # type: ignore[arg-type]
                    )
                    assert bool(plan_n1.skip_sites), f"[{model}] Smoke 3 N1 produced empty skip_sites (obs_steps={obs_st})"
                    _, st_n1, _ = _execute_arm_on_shared_asset(
                        bundle, asset, arm_name=f"Smoke3-N1-{model}",
                        arm_spec={"kind": "online_cond", "selector_cfg": base_sel.to_dict(), "noisy_ffn": plan_n1.to_dict()},
                        sensitivity=sens, lpips_m=lpips_m, clip_m=clip_m, eval_id=f"smoke3_n1_{model}",
                    )
                    aa_n1 = st_n1.get("action_audit") or {}
                    assert int(aa_n1.get("n_noisy_skipped_sites", 0)) > 0, f"[{model}] Smoke 3 N1 skipped sites == 0: {aa_n1}"
                    s3_info["n1_skipped_sites"] = int(aa_n1["n_noisy_skipped_sites"])

                # N2
                base_sel_n2 = OnlineSelectorConfig.from_dict(
                    {**bundle["cross_cfg"].to_dict(), "tau_reuse": 0.80, "tau_fallback": 1.20, "handoff_age": bundle["h_cal"]}
                )
                if model == "flux2":
                    base_sel_f_full = OnlineSelectorConfig.from_dict(
                        {
                            **bundle["cross_cfg"].to_dict(),
                            "tau_reuse": 0.99,
                            "tau_fallback": 1.50,
                            "always_keep_top1_fresh_if_hetero": None,
                            "handoff_age": 0,
                        }
                    )
                    _, st_n2, _ = _execute_arm_on_shared_asset(
                        bundle, asset, arm_name="Smoke3-N2-flux2",
                        arm_spec={
                            "kind": "online_cond",
                            "selector_cfg": base_sel_f_full.to_dict(),
                            "flux2_noisy_skip_blocks": list(range(12, 20)),
                            "flux2_noisy_reuse_steps": [3],
                            "flux2_record_step": 2,
                            "flux2_noisy_skip_mode": "whole_block_when_no_active_refs",
                            "assert_noisy_skip_executed": True,
                        },
                        lpips_m=lpips_m, clip_m=clip_m, eval_id="smoke3_n2_flux2",
                    )
                    aa_n2 = st_n2.get("action_audit") or {}
                    nsa = st_n2.get("noisy_skip_audit") or {}
                    assert (
                        int(nsa.get("executed_block_skips", 0)) + int(nsa.get("executed_ffn_skips", 0)) > 0
                    ) and int(aa_n2.get("n_noisy_skipped_blocks", 0)) > 0, (
                        f"[flux2] Smoke 3 N2 compute skip == 0: nsa={nsa}, aa={aa_n2}"
                    )
                    s3_info["n2_flux2"] = {"action_audit": aa_n2, "noisy_skip_audit": nsa}
                else:
                    dc_smoke = DBCacheConfig(
                        fn_blocks=1, bn_blocks=0, max_warmup_steps=(2 if meta.n_steps == 8 else 4),
                        max_continuous_cached_steps=3,
                        residual_diff_threshold=(1.50 if meta.n_steps == 8 else 0.50),
                    )
                    _, st_cd, _ = _execute_arm_on_shared_asset(
                        bundle, asset, arm_name=f"Smoke3-N2-CacheDiT-{model}",
                        arm_spec={"kind": "online_cond", "selector_cfg": base_sel_n2.to_dict(), "n2_kind": "cachedit", "cachedit_cfg": dc_smoke.to_dict()},
                        lpips_m=lpips_m, clip_m=clip_m, eval_id=f"smoke3_n2_cd_{model}",
                    )
                    cd_stats = st_cd.get("cachedit_stats") or {}
                    cd_skips = int(cd_stats.get("skipped_calls", 0))
                    assert cd_skips > 0, (
                        f"[{model}] Smoke 3 N2 CacheDiT skipped_calls == 0: "
                        f"cachedit_stats={cd_stats}, online_decision={st_cd.get('online_decision')}"
                    )
                    _, st_tc, _ = _execute_arm_on_shared_asset(
                        bundle, asset, arm_name=f"Smoke3-N2-TeaCache-{model}",
                        arm_spec={
                            "kind": "online_cond",
                            "selector_cfg": base_sel_n2.to_dict(),
                            "n2_kind": "teacache",
                            "teacache_thresh": (1.50 if meta.n_steps == 8 else 0.45),
                        },
                        lpips_m=lpips_m, clip_m=clip_m, eval_id=f"smoke3_n2_tc_{model}",
                    )
                    tc_stats = st_tc.get("teacache_stats") or {}
                    tc_skips = int(tc_stats.get("skipped_calls", 0))
                    assert tc_skips > 0, (
                        f"[{model}] Smoke 3 N2 TeaCache skipped_calls == 0: "
                        f"teacache_stats={tc_stats}, online_decision={st_tc.get('online_decision')}"
                    )
                    s3_info["n2_cachedit_skipped_calls"] = cd_skips
                    s3_info["n2_teacache_skipped_calls"] = tc_skips

                # N3
                if model in ("qwen", "omnigen2"):
                    _, st_n3, _ = _execute_arm_on_shared_asset(
                        bundle, asset, arm_name=f"Smoke3-N3-LateCFG-{model}",
                        arm_spec={
                            "kind": "online_cond",
                            "selector_cfg": base_sel_n2.to_dict(),
                            "late_cfg": {"enabled": True, "last_k_steps": 4, "omnigen2_skip_mode": "img_uncond_only"},
                        },
                        lpips_m=lpips_m, clip_m=clip_m, eval_id=f"smoke3_n3_{model}",
                    )
                    aa_n3 = st_n3.get("action_audit") or {}
                    assert int(aa_n3.get("n_late_cfg_skipped_steps", 0)) > 0, f"[{model}] Smoke 3 N3 n_late_cfg_skipped_steps == 0: {aa_n3}"
                    s3_info["n3_late_cfg_skipped_steps"] = int(aa_n3["n_late_cfg_skipped_steps"])

                m_res["smoke3"] = {"passed": True, **s3_info}
                smoke_results[model] = m_res
                _release_shared_r0_asset(asset)
            finally:
                _close_model_bundle(bundle)

    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "mode": str(cfg.get("mode", "smoke")),
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "models": list(models),
        "smoke_results": smoke_results,
        "env": env_info,
    }
    md_lines = [
        f"# {shard_id}: H11 Expanded Scan Preflight Smoke",
        "",
        f"- **GPU**: `{gpu_idx}` | **Wall(s)**: `{wall_s:.2f}` | **Models**: `{list(models)}`",
        "",
        "```json",
        json.dumps(smoke_results, indent=2),
        "```",
    ]
    write_shard_outputs(out_dir, payload, "\n".join(md_lines) + "\n")
    return payload


# ---------------------------------------------------------------------------
# Stage 1: Cal12 Block A-D Scan (H11*_cal_scan)
# ---------------------------------------------------------------------------


def _run_c1_selector_recalibration(
    bundle: dict[str, Any],
    assets: list[dict[str, Any]],
    *,
    base_cfg: OnlineSelectorConfig,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    mode: str,
) -> tuple[OnlineSelectorConfig, dict[str, Any], list[dict[str, Any]]]:
    """Recalibrate ``(tau_reuse, tau_fallback, min_reuse_count, always_keep_top1_fresh_if_hetero)`` on Cal12."""
    model = bundle["model"]
    meta: _ModelMeta = bundle["meta"]
    h_cal = int(bundle["h_cal"])
    dev = bundle["dev"]
    s0 = int(base_cfg.reuse_start_cross)
    ps = int(base_cfg.probe_step)

    # Collect per-case probe scores & subset outcomes (Aging LPIPS)
    samples: list[dict[str, Any]] = []
    before_rows: list[dict[str, Any]] = []
    for asset in assets:
        k_refs = asset["k_refs"]
        probe_only_cfg = OnlineSelectorConfig(
            model=base_cfg.model, mode="cross", probe_step=ps, probe_layers=meta.probe_layers,
            tau_reuse=-1.0, tau_fallback=-1.0, qwen_fallback_mode="fresh",
            reuse_start_cross=s0, within_anchor_step=max(0, s0 - 1), handoff_age=h_cal,
        )
        sk_bank = asset["sketches"][ps]
        obs_p = make_gpu_observer(probe_only_cfg, [sk_bank], k_refs, dev)
        if model == "flux2":
            pr_st = run_flux2_request(
                bundle["rt"], images=asset["imgs"], image_hashes=asset["hashes"], prompt=asset["prompt"],
                height=asset["ch"], width=asset["cw"], num_inference_steps=meta.n_steps, seed=asset["seed"],
                use_c1_cache=True, c1_cache=asset["fe"], online_observer=obs_p,
            )
        elif model == "omnigen2":
            _, _, pr_st = bundle["rt"].generate(
                asset["imgs"], asset["prompt"], image_hashes=asset["hashes"],
                schedule=build_omnigen2_schedule("Native", k_refs, steps=meta.n_steps),
                num_inference_steps=meta.n_steps, frontend_cache=asset["fe"],
                use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs_p, seed=asset["seed"],
            )
        else:
            _, _, pr_st = bundle["rt"].generate(
                asset["imgs"], asset["prompt"], image_hashes=asset["hashes"],
                schedule=build_qwen_schedule("Native", k_refs, steps=meta.n_steps, branches=meta.branches),
                frontend_cache=asset["fe"], use_c1_cache=True, use_c2_vit_cache=True,
                online_observer=obs_p, seed=asset["seed"],
            )
        scores = {int(k): float(v) for k, v in pr_st["online_decision"]["per_ref_scores"].items()}
        dec_before = decide_per_ref_action(scores, base_cfg)
        before_rows.append(
            {
                "eval_id": f"{asset['case']['id']}_c1_before",
                "arm": "C1-Before",
                "per_ref_scores": scores,
                "fallback_mode": dec_before.fallback_mode,
                "fallback_reason": dec_before.fallback_reason,
            }
        )

        outcomes: dict[tuple[str, tuple[int, ...]], dict[str, float]] = {
            ("full_fresh", ()): {"lpips": 0.0, "e2e_speedup": 1.0, "mac_speedup": 1.0}
        }
        subsets: list[tuple[int, ...]] = [tuple(range(k_refs))]
        for leave_k in range(k_refs):
            sub = tuple(j for j in range(k_refs) if j != leave_k)
            if sub and sub not in subsets:
                subsets.append(sub)
        with _with_case_bank(bundle, asset, min_s0=s0):
            for sub in subsets:
                # Evaluate subset aging LPIPS using static schedule over those refs
                if model == "flux2":
                    reuse_steps = tuple(range(s0, meta.n_steps))
                    anc_w = max(0, s0 - 1)
                    within_steps = tuple(s for s in reuse_steps if h_cal > 0 and (s - anc_w) <= h_cal)
                    has_cross = any(s not in within_steps for s in reuse_steps)
                    pls = build_selective_flux2_plans(
                        asset["hashes"], sub, reuse_steps=reuse_steps,
                        mode=("cross" if has_cross else "within"), anchor_step=(None if has_cross else anc_w),
                    )
                    for p in pls.values():
                        if p.ref_idx in sub:
                            p.within_reuse_steps = tuple(within_steps)
                    res_s = run_flux2_request(
                        bundle["rt"], images=asset["imgs"], image_hashes=asset["hashes"], prompt=asset["prompt"],
                        height=asset["ch"], width=asset["cw"], num_inference_steps=meta.n_steps, seed=asset["seed"],
                        use_c1_cache=True, c1_cache=asset["fe"], plans=pls,
                        capture_within_step=(anc_w if within_steps else None),
                        supply_mode=("async_h2d_int8" if has_cross else "native"),
                        cross_bank=(asset["bank"] if has_cross else None), packed_int8=has_cross,
                    )
                    im_s, st_s = res_s["image"], res_s
                elif model == "omnigen2":
                    sc_s = build_aging_handoff_omnigen2_schedule(
                        f"C1-Sub-{sub}", k_refs, handoff_age_by_ref=[h_cal] * k_refs,
                        start_step=s0, within_anchor_step=max(0, s0 - 1), steps=meta.n_steps,
                    )
                    # Restrict to sub
                    acts = [[list(r) for r in sr] for sr in sc_s.actions]
                    origs = [[list(r) for r in sr] for sr in sc_s.origins]
                    for st_i in range(meta.n_steps):
                        for br_i in range(meta.branches):
                            for rk in range(k_refs):
                                if rk not in sub:
                                    acts[st_i][br_i][rk] = "fresh"
                                    origs[st_i][br_i][rk] = None
                    from .qwen_runtime import ArmSchedule as _OmniArmSchedule

                    sc_sub = _OmniArmSchedule(
                        name=sc_s.name, steps=sc_s.steps, branches=sc_s.branches, n_refs=k_refs,
                        actions=tuple(tuple(tuple(r) for r in sr) for sr in acts),
                        origins=tuple(tuple(tuple(r) for r in sr) for sr in origs),
                        bank_source=sc_s.bank_source,
                    )
                    has_c = len(sc_sub.cross_calls_needed()) > 0
                    im_s, _, st_s = bundle["rt"].generate(
                        asset["imgs"], asset["prompt"], image_hashes=asset["hashes"], schedule=sc_sub,
                        num_inference_steps=meta.n_steps, supply_mode=("async_h2d_int8" if has_c else "native"),
                        cross_bank=(asset["bank"] if has_c else None), packed_int8=has_c,
                        frontend_cache=asset["fe"], use_c1_cache=True, use_c2_vit_cache=True, seed=asset["seed"],
                    )
                else:
                    sc_s = build_aging_handoff_qwen_schedule(
                        f"C1-Sub-{sub}", k_refs, handoff_age_by_ref=[h_cal] * k_refs,
                        start_step=s0, within_anchor_step=max(0, s0 - 1), steps=meta.n_steps, branches=meta.branches,
                    )
                    acts = [[list(r) for r in sr] for sr in sc_s.actions]
                    origs = [[list(r) for r in sr] for sr in sc_s.origins]
                    for st_i in range(meta.n_steps):
                        for br_i in range(meta.branches):
                            for rk in range(k_refs):
                                if rk not in sub:
                                    acts[st_i][br_i][rk] = "fresh"
                                    origs[st_i][br_i][rk] = None
                    from .qwen_runtime import ArmSchedule as _QwenArmSchedule

                    sc_sub = _QwenArmSchedule(
                        name=sc_s.name, steps=sc_s.steps, branches=sc_s.branches, n_refs=k_refs,
                        actions=tuple(tuple(tuple(r) for r in sr) for sr in acts),
                        origins=tuple(tuple(tuple(r) for r in sr) for sr in origs),
                        bank_source=sc_s.bank_source,
                    )
                    has_c = len(sc_sub.cross_calls_needed()) > 0
                    im_s, _, st_s = bundle["rt"].generate(
                        asset["imgs"], asset["prompt"], image_hashes=asset["hashes"], schedule=sc_sub,
                        supply_mode=("async_h2d_int8" if has_c else "native"),
                        cross_bank=(asset["bank"] if has_c else None), packed_int8=has_c,
                        frontend_cache=asset["fe"], use_c1_cache=True, use_c2_vit_cache=True, seed=asset["seed"],
                    )
                assert im_s is not None
                qm = compute_image_metrics(asset["nat_im"], im_s, lpips_metric=lpips_m)
                outcomes[("reuse", tuple(sorted(sub)))] = {
                    "lpips": float(qm["lpips"] or 0.0),
                    "e2e_speedup": float(asset["nat_tot"]) / max(1e-6, float(st_s["timings"]["total_request_s"])),
                    "mac_speedup": float(st_s.get("theoretical_macs_speedup", 1.0)),
                }
                clean_cuda(dev)

            if base_cfg.qwen_fallback_mode == "late25" and model != "flux2":
                l25_s = 22 if meta.n_steps == 28 else max(ps + 1, (3 * meta.n_steps) // 4)
                if l25_s > s0 and l25_s < meta.n_steps:
                    if model == "omnigen2":
                        sc_l25 = build_aging_handoff_omnigen2_schedule(
                            "C1-Late25", k_refs, handoff_age_by_ref=[h_cal] * k_refs,
                            start_step=l25_s, within_anchor_step=max(0, l25_s - 1), steps=meta.n_steps,
                        )
                        has_c_l25 = len(sc_l25.cross_calls_needed()) > 0
                        im_l25, _, st_l25 = bundle["rt"].generate(
                            asset["imgs"], asset["prompt"], image_hashes=asset["hashes"], schedule=sc_l25,
                            num_inference_steps=meta.n_steps, supply_mode=("async_h2d_int8" if has_c_l25 else "native"),
                            cross_bank=(asset["bank"] if has_c_l25 else None), packed_int8=has_c_l25,
                            frontend_cache=asset["fe"], use_c1_cache=True, use_c2_vit_cache=True, seed=asset["seed"],
                        )
                    else:
                        sc_l25 = build_aging_handoff_qwen_schedule(
                            "C1-Late25", k_refs, handoff_age_by_ref=[h_cal] * k_refs,
                            start_step=l25_s, within_anchor_step=max(0, l25_s - 1), steps=meta.n_steps, branches=meta.branches,
                        )
                        has_c_l25 = len(sc_l25.cross_calls_needed()) > 0
                        im_l25, _, st_l25 = bundle["rt"].generate(
                            asset["imgs"], asset["prompt"], image_hashes=asset["hashes"], schedule=sc_l25,
                            supply_mode=("async_h2d_int8" if has_c_l25 else "native"),
                            cross_bank=(asset["bank"] if has_c_l25 else None), packed_int8=has_c_l25,
                            frontend_cache=asset["fe"], use_c1_cache=True, use_c2_vit_cache=True, seed=asset["seed"],
                        )
                    assert im_l25 is not None
                    qm_l25 = compute_image_metrics(asset["nat_im"], im_l25, lpips_metric=lpips_m)
                    outcomes[("late25", ())] = {
                        "lpips": float(qm_l25["lpips"] or 0.0),
                        "e2e_speedup": float(asset["nat_tot"]) / max(1e-6, float(st_l25["timings"]["total_request_s"])),
                        "mac_speedup": float(st_l25.get("theoretical_macs_speedup", 1.0)),
                    }
                    clean_cuda(dev)
        samples.append({"scores": scores, "outcomes": outcomes})

    # Grid search over (tau_reuse, tau_fallback, min_reuse_count, always_keep_top1_fresh_if_hetero)
    raw_grid = list(selector_search_grid(base_cfg.model, mode="cross"))
    all_scores = sorted(float(v) for smp in samples for v in smp["scores"].values())
    if all_scores:
        def _q(p: float) -> float:
            return float(all_scores[min(len(all_scores) - 1, max(0, int(round(p * (len(all_scores) - 1)))))])

        for tr in sorted({round(_q(0.35) * 1.02, 4), round(_q(0.55) * 1.02, 4), round(_q(0.75) * 1.02, 4)}):
            for tf in sorted({round(_q(0.75) * 1.05, 4), round(max(all_scores) * 1.05, 4), 1.20}):
                if tf >= tr:
                    for hr in (None, 1.20):
                        raw_grid.append({"tau_reuse": tr, "tau_fallback": tf, "always_keep_top1_fresh_if_hetero": hr})

    proxy_scored: list[tuple[tuple[Any, ...], OnlineSelectorConfig, list[dict[str, Any]]]] = []
    min_rc_cands = (1, 2) if (mode != "smoke" and all(len(s["scores"]) >= 2 for s in samples)) else (1,)
    for cand in raw_grid:
        for min_rc in min_rc_cands:
            cfg_c = OnlineSelectorConfig(
                model=base_cfg.model,
                mode="cross",
                probe_step=ps,
                probe_layers=meta.probe_layers,
                tau_reuse=float(cand["tau_reuse"]),
                tau_fallback=float(cand["tau_fallback"]),
                min_reuse_count=int(min_rc),
                always_keep_top1_fresh_if_hetero=cand["always_keep_top1_fresh_if_hetero"],
                qwen_fallback_mode=base_cfg.qwen_fallback_mode,
                reuse_start_cross=s0,
                within_anchor_step=max(0, s0 - 1),
                handoff_age=h_cal,
            )
            lps, spds, fb_n = [], [], 0
            cand_rows: list[dict[str, Any]] = []
            for idx_s, smp in enumerate(samples):
                dec = decide_per_ref_action(smp["scores"], cfg_c)
                if dec.fallback_mode != "none":
                    fb_n += 1
                if dec.fallback_mode == "full_fresh":
                    rkey: tuple[str, tuple[int, ...]] = ("full_fresh", ())
                elif dec.fallback_mode == "late25":
                    rkey = ("late25", ()) if ("late25", ()) in smp["outcomes"] else ("full_fresh", ())
                else:
                    rkey = ("reuse", tuple(sorted(dec.reuse_refs)))
                    if rkey not in smp["outcomes"]:
                        rkey = ("reuse", (min(smp["scores"], key=lambda k: smp["scores"][k]),))
                        if rkey not in smp["outcomes"]:
                            rkey = ("full_fresh", ())
                outc = smp["outcomes"][rkey]
                lps.append(float(outc["lpips"]))
                spds.append(float(outc["e2e_speedup"]))
                cand_rows.append(
                    {
                        "eval_id": f"{assets[idx_s]['case']['id']}_c1_after",
                        "arm": "C1-Recalibrated",
                        "per_ref_scores": smp["scores"],
                        "fallback_mode": dec.fallback_mode,
                        "fallback_reason": dec.fallback_reason,
                    }
                )
            mean_lp = float(statistics.mean(lps))
            pass_05 = sum(1 for v in lps if v <= 0.050) / max(1, len(lps))
            mean_spd = float(statistics.mean(spds))
            fb_rate = fb_n / max(1, len(samples))
            feasible = 1 if (mean_lp <= 0.045 and pass_05 >= 0.80 and fb_rate < 0.70) else 0
            rank = (feasible, round(pass_05, 4), round(mean_spd, 3), -mean_lp, -fb_rate)
            proxy_scored.append((rank, cfg_c, cand_rows))

    proxy_scored.sort(key=lambda t: t[0], reverse=True)
    # Deduplicate distinct selector configs, keeping top-K proxy candidates + base_cfg for live Online confirmation
    top_k = 1 if mode == "smoke" else 3
    live_cands: list[tuple[str, OnlineSelectorConfig, list[dict[str, Any]]]] = []
    seen_cfg_sigs: set[str] = set()
    for p_rank, p_cfg, p_rows in proxy_scored:
        sig = json.dumps(p_cfg.to_dict(), sort_keys=True)
        if sig in seen_cfg_sigs:
            continue
        seen_cfg_sigs.add(sig)
        live_cands.append((f"C1-ProxyTop{len(live_cands) + 1}", p_cfg, p_rows))
        if len(live_cands) >= top_k:
            break
    base_sig = json.dumps(base_cfg.to_dict(), sort_keys=True)
    if base_sig not in seen_cfg_sigs:
        live_cands.append(("C1-BaseCfg", base_cfg, before_rows))

    # Execute top proxy candidates LIVE with real Online inference on Cal12 (case-outer for streaming banks)
    c_eval_rows_by_lbl: dict[str, list[dict[str, Any]]] = {c_lbl: [] for c_lbl, _, _ in live_cands}
    for asset in assets:
        with _with_case_bank(bundle, asset, min_s0=s0):
            for c_lbl, c_cfg, _ in live_cands:
                spec_c = {"kind": "online_cond", "selector_cfg": c_cfg.to_dict()}
                _, _, row = _execute_arm_on_shared_asset(
                    bundle, asset, arm_name=c_lbl, arm_spec=spec_c,
                    lpips_m=lpips_m, clip_m=clip_m, eval_id=f"{asset['case']['id']}_{c_lbl}",
                )
                row.update({"block": "C", "s0": s0, "probe_step": ps, "handoff_age": h_cal, "refresh_steps": [], "c1_eval_stage": "live_online_cal12"})
                c_eval_rows_by_lbl[c_lbl].append(row)

    live_results: list[dict[str, Any]] = []
    best_live_rank: Any = None
    best_cfg = base_cfg
    best_after_rows: list[dict[str, Any]] = []
    best_eval_rows: list[dict[str, Any]] = []
    for c_lbl, c_cfg, _ in live_cands:
        c_eval_rows = c_eval_rows_by_lbl[c_lbl]
        l_lps = [float(r["lpips"]) for r in c_eval_rows if r.get("lpips") is not None]
        l_spds = [float(r["e2e_speedup"]) for r in c_eval_rows if r.get("e2e_speedup") is not None]
        l_fb = sum(1 for r in c_eval_rows if r.get("fallback_mode") in ("late25", "full_fresh")) / max(1, len(c_eval_rows))
        l_mean_lp = float(statistics.mean(l_lps)) if l_lps else 9.9
        l_mean_spd = float(statistics.mean(l_spds)) if l_spds else 1.0
        l_pass05 = sum(1 for v in l_lps if v <= 0.050) / max(1, len(l_lps))
        l_feas = 1 if (l_mean_lp <= 0.045 and l_pass05 >= 0.80 and l_fb < 0.70) else 0
        l_rank = (l_feas, round(l_pass05, 4), round(l_mean_spd, 3), -l_mean_lp, -l_fb)
        live_results.append(
            {
                "label": c_lbl,
                "selector_cfg": c_cfg.to_dict(),
                "mean_lpips": round(l_mean_lp, 4),
                "pass_05": round(l_pass05, 4),
                "mean_e2e_speedup": round(l_mean_spd, 4),
                "fallback_rate": round(l_fb, 4),
            }
        )
        if best_live_rank is None or l_rank > best_live_rank:
            best_live_rank = l_rank
            best_cfg = c_cfg
            best_after_rows = c_eval_rows
            best_eval_rows = c_eval_rows

    eval_rows: list[dict[str, Any]] = []
    for r in best_eval_rows:
        r_copy = dict(r)
        r_copy["arm"] = "C1-Recalibrated"
        r_copy["c1_selected_from"] = "live_online_cal12"
        eval_rows.append(r_copy)

    diag_before = diagnose_fallback_reasons_from_rows(before_rows, base_cfg)
    diag_after = diagnose_fallback_reasons_from_rows(best_after_rows, best_cfg)

    c1_info = {
        "evaluation_mode": "proxy_then_live_online_cal12",
        "before_cfg": base_cfg.to_dict(),
        "after_cfg": best_cfg.to_dict(),
        "proxy_top3": [{"label": lbl, "selector_cfg": cf.to_dict()} for lbl, cf, _ in live_cands],
        "live_confirmed_candidates": live_results,
        "fallback_diag_before": {"fallback_rows": diag_before["fallback_rows"], "by_reason": diag_before["by_reason"]},
        "fallback_diag_after": {"fallback_rows": diag_after["fallback_rows"], "by_reason": diag_after["by_reason"]},
    }
    return best_cfg, c1_info, eval_rows


def _run_h11_cal_scan(cfg: dict[str, Any], *, model: str) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", f"H11_{model}_cal_scan"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    blocks = parse_h11_blocks(cfg.get("h11_blocks"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        qwen_lightning_lora_override=cfg.get("qwen_lightning_lora"),
        flux2_override=cfg.get("flux2_model"),
        omnigen2_override=cfg.get("omnigen2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    mp, lp, skip_res = _check_model_skip_or_path(model, cfg, shard_id, out_dir, env_info)
    if skip_res is not None:
        return skip_res
    assert mp is not None

    cal_all = load_multiref_bundle("multiref_cal12")["cases"]
    cal_cases = _select_stratified_cal_cases(cal_all, mode=mode, n_formal=2) if mode == "smoke" else list(cal_all)
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    all_rows: list[dict[str, Any]] = []
    block_meta: dict[str, Any] = {"blocks": list(blocks)}

    with GpuLease(gpu_idx, out_dir) as lease:
        bundle = _load_model_bundle(
            model, mp, lp, device=lease.torch_device, cfg=cfg, out_dir=out_dir,
            lpips_m=lpips_m, cal_cases_for_h=cal_cases, mode=mode,
        )
        meta: _ModelMeta = bundle["meta"]
        h_cal = int(bundle["h_cal"])
        active_cross_cfg: OnlineSelectorConfig = bundle["cross_cfg"]
        streaming_banks = model in ("qwen", "omnigen2", "qwen_lightning8")

        # Cache identical OnlineEarlyCond evaluations by config signature to prevent redundant runs
        eval_cache_by_cfg: dict[str, dict[str, dict[str, Any]]] = {}

        def _spec_start_step(spec: dict[str, Any]) -> int:
            if spec.get("kind") == "static_cond":
                return int(spec["s0"])
            sc = spec.get("selector_cfg") or {}
            st = int(sc.get("reuse_start_cross", meta.base_s0))
            ts = sc.get("tiered_start_steps")
            if ts:
                st = min(st, min(int(x) for x in ts))
            return st

        def _eval_arm_all_cases(
            arm_name: str,
            spec: dict[str, Any],
            *,
            block: str,
            extra_cols: dict[str, Any],
            target_assets: list[dict[str, Any]] | None = None,
            sensitivity: dict[tuple[int, int, int], float] | None = None,
        ) -> list[dict[str, Any]]:
            use_assets = target_assets if target_assets is not None else shared_assets
            cfg_sig = json.dumps(spec, sort_keys=True) if (target_assets is None and sensitivity is None) else None
            out_arm: list[dict[str, Any]] = []
            if cfg_sig is not None and cfg_sig in eval_cache_by_cfg:
                cached_map = eval_cache_by_cfg[cfg_sig]
                for ast in use_assets:
                    cid = str(ast["case"]["id"])
                    copied = dict(cached_map[cid])
                    copied["arm"] = arm_name
                    copied["block"] = block
                    copied.update(extra_cols)
                    all_rows.append(copied)
                    out_arm.append(copied)
                return out_arm

            per_case_map: dict[str, dict[str, Any]] = {}
            min_s0_arm = _spec_start_step(spec)
            for ast in use_assets:
                cid = str(ast["case"]["id"])
                with _with_case_bank(bundle, ast, min_s0=min_s0_arm):
                    _, _, row = _execute_arm_on_shared_asset(
                        bundle, ast, arm_name=arm_name, arm_spec=spec, sensitivity=sensitivity,
                        lpips_m=lpips_m, clip_m=clip_m, eval_id=f"{cid}_{arm_name}",
                    )
                row["block"] = block
                row.update(extra_cols)
                all_rows.append(row)
                out_arm.append(row)
                per_case_map[cid] = row
            if cfg_sig is not None:
                eval_cache_by_cfg[cfg_sig] = per_case_map
            return out_arm

        def _eval_arm_batch(
            batch_specs: list[tuple[str, dict[str, Any], str, dict[str, Any], dict[tuple[int, int, int], float] | None]],
            *,
            min_s0: int,
            target_assets: list[dict[str, Any]] | None = None,
            only_case_ids_by_arm: dict[str, set[str]] | None = None,
        ) -> dict[str, list[dict[str, Any]]]:
            out_by_arm: dict[str, list[dict[str, Any]]] = {nm: [] for nm, *_ in batch_specs}
            if not batch_specs:
                return out_by_arm
            use_assets = target_assets if target_assets is not None else shared_assets
            if not streaming_banks:
                for nm, sp, blk, ex, sens in batch_specs:
                    sub_ids = only_case_ids_by_arm.get(nm) if only_case_ids_by_arm is not None else None
                    t_asts = [a for a in use_assets if str(a["case"]["id"]) in sub_ids] if sub_ids is not None else target_assets
                    out_by_arm[nm] = _eval_arm_all_cases(nm, sp, block=blk, extra_cols=ex, target_assets=t_asts, sensitivity=sens)
                return out_by_arm

            per_arm_cfg_sig: dict[str, str | None] = {}
            per_arm_cache_map: dict[str, dict[str, dict[str, Any]]] = {}
            for nm, sp, _blk, _ex, sens in batch_specs:
                sub_ids = only_case_ids_by_arm.get(nm) if only_case_ids_by_arm is not None else None
                sig = json.dumps(sp, sort_keys=True) if (target_assets is None and sens is None and sub_ids is None) else None
                per_arm_cfg_sig[nm] = sig
                if sig is not None and sig not in eval_cache_by_cfg:
                    per_arm_cache_map[nm] = {}

            for ast in use_assets:
                cid = str(ast["case"]["id"])
                need_live = False
                for nm, _sp, _blk, _ex, _sens in batch_specs:
                    sub_ids = only_case_ids_by_arm.get(nm) if only_case_ids_by_arm is not None else None
                    if sub_ids is not None and cid not in sub_ids:
                        continue
                    sig = per_arm_cfg_sig[nm]
                    if sig is None or sig not in eval_cache_by_cfg or cid not in eval_cache_by_cfg[sig]:
                        need_live = True
                        break

                def _run_batch_on_asset() -> None:
                    for nm, sp, blk, ex, sens in batch_specs:
                        sub_ids = only_case_ids_by_arm.get(nm) if only_case_ids_by_arm is not None else None
                        if sub_ids is not None and cid not in sub_ids:
                            continue
                        sig = per_arm_cfg_sig[nm]
                        if sig is not None and sig in eval_cache_by_cfg and cid in eval_cache_by_cfg[sig]:
                            copied = dict(eval_cache_by_cfg[sig][cid])
                            copied["arm"] = nm
                            copied["block"] = blk
                            copied.update(ex)
                            all_rows.append(copied)
                            out_by_arm[nm].append(copied)
                            continue
                        _, _, row = _execute_arm_on_shared_asset(
                            bundle, ast, arm_name=nm, arm_spec=sp, sensitivity=sens,
                            lpips_m=lpips_m, clip_m=clip_m, eval_id=f"{cid}_{nm}",
                        )
                        row["block"] = blk
                        row.update(ex)
                        all_rows.append(row)
                        out_by_arm[nm].append(row)
                        if sig is not None and nm in per_arm_cache_map:
                            per_arm_cache_map[nm][cid] = row

                if need_live:
                    with _with_case_bank(bundle, ast, min_s0=min_s0):
                        _run_batch_on_asset()
                else:
                    _run_batch_on_asset()

            for nm, _sp, _blk, _ex, _sens in batch_specs:
                sig = per_arm_cfg_sig[nm]
                if sig is not None and nm in per_arm_cache_map and len(per_arm_cache_map[nm]) == len(use_assets):
                    eval_cache_by_cfg[sig] = per_arm_cache_map[nm]
            return out_by_arm

        def _build_block_a_batch() -> list[tuple[str, dict[str, Any], str, dict[str, Any], dict[tuple[int, int, int], float] | None]]:
            a_batch_out: list[tuple[str, dict[str, Any], str, dict[str, Any], dict[tuple[int, int, int], float] | None]] = []
            if model == "flux2":
                for aname, aspec, s0_v, ps_v in (
                    ("StaticEarlyCond-s1", {"kind": "static_cond", "s0": 1, "handoff_age": h_cal}, 1, 0),
                    (
                        "Online-Probe0-s1",
                        {
                            "kind": "online_cond",
                            "selector_cfg": OnlineSelectorConfig.from_dict(
                                {**active_cross_cfg.to_dict(), "probe_step": 0, "reuse_start_cross": 1, "within_anchor_step": 0, "handoff_age": h_cal}
                            ).to_dict(),
                        },
                        1,
                        0,
                    ),
                    (
                        "Online-Base50-s2",
                        {
                            "kind": "online_cond",
                            "selector_cfg": OnlineSelectorConfig.from_dict(
                                {**active_cross_cfg.to_dict(), "probe_step": 1, "reuse_start_cross": 2, "within_anchor_step": 1, "handoff_age": h_cal}
                            ).to_dict(),
                        },
                        2,
                        1,
                    ),
                ):
                    a_batch_out.append((aname, aspec, "A", {"s0": s0_v, "probe_step": ps_v, "handoff_age": h_cal, "refresh_steps": []}, None))
            else:
                for s0_v in meta.early_s0s:
                    ps_v = _probe_step_for_s0(model, s0_v)
                    st_spec = {"kind": "static_cond", "s0": s0_v, "handoff_age": h_cal}
                    a_batch_out.append((f"StaticEarlyCond-s{s0_v}", st_spec, "A", {"s0": s0_v, "probe_step": ps_v, "handoff_age": h_cal, "refresh_steps": []}, None))
                    sel_s0 = OnlineSelectorConfig.from_dict(
                        {
                            **active_cross_cfg.to_dict(),
                            "probe_step": ps_v,
                            "reuse_start_cross": s0_v,
                            "within_anchor_step": max(0, s0_v - 1),
                            "handoff_age": h_cal,
                        }
                    )
                    a_batch_out.append((f"OnlineEarlyCond-s{s0_v}", {"kind": "online_cond", "selector_cfg": sel_s0.to_dict()}, "A", {"s0": s0_v, "probe_step": ps_v, "handoff_age": h_cal, "refresh_steps": []}, None))
            return a_batch_out

        # Shared-resource prepass: stream 1 R0 bank at a time on multi-step models to avoid pinned host RAM OOM
        shared_assets: list[dict[str, Any]] = []
        block_a_rows: list[dict[str, Any]] = []
        block_a_prepass_done = False
        if streaming_banks and model != "qwen_lightning8" and "A" in blocks:
            a_batch = _build_block_a_batch()
            prepass_cache: dict[str, dict[str, dict[str, Any]]] = {
                json.dumps(sp, sort_keys=True): {} for _nm, sp, _blk, _ex, _sens in a_batch
            }
            for c in cal_cases:
                ast = _capture_shared_r0_asset(
                    bundle, c, prompt_r1=str(c["s1_prompt"]), seed_r1=1, clip_m=clip_m,
                    need_probe_steps=meta.valid_probe_steps, capture_bank=True,
                )
                cid = str(ast["case"]["id"])
                try:
                    for nm, sp, blk, ex, sens in a_batch:
                        _, _, row = _execute_arm_on_shared_asset(
                            bundle, ast, arm_name=nm, arm_spec=sp, sensitivity=sens,
                            lpips_m=lpips_m, clip_m=clip_m, eval_id=f"{cid}_{nm}",
                        )
                        row["block"] = blk
                        row.update(ex)
                        all_rows.append(row)
                        block_a_rows.append(row)
                        prepass_cache[json.dumps(sp, sort_keys=True)][cid] = row
                finally:
                    bk_tmp = ast.get("bank")
                    if bk_tmp is not None and hasattr(bk_tmp, "clear"):
                        bk_tmp.clear()
                    ast["bank"] = None
                    gc.collect()
                    clean_cuda(bundle["dev"])
                shared_assets.append(ast)
            for sig, cmap in prepass_cache.items():
                if len(cmap) == len(shared_assets):
                    eval_cache_by_cfg[sig] = cmap
            block_a_prepass_done = True
        else:
            for c in cal_cases:
                shared_assets.append(
                    _capture_shared_r0_asset(
                        bundle, c, prompt_r1=str(c["s1_prompt"]), seed_r1=1, clip_m=clip_m,
                        need_probe_steps=meta.valid_probe_steps, capture_bank=(not streaming_banks),
                    )
                )

        try:
            # Lightning-8: run C1 selector recalibration FIRST if "C" in blocks so FB=83.3% doesn't mask s0
            c1_already_ran = False
            if model == "qwen_lightning8" and "C" in blocks:
                base_c1 = OnlineSelectorConfig.from_dict(
                    {**active_cross_cfg.to_dict(), "reuse_start_cross": meta.base_s0, "probe_step": meta.default_probe_step, "handoff_age": h_cal}
                )
                active_cross_cfg, c1_info, c1_rows = _run_c1_selector_recalibration(
                    bundle, shared_assets, base_cfg=base_c1, lpips_m=lpips_m, clip_m=clip_m, mode=mode
                )
                all_rows.extend(c1_rows)
                block_meta["C1"] = c1_info
                c1_already_ran = True

            # ---------------- Block A ----------------
            if "A" in blocks and not block_a_prepass_done:
                a_batch = _build_block_a_batch()
                a_res = _eval_arm_batch(a_batch, min_s0=min(meta.early_s0s))
                for nm, *_ in a_batch:
                    block_a_rows.extend(a_res[nm])

            anchors_b = select_block_b_anchors(block_a_rows, base_s0=meta.base_s0, valid_early_s0s=meta.early_s0s)
            block_meta["block_b_anchors"] = list(anchors_b)

            # ---------------- Block B ----------------
            if "B" in blocks:
                b_batch: list[tuple[str, dict[str, Any], str, dict[str, Any], dict[tuple[int, int, int], float] | None]] = []
                if model == "flux2":
                    for s0_v in (1, 2):
                        ps_v = _probe_step_for_s0(model, s0_v)
                        for h_v in (0, 1, 2):
                            sel_b = OnlineSelectorConfig.from_dict(
                                {
                                    **active_cross_cfg.to_dict(),
                                    "probe_step": ps_v,
                                    "reuse_start_cross": s0_v,
                                    "within_anchor_step": max(0, s0_v - 1),
                                    "handoff_age": h_v,
                                }
                            )
                            b_batch.append(
                                (f"BlockB-s{s0_v}-h{h_v}", {"kind": "online_cond", "selector_cfg": sel_b.to_dict()}, "B", {"s0": s0_v, "probe_step": ps_v, "handoff_age": h_v, "refresh_steps": []}, None)
                            )
                elif model == "qwen_lightning8":
                    for s0_v in (3, 4):
                        ps_v = _probe_step_for_s0(model, s0_v)
                        for ref in ((), (5,)):
                            ref_lbl = "0R" if not ref else f"1R{'_'.join(str(x) for x in ref)}"
                            for h_v in (1, 2, 3):
                                sel_b = OnlineSelectorConfig.from_dict(
                                    {
                                        **active_cross_cfg.to_dict(),
                                        "probe_step": ps_v,
                                        "reuse_start_cross": s0_v,
                                        "within_anchor_step": max(0, s0_v - 1),
                                        "handoff_age": h_v,
                                        "refresh_steps": list(ref),
                                    }
                                )
                                b_batch.append(
                                    (f"BlockB-s{s0_v}-{ref_lbl}-h{h_v}", {"kind": "online_cond", "selector_cfg": sel_b.to_dict()}, "B", {"s0": s0_v, "probe_step": ps_v, "handoff_age": h_v, "refresh_steps": list(ref)}, None)
                                )
                        # Static SparseEdit-style control (fixed early freeze + 1 mid-refresh)
                        r_mid_static = 16
                        if r_mid_static > s0_v and r_mid_static < meta.n_steps:
                            b_batch.append(
                                (
                                    f"B-Static-s{s0_v}-R{r_mid_static}-h{h_cal}",
                                    {"kind": "static_cond", "s0": s0_v, "handoff_age": h_cal, "refresh_steps": [r_mid_static]},
                                    "B",
                                    {"s0": s0_v, "probe_step": ps_v, "handoff_age": h_cal, "refresh_steps": [r_mid_static]},
                                    None,
                                )
                            )
                else:
                    # Qwen / OmniGen2: 3 anchors x refresh in ((), (16,), (18,)) x clamped {h_cal-2, h_cal, h_cal+2} + 2 per-ref h_k tiers
                    unique_anchors = list(dict.fromkeys(anchors_b))
                    for s0_v in unique_anchors:
                        ps_v = _probe_step_for_s0(model, s0_v)
                        max_h_s0 = max(0, meta.n_steps - s0_v)
                        h_grid = clamp_h_grid((h_cal - 2, h_cal, h_cal + 2), min_h=0, max_h=max_h_s0)
                        for ref in ((), (16,), (18,)):
                            ref_lbl = "0R" if not ref else f"1R{ref[0]}"
                            for h_v in h_grid:
                                sel_b = OnlineSelectorConfig.from_dict(
                                    {
                                        **active_cross_cfg.to_dict(),
                                        "probe_step": ps_v,
                                        "reuse_start_cross": s0_v,
                                        "within_anchor_step": max(0, s0_v - 1),
                                        "handoff_age": h_v,
                                        "refresh_steps": list(ref),
                                    }
                                )
                                b_batch.append(
                                    (f"BlockB-s{s0_v}-{ref_lbl}-h{h_v}", {"kind": "online_cond", "selector_cfg": sel_b.to_dict()}, "B", {"s0": s0_v, "probe_step": ps_v, "handoff_age": h_v, "refresh_steps": list(ref)}, None)
                                )
                        # Static SparseEdit-style control (fixed early freeze + 1 mid-refresh)
                        r_mid_static = 16
                        if r_mid_static > s0_v and r_mid_static < meta.n_steps:
                            b_batch.append(
                                (
                                    f"B-Static-s{s0_v}-R{r_mid_static}-h{h_cal}",
                                    {"kind": "static_cond", "s0": s0_v, "handoff_age": h_cal, "refresh_steps": [r_mid_static]},
                                    "B",
                                    {"s0": s0_v, "probe_step": ps_v, "handoff_age": h_cal, "refresh_steps": [r_mid_static]},
                                    None,
                                )
                            )
                        # Pre-registered 3-tier & 2-tier per-ref h_k tuples
                        tier3 = (max(0, h_cal - 2), h_cal, min(max_h_s0, h_cal + 2))
                        tier2 = (h_cal, max(0, h_cal - 2))
                        for t_lbl, tier_t in (("3tier", tier3), ("2tier", tier2)):
                            sel_t = OnlineSelectorConfig.from_dict(
                                {
                                    **active_cross_cfg.to_dict(),
                                    "probe_step": ps_v,
                                    "reuse_start_cross": s0_v,
                                    "within_anchor_step": max(0, s0_v - 1),
                                    "handoff_age": h_cal,
                                    "handoff_age_by_tier": list(tier_t),
                                }
                            )
                            b_batch.append(
                                (
                                    f"BlockB-s{s0_v}-0R-hk_{t_lbl}",
                                    {"kind": "online_cond", "selector_cfg": sel_t.to_dict()},
                                    "B",
                                    {"s0": s0_v, "probe_step": ps_v, "handoff_age": h_cal, "handoff_age_by_tier": list(tier_t), "refresh_steps": []},
                                    None,
                                )
                            )
                if b_batch:
                    min_b_s0 = min(_spec_start_step(sp) for _nm, sp, _blk, _ex, _sens in b_batch)
                    _eval_arm_batch(b_batch, min_s0=min_b_s0)

            # ---------------- Block C ----------------
            if "C" in blocks:
                if not c1_already_ran:
                    base_c1 = OnlineSelectorConfig.from_dict(
                        {**active_cross_cfg.to_dict(), "reuse_start_cross": meta.base_s0, "probe_step": meta.default_probe_step, "handoff_age": h_cal}
                    )
                    active_cross_cfg, c1_info, c1_rows = _run_c1_selector_recalibration(
                        bundle, shared_assets, base_cfg=base_c1, lpips_m=lpips_m, clip_m=clip_m, mode=mode
                    )
                    all_rows.extend(c1_rows)
                    block_meta["C1"] = c1_info

                # C2: 2 pre-registered tiered_start_steps rules (early_s0, base_s0) with tier_low_ratio in (0.5, 0.7)
                early_c2 = anchors_b[0] if anchors_b[0] < meta.base_s0 else meta.early_s0s[0]
                ps_c2 = _probe_step_for_s0(model, early_c2)
                c2_batch: list[tuple[str, dict[str, Any], str, dict[str, Any], dict[tuple[int, int, int], float] | None]] = []
                for ratio in (0.5, 0.7):
                    sel_c2 = OnlineSelectorConfig.from_dict(
                        {
                            **active_cross_cfg.to_dict(),
                            "probe_step": ps_c2,
                            "reuse_start_cross": early_c2,
                            "within_anchor_step": max(0, early_c2 - 1),
                            "handoff_age": h_cal,
                            "tiered_start_steps": [early_c2, meta.base_s0],
                            "tier_low_ratio": ratio,
                        }
                    )
                    c2_batch.append(
                        (
                            f"C2-Tiered-s{early_c2}_{meta.base_s0}-r{ratio}",
                            {"kind": "online_cond", "selector_cfg": sel_c2.to_dict()},
                            "C",
                            {
                                "s0": early_c2,
                                "probe_step": ps_c2,
                                "handoff_age": h_cal,
                                "tiered_start_steps": [early_c2, meta.base_s0],
                                "tier_low_ratio": ratio,
                                "refresh_steps": [],
                            },
                            None,
                        )
                    )
                _eval_arm_batch(c2_batch, min_s0=early_c2)

                # C3: Fixed identical OnlineDecision comparing anchor_step_stride=1 vs 2 on selected early-start schedule
                c3_s0 = anchors_b[0]
                c3_ps = _probe_step_for_s0(model, c3_s0)
                c3_base_dict = {
                    **active_cross_cfg.to_dict(),
                    "probe_step": c3_ps,
                    "reuse_start_cross": c3_s0,
                    "within_anchor_step": max(0, c3_s0 - 1),
                    "handoff_age": h_cal,
                }
                c3_cfg1 = OnlineSelectorConfig.from_dict({**c3_base_dict, "anchor_step_stride": 1})
                c3_cfg2 = OnlineSelectorConfig.from_dict({**c3_base_dict, "anchor_step_stride": 2})
                c3_logs: list[dict[str, Any]] = []
                if model == "flux2":
                    c3_logs.append(
                        {
                            "case_id": "*",
                            "stride": 2,
                            "status": "skipped_na",
                            "reason": "FLUX.2 SCARefPlan uses scalar anchor_step; anchor_step_stride=2 not applicable",
                        }
                    )
                else:
                    for ast in shared_assets:
                        cid = str(ast["case"]["id"])
                        with _with_case_bank(bundle, ast, min_s0=c3_s0):
                            _, st1, r1 = _execute_arm_on_shared_asset(
                                bundle, ast, arm_name="C3-Stride1",
                                arm_spec={"kind": "online_cond", "selector_cfg": c3_cfg1.to_dict()},
                                lpips_m=lpips_m, clip_m=clip_m, eval_id=f"{cid}_C3_stride1",
                            )
                            dec_dict = st1.get("online_decision") or {}
                            fixed_dec = OnlineDecision(
                                per_ref_scores={int(k): float(v) for k, v in (dec_dict.get("per_ref_scores") or {}).items()},
                                sensitive_ref=int(dec_dict.get("sensitive_ref", 0)),
                                heterogeneity_ratio=float(dec_dict.get("heterogeneity_ratio", 1.0)),
                                reuse_refs=tuple(int(x) for x in dec_dict.get("reuse_refs", ())),
                                fresh_refs=tuple(int(x) for x in dec_dict.get("fresh_refs", ())),
                                fallback_mode=str(dec_dict.get("fallback_mode", "full_fresh")),  # type: ignore[arg-type]
                                selected_anchor_idx=int(dec_dict.get("selected_anchor_idx", 0)),
                                fallback_reason=str(dec_dict.get("fallback_reason") or "none"),
                            )
                            _, st2, r2 = _execute_arm_on_shared_asset(
                                bundle, ast, arm_name="C3-Stride2",
                                arm_spec={"kind": "online_cond", "selector_cfg": c3_cfg2.to_dict()},
                                fixed_decision=fixed_dec, lpips_m=lpips_m, clip_m=clip_m, eval_id=f"{cid}_C3_stride2",
                            )
                            for stride_val, st_x, row_x, cfg_x in ((1, st1, r1, c3_cfg1), (2, st2, r2, c3_cfg2)):
                                aa_x = st_x.get("action_audit") or {}
                                base_sc = (
                                    build_omnigen2_schedule("Native", ast["k_refs"], steps=meta.n_steps)
                                    if model == "omnigen2"
                                    else build_qwen_schedule("Native", ast["k_refs"], steps=meta.n_steps, branches=meta.branches)
                                )
                                mut_fn = mutate_omnigen2_schedule_from_decision if model == "omnigen2" else mutate_qwen_schedule_from_decision
                                needed_set = set(mut_fn(base_sc, fixed_dec, cfg_x).cross_calls_needed())
                                sub_bank = _subset_bank_for_calls_or_steps(model, ast["bank"], needed_set)
                                ram_bytes = int(sub_bank.nbytes)
                                origins = {
                                    "within": aa_x.get("actual_within_origins_read", []),
                                    "cross": aa_x.get("actual_cross_origins_read", []),
                                }
                                row_x.update(
                                    {
                                        "block": "C",
                                        "s0": c3_s0,
                                        "probe_step": c3_ps,
                                        "handoff_age": h_cal,
                                        "anchor_step_stride": stride_val,
                                        "capture_steps": sorted(needed_set),
                                        "origins": origins,
                                        "bank_ram_bytes": ram_bytes,
                                        "h2d_bytes": int(st_x.get("h2d_bytes", 0)),
                                    }
                                )
                                all_rows.append(row_x)
                                c3_logs.append(
                                    {
                                        "case_id": cid,
                                        "stride": stride_val,
                                        "capture_steps": sorted(needed_set),
                                        "origins": origins,
                                        "bank_ram_bytes": ram_bytes,
                                        "h2d_bytes": int(st_x.get("h2d_bytes", 0)),
                                        "lpips": row_x.get("lpips"),
                                        "e2e_speedup": row_x.get("e2e_speedup"),
                                    }
                                )
                block_meta["C3"] = c3_logs

            # ---------------- Block D ----------------
            if "D" in blocks:
                base50_cfg = OnlineSelectorConfig.from_dict(
                    {
                        **active_cross_cfg.to_dict(),
                        "probe_step": meta.default_probe_step,
                        "reuse_start_cross": meta.base_s0,
                        "within_anchor_step": max(0, meta.base_s0 - 1),
                        "handoff_age": h_cal,
                    }
                )
                base50_spec = {"kind": "online_cond", "selector_cfg": base50_cfg.to_dict()}

                # Pre-batch Aging-Base50 + D2 (non-FLUX.2) + D3 (Qwen/OmniGen2) so each case bank is captured once
                d_pre_batch: list[tuple[str, dict[str, Any], str, dict[str, Any], dict[tuple[int, int, int], float] | None]] = [
                    ("Aging-Base50", base50_spec, "D", {"s0": meta.base_s0, "probe_step": meta.default_probe_step, "handoff_age": h_cal, "refresh_steps": []}, None)
                ]
                d2_meta_items: list[tuple[str, dict[str, Any]]] = []
                d3_meta_items: list[str] = []
                only_case_ids_d: dict[str, set[str]] = {}
                if model != "flux2":
                    dc_base: DBCacheConfig = bundle["dc_combined"]
                    cd_threshs = sorted(
                        {
                            round(dc_base.residual_diff_threshold * mult, 4)
                            for mult in ((0.6, 1.0) if mode == "smoke" else (0.5, 0.75, 1.0, 1.3))
                        }
                    )
                    for th in cd_threshs:
                        dc_c = DBCacheConfig(
                            fn_blocks=dc_base.fn_blocks,
                            bn_blocks=dc_base.bn_blocks,
                            max_warmup_steps=dc_base.max_warmup_steps,
                            max_continuous_cached_steps=min(2, max(1, dc_base.max_continuous_cached_steps)),
                            residual_diff_threshold=th,
                        )
                        arm_lbl = f"D2-CacheDiT-t{th}"
                        spec_cd = {"kind": "online_cond", "selector_cfg": base50_cfg.to_dict(), "n2_kind": "cachedit", "cachedit_cfg": dc_c.to_dict()}
                        d_pre_batch.append(
                            (arm_lbl, spec_cd, "D", {"s0": meta.base_s0, "probe_step": meta.default_probe_step, "handoff_age": h_cal, "noisy_mech": "N2-CacheDiT", "cachedit_thresh": th}, None)
                        )
                        d2_meta_items.append((arm_lbl, spec_cd))
                    if meta.n_steps == 8:
                        tc_base = max(0.15, float(bundle.get("tc_cons", 0.30)))
                        tc_threshs = tuple(sorted({round(tc_base * m, 4) for m in ((0.8, 1.4) if mode == "smoke" else (0.6, 1.0, 1.4, 1.8))}))
                    else:
                        tc_threshs = (0.10, 0.20) if mode == "smoke" else (0.06, 0.10, 0.16, 0.24)
                    for th in tc_threshs:
                        arm_lbl = f"D2-TeaCache-t{th}"
                        spec_tc = {"kind": "online_cond", "selector_cfg": base50_cfg.to_dict(), "n2_kind": "teacache", "teacache_thresh": th}
                        d_pre_batch.append(
                            (arm_lbl, spec_tc, "D", {"s0": meta.base_s0, "probe_step": meta.default_probe_step, "handoff_age": h_cal, "noisy_mech": "N2-TeaCache", "teacache_thresh": th}, None)
                        )
                        d2_meta_items.append((arm_lbl, spec_tc))
                if model in ("qwen", "omnigen2"):
                    d3_assets = _select_stratified_cal_cases(cal_cases, mode=mode, n_formal=6)
                    d3_ids = {str(c["id"]) for c in d3_assets}
                    skip_modes_d3 = ("img_uncond_only", "both_uncond") if model == "omnigen2" else ("img_uncond_only",)
                    for k_late in (4, 8):
                        for sm in skip_modes_d3:
                            arm_lbl = f"Probe-LateCFG-k{k_late}" if model == "qwen" else f"Probe-LateCFG-k{k_late}-{sm}"
                            spec_d3 = {
                                "kind": "online_cond",
                                "selector_cfg": base50_cfg.to_dict(),
                                "late_cfg": {"enabled": True, "last_k_steps": k_late, "omnigen2_skip_mode": sm},
                            }
                            d_pre_batch.append(
                                (arm_lbl, spec_d3, "D", {"s0": meta.base_s0, "probe_step": meta.default_probe_step, "handoff_age": h_cal, "noisy_mech": "N3-LateCFG", "late_cfg_k": k_late, "is_probe_only": True}, None)
                            )
                            only_case_ids_d[arm_lbl] = d3_ids
                            d3_meta_items.append(arm_lbl)

                d_pre_res = _eval_arm_batch(d_pre_batch, min_s0=meta.base_s0, only_case_ids_by_arm=(only_case_ids_d or None))
                base50_rows = d_pre_res["Aging-Base50"]
                base50_mean_tot = float(statistics.mean(float(r["total_request_s"]) for r in base50_rows))
                base50_mean_lp = float(statistics.mean(float(r["lpips"]) for r in base50_rows if r.get("lpips") is not None))

                # D1: Per-model stratified Cal12 sensitivity profiling (case-outer so each prof bank is captured once)
                prof_selected_cases = _select_stratified_cal_cases(
                    [ast["case"] for ast in shared_assets], mode=mode, n_formal=4
                )
                prof_ids = {str(c["id"]) for c in prof_selected_cases}
                prof_assets = [ast for ast in shared_assets if str(ast["case"]["id"]) in prof_ids] or shared_assets[: min(4, len(shared_assets))]
                n_layers = len(bundle["rt"].transformer.single_transformer_blocks) if model == "flux2" else int(bundle["rt"].n_layers)
                n1_prof_start = 8 if meta.n_steps == 28 else (4 if meta.n_steps == 8 else 2)
                sens_by_alpha: dict[float, dict[tuple[int, int, int], float]] = {0.0: {}, 0.5: {}}
                flux2_supports_ffn = "noisy_ffn_ctrl" in inspect.signature(run_flux2_request).parameters
                if model != "flux2" or flux2_supports_ffn:
                    prof_ctrls = {
                        prof_al: WholeSiteNoisyFFNController(
                            WholeSiteNoisyFFNConfig(
                                enabled=True,
                                layer_groups=default_layer_groups(n_layers, 3),
                                obs_steps=(),
                                skip_sites=frozenset(),
                                alpha=prof_al,
                                mode=("single_ffn_only" if model == "flux2" else "noisy_only"),  # type: ignore[arg-type]
                                start_step=n1_prof_start,
                            ),
                            profiling=True,
                        )
                        for prof_al in (0.0, 0.5)
                    }
                    for ast in prof_assets:
                        with _with_case_bank(bundle, ast, min_s0=meta.base_s0):
                            for prof_al in (0.0, 0.5):
                                prof_ctrl = prof_ctrls[prof_al]
                                if model == "flux2":
                                    run_flux2_request(
                                        bundle["rt"], images=ast["imgs"], image_hashes=ast["hashes"],
                                        prompt=ast["prompt"], height=ast["ch"], width=ast["cw"],
                                        num_inference_steps=meta.n_steps, seed=ast["seed"],
                                        use_c1_cache=True, c1_cache=ast["fe"],
                                        supply_mode="async_h2d_int8", cross_bank=ast["bank"], packed_int8=True,
                                        online_observer=make_gpu_observer(base50_cfg, [ast["sketches"][meta.default_probe_step]], ast["k_refs"], bundle["dev"]),
                                        noisy_ffn_ctrl=prof_ctrl,
                                    )
                                else:
                                    sched_p = (
                                        build_omnigen2_schedule("Native", ast["k_refs"], steps=meta.n_steps)
                                        if model == "omnigen2"
                                        else build_qwen_schedule("Native", ast["k_refs"], steps=meta.n_steps, branches=meta.branches)
                                    )
                                    bundle["rt"].generate(
                                        ast["imgs"], ast["prompt"], image_hashes=ast["hashes"], schedule=sched_p,
                                        supply_mode="async_h2d_int8", cross_bank=ast["bank"], packed_int8=True,
                                        frontend_cache=ast["fe"], use_c1_cache=True, use_c2_vit_cache=True,
                                        online_observer=make_gpu_observer(base50_cfg, [ast["sketches"][meta.default_probe_step]], ast["k_refs"], bundle["dev"]),
                                        seed=ast["seed"], noisy_ffn_ctrl=prof_ctrl,
                                    )
                                clean_cuda(bundle["dev"])
                    for prof_al in (0.0, 0.5):
                        sens_by_alpha[prof_al] = prof_ctrls[prof_al].get_profile_sensitivity()

                sens_json = out_dir / f"site_sensitivity_{model}.json"
                sens_json.write_text(
                    json.dumps(
                        {
                            f"alpha_{al}": {f"{k[0]},{k[1]},{k[2]}": round(v, 6) for k, v in sorted(sd.items())}
                            for al, sd in sens_by_alpha.items()
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

                d1_candidates: list[dict[str, Any]] = []
                if any(sens_by_alpha.values()):
                    if meta.n_steps == 28:
                        modes_d1 = ("noisy_only", "full_seq") if model == "omnigen2" else ("noisy_only",)
                        grid_d1 = [
                            (iv, frac, al, md)
                            for iv, fracs in ((3, (0.06, 0.10)), (5, (0.12, 0.16)))
                            for frac in fracs
                            for al in (0.0, 0.5)
                            for md in modes_d1
                        ]
                    elif meta.n_steps == 8:
                        grid_d1 = [(2, frac, al, "noisy_only") for frac in (0.15, 0.25) for al in (0.0, 0.5)]
                    else:
                        grid_d1 = [(2, frac, al, "single_ffn_only") for frac in (0.15, 0.25) for al in (0.0, 0.5)]

                    d1_batch: list[tuple[str, dict[str, Any], str, dict[str, Any], dict[tuple[int, int, int], float] | None]] = []
                    d1_meta_list: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
                    for iv, frac, al, md in grid_d1:
                        sens_cur = sens_by_alpha.get(float(al), {})
                        if not sens_cur:
                            continue
                        n1_spec = {
                            "enabled": True,
                            "start_step": n1_prof_start,
                            "obs_interval": iv,
                            "skip_fraction": frac,
                            "alpha": al,
                            "mode": md,
                        }
                        # Materialize exact frozen skip_sites from Cal12 sensitivity so Val12/Final36 never re-profile
                        nctrl_tmp = _build_noisy_ctrl_from_spec(n1_spec, sens_cur, meta=meta, n_layers=n_layers)
                        if nctrl_tmp is None or not nctrl_tmp.cfg.skip_sites:
                            continue
                        frozen_n1_dict = nctrl_tmp.cfg.to_dict()
                        arm_lbl = f"D1-N1-I{iv}-f{frac}-a{al}-{md}"
                        arm_spec = {"kind": "online_cond", "selector_cfg": base50_cfg.to_dict(), "noisy_ffn": frozen_n1_dict}
                        d1_batch.append(
                            (
                                arm_lbl,
                                arm_spec,
                                "D",
                                {
                                    "s0": meta.base_s0, "probe_step": meta.default_probe_step, "handoff_age": h_cal,
                                    "noisy_mech": "N1", "alpha": al, "skip_fraction": frac, "obs_interval": iv, "noisy_mode": md,
                                },
                                None,
                            )
                        )
                        d1_meta_list.append((arm_lbl, arm_spec, frozen_n1_dict))
                    d1_res = _eval_arm_batch(d1_batch, min_s0=meta.base_s0)
                    for arm_lbl, arm_spec, frozen_n1_dict in d1_meta_list:
                        d1_rows = d1_res[arm_lbl]
                        mean_tot = float(statistics.mean(float(r["total_request_s"]) for r in d1_rows))
                        mean_lp = float(statistics.mean(float(r["lpips"]) for r in d1_rows if r.get("lpips") is not None))
                        spd_vs_b50 = base50_mean_tot / max(1e-6, mean_tot)
                        wall_sav = base50_mean_tot - mean_tot
                        passed_gate = bool(spd_vs_b50 > 1.005 and wall_sav > 0.0)
                        d1_candidates.append(
                            {
                                "arm": arm_lbl,
                                "arm_spec": arm_spec,
                                "noisy_ffn": frozen_n1_dict,
                                "mean_lpips": round(mean_lp, 4),
                                "mean_e2e_speedup": round(float(statistics.mean(float(r["e2e_speedup"]) for r in d1_rows)), 4),
                                "mean_e2e_speedup_vs_base50": round(spd_vs_b50, 4),
                                "wall_savings_s": round(wall_sav, 4),
                                "passed_wall_gate": passed_gate,
                            }
                        )

                d1_gated = [d for d in d1_candidates if d["passed_wall_gate"]]
                d1_safe_gated = [d for d in d1_gated if float(d["mean_lpips"]) <= 0.050]
                winning_d1 = (
                    max(d1_safe_gated, key=lambda d: (d["mean_e2e_speedup_vs_base50"], -d["mean_lpips"]))
                    if d1_safe_gated
                    else (min(d1_gated, key=lambda d: (d["mean_lpips"], -d["mean_e2e_speedup_vs_base50"])) if d1_gated else None)
                )
                block_meta["D1"] = {"candidates": d1_candidates, "winning_d1": winning_d1}

                # D2: Orthogonal Block/Step Skip (non-FLUX.2 results collected from d_pre_res above; FLUX.2 runs directly)
                d2_candidates: list[dict[str, Any]] = []
                if model == "flux2":
                    full_reuse_sel_f = OnlineSelectorConfig.from_dict(
                        {
                            **base50_cfg.to_dict(),
                            "tau_reuse": 0.99,
                            "tau_fallback": 1.50,
                            "always_keep_top1_fresh_if_hetero": None,
                            "handoff_age": 0,
                        }
                    ).to_dict()
                    for blk_name, blk_tuple in (("single12_19", list(range(12, 20))), ("single10_19", list(range(10, 20)))):
                        arm_lbl = f"D2-FLUX-{blk_name}"
                        spec_f = {
                            "kind": "online_cond",
                            "selector_cfg": full_reuse_sel_f,
                            "flux2_noisy_skip_blocks": blk_tuple,
                            "flux2_noisy_reuse_steps": [3],
                            "flux2_record_step": 2,
                            "flux2_noisy_skip_mode": "whole_block_when_no_active_refs",
                            "assert_noisy_skip_executed": False,
                        }
                        d2_rows = _eval_arm_all_cases(
                            arm_lbl, spec_f, block="D",
                            extra_cols={
                                "s0": meta.base_s0, "probe_step": meta.default_probe_step, "handoff_age": 0,
                                "noisy_mech": "N2-FLUX", "flux2_noisy_skip": blk_name,
                                "is_quality_sim": False,
                            },
                        )
                        comp_ok = any(bool((r.get("action_audit") or {}).get("noisy_skip_audit", {}).get("compute_skip_executed", False)) for r in d2_rows)
                        d2_candidates.append(
                            {
                                "arm": arm_lbl,
                                "arm_spec": spec_f,
                                "mean_lpips": round(float(statistics.mean(float(r["lpips"]) for r in d2_rows if r.get("lpips") is not None)), 4),
                                "mean_e2e_speedup": round(float(statistics.mean(float(r["e2e_speedup"]) for r in d2_rows)), 4),
                                "compute_skip_executed": comp_ok,
                                "is_quality_sim": False,
                            }
                        )
                    qsim_lbl = "D2-FLUX-single12_19-QualitySim"
                    qsim_spec = {
                        "kind": "online_cond",
                        "selector_cfg": base50_cfg.to_dict(),
                        "flux2_noisy_skip_blocks": list(range(12, 20)),
                        "flux2_noisy_reuse_steps": [3],
                        "flux2_record_step": 2,
                        "flux2_noisy_skip_mode": "sliced_noisy_delta",
                        "assert_noisy_skip_executed": False,
                    }
                    qsim_rows = _eval_arm_all_cases(
                        qsim_lbl, qsim_spec, block="D",
                        extra_cols={
                            "s0": meta.base_s0, "probe_step": meta.default_probe_step, "handoff_age": h_cal,
                            "noisy_mech": "N2-FLUX-QualitySim", "flux2_noisy_skip": "single12_19",
                            "is_quality_sim": True,
                        },
                    )
                    d2_candidates.append(
                        {
                            "arm": qsim_lbl,
                            "arm_spec": qsim_spec,
                            "mean_lpips": round(float(statistics.mean(float(r["lpips"]) for r in qsim_rows if r.get("lpips") is not None)), 4),
                            "mean_e2e_speedup": round(float(statistics.mean(float(r["e2e_speedup"]) for r in qsim_rows)), 4),
                            "compute_skip_executed": False,
                            "is_quality_sim": True,
                        }
                    )
                else:
                    for arm_lbl, spec_d2 in d2_meta_items:
                        d2_rows = d_pre_res[arm_lbl]
                        d2_candidates.append(
                            {
                                "arm": arm_lbl,
                                "arm_spec": spec_d2,
                                "mean_lpips": round(float(statistics.mean(float(r["lpips"]) for r in d2_rows if r.get("lpips") is not None)), 4),
                                "mean_e2e_speedup": round(float(statistics.mean(float(r["e2e_speedup"]) for r in d2_rows)), 4),
                            }
                        )

                d2_compute = [d for d in d2_candidates if not d.get("is_quality_sim", False)]
                d2_pool = d2_compute if d2_compute else d2_candidates
                d2_safe = [d for d in d2_pool if float(d["mean_lpips"]) <= 0.050]
                winning_d2 = (
                    max(d2_safe, key=lambda d: (d["mean_e2e_speedup"], -d["mean_lpips"]))
                    if d2_safe
                    else min(d2_pool, key=lambda d: (d["mean_lpips"], -d["mean_e2e_speedup"]))
                )
                block_meta["D2"] = {"candidates": d2_candidates, "winning_d2": winning_d2}

                # D3 summary (already executed in d_pre_res above)
                if model in ("qwen", "omnigen2"):
                    d3_summary: list[dict[str, Any]] = []
                    for arm_lbl in d3_meta_items:
                        d3_rows = d_pre_res[arm_lbl]
                        d3_summary.append(
                            {
                                "arm": arm_lbl,
                                "n": len(d3_rows),
                                "mean_lpips": round(float(statistics.mean(float(r["lpips"]) for r in d3_rows if r.get("lpips") is not None)), 4),
                                "mean_e2e_speedup": round(float(statistics.mean(float(r["e2e_speedup"]) for r in d3_rows)), 4),
                            }
                        )
                    block_meta["D3"] = d3_summary

                # D4: Joint Interaction (Cond-Safe & Cond-Fast from Blocks A-C x winning D2 x gated D1)
                cond_summaries = [
                    s for s in _aggregate_cal_arm_summaries(all_rows) if str(s.get("block", "")) in ("A", "B", "C")
                ]
                cond_safe_pool = [s for s in cond_summaries if float(s["mean_lpips"]) <= 0.040]
                cond_fast_pool = [s for s in cond_summaries if float(s["mean_lpips"]) <= 0.050]
                cond_picks: list[tuple[str, dict[str, Any]]] = []
                if cond_safe_pool:
                    cs = max(cond_safe_pool, key=lambda s: (float(s["mean_e2e_speedup"]), -float(s["mean_lpips"])))
                    cond_picks.append(("CondSafe", cs))
                if cond_fast_pool:
                    cf = max(cond_fast_pool, key=lambda s: (float(s["mean_e2e_speedup"]), -float(s["mean_lpips"])))
                    if not cond_picks or cf["arm"] != cond_picks[0][1]["arm"]:
                        cond_picks.append(("CondFast", cf))
                if not cond_picks and cond_summaries:
                    cond_picks.append(("CondBest", min(cond_summaries, key=lambda s: float(s["mean_lpips"]))))

                # Prepare promoted online_cond specs and batch-evaluate them first
                c_sel_by_tag: dict[str, dict[str, Any]] = {}
                c_lp_by_tag: dict[str, float] = {}
                promo_batch: list[tuple[str, dict[str, Any], str, dict[str, Any], dict[tuple[int, int, int], float] | None]] = []
                promo_tag_by_lbl: dict[str, str] = {}
                for c_tag, c_sum in cond_picks:
                    c_spec = dict(c_sum["arm_spec"])
                    c_lp_by_tag[c_tag] = float(c_sum["mean_lpips"])
                    if c_spec["kind"] == "static_cond":
                        c_s0 = int(c_spec["s0"])
                        c_sel = OnlineSelectorConfig.from_dict(
                            {
                                **active_cross_cfg.to_dict(),
                                "probe_step": _probe_step_for_s0(model, c_s0),
                                "reuse_start_cross": c_s0,
                                "within_anchor_step": max(0, c_s0 - 1),
                                "handoff_age": int(c_spec.get("handoff_age", h_cal)),
                                "tau_reuse": 0.90,
                                "tau_fallback": 1.20,
                                "always_keep_top1_fresh_if_hetero": None,
                            }
                        ).to_dict()
                        p_lbl = f"D4-{c_tag}-PromotedCond"
                        promo_batch.append((p_lbl, {"kind": "online_cond", "selector_cfg": c_sel}, "D", {"s0": c_sel["reuse_start_cross"], "handoff_age": c_sel["handoff_age"], "noisy_mech": "Cond-Promoted"}, None))
                        promo_tag_by_lbl[p_lbl] = c_tag
                        c_sel_by_tag[c_tag] = c_sel
                    else:
                        c_sel_by_tag[c_tag] = dict(c_spec["selector_cfg"])

                if promo_batch:
                    min_p_s0 = min(_spec_start_step(sp) for _nm, sp, _blk, _ex, _sens in promo_batch)
                    promo_res = _eval_arm_batch(promo_batch, min_s0=min_p_s0)
                    for p_lbl, p_tag in promo_tag_by_lbl.items():
                        p_rows = promo_res[p_lbl]
                        c_lp_by_tag[p_tag] = float(statistics.mean(float(r["lpips"]) for r in p_rows if r.get("lpips") is not None))

                d4_batch: list[tuple[str, dict[str, Any], str, dict[str, Any], dict[tuple[int, int, int], float] | None]] = []
                d4_pending: list[tuple[str, str, str, bool]] = []  # (kind, c_tag, arm_lbl, reprofiled_n1)
                for c_tag, _c_sum in cond_picks:
                    c_sel = c_sel_by_tag[c_tag]
                    # Joint: Cond + D2 (never inherit hard per-case assert_noisy_skip_executed into multi-case online eval)
                    d2_spec = dict(winning_d2["arm_spec"])
                    joint_d2_spec = {**d2_spec, "selector_cfg": c_sel, "assert_noisy_skip_executed": False}
                    j_lbl = f"D4-{c_tag}+D2"
                    d4_batch.append((j_lbl, joint_d2_spec, "D", {"s0": c_sel["reuse_start_cross"], "handoff_age": c_sel["handoff_age"], "noisy_mech": "Joint-D2"}, None))
                    d4_pending.append(("D2", c_tag, j_lbl, False))

                    if winning_d1 is not None:
                        d1_n1_dict = dict(winning_d1["noisy_ffn"])
                        reprofiled_n1 = False
                        if int(c_sel["reuse_start_cross"]) != int(meta.base_s0) and (model != "flux2" or flux2_supports_ffn):
                            c_sel_obj = OnlineSelectorConfig.from_dict(c_sel)
                            rp_alpha = float(d1_n1_dict.get("alpha", 0.5))
                            rp_mode = str(d1_n1_dict.get("mode", "single_ffn_only" if model == "flux2" else "noisy_only"))
                            rp_start = int(d1_n1_dict.get("start_step", n1_prof_start))
                            rp_cfg = WholeSiteNoisyFFNConfig(
                                enabled=True,
                                layer_groups=default_layer_groups(n_layers, 3),
                                obs_steps=(),
                                skip_sites=frozenset(),
                                alpha=rp_alpha,
                                mode=rp_mode,  # type: ignore[arg-type]
                                start_step=rp_start,
                            )
                            rp_ctrl = WholeSiteNoisyFFNController(rp_cfg, profiling=True)
                            for ast_rp in prof_assets:
                                ps_rp = int(c_sel_obj.probe_step)
                                sk_rp = ast_rp["sketches"].get(ps_rp) or ast_rp["sketches"][meta.default_probe_step]
                                with _with_case_bank(bundle, ast_rp, min_s0=int(c_sel["reuse_start_cross"])):
                                    if model == "flux2":
                                        run_flux2_request(
                                            bundle["rt"], images=ast_rp["imgs"], image_hashes=ast_rp["hashes"],
                                            prompt=ast_rp["prompt"], height=ast_rp["ch"], width=ast_rp["cw"],
                                            num_inference_steps=meta.n_steps, seed=ast_rp["seed"],
                                            use_c1_cache=True, c1_cache=ast_rp["fe"],
                                            supply_mode="async_h2d_int8", cross_bank=ast_rp["bank"], packed_int8=True,
                                            online_observer=make_gpu_observer(c_sel_obj, [sk_rp], ast_rp["k_refs"], bundle["dev"]),
                                            noisy_ffn_ctrl=rp_ctrl,
                                        )
                                    else:
                                        sc_rp = (
                                            build_omnigen2_schedule("Native", ast_rp["k_refs"], steps=meta.n_steps)
                                            if model == "omnigen2"
                                            else build_qwen_schedule("Native", ast_rp["k_refs"], steps=meta.n_steps, branches=meta.branches)
                                        )
                                        bundle["rt"].generate(
                                            ast_rp["imgs"], ast_rp["prompt"], image_hashes=ast_rp["hashes"], schedule=sc_rp,
                                            supply_mode="async_h2d_int8", cross_bank=ast_rp["bank"], packed_int8=True,
                                            frontend_cache=ast_rp["fe"], use_c1_cache=True, use_c2_vit_cache=True,
                                            online_observer=make_gpu_observer(c_sel_obj, [sk_rp], ast_rp["k_refs"], bundle["dev"]),
                                            seed=ast_rp["seed"], noisy_ffn_ctrl=rp_ctrl,
                                        )
                                    clean_cuda(bundle["dev"])
                            rp_sens = rp_ctrl.get_profile_sensitivity()
                            if rp_sens:
                                orig_sites_n = max(1, len(d1_n1_dict.get("skip_sites") or ()))
                                obs_rp = tuple(int(x) for x in (d1_n1_dict.get("obs_steps") or ()))
                                tot_cand_sites = max(
                                    1,
                                    sum(
                                        1
                                        for st_i in range(rp_start, meta.n_steps)
                                        if st_i not in set(obs_rp)
                                        for _ in range(meta.branches)
                                        for _ in range(3)
                                    ),
                                )
                                rp_plan = build_whole_site_skip_plan(
                                    rp_sens,
                                    num_steps=meta.n_steps,
                                    branches=meta.branches,
                                    layer_groups=default_layer_groups(n_layers, 3),
                                    obs_steps=obs_rp,
                                    start_step=rp_start,
                                    skip_fraction=min(1.0, orig_sites_n / float(tot_cand_sites)),
                                    alpha=rp_alpha,
                                    mode=rp_mode,  # type: ignore[arg-type]
                                )
                                if rp_plan.skip_sites:
                                    d1_n1_dict = rp_plan.to_dict()
                                    reprofiled_n1 = True
                        # Cond + D1
                        j_d1_spec = {"kind": "online_cond", "selector_cfg": c_sel, "noisy_ffn": d1_n1_dict}
                        j1_lbl = f"D4-{c_tag}+D1"
                        d4_batch.append((j1_lbl, j_d1_spec, "D", {"s0": c_sel["reuse_start_cross"], "handoff_age": c_sel["handoff_age"], "noisy_mech": "Joint-D1", "n1_reprofiled_on_expanded_cond": reprofiled_n1}, None))
                        d4_pending.append(("D1", c_tag, j1_lbl, reprofiled_n1))

                        # Cond + D1 + D2
                        j12_spec = {**joint_d2_spec, "noisy_ffn": d1_n1_dict}
                        j12_lbl = f"D4-{c_tag}+D1+D2"
                        d4_batch.append((j12_lbl, j12_spec, "D", {"s0": c_sel["reuse_start_cross"], "handoff_age": c_sel["handoff_age"], "noisy_mech": "Joint-D1+D2", "n1_reprofiled_on_expanded_cond": reprofiled_n1}, None))
                        d4_pending.append(("D1+D2", c_tag, j12_lbl, reprofiled_n1))

                d4_res = _eval_arm_batch(d4_batch, min_s0=min(_spec_start_step(sp) for _nm, sp, _blk, _ex, _sens in d4_batch)) if d4_batch else {}
                d4_logs: list[dict[str, Any]] = []
                for j_kind, c_tag, j_lbl, reprofiled_n1 in d4_pending:
                    j_rows = d4_res[j_lbl]
                    c_lp = c_lp_by_tag[c_tag]
                    j_lp = float(statistics.mean(float(r["lpips"]) for r in j_rows if r.get("lpips") is not None))
                    if j_kind == "D2":
                        inter = compute_non_additive_lpips_interaction(j_lp, c_lp, float(winning_d2["mean_lpips"]), base50_mean_lp)
                        for r in j_rows:
                            r["lpips_interaction"] = round(inter, 5)
                        d4_logs.append({"arm": j_lbl, "lpips_joint": round(j_lp, 4), "lpips_cond": c_lp, "lpips_noisy": winning_d2["mean_lpips"], "lpips_base50": round(base50_mean_lp, 4), "lpips_interaction": round(inter, 5)})
                    elif j_kind == "D1" and winning_d1 is not None:
                        inter1 = compute_non_additive_lpips_interaction(j_lp, c_lp, float(winning_d1["mean_lpips"]), base50_mean_lp)
                        for r in j_rows:
                            r["lpips_interaction"] = round(inter1, 5)
                        d4_logs.append({"arm": j_lbl, "lpips_joint": round(j_lp, 4), "lpips_cond": c_lp, "lpips_noisy": winning_d1["mean_lpips"], "lpips_base50": round(base50_mean_lp, 4), "lpips_interaction": round(inter1, 5), "n1_reprofiled_on_expanded_cond": reprofiled_n1})
                    else:
                        d4_logs.append({"arm": j_lbl, "lpips_joint": round(j_lp, 4), "lpips_cond": c_lp, "n1_reprofiled_on_expanded_cond": reprofiled_n1})
                block_meta["D4"] = d4_logs
        finally:
            for ast in shared_assets:
                _release_shared_r0_asset(ast)
            _close_model_bundle(bundle)

    json_path, csv_path = serialize_cal_scan_rows(all_rows, out_dir)
    arm_summaries = _aggregate_cal_arm_summaries(all_rows)
    selected_candidates = select_val_candidates_from_cal_scan(all_rows, model=model)
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": model,
        "model_key": CANONICAL_MODEL_LABELS[model],
        "mode": mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "blocks": list(blocks),
        "h_cal": int(bundle["h_cal"]),
        "cal12_all_arms_json": str(json_path),
        "cal12_all_arms_csv": str(csv_path),
        "n_raw_rows": len(all_rows),
        "arm_summaries": arm_summaries,
        "selected_candidates": selected_candidates,
        "block_meta": block_meta,
        "env": env_info,
    }
    md_lines = [
        f"# {shard_id}: Cal12 Block A-D Scan ({CANONICAL_MODEL_LABELS[model]})",
        "",
        f"- **Blocks**: `{list(blocks)}` | **Raw rows**: `{len(all_rows)}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "## Selected Candidates for Val12 Gate",
        "",
        "| Target Label | Source Arm | Cal12 Mean LPIPS | Cal12 <=0.04 | Cal12 <=0.05 | Cal12 E2E Spd |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for c in selected_candidates:
        cm = c["cal12_metrics"]
        md_lines.append(
            f"| {c['target_label']} | {c['source_arm']} | {cm['mean_lpips']:.4f} | "
            f"{cm['pass_04']:.2f} | {cm['pass_05']:.2f} | {cm['mean_e2e_speedup']:.3f}x |"
        )
    write_shard_outputs(out_dir, payload, "\n".join(md_lines) + "\n")
    return payload


# ---------------------------------------------------------------------------
# Stage 2: Val12 Gate & Pareto Freeze (H11*_val_gate)
# ---------------------------------------------------------------------------


def _find_cal_scan_result(model: str, cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    tag = {"qwen": "Q", "omnigen2": "O", "qwen_lightning8": "QL", "flux2": "F"}[model]
    sid = f"H11{tag}_cal_scan"
    candidates = [out_dir.parent / sid / "result.json"]
    if cfg.get("v2_run_dir"):
        candidates.append(Path(str(cfg["v2_run_dir"])).expanduser().resolve() / sid / "result.json")
    if cfg.get("results_root"):
        candidates.append(Path(str(cfg["results_root"])).expanduser().resolve() / sid / "result.json")
    for cand in candidates:
        if cand.is_file():
            raw = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("status") == "ok":
                return raw
    raise FileNotFoundError(f"Missing completed {sid}/result.json for {model} val_gate (checked {candidates})")


def _needed_steps_calls_for_spec(
    bundle: dict[str, Any],
    arm_spec: dict[str, Any],
    k_refs: int,
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Return ``(probe_step, needed_steps, needed_calls)`` for capturing an exact R0 KV bank."""
    model = bundle["model"]
    meta: _ModelMeta = bundle["meta"]
    kind = str(arm_spec["kind"])

    if kind == "static_cond":
        s0 = int(arm_spec["s0"])
        h_val = int(arm_spec.get("handoff_age", bundle["h_cal"]))
        ref_steps = tuple(sorted({int(x) for x in (arm_spec.get("refresh_steps") or ()) if s0 <= int(x) < meta.n_steps}))
        ps = _probe_step_for_s0(model, s0)
        if ref_steps and model != "flux2":
            if model == "omnigen2":
                sc_cap = build_aging_handoff_omnigen2_schedule(
                    "R0-Static-Cap", k_refs, handoff_age_by_ref=[h_val] * k_refs,
                    start_step=s0, within_anchor_step=max(0, s0 - 1), refresh_steps=ref_steps, steps=meta.n_steps,
                )
            else:
                sc_cap = build_aging_handoff_qwen_schedule(
                    "R0-Static-Cap", k_refs, handoff_age_by_ref=[h_val] * k_refs,
                    start_step=s0, within_anchor_step=max(0, s0 - 1), refresh_steps=ref_steps,
                    steps=meta.n_steps, branches=meta.branches,
                )
            needed_calls = tuple(sc_cap.cross_calls_needed())
            needed_steps = tuple(sorted({c // max(1, meta.branches) for c in needed_calls}))
        elif ref_steps and model == "flux2":
            ref_set = set(ref_steps)
            cur_anc = max(0, s0 - 1)
            raw_f: list[int] = []
            for s in range(s0, meta.n_steps):
                if s in ref_set:
                    cur_anc = s
                    continue
                if h_val <= 0 or (s - cur_anc) > h_val:
                    raw_f.append(s)
            needed_steps = tuple(raw_f) or (meta.n_steps - 1,)
            needed_calls = needed_steps
        else:
            needed_steps = post_handoff_cross_steps(s0, h_val, meta.n_steps)
            needed_calls = post_handoff_cross_calls(s0, h_val, meta.n_steps, meta.branches)
        return ps, needed_steps, needed_calls

    sel_cfg = OnlineSelectorConfig.from_dict(arm_spec["selector_cfg"])
    ps = int(sel_cfg.probe_step)
    s0 = int(sel_cfg.reuse_start_cross)
    h_val = int(sel_cfg.handoff_age)
    # Capture post-handoff cross steps/calls for the earliest possible start (including tiered & refresh)
    min_h = min(h_val, min(sel_cfg.handoff_age_by_tier)) if sel_cfg.handoff_age_by_tier else h_val
    stride = max(1, int(sel_cfg.anchor_step_stride))
    late25_s = (
        (21 if model == "omnigen2" else 22)
        if meta.n_steps == 28
        else max(ps + 1, (3 * meta.n_steps) // 4)
    )
    candidate_starts: set[int] = {s0}
    if sel_cfg.tiered_start_steps:
        candidate_starts.update(int(x) for x in sel_cfg.tiered_start_steps)
    if model != "flux2" and sel_cfg.qwen_fallback_mode == "late25" and late25_s < meta.n_steps:
        candidate_starts.add(late25_s)
    origin_union: set[int] = set()
    for start_k in sorted(candidate_starts):
        raw_k = [s for s in range(start_k, meta.n_steps) if (s - max(0, start_k - 1)) > min_h]
        if stride > 1 and raw_k:
            raw_k = [start_k + ((s - start_k) // stride) * stride for s in raw_k]
        origin_union.update(raw_k)
    needed_steps = tuple(sorted(origin_union)) or ((meta.n_steps - 1,) if model == "flux2" else ())
    needed_calls = tuple(s * meta.branches + b for s in needed_steps for b in range(meta.branches))
    return ps, needed_steps, needed_calls


def _capture_per_arm_r0_bank(
    bundle: dict[str, Any],
    case: dict[str, Any],
    *,
    arm_spec: dict[str, Any],
    k_refs: int,
) -> tuple[Any, GpuSketchBank | None, Any, float, float]:
    """Capture exact per-arm R0 KV bank & measure real R0 capture latency & host RAM."""
    model = bundle["model"]
    meta: _ModelMeta = bundle["meta"]
    rt = bundle["rt"]
    imgs, hashes, ch, cw = resize_case_images(case, resolution=512)
    ps, needed_steps, needed_calls = _needed_steps_calls_for_spec(bundle, arm_spec, k_refs)

    t_r0 = time.perf_counter()
    if model == "flux2":
        c1 = Flux2C1Cache()
        cap = run_flux2_request(
            rt, images=imgs, image_hashes=hashes, prompt=str(case["p1_prompt"]),
            height=ch, width=cw, num_inference_steps=meta.n_steps, seed=0,
            use_c1_cache=True, c1_cache=c1,
            capture_steps=needed_steps, capture_dtype="int8", packed_int8=True,
            capture_sketch_step=ps, capture_sketch_layers=meta.probe_layers,
        )
        r0_s = time.perf_counter() - t_r0
        bank, sk, fe = cap["capture_bank"], cap["sketch_bank"], c1
    elif model == "omnigen2":
        fe = OmniGen2ZeroDriftFrontendCache()
        nat_sched = build_omnigen2_schedule("Native", k_refs, steps=meta.n_steps)
        _, bank, cap_st = rt.generate(
            imgs, str(case["p1_prompt"]), image_hashes=hashes, schedule=nat_sched,
            num_inference_steps=meta.n_steps, capture_cross_calls=needed_calls,
            capture_dtype="int8", packed_int8=True, frontend_cache=fe,
            use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=ps, capture_sketch_layers=meta.probe_layers,
        )
        r0_s = time.perf_counter() - t_r0
        sk = cap_st["sketch_bank"]
    else:
        fe = QwenZeroDriftFrontendCache()
        nat_sched = build_qwen_schedule("Native", k_refs, steps=meta.n_steps, branches=meta.branches)
        _, bank, cap_st = rt.generate(
            imgs, str(case["p1_prompt"]), image_hashes=hashes, schedule=nat_sched,
            capture_cross_calls=needed_calls, capture_dtype="int8", packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=ps, capture_sketch_layers=meta.probe_layers,
        )
        r0_s = time.perf_counter() - t_r0
        sk = cap_st["sketch_bank"]

    bank_mib = round(float(bank.nbytes) / (1024.0**2), 2) if bank is not None else 0.0
    return bank, sk, fe, round(r0_s, 4), bank_mib


def _aggregate_val_or_f36_arm(
    rows: list[dict[str, Any]],
    *,
    arm_name: str,
    base50_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    sub = [r for r in rows if str(r.get("arm")) == arm_name]
    if not sub:
        return {"arm": arm_name, "n": 0}
    lps = [float(r["lpips"]) for r in sub if r.get("lpips") is not None]
    p_info = summarize_psnr_mse(
        [float(r["psnr"]) for r in sub if r.get("psnr") is not None],
        mse_values=[float(r["mse"]) for r in sub if r.get("mse") is not None],
    )
    spds = [float(r["e2e_speedup"]) for r in sub if r.get("e2e_speedup") is not None]
    macs = [float(r["mac_speedup"]) for r in sub if r.get("mac_speedup") is not None]
    h2ds = [float(r.get("h2d_mib", 0.0)) for r in sub]
    r0s = [float(r.get("r0_capture_s", 0.0)) for r in sub if r.get("r0_capture_s") is not None]

    pass04 = sum(1 for v in lps if v <= 0.040)
    pass05 = sum(1 for v in lps if v <= 0.050)
    worst_row = max((r for r in sub if r.get("lpips") is not None), key=lambda r: float(r["lpips"]), default=None)

    base_by_eid = {str(r["eval_id"]): r for r in base50_rows}
    dlpip_c: dict[str, list[float]] = {}
    clip_fields = (
        "clip_t_native", "clip_t_cand", "mean_ref_clip_i_native", "mean_ref_clip_i_cand",
        "min_ref_clip_i_native", "min_ref_clip_i_cand", "clip_sim_to_native",
        "delta_clip_t", "delta_mean_ref_clip_i", "delta_min_ref_clip_i",
    )
    clip_summary: dict[str, float | None] = {}
    for cf in clip_fields:
        vals = [float(r[cf]) for r in sub if r.get(cf) is not None]
        clip_summary[cf] = round(float(statistics.mean(vals)), 4) if vals else None

    for r in sub:
        br = base_by_eid.get(str(r["eval_id"]))
        if br and r.get("lpips") is not None and br.get("lpips") is not None:
            dlpip_c.setdefault(str(r["case_id"]), []).append(float(r["lpips"]) - float(br["lpips"]))

    return {
        "arm": arm_name,
        "n": len(sub),
        "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
        "worst_case_lpips": round(float(worst_row["lpips"]), 4) if worst_row else None,
        "worst_category": str(worst_row.get("category", "")) if worst_row else None,
        "pass_rate_04": round(pass04 / max(1, len(lps)), 4) if lps else None,
        "pass_str_04": f"{pass04}/{len(lps)}" if lps else "-",
        "pass_rate_05": round(pass05 / max(1, len(lps)), 4) if lps else None,
        "pass_str_05": f"{pass05}/{len(lps)}" if lps else "-",
        "psnr_mean": p_info["mse_psnr"],
        "e2e_speedup_mean": round(float(statistics.mean(spds)), 4) if spds else None,
        "e2e_speedup_ratio_of_sums": compute_ratio_of_sums_e2e(sub),
        "mac_speedup_mean": round(float(statistics.mean(macs)), 4) if macs else None,
        "mean_h2d_mib": round(float(statistics.mean(h2ds)), 2) if h2ds else None,
        "mean_r0_capture_s": round(float(statistics.mean(r0s)), 4) if r0s else None,
        "paired_dlpip_vs_base50_ci": cluster_bootstrap_ci(dlpip_c),
        "clip": clip_summary,
    }


def _run_h11_val_gate(cfg: dict[str, Any], *, model: str) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", f"H11_{model}_val_gate"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        qwen_lightning_lora_override=cfg.get("qwen_lightning_lora"),
        flux2_override=cfg.get("flux2_model"),
        omnigen2_override=cfg.get("omnigen2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    mp, lp, skip_res = _check_model_skip_or_path(model, cfg, shard_id, out_dir, env_info)
    if skip_res is not None:
        return skip_res
    assert mp is not None

    cal_scan = _find_cal_scan_result(model, cfg, out_dir)
    cal_cands = list(cal_scan.get("selected_candidates") or [])
    if not cal_cands:
        cal_all_json = Path(str(cal_scan.get("cal12_all_arms_json", "")))
        if cal_all_json.is_file():
            cal_cands = select_val_candidates_from_cal_scan(
                json.loads(cal_all_json.read_text(encoding="utf-8")), model=model
            )
    assert len(cal_cands) <= 3

    val_all = load_multiref_bundle("multiref_holdout12")["cases"]
    val_cases = _select_stratified_cal_cases(val_all, mode="smoke", n_formal=2) if mode == "smoke" else list(val_all)
    n_p = 1 if mode == "smoke" else 2
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    cal_h_val = cal_scan.get("h_cal")
    frozen_h_val = int(cal_h_val) if cal_h_val is not None else None
    cal12_cases_fallback = load_multiref_bundle("multiref_cal12")["cases"]
    val_rows: list[dict[str, Any]] = []
    with GpuLease(gpu_idx, out_dir) as lease:
        bundle = _load_model_bundle(
            model, mp, lp, device=lease.torch_device, cfg=cfg, out_dir=out_dir,
            lpips_m=lpips_m, cal_cases_for_h=cal12_cases_fallback, mode=mode,
            frozen_h_cal=frozen_h_val,
        )
        meta: _ModelMeta = bundle["meta"]
        base50_spec = {
            "kind": "online_cond",
            "selector_cfg": OnlineSelectorConfig.from_dict(
                {
                    **bundle["cross_cfg"].to_dict(),
                    "probe_step": meta.default_probe_step,
                    "reuse_start_cross": meta.base_s0,
                    "within_anchor_step": max(0, meta.base_s0 - 1),
                    "handoff_age": bundle["h_cal"],
                }
            ).to_dict(),
        }
        eval_arms: list[tuple[str, dict[str, Any]]] = [("Aging-Base50", base50_spec)]
        for c in cal_cands:
            eval_arms.append((str(c["target_label"]), dict(c["arm_spec"])))

        try:
            for c in val_cases:
                imgs, hashes, ch, cw = resize_case_images(c, resolution=512)
                k_refs = len(imgs)
                pkeys = ["s1_prompt"] if n_p == 1 else ["s1_prompt", "s2_prompt"]

                # Native references on Val12
                nat_by_p: dict[int, dict[str, Any]] = {}
                for p_idx, pk in enumerate(pkeys):
                    pr = str(c[pk])
                    ev_seed = 1 + p_idx
                    if model == "flux2":
                        nr = run_flux2_request(
                            bundle["rt"], images=imgs, image_hashes=hashes, prompt=pr, height=ch, width=cw,
                            num_inference_steps=meta.n_steps, seed=ev_seed, use_c1_cache=False, uninstrumented=True,
                        )
                        nat_im = nr["image"]
                        nat_tot = float(nr["timings"]["total_request_s"])
                        nat_den = float(nr["timings"]["denoise_s"])
                    elif model == "omnigen2":
                        nat_im, _, ns = bundle["rt"].generate(
                            imgs, pr, image_hashes=hashes,
                            schedule=build_omnigen2_schedule("Native", k_refs, steps=meta.n_steps),
                            num_inference_steps=meta.n_steps, seed=ev_seed, uninstrumented=True,
                        )
                        nat_tot = float(ns["timings"]["total_request_s"])
                        nat_den = float(ns["timings"]["denoise_s"])
                    else:
                        nat_im, _, ns = bundle["rt"].generate(
                            imgs, pr, image_hashes=hashes,
                            schedule=build_qwen_schedule("Native", k_refs, steps=meta.n_steps, branches=meta.branches),
                            seed=ev_seed, uninstrumented=True,
                        )
                        nat_tot = float(ns["timings"]["total_request_s"])
                        nat_den = float(ns["timings"]["denoise_s"])
                    assert nat_im is not None
                    nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
                    nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None
                    nat_by_p[p_idx] = {"nat_im": nat_im, "nat_tot": nat_tot, "nat_den": nat_den, "nat_ct": nat_ct, "nat_ci": nat_ci, "prompt": pr, "seed": ev_seed}
                    val_rows.append(
                        {
                            "eval_id": f"{c['id']}_p{p_idx + 1}",
                            "case_id": c["id"],
                            "category": c.get("task_type", ""),
                            "k_refs": k_refs,
                            "seed": ev_seed,
                            "arm": "Native",
                            "lpips": 0.0,
                            "psnr": 999.0,
                            "ssim": 1.0,
                            "mse": 0.0,
                            "e2e_speedup": 1.0,
                            "denoise_speedup": 1.0,
                            "mac_speedup": 1.0,
                            "total_request_s": round(nat_tot, 4),
                            "denoise_s": round(nat_den, 4),
                            "native_total_request_s": round(nat_tot, 4),
                            "native_denoise_s": round(nat_den, 4),
                            "clip_t_native": nat_ct,
                            "clip_t_cand": nat_ct,
                            "mean_ref_clip_i_native": (statistics.mean(nat_ci) if nat_ci else None),
                            "mean_ref_clip_i_cand": (statistics.mean(nat_ci) if nat_ci else None),
                            "min_ref_clip_i_native": (min(nat_ci) if nat_ci else None),
                            "min_ref_clip_i_cand": (min(nat_ci) if nat_ci else None),
                            "clip_sim_to_native": 1.0,
                            "delta_clip_t": (0.0 if nat_ct is not None else None),
                            "delta_mean_ref_clip_i": (0.0 if nat_ci is not None else None),
                            "delta_min_ref_clip_i": (0.0 if nat_ci is not None else None),
                            "fallback_reason": "none",
                        }
                    )
                    clean_cuda(bundle["dev"])

                # Per-arm real R0 capture & Val12 evaluation
                for arm_lbl, arm_spec in eval_arms:
                    bank, sk_bank, fe, r0_s, bank_mib = _capture_per_arm_r0_bank(
                        bundle, c, arm_spec=arm_spec, k_refs=k_refs
                    )
                    ps_used = (
                        _probe_step_for_s0(model, int(arm_spec["s0"]))
                        if arm_spec["kind"] == "static_cond"
                        else int(arm_spec["selector_cfg"]["probe_step"])
                    )
                    sk_map = {ps_used: sk_bank} if sk_bank is not None else {}
                    try:
                        for p_idx in range(len(pkeys)):
                            ninfo = nat_by_p[p_idx]
                            ast = {
                                "case": c,
                                "imgs": imgs,
                                "hashes": hashes,
                                "ch": ch,
                                "cw": cw,
                                "k_refs": k_refs,
                                "fe": fe,
                                "bank": bank,
                                "sketches": sk_map,
                                **ninfo,
                            }
                            _, _, row = _execute_arm_on_shared_asset(
                                bundle, ast, arm_name=arm_lbl, arm_spec=arm_spec,
                                lpips_m=lpips_m, clip_m=clip_m, eval_id=f"{c['id']}_p{p_idx + 1}",
                            )
                            row["r0_capture_s"] = r0_s
                            row["bank_int8_mib"] = bank_mib
                            val_rows.append(row)
                    finally:
                        if bank is not None and hasattr(bank, "clear"):
                            bank.clear()
                        if sk_bank is not None and hasattr(sk_bank, "clear"):
                            sk_bank.clear()
                        clean_cuda(bundle["dev"])
        finally:
            _close_model_bundle(bundle)

    base50_rows = [r for r in val_rows if r.get("arm") == "Aging-Base50"]
    base50_metrics = _aggregate_val_or_f36_arm(val_rows, arm_name="Aging-Base50", base50_rows=base50_rows)

    frozen_candidates: list[dict[str, Any]] = []
    passed_main_candidates: list[dict[str, Any]] = []
    diagnostic_overcap_candidates: list[dict[str, Any]] = []
    for c in cal_cands:
        t_lbl = str(c["target_label"])
        c_rows = [r for r in val_rows if str(r.get("arm")) == t_lbl]
        mech_rate = sum(1 for r in c_rows if bool(r.get("mechanism_valid", True))) / max(1, len(c_rows))
        vm = _aggregate_val_or_f36_arm(val_rows, arm_name=t_lbl, base50_rows=base50_rows)
        vm["mechanism_valid_rate"] = round(mech_rate, 4)
        g_status, h_lbl, passed_gate = classify_val12_gate_status(t_lbl, vm.get("mean_lpips"), mech_rate)
        entry = {
            "target_label": t_lbl,
            "honest_label": h_lbl,
            "gate_status": g_status,
            "passed_val12_gate": bool(passed_gate),
            "source_arm": c["source_arm"],
            "arm_spec": c["arm_spec"],
            "cal12_metrics": c["cal12_metrics"],
            "val12_metrics": vm,
        }
        frozen_candidates.append(entry)
        if passed_gate:
            passed_main_candidates.append(entry)
        elif g_status == "failed_overcap_diagnostic":
            diagnostic_overcap_candidates.append(entry)

    freeze_obj = {
        "schema": "frozen_expanded_pareto_v3",
        "model": model,
        "model_key": CANONICAL_MODEL_LABELS[model],
        "created_at": utc_now(),
        "mode": mode,
        "val_gate_shard": shard_id,
        "cal_scan_source": str(out_dir.parent / f"H11{ {'qwen':'Q','omnigen2':'O','qwen_lightning8':'QL','flux2':'F'}[model] }_cal_scan" / "result.json"),
        "h_cal": int(bundle["h_cal"]),
        "code_sha256": compute_code_sha256s(_CODE_HASH_PATHS),
        "aging_base50_val12_metrics": base50_metrics,
        "candidates": frozen_candidates,
        "passed_main_candidates": passed_main_candidates,
        "diagnostic_overcap_candidates": diagnostic_overcap_candidates,
    }
    freeze_path = out_dir.parent / f"frozen_expanded_pareto_v3_{model}.json"
    freeze_path.write_text(json.dumps(freeze_obj, indent=2) + "\n", encoding="utf-8")

    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": model,
        "model_key": CANONICAL_MODEL_LABELS[model],
        "mode": mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "frozen_pareto_path": str(freeze_path),
        "aging_base50_val12_metrics": base50_metrics,
        "frozen_candidates": frozen_candidates,
        "rows": val_rows,
        "env": env_info,
    }
    md_lines = [
        f"# {shard_id}: Val12 Gate & Pareto Freeze ({CANONICAL_MODEL_LABELS[model]})",
        "",
        f"- **Frozen Pareto**: `{freeze_path}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "| Target | Honest Label | Gate Status | Mech Valid | N | Mean LPIPS | <=0.04 | <=0.05 | Worst LPIPS (Cat) | E2E Mean | E2E RoS | R0(s) |",
        "|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
        f"| Aging-Base50 | Aging-Base50 | anchor | 1.0 | {base50_metrics['n']} | {base50_metrics.get('mean_lpips')} | "
        f"{base50_metrics.get('pass_str_04')} | {base50_metrics.get('pass_str_05')} | "
        f"{base50_metrics.get('worst_case_lpips')} ({base50_metrics.get('worst_category')}) | "
        f"{base50_metrics.get('e2e_speedup_mean')}x | {base50_metrics.get('e2e_speedup_ratio_of_sums')}x | {base50_metrics.get('mean_r0_capture_s')} |",
    ]
    for fc in frozen_candidates:
        vm = fc["val12_metrics"]
        md_lines.append(
            f"| {fc['target_label']} | {fc['honest_label']} | {fc.get('gate_status')} | {vm.get('mechanism_valid_rate')} | "
            f"{vm['n']} | {vm.get('mean_lpips')} | "
            f"{vm.get('pass_str_04')} | {vm.get('pass_str_05')} | "
            f"{vm.get('worst_case_lpips')} ({vm.get('worst_category')}) | "
            f"{vm.get('e2e_speedup_mean')}x | {vm.get('e2e_speedup_ratio_of_sums')}x | {vm.get('mean_r0_capture_s')} |"
        )
    write_shard_outputs(out_dir, payload, "\n".join(md_lines) + "\n")
    return payload


# ---------------------------------------------------------------------------
# Stage 3: Blind Final36 + R=5 0R vs 1R + 1024 K=3/4 + 3-Bucket Visual Grid
# ---------------------------------------------------------------------------


def _load_frozen_pareto_v3(model: str, cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    fname = f"frozen_expanded_pareto_v3_{model}.json"
    cands = [out_dir.parent / fname]
    if cfg.get("v2_run_dir"):
        cands.append(Path(str(cfg["v2_run_dir"])).expanduser().resolve() / fname)
    if cfg.get("results_root"):
        cands.append(Path(str(cfg["results_root"])).expanduser().resolve() / fname)
    for p in cands:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Missing {fname} for Final36 evaluation (checked {cands})")


def _derive_minimal_ablations(
    bundle: dict[str, Any],
    frozen_candidates: list[dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    """Derive minimal Cond-Only / Noisy-Only ablations from frozen candidates without duplication."""
    meta: _ModelMeta = bundle["meta"]
    base50_sel = OnlineSelectorConfig.from_dict(
        {
            **bundle["cross_cfg"].to_dict(),
            "probe_step": meta.default_probe_step,
            "reuse_start_cross": meta.base_s0,
            "within_anchor_step": max(0, meta.base_s0 - 1),
            "handoff_age": bundle["h_cal"],
        }
    ).to_dict()

    ablations: list[tuple[str, dict[str, Any]]] = []
    seen_specs: set[str] = set()
    for fc in frozen_candidates:
        spec = dict(fc["arm_spec"])
        has_noisy = bool(
            spec.get("noisy_ffn")
            or spec.get("n2_kind")
            or spec.get("flux2_noisy_skip_blocks")
        )
        if has_noisy:
            cond_only_spec = {"kind": spec["kind"]}
            if "selector_cfg" in spec:
                cond_only_spec["selector_cfg"] = spec["selector_cfg"]
            if "s0" in spec:
                cond_only_spec["s0"] = spec["s0"]
            if "handoff_age" in spec:
                cond_only_spec["handoff_age"] = spec["handoff_age"]
            sig_c = json.dumps(cond_only_spec, sort_keys=True)
            if sig_c not in seen_specs:
                seen_specs.add(sig_c)
                ablations.append((f"Ablation-CondOnly-{fc['target_label']}", cond_only_spec))

            noisy_only_spec: dict[str, Any] = {"kind": "online_cond", "selector_cfg": base50_sel}
            for nk in (
                "noisy_ffn",
                "n2_kind",
                "cachedit_cfg",
                "teacache_thresh",
                "flux2_noisy_skip_blocks",
                "flux2_noisy_reuse_steps",
                "flux2_record_step",
                "flux2_noisy_skip_mode",
            ):
                if nk in spec:
                    noisy_only_spec[nk] = spec[nk]
            sig_n = json.dumps(noisy_only_spec, sort_keys=True)
            if sig_n not in seen_specs:
                seen_specs.add(sig_n)
                ablations.append((f"Ablation-NoisyOnly-{fc['target_label']}", noisy_only_spec))
    return ablations[:2]


def _run_h11_final36(cfg: dict[str, Any], *, model: str) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", f"H11_{model}_f36"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        qwen_lightning_lora_override=cfg.get("qwen_lightning_lora"),
        flux2_override=cfg.get("flux2_model"),
        omnigen2_override=cfg.get("omnigen2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    mp, lp, skip_res = _check_model_skip_or_path(model, cfg, shard_id, out_dir, env_info)
    if skip_res is not None:
        return skip_res
    assert mp is not None

    pareto = _load_frozen_pareto_v3(model, cfg, out_dir)
    frozen_cands = list(pareto.get("candidates") or [])
    f36_all = load_multiref_bundle("multiref_final36")["cases"]
    sl = cfg.get("case_slice")
    s0_idx, s1_idx = (int(sl[0]), int(sl[1])) if sl else (0, len(f36_all))
    f36_cases = f36_all[s0_idx:s1_idx]
    if mode == "smoke":
        f36_cases = f36_cases[:2]
    n_p = 1 if mode == "smoke" else 2
    run_extras = bool(cfg.get("run_extras", s0_idx == 0))

    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    vis_dir = out_dir / "visual_samples"
    vis_dir.mkdir(parents=True, exist_ok=True)
    f36_rows: list[dict[str, Any]] = []
    r5_rows: list[dict[str, Any]] = []
    scale_1024_records: list[dict[str, Any]] = []
    swap_spot_records: list[dict[str, Any]] = []
    paired_timing_3x: list[dict[str, Any]] = []
    visual_image_index: dict[tuple[str, str], str] = {}

    pareto_h_val = pareto.get("h_cal")
    frozen_h_f36 = int(pareto_h_val) if pareto_h_val is not None else None
    cal12_cases_f36 = load_multiref_bundle("multiref_cal12")["cases"]
    with GpuLease(gpu_idx, out_dir) as lease:
        bundle = _load_model_bundle(
            model, mp, lp, device=lease.torch_device, cfg=cfg, out_dir=out_dir,
            lpips_m=lpips_m, cal_cases_for_h=cal12_cases_f36, mode=mode,
            frozen_h_cal=frozen_h_f36,
        )
        meta: _ModelMeta = bundle["meta"]
        base50_spec = {
            "kind": "online_cond",
            "selector_cfg": OnlineSelectorConfig.from_dict(
                {
                    **bundle["cross_cfg"].to_dict(),
                    "probe_step": meta.default_probe_step,
                    "reuse_start_cross": meta.base_s0,
                    "within_anchor_step": max(0, meta.base_s0 - 1),
                    "handoff_age": bundle["h_cal"],
                }
            ).to_dict(),
        }
        eval_arms: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
            ("Aging-Base50", base50_spec, {"target_label": "Aging-Base50", "honest_label": "Aging-Base50", "is_diagnostic_overcap": False})
        ]
        seen_arm_sigs = {json.dumps(base50_spec, sort_keys=True)}
        passed_fcs = [
            fc for fc in frozen_cands
            if str(fc.get("gate_status", "")) != "failed_mechanism_invalid"
            and bool(fc.get("passed_val12_gate", True))
        ]
        diag_fcs = [
            fc for fc in frozen_cands
            if str(fc.get("gate_status", "")) == "failed_overcap_diagnostic"
        ][:1]
        for fc in passed_fcs:
            lbl = str(fc["honest_label"])
            if lbl in [a[0] for a in eval_arms]:
                lbl = f"{lbl}_{fc['target_label']}"
            eval_arms.append((lbl, dict(fc["arm_spec"]), {"target_label": fc["target_label"], "honest_label": fc["honest_label"], "is_diagnostic_overcap": False}))
            seen_arm_sigs.add(json.dumps(fc["arm_spec"], sort_keys=True))
        for ab_lbl, ab_spec in _derive_minimal_ablations(bundle, passed_fcs or frozen_cands):
            sig = json.dumps(ab_spec, sort_keys=True)
            if sig not in seen_arm_sigs:
                seen_arm_sigs.add(sig)
                eval_arms.append((ab_lbl, ab_spec, {"target_label": ab_lbl, "honest_label": ab_lbl, "is_diagnostic_overcap": False}))
        for fc_d in diag_fcs:
            sig_d = json.dumps(fc_d["arm_spec"], sort_keys=True)
            if sig_d in seen_arm_sigs:
                continue
            d_lbl = str(fc_d["honest_label"])
            if not d_lbl.startswith("Diagnostic-OverCap-"):
                d_lbl = f"Diagnostic-OverCap-{fc_d['target_label']}"
            eval_arms.append((d_lbl, dict(fc_d["arm_spec"]), {"target_label": fc_d["target_label"], "honest_label": d_lbl, "is_diagnostic_overcap": True}))
            seen_arm_sigs.add(sig_d)

        try:
            for c in f36_cases:
                imgs, hashes, ch, cw = resize_case_images(c, resolution=512)
                k_refs = len(imgs)
                prompts = synthesize_r3_prompts(c)[:n_p]
                nat_by_p: dict[int, dict[str, Any]] = {}
                for p_idx, pr in enumerate(prompts):
                    ev_seed = 1 + p_idx
                    eid = f"{c['id']}_r{p_idx + 1}"
                    if model == "flux2":
                        nr = run_flux2_request(
                            bundle["rt"], images=imgs, image_hashes=hashes, prompt=pr, height=ch, width=cw,
                            num_inference_steps=meta.n_steps, seed=ev_seed, use_c1_cache=False, uninstrumented=True,
                        )
                        nat_im = nr["image"]
                        nat_tot = float(nr["timings"]["total_request_s"])
                        nat_den = float(nr["timings"]["denoise_s"])
                    elif model == "omnigen2":
                        nat_im, _, ns = bundle["rt"].generate(
                            imgs, pr, image_hashes=hashes,
                            schedule=build_omnigen2_schedule("Native", k_refs, steps=meta.n_steps),
                            num_inference_steps=meta.n_steps, seed=ev_seed, uninstrumented=True,
                        )
                        nat_tot = float(ns["timings"]["total_request_s"])
                        nat_den = float(ns["timings"]["denoise_s"])
                    else:
                        nat_im, _, ns = bundle["rt"].generate(
                            imgs, pr, image_hashes=hashes,
                            schedule=build_qwen_schedule("Native", k_refs, steps=meta.n_steps, branches=meta.branches),
                            seed=ev_seed, uninstrumented=True,
                        )
                        nat_tot = float(ns["timings"]["total_request_s"])
                        nat_den = float(ns["timings"]["denoise_s"])
                    assert nat_im is not None
                    nat_path = vis_dir / f"{eid}__Native.png"
                    nat_im.save(nat_path)
                    visual_image_index[(eid, "Native")] = str(nat_path)
                    nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
                    nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None
                    nat_by_p[p_idx] = {
                        "eval_id": eid, "round_idx": p_idx + 1, "nat_im": nat_im, "nat_tot": nat_tot,
                        "nat_den": nat_den, "nat_ct": nat_ct, "nat_ci": nat_ci, "prompt": pr, "seed": ev_seed,
                    }
                    clean_cuda(bundle["dev"])

                for arm_lbl, arm_spec, lbl_meta in eval_arms:
                    bank, sk_bank, fe, r0_s, bank_mib = _capture_per_arm_r0_bank(
                        bundle, c, arm_spec=arm_spec, k_refs=k_refs
                    )
                    ps_used = (
                        _probe_step_for_s0(model, int(arm_spec["s0"]))
                        if arm_spec["kind"] == "static_cond"
                        else int(arm_spec["selector_cfg"]["probe_step"])
                    )
                    sk_map = {ps_used: sk_bank} if sk_bank is not None else {}
                    try:
                        for p_idx in range(len(prompts)):
                            ninfo = nat_by_p[p_idx]
                            ast = {
                                "case": c, "imgs": imgs, "hashes": hashes, "ch": ch, "cw": cw,
                                "k_refs": k_refs, "fe": fe, "bank": bank, "sketches": sk_map, **ninfo,
                            }
                            cand_im, _, row = _execute_arm_on_shared_asset(
                                bundle, ast, arm_name=arm_lbl, arm_spec=arm_spec,
                                lpips_m=lpips_m, clip_m=clip_m, eval_id=ninfo["eval_id"], round_idx=ninfo["round_idx"],
                            )
                            row["r0_capture_s"] = r0_s
                            row["bank_int8_mib"] = bank_mib
                            row["target_label"] = lbl_meta["target_label"]
                            row["honest_label"] = lbl_meta["honest_label"]
                            row["is_diagnostic_overcap"] = bool(lbl_meta.get("is_diagnostic_overcap", False))
                            row["resolution"] = 512
                            cand_path = vis_dir / f"{ninfo['eval_id']}__{arm_lbl.replace('/', '_')}.png"
                            cand_im.save(cand_path)
                            visual_image_index[(ninfo["eval_id"], arm_lbl)] = str(cand_path)
                            f36_rows.append(row)
                    finally:
                        if bank is not None and hasattr(bank, "clear"):
                            bank.clear()
                        if sk_bank is not None and hasattr(sk_bank, "clear"):
                            sk_bank.clear()
                        clean_cuda(bundle["dev"])

            # Extras on _a (or H11F_f36): R=5, 1024 K=3/4, real dynamic swap, 3x paired timing, visual contact sheets
            if run_extras:
                dev6_cases = load_multiref_bundle("multiref_dev6")["cases"]
                r5_targets = (
                    [c for c in dev6_cases if c["id"] == "dev_mo2"][:1]
                    if mode == "smoke"
                    else [c for c in dev6_cases if c["id"] in _R5_CASE_IDS]
                )
                n_rounds = 3 if mode == "smoke" else 5
                primary_fc = passed_fcs[0] if passed_fcs else {"arm_spec": base50_spec, "honest_label": "Aging-Base50"}
                prim_lbl = str(primary_fc["honest_label"])
                prim_spec = json.loads(json.dumps(primary_fc["arm_spec"]))
                spec_0r = json.loads(json.dumps(prim_spec))
                spec_1r = json.loads(json.dumps(prim_spec))
                ref_step = 16 if meta.n_steps == 28 else (5 if meta.n_steps == 8 else None)
                if spec_0r.get("kind") == "online_cond":
                    spec_0r["selector_cfg"]["refresh_steps"] = []
                    spec_1r["selector_cfg"]["refresh_steps"] = []
                    if ref_step is not None:
                        spec_1r["selector_cfg"]["refresh_steps"] = [ref_step]
                        r5_cmp_type = "0R_vs_1R"
                        var1_lbl = "1R"
                    elif model == "flux2":
                        spec_1r["selector_cfg"]["handoff_age"] = max(0, int(spec_1r["selector_cfg"].get("handoff_age", 0)) + 1)
                        r5_cmp_type = "flux2_handoff_age_plus1"
                        var1_lbl = "Handoff+1"
                    else:
                        r5_cmp_type = "0R_vs_1R"
                        var1_lbl = "1R"
                else:
                    spec_0r["refresh_steps"] = []
                    spec_1r["refresh_steps"] = []
                    if ref_step is not None:
                        spec_1r["refresh_steps"] = [ref_step]
                        r5_cmp_type = "0R_vs_1R"
                        var1_lbl = "1R"
                    elif model == "flux2":
                        spec_1r["handoff_age"] = max(0, int(spec_1r.get("handoff_age", bundle["h_cal"])) + 1)
                        r5_cmp_type = "flux2_handoff_age_plus1"
                        var1_lbl = "Handoff+1"
                    else:
                        r5_cmp_type = "0R_vs_1R"
                        var1_lbl = "1R"

                r5_variants: list[tuple[str, str, str, str, dict[str, Any]]] = [
                    (f"R5-{prim_lbl}-0R", prim_lbl, "0R", r5_cmp_type, spec_0r),
                    (f"R5-{prim_lbl}-{var1_lbl}", prim_lbl, var1_lbl, r5_cmp_type, spec_1r),
                ]
                if prim_lbl != "Aging-Base50":
                    r5_variants.append(("R5-Aging-Base50", "Aging-Base50", "Base50", "anchor", base50_spec))

                for c in r5_targets:
                    imgs, hashes, ch, cw = resize_case_images(c, resolution=512)
                    k_refs = len(imgs)
                    prompts_r5 = synthesize_r5_prompts(c)[:n_rounds]
                    nat_imgs, nat_times, nat_den_times, nat_cts, nat_cis = [], [], [], [], []
                    for r_i, pr in enumerate(prompts_r5):
                        if model == "flux2":
                            nr = run_flux2_request(
                                bundle["rt"], images=imgs, image_hashes=hashes, prompt=pr, height=ch, width=cw,
                                num_inference_steps=meta.n_steps, seed=r_i, use_c1_cache=False, uninstrumented=True,
                            )
                            im_n = nr["image"]
                            t_n = float(nr["timings"]["total_request_s"])
                            d_n = float(nr["timings"]["denoise_s"])
                        elif model == "omnigen2":
                            im_n, _, sn = bundle["rt"].generate(
                                imgs, pr, image_hashes=hashes,
                                schedule=build_omnigen2_schedule("Native", k_refs, steps=meta.n_steps),
                                num_inference_steps=meta.n_steps, seed=r_i, uninstrumented=True,
                            )
                            t_n = float(sn["timings"]["total_request_s"])
                            d_n = float(sn["timings"]["denoise_s"])
                        else:
                            im_n, _, sn = bundle["rt"].generate(
                                imgs, pr, image_hashes=hashes,
                                schedule=build_qwen_schedule("Native", k_refs, steps=meta.n_steps, branches=meta.branches),
                                seed=r_i, uninstrumented=True,
                            )
                            t_n = float(sn["timings"]["total_request_s"])
                            d_n = float(sn["timings"]["denoise_s"])
                        assert im_n is not None
                        nat_imgs.append(im_n)
                        nat_times.append(t_n)
                        nat_den_times.append(d_n)
                        nat_cts.append(clip_m.text_image_sim(im_n, pr) if clip_m.available else None)
                        nat_cis.append(clip_m.per_ref_subject_sims(im_n, imgs) if clip_m.available else None)
                        clean_cuda(bundle["dev"])

                    cum_nat = float(sum(nat_times))
                    for r5_arm_name, r5_base_arm, r5_var, cmp_type_r, var_spec in r5_variants:
                        bank, sk_bank, fe, r0_s, bank_mib = _capture_per_arm_r0_bank(
                            bundle, {**c, "p1_prompt": prompts_r5[0]}, arm_spec=var_spec, k_refs=k_refs
                        )
                        ps_used = (
                            _probe_step_for_s0(model, int(var_spec["s0"]))
                            if var_spec["kind"] == "static_cond"
                            else int(var_spec["selector_cfg"]["probe_step"])
                        )
                        sk_map = {ps_used: sk_bank} if sk_bank is not None else {}
                        arm_times = [r0_s]
                        mac_spds = [1.0]
                        psnrs: list[float] = []
                        mses: list[float] = []
                        exacts: list[bool] = []
                        lps: list[float] = []
                        dcts: list[float] = []
                        dcis: list[float] = []
                        fb_cnt = 0
                        try:
                            for r_i in range(1, n_rounds):
                                ast = {
                                    "case": c, "imgs": imgs, "hashes": hashes, "ch": ch, "cw": cw, "k_refs": k_refs,
                                    "fe": fe, "bank": bank, "sketches": sk_map,
                                    "nat_im": nat_imgs[r_i], "nat_tot": nat_times[r_i], "nat_den": nat_den_times[r_i],
                                    "nat_ct": nat_cts[r_i], "nat_ci": nat_cis[r_i],
                                    "prompt": prompts_r5[r_i], "seed": r_i,
                                }
                                _, _, row_r = _execute_arm_on_shared_asset(
                                    bundle, ast, arm_name=r5_arm_name, arm_spec=var_spec,
                                    lpips_m=lpips_m, clip_m=clip_m, eval_id=f"{c['id']}_r5_{r_i}", round_idx=r_i,
                                )
                                arm_times.append(float(row_r["total_request_s"]))
                                mac_spds.append(float(row_r["mac_speedup"]))
                                if row_r.get("fallback_mode") in ("late25", "full_fresh"):
                                    fb_cnt += 1
                                psnrs.append(float(row_r["psnr"]))
                                mses.append(float(row_r["mse"]))
                                exacts.append(bool(float(row_r["mse"]) == 0.0))
                                if row_r.get("lpips") is not None:
                                    lps.append(float(row_r["lpips"]))
                                if row_r.get("delta_clip_t") is not None:
                                    dcts.append(float(row_r["delta_clip_t"]))
                                if row_r.get("delta_mean_ref_clip_i") is not None:
                                    dcis.append(float(row_r["delta_mean_ref_clip_i"]))
                            r5_row = _build_r5_row(
                                model=meta.model_key, case_id=c["id"], k_refs=k_refs, n_rounds=n_rounds,
                                arm=r5_arm_name, cum_nat=cum_nat, arm_times=arm_times, nat_times=nat_times,
                                psnrs=psnrs, mses=mses, exacts=exacts, lps=lps, dcts=dcts, dcis=dcis,
                                mac_spds=mac_spds, fb_cnt=fb_cnt, eval_rounds=max(1, n_rounds - 1),
                            )
                            r5_row["r5_base_arm"] = r5_base_arm
                            r5_row["r5_variant"] = r5_var
                            r5_row["r5_comparison_type"] = cmp_type_r
                            r5_row["r0_capture_s"] = r0_s
                            r5_row["bank_int8_mib"] = bank_mib
                            r5_rows.append(r5_row)
                        finally:
                            if bank is not None and hasattr(bank, "clear"):
                                bank.clear()
                            if sk_bank is not None and hasattr(sk_bank, "clear"):
                                sk_bank.clear()
                            clean_cuda(bundle["dev"])

                # 1024 K=3/4 scaling spot check: Base50 + up to 2 passed frozen arms (skip safely on OOM)
                wf = load_waterfall_bundle()
                wf_targets = [c for c in wf["cases"] if len(c.get("images") or []) in ((3,) if mode == "smoke" else (3, 4))][: (1 if mode == "smoke" else 2)]
                scale_arms: list[tuple[str, dict[str, Any]]] = [("Scale1024-Base50", base50_spec)]
                for fc in passed_fcs[:2]:
                    s_lbl = f"Scale1024-{fc['honest_label']}"
                    if s_lbl not in [a[0] for a in scale_arms]:
                        scale_arms.append((s_lbl, dict(fc["arm_spec"])))

                for wc in wf_targets:
                    w_imgs = [r["variants"]["1024"]["image"] for r in wc["images"]]
                    w_hashes = [r["variants"]["1024"]["rgb_sha"] for r in wc["images"]]
                    k_w = len(w_imgs)
                    p0_w = str(wc["prompts"]["P1"]).strip()
                    p1_w = f"{p0_w} {str(wc['prompts']['P2_local']).strip()}"
                    fake_case = {"id": f"{wc['id']}_1024", "task_type": "scale_1024", "p1_prompt": p0_w, "images": [{"image": im, "rgb_sha": sh} for im, sh in zip(w_imgs, w_hashes)]}
                    old_h, old_w = (int(bundle["rt"].height), int(bundle["rt"].width)) if model != "flux2" else (512, 512)
                    try:
                        if model != "flux2":
                            bundle["rt"].height = 1024
                            bundle["rt"].width = 1024
                        if model == "flux2":
                            nr_w = run_flux2_request(
                                bundle["rt"], images=w_imgs, image_hashes=w_hashes, prompt=p1_w, height=1024, width=1024,
                                num_inference_steps=meta.n_steps, seed=1, use_c1_cache=False, uninstrumented=True,
                            )
                            nat_w_im, nat_w_tot, nat_w_den = nr_w["image"], float(nr_w["timings"]["total_request_s"]), float(nr_w["timings"]["denoise_s"])
                        elif model == "omnigen2":
                            nsc = build_omnigen2_schedule("Native", k_w, steps=meta.n_steps)
                            nat_w_im, _, nst = bundle["rt"].generate(w_imgs, p1_w, image_hashes=w_hashes, schedule=nsc, num_inference_steps=meta.n_steps, seed=1, uninstrumented=True)
                            nat_w_tot, nat_w_den = float(nst["timings"]["total_request_s"]), float(nst["timings"]["denoise_s"])
                        else:
                            nsc = build_qwen_schedule("Native", k_w, steps=meta.n_steps, branches=meta.branches)
                            nat_w_im, _, nst = bundle["rt"].generate(w_imgs, p1_w, image_hashes=w_hashes, schedule=nsc, seed=1, uninstrumented=True)
                            nat_w_tot, nat_w_den = float(nst["timings"]["total_request_s"]), float(nst["timings"]["denoise_s"])

                        assert nat_w_im is not None
                        nat_w_ct = clip_m.text_image_sim(nat_w_im, p1_w) if clip_m.available else None
                        nat_w_ci = clip_m.per_ref_subject_sims(nat_w_im, w_imgs) if clip_m.available else None
                        np_w = vis_dir / f"{wc['id']}_1024__Native.png"
                        nat_w_im.save(np_w)
                        visual_image_index[(f"{wc['id']}_1024", "Native")] = str(np_w)
                        clean_cuda(bundle["dev"])

                        for s_lbl, s_spec in scale_arms:
                            bk_w = None
                            sk_w = None
                            try:
                                ps_s, ns_s, nc_s = _needed_steps_calls_for_spec(bundle, s_spec, k_w)
                                t_r0_w = time.perf_counter()
                                if model == "flux2":
                                    fe_w = Flux2C1Cache()
                                    cap_w = run_flux2_request(
                                        bundle["rt"], images=w_imgs, image_hashes=w_hashes, prompt=p0_w, height=1024, width=1024,
                                        num_inference_steps=meta.n_steps, seed=0, use_c1_cache=True, c1_cache=fe_w,
                                        capture_steps=ns_s, capture_dtype="int8", packed_int8=True,
                                        capture_sketch_step=ps_s, capture_sketch_layers=meta.probe_layers,
                                    )
                                    bk_w, sk_w = cap_w["capture_bank"], cap_w["sketch_bank"]
                                elif model == "omnigen2":
                                    fe_w = OmniGen2ZeroDriftFrontendCache()
                                    _, bk_w, cst = bundle["rt"].generate(
                                        w_imgs, p0_w, image_hashes=w_hashes, schedule=nsc, num_inference_steps=meta.n_steps,
                                        capture_cross_calls=nc_s, capture_dtype="int8", packed_int8=True,
                                        frontend_cache=fe_w, use_c1_cache=True, use_c2_vit_cache=True,
                                        populate_frontend_cache=True, seed=0, capture_sketch_step=ps_s, capture_sketch_layers=meta.probe_layers,
                                    )
                                    sk_w = cst["sketch_bank"]
                                else:
                                    fe_w = QwenZeroDriftFrontendCache()
                                    _, bk_w, cst = bundle["rt"].generate(
                                        w_imgs, p0_w, image_hashes=w_hashes, schedule=nsc,
                                        capture_cross_calls=nc_s, capture_dtype="int8", packed_int8=True,
                                        frontend_cache=fe_w, use_c1_cache=True, use_c2_vit_cache=True,
                                        populate_frontend_cache=True, seed=0, capture_sketch_step=ps_s, capture_sketch_layers=meta.probe_layers,
                                    )
                                    sk_w = cst["sketch_bank"]
                                r0_w_s = round(time.perf_counter() - t_r0_w, 4)
                                bank_w_mib = round(float(bk_w.nbytes) / (1024.0**2), 2) if bk_w is not None else 0.0
                                ast_w = {
                                    "case": fake_case, "imgs": w_imgs, "hashes": w_hashes, "ch": 1024, "cw": 1024, "k_refs": k_w,
                                    "fe": fe_w, "bank": bk_w, "sketches": ({ps_s: sk_w} if sk_w is not None else {}),
                                    "nat_im": nat_w_im, "nat_tot": nat_w_tot, "nat_den": nat_w_den,
                                    "nat_ct": nat_w_ct, "nat_ci": nat_w_ci, "prompt": p1_w, "seed": 1,
                                }
                                cand_w_im, _, row_w = _execute_arm_on_shared_asset(
                                    bundle, ast_w, arm_name=s_lbl, arm_spec=s_spec,
                                    lpips_m=lpips_m, clip_m=clip_m, eval_id=f"{wc['id']}_1024",
                                )
                                row_w["resolution"] = 1024
                                row_w["r0_capture_s"] = r0_w_s
                                row_w["bank_int8_mib"] = bank_w_mib
                                cp_w = vis_dir / f"{wc['id']}_1024__{s_lbl.replace('/', '_')}.png"
                                cand_w_im.save(cp_w)
                                visual_image_index[(f"{wc['id']}_1024", s_lbl)] = str(cp_w)
                                f36_rows.append(row_w)
                                scale_1024_records.append(
                                    {
                                        "status": "ok",
                                        "case_id": wc["id"],
                                        "eval_id": f"{wc['id']}_1024",
                                        "k_refs": k_w,
                                        "resolution": 1024,
                                        "arm": s_lbl,
                                        "lpips": row_w.get("lpips"),
                                        "psnr": row_w.get("psnr"),
                                        "e2e_speedup": row_w.get("e2e_speedup"),
                                        "mac_speedup": row_w.get("mac_speedup"),
                                        "clip_t_cand": row_w.get("clip_t_cand"),
                                        "mean_ref_clip_i_cand": row_w.get("mean_ref_clip_i_cand"),
                                        "delta_clip_t": row_w.get("delta_clip_t"),
                                        "delta_mean_ref_clip_i": row_w.get("delta_mean_ref_clip_i"),
                                        "r0_capture_s": r0_w_s,
                                        "bank_int8_mib": bank_w_mib,
                                    }
                                )
                            except Exception as exc_arm:
                                if isinstance(exc_arm, torch.OutOfMemoryError) or "out of memory" in str(exc_arm).lower():
                                    clean_cuda(bundle["dev"])
                                    scale_1024_records.append(
                                        {
                                            "status": "skipped_oom",
                                            "case_id": wc["id"],
                                            "eval_id": f"{wc['id']}_1024",
                                            "k_refs": k_w,
                                            "resolution": 1024,
                                            "arm": s_lbl,
                                            "warning": repr(exc_arm),
                                        }
                                    )
                                else:
                                    raise
                            finally:
                                if bk_w is not None and hasattr(bk_w, "clear"):
                                    bk_w.clear()
                                if sk_w is not None and hasattr(sk_w, "clear"):
                                    sk_w.clear()
                                clean_cuda(bundle["dev"])
                    except Exception as exc:
                        if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower():
                            clean_cuda(bundle["dev"])
                            scale_1024_records.append(
                                {"status": "skipped_oom", "case_id": wc["id"], "k_refs": k_w, "resolution": 1024, "arm": "Native", "warning": repr(exc)}
                            )
                        else:
                            raise
                    finally:
                        if model != "flux2":
                            bundle["rt"].height = old_h
                            bundle["rt"].width = old_w
                        clean_cuda(bundle["dev"])

                # Real dynamic tail-swap spot check (excluded from 72-pt f36_only_rows)
                if wf.get("swap_pairs"):
                    sp = wf["swap_pairs"][0]
                    k_s = int(sp["k"])
                    base_nodes = [sp["A"], sp["B"]] + ([sp["C"]] if k_s == 3 else [])
                    sw_key = "C_prime" if k_s == 3 else "B_prime"
                    sw_idx = k_s - 1
                    sw_nodes = list(base_nodes)
                    sw_nodes[sw_idx] = sp[sw_key]
                    src_imgs = [n["variants"]["512"]["image"] for n in base_nodes]
                    src_hashes = [n["variants"]["512"]["rgb_sha"] for n in base_nodes]
                    tgt_imgs = [n["variants"]["512"]["image"] for n in sw_nodes]
                    tgt_hashes = [n["variants"]["512"]["rgb_sha"] for n in sw_nodes]
                    old_img = base_nodes[sw_idx]["variants"]["512"]["image"]
                    new_img = sp[sw_key]["variants"]["512"]["image"]
                    p_src = str(sp["prompt_round1"]).strip()
                    p_tgt = str(sp["tail_swap_prompt"]).strip()
                    swap_id = str(sp.get("swap_id", "swap0"))
                    swap_eid = f"{swap_id}_tail_swap"
                    unchanged = [k for k in range(k_s) if k != sw_idx]
                    unchanged_map = {k: k for k in unchanged}
                    src_case = {
                        "id": f"{swap_id}_src",
                        "task_type": "dynamic_swap",
                        "p1_prompt": p_src,
                        "images": [{"image": im, "rgb_sha": sh} for im, sh in zip(src_imgs, src_hashes)],
                    }
                    tgt_case = {
                        "id": swap_eid,
                        "task_type": "dynamic_swap",
                        "p1_prompt": p_tgt,
                        "images": [{"image": im, "rgb_sha": sh} for im, sh in zip(tgt_imgs, tgt_hashes)],
                    }
                    if model == "flux2":
                        nsr = run_flux2_request(
                            bundle["rt"], images=tgt_imgs, image_hashes=tgt_hashes, prompt=p_tgt, height=512, width=512,
                            num_inference_steps=meta.n_steps, seed=1, use_c1_cache=False, uninstrumented=True,
                        )
                        nat_s_im = nsr["image"]
                        nat_s_tot = float(nsr["timings"]["total_request_s"])
                        nat_s_den = float(nsr["timings"]["denoise_s"])
                    elif model == "omnigen2":
                        nat_s_im, _, nss = bundle["rt"].generate(
                            tgt_imgs, p_tgt, image_hashes=tgt_hashes,
                            schedule=build_omnigen2_schedule("Native", k_s, steps=meta.n_steps),
                            num_inference_steps=meta.n_steps, seed=1, uninstrumented=True,
                        )
                        nat_s_tot = float(nss["timings"]["total_request_s"])
                        nat_s_den = float(nss["timings"]["denoise_s"])
                    else:
                        nat_s_im, _, nss = bundle["rt"].generate(
                            tgt_imgs, p_tgt, image_hashes=tgt_hashes,
                            schedule=build_qwen_schedule("Native", k_s, steps=meta.n_steps, branches=meta.branches),
                            seed=1, uninstrumented=True,
                        )
                        nat_s_tot = float(nss["timings"]["total_request_s"])
                        nat_s_den = float(nss["timings"]["denoise_s"])
                    assert nat_s_im is not None
                    nat_s_ct = clip_m.text_image_sim(nat_s_im, p_tgt) if clip_m.available else None
                    nat_s_ci = clip_m.per_ref_subject_sims(nat_s_im, tgt_imgs) if clip_m.available else None
                    clip_old_nat = clip_m(nat_s_im, old_img) if clip_m.available else None
                    clip_new_nat = clip_m(nat_s_im, new_img) if clip_m.available else None
                    np_s = vis_dir / f"{swap_eid}__Native.png"
                    nat_s_im.save(np_s)
                    visual_image_index[(swap_eid, "Native")] = str(np_s)
                    clean_cuda(bundle["dev"])

                    swap_arms: list[tuple[str, dict[str, Any]]] = [("Swap-Base50", base50_spec)]
                    if prim_lbl != "Aging-Base50":
                        swap_arms.append((f"Swap-{prim_lbl}", prim_spec))
                    for sw_lbl, sw_spec in swap_arms:
                        bank0 = sk0 = bank_sw = sk_sw = None
                        try:
                            bank0, sk0, fe_sw, r0_sw_s, bank_sw_mib = _capture_per_arm_r0_bank(
                                bundle, src_case, arm_spec=sw_spec, k_refs=k_s
                            )
                            ps_sw, _, _ = _needed_steps_calls_for_spec(bundle, sw_spec, k_s)
                            bank_sw = remap_kv_bank_refs(bank0, unchanged_map) if bank0 is not None else None
                            sk_sw = remap_sketch_bank_refs(sk0, unchanged_map) if sk0 is not None else None
                            ast_s = {
                                "case": tgt_case, "imgs": tgt_imgs, "hashes": tgt_hashes, "ch": 512, "cw": 512,
                                "k_refs": k_s, "fe": fe_sw, "bank": bank_sw,
                                "sketches": ({ps_sw: sk_sw} if sk_sw is not None else {}),
                                "nat_im": nat_s_im, "nat_tot": nat_s_tot, "nat_den": nat_s_den,
                                "nat_ct": nat_s_ct, "nat_ci": nat_s_ci, "prompt": p_tgt, "seed": 1,
                            }
                            eff_sw_spec = (
                                {**sw_spec, "reuse_refs": list(unchanged)}
                                if sw_spec.get("kind") == "static_cond"
                                else sw_spec
                            )
                            cand_s_im, _, row_s = _execute_arm_on_shared_asset(
                                bundle, ast_s, arm_name=sw_lbl, arm_spec=eff_sw_spec,
                                lpips_m=lpips_m, clip_m=clip_m, eval_id=swap_eid,
                            )
                            c_old = clip_m(cand_s_im, old_img) if clip_m.available else None
                            c_new = clip_m(cand_s_im, new_img) if clip_m.available else None
                            row_s["is_swap"] = True
                            row_s["is_swap_spot"] = True
                            row_s["swap_id"] = swap_id
                            row_s["direction"] = "tail_swap"
                            row_s["resolution"] = 512
                            row_s["r0_capture_s"] = r0_sw_s
                            row_s["bank_int8_mib"] = bank_sw_mib
                            row_s["ghost_dclip"] = (
                                round(c_old - clip_old_nat, 4) if (c_old is not None and clip_old_nat is not None) else None
                            )
                            row_s["new_ref_dclip"] = (
                                round(c_new - clip_new_nat, 4) if (c_new is not None and clip_new_nat is not None) else None
                            )
                            cp_s = vis_dir / f"{swap_eid}__{sw_lbl.replace('/', '_')}.png"
                            cand_s_im.save(cp_s)
                            visual_image_index[(swap_eid, sw_lbl)] = str(cp_s)
                            swap_spot_records.append(row_s)
                        finally:
                            for bk_tmp in (bank_sw, sk_sw, bank0, sk0):
                                if bk_tmp is not None and hasattr(bk_tmp, "clear"):
                                    bk_tmp.clear()
                            clean_cuda(bundle["dev"])

                # 3x interleaved paired timing spot check (rotating order across Native, Base50, primary passed arm)
                timing_cases = f36_cases[: (1 if mode == "smoke" else 2)]
                timing_arms: list[tuple[str, dict[str, Any] | None]] = [("Native", None), ("Aging-Base50", base50_spec)]
                if prim_lbl != "Aging-Base50":
                    timing_arms.append((prim_lbl, prim_spec))
                for tc in timing_cases:
                    t_imgs, t_hashes, t_ch, t_cw = resize_case_images(tc, resolution=512)
                    k_t = len(t_imgs)
                    p_t = synthesize_r3_prompts(tc)[0]
                    t_banks: dict[str, tuple[Any, GpuSketchBank | None, Any, int]] = {}
                    try:
                        for t_lbl, t_spec in timing_arms:
                            if t_spec is None:
                                continue
                            bk_t, sk_t, fe_t, _, _ = _capture_per_arm_r0_bank(bundle, tc, arm_spec=t_spec, k_refs=k_t)
                            ps_t, _, _ = _needed_steps_calls_for_spec(bundle, t_spec, k_t)
                            t_banks[t_lbl] = (bk_t, sk_t, fe_t, ps_t)
                        for rep_i in range(3):
                            rot = rep_i % len(timing_arms)
                            order = timing_arms[rot:] + timing_arms[:rot]
                            rep_recs: list[dict[str, Any]] = []
                            nat_rep_tot: float | None = None
                            for pos_i, (t_lbl, t_spec) in enumerate(order):
                                if t_spec is None:
                                    if model == "flux2":
                                        nt = run_flux2_request(
                                            bundle["rt"], images=t_imgs, image_hashes=t_hashes, prompt=p_t, height=t_ch, width=t_cw,
                                            num_inference_steps=meta.n_steps, seed=1, use_c1_cache=False, uninstrumented=True,
                                        )
                                        tot_t = float(nt["timings"]["total_request_s"])
                                        den_t = float(nt["timings"]["denoise_s"])
                                    elif model == "omnigen2":
                                        _, _, nst_t = bundle["rt"].generate(
                                            t_imgs, p_t, image_hashes=t_hashes,
                                            schedule=build_omnigen2_schedule("Native", k_t, steps=meta.n_steps),
                                            num_inference_steps=meta.n_steps, seed=1, uninstrumented=True,
                                        )
                                        tot_t = float(nst_t["timings"]["total_request_s"])
                                        den_t = float(nst_t["timings"]["denoise_s"])
                                    else:
                                        _, _, nst_t = bundle["rt"].generate(
                                            t_imgs, p_t, image_hashes=t_hashes,
                                            schedule=build_qwen_schedule("Native", k_t, steps=meta.n_steps, branches=meta.branches),
                                            seed=1, uninstrumented=True,
                                        )
                                        tot_t = float(nst_t["timings"]["total_request_s"])
                                        den_t = float(nst_t["timings"]["denoise_s"])
                                    nat_rep_tot = tot_t
                                    rep_recs.append(
                                        {
                                            "case_id": tc["id"], "k_refs": k_t, "repeat_idx": rep_i, "order_pos": pos_i,
                                            "arm": t_lbl, "total_request_s": round(tot_t, 4), "denoise_s": round(den_t, 4),
                                        }
                                    )
                                else:
                                    bk_t, sk_t, fe_t, ps_t = t_banks[t_lbl]
                                    ast_t = {
                                        "case": tc, "imgs": t_imgs, "hashes": t_hashes, "ch": t_ch, "cw": t_cw,
                                        "k_refs": k_t, "fe": fe_t, "bank": bk_t,
                                        "sketches": ({ps_t: sk_t} if sk_t is not None else {}),
                                        "nat_im": Image.new("RGB", (t_cw, t_ch)),
                                        "nat_tot": nat_rep_tot if nat_rep_tot is not None else 1.0,
                                        "nat_den": nat_rep_tot if nat_rep_tot is not None else 1.0,
                                        "nat_ct": None, "nat_ci": None, "prompt": p_t, "seed": 1,
                                    }
                                    _, st_t, row_t = _execute_arm_on_shared_asset(
                                        bundle, ast_t, arm_name=t_lbl, arm_spec=t_spec,
                                        lpips_m=OfflineLpipsMetric(enabled=False), clip_m=OfflineClipImageMetric(None),
                                        eval_id=f"{tc['id']}_t{rep_i}",
                                    )
                                    tm_t = st_t.get("timings") or {}
                                    tot_t = float(row_t["total_request_s"])
                                    den_t = float(tm_t.get("denoise_s", row_t.get("denoise_s", tot_t)))
                                    rep_recs.append(
                                        {
                                            "case_id": tc["id"], "k_refs": k_t, "repeat_idx": rep_i, "order_pos": pos_i,
                                            "arm": t_lbl, "total_request_s": round(tot_t, 4), "denoise_s": round(den_t, 4),
                                        }
                                    )
                            for rec in rep_recs:
                                if nat_rep_tot is not None and nat_rep_tot > 0.0:
                                    rec["nat_total_s"] = round(nat_rep_tot, 4)
                                    rec["e2e_speedup"] = round(nat_rep_tot / max(1e-6, float(rec["total_request_s"])), 4)
                                paired_timing_3x.append(rec)
                            clean_cuda(bundle["dev"])
                    finally:
                        for bk_t, sk_t, _, _ in t_banks.values():
                            if bk_t is not None and hasattr(bk_t, "clear"):
                                bk_t.clear()
                            if sk_t is not None and hasattr(sk_t, "clear"):
                                sk_t.clear()
                        clean_cuda(bundle["dev"])
        finally:
            _close_model_bundle(bundle)

    # 3-bucket balanced visual audit contact sheets (includes real 1024 + dynamic swap spot checks)
    contact_sheets: dict[str, str | None] = {}
    if run_extras:
        buckets = select_visual_audit_buckets(f36_rows + swap_spot_records, max_per_bucket=4)
        for b_name, b_rows in buckets.items():
            entries = []
            for br in b_rows:
                eid = str(br["eval_id"])
                arm_b = str(br["arm"])
                entries.append(
                    {
                        "eval_id": eid,
                        "arm": arm_b,
                        "lpips": br.get("lpips"),
                        "native_path": visual_image_index.get((eid, "Native")),
                        "cand_path": visual_image_index.get((eid, arm_b)),
                        "caption": f"{eid} | {arm_b} | LPIPS={br.get('lpips')} | E2E={br.get('e2e_speedup')}x",
                    }
                )
            sheet_p = build_contact_sheet_grid(entries, out_dir / f"visual_audit_{b_name}.png", title=f"{shard_id} Visual Audit: {b_name}")
            contact_sheets[b_name] = str(sheet_p) if sheet_p is not None else None

    f36_only_rows = [
        r for r in f36_rows
        if int(r.get("resolution", 512) or 512) == 512 and not bool(r.get("is_swap_spot", False))
    ]
    summary = aggregate_dense_eval_rows(f36_only_rows, model_label=CANONICAL_MODEL_LABELS[model], split_label="Final36")
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": model,
        "model_key": CANONICAL_MODEL_LABELS[model],
        "mode": mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "rows": f36_only_rows,
        "scale_1024_records": scale_1024_records,
        "r5_sessions": r5_rows,
        "swap_spot_records": swap_spot_records,
        "paired_timing_3x": paired_timing_3x,
        "contact_sheets": contact_sheets,
        "final36_summary": summary,
        "env": env_info,
    }
    md_lines = [
        f"# {shard_id}: Final36 Blind Evaluation ({CANONICAL_MODEL_LABELS[model]})",
        "",
        f"- **Mode**: `{mode}` | **Final36 Rows**: `{len(f36_only_rows)}` | **R=5 Rows**: `{len(r5_rows)}` | "
        f"**1024 Records**: `{len(scale_1024_records)}` | **Swap Spot**: `{len(swap_spot_records)}` | "
        f"**Paired Timing 3x**: `{len(paired_timing_3x)}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "| Arm | N | Mean LPIPS | <=0.04 | <=0.05 | E2E Mean | E2E RoS |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    base50_f36 = [r for r in f36_only_rows if r.get("arm") == "Aging-Base50"]
    for arm_name in list(dict.fromkeys(str(r["arm"]) for r in f36_only_rows)):
        ag = _aggregate_val_or_f36_arm(f36_only_rows, arm_name=arm_name, base50_rows=base50_f36)
        md_lines.append(
            f"| {arm_name} | {ag['n']} | {ag.get('mean_lpips')} | {ag.get('pass_str_04')} | "
            f"{ag.get('pass_str_05')} | {ag.get('e2e_speedup_mean')}x | {ag.get('e2e_speedup_ratio_of_sums')}x |"
        )
    write_shard_outputs(out_dir, payload, "\n".join(md_lines) + "\n")
    return payload


# ---------------------------------------------------------------------------
# Run-Directory Summary & Shard Entrypoint
# ---------------------------------------------------------------------------


def summarize_h11_run_directory(run_dir: Path) -> dict[str, Any]:
    """Summarize completed H11 expanded scan shards inside ``run_dir``."""
    out_md = run_dir / "H11_EXPANDED_SCAN_SUMMARY.md"
    out_json = run_dir / "H11_EXPANDED_SCAN_SUMMARY.json"
    pareto_files = sorted(run_dir.glob("frozen_expanded_pareto_v3_*.json"))
    shards: dict[str, Any] = {}
    for p in sorted(run_dir.glob("H11*/result.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            shards[p.parent.name] = {
                "status": obj.get("status"),
                "wall_seconds": obj.get("wall_seconds"),
                "model": obj.get("model"),
            }
        except Exception:
            continue
    summary = {
        "run_dir": str(run_dir),
        "generated_at": utc_now(),
        "shards": shards,
        "frozen_pareto_files": [str(p) for p in pareto_files],
    }
    lines = [
        "# H11 Expanded Condition & Noisy Scan Summary",
        "",
        f"- **Run Dir**: `{run_dir}`",
        f"- **Frozen Pareto Files**: `{[p.name for p in pareto_files]}`",
        "",
        "| Shard | Model | Status | Wall(s) |",
        "|---|---|---|---:|",
    ]
    for sid, info in sorted(shards.items()):
        lines.append(f"| {sid} | {info.get('model')} | {info.get('status')} | {info.get('wall_seconds')} |")
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"summary_md": str(out_md), "summary_json": str(out_json)}


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    """Dispatch entrypoint for all H11 expanded scan shards."""
    shard_id = str(cfg.get("shard_id") or cfg.get("shard") or "")
    phase = str(cfg.get("phase") or "")
    model = str(cfg.get("model") or "")

    if shard_id == "H11_smoke" or phase == "smoke":
        return _run_h11_smoke(cfg)
    if phase == "cal_scan" or shard_id.endswith("_cal_scan"):
        return _run_h11_cal_scan(cfg, model=model)
    if phase == "val_gate" or shard_id.endswith("_val_gate"):
        return _run_h11_val_gate(cfg, model=model)
    if phase == "final36" or "_f36" in shard_id:
        return _run_h11_final36(cfg, model=model)
    raise ValueError(f"Unknown H11 shard={shard_id!r} phase={phase!r}")
