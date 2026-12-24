# SPDX-License-Identifier: Apache-2.0
"""Shard H10A (v2.7): Online-PerRef-Aging Main-Table Backfill (Final36, Val12, R=5).

Evaluates ``Online-PerRef-Aging`` (and ``Combined-Online-Aging+CacheDiT`` on multi-step models)
using zero-leakage frozen ``handoff_age`` (``h_cal``) calibrated strictly on ``multiref_cal12``:
- Qwen-Image-Edit-2509: ``H8Q_p0_mech_oracle/result.json`` (expect h_cal=6)
- OmniGen2: ``H8O_p0_mech_oracle/result.json`` (expect h_cal=8)
- Qwen-Image-Edit-2509-Lightning-8Step: ``H9QL_mech_oracle/result.json`` (expect h_cal=3)
- FLUX.2-klein-4B: ``frozen_calibration_flux2_aging.json`` (auto-calibrated on stratified Cal4 if missing)

Does NOT emit ``Native`` rows into shard outputs so existing frozen Table 1/2/4 Native rows
remain completely untouched. Stores ``native_total_request_s`` and ``native_denoise_s`` on each
aging row for exact ``e2e_speedup_ratio_of_sums`` aggregation.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .common import (
    clean_cuda,
    load_multiref_bundle,
    skipped_by_flag_result,
    skipped_shard_result,
    synthesize_r3_prompts,
    synthesize_r5_prompts,
    write_shard_outputs,
)
from .env_paths import (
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
    _n_steps_for_mode as _ql_n_steps_for_mode,
    _parse_cal_params as _ql_parse_cal_params,
)
from .metrics import OfflineClipImageMetric, OfflineLpipsMetric, compute_image_metrics
from .naive_baselines import run_qwen_online_plus_cachedit
from .omnigen2_runtime import (
    OMNIGEN2_CFG_BRANCHES,
    OMNIGEN2_LATE50_CALLS,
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
from .online_selector import OnlineDecision, OnlineSelectorConfig
from .qwen_runtime import (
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
    QWEN_LATE50_CALLS,
    QWEN_PROBE_LAYERS,
    QWEN_PROBE_STEP,
    build_selective_flux2_plans,
    default_selector_config,
    make_gpu_observer,
    resize_case_images,
    warmup_flux2_pipeline,
    warmup_omnigen2_runtime,
    warmup_qwen_runtime,
)

AGING_ARM = "Online-PerRef-Aging"
COMBINED_AGING_ARM = "Combined-Online-Aging+CacheDiT"

_R5_CASE_IDS = ("dev_mo2", "dev_mc1", "dev_sco1")
_HANDOFF_SOURCE_FILES: dict[str, tuple[tuple[str, str], ...]] = {
    "qwen": (
        ("H8Q_p0_mech_oracle/result.json", "cal12_handoff_selection"),
        ("frozen_calibration_qwen_aging.json", "direct"),
    ),
    "omnigen2": (
        ("H8O_p0_mech_oracle/result.json", "cal12_handoff_selection"),
        ("frozen_calibration_omnigen2_aging.json", "direct"),
    ),
    "qwen_lightning8": (
        ("H9QL_mech_oracle/result.json", "cal12_handoff_selection"),
        ("frozen_calibration_qwen_lightning8_aging.json", "direct"),
    ),
    "flux2": (
        ("frozen_calibration_flux2_aging.json", "direct"),
    ),
}
_CANONICAL_MODEL_KEY: dict[str, str] = {
    "qwen": "qwen-2509",
    "qwen_lightning8": QL_MODEL_LABEL,
    "omnigen2": "omnigen2",
    "flux2": "flux2-klein-4b",
}


def _search_dirs(cfg: dict[str, Any], out_dir: Path) -> list[Path]:
    dirs: list[Path] = [out_dir.parent.resolve()]
    if cfg.get("v2_run_dir"):
        p = Path(str(cfg["v2_run_dir"])).expanduser().resolve()
        if p not in dirs:
            dirs.append(p)
    if cfg.get("results_root"):
        p = Path(str(cfg["results_root"])).expanduser().resolve()
        if p not in dirs:
            dirs.append(p)
    return dirs


def post_handoff_cross_steps(reuse_start_cross: int, handoff_age: int, num_steps: int) -> tuple[int, ...]:
    """Return denoising steps that still read cross-round KV after within->cross handoff.

    When ``handoff_age`` covers all remaining steps (e.g., FLUX.2 ``h=2`` on 4 steps with
    ``reuse_start_cross=2``), returns ``(num_steps - 1,)`` purely so R0 bank capture retains
    per-ref hash/token metadata for ``_sanitize_*_decision_against_bank`` while R1+ reads 0 H2D bytes.
    """
    n_s = int(num_steps)
    start_s = max(0, min(n_s - 1, int(reuse_start_cross)))
    h = max(0, int(handoff_age))
    first_cross = start_s + h
    if first_cross >= n_s:
        return (n_s - 1,)
    return tuple(range(first_cross, n_s))


def post_handoff_cross_calls(
    reuse_start_cross: int,
    handoff_age: int,
    num_steps: int,
    branches: int,
) -> tuple[int, ...]:
    """Expand ``post_handoff_cross_steps`` into ``step * branches + branch`` call indices."""
    steps = post_handoff_cross_steps(reuse_start_cross, handoff_age, num_steps)
    br = max(1, int(branches))
    return tuple(s * br + b for s in steps for b in range(br))


def resolve_frozen_handoff_age(
    model: str,
    cfg: dict[str, Any],
    out_dir: Path,
) -> tuple[int | None, str, dict[str, Any] | None]:
    """Look up zero-leakage frozen ``h_cal`` from P0 shards or saved aging calibration JSON.

    Returns ``(h_cal, source_label, cal12_handoff_selection_dict)``. If missing on disk,
    returns ``(None, 'missing', None)`` so the caller runs Cal4 selection without touching Val12/Final36.
    """
    if cfg.get("handoff_age_override") is not None:
        h_ovr = max(0, int(cfg["handoff_age_override"]))
        return h_ovr, "override", {"n_cal_cases": 0, "selected_h_cal": h_ovr, "candidates": []}

    specs = _HANDOFF_SOURCE_FILES.get(model, ())
    for d in _search_dirs(cfg, out_dir):
        for rel_path, mode_key in specs:
            cand = d / rel_path
            if not cand.is_file():
                continue
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            if mode_key == "cal12_handoff_selection":
                if raw.get("status") not in (None, "ok"):
                    continue
                sel = raw.get("cal12_handoff_selection")
                if isinstance(sel, dict) and sel.get("selected_h_cal") is not None:
                    return int(sel["selected_h_cal"]), str(cand), sel
            else:
                if raw.get("selected_h_cal") is not None:
                    return int(raw["selected_h_cal"]), str(cand), raw
    return None, "missing", None


def _decision_from_stats(st: dict[str, Any]) -> OnlineDecision:
    dec = st.get("online_decision") or {}
    return OnlineDecision(
        per_ref_scores={int(k): float(v) for k, v in (dec.get("per_ref_scores") or {}).items()},
        sensitive_ref=int(dec.get("sensitive_ref", 0)),
        heterogeneity_ratio=float(dec.get("heterogeneity_ratio", 1.0)),
        reuse_refs=tuple(int(x) for x in dec.get("reuse_refs", [])),
        fresh_refs=tuple(int(x) for x in dec.get("fresh_refs", [])),
        fallback_mode=str(dec.get("fallback_mode", "full_fresh")),
        selected_anchor_idx=int(dec.get("selected_anchor_idx", 0)),
        fallback_reason=str(dec.get("fallback_reason") or "none"),
    )


def _count_cross_calls_qwen_or_omni(
    *,
    kind: str,
    st: dict[str, Any],
    nat_sched: Any,
    cfg_aging: OnlineSelectorConfig,
) -> int:
    if isinstance(st.get("schedule_summary"), dict) and "cross_calls_needed" in st["schedule_summary"]:
        return int(st["schedule_summary"]["cross_calls_needed"])
    dec = _decision_from_stats(st)
    mut = (
        mutate_omnigen2_schedule_from_decision(nat_sched, dec, cfg_aging)
        if kind == "omnigen2"
        else mutate_qwen_schedule_from_decision(nat_sched, dec, cfg_aging)
    )
    return len(mut.cross_calls_needed())


def _count_cross_steps_flux2(
    *,
    st: dict[str, Any],
    hashes: list[str],
    cfg_aging: OnlineSelectorConfig,
    num_steps: int,
) -> int:
    plans = build_selective_flux2_plans(hashes, [], reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
    dec = _decision_from_stats(st)
    mutate_flux2_plans_from_decision(plans, hashes, dec, cfg_aging, num_inference_steps=num_steps)
    cross_steps: set[int] = set()
    for p in plans.values():
        for s in p.reuse_steps:
            if s not in p.within_reuse_steps:
                cross_steps.add(int(s))
    return len(cross_steps)


def _annotate_aging_row(
    row: dict[str, Any],
    *,
    model_key: str,
    h_cal: int,
    nat_tot: float,
    nat_den: float,
    cand_st: dict[str, Any],
    cross_calls_needed: int,
    full_cross_calls: int,
    bank_int8_mib: float,
) -> dict[str, Any]:
    h2d_mib, h2d_wait_ms = _extract_h2d_metrics(cand_st)
    dec = cand_st.get("online_decision") or {}
    row.setdefault("fallback_reason", str(dec.get("fallback_reason") or "none"))
    aa = cand_st.get("action_audit")
    if isinstance(aa, dict):
        if "action_audit" not in row:
            row["action_audit"] = dict(aa)
        for ak in (
            "n_fresh_steps",
            "n_within_steps",
            "n_cross_steps",
            "n_refresh_steps",
            "n_noisy_skipped_sites",
            "n_noisy_skipped_blocks",
            "n_late_cfg_skipped_steps",
        ):
            if ak in aa and ak not in row:
                row[ak] = aa[ak]
    for clip_key in (
        "clip_t_native",
        "clip_t_cand",
        "mean_ref_clip_i_native",
        "mean_ref_clip_i_cand",
        "min_ref_clip_i_native",
        "min_ref_clip_i_cand",
        "clip_sim_to_native",
    ):
        row.setdefault(clip_key, None)
    row["model"] = model_key
    row["handoff_age"] = int(h_cal)
    row["native_total_request_s"] = round(float(nat_tot), 4)
    row["native_denoise_s"] = round(float(nat_den), 4)
    row["h2d_mib"] = h2d_mib
    row["h2d_wait_ms"] = h2d_wait_ms
    row["cross_calls_needed"] = int(cross_calls_needed)
    row["full_cross_calls"] = int(full_cross_calls)
    row["cross_ram_saving_pct"] = round(100.0 * (1.0 - float(cross_calls_needed) / max(1, int(full_cross_calls))), 2)
    row["bank_int8_mib"] = round(float(bank_int8_mib), 2)
    return row


def _calibrate_handoff_qwen_like(
    rt: PerRefQwenSCARuntime,
    cal_cases: list[dict[str, Any]],
    *,
    start_step: int,
    within_anc: int,
    n_steps: int,
    branches: int,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> tuple[int, dict[str, Any]]:
    max_h = max(0, int(n_steps) - int(start_step))
    raw_grid = (0, 2, max_h) if mode == "smoke" else ((0, 1, 2, 3, max_h) if max_h <= 6 else (0, 2, 4, 6, 8, max_h))
    cal_h_grid = sorted({h for h in raw_grid if 0 <= h <= max_h})
    cal_cap_calls = tuple(s * branches + b for s in range(start_step, n_steps) for b in range(branches))
    cal_lps_by_h: dict[int, list[float]] = {h: [] for h in cal_h_grid}
    for cal_c in cal_cases:
        cal_imgs, cal_hashes, _, _ = resize_case_images(cal_c, resolution=512)
        cal_k = len(cal_imgs)
        cal_nat_sched = build_qwen_schedule("Native", cal_k, steps=n_steps, branches=branches)
        _, cal_bank, _ = rt.generate(
            cal_imgs,
            str(cal_c["p1_prompt"]),
            image_hashes=cal_hashes,
            schedule=cal_nat_sched,
            capture_cross_calls=cal_cap_calls,
            capture_dtype="int8",
            packed_int8=True,
            seed=0,
        )
        cal_nat_im, _, _ = rt.generate(
            cal_imgs,
            str(cal_c["s1_prompt"]),
            image_hashes=cal_hashes,
            schedule=cal_nat_sched,
            seed=1,
            uninstrumented=True,
        )
        assert cal_bank is not None and cal_nat_im is not None
        for h in cal_h_grid:
            sc_cal = build_aging_handoff_qwen_schedule(
                f"Cal12-Handoff-h{h}",
                cal_k,
                handoff_age_by_ref=[h] * cal_k,
                start_step=start_step,
                within_anchor_step=within_anc,
                steps=n_steps,
                branches=branches,
            )
            has_c = len(sc_cal.cross_calls_needed()) > 0
            im_cal, _, _ = rt.generate(
                cal_imgs,
                str(cal_c["s1_prompt"]),
                image_hashes=cal_hashes,
                schedule=sc_cal,
                supply_mode=("async_h2d_int8" if has_c else "native"),
                cross_bank=(cal_bank if has_c else None),
                packed_int8=has_c,
                seed=1,
            )
            assert im_cal is not None
            qm = compute_image_metrics(cal_nat_im, im_cal, lpips_metric=lpips_m)
            cal_lps_by_h[h].append(float(qm["lpips"] or 0.0))
            clean_cuda(dev)
        cal_bank.clear()
        clean_cuda(dev)
    raw_cal_h = [(h, float(statistics.mean(cal_lps_by_h[h]))) for h in cal_h_grid]
    h_cal = int(min(raw_cal_h, key=lambda pair: (pair[1], -pair[0]))[0])
    sel = {
        "n_cal_cases": len(cal_cases),
        "selected_h_cal": h_cal,
        "candidates": [{"h": h, "mean_lpips": round(v, 4)} for h, v in raw_cal_h],
    }
    return h_cal, sel


def _calibrate_handoff_omnigen2(
    rt: PerRefOmniGen2SCARuntime,
    cal_cases: list[dict[str, Any]],
    *,
    start_step: int,
    within_anc: int,
    n_steps: int,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> tuple[int, dict[str, Any]]:
    max_h = max(0, int(n_steps) - int(start_step))
    cal_h_grid = sorted({h for h in ((0, 2, max_h) if mode == "smoke" else (0, 2, 4, 6, 8, max_h)) if 0 <= h <= max_h})
    cal_cap_calls = tuple(s * OMNIGEN2_CFG_BRANCHES + b for s in range(start_step, n_steps) for b in range(OMNIGEN2_CFG_BRANCHES))
    cal_lps_by_h: dict[int, list[float]] = {h: [] for h in cal_h_grid}
    for cal_c in cal_cases:
        cal_imgs, cal_hashes, _, _ = resize_case_images(cal_c, resolution=512)
        cal_k = len(cal_imgs)
        cal_nat_sched = build_omnigen2_schedule("Native", cal_k, steps=n_steps)
        _, cal_bank, _ = rt.generate(
            cal_imgs,
            str(cal_c["p1_prompt"]),
            image_hashes=cal_hashes,
            schedule=cal_nat_sched,
            num_inference_steps=n_steps,
            capture_cross_calls=cal_cap_calls,
            capture_dtype="int8",
            packed_int8=True,
            seed=0,
        )
        cal_nat_im, _, _ = rt.generate(
            cal_imgs,
            str(cal_c["s1_prompt"]),
            image_hashes=cal_hashes,
            schedule=cal_nat_sched,
            num_inference_steps=n_steps,
            seed=1,
            uninstrumented=True,
        )
        assert cal_bank is not None and cal_nat_im is not None
        for h in cal_h_grid:
            sc_cal = build_aging_handoff_omnigen2_schedule(
                f"Cal12-Handoff-h{h}",
                cal_k,
                handoff_age_by_ref=[h] * cal_k,
                start_step=start_step,
                within_anchor_step=within_anc,
                steps=n_steps,
            )
            has_c = len(sc_cal.cross_calls_needed()) > 0
            im_cal, _, _ = rt.generate(
                cal_imgs,
                str(cal_c["s1_prompt"]),
                image_hashes=cal_hashes,
                schedule=sc_cal,
                num_inference_steps=n_steps,
                supply_mode=("async_h2d_int8" if has_c else "native"),
                cross_bank=(cal_bank if has_c else None),
                packed_int8=has_c,
                seed=1,
            )
            assert im_cal is not None
            qm = compute_image_metrics(cal_nat_im, im_cal, lpips_metric=lpips_m)
            cal_lps_by_h[h].append(float(qm["lpips"] or 0.0))
            clean_cuda(dev)
        cal_bank.clear()
        clean_cuda(dev)
    raw_cal_h = [(h, float(statistics.mean(cal_lps_by_h[h]))) for h in cal_h_grid]
    h_cal = int(min(raw_cal_h, key=lambda pair: (pair[1], -pair[0]))[0])
    sel = {
        "n_cal_cases": len(cal_cases),
        "selected_h_cal": h_cal,
        "candidates": [{"h": h, "mean_lpips": round(v, 4)} for h, v in raw_cal_h],
    }
    return h_cal, sel


def _calibrate_handoff_flux2(
    pipe_f: Any,
    cal_cases: list[dict[str, Any]],
    *,
    start_step: int,
    n_steps: int,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> tuple[int, dict[str, Any]]:
    max_h = max(0, int(n_steps) - int(start_step))
    cal_h_grid = list(range(max_h + 1))
    reuse_steps = tuple(range(start_step, n_steps))
    anc_within = max(0, start_step - 1)
    cal_lps_by_h: dict[int, list[float]] = {h: [] for h in cal_h_grid}
    for cal_c in cal_cases:
        cal_imgs, cal_hashes, ch, cw = resize_case_images(cal_c, resolution=512)
        cap = run_flux2_request(
            pipe_f,
            images=cal_imgs,
            image_hashes=cal_hashes,
            prompt=str(cal_c["p1_prompt"]),
            height=ch,
            width=cw,
            num_inference_steps=n_steps,
            seed=0,
            capture_steps=reuse_steps,
            capture_dtype="int8",
            packed_int8=True,
        )
        cal_bank = cap["capture_bank"]
        nat_r = run_flux2_request(
            pipe_f,
            images=cal_imgs,
            image_hashes=cal_hashes,
            prompt=str(cal_c["s1_prompt"]),
            height=ch,
            width=cw,
            num_inference_steps=n_steps,
            seed=1,
            uninstrumented=True,
        )
        assert cal_bank is not None and nat_r["image"] is not None
        for h in cal_h_grid:
            within_steps = tuple(s for s in reuse_steps if h > 0 and (s - anc_within) <= h)
            has_cross = any(s not in within_steps for s in reuse_steps)
            plans = build_selective_flux2_plans(
                cal_hashes,
                list(range(len(cal_imgs))),
                reuse_steps=reuse_steps,
                mode="cross" if has_cross else "within",
                anchor_step=(None if has_cross else anc_within),
            )
            for p in plans.values():
                p.within_reuse_steps = list(within_steps)
            res_h = run_flux2_request(
                pipe_f,
                images=cal_imgs,
                image_hashes=cal_hashes,
                prompt=str(cal_c["s1_prompt"]),
                height=ch,
                width=cw,
                num_inference_steps=n_steps,
                seed=1,
                plans=plans,
                capture_within_step=(anc_within if within_steps else None),
                supply_mode=("async_h2d_int8" if has_cross else "native"),
                cross_bank=(cal_bank if has_cross else None),
                packed_int8=has_cross,
            )
            qm = compute_image_metrics(nat_r["image"], res_h["image"], lpips_metric=lpips_m)
            cal_lps_by_h[h].append(float(qm["lpips"] or 0.0))
            clean_cuda(dev)
        cal_bank.clear()
        clean_cuda(dev)
    raw_cal_h = [(h, float(statistics.mean(cal_lps_by_h[h]))) for h in cal_h_grid]
    h_cal = int(min(raw_cal_h, key=lambda pair: (pair[1], -pair[0]))[0])
    sel = {
        "n_cal_cases": len(cal_cases),
        "selected_h_cal": h_cal,
        "candidates": [{"h": h, "mean_lpips": round(v, 4)} for h, v in raw_cal_h],
    }
    return h_cal, sel


def _slice_cases(cases: list[dict[str, Any]], sl: Any, *, mode: str, smoke_limit: int) -> list[dict[str, Any]]:
    s0, s1 = (int(sl[0]), int(sl[1])) if sl else (0, len(cases))
    sub = cases[s0:s1]
    return sub[:smoke_limit] if mode == "smoke" else sub


def _build_md_report(payload: dict[str, Any]) -> str:
    lines = [
        f"# {payload['shard']}: Online-PerRef-Aging Main-Table Backfill ({payload['model']})",
        "",
        f"- **Mode**: `{payload['mode']}` | **GPU**: `{payload['gpu_idx']}` | **Wall(s)**: `{payload['wall_seconds']:.2f}`",
        f"- **Frozen `h_cal`**: `{payload['handoff_age']}` (source: `{payload['handoff_age_source']}`)",
        f"- **Final36 rows**: `{len(payload['rows'])}` | **Val12 rows**: `{len(payload['val12']['rows'])}` | **R=5 rows**: `{len(payload['r5_sessions'])}`",
        "",
        "| Split | Arm | N | LPIPS | <=0.05 | MAC Spd | E2E Spd | Mean H2D(MiB) | Cross-RAM Saved% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split_lbl, rows_list in (("Final36", payload["rows"]), ("Val12", payload["val12"]["rows"])):
        arms = sorted({r["arm"] for r in rows_list})
        for arm in arms:
            sub = [r for r in rows_list if r["arm"] == arm]
            lps = [float(r["lpips"]) for r in sub if r.get("lpips") is not None]
            macs = [float(r["mac_speedup"]) for r in sub]
            spds = [float(r["e2e_speedup"]) for r in sub]
            h2ds = [float(r.get("h2d_mib", 0.0)) for r in sub]
            savs = [float(r.get("cross_ram_saving_pct", 0.0)) for r in sub]
            p05 = f"{sum(1 for v in lps if v <= 0.05)}/{len(lps)}" if lps else "—"
            lp_s = f"{statistics.mean(lps):.4f}" if lps else "—"
            lines.append(
                f"| {split_lbl} | {arm} | {len(sub)} | {lp_s} | {p05} | "
                f"{statistics.mean(macs):.3f}x | {statistics.mean(spds):.3f}x | "
                f"{statistics.mean(h2ds):.2f} | {statistics.mean(savs):.1f}% |"
            )
    return "\n".join(lines) + "\n"


def _run_qwen_like_aging(
    cfg: dict[str, Any],
    *,
    is_lightning: bool,
) -> dict[str, Any]:
    default_sid = "H10A_QL_a" if is_lightning else "H10A_Q_a"
    shard_id = str(cfg.get("shard_id", default_sid))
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
    if is_lightning and bool(cfg.get("skip_qwen_lightning", False)):
        return skipped_by_flag_result(shard_id, "qwen_lightning skipped by flag", out_dir, env_info)
    if not is_lightning and bool(cfg.get("skip_qwen", False)):
        return skipped_by_flag_result(shard_id, "qwen skipped by flag", out_dir, env_info)

    model_path = find_qwen_model(cfg.get("qwen_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "Missing qwen model", out_dir, env_info)
    lora_path: Path | None = None
    if is_lightning:
        lora_path = find_qwen_lightning_lora(cfg.get("qwen_lightning_lora"), qwen_model_path=model_path, validate=True)
        if lora_path is None:
            return skipped_shard_result(shard_id, "Missing Qwen Lightning-8 LoRA", out_dir, env_info)

    model_tag = "qwen_lightning8" if is_lightning else "qwen"
    model_key = _CANONICAL_MODEL_KEY[model_tag]
    h_cal_disk, h_src, h_sel = resolve_frozen_handoff_age(model_tag, cfg, out_dir)

    cal_all = load_multiref_bundle("multiref_cal12")["cases"]
    val_all = load_multiref_bundle("multiref_holdout12")["cases"]
    f36_all = load_multiref_bundle("multiref_final36")["cases"]
    f36_cases = _slice_cases(f36_all, cfg.get("f36_slice"), mode=mode, smoke_limit=2)
    val_cases = _slice_cases(val_all, cfg.get("val_slice"), mode=mode, smoke_limit=1)
    run_r5 = bool(cfg.get("run_r5", False))
    n_f36_p = 1 if mode == "smoke" else 2
    n_val_p = 1 if mode == "smoke" else 2

    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    f36_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    r5_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        if is_lightning:
            assert lora_path is not None
            pipe_q, load_info = load_qwen_lightning8_pipeline(str(model_path), str(lora_path), device=lease.torch_device)
            n_steps = _ql_n_steps_for_mode(mode)
            branches = 1
            rt = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=1.0)
            cal_obj, cal_src = _load_lightning8_cal(cfg, out_dir, mode=mode, n_layers=rt.n_layers)
            pars = _ql_parse_cal_params(cal_obj, rt.n_layers)
            lay = pars["lay"]
            cross_cfg: OnlineSelectorConfig = pars["cross_cfg"]
            dc_combined = pars["dc_combined"]
            full_cross_calls_arr = tuple(lay["late50_calls"])
            probe_step = int(lay["probe_step"])
            probe_layers = tuple(lay["probe_layers"])
            within_anc = int(lay["within_anchor_step"])
        else:
            pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
            n_steps = QWEN_TOTAL_STEPS
            branches = 2
            rt = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            cal_obj, cal_src = _load_frozen_cal("qwen", cfg, out_dir)
            _, dc_combined, _ = load_qwen_ortho_cal(cfg, out_dir, cal_obj)
            cross_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
            full_cross_calls_arr = QWEN_LATE50_CALLS
            probe_step = QWEN_PROBE_STEP
            probe_layers = QWEN_PROBE_LAYERS
            within_anc = int(cross_cfg.within_anchor_step)

        warmup_qwen_runtime(rt, val_cases[0] if val_cases else f36_cases[0])

        if h_cal_disk is None:
            cal_sub = _select_stratified_cal_cases(cal_all, mode=mode, n_formal=4)
            h_cal, h_sel = _calibrate_handoff_qwen_like(
                rt,
                cal_sub,
                start_step=int(cross_cfg.reuse_start_cross),
                within_anc=within_anc,
                n_steps=n_steps,
                branches=branches,
                mode=mode,
                lpips_m=lpips_m,
                dev=dev,
            )
            h_src = "cal12_inline_fallback"
            cal_out = out_dir.parent / f"frozen_calibration_{model_tag}_aging.json"
            cal_out.write_text(json.dumps(h_sel, indent=2) + "\n", encoding="utf-8")
        else:
            h_cal = int(h_cal_disk)

        cross_cfg_aging = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "handoff_age": h_cal})
        cap_calls = post_handoff_cross_calls(int(cross_cfg_aging.reuse_start_cross), h_cal, n_steps, branches)
        full_cross_n = len(full_cross_calls_arr)

        def _eval_split(cases: list[dict[str, Any]], split_label: str, n_p: int) -> list[dict[str, Any]]:
            out_rows: list[dict[str, Any]] = []
            for c in cases:
                imgs, hashes, _, _ = resize_case_images(c, resolution=512)
                k_refs = len(imgs)
                nat_sched = build_qwen_schedule("Native", k_refs, steps=n_steps, branches=branches)
                fe = QwenZeroDriftFrontendCache()
                _, bank_i8, st_cap = rt.generate(
                    imgs,
                    str(c["p1_prompt"]),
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
                    capture_sketch_step=probe_step,
                    capture_sketch_layers=probe_layers,
                )
                sk_i8 = st_cap["sketch_bank"]
                assert bank_i8 is not None and sk_i8 is not None
                bank_mib = float(bank_i8.nbytes) / (1024.0**2)

                if split_label == "Final36":
                    prompts = synthesize_r3_prompts(c)[:n_p]
                    eids = [f"{c['id']}_r{i + 1}" for i in range(len(prompts))]
                    r_nums: list[int | None] = [i + 1 for i in range(len(prompts))]
                else:
                    pkeys = ["s1_prompt"] if n_p == 1 else ["s1_prompt", "s2_prompt"]
                    prompts = [str(c[k]) for k in pkeys]
                    eids = [f"{c['id']}_p{i + 1}" for i in range(len(prompts))]
                    r_nums = [None for _ in prompts]

                for p_idx, (eid, pr, r_num) in enumerate(zip(eids, prompts, r_nums)):
                    ev_seed = 1 + p_idx
                    nat_im, _, nat_st = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=ev_seed, uninstrumented=True
                    )
                    assert nat_im is not None
                    nat_tot = float(nat_st["timings"]["total_request_s"])
                    nat_den = float(nat_st["timings"]["denoise_s"])
                    nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
                    nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

                    ag_im, _, ag_st = rt.generate(
                        imgs,
                        pr,
                        image_hashes=hashes,
                        schedule=nat_sched,
                        supply_mode="async_h2d_int8",
                        cross_bank=bank_i8,
                        packed_int8=True,
                        frontend_cache=fe,
                        use_c1_cache=True,
                        use_c2_vit_cache=True,
                        online_observer=make_gpu_observer(cross_cfg_aging, [sk_i8], k_refs, dev),
                        seed=ev_seed,
                    )
                    cb_im, cb_st = run_qwen_online_plus_cachedit(
                        rt,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=pr,
                        seed=ev_seed,
                        cross_bank=bank_i8,
                        sketch_banks=[sk_i8],
                        cross_cfg=cross_cfg_aging,
                        dbcache_cfg=dc_combined,
                        frontend_cache=fe,
                        use_c1_cache=True,
                        use_c2_vit_cache=True,
                        packed_int8=True,
                        num_steps=n_steps,
                        branches=branches,
                    )
                    for arm_lbl, im_x, st_x in ((AGING_ARM, ag_im, ag_st), (COMBINED_AGING_ARM, cb_im, cb_st)):
                        assert im_x is not None
                        row = _record_eval_row(
                            rows=out_rows,
                            eval_id=eid,
                            case=c,
                            imgs=imgs,
                            prompt=pr,
                            ev_seed=ev_seed,
                            arm_lbl=arm_lbl,
                            nat_im=nat_im,
                            nat_tot=nat_tot,
                            nat_den=nat_den,
                            nat_ct=nat_ct,
                            nat_ci=nat_ci,
                            cand_im=im_x,
                            cand_st=st_x,
                            lpips_m=lpips_m,
                            clip_m=clip_m,
                            round_idx=r_num,
                        )
                        needed_n = _count_cross_calls_qwen_or_omni(
                            kind=model_tag, st=st_x, nat_sched=nat_sched, cfg_aging=cross_cfg_aging
                        )
                        _annotate_aging_row(
                            row,
                            model_key=model_key,
                            h_cal=h_cal,
                            nat_tot=nat_tot,
                            nat_den=nat_den,
                            cand_st=st_x,
                            cross_calls_needed=needed_n,
                            full_cross_calls=full_cross_n,
                            bank_int8_mib=bank_mib,
                        )
                    clean_cuda(dev)

                bank_i8.clear()
                sk_i8.clear()
                clean_cuda(dev)
            return out_rows

        f36_rows = _eval_split(f36_cases, "Final36", n_f36_p)
        val_rows = _eval_split(val_cases, "Val12", n_val_p)

        if run_r5:
            dev6_cases = load_multiref_bundle("multiref_dev6")["cases"]
            r5_targets = (
                [c for c in dev6_cases if c["id"] == "dev_mo2"][:1]
                if mode == "smoke"
                else [c for c in dev6_cases if c["id"] in _R5_CASE_IDS]
            )
            n_rounds = 3 if mode == "smoke" else 5
            for c in r5_targets:
                imgs, hashes, _, _ = resize_case_images(c, resolution=512)
                k_refs = len(imgs)
                prompts = synthesize_r5_prompts(c)[:n_rounds]
                nat_sched = build_qwen_schedule("Native", k_refs, steps=n_steps, branches=branches)
                nat_imgs, nat_times, nat_ct, nat_ci = [], [], [], []
                for r_i, pr in enumerate(prompts):
                    im_n, _, st_n = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=r_i, uninstrumented=True
                    )
                    assert im_n is not None
                    nat_imgs.append(im_n)
                    nat_times.append(float(st_n["timings"]["total_request_s"]))
                    nat_ct.append(clip_m.text_image_sim(im_n, pr) if clip_m.available else None)
                    nat_ci.append(clip_m.per_ref_subject_sims(im_n, imgs) if clip_m.available else None)
                    clean_cuda(dev)

                fe = QwenZeroDriftFrontendCache()
                _, bank_i8, st_i8 = rt.generate(
                    imgs,
                    prompts[0],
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
                    capture_sketch_step=probe_step,
                    capture_sketch_layers=probe_layers,
                )
                sk_i8 = st_i8["sketch_bank"]
                assert bank_i8 is not None and sk_i8 is not None
                r0_t = float(st_i8["timings"]["total_request_s"])
                cum_nat = float(sum(nat_times))

                for arm_lbl in (AGING_ARM, COMBINED_AGING_ARM):
                    arm_times = [r0_t]
                    mac_spds = [1.0]
                    psnrs: list[float] = []
                    mses: list[float] = []
                    exacts: list[bool] = []
                    lps: list[float] = []
                    dcts: list[float] = []
                    dcis: list[float] = []
                    fb_cnt = 0
                    for r_i in range(1, n_rounds):
                        pr = prompts[r_i]
                        if arm_lbl == AGING_ARM:
                            im_r, _, st_r = rt.generate(
                                imgs,
                                pr,
                                image_hashes=hashes,
                                schedule=nat_sched,
                                supply_mode="async_h2d_int8",
                                cross_bank=bank_i8,
                                packed_int8=True,
                                frontend_cache=fe,
                                use_c1_cache=True,
                                use_c2_vit_cache=True,
                                online_observer=make_gpu_observer(cross_cfg_aging, [sk_i8], k_refs, dev),
                                seed=r_i,
                            )
                        else:
                            im_r, st_r = run_qwen_online_plus_cachedit(
                                rt,
                                images=imgs,
                                image_hashes=hashes,
                                prompt=pr,
                                seed=r_i,
                                cross_bank=bank_i8,
                                sketch_banks=[sk_i8],
                                cross_cfg=cross_cfg_aging,
                                dbcache_cfg=dc_combined,
                                frontend_cache=fe,
                                use_c1_cache=True,
                                use_c2_vit_cache=True,
                                packed_int8=True,
                                num_steps=n_steps,
                                branches=branches,
                            )
                        assert im_r is not None
                        arm_times.append(float(st_r["timings"]["total_request_s"]))
                        mac_spds.append(float(st_r.get("theoretical_macs_speedup", 1.0)))
                        dec = st_r.get("online_decision") or {}
                        if dec.get("fallback_mode") in ("late25", "full_fresh"):
                            fb_cnt += 1
                        qm = compute_image_metrics(nat_imgs[r_i], im_r, lpips_metric=lpips_m)
                        psnrs.append(float(qm["psnr"]))
                        mses.append(float(qm["mse"]))
                        exacts.append(bool(qm["exact_rgb_match"]))
                        if qm["lpips"] is not None:
                            lps.append(float(qm["lpips"]))
                        if clip_m.available and nat_ct[r_i] is not None:
                            dcts.append(float(clip_m.text_image_sim(im_r, pr) - nat_ct[r_i]))  # type: ignore[operator]
                        if clip_m.available and nat_ci[r_i] is not None:
                            cur_ci = clip_m.per_ref_subject_sims(im_r, imgs)
                            dcis.append(float(statistics.mean(a - b for a, b in zip(cur_ci, nat_ci[r_i]))))  # type: ignore[arg-type]
                        clean_cuda(dev)
                    r5_row = _build_r5_row(
                        model=model_key,
                        case_id=c["id"],
                        k_refs=k_refs,
                        n_rounds=n_rounds,
                        arm=arm_lbl,
                        cum_nat=cum_nat,
                        arm_times=arm_times,
                        nat_times=nat_times,
                        psnrs=psnrs,
                        mses=mses,
                        exacts=exacts,
                        lps=lps,
                        dcts=dcts,
                        dcis=dcis,
                        mac_spds=mac_spds,
                        fb_cnt=fb_cnt,
                        eval_rounds=max(1, n_rounds - 1),
                    )
                    r5_row["handoff_age"] = int(h_cal)
                    r5_rows.append(r5_row)

                bank_i8.clear()
                sk_i8.clear()
                clean_cuda(dev)

        del pipe_q, rt
        clean_cuda(dev)

    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": model_key,
        "mode": mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "handoff_age": int(h_cal),
        "handoff_age_source": h_src,
        "cal12_handoff_selection": h_sel,
        "cal_source": cal_src,
        "rows": f36_rows,
        "final36_summary": aggregate_dense_eval_rows(f36_rows, model_label=model_key, split_label="Final36"),
        "val12": {
            "rows": val_rows,
            "arm_summary": aggregate_dense_eval_rows(val_rows, model_label=model_key, split_label="Val12")["arm_summary"],
        },
        "r5_sessions": r5_rows,
        "load_info": load_info,
        "env": env_info,
    }
    write_shard_outputs(out_dir, payload, _build_md_report(payload))
    return payload


def _run_omnigen2_aging(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H10A_O_a"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        flux2_override=cfg.get("flux2_model"),
        omnigen2_override=cfg.get("omnigen2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    if bool(cfg.get("skip_omnigen2", False)):
        return skipped_by_flag_result(shard_id, "omnigen2 skipped by flag", out_dir, env_info)
    model_path = find_omnigen2_model(cfg.get("omnigen2_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "Missing omnigen2 model", out_dir, env_info)

    h_cal_disk, h_src, h_sel = resolve_frozen_handoff_age("omnigen2", cfg, out_dir)
    cal_all = load_multiref_bundle("multiref_cal12")["cases"]
    val_all = load_multiref_bundle("multiref_holdout12")["cases"]
    f36_all = load_multiref_bundle("multiref_final36")["cases"]
    f36_cases = _slice_cases(f36_all, cfg.get("f36_slice"), mode=mode, smoke_limit=2)
    val_cases = _slice_cases(val_all, cfg.get("val_slice"), mode=mode, smoke_limit=1)
    run_r5 = bool(cfg.get("run_r5", False))
    n_f36_p = 1 if mode == "smoke" else 2
    n_val_p = 1 if mode == "smoke" else 2

    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    f36_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    r5_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        bundle, load_info = load_omnigen2_pipeline(str(model_path), device=lease.torch_device)
        n_l = len(bundle.transformer.layers)
        cal_obj = _load_omnigen2_cal(cfg, out_dir, mode=mode, n_layers=n_l)
        pars = _default_cfg_from_cal(cal_obj, n_l)
        lay = pars["lay"]
        n_steps = int(lay["steps"])
        cross_cfg: OnlineSelectorConfig = pars["cross_cfg"]
        dc_combined = pars["dc_combined"]
        rt = PerRefOmniGen2SCARuntime(bundle, height=512, width=512)
        warmup_omnigen2_runtime(rt, val_cases[0] if val_cases else f36_cases[0])

        if h_cal_disk is None:
            cal_sub = _select_stratified_cal_cases(cal_all, mode=mode, n_formal=4)
            h_cal, h_sel = _calibrate_handoff_omnigen2(
                rt,
                cal_sub,
                start_step=int(cross_cfg.reuse_start_cross),
                within_anc=int(lay["within_anchor_step"]),
                n_steps=n_steps,
                mode=mode,
                lpips_m=lpips_m,
                dev=dev,
            )
            h_src = "cal12_inline_fallback"
            cal_out = out_dir.parent / "frozen_calibration_omnigen2_aging.json"
            cal_out.write_text(json.dumps(h_sel, indent=2) + "\n", encoding="utf-8")
        else:
            h_cal = int(h_cal_disk)

        cross_cfg_aging = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "handoff_age": h_cal})
        cap_calls = post_handoff_cross_calls(
            int(cross_cfg_aging.reuse_start_cross), h_cal, n_steps, OMNIGEN2_CFG_BRANCHES
        )
        full_cross_n = len(lay["late50_calls"]) if "late50_calls" in lay else len(OMNIGEN2_LATE50_CALLS)
        probe_step = int(lay.get("probe_step", OMNIGEN2_PROBE_STEP))
        probe_layers = tuple(lay.get("probe_layers", OMNIGEN2_PROBE_LAYERS))

        def _eval_split(cases: list[dict[str, Any]], split_label: str, n_p: int) -> list[dict[str, Any]]:
            out_rows: list[dict[str, Any]] = []
            for c in cases:
                imgs, hashes, _, _ = resize_case_images(c, resolution=512)
                k_refs = len(imgs)
                nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)
                fe = OmniGen2ZeroDriftFrontendCache()
                _, bank_i8, st_cap = rt.generate(
                    imgs,
                    str(c["p1_prompt"]),
                    image_hashes=hashes,
                    schedule=nat_sched,
                    num_inference_steps=n_steps,
                    capture_cross_calls=cap_calls,
                    capture_dtype="int8",
                    packed_int8=True,
                    frontend_cache=fe,
                    use_c1_cache=True,
                    use_c2_vit_cache=True,
                    populate_frontend_cache=True,
                    seed=0,
                    capture_sketch_step=probe_step,
                    capture_sketch_layers=probe_layers,
                )
                sk_i8 = st_cap["sketch_bank"]
                assert bank_i8 is not None and sk_i8 is not None
                bank_mib = float(bank_i8.nbytes) / (1024.0**2)

                if split_label == "Final36":
                    prompts = synthesize_r3_prompts(c)[:n_p]
                    eids = [f"{c['id']}_r{i + 1}" for i in range(len(prompts))]
                    r_nums: list[int | None] = [i + 1 for i in range(len(prompts))]
                else:
                    pkeys = ["s1_prompt"] if n_p == 1 else ["s1_prompt", "s2_prompt"]
                    prompts = [str(c[k]) for k in pkeys]
                    eids = [f"{c['id']}_p{i + 1}" for i in range(len(prompts))]
                    r_nums = [None for _ in prompts]

                for p_idx, (eid, pr, r_num) in enumerate(zip(eids, prompts, r_nums)):
                    ev_seed = 1 + p_idx
                    nat_im, _, nat_st = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps, seed=ev_seed, uninstrumented=True
                    )
                    assert nat_im is not None
                    nat_tot = float(nat_st["timings"]["total_request_s"])
                    nat_den = float(nat_st["timings"]["denoise_s"])
                    nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
                    nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

                    ag_im, _, ag_st = rt.generate(
                        imgs,
                        pr,
                        image_hashes=hashes,
                        schedule=nat_sched,
                        num_inference_steps=n_steps,
                        supply_mode="async_h2d_int8",
                        cross_bank=bank_i8,
                        packed_int8=True,
                        frontend_cache=fe,
                        use_c1_cache=True,
                        use_c2_vit_cache=True,
                        online_observer=make_gpu_observer(cross_cfg_aging, [sk_i8], k_refs, dev),
                        seed=ev_seed,
                    )
                    cb_im, cb_st = run_omnigen2_online_plus_cachedit(
                        rt,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=pr,
                        seed=ev_seed,
                        cross_bank=bank_i8,
                        sketch_banks=[sk_i8],
                        cross_cfg=cross_cfg_aging,
                        dbcache_cfg=dc_combined,
                        frontend_cache=fe,
                        use_c1_cache=True,
                        use_c2_vit_cache=True,
                        packed_int8=True,
                        num_inference_steps=n_steps,
                    )
                    for arm_lbl, im_x, st_x in ((AGING_ARM, ag_im, ag_st), (COMBINED_AGING_ARM, cb_im, cb_st)):
                        assert im_x is not None
                        row = _record_eval_row(
                            rows=out_rows,
                            eval_id=eid,
                            case=c,
                            imgs=imgs,
                            prompt=pr,
                            ev_seed=ev_seed,
                            arm_lbl=arm_lbl,
                            nat_im=nat_im,
                            nat_tot=nat_tot,
                            nat_den=nat_den,
                            nat_ct=nat_ct,
                            nat_ci=nat_ci,
                            cand_im=im_x,
                            cand_st=st_x,
                            lpips_m=lpips_m,
                            clip_m=clip_m,
                            round_idx=r_num,
                        )
                        needed_n = _count_cross_calls_qwen_or_omni(
                            kind="omnigen2", st=st_x, nat_sched=nat_sched, cfg_aging=cross_cfg_aging
                        )
                        _annotate_aging_row(
                            row,
                            model_key="omnigen2",
                            h_cal=h_cal,
                            nat_tot=nat_tot,
                            nat_den=nat_den,
                            cand_st=st_x,
                            cross_calls_needed=needed_n,
                            full_cross_calls=full_cross_n,
                            bank_int8_mib=bank_mib,
                        )
                    clean_cuda(dev)

                bank_i8.clear()
                sk_i8.clear()
                clean_cuda(dev)
            return out_rows

        f36_rows = _eval_split(f36_cases, "Final36", n_f36_p)
        val_rows = _eval_split(val_cases, "Val12", n_val_p)

        if run_r5:
            dev6_cases = load_multiref_bundle("multiref_dev6")["cases"]
            r5_targets = (
                [c for c in dev6_cases if c["id"] == "dev_mo2"][:1]
                if mode == "smoke"
                else [c for c in dev6_cases if c["id"] in _R5_CASE_IDS]
            )
            n_rounds = 3 if mode == "smoke" else 5
            for c in r5_targets:
                imgs, hashes, _, _ = resize_case_images(c, resolution=512)
                k_refs = len(imgs)
                prompts = synthesize_r5_prompts(c)[:n_rounds]
                nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)
                nat_imgs, nat_times, nat_ct, nat_ci = [], [], [], []
                for r_i, pr in enumerate(prompts):
                    im_n, _, st_n = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps, seed=r_i, uninstrumented=True
                    )
                    assert im_n is not None
                    nat_imgs.append(im_n)
                    nat_times.append(float(st_n["timings"]["total_request_s"]))
                    nat_ct.append(clip_m.text_image_sim(im_n, pr) if clip_m.available else None)
                    nat_ci.append(clip_m.per_ref_subject_sims(im_n, imgs) if clip_m.available else None)
                    clean_cuda(dev)

                fe = OmniGen2ZeroDriftFrontendCache()
                _, bank_i8, st_i8 = rt.generate(
                    imgs,
                    prompts[0],
                    image_hashes=hashes,
                    schedule=nat_sched,
                    num_inference_steps=n_steps,
                    capture_cross_calls=cap_calls,
                    capture_dtype="int8",
                    packed_int8=True,
                    frontend_cache=fe,
                    use_c1_cache=True,
                    use_c2_vit_cache=True,
                    populate_frontend_cache=True,
                    seed=0,
                    capture_sketch_step=probe_step,
                    capture_sketch_layers=probe_layers,
                )
                sk_i8 = st_i8["sketch_bank"]
                assert bank_i8 is not None and sk_i8 is not None
                r0_t = float(st_i8["timings"]["total_request_s"])
                cum_nat = float(sum(nat_times))

                for arm_lbl in (AGING_ARM, COMBINED_AGING_ARM):
                    arm_times = [r0_t]
                    mac_spds = [1.0]
                    psnrs: list[float] = []
                    mses: list[float] = []
                    exacts: list[bool] = []
                    lps: list[float] = []
                    dcts: list[float] = []
                    dcis: list[float] = []
                    fb_cnt = 0
                    for r_i in range(1, n_rounds):
                        pr = prompts[r_i]
                        if arm_lbl == AGING_ARM:
                            im_r, _, st_r = rt.generate(
                                imgs,
                                pr,
                                image_hashes=hashes,
                                schedule=nat_sched,
                                num_inference_steps=n_steps,
                                supply_mode="async_h2d_int8",
                                cross_bank=bank_i8,
                                packed_int8=True,
                                frontend_cache=fe,
                                use_c1_cache=True,
                                use_c2_vit_cache=True,
                                online_observer=make_gpu_observer(cross_cfg_aging, [sk_i8], k_refs, dev),
                                seed=r_i,
                            )
                        else:
                            im_r, st_r = run_omnigen2_online_plus_cachedit(
                                rt,
                                images=imgs,
                                image_hashes=hashes,
                                prompt=pr,
                                seed=r_i,
                                cross_bank=bank_i8,
                                sketch_banks=[sk_i8],
                                cross_cfg=cross_cfg_aging,
                                dbcache_cfg=dc_combined,
                                frontend_cache=fe,
                                use_c1_cache=True,
                                use_c2_vit_cache=True,
                                packed_int8=True,
                                num_inference_steps=n_steps,
                            )
                        assert im_r is not None
                        arm_times.append(float(st_r["timings"]["total_request_s"]))
                        mac_spds.append(float(st_r.get("theoretical_macs_speedup", 1.0)))
                        dec = st_r.get("online_decision") or {}
                        if dec.get("fallback_mode") in ("late25", "full_fresh"):
                            fb_cnt += 1
                        qm = compute_image_metrics(nat_imgs[r_i], im_r, lpips_metric=lpips_m)
                        psnrs.append(float(qm["psnr"]))
                        mses.append(float(qm["mse"]))
                        exacts.append(bool(qm["exact_rgb_match"]))
                        if qm["lpips"] is not None:
                            lps.append(float(qm["lpips"]))
                        if clip_m.available and nat_ct[r_i] is not None:
                            dcts.append(float(clip_m.text_image_sim(im_r, pr) - nat_ct[r_i]))  # type: ignore[operator]
                        if clip_m.available and nat_ci[r_i] is not None:
                            cur_ci = clip_m.per_ref_subject_sims(im_r, imgs)
                            dcis.append(float(statistics.mean(a - b for a, b in zip(cur_ci, nat_ci[r_i]))))  # type: ignore[arg-type]
                        clean_cuda(dev)
                    r5_row = _build_r5_row(
                        model="omnigen2",
                        case_id=c["id"],
                        k_refs=k_refs,
                        n_rounds=n_rounds,
                        arm=arm_lbl,
                        cum_nat=cum_nat,
                        arm_times=arm_times,
                        nat_times=nat_times,
                        psnrs=psnrs,
                        mses=mses,
                        exacts=exacts,
                        lps=lps,
                        dcts=dcts,
                        dcis=dcis,
                        mac_spds=mac_spds,
                        fb_cnt=fb_cnt,
                        eval_rounds=max(1, n_rounds - 1),
                    )
                    r5_row["handoff_age"] = int(h_cal)
                    r5_rows.append(r5_row)

                bank_i8.clear()
                sk_i8.clear()
                clean_cuda(dev)

        del bundle, rt
        clean_cuda(dev)

    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": "omnigen2",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "handoff_age": int(h_cal),
        "handoff_age_source": h_src,
        "cal12_handoff_selection": h_sel,
        "cal_source": "calibrated_omnigen2",
        "rows": f36_rows,
        "final36_summary": aggregate_dense_eval_rows(f36_rows, model_label="omnigen2", split_label="Final36"),
        "val12": {
            "rows": val_rows,
            "arm_summary": aggregate_dense_eval_rows(val_rows, model_label="omnigen2", split_label="Val12")["arm_summary"],
        },
        "r5_sessions": r5_rows,
        "load_info": load_info,
        "env": env_info,
    }
    write_shard_outputs(out_dir, payload, _build_md_report(payload))
    return payload


def _run_flux2_aging(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H10A_F"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        flux2_override=cfg.get("flux2_model"),
        omnigen2_override=cfg.get("omnigen2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    if bool(cfg.get("skip_flux2", False)):
        return skipped_by_flag_result(shard_id, "flux2 skipped by flag", out_dir, env_info)
    model_path = find_flux2_model(cfg.get("flux2_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "Missing flux2 model", out_dir, env_info)

    cal_obj, cal_src = _load_frozen_cal("flux2", cfg, out_dir)
    cross_cfg = OnlineSelectorConfig.from_dict(cal_obj.get("online_cross") or default_selector_config("flux2", mode="cross").to_dict())
    h_cal_disk, h_src, h_sel = resolve_frozen_handoff_age("flux2", cfg, out_dir)

    cal_all = load_multiref_bundle("multiref_cal12")["cases"]
    val_all = load_multiref_bundle("multiref_holdout12")["cases"]
    f36_all = load_multiref_bundle("multiref_final36")["cases"]
    f36_cases = _slice_cases(f36_all, cfg.get("f36_slice"), mode=mode, smoke_limit=2)
    val_cases = _slice_cases(val_all, cfg.get("val_slice"), mode=mode, smoke_limit=1)
    run_r5 = bool(cfg.get("run_r5", True))
    n_f36_p = 1 if mode == "smoke" else 2
    n_val_p = 1 if mode == "smoke" else 2
    n_steps = 4

    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    f36_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    r5_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        pipe_f, load_info = load_flux2_pipeline(str(model_path), device=lease.torch_device)
        warmup_flux2_pipeline(pipe_f, val_cases[0] if val_cases else f36_cases[0], resolution=512)

        if h_cal_disk is None:
            cal_sub = _select_stratified_cal_cases(cal_all, mode=mode, n_formal=4)
            h_cal, h_sel = _calibrate_handoff_flux2(
                pipe_f,
                cal_sub,
                start_step=int(cross_cfg.reuse_start_cross),
                n_steps=n_steps,
                lpips_m=lpips_m,
                dev=dev,
            )
            h_src = "cal12_inline_flux2"
            cal_out = out_dir.parent / "frozen_calibration_flux2_aging.json"
            cal_out.write_text(json.dumps(h_sel, indent=2) + "\n", encoding="utf-8")
        else:
            h_cal = int(h_cal_disk)

        cross_cfg_aging = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "handoff_age": h_cal})
        cap_steps = post_handoff_cross_steps(int(cross_cfg_aging.reuse_start_cross), h_cal, n_steps)
        full_cross_n = len(FLUX2_REUSE_STEPS)

        def _eval_split(cases: list[dict[str, Any]], split_label: str, n_p: int) -> list[dict[str, Any]]:
            out_rows: list[dict[str, Any]] = []
            for c in cases:
                imgs, hashes, ch, cw = resize_case_images(c, resolution=512)
                k_refs = len(imgs)
                c1 = Flux2C1Cache()
                cap = run_flux2_request(
                    pipe_f,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=str(c["p1_prompt"]),
                    height=ch,
                    width=cw,
                    num_inference_steps=n_steps,
                    seed=0,
                    use_c1_cache=True,
                    c1_cache=c1,
                    capture_steps=cap_steps,
                    capture_dtype="int8",
                    packed_int8=True,
                    capture_sketch_step=FLUX2_PROBE_STEP,
                    capture_sketch_layers=FLUX2_PROBE_LAYERS,
                )
                bank_i8, sk_i8 = cap["capture_bank"], cap["sketch_bank"]
                assert bank_i8 is not None and sk_i8 is not None
                bank_mib = float(bank_i8.nbytes) / (1024.0**2)

                if split_label == "Final36":
                    prompts = synthesize_r3_prompts(c)[:n_p]
                    eids = [f"{c['id']}_r{i + 1}" for i in range(len(prompts))]
                    r_nums: list[int | None] = [i + 1 for i in range(len(prompts))]
                else:
                    pkeys = ["s1_prompt"] if n_p == 1 else ["s1_prompt", "s2_prompt"]
                    prompts = [str(c[k]) for k in pkeys]
                    eids = [f"{c['id']}_p{i + 1}" for i in range(len(prompts))]
                    r_nums = [None for _ in prompts]

                for p_idx, (eid, pr, r_num) in enumerate(zip(eids, prompts, r_nums)):
                    ev_seed = 1 + p_idx
                    nat_r = run_flux2_request(
                        pipe_f,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=pr,
                        height=ch,
                        width=cw,
                        num_inference_steps=n_steps,
                        seed=ev_seed,
                        use_c1_cache=False,
                        uninstrumented=True,
                    )
                    nat_im = nat_r["image"]
                    nat_tot = float(nat_r["timings"]["total_request_s"])
                    nat_den = float(nat_r["timings"]["denoise_s"])
                    nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
                    nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

                    ag_r = run_flux2_request(
                        pipe_f,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=pr,
                        height=ch,
                        width=cw,
                        num_inference_steps=n_steps,
                        seed=ev_seed,
                        use_c1_cache=True,
                        c1_cache=c1,
                        supply_mode="async_h2d_int8",
                        cross_bank=bank_i8,
                        packed_int8=True,
                        online_observer=make_gpu_observer(cross_cfg_aging, [sk_i8], k_refs, dev),
                    )
                    row = _record_eval_row(
                        rows=out_rows,
                        eval_id=eid,
                        case=c,
                        imgs=imgs,
                        prompt=pr,
                        ev_seed=ev_seed,
                        arm_lbl=AGING_ARM,
                        nat_im=nat_im,
                        nat_tot=nat_tot,
                        nat_den=nat_den,
                        nat_ct=nat_ct,
                        nat_ci=nat_ci,
                        cand_im=ag_r["image"],
                        cand_st=ag_r,
                        lpips_m=lpips_m,
                        clip_m=clip_m,
                        round_idx=r_num,
                    )
                    needed_n = _count_cross_steps_flux2(
                        st=ag_r, hashes=hashes, cfg_aging=cross_cfg_aging, num_steps=n_steps
                    )
                    _annotate_aging_row(
                        row,
                        model_key="flux2-klein-4b",
                        h_cal=h_cal,
                        nat_tot=nat_tot,
                        nat_den=nat_den,
                        cand_st=ag_r,
                        cross_calls_needed=needed_n,
                        full_cross_calls=full_cross_n,
                        bank_int8_mib=bank_mib,
                    )
                    clean_cuda(dev)

                bank_i8.clear()
                sk_i8.clear()
                clean_cuda(dev)
            return out_rows

        f36_rows = _eval_split(f36_cases, "Final36", n_f36_p)
        val_rows = _eval_split(val_cases, "Val12", n_val_p)

        if run_r5:
            dev6_cases = load_multiref_bundle("multiref_dev6")["cases"]
            r5_targets = (
                [c for c in dev6_cases if c["id"] == "dev_mo2"][:1]
                if mode == "smoke"
                else [c for c in dev6_cases if c["id"] in _R5_CASE_IDS]
            )
            n_rounds = 3 if mode == "smoke" else 5
            for c in r5_targets:
                imgs, hashes, ch, cw = resize_case_images(c, resolution=512)
                k_refs = len(imgs)
                prompts = synthesize_r5_prompts(c)[:n_rounds]
                nat_imgs, nat_times, nat_ct, nat_ci = [], [], [], []
                for r_i, pr in enumerate(prompts):
                    nr = run_flux2_request(
                        pipe_f,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=pr,
                        height=ch,
                        width=cw,
                        num_inference_steps=n_steps,
                        seed=r_i,
                        use_c1_cache=False,
                        uninstrumented=True,
                    )
                    nat_imgs.append(nr["image"])
                    nat_times.append(float(nr["timings"]["total_request_s"]))
                    nat_ct.append(clip_m.text_image_sim(nr["image"], pr) if clip_m.available else None)
                    nat_ci.append(clip_m.per_ref_subject_sims(nr["image"], imgs) if clip_m.available else None)
                    clean_cuda(dev)

                c1 = Flux2C1Cache()
                cap0 = run_flux2_request(
                    pipe_f,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=prompts[0],
                    height=ch,
                    width=cw,
                    num_inference_steps=n_steps,
                    seed=0,
                    use_c1_cache=True,
                    c1_cache=c1,
                    capture_steps=cap_steps,
                    capture_dtype="int8",
                    packed_int8=True,
                    capture_sketch_step=FLUX2_PROBE_STEP,
                    capture_sketch_layers=FLUX2_PROBE_LAYERS,
                )
                bank_i8, sk_i8 = cap0["capture_bank"], cap0["sketch_bank"]
                assert bank_i8 is not None and sk_i8 is not None
                arm_times = [float(cap0["timings"]["total_request_s"])]
                mac_spds = [1.0]
                psnrs: list[float] = []
                mses: list[float] = []
                exacts: list[bool] = []
                lps: list[float] = []
                dcts: list[float] = []
                dcis: list[float] = []
                fb_cnt = 0
                for r_i in range(1, n_rounds):
                    pr = prompts[r_i]
                    res_r = run_flux2_request(
                        pipe_f,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=pr,
                        height=ch,
                        width=cw,
                        num_inference_steps=n_steps,
                        seed=r_i,
                        use_c1_cache=True,
                        c1_cache=c1,
                        supply_mode="async_h2d_int8",
                        cross_bank=bank_i8,
                        packed_int8=True,
                        online_observer=make_gpu_observer(cross_cfg_aging, [sk_i8], k_refs, dev),
                    )
                    arm_times.append(float(res_r["timings"]["total_request_s"]))
                    mac_spds.append(float(res_r.get("theoretical_macs_speedup", 1.0)))
                    dec = res_r.get("online_decision") or {}
                    if dec.get("fallback_mode") in ("late25", "full_fresh"):
                        fb_cnt += 1
                    qm = compute_image_metrics(nat_imgs[r_i], res_r["image"], lpips_metric=lpips_m)
                    psnrs.append(float(qm["psnr"]))
                    mses.append(float(qm["mse"]))
                    exacts.append(bool(qm["exact_rgb_match"]))
                    if qm["lpips"] is not None:
                        lps.append(float(qm["lpips"]))
                    if clip_m.available and nat_ct[r_i] is not None:
                        dcts.append(float(clip_m.text_image_sim(res_r["image"], pr) - nat_ct[r_i]))  # type: ignore[operator]
                    if clip_m.available and nat_ci[r_i] is not None:
                        cur_ci = clip_m.per_ref_subject_sims(res_r["image"], imgs)
                        dcis.append(float(statistics.mean(a - b for a, b in zip(cur_ci, nat_ci[r_i]))))  # type: ignore[arg-type]
                    clean_cuda(dev)

                r5_row = _build_r5_row(
                    model="flux2-klein-4b",
                    case_id=c["id"],
                    k_refs=k_refs,
                    n_rounds=n_rounds,
                    arm=AGING_ARM,
                    cum_nat=float(sum(nat_times)),
                    arm_times=arm_times,
                    nat_times=nat_times,
                    psnrs=psnrs,
                    mses=mses,
                    exacts=exacts,
                    lps=lps,
                    dcts=dcts,
                    dcis=dcis,
                    mac_spds=mac_spds,
                    fb_cnt=fb_cnt,
                    eval_rounds=max(1, n_rounds - 1),
                )
                r5_row["handoff_age"] = int(h_cal)
                r5_rows.append(r5_row)
                bank_i8.clear()
                sk_i8.clear()
                clean_cuda(dev)

        del pipe_f
        clean_cuda(dev)

    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": "flux2-klein-4b",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "handoff_age": int(h_cal),
        "handoff_age_source": h_src,
        "cal12_handoff_selection": h_sel,
        "cal_source": cal_src,
        "rows": f36_rows,
        "final36_summary": aggregate_dense_eval_rows(f36_rows, model_label="flux2-klein-4b", split_label="Final36"),
        "val12": {
            "rows": val_rows,
            "arm_summary": aggregate_dense_eval_rows(val_rows, model_label="flux2-klein-4b", split_label="Val12")["arm_summary"],
        },
        "r5_sessions": r5_rows,
        "load_info": load_info,
        "env": env_info,
    }
    write_shard_outputs(out_dir, payload, _build_md_report(payload))
    return payload


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    model = str(cfg.get("model", "")).strip()
    if model == "qwen":
        return _run_qwen_like_aging(cfg, is_lightning=False)
    if model == "qwen_lightning8":
        return _run_qwen_like_aging(cfg, is_lightning=True)
    if model == "omnigen2":
        return _run_omnigen2_aging(cfg)
    if model == "flux2":
        return _run_flux2_aging(cfg)
    raise ValueError(f"Unknown H10A aging model={model!r}")
