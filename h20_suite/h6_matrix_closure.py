# SPDX-License-Identifier: Apache-2.0
"""Shard H6 (v2.3): Dense Matrix Closure (Qwen / FLUX.2 / OmniGen2) across all baselines, datasets & scales."""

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
    load_waterfall_bundle,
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
    find_qwen_model,
    utc_now,
)
from .flux2_runtime import Flux2C1Cache, load_flux2_pipeline, run_flux2_request
from .h1_cal_val_selector import _select_best_selector_cfg
from .h4_naive_baselines import _compute_break_even
from .h4_public_datasets import _aggregate_public_rows
from .h5_ortho_scaling_probe import (
    _calibrate_qwen_conservative_teacache,
    _load_frozen_cal,
    calibrate_qwen_combined_cachedit,
    load_qwen_ortho_cal,
)
from .metrics import (
    OfflineClipImageMetric,
    OfflineLpipsMetric,
    cluster_bootstrap_ci,
    compute_full_quality_metrics,
    compute_image_metrics,
    rgb_sha256,
    summarize_psnr_mse,
)
from .naive_baselines import (
    DBCacheConfig,
    RegionEConfig,
    ToCaConfig,
    run_flux2_cachedit,
    run_flux2_naive_regione,
    run_flux2_online_plus_cachedit,
    run_flux2_toca,
    run_qwen_cachedit,
    run_qwen_naive_regione,
    run_qwen_online_plus_cachedit,
    run_qwen_toca,
    suggest_cachedit_candidates,
)
from .omnigen2_runtime import (
    OMNIGEN2_CFG_BRANCHES,
    OMNIGEN2_LATE25_START_STEP,
    OMNIGEN2_LATE50_CALLS,
    OMNIGEN2_LATE50_START_STEP,
    OMNIGEN2_NUM_STEPS,
    OMNIGEN2_PROBE_LAYERS,
    OMNIGEN2_PROBE_STEP,
    OMNIGEN2_WITHIN_ANCHOR_STEP,
    OmniGen2ZeroDriftFrontendCache,
    PerRefOmniGen2SCARuntime,
    build_omnigen2_schedule,
    install_omnigen2_cachedit,
    install_omnigen2_teacache,
    load_omnigen2_pipeline,
    run_omnigen2_cachedit,
    run_omnigen2_naive_regione,
    run_omnigen2_online_plus_cachedit,
    run_omnigen2_teacache,
    run_omnigen2_toca,
)
from .online_selector import GpuSketchBank, OnlineSelectorConfig
from .public_datasets import PublicMultiTurnCase, load_imgedit_sessions, load_magicbrush_sessions
from .qwen_runtime import (
    PerRefQwenSCARuntime,
    QwenZeroDriftFrontendCache,
    build_qwen_schedule,
    load_qwen_pipeline,
)
from .teacache_baseline import LINEAR_TEACACHE_COEFFS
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
    run_flux2_teacache,
    run_qwen_teacache,
    suggest_teacache_candidates,
    warmup_flux2_pipeline,
    warmup_omnigen2_runtime,
    warmup_qwen_runtime,
)

DENSE_EVAL_ARMS_ORDER: tuple[str, ...] = (
    "Native",
    "Strong-Within-PerRef",
    "Cross-WholeBundle",
    "Online-PerRef-AlgoOnly",
    "Online-PerRef-FullSystem",
    "Combined-Online+CacheDiT",
    "TeaCache-Safe",
    "TeaCache-Conservative",
    "TeaCache-Fast",
    "CacheDiT-Safe",
    "CacheDiT-Fast",
    "ToCa-Safe",
    "ToCa-Fast",
    "RegionE-Safe",
    "RegionE-Fast",
    "RegionE-4Step-NoAVD",
)


def aggregate_dense_eval_rows(rows: list[dict[str, Any]], *, model_label: str, split_label: str) -> dict[str, Any]:
    """Aggregate per-eval-point rows over all internal, online, combined, and naive baseline arms."""
    by_arm: dict[str, list[dict[str, Any]]] = {}
    by_pt_arm: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)
        by_pt_arm[(r["eval_id"], r["arm"])] = r

    extra_arms = [a for a in by_arm if a not in DENSE_EVAL_ARMS_ORDER]
    arm_summary: list[dict[str, Any]] = []
    for arm in (*DENSE_EVAL_ARMS_ORDER, *sorted(extra_arms)):
        items = by_arm.get(arm, [])
        if not items:
            continue
        lps = [float(x["lpips"]) for x in items if x.get("lpips") is not None]
        p_info = summarize_psnr_mse(
            [float(x["psnr"]) for x in items if x.get("psnr") is not None],
            mse_values=([float(x["mse"]) for x in items] if all(x.get("mse") is not None for x in items) else None),
        )
        lp_c: dict[str, list[float]] = {}
        spd_c: dict[str, list[float]] = {}
        dct_c: dict[str, list[float]] = {}
        dci_c: dict[str, list[float]] = {}
        for x in items:
            cid = str(x["case_id"])
            if x.get("lpips") is not None:
                lp_c.setdefault(cid, []).append(float(x["lpips"]))
            spd_c.setdefault(cid, []).append(float(x["e2e_speedup"]))
            if x.get("delta_clip_t") is not None:
                dct_c.setdefault(cid, []).append(float(x["delta_clip_t"]))
            if x.get("delta_mean_ref_clip_i") is not None:
                dci_c.setdefault(cid, []).append(float(x["delta_mean_ref_clip_i"]))
        macs = [float(x["mac_speedup"]) for x in items]
        pass05 = sum(1 for v in lps if v <= 0.05)
        fb_n = sum(1 for x in items if x.get("fallback_mode") in ("late25", "full_fresh"))
        skips = [float(x["cachedit_skip_rate"]) for x in items if x.get("cachedit_skip_rate") is not None]
        arm_summary.append(
            {
                "arm": arm,
                "n": len(items),
                "psnr_mean": p_info["mse_psnr"],
                "mse_psnr": p_info["mse_psnr"],
                "finite_psnr": p_info["finite_psnr"],
                "exact_match_rate": p_info["exact_match_rate"],
                "lpips_ci": cluster_bootstrap_ci(lp_c),
                "lpips_pass_05": f"{pass05}/{len(lps)}",
                "delta_clip_t_ci": cluster_bootstrap_ci(dct_c),
                "delta_mean_ref_clip_i_ci": cluster_bootstrap_ci(dci_c),
                "mac_speedup_mean": round(float(statistics.mean(macs)), 4),
                "e2e_speedup_ci": cluster_bootstrap_ci(spd_c),
                "fallback_rate": round(fb_n / max(1, len(items)), 3),
                "cachedit_skip_rate": round(float(statistics.mean(skips)), 4) if skips else None,
            }
        )

    cat_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        cat_map.setdefault((str(r.get("category", "")), r["arm"]), []).append(r)
    by_cat = [
        {
            "category": cat,
            "arm": arm,
            "n": len(items),
            "mean_lpips": round(float(statistics.mean(float(x["lpips"]) for x in items if x.get("lpips") is not None)), 4)
            if any(x.get("lpips") is not None for x in items)
            else None,
            "mean_e2e_speedup": round(float(statistics.mean(float(x["e2e_speedup"]) for x in items)), 4),
        }
        for (cat, arm), items in sorted(cat_map.items())
    ]

    paired: dict[str, Any] = {}
    eval_ids = sorted({r["eval_id"] for r in rows})
    for ours in ("Online-PerRef-FullSystem", "Combined-Online+CacheDiT"):
        if ours not in by_arm:
            continue
        for base in ("TeaCache-Safe", "TeaCache-Conservative", "CacheDiT-Safe", "ToCa-Safe", "RegionE-Safe", "RegionE-4Step-NoAVD"):
            if base not in by_arm:
                continue
            lp_d, sp_d = {}, {}
            for eid in eval_ids:
                ro = by_pt_arm.get((eid, ours))
                rb = by_pt_arm.get((eid, base))
                if ro is None or rb is None:
                    continue
                cid = str(ro["case_id"])
                if ro.get("lpips") is not None and rb.get("lpips") is not None:
                    lp_d.setdefault(cid, []).append(float(ro["lpips"]) - float(rb["lpips"]))
                sp_d.setdefault(cid, []).append(float(ro["e2e_speedup"]) - float(rb["e2e_speedup"]))
            if sp_d:
                paired[f"{ours}_vs_{base}"] = {
                    "n": sum(len(v) for v in sp_d.values()),
                    "delta_lpips_ci": cluster_bootstrap_ci(lp_d),
                    "delta_e2e_speedup_ci": cluster_bootstrap_ci(sp_d),
                }

    return {
        "model": model_label,
        "split": split_label,
        "n_cases": len({r["case_id"] for r in rows}),
        "n_eval_points": len(eval_ids),
        "arm_summary": arm_summary,
        "category_breakdown": by_cat,
        "paired_deltas": paired,
    }


def _step_layout(n_steps: int, n_layers: int) -> dict[str, Any]:
    probe_layers = tuple(l for l in (OMNIGEN2_PROBE_LAYERS if n_layers >= 31 else (0, 2, 4, 6)) if l < n_layers) or (0,)
    if n_steps == OMNIGEN2_NUM_STEPS:
        return {
            "steps": OMNIGEN2_NUM_STEPS,
            "probe_step": OMNIGEN2_PROBE_STEP,
            "probe_layers": probe_layers,
            "reuse_start_cross": OMNIGEN2_LATE50_START_STEP,
            "within_anchor_step": OMNIGEN2_WITHIN_ANCHOR_STEP,
            "late25_start": OMNIGEN2_LATE25_START_STEP,
            "late50_calls": OMNIGEN2_LATE50_CALLS,
            "reg_warmup": 6,
            "reg_post": 2,
            "reg_refresh": (16,),
            "db_warmup": 4,
            "toca_refresh": 4,
        }
    late50_s = max(1, n_steps // 2)
    late25_s = max(1, (3 * n_steps) // 4)
    probe_s = max(1, min(late50_s - 2, n_steps // 4))
    within_anc = max(probe_s + 1, late50_s - 1)
    calls = tuple(s * OMNIGEN2_CFG_BRANCHES + b for s in range(late50_s, n_steps) for b in range(OMNIGEN2_CFG_BRANCHES))
    return {
        "steps": int(n_steps),
        "probe_step": int(probe_s),
        "probe_layers": probe_layers,
        "reuse_start_cross": int(late50_s),
        "within_anchor_step": int(within_anc),
        "late25_start": int(late25_s),
        "late50_calls": calls,
        "reg_warmup": max(2, n_steps // 4),
        "reg_post": max(1, n_steps // 6),
        "reg_refresh": (max(3, (3 * n_steps) // 5),),
        "db_warmup": 2,
        "toca_refresh": 2,
    }


def _build_selective_omnigen2_schedule(
    arm_name: str,
    n_refs: int,
    reuse_refs: tuple[int, ...] | list[int],
    *,
    steps: int,
    start_step: int,
    mode: str = "cross",
    anchor_step: int | None = None,
) -> Any:
    calls = tuple(
        s * OMNIGEN2_CFG_BRANCHES + b
        for s in range(max(0, int(start_step)), int(steps))
        for b in range(OMNIGEN2_CFG_BRANCHES)
    )
    if mode == "cross":
        per_ref = {int(k): frozenset(calls) for k in reuse_refs if 0 <= int(k) < n_refs}
        return build_omnigen2_schedule("Online-PerRef", n_refs, steps=steps, per_ref_reuse_calls=per_ref)
    anc = int(anchor_step) if anchor_step is not None else max(0, int(start_step) - 1)
    actions = [[["fresh" for _ in range(n_refs)] for _ in range(OMNIGEN2_CFG_BRANCHES)] for _ in range(steps)]
    origins: list[list[list[int | None]]] = [
        [[None for _ in range(n_refs)] for _ in range(OMNIGEN2_CFG_BRANCHES)] for _ in range(steps)
    ]
    for k in reuse_refs:
        ki = int(k)
        if not (0 <= ki < n_refs):
            continue
        for s in range(max(anc + 1, int(start_step)), int(steps)):
            for b in range(OMNIGEN2_CFG_BRANCHES):
                actions[s][b][ki] = "within"
                origins[s][b][ki] = anc
    from .qwen_runtime import ArmSchedule

    return ArmSchedule(
        name=arm_name,
        steps=int(steps),
        branches=OMNIGEN2_CFG_BRANCHES,
        n_refs=n_refs,
        actions=tuple(tuple(tuple(r) for r in sr) for sr in actions),
        origins=tuple(tuple(tuple(r) for r in sr) for sr in origins),
        bank_source="none",
    )


def _resize_to_512_mult32(im: Image.Image) -> tuple[Image.Image, int, int]:
    w, h = im.size
    if w >= h:
        nh = max(256, min(512, (int(round(512 * h / max(1, w))) // 32) * 32))
        return im.convert("RGB").resize((512, nh), Image.Resampling.LANCZOS), nh, 512
    nw = max(256, min(512, (int(round(512 * w / max(1, h))) // 32) * 32))
    return im.convert("RGB").resize((nw, 512), Image.Resampling.LANCZOS), 512, nw


def _load_qwen_conservative_thresh(model: str, cfg: dict[str, Any], out_dir: Path, cal_obj: dict[str, Any]) -> float:
    search_dirs = [out_dir.parent.resolve()]
    if cfg.get("v2_run_dir"):
        search_dirs.append(Path(str(cfg["v2_run_dir"])).expanduser().resolve())
    if cfg.get("results_root"):
        search_dirs.append(Path(str(cfg["results_root"])).expanduser().resolve())
    for d in search_dirs:
        p = d / "H5Q_probe" / "result.json"
        if p.is_file():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                tcc = obj.get("teacache_conservative_cal") or {}
                if tcc.get("conservative_thresh") is not None:
                    return float(tcc["conservative_thresh"])
            except Exception:
                pass
    tc_cal = cal_obj.get("teacache") or {}
    if tc_cal.get("conservative_thresh") is not None:
        return float(tc_cal["conservative_thresh"])
    return max(0.03, round(float(tc_cal.get("safe_thresh", 0.16)) * 0.45, 4))


def _ensure_full_baseline_cal(cal: dict[str, Any], model: str, n_layers: int) -> dict[str, Any]:
    """Ensure ``toca`` and ``regione`` sections exist even when loaded from H1/built-in fallback calibration."""
    out = dict(cal)
    if "teacache" not in out or not isinstance(out["teacache"], dict):
        out["teacache"] = {"coefficients": list(LINEAR_TEACACHE_COEFFS), "safe_thresh": 0.15}
    if "toca" not in out or not isinstance(out["toca"], dict):
        out["toca"] = {
            "base": {"num_layers": int(n_layers), "fresh_threshold": (2 if model == "flux2" else 3)},
            "safe_fresh_ratio": 0.35,
            "fast_fresh_ratio": 0.15,
        }
    if "regione" not in out or not isinstance(out["regione"], dict):
        if model == "flux2":
            out["regione"] = {"partition_threshold": 0.8}
        else:
            out["regione"] = {
                "safe_cfg": {
                    "num_inference_steps": 28,
                    "warmup_step": 6,
                    "post_step": 2,
                    "refresh_steps": [16],
                    "partition_threshold": 0.9,
                    "cache_threshold": 0.03,
                    "erosion_dilation": True,
                    "enable_avd": True,
                }
            }
    return out


def _load_omnigen2_cal(cfg: dict[str, Any], out_dir: Path, *, mode: str, n_layers: int) -> dict[str, Any]:
    expected_steps = 10 if mode == "smoke" else OMNIGEN2_NUM_STEPS
    search_dirs = [out_dir.parent.resolve()]
    if cfg.get("v2_run_dir"):
        search_dirs.append(Path(str(cfg["v2_run_dir"])).expanduser().resolve())
    if cfg.get("results_root"):
        search_dirs.append(Path(str(cfg["results_root"])).expanduser().resolve())
    for d in search_dirs:
        for cand in (d / "frozen_calibration_omnigen2.json", d / "H6O_cal" / "result.json"):
            if not cand.is_file():
                continue
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                obj = raw["calibration"] if ("calibration" in raw and isinstance(raw["calibration"], dict)) else raw
                if (
                    isinstance(obj, dict)
                    and "online_cross" in obj
                    and "cache_dit" in obj
                    and int(obj.get("steps", 0)) == expected_steps
                ):
                    return obj
            except Exception:
                continue

    n_steps = expected_steps
    lay = _step_layout(n_steps, n_layers)
    cross_d = OnlineSelectorConfig(
        model="omnigen2",
        mode="cross",
        probe_step=lay["probe_step"],
        probe_layers=lay["probe_layers"],
        pool_stride=4,
        tau_reuse=0.35,
        tau_fallback=0.65,
        min_reuse_count=1,
        always_keep_top1_fresh_if_hetero=1.20,
        qwen_fallback_mode="late25",
        reuse_start_cross=lay["reuse_start_cross"],
        within_anchor_step=lay["within_anchor_step"],
    )
    within_d = OnlineSelectorConfig(
        model="omnigen2",
        mode="within",
        probe_step=lay["probe_step"],
        probe_layers=lay["probe_layers"],
        pool_stride=4,
        tau_reuse=0.25,
        tau_fallback=0.65,
        min_reuse_count=1,
        always_keep_top1_fresh_if_hetero=1.20,
        qwen_fallback_mode="fresh",
        reuse_start_cross=lay["reuse_start_cross"],
        within_anchor_step=lay["within_anchor_step"],
    )
    fn_b = max(1, min(4, max(1, n_layers // 4)))
    bn_b = max(1, min(4, max(0, n_layers - fn_b)))
    return {
        "steps": lay["steps"],
        "online_cross": cross_d.to_dict(),
        "strong_within": within_d.to_dict(),
        "teacache": {
            "coefficients": list(LINEAR_TEACACHE_COEFFS),
            "safe_thresh": 0.16,
            "conservative_thresh": 0.08,
            "fast_thresh": 0.28,
        },
        "cache_dit": {
            "base": {
                "fn_blocks": fn_b,
                "bn_blocks": bn_b,
                "max_warmup_steps": lay["db_warmup"],
                "max_continuous_cached_steps": 3,
            },
            "safe_thresh": 0.08,
            "fast_thresh": 0.14,
        },
        "toca": {
            "base": {"num_layers": n_layers, "fresh_threshold": lay["toca_refresh"]},
            "safe_fresh_ratio": 0.35,
            "fast_fresh_ratio": 0.15,
        },
        "regione": {
            "safe_cfg": {
                "num_inference_steps": lay["steps"],
                "warmup_step": lay["reg_warmup"],
                "post_step": lay["reg_post"],
                "refresh_steps": list(lay["reg_refresh"]),
                "partition_threshold": 0.85,
                "cache_threshold": 0.03,
                "erosion_dilation": True,
                "enable_avd": True,
            }
        },
    }


def _default_cfg_from_cal(cal: dict[str, Any], n_layers: int) -> dict[str, Any]:
    lay = _step_layout(int(cal.get("steps", OMNIGEN2_NUM_STEPS)), n_layers)
    cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
    within_cfg = OnlineSelectorConfig.from_dict(cal["strong_within"])
    tc_cal = cal["teacache"]
    tc_coeffs = tuple(float(x) for x in tc_cal.get("coefficients", LINEAR_TEACACHE_COEFFS))
    tc_safe = float(tc_cal["safe_thresh"])
    tc_cons = float(tc_cal.get("conservative_thresh", max(0.04, round(tc_safe * 0.5, 4))))
    dc_b = cal["cache_dit"]["base"]
    dc_safe = DBCacheConfig(
        fn_blocks=int(dc_b["fn_blocks"]),
        bn_blocks=int(dc_b["bn_blocks"]),
        max_warmup_steps=int(dc_b["max_warmup_steps"]),
        max_continuous_cached_steps=int(dc_b["max_continuous_cached_steps"]),
        residual_diff_threshold=float(cal["cache_dit"]["safe_thresh"]),
    )
    comb_d = cal["cache_dit"].get("combined_cache_dit")
    if isinstance(comb_d, dict) and comb_d.get("residual_diff_threshold") is not None:
        cb_b = comb_d.get("base") or dc_b
        dc_combined = DBCacheConfig(
            fn_blocks=int(cb_b["fn_blocks"]),
            bn_blocks=int(cb_b["bn_blocks"]),
            max_warmup_steps=int(cb_b["max_warmup_steps"]),
            max_continuous_cached_steps=int(cb_b["max_continuous_cached_steps"]),
            residual_diff_threshold=float(comb_d["residual_diff_threshold"]),
        )
    else:
        dc_combined = DBCacheConfig(
            fn_blocks=int(dc_b["fn_blocks"]),
            bn_blocks=int(dc_b["bn_blocks"]),
            max_warmup_steps=int(dc_b["max_warmup_steps"]),
            max_continuous_cached_steps=min(2, int(dc_b["max_continuous_cached_steps"])),
            residual_diff_threshold=round(0.6 * float(cal["cache_dit"]["safe_thresh"]), 4),
        )
    toca_b = cal["toca"]["base"]
    toca_safe = ToCaConfig(
        num_steps=lay["steps"],
        num_layers=n_layers,
        fresh_ratio=float(cal["toca"]["safe_fresh_ratio"]),
        fresh_threshold=int(cal["toca"].get("safe_fresh_threshold", toca_b["fresh_threshold"])),
        warmup_steps=cal["toca"].get("warmup_steps", toca_b.get("warmup_steps")),
    )
    rs = cal["regione"]["safe_cfg"]
    reg_safe = RegionEConfig(
        num_inference_steps=lay["steps"],
        warmup_step=int(rs["warmup_step"]),
        post_step=int(rs["post_step"]),
        refresh_steps=tuple(int(x) for x in rs["refresh_steps"]),
        partition_threshold=float(rs["partition_threshold"]),
        cache_threshold=float(rs["cache_threshold"]),
        erosion_dilation=bool(rs["erosion_dilation"]),
        enable_avd=bool(rs["enable_avd"]),
        max_consecutive_avd_skips=int(rs.get("max_consecutive_avd_skips", 2)),
    )
    return {
        "lay": lay,
        "cross_cfg": cross_cfg,
        "within_cfg": within_cfg,
        "tc_coeffs": tc_coeffs,
        "tc_safe": tc_safe,
        "tc_cons": tc_cons,
        "dc_safe": dc_safe,
        "dc_combined": dc_combined,
        "toca_safe": toca_safe,
        "reg_safe": reg_safe,
    }


def _record_eval_row(
    *,
    rows: list[dict[str, Any]],
    eval_id: str,
    case: dict[str, Any],
    imgs: list[Image.Image],
    prompt: str,
    ev_seed: int,
    arm_lbl: str,
    nat_im: Image.Image,
    nat_tot: float,
    nat_den: float,
    nat_ct: float | None,
    nat_ci: list[float] | None,
    cand_im: Image.Image,
    cand_st: dict[str, Any],
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    round_idx: int | None = None,
    reuse_refs: list[int] | None = None,
    fb_mode: str | None = None,
) -> dict[str, Any]:
    qm = compute_full_quality_metrics(
        nat_im,
        cand_im,
        prompt=prompt,
        ref_images=imgs,
        lpips_metric=lpips_m,
        clip_metric=clip_m,
        cached_native_clip_t=nat_ct,
        cached_native_ref_sims=nat_ci,
    )
    dec = cand_st.get("online_decision") or {}
    dcs = cand_st.get("cachedit_stats") or {}
    tot_s = float(cand_st["timings"]["total_request_s"])
    den_s = float(cand_st["timings"]["denoise_s"])
    eff_reuse = list(dec.get("reuse_refs", [])) if (reuse_refs is None and dec) else list(reuse_refs or [])
    eff_fb = fb_mode if fb_mode is not None else str(dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"))
    row: dict[str, Any] = {
        "eval_id": eval_id,
        "case_id": case["id"],
        "category": case.get("task_type", ""),
        "k_refs": len(imgs),
        "seed": int(ev_seed),
        "arm": arm_lbl,
        "reuse_refs": eff_reuse,
        "fallback_mode": eff_fb,
        "fallback_reason": str(dec.get("fallback_reason") or "none"),
        "cachedit_skip_rate": dcs.get("skip_rate"),
        "mse": float(qm["mse"]),
        "psnr": round(float(qm["psnr"]), 3),
        "ssim": round(float(qm["ssim"]), 4),
        "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
        "clip_t_native": qm.get("clip_t_native"),
        "clip_t_cand": qm.get("clip_t_cand"),
        "mean_ref_clip_i_native": qm.get("mean_ref_clip_i_native"),
        "mean_ref_clip_i_cand": qm.get("mean_ref_clip_i_cand"),
        "min_ref_clip_i_native": qm.get("min_ref_clip_i_native"),
        "min_ref_clip_i_cand": qm.get("min_ref_clip_i_cand"),
        "clip_sim_to_native": qm.get("clip_sim_to_native"),
        "delta_clip_t": qm["delta_clip_t"],
        "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
        "delta_min_ref_clip_i": qm["delta_min_ref_clip_i"],
        "mac_speedup": round(float(cand_st.get("theoretical_macs_speedup", 1.0)), 4),
        "denoise_s": round(den_s, 4),
        "denoise_speedup": round(nat_den / max(1e-6, den_s), 4),
        "total_request_s": round(tot_s, 4),
        "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
    }
    aa = cand_st.get("action_audit")
    if isinstance(aa, dict):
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
            if ak in aa:
                row[ak] = aa[ak]
    if round_idx is not None:
        row["round_idx"] = int(round_idx)
    rows.append(row)
    return row


# ---------------------------------------------------------------------------
# OmniGen2 Cal12 Calibration & Dense Matrix Evaluators
# ---------------------------------------------------------------------------


def _calibrate_omnigen2(
    rt: PerRefOmniGen2SCARuntime,
    cases: list[dict[str, Any]],
    *,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> dict[str, Any]:
    n_steps = 10 if mode == "smoke" else OMNIGEN2_NUM_STEPS
    warmup_omnigen2_runtime(rt, cases[0], num_inference_steps=n_steps)
    lay = _step_layout(n_steps, rt.n_layers)

    cross_samples: list[dict[str, Any]] = []
    within_samples: list[dict[str, Any]] = []
    rel_l1_traces: list[list[float]] = []

    for c_idx, c in enumerate(cases):
        eval_within = (mode == "smoke") or (c_idx % 2 == 0)
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        fe = OmniGen2ZeroDriftFrontendCache()
        nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)
        _, cross_bank, cap_st = rt.generate(
            imgs,
            str(c["p1_prompt"]),
            image_hashes=hashes,
            schedule=nat_sched,
            num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"],
            capture_dtype="int8",
            packed_int8=True,
            frontend_cache=fe,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            populate_frontend_cache=True,
            seed=0,
            capture_sketch_step=lay["probe_step"],
            capture_sketch_layers=lay["probe_layers"],
        )
        cross_sk = cap_st["sketch_bank"]
        assert cross_bank is not None and cross_sk is not None

        s1 = str(c["s1_prompt"])
        with install_omnigen2_teacache(
            rt.model,
            rt.pipe.transformer_mod,
            rel_l1_thresh=0.0,
            coefficients=LINEAR_TEACACHE_COEFFS,
            num_steps=n_steps,
            branches_per_step=3,
        ) as tc0:
            nat_img, _, nat_st = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps, seed=1, uninstrumented=True
            )
        assert nat_img is not None
        for tr in tc0.summary()["rel_l1_traces"].values():
            rel_l1_traces.append(tr)
        nat_tot = float(nat_st["timings"]["total_request_s"])

        probe_cfg = OnlineSelectorConfig(
            model="omnigen2",
            mode="cross",
            probe_step=lay["probe_step"],
            probe_layers=lay["probe_layers"],
            tau_reuse=-1.0,
            tau_fallback=-1.0,
            qwen_fallback_mode="fresh",
            reuse_start_cross=lay["reuse_start_cross"],
            within_anchor_step=lay["within_anchor_step"],
        )
        obs_c = make_gpu_observer(probe_cfg, [cross_sk], k_refs, dev)
        _, _, pr_c = rt.generate(
            imgs,
            s1,
            image_hashes=hashes,
            schedule=nat_sched,
            num_inference_steps=n_steps,
            frontend_cache=fe,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            seed=1,
            online_observer=obs_c,
            cross_bank=cross_bank,
            capture_sketch_step=(0 if eval_within else None),
            capture_sketch_layers=lay["probe_layers"],
        )
        scores_cross = {int(k): float(v) for k, v in pr_c["online_decision"]["per_ref_scores"].items()}
        r1_sk0 = pr_c["sketch_bank"]

        scores_within: dict[int, float] = {}
        if eval_within:
            assert r1_sk0 is not None
            obs_w = make_gpu_observer(probe_cfg, [r1_sk0], k_refs, dev)
            _, _, pr_w = rt.generate(
                imgs,
                s1,
                image_hashes=hashes,
                schedule=nat_sched,
                num_inference_steps=n_steps,
                frontend_cache=fe,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                seed=1,
                online_observer=obs_w,
            )
            scores_within = {int(k): float(v) for k, v in pr_w["online_decision"]["per_ref_scores"].items()}

        l25_img, _, l25_st = rt.generate(
            imgs,
            s1,
            image_hashes=hashes,
            schedule=build_omnigen2_schedule("Cross-SameStep-Late25", k_refs, steps=n_steps),
            num_inference_steps=n_steps,
            supply_mode="async_h2d_int8",
            cross_bank=cross_bank,
            packed_int8=True,
            frontend_cache=fe,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            seed=1,
        )
        assert l25_img is not None
        qm_l25 = compute_image_metrics(nat_img, l25_img, lpips_metric=lpips_m)
        cross_outcomes: dict[tuple[str, tuple[int, ...]], dict[str, float]] = {
            ("full_fresh", ()): {"lpips": 0.0, "mac_speedup": 1.0, "e2e_speedup": 1.0},
            ("late25", ()): {
                "lpips": float(qm_l25["lpips"] or 0.0),
                "mac_speedup": float(l25_st["theoretical_macs_speedup"]),
                "e2e_speedup": nat_tot / max(1e-6, float(l25_st["timings"]["total_request_s"])),
            },
        }
        within_outcomes: dict[tuple[str, tuple[int, ...]], dict[str, float]] = {
            ("full_fresh", ()): {"lpips": 0.0, "mac_speedup": 1.0, "e2e_speedup": 1.0}
        }
        candidate_subsets: list[tuple[int, ...]] = [tuple(range(k_refs))]
        for leave_k in range(k_refs):
            sub = tuple(j for j in range(k_refs) if j != leave_k)
            if sub not in candidate_subsets:
                candidate_subsets.append(sub)
        for sub in candidate_subsets:
            sc_c = _build_selective_omnigen2_schedule(
                f"CalCross-{sub}", k_refs, sub, steps=n_steps, start_step=lay["reuse_start_cross"], mode="cross"
            )
            im_c, _, st_c = rt.generate(
                imgs,
                s1,
                image_hashes=hashes,
                schedule=sc_c,
                num_inference_steps=n_steps,
                supply_mode="async_h2d_int8",
                cross_bank=cross_bank,
                packed_int8=True,
                frontend_cache=fe,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                seed=1,
            )
            assert im_c is not None
            qm_c = compute_image_metrics(nat_img, im_c, lpips_metric=lpips_m)
            cross_outcomes[("reuse", tuple(sorted(sub)))] = {
                "lpips": float(qm_c["lpips"] or 0.0),
                "mac_speedup": float(st_c["theoretical_macs_speedup"]),
                "e2e_speedup": nat_tot / max(1e-6, float(st_c["timings"]["total_request_s"])),
            }
            if eval_within:
                sc_w = _build_selective_omnigen2_schedule(
                    f"CalWithin-{sub}",
                    k_refs,
                    sub,
                    steps=n_steps,
                    start_step=lay["reuse_start_cross"],
                    mode="within",
                    anchor_step=lay["within_anchor_step"],
                )
                im_w, _, st_w = rt.generate(
                    imgs,
                    s1,
                    image_hashes=hashes,
                    schedule=sc_w,
                    num_inference_steps=n_steps,
                    supply_mode="native",
                    frontend_cache=fe,
                    use_c1_cache=True,
                    use_c2_vit_cache=True,
                    seed=1,
                )
                assert im_w is not None
                qm_w = compute_image_metrics(nat_img, im_w, lpips_metric=lpips_m)
                within_outcomes[("reuse", tuple(sorted(sub)))] = {
                    "lpips": float(qm_w["lpips"] or 0.0),
                    "mac_speedup": float(st_w["theoretical_macs_speedup"]),
                    "e2e_speedup": nat_tot / max(1e-6, float(st_w["timings"]["total_request_s"])),
                }

        cross_samples.append(
            {
                "case_id": c["id"],
                "scores": scores_cross,
                "outcomes": cross_outcomes,
                "imgs": imgs,
                "hashes": hashes,
                "p1_prompt": str(c["p1_prompt"]),
                "prompt": s1,
                "nat_img": nat_img,
                "nat_tot": nat_tot,
            }
        )
        if eval_within:
            within_samples.append({"case_id": c["id"], "scores": scores_within, "outcomes": within_outcomes})
        cross_bank.clear()
        cross_sk.clear()
        if r1_sk0 is not None:
            r1_sk0.clear()
        clean_cuda(dev)

    base_cross = OnlineSelectorConfig(
        model="omnigen2",
        mode="cross",
        probe_step=lay["probe_step"],
        probe_layers=lay["probe_layers"],
        pool_stride=4,
        tau_reuse=0.35,
        tau_fallback=0.65,
        min_reuse_count=1,
        always_keep_top1_fresh_if_hetero=1.20,
        qwen_fallback_mode="late25",
        reuse_start_cross=lay["reuse_start_cross"],
        within_anchor_step=lay["within_anchor_step"],
    )
    base_within = OnlineSelectorConfig(
        model="omnigen2",
        mode="within",
        probe_step=lay["probe_step"],
        probe_layers=lay["probe_layers"],
        pool_stride=4,
        tau_reuse=0.25,
        tau_fallback=0.65,
        min_reuse_count=1,
        always_keep_top1_fresh_if_hetero=1.20,
        qwen_fallback_mode="fresh",
        reuse_start_cross=lay["reuse_start_cross"],
        within_anchor_step=lay["within_anchor_step"],
    )
    best_cross_cfg, best_cross_cal = _select_best_selector_cfg(cross_samples, base_cross, tail_safe=True)
    best_within_cfg, best_within_cal = _select_best_selector_cfg(within_samples, base_within)

    cal_sub = cross_samples[: (2 if mode == "smoke" else 4)]

    # TeaCache Safe & Conservative & Fast on Cal12
    tc_cands = suggest_teacache_candidates(rel_l1_traces, is_flux2=False)
    tc_cons_cands = sorted({0.04, 0.06, 0.08, 0.10, tc_cands[0]})
    tc_evals: list[dict[str, float]] = []
    for th in sorted(set(tc_cands) | set(tc_cons_cands)):
        lps, skips, spds = [], [], []
        for smp in cal_sub:
            im_t, st_t = run_omnigen2_teacache(
                rt,
                images=smp["imgs"],
                image_hashes=smp["hashes"],
                prompt=smp["prompt"],
                seed=1,
                rel_l1_thresh=float(th),
                coefficients=LINEAR_TEACACHE_COEFFS,
                num_inference_steps=n_steps,
            )
            qm_t = compute_image_metrics(smp["nat_img"], im_t, lpips_metric=lpips_m)
            lps.append(float(qm_t["lpips"] or 0.0))
            skips.append(float((st_t.get("teacache_stats") or {}).get("skip_rate", 0.0)))
            spds.append(float(smp["nat_tot"]) / max(1e-6, float(st_t["timings"]["total_request_s"])))
        tc_evals.append(
            {
                "thresh": float(th),
                "mean_lpips": float(statistics.mean(lps)),
                "mean_skip": float(statistics.mean(skips)),
                "mean_e2e_speedup": float(statistics.mean(spds)),
            }
        )
    tc_nz = [r for r in tc_evals if r["mean_skip"] > 1e-4] or tc_evals
    tc_safe_pool = [r for r in tc_nz if r["mean_lpips"] <= 0.05]
    tc_cons = min(tc_safe_pool, key=lambda r: (r["mean_lpips"], -r["mean_e2e_speedup"])) if tc_safe_pool else min(tc_nz, key=lambda r: r["mean_lpips"])
    tc_safe = max(tc_safe_pool, key=lambda r: r["mean_e2e_speedup"]) if tc_safe_pool else min(tc_nz, key=lambda r: r["mean_lpips"])
    tc_fast = max(tc_nz, key=lambda r: (r["mean_e2e_speedup"], -r["mean_lpips"]))

    # CacheDiT (Vanilla DBCache)
    fn_b = max(1, min(4, max(1, rt.n_layers // 4)))
    bn_b = max(1, min(4, max(0, rt.n_layers - fn_b)))
    fn_traces: list[list[float]] = []
    probe_dc_cfg = DBCacheConfig(
        fn_blocks=fn_b,
        bn_blocks=bn_b,
        max_warmup_steps=lay["db_warmup"],
        max_continuous_cached_steps=3,
        residual_diff_threshold=0.0,
    )
    for smp in cal_sub:
        with install_omnigen2_cachedit(
            rt.model,
            rt.pipe.transformer_mod,
            cfg_spec=probe_dc_cfg,
            num_steps=n_steps,
            branches_per_step=3,
        ) as dc0:
            rt.generate(
                smp["imgs"],
                smp["prompt"],
                image_hashes=smp["hashes"],
                schedule=build_omnigen2_schedule("Native", len(smp["imgs"]), steps=n_steps),
                num_inference_steps=n_steps,
                seed=1,
                uninstrumented=True,
            )
        for tr in dc0.summary()["rel_l1_traces"].values():
            fn_traces.append(tr)
        clean_cuda(dev)

    dc_cands = sorted(set(suggest_cachedit_candidates(fn_traces, is_flux2=False)) | {0.06, 0.08, 0.10, 0.12})
    dc_rows: list[dict[str, float]] = []
    for th in dc_cands:
        lps, skips, spds = [], [], []
        dc_c = DBCacheConfig(
            fn_blocks=fn_b, bn_blocks=bn_b, max_warmup_steps=lay["db_warmup"], max_continuous_cached_steps=3, residual_diff_threshold=th
        )
        for smp in cal_sub:
            im_d, st_d = run_omnigen2_cachedit(
                rt,
                images=smp["imgs"],
                image_hashes=smp["hashes"],
                prompt=smp["prompt"],
                seed=1,
                cfg_spec=dc_c,
                num_inference_steps=n_steps,
            )
            qm_d = compute_image_metrics(smp["nat_img"], im_d, lpips_metric=lpips_m)
            lps.append(float(qm_d["lpips"] or 0.0))
            skips.append(float((st_d.get("cachedit_stats") or {}).get("skip_rate", 0.0)))
            spds.append(float(smp["nat_tot"]) / max(1e-6, float(st_d["timings"]["total_request_s"])))
        dc_rows.append(
            {
                "thresh": float(th),
                "mean_lpips": float(statistics.mean(lps)),
                "mean_skip": float(statistics.mean(skips)),
                "mean_e2e_speedup": float(statistics.mean(spds)),
            }
        )
    dc_nz = [r for r in dc_rows if r["mean_skip"] > 1e-4] or dc_rows
    dc_safe_pool = [r for r in dc_nz if r["mean_lpips"] <= 0.05]
    dc_safe_r = max(dc_safe_pool, key=lambda r: r["mean_e2e_speedup"]) if dc_safe_pool else min(dc_nz, key=lambda r: r["mean_lpips"])
    dc_fast_r = max(dc_nz, key=lambda r: (r["mean_e2e_speedup"], -r["mean_lpips"]))

    # Joint Combined-Online+CacheDiT calibration strictly on Cal12
    comb_base = {
        "fn_blocks": fn_b,
        "bn_blocks": bn_b,
        "max_warmup_steps": lay["db_warmup"],
        "max_continuous_cached_steps": 3,
    }
    comb_caps: list[dict[str, Any]] = []
    for smp in cal_sub:
        fe_c = OmniGen2ZeroDriftFrontendCache()
        nat_sc = build_omnigen2_schedule("Native", len(smp["imgs"]), steps=n_steps)
        _, b_i8, st_c = rt.generate(
            smp["imgs"],
            str(smp["p1_prompt"]),
            image_hashes=smp["hashes"],
            schedule=nat_sc,
            num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"],
            capture_dtype="int8",
            packed_int8=True,
            frontend_cache=fe_c,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            populate_frontend_cache=True,
            seed=0,
            capture_sketch_step=lay["probe_step"],
            capture_sketch_layers=lay["probe_layers"],
        )
        sk_i8 = st_c["sketch_bank"]
        assert b_i8 is not None and sk_i8 is not None
        comb_caps.append({"smp": smp, "fe": fe_c, "bank": b_i8, "sk": sk_i8})
        clean_cuda(dev)

    comb_grid = (
        [(0.50, 1), (0.65, 2)]
        if mode == "smoke"
        else [(0.35, 1), (0.50, 1), (0.65, 1), (0.50, 2), (0.65, 2), (0.80, 2)]
    )
    comb_rows: list[dict[str, Any]] = []
    try:
        for mult, max_cont in comb_grid:
            th = round(float(dc_safe_r["thresh"]) * float(mult), 4)
            cand_dc = DBCacheConfig(
                fn_blocks=fn_b,
                bn_blocks=bn_b,
                max_warmup_steps=lay["db_warmup"],
                max_continuous_cached_steps=int(max_cont),
                residual_diff_threshold=th,
            )
            lps, skips, spds = [], [], []
            for item in comb_caps:
                smp = item["smp"]
                im_cb, st_cb = run_omnigen2_online_plus_cachedit(
                    rt,
                    images=smp["imgs"],
                    image_hashes=smp["hashes"],
                    prompt=smp["prompt"],
                    seed=1,
                    cross_bank=item["bank"],
                    sketch_banks=[item["sk"]],
                    cross_cfg=best_cross_cfg,
                    dbcache_cfg=cand_dc,
                    frontend_cache=item["fe"],
                    use_c1_cache=True,
                    use_c2_vit_cache=True,
                    packed_int8=True,
                    num_inference_steps=n_steps,
                )
                qm_cb = compute_image_metrics(smp["nat_img"], im_cb, lpips_metric=lpips_m)
                lps.append(float(qm_cb["lpips"] or 0.0))
                skips.append(float((st_cb.get("cachedit_stats") or {}).get("skip_rate", 0.0)))
                spds.append(float(smp["nat_tot"]) / max(1e-6, float(st_cb["timings"]["total_request_s"])))
                clean_cuda(dev)
            comb_rows.append(
                {
                    "mult": float(mult),
                    "thresh": float(th),
                    "max_continuous_cached_steps": int(max_cont),
                    "mean_lpips": round(float(statistics.mean(lps)), 4),
                    "mean_skip_rate": round(float(statistics.mean(skips)), 4),
                    "mean_e2e_speedup": round(float(statistics.mean(spds)), 4),
                }
            )
    finally:
        for item in comb_caps:
            item["bank"].clear()
            item["sk"].clear()
        clean_cuda(dev)
    comb_nz = [r for r in comb_rows if float(r["mean_skip_rate"]) > 1e-4] or comb_rows
    comb_strict = [r for r in comb_nz if float(r["mean_lpips"]) <= 0.042]
    comb_pool = comb_strict or [r for r in comb_nz if float(r["mean_lpips"]) <= 0.050]
    comb_chosen = (
        max(comb_pool, key=lambda r: (float(r["mean_e2e_speedup"]), -float(r["mean_lpips"])))
        if comb_pool
        else min(comb_nz, key=lambda r: (float(r["mean_lpips"]), -float(r["mean_e2e_speedup"])))
    )
    comb_cal_obj = {
        "base": {**comb_base, "max_continuous_cached_steps": int(comb_chosen["max_continuous_cached_steps"])},
        "residual_diff_threshold": float(comb_chosen["thresh"]),
        "chosen": comb_chosen,
        "candidates": comb_rows,
    }

    # ToCa
    w_steps = 2 if mode == "smoke" else 4
    toca_grid = [(2, 0.35), (4, 0.35)] if mode == "smoke" else [(2, 0.50), (2, 0.35), (3, 0.50), (3, 0.35), (4, 0.35)]
    toca_rows: list[dict[str, float | int]] = []
    for ft, ratio in toca_grid:
        lps, spds = [], []
        tc_spec = ToCaConfig(num_steps=n_steps, num_layers=rt.n_layers, fresh_ratio=float(ratio), fresh_threshold=int(ft), warmup_steps=w_steps)
        for smp in cal_sub:
            im_tc, st_tc = run_omnigen2_toca(
                rt, images=smp["imgs"], image_hashes=smp["hashes"], prompt=smp["prompt"], seed=1, cfg_spec=tc_spec, num_inference_steps=n_steps
            )
            qm_tc = compute_image_metrics(smp["nat_img"], im_tc, lpips_metric=lpips_m)
            lps.append(float(qm_tc["lpips"] or 0.0))
            spds.append(float(smp["nat_tot"]) / max(1e-6, float(st_tc["timings"]["total_request_s"])))
        toca_rows.append({"fresh_threshold": int(ft), "ratio": float(ratio), "mean_lpips": float(statistics.mean(lps)), "mean_e2e_speedup": float(statistics.mean(spds))})
    toca_safe_r = max([r for r in toca_rows if float(r["mean_lpips"]) <= 0.05] or [min(toca_rows, key=lambda r: float(r["mean_lpips"]))], key=lambda r: float(r["mean_e2e_speedup"]))
    toca_fast_r = max(toca_rows, key=lambda r: float(r["mean_e2e_speedup"]))

    # RegionE
    reg_candidates: list[RegionEConfig] = [
        RegionEConfig(
            num_inference_steps=n_steps,
            warmup_step=min(10, max(2, n_steps - 4)),
            post_step=lay["reg_post"],
            refresh_steps=lay["reg_refresh"],
            partition_threshold=0.90,
            cache_threshold=0.02,
            erosion_dilation=True,
            enable_avd=False,
            max_consecutive_avd_skips=2,
        )
    ]
    for pth in (0.75, 0.85, 0.92):
        reg_candidates.append(
            RegionEConfig(
                num_inference_steps=n_steps,
                warmup_step=lay["reg_warmup"],
                post_step=lay["reg_post"],
                refresh_steps=lay["reg_refresh"],
                partition_threshold=float(pth),
                cache_threshold=0.03,
                erosion_dilation=True,
                enable_avd=True,
                max_consecutive_avd_skips=2,
            )
        )
    reg_rows: list[dict[str, Any]] = []
    for rcfg in reg_candidates:
        lps, spds = [], []
        for smp in cal_sub:
            im_rg, st_rg = run_omnigen2_naive_regione(
                rt, images=smp["imgs"], image_hashes=smp["hashes"], prompt=smp["prompt"], seed=1, cfg_spec=rcfg
            )
            qm_rg = compute_image_metrics(smp["nat_img"], im_rg, lpips_metric=lpips_m)
            lps.append(float(qm_rg["lpips"] or 0.0))
            spds.append(float(smp["nat_tot"]) / max(1e-6, float(st_rg["timings"]["total_request_s"])))
        reg_rows.append({"cfg": rcfg.to_dict(), "mean_lpips": float(statistics.mean(lps)), "mean_e2e_speedup": float(statistics.mean(spds))})
    reg_safe_r = min([r for r in reg_rows if r["mean_lpips"] <= 0.05] or reg_rows, key=lambda r: (r["mean_lpips"], -r["mean_e2e_speedup"]))

    return {
        "steps": n_steps,
        "online_cross": best_cross_cfg.to_dict(),
        "online_cross_cal_summary": best_cross_cal,
        "strong_within": best_within_cfg.to_dict(),
        "strong_within_cal_summary": best_within_cal,
        "teacache": {
            "coefficients": list(LINEAR_TEACACHE_COEFFS),
            "safe_thresh": float(tc_safe["thresh"]),
            "conservative_thresh": float(tc_cons["thresh"]),
            "fast_thresh": float(tc_fast["thresh"]),
            "candidates": tc_evals,
        },
        "cache_dit": {
            "base": {
                "fn_blocks": fn_b,
                "bn_blocks": bn_b,
                "max_warmup_steps": lay["db_warmup"],
                "max_continuous_cached_steps": 3,
            },
            "safe_thresh": float(dc_safe_r["thresh"]),
            "fast_thresh": float(dc_fast_r["thresh"]),
            "candidates": dc_rows,
            "combined_cache_dit": comb_cal_obj,
        },
        "toca": {
            "base": {"num_layers": rt.n_layers, "fresh_threshold": int(toca_safe_r["fresh_threshold"]), "warmup_steps": int(w_steps)},
            "safe_fresh_ratio": float(toca_safe_r["ratio"]),
            "safe_fresh_threshold": int(toca_safe_r["fresh_threshold"]),
            "fast_fresh_ratio": float(toca_fast_r["ratio"]),
            "fast_fresh_threshold": int(toca_fast_r["fresh_threshold"]),
            "warmup_steps": int(w_steps),
            "candidates": toca_rows,
        },
        "regione": {
            "safe_cfg": reg_safe_r["cfg"],
            "candidates": reg_rows,
        },
    }


def _omnigen2_eval_split(
    rt: PerRefOmniGen2SCARuntime,
    cases: list[dict[str, Any]],
    cal: dict[str, Any],
    *,
    split_label: str,
    n_prompts: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pars = _default_cfg_from_cal(cal, rt.n_layers)
    lay = pars["lay"]
    n_steps = lay["steps"]
    cross_cfg: OnlineSelectorConfig = pars["cross_cfg"]
    within_cfg: OnlineSelectorConfig = pars["within_cfg"]

    rows: list[dict[str, Any]] = []
    for c in cases:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)
        p1_pr = str(c["p1_prompt"])

        _, bank_bf, cap_bf = rt.generate(
            imgs,
            p1_pr,
            image_hashes=hashes,
            schedule=nat_sched,
            num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"],
            capture_dtype="bf16",
            packed_int8=False,
            use_c1_cache=False,
            use_c2_vit_cache=False,
            seed=0,
            capture_sketch_step=lay["probe_step"],
            capture_sketch_layers=lay["probe_layers"],
        )
        fe = OmniGen2ZeroDriftFrontendCache()
        _, bank_i8, cap_i8 = rt.generate(
            imgs,
            p1_pr,
            image_hashes=hashes,
            schedule=nat_sched,
            num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"],
            capture_dtype="int8",
            packed_int8=True,
            frontend_cache=fe,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            populate_frontend_cache=True,
            seed=0,
            capture_sketch_step=lay["probe_step"],
            capture_sketch_layers=lay["probe_layers"],
        )
        sk_bf, sk_i8 = cap_bf["sketch_bank"], cap_i8["sketch_bank"]
        assert bank_bf is not None and sk_bf is not None and bank_i8 is not None and sk_i8 is not None

        if split_label == "Final36":
            prompts = synthesize_r3_prompts(c)[:n_prompts]
            eids = [f"{c['id']}_r{i + 1}" for i in range(len(prompts))]
            r_indices = [i + 1 for i in range(len(prompts))]
        else:
            pkeys = ["s1_prompt"] if n_prompts == 1 else ["s1_prompt", "s2_prompt"]
            prompts = [str(c[k]) for k in pkeys]
            eids = [f"{c['id']}_p{i + 1}" for i in range(len(prompts))]
            r_indices = [None for _ in prompts]
        seeds = [1 + i for i in range(len(prompts))]

        for eval_id, pr, ev_seed, r_num in zip(eids, prompts, seeds, r_indices):
            nat_im, _, nat_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps, seed=ev_seed, uninstrumented=True
            )
            assert nat_im is not None
            nat_tot = float(nat_st["timings"]["total_request_s"])
            nat_den = float(nat_st["timings"]["denoise_s"])
            nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
            nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

            def _rec(arm_lbl: str, cand_im: Image.Image | None, cand_st: dict[str, Any], reuse_refs: list[int] | None = None, fb_mode: str | None = None) -> None:
                assert cand_im is not None
                _record_eval_row(
                    rows=rows,
                    eval_id=eval_id,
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
                    cand_im=cand_im,
                    cand_st=cand_st,
                    lpips_m=lpips_m,
                    clip_m=clip_m,
                    round_idx=r_num,
                    reuse_refs=reuse_refs,
                    fb_mode=fb_mode,
                )

            _rec("Native", nat_im, nat_st, reuse_refs=[], fb_mode="full_fresh")

            w_sk0 = GpuSketchBank(
                probe_step=0, probe_layers=within_cfg.probe_layers, pool_stride=within_cfg.pool_stride, n_refs=k_refs
            )
            obs_w = make_gpu_observer(within_cfg, [w_sk0], k_refs, dev)
            w_im, _, w_st = rt.generate(
                imgs,
                pr,
                image_hashes=hashes,
                schedule=nat_sched,
                num_inference_steps=n_steps,
                supply_mode="native",
                capture_sketch_step=0,
                capture_sketch_layers=within_cfg.probe_layers,
                online_observer=obs_w,
                seed=ev_seed,
            )
            dec_w = w_st.get("online_decision") or {}
            _rec("Strong-Within-PerRef", w_im, w_st, reuse_refs=list(dec_w.get("reuse_refs", [])), fb_mode=str(dec_w.get("fallback_mode", "none")))
            w_sk0.clear()

            wb_im, _, wb_st = rt.generate(
                imgs,
                pr,
                image_hashes=hashes,
                schedule=build_omnigen2_schedule("Cross-SameStep-Late50", k_refs, steps=n_steps),
                num_inference_steps=n_steps,
                supply_mode="async_h2d_int8",
                cross_bank=bank_i8,
                packed_int8=True,
                frontend_cache=fe,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                seed=ev_seed,
            )
            _rec("Cross-WholeBundle", wb_im, wb_st, reuse_refs=list(range(k_refs)))

            al_im, _, al_st = rt.generate(
                imgs,
                pr,
                image_hashes=hashes,
                schedule=nat_sched,
                num_inference_steps=n_steps,
                supply_mode="resident",
                cross_bank=bank_bf,
                use_c1_cache=False,
                use_c2_vit_cache=False,
                online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev),
                seed=ev_seed,
            )
            _rec("Online-PerRef-AlgoOnly", al_im, al_st)

            fs_im, _, fs_st = rt.generate(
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
                online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev),
                seed=ev_seed,
            )
            _rec("Online-PerRef-FullSystem", fs_im, fs_st)

            cb_im, cb_st = run_omnigen2_online_plus_cachedit(
                rt,
                images=imgs,
                image_hashes=hashes,
                prompt=pr,
                seed=ev_seed,
                cross_bank=bank_i8,
                sketch_banks=[sk_i8],
                cross_cfg=cross_cfg,
                dbcache_cfg=pars["dc_combined"],
                frontend_cache=fe,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                packed_int8=True,
                num_inference_steps=n_steps,
            )
            _rec("Combined-Online+CacheDiT", cb_im, cb_st)

            _rec(
                "TeaCache-Safe",
                *run_omnigen2_teacache(
                    rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed,
                    rel_l1_thresh=pars["tc_safe"], coefficients=pars["tc_coeffs"], num_inference_steps=n_steps,
                ),
                reuse_refs=[],
                fb_mode="none",
            )
            _rec(
                "TeaCache-Conservative",
                *run_omnigen2_teacache(
                    rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed,
                    rel_l1_thresh=pars["tc_cons"], coefficients=pars["tc_coeffs"], num_inference_steps=n_steps,
                ),
                reuse_refs=[],
                fb_mode="none",
            )
            _rec(
                "CacheDiT-Safe",
                *run_omnigen2_cachedit(
                    rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=pars["dc_safe"], num_inference_steps=n_steps
                ),
                reuse_refs=[],
                fb_mode="none",
            )
            _rec(
                "ToCa-Safe",
                    *run_omnigen2_toca(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=pars["toca_safe"], num_inference_steps=n_steps),
                reuse_refs=[],
                fb_mode="none",
            )
            _rec(
                "RegionE-Safe",
                *run_omnigen2_naive_regione(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=pars["reg_safe"]),
                reuse_refs=[],
                fb_mode="none",
            )
            clean_cuda(dev)

        bank_bf.clear()
        sk_bf.clear()
        bank_i8.clear()
        sk_i8.clear()
        clean_cuda(dev)

    return rows, aggregate_dense_eval_rows(rows, model_label="omnigen2", split_label=split_label)


def _build_r5_row(
    *,
    model: str,
    case_id: str,
    k_refs: int,
    n_rounds: int,
    arm: str,
    cum_nat: float,
    arm_times: list[float],
    nat_times: list[float],
    psnrs: list[float],
    mses: list[float],
    exacts: list[bool],
    lps: list[float],
    dcts: list[float],
    dcis: list[float],
    mac_spds: list[float],
    fb_cnt: int,
    eval_rounds: int,
) -> dict[str, Any]:
    cum_a = float(sum(arm_times))
    p_info = summarize_psnr_mse(psnrs, mse_values=mses, exact_flags=exacts)
    mac_spd = round(len(mac_spds) / max(1e-6, sum(1.0 / max(1e-6, s) for s in mac_spds)), 4) if mac_spds else 1.0
    return {
        "model": model,
        "case_id": case_id,
        "k_refs": k_refs,
        "rounds": n_rounds,
        "arm": arm,
        "cum_total_s": round(cum_a, 3),
        "amortized_speedup": round(cum_nat / max(1e-6, cum_a), 4),
        "mac_speedup": mac_spd,
        "break_even_round": _compute_break_even(arm_times, nat_times),
        "mse_psnr": p_info["mse_psnr"],
        "finite_psnr": p_info["finite_psnr"],
        "exact_match_rate": p_info["exact_match_rate"],
        "psnrs": psnrs,
        "mses": mses,
        "exact_flags": exacts,
        "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
        "worst_lpips": round(float(max(lps)), 4) if lps else None,
        "mean_delta_clip_t": round(float(statistics.mean(dcts)), 4) if dcts else None,
        "mean_delta_clip_i": round(float(statistics.mean(dcis)), 4) if dcis else None,
        "fallback_rate": round(fb_cnt / max(1, eval_rounds), 3),
    }


def _omnigen2_r5_sessions(
    rt: PerRefOmniGen2SCARuntime,
    cases: list[dict[str, Any]],
    cal: dict[str, Any],
    *,
    n_rounds: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    pars = _default_cfg_from_cal(cal, rt.n_layers)
    lay = pars["lay"]
    n_steps = lay["steps"]
    cross_cfg: OnlineSelectorConfig = pars["cross_cfg"]
    within_cfg: OnlineSelectorConfig = pars["within_cfg"]

    rows: list[dict[str, Any]] = []
    arms = (
        "Native",
        "Strong-Within-PerRef",
        "Cross-WholeBundle",
        "Online-PerRef-AlgoOnly",
        "Online-PerRef-FullSystem",
        "Combined-Online+CacheDiT",
        "TeaCache-Safe",
        "TeaCache-Conservative",
        "CacheDiT-Safe",
        "ToCa-Safe",
        "RegionE-Safe",
    )
    for c in cases:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        prompts = synthesize_r5_prompts(c)[:n_rounds]
        nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)
        wb_sched = build_omnigen2_schedule("Cross-SameStep-Late50", k_refs, steps=n_steps)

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

        _, bank_bf, st_bf = rt.generate(
            imgs,
            prompts[0],
            image_hashes=hashes,
            schedule=nat_sched,
            num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"],
            capture_dtype="bf16",
            packed_int8=False,
            use_c1_cache=False,
            use_c2_vit_cache=False,
            seed=0,
            capture_sketch_step=lay["probe_step"],
            capture_sketch_layers=lay["probe_layers"],
        )
        fe = OmniGen2ZeroDriftFrontendCache()
        _, bank_i8, st_i8 = rt.generate(
            imgs,
            prompts[0],
            image_hashes=hashes,
            schedule=nat_sched,
            num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"],
            capture_dtype="int8",
            packed_int8=True,
            frontend_cache=fe,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            populate_frontend_cache=True,
            seed=0,
            capture_sketch_step=lay["probe_step"],
            capture_sketch_layers=lay["probe_layers"],
        )
        sk_bf, sk_i8 = st_bf["sketch_bank"], st_i8["sketch_bank"]
        assert bank_bf is not None and sk_bf is not None and bank_i8 is not None and sk_i8 is not None
        r0_bf_t, r0_i8_t = float(st_bf["timings"]["total_request_s"]), float(st_i8["timings"]["total_request_s"])
        cum_nat = float(sum(nat_times))

        for arm in arms:
            if arm == "Native":
                rows.append(
                    _build_r5_row(
                        model="omnigen2", case_id=c["id"], k_refs=k_refs, n_rounds=n_rounds, arm=arm,
                        cum_nat=cum_nat, arm_times=nat_times, nat_times=nat_times,
                        psnrs=[999.0] * n_rounds, mses=[0.0] * n_rounds, exacts=[True] * n_rounds,
                        lps=[0.0] * n_rounds, dcts=[0.0] * n_rounds, dcis=[0.0] * n_rounds,
                        mac_spds=[1.0] * n_rounds, fb_cnt=0, eval_rounds=n_rounds,
                    )
                )
                continue

            arm_times: list[float] = []
            mac_spds: list[float] = []
            psnrs: list[float] = []
            mses: list[float] = []
            exacts: list[bool] = []
            lps: list[float] = []
            dcts: list[float] = []
            dcis: list[float] = []
            fb_cnt = 0
            start_r = 0
            if arm in ("Online-PerRef-AlgoOnly", "Cross-WholeBundle"):
                arm_times.append(r0_bf_t)
                mac_spds.append(1.0)
                start_r = 1
            elif arm in ("Online-PerRef-FullSystem", "Combined-Online+CacheDiT"):
                arm_times.append(r0_i8_t)
                mac_spds.append(1.0)
                start_r = 1

            for r_i in range(start_r, n_rounds):
                pr = prompts[r_i]
                if arm == "Strong-Within-PerRef":
                    w_sk0 = GpuSketchBank(
                        probe_step=0, probe_layers=within_cfg.probe_layers, pool_stride=within_cfg.pool_stride, n_refs=k_refs
                    )
                    im_r, _, st_r = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                        supply_mode="native", capture_sketch_step=0, capture_sketch_layers=within_cfg.probe_layers,
                        use_c1_cache=False, use_c2_vit_cache=False,
                        online_observer=make_gpu_observer(within_cfg, [w_sk0], k_refs, dev), seed=r_i,
                    )
                    w_sk0.clear()
                elif arm == "Cross-WholeBundle":
                    im_r, _, st_r = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=wb_sched, num_inference_steps=n_steps,
                        supply_mode="resident", cross_bank=bank_bf, use_c1_cache=False, use_c2_vit_cache=False, seed=r_i,
                    )
                elif arm == "Online-PerRef-AlgoOnly":
                    im_r, _, st_r = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                        supply_mode="resident", cross_bank=bank_bf, use_c1_cache=False, use_c2_vit_cache=False,
                        online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev), seed=r_i,
                    )
                elif arm == "Online-PerRef-FullSystem":
                    im_r, _, st_r = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                        supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                        online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev), seed=r_i,
                    )
                elif arm == "Combined-Online+CacheDiT":
                    im_r, st_r = run_omnigen2_online_plus_cachedit(
                        rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i,
                        cross_bank=bank_i8, sketch_banks=[sk_i8], cross_cfg=cross_cfg, dbcache_cfg=pars["dc_combined"],
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True, num_inference_steps=n_steps,
                    )
                elif arm == "TeaCache-Safe":
                    im_r, st_r = run_omnigen2_teacache(
                        rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i,
                        rel_l1_thresh=pars["tc_safe"], coefficients=pars["tc_coeffs"], num_inference_steps=n_steps,
                    )
                elif arm == "TeaCache-Conservative":
                    im_r, st_r = run_omnigen2_teacache(
                        rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i,
                        rel_l1_thresh=pars["tc_cons"], coefficients=pars["tc_coeffs"], num_inference_steps=n_steps,
                    )
                elif arm == "CacheDiT-Safe":
                    im_r, st_r = run_omnigen2_cachedit(
                        rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i, cfg_spec=pars["dc_safe"], num_inference_steps=n_steps
                    )
                elif arm == "ToCa-Safe":
                    im_r, st_r = run_omnigen2_toca(
                        rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i, cfg_spec=pars["toca_safe"], num_inference_steps=n_steps
                    )
                else:
                    im_r, st_r = run_omnigen2_naive_regione(
                        rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i, cfg_spec=pars["reg_safe"]
                    )

                assert im_r is not None
                arm_times.append(float(st_r["timings"]["total_request_s"]))
                mac_spds.append(float(st_r.get("theoretical_macs_speedup", 1.0)))
                dec = st_r.get("online_decision") or {}
                if dec.get("fallback_mode") in ("late25", "full_fresh"):
                    fb_cnt += 1
                qm = compute_full_quality_metrics(
                    nat_imgs[r_i], im_r, prompt=pr, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m,
                    cached_native_clip_t=nat_ct[r_i], cached_native_ref_sims=nat_ci[r_i],
                )
                psnrs.append(round(float(qm["psnr"]), 3))
                mses.append(float(qm["mse"]))
                exacts.append(bool(qm["exact_rgb_match"]))
                if qm["lpips"] is not None:
                    lps.append(float(qm["lpips"]))
                if qm["delta_clip_t"] is not None:
                    dcts.append(float(qm["delta_clip_t"]))
                if qm["delta_mean_ref_clip_i"] is not None:
                    dcis.append(float(qm["delta_mean_ref_clip_i"]))
                clean_cuda(dev)

            rows.append(
                _build_r5_row(
                    model="omnigen2", case_id=c["id"], k_refs=k_refs, n_rounds=n_rounds, arm=arm,
                    cum_nat=cum_nat, arm_times=arm_times, nat_times=nat_times,
                    psnrs=psnrs, mses=mses, exacts=exacts, lps=lps, dcts=dcts, dcis=dcis,
                    mac_spds=mac_spds, fb_cnt=fb_cnt, eval_rounds=(n_rounds - start_r),
                )
            )
        bank_bf.clear()
        sk_bf.clear()
        bank_i8.clear()
        sk_i8.clear()
        clean_cuda(dev)
    return rows


# ---------------------------------------------------------------------------
# Shard Runners
# ---------------------------------------------------------------------------


def _run_h6_qwen_cal_ortho(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H6Q_cal_ortho"))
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
    if bool(cfg.get("skip_qwen", False)):
        return skipped_by_flag_result(shard_id, "qwen skipped by flag", out_dir, env_info)
    model_path = find_qwen_model(cfg.get("qwen_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "Missing qwen model", out_dir, env_info)

    cal_obj, cal_src = _load_frozen_cal("qwen", cfg, out_dir)
    cal_cases = load_multiref_bundle("multiref_cal12")["cases"]
    tc_cal_cases = cal_cases[:2] if mode == "smoke" else cal_cases[:4]
    lpips_m = OfflineLpipsMetric(enabled=True)

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
        rt = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
        cal_obj = _ensure_full_baseline_cal(cal_obj, "qwen", rt.n_layers)
        cross_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
        dc_b = cal_obj["cache_dit"]["base"]
        warmup_qwen_runtime(rt, cal_cases[0])

        tc_cons = _calibrate_qwen_conservative_teacache(rt, tc_cal_cases, lpips_m=lpips_m, dev=dev)
        comb_cal = calibrate_qwen_combined_cachedit(
            rt,
            tc_cal_cases,
            cross_cfg=cross_cfg,
            dc_base=dc_b,
            safe_thresh=float(cal_obj["cache_dit"]["safe_thresh"]),
            mode=mode,
            lpips_m=lpips_m,
            dev=dev,
        )
        del pipe_q, rt
        clean_cuda(dev)

    ortho_obj = {
        "teacache_conservative": tc_cons,
        "combined_cache_dit": comb_cal,
        "base_cal_source": cal_src,
    }
    cal_file = out_dir.parent / "frozen_calibration_qwen_ortho.json"
    cal_file.write_text(json.dumps(ortho_obj, indent=2) + "\n", encoding="utf-8")
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": "qwen-2509",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "cal_source": cal_src,
        "calibration": ortho_obj,
        "calibration_file": str(cal_file),
        "load_info": load_info,
        "env": env_info,
    }
    md = (
        f"# {shard_id}: Qwen-2509 Ortho Cal12 Calibration\n\n"
        f"- **TeaCache-Conservative**: `{tc_cons['conservative_thresh']}` | "
        f"**Combined CacheDiT**: `thresh={comb_cal['residual_diff_threshold']}, max_cont={comb_cal['base']['max_continuous_cached_steps']}` | "
        f"**Wall(s)**: `{wall_s:.2f}`\n"
    )
    write_shard_outputs(out_dir, payload, md)
    return payload


def _run_h6_qwen_f36_ortho(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H6Q_f36_ortho"))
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
    if bool(cfg.get("skip_qwen", False)):
        return skipped_by_flag_result(shard_id, "qwen skipped by flag", out_dir, env_info)
    model_path = find_qwen_model(cfg.get("qwen_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "Missing qwen model", out_dir, env_info)

    cal_obj, cal_src = _load_frozen_cal("qwen", cfg, out_dir)
    tc_cons_thr, dc_combined, _ = load_qwen_ortho_cal(cfg, out_dir, cal_obj)
    cross_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
    tc_coeffs = tuple(float(x) for x in cal_obj["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))

    f36_all = load_multiref_bundle("multiref_final36")["cases"]
    sl = cfg.get("case_slice") or [0, len(f36_all)]
    s0, s1 = int(sl[0]), int(sl[1])
    f36_cases = f36_all[s0 : min(s1, s0 + 2)] if mode == "smoke" else f36_all[s0:s1]
    n_f36_prompts = 1 if mode == "smoke" else 2
    run_r5 = s0 == 0
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    rows: list[dict[str, Any]] = []
    r5_rows: list[dict[str, Any]] = []
    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
        rt = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
        cal_obj = _ensure_full_baseline_cal(cal_obj, "qwen", rt.n_layers)
        within_cfg = (
            OnlineSelectorConfig.from_dict(cal_obj["strong_within"])
            if "strong_within" in cal_obj
            else default_selector_config("qwen", mode="within")
        )
        tc_safe = float(cal_obj["teacache"]["safe_thresh"])
        dc_b = cal_obj["cache_dit"]["base"]
        dc_safe = DBCacheConfig(
            fn_blocks=int(dc_b["fn_blocks"]),
            bn_blocks=int(dc_b["bn_blocks"]),
            max_warmup_steps=int(dc_b["max_warmup_steps"]),
            max_continuous_cached_steps=int(dc_b["max_continuous_cached_steps"]),
            residual_diff_threshold=float(cal_obj["cache_dit"]["safe_thresh"]),
        )
        toca_b = cal_obj["toca"]["base"]
        toca_safe = ToCaConfig(
            num_steps=28,
            num_layers=rt.n_layers,
            fresh_ratio=float(cal_obj["toca"]["safe_fresh_ratio"]),
            fresh_threshold=int(cal_obj["toca"].get("safe_fresh_threshold", toca_b["fresh_threshold"])),
            warmup_steps=cal_obj["toca"].get("warmup_steps", toca_b.get("warmup_steps")),
        )
        rs_d = cal_obj["regione"]["safe_cfg"]
        reg_safe = RegionEConfig(
            num_inference_steps=28,
            warmup_step=int(rs_d["warmup_step"]),
            post_step=int(rs_d["post_step"]),
            refresh_steps=tuple(int(x) for x in rs_d["refresh_steps"]),
            partition_threshold=float(rs_d["partition_threshold"]),
            cache_threshold=float(rs_d["cache_threshold"]),
            erosion_dilation=bool(rs_d["erosion_dilation"]),
            enable_avd=bool(rs_d["enable_avd"]),
            max_consecutive_avd_skips=int(rs_d.get("max_consecutive_avd_skips", 2)),
        )
        warmup_qwen_runtime(rt, f36_cases[0])

        for c in f36_cases:
            imgs, hashes, _, _ = resize_case_images(c, resolution=512)
            k_refs = len(imgs)
            nat_sched = build_qwen_schedule("Native", k_refs)
            fe = QwenZeroDriftFrontendCache()
            _, bank0, st_cap = rt.generate(
                imgs,
                str(c["p1_prompt"]),
                image_hashes=hashes,
                schedule=nat_sched,
                capture_cross_calls=QWEN_LATE50_CALLS,
                capture_dtype="int8",
                packed_int8=True,
                frontend_cache=fe,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                populate_frontend_cache=True,
                seed=0,
                capture_sketch_step=QWEN_PROBE_STEP,
                capture_sketch_layers=QWEN_PROBE_LAYERS,
            )
            sk0 = st_cap["sketch_bank"]
            assert bank0 is not None and sk0 is not None

            for p_idx, pr in enumerate(synthesize_r3_prompts(c)[:n_f36_prompts]):
                ev_seed = 1 + p_idx
                eval_id = f"{c['id']}_r{p_idx + 1}"
                nat_im, _, nat_st = rt.generate(
                    imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=ev_seed, uninstrumented=True
                )
                assert nat_im is not None
                nat_tot = float(nat_st["timings"]["total_request_s"])
                nat_den = float(nat_st["timings"]["denoise_s"])
                nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
                nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

                tcc_im, tcc_st = run_qwen_teacache(
                    rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, rel_l1_thresh=tc_cons_thr, coefficients=tc_coeffs
                )
                on_im, _, on_st = rt.generate(
                    imgs,
                    pr,
                    image_hashes=hashes,
                    schedule=nat_sched,
                    supply_mode="async_h2d_int8",
                    cross_bank=bank0,
                    packed_int8=True,
                    frontend_cache=fe,
                    use_c1_cache=True,
                    use_c2_vit_cache=True,
                    online_observer=make_gpu_observer(cross_cfg, [sk0], k_refs, dev),
                    seed=ev_seed,
                )
                cb_im, cb_st = run_qwen_online_plus_cachedit(
                    rt,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=pr,
                    seed=ev_seed,
                    cross_bank=bank0,
                    sketch_banks=[sk0],
                    cross_cfg=cross_cfg,
                    dbcache_cfg=dc_combined,
                    frontend_cache=fe,
                    use_c1_cache=True,
                    use_c2_vit_cache=True,
                    packed_int8=True,
                )
                for lbl, im_x, st_x in (
                    ("Native", nat_im, nat_st),
                    ("TeaCache-Conservative", tcc_im, tcc_st),
                    ("Online-PerRef-FullSystem", on_im, on_st),
                    ("Combined-Online+CacheDiT", cb_im, cb_st),
                ):
                    assert im_x is not None
                    _record_eval_row(
                        rows=rows,
                        eval_id=eval_id,
                        case=c,
                        imgs=imgs,
                        prompt=pr,
                        ev_seed=ev_seed,
                        arm_lbl=lbl,
                        nat_im=nat_im,
                        nat_tot=nat_tot,
                        nat_den=nat_den,
                        nat_ct=nat_ct,
                        nat_ci=nat_ci,
                        cand_im=im_x,
                        cand_st=st_x,
                        lpips_m=lpips_m,
                        clip_m=clip_m,
                        round_idx=p_idx + 1,
                    )
                clean_cuda(dev)

            bank0.clear()
            sk0.clear()
            clean_cuda(dev)

        if run_r5:
            dev6_cases = load_multiref_bundle("multiref_dev6")["cases"]
            r5_targets = [c for c in dev6_cases if c["id"] == "dev_mo2"][:1] if mode == "smoke" else [
                c for c in dev6_cases if c["id"] in ("dev_mo2", "dev_mc1", "dev_sco1")
            ]
            assert r5_targets, "Expected non-empty dev6 R=5 targets for Qwen"
            n_rounds = 3 if mode == "smoke" else 5
            r5_arms = (
                "Native",
                "Strong-Within-PerRef",
                "Cross-WholeBundle",
                "Online-PerRef-AlgoOnly",
                "Online-PerRef-FullSystem",
                "Combined-Online+CacheDiT",
                "TeaCache-Safe",
                "TeaCache-Conservative",
                "CacheDiT-Safe",
                "ToCa-Safe",
                "RegionE-Safe",
            )
            for c in r5_targets:
                imgs, hashes, _, _ = resize_case_images(c, resolution=512)
                k_refs = len(imgs)
                prompts = synthesize_r5_prompts(c)[:n_rounds]
                nat_sched = build_qwen_schedule("Native", k_refs)
                wb_sched = build_qwen_schedule("Cross-SameStep-Late50", k_refs)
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

                _, bank_bf, st_bf0 = rt.generate(
                    imgs, prompts[0], image_hashes=hashes, schedule=nat_sched,
                    capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="bf16", packed_int8=False,
                    use_c1_cache=False, use_c2_vit_cache=False, seed=0,
                    capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
                )
                fe_r = QwenZeroDriftFrontendCache()
                _, bank_r, st_r0 = rt.generate(
                    imgs, prompts[0], image_hashes=hashes, schedule=nat_sched,
                    capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
                    frontend_cache=fe_r, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
                    seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
                )
                sk_bf, sk_r = st_bf0["sketch_bank"], st_r0["sketch_bank"]
                assert bank_bf is not None and sk_bf is not None and bank_r is not None and sk_r is not None
                r0_bf_t = float(st_bf0["timings"]["total_request_s"])
                r0_i8_t = float(st_r0["timings"]["total_request_s"])
                cum_nat = float(sum(nat_times))

                for arm in r5_arms:
                    if arm == "Native":
                        r5_rows.append(
                            _build_r5_row(
                                model="qwen-2509", case_id=c["id"], k_refs=k_refs, n_rounds=n_rounds, arm=arm,
                                cum_nat=cum_nat, arm_times=nat_times, nat_times=nat_times,
                                psnrs=[999.0] * n_rounds, mses=[0.0] * n_rounds, exacts=[True] * n_rounds,
                                lps=[0.0] * n_rounds, dcts=[0.0] * n_rounds, dcis=[0.0] * n_rounds,
                                mac_spds=[1.0] * n_rounds, fb_cnt=0, eval_rounds=n_rounds,
                            )
                        )
                        continue
                    arm_times, mac_spds, psnrs, mses, exacts, lps, dcts, dcis = [], [], [], [], [], [], [], []
                    fb_cnt = 0
                    start_r = 0
                    if arm in ("Online-PerRef-AlgoOnly", "Cross-WholeBundle"):
                        arm_times.append(r0_bf_t)
                        mac_spds.append(1.0)
                        start_r = 1
                    elif arm in ("Online-PerRef-FullSystem", "Combined-Online+CacheDiT"):
                        arm_times.append(r0_i8_t)
                        mac_spds.append(1.0)
                        start_r = 1
                    for r_i in range(start_r, n_rounds):
                        pr = prompts[r_i]
                        if arm == "Strong-Within-PerRef":
                            w_sk0 = GpuSketchBank(
                                probe_step=0, probe_layers=within_cfg.probe_layers, pool_stride=within_cfg.pool_stride, n_refs=k_refs
                            )
                            im_x, _, st_x = rt.generate(
                                imgs, pr, image_hashes=hashes, schedule=nat_sched, supply_mode="native",
                                capture_sketch_step=0, capture_sketch_layers=within_cfg.probe_layers,
                                use_c1_cache=False, use_c2_vit_cache=False,
                                online_observer=make_gpu_observer(within_cfg, [w_sk0], k_refs, dev), seed=r_i,
                            )
                            w_sk0.clear()
                        elif arm == "Cross-WholeBundle":
                            im_x, _, st_x = rt.generate(
                                imgs, pr, image_hashes=hashes, schedule=wb_sched, supply_mode="resident",
                                cross_bank=bank_bf, use_c1_cache=False, use_c2_vit_cache=False, seed=r_i,
                            )
                        elif arm == "Online-PerRef-AlgoOnly":
                            im_x, _, st_x = rt.generate(
                                imgs, pr, image_hashes=hashes, schedule=nat_sched, supply_mode="resident",
                                cross_bank=bank_bf, use_c1_cache=False, use_c2_vit_cache=False,
                                online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev), seed=r_i,
                            )
                        elif arm == "Online-PerRef-FullSystem":
                            im_x, _, st_x = rt.generate(
                                imgs, pr, image_hashes=hashes, schedule=nat_sched, supply_mode="async_h2d_int8",
                                cross_bank=bank_r, packed_int8=True, frontend_cache=fe_r, use_c1_cache=True, use_c2_vit_cache=True,
                                online_observer=make_gpu_observer(cross_cfg, [sk_r], k_refs, dev), seed=r_i,
                            )
                        elif arm == "Combined-Online+CacheDiT":
                            im_x, st_x = run_qwen_online_plus_cachedit(
                                rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i,
                                cross_bank=bank_r, sketch_banks=[sk_r], cross_cfg=cross_cfg, dbcache_cfg=dc_combined,
                                frontend_cache=fe_r, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True,
                            )
                        elif arm == "TeaCache-Safe":
                            im_x, st_x = run_qwen_teacache(
                                rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i,
                                rel_l1_thresh=tc_safe, coefficients=tc_coeffs,
                            )
                        elif arm == "TeaCache-Conservative":
                            im_x, st_x = run_qwen_teacache(
                                rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i,
                                rel_l1_thresh=tc_cons_thr, coefficients=tc_coeffs,
                            )
                        elif arm == "CacheDiT-Safe":
                            im_x, st_x = run_qwen_cachedit(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i, cfg_spec=dc_safe)
                        elif arm == "ToCa-Safe":
                            im_x, st_x = run_qwen_toca(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i, cfg_spec=toca_safe)
                        else:
                            im_x, st_x = run_qwen_naive_regione(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i, cfg_spec=reg_safe)
                        assert im_x is not None
                        arm_times.append(float(st_x["timings"]["total_request_s"]))
                        mac_spds.append(float(st_x.get("theoretical_macs_speedup", 1.0)))
                        dec = st_x.get("online_decision") or {}
                        if dec.get("fallback_mode") in ("late25", "full_fresh"):
                            fb_cnt += 1
                        qm = compute_full_quality_metrics(
                            nat_imgs[r_i], im_x, prompt=pr, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m,
                            cached_native_clip_t=nat_ct[r_i], cached_native_ref_sims=nat_ci[r_i],
                        )
                        psnrs.append(round(float(qm["psnr"]), 3))
                        mses.append(float(qm["mse"]))
                        exacts.append(bool(qm["exact_rgb_match"]))
                        if qm["lpips"] is not None:
                            lps.append(float(qm["lpips"]))
                        if qm["delta_clip_t"] is not None:
                            dcts.append(float(qm["delta_clip_t"]))
                        if qm["delta_mean_ref_clip_i"] is not None:
                            dcis.append(float(qm["delta_mean_ref_clip_i"]))
                        clean_cuda(dev)
                    r5_rows.append(
                        _build_r5_row(
                            model="qwen-2509", case_id=c["id"], k_refs=k_refs, n_rounds=n_rounds, arm=arm,
                            cum_nat=cum_nat, arm_times=arm_times, nat_times=nat_times,
                            psnrs=psnrs, mses=mses, exacts=exacts, lps=lps, dcts=dcts, dcis=dcis,
                            mac_spds=mac_spds, fb_cnt=fb_cnt, eval_rounds=(n_rounds - start_r),
                        )
                    )
                bank_bf.clear()
                sk_bf.clear()
                bank_r.clear()
                sk_r.clear()
                clean_cuda(dev)

    summary = aggregate_dense_eval_rows(rows, model_label="qwen-2509", split_label="Final36")
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": "qwen-2509",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "cal_source": cal_src,
        "teacache_conservative_thresh": tc_cons_thr,
        "combined_cachedit_cfg": dc_combined.to_dict(),
        "case_slice": [s0, s1],
        "rows": rows,
        "final36": summary,
        "r5_sessions": r5_rows,
        "load_info": load_info,
        "env": env_info,
    }
    md = f"# {shard_id}: Qwen-2509 Orthogonal Closure\n\n- **Cases**: `{len(f36_cases)}` | **Rows**: `{len(rows)}` | **Wall(s)**: `{wall_s:.2f}`\n"
    write_shard_outputs(out_dir, payload, md)
    return payload


def _run_h6_flux2_ortho(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H6F_ortho"))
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
    cross_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
    dc_b = cal_obj["cache_dit"]["base"]
    dc_safe = DBCacheConfig(
        fn_blocks=int(dc_b["fn_blocks"]),
        bn_blocks=int(dc_b["bn_blocks"]),
        max_warmup_steps=int(dc_b["max_warmup_steps"]),
        max_continuous_cached_steps=int(dc_b["max_continuous_cached_steps"]),
        residual_diff_threshold=float(cal_obj["cache_dit"]["safe_thresh"]),
    )

    val_cases = load_multiref_bundle("multiref_holdout12")["cases"]
    dev6_cases = load_multiref_bundle("multiref_dev6")["cases"]
    f36_cases = load_multiref_bundle("multiref_final36")["cases"]
    v_cases = val_cases[:2] if mode == "smoke" else val_cases
    f_cases = f36_cases[:2] if mode == "smoke" else f36_cases
    n_p = 1 if mode == "smoke" else 2
    r5_targets = [c for c in dev6_cases if c["id"] == "dev_mo2"][:1] if mode == "smoke" else [
        c for c in dev6_cases if c["id"] in ("dev_mo2", "dev_mc1", "dev_sco1")
    ]
    assert r5_targets, "Expected non-empty dev6 R=5 targets for FLUX.2"
    n_rounds = 3 if mode == "smoke" else 5

    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    def _run_split(pipe_f: Any, cases: list[dict[str, Any]], split_label: str, dev: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for c in cases:
            imgs, hashes, h, w = resize_case_images(c, resolution=512)
            k_refs = len(imgs)
            c1 = Flux2C1Cache()
            cap = run_flux2_request(
                pipe_f, images=imgs, image_hashes=hashes, prompt=str(c["p1_prompt"]), height=h, width=w,
                num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
                capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
                capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
            )
            bank0, sk0 = cap["capture_bank"], cap["sketch_bank"]
            assert bank0 is not None and sk0 is not None

            if split_label == "Final36":
                prompts = synthesize_r3_prompts(c)[:n_p]
                eids = [f"{c['id']}_r{i + 1}" for i in range(len(prompts))]
                r_nums = [i + 1 for i in range(len(prompts))]
            else:
                pkeys = ["s1_prompt"] if n_p == 1 else ["s1_prompt", "s2_prompt"]
                prompts = [str(c[k]) for k in pkeys]
                eids = [f"{c['id']}_p{i + 1}" for i in range(len(prompts))]
                r_nums = [None for _ in prompts]
            for p_idx, (eid, pr, r_num) in enumerate(zip(eids, prompts, r_nums)):
                ev_seed = 1 + p_idx
                nat_r = run_flux2_request(
                    pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                    num_inference_steps=4, seed=ev_seed, use_c1_cache=False, uninstrumented=True,
                )
                nat_im = nat_r["image"]
                nat_tot = float(nat_r["timings"]["total_request_s"])
                nat_den = float(nat_r["timings"]["denoise_s"])
                nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
                nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

                on_r = run_flux2_request(
                    pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                    num_inference_steps=4, seed=ev_seed, use_c1_cache=True, c1_cache=c1,
                    supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                    online_observer=make_gpu_observer(cross_cfg, [sk0], k_refs, dev),
                )
                for lbl, res_d in (("Native", nat_r), ("Online-PerRef-FullSystem", on_r)):
                    _record_eval_row(
                        rows=rows, eval_id=eid, case=c, imgs=imgs, prompt=pr, ev_seed=ev_seed, arm_lbl=lbl,
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, nat_ct=nat_ct, nat_ci=nat_ci,
                        cand_im=res_d["image"], cand_st=res_d, lpips_m=lpips_m, clip_m=clip_m, round_idx=r_num,
                    )
                clean_cuda(dev)
            bank0.clear()
            sk0.clear()
            clean_cuda(dev)
        return rows, aggregate_dense_eval_rows(rows, model_label="flux2-klein-4b", split_label=split_label)

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        pipe_f, load_info = load_flux2_pipeline(str(model_path), device=lease.torch_device)
        n_f_layers = len(pipe_f.transformer.transformer_blocks) + len(pipe_f.transformer.single_transformer_blocks)
        cal_obj = _ensure_full_baseline_cal(cal_obj, "flux2", n_f_layers)
        within_cfg = (
            OnlineSelectorConfig.from_dict(cal_obj["strong_within"])
            if "strong_within" in cal_obj
            else default_selector_config("flux2", mode="within")
        )
        tc_coeffs = tuple(float(x) for x in cal_obj["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))
        tc_safe = float(cal_obj["teacache"]["safe_thresh"])
        toca_b = cal_obj["toca"]["base"]
        toca_safe = ToCaConfig(
            num_steps=4,
            num_layers=int(toca_b["num_layers"]),
            fresh_ratio=float(cal_obj["toca"]["safe_fresh_ratio"]),
            fresh_threshold=int(cal_obj["toca"].get("safe_fresh_threshold", toca_b["fresh_threshold"])),
            warmup_steps=cal_obj["toca"].get("warmup_steps", toca_b.get("warmup_steps")),
        )
        reg_pth = float(cal_obj["regione"]["partition_threshold"])
        warmup_flux2_pipeline(pipe_f, val_cases[0], resolution=512)

        v12_rows, v12_sum = _run_split(pipe_f, v_cases, "Val12", dev)
        f36_rows, f36_sum = _run_split(pipe_f, f_cases, "Final36", dev)

        r5_rows: list[dict[str, Any]] = []
        r5_arms = (
            "Native",
            "Strong-Within-PerRef",
            "Cross-WholeBundle",
            "Online-PerRef-AlgoOnly",
            "Online-PerRef-FullSystem",
            "TeaCache-Safe",
            "CacheDiT-Safe",
            "ToCa-Safe",
            "RegionE-4Step-NoAVD",
        )
        for c in r5_targets:
            imgs, hashes, h, w = resize_case_images(c, resolution=512)
            k_refs = len(imgs)
            prompts = synthesize_r5_prompts(c)[:n_rounds]
            nat_imgs, nat_times, nat_ct, nat_ci = [], [], [], []
            for r_i, pr in enumerate(prompts):
                nr = run_flux2_request(
                    pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                    num_inference_steps=4, seed=r_i, use_c1_cache=False, uninstrumented=True,
                )
                nat_imgs.append(nr["image"])
                nat_times.append(float(nr["timings"]["total_request_s"]))
                nat_ct.append(clip_m.text_image_sim(nr["image"], pr) if clip_m.available else None)
                nat_ci.append(clip_m.per_ref_subject_sims(nr["image"], imgs) if clip_m.available else None)
                clean_cuda(dev)

            cap_bf = run_flux2_request(
                pipe_f, images=imgs, image_hashes=hashes, prompt=prompts[0], height=h, width=w,
                num_inference_steps=4, seed=0, use_c1_cache=False,
                capture_steps=FLUX2_REUSE_STEPS, capture_dtype="bf16", packed_int8=False,
                capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
            )
            c1 = Flux2C1Cache()
            cap0 = run_flux2_request(
                pipe_f, images=imgs, image_hashes=hashes, prompt=prompts[0], height=h, width=w,
                num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
                capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
                capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
            )
            bank_bf, sk_bf = cap_bf["capture_bank"], cap_bf["sketch_bank"]
            bank0, sk0 = cap0["capture_bank"], cap0["sketch_bank"]
            r0_bf_t = float(cap_bf["timings"]["total_request_s"])
            r0_t = float(cap0["timings"]["total_request_s"])
            assert bank_bf is not None and sk_bf is not None and bank0 is not None and sk0 is not None
            wb_plans = build_selective_flux2_plans(hashes, tuple(range(k_refs)), reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
            cum_nat = float(sum(nat_times))

            for arm in r5_arms:
                if arm == "Native":
                    r5_rows.append(
                        _build_r5_row(
                            model="flux2-klein-4b", case_id=c["id"], k_refs=k_refs, n_rounds=n_rounds, arm=arm,
                            cum_nat=cum_nat, arm_times=nat_times, nat_times=nat_times,
                            psnrs=[999.0] * n_rounds, mses=[0.0] * n_rounds, exacts=[True] * n_rounds,
                            lps=[0.0] * n_rounds, dcts=[0.0] * n_rounds, dcis=[0.0] * n_rounds,
                            mac_spds=[1.0] * n_rounds, fb_cnt=0, eval_rounds=n_rounds,
                        )
                    )
                    continue
                arm_times, mac_spds, psnrs, mses, exacts, lps, dcts, dcis = [], [], [], [], [], [], [], []
                fb_cnt = 0
                start_r = 0
                if arm in ("Online-PerRef-AlgoOnly", "Cross-WholeBundle"):
                    arm_times.append(r0_bf_t)
                    mac_spds.append(1.0)
                    start_r = 1
                elif arm == "Online-PerRef-FullSystem":
                    arm_times.append(r0_t)
                    mac_spds.append(1.0)
                    start_r = 1
                for r_i in range(start_r, n_rounds):
                    pr = prompts[r_i]
                    if arm == "Strong-Within-PerRef":
                        w_sk0 = GpuSketchBank(probe_step=0, probe_layers=within_cfg.probe_layers, pool_stride=within_cfg.pool_stride, n_refs=k_refs)
                        rr = run_flux2_request(
                            pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                            num_inference_steps=4, seed=r_i, use_c1_cache=False, supply_mode="native",
                            capture_sketch_step=0, capture_sketch_layers=within_cfg.probe_layers,
                            capture_within_step=within_cfg.within_anchor_step,
                            online_observer=make_gpu_observer(within_cfg, [w_sk0], k_refs, dev),
                        )
                        w_sk0.clear()
                    elif arm == "Cross-WholeBundle":
                        rr = run_flux2_request(
                            pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                            num_inference_steps=4, seed=r_i, use_c1_cache=False,
                            plans=wb_plans, supply_mode="resident", cross_bank=bank_bf, packed_int8=False,
                        )
                    elif arm == "Online-PerRef-AlgoOnly":
                        rr = run_flux2_request(
                            pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                            num_inference_steps=4, seed=r_i, use_c1_cache=False,
                            supply_mode="resident", cross_bank=bank_bf, packed_int8=False,
                            online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev),
                        )
                    elif arm == "Online-PerRef-FullSystem":
                        rr = run_flux2_request(
                            pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                            num_inference_steps=4, seed=r_i, use_c1_cache=True, c1_cache=c1,
                            supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                            online_observer=make_gpu_observer(cross_cfg, [sk0], k_refs, dev),
                        )
                    elif arm == "TeaCache-Safe":
                        rr = run_flux2_teacache(pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=r_i, rel_l1_thresh=tc_safe, coefficients=tc_coeffs)
                    elif arm == "CacheDiT-Safe":
                        rr = run_flux2_cachedit(pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=r_i, cfg_spec=dc_safe)
                    elif arm == "ToCa-Safe":
                        rr = run_flux2_toca(pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=r_i, cfg_spec=toca_safe)
                    else:
                        rr = run_flux2_naive_regione(pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=r_i, partition_threshold=reg_pth, erosion_dilation=True)
                    arm_times.append(float(rr["timings"]["total_request_s"]))
                    mac_spds.append(float(rr.get("theoretical_macs_speedup", 1.0)))
                    dec = rr.get("online_decision") or {}
                    if dec.get("fallback_mode") in ("late25", "full_fresh"):
                        fb_cnt += 1
                    qm = compute_full_quality_metrics(
                        nat_imgs[r_i], rr["image"], prompt=pr, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m,
                        cached_native_clip_t=nat_ct[r_i], cached_native_ref_sims=nat_ci[r_i],
                    )
                    psnrs.append(round(float(qm["psnr"]), 3))
                    mses.append(float(qm["mse"]))
                    exacts.append(bool(qm["exact_rgb_match"]))
                    if qm["lpips"] is not None:
                        lps.append(float(qm["lpips"]))
                    if qm["delta_clip_t"] is not None:
                        dcts.append(float(qm["delta_clip_t"]))
                    if qm["delta_mean_ref_clip_i"] is not None:
                        dcis.append(float(qm["delta_mean_ref_clip_i"]))
                    clean_cuda(dev)
                r5_rows.append(
                    _build_r5_row(
                        model="flux2-klein-4b", case_id=c["id"], k_refs=k_refs, n_rounds=n_rounds, arm=arm,
                        cum_nat=cum_nat, arm_times=arm_times, nat_times=nat_times,
                        psnrs=psnrs, mses=mses, exacts=exacts, lps=lps, dcts=dcts, dcis=dcis,
                        mac_spds=mac_spds, fb_cnt=fb_cnt, eval_rounds=(n_rounds - start_r),
                    )
                )
            bank_bf.clear()
            sk_bf.clear()
            bank0.clear()
            sk0.clear()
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
        "cal_source": cal_src,
        "val12": {**v12_sum, "rows": v12_rows},
        "final36": {**f36_sum, "rows": f36_rows},
        "r5_sessions": r5_rows,
        "load_info": load_info,
        "env": env_info,
    }
    md = f"# {shard_id}: FLUX.2-klein-4B Orthogonal Closure\n\n- **Val12 rows**: `{len(v12_rows)}` | **Final36 rows**: `{len(f36_rows)}` | **Wall(s)**: `{wall_s:.2f}`\n"
    write_shard_outputs(out_dir, payload, md)
    return payload


def _run_h6_scale_all(cfg: dict[str, Any], *, model: str) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", f"H6_{model}_scale"))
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
    if (model == "qwen" and bool(cfg.get("skip_qwen", False))) or (
        model == "flux2" and bool(cfg.get("skip_flux2", False))
    ) or (model == "omnigen2" and bool(cfg.get("skip_omnigen2", False))):
        return skipped_by_flag_result(shard_id, f"{model} skipped by flag", out_dir, env_info)

    if model == "flux2":
        model_path = find_flux2_model(cfg.get("flux2_model"))
    elif model == "omnigen2":
        model_path = find_omnigen2_model(cfg.get("omnigen2_model"))
    else:
        model_path = find_qwen_model(cfg.get("qwen_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, f"Missing {model} weights", out_dir, env_info)

    wf = load_waterfall_bundle()
    target_cases = [c for c in wf["cases"] if c["id"] in ("dev_k2", "dev_k4")] if mode == "smoke" else list(wf["cases"])
    resolutions = (512,) if mode == "smoke" else (512, 1024)
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    rows: list[dict[str, Any]] = []
    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        if model == "flux2":
            pipe_f, load_info = load_flux2_pipeline(str(model_path), device=lease.torch_device)
            n_f_layers = len(pipe_f.transformer.transformer_blocks) + len(pipe_f.transformer.single_transformer_blocks)
            cal, cal_src = _load_frozen_cal("flux2", cfg, out_dir)
            cal = _ensure_full_baseline_cal(cal, "flux2", n_f_layers)
            cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
            tc_coeffs = tuple(float(x) for x in cal["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))
            tc_safe = float(cal["teacache"]["safe_thresh"])
            dc_b = cal["cache_dit"]["base"]
            dc_safe = DBCacheConfig(fn_blocks=dc_b["fn_blocks"], bn_blocks=dc_b["bn_blocks"], max_warmup_steps=dc_b["max_warmup_steps"], max_continuous_cached_steps=dc_b["max_continuous_cached_steps"], residual_diff_threshold=float(cal["cache_dit"]["safe_thresh"]))
            toca_b = cal["toca"]["base"]
            toca_safe = ToCaConfig(
                num_steps=4,
                num_layers=toca_b["num_layers"],
                fresh_ratio=float(cal["toca"]["safe_fresh_ratio"]),
                fresh_threshold=int(cal["toca"].get("safe_fresh_threshold", toca_b["fresh_threshold"])),
                warmup_steps=cal["toca"].get("warmup_steps", toca_b.get("warmup_steps")),
            )
            reg_pth = float(cal["regione"]["partition_threshold"])

            w_c = wf["cases"][0]
            warmup_flux2_pipeline(pipe_f, {"images": [{"image": r["variants"]["512"]["image"], "rgb_sha": r["variants"]["512"]["rgb_sha"]} for r in w_c["images"]], "p1_prompt": w_c["prompts"]["P1"]}, resolution=512)
            n_repeats = 1 if mode == "smoke" else 3

            for res in resolutions:
                if res != 512:
                    warmup_flux2_pipeline(pipe_f, {"images": [{"image": r["variants"][str(res)]["image"], "rgb_sha": r["variants"][str(res)]["rgb_sha"]} for r in w_c["images"]], "p1_prompt": w_c["prompts"]["P1"]}, resolution=res)
                for c in target_cases:
                    imgs = [r["variants"][str(res)]["image"] for r in c["images"]]
                    hashes = [r["variants"][str(res)]["rgb_sha"] for r in c["images"]]
                    k_refs = len(imgs)
                    p_r0 = str(c["prompts"]["P1"]).strip()
                    p_r1 = f"{p_r0} {str(c['prompts']['P2_local']).strip()}"
                    cap_bf = run_flux2_request(
                        pipe_f, images=imgs, image_hashes=hashes, prompt=p_r0, height=res, width=res,
                        num_inference_steps=4, seed=0, use_c1_cache=False,
                        capture_steps=FLUX2_REUSE_STEPS, capture_dtype="bf16", packed_int8=False,
                        capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
                    )
                    bank_bf, sk_bf = cap_bf["capture_bank"], cap_bf["sketch_bank"]
                    c1 = Flux2C1Cache()
                    cap = run_flux2_request(
                        pipe_f, images=imgs, image_hashes=hashes, prompt=p_r0, height=res, width=res,
                        num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
                        capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
                        capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
                    )
                    bank0, sk0 = cap["capture_bank"], cap["sketch_bank"]
                    assert bank_bf is not None and sk_bf is not None and bank0 is not None and sk0 is not None

                    def _run_f_arm(lbl: str) -> dict[str, Any]:
                        if lbl == "Native":
                            return run_flux2_request(pipe_f, images=imgs, image_hashes=hashes, prompt=p_r1, height=res, width=res, num_inference_steps=4, seed=1, use_c1_cache=False, uninstrumented=True)
                        if lbl == "TeaCache-Safe":
                            return run_flux2_teacache(pipe_f, images=imgs, image_hashes=hashes, prompt=p_r1, height=res, width=res, seed=1, rel_l1_thresh=tc_safe, coefficients=tc_coeffs)
                        if lbl == "CacheDiT-Safe":
                            return run_flux2_cachedit(pipe_f, images=imgs, image_hashes=hashes, prompt=p_r1, height=res, width=res, seed=1, cfg_spec=dc_safe)
                        if lbl == "ToCa-Safe":
                            return run_flux2_toca(pipe_f, images=imgs, image_hashes=hashes, prompt=p_r1, height=res, width=res, seed=1, cfg_spec=toca_safe)
                        if lbl == "RegionE-4Step-NoAVD":
                            return run_flux2_naive_regione(pipe_f, images=imgs, image_hashes=hashes, prompt=p_r1, height=res, width=res, seed=1, partition_threshold=reg_pth, erosion_dilation=True)
                        if lbl == "Online-PerRef-AlgoOnly":
                            return run_flux2_request(pipe_f, images=imgs, image_hashes=hashes, prompt=p_r1, height=res, width=res, num_inference_steps=4, seed=1, use_c1_cache=False, supply_mode="resident", cross_bank=bank_bf, packed_int8=False, online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev))
                        return run_flux2_request(pipe_f, images=imgs, image_hashes=hashes, prompt=p_r1, height=res, width=res, num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1, supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True, online_observer=make_gpu_observer(cross_cfg, [sk0], k_refs, dev))

                    nat_tots: list[float] = []
                    nat_dens: list[float] = []
                    nat_r: dict[str, Any] | None = None
                    for rep in range(n_repeats):
                        r_tmp = _run_f_arm("Native")
                        if rep == 0:
                            nat_r = r_tmp
                        nat_tots.append(float(r_tmp["timings"]["total_request_s"]))
                        nat_dens.append(float(r_tmp["timings"]["denoise_s"]))
                    assert nat_r is not None
                    nat_im = nat_r["image"]
                    nat_tot = float(statistics.median(nat_tots))
                    nat_den = float(statistics.median(nat_dens))
                    nat_ct = clip_m.text_image_sim(nat_im, p_r1) if clip_m.available else None
                    nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None
                    clean_cuda(dev)

                    for arm_lbl in ("Native", "TeaCache-Safe", "CacheDiT-Safe", "ToCa-Safe", "RegionE-4Step-NoAVD", "Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem"):
                        if arm_lbl == "Native":
                            rd = nat_r
                            t_list = nat_tots
                            ts, ds = nat_tot, nat_den
                        else:
                            t_list, d_list = [], []
                            rd = None
                            for rep in range(n_repeats):
                                r_tmp = _run_f_arm(arm_lbl)
                                if rep == 0:
                                    rd = r_tmp
                                t_list.append(float(r_tmp["timings"]["total_request_s"]))
                                d_list.append(float(r_tmp["timings"]["denoise_s"]))
                            assert rd is not None
                            ts, ds = float(statistics.median(t_list)), float(statistics.median(d_list))
                        qm = compute_full_quality_metrics(nat_im, rd["image"], prompt=p_r1, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m, cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci)
                        dec = rd.get("online_decision") or {}
                        rows.append({
                            "model": "flux2-klein-4b", "case_id": c["id"], "k_refs": k_refs, "resolution": res, "arm": arm_lbl,
                            "prompt_contract": "refinement_append", "prompt_r0": p_r0, "prompt_r1": p_r1,
                            "fallback_mode": dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"),
                            "mse": float(qm["mse"]), "psnr": round(float(qm["psnr"]), 3), "exact_match": bool(qm["exact_rgb_match"]),
                            "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                            "delta_clip_t": qm["delta_clip_t"], "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                            "denoise_s": round(ds, 4), "total_request_s": round(ts, 4),
                            "repeat_total_s": [round(x, 4) for x in t_list],
                            "denoise_speedup": round(nat_den / max(1e-6, ds), 4), "e2e_speedup": round(nat_tot / max(1e-6, ts), 4),
                            "mac_speedup": round(float(rd["theoretical_macs_speedup"]), 4),
                            "h2d_mib": round(float(rd.get("h2d_bytes", 0)) / (1024.0**2), 2), "peak_vram_mib": round(float(rd.get("peak_vram_mib", 0.0)), 1),
                            "bank_bf16_mib": round(float(bank_bf.nbytes) / (1024.0**2), 2),
                            "bank_int8_mib": round(float(bank0.nbytes) / (1024.0**2), 2),
                        })
                        clean_cuda(dev)
                    bank_bf.clear()
                    sk_bf.clear()
                    bank0.clear()
                    sk0.clear()
                    clean_cuda(dev)
        elif model == "qwen":
            pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
            n_q_layers = len(pipe_q.transformer.transformer_blocks)
            cal, cal_src = _load_frozen_cal("qwen", cfg, out_dir)
            cal = _ensure_full_baseline_cal(cal, "qwen", n_q_layers)
            _, dc_combined, _ = load_qwen_ortho_cal(cfg, out_dir, cal)
            cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
            tc_coeffs = tuple(float(x) for x in cal["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))
            tc_safe = float(cal["teacache"]["safe_thresh"])
            dc_b = cal["cache_dit"]["base"]
            dc_safe = DBCacheConfig(fn_blocks=dc_b["fn_blocks"], bn_blocks=dc_b["bn_blocks"], max_warmup_steps=dc_b["max_warmup_steps"], max_continuous_cached_steps=dc_b["max_continuous_cached_steps"], residual_diff_threshold=float(cal["cache_dit"]["safe_thresh"]))
            toca_b = cal["toca"]["base"]
            toca_safe = ToCaConfig(
                num_steps=28,
                num_layers=n_q_layers,
                fresh_ratio=float(cal["toca"]["safe_fresh_ratio"]),
                fresh_threshold=int(cal["toca"].get("safe_fresh_threshold", toca_b["fresh_threshold"])),
                warmup_steps=cal["toca"].get("warmup_steps", toca_b.get("warmup_steps")),
            )
            rs_d = cal["regione"]["safe_cfg"]
            reg_safe = RegionEConfig(
                num_inference_steps=28,
                warmup_step=int(rs_d["warmup_step"]),
                post_step=int(rs_d["post_step"]),
                refresh_steps=tuple(int(x) for x in rs_d["refresh_steps"]),
                partition_threshold=float(rs_d["partition_threshold"]),
                cache_threshold=float(rs_d["cache_threshold"]),
                erosion_dilation=bool(rs_d["erosion_dilation"]),
                enable_avd=bool(rs_d["enable_avd"]),
                max_consecutive_avd_skips=int(rs_d.get("max_consecutive_avd_skips", 2)),
            )

            w_c = wf["cases"][0]
            rt_w = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            warmup_qwen_runtime(rt_w, {"images": [{"image": r["variants"]["512"]["image"], "rgb_sha": r["variants"]["512"]["rgb_sha"]} for r in w_c["images"]], "p1_prompt": w_c["prompts"]["P1"]})
            del rt_w

            for res in resolutions:
                n_repeats = 1 if mode == "smoke" else (3 if res == 512 else 2)
                rt = PerRefQwenSCARuntime(pipe_q, height=res, width=res, cfg=4.0)
                if res != 512:
                    w0 = target_cases[0]
                    w_imgs = [r["variants"][str(res)]["image"] for r in w0["images"]]
                    w_hashes = [r["variants"][str(res)]["rgb_sha"] for r in w0["images"]]
                    rt.generate(w_imgs, str(w0["prompts"]["P1"]), image_hashes=w_hashes, schedule=build_qwen_schedule("Native", len(w_imgs)), seed=0, uninstrumented=True)
                    clean_cuda(dev)
                for c in target_cases:
                    imgs = [r["variants"][str(res)]["image"] for r in c["images"]]
                    hashes = [r["variants"][str(res)]["rgb_sha"] for r in c["images"]]
                    k_refs = len(imgs)
                    p_r0 = str(c["prompts"]["P1"]).strip()
                    p_r1 = f"{p_r0} {str(c['prompts']['P2_local']).strip()}"
                    nat_sched = build_qwen_schedule("Native", k_refs)
                    _, bank_bf, st_bf = rt.generate(
                        imgs, p_r0, image_hashes=hashes, schedule=nat_sched,
                        capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="bf16", packed_int8=False,
                        use_c1_cache=False, use_c2_vit_cache=False, seed=0,
                        capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
                    )
                    sk_bf = st_bf["sketch_bank"]
                    fe = QwenZeroDriftFrontendCache()
                    _, bank0, st_cap = rt.generate(
                        imgs, p_r0, image_hashes=hashes, schedule=nat_sched,
                        capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
                        seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
                    )
                    sk0 = st_cap["sketch_bank"]
                    assert bank_bf is not None and sk_bf is not None and bank0 is not None and sk0 is not None

                    def _run_q_arm(lbl: str) -> tuple[Any, dict[str, Any]]:
                        if lbl == "Native":
                            im_x, _, st_x = rt.generate(imgs, p_r1, image_hashes=hashes, schedule=nat_sched, seed=1, uninstrumented=True)
                            return im_x, st_x
                        if lbl == "TeaCache-Safe":
                            return run_qwen_teacache(rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1, rel_l1_thresh=tc_safe, coefficients=tc_coeffs)
                        if lbl == "CacheDiT-Safe":
                            return run_qwen_cachedit(rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1, cfg_spec=dc_safe)
                        if lbl == "ToCa-Safe":
                            return run_qwen_toca(rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1, cfg_spec=toca_safe)
                        if lbl == "RegionE-Safe":
                            return run_qwen_naive_regione(rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1, cfg_spec=reg_safe)
                        if lbl == "Online-PerRef-AlgoOnly":
                            im_x, _, st_x = rt.generate(
                                imgs, p_r1, image_hashes=hashes, schedule=nat_sched,
                                supply_mode="resident", cross_bank=bank_bf, packed_int8=False,
                                use_c1_cache=False, use_c2_vit_cache=False,
                                online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev), seed=1,
                            )
                            return im_x, st_x
                        if lbl == "Online-PerRef-FullSystem":
                            im_x, _, st_x = rt.generate(
                                imgs, p_r1, image_hashes=hashes, schedule=nat_sched,
                                supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                                online_observer=make_gpu_observer(cross_cfg, [sk0], k_refs, dev), seed=1,
                            )
                            return im_x, st_x
                        return run_qwen_online_plus_cachedit(
                            rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1,
                            cross_bank=bank0, sketch_banks=[sk0], cross_cfg=cross_cfg, dbcache_cfg=dc_combined,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True,
                        )

                    nat_tots: list[float] = []
                    nat_dens: list[float] = []
                    nat_im, nat_st = None, None
                    for rep in range(n_repeats):
                        im_tmp, st_tmp = _run_q_arm("Native")
                        if rep == 0:
                            nat_im, nat_st = im_tmp, st_tmp
                        nat_tots.append(float(st_tmp["timings"]["total_request_s"]))
                        nat_dens.append(float(st_tmp["timings"]["denoise_s"]))
                    assert nat_im is not None and nat_st is not None
                    nat_tot = float(statistics.median(nat_tots))
                    nat_den = float(statistics.median(nat_dens))
                    nat_ct = clip_m.text_image_sim(nat_im, p_r1) if clip_m.available else None
                    nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None
                    clean_cuda(dev)

                    for arm_lbl in ("Native", "TeaCache-Safe", "CacheDiT-Safe", "ToCa-Safe", "RegionE-Safe", "Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem", "Combined-Online+CacheDiT"):
                        if arm_lbl == "Native":
                            im_r, st_r = nat_im, nat_st
                            t_list = nat_tots
                            ts, ds = nat_tot, nat_den
                        else:
                            t_list, d_list = [], []
                            im_r, st_r = None, None
                            for rep in range(n_repeats):
                                im_tmp, st_tmp = _run_q_arm(arm_lbl)
                                if rep == 0:
                                    im_r, st_r = im_tmp, st_tmp
                                t_list.append(float(st_tmp["timings"]["total_request_s"]))
                                d_list.append(float(st_tmp["timings"]["denoise_s"]))
                            assert im_r is not None and st_r is not None
                            ts, ds = float(statistics.median(t_list)), float(statistics.median(d_list))
                        qm = compute_full_quality_metrics(nat_im, im_r, prompt=p_r1, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m, cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci)
                        dec = st_r.get("online_decision") or {}
                        rows.append({
                            "model": "qwen-2509", "case_id": c["id"], "k_refs": k_refs, "resolution": res, "arm": arm_lbl,
                            "prompt_contract": "refinement_append", "prompt_r0": p_r0, "prompt_r1": p_r1,
                            "fallback_mode": dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"),
                            "mse": float(qm["mse"]), "psnr": round(float(qm["psnr"]), 3), "exact_match": bool(qm["exact_rgb_match"]),
                            "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                            "delta_clip_t": qm["delta_clip_t"], "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                            "denoise_s": round(ds, 4), "total_request_s": round(ts, 4),
                            "repeat_total_s": [round(x, 4) for x in t_list],
                            "denoise_speedup": round(nat_den / max(1e-6, ds), 4), "e2e_speedup": round(nat_tot / max(1e-6, ts), 4),
                            "mac_speedup": round(float(st_r["theoretical_macs_speedup"]), 4),
                            "h2d_mib": round(float(st_r.get("h2d_bytes", 0)) / (1024.0**2), 2), "peak_vram_mib": round(float(st_r.get("peak_vram_mib", 0.0)), 1),
                            "bank_bf16_mib": round(float(bank_bf.nbytes) / (1024.0**2), 2),
                            "bank_int8_mib": round(float(bank0.nbytes) / (1024.0**2), 2),
                        })
                        clean_cuda(dev)
                    bank_bf.clear()
                    sk_bf.clear()
                    bank0.clear()
                    sk0.clear()
                    clean_cuda(dev)
        else:
            bundle, load_info = load_omnigen2_pipeline(str(model_path), device=lease.torch_device)
            n_l = len(bundle.transformer.layers)
            cal = _load_omnigen2_cal(cfg, out_dir, mode=mode, n_layers=n_l)
            cal_src = "calibrated_omnigen2"
            pars = _default_cfg_from_cal(cal, n_l)
            lay = pars["lay"]
            n_steps = lay["steps"]
            cross_cfg = pars["cross_cfg"]

            w_c = wf["cases"][0]
            rt_w = PerRefOmniGen2SCARuntime(bundle, height=512, width=512)
            warmup_omnigen2_runtime(
                rt_w,
                {"images": [{"image": r["variants"]["512"]["image"], "rgb_sha": r["variants"]["512"]["rgb_sha"]} for r in w_c["images"]], "p1_prompt": w_c["prompts"]["P1"]},
                num_inference_steps=n_steps,
            )
            del rt_w

            for res in resolutions:
                n_repeats = 1 if mode == "smoke" else (3 if res == 512 else 2)
                rt = PerRefOmniGen2SCARuntime(bundle, height=res, width=res)
                if res != 512:
                    w0 = target_cases[0]
                    w_imgs = [r["variants"][str(res)]["image"] for r in w0["images"]]
                    w_hashes = [r["variants"][str(res)]["rgb_sha"] for r in w0["images"]]
                    rt.generate(w_imgs, str(w0["prompts"]["P1"]), image_hashes=w_hashes, schedule=build_omnigen2_schedule("Native", len(w_imgs), steps=n_steps), num_inference_steps=n_steps, seed=0, uninstrumented=True)
                    clean_cuda(dev)
                for c in target_cases:
                    imgs = [r["variants"][str(res)]["image"] for r in c["images"]]
                    hashes = [r["variants"][str(res)]["rgb_sha"] for r in c["images"]]
                    k_refs = len(imgs)
                    p_r0 = str(c["prompts"]["P1"]).strip()
                    p_r1 = f"{p_r0} {str(c['prompts']['P2_local']).strip()}"
                    nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)
                    _, bank_bf, st_bf = rt.generate(
                        imgs, p_r0, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                        capture_cross_calls=lay["late50_calls"], capture_dtype="bf16", packed_int8=False,
                        use_c1_cache=False, use_c2_vit_cache=False, seed=0,
                        capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
                    )
                    sk_bf = st_bf["sketch_bank"]
                    fe = OmniGen2ZeroDriftFrontendCache()
                    _, bank0, st_cap = rt.generate(
                        imgs, p_r0, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                        capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
                        seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
                    )
                    sk0 = st_cap["sketch_bank"]
                    assert bank_bf is not None and sk_bf is not None and bank0 is not None and sk0 is not None

                    def _run_o_arm(lbl: str) -> tuple[Any, dict[str, Any]]:
                        if lbl == "Native":
                            im_x, _, st_x = rt.generate(imgs, p_r1, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps, seed=1, uninstrumented=True)
                            return im_x, st_x
                        if lbl == "TeaCache-Safe":
                            return run_omnigen2_teacache(rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1, rel_l1_thresh=pars["tc_safe"], coefficients=pars["tc_coeffs"], num_inference_steps=n_steps)
                        if lbl == "CacheDiT-Safe":
                            return run_omnigen2_cachedit(rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1, cfg_spec=pars["dc_safe"], num_inference_steps=n_steps)
                        if lbl == "ToCa-Safe":
                            return run_omnigen2_toca(rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1, cfg_spec=pars["toca_safe"], num_inference_steps=n_steps)
                        if lbl == "RegionE-Safe":
                            return run_omnigen2_naive_regione(rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1, cfg_spec=pars["reg_safe"])
                        if lbl == "Online-PerRef-AlgoOnly":
                            im_x, _, st_x = rt.generate(
                                imgs, p_r1, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                                supply_mode="resident", cross_bank=bank_bf, packed_int8=False,
                                use_c1_cache=False, use_c2_vit_cache=False,
                                online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev), seed=1,
                            )
                            return im_x, st_x
                        if lbl == "Online-PerRef-FullSystem":
                            im_x, _, st_x = rt.generate(
                                imgs, p_r1, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                                supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                                online_observer=make_gpu_observer(cross_cfg, [sk0], k_refs, dev), seed=1,
                            )
                            return im_x, st_x
                        return run_omnigen2_online_plus_cachedit(
                            rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1,
                            cross_bank=bank0, sketch_banks=[sk0], cross_cfg=cross_cfg, dbcache_cfg=pars["dc_combined"],
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True, num_inference_steps=n_steps,
                        )

                    nat_tots: list[float] = []
                    nat_dens: list[float] = []
                    nat_im, nat_st = None, None
                    for rep in range(n_repeats):
                        im_tmp, st_tmp = _run_o_arm("Native")
                        if rep == 0:
                            nat_im, nat_st = im_tmp, st_tmp
                        nat_tots.append(float(st_tmp["timings"]["total_request_s"]))
                        nat_dens.append(float(st_tmp["timings"]["denoise_s"]))
                    assert nat_im is not None and nat_st is not None
                    nat_tot = float(statistics.median(nat_tots))
                    nat_den = float(statistics.median(nat_dens))
                    nat_ct = clip_m.text_image_sim(nat_im, p_r1) if clip_m.available else None
                    nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None
                    clean_cuda(dev)

                    for arm_lbl in ("Native", "TeaCache-Safe", "CacheDiT-Safe", "ToCa-Safe", "RegionE-Safe", "Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem", "Combined-Online+CacheDiT"):
                        if arm_lbl == "Native":
                            im_r, st_r = nat_im, nat_st
                            t_list = nat_tots
                            ts, ds = nat_tot, nat_den
                        else:
                            t_list, d_list = [], []
                            im_r, st_r = None, None
                            for rep in range(n_repeats):
                                im_tmp, st_tmp = _run_o_arm(arm_lbl)
                                if rep == 0:
                                    im_r, st_r = im_tmp, st_tmp
                                t_list.append(float(st_tmp["timings"]["total_request_s"]))
                                d_list.append(float(st_tmp["timings"]["denoise_s"]))
                            assert im_r is not None and st_r is not None
                            ts, ds = float(statistics.median(t_list)), float(statistics.median(d_list))
                        qm = compute_full_quality_metrics(nat_im, im_r, prompt=p_r1, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m, cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci)
                        dec = st_r.get("online_decision") or {}
                        rows.append({
                            "model": "omnigen2", "case_id": c["id"], "k_refs": k_refs, "resolution": res, "arm": arm_lbl,
                            "prompt_contract": "refinement_append", "prompt_r0": p_r0, "prompt_r1": p_r1,
                            "fallback_mode": dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"),
                            "mse": float(qm["mse"]), "psnr": round(float(qm["psnr"]), 3), "exact_match": bool(qm["exact_rgb_match"]),
                            "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                            "delta_clip_t": qm["delta_clip_t"], "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                            "denoise_s": round(ds, 4), "total_request_s": round(ts, 4),
                            "repeat_total_s": [round(x, 4) for x in t_list],
                            "denoise_speedup": round(nat_den / max(1e-6, ds), 4), "e2e_speedup": round(nat_tot / max(1e-6, ts), 4),
                            "mac_speedup": round(float(st_r["theoretical_macs_speedup"]), 4),
                            "h2d_mib": round(float(st_r.get("h2d_bytes", 0)) / (1024.0**2), 2), "peak_vram_mib": round(float(st_r.get("peak_vram_mib", 0.0)), 1),
                            "bank_bf16_mib": round(float(bank_bf.nbytes) / (1024.0**2), 2),
                            "bank_int8_mib": round(float(bank0.nbytes) / (1024.0**2), 2),
                        })
                        clean_cuda(dev)
                    bank_bf.clear()
                    sk_bf.clear()
                    bank0.clear()
                    sk0.clear()
                    clean_cuda(dev)

    wall_s = time.perf_counter() - t0
    m_lbl = {"flux2": "flux2-klein-4b", "qwen": "qwen-2509", "omnigen2": "omnigen2"}[model]
    payload = {
        "shard": shard_id, "status": "ok", "model": m_lbl, "mode": mode, "gpu_idx": gpu_idx,
        "finished_at": utc_now(), "wall_seconds": round(wall_s, 2), "cal_source": cal_src,
        "prompt_contract": "refinement_append",
        "rows": rows, "load_info": load_info, "env": env_info,
    }
    md = f"# {shard_id}: Dense K=1..4 x 512/1024 Scaling ({m_lbl})\n\n- **Rows**: `{len(rows)}` | **Wall(s)**: `{wall_s:.2f}`\n"
    write_shard_outputs(out_dir, payload, md)
    return payload


def _eval_sessions_omnigen2(
    rt: PerRefOmniGen2SCARuntime,
    sessions: list[PublicMultiTurnCase],
    cal: dict[str, Any],
    *,
    max_turns: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    pars = _default_cfg_from_cal(cal, rt.n_layers)
    lay = pars["lay"]
    n_steps = lay["steps"]
    cross_cfg: OnlineSelectorConfig = pars["cross_cfg"]

    rows: list[dict[str, Any]] = []
    arms = (
        "Native",
        "Online-PerRef-AlgoOnly",
        "Online-PerRef-FullSystem",
        "Combined-Online+CacheDiT",
        "TeaCache-Safe",
        "CacheDiT-Safe",
        "ToCa-Safe",
        "RegionE-Safe",
    )
    for sess in sessions:
        src_img, _, _ = _resize_to_512_mult32(sess.source_image)
        src_img = src_img.resize((512, 512), Image.Resampling.LANCZOS)
        src_hash = rgb_sha256(src_img)
        turns = sess.turns[:max_turns]
        if len(turns) < 2:
            continue

        for proto in ("FixedOrig-MultiRound", "Chained-Anchored-MultiTurn"):
            nat_outs: list[Image.Image] = []
            nat_times: list[float] = []
            nat_ct: list[float | None] = []
            nat_ci: list[list[float] | None] = []

            prev_nat = src_img
            for t_i, t_rec in enumerate(turns):
                pr = str(t_rec["instruction"])
                cur_imgs = [src_img] if (proto == "FixedOrig-MultiRound" or t_i == 0) else [src_img, prev_nat]
                cur_hashes = [rgb_sha256(im) for im in cur_imgs]
                im_n, _, st_n = rt.generate(
                    cur_imgs, pr, image_hashes=cur_hashes,
                    schedule=build_omnigen2_schedule("Native", len(cur_imgs), steps=n_steps),
                    num_inference_steps=n_steps, seed=t_i, uninstrumented=True,
                )
                assert im_n is not None
                nat_outs.append(im_n)
                nat_times.append(float(st_n["timings"]["total_request_s"]))
                nat_ct.append(clip_m.text_image_sim(im_n, pr) if clip_m.available else None)
                nat_ci.append(clip_m.per_ref_subject_sims(im_n, cur_imgs) if clip_m.available else None)
                prev_nat = im_n
                clean_cuda(dev)

            cum_nat = float(sum(nat_times))
            rows.append(
                {
                    "model": "omnigen2", "dataset": sess.dataset, "case_id": sess.case_id,
                    "session_type": sess.session_type, "protocol": proto, "turns": len(turns),
                    "arm": "Native", "cum_total_s": round(cum_nat, 3), "amortized_speedup": 1.0,
                    "break_even_round": None, "mse_psnr": None, "finite_psnr": None, "mean_psnr": None,
                    "exact_match_rate": 1.0, "fallback_rate": 0.0, "c1_hit_rate": 0.0, "mac_speedup": 1.0,
                    "psnrs": [999.0] * len(turns), "mses": [0.0] * len(turns), "exact_flags": [True] * len(turns),
                    "mean_lpips": 0.0, "worst_lpips": 0.0, "mean_delta_clip_t": 0.0, "mean_delta_clip_i": 0.0,
                }
            )

            for arm in arms[1:]:
                arm_times, mac_spds, turn_weights, lps, psnrs, mses, exacts, dcts, dcis = [], [], [], [], [], [], [], [], []
                fb_cnt = 0
                fe = OmniGen2ZeroDriftFrontendCache()
                bank0 = None
                sk0 = None
                prev_arm = src_img

                for t_i, t_rec in enumerate(turns):
                    pr = str(t_rec["instruction"])
                    if proto == "FixedOrig-MultiRound" or t_i == 0:
                        cur_imgs, cur_hashes = [src_img], [src_hash]
                    else:
                        cur_imgs, cur_hashes = [src_img, prev_arm], [src_hash, rgb_sha256(prev_arm)]
                    sched = build_omnigen2_schedule("Native", len(cur_imgs), steps=n_steps)

                    if arm == "Online-PerRef-AlgoOnly":
                        if t_i == 0:
                            im_r, bank0, st_r = rt.generate(
                                cur_imgs, pr, image_hashes=cur_hashes, schedule=sched, num_inference_steps=n_steps,
                                capture_cross_calls=lay["late50_calls"], capture_dtype="bf16", packed_int8=False,
                                use_c1_cache=False, use_c2_vit_cache=False,
                                seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
                            )
                            sk0 = st_r["sketch_bank"]
                        else:
                            assert bank0 is not None and sk0 is not None
                            im_r, _, st_r = rt.generate(
                                cur_imgs, pr, image_hashes=cur_hashes, schedule=sched, num_inference_steps=n_steps,
                                supply_mode="resident", cross_bank=bank0, packed_int8=False,
                                use_c1_cache=False, use_c2_vit_cache=False,
                                online_observer=make_gpu_observer(cross_cfg, [sk0], len(cur_imgs), dev), seed=t_i,
                            )
                            if (st_r.get("online_decision") or {}).get("fallback_mode") in ("late25", "full_fresh"):
                                fb_cnt += 1
                    elif arm in ("Online-PerRef-FullSystem", "Combined-Online+CacheDiT"):
                        if t_i == 0:
                            im_r, bank0, st_r = rt.generate(
                                cur_imgs, pr, image_hashes=cur_hashes, schedule=sched, num_inference_steps=n_steps,
                                capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
                                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
                                seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
                            )
                            sk0 = st_r["sketch_bank"]
                        elif arm == "Combined-Online+CacheDiT":
                            assert bank0 is not None and sk0 is not None
                            im_r, st_r = run_omnigen2_online_plus_cachedit(
                                rt, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, seed=t_i,
                                cross_bank=bank0, sketch_banks=[sk0], cross_cfg=cross_cfg, dbcache_cfg=pars["dc_combined"],
                                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True,
                                num_inference_steps=n_steps,
                            )
                            if (st_r.get("online_decision") or {}).get("fallback_mode") in ("late25", "full_fresh"):
                                fb_cnt += 1
                        else:
                            assert bank0 is not None and sk0 is not None
                            im_r, _, st_r = rt.generate(
                                cur_imgs, pr, image_hashes=cur_hashes, schedule=sched, num_inference_steps=n_steps,
                                supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                                online_observer=make_gpu_observer(cross_cfg, [sk0], len(cur_imgs), dev), seed=t_i,
                            )
                            if (st_r.get("online_decision") or {}).get("fallback_mode") in ("late25", "full_fresh"):
                                fb_cnt += 1
                    elif arm == "TeaCache-Safe":
                        im_r, st_r = run_omnigen2_teacache(
                            rt, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, seed=t_i,
                            rel_l1_thresh=pars["tc_safe"], coefficients=pars["tc_coeffs"], num_inference_steps=n_steps,
                        )
                    elif arm == "CacheDiT-Safe":
                        im_r, st_r = run_omnigen2_cachedit(
                            rt, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, seed=t_i, cfg_spec=pars["dc_safe"], num_inference_steps=n_steps
                        )
                    elif arm == "ToCa-Safe":
                        im_r, st_r = run_omnigen2_toca(
                            rt, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, seed=t_i, cfg_spec=pars["toca_safe"], num_inference_steps=n_steps
                        )
                    else:
                        im_r, st_r = run_omnigen2_naive_regione(
                            rt, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, seed=t_i, cfg_spec=pars["reg_safe"]
                        )

                    assert im_r is not None
                    arm_times.append(float(st_r["timings"]["total_request_s"]))
                    mac_spds.append(1.0 if (arm in ("Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem", "Combined-Online+CacheDiT") and t_i == 0) else float(st_r.get("theoretical_macs_speedup", 1.0)))
                    turn_weights.append(float(1 + len(cur_imgs)))
                    prev_arm = im_r
                    qm = compute_full_quality_metrics(
                        nat_outs[t_i], im_r, prompt=pr, ref_images=cur_imgs, lpips_metric=lpips_m, clip_metric=clip_m,
                        cached_native_clip_t=nat_ct[t_i], cached_native_ref_sims=nat_ci[t_i],
                    )
                    psnrs.append(round(float(qm["psnr"]), 3))
                    mses.append(float(qm["mse"]))
                    exacts.append(bool(qm["exact_rgb_match"]))
                    if qm["lpips"] is not None:
                        lps.append(float(qm["lpips"]))
                    if qm["delta_clip_t"] is not None:
                        dcts.append(float(qm["delta_clip_t"]))
                    if qm["delta_mean_ref_clip_i"] is not None:
                        dcis.append(float(qm["delta_mean_ref_clip_i"]))
                    clean_cuda(dev)

                if bank0 is not None:
                    bank0.clear()
                if sk0 is not None:
                    sk0.clear()
                cum_a = float(sum(arm_times))
                p_info = summarize_psnr_mse(psnrs, mse_values=mses, exact_flags=exacts)
                mac_spd = round(sum(turn_weights) / max(1e-6, sum(wt / max(1e-6, sp) for wt, sp in zip(turn_weights, mac_spds))), 4) if mac_spds else 1.0
                rows.append(
                    {
                        "model": "omnigen2", "dataset": sess.dataset, "case_id": sess.case_id,
                        "session_type": sess.session_type, "protocol": proto, "turns": len(turns),
                        "arm": arm, "cum_total_s": round(cum_a, 3), "amortized_speedup": round(cum_nat / max(1e-6, cum_a), 4),
                        "mac_speedup": mac_spd,
                        "break_even_round": _compute_break_even(arm_times, nat_times),
                        "mse_psnr": p_info["mse_psnr"], "finite_psnr": p_info["finite_psnr"], "mean_psnr": p_info["mse_psnr"],
                        "exact_match_rate": p_info["exact_match_rate"],
                        "fallback_rate": round(fb_cnt / max(1, len(turns) - 1), 3) if arm in ("Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem", "Combined-Online+CacheDiT") else 0.0,
                        "c1_hit_rate": round(float(fe.stats()["c1_hit_rate"]), 4) if arm in ("Online-PerRef-FullSystem", "Combined-Online+CacheDiT") else 0.0,
                        "psnrs": psnrs, "mses": mses, "exact_flags": exacts,
                        "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
                        "worst_lpips": round(float(max(lps)), 4) if lps else None,
                        "mean_delta_clip_t": round(float(statistics.mean(dcts)), 4) if dcts else None,
                        "mean_delta_clip_i": round(float(statistics.mean(dcis)), 4) if dcis else None,
                    }
                )
    return rows


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    phase = str(cfg.get("phase", ""))
    model = str(cfg.get("model", ""))
    shard_id = str(cfg.get("shard_id", cfg.get("shard", "H6")))

    if model == "qwen" and phase == "cal_ortho":
        return _run_h6_qwen_cal_ortho(cfg)
    if model == "qwen" and phase == "f36_ortho":
        return _run_h6_qwen_f36_ortho(cfg)
    if model == "flux2" and phase == "ortho":
        return _run_h6_flux2_ortho(cfg)
    if phase == "scale_all" or (model == "omnigen2" and phase == "scale"):
        return _run_h6_scale_all(cfg, model=model)

    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        flux2_override=cfg.get("flux2_model"),
        omnigen2_override=cfg.get("omnigen2_model"),
        clip_override=cfg.get("clip_model"),
        magicbrush_override=cfg.get("magicbrush_dir"),
        imgedit_override=cfg.get("imgedit_dir"),
        out_override=cfg.get("results_root"),
    )
    if bool(cfg.get("skip_omnigen2", False)):
        return skipped_by_flag_result(shard_id, "omnigen2 skipped by flag", out_dir, env_info)
    model_path = find_omnigen2_model(cfg.get("omnigen2_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "Missing omnigen2 model", out_dir, env_info)

    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    if phase == "pub":
        max_sessions = 2 if mode == "smoke" else 12
        max_turns = 2 if mode == "smoke" else 3
        sessions: list[PublicMultiTurnCase] = []
        if env_info.get("magicbrush_dataset"):
            sessions.extend(load_magicbrush_sessions(Path(env_info["magicbrush_dataset"]), max_sessions=max_sessions))
        if env_info.get("imgedit_dataset"):
            sessions.extend(load_imgedit_sessions(Path(env_info["imgedit_dataset"]), max_sessions=max_sessions))
        if not sessions:
            payload = {
                "shard": shard_id, "status": "skipped_missing_dataset", "model": "omnigen2", "mode": mode,
                "finished_at": utc_now(), "wall_seconds": round(time.perf_counter() - t0, 2), "env": env_info,
            }
            write_shard_outputs(out_dir, payload, f"# {shard_id}\n\n- **Status**: `skipped_missing_dataset`\n")
            return payload

        with GpuLease(gpu_idx, out_dir) as lease:
            dev = torch.device(lease.torch_device)
            bundle, load_info = load_omnigen2_pipeline(str(model_path), device=lease.torch_device)
            cal = _load_omnigen2_cal(cfg, out_dir, mode=mode, n_layers=len(bundle.transformer.layers))
            n_steps = int(cal.get("steps", 10 if mode == "smoke" else OMNIGEN2_NUM_STEPS))
            rt = PerRefOmniGen2SCARuntime(bundle, height=512, width=512)
            w_im, _, _ = _resize_to_512_mult32(sessions[0].source_image)
            w_im = w_im.resize((512, 512), Image.Resampling.LANCZOS)
            rt.generate(
                [w_im], str(sessions[0].turns[0]["instruction"]), image_hashes=[rgb_sha256(w_im)],
                schedule=build_omnigen2_schedule("Native", 1, steps=n_steps), num_inference_steps=n_steps, seed=0, uninstrumented=True,
            )
            clean_cuda(dev)
            rows = _eval_sessions_omnigen2(rt, sessions, cal, max_turns=max_turns, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
        summary = _aggregate_public_rows(rows)
        wall_s = time.perf_counter() - t0
        payload = {
            "shard": shard_id, "status": "ok", "model": "omnigen2", "mode": mode, "gpu_idx": gpu_idx,
            "finished_at": utc_now(), "wall_seconds": round(wall_s, 2), "n_sessions": len(sessions),
            "datasets_found": sorted({s.dataset for s in sessions}), "rows": rows, "summary": summary,
            "load_info": load_info, "env": env_info,
        }
        md = f"# {shard_id}: OmniGen2 Public Datasets ({payload['datasets_found']})\n\n- **Sessions**: `{len(sessions)}` | **Wall(s)**: `{wall_s:.2f}`\n"
        write_shard_outputs(out_dir, payload, md)
        return payload

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        bundle, load_info = load_omnigen2_pipeline(str(model_path), device=lease.torch_device)
        rt = PerRefOmniGen2SCARuntime(bundle, height=512, width=512)

        if phase == "cal":
            cal_cases = load_multiref_bundle("multiref_cal12")["cases"]
            if mode == "smoke":
                cal_cases = cal_cases[:2]
            cal_obj = _calibrate_omnigen2(rt, cal_cases, mode=mode, lpips_m=lpips_m, dev=dev)
            cal_file = out_dir.parent / "frozen_calibration_omnigen2.json"
            cal_file.write_text(json.dumps(cal_obj, indent=2) + "\n", encoding="utf-8")
            wall_s = time.perf_counter() - t0
            payload = {
                "shard": shard_id, "status": "ok", "model": "omnigen2", "mode": mode, "gpu_idx": gpu_idx,
                "finished_at": utc_now(), "wall_seconds": round(wall_s, 2), "calibration": cal_obj,
                "calibration_file": str(cal_file), "load_info": load_info, "env": env_info,
            }
            md = f"# {shard_id}: OmniGen2 Cal12 Calibration\n\n- **Steps**: `{cal_obj['steps']}` | **Wall(s)**: `{wall_s:.2f}`\n"
            write_shard_outputs(out_dir, payload, md)
            return payload

        cal = _load_omnigen2_cal(cfg, out_dir, mode=mode, n_layers=rt.n_layers)
        n_o_steps = int(cal.get("steps", 10 if mode == "smoke" else OMNIGEN2_NUM_STEPS))
        if phase == "val":
            val_cases = load_multiref_bundle("multiref_holdout12")["cases"]
            dev6_cases = load_multiref_bundle("multiref_dev6")["cases"]
            warmup_omnigen2_runtime(rt, val_cases[0], num_inference_steps=n_o_steps)
            eval_cases = val_cases[:2] if mode == "smoke" else val_cases
            r5_targets = [c for c in dev6_cases if c["id"] == "dev_mo2"][:1] if mode == "smoke" else [
                c for c in dev6_cases if c["id"] in ("dev_mo2", "dev_mc1", "dev_sco1")
            ]
            assert r5_targets, "Expected non-empty dev6 R=5 targets for OmniGen2"
            val_rows, val_sum = _omnigen2_eval_split(
                rt, eval_cases, cal, split_label="Val12", n_prompts=(1 if mode == "smoke" else 2), lpips_m=lpips_m, clip_m=clip_m, dev=dev
            )
            r5_rows = _omnigen2_r5_sessions(rt, r5_targets, cal, n_rounds=(3 if mode == "smoke" else 5), lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            wall_s = time.perf_counter() - t0
            payload = {
                "shard": shard_id, "status": "ok", "model": "omnigen2", "mode": mode, "gpu_idx": gpu_idx,
                "steps": int(cal.get("steps", OMNIGEN2_NUM_STEPS)),
                "finished_at": utc_now(), "wall_seconds": round(wall_s, 2),
                "val12": {**val_sum, "rows": val_rows}, "r5_sessions": r5_rows,
                "load_info": load_info, "env": env_info,
            }
            md = f"# {shard_id}: OmniGen2 Val12 & R=5\n\n- **Eval rows**: `{len(val_rows)}` | **R=5 rows**: `{len(r5_rows)}` | **Wall(s)**: `{wall_s:.2f}`\n"
            write_shard_outputs(out_dir, payload, md)
            return payload

        if phase == "f36":
            f36_all = load_multiref_bundle("multiref_final36")["cases"]
            sl = cfg.get("case_slice") or [0, len(f36_all)]
            s0, s1 = int(sl[0]), int(sl[1])
            f_cases = f36_all[s0 : min(s1, s0 + 2)] if mode == "smoke" else f36_all[s0:s1]
            warmup_omnigen2_runtime(rt, f_cases[0], num_inference_steps=n_o_steps)
            f_rows, f_sum = _omnigen2_eval_split(
                rt, f_cases, cal, split_label="Final36", n_prompts=(1 if mode == "smoke" else 2), lpips_m=lpips_m, clip_m=clip_m, dev=dev
            )
            wall_s = time.perf_counter() - t0
            payload = {
                "shard": shard_id, "status": "ok", "model": "omnigen2", "mode": mode, "gpu_idx": gpu_idx,
                "finished_at": utc_now(), "wall_seconds": round(wall_s, 2), "case_slice": [s0, s1],
                "rows": f_rows, "final36": f_sum, "load_info": load_info, "env": env_info,
            }
            md = f"# {shard_id}: OmniGen2 Final36 [{s0}:{s1}]\n\n- **Rows**: `{len(f_rows)}` | **Wall(s)**: `{wall_s:.2f}`\n"
            write_shard_outputs(out_dir, payload, md)
            return payload

    raise ValueError(f"Unknown H6 phase={phase!r}, model={model!r}")
