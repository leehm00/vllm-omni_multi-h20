# SPDX-License-Identifier: Apache-2.0
"""Shard H7 (v2.4): OmniGen2 H0/H2 parity audits & 3-model Val12 supplementary ablations.

Implements 5 Stage-2 shards:
- H7O_audit:     OmniGen2 H0-parity (512/1024 fair timing, single-DMA INT8 breakdown, live/static parity)
- H7O_lifecycle: OmniGen2 H2-parity (R=5 512/1024, S3 swap, S4 add/drop, R=10 CleanAnchorPool)
- H7Q_ablation:  Qwen-2509 Val12 component ladder, sensitivity, Pareto, multiseed, visual grids
- H7F_ablation:  FLUX.2-klein-4B Val12 component ladder, sensitivity, Pareto, multiseed, visual grids
- H7O_ablation:  OmniGen2 Val12 selector scorecard closure + ladder, sensitivity, Pareto, multiseed, visual grids
"""

from __future__ import annotations

import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont

from .common import (
    clean_cuda,
    load_multiref_bundle,
    load_waterfall_bundle,
    skipped_by_flag_result,
    skipped_shard_result,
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
from .h1_cal_val_selector import _aggregate_val_arms
from .h2_sessions_ops_pool import _compute_break_even, _pick_diverse_val_cases, _synthesize_r10_prompts
from .h5_ortho_scaling_probe import _load_frozen_cal, load_qwen_ortho_cal
from .h6_matrix_closure import (
    _build_selective_omnigen2_schedule,
    _default_cfg_from_cal,
    _ensure_full_baseline_cal,
    _load_omnigen2_cal,
    _step_layout,
)
from .metrics import (
    OfflineClipImageMetric,
    OfflineLpipsMetric,
    cluster_bootstrap_ci,
    compute_full_quality_metrics,
    compute_image_metrics,
    summarize_psnr_mse,
)
from .naive_baselines import (
    DBCacheConfig,
    RegionEConfig,
    ToCaConfig,
    run_flux2_cachedit,
    run_flux2_naive_regione,
    run_flux2_toca,
    run_qwen_cachedit,
    run_qwen_naive_regione,
    run_qwen_online_plus_cachedit,
    run_qwen_toca,
)
from .omnigen2_runtime import (
    OMNIGEN2_CFG_BRANCHES,
    OMNIGEN2_GROUP_SIZE,
    OMNIGEN2_NUM_STEPS,
    OmniGen2ZeroDriftFrontendCache,
    PerRefOmniGen2SCARuntime,
    build_omnigen2_schedule,
    load_omnigen2_pipeline,
    run_omnigen2_cachedit,
    run_omnigen2_naive_regione,
    run_omnigen2_online_plus_cachedit,
    run_omnigen2_teacache,
    run_omnigen2_toca,
)
from .online_selector import CleanAnchorPool, GpuSketchBank, OnlineSelectorConfig
from .qwen_runtime import (
    PerRefQwenSCARuntime,
    QwenZeroDriftFrontendCache,
    build_qwen_schedule,
    build_qwen_swap_schedule,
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
    build_selective_qwen_schedule,
    default_selector_config,
    make_gpu_observer,
    remap_kv_bank_refs,
    remap_sketch_bank_refs,
    resize_case_images,
    run_flux2_teacache,
    run_qwen_teacache,
    warmup_flux2_pipeline,
    warmup_omnigen2_runtime,
    warmup_qwen_runtime,
)


# ---------------------------------------------------------------------------
# Shared Helpers: Diverse Val12 Subsets, Aggregators & Visual Grids
# ---------------------------------------------------------------------------


def _slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(name).strip()).strip("_").lower() or "panel"


def _pick_diverse_k_subset(cases: list[dict[str, Any]], max_n: int) -> list[dict[str, Any]]:
    """Deterministically select up to ``max_n`` Val12 cases balanced across K=2/K>=3 and task categories."""
    if len(cases) <= max_n:
        return list(cases)
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    predicates = (
        lambda c: int(c.get("reference_count", 0)) == 2 and str(c.get("task_type", "")).startswith("multi_object"),
        lambda c: int(c.get("reference_count", 0)) >= 3 and str(c.get("task_type", "")).startswith("multi_object"),
        lambda c: int(c.get("reference_count", 0)) == 2 and str(c.get("task_type", "")).startswith("scene"),
        lambda c: int(c.get("reference_count", 0)) >= 3 and str(c.get("task_type", "")).startswith("scene"),
        lambda c: int(c.get("reference_count", 0)) == 2,
        lambda c: int(c.get("reference_count", 0)) >= 3,
    )
    for pred in predicates:
        for c in cases:
            cid = str(c["id"])
            if cid not in seen and pred(c):
                chosen.append(c)
                seen.add(cid)
                break
        if len(chosen) >= max_n:
            return chosen[:max_n]
    for c in cases:
        cid = str(c["id"])
        if cid not in seen:
            chosen.append(c)
            seen.add(cid)
        if len(chosen) >= max_n:
            break
    return chosen[:max_n]


def save_comparison_grid(
    case_dir: Path,
    *,
    case_id: str,
    prompt: str,
    panels: list[dict[str, Any]],
    thumb_size: int = 384,
) -> dict[str, Any]:
    """Save individual full-res PNGs and a labeled horizontal comparison ``grid.png``."""
    case_dir = Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    hdr_h = 56
    ftr_h = 36
    gap = 6
    n_p = max(1, len(panels))
    canvas_w = n_p * thumb_size + (n_p + 1) * gap
    canvas_h = hdr_h + thumb_size + ftr_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    panel_meta: list[dict[str, Any]] = []
    for idx, p in enumerate(panels):
        arm = str(p["arm"])
        img = p["image"]
        if not isinstance(img, Image.Image):
            continue
        rgb = img.convert("RGB")
        png_path = case_dir / f"{_slug(arm)}.png"
        rgb.save(png_path)
        thumb = rgb.resize((thumb_size, thumb_size), Image.Resampling.BICUBIC)
        x0 = gap + idx * (thumb_size + gap)
        canvas.paste(thumb, (x0, hdr_h))

        lp = p.get("lpips")
        ps = p.get("psnr")
        spd = float(p.get("e2e_speedup", 1.0))
        lp_txt = "Exact" if (ps is not None and float(ps) >= 998.0) else ("-" if lp is None else f"LPIPS={float(lp):.4f}")
        ps_txt = "Exact" if (ps is not None and float(ps) >= 998.0) else ("-" if ps is None else f"PSNR={float(ps):.2f}")
        draw.text((x0 + 4, 4), arm[:28], fill=(15, 23, 42), font=font)
        draw.text((x0 + 4, 21), f"{lp_txt}  {ps_txt}", fill=(51, 65, 85), font=font)
        draw.text((x0 + 4, 38), f"E2E Spd={spd:.3f}x", fill=(21, 94, 117), font=font)
        panel_meta.append(
            {
                "arm": arm,
                "png_path": str(png_path),
                "lpips": None if lp is None else round(float(lp), 4),
                "psnr": None if ps is None else round(float(ps), 3),
                "e2e_speedup": round(spd, 4),
            }
        )

    short_prompt = (prompt[:140] + "...") if len(prompt) > 143 else prompt
    draw.text((gap, hdr_h + thumb_size + 10), f"{case_id} | {short_prompt}", fill=(30, 41, 59), font=font)
    grid_path = case_dir / "grid.png"
    canvas.save(grid_path)
    return {
        "case_id": case_id,
        "prompt": prompt,
        "grid_path": str(grid_path),
        "panels": panel_meta,
    }


def _make_row(
    *,
    model_lbl: str,
    case: dict[str, Any],
    eval_id: str,
    seed: int,
    arm: str,
    nat_im: Image.Image,
    nat_tot: float,
    nat_den: float,
    cand_im: Image.Image,
    cand_st: dict[str, Any],
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    nat_ct: float | None = None,
    nat_ci: list[float] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    qm = compute_full_quality_metrics(
        nat_im,
        cand_im,
        prompt=str(extra.get("prompt", "")) if (extra and "prompt" in extra) else None,
        ref_images=extra.get("_ref_imgs") if extra else None,
        lpips_metric=lpips_m,
        clip_metric=clip_m,
        cached_native_clip_t=nat_ct,
        cached_native_ref_sims=nat_ci,
    )
    dec = cand_st.get("online_decision") or {}
    tim = cand_st.get("timings") or {}
    tot_s = float(tim.get("total_request_s", 0.0))
    den_s = float(tim.get("denoise_s", 0.0))
    row: dict[str, Any] = {
        "model": model_lbl,
        "eval_id": eval_id,
        "case_id": str(case["id"]),
        "category": str(case.get("task_type", "")),
        "k_refs": int(case.get("reference_count", len(case.get("images", [])))),
        "seed": int(seed),
        "arm": arm,
        "reuse_refs": list(dec.get("reuse_refs", [])) if dec else [],
        "fallback_mode": str(dec.get("fallback_mode", "full_fresh" if arm.endswith("Native") else "none")),
        "mse": float(qm["mse"]),
        "psnr": round(float(qm["psnr"]), 3),
        "exact_match": bool(qm["exact_rgb_match"]),
        "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
        "delta_clip_t": qm.get("delta_clip_t"),
        "delta_mean_ref_clip_i": qm.get("delta_mean_ref_clip_i"),
        "mac_speedup": round(float(cand_st.get("theoretical_macs_speedup", 1.0)), 4),
        "denoise_s": round(den_s, 4),
        "denoise_speedup": round(nat_den / max(1e-6, den_s), 4),
        "total_request_s": round(tot_s, 4),
        "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
        "h2d_mib": round(float(cand_st.get("h2d_bytes", 0)) / (1024.0**2), 2),
        "peak_vram_mib": round(float(cand_st.get("peak_vram_mib", 0.0)), 1),
    }
    if dec:
        row["total_probe_ms"] = round(float(dec.get("total_probe_ms", 0.0)), 3)
        row["sensitive_ref"] = int(dec.get("sensitive_ref", 0))
    if cand_st.get("cachedit_stats"):
        row["cachedit_skip_rate"] = cand_st["cachedit_stats"].get("skip_rate")
    if extra:
        for k, v in extra.items():
            if not k.startswith("_") and k != "prompt":
                row[k] = v
    return row


def _aggregate_grouped(
    rows: list[dict[str, Any]],
    group_keys: tuple[str, ...],
    *,
    model_lbl: str,
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in rows:
        gk = tuple(r.get(k) for k in group_keys)
        groups.setdefault(gk, []).append(r)

    out: list[dict[str, Any]] = []
    for gk, items in groups.items():
        lp_c: dict[str, list[float]] = {}
        sp_c: dict[str, list[float]] = {}
        macs = [float(x.get("mac_speedup", 1.0)) for x in items]
        fbs = sum(1 for x in items if x.get("fallback_mode") in ("late25", "full_fresh"))
        lps = [float(x["lpips"]) for x in items if x.get("lpips") is not None]
        mses = [float(x["mse"]) for x in items if x.get("mse") is not None]
        psnrs = [float(x["psnr"]) for x in items if x.get("psnr") is not None]
        p_info = summarize_psnr_mse(psnrs, mse_values=(mses if len(mses) == len(psnrs) else None))
        for x in items:
            cid = str(x.get("case_id", x.get("eval_id", "")))
            if x.get("lpips") is not None:
                lp_c.setdefault(cid, []).append(float(x["lpips"]))
            sp_c.setdefault(cid, []).append(float(x.get("e2e_speedup", 1.0)))
        entry: dict[str, Any] = {"model": model_lbl}
        for k, v in zip(group_keys, gk):
            entry[k] = v
        entry.update(
            {
                "n": len(items),
                "mse_psnr": p_info["mse_psnr"],
                "finite_psnr": p_info["finite_psnr"],
                "exact_match_rate": p_info["exact_match_rate"],
                "lpips_ci": cluster_bootstrap_ci(lp_c),
                "lpips_pass_05": f"{sum(1 for v in lps if v <= 0.05)}/{len(lps)}" if lps else "—",
                "mac_speedup_mean": round(float(statistics.mean(macs)), 4),
                "e2e_speedup_ci": cluster_bootstrap_ci(sp_c),
                "fallback_pct": round(100.0 * fbs / max(1, len(items)), 1),
            }
        )
        out.append(entry)
    return out


def _aggregate_multiseed(rows: list[dict[str, Any]], *, model_lbl: str) -> list[dict[str, Any]]:
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(str(r["arm"]), []).append(r)

    out: list[dict[str, Any]] = []
    for arm, items in by_arm.items():
        lps = [float(x["lpips"]) for x in items if x.get("lpips") is not None]
        spds = [float(x["e2e_speedup"]) for x in items]
        macs = [float(x["mac_speedup"]) for x in items]
        fbs = [1.0 if x.get("fallback_mode") in ("late25", "full_fresh") else 0.0 for x in items]
        by_case: dict[str, list[tuple[tuple[int, ...], str]]] = {}
        for x in items:
            sig = (tuple(sorted(int(v) for v in x.get("reuse_refs", []))), str(x.get("fallback_mode", "none")))
            by_case.setdefault(str(x["case_id"]), []).append(sig)
        agrees: list[float] = []
        for sigs in by_case.values():
            if not sigs:
                continue
            top_cnt = Counter(sigs).most_common(1)[0][1]
            agrees.append(top_cnt / float(len(sigs)))
        out.append(
            {
                "model": model_lbl,
                "arm": arm,
                "n": len(items),
                "n_cases": len(by_case),
                "n_seeds": len({int(x["seed"]) for x in items}),
                "lpips_mean": round(float(statistics.mean(lps)), 4) if lps else None,
                "lpips_std": round(float(statistics.pstdev(lps)), 4) if len(lps) > 1 else 0.0,
                "e2e_speedup_mean": round(float(statistics.mean(spds)), 4),
                "e2e_speedup_std": round(float(statistics.pstdev(spds)), 4) if len(spds) > 1 else 0.0,
                "mac_speedup_mean": round(float(statistics.mean(macs)), 4),
                "fallback_pct": round(100.0 * float(statistics.mean(fbs)), 1),
                "decision_agreement_rate": round(float(statistics.mean(agrees)), 4) if agrees else None,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Shard H7O_audit: OmniGen2 H0-Parity Audit
# ---------------------------------------------------------------------------


def _audit_omnigen2_at_res(
    bundle: Any,
    case: dict[str, Any],
    *,
    resolution: int,
    n_steps: int,
    cross_cfg: OnlineSelectorConfig,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> dict[str, Any]:
    rt = PerRefOmniGen2SCARuntime(bundle, height=resolution, width=resolution)
    lay = _step_layout(n_steps, rt.n_layers)
    imgs, hashes, _, _ = resize_case_images(case, resolution=resolution)
    p1 = str(case["p1_prompt"])
    s1 = str(case["s1_prompt"])
    k_refs = len(imgs)

    warmup_omnigen2_runtime(rt, case, num_inference_steps=n_steps)
    nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)
    late50_sched = build_omnigen2_schedule("Cross-SameStep-Late50", k_refs, steps=n_steps)

    fe = OmniGen2ZeroDriftFrontendCache()
    _, bf16_bank, cap_st = rt.generate(
        imgs,
        p1,
        image_hashes=hashes,
        schedule=nat_sched,
        num_inference_steps=n_steps,
        capture_cross_calls=lay["late50_calls"],
        capture_dtype="bf16",
        packed_int8=False,
        frontend_cache=fe,
        use_c1_cache=True,
        use_c2_vit_cache=True,
        populate_frontend_cache=True,
        seed=0,
        capture_sketch_step=lay["probe_step"],
        capture_sketch_layers=lay["probe_layers"],
    )
    sk_bank = cap_st["sketch_bank"]
    assert bf16_bank is not None and sk_bank is not None

    i8_paged = bf16_bank.to_int8_copy(group_size=OMNIGEN2_GROUP_SIZE, pin_memory=False, packed=False)
    i8_pinned = bf16_bank.to_int8_copy(group_size=OMNIGEN2_GROUP_SIZE, pin_memory=True, packed=False)
    i8_packed = bf16_bank.to_int8_copy(group_size=OMNIGEN2_GROUP_SIZE, pin_memory=True, packed=True)

    # Audit 1: Fair Timing + Hook / GPU Probe Overhead
    nat_img, _, nat_uninst_st = rt.generate(
        imgs,
        s1,
        image_hashes=hashes,
        schedule=nat_sched,
        num_inference_steps=n_steps,
        frontend_cache=fe,
        use_c1_cache=True,
        use_c2_vit_cache=True,
        seed=1,
        uninstrumented=True,
    )
    assert nat_img is not None
    uninst_den = float(nat_uninst_st["timings"]["denoise_s"])
    uninst_tot = float(nat_uninst_st["timings"]["total_request_s"])
    clean_cuda(dev)

    _, _, hook_st = rt.generate(
        imgs,
        s1,
        image_hashes=hashes,
        schedule=nat_sched,
        num_inference_steps=n_steps,
        frontend_cache=fe,
        use_c1_cache=True,
        use_c2_vit_cache=True,
        seed=1,
        uninstrumented=False,
    )
    clean_cuda(dev)

    probe_only_cfg = OnlineSelectorConfig(
        model="omnigen2",
        mode="cross",
        probe_step=lay["probe_step"],
        probe_layers=lay["probe_layers"],
        pool_stride=4,
        tau_reuse=-1.0,
        tau_fallback=-1.0,
        qwen_fallback_mode="fresh",
        reuse_start_cross=lay["reuse_start_cross"],
        within_anchor_step=lay["within_anchor_step"],
    )
    obs_pr = make_gpu_observer(probe_only_cfg, [sk_bank], k_refs, dev)
    _, _, gpu_pr_st = rt.generate(
        imgs,
        s1,
        image_hashes=hashes,
        schedule=nat_sched,
        num_inference_steps=n_steps,
        frontend_cache=fe,
        use_c1_cache=True,
        use_c2_vit_cache=True,
        seed=1,
        online_observer=obs_pr,
        cross_bank=i8_packed,
    )
    clean_cuda(dev)

    _, _, res_st = rt.generate(
        imgs,
        s1,
        image_hashes=hashes,
        schedule=late50_sched,
        num_inference_steps=n_steps,
        supply_mode="resident",
        cross_bank=bf16_bank,
        packed_int8=False,
        frontend_cache=fe,
        use_c1_cache=True,
        use_c2_vit_cache=True,
        seed=1,
    )
    clean_cuda(dev)
    res_preload_s = float(res_st["timings"].get("resident_preload_s", 0.0))

    audit1_rows = [
        {
            "model": "omnigen2",
            "resolution": int(resolution),
            "arm": "Native-Uninstrumented",
            "denoise_s": round(uninst_den, 4),
            "total_request_s": round(uninst_tot, 4),
            "resident_preload_s": 0.0,
            "total_with_preload_s": round(uninst_tot, 4),
            "overhead_vs_uninst_ms": 0.0,
            "probe_breakdown_ms": None,
        },
        {
            "model": "omnigen2",
            "resolution": int(resolution),
            "arm": "Native-Hooked",
            "denoise_s": round(float(hook_st["timings"]["denoise_s"]), 4),
            "total_request_s": round(float(hook_st["timings"]["total_request_s"]), 4),
            "resident_preload_s": 0.0,
            "total_with_preload_s": round(float(hook_st["timings"]["total_request_s"]), 4),
            "overhead_vs_uninst_ms": round(1000.0 * (float(hook_st["timings"]["denoise_s"]) - uninst_den), 2),
            "probe_breakdown_ms": None,
        },
        {
            "model": "omnigen2",
            "resolution": int(resolution),
            "arm": "Online-GPUProbe",
            "denoise_s": round(float(gpu_pr_st["timings"]["denoise_s"]), 4),
            "total_request_s": round(float(gpu_pr_st["timings"]["total_request_s"]), 4),
            "resident_preload_s": 0.0,
            "total_with_preload_s": round(float(gpu_pr_st["timings"]["total_request_s"]), 4),
            "overhead_vs_uninst_ms": round(1000.0 * (float(gpu_pr_st["timings"]["denoise_s"]) - uninst_den), 2),
            "probe_breakdown_ms": gpu_pr_st.get("online_decision"),
        },
        {
            "model": "omnigen2",
            "resolution": int(resolution),
            "arm": "Resident-BF16",
            "denoise_s": round(float(res_st["timings"]["denoise_s"]), 4),
            "total_request_s": round(float(res_st["timings"]["total_request_s"]), 4),
            "resident_preload_s": round(res_preload_s, 4),
            "total_with_preload_s": round(float(res_st["timings"]["total_request_s"]), 4),
            "denoise_plus_preload_s": round(float(res_st["timings"]["denoise_s"]) + res_preload_s, 4),
            "overhead_vs_uninst_ms": round(1000.0 * (float(res_st["timings"]["denoise_s"]) - uninst_den), 2),
            "probe_breakdown_ms": None,
        },
    ]

    # Audit 2: Async BF16 & INT8 Transfer Variants
    audit2_rows: list[dict[str, Any]] = []
    for arm_lbl, sup_mode, bk_obj, is_packed in (
        ("Async-H2D-BF16", "async_h2d_bf16", bf16_bank, False),
        ("Async-H2D-INT8-Unpacked-Paged", "async_h2d_int8", i8_paged, False),
        ("Async-H2D-INT8-Unpacked-Pinned", "async_h2d_int8", i8_pinned, False),
        ("Async-H2D-INT8-Packed-SingleDMA", "async_h2d_int8", i8_packed, True),
    ):
        cand_img, _, st_i = rt.generate(
            imgs,
            s1,
            image_hashes=hashes,
            schedule=late50_sched,
            num_inference_steps=n_steps,
            supply_mode=sup_mode,  # type: ignore[arg-type]
            cross_bank=bk_obj,
            packed_int8=is_packed,
            frontend_cache=fe,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            seed=1,
        )
        assert cand_img is not None
        qm = compute_image_metrics(nat_img, cand_img, lpips_metric=lpips_m, clip_metric=clip_m)
        rp = st_i.get("ring_profile") or {}
        audit2_rows.append(
            {
                "model": "omnigen2",
                "resolution": int(resolution),
                "arm": arm_lbl,
                "bank_mib": round(float(bk_obj.nbytes) / (1024.0**2), 2),
                "denoise_s": round(float(st_i["timings"]["denoise_s"]), 4),
                "total_request_s": round(float(st_i["timings"]["total_request_s"]), 4),
                "h2d_mib": round(float(st_i["h2d_bytes"]) / (1024.0**2), 2),
                "n_dma_calls": int(rp.get("n_dma_calls", 0)),
                "n_cpu_stage_fallbacks": int(rp.get("n_cpu_stage_fallbacks", 0)),
                "cpu_stage_ms": round(1000.0 * float(rp.get("cpu_stage_s", 0.0)), 2),
                "dma_launch_ms": round(1000.0 * float(rp.get("dma_launch_s", 0.0)), 2),
                "wait_event_ms": round(1000.0 * float(rp.get("wait_event_s", 0.0)), 2),
                "psnr_to_native": round(float(qm["psnr"]), 3),
                "lpips_to_native": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
            }
        )
        clean_cuda(dev)

    # Audit 3: Live Single-Pass vs Static Schedule Exact-Match Parity
    live_obs = make_gpu_observer(cross_cfg, [sk_bank], k_refs, dev)
    live_img, _, live_st = rt.generate(
        imgs,
        s1,
        image_hashes=hashes,
        schedule=nat_sched,
        num_inference_steps=n_steps,
        supply_mode="async_h2d_int8",
        cross_bank=i8_packed,
        packed_int8=True,
        frontend_cache=fe,
        use_c1_cache=True,
        use_c2_vit_cache=True,
        seed=1,
        online_observer=live_obs,
    )
    assert live_img is not None
    dec = live_st["online_decision"] or {}
    if dec.get("fallback_mode") == "none":
        static_sched = _build_selective_omnigen2_schedule(
            "Static-ExactMatch", k_refs, dec.get("reuse_refs", []), steps=n_steps, start_step=int(cross_cfg.reuse_start_cross), mode="cross"
        )
    elif dec.get("fallback_mode") == "late25":
        static_sched = build_omnigen2_schedule("Cross-SameStep-Late25", k_refs, steps=n_steps)
    else:
        static_sched = nat_sched
    stat_img, _, _ = rt.generate(
        imgs,
        s1,
        image_hashes=hashes,
        schedule=static_sched,
        num_inference_steps=n_steps,
        supply_mode="async_h2d_int8",
        cross_bank=i8_packed,
        packed_int8=True,
        frontend_cache=fe,
        use_c1_cache=True,
        use_c2_vit_cache=True,
        seed=1,
    )
    assert stat_img is not None
    par_qm = compute_image_metrics(live_img, stat_img, lpips_metric=lpips_m)
    audit3_row = {
        "model": "omnigen2",
        "resolution": int(resolution),
        "case_id": str(case["id"]),
        "reuse_refs": list(dec.get("reuse_refs", [])),
        "fresh_refs": list(dec.get("fresh_refs", [])),
        "fallback_mode": str(dec.get("fallback_mode", "full_fresh")),
        "total_probe_ms": round(float(dec.get("total_probe_ms", 0.0)), 3),
        "psnr_live_vs_static": round(float(par_qm["psnr"]), 3),
        "lpips_live_vs_static": None if par_qm["lpips"] is None else round(float(par_qm["lpips"]), 5),
        "exact_rgb_match": bool(par_qm["exact_rgb_match"]),
        "passed": bool(par_qm["exact_rgb_match"] or float(par_qm["psnr"]) >= 50.0),
    }

    bf16_bank.clear()
    i8_paged.clear()
    i8_pinned.clear()
    i8_packed.clear()
    sk_bank.clear()
    clean_cuda(dev)
    return {"audit1_fair_timing": audit1_rows, "audit2_int8_transfer": audit2_rows, "audit3_online_parity": audit3_row}


def _run_h7o_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H7O_audit"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        omnigen2_override=cfg.get("omnigen2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    if bool(cfg.get("skip_omnigen2", False)):
        return skipped_by_flag_result(shard_id, "omnigen2 skipped by flag", out_dir, env_info)
    model_path = find_omnigen2_model(cfg.get("omnigen2_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "Missing OmniGen2 weights", out_dir, env_info)

    dev6 = {c["id"]: c for c in load_multiref_bundle("multiref_dev6")["cases"]}
    sample_case = dev6.get("dev_mo2", next(iter(dev6.values())))
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    audit1_all: list[dict[str, Any]] = []
    audit2_all: list[dict[str, Any]] = []
    audit3_all: list[dict[str, Any]] = []
    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        bundle, load_info = load_omnigen2_pipeline(str(model_path), device=lease.torch_device)
        n_l = len(bundle.transformer.layers)
        cal = _load_omnigen2_cal(cfg, out_dir, mode=mode, n_layers=n_l)
        cross_cfg = _default_cfg_from_cal(cal, n_l)["cross_cfg"]
        n_steps = 10 if mode == "smoke" else OMNIGEN2_NUM_STEPS
        res_list = [512] if mode == "smoke" else [512, 1024]
        for res in res_list:
            out_r = _audit_omnigen2_at_res(
                bundle,
                sample_case,
                resolution=res,
                n_steps=n_steps,
                cross_cfg=cross_cfg,
                lpips_m=lpips_m,
                clip_m=clip_m,
                dev=dev,
            )
            audit1_all.extend(out_r["audit1_fair_timing"])
            audit2_all.extend(out_r["audit2_int8_transfer"])
            audit3_all.append(out_r["audit3_online_parity"])
        del bundle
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
        "env": env_info,
        "load_info": load_info,
        "audit1_fair_timing": audit1_all,
        "audit2_int8_transfer": audit2_all,
        "audit3_online_parity": audit3_all,
    }
    md = [
        f"# {shard_id}: OmniGen2 Fair Timing Audit, Packed Single-DMA INT8 & Online Parity",
        "",
        f"- **Mode**: `{mode}` | **GPU**: `{gpu_idx}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "| Res | Arm | Denoise(s) | Total(s) | Preload(s) | Overhead(ms) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in audit1_all:
        md.append(
            f"| {r['resolution']} | {r['arm']} | {r['denoise_s']:.4f} | {r['total_request_s']:.4f} | "
            f"{r['resident_preload_s']:.4f} | {r['overhead_vs_uninst_ms']:.2f} |"
        )
    md.extend(["", "| Res | Transfer Arm | Bank(MiB) | Denoise(s) | H2D(MiB) | DMAs | Wait(ms) | LPIPS |", "|---:|---|---:|---:|---:|---:|---:|---:|"])
    for r in audit2_all:
        lp = "-" if r["lpips_to_native"] is None else f"{r['lpips_to_native']:.4f}"
        md.append(
            f"| {r['resolution']} | {r['arm']} | {r['bank_mib']:.2f} | {r['denoise_s']:.4f} | {r['h2d_mib']:.2f} | "
            f"{r['n_dma_calls']} | {r['wait_event_ms']:.2f} | {lp} |"
        )
    md.extend(["", "| Res | Reuse | FB | Probe(ms) | PSNR Live/Static | Exact | Passed |", "|---:|---|---|---:|---:|---|---|"])
    for r in audit3_all:
        md.append(
            f"| {r['resolution']} | {r['reuse_refs']} | {r['fallback_mode']} | {r['total_probe_ms']:.2f} | "
            f"{r['psnr_live_vs_static']:.3f} | {r['exact_rgb_match']} | {r['passed']} |"
        )
    write_shard_outputs(out_dir, payload, "\n".join(md))
    return payload


# ---------------------------------------------------------------------------
# Shard H7O_lifecycle: OmniGen2 H2-Parity Dynamic Lifecycle
# ---------------------------------------------------------------------------


def _run_s12_session_omnigen2(
    rt: PerRefOmniGen2SCARuntime,
    case: dict[str, Any],
    *,
    n_steps: int,
    n_rounds: int,
    cross_cfg: OnlineSelectorConfig,
    within_cfg: OnlineSelectorConfig,
    arms: list[str],
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    lay = _step_layout(n_steps, rt.n_layers)
    imgs, hashes, _, _ = resize_case_images(case, resolution=rt.height)
    k_refs = len(imgs)
    prompts = synthesize_r5_prompts(case)[:n_rounds]
    nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)

    nat_imgs: list[Image.Image] = []
    nat_times: list[float] = []
    nat_ct: list[float | None] = []
    nat_ci: list[list[float] | None] = []
    for r_idx, pr in enumerate(prompts):
        im_n, _, st_n = rt.generate(
            imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps, seed=r_idx, uninstrumented=True
        )
        assert im_n is not None
        nat_imgs.append(im_n)
        nat_times.append(float(st_n["timings"]["total_request_s"]))
        nat_ct.append(clip_m.text_image_sim(im_n, pr) if clip_m.available else None)
        nat_ci.append(clip_m.per_ref_subject_sims(im_n, imgs) if clip_m.available else None)
        clean_cuda(dev)

    fe = OmniGen2ZeroDriftFrontendCache()
    _, bank0, r0_st = rt.generate(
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
    sk0 = r0_st["sketch_bank"]
    r0_cap_t = float(r0_st["timings"]["total_request_s"])
    assert bank0 is not None and sk0 is not None
    bank_mib = float(bank0.nbytes) / (1024.0**2)
    clean_cuda(dev)

    rows: list[dict[str, Any]] = []
    cum_nat = float(sum(nat_times))
    for arm in arms:
        if arm == "Native":
            rows.append(
                {
                    "model": "omnigen2",
                    "case_id": case["id"],
                    "resolution": rt.height,
                    "k_refs": k_refs,
                    "rounds": n_rounds,
                    "arm": "Native",
                    "bank_mib": 0.0,
                    "cum_total_s": round(cum_nat, 3),
                    "amortized_speedup": 1.0,
                    "break_even_round": None,
                    "mean_lpips": 0.0,
                    "worst_lpips": 0.0,
                    "mean_delta_clip_t": 0.0,
                    "mean_delta_clip_i": 0.0,
                    "fallback_rate": 0.0,
                }
            )
            continue

        arm_times: list[float] = []
        lps: list[float] = []
        d_clipt: list[float] = []
        d_clipi: list[float] = []
        fb_cnt = 0

        if arm == "Strong-Within-PerRef":
            for r_idx, pr in enumerate(prompts):
                w_sk = GpuSketchBank(probe_step=0, probe_layers=within_cfg.probe_layers, pool_stride=within_cfg.pool_stride, n_refs=k_refs)
                obs_w = make_gpu_observer(within_cfg, [w_sk], k_refs, dev)
                im, _, st = rt.generate(
                    imgs,
                    pr,
                    image_hashes=hashes,
                    schedule=nat_sched,
                    num_inference_steps=n_steps,
                    supply_mode="native",
                    capture_sketch_step=0,
                    capture_sketch_layers=within_cfg.probe_layers,
                    online_observer=obs_w,
                    seed=r_idx,
                )
                assert im is not None
                arm_times.append(float(st["timings"]["total_request_s"]))
                dec = st.get("online_decision") or {}
                if dec.get("fallback_mode") in ("late25", "full_fresh"):
                    fb_cnt += 1
                qm = compute_full_quality_metrics(
                    nat_imgs[r_idx], im, prompt=pr, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m, cached_native_clip_t=nat_ct[r_idx], cached_native_ref_sims=nat_ci[r_idx]
                )
                if qm["lpips"] is not None:
                    lps.append(float(qm["lpips"]))
                if qm["delta_clip_t"] is not None:
                    d_clipt.append(float(qm["delta_clip_t"]))
                if qm["delta_mean_ref_clip_i"] is not None:
                    d_clipi.append(float(qm["delta_mean_ref_clip_i"]))
                w_sk.clear()
                clean_cuda(dev)
        else:
            arm_times.append(r0_cap_t)
            for r_idx in range(1, n_rounds):
                pr = prompts[r_idx]
                if arm == "Cross-Fixed-Safe":
                    im, _, st = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=build_omnigen2_schedule("Cross-SameStep-Late25", k_refs, steps=n_steps),
                        num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=r_idx,
                    )
                elif arm == "Cross-WholeBundle":
                    im, _, st = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=build_omnigen2_schedule("Cross-SameStep-Late50", k_refs, steps=n_steps),
                        num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=r_idx,
                    )
                elif arm == "Online-PerRef-Sync":
                    obs_s = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
                    im, _, st = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                        supply_mode="sync_h2d_bf16", cross_bank=bank0, packed_int8=False,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs_s, seed=r_idx,
                    )
                else:  # Online-PerRef-Async-Packed
                    obs_a = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
                    im, _, st = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                        supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs_a, seed=r_idx,
                    )
                assert im is not None
                arm_times.append(float(st["timings"]["total_request_s"]))
                dec = st.get("online_decision") or {}
                if dec.get("fallback_mode") in ("late25", "full_fresh"):
                    fb_cnt += 1
                qm = compute_full_quality_metrics(
                    nat_imgs[r_idx], im, prompt=pr, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m, cached_native_clip_t=nat_ct[r_idx], cached_native_ref_sims=nat_ci[r_idx]
                )
                if qm["lpips"] is not None:
                    lps.append(float(qm["lpips"]))
                if qm["delta_clip_t"] is not None:
                    d_clipt.append(float(qm["delta_clip_t"]))
                if qm["delta_mean_ref_clip_i"] is not None:
                    d_clipi.append(float(qm["delta_mean_ref_clip_i"]))
                clean_cuda(dev)

        cum_arm = float(sum(arm_times))
        rows.append(
            {
                "model": "omnigen2",
                "case_id": case["id"],
                "resolution": rt.height,
                "k_refs": k_refs,
                "rounds": n_rounds,
                "arm": arm,
                "bank_mib": 0.0 if arm == "Strong-Within-PerRef" else round(bank_mib, 2),
                "cum_total_s": round(cum_arm, 3),
                "amortized_speedup": round(cum_nat / max(1e-6, cum_arm), 4),
                "break_even_round": _compute_break_even(arm_times, nat_times),
                "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
                "worst_lpips": round(float(max(lps)), 4) if lps else None,
                "mean_delta_clip_t": round(float(statistics.mean(d_clipt)), 4) if d_clipt else None,
                "mean_delta_clip_i": round(float(statistics.mean(d_clipi)), 4) if d_clipi else None,
                "fallback_rate": round(fb_cnt / max(1, (n_rounds if arm == "Strong-Within-PerRef" else n_rounds - 1)), 3),
            }
        )

    bank0.clear()
    sk0.clear()
    clean_cuda(dev)
    return rows


def _run_s3_s4_omnigen2(
    rt: PerRefOmniGen2SCARuntime,
    wf: dict[str, Any],
    cross_cfg: OnlineSelectorConfig,
    *,
    n_steps: int,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lay = _step_layout(n_steps, rt.n_layers)
    swap_rows: list[dict[str, Any]] = []
    dyn_rows: list[dict[str, Any]] = []
    swap_pairs = wf["swap_pairs"][:1] if mode == "smoke" else wf["swap_pairs"]

    for sp in swap_pairs:
        k_refs = int(sp["k"])
        keys = ["A", "B", "C"][:k_refs]
        base_nodes = [sp[k] for k in keys]
        base_imgs = [n["variants"]["512"]["image"] for n in base_nodes]
        base_hashes = [n["variants"]["512"]["rgb_sha"] for n in base_nodes]

        fe_s = OmniGen2ZeroDriftFrontendCache()
        _, bank0, st0 = rt.generate(
            base_imgs, str(sp["prompt_round1"]), image_hashes=base_hashes,
            schedule=build_omnigen2_schedule("Native", k_refs, steps=n_steps), num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
            frontend_cache=fe_s, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
        )
        sk0 = st0["sketch_bank"]
        assert bank0 is not None and sk0 is not None

        for dir_lbl, sw_key, sw_idx, pr_key in (
            ("tail_swap", "C_prime" if k_refs == 3 else "B_prime", k_refs - 1, "tail_swap_prompt"),
            ("head_swap", "A_prime", 0, "head_swap_prompt"),
        ):
            sw_nodes = list(base_nodes)
            sw_nodes[sw_idx] = sp[sw_key]
            sw_imgs = [n["variants"]["512"]["image"] for n in sw_nodes]
            sw_hashes = [n["variants"]["512"]["rgb_sha"] for n in sw_nodes]
            old_img = base_nodes[sw_idx]["variants"]["512"]["image"]
            new_img = sp[sw_key]["variants"]["512"]["image"]
            prompt_s = str(sp[pr_key])

            nat_im, _, nat_st = rt.generate(
                sw_imgs, prompt_s, image_hashes=sw_hashes,
                schedule=build_omnigen2_schedule("Native", k_refs, steps=n_steps), num_inference_steps=n_steps, seed=1, uninstrumented=True,
            )
            assert nat_im is not None
            nat_tot = float(nat_st["timings"]["total_request_s"])
            clip_old_nat = clip_m(nat_im, old_img) if clip_m.available else None
            clip_new_nat = clip_m(nat_im, new_img) if clip_m.available else None

            unchanged = [k for k in range(k_refs) if k != sw_idx]
            unchanged_map = {k: k for k in unchanged}
            bank_swap = remap_kv_bank_refs(bank0, unchanged_map)
            sk_swap = remap_sketch_bank_refs(sk0, unchanged_map)
            wb_im, _, wb_st = rt.generate(
                sw_imgs, prompt_s, image_hashes=sw_hashes,
                schedule=_build_selective_omnigen2_schedule("Swap-WholeBundle", k_refs, unchanged, steps=n_steps, start_step=lay["reuse_start_cross"], mode="cross"),
                num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=bank_swap, packed_int8=True,
                frontend_cache=fe_s, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
            )
            obs_on = make_gpu_observer(cross_cfg, [sk_swap], k_refs, dev)
            on_im, _, on_st = rt.generate(
                sw_imgs, prompt_s, image_hashes=sw_hashes,
                schedule=build_omnigen2_schedule("Native", k_refs, steps=n_steps), num_inference_steps=n_steps,
                supply_mode="async_h2d_int8", cross_bank=bank_swap, packed_int8=True,
                frontend_cache=fe_s, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs_on, seed=1,
            )
            bank_swap.clear()
            sk_swap.clear()
            dec_o = on_st["online_decision"] or {}
            for arm_lbl, im_r, st_r, r_refs, fb in (
                ("Cross-WholeBundle", wb_im, wb_st, unchanged, "none"),
                ("Online-PerRef-Async-Packed", on_im, on_st, list(dec_o.get("reuse_refs", [])), str(dec_o.get("fallback_mode", "full_fresh"))),
            ):
                assert im_r is not None
                qm = compute_full_quality_metrics(nat_im, im_r, prompt=prompt_s, ref_images=sw_imgs, lpips_metric=lpips_m, clip_metric=clip_m)
                c_old = clip_m(im_r, old_img) if clip_m.available else None
                c_new = clip_m(im_r, new_img) if clip_m.available else None
                swap_rows.append(
                    {
                        "model": "omnigen2",
                        "swap_id": sp["swap_id"],
                        "k_refs": k_refs,
                        "direction": dir_lbl,
                        "arm": arm_lbl,
                        "reuse_refs": r_refs if fb == "none" else [],
                        "fallback_mode": fb,
                        "psnr": round(float(qm["psnr"]), 3),
                        "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                        "delta_clip_t": qm["delta_clip_t"],
                        "ghost_dclip": round(c_old - clip_old_nat, 4) if (c_old is not None and clip_old_nat is not None) else None,
                        "new_ref_dclip": round(c_new - clip_new_nat, 4) if (c_new is not None and clip_new_nat is not None) else None,
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_r["timings"]["total_request_s"])), 3),
                    }
                )
            clean_cuda(dev)
        bank0.clear()
        sk0.clear()
        clean_cuda(dev)

    # S4 Add-Ref & Drop-Ref on OmniGen2
    swap3 = next(sp for sp in wf["swap_pairs"] if int(sp["k"]) == 3)
    imgs_abc = [swap3[k]["variants"]["512"]["image"] for k in ("A", "B", "C")]
    shas_abc = [swap3[k]["variants"]["512"]["rgb_sha"] for k in ("A", "B", "C")]
    imgs_ab, shas_ab = imgs_abc[:2], shas_abc[:2]
    imgs_ac, shas_ac = [imgs_abc[0], imgs_abc[2]], [shas_abc[0], shas_abc[2]]

    fe_d = OmniGen2ZeroDriftFrontendCache()
    _, bank_ab, st_ab = rt.generate(
        imgs_ab, str(swap3["prompt_round1"]), image_hashes=shas_ab,
        schedule=build_omnigen2_schedule("Native", 2, steps=n_steps), num_inference_steps=n_steps,
        capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
        frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
        seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
    )
    sk_ab = st_ab["sketch_bank"]
    assert bank_ab is not None and sk_ab is not None
    nat_abc_im, _, nat_abc_st = rt.generate(
        imgs_abc, str(swap3["prompt_round2"]), image_hashes=shas_abc,
        schedule=build_omnigen2_schedule("Native", 3, steps=n_steps), num_inference_steps=n_steps, seed=1, uninstrumented=True,
    )
    assert nat_abc_im is not None
    wb_add_im, _, wb_add_st = rt.generate(
        imgs_abc, str(swap3["prompt_round2"]), image_hashes=shas_abc,
        schedule=_build_selective_omnigen2_schedule("S4-AddRef", 3, (0, 1), steps=n_steps, start_step=lay["reuse_start_cross"], mode="cross"),
        num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=bank_ab, packed_int8=True,
        frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
    )
    obs_add = make_gpu_observer(cross_cfg, [sk_ab], 3, dev)
    on_add_im, _, on_add_st = rt.generate(
        imgs_abc, str(swap3["prompt_round2"]), image_hashes=shas_abc,
        schedule=build_omnigen2_schedule("Native", 3, steps=n_steps), num_inference_steps=n_steps,
        supply_mode="async_h2d_int8", cross_bank=bank_ab, packed_int8=True,
        frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs_add, seed=1,
    )
    nat_abc_t = float(nat_abc_st["timings"]["total_request_s"])
    dec_add = on_add_st["online_decision"] or {}
    for arm_lbl, im_r, st_r, r_refs, fb in (
        ("Cross-WholeBundle", wb_add_im, wb_add_st, [0, 1], "none"),
        ("Online-PerRef-Async-Packed", on_add_im, on_add_st, list(dec_add.get("reuse_refs", [])), str(dec_add.get("fallback_mode", "full_fresh"))),
    ):
        assert im_r is not None
        qm = compute_full_quality_metrics(nat_abc_im, im_r, prompt=str(swap3["prompt_round2"]), ref_images=imgs_abc, lpips_metric=lpips_m, clip_metric=clip_m)
        dyn_rows.append(
            {
                "model": "omnigen2",
                "op": "add_ref_AB_to_ABC",
                "arm": arm_lbl,
                "reuse_refs": r_refs if fb == "none" else [],
                "fallback_mode": fb,
                "psnr": round(float(qm["psnr"]), 3),
                "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                "delta_clip_t": qm["delta_clip_t"],
                "ghost_b_dclip": None,
                "e2e_speedup": round(nat_abc_t / max(1e-6, float(st_r["timings"]["total_request_s"])), 3),
            }
        )
    bank_ab.clear()
    sk_ab.clear()
    clean_cuda(dev)

    _, bank_abc, st_abc = rt.generate(
        imgs_abc, str(swap3["prompt_round1"]), image_hashes=shas_abc,
        schedule=build_omnigen2_schedule("Native", 3, steps=n_steps), num_inference_steps=n_steps,
        capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
        frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
        seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
    )
    sk_abc = st_abc["sketch_bank"]
    assert bank_abc is not None and sk_abc is not None
    remap_ac = remap_kv_bank_refs(bank_abc, {0: 0, 2: 1})
    remap_sk = remap_sketch_bank_refs(sk_abc, {0: 0, 2: 1})
    nat_ac_im, _, nat_ac_st = rt.generate(
        imgs_ac, str(swap3["prompt_round2"]), image_hashes=shas_ac,
        schedule=build_omnigen2_schedule("Native", 2, steps=n_steps), num_inference_steps=n_steps, seed=1, uninstrumented=True,
    )
    assert nat_ac_im is not None
    wb_drop_im, _, wb_drop_st = rt.generate(
        imgs_ac, str(swap3["prompt_round2"]), image_hashes=shas_ac,
        schedule=build_omnigen2_schedule("Cross-SameStep-Late50", 2, steps=n_steps), num_inference_steps=n_steps,
        supply_mode="async_h2d_int8", cross_bank=remap_ac, packed_int8=True,
        frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
    )
    obs_drop = make_gpu_observer(cross_cfg, [remap_sk], 2, dev)
    on_drop_im, _, on_drop_st = rt.generate(
        imgs_ac, str(swap3["prompt_round2"]), image_hashes=shas_ac,
        schedule=build_omnigen2_schedule("Native", 2, steps=n_steps), num_inference_steps=n_steps,
        supply_mode="async_h2d_int8", cross_bank=remap_ac, packed_int8=True,
        frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs_drop, seed=1,
    )
    nat_ac_t = float(nat_ac_st["timings"]["total_request_s"])
    c_b_nat = clip_m(nat_ac_im, imgs_abc[1]) if clip_m.available else None
    dec_drop = on_drop_st["online_decision"] or {}
    for arm_lbl, im_r, st_r, r_refs, fb in (
        ("Cross-WholeBundle", wb_drop_im, wb_drop_st, [0, 1], "none"),
        ("Online-PerRef-Async-Packed", on_drop_im, on_drop_st, list(dec_drop.get("reuse_refs", [])), str(dec_drop.get("fallback_mode", "full_fresh"))),
    ):
        assert im_r is not None
        qm = compute_full_quality_metrics(nat_ac_im, im_r, prompt=str(swap3["prompt_round2"]), ref_images=imgs_ac, lpips_metric=lpips_m, clip_metric=clip_m)
        c_b = clip_m(im_r, imgs_abc[1]) if clip_m.available else None
        dyn_rows.append(
            {
                "model": "omnigen2",
                "op": "drop_ref_ABC_to_AC_remapped",
                "arm": arm_lbl,
                "reuse_refs": r_refs if fb == "none" else [],
                "fallback_mode": fb,
                "psnr": round(float(qm["psnr"]), 3),
                "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                "delta_clip_t": qm["delta_clip_t"],
                "ghost_b_dclip": round(c_b - c_b_nat, 4) if (c_b is not None and c_b_nat is not None) else None,
                "e2e_speedup": round(nat_ac_t / max(1e-6, float(st_r["timings"]["total_request_s"])), 3),
            }
        )
    bank_abc.clear()
    remap_ac.clear()
    sk_abc.clear()
    remap_sk.clear()
    clean_cuda(dev)
    return swap_rows, dyn_rows


def _run_r10_pool_omnigen2(
    rt: PerRefOmniGen2SCARuntime,
    cases: list[dict[str, Any]],
    cross_cfg: OnlineSelectorConfig,
    *,
    n_steps: int,
    n_rounds: int,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    lay = _step_layout(n_steps, rt.n_layers)
    rows: list[dict[str, Any]] = []
    half_r = n_rounds // 2
    for c in cases:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)
        prompts = _synthesize_r10_prompts(c, n_rounds)

        nat_imgs, nat_times = [], []
        for r_idx, pr in enumerate(prompts):
            im_n, _, st_n = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps, seed=r_idx, uninstrumented=True
            )
            assert im_n is not None
            nat_imgs.append(im_n)
            nat_times.append(float(st_n["timings"]["total_request_s"]))
            clean_cuda(dev)
        cum_nat = float(sum(nat_times))

        fe = OmniGen2ZeroDriftFrontendCache()
        _, bank0, st0 = rt.generate(
            imgs, prompts[0], image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
        )
        sk0, r0_t = st0["sketch_bank"], float(st0["timings"]["total_request_s"])
        assert bank0 is not None and sk0 is not None

        _, bank_mid, st_mid = rt.generate(
            imgs, prompts[half_r], image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=half_r, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
        )
        sk_mid, mid_t = st_mid["sketch_bank"], float(st_mid["timings"]["total_request_s"])
        assert bank_mid is not None and sk_mid is not None

        rows.append(
            {
                "model": "omnigen2",
                "case_id": c["id"],
                "rounds": n_rounds,
                "arm": "Native",
                "cum_total_s": round(cum_nat, 3),
                "amortized_speedup": 1.0,
                "mean_lpips": 0.0,
                "worst_lpips": 0.0,
                "anchor_promotions": 0,
                "round_lpips": [0.0] * n_rounds,
            }
        )

        for arm_lbl, refresh_mid in (("Fixed-Round0-CleanAnchor", False), ("Periodic-Refresh-5", True)):
            times = [r0_t]
            lps = [0.0]
            promotions = 0
            for r_idx in range(1, n_rounds):
                if refresh_mid and r_idx == half_r:
                    times.append(mid_t)
                    lps.append(0.0)
                    promotions += 1
                    continue
                use_b = bank_mid if (refresh_mid and r_idx > half_r) else bank0
                use_sk = sk_mid if (refresh_mid and r_idx > half_r) else sk0
                obs = make_gpu_observer(cross_cfg, [use_sk], k_refs, dev)
                im, _, st = rt.generate(
                    imgs, prompts[r_idx], image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                    supply_mode="async_h2d_int8", cross_bank=use_b, packed_int8=True,
                    frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs, seed=r_idx,
                )
                assert im is not None
                times.append(float(st["timings"]["total_request_s"]))
                lp = float(compute_full_quality_metrics(nat_imgs[r_idx], im, lpips_metric=lpips_m)["lpips"] or 0.0)
                lps.append(round(lp, 4))
                clean_cuda(dev)
            rows.append(
                {
                    "model": "omnigen2",
                    "case_id": c["id"],
                    "rounds": n_rounds,
                    "arm": arm_lbl,
                    "cum_total_s": round(float(sum(times)), 3),
                    "amortized_speedup": round(cum_nat / max(1e-6, float(sum(times))), 4),
                    "mean_lpips": round(float(statistics.mean(lps[1:])), 4),
                    "worst_lpips": round(float(max(lps[1:])), 4),
                    "anchor_promotions": promotions,
                    "round_lpips": lps,
                }
            )

        pool = CleanAnchorPool(max_anchors=3)
        pool.add_clean_anchor(bank0, sk0, round_idx=0)
        times_p = [r0_t]
        lps_p = [0.0]
        promotions_p = 0
        for r_idx in range(1, n_rounds):
            anchor_banks = [e.bank for e in pool.entries]
            anchor_sketches = [e.sketch_bank for e in pool.entries]
            obs_p = make_gpu_observer(cross_cfg, anchor_sketches, k_refs, dev)
            im, bk_pr, st = rt.generate(
                imgs, prompts[r_idx], image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                supply_mode="async_h2d_int8", cross_bank=anchor_banks[0], packed_int8=True,
                capture_cross_calls=lay["late50_calls"], capture_dtype="int8",
                capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                online_observer=obs_p, online_anchor_banks=anchor_banks, seed=r_idx,
            )
            assert im is not None
            times_p.append(float(st["timings"]["total_request_s"]))
            dec_p = st["online_decision"] or {}
            sel_idx = int(dec_p.get("selected_anchor_idx", 0))
            if dec_p.get("fallback_mode") == "full_fresh" and bk_pr is not None and st.get("sketch_bank") is not None:
                pool.add_clean_anchor(bk_pr, st["sketch_bank"], round_idx=r_idx)
                promotions_p += 1
            else:
                if bk_pr is not None:
                    bk_pr.clear()
                if st.get("sketch_bank") is not None:
                    st["sketch_bank"].clear()
                pool.mark_hit(sel_idx, round_idx=r_idx)
            lp = float(compute_full_quality_metrics(nat_imgs[r_idx], im, lpips_metric=lpips_m)["lpips"] or 0.0)
            lps_p.append(round(lp, 4))
            clean_cuda(dev)

        rows.append(
            {
                "model": "omnigen2",
                "case_id": c["id"],
                "rounds": n_rounds,
                "arm": "Drift-Triggered-CleanAnchorPool",
                "cum_total_s": round(float(sum(times_p)), 3),
                "amortized_speedup": round(cum_nat / max(1e-6, float(sum(times_p))), 4),
                "mean_lpips": round(float(statistics.mean(lps_p[1:])), 4),
                "worst_lpips": round(float(max(lps_p[1:])), 4),
                "anchor_promotions": promotions_p,
                "pool_stats": pool.stats(),
                "round_lpips": lps_p,
            }
        )
        pool.clear()
        bank0.clear()
        sk0.clear()
        bank_mid.clear()
        sk_mid.clear()
        clean_cuda(dev)
    return rows


def _run_h7o_lifecycle(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H7O_lifecycle"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        omnigen2_override=cfg.get("omnigen2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    if bool(cfg.get("skip_omnigen2", False)):
        return skipped_by_flag_result(shard_id, "omnigen2 skipped by flag", out_dir, env_info)
    model_path = find_omnigen2_model(cfg.get("omnigen2_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "Missing OmniGen2 weights", out_dir, env_info)

    val_cases = load_multiref_bundle("multiref_holdout12")["cases"]
    wf = load_waterfall_bundle()
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    s12_arms_512 = ["Native", "Strong-Within-PerRef", "Cross-Fixed-Safe", "Cross-WholeBundle", "Online-PerRef-Sync", "Online-PerRef-Async-Packed"]
    s12_arms_1024 = ["Native", "Cross-WholeBundle", "Online-PerRef-Async-Packed"]
    s12_rows: list[dict[str, Any]] = []
    swap_rows: list[dict[str, Any]] = []
    dyn_rows: list[dict[str, Any]] = []
    r10_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        bundle, load_info = load_omnigen2_pipeline(str(model_path), device=lease.torch_device)
        n_l = len(bundle.transformer.layers)
        cal = _load_omnigen2_cal(cfg, out_dir, mode=mode, n_layers=n_l)
        pars = _default_cfg_from_cal(cal, n_l)
        cross_cfg: OnlineSelectorConfig = pars["cross_cfg"]
        within_cfg: OnlineSelectorConfig = pars["within_cfg"]
        n_steps = 10 if mode == "smoke" else OMNIGEN2_NUM_STEPS

        rt = PerRefOmniGen2SCARuntime(bundle, height=512, width=512)
        warmup_omnigen2_runtime(rt, val_cases[0], num_inference_steps=n_steps)
        sel_cases = _pick_diverse_val_cases(val_cases, 1 if mode == "smoke" else 3)
        n_r5 = 3 if mode == "smoke" else 5
        n_r10 = 6 if mode == "smoke" else 10
        for c in sel_cases:
            s12_rows.extend(
                _run_s12_session_omnigen2(
                    rt, c, n_steps=n_steps, n_rounds=n_r5, cross_cfg=cross_cfg, within_cfg=within_cfg,
                    arms=s12_arms_512, lpips_m=lpips_m, clip_m=clip_m, dev=dev,
                )
            )
        if mode == "formal":
            k2_case = next((c for c in sel_cases if int(c["reference_count"]) == 2), sel_cases[0])
            rt_1024 = PerRefOmniGen2SCARuntime(bundle, height=1024, width=1024)
            warmup_omnigen2_runtime(rt_1024, k2_case, num_inference_steps=n_steps)
            s12_rows.extend(
                _run_s12_session_omnigen2(
                    rt_1024, k2_case, n_steps=n_steps, n_rounds=5, cross_cfg=cross_cfg, within_cfg=within_cfg,
                    arms=s12_arms_1024, lpips_m=lpips_m, clip_m=clip_m, dev=dev,
                )
            )
            del rt_1024
        swap_rows, dyn_rows = _run_s3_s4_omnigen2(rt, wf, cross_cfg, n_steps=n_steps, mode=mode, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
        r10_cases = sel_cases[:1] if mode == "smoke" else sel_cases[:2]
        r10_rows = _run_r10_pool_omnigen2(rt, r10_cases, cross_cfg, n_steps=n_steps, n_rounds=n_r10, lpips_m=lpips_m, dev=dev)
        del bundle, rt
        clean_cuda(dev)

    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "model": "omnigen2",
        "load_info": load_info,
        "s12_sessions": s12_rows,
        "s3_swap": swap_rows,
        "s4_dynamic": dyn_rows,
        "r10_pool": r10_rows,
        "wall_seconds": round(wall_s, 2),
        "finished_at": utc_now(),
    }
    md = [
        f"# {shard_id}: OmniGen2 Unified Multi-Round Lifecycle (R=5 512/1024, S3, S4, R=10 Pool)",
        "",
        f"- **Mode**: `{mode}` | **GPU**: `{gpu_idx}` | **Wall(s)**: `{wall_s:.2f}`",
        f"- **Sessions**: `{len(s12_rows)}` | **S3 Swap**: `{len(swap_rows)}` | **S4 Dyn**: `{len(dyn_rows)}` | **R=10 Pool**: `{len(r10_rows)}`",
    ]
    write_shard_outputs(out_dir, payload, "\n".join(md))
    return payload


# ---------------------------------------------------------------------------
# Shards H7Q/H7F/H7O_ablation: Strictly Val12 Supplementary Ablation Suite
# ---------------------------------------------------------------------------


def _run_omnigen2_selector_scorecard_val12(
    rt: PerRefOmniGen2SCARuntime,
    val_cases: list[dict[str, Any]],
    *,
    n_steps: int,
    cross_cfg: OnlineSelectorConfig,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Val12 24-pt Oracle / Random / Fixed-Ref0 / Top-1 Sensitive-Ref scorecard closure for OmniGen2."""
    lay = _step_layout(n_steps, rt.n_layers)
    cases = val_cases[:2] if mode == "smoke" else val_cases
    prompt_keys = ["s1_prompt"] if mode == "smoke" else ["s1_prompt", "s2_prompt"]

    rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    for c_idx, c in enumerate(cases):
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)
        fe = OmniGen2ZeroDriftFrontendCache()
        _, cross_bank, cap_st = rt.generate(
            imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
        )
        cross_sk = cap_st["sketch_bank"]
        assert cross_bank is not None and cross_sk is not None

        for p_idx, pkey in enumerate(prompt_keys):
            prompt = str(c[pkey])
            eval_seed = 1 + p_idx
            eval_id = f"{c['id']}_p{p_idx + 1}"
            nat_im, _, nat_st = rt.generate(
                imgs, prompt, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps, seed=eval_seed, uninstrumented=True
            )
            assert nat_im is not None
            nat_tot = float(nat_st["timings"]["total_request_s"])
            nat_ct = clip_m.text_image_sim(nat_im, prompt) if clip_m.available else None
            nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

            def _rec(arm_name: str, im: Image.Image, st: dict[str, Any], *, reuse_refs: list[int], fb_mode: str = "none") -> dict[str, Any]:
                qm = compute_full_quality_metrics(
                    nat_im, im, prompt=prompt, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m, cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci
                )
                tot_s = float(st["timings"]["total_request_s"])
                r_obj = {
                    "eval_id": eval_id,
                    "case_id": c["id"],
                    "category": c.get("task_type", ""),
                    "k_refs": k_refs,
                    "prompt_key": pkey,
                    "seed": eval_seed,
                    "arm": arm_name,
                    "reuse_refs": list(reuse_refs),
                    "fallback_mode": fb_mode,
                    "psnr": round(float(qm["psnr"]), 3),
                    "mse": float(qm["mse"]),
                    "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                    "delta_clip_t": qm["delta_clip_t"],
                    "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                    "delta_min_ref_clip_i": qm["delta_min_ref_clip_i"],
                    "mac_speedup": round(float(st["theoretical_macs_speedup"]), 4),
                    "total_request_s": round(tot_s, 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
                }
                rows.append(r_obj)
                return r_obj

            _rec("Native", nat_im, nat_st, reuse_refs=[], fb_mode="full_fresh")

            wb_im, _, wb_st = rt.generate(
                imgs, prompt, image_hashes=hashes, schedule=build_omnigen2_schedule("Cross-SameStep-Late50", k_refs, steps=n_steps),
                num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=eval_seed,
            )
            assert wb_im is not None
            wb_row = _rec("Cross-WholeBundle", wb_im, wb_st, reuse_refs=list(range(k_refs)))

            fix0_reuse = tuple(range(1, k_refs))
            f0_im, _, f0_st = rt.generate(
                imgs, prompt, image_hashes=hashes,
                schedule=_build_selective_omnigen2_schedule("Fixed-Ref0", k_refs, fix0_reuse, steps=n_steps, start_step=lay["reuse_start_cross"], mode="cross"),
                num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=eval_seed,
            )
            assert f0_im is not None
            _rec("Fixed-Ref0", f0_im, f0_st, reuse_refs=list(fix0_reuse))

            obs_c = make_gpu_observer(cross_cfg, [cross_sk], k_refs, dev)
            on_im, _, on_st = rt.generate(
                imgs, prompt, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs_c, seed=eval_seed,
            )
            assert on_im is not None
            dec_c = on_st["online_decision"] or {}
            on_reuse = list(dec_c.get("reuse_refs", [])) if dec_c.get("fallback_mode") == "none" else []
            _rec("Online-PerRef", on_im, on_st, reuse_refs=on_reuse, fb_mode=str(dec_c.get("fallback_mode", "full_fresh")))

            rng = random.Random(1000 * c_idx + p_idx + 7)
            rand_n = len(on_reuse) if on_reuse else max(1, k_refs - 1)
            rand_sub = sorted(rng.sample(range(k_refs), min(k_refs, rand_n)))
            rnd_im, _, rnd_st = rt.generate(
                imgs, prompt, image_hashes=hashes,
                schedule=_build_selective_omnigen2_schedule("Random-PerRef", k_refs, rand_sub, steps=n_steps, start_step=lay["reuse_start_cross"], mode="cross"),
                num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=eval_seed,
            )
            assert rnd_im is not None
            _rec("Random-PerRef", rnd_im, rnd_st, reuse_refs=rand_sub)

            seen_cache: dict[tuple[int, ...], tuple[Image.Image, dict[str, Any]]] = {
                tuple(range(k_refs)): (wb_im, wb_st),
                fix0_reuse: (f0_im, f0_st),
                tuple(sorted(rand_sub)): (rnd_im, rnd_st),
            }
            if dec_c.get("fallback_mode") == "none":
                seen_cache[tuple(sorted(on_reuse))] = (on_im, on_st)

            l25_im, _, l25_st = rt.generate(
                imgs, prompt, image_hashes=hashes,
                schedule=build_omnigen2_schedule("Cross-SameStep-Late25", k_refs, steps=n_steps),
                num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=eval_seed,
            )
            assert l25_im is not None
            l25_lp = float(compute_image_metrics(nat_im, l25_im, lpips_metric=lpips_m)["lpips"] or 999.0)

            subsets: list[tuple[int, ...]] = [tuple(range(k_refs))] + [tuple(j for j in range(k_refs) if j != lk) for lk in range(k_refs)]
            leave1_lpips: dict[int, float] = {}
            best_sub = tuple(range(k_refs))
            best_pair: tuple[Image.Image, dict[str, Any]] = (wb_im, wb_st)
            best_fb = "none"
            best_lp = float(wb_row["lpips"] if wb_row["lpips"] is not None else 999.0)
            for sub in subsets:
                if sub in seen_cache:
                    im_s, st_s = seen_cache[sub]
                else:
                    im_s, _, st_s = rt.generate(
                        imgs, prompt, image_hashes=hashes,
                        schedule=_build_selective_omnigen2_schedule(f"Orc-{sub}", k_refs, sub, steps=n_steps, start_step=lay["reuse_start_cross"], mode="cross"),
                        num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=eval_seed,
                    )
                    assert im_s is not None
                    seen_cache[sub] = (im_s, st_s)
                lp_v = float(compute_image_metrics(nat_im, im_s, lpips_metric=lpips_m)["lpips"] or 999.0)
                if len(sub) == k_refs - 1:
                    miss_j = [j for j in range(k_refs) if j not in sub][0]
                    leave1_lpips[miss_j] = lp_v
                if lp_v < best_lp - 1e-4:
                    best_lp = lp_v
                    best_sub = sub
                    best_pair = (im_s, st_s)
                    best_fb = "none"
            if l25_lp < best_lp - 1e-4:
                best_lp = l25_lp
                best_sub = ()
                best_pair = (l25_im, l25_st)
                best_fb = "late25"
            if best_lp > 0.04:
                best_sub = ()
                best_pair = (nat_im, nat_st)
                best_fb = "full_fresh"
            _rec("Oracle-PerRef", best_pair[0], best_pair[1], reuse_refs=list(best_sub), fb_mode=best_fb)

            if len(leave1_lpips) >= 2:
                oracle_sens = min(leave1_lpips, key=lambda j: leave1_lpips[j])
                worst_other = max(leave1_lpips.values())
                eligible = (worst_other - leave1_lpips[oracle_sens]) >= 0.002
                oracle_rows.append(
                    {
                        "eval_id": eval_id,
                        "oracle_sensitive_ref": oracle_sens,
                        "online_sensitive_ref": int(dec_c.get("sensitive_ref", 0)),
                        "eligible_top1": bool(eligible),
                        "online_top1_match": bool(int(dec_c.get("sensitive_ref", -1)) == oracle_sens),
                    }
                )
            clean_cuda(dev)

        cross_bank.clear()
        cross_sk.clear()
        clean_cuda(dev)

    arm_sum, scorecard = _aggregate_val_arms(rows, oracle_rows)
    return rows, oracle_rows, arm_sum, scorecard


def _run_flux2_ablation(
    pipe: Any,
    val_cases: list[dict[str, Any]],
    cal: dict[str, Any],
    *,
    mode: str,
    grids_root: Path,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> dict[str, Any]:
    n_f_layers = len(pipe.transformer.transformer_blocks) + len(pipe.transformer.single_transformer_blocks)
    cal = _ensure_full_baseline_cal(cal, "flux2", n_f_layers)
    cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
    tc_coeffs = tuple(float(x) for x in cal["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))
    tc_safe = float(cal["teacache"]["safe_thresh"])
    dc_b = cal["cache_dit"]["base"]
    dc_safe = DBCacheConfig(
        fn_blocks=int(dc_b["fn_blocks"]),
        bn_blocks=int(dc_b["bn_blocks"]),
        max_warmup_steps=int(dc_b["max_warmup_steps"]),
        max_continuous_cached_steps=int(dc_b["max_continuous_cached_steps"]),
        residual_diff_threshold=float(cal["cache_dit"]["safe_thresh"]),
    )
    toca_b = cal["toca"]["base"]
    toca_safe = ToCaConfig(
        num_steps=4,
        num_layers=int(toca_b["num_layers"]),
        fresh_ratio=float(cal["toca"]["safe_fresh_ratio"]),
        fresh_threshold=int(cal["toca"].get("safe_fresh_threshold", toca_b["fresh_threshold"])),
        warmup_steps=cal["toca"].get("warmup_steps", toca_b.get("warmup_steps")),
    )
    reg_pth = float(cal["regione"]["partition_threshold"])

    warmup_flux2_pipeline(pipe, val_cases[0], resolution=512)
    sub6 = val_cases[:1] if mode == "smoke" else _pick_diverse_k_subset(val_cases, 6)
    sub4_ids = {str(c["id"]) for c in (sub6[:1] if mode == "smoke" else sub6[:4])}
    prompt_keys = ["s1_prompt"] if mode == "smoke" else ["s1_prompt", "s2_prompt"]
    seeds = (1, 2) if mode == "smoke" else (1, 2, 3, 4)
    tau_mults = (0.50, 1.00, 1.50) if mode == "smoke" else (0.50, 0.75, 1.00, 1.25, 1.50)
    hetero_vals = (None, 1.20) if mode == "smoke" else (None, 1.20, 1.50)
    pool_strides = (2, 4) if mode == "smoke" else (2, 4, 8)
    probe_steps = (0, 1)
    tc_mults = (0.50, 1.00) if mode == "smoke" else (0.50, 0.75, 1.00, 1.50)
    dc_mults = (0.50, 1.00) if mode == "smoke" else (0.50, 0.75, 1.00, 1.50)
    toca_pts = ((2, 0.50), (4, 0.35)) if mode == "smoke" else ((2, 0.50), (2, 0.35), (4, 0.35), (4, 0.15))
    reg_pths = (0.75, 0.85) if mode == "smoke" else (0.75, 0.85, 0.92)

    ladder_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []
    ms_rows: list[dict[str, Any]] = []
    visual_grids: list[dict[str, Any]] = []
    m_lbl = "flux2-klein-4b"

    for c in sub6:
        imgs, hashes, h, w = resize_case_images(c, resolution=512)
        k_refs = len(imgs)
        p1 = str(c["p1_prompt"])
        base_ps = int(cross_cfg.pool_stride)
        base_step = int(cross_cfg.probe_step)
        cap_bf = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=p1, height=h, width=w,
            num_inference_steps=4, seed=0, use_c1_cache=False,
            capture_steps=FLUX2_REUSE_STEPS, capture_dtype="bf16", packed_int8=False,
            capture_sketch_step=base_step, capture_sketch_layers=FLUX2_PROBE_LAYERS,
            capture_sketch_pool_stride=base_ps,
        )
        bank_bf, sk_bf = cap_bf["capture_bank"], cap_bf["sketch_bank"]
        c1 = Flux2C1Cache()
        cap_i8 = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=p1, height=h, width=w,
            num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
            capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
            capture_sketch_step=base_step, capture_sketch_layers=FLUX2_PROBE_LAYERS,
            capture_sketch_pool_stride=base_ps,
        )
        bank_i8, sk_i8 = cap_i8["capture_bank"], cap_i8["sketch_bank"]
        assert bank_bf is not None and sk_bf is not None and bank_i8 is not None and sk_i8 is not None

        sk_by_stride: dict[int, GpuSketchBank] = {base_ps: sk_i8}
        sk_by_step: dict[int, GpuSketchBank] = {base_step: sk_i8}

        for p_idx, pkey in enumerate(prompt_keys):
            pr = str(c[pkey])
            ev_seed = 1 + p_idx
            eval_id = f"{c['id']}_p{p_idx + 1}"
            nat_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                num_inference_steps=4, seed=ev_seed, use_c1_cache=False, uninstrumented=True,
            )
            nat_im = nat_r["image"]
            nat_tot = float(nat_r["timings"]["total_request_s"])
            nat_den = float(nat_r["timings"]["denoise_s"])
            nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
            nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

            # Exp A: 6-step Component Ablation Ladder
            fe_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                num_inference_steps=4, seed=ev_seed, use_c1_cache=True, c1_cache=c1, uninstrumented=True,
            )
            pls_wb = build_selective_flux2_plans(hashes, list(range(k_refs)), reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
            wb_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                num_inference_steps=4, seed=ev_seed, use_c1_cache=False, plans=pls_wb,
                supply_mode="resident", cross_bank=bank_bf, packed_int8=False,
            )
            al_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                num_inference_steps=4, seed=ev_seed, use_c1_cache=False,
                supply_mode="resident", cross_bank=bank_bf, packed_int8=False,
                online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev),
            )
            i8_nf_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                num_inference_steps=4, seed=ev_seed, use_c1_cache=False,
                supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev),
            )
            on_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                num_inference_steps=4, seed=ev_seed, use_c1_cache=True, c1_cache=c1,
                supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev),
            )
            for arm_l, rr in (
                ("L0_Native", nat_r),
                ("L1_FrontendOnly", fe_r),
                ("L2_CrossWholeBundle_BF16_NoFE", wb_r),
                ("L3_OnlinePerRef_AlgoOnly_BF16_NoFE", al_r),
                ("L4_OnlinePerRef_INT8Async_NoFE", i8_nf_r),
                ("L5_OnlinePerRef_FullSystem", on_r),
            ):
                ladder_rows.append(
                    _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=arm_l,
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=rr["image"], cand_st=rr,
                        lpips_m=lpips_m, clip_m=clip_m, nat_ct=nat_ct, nat_ci=nat_ci,
                        extra={"prompt": pr, "_ref_imgs": imgs},
                    )
                )

            if p_idx == 0:
                grid_panels: list[dict[str, Any]] = []
                if str(c["id"]) in sub4_ids:
                    on_row = ladder_rows[-1]
                    wb_row = ladder_rows[-4]
                    grid_panels.extend(
                        [
                            {"arm": "Native", "image": nat_im, "lpips": 0.0, "psnr": 999.0, "e2e_speedup": 1.0},
                            {"arm": "Cross-WholeBundle", "image": wb_r["image"], "lpips": wb_row["lpips"], "psnr": wb_row["psnr"], "e2e_speedup": wb_row["e2e_speedup"]},
                            {"arm": "Online-PerRef-FullSystem", "image": on_r["image"], "lpips": on_row["lpips"], "psnr": on_row["psnr"], "e2e_speedup": on_row["e2e_speedup"]},
                        ]
                    )

                # Exp B: Sensitivity on s1_prompt
                def_tau_row: dict[str, Any] | None = None
                for mult in tau_mults:
                    eff_tr = round(float(cross_cfg.tau_reuse) * float(mult), 4)
                    c_cfg = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "tau_reuse": eff_tr, "tau_fallback": max(float(cross_cfg.tau_fallback), eff_tr)})
                    rr = on_r if abs(mult - 1.0) < 1e-6 else run_flux2_request(
                        pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                        num_inference_steps=4, seed=ev_seed, use_c1_cache=True, c1_cache=c1,
                        supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                        online_observer=make_gpu_observer(c_cfg, [sk_i8], k_refs, dev),
                    )
                    s_row = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"tau_reuse={mult:.2f}x",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=rr["image"], cand_st=rr,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"axis": "tau_reuse", "setting": f"{mult:.2f}x ({eff_tr:.3f})"},
                    )
                    sens_rows.append(s_row)
                    pareto_rows.append({**s_row, "family": "Online-PerRef", "operating_point": f"tau={mult:.2f}x"})
                    if abs(mult - 1.0) < 1e-6:
                        def_tau_row = s_row

                for hv in hetero_vals:
                    h_lbl = "OFF" if hv is None else f"{hv:.2f}"
                    c_cfg = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "always_keep_top1_fresh_if_hetero": hv})
                    rr = run_flux2_request(
                        pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                        num_inference_steps=4, seed=ev_seed, use_c1_cache=True, c1_cache=c1,
                        supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                        online_observer=make_gpu_observer(c_cfg, [sk_i8], k_refs, dev),
                    )
                    sens_rows.append(
                        _make_row(
                            model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"hetero={h_lbl}",
                            nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=rr["image"], cand_st=rr,
                            lpips_m=lpips_m, clip_m=clip_m, extra={"axis": "hetero_guard", "setting": h_lbl},
                        )
                    )

                for ps in pool_strides:
                    if ps not in sk_by_stride:
                        cap_ps = run_flux2_request(
                            pipe, images=imgs, image_hashes=hashes, prompt=p1, height=h, width=w,
                            num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
                            capture_sketch_step=base_step, capture_sketch_layers=FLUX2_PROBE_LAYERS,
                            capture_sketch_pool_stride=ps,
                        )
                        assert cap_ps["sketch_bank"] is not None
                        sk_by_stride[ps] = cap_ps["sketch_bank"]
                    c_cfg = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "pool_stride": int(ps)})
                    rr = on_r if int(ps) == base_ps else run_flux2_request(
                        pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                        num_inference_steps=4, seed=ev_seed, use_c1_cache=True, c1_cache=c1,
                        supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                        online_observer=make_gpu_observer(c_cfg, [sk_by_stride[ps]], k_refs, dev),
                    )
                    sens_rows.append(
                        _make_row(
                            model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"pool_stride={ps}",
                            nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=rr["image"], cand_st=rr,
                            lpips_m=lpips_m, clip_m=clip_m, extra={"axis": "pool_stride", "setting": str(ps)},
                        )
                    )

                for p_st in probe_steps:
                    if p_st not in sk_by_step:
                        cap_st = run_flux2_request(
                            pipe, images=imgs, image_hashes=hashes, prompt=p1, height=h, width=w,
                            num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
                            capture_sketch_step=int(p_st), capture_sketch_layers=FLUX2_PROBE_LAYERS,
                            capture_sketch_pool_stride=base_ps,
                        )
                        assert cap_st["sketch_bank"] is not None
                        sk_by_step[p_st] = cap_st["sketch_bank"]
                    c_cfg = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "probe_step": int(p_st)})
                    rr = on_r if int(p_st) == base_step else run_flux2_request(
                        pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                        num_inference_steps=4, seed=ev_seed, use_c1_cache=True, c1_cache=c1,
                        supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                        online_observer=make_gpu_observer(c_cfg, [sk_by_step[p_st]], k_refs, dev),
                    )
                    sens_rows.append(
                        _make_row(
                            model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"probe_step={p_st}",
                            nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=rr["image"], cand_st=rr,
                            lpips_m=lpips_m, clip_m=clip_m, extra={"axis": "probe_step", "setting": str(p_st)},
                        )
                    )

                # Exp C: Naive Baseline Pareto Frontier
                for mult in tc_mults:
                    th = round(tc_safe * float(mult), 4)
                    rr = run_flux2_teacache(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=ev_seed, rel_l1_thresh=th, coefficients=tc_coeffs)
                    pr_r = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"TeaCache({th:.3f})",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=rr["image"], cand_st=rr,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"family": "TeaCache", "operating_point": f"{mult:.2f}x ({th:.3f})"},
                    )
                    pareto_rows.append(pr_r)
                    if str(c["id"]) in sub4_ids and abs(mult - 1.0) < 1e-6:
                        grid_panels.append({"arm": "TeaCache-Safe", "image": rr["image"], "lpips": pr_r["lpips"], "psnr": pr_r["psnr"], "e2e_speedup": pr_r["e2e_speedup"]})

                for mult in dc_mults:
                    th = round(float(dc_safe.residual_diff_threshold) * float(mult), 4)
                    dc_c = DBCacheConfig(fn_blocks=dc_safe.fn_blocks, bn_blocks=dc_safe.bn_blocks, max_warmup_steps=dc_safe.max_warmup_steps, max_continuous_cached_steps=dc_safe.max_continuous_cached_steps, residual_diff_threshold=th)
                    rr = run_flux2_cachedit(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=ev_seed, cfg_spec=dc_c)
                    pr_r = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"CacheDiT({th:.3f})",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=rr["image"], cand_st=rr,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"family": "CacheDiT", "operating_point": f"{mult:.2f}x ({th:.3f})"},
                    )
                    pareto_rows.append(pr_r)
                    if str(c["id"]) in sub4_ids and abs(mult - 1.0) < 1e-6:
                        grid_panels.append({"arm": "CacheDiT-Safe", "image": rr["image"], "lpips": pr_r["lpips"], "psnr": pr_r["psnr"], "e2e_speedup": pr_r["e2e_speedup"]})

                toca_safe_added = False
                for ft, fr in toca_pts:
                    tc_c = ToCaConfig(
                        num_steps=4,
                        num_layers=int(toca_safe.num_layers),
                        fresh_ratio=float(fr),
                        fresh_threshold=int(ft),
                        warmup_steps=toca_safe.warmup_steps,
                    )
                    rr = run_flux2_toca(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=ev_seed, cfg_spec=tc_c)
                    pr_r = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"ToCa(ft={ft},fr={fr:.2f})",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=rr["image"], cand_st=rr,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"family": "ToCa", "operating_point": f"ft={ft},fr={fr:.2f}"},
                    )
                    pareto_rows.append(pr_r)
                    if str(c["id"]) in sub4_ids and not toca_safe_added and int(ft) == int(toca_safe.fresh_threshold) and abs(fr - float(toca_safe.fresh_ratio)) < 0.01:
                        grid_panels.append({"arm": "ToCa-Safe", "image": rr["image"], "lpips": pr_r["lpips"], "psnr": pr_r["psnr"], "e2e_speedup": pr_r["e2e_speedup"]})
                        toca_safe_added = True
                if str(c["id"]) in sub4_ids and not toca_safe_added:
                    rr_ts = run_flux2_toca(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=ev_seed, cfg_spec=toca_safe)
                    qm_ts = compute_image_metrics(nat_im, rr_ts["image"], lpips_metric=lpips_m)
                    grid_panels.append({"arm": "ToCa-Safe", "image": rr_ts["image"], "lpips": qm_ts["lpips"], "psnr": qm_ts["psnr"], "e2e_speedup": nat_tot / max(1e-6, float(rr_ts["timings"]["total_request_s"]))})

                reg_safe_added = False
                for pth in reg_pths:
                    rr = run_flux2_naive_regione(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=ev_seed, partition_threshold=float(pth), erosion_dilation=True)
                    pr_r = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"RegionE(pth={pth:.2f})",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=rr["image"], cand_st=rr,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"family": "RegionE", "operating_point": f"pth={pth:.2f}"},
                    )
                    pareto_rows.append(pr_r)
                    if str(c["id"]) in sub4_ids and not reg_safe_added and abs(pth - reg_pth) < 0.02:
                        grid_panels.append({"arm": "RegionE-4Step-NoAVD", "image": rr["image"], "lpips": pr_r["lpips"], "psnr": pr_r["psnr"], "e2e_speedup": pr_r["e2e_speedup"]})
                        reg_safe_added = True
                if str(c["id"]) in sub4_ids and not reg_safe_added:
                    rr_rs = run_flux2_naive_regione(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=ev_seed, partition_threshold=reg_pth, erosion_dilation=True)
                    qm_rs = compute_image_metrics(nat_im, rr_rs["image"], lpips_metric=lpips_m)
                    grid_panels.append({"arm": "RegionE-4Step-NoAVD", "image": rr_rs["image"], "lpips": qm_rs["lpips"], "psnr": qm_rs["psnr"], "e2e_speedup": nat_tot / max(1e-6, float(rr_rs["timings"]["total_request_s"]))})

                if str(c["id"]) in sub4_ids and grid_panels:
                    visual_grids.append(
                        save_comparison_grid(grids_root / m_lbl / str(c["id"]), case_id=str(c["id"]), prompt=pr, panels=grid_panels)
                    )

                # Exp D: Multi-Seed Stability on sub4
                if str(c["id"]) in sub4_ids:
                    for sd in seeds:
                        if sd == ev_seed:
                            ns_r, os_r = nat_r, on_r
                        else:
                            ns_r = run_flux2_request(
                                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                                num_inference_steps=4, seed=sd, use_c1_cache=False, uninstrumented=True,
                            )
                            os_r = run_flux2_request(
                                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                                num_inference_steps=4, seed=sd, use_c1_cache=True, c1_cache=c1,
                                supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                                online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev),
                            )
                        n_t = float(ns_r["timings"]["total_request_s"])
                        n_d = float(ns_r["timings"]["denoise_s"])
                        for a_lbl, rr in (("Native", ns_r), ("Online-PerRef-FullSystem", os_r)):
                            ms_rows.append(
                                _make_row(
                                    model_lbl=m_lbl, case=c, eval_id=f"{c['id']}_s{sd}", seed=sd, arm=a_lbl,
                                    nat_im=ns_r["image"], nat_tot=n_t, nat_den=n_d, cand_im=rr["image"], cand_st=rr,
                                    lpips_m=lpips_m, clip_m=clip_m,
                                )
                            )
                        clean_cuda(dev)

            clean_cuda(dev)

        for sb in sk_by_stride.values():
            sb.clear()
        for sb in sk_by_step.values():
            sb.clear()
        bank_bf.clear()
        sk_bf.clear()
        bank_i8.clear()
        clean_cuda(dev)

    return {
        "component_ladder": ladder_rows,
        "ladder_summary": _aggregate_grouped(ladder_rows, ("arm",), model_lbl=m_lbl),
        "sensitivity": sens_rows,
        "sensitivity_summary": _aggregate_grouped(sens_rows, ("axis", "setting"), model_lbl=m_lbl),
        "pareto": pareto_rows,
        "pareto_summary": _aggregate_grouped(pareto_rows, ("family", "operating_point"), model_lbl=m_lbl),
        "multiseed": ms_rows,
        "multiseed_summary": _aggregate_multiseed(ms_rows, model_lbl=m_lbl),
        "visual_grids": visual_grids,
    }


def _run_qwen_ablation(
    rt: PerRefQwenSCARuntime,
    val_cases: list[dict[str, Any]],
    cal: dict[str, Any],
    dc_combined: DBCacheConfig,
    *,
    mode: str,
    grids_root: Path,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> dict[str, Any]:
    cal = _ensure_full_baseline_cal(cal, "qwen", rt.n_layers)
    cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
    tc_coeffs = tuple(float(x) for x in cal["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))
    tc_safe = float(cal["teacache"]["safe_thresh"])
    dc_b = cal["cache_dit"]["base"]
    dc_safe = DBCacheConfig(
        fn_blocks=int(dc_b["fn_blocks"]),
        bn_blocks=int(dc_b["bn_blocks"]),
        max_warmup_steps=int(dc_b["max_warmup_steps"]),
        max_continuous_cached_steps=int(dc_b["max_continuous_cached_steps"]),
        residual_diff_threshold=float(cal["cache_dit"]["safe_thresh"]),
    )
    toca_b = cal["toca"]["base"]
    toca_safe = ToCaConfig(
        num_steps=28,
        num_layers=rt.n_layers,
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

    warmup_qwen_runtime(rt, val_cases[0])
    sub6 = val_cases[:1] if mode == "smoke" else _pick_diverse_k_subset(val_cases, 6)
    sub4_ids = {str(c["id"]) for c in (sub6[:1] if mode == "smoke" else sub6[:4])}
    prompt_keys = ["s1_prompt"] if mode == "smoke" else ["s1_prompt", "s2_prompt"]
    seeds = (1, 2) if mode == "smoke" else (1, 2, 3, 4)
    tau_mults = (0.50, 1.00, 1.50) if mode == "smoke" else (0.50, 0.75, 1.00, 1.25, 1.50)
    hetero_vals = (None, 1.20) if mode == "smoke" else (None, 1.20, 1.50)
    pool_strides = (2, 4) if mode == "smoke" else (2, 4, 8)
    probe_steps = (2, 4) if mode == "smoke" else (2, 4, 6)
    tc_mults = (0.50, 1.00) if mode == "smoke" else (0.50, 0.75, 1.00, 1.50)
    dc_mults = (0.50, 1.00) if mode == "smoke" else (0.50, 0.75, 1.00, 1.50)
    cb_mults = (0.65, 1.00) if mode == "smoke" else (0.65, 1.00, 1.40)
    toca_pts = ((2, 0.50), (4, 0.35)) if mode == "smoke" else ((2, 0.50), (3, 0.35), (4, 0.35), (4, 0.15))
    reg_pths = (0.75, 0.85) if mode == "smoke" else (0.75, 0.85, 0.92)

    ladder_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []
    ms_rows: list[dict[str, Any]] = []
    visual_grids: list[dict[str, Any]] = []
    m_lbl = "qwen-2509"

    for c in sub6:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        nat_sched = build_qwen_schedule("Native", k_refs)
        wb_sched = build_qwen_schedule("Cross-SameStep-Late50", k_refs)
        p1 = str(c["p1_prompt"])

        base_ps = int(cross_cfg.pool_stride)
        base_step = int(cross_cfg.probe_step)
        _, bank_bf, st_bf = rt.generate(
            imgs, p1, image_hashes=hashes, schedule=nat_sched,
            capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="bf16", packed_int8=False,
            use_c1_cache=False, use_c2_vit_cache=False, seed=0,
            capture_sketch_step=base_step, capture_sketch_layers=QWEN_PROBE_LAYERS,
            capture_sketch_pool_stride=base_ps,
        )
        sk_bf = st_bf["sketch_bank"]
        fe = QwenZeroDriftFrontendCache()
        _, bank_i8, st_i8 = rt.generate(
            imgs, p1, image_hashes=hashes, schedule=nat_sched,
            capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=base_step, capture_sketch_layers=QWEN_PROBE_LAYERS,
            capture_sketch_pool_stride=base_ps,
        )
        sk_i8 = st_i8["sketch_bank"]
        assert bank_bf is not None and sk_bf is not None and bank_i8 is not None and sk_i8 is not None

        sk_by_stride: dict[int, GpuSketchBank] = {base_ps: sk_i8}
        sk_by_step: dict[int, GpuSketchBank] = {base_step: sk_i8}

        for p_idx, pkey in enumerate(prompt_keys):
            pr = str(c[pkey])
            ev_seed = 1 + p_idx
            eval_id = f"{c['id']}_p{p_idx + 1}"
            nat_im, _, nat_st = rt.generate(imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=ev_seed, uninstrumented=True)
            assert nat_im is not None
            nat_tot = float(nat_st["timings"]["total_request_s"])
            nat_den = float(nat_st["timings"]["denoise_s"])
            nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
            nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

            fe_im, _, fe_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=ev_seed, uninstrumented=True,
            )
            wb_im, _, wb_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=wb_sched,
                supply_mode="resident", cross_bank=bank_bf, packed_int8=False,
                use_c1_cache=False, use_c2_vit_cache=False, seed=ev_seed,
            )
            al_im, _, al_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched,
                supply_mode="resident", cross_bank=bank_bf, packed_int8=False,
                use_c1_cache=False, use_c2_vit_cache=False,
                online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev), seed=ev_seed,
            )
            i8_nf_im, _, i8_nf_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched,
                supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                use_c1_cache=False, use_c2_vit_cache=False,
                online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev), seed=ev_seed,
            )
            on_im, _, on_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched,
                supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev), seed=ev_seed,
            )
            cb_im, cb_st = run_qwen_online_plus_cachedit(
                rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed,
                cross_bank=bank_i8, sketch_banks=[sk_i8], cross_cfg=cross_cfg, dbcache_cfg=dc_combined,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True,
            )
            for arm_l, im_x, st_x in (
                ("L0_Native", nat_im, nat_st),
                ("L1_FrontendOnly", fe_im, fe_st),
                ("L2_CrossWholeBundle_BF16_NoFE", wb_im, wb_st),
                ("L3_OnlinePerRef_AlgoOnly_BF16_NoFE", al_im, al_st),
                ("L4_OnlinePerRef_INT8Async_NoFE", i8_nf_im, i8_nf_st),
                ("L5_OnlinePerRef_FullSystem", on_im, on_st),
                ("L6_Combined_Online_CacheDiT", cb_im, cb_st),
            ):
                assert im_x is not None
                ladder_rows.append(
                    _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=arm_l,
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                        lpips_m=lpips_m, clip_m=clip_m, nat_ct=nat_ct, nat_ci=nat_ci,
                        extra={"prompt": pr, "_ref_imgs": imgs},
                    )
                )

            if p_idx == 0:
                grid_panels: list[dict[str, Any]] = []
                if str(c["id"]) in sub4_ids:
                    wb_r, on_r, cb_r = ladder_rows[-5], ladder_rows[-2], ladder_rows[-1]
                    grid_panels.extend(
                        [
                            {"arm": "Native", "image": nat_im, "lpips": 0.0, "psnr": 999.0, "e2e_speedup": 1.0},
                            {"arm": "Cross-WholeBundle", "image": wb_im, "lpips": wb_r["lpips"], "psnr": wb_r["psnr"], "e2e_speedup": wb_r["e2e_speedup"]},
                            {"arm": "Online-PerRef-FullSystem", "image": on_im, "lpips": on_r["lpips"], "psnr": on_r["psnr"], "e2e_speedup": on_r["e2e_speedup"]},
                            {"arm": "Combined-Online+CacheDiT", "image": cb_im, "lpips": cb_r["lpips"], "psnr": cb_r["psnr"], "e2e_speedup": cb_r["e2e_speedup"]},
                        ]
                    )

                for mult in tau_mults:
                    eff_tr = round(float(cross_cfg.tau_reuse) * float(mult), 4)
                    c_cfg = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "tau_reuse": eff_tr, "tau_fallback": max(float(cross_cfg.tau_fallback), eff_tr)})
                    if abs(mult - 1.0) < 1e-6:
                        im_x, st_x = on_im, on_st
                    else:
                        im_x, _, st_x = rt.generate(
                            imgs, pr, image_hashes=hashes, schedule=nat_sched,
                            supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                            online_observer=make_gpu_observer(c_cfg, [sk_i8], k_refs, dev), seed=ev_seed,
                        )
                    assert im_x is not None
                    s_row = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"tau_reuse={mult:.2f}x",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"axis": "tau_reuse", "setting": f"{mult:.2f}x ({eff_tr:.3f})"},
                    )
                    sens_rows.append(s_row)
                    pareto_rows.append({**s_row, "family": "Online-PerRef", "operating_point": f"tau={mult:.2f}x"})

                for hv in hetero_vals:
                    h_lbl = "OFF" if hv is None else f"{hv:.2f}"
                    c_cfg = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "always_keep_top1_fresh_if_hetero": hv})
                    im_x, _, st_x = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched,
                        supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                        online_observer=make_gpu_observer(c_cfg, [sk_i8], k_refs, dev), seed=ev_seed,
                    )
                    assert im_x is not None
                    sens_rows.append(
                        _make_row(
                            model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"hetero={h_lbl}",
                            nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                            lpips_m=lpips_m, clip_m=clip_m, extra={"axis": "hetero_guard", "setting": h_lbl},
                        )
                    )

                for ps in pool_strides:
                    if ps not in sk_by_stride:
                        _, _, st_ps = rt.generate(
                            imgs, p1, image_hashes=hashes, schedule=nat_sched,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=0,
                            capture_sketch_step=base_step, capture_sketch_layers=QWEN_PROBE_LAYERS,
                            capture_sketch_pool_stride=ps,
                        )
                        assert st_ps["sketch_bank"] is not None
                        sk_by_stride[ps] = st_ps["sketch_bank"]
                    c_cfg = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "pool_stride": int(ps)})
                    if int(ps) == base_ps:
                        im_x, st_x = on_im, on_st
                    else:
                        im_x, _, st_x = rt.generate(
                            imgs, pr, image_hashes=hashes, schedule=nat_sched,
                            supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                            online_observer=make_gpu_observer(c_cfg, [sk_by_stride[ps]], k_refs, dev), seed=ev_seed,
                        )
                    assert im_x is not None
                    sens_rows.append(
                        _make_row(
                            model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"pool_stride={ps}",
                            nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                            lpips_m=lpips_m, clip_m=clip_m, extra={"axis": "pool_stride", "setting": str(ps)},
                        )
                    )

                for p_st in probe_steps:
                    if p_st not in sk_by_step:
                        _, _, st_p = rt.generate(
                            imgs, p1, image_hashes=hashes, schedule=nat_sched,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=0,
                            capture_sketch_step=int(p_st), capture_sketch_layers=QWEN_PROBE_LAYERS,
                            capture_sketch_pool_stride=base_ps,
                        )
                        assert st_p["sketch_bank"] is not None
                        sk_by_step[p_st] = st_p["sketch_bank"]
                    c_cfg = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "probe_step": int(p_st)})
                    if int(p_st) == base_step:
                        im_x, st_x = on_im, on_st
                    else:
                        im_x, _, st_x = rt.generate(
                            imgs, pr, image_hashes=hashes, schedule=nat_sched,
                            supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                            online_observer=make_gpu_observer(c_cfg, [sk_by_step[p_st]], k_refs, dev), seed=ev_seed,
                        )
                    assert im_x is not None
                    sens_rows.append(
                        _make_row(
                            model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"probe_step={p_st}",
                            nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                            lpips_m=lpips_m, clip_m=clip_m, extra={"axis": "probe_step", "setting": str(p_st)},
                        )
                    )

                for mult in tc_mults:
                    th = round(tc_safe * float(mult), 4)
                    im_x, st_x = run_qwen_teacache(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, rel_l1_thresh=th, coefficients=tc_coeffs)
                    assert im_x is not None
                    pr_r = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"TeaCache({th:.3f})",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"family": "TeaCache", "operating_point": f"{mult:.2f}x ({th:.3f})"},
                    )
                    pareto_rows.append(pr_r)
                    if str(c["id"]) in sub4_ids and abs(mult - 1.0) < 1e-6:
                        grid_panels.append({"arm": "TeaCache-Safe", "image": im_x, "lpips": pr_r["lpips"], "psnr": pr_r["psnr"], "e2e_speedup": pr_r["e2e_speedup"]})

                for mult in dc_mults:
                    th = round(float(dc_safe.residual_diff_threshold) * float(mult), 4)
                    dc_c = DBCacheConfig(fn_blocks=dc_safe.fn_blocks, bn_blocks=dc_safe.bn_blocks, max_warmup_steps=dc_safe.max_warmup_steps, max_continuous_cached_steps=dc_safe.max_continuous_cached_steps, residual_diff_threshold=th)
                    im_x, st_x = run_qwen_cachedit(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=dc_c)
                    assert im_x is not None
                    pr_r = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"CacheDiT({th:.3f})",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"family": "CacheDiT", "operating_point": f"{mult:.2f}x ({th:.3f})"},
                    )
                    pareto_rows.append(pr_r)
                    if str(c["id"]) in sub4_ids and abs(mult - 1.0) < 1e-6:
                        grid_panels.append({"arm": "CacheDiT-Safe", "image": im_x, "lpips": pr_r["lpips"], "psnr": pr_r["psnr"], "e2e_speedup": pr_r["e2e_speedup"]})

                for mult in cb_mults:
                    th = round(float(dc_combined.residual_diff_threshold) * float(mult), 4)
                    cb_c = DBCacheConfig(fn_blocks=dc_combined.fn_blocks, bn_blocks=dc_combined.bn_blocks, max_warmup_steps=dc_combined.max_warmup_steps, max_continuous_cached_steps=dc_combined.max_continuous_cached_steps, residual_diff_threshold=th)
                    if abs(mult - 1.0) < 1e-6:
                        im_x, st_x = cb_im, cb_st
                    else:
                        im_x, st_x = run_qwen_online_plus_cachedit(
                            rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed,
                            cross_bank=bank_i8, sketch_banks=[sk_i8], cross_cfg=cross_cfg, dbcache_cfg=cb_c,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True,
                        )
                    assert im_x is not None
                    pareto_rows.append(
                        _make_row(
                            model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"Combined({th:.3f})",
                            nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                            lpips_m=lpips_m, clip_m=clip_m, extra={"family": "Combined-Online+CacheDiT", "operating_point": f"{mult:.2f}x ({th:.3f})"},
                        )
                    )

                toca_safe_added = False
                for ft, fr in toca_pts:
                    tc_c = ToCaConfig(
                        num_steps=28,
                        num_layers=rt.n_layers,
                        fresh_ratio=float(fr),
                        fresh_threshold=int(ft),
                        warmup_steps=toca_safe.warmup_steps,
                    )
                    im_x, st_x = run_qwen_toca(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=tc_c)
                    assert im_x is not None
                    pr_r = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"ToCa(ft={ft},fr={fr:.2f})",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"family": "ToCa", "operating_point": f"ft={ft},fr={fr:.2f}"},
                    )
                    pareto_rows.append(pr_r)
                    if str(c["id"]) in sub4_ids and not toca_safe_added and int(ft) == int(toca_safe.fresh_threshold) and abs(fr - float(toca_safe.fresh_ratio)) < 0.01:
                        grid_panels.append({"arm": "ToCa-Safe", "image": im_x, "lpips": pr_r["lpips"], "psnr": pr_r["psnr"], "e2e_speedup": pr_r["e2e_speedup"]})
                        toca_safe_added = True
                if str(c["id"]) in sub4_ids and not toca_safe_added:
                    im_ts, st_ts = run_qwen_toca(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=toca_safe)
                    assert im_ts is not None
                    qm_ts = compute_image_metrics(nat_im, im_ts, lpips_metric=lpips_m)
                    grid_panels.append({"arm": "ToCa-Safe", "image": im_ts, "lpips": qm_ts["lpips"], "psnr": qm_ts["psnr"], "e2e_speedup": nat_tot / max(1e-6, float(st_ts["timings"]["total_request_s"]))})

                reg_safe_added = False
                for pth in reg_pths:
                    rc = RegionEConfig(
                        num_inference_steps=28, warmup_step=reg_safe.warmup_step, post_step=reg_safe.post_step,
                        refresh_steps=reg_safe.refresh_steps, partition_threshold=float(pth),
                        cache_threshold=reg_safe.cache_threshold, erosion_dilation=reg_safe.erosion_dilation, enable_avd=reg_safe.enable_avd,
                        max_consecutive_avd_skips=reg_safe.max_consecutive_avd_skips,
                    )
                    im_x, st_x = run_qwen_naive_regione(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=rc)
                    assert im_x is not None
                    pr_r = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"RegionE(pth={pth:.2f})",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"family": "RegionE", "operating_point": f"pth={pth:.2f}"},
                    )
                    pareto_rows.append(pr_r)
                    if str(c["id"]) in sub4_ids and not reg_safe_added and abs(pth - float(reg_safe.partition_threshold)) < 0.02:
                        grid_panels.append({"arm": "RegionE-Safe", "image": im_x, "lpips": pr_r["lpips"], "psnr": pr_r["psnr"], "e2e_speedup": pr_r["e2e_speedup"]})
                        reg_safe_added = True
                if str(c["id"]) in sub4_ids and not reg_safe_added:
                    im_rs, st_rs = run_qwen_naive_regione(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=reg_safe)
                    assert im_rs is not None
                    qm_rs = compute_image_metrics(nat_im, im_rs, lpips_metric=lpips_m)
                    grid_panels.append({"arm": "RegionE-Safe", "image": im_rs, "lpips": qm_rs["lpips"], "psnr": qm_rs["psnr"], "e2e_speedup": nat_tot / max(1e-6, float(st_rs["timings"]["total_request_s"]))})

                if str(c["id"]) in sub4_ids and grid_panels:
                    visual_grids.append(
                        save_comparison_grid(grids_root / m_lbl / str(c["id"]), case_id=str(c["id"]), prompt=pr, panels=grid_panels)
                    )

                if str(c["id"]) in sub4_ids:
                    for sd in seeds:
                        if sd == ev_seed:
                            ns_i, ns_s, os_i, os_s, cs_i, cs_s = nat_im, nat_st, on_im, on_st, cb_im, cb_st
                        else:
                            ns_i, _, ns_s = rt.generate(imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=sd, uninstrumented=True)
                            os_i, _, os_s = rt.generate(
                                imgs, pr, image_hashes=hashes, schedule=nat_sched,
                                supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                                online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev), seed=sd,
                            )
                            cs_i, cs_s = run_qwen_online_plus_cachedit(
                                rt, images=imgs, image_hashes=hashes, prompt=pr, seed=sd,
                                cross_bank=bank_i8, sketch_banks=[sk_i8], cross_cfg=cross_cfg, dbcache_cfg=dc_combined,
                                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True,
                            )
                        assert ns_i is not None and os_i is not None and cs_i is not None
                        n_t, n_d = float(ns_s["timings"]["total_request_s"]), float(ns_s["timings"]["denoise_s"])
                        for a_lbl, im_x, st_x in (("Native", ns_i, ns_s), ("Online-PerRef-FullSystem", os_i, os_s), ("Combined-Online+CacheDiT", cs_i, cs_s)):
                            ms_rows.append(
                                _make_row(
                                    model_lbl=m_lbl, case=c, eval_id=f"{c['id']}_s{sd}", seed=sd, arm=a_lbl,
                                    nat_im=ns_i, nat_tot=n_t, nat_den=n_d, cand_im=im_x, cand_st=st_x,
                                    lpips_m=lpips_m, clip_m=clip_m,
                                )
                            )
                        clean_cuda(dev)
            clean_cuda(dev)

        for sb in sk_by_stride.values():
            sb.clear()
        for sb in sk_by_step.values():
            sb.clear()
        bank_bf.clear()
        sk_bf.clear()
        bank_i8.clear()
        clean_cuda(dev)

    return {
        "component_ladder": ladder_rows,
        "ladder_summary": _aggregate_grouped(ladder_rows, ("arm",), model_lbl=m_lbl),
        "sensitivity": sens_rows,
        "sensitivity_summary": _aggregate_grouped(sens_rows, ("axis", "setting"), model_lbl=m_lbl),
        "pareto": pareto_rows,
        "pareto_summary": _aggregate_grouped(pareto_rows, ("family", "operating_point"), model_lbl=m_lbl),
        "multiseed": ms_rows,
        "multiseed_summary": _aggregate_multiseed(ms_rows, model_lbl=m_lbl),
        "visual_grids": visual_grids,
    }


def _run_omnigen2_ablation(
    rt: PerRefOmniGen2SCARuntime,
    val_cases: list[dict[str, Any]],
    cal: dict[str, Any],
    *,
    mode: str,
    grids_root: Path,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> dict[str, Any]:
    pars = _default_cfg_from_cal(cal, rt.n_layers)
    lay = pars["lay"]
    n_steps = lay["steps"]
    cross_cfg: OnlineSelectorConfig = pars["cross_cfg"]
    dc_safe: DBCacheConfig = pars["dc_safe"]
    dc_combined: DBCacheConfig = pars["dc_combined"]
    toca_safe: ToCaConfig = pars["toca_safe"]
    reg_safe: RegionEConfig = pars["reg_safe"]
    tc_coeffs = pars["tc_coeffs"]
    tc_safe = float(pars["tc_safe"])

    warmup_omnigen2_runtime(rt, val_cases[0], num_inference_steps=n_steps)

    # Exp B0: Full Val12 24-pt Selector Scorecard closure (Oracle / Random / Fixed-Ref0 / Top-1 Acc)
    sel_rows, sel_orc, sel_sum, sel_scorecard = _run_omnigen2_selector_scorecard_val12(
        rt, val_cases, n_steps=n_steps, cross_cfg=cross_cfg, mode=mode, lpips_m=lpips_m, clip_m=clip_m, dev=dev
    )

    sub6 = val_cases[:1] if mode == "smoke" else _pick_diverse_k_subset(val_cases, 6)
    sub4_ids = {str(c["id"]) for c in (sub6[:1] if mode == "smoke" else sub6[:4])}
    prompt_keys = ["s1_prompt"] if mode == "smoke" else ["s1_prompt", "s2_prompt"]
    seeds = (1, 2) if mode == "smoke" else (1, 2, 3, 4)
    tau_mults = (0.50, 1.00, 1.50) if mode == "smoke" else (0.50, 0.75, 1.00, 1.25, 1.50)
    hetero_vals = (None, 1.20) if mode == "smoke" else (None, 1.20, 1.50)
    pool_strides = (2, 4) if mode == "smoke" else (2, 4, 8)
    probe_steps = (1, 2, 3) if mode == "smoke" else (5, 7, 9)
    tc_mults = (0.50, 1.00) if mode == "smoke" else (0.50, 0.75, 1.00, 1.50)
    dc_mults = (0.50, 1.00) if mode == "smoke" else (0.50, 0.75, 1.00, 1.50)
    cb_mults = (0.65, 1.00) if mode == "smoke" else (0.65, 1.00, 1.40)
    toca_pts = ((2, 0.50), (4, 0.35)) if mode == "smoke" else ((2, 0.50), (3, 0.35), (4, 0.35), (4, 0.15))
    reg_pths = (0.75, 0.85) if mode == "smoke" else (0.75, 0.85, 0.92)

    ladder_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []
    ms_rows: list[dict[str, Any]] = []
    visual_grids: list[dict[str, Any]] = []
    m_lbl = "omnigen2"

    for c in sub6:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)
        wb_sched = build_omnigen2_schedule("Cross-SameStep-Late50", k_refs, steps=n_steps)
        p1 = str(c["p1_prompt"])

        base_ps = int(cross_cfg.pool_stride)
        base_step = int(cross_cfg.probe_step)
        _, bank_bf, st_bf = rt.generate(
            imgs, p1, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"], capture_dtype="bf16", packed_int8=False,
            use_c1_cache=False, use_c2_vit_cache=False, seed=0,
            capture_sketch_step=base_step, capture_sketch_layers=lay["probe_layers"],
            capture_sketch_pool_stride=base_ps,
        )
        sk_bf = st_bf["sketch_bank"]
        fe = OmniGen2ZeroDriftFrontendCache()
        _, bank_i8, st_i8 = rt.generate(
            imgs, p1, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=base_step, capture_sketch_layers=lay["probe_layers"],
            capture_sketch_pool_stride=base_ps,
        )
        sk_i8 = st_i8["sketch_bank"]
        assert bank_bf is not None and sk_bf is not None and bank_i8 is not None and sk_i8 is not None

        sk_by_stride: dict[int, GpuSketchBank] = {base_ps: sk_i8}
        sk_by_step: dict[int, GpuSketchBank] = {base_step: sk_i8}

        for p_idx, pkey in enumerate(prompt_keys):
            pr = str(c[pkey])
            ev_seed = 1 + p_idx
            eval_id = f"{c['id']}_p{p_idx + 1}"
            nat_im, _, nat_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps, seed=ev_seed, uninstrumented=True
            )
            assert nat_im is not None
            nat_tot = float(nat_st["timings"]["total_request_s"])
            nat_den = float(nat_st["timings"]["denoise_s"])
            nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
            nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

            fe_im, _, fe_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=ev_seed, uninstrumented=True,
            )
            wb_im, _, wb_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=wb_sched, num_inference_steps=n_steps,
                supply_mode="resident", cross_bank=bank_bf, packed_int8=False,
                use_c1_cache=False, use_c2_vit_cache=False, seed=ev_seed,
            )
            al_im, _, al_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                supply_mode="resident", cross_bank=bank_bf, packed_int8=False,
                use_c1_cache=False, use_c2_vit_cache=False,
                online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev), seed=ev_seed,
            )
            i8_nf_im, _, i8_nf_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                use_c1_cache=False, use_c2_vit_cache=False,
                online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev), seed=ev_seed,
            )
            on_im, _, on_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev), seed=ev_seed,
            )
            cb_im, cb_st = run_omnigen2_online_plus_cachedit(
                rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed,
                cross_bank=bank_i8, sketch_banks=[sk_i8], cross_cfg=cross_cfg, dbcache_cfg=dc_combined,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True, num_inference_steps=n_steps,
            )
            for arm_l, im_x, st_x in (
                ("L0_Native", nat_im, nat_st),
                ("L1_FrontendOnly", fe_im, fe_st),
                ("L2_CrossWholeBundle_BF16_NoFE", wb_im, wb_st),
                ("L3_OnlinePerRef_AlgoOnly_BF16_NoFE", al_im, al_st),
                ("L4_OnlinePerRef_INT8Async_NoFE", i8_nf_im, i8_nf_st),
                ("L5_OnlinePerRef_FullSystem", on_im, on_st),
                ("L6_Combined_Online_CacheDiT", cb_im, cb_st),
            ):
                assert im_x is not None
                ladder_rows.append(
                    _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=arm_l,
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                        lpips_m=lpips_m, clip_m=clip_m, nat_ct=nat_ct, nat_ci=nat_ci,
                        extra={"prompt": pr, "_ref_imgs": imgs},
                    )
                )

            if p_idx == 0:
                grid_panels: list[dict[str, Any]] = []
                if str(c["id"]) in sub4_ids:
                    wb_r, on_r, cb_r = ladder_rows[-5], ladder_rows[-2], ladder_rows[-1]
                    grid_panels.extend(
                        [
                            {"arm": "Native", "image": nat_im, "lpips": 0.0, "psnr": 999.0, "e2e_speedup": 1.0},
                            {"arm": "Cross-WholeBundle", "image": wb_im, "lpips": wb_r["lpips"], "psnr": wb_r["psnr"], "e2e_speedup": wb_r["e2e_speedup"]},
                            {"arm": "Online-PerRef-FullSystem", "image": on_im, "lpips": on_r["lpips"], "psnr": on_r["psnr"], "e2e_speedup": on_r["e2e_speedup"]},
                            {"arm": "Combined-Online+CacheDiT", "image": cb_im, "lpips": cb_r["lpips"], "psnr": cb_r["psnr"], "e2e_speedup": cb_r["e2e_speedup"]},
                        ]
                    )

                for mult in tau_mults:
                    eff_tr = round(float(cross_cfg.tau_reuse) * float(mult), 4)
                    c_cfg = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "tau_reuse": eff_tr, "tau_fallback": max(float(cross_cfg.tau_fallback), eff_tr)})
                    if abs(mult - 1.0) < 1e-6:
                        im_x, st_x = on_im, on_st
                    else:
                        im_x, _, st_x = rt.generate(
                            imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                            supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                            online_observer=make_gpu_observer(c_cfg, [sk_i8], k_refs, dev), seed=ev_seed,
                        )
                    assert im_x is not None
                    s_row = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"tau_reuse={mult:.2f}x",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"axis": "tau_reuse", "setting": f"{mult:.2f}x ({eff_tr:.3f})"},
                    )
                    sens_rows.append(s_row)
                    pareto_rows.append({**s_row, "family": "Online-PerRef", "operating_point": f"tau={mult:.2f}x"})

                for hv in hetero_vals:
                    h_lbl = "OFF" if hv is None else f"{hv:.2f}"
                    c_cfg = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "always_keep_top1_fresh_if_hetero": hv})
                    im_x, _, st_x = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                        supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                        online_observer=make_gpu_observer(c_cfg, [sk_i8], k_refs, dev), seed=ev_seed,
                    )
                    assert im_x is not None
                    sens_rows.append(
                        _make_row(
                            model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"hetero={h_lbl}",
                            nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                            lpips_m=lpips_m, clip_m=clip_m, extra={"axis": "hetero_guard", "setting": h_lbl},
                        )
                    )

                for ps in pool_strides:
                    if ps not in sk_by_stride:
                        _, _, st_ps = rt.generate(
                            imgs, p1, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=0,
                            capture_sketch_step=base_step, capture_sketch_layers=lay["probe_layers"],
                            capture_sketch_pool_stride=ps,
                        )
                        assert st_ps["sketch_bank"] is not None
                        sk_by_stride[ps] = st_ps["sketch_bank"]
                    c_cfg = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "pool_stride": int(ps)})
                    if int(ps) == base_ps:
                        im_x, st_x = on_im, on_st
                    else:
                        im_x, _, st_x = rt.generate(
                            imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                            supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                            online_observer=make_gpu_observer(c_cfg, [sk_by_stride[ps]], k_refs, dev), seed=ev_seed,
                        )
                    assert im_x is not None
                    sens_rows.append(
                        _make_row(
                            model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"pool_stride={ps}",
                            nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                            lpips_m=lpips_m, clip_m=clip_m, extra={"axis": "pool_stride", "setting": str(ps)},
                        )
                    )

                for p_st in probe_steps:
                    if p_st not in sk_by_step:
                        _, _, st_p = rt.generate(
                            imgs, p1, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=0,
                            capture_sketch_step=int(p_st), capture_sketch_layers=lay["probe_layers"],
                            capture_sketch_pool_stride=base_ps,
                        )
                        assert st_p["sketch_bank"] is not None
                        sk_by_step[p_st] = st_p["sketch_bank"]
                    c_cfg = OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "probe_step": int(p_st)})
                    if int(p_st) == base_step:
                        im_x, st_x = on_im, on_st
                    else:
                        im_x, _, st_x = rt.generate(
                            imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                            supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                            online_observer=make_gpu_observer(c_cfg, [sk_by_step[p_st]], k_refs, dev), seed=ev_seed,
                        )
                    assert im_x is not None
                    sens_rows.append(
                        _make_row(
                            model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"probe_step={p_st}",
                            nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                            lpips_m=lpips_m, clip_m=clip_m, extra={"axis": "probe_step", "setting": str(p_st)},
                        )
                    )

                for mult in tc_mults:
                    th = round(tc_safe * float(mult), 4)
                    im_x, st_x = run_omnigen2_teacache(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, rel_l1_thresh=th, coefficients=tc_coeffs, num_inference_steps=n_steps)
                    assert im_x is not None
                    pr_r = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"TeaCache({th:.3f})",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"family": "TeaCache", "operating_point": f"{mult:.2f}x ({th:.3f})"},
                    )
                    pareto_rows.append(pr_r)
                    if str(c["id"]) in sub4_ids and abs(mult - 1.0) < 1e-6:
                        grid_panels.append({"arm": "TeaCache-Safe", "image": im_x, "lpips": pr_r["lpips"], "psnr": pr_r["psnr"], "e2e_speedup": pr_r["e2e_speedup"]})

                for mult in dc_mults:
                    th = round(float(dc_safe.residual_diff_threshold) * float(mult), 4)
                    dc_c = DBCacheConfig(fn_blocks=dc_safe.fn_blocks, bn_blocks=dc_safe.bn_blocks, max_warmup_steps=dc_safe.max_warmup_steps, max_continuous_cached_steps=dc_safe.max_continuous_cached_steps, residual_diff_threshold=th)
                    im_x, st_x = run_omnigen2_cachedit(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=dc_c, num_inference_steps=n_steps)
                    assert im_x is not None
                    pr_r = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"CacheDiT({th:.3f})",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"family": "CacheDiT", "operating_point": f"{mult:.2f}x ({th:.3f})"},
                    )
                    pareto_rows.append(pr_r)
                    if str(c["id"]) in sub4_ids and abs(mult - 1.0) < 1e-6:
                        grid_panels.append({"arm": "CacheDiT-Safe", "image": im_x, "lpips": pr_r["lpips"], "psnr": pr_r["psnr"], "e2e_speedup": pr_r["e2e_speedup"]})

                for mult in cb_mults:
                    th = round(float(dc_combined.residual_diff_threshold) * float(mult), 4)
                    cb_c = DBCacheConfig(fn_blocks=dc_combined.fn_blocks, bn_blocks=dc_combined.bn_blocks, max_warmup_steps=dc_combined.max_warmup_steps, max_continuous_cached_steps=dc_combined.max_continuous_cached_steps, residual_diff_threshold=th)
                    if abs(mult - 1.0) < 1e-6:
                        im_x, st_x = cb_im, cb_st
                    else:
                        im_x, st_x = run_omnigen2_online_plus_cachedit(
                            rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed,
                            cross_bank=bank_i8, sketch_banks=[sk_i8], cross_cfg=cross_cfg, dbcache_cfg=cb_c,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True, num_inference_steps=n_steps,
                        )
                    assert im_x is not None
                    pareto_rows.append(
                        _make_row(
                            model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"Combined({th:.3f})",
                            nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                            lpips_m=lpips_m, clip_m=clip_m, extra={"family": "Combined-Online+CacheDiT", "operating_point": f"{mult:.2f}x ({th:.3f})"},
                        )
                    )

                toca_safe_added = False
                for ft, fr in toca_pts:
                    tc_c = ToCaConfig(
                        num_steps=n_steps,
                        num_layers=rt.n_layers,
                        fresh_ratio=float(fr),
                        fresh_threshold=int(ft),
                        warmup_steps=toca_safe.warmup_steps,
                    )
                    im_x, st_x = run_omnigen2_toca(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=tc_c, num_inference_steps=n_steps)
                    assert im_x is not None
                    pr_r = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"ToCa(ft={ft},fr={fr:.2f})",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"family": "ToCa", "operating_point": f"ft={ft},fr={fr:.2f}"},
                    )
                    pareto_rows.append(pr_r)
                    if str(c["id"]) in sub4_ids and not toca_safe_added and int(ft) == int(toca_safe.fresh_threshold) and abs(fr - float(toca_safe.fresh_ratio)) < 0.01:
                        grid_panels.append({"arm": "ToCa-Safe", "image": im_x, "lpips": pr_r["lpips"], "psnr": pr_r["psnr"], "e2e_speedup": pr_r["e2e_speedup"]})
                        toca_safe_added = True
                if str(c["id"]) in sub4_ids and not toca_safe_added:
                    im_ts, st_ts = run_omnigen2_toca(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=toca_safe, num_inference_steps=n_steps)
                    assert im_ts is not None
                    qm_ts = compute_image_metrics(nat_im, im_ts, lpips_metric=lpips_m)
                    grid_panels.append({"arm": "ToCa-Safe", "image": im_ts, "lpips": qm_ts["lpips"], "psnr": qm_ts["psnr"], "e2e_speedup": nat_tot / max(1e-6, float(st_ts["timings"]["total_request_s"]))})

                reg_safe_added = False
                for pth in reg_pths:
                    rc = RegionEConfig(
                        num_inference_steps=n_steps, warmup_step=reg_safe.warmup_step, post_step=reg_safe.post_step,
                        refresh_steps=reg_safe.refresh_steps, partition_threshold=float(pth),
                        cache_threshold=reg_safe.cache_threshold, erosion_dilation=reg_safe.erosion_dilation, enable_avd=reg_safe.enable_avd,
                        max_consecutive_avd_skips=reg_safe.max_consecutive_avd_skips,
                    )
                    im_x, st_x = run_omnigen2_naive_regione(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=rc)
                    pr_r = _make_row(
                        model_lbl=m_lbl, case=c, eval_id=eval_id, seed=ev_seed, arm=f"RegionE(pth={pth:.2f})",
                        nat_im=nat_im, nat_tot=nat_tot, nat_den=nat_den, cand_im=im_x, cand_st=st_x,
                        lpips_m=lpips_m, clip_m=clip_m, extra={"family": "RegionE", "operating_point": f"pth={pth:.2f}"},
                    )
                    pareto_rows.append(pr_r)
                    if str(c["id"]) in sub4_ids and not reg_safe_added and abs(pth - float(reg_safe.partition_threshold)) < 0.02:
                        grid_panels.append({"arm": "RegionE-Safe", "image": im_x, "lpips": pr_r["lpips"], "psnr": pr_r["psnr"], "e2e_speedup": pr_r["e2e_speedup"]})
                        reg_safe_added = True
                if str(c["id"]) in sub4_ids and not reg_safe_added:
                    im_rs, st_rs = run_omnigen2_naive_regione(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=reg_safe)
                    qm_rs = compute_image_metrics(nat_im, im_rs, lpips_metric=lpips_m)
                    grid_panels.append({"arm": "RegionE-Safe", "image": im_rs, "lpips": qm_rs["lpips"], "psnr": qm_rs["psnr"], "e2e_speedup": nat_tot / max(1e-6, float(st_rs["timings"]["total_request_s"]))})

                if str(c["id"]) in sub4_ids and grid_panels:
                    visual_grids.append(
                        save_comparison_grid(grids_root / m_lbl / str(c["id"]), case_id=str(c["id"]), prompt=pr, panels=grid_panels)
                    )

                if str(c["id"]) in sub4_ids:
                    for sd in seeds:
                        if sd == ev_seed:
                            ns_i, ns_s, os_i, os_s, cs_i, cs_s = nat_im, nat_st, on_im, on_st, cb_im, cb_st
                        else:
                            ns_i, _, ns_s = rt.generate(imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps, seed=sd, uninstrumented=True)
                            os_i, _, os_s = rt.generate(
                                imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                                supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                                online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev), seed=sd,
                            )
                            cs_i, cs_s = run_omnigen2_online_plus_cachedit(
                                rt, images=imgs, image_hashes=hashes, prompt=pr, seed=sd,
                                cross_bank=bank_i8, sketch_banks=[sk_i8], cross_cfg=cross_cfg, dbcache_cfg=dc_combined,
                                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True, num_inference_steps=n_steps,
                            )
                        assert ns_i is not None and os_i is not None and cs_i is not None
                        n_t, n_d = float(ns_s["timings"]["total_request_s"]), float(ns_s["timings"]["denoise_s"])
                        for a_lbl, im_x, st_x in (("Native", ns_i, ns_s), ("Online-PerRef-FullSystem", os_i, os_s), ("Combined-Online+CacheDiT", cs_i, cs_s)):
                            ms_rows.append(
                                _make_row(
                                    model_lbl=m_lbl, case=c, eval_id=f"{c['id']}_s{sd}", seed=sd, arm=a_lbl,
                                    nat_im=ns_i, nat_tot=n_t, nat_den=n_d, cand_im=im_x, cand_st=st_x,
                                    lpips_m=lpips_m, clip_m=clip_m,
                                )
                            )
                        clean_cuda(dev)
            clean_cuda(dev)

        for sb in sk_by_stride.values():
            sb.clear()
        for sb in sk_by_step.values():
            sb.clear()
        bank_bf.clear()
        sk_bf.clear()
        bank_i8.clear()
        clean_cuda(dev)

    return {
        "steps": n_steps,
        "selector_val_rows": sel_rows,
        "selector_oracle_diagnostics": sel_orc,
        "selector_arm_summary": sel_sum,
        "selector_scorecard": sel_scorecard,
        "component_ladder": ladder_rows,
        "ladder_summary": _aggregate_grouped(ladder_rows, ("arm",), model_lbl=m_lbl),
        "sensitivity": sens_rows,
        "sensitivity_summary": _aggregate_grouped(sens_rows, ("axis", "setting"), model_lbl=m_lbl),
        "pareto": pareto_rows,
        "pareto_summary": _aggregate_grouped(pareto_rows, ("family", "operating_point"), model_lbl=m_lbl),
        "multiseed": ms_rows,
        "multiseed_summary": _aggregate_multiseed(ms_rows, model_lbl=m_lbl),
        "visual_grids": visual_grids,
    }


def _run_ablation_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    model = str(cfg["model"])
    shard_id = str(cfg.get("shard_id", f"H7{model[0].upper()}_ablation"))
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
    if (model == "qwen" and bool(cfg.get("skip_qwen", False))) or (model == "flux2" and bool(cfg.get("skip_flux2", False))) or (model == "omnigen2" and bool(cfg.get("skip_omnigen2", False))):
        return skipped_by_flag_result(shard_id, f"{model} skipped by flag", out_dir, env_info)

    model_path = (
        find_flux2_model(cfg.get("flux2_model"))
        if model == "flux2"
        else (find_qwen_model(cfg.get("qwen_model")) if model == "qwen" else find_omnigen2_model(cfg.get("omnigen2_model")))
    )
    if model_path is None:
        return skipped_shard_result(shard_id, f"Missing {model} weights", out_dir, env_info)

    val_cases = load_multiref_bundle("multiref_holdout12")["cases"]
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))
    grids_root = Path(cfg.get("results_root") or out_dir.parent) / "visual_grids"

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        if model == "flux2":
            pipe_f, load_info = load_flux2_pipeline(str(model_path), device=lease.torch_device)
            cal, cal_src = _load_frozen_cal("flux2", cfg, out_dir)
            body = _run_flux2_ablation(
                pipe_f, val_cases, cal, mode=mode, grids_root=grids_root, lpips_m=lpips_m, clip_m=clip_m, dev=dev
            )
            del pipe_f
            m_lbl = "flux2-klein-4b"
        elif model == "qwen":
            pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
            rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            cal, cal_src = _load_frozen_cal("qwen", cfg, out_dir)
            _, dc_combined, _ = load_qwen_ortho_cal(cfg, out_dir, cal)
            body = _run_qwen_ablation(
                rt_q, val_cases, cal, dc_combined, mode=mode, grids_root=grids_root, lpips_m=lpips_m, clip_m=clip_m, dev=dev
            )
            del pipe_q, rt_q
            m_lbl = "qwen-2509"
        else:
            bundle, load_info = load_omnigen2_pipeline(str(model_path), device=lease.torch_device)
            rt_o = PerRefOmniGen2SCARuntime(bundle, height=512, width=512)
            cal = _load_omnigen2_cal(cfg, out_dir, mode=mode, n_layers=rt_o.n_layers)
            cal_src = "calibrated_omnigen2"
            body = _run_omnigen2_ablation(
                rt_o, val_cases, cal, mode=mode, grids_root=grids_root, lpips_m=lpips_m, clip_m=clip_m, dev=dev
            )
            del bundle, rt_o
            m_lbl = "omnigen2"
        clean_cuda(dev)

    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": m_lbl,
        "mode": mode,
        "gpu_idx": gpu_idx,
        "cal_source": cal_src,
        "split": "Val12",
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "load_info": load_info,
        "env": env_info,
        **body,
    }
    md = [
        f"# {shard_id}: Val12 Supplementary Ablations ({m_lbl})",
        "",
        f"- **Mode**: `{mode}` | **GPU**: `{gpu_idx}` | **Wall(s)**: `{wall_s:.2f}` | **Cal**: `{cal_src}`",
        f"- **Ladder rows**: `{len(body['component_ladder'])}` | **Sensitivity**: `{len(body['sensitivity'])}` | "
        f"**Pareto**: `{len(body['pareto'])}` | **Multi-Seed**: `{len(body['multiseed'])}` | **Visual Grids**: `{len(body['visual_grids'])}`",
    ]
    write_shard_outputs(out_dir, payload, "\n".join(md))
    return payload


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    phase = str(cfg.get("phase", "ablation"))
    if phase == "audit":
        return _run_h7o_audit(cfg)
    if phase == "lifecycle":
        return _run_h7o_lifecycle(cfg)
    if phase == "ablation":
        return _run_ablation_shard(cfg)
    raise ValueError(f"Unsupported H7 phase: {phase!r}")
