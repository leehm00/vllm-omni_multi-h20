# SPDX-License-Identifier: Apache-2.0
"""Shard H4B: Strictly naive external baselines (Cache-DiT, ToCa, RegionE, TeaCache) + AlgoOnly vs FullSystem."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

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
    find_qwen_model,
    utc_now,
)
from .flux2_runtime import Flux2C1Cache, load_flux2_pipeline, run_flux2_request
from .h1_cal_val_selector import _calibrate_flux2, _calibrate_qwen
from .metrics import (
    OfflineClipImageMetric,
    OfflineLpipsMetric,
    cluster_bootstrap_ci,
    compute_full_quality_metrics,
    compute_image_metrics,
    paired_bootstrap_ci,
    summarize_psnr_mse,
)
from .naive_baselines import (
    DBCacheConfig,
    RegionEConfig,
    ToCaConfig,
    install_flux2_cachedit,
    install_qwen_cachedit,
    run_flux2_cachedit,
    run_flux2_naive_regione,
    run_flux2_toca,
    run_qwen_cachedit,
    run_qwen_naive_regione,
    run_qwen_toca,
    suggest_cachedit_candidates,
)
from .online_selector import OnlineSelectorConfig
from .qwen_runtime import PerRefQwenSCARuntime, QwenZeroDriftFrontendCache, build_qwen_schedule, load_qwen_pipeline
from .teacache_baseline import LINEAR_TEACACHE_COEFFS, install_flux2_teacache, install_qwen_teacache
from .v2_helpers import (
    FLUX2_PROBE_LAYERS,
    FLUX2_PROBE_STEP,
    FLUX2_REUSE_STEPS,
    QWEN_LATE50_CALLS,
    QWEN_PROBE_LAYERS,
    QWEN_PROBE_STEP,
    make_gpu_observer,
    resize_case_images,
    run_flux2_teacache,
    run_qwen_teacache,
    suggest_teacache_candidates,
    warmup_flux2_pipeline,
    warmup_qwen_runtime,
)

H4_ARMS_ORDER: tuple[str, ...] = (
    "Native",
    "Online-PerRef-AlgoOnly",
    "Online-PerRef-FullSystem",
    "TeaCache-Safe",
    "TeaCache-Fast",
    "CacheDiT-Safe",
    "CacheDiT-Fast",
    "ToCa-Safe",
    "ToCa-Fast",
    "RegionE-Safe",
    "RegionE-Fast",
    "RegionE-4Step-NoAVD",
)


def _compute_break_even(arm_times: list[float], nat_times: list[float]) -> int | None:
    cum_a = 0.0
    cum_n = 0.0
    for r, (ta, tn) in enumerate(zip(arm_times, nat_times)):
        cum_a += float(ta)
        cum_n += float(tn)
        if r >= 1 and cum_a <= cum_n * 1.005:
            return int(r)
    return None


def _pick_safe_and_fast(rows: list[dict[str, Any]], *, speed_key: str, thresh_key: str) -> tuple[dict[str, Any], dict[str, Any]]:
    del thresh_key
    nonzero = [r for r in rows if float(r.get("mean_skip_rate", 0.0) or r.get(speed_key, 1.0) - 1.0) > 1e-4] or rows
    safe_pool = [r for r in nonzero if float(r["mean_lpips"]) <= 0.05]
    if safe_pool:
        safe_row = max(safe_pool, key=lambda r: (float(r[speed_key]), -float(r["mean_lpips"])))
    else:
        best_lp = min(float(r["mean_lpips"]) for r in nonzero)
        near_best = [r for r in nonzero if float(r["mean_lpips"]) <= best_lp + 0.01]
        safe_row = min(near_best, key=lambda r: (float(r[speed_key]), float(r["mean_lpips"])))

    faster_pool = [r for r in rows if float(r[speed_key]) > float(safe_row[speed_key]) + 1e-4]
    if faster_pool:
        fast_ok = [r for r in faster_pool if float(r["mean_lpips"]) <= 0.08]
        if fast_ok:
            fast_row = max(fast_ok, key=lambda r: (float(r[speed_key]), -float(r["mean_lpips"])))
        else:
            fast_row = min(faster_pool, key=lambda r: (float(r["mean_lpips"]), -float(r[speed_key])))
    elif len(rows) >= 2:
        others = [r for r in rows if r is not safe_row]
        fast_row = max(others, key=lambda r: (float(r[speed_key]), -float(r["mean_lpips"])))
    else:
        fast_row = safe_row
    return safe_row, fast_row


def _resolve_existing_v2_cal(model: str, cfg: dict[str, Any], out_dir: Path) -> tuple[dict[str, Any] | None, str | None]:
    search_dirs: list[Path] = []
    if cfg.get("v2_run_dir"):
        search_dirs.append(Path(str(cfg["v2_run_dir"])).expanduser().resolve())
    search_dirs.append(out_dir.parent.resolve())
    if cfg.get("results_root"):
        search_dirs.append(Path(str(cfg["results_root"])).expanduser().resolve())

    cal_sid = "H1F_cal" if model == "flux2" else "H1Q_cal"
    for d in search_dirs:
        p1 = d / f"frozen_calibration_{model}.json"
        if p1.is_file():
            obj = json.loads(p1.read_text(encoding="utf-8"))
            if "online_cross" in obj and "teacache" in obj:
                return obj, str(p1)
        p2 = d / cal_sid / "result.json"
        if p2.is_file():
            raw = json.loads(p2.read_text(encoding="utf-8"))
            cal = raw.get("calibration")
            if isinstance(cal, dict) and "online_cross" in cal and "teacache" in cal:
                return cal, str(p2)
    return None, None


def _calibrate_h4b_flux2(
    pipe: Any,
    cases: list[dict[str, Any]],
    *,
    mode: str,
    existing_v2: dict[str, Any] | None,
    v2_src: str | None,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> dict[str, Any]:
    if existing_v2 is not None:
        v2_cal = dict(existing_v2)
        warmup_flux2_pipeline(pipe, cases[0], resolution=512)
    else:
        v2_cal = _calibrate_flux2(pipe, cases, mode=mode, lpips_m=lpips_m, dev=dev)
        v2_src = "calibrated_inline_cal12"

    sub_cases = cases[:2] if mode == "smoke" else cases[:6]
    # Native images + DBCache Fn residual trace on Cal12
    samples: list[dict[str, Any]] = []
    fn_traces: list[list[float]] = []
    probe_dc_cfg = DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=1, max_continuous_cached_steps=1, residual_diff_threshold=0.0)
    for c in sub_cases:
        imgs, hashes, h, w = resize_case_images(c, resolution=512)
        pr = str(c["s1_prompt"])
        with install_flux2_cachedit(pipe.transformer, cfg_spec=probe_dc_cfg, num_steps=4) as dc0:
            nat_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                num_inference_steps=4, seed=1, use_c1_cache=False, uninstrumented=True,
            )
        for tr in dc0.summary()["rel_l1_traces"].values():
            fn_traces.append(tr)
        samples.append(
            {
                "imgs": imgs,
                "hashes": hashes,
                "prompt": pr,
                "h": h,
                "w": w,
                "nat_img": nat_r["image"],
                "nat_tot": float(nat_r["timings"]["total_request_s"]),
            }
        )
        clean_cuda(dev)

    # 0. Re-calibrate TeaCache directly inside H4B_cal_F using fixed noisy-only trace
    tc_traces: list[list[float]] = []
    for s in samples:
        with install_flux2_teacache(
            pipe.transformer, rel_l1_thresh=0.0, coefficients=LINEAR_TEACACHE_COEFFS, num_steps=4
        ) as tc0:
            run_flux2_request(
                pipe, images=s["imgs"], image_hashes=s["hashes"], prompt=s["prompt"], height=s["h"], width=s["w"],
                num_inference_steps=4, seed=1, use_c1_cache=False, uninstrumented=True,
            )
        for tr in tc0.summary()["rel_l1_traces"].values():
            tc_traces.append(tr)
        clean_cuda(dev)

    tc_cands = suggest_teacache_candidates(tc_traces, is_flux2=True)
    if mode == "smoke":
        tc_cands = tc_cands[:3]
    tc_rows: list[dict[str, Any]] = []
    for th in tc_cands:
        lps, skips, spds = [], [], []
        for s in samples:
            r_tc = run_flux2_teacache(
                pipe, images=s["imgs"], image_hashes=s["hashes"], prompt=s["prompt"],
                height=s["h"], width=s["w"], seed=1, rel_l1_thresh=float(th), coefficients=LINEAR_TEACACHE_COEFFS,
            )
            lps.append(float(compute_image_metrics(s["nat_img"], r_tc["image"], lpips_metric=lpips_m)["lpips"] or 0.0))
            skips.append(float(r_tc["teacache_stats"]["skip_rate"]))
            spds.append(s["nat_tot"] / max(1e-6, float(r_tc["timings"]["total_request_s"])))
            clean_cuda(dev)
        tc_rows.append(
            {
                "thresh": round(float(th), 4),
                "mean_lpips": round(float(statistics.mean(lps)), 4),
                "mean_skip_rate": round(float(statistics.mean(skips)), 4),
                "mean_e2e_speedup": round(float(statistics.mean(spds)), 4),
            }
        )
    nonzero_tc = [r for r in tc_rows if r["mean_skip_rate"] > 0.0] or tc_rows
    tc_safe_pool = [r for r in nonzero_tc if r["mean_lpips"] <= 0.05]
    tc_safe_row = max(tc_safe_pool, key=lambda r: (r["mean_skip_rate"], -r["mean_lpips"])) if tc_safe_pool else min(nonzero_tc, key=lambda r: (r["mean_lpips"], -r["mean_skip_rate"]))
    tc_cons_row = min(tc_safe_pool, key=lambda r: (r["mean_lpips"], -r["mean_skip_rate"])) if tc_safe_pool else min(nonzero_tc, key=lambda r: (r["mean_lpips"], -r["mean_skip_rate"]))
    tc_faster_pool = [r for r in tc_rows if r["mean_skip_rate"] > tc_safe_row["mean_skip_rate"]]
    tc_fast_row = min(tc_faster_pool, key=lambda r: abs(r["mean_skip_rate"] - 0.50)) if tc_faster_pool else max(tc_rows, key=lambda r: (r["mean_skip_rate"], r["thresh"]))
    v2_cal["teacache"] = {
        "coefficients": list(LINEAR_TEACACHE_COEFFS),
        "safe_thresh": float(tc_safe_row["thresh"]),
        "conservative_thresh": float(tc_cons_row["thresh"]),
        "fast_thresh": float(tc_fast_row["thresh"]),
        "candidates_eval": tc_rows,
    }

    # 1. Cache-DiT sweep on Cal12
    dc_cands = suggest_cachedit_candidates(fn_traces, is_flux2=True)
    dc_rows: list[dict[str, Any]] = []
    for th in dc_cands:
        spec = DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=1, max_continuous_cached_steps=1, residual_diff_threshold=float(th))
        lps, skips, spds, macs = [], [], [], []
        for s in samples:
            r = run_flux2_cachedit(pipe, images=s["imgs"], image_hashes=s["hashes"], prompt=s["prompt"], height=s["h"], width=s["w"], seed=1, cfg_spec=spec)
            lps.append(float(compute_image_metrics(s["nat_img"], r["image"], lpips_metric=lpips_m)["lpips"] or 0.0))
            skips.append(float(r["cachedit_stats"]["skip_rate"]))
            macs.append(float(r["theoretical_macs_speedup"]))
            spds.append(s["nat_tot"] / max(1e-6, float(r["timings"]["total_request_s"])))
            clean_cuda(dev)
        dc_rows.append(
            {
                "thresh": round(float(th), 4),
                "mean_lpips": round(float(statistics.mean(lps)), 4),
                "mean_skip_rate": round(float(statistics.mean(skips)), 4),
                "mean_mac_speedup": round(float(statistics.mean(macs)), 4),
                "mean_e2e_speedup": round(float(statistics.mean(spds)), 4),
            }
        )
    dc_safe, dc_fast = _pick_safe_and_fast(dc_rows, speed_key="mean_mac_speedup", thresh_key="thresh")

    # 2. ToCa sweep on Cal12
    toca_grid = [(2, 0.35), (4, 0.35)] if mode == "smoke" else [(2, 0.50), (2, 0.35), (4, 0.35), (4, 0.20)]
    toca_rows: list[dict[str, Any]] = []
    n_tot_layers = len(pipe.transformer.transformer_blocks) + len(pipe.transformer.single_transformer_blocks)
    for ft, fr in toca_grid:
        tspec = ToCaConfig(num_steps=4, num_layers=n_tot_layers, fresh_ratio=float(fr), fresh_threshold=int(ft), warmup_steps=1)
        lps, macs, spds = [], [], []
        for s in samples:
            r = run_flux2_toca(pipe, images=s["imgs"], image_hashes=s["hashes"], prompt=s["prompt"], height=s["h"], width=s["w"], seed=1, cfg_spec=tspec)
            lps.append(float(compute_image_metrics(s["nat_img"], r["image"], lpips_metric=lpips_m)["lpips"] or 0.0))
            macs.append(float(r["theoretical_macs_speedup"]))
            spds.append(s["nat_tot"] / max(1e-6, float(r["timings"]["total_request_s"])))
            clean_cuda(dev)
        toca_rows.append(
            {
                "fresh_threshold": int(ft),
                "fresh_ratio": round(float(fr), 3),
                "mean_lpips": round(float(statistics.mean(lps)), 4),
                "mean_mac_speedup": round(float(statistics.mean(macs)), 4),
                "mean_e2e_speedup": round(float(statistics.mean(spds)), 4),
            }
        )
    tc_safe, tc_fast = _pick_safe_and_fast(toca_rows, speed_key="mean_mac_speedup", thresh_key="fresh_ratio")

    # 3. RegionE 4-step no-AVD sweep on Cal12
    reg_pths = (0.80, 0.90) if mode == "smoke" else (0.80, 0.85, 0.90)
    reg_rows: list[dict[str, Any]] = []
    for pth in reg_pths:
        lps, macs, spds, eds = [], [], [], []
        for s in samples:
            r = run_flux2_naive_regione(
                pipe, images=s["imgs"], image_hashes=s["hashes"], prompt=s["prompt"],
                height=s["h"], width=s["w"], seed=1, partition_threshold=float(pth), erosion_dilation=True,
            )
            lps.append(float(compute_image_metrics(s["nat_img"], r["image"], lpips_metric=lpips_m)["lpips"] or 0.0))
            macs.append(float(r["theoretical_macs_speedup"]))
            spds.append(s["nat_tot"] / max(1e-6, float(r["timings"]["total_request_s"])))
            eds.append(float(r["regione_stats"]["edited_ratio"]))
            clean_cuda(dev)
        reg_rows.append(
            {
                "partition_threshold": float(pth),
                "mean_lpips": round(float(statistics.mean(lps)), 4),
                "mean_edited_ratio": round(float(statistics.mean(eds)), 4),
                "mean_mac_speedup": round(float(statistics.mean(macs)), 4),
                "mean_e2e_speedup": round(float(statistics.mean(spds)), 4),
            }
        )
    reg_best, _ = _pick_safe_and_fast(reg_rows, speed_key="mean_mac_speedup", thresh_key="partition_threshold")

    return {
        **v2_cal,
        "v2_cal_source": v2_src,
        "cache_dit": {
            "base": DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=1, max_continuous_cached_steps=1).to_dict(),
            "safe_thresh": float(dc_safe["thresh"]),
            "fast_thresh": float(dc_fast["thresh"]),
            "candidates_eval": dc_rows,
        },
        "toca": {
            "base": ToCaConfig(
                num_steps=4,
                num_layers=n_tot_layers,
                fresh_threshold=int(tc_safe["fresh_threshold"]),
                warmup_steps=1,
            ).to_dict(),
            "safe_fresh_ratio": float(tc_safe["fresh_ratio"]),
            "safe_fresh_threshold": int(tc_safe["fresh_threshold"]),
            "fast_fresh_ratio": float(tc_fast["fresh_ratio"]),
            "fast_fresh_threshold": int(tc_fast["fresh_threshold"]),
            "warmup_steps": 1,
            "candidates_eval": toca_rows,
        },
        "regione": {
            "port": "4-step minimal without AVD",
            "partition_threshold": float(reg_best["partition_threshold"]),
            "erosion_dilation": True,
            "candidates_eval": reg_rows,
        },
    }


def _calibrate_h4b_qwen(
    rt: PerRefQwenSCARuntime,
    cases: list[dict[str, Any]],
    *,
    mode: str,
    existing_v2: dict[str, Any] | None,
    v2_src: str | None,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> dict[str, Any]:
    if existing_v2 is not None:
        v2_cal = dict(existing_v2)
        warmup_qwen_runtime(rt, cases[0])
    else:
        v2_cal = _calibrate_qwen(rt, cases, mode=mode, lpips_m=lpips_m, dev=dev)
        v2_src = "calibrated_inline_cal12"

    sub_cases = cases[:2] if mode == "smoke" else cases[:4]
    samples: list[dict[str, Any]] = []
    fn_traces: list[list[float]] = []
    probe_dc_cfg = DBCacheConfig(fn_blocks=6, bn_blocks=6, max_warmup_steps=4, max_continuous_cached_steps=3, residual_diff_threshold=0.0)
    for c in sub_cases:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        pr = str(c["s1_prompt"])
        nat_sched = build_qwen_schedule("Native", len(imgs))
        with install_qwen_cachedit(rt.model, cfg_spec=probe_dc_cfg, num_steps=28, cfg=(rt.cfg > 1.0)) as dc0:
            nat_im, _, nat_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=1,
                use_c1_cache=False, use_c2_vit_cache=False, uninstrumented=True,
            )
        assert nat_im is not None
        for tr in dc0.summary()["rel_l1_traces"].values():
            fn_traces.append(tr)
        samples.append(
            {
                "imgs": imgs,
                "hashes": hashes,
                "prompt": pr,
                "nat_img": nat_im,
                "nat_tot": float(nat_st["timings"]["total_request_s"]),
            }
        )
        clean_cuda(dev)

    # 0. Re-calibrate TeaCache directly inside H4B_cal_Q using fixed noisy-only trace
    tc_traces: list[list[float]] = []
    for s in samples:
        nat_sched = build_qwen_schedule("Native", len(s["imgs"]))
        with install_qwen_teacache(
            rt.model, rel_l1_thresh=0.0, coefficients=LINEAR_TEACACHE_COEFFS, num_steps=28, cfg=(rt.cfg > 1.0)
        ) as tc0:
            rt.generate(
                s["imgs"], s["prompt"], image_hashes=s["hashes"], schedule=nat_sched, seed=1,
                use_c1_cache=False, use_c2_vit_cache=False, uninstrumented=True,
            )
        for tr in tc0.summary()["rel_l1_traces"].values():
            tc_traces.append(tr)
        clean_cuda(dev)

    tc_cands = suggest_teacache_candidates(tc_traces, is_flux2=False)
    if mode == "smoke":
        tc_cands = tc_cands[:3]
    tc_rows: list[dict[str, Any]] = []
    for th in tc_cands:
        lps, skips, spds = [], [], []
        for s in samples:
            im_tc, st_tc = run_qwen_teacache(
                rt, images=s["imgs"], image_hashes=s["hashes"], prompt=s["prompt"],
                seed=1, rel_l1_thresh=float(th), coefficients=LINEAR_TEACACHE_COEFFS,
            )
            assert im_tc is not None
            lps.append(float(compute_image_metrics(s["nat_img"], im_tc, lpips_metric=lpips_m)["lpips"] or 0.0))
            skips.append(float(st_tc["teacache_stats"]["skip_rate"]))
            spds.append(s["nat_tot"] / max(1e-6, float(st_tc["timings"]["total_request_s"])))
            clean_cuda(dev)
        tc_rows.append(
            {
                "thresh": round(float(th), 4),
                "mean_lpips": round(float(statistics.mean(lps)), 4),
                "mean_skip_rate": round(float(statistics.mean(skips)), 4),
                "mean_e2e_speedup": round(float(statistics.mean(spds)), 4),
            }
        )
    nonzero_tc = [r for r in tc_rows if r["mean_skip_rate"] > 0.0] or tc_rows
    tc_safe_pool = [r for r in nonzero_tc if r["mean_lpips"] <= 0.05]
    tc_safe_row = max(tc_safe_pool, key=lambda r: (r["mean_skip_rate"], -r["mean_lpips"])) if tc_safe_pool else min(nonzero_tc, key=lambda r: (r["mean_lpips"], -r["mean_skip_rate"]))
    tc_cons_row = min(tc_safe_pool, key=lambda r: (r["mean_lpips"], -r["mean_skip_rate"])) if tc_safe_pool else min(nonzero_tc, key=lambda r: (r["mean_lpips"], -r["mean_skip_rate"]))
    tc_faster_pool = [r for r in tc_rows if r["mean_skip_rate"] > tc_safe_row["mean_skip_rate"]]
    tc_fast_row = min(tc_faster_pool, key=lambda r: abs(r["mean_skip_rate"] - 0.45)) if tc_faster_pool else max(tc_rows, key=lambda r: (r["mean_skip_rate"], r["thresh"]))
    v2_cal["teacache"] = {
        "coefficients": list(LINEAR_TEACACHE_COEFFS),
        "safe_thresh": float(tc_safe_row["thresh"]),
        "conservative_thresh": float(tc_cons_row["thresh"]),
        "fast_thresh": float(tc_fast_row["thresh"]),
        "candidates_eval": tc_rows,
    }

    # 1. Cache-DiT sweep on Cal12
    dc_cands = suggest_cachedit_candidates(fn_traces, is_flux2=False)
    dc_rows: list[dict[str, Any]] = []
    for th in dc_cands:
        spec = DBCacheConfig(fn_blocks=6, bn_blocks=6, max_warmup_steps=4, max_continuous_cached_steps=3, residual_diff_threshold=float(th))
        lps, skips, spds, macs = [], [], [], []
        for s in samples:
            im, st = run_qwen_cachedit(rt, images=s["imgs"], image_hashes=s["hashes"], prompt=s["prompt"], seed=1, cfg_spec=spec)
            assert im is not None
            lps.append(float(compute_image_metrics(s["nat_img"], im, lpips_metric=lpips_m)["lpips"] or 0.0))
            skips.append(float(st["cachedit_stats"]["skip_rate"]))
            macs.append(float(st["theoretical_macs_speedup"]))
            spds.append(s["nat_tot"] / max(1e-6, float(st["timings"]["total_request_s"])))
            clean_cuda(dev)
        dc_rows.append(
            {
                "thresh": round(float(th), 4),
                "mean_lpips": round(float(statistics.mean(lps)), 4),
                "mean_skip_rate": round(float(statistics.mean(skips)), 4),
                "mean_mac_speedup": round(float(statistics.mean(macs)), 4),
                "mean_e2e_speedup": round(float(statistics.mean(spds)), 4),
            }
        )
    dc_safe, dc_fast = _pick_safe_and_fast(dc_rows, speed_key="mean_mac_speedup", thresh_key="thresh")

    # 2. ToCa sweep on Cal12
    toca_grid = [(2, 0.35), (4, 0.35)] if mode == "smoke" else [(2, 0.50), (2, 0.35), (3, 0.50), (3, 0.35), (4, 0.35), (4, 0.20)]
    toca_rows: list[dict[str, Any]] = []
    for ft, fr in toca_grid:
        tspec = ToCaConfig(num_steps=28, num_layers=rt.n_layers, fresh_ratio=float(fr), fresh_threshold=int(ft), warmup_steps=4)
        lps, macs, spds = [], [], []
        for s in samples:
            im, st = run_qwen_toca(rt, images=s["imgs"], image_hashes=s["hashes"], prompt=s["prompt"], seed=1, cfg_spec=tspec)
            assert im is not None
            lps.append(float(compute_image_metrics(s["nat_img"], im, lpips_metric=lpips_m)["lpips"] or 0.0))
            macs.append(float(st["theoretical_macs_speedup"]))
            spds.append(s["nat_tot"] / max(1e-6, float(st["timings"]["total_request_s"])))
            clean_cuda(dev)
        toca_rows.append(
            {
                "fresh_threshold": int(ft),
                "fresh_ratio": round(float(fr), 3),
                "mean_lpips": round(float(statistics.mean(lps)), 4),
                "mean_mac_speedup": round(float(statistics.mean(macs)), 4),
                "mean_e2e_speedup": round(float(statistics.mean(spds)), 4),
            }
        )
    toca_safe, toca_fast = _pick_safe_and_fast(toca_rows, speed_key="mean_mac_speedup", thresh_key="fresh_ratio")

    # 3. RegionE sweep on Cal12 (5 conservative-to-fast configs)
    reg_candidates = [
        RegionEConfig(num_inference_steps=28, warmup_step=12, post_step=2, refresh_steps=(20,), partition_threshold=0.90, cache_threshold=0.02, erosion_dilation=True, enable_avd=False, max_consecutive_avd_skips=2),
        RegionEConfig(num_inference_steps=28, warmup_step=10, post_step=2, refresh_steps=(18,), partition_threshold=0.88, cache_threshold=0.02, erosion_dilation=True, enable_avd=False, max_consecutive_avd_skips=2),
        RegionEConfig(num_inference_steps=28, warmup_step=8, post_step=2, refresh_steps=(16, 22), partition_threshold=0.88, cache_threshold=0.02, erosion_dilation=True, enable_avd=True, max_consecutive_avd_skips=2),
        RegionEConfig(num_inference_steps=28, warmup_step=6, post_step=2, refresh_steps=(16,), partition_threshold=0.85, cache_threshold=0.02, erosion_dilation=True, enable_avd=True, max_consecutive_avd_skips=2),
        RegionEConfig(num_inference_steps=28, warmup_step=6, post_step=2, refresh_steps=(16,), partition_threshold=0.80, cache_threshold=0.03, erosion_dilation=True, enable_avd=True, max_consecutive_avd_skips=2),
    ]
    if mode == "smoke":
        reg_candidates = [reg_candidates[0], reg_candidates[3]]
    reg_rows: list[dict[str, Any]] = []
    for rspec in reg_candidates:
        lps, macs, spds, eds = [], [], [], []
        for s in samples:
            im, st = run_qwen_naive_regione(rt, images=s["imgs"], image_hashes=s["hashes"], prompt=s["prompt"], seed=1, cfg_spec=rspec)
            lps.append(float(compute_image_metrics(s["nat_img"], im, lpips_metric=lpips_m)["lpips"] or 0.0))
            macs.append(float(st["theoretical_macs_speedup"]))
            spds.append(s["nat_tot"] / max(1e-6, float(st["timings"]["total_request_s"])))
            eds.append(float(st["regione_stats"]["edited_ratio"]))
            clean_cuda(dev)
        reg_rows.append(
            {
                "label": f"w{rspec.warmup_step}_p{rspec.partition_threshold:.2f}_c{rspec.cache_threshold:.2f}_avd{int(rspec.enable_avd)}",
                "cfg": rspec.to_dict(),
                "partition_threshold": float(rspec.partition_threshold),
                "cache_threshold": float(rspec.cache_threshold),
                "mean_lpips": round(float(statistics.mean(lps)), 4),
                "mean_edited_ratio": round(float(statistics.mean(eds)), 4),
                "mean_mac_speedup": round(float(statistics.mean(macs)), 4),
                "mean_e2e_speedup": round(float(statistics.mean(spds)), 4),
            }
        )
    reg_safe, reg_fast = _pick_safe_and_fast(reg_rows, speed_key="mean_mac_speedup", thresh_key="cache_threshold")

    return {
        **v2_cal,
        "v2_cal_source": v2_src,
        "cache_dit": {
            "base": DBCacheConfig(fn_blocks=6, bn_blocks=6, max_warmup_steps=4, max_continuous_cached_steps=3).to_dict(),
            "safe_thresh": float(dc_safe["thresh"]),
            "fast_thresh": float(dc_fast["thresh"]),
            "candidates_eval": dc_rows,
        },
        "toca": {
            "base": ToCaConfig(
                num_steps=28,
                num_layers=rt.n_layers,
                fresh_threshold=int(toca_safe["fresh_threshold"]),
                warmup_steps=4,
            ).to_dict(),
            "safe_fresh_ratio": float(toca_safe["fresh_ratio"]),
            "safe_fresh_threshold": int(toca_safe["fresh_threshold"]),
            "fast_fresh_ratio": float(toca_fast["fresh_ratio"]),
            "fast_fresh_threshold": int(toca_fast["fresh_threshold"]),
            "warmup_steps": 4,
            "candidates_eval": toca_rows,
        },
        "regione": {
            "safe_cfg": dict(reg_safe["cfg"]),
            "fast_cfg": dict(reg_fast["cfg"]),
            "candidates_eval": reg_rows,
        },
    }


def aggregate_h4_eval_rows(rows: list[dict[str, Any]], *, model_label: str, split_label: str) -> dict[str, Any]:
    """Compute per-arm summary with 95% CIs, category breakdown, and paired AlgoOnly/FullSystem vs baselines."""
    by_arm: dict[str, list[dict[str, Any]]] = {}
    by_pt_arm: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)
        by_pt_arm[(r["eval_id"], r["arm"])] = r

    arm_summary: list[dict[str, Any]] = []
    for arm in H4_ARMS_ORDER:
        items = by_arm.get(arm, [])
        if not items:
            continue
        lps = [float(x["lpips"]) for x in items if x.get("lpips") is not None]
        psnr_info = summarize_psnr_mse(
            [float(x["psnr"]) for x in items if x.get("psnr") is not None],
            mse_values=([float(x["mse"]) for x in items] if all(x.get("mse") is not None for x in items) else None),
        )
        lp_by_c: dict[str, list[float]] = {}
        spd_by_c: dict[str, list[float]] = {}
        dct_by_c: dict[str, list[float]] = {}
        dci_by_c: dict[str, list[float]] = {}
        dcmin_by_c: dict[str, list[float]] = {}
        for x in items:
            cid = str(x["case_id"])
            if x.get("lpips") is not None:
                lp_by_c.setdefault(cid, []).append(float(x["lpips"]))
            spd_by_c.setdefault(cid, []).append(float(x["e2e_speedup"]))
            if x.get("delta_clip_t") is not None:
                dct_by_c.setdefault(cid, []).append(float(x["delta_clip_t"]))
            if x.get("delta_mean_ref_clip_i") is not None:
                dci_by_c.setdefault(cid, []).append(float(x["delta_mean_ref_clip_i"]))
            if x.get("delta_min_ref_clip_i") is not None:
                dcmin_by_c.setdefault(cid, []).append(float(x["delta_min_ref_clip_i"]))
        macs = [float(x["mac_speedup"]) for x in items]
        pass05 = sum(1 for v in lps if v <= 0.05)
        fb_n = sum(1 for x in items if x.get("fallback_mode") in ("late25", "full_fresh"))
        arm_summary.append(
            {
                "arm": arm,
                "n": len(items),
                "psnr_mean": psnr_info["mse_psnr"],
                "mse_psnr": psnr_info["mse_psnr"],
                "finite_psnr": psnr_info["finite_psnr"],
                "exact_match_rate": psnr_info["exact_match_rate"],
                "lpips_ci": cluster_bootstrap_ci(lp_by_c),
                "lpips_pass_05": f"{pass05}/{len(lps)}",
                "delta_clip_t_ci": cluster_bootstrap_ci(dct_by_c),
                "delta_mean_ref_clip_i_ci": cluster_bootstrap_ci(dci_by_c),
                "delta_min_ref_clip_i_ci": cluster_bootstrap_ci(dcmin_by_c),
                "mac_speedup_mean": round(float(statistics.mean(macs)), 4),
                "e2e_speedup_ci": cluster_bootstrap_ci(spd_by_c),
                "total_s_mean": round(float(statistics.mean(float(x["total_request_s"]) for x in items)), 4),
                "fallback_rate": round(fb_n / max(1, len(items)), 3),
            }
        )

    categories = sorted({str(r.get("category", "")) for r in rows if r.get("category")})
    cat_arms = ("Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem", "TeaCache-Safe", "CacheDiT-Safe", "ToCa-Safe", "RegionE-Safe", "RegionE-4Step-NoAVD")
    by_cat: list[dict[str, Any]] = []
    for cat in categories:
        for arm in cat_arms:
            sub = [r for r in rows if r.get("category") == cat and r.get("arm") == arm]
            if not sub:
                continue
            lps = [float(x["lpips"]) for x in sub if x.get("lpips") is not None]
            spds = [float(x["e2e_speedup"]) for x in sub]
            by_cat.append(
                {
                    "category": cat,
                    "arm": arm,
                    "n": len(sub),
                    "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
                    "mean_e2e_speedup": round(float(statistics.mean(spds)), 4),
                }
            )

    eval_ids = sorted({r["eval_id"] for r in rows})
    paired_deltas: dict[str, Any] = {}
    for ours in ("Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem"):
        for base in ("TeaCache-Safe", "CacheDiT-Safe", "ToCa-Safe", "RegionE-Safe", "RegionE-4Step-NoAVD"):
            dlps_c: dict[str, list[float]] = {}
            dspds_c: dict[str, list[float]] = {}
            n_pairs = 0
            for eid in eval_ids:
                ro = by_pt_arm.get((eid, ours))
                rb = by_pt_arm.get((eid, base))
                if ro is None or rb is None:
                    continue
                cid = str(ro["case_id"])
                if ro.get("lpips") is not None and rb.get("lpips") is not None:
                    dlps_c.setdefault(cid, []).append(float(ro["lpips"]) - float(rb["lpips"]))
                dspds_c.setdefault(cid, []).append(float(ro["e2e_speedup"]) - float(rb["e2e_speedup"]))
                n_pairs += 1
            if n_pairs > 0:
                paired_deltas[f"{ours}_vs_{base}"] = {
                    "n": n_pairs,
                    "delta_lpips_ci": cluster_bootstrap_ci(dlps_c),
                    "delta_e2e_speedup_ci": cluster_bootstrap_ci(dspds_c),
                }

    worst_cases: dict[str, list[dict[str, Any]]] = {}
    for w_arm in ("Online-PerRef-FullSystem", "CacheDiT-Safe"):
        cand = sorted(
            [r for r in rows if r.get("arm") == w_arm and r.get("lpips") is not None],
            key=lambda x: -float(x["lpips"]),
        )[:5]
        if cand:
            worst_cases[w_arm] = [
                {
                    "eval_id": x["eval_id"],
                    "case_id": x["case_id"],
                    "category": x.get("category", ""),
                    "lpips": x["lpips"],
                    "psnr": x["psnr"],
                    "e2e_speedup": x["e2e_speedup"],
                    "fallback_mode": x.get("fallback_mode"),
                }
                for x in cand
            ]

    return {
        "model": model_label,
        "split": split_label,
        "baseline_regime": "Calibrated-Naive (pure-PyTorch native diffusers, no system opts)",
        "n_cases": len({r["case_id"] for r in rows}),
        "n_eval_points": len(eval_ids),
        "arm_summary": arm_summary,
        "category_breakdown": by_cat,
        "paired_deltas": paired_deltas,
        "worst_cases": worst_cases,
    }


def _flux2_eval_split(
    pipe: Any,
    cases: list[dict[str, Any]],
    cal: dict[str, Any],
    *,
    split_label: str,
    fast_arms: bool,
    n_prompts: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
    tc_coeffs = tuple(float(x) for x in cal["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))
    tc_safe = float(cal["teacache"]["safe_thresh"])
    dc_base = cal["cache_dit"]["base"]
    dc_safe = DBCacheConfig(fn_blocks=dc_base["fn_blocks"], bn_blocks=dc_base["bn_blocks"], max_warmup_steps=dc_base["max_warmup_steps"], max_continuous_cached_steps=dc_base["max_continuous_cached_steps"], residual_diff_threshold=float(cal["cache_dit"]["safe_thresh"]))
    dc_fast = DBCacheConfig(fn_blocks=dc_base["fn_blocks"], bn_blocks=dc_base["bn_blocks"], max_warmup_steps=dc_base["max_warmup_steps"], max_continuous_cached_steps=dc_base["max_continuous_cached_steps"], residual_diff_threshold=float(cal["cache_dit"]["fast_thresh"]))
    toca_base = cal["toca"]["base"]
    toca_safe = ToCaConfig(
        num_steps=4,
        num_layers=toca_base["num_layers"],
        fresh_ratio=float(cal["toca"]["safe_fresh_ratio"]),
        fresh_threshold=int(cal["toca"].get("safe_fresh_threshold", toca_base["fresh_threshold"])),
        warmup_steps=cal["toca"].get("warmup_steps", toca_base.get("warmup_steps")),
    )
    toca_fast = ToCaConfig(
        num_steps=4,
        num_layers=toca_base["num_layers"],
        fresh_ratio=float(cal["toca"]["fast_fresh_ratio"]),
        fresh_threshold=int(cal["toca"].get("fast_fresh_threshold", toca_base["fresh_threshold"])),
        warmup_steps=cal["toca"].get("warmup_steps", toca_base.get("warmup_steps")),
    )
    reg_pth = float(cal["regione"]["partition_threshold"])

    rows: list[dict[str, Any]] = []
    for c_i, c in enumerate(cases):
        imgs, hashes, h, w = resize_case_images(c, resolution=512)
        k_refs = len(imgs)
        # Anchor captures for Online-PerRef: BF16 bank for AlgoOnly, packed INT8 + C1 for FullSystem
        cap_bf16 = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=str(c["p1_prompt"]), height=h, width=w,
            num_inference_steps=4, seed=0, use_c1_cache=False,
            capture_steps=FLUX2_REUSE_STEPS, capture_dtype="bf16", packed_int8=False,
            capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
        )
        bank_bf16 = cap_bf16["capture_bank"]
        sk_bf16 = cap_bf16["sketch_bank"]
        c1 = Flux2C1Cache()
        cap_int8 = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=str(c["p1_prompt"]), height=h, width=w,
            num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
            capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
            capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
        )
        bank_int8 = cap_int8["capture_bank"]
        sk_int8 = cap_int8["sketch_bank"]
        assert bank_bf16 is not None and sk_bf16 is not None and bank_int8 is not None and sk_int8 is not None

        if split_label == "Final36":
            prompts = synthesize_r3_prompts(c)[:n_prompts]
            seeds = [1 + i for i in range(len(prompts))]
            eids = [f"{c['id']}_r{i + 1}" for i in range(len(prompts))]
            r_nums: list[int | None] = [i + 1 for i in range(len(prompts))]
        else:
            pkeys = ["s1_prompt"] if n_prompts == 1 else ["s1_prompt", "s2_prompt"]
            prompts = [str(c[k]) for k in pkeys]
            seeds = [1 + i for i in range(len(prompts))]
            eids = [f"{c['id']}_p{i + 1}" for i in range(len(prompts))]
            r_nums = [None for _ in prompts]

        for eval_id, pr, ev_seed, round_num in zip(eids, prompts, seeds, r_nums):
            nat_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                num_inference_steps=4, seed=ev_seed, use_c1_cache=False, uninstrumented=True,
            )
            nat_img = nat_r["image"]
            nat_tot = float(nat_r["timings"]["total_request_s"])
            nat_ct = clip_m.text_image_sim(nat_img, pr) if clip_m.available else None
            nat_ci = clip_m.per_ref_subject_sims(nat_img, imgs) if clip_m.available else None

            def _rec(arm_lbl: str, rdict: dict[str, Any]) -> None:
                qm = compute_full_quality_metrics(
                    nat_img, rdict["image"], prompt=pr, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m,
                    cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci,
                )
                dec = rdict.get("online_decision") or {}
                tot_s = float(rdict["timings"]["total_request_s"])
                rows.append(
                    {
                        "eval_id": eval_id,
                        "round_idx": round_num,
                        "case_id": c["id"],
                        "category": c.get("task_type", ""),
                        "k_refs": k_refs,
                        "seed": ev_seed,
                        "arm": arm_lbl,
                        "fallback_mode": dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"),
                        "mse": float(qm["mse"]),
                        "psnr": round(float(qm["psnr"]), 3),
                        "ssim": round(float(qm["ssim"]), 4),
                        "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                        "delta_clip_t": qm["delta_clip_t"],
                        "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                        "delta_min_ref_clip_i": qm["delta_min_ref_clip_i"],
                        "mac_speedup": round(float(rdict["theoretical_macs_speedup"]), 4),
                        "total_request_s": round(tot_s, 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
                    }
                )

            _rec("Native", nat_r)
            obs_algo = make_gpu_observer(cross_cfg, [sk_bf16], k_refs, dev)
            algo_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                num_inference_steps=4, seed=ev_seed, use_c1_cache=False,
                supply_mode="resident", cross_bank=bank_bf16, online_observer=obs_algo,
            )
            _rec("Online-PerRef-AlgoOnly", algo_r)

            obs_full = make_gpu_observer(cross_cfg, [sk_int8], k_refs, dev)
            full_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                num_inference_steps=4, seed=ev_seed, use_c1_cache=True, c1_cache=c1,
                supply_mode="async_h2d_int8", cross_bank=bank_int8, packed_int8=True, online_observer=obs_full,
            )
            _rec("Online-PerRef-FullSystem", full_r)

            _rec("TeaCache-Safe", run_flux2_teacache(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=ev_seed, rel_l1_thresh=tc_safe, coefficients=tc_coeffs))
            _rec("CacheDiT-Safe", run_flux2_cachedit(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=ev_seed, cfg_spec=dc_safe))
            if fast_arms:
                _rec("CacheDiT-Fast", run_flux2_cachedit(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=ev_seed, cfg_spec=dc_fast))
            _rec("ToCa-Safe", run_flux2_toca(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=ev_seed, cfg_spec=toca_safe))
            if fast_arms:
                _rec("ToCa-Fast", run_flux2_toca(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=ev_seed, cfg_spec=toca_fast))
            _rec("RegionE-4Step-NoAVD", run_flux2_naive_regione(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=ev_seed, partition_threshold=reg_pth, erosion_dilation=True))
            clean_cuda(dev)

        bank_bf16.clear()
        sk_bf16.clear()
        bank_int8.clear()
        sk_int8.clear()
        clean_cuda(dev)

    return rows, aggregate_h4_eval_rows(rows, model_label="flux2-klein-4b", split_label=split_label)


def _flux2_r5_sessions(
    pipe: Any,
    cases: list[dict[str, Any]],
    cal: dict[str, Any],
    *,
    n_rounds: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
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

    rows: list[dict[str, Any]] = []
    for c in cases:
        imgs, hashes, h, w = resize_case_images(c, resolution=512)
        k_refs = len(imgs)
        prompts = synthesize_r5_prompts(c)[:n_rounds]

        nat_imgs, nat_times, nat_ct, nat_ci = [], [], [], []
        for r_i, pr in enumerate(prompts):
            nr = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                num_inference_steps=4, seed=r_i, use_c1_cache=False, uninstrumented=True,
            )
            nat_imgs.append(nr["image"])
            nat_times.append(float(nr["timings"]["total_request_s"]))
            nat_ct.append(clip_m.text_image_sim(nr["image"], pr) if clip_m.available else None)
            nat_ci.append(clip_m.per_ref_subject_sims(nr["image"], imgs) if clip_m.available else None)
            clean_cuda(dev)

        cap_bf = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=prompts[0], height=h, width=w,
            num_inference_steps=4, seed=0, use_c1_cache=False,
            capture_steps=FLUX2_REUSE_STEPS, capture_dtype="bf16", packed_int8=False,
            capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
        )
        c1 = Flux2C1Cache()
        cap_i8 = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=prompts[0], height=h, width=w,
            num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
            capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
            capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
        )
        bank_bf, sk_bf = cap_bf["capture_bank"], cap_bf["sketch_bank"]
        bank_i8, sk_i8 = cap_i8["capture_bank"], cap_i8["sketch_bank"]
        r0_bf_t = float(cap_bf["timings"]["total_request_s"])
        r0_i8_t = float(cap_i8["timings"]["total_request_s"])
        assert bank_bf is not None and sk_bf is not None and bank_i8 is not None and sk_i8 is not None
        cum_nat = float(sum(nat_times))

        arms = ("Native", "Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem", "TeaCache-Safe", "CacheDiT-Safe", "ToCa-Safe", "RegionE-4Step-NoAVD")
        for arm in arms:
            if arm == "Native":
                rows.append(
                    {
                        "model": "flux2-klein-4b", "case_id": c["id"], "k_refs": k_refs, "rounds": n_rounds,
                        "arm": arm, "cum_total_s": round(cum_nat, 3), "amortized_speedup": 1.0,
                        "break_even_round": None, "mean_lpips": 0.0, "worst_lpips": 0.0, "fallback_rate": 0.0,
                    }
                )
                continue

            arm_times, lps, fb_cnt = [], [], 0
            start_r = 0
            if arm == "Online-PerRef-AlgoOnly":
                arm_times.append(r0_bf_t)
                start_r = 1
            elif arm == "Online-PerRef-FullSystem":
                arm_times.append(r0_i8_t)
                start_r = 1

            for r_i in range(start_r, n_rounds):
                pr = prompts[r_i]
                if arm == "Online-PerRef-AlgoOnly":
                    res = run_flux2_request(
                        pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                        num_inference_steps=4, seed=r_i, use_c1_cache=False,
                        supply_mode="resident", cross_bank=bank_bf, online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev),
                    )
                elif arm == "Online-PerRef-FullSystem":
                    res = run_flux2_request(
                        pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                        num_inference_steps=4, seed=r_i, use_c1_cache=True, c1_cache=c1,
                        supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                        online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev),
                    )
                elif arm == "TeaCache-Safe":
                    res = run_flux2_teacache(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=r_i, rel_l1_thresh=tc_safe, coefficients=tc_coeffs)
                elif arm == "CacheDiT-Safe":
                    res = run_flux2_cachedit(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=r_i, cfg_spec=dc_safe)
                elif arm == "ToCa-Safe":
                    res = run_flux2_toca(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=r_i, cfg_spec=toca_safe)
                else:
                    res = run_flux2_naive_regione(pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w, seed=r_i, partition_threshold=reg_pth, erosion_dilation=True)

                arm_times.append(float(res["timings"]["total_request_s"]))
                dec = res.get("online_decision") or {}
                if dec.get("fallback_mode") in ("late25", "full_fresh"):
                    fb_cnt += 1
                qm = compute_image_metrics(nat_imgs[r_i], res["image"], lpips_metric=lpips_m)
                if qm["lpips"] is not None:
                    lps.append(float(qm["lpips"]))
                clean_cuda(dev)

            cum_a = float(sum(arm_times))
            rows.append(
                {
                    "model": "flux2-klein-4b", "case_id": c["id"], "k_refs": k_refs, "rounds": n_rounds,
                    "arm": arm, "cum_total_s": round(cum_a, 3), "amortized_speedup": round(cum_nat / max(1e-6, cum_a), 4),
                    "break_even_round": _compute_break_even(arm_times, nat_times),
                    "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
                    "worst_lpips": round(float(max(lps)), 4) if lps else None,
                    "fallback_rate": round(fb_cnt / max(1, n_rounds - start_r), 3),
                }
            )
        bank_bf.clear()
        sk_bf.clear()
        bank_i8.clear()
        sk_i8.clear()
        clean_cuda(dev)
    return rows


def _qwen_eval_split(
    rt: PerRefQwenSCARuntime,
    cases: list[dict[str, Any]],
    cal: dict[str, Any],
    *,
    split_label: str,
    fast_arms: bool,
    n_prompts: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
    tc_coeffs = tuple(float(x) for x in cal["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))
    tc_safe = float(cal["teacache"]["safe_thresh"])
    dc_b = cal["cache_dit"]["base"]
    dc_safe = DBCacheConfig(fn_blocks=dc_b["fn_blocks"], bn_blocks=dc_b["bn_blocks"], max_warmup_steps=dc_b["max_warmup_steps"], max_continuous_cached_steps=dc_b["max_continuous_cached_steps"], residual_diff_threshold=float(cal["cache_dit"]["safe_thresh"]))
    dc_fast = DBCacheConfig(fn_blocks=dc_b["fn_blocks"], bn_blocks=dc_b["bn_blocks"], max_warmup_steps=dc_b["max_warmup_steps"], max_continuous_cached_steps=dc_b["max_continuous_cached_steps"], residual_diff_threshold=float(cal["cache_dit"]["fast_thresh"]))
    toca_b = cal["toca"]["base"]
    toca_safe = ToCaConfig(
        num_steps=28,
        num_layers=rt.n_layers,
        fresh_ratio=float(cal["toca"]["safe_fresh_ratio"]),
        fresh_threshold=int(cal["toca"].get("safe_fresh_threshold", toca_b["fresh_threshold"])),
        warmup_steps=cal["toca"].get("warmup_steps", toca_b.get("warmup_steps")),
    )
    toca_fast = ToCaConfig(
        num_steps=28,
        num_layers=rt.n_layers,
        fresh_ratio=float(cal["toca"]["fast_fresh_ratio"]),
        fresh_threshold=int(cal["toca"].get("fast_fresh_threshold", toca_b["fresh_threshold"])),
        warmup_steps=cal["toca"].get("warmup_steps", toca_b.get("warmup_steps")),
    )
    rs_d = cal["regione"]["safe_cfg"]
    rf_d = cal["regione"]["fast_cfg"]
    reg_safe = RegionEConfig(
        num_inference_steps=28, warmup_step=int(rs_d["warmup_step"]), post_step=int(rs_d["post_step"]),
        refresh_steps=tuple(int(x) for x in rs_d["refresh_steps"]), partition_threshold=float(rs_d["partition_threshold"]),
        cache_threshold=float(rs_d["cache_threshold"]), erosion_dilation=bool(rs_d["erosion_dilation"]),
        enable_avd=bool(rs_d["enable_avd"]), max_consecutive_avd_skips=int(rs_d.get("max_consecutive_avd_skips", 2)),
    )
    reg_fast = RegionEConfig(
        num_inference_steps=28, warmup_step=int(rf_d["warmup_step"]), post_step=int(rf_d["post_step"]),
        refresh_steps=tuple(int(x) for x in rf_d["refresh_steps"]), partition_threshold=float(rf_d["partition_threshold"]),
        cache_threshold=float(rf_d["cache_threshold"]), erosion_dilation=bool(rf_d["erosion_dilation"]),
        enable_avd=bool(rf_d["enable_avd"]), max_consecutive_avd_skips=int(rf_d.get("max_consecutive_avd_skips", 2)),
    )

    rows: list[dict[str, Any]] = []
    for c in cases:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        nat_sched = build_qwen_schedule("Native", k_refs)

        _, bank_bf, st_bf = rt.generate(
            imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=nat_sched,
            capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="bf16", packed_int8=False,
            use_c1_cache=False, use_c2_vit_cache=False, seed=0,
            capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
        )
        sk_bf = st_bf["sketch_bank"]
        fe = QwenZeroDriftFrontendCache()
        _, bank_i8, st_i8 = rt.generate(
            imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=nat_sched,
            capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
        )
        sk_i8 = st_i8["sketch_bank"]
        assert bank_bf is not None and sk_bf is not None and bank_i8 is not None and sk_i8 is not None

        if split_label == "Final36":
            prompts = synthesize_r3_prompts(c)[:n_prompts]
            seeds = [1 + i for i in range(len(prompts))]
            eids = [f"{c['id']}_r{i + 1}" for i in range(len(prompts))]
            r_nums_q: list[int | None] = [i + 1 for i in range(len(prompts))]
        else:
            pkeys = ["s1_prompt"] if n_prompts == 1 else ["s1_prompt", "s2_prompt"]
            prompts = [str(c[k]) for k in pkeys]
            seeds = [1 + i for i in range(len(prompts))]
            eids = [f"{c['id']}_p{i + 1}" for i in range(len(prompts))]
            r_nums_q = [None for _ in prompts]

        for eval_id, pr, ev_seed, round_num in zip(eids, prompts, seeds, r_nums_q):
            nat_im, _, nat_st = rt.generate(imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=ev_seed, uninstrumented=True)
            assert nat_im is not None
            nat_tot = float(nat_st["timings"]["total_request_s"])
            nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
            nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

            def _rec(arm_lbl: str, im_r: Any, st_r: dict[str, Any]) -> None:
                assert im_r is not None
                qm = compute_full_quality_metrics(
                    nat_im, im_r, prompt=pr, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m,
                    cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci,
                )
                dec = st_r.get("online_decision") or {}
                tot_s = float(st_r["timings"]["total_request_s"])
                rows.append(
                    {
                        "eval_id": eval_id, "round_idx": round_num, "case_id": c["id"], "category": c.get("task_type", ""),
                        "k_refs": k_refs, "seed": ev_seed, "arm": arm_lbl,
                        "fallback_mode": dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"),
                        "mse": float(qm["mse"]),
                        "psnr": round(float(qm["psnr"]), 3), "ssim": round(float(qm["ssim"]), 4),
                        "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                        "delta_clip_t": qm["delta_clip_t"],
                        "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                        "delta_min_ref_clip_i": qm["delta_min_ref_clip_i"],
                        "mac_speedup": round(float(st_r["theoretical_macs_speedup"]), 4),
                        "total_request_s": round(tot_s, 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
                    }
                )

            _rec("Native", nat_im, nat_st)
            algo_im, _, algo_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched, supply_mode="resident", cross_bank=bank_bf,
                use_c1_cache=False, use_c2_vit_cache=False, online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev), seed=ev_seed,
            )
            _rec("Online-PerRef-AlgoOnly", algo_im, algo_st)

            full_im, _, full_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched, supply_mode="async_h2d_int8", cross_bank=bank_i8,
                packed_int8=True, frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev), seed=ev_seed,
            )
            _rec("Online-PerRef-FullSystem", full_im, full_st)

            _rec("TeaCache-Safe", *run_qwen_teacache(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, rel_l1_thresh=tc_safe, coefficients=tc_coeffs))
            _rec("CacheDiT-Safe", *run_qwen_cachedit(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=dc_safe))
            if fast_arms:
                _rec("CacheDiT-Fast", *run_qwen_cachedit(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=dc_fast))
            _rec("ToCa-Safe", *run_qwen_toca(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=toca_safe))
            if fast_arms:
                _rec("ToCa-Fast", *run_qwen_toca(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=toca_fast))
            _rec("RegionE-Safe", *run_qwen_naive_regione(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=reg_safe))
            if fast_arms:
                _rec("RegionE-Fast", *run_qwen_naive_regione(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=reg_fast))
            clean_cuda(dev)

        bank_bf.clear()
        sk_bf.clear()
        bank_i8.clear()
        sk_i8.clear()
        clean_cuda(dev)

    return rows, aggregate_h4_eval_rows(rows, model_label="qwen-2509", split_label=split_label)


def _qwen_r5_sessions(
    rt: PerRefQwenSCARuntime,
    cases: list[dict[str, Any]],
    cal: dict[str, Any],
    *,
    n_rounds: int,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
    tc_coeffs = tuple(float(x) for x in cal["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))
    tc_safe = float(cal["teacache"]["safe_thresh"])
    dc_b = cal["cache_dit"]["base"]
    dc_safe = DBCacheConfig(fn_blocks=dc_b["fn_blocks"], bn_blocks=dc_b["bn_blocks"], max_warmup_steps=dc_b["max_warmup_steps"], max_continuous_cached_steps=dc_b["max_continuous_cached_steps"], residual_diff_threshold=float(cal["cache_dit"]["safe_thresh"]))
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
        num_inference_steps=28, warmup_step=int(rs_d["warmup_step"]), post_step=int(rs_d["post_step"]),
        refresh_steps=tuple(int(x) for x in rs_d["refresh_steps"]), partition_threshold=float(rs_d["partition_threshold"]),
        cache_threshold=float(rs_d["cache_threshold"]), erosion_dilation=bool(rs_d["erosion_dilation"]),
        enable_avd=bool(rs_d["enable_avd"]), max_consecutive_avd_skips=int(rs_d.get("max_consecutive_avd_skips", 2)),
    )

    rows: list[dict[str, Any]] = []
    for c in cases:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        prompts = synthesize_r5_prompts(c)[:n_rounds]
        nat_sched = build_qwen_schedule("Native", k_refs)

        nat_imgs, nat_times = [], []
        for r_i, pr in enumerate(prompts):
            im_n, _, st_n = rt.generate(imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=r_i, uninstrumented=True)
            assert im_n is not None
            nat_imgs.append(im_n)
            nat_times.append(float(st_n["timings"]["total_request_s"]))
            clean_cuda(dev)

        _, bank_bf, st_bf = rt.generate(
            imgs, prompts[0], image_hashes=hashes, schedule=nat_sched, capture_cross_calls=QWEN_LATE50_CALLS,
            capture_dtype="bf16", packed_int8=False, use_c1_cache=False, use_c2_vit_cache=False,
            seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
        )
        fe = QwenZeroDriftFrontendCache()
        _, bank_i8, st_i8 = rt.generate(
            imgs, prompts[0], image_hashes=hashes, schedule=nat_sched, capture_cross_calls=QWEN_LATE50_CALLS,
            capture_dtype="int8", packed_int8=True, frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
            populate_frontend_cache=True, seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
        )
        sk_bf, sk_i8 = st_bf["sketch_bank"], st_i8["sketch_bank"]
        r0_bf_t, r0_i8_t = float(st_bf["timings"]["total_request_s"]), float(st_i8["timings"]["total_request_s"])
        assert bank_bf is not None and sk_bf is not None and bank_i8 is not None and sk_i8 is not None
        cum_nat = float(sum(nat_times))

        arms = ("Native", "Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem", "TeaCache-Safe", "CacheDiT-Safe", "ToCa-Safe", "RegionE-Safe")
        for arm in arms:
            if arm == "Native":
                rows.append(
                    {
                        "model": "qwen-2509", "case_id": c["id"], "k_refs": k_refs, "rounds": n_rounds,
                        "arm": arm, "cum_total_s": round(cum_nat, 3), "amortized_speedup": 1.0,
                        "break_even_round": None, "mean_lpips": 0.0, "worst_lpips": 0.0, "fallback_rate": 0.0,
                    }
                )
                continue

            arm_times, lps, fb_cnt = [], [], 0
            start_r = 0
            if arm == "Online-PerRef-AlgoOnly":
                arm_times.append(r0_bf_t)
                start_r = 1
            elif arm == "Online-PerRef-FullSystem":
                arm_times.append(r0_i8_t)
                start_r = 1

            for r_i in range(start_r, n_rounds):
                pr = prompts[r_i]
                if arm == "Online-PerRef-AlgoOnly":
                    im_r, _, st_r = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, supply_mode="resident", cross_bank=bank_bf,
                        use_c1_cache=False, use_c2_vit_cache=False, online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev), seed=r_i,
                    )
                elif arm == "Online-PerRef-FullSystem":
                    im_r, _, st_r = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, supply_mode="async_h2d_int8", cross_bank=bank_i8,
                        packed_int8=True, frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                        online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev), seed=r_i,
                    )
                elif arm == "TeaCache-Safe":
                    im_r, st_r = run_qwen_teacache(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i, rel_l1_thresh=tc_safe, coefficients=tc_coeffs)
                elif arm == "CacheDiT-Safe":
                    im_r, st_r = run_qwen_cachedit(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i, cfg_spec=dc_safe)
                elif arm == "ToCa-Safe":
                    im_r, st_r = run_qwen_toca(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i, cfg_spec=toca_safe)
                else:
                    im_r, st_r = run_qwen_naive_regione(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i, cfg_spec=reg_safe)

                assert im_r is not None
                arm_times.append(float(st_r["timings"]["total_request_s"]))
                dec = st_r.get("online_decision") or {}
                if dec.get("fallback_mode") in ("late25", "full_fresh"):
                    fb_cnt += 1
                qm = compute_image_metrics(nat_imgs[r_i], im_r, lpips_metric=lpips_m)
                if qm["lpips"] is not None:
                    lps.append(float(qm["lpips"]))
                clean_cuda(dev)

            cum_a = float(sum(arm_times))
            rows.append(
                {
                    "model": "qwen-2509", "case_id": c["id"], "k_refs": k_refs, "rounds": n_rounds,
                    "arm": arm, "cum_total_s": round(cum_a, 3), "amortized_speedup": round(cum_nat / max(1e-6, cum_a), 4),
                    "break_even_round": _compute_break_even(arm_times, nat_times),
                    "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
                    "worst_lpips": round(float(max(lps)), 4) if lps else None,
                    "fallback_rate": round(fb_cnt / max(1, n_rounds - start_r), 3),
                }
            )
        bank_bf.clear()
        sk_bf.clear()
        bank_i8.clear()
        sk_i8.clear()
        clean_cuda(dev)
    return rows


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", cfg.get("shard", "H4B")))
    model = str(cfg["model"])
    phase = str(cfg["phase"])
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        flux2_override=cfg.get("flux2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    if (model == "qwen" and bool(cfg.get("skip_qwen", False))) or (model == "flux2" and bool(cfg.get("skip_flux2", False))):
        return skipped_by_flag_result(shard_id, f"{model} skipped by flag", out_dir, env_info)

    model_path = find_flux2_model(cfg.get("flux2_model")) if model == "flux2" else find_qwen_model(cfg.get("qwen_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, f"Missing {model} weights", out_dir, env_info)

    cal_path = out_dir.parent / f"frozen_calibration_h4b_{model}.json"
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        if phase == "cal":
            cal_cases = load_multiref_bundle("multiref_cal12")["cases"]
            cal_cases = cal_cases[:2] if mode == "smoke" else cal_cases
            existing_v2, v2_src = _resolve_existing_v2_cal(model, cfg, out_dir)
            if model == "flux2":
                pipe_f, load_info = load_flux2_pipeline(str(model_path), device=lease.torch_device)
                cal_obj = _calibrate_h4b_flux2(pipe_f, cal_cases, mode=mode, existing_v2=existing_v2, v2_src=v2_src, lpips_m=lpips_m, dev=dev)
                del pipe_f
            else:
                pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
                rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
                cal_obj = _calibrate_h4b_qwen(rt_q, cal_cases, mode=mode, existing_v2=existing_v2, v2_src=v2_src, lpips_m=lpips_m, dev=dev)
                del pipe_q, rt_q
            clean_cuda(dev)
            tmp_cal = cal_path.with_suffix(".json.tmp")
            tmp_cal.write_text(json.dumps(cal_obj, indent=2) + "\n", encoding="utf-8")
            tmp_cal.replace(cal_path)
            wall_s = time.perf_counter() - t0
            payload = {
                "shard": shard_id, "status": "ok", "phase": "cal", "model": model, "mode": mode, "gpu_idx": gpu_idx,
                "calibration_path": str(cal_path), "calibration": cal_obj, "load_info": load_info,
                "wall_seconds": round(wall_s, 2), "finished_at": utc_now(),
            }
            md = "\n".join(
                [
                    f"# {shard_id}: Cal12 Naive Baseline Calibration ({model})",
                    "",
                    f"- **Calibration Path**: `{cal_path}` | **v2 Source**: `{cal_obj.get('v2_cal_source')}` | **Wall(s)**: `{wall_s:.2f}`",
                    f"- **Cache-DiT**: `safe={cal_obj['cache_dit']['safe_thresh']}`, `fast={cal_obj['cache_dit']['fast_thresh']}`",
                    f"- **ToCa**: `safe_ratio={cal_obj['toca']['safe_fresh_ratio']}`, `fast_ratio={cal_obj['toca']['fast_fresh_ratio']}`",
                    f"- **RegionE**: `{cal_obj['regione']}`",
                ]
            )
            write_shard_outputs(out_dir, payload, md)
            return payload

        if not cal_path.is_file():
            cal_sid = "H4B_cal_F" if model == "flux2" else "H4B_cal_Q"
            alt = out_dir.parent / cal_sid / "result.json"
            if alt.is_file():
                cal_obj = json.loads(alt.read_text(encoding="utf-8"))["calibration"]
            else:
                raise FileNotFoundError(f"Frozen H4B calibration file missing: {cal_path}")
        else:
            cal_obj = json.loads(cal_path.read_text(encoding="utf-8"))

        if phase == "eval_flux2":
            pipe_f, load_info = load_flux2_pipeline(str(model_path), device=lease.torch_device)
            val_cases = load_multiref_bundle("multiref_holdout12")["cases"]
            fin_cases = load_multiref_bundle("multiref_final36")["cases"]
            dev6_cases = load_multiref_bundle("multiref_dev6")["cases"]
            warmup_flux2_pipeline(pipe_f, val_cases[0], resolution=512)

            v_cases = val_cases[:2] if mode == "smoke" else val_cases
            f_cases = fin_cases[:2] if mode == "smoke" else fin_cases
            n_pr = 1 if mode == "smoke" else 2
            val_rows, val_agg = _flux2_eval_split(pipe_f, v_cases, cal_obj, split_label="Val12", fast_arms=True, n_prompts=n_pr, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            fin_rows, fin_agg = _flux2_eval_split(pipe_f, f_cases, cal_obj, split_label="Final36", fast_arms=False, n_prompts=n_pr, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            sess_targets = ("dev_mo2",) if mode == "smoke" else ("dev_mo2", "dev_mc1", "dev_sco1")
            r5_cases = [c for c in dev6_cases if c["id"] in sess_targets] or dev6_cases[:1]
            r5_rows = _flux2_r5_sessions(pipe_f, r5_cases, cal_obj, n_rounds=(3 if mode == "smoke" else 5), lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            del pipe_f
            clean_cuda(dev)
            wall_s = time.perf_counter() - t0
            payload = {
                "shard": shard_id, "status": "ok", "phase": phase, "model": "flux2", "mode": mode, "gpu_idx": gpu_idx,
                "load_info": load_info, "val12": {"rows": val_rows, **val_agg}, "final36": {"rows": fin_rows, **fin_agg},
                "r5_sessions": r5_rows, "wall_seconds": round(wall_s, 2), "finished_at": utc_now(),
            }
            write_shard_outputs(out_dir, payload, f"# {shard_id}: FLUX.2 Naive Baselines\n\n- **Wall(s)**: `{wall_s:.2f}`\n")
            return payload

        if phase == "eval_qwen_val":
            pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
            rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            val_cases = load_multiref_bundle("multiref_holdout12")["cases"]
            dev6_cases = load_multiref_bundle("multiref_dev6")["cases"]
            warmup_qwen_runtime(rt_q, val_cases[0])
            v_cases = val_cases[:2] if mode == "smoke" else val_cases
            val_rows, val_agg = _qwen_eval_split(rt_q, v_cases, cal_obj, split_label="Val12", fast_arms=True, n_prompts=(1 if mode == "smoke" else 2), lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            sess_targets = ("dev_mo2",) if mode == "smoke" else ("dev_mo2", "dev_mc1")
            r5_cases = [c for c in dev6_cases if c["id"] in sess_targets] or dev6_cases[:1]
            r5_rows = _qwen_r5_sessions(rt_q, r5_cases, cal_obj, n_rounds=(3 if mode == "smoke" else 5), lpips_m=lpips_m, dev=dev)
            del pipe_q, rt_q
            clean_cuda(dev)
            wall_s = time.perf_counter() - t0
            payload = {
                "shard": shard_id, "status": "ok", "phase": phase, "model": "qwen", "mode": mode, "gpu_idx": gpu_idx,
                "load_info": load_info, "val12": {"rows": val_rows, **val_agg}, "r5_sessions": r5_rows,
                "wall_seconds": round(wall_s, 2), "finished_at": utc_now(),
            }
            write_shard_outputs(out_dir, payload, f"# {shard_id}: Qwen Val12 + R5 Naive Baselines\n\n- **Wall(s)**: `{wall_s:.2f}`\n")
            return payload

        if phase == "eval_qwen_final36":
            pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
            rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            all_cases = load_multiref_bundle("multiref_final36")["cases"]
            sl = cfg.get("case_slice") or [0, len(all_cases)]
            s0, s1 = int(sl[0]), int(sl[1])
            cases = all_cases[s0 : min(s1, s0 + 2)] if mode == "smoke" else all_cases[s0:s1]
            warmup_qwen_runtime(rt_q, cases[0])
            rows, agg = _qwen_eval_split(rt_q, cases, cal_obj, split_label="Final36", fast_arms=False, n_prompts=(1 if mode == "smoke" else 2), lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            del pipe_q, rt_q
            clean_cuda(dev)
            wall_s = time.perf_counter() - t0
            payload = {
                "shard": shard_id, "status": "ok", "phase": phase, "model": "qwen", "mode": mode, "gpu_idx": gpu_idx,
                "case_slice": [s0, s1], "load_info": load_info, "rows": rows, **agg,
                "wall_seconds": round(wall_s, 2), "finished_at": utc_now(),
            }
            write_shard_outputs(out_dir, payload, f"# {shard_id}: Qwen Final36 Slice Naive Baselines\n\n- **Wall(s)**: `{wall_s:.2f}`\n")
            return payload

        raise ValueError(f"Unsupported H4B phase={phase!r}")
