# SPDX-License-Identifier: Apache-2.0
"""Shard H5 (Plan A P2): Qwen 4-arm Online+CacheDiT orthogonal probe & K=1..4 x 512/1024 scaling curves."""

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
    run_flux2_cachedit,
    run_qwen_cachedit,
    run_qwen_online_plus_cachedit,
)
from .online_selector import OnlineSelectorConfig
from .qwen_runtime import PerRefQwenSCARuntime, QwenZeroDriftFrontendCache, build_qwen_schedule, load_qwen_pipeline
from .teacache_baseline import LINEAR_TEACACHE_COEFFS, install_qwen_teacache
from .v2_helpers import (
    FLUX2_PROBE_LAYERS,
    FLUX2_PROBE_STEP,
    FLUX2_REUSE_STEPS,
    QWEN_LATE50_CALLS,
    QWEN_PROBE_LAYERS,
    QWEN_PROBE_STEP,
    default_selector_config,
    make_gpu_observer,
    resize_case_images,
    run_qwen_teacache,
    suggest_teacache_candidates,
    warmup_flux2_pipeline,
    warmup_qwen_runtime,
)

H5_ARMS_ORDER: tuple[str, ...] = (
    "Native",
    "CacheDiT-Safe",
    "TeaCache-Conservative",
    "Online-PerRef-FullSystem",
    "Combined-Online+CacheDiT",
)


def _load_frozen_cal(model: str, cfg: dict[str, Any], out_dir: Path) -> tuple[dict[str, Any], str]:
    search_dirs: list[Path] = [out_dir.parent.resolve()]
    if cfg.get("v2_run_dir"):
        search_dirs.append(Path(str(cfg["v2_run_dir"])).expanduser().resolve())
    if cfg.get("results_root"):
        search_dirs.append(Path(str(cfg["results_root"])).expanduser().resolve())

    h4_sid = "H4B_cal_F" if model == "flux2" else "H4B_cal_Q"
    h1_sid = "H1F_cal" if model == "flux2" else "H1Q_cal"
    for d in search_dirs:
        for cand in (
            d / f"frozen_calibration_h4b_{model}.json",
            d / f"frozen_calibration_{model}.json",
            d / h4_sid / "result.json",
            d / h1_sid / "result.json",
        ):
            if not cand.is_file():
                continue
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                obj = raw["calibration"] if ("calibration" in raw and isinstance(raw["calibration"], dict)) else raw
                if isinstance(obj, dict) and "online_cross" in obj and "cache_dit" in obj:
                    return obj, str(cand)
            except Exception:
                continue
        # Fallback if v2 cal (without cache_dit) exists
        for cand in (d / f"frozen_calibration_{model}.json", d / h1_sid / "result.json"):
            if not cand.is_file():
                continue
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                obj = raw["calibration"] if ("calibration" in raw and isinstance(raw["calibration"], dict)) else raw
                if isinstance(obj, dict) and "online_cross" in obj:
                    return {
                        **obj,
                        "cache_dit": _default_cachedit_cal(model),
                    }, str(cand)
            except Exception:
                continue

    return {
        "online_cross": default_selector_config(model, mode="cross").to_dict(),
        "cache_dit": _default_cachedit_cal(model),
        "teacache": {"coefficients": list(LINEAR_TEACACHE_COEFFS), "safe_thresh": 0.15},
    }, "default_builtin"


def _default_cachedit_cal(model: str) -> dict[str, Any]:
    if model == "flux2":
        return {
            "base": DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=1, max_continuous_cached_steps=1).to_dict(),
            "safe_thresh": 0.49,
            "fast_thresh": 0.52,
        }
    return {
        "base": DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=4, max_continuous_cached_steps=3).to_dict(),
        "safe_thresh": 0.0761,
        "fast_thresh": 0.0968,
    }


def _select_balanced_val_cases(cases: list[dict[str, Any]], max_cases: int) -> list[dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_cat.setdefault(str(c.get("task_type") or "other"), []).append(c)
    picked: list[dict[str, Any]] = []
    idx = 0
    cats = sorted(by_cat)
    while len(picked) < max_cases and any(idx < len(by_cat[k]) for k in cats):
        for k in cats:
            if idx < len(by_cat[k]) and len(picked) < max_cases:
                picked.append(by_cat[k][idx])
        idx += 1
    return picked


def _calibrate_qwen_conservative_teacache(
    rt: PerRefQwenSCARuntime,
    cal_cases: list[dict[str, Any]],
    *,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    rel_l1_traces: list[list[float]] = []
    for c in cal_cases:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        pr = str(c["s1_prompt"])
        with install_qwen_teacache(
            rt.model, rel_l1_thresh=0.0, coefficients=LINEAR_TEACACHE_COEFFS, num_steps=28, cfg=(rt.cfg > 1.0)
        ) as tc0:
            nat_im, _, nat_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=build_qwen_schedule("Native", len(imgs)), seed=1, uninstrumented=True
            )
        assert nat_im is not None
        for tr in tc0.summary()["rel_l1_traces"].values():
            rel_l1_traces.append(tr)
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

    cands = suggest_teacache_candidates(rel_l1_traces, is_flux2=False)
    eval_rows: list[dict[str, Any]] = []
    for th in cands:
        lps, skips, spds = [], [], []
        for s in samples:
            im, st = run_qwen_teacache(
                rt, images=s["imgs"], image_hashes=s["hashes"], prompt=s["prompt"], seed=1, rel_l1_thresh=th, coefficients=LINEAR_TEACACHE_COEFFS
            )
            assert im is not None
            lps.append(float(compute_image_metrics(s["nat_img"], im, lpips_metric=lpips_m)["lpips"] or 0.0))
            skips.append(float(st["teacache_stats"]["skip_rate"]))
            spds.append(s["nat_tot"] / max(1e-6, float(st["timings"]["total_request_s"])))
            clean_cuda(dev)
        eval_rows.append(
            {
                "thresh": round(float(th), 4),
                "mean_lpips": round(float(statistics.mean(lps)), 4),
                "mean_skip_rate": round(float(statistics.mean(skips)), 4),
                "mean_e2e_speedup": round(float(statistics.mean(spds)), 4),
            }
        )
    nonzero = [r for r in eval_rows if float(r["mean_skip_rate"]) > 1e-4] or eval_rows
    safe_pool = [r for r in nonzero if float(r["mean_lpips"]) <= 0.05]
    chosen = (
        max(safe_pool, key=lambda r: (float(r["mean_e2e_speedup"]), -float(r["mean_lpips"])))
        if safe_pool
        else min(nonzero, key=lambda r: (float(r["mean_lpips"]), float(r["mean_skip_rate"])))
    )
    return {
        "conservative_thresh": float(chosen["thresh"]),
        "chosen": chosen,
        "candidates_eval": eval_rows,
    }


def calibrate_qwen_combined_cachedit(
    rt: PerRefQwenSCARuntime,
    cal_cases: list[dict[str, Any]],
    *,
    cross_cfg: OnlineSelectorConfig,
    dc_base: dict[str, Any],
    safe_thresh: float,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> dict[str, Any]:
    """Calibrate joint Combined-Online+CacheDiT threshold & max_continuous strictly on Cal12."""
    samples: list[dict[str, Any]] = []
    for c in cal_cases:
        imgs, hashes, _, _ = resize_case_images(c, resolution=512)
        k_refs = len(imgs)
        nat_sched = build_qwen_schedule("Native", k_refs)
        fe = QwenZeroDriftFrontendCache()
        _, bank_i8, st_cap = rt.generate(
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
        sk_i8 = st_cap["sketch_bank"]
        assert bank_i8 is not None and sk_i8 is not None
        pr = str(c["s1_prompt"])
        nat_im, _, nat_st = rt.generate(imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=1, uninstrumented=True)
        assert nat_im is not None
        samples.append(
            {
                "imgs": imgs,
                "hashes": hashes,
                "prompt": pr,
                "nat_img": nat_im,
                "nat_tot": float(nat_st["timings"]["total_request_s"]),
                "fe": fe,
                "bank_i8": bank_i8,
                "sk_i8": sk_i8,
            }
        )
        clean_cuda(dev)

    grid = (
        [(0.50, 1), (0.65, 2)]
        if mode == "smoke"
        else [(0.35, 1), (0.50, 1), (0.65, 1), (0.50, 2), (0.65, 2), (0.80, 2)]
    )
    eval_rows: list[dict[str, Any]] = []
    try:
        for mult, max_cont in grid:
            th = round(float(safe_thresh) * float(mult), 4)
            cand_cfg = DBCacheConfig(
                fn_blocks=int(dc_base["fn_blocks"]),
                bn_blocks=int(dc_base["bn_blocks"]),
                max_warmup_steps=int(dc_base["max_warmup_steps"]),
                max_continuous_cached_steps=int(max_cont),
                residual_diff_threshold=th,
            )
            lps, skips, spds = [], [], []
            for s in samples:
                im, st = run_qwen_online_plus_cachedit(
                    rt,
                    images=s["imgs"],
                    image_hashes=s["hashes"],
                    prompt=s["prompt"],
                    seed=1,
                    cross_bank=s["bank_i8"],
                    sketch_banks=[s["sk_i8"]],
                    cross_cfg=cross_cfg,
                    dbcache_cfg=cand_cfg,
                    frontend_cache=s["fe"],
                    use_c1_cache=True,
                    use_c2_vit_cache=True,
                    packed_int8=True,
                )
                assert im is not None
                lps.append(float(compute_image_metrics(s["nat_img"], im, lpips_metric=lpips_m)["lpips"] or 0.0))
                skips.append(float((st.get("cachedit_stats") or {}).get("skip_rate", 0.0)))
                spds.append(s["nat_tot"] / max(1e-6, float(st["timings"]["total_request_s"])))
                clean_cuda(dev)
            eval_rows.append(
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
        for s in samples:
            s["bank_i8"].clear()
            s["sk_i8"].clear()
        clean_cuda(dev)

    nonzero = [r for r in eval_rows if float(r["mean_skip_rate"]) > 1e-4] or eval_rows
    strict_pool = [r for r in nonzero if float(r["mean_lpips"]) <= 0.042]
    safe_pool = strict_pool or [r for r in nonzero if float(r["mean_lpips"]) <= 0.050]
    chosen = (
        max(safe_pool, key=lambda r: (float(r["mean_e2e_speedup"]), -float(r["mean_lpips"])))
        if safe_pool
        else min(nonzero, key=lambda r: (float(r["mean_lpips"]), -float(r["mean_e2e_speedup"])))
    )
    return {
        "base": {**dc_base, "max_continuous_cached_steps": int(chosen["max_continuous_cached_steps"])},
        "residual_diff_threshold": float(chosen["thresh"]),
        "chosen": chosen,
        "candidates": eval_rows,
    }


def load_qwen_ortho_cal(
    cfg: dict[str, Any],
    out_dir: Path,
    cal_obj: dict[str, Any],
) -> tuple[float, DBCacheConfig, dict[str, Any] | None]:
    """Load frozen Qwen TeaCache-Conservative and joint Combined-Online+CacheDiT calibration."""
    search_dirs = [out_dir.parent.resolve()]
    if cfg.get("v2_run_dir"):
        search_dirs.append(Path(str(cfg["v2_run_dir"])).expanduser().resolve())
    if cfg.get("results_root"):
        search_dirs.append(Path(str(cfg["results_root"])).expanduser().resolve())

    ortho_obj: dict[str, Any] | None = None
    tc_thresh: float | None = None
    for d in search_dirs:
        for cand in (d / "frozen_calibration_qwen_ortho.json", d / "H6Q_cal_ortho" / "result.json"):
            if not cand.is_file():
                continue
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                obj = raw["calibration"] if ("calibration" in raw and isinstance(raw["calibration"], dict)) else raw
                if isinstance(obj, dict) and ("teacache_conservative" in obj or "combined_cache_dit" in obj):
                    ortho_obj = obj
                    tcc = obj.get("teacache_conservative") or {}
                    if tcc.get("conservative_thresh") is not None:
                        tc_thresh = float(tcc["conservative_thresh"])
                    break
            except Exception:
                continue
        if ortho_obj is not None:
            break

    if tc_thresh is None:
        for d in search_dirs:
            p = d / "H5Q_probe" / "result.json"
            if p.is_file():
                try:
                    obj = json.loads(p.read_text(encoding="utf-8"))
                    tcc = obj.get("teacache_conservative_cal") or {}
                    if tcc.get("conservative_thresh") is not None:
                        tc_thresh = float(tcc["conservative_thresh"])
                        break
                except Exception:
                    pass
    if tc_thresh is None:
        tc_cal = cal_obj.get("teacache") or {}
        tc_thresh = (
            float(tc_cal["conservative_thresh"])
            if tc_cal.get("conservative_thresh") is not None
            else max(0.03, round(float(tc_cal.get("safe_thresh", 0.16)) * 0.45, 4))
        )

    dc_b = cal_obj["cache_dit"]["base"]
    safe_thresh = float(cal_obj["cache_dit"]["safe_thresh"])
    comb_d = (ortho_obj or {}).get("combined_cache_dit") if ortho_obj is not None else None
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
            residual_diff_threshold=round(0.6 * safe_thresh, 4),
        )
    return float(tc_thresh), dc_combined, ortho_obj


def _aggregate_ortho_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = {}
    by_pt_arm: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)
        by_pt_arm[(r["eval_id"], r["arm"])] = r

    arm_summary: list[dict[str, Any]] = []
    for arm in H5_ARMS_ORDER:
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
        den_c: dict[str, list[float]] = {}
        dct_c: dict[str, list[float]] = {}
        dci_c: dict[str, list[float]] = {}
        for x in items:
            cid = str(x["case_id"])
            if x.get("lpips") is not None:
                lp_c.setdefault(cid, []).append(float(x["lpips"]))
            spd_c.setdefault(cid, []).append(float(x["e2e_speedup"]))
            den_c.setdefault(cid, []).append(float(x["denoise_speedup"]))
            if x.get("delta_clip_t") is not None:
                dct_c.setdefault(cid, []).append(float(x["delta_clip_t"]))
            if x.get("delta_mean_ref_clip_i") is not None:
                dci_c.setdefault(cid, []).append(float(x["delta_mean_ref_clip_i"]))
        macs = [float(x["mac_speedup"]) for x in items]
        tots = [float(x["total_request_s"]) for x in items]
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
                "denoise_speedup_ci": cluster_bootstrap_ci(den_c),
                "e2e_speedup_ci": cluster_bootstrap_ci(spd_c),
                "total_s_mean": round(float(statistics.mean(tots)), 4),
                "fallback_rate": round(fb_n / max(1, len(items)), 3),
                "cachedit_skip_rate": round(float(statistics.mean(skips)), 4) if skips else None,
            }
        )

    eval_ids = sorted({r["eval_id"] for r in rows})
    dec_matches = 0
    dec_total = 0
    for eid in eval_ids:
        ro = by_pt_arm.get((eid, "Online-PerRef-FullSystem"))
        rc = by_pt_arm.get((eid, "Combined-Online+CacheDiT"))
        if ro is not None and rc is not None:
            dec_total += 1
            if (ro.get("fallback_mode"), tuple(ro.get("reuse_refs", []))) == (rc.get("fallback_mode"), tuple(rc.get("reuse_refs", []))):
                dec_matches += 1

    comb_sum = next((a for a in arm_summary if a["arm"] == "Combined-Online+CacheDiT"), {})
    cd_sum = next((a for a in arm_summary if a["arm"] == "CacheDiT-Safe"), {})
    on_sum = next((a for a in arm_summary if a["arm"] == "Online-PerRef-FullSystem"), {})
    comb_lp = (comb_sum.get("lpips_ci") or {}).get("mean")
    cd_lp = (cd_sum.get("lpips_ci") or {}).get("mean")
    on_lp = (on_sum.get("lpips_ci") or {}).get("mean")
    comb_spd = (comb_sum.get("e2e_speedup_ci") or {}).get("mean")
    cd_spd = (cd_sum.get("e2e_speedup_ci") or {}).get("mean")

    max_single_lp = max(v for v in (cd_lp, on_lp) if v is not None) if (cd_lp is not None or on_lp is not None) else None
    go_no_go = {
        "combined_decision_match_rate": round(dec_matches / max(1, dec_total), 4) if dec_total > 0 else None,
        "combined_decision_counts": f"{dec_matches}/{dec_total}",
        "combined_beats_cachedit_e2e": (float(comb_spd) > float(cd_spd)) if (comb_spd is not None and cd_spd is not None) else None,
        "combined_lpips_delta_vs_max_single": (round(float(comb_lp) - float(max_single_lp), 4) if (comb_lp is not None and max_single_lp is not None) else None),
    }

    return {
        "n_cases": len({r["case_id"] for r in rows}),
        "n_eval_points": len(eval_ids),
        "arm_summary": arm_summary,
        "go_no_go": go_no_go,
    }


def _run_qwen_ortho_probe(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H5Q_probe"))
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
    if bool(cfg.get("skip_qwen", False)):
        return skipped_by_flag_result(shard_id, "qwen skipped by flag", out_dir, env_info)
    model_path = find_qwen_model(cfg.get("qwen_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "Missing qwen weights", out_dir, env_info)

    cal_obj, cal_src = _load_frozen_cal("qwen", cfg, out_dir)
    cross_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
    dc_b = cal_obj["cache_dit"]["base"]
    dc_safe = DBCacheConfig(
        fn_blocks=dc_b["fn_blocks"],
        bn_blocks=dc_b["bn_blocks"],
        max_warmup_steps=dc_b["max_warmup_steps"],
        max_continuous_cached_steps=dc_b["max_continuous_cached_steps"],
        residual_diff_threshold=float(cal_obj["cache_dit"]["safe_thresh"]),
    )
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
        rt = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)

        cal_cases = load_multiref_bundle("multiref_cal12")["cases"]
        val_all = load_multiref_bundle("multiref_holdout12")["cases"]
        warmup_qwen_runtime(rt, val_all[0])

        tc_thresh, dc_combined, ortho_obj = load_qwen_ortho_cal(cfg, out_dir, cal_obj)
        if ortho_obj is not None and "teacache_conservative" in ortho_obj and "combined_cache_dit" in ortho_obj:
            tc_cons = ortho_obj["teacache_conservative"]
            comb_cal = ortho_obj["combined_cache_dit"]
        else:
            tc_cal_cases = cal_cases[:2] if mode == "smoke" else cal_cases[:4]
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
            ortho_obj = {"teacache_conservative": tc_cons, "combined_cache_dit": comb_cal}
            (out_dir.parent / "frozen_calibration_qwen_ortho.json").write_text(
                json.dumps(ortho_obj, indent=2) + "\n", encoding="utf-8"
            )
            tc_thresh = float(tc_cons["conservative_thresh"])
            cb_b = comb_cal["base"]
            dc_combined = DBCacheConfig(
                fn_blocks=int(cb_b["fn_blocks"]),
                bn_blocks=int(cb_b["bn_blocks"]),
                max_warmup_steps=int(cb_b["max_warmup_steps"]),
                max_continuous_cached_steps=int(cb_b["max_continuous_cached_steps"]),
                residual_diff_threshold=float(comb_cal["residual_diff_threshold"]),
            )

        val_cases = _select_balanced_val_cases(val_all, max_cases=(2 if mode == "smoke" else 12))
        pkeys = ["s1_prompt"] if mode == "smoke" else ["s1_prompt", "s2_prompt"]

        rows: list[dict[str, Any]] = []
        for c in val_cases:
            imgs, hashes, _, _ = resize_case_images(c, resolution=512)
            k_refs = len(imgs)
            nat_sched = build_qwen_schedule("Native", k_refs)
            fe = QwenZeroDriftFrontendCache()
            _, bank_i8, st_cap = rt.generate(
                imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=nat_sched,
                capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
                seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
            )
            sk_i8 = st_cap["sketch_bank"]
            assert bank_i8 is not None and sk_i8 is not None

            for p_idx, pkey in enumerate(pkeys):
                pr = str(c[pkey])
                ev_seed = 1 + p_idx
                eval_id = f"{c['id']}_p{p_idx + 1}"

                nat_im, _, nat_st = rt.generate(imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=ev_seed, uninstrumented=True)
                assert nat_im is not None
                nat_tot = float(nat_st["timings"]["total_request_s"])
                nat_den = float(nat_st["timings"]["denoise_s"])
                nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
                nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

                def _rec(arm_lbl: str, im_r: Any, st_r: dict[str, Any]) -> None:
                    assert im_r is not None
                    qm = compute_full_quality_metrics(
                        nat_im, im_r, prompt=pr, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m,
                        cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci,
                    )
                    dec = st_r.get("online_decision") or {}
                    dcs = st_r.get("cachedit_stats") or {}
                    tot_s = float(st_r["timings"]["total_request_s"])
                    den_s = float(st_r["timings"]["denoise_s"])
                    rows.append(
                        {
                            "eval_id": eval_id,
                            "case_id": c["id"],
                            "category": c.get("task_type", ""),
                            "k_refs": k_refs,
                            "seed": ev_seed,
                            "arm": arm_lbl,
                            "reuse_refs": list(dec.get("reuse_refs", [])) if dec else [],
                            "fallback_mode": dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"),
                            "cachedit_skip_rate": dcs.get("skip_rate"),
                            "mse": float(qm["mse"]),
                            "psnr": round(float(qm["psnr"]), 3),
                            "ssim": round(float(qm["ssim"]), 4),
                            "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                            "delta_clip_t": qm["delta_clip_t"],
                            "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                            "mac_speedup": round(float(st_r["theoretical_macs_speedup"]), 4),
                            "denoise_s": round(den_s, 4),
                            "denoise_speedup": round(nat_den / max(1e-6, den_s), 4),
                            "total_request_s": round(tot_s, 4),
                            "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
                        }
                    )

                _rec("Native", nat_im, nat_st)
                _rec("CacheDiT-Safe", *run_qwen_cachedit(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, cfg_spec=dc_safe))
                _rec("TeaCache-Conservative", *run_qwen_teacache(rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed, rel_l1_thresh=tc_thresh, coefficients=LINEAR_TEACACHE_COEFFS))

                obs_on = make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev)
                on_im, _, on_st = rt.generate(
                    imgs, pr, image_hashes=hashes, schedule=nat_sched, supply_mode="async_h2d_int8", cross_bank=bank_i8,
                    packed_int8=True, frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                    online_observer=obs_on, seed=ev_seed,
                )
                _rec("Online-PerRef-FullSystem", on_im, on_st)

                comb_im, comb_st = run_qwen_online_plus_cachedit(
                    rt, images=imgs, image_hashes=hashes, prompt=pr, seed=ev_seed,
                    cross_bank=bank_i8, sketch_banks=[sk_i8], cross_cfg=cross_cfg, dbcache_cfg=dc_combined,
                    frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True,
                )
                _rec("Combined-Online+CacheDiT", comb_im, comb_st)
                clean_cuda(dev)

            bank_i8.clear()
            sk_i8.clear()
            clean_cuda(dev)
        del pipe_q, rt
        clean_cuda(dev)

    agg = _aggregate_ortho_rows(rows)
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "phase": "ortho_probe",
        "model": "qwen",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "cal_source": cal_src,
        "teacache_conservative_cal": tc_cons,
        "combined_cachedit_cal": comb_cal,
        "load_info": load_info,
        "rows": rows,
        **agg,
        "wall_seconds": round(wall_s, 2),
        "finished_at": utc_now(),
    }
    md_lines = [
        f"# {shard_id}: Qwen 4-Arm Online-PerRef + CacheDiT Orthogonal Probe",
        "",
        f"- **Cal Source**: `{cal_src}` | **TeaCache-Conservative Thresh**: `{tc_thresh}` | **Go/No-Go**: `{agg['go_no_go']}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "| Arm | N | MSE-PSNR | Fin-PSNR | Exact% | LPIPS [95% CI] | <=0.05 | MAC Spd | Den Spd | E2E Spd [95% CI] | FB% | Skip% |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|",
    ]
    for a in agg["arm_summary"]:
        lc, sc = a["lpips_ci"], a["e2e_speedup_ci"]
        dc = a["denoise_speedup_ci"]
        l_s = f"{lc['mean']:.4f} [{lc['ci_low']:.4f},{lc['ci_high']:.4f}]" if lc.get("mean") is not None else "-"
        e_s = f"{sc['mean']:.3f}x [{sc['ci_low']:.3f},{sc['ci_high']:.3f}]" if sc.get("mean") is not None else "-"
        d_s = f"{dc['mean']:.3f}x" if dc.get("mean") is not None else "-"
        ps_s = "Exact" if a["mse_psnr"] is None and a["exact_match_rate"] >= 0.999 else (f"{a['mse_psnr']:.2f}" if a["mse_psnr"] is not None else "-")
        fp_s = f"{a['finite_psnr']:.2f}" if a["finite_psnr"] is not None else "-"
        sk_s = f"{100.0 * float(a['cachedit_skip_rate']):.1f}%" if a["cachedit_skip_rate"] is not None else "-"
        md_lines.append(
            f"| {a['arm']} | {a['n']} | {ps_s} | {fp_s} | {100.0 * a['exact_match_rate']:.1f}% | {l_s} | "
            f"{a['lpips_pass_05']} | {a['mac_speedup_mean']:.3f}x | {d_s} | {e_s} | {100.0 * a['fallback_rate']:.1f}% | {sk_s} |"
        )
    write_shard_outputs(out_dir, payload, "\n".join(md_lines))
    return payload


def _run_k_scaling_probe(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H5_scale"))
    model = str(cfg["model"])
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

    cal_obj, cal_src = _load_frozen_cal(model, cfg, out_dir)
    cross_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
    dc_b = cal_obj["cache_dit"]["base"]
    dc_safe = DBCacheConfig(
        fn_blocks=dc_b["fn_blocks"],
        bn_blocks=dc_b["bn_blocks"],
        max_warmup_steps=dc_b["max_warmup_steps"],
        max_continuous_cached_steps=dc_b["max_continuous_cached_steps"],
        residual_diff_threshold=float(cal_obj["cache_dit"]["safe_thresh"]),
    )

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
            warm_c = wf["cases"][0]
            w_imgs = [rec["variants"]["512"]["image"] for rec in warm_c["images"]]
            w_hashes = [rec["variants"]["512"]["rgb_sha"] for rec in warm_c["images"]]
            warmup_flux2_pipeline(pipe_f, {"images": [{"image": im, "rgb_sha": hs} for im, hs in zip(w_imgs, w_hashes)], "p1_prompt": warm_c["prompts"]["P1"]}, resolution=512)

            for res in resolutions:
                for c in target_cases:
                    imgs = [rec["variants"][str(res)]["image"] for rec in c["images"]]
                    hashes = [rec["variants"][str(res)]["rgb_sha"] for rec in c["images"]]
                    k_refs = len(imgs)
                    p_r0 = str(c["prompts"]["P1"]).strip()
                    p_r1 = f"{p_r0} {str(c['prompts']['P2_local']).strip()}"

                    c1 = Flux2C1Cache()
                    cap = run_flux2_request(
                        pipe_f, images=imgs, image_hashes=hashes, prompt=p_r0, height=res, width=res,
                        num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
                        capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
                        capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
                    )
                    bank0, sk0 = cap["capture_bank"], cap["sketch_bank"]
                    assert bank0 is not None and sk0 is not None

                    nat_r = run_flux2_request(
                        pipe_f, images=imgs, image_hashes=hashes, prompt=p_r1, height=res, width=res,
                        num_inference_steps=4, seed=1, use_c1_cache=False, uninstrumented=True,
                    )
                    nat_img = nat_r["image"]
                    nat_tot = float(nat_r["timings"]["total_request_s"])
                    nat_den = float(nat_r["timings"]["denoise_s"])
                    nat_ct = clip_m.text_image_sim(nat_img, p_r1) if clip_m.available else None
                    nat_ci = clip_m.per_ref_subject_sims(nat_img, imgs) if clip_m.available else None

                    obs_on = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
                    on_r = run_flux2_request(
                        pipe_f, images=imgs, image_hashes=hashes, prompt=p_r1, height=res, width=res,
                        num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
                        supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True, online_observer=obs_on,
                    )
                    cd_r = run_flux2_cachedit(
                        pipe_f, images=imgs, image_hashes=hashes, prompt=p_r1, height=res, width=res, seed=1, cfg_spec=dc_safe
                    )

                    for arm_lbl, rdict in (("Native", nat_r), ("CacheDiT-Safe", cd_r), ("Online-PerRef-FullSystem", on_r)):
                        qm = compute_full_quality_metrics(
                            nat_img, rdict["image"], prompt=p_r1, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m,
                            cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci,
                        )
                        dec = rdict.get("online_decision") or {}
                        tot_s = float(rdict["timings"]["total_request_s"])
                        den_s = float(rdict["timings"]["denoise_s"])
                        rows.append(
                            {
                                "model": "flux2-klein-4b", "case_id": c["id"], "k_refs": k_refs, "resolution": res,
                                "prompt_contract": "refinement_append", "prompt_r0": p_r0, "prompt_r1": p_r1,
                                "arm": arm_lbl, "fallback_mode": dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"),
                                "mse": float(qm["mse"]), "psnr": round(float(qm["psnr"]), 3), "exact_match": bool(qm["exact_rgb_match"]),
                                "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                                "delta_clip_t": qm["delta_clip_t"],
                                "denoise_s": round(den_s, 4), "total_request_s": round(tot_s, 4),
                                "denoise_speedup": round(nat_den / max(1e-6, den_s), 4),
                                "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
                                "mac_speedup": round(float(rdict["theoretical_macs_speedup"]), 4),
                                "h2d_mib": round(float(rdict.get("h2d_bytes", 0)) / (1024.0**2), 2),
                                "peak_vram_mib": round(float(rdict.get("peak_vram_mib", 0.0)), 1),
                            }
                        )
                    bank0.clear()
                    sk0.clear()
                    clean_cuda(dev)
            del pipe_f
        else:
            pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
            warm_c = wf["cases"][0]
            rt_warm = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            w_imgs = [rec["variants"]["512"]["image"] for rec in warm_c["images"]]
            w_hashes = [rec["variants"]["512"]["rgb_sha"] for rec in warm_c["images"]]
            warmup_qwen_runtime(rt_warm, {"images": [{"image": im, "rgb_sha": hs} for im, hs in zip(w_imgs, w_hashes)], "p1_prompt": warm_c["prompts"]["P1"]})
            del rt_warm

            for res in resolutions:
                rt = PerRefQwenSCARuntime(pipe_q, height=res, width=res, cfg=4.0)
                for c in target_cases:
                    imgs = [rec["variants"][str(res)]["image"] for rec in c["images"]]
                    hashes = [rec["variants"][str(res)]["rgb_sha"] for rec in c["images"]]
                    k_refs = len(imgs)
                    p_r0 = str(c["prompts"]["P1"]).strip()
                    p_r1 = f"{p_r0} {str(c['prompts']['P2_local']).strip()}"
                    nat_sched = build_qwen_schedule("Native", k_refs)

                    fe = QwenZeroDriftFrontendCache()
                    _, bank0, st_cap = rt.generate(
                        imgs, p_r0, image_hashes=hashes, schedule=nat_sched,
                        capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
                        seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
                    )
                    sk0 = st_cap["sketch_bank"]
                    assert bank0 is not None and sk0 is not None

                    nat_im, _, nat_st = rt.generate(imgs, p_r1, image_hashes=hashes, schedule=nat_sched, seed=1, uninstrumented=True)
                    assert nat_im is not None
                    nat_tot = float(nat_st["timings"]["total_request_s"])
                    nat_den = float(nat_st["timings"]["denoise_s"])
                    nat_ct = clip_m.text_image_sim(nat_im, p_r1) if clip_m.available else None
                    nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

                    cd_im, cd_st = run_qwen_cachedit(rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1, cfg_spec=dc_safe)
                    obs_on = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
                    on_im, _, on_st = rt.generate(
                        imgs, p_r1, image_hashes=hashes, schedule=nat_sched, supply_mode="async_h2d_int8", cross_bank=bank0,
                        packed_int8=True, frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs_on, seed=1,
                    )
                    comb_im, comb_st = run_qwen_online_plus_cachedit(
                        rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1,
                        cross_bank=bank0, sketch_banks=[sk0], cross_cfg=cross_cfg, dbcache_cfg=dc_safe,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True,
                    )

                    for arm_lbl, im_r, st_r in (
                        ("Native", nat_im, nat_st),
                        ("CacheDiT-Safe", cd_im, cd_st),
                        ("Online-PerRef-FullSystem", on_im, on_st),
                        ("Combined-Online+CacheDiT", comb_im, comb_st),
                    ):
                        assert im_r is not None
                        qm = compute_full_quality_metrics(
                            nat_im, im_r, prompt=p_r1, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m,
                            cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci,
                        )
                        dec = st_r.get("online_decision") or {}
                        tot_s = float(st_r["timings"]["total_request_s"])
                        den_s = float(st_r["timings"]["denoise_s"])
                        rows.append(
                            {
                                "model": "qwen-2509", "case_id": c["id"], "k_refs": k_refs, "resolution": res,
                                "prompt_contract": "refinement_append", "prompt_r0": p_r0, "prompt_r1": p_r1,
                                "arm": arm_lbl, "fallback_mode": dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"),
                                "mse": float(qm["mse"]), "psnr": round(float(qm["psnr"]), 3), "exact_match": bool(qm["exact_rgb_match"]),
                                "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                                "delta_clip_t": qm["delta_clip_t"],
                                "denoise_s": round(den_s, 4), "total_request_s": round(tot_s, 4),
                                "denoise_speedup": round(nat_den / max(1e-6, den_s), 4),
                                "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
                                "mac_speedup": round(float(st_r["theoretical_macs_speedup"]), 4),
                                "h2d_mib": round(float(st_r.get("h2d_bytes", 0)) / (1024.0**2), 2),
                                "peak_vram_mib": round(float(st_r.get("peak_vram_mib", 0.0)), 1),
                            }
                        )
                    bank0.clear()
                    sk0.clear()
                    clean_cuda(dev)
                del rt
            del pipe_q
        clean_cuda(dev)

    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "phase": "k_scale",
        "model": model,
        "mode": mode,
        "gpu_idx": gpu_idx,
        "cal_source": cal_src,
        "prompt_contract": "refinement_append",
        "load_info": load_info,
        "rows": rows,
        "wall_seconds": round(wall_s, 2),
        "finished_at": utc_now(),
    }
    md_lines = [
        f"# {shard_id}: K=1..4 x 512/1024 Scaling Probe ({model})",
        "",
        f"- **Cal Source**: `{cal_src}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "| Res | K | Case | Arm | PSNR | LPIPS | Total(s) | Den Spd | E2E Spd | FB | H2D(MiB) |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in rows:
        ps_s = "Exact" if r["exact_match"] else f"{r['psnr']:.2f}"
        lp_s = f"{r['lpips']:.4f}" if r["lpips"] is not None else "-"
        md_lines.append(
            f"| {r['resolution']} | {r['k_refs']} | {r['case_id']} | {r['arm']} | {ps_s} | {lp_s} | "
            f"{r['total_request_s']:.2f} | {r['denoise_speedup']:.3f}x | {r['e2e_speedup']:.3f}x | {r['fallback_mode']} | {r['h2d_mib']:.1f} |"
        )
    write_shard_outputs(out_dir, payload, "\n".join(md_lines))
    return payload


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    phase = str(cfg["phase"])
    if phase == "ortho_probe":
        return _run_qwen_ortho_probe(cfg)
    if phase == "k_scale":
        return _run_k_scaling_probe(cfg)
    raise ValueError(f"Unknown H5 phase={phase!r}")
