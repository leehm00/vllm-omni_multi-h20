# SPDX-License-Identifier: Apache-2.0
"""Shard H1: Strictly isolated Cal12 threshold calibration (--phase cal) and Val12 10-arm evaluation (--phase val)."""

from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from .common import (
    clean_cuda,
    load_multiref_bundle,
    percentile,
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
    paired_bootstrap_ci,
    summarize_psnr_mse,
)
from .online_selector import GpuSketchBank, OnlineDecision, OnlineSelectorConfig, decide_per_ref_action
from .qwen_runtime import (
    PerRefQwenSCARuntime,
    QwenZeroDriftFrontendCache,
    build_qwen_schedule,
    load_qwen_pipeline,
    mutate_qwen_schedule_from_decision,
)
from .teacache_baseline import LINEAR_TEACACHE_COEFFS, install_flux2_teacache, install_qwen_teacache
from .v2_helpers import (
    FLUX2_PROBE_LAYERS,
    FLUX2_PROBE_STEP,
    FLUX2_REUSE_STEPS,
    FLUX2_SAFE_REUSE_STEPS,
    QWEN_LATE50_CALLS,
    QWEN_PROBE_LAYERS,
    QWEN_PROBE_STEP,
    build_selective_flux2_plans,
    build_selective_qwen_schedule,
    default_selector_config,
    make_gpu_observer,
    resize_case_images,
    run_flux2_teacache,
    run_qwen_teacache,
    selector_search_grid,
    suggest_teacache_candidates,
    warmup_flux2_pipeline,
    warmup_qwen_runtime,
)


def _select_best_selector_cfg(
    samples: list[dict[str, Any]],
    base_cfg: OnlineSelectorConfig,
    *,
    tail_safe: bool = False,
    max_mean_lpips: float = 0.04,
    max_tail_lpips: float = 0.055,
    min_pass_rate_05: float = 0.90,
) -> tuple[OnlineSelectorConfig, dict[str, Any]]:
    """Sweep static + Cal12 data-driven threshold grid purely over Cal12 outcomes.

    When ``tail_safe=True``, adds tail-risk constraints (max/p90 LPIPS and <=0.05 pass rate)
    and prevents greedy collapse to unconditional Cross-WholeBundle when WholeBundle exhibits
    tail failures on Cal12.
    """
    grid = list(selector_search_grid(base_cfg.model, mode=base_cfg.mode))
    all_scores = sorted(float(v) for smp in samples for v in smp["scores"].values())
    if all_scores:
        def _q(p: float) -> float:
            return float(all_scores[min(len(all_scores) - 1, max(0, int(round(p * (len(all_scores) - 1)))))])

        dyn_reuses = sorted({round(_q(0.25) * 1.02, 4), round(_q(0.50) * 1.02, 4), round(_q(0.75) * 1.02, 4)})
        dyn_falls = sorted({round(_q(0.75) * 1.05, 4), round(max(all_scores) * 1.05, 4), 99.0})
        for tr in dyn_reuses:
            for tf in dyn_falls:
                if tf >= tr:
                    for hr in (None, 1.20):
                        grid.append({"tau_reuse": tr, "tau_fallback": tf, "always_keep_top1_fresh_if_hetero": hr})

    # Reference unconditional WholeBundle metrics on Cal12 for degeneracy check
    wb_actions: list[tuple[str, tuple[int, ...]]] = []
    wb_lps: list[float] = []
    for smp in samples:
        all_keys = tuple(sorted(int(k) for k in smp["scores"].keys()))
        wb_key = ("reuse", all_keys) if ("reuse", all_keys) in smp["outcomes"] else ("full_fresh", ())
        wb_actions.append(wb_key)
        wb_lps.append(float(smp["outcomes"][wb_key]["lpips"]))
    wb_mean_lp = float(statistics.mean(wb_lps)) if wb_lps else 0.0
    wb_p90_lp = float(percentile(wb_lps, 0.90)) if wb_lps else 0.0
    wb_max_lp = max(wb_lps) if wb_lps else 0.0
    wb_pass_05 = (sum(1 for v in wb_lps if v <= 0.05) / len(wb_lps)) if wb_lps else 1.0

    best_feasible: tuple[Any, OnlineSelectorConfig, dict[str, Any]] | None = None
    best_fallback: tuple[Any, OnlineSelectorConfig, dict[str, Any]] | None = None
    best_tier1: tuple[Any, OnlineSelectorConfig, dict[str, Any]] | None = None
    best_tier2: tuple[Any, OnlineSelectorConfig, dict[str, Any]] | None = None
    best_tier3: tuple[Any, OnlineSelectorConfig, dict[str, Any]] | None = None

    for cand in grid:
        cfg_c = OnlineSelectorConfig(
            model=base_cfg.model,
            mode=base_cfg.mode,
            probe_step=base_cfg.probe_step,
            probe_layers=base_cfg.probe_layers,
            pool_stride=base_cfg.pool_stride,
            tau_reuse=float(cand["tau_reuse"]),
            tau_fallback=float(cand["tau_fallback"]),
            min_reuse_count=1,
            always_keep_top1_fresh_if_hetero=cand["always_keep_top1_fresh_if_hetero"],
            qwen_fallback_mode=base_cfg.qwen_fallback_mode,
            reuse_start_cross=base_cfg.reuse_start_cross,
            within_anchor_step=base_cfg.within_anchor_step,
            structural_guard_policy=base_cfg.structural_guard_policy,
            anchor_step_stride=base_cfg.anchor_step_stride,
        )
        lpips_vals: list[float] = []
        mac_vals: list[float] = []
        e2e_vals: list[float] = []
        fb_cnt = 0
        n_diff_wb = 0
        for idx_s, smp in enumerate(samples):
            dec = decide_per_ref_action(smp["scores"], cfg_c)
            if dec.fallback_mode != "none":
                fb_cnt += 1
            if dec.fallback_mode == "full_fresh":
                rkey: tuple[str, tuple[int, ...]] = ("full_fresh", ())
            elif dec.fallback_mode == "late25":
                rkey = ("late25", ()) if ("late25", ()) in smp["outcomes"] else ("full_fresh", ())
            else:
                rkey = ("reuse", tuple(sorted(dec.reuse_refs)))
                if rkey not in smp["outcomes"]:
                    # Nearest smaller subset fallback inside lookup
                    rkey = ("reuse", (min(smp["scores"], key=lambda k: smp["scores"][k]),))
                    if rkey not in smp["outcomes"]:
                        rkey = ("full_fresh", ())
            if rkey != wb_actions[idx_s]:
                n_diff_wb += 1
            outcome = smp["outcomes"][rkey]
            lpips_vals.append(float(outcome["lpips"]))
            mac_vals.append(float(outcome["mac_speedup"]))
            e2e_vals.append(float(outcome["e2e_speedup"]))

        mean_lp = float(statistics.mean(lpips_vals))
        p90_lp = float(percentile(lpips_vals, 0.90)) if lpips_vals else 0.0
        max_lp = max(lpips_vals) if lpips_vals else 0.0
        pass_05 = (sum(1 for v in lpips_vals if v <= 0.05) / len(lpips_vals)) if lpips_vals else 1.0
        mean_mac = float(statistics.mean(mac_vals))
        mean_e2e = float(statistics.mean(e2e_vals))
        summary = {
            "cal_mean_lpips": round(mean_lp, 4),
            "cal_p90_lpips": round(p90_lp, 4),
            "cal_max_lpips": round(max_lp, 4),
            "cal_pass_rate_05": round(pass_05, 4),
            "cal_mean_mac_speedup": round(mean_mac, 4),
            "cal_mean_e2e_speedup": round(mean_e2e, 4),
            "cal_fallback_rate": round(fb_cnt / max(1, len(samples)), 3),
            "wb_cal_mean_lpips": round(wb_mean_lp, 4),
            "wb_cal_p90_lpips": round(wb_p90_lp, 4),
            "wb_cal_max_lpips": round(wb_max_lp, 4),
            "wb_cal_pass_rate_05": round(wb_pass_05, 4),
            "n_diff_from_wb": int(n_diff_wb),
            "degenerate_to_wholebundle": bool(n_diff_wb == 0),
            "selection_tier": "legacy_mean" if not tail_safe else "unassigned",
        }
        if not tail_safe:
            if mean_lp <= max_mean_lpips and mean_mac > 1.02:
                rank = (mean_mac, -mean_lp)
                if best_feasible is None or rank > best_feasible[0]:
                    best_feasible = (rank, cfg_c, summary)
            fb_rank = (-mean_lp, mean_mac) if (base_cfg.mode != "within" or mean_mac > 1.02) else (-999.0, mean_mac)
            if best_fallback is None or fb_rank > best_fallback[0]:
                best_fallback = (fb_rank, cfg_c, summary)
            continue

        # Tail-safe tiered calibration objective
        wb_has_tail_risk = wb_max_lp > 0.05
        if (
            mean_lp <= min(0.030, max_mean_lpips)
            and max_lp <= max_tail_lpips
            and pass_05 >= min_pass_rate_05
            and mean_mac > 1.02
            and (not wb_has_tail_risk or (n_diff_wb >= 1 and max_lp < wb_max_lp))
        ):
            r1 = (round(pass_05, 4), round(mean_mac, 3), -mean_lp, -max_lp)
            if best_tier1 is None or r1 > best_tier1[0]:
                best_tier1 = (r1, cfg_c, {**summary, "selection_tier": "tier1_tail_safe"})
        elif (
            mean_lp <= max_mean_lpips
            and pass_05 >= min_pass_rate_05
            and mean_mac > 1.02
        ):
            r2 = (
                1 if (not wb_has_tail_risk or n_diff_wb >= 1) else 0,
                round(pass_05, 4),
                round(mean_mac, 3),
                -mean_lp,
                -max_lp,
            )
            if best_tier2 is None or r2 > best_tier2[0]:
                best_tier2 = (r2, cfg_c, {**summary, "selection_tier": "tier2_pass_safe"})
        elif mean_lp <= max_mean_lpips and mean_mac > 1.02:
            r3 = (pass_05, -max_lp, mean_mac, -mean_lp)
            if best_tier3 is None or r3 > best_tier3[0]:
                best_tier3 = (r3, cfg_c, {**summary, "selection_tier": "tier3_fallback_tail"})

        fb_rank_ts = (pass_05, -max_lp, -mean_lp, mean_mac) if (base_cfg.mode != "within" or mean_mac > 1.02) else (-999.0, -999.0, -999.0, mean_mac)
        if best_fallback is None or fb_rank_ts > best_fallback[0]:
            best_fallback = (fb_rank_ts, cfg_c, {**summary, "selection_tier": "fallback_best_tail"})

    if tail_safe:
        for chosen in (best_tier1, best_tier2, best_tier3, best_fallback):
            if chosen is not None:
                return chosen[1], chosen[2]
    if best_feasible is not None:
        return best_feasible[1], best_feasible[2]
    assert best_fallback is not None
    return best_fallback[1], best_fallback[2]


def _calibrate_flux2(
    pipe: Any,
    cases: list[dict[str, Any]],
    *,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> dict[str, Any]:
    warmup_flux2_pipeline(pipe, cases[0], resolution=512)

    cross_samples: list[dict[str, Any]] = []
    within_samples: list[dict[str, Any]] = []
    rel_l1_traces: list[list[float]] = []

    for c in cases:
        imgs, hashes, h, w = resize_case_images(c, resolution=512)
        k_refs = len(imgs)
        c1 = Flux2C1Cache()
        cap = run_flux2_request(
            pipe,
            images=imgs,
            image_hashes=hashes,
            prompt=str(c["p1_prompt"]),
            height=h,
            width=w,
            num_inference_steps=4,
            seed=0,
            use_c1_cache=True,
            c1_cache=c1,
            capture_steps=FLUX2_REUSE_STEPS,
            capture_dtype="int8",
            packed_int8=True,
            capture_sketch_step=FLUX2_PROBE_STEP,
            capture_sketch_layers=FLUX2_PROBE_LAYERS,
        )
        cross_bank = cap["capture_bank"]
        cross_sk = cap["sketch_bank"]
        assert cross_bank is not None and cross_sk is not None

        s1 = str(c["s1_prompt"])
        # Record exact unskipped TeaCache rel_l1_trace with threshold=0.0 cleanly alongside Native image
        with install_flux2_teacache(
            pipe.transformer, rel_l1_thresh=0.0, coefficients=LINEAR_TEACACHE_COEFFS, num_steps=4
        ) as tc0:
            nat_r = run_flux2_request(
                pipe,
                images=imgs,
                image_hashes=hashes,
                prompt=s1,
                height=h,
                width=w,
                num_inference_steps=4,
                seed=1,
                use_c1_cache=False,
                uninstrumented=True,
            )
        for tr in tc0.summary()["rel_l1_traces"].values():
            rel_l1_traces.append(tr)
        nat_img = nat_r["image"]
        nat_tot = float(nat_r["timings"]["total_request_s"])

        # Measure Cross early drift scores at step 1 (full fresh compute via tau_fallback=-1)
        cross_probe_cfg = OnlineSelectorConfig(
            model="flux2", mode="cross", probe_step=FLUX2_PROBE_STEP, probe_layers=FLUX2_PROBE_LAYERS,
            tau_reuse=-1.0, tau_fallback=-1.0,
        )
        obs_c = make_gpu_observer(cross_probe_cfg, [cross_sk], k_refs, dev)
        pr_c = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=s1, height=h, width=w,
            num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
            online_observer=obs_c, cross_bank=cross_bank, capture_sketch_step=0, capture_sketch_layers=FLUX2_PROBE_LAYERS,
        )
        scores_cross = {int(k): float(v) for k, v in pr_c["online_decision"]["per_ref_scores"].items()}
        r1_sk0 = pr_c["sketch_bank"]
        assert r1_sk0 is not None

        # Measure Within early drift scores (step 1 vs step 0 of Round 1)
        w_probe_cfg = OnlineSelectorConfig(
            model="flux2", mode="cross", probe_step=1, probe_layers=FLUX2_PROBE_LAYERS,
            tau_reuse=-1.0, tau_fallback=-1.0,
        )
        obs_w = make_gpu_observer(w_probe_cfg, [r1_sk0], k_refs, dev)
        pr_w = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=s1, height=h, width=w,
            num_inference_steps=4, seed=1, online_observer=obs_w,
        )
        scores_within = {int(k): float(v) for k, v in pr_w["online_decision"]["per_ref_scores"].items()}

        # Evaluate cross subsets on Round 1
        cross_outcomes: dict[tuple[str, tuple[int, ...]], dict[str, float]] = {
            ("full_fresh", ()): {"lpips": 0.0, "mac_speedup": 1.0, "e2e_speedup": 1.0}
        }
        within_outcomes: dict[tuple[str, tuple[int, ...]], dict[str, float]] = {
            ("full_fresh", ()): {"lpips": 0.0, "mac_speedup": 1.0, "e2e_speedup": 1.0}
        }
        candidate_subsets: list[tuple[int, ...]] = [tuple(range(k_refs))]
        for leave_k in range(k_refs):
            sub = tuple(j for j in range(k_refs) if j != leave_k)
            if sub not in candidate_subsets:
                candidate_subsets.append(sub)
        if k_refs >= 3:
            best_c = (min(scores_cross, key=lambda k: scores_cross[k]),)
            if best_c not in candidate_subsets:
                candidate_subsets.append(best_c)

        for sub in candidate_subsets:
            pls_c = build_selective_flux2_plans(hashes, sub, reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
            rc = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=s1, height=h, width=w,
                num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
                plans=pls_c, supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
            )
            qmc = compute_image_metrics(nat_img, rc["image"], lpips_metric=lpips_m)
            cross_outcomes[("reuse", tuple(sorted(sub)))] = {
                "lpips": float(qmc["lpips"] or 0.0),
                "mac_speedup": float(rc["theoretical_macs_speedup"]),
                "e2e_speedup": nat_tot / max(1e-6, float(rc["timings"]["total_request_s"])),
            }

            pls_w = build_selective_flux2_plans(
                hashes, sub, reuse_steps=(2, 3), mode="within", anchor_step=1
            )
            rw = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=s1, height=h, width=w,
                num_inference_steps=4, seed=1, plans=pls_w, supply_mode="native", capture_within_step=1,
            )
            qmw = compute_image_metrics(nat_img, rw["image"], lpips_metric=lpips_m)
            within_outcomes[("reuse", tuple(sorted(sub)))] = {
                "lpips": float(qmw["lpips"] or 0.0),
                "mac_speedup": float(rw["theoretical_macs_speedup"]),
                "e2e_speedup": nat_tot / max(1e-6, float(rw["timings"]["total_request_s"])),
            }

        cross_samples.append({"case_id": c["id"], "scores": scores_cross, "outcomes": cross_outcomes, "nat_tot": nat_tot, "nat_img": nat_img, "imgs": imgs, "hashes": hashes, "prompt": s1})
        within_samples.append({"case_id": c["id"], "scores": scores_within, "outcomes": within_outcomes})
        cross_bank.clear()
        cross_sk.clear()
        r1_sk0.clear()
        clean_cuda(dev)

    best_cross_cfg, best_cross_cal = _select_best_selector_cfg(cross_samples, default_selector_config("flux2", mode="cross"))
    best_within_cfg, best_within_cal = _select_best_selector_cfg(within_samples, default_selector_config("flux2", mode="within"))

    # Sweep TeaCache raw L1 threshold candidates purely on Cal12
    tc_cands = suggest_teacache_candidates(rel_l1_traces, is_flux2=True)
    tc_subset = cross_samples[:2] if mode == "smoke" else cross_samples[:6]
    tc_rows: list[dict[str, Any]] = []
    for th in tc_cands:
        lps, skips, spds = [], [], []
        for smp in tc_subset:
            r_tc = run_flux2_teacache(
                pipe, images=smp["imgs"], image_hashes=smp["hashes"], prompt=smp["prompt"],
                height=512, width=512, seed=1, rel_l1_thresh=th, coefficients=LINEAR_TEACACHE_COEFFS,
            )
            qm = compute_image_metrics(smp["nat_img"], r_tc["image"], lpips_metric=lpips_m)
            lps.append(float(qm["lpips"] or 0.0))
            skips.append(float(r_tc["teacache_stats"]["skip_rate"]))
            spds.append(smp["nat_tot"] / max(1e-6, float(r_tc["timings"]["total_request_s"])))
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
    safe_pool = [r for r in nonzero_tc if r["mean_lpips"] <= 0.05]
    safe_row = max(safe_pool, key=lambda r: (r["mean_skip_rate"], -r["mean_lpips"])) if safe_pool else min(nonzero_tc, key=lambda r: (r["mean_lpips"], -r["mean_skip_rate"]))
    cons_row = min(safe_pool, key=lambda r: (r["mean_lpips"], -r["mean_skip_rate"])) if safe_pool else min(nonzero_tc, key=lambda r: (r["mean_lpips"], -r["mean_skip_rate"]))
    faster_pool = [r for r in tc_rows if r["mean_skip_rate"] > safe_row["mean_skip_rate"]]
    fast_row = min(faster_pool, key=lambda r: abs(r["mean_skip_rate"] - 0.50)) if faster_pool else max(tc_rows, key=lambda r: (r["mean_skip_rate"], r["thresh"]))

    return {
        "model": "flux2",
        "calibration_bundle": "multiref_cal12",
        "n_cal_cases": len(cases),
        "online_cross": best_cross_cfg.to_dict(),
        "online_cross_cal_summary": best_cross_cal,
        "strong_within": best_within_cfg.to_dict(),
        "strong_within_cal_summary": best_within_cal,
        "teacache": {
            "coefficients": list(LINEAR_TEACACHE_COEFFS),
            "safe_thresh": float(safe_row["thresh"]),
            "conservative_thresh": float(cons_row["thresh"]),
            "fast_thresh": float(fast_row["thresh"]),
            "candidates_eval": tc_rows,
        },
    }


def _calibrate_qwen(
    rt: PerRefQwenSCARuntime,
    cases: list[dict[str, Any]],
    *,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> dict[str, Any]:
    warmup_qwen_runtime(rt, cases[0])

    cross_samples: list[dict[str, Any]] = []
    within_samples: list[dict[str, Any]] = []
    rel_l1_traces: list[list[float]] = []

    for c_idx, c in enumerate(cases):
        eval_within = (mode == "smoke") or (c_idx % 2 == 0)
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        fe = QwenZeroDriftFrontendCache()
        _, cross_bank, cap_st = rt.generate(
            imgs,
            str(c["p1_prompt"]),
            image_hashes=hashes,
            schedule=build_qwen_schedule("Native", k_refs),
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
        cross_sk = cap_st["sketch_bank"]
        assert cross_bank is not None and cross_sk is not None

        s1 = str(c["s1_prompt"])
        nat_sched = build_qwen_schedule("Native", k_refs)
        with install_qwen_teacache(
            rt.model, rel_l1_thresh=0.0, coefficients=LINEAR_TEACACHE_COEFFS, num_steps=28, cfg=(rt.cfg > 1.0)
        ) as tc0:
            nat_img, _, nat_st = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=nat_sched, seed=1, uninstrumented=True,
            )
        assert nat_img is not None
        for tr in tc0.summary()["rel_l1_traces"].values():
            rel_l1_traces.append(tr)
        nat_tot = float(nat_st["timings"]["total_request_s"])

        # Cross probe scores at step 4 (no reuse) + capture Round-1 step 0 sketch
        obs_c = make_gpu_observer(
            OnlineSelectorConfig(
                model="qwen", mode="cross", probe_step=QWEN_PROBE_STEP, probe_layers=QWEN_PROBE_LAYERS,
                tau_reuse=-1.0, tau_fallback=-1.0, qwen_fallback_mode="fresh",
            ),
            [cross_sk],
            k_refs,
            dev,
        )
        _, _, pr_c = rt.generate(
            imgs, s1, image_hashes=hashes, schedule=nat_sched,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
            online_observer=obs_c, cross_bank=cross_bank,
            capture_sketch_step=(0 if eval_within else None),
            capture_sketch_layers=QWEN_PROBE_LAYERS,
        )
        scores_cross = {int(k): float(v) for k, v in pr_c["online_decision"]["per_ref_scores"].items()}
        r1_sk0 = pr_c["sketch_bank"]

        scores_within: dict[int, float] = {}
        if eval_within:
            assert r1_sk0 is not None
            obs_w = make_gpu_observer(
                OnlineSelectorConfig(
                    model="qwen", mode="cross", probe_step=QWEN_PROBE_STEP, probe_layers=QWEN_PROBE_LAYERS,
                    tau_reuse=-1.0, tau_fallback=-1.0, qwen_fallback_mode="fresh",
                ),
                [r1_sk0],
                k_refs,
                dev,
            )
            _, _, pr_w = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=nat_sched,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
                online_observer=obs_w,
            )
            scores_within = {int(k): float(v) for k, v in pr_w["online_decision"]["per_ref_scores"].items()}

        # Evaluate Late25 fallback
        late25_img, _, late25_st = rt.generate(
            imgs, s1, image_hashes=hashes, schedule=build_qwen_schedule("Cross-SameStep-Late25", k_refs),
            supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
        )
        assert late25_img is not None
        qm_l25 = compute_image_metrics(nat_img, late25_img, lpips_metric=lpips_m)
        cross_outcomes: dict[tuple[str, tuple[int, ...]], dict[str, float]] = {
            ("full_fresh", ()): {"lpips": 0.0, "mac_speedup": 1.0, "e2e_speedup": 1.0},
            ("late25", ()): {
                "lpips": float(qm_l25["lpips"] or 0.0),
                "mac_speedup": float(late25_st["theoretical_macs_speedup"]),
                "e2e_speedup": nat_tot / max(1e-6, float(late25_st["timings"]["total_request_s"])),
            },
        }
        within_outcomes: dict[tuple[str, tuple[int, ...]], dict[str, float]] = {
            ("full_fresh", ()): {"lpips": 0.0, "mac_speedup": 1.0, "e2e_speedup": 1.0},
        }

        candidate_subsets: list[tuple[int, ...]] = [tuple(range(k_refs))]
        for leave_k in range(k_refs):
            sub = tuple(j for j in range(k_refs) if j != leave_k)
            if sub not in candidate_subsets:
                candidate_subsets.append(sub)
        if k_refs >= 3:
            best_c = (min(scores_cross, key=lambda k: scores_cross[k]),)
            if best_c not in candidate_subsets:
                candidate_subsets.append(best_c)

        for sub in candidate_subsets:
            sched_c = build_selective_qwen_schedule(f"Cal-Cross-{sub}", k_refs, sub, mode="cross", start_step=15)
            im_c, _, st_c = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=sched_c,
                supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
            )
            assert im_c is not None
            qm_c = compute_image_metrics(nat_img, im_c, lpips_metric=lpips_m)
            cross_outcomes[("reuse", tuple(sorted(sub)))] = {
                "lpips": float(qm_c["lpips"] or 0.0),
                "mac_speedup": float(st_c["theoretical_macs_speedup"]),
                "e2e_speedup": nat_tot / max(1e-6, float(st_c["timings"]["total_request_s"])),
            }

            if eval_within:
                sched_w = build_selective_qwen_schedule(f"Cal-Within-{sub}", k_refs, sub, mode="within", start_step=15, anchor_step=14)
                im_w, _, st_w = rt.generate(
                    imgs, s1, image_hashes=hashes, schedule=sched_w,
                    supply_mode="native", seed=1,
                )
                assert im_w is not None
                qm_w = compute_image_metrics(nat_img, im_w, lpips_metric=lpips_m)
                within_outcomes[("reuse", tuple(sorted(sub)))] = {
                    "lpips": float(qm_w["lpips"] or 0.0),
                    "mac_speedup": float(st_w["theoretical_macs_speedup"]),
                    "e2e_speedup": nat_tot / max(1e-6, float(st_w["timings"]["total_request_s"])),
                }

        cross_samples.append({"case_id": c["id"], "scores": scores_cross, "outcomes": cross_outcomes, "nat_tot": nat_tot, "nat_img": nat_img, "imgs": imgs, "hashes": hashes, "prompt": s1})
        if eval_within:
            within_samples.append({"case_id": c["id"], "scores": scores_within, "outcomes": within_outcomes})
        cross_bank.clear()
        cross_sk.clear()
        if r1_sk0 is not None:
            r1_sk0.clear()
        clean_cuda(dev)

    best_cross_cfg, best_cross_cal = _select_best_selector_cfg(cross_samples, default_selector_config("qwen", mode="cross"))
    best_within_cfg, best_within_cal = _select_best_selector_cfg(within_samples, default_selector_config("qwen", mode="within"))

    tc_cands = suggest_teacache_candidates(rel_l1_traces, is_flux2=False)
    tc_subset = cross_samples[:2] if mode == "smoke" else cross_samples[:4]
    tc_rows: list[dict[str, Any]] = []
    for th in tc_cands:
        lps, skips, spds = [], [], []
        for smp in tc_subset:
            im_tc, st_tc = run_qwen_teacache(
                rt, images=smp["imgs"], image_hashes=smp["hashes"], prompt=smp["prompt"],
                seed=1, rel_l1_thresh=th, coefficients=LINEAR_TEACACHE_COEFFS,
            )
            assert im_tc is not None
            qm = compute_image_metrics(smp["nat_img"], im_tc, lpips_metric=lpips_m)
            lps.append(float(qm["lpips"] or 0.0))
            skips.append(float(st_tc["teacache_stats"]["skip_rate"]))
            spds.append(smp["nat_tot"] / max(1e-6, float(st_tc["timings"]["total_request_s"])))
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
    safe_pool = [r for r in nonzero_tc if r["mean_lpips"] <= 0.05]
    safe_row = max(safe_pool, key=lambda r: (r["mean_skip_rate"], -r["mean_lpips"])) if safe_pool else min(nonzero_tc, key=lambda r: (r["mean_lpips"], -r["mean_skip_rate"]))
    cons_row = min(safe_pool, key=lambda r: (r["mean_lpips"], -r["mean_skip_rate"])) if safe_pool else min(nonzero_tc, key=lambda r: (r["mean_lpips"], -r["mean_skip_rate"]))
    faster_pool = [r for r in tc_rows if r["mean_skip_rate"] > safe_row["mean_skip_rate"]]
    fast_row = min(faster_pool, key=lambda r: abs(r["mean_skip_rate"] - 0.45)) if faster_pool else max(tc_rows, key=lambda r: (r["mean_skip_rate"], r["thresh"]))

    return {
        "model": "qwen",
        "calibration_bundle": "multiref_cal12",
        "n_cal_cases": len(cases),
        "online_cross": best_cross_cfg.to_dict(),
        "online_cross_cal_summary": best_cross_cal,
        "strong_within": best_within_cfg.to_dict(),
        "strong_within_cal_summary": best_within_cal,
        "teacache": {
            "coefficients": list(LINEAR_TEACACHE_COEFFS),
            "safe_thresh": float(safe_row["thresh"]),
            "conservative_thresh": float(cons_row["thresh"]),
            "fast_thresh": float(fast_row["thresh"]),
            "candidates_eval": tc_rows,
        },
    }


def _aggregate_val_arms(rows: list[dict[str, Any]], oracle_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    arms_order = [
        "Native",
        "Strong-Within-PerRef",
        "TeaCache-Safe",
        "TeaCache-Fast",
        "Cross-WholeBundle",
        "Cross-Fixed-Safe",
        "Fixed-Ref0",
        "Random-PerRef",
        "Online-PerRef",
        "Oracle-PerRef",
    ]
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms_order}
    by_pt_arm: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)
        by_pt_arm[(r["eval_id"], r["arm"])] = r

    agg: list[dict[str, Any]] = []
    for arm in arms_order:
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
        spds = [float(x["e2e_speedup"]) for x in items]
        tots = [float(x["total_request_s"]) for x in items]
        pass05 = sum(1 for v in lps if v <= 0.05)
        pass04 = sum(1 for v in lps if v <= 0.04)
        fb_n = sum(1 for x in items if x.get("fallback_mode") in ("late25", "full_fresh"))
        agg.append(
            {
                "arm": arm,
                "n": len(items),
                "psnr_mean": psnr_info["mse_psnr"],
                "mse_psnr": psnr_info["mse_psnr"],
                "finite_psnr": psnr_info["finite_psnr"],
                "exact_match_rate": psnr_info["exact_match_rate"],
                "lpips_ci": cluster_bootstrap_ci(lp_by_c),
                "lpips_pass_05": f"{pass05}/{len(lps)}",
                "lpips_pass_04": f"{pass04}/{len(lps)}",
                "delta_clip_t_ci": cluster_bootstrap_ci(dct_by_c),
                "delta_mean_ref_clip_i_ci": cluster_bootstrap_ci(dci_by_c),
                "delta_min_ref_clip_i_ci": cluster_bootstrap_ci(dcmin_by_c),
                "mac_speedup_mean": round(float(statistics.mean(macs)), 4),
                "e2e_speedup_mean": round(float(statistics.mean(spds)), 4),
                "e2e_speedup_ci": cluster_bootstrap_ci(spd_by_c),
                "total_s_mean": round(float(statistics.mean(tots)), 4),
                "fallback_rate": round(fb_n / max(1, len(items)), 3),
            }
        )

    # Paired deltas vs baselines & Oracle regret / Top-1 accuracy (case-clustered 95% CI)
    eval_ids = sorted({r["eval_id"] for r in rows})
    paired_deltas: dict[str, Any] = {}
    for base_arm in ("Cross-WholeBundle", "Strong-Within-PerRef", "Random-PerRef", "Fixed-Ref0", "TeaCache-Safe", "Oracle-PerRef"):
        dlps_c: dict[str, list[float]] = {}
        dspds_c: dict[str, list[float]] = {}
        dclipt_c: dict[str, list[float]] = {}
        dclipi_c: dict[str, list[float]] = {}
        for eid in eval_ids:
            ro = by_pt_arm.get((eid, "Online-PerRef"))
            rb = by_pt_arm.get((eid, base_arm))
            if ro is None or rb is None:
                continue
            cid = str(ro["case_id"])
            if ro.get("lpips") is not None and rb.get("lpips") is not None:
                dlps_c.setdefault(cid, []).append(float(ro["lpips"]) - float(rb["lpips"]))
            dspds_c.setdefault(cid, []).append(float(ro["e2e_speedup"]) - float(rb["e2e_speedup"]))
            if ro.get("delta_clip_t") is not None and rb.get("delta_clip_t") is not None:
                dclipt_c.setdefault(cid, []).append(float(ro["delta_clip_t"]) - float(rb["delta_clip_t"]))
            if ro.get("delta_mean_ref_clip_i") is not None and rb.get("delta_mean_ref_clip_i") is not None:
                dclipi_c.setdefault(cid, []).append(float(ro["delta_mean_ref_clip_i"]) - float(rb["delta_mean_ref_clip_i"]))
        paired_deltas[f"Online_minus_{base_arm}"] = {
            "delta_lpips_ci": cluster_bootstrap_ci(dlps_c),
            "delta_e2e_speedup_ci": cluster_bootstrap_ci(dspds_c),
            "delta_clip_t_diff_ci": cluster_bootstrap_ci(dclipt_c),
            "delta_mean_clip_i_diff_ci": cluster_bootstrap_ci(dclipi_c),
        }

    top1_hits = 0
    top1_elig = 0
    for orc in oracle_rows:
        if orc.get("eligible_top1"):
            top1_elig += 1
            if orc.get("online_top1_match"):
                top1_hits += 1

    online_sum = next((a for a in agg if a["arm"] == "Online-PerRef"), {})
    whole_sum = next((a for a in agg if a["arm"] == "Cross-WholeBundle"), {})
    within_sum = next((a for a in agg if a["arm"] == "Strong-Within-PerRef"), {})
    rand_sum = next((a for a in agg if a["arm"] == "Random-PerRef"), {})
    fix0_sum = next((a for a in agg if a["arm"] == "Fixed-Ref0"), {})

    def _m(entry: dict[str, Any], key: str) -> float:
        return float((entry.get(key) or {}).get("mean") or 999.0)

    scorecard = {
        "sensitive_ref_top1_acc": round(top1_hits / top1_elig, 4) if top1_elig > 0 else None,
        "sensitive_ref_top1_counts": f"{top1_hits}/{top1_elig}",
        "beats_wholebundle_lpips": _m(online_sum, "lpips_ci") <= _m(whole_sum, "lpips_ci"),
        "beats_within_lpips_or_speedup": (
            _m(online_sum, "lpips_ci") <= _m(within_sum, "lpips_ci")
            or float(online_sum.get("e2e_speedup_mean") or 0.0) >= float(within_sum.get("e2e_speedup_mean") or 0.0)
        ),
        "beats_random_lpips": _m(online_sum, "lpips_ci") <= _m(rand_sum, "lpips_ci"),
        "beats_fixed_ref0_lpips": _m(online_sum, "lpips_ci") <= _m(fix0_sum, "lpips_ci"),
        "paired_deltas": paired_deltas,
    }
    return agg, scorecard


def _validate_flux2(
    pipe: Any,
    cases: list[dict[str, Any]],
    cal: dict[str, Any],
    *,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> dict[str, Any]:
    warmup_flux2_pipeline(pipe, cases[0], resolution=512)
    cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
    within_cfg = OnlineSelectorConfig.from_dict(cal["strong_within"])
    tc_safe = float(cal["teacache"]["safe_thresh"])
    tc_fast = float(cal["teacache"]["fast_thresh"])
    tc_coeffs = tuple(float(x) for x in cal["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))

    rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []

    for c_idx, c in enumerate(cases):
        imgs, hashes, h, w = resize_case_images(c, resolution=512)
        k_refs = len(imgs)
        c1 = Flux2C1Cache()
        cap = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=str(c["p1_prompt"]), height=h, width=w,
            num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
            capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
            capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
        )
        cross_bank = cap["capture_bank"]
        cross_sk = cap["sketch_bank"]
        assert cross_bank is not None and cross_sk is not None

        prompt_keys = ["s1_prompt"] if mode == "smoke" else ["s1_prompt", "s2_prompt"]
        for p_idx, pkey in enumerate(prompt_keys):
            prompt = str(c[pkey])
            eval_seed = 1 + p_idx
            eval_id = f"{c['id']}_p{p_idx + 1}"

            # 1. Native (Uninstrumented)
            nat_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
                num_inference_steps=4, seed=eval_seed, use_c1_cache=False, uninstrumented=True,
            )
            nat_img = nat_r["image"]
            nat_tot = float(nat_r["timings"]["total_request_s"])
            nat_clip_t = clip_m.text_image_sim(nat_img, prompt) if clip_m.available else None
            nat_ref_sims = clip_m.per_ref_subject_sims(nat_img, imgs) if clip_m.available else None

            def _record_row(arm_name: str, res_dict: dict[str, Any], *, reuse_refs: list[int], fb_mode: str = "none") -> dict[str, Any]:
                qm = compute_full_quality_metrics(
                    nat_img,
                    res_dict["image"],
                    prompt=prompt,
                    ref_images=imgs,
                    lpips_metric=lpips_m,
                    clip_metric=clip_m,
                    cached_native_clip_t=nat_clip_t,
                    cached_native_ref_sims=nat_ref_sims,
                )
                tot_s = float(res_dict["timings"]["total_request_s"])
                row = {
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
                    "ssim": round(float(qm["ssim"]), 4),
                    "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                    "clip_sim_to_native": qm["clip_sim_to_native"],
                    "clip_t_cand": qm["clip_t_cand"],
                    "delta_clip_t": qm["delta_clip_t"],
                    "mean_ref_clip_i_cand": qm["mean_ref_clip_i_cand"],
                    "min_ref_clip_i_cand": qm["min_ref_clip_i_cand"],
                    "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                    "delta_min_ref_clip_i": qm["delta_min_ref_clip_i"],
                    "rgb_mean_shift": round(float(qm["rgb_mean_shift"]), 2),
                    "mac_speedup": round(float(res_dict["theoretical_macs_speedup"]), 4),
                    "total_request_s": round(tot_s, 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
                    "online_decision": res_dict.get("online_decision"),
                    "teacache_stats": res_dict.get("teacache_stats"),
                }
                rows.append(row)
                return row

            _record_row("Native", nat_r, reuse_refs=[], fb_mode="full_fresh")

            # 2. Strong-Within-PerRef (true single-pass GPU observer)
            w_sk0 = GpuSketchBank(probe_step=0, probe_layers=within_cfg.probe_layers, pool_stride=within_cfg.pool_stride, n_refs=k_refs)
            obs_w = make_gpu_observer(within_cfg, [w_sk0], k_refs, dev)
            w_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
                num_inference_steps=4, seed=eval_seed, supply_mode="native",
                capture_sketch_step=0, capture_sketch_layers=within_cfg.probe_layers,
                capture_within_step=within_cfg.within_anchor_step, online_observer=obs_w,
            )
            dec_w = w_r.get("online_decision") or {}
            _record_row("Strong-Within-PerRef", w_r, reuse_refs=list(dec_w.get("reuse_refs", [])), fb_mode=str(dec_w.get("fallback_mode", "none")))
            w_sk0.clear()

            # 3 & 4. TeaCache-Safe & TeaCache-Fast
            tc_s_r = run_flux2_teacache(
                pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
                seed=eval_seed, rel_l1_thresh=tc_safe, coefficients=tc_coeffs,
            )
            _record_row("TeaCache-Safe", tc_s_r, reuse_refs=[], fb_mode="none")
            tc_f_r = run_flux2_teacache(
                pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
                seed=eval_seed, rel_l1_thresh=tc_fast, coefficients=tc_coeffs,
            )
            _record_row("TeaCache-Fast", tc_f_r, reuse_refs=[], fb_mode="none")

            # 5. Cross-WholeBundle
            pls_wb = build_selective_flux2_plans(hashes, list(range(k_refs)), reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
            wb_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
                num_inference_steps=4, seed=eval_seed, use_c1_cache=True, c1_cache=c1,
                plans=pls_wb, supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
            )
            wb_row = _record_row("Cross-WholeBundle", wb_r, reuse_refs=list(range(k_refs)))

            # 6. Cross-Fixed-Safe (Step3-only)
            pls_safe = build_selective_flux2_plans(hashes, list(range(k_refs)), reuse_steps=FLUX2_SAFE_REUSE_STEPS, mode="cross")
            sf_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
                num_inference_steps=4, seed=eval_seed, use_c1_cache=True, c1_cache=c1,
                plans=pls_safe, supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
            )
            _record_row("Cross-Fixed-Safe", sf_r, reuse_refs=list(range(k_refs)))

            # 7. Fixed-Ref0 (keep ref 0 fresh, reuse others)
            fix0_reuse = tuple(range(1, k_refs))
            pls_fix0 = build_selective_flux2_plans(hashes, fix0_reuse, reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
            f0_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
                num_inference_steps=4, seed=eval_seed, use_c1_cache=True, c1_cache=c1,
                plans=pls_fix0, supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
            )
            _record_row("Fixed-Ref0", f0_r, reuse_refs=list(fix0_reuse))

            # 8. Online-PerRef (true single-pass GPU observer)
            obs_c = make_gpu_observer(cross_cfg, [cross_sk], k_refs, dev)
            on_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
                num_inference_steps=4, seed=eval_seed, use_c1_cache=True, c1_cache=c1,
                supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True, online_observer=obs_c,
            )
            dec_c = on_r["online_decision"] or {}
            on_reuse = list(dec_c.get("reuse_refs", [])) if dec_c.get("fallback_mode") == "none" else []
            _record_row("Online-PerRef", on_r, reuse_refs=on_reuse, fb_mode=str(dec_c.get("fallback_mode", "full_fresh")))

            # 9. Random-PerRef (budget-matched random subset of same size as Online-PerRef or k_refs - 1)
            rng = random.Random(1000 * c_idx + p_idx + 7)
            rand_n = len(on_reuse) if on_reuse else max(1, k_refs - 1)
            rand_sub = sorted(rng.sample(range(k_refs), min(k_refs, rand_n)))
            pls_rnd = build_selective_flux2_plans(hashes, rand_sub, reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
            rnd_r = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
                num_inference_steps=4, seed=eval_seed, use_c1_cache=True, c1_cache=c1,
                plans=pls_rnd, supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
            )
            _record_row("Random-PerRef", rnd_r, reuse_refs=rand_sub)

            # 10. Oracle-PerRef (post-hoc best subset; reuses exact matching runs when already computed)
            subset_candidates: list[tuple[int, ...]] = [tuple(range(k_refs))]
            for leave_k in range(k_refs):
                subset_candidates.append(tuple(j for j in range(k_refs) if j != leave_k))
            seen_cache: dict[tuple[int, ...], dict[str, Any]] = {
                tuple(range(k_refs)): wb_r,
                fix0_reuse: f0_r,
                tuple(sorted(rand_sub)): rnd_r,
            }
            if dec_c.get("fallback_mode") == "none":
                seen_cache[tuple(sorted(on_reuse))] = on_r

            leave1_lpips: dict[int, float] = {}
            best_orc_sub = tuple(range(k_refs))
            best_orc_res = wb_r
            best_orc_lp = float(wb_row["lpips"] or 999.0)
            for sub in subset_candidates:
                if sub in seen_cache:
                    rr = seen_cache[sub]
                else:
                    pls_o = build_selective_flux2_plans(hashes, sub, reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
                    rr = run_flux2_request(
                        pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
                        num_inference_steps=4, seed=eval_seed, use_c1_cache=True, c1_cache=c1,
                        plans=pls_o, supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                    )
                    seen_cache[sub] = rr
                lp_v = float(compute_image_metrics(nat_img, rr["image"], lpips_metric=lpips_m)["lpips"] or 999.0)
                if len(sub) == k_refs - 1:
                    missing_j = [j for j in range(k_refs) if j not in sub][0]
                    leave1_lpips[missing_j] = lp_v
                if lp_v < best_orc_lp - 1e-4:
                    best_orc_lp = lp_v
                    best_orc_sub = sub
                    best_orc_res = rr
            if dec_c.get("fallback_mode") == "full_fresh" and best_orc_lp > 0.04:
                _record_row("Oracle-PerRef", nat_r, reuse_refs=[], fb_mode="full_fresh")
            else:
                _record_row("Oracle-PerRef", best_orc_res, reuse_refs=list(best_orc_sub))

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

    summary_arms, scorecard = _aggregate_val_arms(rows, oracle_rows)
    return {
        "model": "flux2-klein-4b",
        "validation_bundle": "multiref_holdout12",
        "n_cases": len(cases),
        "n_eval_points": len({r["eval_id"] for r in rows}),
        "rows": rows,
        "oracle_diagnostics": oracle_rows,
        "arm_summary": summary_arms,
        "scorecard": scorecard,
    }


def _validate_qwen(
    rt: PerRefQwenSCARuntime,
    cases: list[dict[str, Any]],
    cal: dict[str, Any],
    *,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> dict[str, Any]:
    warmup_qwen_runtime(rt, cases[0])
    cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
    within_cfg = OnlineSelectorConfig.from_dict(cal["strong_within"])
    tc_safe = float(cal["teacache"]["safe_thresh"])
    tc_fast = float(cal["teacache"]["fast_thresh"])
    tc_coeffs = tuple(float(x) for x in cal["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))

    rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []

    for c_idx, c in enumerate(cases):
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        fe = QwenZeroDriftFrontendCache()
        _, cross_bank, cap_st = rt.generate(
            imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=build_qwen_schedule("Native", k_refs),
            capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
        )
        cross_sk = cap_st["sketch_bank"]
        assert cross_bank is not None and cross_sk is not None
        nat_sched = build_qwen_schedule("Native", k_refs)

        prompt_keys = ["s1_prompt"] if mode == "smoke" else ["s1_prompt", "s2_prompt"]
        for p_idx, pkey in enumerate(prompt_keys):
            prompt = str(c[pkey])
            eval_seed = 1 + p_idx
            eval_id = f"{c['id']}_p{p_idx + 1}"

            nat_img, _, nat_st = rt.generate(
                imgs, prompt, image_hashes=hashes, schedule=nat_sched, seed=eval_seed, uninstrumented=True,
            )
            assert nat_img is not None
            nat_tot = float(nat_st["timings"]["total_request_s"])
            nat_clip_t = clip_m.text_image_sim(nat_img, prompt) if clip_m.available else None
            nat_ref_sims = clip_m.per_ref_subject_sims(nat_img, imgs) if clip_m.available else None

            def _record_row(arm_name: str, im: Any, st: dict[str, Any], *, reuse_refs: list[int], fb_mode: str = "none") -> dict[str, Any]:
                assert im is not None
                qm = compute_full_quality_metrics(
                    nat_img, im, prompt=prompt, ref_images=imgs,
                    lpips_metric=lpips_m, clip_metric=clip_m,
                    cached_native_clip_t=nat_clip_t, cached_native_ref_sims=nat_ref_sims,
                )
                tot_s = float(st["timings"]["total_request_s"])
                row = {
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
                    "ssim": round(float(qm["ssim"]), 4),
                    "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                    "clip_sim_to_native": qm["clip_sim_to_native"],
                    "clip_t_cand": qm["clip_t_cand"],
                    "delta_clip_t": qm["delta_clip_t"],
                    "mean_ref_clip_i_cand": qm["mean_ref_clip_i_cand"],
                    "min_ref_clip_i_cand": qm["min_ref_clip_i_cand"],
                    "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                    "delta_min_ref_clip_i": qm["delta_min_ref_clip_i"],
                    "rgb_mean_shift": round(float(qm["rgb_mean_shift"]), 2),
                    "mac_speedup": round(float(st["theoretical_macs_speedup"]), 4),
                    "total_request_s": round(tot_s, 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
                    "online_decision": st.get("online_decision"),
                    "teacache_stats": st.get("teacache_stats"),
                }
                rows.append(row)
                return row

            _record_row("Native", nat_img, nat_st, reuse_refs=[], fb_mode="full_fresh")

            w_sk0 = GpuSketchBank(probe_step=0, probe_layers=within_cfg.probe_layers, pool_stride=within_cfg.pool_stride, n_refs=k_refs)
            obs_w = make_gpu_observer(within_cfg, [w_sk0], k_refs, dev)
            w_im, _, w_st = rt.generate(
                imgs, prompt, image_hashes=hashes, schedule=nat_sched, supply_mode="native",
                capture_sketch_step=0, capture_sketch_layers=within_cfg.probe_layers,
                online_observer=obs_w, seed=eval_seed,
            )
            dec_w = w_st.get("online_decision") or {}
            _record_row("Strong-Within-PerRef", w_im, w_st, reuse_refs=list(dec_w.get("reuse_refs", [])), fb_mode=str(dec_w.get("fallback_mode", "none")))
            w_sk0.clear()

            tc_s_im, tc_s_st = run_qwen_teacache(rt, images=imgs, image_hashes=hashes, prompt=prompt, seed=eval_seed, rel_l1_thresh=tc_safe, coefficients=tc_coeffs)
            _record_row("TeaCache-Safe", tc_s_im, tc_s_st, reuse_refs=[])
            tc_f_im, tc_f_st = run_qwen_teacache(rt, images=imgs, image_hashes=hashes, prompt=prompt, seed=eval_seed, rel_l1_thresh=tc_fast, coefficients=tc_coeffs)
            _record_row("TeaCache-Fast", tc_f_im, tc_f_st, reuse_refs=[])

            wb_im, _, wb_st = rt.generate(
                imgs, prompt, image_hashes=hashes, schedule=build_qwen_schedule("Cross-SameStep-Late50", k_refs),
                supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=eval_seed,
            )
            wb_row = _record_row("Cross-WholeBundle", wb_im, wb_st, reuse_refs=list(range(k_refs)))

            l25_im, _, l25_st = rt.generate(
                imgs, prompt, image_hashes=hashes, schedule=build_qwen_schedule("Cross-SameStep-Late25", k_refs),
                supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=eval_seed,
            )
            _record_row("Cross-Fixed-Safe", l25_im, l25_st, reuse_refs=list(range(k_refs)))

            fix0_reuse = tuple(range(1, k_refs))
            f0_im, _, f0_st = rt.generate(
                imgs, prompt, image_hashes=hashes,
                schedule=build_selective_qwen_schedule("Fixed-Ref0", k_refs, fix0_reuse, mode="cross", start_step=15),
                supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=eval_seed,
            )
            _record_row("Fixed-Ref0", f0_im, f0_st, reuse_refs=list(fix0_reuse))

            obs_c = make_gpu_observer(cross_cfg, [cross_sk], k_refs, dev)
            on_im, _, on_st = rt.generate(
                imgs, prompt, image_hashes=hashes, schedule=nat_sched,
                supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                online_observer=obs_c, seed=eval_seed,
            )
            dec_c = on_st["online_decision"] or {}
            on_reuse = list(dec_c.get("reuse_refs", [])) if dec_c.get("fallback_mode") == "none" else []
            _record_row("Online-PerRef", on_im, on_st, reuse_refs=on_reuse, fb_mode=str(dec_c.get("fallback_mode", "full_fresh")))

            rng = random.Random(1000 * c_idx + p_idx + 7)
            rand_n = len(on_reuse) if on_reuse else max(1, k_refs - 1)
            rand_sub = sorted(rng.sample(range(k_refs), min(k_refs, rand_n)))
            rnd_im, _, rnd_st = rt.generate(
                imgs, prompt, image_hashes=hashes,
                schedule=build_selective_qwen_schedule("Random-PerRef", k_refs, rand_sub, mode="cross", start_step=15),
                supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=eval_seed,
            )
            _record_row("Random-PerRef", rnd_im, rnd_st, reuse_refs=rand_sub)

            subset_candidates: list[tuple[int, ...]] = [tuple(range(k_refs))]
            for leave_k in range(k_refs):
                subset_candidates.append(tuple(j for j in range(k_refs) if j != leave_k))
            seen_cache: dict[tuple[int, ...], tuple[Any, dict[str, Any]]] = {
                tuple(range(k_refs)): (wb_im, wb_st),
                fix0_reuse: (f0_im, f0_st),
                tuple(sorted(rand_sub)): (rnd_im, rnd_st),
            }
            if dec_c.get("fallback_mode") == "none":
                seen_cache[tuple(sorted(on_reuse))] = (on_im, on_st)

            leave1_lpips: dict[int, float] = {}
            best_orc_sub = tuple(range(k_refs))
            best_orc_pair = (wb_im, wb_st)
            best_orc_lp = float(wb_row["lpips"] or 999.0)
            for sub in subset_candidates:
                if sub in seen_cache:
                    im_o, st_o = seen_cache[sub]
                else:
                    im_o, _, st_o = rt.generate(
                        imgs, prompt, image_hashes=hashes,
                        schedule=build_selective_qwen_schedule(f"Oracle-{sub}", k_refs, sub, mode="cross", start_step=15),
                        supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=eval_seed,
                    )
                    seen_cache[sub] = (im_o, st_o)
                assert im_o is not None
                lp_v = float(compute_image_metrics(nat_img, im_o, lpips_metric=lpips_m)["lpips"] or 999.0)
                if len(sub) == k_refs - 1:
                    missing_j = [j for j in range(k_refs) if j not in sub][0]
                    leave1_lpips[missing_j] = lp_v
                if lp_v < best_orc_lp - 1e-4:
                    best_orc_lp = lp_v
                    best_orc_sub = sub
                    best_orc_pair = (im_o, st_o)

            l25_lp = float(compute_image_metrics(nat_img, l25_im, lpips_metric=lpips_m)["lpips"] or 999.0)
            if l25_lp < best_orc_lp - 1e-4 and best_orc_lp > 0.04:
                _record_row("Oracle-PerRef", l25_im, l25_st, reuse_refs=list(range(k_refs)), fb_mode="late25")
            else:
                _record_row("Oracle-PerRef", best_orc_pair[0], best_orc_pair[1], reuse_refs=list(best_orc_sub))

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

    summary_arms, scorecard = _aggregate_val_arms(rows, oracle_rows)
    return {
        "model": "qwen-2509",
        "validation_bundle": "multiref_holdout12",
        "n_cases": len(cases),
        "n_eval_points": len({r["eval_id"] for r in rows}),
        "rows": rows,
        "oracle_diagnostics": oracle_rows,
        "arm_summary": summary_arms,
        "scorecard": scorecard,
    }


def _render_val_md(shard_id: str, res: dict[str, Any], wall_s: float, mode: str, gpu_idx: int) -> str:
    lines = [
        f"# {shard_id}: Val12 10-Arm Evaluation ({res['model']})",
        "",
        f"- **Mode**: `{mode}` | **GPU**: `{gpu_idx}` | **Eval Points**: `{res['n_eval_points']}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "| Arm | N | PSNR | LPIPS [95% CI] | LPIPS<=0.05 | dCLIP-T | dCLIP-I(mean) | dCLIP-I(min) | MAC Spd | E2E Spd | FB Rate |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in res["arm_summary"]:
        lc = a["lpips_ci"]
        l_str = f"{lc['mean']:.4f} [{lc['ci_low']:.4f},{lc['ci_high']:.4f}]" if lc.get("mean") is not None else "-"
        dct = a["delta_clip_t_ci"].get("mean")
        dci = a["delta_mean_ref_clip_i_ci"].get("mean")
        dcmin = a["delta_min_ref_clip_i_ci"].get("mean")
        lines.append(
            f"| {a['arm']} | {a['n']} | {a['psnr_mean'] or '-'} | {l_str} | {a['lpips_pass_05']} | "
            f"{'-' if dct is None else f'{dct:+.4f}'} | {'-' if dci is None else f'{dci:+.4f}'} | "
            f"{'-' if dcmin is None else f'{dcmin:+.4f}'} | {a['mac_speedup_mean']:.3f}x | "
            f"{a['e2e_speedup_mean']:.3f}x | {100.0 * a['fallback_rate']:.1f}% |"
        )
    sc = res["scorecard"]
    lines.extend(
        [
            "",
            "## Go/No-Go Scorecard",
            "",
            f"- **Sensitive-Ref Top-1 Accuracy**: `{sc['sensitive_ref_top1_acc']}` (`{sc['sensitive_ref_top1_counts']}`)",
            f"- **Beats Cross-WholeBundle LPIPS**: `{sc['beats_wholebundle_lpips']}`",
            f"- **Beats Strong-Within-PerRef (LPIPS or Speedup)**: `{sc['beats_within_lpips_or_speedup']}`",
            f"- **Beats Random-PerRef LPIPS**: `{sc['beats_random_lpips']}`",
            f"- **Beats Fixed-Ref0 LPIPS**: `{sc['beats_fixed_ref0_lpips']}`",
        ]
    )
    return "\n".join(lines)


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", cfg.get("shard", "H1")))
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

    cal_path = Path(cfg.get("calibration_path") or (out_dir.parent / f"frozen_calibration_{model}.json"))

    if phase == "cal" and not bool(cfg.get("force_recalibrate", False)):
        min_cases = 2 if mode == "smoke" else 12
        cand_dirs: list[Path] = [out_dir.parent.resolve()]
        if cfg.get("v2_run_dir"):
            cand_dirs.append(Path(str(cfg["v2_run_dir"])).expanduser().resolve())
        if cfg.get("results_root"):
            cand_dirs.append(Path(str(cfg["results_root"])).expanduser().resolve())
        h4_cal_sid = "H4B_cal_F" if model == "flux2" else "H4B_cal_Q"
        h1_cal_sid = "H1F_cal" if model == "flux2" else "H1Q_cal"
        src_cands: list[Path] = []
        for d in cand_dirs:
            src_cands.extend(
                [
                    d / f"frozen_calibration_h4b_{model}.json",
                    d / f"frozen_calibration_{model}.json",
                    d / h4_cal_sid / "result.json",
                    d / h1_cal_sid / "result.json",
                ]
            )
        reused_obj: dict[str, Any] | None = None
        reused_src: str | None = None
        for sp in src_cands:
            if not sp.is_file():
                continue
            try:
                raw = json.loads(sp.read_text(encoding="utf-8"))
                obj = raw["calibration"] if ("calibration" in raw and isinstance(raw["calibration"], dict)) else raw
                if (
                    isinstance(obj, dict)
                    and "online_cross" in obj
                    and "strong_within" in obj
                    and "teacache" in obj
                    and int(obj.get("n_cal_cases", 0)) >= min_cases
                ):
                    reused_obj = obj
                    reused_src = str(sp)
                    break
            except Exception:
                continue
        if reused_obj is not None:
            cal_path.parent.mkdir(parents=True, exist_ok=True)
            cal_path.write_text(json.dumps(reused_obj, indent=2) + "\n", encoding="utf-8")
            wall_s = time.perf_counter() - t0
            payload = {
                "shard": shard_id,
                "status": "ok",
                "mode": mode,
                "gpu_idx": gpu_idx,
                "phase": "cal",
                "model": model,
                "calibration_path": str(cal_path),
                "reused_from": reused_src,
                "calibration": reused_obj,
                "wall_seconds": round(wall_s, 2),
                "finished_at": utc_now(),
            }
            md = "\n".join(
                [
                    f"# {shard_id}: Cal12 Threshold Calibration ({model}) [Reused]",
                    "",
                    f"- **Reused From**: `{reused_src}` -> `{cal_path}`",
                    f"- **Cases**: `{reused_obj.get('n_cal_cases')}` | **Wall(s)**: `{wall_s:.2f}`",
                ]
            )
            write_shard_outputs(out_dir, payload, md)
            return payload

    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        if phase == "cal":
            cal_bundle = load_multiref_bundle("multiref_cal12")
            cal_cases = cal_bundle["cases"][:2] if mode == "smoke" else cal_bundle["cases"]
            if model == "flux2":
                pipe_f, load_info = load_flux2_pipeline(str(model_path), device=lease.torch_device)
                cal_obj = _calibrate_flux2(pipe_f, cal_cases, mode=mode, lpips_m=lpips_m, dev=dev)
                del pipe_f
            else:
                pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
                rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
                cal_obj = _calibrate_qwen(rt_q, cal_cases, mode=mode, lpips_m=lpips_m, dev=dev)
                del pipe_q, rt_q
            clean_cuda(dev)
            cal_path.parent.mkdir(parents=True, exist_ok=True)
            cal_path.write_text(json.dumps(cal_obj, indent=2) + "\n", encoding="utf-8")
            wall_s = time.perf_counter() - t0
            payload = {
                "shard": shard_id,
                "status": "ok",
                "mode": mode,
                "gpu_idx": gpu_idx,
                "phase": "cal",
                "model": model,
                "calibration_path": str(cal_path),
                "calibration": cal_obj,
                "load_info": load_info,
                "wall_seconds": round(wall_s, 2),
                "finished_at": utc_now(),
            }
            md = "\n".join(
                [
                    f"# {shard_id}: Cal12 Threshold Calibration ({model})",
                    "",
                    f"- **Calibration Path**: `{cal_path}` | **Cases**: `{cal_obj['n_cal_cases']}` | **Wall(s)**: `{wall_s:.2f}`",
                    f"- **Online Cross**: `{cal_obj['online_cross']}` -> `{cal_obj['online_cross_cal_summary']}`",
                    f"- **Strong Within**: `{cal_obj['strong_within']}` -> `{cal_obj['strong_within_cal_summary']}`",
                    f"- **TeaCache**: `safe={cal_obj['teacache']['safe_thresh']}`, `fast={cal_obj['teacache']['fast_thresh']}`",
                ]
            )
            write_shard_outputs(out_dir, payload, md)
            return payload

        if not cal_path.is_file():
            raise FileNotFoundError(f"Frozen Cal12 calibration file missing: {cal_path}")
        cal_obj = json.loads(cal_path.read_text(encoding="utf-8"))
        val_bundle = load_multiref_bundle("multiref_holdout12")
        val_cases = val_bundle["cases"][:2] if mode == "smoke" else val_bundle["cases"]
        if model == "flux2":
            pipe_f, load_info = load_flux2_pipeline(str(model_path), device=lease.torch_device)
            val_obj = _validate_flux2(pipe_f, val_cases, cal_obj, mode=mode, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            del pipe_f
        else:
            pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
            rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            val_obj = _validate_qwen(rt_q, val_cases, cal_obj, mode=mode, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            del pipe_q, rt_q
        clean_cuda(dev)
        wall_s = time.perf_counter() - t0
        payload = {
            "shard": shard_id,
            "status": "ok",
            "mode": mode,
            "gpu_idx": gpu_idx,
            "phase": "val",
            "model": model,
            "calibration_path": str(cal_path),
            "load_info": load_info,
            "wall_seconds": round(wall_s, 2),
            "finished_at": utc_now(),
            **val_obj,
        }
        write_shard_outputs(out_dir, payload, _render_val_md(shard_id, val_obj, wall_s, mode, gpu_idx))
        return payload
