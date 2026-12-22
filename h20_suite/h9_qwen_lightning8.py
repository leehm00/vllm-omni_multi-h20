# SPDX-License-Identifier: Apache-2.0
"""Shard H9 (v2.6): Qwen-Image-Edit-2509 Lightning 8-Step LoRA Matrix Closure & P0 Gates."""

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
    find_qwen_lightning_lora,
    find_qwen_model,
    utc_now,
)
from .h1_cal_val_selector import _select_best_selector_cfg
from .h4_naive_baselines import _compute_break_even, _pick_safe_and_fast
from .h4_public_datasets import _aggregate_public_rows, _resize_to_512_multiple32
from .h6_matrix_closure import _build_r5_row, _record_eval_row, aggregate_dense_eval_rows
from .h8_p0_gates import (
    _compute_aging_crossover_curve,
    _compute_drift_decomposition,
    _entry_to_f32_kv,
    _extract_h2d_metrics,
    _rel_l2,
    _select_oracle_combos,
    _summarize_3way_oracle,
    _summarize_aging_crossover,
    _tail_swap_spec,
)
from .metrics import (
    OfflineClipImageMetric,
    OfflineLpipsMetric,
    compute_full_quality_metrics,
    compute_image_metrics,
    rgb_sha256,
    summarize_psnr_mse,
)
from .naive_baselines import (
    DBCacheConfig,
    RegionEConfig,
    ToCaConfig,
    install_qwen_cachedit,
    run_qwen_cachedit,
    run_qwen_naive_regione,
    run_qwen_online_plus_cachedit,
    run_qwen_toca,
    suggest_cachedit_candidates,
)
from .online_selector import GpuSketchBank, OnlineDecision, OnlineSelectorConfig
from .public_datasets import PublicMultiTurnCase, load_imgedit_sessions, load_magicbrush_sessions
from .qwen_runtime import (
    QWEN_LIGHTNING8_BRANCHES,
    QWEN_LIGHTNING8_LATE25_START_STEP,
    QWEN_LIGHTNING8_LATE50_CALLS,
    QWEN_LIGHTNING8_LATE50_START_STEP,
    QWEN_LIGHTNING8_PROBE_STEP,
    QWEN_LIGHTNING8_STEPS,
    QWEN_LIGHTNING8_WITHIN_ANCHOR_STEP,
    PerRefQwenSCARuntime,
    QwenZeroDriftFrontendCache,
    build_3way_qwen_schedule,
    build_aging_handoff_qwen_schedule,
    build_qwen_schedule,
    load_qwen_lightning8_pipeline,
    mutate_qwen_schedule_from_decision,
)
from .teacache_baseline import LINEAR_TEACACHE_COEFFS, install_qwen_teacache
from .v2_helpers import (
    QWEN_PROBE_LAYERS,
    make_gpu_observer,
    remap_kv_bank_refs,
    remap_sketch_bank_refs,
    resize_case_images,
    run_qwen_teacache,
    suggest_teacache_candidates,
    warmup_qwen_runtime,
)

MODEL_LABEL = "qwen-2509-lightning-8step"

EVAL_ARMS_11: tuple[str, ...] = (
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

APPLICABLE_ARMS_8: tuple[str, ...] = (
    "Native",
    "Online-PerRef-AlgoOnly",
    "Online-PerRef-FullSystem",
    "Combined-Online+CacheDiT",
    "TeaCache-Safe",
    "CacheDiT-Safe",
    "ToCa-Safe",
    "RegionE-Safe",
)


def _lightning8_layout(n_steps: int, *, n_layers: int = 60) -> dict[str, Any]:
    """Return step & probe layout for 8-step formal or 4-step smoke Qwen Lightning runs."""
    probe_layers = tuple(l for l in QWEN_PROBE_LAYERS if l < int(n_layers)) or (0,)
    if int(n_steps) == QWEN_LIGHTNING8_STEPS:
        return {
            "steps": QWEN_LIGHTNING8_STEPS,
            "branches": QWEN_LIGHTNING8_BRANCHES,
            "probe_step": QWEN_LIGHTNING8_PROBE_STEP,
            "within_anchor_step": QWEN_LIGHTNING8_WITHIN_ANCHOR_STEP,
            "reuse_start_cross": QWEN_LIGHTNING8_LATE50_START_STEP,
            "late25_start": QWEN_LIGHTNING8_LATE25_START_STEP,
            "late50_calls": QWEN_LIGHTNING8_LATE50_CALLS,
            "matched_starts": (4, 3, 2),
            "db_warmup": 2,
            "toca_refresh": 2,
            "reg_warmup": 2,
            "reg_post": 1,
            "reg_refresh": (5,),
            "probe_layers": probe_layers,
        }
    return {
        "steps": int(n_steps),
        "branches": QWEN_LIGHTNING8_BRANCHES,
        "probe_step": 1,
        "within_anchor_step": 1,
        "reuse_start_cross": 2,
        "late25_start": 3,
        "late50_calls": (2, 3),
        "matched_starts": (2, 1),
        "db_warmup": 1,
        "toca_refresh": 2,
        "reg_warmup": 1,
        "reg_post": 1,
        "reg_refresh": (),
        "probe_layers": probe_layers,
    }


def _n_steps_for_mode(mode: str) -> int:
    return 4 if mode == "smoke" else QWEN_LIGHTNING8_STEPS


def _preflight_qwen_lightning(
    cfg: dict[str, Any],
    shard_id: str,
    out_dir: Path,
) -> tuple[dict[str, Any], Path | None, Path | None, dict[str, Any] | None]:
    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        qwen_lightning_lora_override=cfg.get("qwen_lightning_lora"),
        clip_override=cfg.get("clip_model"),
        magicbrush_override=cfg.get("magicbrush_dir"),
        imgedit_override=cfg.get("imgedit_dir"),
        out_override=cfg.get("results_root"),
    )
    if bool(cfg.get("skip_qwen", False)) or bool(cfg.get("skip_qwen_lightning", False)):
        return env_info, None, None, skipped_by_flag_result(shard_id, "qwen lightning skipped by flag", out_dir, env_info)
    model_path = find_qwen_model(cfg.get("qwen_model"))
    if model_path is None:
        return env_info, None, None, skipped_shard_result(shard_id, "Missing qwen model", out_dir, env_info)
    lora_path = find_qwen_lightning_lora(cfg.get("qwen_lightning_lora"), qwen_model_path=model_path, validate=True)
    if lora_path is None:
        return env_info, model_path, None, skipped_shard_result(shard_id, "Missing qwen lightning 8-step LoRA", out_dir, env_info)
    return env_info, model_path, lora_path, None


def _load_lightning8_cal(
    cfg: dict[str, Any],
    out_dir: Path,
    *,
    mode: str,
    n_layers: int,
) -> tuple[dict[str, Any], str]:
    expected_steps = _n_steps_for_mode(mode)
    search_dirs: list[Path] = [out_dir.parent.resolve()]
    if cfg.get("v2_run_dir"):
        search_dirs.append(Path(str(cfg["v2_run_dir"])).expanduser().resolve())
    if cfg.get("results_root"):
        search_dirs.append(Path(str(cfg["results_root"])).expanduser().resolve())
    for d in search_dirs:
        for cand in (d / "frozen_calibration_qwen_lightning8.json", d / "H9QL_cal" / "result.json"):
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
                    reg_sc = dict((obj.get("regione") or {}).get("safe_cfg") or {})
                    reg_sc["enable_avd"] = False
                    obj = {**obj, "regione": {**(obj.get("regione") or {}), "safe_cfg": reg_sc}}
                    return obj, str(cand)
            except Exception:
                continue

    lay = _lightning8_layout(expected_steps, n_layers=n_layers)
    cross_d = OnlineSelectorConfig(
        model="qwen",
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
        structural_guard_policy="slot_and_drop",
    )
    within_d = OnlineSelectorConfig(
        model="qwen",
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
        structural_guard_policy="slot_and_drop",
    )
    return {
        "steps": lay["steps"],
        "branches": lay["branches"],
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
                "fn_blocks": 6,
                "bn_blocks": 6,
                "max_warmup_steps": lay["db_warmup"],
                "max_continuous_cached_steps": 2,
            },
            "safe_thresh": 0.10,
            "fast_thresh": 0.18,
        },
        "toca": {
            "base": {
                "num_steps": lay["steps"],
                "num_layers": int(n_layers),
                "fresh_threshold": lay["toca_refresh"],
                "warmup_steps": min(2, max(1, lay["steps"] - 2)) if lay["steps"] <= 10 else 2,
            },
            "safe_fresh_ratio": 0.35,
            "safe_fresh_threshold": lay["toca_refresh"],
            "fast_fresh_ratio": 0.15,
            "fast_fresh_threshold": lay["toca_refresh"],
            "warmup_steps": min(2, max(1, lay["steps"] - 2)) if lay["steps"] <= 10 else 2,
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
                "enable_avd": False,
            }
        },
    }, "default_builtin_lightning8"


def _parse_cal_params(cal: dict[str, Any], n_layers: int) -> dict[str, Any]:
    n_steps = int(cal.get("steps", QWEN_LIGHTNING8_STEPS))
    lay = _lightning8_layout(n_steps, n_layers=n_layers)
    cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
    within_cfg = OnlineSelectorConfig.from_dict(cal["strong_within"])
    tc_cal = cal["teacache"]
    tc_coeffs = tuple(float(x) for x in tc_cal.get("coefficients", LINEAR_TEACACHE_COEFFS))
    tc_safe = float(tc_cal["safe_thresh"])
    tc_cons = float(tc_cal.get("conservative_thresh", max(0.03, round(tc_safe * 0.5, 4))))
    dc_b = cal["cache_dit"]["base"]
    dc_safe = DBCacheConfig(
        fn_blocks=int(dc_b["fn_blocks"]),
        bn_blocks=int(dc_b["bn_blocks"]),
        max_warmup_steps=int(dc_b["max_warmup_steps"]),
        max_continuous_cached_steps=min(2, int(dc_b["max_continuous_cached_steps"])),
        residual_diff_threshold=float(cal["cache_dit"]["safe_thresh"]),
    )
    comb_d = cal["cache_dit"].get("combined_cache_dit")
    if isinstance(comb_d, dict) and comb_d.get("residual_diff_threshold") is not None:
        cb_b = comb_d.get("base") or dc_b
        dc_combined = DBCacheConfig(
            fn_blocks=int(cb_b["fn_blocks"]),
            bn_blocks=int(cb_b["bn_blocks"]),
            max_warmup_steps=int(cb_b["max_warmup_steps"]),
            max_continuous_cached_steps=min(2, int(cb_b["max_continuous_cached_steps"])),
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
    toca_cal = cal["toca"]
    toca_b = toca_cal["base"]
    default_toca_warmup = min(2, max(1, lay["steps"] - 2)) if lay["steps"] <= 10 else 2
    raw_toca_warmup = toca_cal.get("warmup_steps")
    if raw_toca_warmup is None:
        raw_toca_warmup = toca_b.get("warmup_steps")
    toca_warmup = int(default_toca_warmup if raw_toca_warmup is None else raw_toca_warmup)
    toca_safe_ft = int(toca_cal.get("safe_fresh_threshold", toca_b.get("fresh_threshold", lay["toca_refresh"])))
    toca_safe = ToCaConfig(
        num_steps=lay["steps"],
        num_layers=int(n_layers),
        fresh_ratio=float(toca_cal["safe_fresh_ratio"]),
        fresh_threshold=toca_safe_ft,
        warmup_steps=toca_warmup,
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
        enable_avd=False,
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


def _wb_schedule(k_refs: int, lay: dict[str, Any]) -> Any:
    return build_3way_qwen_schedule(
        "Cross-SameStep-Late50",
        k_refs,
        ["cross"] * k_refs,
        start_step=lay["reuse_start_cross"],
        within_anchor_step=lay["within_anchor_step"],
        steps=lay["steps"],
        branches=lay["branches"],
    )


def _calibrate_lightning8(
    rt: PerRefQwenSCARuntime,
    cases: list[dict[str, Any]],
    *,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> dict[str, Any]:
    n_steps = _n_steps_for_mode(mode)
    branches = QWEN_LIGHTNING8_BRANCHES
    warmup_qwen_runtime(rt, cases[0], steps=n_steps, branches=branches)
    lay = _lightning8_layout(n_steps, n_layers=rt.n_layers)

    cross_samples: list[dict[str, Any]] = []
    within_samples: list[dict[str, Any]] = []
    rel_l1_traces: list[list[float]] = []

    for c_idx, c in enumerate(cases):
        eval_within = (mode == "smoke") or (c_idx % 2 == 0)
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        fe = QwenZeroDriftFrontendCache()
        nat_sched = build_qwen_schedule("Native", k_refs, steps=n_steps, branches=branches)
        _, cross_bank, cap_st = rt.generate(
            imgs,
            str(c["p1_prompt"]),
            image_hashes=hashes,
            schedule=nat_sched,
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
        with install_qwen_teacache(
            rt.model,
            rel_l1_thresh=0.0,
            coefficients=LINEAR_TEACACHE_COEFFS,
            num_steps=n_steps,
            cfg=(rt.cfg > 1.0),
        ) as tc0:
            nat_img, _, nat_st = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=nat_sched, seed=1, uninstrumented=True
            )
        assert nat_img is not None
        for tr in tc0.summary()["rel_l1_traces"].values():
            rel_l1_traces.append(tr)
        nat_tot = float(nat_st["timings"]["total_request_s"])

        probe_cfg = OnlineSelectorConfig(
            model="qwen",
            mode="cross",
            probe_step=lay["probe_step"],
            probe_layers=lay["probe_layers"],
            tau_reuse=-1.0,
            tau_fallback=-1.0,
            qwen_fallback_mode="fresh",
            reuse_start_cross=lay["reuse_start_cross"],
            within_anchor_step=lay["within_anchor_step"],
            structural_guard_policy="slot_and_drop",
        )
        obs_c = make_gpu_observer(probe_cfg, [cross_sk], k_refs, dev)
        _, _, pr_c = rt.generate(
            imgs,
            s1,
            image_hashes=hashes,
            schedule=nat_sched,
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
                frontend_cache=fe,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                seed=1,
                online_observer=obs_w,
            )
            scores_within = {int(k): float(v) for k, v in pr_w["online_decision"]["per_ref_scores"].items()}

        late25_sched = build_3way_qwen_schedule(
            "Cross-SameStep-Late25",
            k_refs,
            ["cross"] * k_refs,
            start_step=lay["late25_start"],
            within_anchor_step=lay["within_anchor_step"],
            steps=n_steps,
            branches=branches,
        )
        l25_img, _, l25_st = rt.generate(
            imgs,
            s1,
            image_hashes=hashes,
            schedule=late25_sched,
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
        if k_refs >= 3:
            best_c = (min(scores_cross, key=lambda k: scores_cross[k]),)
            if best_c not in candidate_subsets:
                candidate_subsets.append(best_c)

        for sub in candidate_subsets:
            acts_c = ["cross" if j in sub else "fresh" for j in range(k_refs)]
            sc_c = build_3way_qwen_schedule(
                f"CalCross-{sub}",
                k_refs,
                acts_c,
                start_step=lay["reuse_start_cross"],
                within_anchor_step=lay["within_anchor_step"],
                steps=n_steps,
                branches=branches,
            )
            im_c, _, st_c = rt.generate(
                imgs,
                s1,
                image_hashes=hashes,
                schedule=sc_c,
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
                acts_w = ["within" if j in sub else "fresh" for j in range(k_refs)]
                sc_w = build_3way_qwen_schedule(
                    f"CalWithin-{sub}",
                    k_refs,
                    acts_w,
                    start_step=lay["reuse_start_cross"],
                    within_anchor_step=lay["within_anchor_step"],
                    steps=n_steps,
                    branches=branches,
                )
                im_w, _, st_w = rt.generate(
                    imgs,
                    s1,
                    image_hashes=hashes,
                    schedule=sc_w,
                    supply_mode="native",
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
        model="qwen",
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
        structural_guard_policy="slot_and_drop",
    )
    base_within = OnlineSelectorConfig(
        model="qwen",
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
        structural_guard_policy="slot_and_drop",
    )
    best_cross_cfg, best_cross_cal = _select_best_selector_cfg(cross_samples, base_cross, tail_safe=True)
    best_within_cfg, best_within_cal = _select_best_selector_cfg(within_samples, base_within)

    cal_sub = cross_samples[: (2 if mode == "smoke" else 4)]

    # TeaCache (Safe / Conservative / Fast) using is_few_step=True
    tc_cands = suggest_teacache_candidates(rel_l1_traces, is_flux2=False, is_few_step=True)
    tc_cons_cands = sorted(set(tc_cands) | {0.04, 0.06, 0.08, 0.10})
    tc_evals: list[dict[str, float]] = []
    for th in tc_cons_cands:
        lps, skips, spds = [], [], []
        for smp in cal_sub:
            im_t, st_t = run_qwen_teacache(
                rt,
                images=smp["imgs"],
                image_hashes=smp["hashes"],
                prompt=smp["prompt"],
                seed=1,
                rel_l1_thresh=float(th),
                coefficients=LINEAR_TEACACHE_COEFFS,
                num_steps=n_steps,
                branches=branches,
            )
            assert im_t is not None
            qm_t = compute_image_metrics(smp["nat_img"], im_t, lpips_metric=lpips_m)
            lps.append(float(qm_t["lpips"] or 0.0))
            skips.append(float((st_t.get("teacache_stats") or {}).get("skip_rate", 0.0)))
            spds.append(float(smp["nat_tot"]) / max(1e-6, float(st_t["timings"]["total_request_s"])))
            clean_cuda(dev)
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
    tc_cons = (
        min(tc_safe_pool, key=lambda r: (r["mean_lpips"], -r["mean_e2e_speedup"]))
        if tc_safe_pool
        else min(tc_nz, key=lambda r: r["mean_lpips"])
    )
    tc_safe = max(tc_safe_pool, key=lambda r: r["mean_e2e_speedup"]) if tc_safe_pool else min(tc_nz, key=lambda r: r["mean_lpips"])
    tc_fast = max(tc_nz, key=lambda r: (r["mean_e2e_speedup"], -r["mean_lpips"]))

    # CacheDiT (fn_blocks=6, bn_blocks=6, max_warmup_steps=lay["db_warmup"], max_continuous_cached_steps=2)
    fn_b, bn_b, max_cont_b = 6, 6, 2
    fn_traces: list[list[float]] = []
    probe_dc = DBCacheConfig(
        fn_blocks=fn_b,
        bn_blocks=bn_b,
        max_warmup_steps=lay["db_warmup"],
        max_continuous_cached_steps=max_cont_b,
        residual_diff_threshold=0.0,
    )
    for smp in cal_sub:
        nat_sc = build_qwen_schedule("Native", len(smp["imgs"]), steps=n_steps, branches=branches)
        with install_qwen_cachedit(rt.model, cfg_spec=probe_dc, num_steps=n_steps, cfg=(rt.cfg > 1.0)) as dc0:
            rt.generate(
                smp["imgs"],
                smp["prompt"],
                image_hashes=smp["hashes"],
                schedule=nat_sc,
                seed=1,
                use_c1_cache=False,
                use_c2_vit_cache=False,
                uninstrumented=True,
            )
        for tr in dc0.summary()["rel_l1_traces"].values():
            fn_traces.append(tr)
        clean_cuda(dev)

    dc_cands = suggest_cachedit_candidates(fn_traces, is_flux2=False)
    dc_rows: list[dict[str, float]] = []
    for th in dc_cands:
        lps, skips, macs, spds = [], [], [], []
        dc_c = DBCacheConfig(
            fn_blocks=fn_b,
            bn_blocks=bn_b,
            max_warmup_steps=lay["db_warmup"],
            max_continuous_cached_steps=max_cont_b,
            residual_diff_threshold=float(th),
        )
        for smp in cal_sub:
            im_d, st_d = run_qwen_cachedit(
                rt,
                images=smp["imgs"],
                image_hashes=smp["hashes"],
                prompt=smp["prompt"],
                seed=1,
                cfg_spec=dc_c,
                num_steps=n_steps,
                branches=branches,
            )
            assert im_d is not None
            qm_d = compute_image_metrics(smp["nat_img"], im_d, lpips_metric=lpips_m)
            lps.append(float(qm_d["lpips"] or 0.0))
            skips.append(float((st_d.get("cachedit_stats") or {}).get("skip_rate", 0.0)))
            macs.append(float(st_d["theoretical_macs_speedup"]))
            spds.append(float(smp["nat_tot"]) / max(1e-6, float(st_d["timings"]["total_request_s"])))
            clean_cuda(dev)
        dc_rows.append(
            {
                "thresh": float(th),
                "mean_lpips": float(statistics.mean(lps)),
                "mean_skip_rate": float(statistics.mean(skips)),
                "mean_mac_speedup": float(statistics.mean(macs)),
                "mean_e2e_speedup": float(statistics.mean(spds)),
            }
        )
    dc_safe_r, dc_fast_r = _pick_safe_and_fast(dc_rows, speed_key="mean_mac_speedup", thresh_key="thresh")

    # Joint Combined-Online+CacheDiT calibration strictly on Cal12
    comb_base = {
        "fn_blocks": fn_b,
        "bn_blocks": bn_b,
        "max_warmup_steps": lay["db_warmup"],
        "max_continuous_cached_steps": max_cont_b,
    }
    comb_caps: list[dict[str, Any]] = []
    for smp in cal_sub:
        fe_c = QwenZeroDriftFrontendCache()
        nat_sc = build_qwen_schedule("Native", len(smp["imgs"]), steps=n_steps, branches=branches)
        _, b_i8, st_c = rt.generate(
            smp["imgs"],
            str(smp["p1_prompt"]),
            image_hashes=smp["hashes"],
            schedule=nat_sc,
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
                im_cb, st_cb = run_qwen_online_plus_cachedit(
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
                    num_steps=n_steps,
                    branches=branches,
                )
                assert im_cb is not None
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
    toca_warmup = min(2, max(1, n_steps - 2)) if n_steps <= 10 else 2
    toca_grid = [(2, 0.35), (4, 0.35)] if mode == "smoke" else [(2, 0.50), (2, 0.35), (3, 0.35), (4, 0.35)]
    toca_rows: list[dict[str, Any]] = []
    for ft, ratio in toca_grid:
        lps, macs, spds = [], [], []
        tc_spec = ToCaConfig(
            num_steps=n_steps,
            num_layers=rt.n_layers,
            fresh_ratio=float(ratio),
            fresh_threshold=int(ft),
            warmup_steps=int(toca_warmup),
        )
        for smp in cal_sub:
            im_tc, st_tc = run_qwen_toca(
                rt,
                images=smp["imgs"],
                image_hashes=smp["hashes"],
                prompt=smp["prompt"],
                seed=1,
                cfg_spec=tc_spec,
                num_steps=n_steps,
                branches=branches,
            )
            assert im_tc is not None
            qm_tc = compute_image_metrics(smp["nat_img"], im_tc, lpips_metric=lpips_m)
            lps.append(float(qm_tc["lpips"] or 0.0))
            macs.append(float(st_tc["theoretical_macs_speedup"]))
            spds.append(float(smp["nat_tot"]) / max(1e-6, float(st_tc["timings"]["total_request_s"])))
            clean_cuda(dev)
        toca_rows.append(
            {
                "ratio": float(ratio),
                "fresh_threshold": int(ft),
                "warmup_steps": int(toca_warmup),
                "mean_lpips": float(statistics.mean(lps)),
                "mean_mac_speedup": float(statistics.mean(macs)),
                "mean_e2e_speedup": float(statistics.mean(spds)),
            }
        )
    toca_safe_r, toca_fast_r = _pick_safe_and_fast(toca_rows, speed_key="mean_mac_speedup", thresh_key="ratio")

    # RegionE (NEVER enable 28-step AVD gamma table on 8-step Lightning!)
    reg_pths = (0.75, 0.85, 0.92) if mode != "smoke" else (0.75, 0.85)
    reg_rows: list[dict[str, Any]] = []
    for pth in reg_pths:
        rcfg = RegionEConfig(
            num_inference_steps=n_steps,
            warmup_step=lay["reg_warmup"],
            post_step=lay["reg_post"],
            refresh_steps=lay["reg_refresh"],
            partition_threshold=float(pth),
            cache_threshold=0.03,
            erosion_dilation=True,
            enable_avd=False,
        )
        lps, spds = [], []
        for smp in cal_sub:
            im_rg, st_rg = run_qwen_naive_regione(
                rt,
                images=smp["imgs"],
                image_hashes=smp["hashes"],
                prompt=smp["prompt"],
                seed=1,
                cfg_spec=rcfg,
            )
            qm_rg = compute_image_metrics(smp["nat_img"], im_rg, lpips_metric=lpips_m)
            lps.append(float(qm_rg["lpips"] or 0.0))
            spds.append(float(smp["nat_tot"]) / max(1e-6, float(st_rg["timings"]["total_request_s"])))
            clean_cuda(dev)
        reg_rows.append({"cfg": rcfg.to_dict(), "mean_lpips": float(statistics.mean(lps)), "mean_e2e_speedup": float(statistics.mean(spds))})
    reg_safe_r = min(
        [r for r in reg_rows if r["mean_lpips"] <= 0.05] or reg_rows,
        key=lambda r: (r["mean_lpips"], -r["mean_e2e_speedup"]),
    )

    return {
        "steps": n_steps,
        "branches": branches,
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
                "max_continuous_cached_steps": max_cont_b,
            },
            "safe_thresh": float(dc_safe_r["thresh"]),
            "fast_thresh": float(dc_fast_r["thresh"]),
            "candidates": dc_rows,
            "combined_cache_dit": comb_cal_obj,
        },
        "toca": {
            "base": {
                "num_steps": n_steps,
                "num_layers": rt.n_layers,
                "fresh_threshold": int(toca_safe_r["fresh_threshold"]),
                "warmup_steps": int(toca_warmup),
            },
            "safe_fresh_ratio": float(toca_safe_r["ratio"]),
            "safe_fresh_threshold": int(toca_safe_r["fresh_threshold"]),
            "fast_fresh_ratio": float(toca_fast_r["ratio"]),
            "fast_fresh_threshold": int(toca_fast_r["fresh_threshold"]),
            "warmup_steps": int(toca_warmup),
            "candidates": toca_rows,
        },
        "regione": {
            "safe_cfg": reg_safe_r["cfg"],
            "candidates": reg_rows,
        },
    }


def _eval_split_11arms(
    rt: PerRefQwenSCARuntime,
    cases: list[dict[str, Any]],
    cal: dict[str, Any],
    *,
    split_label: str,
    n_prompts: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pars = _parse_cal_params(cal, rt.n_layers)
    lay = pars["lay"]
    n_steps = lay["steps"]
    branches = lay["branches"]
    cross_cfg: OnlineSelectorConfig = pars["cross_cfg"]
    within_cfg: OnlineSelectorConfig = pars["within_cfg"]

    rows: list[dict[str, Any]] = []
    for c in cases:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        nat_sched = build_qwen_schedule("Native", k_refs, steps=n_steps, branches=branches)
        wb_sched = _wb_schedule(k_refs, lay)
        p1_pr = str(c["p1_prompt"])

        _, bank_bf, cap_bf = rt.generate(
            imgs,
            p1_pr,
            image_hashes=hashes,
            schedule=nat_sched,
            capture_cross_calls=lay["late50_calls"],
            capture_dtype="bf16",
            packed_int8=False,
            use_c1_cache=False,
            use_c2_vit_cache=False,
            seed=0,
            capture_sketch_step=lay["probe_step"],
            capture_sketch_layers=lay["probe_layers"],
        )
        fe = QwenZeroDriftFrontendCache()
        _, bank_i8, cap_i8 = rt.generate(
            imgs,
            p1_pr,
            image_hashes=hashes,
            schedule=nat_sched,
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
            r_indices: list[int | None] = [i + 1 for i in range(len(prompts))]
        else:
            pkeys = ["s1_prompt"] if n_prompts == 1 else ["s1_prompt", "s2_prompt"]
            prompts = [str(c[k]) for k in pkeys]
            eids = [f"{c['id']}_p{i + 1}" for i in range(len(prompts))]
            r_indices = [None for _ in prompts]
        seeds = [1 + i for i in range(len(prompts))]

        for eval_id, pr, ev_seed, r_num in zip(eids, prompts, seeds, r_indices):
            nat_im, _, nat_st = rt.generate(
                imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=ev_seed, uninstrumented=True
            )
            assert nat_im is not None
            nat_tot = float(nat_st["timings"]["total_request_s"])
            nat_den = float(nat_st["timings"]["denoise_s"])
            nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
            nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

            def _rec(
                arm_lbl: str,
                cand_im: Image.Image | None,
                cand_st: dict[str, Any],
                reuse_refs: list[int] | None = None,
                fb_mode: str | None = None,
            ) -> None:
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
                supply_mode="native",
                capture_sketch_step=0,
                capture_sketch_layers=within_cfg.probe_layers,
                online_observer=obs_w,
                seed=ev_seed,
            )
            dec_w = w_st.get("online_decision") or {}
            _rec(
                "Strong-Within-PerRef",
                w_im,
                w_st,
                reuse_refs=list(dec_w.get("reuse_refs", [])),
                fb_mode=str(dec_w.get("fallback_mode", "none")),
            )
            w_sk0.clear()

            wb_im, _, wb_st = rt.generate(
                imgs,
                pr,
                image_hashes=hashes,
                schedule=wb_sched,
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
                supply_mode="resident",
                cross_bank=bank_bf,
                packed_int8=False,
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

            cb_im, cb_st = run_qwen_online_plus_cachedit(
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
                num_steps=n_steps,
                branches=branches,
            )
            _rec("Combined-Online+CacheDiT", cb_im, cb_st)

            _rec(
                "TeaCache-Safe",
                *run_qwen_teacache(
                    rt,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=pr,
                    seed=ev_seed,
                    rel_l1_thresh=pars["tc_safe"],
                    coefficients=pars["tc_coeffs"],
                    num_steps=n_steps,
                    branches=branches,
                ),
                reuse_refs=[],
                fb_mode="none",
            )
            _rec(
                "TeaCache-Conservative",
                *run_qwen_teacache(
                    rt,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=pr,
                    seed=ev_seed,
                    rel_l1_thresh=pars["tc_cons"],
                    coefficients=pars["tc_coeffs"],
                    num_steps=n_steps,
                    branches=branches,
                ),
                reuse_refs=[],
                fb_mode="none",
            )
            _rec(
                "CacheDiT-Safe",
                *run_qwen_cachedit(
                    rt,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=pr,
                    seed=ev_seed,
                    cfg_spec=pars["dc_safe"],
                    num_steps=n_steps,
                    branches=branches,
                ),
                reuse_refs=[],
                fb_mode="none",
            )
            _rec(
                "ToCa-Safe",
                *run_qwen_toca(
                    rt,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=pr,
                    seed=ev_seed,
                    cfg_spec=pars["toca_safe"],
                    num_steps=n_steps,
                    branches=branches,
                ),
                reuse_refs=[],
                fb_mode="none",
            )
            _rec(
                "RegionE-Safe",
                *run_qwen_naive_regione(
                    rt,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=pr,
                    seed=ev_seed,
                    cfg_spec=pars["reg_safe"],
                ),
                reuse_refs=[],
                fb_mode="none",
            )
            clean_cuda(dev)

        bank_bf.clear()
        sk_bf.clear()
        bank_i8.clear()
        sk_i8.clear()
        clean_cuda(dev)

    return rows, aggregate_dense_eval_rows(rows, model_label=MODEL_LABEL, split_label=split_label)


def _eval_r5_sessions_lightning8(
    rt: PerRefQwenSCARuntime,
    cases: list[dict[str, Any]],
    cal: dict[str, Any],
    *,
    n_rounds: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    pars = _parse_cal_params(cal, rt.n_layers)
    lay = pars["lay"]
    n_steps = lay["steps"]
    branches = lay["branches"]
    cross_cfg: OnlineSelectorConfig = pars["cross_cfg"]
    within_cfg: OnlineSelectorConfig = pars["within_cfg"]

    rows: list[dict[str, Any]] = []
    for c in cases:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        prompts = synthesize_r5_prompts(c)[:n_rounds]
        nat_sched = build_qwen_schedule("Native", k_refs, steps=n_steps, branches=branches)
        wb_sched = _wb_schedule(k_refs, lay)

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

        _, bank_bf, st_bf = rt.generate(
            imgs,
            prompts[0],
            image_hashes=hashes,
            schedule=nat_sched,
            capture_cross_calls=lay["late50_calls"],
            capture_dtype="bf16",
            packed_int8=False,
            use_c1_cache=False,
            use_c2_vit_cache=False,
            seed=0,
            capture_sketch_step=lay["probe_step"],
            capture_sketch_layers=lay["probe_layers"],
        )
        fe = QwenZeroDriftFrontendCache()
        _, bank_i8, st_i8 = rt.generate(
            imgs,
            prompts[0],
            image_hashes=hashes,
            schedule=nat_sched,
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
        r0_bf_t = float(st_bf["timings"]["total_request_s"])
        r0_i8_t = float(st_i8["timings"]["total_request_s"])
        cum_nat = float(sum(nat_times))

        for arm in EVAL_ARMS_11:
            if arm == "Native":
                rows.append(
                    _build_r5_row(
                        model=MODEL_LABEL,
                        case_id=c["id"],
                        k_refs=k_refs,
                        n_rounds=n_rounds,
                        arm=arm,
                        cum_nat=cum_nat,
                        arm_times=nat_times,
                        nat_times=nat_times,
                        psnrs=[999.0] * n_rounds,
                        mses=[0.0] * n_rounds,
                        exacts=[True] * n_rounds,
                        lps=[0.0] * n_rounds,
                        dcts=[0.0] * n_rounds,
                        dcis=[0.0] * n_rounds,
                        mac_spds=[1.0] * n_rounds,
                        fb_cnt=0,
                        eval_rounds=n_rounds,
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
                    im_r, _, st_r = rt.generate(
                        imgs,
                        pr,
                        image_hashes=hashes,
                        schedule=nat_sched,
                        supply_mode="native",
                        capture_sketch_step=0,
                        capture_sketch_layers=within_cfg.probe_layers,
                        use_c1_cache=False,
                        use_c2_vit_cache=False,
                        online_observer=make_gpu_observer(within_cfg, [w_sk0], k_refs, dev),
                        seed=r_i,
                    )
                    w_sk0.clear()
                elif arm == "Cross-WholeBundle":
                    im_r, _, st_r = rt.generate(
                        imgs,
                        pr,
                        image_hashes=hashes,
                        schedule=wb_sched,
                        supply_mode="resident",
                        cross_bank=bank_bf,
                        packed_int8=False,
                        use_c1_cache=False,
                        use_c2_vit_cache=False,
                        seed=r_i,
                    )
                elif arm == "Online-PerRef-AlgoOnly":
                    im_r, _, st_r = rt.generate(
                        imgs,
                        pr,
                        image_hashes=hashes,
                        schedule=nat_sched,
                        supply_mode="resident",
                        cross_bank=bank_bf,
                        packed_int8=False,
                        use_c1_cache=False,
                        use_c2_vit_cache=False,
                        online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev),
                        seed=r_i,
                    )
                elif arm == "Online-PerRef-FullSystem":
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
                        online_observer=make_gpu_observer(cross_cfg, [sk_i8], k_refs, dev),
                        seed=r_i,
                    )
                elif arm == "Combined-Online+CacheDiT":
                    im_r, st_r = run_qwen_online_plus_cachedit(
                        rt,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=pr,
                        seed=r_i,
                        cross_bank=bank_i8,
                        sketch_banks=[sk_i8],
                        cross_cfg=cross_cfg,
                        dbcache_cfg=pars["dc_combined"],
                        frontend_cache=fe,
                        use_c1_cache=True,
                        use_c2_vit_cache=True,
                        packed_int8=True,
                        num_steps=n_steps,
                        branches=branches,
                    )
                elif arm == "TeaCache-Safe":
                    im_r, st_r = run_qwen_teacache(
                        rt,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=pr,
                        seed=r_i,
                        rel_l1_thresh=pars["tc_safe"],
                        coefficients=pars["tc_coeffs"],
                        num_steps=n_steps,
                        branches=branches,
                    )
                elif arm == "TeaCache-Conservative":
                    im_r, st_r = run_qwen_teacache(
                        rt,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=pr,
                        seed=r_i,
                        rel_l1_thresh=pars["tc_cons"],
                        coefficients=pars["tc_coeffs"],
                        num_steps=n_steps,
                        branches=branches,
                    )
                elif arm == "CacheDiT-Safe":
                    im_r, st_r = run_qwen_cachedit(
                        rt,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=pr,
                        seed=r_i,
                        cfg_spec=pars["dc_safe"],
                        num_steps=n_steps,
                        branches=branches,
                    )
                elif arm == "ToCa-Safe":
                    im_r, st_r = run_qwen_toca(
                        rt,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=pr,
                        seed=r_i,
                        cfg_spec=pars["toca_safe"],
                        num_steps=n_steps,
                        branches=branches,
                    )
                else:
                    im_r, st_r = run_qwen_naive_regione(
                        rt,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=pr,
                        seed=r_i,
                        cfg_spec=pars["reg_safe"],
                    )

                assert im_r is not None
                arm_times.append(float(st_r["timings"]["total_request_s"]))
                mac_spds.append(float(st_r.get("theoretical_macs_speedup", 1.0)))
                dec = st_r.get("online_decision") or {}
                if dec.get("fallback_mode") in ("late25", "full_fresh"):
                    fb_cnt += 1
                qm = compute_full_quality_metrics(
                    nat_imgs[r_i],
                    im_r,
                    prompt=pr,
                    ref_images=imgs,
                    lpips_metric=lpips_m,
                    clip_metric=clip_m,
                    cached_native_clip_t=nat_ct[r_i],
                    cached_native_ref_sims=nat_ci[r_i],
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
                    model=MODEL_LABEL,
                    case_id=c["id"],
                    k_refs=k_refs,
                    n_rounds=n_rounds,
                    arm=arm,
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
                    eval_rounds=(n_rounds - start_r),
                )
            )
        bank_bf.clear()
        sk_bf.clear()
        bank_i8.clear()
        sk_i8.clear()
        clean_cuda(dev)
    return rows


def _eval_lifecycle_guard_lightning8(
    rt: PerRefQwenSCARuntime,
    cal: dict[str, Any],
    *,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> dict[str, Any]:
    pars = _parse_cal_params(cal, rt.n_layers)
    lay = pars["lay"]
    n_steps = lay["steps"]
    branches = lay["branches"]
    cross_cfg: OnlineSelectorConfig = pars["cross_cfg"]

    wf = load_waterfall_bundle()
    guard_rows: list[dict[str, Any]] = []
    guard_cfgs = [
        ("slot_and_drop", OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "structural_guard_policy": "slot_and_drop"})),
        ("strict_set", OnlineSelectorConfig.from_dict({**cross_cfg.to_dict(), "structural_guard_policy": "strict_set"})),
    ]

    # S3 Swap
    swap_targets = wf["swap_pairs"][:1] if mode == "smoke" else wf["swap_pairs"][:2]
    for sp in swap_targets:
        k_refs = int(sp["k"])
        keys_base = ("A", "B") if k_refs == 2 else ("A", "B", "C")
        base_nodes = [sp[k] for k in keys_base]
        base_imgs = [n["variants"]["512"]["image"] for n in base_nodes]
        base_hashes = [n["variants"]["512"]["rgb_sha"] for n in base_nodes]
        fe_s = QwenZeroDriftFrontendCache()
        nat_sched = build_qwen_schedule("Native", k_refs, steps=n_steps, branches=branches)
        _, bank0, st0 = rt.generate(
            base_imgs,
            str(sp["prompt_round1"]),
            image_hashes=base_hashes,
            schedule=nat_sched,
            capture_cross_calls=lay["late50_calls"],
            capture_dtype="int8",
            packed_int8=True,
            frontend_cache=fe_s,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            populate_frontend_cache=True,
            seed=0,
            capture_sketch_step=lay["probe_step"],
            capture_sketch_layers=lay["probe_layers"],
        )
        sk0 = st0["sketch_bank"]
        assert bank0 is not None and sk0 is not None

        sw_idx, sw_key, sw_slot_lbl = _tail_swap_spec(sp)
        sw_nodes = list(base_nodes)
        sw_nodes[sw_idx] = sp[sw_key]
        sw_imgs = [n["variants"]["512"]["image"] for n in sw_nodes]
        sw_hashes = [n["variants"]["512"]["rgb_sha"] for n in sw_nodes]
        pr_sw = str(sp["prompt_round2"])
        nat_im, _, nat_st = rt.generate(sw_imgs, pr_sw, image_hashes=sw_hashes, schedule=nat_sched, seed=1, uninstrumented=True)
        assert nat_im is not None
        nat_tot = float(nat_st["timings"]["total_request_s"])

        unchanged = [k for k in range(k_refs) if k != sw_idx]
        bank_remap = remap_kv_bank_refs(bank0, {k: k for k in unchanged})
        wb_swap_sched = build_3way_qwen_schedule(
            "Swap-WB",
            k_refs,
            ["cross" if k in unchanged else "fresh" for k in range(k_refs)],
            start_step=lay["reuse_start_cross"],
            within_anchor_step=lay["within_anchor_step"],
            steps=n_steps,
            branches=branches,
        )
        wb_im, _, wb_st = rt.generate(
            sw_imgs,
            pr_sw,
            image_hashes=sw_hashes,
            schedule=wb_swap_sched,
            supply_mode="async_h2d_int8",
            cross_bank=bank_remap,
            packed_int8=True,
            frontend_cache=fe_s,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            seed=1,
        )
        bank_remap.clear()
        qm_wb = compute_image_metrics(nat_im, wb_im, lpips_metric=lpips_m)
        guard_rows.append(
            {
                "op": f"S3_swap_{sp['swap_id']}_{sw_slot_lbl}",
                "arm": "Cross-WholeBundle-Unprotected",
                "policy": "off",
                "lifecycle_event": "swap_ref",
                "blocked_slots": [],
                "reuse_refs": unchanged,
                "fallback_mode": "none",
                "force_full_fresh": False,
                "stale_ref_reads": 0,
                "psnr": round(float(qm_wb["psnr"]), 3),
                "lpips": None if qm_wb["lpips"] is None else round(float(qm_wb["lpips"]), 4),
                "e2e_speedup": round(nat_tot / max(1e-6, float(wb_st["timings"]["total_request_s"])), 3),
            }
        )
        for pol_name, gcfg in guard_cfgs:
            g_im, _, g_st = rt.generate(
                sw_imgs,
                pr_sw,
                image_hashes=sw_hashes,
                schedule=nat_sched,
                supply_mode="async_h2d_int8",
                cross_bank=bank0,
                packed_int8=True,
                frontend_cache=fe_s,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                online_observer=make_gpu_observer(gcfg, [sk0], k_refs, dev),
                seed=1,
            )
            assert g_im is not None
            qm_g = compute_image_metrics(nat_im, g_im, lpips_metric=lpips_m)
            dec_g = g_st.get("online_decision") or {}
            sg_g = g_st.get("structural_guard") or {}
            assert int(sg_g.get("stale_ref_reads", 0)) == 0
            guard_rows.append(
                {
                    "op": f"S3_swap_{sp['swap_id']}_{sw_slot_lbl}",
                    "arm": f"Online-PerRef-Guard-{pol_name}",
                    "policy": pol_name,
                    "lifecycle_event": sg_g.get("lifecycle_event", "unknown"),
                    "blocked_slots": sg_g.get("blocked_slots", []),
                    "reuse_refs": list(dec_g.get("reuse_refs", [])),
                    "fallback_mode": dec_g.get("fallback_mode", "full_fresh"),
                    "force_full_fresh": bool(sg_g.get("force_full_fresh", False)),
                    "stale_ref_reads": int(sg_g.get("stale_ref_reads", 0)),
                    "psnr": round(float(qm_g["psnr"]), 3),
                    "lpips": None if qm_g["lpips"] is None else round(float(qm_g["lpips"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, float(g_st["timings"]["total_request_s"])), 3),
                }
            )
        bank0.clear()
        sk0.clear()
        clean_cuda(dev)

    # S4 Add & Drop
    swap3 = next(sp for sp in wf["swap_pairs"] if int(sp["k"]) == 3)
    imgs_abc = [swap3[k]["variants"]["512"]["image"] for k in ("A", "B", "C")]
    shas_abc = [swap3[k]["variants"]["512"]["rgb_sha"] for k in ("A", "B", "C")]
    imgs_ab, shas_ab = imgs_abc[:2], shas_abc[:2]
    imgs_ac, shas_ac = [imgs_abc[0], imgs_abc[2]], [shas_abc[0], shas_abc[2]]

    fe_d = QwenZeroDriftFrontendCache()
    nat2_sched = build_qwen_schedule("Native", 2, steps=n_steps, branches=branches)
    nat3_sched = build_qwen_schedule("Native", 3, steps=n_steps, branches=branches)
    _, bank_ab, st_ab = rt.generate(
        imgs_ab,
        str(swap3["prompt_round1"]),
        image_hashes=shas_ab,
        schedule=nat2_sched,
        capture_cross_calls=lay["late50_calls"],
        capture_dtype="int8",
        packed_int8=True,
        frontend_cache=fe_d,
        use_c1_cache=True,
        use_c2_vit_cache=True,
        populate_frontend_cache=True,
        seed=0,
        capture_sketch_step=lay["probe_step"],
        capture_sketch_layers=lay["probe_layers"],
    )
    sk_ab = st_ab["sketch_bank"]
    assert bank_ab is not None and sk_ab is not None
    nat_abc, _, nat_abc_st = rt.generate(
        imgs_abc, str(swap3["prompt_round2"]), image_hashes=shas_abc, schedule=nat3_sched, seed=1, uninstrumented=True
    )
    assert nat_abc is not None
    wb_add_sched = build_3way_qwen_schedule(
        "S4-Add",
        3,
        ("cross", "cross", "fresh"),
        start_step=lay["reuse_start_cross"],
        within_anchor_step=lay["within_anchor_step"],
        steps=n_steps,
        branches=branches,
    )
    wb_add, _, wb_add_st = rt.generate(
        imgs_abc,
        str(swap3["prompt_round2"]),
        image_hashes=shas_abc,
        schedule=wb_add_sched,
        supply_mode="async_h2d_int8",
        cross_bank=bank_ab,
        packed_int8=True,
        frontend_cache=fe_d,
        use_c1_cache=True,
        use_c2_vit_cache=True,
        seed=1,
    )
    nat_abc_t = float(nat_abc_st["timings"]["total_request_s"])
    qm_wa = compute_image_metrics(nat_abc, wb_add, lpips_metric=lpips_m)
    guard_rows.append(
        {
            "op": "S4_add_ref_AB_to_ABC",
            "arm": "Cross-WholeBundle-Unprotected",
            "policy": "off",
            "lifecycle_event": "add_ref",
            "blocked_slots": [],
            "reuse_refs": [0, 1],
            "fallback_mode": "none",
            "force_full_fresh": False,
            "stale_ref_reads": 0,
            "psnr": round(float(qm_wa["psnr"]), 3),
            "lpips": None if qm_wa["lpips"] is None else round(float(qm_wa["lpips"]), 4),
            "e2e_speedup": round(nat_abc_t / max(1e-6, float(wb_add_st["timings"]["total_request_s"])), 3),
        }
    )
    for pol_name, gcfg in guard_cfgs:
        g_im, _, g_st = rt.generate(
            imgs_abc,
            str(swap3["prompt_round2"]),
            image_hashes=shas_abc,
            schedule=nat3_sched,
            supply_mode="async_h2d_int8",
            cross_bank=bank_ab,
            packed_int8=True,
            frontend_cache=fe_d,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            online_observer=make_gpu_observer(gcfg, [sk_ab], 3, dev),
            seed=1,
        )
        assert g_im is not None
        qm_g = compute_image_metrics(nat_abc, g_im, lpips_metric=lpips_m)
        dec_g = g_st.get("online_decision") or {}
        sg_g = g_st.get("structural_guard") or {}
        assert int(sg_g.get("stale_ref_reads", 0)) == 0
        guard_rows.append(
            {
                "op": "S4_add_ref_AB_to_ABC",
                "arm": f"Online-PerRef-Guard-{pol_name}",
                "policy": pol_name,
                "lifecycle_event": sg_g.get("lifecycle_event", "unknown"),
                "blocked_slots": sg_g.get("blocked_slots", []),
                "reuse_refs": list(dec_g.get("reuse_refs", [])),
                "fallback_mode": dec_g.get("fallback_mode", "full_fresh"),
                "force_full_fresh": bool(sg_g.get("force_full_fresh", False)),
                "stale_ref_reads": int(sg_g.get("stale_ref_reads", 0)),
                "psnr": round(float(qm_g["psnr"]), 3),
                "lpips": None if qm_g["lpips"] is None else round(float(qm_g["lpips"]), 4),
                "e2e_speedup": round(nat_abc_t / max(1e-6, float(g_st["timings"]["total_request_s"])), 3),
            }
        )
    bank_ab.clear()
    sk_ab.clear()
    clean_cuda(dev)

    _, bank_abc, st_abc = rt.generate(
        imgs_abc,
        str(swap3["prompt_round1"]),
        image_hashes=shas_abc,
        schedule=nat3_sched,
        capture_cross_calls=lay["late50_calls"],
        capture_dtype="int8",
        packed_int8=True,
        frontend_cache=fe_d,
        use_c1_cache=True,
        use_c2_vit_cache=True,
        populate_frontend_cache=True,
        seed=0,
        capture_sketch_step=lay["probe_step"],
        capture_sketch_layers=lay["probe_layers"],
    )
    sk_abc = st_abc["sketch_bank"]
    assert bank_abc is not None and sk_abc is not None
    remap_ac = remap_kv_bank_refs(bank_abc, {0: 0, 2: 1})
    remap_sk = remap_sketch_bank_refs(sk_abc, {0: 0, 2: 1})
    nat_ac, _, nat_ac_st = rt.generate(
        imgs_ac, str(swap3["prompt_round2"]), image_hashes=shas_ac, schedule=nat2_sched, seed=1, uninstrumented=True
    )
    assert nat_ac is not None
    wb_dr, _, wb_dr_st = rt.generate(
        imgs_ac,
        str(swap3["prompt_round2"]),
        image_hashes=shas_ac,
        schedule=_wb_schedule(2, lay),
        supply_mode="async_h2d_int8",
        cross_bank=remap_ac,
        packed_int8=True,
        frontend_cache=fe_d,
        use_c1_cache=True,
        use_c2_vit_cache=True,
        seed=1,
    )
    nat_ac_t = float(nat_ac_st["timings"]["total_request_s"])
    qm_wd = compute_image_metrics(nat_ac, wb_dr, lpips_metric=lpips_m)
    guard_rows.append(
        {
            "op": "S4_drop_ref_ABC_to_AC_remapped",
            "arm": "Cross-WholeBundle-Unprotected",
            "policy": "off",
            "lifecycle_event": "drop_ref",
            "blocked_slots": [],
            "reuse_refs": [0, 1],
            "fallback_mode": "none",
            "force_full_fresh": False,
            "stale_ref_reads": 0,
            "psnr": round(float(qm_wd["psnr"]), 3),
            "lpips": None if qm_wd["lpips"] is None else round(float(qm_wd["lpips"]), 4),
            "e2e_speedup": round(nat_ac_t / max(1e-6, float(wb_dr_st["timings"]["total_request_s"])), 3),
        }
    )
    for pol_name, gcfg in guard_cfgs:
        g_im, _, g_st = rt.generate(
            imgs_ac,
            str(swap3["prompt_round2"]),
            image_hashes=shas_ac,
            schedule=nat2_sched,
            supply_mode="async_h2d_int8",
            cross_bank=remap_ac,
            packed_int8=True,
            frontend_cache=fe_d,
            use_c1_cache=True,
            use_c2_vit_cache=True,
            online_observer=make_gpu_observer(gcfg, [remap_sk], 2, dev),
            seed=1,
        )
        assert g_im is not None
        qm_g = compute_image_metrics(nat_ac, g_im, lpips_metric=lpips_m)
        dec_g = g_st.get("online_decision") or {}
        sg_g = g_st.get("structural_guard") or {}
        assert int(sg_g.get("stale_ref_reads", 0)) == 0
        guard_rows.append(
            {
                "op": "S4_drop_ref_ABC_to_AC_remapped",
                "arm": f"Online-PerRef-Guard-{pol_name}",
                "policy": pol_name,
                "lifecycle_event": sg_g.get("lifecycle_event", "unknown"),
                "blocked_slots": sg_g.get("blocked_slots", []),
                "reuse_refs": list(dec_g.get("reuse_refs", [])),
                "fallback_mode": dec_g.get("fallback_mode", "full_fresh"),
                "force_full_fresh": bool(sg_g.get("force_full_fresh", False)),
                "stale_ref_reads": int(sg_g.get("stale_ref_reads", 0)),
                "psnr": round(float(qm_g["psnr"]), 3),
                "lpips": None if qm_g["lpips"] is None else round(float(qm_g["lpips"]), 4),
                "e2e_speedup": round(nat_ac_t / max(1e-6, float(g_st["timings"]["total_request_s"])), 3),
            }
        )
    bank_abc.clear()
    sk_abc.clear()
    remap_ac.clear()
    remap_sk.clear()
    clean_cuda(dev)

    guard_total_stale = sum(int(r.get("stale_ref_reads", 0)) for r in guard_rows if r["policy"] != "off")
    return {"rows": guard_rows, "guarded_stale_ref_reads": guard_total_stale}


def _eval_sessions_lightning8(
    rt: PerRefQwenSCARuntime,
    sessions: list[PublicMultiTurnCase],
    cal: dict[str, Any],
    *,
    max_turns: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    pars = _parse_cal_params(cal, rt.n_layers)
    lay = pars["lay"]
    n_steps = lay["steps"]
    branches = lay["branches"]
    cross_cfg: OnlineSelectorConfig = pars["cross_cfg"]

    rows: list[dict[str, Any]] = []
    for sess in sessions:
        src_img, _, _ = _resize_to_512_multiple32(sess.source_image)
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
                    cur_imgs,
                    pr,
                    image_hashes=cur_hashes,
                    schedule=build_qwen_schedule("Native", len(cur_imgs), steps=n_steps, branches=branches),
                    seed=t_i,
                    uninstrumented=True,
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
                    "model": MODEL_LABEL,
                    "dataset": sess.dataset,
                    "case_id": sess.case_id,
                    "session_type": sess.session_type,
                    "protocol": proto,
                    "turns": len(turns),
                    "arm": "Native",
                    "cum_total_s": round(cum_nat, 3),
                    "amortized_speedup": 1.0,
                    "break_even_round": None,
                    "mse_psnr": None,
                    "finite_psnr": None,
                    "mean_psnr": None,
                    "exact_match_rate": 1.0,
                    "fallback_rate": 0.0,
                    "c1_hit_rate": 0.0,
                    "mac_speedup": 1.0,
                    "psnrs": [999.0] * len(turns),
                    "mses": [0.0] * len(turns),
                    "exact_flags": [True] * len(turns),
                    "mean_lpips": 0.0,
                    "worst_lpips": 0.0,
                    "mean_delta_clip_t": 0.0,
                    "mean_delta_clip_i": 0.0,
                }
            )

            for arm in APPLICABLE_ARMS_8[1:]:
                arm_times, mac_spds, turn_weights = [], [], []
                lps, psnrs, mses, exacts, dcts, dcis = [], [], [], [], [], []
                fb_cnt = 0
                fe = QwenZeroDriftFrontendCache()
                bank0 = None
                sk0 = None
                prev_arm = src_img

                for t_i, t_rec in enumerate(turns):
                    pr = str(t_rec["instruction"])
                    if proto == "FixedOrig-MultiRound" or t_i == 0:
                        cur_imgs, cur_hashes = [src_img], [src_hash]
                    else:
                        cur_imgs, cur_hashes = [src_img, prev_arm], [src_hash, rgb_sha256(prev_arm)]
                    sched = build_qwen_schedule("Native", len(cur_imgs), steps=n_steps, branches=branches)

                    if arm == "Online-PerRef-AlgoOnly":
                        if t_i == 0:
                            im_r, bank0, st_r = rt.generate(
                                cur_imgs,
                                pr,
                                image_hashes=cur_hashes,
                                schedule=sched,
                                capture_cross_calls=lay["late50_calls"],
                                capture_dtype="bf16",
                                packed_int8=False,
                                use_c1_cache=False,
                                use_c2_vit_cache=False,
                                seed=0,
                                capture_sketch_step=lay["probe_step"],
                                capture_sketch_layers=lay["probe_layers"],
                            )
                            sk0 = st_r["sketch_bank"]
                        else:
                            assert bank0 is not None and sk0 is not None
                            im_r, _, st_r = rt.generate(
                                cur_imgs,
                                pr,
                                image_hashes=cur_hashes,
                                schedule=sched,
                                supply_mode="resident",
                                cross_bank=bank0,
                                packed_int8=False,
                                use_c1_cache=False,
                                use_c2_vit_cache=False,
                                online_observer=make_gpu_observer(cross_cfg, [sk0], len(cur_imgs), dev),
                                seed=t_i,
                            )
                            if (st_r.get("online_decision") or {}).get("fallback_mode") in ("late25", "full_fresh"):
                                fb_cnt += 1
                    elif arm in ("Online-PerRef-FullSystem", "Combined-Online+CacheDiT"):
                        if t_i == 0:
                            im_r, bank0, st_r = rt.generate(
                                cur_imgs,
                                pr,
                                image_hashes=cur_hashes,
                                schedule=sched,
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
                            sk0 = st_r["sketch_bank"]
                        elif arm == "Combined-Online+CacheDiT":
                            assert bank0 is not None and sk0 is not None
                            im_r, st_r = run_qwen_online_plus_cachedit(
                                rt,
                                images=cur_imgs,
                                image_hashes=cur_hashes,
                                prompt=pr,
                                seed=t_i,
                                cross_bank=bank0,
                                sketch_banks=[sk0],
                                cross_cfg=cross_cfg,
                                dbcache_cfg=pars["dc_combined"],
                                frontend_cache=fe,
                                use_c1_cache=True,
                                use_c2_vit_cache=True,
                                packed_int8=True,
                                num_steps=n_steps,
                                branches=branches,
                            )
                            if (st_r.get("online_decision") or {}).get("fallback_mode") in ("late25", "full_fresh"):
                                fb_cnt += 1
                        else:
                            assert bank0 is not None and sk0 is not None
                            im_r, _, st_r = rt.generate(
                                cur_imgs,
                                pr,
                                image_hashes=cur_hashes,
                                schedule=sched,
                                supply_mode="async_h2d_int8",
                                cross_bank=bank0,
                                packed_int8=True,
                                frontend_cache=fe,
                                use_c1_cache=True,
                                use_c2_vit_cache=True,
                                online_observer=make_gpu_observer(cross_cfg, [sk0], len(cur_imgs), dev),
                                seed=t_i,
                            )
                            if (st_r.get("online_decision") or {}).get("fallback_mode") in ("late25", "full_fresh"):
                                fb_cnt += 1
                    elif arm == "TeaCache-Safe":
                        im_r, st_r = run_qwen_teacache(
                            rt,
                            images=cur_imgs,
                            image_hashes=cur_hashes,
                            prompt=pr,
                            seed=t_i,
                            rel_l1_thresh=pars["tc_safe"],
                            coefficients=pars["tc_coeffs"],
                            num_steps=n_steps,
                            branches=branches,
                        )
                    elif arm == "CacheDiT-Safe":
                        im_r, st_r = run_qwen_cachedit(
                            rt,
                            images=cur_imgs,
                            image_hashes=cur_hashes,
                            prompt=pr,
                            seed=t_i,
                            cfg_spec=pars["dc_safe"],
                            num_steps=n_steps,
                            branches=branches,
                        )
                    elif arm == "ToCa-Safe":
                        im_r, st_r = run_qwen_toca(
                            rt,
                            images=cur_imgs,
                            image_hashes=cur_hashes,
                            prompt=pr,
                            seed=t_i,
                            cfg_spec=pars["toca_safe"],
                            num_steps=n_steps,
                            branches=branches,
                        )
                    else:
                        im_r, st_r = run_qwen_naive_regione(
                            rt,
                            images=cur_imgs,
                            image_hashes=cur_hashes,
                            prompt=pr,
                            seed=t_i,
                            cfg_spec=pars["reg_safe"],
                        )

                    assert im_r is not None
                    arm_times.append(float(st_r["timings"]["total_request_s"]))
                    mac_spds.append(
                        1.0
                        if (arm in ("Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem", "Combined-Online+CacheDiT") and t_i == 0)
                        else float(st_r.get("theoretical_macs_speedup", 1.0))
                    )
                    turn_weights.append(float(1 + len(cur_imgs)))
                    prev_arm = im_r
                    qm = compute_full_quality_metrics(
                        nat_outs[t_i],
                        im_r,
                        prompt=pr,
                        ref_images=cur_imgs,
                        lpips_metric=lpips_m,
                        clip_metric=clip_m,
                        cached_native_clip_t=nat_ct[t_i],
                        cached_native_ref_sims=nat_ci[t_i],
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
                mac_spd = (
                    round(sum(turn_weights) / max(1e-6, sum(wt / max(1e-6, sp) for wt, sp in zip(turn_weights, mac_spds))), 4)
                    if mac_spds
                    else 1.0
                )
                rows.append(
                    {
                        "model": MODEL_LABEL,
                        "dataset": sess.dataset,
                        "case_id": sess.case_id,
                        "session_type": sess.session_type,
                        "protocol": proto,
                        "turns": len(turns),
                        "arm": arm,
                        "cum_total_s": round(cum_a, 3),
                        "amortized_speedup": round(cum_nat / max(1e-6, cum_a), 4),
                        "mac_speedup": mac_spd,
                        "break_even_round": _compute_break_even(arm_times, nat_times),
                        "mse_psnr": p_info["mse_psnr"],
                        "finite_psnr": p_info["finite_psnr"],
                        "mean_psnr": p_info["mse_psnr"],
                        "exact_match_rate": p_info["exact_match_rate"],
                        "fallback_rate": (
                            round(fb_cnt / max(1, len(turns) - 1), 3)
                            if arm in ("Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem", "Combined-Online+CacheDiT")
                            else 0.0
                        ),
                        "c1_hit_rate": (
                            round(float(fe.stats()["c1_hit_rate"]), 4)
                            if arm in ("Online-PerRef-FullSystem", "Combined-Online+CacheDiT")
                            else 0.0
                        ),
                        "psnrs": psnrs,
                        "mses": mses,
                        "exact_flags": exacts,
                        "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
                        "worst_lpips": round(float(max(lps)), 4) if lps else None,
                        "mean_delta_clip_t": round(float(statistics.mean(dcts)), 4) if dcts else None,
                        "mean_delta_clip_i": round(float(statistics.mean(dcis)), 4) if dcis else None,
                    }
                )
    return rows


def _run_scale(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H9QL_scale"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info, model_path, lora_path, skip_res = _preflight_qwen_lightning(cfg, shard_id, out_dir)
    if skip_res is not None:
        return skip_res
    assert model_path is not None and lora_path is not None

    wf = load_waterfall_bundle()
    target_cases = [c for c in wf["cases"] if c["id"] in ("dev_k2", "dev_k4")] if mode == "smoke" else list(wf["cases"])
    resolutions = (512,) if mode == "smoke" else (512, 1024)
    n_repeats = 1 if mode == "smoke" else 3
    n_steps = _n_steps_for_mode(mode)
    branches = QWEN_LIGHTNING8_BRANCHES
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    rows: list[dict[str, Any]] = []
    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        pipe_q, load_info = load_qwen_lightning8_pipeline(str(model_path), str(lora_path), device=lease.torch_device)
        n_layers = len(pipe_q.transformer.transformer_blocks)
        cal, cal_src = _load_lightning8_cal(cfg, out_dir, mode=mode, n_layers=n_layers)
        pars = _parse_cal_params(cal, n_layers)
        lay = pars["lay"]
        cross_cfg: OnlineSelectorConfig = pars["cross_cfg"]

        w_c = wf["cases"][0]
        rt_w = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=1.0)
        warmup_qwen_runtime(
            rt_w,
            {
                "images": [
                    {"image": r["variants"]["512"]["image"], "rgb_sha": r["variants"]["512"]["rgb_sha"]}
                    for r in w_c["images"]
                ],
                "p1_prompt": w_c["prompts"]["P1"],
            },
            steps=n_steps,
            branches=branches,
        )
        del rt_w

        for res in resolutions:
            rt = PerRefQwenSCARuntime(pipe_q, height=res, width=res, cfg=1.0)
            if res != 512:
                w0 = target_cases[0]
                w_imgs = [r["variants"][str(res)]["image"] for r in w0["images"]]
                w_hashes = [r["variants"][str(res)]["rgb_sha"] for r in w0["images"]]
                rt.generate(
                    w_imgs,
                    str(w0["prompts"]["P1"]),
                    image_hashes=w_hashes,
                    schedule=build_qwen_schedule("Native", len(w_imgs), steps=n_steps, branches=branches),
                    seed=0,
                    uninstrumented=True,
                )
                clean_cuda(dev)

            for c in target_cases:
                imgs = [r["variants"][str(res)]["image"] for r in c["images"]]
                hashes = [r["variants"][str(res)]["rgb_sha"] for r in c["images"]]
                k_refs = len(imgs)
                p_r0 = str(c["prompts"]["P1"]).strip()
                p_r1 = f"{p_r0} {str(c['prompts']['P2_local']).strip()}"
                nat_sched = build_qwen_schedule("Native", k_refs, steps=n_steps, branches=branches)

                _, bank_bf, st_bf = rt.generate(
                    imgs,
                    p_r0,
                    image_hashes=hashes,
                    schedule=nat_sched,
                    capture_cross_calls=lay["late50_calls"],
                    capture_dtype="bf16",
                    packed_int8=False,
                    use_c1_cache=False,
                    use_c2_vit_cache=False,
                    seed=0,
                    capture_sketch_step=lay["probe_step"],
                    capture_sketch_layers=lay["probe_layers"],
                )
                sk_bf = st_bf["sketch_bank"]
                fe = QwenZeroDriftFrontendCache()
                _, bank0, st_cap = rt.generate(
                    imgs,
                    p_r0,
                    image_hashes=hashes,
                    schedule=nat_sched,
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
                sk0 = st_cap["sketch_bank"]
                assert bank_bf is not None and sk_bf is not None and bank0 is not None and sk0 is not None

                def _run_scale_arm(lbl: str) -> tuple[Image.Image | None, dict[str, Any]]:
                    if lbl == "Native":
                        im_o, _, st_o = rt.generate(
                            imgs, p_r1, image_hashes=hashes, schedule=nat_sched, seed=1, uninstrumented=True
                        )
                        return im_o, st_o
                    if lbl == "TeaCache-Safe":
                        return run_qwen_teacache(
                            rt,
                            images=imgs,
                            image_hashes=hashes,
                            prompt=p_r1,
                            seed=1,
                            rel_l1_thresh=pars["tc_safe"],
                            coefficients=pars["tc_coeffs"],
                            num_steps=n_steps,
                            branches=branches,
                        )
                    if lbl == "CacheDiT-Safe":
                        return run_qwen_cachedit(
                            rt,
                            images=imgs,
                            image_hashes=hashes,
                            prompt=p_r1,
                            seed=1,
                            cfg_spec=pars["dc_safe"],
                            num_steps=n_steps,
                            branches=branches,
                        )
                    if lbl == "ToCa-Safe":
                        return run_qwen_toca(
                            rt,
                            images=imgs,
                            image_hashes=hashes,
                            prompt=p_r1,
                            seed=1,
                            cfg_spec=pars["toca_safe"],
                            num_steps=n_steps,
                            branches=branches,
                        )
                    if lbl == "RegionE-Safe":
                        return run_qwen_naive_regione(
                            rt, images=imgs, image_hashes=hashes, prompt=p_r1, seed=1, cfg_spec=pars["reg_safe"]
                        )
                    if lbl == "Online-PerRef-AlgoOnly":
                        im_o, _, st_o = rt.generate(
                            imgs,
                            p_r1,
                            image_hashes=hashes,
                            schedule=nat_sched,
                            supply_mode="resident",
                            cross_bank=bank_bf,
                            packed_int8=False,
                            use_c1_cache=False,
                            use_c2_vit_cache=False,
                            online_observer=make_gpu_observer(cross_cfg, [sk_bf], k_refs, dev),
                            seed=1,
                        )
                        return im_o, st_o
                    if lbl == "Online-PerRef-FullSystem":
                        im_o, _, st_o = rt.generate(
                            imgs,
                            p_r1,
                            image_hashes=hashes,
                            schedule=nat_sched,
                            supply_mode="async_h2d_int8",
                            cross_bank=bank0,
                            packed_int8=True,
                            frontend_cache=fe,
                            use_c1_cache=True,
                            use_c2_vit_cache=True,
                            online_observer=make_gpu_observer(cross_cfg, [sk0], k_refs, dev),
                            seed=1,
                        )
                        return im_o, st_o
                    return run_qwen_online_plus_cachedit(
                        rt,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=p_r1,
                        seed=1,
                        cross_bank=bank0,
                        sketch_banks=[sk0],
                        cross_cfg=cross_cfg,
                        dbcache_cfg=pars["dc_combined"],
                        frontend_cache=fe,
                        use_c1_cache=True,
                        use_c2_vit_cache=True,
                        packed_int8=True,
                        num_steps=n_steps,
                        branches=branches,
                    )

                nat_tots, nat_dens = [], []
                nat_im: Image.Image | None = None
                nat_st: dict[str, Any] | None = None
                for rep in range(n_repeats):
                    im_tmp, st_tmp = _run_scale_arm("Native")
                    assert im_tmp is not None
                    if rep == 0:
                        nat_im, nat_st = im_tmp, st_tmp
                    nat_tots.append(float(st_tmp["timings"]["total_request_s"]))
                    nat_dens.append(float(st_tmp["timings"]["denoise_s"]))
                    clean_cuda(dev)
                assert nat_im is not None and nat_st is not None
                nat_tot = float(statistics.median(nat_tots))
                nat_den = float(statistics.median(nat_dens))
                nat_ct = clip_m.text_image_sim(nat_im, p_r1) if clip_m.available else None
                nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

                for arm_lbl in APPLICABLE_ARMS_8:
                    if arm_lbl == "Native":
                        im_r, st_r = nat_im, nat_st
                        ts, ds = nat_tot, nat_den
                        t_list = list(nat_tots)
                    else:
                        t_list, d_list = [], []
                        im_r = None
                        st_r = None
                        for rep in range(n_repeats):
                            im_tmp, st_tmp = _run_scale_arm(arm_lbl)
                            assert im_tmp is not None
                            if rep == 0:
                                im_r, st_r = im_tmp, st_tmp
                            t_list.append(float(st_tmp["timings"]["total_request_s"]))
                            d_list.append(float(st_tmp["timings"]["denoise_s"]))
                            clean_cuda(dev)
                        assert im_r is not None and st_r is not None
                        ts, ds = float(statistics.median(t_list)), float(statistics.median(d_list))
                    qm = compute_full_quality_metrics(
                        nat_im,
                        im_r,
                        prompt=p_r1,
                        ref_images=imgs,
                        lpips_metric=lpips_m,
                        clip_metric=clip_m,
                        cached_native_clip_t=nat_ct,
                        cached_native_ref_sims=nat_ci,
                    )
                    dec = st_r.get("online_decision") or {}
                    rows.append(
                        {
                            "model": MODEL_LABEL,
                            "case_id": c["id"],
                            "k_refs": k_refs,
                            "resolution": res,
                            "arm": arm_lbl,
                            "prompt_contract": "refinement_append",
                            "prompt_r0": p_r0,
                            "prompt_r1": p_r1,
                            "fallback_mode": dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"),
                            "mse": float(qm["mse"]),
                            "psnr": round(float(qm["psnr"]), 3),
                            "exact_match": bool(qm["exact_rgb_match"]),
                            "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                            "delta_clip_t": qm["delta_clip_t"],
                            "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                            "denoise_s": round(ds, 4),
                            "total_request_s": round(ts, 4),
                            "repeat_total_s": [round(float(x), 4) for x in t_list],
                            "denoise_speedup": round(nat_den / max(1e-6, ds), 4),
                            "e2e_speedup": round(nat_tot / max(1e-6, ts), 4),
                            "mac_speedup": round(float(st_r["theoretical_macs_speedup"]), 4),
                            "h2d_mib": round(float(st_r.get("h2d_bytes", 0)) / (1024.0**2), 2),
                            "peak_vram_mib": round(float(st_r.get("peak_vram_mib", 0.0)), 1),
                            "bank_bf16_mib": round(float(bank_bf.nbytes) / (1024.0**2), 2),
                            "bank_int8_mib": round(float(bank0.nbytes) / (1024.0**2), 2),
                        }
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
        "model": MODEL_LABEL,
        "mode": mode,
        "gpu_idx": gpu_idx,
        "steps": n_steps,
        "branches": branches,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "cal_source": cal_src,
        "prompt_contract": "refinement_append",
        "rows": rows,
        "load_info": load_info,
        "env": env_info,
    }
    md = f"# {shard_id}: Dense K=1..4 x 512/1024 Scaling ({MODEL_LABEL})\n\n- **Rows**: `{len(rows)}` | **Wall(s)**: `{wall_s:.2f}`\n"
    write_shard_outputs(out_dir, payload, md)
    return payload


def _run_mech_oracle(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H9QL_mech_oracle"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info, model_path, lora_path, skip_res = _preflight_qwen_lightning(cfg, shard_id, out_dir)
    if skip_res is not None:
        return skip_res
    assert model_path is not None and lora_path is not None

    from .h8_p0_gates import _select_stratified_cal_cases

    val_all = load_multiref_bundle("multiref_holdout12")["cases"]
    val_cases = val_all[:2] if mode == "smoke" else val_all
    cal_all = load_multiref_bundle("multiref_cal12")["cases"]
    cal_cases = _select_stratified_cal_cases(cal_all, mode=mode, n_formal=4)
    n_steps = _n_steps_for_mode(mode)
    branches = QWEN_LIGHTNING8_BRANCHES
    lpips_m = OfflineLpipsMetric(enabled=True)

    drift_rows: list[dict[str, Any]] = []
    matched_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    kv_probe_rows: list[dict[str, Any]] = []
    aging_curve_rows: list[dict[str, Any]] = []
    aging_handoff_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        pipe_q, load_info = load_qwen_lightning8_pipeline(str(model_path), str(lora_path), device=lease.torch_device)
        rt = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=1.0)
        warmup_qwen_runtime(rt, val_cases[0], steps=n_steps, branches=branches)
        lay = _lightning8_layout(n_steps, n_layers=rt.n_layers)

        matched_starts: tuple[int, ...] = lay["matched_starts"]
        std_start = int(matched_starts[0])
        within_anc = int(lay["within_anchor_step"])
        probe_step = int(lay["probe_step"])
        late25_s = int(lay["late25_start"])
        min_start = min(matched_starts)
        try:
            cal_obj, online_cal_src = _load_lightning8_cal(cfg, out_dir, mode=mode, n_layers=rt.n_layers)
            base_online_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
        except Exception:
            online_cal_src = "default_lightning8_fallback"
            base_online_cfg = OnlineSelectorConfig(
                model="qwen",
                mode="cross",
                probe_step=probe_step,
                probe_layers=lay["probe_layers"],
                pool_stride=4,
                tau_reuse=0.35,
                tau_fallback=0.65,
                min_reuse_count=1,
                always_keep_top1_fresh_if_hetero=1.20,
                qwen_fallback_mode="late25",
                reuse_start_cross=int(lay["reuse_start_cross"]),
                within_anchor_step=within_anc,
                structural_guard_policy="slot_and_drop",
            )

        cap_start = min(min_start, int(base_online_cfg.reuse_start_cross))
        cap_calls = tuple(s * branches + b for s in range(cap_start, n_steps) for b in range(branches))
        probe_steps_set = sorted({probe_step, *range(within_anc, n_steps)})
        probe_calls = tuple(s * branches + b for s in probe_steps_set for b in range(branches))
        mid_refresh_step = std_start + (n_steps - std_start) // 2

        # Zero-leakage Cal12 Handoff Calibration BEFORE Val12 loop
        max_h = n_steps - std_start
        cal_h_grid = sorted({h for h in ((0, 1, max_h) if mode == "smoke" else (0, 1, 2, 3, 4)) if 0 <= h <= max_h})
        cal_cap_calls = tuple(s * branches + b for s in range(std_start, n_steps) for b in range(branches))
        cal_lps_by_h: dict[int, list[float]] = {h: [] for h in cal_h_grid}
        for cal_c in cal_cases:
            cal_imgs, cal_hashes, _, _ = resize_case_images(cal_c, resolution=512)
            cal_k = len(cal_imgs)
            cal_nat_sched = build_qwen_schedule("Native", cal_k, steps=n_steps, branches=branches)
            _, cal_cross_bank, _ = rt.generate(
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
            assert cal_cross_bank is not None and cal_nat_im is not None
            for h in cal_h_grid:
                sc_cal = build_aging_handoff_qwen_schedule(
                    f"Cal12-Handoff-h{h}",
                    cal_k,
                    handoff_age_by_ref=[h] * cal_k,
                    start_step=std_start,
                    within_anchor_step=within_anc,
                    steps=n_steps,
                    branches=branches,
                )
                needed_cal = sc_cal.cross_calls_needed()
                has_c_cal = len(needed_cal) > 0
                im_cal, _, _ = rt.generate(
                    cal_imgs,
                    str(cal_c["s1_prompt"]),
                    image_hashes=cal_hashes,
                    schedule=sc_cal,
                    supply_mode=("async_h2d_int8" if has_c_cal else "native"),
                    cross_bank=(cal_cross_bank if has_c_cal else None),
                    packed_int8=has_c_cal,
                    seed=1,
                )
                assert im_cal is not None
                qm_cal = compute_image_metrics(cal_nat_im, im_cal, lpips_metric=lpips_m)
                cal_lps_by_h[h].append(float(qm_cal["lpips"] or 0.0))
                clean_cuda(dev)
            cal_cross_bank.clear()
            clean_cuda(dev)

        raw_cal_h = [(h, float(statistics.mean(cal_lps_by_h[h]))) for h in cal_h_grid]
        h_cal = int(min(raw_cal_h, key=lambda pair: (pair[1], -pair[0]))[0])
        cal_h_rows = [{"h": h, "mean_lpips": round(v, 4)} for h, v in raw_cal_h]
        cal12_handoff_selection = {
            "n_cal_cases": len(cal_cases),
            "selected_h_cal": h_cal,
            "candidates": cal_h_rows,
        }
        online_cfg_h0 = OnlineSelectorConfig.from_dict({**base_online_cfg.to_dict(), "handoff_age": 0})
        online_cfg_aging = OnlineSelectorConfig.from_dict({**base_online_cfg.to_dict(), "handoff_age": h_cal})

        for c in val_cases:
            imgs, hashes, _, _ = resize_case_images(c, resolution=512)
            k_refs = len(imgs)
            nat_sched = build_qwen_schedule("Native", k_refs, steps=n_steps, branches=branches)
            s1 = str(c["s1_prompt"])

            _, probe_r0, _ = rt.generate(
                imgs,
                str(c["p1_prompt"]),
                image_hashes=hashes,
                schedule=nat_sched,
                capture_cross_calls=probe_calls,
                capture_dtype="bf16",
                packed_int8=False,
                seed=0,
            )
            nat_im, probe_r1, nat_st = rt.generate(
                imgs,
                s1,
                image_hashes=hashes,
                schedule=nat_sched,
                capture_cross_calls=probe_calls,
                capture_dtype="bf16",
                packed_int8=False,
                seed=1,
            )
            assert nat_im is not None and probe_r0 is not None and probe_r1 is not None
            nat_tot = float(nat_st["timings"]["total_request_s"])

            # Part A: delta_t vs delta_c drift decomposition (K, V, K+V)
            d_case = _compute_drift_decomposition(
                probe_r0,
                probe_r1,
                case_id=c["id"],
                n_refs=k_refs,
                probe_layers=lay["probe_layers"],
                branches=branches,
                within_anchor_step=within_anc,
                std_start_step=std_start,
                adj_step=min(n_steps - 1, std_start + 1),
                tracked_steps=probe_steps_set,
            )
            drift_rows.extend(d_case)
            a_case, per_ref_co = _compute_aging_crossover_curve(
                probe_r0,
                probe_r1,
                case_id=c["id"],
                n_refs=k_refs,
                probe_layers=lay["probe_layers"],
                branches=branches,
                within_anchor_step=within_anc,
                std_start_step=std_start,
                n_steps=n_steps,
                mid_refresh_step=mid_refresh_step,
                eval_branches=tuple(range(branches)),
            )
            aging_curve_rows.extend(a_case)

            probe_metrics: dict[str, dict[int, float]] = {"k_only": {}, "v_only": {}, "kv_mean": {}, "kv_max": {}}
            for k in range(k_refs):
                ks, vs = [], []
                for li in lay["probe_layers"]:
                    e0 = probe_r0.entries.get((probe_step * branches, li, k))
                    e1 = probe_r1.entries.get((probe_step * branches, li, k))
                    if e0 is None or e1 is None:
                        continue
                    k0, v0 = _entry_to_f32_kv(e0)
                    k1, v1 = _entry_to_f32_kv(e1)
                    ks.append(_rel_l2(k1, k0))
                    vs.append(_rel_l2(v1, v0))
                mk = float(statistics.mean(ks)) if ks else 0.0
                mv = float(statistics.mean(vs)) if vs else 0.0
                probe_metrics["k_only"][k] = mk
                probe_metrics["v_only"][k] = mv
                probe_metrics["kv_mean"][k] = 0.5 * (mk + mv)
                probe_metrics["kv_max"][k] = max(mk, mv)
            sens_order = sorted(range(k_refs), key=lambda k: -probe_metrics["k_only"].get(k, 0.0))
            probe_r0.clear()
            probe_r1.clear()
            clean_cuda(dev)

            _, cross_bank, st_cap = rt.generate(
                imgs,
                str(c["p1_prompt"]),
                image_hashes=hashes,
                schedule=nat_sched,
                capture_cross_calls=cap_calls,
                capture_dtype="int8",
                packed_int8=True,
                seed=0,
                capture_sketch_step=int(online_cfg_h0.probe_step),
                capture_sketch_layers=online_cfg_h0.probe_layers,
                capture_sketch_pool_stride=int(online_cfg_h0.pool_stride),
            )
            sk0 = st_cap.get("sketch_bank")
            assert cross_bank is not None and sk0 is not None

            # Part B: matched-start-step Cross vs Within
            cached_std_results: dict[tuple[str, ...], dict[str, Any]] = {}
            for st_s in matched_starts:
                for src in ("cross", "within"):
                    ref_acts = tuple([src] * k_refs)
                    sc = build_3way_qwen_schedule(
                        f"Matched-{src}-s{st_s}",
                        k_refs,
                        ref_acts,
                        start_step=st_s,
                        within_anchor_step=max(0, st_s - 1),
                        steps=n_steps,
                        branches=branches,
                    )
                    im_m, _, st_m = rt.generate(
                        imgs,
                        s1,
                        image_hashes=hashes,
                        schedule=sc,
                        supply_mode=("async_h2d_int8" if src == "cross" else "native"),
                        cross_bank=(cross_bank if src == "cross" else None),
                        packed_int8=(src == "cross"),
                        seed=1,
                    )
                    assert im_m is not None
                    qm = compute_image_metrics(nat_im, im_m, lpips_metric=lpips_m)
                    h2d_mib_m, h2d_wait_m = _extract_h2d_metrics(st_m)
                    rec = {
                        "case_id": c["id"],
                        "k_refs": k_refs,
                        "start_step": st_s,
                        "source": src,
                        "lpips": round(float(qm["lpips"] or 0.0), 4),
                        "psnr": round(float(qm["psnr"]), 3),
                        "mac_speedup": round(float(st_m["theoretical_macs_speedup"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_m["timings"]["total_request_s"])), 4),
                        "h2d_mib": h2d_mib_m,
                        "h2d_wait_ms": h2d_wait_m,
                    }
                    matched_rows.append(rec)
                    if st_s == std_start:
                        cached_std_results[ref_acts] = {**rec, "ref_actions": list(ref_acts)}
                    clean_cuda(dev)

            # Part C: post-hoc 3-source {Cross, Within, Fresh} Oracle upper bound
            case_oracle: list[dict[str, Any]] = []
            for combo in _select_oracle_combos(k_refs, sens_order):
                if all(a == "fresh" for a in combo):
                    rec_o = {
                        "case_id": c["id"],
                        "k_refs": k_refs,
                        "start_step": std_start,
                        "ref_actions": list(combo),
                        "lpips": 0.0,
                        "psnr": 999.0,
                        "mac_speedup": 1.0,
                        "e2e_speedup": 1.0,
                    }
                    case_oracle.append(rec_o)
                    continue
                if combo in cached_std_results:
                    case_oracle.append(cached_std_results[combo])
                    continue
                sc = build_3way_qwen_schedule(
                    f"Oracle-{combo}",
                    k_refs,
                    combo,
                    start_step=std_start,
                    within_anchor_step=within_anc,
                    steps=n_steps,
                    branches=branches,
                )
                has_c = "cross" in combo
                im_o, _, st_o = rt.generate(
                    imgs,
                    s1,
                    image_hashes=hashes,
                    schedule=sc,
                    supply_mode=("async_h2d_int8" if has_c else "native"),
                    cross_bank=(cross_bank if has_c else None),
                    packed_int8=has_c,
                    seed=1,
                )
                assert im_o is not None
                qm_o = compute_image_metrics(nat_im, im_o, lpips_metric=lpips_m)
                case_oracle.append(
                    {
                        "case_id": c["id"],
                        "k_refs": k_refs,
                        "start_step": std_start,
                        "ref_actions": list(combo),
                        "lpips": round(float(qm_o["lpips"] or 0.0), 4),
                        "psnr": round(float(qm_o["psnr"]), 3),
                        "mac_speedup": round(float(st_o["theoretical_macs_speedup"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_o["timings"]["total_request_s"])), 4),
                    }
                )
                clean_cuda(dev)
            oracle_rows.extend(case_oracle)

            # Part D: K-only vs V-only vs K+V mean vs K+V max Top-1 sensitive-ref probe accuracy
            if k_refs >= 2:
                loo_lp: dict[int, float] = {}
                for k_keep in range(k_refs):
                    target_combo = ["fresh" if j == k_keep else "cross" for j in range(k_refs)]
                    hit = next((r for r in case_oracle if r["ref_actions"] == target_combo), None)
                    if hit is not None:
                        loo_lp[k_keep] = float(hit["lpips"])
                if len(loo_lp) >= 2:
                    # target_combo keeps ONLY k_keep fresh and reuses all other refs via cross;
                    # keeping the most sensitive ref fresh yields the lowest LPIPS (argmin == most sensitive).
                    gt_sens = min(loo_lp, key=lambda k: loo_lp[k])
                    kv_probe_rows.append(
                        {
                            "case_id": c["id"],
                            "k_refs": k_refs,
                            "gt_sensitive_ref": int(gt_sens),
                            "loo_lpips": {str(k): v for k, v in sorted(loo_lp.items())},
                            "pred_k_only": int(max(loo_lp, key=lambda k: probe_metrics["k_only"][k])),
                            "pred_v_only": int(max(loo_lp, key=lambda k: probe_metrics["v_only"][k])),
                            "pred_kv_mean": int(max(loo_lp, key=lambda k: probe_metrics["kv_mean"][k])),
                            "pred_kv_max": int(max(loo_lp, key=lambda k: probe_metrics["kv_max"][k])),
                        }
                    )

            # Part F: Within->Cross Age-Handoff Sweep (matched-MAC fixed h + Cal12 + post-hoc KV oracle + MatchedMAC/+1-refresh controls + live Online A/B)
            full_cross_calls = len(range(std_start, n_steps)) * branches
            raw_ages = (0, 1, max_h) if mode == "smoke" else (0, 1, 2, 3, 4)
            handoff_ages = sorted({h for h in raw_ages if 0 <= h <= max_h})
            case_h_rows: dict[int, dict[str, Any]] = {}
            for h in handoff_ages:
                arm_lbl = f"Handoff-h{h}"
                h_by_ref = [h] * k_refs
                if h == 0:
                    ref_rec = cached_std_results[tuple(["cross"] * k_refs)]
                    h_row = {
                        "case_id": c["id"],
                        "k_refs": k_refs,
                        "start_step": std_start,
                        "arm": arm_lbl,
                        "handoff_age_by_ref": h_by_ref,
                        "refresh_steps": [],
                        "lpips": ref_rec["lpips"],
                        "psnr": ref_rec["psnr"],
                        "mac_speedup": ref_rec["mac_speedup"],
                        "e2e_speedup": ref_rec["e2e_speedup"],
                        "cross_calls_needed": full_cross_calls,
                        "cross_ram_saving_pct": 0.0,
                        "h2d_mib": ref_rec["h2d_mib"],
                        "h2d_wait_ms": ref_rec["h2d_wait_ms"],
                    }
                elif h >= max_h:
                    ref_rec = cached_std_results[tuple(["within"] * k_refs)]
                    h_row = {
                        "case_id": c["id"],
                        "k_refs": k_refs,
                        "start_step": std_start,
                        "arm": arm_lbl,
                        "handoff_age_by_ref": h_by_ref,
                        "refresh_steps": [],
                        "lpips": ref_rec["lpips"],
                        "psnr": ref_rec["psnr"],
                        "mac_speedup": ref_rec["mac_speedup"],
                        "e2e_speedup": ref_rec["e2e_speedup"],
                        "cross_calls_needed": 0,
                        "cross_ram_saving_pct": 100.0,
                        "h2d_mib": ref_rec["h2d_mib"],
                        "h2d_wait_ms": ref_rec["h2d_wait_ms"],
                    }
                else:
                    sc = build_aging_handoff_qwen_schedule(
                        arm_lbl,
                        k_refs,
                        handoff_age_by_ref=h_by_ref,
                        start_step=std_start,
                        within_anchor_step=within_anc,
                        steps=n_steps,
                        branches=branches,
                    )
                    needed_calls = sc.cross_calls_needed()
                    has_c = len(needed_calls) > 0
                    im_h, _, st_h = rt.generate(
                        imgs,
                        s1,
                        image_hashes=hashes,
                        schedule=sc,
                        supply_mode=("async_h2d_int8" if has_c else "native"),
                        cross_bank=(cross_bank if has_c else None),
                        packed_int8=has_c,
                        seed=1,
                    )
                    assert im_h is not None
                    qm_h = compute_image_metrics(nat_im, im_h, lpips_metric=lpips_m)
                    h2d_mib_h, h2d_wait_h = _extract_h2d_metrics(st_h)
                    h_row = {
                        "case_id": c["id"],
                        "k_refs": k_refs,
                        "start_step": std_start,
                        "arm": arm_lbl,
                        "handoff_age_by_ref": h_by_ref,
                        "refresh_steps": [],
                        "lpips": round(float(qm_h["lpips"] or 0.0), 4),
                        "psnr": round(float(qm_h["psnr"]), 3),
                        "mac_speedup": round(float(st_h["theoretical_macs_speedup"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_h["timings"]["total_request_s"])), 4),
                        "cross_calls_needed": len(needed_calls),
                        "cross_ram_saving_pct": round(100.0 * (1.0 - len(needed_calls) / max(1, full_cross_calls)), 2),
                        "h2d_mib": h2d_mib_h,
                        "h2d_wait_ms": h2d_wait_h,
                    }
                    clean_cuda(dev)
                case_h_rows[h] = h_row
                aging_handoff_rows.append(h_row)

            cal_src_row = case_h_rows[h_cal]
            aging_handoff_rows.append({**cal_src_row, "arm": "Handoff-Cal12", "selected_h_cal": h_cal})

            kv_pred_h = [
                0 if co == 0 else (n_steps if co is None else max(0, co - 1))
                for k in range(k_refs)
                for co in (per_ref_co.get(k),)
            ]
            sc_kvp = build_aging_handoff_qwen_schedule(
                "Handoff-KVPred-Oracle",
                k_refs,
                handoff_age_by_ref=kv_pred_h,
                start_step=std_start,
                within_anchor_step=within_anc,
                steps=n_steps,
                branches=branches,
            )
            needed_kvp = sc_kvp.cross_calls_needed()
            has_c_kvp = len(needed_kvp) > 0
            im_kvp, _, st_kvp = rt.generate(
                imgs,
                s1,
                image_hashes=hashes,
                schedule=sc_kvp,
                supply_mode=("async_h2d_int8" if has_c_kvp else "native"),
                cross_bank=(cross_bank if has_c_kvp else None),
                packed_int8=has_c_kvp,
                seed=1,
            )
            assert im_kvp is not None
            qm_kvp = compute_image_metrics(nat_im, im_kvp, lpips_metric=lpips_m)
            h2d_mib_kvp, h2d_wait_kvp = _extract_h2d_metrics(st_kvp)
            aging_handoff_rows.append(
                {
                    "case_id": c["id"],
                    "k_refs": k_refs,
                    "start_step": std_start,
                    "arm": "Handoff-KVPred-Oracle",
                    "handoff_age_by_ref": kv_pred_h,
                    "refresh_steps": [],
                    "lpips": round(float(qm_kvp["lpips"] or 0.0), 4),
                    "psnr": round(float(qm_kvp["psnr"]), 3),
                    "mac_speedup": round(float(st_kvp["theoretical_macs_speedup"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, float(st_kvp["timings"]["total_request_s"])), 4),
                    "cross_calls_needed": len(needed_kvp),
                    "cross_ram_saving_pct": round(100.0 * (1.0 - len(needed_kvp) / max(1, full_cross_calls)), 2),
                    "h2d_mib": h2d_mib_kvp,
                    "h2d_wait_ms": h2d_wait_kvp,
                }
            )
            clean_cuda(dev)

            mid_h_by_ref = [n_steps] * k_refs
            matched_ref_start = max(1, std_start - 1)
            matched_ref_anc = max(0, matched_ref_start - 1)
            matched_ref_steps = (mid_refresh_step,) if matched_ref_start < mid_refresh_step < n_steps else ()
            sc_mrm = build_aging_handoff_qwen_schedule(
                "Within-MidRefresh-MatchedMAC",
                k_refs,
                handoff_age_by_ref=mid_h_by_ref,
                start_step=matched_ref_start,
                within_anchor_step=matched_ref_anc,
                refresh_steps=matched_ref_steps,
                steps=n_steps,
                branches=branches,
            )
            needed_mrm = sc_mrm.cross_calls_needed()
            has_c_mrm = len(needed_mrm) > 0
            im_mrm, _, st_mrm = rt.generate(
                imgs,
                s1,
                image_hashes=hashes,
                schedule=sc_mrm,
                supply_mode=("async_h2d_int8" if has_c_mrm else "native"),
                cross_bank=(cross_bank if has_c_mrm else None),
                packed_int8=has_c_mrm,
                seed=1,
            )
            assert im_mrm is not None
            qm_mrm = compute_image_metrics(nat_im, im_mrm, lpips_metric=lpips_m)
            h2d_mib_mrm, h2d_wait_mrm = _extract_h2d_metrics(st_mrm)
            aging_handoff_rows.append(
                {
                    "case_id": c["id"],
                    "k_refs": k_refs,
                    "start_step": matched_ref_start,
                    "arm": "Within-MidRefresh-MatchedMAC",
                    "handoff_age_by_ref": mid_h_by_ref,
                    "refresh_steps": list(matched_ref_steps),
                    "lpips": round(float(qm_mrm["lpips"] or 0.0), 4),
                    "psnr": round(float(qm_mrm["psnr"]), 3),
                    "mac_speedup": round(float(st_mrm["theoretical_macs_speedup"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, float(st_mrm["timings"]["total_request_s"])), 4),
                    "cross_calls_needed": len(needed_mrm),
                    "cross_ram_saving_pct": round(100.0 * (1.0 - len(needed_mrm) / max(1, full_cross_calls)), 2),
                    "h2d_mib": h2d_mib_mrm,
                    "h2d_wait_ms": h2d_wait_mrm,
                }
            )
            clean_cuda(dev)

            sc_mr = build_aging_handoff_qwen_schedule(
                "Within-MidRefresh",
                k_refs,
                handoff_age_by_ref=mid_h_by_ref,
                start_step=std_start,
                within_anchor_step=within_anc,
                refresh_steps=(mid_refresh_step,),
                steps=n_steps,
                branches=branches,
            )
            needed_mr = sc_mr.cross_calls_needed()
            has_c_mr = len(needed_mr) > 0
            im_mr, _, st_mr = rt.generate(
                imgs,
                s1,
                image_hashes=hashes,
                schedule=sc_mr,
                supply_mode=("async_h2d_int8" if has_c_mr else "native"),
                cross_bank=(cross_bank if has_c_mr else None),
                packed_int8=has_c_mr,
                seed=1,
            )
            assert im_mr is not None
            qm_mr = compute_image_metrics(nat_im, im_mr, lpips_metric=lpips_m)
            h2d_mib_mr, h2d_wait_mr = _extract_h2d_metrics(st_mr)
            aging_handoff_rows.append(
                {
                    "case_id": c["id"],
                    "k_refs": k_refs,
                    "start_step": std_start,
                    "arm": "Within-MidRefresh",
                    "handoff_age_by_ref": mid_h_by_ref,
                    "refresh_steps": [mid_refresh_step],
                    "lpips": round(float(qm_mr["lpips"] or 0.0), 4),
                    "psnr": round(float(qm_mr["psnr"]), 3),
                    "mac_speedup": round(float(st_mr["theoretical_macs_speedup"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, float(st_mr["timings"]["total_request_s"])), 4),
                    "cross_calls_needed": len(needed_mr),
                    "cross_ram_saving_pct": round(100.0 * (1.0 - len(needed_mr) / max(1, full_cross_calls)), 2),
                    "h2d_mib": h2d_mib_mr,
                    "h2d_wait_ms": h2d_wait_mr,
                }
            )
            clean_cuda(dev)

            for arm_on, cfg_on in (
                ("Online-PerRef-h0", online_cfg_h0),
                ("Online-PerRef-Aging-Cal12", online_cfg_aging),
            ):
                im_on, _, st_on = rt.generate(
                    imgs,
                    s1,
                    image_hashes=hashes,
                    schedule=nat_sched,
                    supply_mode="async_h2d_int8",
                    cross_bank=cross_bank,
                    packed_int8=True,
                    online_observer=make_gpu_observer(cfg_on, [sk0], k_refs, dev),
                    seed=1,
                )
                assert im_on is not None
                qm_on = compute_image_metrics(nat_im, im_on, lpips_metric=lpips_m)
                h2d_mib_on, h2d_wait_on = _extract_h2d_metrics(st_on)
                dec_on = st_on.get("online_decision") or {}
                if isinstance(st_on.get("schedule_summary"), dict) and "cross_calls_needed" in st_on["schedule_summary"]:
                    needed_on_n = int(st_on["schedule_summary"]["cross_calls_needed"])
                else:
                    frozen_dec_on = OnlineDecision(
                        per_ref_scores={int(k): float(v) for k, v in (dec_on.get("per_ref_scores") or {}).items()},
                        sensitive_ref=int(dec_on.get("sensitive_ref", 0)),
                        heterogeneity_ratio=float(dec_on.get("heterogeneity_ratio", 1.0)),
                        reuse_refs=tuple(int(x) for x in dec_on.get("reuse_refs", [])),
                        fresh_refs=tuple(int(x) for x in dec_on.get("fresh_refs", [])),
                        fallback_mode=dec_on.get("fallback_mode", "full_fresh"),
                        selected_anchor_idx=int(dec_on.get("selected_anchor_idx", 0)),
                    )
                    needed_on_n = len(mutate_qwen_schedule_from_decision(nat_sched, frozen_dec_on, cfg_on).cross_calls_needed())
                aging_handoff_rows.append(
                    {
                        "case_id": c["id"],
                        "k_refs": k_refs,
                        "start_step": int(cfg_on.reuse_start_cross),
                        "arm": arm_on,
                        "handoff_age": int(cfg_on.handoff_age),
                        "handoff_age_by_ref": [],
                        "refresh_steps": [],
                        "fallback_mode": dec_on.get("fallback_mode"),
                        "lpips": round(float(qm_on["lpips"] or 0.0), 4),
                        "psnr": round(float(qm_on["psnr"]), 3),
                        "mac_speedup": round(float(st_on["theoretical_macs_speedup"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_on["timings"]["total_request_s"])), 4),
                        "cross_calls_needed": needed_on_n,
                        "cross_ram_saving_pct": round(100.0 * (1.0 - needed_on_n / max(1, full_cross_calls)), 2),
                        "h2d_mib": h2d_mib_on,
                        "h2d_wait_ms": h2d_wait_on,
                    }
                )
                clean_cuda(dev)

            sk0.clear()
            cross_bank.clear()
            clean_cuda(dev)

    oracle_summary = _summarize_3way_oracle(oracle_rows)
    aging_summary = _summarize_aging_crossover(aging_curve_rows, aging_handoff_rows)
    kv_acc: dict[str, float | None] = {}
    for key in ("pred_k_only", "pred_v_only", "pred_kv_mean", "pred_kv_max"):
        kv_acc[key] = (
            round(sum(1 for r in kv_probe_rows if r[key] == r["gt_sensitive_ref"]) / len(kv_probe_rows), 4)
            if kv_probe_rows
            else None
        )
    dc_vals = [float(r["delta_c_k"]) for r in drift_rows]
    dt_anc_vals = [float(r["delta_t_anchor_k"]) for r in drift_rows if r.get("delta_t_anchor_k") is not None]
    dt_adj_vals = [float(r["delta_t_adj1_k"]) for r in drift_rows if r.get("delta_t_adj1_k") is not None]
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": MODEL_LABEL,
        "mode": mode,
        "gpu_idx": gpu_idx,
        "online_cal_source": online_cal_src,
        "steps": n_steps,
        "branches": branches,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "drift_summary": {
            "mean_delta_c_k": round(float(statistics.mean(dc_vals)), 5) if dc_vals else None,
            "mean_delta_t_anchor_k": round(float(statistics.mean(dt_anc_vals)), 5) if dt_anc_vals else None,
            "mean_delta_t_adj1_k": round(float(statistics.mean(dt_adj_vals)), 5) if dt_adj_vals else None,
        },
        "drift_rows": drift_rows,
        "matched_start_rows": matched_rows,
        "oracle_summary": oracle_summary,
        "oracle_rows": oracle_rows,
        "kv_sketch_diagnostic": {"n_cases": len(kv_probe_rows), "top1_accuracy": kv_acc, "rows": kv_probe_rows},
        "cal12_handoff_selection": cal12_handoff_selection,
        "aging_curve_rows": aging_curve_rows,
        "aging_handoff_rows": aging_handoff_rows,
        "aging_summary": aging_summary,
        "load_info": load_info,
        "env": env_info,
    }
    md = [
        f"# {shard_id}: Qwen-2509 Lightning-8step Mechanism Discriminator & 3-Source Oracle",
        "",
        f"- **3-Way Gate Verdict**: `{oracle_summary['gate_verdict']}`",
        f"- **Probe Top-1 Acc (K/V/KVmean/KVmax)**: `{kv_acc}`",
        f"- **Wall(s)**: `{wall_s:.2f}`",
        "",
    ]
    write_shard_outputs(out_dir, payload, "\n".join(md))
    return payload


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    phase = str(cfg.get("phase", ""))
    shard_id = str(cfg.get("shard_id", cfg.get("shard", f"H9QL_{phase}")))

    if phase == "scale":
        return _run_scale(cfg)
    if phase == "mech_oracle":
        return _run_mech_oracle(cfg)

    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info, model_path, lora_path, skip_res = _preflight_qwen_lightning(cfg, shard_id, out_dir)
    if skip_res is not None:
        return skip_res
    assert model_path is not None and lora_path is not None

    n_steps = _n_steps_for_mode(mode)
    branches = QWEN_LIGHTNING8_BRANCHES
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
            empty_rows: list[dict[str, Any]] = []
            payload = {
                "shard": shard_id,
                "status": "skipped_missing_dataset",
                "model": MODEL_LABEL,
                "mode": mode,
                "n_sessions": 0,
                "datasets_found": [],
                "rows": empty_rows,
                "summary": _aggregate_public_rows(empty_rows),
                "finished_at": utc_now(),
                "wall_seconds": round(time.perf_counter() - t0, 2),
                "env": env_info,
            }
            write_shard_outputs(out_dir, payload, f"# {shard_id}\n\n- **Status**: `skipped_missing_dataset`\n")
            return payload

        with GpuLease(gpu_idx, out_dir) as lease:
            dev = torch.device(lease.torch_device)
            pipe_q, load_info = load_qwen_lightning8_pipeline(str(model_path), str(lora_path), device=lease.torch_device)
            n_layers = len(pipe_q.transformer.transformer_blocks)
            cal, cal_src = _load_lightning8_cal(cfg, out_dir, mode=mode, n_layers=n_layers)
            rt = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=1.0)
            w_im, _, _ = _resize_to_512_multiple32(sessions[0].source_image)
            w_im = w_im.resize((512, 512), Image.Resampling.LANCZOS)
            rt.generate(
                [w_im],
                str(sessions[0].turns[0]["instruction"]),
                image_hashes=[rgb_sha256(w_im)],
                schedule=build_qwen_schedule("Native", 1, steps=n_steps, branches=branches),
                seed=0,
                uninstrumented=True,
            )
            clean_cuda(dev)
            rows = _eval_sessions_lightning8(rt, sessions, cal, max_turns=max_turns, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
        summary = _aggregate_public_rows(rows)
        wall_s = time.perf_counter() - t0
        payload = {
            "shard": shard_id,
            "status": "ok",
            "model": MODEL_LABEL,
            "mode": mode,
            "gpu_idx": gpu_idx,
            "steps": n_steps,
            "branches": branches,
            "cal_source": cal_src,
            "finished_at": utc_now(),
            "wall_seconds": round(wall_s, 2),
            "n_sessions": len(sessions),
            "datasets_found": sorted({s.dataset for s in sessions}),
            "rows": rows,
            "summary": summary,
            "load_info": load_info,
            "env": env_info,
        }
        md = f"# {shard_id}: Qwen-2509 Lightning-8step Public Datasets ({payload['datasets_found']})\n\n- **Sessions**: `{len(sessions)}` | **Wall(s)**: `{wall_s:.2f}`\n"
        write_shard_outputs(out_dir, payload, md)
        return payload

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        pipe_q, load_info = load_qwen_lightning8_pipeline(str(model_path), str(lora_path), device=lease.torch_device)
        rt = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=1.0)

        if phase == "cal":
            cal_cases = load_multiref_bundle("multiref_cal12")["cases"]
            if mode == "smoke":
                cal_cases = cal_cases[:2]
            cal_obj = _calibrate_lightning8(rt, cal_cases, mode=mode, lpips_m=lpips_m, dev=dev)
            cal_file = out_dir.parent / "frozen_calibration_qwen_lightning8.json"
            cal_file.write_text(json.dumps(cal_obj, indent=2) + "\n", encoding="utf-8")
            wall_s = time.perf_counter() - t0
            payload = {
                "shard": shard_id,
                "status": "ok",
                "model": MODEL_LABEL,
                "mode": mode,
                "gpu_idx": gpu_idx,
                "calibration": cal_obj,
                "calibration_file": str(cal_file),
                "load_info": load_info,
                "env": env_info,
                "wall_seconds": round(wall_s, 2),
                "finished_at": utc_now(),
            }
            md = f"# {shard_id}: Qwen-2509 Lightning-8step Cal12 Calibration\n\n- **Steps**: `{cal_obj['steps']}` | **Wall(s)**: `{wall_s:.2f}`\n"
            write_shard_outputs(out_dir, payload, md)
            return payload

        cal, cal_src = _load_lightning8_cal(cfg, out_dir, mode=mode, n_layers=rt.n_layers)

        if phase == "val":
            val_cases = load_multiref_bundle("multiref_holdout12")["cases"]
            dev6_cases = load_multiref_bundle("multiref_dev6")["cases"]
            warmup_qwen_runtime(rt, val_cases[0], steps=n_steps, branches=branches)
            eval_cases = val_cases[:2] if mode == "smoke" else val_cases
            r5_targets = (
                [c for c in dev6_cases if c["id"] == "dev_mo2"][:1]
                if mode == "smoke"
                else [c for c in dev6_cases if c["id"] in ("dev_mo2", "dev_mc1", "dev_sco1")]
            )
            assert r5_targets, "Expected non-empty dev6 R=5 targets for Qwen Lightning-8step"
            val_rows, val_sum = _eval_split_11arms(
                rt,
                eval_cases,
                cal,
                split_label="Val12",
                n_prompts=(1 if mode == "smoke" else 2),
                lpips_m=lpips_m,
                clip_m=clip_m,
                dev=dev,
            )
            r5_rows = _eval_r5_sessions_lightning8(
                rt, r5_targets, cal, n_rounds=(3 if mode == "smoke" else 5), lpips_m=lpips_m, clip_m=clip_m, dev=dev
            )
            lifecycle_guard = _eval_lifecycle_guard_lightning8(rt, cal, mode=mode, lpips_m=lpips_m, dev=dev)
            wall_s = time.perf_counter() - t0
            payload = {
                "shard": shard_id,
                "status": "ok",
                "model": MODEL_LABEL,
                "mode": mode,
                "gpu_idx": gpu_idx,
                "steps": n_steps,
                "branches": branches,
                "cal_source": cal_src,
                "finished_at": utc_now(),
                "wall_seconds": round(wall_s, 2),
                "val12": {**val_sum, "rows": val_rows},
                "r5_sessions": r5_rows,
                "lifecycle_guard": lifecycle_guard,
                "load_info": load_info,
                "env": env_info,
            }
            md = (
                f"# {shard_id}: Qwen-2509 Lightning-8step Val12, R=5 & S3/S4 Guard\n\n"
                f"- **Val12 rows**: `{len(val_rows)}` | **R=5 rows**: `{len(r5_rows)}` | "
                f"**Guarded stale_ref_reads**: `{lifecycle_guard['guarded_stale_ref_reads']}` | **Wall(s)**: `{wall_s:.2f}`\n"
            )
            write_shard_outputs(out_dir, payload, md)
            return payload

        if phase == "f36":
            f36_all = load_multiref_bundle("multiref_final36")["cases"]
            sl = cfg.get("case_slice") or [0, len(f36_all)]
            s0, s1 = int(sl[0]), int(sl[1])
            f_cases = f36_all[s0 : min(s1, s0 + 2)] if mode == "smoke" else f36_all[s0:s1]
            warmup_qwen_runtime(rt, f_cases[0], steps=n_steps, branches=branches)
            f_rows, f_sum = _eval_split_11arms(
                rt,
                f_cases,
                cal,
                split_label="Final36",
                n_prompts=(1 if mode == "smoke" else 2),
                lpips_m=lpips_m,
                clip_m=clip_m,
                dev=dev,
            )
            wall_s = time.perf_counter() - t0
            payload = {
                "shard": shard_id,
                "status": "ok",
                "model": MODEL_LABEL,
                "mode": mode,
                "gpu_idx": gpu_idx,
                "steps": n_steps,
                "branches": branches,
                "cal_source": cal_src,
                "finished_at": utc_now(),
                "wall_seconds": round(wall_s, 2),
                "case_slice": [s0, s1],
                "rows": f_rows,
                **f_sum,
                "final36": f_sum,
                "load_info": load_info,
                "env": env_info,
            }
            md = f"# {shard_id}: Qwen-2509 Lightning-8step Final36 [{s0}:{s1}]\n\n- **Rows**: `{len(f_rows)}` | **Wall(s)**: `{wall_s:.2f}`\n"
            write_shard_outputs(out_dir, payload, md)
            return payload

    raise ValueError(f"Unknown H9 Qwen Lightning-8step phase={phase!r}")
