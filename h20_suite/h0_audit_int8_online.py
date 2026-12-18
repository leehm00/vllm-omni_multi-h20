# SPDX-License-Identifier: Apache-2.0
"""Shard H0: Fair uninstrumented timing audit, packed single-DMA INT8 breakdown, and online parity verification."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

import torch

from .common import clean_cuda, load_multiref_bundle, skipped_by_flag_result, skipped_shard_result, write_shard_outputs
from .env_paths import (
    GpuLease,
    discover_environment,
    find_clip_model,
    find_flux2_model,
    find_qwen_model,
    utc_now,
)
from .flux2_runtime import Flux2C1Cache, load_flux2_pipeline, run_flux2_request
from .metrics import OfflineClipImageMetric, OfflineLpipsMetric, compute_image_metrics
from .online_selector import OnlineSelectorConfig
from .qwen_runtime import PerRefQwenSCARuntime, QwenZeroDriftFrontendCache, build_qwen_schedule, load_qwen_pipeline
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
    resize_case_images,
    warmup_flux2_pipeline,
    warmup_qwen_runtime,
)


def _median_run(fn, repeats: int) -> tuple[Any, float, float]:
    outs = []
    dens = []
    tots = []
    for _ in range(repeats):
        res = fn()
        outs.append(res)
        tim = res["timings"] if isinstance(res, dict) else res[2]["timings"]
        dens.append(float(tim["denoise_s"]))
        tots.append(float(tim["total_request_s"]))
    return outs[-1], float(statistics.median(dens)), float(statistics.median(tots))


def _audit_flux2(
    pipe: Any,
    case: dict[str, Any],
    *,
    resolution: int,
    repeats: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> dict[str, Any]:
    imgs, hashes, h, w = resize_case_images(case, resolution=resolution)
    p1 = str(case["p1_prompt"])
    s1 = str(case["s1_prompt"])
    k_refs = len(imgs)

    warmup_flux2_pipeline(pipe, case, resolution=resolution)

    # Capture Round-0 BF16 bank (steps 2,3 for cross + steps 0,1 for Old CPU probe) + early GPU sketch
    c1 = Flux2C1Cache()
    cap_res = run_flux2_request(
        pipe,
        images=imgs,
        image_hashes=hashes,
        prompt=p1,
        height=h,
        width=w,
        num_inference_steps=4,
        seed=0,
        use_c1_cache=True,
        c1_cache=c1,
        capture_steps=(0, 1, 2, 3),
        capture_dtype="bf16",
        capture_sketch_step=FLUX2_PROBE_STEP,
        capture_sketch_layers=FLUX2_PROBE_LAYERS,
    )
    bf16_full_bank = cap_res["capture_bank"]
    sk_bank = cap_res["sketch_bank"]
    assert bf16_full_bank is not None and sk_bank is not None

    # Build Late23 cross banks from BF16 bank without rerunning Round 0
    bf16_late23 = bf16_full_bank.__class__(
        payload_dtype="bf16",
        pin_memory=True,
        capture_steps=FLUX2_REUSE_STEPS,
        entries={k: v for k, v in bf16_full_bank.entries.items() if k[0] in FLUX2_REUSE_STEPS},
        ref_sha_by_k=dict(bf16_full_bank.ref_sha_by_k),
        ref_tokens_by_k=dict(bf16_full_bank.ref_tokens_by_k),
    )
    i8_paged = bf16_late23.to_int8_copy(group_size=32, pin_memory=False, packed=False)
    i8_pinned = bf16_late23.to_int8_copy(group_size=32, pin_memory=True, packed=False)
    i8_packed = bf16_late23.to_int8_copy(group_size=32, pin_memory=True, packed=True)

    # Audit 1: Fair Timing + Hook / Probe Overhead (100% fresh FLOPs matched across first 4 rows)
    nat_uninst, med_uninst_den, med_uninst_tot = _median_run(
        lambda: run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=s1, height=h, width=w,
            num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1, uninstrumented=True,
        ),
        repeats,
    )
    nat_img = nat_uninst["image"]
    clean_cuda(dev)

    _, med_hook_den, med_hook_tot = _median_run(
        lambda: run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=s1, height=h, width=w,
            num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1, uninstrumented=False,
        ),
        repeats,
    )
    clean_cuda(dev)

    probe_only_cfg = OnlineSelectorConfig(
        model="flux2",
        mode="cross",
        probe_step=FLUX2_PROBE_STEP,
        probe_layers=FLUX2_PROBE_LAYERS,
        pool_stride=4,
        tau_reuse=-1.0,
        tau_fallback=-1.0,
        qwen_fallback_mode="fresh",
    )

    def _run_gpu_probe_only():
        obs = make_gpu_observer(probe_only_cfg, [sk_bank], k_refs, dev)
        return run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=s1, height=h, width=w,
            num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
            online_observer=obs, cross_bank=i8_packed,
        )

    gpu_pr_res, med_gpu_pr_den, med_gpu_pr_tot = _median_run(_run_gpu_probe_only, repeats)
    clean_cuda(dev)

    cpu_pr_res, med_cpu_pr_den, med_cpu_pr_tot = _median_run(
        lambda: run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=s1, height=h, width=w,
            num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
            drift_reference_bank=bf16_full_bank, drift_probe_steps=(0, 1),
        ),
        repeats,
    )
    clean_cuda(dev)

    pls_all = build_selective_flux2_plans(hashes, list(range(k_refs)), reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
    res_bf16, med_res_den, med_res_tot = _median_run(
        lambda: run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=s1, height=h, width=w,
            num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
            plans=pls_all, supply_mode="resident", cross_bank=bf16_late23,
        ),
        repeats,
    )
    clean_cuda(dev)
    res_preload_s = float(res_bf16["timings"].get("resident_preload_s", 0.0))

    audit1_rows = [
        {
            "model": "flux2-klein-4b",
            "resolution": int(resolution),
            "arm": "Native-Uninstrumented",
            "denoise_s": round(med_uninst_den, 4),
            "total_request_s": round(med_uninst_tot, 4),
            "resident_preload_s": 0.0,
            "total_with_preload_s": round(med_uninst_tot, 4),
            "overhead_vs_uninst_ms": 0.0,
            "probe_breakdown_ms": None,
        },
        {
            "model": "flux2-klein-4b",
            "resolution": int(resolution),
            "arm": "Native-Hooked",
            "denoise_s": round(med_hook_den, 4),
            "total_request_s": round(med_hook_tot, 4),
            "resident_preload_s": 0.0,
            "total_with_preload_s": round(med_hook_tot, 4),
            "overhead_vs_uninst_ms": round(1000.0 * (med_hook_den - med_uninst_den), 2),
            "probe_breakdown_ms": None,
        },
        {
            "model": "flux2-klein-4b",
            "resolution": int(resolution),
            "arm": "Online-GPUProbe",
            "denoise_s": round(med_gpu_pr_den, 4),
            "total_request_s": round(med_gpu_pr_tot, 4),
            "resident_preload_s": 0.0,
            "total_with_preload_s": round(med_gpu_pr_tot, 4),
            "overhead_vs_uninst_ms": round(1000.0 * (med_gpu_pr_den - med_uninst_den), 2),
            "probe_breakdown_ms": gpu_pr_res["online_decision"],
        },
        {
            "model": "flux2-klein-4b",
            "resolution": int(resolution),
            "arm": "Old-CPUProbe",
            "denoise_s": round(med_cpu_pr_den, 4),
            "total_request_s": round(med_cpu_pr_tot, 4),
            "resident_preload_s": 0.0,
            "total_with_preload_s": round(med_cpu_pr_tot, 4),
            "overhead_vs_uninst_ms": round(1000.0 * (med_cpu_pr_den - med_uninst_den), 2),
            "probe_breakdown_ms": {"n_drift_records": len(cpu_pr_res.get("drift_records", []))},
        },
        {
            "model": "flux2-klein-4b",
            "resolution": int(resolution),
            "arm": "Resident-BF16",
            "denoise_s": round(med_res_den, 4),
            "total_request_s": round(med_res_tot, 4),
            "resident_preload_s": round(res_preload_s, 4),
            "total_with_preload_s": round(med_res_tot, 4),
            "denoise_plus_preload_s": round(med_res_den + res_preload_s, 4),
            "overhead_vs_uninst_ms": round(1000.0 * (med_res_den - med_uninst_den), 2),
            "probe_breakdown_ms": None,
        },
    ]

    # Audit 2: INT8 Transfer Variants
    audit2_rows: list[dict[str, Any]] = []
    for arm_lbl, sup_mode, bank_obj, is_packed in (
        ("Async-H2D-BF16", "async_h2d_bf16", bf16_late23, False),
        ("Async-H2D-INT8-Unpacked-Paged", "async_h2d_int8", i8_paged, False),
        ("Async-H2D-INT8-Unpacked-Pinned", "async_h2d_int8", i8_pinned, False),
        ("Async-H2D-INT8-Packed-SingleDMA", "async_h2d_int8", i8_packed, True),
    ):
        last_r, med_den, med_tot = _median_run(
            lambda sm=sup_mode, bk=bank_obj, pk=is_packed: run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=s1, height=h, width=w,
                num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
                plans=pls_all, supply_mode=sm, cross_bank=bk, packed_int8=pk,  # type: ignore[arg-type]
            ),
            repeats,
        )
        qm = compute_image_metrics(nat_img, last_r["image"], lpips_metric=lpips_m, clip_metric=clip_m)
        rp = last_r.get("ring_profile") or {}
        audit2_rows.append(
            {
                "model": "flux2-klein-4b",
                "resolution": int(resolution),
                "arm": arm_lbl,
                "denoise_s": round(med_den, 4),
                "total_request_s": round(med_tot, 4),
                "h2d_mib": round(float(last_r["h2d_bytes"]) / (1024.0**2), 2),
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

    # Audit 3: Single-Pass Online Live vs Static Exact-Match Parity
    live_cfg = default_selector_config("flux2", mode="cross")
    live_obs = make_gpu_observer(live_cfg, [sk_bank], k_refs, dev)
    live_r = run_flux2_request(
        pipe, images=imgs, image_hashes=hashes, prompt=s1, height=h, width=w,
        num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
        supply_mode="async_h2d_int8", cross_bank=i8_packed, packed_int8=True,
        online_observer=live_obs,
    )
    dec = live_r["online_decision"] or {}
    static_reuse = tuple(dec.get("reuse_refs", [])) if dec.get("fallback_mode") == "none" else ()
    static_pls = build_selective_flux2_plans(hashes, static_reuse, reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
    stat_r = run_flux2_request(
        pipe, images=imgs, image_hashes=hashes, prompt=s1, height=h, width=w,
        num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
        plans=static_pls, supply_mode="async_h2d_int8", cross_bank=i8_packed, packed_int8=True,
    )
    par_qm = compute_image_metrics(live_r["image"], stat_r["image"], lpips_metric=lpips_m)
    audit3_row = {
        "model": "flux2-klein-4b",
        "resolution": int(resolution),
        "case_id": str(case["id"]),
        "reuse_refs": list(static_reuse),
        "fresh_refs": list(dec.get("fresh_refs", list(range(k_refs)))),
        "fallback_mode": dec.get("fallback_mode", "full_fresh"),
        "total_probe_ms": round(float(dec.get("total_probe_ms", 0.0)), 3),
        "psnr_live_vs_static": round(float(par_qm["psnr"]), 3),
        "lpips_live_vs_static": None if par_qm["lpips"] is None else round(float(par_qm["lpips"]), 5),
        "exact_rgb_match": bool(par_qm["exact_rgb_match"]),
        "passed": bool(par_qm["exact_rgb_match"] or float(par_qm["psnr"]) >= 50.0),
    }

    bf16_full_bank.clear()
    bf16_late23.clear()
    i8_paged.clear()
    i8_pinned.clear()
    i8_packed.clear()
    sk_bank.clear()
    clean_cuda(dev)
    return {"audit1_fair_timing": audit1_rows, "audit2_int8_transfer": audit2_rows, "audit3_online_parity": audit3_row}


def _audit_qwen(
    rt: PerRefQwenSCARuntime,
    case: dict[str, Any],
    *,
    repeats: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> dict[str, Any]:
    imgs, hashes, _, _ = resize_case_images(case, resolution=rt.height)
    p1 = str(case["p1_prompt"])
    s1 = str(case["s1_prompt"])
    k_refs = len(imgs)

    warmup_qwen_runtime(rt, case)

    fe = QwenZeroDriftFrontendCache()
    probe_calls = set(QWEN_LATE50_CALLS) | {0, 1, 8, 9}
    _, bf16_bank, cap_stats = rt.generate(
        imgs,
        p1,
        image_hashes=hashes,
        schedule=build_qwen_schedule("Native", k_refs),
        capture_cross_calls=probe_calls,
        capture_dtype="bf16",
        frontend_cache=fe,
        use_c1_cache=True,
        use_c2_vit_cache=True,
        populate_frontend_cache=True,
        seed=0,
        capture_sketch_step=QWEN_PROBE_STEP,
        capture_sketch_layers=QWEN_PROBE_LAYERS,
    )
    sk_bank = cap_stats["sketch_bank"]
    assert bf16_bank is not None and sk_bank is not None

    late50_bf16 = bf16_bank.__class__(
        payload_dtype="bf16",
        pin_memory=True,
        group_sizes=bf16_bank.group_sizes,
        n_layers=bf16_bank.n_layers,
        capture_calls=QWEN_LATE50_CALLS,
        entries={k: v for k, v in bf16_bank.entries.items() if k[0] in set(QWEN_LATE50_CALLS)},
    )
    i8_paged = late50_bf16.to_int8_copy(group_size=32, pin_memory=False, packed=False)
    i8_pinned = late50_bf16.to_int8_copy(group_size=32, pin_memory=True, packed=False)
    i8_packed = late50_bf16.to_int8_copy(group_size=32, pin_memory=True, packed=True)

    nat_sched = build_qwen_schedule("Native", k_refs)
    nat_img, _, nat_uninst_st = rt.generate(
        imgs, s1, image_hashes=hashes, schedule=nat_sched,
        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=1, uninstrumented=True,
    )
    assert nat_img is not None
    med_uninst_den = float(nat_uninst_st["timings"]["denoise_s"])
    med_uninst_tot = float(nat_uninst_st["timings"]["total_request_s"])
    clean_cuda(dev)

    _, _, hook_st = rt.generate(
        imgs, s1, image_hashes=hashes, schedule=nat_sched,
        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=1, uninstrumented=False,
    )
    clean_cuda(dev)

    probe_only_cfg = OnlineSelectorConfig(
        model="qwen",
        mode="cross",
        probe_step=QWEN_PROBE_STEP,
        probe_layers=QWEN_PROBE_LAYERS,
        pool_stride=4,
        tau_reuse=-1.0,
        tau_fallback=-1.0,
        qwen_fallback_mode="fresh",
    )
    obs = make_gpu_observer(probe_only_cfg, [sk_bank], k_refs, dev)
    _, _, gpu_pr_st = rt.generate(
        imgs, s1, image_hashes=hashes, schedule=nat_sched,
        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
        online_observer=obs, cross_bank=i8_packed,
    )
    clean_cuda(dev)

    _, _, cpu_pr_st = rt.generate(
        imgs, s1, image_hashes=hashes, schedule=nat_sched,
        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
        drift_reference_bank=bf16_bank, drift_probe_steps=(0, 4),
    )
    clean_cuda(dev)

    late50_sched = build_qwen_schedule("Cross-SameStep-Late50", k_refs)
    _, _, res_st = rt.generate(
        imgs, s1, image_hashes=hashes, schedule=late50_sched,
        supply_mode="resident", cross_bank=late50_bf16,
        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
    )
    clean_cuda(dev)

    res_preload_s = float(res_st["timings"].get("resident_preload_s", 0.0))
    audit1_rows = [
        {
            "model": "qwen-2509",
            "resolution": rt.height,
            "arm": "Native-Uninstrumented",
            "denoise_s": round(med_uninst_den, 4),
            "total_request_s": round(med_uninst_tot, 4),
            "resident_preload_s": 0.0,
            "total_with_preload_s": round(med_uninst_tot, 4),
            "overhead_vs_uninst_ms": 0.0,
            "probe_breakdown_ms": None,
        },
        {
            "model": "qwen-2509",
            "resolution": rt.height,
            "arm": "Native-Hooked",
            "denoise_s": round(float(hook_st["timings"]["denoise_s"]), 4),
            "total_request_s": round(float(hook_st["timings"]["total_request_s"]), 4),
            "resident_preload_s": 0.0,
            "total_with_preload_s": round(float(hook_st["timings"]["total_request_s"]), 4),
            "overhead_vs_uninst_ms": round(1000.0 * (float(hook_st["timings"]["denoise_s"]) - med_uninst_den), 2),
            "probe_breakdown_ms": None,
        },
        {
            "model": "qwen-2509",
            "resolution": rt.height,
            "arm": "Online-GPUProbe",
            "denoise_s": round(float(gpu_pr_st["timings"]["denoise_s"]), 4),
            "total_request_s": round(float(gpu_pr_st["timings"]["total_request_s"]), 4),
            "resident_preload_s": 0.0,
            "total_with_preload_s": round(float(gpu_pr_st["timings"]["total_request_s"]), 4),
            "overhead_vs_uninst_ms": round(1000.0 * (float(gpu_pr_st["timings"]["denoise_s"]) - med_uninst_den), 2),
            "probe_breakdown_ms": gpu_pr_st["online_decision"],
        },
        {
            "model": "qwen-2509",
            "resolution": rt.height,
            "arm": "Old-CPUProbe",
            "denoise_s": round(float(cpu_pr_st["timings"]["denoise_s"]), 4),
            "total_request_s": round(float(cpu_pr_st["timings"]["total_request_s"]), 4),
            "resident_preload_s": 0.0,
            "total_with_preload_s": round(float(cpu_pr_st["timings"]["total_request_s"]), 4),
            "overhead_vs_uninst_ms": round(1000.0 * (float(cpu_pr_st["timings"]["denoise_s"]) - med_uninst_den), 2),
            "probe_breakdown_ms": {"n_drift_records": len(cpu_pr_st.get("drift_records", []))},
        },
        {
            "model": "qwen-2509",
            "resolution": rt.height,
            "arm": "Resident-BF16",
            "denoise_s": round(float(res_st["timings"]["denoise_s"]), 4),
            "total_request_s": round(float(res_st["timings"]["total_request_s"]), 4),
            "resident_preload_s": round(res_preload_s, 4),
            "total_with_preload_s": round(float(res_st["timings"]["total_request_s"]), 4),
            "denoise_plus_preload_s": round(float(res_st["timings"]["denoise_s"]) + res_preload_s, 4),
            "overhead_vs_uninst_ms": round(1000.0 * (float(res_st["timings"]["denoise_s"]) - med_uninst_den), 2),
            "probe_breakdown_ms": {"resident_mode": res_st.get("resident_mode")},
        },
    ]

    audit2_rows: list[dict[str, Any]] = []
    for arm_lbl, sup_mode, bk_obj, is_packed in (
        ("Async-H2D-BF16", "async_h2d_bf16", late50_bf16, False),
        ("Async-H2D-INT8-Unpacked-Paged", "async_h2d_int8", i8_paged, False),
        ("Async-H2D-INT8-Unpacked-Pinned", "async_h2d_int8", i8_pinned, False),
        ("Async-H2D-INT8-Packed-SingleDMA", "async_h2d_int8", i8_packed, True),
    ):
        cand_img, _, st_i = rt.generate(
            imgs,
            s1,
            image_hashes=hashes,
            schedule=late50_sched,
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
                "model": "qwen-2509",
                "resolution": rt.height,
                "arm": arm_lbl,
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

    live_cfg = default_selector_config("qwen", mode="cross")
    live_obs = make_gpu_observer(live_cfg, [sk_bank], k_refs, dev)
    live_img, _, live_st = rt.generate(
        imgs,
        s1,
        image_hashes=hashes,
        schedule=nat_sched,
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
        static_sched = build_selective_qwen_schedule("Static-ExactMatch", k_refs, dec.get("reuse_refs", []), mode="cross", start_step=15)
    elif dec.get("fallback_mode") == "late25":
        static_sched = build_qwen_schedule("Cross-SameStep-Late25", k_refs)
    else:
        static_sched = nat_sched
    stat_img, _, _ = rt.generate(
        imgs,
        s1,
        image_hashes=hashes,
        schedule=static_sched,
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
        "model": "qwen-2509",
        "resolution": rt.height,
        "case_id": str(case["id"]),
        "reuse_refs": list(dec.get("reuse_refs", [])),
        "fresh_refs": list(dec.get("fresh_refs", [])),
        "fallback_mode": dec.get("fallback_mode", "full_fresh"),
        "total_probe_ms": round(float(dec.get("total_probe_ms", 0.0)), 3),
        "psnr_live_vs_static": round(float(par_qm["psnr"]), 3),
        "lpips_live_vs_static": None if par_qm["lpips"] is None else round(float(par_qm["lpips"]), 5),
        "exact_rgb_match": bool(par_qm["exact_rgb_match"]),
        "passed": bool(par_qm["exact_rgb_match"] or float(par_qm["psnr"]) >= 50.0),
    }

    bf16_bank.clear()
    late50_bf16.clear()
    i8_paged.clear()
    i8_pinned.clear()
    i8_packed.clear()
    sk_bank.clear()
    clean_cuda(dev)
    return {"audit1_fair_timing": audit1_rows, "audit2_int8_transfer": audit2_rows, "audit3_online_parity": audit3_row}


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    skip_qwen = bool(cfg.get("skip_qwen", False))
    skip_flux2 = bool(cfg.get("skip_flux2", False))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        flux2_override=cfg.get("flux2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    if skip_qwen and skip_flux2:
        return skipped_by_flag_result("H0", "Both Qwen and FLUX.2 disabled by skip flags", out_dir, env_info)

    flux2_path = None if skip_flux2 else find_flux2_model(cfg.get("flux2_model"))
    qwen_path = None if skip_qwen else find_qwen_model(cfg.get("qwen_model"))
    if flux2_path is None and qwen_path is None:
        return skipped_shard_result("H0", "Neither FLUX.2-klein-4B nor Qwen-Image-Edit found", out_dir, env_info)

    dev6 = {c["id"]: c for c in load_multiref_bundle("multiref_dev6")["cases"]}
    sample_case = dev6.get("dev_mo2", next(iter(dev6.values())))
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    audit1_all: list[dict[str, Any]] = []
    audit2_all: list[dict[str, Any]] = []
    audit3_all: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        repeats = 1 if mode == "smoke" else 2

        if flux2_path is not None:
            pipe_f, load_f = load_flux2_pipeline(str(flux2_path), device=lease.torch_device)
            res_list = [512] if mode == "smoke" else [512, 1024]
            for r_sz in res_list:
                out_f = _audit_flux2(
                    pipe_f, sample_case, resolution=r_sz, repeats=repeats, lpips_m=lpips_m, clip_m=clip_m, dev=dev
                )
                audit1_all.extend(out_f["audit1_fair_timing"])
                audit2_all.extend(out_f["audit2_int8_transfer"])
                audit3_all.append(out_f["audit3_online_parity"])
            del pipe_f
            clean_cuda(dev)
        else:
            load_f = {"skipped": True}

        if qwen_path is not None:
            pipe_q, load_q = load_qwen_pipeline(str(qwen_path), device=lease.torch_device)
            rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            out_q = _audit_qwen(rt_q, sample_case, repeats=1, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            audit1_all.extend(out_q["audit1_fair_timing"])
            audit2_all.extend(out_q["audit2_int8_transfer"])
            audit3_all.append(out_q["audit3_online_parity"])
            del pipe_q, rt_q
            clean_cuda(dev)
        else:
            load_q = {"skipped": True}

    wall_s = time.perf_counter() - t0
    payload = {
        "shard": "H0",
        "status": "ok",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "env": env_info,
        "flux2_load": load_f,
        "qwen_load": load_q,
        "audit1_fair_timing": audit1_all,
        "audit2_int8_transfer": audit2_all,
        "audit3_online_parity": audit3_all,
    }

    lines = [
        "# H0: Fair Timing Audit, Packed Single-DMA INT8 & Online Parity",
        "",
        f"- **Mode**: `{mode}` | **GPU**: `{gpu_idx}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "## Audit 1: Uninstrumented Baseline & Probe Overhead",
        "",
        "| Model | Res | Arm | Denoise(s) | Total(s) | Preload(s) | Overhead vs Uninst(ms) |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in audit1_all:
        lines.append(
            f"| {r['model']} | {r['resolution']} | {r['arm']} | {r['denoise_s']:.4f} | "
            f"{r['total_request_s']:.4f} | {r['resident_preload_s']:.4f} | {r['overhead_vs_uninst_ms']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Audit 2: INT8 Transfer Variants (Single-DMA Packed vs Unpacked Pinned vs Paged)",
            "",
            "| Model | Res | Arm | Denoise(s) | Total(s) | H2D(MiB) | DMAs | Fallbacks | CPU Stage(ms) | Launch(ms) | Wait(ms) | LPIPS |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in audit2_all:
        lp = "-" if r["lpips_to_native"] is None else f"{r['lpips_to_native']:.4f}"
        lines.append(
            f"| {r['model']} | {r['resolution']} | {r['arm']} | {r['denoise_s']:.4f} | {r['total_request_s']:.4f} | "
            f"{r['h2d_mib']:.2f} | {r['n_dma_calls']} | {r['n_cpu_stage_fallbacks']} | {r['cpu_stage_ms']:.2f} | "
            f"{r['dma_launch_ms']:.2f} | {r['wait_event_ms']:.2f} | {lp} |"
        )
    lines.extend(
        [
            "",
            "## Audit 3: Single-Pass Live vs Static Schedule Exact-Match Parity",
            "",
            "| Model | Res | Reuse Refs | Fallback | Probe(ms) | PSNR Live vs Static | Exact RGB Match | Passed |",
            "|---|---:|---|---|---:|---:|---|---|",
        ]
    )
    for r in audit3_all:
        lines.append(
            f"| {r['model']} | {r['resolution']} | {r['reuse_refs']} | {r['fallback_mode']} | "
            f"{r['total_probe_ms']:.2f} | {r['psnr_live_vs_static']:.3f} | {r['exact_rgb_match']} | {r['passed']} |"
        )

    write_shard_outputs(out_dir, payload, "\n".join(lines))
    return payload
