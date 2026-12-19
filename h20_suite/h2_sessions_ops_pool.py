# SPDX-License-Identifier: Apache-2.0
"""Shard H2: R=5 unified S1/S2/S3/S4 multi-round sessions (with 1024^2) and R=10 CleanAnchorPool ablation."""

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
from .metrics import OfflineClipImageMetric, OfflineLpipsMetric, compute_full_quality_metrics
from .online_selector import CleanAnchorPool, GpuSketchBank, OnlineSelectorConfig
from .qwen_runtime import (
    PerRefQwenSCARuntime,
    QwenZeroDriftFrontendCache,
    build_qwen_schedule,
    build_qwen_swap_schedule,
    load_qwen_pipeline,
)
from .v2_helpers import (
    FLUX2_PROBE_LAYERS,
    FLUX2_PROBE_STEP,
    FLUX2_REUSE_STEPS,
    FLUX2_SAFE_REUSE_STEPS,
    QWEN_LATE50_CALLS,
    QWEN_PROBE_LAYERS,
    QWEN_PROBE_STEP,
    build_selective_flux2_plans,
    make_gpu_observer,
    remap_kv_bank_refs,
    remap_sketch_bank_refs,
    resize_case_images,
    warmup_flux2_pipeline,
    warmup_qwen_runtime,
)


def _pick_diverse_val_cases(cases: list[dict[str, Any]], max_n: int) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for pred in (
        lambda c: int(c["reference_count"]) == 2,
        lambda c: int(c["reference_count"]) >= 3,
        lambda c: str(c.get("task_type", "")).startswith("scene"),
    ):
        for c in cases:
            if c["id"] not in seen_ids and pred(c):
                chosen.append(c)
                seen_ids.add(c["id"])
                break
            if len(chosen) >= max_n:
                return chosen[:max_n]
    for c in cases:
        if len(chosen) >= max_n:
            break
        if c["id"] not in seen_ids:
            chosen.append(c)
            seen_ids.add(c["id"])
    return chosen[:max_n]


def _synthesize_r10_prompts(case: dict[str, Any], n_rounds: int) -> list[str]:
    base5 = synthesize_r5_prompts(case)
    shifts = [
        "Place the references together in a warm golden-hour courtyard with soft shadows.",
        "Move the composition into a rainy neon-lit night street with cool blue reflections.",
        "Render the scene amidst crisp winter snowfall with soft diffused overcast light.",
        "Transform the backdrop into a sunlit alpine meadow under clear midday sky.",
        "Recast the scene with dramatic warm candlelight chiaroscuro in a wooden library.",
    ]
    all_p = [*base5, *shifts]
    return [all_p[i % len(all_p)] for i in range(n_rounds)]


def _compute_break_even(arm_times: list[float], nat_times: list[float]) -> int | None:
    cum_a = 0.0
    cum_n = 0.0
    for r, (ta, tn) in enumerate(zip(arm_times, nat_times)):
        cum_a += float(ta)
        cum_n += float(tn)
        if r >= 1 and cum_a <= cum_n * 1.005:
            return int(r)
    return None


def _run_s12_session_flux2(
    pipe: Any,
    case: dict[str, Any],
    *,
    resolution: int,
    n_rounds: int,
    cross_cfg: OnlineSelectorConfig,
    within_cfg: OnlineSelectorConfig,
    arms: list[str],
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    imgs, hashes, h, w = resize_case_images(case, resolution=resolution)
    k_refs = len(imgs)
    prompts = synthesize_r5_prompts(case)[:n_rounds]

    # Native baseline across r=0..n_rounds-1
    nat_imgs: list[Any] = []
    nat_times: list[float] = []
    nat_clips_t: list[float | None] = []
    nat_ref_sims: list[list[float] | None] = []
    for r_idx, pr in enumerate(prompts):
        nr = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
            num_inference_steps=4, seed=r_idx, use_c1_cache=False, uninstrumented=True,
        )
        nat_imgs.append(nr["image"])
        nat_times.append(float(nr["timings"]["total_request_s"]))
        nat_clips_t.append(clip_m.text_image_sim(nr["image"], pr) if clip_m.available else None)
        nat_ref_sims.append(clip_m.per_ref_subject_sims(nr["image"], imgs) if clip_m.available else None)
        clean_cuda(dev)

    # Round-0 capture anchor for cross arms (r=0)
    c1_cross = Flux2C1Cache()
    r0_cap = run_flux2_request(
        pipe, images=imgs, image_hashes=hashes, prompt=prompts[0], height=h, width=w,
        num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1_cross,
        capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
        capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
    )
    bank0 = r0_cap["capture_bank"]
    sk0 = r0_cap["sketch_bank"]
    r0_cap_t = float(r0_cap["timings"]["total_request_s"])
    assert bank0 is not None and sk0 is not None
    bank_mib = float(bank0.nbytes) / (1024.0**2)
    clean_cuda(dev)

    rows: list[dict[str, Any]] = []
    cum_nat = float(sum(nat_times))

    for arm in arms:
        arm_times: list[float] = []
        lps: list[float] = []
        d_clipt: list[float] = []
        d_clipi: list[float] = []
        fb_cnt = 0

        if arm == "Native":
            rows.append(
                {
                    "model": "flux2-klein-4b",
                    "case_id": case["id"],
                    "resolution": resolution,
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

        if arm == "Strong-Within-PerRef":
            for r_idx, pr in enumerate(prompts):
                w_sk = GpuSketchBank(probe_step=0, probe_layers=within_cfg.probe_layers, pool_stride=within_cfg.pool_stride, n_refs=k_refs)
                obs_w = make_gpu_observer(within_cfg, [w_sk], k_refs, dev)
                res = run_flux2_request(
                    pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                    num_inference_steps=4, seed=r_idx, supply_mode="native",
                    capture_sketch_step=0, capture_sketch_layers=within_cfg.probe_layers,
                    capture_within_step=within_cfg.within_anchor_step, online_observer=obs_w,
                )
                arm_times.append(float(res["timings"]["total_request_s"]))
                dec = res.get("online_decision") or {}
                if dec.get("fallback_mode") in ("late25", "full_fresh"):
                    fb_cnt += 1
                qm = compute_full_quality_metrics(
                    nat_imgs[r_idx], res["image"], prompt=pr, ref_images=imgs,
                    lpips_metric=lpips_m, clip_metric=clip_m,
                    cached_native_clip_t=nat_clips_t[r_idx], cached_native_ref_sims=nat_ref_sims[r_idx],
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
                    pls = build_selective_flux2_plans(hashes, list(range(k_refs)), reuse_steps=FLUX2_SAFE_REUSE_STEPS, mode="cross")
                    res = run_flux2_request(
                        pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                        num_inference_steps=4, seed=r_idx, use_c1_cache=True, c1_cache=c1_cross,
                        plans=pls, supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                    )
                elif arm == "Cross-WholeBundle":
                    pls = build_selective_flux2_plans(hashes, list(range(k_refs)), reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
                    res = run_flux2_request(
                        pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                        num_inference_steps=4, seed=r_idx, use_c1_cache=True, c1_cache=c1_cross,
                        plans=pls, supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                    )
                elif arm == "Online-PerRef-Sync":
                    obs_s = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
                    res = run_flux2_request(
                        pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                        num_inference_steps=4, seed=r_idx, use_c1_cache=True, c1_cache=c1_cross,
                        supply_mode="sync_h2d_bf16", cross_bank=bank0, online_observer=obs_s,
                    )
                else:  # Online-PerRef-Async-Packed
                    obs_a = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
                    res = run_flux2_request(
                        pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                        num_inference_steps=4, seed=r_idx, use_c1_cache=True, c1_cache=c1_cross,
                        supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True, online_observer=obs_a,
                    )
                arm_times.append(float(res["timings"]["total_request_s"]))
                dec = res.get("online_decision") or {}
                if dec.get("fallback_mode") in ("late25", "full_fresh"):
                    fb_cnt += 1
                qm = compute_full_quality_metrics(
                    nat_imgs[r_idx], res["image"], prompt=pr, ref_images=imgs,
                    lpips_metric=lpips_m, clip_metric=clip_m,
                    cached_native_clip_t=nat_clips_t[r_idx], cached_native_ref_sims=nat_ref_sims[r_idx],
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
                "model": "flux2-klein-4b",
                "case_id": case["id"],
                "resolution": resolution,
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


def _run_s12_session_qwen(
    rt: PerRefQwenSCARuntime,
    case: dict[str, Any],
    *,
    n_rounds: int,
    cross_cfg: OnlineSelectorConfig,
    within_cfg: OnlineSelectorConfig,
    arms: list[str],
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    imgs, hashes, _, _ = resize_case_images(case, resolution=rt.height)
    k_refs = len(imgs)
    prompts = synthesize_r5_prompts(case)[:n_rounds]
    nat_sched = build_qwen_schedule("Native", k_refs)

    nat_imgs: list[Any] = []
    nat_times: list[float] = []
    nat_clips_t: list[float | None] = []
    nat_ref_sims: list[list[float] | None] = []
    for r_idx, pr in enumerate(prompts):
        im_n, _, st_n = rt.generate(imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=r_idx, uninstrumented=True)
        assert im_n is not None
        nat_imgs.append(im_n)
        nat_times.append(float(st_n["timings"]["total_request_s"]))
        nat_clips_t.append(clip_m.text_image_sim(im_n, pr) if clip_m.available else None)
        nat_ref_sims.append(clip_m.per_ref_subject_sims(im_n, imgs) if clip_m.available else None)
        clean_cuda(dev)

    fe = QwenZeroDriftFrontendCache()
    _, bank0, r0_st = rt.generate(
        imgs, prompts[0], image_hashes=hashes, schedule=nat_sched,
        capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
        seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
    )
    sk0 = r0_st["sketch_bank"]
    r0_cap_t = float(r0_st["timings"]["total_request_s"])
    assert bank0 is not None and sk0 is not None
    bank_mib = float(bank0.nbytes) / (1024.0**2)
    clean_cuda(dev)

    rows: list[dict[str, Any]] = []
    cum_nat = float(sum(nat_times))

    for arm in arms:
        arm_times: list[float] = []
        lps: list[float] = []
        d_clipt: list[float] = []
        d_clipi: list[float] = []
        fb_cnt = 0

        if arm == "Native":
            rows.append(
                {
                    "model": "qwen-2509",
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

        if arm == "Strong-Within-PerRef":
            for r_idx, pr in enumerate(prompts):
                w_sk = GpuSketchBank(probe_step=0, probe_layers=within_cfg.probe_layers, pool_stride=within_cfg.pool_stride, n_refs=k_refs)
                obs_w = make_gpu_observer(within_cfg, [w_sk], k_refs, dev)
                im, _, st = rt.generate(
                    imgs, pr, image_hashes=hashes, schedule=nat_sched, supply_mode="native",
                    capture_sketch_step=0, capture_sketch_layers=within_cfg.probe_layers, online_observer=obs_w, seed=r_idx,
                )
                assert im is not None
                arm_times.append(float(st["timings"]["total_request_s"]))
                dec = st.get("online_decision") or {}
                if dec.get("fallback_mode") in ("late25", "full_fresh"):
                    fb_cnt += 1
                qm = compute_full_quality_metrics(
                    nat_imgs[r_idx], im, prompt=pr, ref_images=imgs,
                    lpips_metric=lpips_m, clip_metric=clip_m,
                    cached_native_clip_t=nat_clips_t[r_idx], cached_native_ref_sims=nat_ref_sims[r_idx],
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
                        imgs, pr, image_hashes=hashes, schedule=build_qwen_schedule("Cross-SameStep-Late25", k_refs),
                        supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=r_idx,
                    )
                elif arm == "Cross-WholeBundle":
                    im, _, st = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=build_qwen_schedule("Cross-SameStep-Late50", k_refs),
                        supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=r_idx,
                    )
                elif arm == "Online-PerRef-Sync":
                    obs_s = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
                    im, _, st = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched,
                        supply_mode="sync_h2d_bf16", cross_bank=bank0,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                        online_observer=obs_s, seed=r_idx,
                    )
                else:  # Online-PerRef-Async-Packed
                    obs_a = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
                    im, _, st = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched,
                        supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                        online_observer=obs_a, seed=r_idx,
                    )
                assert im is not None
                arm_times.append(float(st["timings"]["total_request_s"]))
                dec = st.get("online_decision") or {}
                if dec.get("fallback_mode") in ("late25", "full_fresh"):
                    fb_cnt += 1
                qm = compute_full_quality_metrics(
                    nat_imgs[r_idx], im, prompt=pr, ref_images=imgs,
                    lpips_metric=lpips_m, clip_metric=clip_m,
                    cached_native_clip_t=nat_clips_t[r_idx], cached_native_ref_sims=nat_ref_sims[r_idx],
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
                "model": "qwen-2509",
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


def _run_s3_s4_flux2(
    pipe: Any,
    wf: dict[str, Any],
    cross_cfg: OnlineSelectorConfig,
    *,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    swap_rows: list[dict[str, Any]] = []
    dyn_rows: list[dict[str, Any]] = []
    swaps = wf["swap_pairs"][:1] if mode == "smoke" else wf["swap_pairs"]

    for sp in swaps:
        k_refs = int(sp["k"])
        base_nodes = [sp["A"], sp["B"]] + ([sp["C"]] if k_refs == 3 else [])
        base_imgs = [n["variants"]["512"]["image"] for n in base_nodes]
        base_hashes = [n["variants"]["512"]["rgb_sha"] for n in base_nodes]
        c1_s = Flux2C1Cache()
        cap0 = run_flux2_request(
            pipe, images=base_imgs, image_hashes=base_hashes, prompt=str(sp["prompt_round1"]),
            height=512, width=512, num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1_s,
            capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
            capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
        )
        bank0 = cap0["capture_bank"]
        sk0 = cap0["sketch_bank"]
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

            nat = run_flux2_request(
                pipe, images=sw_imgs, image_hashes=sw_hashes, prompt=prompt_s,
                height=512, width=512, num_inference_steps=4, seed=1, use_c1_cache=False, uninstrumented=True,
            )
            nat_tot = float(nat["timings"]["total_request_s"])
            clip_old_nat = clip_m(nat["image"], old_img) if clip_m.available else None
            clip_new_nat = clip_m(nat["image"], new_img) if clip_m.available else None

            unchanged = [k for k in range(k_refs) if k != sw_idx]
            unchanged_map = {k: k for k in unchanged}
            bank_swap = remap_kv_bank_refs(bank0, unchanged_map)
            sk_swap = remap_sketch_bank_refs(sk0, unchanged_map)
            pls_wb = build_selective_flux2_plans(sw_hashes, unchanged, reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
            wb = run_flux2_request(
                pipe, images=sw_imgs, image_hashes=sw_hashes, prompt=prompt_s,
                height=512, width=512, num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1_s,
                plans=pls_wb, supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
            )
            obs_on = make_gpu_observer(cross_cfg, [sk_swap], k_refs, dev)
            on = run_flux2_request(
                pipe, images=sw_imgs, image_hashes=sw_hashes, prompt=prompt_s,
                height=512, width=512, num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1_s,
                supply_mode="async_h2d_int8", cross_bank=bank_swap, packed_int8=True, online_observer=obs_on,
            )
            bank_swap.clear()
            sk_swap.clear()
            for arm_lbl, rr, r_refs, fb in (
                ("Cross-WholeBundle", wb, unchanged, "none"),
                ("Online-PerRef-Async-Packed", on, list((on["online_decision"] or {}).get("reuse_refs", [])), str((on["online_decision"] or {}).get("fallback_mode", "full_fresh"))),
            ):
                qm = compute_full_quality_metrics(nat["image"], rr["image"], prompt=prompt_s, ref_images=sw_imgs, lpips_metric=lpips_m, clip_metric=clip_m)
                c_old = clip_m(rr["image"], old_img) if clip_m.available else None
                c_new = clip_m(rr["image"], new_img) if clip_m.available else None
                swap_rows.append(
                    {
                        "model": "flux2-klein-4b",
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
                        "e2e_speedup": round(nat_tot / max(1e-6, float(rr["timings"]["total_request_s"])), 3),
                    }
                )
            clean_cuda(dev)
        bank0.clear()
        sk0.clear()
        clean_cuda(dev)

    # S4 Dynamic Add-Ref (AB -> ABC) & Drop-Ref (ABC -> AC)
    swap3 = next(sp for sp in wf["swap_pairs"] if int(sp["k"]) == 3)
    imgs_abc = [swap3[k]["variants"]["512"]["image"] for k in ("A", "B", "C")]
    shas_abc = [swap3[k]["variants"]["512"]["rgb_sha"] for k in ("A", "B", "C")]
    imgs_ab, shas_ab = imgs_abc[:2], shas_abc[:2]
    imgs_ac, shas_ac = [imgs_abc[0], imgs_abc[2]], [shas_abc[0], shas_abc[2]]

    c1_d = Flux2C1Cache()
    cap_ab = run_flux2_request(
        pipe, images=imgs_ab, image_hashes=shas_ab, prompt=str(swap3["prompt_round1"]),
        height=512, width=512, num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1_d,
        capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
        capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
    )
    bank_ab, sk_ab = cap_ab["capture_bank"], cap_ab["sketch_bank"]
    assert bank_ab is not None and sk_ab is not None
    nat_abc = run_flux2_request(
        pipe, images=imgs_abc, image_hashes=shas_abc, prompt=str(swap3["prompt_round2"]),
        height=512, width=512, num_inference_steps=4, seed=1, use_c1_cache=False, uninstrumented=True,
    )
    pls_add = build_selective_flux2_plans(shas_abc, (0, 1), reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
    wb_add = run_flux2_request(
        pipe, images=imgs_abc, image_hashes=shas_abc, prompt=str(swap3["prompt_round2"]),
        height=512, width=512, num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1_d,
        plans=pls_add, supply_mode="async_h2d_int8", cross_bank=bank_ab, packed_int8=True,
    )
    obs_add = make_gpu_observer(cross_cfg, [sk_ab], 3, dev)
    on_add = run_flux2_request(
        pipe, images=imgs_abc, image_hashes=shas_abc, prompt=str(swap3["prompt_round2"]),
        height=512, width=512, num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1_d,
        supply_mode="async_h2d_int8", cross_bank=bank_ab, packed_int8=True, online_observer=obs_add,
    )
    nat_abc_t = float(nat_abc["timings"]["total_request_s"])
    for arm_lbl, rr, r_refs, fb in (
        ("Cross-WholeBundle", wb_add, [0, 1], "none"),
        ("Online-PerRef-Async-Packed", on_add, list((on_add["online_decision"] or {}).get("reuse_refs", [])), str((on_add["online_decision"] or {}).get("fallback_mode", "full_fresh"))),
    ):
        qm = compute_full_quality_metrics(nat_abc["image"], rr["image"], prompt=str(swap3["prompt_round2"]), ref_images=imgs_abc, lpips_metric=lpips_m, clip_metric=clip_m)
        dyn_rows.append(
            {
                "model": "flux2-klein-4b",
                "op": "add_ref_AB_to_ABC",
                "arm": arm_lbl,
                "reuse_refs": r_refs if fb == "none" else [],
                "fallback_mode": fb,
                "psnr": round(float(qm["psnr"]), 3),
                "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                "delta_clip_t": qm["delta_clip_t"],
                "ghost_b_dclip": None,
                "e2e_speedup": round(nat_abc_t / max(1e-6, float(rr["timings"]["total_request_s"])), 3),
            }
        )
    bank_ab.clear()
    sk_ab.clear()
    clean_cuda(dev)

    cap_abc = run_flux2_request(
        pipe, images=imgs_abc, image_hashes=shas_abc, prompt=str(swap3["prompt_round1"]),
        height=512, width=512, num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1_d,
        capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
        capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
    )
    bank_abc, sk_abc = cap_abc["capture_bank"], cap_abc["sketch_bank"]
    assert bank_abc is not None and sk_abc is not None
    remap_ac = remap_kv_bank_refs(bank_abc, {0: 0, 2: 1})
    remap_sk = remap_sketch_bank_refs(sk_abc, {0: 0, 2: 1})
    nat_ac = run_flux2_request(
        pipe, images=imgs_ac, image_hashes=shas_ac, prompt=str(swap3["prompt_round2"]),
        height=512, width=512, num_inference_steps=4, seed=1, use_c1_cache=False, uninstrumented=True,
    )
    pls_drop = build_selective_flux2_plans(shas_ac, (0, 1), reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
    wb_drop = run_flux2_request(
        pipe, images=imgs_ac, image_hashes=shas_ac, prompt=str(swap3["prompt_round2"]),
        height=512, width=512, num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1_d,
        plans=pls_drop, supply_mode="async_h2d_int8", cross_bank=remap_ac, packed_int8=True,
    )
    obs_drop = make_gpu_observer(cross_cfg, [remap_sk], 2, dev)
    on_drop = run_flux2_request(
        pipe, images=imgs_ac, image_hashes=shas_ac, prompt=str(swap3["prompt_round2"]),
        height=512, width=512, num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1_d,
        supply_mode="async_h2d_int8", cross_bank=remap_ac, packed_int8=True, online_observer=obs_drop,
    )
    nat_ac_t = float(nat_ac["timings"]["total_request_s"])
    c_b_nat = clip_m(nat_ac["image"], imgs_abc[1]) if clip_m.available else None
    for arm_lbl, rr, r_refs, fb in (
        ("Cross-WholeBundle", wb_drop, [0, 1], "none"),
        ("Online-PerRef-Async-Packed", on_drop, list((on_drop["online_decision"] or {}).get("reuse_refs", [])), str((on_drop["online_decision"] or {}).get("fallback_mode", "full_fresh"))),
    ):
        qm = compute_full_quality_metrics(nat_ac["image"], rr["image"], prompt=str(swap3["prompt_round2"]), ref_images=imgs_ac, lpips_metric=lpips_m, clip_metric=clip_m)
        c_b = clip_m(rr["image"], imgs_abc[1]) if clip_m.available else None
        dyn_rows.append(
            {
                "model": "flux2-klein-4b",
                "op": "drop_ref_ABC_to_AC_remapped",
                "arm": arm_lbl,
                "reuse_refs": r_refs if fb == "none" else [],
                "fallback_mode": fb,
                "psnr": round(float(qm["psnr"]), 3),
                "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                "delta_clip_t": qm["delta_clip_t"],
                "ghost_b_dclip": round(c_b - c_b_nat, 4) if (c_b is not None and c_b_nat is not None) else None,
                "e2e_speedup": round(nat_ac_t / max(1e-6, float(rr["timings"]["total_request_s"])), 3),
            }
        )
    bank_abc.clear()
    remap_ac.clear()
    sk_abc.clear()
    remap_sk.clear()
    clean_cuda(dev)
    return swap_rows, dyn_rows


def _run_s3_s4_qwen(
    rt: PerRefQwenSCARuntime,
    wf: dict[str, Any],
    cross_cfg: OnlineSelectorConfig,
    *,
    mode: str,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    swap_rows: list[dict[str, Any]] = []
    dyn_rows: list[dict[str, Any]] = []
    swaps = wf["swap_pairs"][:1] if mode == "smoke" else wf["swap_pairs"]

    for sp in swaps:
        k_refs = int(sp["k"])
        base_nodes = [sp["A"], sp["B"]] + ([sp["C"]] if k_refs == 3 else [])
        base_imgs = [n["variants"]["512"]["image"] for n in base_nodes]
        base_hashes = [n["variants"]["512"]["rgb_sha"] for n in base_nodes]
        fe_s = QwenZeroDriftFrontendCache()
        _, bank0, st0 = rt.generate(
            base_imgs, str(sp["prompt_round1"]), image_hashes=base_hashes, schedule=build_qwen_schedule("Native", k_refs),
            capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
            frontend_cache=fe_s, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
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
                sw_imgs, prompt_s, image_hashes=sw_hashes, schedule=build_qwen_schedule("Native", k_refs), seed=1, uninstrumented=True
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
                schedule=build_qwen_swap_schedule(k_refs, unchanged_refs=unchanged, recompute_layers=(), reuse_start=15, name="Swap-WholeBundle"),
                supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                frontend_cache=fe_s, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
            )
            obs_on = make_gpu_observer(cross_cfg, [sk_swap], k_refs, dev)
            on_im, _, on_st = rt.generate(
                sw_imgs, prompt_s, image_hashes=sw_hashes,
                schedule=build_qwen_schedule("Native", k_refs),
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
                        "model": "qwen-2509",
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

    # S4 Add-Ref & Drop-Ref on Qwen
    swap3 = next(sp for sp in wf["swap_pairs"] if int(sp["k"]) == 3)
    imgs_abc = [swap3[k]["variants"]["512"]["image"] for k in ("A", "B", "C")]
    shas_abc = [swap3[k]["variants"]["512"]["rgb_sha"] for k in ("A", "B", "C")]
    imgs_ab, shas_ab = imgs_abc[:2], shas_abc[:2]
    imgs_ac, shas_ac = [imgs_abc[0], imgs_abc[2]], [shas_abc[0], shas_abc[2]]

    fe_d = QwenZeroDriftFrontendCache()
    _, bank_ab, st_ab = rt.generate(
        imgs_ab, str(swap3["prompt_round1"]), image_hashes=shas_ab, schedule=build_qwen_schedule("Native", 2),
        capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
        frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
        seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
    )
    sk_ab = st_ab["sketch_bank"]
    assert bank_ab is not None and sk_ab is not None
    nat_abc_im, _, nat_abc_st = rt.generate(
        imgs_abc, str(swap3["prompt_round2"]), image_hashes=shas_abc, schedule=build_qwen_schedule("Native", 3), seed=1, uninstrumented=True
    )
    assert nat_abc_im is not None
    wb_add_im, _, wb_add_st = rt.generate(
        imgs_abc, str(swap3["prompt_round2"]), image_hashes=shas_abc,
        schedule=build_qwen_swap_schedule(3, unchanged_refs=(0, 1), recompute_layers=(), reuse_start=15, name="S4-AddRef"),
        supply_mode="async_h2d_int8", cross_bank=bank_ab, packed_int8=True,
        frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
    )
    obs_add = make_gpu_observer(cross_cfg, [sk_ab], 3, dev)
    on_add_im, _, on_add_st = rt.generate(
        imgs_abc, str(swap3["prompt_round2"]), image_hashes=shas_abc,
        schedule=build_qwen_schedule("Native", 3),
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
                "model": "qwen-2509",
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
        imgs_abc, str(swap3["prompt_round1"]), image_hashes=shas_abc, schedule=build_qwen_schedule("Native", 3),
        capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
        frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
        seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
    )
    sk_abc = st_abc["sketch_bank"]
    assert bank_abc is not None and sk_abc is not None
    remap_ac = remap_kv_bank_refs(bank_abc, {0: 0, 2: 1})
    remap_sk = remap_sketch_bank_refs(sk_abc, {0: 0, 2: 1})
    nat_ac_im, _, nat_ac_st = rt.generate(
        imgs_ac, str(swap3["prompt_round2"]), image_hashes=shas_ac, schedule=build_qwen_schedule("Native", 2), seed=1, uninstrumented=True
    )
    assert nat_ac_im is not None
    wb_drop_im, _, wb_drop_st = rt.generate(
        imgs_ac, str(swap3["prompt_round2"]), image_hashes=shas_ac,
        schedule=build_qwen_schedule("Cross-SameStep-Late50", 2),
        supply_mode="async_h2d_int8", cross_bank=remap_ac, packed_int8=True,
        frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
    )
    obs_drop = make_gpu_observer(cross_cfg, [remap_sk], 2, dev)
    on_drop_im, _, on_drop_st = rt.generate(
        imgs_ac, str(swap3["prompt_round2"]), image_hashes=shas_ac,
        schedule=build_qwen_schedule("Native", 2),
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
                "model": "qwen-2509",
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


def _run_r10_pool_flux2(
    pipe: Any,
    cases: list[dict[str, Any]],
    cross_cfg: OnlineSelectorConfig,
    *,
    n_rounds: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    half_r = n_rounds // 2
    for c in cases:
        imgs, hashes, h, w = resize_case_images(c, resolution=512)
        k_refs = len(imgs)
        prompts = _synthesize_r10_prompts(c, n_rounds)

        nat_imgs, nat_times = [], []
        for r_idx, pr in enumerate(prompts):
            nr = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                num_inference_steps=4, seed=r_idx, use_c1_cache=False, uninstrumented=True,
            )
            nat_imgs.append(nr["image"])
            nat_times.append(float(nr["timings"]["total_request_s"]))
            clean_cuda(dev)
        cum_nat = float(sum(nat_times))

        c1_p = Flux2C1Cache()
        cap0 = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=prompts[0], height=h, width=w,
            num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1_p,
            capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
            capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
        )
        bank0, sk0, r0_t = cap0["capture_bank"], cap0["sketch_bank"], float(cap0["timings"]["total_request_s"])
        assert bank0 is not None and sk0 is not None

        cap_mid = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=prompts[half_r], height=h, width=w,
            num_inference_steps=4, seed=half_r, use_c1_cache=True, c1_cache=c1_p,
            capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
            capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
        )
        bank_mid, sk_mid, mid_t = cap_mid["capture_bank"], cap_mid["sketch_bank"], float(cap_mid["timings"]["total_request_s"])
        assert bank_mid is not None and sk_mid is not None

        # Native row
        rows.append(
            {
                "model": "flux2-klein-4b", "case_id": c["id"], "rounds": n_rounds, "arm": "Native",
                "cum_total_s": round(cum_nat, 3), "amortized_speedup": 1.0, "mean_lpips": 0.0,
                "worst_lpips": 0.0, "anchor_promotions": 0, "round_lpips": [0.0] * n_rounds,
            }
        )

        # Fixed-Round0 & Periodic-Refresh-5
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
                use_bank = bank_mid if (refresh_mid and r_idx > half_r) else bank0
                use_sk = sk_mid if (refresh_mid and r_idx > half_r) else sk0
                obs = make_gpu_observer(cross_cfg, [use_sk], k_refs, dev)
                rr = run_flux2_request(
                    pipe, images=imgs, image_hashes=hashes, prompt=prompts[r_idx], height=h, width=w,
                    num_inference_steps=4, seed=r_idx, use_c1_cache=True, c1_cache=c1_p,
                    supply_mode="async_h2d_int8", cross_bank=use_bank, packed_int8=True, online_observer=obs,
                )
                times.append(float(rr["timings"]["total_request_s"]))
                lp = float(compute_full_quality_metrics(nat_imgs[r_idx], rr["image"], lpips_metric=lpips_m)["lpips"] or 0.0)
                lps.append(round(lp, 4))
                clean_cuda(dev)
            rows.append(
                {
                    "model": "flux2-klein-4b", "case_id": c["id"], "rounds": n_rounds, "arm": arm_lbl,
                    "cum_total_s": round(float(sum(times)), 3),
                    "amortized_speedup": round(cum_nat / max(1e-6, float(sum(times))), 4),
                    "mean_lpips": round(float(statistics.mean(lps[1:])), 4),
                    "worst_lpips": round(float(max(lps[1:])), 4),
                    "anchor_promotions": promotions,
                    "round_lpips": lps,
                }
            )

        # Drift-Triggered CleanAnchorPool (true single-pass capture on fallback)
        pool = CleanAnchorPool(max_anchors=3)
        pool.add_clean_anchor(bank0, sk0, round_idx=0)
        times_p = [r0_t]
        lps_p = [0.0]
        promotions_p = 0
        for r_idx in range(1, n_rounds):
            anchor_banks = [e.bank for e in pool.entries]
            anchor_sketches = [e.sketch_bank for e in pool.entries]
            obs_p = make_gpu_observer(cross_cfg, anchor_sketches, k_refs, dev)
            rr = run_flux2_request(
                pipe, images=imgs, image_hashes=hashes, prompt=prompts[r_idx], height=h, width=w,
                num_inference_steps=4, seed=r_idx, use_c1_cache=True, c1_cache=c1_p,
                supply_mode="async_h2d_int8", cross_bank=anchor_banks[0], packed_int8=True,
                capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8",
                capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
                online_observer=obs_p, online_anchor_banks=anchor_banks,
            )
            t_r = float(rr["timings"]["total_request_s"])
            dec_p = rr["online_decision"] or {}
            sel_idx = int(dec_p.get("selected_anchor_idx", 0))
            if dec_p.get("fallback_mode") == "full_fresh" and rr["capture_bank"] is not None and rr["sketch_bank"] is not None:
                pool.add_clean_anchor(rr["capture_bank"], rr["sketch_bank"], round_idx=r_idx)
                promotions_p += 1
            else:
                if rr["capture_bank"] is not None:
                    rr["capture_bank"].clear()
                if rr["sketch_bank"] is not None:
                    rr["sketch_bank"].clear()
                pool.mark_hit(sel_idx, round_idx=r_idx)
            times_p.append(t_r)
            lp = float(compute_full_quality_metrics(nat_imgs[r_idx], rr["image"], lpips_metric=lpips_m)["lpips"] or 0.0)
            lps_p.append(round(lp, 4))
            clean_cuda(dev)

        rows.append(
            {
                "model": "flux2-klein-4b", "case_id": c["id"], "rounds": n_rounds, "arm": "Drift-Triggered-CleanAnchorPool",
                "cum_total_s": round(float(sum(times_p)), 3),
                "amortized_speedup": round(cum_nat / max(1e-6, float(sum(times_p))), 4),
                "mean_lpips": round(float(statistics.mean(lps_p[1:])), 4),
                "worst_lpips": round(float(max(lps_p[1:])), 4),
                "anchor_promotions": promotions_p,
                "pool_stats": pool.stats(),
                "round_lpips": lps_p,
            }
        )
        # bank0 and bank_mid may still be inside pool if not evicted -> clear safely
        pool.clear()
        bank0.clear()
        sk0.clear()
        bank_mid.clear()
        sk_mid.clear()
        clean_cuda(dev)
    return rows


def _run_r10_pool_qwen(
    rt: PerRefQwenSCARuntime,
    cases: list[dict[str, Any]],
    cross_cfg: OnlineSelectorConfig,
    *,
    n_rounds: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric | None = None,
    dev: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    half_r = n_rounds // 2
    for c in cases:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        nat_sched = build_qwen_schedule("Native", k_refs)
        prompts = _synthesize_r10_prompts(c, n_rounds)

        nat_imgs, nat_times = [], []
        for r_idx, pr in enumerate(prompts):
            im_n, _, st_n = rt.generate(imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=r_idx, uninstrumented=True)
            assert im_n is not None
            nat_imgs.append(im_n)
            nat_times.append(float(st_n["timings"]["total_request_s"]))
            clean_cuda(dev)
        cum_nat = float(sum(nat_times))

        fe = QwenZeroDriftFrontendCache()
        _, bank0, st0 = rt.generate(
            imgs, prompts[0], image_hashes=hashes, schedule=nat_sched,
            capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
        )
        sk0, r0_t = st0["sketch_bank"], float(st0["timings"]["total_request_s"])
        assert bank0 is not None and sk0 is not None

        _, bank_mid, st_mid = rt.generate(
            imgs, prompts[half_r], image_hashes=hashes, schedule=nat_sched,
            capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=half_r, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
        )
        sk_mid, mid_t = st_mid["sketch_bank"], float(st_mid["timings"]["total_request_s"])
        assert bank_mid is not None and sk_mid is not None

        rows.append(
            {
                "model": "qwen-2509", "case_id": c["id"], "rounds": n_rounds, "arm": "Native",
                "cum_total_s": round(cum_nat, 3), "amortized_speedup": 1.0, "mean_lpips": 0.0,
                "worst_lpips": 0.0, "anchor_promotions": 0, "round_lpips": [0.0] * n_rounds,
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
                    imgs, prompts[r_idx], image_hashes=hashes, schedule=nat_sched,
                    supply_mode="async_h2d_int8", cross_bank=use_b, packed_int8=True,
                    frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                    online_observer=obs, seed=r_idx,
                )
                assert im is not None
                times.append(float(st["timings"]["total_request_s"]))
                lp = float(compute_full_quality_metrics(nat_imgs[r_idx], im, lpips_metric=lpips_m)["lpips"] or 0.0)
                lps.append(round(lp, 4))
                clean_cuda(dev)
            rows.append(
                {
                    "model": "qwen-2509", "case_id": c["id"], "rounds": n_rounds, "arm": arm_lbl,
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
                imgs, prompts[r_idx], image_hashes=hashes, schedule=nat_sched,
                supply_mode="async_h2d_int8", cross_bank=anchor_banks[0], packed_int8=True,
                capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8",
                capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                online_observer=obs_p, online_anchor_banks=anchor_banks, seed=r_idx,
            )
            assert im is not None
            t_r = float(st["timings"]["total_request_s"])
            dec_p = st["online_decision"] or {}
            sel_idx = int(dec_p.get("selected_anchor_idx", 0))
            if dec_p.get("fallback_mode") == "full_fresh" and r_idx > 1 and bk_pr is not None and st.get("sketch_bank") is not None:
                pool.add_clean_anchor(bk_pr, st["sketch_bank"], round_idx=r_idx)
                promotions_p += 1
            else:
                if bk_pr is not None:
                    bk_pr.clear()
                if st.get("sketch_bank") is not None:
                    st["sketch_bank"].clear()
                pool.mark_hit(sel_idx, round_idx=r_idx)
            times_p.append(t_r)
            lp = float(compute_full_quality_metrics(nat_imgs[r_idx], im, lpips_metric=lpips_m)["lpips"] or 0.0)
            lps_p.append(round(lp, 4))
            clean_cuda(dev)

        rows.append(
            {
                "model": "qwen-2509", "case_id": c["id"], "rounds": n_rounds, "arm": "Drift-Triggered-CleanAnchorPool",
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


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", cfg.get("shard", "H2")))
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

    cal_path = Path(cfg.get("calibration_path") or (out_dir.parent / f"frozen_calibration_{model}.json"))
    if not cal_path.is_file():
        raise FileNotFoundError(f"Frozen Cal12 calibration file missing: {cal_path}")
    cal_obj = json.loads(cal_path.read_text(encoding="utf-8"))
    cross_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
    within_cfg = OnlineSelectorConfig.from_dict(cal_obj["strong_within"])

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
        if model == "flux2":
            pipe_f, load_info = load_flux2_pipeline(str(model_path), device=lease.torch_device)
            warmup_flux2_pipeline(pipe_f, val_cases[0], resolution=512)
            sel_cases = _pick_diverse_val_cases(val_cases, 1 if mode == "smoke" else 3)
            n_r5 = 3 if mode == "smoke" else 5
            n_r10 = 6 if mode == "smoke" else 10
            for c in sel_cases:
                s12_rows.extend(
                    _run_s12_session_flux2(
                        pipe_f, c, resolution=512, n_rounds=n_r5, cross_cfg=cross_cfg, within_cfg=within_cfg,
                        arms=s12_arms_512, lpips_m=lpips_m, clip_m=clip_m, dev=dev,
                    )
                )
            if mode == "formal":
                k2_case = next((c for c in sel_cases if int(c["reference_count"]) == 2), sel_cases[0])
                warmup_flux2_pipeline(pipe_f, k2_case, resolution=1024)
                s12_rows.extend(
                    _run_s12_session_flux2(
                        pipe_f, k2_case, resolution=1024, n_rounds=5, cross_cfg=cross_cfg, within_cfg=within_cfg,
                        arms=s12_arms_1024, lpips_m=lpips_m, clip_m=clip_m, dev=dev,
                    )
                )
            swap_rows, dyn_rows = _run_s3_s4_flux2(pipe_f, wf, cross_cfg, mode=mode, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            r10_cases = sel_cases[:1] if mode == "smoke" else sel_cases[:3]
            r10_rows = _run_r10_pool_flux2(pipe_f, r10_cases, cross_cfg, n_rounds=n_r10, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            del pipe_f
        else:
            pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
            rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            warmup_qwen_runtime(rt_q, val_cases[0])
            sel_cases = _pick_diverse_val_cases(val_cases, 1 if mode == "smoke" else 3)
            n_r5 = 3 if mode == "smoke" else 5
            n_r10 = 6 if mode == "smoke" else 10
            for c in sel_cases:
                s12_rows.extend(
                    _run_s12_session_qwen(
                        rt_q, c, n_rounds=n_r5, cross_cfg=cross_cfg, within_cfg=within_cfg,
                        arms=s12_arms_512, lpips_m=lpips_m, clip_m=clip_m, dev=dev,
                    )
                )
            if mode == "formal":
                k2_case = next((c for c in sel_cases if int(c["reference_count"]) == 2), sel_cases[0])
                rt_1024 = PerRefQwenSCARuntime(pipe_q, height=1024, width=1024, cfg=4.0)
                warmup_qwen_runtime(rt_1024, k2_case)
                s12_rows.extend(
                    _run_s12_session_qwen(
                        rt_1024, k2_case, n_rounds=5, cross_cfg=cross_cfg, within_cfg=within_cfg,
                        arms=s12_arms_1024, lpips_m=lpips_m, clip_m=clip_m, dev=dev,
                    )
                )
                del rt_1024
            swap_rows, dyn_rows = _run_s3_s4_qwen(rt_q, wf, cross_cfg, mode=mode, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            r10_cases = sel_cases[:1] if mode == "smoke" else sel_cases[:2]
            r10_rows = _run_r10_pool_qwen(rt_q, r10_cases, cross_cfg, n_rounds=n_r10, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            del pipe_q, rt_q
        clean_cuda(dev)

    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "model": model,
        "load_info": load_info,
        "s12_sessions": s12_rows,
        "s3_swap": swap_rows,
        "s4_dynamic": dyn_rows,
        "r10_pool": r10_rows,
        "wall_seconds": round(wall_s, 2),
        "finished_at": utc_now(),
    }

    lines = [
        f"# {shard_id}: Unified Multi-Round Sessions & Anchor Pool ({model})",
        "",
        f"- **Mode**: `{mode}` | **GPU**: `{gpu_idx}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "## Part A.1: R=5 Multi-Round Sessions (512^2 & 1024^2)",
        "",
        "| Case | Res | K | Arm | Bank(MiB) | Cum(s) | Spd | Break-Even | Mean LPIPS | Worst LPIPS | FB Rate |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s12_rows:
        lines.append(
            f"| {r['case_id']} | {r['resolution']} | {r['k_refs']} | {r['arm']} | {r['bank_mib']:.1f} | "
            f"{r['cum_total_s']:.2f} | {r['amortized_speedup']:.3f}x | {r['break_even_round'] if r['break_even_round'] is not None else '-'} | "
            f"{r['mean_lpips'] if r['mean_lpips'] is not None else '-'} | {r['worst_lpips'] if r['worst_lpips'] is not None else '-'} | {100.0 * r['fallback_rate']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Part A.2 & A.3: S3 Swap & S4 Dynamic Add/Drop",
            "",
            "| Op / Swap | Dir | Arm | Reuse Refs | FB | PSNR | LPIPS | Ghost dCLIP | E2E Spd |",
            "|---|---|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in swap_rows:
        lines.append(
            f"| {r['swap_id']} | {r['direction']} | {r['arm']} | {r['reuse_refs']} | {r['fallback_mode']} | "
            f"{r['psnr']:.3f} | {r['lpips'] if r['lpips'] is not None else '-'} | {r['ghost_dclip'] if r['ghost_dclip'] is not None else '-'} | {r['e2e_speedup']:.3f}x |"
        )
    for r in dyn_rows:
        lines.append(
            f"| {r['op']} | dyn | {r['arm']} | {r['reuse_refs']} | {r['fallback_mode']} | "
            f"{r['psnr']:.3f} | {r['lpips'] if r['lpips'] is not None else '-'} | {r['ghost_b_dclip'] if r['ghost_b_dclip'] is not None else '-'} | {r['e2e_speedup']:.3f}x |"
        )
    lines.extend(
        [
            "",
            "## Part B: R=10 CleanAnchorPool Ablation",
            "",
            "| Case | Rounds | Arm | Cum(s) | Spd | Mean LPIPS | Worst LPIPS | Promotions |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in r10_rows:
        lines.append(
            f"| {r['case_id']} | {r['rounds']} | {r['arm']} | {r['cum_total_s']:.2f} | {r['amortized_speedup']:.3f}x | "
            f"{r['mean_lpips']:.4f} | {r['worst_lpips']:.4f} | {r['anchor_promotions']} |"
        )

    write_shard_outputs(out_dir, payload, "\n".join(lines))
    return payload
