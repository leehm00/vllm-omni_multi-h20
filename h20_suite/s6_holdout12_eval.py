# SPDX-License-Identifier: Apache-2.0
"""Shard S6: Strictly-disjoint 12-case Holdout validation on Qwen-2509 and FLUX.2-klein-4B + drift gating curve."""

from __future__ import annotations

import gc
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from .common import aggregate_drift_records, clean_cuda, load_multiref_bundle, skipped_shard_result, write_shard_outputs
from .contract import SCARefPlan
from .env_paths import GpuLease, discover_environment, find_clip_model, find_flux2_model, find_qwen_model, utc_now
from .flux2_runtime import Flux2C1Cache, load_flux2_pipeline, run_flux2_request
from .metrics import OfflineClipImageMetric, OfflineLpipsMetric, compute_image_metrics
from .qwen_runtime import PerRefQwenSCARuntime, QwenZeroDriftFrontendCache, build_qwen_schedule, load_qwen_pipeline


def _gating_sweep(records: list[dict[str, Any]], thresholds: tuple[float, ...]) -> list[dict[str, Any]]:
    rows = []
    valid = [r for r in records if r.get("max_k_rel_rms") is not None and r.get("lpips") is not None]
    for thr in thresholds:
        accepted = [r for r in valid if float(r["max_k_rel_rms"]) <= thr]
        eff_lp = [float(r["lpips"]) if float(r["max_k_rel_rms"]) <= thr else 0.0 for r in valid]
        acc_lp = [float(r["lpips"]) for r in accepted]
        rows.append(
            {
                "threshold_k_rel_rms": thr,
                "total": len(valid),
                "admitted": len(accepted),
                "admit_rate": round(len(accepted) / max(1, len(valid)), 3),
                "fallback_rate": round(1.0 - len(accepted) / max(1, len(valid)), 3),
                "admitted_lpips_le_005": f"{sum(1 for x in acc_lp if x <= 0.05)}/{len(acc_lp)}",
                "admitted_mean_lpips": round(statistics.mean(acc_lp), 4) if acc_lp else None,
                "system_effective_lpips_le_005": f"{sum(1 for x in eff_lp if x <= 0.05)}/{len(eff_lp)}",
            }
        )
    return rows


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
    qwen_path = None if skip_qwen else find_qwen_model(cfg.get("qwen_model"))
    flux2_path = None if skip_flux2 else find_flux2_model(cfg.get("flux2_model"))
    if qwen_path is None and flux2_path is None:
        return skipped_shard_result("S6", "Neither Qwen-2509/2511 nor FLUX.2-klein-4B found", out_dir, env_info)

    holdout = load_multiref_bundle("multiref_holdout12")
    all_cases = holdout["cases"]
    selected_cases = all_cases[:3] if mode == "smoke" else all_cases
    prompt_keys = ("s2_prompt",) if mode == "smoke" else ("s1_prompt", "s2_prompt")

    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    qwen_rows: list[dict[str, Any]] = []
    flux2_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)

        # ------------------- Qwen-2509 on holdout12 -------------------
        if qwen_path is not None:
            pipe_q, _ = load_qwen_pipeline(str(qwen_path), device=lease.torch_device)
            rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            late50_calls = {s * 2 + b for s in range(15, 28) for b in range(2)}

            for case in selected_cases:
                cid = case["id"]
                imgs = [r["image"] for r in case["images"]]
                hashes = [r["rgb_sha"] for r in case["images"]]
                k_refs = len(imgs)

                fe_q = QwenZeroDriftFrontendCache()
                _, bank_i8, _ = rt_q.generate(
                    imgs,
                    case["p1_prompt"],
                    image_hashes=hashes,
                    schedule=build_qwen_schedule("Native", k_refs),
                    capture_cross_calls=late50_calls,
                    capture_dtype="int8",
                    frontend_cache=fe_q,
                    use_c1_cache=True,
                    use_c2_vit_cache=True,
                    populate_frontend_cache=True,
                    seed=0,
                )
                assert bank_i8 is not None
                _, drift_bank_q, _ = rt_q.generate(
                    imgs,
                    case["p1_prompt"],
                    image_hashes=hashes,
                    schedule=build_qwen_schedule("Native", k_refs),
                    capture_cross_calls={0, 8, 16},
                    capture_dtype="bf16",
                    seed=0,
                )

                for pkey in prompt_keys:
                    prompt = case[pkey]
                    nat_im, _, nat_st = rt_q.generate(
                        imgs,
                        prompt,
                        image_hashes=hashes,
                        schedule=build_qwen_schedule("Native", k_refs),
                        drift_reference_bank=drift_bank_q,
                        drift_probe_steps=(0, 4, 8),
                        seed=0,
                    )
                    assert nat_im is not None
                    nat_tot = float(nat_st["timings"]["total_request_s"])
                    d_agg = aggregate_drift_records(nat_st["drift_records"])
                    qwen_rows.append(
                        {
                            "case_id": cid,
                            "task_type": case["task_type"],
                            "k_refs": k_refs,
                            "prompt_key": pkey,
                            "arm": "Native",
                            "psnr": 999.0,
                            "ssim": 1.0,
                            "lpips": 0.0,
                            "clip_sim": 1.0,
                            "total_s": round(nat_tot, 3),
                            "e2e_speedup": 1.0,
                            **d_agg,
                        }
                    )

                    for arm_lbl, sched_name, sup_mode, bk in (
                        ("Within-Late50", "Within-Late50", "native", None),
                        ("Cross-Late50-AsyncINT8", "Cross-SameStep-Late50", "async_h2d_int8", bank_i8),
                        ("Cross-Late25-AsyncINT8", "Cross-SameStep-Late25", "async_h2d_int8", bank_i8),
                    ):
                        fe_q.reset_stats()
                        im_c, _, st_c = rt_q.generate(
                            imgs,
                            prompt,
                            image_hashes=hashes,
                            schedule=build_qwen_schedule(sched_name, k_refs),
                            supply_mode=sup_mode,  # type: ignore[arg-type]
                            cross_bank=bk,
                            frontend_cache=fe_q if bk is not None else None,
                            use_c1_cache=bk is not None,
                            use_c2_vit_cache=bk is not None,
                            populate_frontend_cache=False,
                            seed=0,
                        )
                        assert im_c is not None
                        qm = compute_image_metrics(nat_im, im_c, lpips_metric=lpips_m, clip_metric=clip_m)
                        c_tot = float(st_c["timings"]["total_request_s"])
                        qwen_rows.append(
                            {
                                "case_id": cid,
                                "task_type": case["task_type"],
                                "k_refs": k_refs,
                                "prompt_key": pkey,
                                "arm": arm_lbl,
                                "psnr": round(float(qm["psnr"]), 3),
                                "ssim": round(float(qm["ssim"]), 4),
                                "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                                "clip_sim": None if qm["clip_sim"] is None else round(float(qm["clip_sim"]), 4),
                                "total_s": round(c_tot, 3),
                                "e2e_speedup": round(nat_tot / max(1e-6, c_tot), 3),
                                "mac_speedup": round(st_c["theoretical_macs_speedup"], 3),
                                "max_k_rel_rms": d_agg["max_k_rel_rms"],
                                "mean_k_rel_rms": d_agg["mean_k_rel_rms"],
                            }
                        )
                        clean_cuda(dev)

                bank_i8.clear()
                if drift_bank_q is not None:
                    drift_bank_q.clear()
                clean_cuda(dev)

            del pipe_q, rt_q
            gc.collect()
            clean_cuda(dev)

        # ------------------- FLUX.2-klein-4B on holdout12 -------------------
        if flux2_path is not None:
            pipe_f, _ = load_flux2_pipeline(str(flux2_path), device=lease.torch_device)
            for case in selected_cases:
                cid = case["id"]
                imgs = [r["image"] for r in case["images"]]
                hashes = [r["rgb_sha"] for r in case["images"]]
                k_refs = len(imgs)

                c1_bf = Flux2C1Cache()
                bank_bf = run_flux2_request(
                    pipe_f,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=case["p1_prompt"],
                    height=512,
                    width=512,
                    num_inference_steps=4,
                    seed=0,
                    use_c1_cache=True,
                    c1_cache=c1_bf,
                    capture_steps=(2, 3),
                    capture_dtype="bf16",
                )["capture_bank"]
                c1_i8 = Flux2C1Cache()
                bank_i8 = run_flux2_request(
                    pipe_f,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=case["p1_prompt"],
                    height=512,
                    width=512,
                    num_inference_steps=4,
                    seed=0,
                    use_c1_cache=True,
                    c1_cache=c1_i8,
                    capture_steps=(2, 3),
                    capture_dtype="int8",
                )["capture_bank"]
                drift_ref_f = run_flux2_request(
                    pipe_f,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=case["p1_prompt"],
                    height=512,
                    width=512,
                    num_inference_steps=4,
                    seed=0,
                    capture_steps=(0, 1),
                    capture_dtype="bf16",
                )["capture_bank"]

                for pkey in prompt_keys:
                    prompt = case[pkey]
                    rn = run_flux2_request(
                        pipe_f,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=prompt,
                        height=512,
                        width=512,
                        num_inference_steps=4,
                        seed=0,
                        drift_reference_bank=drift_ref_f,
                        drift_probe_steps=(0, 1),
                    )
                    nat_tot = float(rn["timings"]["total_request_s"])
                    d_agg = aggregate_drift_records(rn["drift_records"])
                    flux2_rows.append(
                        {
                            "case_id": cid,
                            "task_type": case["task_type"],
                            "k_refs": k_refs,
                            "prompt_key": pkey,
                            "arm": "Native",
                            "psnr": 999.0,
                            "ssim": 1.0,
                            "lpips": 0.0,
                            "clip_sim": 1.0,
                            "total_s": round(nat_tot, 4),
                            "e2e_speedup": 1.0,
                            **d_agg,
                        }
                    )

                    within_pls = {k: SCARefPlan(ref_idx=k, ref_sha256=hashes[k], reuse_steps=(1, 2, 3), anchor_step=0) for k in range(k_refs)}
                    cross_pls = {k: SCARefPlan(ref_idx=k, ref_sha256=hashes[k], reuse_steps=(2, 3), source_round=0) for k in range(k_refs)}
                    for arm_lbl, pls, sup_mode, bk, c1_u, cap_w in (
                        ("Within-Step0", within_pls, "native", None, None, 0),
                        ("Cross-Late23-ResidentBF16", cross_pls, "resident", bank_bf, c1_bf, None),
                        ("Cross-Late23-AsyncINT8Fused", cross_pls, "async_h2d_int8", bank_i8, c1_i8, None),
                    ):
                        ra = run_flux2_request(
                            pipe_f,
                            images=imgs,
                            image_hashes=hashes,
                            prompt=prompt,
                            height=512,
                            width=512,
                            num_inference_steps=4,
                            seed=0,
                            use_c1_cache=c1_u is not None,
                            c1_cache=c1_u,
                            plans=pls,
                            supply_mode=sup_mode,  # type: ignore[arg-type]
                            cross_bank=bk,
                            capture_within_step=cap_w,
                        )
                        qm = compute_image_metrics(rn["image"], ra["image"], lpips_metric=lpips_m, clip_metric=clip_m)
                        c_tot = float(ra["timings"]["total_request_s"])
                        flux2_rows.append(
                            {
                                "case_id": cid,
                                "task_type": case["task_type"],
                                "k_refs": k_refs,
                                "prompt_key": pkey,
                                "arm": arm_lbl,
                                "psnr": round(float(qm["psnr"]), 3),
                                "ssim": round(float(qm["ssim"]), 4),
                                "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                                "clip_sim": None if qm["clip_sim"] is None else round(float(qm["clip_sim"]), 4),
                                "total_s": round(c_tot, 4),
                                "e2e_speedup": round(nat_tot / max(1e-6, c_tot), 3),
                                "max_k_rel_rms": d_agg["max_k_rel_rms"],
                                "mean_k_rel_rms": d_agg["mean_k_rel_rms"],
                            }
                        )
                        clean_cuda(dev)

                if bank_bf is not None:
                    bank_bf.clear()
                if bank_i8 is not None:
                    bank_i8.clear()
                if drift_ref_f is not None:
                    drift_ref_f.clear()
                clean_cuda(dev)

            del pipe_f
            clean_cuda(dev)

    def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for arm in dict.fromkeys(r["arm"] for r in rows):
            sub = [r for r in rows if r["arm"] == arm]
            lp = [r["lpips"] for r in sub if r["lpips"] is not None]
            out.append(
                {
                    "arm": arm,
                    "n": len(sub),
                    "mean_psnr": round(statistics.mean(r["psnr"] for r in sub), 3),
                    "mean_ssim": round(statistics.mean(r["ssim"] for r in sub), 4),
                    "mean_lpips": round(statistics.mean(lp), 4) if lp else None,
                    "lpips_le_005": f"{sum(1 for x in lp if x <= 0.05)}/{len(lp)}",
                    "mean_total_s": round(statistics.mean(r["total_s"] for r in sub), 3),
                    "mean_e2e_speedup": round(statistics.mean(r["e2e_speedup"] for r in sub), 3),
                }
            )
        return out

    def _by_category(rows: list[dict[str, Any]], target_arm: str) -> list[dict[str, Any]]:
        sub = [r for r in rows if r["arm"] == target_arm]
        out = []
        for cat in dict.fromkeys(r["task_type"] for r in sub):
            c_rows = [r for r in sub if r["task_type"] == cat]
            lp = [r["lpips"] for r in c_rows if r["lpips"] is not None]
            out.append(
                {
                    "category": cat,
                    "n": len(c_rows),
                    "mean_psnr": round(statistics.mean(r["psnr"] for r in c_rows), 3),
                    "mean_lpips": round(statistics.mean(lp), 4) if lp else None,
                    "lpips_le_005": f"{sum(1 for x in lp if x <= 0.05)}/{len(lp)}",
                }
            )
        return out

    qwen_sum = _summarize(qwen_rows)
    flux2_sum = _summarize(flux2_rows)
    qwen_gating = _gating_sweep(
        [r for r in qwen_rows if r["arm"] == "Cross-Late50-AsyncINT8"],
        (0.25, 0.30, 0.35, 0.40, 0.45, 0.50),
    )
    flux2_gating = _gating_sweep(
        [r for r in flux2_rows if r["arm"] == "Cross-Late23-AsyncINT8Fused"],
        (0.25, 0.30, 0.35, 0.40, 0.45, 0.50),
    )

    payload = {
        "shard": "S6",
        "status": "ok",
        "mode": mode,
        "finished_at": utc_now(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "gpu": lease.info_before,
        "cases_evaluated": [c["id"] for c in selected_cases],
        "prompt_keys": list(prompt_keys),
        "qwen_summary": qwen_sum,
        "qwen_by_category_late50": _by_category(qwen_rows, "Cross-Late50-AsyncINT8"),
        "qwen_gating_sweep": qwen_gating,
        "qwen_rows": qwen_rows,
        "flux2_summary": flux2_sum,
        "flux2_by_category_late23": _by_category(flux2_rows, "Cross-Late23-AsyncINT8Fused"),
        "flux2_gating_sweep": flux2_gating,
        "flux2_rows": flux2_rows,
        "env": env_info,
    }

    lines = [
        "# S6: Strictly-Disjoint 12-Case Holdout Validation (`Qwen-2509` + `FLUX.2-klein-4B`)",
        "",
        f"- **Cases**: `{len(selected_cases)}` | **Prompts/case**: `{len(prompt_keys)}` | **Total Eval Points/Model**: `{len(selected_cases)*len(prompt_keys)}`",
        "",
    ]
    if qwen_sum:
        lines.extend(["## Qwen-Image-Edit-2509 Summary", "", "| Arm | N | PSNR | SSIM | LPIPS | LPIPS<=0.05 | Total(s) | E2E Speedup |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for r in qwen_sum:
            lp = f"{r['mean_lpips']:.4f}" if r["mean_lpips"] is not None else "n/a"
            lines.append(f"| {r['arm']} | {r['n']} | {r['mean_psnr']:.3f} | {r['mean_ssim']:.4f} | {lp} | {r['lpips_le_005']} | {r['mean_total_s']:.3f} | {r['mean_e2e_speedup']:.3f}x |")
    if flux2_sum:
        lines.extend(["", "## FLUX.2-klein-4B Summary", "", "| Arm | N | PSNR | SSIM | LPIPS | LPIPS<=0.05 | Total(s) | E2E Speedup |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for r in flux2_sum:
            lp = f"{r['mean_lpips']:.4f}" if r["mean_lpips"] is not None else "n/a"
            lines.append(f"| {r['arm']} | {r['n']} | {r['mean_psnr']:.3f} | {r['mean_ssim']:.4f} | {lp} | {r['lpips_le_005']} | {r['mean_total_s']:.3f} | {r['mean_e2e_speedup']:.3f}x |")

    write_shard_outputs(out_dir, payload, "\n".join(lines))
    return payload
