# SPDX-License-Identifier: Apache-2.0
"""Shard S3: Qwen-Image-Edit-2509 R=5 multi-round session amortization (512^2 & 1024^2), break-even & Probe F."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

import torch

from .common import clean_cuda, load_multiref_bundle, load_waterfall_bundle, percentile, skipped_shard_result, write_shard_outputs
from .env_paths import GpuLease, discover_environment, find_clip_model, find_qwen_model, utc_now
from .metrics import OfflineClipImageMetric, OfflineLpipsMetric, compute_image_metrics
from .qwen_runtime import PerRefQwenSCARuntime, QwenZeroDriftFrontendCache, build_qwen_schedule, load_qwen_pipeline


def _calls_for_steps(steps: range | tuple[int, ...], branches: int = 2) -> set[int]:
    return {int(s) * branches + b for s in steps for b in range(branches)}


def _break_even_round(method_times: list[float], native_times: list[float]) -> int | None:
    cum_m = 0.0
    cum_n = 0.0
    for idx, (mt, nt) in enumerate(zip(method_times, native_times)):
        cum_m += mt
        cum_n += nt
        if idx >= 1 and cum_m <= cum_n:
            return idx
    return None


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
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
    qwen_path = find_qwen_model(cfg.get("qwen_model"))
    if qwen_path is None:
        return skipped_shard_result("S3", "Qwen-Image-Edit-2509/2511 model not found", out_dir, env_info)

    dev6 = {c["id"]: c for c in load_multiref_bundle("multiref_dev6")["cases"]}
    wf = {c["id"]: c for c in load_waterfall_bundle()["cases"]}
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    n_rounds = 3 if mode == "smoke" else 5
    session_specs: list[dict[str, Any]] = [
        {
            "session_name": "dev_mo2_512",
            "res": 512,
            "k_refs": dev6["dev_mo2"]["reference_count"],
            "images": [r["image"] for r in dev6["dev_mo2"]["images"]],
            "hashes": [r["rgb_sha"] for r in dev6["dev_mo2"]["images"]],
            "prompts": [
                dev6["dev_mo2"]["p1_prompt"],
                dev6["dev_mo2"]["s1_prompt"],
                dev6["dev_mo2"]["s2_prompt"],
                "Keep both subjects clearly visible and add crisp morning rim light with soft shadows.",
                "Refine the table grain and feathers while keeping the exact arrangement intact.",
            ][:n_rounds],
        }
    ]
    if mode != "smoke":
        session_specs.extend(
            [
                {
                    "session_name": "dev_mc1_512",
                    "res": 512,
                    "k_refs": dev6["dev_mc1"]["reference_count"],
                    "images": [r["image"] for r in dev6["dev_mc1"]["images"]],
                    "hashes": [r["rgb_sha"] for r in dev6["dev_mc1"]["images"]],
                    "prompts": [
                        dev6["dev_mc1"]["p1_prompt"],
                        dev6["dev_mc1"]["s1_prompt"],
                        dev6["dev_mc1"]["s2_prompt"],
                        "Shift the ambient illumination to warm golden hour with crisp facial detail.",
                        "Add subtle studio depth of field while preserving all subjects' clothing and poses.",
                    ][:n_rounds],
                },
                {
                    "session_name": "dev_k2_1024",
                    "res": 1024,
                    "k_refs": wf["dev_k2"]["reference_count"],
                    "images": [r["variants"]["1024"]["image"] for r in wf["dev_k2"]["images"]],
                    "hashes": [r["variants"]["1024"]["rgb_sha"] for r in wf["dev_k2"]["images"]],
                    "prompts": [
                        wf["dev_k2"]["prompts"]["P1"],
                        wf["dev_k2"]["prompts"]["P2_local"],
                        wf["dev_k2"]["prompts"]["P2_global"],
                        "Keep the primary subjects anchored and introduce gentle cool morning mist in the background.",
                        "Enhance fine surface textures and metallic highlights without moving either object.",
                    ][:n_rounds],
                },
            ]
        )

    late50_calls = _calls_for_steps(range(15, 28), branches=2)
    summary_rows: list[dict[str, Any]] = []
    round_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        pipe, load_info = load_qwen_pipeline(str(qwen_path), device=lease.torch_device)
        dev = torch.device(lease.torch_device)

        for spec in session_specs:
            sname = spec["session_name"]
            res = int(spec["res"])
            imgs = spec["images"]
            hashes = spec["hashes"]
            prompts = spec["prompts"]
            k_refs = int(spec["k_refs"])
            rt = PerRefQwenSCARuntime(pipe, height=res, width=res, cfg=4.0)

            # 1. Native R-round session baseline
            nat_imgs: list[Any] = []
            nat_times: list[float] = []
            nat_vram = 0.0
            for r_idx, prompt in enumerate(prompts):
                out_im, _, st = rt.generate(
                    imgs, prompt, image_hashes=hashes, schedule=build_qwen_schedule("Native", k_refs), supply_mode="native", seed=r_idx
                )
                assert out_im is not None
                nat_imgs.append(out_im)
                t_tot = float(st["timings"]["total_request_s"])
                nat_times.append(t_tot)
                nat_vram = max(nat_vram, float(st["peak_vram_mib"]))
                round_rows.append(
                    {
                        "session": sname,
                        "res": res,
                        "k_refs": k_refs,
                        "arm": "Native",
                        "round_idx": r_idx,
                        "total_s": round(t_tot, 3),
                        "denoise_s": round(st["timings"]["denoise_s"], 3),
                        "psnr": 999.0,
                        "lpips": 0.0,
                        "peak_vram_mib": round(st["peak_vram_mib"], 1),
                    }
                )
                clean_cuda(dev)

            summary_rows.append(
                {
                    "session": sname,
                    "res": res,
                    "k_refs": k_refs,
                    "arm": "Native",
                    "rounds": n_rounds,
                    "cum_total_s": round(sum(nat_times), 3),
                    "p50_s": round(percentile(nat_times, 0.50), 3),
                    "p95_s": round(percentile(nat_times, 0.95), 3),
                    "session_speedup": 1.0,
                    "break_even_round": None,
                    "mean_target_lpips": 0.0,
                    "max_peak_vram_mib": round(nat_vram, 1),
                }
            )

            # 2. Within-Late50 (zero cross-round bank)
            w_times: list[float] = []
            w_lpips: list[float] = []
            w_vram = 0.0
            for r_idx, prompt in enumerate(prompts):
                out_im, _, st = rt.generate(
                    imgs, prompt, image_hashes=hashes, schedule=build_qwen_schedule("Within-Late50", k_refs), supply_mode="native", seed=r_idx
                )
                assert out_im is not None
                qm = compute_image_metrics(nat_imgs[r_idx], out_im, lpips_metric=lpips_m, clip_metric=clip_m)
                t_tot = float(st["timings"]["total_request_s"])
                w_times.append(t_tot)
                w_vram = max(w_vram, float(st["peak_vram_mib"]))
                if r_idx >= 1 and qm["lpips"] is not None:
                    w_lpips.append(float(qm["lpips"]))
                round_rows.append(
                    {
                        "session": sname,
                        "res": res,
                        "k_refs": k_refs,
                        "arm": "Within-Late50",
                        "round_idx": r_idx,
                        "total_s": round(t_tot, 3),
                        "denoise_s": round(st["timings"]["denoise_s"], 3),
                        "psnr": round(float(qm["psnr"]), 3),
                        "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                        "peak_vram_mib": round(st["peak_vram_mib"], 1),
                    }
                )
                clean_cuda(dev)

            summary_rows.append(
                {
                    "session": sname,
                    "res": res,
                    "k_refs": k_refs,
                    "arm": "Within-Late50",
                    "rounds": n_rounds,
                    "cum_total_s": round(sum(w_times), 3),
                    "p50_s": round(percentile(w_times, 0.50), 3),
                    "p95_s": round(percentile(w_times, 0.95), 3),
                    "session_speedup": round(sum(nat_times) / max(1e-6, sum(w_times)), 3),
                    "break_even_round": _break_even_round(w_times, nat_times),
                    "mean_target_lpips": round(statistics.mean(w_lpips), 4) if w_lpips else None,
                    "max_peak_vram_mib": round(w_vram, 1),
                }
            )

            # 3. Selective Single-Pass BF16 capture at Round 0 (reused steps 15..27 only)
            fe_bf16 = QwenZeroDriftFrontendCache()
            r0_bf_img, bank_bf16, st0_bf = rt.generate(
                imgs,
                prompts[0],
                image_hashes=hashes,
                schedule=build_qwen_schedule("Native", k_refs),
                supply_mode="native",
                capture_cross_calls=late50_calls,
                capture_dtype="bf16",
                frontend_cache=fe_bf16,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                populate_frontend_cache=True,
                seed=0,
            )
            assert bank_bf16 is not None and r0_bf_img is not None
            r0_bf_tot = float(st0_bf["timings"]["total_request_s"])

            for arm_lbl, sup_mode in (("Sync-H2D-BF16", "sync_h2d_bf16"), ("Async-H2D-BF16", "async_h2d_bf16")):
                times_a = [r0_bf_tot]
                lpips_a: list[float] = []
                vram_a = float(st0_bf["peak_vram_mib"])
                for r_idx in range(1, n_rounds):
                    fe_bf16.reset_stats()
                    out_im, _, st = rt.generate(
                        imgs,
                        prompts[r_idx],
                        image_hashes=hashes,
                        schedule=build_qwen_schedule("Cross-SameStep-Late50", k_refs),
                        supply_mode=sup_mode,  # type: ignore[arg-type]
                        cross_bank=bank_bf16,
                        frontend_cache=fe_bf16,
                        use_c1_cache=True,
                        use_c2_vit_cache=True,
                        populate_frontend_cache=False,
                        seed=r_idx,
                    )
                    assert out_im is not None
                    qm = compute_image_metrics(nat_imgs[r_idx], out_im, lpips_metric=lpips_m, clip_metric=clip_m)
                    t_tot = float(st["timings"]["total_request_s"])
                    times_a.append(t_tot)
                    vram_a = max(vram_a, float(st["peak_vram_mib"]))
                    if qm["lpips"] is not None:
                        lpips_a.append(float(qm["lpips"]))
                    round_rows.append(
                        {
                            "session": sname,
                            "res": res,
                            "k_refs": k_refs,
                            "arm": arm_lbl,
                            "round_idx": r_idx,
                            "total_s": round(t_tot, 3),
                            "denoise_s": round(st["timings"]["denoise_s"], 3),
                            "psnr": round(float(qm["psnr"]), 3),
                            "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                            "peak_vram_mib": round(st["peak_vram_mib"], 1),
                        }
                    )
                    clean_cuda(dev)

                summary_rows.append(
                    {
                        "session": sname,
                        "res": res,
                        "k_refs": k_refs,
                        "arm": arm_lbl,
                        "rounds": n_rounds,
                        "round0_capture_s": round(r0_bf_tot, 3),
                        "capture_mib": round(bank_bf16.nbytes / (1024**2), 1),
                        "cum_total_s": round(sum(times_a), 3),
                        "p50_s": round(percentile(times_a, 0.50), 3),
                        "p95_s": round(percentile(times_a, 0.95), 3),
                        "session_speedup": round(sum(nat_times) / max(1e-6, sum(times_a)), 3),
                        "break_even_round": _break_even_round(times_a, nat_times),
                        "mean_target_lpips": round(statistics.mean(lpips_a), 4) if lpips_a else None,
                        "max_peak_vram_mib": round(vram_a, 1),
                    }
                )
            bank_bf16.clear()
            clean_cuda(dev)

            # 4. Selective Single-Pass INT8 capture at Round 0 (Late50)
            fe_i8 = QwenZeroDriftFrontendCache()
            r0_i8_img, bank_i8, st0_i8 = rt.generate(
                imgs,
                prompts[0],
                image_hashes=hashes,
                schedule=build_qwen_schedule("Native", k_refs),
                supply_mode="native",
                capture_cross_calls=late50_calls,
                capture_dtype="int8",
                frontend_cache=fe_i8,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                populate_frontend_cache=True,
                seed=0,
            )
            assert bank_i8 is not None and r0_i8_img is not None
            r0_i8_tot = float(st0_i8["timings"]["total_request_s"])

            # Arm 4a: Clean Round-0 Anchor
            times_clean = [r0_i8_tot]
            lpips_clean: list[float] = []
            vram_clean = float(st0_i8["peak_vram_mib"])
            for r_idx in range(1, n_rounds):
                fe_i8.reset_stats()
                out_im, _, st = rt.generate(
                    imgs,
                    prompts[r_idx],
                    image_hashes=hashes,
                    schedule=build_qwen_schedule("Cross-SameStep-Late50", k_refs),
                    supply_mode="async_h2d_int8",
                    cross_bank=bank_i8,
                    frontend_cache=fe_i8,
                    use_c1_cache=True,
                    use_c2_vit_cache=True,
                    populate_frontend_cache=False,
                    seed=r_idx,
                )
                assert out_im is not None
                qm = compute_image_metrics(nat_imgs[r_idx], out_im, lpips_metric=lpips_m, clip_metric=clip_m)
                t_tot = float(st["timings"]["total_request_s"])
                times_clean.append(t_tot)
                vram_clean = max(vram_clean, float(st["peak_vram_mib"]))
                if qm["lpips"] is not None:
                    lpips_clean.append(float(qm["lpips"]))
                round_rows.append(
                    {
                        "session": sname,
                        "res": res,
                        "k_refs": k_refs,
                        "arm": "Async-H2D-INT8-Fused",
                        "round_idx": r_idx,
                        "total_s": round(t_tot, 3),
                        "denoise_s": round(st["timings"]["denoise_s"], 3),
                        "psnr": round(float(qm["psnr"]), 3),
                        "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                        "peak_vram_mib": round(st["peak_vram_mib"], 1),
                    }
                )
                clean_cuda(dev)

            summary_rows.append(
                {
                    "session": sname,
                    "res": res,
                    "k_refs": k_refs,
                    "arm": "Async-H2D-INT8-Fused",
                    "rounds": n_rounds,
                    "round0_capture_s": round(r0_i8_tot, 3),
                    "capture_mib": round(bank_i8.nbytes / (1024**2), 1),
                    "cum_total_s": round(sum(times_clean), 3),
                    "p50_s": round(percentile(times_clean, 0.50), 3),
                    "p95_s": round(percentile(times_clean, 0.95), 3),
                    "session_speedup": round(sum(nat_times) / max(1e-6, sum(times_clean)), 3),
                    "break_even_round": _break_even_round(times_clean, nat_times),
                    "mean_target_lpips": round(statistics.mean(lpips_clean), 4) if lpips_clean else None,
                    "max_peak_vram_mib": round(vram_clean, 1),
                }
            )

            # Arm 4b (Probe F): Mid-session Clean Anchor Refresh at global rewrite round r=2 (formal & R>=4)
            if n_rounds >= 4:
                times_pool = list(times_clean[:2])
                lpips_pool = list(lpips_clean[:1])
                vram_pool = vram_clean
                fe_i8.reset_stats()
                r2_img, bank_r2, st2 = rt.generate(
                    imgs,
                    prompts[2],
                    image_hashes=hashes,
                    schedule=build_qwen_schedule("Native", k_refs),
                    supply_mode="native",
                    capture_cross_calls=late50_calls,
                    capture_dtype="int8",
                    frontend_cache=fe_i8,
                    use_c1_cache=True,
                    use_c2_vit_cache=True,
                    populate_frontend_cache=False,
                    seed=2,
                )
                assert bank_r2 is not None and r2_img is not None
                times_pool.append(float(st2["timings"]["total_request_s"]))
                lpips_pool.append(0.0)
                vram_pool = max(vram_pool, float(st2["peak_vram_mib"]))
                for r_idx in range(3, n_rounds):
                    fe_i8.reset_stats()
                    out_im, _, st = rt.generate(
                        imgs,
                        prompts[r_idx],
                        image_hashes=hashes,
                        schedule=build_qwen_schedule("Cross-SameStep-Late50", k_refs),
                        supply_mode="async_h2d_int8",
                        cross_bank=bank_r2,
                        frontend_cache=fe_i8,
                        use_c1_cache=True,
                        use_c2_vit_cache=True,
                        populate_frontend_cache=False,
                        seed=r_idx,
                    )
                    assert out_im is not None
                    qm = compute_image_metrics(nat_imgs[r_idx], out_im, lpips_metric=lpips_m, clip_metric=clip_m)
                    times_pool.append(float(st["timings"]["total_request_s"]))
                    vram_pool = max(vram_pool, float(st["peak_vram_mib"]))
                    if qm["lpips"] is not None:
                        lpips_pool.append(float(qm["lpips"]))
                    clean_cuda(dev)
                bank_r2.clear()
                summary_rows.append(
                    {
                        "session": sname,
                        "res": res,
                        "k_refs": k_refs,
                        "arm": "Async-H2D-INT8-AnchorRefreshR2",
                        "rounds": n_rounds,
                        "round0_capture_s": round(r0_i8_tot, 3),
                        "capture_mib": round(bank_i8.nbytes / (1024**2), 1),
                        "cum_total_s": round(sum(times_pool), 3),
                        "p50_s": round(percentile(times_pool, 0.50), 3),
                        "p95_s": round(percentile(times_pool, 0.95), 3),
                        "session_speedup": round(sum(nat_times) / max(1e-6, sum(times_pool)), 3),
                        "break_even_round": _break_even_round(times_pool, nat_times),
                        "mean_target_lpips": round(statistics.mean(lpips_pool), 4) if lpips_pool else None,
                        "max_peak_vram_mib": round(vram_pool, 1),
                    }
                )

            bank_i8.clear()
            clean_cuda(dev)

        del pipe
        clean_cuda(dev)

    payload = {
        "shard": "S3",
        "status": "ok",
        "mode": mode,
        "finished_at": utc_now(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "gpu": lease.info_before,
        "load_info": load_info,
        "summary": summary_rows,
        "rounds": round_rows,
        "env": env_info,
    }

    lines = [
        "# S3: Qwen-Image-Edit-2509 R=5 Multi-Round Session Amortization & Break-Even Round",
        "",
        f"- **GPU**: `{lease.info_before['name']}` | **Rounds**: `{n_rounds}` | **Selective Capture**: `steps 15..27` only",
        "",
        "| Session | Res | K | Arm | Bank (MiB) | Cum Total(s) | P50(s) | P95(s) | Speedup | Break-Even Round | Mean LPIPS | Max VRAM(MiB) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lp_s = f"{r['mean_target_lpips']:.4f}" if r["mean_target_lpips"] is not None else "n/a"
        be_s = "-" if r["break_even_round"] is None else f"r={r['break_even_round']}"
        mb_s = "-" if "capture_mib" not in r else f"{r['capture_mib']:.1f}"
        lines.append(
            f"| {r['session']} | {r['res']} | {r['k_refs']} | {r['arm']} | {mb_s} | {r['cum_total_s']:.3f} | "
            f"{r['p50_s']:.3f} | {r['p95_s']:.3f} | {r['session_speedup']:.3f}x | {be_s} | {lp_s} | {r['max_peak_vram_mib']:.1f} |"
        )

    write_shard_outputs(out_dir, payload, "\n".join(lines))
    return payload
