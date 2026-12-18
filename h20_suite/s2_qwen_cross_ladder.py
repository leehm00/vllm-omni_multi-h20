# SPDX-License-Identifier: Apache-2.0
"""Shard S2: Qwen-2509 Late50 quality controls vs Native/Within + 4-tier H2D/INT8/Triton system supply ladder."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

import torch

from .common import aggregate_drift_records, clean_cuda, load_multiref_bundle, skipped_shard_result, write_shard_outputs
from .env_paths import GpuLease, discover_environment, find_clip_model, find_qwen_model, utc_now
from .metrics import OfflineClipImageMetric, OfflineLpipsMetric, compute_image_metrics
from .qwen_runtime import PerRefQwenSCARuntime, QwenZeroDriftFrontendCache, build_qwen_schedule, load_qwen_pipeline


def _calls_for_steps(steps: list[int] | tuple[int, ...], branches: int = 2) -> set[int]:
    return {int(s) * branches + b for s in steps for b in range(branches)}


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
        return skipped_shard_result("S2", "Qwen-Image-Edit-2509/2511 model not found", out_dir, env_info)

    dev6 = load_multiref_bundle("multiref_dev6")
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_path = find_clip_model(cfg.get("clip_model"))
    clip_m = OfflineClipImageMetric(clip_path)

    all_cases = dev6["cases"]
    selected_cases = [c for c in all_cases if c["id"] in ("dev_mo2", "dev_mc1")] if mode == "smoke" else all_cases
    prompt_keys = ("s2_prompt",) if mode == "smoke" else ("s1_prompt", "s2_prompt")

    mech_rows: list[dict[str, Any]] = []
    ladder_rows: list[dict[str, Any]] = []
    drift_summary_rows: list[dict[str, Any]] = []
    source_stats_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        pipe, load_info = load_qwen_pipeline(str(qwen_path), device=lease.torch_device)
        dev = torch.device(lease.torch_device)
        rt = PerRefQwenSCARuntime(pipe, height=512, width=512, cfg=4.0)

        # Selective production capture calls for Late50: steps 15..27 (step 14 is fresh refresh!).
        # Step 8 is also included ONLY in a separate diagnostic dict when testing StaticStep8 if needed.
        late50_calls = _calls_for_steps(range(15, 28), branches=2)
        static8_plus_calls = late50_calls | _calls_for_steps((8,), branches=2)

        for case in selected_cases:
            cid = case["id"]
            imgs = [rec["image"] for rec in case["images"]]
            hashes = [rec["rgb_sha"] for rec in case["images"]]
            k_refs = len(imgs)

            # Build Source Late50 BF16 bank (and pinned copy + INT8 copy) + populate C1/C2-ViT
            fe_cache = QwenZeroDriftFrontendCache()
            _, src_bank_bf16, src_st = rt.generate(
                imgs,
                case["p1_prompt"],
                image_hashes=hashes,
                schedule=build_qwen_schedule("Native", k_refs),
                supply_mode="native",
                capture_cross_calls=static8_plus_calls,
                capture_dtype="bf16",
                frontend_cache=fe_cache,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                populate_frontend_cache=True,
                seed=0,
            )
            assert src_bank_bf16 is not None
            # Production Late50-only byte count excludes optional diagnostic step 8
            late50_only_bytes = sum(
                (val.compressed_bytes if hasattr(val, "compressed_bytes") else (val[0].numel() * 2 + val[1].numel() * 2))
                for (c_idx, _, _), val in src_bank_bf16.entries.items()
                if c_idx in late50_calls
            )
            src_bank_i8 = src_bank_bf16.to_int8_copy(group_size=32)
            late50_i8_bytes = sum(
                val.compressed_bytes
                for (c_idx, _, _), val in src_bank_i8.entries.items()
                if c_idx in late50_calls
            )
            source_stats_rows.append(
                {
                    "case_id": cid,
                    "k_refs": k_refs,
                    "source_total_s": round(src_st["timings"]["total_request_s"], 3),
                    "source_denoise_s": round(src_st["timings"]["denoise_s"], 3),
                    "late50_bf16_mib": round(late50_only_bytes / (1024**2), 2),
                    "late50_int8_mib": round(late50_i8_bytes / (1024**2), 2),
                    "compression_ratio": round(late50_only_bytes / max(1, late50_i8_bytes), 2),
                }
            )

            # Untimed early-step BF16 probe bank (steps 0, 2, 4, 8 cond) for Probe B telemetry
            _, drift_ref_bank, _ = rt.generate(
                imgs,
                case["p1_prompt"],
                image_hashes=hashes,
                schedule=build_qwen_schedule("Native", k_refs),
                supply_mode="native",
                capture_cross_calls={0, 4, 8, 16},
                capture_dtype="bf16",
                seed=0,
            )

            for pkey in prompt_keys:
                prompt = case[pkey]
                img_nat, _, st_nat = rt.generate(
                    imgs,
                    prompt,
                    image_hashes=hashes,
                    schedule=build_qwen_schedule("Native", k_refs),
                    supply_mode="native",
                    drift_reference_bank=drift_ref_bank,
                    drift_probe_steps=(0, 2, 4, 8),
                    seed=0,
                )
                assert img_nat is not None
                d_agg = aggregate_drift_records(st_nat.get("drift_records", []))
                drift_summary_rows.append({"case_id": cid, "prompt_key": pkey, "k_refs": k_refs, **d_agg})

                # Part A: Mechanism quality controls
                mech_arms = [
                    ("Within-Late50", "native", None),
                    ("Cross-SameStep-Late50", "resident", src_bank_bf16),
                    ("Cross-SameStep-Late25", "resident", src_bank_bf16),
                    ("Cross-StaticStep8-Late50", "resident", src_bank_bf16),
                    ("MixedFresh-Ref0Cross-Ref1Fresh-Late50", "resident", src_bank_bf16),
                ]
                mech_rows.append(
                    {
                        "case_id": cid,
                        "prompt_key": pkey,
                        "k_refs": k_refs,
                        "arm": "Native",
                        "psnr": 999.0,
                        "ssim": 1.0,
                        "lpips": 0.0,
                        "clip_sim": 1.0,
                        "denoise_s": round(st_nat["timings"]["denoise_s"], 3),
                        "total_s": round(st_nat["timings"]["total_request_s"], 3),
                        "mac_speedup": 1.0,
                    }
                )
                img_res_bf16 = None
                for arm_name, sup_mode, bank in mech_arms:
                    img_c, _, st_c = rt.generate(
                        imgs,
                        prompt,
                        image_hashes=hashes,
                        schedule=build_qwen_schedule(arm_name, k_refs),
                        supply_mode=sup_mode,  # type: ignore[arg-type]
                        cross_bank=bank,
                        seed=0,
                    )
                    assert img_c is not None
                    if arm_name == "Cross-SameStep-Late50":
                        img_res_bf16 = img_c
                    qm = compute_image_metrics(img_nat, img_c, lpips_metric=lpips_m, clip_metric=clip_m)
                    mech_rows.append(
                        {
                            "case_id": cid,
                            "prompt_key": pkey,
                            "k_refs": k_refs,
                            "arm": arm_name,
                            "psnr": round(float(qm["psnr"]), 3),
                            "ssim": round(float(qm["ssim"]), 4),
                            "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                            "clip_sim": None if qm["clip_sim"] is None else round(float(qm["clip_sim"]), 4),
                            "denoise_s": round(st_c["timings"]["denoise_s"], 3),
                            "total_s": round(st_c["timings"]["total_request_s"], 3),
                            "mac_speedup": round(st_c["theoretical_macs_speedup"], 3),
                            "resident_mode": st_c["resident_mode"],
                        }
                    )
                    clean_cuda(dev)

                # Part B: 4-tier system supply ladder on s2_prompt (Late50 + C1+C2-ViT)
                if pkey == "s2_prompt":
                    nat_tot = float(st_nat["timings"]["total_request_s"])
                    ladder_rows.append(
                        {
                            "case_id": cid,
                            "k_refs": k_refs,
                            "tier": "Native",
                            "denoise_s": round(st_nat["timings"]["denoise_s"], 3),
                            "resident_compute_s": round(st_nat["timings"]["denoise_s"], 3),
                            "total_s": round(nat_tot, 3),
                            "e2e_speedup": 1.0,
                            "h2d_mib": 0.0,
                            "h2d_sync_wait_s": 0.0,
                            "peak_vram_mib": round(st_nat["peak_vram_mib"], 1),
                            "lpips_vs_native": 0.0,
                            "lpips_vs_resident_bf16": 0.0 if img_res_bf16 is None else compute_image_metrics(img_res_bf16, img_nat, lpips_metric=lpips_m)["lpips"],
                        }
                    )
                    tiers = [
                        ("Resident-BF16", "resident", src_bank_bf16),
                        ("Sync-H2D-BF16", "sync_h2d_bf16", src_bank_bf16),
                        ("Async-H2D-BF16", "async_h2d_bf16", src_bank_bf16),
                        ("Async-H2D-INT8-Fused", "async_h2d_int8", src_bank_i8),
                    ]
                    sched_l50 = build_qwen_schedule("Cross-SameStep-Late50", k_refs)
                    for tier_lbl, sup_mode, bank in tiers:
                        fe_cache.reset_stats()
                        img_t, _, st_t = rt.generate(
                            imgs,
                            prompt,
                            image_hashes=hashes,
                            schedule=sched_l50,
                            supply_mode=sup_mode,  # type: ignore[arg-type]
                            cross_bank=bank,
                            frontend_cache=fe_cache,
                            use_c1_cache=True,
                            use_c2_vit_cache=True,
                            populate_frontend_cache=False,
                            seed=0,
                        )
                        assert img_t is not None
                        qm_nat = compute_image_metrics(img_nat, img_t, lpips_metric=lpips_m, clip_metric=clip_m)
                        qm_res = (
                            compute_image_metrics(img_res_bf16, img_t, lpips_metric=lpips_m)
                            if img_res_bf16 is not None
                            else {"psnr": 999.0, "lpips": 0.0}
                        )
                        tot_t = float(st_t["timings"]["total_request_s"])
                        ladder_rows.append(
                            {
                                "case_id": cid,
                                "k_refs": k_refs,
                                "tier": tier_lbl,
                                "denoise_s": round(st_t["timings"]["denoise_s"], 3),
                                "resident_compute_s": round(st_t["resident_compute_s"], 3),
                                "total_s": round(tot_t, 3),
                                "e2e_speedup": round(nat_tot / max(1e-6, tot_t), 3),
                                "h2d_mib": round(st_t["h2d_bytes"] / (1024**2), 2),
                                "h2d_sync_wait_s": round(st_t["timings"]["h2d_sync_wait_s"], 4),
                                "peak_vram_mib": round(st_t["peak_vram_mib"], 1),
                                "resident_mode": st_t["resident_mode"],
                                "full_resident_fits_hbm": st_t["full_resident_fits_hbm"],
                                "psnr_vs_native": round(float(qm_nat["psnr"]), 3),
                                "lpips_vs_native": None if qm_nat["lpips"] is None else round(float(qm_nat["lpips"]), 4),
                                "clip_vs_native": None if qm_nat["clip_sim"] is None else round(float(qm_nat["clip_sim"]), 4),
                                "psnr_vs_resident_bf16": round(float(qm_res["psnr"]), 3),
                                "lpips_vs_resident_bf16": None if qm_res["lpips"] is None else round(float(qm_res["lpips"]), 4),
                            }
                        )
                        clean_cuda(dev)

            src_bank_bf16.clear()
            src_bank_i8.clear()
            drift_ref_bank.clear()
            clean_cuda(dev)

        del pipe
        clean_cuda(dev)

    # Aggregate Part A & Part B
    mech_summary: list[dict[str, Any]] = []
    for arm_name in dict.fromkeys(r["arm"] for r in mech_rows):
        sub = [r for r in mech_rows if r["arm"] == arm_name]
        lp_vals = [r["lpips"] for r in sub if r["lpips"] is not None]
        pass_05 = sum(1 for x in lp_vals if x <= 0.05)
        mech_summary.append(
            {
                "arm": arm_name,
                "n": len(sub),
                "mean_psnr": round(statistics.mean(r["psnr"] for r in sub), 3),
                "mean_ssim": round(statistics.mean(r["ssim"] for r in sub), 4),
                "mean_lpips": round(statistics.mean(lp_vals), 4) if lp_vals else None,
                "lpips_le_005": f"{pass_05}/{len(lp_vals)}",
                "mean_mac_speedup": round(statistics.mean(r["mac_speedup"] for r in sub), 3),
                "mean_denoise_s": round(statistics.mean(r["denoise_s"] for r in sub), 3),
            }
        )

    ladder_summary: list[dict[str, Any]] = []
    for tier_name in dict.fromkeys(r["tier"] for r in ladder_rows):
        sub = [r for r in ladder_rows if r["tier"] == tier_name]
        lp_vals = [r["lpips_vs_native"] for r in sub if r["lpips_vs_native"] is not None]
        ladder_summary.append(
            {
                "tier": tier_name,
                "n": len(sub),
                "mean_denoise_s": round(statistics.mean(r["denoise_s"] for r in sub), 3),
                "mean_total_s": round(statistics.mean(r["total_s"] for r in sub), 3),
                "mean_e2e_speedup": round(statistics.mean(r["e2e_speedup"] for r in sub), 3),
                "mean_h2d_mib": round(statistics.mean(r["h2d_mib"] for r in sub), 2),
                "mean_h2d_wait_s": round(statistics.mean(r["h2d_sync_wait_s"] for r in sub), 4),
                "max_peak_vram_mib": round(max(r["peak_vram_mib"] for r in sub), 1),
                "mean_lpips": round(statistics.mean(lp_vals), 4) if lp_vals else None,
            }
        )

    payload = {
        "shard": "S2",
        "status": "ok",
        "mode": mode,
        "finished_at": utc_now(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "gpu": lease.info_before,
        "load_info": load_info,
        "source_build_stats": source_stats_rows,
        "mechanism_summary": mech_summary,
        "mechanism_rows": mech_rows,
        "ladder_summary": ladder_summary,
        "ladder_rows": ladder_rows,
        "drift_telemetry": drift_summary_rows,
        "env": env_info,
    }

    lines = [
        "# S2: Qwen-Image-Edit-2509 Late50 Mechanism Controls & 4-Tier System Supply Ladder",
        "",
        f"- **GPU**: `{lease.info_before['name']}` | **Cases**: `{len(selected_cases)}` | **Prompts/case**: `{len(prompt_keys)}`",
        "",
        "## Part A: Mechanism Quality Controls (vs Native)",
        "",
        "| Arm | N | Mean PSNR | Mean SSIM | Mean LPIPS | LPIPS<=0.05 | MAC Speedup | Denoise(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in mech_summary:
        lp_s = f"{r['mean_lpips']:.4f}" if r["mean_lpips"] is not None else "n/a"
        lines.append(f"| {r['arm']} | {r['n']} | {r['mean_psnr']:.3f} | {r['mean_ssim']:.4f} | {lp_s} | {r['lpips_le_005']} | {r['mean_mac_speedup']:.3f}x | {r['mean_denoise_s']:.3f} |")
    lines.extend(["", "## Part B: 4-Tier Supply Ladder (`Cross-SameStep-Late50` + `C1+C2-ViT` on `s2_prompt`)", "", "| Tier | N | Denoise(s) | Total(s) | E2E Speedup | H2D (MiB) | Sync Wait(s) | Max VRAM(MiB) | Mean LPIPS |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in ladder_summary:
        lp_s = f"{r['mean_lpips']:.4f}" if r["mean_lpips"] is not None else "n/a"
        lines.append(f"| {r['tier']} | {r['n']} | {r['mean_denoise_s']:.3f} | {r['mean_total_s']:.3f} | {r['mean_e2e_speedup']:.3f}x | {r['mean_h2d_mib']:.1f} | {r['mean_h2d_wait_s']:.4f} | {r['max_peak_vram_mib']:.1f} | {lp_s} |")

    write_shard_outputs(out_dir, payload, "\n".join(lines))
    return payload
