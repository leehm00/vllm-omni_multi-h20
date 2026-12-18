# SPDX-License-Identifier: Apache-2.0
"""Shard S5: Probe C (single-ref swap coupling sweep + Old-Asset Ghosting) & Probe E (attention decay & retirement)."""

from __future__ import annotations

import gc
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .common import clean_cuda, load_multiref_bundle, load_waterfall_bundle, skipped_shard_result, write_shard_outputs
from .contract import SCARefPlan
from .env_paths import GpuLease, discover_environment, find_clip_model, find_flux2_model, find_qwen_model, utc_now
from .flux2_runtime import load_flux2_pipeline, run_flux2_request
from .metrics import OfflineClipImageMetric, OfflineLpipsMetric, compute_image_metrics
from .qwen_runtime import PerRefQwenSCARuntime, build_qwen_schedule, build_qwen_swap_schedule, load_qwen_pipeline


def _color_shift_stats(ref: Image.Image, cand: Image.Image) -> dict[str, float]:
    a = np.asarray(ref.convert("RGB"), dtype=np.float32)
    b = np.asarray(cand.convert("RGB"), dtype=np.float32)
    return {
        "delta_rgb_mean_abs": float(np.abs(a.mean(axis=(0, 1)) - b.mean(axis=(0, 1))).max()),
        "delta_rgb_std_abs": float(np.abs(a.std(axis=(0, 1)) - b.std(axis=(0, 1))).max()),
    }


def _summarize_attn_mass(records: list[dict[str, Any]], steps_total: int) -> dict[str, Any]:
    early_end = max(1, steps_total // 4)
    late_start = max(1, (steps_total * 3) // 4)
    by_bucket: dict[str, dict[int, list[float]]] = {"early": {}, "mid": {}, "late": {}}
    for rec in records:
        s = int(rec["step"])
        bucket = "early" if s < early_end else ("late" if s >= late_start else "mid")
        for rk, val in rec["masses"].items():
            by_bucket[bucket].setdefault(int(rk), []).append(float(val))
    summary = {
        b: {str(rk): round(statistics.mean(vals), 5) for rk, vals in sorted(d.items())}
        for b, d in by_bucket.items()
    }
    late_means = summary["late"]
    min_ref = min(late_means, key=lambda k: late_means[k]) if late_means else "0"
    return {"by_stage": summary, "lowest_late_ref": int(min_ref)}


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
        return skipped_shard_result("S5", "Neither Qwen-2509/2511 nor FLUX.2-klein-4B found", out_dir, env_info)

    wf = load_waterfall_bundle()
    dev6 = {c["id"]: c for c in load_multiref_bundle("multiref_dev6")["cases"]}
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    swap_targets = wf["swap_pairs"][:1] if mode == "smoke" else wf["swap_pairs"]
    retire_case_ids = ["dev_mo2"] if mode == "smoke" else ["dev_mo2", "dev_mc1"]

    probe_c_rows: list[dict[str, Any]] = []
    probe_e_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)

        # ------------------- Model 1: Qwen-Image-Edit-2509 -------------------
        if qwen_path is not None:
            pipe_q, _ = load_qwen_pipeline(str(qwen_path), device=lease.torch_device)
            rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)

            # Probe C: Swap coupling sweep
            all_calls = {c for c in range(28 * 2)}
            for sp in swap_targets:
                k_refs = int(sp["k"])
                orig_nodes = [sp["A"], sp["B"]] if k_refs == 2 else [sp["A"], sp["B"], sp["C"]]
                orig_imgs = [n["variants"]["512"]["image"] for n in orig_nodes]
                orig_hashes = [n["variants"]["512"]["rgb_sha"] for n in orig_nodes]
                _, src_bank_q, _ = rt_q.generate(
                    orig_imgs,
                    sp["prompt_round1"],
                    image_hashes=orig_hashes,
                    schedule=build_qwen_schedule("Native", k_refs),
                    capture_cross_calls=all_calls,
                    capture_dtype="bf16",
                    seed=0,
                )
                assert src_bank_q is not None

                directions = (
                    [("tail_swap", [sp["A"], sp["B_prime"]] if k_refs == 2 else [sp["A"], sp["B"], sp["C_prime"]], sp["B"] if k_refs == 2 else sp["C"], sp["B_prime"] if k_refs == 2 else sp["C_prime"], tuple(range(k_refs - 1)))]
                    if mode == "smoke"
                    else [
                        ("tail_swap", [sp["A"], sp["B_prime"]] if k_refs == 2 else [sp["A"], sp["B"], sp["C_prime"]], sp["B"] if k_refs == 2 else sp["C"], sp["B_prime"] if k_refs == 2 else sp["C_prime"], tuple(range(k_refs - 1))),
                        ("head_swap", [sp["A_prime"], sp["B"]] if k_refs == 2 else [sp["A_prime"], sp["B"], sp["C"]], sp["A"], sp["A_prime"], tuple(range(1, k_refs))),
                    ]
                )
                for dir_lbl, sw_nodes, old_node, new_node, unchanged_refs in directions:
                    swap_prompt = sp["head_swap_prompt"] if dir_lbl == "head_swap" else sp["tail_swap_prompt"]
                    sw_imgs = [n["variants"]["512"]["image"] for n in sw_nodes]
                    sw_hashes = [n["variants"]["512"]["rgb_sha"] for n in sw_nodes]
                    old_img = old_node["variants"]["512"]["image"]
                    new_img = new_node["variants"]["512"]["image"]

                    nat_im, _, nat_st = rt_q.generate(
                        sw_imgs, swap_prompt, image_hashes=sw_hashes, schedule=build_qwen_schedule("Native", k_refs), seed=0
                    )
                    assert nat_im is not None
                    clip_old_nat = clip_m(nat_im, old_img)
                    clip_new_nat = clip_m(nat_im, new_img)
                    probe_c_rows.append(
                        {
                            "model": "qwen-2509",
                            "swap_id": sp["swap_id"],
                            "k": k_refs,
                            "direction": dir_lbl,
                            "recompute_pct": 100,
                            "psnr": 999.0,
                            "ssim": 1.0,
                            "lpips": 0.0,
                            "ghost_delta_clip": 0.0,
                            "new_ref_delta_clip": 0.0,
                            "mac_speedup": 1.0,
                            "total_s": round(nat_st["timings"]["total_request_s"], 3),
                        }
                    )
                    for pct, n_layers in ((0, 0), (15, 9), (30, 18)):
                        sched_sw = build_qwen_swap_schedule(
                            k_refs,
                            unchanged_refs,
                            recompute_layers=range(0, n_layers),
                            reuse_start=14,
                            name=f"Swap-{pct}pct",
                        )
                        sw_im, _, sw_st = rt_q.generate(
                            sw_imgs,
                            swap_prompt,
                            image_hashes=sw_hashes,
                            schedule=sched_sw,
                            supply_mode="resident",
                            cross_bank=src_bank_q,
                            seed=0,
                        )
                        assert sw_im is not None
                        qm = compute_image_metrics(nat_im, sw_im, lpips_metric=lpips_m)
                        c_old = clip_m(sw_im, old_img)
                        c_new = clip_m(sw_im, new_img)
                        probe_c_rows.append(
                            {
                                "model": "qwen-2509",
                                "swap_id": sp["swap_id"],
                                "k": k_refs,
                                "direction": dir_lbl,
                                "recompute_pct": pct,
                                "psnr": round(float(qm["psnr"]), 3),
                                "ssim": round(float(qm["ssim"]), 4),
                                "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                                "ghost_delta_clip": round(c_old - clip_old_nat, 4) if (c_old is not None and clip_old_nat is not None) else None,
                                "new_ref_delta_clip": round(c_new - clip_new_nat, 4) if (c_new is not None and clip_new_nat is not None) else None,
                                "mac_speedup": round(sw_st["theoretical_macs_speedup"], 3),
                                "total_s": round(sw_st["timings"]["total_request_s"], 3),
                            }
                        )
                        clean_cuda(dev)
                src_bank_q.clear()

            # Probe E: Attention decay + final-25% retirement on Qwen
            for cid in retire_case_ids:
                c = dev6[cid]
                imgs = [r["image"] for r in c["images"]]
                hashes = [r["rgb_sha"] for r in c["images"]]
                k_refs = len(imgs)
                nat_im, _, nat_st = rt_q.generate(
                    imgs,
                    c["s2_prompt"],
                    image_hashes=hashes,
                    schedule=build_qwen_schedule("Native", k_refs),
                    measure_noisy_to_ref_attn=True,
                    seed=0,
                )
                assert nat_im is not None
                attn_sum = _summarize_attn_mass(nat_st["attn_mass_records"], steps_total=28)
                ret_ref = int(attn_sum["lowest_late_ref"])
                ret_sched = build_qwen_schedule("Native", k_refs, retire_steps_by_ref={ret_ref: 21})
                ret_im, _, ret_st = rt_q.generate(imgs, c["s2_prompt"], image_hashes=hashes, schedule=ret_sched, seed=0)
                assert ret_im is not None
                qm = compute_image_metrics(nat_im, ret_im, lpips_metric=lpips_m, clip_metric=clip_m)
                probe_e_rows.append(
                    {
                        "model": "qwen-2509",
                        "case_id": cid,
                        "k_refs": k_refs,
                        "retired_ref_idx": ret_ref,
                        "retire_step": 21,
                        "attn_summary": attn_sum["by_stage"],
                        "psnr": round(float(qm["psnr"]), 3),
                        "ssim": round(float(qm["ssim"]), 4),
                        "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                        "clip_sim": None if qm["clip_sim"] is None else round(float(qm["clip_sim"]), 4),
                        **_color_shift_stats(nat_im, ret_im),
                        "mac_speedup": round(ret_st["theoretical_macs_speedup"], 3),
                        "denoise_s": round(ret_st["timings"]["denoise_s"], 3),
                        "native_denoise_s": round(nat_st["timings"]["denoise_s"], 3),
                    }
                )
                clean_cuda(dev)

            del pipe_q, rt_q
            gc.collect()
            clean_cuda(dev)

        # ------------------- Model 2: FLUX.2-klein-4B -------------------
        if flux2_path is not None:
            pipe_f, _ = load_flux2_pipeline(str(flux2_path), device=lease.torch_device)
            for sp in swap_targets:
                k_refs = int(sp["k"])
                orig_nodes = [sp["A"], sp["B"]] if k_refs == 2 else [sp["A"], sp["B"], sp["C"]]
                orig_imgs = [n["variants"]["512"]["image"] for n in orig_nodes]
                orig_hashes = [n["variants"]["512"]["rgb_sha"] for n in orig_nodes]
                src_bank_f = run_flux2_request(
                    pipe_f,
                    images=orig_imgs,
                    image_hashes=orig_hashes,
                    prompt=sp["prompt_round1"],
                    height=512,
                    width=512,
                    num_inference_steps=4,
                    seed=0,
                    capture_steps=(2, 3),
                    capture_dtype="bf16",
                )["capture_bank"]
                assert src_bank_f is not None

                directions = (
                    [("tail_swap", [sp["A"], sp["B_prime"]] if k_refs == 2 else [sp["A"], sp["B"], sp["C_prime"]], sp["B"] if k_refs == 2 else sp["C"], sp["B_prime"] if k_refs == 2 else sp["C_prime"], tuple(range(k_refs - 1)))]
                    if mode == "smoke"
                    else [
                        ("tail_swap", [sp["A"], sp["B_prime"]] if k_refs == 2 else [sp["A"], sp["B"], sp["C_prime"]], sp["B"] if k_refs == 2 else sp["C"], sp["B_prime"] if k_refs == 2 else sp["C_prime"], tuple(range(k_refs - 1))),
                        ("head_swap", [sp["A_prime"], sp["B"]] if k_refs == 2 else [sp["A_prime"], sp["B"], sp["C"]], sp["A"], sp["A_prime"], tuple(range(1, k_refs))),
                    ]
                )
                for dir_lbl, sw_nodes, old_node, new_node, unchanged_refs in directions:
                    swap_prompt = sp["head_swap_prompt"] if dir_lbl == "head_swap" else sp["tail_swap_prompt"]
                    sw_imgs = [n["variants"]["512"]["image"] for n in sw_nodes]
                    sw_hashes = [n["variants"]["512"]["rgb_sha"] for n in sw_nodes]
                    old_img = old_node["variants"]["512"]["image"]
                    new_img = new_node["variants"]["512"]["image"]
                    nat_r = run_flux2_request(
                        pipe_f, images=sw_imgs, image_hashes=sw_hashes, prompt=swap_prompt, height=512, width=512, num_inference_steps=4, seed=0
                    )
                    clip_old_nat = clip_m(nat_r["image"], old_img)
                    clip_new_nat = clip_m(nat_r["image"], new_img)
                    probe_c_rows.append(
                        {
                            "model": "flux2-klein-4b",
                            "swap_id": sp["swap_id"],
                            "k": k_refs,
                            "direction": dir_lbl,
                            "recompute_pct": 100,
                            "psnr": 999.0,
                            "ssim": 1.0,
                            "lpips": 0.0,
                            "ghost_delta_clip": 0.0,
                            "new_ref_delta_clip": 0.0,
                            "mac_speedup": 1.0,
                            "total_s": round(nat_r["timings"]["total_request_s"], 4),
                        }
                    )
                    for pct, n_layers in ((0, 0), (15, 4), (30, 8)):
                        pls = {
                            k: SCARefPlan(
                                ref_idx=k,
                                ref_sha256=sw_hashes[k],
                                reuse_steps=(2, 3) if k in unchanged_refs else (),
                                recompute_layers=tuple(range(0, n_layers)) if k in unchanged_refs else (),
                                source_round=0,
                            )
                            for k in range(k_refs)
                        }
                        sw_r = run_flux2_request(
                            pipe_f,
                            images=sw_imgs,
                            image_hashes=sw_hashes,
                            prompt=swap_prompt,
                            height=512,
                            width=512,
                            num_inference_steps=4,
                            seed=0,
                            plans=pls,
                            supply_mode="resident",
                            cross_bank=src_bank_f,
                        )
                        qm = compute_image_metrics(nat_r["image"], sw_r["image"], lpips_metric=lpips_m)
                        c_old = clip_m(sw_r["image"], old_img)
                        c_new = clip_m(sw_r["image"], new_img)
                        probe_c_rows.append(
                            {
                                "model": "flux2-klein-4b",
                                "swap_id": sp["swap_id"],
                                "k": k_refs,
                                "direction": dir_lbl,
                                "recompute_pct": pct,
                                "psnr": round(float(qm["psnr"]), 3),
                                "ssim": round(float(qm["ssim"]), 4),
                                "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                                "ghost_delta_clip": round(c_old - clip_old_nat, 4) if (c_old is not None and clip_old_nat is not None) else None,
                                "new_ref_delta_clip": round(c_new - clip_new_nat, 4) if (c_new is not None and clip_new_nat is not None) else None,
                                "mac_speedup": round(sw_r["theoretical_macs_speedup"], 3),
                                "total_s": round(sw_r["timings"]["total_request_s"], 4),
                            }
                        )
                        clean_cuda(dev)
                src_bank_f.clear()

            # Probe E on FLUX.2: attention decay + final-step (step 3) retirement
            for cid in retire_case_ids:
                c = dev6[cid]
                imgs = [r["image"] for r in c["images"]]
                hashes = [r["rgb_sha"] for r in c["images"]]
                k_refs = len(imgs)
                nat_r = run_flux2_request(
                    pipe_f,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=c["s2_prompt"],
                    height=512,
                    width=512,
                    num_inference_steps=4,
                    seed=0,
                    measure_noisy_to_ref_attn=True,
                )
                attn_sum = _summarize_attn_mass(nat_r["attn_mass_records"], steps_total=4)
                ret_ref = int(attn_sum["lowest_late_ref"])
                pls_ret = {
                    k: SCARefPlan(ref_idx=k, ref_sha256=hashes[k], retire_step=3 if k == ret_ref else None)
                    for k in range(k_refs)
                }
                ret_r = run_flux2_request(
                    pipe_f,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=c["s2_prompt"],
                    height=512,
                    width=512,
                    num_inference_steps=4,
                    seed=0,
                    plans=pls_ret,
                )
                qm = compute_image_metrics(nat_r["image"], ret_r["image"], lpips_metric=lpips_m, clip_metric=clip_m)
                probe_e_rows.append(
                    {
                        "model": "flux2-klein-4b",
                        "case_id": cid,
                        "k_refs": k_refs,
                        "retired_ref_idx": ret_ref,
                        "retire_step": 3,
                        "attn_summary": attn_sum["by_stage"],
                        "psnr": round(float(qm["psnr"]), 3),
                        "ssim": round(float(qm["ssim"]), 4),
                        "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                        "clip_sim": None if qm["clip_sim"] is None else round(float(qm["clip_sim"]), 4),
                        **_color_shift_stats(nat_r["image"], ret_r["image"]),
                        "mac_speedup": round(ret_r["theoretical_macs_speedup"], 3),
                        "denoise_s": round(ret_r["timings"]["denoise_s"], 4),
                        "native_denoise_s": round(nat_r["timings"]["denoise_s"], 4),
                    }
                )
                clean_cuda(dev)

            del pipe_f
            clean_cuda(dev)

    payload = {
        "shard": "S5",
        "status": "ok",
        "mode": mode,
        "finished_at": utc_now(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "gpu": lease.info_before,
        "probe_c_swap": probe_c_rows,
        "probe_e_retire": probe_e_rows,
        "env": env_info,
    }

    lines = [
        "# S5: Probe C (Swap Coupling & Old-Asset Ghosting) & Probe E (Late Retirement & Sink Audit)",
        "",
        "## Probe C: Single-Ref Swap Coupling Sweep (`0% / 15% / 30% / 100%` Recompute Layers)",
        "",
        "| Model | Swap | K | Dir | Recompute % | PSNR | LPIPS | Ghost dCLIP | NewRef dCLIP | MAC Speedup | Total(s) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in probe_c_rows:
        lp = f"{r['lpips']:.4f}" if r["lpips"] is not None else "n/a"
        gd = f"{r['ghost_delta_clip']:+.4f}" if r["ghost_delta_clip"] is not None else "n/a"
        nd = f"{r['new_ref_delta_clip']:+.4f}" if r["new_ref_delta_clip"] is not None else "n/a"
        lines.append(
            f"| {r['model']} | {r['swap_id']} | {r['k']} | {r['direction']} | {r['recompute_pct']}% | "
            f"{r['psnr']:.3f} | {lp} | {gd} | {nd} | {r['mac_speedup']:.3f}x | {r['total_s']:.3f} |"
        )
    lines.extend(["", "## Probe E: Final-25% Least-Attended Ref Retirement & Global Sink Shift", "", "| Model | Case | K | Retired Ref | Step | PSNR | LPIPS | RGB Mean Shift | RGB Std Shift | MAC Speedup |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in probe_e_rows:
        lp = f"{r['lpips']:.4f}" if r["lpips"] is not None else "n/a"
        lines.append(
            f"| {r['model']} | {r['case_id']} | {r['k_refs']} | {r['retired_ref_idx']} | {r['retire_step']} | "
            f"{r['psnr']:.3f} | {lp} | {r['delta_rgb_mean_abs']:.2f} | {r['delta_rgb_std_abs']:.2f} | {r['mac_speedup']:.3f}x |"
        )

    write_shard_outputs(out_dir, payload, "\n".join(lines))
    return payload
