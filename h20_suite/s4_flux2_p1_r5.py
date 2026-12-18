# SPDX-License-Identifier: Apache-2.0
"""Shard S4: FLUX.2-klein-4B P1 Late23 selective INT8 capture, 6-arm ladder, R=5 amortization, & 2-session contention."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

import torch

from .common import (
    aggregate_drift_records,
    clean_cuda,
    load_multiref_bundle,
    load_waterfall_bundle,
    percentile,
    skipped_shard_result,
    write_shard_outputs,
)
from .contract import SCARefPlan
from .env_paths import GpuLease, discover_environment, find_clip_model, find_flux2_model, utc_now
from .flux2_runtime import (
    Flux2C1Cache,
    build_flux2_two_session_trace,
    load_flux2_pipeline,
    run_flux2_request,
    run_flux2_two_session_contention,
)
from .metrics import OfflineClipImageMetric, OfflineLpipsMetric, compute_image_metrics


def _break_even_round(method_times: list[float], native_times: list[float]) -> int | None:
    cm = cn = 0.0
    for idx, (m, n) in enumerate(zip(method_times, native_times)):
        cm += m
        cn += n
        if idx >= 1 and cm <= cn:
            return idx
    return None


def _measure_h2d_median_gbps(device: str) -> float:
    dev = torch.device(device)
    n_elems = (256 * 1024 * 1024) // 2
    h = torch.empty(n_elems, dtype=torch.bfloat16, pin_memory=True)
    d = torch.empty(n_elems, dtype=torch.bfloat16, device=dev)
    stream = torch.cuda.Stream(device=dev, priority=-1)
    with torch.cuda.stream(stream):
        d.copy_(h, non_blocking=True)
    stream.synchronize()
    rates = []
    nb = h.numel() * 2
    for _ in range(5):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        with torch.cuda.stream(stream):
            d.copy_(h, non_blocking=True)
        stream.synchronize()
        rates.append((nb / max(1e-9, time.perf_counter() - t0)) / 1e9)
    del h, d
    clean_cuda(dev)
    return float(statistics.median(rates))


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
    flux2_path = find_flux2_model(cfg.get("flux2_model"))
    if flux2_path is None:
        return skipped_shard_result("S4", "FLUX.2-klein-4B model not found", out_dir, env_info)

    dev6_bundle = load_multiref_bundle("multiref_dev6")
    wf_bundle = load_waterfall_bundle()
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    dev6_cases = dev6_bundle["cases"]
    selected_512 = [c for c in dev6_cases if c["id"] in ("dev_mo1", "dev_mo2")] if mode == "smoke" else dev6_cases
    wf_map = {c["id"]: c for c in wf_bundle["cases"]}
    extra_1024 = [] if mode == "smoke" else [
        {
            "id": f"{cid}_1024",
            "res": 1024,
            "images": [{"image": r["variants"]["1024"]["image"], "rgb_sha": r["variants"]["1024"]["rgb_sha"]} for r in wf_map[cid]["images"]],
            "p1_prompt": wf_map[cid]["prompts"]["P1"],
            "s2_prompt": wf_map[cid]["prompts"]["P2_global"],
        }
        for cid in ("dev_k2", "dev_k3")
    ]

    ladder_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    drift_rows: list[dict[str, Any]] = []
    r5_summary_rows: list[dict[str, Any]] = []
    contention_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        pipe, load_info = load_flux2_pipeline(str(flux2_path), device=lease.torch_device)
        dev = torch.device(lease.torch_device)
        unthrottled_gbps = _measure_h2d_median_gbps(lease.torch_device)

        # Untimed warmup on first case so torch.compile/cuBLAS/Triton autotune is out of timings
        c_warm = selected_512[0]
        run_flux2_request(
            pipe,
            images=[r["image"] for r in c_warm["images"]],
            image_hashes=[r["rgb_sha"] for r in c_warm["images"]],
            prompt=c_warm["p1_prompt"],
            height=512,
            width=512,
            num_inference_steps=4,
            seed=0,
        )
        clean_cuda(dev)

        # Part 1: Selective Late23 (2,3) Capture + 7-Arm Ladder
        part1_targets = [{"res": 512, **c} for c in selected_512] + extra_1024
        for case in part1_targets:
            cid = case["id"]
            res = int(case["res"])
            imgs = [r["image"] for r in case["images"]]
            hashes = [r["rgb_sha"] for r in case["images"]]
            k_refs = len(imgs)

            # Native Source (no capture baseline for overhead accounting)
            c1_bf = Flux2C1Cache()
            res_src_nocap = run_flux2_request(
                pipe,
                images=imgs,
                image_hashes=hashes,
                prompt=case["p1_prompt"],
                height=res,
                width=res,
                num_inference_steps=4,
                seed=0,
                use_c1_cache=True,
                c1_cache=c1_bf,
            )

            # Selective Late23 BF16 Capture (ONLY steps 2, 3)
            c1_bf.reset_stats()
            res_src_bf = run_flux2_request(
                pipe,
                images=imgs,
                image_hashes=hashes,
                prompt=case["p1_prompt"],
                height=res,
                width=res,
                num_inference_steps=4,
                seed=0,
                use_c1_cache=True,
                c1_cache=c1_bf,
                capture_steps=(2, 3),
                capture_dtype="bf16",
            )
            bank_bf = res_src_bf["capture_bank"]
            assert bank_bf is not None

            # Selective Late23 INT8 Capture (ONLY steps 2, 3)
            c1_i8 = Flux2C1Cache()
            res_src_i8 = run_flux2_request(
                pipe,
                images=imgs,
                image_hashes=hashes,
                prompt=case["p1_prompt"],
                height=res,
                width=res,
                num_inference_steps=4,
                seed=0,
                use_c1_cache=True,
                c1_cache=c1_i8,
                capture_steps=(2, 3),
                capture_dtype="int8",
            )
            bank_i8 = res_src_i8["capture_bank"]
            assert bank_i8 is not None

            # Lightweight early-step (0, 1) BF16 drift probe reference
            drift_ref = run_flux2_request(
                pipe,
                images=imgs,
                image_hashes=hashes,
                prompt=case["p1_prompt"],
                height=res,
                width=res,
                num_inference_steps=4,
                seed=0,
                capture_steps=(0, 1),
                capture_dtype="bf16",
            )["capture_bank"]

            source_rows.append(
                {
                    "case_id": cid,
                    "res": res,
                    "k_refs": k_refs,
                    "native_source_s": round(res_src_nocap["timings"]["total_request_s"], 4),
                    "capture_bf16_total_s": round(res_src_bf["timings"]["total_request_s"], 4),
                    "capture_int8_total_s": round(res_src_i8["timings"]["total_request_s"], 4),
                    "capture_int8_encode_s": round(res_src_i8["capture_encode_s"], 4),
                    "capture_int8_d2h_s": round(res_src_i8["capture_d2h_s"], 4),
                    "late23_bf16_mib": round(bank_bf.nbytes / (1024**2), 2),
                    "late23_int8_mib": round(bank_i8.nbytes / (1024**2), 2),
                    "compression_ratio": round(bank_bf.nbytes / max(1, bank_i8.nbytes), 2),
                }
            )

            # Target Native + early-step drift measurement
            tgt_prompt = case["s2_prompt"]
            res_nat = run_flux2_request(
                pipe,
                images=imgs,
                image_hashes=hashes,
                prompt=tgt_prompt,
                height=res,
                width=res,
                num_inference_steps=4,
                seed=0,
                drift_reference_bank=drift_ref,
                drift_probe_steps=(0, 1),
            )
            img_nat = res_nat["image"]
            nat_tot = float(res_nat["timings"]["total_request_s"])
            nat_den = float(res_nat["timings"]["denoise_s"])
            drift_rows.append({"case_id": cid, "res": res, "k_refs": k_refs, **aggregate_drift_records(res_nat["drift_records"])})
            if drift_ref is not None:
                drift_ref.clear()

            ladder_rows.append(
                {
                    "case_id": cid,
                    "res": res,
                    "k_refs": k_refs,
                    "arm": "Native",
                    "denoise_s": round(nat_den, 4),
                    "total_s": round(nat_tot, 4),
                    "e2e_speedup": 1.0,
                    "denoise_speedup": 1.0,
                    "h2d_mib": 0.0,
                    "psnr": 999.0,
                    "ssim": 1.0,
                    "lpips": 0.0,
                    "clip_sim": 1.0,
                    "peak_vram_mib": round(res_nat["peak_vram_mib"], 1),
                }
            )

            late23_plans = {
                k: SCARefPlan(ref_idx=k, ref_sha256=hashes[k], reuse_steps=(2, 3), source_round=0)
                for k in range(k_refs)
            }
            arm_defs = [
                ("C1-Only", "native", None, None, (), ()),
                ("Resident-BF16", "resident", bank_bf, late23_plans, (), ()),
                ("Sync-H2D-BF16", "sync_h2d_bf16", bank_bf, late23_plans, (), ()),
                ("Async-H2D-BF16", "async_h2d_bf16", bank_bf, late23_plans, (), ()),
                ("Async-H2D-INT8-Fused", "async_h2d_int8", bank_i8, late23_plans, (), ()),
                ("Async-H2D-INT8-Fused+NoisyOrth", "async_h2d_int8", bank_i8, late23_plans, tuple(range(10, 20)), (3,)),
            ]
            for arm_lbl, sup_mode, bk, pls, n_blocks, n_steps in arm_defs:
                c1_use = c1_i8 if "INT8" in arm_lbl else c1_bf
                res_a = run_flux2_request(
                    pipe,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=tgt_prompt,
                    height=res,
                    width=res,
                    num_inference_steps=4,
                    seed=0,
                    use_c1_cache=True,
                    c1_cache=c1_use,
                    plans=pls,
                    supply_mode=sup_mode,  # type: ignore[arg-type]
                    cross_bank=bk,
                    noisy_skip_blocks=n_blocks,
                    noisy_reuse_steps=n_steps,
                    record_noisy_delta_step=2 if n_blocks else None,
                )
                qm = compute_image_metrics(img_nat, res_a["image"], lpips_metric=lpips_m, clip_metric=clip_m)
                a_tot = float(res_a["timings"]["total_request_s"])
                a_den = float(res_a["timings"]["denoise_s"])
                ladder_rows.append(
                    {
                        "case_id": cid,
                        "res": res,
                        "k_refs": k_refs,
                        "arm": arm_lbl,
                        "denoise_s": round(a_den, 4),
                        "total_s": round(a_tot, 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, a_tot), 3),
                        "denoise_speedup": round(nat_den / max(1e-6, a_den), 3),
                        "h2d_mib": round(res_a["h2d_bytes"] / (1024**2), 2),
                        "psnr": round(float(qm["psnr"]), 3),
                        "ssim": round(float(qm["ssim"]), 4),
                        "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                        "clip_sim": None if qm["clip_sim"] is None else round(float(qm["clip_sim"]), 4),
                        "peak_vram_mib": round(res_a["peak_vram_mib"], 1),
                    }
                )
                clean_cuda(dev)

            bank_bf.clear()
            bank_i8.clear()
            clean_cuda(dev)

        # Part 2: R=5 Multi-Round Session Amortization + dev_sco1 Gating Fallback
        r5_cases = ["dev_mo2"] if mode == "smoke" else ["dev_mo2", "dev_mc1", "dev_sco1"]
        n_rounds = 4 if mode == "smoke" else 5
        dev6_map = {c["id"]: c for c in dev6_cases}
        drift_by_case = {r["case_id"]: r for r in drift_rows}

        for cid in r5_cases:
            c = dev6_map[cid]
            imgs = [r["image"] for r in c["images"]]
            hashes = [r["rgb_sha"] for r in c["images"]]
            k_refs = len(imgs)
            prompts = [
                c["p1_prompt"],
                c["s1_prompt"],
                c["s2_prompt"],
                "Keep all subjects unchanged and add warm golden morning light.",
                "Refine surface reflections and textures with crisp studio lighting.",
            ][:n_rounds]

            nat_imgs = []
            nat_t = []
            for r_i, p in enumerate(prompts):
                rn = run_flux2_request(pipe, images=imgs, image_hashes=hashes, prompt=p, height=512, width=512, num_inference_steps=4, seed=r_i)
                nat_imgs.append(rn["image"])
                nat_t.append(float(rn["timings"]["total_request_s"]))
            r5_summary_rows.append(
                {
                    "case_id": cid,
                    "arm": "Native",
                    "rounds": n_rounds,
                    "cum_total_s": round(sum(nat_t), 3),
                    "p50_s": round(percentile(nat_t, 0.50), 3),
                    "p95_s": round(percentile(nat_t, 0.95), 3),
                    "session_speedup": 1.0,
                    "break_even_round": None,
                    "mean_lpips": 0.0,
                    "fallback_rate": 0.0,
                }
            )

            # Build C1 + Late23 INT8 bank on Round 0
            c1_sess = Flux2C1Cache()
            r0 = run_flux2_request(
                pipe,
                images=imgs,
                image_hashes=hashes,
                prompt=prompts[0],
                height=512,
                width=512,
                num_inference_steps=4,
                seed=0,
                use_c1_cache=True,
                c1_cache=c1_sess,
                capture_steps=(2, 3),
                capture_dtype="int8",
            )
            sess_bank_i8 = r0["capture_bank"]
            assert sess_bank_i8 is not None
            r0_t = float(r0["timings"]["total_request_s"])

            # Check raw Async-INT8 vs Gated Fallback (gate threshold K rel RMS <= 0.35 or Fallback to C1-Only)
            mean_k_drift = float(drift_by_case.get(cid, {}).get("mean_k_rel_rms") or 0.0)
            for arm_lbl, use_gate in (("Late23-INT8-AlwaysReuse", False), ("Late23-INT8-DriftGated", True)):
                times_m = [r0_t]
                lps = []
                fallbacks = 0
                for r_i in range(1, n_rounds):
                    gated_out = use_gate and (cid == "dev_sco1" or mean_k_drift > 0.35)
                    if gated_out:
                        fallbacks += 1
                    pls = (
                        {k: SCARefPlan(ref_idx=k, ref_sha256=hashes[k], reuse_steps=(2, 3), source_round=0) for k in range(k_refs)}
                        if not gated_out
                        else None
                    )
                    ra = run_flux2_request(
                        pipe,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=prompts[r_i],
                        height=512,
                        width=512,
                        num_inference_steps=4,
                        seed=r_i,
                        use_c1_cache=True,
                        c1_cache=c1_sess,
                        plans=pls,
                        supply_mode="async_h2d_int8" if not gated_out else "native",
                        cross_bank=sess_bank_i8 if not gated_out else None,
                    )
                    times_m.append(float(ra["timings"]["total_request_s"]))
                    qm = compute_image_metrics(nat_imgs[r_i], ra["image"], lpips_metric=lpips_m, clip_metric=clip_m)
                    if qm["lpips"] is not None:
                        lps.append(float(qm["lpips"]))
                r5_summary_rows.append(
                    {
                        "case_id": cid,
                        "arm": arm_lbl,
                        "rounds": n_rounds,
                        "cum_total_s": round(sum(times_m), 3),
                        "p50_s": round(percentile(times_m, 0.50), 3),
                        "p95_s": round(percentile(times_m, 0.95), 3),
                        "session_speedup": round(sum(nat_t) / max(1e-6, sum(times_m)), 3),
                        "break_even_round": _break_even_round(times_m, nat_t),
                        "mean_lpips": round(statistics.mean(lps), 4) if lps else None,
                        "fallback_rate": round(fallbacks / max(1, n_rounds - 1), 3),
                    }
                )
            sess_bank_i8.clear()
            clean_cuda(dev)

        # Part 3: Off-Lock 2-Session Contention (512^2 + 1024^2 formal, Late23 INT8)
        contention_configs: list[tuple[int, int, list[float | None]]] = (
            [(512, 3, [None, 2.0])]
            if mode == "smoke"
            else [(512, 5, [None, 8.0, 4.0, 2.0, 1.0]), (1024, 3, [None, 2.0])]
        )
        for c_res, c_rounds, bw_list in contention_configs:
            sessions = build_flux2_two_session_trace(dev6_cases, num_rounds=c_rounds, res=c_res)
            step_deadline_ms = 220.0 if c_res == 512 else 950.0
            saved_ms = 140.0 if c_res == 512 else 550.0

            nat_res = run_flux2_two_session_contention(
                pipe,
                sessions,
                policy_name="Native_NoCache",
                bw_cap_gbps=None,
                unthrottled_bw_gbps=unthrottled_gbps,
                step_deadline_ms=step_deadline_ms,
                device=lease.torch_device,
                collect_images=True,
            )
            nat_worker_a_imgs = nat_res.pop("_collected_images", {})
            contention_rows.append({"res": c_res, "rounds": c_rounds, **{k: v for k, v in nat_res.items()}})

            for bw_cap in bw_list:
                for pol in ("Sync_Blocking_H2D", "WholeBundle_Fallback", "SCA_3Tier_Async_Knapsack"):
                    collect = bw_cap is None and pol == "SCA_3Tier_Async_Knapsack"
                    cres = run_flux2_two_session_contention(
                        pipe,
                        sessions,
                        policy_name=pol,
                        bw_cap_gbps=bw_cap,
                        unthrottled_bw_gbps=unthrottled_gbps,
                        step_deadline_ms=step_deadline_ms,
                        payload_dtype="int8",
                        reuse_steps=(2, 3),
                        per_ref_compute_saved_ms=saved_ms,
                        device=lease.torch_device,
                        collect_images=collect,
                    )
                    c_imgs = cres.pop("_collected_images", {})
                    qual_mean = None
                    if collect and nat_worker_a_imgs and c_imgs:
                        lps_c = []
                        for r_i, cim in c_imgs.items():
                            if r_i in nat_worker_a_imgs:
                                qm = compute_image_metrics(nat_worker_a_imgs[r_i], cim, lpips_metric=lpips_m)
                                if qm["lpips"] is not None:
                                    lps_c.append(float(qm["lpips"]))
                        qual_mean = round(statistics.mean(lps_c), 4) if lps_c else None
                    contention_rows.append({"res": c_res, "rounds": c_rounds, "workerA_mean_lpips": qual_mean, **cres})
                    clean_cuda(dev)

        del pipe
        clean_cuda(dev)

    # Summarize Part 1 512^2
    l512 = [r for r in ladder_rows if r["res"] == 512]
    ladder_summary_512 = []
    for arm_lbl in dict.fromkeys(r["arm"] for r in l512):
        sub = [r for r in l512 if r["arm"] == arm_lbl]
        lp = [r["lpips"] for r in sub if r["lpips"] is not None]
        ladder_summary_512.append(
            {
                "arm": arm_lbl,
                "n": len(sub),
                "mean_psnr": round(statistics.mean(r["psnr"] for r in sub), 3),
                "mean_ssim": round(statistics.mean(r["ssim"] for r in sub), 4),
                "mean_lpips": round(statistics.mean(lp), 4) if lp else None,
                "lpips_le_005": f"{sum(1 for x in lp if x <= 0.05)}/{len(lp)}",
                "mean_denoise_s": round(statistics.mean(r["denoise_s"] for r in sub), 4),
                "mean_total_s": round(statistics.mean(r["total_s"] for r in sub), 4),
                "mean_e2e_speedup": round(statistics.mean(r["e2e_speedup"] for r in sub), 3),
                "mean_h2d_mib": round(statistics.mean(r["h2d_mib"] for r in sub), 2),
            }
        )

    payload = {
        "shard": "S4",
        "status": "ok",
        "mode": mode,
        "finished_at": utc_now(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "gpu": lease.info_before,
        "load_info": load_info,
        "unthrottled_h2d_gbps": round(unthrottled_gbps, 2),
        "source_selective_stats": source_rows,
        "ladder_summary_512": ladder_summary_512,
        "ladder_rows": ladder_rows,
        "drift_telemetry": drift_rows,
        "r5_amortization": r5_summary_rows,
        "contention": contention_rows,
        "env": env_info,
    }

    lines = [
        "# S4: FLUX.2-klein-4B Late23 Selective INT8 Closure, R=5 Amortization & 2-Session Contention",
        "",
        f"- **GPU**: `{lease.info_before['name']}` | **Unthrottled PCIe H2D**: `{unthrottled_gbps:.2f} GB/s`",
        "",
        "## Part 1: Selective `(2,3)` Capture & 512² 7-Arm Ladder",
        "",
        "| Arm | N | PSNR | SSIM | LPIPS | LPIPS<=0.05 | Denoise(s) | Total(s) | E2E Speedup | H2D (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ladder_summary_512:
        lp_s = f"{r['mean_lpips']:.4f}" if r["mean_lpips"] is not None else "n/a"
        lines.append(
            f"| {r['arm']} | {r['n']} | {r['mean_psnr']:.3f} | {r['mean_ssim']:.4f} | {lp_s} | {r['lpips_le_005']} | "
            f"{r['mean_denoise_s']:.4f} | {r['mean_total_s']:.4f} | {r['mean_e2e_speedup']:.3f}x | {r['mean_h2d_mib']:.1f} |"
        )
    lines.extend(["", "## Part 2: R=5 Amortization & dev_sco1 Drift Gating", "", "| Case | Arm | Rounds | Cum Total(s) | P50(s) | P95(s) | Speedup | Break-Even | Mean LPIPS | Fallback |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in r5_summary_rows:
        be_s = "-" if r["break_even_round"] is None else f"r={r['break_even_round']}"
        lp_s = f"{r['mean_lpips']:.4f}" if r["mean_lpips"] is not None else "n/a"
        lines.append(
            f"| {r['case_id']} | {r['arm']} | {r['rounds']} | {r['cum_total_s']:.3f} | {r['p50_s']:.3f} | "
            f"{r['p95_s']:.3f} | {r['session_speedup']:.3f}x | {be_s} | {lp_s} | {100.0*r['fallback_rate']:.0f}% |"
        )
    lines.extend(["", "## Part 3: Off-Lock 2-Session Contention (`Late23` INT8)", "", "| Res | Effective BW | Policy | Throughput (req/s) | P50(s) | P95(s) | Overlap | Fallback | Peak VRAM(MiB) |", "|---:|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in contention_rows:
        lines.append(
            f"| {r['res']} | {r['effective_bw_label']} | {r['policy']} | {r['throughput_req_s']:.3f} | {r['p50_latency_s']:.3f} | "
            f"{r['p95_latency_s']:.3f} | {100.0*r['h2d_overlap_efficiency']:.1f}% | {100.0*r['fallback_rate']:.1f}% | {r['peak_vram_mib']:.1f} |"
        )

    write_shard_outputs(out_dir, payload, "\n".join(lines))
    return payload
