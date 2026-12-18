# SPDX-License-Identifier: Apache-2.0
"""Shard S1: Zero-offload Qwen-Image-Edit-2509 K=1..4 waterfall (512^2 & 1024^2), ABBA C1+C2-ViT parity, and S3 swaps."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

import torch

from .common import clean_cuda, load_waterfall_bundle, write_shard_outputs, skipped_shard_result
from .env_paths import GpuLease, discover_environment, find_qwen_model, utc_now
from .metrics import compute_image_metrics, tensor_parity
from .qwen_runtime import PerRefQwenSCARuntime, QwenZeroDriftFrontendCache, build_qwen_schedule, load_qwen_pipeline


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
        return skipped_shard_result("S1", "Qwen-Image-Edit-2509/2511 model not found", out_dir, env_info)

    wf = load_waterfall_bundle()
    waterfall_rows: list[dict[str, Any]] = []
    abba_rows: list[dict[str, Any]] = []
    swap_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        pipe, load_info = load_qwen_pipeline(str(qwen_path), device=lease.torch_device)
        dev = torch.device(lease.torch_device)

        # Allow k=1 waterfall safely without triggering build_qwen_schedule's n_refs>=2 guard
        from .qwen_runtime import ArmSchedule, TOTAL_STEPS, BRANCHES

        def _native_sched(n_refs: int) -> ArmSchedule:
            if n_refs >= 2:
                return build_qwen_schedule("Native", n_refs)
            acts = tuple(tuple(tuple("fresh" for _ in range(n_refs)) for _ in range(BRANCHES)) for _ in range(TOTAL_STEPS))
            origs = tuple(tuple(tuple(None for _ in range(n_refs)) for _ in range(BRANCHES)) for _ in range(TOTAL_STEPS))
            return ArmSchedule(name="Native", steps=TOTAL_STEPS, branches=BRANCHES, n_refs=n_refs, actions=acts, origins=origs, bank_source="none")

        # Untimed warmup so cuBLAS/CUDA allocator initialization does not distort dev_k1 timing
        c0 = wf["cases"][0]
        rt_warm = PerRefQwenSCARuntime(pipe, height=512, width=512, cfg=4.0)
        warm_imgs = [rec["variants"]["512"]["image"] for rec in c0["images"]]
        warm_hashes = [rec["variants"]["512"]["rgb_sha"] for rec in c0["images"]]
        rt_warm.generate(warm_imgs, c0["prompts"]["P1"], image_hashes=warm_hashes, schedule=_native_sched(len(warm_imgs)), supply_mode="native", seed=0)
        clean_cuda(dev)

        # Part 1: Clean Zero-Offload Waterfall (512^2 & 1024^2 x K=1..4)
        wf_targets = (
            [(512, "dev_k1"), (512, "dev_k2"), (1024, "dev_k2")]
            if mode == "smoke"
            else [(res, c["id"]) for res in (512, 1024) for c in wf["cases"]]
        )
        target_set = set(wf_targets)
        for res in (512, 1024):
            rt = PerRefQwenSCARuntime(pipe, height=res, width=res, cfg=4.0)
            for case in wf["cases"]:
                if (res, case["id"]) not in target_set:
                    continue
                imgs = [rec["variants"][str(res)]["image"] for rec in case["images"]]
                hashes = [rec["variants"][str(res)]["rgb_sha"] for rec in case["images"]]
                _, _, st = rt.generate(
                    imgs,
                    case["prompts"]["P2_local"],
                    image_hashes=hashes,
                    schedule=_native_sched(len(imgs)),
                    supply_mode="native",
                    seed=0,
                )
                tm = st["timings"]
                total_s = float(tm["total_request_s"])
                fe_s = float(tm["frontend_s"])
                dec_s = float(tm["vae_decode_s"])
                nd_s = fe_s + dec_s
                waterfall_rows.append(
                    {
                        "res": res,
                        "case_id": case["id"],
                        "k": len(imgs),
                        "preprocess_s": round(tm["preprocess_s"], 4),
                        "vae_enc_s": round(tm["vae_encode_s"], 4),
                        "vit_s": round(tm["vit_s"], 4),
                        "vlm_llm_s": round(tm["vlm_llm_s"], 4),
                        "encode_prompt_s": round(tm["encode_prompt_s"], 4),
                        "frontend_s": round(fe_s, 4),
                        "denoise_s": round(tm["denoise_s"], 4),
                        "vae_decode_s": round(dec_s, 4),
                        "non_denoise_s": round(nd_s, 4),
                        "total_request_s": round(total_s, 4),
                        "frontend_share": round(fe_s / max(1e-9, total_s), 4),
                        "non_denoise_share": round(nd_s / max(1e-9, total_s), 4),
                        "peak_vram_mib": round(st["peak_vram_mib"], 1),
                    }
                )
                clean_cuda(dev)

        # Part 2: Zero-Drift C1(VAE) + C2-ViT ABBA Caching Parity & Speedups
        abba_cases = (
            [(512, "dev_k2")]
            if mode == "smoke"
            else [(512, "dev_k2"), (512, "dev_k4"), (1024, "dev_k3")]
        )
        n_abba = 1 if mode == "smoke" else 3
        case_map = {c["id"]: c for c in wf["cases"]}
        for res, cid in abba_cases:
            case = case_map[cid]
            rt = PerRefQwenSCARuntime(pipe, height=res, width=res, cfg=4.0)
            imgs = [rec["variants"][str(res)]["image"] for rec in case["images"]]
            hashes = [rec["variants"][str(res)]["rgb_sha"] for rec in case["images"]]
            sched = _native_sched(len(imgs))

            fe_cache = QwenZeroDriftFrontendCache()
            # Populate cache cleanly on P1 prompt
            rt.generate(
                imgs,
                case["prompts"]["P1"],
                image_hashes=hashes,
                schedule=sched,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                populate_frontend_cache=True,
                frontend_cache=fe_cache,
                skip_denoise=True,
            )

            # ABBA front-end timing with skip_denoise=True
            nat_fe_times: list[float] = []
            cac_fe_times: list[float] = []
            last_nat_fe = None
            last_cac_fe = None
            for _ in range(n_abba):
                for tag in ("N", "C", "C", "N"):
                    fe_cache.reset_stats()
                    is_c = tag == "C"
                    _, _, fst = rt.generate(
                        imgs,
                        case["prompts"]["P2_local"],
                        image_hashes=hashes,
                        schedule=sched,
                        frontend_cache=fe_cache if is_c else None,
                        use_c1_cache=is_c,
                        use_c2_vit_cache=is_c,
                        populate_frontend_cache=False,
                        skip_denoise=True,
                    )
                    if is_c:
                        cac_fe_times.append(float(fst["timings"]["frontend_s"]))
                        last_cac_fe = fst
                    else:
                        nat_fe_times.append(float(fst["timings"]["frontend_s"]))
                        last_nat_fe = fst

            assert last_nat_fe is not None and last_cac_fe is not None
            pe_p = tensor_parity(last_nat_fe["prompt_embeds_cpu"], last_cac_fe["prompt_embeds_cpu"])
            lat_p = tensor_parity(last_nat_fe["image_latents_cpu"], last_cac_fe["image_latents_cpu"])

            # Full 28-step parity & E2E timing check
            img_nat, _, st_nat = rt.generate(
                imgs, case["prompts"]["P2_local"], image_hashes=hashes, schedule=sched, seed=0
            )
            fe_cache.reset_stats()
            img_cac, _, st_cac = rt.generate(
                imgs,
                case["prompts"]["P2_local"],
                image_hashes=hashes,
                schedule=sched,
                frontend_cache=fe_cache,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                populate_frontend_cache=False,
                seed=0,
            )
            assert img_nat is not None and img_cac is not None
            q_m = compute_image_metrics(img_nat, img_cac)
            nat_fe_med = float(statistics.median(nat_fe_times))
            cac_fe_med = float(statistics.median(cac_fe_times))
            abba_rows.append(
                {
                    "res": res,
                    "case_id": cid,
                    "k": len(imgs),
                    "abba_repeats": n_abba,
                    "native_frontend_med_s": round(nat_fe_med, 4),
                    "cached_frontend_med_s": round(cac_fe_med, 4),
                    "frontend_speedup": round(nat_fe_med / max(1e-6, cac_fe_med), 2),
                    "native_total_s": round(st_nat["timings"]["total_request_s"], 4),
                    "cached_total_s": round(st_cac["timings"]["total_request_s"], 4),
                    "full_req_speedup": round(
                        st_nat["timings"]["total_request_s"] / max(1e-6, st_cac["timings"]["total_request_s"]), 3
                    ),
                    "prompt_embeds_max_diff": pe_p["max_abs_diff"],
                    "image_latents_max_diff": lat_p["max_abs_diff"],
                    "exact_rgb_sha_match": q_m["exact_rgb_match"],
                    "psnr": q_m["psnr"],
                    "c1_vit_stats": fe_cache.stats(),
                }
            )
            clean_cuda(dev)

        # Part 3: Swap2 / Swap3 Head-Swap vs Tail-Swap per-image C1+C2-ViT hits
        swap_targets = wf.get("swap_pairs", [])[:1] if mode == "smoke" else wf.get("swap_pairs", [])
        rt512 = PerRefQwenSCARuntime(pipe, height=512, width=512, cfg=4.0)
        for sp in swap_targets:
            res_k = "512"
            if sp["k"] == 2:
                base_nodes = [sp["A"], sp["B"]]
                arms = [("head_swap", [sp["A_prime"], sp["B"]]), ("tail_swap", [sp["A"], sp["B_prime"]])]
            else:
                base_nodes = [sp["A"], sp["B"], sp["C"]]
                arms = [("head_swap", [sp["A_prime"], sp["B"], sp["C"]]), ("tail_swap", [sp["A"], sp["B"], sp["C_prime"]])]

            base_imgs = [n["variants"][res_k]["image"] for n in base_nodes]
            base_hashes = [n["variants"][res_k]["rgb_sha"] for n in base_nodes]
            sched = _native_sched(len(base_imgs))
            fe_swap = QwenZeroDriftFrontendCache()
            rt512.generate(
                base_imgs,
                sp["prompt_round1"],
                image_hashes=base_hashes,
                schedule=sched,
                frontend_cache=fe_swap,
                use_c1_cache=True,
                use_c2_vit_cache=True,
                populate_frontend_cache=True,
                skip_denoise=True,
            )
            for arm_lbl, swap_nodes in arms:
                swap_prompt = sp["head_swap_prompt"] if arm_lbl == "head_swap" else sp["tail_swap_prompt"]
                s_imgs = [n["variants"][res_k]["image"] for n in swap_nodes]
                s_hashes = [n["variants"][res_k]["rgb_sha"] for n in swap_nodes]
                fe_swap.reset_stats()
                _, _, fst_nat = rt512.generate(
                    s_imgs, swap_prompt, image_hashes=s_hashes, schedule=sched, skip_denoise=True
                )
                _, _, fst_cac = rt512.generate(
                    s_imgs,
                    swap_prompt,
                    image_hashes=s_hashes,
                    schedule=sched,
                    frontend_cache=fe_swap,
                    use_c1_cache=True,
                    use_c2_vit_cache=True,
                    populate_frontend_cache=False,
                    skip_denoise=True,
                )
                pe_d = tensor_parity(fst_nat["prompt_embeds_cpu"], fst_cac["prompt_embeds_cpu"])
                lat_d = tensor_parity(fst_nat["image_latents_cpu"], fst_cac["image_latents_cpu"])
                swap_rows.append(
                    {
                        "swap_id": sp["swap_id"],
                        "k": sp["k"],
                        "arm": arm_lbl,
                        "c1_hit_rate": fe_swap.stats()["c1_hit_rate"],
                        "vit_hit_rate": fe_swap.stats()["vit_hit_rate"],
                        "native_fe_s": round(fst_nat["timings"]["frontend_s"], 4),
                        "cached_fe_s": round(fst_cac["timings"]["frontend_s"], 4),
                        "fe_speedup": round(fst_nat["timings"]["frontend_s"] / max(1e-6, fst_cac["timings"]["frontend_s"]), 2),
                        "prompt_embeds_max_diff": pe_d["max_abs_diff"],
                        "image_latents_max_diff": lat_d["max_abs_diff"],
                    }
                )
                clean_cuda(dev)

        del pipe
        clean_cuda(dev)

    payload = {
        "shard": "S1",
        "status": "ok",
        "mode": mode,
        "finished_at": utc_now(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "gpu": lease.info_before,
        "load_info": load_info,
        "waterfall": waterfall_rows,
        "c1_c2_vit_abba": abba_rows,
        "swap_c1_c2_vit": swap_rows,
        "env": env_info,
    }

    lines = [
        "# S1: Qwen-Image-Edit-2509 Zero-Offload Waterfall & Zero-Drift C1+C2-ViT Caching",
        "",
        f"- **GPU**: `{lease.info_before['name']}` | **Static Model VRAM**: `{load_info['static_alloc_mib']:.1f} MiB` | **Zero Offload**: `{load_info['zero_offload_verified']}`",
        "",
        "## Part 1: Zero-Offload Waterfall Breakdown",
        "",
        "| Res | Case | K | Pre(s) | VAE Enc(s) | ViT(s) | VLM LLM(s) | Denoise(s) | VAE Dec(s) | Total(s) | Non-Denoise % | Peak VRAM(MiB) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in waterfall_rows:
        lines.append(
            f"| {r['res']} | {r['case_id']} | {r['k']} | {r['preprocess_s']:.3f} | {r['vae_enc_s']:.3f} | {r['vit_s']:.3f} | "
            f"{r['vlm_llm_s']:.3f} | {r['denoise_s']:.3f} | {r['vae_decode_s']:.3f} | {r['total_request_s']:.3f} | "
            f"{100.0 * r['non_denoise_share']:.1f}% | {r['peak_vram_mib']:.1f} |"
        )
    lines.extend(["", "## Part 2: Zero-Drift `C1(VAE)+C2-ViT` ABBA Speedup & Bit-Exact Parity", "", "| Res | Case | K | FE Native(s) | FE Cached(s) | FE Speedup | Full Req Speedup | Embeds MaxDiff | Exact RGB Match |", "|---:|---|---:|---:|---:|---:|---:|---:|---|"])
    for r in abba_rows:
        lines.append(
            f"| {r['res']} | {r['case_id']} | {r['k']} | {r['native_frontend_med_s']:.4f} | {r['cached_frontend_med_s']:.4f} | "
            f"{r['frontend_speedup']:.2f}x | {r['full_req_speedup']:.3f}x | {r['prompt_embeds_max_diff']:.2e} | {r['exact_rgb_sha_match']} |"
        )
    lines.extend(["", "## Part 3: Head vs Tail Single-Ref Swap (`C1+C2-ViT` Per-Image Hit)", "", "| Swap ID | K | Arm | C1 Hit | ViT Hit | FE Speedup | Embeds MaxDiff |", "|---|---:|---|---:|---:|---:|---:|"])
    for r in swap_rows:
        lines.append(
            f"| {r['swap_id']} | {r['k']} | {r['arm']} | {100.0*r['c1_hit_rate']:.1f}% | {100.0*r['vit_hit_rate']:.1f}% | {r['fe_speedup']:.2f}x | {r['prompt_embeds_max_diff']:.2e} |"
        )

    write_shard_outputs(out_dir, payload, "\n".join(lines))
    return payload
