# SPDX-License-Identifier: Apache-2.0
"""Shard H4D: Optional offline evaluation on public multi-turn datasets (MagicBrush & ImgEdit-Bench)."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .common import clean_cuda, skipped_by_flag_result, skipped_shard_result, write_shard_outputs
from .env_paths import (
    GpuLease,
    discover_environment,
    find_clip_model,
    find_flux2_model,
    find_qwen_model,
    utc_now,
)
from .flux2_runtime import Flux2C1Cache, load_flux2_pipeline, run_flux2_request
from .h5_ortho_scaling_probe import load_qwen_ortho_cal
from .metrics import OfflineClipImageMetric, OfflineLpipsMetric, compute_full_quality_metrics, rgb_sha256, summarize_psnr_mse
from .naive_baselines import (
    DBCacheConfig,
    RegionEConfig,
    ToCaConfig,
    run_flux2_cachedit,
    run_flux2_naive_regione,
    run_flux2_online_plus_cachedit,
    run_flux2_toca,
    run_qwen_cachedit,
    run_qwen_naive_regione,
    run_qwen_online_plus_cachedit,
    run_qwen_toca,
)
from .online_selector import OnlineSelectorConfig
from .public_datasets import PublicMultiTurnCase, load_imgedit_sessions, load_magicbrush_sessions
from .qwen_runtime import PerRefQwenSCARuntime, QwenZeroDriftFrontendCache, build_qwen_schedule, load_qwen_pipeline
from .teacache_baseline import LINEAR_TEACACHE_COEFFS
from .v2_helpers import (
    FLUX2_PROBE_LAYERS,
    FLUX2_PROBE_STEP,
    FLUX2_REUSE_STEPS,
    QWEN_LATE50_CALLS,
    QWEN_PROBE_LAYERS,
    QWEN_PROBE_STEP,
    default_selector_config,
    make_gpu_observer,
    run_flux2_teacache,
    run_qwen_teacache,
)


def _resize_to_512_multiple32(img: Image.Image) -> tuple[Image.Image, int, int]:
    w, h = img.size
    ratio = w / max(1, h)
    target_area = 512 * 512
    nw = max(64, int(round(((target_area * ratio) ** 0.5) / 32.0)) * 32)
    nh = max(64, int(round((nw / ratio) / 32.0)) * 32)
    return img.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS), nh, nw


def _compute_break_even(arm_times: list[float], nat_times: list[float]) -> int | None:
    cum_a = 0.0
    cum_n = 0.0
    for r, (ta, tn) in enumerate(zip(arm_times, nat_times)):
        cum_a += float(ta)
        cum_n += float(tn)
        if r >= 1 and cum_a <= cum_n * 1.005:
            return int(r)
    return None


def _load_or_default_h4b_cal(model: str, cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    search_dirs: list[Path] = [out_dir.parent.resolve()]
    if cfg.get("results_root"):
        search_dirs.append(Path(str(cfg["results_root"])).expanduser().resolve())
    if cfg.get("v2_run_dir"):
        search_dirs.append(Path(str(cfg["v2_run_dir"])).expanduser().resolve())
    cal_sid = "H4B_cal_F" if model == "flux2" else "H4B_cal_Q"
    for d in search_dirs:
        p = d / f"frozen_calibration_h4b_{model}.json"
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
        alt = d / cal_sid / "result.json"
        if alt.is_file():
            return json.loads(alt.read_text(encoding="utf-8"))["calibration"]

    sel_d = default_selector_config(model, mode="cross").to_dict()
    if model == "flux2":
        return {
            "online_cross": sel_d,
            "teacache": {"coefficients": list(LINEAR_TEACACHE_COEFFS), "safe_thresh": 0.15},
            "cache_dit": {"base": DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=1, max_continuous_cached_steps=1).to_dict(), "safe_thresh": 0.12},
            "toca": {"base": ToCaConfig(num_steps=4, num_layers=25, fresh_threshold=4).to_dict(), "safe_fresh_ratio": 0.35},
            "regione": {"partition_threshold": 0.85},
        }
    return {
        "online_cross": sel_d,
        "teacache": {"coefficients": list(LINEAR_TEACACHE_COEFFS), "safe_thresh": 0.20},
        "cache_dit": {"base": DBCacheConfig(fn_blocks=1, bn_blocks=0, max_warmup_steps=4, max_continuous_cached_steps=3).to_dict(), "safe_thresh": 0.10},
        "toca": {"base": ToCaConfig(num_steps=28, num_layers=60, fresh_threshold=4).to_dict(), "safe_fresh_ratio": 0.35},
        "regione": {
            "safe_cfg": {
                "num_inference_steps": 28, "warmup_step": 6, "post_step": 2, "refresh_steps": [16],
                "partition_threshold": 0.85, "cache_threshold": 0.03, "erosion_dilation": True, "enable_avd": True,
            }
        },
    }


def _eval_sessions_flux2(
    pipe: Any,
    sessions: list[PublicMultiTurnCase],
    cal: dict[str, Any],
    *,
    max_turns: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
    tc_coeffs = tuple(float(x) for x in cal["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))
    tc_safe = float(cal["teacache"]["safe_thresh"])
    dc_b = cal["cache_dit"]["base"]
    dc_safe = DBCacheConfig(fn_blocks=dc_b["fn_blocks"], bn_blocks=dc_b["bn_blocks"], max_warmup_steps=dc_b["max_warmup_steps"], max_continuous_cached_steps=dc_b["max_continuous_cached_steps"], residual_diff_threshold=float(cal["cache_dit"]["safe_thresh"]))
    toca_b = cal["toca"]["base"]
    toca_safe = ToCaConfig(
        num_steps=4,
        num_layers=toca_b["num_layers"],
        fresh_ratio=float(cal["toca"]["safe_fresh_ratio"]),
        fresh_threshold=int(cal["toca"].get("safe_fresh_threshold", toca_b["fresh_threshold"])),
        warmup_steps=cal["toca"].get("warmup_steps", toca_b.get("warmup_steps")),
    )
    reg_pth = float(cal["regione"]["partition_threshold"])

    rows: list[dict[str, Any]] = []
    arms = (
        "Native",
        "Online-PerRef-AlgoOnly",
        "Online-PerRef-FullSystem",
        "TeaCache-Safe",
        "CacheDiT-Safe",
        "ToCa-Safe",
        "RegionE-4Step-NoAVD",
    )

    for sess in sessions:
        src_img, h, w = _resize_to_512_multiple32(sess.source_image)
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
                nr = run_flux2_request(
                    pipe, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, height=h, width=w,
                    num_inference_steps=4, seed=t_i, use_c1_cache=False, uninstrumented=True,
                )
                nat_outs.append(nr["image"])
                nat_times.append(float(nr["timings"]["total_request_s"]))
                nat_ct.append(clip_m.text_image_sim(nr["image"], pr) if clip_m.available else None)
                nat_ci.append(clip_m.per_ref_subject_sims(nr["image"], cur_imgs) if clip_m.available else None)
                prev_nat = nr["image"]
                clean_cuda(dev)

            cum_nat = float(sum(nat_times))
            rows.append(
                {
                    "model": "flux2-klein-4b", "dataset": sess.dataset, "case_id": sess.case_id,
                    "session_type": sess.session_type, "protocol": proto, "turns": len(turns),
                    "arm": "Native", "cum_total_s": round(cum_nat, 3), "amortized_speedup": 1.0,
                    "break_even_round": None, "mse_psnr": None, "finite_psnr": None, "mean_psnr": None,
                    "exact_match_rate": 1.0, "fallback_rate": 0.0, "c1_hit_rate": 0.0, "mac_speedup": 1.0,
                    "psnrs": [999.0] * len(turns), "mses": [0.0] * len(turns), "exact_flags": [True] * len(turns),
                    "mean_lpips": 0.0, "worst_lpips": 0.0,
                    "mean_delta_clip_t": 0.0, "mean_delta_clip_i": 0.0,
                }
            )

            for arm in arms[1:]:
                arm_times: list[float] = []
                mac_spds: list[float] = []
                turn_weights: list[float] = []
                lps: list[float] = []
                psnrs: list[float] = []
                mses: list[float] = []
                exacts: list[bool] = []
                dcts: list[float] = []
                dcis: list[float] = []
                fb_cnt = 0
                c1 = Flux2C1Cache()
                bank0 = None
                sk0 = None
                prev_arm_img = src_img

                for t_i, t_rec in enumerate(turns):
                    pr = str(t_rec["instruction"])
                    if proto == "FixedOrig-MultiRound" or t_i == 0:
                        cur_imgs = [src_img]
                        cur_hashes = [src_hash]
                    else:
                        cur_imgs = [src_img, prev_arm_img]
                        cur_hashes = [src_hash, rgb_sha256(prev_arm_img)]

                    if arm == "Online-PerRef-AlgoOnly":
                        if t_i == 0:
                            res = run_flux2_request(
                                pipe, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, height=h, width=w,
                                num_inference_steps=4, seed=0, use_c1_cache=False,
                                capture_steps=FLUX2_REUSE_STEPS, capture_dtype="bf16", packed_int8=False,
                                capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
                            )
                            bank0 = res["capture_bank"]
                            sk0 = res["sketch_bank"]
                        else:
                            assert bank0 is not None and sk0 is not None
                            obs = make_gpu_observer(cross_cfg, [sk0], len(cur_imgs), dev)
                            res = run_flux2_request(
                                pipe, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, height=h, width=w,
                                num_inference_steps=4, seed=t_i, use_c1_cache=False,
                                supply_mode="resident", cross_bank=bank0, packed_int8=False, online_observer=obs,
                            )
                            dec = res.get("online_decision") or {}
                            if dec.get("fallback_mode") in ("late25", "full_fresh"):
                                fb_cnt += 1
                    elif arm == "Online-PerRef-FullSystem":
                        if t_i == 0:
                            res = run_flux2_request(
                                pipe, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, height=h, width=w,
                                num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
                                capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
                                capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
                            )
                            bank0 = res["capture_bank"]
                            sk0 = res["sketch_bank"]
                        else:
                            assert bank0 is not None and sk0 is not None
                            obs = make_gpu_observer(cross_cfg, [sk0], len(cur_imgs), dev)
                            res = run_flux2_request(
                                pipe, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, height=h, width=w,
                                num_inference_steps=4, seed=t_i, use_c1_cache=True, c1_cache=c1,
                                supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True, online_observer=obs,
                            )
                            dec = res.get("online_decision") or {}
                            if dec.get("fallback_mode") in ("late25", "full_fresh"):
                                fb_cnt += 1
                    elif arm == "TeaCache-Safe":
                        res = run_flux2_teacache(pipe, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, height=h, width=w, seed=t_i, rel_l1_thresh=tc_safe, coefficients=tc_coeffs)
                    elif arm == "CacheDiT-Safe":
                        res = run_flux2_cachedit(pipe, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, height=h, width=w, seed=t_i, cfg_spec=dc_safe)
                    elif arm == "ToCa-Safe":
                        res = run_flux2_toca(pipe, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, height=h, width=w, seed=t_i, cfg_spec=toca_safe)
                    else:
                        res = run_flux2_naive_regione(pipe, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, height=h, width=w, seed=t_i, partition_threshold=reg_pth, erosion_dilation=True)

                    arm_times.append(float(res["timings"]["total_request_s"]))
                    mac_spds.append(1.0 if (arm in ("Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem") and t_i == 0) else float(res.get("theoretical_macs_speedup", 1.0)))
                    turn_weights.append(float(1 + len(cur_imgs)))
                    prev_arm_img = res["image"]
                    qm = compute_full_quality_metrics(
                        nat_outs[t_i], res["image"], prompt=pr, ref_images=cur_imgs,
                        lpips_metric=lpips_m, clip_metric=clip_m,
                        cached_native_clip_t=nat_ct[t_i], cached_native_ref_sims=nat_ci[t_i],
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
                c1_rate = round(float(c1.stats()["hit_rate"]), 4) if arm == "Online-PerRef-FullSystem" else 0.0
                fb_rate = round(fb_cnt / max(1, len(turns) - 1), 3) if arm in ("Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem") else 0.0
                mac_spd = round(sum(turn_weights) / max(1e-6, sum(wt / max(1e-6, sp) for wt, sp in zip(turn_weights, mac_spds))), 4) if mac_spds else 1.0
                rows.append(
                    {
                        "model": "flux2-klein-4b", "dataset": sess.dataset, "case_id": sess.case_id,
                        "session_type": sess.session_type, "protocol": proto, "turns": len(turns),
                        "arm": arm, "cum_total_s": round(cum_a, 3),
                        "amortized_speedup": round(cum_nat / max(1e-6, cum_a), 4),
                        "mac_speedup": mac_spd,
                        "break_even_round": _compute_break_even(arm_times, nat_times),
                        "mse_psnr": p_info["mse_psnr"],
                        "finite_psnr": p_info["finite_psnr"],
                        "mean_psnr": p_info["mse_psnr"],
                        "exact_match_rate": p_info["exact_match_rate"],
                        "fallback_rate": fb_rate,
                        "c1_hit_rate": c1_rate,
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


def _eval_sessions_qwen(
    rt: PerRefQwenSCARuntime,
    sessions: list[PublicMultiTurnCase],
    cal: dict[str, Any],
    *,
    max_turns: int,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
    dc_combined: DBCacheConfig | None = None,
) -> list[dict[str, Any]]:
    cross_cfg = OnlineSelectorConfig.from_dict(cal["online_cross"])
    tc_coeffs = tuple(float(x) for x in cal["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))
    tc_safe = float(cal["teacache"]["safe_thresh"])
    dc_b = cal["cache_dit"]["base"]
    dc_safe = DBCacheConfig(fn_blocks=dc_b["fn_blocks"], bn_blocks=dc_b["bn_blocks"], max_warmup_steps=dc_b["max_warmup_steps"], max_continuous_cached_steps=dc_b["max_continuous_cached_steps"], residual_diff_threshold=float(cal["cache_dit"]["safe_thresh"]))
    eff_dc_combined = dc_combined if dc_combined is not None else dc_safe
    toca_b = cal["toca"]["base"]
    toca_safe = ToCaConfig(
        num_steps=28,
        num_layers=rt.n_layers,
        fresh_ratio=float(cal["toca"]["safe_fresh_ratio"]),
        fresh_threshold=int(cal["toca"].get("safe_fresh_threshold", toca_b["fresh_threshold"])),
        warmup_steps=cal["toca"].get("warmup_steps", toca_b.get("warmup_steps")),
    )
    rs_d = cal["regione"]["safe_cfg"]
    reg_safe = RegionEConfig(
        num_inference_steps=28, warmup_step=int(rs_d["warmup_step"]), post_step=int(rs_d["post_step"]),
        refresh_steps=tuple(int(x) for x in rs_d["refresh_steps"]), partition_threshold=float(rs_d["partition_threshold"]),
        cache_threshold=float(rs_d["cache_threshold"]), erosion_dilation=bool(rs_d["erosion_dilation"]),
        enable_avd=bool(rs_d["enable_avd"]), max_consecutive_avd_skips=int(rs_d.get("max_consecutive_avd_skips", 2)),
    )

    rows: list[dict[str, Any]] = []
    arms = (
        "Native",
        "Online-PerRef-AlgoOnly",
        "Online-PerRef-FullSystem",
        "Combined-Online+CacheDiT",
        "TeaCache-Safe",
        "CacheDiT-Safe",
        "ToCa-Safe",
        "RegionE-Safe",
    )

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
                    cur_imgs, pr, image_hashes=cur_hashes, schedule=build_qwen_schedule("Native", len(cur_imgs)),
                    seed=t_i, uninstrumented=True,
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
                    "model": "qwen-2509", "dataset": sess.dataset, "case_id": sess.case_id,
                    "session_type": sess.session_type, "protocol": proto, "turns": len(turns),
                    "arm": "Native", "cum_total_s": round(cum_nat, 3), "amortized_speedup": 1.0,
                    "break_even_round": None, "mse_psnr": None, "finite_psnr": None, "mean_psnr": None,
                    "exact_match_rate": 1.0, "fallback_rate": 0.0, "c1_hit_rate": 0.0, "mac_speedup": 1.0,
                    "psnrs": [999.0] * len(turns), "mses": [0.0] * len(turns), "exact_flags": [True] * len(turns),
                    "mean_lpips": 0.0, "worst_lpips": 0.0,
                    "mean_delta_clip_t": 0.0, "mean_delta_clip_i": 0.0,
                }
            )

            for arm in arms[1:]:
                arm_times: list[float] = []
                mac_spds: list[float] = []
                turn_weights: list[float] = []
                lps: list[float] = []
                psnrs: list[float] = []
                mses: list[float] = []
                exacts: list[bool] = []
                dcts: list[float] = []
                dcis: list[float] = []
                fb_cnt = 0
                fe = QwenZeroDriftFrontendCache()
                bank0 = None
                sk0 = None
                prev_arm_img = src_img

                for t_i, t_rec in enumerate(turns):
                    pr = str(t_rec["instruction"])
                    if proto == "FixedOrig-MultiRound" or t_i == 0:
                        cur_imgs = [src_img]
                        cur_hashes = [src_hash]
                    else:
                        cur_imgs = [src_img, prev_arm_img]
                        cur_hashes = [src_hash, rgb_sha256(prev_arm_img)]
                    sched = build_qwen_schedule("Native", len(cur_imgs))

                    if arm == "Online-PerRef-AlgoOnly":
                        if t_i == 0:
                            im_r, bank0, st_r = rt.generate(
                                cur_imgs, pr, image_hashes=cur_hashes, schedule=sched,
                                capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="bf16", packed_int8=False,
                                use_c1_cache=False, use_c2_vit_cache=False,
                                seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
                            )
                            sk0 = st_r["sketch_bank"]
                        else:
                            assert bank0 is not None and sk0 is not None
                            obs = make_gpu_observer(cross_cfg, [sk0], len(cur_imgs), dev)
                            im_r, _, st_r = rt.generate(
                                cur_imgs, pr, image_hashes=cur_hashes, schedule=sched,
                                supply_mode="resident", cross_bank=bank0, packed_int8=False,
                                use_c1_cache=False, use_c2_vit_cache=False,
                                online_observer=obs, seed=t_i,
                            )
                            dec = st_r.get("online_decision") or {}
                            if dec.get("fallback_mode") in ("late25", "full_fresh"):
                                fb_cnt += 1
                    elif arm in ("Online-PerRef-FullSystem", "Combined-Online+CacheDiT"):
                        if t_i == 0:
                            im_r, bank0, st_r = rt.generate(
                                cur_imgs, pr, image_hashes=cur_hashes, schedule=sched,
                                capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
                                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
                                seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
                            )
                            sk0 = st_r["sketch_bank"]
                        elif arm == "Combined-Online+CacheDiT":
                            assert bank0 is not None and sk0 is not None
                            im_r, st_r = run_qwen_online_plus_cachedit(
                                rt, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, seed=t_i,
                                cross_bank=bank0, sketch_banks=[sk0], cross_cfg=cross_cfg, dbcache_cfg=eff_dc_combined,
                                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, packed_int8=True,
                            )
                            dec = st_r.get("online_decision") or {}
                            if dec.get("fallback_mode") in ("late25", "full_fresh"):
                                fb_cnt += 1
                        else:
                            assert bank0 is not None and sk0 is not None
                            obs = make_gpu_observer(cross_cfg, [sk0], len(cur_imgs), dev)
                            im_r, _, st_r = rt.generate(
                                cur_imgs, pr, image_hashes=cur_hashes, schedule=sched,
                                supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                                online_observer=obs, seed=t_i,
                            )
                            dec = st_r.get("online_decision") or {}
                            if dec.get("fallback_mode") in ("late25", "full_fresh"):
                                fb_cnt += 1
                    elif arm == "TeaCache-Safe":
                        im_r, st_r = run_qwen_teacache(rt, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, seed=t_i, rel_l1_thresh=tc_safe, coefficients=tc_coeffs)
                    elif arm == "CacheDiT-Safe":
                        im_r, st_r = run_qwen_cachedit(rt, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, seed=t_i, cfg_spec=dc_safe)
                    elif arm == "ToCa-Safe":
                        im_r, st_r = run_qwen_toca(rt, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, seed=t_i, cfg_spec=toca_safe)
                    else:
                        im_r, st_r = run_qwen_naive_regione(rt, images=cur_imgs, image_hashes=cur_hashes, prompt=pr, seed=t_i, cfg_spec=reg_safe)

                    assert im_r is not None
                    arm_times.append(float(st_r["timings"]["total_request_s"]))
                    mac_spds.append(1.0 if (arm in ("Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem", "Combined-Online+CacheDiT") and t_i == 0) else float(st_r.get("theoretical_macs_speedup", 1.0)))
                    turn_weights.append(float(1 + len(cur_imgs)))
                    prev_arm_img = im_r
                    qm = compute_full_quality_metrics(
                        nat_outs[t_i], im_r, prompt=pr, ref_images=cur_imgs,
                        lpips_metric=lpips_m, clip_metric=clip_m,
                        cached_native_clip_t=nat_ct[t_i], cached_native_ref_sims=nat_ci[t_i],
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
                c1_rate = round(float(fe.stats()["c1_hit_rate"]), 4) if arm in ("Online-PerRef-FullSystem", "Combined-Online+CacheDiT") else 0.0
                fb_rate = round(fb_cnt / max(1, len(turns) - 1), 3) if arm in ("Online-PerRef-AlgoOnly", "Online-PerRef-FullSystem", "Combined-Online+CacheDiT") else 0.0
                mac_spd = round(sum(turn_weights) / max(1e-6, sum(wt / max(1e-6, sp) for wt, sp in zip(turn_weights, mac_spds))), 4) if mac_spds else 1.0
                rows.append(
                    {
                        "model": "qwen-2509", "dataset": sess.dataset, "case_id": sess.case_id,
                        "session_type": sess.session_type, "protocol": proto, "turns": len(turns),
                        "arm": arm, "cum_total_s": round(cum_a, 3),
                        "amortized_speedup": round(cum_nat / max(1e-6, cum_a), 4),
                        "mac_speedup": mac_spd,
                        "break_even_round": _compute_break_even(arm_times, nat_times),
                        "mse_psnr": p_info["mse_psnr"],
                        "finite_psnr": p_info["finite_psnr"],
                        "mean_psnr": p_info["mse_psnr"],
                        "exact_match_rate": p_info["exact_match_rate"],
                        "fallback_rate": fb_rate,
                        "c1_hit_rate": c1_rate,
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


def _aggregate_public_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["protocol"], r["arm"]), []).append(r)
    summary: list[dict[str, Any]] = []
    for (ds, proto, arm), items in sorted(groups.items()):
        lps = [float(x["mean_lpips"]) for x in items if x.get("mean_lpips") is not None]
        spds = [float(x["amortized_speedup"]) for x in items]
        fbs = [float(x["fallback_rate"]) for x in items if x.get("fallback_rate") is not None]
        c1s = [float(x["c1_hit_rate"]) for x in items if x.get("c1_hit_rate") is not None]

        if all(isinstance(x.get("psnrs"), list) for x in items):
            all_p: list[float] = []
            all_m: list[float] = []
            all_e: list[bool] = []
            for x in items:
                all_p.extend(float(v) for v in x["psnrs"])
                if isinstance(x.get("mses"), list) and len(x["mses"]) == len(x["psnrs"]):
                    all_m.extend(float(v) for v in x["mses"])
                if isinstance(x.get("exact_flags"), list) and len(x["exact_flags"]) == len(x["psnrs"]):
                    all_e.extend(bool(v) for v in x["exact_flags"])
            p_info = summarize_psnr_mse(
                all_p,
                mse_values=(all_m if len(all_m) == len(all_p) else None),
                exact_flags=(all_e if len(all_e) == len(all_p) else None),
            )
        else:
            p_info = summarize_psnr_mse([float(x["mean_psnr"]) for x in items if x.get("mean_psnr") is not None])

        summary.append(
            {
                "dataset": ds,
                "protocol": proto,
                "arm": arm,
                "n_sessions": len(items),
                "mse_psnr": p_info["mse_psnr"],
                "finite_psnr": p_info["finite_psnr"],
                "mean_psnr": p_info["mse_psnr"],
                "exact_match_rate": p_info["exact_match_rate"],
                "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
                "mean_amortized_speedup": round(float(statistics.mean(spds)), 4),
                "fallback_rate": round(float(statistics.mean(fbs)), 3) if fbs else 0.0,
                "c1_hit_rate": round(float(statistics.mean(c1s)), 3) if c1s else 0.0,
            }
        )
    return summary


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", cfg.get("shard", "H4D")))
    model = str(cfg["model"])
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        flux2_override=cfg.get("flux2_model"),
        clip_override=cfg.get("clip_model"),
        magicbrush_override=cfg.get("magicbrush_dir"),
        imgedit_override=cfg.get("imgedit_dir"),
        out_override=cfg.get("results_root"),
    )
    if (model == "qwen" and bool(cfg.get("skip_qwen", False))) or (model == "flux2" and bool(cfg.get("skip_flux2", False))):
        return skipped_by_flag_result(shard_id, f"{model} skipped by flag", out_dir, env_info)

    max_sessions = 2 if mode == "smoke" else 12
    sessions: list[PublicMultiTurnCase] = []
    if env_info.get("magicbrush_dataset"):
        sessions.extend(load_magicbrush_sessions(Path(env_info["magicbrush_dataset"]), max_sessions=max_sessions))
    if env_info.get("imgedit_dataset"):
        sessions.extend(load_imgedit_sessions(Path(env_info["imgedit_dataset"]), max_sessions=max_sessions))

    if not sessions:
        payload = {
            "shard": shard_id,
            "status": "skipped_missing_dataset",
            "reason": "Neither MagicBrush nor ImgEdit multi-turn dataset directory found offline.",
            "env": env_info,
            "download_hint": [
                "hf download osunlp/MagicBrush --repo-type dataset --local-dir /data7/homie/datasets/MagicBrush",
                "hf download sysuyy/ImgEdit --repo-type dataset --include '*Benchmark*' --local-dir /data7/homie/datasets/ImgEdit",
            ],
        }
        md = (
            f"# {shard_id} Skipped (Missing Public Multi-Turn Datasets)\n\n"
            "- **Status**: `skipped_missing_dataset`\n"
            f"- **Checked**: `magicbrush={env_info.get('magicbrush_dataset')}`, `imgedit={env_info.get('imgedit_dataset')}`\n"
        )
        write_shard_outputs(out_dir, payload, md)
        return payload

    model_path = find_flux2_model(cfg.get("flux2_model")) if model == "flux2" else find_qwen_model(cfg.get("qwen_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, f"Missing {model} weights", out_dir, env_info)

    cal_obj = _load_or_default_h4b_cal(model, cfg, out_dir)
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        warm_img, wh, ww = _resize_to_512_multiple32(sessions[0].source_image)
        if model == "flux2":
            pipe_f, load_info = load_flux2_pipeline(str(model_path), device=lease.torch_device)
            run_flux2_request(
                pipe_f, images=[warm_img], image_hashes=[rgb_sha256(warm_img)], prompt=str(sessions[0].turns[0]["instruction"]),
                height=wh, width=ww, num_inference_steps=4, seed=0, use_c1_cache=False, uninstrumented=True,
            )
            clean_cuda(dev)
            rows = _eval_sessions_flux2(pipe_f, sessions, cal_obj, max_turns=3, lpips_m=lpips_m, clip_m=clip_m, dev=dev)
            del pipe_f
        else:
            pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
            rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            w_q = warm_img.resize((512, 512), Image.Resampling.LANCZOS)
            rt_q.generate(
                [w_q], str(sessions[0].turns[0]["instruction"]), image_hashes=[rgb_sha256(w_q)],
                schedule=build_qwen_schedule("Native", 1), seed=0, uninstrumented=True,
            )
            clean_cuda(dev)
            _, dc_combined_q, _ = load_qwen_ortho_cal(cfg, out_dir, cal_obj)
            rows = _eval_sessions_qwen(
                rt_q, sessions, cal_obj, max_turns=3, lpips_m=lpips_m, clip_m=clip_m, dev=dev, dc_combined=dc_combined_q
            )
            del pipe_q, rt_q
        clean_cuda(dev)

    summary_rows = _aggregate_public_rows(rows)
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": model,
        "mode": mode,
        "gpu_idx": gpu_idx,
        "n_sessions": len(sessions),
        "datasets_found": sorted({s.dataset for s in sessions}),
        "load_info": load_info,
        "rows": rows,
        "summary": summary_rows,
        "wall_seconds": round(wall_s, 2),
        "finished_at": utc_now(),
    }
    md_lines = [
        f"# {shard_id}: Public Multi-Turn Datasets ({model})",
        "",
        f"- **Datasets**: `{payload['datasets_found']}` | **Sessions**: `{len(sessions)}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "| Dataset | Protocol | Arm | Sessions | MSE-PSNR | Fin-PSNR | Exact% | LPIPS | Amort Spd | FB% | C1-Hit% |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sr in summary_rows:
        ps_s = "Exact" if sr["mse_psnr"] is None and sr.get("exact_match_rate", 0.0) >= 0.999 else (f"{sr['mse_psnr']:.2f}" if sr["mse_psnr"] is not None else "-")
        fp_s = f"{sr['finite_psnr']:.2f}" if sr.get("finite_psnr") is not None else "-"
        md_lines.append(
            f"| {sr['dataset']} | {sr['protocol']} | {sr['arm']} | {sr['n_sessions']} | {ps_s} | {fp_s} | "
            f"{100.0 * float(sr.get('exact_match_rate', 0.0)):.1f}% | "
            f"{sr['mean_lpips'] if sr['mean_lpips'] is not None else '-'} | {sr['mean_amortized_speedup']:.3f}x | "
            f"{100.0 * float(sr.get('fallback_rate', 0.0)):.1f}% | {100.0 * float(sr.get('c1_hit_rate', 0.0)):.1f}% |"
        )
    write_shard_outputs(out_dir, payload, "\n".join(md_lines))
    return payload
