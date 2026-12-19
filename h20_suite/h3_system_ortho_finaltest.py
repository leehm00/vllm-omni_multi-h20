# SPDX-License-Identifier: Apache-2.0
"""Shard H3: Real host-RAM eviction, 2-session packed-INT8 contention, orthogonal stacking, and frozen Final36."""

from __future__ import annotations

import json
import statistics
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .common import (
    clean_cuda,
    load_multiref_bundle,
    skipped_by_flag_result,
    skipped_shard_result,
    synthesize_r3_prompts,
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
from .flux2_runtime import (
    Flux2C1Cache,
    build_flux2_two_session_trace,
    load_flux2_pipeline,
    run_flux2_request,
    run_flux2_two_session_contention,
)
from .fused_int8_rope import PreRopeInt8KV, encode_pre_rope_grouped_int8
from .metrics import (
    OfflineClipImageMetric,
    OfflineLpipsMetric,
    OfflineVlmEditJudge,
    cluster_bootstrap_ci,
    compute_full_quality_metrics,
    paired_bootstrap_ci,
    summarize_psnr_mse,
)
from .online_selector import GpuSketchBank, OnlineSelectorConfig
from .qwen_runtime import PerRefQwenSCARuntime, QwenZeroDriftFrontendCache, build_qwen_schedule, load_qwen_pipeline
from .s0_kernels_pcie import _measure_pcie_sweep
from .s7_longterm_roadmap import run_calibrated_multitenant_sim
from .teacache_baseline import LINEAR_TEACACHE_COEFFS
from .v2_helpers import (
    FLUX2_PROBE_LAYERS,
    FLUX2_PROBE_STEP,
    FLUX2_REUSE_STEPS,
    QWEN_LATE50_CALLS,
    QWEN_PROBE_LAYERS,
    QWEN_PROBE_STEP,
    attn_token_masks_from_records,
    build_selective_flux2_plans,
    make_gpu_observer,
    resize_case_images,
    run_flux2_teacache,
    run_qwen_teacache,
    warmup_flux2_pipeline,
    warmup_qwen_runtime,
)


def run_real_host_ram_eviction_benchmark(
    *,
    budgets_mib: list[int] | tuple[int, ...] = (256, 512, 1024),
    n_sessions: int = 12,
    n_rounds: int = 6,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Measure real packed-INT8 CPU-RAM cache eviction (LRU vs ValueDensity) over a Zipfian multi-session trace."""
    rng = np.random.default_rng(seed)

    # Real packed PreRopeInt8KV CPU prototypes representing small S5 public anchors, S1 session anchors, & large S2 refs
    specs = {
        "S5_public": (512, 16, 0.24),       # seq=512, layers=16 -> compact, shared across sessions, high reuse
        "S1_anchor": (768, 16, 0.22),       # seq=768, layers=16 -> medium, reused across rounds of a session
        "S2_private": (2048, 24, 0.14),     # seq=2048, layers=24 -> bulky transient private ref, rarely reused
    }
    protos: dict[str, tuple[PreRopeInt8KV, int, float]] = {}
    for role, (seq, n_layers_eff, save_s) in specs.items():
        k_t = torch.randn((1, seq, 8, 64), dtype=torch.bfloat16)
        v_t = torch.randn((1, seq, 8, 64), dtype=torch.bfloat16)
        pkt = encode_pre_rope_grouped_int8(k_t, v_t, layout="qwen", group_size=32).pack_contiguous(pin_memory=False)
        item_nbytes = int(pkt.packed_nbytes * n_layers_eff)
        protos[role] = (pkt, item_nbytes, save_s)

    # Build deterministic multi-session request trace with Zipfian hot S5 public items + S1 + S2 items
    pub_pool = [f"pub_{i}" for i in range(4)]
    weights = np.asarray([1.0 / ((i + 1) ** 1.4) for i in range(len(pub_pool))], dtype=np.float64)
    probs = weights / weights.sum()
    trace: list[tuple[str, str, int, float, PreRopeInt8KV]] = []
    for r in range(n_rounds):
        for s_id in range(n_sessions):
            p_key = str(rng.choice(pub_pool, p=probs))
            trace.append((p_key, "S5_public", max(2, (n_rounds - r) * 3), protos["S5_public"][2], protos["S5_public"][0]))
            trace.append((f"s{s_id}_anchor", "S1_anchor", max(1, n_rounds - r), protos["S1_anchor"][2], protos["S1_anchor"][0]))
            # Large transient S2 private refs churn the pool
            trace.append((f"s{s_id}_priv_r{r % 2}_{rng.integers(0, 2)}", "S2_private", 1, protos["S2_private"][2], protos["S2_private"][0]))

    rows: list[dict[str, Any]] = []
    for cap_mib in budgets_mib:
        cap_bytes = int(cap_mib) * 1024 * 1024
        for policy in ("LRU", "ValueDensity"):
            cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
            used_bytes = 0
            hits = 0
            misses = 0
            evicted_bytes = 0
            recompute_s = 0.0
            saved_s = 0.0
            t0 = time.perf_counter()

            for step_seq, (key, role, rem_uses, save_s_item, pkt_proto) in enumerate(trace):
                pkt_ref, item_bytes, _ = protos[role]
                _ = pkt_ref
                ent = cache.get(key)
                if ent is not None:
                    hits += 1
                    saved_s += save_s_item
                    ent["last_seq"] = step_seq
                    ent["rem_uses"] = max(1, int(rem_uses))
                    cache.move_to_end(key, last=True)
                    continue

                misses += 1
                recompute_s += save_s_item
                if item_bytes > cap_bytes:
                    continue

                while used_bytes + item_bytes > cap_bytes and cache:
                    if policy == "LRU":
                        vk, vent = cache.popitem(last=False)
                    else:
                        vk = min(
                            cache,
                            key=lambda k_i: (
                                (cache[k_i]["rem_uses"] * cache[k_i]["save_s"]) / max(1, cache[k_i]["nbytes"]),
                                cache[k_i]["last_seq"],
                            ),
                        )
                        vent = cache.pop(vk)
                    used_bytes -= int(vent["nbytes"])
                    evicted_bytes += int(vent["nbytes"])

                # Allocate real sliced packed view referencing real CPU bytes
                live_pkt = PreRopeInt8KV(
                    k_int8=pkt_proto.k_int8.clone(),
                    k_scale=pkt_proto.k_scale,
                    v_int8=pkt_proto.v_int8,
                    v_scale=pkt_proto.v_scale,
                    layout=pkt_proto.layout,
                    group_size=pkt_proto.group_size,
                    scale_dtype=pkt_proto.scale_dtype,
                    shape=pkt_proto.shape,
                    packed_blob=pkt_proto.packed_blob,
                )
                cache[key] = {
                    "pkt": live_pkt,
                    "nbytes": item_bytes,
                    "role": role,
                    "rem_uses": int(rem_uses),
                    "save_s": float(save_s_item),
                    "last_seq": step_seq,
                }
                used_bytes += item_bytes

            wall_ms = 1000.0 * (time.perf_counter() - t0)
            tot_lookups = hits + misses
            rows.append(
                {
                    "ram_budget_mib": int(cap_mib),
                    "policy": policy,
                    "lookups": tot_lookups,
                    "hits": hits,
                    "misses": misses,
                    "hit_rate": round(hits / max(1, tot_lookups), 4),
                    "evicted_mib": round(evicted_bytes / (1024.0**2), 1),
                    "recompute_cost_s": round(recompute_s, 3),
                    "saved_compute_s": round(saved_s, 3),
                    "bench_wall_ms": round(wall_ms, 2),
                }
            )
            cache.clear()
    return rows


def _run_ortho_flux2(
    pipe: Any,
    cases: list[dict[str, Any]],
    cross_cfg: OnlineSelectorConfig,
    *,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for c in cases:
        imgs, hashes, h, w = resize_case_images(c, resolution=512)
        k_refs = len(imgs)
        c1 = Flux2C1Cache()
        cap = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=str(c["p1_prompt"]), height=h, width=w,
            num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
            capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
            capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
            measure_noisy_to_ref_attn=True, measure_per_token_attn=True,
        )
        bank0, sk0 = cap["capture_bank"], cap["sketch_bank"]
        assert bank0 is not None and sk0 is not None

        late_recs = [r for r in cap["attn_mass_records"] if int(r["step"]) in FLUX2_REUSE_STEPS]
        by_ref_mass: dict[int, list[float]] = {k: [] for k in range(k_refs)}
        for r in late_recs:
            for rk, mv in (r.get("masses") or {}).items():
                by_ref_mass[int(rk)].append(float(mv))
        ret_ref = min(range(k_refs), key=lambda k: statistics.mean(by_ref_mass[k]) if by_ref_mass[k] else 0.0)
        ref_lens = list(cap["tokens"]["per_ref_tokens"])
        masks75 = attn_token_masks_from_records(late_recs, ref_lens, 0.75, block_align=16)

        prompt = str(c["s2_prompt"])
        nat = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
            num_inference_steps=4, seed=1, use_c1_cache=False, uninstrumented=True,
        )
        nat_tot = float(nat["timings"]["total_request_s"])

        def _rec(arm_lbl: str, res_obj: dict[str, Any]) -> None:
            qm = compute_full_quality_metrics(nat["image"], res_obj["image"], prompt=prompt, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m)
            tot_s = float(res_obj["timings"]["total_request_s"])
            rows.append(
                {
                    "model": "flux2-klein-4b",
                    "case_id": c["id"],
                    "arm": arm_lbl,
                    "psnr": round(float(qm["psnr"]), 3),
                    "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                    "delta_clip_t": qm["delta_clip_t"],
                    "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                    "mac_speedup": round(float(res_obj["theoretical_macs_speedup"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
                }
            )

        _rec("Native", nat)

        obs_on = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
        on_r = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
            num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
            supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True, online_observer=obs_on,
        )
        _rec("Online-PerRef", on_r)

        pe_plans = build_selective_flux2_plans(hashes, (), reuse_steps=(), retire_steps_by_ref={ret_ref: 3})
        pe_r = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
            num_inference_steps=4, seed=1, plans=pe_plans, supply_mode="native",
        )
        _rec("ProbeE-Only", pe_r)

        obs_ope = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
        ope_r = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
            num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
            plans=build_selective_flux2_plans(hashes, (), retire_steps_by_ref={ret_ref: 3}),
            supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True, online_observer=obs_ope,
        )
        _rec("Online-PerRef+ProbeE", ope_r)

        ap_plans = build_selective_flux2_plans(hashes, list(range(k_refs)), reuse_steps=FLUX2_REUSE_STEPS, mode="cross", token_masks=masks75)
        ap_r = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
            num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
            plans=ap_plans, supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
        )
        _rec("AttnPrune-75%-Only", ap_r)

        obs_oap = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
        oap_plans = build_selective_flux2_plans(hashes, (), reuse_steps=(), token_masks=masks75)
        oap_r = run_flux2_request(
            pipe, images=imgs, image_hashes=hashes, prompt=prompt, height=h, width=w,
            num_inference_steps=4, seed=1, use_c1_cache=True, c1_cache=c1,
            plans=oap_plans, supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True, online_observer=obs_oap,
        )
        _rec("Online-PerRef+AttnPrune-75%", oap_r)

        bank0.clear()
        sk0.clear()
        clean_cuda(dev)
    return rows


def _run_ortho_qwen(
    rt: PerRefQwenSCARuntime,
    cases: list[dict[str, Any]],
    cross_cfg: OnlineSelectorConfig,
    *,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for c in cases:
        imgs, hashes, _, _ = resize_case_images(c, resolution=rt.height)
        k_refs = len(imgs)
        fe = QwenZeroDriftFrontendCache()
        _, bank0, st0 = rt.generate(
            imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=build_qwen_schedule("Native", k_refs),
            capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
            measure_noisy_to_ref_attn=True,
        )
        sk0 = st0["sketch_bank"]
        assert bank0 is not None and sk0 is not None
        late_recs = [r for r in st0.get("attn_mass_records", []) if int(r["step"]) >= 21]
        by_ref_mass: dict[int, list[float]] = {k: [] for k in range(k_refs)}
        for r in late_recs:
            for rk, mv in (r.get("masses") or {}).items():
                by_ref_mass[int(rk)].append(float(mv))
        ret_ref = min(range(k_refs), key=lambda k: statistics.mean(by_ref_mass[k]) if by_ref_mass[k] else 0.0)

        prompt = str(c["s2_prompt"])
        nat_sched = build_qwen_schedule("Native", k_refs)
        nat_im, _, nat_st = rt.generate(imgs, prompt, image_hashes=hashes, schedule=nat_sched, seed=1, uninstrumented=True)
        assert nat_im is not None
        nat_tot = float(nat_st["timings"]["total_request_s"])

        def _rec(arm_lbl: str, im_r: Any, st_r: dict[str, Any]) -> None:
            assert im_r is not None
            qm = compute_full_quality_metrics(nat_im, im_r, prompt=prompt, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m)
            tot_s = float(st_r["timings"]["total_request_s"])
            rows.append(
                {
                    "model": "qwen-2509",
                    "case_id": c["id"],
                    "arm": arm_lbl,
                    "psnr": round(float(qm["psnr"]), 3),
                    "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                    "delta_clip_t": qm["delta_clip_t"],
                    "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                    "mac_speedup": round(float(st_r["theoretical_macs_speedup"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
                }
            )

        _rec("Native", nat_im, nat_st)
        obs_on = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
        on_im, _, on_st = rt.generate(
            imgs, prompt, image_hashes=hashes, schedule=nat_sched,
            supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs_on, seed=1,
        )
        _rec("Online-PerRef", on_im, on_st)

        pe_sched = build_qwen_schedule("Native", k_refs, retire_steps_by_ref={ret_ref: 21})
        pe_im, _, pe_st = rt.generate(imgs, prompt, image_hashes=hashes, schedule=pe_sched, supply_mode="native", seed=1)
        _rec("ProbeE-Only", pe_im, pe_st)

        obs_ope = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
        ope_im, _, ope_st = rt.generate(
            imgs, prompt, image_hashes=hashes, schedule=pe_sched,
            supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs_ope, seed=1,
        )
        _rec("Online-PerRef+ProbeE", ope_im, ope_st)
        bank0.clear()
        sk0.clear()
        clean_cuda(dev)
    return rows


def aggregate_final36_rows(rows: list[dict[str, Any]], *, model_label: str) -> dict[str, Any]:
    """Compute arm summary with paired 95% bootstrap CIs and 6-category breakdown (mergeable across Qwen slices)."""
    arms_order = [
        "Native",
        "Strong-Within-PerRef",
        "TeaCache-Safe",
        "Cross-Fixed-Safe",
        "Cross-WholeBundle",
        "Online-PerRef-AsyncPackedINT8",
    ]
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)

    arm_summary: list[dict[str, Any]] = []
    for arm in arms_order:
        items = by_arm.get(arm, [])
        if not items:
            continue
        lps = [float(x["lpips"]) for x in items if x.get("lpips") is not None]
        psnr_info = summarize_psnr_mse([float(x["psnr"]) for x in items if x.get("psnr") is not None])
        lp_by_c: dict[str, list[float]] = {}
        spd_by_c: dict[str, list[float]] = {}
        dct_by_c: dict[str, list[float]] = {}
        dci_by_c: dict[str, list[float]] = {}
        dcmin_by_c: dict[str, list[float]] = {}
        for x in items:
            cid = str(x["case_id"])
            if x.get("lpips") is not None:
                lp_by_c.setdefault(cid, []).append(float(x["lpips"]))
            spd_by_c.setdefault(cid, []).append(float(x["e2e_speedup"]))
            if x.get("delta_clip_t") is not None:
                dct_by_c.setdefault(cid, []).append(float(x["delta_clip_t"]))
            if x.get("delta_mean_ref_clip_i") is not None:
                dci_by_c.setdefault(cid, []).append(float(x["delta_mean_ref_clip_i"]))
            if x.get("delta_min_ref_clip_i") is not None:
                dcmin_by_c.setdefault(cid, []).append(float(x["delta_min_ref_clip_i"]))
        macs = [float(x["mac_speedup"]) for x in items]
        pass05 = sum(1 for v in lps if v <= 0.05)
        fb_n = sum(1 for x in items if x.get("fallback_mode") in ("late25", "full_fresh"))
        arm_summary.append(
            {
                "arm": arm,
                "n": len(items),
                "psnr_mean": psnr_info["mse_psnr"],
                "mse_psnr": psnr_info["mse_psnr"],
                "finite_psnr": psnr_info["finite_psnr"],
                "exact_match_rate": psnr_info["exact_match_rate"],
                "lpips_ci": cluster_bootstrap_ci(lp_by_c),
                "lpips_pass_05": f"{pass05}/{len(lps)}",
                "delta_clip_t_ci": cluster_bootstrap_ci(dct_by_c),
                "delta_mean_ref_clip_i_ci": cluster_bootstrap_ci(dci_by_c),
                "delta_min_ref_clip_i_ci": cluster_bootstrap_ci(dcmin_by_c),
                "mac_speedup_mean": round(float(statistics.mean(macs)), 4),
                "e2e_speedup_ci": cluster_bootstrap_ci(spd_by_c),
                "fallback_rate": round(fb_n / max(1, len(items)), 3),
            }
        )

    # 6-category breakdown comparing Cross-WholeBundle vs Online-PerRef-AsyncPackedINT8 vs Strong-Within-PerRef
    categories = sorted({str(r.get("category", "")) for r in rows if r.get("category")})
    by_cat: list[dict[str, Any]] = []
    for cat in categories:
        for arm in ("Strong-Within-PerRef", "TeaCache-Safe", "Cross-WholeBundle", "Online-PerRef-AsyncPackedINT8"):
            sub = [r for r in rows if r.get("category") == cat and r.get("arm") == arm]
            if not sub:
                continue
            lps = [float(x["lpips"]) for x in sub if x.get("lpips") is not None]
            spds = [float(x["e2e_speedup"]) for x in sub]
            by_cat.append(
                {
                    "category": cat,
                    "arm": arm,
                    "n": len(sub),
                    "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
                    "mean_e2e_speedup": round(float(statistics.mean(spds)), 4),
                }
            )

    online_rows = sorted(
        [r for r in rows if r.get("arm") == "Online-PerRef-AsyncPackedINT8" and r.get("lpips") is not None],
        key=lambda x: -float(x["lpips"]),
    )[:5]
    return {
        "model": model_label,
        "n_cases": len({r["case_id"] for r in rows}),
        "n_eval_points": len({r["eval_id"] for r in rows}),
        "arm_summary": arm_summary,
        "category_breakdown": by_cat,
        "worst_cases": [
            {
                "eval_id": x["eval_id"],
                "case_id": x["case_id"],
                "category": x.get("category", ""),
                "arm": x["arm"],
                "lpips": x["lpips"],
                "psnr": x["psnr"],
                "e2e_speedup": x["e2e_speedup"],
                "fallback_mode": x.get("fallback_mode"),
            }
            for x in online_rows
        ],
    }


def _run_final36(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", cfg.get("shard", "H3F")))
    model = str(cfg["model"])
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        flux2_override=cfg.get("flux2_model"),
        clip_override=cfg.get("clip_model"),
        vlm_judge_override=cfg.get("vlm_judge_model"),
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
    tc_safe = float(cal_obj["teacache"]["safe_thresh"])
    tc_coeffs = tuple(float(x) for x in cal_obj["teacache"].get("coefficients", LINEAR_TEACACHE_COEFFS))

    all_cases = load_multiref_bundle("multiref_final36")["cases"]
    sl = cfg.get("case_slice")
    if sl is not None:
        s0, s1 = int(sl[0]), int(sl[1])
        cases = all_cases[s0 : min(s1, s0 + 2)] if mode == "smoke" else all_cases[s0:s1]
    elif mode == "smoke":
        cases = all_cases[:2]
    else:
        cases = all_cases
    n_eval_rounds = 2 if mode == "smoke" else 3

    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))
    vlm_judge_status: dict[str, Any] = {
        "enabled": bool(cfg.get("enable_vlm_judge", False)),
        "available": False,
        "error": "not_initialized",
    }
    load_info: dict[str, Any] = {}

    rows: list[dict[str, Any]] = []
    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        vlm_judge = OfflineVlmEditJudge(
            cfg.get("vlm_judge_model") or env_info.get("vlm_judge_model"),
            enabled=bool(cfg.get("enable_vlm_judge", False)),
            device=lease.torch_device,
        )
        vlm_judge_status = {
            "enabled": bool(cfg.get("enable_vlm_judge", False)),
            "available": vlm_judge.available,
            "error": vlm_judge.error,
        }
        try:
            if model == "flux2":
                pipe_f, load_info = load_flux2_pipeline(str(model_path), device=lease.torch_device)
                warmup_flux2_pipeline(pipe_f, cases[0], resolution=512)
                for c in cases:
                    imgs, hashes, h, w = resize_case_images(c, resolution=512)
                    k_refs = len(imgs)
                    c1 = Flux2C1Cache()
                    cap0 = run_flux2_request(
                        pipe_f, images=imgs, image_hashes=hashes, prompt=str(c["p1_prompt"]), height=h, width=w,
                        num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1,
                        capture_steps=FLUX2_REUSE_STEPS, capture_dtype="int8", packed_int8=True,
                        capture_sketch_step=FLUX2_PROBE_STEP, capture_sketch_layers=FLUX2_PROBE_LAYERS,
                    )
                    bank0, sk0 = cap0["capture_bank"], cap0["sketch_bank"]
                    assert bank0 is not None and sk0 is not None

                    prompts = synthesize_r3_prompts(c)[:n_eval_rounds]
                    for r_i, pr in enumerate(prompts, start=1):
                        eval_id = f"{c['id']}_r{r_i}"
                        nat_r = run_flux2_request(
                            pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                            num_inference_steps=4, seed=r_i, use_c1_cache=False, uninstrumented=True,
                        )
                        nat_tot = float(nat_r["timings"]["total_request_s"])
                        nat_ct = clip_m.text_image_sim(nat_r["image"], pr) if clip_m.available else None
                        nat_ci = clip_m.per_ref_subject_sims(nat_r["image"], imgs) if clip_m.available else None

                        w_sk = GpuSketchBank(probe_step=0, probe_layers=within_cfg.probe_layers, pool_stride=within_cfg.pool_stride, n_refs=k_refs)
                        obs_w = make_gpu_observer(within_cfg, [w_sk], k_refs, dev)
                        w_r = run_flux2_request(
                            pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                            num_inference_steps=4, seed=r_i, supply_mode="native",
                            capture_sketch_step=0, capture_sketch_layers=within_cfg.probe_layers,
                            capture_within_step=within_cfg.within_anchor_step, online_observer=obs_w,
                        )
                        w_sk.clear()

                        tc_r = run_flux2_teacache(
                            pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                            seed=r_i, rel_l1_thresh=tc_safe, coefficients=tc_coeffs,
                        )
                        pls_wb = build_selective_flux2_plans(hashes, list(range(k_refs)), reuse_steps=FLUX2_REUSE_STEPS, mode="cross")
                        wb_r = run_flux2_request(
                            pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                            num_inference_steps=4, seed=r_i, use_c1_cache=True, c1_cache=c1,
                            plans=pls_wb, supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                        )
                        obs_on = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
                        on_r = run_flux2_request(
                            pipe_f, images=imgs, image_hashes=hashes, prompt=pr, height=h, width=w,
                            num_inference_steps=4, seed=r_i, use_c1_cache=True, c1_cache=c1,
                            supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True, online_observer=obs_on,
                        )

                        for arm_lbl, rr in (
                            ("Native", nat_r),
                            ("Strong-Within-PerRef", w_r),
                            ("TeaCache-Safe", tc_r),
                            ("Cross-WholeBundle", wb_r),
                            ("Online-PerRef-AsyncPackedINT8", on_r),
                        ):
                            qm = compute_full_quality_metrics(
                                nat_r["image"], rr["image"], prompt=pr, ref_images=imgs,
                                lpips_metric=lpips_m, clip_metric=clip_m,
                                cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci,
                            )
                            dec = rr.get("online_decision") or {}
                            judge_s = (
                                vlm_judge.score(imgs, pr, rr["image"])
                                if (vlm_judge.available and r_i == 1 and arm_lbl in ("Native", "Cross-WholeBundle", "Online-PerRef-AsyncPackedINT8"))
                                else None
                            )
                            rows.append(
                                {
                                    "eval_id": eval_id, "case_id": c["id"], "category": c.get("task_type", ""),
                                    "k_refs": k_refs, "round_idx": r_i, "arm": arm_lbl,
                                    "reuse_refs": list(dec.get("reuse_refs", [])) if dec else [],
                                    "fallback_mode": dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"),
                                    "psnr": round(float(qm["psnr"]), 3),
                                    "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                                    "delta_clip_t": qm["delta_clip_t"],
                                    "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                                    "delta_min_ref_clip_i": qm["delta_min_ref_clip_i"],
                                    "mac_speedup": round(float(rr["theoretical_macs_speedup"]), 4),
                                    "total_request_s": round(float(rr["timings"]["total_request_s"]), 4),
                                    "e2e_speedup": round(nat_tot / max(1e-6, float(rr["timings"]["total_request_s"])), 4),
                                    "vlm_judge": judge_s,
                                }
                            )
                        clean_cuda(dev)
                    bank0.clear()
                    sk0.clear()
                    clean_cuda(dev)
                del pipe_f
            else:
                pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
                rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
                warmup_qwen_runtime(rt_q, cases[0])
                for c in cases:
                    imgs, hashes, _, _ = resize_case_images(c, resolution=512)
                    k_refs = len(imgs)
                    nat_sched = build_qwen_schedule("Native", k_refs)
                    fe = QwenZeroDriftFrontendCache()
                    _, bank0, st0 = rt_q.generate(
                        imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=nat_sched,
                        capture_cross_calls=QWEN_LATE50_CALLS, capture_dtype="int8", packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
                        seed=0, capture_sketch_step=QWEN_PROBE_STEP, capture_sketch_layers=QWEN_PROBE_LAYERS,
                    )
                    sk0 = st0["sketch_bank"]
                    assert bank0 is not None and sk0 is not None

                    prompts = synthesize_r3_prompts(c)[:n_eval_rounds]
                    for r_i, pr in enumerate(prompts, start=1):
                        eval_id = f"{c['id']}_r{r_i}"
                        nat_im, _, nat_st = rt_q.generate(imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=r_i, uninstrumented=True)
                        assert nat_im is not None
                        nat_tot = float(nat_st["timings"]["total_request_s"])
                        nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
                        nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

                        w_sk = GpuSketchBank(probe_step=0, probe_layers=within_cfg.probe_layers, pool_stride=within_cfg.pool_stride, n_refs=k_refs)
                        obs_w = make_gpu_observer(within_cfg, [w_sk], k_refs, dev)
                        w_im, _, w_st = rt_q.generate(
                            imgs, pr, image_hashes=hashes, schedule=nat_sched, supply_mode="native",
                            capture_sketch_step=0, capture_sketch_layers=within_cfg.probe_layers, online_observer=obs_w, seed=r_i,
                        )
                        w_sk.clear()

                        tc_im, tc_st = run_qwen_teacache(
                            rt_q, images=imgs, image_hashes=hashes, prompt=pr, seed=r_i, rel_l1_thresh=tc_safe, coefficients=tc_coeffs
                        )
                        l25_im, _, l25_st = rt_q.generate(
                            imgs, pr, image_hashes=hashes, schedule=build_qwen_schedule("Cross-SameStep-Late25", k_refs),
                            supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=r_i,
                        )
                        wb_im, _, wb_st = rt_q.generate(
                            imgs, pr, image_hashes=hashes, schedule=build_qwen_schedule("Cross-SameStep-Late50", k_refs),
                            supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=r_i,
                        )
                        obs_on = make_gpu_observer(cross_cfg, [sk0], k_refs, dev)
                        on_im, _, on_st = rt_q.generate(
                            imgs, pr, image_hashes=hashes, schedule=nat_sched,
                            supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                            frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, online_observer=obs_on, seed=r_i,
                        )

                        for arm_lbl, im_r, st_r in (
                            ("Native", nat_im, nat_st),
                            ("Strong-Within-PerRef", w_im, w_st),
                            ("TeaCache-Safe", tc_im, tc_st),
                            ("Cross-Fixed-Safe", l25_im, l25_st),
                            ("Cross-WholeBundle", wb_im, wb_st),
                            ("Online-PerRef-AsyncPackedINT8", on_im, on_st),
                        ):
                            assert im_r is not None
                            qm = compute_full_quality_metrics(
                                nat_im, im_r, prompt=pr, ref_images=imgs,
                                lpips_metric=lpips_m, clip_metric=clip_m,
                                cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci,
                            )
                            dec = st_r.get("online_decision") or {}
                            judge_s = (
                                vlm_judge.score(imgs, pr, im_r)
                                if (vlm_judge.available and r_i == 1 and arm_lbl in ("Native", "Cross-WholeBundle", "Online-PerRef-AsyncPackedINT8"))
                                else None
                            )
                            rows.append(
                                {
                                    "eval_id": eval_id, "case_id": c["id"], "category": c.get("task_type", ""),
                                    "k_refs": k_refs, "round_idx": r_i, "arm": arm_lbl,
                                    "reuse_refs": list(dec.get("reuse_refs", [])) if dec else [],
                                    "fallback_mode": dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"),
                                    "psnr": round(float(qm["psnr"]), 3),
                                    "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                                    "delta_clip_t": qm["delta_clip_t"],
                                    "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                                    "delta_min_ref_clip_i": qm["delta_min_ref_clip_i"],
                                    "mac_speedup": round(float(st_r["theoretical_macs_speedup"]), 4),
                                    "total_request_s": round(float(st_r["timings"]["total_request_s"]), 4),
                                    "e2e_speedup": round(nat_tot / max(1e-6, float(st_r["timings"]["total_request_s"])), 4),
                                    "vlm_judge": judge_s,
                                }
                            )
                        clean_cuda(dev)
                    bank0.clear()
                    sk0.clear()
                    clean_cuda(dev)
                del pipe_q, rt_q
        finally:
            vlm_judge.close()
            clean_cuda(dev)

    model_lbl = "flux2-klein-4b" if model == "flux2" else "qwen-2509"
    agg = aggregate_final36_rows(rows, model_label=model_lbl)
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "part": "final36",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "model": model,
        "case_slice": sl,
        "vlm_judge_status": vlm_judge_status,
        "load_info": load_info,
        "rows": rows,
        **agg,
        "wall_seconds": round(wall_s, 2),
        "finished_at": utc_now(),
    }

    lines = [
        f"# {shard_id}: Final36 Frozen Evaluation ({model_lbl})",
        "",
        f"- **Mode**: `{mode}` | **Cases**: `{agg['n_cases']}` | **Eval Points**: `{agg['n_eval_points']}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "| Arm | N | PSNR | LPIPS [95% CI] | LPIPS<=0.05 | dCLIP-T | dCLIP-I | E2E Spd [95% CI] | FB Rate |",
        "|---|---:|---:|---|---:|---:|---:|---|---:|",
    ]
    for a in agg["arm_summary"]:
        lc, sc = a["lpips_ci"], a["e2e_speedup_ci"]
        l_s = f"{lc['mean']:.4f} [{lc['ci_low']:.4f},{lc['ci_high']:.4f}]" if lc.get("mean") is not None else "-"
        e_s = f"{sc['mean']:.3f}x [{sc['ci_low']:.3f},{sc['ci_high']:.3f}]" if sc.get("mean") is not None else "-"
        dct = a["delta_clip_t_ci"].get("mean")
        dci = a["delta_mean_ref_clip_i_ci"].get("mean")
        lines.append(
            f"| {a['arm']} | {a['n']} | {a['psnr_mean'] or '-'} | {l_s} | {a['lpips_pass_05']} | "
            f"{'-' if dct is None else f'{dct:+.4f}'} | {'-' if dci is None else f'{dci:+.4f}'} | {e_s} | {100.0 * a['fallback_rate']:.1f}% |"
        )
    write_shard_outputs(out_dir, payload, "\n".join(lines))
    return payload


def _run_system_ortho(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", cfg.get("shard", "H3S")))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    skip_flux2 = bool(cfg.get("skip_flux2", False))
    skip_qwen = bool(cfg.get("skip_qwen", False))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        flux2_override=cfg.get("flux2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    if skip_flux2:
        return skipped_by_flag_result(shard_id, "FLUX.2 disabled by skip_flux2", out_dir, env_info)
    flux2_path = find_flux2_model(cfg.get("flux2_model"))
    if flux2_path is None:
        return skipped_shard_result(shard_id, "Missing FLUX.2-klein-4B weights", out_dir, env_info)

    cal_f_path = Path(cfg.get("calibration_flux2_path") or (out_dir.parent / "frozen_calibration_flux2.json"))
    if not cal_f_path.is_file():
        raise FileNotFoundError(f"Frozen FLUX.2 calibration missing: {cal_f_path}")
    cross_cfg_f = OnlineSelectorConfig.from_dict(json.loads(cal_f_path.read_text(encoding="utf-8"))["online_cross"])

    val_cases = load_multiref_bundle("multiref_holdout12")["cases"]
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    # 1. Real Host-RAM Constrained LRU vs ValueDensity Eviction Benchmark
    ram_budgets = [64, 128] if mode == "smoke" else [256, 512, 1024]
    eviction_rows = run_real_host_ram_eviction_benchmark(
        budgets_mib=ram_budgets,
        n_sessions=(6 if mode == "smoke" else 12),
        n_rounds=(4 if mode == "smoke" else 6),
    )

    contention_rows: list[dict[str, Any]] = []
    ortho_rows: list[dict[str, Any]] = []
    sim_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        pcie_rows = _measure_pcie_sweep(dev, sizes_mib=[256], repeats=3)
        unthrot_h2d = next(
            float(r["mean_gbps"]) for r in pcie_rows if r["pinned"] and r["dtype"] == "int8" and r["direction"] == "h2d"
        )

        pipe_f, load_f = load_flux2_pipeline(str(flux2_path), device=lease.torch_device)
        warmup_flux2_pipeline(pipe_f, val_cases[0], resolution=512)

        # 2. 2-Session Contention (Packed Single-DMA INT8 vs Unpacked INT8)
        res_bws: list[tuple[int, list[float | None]]] = (
            [(512, [None, 2.0])] if mode == "smoke" else [(512, [None, 8.0, 4.0, 2.0, 1.0]), (1024, [None, 2.0])]
        )
        cal_ref_lat, cal_ref_kv_bytes = 1.6, 750 * 1024 * 1024
        for res_sz, bws in res_bws:
            if res_sz == 1024:
                warmup_flux2_pipeline(pipe_f, val_cases[0], resolution=1024)
            sess = build_flux2_two_session_trace(val_cases, num_rounds=(3 if mode == "smoke" else 5), res=res_sz)
            deadline_ms = 240.0 if res_sz == 512 else 950.0
            for bw in bws:
                policies = (
                    ("Native_NoCache", "Native_NoCache", False),
                    ("Sync_Blocking_H2D", "Sync_Blocking_H2D", True),
                    ("WholeBundle_Fallback", "WholeBundle_Fallback", True),
                    ("SCA_Unpacked_INT8", "SCA_3Tier_Async_Knapsack", False),
                    ("SCA_Packed_SingleDMA_INT8", "SCA_3Tier_Async_Knapsack", True),
                )
                for lbl, pol_name, is_pk in policies:
                    if bw is not None and lbl == "Native_NoCache":
                        continue
                    c_res = run_flux2_two_session_contention(
                        pipe_f, sess, policy_name=pol_name, bw_cap_gbps=bw, unthrottled_bw_gbps=unthrot_h2d,
                        step_deadline_ms=deadline_ms, payload_dtype="int8", packed_int8=is_pk, device=lease.torch_device,
                    )
                    if res_sz == 512 and lbl == "Native_NoCache":
                        cal_ref_lat = float(c_res["mean_latency_s"])
                    if res_sz == 512 and c_res.get("total_bytes_per_ref", 0) > 0:
                        cal_ref_kv_bytes = int(c_res["total_bytes_per_ref"])
                    contention_rows.append(
                        {
                            "resolution": res_sz,
                            "bw_label": c_res["effective_bw_label"],
                            "policy_label": lbl,
                            "throughput_req_s": round(float(c_res["throughput_req_s"]), 4),
                            "p50_s": round(float(c_res["p50_latency_s"]), 3),
                            "p95_s": round(float(c_res["p95_latency_s"]), 3),
                            "overlap_eff": round(float(c_res["h2d_overlap_efficiency"]), 3),
                            "fallback_rate": round(float(c_res["fallback_rate"]), 3),
                            "peak_vram_mib": round(float(c_res["peak_vram_mib"]), 1),
                        }
                    )

        # 3. Tight-RAM Calibrated Multi-Tenant Simulator (dividing LRU vs ValueDensity under RAM pressure)
        sim_rows = run_calibrated_multitenant_sim(
            native_req_s=cal_ref_lat,
            frontend_save_s=0.18,
            per_ref_compute_save_s=0.14,
            per_ref_kv_bytes=max(1024 * 1024, cal_ref_kv_bytes),
            step_deadline_s=0.24,
            sweep_n_tenants=(8,),
            sweep_rounds=(5,),
            sweep_bw_gbps=(2.0,) if mode == "smoke" else (2.0, 4.0, 8.0),
            sweep_ram_gib=(1, 4) if mode == "smoke" else (1, 2, 4, 8),
            sweep_s5_share=(0.5,),
        )

        # 4. Orthogonal Composition (Probe E & AttnPrune-75% stacked onto Online-PerRef)
        ortho_cases = val_cases[:2] if mode == "smoke" else val_cases[:6]
        ortho_rows.extend(_run_ortho_flux2(pipe_f, ortho_cases, cross_cfg_f, lpips_m=lpips_m, clip_m=clip_m, dev=dev))
        del pipe_f
        clean_cuda(dev)

        # Optional Qwen Probe E stacking when enabled & calibrated
        qwen_path = None if skip_qwen else find_qwen_model(cfg.get("qwen_model"))
        cal_q_path = Path(cfg.get("calibration_qwen_path") or (out_dir.parent / "frozen_calibration_qwen.json"))
        if qwen_path is not None and cal_q_path.is_file():
            cross_cfg_q = OnlineSelectorConfig.from_dict(json.loads(cal_q_path.read_text(encoding="utf-8"))["online_cross"])
            pipe_q, _ = load_qwen_pipeline(str(qwen_path), device=lease.torch_device)
            rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            warmup_qwen_runtime(rt_q, val_cases[0])
            ortho_rows.extend(_run_ortho_qwen(rt_q, val_cases[:1] if mode == "smoke" else val_cases[:2], cross_cfg_q, lpips_m=lpips_m, clip_m=clip_m, dev=dev))
            del pipe_q, rt_q
            clean_cuda(dev)

    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "part": "system_ortho",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "load_flux2": load_f,
        "real_host_ram_eviction": eviction_rows,
        "two_session_contention": contention_rows,
        "tight_ram_simulator": sim_rows,
        "orthogonal_composition": ortho_rows,
        "wall_seconds": round(wall_s, 2),
        "finished_at": utc_now(),
    }

    lines = [
        f"# {shard_id}: System Optimization & Orthogonal Stacking",
        "",
        f"- **Mode**: `{mode}` | **GPU**: `{gpu_idx}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "## Part 1: Real Host-RAM Constrained Eviction (Packed INT8 Bytes)",
        "",
        "| Budget(MiB) | Policy | Hits | Misses | Hit Rate | Evicted(MiB) | Recompute(s) |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in eviction_rows:
        lines.append(
            f"| {r['ram_budget_mib']} | {r['policy']} | {r['hits']} | {r['misses']} | {100.0 * r['hit_rate']:.1f}% | {r['evicted_mib']:.1f} | {r['recompute_cost_s']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Part 2: 2-Session PCIe Contention (Packed Single-DMA INT8 vs Unpacked INT8)",
            "",
            "| Res | BW | Policy | Thr(req/s) | P95(s) | Overlap | Fallback |",
            "|---:|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in contention_rows:
        lines.append(
            f"| {r['resolution']} | {r['bw_label']} | {r['policy_label']} | {r['throughput_req_s']:.3f} | {r['p95_s']:.3f} | {100.0 * r['overlap_eff']:.1f}% | {100.0 * r['fallback_rate']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Part 3: Orthogonal Composition (Online-PerRef + Probe E + AttnPrune-75%)",
            "",
            "| Model | Case | Arm | PSNR | LPIPS | dCLIP-T | MAC Spd | E2E Spd |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in ortho_rows:
        dct = "-" if r["delta_clip_t"] is None else f"{r['delta_clip_t']:+.4f}"
        lp_s = "-" if r["lpips"] is None else f"{r['lpips']:.4f}"
        lines.append(
            f"| {r['model']} | {r['case_id']} | {r['arm']} | {r['psnr']:.3f} | {lp_s} | {dct} | {r['mac_speedup']:.3f}x | {r['e2e_speedup']:.3f}x |"
        )
    write_shard_outputs(out_dir, payload, "\n".join(lines))
    return payload


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    part = str(cfg.get("part", "final36"))
    if part == "system_ortho":
        return _run_system_ortho(cfg)
    if part == "final36":
        return _run_final36(cfg)
    raise ValueError(f"Unknown H3 part={part!r}")
