# SPDX-License-Identifier: Apache-2.0
"""Shard S7: Long-term roadmap (S4 Add/Drop remapping, Probe E2 token pruning, Probe B per-ref selective SCA, Probe F R=10 & H20 simulator)."""

from __future__ import annotations

import gc
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .common import clean_cuda, load_multiref_bundle, load_waterfall_bundle, percentile, skipped_shard_result, write_shard_outputs
from .contract import SCARefPlan, compact_active_indices
from .env_paths import GpuLease, discover_environment, find_clip_model, find_flux2_model, find_qwen_model, utc_now
from .flux2_runtime import Flux2C1Cache, Flux2PreRopeStepBank, load_flux2_pipeline, run_flux2_request
from .metrics import OfflineClipImageMetric, OfflineLpipsMetric, compute_image_metrics
from .qwen_runtime import (
    BRANCHES,
    TOTAL_STEPS,
    ArmSchedule,
    PerRefQwenSCARuntime,
    PreRopeQwenKVBank,
    QwenZeroDriftFrontendCache,
    build_qwen_schedule,
    build_qwen_swap_schedule,
    load_qwen_pipeline,
)


def remap_prerope_bank_refs(bank: PreRopeQwenKVBank | Flux2PreRopeStepBank, ref_map: dict[int, int]) -> Any:
    """Remap cached Pre-RoPE reference indices ``src_ref_k -> dst_ref_k`` without copying payload tensors."""
    if isinstance(bank, PreRopeQwenKVBank):
        out = PreRopeQwenKVBank(
            payload_dtype=bank.payload_dtype,
            group_size=bank.group_size,
            pin_memory=bank.pin_memory,
            keep_on_device=bank.keep_on_device,
            group_sizes=None,
            n_layers=bank.n_layers,
            sigmas=list(bank.sigmas),
            capture_calls=bank.capture_calls,
        )
        for (call_i, layer_i, src_k), val in bank.entries.items():
            if src_k in ref_map:
                out.entries[(call_i, layer_i, int(ref_map[src_k]))] = val
        return out

    out_f = Flux2PreRopeStepBank(
        payload_dtype=bank.payload_dtype,
        group_size=bank.group_size,
        pin_memory=bank.pin_memory,
        keep_on_device=bank.keep_on_device,
        capture_steps=bank.capture_steps,
    )
    for (step_i, layer_i, src_k), val in bank.entries.items():
        if src_k in ref_map:
            dst_k = int(ref_map[src_k])
            out_f.entries[(step_i, layer_i, dst_k)] = val
            if src_k in bank.ref_sha_by_k:
                out_f.ref_sha_by_k[dst_k] = bank.ref_sha_by_k[src_k]
            if src_k in bank.ref_tokens_by_k:
                out_f.ref_tokens_by_k[dst_k] = bank.ref_tokens_by_k[src_k]
    return out_f


def _build_qwen_selective_schedule(
    arm_name: str,
    n_refs: int,
    reuse_refs: tuple[int, ...] | list[int],
    *,
    mode: str,  # "within" or "cross"
    warmup: int = 14,
    steps: int = TOTAL_STEPS,
    branches: int = BRANCHES,
) -> ArmSchedule:
    reuse_set = set(int(k) for k in reuse_refs)
    actions = [[["fresh" for _ in range(n_refs)] for _ in range(branches)] for _ in range(steps)]
    origins: list[list[list[int | None]]] = [[[None for _ in range(n_refs)] for _ in range(branches)] for _ in range(steps)]
    for s in range(warmup, steps):
        if s == warmup:
            continue
        for b in range(branches):
            for k in range(n_refs):
                if k in reuse_set:
                    actions[s][b][k] = mode
                    origins[s][b][k] = warmup if mode == "within" else s
    return ArmSchedule(
        name=arm_name,
        steps=steps,
        branches=branches,
        n_refs=n_refs,
        actions=tuple(tuple(tuple(r) for r in sr) for sr in actions),
        origins=tuple(tuple(tuple(r) for r in sr) for sr in origins),
        bank_source="none" if mode == "within" else "same_asset",
    )


def _color_shift(ref: Image.Image, cand: Image.Image) -> dict[str, float]:
    a = np.asarray(ref.convert("RGB"), dtype=np.float32)
    b = np.asarray(cand.convert("RGB"), dtype=np.float32)
    return {
        "delta_rgb_mean_abs": float(np.abs(a.mean(axis=(0, 1)) - b.mean(axis=(0, 1))).max()),
        "delta_rgb_std_abs": float(np.abs(a.std(axis=(0, 1)) - b.std(axis=(0, 1))).max()),
    }


def _attn_token_masks_from_records(
    records: list[dict[str, Any]],
    ref_lengths: list[int],
    retention_ratio: float,
    *,
    block_align: int = 16,
) -> dict[int, torch.Tensor]:
    agg: dict[int, np.ndarray] = {k: np.zeros(n, dtype=np.float64) for k, n in enumerate(ref_lengths)}
    counts: dict[int, int] = {k: 0 for k in range(len(ref_lengths))}
    for rec in records:
        tmap = rec.get("token_scores") or {}
        for rk_raw, vec in tmap.items():
            rk = int(rk_raw)
            if rk in agg and len(vec) == ref_lengths[rk]:
                agg[rk] += np.asarray(vec, dtype=np.float64)
                counts[rk] += 1

    masks: dict[int, torch.Tensor] = {}
    for k, n_tok in enumerate(ref_lengths):
        raw_keep = int(round(n_tok * float(retention_ratio)))
        aligned_keep = ((max(1, raw_keep) + block_align - 1) // block_align) * block_align if n_tok >= block_align else raw_keep
        aligned_keep = max(1, min(n_tok, aligned_keep))
        scores = agg[k] / max(1, counts[k])
        top_idx = np.argsort(-scores, kind="stable")[:aligned_keep]
        m = torch.zeros(n_tok, dtype=torch.bool)
        m[torch.from_numpy(top_idx.copy()).long()] = True
        idx_aligned = compact_active_indices(m, block_align=block_align)
        final_mask = torch.zeros(n_tok, dtype=torch.bool)
        final_mask[idx_aligned.long()] = True
        masks[k] = final_mask
    return masks


# ---------------------------------------------------------------------------
# Calibrated Multi-Tenant Discrete-Event Serving Simulator (CPU fast path)
# ---------------------------------------------------------------------------


@dataclass
class _SimCacheItem:
    key: tuple[str, str]
    nbytes: int
    role: str
    remaining_uses: int
    saved_s: float
    last_used_seq: int


def run_calibrated_multitenant_sim(
    *,
    native_req_s: float,
    frontend_save_s: float,
    per_ref_compute_save_s: float,
    per_ref_kv_bytes: int,
    step_deadline_s: float,
    sweep_n_tenants: tuple[int, ...],
    sweep_rounds: tuple[int, ...],
    sweep_bw_gbps: tuple[float, ...],
    sweep_ram_gib: tuple[int, ...],
    sweep_s5_share: tuple[float, ...],
    abandon_prob: float = 0.2,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministic multi-tenant serving simulator calibrated from real S0/S4 H20 timings."""
    rng = np.random.default_rng(seed)
    k_refs = 3
    policies = ("Native", "Sync_H2D", "WholeBundle_Fallback", "SCA_Knapsack_LRU", "SCA_Knapsack_ValueDensity")
    rows: list[dict[str, Any]] = []

    for n_tenants in sweep_n_tenants:
        for r_rounds in sweep_rounds:
            # Generate deterministic request stream across N tenants x R rounds
            public_pool_ids = [f"pub_{i}" for i in range(6)]
            trace: list[tuple[int, int, list[tuple[str, str, str, int]]]] = []
            for r in range(r_rounds):
                for t_id in range(n_tenants):
                    if r > 0 and float(rng.random()) < abandon_prob and r == r_rounds - 1:
                        continue
                    refs = []
                    for rk in range(k_refs):
                        is_pub = rk == k_refs - 1 and (r_rounds > 1)
                        # Assign role S5_public with calibrated share
                        use_s5 = rk == (k_refs - 1)
                        refs.append((f"t{t_id}_r{rk}", f"t{t_id}", "S5_public" if use_s5 else "S2_private", max(1, r_rounds - r)))
                    trace.append((t_id, r, refs))

            for ram_gib in sweep_ram_gib:
                max_ram_bytes = int(ram_gib) * (1024**3)
                for s5_share in sweep_s5_share:
                    # Remap reference identities matching requested S5_share deterministically
                    mapped_trace = []
                    pub_rng = np.random.default_rng(seed + n_tenants * 17 + r_rounds)
                    for t_id, r, _ in trace:
                        m_refs = []
                        for rk in range(k_refs):
                            if rk == 2 and float(pub_rng.random()) < s5_share:
                                sha = public_pool_ids[int(pub_rng.integers(0, len(public_pool_ids)))]
                                scope = "__public_s5__"
                                role = "S5_public"
                                rem = max(2, (r_rounds - r) * 2)
                            elif rk == 0:
                                sha = f"anchor_t{t_id}"
                                scope = f"t{t_id}"
                                role = "S1_session_anchor"
                                rem = max(1, r_rounds - r)
                            else:
                                sha = f"priv_t{t_id}_k{rk}"
                                scope = f"t{t_id}"
                                role = "S2_private"
                                rem = max(1, 4 - min(3, r))
                            m_refs.append((scope, sha, role, rem))
                        mapped_trace.append((t_id, r, m_refs))

                    for bw_gbps in sweep_bw_gbps:
                        eff_bw_bps = float(bw_gbps) * 1e9 * 0.92
                        for pol in policies:
                            l1: dict[tuple[str, str], _SimCacheItem] = {}
                            bytes_used = 0
                            seq = 0
                            lats: list[float] = []
                            cum_wall = 0.0
                            eligible = 0
                            admitted_cnt = 0
                            fallback_cnt = 0
                            evictions = 0

                            for _, _, m_refs in mapped_trace:
                                if pol == "Native":
                                    cum_wall += native_req_s
                                    lats.append(native_req_s)
                                    continue

                                hits: list[int] = []
                                misses: list[int] = []
                                for rk, (scope, sha, role, rem) in enumerate(m_refs):
                                    seq += 1
                                    ckey = (scope, sha)
                                    ent = l1.get(ckey)
                                    if ent is not None:
                                        ent.last_used_seq = seq
                                        ent.remaining_uses = max(1, rem if role == "S5_public" else ent.remaining_uses - 1)
                                        hits.append(rk)
                                    else:
                                        misses.append(rk)

                                eligible += len(hits)
                                admitted: list[int] = []
                                h2d_stall = 0.0
                                if hits:
                                    one_ref_xfer_s = per_ref_kv_bytes / max(1.0, eff_bw_bps)
                                    if pol == "Sync_H2D":
                                        admitted = list(hits)
                                        h2d_stall = len(admitted) * one_ref_xfer_s
                                    elif pol == "WholeBundle_Fallback":
                                        if len(hits) * one_ref_xfer_s <= step_deadline_s:
                                            admitted = list(hits)
                                        else:
                                            fallback_cnt += len(hits)
                                    else:
                                        # Marginal Knapsack greedy admit
                                        cands = sorted(hits, key=lambda idx: -(m_refs[idx][3] * per_ref_compute_save_s / per_ref_kv_bytes))
                                        used_t = 0.0
                                        for idx in cands:
                                            if used_t + one_ref_xfer_s <= step_deadline_s:
                                                admitted.append(idx)
                                                used_t += one_ref_xfer_s
                                            else:
                                                fallback_cnt += 1

                                admitted_cnt += len(admitted)
                                fe_hits = len(hits)
                                fe_sav = frontend_save_s * (fe_hits / k_refs)
                                comp_s = max(0.25, native_req_s - fe_sav - len(admitted) * per_ref_compute_save_s)
                                req_s = comp_s + h2d_stall
                                cum_wall += req_s
                                lats.append(req_s)

                                for rk in misses:
                                    scope, sha, role, rem = m_refs[rk]
                                    ckey = (scope, sha)
                                    while bytes_used + per_ref_kv_bytes > max_ram_bytes and l1:
                                        if pol == "SCA_Knapsack_ValueDensity":
                                            vk = min(
                                                l1,
                                                key=lambda k: ((l1[k].remaining_uses * l1[k].saved_s) / l1[k].nbytes, l1[k].last_used_seq),
                                            )
                                        else:
                                            vk = min(l1, key=lambda k: l1[k].last_used_seq)
                                        vic = l1.pop(vk)
                                        bytes_used -= vic.nbytes
                                        evictions += 1
                                    if bytes_used + per_ref_kv_bytes <= max_ram_bytes:
                                        seq += 1
                                        l1[ckey] = _SimCacheItem(
                                            key=ckey,
                                            nbytes=per_ref_kv_bytes,
                                            role=role,
                                            remaining_uses=rem,
                                            saved_s=per_ref_compute_save_s,
                                            last_used_seq=seq,
                                        )
                                        bytes_used += per_ref_kv_bytes

                            n_req = len(lats)
                            rows.append(
                                {
                                    "n_tenants": n_tenants,
                                    "r_rounds": r_rounds,
                                    "ram_gib": ram_gib,
                                    "s5_share": s5_share,
                                    "bw_gbps": bw_gbps,
                                    "policy": pol,
                                    "requests": n_req,
                                    "throughput_req_s": round(n_req / max(1e-9, cum_wall), 4),
                                    "mean_lat_s": round(float(statistics.mean(lats)), 4),
                                    "p95_lat_s": round(percentile(lats, 0.95), 4),
                                    "fallback_rate": round(fallback_cnt / eligible, 4) if eligible > 0 else 0.0,
                                    "evictions": evictions,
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
        return skipped_shard_result("S7", "Neither Qwen-2509/2511 nor FLUX.2-klein-4B found", out_dir, env_info)

    wf = load_waterfall_bundle()
    dev6 = {c["id"]: c for c in load_multiref_bundle("multiref_dev6")["cases"]}
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    swap3 = next(sp for sp in wf["swap_pairs"] if sp["k"] == 3)
    s4_remap_rows: list[dict[str, Any]] = []
    token_prune_rows: list[dict[str, Any]] = []
    probe_b_rows: list[dict[str, Any]] = []
    r10_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        imgs_abc = [swap3[k]["variants"]["512"]["image"] for k in ("A", "B", "C")]
        shas_abc = [swap3[k]["variants"]["512"]["rgb_sha"] for k in ("A", "B", "C")]
        imgs_ab = imgs_abc[:2]
        shas_ab = shas_abc[:2]
        imgs_ac = [imgs_abc[0], imgs_abc[2]]
        shas_ac = [shas_abc[0], shas_abc[2]]

        probe_b_cids = ["dev_mo2", "dev_mc1"] if mode == "smoke" else ["dev_mo1", "dev_mo2", "dev_sc1", "dev_mc1", "dev_sco1"]
        prune_cids = ["dev_mo2"] if mode == "smoke" else ["dev_mo1", "dev_mo2", "dev_mc1"]

        # ------------------- Qwen-2509 Long-Term Parts (Part 1 & Part 3) -------------------
        if qwen_path is not None:
            pipe_q, _ = load_qwen_pipeline(str(qwen_path), device=lease.torch_device)
            rt_q = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
            late50_calls = {s * 2 + b for s in range(15, 28) for b in range(2)}

            # Part 1 (Qwen): S4 Add-Ref [A,B]->[A,B,C] & Drop-Ref [A,B,C]->[A,C] remapping
            fe_q = QwenZeroDriftFrontendCache()
            _, bank_ab_q, _ = rt_q.generate(
                imgs_ab, swap3["prompt_round1"], image_hashes=shas_ab, schedule=build_qwen_schedule("Native", 2),
                capture_cross_calls=late50_calls, capture_dtype="int8", frontend_cache=fe_q,
                use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True, seed=0,
            )
            assert bank_ab_q is not None
            nat_abc_q, _, nat_abc_st = rt_q.generate(
                imgs_abc, swap3["prompt_round2"], image_hashes=shas_abc, schedule=build_qwen_schedule("Native", 3), seed=0
            )
            add_q, _, add_st = rt_q.generate(
                imgs_abc, swap3["prompt_round2"], image_hashes=shas_abc,
                schedule=build_qwen_swap_schedule(3, unchanged_refs=(0, 1), recompute_layers=(), reuse_start=14, name="S4-AddRef"),
                supply_mode="async_h2d_int8", cross_bank=bank_ab_q, frontend_cache=fe_q, use_c1_cache=True, use_c2_vit_cache=True, seed=0,
            )
            assert nat_abc_q is not None and add_q is not None
            qm_add = compute_image_metrics(nat_abc_q, add_q, lpips_metric=lpips_m, clip_metric=clip_m)
            s4_remap_rows.append(
                {
                    "model": "qwen-2509",
                    "op": "add_ref_AB_to_ABC",
                    "psnr": round(float(qm_add["psnr"]), 3),
                    "lpips": None if qm_add["lpips"] is None else round(float(qm_add["lpips"]), 4),
                    "clip_sim": None if qm_add["clip_sim"] is None else round(float(qm_add["clip_sim"]), 4),
                    "e2e_speedup": round(nat_abc_st["timings"]["total_request_s"] / max(1e-6, add_st["timings"]["total_request_s"]), 3),
                    "mac_speedup": round(add_st["theoretical_macs_speedup"], 3),
                }
            )
            bank_ab_q.clear()

            _, bank_abc_q, _ = rt_q.generate(
                imgs_abc, swap3["prompt_round1"], image_hashes=shas_abc, schedule=build_qwen_schedule("Native", 3),
                capture_cross_calls=late50_calls, capture_dtype="int8", frontend_cache=fe_q,
                use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True, seed=0,
            )
            assert bank_abc_q is not None
            remapped_ac_q = remap_prerope_bank_refs(bank_abc_q, {0: 0, 2: 1})
            nat_ac_q, _, nat_ac_st = rt_q.generate(
                imgs_ac, swap3["prompt_round2"], image_hashes=shas_ac, schedule=build_qwen_schedule("Native", 2), seed=0
            )
            drop_q, _, drop_st = rt_q.generate(
                imgs_ac, swap3["prompt_round2"], image_hashes=shas_ac,
                schedule=build_qwen_schedule("Cross-SameStep-Late50", 2),
                supply_mode="async_h2d_int8", cross_bank=remapped_ac_q, frontend_cache=fe_q, use_c1_cache=True, use_c2_vit_cache=True, seed=0,
            )
            assert nat_ac_q is not None and drop_q is not None
            qm_drop = compute_image_metrics(nat_ac_q, drop_q, lpips_metric=lpips_m, clip_metric=clip_m)
            c_b_nat, c_b_drop = clip_m(nat_ac_q, imgs_abc[1]), clip_m(drop_q, imgs_abc[1])
            s4_remap_rows.append(
                {
                    "model": "qwen-2509",
                    "op": "drop_ref_ABC_to_AC_remapped",
                    "psnr": round(float(qm_drop["psnr"]), 3),
                    "lpips": None if qm_drop["lpips"] is None else round(float(qm_drop["lpips"]), 4),
                    "clip_sim": None if qm_drop["clip_sim"] is None else round(float(qm_drop["clip_sim"]), 4),
                    "ghost_b_dclip": round(c_b_drop - c_b_nat, 4) if (c_b_drop is not None and c_b_nat is not None) else None,
                    "e2e_speedup": round(nat_ac_st["timings"]["total_request_s"] / max(1e-6, drop_st["timings"]["total_request_s"]), 3),
                    "mac_speedup": round(drop_st["theoretical_macs_speedup"], 3),
                }
            )
            bank_abc_q.clear()

            # Part 3 (Qwen): Probe B Per-Ref Drift Heterogeneity & Per-Ref Selective SCA
            for cid in probe_b_cids:
                c = dev6[cid]
                imgs = [r["image"] for r in c["images"]]
                hashes = [r["rgb_sha"] for r in c["images"]]
                k_refs = len(imgs)
                fe_b = QwenZeroDriftFrontendCache()
                _, bank_b_i8, _ = rt_q.generate(
                    imgs, c["p1_prompt"], image_hashes=hashes, schedule=build_qwen_schedule("Native", k_refs),
                    capture_cross_calls=late50_calls, capture_dtype="int8", frontend_cache=fe_b,
                    use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True, seed=0,
                )
                _, d_ref_b, _ = rt_q.generate(
                    imgs, c["p1_prompt"], image_hashes=hashes, schedule=build_qwen_schedule("Native", k_refs),
                    capture_cross_calls={0, 8}, capture_dtype="bf16", seed=0,
                )
                nat_b, _, nat_b_st = rt_q.generate(
                    imgs, c["s2_prompt"], image_hashes=hashes, schedule=build_qwen_schedule("Native", k_refs),
                    drift_reference_bank=d_ref_b, drift_probe_steps=(0, 4), seed=0,
                )
                assert nat_b is not None and bank_b_i8 is not None
                by_ref: dict[int, list[float]] = {k: [] for k in range(k_refs)}
                for rec in nat_b_st["drift_records"]:
                    by_ref[int(rec["ref_idx"])].append(float(rec["k_rel_rms"]))
                mean_drifts = {k: (statistics.mean(v) if v else 0.0) for k, v in by_ref.items()}
                sens_k = max(mean_drifts, key=lambda k: mean_drifts[k])
                stable_ks = [k for k in range(k_refs) if k != sens_k]
                hetero = max(mean_drifts.values()) / max(1e-6, min(mean_drifts.values()))

                for arm_lbl, sched, sup_mode, bk in (
                    ("Within-PerRef-Selective", _build_qwen_selective_schedule("Within-PerRef", k_refs, stable_ks, mode="within"), "native", None),
                    ("Cross-WholeBundle", build_qwen_schedule("Cross-SameStep-Late50", k_refs), "async_h2d_int8", bank_b_i8),
                    ("Cross-SCA-PerRef-Selective", _build_qwen_selective_schedule("Cross-PerRef", k_refs, stable_ks, mode="cross"), "async_h2d_int8", bank_b_i8),
                ):
                    fe_b.reset_stats()
                    im_p, _, st_p = rt_q.generate(
                        imgs, c["s2_prompt"], image_hashes=hashes, schedule=sched, supply_mode=sup_mode,  # type: ignore[arg-type]
                        cross_bank=bk, frontend_cache=fe_b if bk is not None else None,
                        use_c1_cache=bk is not None, use_c2_vit_cache=bk is not None, seed=0,
                    )
                    assert im_p is not None
                    qm = compute_image_metrics(nat_b, im_p, lpips_metric=lpips_m, clip_metric=clip_m)
                    probe_b_rows.append(
                        {
                            "model": "qwen-2509",
                            "case_id": cid,
                            "k_refs": k_refs,
                            "sensitive_ref": sens_k,
                            "drift_heterogeneity_ratio": round(hetero, 2),
                            "arm": arm_lbl,
                            "psnr": round(float(qm["psnr"]), 3),
                            "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                            "mac_speedup": round(st_p["theoretical_macs_speedup"], 3),
                            "e2e_speedup": round(nat_b_st["timings"]["total_request_s"] / max(1e-6, st_p["timings"]["total_request_s"]), 3),
                        }
                    )
                    clean_cuda(dev)
                bank_b_i8.clear()
                if d_ref_b is not None:
                    d_ref_b.clear()

            del pipe_q, rt_q
            gc.collect()
            clean_cuda(dev)

        # ------------------- FLUX.2-klein-4B Long-Term Parts -------------------
        native_req_cal_s = 1.65
        fe_save_cal_s = 0.08
        per_ref_save_cal_s = 0.14
        per_ref_bytes_cal = 130 * 1024 * 1024
        if flux2_path is not None:
            pipe_f, _ = load_flux2_pipeline(str(flux2_path), device=lease.torch_device)
            # Warmup once
            run_flux2_request(pipe_f, images=imgs_ab, image_hashes=shas_ab, prompt=swap3["prompt_round1"], height=512, width=512, num_inference_steps=4, seed=0)

            # Part 1 (FLUX.2): Add-Ref & Drop-Ref
            c1_f = Flux2C1Cache()
            bank_ab_f = run_flux2_request(
                pipe_f, images=imgs_ab, image_hashes=shas_ab, prompt=swap3["prompt_round1"], height=512, width=512,
                num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1_f, capture_steps=(2, 3), capture_dtype="int8",
            )["capture_bank"]
            assert bank_ab_f is not None
            nat_abc_f = run_flux2_request(pipe_f, images=imgs_abc, image_hashes=shas_abc, prompt=swap3["prompt_round2"], height=512, width=512, num_inference_steps=4, seed=0)
            pls_add = {
                0: SCARefPlan(ref_idx=0, ref_sha256=shas_abc[0], reuse_steps=(2, 3), source_round=0),
                1: SCARefPlan(ref_idx=1, ref_sha256=shas_abc[1], reuse_steps=(2, 3), source_round=0),
                2: SCARefPlan(ref_idx=2, ref_sha256=shas_abc[2], reuse_steps=()),
            }
            add_f = run_flux2_request(
                pipe_f, images=imgs_abc, image_hashes=shas_abc, prompt=swap3["prompt_round2"], height=512, width=512,
                num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1_f, plans=pls_add, supply_mode="async_h2d_int8", cross_bank=bank_ab_f,
            )
            qm_add_f = compute_image_metrics(nat_abc_f["image"], add_f["image"], lpips_metric=lpips_m, clip_metric=clip_m)
            s4_remap_rows.append(
                {
                    "model": "flux2-klein-4b",
                    "op": "add_ref_AB_to_ABC",
                    "psnr": round(float(qm_add_f["psnr"]), 3),
                    "lpips": None if qm_add_f["lpips"] is None else round(float(qm_add_f["lpips"]), 4),
                    "clip_sim": None if qm_add_f["clip_sim"] is None else round(float(qm_add_f["clip_sim"]), 4),
                    "e2e_speedup": round(nat_abc_f["timings"]["total_request_s"] / max(1e-6, add_f["timings"]["total_request_s"]), 3),
                    "mac_speedup": round(add_f["theoretical_macs_speedup"], 3),
                }
            )
            bank_ab_f.clear()

            bank_abc_f = run_flux2_request(
                pipe_f, images=imgs_abc, image_hashes=shas_abc, prompt=swap3["prompt_round1"], height=512, width=512,
                num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1_f, capture_steps=(2, 3), capture_dtype="int8",
            )["capture_bank"]
            assert bank_abc_f is not None
            remap_ac_f = remap_prerope_bank_refs(bank_abc_f, {0: 0, 2: 1})
            nat_ac_f = run_flux2_request(pipe_f, images=imgs_ac, image_hashes=shas_ac, prompt=swap3["prompt_round2"], height=512, width=512, num_inference_steps=4, seed=0)
            pls_drop = {k: SCARefPlan(ref_idx=k, ref_sha256=shas_ac[k], reuse_steps=(2, 3), source_round=0) for k in range(2)}
            drop_f = run_flux2_request(
                pipe_f, images=imgs_ac, image_hashes=shas_ac, prompt=swap3["prompt_round2"], height=512, width=512,
                num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1_f, plans=pls_drop, supply_mode="async_h2d_int8", cross_bank=remap_ac_f,
            )
            qm_drop_f = compute_image_metrics(nat_ac_f["image"], drop_f["image"], lpips_metric=lpips_m, clip_metric=clip_m)
            c_b_nf, c_b_df = clip_m(nat_ac_f["image"], imgs_abc[1]), clip_m(drop_f["image"], imgs_abc[1])
            s4_remap_rows.append(
                {
                    "model": "flux2-klein-4b",
                    "op": "drop_ref_ABC_to_AC_remapped",
                    "psnr": round(float(qm_drop_f["psnr"]), 3),
                    "lpips": None if qm_drop_f["lpips"] is None else round(float(qm_drop_f["lpips"]), 4),
                    "clip_sim": None if qm_drop_f["clip_sim"] is None else round(float(qm_drop_f["clip_sim"]), 4),
                    "ghost_b_dclip": round(c_b_df - c_b_nf, 4) if (c_b_df is not None and c_b_nf is not None) else None,
                    "e2e_speedup": round(nat_ac_f["timings"]["total_request_s"] / max(1e-6, drop_f["timings"]["total_request_s"]), 3),
                    "mac_speedup": round(drop_f["theoretical_macs_speedup"], 3),
                }
            )
            bank_abc_f.clear()

            # Part 2: Probe E2 Attention-Guided Block-Aligned Spatial Token Pruning (block_align=16)
            for cid in prune_cids:
                c = dev6[cid]
                imgs = [r["image"] for r in c["images"]]
                hashes = [r["rgb_sha"] for r in c["images"]]
                k_refs = len(imgs)
                c1_p = Flux2C1Cache()
                src_p = run_flux2_request(
                    pipe_f, images=imgs, image_hashes=hashes, prompt=c["p1_prompt"], height=512, width=512,
                    num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1_p, capture_steps=(2, 3), capture_dtype="int8",
                    measure_noisy_to_ref_attn=True, measure_per_token_attn=True,
                )
                bk_p = src_p["capture_bank"]
                assert bk_p is not None
                ref_lens = src_p["tokens"]["per_ref_tokens"]
                nat_p = run_flux2_request(pipe_f, images=imgs, image_hashes=hashes, prompt=c["s2_prompt"], height=512, width=512, num_inference_steps=4, seed=0)

                late_recs = [r for r in src_p["attn_mass_records"] if int(r["step"]) in (2, 3)]
                m75 = _attn_token_masks_from_records(late_recs, ref_lens, 0.75, block_align=16)
                m50 = _attn_token_masks_from_records(late_recs, ref_lens, 0.50, block_align=16)
                gen_r = torch.Generator().manual_seed(0)
                m_rand50 = {}
                for k_i, n_t in enumerate(ref_lens):
                    keep_n = int(m50[k_i].sum().item())
                    perm = torch.randperm(n_t, generator=gen_r)[:keep_n]
                    rm = torch.zeros(n_t, dtype=torch.bool)
                    rm[perm] = True
                    m_rand50[k_i] = rm

                for arm_lbl, mask_map in (("Full-100%", None), ("AttnPrune-75%", m75), ("AttnPrune-50%", m50), ("Random-50%", m_rand50)):
                    pls_m = {
                        k: SCARefPlan(
                            ref_idx=k, ref_sha256=hashes[k], reuse_steps=(2, 3), source_round=0,
                            token_mask=None if mask_map is None else mask_map[k],
                        )
                        for k in range(k_refs)
                    }
                    res_p = run_flux2_request(
                        pipe_f, images=imgs, image_hashes=hashes, prompt=c["s2_prompt"], height=512, width=512,
                        num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1_p, plans=pls_m,
                        supply_mode="async_h2d_int8" if mask_map is None else "sync_h2d_bf16", cross_bank=bk_p,
                    )
                    qm = compute_image_metrics(nat_p["image"], res_p["image"], lpips_metric=lpips_m, clip_metric=clip_m)
                    kept_frac = 1.0 if mask_map is None else sum(int(mask_map[k].sum().item()) for k in range(k_refs)) / max(1, sum(ref_lens))
                    eff_mib = (bk_p.nbytes * kept_frac) / (1024**2)
                    token_prune_rows.append(
                        {
                            "case_id": cid,
                            "arm": arm_lbl,
                            "kept_ratio": round(kept_frac, 3),
                            "effective_kv_mib": round(eff_mib, 2),
                            "psnr": round(float(qm["psnr"]), 3),
                            "ssim": round(float(qm["ssim"]), 4),
                            "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                            "clip_sim": None if qm["clip_sim"] is None else round(float(qm["clip_sim"]), 4),
                            **_color_shift(nat_p["image"], res_p["image"]),
                            "mac_speedup": round(res_p["theoretical_macs_speedup"], 3),
                        }
                    )
                    clean_cuda(dev)
                bk_p.clear()

            # Part 3 (FLUX.2): Probe B Per-Ref Selective SCA
            for cid in probe_b_cids:
                c = dev6[cid]
                imgs = [r["image"] for r in c["images"]]
                hashes = [r["rgb_sha"] for r in c["images"]]
                k_refs = len(imgs)
                c1_bf = Flux2C1Cache()
                bk_f = run_flux2_request(
                    pipe_f, images=imgs, image_hashes=hashes, prompt=c["p1_prompt"], height=512, width=512,
                    num_inference_steps=4, seed=0, use_c1_cache=True, c1_cache=c1_bf, capture_steps=(2, 3), capture_dtype="int8",
                )["capture_bank"]
                dref_f = run_flux2_request(
                    pipe_f, images=imgs, image_hashes=hashes, prompt=c["p1_prompt"], height=512, width=512,
                    num_inference_steps=4, seed=0, capture_steps=(0, 1), capture_dtype="bf16",
                )["capture_bank"]
                nat_bf = run_flux2_request(
                    pipe_f, images=imgs, image_hashes=hashes, prompt=c["s2_prompt"], height=512, width=512,
                    num_inference_steps=4, seed=0, drift_reference_bank=dref_f, drift_probe_steps=(0, 1),
                )
                assert bk_f is not None
                native_req_cal_s = float(nat_bf["timings"]["total_request_s"])
                fe_save_cal_s = float(nat_bf["timings"]["preprocess_s"] + nat_bf["timings"]["vae_encode_s"])
                per_ref_bytes_cal = max(1, bk_f.nbytes // k_refs)

                by_ref_f: dict[int, list[float]] = {k: [] for k in range(k_refs)}
                for rec in nat_bf["drift_records"]:
                    by_ref_f[int(rec["ref_idx"])].append(float(rec["k_rel_rms"]))
                mean_df = {k: (statistics.mean(v) if v else 0.0) for k, v in by_ref_f.items()}
                sens_k = max(mean_df, key=lambda k: mean_df[k])
                stable_ks = [k for k in range(k_refs) if k != sens_k]
                hetero_f = max(mean_df.values()) / max(1e-6, min(mean_df.values()))

                pls_within = {k: SCARefPlan(ref_idx=k, ref_sha256=hashes[k], reuse_steps=(1, 2, 3) if k in stable_ks else (), anchor_step=0) for k in range(k_refs)}
                pls_whole = {k: SCARefPlan(ref_idx=k, ref_sha256=hashes[k], reuse_steps=(2, 3), source_round=0) for k in range(k_refs)}
                pls_sel = {k: SCARefPlan(ref_idx=k, ref_sha256=hashes[k], reuse_steps=(2, 3) if k in stable_ks else (), source_round=0) for k in range(k_refs)}

                for arm_lbl, pls, sup_mode, bk, cap_w, use_c1 in (
                    ("Within-PerRef-Selective", pls_within, "native", None, 0, False),
                    ("Cross-WholeBundle", pls_whole, "async_h2d_int8", bk_f, None, True),
                    ("Cross-SCA-PerRef-Selective", pls_sel, "async_h2d_int8", bk_f, None, True),
                ):
                    rf = run_flux2_request(
                        pipe_f, images=imgs, image_hashes=hashes, prompt=c["s2_prompt"], height=512, width=512,
                        num_inference_steps=4, seed=0, use_c1_cache=use_c1, c1_cache=c1_bf if use_c1 else None,
                        plans=pls, supply_mode=sup_mode, cross_bank=bk, capture_within_step=cap_w,  # type: ignore[arg-type]
                    )
                    qm = compute_image_metrics(nat_bf["image"], rf["image"], lpips_metric=lpips_m, clip_metric=clip_m)
                    probe_b_rows.append(
                        {
                            "model": "flux2-klein-4b",
                            "case_id": cid,
                            "k_refs": k_refs,
                            "sensitive_ref": sens_k,
                            "drift_heterogeneity_ratio": round(hetero_f, 2),
                            "arm": arm_lbl,
                            "psnr": round(float(qm["psnr"]), 3),
                            "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                            "mac_speedup": round(rf["theoretical_macs_speedup"], 3),
                            "e2e_speedup": round(nat_bf["timings"]["total_request_s"] / max(1e-6, rf["timings"]["total_request_s"]), 3),
                        }
                    )
                    clean_cuda(dev)
                bk_f.clear()
                if dref_f is not None:
                    dref_f.clear()

            # Part 4a: Probe F R=10 Long-Chain Anchor Stability on FLUX.2 dev_mo2
            c_mo2 = dev6["dev_mo2"]
            imgs_mo2 = [r["image"] for r in c_mo2["images"]]
            shas_mo2 = [r["rgb_sha"] for r in c_mo2["images"]]
            n_chain = 5 if mode == "smoke" else 10
            chain_prompts = [
                c_mo2["p1_prompt"],
                c_mo2["s1_prompt"],
                c_mo2["s2_prompt"],
                "Place the bird and wristwatch on a rustic pine workbench beside open blueprint scrolls.",
                "Add soft afternoon window rays highlighting the brass watch case and feathers.",
                "Shift the mood to cool Nordic daylight on slate stone with crisp shadows.",
                "Place both objects in a sunlit conservatory next to potted ferns.",
                "Introduce warm tungsten desk-lamp glow against evening dusk tones.",
                "Render on a clean light-oak studio table with minimal diffused shadows.",
                "Preserve the exact composition and apply fine macro surface sharpness.",
            ][:n_chain]
            nat_chain_imgs = []
            nat_chain_times = []
            for r_i, p in enumerate(chain_prompts):
                rn = run_flux2_request(pipe_f, images=imgs_mo2, image_hashes=shas_mo2, prompt=p, height=512, width=512, num_inference_steps=4, seed=r_i)
                nat_chain_imgs.append(rn["image"])
                nat_chain_times.append(float(rn["timings"]["total_request_s"]))

            for arm_lbl, refresh_every in (("Fixed-Round0-CleanAnchor", None), ("Periodic-CleanAnchorPool-5", 5)):
                c1_c = Flux2C1Cache()
                cur_bank = None
                times_c: list[float] = []
                for r_i, p in enumerate(chain_prompts):
                    is_refresh = r_i == 0 or (refresh_every is not None and r_i % refresh_every == 0)
                    if is_refresh:
                        rc = run_flux2_request(
                            pipe_f, images=imgs_mo2, image_hashes=shas_mo2, prompt=p, height=512, width=512,
                            num_inference_steps=4, seed=r_i, use_c1_cache=True, c1_cache=c1_c, capture_steps=(2, 3), capture_dtype="int8",
                        )
                        if cur_bank is not None:
                            cur_bank.clear()
                        cur_bank = rc["capture_bank"]
                        times_c.append(float(rc["timings"]["total_request_s"]))
                        lp_val = 0.0
                        psnr_val = 999.0
                    else:
                        pls_c = {k: SCARefPlan(ref_idx=k, ref_sha256=shas_mo2[k], reuse_steps=(2, 3), source_round=0) for k in range(2)}
                        rc = run_flux2_request(
                            pipe_f, images=imgs_mo2, image_hashes=shas_mo2, prompt=p, height=512, width=512,
                            num_inference_steps=4, seed=r_i, use_c1_cache=True, c1_cache=c1_c, plans=pls_c, supply_mode="async_h2d_int8", cross_bank=cur_bank,
                        )
                        times_c.append(float(rc["timings"]["total_request_s"]))
                        qm = compute_image_metrics(nat_chain_imgs[r_i], rc["image"], lpips_metric=lpips_m)
                        lp_val = None if qm["lpips"] is None else float(qm["lpips"])
                        psnr_val = float(qm["psnr"])
                    r10_rows.append(
                        {
                            "arm": arm_lbl,
                            "round_idx": r_i,
                            "is_refresh": is_refresh,
                            "total_s": round(times_c[-1], 4),
                            "native_s": round(nat_chain_times[r_i], 4),
                            "cum_speedup": round(sum(nat_chain_times[: r_i + 1]) / max(1e-6, sum(times_c)), 3),
                            "psnr": round(psnr_val, 3),
                            "lpips": None if lp_val is None else round(lp_val, 4),
                        }
                    )
                if cur_bank is not None:
                    cur_bank.clear()
                clean_cuda(dev)

            del pipe_f
            clean_cuda(dev)

    # Read optional real S0/S4 calibration from same run_dir root if available
    res_root = Path(cfg.get("results_root") or out_dir.parent)
    if (res_root / "S0" / "result.json").is_file() and (res_root / "S4" / "result.json").is_file():
        try:
            s4_d = json.loads((res_root / "S4" / "result.json").read_text(encoding="utf-8"))
            nat_row = next((x for x in s4_d.get("ladder_summary_512", []) if x["arm"] == "Native"), None)
            i8_row = next((x for x in s4_d.get("ladder_summary_512", []) if x["arm"] == "Async-H2D-INT8-Fused"), None)
            if nat_row and i8_row:
                native_req_cal_s = float(nat_row["mean_total_s"])
                per_ref_save_cal_s = max(0.05, (float(nat_row["mean_denoise_s"]) - float(i8_row["mean_denoise_s"])) / 2.5)
        except Exception:
            pass

    # Part 4b: H20-Calibrated Multi-Tenant Discrete-Event Serving Simulator
    sim_rows = run_calibrated_multitenant_sim(
        native_req_s=native_req_cal_s,
        frontend_save_s=fe_save_cal_s,
        per_ref_compute_save_s=per_ref_save_cal_s,
        per_ref_kv_bytes=per_ref_bytes_cal,
        step_deadline_s=0.22,
        sweep_n_tenants=(8,) if mode == "smoke" else (4, 8, 16),
        sweep_rounds=(5,) if mode == "smoke" else (5, 10),
        sweep_bw_gbps=(1.0, 2.0, 4.0) if mode == "smoke" else (0.5, 1.0, 2.0, 4.0, 8.0),
        sweep_ram_gib=(16, 32),
        sweep_s5_share=(0.3,) if mode == "smoke" else (0.0, 0.3, 0.6),
    )

    payload = {
        "shard": "S7",
        "status": "ok",
        "mode": mode,
        "finished_at": utc_now(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "gpu": lease.info_before,
        "s4_add_drop_remap": s4_remap_rows,
        "probe_e2_token_prune": token_prune_rows,
        "probe_b_selective_sca": probe_b_rows,
        "probe_f_r10_chain": r10_rows,
        "multitenant_simulator": sim_rows,
        "calibration_inputs": {
            "native_req_s": round(native_req_cal_s, 4),
            "frontend_save_s": round(fe_save_cal_s, 4),
            "per_ref_compute_save_s": round(per_ref_save_cal_s, 4),
            "per_ref_kv_mib": round(per_ref_bytes_cal / (1024**2), 2),
        },
        "env": env_info,
    }

    lines = [
        "# S7: Long-Term Research Roadmap Closure (Add/Drop, Token Pruning, Probe B Selective SCA, R=10 & Simulator)",
        "",
        "## Part 1: Scenario `S4` Add-Ref & Drop-Ref Pre-RoPE Position Remapping",
        "",
        "| Model | Op | PSNR | LPIPS | CLIP | Ghost dCLIP | E2E Speedup | MAC Speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s4_remap_rows:
        lp = f"{r['lpips']:.4f}" if r["lpips"] is not None else "n/a"
        cl = f"{r['clip_sim']:.4f}" if r["clip_sim"] is not None else "n/a"
        gd = f"{r['ghost_b_dclip']:+.4f}" if r.get("ghost_b_dclip") is not None else "-"
        lines.append(f"| {r['model']} | {r['op']} | {r['psnr']:.3f} | {lp} | {cl} | {gd} | {r['e2e_speedup']:.3f}x | {r['mac_speedup']:.3f}x |")
    lines.extend(["", "## Part 2: Probe E2 Attention-Guided Block-Aligned Spatial Token Pruning (`block_align=16`)", "", "| Case | Arm | Kept Ratio | Eff KV (MiB) | PSNR | LPIPS | RGB Mean Shift | MAC Speedup |", "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in token_prune_rows:
        lp = f"{r['lpips']:.4f}" if r["lpips"] is not None else "n/a"
        lines.append(f"| {r['case_id']} | {r['arm']} | {r['kept_ratio']:.2f} | {r['effective_kv_mib']:.1f} | {r['psnr']:.3f} | {lp} | {r['delta_rgb_mean_abs']:.2f} | {r['mac_speedup']:.3f}x |")
    lines.extend(["", "## Part 3: Probe B Per-Ref Selective `SCA` vs WholeBundle & Strong Within-Round", "", "| Model | Case | K | Sens Ref | Hetero Ratio | Arm | PSNR | LPIPS | MAC Speedup | E2E Speedup |", "|---|---|---:|---:|---:|---|---:|---:|---:|---:|"])
    for r in probe_b_rows:
        lp = f"{r['lpips']:.4f}" if r["lpips"] is not None else "n/a"
        lines.append(
            f"| {r['model']} | {r['case_id']} | {r['k_refs']} | {r['sensitive_ref']} | {r['drift_heterogeneity_ratio']:.2f}x | "
            f"{r['arm']} | {r['psnr']:.3f} | {lp} | {r['mac_speedup']:.3f}x | {r['e2e_speedup']:.3f}x |"
        )
    lines.extend(["", f"## Part 4a: Probe F Long-Chain Anchor Stability (`R={n_chain}`)", "", "| Arm | Round | Refresh | Total(s) | Cum Speedup | LPIPS |", "|---|---:|---|---:|---:|---:|"])
    for r in r10_rows:
        lp = f"{r['lpips']:.4f}" if r["lpips"] is not None else "n/a"
        lines.append(f"| {r['arm']} | {r['round_idx']} | {r['is_refresh']} | {r['total_s']:.3f} | {r['cum_speedup']:.3f}x | {lp} |")

    write_shard_outputs(out_dir, payload, "\n".join(lines))
    return payload
