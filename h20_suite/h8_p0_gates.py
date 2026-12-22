# SPDX-License-Identifier: Apache-2.0
"""P0 Gate Shards (H8): OmniGen2 calibration/guard/Chained isolation, 3-source Oracle, and Qwen temporal stride."""

from __future__ import annotations

import itertools
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from .common import (
    clean_cuda,
    load_multiref_bundle,
    load_waterfall_bundle,
    percentile,
    skipped_by_flag_result,
    skipped_shard_result,
    write_shard_outputs,
)
from .env_paths import (
    GpuLease,
    discover_environment,
    find_clip_model,
    find_imgedit_dataset,
    find_magicbrush_dataset,
    find_omnigen2_model,
    find_qwen_model,
    utc_now,
)
from .fused_int8_rope import PreRopeInt8KV, dequantize_grouped_int8
from .h5_ortho_scaling_probe import _load_frozen_cal
from .h6_matrix_closure import (
    _build_selective_omnigen2_schedule,
    _calibrate_omnigen2,
    _step_layout,
)
from .metrics import (
    OfflineClipImageMetric,
    OfflineLpipsMetric,
    compute_full_quality_metrics,
    compute_image_metrics,
    paired_bootstrap_ci,
    rgb_sha256,
)
from .omnigen2_runtime import (
    OMNIGEN2_NUM_STEPS,
    OMNIGEN2_PROBE_LAYERS,
    OmniGen2ZeroDriftFrontendCache,
    PerRefOmniGen2SCARuntime,
    PreRopeOmniGen2KVBank,
    build_3way_omnigen2_schedule,
    build_aging_handoff_omnigen2_schedule,
    build_omnigen2_schedule,
    load_omnigen2_pipeline,
    mutate_omnigen2_schedule_from_decision,
)
from .online_selector import OnlineDecision, OnlineSelectorConfig
from .public_datasets import PublicMultiTurnCase, load_imgedit_sessions, load_magicbrush_sessions
from .qwen_runtime import (
    BRANCHES as QWEN_BRANCHES,
    TOTAL_STEPS as QWEN_TOTAL_STEPS,
    PerRefQwenSCARuntime,
    PreRopeQwenKVBank,
    QwenZeroDriftFrontendCache,
    build_3way_qwen_schedule,
    build_aging_handoff_qwen_schedule,
    build_qwen_schedule,
    load_qwen_pipeline,
    mutate_qwen_schedule_from_decision,
    remap_schedule_cross_origins_strided,
)
from .v2_helpers import (
    QWEN_PROBE_LAYERS,
    default_selector_config,
    make_gpu_observer,
    remap_kv_bank_refs,
    remap_sketch_bank_refs,
    resize_case_images,
    warmup_omnigen2_runtime,
    warmup_qwen_runtime,
)


def _extract_h2d_metrics(st: dict[str, Any]) -> tuple[float, float]:
    h2d_mib = round(float(st.get("h2d_bytes", 0)) / (1024.0**2), 2)
    wait_s = float((st.get("timings") or {}).get("h2d_sync_wait_s", 0.0))
    return h2d_mib, round(wait_s * 1000.0, 2)


def _select_stratified_cal_cases(cal_all: list[dict[str, Any]], *, mode: str, n_formal: int = 4) -> list[dict[str, Any]]:
    if mode == "smoke":
        return cal_all[:2]
    k2 = [c for c in cal_all if len(c.get("images") or []) == 2]
    k3 = [c for c in cal_all if len(c.get("images") or []) >= 3]
    picked: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for bucket in (k2[:2], k3[:2], cal_all):
        for c in bucket:
            cid = str(c.get("id"))
            if cid not in seen_ids:
                seen_ids.add(cid)
                picked.append(c)
            if len(picked) >= n_formal:
                return picked
    return picked


def _entry_to_f32_kv(entry: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(entry, PreRopeInt8KV):
        k = dequantize_grouped_int8(entry.k_int8.cpu(), entry.k_scale.cpu(), out_dtype=torch.float32)
        v = dequantize_grouped_int8(entry.v_int8.cpu(), entry.v_scale.cpu(), out_dtype=torch.float32)
        return k, v
    k_t, v_t = entry
    return k_t.detach().cpu().float(), v_t.detach().cpu().float()


def _rel_l2(cur: torch.Tensor, ref: torch.Tensor) -> float:
    if tuple(cur.shape) != tuple(ref.shape):
        return 999.0
    den = float(torch.linalg.vector_norm(ref.reshape(-1)).item())
    if den <= 1e-12:
        return 0.0
    return float(torch.linalg.vector_norm((cur - ref).reshape(-1)).item()) / den


def _subset_kv_bank_calls(bank: PreRopeQwenKVBank, needed_calls: set[int]) -> PreRopeQwenKVBank:
    """Return a zero-copy view bank holding only entries for ``needed_calls`` so ``nbytes`` reflects true storage."""
    out = PreRopeQwenKVBank(
        payload_dtype=bank.payload_dtype,
        group_size=bank.group_size,
        pin_memory=bank.pin_memory,
        packed_int8=bank.packed_int8,
        keep_on_device=bank.keep_on_device,
        group_sizes=list(bank.group_sizes) if bank.group_sizes is not None else None,
        n_layers=bank.n_layers,
        sigmas=list(bank.sigmas),
        capture_calls=tuple(sorted(c for c in bank.capture_calls if c in needed_calls)),
        ref_sha_by_k=dict(bank.ref_sha_by_k),
        source_ref_hashes=tuple(bank.source_ref_hashes),
        bank_version=bank.bank_version,
    )
    for (call_i, layer_i, ref_k), val in bank.entries.items():
        if int(call_i) in needed_calls:
            out.entries[(call_i, layer_i, ref_k)] = val
    return out


def _pair_win_loss_tie(
    cand_rows: list[dict[str, Any]],
    ref_rows: list[dict[str, Any]],
    *,
    tol: float = 1e-4,
) -> dict[str, int]:
    ref_by_key = {(r["case_id"], r["prompt_key"]): r for r in ref_rows}
    wins = losses = ties = 0
    for r in cand_rows:
        rr = ref_by_key.get((r["case_id"], r["prompt_key"]))
        if rr is None or r.get("lpips") is None or rr.get("lpips") is None:
            continue
        diff = float(r["lpips"]) - float(rr["lpips"])
        if diff < -tol:
            wins += 1
        elif diff > tol:
            losses += 1
        else:
            ties += 1
    return {"wins": wins, "losses": losses, "ties": ties, "total": wins + losses + ties}


def _agg_eval_arm(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    sub = [r for r in rows if r["arm"] == arm]
    if not sub:
        return {"arm": arm, "n": 0}
    lps = [float(r["lpips"]) for r in sub if r.get("lpips") is not None]
    macs = [float(r["mac_speedup"]) for r in sub if r.get("mac_speedup") is not None]
    e2es = [float(r["e2e_speedup"]) for r in sub if r.get("e2e_speedup") is not None]
    fbs = sum(1 for r in sub if r.get("fallback_mode") in ("late25", "full_fresh"))
    pass05 = sum(1 for v in lps if v <= 0.05)
    stale = sum(int(r.get("stale_ref_reads", 0)) for r in sub)
    return {
        "arm": arm,
        "n": len(sub),
        "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
        "p90_lpips": round(float(percentile(lps, 0.90)), 4) if lps else None,
        "max_lpips": round(float(max(lps)), 4) if lps else None,
        "pass_rate_05": round(pass05 / max(1, len(lps)), 4) if lps else None,
        "pass_str_05": f"{pass05}/{len(lps)}" if lps else "-",
        "mean_mac_speedup": round(float(statistics.mean(macs)), 4) if macs else None,
        "mean_e2e_speedup": round(float(statistics.mean(e2es)), 4) if e2es else None,
        "fallback_pct": round(100.0 * fbs / len(sub), 1),
        "stale_ref_reads": stale,
    }


def _select_chained_sessions(cfg: dict[str, Any], val_cases: list[dict[str, Any]], *, mode: str) -> list[PublicMultiTurnCase]:
    sessions: list[PublicMultiTurnCase] = []
    max_per_ds = 1 if mode == "smoke" else 2
    mb_dir = find_magicbrush_dataset(cfg.get("magicbrush_dir"))
    if mb_dir is not None:
        mb_loaded = [s for s in load_magicbrush_sessions(mb_dir, max_sessions=6) if len(s.turns) >= 2]
        sessions.extend(mb_loaded[:max_per_ds])
    ie_dir = find_imgedit_dataset(cfg.get("imgedit_dir"))
    if ie_dir is not None:
        ie_loaded = [s for s in load_imgedit_sessions(ie_dir, max_sessions=6) if len(s.turns) >= 2]
        sessions.extend(ie_loaded[:max_per_ds])
    if mode == "smoke" and sessions:
        return sessions[:1]
    if sessions:
        return sessions
    # Graceful synthetic fallback when public datasets are not present locally (e.g. smoke tests)
    c0 = val_cases[0]
    im0 = c0["images"][0]["image"]
    return [
        PublicMultiTurnCase(
            dataset="SyntheticVal12Fallback",
            case_id=f"synth_chain_{c0['id']}",
            category="synthetic",
            session_type="synthetic_chained",
            source_image=im0,
            source_sha256=rgb_sha256(im0),
            turns=[
                {"turn_index": 0, "instruction": str(c0["p1_prompt"]), "target_image": None},
                {"turn_index": 1, "instruction": str(c0["s1_prompt"]), "target_image": None},
                {"turn_index": 2, "instruction": str(c0["s2_prompt"]), "target_image": None},
            ],
        )
    ]


def _compute_drift_decomposition(
    probe_r0: PreRopeOmniGen2KVBank | PreRopeQwenKVBank,
    probe_r1: PreRopeOmniGen2KVBank | PreRopeQwenKVBank,
    *,
    case_id: str,
    n_refs: int,
    probe_layers: tuple[int, ...],
    branches: int,
    within_anchor_step: int,
    std_start_step: int,
    adj_step: int,
    tracked_steps: list[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k in range(n_refs):
        for step_s in tracked_steps:
            c0 = step_s * branches
            dc_k_vals, dc_v_vals = [], []
            for li in probe_layers:
                e0 = probe_r0.entries.get((c0, li, k))
                e1 = probe_r1.entries.get((c0, li, k))
                if e0 is None or e1 is None:
                    continue
                k0, v0 = _entry_to_f32_kv(e0)
                k1, v1 = _entry_to_f32_kv(e1)
                dc_k_vals.append(_rel_l2(k1, k0))
                dc_v_vals.append(_rel_l2(v1, v0))
            if not dc_k_vals:
                continue
            dt_anc_k, dt_anc_v = [], []
            dt_adj_k, dt_adj_v = [], []
            for li in probe_layers:
                e_cur = probe_r1.entries.get((c0, li, k))
                e_anc = probe_r1.entries.get((within_anchor_step * branches, li, k))
                e_adj = probe_r1.entries.get((max(0, step_s - 1) * branches, li, k))
                if e_cur is not None and e_anc is not None and step_s != within_anchor_step:
                    kc, vc = _entry_to_f32_kv(e_cur)
                    ka, va = _entry_to_f32_kv(e_anc)
                    dt_anc_k.append(_rel_l2(kc, ka))
                    dt_anc_v.append(_rel_l2(vc, va))
                if e_cur is not None and e_adj is not None and step_s in (std_start_step, adj_step) and step_s > 0:
                    kc, vc = _entry_to_f32_kv(e_cur)
                    kp, vp = _entry_to_f32_kv(e_adj)
                    dt_adj_k.append(_rel_l2(kc, kp))
                    dt_adj_v.append(_rel_l2(vc, vp))
            dck = float(statistics.mean(dc_k_vals))
            dcv = float(statistics.mean(dc_v_vals))
            dtak = float(statistics.mean(dt_anc_k)) if dt_anc_k else None
            dtav = float(statistics.mean(dt_anc_v)) if dt_anc_v else None
            dt1k = float(statistics.mean(dt_adj_k)) if dt_adj_k else None
            dt1v = float(statistics.mean(dt_adj_v)) if dt_adj_v else None
            rows.append(
                {
                    "case_id": case_id,
                    "ref_k": k,
                    "step": step_s,
                    "delta_c_k": round(dck, 5),
                    "delta_c_v": round(dcv, 5),
                    "delta_c_kv": round(0.5 * (dck + dcv), 5),
                    "delta_t_anchor_k": None if dtak is None else round(dtak, 5),
                    "delta_t_anchor_v": None if dtav is None else round(dtav, 5),
                    "delta_t_adj1_k": None if dt1k is None else round(dt1k, 5),
                    "delta_t_adj1_v": None if dt1v is None else round(dt1v, 5),
                    "ratio_dc_over_dt_anchor": None if (dtak is None or dtak <= 1e-8) else round(dck / dtak, 4),
                    "ratio_dc_over_dt_adj1": None if (dt1k is None or dt1k <= 1e-8) else round(dck / dt1k, 4),
                }
            )
    return rows


def _compute_aging_crossover_curve(
    probe_r0: PreRopeOmniGen2KVBank | PreRopeQwenKVBank,
    probe_r1: PreRopeOmniGen2KVBank | PreRopeQwenKVBank,
    *,
    case_id: str,
    n_refs: int,
    probe_layers: tuple[int, ...],
    branches: int,
    within_anchor_step: int,
    std_start_step: int,
    n_steps: int,
    mid_refresh_step: int,
    eval_branches: tuple[int, ...] | None = None,
) -> tuple[list[dict[str, Any]], dict[int, int | None]]:
    """Compute per-step cache-aging curve dT(age) vs cross-round drift dC(step) and crossover age."""
    rows: list[dict[str, Any]] = []
    per_ref_crossover: dict[int, int | None] = {}
    branch_list = tuple(int(b) for b in eval_branches) if eval_branches else (0,)
    primary_b = branch_list[0]
    for k in range(n_refs):
        primary_ref_rows: list[dict[str, Any]] = []
        for b in branch_list:
            for s in range(std_start_step, n_steps):
                age = s - within_anchor_step
                c = s * branches + b
                c_anc = within_anchor_step * branches + b
                c_prev = max(0, s - 1) * branches + b
                c_mid = mid_refresh_step * branches + b

                dt_age_k_vals: list[float] = []
                dt_age_v_vals: list[float] = []
                dc_step_k_vals: list[float] = []
                dc_step_v_vals: list[float] = []
                dt_adj1_k_vals: list[float] = []
                dt_pr_k_vals: list[float] = []

                for li in probe_layers:
                    e1 = probe_r1.entries.get((c, li, k))
                    if e1 is None:
                        continue
                    k1, v1 = _entry_to_f32_kv(e1)
                    e_anc = probe_r1.entries.get((c_anc, li, k))
                    if e_anc is not None:
                        ka, va = _entry_to_f32_kv(e_anc)
                        dt_age_k_vals.append(_rel_l2(k1, ka))
                        dt_age_v_vals.append(_rel_l2(v1, va))
                    e0 = probe_r0.entries.get((c, li, k))
                    if e0 is not None:
                        k0, v0 = _entry_to_f32_kv(e0)
                        dc_step_k_vals.append(_rel_l2(k1, k0))
                        dc_step_v_vals.append(_rel_l2(v1, v0))
                    e_prev = probe_r1.entries.get((c_prev, li, k))
                    if e_prev is not None and s > 0:
                        kp, _ = _entry_to_f32_kv(e_prev)
                        dt_adj1_k_vals.append(_rel_l2(k1, kp))
                    if s > mid_refresh_step:
                        e_mid = probe_r1.entries.get((c_mid, li, k))
                        if e_mid is not None:
                            km, _ = _entry_to_f32_kv(e_mid)
                            dt_pr_k_vals.append(_rel_l2(k1, km))

                if not dt_age_k_vals or not dc_step_k_vals:
                    continue

                dtk = float(statistics.mean(dt_age_k_vals))
                dtv = float(statistics.mean(dt_age_v_vals))
                dck = float(statistics.mean(dc_step_k_vals))
                dcv = float(statistics.mean(dc_step_v_vals))
                dt1k = float(statistics.mean(dt_adj1_k_vals)) if dt_adj1_k_vals else None
                cross_beats_within_k = bool(dck < dtk)

                if s > mid_refresh_step and dt_pr_k_vals:
                    post_refresh_age: int | None = s - mid_refresh_step
                    dt_pr: float | None = float(statistics.mean(dt_pr_k_vals))
                    post_refresh_within_wins_k: bool | None = bool(dt_pr < dck)
                else:
                    post_refresh_age = None
                    dt_pr = None
                    post_refresh_within_wins_k = None

                row = {
                    "case_id": case_id,
                    "ref_k": k,
                    "branch": int(b),
                    "step": s,
                    "age": age,
                    "delta_t_age_k": round(dtk, 5),
                    "delta_t_age_v": round(dtv, 5),
                    "delta_c_step_k": round(dck, 5),
                    "delta_c_step_v": round(dcv, 5),
                    "delta_t_adj1_k": None if dt1k is None else round(dt1k, 5),
                    "cross_beats_within_k": cross_beats_within_k,
                    "post_refresh_age": post_refresh_age,
                    "delta_t_post_refresh_k": None if dt_pr is None else round(dt_pr, 5),
                    "post_refresh_within_wins_k": post_refresh_within_wins_k,
                }
                rows.append(row)
                if int(b) == primary_b:
                    primary_ref_rows.append(row)

        ordered = sorted(primary_ref_rows, key=lambda r: int(r["age"]))
        if not ordered:
            per_ref_crossover[k] = None
        elif float(ordered[0]["delta_c_step_k"]) < float(ordered[0]["delta_t_age_k"]):
            per_ref_crossover[k] = 0
        else:
            co_age: int | None = None
            for rr in ordered:
                if float(rr["delta_t_age_k"]) > float(rr["delta_c_step_k"]):
                    co_age = int(rr["age"])
                    break
            per_ref_crossover[k] = co_age
    return rows, per_ref_crossover


def _handoff_arm_sort_key(arm: str) -> tuple[int, int, str]:
    if arm.startswith("Handoff-h"):
        try:
            return (0, int(arm[len("Handoff-h"):]), arm)
        except ValueError:
            return (0, 10**6, arm)
    if arm == "Handoff-Cal12":
        return (1, 0, arm)
    if arm in ("Handoff-KVPred", "Handoff-KVPred-Oracle"):
        return (2, 0, arm)
    if arm == "Within-MidRefresh-MatchedMAC":
        return (3, 0, arm)
    if arm == "Within-MidRefresh":
        return (4, 0, arm)
    if arm == "Online-PerRef-h0":
        return (5, 0, arm)
    if arm == "Online-PerRef-Aging-Cal12":
        return (6, 0, arm)
    return (7, 0, arm)


def _summarize_aging_crossover(
    aging_rows: list[dict[str, Any]],
    handoff_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize cache-aging curves, post-refresh resets, crossover stats, and causal handoff arms."""
    primary_rows = [r for r in aging_rows if int(r.get("branch", 0)) == 0] or aging_rows
    by_age_map: dict[int, list[dict[str, Any]]] = {}
    post_refresh_map: dict[int, list[dict[str, Any]]] = {}
    ref_groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    branch_age_map: dict[int, dict[int, list[dict[str, Any]]]] = {}

    for r in aging_rows:
        br = int(r.get("branch", 0))
        branch_age_map.setdefault(br, {}).setdefault(int(r["age"]), []).append(r)

    for r in primary_rows:
        age = int(r["age"])
        by_age_map.setdefault(age, []).append(r)
        ref_groups.setdefault((str(r["case_id"]), int(r["ref_k"])), []).append(r)
        if r.get("post_refresh_age") is not None and r.get("delta_t_post_refresh_k") is not None:
            post_refresh_map.setdefault(int(r["post_refresh_age"]), []).append(r)

    by_age: list[dict[str, Any]] = []
    for age in sorted(by_age_map):
        grp = by_age_map[age]
        dts = [float(r["delta_t_age_k"]) for r in grp]
        dcs = [float(r["delta_c_step_k"]) for r in grp]
        ratios = [float(r["delta_t_age_k"]) / float(r["delta_c_step_k"]) for r in grp if float(r["delta_c_step_k"]) > 1e-8]
        cross_wins = sum(1 for r in grp if bool(r.get("cross_beats_within_k")))
        by_age.append(
            {
                "age": age,
                "n": len(grp),
                "mean_delta_t_k": round(float(statistics.mean(dts)), 5),
                "mean_delta_c_k": round(float(statistics.mean(dcs)), 5),
                "pct_cross_beats_within_k": round(100.0 * cross_wins / len(grp), 2),
                "mean_ratio_dt_over_dc": round(float(statistics.mean(ratios)), 4) if ratios else None,
            }
        )

    by_branch_age: dict[str, list[dict[str, Any]]] = {}
    for br in sorted(branch_age_map):
        br_list: list[dict[str, Any]] = []
        for age in sorted(branch_age_map[br]):
            grp = branch_age_map[br][age]
            dts = [float(r["delta_t_age_k"]) for r in grp]
            dcs = [float(r["delta_c_step_k"]) for r in grp]
            cross_wins = sum(1 for r in grp if bool(r.get("cross_beats_within_k")))
            br_list.append(
                {
                    "age": age,
                    "n": len(grp),
                    "mean_delta_t_k": round(float(statistics.mean(dts)), 5),
                    "mean_delta_c_k": round(float(statistics.mean(dcs)), 5),
                    "pct_cross_beats_within_k": round(100.0 * cross_wins / len(grp), 2),
                }
            )
        by_branch_age[f"b{br}"] = br_list

    post_refresh_by_age: list[dict[str, Any]] = []
    for pr_age in sorted(post_refresh_map):
        grp = post_refresh_map[pr_age]
        dt_prs = [float(r["delta_t_post_refresh_k"]) for r in grp]
        dcs = [float(r["delta_c_step_k"]) for r in grp]
        within_wins = sum(1 for r in grp if bool(r.get("post_refresh_within_wins_k")))
        post_refresh_by_age.append(
            {
                "post_refresh_age": pr_age,
                "n": len(grp),
                "mean_delta_t_post_refresh_k": round(float(statistics.mean(dt_prs)), 5),
                "mean_delta_c_k": round(float(statistics.mean(dcs)), 5),
                "pct_within_wins_after_refresh": round(100.0 * within_wins / len(grp), 2),
            }
        )

    co_list: list[int | None] = []
    age1_rows: list[dict[str, Any]] = []
    for ordered_src in ref_groups.values():
        ordered = sorted(ordered_src, key=lambda r: int(r["age"]))
        for rr in ordered:
            if int(rr["age"]) == 1:
                age1_rows.append(rr)
                break
        if float(ordered[0]["delta_c_step_k"]) < float(ordered[0]["delta_t_age_k"]):
            co_list.append(0)
        else:
            co_age: int | None = None
            for rr in ordered:
                if float(rr["delta_t_age_k"]) > float(rr["delta_c_step_k"]):
                    co_age = int(rr["age"])
                    break
            co_list.append(co_age)

    n_ref_cases = len(ref_groups)
    pos_cos = [co for co in co_list if co is not None and co > 0]
    all_valid_cos = [co for co in co_list if co is not None]
    crossover_stats = {
        "n_ref_cases": n_ref_cases,
        "pct_within_wins_at_age1": (
            round(100.0 * sum(1 for r in age1_rows if not bool(r.get("cross_beats_within_k"))) / len(age1_rows), 2)
            if age1_rows
            else None
        ),
        "pct_cross_already_wins_at_age1": (
            round(100.0 * sum(1 for co in co_list if co == 0) / n_ref_cases, 2) if n_ref_cases else None
        ),
        "pct_eventually_crosses_to_cross": (
            round(100.0 * len(all_valid_cos) / n_ref_cases, 2) if n_ref_cases else None
        ),
        "pct_never_crosses": (
            round(100.0 * sum(1 for co in co_list if co is None) / n_ref_cases, 2) if n_ref_cases else None
        ),
        "median_crossover_age": round(float(statistics.median(pos_cos)), 2) if pos_cos else None,
        "median_crossover_age_all_crossed": round(float(statistics.median(all_valid_cos)), 2) if all_valid_cos else None,
    }

    arms = sorted({str(r["arm"]) for r in handoff_rows if r.get("arm") is not None}, key=_handoff_arm_sort_key)
    handoff_by_arm: list[dict[str, Any]] = []
    for arm in arms:
        sub = [r for r in handoff_rows if str(r.get("arm")) == arm]
        lps = [float(r["lpips"]) for r in sub if r.get("lpips") is not None]
        macs = [float(r["mac_speedup"]) for r in sub if r.get("mac_speedup") is not None]
        e2es = [float(r["e2e_speedup"]) for r in sub if r.get("e2e_speedup") is not None]
        calls = [float(r["cross_calls_needed"]) for r in sub if r.get("cross_calls_needed") is not None]
        rams = [float(r["cross_ram_saving_pct"]) for r in sub if r.get("cross_ram_saving_pct") is not None]
        h2ds = [float(r["h2d_mib"]) for r in sub if r.get("h2d_mib") is not None]
        h2d_waits = [float(r["h2d_wait_ms"]) for r in sub if r.get("h2d_wait_ms") is not None]
        pass05 = sum(1 for v in lps if v <= 0.05)
        handoff_by_arm.append(
            {
                "arm": arm,
                "n": len(sub),
                "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
                "p90_lpips": round(float(percentile(lps, 0.90)), 4) if lps else None,
                "pass_str_05": f"{pass05}/{len(lps)}" if lps else "-",
                "mean_mac_speedup": round(float(statistics.mean(macs)), 4) if macs else None,
                "mean_e2e_speedup": round(float(statistics.mean(e2es)), 4) if e2es else None,
                "mean_cross_calls_needed": round(float(statistics.mean(calls)), 2) if calls else None,
                "mean_cross_ram_saving_pct": round(float(statistics.mean(rams)), 2) if rams else None,
                "mean_h2d_mib": round(float(statistics.mean(h2ds)), 2) if h2ds else None,
                "mean_h2d_wait_ms": round(float(statistics.mean(h2d_waits)), 2) if h2d_waits else None,
            }
        )

    return {
        "by_age": by_age,
        "by_branch_age": by_branch_age,
        "post_refresh_by_age": post_refresh_by_age,
        "crossover_stats": crossover_stats,
        "handoff_by_arm": handoff_by_arm,
    }


def _summarize_3way_oracle(oracle_rows: list[dict[str, Any]], *, budgets: tuple[float, ...] = (0.03, 0.04, 0.05)) -> dict[str, Any]:
    by_case: dict[str, list[dict[str, Any]]] = {}
    for r in oracle_rows:
        by_case.setdefault(str(r["case_id"]), []).append(r)

    def _pick_best(c_rows: list[dict[str, Any]], allowed_src: set[str], budget: float) -> dict[str, Any]:
        pool = [r for r in c_rows if set(r["ref_actions"]).issubset(allowed_src) and float(r["lpips"]) <= budget]
        if not pool:
            return {"lpips": 0.0, "mac_speedup": 1.0, "e2e_speedup": 1.0, "ref_actions": ["fresh"] * len(c_rows[0]["ref_actions"])}
        return max(pool, key=lambda r: (float(r["mac_speedup"]), -float(r["lpips"])))

    per_budget: dict[str, Any] = {}
    open_gate = False
    for b in budgets:
        cf_macs, wf_macs, tw_macs = [], [], []
        cf_lps, wf_lps, tw_lps = [], [], []
        sm_dlps: list[float] = []
        mixed_wins = 0
        for _, c_rows in sorted(by_case.items()):
            cf = _pick_best(c_rows, {"cross", "fresh"}, b)
            wf = _pick_best(c_rows, {"within", "fresh"}, b)
            tw = _pick_best(c_rows, {"cross", "within", "fresh"}, b)
            cf_macs.append(float(cf["mac_speedup"]))
            wf_macs.append(float(wf["mac_speedup"]))
            tw_macs.append(float(tw["mac_speedup"]))
            cf_lps.append(float(cf["lpips"]))
            wf_lps.append(float(wf["lpips"]))
            tw_lps.append(float(tw["lpips"]))
            cf_mac = float(cf["mac_speedup"])
            same_mac_pool = [r for r in c_rows if abs(float(r["mac_speedup"]) - cf_mac) <= 1e-3]
            best_3way_sm = min(same_mac_pool, key=lambda r: float(r["lpips"]), default=cf)
            sm_dlps.append(float(best_3way_sm["lpips"]) - float(cf["lpips"]))
            acts = set(tw["ref_actions"])
            if "cross" in acts and "within" in acts and (
                float(tw["mac_speedup"]) > float(cf["mac_speedup"]) + 1e-4 or float(tw["lpips"]) < float(cf["lpips"]) - 0.002
            ):
                mixed_wins += 1
        n_c = max(1, len(by_case))
        d_macs = [tw - cf for tw, cf in zip(tw_macs, cf_macs)]
        d_lps = [tw - cf for tw, cf in zip(tw_lps, cf_lps)]
        d_mac = float(statistics.mean(d_macs)) if d_macs else 0.0
        d_lp = float(statistics.mean(d_lps)) if d_lps else 0.0
        sm_dlp = float(statistics.mean(sm_dlps)) if sm_dlps else 0.0
        if b in (0.04, 0.05) and (
            (d_mac >= 0.04 and d_lp <= 0.005)
            or (d_lp <= -0.005 and d_mac >= -0.01)
            or sm_dlp <= -0.005
        ):
            open_gate = True
        per_budget[f"{b:.2f}"] = {
            "n_cases": len(by_case),
            "oracle_cross_fresh": {
                "mean_mac_speedup": round(float(statistics.mean(cf_macs)), 4) if cf_macs else 1.0,
                "mean_lpips": round(float(statistics.mean(cf_lps)), 4) if cf_lps else 0.0,
            },
            "oracle_within_fresh": {
                "mean_mac_speedup": round(float(statistics.mean(wf_macs)), 4) if wf_macs else 1.0,
                "mean_lpips": round(float(statistics.mean(wf_lps)), 4) if wf_lps else 0.0,
            },
            "oracle_3way": {
                "mean_mac_speedup": round(float(statistics.mean(tw_macs)), 4) if tw_macs else 1.0,
                "mean_lpips": round(float(statistics.mean(tw_lps)), 4) if tw_lps else 0.0,
            },
            "delta_mac_3way_vs_cf": round(d_mac, 4),
            "delta_mac_3way_vs_cf_ci": paired_bootstrap_ci(d_macs),
            "delta_lpips_3way_vs_cf": round(d_lp, 4),
            "delta_lpips_3way_vs_cf_ci": paired_bootstrap_ci(d_lps),
            "same_mac_delta_lpips_3way_vs_cf": round(float(statistics.mean(sm_dlps)), 4) if sm_dlps else 0.0,
            "same_mac_delta_lpips_3way_vs_cf_ci": paired_bootstrap_ci(sm_dlps),
            "mixed_cross_within_win_rate": round(mixed_wins / n_c, 4),
        }
    return {
        "by_budget": per_budget,
        "gate_verdict": "OPEN_3WAY_ROUTER" if open_gate else "STAY_2WAY_CROSS_FRESH",
    }


def _select_oracle_combos(
    k_refs: int,
    sensitivity_order: list[int],
) -> list[tuple[str, ...]]:
    """Exact 3^K enumeration for K<=3; for K>3 vary top-3 sensitive refs and keep remaining refs 'cross'."""
    if k_refs <= 3:
        return list(itertools.product(("cross", "within", "fresh"), repeat=k_refs))
    vary = set(sensitivity_order[:3])
    vary_sorted = sorted(vary)
    combos: list[tuple[str, ...]] = []
    for prod in itertools.product(("cross", "within", "fresh"), repeat=len(vary_sorted)):
        row = ["cross"] * k_refs
        for idx, act in zip(vary_sorted, prod):
            row[idx] = act
        combos.append(tuple(row))
    return combos


def _tail_swap_spec(sp: dict[str, Any]) -> tuple[int, str, str]:
    """Return ``(slot_idx, replacement_key, slot_label)`` for a waterfall swap pair."""
    k_refs = int(sp["k"])
    sw_idx = k_refs - 1
    sw_key = "C_prime" if k_refs == 3 else "B_prime"
    sw_slot_lbl = "C" if k_refs == 3 else "B"
    if sw_key not in sp:
        raise KeyError(f"swap_pair {sp.get('swap_id', sp.get('id', '?'))} (k={k_refs}) missing {sw_key!r}; keys={sorted(sp.keys())}")
    return sw_idx, sw_key, sw_slot_lbl


def _run_h8o_p0_val_guard(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H8O_p0_val_guard"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        omnigen2_override=cfg.get("omnigen2_model"),
        clip_override=cfg.get("clip_model"),
        magicbrush_override=cfg.get("magicbrush_dir"),
        imgedit_override=cfg.get("imgedit_dir"),
        out_override=cfg.get("results_root"),
    )
    if bool(cfg.get("skip_omnigen2", False)):
        return skipped_by_flag_result(shard_id, "omnigen2 skipped by flag", out_dir, env_info)
    model_path = find_omnigen2_model(cfg.get("omnigen2_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "OmniGen2 model not found", out_dir, env_info)

    cal_all = load_multiref_bundle("multiref_cal12")["cases"]
    val_all = load_multiref_bundle("multiref_holdout12")["cases"]
    cal_cases = cal_all[:2] if mode == "smoke" else cal_all
    val_cases = val_all[:2] if mode == "smoke" else val_all
    wf = load_waterfall_bundle()
    n_steps = 10 if mode == "smoke" else OMNIGEN2_NUM_STEPS

    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        bundle, load_info = load_omnigen2_pipeline(str(model_path), device=lease.torch_device)
        rt = PerRefOmniGen2SCARuntime(bundle, height=512, width=512)
        lay = _step_layout(n_steps, rt.n_layers)

        # Part A: Tail-safe Cal12 recalibration -> Val12 comparison
        cal_obj = _calibrate_omnigen2(rt, cal_cases, mode=mode, lpips_m=lpips_m, dev=dev)
        tailsafe_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
        legacy_cfg = OnlineSelectorConfig(
            model="omnigen2",
            mode="cross",
            probe_step=lay["probe_step"],
            probe_layers=lay["probe_layers"],
            pool_stride=4,
            tau_reuse=0.680,
            tau_fallback=1.20,
            min_reuse_count=1,
            always_keep_top1_fresh_if_hetero=None,
            qwen_fallback_mode="late25",
            reuse_start_cross=lay["reuse_start_cross"],
            within_anchor_step=lay["within_anchor_step"],
            structural_guard_policy="off",
        )

        val_rows: list[dict[str, Any]] = []
        prompt_keys = ("s1_prompt",) if mode == "smoke" else ("s1_prompt", "s2_prompt")
        for c in val_cases:
            imgs, hashes, _, _ = resize_case_images(c, resolution=512)
            k_refs = len(imgs)
            nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)
            wb_sched = build_omnigen2_schedule("Cross-SameStep-Late50", k_refs, steps=n_steps)

            _, bank_bf, st_bf = rt.generate(
                imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                capture_cross_calls=lay["late50_calls"], capture_dtype="bf16", packed_int8=False,
                use_c1_cache=False, use_c2_vit_cache=False, seed=0,
                capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
            )
            sk_bf = st_bf["sketch_bank"]
            fe = OmniGen2ZeroDriftFrontendCache()
            _, bank_i8, st_i8 = rt.generate(
                imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
                seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
            )
            sk_i8 = st_i8["sketch_bank"]
            assert bank_bf is not None and sk_bf is not None and bank_i8 is not None and sk_i8 is not None

            for pk in prompt_keys:
                pr = str(c[pk])
                nat_im, _, nat_st = rt.generate(imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps, seed=1, uninstrumented=True)
                assert nat_im is not None
                nat_tot = float(nat_st["timings"]["total_request_s"])
                nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
                nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

                arm_runs = [
                    ("Native", nat_im, nat_st),
                    ("Cross-WholeBundle", *rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=wb_sched, num_inference_steps=n_steps,
                        supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
                    )[::2]),
                    ("Online-PerRef-LegacyDegenerate", *rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                        supply_mode="resident", cross_bank=bank_bf, packed_int8=False,
                        use_c1_cache=False, use_c2_vit_cache=False,
                        online_observer=make_gpu_observer(legacy_cfg, [sk_bf], k_refs, dev), seed=1,
                    )[::2]),
                    ("Online-PerRef-TailSafe-AlgoOnly", *rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                        supply_mode="resident", cross_bank=bank_bf, packed_int8=False,
                        use_c1_cache=False, use_c2_vit_cache=False,
                        online_observer=make_gpu_observer(tailsafe_cfg, [sk_bf], k_refs, dev), seed=1,
                    )[::2]),
                    ("Online-PerRef-TailSafe-FullSystem", *rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                        supply_mode="async_h2d_int8", cross_bank=bank_i8, packed_int8=True,
                        frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                        online_observer=make_gpu_observer(tailsafe_cfg, [sk_i8], k_refs, dev), seed=1,
                    )[::2]),
                ]
                for arm_lbl, im_r, st_r in arm_runs:
                    assert im_r is not None
                    qm = compute_full_quality_metrics(
                        nat_im, im_r, prompt=pr, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m,
                        cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci,
                    )
                    dec = st_r.get("online_decision") or {}
                    sg = st_r.get("structural_guard") or {}
                    tot_s = float(st_r["timings"]["total_request_s"])
                    val_rows.append(
                        {
                            "case_id": c["id"],
                            "prompt_key": pk,
                            "k_refs": k_refs,
                            "arm": arm_lbl,
                            "reuse_refs": list(dec.get("reuse_refs", [])) if dec else [],
                            "fallback_mode": dec.get("fallback_mode", "full_fresh" if arm_lbl == "Native" else "none"),
                            "stale_ref_reads": int(sg.get("stale_ref_reads", 0)),
                            "psnr": round(float(qm["psnr"]), 3),
                            "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
                            "delta_clip_t": qm["delta_clip_t"],
                            "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                            "mac_speedup": round(float(st_r.get("theoretical_macs_speedup", 1.0)), 4),
                            "e2e_speedup": round(nat_tot / max(1e-6, tot_s), 4),
                        }
                    )
                clean_cuda(dev)
            bank_bf.clear()
            sk_bf.clear()
            bank_i8.clear()
            sk_i8.clear()
            clean_cuda(dev)

        val_arms = (
            "Native",
            "Cross-WholeBundle",
            "Online-PerRef-LegacyDegenerate",
            "Online-PerRef-TailSafe-AlgoOnly",
            "Online-PerRef-TailSafe-FullSystem",
        )
        val_summary = [_agg_eval_arm(val_rows, a) for a in val_arms]
        wb_rows = [r for r in val_rows if r["arm"] == "Cross-WholeBundle"]
        wlt_algo = _pair_win_loss_tie([r for r in val_rows if r["arm"] == "Online-PerRef-TailSafe-AlgoOnly"], wb_rows)
        wlt_full = _pair_win_loss_tie([r for r in val_rows if r["arm"] == "Online-PerRef-TailSafe-FullSystem"], wb_rows)

        # Part B: Deterministic S3/S4 Structural Identity Guard Verification
        guard_rows: list[dict[str, Any]] = []
        guard_cfgs = [
            ("slot_and_drop", OnlineSelectorConfig.from_dict({**tailsafe_cfg.to_dict(), "structural_guard_policy": "slot_and_drop"})),
            ("strict_set", OnlineSelectorConfig.from_dict({**tailsafe_cfg.to_dict(), "structural_guard_policy": "strict_set"})),
        ]
        swap_targets = wf["swap_pairs"][:1] if mode == "smoke" else wf["swap_pairs"][:2]
        for sp in swap_targets:
            k_refs = int(sp["k"])
            keys_base = ("A", "B") if k_refs == 2 else ("A", "B", "C")
            base_nodes = [sp[k] for k in keys_base]
            base_imgs = [n["variants"]["512"]["image"] for n in base_nodes]
            base_hashes = [n["variants"]["512"]["rgb_sha"] for n in base_nodes]
            fe_s = OmniGen2ZeroDriftFrontendCache()
            _, bank0, st0 = rt.generate(
                base_imgs, str(sp["prompt_round1"]), image_hashes=base_hashes,
                schedule=build_omnigen2_schedule("Native", k_refs, steps=n_steps), num_inference_steps=n_steps,
                capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
                frontend_cache=fe_s, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
                seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
            )
            sk0 = st0["sketch_bank"]
            assert bank0 is not None and sk0 is not None

            sw_idx, sw_key, sw_slot_lbl = _tail_swap_spec(sp)
            sw_nodes = list(base_nodes)
            sw_nodes[sw_idx] = sp[sw_key]
            sw_imgs = [n["variants"]["512"]["image"] for n in sw_nodes]
            sw_hashes = [n["variants"]["512"]["rgb_sha"] for n in sw_nodes]
            pr_sw = str(sp["prompt_round2"])
            nat_im, _, nat_st = rt.generate(sw_imgs, pr_sw, image_hashes=sw_hashes, schedule=build_omnigen2_schedule("Native", k_refs, steps=n_steps), num_inference_steps=n_steps, seed=1, uninstrumented=True)
            assert nat_im is not None
            nat_tot = float(nat_st["timings"]["total_request_s"])
            # Unprotected WholeBundle baseline uses remapped bank; guarded arms receive FULL original bank0 to verify SHA blocking!
            unchanged = [k for k in range(k_refs) if k != sw_idx]
            bank_remap = remap_kv_bank_refs(bank0, {k: k for k in unchanged})
            wb_im, _, wb_st = rt.generate(
                sw_imgs, pr_sw, image_hashes=sw_hashes,
                schedule=_build_selective_omnigen2_schedule("Swap-WB", k_refs, unchanged, steps=n_steps, start_step=lay["reuse_start_cross"], mode="cross"),
                num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=bank_remap, packed_int8=True,
                frontend_cache=fe_s, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
            )
            bank_remap.clear()
            qm_wb = compute_image_metrics(nat_im, wb_im, lpips_metric=lpips_m)
            guard_rows.append(
                {
                    "op": f"S3_swap_{sp['swap_id']}_{sw_slot_lbl}", "arm": "Cross-WholeBundle-Unprotected", "policy": "off",
                    "lifecycle_event": "swap_ref", "blocked_slots": [], "reuse_refs": unchanged, "fallback_mode": "none",
                    "force_full_fresh": False, "stale_ref_reads": 0,
                    "psnr": round(float(qm_wb["psnr"]), 3), "lpips": None if qm_wb["lpips"] is None else round(float(qm_wb["lpips"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, float(wb_st["timings"]["total_request_s"])), 3),
                }
            )
            for pol_name, gcfg in guard_cfgs:
                g_im, _, g_st = rt.generate(
                    sw_imgs, pr_sw, image_hashes=sw_hashes,
                    schedule=build_omnigen2_schedule("Native", k_refs, steps=n_steps), num_inference_steps=n_steps,
                    supply_mode="async_h2d_int8", cross_bank=bank0, packed_int8=True,
                    frontend_cache=fe_s, use_c1_cache=True, use_c2_vit_cache=True,
                    online_observer=make_gpu_observer(gcfg, [sk0], k_refs, dev), seed=1,
                )
                assert g_im is not None
                qm_g = compute_image_metrics(nat_im, g_im, lpips_metric=lpips_m)
                dec_g = g_st.get("online_decision") or {}
                sg_g = g_st.get("structural_guard") or {}
                assert int(sg_g.get("stale_ref_reads", 0)) == 0
                guard_rows.append(
                    {
                        "op": f"S3_swap_{sp['swap_id']}_{sw_slot_lbl}", "arm": f"Online-PerRef-Guard-{pol_name}", "policy": pol_name,
                        "lifecycle_event": sg_g.get("lifecycle_event", "unknown"),
                        "blocked_slots": sg_g.get("blocked_slots", []),
                        "reuse_refs": list(dec_g.get("reuse_refs", [])),
                        "fallback_mode": dec_g.get("fallback_mode", "full_fresh"),
                        "force_full_fresh": bool(sg_g.get("force_full_fresh", False)),
                        "stale_ref_reads": int(sg_g.get("stale_ref_reads", 0)),
                        "psnr": round(float(qm_g["psnr"]), 3), "lpips": None if qm_g["lpips"] is None else round(float(qm_g["lpips"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(g_st["timings"]["total_request_s"])), 3),
                    }
                )
            bank0.clear()
            sk0.clear()
            clean_cuda(dev)

        # S4 Add & Drop
        swap3 = next(sp for sp in wf["swap_pairs"] if int(sp["k"]) == 3)
        imgs_abc = [swap3[k]["variants"]["512"]["image"] for k in ("A", "B", "C")]
        shas_abc = [swap3[k]["variants"]["512"]["rgb_sha"] for k in ("A", "B", "C")]
        imgs_ab, shas_ab = imgs_abc[:2], shas_abc[:2]
        imgs_ac, shas_ac = [imgs_abc[0], imgs_abc[2]], [shas_abc[0], shas_abc[2]]

        fe_d = OmniGen2ZeroDriftFrontendCache()
        _, bank_ab, st_ab = rt.generate(
            imgs_ab, str(swap3["prompt_round1"]), image_hashes=shas_ab,
            schedule=build_omnigen2_schedule("Native", 2, steps=n_steps), num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
            frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
        )
        sk_ab = st_ab["sketch_bank"]
        assert bank_ab is not None and sk_ab is not None
        nat_abc, _, nat_abc_st = rt.generate(imgs_abc, str(swap3["prompt_round2"]), image_hashes=shas_abc, schedule=build_omnigen2_schedule("Native", 3, steps=n_steps), num_inference_steps=n_steps, seed=1, uninstrumented=True)
        wb_add, _, wb_add_st = rt.generate(
            imgs_abc, str(swap3["prompt_round2"]), image_hashes=shas_abc,
            schedule=_build_selective_omnigen2_schedule("S4-Add", 3, (0, 1), steps=n_steps, start_step=lay["reuse_start_cross"], mode="cross"),
            num_inference_steps=n_steps, supply_mode="async_h2d_int8", cross_bank=bank_ab, packed_int8=True,
            frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
        )
        nat_abc_t = float(nat_abc_st["timings"]["total_request_s"])
        qm_wa = compute_image_metrics(nat_abc, wb_add, lpips_metric=lpips_m)
        guard_rows.append(
            {
                "op": "S4_add_ref_AB_to_ABC", "arm": "Cross-WholeBundle-Unprotected", "policy": "off",
                "lifecycle_event": "add_ref", "blocked_slots": [], "reuse_refs": [0, 1], "fallback_mode": "none",
                "force_full_fresh": False, "stale_ref_reads": 0,
                "psnr": round(float(qm_wa["psnr"]), 3), "lpips": None if qm_wa["lpips"] is None else round(float(qm_wa["lpips"]), 4),
                "e2e_speedup": round(nat_abc_t / max(1e-6, float(wb_add_st["timings"]["total_request_s"])), 3),
            }
        )
        for pol_name, gcfg in guard_cfgs:
            g_im, _, g_st = rt.generate(
                imgs_abc, str(swap3["prompt_round2"]), image_hashes=shas_abc,
                schedule=build_omnigen2_schedule("Native", 3, steps=n_steps), num_inference_steps=n_steps,
                supply_mode="async_h2d_int8", cross_bank=bank_ab, packed_int8=True,
                frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True,
                online_observer=make_gpu_observer(gcfg, [sk_ab], 3, dev), seed=1,
            )
            qm_g = compute_image_metrics(nat_abc, g_im, lpips_metric=lpips_m)
            dec_g = g_st.get("online_decision") or {}
            sg_g = g_st.get("structural_guard") or {}
            assert int(sg_g.get("stale_ref_reads", 0)) == 0
            guard_rows.append(
                {
                    "op": "S4_add_ref_AB_to_ABC", "arm": f"Online-PerRef-Guard-{pol_name}", "policy": pol_name,
                    "lifecycle_event": sg_g.get("lifecycle_event", "unknown"),
                    "blocked_slots": sg_g.get("blocked_slots", []),
                    "reuse_refs": list(dec_g.get("reuse_refs", [])),
                    "fallback_mode": dec_g.get("fallback_mode", "full_fresh"),
                    "force_full_fresh": bool(sg_g.get("force_full_fresh", False)),
                    "stale_ref_reads": int(sg_g.get("stale_ref_reads", 0)),
                    "psnr": round(float(qm_g["psnr"]), 3), "lpips": None if qm_g["lpips"] is None else round(float(qm_g["lpips"]), 4),
                    "e2e_speedup": round(nat_abc_t / max(1e-6, float(g_st["timings"]["total_request_s"])), 3),
                }
            )
        bank_ab.clear()
        sk_ab.clear()
        clean_cuda(dev)

        _, bank_abc, st_abc = rt.generate(
            imgs_abc, str(swap3["prompt_round1"]), image_hashes=shas_abc,
            schedule=build_omnigen2_schedule("Native", 3, steps=n_steps), num_inference_steps=n_steps,
            capture_cross_calls=lay["late50_calls"], capture_dtype="int8", packed_int8=True,
            frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
            seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
        )
        sk_abc = st_abc["sketch_bank"]
        assert bank_abc is not None and sk_abc is not None
        remap_ac = remap_kv_bank_refs(bank_abc, {0: 0, 2: 1})
        remap_sk = remap_sketch_bank_refs(sk_abc, {0: 0, 2: 1})
        nat_ac, _, nat_ac_st = rt.generate(imgs_ac, str(swap3["prompt_round2"]), image_hashes=shas_ac, schedule=build_omnigen2_schedule("Native", 2, steps=n_steps), num_inference_steps=n_steps, seed=1, uninstrumented=True)
        wb_dr, _, wb_dr_st = rt.generate(
            imgs_ac, str(swap3["prompt_round2"]), image_hashes=shas_ac,
            schedule=build_omnigen2_schedule("Cross-SameStep-Late50", 2, steps=n_steps), num_inference_steps=n_steps,
            supply_mode="async_h2d_int8", cross_bank=remap_ac, packed_int8=True,
            frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True, seed=1,
        )
        nat_ac_t = float(nat_ac_st["timings"]["total_request_s"])
        qm_wd = compute_image_metrics(nat_ac, wb_dr, lpips_metric=lpips_m)
        guard_rows.append(
            {
                "op": "S4_drop_ref_ABC_to_AC_remapped", "arm": "Cross-WholeBundle-Unprotected", "policy": "off",
                "lifecycle_event": "drop_ref", "blocked_slots": [], "reuse_refs": [0, 1], "fallback_mode": "none",
                "force_full_fresh": False, "stale_ref_reads": 0,
                "psnr": round(float(qm_wd["psnr"]), 3), "lpips": None if qm_wd["lpips"] is None else round(float(qm_wd["lpips"]), 4),
                "e2e_speedup": round(nat_ac_t / max(1e-6, float(wb_dr_st["timings"]["total_request_s"])), 3),
            }
        )
        for pol_name, gcfg in guard_cfgs:
            g_im, _, g_st = rt.generate(
                imgs_ac, str(swap3["prompt_round2"]), image_hashes=shas_ac,
                schedule=build_omnigen2_schedule("Native", 2, steps=n_steps), num_inference_steps=n_steps,
                supply_mode="async_h2d_int8", cross_bank=remap_ac, packed_int8=True,
                frontend_cache=fe_d, use_c1_cache=True, use_c2_vit_cache=True,
                online_observer=make_gpu_observer(gcfg, [remap_sk], 2, dev), seed=1,
            )
            qm_g = compute_image_metrics(nat_ac, g_im, lpips_metric=lpips_m)
            dec_g = g_st.get("online_decision") or {}
            sg_g = g_st.get("structural_guard") or {}
            assert int(sg_g.get("stale_ref_reads", 0)) == 0
            guard_rows.append(
                {
                    "op": "S4_drop_ref_ABC_to_AC_remapped", "arm": f"Online-PerRef-Guard-{pol_name}", "policy": pol_name,
                    "lifecycle_event": sg_g.get("lifecycle_event", "unknown"),
                    "blocked_slots": sg_g.get("blocked_slots", []),
                    "reuse_refs": list(dec_g.get("reuse_refs", [])),
                    "fallback_mode": dec_g.get("fallback_mode", "full_fresh"),
                    "force_full_fresh": bool(sg_g.get("force_full_fresh", False)),
                    "stale_ref_reads": int(sg_g.get("stale_ref_reads", 0)),
                    "psnr": round(float(qm_g["psnr"]), 3), "lpips": None if qm_g["lpips"] is None else round(float(qm_g["lpips"]), 4),
                    "e2e_speedup": round(nat_ac_t / max(1e-6, float(g_st["timings"]["total_request_s"])), 3),
                }
            )
        bank_abc.clear()
        sk_abc.clear()
        remap_ac.clear()
        remap_sk.clear()
        clean_cuda(dev)

        # Part C: Chained-Anchored-MultiTurn 4-Way Isolation + Direct Partial-Hit MLLM Parity Probe
        chained_sessions = _select_chained_sessions(cfg, val_cases, mode=mode)
        parity_probe_rows: list[dict[str, Any]] = []
        chained_rows: list[dict[str, Any]] = []
        iso_arms = (
            ("BF16-NoFE", "bf16", "resident", False, False, False),
            ("INT8-NoFE", "int8", "async_h2d_int8", True, False, False),
            ("BF16+C1C2", "bf16", "resident", False, True, True),
            ("INT8+C1C2", "int8", "async_h2d_int8", True, True, True),
        )
        for sess in chained_sessions:
            turns = sess.turns[: (2 if mode == "smoke" else 4)]
            src_img = sess.source_image.resize((512, 512))
            src_hash = rgb_sha256(src_img)
            nat_outs: list[Any] = []
            prev_nat = src_img
            for t_i, t_rec in enumerate(turns):
                cur_imgs = [src_img] if t_i == 0 else [src_img, prev_nat]
                cur_hashes = [src_hash] if t_i == 0 else [src_hash, rgb_sha256(prev_nat)]
                im_n, _, _ = rt.generate(
                    cur_imgs, str(t_rec["instruction"]), image_hashes=cur_hashes,
                    schedule=build_omnigen2_schedule("Native", len(cur_imgs), steps=n_steps),
                    num_inference_steps=n_steps, seed=t_i, uninstrumented=True,
                )
                assert im_n is not None
                nat_outs.append(im_n)
                prev_nat = im_n
                clean_cuda(dev)

            # Direct partial-hit C1+C2 parity probe on t_i=0 ([src]) -> t_i=1 ([src, prev_nat])
            fe_p = OmniGen2ZeroDriftFrontendCache()
            rt._encode_ref_latents([src_img], [src_hash], frontend_cache=fe_p, use_c1_cache=True, populate_frontend_cache=True)
            rt._encode_mllm_conditioning(str(turns[0]["instruction"]), [src_img], [src_hash], frontend_cache=fe_p, use_c2_vit_cache=True, populate_frontend_cache=True)
            p_imgs = [src_img, nat_outs[0]]
            p_hashes = [src_hash, rgb_sha256(nat_outs[0])]
            pr1 = str(turns[1]["instruction"])
            lat_ref, _ = rt._encode_ref_latents(p_imgs, p_hashes, frontend_cache=None, use_c1_cache=False, populate_frontend_cache=False)
            lat_cac, _ = rt._encode_ref_latents(p_imgs, p_hashes, frontend_cache=fe_p, use_c1_cache=True, populate_frontend_cache=False)
            pos_ref, _, _ = rt._encode_mllm_conditioning(pr1, p_imgs, p_hashes, frontend_cache=None, use_c2_vit_cache=False, populate_frontend_cache=False)
            pos_cac, _, _ = rt._encode_mllm_conditioning(pr1, p_imgs, p_hashes, frontend_cache=fe_p, use_c2_vit_cache=True, populate_frontend_cache=False)
            lat_max = max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(lat_ref, lat_cac))
            pos_diff = (pos_ref.float() - pos_cac.float()).abs()
            parity_probe_rows.append(
                {
                    "dataset": sess.dataset,
                    "case_id": sess.case_id,
                    "ref_latent_max_abs_diff": round(lat_max, 8),
                    "pos_embeds_max_abs_diff": round(float(pos_diff.max().item()), 8),
                    "pos_embeds_mean_abs_diff": round(float(pos_diff.mean().item()), 8),
                    "c1_hits": fe_p.c1_hits,
                    "c2_hits": fe_p.c2_hits,
                    "c2_misses": fe_p.c2_misses,
                }
            )
            clean_cuda(dev)

            for arm_lbl, cap_dt, sup_mode, pk_i8, u_c1, u_c2 in iso_arms:
                fe_a = OmniGen2ZeroDriftFrontendCache()
                bank_a = None
                sk_a = None
                prev_arm = src_img
                for t_i, t_rec in enumerate(turns):
                    cur_imgs = [src_img] if t_i == 0 else [src_img, prev_arm]
                    cur_hashes = [src_hash] if t_i == 0 else [src_hash, rgb_sha256(prev_arm)]
                    prev_in_lp = 0.0 if t_i == 0 else float(compute_image_metrics(nat_outs[t_i - 1], prev_arm, lpips_metric=lpips_m)["lpips"] or 0.0)
                    sched_a = build_omnigen2_schedule("Native", len(cur_imgs), steps=n_steps)
                    if t_i == 0:
                        im_r, bank_a, st_r = rt.generate(
                            cur_imgs, str(t_rec["instruction"]), image_hashes=cur_hashes, schedule=sched_a,
                            num_inference_steps=n_steps, capture_cross_calls=lay["late50_calls"], capture_dtype=cap_dt,
                            packed_int8=pk_i8, frontend_cache=(fe_a if (u_c1 or u_c2) else None),
                            use_c1_cache=u_c1, use_c2_vit_cache=u_c2, populate_frontend_cache=(u_c1 or u_c2),
                            seed=0, capture_sketch_step=lay["probe_step"], capture_sketch_layers=lay["probe_layers"],
                        )
                        sk_a = st_r["sketch_bank"]
                    else:
                        assert bank_a is not None and sk_a is not None
                        im_r, _, st_r = rt.generate(
                            cur_imgs, str(t_rec["instruction"]), image_hashes=cur_hashes, schedule=sched_a,
                            num_inference_steps=n_steps, supply_mode=sup_mode, cross_bank=bank_a, packed_int8=pk_i8,
                            frontend_cache=(fe_a if (u_c1 or u_c2) else None),
                            use_c1_cache=u_c1, use_c2_vit_cache=u_c2,
                            online_observer=make_gpu_observer(tailsafe_cfg, [sk_a], len(cur_imgs), dev), seed=t_i,
                        )
                    assert im_r is not None
                    qm = compute_image_metrics(nat_outs[t_i], im_r, lpips_metric=lpips_m)
                    dec = st_r.get("online_decision") or {}
                    chained_rows.append(
                        {
                            "dataset": sess.dataset,
                            "case_id": sess.case_id,
                            "turn_idx": t_i,
                            "arm": arm_lbl,
                            "prev_input_lpips_vs_nat": round(prev_in_lp, 5),
                            "lpips_vs_native": None if qm["lpips"] is None else round(float(qm["lpips"]), 5),
                            "psnr": round(float(qm["psnr"]), 3),
                            "reuse_refs": list(dec.get("reuse_refs", [])) if dec else [],
                            "fallback_mode": dec.get("fallback_mode", "capture" if t_i == 0 else "none"),
                        }
                    )
                    prev_arm = im_r
                    clean_cuda(dev)
                if bank_a is not None:
                    bank_a.clear()
                if sk_a is not None:
                    sk_a.clear()

        def _arm_turn_mean(lbl: str) -> float:
            vals = [float(r["lpips_vs_native"]) for r in chained_rows if r["arm"] == lbl and r["turn_idx"] >= 1 and r["lpips_vs_native"] is not None]
            return float(statistics.mean(vals)) if vals else 0.0

        m_b0 = _arm_turn_mean("BF16-NoFE")
        m_i0 = _arm_turn_mean("INT8-NoFE")
        m_b1 = _arm_turn_mean("BF16+C1C2")
        m_i1 = _arm_turn_mean("INT8+C1C2")
        c1c2_eff = max(m_b1 - m_b0, m_i1 - m_i0)
        int8_eff = max(m_i0 - m_b0, m_i1 - m_b1)
        max_pos_diff = max((float(r["pos_embeds_max_abs_diff"]) for r in parity_probe_rows), default=0.0)
        if c1c2_eff > 0.004 or max_pos_diff > 1e-2:
            chained_verdict = "c1c2_partial_hit_bug"
        elif int8_eff > 0.004:
            chained_verdict = "int8_recursive_compounding"
        else:
            chained_verdict = "parity_clean"

    wall_s = time.perf_counter() - t0
    guard_total_stale = sum(int(r.get("stale_ref_reads", 0)) for r in guard_rows if r["policy"] != "off")
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": "omnigen2",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "calibration": cal_obj,
        "val12_summary": val_summary,
        "val12_win_loss_tie_vs_wb": {"algo_only": wlt_algo, "full_system": wlt_full},
        "val12_rows": val_rows,
        "lifecycle_guard": {"rows": guard_rows, "guarded_stale_ref_reads": guard_total_stale},
        "chained_isolation": {
            "arm_mean_lpips_t1plus": {
                "BF16-NoFE": round(m_b0, 5),
                "INT8-NoFE": round(m_i0, 5),
                "BF16+C1C2": round(m_b1, 5),
                "INT8+C1C2": round(m_i1, 5),
            },
            "c1c2_effect_lpips": round(c1c2_eff, 5),
            "int8_effect_lpips": round(int8_eff, 5),
            "max_pos_embeds_abs_diff": round(max_pos_diff, 8),
            "verdict": chained_verdict,
            "partial_hit_parity_probe": parity_probe_rows,
            "rows": chained_rows,
        },
        "load_info": load_info,
        "env": env_info,
    }
    md = [
        f"# {shard_id}: OmniGen2 P0 Calibration, Guard & Chained Isolation",
        "",
        f"- **Cal tau_reuse / tau_fallback / hetero**: `{tailsafe_cfg.tau_reuse}` / `{tailsafe_cfg.tau_fallback}` / `{tailsafe_cfg.always_keep_top1_fresh_if_hetero}`",
        f"- **Val12 AlgoOnly W/L/T vs Cross-WB**: `{wlt_algo}` | **FullSystem W/L/T**: `{wlt_full}`",
        f"- **Guarded stale_ref_reads**: `{guard_total_stale}` | **Chained verdict**: `{chained_verdict}`",
        f"- **Wall(s)**: `{wall_s:.2f}`",
        "",
    ]
    write_shard_outputs(out_dir, payload, "\n".join(md))
    return payload


def _run_h8o_p0_mech_oracle(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H8O_p0_mech_oracle"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        omnigen2_override=cfg.get("omnigen2_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    if bool(cfg.get("skip_omnigen2", False)):
        return skipped_by_flag_result(shard_id, "omnigen2 skipped by flag", out_dir, env_info)
    model_path = find_omnigen2_model(cfg.get("omnigen2_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "OmniGen2 model not found", out_dir, env_info)

    val_all = load_multiref_bundle("multiref_holdout12")["cases"]
    val_cases = val_all[:2] if mode == "smoke" else val_all
    cal_all = load_multiref_bundle("multiref_cal12")["cases"]
    cal_cases = _select_stratified_cal_cases(cal_all, mode=mode, n_formal=4)
    n_steps = 10 if mode == "smoke" else OMNIGEN2_NUM_STEPS
    matched_starts = (5, 4, 2) if mode == "smoke" else (14, 10, 6)
    std_start = matched_starts[0]
    within_anc = std_start - 1
    probe_step = 2 if mode == "smoke" else 7
    late25_s = 7 if mode == "smoke" else 21
    min_start = min(matched_starts)
    try:
        cal_obj, online_cal_src = _load_frozen_cal("omnigen2", cfg, out_dir)
        if (cal_obj.get("online_cross") or {}).get("model") != "omnigen2":
            raise ValueError("Frozen cal is not for omnigen2")
        base_online_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
        if mode == "formal" and (
            base_online_cfg.mode != "cross"
            or int(base_online_cfg.reuse_start_cross) != std_start
            or not (int(base_online_cfg.probe_step) + 1 < int(base_online_cfg.reuse_start_cross) < n_steps)
        ):
            raise ValueError("Frozen omnigen2 cal layout incompatible with mech oracle")
    except Exception:
        online_cal_src = "default_omnigen2_selector"
        base_online_cfg = default_selector_config("omnigen2", mode="cross")
    if mode == "smoke":
        base_online_cfg = OnlineSelectorConfig.from_dict(
            {
                **base_online_cfg.to_dict(),
                "probe_step": probe_step,
                "reuse_start_cross": std_start,
                "within_anchor_step": within_anc,
            }
        )

    cap_start = min(min_start, int(base_online_cfg.reuse_start_cross))
    cap_calls = tuple(s * 2 + b for s in range(cap_start, n_steps) for b in (0, 1))
    probe_steps_set = sorted({probe_step, *range(within_anc, n_steps)})
    probe_calls = tuple(s * 2 + b for s in probe_steps_set for b in (0, 1))
    mid_refresh_step = std_start + (n_steps - std_start) // 2

    lpips_m = OfflineLpipsMetric(enabled=True)
    drift_rows: list[dict[str, Any]] = []
    matched_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    aging_curve_rows: list[dict[str, Any]] = []
    aging_handoff_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        bundle, load_info = load_omnigen2_pipeline(str(model_path), device=lease.torch_device)
        rt = PerRefOmniGen2SCARuntime(bundle, height=512, width=512)
        warmup_omnigen2_runtime(rt, val_cases[0], num_inference_steps=n_steps)

        # Zero-leakage Cal12 Handoff Calibration BEFORE Val12 loop
        max_h = n_steps - std_start
        cal_h_grid = sorted({h for h in ((0, 2, max_h) if mode == "smoke" else (0, 2, 4, 6, 8, max_h)) if 0 <= h <= max_h})
        cal_cap_calls = tuple(s * 2 + b for s in range(std_start, n_steps) for b in (0, 1))
        cal_lps_by_h: dict[int, list[float]] = {h: [] for h in cal_h_grid}
        for cal_c in cal_cases:
            cal_imgs, cal_hashes, _, _ = resize_case_images(cal_c, resolution=512)
            cal_k = len(cal_imgs)
            cal_nat_sched = build_omnigen2_schedule("Native", cal_k, steps=n_steps)
            _, cal_cross_bank, _ = rt.generate(
                cal_imgs, str(cal_c["p1_prompt"]), image_hashes=cal_hashes, schedule=cal_nat_sched,
                num_inference_steps=n_steps, capture_cross_calls=cal_cap_calls,
                capture_dtype="int8", packed_int8=True, seed=0,
            )
            cal_nat_im, _, _ = rt.generate(
                cal_imgs, str(cal_c["s1_prompt"]), image_hashes=cal_hashes, schedule=cal_nat_sched,
                num_inference_steps=n_steps, seed=1, uninstrumented=True,
            )
            assert cal_cross_bank is not None and cal_nat_im is not None
            for h in cal_h_grid:
                sc_cal = build_aging_handoff_omnigen2_schedule(
                    f"Cal12-Handoff-h{h}", cal_k, handoff_age_by_ref=[h] * cal_k,
                    start_step=std_start, within_anchor_step=within_anc, steps=n_steps,
                )
                needed_cal = sc_cal.cross_calls_needed()
                has_c_cal = len(needed_cal) > 0
                im_cal, _, _ = rt.generate(
                    cal_imgs, str(cal_c["s1_prompt"]), image_hashes=cal_hashes, schedule=sc_cal,
                    num_inference_steps=n_steps,
                    supply_mode=("async_h2d_int8" if has_c_cal else "native"),
                    cross_bank=(cal_cross_bank if has_c_cal else None), packed_int8=has_c_cal, seed=1,
                )
                assert im_cal is not None
                qm_cal = compute_image_metrics(cal_nat_im, im_cal, lpips_metric=lpips_m)
                cal_lps_by_h[h].append(float(qm_cal["lpips"] or 0.0))
                clean_cuda(dev)
            cal_cross_bank.clear()
            clean_cuda(dev)

        raw_cal_h = [(h, float(statistics.mean(cal_lps_by_h[h]))) for h in cal_h_grid]
        h_cal = int(min(raw_cal_h, key=lambda pair: (pair[1], -pair[0]))[0])
        cal_h_rows = [{"h": h, "mean_lpips": round(v, 4)} for h, v in raw_cal_h]
        cal12_handoff_selection = {
            "n_cal_cases": len(cal_cases),
            "selected_h_cal": h_cal,
            "candidates": cal_h_rows,
        }
        online_cfg_h0 = OnlineSelectorConfig.from_dict({**base_online_cfg.to_dict(), "handoff_age": 0})
        online_cfg_aging = OnlineSelectorConfig.from_dict({**base_online_cfg.to_dict(), "handoff_age": h_cal})

        for c in val_cases:
            imgs, hashes, _, _ = resize_case_images(c, resolution=512)
            k_refs = len(imgs)
            nat_sched = build_omnigen2_schedule("Native", k_refs, steps=n_steps)
            s1 = str(c["s1_prompt"])

            _, probe_r0, _ = rt.generate(
                imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                capture_cross_calls=probe_calls, capture_dtype="bf16", packed_int8=False, seed=0,
            )
            nat_im, probe_r1, nat_st = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                capture_cross_calls=probe_calls, capture_dtype="bf16", packed_int8=False, seed=1,
            )
            assert nat_im is not None and probe_r0 is not None and probe_r1 is not None
            nat_tot = float(nat_st["timings"]["total_request_s"])
            d_case = _compute_drift_decomposition(
                probe_r0, probe_r1, case_id=c["id"], n_refs=k_refs, probe_layers=OMNIGEN2_PROBE_LAYERS,
                branches=2, within_anchor_step=within_anc, std_start_step=std_start,
                adj_step=min(n_steps - 1, std_start + 1), tracked_steps=probe_steps_set,
            )
            drift_rows.extend(d_case)
            a_case, per_ref_co = _compute_aging_crossover_curve(
                probe_r0, probe_r1, case_id=c["id"], n_refs=k_refs, probe_layers=OMNIGEN2_PROBE_LAYERS,
                branches=2, within_anchor_step=within_anc, std_start_step=std_start,
                n_steps=n_steps, mid_refresh_step=mid_refresh_step, eval_branches=(0, 1),
            )
            aging_curve_rows.extend(a_case)
            ref_score_map: dict[int, list[float]] = {k: [] for k in range(k_refs)}
            for dr in d_case:
                ref_score_map[int(dr["ref_k"])].append(float(dr["delta_c_k"]))
            sens_order = sorted(range(k_refs), key=lambda k: -(statistics.mean(ref_score_map[k]) if ref_score_map[k] else 0.0))
            probe_r0.clear()
            probe_r1.clear()
            clean_cuda(dev)

            _, cross_bank, st_cap = rt.generate(
                imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                capture_cross_calls=cap_calls, capture_dtype="int8", packed_int8=True, seed=0,
                capture_sketch_step=int(online_cfg_h0.probe_step),
                capture_sketch_layers=online_cfg_h0.probe_layers,
                capture_sketch_pool_stride=int(online_cfg_h0.pool_stride),
            )
            sk0 = st_cap.get("sketch_bank")
            assert cross_bank is not None and sk0 is not None

            # Part B: Matched-Start-Step Cross vs Within
            cached_std_results: dict[tuple[str, ...], dict[str, Any]] = {}
            for st_s in matched_starts:
                for src in ("cross", "within"):
                    ref_acts = tuple([src] * k_refs)
                    sc = build_3way_omnigen2_schedule(f"Matched-{src}-s{st_s}", k_refs, ref_acts, start_step=st_s, within_anchor_step=st_s - 1, steps=n_steps)
                    im_m, _, st_m = rt.generate(
                        imgs, s1, image_hashes=hashes, schedule=sc, num_inference_steps=n_steps,
                        supply_mode=("async_h2d_int8" if src == "cross" else "native"),
                        cross_bank=(cross_bank if src == "cross" else None), packed_int8=(src == "cross"), seed=1,
                    )
                    assert im_m is not None
                    qm = compute_image_metrics(nat_im, im_m, lpips_metric=lpips_m)
                    h2d_mib_m, h2d_wait_m = _extract_h2d_metrics(st_m)
                    rec = {
                        "case_id": c["id"], "k_refs": k_refs, "start_step": st_s, "source": src,
                        "lpips": round(float(qm["lpips"] or 0.0), 4),
                        "psnr": round(float(qm["psnr"]), 3),
                        "mac_speedup": round(float(st_m["theoretical_macs_speedup"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_m["timings"]["total_request_s"])), 4),
                        "h2d_mib": h2d_mib_m,
                        "h2d_wait_ms": h2d_wait_m,
                    }
                    matched_rows.append(rec)
                    if st_s == std_start:
                        cached_std_results[ref_acts] = {**rec, "ref_actions": list(ref_acts)}
                    clean_cuda(dev)

            # Part C: Post-Hoc 3-Source Oracle Upper Bound
            for combo in _select_oracle_combos(k_refs, sens_order):
                if all(a == "fresh" for a in combo):
                    oracle_rows.append(
                        {"case_id": c["id"], "k_refs": k_refs, "start_step": std_start, "ref_actions": list(combo), "lpips": 0.0, "psnr": 999.0, "mac_speedup": 1.0, "e2e_speedup": 1.0}
                    )
                    continue
                if combo in cached_std_results:
                    oracle_rows.append(cached_std_results[combo])
                    continue
                sc = build_3way_omnigen2_schedule(f"Oracle-{combo}", k_refs, combo, start_step=std_start, within_anchor_step=within_anc, steps=n_steps)
                has_c = "cross" in combo
                im_o, _, st_o = rt.generate(
                    imgs, s1, image_hashes=hashes, schedule=sc, num_inference_steps=n_steps,
                    supply_mode=("async_h2d_int8" if has_c else "native"),
                    cross_bank=(cross_bank if has_c else None), packed_int8=has_c, seed=1,
                )
                assert im_o is not None
                qm_o = compute_image_metrics(nat_im, im_o, lpips_metric=lpips_m)
                oracle_rows.append(
                    {
                        "case_id": c["id"], "k_refs": k_refs, "start_step": std_start, "ref_actions": list(combo),
                        "lpips": round(float(qm_o["lpips"] or 0.0), 4), "psnr": round(float(qm_o["psnr"]), 3),
                        "mac_speedup": round(float(st_o["theoretical_macs_speedup"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_o["timings"]["total_request_s"])), 4),
                    }
                )
                clean_cuda(dev)

            # Part F: Within->Cross Age-Handoff Sweep (matched-MAC fixed h + Cal12 + post-hoc KV oracle + MatchedMAC/+1-refresh controls + live Online A/B)
            full_cross_calls = len(range(std_start, n_steps)) * 2
            raw_ages = (0, 2, max_h) if mode == "smoke" else (0, 2, 4, 6, 8, max_h)
            handoff_ages = sorted({h for h in raw_ages if 0 <= h <= max_h})
            case_h_rows: dict[int, dict[str, Any]] = {}
            for h in handoff_ages:
                arm_lbl = f"Handoff-h{h}"
                h_by_ref = [h] * k_refs
                if h == 0:
                    ref_rec = cached_std_results[tuple(["cross"] * k_refs)]
                    h_row = {
                        "case_id": c["id"], "k_refs": k_refs, "start_step": std_start,
                        "arm": arm_lbl, "handoff_age_by_ref": h_by_ref, "refresh_steps": [],
                        "lpips": ref_rec["lpips"], "psnr": ref_rec["psnr"],
                        "mac_speedup": ref_rec["mac_speedup"], "e2e_speedup": ref_rec["e2e_speedup"],
                        "cross_calls_needed": full_cross_calls, "cross_ram_saving_pct": 0.0,
                        "h2d_mib": ref_rec["h2d_mib"], "h2d_wait_ms": ref_rec["h2d_wait_ms"],
                    }
                elif h >= max_h:
                    ref_rec = cached_std_results[tuple(["within"] * k_refs)]
                    h_row = {
                        "case_id": c["id"], "k_refs": k_refs, "start_step": std_start,
                        "arm": arm_lbl, "handoff_age_by_ref": h_by_ref, "refresh_steps": [],
                        "lpips": ref_rec["lpips"], "psnr": ref_rec["psnr"],
                        "mac_speedup": ref_rec["mac_speedup"], "e2e_speedup": ref_rec["e2e_speedup"],
                        "cross_calls_needed": 0, "cross_ram_saving_pct": 100.0,
                        "h2d_mib": ref_rec["h2d_mib"], "h2d_wait_ms": ref_rec["h2d_wait_ms"],
                    }
                else:
                    sc = build_aging_handoff_omnigen2_schedule(
                        arm_lbl, k_refs, handoff_age_by_ref=h_by_ref,
                        start_step=std_start, within_anchor_step=within_anc, steps=n_steps,
                    )
                    needed_calls = sc.cross_calls_needed()
                    has_c = len(needed_calls) > 0
                    im_h, _, st_h = rt.generate(
                        imgs, s1, image_hashes=hashes, schedule=sc, num_inference_steps=n_steps,
                        supply_mode=("async_h2d_int8" if has_c else "native"),
                        cross_bank=(cross_bank if has_c else None), packed_int8=has_c, seed=1,
                    )
                    assert im_h is not None
                    qm_h = compute_image_metrics(nat_im, im_h, lpips_metric=lpips_m)
                    h2d_mib_h, h2d_wait_h = _extract_h2d_metrics(st_h)
                    h_row = {
                        "case_id": c["id"], "k_refs": k_refs, "start_step": std_start,
                        "arm": arm_lbl, "handoff_age_by_ref": h_by_ref, "refresh_steps": [],
                        "lpips": round(float(qm_h["lpips"] or 0.0), 4),
                        "psnr": round(float(qm_h["psnr"]), 3),
                        "mac_speedup": round(float(st_h["theoretical_macs_speedup"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_h["timings"]["total_request_s"])), 4),
                        "cross_calls_needed": len(needed_calls),
                        "cross_ram_saving_pct": round(100.0 * (1.0 - len(needed_calls) / max(1, full_cross_calls)), 2),
                        "h2d_mib": h2d_mib_h,
                        "h2d_wait_ms": h2d_wait_h,
                    }
                    clean_cuda(dev)
                case_h_rows[h] = h_row
                aging_handoff_rows.append(h_row)

            cal_src_row = case_h_rows[h_cal]
            aging_handoff_rows.append({**cal_src_row, "arm": "Handoff-Cal12", "selected_h_cal": h_cal})

            kv_pred_h = [
                0 if co == 0 else (n_steps if co is None else max(0, co - 1))
                for k in range(k_refs)
                for co in (per_ref_co.get(k),)
            ]
            sc_kvp = build_aging_handoff_omnigen2_schedule(
                "Handoff-KVPred-Oracle", k_refs, handoff_age_by_ref=kv_pred_h,
                start_step=std_start, within_anchor_step=within_anc, steps=n_steps,
            )
            needed_kvp = sc_kvp.cross_calls_needed()
            has_c_kvp = len(needed_kvp) > 0
            im_kvp, _, st_kvp = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=sc_kvp, num_inference_steps=n_steps,
                supply_mode=("async_h2d_int8" if has_c_kvp else "native"),
                cross_bank=(cross_bank if has_c_kvp else None), packed_int8=has_c_kvp, seed=1,
            )
            assert im_kvp is not None
            qm_kvp = compute_image_metrics(nat_im, im_kvp, lpips_metric=lpips_m)
            h2d_mib_kvp, h2d_wait_kvp = _extract_h2d_metrics(st_kvp)
            aging_handoff_rows.append(
                {
                    "case_id": c["id"], "k_refs": k_refs, "start_step": std_start,
                    "arm": "Handoff-KVPred-Oracle", "handoff_age_by_ref": kv_pred_h, "refresh_steps": [],
                    "lpips": round(float(qm_kvp["lpips"] or 0.0), 4),
                    "psnr": round(float(qm_kvp["psnr"]), 3),
                    "mac_speedup": round(float(st_kvp["theoretical_macs_speedup"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, float(st_kvp["timings"]["total_request_s"])), 4),
                    "cross_calls_needed": len(needed_kvp),
                    "cross_ram_saving_pct": round(100.0 * (1.0 - len(needed_kvp) / max(1, full_cross_calls)), 2),
                    "h2d_mib": h2d_mib_kvp,
                    "h2d_wait_ms": h2d_wait_kvp,
                }
            )
            clean_cuda(dev)

            mid_h_by_ref = [n_steps] * k_refs
            matched_ref_start = max(1, std_start - 1)
            matched_ref_anc = max(0, matched_ref_start - 1)
            matched_ref_steps = (mid_refresh_step,) if matched_ref_start < mid_refresh_step < n_steps else ()
            sc_mrm = build_aging_handoff_omnigen2_schedule(
                "Within-MidRefresh-MatchedMAC", k_refs, handoff_age_by_ref=mid_h_by_ref,
                start_step=matched_ref_start, within_anchor_step=matched_ref_anc,
                refresh_steps=matched_ref_steps, steps=n_steps,
            )
            needed_mrm = sc_mrm.cross_calls_needed()
            has_c_mrm = len(needed_mrm) > 0
            im_mrm, _, st_mrm = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=sc_mrm, num_inference_steps=n_steps,
                supply_mode=("async_h2d_int8" if has_c_mrm else "native"),
                cross_bank=(cross_bank if has_c_mrm else None), packed_int8=has_c_mrm, seed=1,
            )
            assert im_mrm is not None
            qm_mrm = compute_image_metrics(nat_im, im_mrm, lpips_metric=lpips_m)
            h2d_mib_mrm, h2d_wait_mrm = _extract_h2d_metrics(st_mrm)
            aging_handoff_rows.append(
                {
                    "case_id": c["id"], "k_refs": k_refs, "start_step": matched_ref_start,
                    "arm": "Within-MidRefresh-MatchedMAC", "handoff_age_by_ref": mid_h_by_ref,
                    "refresh_steps": list(matched_ref_steps),
                    "lpips": round(float(qm_mrm["lpips"] or 0.0), 4),
                    "psnr": round(float(qm_mrm["psnr"]), 3),
                    "mac_speedup": round(float(st_mrm["theoretical_macs_speedup"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, float(st_mrm["timings"]["total_request_s"])), 4),
                    "cross_calls_needed": len(needed_mrm),
                    "cross_ram_saving_pct": round(100.0 * (1.0 - len(needed_mrm) / max(1, full_cross_calls)), 2),
                    "h2d_mib": h2d_mib_mrm,
                    "h2d_wait_ms": h2d_wait_mrm,
                }
            )
            clean_cuda(dev)

            sc_mr = build_aging_handoff_omnigen2_schedule(
                "Within-MidRefresh", k_refs, handoff_age_by_ref=mid_h_by_ref,
                start_step=std_start, within_anchor_step=within_anc,
                refresh_steps=(mid_refresh_step,), steps=n_steps,
            )
            needed_mr = sc_mr.cross_calls_needed()
            has_c_mr = len(needed_mr) > 0
            im_mr, _, st_mr = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=sc_mr, num_inference_steps=n_steps,
                supply_mode=("async_h2d_int8" if has_c_mr else "native"),
                cross_bank=(cross_bank if has_c_mr else None), packed_int8=has_c_mr, seed=1,
            )
            assert im_mr is not None
            qm_mr = compute_image_metrics(nat_im, im_mr, lpips_metric=lpips_m)
            h2d_mib_mr, h2d_wait_mr = _extract_h2d_metrics(st_mr)
            aging_handoff_rows.append(
                {
                    "case_id": c["id"], "k_refs": k_refs, "start_step": std_start,
                    "arm": "Within-MidRefresh", "handoff_age_by_ref": mid_h_by_ref,
                    "refresh_steps": [mid_refresh_step],
                    "lpips": round(float(qm_mr["lpips"] or 0.0), 4),
                    "psnr": round(float(qm_mr["psnr"]), 3),
                    "mac_speedup": round(float(st_mr["theoretical_macs_speedup"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, float(st_mr["timings"]["total_request_s"])), 4),
                    "cross_calls_needed": len(needed_mr),
                    "cross_ram_saving_pct": round(100.0 * (1.0 - len(needed_mr) / max(1, full_cross_calls)), 2),
                    "h2d_mib": h2d_mib_mr,
                    "h2d_wait_ms": h2d_wait_mr,
                }
            )
            clean_cuda(dev)

            for arm_on, cfg_on in (
                ("Online-PerRef-h0", online_cfg_h0),
                ("Online-PerRef-Aging-Cal12", online_cfg_aging),
            ):
                im_on, _, st_on = rt.generate(
                    imgs, s1, image_hashes=hashes, schedule=nat_sched, num_inference_steps=n_steps,
                    supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                    online_observer=make_gpu_observer(cfg_on, [sk0], k_refs, dev), seed=1,
                )
                assert im_on is not None
                qm_on = compute_image_metrics(nat_im, im_on, lpips_metric=lpips_m)
                h2d_mib_on, h2d_wait_on = _extract_h2d_metrics(st_on)
                dec_on = st_on.get("online_decision") or {}
                if isinstance(st_on.get("schedule_summary"), dict) and "cross_calls_needed" in st_on["schedule_summary"]:
                    needed_on_n = int(st_on["schedule_summary"]["cross_calls_needed"])
                else:
                    frozen_dec_on = OnlineDecision(
                        per_ref_scores={int(k): float(v) for k, v in (dec_on.get("per_ref_scores") or {}).items()},
                        sensitive_ref=int(dec_on.get("sensitive_ref", 0)),
                        heterogeneity_ratio=float(dec_on.get("heterogeneity_ratio", 1.0)),
                        reuse_refs=tuple(int(x) for x in dec_on.get("reuse_refs", [])),
                        fresh_refs=tuple(int(x) for x in dec_on.get("fresh_refs", [])),
                        fallback_mode=dec_on.get("fallback_mode", "full_fresh"),
                        selected_anchor_idx=int(dec_on.get("selected_anchor_idx", 0)),
                    )
                    needed_on_n = len(mutate_omnigen2_schedule_from_decision(nat_sched, frozen_dec_on, cfg_on).cross_calls_needed())
                aging_handoff_rows.append(
                    {
                        "case_id": c["id"], "k_refs": k_refs, "start_step": int(cfg_on.reuse_start_cross),
                        "arm": arm_on, "handoff_age": int(cfg_on.handoff_age),
                        "handoff_age_by_ref": [], "refresh_steps": [],
                        "fallback_mode": dec_on.get("fallback_mode"),
                        "lpips": round(float(qm_on["lpips"] or 0.0), 4),
                        "psnr": round(float(qm_on["psnr"]), 3),
                        "mac_speedup": round(float(st_on["theoretical_macs_speedup"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_on["timings"]["total_request_s"])), 4),
                        "cross_calls_needed": needed_on_n,
                        "cross_ram_saving_pct": round(100.0 * (1.0 - needed_on_n / max(1, full_cross_calls)), 2),
                        "h2d_mib": h2d_mib_on,
                        "h2d_wait_ms": h2d_wait_on,
                    }
                )
                clean_cuda(dev)

            sk0.clear()
            cross_bank.clear()
            clean_cuda(dev)

    oracle_summary = _summarize_3way_oracle(oracle_rows)
    aging_summary = _summarize_aging_crossover(aging_curve_rows, aging_handoff_rows)
    dc_vals = [float(r["delta_c_k"]) for r in drift_rows]
    dt_anc_vals = [float(r["delta_t_anchor_k"]) for r in drift_rows if r.get("delta_t_anchor_k") is not None]
    dt_adj_vals = [float(r["delta_t_adj1_k"]) for r in drift_rows if r.get("delta_t_adj1_k") is not None]
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": "omnigen2",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "online_cal_source": online_cal_src,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "drift_summary": {
            "mean_delta_c_k": round(float(statistics.mean(dc_vals)), 5) if dc_vals else None,
            "mean_delta_t_anchor_k": round(float(statistics.mean(dt_anc_vals)), 5) if dt_anc_vals else None,
            "mean_delta_t_adj1_k": round(float(statistics.mean(dt_adj_vals)), 5) if dt_adj_vals else None,
        },
        "drift_rows": drift_rows,
        "matched_start_rows": matched_rows,
        "oracle_summary": oracle_summary,
        "oracle_rows": oracle_rows,
        "cal12_handoff_selection": cal12_handoff_selection,
        "aging_curve_rows": aging_curve_rows,
        "aging_handoff_rows": aging_handoff_rows,
        "aging_summary": aging_summary,
        "load_info": load_info,
        "env": env_info,
    }
    md = [
        f"# {shard_id}: OmniGen2 Mechanism Discriminator & 3-Source Oracle",
        "",
        f"- **Mean dC(K) / dT_anchor(K) / dT_adj1(K)**: `{payload['drift_summary']}`",
        f"- **3-Way Gate Verdict**: `{oracle_summary['gate_verdict']}`",
        f"- **Wall(s)**: `{wall_s:.2f}`",
        "",
    ]
    write_shard_outputs(out_dir, payload, "\n".join(md))
    return payload


def _run_h8q_p0_mech_oracle(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H8Q_p0_mech_oracle"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    if bool(cfg.get("skip_qwen", False)):
        return skipped_by_flag_result(shard_id, "qwen skipped by flag", out_dir, env_info)
    model_path = find_qwen_model(cfg.get("qwen_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "Qwen model not found", out_dir, env_info)

    val_all = load_multiref_bundle("multiref_holdout12")["cases"]
    val_cases = val_all[:2] if mode == "smoke" else val_all
    cal_all = load_multiref_bundle("multiref_cal12")["cases"]
    cal_cases = _select_stratified_cal_cases(cal_all, mode=mode, n_formal=4)
    n_steps = 10 if mode == "smoke" else QWEN_TOTAL_STEPS
    matched_starts = (5, 4, 2) if mode == "smoke" else (15, 10, 6)
    std_start = matched_starts[0]
    within_anc = std_start - 1
    probe_step = 2 if mode == "smoke" else 7
    late25_s = 7 if mode == "smoke" else 22
    min_start = min(matched_starts)
    try:
        cal_obj, online_cal_src = _load_frozen_cal("qwen", cfg, out_dir)
        if (cal_obj.get("online_cross") or {}).get("model") != "qwen":
            raise ValueError("Frozen cal is not for qwen")
        base_online_cfg = OnlineSelectorConfig.from_dict(cal_obj["online_cross"])
        if mode == "formal" and (
            base_online_cfg.mode != "cross"
            or int(base_online_cfg.reuse_start_cross) != std_start
            or not (int(base_online_cfg.probe_step) + 1 < int(base_online_cfg.reuse_start_cross) < n_steps)
        ):
            raise ValueError("Frozen qwen cal layout incompatible with mech oracle")
    except Exception:
        online_cal_src = "default_qwen_selector"
        base_online_cfg = default_selector_config("qwen", mode="cross")
    if mode == "smoke":
        base_online_cfg = OnlineSelectorConfig.from_dict(
            {
                **base_online_cfg.to_dict(),
                "probe_step": probe_step,
                "reuse_start_cross": std_start,
                "within_anchor_step": within_anc,
            }
        )

    cap_start = min(min_start, int(base_online_cfg.reuse_start_cross))
    cap_calls = tuple(s * QWEN_BRANCHES + b for s in range(cap_start, n_steps) for b in range(QWEN_BRANCHES))
    probe_steps_set = sorted({probe_step, *range(within_anc, n_steps)})
    probe_calls = tuple(s * QWEN_BRANCHES + b for s in probe_steps_set for b in range(QWEN_BRANCHES))
    mid_refresh_step = std_start + (n_steps - std_start) // 2

    lpips_m = OfflineLpipsMetric(enabled=True)
    drift_rows: list[dict[str, Any]] = []
    matched_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    kv_probe_rows: list[dict[str, Any]] = []
    aging_curve_rows: list[dict[str, Any]] = []
    aging_handoff_rows: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
        rt = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
        warmup_qwen_runtime(rt, val_cases[0])

        # Zero-leakage Cal12 Handoff Calibration BEFORE Val12 loop
        max_h = n_steps - std_start
        cal_h_grid = sorted({h for h in ((0, 2, max_h) if mode == "smoke" else (0, 2, 4, 6, 8, max_h)) if 0 <= h <= max_h})
        cal_cap_calls = tuple(s * QWEN_BRANCHES + b for s in range(std_start, n_steps) for b in range(QWEN_BRANCHES))
        cal_lps_by_h: dict[int, list[float]] = {h: [] for h in cal_h_grid}
        for cal_c in cal_cases:
            cal_imgs, cal_hashes, _, _ = resize_case_images(cal_c, resolution=512)
            cal_k = len(cal_imgs)
            cal_nat_sched = build_qwen_schedule("Native", cal_k, steps=n_steps)
            _, cal_cross_bank, _ = rt.generate(
                cal_imgs, str(cal_c["p1_prompt"]), image_hashes=cal_hashes, schedule=cal_nat_sched,
                capture_cross_calls=cal_cap_calls, capture_dtype="int8", packed_int8=True, seed=0,
            )
            cal_nat_im, _, _ = rt.generate(
                cal_imgs, str(cal_c["s1_prompt"]), image_hashes=cal_hashes, schedule=cal_nat_sched,
                seed=1, uninstrumented=True,
            )
            assert cal_cross_bank is not None and cal_nat_im is not None
            for h in cal_h_grid:
                sc_cal = build_aging_handoff_qwen_schedule(
                    f"Cal12-Handoff-h{h}", cal_k, handoff_age_by_ref=[h] * cal_k,
                    start_step=std_start, within_anchor_step=within_anc,
                    steps=n_steps, branches=QWEN_BRANCHES,
                )
                needed_cal = sc_cal.cross_calls_needed()
                has_c_cal = len(needed_cal) > 0
                im_cal, _, _ = rt.generate(
                    cal_imgs, str(cal_c["s1_prompt"]), image_hashes=cal_hashes, schedule=sc_cal,
                    supply_mode=("async_h2d_int8" if has_c_cal else "native"),
                    cross_bank=(cal_cross_bank if has_c_cal else None), packed_int8=has_c_cal, seed=1,
                )
                assert im_cal is not None
                qm_cal = compute_image_metrics(cal_nat_im, im_cal, lpips_metric=lpips_m)
                cal_lps_by_h[h].append(float(qm_cal["lpips"] or 0.0))
                clean_cuda(dev)
            cal_cross_bank.clear()
            clean_cuda(dev)

        raw_cal_h = [(h, float(statistics.mean(cal_lps_by_h[h]))) for h in cal_h_grid]
        h_cal = int(min(raw_cal_h, key=lambda pair: (pair[1], -pair[0]))[0])
        cal_h_rows = [{"h": h, "mean_lpips": round(v, 4)} for h, v in raw_cal_h]
        cal12_handoff_selection = {
            "n_cal_cases": len(cal_cases),
            "selected_h_cal": h_cal,
            "candidates": cal_h_rows,
        }
        online_cfg_h0 = OnlineSelectorConfig.from_dict({**base_online_cfg.to_dict(), "handoff_age": 0})
        online_cfg_aging = OnlineSelectorConfig.from_dict({**base_online_cfg.to_dict(), "handoff_age": h_cal})

        for c in val_cases:
            imgs, hashes, _, _ = resize_case_images(c, resolution=512)
            k_refs = len(imgs)
            nat_sched = build_qwen_schedule("Native", k_refs, steps=n_steps)
            s1 = str(c["s1_prompt"])

            _, probe_r0, _ = rt.generate(
                imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=nat_sched,
                capture_cross_calls=probe_calls, capture_dtype="bf16", packed_int8=False, seed=0,
            )
            nat_im, probe_r1, nat_st = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=nat_sched,
                capture_cross_calls=probe_calls, capture_dtype="bf16", packed_int8=False, seed=1,
            )
            assert nat_im is not None and probe_r0 is not None and probe_r1 is not None
            nat_tot = float(nat_st["timings"]["total_request_s"])
            d_case = _compute_drift_decomposition(
                probe_r0, probe_r1, case_id=c["id"], n_refs=k_refs, probe_layers=QWEN_PROBE_LAYERS,
                branches=QWEN_BRANCHES, within_anchor_step=within_anc, std_start_step=std_start,
                adj_step=min(n_steps - 1, std_start + 1), tracked_steps=probe_steps_set,
            )
            drift_rows.extend(d_case)
            a_case, per_ref_co = _compute_aging_crossover_curve(
                probe_r0, probe_r1, case_id=c["id"], n_refs=k_refs, probe_layers=QWEN_PROBE_LAYERS,
                branches=QWEN_BRANCHES, within_anchor_step=within_anc, std_start_step=std_start,
                n_steps=n_steps, mid_refresh_step=mid_refresh_step,
                eval_branches=tuple(range(QWEN_BRANCHES)),
            )
            aging_curve_rows.extend(a_case)
            # Extract probe-step K, V, K+V mean/max for Part D
            probe_metrics: dict[str, dict[int, float]] = {"k_only": {}, "v_only": {}, "kv_mean": {}, "kv_max": {}}
            for k in range(k_refs):
                ks, vs = [], []
                for li in QWEN_PROBE_LAYERS:
                    e0 = probe_r0.entries.get((probe_step * QWEN_BRANCHES, li, k))
                    e1 = probe_r1.entries.get((probe_step * QWEN_BRANCHES, li, k))
                    if e0 is None or e1 is None:
                        continue
                    k0, v0 = _entry_to_f32_kv(e0)
                    k1, v1 = _entry_to_f32_kv(e1)
                    ks.append(_rel_l2(k1, k0))
                    vs.append(_rel_l2(v1, v0))
                mk = float(statistics.mean(ks)) if ks else 0.0
                mv = float(statistics.mean(vs)) if vs else 0.0
                probe_metrics["k_only"][k] = mk
                probe_metrics["v_only"][k] = mv
                probe_metrics["kv_mean"][k] = 0.5 * (mk + mv)
                probe_metrics["kv_max"][k] = max(mk, mv)
            sens_order = sorted(range(k_refs), key=lambda k: -probe_metrics["k_only"].get(k, 0.0))
            probe_r0.clear()
            probe_r1.clear()
            clean_cuda(dev)

            _, cross_bank, st_cap = rt.generate(
                imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=nat_sched,
                capture_cross_calls=cap_calls, capture_dtype="int8", packed_int8=True, seed=0,
                capture_sketch_step=int(online_cfg_h0.probe_step),
                capture_sketch_layers=online_cfg_h0.probe_layers,
                capture_sketch_pool_stride=int(online_cfg_h0.pool_stride),
            )
            sk0 = st_cap.get("sketch_bank")
            assert cross_bank is not None and sk0 is not None

            cached_std_results: dict[tuple[str, ...], dict[str, Any]] = {}
            for st_s in matched_starts:
                for src in ("cross", "within"):
                    ref_acts = tuple([src] * k_refs)
                    sc = build_3way_qwen_schedule(f"Matched-{src}-s{st_s}", k_refs, ref_acts, start_step=st_s, within_anchor_step=st_s - 1, steps=n_steps)
                    im_m, _, st_m = rt.generate(
                        imgs, s1, image_hashes=hashes, schedule=sc,
                        supply_mode=("async_h2d_int8" if src == "cross" else "native"),
                        cross_bank=(cross_bank if src == "cross" else None), packed_int8=(src == "cross"), seed=1,
                    )
                    assert im_m is not None
                    qm = compute_image_metrics(nat_im, im_m, lpips_metric=lpips_m)
                    h2d_mib_m, h2d_wait_m = _extract_h2d_metrics(st_m)
                    rec = {
                        "case_id": c["id"], "k_refs": k_refs, "start_step": st_s, "source": src,
                        "lpips": round(float(qm["lpips"] or 0.0), 4), "psnr": round(float(qm["psnr"]), 3),
                        "mac_speedup": round(float(st_m["theoretical_macs_speedup"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_m["timings"]["total_request_s"])), 4),
                        "h2d_mib": h2d_mib_m,
                        "h2d_wait_ms": h2d_wait_m,
                    }
                    matched_rows.append(rec)
                    if st_s == std_start:
                        cached_std_results[ref_acts] = {**rec, "ref_actions": list(ref_acts)}
                    clean_cuda(dev)

            case_oracle: list[dict[str, Any]] = []
            for combo in _select_oracle_combos(k_refs, sens_order):
                if all(a == "fresh" for a in combo):
                    rec_o = {"case_id": c["id"], "k_refs": k_refs, "start_step": std_start, "ref_actions": list(combo), "lpips": 0.0, "psnr": 999.0, "mac_speedup": 1.0, "e2e_speedup": 1.0}
                    case_oracle.append(rec_o)
                    continue
                if combo in cached_std_results:
                    case_oracle.append(cached_std_results[combo])
                    continue
                sc = build_3way_qwen_schedule(f"Oracle-{combo}", k_refs, combo, start_step=std_start, within_anchor_step=within_anc, steps=n_steps)
                has_c = "cross" in combo
                im_o, _, st_o = rt.generate(
                    imgs, s1, image_hashes=hashes, schedule=sc,
                    supply_mode=("async_h2d_int8" if has_c else "native"),
                    cross_bank=(cross_bank if has_c else None), packed_int8=has_c, seed=1,
                )
                assert im_o is not None
                qm_o = compute_image_metrics(nat_im, im_o, lpips_metric=lpips_m)
                case_oracle.append(
                    {
                        "case_id": c["id"], "k_refs": k_refs, "start_step": std_start, "ref_actions": list(combo),
                        "lpips": round(float(qm_o["lpips"] or 0.0), 4), "psnr": round(float(qm_o["psnr"]), 3),
                        "mac_speedup": round(float(st_o["theoretical_macs_speedup"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_o["timings"]["total_request_s"])), 4),
                    }
                )
                clean_cuda(dev)
            oracle_rows.extend(case_oracle)

            # Part D: K-only vs V-only vs K+V Top-1 sensitive-ref accuracy from leave-one-out Oracle rows
            if k_refs >= 2:
                loo_lp: dict[int, float] = {}
                for k_keep in range(k_refs):
                    target_combo = ["fresh" if j == k_keep else "cross" for j in range(k_refs)]
                    hit = next((r for r in case_oracle if r["ref_actions"] == target_combo), None)
                    if hit is not None:
                        loo_lp[k_keep] = float(hit["lpips"])
                if len(loo_lp) >= 2:
                    # target_combo keeps ONLY k_keep fresh and reuses all other refs via cross;
                    # keeping the most sensitive ref fresh yields the lowest LPIPS (argmin == most sensitive).
                    gt_sens = min(loo_lp, key=lambda k: loo_lp[k])
                    kv_probe_rows.append(
                        {
                            "case_id": c["id"],
                            "k_refs": k_refs,
                            "gt_sensitive_ref": int(gt_sens),
                            "loo_lpips": {str(k): v for k, v in sorted(loo_lp.items())},
                            "pred_k_only": int(max(loo_lp, key=lambda k: probe_metrics["k_only"][k])),
                            "pred_v_only": int(max(loo_lp, key=lambda k: probe_metrics["v_only"][k])),
                            "pred_kv_mean": int(max(loo_lp, key=lambda k: probe_metrics["kv_mean"][k])),
                            "pred_kv_max": int(max(loo_lp, key=lambda k: probe_metrics["kv_max"][k])),
                        }
                    )

            # Part F: Within->Cross Age-Handoff Sweep (matched-MAC fixed h + Cal12 + post-hoc KV oracle + MatchedMAC/+1-refresh controls + live Online A/B)
            full_cross_calls = len(range(std_start, n_steps)) * QWEN_BRANCHES
            raw_ages = (0, 2, max_h) if mode == "smoke" else (0, 2, 4, 6, 8, max_h)
            handoff_ages = sorted({h for h in raw_ages if 0 <= h <= max_h})
            case_h_rows: dict[int, dict[str, Any]] = {}
            for h in handoff_ages:
                arm_lbl = f"Handoff-h{h}"
                h_by_ref = [h] * k_refs
                if h == 0:
                    ref_rec = cached_std_results[tuple(["cross"] * k_refs)]
                    h_row = {
                        "case_id": c["id"], "k_refs": k_refs, "start_step": std_start,
                        "arm": arm_lbl, "handoff_age_by_ref": h_by_ref, "refresh_steps": [],
                        "lpips": ref_rec["lpips"], "psnr": ref_rec["psnr"],
                        "mac_speedup": ref_rec["mac_speedup"], "e2e_speedup": ref_rec["e2e_speedup"],
                        "cross_calls_needed": full_cross_calls, "cross_ram_saving_pct": 0.0,
                        "h2d_mib": ref_rec["h2d_mib"], "h2d_wait_ms": ref_rec["h2d_wait_ms"],
                    }
                elif h >= max_h:
                    ref_rec = cached_std_results[tuple(["within"] * k_refs)]
                    h_row = {
                        "case_id": c["id"], "k_refs": k_refs, "start_step": std_start,
                        "arm": arm_lbl, "handoff_age_by_ref": h_by_ref, "refresh_steps": [],
                        "lpips": ref_rec["lpips"], "psnr": ref_rec["psnr"],
                        "mac_speedup": ref_rec["mac_speedup"], "e2e_speedup": ref_rec["e2e_speedup"],
                        "cross_calls_needed": 0, "cross_ram_saving_pct": 100.0,
                        "h2d_mib": ref_rec["h2d_mib"], "h2d_wait_ms": ref_rec["h2d_wait_ms"],
                    }
                else:
                    sc = build_aging_handoff_qwen_schedule(
                        arm_lbl, k_refs, handoff_age_by_ref=h_by_ref,
                        start_step=std_start, within_anchor_step=within_anc,
                        steps=n_steps, branches=QWEN_BRANCHES,
                    )
                    needed_calls = sc.cross_calls_needed()
                    has_c = len(needed_calls) > 0
                    im_h, _, st_h = rt.generate(
                        imgs, s1, image_hashes=hashes, schedule=sc,
                        supply_mode=("async_h2d_int8" if has_c else "native"),
                        cross_bank=(cross_bank if has_c else None), packed_int8=has_c, seed=1,
                    )
                    assert im_h is not None
                    qm_h = compute_image_metrics(nat_im, im_h, lpips_metric=lpips_m)
                    h2d_mib_h, h2d_wait_h = _extract_h2d_metrics(st_h)
                    h_row = {
                        "case_id": c["id"], "k_refs": k_refs, "start_step": std_start,
                        "arm": arm_lbl, "handoff_age_by_ref": h_by_ref, "refresh_steps": [],
                        "lpips": round(float(qm_h["lpips"] or 0.0), 4),
                        "psnr": round(float(qm_h["psnr"]), 3),
                        "mac_speedup": round(float(st_h["theoretical_macs_speedup"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_h["timings"]["total_request_s"])), 4),
                        "cross_calls_needed": len(needed_calls),
                        "cross_ram_saving_pct": round(100.0 * (1.0 - len(needed_calls) / max(1, full_cross_calls)), 2),
                        "h2d_mib": h2d_mib_h,
                        "h2d_wait_ms": h2d_wait_h,
                    }
                    clean_cuda(dev)
                case_h_rows[h] = h_row
                aging_handoff_rows.append(h_row)

            cal_src_row = case_h_rows[h_cal]
            aging_handoff_rows.append({**cal_src_row, "arm": "Handoff-Cal12", "selected_h_cal": h_cal})

            kv_pred_h = [
                0 if co == 0 else (n_steps if co is None else max(0, co - 1))
                for k in range(k_refs)
                for co in (per_ref_co.get(k),)
            ]
            sc_kvp = build_aging_handoff_qwen_schedule(
                "Handoff-KVPred-Oracle", k_refs, handoff_age_by_ref=kv_pred_h,
                start_step=std_start, within_anchor_step=within_anc,
                steps=n_steps, branches=QWEN_BRANCHES,
            )
            needed_kvp = sc_kvp.cross_calls_needed()
            has_c_kvp = len(needed_kvp) > 0
            im_kvp, _, st_kvp = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=sc_kvp,
                supply_mode=("async_h2d_int8" if has_c_kvp else "native"),
                cross_bank=(cross_bank if has_c_kvp else None), packed_int8=has_c_kvp, seed=1,
            )
            assert im_kvp is not None
            qm_kvp = compute_image_metrics(nat_im, im_kvp, lpips_metric=lpips_m)
            h2d_mib_kvp, h2d_wait_kvp = _extract_h2d_metrics(st_kvp)
            aging_handoff_rows.append(
                {
                    "case_id": c["id"], "k_refs": k_refs, "start_step": std_start,
                    "arm": "Handoff-KVPred-Oracle", "handoff_age_by_ref": kv_pred_h, "refresh_steps": [],
                    "lpips": round(float(qm_kvp["lpips"] or 0.0), 4),
                    "psnr": round(float(qm_kvp["psnr"]), 3),
                    "mac_speedup": round(float(st_kvp["theoretical_macs_speedup"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, float(st_kvp["timings"]["total_request_s"])), 4),
                    "cross_calls_needed": len(needed_kvp),
                    "cross_ram_saving_pct": round(100.0 * (1.0 - len(needed_kvp) / max(1, full_cross_calls)), 2),
                    "h2d_mib": h2d_mib_kvp,
                    "h2d_wait_ms": h2d_wait_kvp,
                }
            )
            clean_cuda(dev)

            mid_h_by_ref = [n_steps] * k_refs
            matched_ref_start = max(1, std_start - 1)
            matched_ref_anc = max(0, matched_ref_start - 1)
            matched_ref_steps = (mid_refresh_step,) if matched_ref_start < mid_refresh_step < n_steps else ()
            sc_mrm = build_aging_handoff_qwen_schedule(
                "Within-MidRefresh-MatchedMAC", k_refs, handoff_age_by_ref=mid_h_by_ref,
                start_step=matched_ref_start, within_anchor_step=matched_ref_anc,
                refresh_steps=matched_ref_steps, steps=n_steps, branches=QWEN_BRANCHES,
            )
            needed_mrm = sc_mrm.cross_calls_needed()
            has_c_mrm = len(needed_mrm) > 0
            im_mrm, _, st_mrm = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=sc_mrm,
                supply_mode=("async_h2d_int8" if has_c_mrm else "native"),
                cross_bank=(cross_bank if has_c_mrm else None), packed_int8=has_c_mrm, seed=1,
            )
            assert im_mrm is not None
            qm_mrm = compute_image_metrics(nat_im, im_mrm, lpips_metric=lpips_m)
            h2d_mib_mrm, h2d_wait_mrm = _extract_h2d_metrics(st_mrm)
            aging_handoff_rows.append(
                {
                    "case_id": c["id"], "k_refs": k_refs, "start_step": matched_ref_start,
                    "arm": "Within-MidRefresh-MatchedMAC", "handoff_age_by_ref": mid_h_by_ref,
                    "refresh_steps": list(matched_ref_steps),
                    "lpips": round(float(qm_mrm["lpips"] or 0.0), 4),
                    "psnr": round(float(qm_mrm["psnr"]), 3),
                    "mac_speedup": round(float(st_mrm["theoretical_macs_speedup"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, float(st_mrm["timings"]["total_request_s"])), 4),
                    "cross_calls_needed": len(needed_mrm),
                    "cross_ram_saving_pct": round(100.0 * (1.0 - len(needed_mrm) / max(1, full_cross_calls)), 2),
                    "h2d_mib": h2d_mib_mrm,
                    "h2d_wait_ms": h2d_wait_mrm,
                }
            )
            clean_cuda(dev)

            sc_mr = build_aging_handoff_qwen_schedule(
                "Within-MidRefresh", k_refs, handoff_age_by_ref=mid_h_by_ref,
                start_step=std_start, within_anchor_step=within_anc,
                refresh_steps=(mid_refresh_step,), steps=n_steps, branches=QWEN_BRANCHES,
            )
            needed_mr = sc_mr.cross_calls_needed()
            has_c_mr = len(needed_mr) > 0
            im_mr, _, st_mr = rt.generate(
                imgs, s1, image_hashes=hashes, schedule=sc_mr,
                supply_mode=("async_h2d_int8" if has_c_mr else "native"),
                cross_bank=(cross_bank if has_c_mr else None), packed_int8=has_c_mr, seed=1,
            )
            assert im_mr is not None
            qm_mr = compute_image_metrics(nat_im, im_mr, lpips_metric=lpips_m)
            h2d_mib_mr, h2d_wait_mr = _extract_h2d_metrics(st_mr)
            aging_handoff_rows.append(
                {
                    "case_id": c["id"], "k_refs": k_refs, "start_step": std_start,
                    "arm": "Within-MidRefresh", "handoff_age_by_ref": mid_h_by_ref,
                    "refresh_steps": [mid_refresh_step],
                    "lpips": round(float(qm_mr["lpips"] or 0.0), 4),
                    "psnr": round(float(qm_mr["psnr"]), 3),
                    "mac_speedup": round(float(st_mr["theoretical_macs_speedup"]), 4),
                    "e2e_speedup": round(nat_tot / max(1e-6, float(st_mr["timings"]["total_request_s"])), 4),
                    "cross_calls_needed": len(needed_mr),
                    "cross_ram_saving_pct": round(100.0 * (1.0 - len(needed_mr) / max(1, full_cross_calls)), 2),
                    "h2d_mib": h2d_mib_mr,
                    "h2d_wait_ms": h2d_wait_mr,
                }
            )
            clean_cuda(dev)

            for arm_on, cfg_on in (
                ("Online-PerRef-h0", online_cfg_h0),
                ("Online-PerRef-Aging-Cal12", online_cfg_aging),
            ):
                im_on, _, st_on = rt.generate(
                    imgs, s1, image_hashes=hashes, schedule=nat_sched,
                    supply_mode="async_h2d_int8", cross_bank=cross_bank, packed_int8=True,
                    online_observer=make_gpu_observer(cfg_on, [sk0], k_refs, dev), seed=1,
                )
                assert im_on is not None
                qm_on = compute_image_metrics(nat_im, im_on, lpips_metric=lpips_m)
                h2d_mib_on, h2d_wait_on = _extract_h2d_metrics(st_on)
                dec_on = st_on.get("online_decision") or {}
                if isinstance(st_on.get("schedule_summary"), dict) and "cross_calls_needed" in st_on["schedule_summary"]:
                    needed_on_n = int(st_on["schedule_summary"]["cross_calls_needed"])
                else:
                    frozen_dec_on = OnlineDecision(
                        per_ref_scores={int(k): float(v) for k, v in (dec_on.get("per_ref_scores") or {}).items()},
                        sensitive_ref=int(dec_on.get("sensitive_ref", 0)),
                        heterogeneity_ratio=float(dec_on.get("heterogeneity_ratio", 1.0)),
                        reuse_refs=tuple(int(x) for x in dec_on.get("reuse_refs", [])),
                        fresh_refs=tuple(int(x) for x in dec_on.get("fresh_refs", [])),
                        fallback_mode=dec_on.get("fallback_mode", "full_fresh"),
                        selected_anchor_idx=int(dec_on.get("selected_anchor_idx", 0)),
                    )
                    needed_on_n = len(mutate_qwen_schedule_from_decision(nat_sched, frozen_dec_on, cfg_on).cross_calls_needed())
                aging_handoff_rows.append(
                    {
                        "case_id": c["id"], "k_refs": k_refs, "start_step": int(cfg_on.reuse_start_cross),
                        "arm": arm_on, "handoff_age": int(cfg_on.handoff_age),
                        "handoff_age_by_ref": [], "refresh_steps": [],
                        "fallback_mode": dec_on.get("fallback_mode"),
                        "lpips": round(float(qm_on["lpips"] or 0.0), 4),
                        "psnr": round(float(qm_on["psnr"]), 3),
                        "mac_speedup": round(float(st_on["theoretical_macs_speedup"]), 4),
                        "e2e_speedup": round(nat_tot / max(1e-6, float(st_on["timings"]["total_request_s"])), 4),
                        "cross_calls_needed": needed_on_n,
                        "cross_ram_saving_pct": round(100.0 * (1.0 - needed_on_n / max(1, full_cross_calls)), 2),
                        "h2d_mib": h2d_mib_on,
                        "h2d_wait_ms": h2d_wait_on,
                    }
                )
                clean_cuda(dev)

            sk0.clear()
            cross_bank.clear()
            clean_cuda(dev)

    oracle_summary = _summarize_3way_oracle(oracle_rows)
    aging_summary = _summarize_aging_crossover(aging_curve_rows, aging_handoff_rows)
    kv_acc: dict[str, float | None] = {}
    for key in ("pred_k_only", "pred_v_only", "pred_kv_mean", "pred_kv_max"):
        kv_acc[key] = (
            round(sum(1 for r in kv_probe_rows if r[key] == r["gt_sensitive_ref"]) / len(kv_probe_rows), 4)
            if kv_probe_rows
            else None
        )
    wall_s = time.perf_counter() - t0
    dc_vals = [float(r["delta_c_k"]) for r in drift_rows]
    dt_anc_vals = [float(r["delta_t_anchor_k"]) for r in drift_rows if r.get("delta_t_anchor_k") is not None]
    dt_adj_vals = [float(r["delta_t_adj1_k"]) for r in drift_rows if r.get("delta_t_adj1_k") is not None]
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": "qwen-2509",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "online_cal_source": online_cal_src,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "drift_summary": {
            "mean_delta_c_k": round(float(statistics.mean(dc_vals)), 5) if dc_vals else None,
            "mean_delta_t_anchor_k": round(float(statistics.mean(dt_anc_vals)), 5) if dt_anc_vals else None,
            "mean_delta_t_adj1_k": round(float(statistics.mean(dt_adj_vals)), 5) if dt_adj_vals else None,
        },
        "drift_rows": drift_rows,
        "matched_start_rows": matched_rows,
        "oracle_summary": oracle_summary,
        "oracle_rows": oracle_rows,
        "kv_sketch_diagnostic": {"n_cases": len(kv_probe_rows), "top1_accuracy": kv_acc, "rows": kv_probe_rows},
        "cal12_handoff_selection": cal12_handoff_selection,
        "aging_curve_rows": aging_curve_rows,
        "aging_handoff_rows": aging_handoff_rows,
        "aging_summary": aging_summary,
        "load_info": load_info,
        "env": env_info,
    }
    md = [
        f"# {shard_id}: Qwen Mechanism Discriminator, 3-Source Oracle & K+V Probe",
        "",
        f"- **3-Way Gate Verdict**: `{oracle_summary['gate_verdict']}`",
        f"- **Probe Top-1 Acc (K/V/KVmean/KVmax)**: `{kv_acc}`",
        f"- **Wall(s)**: `{wall_s:.2f}`",
        "",
    ]
    write_shard_outputs(out_dir, payload, "\n".join(md))
    return payload


def _run_h8q_p0_sparse_stride(cfg: dict[str, Any]) -> dict[str, Any]:
    shard_id = str(cfg.get("shard_id", "H8Q_p0_sparse_stride"))
    out_dir = Path(cfg["out_dir"])
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    t0 = time.perf_counter()

    env_info = discover_environment(
        qwen_override=cfg.get("qwen_model"),
        clip_override=cfg.get("clip_model"),
        out_override=cfg.get("results_root"),
    )
    if bool(cfg.get("skip_qwen", False)):
        return skipped_by_flag_result(shard_id, "qwen skipped by flag", out_dir, env_info)
    model_path = find_qwen_model(cfg.get("qwen_model"))
    if model_path is None:
        return skipped_shard_result(shard_id, "Qwen model not found", out_dir, env_info)

    val_all = load_multiref_bundle("multiref_holdout12")["cases"]
    val_cases = val_all[:2] if mode == "smoke" else val_all
    n_steps = 10 if mode == "smoke" else QWEN_TOTAL_STEPS
    prompt_keys = ("s1_prompt",) if mode == "smoke" else ("s1_prompt", "s2_prompt")
    try:
        cal_obj, cal_src = _load_frozen_cal("qwen", cfg, out_dir)
        cross_cfg_s1 = OnlineSelectorConfig.from_dict({**cal_obj["online_cross"], "anchor_step_stride": 1})
    except Exception:
        cal_src = "default_qwen_selector"
        cross_cfg_s1 = default_selector_config("qwen", mode="cross")
    if mode == "smoke":
        cross_cfg_s1 = OnlineSelectorConfig.from_dict(
            {**cross_cfg_s1.to_dict(), "probe_step": 2, "reuse_start_cross": 5, "within_anchor_step": 4, "anchor_step_stride": 1}
        )
    cross_cfg_s2 = OnlineSelectorConfig.from_dict({**cross_cfg_s1.to_dict(), "anchor_step_stride": 2})

    cap_calls = tuple(s * QWEN_BRANCHES + b for s in range(int(cross_cfg_s1.reuse_start_cross), n_steps) for b in range(QWEN_BRANCHES))
    lpips_m = OfflineLpipsMetric(enabled=True)
    clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))
    rows: list[dict[str, Any]] = []
    live_parity_checks: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir) as lease:
        dev = torch.device(lease.torch_device)
        pipe_q, load_info = load_qwen_pipeline(str(model_path), device=lease.torch_device)
        rt = PerRefQwenSCARuntime(pipe_q, height=512, width=512, cfg=4.0)
        warmup_qwen_runtime(rt, val_cases[0])

        for c in val_cases:
            imgs, hashes, _, _ = resize_case_images(c, resolution=512)
            k_refs = len(imgs)
            nat_sched = build_qwen_schedule("Native", k_refs, steps=n_steps)
            fe = QwenZeroDriftFrontendCache()
            _, bank_full, st_cap = rt.generate(
                imgs, str(c["p1_prompt"]), image_hashes=hashes, schedule=nat_sched,
                capture_cross_calls=cap_calls, capture_dtype="int8", packed_int8=True,
                frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True, populate_frontend_cache=True,
                seed=0, capture_sketch_step=int(cross_cfg_s1.probe_step), capture_sketch_layers=cross_cfg_s1.probe_layers,
            )
            sk0 = st_cap["sketch_bank"]
            assert bank_full is not None and sk0 is not None

            for pk in prompt_keys:
                pr = str(c[pk])
                nat_im, _, nat_st = rt.generate(imgs, pr, image_hashes=hashes, schedule=nat_sched, seed=1, uninstrumented=True)
                assert nat_im is not None
                nat_tot = float(nat_st["timings"]["total_request_s"])
                nat_ct = clip_m.text_image_sim(nat_im, pr) if clip_m.available else None
                nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None

                # Run live stride=1 to freeze exact OnlineDecision
                live_s1_im, _, live_s1_st = rt.generate(
                    imgs, pr, image_hashes=hashes, schedule=nat_sched, supply_mode="async_h2d_int8",
                    cross_bank=bank_full, packed_int8=True, frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                    online_observer=make_gpu_observer(cross_cfg_s1, [sk0], k_refs, dev), seed=1,
                )
                assert live_s1_im is not None
                dec_d = live_s1_st["online_decision"] or {}
                frozen_dec = OnlineDecision(
                    per_ref_scores={int(k): float(v) for k, v in (dec_d.get("per_ref_scores") or {}).items()},
                    sensitive_ref=int(dec_d.get("sensitive_ref", 0)),
                    heterogeneity_ratio=float(dec_d.get("heterogeneity_ratio", 1.0)),
                    reuse_refs=tuple(int(x) for x in dec_d.get("reuse_refs", [])),
                    fresh_refs=tuple(int(x) for x in dec_d.get("fresh_refs", [])),
                    fallback_mode=dec_d.get("fallback_mode", "full_fresh"),
                    selected_anchor_idx=int(dec_d.get("selected_anchor_idx", 0)),
                )
                base_sched = mutate_qwen_schedule_from_decision(nat_sched, frozen_dec, cross_cfg_s1)
                eff_start = (22 if (n_steps == QWEN_TOTAL_STEPS and frozen_dec.fallback_mode == "late25") else int(cross_cfg_s1.reuse_start_cross))

                # Live online observer parity check for anchor_step_stride=2
                _, _, live_s2_st = rt.generate(
                    imgs, pr, image_hashes=hashes, schedule=nat_sched, supply_mode="async_h2d_int8",
                    cross_bank=bank_full, packed_int8=True, frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                    online_observer=make_gpu_observer(cross_cfg_s2, [sk0], k_refs, dev), seed=1,
                )
                dec2_d = live_s2_st["online_decision"] or {}
                live_parity_checks.append(
                    {
                        "case_id": c["id"],
                        "prompt_key": pk,
                        "s1_reuse_refs": list(frozen_dec.reuse_refs),
                        "s2_reuse_refs": list(dec2_d.get("reuse_refs", [])),
                        "s1_fallback": frozen_dec.fallback_mode,
                        "s2_fallback": dec2_d.get("fallback_mode", "full_fresh"),
                        "exact_match": (list(frozen_dec.reuse_refs) == list(dec2_d.get("reuse_refs", [])) and frozen_dec.fallback_mode == dec2_d.get("fallback_mode", "full_fresh")),
                    }
                )

                full_needed_calls = set(base_sched.cross_calls_needed())
                base_ram_bytes = _subset_kv_bank_calls(bank_full, full_needed_calls).nbytes if full_needed_calls else 0
                stride1_lp: float | None = None

                for stride in (1, 2, 3):
                    sched_s = remap_schedule_cross_origins_strided(base_sched, start_step=eff_start, stride=stride)
                    assert sched_s.actions == base_sched.actions
                    needed_calls = set(sched_s.cross_calls_needed())
                    needed_steps = sorted({c_i // QWEN_BRANCHES for c_i in needed_calls})
                    pruned_bank = _subset_kv_bank_calls(bank_full, needed_calls)
                    ram_bytes = int(pruned_bank.nbytes)
                    im_s, _, st_s = rt.generate(
                        imgs, pr, image_hashes=hashes, schedule=sched_s, supply_mode="async_h2d_int8",
                        cross_bank=pruned_bank, packed_int8=True, frontend_cache=fe, use_c1_cache=True, use_c2_vit_cache=True,
                        seed=1,
                    )
                    assert im_s is not None
                    qm = compute_full_quality_metrics(
                        nat_im, im_s, prompt=pr, ref_images=imgs, lpips_metric=lpips_m, clip_metric=clip_m,
                        cached_native_clip_t=nat_ct, cached_native_ref_sims=nat_ci,
                    )
                    lp_val = None if qm["lpips"] is None else float(qm["lpips"])
                    if stride == 1:
                        stride1_lp = lp_val
                    d_lp = None if (lp_val is None or stride1_lp is None) else round(lp_val - stride1_lp, 5)
                    ram_red = 100.0 * (1.0 - ram_bytes / max(1, base_ram_bytes)) if base_ram_bytes > 0 else 0.0
                    rows.append(
                        {
                            "case_id": c["id"],
                            "prompt_key": pk,
                            "k_refs": k_refs,
                            "anchor_step_stride": stride,
                            "pool_stride_spatial_sketch": int(cross_cfg_s1.pool_stride),
                            "fallback_mode": frozen_dec.fallback_mode,
                            "reuse_refs": list(frozen_dec.reuse_refs),
                            "actions_identical_to_stride1": True,
                            "unique_stored_steps": len(needed_steps),
                            "unique_stored_calls": len(needed_calls),
                            "bank_host_ram_mib": round(ram_bytes / (1024.0**2), 2),
                            "bank_ram_reduction_pct": round(ram_red, 2),
                            "h2d_mib": round(float(st_s.get("h2d_bytes", 0)) / (1024.0**2), 2),
                            "h2d_note": "per_call_h2d_unchanged_without_cross_step_gpu_residency",
                            "mac_speedup": round(float(st_s["theoretical_macs_speedup"]), 4),
                            "e2e_speedup": round(nat_tot / max(1e-6, float(st_s["timings"]["total_request_s"])), 4),
                            "psnr": round(float(qm["psnr"]), 3),
                            "lpips": None if lp_val is None else round(lp_val, 4),
                            "delta_lpips_vs_stride1": d_lp,
                            "delta_clip_t": qm["delta_clip_t"],
                            "delta_mean_ref_clip_i": qm["delta_mean_ref_clip_i"],
                        }
                    )
                    clean_cuda(dev)
            bank_full.clear()
            sk0.clear()
            clean_cuda(dev)

    stride_summary: list[dict[str, Any]] = []
    for stride in (1, 2, 3):
        sub = [r for r in rows if int(r["anchor_step_stride"]) == stride]
        if not sub:
            continue
        lps = [float(r["lpips"]) for r in sub if r["lpips"] is not None]
        dlps = [float(r["delta_lpips_vs_stride1"]) for r in sub if r["delta_lpips_vs_stride1"] is not None]
        stride_summary.append(
            {
                "anchor_step_stride": stride,
                "n": len(sub),
                "mean_stored_steps": round(float(statistics.mean(r["unique_stored_steps"] for r in sub)), 2),
                "mean_bank_host_ram_mib": round(float(statistics.mean(r["bank_host_ram_mib"] for r in sub)), 2),
                "mean_bank_ram_reduction_pct": round(float(statistics.mean(r["bank_ram_reduction_pct"] for r in sub)), 2),
                "mean_h2d_mib": round(float(statistics.mean(r["h2d_mib"] for r in sub)), 2),
                "mean_mac_speedup": round(float(statistics.mean(r["mac_speedup"] for r in sub)), 4),
                "mean_e2e_speedup": round(float(statistics.mean(r["e2e_speedup"] for r in sub)), 4),
                "mean_lpips": round(float(statistics.mean(lps)), 4) if lps else None,
                "mean_delta_lpips_vs_stride1": round(float(statistics.mean(dlps)), 5) if dlps else None,
            }
        )
    match_rate = sum(1 for r in live_parity_checks if r["exact_match"]) / max(1, len(live_parity_checks))
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "model": "qwen-2509",
        "mode": mode,
        "gpu_idx": gpu_idx,
        "cal_source": cal_src,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "decision_exact_match_rate": round(match_rate, 4),
        "live_parity_checks": live_parity_checks,
        "stride_summary": stride_summary,
        "rows": rows,
        "load_info": load_info,
        "env": env_info,
    }
    md = [
        f"# {shard_id}: Qwen Temporal Sparse Anchor Storage (anchor_step_stride=1/2/3)",
        "",
        f"- **Decision Exact Match Rate (stride=2 live vs stride=1)**: `{match_rate:.4f}`",
        f"- **Wall(s)**: `{wall_s:.2f}`",
        "",
    ]
    write_shard_outputs(out_dir, payload, "\n".join(md))
    return payload


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    phase = str(cfg["phase"])
    model = str(cfg["model"])
    if model == "omnigen2" and phase == "p0_val_guard":
        return _run_h8o_p0_val_guard(cfg)
    if model == "omnigen2" and phase == "p0_mech_oracle":
        return _run_h8o_p0_mech_oracle(cfg)
    if model == "qwen" and phase == "p0_mech_oracle":
        return _run_h8q_p0_mech_oracle(cfg)
    if model == "qwen" and phase == "p0_sparse_stride":
        return _run_h8q_p0_sparse_stride(cfg)
    raise ValueError(f"Unsupported H8 shard model={model!r} phase={phase!r}")
