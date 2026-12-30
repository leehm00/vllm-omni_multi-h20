# SPDX-License-Identifier: Apache-2.0
"""H12 (v2.9): External Multi-Reference Baselines & Native-Resolution Evaluation Suite.

Covers:
- RefAdapt-DiT (`RefAdapt-Within` & `RefAdapt-Within+Cross`) on Qwen-2509 and Qwen-2509-Lightning-8Step
- ToPi (`ToPi` & matched-budget `Uniform-Downsample` control) on FLUX.2-klein-4B, Qwen-2509, and Qwen-Lightning-8Step
- CacheEdit (`CacheEdit` R1->R2 single-ref sanity + multi-ref local/scene-change) on Qwen-2509
- Qwen-Image-2.1 (`Qwen21-NoKV` vs `Qwen21-NativeKV` vs `Qwen21-CrossRoundPrefixKV` + swap-prefix probe)

All evaluations default to ``resolution_mode="native"`` with single-case streaming cleanup.
"""

from __future__ import annotations

import gc
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .cacheedit_baseline import CacheEditConfig, run_qwen_cacheedit_pair
from .common import (
    clean_cuda,
    load_multiref_bundle,
    load_waterfall_bundle,
    skipped_by_flag_result,
    skipped_shard_result,
    write_shard_outputs,
)
from .env_paths import (
    REPO_ROOT,
    GpuLease,
    discover_environment,
    find_clip_model,
    find_flux2_model,
    find_qwen_lightning_lora,
    find_qwen_model,
    utc_now,
    verify_zero_offload,
)
from .flux2_runtime import Flux2PreRopeStepBank, load_flux2_pipeline, run_flux2_request
from .h11_expanded_scan import (
    classify_val12_gate_status,
    compute_code_sha256s,
    compute_ratio_of_sums_e2e,
)
from .h8_p0_gates import _select_stratified_cal_cases
from .metrics import (
    OfflineClipImageMetric,
    OfflineLpipsMetric,
    cluster_bootstrap_ci,
    compute_full_quality_metrics,
    compute_image_metrics,
    rgb_sha256,
    summarize_psnr_mse,
)
from .native_resolution import resolve_case_images_for_mode
from .qwen21_runtime import (
    Qwen21PrefixKVBank,
    Qwen21Runtime,
    check_qwen21_runtime_support,
    load_qwen21_pipeline,
    run_qwen21_prompt_change_pair,
    run_qwen21_swap_prefix_probe,
)
from .qwen_runtime import (
    BRANCHES as QWEN_BRANCHES,
    QWEN_LIGHTNING8_BRANCHES,
    QWEN_LIGHTNING8_STEPS,
    TOTAL_STEPS as QWEN_TOTAL_STEPS,
    PerRefQwenSCARuntime,
    PreRopeQwenKVBank,
    build_qwen_schedule,
    load_qwen_lightning8_pipeline,
    load_qwen_pipeline,
)
from .refadapt_baseline import RefAdaptConfig, run_flux2_refadapt, run_qwen_refadapt
from .topi_baseline import (
    ToPiConfig,
    calibrate_flux2_topi_anchors,
    calibrate_qwen_topi_anchors,
    run_flux2_topi,
    run_qwen_topi,
)
from .v2_helpers import warmup_triton_kernels

VALID_H12_METHODS: tuple[str, ...] = ("refadapt", "topi", "cacheedit", "qwen21")
VALID_H12_MODELS: tuple[str, ...] = ("qwen", "qwen_lightning8", "flux2", "qwen21")

CANONICAL_H12_MODEL_LABELS: dict[str, str] = {
    "qwen": "Qwen-Image-Edit-2509",
    "qwen_lightning8": "Qwen-Image-Edit-2509-Lightning-8Step",
    "flux2": "FLUX.2-klein-4B",
    "qwen21": "Qwen-Image-2.1",
}

_CODE_HASH_PATHS: tuple[str, ...] = (
    "h20_suite/h12_multiref_baselines.py",
    "h20_suite/refadapt_baseline.py",
    "h20_suite/topi_baseline.py",
    "h20_suite/cacheedit_baseline.py",
    "h20_suite/qwen21_runtime.py",
    "h20_suite/native_resolution.py",
)

_CAL_SHARD_BY_PAIR: dict[tuple[str, str], str] = {
    ("refadapt", "qwen"): "H12Q_refadapt_cal",
    ("refadapt", "qwen_lightning8"): "H12QL_refadapt_cal",
    ("topi", "flux2"): "H12F_topi_cal",
    ("topi", "qwen"): "H12Q_topi_cal",
    ("topi", "qwen_lightning8"): "H12QL_topi_cal",
    ("cacheedit", "qwen"): "H12Q_cacheedit_cal",
}


# ---------------------------------------------------------------------------
# CLI / Filter Parsers
# ---------------------------------------------------------------------------


def parse_h12_methods(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    if raw is None:
        return VALID_H12_METHODS
    tokens: list[str] = []
    if isinstance(raw, str):
        tokens = [p.strip().lower() for p in raw.replace(" ", ",").split(",") if p.strip()]
    else:
        for item in raw:
            tokens.extend(p.strip().lower() for p in str(item).replace(" ", ",").split(",") if p.strip())
    if not tokens or "all" in tokens:
        return VALID_H12_METHODS
    aliases = {
        "refadapt": "refadapt",
        "refadapt-dit": "refadapt",
        "topi": "topi",
        "cacheedit": "cacheedit",
        "qwen21": "qwen21",
        "qwen-2.1": "qwen21",
        "qwen-image-2.1": "qwen21",
    }
    out_set: set[str] = set()
    for tok in tokens:
        if tok not in aliases:
            raise ValueError(f"Invalid H12 method {tok!r}; expected subset of {VALID_H12_METHODS}")
        out_set.add(aliases[tok])
    return tuple(m for m in VALID_H12_METHODS if m in out_set)


def parse_h12_models(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    if raw is None:
        return VALID_H12_MODELS
    tokens: list[str] = []
    if isinstance(raw, str):
        tokens = [p.strip().lower() for p in raw.replace(" ", ",").split(",") if p.strip()]
    else:
        for item in raw:
            tokens.extend(p.strip().lower() for p in str(item).replace(" ", ",").split(",") if p.strip())
    if not tokens or "all" in tokens:
        return VALID_H12_MODELS
    aliases = {
        "qwen": "qwen",
        "qwen2509": "qwen",
        "qwen-2509": "qwen",
        "ql": "qwen_lightning8",
        "lightning8": "qwen_lightning8",
        "qwen_lightning8": "qwen_lightning8",
        "qwen-lightning8": "qwen_lightning8",
        "flux2": "flux2",
        "flux": "flux2",
        "qwen21": "qwen21",
        "qwen-2.1": "qwen21",
        "qwen-image-2.1": "qwen21",
    }
    out_set: set[str] = set()
    for tok in tokens:
        if tok not in aliases:
            raise ValueError(f"Invalid H12 model {tok!r}; expected subset of {VALID_H12_MODELS}")
        out_set.add(aliases[tok])
    return tuple(m for m in VALID_H12_MODELS if m in out_set)


# ---------------------------------------------------------------------------
# Environment, Skip Handling, Warmup, and Frozen Calibration Helpers
# ---------------------------------------------------------------------------


def _resolve_resolution_mode(cfg: dict[str, Any]) -> str:
    mode = str(cfg.get("resolution_mode") or "native").strip().lower()
    if mode not in ("native", "512", "1024"):
        raise ValueError(f"Invalid resolution_mode {mode!r}; expected 'native', '512', or '1024'")
    return mode


def _env_from_cfg(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    return discover_environment(
        qwen_override=cfg.get("qwen_model"),
        qwen_lightning_lora_override=cfg.get("qwen_lightning_lora"),
        qwen21_override=cfg.get("qwen21_model"),
        flux2_override=cfg.get("flux2_model"),
        omnigen2_override=cfg.get("omnigen2_model"),
        clip_override=cfg.get("clip_model"),
        omnicontext_override=cfg.get("omnicontext_dir"),
        out_override=str(out_dir.parent),
    )


def _check_model_available(
    model: str,
    cfg: dict[str, Any],
    shard_id: str,
    out_dir: Path,
    env_info: dict[str, Any],
) -> tuple[Path | None, Path | None, dict[str, Any] | None]:
    if model == "qwen":
        if bool(cfg.get("skip_qwen", False)):
            return None, None, skipped_by_flag_result(shard_id, "qwen skipped by flag", out_dir, env_info)
        mp = find_qwen_model(cfg.get("qwen_model"))
        if mp is None:
            return None, None, skipped_shard_result(shard_id, "Missing offline Qwen-Image-Edit-2509 model weights", out_dir, env_info)
        return mp, None, None
    if model == "qwen_lightning8":
        if bool(cfg.get("skip_qwen", False)) or bool(cfg.get("skip_qwen_lightning", False)):
            return None, None, skipped_by_flag_result(shard_id, "qwen_lightning8 skipped by flag", out_dir, env_info)
        mp = find_qwen_model(cfg.get("qwen_model"))
        if mp is None:
            return None, None, skipped_shard_result(shard_id, "Missing offline Qwen-Image-Edit-2509 base weights", out_dir, env_info)
        lp = find_qwen_lightning_lora(cfg.get("qwen_lightning_lora"), qwen_model_path=mp, validate=True)
        if lp is None:
            return None, None, skipped_shard_result(shard_id, "Missing offline Qwen-Image-Edit-2509-Lightning-8Step LoRA", out_dir, env_info)
        return mp, lp, None
    if model == "flux2":
        if bool(cfg.get("skip_flux2", False)):
            return None, None, skipped_by_flag_result(shard_id, "flux2 skipped by flag", out_dir, env_info)
        mp = find_flux2_model(cfg.get("flux2_model"))
        if mp is None:
            return None, None, skipped_shard_result(shard_id, "Missing offline FLUX.2-klein-4B model weights", out_dir, env_info)
        return mp, None, None
    raise ValueError(f"Unsupported H12 model={model!r}")


def _load_model_runtime(
    model: str,
    model_path: Path,
    lora_path: Path | None,
    *,
    device: str,
) -> tuple[Any, dict[str, Any]]:
    if model == "qwen":
        pipe, load_info = load_qwen_pipeline(str(model_path), device=device)
        verify_zero_offload(pipe, components=("vae", "text_encoder", "transformer"))
        rt: Any = PerRefQwenSCARuntime(pipe, height=512, width=512, cfg=4.0)
        return rt, load_info
    if model == "qwen_lightning8":
        assert lora_path is not None
        pipe, load_info = load_qwen_lightning8_pipeline(str(model_path), str(lora_path), device=device)
        verify_zero_offload(pipe, components=("vae", "text_encoder", "transformer"))
        rt = PerRefQwenSCARuntime(pipe, height=512, width=512, cfg=1.0)
        return rt, load_info
    if model == "flux2":
        pipe, load_info = load_flux2_pipeline(str(model_path), device=device)
        verify_zero_offload(pipe, components=("vae", "text_encoder", "transformer"))
        return pipe, load_info
    raise ValueError(f"Unsupported H12 model={model!r}")


def _model_steps_and_branches(model: str) -> tuple[int, int]:
    if model == "qwen":
        return int(QWEN_TOTAL_STEPS), int(QWEN_BRANCHES)
    if model == "qwen_lightning8":
        return int(QWEN_LIGHTNING8_STEPS), int(QWEN_LIGHTNING8_BRANCHES)
    if model == "flux2":
        return 4, 1
    raise ValueError(f"Unsupported model={model!r}")


def _warmup_model_for_mode(
    model: str,
    rt: Any,
    sample_case: dict[str, Any],
    *,
    resolution_mode: str,
    dev: torch.device,
) -> None:
    multiple_of = 32 if model in ("qwen", "qwen_lightning8") else 16
    imgs, hashes, th, tw, _ = resolve_case_images_for_mode(
        sample_case, resolution_mode=resolution_mode, multiple_of=multiple_of
    )
    prompt = str(sample_case.get("p1_prompt") or sample_case.get("s1_prompt") or "Combine subjects cleanly.")
    n_steps, branches = _model_steps_and_branches(model)
    warmup_triton_kernels(dev)
    if model == "flux2":
        run_flux2_request(
            rt,
            images=imgs,
            image_hashes=hashes,
            prompt=prompt,
            height=th,
            width=tw,
            num_inference_steps=n_steps,
            seed=0,
            use_c1_cache=False,
            uninstrumented=True,
            preserve_native_ref_res=(resolution_mode == "native"),
        )
    else:
        sched = build_qwen_schedule("Native", len(imgs), steps=n_steps, branches=branches)
        rt.generate(
            imgs,
            prompt,
            image_hashes=hashes,
            schedule=sched,
            seed=0,
            negative_prompt="",
            use_c1_cache=False,
            use_c2_vit_cache=False,
            uninstrumented=True,
            height=th,
            width=tw,
            preserve_native_ref_res=(resolution_mode == "native"),
        )
    clean_cuda(dev)


def _frozen_cal_filename(method: str, model: str) -> str:
    return f"frozen_h12_{method}_{model}.json"


def _search_dirs_for_cal(cfg: dict[str, Any], out_dir: Path) -> list[Path]:
    dirs: list[Path] = [out_dir.parent.resolve()]
    if cfg.get("v2_run_dir"):
        dirs.append(Path(str(cfg["v2_run_dir"])).expanduser().resolve())
    if cfg.get("results_root"):
        dirs.append(Path(str(cfg["results_root"])).expanduser().resolve())
    dedup: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        if d not in seen:
            seen.add(d)
            dedup.append(d)
    return dedup


def _load_frozen_h12_cal(
    method: str,
    model: str,
    cfg: dict[str, Any],
    out_dir: Path,
    *,
    required: bool = True,
) -> tuple[dict[str, Any] | None, str | None]:
    fname = _frozen_cal_filename(method, model)
    cal_sid = _CAL_SHARD_BY_PAIR.get((method, model))
    searched: list[str] = []
    for d in _search_dirs_for_cal(cfg, out_dir):
        p = d / fname
        searched.append(str(p))
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8")), str(p)
        if cal_sid:
            p2 = d / cal_sid / "result.json"
            searched.append(str(p2))
            if p2.is_file():
                raw = json.loads(p2.read_text(encoding="utf-8"))
                cal = raw.get("calibration")
                if isinstance(cal, dict):
                    return cal, str(p2)
    if required:
        raise FileNotFoundError(
            f"Missing frozen H12 calibration '{fname}' for method={method!r}, model={model!r}. "
            f"Run Cal12 shard {cal_sid or '(inline cal)'} first. Searched: {searched}"
        )
    return None, None


def _save_frozen_h12_cal(method: str, model: str, out_dir: Path, payload: dict[str, Any]) -> Path:
    cal_path = out_dir.parent / _frozen_cal_filename(method, model)
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    cal_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return cal_path


def _close_model_runtime(rt: Any, dev: torch.device | None) -> None:
    try:
        if hasattr(rt, "pipe"):
            del rt.pipe
    except Exception:
        pass
    del rt
    clean_cuda(dev)


# ---------------------------------------------------------------------------
# Phase-0 Audit Row Construction & Contact Sheets
# ---------------------------------------------------------------------------


def _extract_invalid_reason(
    method: str,
    stats: dict[str, Any],
    mech_valid: bool,
) -> str:
    if mech_valid:
        return "ok"
    if method == "refadapt":
        ra = stats.get("refadapt_stats") or {}
        ra_reason = ra.get("mechanism_invalid_reason")
        if isinstance(ra_reason, str) and ra_reason and ra_reason != "ok":
            return ra_reason
        if int(ra.get("monotonicity_violations", 0) or 0) > 0:
            return "monotonicity_violation"
        if int(ra.get("cross_age_violations", 0) or 0) > 0:
            return "cross_age_violation"
        if int(ra.get("total_calls", 0) or 0) <= 0:
            return "zero_calls"
        return "refadapt_invalid"
    if method == "topi":
        ts = stats.get("topi_stats") or {}
        if not bool(ts.get("mechanism_valid", False)):
            return "topi_slice_or_probe_invalid"
        return "topi_invalid"
    if method == "cacheedit":
        ce = stats.get("cacheedit_stats") or {}
        if bool(ce.get("fallback_to_dense", False)):
            return "fallback_to_dense"
        return "cacheedit_invalid"
    if method == "qwen21":
        return str(stats.get("cross_prefix_reason") or stats.get("cross_prefix_hook_mode") or "qwen21_invalid")
    return "invalid"


def _build_phase0_row(
    *,
    case: dict[str, Any],
    eval_id: str,
    round_idx: int,
    seed: int,
    model: str,
    arm: str,
    method: str,
    split_label: str,
    resolution_mode: str,
    prompt: str,
    imgs: list[Image.Image],
    nat_im: Image.Image,
    nat_tot: float,
    nat_den: float,
    nat_ct: float | None,
    nat_ci: list[float] | None,
    cand_im: Image.Image,
    cand_st: dict[str, Any],
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    geometry_fallback: dict[str, Any] | None = None,
    sub_task: str | None = None,
) -> dict[str, Any]:
    qm = compute_full_quality_metrics(
        nat_im,
        cand_im,
        prompt=prompt,
        ref_images=imgs,
        lpips_metric=lpips_m,
        clip_metric=clip_m,
        cached_native_clip_t=nat_ct,
        cached_native_ref_sims=nat_ci,
    )
    timings = dict(cand_st.get("timings") or {})
    tot_s = float(timings.get("total_request_s", 0.0) or 0.0)
    den_s = float(timings.get("denoise_s", 0.0) or 0.0)
    mac_spd = float(cand_st.get("theoretical_macs_speedup", 1.0) or 1.0)
    e2e_spd = (float(nat_tot) / max(1e-6, tot_s)) if tot_s > 0.0 and nat_tot > 0.0 else 1.0

    mse_val = float(qm["mse"])
    row_mse_psnr = None if mse_val <= 0.0 else round(float(10.0 * math.log10(1.0 / mse_val)), 3)

    if method == "refadapt":
        mech_valid = bool((cand_st.get("refadapt_stats") or {}).get("mechanism_valid", False))
    elif method == "topi":
        mech_valid = bool((cand_st.get("topi_stats") or {}).get("mechanism_valid", False))
    elif method == "cacheedit":
        mech_valid = bool((cand_st.get("cacheedit_stats") or {}).get("mechanism_valid", False))
    elif method == "qwen21":
        mech_valid = bool(cand_st.get("mechanism_valid", True))
    else:
        mech_valid = True

    invalid_reason = _extract_invalid_reason(method, cand_st, mech_valid)
    geom = cand_st.get("geometry") or geometry_fallback or {"resolution_mode": resolution_mode}

    row: dict[str, Any] = {
        "case_id": str(case.get("id", eval_id)),
        "eval_id": str(eval_id),
        "category": str(case.get("task_type", "")),
        "k_refs": len(imgs),
        "round_idx": int(round_idx),
        "seed": int(seed),
        "split": str(split_label),
        "model": CANONICAL_H12_MODEL_LABELS.get(model, model),
        "model_key": model,
        "arm": str(arm),
        "method": str(method),
        "resolution_mode": str(resolution_mode),
        "geometry": geom,
        "mse": mse_val,
        "lpips": None if qm["lpips"] is None else round(float(qm["lpips"]), 4),
        "psnr": round(float(qm["psnr"]), 3),
        "mse_psnr": row_mse_psnr,
        "ssim": round(float(qm["ssim"]), 4),
        "exact_rgb_match": bool(qm["exact_rgb_match"]),
        "exact_match": bool(qm["exact_rgb_match"]),
        "clip_t_native": qm.get("clip_t_native"),
        "clip_t_cand": qm.get("clip_t_cand"),
        "mean_ref_clip_i_native": qm.get("mean_ref_clip_i_native"),
        "mean_ref_clip_i_cand": qm.get("mean_ref_clip_i_cand"),
        "min_ref_clip_i_native": qm.get("min_ref_clip_i_native"),
        "min_ref_clip_i_cand": qm.get("min_ref_clip_i_cand"),
        "clip_sim_to_native": qm.get("clip_sim_to_native"),
        "delta_clip_t": qm.get("delta_clip_t"),
        "delta_mean_ref_clip_i": qm.get("delta_mean_ref_clip_i"),
        "delta_min_ref_clip_i": qm.get("delta_min_ref_clip_i"),
        "mac_speedup": round(mac_spd, 4),
        "theoretical_macs_speedup": round(mac_spd, 4),
        "e2e_speedup": round(e2e_spd, 4),
        "total_request_s": round(tot_s, 4),
        "denoise_s": round(den_s, 4),
        "native_total_request_s": round(float(nat_tot), 4),
        "native_denoise_s": round(float(nat_den), 4),
        "timings": timings,
        "action_audit": dict(cand_st.get("action_audit") or {}),
        "mechanism_valid": mech_valid,
        "mechanism_invalid_reason": invalid_reason,
        "peak_vram_mib": round(float(cand_st.get("peak_vram_mib", 0.0) or 0.0), 1),
    }
    if sub_task is not None:
        row["sub_task"] = str(sub_task)
    if "refadapt_stats" in cand_st:
        row["refadapt_stats"] = dict(cand_st["refadapt_stats"])
    if "topi_stats" in cand_st:
        row["topi_stats"] = dict(cand_st["topi_stats"])
    if "cacheedit_stats" in cand_st:
        row["cacheedit_stats"] = dict(cand_st["cacheedit_stats"])
    return row


def _save_contact_sheets_for_rows(
    rows: list[dict[str, Any]],
    visual_index: dict[tuple[str, str], str],
    out_dir: Path,
    shard_id: str,
    *,
    thumb_size: int = 256,
) -> dict[str, str | None]:
    """Render PIL contact sheets comparing Native vs each candidate arm on worst/median/best LPIPS cases."""
    sheets_dir = out_dir / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    arm_names = list(dict.fromkeys(str(r["arm"]) for r in rows if str(r.get("arm")) != "Native"))
    out_paths: dict[str, str | None] = {}

    for arm in arm_names:
        cand_rows = [
            r
            for r in rows
            if str(r.get("arm")) == arm
            and r.get("lpips") is not None
            and visual_index.get((str(r["eval_id"]), "Native"))
            and visual_index.get((str(r["eval_id"]), arm))
        ]
        if not cand_rows:
            continue
        sorted_rows = sorted(cand_rows, key=lambda r: (float(r["lpips"]), str(r["eval_id"])))
        picks: list[tuple[str, dict[str, Any]]] = []
        if len(sorted_rows) == 1:
            picks = [("sample", sorted_rows[0])]
        elif len(sorted_rows) == 2:
            picks = [("best", sorted_rows[0]), ("worst", sorted_rows[1])]
        else:
            picks = [
                ("best", sorted_rows[0]),
                ("median", sorted_rows[len(sorted_rows) // 2]),
                ("worst", sorted_rows[-1]),
            ]

        pad = 10
        header_h = 30
        label_h = 22
        cols = 2
        sheet_w = pad + cols * (thumb_size + pad)
        sheet_h = header_h + len(picks) * (label_h + thumb_size + pad) + pad
        canvas = Image.new("RGB", (sheet_w, sheet_h), color=(246, 246, 248))
        draw = ImageDraw.Draw(canvas)
        draw.text((pad, 8), f"{shard_id} | Native (L) vs {arm} (R)", fill=(20, 20, 20), font=font)

        y = header_h
        for tag, r in picks:
            eid = str(r["eval_id"])
            nat_p = visual_index.get((eid, "Native"))
            cand_p = visual_index.get((eid, arm))
            if not (nat_p and cand_p and Path(nat_p).is_file() and Path(cand_p).is_file()):
                continue
            cap = f"[{tag}] {eid} | LPIPS={r.get('lpips')} | PSNR={r.get('psnr')} | E2E={r.get('e2e_speedup')}x"
            draw.text((pad, y), cap[:95], fill=(35, 35, 35), font=font)
            y += label_h
            with Image.open(nat_p) as im_n_raw, Image.open(cand_p) as im_c_raw:
                im_n = im_n_raw.convert("RGB").resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
                im_c = im_c_raw.convert("RGB").resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
            canvas.paste(im_n, (pad, y))
            canvas.paste(im_c, (pad + thumb_size + pad, y))
            y += thumb_size + pad

        safe_arm = arm.replace("/", "_").replace(" ", "_").replace("+", "_plus_")
        out_p = sheets_dir / f"{shard_id}__{safe_arm}.png"
        canvas.save(out_p)
        out_paths[arm] = str(out_p)
    return out_paths


# ---------------------------------------------------------------------------
# Native Reference Runner + Single-Case Cross Bank Capture
# ---------------------------------------------------------------------------


def _run_native_reference(
    model: str,
    rt: Any,
    *,
    imgs: list[Image.Image],
    hashes: list[str],
    prompt: str,
    target_h: int,
    target_w: int,
    seed: int,
    resolution_mode: str,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
) -> tuple[Image.Image, float, float, float | None, list[float] | None]:
    n_steps, branches = _model_steps_and_branches(model)
    if model == "flux2":
        res = run_flux2_request(
            rt,
            images=imgs,
            image_hashes=hashes,
            prompt=prompt,
            height=target_h,
            width=target_w,
            num_inference_steps=n_steps,
            seed=seed,
            use_c1_cache=False,
            uninstrumented=True,
            preserve_native_ref_res=(resolution_mode == "native"),
        )
        nat_im = res["image"]
        nat_tot = float(res["timings"]["total_request_s"])
        nat_den = float(res["timings"]["denoise_s"])
    else:
        sched = build_qwen_schedule("Native", len(imgs), steps=n_steps, branches=branches)
        nat_im, _, st = rt.generate(
            imgs,
            prompt,
            image_hashes=hashes,
            schedule=sched,
            seed=seed,
            negative_prompt="",
            use_c1_cache=False,
            use_c2_vit_cache=False,
            uninstrumented=True,
            height=target_h,
            width=target_w,
            preserve_native_ref_res=(resolution_mode == "native"),
        )
        assert nat_im is not None
        nat_tot = float(st["timings"]["total_request_s"])
        nat_den = float(st["timings"]["denoise_s"])
    nat_ct = clip_m.text_image_sim(nat_im, prompt) if clip_m.available else None
    nat_ci = clip_m.per_ref_subject_sims(nat_im, imgs) if clip_m.available else None
    clean_cuda(dev)
    return nat_im, nat_tot, nat_den, nat_ct, nat_ci


def _capture_r0_cross_bank_for_refadapt(
    model: str,
    rt: Any,
    *,
    imgs: list[Image.Image],
    hashes: list[str],
    prompt_r0: str,
    target_h: int,
    target_w: int,
    warmup_steps: int,
    resolution_mode: str,
) -> PreRopeQwenKVBank | Flux2PreRopeStepBank | None:
    """Single-case R0 bank capture covering post-warmup adaptive steps for RefAdapt-Within+Cross."""
    n_steps, branches = _model_steps_and_branches(model)
    post_steps = tuple(range(int(warmup_steps), n_steps))
    if not post_steps:
        return None
    if model == "flux2":
        res = run_flux2_request(
            rt,
            images=imgs,
            image_hashes=hashes,
            prompt=prompt_r0,
            height=target_h,
            width=target_w,
            num_inference_steps=n_steps,
            seed=0,
            use_c1_cache=False,
            capture_steps=post_steps,
            capture_dtype="int8",
            packed_int8=False,
            uninstrumented=False,
            preserve_native_ref_res=(resolution_mode == "native"),
        )
        bank: PreRopeQwenKVBank | Flux2PreRopeStepBank | None = res.get("capture_bank")
    else:
        cap_calls = tuple(s * branches + b for s in post_steps for b in range(branches))
        sched = build_qwen_schedule("Native", len(imgs), steps=n_steps, branches=branches)
        _, bank, _ = rt.generate(
            imgs,
            prompt_r0,
            image_hashes=hashes,
            schedule=sched,
            seed=0,
            negative_prompt="",
            capture_cross_calls=cap_calls,
            capture_dtype="int8",
            packed_int8=False,
            use_c1_cache=False,
            use_c2_vit_cache=False,
            uninstrumented=False,
            height=target_h,
            width=target_w,
            preserve_native_ref_res=(resolution_mode == "native"),
        )
    if bank is None or not getattr(bank, "entries", None):
        raise RuntimeError(
            f"_capture_r0_cross_bank_for_refadapt captured an empty cross bank for model={model!r} "
            f"(post_steps={post_steps})"
        )
    return bank


# ---------------------------------------------------------------------------
# RefAdapt-DiT Calibration & Evaluation
# ---------------------------------------------------------------------------


def _default_refadapt_grid(model: str) -> tuple[int, int, int, tuple[float, ...]]:
    if model == "qwen_lightning8":
        return 2, 3, 1, (0.03, 0.05, 0.08, 0.12)
    if model == "flux2":
        return 1, 2, 0, (0.03, 0.05, 0.08, 0.12)
    return 4, 6, 2, (0.02, 0.05, 0.08, 0.12)


def _calibrate_refadapt_cal12(
    model: str,
    rt: Any,
    cal_cases: list[dict[str, Any]],
    *,
    mode: str,
    resolution_mode: str,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> dict[str, Any]:
    sub_cases = cal_cases[:2] if mode == "smoke" else _select_stratified_cal_cases(cal_cases, mode=mode, n_formal=4)
    warmup_steps, max_age, switch_age, thetas = _default_refadapt_grid(model)
    multiple_of = 32 if model in ("qwen", "qwen_lightning8") else 16
    n_steps, _ = _model_steps_and_branches(model)

    native_cache: dict[str, tuple[list[Image.Image], list[str], int, int, str, Image.Image, float]] = {}
    for c in sub_cases:
        imgs, hashes, th, tw, _ = resolve_case_images_for_mode(c, resolution_mode=resolution_mode, multiple_of=multiple_of)
        prompt = str(c.get("s1_prompt") or c.get("p1_prompt") or "")
        nat_im, nat_tot, _, _, _ = _run_native_reference(
            model,
            rt,
            imgs=imgs,
            hashes=hashes,
            prompt=prompt,
            target_h=th,
            target_w=tw,
            seed=1,
            resolution_mode=resolution_mode,
            clip_m=OfflineClipImageMetric(None),
            dev=dev,
        )
        native_cache[str(c["id"])] = (imgs, hashes, th, tw, prompt, nat_im, nat_tot)

    grid_rows: list[dict[str, Any]] = []
    for theta in thetas:
        cfg_within = RefAdaptConfig(
            theta=float(theta),
            warmup_steps=warmup_steps,
            max_cache_age=max_age,
            head_agg="max",
            enable_cross_hybrid=False,
            cross_switch_age=switch_age,
            store_on_cpu=False,
        )
        lps: list[float] = []
        macs: list[float] = []
        e2es: list[float] = []
        reused_fracs: list[float] = []
        valid_flags: list[bool] = []
        for c in sub_cases:
            cid = str(c["id"])
            imgs, hashes, th, tw, prompt, nat_im, nat_tot = native_cache[cid]
            if model == "flux2":
                res = run_flux2_refadapt(
                    rt,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=prompt,
                    seed=1,
                    cfg_spec=cfg_within,
                    num_inference_steps=n_steps,
                    resolution_mode=resolution_mode,
                )
                cand_im = res["image"]
                cand_st = res
            else:
                cand_im, _, cand_st = run_qwen_refadapt(
                    rt,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=prompt,
                    seed=1,
                    cfg_spec=cfg_within,
                    resolution_mode=resolution_mode,
                    steps=n_steps,
                )
            lp = lpips_m(nat_im, cand_im)
            if lp is not None:
                lps.append(float(lp))
            macs.append(float(cand_st.get("theoretical_macs_speedup", 1.0)))
            tot_s = float((cand_st.get("timings") or {}).get("total_request_s", 1.0))
            e2es.append(nat_tot / max(1e-6, tot_s))
            ra = cand_st.get("refadapt_stats") or {}
            reused_fracs.append(float(ra.get("reused_layer_frac", 0.0)))
            valid_flags.append(bool(ra.get("mechanism_valid", False)))
            clean_cuda(dev)

        mean_lp = float(statistics.mean(lps)) if lps else 1.0
        mean_mac = float(statistics.mean(macs)) if macs else 1.0
        mean_e2e = float(statistics.mean(e2es)) if e2es else 1.0
        grid_rows.append(
            {
                "theta": float(theta),
                "mean_lpips": round(mean_lp, 4),
                "mean_mac_speedup": round(mean_mac, 4),
                "mean_e2e_speedup": round(mean_e2e, 4),
                "mean_reused_layer_frac": round(float(statistics.mean(reused_fracs)), 4),
                "mechanism_valid": bool(all(valid_flags)),
                "config": cfg_within.to_dict(),
            }
        )

    valid_rows = [r for r in grid_rows if r["mechanism_valid"]] or grid_rows
    safe_pool = [r for r in valid_rows if r["mean_lpips"] <= 0.040]
    fast_pool = [r for r in valid_rows if r["mean_lpips"] <= 0.050]
    chosen = (
        max(safe_pool, key=lambda r: (r["mean_mac_speedup"], -r["mean_lpips"]))
        if safe_pool
        else (
            max(fast_pool, key=lambda r: (r["mean_mac_speedup"], -r["mean_lpips"]))
            if fast_pool
            else min(valid_rows, key=lambda r: (r["mean_lpips"], -r["mean_mac_speedup"]))
        )
    )
    chosen_cfg = dict(chosen["config"])
    cross_cfg = {**chosen_cfg, "enable_cross_hybrid": True}
    return {
        "method": "refadapt",
        "model": model,
        "resolution_mode": resolution_mode,
        "cal_cases": [str(c["id"]) for c in sub_cases],
        "theta_grid": grid_rows,
        "selected_theta": float(chosen["theta"]),
        "within_config": chosen_cfg,
        "within_cross_config": cross_cfg,
        "selected_metrics": chosen,
        "calibrated_at": utc_now(),
    }


def _evaluate_refadapt_cases(
    model: str,
    rt: Any,
    cases: list[dict[str, Any]],
    *,
    cal_obj: dict[str, Any],
    split_label: str,
    resolution_mode: str,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
    vis_dir: Path | None = None,
    visual_index: dict[tuple[str, str], str] | None = None,
) -> list[dict[str, Any]]:
    cfg_within = RefAdaptConfig(**{k: v for k, v in cal_obj["within_config"].items() if k != "cross_safe_refs"})
    cfg_cross = RefAdaptConfig(**{k: v for k, v in cal_obj["within_cross_config"].items() if k != "cross_safe_refs"})
    if cal_obj["within_config"].get("cross_safe_refs") is not None:
        cfg_within.cross_safe_refs = tuple(int(x) for x in cal_obj["within_config"]["cross_safe_refs"])
    if cal_obj["within_cross_config"].get("cross_safe_refs") is not None:
        cfg_cross.cross_safe_refs = tuple(int(x) for x in cal_obj["within_cross_config"]["cross_safe_refs"])

    multiple_of = 32 if model in ("qwen", "qwen_lightning8") else 16
    n_steps, _ = _model_steps_and_branches(model)
    rows: list[dict[str, Any]] = []

    for c in cases:
        cid = str(c["id"])
        imgs, hashes, th, tw, geom_meta = resolve_case_images_for_mode(
            c, resolution_mode=resolution_mode, multiple_of=multiple_of
        )
        prompt_r0 = str(c.get("p1_prompt") or "")
        prompt_r1 = str(c.get("s1_prompt") or prompt_r0)
        prompt_r2 = str(c.get("s2_prompt") or prompt_r1)
        round_prompts = [(1, prompt_r1, 1), (2, prompt_r2, 2)]

        # Single-case streaming R0 bank capture -> evaluate both Within & Within+Cross -> clear in finally
        bank = None
        try:
            bank = _capture_r0_cross_bank_for_refadapt(
                model,
                rt,
                imgs=imgs,
                hashes=hashes,
                prompt_r0=prompt_r0,
                target_h=th,
                target_w=tw,
                warmup_steps=cfg_cross.warmup_steps,
                resolution_mode=resolution_mode,
            )
            clean_cuda(dev)

            for r_idx, prompt, seed in round_prompts:
                eval_id = f"{cid}_r{r_idx}"
                nat_im, nat_tot, nat_den, nat_ct, nat_ci = _run_native_reference(
                    model,
                    rt,
                    imgs=imgs,
                    hashes=hashes,
                    prompt=prompt,
                    target_h=th,
                    target_w=tw,
                    seed=seed,
                    resolution_mode=resolution_mode,
                    clip_m=clip_m,
                    dev=dev,
                )
                if vis_dir is not None and visual_index is not None:
                    vis_dir.mkdir(parents=True, exist_ok=True)
                    nat_p = vis_dir / f"{eval_id}__Native.png"
                    nat_im.save(nat_p)
                    visual_index[(eval_id, "Native")] = str(nat_p)

                for arm_name, ra_cfg, use_bank in (
                    ("RefAdapt-Within", cfg_within, None),
                    ("RefAdapt-Within+Cross", cfg_cross, bank),
                ):
                    if model == "flux2":
                        cand_st = run_flux2_refadapt(
                            rt,
                            images=imgs,
                            image_hashes=hashes,
                            prompt=prompt,
                            seed=seed,
                            cfg_spec=ra_cfg,
                            num_inference_steps=n_steps,
                            resolution_mode=resolution_mode,
                            cross_ref_bank=use_bank,
                        )
                        cand_im = cand_st["image"]
                    else:
                        cand_im, _, cand_st = run_qwen_refadapt(
                            rt,
                            images=imgs,
                            image_hashes=hashes,
                            prompt=prompt,
                            seed=seed,
                            cfg_spec=ra_cfg,
                            resolution_mode=resolution_mode,
                            cross_ref_bank=use_bank,
                            steps=n_steps,
                        )
                    if vis_dir is not None and visual_index is not None:
                        cand_p = vis_dir / f"{eval_id}__{arm_name.replace('+', '_plus_')}.png"
                        cand_im.save(cand_p)
                        visual_index[(eval_id, arm_name)] = str(cand_p)

                    rows.append(
                        _build_phase0_row(
                            case=c,
                            eval_id=eval_id,
                            round_idx=r_idx,
                            seed=seed,
                            model=model,
                            arm=arm_name,
                            method="refadapt",
                            split_label=split_label,
                            resolution_mode=resolution_mode,
                            prompt=prompt,
                            imgs=imgs,
                            nat_im=nat_im,
                            nat_tot=nat_tot,
                            nat_den=nat_den,
                            nat_ct=nat_ct,
                            nat_ci=nat_ci,
                            cand_im=cand_im,
                            cand_st=cand_st,
                            lpips_m=lpips_m,
                            clip_m=clip_m,
                            geometry_fallback=geom_meta,
                        )
                    )
                    clean_cuda(dev)
        finally:
            if bank is not None and hasattr(bank, "clear"):
                bank.clear()
            del bank
            clean_cuda(dev)
    return rows


# ---------------------------------------------------------------------------
# ToPi + Uniform-Downsample Calibration & Evaluation
# ---------------------------------------------------------------------------


def _calibrate_topi_cal12(
    model: str,
    rt: Any,
    cal_cases: list[dict[str, Any]],
    *,
    mode: str,
    resolution_mode: str,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> dict[str, Any]:
    sub_cases = cal_cases[:2] if mode == "smoke" else _select_stratified_cal_cases(cal_cases, mode=mode, n_formal=4)
    cal_inputs = [{**c, "prompt": str(c.get("p1_prompt") or c.get("s1_prompt") or "")} for c in sub_cases]
    n_steps, _ = _model_steps_and_branches(model)
    num_anchors = 4 if model == "flux2" else 6

    if model == "flux2":
        anchor_info = calibrate_flux2_topi_anchors(
            rt,
            cal_inputs,
            num_anchor_layers=num_anchors,
            resolution_mode=resolution_mode,
            num_inference_steps=n_steps,
            seed=0,
            probe_step=0,
        )
    else:
        anchor_info = calibrate_qwen_topi_anchors(
            rt,
            cal_inputs,
            num_anchor_layers=num_anchors,
            resolution_mode=resolution_mode,
            seed=0,
            steps=n_steps,
            probe_step=0,
        )
    anchor_layers = tuple(int(l) for l in anchor_info["anchor_layers"])
    clean_cuda(dev)

    multiple_of = 32 if model in ("qwen", "qwen_lightning8") else 16
    native_cache: dict[str, tuple[list[Image.Image], list[str], int, int, str, Image.Image, float]] = {}
    for c in sub_cases:
        imgs, hashes, th, tw, _ = resolve_case_images_for_mode(c, resolution_mode=resolution_mode, multiple_of=multiple_of)
        prompt = str(c.get("s1_prompt") or c.get("p1_prompt") or "")
        nat_im, nat_tot, _, _, _ = _run_native_reference(
            model,
            rt,
            imgs=imgs,
            hashes=hashes,
            prompt=prompt,
            target_h=th,
            target_w=tw,
            seed=1,
            resolution_mode=resolution_mode,
            clip_m=OfflineClipImageMetric(None),
            dev=dev,
        )
        native_cache[str(c["id"])] = (imgs, hashes, th, tw, prompt, nat_im, nat_tot)

    keep_ratios = (0.50, 0.75) if mode == "smoke" else (0.35, 0.50, 0.75)
    grid_rows: list[dict[str, Any]] = []
    for kr in keep_ratios:
        tcfg = ToPiConfig(
            keep_ratio=float(kr),
            prune_start_step=1,
            anchor_layers=anchor_layers,
            num_anchor_layers=num_anchors,
            score_mode="topi_attn_vnorm",
            min_keep_per_ref_frac=0.0,
        )
        lps: list[float] = []
        macs: list[float] = []
        e2es: list[float] = []
        valids: list[bool] = []
        for c in sub_cases:
            imgs, hashes, _, _, prompt, nat_im, nat_tot = native_cache[str(c["id"])]
            if model == "flux2":
                cand_st = run_flux2_topi(
                    rt,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=prompt,
                    seed=1,
                    cfg_spec=tcfg,
                    num_inference_steps=n_steps,
                    resolution_mode=resolution_mode,
                )
                cand_im = cand_st["image"]
            else:
                cand_im, cand_st = run_qwen_topi(
                    rt,
                    images=imgs,
                    image_hashes=hashes,
                    prompt=prompt,
                    seed=1,
                    cfg_spec=tcfg,
                    resolution_mode=resolution_mode,
                    steps=n_steps,
                )
            lp = lpips_m(nat_im, cand_im)
            if lp is not None:
                lps.append(float(lp))
            macs.append(float(cand_st.get("theoretical_macs_speedup", 1.0)))
            tot_s = float((cand_st.get("timings") or {}).get("total_request_s", 1.0))
            e2es.append(nat_tot / max(1e-6, tot_s))
            valids.append(bool((cand_st.get("topi_stats") or {}).get("mechanism_valid", False)))
            clean_cuda(dev)

        grid_rows.append(
            {
                "keep_ratio": float(kr),
                "mean_lpips": round(float(statistics.mean(lps)) if lps else 1.0, 4),
                "mean_mac_speedup": round(float(statistics.mean(macs)) if macs else 1.0, 4),
                "mean_e2e_speedup": round(float(statistics.mean(e2es)) if e2es else 1.0, 4),
                "mechanism_valid": bool(all(valids)),
                "config": tcfg.to_dict(),
            }
        )

    valid_rows = [r for r in grid_rows if r["mechanism_valid"]] or grid_rows
    safe_pool = [r for r in valid_rows if r["mean_lpips"] <= 0.040]
    fast_pool = [r for r in valid_rows if r["mean_lpips"] <= 0.050]
    chosen = (
        max(safe_pool, key=lambda r: (r["mean_mac_speedup"], -r["mean_lpips"]))
        if safe_pool
        else (
            max(fast_pool, key=lambda r: (r["mean_mac_speedup"], -r["mean_lpips"]))
            if fast_pool
            else min(valid_rows, key=lambda r: (r["mean_lpips"], -r["mean_mac_speedup"]))
        )
    )
    topi_cfg = dict(chosen["config"])
    uniform_cfg = {**topi_cfg, "score_mode": "uniform_downsample"}
    return {
        "method": "topi",
        "model": model,
        "resolution_mode": resolution_mode,
        "cal_cases": [str(c["id"]) for c in sub_cases],
        "anchor_calibration": anchor_info,
        "keep_ratio_grid": grid_rows,
        "selected_keep_ratio": float(chosen["keep_ratio"]),
        "topi_config": topi_cfg,
        "uniform_config": uniform_cfg,
        "selected_metrics": chosen,
        "calibrated_at": utc_now(),
    }


def _evaluate_topi_cases(
    model: str,
    rt: Any,
    cases: list[dict[str, Any]],
    *,
    cal_obj: dict[str, Any],
    split_label: str,
    resolution_mode: str,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
    vis_dir: Path | None = None,
    visual_index: dict[tuple[str, str], str] | None = None,
) -> list[dict[str, Any]]:
    t_dict = dict(cal_obj["topi_config"])
    u_dict = dict(cal_obj["uniform_config"])
    t_dict["anchor_layers"] = tuple(int(x) for x in t_dict.get("anchor_layers") or ())
    u_dict["anchor_layers"] = tuple(int(x) for x in u_dict.get("anchor_layers") or ())
    cfg_topi = ToPiConfig(**t_dict)
    cfg_unif = ToPiConfig(**u_dict)

    multiple_of = 32 if model in ("qwen", "qwen_lightning8") else 16
    n_steps, _ = _model_steps_and_branches(model)
    rows: list[dict[str, Any]] = []

    for c in cases:
        cid = str(c["id"])
        imgs, hashes, th, tw, geom_meta = resolve_case_images_for_mode(
            c, resolution_mode=resolution_mode, multiple_of=multiple_of
        )
        prompt_r1 = str(c.get("s1_prompt") or c.get("p1_prompt") or "")
        prompt_r2 = str(c.get("s2_prompt") or prompt_r1)
        for r_idx, prompt, seed in ((1, prompt_r1, 1), (2, prompt_r2, 2)):
            eval_id = f"{cid}_r{r_idx}"
            nat_im, nat_tot, nat_den, nat_ct, nat_ci = _run_native_reference(
                model,
                rt,
                imgs=imgs,
                hashes=hashes,
                prompt=prompt,
                target_h=th,
                target_w=tw,
                seed=seed,
                resolution_mode=resolution_mode,
                clip_m=clip_m,
                dev=dev,
            )
            if vis_dir is not None and visual_index is not None:
                vis_dir.mkdir(parents=True, exist_ok=True)
                nat_p = vis_dir / f"{eval_id}__Native.png"
                nat_im.save(nat_p)
                visual_index[(eval_id, "Native")] = str(nat_p)

            for arm_name, t_cfg in (("ToPi", cfg_topi), ("Uniform-Downsample", cfg_unif)):
                if model == "flux2":
                    cand_st = run_flux2_topi(
                        rt,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=prompt,
                        seed=seed,
                        cfg_spec=t_cfg,
                        num_inference_steps=n_steps,
                        resolution_mode=resolution_mode,
                    )
                    cand_im = cand_st["image"]
                else:
                    cand_im, cand_st = run_qwen_topi(
                        rt,
                        images=imgs,
                        image_hashes=hashes,
                        prompt=prompt,
                        seed=seed,
                        cfg_spec=t_cfg,
                        resolution_mode=resolution_mode,
                        steps=n_steps,
                    )
                if vis_dir is not None and visual_index is not None:
                    cand_p = vis_dir / f"{eval_id}__{arm_name}.png"
                    cand_im.save(cand_p)
                    visual_index[(eval_id, arm_name)] = str(cand_p)

                rows.append(
                    _build_phase0_row(
                        case=c,
                        eval_id=eval_id,
                        round_idx=r_idx,
                        seed=seed,
                        model=model,
                        arm=arm_name,
                        method="topi",
                        split_label=split_label,
                        resolution_mode=resolution_mode,
                        prompt=prompt,
                        imgs=imgs,
                        nat_im=nat_im,
                        nat_tot=nat_tot,
                        nat_den=nat_den,
                        nat_ct=nat_ct,
                        nat_ci=nat_ci,
                        cand_im=cand_im,
                        cand_st=cand_st,
                        lpips_m=lpips_m,
                        clip_m=clip_m,
                        geometry_fallback=geom_meta,
                    )
                )
                clean_cuda(dev)
    return rows


# ---------------------------------------------------------------------------
# CacheEdit Calibration & Evaluation
# ---------------------------------------------------------------------------


def _calibrate_cacheedit_cal12(
    rt: PerRefQwenSCARuntime,
    cal_cases: list[dict[str, Any]],
    *,
    mode: str,
    resolution_mode: str,
    lpips_m: OfflineLpipsMetric,
    dev: torch.device,
) -> dict[str, Any]:
    sub_cases = cal_cases[:2] if mode == "smoke" else _select_stratified_cal_cases(cal_cases, mode=mode, n_formal=4)
    taus = (0.95, 0.97) if mode == "smoke" else (0.95, 0.97, 0.985)
    grid_rows: list[dict[str, Any]] = []

    for tau in taus:
        ce_cfg = CacheEditConfig(
            tau=float(tau),
            dilation_iters=1,
            use_bbox_alignment=True,
            full_fallback_ratio=0.95,
            acache_storage="cpu_pinned",
            capture_step_stride=1,
        )
        lps: list[float] = []
        macs: list[float] = []
        e2es: list[float] = []
        replays: list[float] = []
        valids: list[bool] = []
        for c in sub_cases:
            imgs, hashes, _, _, _ = resolve_case_images_for_mode(
                c, resolution_mode=resolution_mode, multiple_of=32
            )
            p_r1 = str(c.get("p1_prompt") or "")
            p_r2 = str(c.get("s1_prompt") or p_r1)
            pair = run_qwen_cacheedit_pair(
                rt,
                images=imgs,
                image_hashes=hashes,
                prompt_r1=p_r1,
                prompt_r2=p_r2,
                seed=1,
                cfg_spec=ce_cfg,
                resolution_mode=resolution_mode,
                steps=QWEN_TOTAL_STEPS,
                include_dense_r2=True,
            )
            r2_im = pair["r2_image"]
            r2_dense = pair["r2_dense_image"]
            assert r2_im is not None and r2_dense is not None
            lp = lpips_m(r2_dense, r2_im)
            if lp is not None:
                lps.append(float(lp))
            macs.append(float(pair.get("theoretical_macs_speedup", 1.0)))
            tm = pair.get("timings") or {}
            nat_t = float(tm.get("r2_dense_total_request_s", 1.0) or 1.0)
            cand_t = float(tm.get("total_request_s", 1.0) or 1.0)
            e2es.append(nat_t / max(1e-6, cand_t))
            ces = pair.get("cacheedit_stats") or {}
            if ces.get("static_replay_ratio") is not None:
                replays.append(float(ces["static_replay_ratio"]))
            valids.append(bool(ces.get("mechanism_valid", False)))
            clean_cuda(dev)

        grid_rows.append(
            {
                "tau": float(tau),
                "mean_lpips": round(float(statistics.mean(lps)) if lps else 1.0, 4),
                "mean_mac_speedup": round(float(statistics.mean(macs)) if macs else 1.0, 4),
                "mean_e2e_speedup": round(float(statistics.mean(e2es)) if e2es else 1.0, 4),
                "mean_static_replay_ratio": round(float(statistics.mean(replays)) if replays else 0.0, 4),
                "mechanism_valid": bool(all(valids)),
                "config": ce_cfg.to_dict(),
            }
        )

    active = [r for r in grid_rows if r["mechanism_valid"] and r["mean_static_replay_ratio"] > 0.0] or grid_rows
    safe_pool = [r for r in active if r["mean_lpips"] <= 0.050]
    chosen = (
        max(safe_pool, key=lambda r: (r["mean_mac_speedup"], -r["mean_lpips"]))
        if safe_pool
        else min(active, key=lambda r: (r["mean_lpips"], -r["mean_mac_speedup"]))
    )
    return {
        "method": "cacheedit",
        "model": "qwen",
        "resolution_mode": resolution_mode,
        "cal_cases": [str(c["id"]) for c in sub_cases],
        "tau_grid": grid_rows,
        "selected_tau": float(chosen["tau"]),
        "cacheedit_config": dict(chosen["config"]),
        "selected_metrics": chosen,
        "calibrated_at": utc_now(),
    }


def _evaluate_cacheedit_cases(
    rt: PerRefQwenSCARuntime,
    cases: list[dict[str, Any]],
    *,
    cal_obj: dict[str, Any],
    split_label: str,
    resolution_mode: str,
    lpips_m: OfflineLpipsMetric,
    clip_m: OfflineClipImageMetric,
    dev: torch.device,
    vis_dir: Path | None = None,
    visual_index: dict[tuple[str, str], str] | None = None,
    include_single_ref_sanity: bool = True,
) -> list[dict[str, Any]]:
    ce_cfg = CacheEditConfig(**dict(cal_obj["cacheedit_config"]))
    rows: list[dict[str, Any]] = []

    for c in cases:
        cid = str(c["id"])
        imgs, hashes, _, _, geom_meta = resolve_case_images_for_mode(
            c, resolution_mode=resolution_mode, multiple_of=32
        )
        p1 = str(c.get("p1_prompt") or "")
        s1 = str(c.get("s1_prompt") or p1)
        s2 = str(c.get("s2_prompt") or s1)

        tasks: list[tuple[str, int, int, list[Image.Image], list[str], str, str, str]] = []
        if include_single_ref_sanity and imgs:
            tasks.append(("single_ref_r1_r2", 1, 1, [imgs[0]], [hashes[0]], f"{cid}_ce_single", p1, s1))
        tasks.append(("multiref_local", 1, 1, imgs, hashes, f"{cid}_r1", p1, s1))
        tasks.append(("multiref_scene_change", 2, 2, imgs, hashes, f"{cid}_r2", p1, s2))

        for sub_task, r_idx, seed, use_imgs, use_hashes, eval_id, pr1, pr2 in tasks:
            pair = run_qwen_cacheedit_pair(
                rt,
                images=use_imgs,
                image_hashes=use_hashes,
                prompt_r1=pr1,
                prompt_r2=pr2,
                seed=seed,
                cfg_spec=ce_cfg,
                resolution_mode=resolution_mode,
                steps=QWEN_TOTAL_STEPS,
                include_dense_r2=True,
            )
            cand_im = pair["r2_image"]
            nat_im = pair["r2_dense_image"]
            assert cand_im is not None and nat_im is not None
            tm = dict(pair.get("timings") or {})
            nat_tot = float(tm.get("r2_dense_total_request_s", 1.0) or 1.0)
            nat_den = float(tm.get("r2_dense_denoise_s", 1.0) or 1.0)
            nat_ct = clip_m.text_image_sim(nat_im, pr2) if clip_m.available else None
            nat_ci = clip_m.per_ref_subject_sims(nat_im, use_imgs) if clip_m.available else None

            if vis_dir is not None and visual_index is not None:
                vis_dir.mkdir(parents=True, exist_ok=True)
                nat_p = vis_dir / f"{eval_id}__Native.png"
                cand_p = vis_dir / f"{eval_id}__CacheEdit.png"
                nat_im.save(nat_p)
                cand_im.save(cand_p)
                visual_index[(eval_id, "Native")] = str(nat_p)
                visual_index[(eval_id, "CacheEdit")] = str(cand_p)

            rows.append(
                _build_phase0_row(
                    case=c,
                    eval_id=eval_id,
                    round_idx=r_idx,
                    seed=seed,
                    model="qwen",
                    arm="CacheEdit",
                    method="cacheedit",
                    split_label=split_label,
                    resolution_mode=resolution_mode,
                    prompt=pr2,
                    imgs=use_imgs,
                    nat_im=nat_im,
                    nat_tot=nat_tot,
                    nat_den=nat_den,
                    nat_ct=nat_ct,
                    nat_ci=nat_ci,
                    cand_im=cand_im,
                    cand_st=pair,
                    lpips_m=lpips_m,
                    clip_m=clip_m,
                    geometry_fallback=geom_meta,
                    sub_task=sub_task,
                )
            )
            clean_cuda(dev)
    return rows


# ---------------------------------------------------------------------------
# Shard Runners: Smoke, Cal12, Val12 / Final36, Qwen21
# ---------------------------------------------------------------------------


def _run_h12_smoke(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    shard_id = str(cfg.get("shard_id") or "H12_smoke")
    out_dir = Path(str(cfg["out_dir"]))
    gpu_idx = int(cfg["gpu_idx"])
    resolution_mode = _resolve_resolution_mode(cfg)
    omnicontext_dir = cfg.get("omnicontext_dir")
    methods = set(parse_h12_methods(cfg.get("h12_methods")))
    models = set(parse_h12_models(cfg.get("h12_models")))
    env_info = _env_from_cfg(cfg, out_dir)

    cal_bundle = load_multiref_bundle(
        "multiref_cal12", resolution_mode=resolution_mode, omnicontext_dir=omnicontext_dir
    )
    smoke_case = cal_bundle["cases"][0]
    rows: list[dict[str, Any]] = []
    sub_checks: dict[str, Any] = {}
    visual_index: dict[tuple[str, str], str] = {}
    vis_dir = out_dir / "visual_samples"

    with GpuLease(gpu_idx, out_dir=out_dir) as lease:
        dev = torch.device(lease.torch_device)
        lpips_m = OfflineLpipsMetric(enabled=True)
        clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))

        # 1. Qwen smoke: RefAdapt (Within + Within+Cross), ToPi + Uniform-Downsample, CacheEdit
        qwen_methods = [m for m in ("refadapt", "topi", "cacheedit") if m in methods]
        if qwen_methods and "qwen" in models and not bool(cfg.get("skip_qwen", False)):
            mp = find_qwen_model(cfg.get("qwen_model"))
            if mp is None:
                sub_checks["qwen"] = {"status": "skipped_missing_model"}
            else:
                rt, load_info = _load_model_runtime("qwen", mp, None, device=lease.torch_device)
                try:
                    _warmup_model_for_mode("qwen", rt, smoke_case, resolution_mode=resolution_mode, dev=dev)
                    if "refadapt" in qwen_methods:
                        ra_cal = _calibrate_refadapt_cal12(
                            "qwen", rt, [smoke_case], mode="smoke", resolution_mode=resolution_mode, lpips_m=lpips_m, dev=dev
                        )
                        ra_rows = _evaluate_refadapt_cases(
                            "qwen",
                            rt,
                            [smoke_case],
                            cal_obj=ra_cal,
                            split_label="Smoke",
                            resolution_mode=resolution_mode,
                            lpips_m=lpips_m,
                            clip_m=clip_m,
                            dev=dev,
                            vis_dir=vis_dir,
                            visual_index=visual_index,
                        )
                        rows.extend(ra_rows)
                        sub_checks["qwen_refadapt"] = {"status": "ok", "n_rows": len(ra_rows)}
                    if "topi" in qwen_methods:
                        tp_cal = _calibrate_topi_cal12(
                            "qwen", rt, [smoke_case], mode="smoke", resolution_mode=resolution_mode, lpips_m=lpips_m, dev=dev
                        )
                        tp_rows = _evaluate_topi_cases(
                            "qwen",
                            rt,
                            [smoke_case],
                            cal_obj=tp_cal,
                            split_label="Smoke",
                            resolution_mode=resolution_mode,
                            lpips_m=lpips_m,
                            clip_m=clip_m,
                            dev=dev,
                            vis_dir=vis_dir,
                            visual_index=visual_index,
                        )
                        rows.extend(tp_rows)
                        sub_checks["qwen_topi"] = {"status": "ok", "n_rows": len(tp_rows)}
                    if "cacheedit" in qwen_methods:
                        ce_cal = _calibrate_cacheedit_cal12(
                            rt, [smoke_case], mode="smoke", resolution_mode=resolution_mode, lpips_m=lpips_m, dev=dev
                        )
                        ce_rows = _evaluate_cacheedit_cases(
                            rt,
                            [smoke_case],
                            cal_obj=ce_cal,
                            split_label="Smoke",
                            resolution_mode=resolution_mode,
                            lpips_m=lpips_m,
                            clip_m=clip_m,
                            dev=dev,
                            vis_dir=vis_dir,
                            visual_index=visual_index,
                            include_single_ref_sanity=True,
                        )
                        rows.extend(ce_rows)
                        sub_checks["qwen_cacheedit"] = {"status": "ok", "n_rows": len(ce_rows)}
                    sub_checks["qwen_load"] = {"status": "ok", "zero_offload": load_info.get("zero_offload_verified", True)}
                finally:
                    _close_model_runtime(rt, dev)

        # 2. FLUX.2 smoke: ToPi + Uniform-Downsample
        if "topi" in methods and "flux2" in models and not bool(cfg.get("skip_flux2", False)):
            fp = find_flux2_model(cfg.get("flux2_model"))
            if fp is None:
                sub_checks["flux2_topi"] = {"status": "skipped_missing_model"}
            else:
                fpipe, _ = _load_model_runtime("flux2", fp, None, device=lease.torch_device)
                try:
                    _warmup_model_for_mode("flux2", fpipe, smoke_case, resolution_mode=resolution_mode, dev=dev)
                    ft_cal = _calibrate_topi_cal12(
                        "flux2", fpipe, [smoke_case], mode="smoke", resolution_mode=resolution_mode, lpips_m=lpips_m, dev=dev
                    )
                    ft_rows = _evaluate_topi_cases(
                        "flux2",
                        fpipe,
                        [smoke_case],
                        cal_obj=ft_cal,
                        split_label="Smoke",
                        resolution_mode=resolution_mode,
                        lpips_m=lpips_m,
                        clip_m=clip_m,
                        dev=dev,
                        vis_dir=vis_dir,
                        visual_index=visual_index,
                    )
                    rows.extend(ft_rows)
                    sub_checks["flux2_topi"] = {"status": "ok", "n_rows": len(ft_rows)}
                finally:
                    _close_model_runtime(fpipe, dev)

        # 3. Qwen-Image-2.1 smoke (graceful skip record if unavailable)
        if "qwen21" in methods and "qwen21" in models and not bool(cfg.get("skip_qwen21", False)):
            sup = check_qwen21_runtime_support(cfg.get("qwen21_model"))
            if not sup["ready"]:
                skip_st = (
                    "skipped_missing_diffusers_qwen21"
                    if (sup["model_dir_exists"] and sup["has_model_index"] and sup["has_transformer_config"] and not sup["diffusers_has_qwen21"])
                    else "skipped_missing_model"
                )
                sub_checks["qwen21"] = {"status": skip_st, "reason": sup["reason"], "support": sup}
            else:
                q21_pipe, _ = load_qwen21_pipeline(sup["model_dir"], device=lease.torch_device)
                q21_rt = Qwen21Runtime(q21_pipe, device=lease.torch_device, model_path=sup["model_dir"], cpu_offload_prefix_bank=True)
                try:
                    imgs, hashes, _, _, _ = resolve_case_images_for_mode(
                        smoke_case, resolution_mode=resolution_mode, multiple_of=32
                    )
                    pair_res = run_qwen21_prompt_change_pair(
                        q21_rt,
                        images=imgs,
                        image_hashes=hashes,
                        prompt_r1=str(smoke_case.get("p1_prompt") or ""),
                        prompt_r2=str(smoke_case.get("s1_prompt") or smoke_case.get("p1_prompt") or ""),
                        seed=1,
                        steps=20,
                        resolution_mode=resolution_mode,
                    )
                    sub_checks["qwen21"] = {
                        "status": "ok",
                        "psnr_cross_vs_native": pair_res["psnr_cross_vs_native"],
                        "e2e_speedup_cross_vs_nokv": pair_res["e2e_speedup_cross_vs_nokv"],
                    }
                finally:
                    _close_model_runtime(q21_rt, dev)

    sheets = _save_contact_sheets_for_rows(rows, visual_index, out_dir, shard_id)
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "mode": str(cfg.get("mode", "smoke")),
        "model": "multi",
        "method": "all",
        "resolution_mode": resolution_mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "code_sha256": compute_code_sha256s(_CODE_HASH_PATHS),
        "sub_checks": sub_checks,
        "contact_sheets": sheets,
        "rows": rows,
        "env": env_info,
    }
    md_lines = [
        f"# {shard_id}: H12 Native-Resolution External Baselines Smoke",
        "",
        f"- **Resolution Mode**: `{resolution_mode}` | **Rows**: `{len(rows)}` | **Wall(s)**: `{wall_s:.2f}`",
        f"- **Sub-checks**: `{json.dumps(sub_checks)}`",
        "",
        "| Model | Arm | Eval ID | LPIPS | PSNR | MAC Spd | E2E Spd | Mech Valid |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['model']} | {r['arm']} | {r['eval_id']} | {r.get('lpips')} | {r.get('psnr')} | "
            f"{r.get('mac_speedup')}x | {r.get('e2e_speedup')}x | {r.get('mechanism_valid')} |"
        )
    write_shard_outputs(out_dir, payload, "\n".join(md_lines) + "\n")
    return payload


def _run_h12_cal(cfg: dict[str, Any], *, model: str, method: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    shard_id = str(cfg.get("shard_id") or _CAL_SHARD_BY_PAIR[(method, model)])
    out_dir = Path(str(cfg["out_dir"]))
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    resolution_mode = _resolve_resolution_mode(cfg)
    env_info = _env_from_cfg(cfg, out_dir)

    mp, lp, skip_res = _check_model_available(model, cfg, shard_id, out_dir, env_info)
    if skip_res is not None:
        return skip_res
    assert mp is not None

    cal_bundle = load_multiref_bundle(
        "multiref_cal12", resolution_mode=resolution_mode, omnicontext_dir=cfg.get("omnicontext_dir")
    )
    cal_cases = cal_bundle["cases"]

    with GpuLease(gpu_idx, out_dir=out_dir) as lease:
        dev = torch.device(lease.torch_device)
        lpips_m = OfflineLpipsMetric(enabled=True)
        rt, load_info = _load_model_runtime(model, mp, lp, device=lease.torch_device)
        try:
            _warmup_model_for_mode(model, rt, cal_cases[0], resolution_mode=resolution_mode, dev=dev)
            if method == "refadapt":
                cal_obj = _calibrate_refadapt_cal12(
                    model, rt, cal_cases, mode=mode, resolution_mode=resolution_mode, lpips_m=lpips_m, dev=dev
                )
            elif method == "topi":
                cal_obj = _calibrate_topi_cal12(
                    model, rt, cal_cases, mode=mode, resolution_mode=resolution_mode, lpips_m=lpips_m, dev=dev
                )
            elif method == "cacheedit":
                assert model == "qwen"
                cal_obj = _calibrate_cacheedit_cal12(
                    rt, cal_cases, mode=mode, resolution_mode=resolution_mode, lpips_m=lpips_m, dev=dev
                )
            else:
                raise ValueError(f"Unsupported H12 calibration method={method!r}")
        finally:
            _close_model_runtime(rt, dev)

    frozen_path = _save_frozen_h12_cal(method, model, out_dir, cal_obj)
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "mode": mode,
        "model": model,
        "model_label": CANONICAL_H12_MODEL_LABELS[model],
        "method": method,
        "resolution_mode": resolution_mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "code_sha256": compute_code_sha256s(_CODE_HASH_PATHS),
        "frozen_cal_path": str(frozen_path),
        "calibration": cal_obj,
        "load_info": load_info,
        "rows": [],
        "env": env_info,
    }
    md_lines = [
        f"# {shard_id}: H12 Cal12 Calibration ({method} / {CANONICAL_H12_MODEL_LABELS[model]})",
        "",
        f"- **Resolution Mode**: `{resolution_mode}` | **Frozen JSON**: `{frozen_path}` | **Wall(s)**: `{wall_s:.2f}`",
        f"- **Selected**: `{json.dumps(cal_obj.get('selected_metrics'))}`",
        "",
    ]
    write_shard_outputs(out_dir, payload, "\n".join(md_lines) + "\n")
    return payload


def _run_h12_eval(
    cfg: dict[str, Any],
    *,
    model: str,
    method: str,
    phase: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    shard_id = str(cfg.get("shard_id") or f"H12_{model}_{method}_{phase}")
    out_dir = Path(str(cfg["out_dir"]))
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    resolution_mode = _resolve_resolution_mode(cfg)
    omnicontext_dir = cfg.get("omnicontext_dir")
    env_info = _env_from_cfg(cfg, out_dir)

    mp, lp, skip_res = _check_model_available(model, cfg, shard_id, out_dir, env_info)
    if skip_res is not None:
        return skip_res
    assert mp is not None

    # Strict zero-leakage calibration loading (fail loudly if dedicated Cal12 shard output missing).
    cal_obj, cal_src = _load_frozen_h12_cal(method, model, cfg, out_dir, required=True)
    assert cal_obj is not None

    val_cases: list[dict[str, Any]] = []
    f36_cases: list[dict[str, Any]] = []
    if phase in ("val", "eval"):
        b_val = load_multiref_bundle(
            "multiref_holdout12", resolution_mode=resolution_mode, omnicontext_dir=omnicontext_dir
        )
        val_cases = b_val["cases"][: (1 if mode == "smoke" else None)]
    if phase in ("f36", "eval"):
        b_f36 = load_multiref_bundle(
            "multiref_final36", resolution_mode=resolution_mode, omnicontext_dir=omnicontext_dir
        )
        c_slice = cfg.get("case_slice")
        raw_f36 = b_f36["cases"]
        if isinstance(c_slice, (list, tuple)) and len(c_slice) == 2:
            raw_f36 = raw_f36[int(c_slice[0]) : int(c_slice[1])]
        f36_cases = raw_f36[: (1 if mode == "smoke" else None)]

    rows: list[dict[str, Any]] = []
    visual_index: dict[tuple[str, str], str] = {}
    vis_dir = out_dir / "visual_samples"

    with GpuLease(gpu_idx, out_dir=out_dir) as lease:
        dev = torch.device(lease.torch_device)
        lpips_m = OfflineLpipsMetric(enabled=True)
        clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))
        rt, load_info = _load_model_runtime(model, mp, lp, device=lease.torch_device)
        try:
            sample_case = (val_cases or f36_cases)[0]
            _warmup_model_for_mode(model, rt, sample_case, resolution_mode=resolution_mode, dev=dev)

            for split_lbl, split_cases in (("Val12", val_cases), ("Final36", f36_cases)):
                if not split_cases:
                    continue
                if method == "refadapt":
                    rows.extend(
                        _evaluate_refadapt_cases(
                            model,
                            rt,
                            split_cases,
                            cal_obj=cal_obj,
                            split_label=split_lbl,
                            resolution_mode=resolution_mode,
                            lpips_m=lpips_m,
                            clip_m=clip_m,
                            dev=dev,
                            vis_dir=vis_dir,
                            visual_index=visual_index,
                        )
                    )
                elif method == "topi":
                    rows.extend(
                        _evaluate_topi_cases(
                            model,
                            rt,
                            split_cases,
                            cal_obj=cal_obj,
                            split_label=split_lbl,
                            resolution_mode=resolution_mode,
                            lpips_m=lpips_m,
                            clip_m=clip_m,
                            dev=dev,
                            vis_dir=vis_dir,
                            visual_index=visual_index,
                        )
                    )
                elif method == "cacheedit":
                    rows.extend(
                        _evaluate_cacheedit_cases(
                            rt,
                            split_cases,
                            cal_obj=cal_obj,
                            split_label=split_lbl,
                            resolution_mode=resolution_mode,
                            lpips_m=lpips_m,
                            clip_m=clip_m,
                            dev=dev,
                            vis_dir=vis_dir,
                            visual_index=visual_index,
                            include_single_ref_sanity=(split_lbl == "Val12"),
                        )
                    )
                else:
                    raise ValueError(f"Unsupported method={method!r}")
        finally:
            _close_model_runtime(rt, dev)

    sheets = _save_contact_sheets_for_rows(rows, visual_index, out_dir, shard_id)
    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "mode": mode,
        "model": model,
        "model_label": CANONICAL_H12_MODEL_LABELS[model],
        "method": method,
        "phase": phase,
        "resolution_mode": resolution_mode,
        "cal_source": cal_src,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "code_sha256": compute_code_sha256s(_CODE_HASH_PATHS),
        "load_info": load_info,
        "contact_sheets": sheets,
        "rows": rows,
        "env": env_info,
    }
    md_lines = [
        f"# {shard_id}: H12 {method} ({CANONICAL_H12_MODEL_LABELS[model]} / {phase})",
        "",
        f"- **Resolution Mode**: `{resolution_mode}` | **Cal Source**: `{cal_src}` | **Rows**: `{len(rows)}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "| Split | Arm | N | Mean LPIPS | MSE-PSNR | Fin-PSNR | Exact% | MAC Spd | E2E Mean | E2E RoS | Mech Valid% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in ("Val12", "Final36"):
        sp_rows = [r for r in rows if r.get("split") == sp]
        if not sp_rows:
            continue
        for arm in list(dict.fromkeys(str(r["arm"]) for r in sp_rows)):
            arows = [r for r in sp_rows if str(r["arm"]) == arm]
            lps = [float(r["lpips"]) for r in arows if r.get("lpips") is not None]
            ps_info = summarize_psnr_mse(
                [float(r["psnr"]) for r in arows],
                mse_values=[float(r["mse"]) for r in arows],
                exact_flags=[bool(r["exact_rgb_match"]) for r in arows],
            )
            m_mac = statistics.mean(float(r["mac_speedup"]) for r in arows)
            m_e2e = statistics.mean(float(r["e2e_speedup"]) for r in arows)
            ros_e2e = compute_ratio_of_sums_e2e(arows)
            mv_pct = 100.0 * sum(1 for r in arows if r.get("mechanism_valid")) / max(1, len(arows))
            md_lines.append(
                f"| {sp} | {arm} | {len(arows)} | {round(statistics.mean(lps), 4) if lps else '—'} | "
                f"{ps_info['mse_psnr']} | {ps_info['finite_psnr']} | {100.0 * ps_info['exact_match_rate']:.1f}% | "
                f"{m_mac:.3f}x | {m_e2e:.3f}x | {ros_e2e}x | {mv_pct:.1f}% |"
            )
    write_shard_outputs(out_dir, payload, "\n".join(md_lines) + "\n")
    return payload


def _q21_image_max_abs_diff(img_a: Image.Image, img_b: Image.Image) -> float:
    a = np.asarray(img_a.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(img_b.convert("RGB"), dtype=np.float32) / 255.0
    if a.shape != b.shape:
        raise ValueError(f"Image shape mismatch: {a.shape} vs {b.shape}")
    return float(np.max(np.abs(a - b)))


def _run_h12_qwen21(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    shard_id = str(cfg.get("shard_id") or "H12Q21_native_kv")
    out_dir = Path(str(cfg["out_dir"]))
    gpu_idx = int(cfg["gpu_idx"])
    mode = str(cfg.get("mode", "formal"))
    resolution_mode = _resolve_resolution_mode(cfg)
    env_info = _env_from_cfg(cfg, out_dir)

    if bool(cfg.get("skip_qwen21", False)):
        return skipped_by_flag_result(shard_id, "qwen21 skipped by flag", out_dir, env_info)

    sup = check_qwen21_runtime_support(cfg.get("qwen21_model"))
    if not sup["ready"]:
        if sup["model_dir_exists"] and sup["has_model_index"] and sup["has_transformer_config"] and not sup["diffusers_has_qwen21"]:
            payload = {
                "shard": shard_id,
                "status": "skipped_missing_diffusers_qwen21",
                "reason": sup["reason"],
                "support": sup,
                "env": env_info,
            }
            md = (
                f"# {shard_id} Skipped\n\n"
                f"- **Status**: `skipped_missing_diffusers_qwen21`\n"
                f"- **Reason**: {sup['reason']}\n"
                f"- **Model Dir**: `{sup['model_dir']}`\n"
            )
            write_shard_outputs(out_dir, payload, md)
            return payload
        return skipped_shard_result(shard_id, str(sup["reason"]), out_dir, env_info)

    val_bundle = load_multiref_bundle(
        "multiref_holdout12", resolution_mode=resolution_mode, omnicontext_dir=cfg.get("omnicontext_dir")
    )
    target_cases = val_bundle["cases"][: (1 if mode == "smoke" else 6)]
    wf = load_waterfall_bundle()
    swap_pairs = (wf.get("swap_pairs") or [])[: (1 if mode == "smoke" else 2)]

    rows: list[dict[str, Any]] = []
    prompt_change_records: list[dict[str, Any]] = []
    swap_records: list[dict[str, Any]] = []

    with GpuLease(gpu_idx, out_dir=out_dir) as lease:
        dev = torch.device(lease.torch_device)
        lpips_m = OfflineLpipsMetric(enabled=True)
        clip_m = OfflineClipImageMetric(find_clip_model(cfg.get("clip_model")))
        pipe, load_info = load_qwen21_pipeline(sup["model_dir"], device=lease.torch_device)
        q21_rt = Qwen21Runtime(
            pipe,
            device=lease.torch_device,
            model_path=sup["model_dir"],
            cpu_offload_prefix_bank=True,
        )
        try:
            # Warmup on first case at active resolution_mode
            w_imgs, w_hashes, _, _, _ = resolve_case_images_for_mode(
                target_cases[0], resolution_mode=resolution_mode, multiple_of=32
            )
            q21_rt.generate_native_kv(
                prompt=str(target_cases[0].get("p1_prompt") or ""),
                images=w_imgs,
                image_hashes=w_hashes,
                seed=0,
                steps=20,
                resolution_mode=resolution_mode,
            )
            clean_cuda(dev)

            for c in target_cases:
                cid = str(c["id"])
                imgs, hashes, _, _, geom_meta = resolve_case_images_for_mode(
                    c, resolution_mode=resolution_mode, multiple_of=32
                )
                p1 = str(c.get("p1_prompt") or "")
                s1 = str(c.get("s1_prompt") or p1)
                r1_bank = Qwen21PrefixKVBank()
                r2_bank: Qwen21PrefixKVBank | None = None
                try:
                    _, r1_bank, _ = q21_rt.generate_native_kv(
                        prompt=p1,
                        images=imgs,
                        image_hashes=hashes,
                        seed=1,
                        steps=20,
                        resolution_mode=resolution_mode,
                        capture_prefix_bank=r1_bank,
                    )
                    img_nokv, _, nokv_st = q21_rt.generate_no_kv(
                        prompt=s1,
                        images=imgs,
                        image_hashes=hashes,
                        seed=1,
                        steps=20,
                        resolution_mode=resolution_mode,
                    )
                    img_native, _, nat_st = q21_rt.generate_native_kv(
                        prompt=s1,
                        images=imgs,
                        image_hashes=hashes,
                        seed=1,
                        steps=20,
                        resolution_mode=resolution_mode,
                    )
                    img_cross, r2_bank, crs_st = q21_rt.generate_cross_round_prefix_kv(
                        prompt=s1,
                        images=imgs,
                        image_hashes=hashes,
                        prefix_bank=r1_bank,
                        seed=1,
                        steps=20,
                        resolution_mode=resolution_mode,
                    )
                    native_vs_nokv_m = compute_image_metrics(
                        img_nokv, img_native, lpips_metric=lpips_m, json_safe_psnr_cap=999.0
                    )
                    cross_vs_native_m = compute_image_metrics(
                        img_native, img_cross, lpips_metric=lpips_m, json_safe_psnr_cap=999.0
                    )
                    diff_native_vs_nokv = _q21_image_max_abs_diff(img_nokv, img_native)
                    diff_cross_vs_native = _q21_image_max_abs_diff(img_native, img_cross)
                    r1_prefix_bytes = int(r1_bank.total_bytes()) if r1_bank is not None else 0
                    r2_prefix_bytes = int(r2_bank.total_bytes()) if r2_bank is not None else 0
                finally:
                    if r1_bank is not None and hasattr(r1_bank, "clear"):
                        r1_bank.clear()
                    if r2_bank is not None and hasattr(r2_bank, "clear"):
                        r2_bank.clear()
                    del r1_bank, r2_bank

                t_nokv = float(nokv_st["timings"]["total_request_s"])
                t_nat = float(nat_st["timings"]["total_request_s"])
                t_crs = float(crs_st["timings"]["total_request_s"])
                d_nokv = float(nokv_st["timings"]["denoise_s"])
                d_nat = float(nat_st["timings"]["denoise_s"])
                d_crs = float(crs_st["timings"]["denoise_s"])

                prompt_change_records.append(
                    {
                        "case_id": cid,
                        "psnr_native_vs_nokv": float(native_vs_nokv_m["psnr"]),
                        "lpips_native_vs_nokv": native_vs_nokv_m["lpips"],
                        "exact_rgb_match_native_vs_nokv": bool(native_vs_nokv_m["exact_rgb_match"]),
                        "psnr_cross_vs_native": float(cross_vs_native_m["psnr"]),
                        "lpips_cross_vs_native": cross_vs_native_m["lpips"],
                        "exact_rgb_match_cross_vs_native": bool(cross_vs_native_m["exact_rgb_match"]),
                        "max_abs_diff_native_vs_nokv": diff_native_vs_nokv,
                        "max_abs_diff_cross_vs_native": diff_cross_vs_native,
                        "e2e_speedup_native_vs_nokv": float(max(t_nokv, 1e-9) / max(t_nat, 1e-9)),
                        "e2e_speedup_cross_vs_nokv": float(max(t_nokv, 1e-9) / max(t_crs, 1e-9)),
                        "e2e_speedup_cross_vs_native": float(max(t_nat, 1e-9) / max(t_crs, 1e-9)),
                        "common_prefix_refs": int(crs_st["common_prefix_refs"]),
                        "common_prefix_tokens": int(crs_st["common_prefix_tokens"]),
                        "reusable_prefix_ratio": float(crs_st["reusable_prefix_ratio"]),
                        "r1_prefix_bytes": r1_prefix_bytes,
                        "r2_prefix_bytes": r2_prefix_bytes,
                        "nokv_total_s": round(t_nokv, 4),
                        "native_total_s": round(t_nat, 4),
                        "cross_total_s": round(t_crs, 4),
                        "nokv_denoise_s": round(d_nokv, 4),
                        "native_denoise_s": round(d_nat, 4),
                        "cross_denoise_s": round(d_crs, 4),
                    }
                )

                arm_metrics_map: dict[str, dict[str, Any]] = {
                    "Qwen21-NoKV": {
                        "mse": 0.0,
                        "psnr": 999.0,
                        "ssim": 1.0,
                        "lpips": 0.0,
                        "exact_rgb_match": True,
                    },
                    "Qwen21-NativeKV": native_vs_nokv_m,
                    "Qwen21-CrossRoundPrefixKV": cross_vs_native_m,
                }
                for arm_lbl, st_obj in (
                    ("Qwen21-NoKV", nokv_st),
                    ("Qwen21-NativeKV", nat_st),
                    ("Qwen21-CrossRoundPrefixKV", crs_st),
                ):
                    tot_a = float(st_obj["timings"]["total_request_s"])
                    den_a = float(st_obj["timings"]["denoise_s"])
                    arm_m = arm_metrics_map[arm_lbl]
                    mse_val = float(arm_m["mse"])
                    ps_val = float(arm_m["psnr"])
                    exact_val = bool(arm_m["exact_rgb_match"])
                    lp_val = arm_m["lpips"]
                    ssim_val = arm_m["ssim"]
                    row_mse_psnr = None if mse_val <= 0.0 else round(float(10.0 * math.log10(1.0 / mse_val)), 3)
                    rows.append(
                        {
                            "case_id": cid,
                            "eval_id": f"{cid}_r1",
                            "category": str(c.get("task_type", "")),
                            "k_refs": len(imgs),
                            "round_idx": 1,
                            "seed": 1,
                            "split": "Val12",
                            "model": CANONICAL_H12_MODEL_LABELS["qwen21"],
                            "model_key": "qwen21",
                            "arm": arm_lbl,
                            "method": "qwen21",
                            "resolution_mode": resolution_mode,
                            "geometry": st_obj.get("geometry") or geom_meta,
                            "mse": mse_val,
                            "lpips": None if lp_val is None else round(float(lp_val), 4),
                            "psnr": round(ps_val, 3),
                            "mse_psnr": row_mse_psnr,
                            "ssim": None if ssim_val is None else round(float(ssim_val), 4),
                            "exact_rgb_match": exact_val,
                            "exact_match": exact_val,
                            "clip_t_native": None,
                            "clip_t_cand": None,
                            "mean_ref_clip_i_native": None,
                            "mean_ref_clip_i_cand": None,
                            "min_ref_clip_i_native": None,
                            "min_ref_clip_i_cand": None,
                            "clip_sim_to_native": None,
                            "delta_clip_t": None,
                            "delta_mean_ref_clip_i": None,
                            "delta_min_ref_clip_i": None,
                            "mac_speedup": 1.0,
                            "theoretical_macs_speedup": 1.0,
                            "e2e_speedup": round(t_nokv / max(1e-6, tot_a), 4),
                            "total_request_s": round(tot_a, 4),
                            "denoise_s": round(den_a, 4),
                            "native_total_request_s": round(t_nokv, 4),
                            "native_denoise_s": round(d_nokv, 4),
                            "timings": st_obj.get("timings") or {},
                            "action_audit": {
                                "common_prefix_refs": st_obj.get("common_prefix_refs", 0),
                                "common_prefix_tokens": st_obj.get("common_prefix_tokens", 0),
                                "reusable_prefix_ratio": st_obj.get("reusable_prefix_ratio", 0.0),
                            },
                            "mechanism_valid": bool(st_obj.get("mechanism_valid", True)),
                            "mechanism_invalid_reason": _extract_invalid_reason(
                                "qwen21", st_obj, bool(st_obj.get("mechanism_valid", True))
                            ),
                            "peak_vram_mib": round(float(st_obj.get("peak_vram_mib", 0.0) or 0.0), 1),
                        }
                    )
                clean_cuda(dev)

            for sp in swap_pairs:
                k_s = int(sp["k"])
                res_key = "1024" if resolution_mode in ("native", "1024") else "512"
                base_nodes = [sp["A"], sp["B"]] + ([sp["C"]] if k_s == 3 else [])
                tail_key = "C_prime" if k_s == 3 else "B_prime"
                tail_nodes = list(base_nodes)
                tail_nodes[-1] = sp[tail_key]
                head_nodes = list(base_nodes)
                head_nodes[0] = sp["A_prime"]

                refs_base = [n["variants"][res_key]["image"] for n in base_nodes]
                refs_tail = [n["variants"][res_key]["image"] for n in tail_nodes]
                refs_head = [n["variants"][res_key]["image"] for n in head_nodes]
                sw_res = run_qwen21_swap_prefix_probe(
                    q21_rt,
                    refs_base=refs_base,
                    refs_tail_swap=refs_tail,
                    refs_head_swap=refs_head,
                    prompt=str(sp.get("tail_swap_prompt") or sp.get("prompt_round1") or ""),
                    seed=1,
                    steps=20,
                    resolution_mode=resolution_mode,
                )
                swap_records.append(
                    {
                        "swap_id": str(sp.get("swap_id", f"swap_k{k_s}")),
                        "k_refs": k_s,
                        "tail_swap_prefix_hit_ratio": sw_res["tail_swap_prefix_hit_ratio"],
                        "head_swap_prefix_hit_ratio": sw_res["head_swap_prefix_hit_ratio"],
                        "prefix_ordering_verified": sw_res["prefix_ordering_verified"],
                        "tail_psnr_cross_vs_native": sw_res["tail_swap"]["psnr_cross_vs_native"],
                        "head_psnr_cross_vs_native": sw_res["head_swap"]["psnr_cross_vs_native"],
                        "tail_exact_rgb_match": sw_res["tail_swap"]["exact_rgb_match"],
                        "head_exact_rgb_match": sw_res["head_swap"]["exact_rgb_match"],
                    }
                )
                clean_cuda(dev)
        finally:
            del lpips_m, clip_m
            _close_model_runtime(q21_rt, dev)

    wall_s = time.perf_counter() - t0
    payload = {
        "shard": shard_id,
        "status": "ok",
        "mode": mode,
        "model": "qwen21",
        "model_label": CANONICAL_H12_MODEL_LABELS["qwen21"],
        "method": "qwen21",
        "resolution_mode": resolution_mode,
        "gpu_idx": gpu_idx,
        "finished_at": utc_now(),
        "wall_seconds": round(wall_s, 2),
        "code_sha256": compute_code_sha256s(_CODE_HASH_PATHS),
        "support": sup,
        "load_info": load_info,
        "prompt_change_records": prompt_change_records,
        "swap_records": swap_records,
        "rows": rows,
        "env": env_info,
    }
    md_lines = [
        f"# {shard_id}: Qwen-Image-2.1 Native KV & Cross-Round Prefix Probe",
        "",
        f"- **Resolution Mode**: `{resolution_mode}` | **Cases**: `{len(prompt_change_records)}` | **Swap Probes**: `{len(swap_records)}` | **Wall(s)**: `{wall_s:.2f}`",
        "",
        "| Case | Cross vs Native PSNR | Exact | Native/NoKV E2E | Cross/NoKV E2E | Prefix Hit Ratio |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for rec in prompt_change_records:
        md_lines.append(
            f"| {rec['case_id']} | {rec['psnr_cross_vs_native']:.2f} | {rec['exact_rgb_match_cross_vs_native']} | "
            f"{rec['e2e_speedup_native_vs_nokv']:.3f}x | {rec['e2e_speedup_cross_vs_nokv']:.3f}x | {rec['reusable_prefix_ratio']:.2f} |"
        )
    write_shard_outputs(out_dir, payload, "\n".join(md_lines) + "\n")
    return payload


# ---------------------------------------------------------------------------
# Run-Directory Summary (H12_BASELINES_SUMMARY.{md,json})
# ---------------------------------------------------------------------------


def _fmt_ci(ci: dict[str, Any] | None, *, digits: int = 4, suffix: str = "") -> str:
    if not ci or ci.get("mean") is None:
        return "—"
    m = float(ci["mean"])
    lo = ci.get("ci_low")
    hi = ci.get("ci_high")
    if lo is None or hi is None:
        return f"{m:.{digits}f}{suffix}"
    return f"{m:.{digits}f}{suffix} [{float(lo):.{digits}f}, {float(hi):.{digits}f}]"


def _aggregate_h12_arm_rows(items: list[dict[str, Any]]) -> dict[str, Any]:
    lp_by_case: dict[str, list[float]] = {}
    e2e_by_case: dict[str, list[float]] = {}
    macs: list[float] = []
    psnrs: list[float] = []
    mses: list[float] = []
    exacts: list[bool] = []
    for idx, r in enumerate(items):
        cid = str(r.get("case_id", r.get("eval_id", idx)))
        if r.get("lpips") is not None:
            lp_by_case.setdefault(cid, []).append(float(r["lpips"]))
        if r.get("e2e_speedup") is not None:
            e2e_by_case.setdefault(cid, []).append(float(r["e2e_speedup"]))
        if r.get("mac_speedup") is not None:
            macs.append(float(r["mac_speedup"]))
        if r.get("psnr") is not None:
            psnrs.append(float(r["psnr"]))
            mses.append(float(r.get("mse", 0.0)))
            exacts.append(bool(r.get("exact_rgb_match", False)))

    lp_ci = cluster_bootstrap_ci(lp_by_case)
    e2e_ci = cluster_bootstrap_ci(e2e_by_case)
    ps_info = summarize_psnr_mse(psnrs, mse_values=mses, exact_flags=exacts)
    mv_flags = [bool(r.get("mechanism_valid", True)) for r in items]
    mv_rate = (sum(1 for ok in mv_flags if ok) / len(mv_flags)) if mv_flags else 0.0
    return {
        "n": len(items),
        "lpips_ci": lp_ci,
        "mean_lpips": lp_ci.get("mean"),
        "mse_psnr": ps_info.get("mse_psnr"),
        "finite_psnr": ps_info.get("finite_psnr"),
        "exact_match_rate": ps_info.get("exact_match_rate"),
        "mean_mac_speedup": round(float(statistics.mean(macs)), 4) if macs else None,
        "e2e_ci": e2e_ci,
        "e2e_speedup_mean": round(float(e2e_ci["mean"]), 4) if e2e_ci.get("mean") is not None else None,
        "e2e_speedup_ratio_of_sums": compute_ratio_of_sums_e2e(items),
        "mechanism_valid_rate": round(mv_rate, 4),
    }


def _is_native_geometry_preserved(row: dict[str, Any], rm: str) -> bool:
    if rm != "native":
        return False
    g = row.get("geometry") or {}
    if str(g.get("resolution_mode") or rm) != "native":
        return False
    thw = g.get("target_hw")
    if not (isinstance(thw, (list, tuple)) and len(thw) == 2):
        return False
    th, tw = int(thw[0]), int(thw[1])
    if th <= 0 or tw <= 0:
        return False
    orig_sizes = g.get("orig_ref_sizes") or g.get("orig_ref_sizes_wh") or []
    aligned_sizes = g.get("aligned_ref_sizes") or g.get("ref_sizes_wh") or []
    if orig_sizes:
        if any(max(int(w), int(h)) > 512 for w, h in orig_sizes):
            if th == 512 and tw == 512:
                return False
            if max(int(orig_sizes[0][0]), int(orig_sizes[0][1])) > 512 and max(th, tw) <= 512:
                return False
            if aligned_sizes:
                for (ow, oh), (aw, ah) in zip(orig_sizes, aligned_sizes):
                    if max(int(ow), int(oh)) > 512 and max(int(aw), int(ah)) <= 512:
                        return False
    elif th == 512 and tw == 512:
        return False
    return True


def summarize_h12_run_directory(run_dir: Path) -> dict[str, Any]:
    """Summarize all H12 external multi-ref baseline shards into ``H12_BASELINES_SUMMARY.{md,json}``."""
    run_dir = Path(run_dir).expanduser().resolve()
    out_md = run_dir / "H12_BASELINES_SUMMARY.md"
    out_json = run_dir / "H12_BASELINES_SUMMARY.json"

    shards: dict[str, dict[str, Any]] = {}
    for p in sorted(run_dir.glob("H12*/result.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            shards[p.parent.name] = obj
        except Exception:
            continue

    all_rows: list[dict[str, Any]] = []
    for sid, obj in sorted(shards.items()):
        if obj.get("status") == "ok" and isinstance(obj.get("rows"), list):
            for r in obj["rows"]:
                all_rows.append({"_shard": sid, **r})

    # 1. Resolution & Native Geometry Verification
    geom_summary: list[dict[str, Any]] = []
    geom_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in all_rows:
        g = r.get("geometry") or {}
        rm = str(r.get("resolution_mode") or g.get("resolution_mode") or "unknown")
        mk = str(r.get("model") or "unknown")
        geom_groups.setdefault((mk, rm), []).append(r)
    for (mk, rm), items in sorted(geom_groups.items()):
        thws = {tuple(x.get("geometry", {}).get("target_hw", [])) for x in items if x.get("geometry", {}).get("target_hw")}
        native_preserved = sum(1 for x in items if _is_native_geometry_preserved(x, rm))
        geom_summary.append(
            {
                "model": mk,
                "resolution_mode": rm,
                "n_rows": len(items),
                "unique_target_hws": len(thws),
                "sample_target_hws": [list(t) for t in sorted(thws)[:4]],
                "native_rows": native_preserved,
            }
        )

    # 2. RefAdapt-DiT (Within vs Within+Cross)
    refadapt_rows = [r for r in all_rows if r.get("method") == "refadapt"]
    refadapt_summary: list[dict[str, Any]] = []
    ra_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in refadapt_rows:
        ra_groups.setdefault((str(r["model"]), str(r.get("split", "Eval")), str(r["arm"])), []).append(r)
    for (mk, sp, arm), items in sorted(ra_groups.items()):
        agg = _aggregate_h12_arm_rows(items)
        gate_st, honest_lbl, _ = classify_val12_gate_status(
            arm,
            float(agg["mean_lpips"]) if agg["mean_lpips"] is not None else None,
            float(agg["mechanism_valid_rate"]),
        )
        reused_fracs = [
            float((r.get("refadapt_stats") or {}).get("reused_layer_frac", 0.0))
            for r in items
            if r.get("refadapt_stats")
        ]
        cross_fracs = [
            float((r.get("refadapt_stats") or {}).get("cross_reused_layer_frac", 0.0))
            for r in items
            if r.get("refadapt_stats")
        ]
        refadapt_summary.append(
            {
                "model": mk,
                "split": sp,
                "arm": arm,
                "gate_status": gate_st,
                "honest_label": honest_lbl,
                "mean_reused_layer_frac": round(float(statistics.mean(reused_fracs)), 4) if reused_fracs else None,
                "mean_cross_reused_layer_frac": round(float(statistics.mean(cross_fracs)), 4) if cross_fracs else None,
                **agg,
            }
        )

    # 3. ToPi vs matched Uniform-Downsample
    topi_rows = [r for r in all_rows if r.get("method") == "topi"]
    topi_summary: list[dict[str, Any]] = []
    tp_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in topi_rows:
        tp_groups.setdefault((str(r["model"]), str(r.get("split", "Eval")), str(r["arm"])), []).append(r)
    for (mk, sp, arm), items in sorted(tp_groups.items()):
        agg = _aggregate_h12_arm_rows(items)
        keep_rats = [
            float((r.get("topi_stats") or {}).get("actual_keep_ratio", 0.0))
            for r in items
            if r.get("topi_stats")
        ]
        topi_summary.append(
            {
                "model": mk,
                "split": sp,
                "arm": arm,
                "mean_actual_keep_ratio": round(float(statistics.mean(keep_rats)), 4) if keep_rats else None,
                **agg,
            }
        )

    # 4. CacheEdit
    ce_rows = [r for r in all_rows if r.get("method") == "cacheedit"]
    ce_summary: list[dict[str, Any]] = []
    ce_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in ce_rows:
        ce_groups.setdefault(
            (str(r["model"]), str(r.get("split", "Eval")), str(r.get("sub_task") or r["arm"])), []
        ).append(r)
    for (mk, sp, stask), items in sorted(ce_groups.items()):
        agg = _aggregate_h12_arm_rows(items)
        replays = [
            float((r.get("cacheedit_stats") or {}).get("static_replay_ratio"))
            for r in items
            if (r.get("cacheedit_stats") or {}).get("static_replay_ratio") is not None
        ]
        ac_bytes = [
            float((r.get("cacheedit_stats") or {}).get("acache_bytes", 0.0))
            for r in items
            if r.get("cacheedit_stats")
        ]
        h2ds = [
            float((r.get("cacheedit_stats") or {}).get("acache_h2d_s", 0.0))
            for r in items
            if r.get("cacheedit_stats")
        ]
        ghosts = [
            float((r.get("cacheedit_stats") or {}).get("ghosting_boundary_l1"))
            for r in items
            if (r.get("cacheedit_stats") or {}).get("ghosting_boundary_l1") is not None
        ]
        r1_caps = [
            float((r.get("cacheedit_stats") or {}).get("r1_capture_s"))
            for r in items
            if (r.get("cacheedit_stats") or {}).get("r1_capture_s") is not None
        ]
        breakevens = [
            float((r.get("cacheedit_stats") or {}).get("breakeven_rounds"))
            for r in items
            if (r.get("cacheedit_stats") or {}).get("breakeven_rounds") is not None
        ]
        pinned_all = all(bool((r.get("cacheedit_stats") or {}).get("acache_is_pinned_all", False)) for r in items)
        ce_summary.append(
            {
                "model": mk,
                "split": sp,
                "sub_task": stask,
                "mean_replay_ratio": round(float(statistics.mean(replays)), 4) if replays else None,
                "mean_acache_mib": round(float(statistics.mean(ac_bytes)) / (1024.0**2), 2) if ac_bytes else None,
                "mean_acache_h2d_s": round(float(statistics.mean(h2ds)), 4) if h2ds else None,
                "acache_is_pinned_all": pinned_all,
                "mean_ghosting_boundary_l1": round(float(statistics.mean(ghosts)), 5) if ghosts else None,
                "mean_r1_capture_s": round(float(statistics.mean(r1_caps)), 3) if r1_caps else None,
                "mean_breakeven_rounds": round(float(statistics.mean(breakevens)), 2) if breakevens else None,
                **agg,
            }
        )

    # 5. Qwen-Image-2.1 Native KV
    q21_shard = shards.get("H12Q21_native_kv") or {}
    q21_rows = [r for r in all_rows if r.get("method") == "qwen21"]
    q21_summary: list[dict[str, Any]] = []
    q21_groups: dict[str, list[dict[str, Any]]] = {}
    for r in q21_rows:
        q21_groups.setdefault(str(r["arm"]), []).append(r)
    for arm in ("Qwen21-NoKV", "Qwen21-NativeKV", "Qwen21-CrossRoundPrefixKV"):
        items = q21_groups.get(arm, [])
        if not items:
            continue
        agg = _aggregate_h12_arm_rows(items)
        q21_summary.append({"arm": arm, **agg})
    q21_swaps = list(q21_shard.get("swap_records") or [])

    sections = [
        "Resolution & Native Geometry Verification",
        "RefAdapt-DiT (Within vs Within+Cross)",
        "ToPi vs Uniform-Downsample",
        "CacheEdit",
        "Qwen-Image-2.1 Native KV",
    ]

    md: list[str] = [
        "# H12 External Multi-Ref Baselines & Native-Resolution Summary",
        "",
        f"- **Run Dir**: `{run_dir}` | **Generated**: `{utc_now()}` | **Shards Loaded**: `{len(shards)}`",
        "",
        "## 1. Resolution & Native Geometry Verification",
        "",
    ]
    if geom_summary:
        md.extend(
            [
                "| Model | Resolution Mode | Rows | Native Preserved | Unique Target HxW | Sample HxW |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for g in geom_summary:
            md.append(
                f"| {g['model']} | `{g['resolution_mode']}` | {g['n_rows']} | {g['native_rows']}/{g['n_rows']} | {g['unique_target_hws']} | `{g['sample_target_hws']}` |"
            )
    else:
        md.append("_No H12 evaluation rows present._")
    md.append("")

    md.extend(["## 2. RefAdapt-DiT (`Within` vs `Within+Cross`)", ""])
    if refadapt_summary:
        md.extend(
            [
                "| Model | Split | Arm | N | LPIPS [95% CI] | MSE-PSNR | Fin-PSNR | Exact% | Reused% | Cross% | MAC Spd | E2E Mean | E2E RoS | Gate Status |",
                "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for s in refadapt_summary:
            md.append(
                f"| {s['model']} | {s['split']} | {s['arm']} | {s['n']} | {_fmt_ci(s['lpips_ci'])} | "
                f"{s['mse_psnr'] if s['mse_psnr'] is not None else '—'} | "
                f"{s['finite_psnr'] if s['finite_psnr'] is not None else '—'} | "
                f"{100.0 * float(s['exact_match_rate'] or 0.0):.1f}% | "
                f"{100.0 * float(s['mean_reused_layer_frac'] or 0.0):.1f}% | "
                f"{100.0 * float(s['mean_cross_reused_layer_frac'] or 0.0):.1f}% | "
                f"{s['mean_mac_speedup']}x | {s['e2e_speedup_mean']}x | {s['e2e_speedup_ratio_of_sums']}x | `{s['gate_status']}` |"
            )
    else:
        md.append("_No RefAdapt-DiT rows present._")
    md.append("")

    md.extend(["## 3. ToPi vs Matched `Uniform-Downsample`", ""])
    if topi_summary:
        md.extend(
            [
                "| Model | Split | Arm | N | Keep% | LPIPS [95% CI] | MSE-PSNR | Fin-PSNR | MAC Spd | E2E Mean | E2E RoS | Mech Valid% |",
                "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s in topi_summary:
            md.append(
                f"| {s['model']} | {s['split']} | {s['arm']} | {s['n']} | "
                f"{100.0 * float(s['mean_actual_keep_ratio'] or 0.0):.1f}% | {_fmt_ci(s['lpips_ci'])} | "
                f"{s['mse_psnr'] if s['mse_psnr'] is not None else '—'} | "
                f"{s['finite_psnr'] if s['finite_psnr'] is not None else '—'} | "
                f"{s['mean_mac_speedup']}x | {s['e2e_speedup_mean']}x | {s['e2e_speedup_ratio_of_sums']}x | "
                f"{100.0 * float(s['mechanism_valid_rate']):.1f}% |"
            )
    else:
        md.append("_No ToPi rows present._")
    md.append("")

    md.extend(["## 4. CacheEdit", ""])
    if ce_summary:
        md.extend(
            [
                "| Model | Split | Task | N | Replay% | Acache(MiB) | H2D(s) | Pinned | Ghost L1 | LPIPS [95% CI] | MSE-PSNR | MAC Spd | E2E Mean | E2E RoS | R1Cap(s) | BreakEven(R) |",
                "|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s in ce_summary:
            r1cap_str = f"{s['mean_r1_capture_s']:.2f}" if s.get("mean_r1_capture_s") is not None else "—"
            be_str = f"{s['mean_breakeven_rounds']:.2f}" if s.get("mean_breakeven_rounds") is not None else "—"
            md.append(
                f"| {s['model']} | {s['split']} | {s['sub_task']} | {s['n']} | "
                f"{100.0 * float(s['mean_replay_ratio'] or 0.0):.1f}% | {s['mean_acache_mib']} | {s['mean_acache_h2d_s']} | "
                f"{s['acache_is_pinned_all']} | {s['mean_ghosting_boundary_l1']} | {_fmt_ci(s['lpips_ci'])} | "
                f"{s['mse_psnr'] if s['mse_psnr'] is not None else '—'} | {s['mean_mac_speedup']}x | "
                f"{s['e2e_speedup_mean']}x | {s['e2e_speedup_ratio_of_sums']}x | {r1cap_str} | {be_str} |"
            )
    else:
        md.append("_No CacheEdit rows present._")
    md.append("")

    md.extend(["## 5. Qwen-Image-2.1 Native KV", ""])
    if q21_shard and q21_shard.get("status") != "ok":
        md.append(f"- **Status**: `{q21_shard.get('status')}` — {q21_shard.get('reason')}")
    elif q21_summary:
        md.extend(
            [
                "| Arm | N | LPIPS [95% CI] | MSE-PSNR | Exact% | E2E Mean vs NoKV | E2E RoS vs NoKV | Mech Valid% |",
                "|---|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for s in q21_summary:
            md.append(
                f"| {s['arm']} | {s['n']} | {_fmt_ci(s['lpips_ci'])} | {s['mse_psnr'] if s['mse_psnr'] is not None else '—'} | "
                f"{100.0 * float(s['exact_match_rate'] or 0.0):.1f}% | {s['e2e_speedup_mean']}x | "
                f"{s['e2e_speedup_ratio_of_sums']}x | {100.0 * float(s['mechanism_valid_rate']):.1f}% |"
            )
        if q21_swaps:
            md.extend(
                [
                    "",
                    "| Swap ID | K | Tail Prefix Hit% | Head Prefix Hit% | Ordering Verified | Tail PSNR | Head PSNR |",
                    "|---|---:|---:|---:|---|---:|---:|",
                ]
            )
            for sw in q21_swaps:
                md.append(
                    f"| {sw['swap_id']} | {sw['k_refs']} | {100.0 * float(sw['tail_swap_prefix_hit_ratio']):.1f}% | "
                    f"{100.0 * float(sw['head_swap_prefix_hit_ratio']):.1f}% | {sw['prefix_ordering_verified']} | "
                    f"{sw['tail_psnr_cross_vs_native']:.2f} | {sw['head_psnr_cross_vs_native']:.2f} |"
                )
    else:
        md.append("_No Qwen-Image-2.1 shard present._")
    md.append("")

    summary_payload = {
        "run_dir": str(run_dir),
        "generated_at": utc_now(),
        "shards_loaded": len(shards),
        "sections": sections,
        "shards": {
            sid: {"status": obj.get("status"), "model": obj.get("model"), "method": obj.get("method"), "wall_seconds": obj.get("wall_seconds")}
            for sid, obj in sorted(shards.items())
        },
        "resolution_geometry": geom_summary,
        "refadapt": refadapt_summary,
        "topi": topi_summary,
        "cacheedit": ce_summary,
        "qwen21": {"arms": q21_summary, "swaps": q21_swaps, "status": q21_shard.get("status")},
    }
    out_json.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    out_md.write_text("\n".join(md).rstrip() + "\n", encoding="utf-8")
    return {
        "summary_md": str(out_md),
        "summary_json": str(out_json),
        "shards_loaded": len(shards),
        "sections": sections,
    }


def run_shard(cfg: dict[str, Any]) -> dict[str, Any]:
    """Dispatch entrypoint for all 20 H12 external baseline shards."""
    shard_id = str(cfg.get("shard_id") or cfg.get("shard") or "")
    phase = str(cfg.get("phase") or "")
    model = str(cfg.get("model") or "")
    method = str(cfg.get("method") or "")

    if shard_id == "H12_smoke" or phase == "smoke":
        return _run_h12_smoke(cfg)
    if shard_id == "H12Q21_native_kv" or method == "qwen21" or model == "qwen21":
        return _run_h12_qwen21(cfg)
    if phase == "cal" or shard_id.endswith("_cal"):
        return _run_h12_cal(cfg, model=model, method=method)
    if phase in ("val", "f36", "eval"):
        return _run_h12_eval(cfg, model=model, method=method, phase=phase)
    raise ValueError(f"Unknown H12 shard={shard_id!r} method={method!r} model={model!r} phase={phase!r}")


__all__ = [
    "CANONICAL_H12_MODEL_LABELS",
    "VALID_H12_METHODS",
    "VALID_H12_MODELS",
    "parse_h12_methods",
    "parse_h12_models",
    "run_shard",
    "summarize_h12_run_directory",
]
