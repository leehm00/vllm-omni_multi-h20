# SPDX-License-Identifier: Apache-2.0
"""Shared asset loaders, numeric aggregation, GPU cleanup, and shard result serialization."""

from __future__ import annotations

import gc
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .env_paths import ASSETS_ROOT
from .metrics import rgb_sha256


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    idx = (len(s) - 1) * float(p)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return float(s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (idx - lo))


def summarize_numeric(values: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "median": None, "p50": None, "p95": None}
    return {
        "n": len(clean),
        "mean": float(statistics.mean(clean)),
        "std": float(statistics.pstdev(clean)) if len(clean) > 1 else 0.0,
        "median": float(statistics.median(clean)),
        "p50": percentile(clean, 0.50),
        "p95": percentile(clean, 0.95),
        "min": float(min(clean)),
        "max": float(max(clean)),
    }


def clean_cuda(device: str | torch.device | None = None) -> None:
    gc.collect()
    if torch.cuda.is_available():
        if device is not None:
            torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as handle:
        return handle.convert("RGB")


def load_multiref_bundle(bundle_name: str, *, assets_root: Path = ASSETS_ROOT) -> dict[str, Any]:
    """Load ``multiref_dev6`` or ``multiref_holdout12`` with opened RGB images & SHA-256."""
    root = assets_root / bundle_name
    if bundle_name == "multiref_val12" and not root.exists():
        root = assets_root / "multiref_holdout12"
    reg = json.loads((root / "REGISTRATION.json").read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = []
    for raw_c in reg["cases"]:
        imgs = []
        for rec in raw_c["images"]:
            img_path = root / rec["path"]
            img = open_rgb(img_path)
            imgs.append({**rec, "abs_path": str(img_path), "image": img, "rgb_sha": rec.get("rgb_sha256") or rgb_sha256(img)})
        cases.append({**raw_c, "images": imgs})
    return {"schema": reg.get("schema"), "split": reg.get("split"), "root": str(root), "cases": cases}


def load_waterfall_bundle(*, assets_root: Path = ASSETS_ROOT) -> dict[str, Any]:
    """Load ``waterfall_k1_4`` cases (K=1..4) and swap pairs (swap2, swap3) across 512/1024."""
    root = assets_root / "waterfall_k1_4"
    reg = json.loads((root / "REGISTRATION.json").read_text(encoding="utf-8"))

    def _hydrate_node(node: dict[str, Any]) -> dict[str, Any]:
        hydrated_vars = {}
        for res_key, var in node["variants"].items():
            img_path = root / var["path"]
            img = open_rgb(img_path)
            hydrated_vars[res_key] = {**var, "abs_path": str(img_path), "image": img, "rgb_sha": var.get("rgb_sha256") or rgb_sha256(img)}
        return {**node, "variants": hydrated_vars}

    cases = [{**c, "images": [_hydrate_node(rec) for rec in c["images"]]} for c in reg["cases"]]
    case_by_id = {c["id"]: c for c in cases}
    swap_pairs = []
    for sp in reg.get("swap_pairs", []):
        item = dict(sp)
        for key in ("A", "B", "C", "A_prime", "B_prime", "C_prime"):
            if key in item and isinstance(item[key], dict):
                item[key] = _hydrate_node(item[key])
        base_case = case_by_id.get(str(sp.get("base_case_id", "")), cases[0])
        item.setdefault("swap_id", str(sp.get("id", "")))
        item.setdefault("k", int(sp.get("reference_count", 2)))
        item.setdefault("prompt_round1", str(base_case["prompts"]["P1"]))
        item.setdefault("tail_swap_prompt", str(sp.get("tail_swap_prompt") or base_case["prompts"]["P2_local"]))
        item.setdefault("head_swap_prompt", str(sp.get("head_swap_prompt") or base_case["prompts"]["P2_local"]))
        item.setdefault("prompt_round2", item["tail_swap_prompt"])
        swap_pairs.append(item)
    return {"schema": reg.get("schema"), "split": reg.get("split"), "root": str(root), "cases": cases, "swap_pairs": swap_pairs}


def aggregate_drift_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"max_k_rel_rms": None, "mean_k_rel_rms": None, "max_v_rel_rms": None, "mean_v_rel_rms": None, "min_k_cos": None, "by_ref": {}}
    by_ref: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        by_ref.setdefault(int(r["ref_idx"]), []).append(r)
    per_ref = {}
    for rk, items in sorted(by_ref.items()):
        per_ref[str(rk)] = {
            "mean_k_rel_rms": float(statistics.mean(float(x["k_rel_rms"]) for x in items)),
            "max_k_rel_rms": float(max(float(x["k_rel_rms"]) for x in items)),
            "mean_v_rel_rms": float(statistics.mean(float(x["v_rel_rms"]) for x in items)),
            "min_k_cos": float(min(float(x["k_cos"]) for x in items)),
            "min_v_cos": float(min(float(x["v_cos"]) for x in items)),
        }
    return {
        "max_k_rel_rms": float(max(float(r["k_rel_rms"]) for r in records)),
        "mean_k_rel_rms": float(statistics.mean(float(r["k_rel_rms"]) for r in records)),
        "max_v_rel_rms": float(max(float(r["v_rel_rms"]) for r in records)),
        "mean_v_rel_rms": float(statistics.mean(float(r["v_rel_rms"]) for r in records)),
        "min_k_cos": float(min(float(r["k_cos"]) for r in records)),
        "min_v_cos": float(min(float(r["v_cos"]) for r in records)),
        "by_ref": per_ref,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def write_shard_outputs(out_dir: Path, payload: dict[str, Any], md_text: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(out_dir / "SUMMARY.md", md_text.rstrip() + "\n")
    _atomic_write_text(out_dir / "result.json", json.dumps(payload, indent=2) + "\n")


def clear_stale_shard_markers(shard_dir: Path) -> None:
    for fname in ("result.json", "SUMMARY.md", "RESOURCE_RELEASE.json"):
        (shard_dir / fname).unlink(missing_ok=True)


def is_completed_shard_result(
    run_dir: Path,
    sid: str,
    *,
    expected_mode: str | None = None,
) -> tuple[bool, str]:
    """Strictly verify a shard finished cleanly before skipping it on --resume."""
    shard_dir = run_dir / sid
    if not shard_dir.exists():
        return False, "not_started"
    rf = shard_dir / "result.json"
    if not rf.is_file() or rf.stat().st_size == 0:
        return False, "incomplete_dir_no_result_json"
    try:
        data = json.loads(rf.read_text(encoding="utf-8"))
    except Exception:
        return False, "corrupt_result_json"
    if not isinstance(data, dict):
        return False, "corrupt_result_json"
    status = data.get("status")
    if status != "ok":
        return False, f"status={status!r}"
    declared = data.get("shard") or data.get("shard_id")
    if declared is not None and str(declared) != sid:
        return False, f"shard_mismatch={declared!r}"
    has_completion = bool(data.get("finished_at")) or (
        isinstance(data.get("wall_seconds"), (int, float)) and float(data["wall_seconds"]) >= 0.0
    )
    if not has_completion:
        return False, "missing_completion_metadata"
    if expected_mode is not None and data.get("mode") is not None and str(data.get("mode")) != str(expected_mode):
        return False, f"mode_mismatch={data.get('mode')!r}_vs_{expected_mode!r}"
    sf = shard_dir / "SUMMARY.md"
    if not sf.is_file() or sf.stat().st_size == 0:
        return False, "missing_summary_md"
    return True, "completed_ok"


def skipped_shard_result(shard_id: str, reason: str, out_dir: Path, env_info: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "shard": shard_id,
        "status": "skipped_missing_model",
        "reason": reason,
        "env": env_info,
    }
    md = f"# {shard_id} Skipped\n\n- **Status**: `skipped_missing_model`\n- **Reason**: {reason}\n"
    write_shard_outputs(out_dir, payload, md)
    return payload


def skipped_by_flag_result(shard_id: str, reason: str, out_dir: Path, env_info: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "shard": shard_id,
        "status": "skipped_by_flag",
        "reason": reason,
        "env": env_info,
    }
    md = f"# {shard_id} Skipped by Flag\n\n- **Status**: `skipped_by_flag`\n- **Reason**: {reason}\n"
    write_shard_outputs(out_dir, payload, md)
    return payload


def synthesize_r5_prompts(case: dict[str, Any]) -> list[str]:
    """Build a deterministic 5-round multi-round prompt sequence for any registered bundle case."""
    r5 = case.get("r5_prompts")
    if isinstance(r5, list) and len(r5) >= 5:
        return [str(p) for p in r5[:5]]
    p1 = str(case.get("p1_prompt", "Combine all reference subjects cleanly in one coherent scene."))
    s1 = str(case.get("s1_prompt", p1))
    s2 = str(case.get("s2_prompt", s1))
    return [
        p1,
        s1,
        s2,
        f"{s1} Shift the ambient lighting toward warm golden-hour rim light while preserving every reference identity.",
        f"{s2} Place the scene under crisp cool studio lighting with consistent subject geometry.",
    ]


def synthesize_r3_prompts(case: dict[str, Any]) -> list[str]:
    """Build a deterministic 3-round cross-seed evaluation chain following the Round-0 anchor."""
    s1 = str(case.get("s1_prompt", case.get("p1_prompt", "")))
    s2 = str(case.get("s2_prompt", s1))
    s3 = f"{s1} Keep the identity and proportions consistent while shifting to soft twilight atmosphere."
    return [s1, s2, s3]
