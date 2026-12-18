#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministically build strictly-disjoint Cal12 and Final36 OmniContext bundles."""

from __future__ import annotations

import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.ipc as ipc
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_ROOT = REPO_ROOT / "assets"
OMNICONTEXT_DIR = Path("/mnt/sda1/datasets/OmniContext")
ARROW_FILES = (
    OMNICONTEXT_DIR / "data-00000-of-00002.arrow",
    OMNICONTEXT_DIR / "data-00001-of-00002.arrow",
)

CATEGORIES = (
    "multi_character",
    "multi_character_object",
    "multi_object",
    "scene_character",
    "scene_character_object",
    "scene_object",
)
CAT_SHORT = {
    "multi_character": "mc",
    "multi_character_object": "mco",
    "multi_object": "mo",
    "scene_character": "sc",
    "scene_character_object": "sco",
    "scene_object": "so",
}

HIST_EXCLUDES = (
    ASSETS_ROOT / "multiref_dev6" / "REGISTRATION.json",
    ASSETS_ROOT / "waterfall_k1_4" / "REGISTRATION.json",
    ASSETS_ROOT / "multiref_holdout12" / "REGISTRATION.json",
    Path("/home/homie/homie/vllm-omni-longcat-multiround/research_runs/longcat_role_split_v2_20261202/QWEN_REGISTRATION_12.json"),
    Path("/home/homie/homie/vllm-omni-longcat-multiround/research_runs/longcat_role_split_v2_20261202/REGISTRATION_25.json"),
    Path("/home/homie/homie/vllm-omni-longcat-multiround/research_runs/noisy_candidate_transfer_20261108_v1/protocol.json"),
    Path("/home/homie/homie/vllm-omni-longcat-multiround/research_runs/noisy_candidate_transfer_20261108_v1/REGISTRATION.json"),
    Path("/home/homie/homie/vllm-omni-longcat-multiround/research_runs/ffn_budget_multiref_20261118_v1/REGISTRATION.json"),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rgb_sha256(img: Image.Image) -> str:
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()


def _resize_32(img: Image.Image, *, target_area: int = 262144) -> Image.Image:
    w, h = img.size
    ratio = w / max(1, h)
    nw = max(64, int(round(((target_area * ratio) ** 0.5) / 32.0)) * 32)
    nh = max(64, int(round((nw / ratio) / 32.0)) * 32)
    return img.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)


def _collect_strings(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_strings(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_strings(v, out)
    elif isinstance(obj, str) and len(obj) == 64:
        out.add(obj)


def _load_exclusions() -> tuple[set[str], set[str]]:
    excl_keys: set[str] = set()
    excl_hashes: set[str] = set()

    for path in HIST_EXCLUDES:
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        _collect_strings(data, excl_hashes)
        if isinstance(data, dict):
            for k in ("cases", "tasks"):
                for item in data.get(k, []):
                    if isinstance(item, dict):
                        if item.get("key"):
                            excl_keys.add(str(item["key"]))
                        for sk in item.get("metadata", {}).get("source_keys", []):
                            excl_keys.add(str(sk))
            for sp in data.get("swap_pairs", []):
                if isinstance(sp, dict):
                    for kk in ("head_source_key", "tail_source_key"):
                        if sp.get(kk):
                            excl_keys.add(str(sp[kk]))
    return excl_keys, excl_hashes


def _make_prompts(instruction: str, task_type: str) -> dict[str, Any]:
    p1 = " ".join(instruction.strip().split())
    s1 = (
        f"{p1} Keep every reference subject's identity and exact layout unchanged, "
        "enhancing subtle surface textures and soft key lighting."
    )
    s2 = (
        f"Transform the environment of this exact multi-reference scene into a warm sunlit stone courtyard "
        f"at golden hour while strictly preserving every subject's appearance: {p1}"
    )
    r5 = [
        p1,
        s1,
        f"{p1} Keep all subject identities intact while adding delicate rim lighting and crisp micro-contrast.",
        s2,
        (
            f"Place all subjects from this scene under cool blue-hour architectural lantern lighting "
            f"with clean photographic depth of field while preserving every identity: {p1}"
        ),
    ]
    if "character" in task_type:
        head_sw = f"Integrate the newly provided primary subject cleanly while keeping the rest of the scene consistent: {p1}"
        tail_sw = f"Replace the secondary element using the newly provided reference while keeping the main character's identity intact: {p1}"
    else:
        head_sw = f"Use the newly provided primary object while preserving the secondary elements and overall arrangement: {p1}"
        tail_sw = f"Swap in the newly provided secondary object while keeping the primary subject and composition unchanged: {p1}"
    return {
        "p1_prompt": p1,
        "s1_prompt": s1,
        "s2_prompt": s2,
        "r5_prompts": r5,
        "head_swap_prompt": head_sw,
        "tail_swap_prompt": tail_sw,
    }


def main() -> None:
    excl_keys, excl_hashes = _load_exclusions()
    print(f"Loaded exclusions: {len(excl_keys)} keys, {len(excl_hashes)} hashes")

    candidates_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for arrow_path in ARROW_FILES:
        with arrow_path.open("rb") as fh:
            tbl = ipc.open_stream(fh).read_all()
        keys = tbl["key"].to_pylist()
        ttypes = tbl["task_type"].to_pylist()
        langs = tbl["instruction_language"].to_pylist()
        insts = tbl["instruction"].to_pylist()
        imgs_col = tbl["input_images"].to_pylist()
        for row_idx, (key, tt, lang, inst, raw_imgs) in enumerate(zip(keys, ttypes, langs, insts, imgs_col)):
            if str(lang).lower() != "en" or tt not in CATEGORIES or len(raw_imgs) < 2:
                continue
            if str(key) in excl_keys:
                continue
            parsed_imgs = []
            duplicate_hash = False
            for im_rec in raw_imgs:
                raw_bytes = im_rec["bytes"]
                orig_sha = _sha256_bytes(raw_bytes)
                pil_orig = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                orig_rgb = _rgb_sha256(pil_orig)
                if orig_sha in excl_hashes or orig_rgb in excl_hashes:
                    duplicate_hash = True
                    break
                parsed_imgs.append(
                    {
                        "orig_size": list(pil_orig.size),
                        "orig_sha256": orig_sha,
                        "orig_rgb_sha256": orig_rgb,
                        "pil_orig": pil_orig,
                    }
                )
            if duplicate_hash:
                continue
            candidates_by_cat[tt].append(
                {
                    "key": str(key),
                    "task_type": tt,
                    "reference_count": len(parsed_imgs),
                    "arrow_file": arrow_path.name,
                    "row_idx": int(row_idx),
                    "instruction": str(inst),
                    "parsed_imgs": parsed_imgs,
                }
            )

    for cat in CATEGORIES:
        candidates_by_cat[cat].sort(key=lambda x: (-int(x["reference_count"] >= 3), x["key"]))
        print(f"Candidate pool [{cat}]: {len(candidates_by_cat[cat])} untouched rows")

    used_keys = set(excl_keys)
    used_hashes = set(excl_hashes)

    def _pick_for_split(prefix: str, target_per_cat: int, target_k3_per_cat: dict[str, int]) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        for cat in CATEGORIES:
            short = CAT_SHORT[cat]
            k3_goal = target_k3_per_cat.get(cat, 0)
            pool = candidates_by_cat[cat]
            k3_rows = [r for r in pool if r["reference_count"] >= 3]
            k2_rows = [r for r in pool if r["reference_count"] == 2]
            ordered = k3_rows[:k3_goal] + [r for r in k2_rows] + [r for r in k3_rows[k3_goal:]]
            chosen: list[dict[str, Any]] = []
            for row in ordered:
                if len(chosen) >= target_per_cat:
                    break
                if row["key"] in used_keys:
                    continue
                shas = {im["orig_sha256"] for im in row["parsed_imgs"]} | {im["orig_rgb_sha256"] for im in row["parsed_imgs"]}
                if not shas.isdisjoint(used_hashes):
                    continue
                used_keys.add(row["key"])
                used_hashes.update(shas)
                chosen.append(row)
            assert len(chosen) == target_per_cat, f"Insufficient untouched rows for {prefix}/{cat}: {len(chosen)} < {target_per_cat}"
            for i, row in enumerate(chosen, start=1):
                row_copy = dict(row)
                row_copy["id"] = f"{prefix}_{short}{i}"
                chosen[i - 1] = row_copy
            for i, row in enumerate(chosen):
                partner = chosen[(i + 1) % len(chosen)]
                row["swap_partner_id"] = partner["id"]
                selected.append(row)
        return selected

    cal_rows = _pick_for_split(
        "cal",
        target_per_cat=2,
        target_k3_per_cat={"multi_character": 1, "scene_character": 1, "scene_character_object": 2},
    )
    fin_rows = _pick_for_split(
        "fin",
        target_per_cat=6,
        target_k3_per_cat={"multi_character": 3, "scene_character": 3, "scene_character_object": 6},
    )

    for bundle_name, split_lbl, rows in (
        ("multiref_cal12", "cal12", cal_rows),
        ("multiref_final36", "final36", fin_rows),
    ):
        root = ASSETS_ROOT / bundle_name
        inputs_dir = root / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        out_cases: list[dict[str, Any]] = []
        bucket_counts: dict[str, int] = defaultdict(int)
        for row in rows:
            cid = row["id"]
            bucket_counts[row["task_type"]] += 1
            prompts = _make_prompts(row["instruction"], row["task_type"])
            imgs_meta: list[dict[str, Any]] = []
            for r_i, im in enumerate(row["parsed_imgs"]):
                resized = _resize_32(im["pil_orig"], target_area=262144)
                rel_path = f"inputs/{cid}_ref{r_i}.png"
                abs_path = root / rel_path
                resized.save(abs_path, format="PNG", optimize=True, compress_level=9)
                file_bytes = abs_path.read_bytes()
                rgb_sha = _rgb_sha256(resized)
                file_sha = _sha256_bytes(file_bytes)
                used_hashes.add(file_sha)
                used_hashes.add(rgb_sha)
                w, h = resized.size
                imgs_meta.append(
                    {
                        "ref_idx": r_i,
                        "path": rel_path,
                        "size": [w, h],
                        "expected_tokens": (w // 16) * (h // 16),
                        "sha256": file_sha,
                        "rgb_sha256": rgb_sha,
                        "original_size": im["orig_size"],
                        "original_sha256": im["orig_sha256"],
                        "original_rgb_sha256": im["orig_rgb_sha256"],
                    }
                )
            out_cases.append(
                {
                    "id": cid,
                    "split": split_lbl,
                    "key": row["key"],
                    "task_type": row["task_type"],
                    "reference_count": row["reference_count"],
                    "arrow_file": row["arrow_file"],
                    "row_idx": row["row_idx"],
                    "swap_partner_id": row["swap_partner_id"],
                    **prompts,
                    "images": imgs_meta,
                }
            )
        reg_obj = {
            "schema": f"{bundle_name}_20261218_v2",
            "split": split_lbl,
            "dataset": "OmniContext",
            "bucket_counts": dict(sorted(bucket_counts.items())),
            "cases": out_cases,
        }
        (root / "REGISTRATION.json").write_text(json.dumps(reg_obj, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {bundle_name}: {len(out_cases)} cases -> {root}")


if __name__ == "__main__":
    main()
