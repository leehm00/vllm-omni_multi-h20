# SPDX-License-Identifier: Apache-2.0
"""Offline dataset loaders for MagicBrush multi-turn sessions and ImgEdit-Bench."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .metrics import rgb_sha256


@dataclass
class PublicMultiTurnCase:
    dataset: str
    case_id: str
    category: str
    session_type: str  # "native_multiturn" or "grouped_multiround"
    source_image: Image.Image
    source_sha256: str
    turns: list[dict[str, Any]]  # Each {"turn_index": int, "instruction": str, "target_image": Image | None}


def _decode_hf_image(
    val: Any,
    *,
    base_dir: Path | None = None,
    filename_index: dict[str, Path] | None = None,
) -> Image.Image | None:
    if val is None:
        return None
    if isinstance(val, Image.Image):
        return val.convert("RGB")
    if isinstance(val, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(val))) as im:
            return im.convert("RGB")
    if isinstance(val, dict):
        if val.get("bytes") is not None:
            with Image.open(io.BytesIO(bytes(val["bytes"]))) as im:
                return im.convert("RGB")
        if val.get("path"):
            val = val["path"]
        else:
            return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        p = Path(s)
        candidates = [p] if p.is_absolute() else []
        if base_dir is not None:
            candidates.extend([base_dir / p, base_dir / "Benchmark" / p, base_dir / "images" / p])
        for c in candidates:
            if c.is_file():
                with Image.open(c) as im:
                    return im.convert("RGB")
        if filename_index is not None:
            hit = filename_index.get(p.name)
            if hit is not None and hit.is_file():
                with Image.open(hit) as im:
                    return im.convert("RGB")
    return None


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        return pq.read_table(path).to_pylist()
    except ImportError:
        import pandas as pd

        return pd.read_parquet(path).to_dict(orient="records")


def _read_json_or_jsonl(path: Path) -> Any:
    if path.suffix.lower() == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line_s = line.strip()
            if line_s:
                rows.append(json.loads(line_s))
        return rows
    return json.loads(path.read_text(encoding="utf-8"))


def _build_image_filename_index(root: Path) -> dict[str, Path]:
    img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    idx: dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in img_exts:
            idx.setdefault(p.name, p)
    return idx


def _extract_img_id_and_turn(raw_id: Any, turn_val: Any) -> tuple[str, int]:
    t_idx = int(turn_val) if turn_val is not None else 1
    return str(raw_id), t_idx


def _sessions_from_magicbrush_rows(
    rows: list[dict[str, Any]],
    *,
    root: Path,
    max_sessions: int,
) -> list[PublicMultiTurnCase]:
    fn_index = _build_image_filename_index(root) if any(isinstance(r.get("source_img"), str) for r in rows[:8]) else None
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        raw_id = r.get("img_id") or r.get("image_id") or r.get("id")
        instr = str(r.get("instruction") or r.get("prompt") or "").strip()
        if raw_id is None or not instr:
            continue
        img_id, t_idx = _extract_img_id_and_turn(raw_id, r.get("turn_index", 1))
        grouped.setdefault(img_id, []).append(
            {
                "turn_index": t_idx,
                "instruction": instr,
                "source_img": r.get("source_img") if r.get("source_img") is not None else r.get("image"),
                "target_img": r.get("target_img"),
            }
        )

    candidates: list[tuple[int, str, PublicMultiTurnCase]] = []
    for img_id, items in grouped.items():
        if len(items) < 2:
            continue
        items_sorted = sorted(items, key=lambda x: int(x["turn_index"]))
        src_img = _decode_hf_image(items_sorted[0]["source_img"], base_dir=root, filename_index=fn_index)
        if src_img is None:
            continue
        turns = []
        for it in items_sorted:
            tgt = _decode_hf_image(it.get("target_img"), base_dir=root, filename_index=fn_index)
            turns.append(
                {
                    "turn_index": int(it["turn_index"]),
                    "instruction": str(it["instruction"]),
                    "target_image": tgt,
                }
            )
        digest = hashlib.sha256(f"magicbrush:{img_id}".encode("utf-8")).hexdigest()
        case = PublicMultiTurnCase(
            dataset="MagicBrush",
            case_id=f"mb_{img_id}",
            category=f"{len(turns)}turn",
            session_type="native_multiturn",
            source_image=src_img,
            source_sha256=rgb_sha256(src_img),
            turns=turns,
        )
        # Prefer sessions with >=3 turns first, then deterministic SHA-256 order
        candidates.append((0 if len(turns) >= 3 else 1, digest, case))

    candidates.sort(key=lambda x: (x[0], x[1]))
    return [c[2] for c in candidates[:max_sessions]]


def load_magicbrush_sessions(
    root: Path,
    *,
    max_sessions: int = 12,
    split_priority: tuple[str, ...] = ("dev", "test", "train"),
) -> list[PublicMultiTurnCase]:
    """Load deterministic multi-turn editing sessions from an offline MagicBrush directory."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        return []

    parquet_files: list[Path] = []
    for split in split_priority:
        hits = sorted(list((root / "data").glob(f"{split}*.parquet")) + list(root.glob(f"{split}*.parquet")))
        if hits:
            parquet_files.extend(hits)
            break
    if not parquet_files:
        parquet_files = sorted(root.rglob("*.parquet"))

    rows: list[dict[str, Any]] = []
    if parquet_files:
        for pq_path in parquet_files:
            rows.extend(_read_parquet_rows(pq_path))
    else:
        for split in (*split_priority, ""):
            sub_json = sorted(
                list(root.glob(f"{split}*.json"))
                + list(root.glob(f"{split}*.jsonl"))
                + list((root / split).glob("*.json") if split and (root / split).is_dir() else [])
            )
            for jp in sub_json:
                parsed = _read_json_or_jsonl(jp)
                if isinstance(parsed, list):
                    rows.extend(x for x in parsed if isinstance(x, dict))
                elif isinstance(parsed, dict):
                    for k, v in parsed.items():
                        if isinstance(v, list):
                            rows.extend(x for x in v if isinstance(x, dict))
                        elif isinstance(v, dict):
                            rows.append({"id": k, **v})
            if rows:
                break

    if not rows:
        return []
    return _sessions_from_magicbrush_rows(rows, root=root, max_sessions=max_sessions)


def _iter_imgedit_entries(parsed: Any) -> list[tuple[str, dict[str, Any]]]:
    entries: list[tuple[str, dict[str, Any]]] = []
    if isinstance(parsed, list):
        for idx, item in enumerate(parsed):
            if isinstance(item, dict):
                entries.append((str(item.get("id") or item.get("key") or f"row_{idx:05d}"), item))
    elif isinstance(parsed, dict):
        if "data" in parsed and isinstance(parsed["data"], list):
            return _iter_imgedit_entries(parsed["data"])
        for k, v in parsed.items():
            if isinstance(v, dict):
                entries.append((str(k), v))
            elif isinstance(v, list):
                for sub_i, item in enumerate(v):
                    if isinstance(item, dict):
                        entries.append((f"{k}_{sub_i}", item))
    return entries


def load_imgedit_sessions(root: Path, *, max_sessions: int = 12) -> list[PublicMultiTurnCase]:
    """Load deterministic multi-turn (or source-grouped multi-round) sessions from offline ImgEdit."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        return []

    search_roots = [root / "Benchmark", root]
    json_files: list[Path] = []
    seen_p: set[Path] = set()
    for sr in search_roots:
        if not sr.is_dir():
            continue
        for pat in ("*multiturn*.json*", "*multi_turn*.json*", "*singleturn*.json*", "*basic_edit*.json*", "*.json", "*.jsonl"):
            for p in sorted(sr.rglob(pat)):
                if p not in seen_p and p.is_file():
                    seen_p.add(p)
                    json_files.append(p)

    fn_index = _build_image_filename_index(root)
    native_cases: list[tuple[str, PublicMultiTurnCase]] = []
    single_grouped: dict[str, dict[str, Any]] = {}

    for jp in json_files:
        try:
            parsed = _read_json_or_jsonl(jp)
        except Exception:
            continue
        for row_id, item in _iter_imgedit_entries(parsed):
            raw_img = (
                item.get("image")
                or item.get("id")
                or item.get("source_img")
                or item.get("input_image")
                or item.get("origin_image")
                or row_id
            )
            img = _decode_hf_image(raw_img, base_dir=jp.parent, filename_index=fn_index)
            if img is None:
                img = _decode_hf_image(raw_img, base_dir=root, filename_index=fn_index)
            if img is None:
                continue
            sha = rgb_sha256(img)
            cat = str(item.get("edit_type") or item.get("category") or item.get("task_type") or "edit")

            # Native multi-turn list fields
            multi_field = None
            for fk in ("turns", "prompts", "instructions", "edit_prompts"):
                val = item.get(fk)
                if isinstance(val, list) and len(val) >= 2:
                    multi_field = val
                    break
            if multi_field is not None:
                turns: list[dict[str, Any]] = []
                for ti, tval in enumerate(multi_field, start=1):
                    if isinstance(tval, dict):
                        txt = str(tval.get("prompt") or tval.get("instruction") or "").strip()
                        tgt = _decode_hf_image(tval.get("target_img"), base_dir=jp.parent, filename_index=fn_index)
                    else:
                        txt = str(tval).strip()
                        tgt = None
                    if txt:
                        turns.append({"turn_index": ti, "instruction": txt, "target_image": tgt})
                if len(turns) >= 2:
                    digest = hashlib.sha256(f"imgedit_mt:{row_id}:{sha}".encode("utf-8")).hexdigest()
                    native_cases.append(
                        (
                            digest,
                            PublicMultiTurnCase(
                                dataset="ImgEdit",
                                case_id=f"ie_{row_id}",
                                category=cat,
                                session_type="native_multiturn",
                                source_image=img,
                                source_sha256=sha,
                                turns=turns,
                            ),
                        )
                    )
                continue

            instr = str(item.get("prompt") or item.get("instruction") or "").strip()
            if instr:
                grp = single_grouped.setdefault(
                    sha,
                    {"case_id": f"ie_{row_id}", "category": cat, "source_image": img, "turns": []},
                )
                if instr not in {t["instruction"] for t in grp["turns"]}:
                    grp["turns"].append({"turn_index": len(grp["turns"]) + 1, "instruction": instr, "target_image": None})

    # Fallback parquet reader if no JSON files yielded sessions
    if not native_cases and not single_grouped:
        for pq_path in sorted(root.rglob("*.parquet")):
            rows = _read_parquet_rows(pq_path)
            for idx, r in enumerate(rows):
                img = _decode_hf_image(r.get("image") or r.get("source_img"), base_dir=root, filename_index=fn_index)
                if img is None:
                    continue
                sha = rgb_sha256(img)
                cat = str(r.get("edit_type") or r.get("category") or "edit")
                instr = str(r.get("prompt") or r.get("instruction") or "").strip()
                if instr:
                    grp = single_grouped.setdefault(
                        sha,
                        {"case_id": f"ie_pq_{idx}", "category": cat, "source_image": img, "turns": []},
                    )
                    if instr not in {t["instruction"] for t in grp["turns"]}:
                        grp["turns"].append({"turn_index": len(grp["turns"]) + 1, "instruction": instr, "target_image": None})

    if native_cases:
        native_cases.sort(key=lambda x: x[0])
        return [c[1] for c in native_cases[:max_sessions]]

    grouped_list: list[tuple[str, PublicMultiTurnCase]] = []
    for sha, grp in single_grouped.items():
        if len(grp["turns"]) >= 2:
            digest = hashlib.sha256(f"imgedit_grp:{sha}".encode("utf-8")).hexdigest()
            grouped_list.append(
                (
                    digest,
                    PublicMultiTurnCase(
                        dataset="ImgEdit",
                        case_id=str(grp["case_id"]),
                        category=str(grp["category"]),
                        session_type="grouped_multiround",
                        source_image=grp["source_image"],
                        source_sha256=sha,
                        turns=grp["turns"],
                    ),
                )
            )
    grouped_list.sort(key=lambda x: x[0])
    return [c[1] for c in grouped_list[:max_sessions]]
