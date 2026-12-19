# SPDX-License-Identifier: Apache-2.0
"""Offline dataset loaders for MagicBrush multi-turn sessions and ImgEdit-Bench."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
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
    """Load deterministic multi-turn (or source-grouped multi-round) sessions from offline ImgEdit (dir, Parquet, or .tar)."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        return []

    search_roots = [root / "Benchmark", root / "Multiturn", root / "Parquet", root / "Singleturn", root]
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

    # Also discover readable .tar / .tar.gz archives (Benchmark & Multiturn prioritized; skip huge >4 GiB compressed Singleturn tars)
    tar_files: list[Path] = []
    seen_t: set[Path] = set()
    for pat in ("*Benchmark*.tar*", "*benchmark*.tar*", "Multiturn/*.tar*", "*multiturn*.tar*", "*.tar", "*.tgz"):
        for tp in sorted(root.rglob(pat)):
            if tp in seen_t or not tp.is_file():
                continue
            name_l = tp.name.lower()
            if name_l.endswith((".tar.gz", ".tgz")) and tp.stat().st_size > 4 * (1024**3) and "singleturn" in str(tp).lower():
                continue
            if name_l.endswith((".tar", ".tar.gz", ".tgz")):
                seen_t.add(tp)
                tar_files.append(tp)

    def _load_image_from_tars(target_specs: list[str]) -> dict[str, Image.Image]:
        img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        clean_targets = [str(s).strip() for s in target_specs if str(s).strip()]
        base_to_targets: dict[str, list[str]] = {}
        for ts in clean_targets:
            base_to_targets.setdefault(Path(ts).name, []).append(ts)
        found: dict[str, Image.Image] = {}
        if not base_to_targets or not tar_files:
            return found
        for tp in tar_files:
            if len(found) >= len(clean_targets):
                break
            mode = "r:gz" if tp.name.lower().endswith((".tar.gz", ".tgz")) else "r:"
            try:
                with tarfile.open(tp, mode) as tf:
                    for mem in tf:
                        if not mem.isfile():
                            continue
                        mp = Path(mem.name)
                        if mp.suffix.lower() not in img_exts:
                            continue
                        cands = base_to_targets.get(mp.name)
                        if not cands:
                            continue
                        matched_specs = [s for s in cands if s not in found and (mem.name.endswith(s) or mp.name == s or Path(s).name == mp.name)]
                        if not matched_specs:
                            continue
                        fobj = tf.extractfile(mem)
                        if fobj is None:
                            continue
                        raw_bytes = fobj.read()
                        with Image.open(io.BytesIO(raw_bytes)) as im:
                            rgb = im.convert("RGB")
                        for ms in matched_specs:
                            found[ms] = rgb
                        if len(found) >= len(clean_targets):
                            break
            except Exception:
                continue
        return found

    fn_index = _build_image_filename_index(root)
    pending_native: list[tuple[str, str, str, Any, Path, list[dict[str, Any]]]] = []
    pending_grouped: dict[str, dict[str, Any]] = {}

    def _extract_raw_img(item: dict[str, Any], row_id: str) -> Any:
        for k in (
            "image", "image_0", "source_image", "source_img", "ori_img", "original_image",
            "origin_img", "origin_image", "src_img", "input_img", "input_image",
            "img_path", "image_path", "file_name", "id",
        ):
            val = item.get(k)
            if val is not None and val != "":
                return val
        return row_id

    def _ingest_entries(entries: list[tuple[str, dict[str, Any]]], base_dir: Path, id_prefix: str) -> None:
        for row_id, item in entries:
            raw_img = _extract_raw_img(item, row_id)
            img_key = str(raw_img) if isinstance(raw_img, str) else f"{id_prefix}_{row_id}"
            cat = str(item.get("edit_type") or item.get("category") or item.get("task_type") or "edit")

            multi_field = None
            for fk in ("turns", "prompts", "instructions", "edit_prompts", "conversations", "messages"):
                val = item.get(fk)
                if isinstance(val, list) and len(val) >= 2:
                    multi_field = val
                    break
            if multi_field is not None:
                turns: list[dict[str, Any]] = []
                for ti, tval in enumerate(multi_field, start=1):
                    if isinstance(tval, dict):
                        txt = str(tval.get("prompt") or tval.get("instruction") or tval.get("edit_prompt") or tval.get("text") or "").strip()
                        tgt = _decode_hf_image(tval.get("target_img"), base_dir=base_dir, filename_index=fn_index)
                    else:
                        txt = str(tval).strip()
                        tgt = None
                    if txt:
                        turns.append({"turn_index": ti, "instruction": txt, "target_image": tgt})
                if len(turns) >= 2:
                    digest = hashlib.sha256(f"imgedit_mt:{row_id}:{img_key}".encode("utf-8")).hexdigest()
                    pending_native.append((digest, f"ie_{row_id}", cat, raw_img, base_dir, turns))
                continue

            # Support flat numbered columns (e.g., prompt_1/prompt_2, instruction_1/instruction_2, turn_1_prompt...)
            flat_turns: list[dict[str, Any]] = []
            for fmt in (
                "prompt_{i}", "prompt{i}", "instruction_{i}", "instruction{i}",
                "edit_prompt_{i}", "turn_{i}_prompt", "turn{i}_prompt", "turn_{i}", "edit_{i}",
            ):
                cand_turns: list[dict[str, Any]] = []
                for ti in range(0, 16):
                    raw_t = item.get(fmt.format(i=ti))
                    if raw_t is not None and str(raw_t).strip():
                        cand_turns.append({"turn_index": len(cand_turns) + 1, "instruction": str(raw_t).strip(), "target_image": None})
                if len(cand_turns) >= 2:
                    flat_turns = cand_turns
                    break
            if flat_turns:
                digest = hashlib.sha256(f"imgedit_mt:{row_id}:{img_key}".encode("utf-8")).hexdigest()
                pending_native.append((digest, f"ie_{row_id}", cat, raw_img, base_dir, flat_turns))
                continue

            instr = str(
                item.get("prompt") or item.get("instruction") or item.get("edit_prompt") or item.get("turn_prompt") or item.get("text") or ""
            ).strip()
            if instr:
                grp = pending_grouped.setdefault(
                    img_key,
                    {"case_id": f"ie_{row_id}", "category": cat, "raw_img": raw_img, "base_dir": base_dir, "turns": []},
                )
                if instr not in {t["instruction"] for t in grp["turns"]}:
                    grp["turns"].append({"turn_index": len(grp["turns"]) + 1, "instruction": instr, "target_image": None})

    for jp in json_files:
        try:
            parsed = _read_json_or_jsonl(jp)
            _ingest_entries(_iter_imgedit_entries(parsed), jp.parent, jp.stem)
        except Exception:
            continue

    # Also inspect lightweight JSON/JSONL manifests inside tar archives (especially Benchmark/Multiturn tars)
    if not pending_native and tar_files:
        for tp in tar_files:
            mode = "r:gz" if tp.name.lower().endswith((".tar.gz", ".tgz")) else "r:"
            try:
                with tarfile.open(tp, mode) as tf:
                    for mem in tf:
                        if mem.isfile() and mem.size <= 32 * 1024 * 1024 and mem.name.lower().endswith((".json", ".jsonl")):
                            fobj = tf.extractfile(mem)
                            if fobj is None:
                                continue
                            txt = fobj.read().decode("utf-8", errors="ignore")
                            parsed = [json.loads(l) for l in txt.splitlines() if l.strip()] if mem.name.lower().endswith(".jsonl") else json.loads(txt)
                            _ingest_entries(_iter_imgedit_entries(parsed), tp.parent, mem.name)
            except Exception:
                continue

    # Check parquet files (prioritize Multiturn/Benchmark before Parquet/Singleturn so native multiturn is never shadowed)
    if not pending_native:
        pq_files: list[Path] = []
        seen_pq: set[Path] = set()
        for sub in (root / "Multiturn", root / "Benchmark", root / "Parquet", root):
            if sub.is_dir():
                for p in sorted(sub.rglob("*.parquet")):
                    if p not in seen_pq and p.is_file():
                        if pending_grouped and "singleturn" in str(p).lower():
                            continue
                        seen_pq.add(p)
                        pq_files.append(p)
        for pq_path in pq_files:
            try:
                rows = _read_parquet_rows(pq_path)
                _ingest_entries([(f"pq_{idx}", r) for idx, r in enumerate(rows)], pq_path.parent, pq_path.stem)
            except Exception:
                continue

    # Resolve images only for top deterministic candidates (disk first, then bounded tar lookup)
    def _resolve_candidates(cand_items: list[tuple[str, str, str, Any, Path, list[dict[str, Any]]]], session_type: str) -> list[PublicMultiTurnCase]:
        cand_items.sort(key=lambda x: x[0])
        pool = cand_items[: max(max_sessions * 8, 64)]
        out: list[PublicMultiTurnCase] = []
        unresolved: list[tuple[str, str, str, str, list[dict[str, Any]]]] = []
        for digest, cid, cat, raw_img, bdir, turns in pool:
            if len(out) >= max_sessions:
                break
            im = _decode_hf_image(raw_img, base_dir=bdir, filename_index=fn_index) or _decode_hf_image(
                raw_img, base_dir=root, filename_index=fn_index
            )
            if im is not None:
                out.append(
                    PublicMultiTurnCase(
                        dataset="ImgEdit",
                        case_id=cid,
                        category=cat,
                        session_type=session_type,
                        source_image=im,
                        source_sha256=rgb_sha256(im),
                        turns=turns,
                    )
                )
            elif isinstance(raw_img, str):
                unresolved.append((digest, cid, cat, raw_img, turns))

        if len(out) < max_sessions and unresolved and tar_files:
            tar_imgs = _load_image_from_tars([u[3] for u in unresolved])
            for _, cid, cat, raw_s, turns in unresolved:
                if len(out) >= max_sessions:
                    break
                im = tar_imgs.get(raw_s.strip())
                if im is not None:
                    out.append(
                        PublicMultiTurnCase(
                            dataset="ImgEdit",
                            case_id=cid,
                            category=cat,
                            session_type=session_type,
                            source_image=im,
                            source_sha256=rgb_sha256(im),
                            turns=turns,
                        )
                    )
        return out

    if pending_native:
        cases = _resolve_candidates(pending_native, "native_multiturn")
        if cases:
            return cases

    grp_cands: list[tuple[str, str, str, Any, Path, list[dict[str, Any]]]] = []
    for img_key, grp in pending_grouped.items():
        if len(grp["turns"]) >= 2:
            digest = hashlib.sha256(f"imgedit_grp:{img_key}".encode("utf-8")).hexdigest()
            grp_cands.append((digest, str(grp["case_id"]), str(grp["category"]), grp["raw_img"], grp["base_dir"], grp["turns"]))
    if grp_cands:
        return _resolve_candidates(grp_cands, "grouped_multiround")
    return []
