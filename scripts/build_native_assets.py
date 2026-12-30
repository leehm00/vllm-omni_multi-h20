#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build lossless native-original-resolution asset bundles from OmniContext Arrow files.

Reads frozen ``assets/multiref_{cal12,holdout12,final36}/REGISTRATION.json`` without
modifying them, extracts the exact untouched original RGB images using ``arrow_file`` +
``row_idx``, strictly verifies ``original_size`` and ``original_rgb_sha256``, and writes
``<out_root>/multiref_{split}_native/`` for self-contained air-gapped H20 runs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from h20_suite.env_paths import ASSETS_ROOT, find_omnicontext_dataset, utc_now

SPLIT_TO_BUNDLE: dict[str, str] = {
    "cal12": "multiref_cal12",
    "holdout12": "multiref_holdout12",
    "final36": "multiref_final36",
    "val12": "multiref_holdout12",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rgb_sha256(img: Image.Image) -> str:
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()


def _read_arrow_rows(arrow_path: Path, needed_rows: set[int]) -> dict[int, dict[str, Any]]:
    import pyarrow.ipc as ipc

    with arrow_path.open("rb") as fh:
        tbl = ipc.open_stream(fh).read_all()
    keys = tbl["key"].to_pylist()
    imgs_col = tbl["input_images"].to_pylist()
    out: dict[int, dict[str, Any]] = {}
    for ridx in sorted(needed_rows):
        if ridx < 0 or ridx >= len(keys):
            raise IndexError(f"row_idx {ridx} out of range for {arrow_path} (len={len(keys)})")
        out[int(ridx)] = {"key": str(keys[ridx]), "input_images": imgs_col[ridx]}
    return out


def verify_native_bundle(bundle_dir: Path) -> dict[str, Any]:
    reg_path = bundle_dir / "REGISTRATION.json"
    if not reg_path.is_file():
        raise FileNotFoundError(f"Missing native bundle REGISTRATION.json: {reg_path}")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    if reg.get("resolution_mode") != "native_original":
        raise ValueError(f"Expected resolution_mode='native_original' in {reg_path}, got {reg.get('resolution_mode')!r}")
    n_files = 0
    total_bytes = 0
    max_file_bytes = 0
    for case in reg["cases"]:
        for rec in case["images"]:
            img_path = bundle_dir / rec["path"]
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing native PNG: {img_path}")
            fsize = img_path.stat().st_size
            total_bytes += fsize
            max_file_bytes = max(max_file_bytes, fsize)
            digest = _file_sha256(img_path)
            if digest != rec["sha256"]:
                raise ValueError(f"PNG SHA-256 mismatch for {img_path}: {digest} != {rec['sha256']}")
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                if list(rgb.size) != list(rec["original_size"]):
                    raise ValueError(f"Size mismatch for {img_path}: {list(rgb.size)} != {rec['original_size']}")
                rsha = _rgb_sha256(rgb)
                if rsha != rec["original_rgb_sha256"]:
                    raise ValueError(
                        f"original_rgb_sha256 mismatch for {img_path}: {rsha} != {rec['original_rgb_sha256']}"
                    )
            n_files += 1
    return {
        "bundle": bundle_dir.name,
        "cases": len(reg["cases"]),
        "files_verified": n_files,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "max_file_mb": round(max_file_bytes / (1024.0 * 1024.0), 3),
    }


def build_native_bundle(
    canonical_bundle: str,
    *,
    omnicontext_dir: Path,
    src_assets_root: Path = ASSETS_ROOT,
    out_root: Path = ASSETS_ROOT,
) -> dict[str, Any]:
    src_reg_path = src_assets_root / canonical_bundle / "REGISTRATION.json"
    if not src_reg_path.is_file():
        raise FileNotFoundError(f"Missing frozen source registration: {src_reg_path}")
    src_reg = json.loads(src_reg_path.read_text(encoding="utf-8"))

    rows_by_arrow: dict[str, set[int]] = {}
    for case in src_reg["cases"]:
        af = str(case["arrow_file"])
        rows_by_arrow.setdefault(af, set()).add(int(case["row_idx"]))

    arrow_cache: dict[str, dict[int, dict[str, Any]]] = {}
    for af, rset in sorted(rows_by_arrow.items()):
        ap = omnicontext_dir / af
        if not ap.is_file():
            raise FileNotFoundError(f"Missing OmniContext Arrow shard: {ap}")
        arrow_cache[af] = _read_arrow_rows(ap, rset)

    out_dir = out_root / f"{canonical_bundle}_native"
    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    out_cases: list[dict[str, Any]] = []
    total_bytes = 0
    max_file_bytes = 0
    n_files = 0
    for case in src_reg["cases"]:
        af = str(case["arrow_file"])
        ridx = int(case["row_idx"])
        row = arrow_cache[af][ridx]
        if row["key"] != str(case["key"]):
            raise ValueError(
                f"Key mismatch for {canonical_bundle}/{case['id']} ({af}:{ridx}): "
                f"{row['key']!r} != {case['key']!r}"
            )
        raw_imgs = row["input_images"]
        if len(raw_imgs) != len(case["images"]):
            raise ValueError(
                f"Image count mismatch for {case['id']}: {len(raw_imgs)} != {len(case['images'])}"
            )
        out_imgs_meta: list[dict[str, Any]] = []
        for rec, im_rec in zip(case["images"], raw_imgs):
            raw_bytes = im_rec["bytes"]
            orig_sha = _sha256_bytes(raw_bytes)
            pil_orig = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            orig_size = [int(pil_orig.size[0]), int(pil_orig.size[1])]
            orig_rgb = _rgb_sha256(pil_orig)
            if orig_size != list(rec["original_size"]):
                raise ValueError(
                    f"original_size mismatch for {case['id']} ref {rec['ref_idx']}: "
                    f"{orig_size} != {rec['original_size']}"
                )
            if orig_rgb != str(rec["original_rgb_sha256"]):
                raise ValueError(
                    f"original_rgb_sha256 mismatch for {case['id']} ref {rec['ref_idx']}: "
                    f"{orig_rgb} != {rec['original_rgb_sha256']}"
                )
            if rec.get("original_sha256") and orig_sha != str(rec["original_sha256"]):
                raise ValueError(
                    f"original_sha256 mismatch for {case['id']} ref {rec['ref_idx']}: "
                    f"{orig_sha} != {rec['original_sha256']}"
                )
            rel_path = str(rec["path"])
            dst = out_dir / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            pil_orig.save(dst, format="PNG", optimize=True, compress_level=9)
            fsize = dst.stat().st_size
            total_bytes += fsize
            max_file_bytes = max(max_file_bytes, fsize)
            n_files += 1
            png_sha = _file_sha256(dst)
            out_imgs_meta.append(
                {
                    **rec,
                    "size": orig_size,
                    "sha256": png_sha,
                    "rgb_sha256": orig_rgb,
                    "original_size": orig_size,
                    "original_sha256": orig_sha,
                    "original_rgb_sha256": orig_rgb,
                    "native_file_bytes": fsize,
                }
            )
        out_cases.append({**case, "images": out_imgs_meta})

    out_reg = {
        **src_reg,
        "schema": f"{src_reg.get('schema', 'multiref_v2')}_native",
        "source_bundle": canonical_bundle,
        "resolution_mode": "native_original",
        "created_at": utc_now(),
        "cases": out_cases,
    }
    (out_dir / "REGISTRATION.json").write_text(json.dumps(out_reg, indent=2) + "\n", encoding="utf-8")
    return {
        "bundle": out_dir.name,
        "out_dir": str(out_dir),
        "cases": len(out_cases),
        "files_written": n_files,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "max_file_mb": round(max_file_bytes / (1024.0 * 1024.0), 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build native-resolution OmniContext asset bundles")
    parser.add_argument("--splits", default="cal12,holdout12,final36", help="Comma-separated splits")
    parser.add_argument("--omnicontext-dir", type=Path, default=None)
    parser.add_argument("--src-assets-root", type=Path, default=ASSETS_ROOT)
    parser.add_argument("--out-root", type=Path, default=ASSETS_ROOT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    splits = [s.strip().lower() for s in str(args.splits).split(",") if s.strip()]
    bundles = list(dict.fromkeys(SPLIT_TO_BUNDLE[s] for s in splits))

    if args.verify_only:
        summary = [verify_native_bundle(args.out_root / f"{b}_native") for b in bundles]
        print(json.dumps({"status": "ok", "verified": summary}, indent=2))
        return 0

    omni_dir = args.omnicontext_dir or find_omnicontext_dataset()
    if omni_dir is None:
        raise FileNotFoundError(
            "OmniContext dataset not found. Pass --omnicontext-dir or set MULTIH20_OMNICONTEXT_DIR."
        )

    results = []
    for b in bundles:
        res = build_native_bundle(
            b,
            omnicontext_dir=Path(omni_dir),
            src_assets_root=args.src_assets_root,
            out_root=args.out_root,
        )
        ver = verify_native_bundle(Path(res["out_dir"]))
        results.append({**res, "verified_files": ver["files_verified"]})
    total_mb = round(sum(r["total_bytes"] for r in results) / (1024.0 * 1024.0), 3)
    max_mb = max((r["max_file_mb"] for r in results), default=0.0)
    print(json.dumps({"status": "ok", "total_mb": total_mb, "max_file_mb": max_mb, "bundles": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
