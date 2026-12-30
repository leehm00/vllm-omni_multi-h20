# SPDX-License-Identifier: Apache-2.0
"""Shared native-resolution geometry helpers (never downscale to 512^2 in native mode)."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

from PIL import Image

from .metrics import rgb_sha256

ResolutionMode = Literal["native", "512", "1024"]


def align_dimension_nearest(dim: int, multiple_of: int, min_dim: int = 64) -> int:
    """Round a positive spatial dimension to the nearest multiple of ``multiple_of``."""
    m = max(1, int(multiple_of))
    return max(int(min_dim), int(round(float(dim) / float(m))) * m)


def align_native_wh(
    width: int,
    height: int,
    *,
    multiple_of: int = 32,
    max_area: int | None = None,
    min_dim: int = 64,
) -> tuple[int, int]:
    """Align ``(width, height)`` minimally to ``multiple_of`` without forced downscaling.

    Only scales down proportionally when ``max_area is not None`` and
    ``width * height > max_area``. Callers in ``"native"`` mode must pass
    ``max_area=None`` so original resolution is strictly preserved.
    """
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    if max_area is not None and max_area > 0 and (w * h) > float(max_area):
        scale = math.sqrt(float(max_area) / (w * h))
        w *= scale
        h *= scale
    aw = align_dimension_nearest(int(round(w)), multiple_of, min_dim=min_dim)
    ah = align_dimension_nearest(int(round(h)), multiple_of, min_dim=min_dim)
    return int(aw), int(ah)


def resolve_native_canvas(
    images: Sequence[Image.Image],
    *,
    multiple_of: int = 32,
    max_area: int | None = None,
    min_dim: int = 64,
) -> tuple[int, int]:
    """Derive target output ``(width, height)`` from primary reference ``images[0]``."""
    if not images:
        raise ValueError("resolve_native_canvas requires at least one reference image")
    iw, ih = images[0].size
    return align_native_wh(iw, ih, multiple_of=multiple_of, max_area=max_area, min_dim=min_dim)


def resolve_case_images_for_mode(
    case: dict[str, Any],
    *,
    resolution_mode: ResolutionMode = "native",
    multiple_of: int = 32,
    min_dim: int = 64,
) -> tuple[list[Image.Image], list[str], int, int, dict[str, Any]]:
    """Return ``(images, hashes, target_h, target_w, geometry_meta)`` for a bundle case.

    In ``"native"`` mode, input PIL images are returned completely untouched
    (zero downscaling to 512^2), and ``(target_h, target_w)`` is derived from
    ``images[0]`` with only minimal rounding to ``multiple_of``.
    """
    mode = str(resolution_mode).strip().lower()
    if mode not in ("native", "512", "1024"):
        raise ValueError(f"Invalid resolution_mode {resolution_mode!r}; expected 'native', '512', or '1024'")

    if mode == "native":
        raw_imgs: list[Image.Image] = [r["image"] for r in case["images"]]
        hashes = [str(r.get("rgb_sha") or rgb_sha256(im)) for r, im in zip(case["images"], raw_imgs)]
        orig_sizes = [[int(im.size[0]), int(im.size[1])] for im in raw_imgs]
        aligned_sizes = [
            list(align_native_wh(w, h, multiple_of=multiple_of, max_area=None, min_dim=min_dim))
            for w, h in orig_sizes
        ]
        target_w, target_h = resolve_native_canvas(raw_imgs, multiple_of=multiple_of, max_area=None, min_dim=min_dim)
        geometry_meta = {
            "resolution_mode": "native",
            "multiple_of": int(multiple_of),
            "orig_ref_sizes": orig_sizes,
            "aligned_ref_sizes": aligned_sizes,
            "target_hw": [int(target_h), int(target_w)],
            "source": str(case.get("native_resolution_source", "bundle")),
        }
        return raw_imgs, hashes, int(target_h), int(target_w), geometry_meta

    from .v2_helpers import resize_case_images

    res = int(mode)
    out_imgs, out_hashes, target_h, target_w = resize_case_images(case, resolution=res)
    orig_sizes = [[int(r["image"].size[0]), int(r["image"].size[1])] for r in case["images"]]
    aligned_sizes = [[int(im.size[0]), int(im.size[1])] for im in out_imgs]
    geometry_meta = {
        "resolution_mode": mode,
        "multiple_of": int(multiple_of),
        "orig_ref_sizes": orig_sizes,
        "aligned_ref_sizes": aligned_sizes,
        "target_hw": [int(target_h), int(target_w)],
        "source": "resized_bundle",
    }
    return out_imgs, out_hashes, int(target_h), int(target_w), geometry_meta
