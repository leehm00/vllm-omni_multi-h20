# SPDX-License-Identifier: Apache-2.0
"""Offline-safe image quality & similarity metrics (PSNR, SSIM, AlexNet LPIPS, CLIP cosine)."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

from .env_paths import find_clip_model, find_lpips_alexnet_weights


def rgb_sha256(image: Image.Image) -> str:
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def compute_psnr(ref: Image.Image, cand: Image.Image) -> float:
    a = np.asarray(ref.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(cand.convert("RGB"), dtype=np.float32) / 255.0
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10(1.0 / mse))


def compute_ssim(ref: Image.Image, cand: Image.Image) -> float:
    a = np.asarray(ref.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(cand.convert("RGB"), dtype=np.float32) / 255.0
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    return float(structural_similarity(a, b, channel_axis=2, data_range=1.0))


def _ensure_torch_hub_alexnet_cached() -> str | None:
    """Point TORCH_HOME to a directory containing hub/checkpoints/alexnet-owt-7be5be79.pth if present."""
    weight_path = find_lpips_alexnet_weights()
    if weight_path is None:
        return None
    # Typical path: <TORCH_HOME>/hub/checkpoints/alexnet-owt-7be5be79.pth
    if weight_path.parent.name == "checkpoints" and weight_path.parent.parent.name == "hub":
        torch_home = str(weight_path.parent.parent.parent)
        os.environ.setdefault("TORCH_HOME", torch_home)
        return torch_home

    cache_root = Path(os.environ.get("TORCH_HOME") or (Path.home() / ".cache" / "torch"))
    ckpt_dir = cache_root / "hub" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    target = ckpt_dir / "alexnet-owt-7be5be79.pth"
    if not target.exists():
        try:
            target.symlink_to(weight_path)
        except OSError:
            shutil.copy2(weight_path, target)
    os.environ.setdefault("TORCH_HOME", str(cache_root))
    return str(cache_root)


class OfflineLpipsMetric:
    """CPU-only AlexNet LPIPS evaluator with strict offline weight discovery."""

    def __init__(self, enabled: bool = True) -> None:
        self.available = False
        self.error: str | None = None
        self.weights_path: str | None = None
        self._model = None
        if not enabled:
            self.error = "disabled"
            return
        try:
            import lpips

            weight_path = find_lpips_alexnet_weights()
            if weight_path is None:
                self.error = "offline alexnet-owt-7be5be79.pth not found"
                return
            _ensure_torch_hub_alexnet_cached()
            torch_home = os.environ.get("TORCH_HOME")
            if torch_home:
                torch.hub.set_dir(os.path.join(torch_home, "hub"))
            self.weights_path = str(weight_path)
            self._model = lpips.LPIPS(net="alex").to("cpu").eval()
            for p in self._model.parameters():
                p.requires_grad_(False)
            self.available = True
        except Exception as exc:  # pragma: no cover
            self.error = repr(exc)
            self._model = None

    def __call__(self, ref: Image.Image, cand: Image.Image) -> float | None:
        if not self.available or self._model is None:
            return None
        tensors = []
        for im in (ref, cand):
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1)[None])
        with torch.inference_mode():
            return float(self._model(*tensors).item())


class OfflineClipImageMetric:
    """CPU-only CLIP image-image cosine similarity with strict offline loading."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.available = False
        self.error: str | None = None
        resolved = find_clip_model(model_dir)
        self.model_dir = str(resolved) if resolved is not None else None
        self._model = None
        self._processor = None
        if resolved is None:
            self.error = "offline clip-vit-base-patch32 directory not found"
            return
        try:
            from transformers import CLIPModel, CLIPProcessor

            self._processor = CLIPProcessor.from_pretrained(str(resolved), local_files_only=True)
            self._model = CLIPModel.from_pretrained(str(resolved), local_files_only=True).to("cpu").eval()
            for p in self._model.parameters():
                p.requires_grad_(False)
            self.available = True
        except Exception as exc:  # pragma: no cover
            self.error = repr(exc)
            self._model = None
            self._processor = None

    def __call__(self, img_a: Image.Image, img_b: Image.Image) -> float | None:
        if not self.available or self._model is None or self._processor is None:
            return None
        import torch.nn.functional as F

        inputs = self._processor(images=[img_a.convert("RGB"), img_b.convert("RGB")], return_tensors="pt")
        with torch.inference_mode():
            out = self._model.get_image_features(**inputs)
            if not isinstance(out, torch.Tensor):
                out = getattr(out, "pooler_output", out[0])
            feats = F.normalize(out, dim=-1)
        return float((feats[0] * feats[1]).sum().item())


def compute_image_metrics(
    ref: Image.Image,
    cand: Image.Image,
    *,
    lpips_metric: OfflineLpipsMetric | None = None,
    clip_metric: OfflineClipImageMetric | None = None,
    json_safe_psnr_cap: float | None = 999.0,
) -> dict[str, Any]:
    a = np.asarray(ref.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(cand.convert("RGB"), dtype=np.float32) / 255.0
    mse = float(np.mean((a - b) ** 2))
    psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10(1.0 / mse))
    if json_safe_psnr_cap is not None and not math.isfinite(psnr):
        psnr_val = float(json_safe_psnr_cap)
    else:
        psnr_val = psnr
    ssim_val = float(structural_similarity(a, b, channel_axis=2, data_range=1.0))
    lpips_val = lpips_metric(ref, cand) if lpips_metric is not None else None
    clip_val = clip_metric(ref, cand) if clip_metric is not None else None
    ref_sha = rgb_sha256(ref)
    cand_sha = rgb_sha256(cand)
    return {
        "mse": mse,
        "psnr": psnr_val,
        "ssim": ssim_val,
        "lpips": lpips_val,
        "clip_sim": clip_val,
        "exact_rgb_match": bool(ref_sha == cand_sha),
        "ref_rgb_sha256": ref_sha,
        "cand_rgb_sha256": cand_sha,
    }


def tensor_parity(ref: torch.Tensor, cand: torch.Tensor) -> dict[str, float]:
    a = ref.detach().float().reshape(-1)
    b = cand.detach().float().reshape(-1)
    diff = (a - b).abs()
    denom = float(torch.linalg.vector_norm(a).item())
    l2_rel = float(torch.linalg.vector_norm(a - b).item()) / max(denom, 1.0e-12)
    cos = float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "l2_rel_err": l2_rel,
        "cosine_sim": cos,
    }
