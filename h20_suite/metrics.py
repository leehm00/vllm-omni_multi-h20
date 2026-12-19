# SPDX-License-Identifier: Apache-2.0
"""Offline-safe image quality & similarity metrics (PSNR, SSIM, AlexNet LPIPS, CLIP cosine)."""

from __future__ import annotations

import gc
import hashlib
import math
import os
import shutil
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

from .env_paths import find_clip_model, find_lpips_alexnet_weights, find_vlm_judge_model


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

    @staticmethod
    def _extract_feature_tensor(out: Any) -> torch.Tensor:
        if isinstance(out, torch.Tensor):
            return out
        return getattr(out, "pooler_output", out[0])

    def _encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        import torch.nn.functional as F

        inputs = self._processor(images=[im.convert("RGB") for im in images], return_tensors="pt")
        with torch.inference_mode():
            out = self._extract_feature_tensor(self._model.get_image_features(**inputs))
            return F.normalize(out.float(), dim=-1)

    def _encode_text(self, text: str) -> torch.Tensor:
        import torch.nn.functional as F

        inputs = self._processor(text=[str(text)], padding=True, truncation=True, max_length=77, return_tensors="pt")
        with torch.inference_mode():
            out = self._extract_feature_tensor(self._model.get_text_features(**inputs))
            return F.normalize(out.float(), dim=-1)

    def __call__(self, img_a: Image.Image, img_b: Image.Image) -> float | None:
        if not self.available or self._model is None or self._processor is None:
            return None
        feats = self._encode_images([img_a, img_b])
        return float((feats[0] * feats[1]).sum().item())

    def text_image_sim(self, img: Image.Image, text: str) -> float | None:
        if not self.available or self._model is None or self._processor is None or not text:
            return None
        im_f = self._encode_images([img])[0]
        tx_f = self._encode_text(text)[0]
        return float((im_f * tx_f).sum().item())

    def per_ref_subject_sims(self, output_img: Image.Image, ref_images: list[Image.Image]) -> list[float] | None:
        if not self.available or self._model is None or self._processor is None or not ref_images:
            return None
        feats = self._encode_images([output_img, *ref_images])
        out_f = feats[0]
        return [float((out_f * feats[idx + 1]).sum().item()) for idx in range(len(ref_images))]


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


def compute_full_quality_metrics(
    ref_native: Image.Image,
    cand: Image.Image,
    *,
    prompt: str = "",
    ref_images: list[Image.Image] | None = None,
    lpips_metric: OfflineLpipsMetric | None = None,
    clip_metric: OfflineClipImageMetric | None = None,
    cached_native_clip_t: float | None = None,
    cached_native_ref_sims: list[float] | None = None,
    json_safe_psnr_cap: float | None = 999.0,
) -> dict[str, Any]:
    """Compute fidelity-to-Native PLUS independent CLIP-T, Per-Ref CLIP-I subject sims, and RGB shift."""
    base = compute_image_metrics(
        ref_native,
        cand,
        lpips_metric=lpips_metric,
        clip_metric=clip_metric,
        json_safe_psnr_cap=json_safe_psnr_cap,
    )
    arr_n = np.asarray(ref_native.convert("RGB"), dtype=np.float32)
    arr_c = np.asarray(cand.convert("RGB"), dtype=np.float32)
    rgb_mean_shift = float(np.abs(arr_n.mean(axis=(0, 1)) - arr_c.mean(axis=(0, 1))).max())
    rgb_std_shift = float(np.abs(arr_n.std(axis=(0, 1)) - arr_c.std(axis=(0, 1))).max())

    clip_t_nat = cached_native_clip_t
    clip_t_cand = None
    ref_sims_nat = cached_native_ref_sims
    ref_sims_cand = None
    if clip_metric is not None and clip_metric.available:
        if prompt:
            if clip_t_nat is None:
                clip_t_nat = clip_metric.text_image_sim(ref_native, prompt)
            clip_t_cand = clip_metric.text_image_sim(cand, prompt)
        if ref_images:
            if ref_sims_nat is None:
                ref_sims_nat = clip_metric.per_ref_subject_sims(ref_native, ref_images)
            ref_sims_cand = clip_metric.per_ref_subject_sims(cand, ref_images)

    mean_ref_nat = float(np.mean(ref_sims_nat)) if ref_sims_nat else None
    mean_ref_cand = float(np.mean(ref_sims_cand)) if ref_sims_cand else None
    min_ref_nat = float(min(ref_sims_nat)) if ref_sims_nat else None
    min_ref_cand = float(min(ref_sims_cand)) if ref_sims_cand else None
    return {
        **base,
        "clip_sim_to_native": base["clip_sim"],
        "clip_t_native": clip_t_nat,
        "clip_t_cand": clip_t_cand,
        "delta_clip_t": (float(clip_t_cand - clip_t_nat) if (clip_t_cand is not None and clip_t_nat is not None) else None),
        "per_ref_clip_i_native": ref_sims_nat,
        "per_ref_clip_i_cand": ref_sims_cand,
        "mean_ref_clip_i_native": mean_ref_nat,
        "mean_ref_clip_i_cand": mean_ref_cand,
        "min_ref_clip_i_native": min_ref_nat,
        "min_ref_clip_i_cand": min_ref_cand,
        "delta_mean_ref_clip_i": (
            float(mean_ref_cand - mean_ref_nat) if (mean_ref_cand is not None and mean_ref_nat is not None) else None
        ),
        "delta_min_ref_clip_i": (
            float(min_ref_cand - min_ref_nat) if (min_ref_cand is not None and min_ref_nat is not None) else None
        ),
        "rgb_mean_shift": rgb_mean_shift,
        "rgb_std_shift": rgb_std_shift,
    }


def paired_bootstrap_ci(
    values: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(arr.mean())
    if n == 1:
        return {"n": 1, "mean": mean, "ci_low": mean, "ci_high": mean}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boots = arr[idx].mean(axis=1)
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return {"n": n, "mean": mean, "ci_low": lo, "ci_high": hi}


def summarize_psnr_mse(
    psnr_values: list[float],
    *,
    mse_values: list[float] | None = None,
    exact_flags: list[bool] | None = None,
) -> dict[str, Any]:
    """Compute distortion-free MSE->PSNR, Finite-only PSNR, and Exact-match rate (never averages sentinel 999.0)."""
    n_total = len(psnr_values)
    if n_total == 0:
        return {"mse_psnr": None, "finite_psnr": None, "exact_match_rate": 0.0, "n_finite": 0, "n_total": 0}
    mses: list[float] = []
    finite_vals: list[float] = []
    n_exact = 0
    for idx, p in enumerate(psnr_values):
        pf = float(p)
        is_ex = bool(exact_flags[idx]) if exact_flags is not None else (not math.isfinite(pf) or pf >= 998.0)
        if mse_values is not None:
            mse_i = max(0.0, float(mse_values[idx]))
            if mse_i == 0.0:
                is_ex = True
        else:
            mse_i = 0.0 if is_ex else float(10.0 ** (-pf / 10.0))
        if is_ex:
            n_exact += 1
        elif math.isfinite(pf):
            finite_vals.append(pf)
        mses.append(mse_i)

    mean_mse = float(sum(mses) / n_total)
    mse_psnr = None if mean_mse <= 0.0 else round(float(10.0 * math.log10(1.0 / mean_mse)), 3)
    finite_psnr = round(float(statistics.mean(finite_vals)), 3) if finite_vals else None
    return {
        "mse_psnr": mse_psnr,
        "finite_psnr": finite_psnr,
        "exact_match_rate": round(n_exact / max(1, n_total), 4),
        "n_finite": len(finite_vals),
        "n_total": n_total,
    }


def cluster_bootstrap_ci(
    values_by_cluster: dict[str, list[float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int | None]:
    """Cluster-resampled bootstrap 95% CI grouping repeated prompts/turns under the same case/session."""
    clusters: list[tuple[float, int]] = []
    all_vals: list[float] = []
    for raw_list in values_by_cluster.values():
        clean = [float(v) for v in raw_list if v is not None and math.isfinite(float(v))]
        if clean:
            clusters.append((float(sum(clean)), len(clean)))
            all_vals.extend(clean)
    n_obs = len(all_vals)
    c_num = len(clusters)
    if n_obs == 0 or c_num == 0:
        return {"n": 0, "n_clusters": 0, "mean": None, "ci_low": None, "ci_high": None}
    obs_mean = float(sum(all_vals) / n_obs)
    if c_num == 1:
        return {"n": 1 if n_obs == 1 else n_obs, "n_clusters": 1, "mean": obs_mean, "ci_low": obs_mean, "ci_high": obs_mean}

    c_sums = np.asarray([c[0] for c in clusters], dtype=np.float64)
    c_cnts = np.asarray([c[1] for c in clusters], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, c_num, size=(int(n_boot), c_num))
    boots = c_sums[idx].sum(axis=1) / np.maximum(1.0, c_cnts[idx].sum(axis=1))
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return {"n": n_obs, "n_clusters": c_num, "mean": obs_mean, "ci_low": lo, "ci_high": hi}


class OfflineVlmEditJudge:
    """Optional offline Qwen2.5-VL rubric judge when explicitly enabled and weights exist locally."""

    RUBRIC_PROMPT = (
        "You are an impartial image-editing evaluator. Given the reference images, the editing instruction, "
        "and the edited result image, rate 1-5 (integers) for: instruction_following, subject_consistency, visual_quality. "
        "Return strict JSON with keys instruction_following, subject_consistency, visual_quality."
    )

    def __init__(self, model_dir: str | Path | None = None, *, enabled: bool = False, device: str = "cuda:0") -> None:
        self.available = False
        self.error: str | None = None
        self.model_dir: str | None = None
        self._model = None
        self._processor = None
        self._device = device
        if not enabled:
            self.error = "disabled"
            return
        resolved = find_vlm_judge_model(model_dir)
        if resolved is None:
            self.error = "offline Qwen2.5-VL judge model directory not found"
            return
        self.model_dir = str(resolved)
        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            dev_str = str(self._device)
            self._processor = AutoProcessor.from_pretrained(str(resolved), local_files_only=True)
            if dev_str.startswith("cuda"):
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    str(resolved),
                    torch_dtype=torch.bfloat16,
                    local_files_only=True,
                    device_map={"": dev_str},
                )
            else:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    str(resolved),
                    torch_dtype=torch.bfloat16,
                    local_files_only=True,
                ).to(dev_str)
            self._model = model.eval()
            self.available = True
        except Exception as exc:  # pragma: no cover
            self.error = repr(exc)
            self._model = None
            self._processor = None

    def close(self) -> None:
        self._model = None
        self._processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def score(self, ref_images: list[Image.Image], prompt: str, result_img: Image.Image) -> dict[str, Any] | None:
        if not self.available or self._model is None or self._processor is None:
            return None
        import json as _json
        import re as _re

        try:
            content: list[dict[str, Any]] = [{"type": "image", "image": im.convert("RGB")} for im in ref_images]
            content.append({"type": "image", "image": result_img.convert("RGB")})
            content.append({"type": "text", "text": f"{self.RUBRIC_PROMPT}\nInstruction: {prompt}"})
            messages = [{"role": "user", "content": content}]
            text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self._processor(
                text=[text],
                images=[*[im.convert("RGB") for im in ref_images], result_img.convert("RGB")],
                padding=True,
                return_tensors="pt",
            )
            target_dev = getattr(self._model, "device", None) or next(self._model.parameters()).device
            inputs = inputs.to(target_dev)
            with torch.inference_mode():
                out_ids = self._model.generate(**inputs, max_new_tokens=96, do_sample=False)
            gen = self._processor.batch_decode(out_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
            m = _re.search(r"\{.*\}", gen, flags=_re.DOTALL)
            if not m:
                return {"raw": gen}
            try:
                return _json.loads(m.group(0))
            except Exception:
                return {"raw": gen}
        except Exception as exc:  # pragma: no cover
            return {"error": repr(exc)}
